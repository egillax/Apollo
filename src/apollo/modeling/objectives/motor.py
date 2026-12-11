"""Paper-faithful MOTOR (Steinberg et al., ICLR 2024; FEMR SurvivalCLMBRTask) objective & model.

Implements upstream FEMR MOTOR equations (``femr/models/transformer.py``,
``femr/native/create_dictionary.cc``, ``femr/native/create_survival_dictionary.cc``) on the
standardized packed causal MHA Transformer backbone (Pre-Norm SwiGLU + FlexAttention with FEMR's
exact continuous Age-RoPE, vs upstream Haiku parallel GELU / local-window block):
  1. Hierarchical ontology bag-of-ancestors embedding via zero-sync fused 2D ``F.embedding_bag``
     over OMOP ``concept_ancestor`` CSR + RMSNorm, with FEMR's 10-decile empirical numeric lab
     tokenization (suppressing ancestor rollup on numeric observations), static patient
     demographics on ``[PATIENT]``, and quadratic continuous age conditioning (``with_age_beta``).
  2. Low-rank bilinear time-dependent piecewise-exponential survival head (8 empirical quantile
     time bins ``[0, q_1, ..., q_7, +inf)`` with half-open ``[e0, e1)`` convention) trained in
     strict FP32 with chunked analytical autograd for exact FEMR base-2 survival NLL:
       ``L = sum_{s,m,k} [expo * 2^h - is_event * ln(2) * h] / (S * M)``
  3. 1-pass zero-shot cumulative risk prediction ``1 - exp(-sum_k 2^{h_k} * dt_k(T))``.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any, Literal, overload

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from numpy.typing import NDArray

from apollo.core.errors import SpecError
from apollo.core.specs import MOTOR_DEFAULT_EDGES_DAYS, PAD_ID, ModelSpec
from apollo.data.store import SurvivalTargetSpec
from apollo.modeling.backbones import build_backbone
from apollo.modeling.embeddings import RMSNorm, TimePLR
from apollo.modeling.objectives._utils import pe_hazards_to_risk, zero_params_touch
from apollo.modeling.packing import PackedBatch

_LN2: float = math.log(2.0)
_LOG2_HAZ_MIN: float = -30.0
_LOG2_HAZ_MAX: float = 12.0


class HierarchicalTokenEmbedding(nn.Module):
    """FEMR-faithful hierarchical concept + 10-decile numeric + demographic + age embedding."""

    ont_indptr: torch.Tensor
    ont_ancestors: torch.Tensor
    has_ont: torch.Tensor
    ont_table: torch.Tensor

    def __init__(
        self,
        vocab_size: int,
        hidden_size: int,
        *,
        hierarchical: bool = True,
        ont_vocab_size: int = 0,
    ) -> None:
        super().__init__()
        self.vocab_size = int(vocab_size)
        self.emb_vocab_size = max(self.vocab_size, int(ont_vocab_size))
        self.hidden_size = int(hidden_size)
        self.hierarchical = bool(hierarchical)
        self.code_emb = nn.Embedding(self.emb_vocab_size, self.hidden_size, padding_idx=PAD_ID)
        # Match FEMR transformer.py:170 TruncatedNormal(stddev=1.0) before RMSNorm
        nn.init.trunc_normal_(self.code_emb.weight, mean=0.0, std=1.0, a=-2.0, b=2.0)
        with torch.no_grad():
            self.code_emb.weight[PAD_ID].zero_()

        # FEMR 10-decile numeric lab discretization (create_dictionary.cc:17,72-82,220-265):
        # concept-specific decile vector c * (1 + s_d) + b_d for d in 0..9 on numeric tokens.
        self.num_decile_emb = nn.Embedding(10, self.hidden_size)
        self.num_decile_scale = nn.Embedding(10, self.hidden_size)
        nn.init.trunc_normal_(self.num_decile_emb.weight, mean=0.0, std=0.5, a=-1.0, b=1.0)
        nn.init.trunc_normal_(self.num_decile_scale.weight, mean=0.0, std=0.25, a=-0.5, b=0.5)

        # Static demographics (sex, baseline age, pre-window density) on [PATIENT] prefix token
        self.patient_proj = nn.Linear(5, self.hidden_size, bias=True)
        nn.init.trunc_normal_(self.patient_proj.weight, mean=0.0, std=0.25, a=-0.5, b=0.5)
        nn.init.zeros_(self.patient_proj.bias)

        # Quadratic continuous age conditioning (FEMR with_age_beta: normed_age, normed_age^2)
        self.age_proj = nn.Linear(2, self.hidden_size, bias=False)
        nn.init.trunc_normal_(self.age_proj.weight, mean=0.0, std=0.25, a=-0.5, b=0.5)

        self.in_norm = RMSNorm(self.hidden_size)
        self.register_buffer("ont_indptr", torch.zeros(self.vocab_size + 1, dtype=torch.long))
        self.register_buffer("ont_ancestors", torch.zeros(0, dtype=torch.long))
        self.register_buffer("has_ont", torch.tensor(False, dtype=torch.bool))
        # Non-persistent padded lookup table derived from CSR buffers (zero safetensors bloat,
        # automatically tracks .to(device), and eliminates per-step CUDA host sync).
        self.register_buffer("ont_table", torch.zeros((0, 0), dtype=torch.long), persistent=False)
        self._has_ont_py: bool = False

    @torch.no_grad()
    def _rebuild_ont_table(self) -> None:
        """Build padded ``[vocab_size, max_deg]`` ancestor table for zero-sync embedding_bag."""
        dev = self.code_emb.weight.device
        if not self._has_ont_py or int(self.ont_ancestors.numel()) == 0:
            self.ont_table = torch.zeros((0, 0), dtype=torch.long, device=dev)
            return
        indptr_np = self.ont_indptr.detach().cpu().numpy()
        ancs_np = self.ont_ancestors.detach().cpu().numpy()
        counts = np.diff(indptr_np)
        max_deg = int(counts.max()) if counts.size > 0 else 0
        if max_deg <= 0:
            self.ont_table = torch.zeros((0, 0), dtype=torch.long, device=dev)
            self._has_ont_py = False
            return
        table = np.full((self.vocab_size, max_deg), PAD_ID, dtype=np.int64)
        nz = np.flatnonzero(counts > 0)
        for cid in nz.tolist():
            if cid == PAD_ID:
                continue
            a0, a1 = int(indptr_np[cid]), int(indptr_np[cid + 1])
            row = np.clip(ancs_np[a0:a1], 0, self.emb_vocab_size - 1)
            table[cid, : row.size] = row
        self.ont_table = torch.from_numpy(table).to(device=dev, dtype=torch.long)

    def sync_ontology_flag(self) -> None:
        """Cache host-side ontology flag and rebuild zero-sync 2D ancestor table."""
        self._has_ont_py = bool(self.has_ont.item()) and int(self.ont_ancestors.numel()) > 0
        self._rebuild_ont_table()

    @torch.no_grad()
    def set_ontology(self, indptr: NDArray[np.int64], ancestors: NDArray[np.int32]) -> None:
        """Load compact CSR ``concept_ancestor`` arrays from ``TimelineStore``."""
        if indptr.size != self.vocab_size + 1:
            raise SpecError(
                f"Ontology indptr length ({indptr.size}) != vocab_size + 1 ({self.vocab_size + 1})"
            )
        dev = self.code_emb.weight.device
        self.ont_indptr = torch.as_tensor(indptr, dtype=torch.long, device=dev)
        self.ont_ancestors = torch.as_tensor(ancestors, dtype=torch.long, device=dev)
        self.has_ont = torch.tensor(ancestors.size > 0, dtype=torch.bool, device=dev)
        self._has_ont_py = ancestors.size > 0
        self._rebuild_ont_table()

    def forward(self, batch: PackedBatch, c_t: torch.Tensor | None = None) -> torch.Tensor:
        """Embed tokens with FEMR 10-decile numerics, zero-sync ontology rollup, sex & age."""
        del c_t
        codes = batch.code
        x = self.code_emb(codes)
        is_num = batch.has_num > 0.5

        # 1. FEMR 10-bin empirical decile representation on numeric measurements
        decile_id = (batch.num_q.float().clamp(0.0, 1.0 - 1e-6) * 10.0).long().clamp(0, 9)
        num_mod = x * (1.0 + self.num_decile_scale(decile_id).to(x.dtype)) + self.num_decile_emb(
            decile_id
        ).to(x.dtype)
        x = torch.where(is_num.unsqueeze(-1), num_mod, x)

        # 2. Zero-sync fused bag-of-ancestors rollup for non-numeric clinical codes
        #    (FEMR dataloader_extension.cc:705-717 skips ontology rollup on ValueType::NUMERIC).
        if self.hierarchical and self._has_ont_py and self.ont_table.numel() > 0:
            flat_c = codes.view(-1)
            codes_for_anc = torch.where(is_num.view(-1), torch.zeros_like(flat_c), flat_c).clamp(
                0, self.vocab_size - 1
            )
            max_deg = int(self.ont_table.shape[1])
            if max_deg <= 128:
                anc_mat = self.ont_table[codes_for_anc]
                anc_sum = F.embedding_bag(
                    anc_mat,
                    self.code_emb.weight,
                    mode="sum",
                    padding_idx=PAD_ID,
                )
            else:
                anc_sum = torch.zeros(
                    (flat_c.shape[0], self.hidden_size),
                    device=x.device,
                    dtype=self.code_emb.weight.dtype,
                )
                for col0 in range(0, max_deg, 64):
                    anc_mat = self.ont_table[codes_for_anc, col0 : col0 + 64]
                    anc_sum = anc_sum + F.embedding_bag(
                        anc_mat,
                        self.code_emb.weight,
                        mode="sum",
                        padding_idx=PAD_ID,
                    )
            x = (x.view(-1, self.hidden_size) + anc_sum.to(x.dtype)).view_as(x)

        # 3. Static demographics on [PATIENT] prefix token (position 0 of each packed sequence)
        if batch.patient_feats is not None:
            b_sz = int(batch.last_idx.numel())
            doc_starts = batch.cu_seqlens[:b_sz]
            pf_in = (
                batch.patient_feats
                if torch.is_autocast_enabled(batch.patient_feats.device.type)
                else batch.patient_feats.to(self.patient_proj.weight.dtype)
            )
            p_emb = self.patient_proj(pf_in).to(x.dtype)
            delta_p = torch.zeros_like(x)
            delta_p[0, doc_starts] = p_emb
            x = x + delta_p

        # 4. Quadratic continuous age features (normed_age, normed_age^2) on all real tokens
        non_pad = (codes != PAD_ID).unsqueeze(-1)
        norm_age = (batch.age_yrs.float().clamp(0.0, 120.0) - 50.0) / 25.0
        age_feats = torch.stack([norm_age, norm_age * norm_age], dim=-1)
        af_in = (
            age_feats
            if torch.is_autocast_enabled(age_feats.device.type)
            else age_feats.to(self.age_proj.weight.dtype)
        )
        x = x + torch.where(non_pad, self.age_proj(af_in).to(x.dtype), torch.zeros_like(x))

        x = self.in_norm(x)
        if x.is_cuda and torch.is_autocast_enabled("cuda"):
            x = x.to(torch.get_autocast_dtype("cuda"))
        return x


class _ChunkedMotorSurvFn(torch.autograd.Function):
    """Exact FP32 chunked FEMR base-2 piecewise-exponential survival NLL + analytical backward.

    Avoids materializing full ``[S, M, K]`` activation tensors (scaling cleanly to ``M=8192`` and
    ``S=8192`` within ~32 MB peak head VRAM) while executing strictly in FP32 with FEMR's half-open
    ``[e0, e1)`` bin convention and unbounded final bin ``[e_{K-1}, +inf)``.
    """

    @staticmethod
    def forward(  # type: ignore[override]
        ctx: Any,  # noqa: ANN401
        binned: torch.Tensor,  # [S, K, D-1] fp32
        code_weight: torch.Tensor,  # [M, D-1] fp32
        code_weight_bias: torch.Tensor,  # [M, 1] fp32
        c_cap: torch.Tensor,  # [S, 1] fp32
        ndt: torch.Tensor,  # [S, M] fp32
        edges: torch.Tensor,  # [K+1] fp32
        log2_min: float,
        log2_max: float,
        chunk_s: int,
    ) -> torch.Tensor:
        s_n, k_bins, _ = binned.shape
        m_tot = code_weight.shape[0]
        e0 = edges[:-1].view(1, 1, k_bins)
        e1 = edges[1:].view(1, 1, k_bins)
        h_last = float(edges[-1].item())
        finite_last = math.isfinite(h_last)
        inv_sm = 1.0 / float(max(1, s_n * m_tot))
        bias_3d = code_weight_bias.view(1, m_tot, 1)

        total = binned.new_zeros((), dtype=torch.float32)
        for i0 in range(0, s_n, chunk_s):
            i1 = min(s_n, i0 + chunk_s)
            b_c = binned[i0:i1]
            cc_c = c_cap[i0:i1]
            ndt_c = ndt[i0:i1]

            raw = torch.einsum("skd,md->smk", b_c, code_weight) + bias_3d
            log2_h = raw.clamp(log2_min, log2_max)

            ev_flag = torch.isfinite(ndt_c) & (ndt_c <= cc_c)
            tau = torch.where(ev_flag, ndt_c, cc_c).unsqueeze(-1)
            expo = (torch.minimum(tau, e1) - e0).clamp(min=0.0)
            in_bin = ev_flag.unsqueeze(-1) & (tau >= e0) & (tau < e1)
            if finite_last:
                in_bin[:, :, -1] = in_bin[:, :, -1] | (ev_flag & (tau[:, :, 0] == h_last))

            ev_term = -_LN2 * (log2_h * in_bin.float()).sum()
            surv_term = (expo * torch.exp2(log2_h)).sum()
            total = total + (ev_term + surv_term) * inv_sm

        ctx.save_for_backward(binned, code_weight, code_weight_bias, c_cap, ndt, edges)
        ctx.log2_min = float(log2_min)
        ctx.log2_max = float(log2_max)
        ctx.chunk_s = int(chunk_s)
        return total

    @staticmethod
    def backward(
        ctx: Any,  # noqa: ANN401
        *grad_outputs: Any,  # noqa: ANN401
    ) -> tuple[torch.Tensor | None, ...]:
        grad_out: torch.Tensor = grad_outputs[0]
        binned, code_weight, code_weight_bias, c_cap, ndt, edges = ctx.saved_tensors
        s_n, k_bins, _ = binned.shape
        m_tot = code_weight.shape[0]
        e0 = edges[:-1].view(1, 1, k_bins)
        e1 = edges[1:].view(1, 1, k_bins)
        h_last = float(edges[-1].item())
        finite_last = math.isfinite(h_last)
        log2_min = ctx.log2_min
        log2_max = ctx.log2_max
        chunk_s = ctx.chunk_s

        scale = grad_out.float() * (_LN2 / float(max(1, s_n * m_tot)))
        bias_3d = code_weight_bias.view(1, m_tot, 1)

        d_binned = torch.empty_like(binned)
        d_weight = torch.zeros_like(code_weight)
        d_bias = torch.zeros_like(code_weight_bias)

        for i0 in range(0, s_n, chunk_s):
            i1 = min(s_n, i0 + chunk_s)
            b_c = binned[i0:i1]
            cc_c = c_cap[i0:i1]
            ndt_c = ndt[i0:i1]

            raw = torch.einsum("skd,md->smk", b_c, code_weight) + bias_3d
            in_clamp = (raw > log2_min) & (raw < log2_max)
            log2_h = raw.clamp(log2_min, log2_max)

            ev_flag = torch.isfinite(ndt_c) & (ndt_c <= cc_c)
            tau = torch.where(ev_flag, ndt_c, cc_c).unsqueeze(-1)
            expo = (torch.minimum(tau, e1) - e0).clamp(min=0.0)
            in_bin = ev_flag.unsqueeze(-1) & (tau >= e0) & (tau < e1)
            if finite_last:
                in_bin[:, :, -1] = in_bin[:, :, -1] | (ev_flag & (tau[:, :, 0] == h_last))

            d_h = (
                torch.where(
                    in_clamp,
                    expo * torch.exp2(log2_h) - in_bin.float(),
                    torch.zeros_like(log2_h),
                )
                * scale
            )

            d_bias.add_(d_h.sum(dim=(0, 2)).unsqueeze(-1))
            d_binned[i0:i1] = torch.einsum("smk,md->skd", d_h, code_weight)
            d_weight.add_(torch.einsum("smk,skd->md", d_h, b_c))

        return (d_binned, d_weight, d_bias, None, None, None, None, None, None)


class MotorSurvivalHead(nn.Module):
    """Exact FEMR ``SurvivalCLMBRTask`` low-rank bilinear base-2 piecewise-exponential head."""

    edges: torch.Tensor
    target_code_ids: torch.Tensor
    target_tail_ids: torch.Tensor
    is_death_target: torch.Tensor

    def __init__(
        self,
        hidden_size: int,
        *,
        n_targets: int,
        edges_days: tuple[float, ...] = MOTOR_DEFAULT_EDGES_DAYS,
        dim: int = 512,
    ) -> None:
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.n_targets = int(n_targets)
        self.n_bins = len(edges_days) - 1
        self.dim = max(4, int(dim))

        self.register_buffer(
            "edges", torch.tensor(edges_days, dtype=torch.float32), persistent=True
        )
        self.register_buffer(
            "target_code_ids", torch.zeros(self.n_targets, dtype=torch.long), persistent=True
        )
        self.register_buffer(
            "target_tail_ids", torch.zeros(self.n_targets, dtype=torch.long), persistent=True
        )
        self.register_buffer(
            "is_death_target", torch.zeros(self.n_targets, dtype=torch.bool), persistent=True
        )

        self.final_layer = nn.Linear(self.hidden_size, self.n_bins * (self.dim - 1))
        # Match Haiku hk.Linear init (femr/models/transformer.py:451): zero bias, 1/sqrt(H) weights
        nn.init.trunc_normal_(
            self.final_layer.weight,
            mean=0.0,
            std=1.0 / math.sqrt(self.hidden_size),
            a=-2.0 / math.sqrt(self.hidden_size),
            b=2.0 / math.sqrt(self.hidden_size),
        )
        nn.init.zeros_(self.final_layer.bias)

        self.code_weight = nn.Parameter(
            torch.empty(self.n_targets, self.dim - 1, dtype=torch.float32)
        )
        nn.init.trunc_normal_(
            self.code_weight,
            mean=0.0,
            std=1.0 / math.sqrt(self.dim),
            a=-2.0 / math.sqrt(self.dim),
            b=2.0 / math.sqrt(self.dim),
        )
        self.code_weight_bias = nn.Parameter(
            torch.full((self.n_targets, 1), -10.0, dtype=torch.float32)
        )

    @torch.no_grad()
    def set_spec_and_null_stats(
        self, surv_spec: SurvivalTargetSpec, null_stats: dict[str, Any] | None = None
    ) -> None:
        """Register target code maps and exact FEMR pooled MLE base-2 log-hazard bias init."""
        if surv_spec.n_targets != self.n_targets:
            raise SpecError(
                f"MotorSurvivalHead expects n_targets={self.n_targets}, got {surv_spec.n_targets}"
            )
        self.target_code_ids.copy_(torch.as_tensor(surv_spec.target_code_ids, dtype=torch.long))
        self.target_tail_ids.copy_(torch.as_tensor(surv_spec.target_tail_ids, dtype=torch.long))
        self.is_death_target.copy_(torch.as_tensor(surv_spec.is_death_target, dtype=torch.bool))
        if null_stats is not None:
            if "pooled_null_log_haz" in null_stats:
                pooled = torch.as_tensor(
                    null_stats["pooled_null_log_haz"],
                    dtype=torch.float32,
                    device=self.code_weight_bias.device,
                ).reshape(self.n_targets, 1)
                self.code_weight_bias.copy_((pooled / _LN2).clamp(-25.0, 5.0))
            elif "null_log_haz" in null_stats:
                nlh = torch.as_tensor(
                    null_stats["null_log_haz"],
                    dtype=torch.float32,
                    device=self.code_weight_bias.device,
                )
                mean_log2 = (nlh.mean(dim=-1, keepdim=True) / _LN2).clamp(-25.0, 5.0)
                self.code_weight_bias.copy_(mean_log2)

    def forward_binned_reps(self, h_sel: torch.Tensor) -> torch.Tensor:
        """Compute time-binned low-rank representations ``[S, K, dim - 1]`` in FP32."""
        s_len = h_sel.shape[0]
        h_in = (
            h_sel
            if torch.is_autocast_enabled(h_sel.device.type)
            else h_sel.to(self.final_layer.weight.dtype)
        )
        return self.final_layer(h_in).float().view(s_len, self.n_bins, self.dim - 1)

    def forward_log2_hazards(self, h_sel: torch.Tensor) -> torch.Tensor:
        """Compute strict FP32 base-2 daily log-hazards ``[S, M, K]`` (never BF16-quantized)."""
        binned = self.forward_binned_reps(h_sel)
        s_len = binned.shape[0]
        with torch.amp.autocast(device_type=h_sel.device.type, enabled=False):
            ones = torch.ones((s_len, self.n_bins, 1), device=binned.device, dtype=torch.float32)
            total_reps = torch.cat([binned.float(), ones], dim=-1)  # [S, K, dim]
            total_w = torch.cat(
                [self.code_weight.float(), self.code_weight_bias.float()], dim=-1
            )  # [M, dim]
            log2_haz = torch.einsum("skd,md->smk", total_reps, total_w)
            return log2_haz.clamp(_LOG2_HAZ_MIN, _LOG2_HAZ_MAX)

    def forward_loss(
        self, h: torch.Tensor, batch: PackedBatch, code_emb_weight: torch.Tensor | None = None
    ) -> torch.Tensor:
        """Compute FP32 FEMR base-2 piecewise-exponential survival NLL via chunked autograd."""
        del code_emb_weight
        if (
            batch.surv_anc_idx is None
            or batch.surv_c_days is None
            or batch.surv_next_dt is None
            or batch.surv_anc_idx.numel() == 0
        ):
            return zero_params_touch(h, self)

        h_sel = h[0, batch.surv_anc_idx]
        binned = self.forward_binned_reps(h_sel)
        s_len = int(binned.shape[0])
        h_max = float(self.edges[-1].item())

        with torch.amp.autocast(device_type=h_sel.device.type, enabled=False):
            with torch.no_grad():
                c_raw = batch.surv_c_days.float()
                c_cap = (
                    c_raw.clamp(min=1e-4, max=h_max)
                    if math.isfinite(h_max)
                    else c_raw.clamp(min=1e-4)
                ).unsqueeze(-1)
                ndt = batch.surv_next_dt.float()
            # Adaptive anchor chunk targeting <= ~32 MB per chunk even at M=8192, S=8192
            mk = max(1, self.n_targets * self.n_bins)
            chunk_s = max(16, min(s_len, 8_000_000 // mk))
            loss = _ChunkedMotorSurvFn.apply(
                binned.float(),
                self.code_weight.float(),
                self.code_weight_bias.float(),
                c_cap,
                ndt,
                self.edges.float(),
                _LOG2_HAZ_MIN,
                _LOG2_HAZ_MAX,
                chunk_s,
            )
            assert isinstance(loss, torch.Tensor)
            return loss

    @torch.no_grad()
    def predict_risk(
        self,
        h_anchor: torch.Tensor,
        *,
        horizon_days: float,
        pred_gap_days: float | torch.Tensor | None = None,
        competing_death: bool = False,
        target_slots: Sequence[int] | None = None,
    ) -> torch.Tensor:
        """1-pass zero-shot cumulative incidence over conditional window ``(g, g + T]``."""
        with torch.amp.autocast(device_type=h_anchor.device.type, enabled=False):
            log2_haz = self.forward_log2_hazards(h_anchor)
            lam = torch.exp2(log2_haz)
            return pe_hazards_to_risk(
                lam,
                self.edges,
                horizon_days=horizon_days,
                pred_gap_days=pred_gap_days,
                competing_death=competing_death,
                is_death_target=self.is_death_target,
                target_slots=target_slots,
            )


class MotorFoundationModel(nn.Module):
    """Paper-faithful MOTOR EHR foundation model with Age-RoPE, hierarchical emb & PE survival."""

    def __init__(self, spec: ModelSpec) -> None:
        super().__init__()
        self.spec = spec
        self.time_plr: TimePLR | None = (
            TimePLR(d_c=spec.time_dim)
            if (spec.backbone == "hybrid_gdn2" and spec.use_ada_rmsnorm)
            else None
        )
        self.input_emb = HierarchicalTokenEmbedding(
            spec.vocab_size,
            spec.hidden_size,
            hierarchical=spec.motor_hierarchical,
            ont_vocab_size=spec.motor_ont_vocab_size,
        )
        self.backbone = build_backbone(spec)
        self.surv_head: MotorSurvivalHead | None = (
            MotorSurvivalHead(
                spec.hidden_size,
                n_targets=spec.surv_n_targets,
                edges_days=spec.surv_edges_days,
                dim=spec.surv_rank,
            )
            if spec.surv_n_targets > 0
            else None
        )

    @overload
    def encode(self, batch: PackedBatch, *, return_x0: Literal[False] = False) -> torch.Tensor: ...

    @overload
    def encode(
        self, batch: PackedBatch, *, return_x0: Literal[True]
    ) -> tuple[torch.Tensor, torch.Tensor]: ...

    def encode(
        self, batch: PackedBatch, *, return_x0: bool = False
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """Encode packed EHR sequences via hierarchical ontology embedding + Age-RoPE backbone."""
        c_t = self.time_plr(batch.dt_min, batch.age_yrs) if self.time_plr is not None else None
        x0 = self.input_emb(batch, c_t)
        age_days = batch.age_days if batch.age_days is not None else batch.age_yrs.float() * 365.25
        h = self.backbone.forward_packed(
            x0,
            time_min=batch.time_min,
            ts_pos_id=batch.ts_pos_id,
            cu_seqlens=batch.cu_seqlens,
            doc_ids=batch.doc_id,
            c_t=c_t,
            dt_min=batch.dt_min,
            is_prefix_1d=batch.is_prefix[0],
            age_days=age_days,
        )
        if return_x0:
            return h, x0
        return h

    def forward(
        self, batch: PackedBatch, *, surv_weight: float = 1.0, return_metrics: bool = True
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """DDP-compatible pretraining forward entrypoint."""
        return self.pretrain_loss(batch, surv_weight=surv_weight, return_metrics=return_metrics)

    def pretrain_loss(
        self, batch: PackedBatch, *, surv_weight: float = 1.0, return_metrics: bool = True
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Compute pure MOTOR time-to-event piecewise-exponential survival pretraining loss."""
        del surv_weight
        h = self.encode(batch)
        if batch.real_tot > 0:
            n_tok = float(max(0, batch.real_tot - int(batch.last_idx.numel())))
        else:
            n_tok = float(int(((batch.code[0] != PAD_ID) & (~batch.is_prefix[0])).sum().item()))
        n_anc = float(int(batch.surv_anc_idx.numel())) if batch.surv_anc_idx is not None else 0.0
        if self.surv_head is None:
            zero = h.sum() * 0.0
            return zero, {
                "loss_total": 0.0,
                "loss_event": 0.0,
                "loss_code": 0.0,
                "loss_val": 0.0,
                "loss_dt": 0.0,
                "loss_surv": 0.0,
                "n_tok": n_tok,
                "n_surv_anc": n_anc,
            }
        loss_surv = self.surv_head.forward_loss(h, batch)
        if not return_metrics:
            return loss_surv, {"n_tok": n_tok, "n_surv_anc": n_anc}
        ls = float(loss_surv.detach())
        return loss_surv, {
            "loss_total": ls,
            "loss_event": 0.0,
            "loss_code": 0.0,
            "loss_val": 0.0,
            "loss_dt": 0.0,
            "loss_surv": ls,
            "n_tok": n_tok,
            "n_surv_anc": n_anc,
        }

    @torch.no_grad()
    def predict_zeroshot_risk(
        self,
        batch: PackedBatch,
        *,
        horizon_days: float,
        competing_death: bool = False,
        target_slots: Sequence[int] | None = None,
        use_pred_gap: bool = True,
    ) -> torch.Tensor:
        """1-pass zero-shot analytical cumulative risk at ``horizon_days``."""
        if self.surv_head is None:
            raise SpecError("predict_zeroshot_risk requires surv_n_targets > 0")
        dev = batch.code.device
        with torch.amp.autocast(
            device_type=dev.type, dtype=torch.bfloat16, enabled=(dev.type == "cuda")
        ):
            h = self.encode(batch)
        gap_days = (
            batch.pred_gap_min.float().clamp(min=0.0) / 1440.0
            if (use_pred_gap and batch.pred_gap_min is not None)
            else None
        )
        return self.surv_head.predict_risk(
            h[0, batch.last_idx],
            horizon_days=horizon_days,
            pred_gap_days=gap_days,
            competing_death=competing_death,
            target_slots=target_slots,
        )
