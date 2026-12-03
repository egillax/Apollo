"""Paper-faithful MOTOR (Steinberg et al., ICLR 2024; FEMR SurvivalCLMBRTask) objective & model.

Implements exact upstream FEMR equations (``femr/models/transformer.py``):
  1. Hierarchical ontology bag-of-ancestors embedding via fused ``F.embedding_bag`` over OMOP
     ``concept_ancestor`` CSR + RMSNorm when ``ontology.npz`` is present.
  2. Low-rank bilinear time-dependent piecewise-exponential survival head (8 time bins)
     trained with the exact FEMR base-2 piecewise-exponential survival NLL:
       ``L = mean( sum_k [ expo_k * 2^{h_k} - is_event_k * ln(2) * h_k ] )``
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


class HierarchicalTokenEmbedding(nn.Module):
    """FEMR-faithful hierarchical concept + OMOP ``concept_ancestor`` embedding."""

    ont_indptr: torch.Tensor
    ont_ancestors: torch.Tensor
    has_ont: torch.Tensor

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
        nn.init.normal_(self.code_emb.weight, mean=0.0, std=0.02)
        with torch.no_grad():
            self.code_emb.weight[PAD_ID].zero_()
        self.in_norm = RMSNorm(self.hidden_size)
        self.register_buffer("ont_indptr", torch.zeros(self.vocab_size + 1, dtype=torch.long))
        self.register_buffer("ont_ancestors", torch.zeros(0, dtype=torch.long))
        self.register_buffer("has_ont", torch.tensor(False, dtype=torch.bool))
        self._has_ont_py: bool = False

    def sync_ontology_flag(self) -> None:
        """Cache host-side ontology presence flag (avoids per-step CUDA host sync)."""
        self._has_ont_py = bool(self.has_ont.item()) and int(self.ont_ancestors.numel()) > 0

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

    def forward(self, batch: PackedBatch, c_t: torch.Tensor | None = None) -> torch.Tensor:
        """Embed tokens with optional fused bag-of-ancestors ontology rollup + RMSNorm."""
        del c_t
        codes = batch.code
        x = self.code_emb(codes)
        if self.hierarchical and self._has_ont_py and self.ont_ancestors.numel() > 0:
            flat_c = codes.view(-1)
            starts = self.ont_indptr[flat_c]
            ends = self.ont_indptr[flat_c + 1]
            counts = ends - starts
            # Fuse ancestor gather+reduce via F.embedding_bag to avoid materializing [total_anc, H]
            group_starts = torch.cumsum(counts, dim=0) - counts
            rep_starts = torch.repeat_interleave(starts, counts)
            n_rep = int(rep_starts.numel())
            if n_rep > 0:
                local_off = torch.arange(
                    n_rep, device=flat_c.device, dtype=torch.long
                ) - torch.repeat_interleave(group_starts, counts, output_size=n_rep)
                anc_ids = self.ont_ancestors[rep_starts + local_off].clamp(
                    0, self.emb_vocab_size - 1
                )
                anc_sum = F.embedding_bag(
                    anc_ids,
                    self.code_emb.weight,
                    offsets=group_starts,
                    mode="sum",
                    padding_idx=PAD_ID,
                )
                x = (x.view(-1, self.hidden_size) + anc_sum).view_as(x)

        x = self.in_norm(x)
        if x.is_cuda and torch.is_autocast_enabled("cuda"):
            x = x.to(torch.get_autocast_dtype("cuda"))
        return x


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
        dim: int = 128,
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
        self.code_weight = nn.Parameter(
            torch.empty(self.n_targets, self.dim - 1, dtype=torch.float32)
        )
        nn.init.normal_(self.code_weight, mean=0.0, std=1.0 / math.sqrt(self.dim))
        self.code_weight_bias = nn.Parameter(
            torch.full((self.n_targets, 1), -10.0, dtype=torch.float32)
        )

    @torch.no_grad()
    def set_spec_and_null_stats(
        self, surv_spec: SurvivalTargetSpec, null_stats: dict[str, Any] | None = None
    ) -> None:
        """Register target code maps and optional empirical base-2 log-hazard initialization."""
        if surv_spec.n_targets != self.n_targets:
            raise SpecError(
                f"MotorSurvivalHead expects n_targets={self.n_targets}, got {surv_spec.n_targets}"
            )
        self.target_code_ids.copy_(torch.as_tensor(surv_spec.target_code_ids, dtype=torch.long))
        self.target_tail_ids.copy_(torch.as_tensor(surv_spec.target_tail_ids, dtype=torch.long))
        self.is_death_target.copy_(torch.as_tensor(surv_spec.is_death_target, dtype=torch.bool))
        if null_stats is not None and "null_log_haz" in null_stats:
            nlh = torch.as_tensor(null_stats["null_log_haz"], dtype=torch.float32)
            mean_log2 = (nlh.mean(dim=-1, keepdim=True) / _LN2).clamp(-20.0, 2.0)
            self.code_weight_bias.copy_(mean_log2)

    def forward_log2_hazards(self, h_sel: torch.Tensor) -> torch.Tensor:
        """Compute base-2 daily log-hazards ``[S, M, K]`` matching FEMR ``SurvivalCLMBRTask``."""
        s_len = h_sel.shape[0]
        h_in = (
            h_sel
            if torch.is_autocast_enabled(h_sel.device.type)
            else h_sel.to(self.final_layer.weight.dtype)
        )
        binned = self.final_layer(h_in).float().view(s_len, self.n_bins, self.dim - 1)
        ones = torch.ones((s_len, self.n_bins, 1), device=binned.device, dtype=torch.float32)
        total_reps = torch.cat([binned, ones], dim=-1)  # [S, K, dim]
        total_w = torch.cat(
            [self.code_weight.float(), self.code_weight_bias.float()], dim=-1
        )  # [M, dim]
        log2_haz = torch.einsum("skd,md->smk", total_reps, total_w)
        return log2_haz.clamp(-22.0, 7.0)

    def forward_loss(
        self, h: torch.Tensor, batch: PackedBatch, code_emb_weight: torch.Tensor | None = None
    ) -> torch.Tensor:
        """Compute exact FEMR base-2 piecewise-exponential survival NLL."""
        del code_emb_weight
        if (
            batch.surv_anc_idx is None
            or batch.surv_c_days is None
            or batch.surv_next_dt is None
            or batch.surv_anc_idx.numel() == 0
        ):
            return zero_params_touch(h, self)

        h_sel = h[0, batch.surv_anc_idx]
        log2_haz = self.forward_log2_hazards(h_sel)  # [S, M, K]
        k_bins = self.n_bins
        edges = self.edges
        h_max = float(edges[-1].item())

        with torch.no_grad():
            c_cap = batch.surv_c_days.float().clamp(min=1e-4, max=h_max).unsqueeze(-1)
            ndt = batch.surv_next_dt.float()
            ev_flag = torch.isfinite(ndt) & (ndt <= c_cap)
            tau = torch.where(ev_flag, ndt, c_cap).unsqueeze(-1)
            e0 = edges[:-1].view(1, 1, k_bins)
            e1 = edges[1:].view(1, 1, k_bins)
            expo = (torch.minimum(tau, e1) - e0).clamp(min=0.0)
            in_bin = ev_flag.unsqueeze(-1) & (tau > e0) & (tau <= e1)

        # Exact FEMR SurvivalTask / SurvivalCLMBRTask equations:
        #   event_loss    = -ln(2) * sum(log2_haz * is_event) / (S * M)
        #   survival_loss = sum(expo * 2^{log2_haz}) / (S * M)
        denom = float(max(1, log2_haz.shape[0] * log2_haz.shape[1]))
        event_loss = -_LN2 * (log2_haz * in_bin.float()).sum() / denom
        survival_loss = (expo * torch.exp2(log2_haz)).sum() / denom
        return event_loss + survival_loss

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
    """Paper-faithful MOTOR EHR foundation model with hierarchical ontology + PE survival head."""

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
        """Encode packed EHR sequences via hierarchical ontology embedding + causal backbone."""
        c_t = self.time_plr(batch.dt_min, batch.age_yrs) if self.time_plr is not None else None
        x0 = self.input_emb(batch, c_t)
        h = self.backbone.forward_packed(
            x0,
            time_min=batch.time_min,
            ts_pos_id=batch.ts_pos_id,
            cu_seqlens=batch.cu_seqlens,
            doc_ids=batch.doc_id,
            c_t=c_t,
            dt_min=batch.dt_min,
            is_prefix_1d=batch.is_prefix[0],
        )
        if return_x0:
            return h, x0
        return h

    def forward(
        self, batch: PackedBatch, *, surv_weight: float = 1.0
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """DDP-compatible pretraining forward entrypoint."""
        return self.pretrain_loss(batch, surv_weight=surv_weight)

    def pretrain_loss(
        self, batch: PackedBatch, *, surv_weight: float = 1.0
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Compute pure MOTOR time-to-event piecewise-exponential survival pretraining loss."""
        del surv_weight
        h = self.encode(batch)
        n_tok = float(int(((batch.code[0] != PAD_ID) & (~batch.is_prefix[0])).sum().item()))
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
            }
        loss_surv = self.surv_head.forward_loss(h, batch)
        ls = float(loss_surv.detach())
        return loss_surv, {
            "loss_total": ls,
            "loss_event": 0.0,
            "loss_code": 0.0,
            "loss_val": 0.0,
            "loss_dt": 0.0,
            "loss_surv": ls,
            "n_tok": n_tok,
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
