"""Paper-faithful Delphi-2M (Shmatko et al., Nature 2025; ``Delphi/model.py``).

Implements exact upstream Delphi-2M equations:
  1. Continuous ``DelphiAgeEncoding`` over ``age_days / 365.25`` (replacing discrete positions).
  2. Competing-risk exponential hazard logits ``log lambda_k`` (weight-tied ``lm_head``).
  3. Exact upstream ``mask_ties=True`` attention & untied-dt computation on simultaneous events.
  4. Exact joint next-event cross-entropy + waiting-time exponential NLL (``Delphi/model.py``):
       ``lse = -log(exp(-logsumexp(logits)) + t_min)`` (or ``logsumexp`` when ``t_min == 0``)
       ``ldt = -log(clamp(dt_days, min=1.0) + t_min)``
       ``loss_dt = mean(-(lse - exp(lse - ldt)))``
       ``loss = loss_ce + loss_dt``
  5. 1-pass analytical risk (excluding ``no-event`` padding from competing hazards) and exact
     Gillespie exponential trajectory rollout anchored at ``prediction_time``.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any, Literal, overload

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from apollo.core.errors import SpecError
from apollo.core.specs import BOS_ID, PAD_ID, UNK_ID, ModelSpec
from apollo.modeling.backbones import build_backbone
from apollo.modeling.embeddings import TimePLR
from apollo.modeling.objectives._utils import pow2_pad_len, zero_params_touch
from apollo.modeling.packing import PackedBatch, collate_packed


class DelphiAgeEncoding(nn.Module):
    """Exact Delphi-2M continuous sinusoidal age encoding (``Delphi/model.py`` lines 119-140)."""

    div_term: torch.Tensor

    def __init__(self, hidden_size: int) -> None:
        super().__init__()
        self.hidden_size = int(hidden_size)
        div_term = torch.exp(
            torch.arange(0, self.hidden_size, 2, dtype=torch.float32)
            * (-math.log(10000.0) / float(self.hidden_size))
        )
        self.register_buffer("div_term", div_term, persistent=False)
        self.linear = nn.Linear(self.hidden_size, self.hidden_size, bias=False)

    def forward(self, age_days: torch.Tensor) -> torch.Tensor:
        """Encode continuous ``age_days`` of shape ``[B, T]`` -> ``[B, T, H]``."""
        age_y = age_days.float().clamp(min=0.0, max=120.0 * 365.25).unsqueeze(-1) / 365.25
        angles = age_y * self.div_term.float()
        y = torch.zeros(
            (*age_days.shape, self.hidden_size), device=age_days.device, dtype=torch.float32
        )
        y[..., 0::2] = torch.sin(angles)
        y[..., 1::2] = torch.cos(angles)
        w_in = y if torch.is_autocast_enabled(y.device.type) else y.to(self.linear.weight.dtype)
        return self.linear(w_in)


class DelphiInputEmbedding(nn.Module):
    """Delphi-2M token + continuous age embedding (``x = wte(idx) + wae(age_days)``)."""

    def __init__(self, vocab_size: int, hidden_size: int) -> None:
        super().__init__()
        self.vocab_size = int(vocab_size)
        self.hidden_size = int(hidden_size)
        self.code_emb = nn.Embedding(self.vocab_size, self.hidden_size, padding_idx=PAD_ID)
        nn.init.normal_(self.code_emb.weight, mean=0.0, std=0.02)
        with torch.no_grad():
            self.code_emb.weight[PAD_ID].zero_()
        self.age_enc = DelphiAgeEncoding(self.hidden_size)

    def forward(self, batch: PackedBatch, c_t: torch.Tensor | None = None) -> torch.Tensor:
        """Compute ``wte(code) + wae(age_days)`` in autocast dtype on CUDA."""
        del c_t
        age_days = batch.age_days if batch.age_days is not None else (batch.age_yrs * 365.25)
        x = self.code_emb(batch.code) + self.age_enc(age_days)
        if x.is_cuda and torch.is_autocast_enabled("cuda"):
            x = x.to(torch.get_autocast_dtype("cuda"))
        return x


def _compute_delphi_tie_tensors(
    age_d: torch.Tensor, doc_id: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute exact upstream ``mask_ties=True`` tensors in pure vectorized GPU PyTorch (O(T)).

    Zero CPU transfers and zero Python loops: tracks within-document first age and previous
    distinct age group via ``torch.cummax`` on boundary indices.

    Returns:
        ``(tie_key_age [T], tie_tgt_age [T], tie_has_earlier [T], untied_dt_days [T-1])`` where
        ``tie_tgt_age[q]`` is the age of next target ``q+1`` (within the same doc),
        ``tie_has_earlier[q]`` is True iff some key ``kv <= q`` in the same doc has strictly
        different (earlier) age than ``tie_tgt_age[q]``, and ``untied_dt_days[q]`` measures
        ``tie_tgt_age[q] - last_untied_age[q]`` matching ``Delphi/model.py`` lines 264-266.
    """
    t_len = int(age_d.numel())
    dev = age_d.device
    if t_len == 0:
        empty_b = torch.zeros(0, dtype=torch.bool, device=dev)
        return age_d, age_d, empty_b, age_d.new_zeros(0)

    same_next = torch.zeros(t_len, dtype=torch.bool, device=dev)
    if t_len > 1:
        same_next[:-1] = doc_id[:-1] == doc_id[1:]
    tie_tgt_age = torch.empty_like(age_d)
    if t_len > 1:
        tie_tgt_age[:-1] = torch.where(same_next[:-1], age_d[1:], age_d[:-1])
    tie_tgt_age[-1] = age_d[-1]

    idx = torch.arange(t_len, device=dev, dtype=torch.long)
    is_new_doc = torch.ones(t_len, dtype=torch.bool, device=dev)
    is_new_grp = torch.ones(t_len, dtype=torch.bool, device=dev)
    if t_len > 1:
        diff_doc = doc_id[1:] != doc_id[:-1]
        is_new_doc[1:] = diff_doc
        is_new_grp[1:] = diff_doc | (age_d[1:] != age_d[:-1])

    doc_start = torch.cummax(torch.where(is_new_doc, idx, 0), dim=0).values
    grp_start = torch.cummax(torch.where(is_new_grp, idx, 0), dim=0).values

    first_age = age_d[doc_start]
    has_prev_distinct = grp_start > doc_start
    prev_distinct_age = age_d[(grp_start - 1).clamp(min=0)]

    cur_untied = tie_tgt_age != age_d
    prev_untied = (~cur_untied) & has_prev_distinct & (tie_tgt_age != prev_distinct_age)
    has_earlier = cur_untied | prev_untied | (first_age != tie_tgt_age)
    last_untied = torch.where(
        cur_untied, age_d, torch.where(prev_untied, prev_distinct_age, first_age)
    )
    untied_dt = (
        (tie_tgt_age[:-1] - last_untied[:-1]).clamp(min=0.0) if t_len > 1 else age_d.new_zeros(0)
    )
    return age_d, tie_tgt_age, has_earlier, untied_dt


def _delphi_ce_dt_sum_chunk(
    h_chunk: torch.Tensor,
    tgt_chunk: torch.Tensor,
    dt_chunk: torch.Tensor,
    mask_chunk: torch.Tensor,
    lm_weight: torch.Tensor,
    t_min: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Summed FP32 Delphi CE + exponential waiting-time NLL for gradient-checkpointed chunks."""
    hw = h_chunk if torch.is_autocast_enabled(h_chunk.device.type) else h_chunk.to(lm_weight.dtype)
    lk = F.linear(hw, lm_weight).float()
    lk[:, PAD_ID] = -1e9
    lk[:, BOS_ID] = -1e9
    ce_sum = F.cross_entropy(lk, tgt_chunk, reduction="sum")

    lse_raw = torch.logsumexp(lk, dim=-1).clamp(-30.0, 30.0)
    t_min_f = float(t_min)
    if t_min_f > 0.0:
        lse = -torch.logaddexp(-lse_raw, lk.new_tensor(math.log(t_min_f)))
    else:
        lse = lse_raw

    dt = dt_chunk.float().clamp(min=1.0)
    ldt = -torch.log(dt + max(0.0, t_min_f))
    loss_dt_vec = -(lse - torch.exp((lse - ldt).clamp(max=20.0)))
    dt_sum = (loss_dt_vec * mask_chunk.float()).sum()
    return ce_sum, dt_sum


def delphi_competing_risk_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    dt_days: torch.Tensor,
    *,
    t_min: float = 1.0,
    ignore_token_ids: tuple[int, ...] = (PAD_ID, BOS_ID),
    dt_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact Delphi-2M ``loss_ce + loss_dt`` competing-risk exponential hazard loss.

    Supports both ``t_min > 0`` (exact Nature 2025 formula via ``-logaddexp(-lse_raw, log(t_min))``)
    and ``t_min == 0.0`` (upstream ``Delphi/train.py:63``, avoiding large-vocab vanishing gradients
    on ``loss_dt`` while clamping ``dt >= 1.0``).
    """
    if logits.shape[0] == 0:
        zero = logits.sum() * 0.0
        return zero, zero, zero

    masked = logits.float().clone()
    for tid in ignore_token_ids:
        if 0 <= tid < masked.shape[-1]:
            masked[:, tid] = -1e9

    loss_ce = F.cross_entropy(masked, targets, reduction="mean")

    lse_raw = torch.logsumexp(masked, dim=-1).clamp(-30.0, 30.0)
    t_min_f = float(t_min)
    if t_min_f > 0.0:
        log_tmin = torch.tensor(math.log(t_min_f), device=logits.device)
        lse = -torch.logaddexp(-lse_raw, log_tmin)
    else:
        lse = lse_raw

    dt = dt_days.float().clamp(min=1.0)
    ldt = -torch.log(dt + max(0.0, t_min_f))
    loss_dt_vec = -(lse - torch.exp((lse - ldt).clamp(max=20.0)))
    if dt_mask is not None:
        m_f = dt_mask.float()
        denom = m_f.sum()
        if float(denom.item()) > 0.0:
            loss_dt = (loss_dt_vec * m_f).sum() / denom
        else:
            loss_dt = loss_dt_vec.sum() * 0.0
    else:
        loss_dt = loss_dt_vec.mean()
    return loss_ce + loss_dt, loss_ce, loss_dt


class DelphiFoundationModel(nn.Module):
    """Paper-faithful Delphi-2M competing-risk exponential-hazard EHR foundation model."""

    def __init__(self, spec: ModelSpec) -> None:
        super().__init__()
        if spec.backbone == "hybrid_gdn2":
            raise SpecError(
                "DelphiFoundationModel requires backbone='causal_transformer' because "
                "GatedDeltaNet2 layers do not support Delphi simultaneous same-age tie masking"
            )
        self.spec = spec
        self.time_plr: TimePLR | None = (
            TimePLR(d_c=spec.time_dim)
            if (spec.backbone == "hybrid_gdn2" and spec.use_ada_rmsnorm)
            else None
        )
        self.input_emb = DelphiInputEmbedding(spec.vocab_size, spec.hidden_size)
        self.backbone = build_backbone(spec)
        self.lm_head = nn.Linear(spec.hidden_size, spec.vocab_size, bias=False)
        if not spec.untie_lm_head:
            self.lm_head.weight = self.input_emb.code_emb.weight
        else:
            nn.init.normal_(self.lm_head.weight, mean=0.0, std=0.02)
        self.surv_head: nn.Module | None = None

    @property
    def no_event_token_id(self) -> int:
        """Token ID for Delphi's ``no-event`` gap-padding token."""
        base = (
            self.spec.base_vocab_size if self.spec.base_vocab_size > 0 else self.spec.vocab_size - 1
        )
        return min(base, self.spec.vocab_size - 1)

    @overload
    def encode(
        self,
        batch: PackedBatch,
        *,
        return_x0: Literal[False] = False,
        mask_ties: bool = False,
    ) -> torch.Tensor: ...

    @overload
    def encode(
        self,
        batch: PackedBatch,
        *,
        return_x0: Literal[True],
        mask_ties: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]: ...

    def encode(
        self,
        batch: PackedBatch,
        *,
        return_x0: bool = False,
        mask_ties: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """Encode packed trajectories using continuous ``AgeEncoding`` (no discrete RoPE)."""
        c_t = self.time_plr(batch.dt_min, batch.age_yrs) if self.time_plr is not None else None
        x0 = self.input_emb(batch, c_t)
        tie_key_age: torch.Tensor | None = None
        tie_tgt_age: torch.Tensor | None = None
        tie_has_earlier: torch.Tensor | None = None
        if mask_ties:
            age_d = batch.age_days[0] if batch.age_days is not None else (batch.age_yrs[0] * 365.25)
            tie_key_age, tie_tgt_age, tie_has_earlier, _ = _compute_delphi_tie_tensors(
                age_d, batch.doc_id
            )
        h = self.backbone.forward_packed(
            x0,
            time_min=batch.time_min,
            ts_pos_id=batch.position_ids,
            cu_seqlens=batch.cu_seqlens,
            doc_ids=batch.doc_id,
            c_t=c_t,
            dt_min=batch.dt_min,
            is_prefix_1d=batch.is_prefix[0],
            tie_key_age=tie_key_age,
            tie_tgt_age=tie_tgt_age,
            tie_has_earlier=tie_has_earlier,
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
        """Compute exact Delphi-2M ``loss_ce + loss_dt`` with upstream ``mask_ties=True``."""
        del surv_weight
        age_d = batch.age_days[0] if batch.age_days is not None else (batch.age_yrs[0] * 365.25)
        tie_key_age, tie_tgt_age, tie_has_earlier, untied_dt = _compute_delphi_tie_tensors(
            age_d, batch.doc_id
        )
        c_t = self.time_plr(batch.dt_min, batch.age_yrs) if self.time_plr is not None else None
        x0 = self.input_emb(batch, c_t)
        h = self.backbone.forward_packed(
            x0,
            time_min=batch.time_min,
            ts_pos_id=batch.position_ids,
            cu_seqlens=batch.cu_seqlens,
            doc_ids=batch.doc_id,
            c_t=c_t,
            dt_min=batch.dt_min,
            is_prefix_1d=batch.is_prefix[0],
            tie_key_age=tie_key_age,
            tie_tgt_age=tie_tgt_age,
            tie_has_earlier=tie_has_earlier,
        )

        h_in = h[0, :-1]
        tgt = batch.code[0, 1:]
        keep = (tgt != PAD_ID) & (batch.position_ids[0, 1:] != 0) & (~batch.is_prefix[0, 1:])
        n_k = int(keep.sum().item())
        if n_k == 0:
            zero = zero_params_touch(h, self.lm_head)
            return zero, {
                "loss_total": 0.0,
                "loss_event": 0.0,
                "loss_code": 0.0,
                "loss_val": 0.0,
                "loss_dt": 0.0,
                "loss_surv": 0.0,
                "n_tok": 0.0,
            }

        h_sel = h_in[keep]
        tgt_sel = tgt[keep]
        dt_sel = untied_dt[keep]
        # Mask BOS -> first_event (no strictly earlier token) out of loss_dt so spurious dt=0
        # at trajectory start cannot inflate total hazard.
        dt_mask = tie_has_earlier[:-1][keep]

        # Chunk along token dimension to avoid 25+ GB FP32 [T, V] peak at large hospital vocabs
        chunk_sz = 4096
        if n_k <= chunk_sz:
            h_w = (
                h_sel
                if torch.is_autocast_enabled(h_sel.device.type)
                else h_sel.to(self.lm_head.weight.dtype)
            )
            logits_k = self.lm_head(h_w)
            loss_tot, loss_ce, loss_dt = delphi_competing_risk_loss(
                logits_k,
                tgt_sel,
                dt_sel,
                t_min=self.spec.delphi_t_min_days,
                dt_mask=dt_mask,
            )
        else:
            ce_acc = h_sel.new_zeros((), dtype=torch.float32)
            dt_acc = h_sel.new_zeros((), dtype=torch.float32)
            use_ckpt = torch.is_grad_enabled() and (
                h_sel.requires_grad or self.lm_head.weight.requires_grad
            )
            for s0 in range(0, n_k, chunk_sz):
                s1 = min(n_k, s0 + chunk_sz)
                if use_ckpt:
                    c_ce_sum, c_dt_sum = checkpoint(
                        _delphi_ce_dt_sum_chunk,
                        h_sel[s0:s1],
                        tgt_sel[s0:s1],
                        dt_sel[s0:s1],
                        dt_mask[s0:s1],
                        self.lm_head.weight,
                        self.spec.delphi_t_min_days,
                        use_reentrant=False,
                    )
                else:
                    c_ce_sum, c_dt_sum = _delphi_ce_dt_sum_chunk(
                        h_sel[s0:s1],
                        tgt_sel[s0:s1],
                        dt_sel[s0:s1],
                        dt_mask[s0:s1],
                        self.lm_head.weight,
                        self.spec.delphi_t_min_days,
                    )
                ce_acc = ce_acc + c_ce_sum
                dt_acc = dt_acc + c_dt_sum
            loss_ce = ce_acc / float(n_k)
            loss_dt = dt_acc / dt_mask.float().sum().clamp(min=1.0)
            loss_tot = loss_ce + loss_dt

        return loss_tot, {
            "loss_total": float(loss_tot.detach()),
            "loss_event": float(loss_tot.detach()),
            "loss_code": float(loss_ce.detach()),
            "loss_val": 0.0,
            "loss_dt": float(loss_dt.detach()),
            "loss_surv": float(loss_dt.detach()),
            "n_tok": float(n_k),
        }

    @torch.no_grad()
    def predict_zeroshot_risk(
        self,
        batch: PackedBatch,
        *,
        horizon_days: float,
        competing: bool = False,
        death_ids: list[int] | set[int] | None = None,
        target_codes: Sequence[int] | None = None,
    ) -> torch.Tensor:
        """1-pass analytical risk from exponential rates ``lambda_k = exp(z_k)``.

        Excludes ``PAD``, ``BOS``, and ``no_event_token_id`` from competing hazards so padding
        tokens never steal competing-risk probability mass. When ``target_codes`` is provided,
        sums cause-specific hazards across deduplicated ``target_codes`` *inside* the
        competing-risk integral and returns ``[B]``; otherwise returns ``[B, V]``.
        """
        dev = batch.code.device
        with torch.amp.autocast(
            device_type=dev.type, dtype=torch.bfloat16, enabled=(dev.type == "cuda")
        ):
            h = self.encode(batch, mask_ties=False)
        h_last = h[0, batch.last_idx]
        logits = self.lm_head(h_last.to(self.lm_head.weight.dtype)).float()
        logits[:, PAD_ID] = -1e9
        logits[:, BOS_ID] = -1e9
        if logits.shape[-1] > 3:
            logits[:, UNK_ID] = -1e9
        no_ev = self.no_event_token_id
        if 0 <= no_ev < logits.shape[-1]:
            logits[:, no_ev] = -1e9
        lam = torch.exp(logits.clamp(-25.0, 5.0))
        if 0 <= no_ev < lam.shape[-1]:
            lam[:, no_ev] = 0.0
        lam[:, PAD_ID] = 0.0
        lam[:, BOS_ID] = 0.0
        if lam.shape[-1] > 3:
            lam[:, UNK_ID] = 0.0

        t_hor = float(horizon_days)
        if not math.isfinite(t_hor):
            raise SpecError(f"horizon_days must be finite, got {horizon_days!r}")
        if t_hor <= 0.0:
            if target_codes is not None:
                return torch.zeros(lam.shape[0], device=lam.device, dtype=torch.float32)
            return torch.zeros_like(lam)
        dt = t_hor
        if target_codes is not None:
            valid_t = sorted(
                {int(c) for c in target_codes if 3 <= int(c) < lam.shape[-1] and int(c) != no_ev}
            )
            if not valid_t:
                raise SpecError(
                    f"Delphi target_codes={list(target_codes)} matched 0 valid clinical tokens "
                    f"(vocab_size={lam.shape[-1]})"
                )
            lam_cause = lam[:, valid_t].sum(dim=-1)
            if competing:
                if death_ids:
                    t_set = set(valid_t)
                    comp_d = sorted(
                        {
                            int(c)
                            for c in death_ids
                            if 3 <= int(c) < lam.shape[-1]
                            and int(c) != no_ev
                            and int(c) not in t_set
                        }
                    )
                    lam_comp = lam[:, comp_d].sum(dim=-1) if comp_d else torch.zeros_like(lam_cause)
                    lam_tot = (lam_cause + lam_comp).clamp(min=1e-12)
                else:
                    lam_tot = lam.sum(dim=-1).clamp(min=1e-12)
                return ((lam_cause / lam_tot) * (-torch.expm1(-lam_tot * dt))).clamp(0.0, 1.0)
            return (-torch.expm1(-lam_cause * dt)).clamp(0.0, 1.0)

        if competing:
            if death_ids:
                valid_d = sorted(
                    {int(c) for c in death_ids if 3 <= int(c) < lam.shape[-1] and int(c) != no_ev}
                )
                lam_d = (
                    lam[:, valid_d].sum(dim=-1, keepdim=True)
                    if valid_d
                    else torch.zeros_like(lam[:, :1])
                )
                # Exclude death targets from competing against themselves (otherwise lam + lam_d
                # = 2 * lam_d caps zero-shot mortality at 0.50).
                is_d = torch.zeros(lam.shape[-1], dtype=torch.bool, device=lam.device)
                if valid_d:
                    is_d[valid_d] = True
                lam_tot = torch.where(is_d.unsqueeze(0), lam_d, lam + lam_d).clamp(min=1e-12)
                cif = (lam / lam_tot) * (-torch.expm1(-lam_tot * dt))
                return cif.clamp(0.0, 1.0)
            lam_tot = lam.sum(dim=-1, keepdim=True).clamp(min=1e-12)
            cif = (lam / lam_tot) * (-torch.expm1(-lam_tot * dt))
            return cif.clamp(0.0, 1.0)
        return (-torch.expm1(-lam * dt)).clamp(0.0, 1.0)

    @torch.no_grad()
    def generate(
        self,
        prefix_item: dict[str, Any],
        *,
        max_new_events: int = 32,
        max_age_days: float = 85.0 * 365.25,
        death_ids: set[int] | list[int] | None = None,
        no_repeat: bool = True,
        max_context_len: int | None = None,
    ) -> dict[str, Any]:
        """Exact Delphi-2M Gillespie competing-risk exponential trajectory rollout."""
        was_training = self.training
        self.eval()
        dev = next(self.parameters()).device
        death_set = {int(c) for c in (death_ids or ())}
        max_ctx = int(max_context_len or self.spec.max_position_embeddings)

        codes = [int(x) for x in np.asarray(prefix_item["code"]).tolist()]
        if "age_days" in prefix_item:
            age_d = [float(x) for x in np.asarray(prefix_item["age_days"]).tolist()]
        else:
            age_d = [float(x) * 365.25 for x in np.asarray(prefix_item["age_yrs"]).tolist()]
        is_pref = [bool(x) for x in np.asarray(prefix_item["is_prefix"]).tolist()]
        pred_gap_days = max(0.0, float(prefix_item.get("pred_gap_min", 0.0)) / 1440.0)
        start_age = (age_d[-1] if age_d else 0.0) + pred_gap_days
        gen_events: list[dict[str, Any]] = []
        stopped = False

        for _ in range(int(max_new_events)):
            if len(codes) >= max_ctx:
                keep_tail = max_ctx - 1
                codes = [codes[0], *codes[-keep_tail:]]
                age_d = [age_d[0], *age_d[-keep_tail:]]
                is_pref = [True, *([False] * keep_tail)]

            ln = len(codes)
            age_arr = np.array(age_d, dtype=np.float32)
            t_min = np.maximum(0.0, (age_arr - age_arr[0]) * 1440.0).astype(np.float32)
            item = {
                "code": np.array(codes, dtype=np.int64),
                "num_q": np.zeros(ln, dtype=np.float32),
                "num_z": np.zeros(ln, dtype=np.float32),
                "has_num": np.zeros(ln, dtype=np.float32),
                "age_yrs": (age_arr / 365.25).astype(np.float32),
                "age_days": age_arr,
                "dt_min": np.zeros(ln, dtype=np.float32),
                "time_min": t_min,
                "ts_pos_id": np.arange(ln, dtype=np.int64),
                "is_prefix": np.array(is_pref, dtype=bool),
                "patient_feats": np.zeros(5, dtype=np.float32),
            }
            pad_len = pow2_pad_len(ln, min_pad=128, max_pad=max_ctx)
            batch = collate_packed([item], fixed_total_len=pad_len).to(dev)
            with torch.amp.autocast(
                device_type=dev.type, dtype=torch.bfloat16, enabled=(dev.type == "cuda")
            ):
                h = self.encode(batch, mask_ties=False)
            h_last = h[0, batch.last_idx]
            logits = self.lm_head(h_last.to(self.lm_head.weight.dtype)).float()[0]
            logits[PAD_ID] = -float("inf")
            logits[BOS_ID] = -float("inf")
            if logits.numel() > 3:
                logits[UNK_ID] = -float("inf")
            if no_repeat:
                no_ev = self.no_event_token_id
                for prev_c in codes:
                    if prev_c != no_ev and 0 <= prev_c < logits.numel():
                        logits[prev_c] = -float("inf")

            u = torch.rand_like(logits).clamp(min=1e-7, max=1.0 - 1e-7)
            t_draws = (-torch.exp(-logits.clamp(-25.0, 5.0)) * torch.log(u)).clamp(
                min=0.0, max=365.25 * 80.0
            )
            t_draws = torch.where(torch.isfinite(logits), t_draws, torch.full_like(t_draws, 1e9))
            min_dt, next_cid_t = torch.min(t_draws, dim=0)
            dt_val = float(min_dt.item())
            next_cid = int(next_cid_t.item())
            next_age = age_d[-1] + dt_val
            if next_age > float(max_age_days):
                break
            codes.append(next_cid)
            age_d.append(next_age)
            is_pref.append(False)
            if next_age >= start_age:
                gen_events.append(
                    {
                        "code": next_cid,
                        "dt_days": dt_val,
                        "age_days": next_age,
                    }
                )
            if next_cid in death_set:
                stopped = True
                break

        if was_training:
            self.train()
        return {
            "generated_events": gen_events,
            "stopped_by_death": stopped,
            "total_elapsed_days": max(0.0, (age_d[-1] - start_age)) if age_d else 0.0,
        }
