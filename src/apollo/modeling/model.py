"""Unified Architecture v2 EHR Foundation Model (continuous-time generative + PE survival)."""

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
from apollo.core.specs import BOS_ID, PAD_ID, UNK_ID, ModelSpec
from apollo.data.builder import midrank_quantile, q_probs_for_grid_len
from apollo.data.store import compute_causal_within_code_delta
from apollo.modeling.backbones import build_backbone
from apollo.modeling.backbones.causal_transformer import SwiGLU
from apollo.modeling.embeddings import ContinuousInputEmbedding, RMSNorm, TimePLR
from apollo.modeling.objectives._utils import (
    chunked_lm_cross_entropy_sum,
    pow2_pad_len,
    zero_params_touch,
)
from apollo.modeling.objectives.unified_gen_surv import (
    ApolloQuerySurvHead,
    HLGaussNumericHead,
    HurdleHLGaussDtHead,
    UnifiedPESurvivalHead,
)
from apollo.modeling.packing import PackedBatch, collate_packed


def _quintile_stratum_from_q(q_v: float) -> int:
    """Map quantile ``q in [0, 1]`` to 5-stratum ID matching ``SurvivalTargetSpec``."""
    return 1 + int(q_v >= 0.10) + int(q_v >= 0.25) + int(q_v >= 0.75) + int(q_v >= 0.90)


def _z_to_quantile(
    cid: int,
    z_val: float,
    numeric_stats: dict[int, tuple[float, float, NDArray[np.float64]]] | None,
) -> float:
    """Map sampled robust z-score ``z_val`` to empirical quantile ``q in [0, 1]``.

    Uses tie-centered mid-rank interpolation on the stored empirical quantile grid
    ``(median, iqr, q_grid)`` clamped to the empirical support ``[q_grid[0], q_grid[-1]]`` so
    skewed, constant, zero-inflated, and right-capped labs match training quantiles and
    Rao-Blackwell analytic intervals; falls back to Gaussian ``Phi(1.349 z)`` only when
    empirical stats are absent.
    """
    if numeric_stats is not None:
        st = numeric_stats.get(int(cid))
        if st is not None:
            med, iqr, q_grid = st
            if q_grid.size >= 2 and math.isfinite(med) and math.isfinite(iqr) and iqr > 0.0:
                raw_v = med + float(z_val) * iqr
                probs = q_probs_for_grid_len(q_grid.size)
                return float(midrank_quantile(raw_v, q_grid, probs, clamp_to_grid=True))
    return 0.5 * (1.0 + math.erf((float(z_val) * 1.349) / math.sqrt(2.0)))


def _empirical_tail_u_overrides(
    cid: int,
    *,
    numeric_stats: dict[int, tuple[float, float, NDArray[np.float64]]] | None,
    low_q_thresh: float,
    high_q_thresh: float,
) -> tuple[float | None, float | None]:
    """Invert empirical ``q_grid`` at ``low_q_thresh`` / ``high_q_thresh`` into ``u = asinh(z)``.

    Returns ``-inf`` / ``+inf`` sentinels when boundary plateaus make the quantile tail empty or
    universal under clamped mid-rank semantics (matching ``_z_to_quantile`` and store labels).
    """
    if numeric_stats is None:
        return None, None
    st = numeric_stats.get(int(cid))
    if st is None:
        return None, None
    med, iqr, q_grid = st
    if q_grid.size < 2 or not (math.isfinite(med) and math.isfinite(iqr) and iqr > 0.0):
        return None, None
    probs = q_probs_for_grid_len(q_grid.size)
    q_min = float(midrank_quantile(float(q_grid[0]), q_grid, probs, clamp_to_grid=True))
    q_max = float(midrank_quantile(float(q_grid[-1]), q_grid, probs, clamp_to_grid=True))

    lo_t = float(low_q_thresh)
    if q_min > lo_t:
        u_lo = -float("inf")
    elif q_max <= lo_t:
        u_lo = float("inf")
    else:
        raw_lo = float(np.interp(lo_t, probs, q_grid))
        u_lo = math.asinh((raw_lo - med) / iqr)

    hi_t = float(high_q_thresh)
    if q_max < hi_t:
        u_hi = float("inf")
    elif q_min >= hi_t:
        u_hi = -float("inf")
    else:
        raw_hi = float(np.interp(hi_t, probs, q_grid))
        u_hi = math.asinh((raw_hi - med) / iqr)

    return u_lo, u_hi


def _empirical_quintile_partition(
    cid: int,
    *,
    numeric_stats: dict[int, tuple[float, float, NDArray[np.float64]]] | None,
) -> tuple[tuple[float, float, float, float], tuple[float, float, int, int]] | None:
    """Return ``((u10, u25, u75, u90), (u_min, u_max, s_min, s_max))`` for empirical quintiles."""
    if numeric_stats is None:
        return None
    st = numeric_stats.get(int(cid))
    if st is None:
        return None
    med, iqr, q_grid = st
    if q_grid.size < 2 or not (math.isfinite(med) and math.isfinite(iqr) and iqr > 0.0):
        return None
    probs = q_probs_for_grid_len(q_grid.size)
    qs = (0.10, 0.25, 0.75, 0.90)
    us = tuple(math.asinh((float(np.interp(p, probs, q_grid)) - med) / iqr) for p in qs)
    u_min = math.asinh((float(q_grid[0]) - med) / iqr)
    u_max = math.asinh((float(q_grid[-1]) - med) / iqr)
    q_min = float(midrank_quantile(float(q_grid[0]), q_grid, probs, clamp_to_grid=True))
    q_max = float(midrank_quantile(float(q_grid[-1]), q_grid, probs, clamp_to_grid=True))
    s_min = _quintile_stratum_from_q(q_min)
    s_max = _quintile_stratum_from_q(q_max)
    return (us[0], us[1], us[2], us[3]), (u_min, u_max, s_min, s_max)


def _empirical_quintile_u_edges(
    cid: int,
    *,
    numeric_stats: dict[int, tuple[float, float, NDArray[np.float64]]] | None,
) -> tuple[float, float, float, float] | None:
    """Invert empirical ``q_grid`` at ``(0.10, 0.25, 0.75, 0.90)`` into ``u = asinh(z)``."""
    part = _empirical_quintile_partition(cid, numeric_stats=numeric_stats)
    return None if part is None else part[0]


class ApolloFoundationModel(nn.Module):
    """Unified Architecture v2/v3 continuous-time generative and competing-risk survival FM."""

    def __init__(self, spec: ModelSpec) -> None:
        super().__init__()
        self.spec = spec
        self.time_plr = TimePLR(d_c=spec.time_dim)
        self.input_emb = ContinuousInputEmbedding(
            spec.vocab_size,
            spec.hidden_size,
            time_dim=spec.time_dim,
            film_alpha_beta=spec.film_alpha_beta,
            use_code_cond_num=spec.use_obj_num_v3,
        )
        self.backbone = build_backbone(spec)

        use_lm_bridge = (
            spec.use_deep_x0_bridge if spec.use_lm_bridge is None else bool(spec.use_lm_bridge)
        )
        if use_lm_bridge:
            self.lm_bridge_norm: RMSNorm | None = RMSNorm(spec.hidden_size, eps=spec.rms_norm_eps)
            self.lm_bridge: SwiGLU | None = SwiGLU(
                spec.hidden_size, spec.hidden_size, dropout=spec.dropout
            )
            nn.init.zeros_(self.lm_bridge.w_down.weight)
            self.lm_bias: nn.Parameter | None = nn.Parameter(
                torch.zeros(spec.vocab_size, dtype=torch.float32)
            )
        else:
            self.lm_bridge_norm = None
            self.lm_bridge = None
            self.register_parameter("lm_bias", None)

        self.lm_head = nn.Linear(spec.hidden_size, spec.vocab_size, bias=False)
        if not spec.untie_lm_head:
            self.lm_head.weight = self.input_emb.code_emb.weight
        else:
            nn.init.normal_(self.lm_head.weight, mean=0.0, std=0.02)

        if spec.val_head_target == "quantile":
            self.val_head = HLGaussNumericHead(
                spec.hidden_size,
                n_bins=spec.num_hl_bins,
                v_min=0.0,
                v_max=1.0,
                sigma_ratio=0.75,
                huber_weight=0.0,
                target_space="quantile",
            )
        elif spec.use_obj_num_v3:
            self.val_head = HLGaussNumericHead(
                spec.hidden_size,
                n_bins=spec.num_hl_bins,
                v_min=-3.75,
                v_max=3.75,
                sigma_ratio=0.50,
                huber_weight=0.25,
                target_space="asinh_z",
            )
        else:
            self.val_head = HLGaussNumericHead(spec.hidden_size, n_bins=spec.num_hl_bins)
        if spec.use_gen_dt:
            self.dt_gen_head: HurdleHLGaussDtHead | None = HurdleHLGaussDtHead(
                spec.hidden_size, n_bins=spec.dt_hl_bins
            )
            self.next_t_proj: nn.Linear | None = nn.Linear(
                spec.time_dim, spec.hidden_size, bias=False
            )
            nn.init.zeros_(self.next_t_proj.weight)
        else:
            self.dt_gen_head = None
            self.next_t_proj = None

        if spec.use_survival_head and spec.surv_n_targets > 0:
            if spec.use_query_surv:
                self.surv_head: UnifiedPESurvivalHead | ApolloQuerySurvHead | None = (
                    ApolloQuerySurvHead(
                        spec.hidden_size,
                        vocab_size=spec.vocab_size,
                        n_targets=spec.surv_n_targets,
                        time_cond_dim=spec.time_dim,
                        edges_days=spec.surv_edges_days,
                        rank=spec.surv_rank,
                        n_queries=spec.query_surv_n_queries,
                        d_q=spec.query_surv_dq,
                        d_v=spec.query_surv_dv,
                        n_tail_roles=6 if spec.surv_val_quintiles else 5,
                        soft_code_emb_grad=0.2 if spec.use_obj_num_v3 else 0.0,
                        log_haz_min=-25.0 if spec.use_obj_num_v3 else -15.0,
                        open_vocab=spec.surv_open_vocab,
                        open_vocab_weight=spec.query_surv_open_vocab_weight,
                        open_vocab_neg=spec.query_surv_open_vocab_neg,
                        gated_interaction=spec.query_surv_gated_interaction,
                    )
                )
            else:
                self.surv_head = UnifiedPESurvivalHead(
                    spec.hidden_size,
                    n_targets=spec.surv_n_targets,
                    edges_days=spec.surv_edges_days,
                    rank=spec.surv_rank,
                    soft_code_emb_grad=0.2 if spec.use_obj_num_v3 else 0.0,
                    log_haz_min=-25.0 if spec.use_obj_num_v3 else -15.0,
                )
        else:
            self.surv_head = None

    @overload
    def encode(self, batch: PackedBatch, *, return_x0: Literal[False] = False) -> torch.Tensor: ...

    @overload
    def encode(
        self, batch: PackedBatch, *, return_x0: Literal[True]
    ) -> tuple[torch.Tensor, torch.Tensor]: ...

    def encode(
        self, batch: PackedBatch, *, return_x0: bool = False
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """Encode a packed EHR batch into top-layer contextual hidden states ``[1, T, H]``."""
        c_t = self.time_plr(batch.dt_min, batch.age_yrs)
        x0 = self.input_emb(batch, c_t)
        age_days = (
            batch.age_days
            if batch.age_days is not None
            else (batch.age_yrs * 365.25 if self.spec.use_age_rope else None)
        )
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
        self,
        batch: PackedBatch,
        *,
        surv_weight: float = 1.0,
        return_metrics: bool = True,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Forward entrypoint for DDP-compatible pretraining loss computation."""
        return self.pretrain_loss(batch, surv_weight=surv_weight, return_metrics=return_metrics)

    def pretrain_loss(
        self,
        batch: PackedBatch,
        *,
        surv_weight: float = 1.0,
        return_metrics: bool = True,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Compute exact two-term strictly proper pretraining loss ``L_event + w * L_surv``."""
        is_qsurv = isinstance(self.surv_head, ApolloQuerySurvHead)
        if is_qsurv:
            h, x0 = self.encode(batch, return_x0=True)
        else:
            h = self.encode(batch)
            x0 = None
        h_in = h[0, :-1]
        tgt_code = batch.code[0, 1:]
        keep = (tgt_code != PAD_ID) & (batch.position_ids[0, 1:] != 0) & (~batch.is_prefix[0, 1:])
        n_k = int(keep.sum().item())
        if n_k == 0:
            zero = zero_params_touch(
                h,
                self.lm_head,
                self.lm_bridge_norm,
                self.lm_bridge,
                self.lm_bias,
                self.val_head,
                self.dt_gen_head,
                self.next_t_proj,
                self.surv_head,
            )
            return zero, {
                "loss_total": 0.0,
                "loss_event": 0.0,
                "loss_code": 0.0,
                "loss_val": 0.0,
                "loss_dt": 0.0,
                "loss_surv": 0.0,
                "loss_surv_core": 0.0,
                "loss_surv_tail": 0.0,
                "n_tok": 0.0,
            }

        denom_k = float(n_k)
        h_k = h_in[keep]
        c_k = tgt_code[keep]
        dt_k = batch.dt_min[0, 1:][keep]
        v3_obj = bool(self.spec.use_obj_num_v3)

        if self.dt_gen_head is not None and self.next_t_proj is not None:
            age_k = batch.age_yrs[0, 1:][keep]
            loss_dt = (
                float(self.spec.dt_loss_weight)
                * (self.dt_gen_head.forward_loss_sum(h_k, dt_k) / denom_k)
            )
            c_next = self.time_plr(dt_k, age_k)
            c_in = (
                c_next
                if torch.is_autocast_enabled(c_next.device.type)
                else c_next.to(self.next_t_proj.weight.dtype)
            )
            h_code = h_k + self.next_t_proj(c_in).to(h_k.dtype)
        else:
            loss_dt = h_k.sum() * 0.0
            h_code = h_k

        if self.lm_bridge is not None and self.lm_bridge_norm is not None:
            h_lm = h_code + self.lm_bridge(self.lm_bridge_norm(h_code)).to(h_code.dtype)
        else:
            h_lm = h_code

        if v3_obj:
            w_ce = torch.where(dt_k.float() <= 0.0, 0.25, 1.0)
            loss_code = chunked_lm_cross_entropy_sum(
                self.lm_head, h_lm, c_k, bias=self.lm_bias, weights=w_ce
            ) / w_ce.sum().clamp(min=1e-6)
        else:
            loss_code = (
                chunked_lm_cross_entropy_sum(self.lm_head, h_lm, c_k, bias=self.lm_bias) / denom_k
            )

        has_v_in_k = batch.has_num[0, 1:][keep] > 0.5
        n_num = int(has_v_in_k.sum().item())
        if n_num > 0:
            c_raw = self.input_emb.code_emb(c_k[has_v_in_k])
            if v3_obj:
                c_emb = 0.2 * c_raw + 0.8 * c_raw.detach()
                h_val = h_code[has_v_in_k]
            else:
                c_emb = c_raw.detach()
                h_val = h_k[has_v_in_k]
            num_tgt = (
                batch.num_q[0, 1:][keep][has_v_in_k]
                if self.spec.val_head_target == "quantile"
                else batch.num_z[0, 1:][keep][has_v_in_k]
            )
            dt0_w = float(self.spec.val_dt0_weight)
            if dt0_w != 1.0:
                w_val = torch.where(dt_k[has_v_in_k].float() <= 0.0, dt0_w, 1.0)
                loss_val_sum = self.val_head.forward_loss_sum(
                    h_val, c_emb, num_tgt, weights=w_val
                )
                val_denom = w_val.sum().clamp(min=1e-6)
            else:
                loss_val_sum = self.val_head.forward_loss_sum(h_val, c_emb, num_tgt)
                val_denom = float(n_num)
            loss_val_per_num = (
                float(loss_val_sum.detach()) / float(val_denom) if return_metrics else 0.0
            )
            if v3_obj:
                loss_val = float(self.spec.val_loss_weight) * (loss_val_sum / val_denom)
            else:
                loss_val = loss_val_sum / denom_k
        else:
            loss_val = zero_params_touch(h_k, self.val_head)
            loss_val_per_num = 0.0

        loss_event = loss_code + loss_val + loss_dt
        total = loss_event
        loss_surv_t: torch.Tensor | None = None
        if self.surv_head is not None and surv_weight > 0.0:
            if isinstance(self.surv_head, ApolloQuerySurvHead):
                loss_surv_t = self.surv_head.forward_loss(
                    h, batch, self.input_emb.code_emb.weight, x0=x0, time_plr=self.time_plr
                )
            else:
                loss_surv_t = self.surv_head.forward_loss(h, batch, self.input_emb.code_emb.weight)
            total = total + float(surv_weight) * loss_surv_t
        elif self.surv_head is not None:
            total = total + zero_params_touch(h, self.surv_head)

        if not return_metrics:
            return total, {"n_tok": float(n_k)}

        loss_surv_core_val = 0.0
        loss_surv_tail_val = 0.0
        if isinstance(self.surv_head, ApolloQuerySurvHead) and loss_surv_t is not None:
            if self.surv_head._last_loss_core_t is not None:
                loss_surv_core_val = float(self.surv_head._last_loss_core_t)
            if self.surv_head._last_loss_tail_t is not None:
                loss_surv_tail_val = float(self.surv_head._last_loss_tail_t)
        elif loss_surv_t is not None:
            loss_surv_core_val = float(loss_surv_t.detach())

        metrics: dict[str, float] = {
            "loss_total": float(total.detach()),
            "loss_event": float(loss_event.detach()),
            "loss_code": float(loss_code.detach()),
            "loss_val": float(loss_val.detach()),
            "loss_val_per_num": loss_val_per_num,
            "loss_dt": float(loss_dt.detach()),
            "loss_surv": float(loss_surv_t.detach()) if loss_surv_t is not None else 0.0,
            "loss_surv_core": loss_surv_core_val,
            "loss_surv_tail": loss_surv_tail_val,
            "n_tok": float(n_k),
        }
        return total, metrics

    @torch.no_grad()
    def predict_zeroshot_risk(
        self,
        batch: PackedBatch,
        *,
        horizon_days: float,
        competing_death: bool = False,
        target_slots: Sequence[int] | None = None,
        target_pairs: Sequence[tuple[int, int]] | None = None,
        use_pred_gap: bool = True,
    ) -> torch.Tensor:
        """1-pass zero-shot analytical event probabilities at ``horizon_days``.

        Supports both core ``target_slots`` and (for ``ApolloQuerySurvHead``) open-vocabulary
        ``target_pairs`` of arbitrary ``(code_id, tail_id)`` concepts!
        """
        if self.surv_head is None:
            raise SpecError(
                "predict_zeroshot_risk requires a model trained with use_survival_head=True"
            )
        dev = batch.code.device
        if isinstance(self.surv_head, ApolloQuerySurvHead):
            with torch.amp.autocast(
                device_type=dev.type, dtype=torch.bfloat16, enabled=(dev.type == "cuda")
            ):
                h, x0 = self.encode(batch, return_x0=True)
            return self.surv_head.predict_risk(
                h,
                x0,
                batch,
                self.input_emb.code_emb.weight,
                horizon_days=horizon_days,
                time_plr=self.time_plr,
                competing_death=competing_death,
                target_slots=target_slots,
                target_pairs=target_pairs,
            )
        with torch.amp.autocast(
            device_type=dev.type, dtype=torch.bfloat16, enabled=(dev.type == "cuda")
        ):
            h = self.encode(batch)
        h_last = h[0, batch.last_idx]
        gap_days = (
            batch.pred_gap_min.float().clamp(min=0.0) / 1440.0
            if (use_pred_gap and batch.pred_gap_min is not None)
            else None
        )
        return self.surv_head.predict_risk(
            h_last,
            self.input_emb.code_emb.weight,
            horizon_days=horizon_days,
            pred_gap_days=gap_days,
            competing_death=competing_death,
            target_slots=target_slots,
        )

    @torch.no_grad()
    def generate(
        self,
        prefix_item: dict[str, Any],
        *,
        max_new_events: int = 32,
        max_horizon_min: float | None = None,
        has_num_stats: np.ndarray | None = None,
        numeric_stats: dict[int, tuple[float, float, NDArray[np.float64]]] | None = None,
        death_ids: set[int] | list[int] | None = None,
        temp_dt: float = 1.0,
        temp_code: float = 1.0,
        temp_val: float = 1.0,
        fixed_dt_min: float = 60.0,
        max_context_len: int | None = None,
    ) -> dict[str, Any]:
        """Autoregressive continuous-time trajectory rollout following the exact chain rule."""
        was_training = self.training
        self.eval()
        dev = next(self.parameters()).device
        death_set = {int(c) for c in (death_ids or ())}
        max_ctx = int(max_context_len or self.spec.max_position_embeddings)

        codes = [int(x) for x in np.asarray(prefix_item["code"]).tolist()]
        num_q = [float(x) for x in np.asarray(prefix_item["num_q"]).tolist()]
        num_z = [float(x) for x in np.asarray(prefix_item["num_z"]).tolist()]
        has_num = [float(x) for x in np.asarray(prefix_item["has_num"]).tolist()]
        age_yrs = [float(x) for x in np.asarray(prefix_item["age_yrs"]).tolist()]
        dt_min = [float(x) for x in np.asarray(prefix_item["dt_min"]).tolist()]
        time_min = [float(x) for x in np.asarray(prefix_item["time_min"]).tolist()]
        ts_pos = [int(x) for x in np.asarray(prefix_item["ts_pos_id"]).tolist()]
        is_pref = [bool(x) for x in np.asarray(prefix_item["is_prefix"]).tolist()]
        p_feats = np.asarray(
            prefix_item.get("patient_feats", np.zeros(5, dtype=np.float32)), dtype=np.float32
        )

        t_start_gen = float(time_min[-1]) if time_min else 0.0
        pred_gap = max(0.0, float(prefix_item.get("pred_gap_min", 0.0)))
        t_pred_anchor = t_start_gen + pred_gap
        gen_events: list[dict[str, Any]] = []
        stopped_by_death = False
        hit_horizon = False

        for step in range(int(max_new_events)):
            if len(codes) >= max_ctx:
                keep_tail = max_ctx - 1
                tail_codes = codes[-keep_tail:]
                tail_q = num_q[-keep_tail:]
                tail_z = num_z[-keep_tail:]
                tail_hv = has_num[-keep_tail:]
                tail_age = age_yrs[-keep_tail:]
                tail_dt = list(dt_min[-keep_tail:])
                tail_t = list(time_min[-keep_tail:])
                # Re-anchor sliding window to match pretraining window invariants:
                # first kept clinical token starts at time_min=0, dt_min=0, and [PATIENT]
                # carries the window-start age so CT-GDN2/Time-ALiBi never decay [PATIENT].
                base_t = tail_t[0] if tail_t else 0.0
                if tail_dt:
                    tail_dt[0] = 0.0
                tail_t = [max(0.0, t - base_t) for t in tail_t]
                t_pred_anchor -= base_t
                codes = [codes[0], *tail_codes]
                num_q = [num_q[0], *tail_q]
                num_z = [num_z[0], *tail_z]
                has_num = [has_num[0], *tail_hv]
                age_yrs = [tail_age[0] if tail_age else age_yrs[0], *tail_age]
                dt_min = [0.0, *tail_dt]
                time_min = [0.0, *tail_t]
                base_p = ts_pos[-keep_tail]
                ts_pos = [0, *(1 + (p - base_p) for p in ts_pos[-keep_tail:])]
                is_pref = [True, *([False] * keep_tail)]

            codes_arr = np.array(codes, dtype=np.int64)
            z_arr = np.array(num_z, dtype=np.float32)
            hv_arr = np.array(has_num, dtype=np.float32)
            t_arr = np.array(time_min, dtype=np.float32)
            dz_arr = np.zeros(len(codes), dtype=np.float32)
            hp_arr = np.zeros(len(codes), dtype=np.float32)
            if len(codes) > 1:
                t_sec_rel = np.round(t_arr[1:].astype(np.float64) * 60.0).astype(np.int64)
                dz_c, hp_c = compute_causal_within_code_delta(
                    codes_arr[1:], t_sec_rel, z_arr[1:], hv_arr[1:]
                )
                dz_arr[1:] = dz_c
                hp_arr[1:] = hp_c
            cur_item = {
                "code": codes_arr,
                "num_q": np.array(num_q, dtype=np.float32),
                "num_z": z_arr,
                "has_num": hv_arr,
                "delta_z": dz_arr,
                "has_prev": hp_arr,
                "age_yrs": np.array(age_yrs, dtype=np.float32),
                "dt_min": np.array(dt_min, dtype=np.float32),
                "time_min": t_arr,
                "ts_pos_id": np.array(ts_pos, dtype=np.int64),
                "is_prefix": np.array(is_pref, dtype=bool),
                "patient_feats": p_feats,
            }
            cur_pad = pow2_pad_len(len(codes), min_pad=128, max_pad=max_ctx)
            batch = collate_packed([cur_item], fixed_total_len=cur_pad).to(dev)
            with torch.amp.autocast(
                device_type=dev.type, dtype=torch.bfloat16, enabled=(dev.type == "cuda")
            ):
                h = self.encode(batch)
            h_last = h[0, batch.last_idx]

            # Condition step 0 waiting time on dt > pred_gap_min so no hallucinated events are
            # ever sampled inside (t_last, t_pred] where zero events were recorded.
            step_min_dt = pred_gap if (step == 0 and pred_gap > 0.0) else None
            if self.dt_gen_head is not None:
                dt_next_t = self.dt_gen_head.sample(
                    h_last, temperature=temp_dt, min_dt_min=step_min_dt
                )
                dt_val = float(dt_next_t.item())
            else:
                dt_val = max(float(fixed_dt_min), float(step_min_dt or 0.0))
                dt_next_t = torch.tensor([dt_val], device=dev, dtype=torch.float32)

            t_next = float(time_min[-1]) + dt_val
            if max_horizon_min is not None and (t_next - t_pred_anchor) > float(max_horizon_min):
                hit_horizon = True
                break
            age_next = min(120.0, float(age_yrs[-1]) + dt_val / 525949.2)
            age_next_t = torch.tensor([age_next], device=dev, dtype=torch.float32)

            if self.dt_gen_head is not None and self.next_t_proj is not None:
                c_next = self.time_plr(dt_next_t, age_next_t)
                h_code = h_last + self.next_t_proj(c_next.to(self.next_t_proj.weight.dtype)).to(
                    h_last.dtype
                )
            else:
                h_code = h_last
            if self.lm_bridge is not None and self.lm_bridge_norm is not None:
                h_lm = h_code + self.lm_bridge(
                    self.lm_bridge_norm(h_code).to(self.lm_bridge.w_gate_up.weight.dtype)
                ).to(h_code.dtype)
            else:
                h_lm = h_code
            logits = self.lm_head(h_lm.to(self.lm_head.weight.dtype)).float()[0]
            if self.lm_bias is not None:
                logits = logits + self.lm_bias.float()
            logits[PAD_ID] = -float("inf")
            logits[BOS_ID] = -float("inf")
            if logits.shape[-1] > 3:
                logits[UNK_ID] = -float("inf")
            probs = F.softmax(logits / max(1e-4, float(temp_code)), dim=-1)
            cid = int(torch.multinomial(probs, num_samples=1).item())

            is_num = bool(
                has_num_stats is not None and cid < len(has_num_stats) and bool(has_num_stats[cid])
            )
            if is_num:
                c_emb = self.input_emb.code_emb(torch.tensor([cid], device=dev, dtype=torch.long))
                h_val = h_code if self.spec.use_obj_num_v3 else h_last
                _, z_t = self.val_head.sample(h_val, c_emb, temperature=temp_val)
                z_val = float(z_t.item())
                q_val = _z_to_quantile(cid, z_val, numeric_stats)
                hv_val = 1.0
            else:
                z_val, q_val, hv_val = 0.0, 0.0, 0.0

            next_ts_pos = (ts_pos[-1] + (1 if dt_val > 0.0 else 0)) if len(ts_pos) > 1 else 1
            codes.append(cid)
            num_q.append(q_val)
            num_z.append(z_val)
            has_num.append(hv_val)
            age_yrs.append(age_next)
            dt_min.append(dt_val)
            time_min.append(t_next)
            ts_pos.append(next_ts_pos)
            is_pref.append(False)

            if t_next >= t_pred_anchor:
                gen_events.append(
                    {
                        "code": cid,
                        "dt_min": dt_val,
                        "elapsed_min": t_next - t_pred_anchor,
                        "age_yrs": age_next,
                        "has_num": is_num,
                        "num_z": z_val,
                        "num_q": q_val,
                    }
                )
            if cid in death_set:
                stopped_by_death = True
                break

        if was_training:
            self.train()
        return {
            "generated_events": gen_events,
            "stopped_by_death": stopped_by_death,
            "hit_horizon": hit_horizon,
            "truncated_by_event_cap": not (stopped_by_death or hit_horizon),
            "total_elapsed_min": max(0.0, (float(time_min[-1]) - t_pred_anchor))
            if time_min
            else 0.0,
        }

    @torch.no_grad()
    def predict_rollout_risk_batch(
        self,
        prefix_items: Sequence[dict[str, Any]],
        *,
        target_codes: Sequence[int] = (),
        target_lab_tails: Sequence[tuple[int, int]] = (),
        horizon_min: float,
        n_rollouts: int = 16,
        max_new_events: int = 64,
        method: Literal["rao_blackwell", "mc"] = "rao_blackwell",
        has_num_stats: NDArray[np.bool_] | None = None,
        numeric_stats: dict[int, tuple[float, float, NDArray[np.float64]]] | None = None,
        death_ids: set[int] | list[int] | None = None,
        allowed_vocab_mask: torch.Tensor | NDArray[np.bool_] | None = None,
        temp_dt: float = 1.0,
        temp_code: float = 1.0,
        temp_val: float = 1.0,
        fixed_dt_min: float = 60.0,
        pack_tokens: int = 32768,
        max_context_len: int | None = None,
        crit_z_thresh: float = 2.5,
        low_q_thresh: float = 0.10,
        high_q_thresh: float = 0.90,
        val_quintiles: bool = False,
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Batched PyTorch trajectory zero-shot risk (survival-weighted Rao-Blackwell or MC).

        Under ``method="rao_blackwell"`` (default), runs the exact survival-weighted non-hitting
        Rao-Blackwell estimator: at each in-horizon step ``t``, adds ``S_{t-1} * p_t`` in FP32,
        updates survival weight ``S_t = S_{t-1} * (1 - p_t)``, and samples the next event from
        the exact conditional non-hitting distribution ``P(E_t | E_t not in target, F_{t-1})``
        (no top-k truncation, softmax restricted & renormalized to trained clinical codes,
        absorbing death when ``death_ids`` is provided). Every trajectory stays strictly in
        ``[0, 1]`` with zero clamping bias and uniformly lower variance than both MC counting and
        unweighted hazard summation across all ``p in [0, 1]``.

        Returns:
            Tuple ``(probs, coverage)`` of shape ``(len(prefix_items),)`` where ``coverage`` is
            the fraction of rollouts per patient that resolved via ``horizon_min``, target hit
            (or certainty ``S_t <= 1e-12``), or terminal death before ``max_new_events``.
        """
        n_items = len(prefix_items)
        if n_items == 0:
            return np.zeros(0, dtype=np.float64), np.zeros(0, dtype=np.float64)
        if method not in ("rao_blackwell", "mc"):
            raise SpecError(f"Invalid rollout method {method!r}; expected 'rao_blackwell' or 'mc'")

        v_sz = int(self.spec.vocab_size)
        code_targets = sorted({int(c) for c in target_codes if 3 <= int(c) < v_sz})
        valid_tail_ids = (1, 2, 3, 4, 5) if val_quintiles else (1, 2, 3, 4)
        tail_map: dict[int, set[int]] = {}
        for c_id, t_id in target_lab_tails:
            ci, ti = int(c_id), int(t_id)
            if 3 <= ci < v_sz and ti in valid_tail_ids:
                tail_map.setdefault(ci, set()).add(ti)
        # If a code is already a plain (tail=0) target, its occurrence subsumes any lab tail.
        for ci in code_targets:
            tail_map.pop(ci, None)
        if not code_targets and not tail_map:
            raise SpecError(
                "predict_rollout_risk_batch requires at least one valid clinical code or lab tail"
            )

        was_training = self.training
        self.eval()
        dev = next(self.parameters()).device
        death_set = {int(c) for c in (death_ids or ())}
        code_target_set = set(code_targets)
        max_ctx = int(max_context_len or self.spec.max_position_embeddings)
        n_r = max(1, int(n_rollouts))
        h_min = float(horizon_min)

        # Restrict and renormalize softmax strictly to trained clinical vocabulary
        valid_mask = torch.ones(v_sz, dtype=torch.bool, device=dev)
        valid_mask[PAD_ID] = False
        valid_mask[BOS_ID] = False
        if v_sz > 3:
            valid_mask[UNK_ID] = False
        if allowed_vocab_mask is not None:
            am = torch.as_tensor(allowed_vocab_mask, dtype=torch.bool, device=dev).reshape(-1)
            if am.numel() != v_sz:
                raise SpecError(f"allowed_vocab_mask length ({am.numel()}) != vocab_size ({v_sz})")
            valid_mask = valid_mask & am
        if not bool(valid_mask.any().item()):
            raise SpecError("allowed_vocab_mask leaves 0 valid clinical vocabulary tokens")
        # Fail closed if allowed_vocab_mask excludes every requested target code/lab
        all_req_cids = sorted(set(code_targets) | set(tail_map.keys()))
        if not any(bool(valid_mask[c].item()) for c in all_req_cids):
            raise SpecError(
                f"All requested rollout targets {all_req_cids} are masked out by "
                f"allowed_vocab_mask (0 trained target concepts)"
            )
        invalid_mask = ~valid_mask

        code_target_t = (
            torch.tensor(code_targets, device=dev, dtype=torch.long) if code_targets else None
        )

        probs_out = np.zeros(n_items, dtype=np.float64)
        cov_out = np.zeros(n_items, dtype=np.float64)
        if h_min <= 0.0:
            cov_out.fill(1.0)
            if was_training:
                self.train()
            return probs_out, cov_out

        # Chunk patients so packed batch of active paths stays well within pack_tokens
        max_init_len = max(len(it["code"]) for it in prefix_items)
        est_len = min(max_ctx, max_init_len + min(int(max_new_events), 32))
        paths_per_chunk = max(n_r, int(pack_tokens) // max(64, est_len))
        patients_per_chunk = max(1, paths_per_chunk // n_r)

        def _hit_lab_tail(cid_i: int, z_v: float, q_v: float) -> bool:
            req = tail_map.get(cid_i)
            if not req:
                return False
            if val_quintiles:
                return _quintile_stratum_from_q(q_v) in req
            if 1 in req and z_v <= -crit_z_thresh:
                return True
            if 2 in req and q_v <= low_q_thresh:
                return True
            if 3 in req and q_v >= high_q_thresh:
                return True
            return bool(4 in req and z_v >= crit_z_thresh)

        for p0 in range(0, n_items, patients_per_chunk):
            p1 = min(n_items, p0 + patients_per_chunk)
            b_cur = p1 - p0
            n_paths = b_cur * n_r

            # Initialize per-path mutable sequence states
            states: list[dict[str, Any]] = []
            for bi in range(b_cur):
                src = prefix_items[p0 + bi]
                base_codes = [int(x) for x in np.asarray(src["code"]).tolist()]
                base_q = [float(x) for x in np.asarray(src["num_q"]).tolist()]
                base_z = [float(x) for x in np.asarray(src["num_z"]).tolist()]
                base_hv = [float(x) for x in np.asarray(src["has_num"]).tolist()]
                base_age = [float(x) for x in np.asarray(src["age_yrs"]).tolist()]
                base_dt = [float(x) for x in np.asarray(src["dt_min"]).tolist()]
                base_t = [float(x) for x in np.asarray(src["time_min"]).tolist()]
                base_ts = [int(x) for x in np.asarray(src["ts_pos_id"]).tolist()]
                base_pref = [bool(x) for x in np.asarray(src["is_prefix"]).tolist()]
                pf = np.asarray(
                    src.get("patient_feats", np.zeros(5, dtype=np.float32)), dtype=np.float32
                )
                pg = max(0.0, float(src.get("pred_gap_min", 0.0)))
                t_anc = (float(base_t[-1]) if base_t else 0.0) + pg
                for _ in range(n_r):
                    states.append(
                        {
                            "codes": list(base_codes),
                            "num_q": list(base_q),
                            "num_z": list(base_z),
                            "has_num": list(base_hv),
                            "age_yrs": list(base_age),
                            "dt_min": list(base_dt),
                            "time_min": list(base_t),
                            "ts_pos": list(base_ts),
                            "is_pref": list(base_pref),
                            "p_feats": pf,
                            "pred_gap": pg,
                            "t_pred_anchor": t_anc,
                        }
                    )

            alive = np.ones(n_paths, dtype=bool)
            hit = np.zeros(n_paths, dtype=bool)
            covered = np.zeros(n_paths, dtype=bool)
            rb_sum = np.zeros(n_paths, dtype=np.float64)
            surv_w = np.ones(n_paths, dtype=np.float64)

            for step in range(int(max_new_events)):
                act_idx = np.flatnonzero(alive)
                if act_idx.size == 0:
                    break

                # Build items for active paths, trimming to max_ctx with invariant re-anchoring
                items_act: list[dict[str, Any]] = []
                for idx in act_idx:
                    st = states[int(idx)]
                    codes = st["codes"]
                    if len(codes) >= max_ctx:
                        keep_tail = max_ctx - 1
                        tail_t = list(st["time_min"][-keep_tail:])
                        base_t = tail_t[0] if tail_t else 0.0
                        tail_dt = list(st["dt_min"][-keep_tail:])
                        if tail_dt:
                            tail_dt[0] = 0.0
                        tail_t = [max(0.0, t - base_t) for t in tail_t]
                        st["t_pred_anchor"] -= base_t
                        tail_age = st["age_yrs"][-keep_tail:]
                        base_p = st["ts_pos"][-keep_tail]
                        st["codes"] = [codes[0], *codes[-keep_tail:]]
                        st["num_q"] = [st["num_q"][0], *st["num_q"][-keep_tail:]]
                        st["num_z"] = [st["num_z"][0], *st["num_z"][-keep_tail:]]
                        st["has_num"] = [st["has_num"][0], *st["has_num"][-keep_tail:]]
                        st["age_yrs"] = [
                            tail_age[0] if tail_age else st["age_yrs"][0],
                            *tail_age,
                        ]
                        st["dt_min"] = [0.0, *tail_dt]
                        st["time_min"] = [0.0, *tail_t]
                        st["ts_pos"] = [0, *(1 + (p - base_p) for p in st["ts_pos"][-keep_tail:])]
                        st["is_pref"] = [True, *([False] * keep_tail)]
                        codes = st["codes"]

                    codes_arr = np.array(codes, dtype=np.int64)
                    z_arr = np.array(st["num_z"], dtype=np.float32)
                    hv_arr = np.array(st["has_num"], dtype=np.float32)
                    t_arr = np.array(st["time_min"], dtype=np.float32)
                    dz_arr = np.zeros(len(codes), dtype=np.float32)
                    hp_arr = np.zeros(len(codes), dtype=np.float32)
                    if len(codes) > 1:
                        t_sec_rel = np.round(t_arr[1:].astype(np.float64) * 60.0).astype(np.int64)
                        dz_c, hp_c = compute_causal_within_code_delta(
                            codes_arr[1:], t_sec_rel, z_arr[1:], hv_arr[1:]
                        )
                        dz_arr[1:] = dz_c
                        hp_arr[1:] = hp_c
                    items_act.append(
                        {
                            "code": codes_arr,
                            "num_q": np.array(st["num_q"], dtype=np.float32),
                            "num_z": z_arr,
                            "has_num": hv_arr,
                            "delta_z": dz_arr,
                            "has_prev": hp_arr,
                            "age_yrs": np.array(st["age_yrs"], dtype=np.float32),
                            "dt_min": np.array(st["dt_min"], dtype=np.float32),
                            "time_min": t_arr,
                            "ts_pos_id": np.array(st["ts_pos"], dtype=np.int64),
                            "is_prefix": np.array(st["is_pref"], dtype=bool),
                            "patient_feats": st["p_feats"],
                        }
                    )

                # Pack active paths into sub-packs bounded by pack_tokens
                tot_len = sum(int(it["code"].size) for it in items_act)
                max_pack = max(int(pack_tokens), max(int(it["code"].size) for it in items_act))
                sub_groups: list[tuple[list[int], list[dict[str, Any]]]] = []
                if tot_len <= max_pack:
                    sub_groups.append(([int(x) for x in act_idx], items_act))
                else:
                    cur_ids: list[int] = []
                    cur_its: list[dict[str, Any]] = []
                    cur_l = 0
                    for g_id, it in zip(act_idx, items_act, strict=True):
                        il = int(it["code"].size)
                        if cur_its and (cur_l + il > max_pack):
                            sub_groups.append((cur_ids, cur_its))
                            cur_ids, cur_its, cur_l = [], [], 0
                        cur_ids.append(int(g_id))
                        cur_its.append(it)
                        cur_l += il
                    if cur_its:
                        sub_groups.append((cur_ids, cur_its))

                for g_ids, g_its in sub_groups:
                    g_tot = sum(int(it["code"].size) for it in g_its)
                    g_pad = pow2_pad_len(g_tot, min_pad=128, max_pad=max(max_ctx, max_pack))
                    batch = collate_packed(g_its, fixed_total_len=g_pad).to(dev)
                    with torch.amp.autocast(
                        device_type=dev.type, dtype=torch.bfloat16, enabled=(dev.type == "cuda")
                    ):
                        h = self.encode(batch)
                    h_last = h[0, batch.last_idx]  # [G, D]

                    if step == 0:
                        min_dt_t: torch.Tensor | None = torch.tensor(
                            [states[gi]["pred_gap"] for gi in g_ids],
                            device=dev,
                            dtype=torch.float32,
                        )
                    else:
                        min_dt_t = None

                    if self.dt_gen_head is not None:
                        dt_next_t = self.dt_gen_head.sample(
                            h_last, temperature=temp_dt, min_dt_min=min_dt_t
                        )
                    else:
                        base_dt_t = torch.full(
                            (len(g_ids),), float(fixed_dt_min), device=dev, dtype=torch.float32
                        )
                        dt_next_t = (
                            torch.maximum(base_dt_t, min_dt_t)
                            if min_dt_t is not None
                            else base_dt_t
                        )

                    dt_vals = dt_next_t.detach().cpu().tolist()
                    in_hor_local: list[int] = []
                    for loc_i, gi in enumerate(g_ids):
                        st = states[gi]
                        t_next = float(st["time_min"][-1]) + float(dt_vals[loc_i])
                        if (t_next - float(st["t_pred_anchor"])) > h_min:
                            alive[gi] = False
                            covered[gi] = True
                        else:
                            in_hor_local.append(loc_i)

                    if not in_hor_local:
                        continue

                    loc_t = torch.tensor(in_hor_local, device=dev, dtype=torch.long)
                    h_sub = h_last[loc_t]
                    dt_sub = dt_next_t[loc_t]
                    age_sub_list = [
                        min(
                            120.0,
                            float(states[g_ids[li]]["age_yrs"][-1]) + float(dt_vals[li]) / 525949.2,
                        )
                        for li in in_hor_local
                    ]
                    age_sub = torch.tensor(age_sub_list, device=dev, dtype=torch.float32)

                    if self.dt_gen_head is not None and self.next_t_proj is not None:
                        c_next = self.time_plr(dt_sub, age_sub)
                        h_code = h_sub + self.next_t_proj(
                            c_next.to(self.next_t_proj.weight.dtype)
                        ).to(h_sub.dtype)
                    else:
                        h_code = h_sub
                    if self.lm_bridge is not None and self.lm_bridge_norm is not None:
                        h_lm = h_code + self.lm_bridge(
                            self.lm_bridge_norm(h_code).to(self.lm_bridge.w_gate_up.weight.dtype)
                        ).to(h_code.dtype)
                    else:
                        h_lm = h_code

                    logits = self.lm_head(h_lm.to(self.lm_head.weight.dtype)).float()
                    if self.lm_bias is not None:
                        logits = logits + self.lm_bias.float().unsqueeze(0)
                    logits = logits.masked_fill(invalid_mask.unsqueeze(0), -float("inf"))
                    probs = F.softmax(logits / max(1e-4, float(temp_code)), dim=-1)  # [N_sub, V]

                    p_tail_by_lab: dict[int, torch.Tensor] = {}
                    probs_for_sample = probs
                    if method == "rao_blackwell":
                        p_step = torch.zeros(probs.shape[0], device=dev, dtype=torch.float32)
                        if code_target_t is not None:
                            p_step = p_step + probs.index_select(1, code_target_t).sum(dim=-1)
                        if tail_map:
                            h_val_rb = h_code if self.spec.use_obj_num_v3 else h_sub
                            for lab_cid, req_tails in tail_map.items():
                                c_emb_rb = self.input_emb.code_emb(
                                    torch.full(
                                        (probs.shape[0],), lab_cid, device=dev, dtype=torch.long
                                    )
                                )
                                lo_u_ov, hi_u_ov = _empirical_tail_u_overrides(
                                    lab_cid,
                                    numeric_stats=numeric_stats,
                                    low_q_thresh=low_q_thresh,
                                    high_q_thresh=high_q_thresh,
                                )
                                q_part = (
                                    _empirical_quintile_partition(
                                        lab_cid, numeric_stats=numeric_stats
                                    )
                                    if val_quintiles
                                    else None
                                )
                                p_tail = self.val_head.tail_probability(
                                    h_val_rb,
                                    c_emb_rb,
                                    tails=sorted(req_tails),
                                    temperature=temp_val,
                                    crit_z_thresh=crit_z_thresh,
                                    low_q_thresh=low_q_thresh,
                                    high_q_thresh=high_q_thresh,
                                    low_q_u_override=lo_u_ov,
                                    high_q_u_override=hi_u_ov,
                                    val_quintiles=val_quintiles,
                                    quintile_u_edges=None if q_part is None else q_part[0],
                                    quintile_u_bounds=None if q_part is None else q_part[1],
                                )
                                p_tail_by_lab[lab_cid] = p_tail
                                p_step = p_step + probs[:, lab_cid] * p_tail
                        p_step_np = p_step.clamp(0.0, 1.0).cpu().numpy().astype(np.float64)
                        for sub_k, li in enumerate(in_hor_local):
                            gi = g_ids[li]
                            ps = float(p_step_np[sub_k])
                            rb_sum[gi] += surv_w[gi] * ps
                            surv_w[gi] *= max(0.0, 1.0 - ps)
                            if surv_w[gi] <= 1e-12:
                                alive[gi] = False
                                covered[gi] = True

                        # Sample next event from exact conditional non-hitting distribution
                        probs_nh = probs.clone()
                        if code_target_t is not None:
                            probs_nh.index_fill_(1, code_target_t, 0.0)
                        for lab_cid, p_tail in p_tail_by_lab.items():
                            probs_nh[:, lab_cid] = probs_nh[:, lab_cid] * (1.0 - p_tail).clamp(
                                min=0.0
                            )
                        row_s = probs_nh.sum(dim=-1, keepdim=True)
                        probs_for_sample = torch.where(
                            row_s > 1e-12, probs_nh / row_s.clamp(min=1e-12), probs
                        )

                    cids = torch.multinomial(probs_for_sample, num_samples=1).squeeze(-1)  # [N_sub]
                    cids_list = cids.cpu().tolist()

                    # Batch numeric value sampling for numeric codes
                    num_locals = [
                        sub_k
                        for sub_k, c_i in enumerate(cids_list)
                        if alive[g_ids[in_hor_local[sub_k]]]
                        and (
                            (
                                has_num_stats is not None
                                and c_i < len(has_num_stats)
                                and bool(has_num_stats[c_i])
                            )
                            or (c_i in tail_map)
                        )
                    ]
                    z_by_sub: dict[int, float] = {}
                    if num_locals:
                        h_val_src = h_code if self.spec.use_obj_num_v3 else h_sub
                        # Sample plain numeric codes together; RB lab-tail codes exclude tails
                        plain_locals: list[int] = []
                        rb_tail_locals: list[tuple[int, int]] = []
                        for sub_k in num_locals:
                            c_i = int(cids_list[sub_k])
                            if method == "rao_blackwell" and c_i in tail_map:
                                rb_tail_locals.append((sub_k, c_i))
                            else:
                                plain_locals.append(sub_k)
                        if plain_locals:
                            nl_t = torch.tensor(plain_locals, device=dev, dtype=torch.long)
                            c_emb_n = self.input_emb.code_emb(cids[nl_t])
                            _, z_t = self.val_head.sample(
                                h_val_src[nl_t], c_emb_n, temperature=temp_val
                            )
                            for sub_k, z_v in zip(plain_locals, z_t.cpu().tolist(), strict=True):
                                z_by_sub[sub_k] = float(z_v)
                        for sub_k, c_i in rb_tail_locals:
                            idx_t = torch.tensor([sub_k], device=dev, dtype=torch.long)
                            c_emb_i = self.input_emb.code_emb(cids[idx_t])
                            lo_u_ov, hi_u_ov = _empirical_tail_u_overrides(
                                c_i,
                                numeric_stats=numeric_stats,
                                low_q_thresh=low_q_thresh,
                                high_q_thresh=high_q_thresh,
                            )
                            q_part = (
                                _empirical_quintile_partition(c_i, numeric_stats=numeric_stats)
                                if val_quintiles
                                else None
                            )
                            _, z_i = self.val_head.sample(
                                h_val_src[idx_t],
                                c_emb_i,
                                temperature=temp_val,
                                exclude_tails=sorted(tail_map[c_i]),
                                crit_z_thresh=crit_z_thresh,
                                low_q_thresh=low_q_thresh,
                                high_q_thresh=high_q_thresh,
                                low_q_u_override=lo_u_ov,
                                high_q_u_override=hi_u_ov,
                                val_quintiles=val_quintiles,
                                quintile_u_edges=None if q_part is None else q_part[0],
                                quintile_u_bounds=None if q_part is None else q_part[1],
                            )
                            z_by_sub[sub_k] = float(z_i.item())

                    for sub_k, li in enumerate(in_hor_local):
                        gi = g_ids[li]
                        if not alive[gi]:
                            continue
                        st = states[gi]
                        cid_i = int(cids_list[sub_k])
                        dt_v = float(dt_vals[li])
                        t_next = float(st["time_min"][-1]) + dt_v
                        age_v = float(age_sub_list[sub_k])
                        if sub_k in z_by_sub:
                            z_v = z_by_sub[sub_k]
                            q_v = _z_to_quantile(cid_i, z_v, numeric_stats)
                            hv_v = 1.0
                        else:
                            z_v, q_v, hv_v = 0.0, 0.0, 0.0

                        if method == "mc" and (
                            (cid_i in code_target_set) or _hit_lab_tail(cid_i, z_v, q_v)
                        ):
                            hit[gi] = True
                            alive[gi] = False
                            covered[gi] = True
                            continue
                        if cid_i in death_set:
                            alive[gi] = False
                            covered[gi] = True
                            continue

                        next_ts_pos = (
                            (st["ts_pos"][-1] + (1 if dt_v > 0.0 else 0))
                            if len(st["ts_pos"]) > 1
                            else 1
                        )
                        st["codes"].append(cid_i)
                        st["num_q"].append(q_v)
                        st["num_z"].append(z_v)
                        st["has_num"].append(hv_v)
                        st["age_yrs"].append(age_v)
                        st["dt_min"].append(dt_v)
                        st["time_min"].append(t_next)
                        st["ts_pos"].append(next_ts_pos)
                        st["is_pref"].append(False)

            if method == "rao_blackwell":
                p_chunk = np.clip(rb_sum.reshape(b_cur, n_r).mean(axis=1), 0.0, 1.0)
            else:
                p_chunk = hit.astype(np.float64).reshape(b_cur, n_r).mean(axis=1)
            probs_out[p0:p1] = p_chunk
            cov_out[p0:p1] = covered.astype(np.float64).reshape(b_cur, n_r).mean(axis=1)

        if was_training:
            self.train()
        return probs_out, cov_out

    @torch.no_grad()
    def predict_rollout_risk(
        self,
        prefix_item: dict[str, Any],
        *,
        target_codes: Sequence[int] = (),
        target_lab_tails: Sequence[tuple[int, int]] = (),
        horizon_min: float,
        n_rollouts: int = 16,
        max_new_events: int = 64,
        method: Literal["rao_blackwell", "mc"] = "rao_blackwell",
        has_num_stats: NDArray[np.bool_] | None = None,
        numeric_stats: dict[int, tuple[float, float, NDArray[np.float64]]] | None = None,
        death_ids: set[int] | list[int] | None = None,
        allowed_vocab_mask: torch.Tensor | NDArray[np.bool_] | None = None,
        temp_dt: float = 1.0,
        temp_code: float = 1.0,
        temp_val: float = 1.0,
        fixed_dt_min: float = 60.0,
        pack_tokens: int = 32768,
        max_context_len: int | None = None,
        val_quintiles: bool = False,
    ) -> float:
        """Estimate single-patient trajectory risk via Rao-Blackwell hazard sum or MC."""
        probs, _ = self.predict_rollout_risk_batch(
            [prefix_item],
            target_codes=target_codes,
            target_lab_tails=target_lab_tails,
            horizon_min=horizon_min,
            n_rollouts=n_rollouts,
            max_new_events=max_new_events,
            method=method,
            has_num_stats=has_num_stats,
            numeric_stats=numeric_stats,
            death_ids=death_ids,
            allowed_vocab_mask=allowed_vocab_mask,
            temp_dt=temp_dt,
            temp_code=temp_code,
            temp_val=temp_val,
            fixed_dt_min=fixed_dt_min,
            pack_tokens=pack_tokens,
            max_context_len=max_context_len,
            val_quintiles=val_quintiles,
        )
        return float(probs[0])
