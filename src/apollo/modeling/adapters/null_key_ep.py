"""Lean Null-Key (Attention-Sink) Efficient Probing and binary/competing-risk classifiers."""

from __future__ import annotations

import copy
import math
from typing import TYPE_CHECKING

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from numpy.typing import NDArray

from apollo._kernels.triton_pooler import can_use_triton_pooler, causal_null_key_pool_triton
from apollo.core.errors import DataError, SpecError
from apollo.core.specs import PAD_ID, TaskType
from apollo.modeling.embeddings import RMSNorm, TimePLR
from apollo.modeling.packing import PackedBatch

if TYPE_CHECKING:
    from apollo.modeling.objectives.motor import MotorSurvivalHead
    from apollo.modeling.registry import FoundationModel


class NullKeyEfficientProbing(nn.Module):
    """Lean Attention-Sink Efficient Probing (~101K params at H=768; Psomas et al., ICLR 2026)."""

    def __init__(
        self,
        hidden_size: int,
        *,
        n_queries: int = 8,
        d_q: int = 64,
        d_v: int = 64,
        attn_dropout: float = 0.0,
        use_x0: bool = False,
    ) -> None:
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.n_queries = int(n_queries)
        self.d_q = int(d_q)
        self.d_v = int(d_v)
        self.attn_dropout = float(attn_dropout)
        self.use_x0 = bool(use_x0)
        self.out_dim = self.n_queries * self.d_v

        self.norm_h = RMSNorm(hidden_size)
        self.k_proj = nn.Linear(hidden_size, d_q, bias=False)
        self.v_proj = nn.Linear(hidden_size, d_v, bias=False)
        nn.init.normal_(self.k_proj.weight, mean=0.0, std=0.02)
        nn.init.normal_(self.v_proj.weight, mean=0.0, std=0.02)

        if self.use_x0:
            self.norm_x0: RMSNorm | None = RMSNorm(hidden_size)
            self.k_x0_proj: nn.Linear | None = nn.Linear(hidden_size, d_q, bias=False)
            self.v_x0_proj: nn.Linear | None = nn.Linear(hidden_size, d_v, bias=False)
            nn.init.normal_(self.k_x0_proj.weight, mean=0.0, std=0.02)
            nn.init.normal_(self.v_x0_proj.weight, mean=0.0, std=0.02)
        else:
            self.norm_x0 = None
            self.k_x0_proj = None
            self.v_x0_proj = None

        self.queries = nn.Parameter(torch.randn(self.n_queries, d_q) * 0.02)
        targets = torch.logspace(
            math.log10(0.01), math.log10(1.5), self.n_queries, dtype=torch.float32
        )
        self.rec_decay_raw = nn.Parameter(torch.log(torch.expm1(targets)))
        self.null_sink_tau = nn.Parameter(torch.zeros(self.n_queries, dtype=torch.float32))

    def forward(
        self,
        h: torch.Tensor,
        batch: PackedBatch,
        x0: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Pool variable-length packed patient tokens ``[1, T, H]`` -> ``[B, n_queries * d_v]``."""
        h_2d = h[0]
        b_sz = int(batch.last_idx.numel())
        dev = h_2d.device

        valid = (batch.doc_id < b_sz) & (batch.code[0] != PAD_ID)
        v_doc = batch.doc_id[valid]
        rec_m_log = torch.log1p(batch.recency_min[valid].float().clamp(min=0.0))

        with torch.amp.autocast(device_type=dev.type, enabled=False):
            h_v = self.norm_h(h_2d[valid].float())
            k = self.k_proj(h_v)
            v = self.v_proj(h_v)
            if (
                self.use_x0
                and x0 is not None
                and self.norm_x0 is not None
                and self.k_x0_proj is not None
                and self.v_x0_proj is not None
            ):
                x0_v = self.norm_x0(x0[0, valid].float())
                k = k + self.k_x0_proj(x0_v)
                v = v + self.v_x0_proj(x0_v)

            decay = F.softplus(self.rec_decay_raw.float())
            scores = (k @ self.queries.float().t()) * (self.d_q**-0.5) - rec_m_log.unsqueeze(
                -1
            ) * decay.unsqueeze(0)

            tau = self.null_sink_tau.float().unsqueeze(0).expand(b_sz, -1)
            # Detach shift constant `m` under no_grad so clamping at -50 never injects phantom
            # gradients through scatter_reduce_("amax") into the single max-scoring token.
            with torch.no_grad():
                m = tau.detach().clone()
                m.scatter_reduce_(
                    0,
                    v_doc.unsqueeze(-1).expand(-1, self.n_queries),
                    scores.detach(),
                    reduce="amax",
                    include_self=True,
                )
            w_tok = torch.exp((scores - m[v_doc]).clamp(min=-50.0, max=0.0))
            w_sink = torch.exp((tau - m).clamp(min=-50.0, max=0.0))

            denom = w_sink.clone()
            denom.index_add_(0, v_doc, w_tok)
            alpha = w_tok / denom[v_doc].clamp(min=1e-9)
            if self.attn_dropout > 0.0 and self.training:
                alpha = F.dropout(alpha, p=self.attn_dropout, training=True)

            weighted = (alpha.unsqueeze(-1) * v.unsqueeze(1)).reshape(-1, self.out_dim)
            out = torch.zeros((b_sz, self.out_dim), device=dev, dtype=torch.float32)
            out.index_add_(0, v_doc, weighted)
        return out


class NumericAwareEP(nn.Module):
    """Dual-stream numeric-aware Null-Key Efficient Probing (Tier-A / v3 zero-retrain readout).

    Combines always-on ``(h, x0)`` with an un-normalized 12-dim raw numeric/delta/recency
    side-channel ``n_t``, independent per-query value slices, monotonic + log-time band-pass
    temporal queries over clinical-relative recency, and explicit null-sink mass and smooth
    ``0.5 * log1p(||o_ctx_q||^2)`` magnitude outputs.
    """

    NUM_SIDE_DIM: int = 12
    _BAND_ANCHORS_MIN: tuple[float, ...] = (
        0.0,
        240.0,
        720.0,
        1440.0,
        4320.0,
        10080.0,
        43200.0,
        525600.0,
    )

    def __init__(
        self,
        hidden_size: int,
        *,
        n_queries: int = 16,
        d_q: int = 64,
        d_v: int = 16,
    ) -> None:
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.n_queries = int(n_queries)
        self.d_q = int(d_q)
        self.d_v = int(d_v)
        self.ctx_dim = self.n_queries * self.d_v
        self.num_dim = self.n_queries * self.NUM_SIDE_DIM

        self.norm_h = RMSNorm(hidden_size)
        self.norm_x0 = RMSNorm(hidden_size)
        self.k_h_proj = nn.Linear(hidden_size, d_q, bias=False)
        self.k_x0_proj = nn.Linear(hidden_size, d_q, bias=False)
        self.k_num_proj = nn.Linear(self.NUM_SIDE_DIM, d_q, bias=False)
        self.v_h_proj = nn.Linear(hidden_size, self.ctx_dim, bias=False)
        self.v_x0_proj = nn.Linear(hidden_size, self.ctx_dim, bias=False)
        for lin in (
            self.k_h_proj,
            self.k_x0_proj,
            self.k_num_proj,
            self.v_h_proj,
            self.v_x0_proj,
        ):
            nn.init.normal_(lin.weight, mean=0.0, std=0.02)

        self.queries = nn.Parameter(torch.randn(self.n_queries, d_q, dtype=torch.float32) * 0.02)

        n_mono = self.n_queries // 2
        n_band = self.n_queries - n_mono
        alpha_parts: list[torch.Tensor] = []
        beta_parts: list[torch.Tensor] = []
        mu_parts: list[torch.Tensor] = []
        if n_mono > 0:
            alpha_parts.append(
                torch.logspace(math.log10(0.005), math.log10(2.0), n_mono, dtype=torch.float32)
            )
            beta_parts.append(torch.full((n_mono,), 0.005, dtype=torch.float32))
            mu_parts.append(torch.zeros(n_mono, dtype=torch.float32))
        if n_band > 0:
            alpha_parts.append(torch.full((n_band,), 0.01, dtype=torch.float32))
            beta_parts.append(torch.full((n_band,), 0.15, dtype=torch.float32))
            ref_log = np.log1p(np.asarray(self._BAND_ANCHORS_MIN, dtype=np.float64))
            grid = np.interp(
                np.linspace(0.0, len(ref_log) - 1.0, n_band), np.arange(len(ref_log)), ref_log
            )
            mu_parts.append(torch.from_numpy(grid.astype(np.float32)))

        alpha_init = torch.cat(alpha_parts)
        beta_init = torch.cat(beta_parts)
        mu_init = torch.cat(mu_parts)
        self.alpha_raw = nn.Parameter(torch.log(torch.expm1(alpha_init)))
        self.beta_raw = nn.Parameter(torch.log(torch.expm1(beta_init)))
        self.band_mu = nn.Parameter(mu_init)
        self.null_sink_tau = nn.Parameter(torch.full((self.n_queries,), -2.0, dtype=torch.float32))
        self.gap_sink_raw = nn.Parameter(
            torch.full((self.n_queries,), math.log(math.expm1(0.05)), dtype=torch.float32)
        )

    def _build_numeric_side(
        self,
        batch: PackedBatch,
        valid: torch.Tensor,
        rel_rec_min: torch.Tensor,
        log_r: torch.Tensor,
    ) -> torch.Tensor:
        z_f = torch.nan_to_num(batch.num_z[0, valid].float(), nan=0.0, posinf=20.0, neginf=-20.0)
        q_f = torch.nan_to_num(
            batch.num_q[0, valid].float(), nan=0.5, posinf=1.0, neginf=0.0
        ).clamp(0.0, 1.0)
        hv = torch.nan_to_num(batch.has_num[0, valid].float(), nan=0.0, posinf=0.0, neginf=0.0)
        dz = (
            torch.nan_to_num(batch.delta_z[0, valid].float(), nan=0.0, posinf=5.0, neginf=-5.0)
            if batch.delta_z is not None
            else torch.zeros_like(z_f)
        )
        hp = (
            torch.nan_to_num(batch.has_prev[0, valid].float(), nan=0.0, posinf=0.0, neginf=0.0)
            if batch.has_prev is not None
            else torch.zeros_like(z_f)
        )
        z_safe = z_f.clamp(-20.0, 20.0)
        return torch.stack(
            [
                hv,
                hv * torch.tanh(z_f * 2.0),
                hv * torch.tanh(z_f / 1.5),
                hv * torch.tanh(z_f * 0.25),
                hv * (torch.asinh(z_f) / 3.7),
                hv * (2.0 * q_f - 1.0),
                hv * F.relu(z_safe - 1.0) * 0.25,
                hv * F.relu(-z_safe - 1.0) * 0.25,
                hv * dz,
                hv * hp,
                log_r * 0.1,
                torch.exp(-rel_rec_min / 360.0),
            ],
            dim=-1,
        )

    def forward(
        self,
        h: torch.Tensor,
        x0: torch.Tensor,
        batch: PackedBatch,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Pool packed sequences into ``(o_ctx, o_num, sink_mass, log_norm)``."""
        h_2d = h[0]
        x0_2d = x0[0]
        b_sz = int(batch.last_idx.numel())
        k_q = self.n_queries
        dev = h_2d.device

        valid = (batch.doc_id < b_sz) & (batch.code[0] != PAD_ID)
        v_doc = batch.doc_id[valid]
        if int(v_doc.numel()) == 0:
            zero_anchor = (h_2d.float().sum() + x0_2d.float().sum()) * 0.0
            return (
                torch.zeros((b_sz, self.ctx_dim), device=dev, dtype=torch.float32) + zero_anchor,
                torch.zeros((b_sz, self.num_dim), device=dev, dtype=torch.float32) + zero_anchor,
                torch.ones((b_sz, k_q), device=dev, dtype=torch.float32) + zero_anchor,
                torch.zeros((b_sz, k_q), device=dev, dtype=torch.float32) + zero_anchor,
            )

        is_pref_v = batch.is_prefix[0, valid]
        t_m_all = batch.time_min[0].float()
        t_last = t_m_all[batch.last_idx]
        rel_rec_min = (t_last[v_doc] - t_m_all[valid]).clamp(min=0.0)
        # Keep [PATIENT] demographics/history-density prefix at recency 0 (never decayed away)
        rel_rec_min = torch.where(is_pref_v, torch.zeros_like(rel_rec_min), rel_rec_min)
        log_r = torch.log1p(rel_rec_min)
        gap_m = (
            batch.pred_gap_min.float().clamp(min=0.0)
            if batch.pred_gap_min is not None
            else torch.zeros(b_sz, device=dev, dtype=torch.float32)
        )
        gap_log = torch.log1p(gap_m)

        with torch.amp.autocast(device_type=dev.type, enabled=False):
            h_v = self.norm_h(h_2d[valid].float())
            x0_v = self.norm_x0(x0_2d[valid].float())
            n_t = self._build_numeric_side(batch, valid, rel_rec_min, log_r)
            n_t = n_t.masked_fill(is_pref_v.unsqueeze(-1), 0.0)

            k = self.k_h_proj(h_v) + self.k_x0_proj(x0_v) + self.k_num_proj(n_t)
            v_ctx = (self.v_h_proj(h_v) + self.v_x0_proj(x0_v)).view(-1, k_q, self.d_v)

            alpha_w = F.softplus(self.alpha_raw.float())
            beta_w = F.softplus(self.beta_raw.float())
            mu = self.band_mu.float().clamp(0.0, 16.0)
            diff = log_r.unsqueeze(-1) - mu.unsqueeze(0)
            time_pen = log_r.unsqueeze(-1) * alpha_w.unsqueeze(0) + (
                diff * diff
            ) * beta_w.unsqueeze(0)
            # Exempt atemporal [PATIENT] / demographic prefix tokens from both monotonic
            # and band-pass temporal penalties (matching Prefix-Exempt Time-ALiBi).
            time_pen = time_pen.masked_fill(is_pref_v.unsqueeze(-1), 0.0)
            scores = (k @ self.queries.float().t()) * (self.d_q**-0.5) - time_pen

            tau = self.null_sink_tau.float().unsqueeze(0) + gap_log.unsqueeze(-1) * F.softplus(
                self.gap_sink_raw.float()
            ).unsqueeze(0)
            with torch.no_grad():
                m = tau.detach().clone()
                m.scatter_reduce_(
                    0,
                    v_doc.unsqueeze(-1).expand(-1, k_q),
                    scores.detach(),
                    reduce="amax",
                    include_self=True,
                )
            w_tok = torch.exp((scores - m[v_doc]).clamp(min=-50.0, max=0.0))
            w_sink = torch.exp((tau - m).clamp(min=-50.0, max=0.0))

            denom = w_sink.clone()
            denom.index_add_(0, v_doc, w_tok)
            denom_safe = denom.clamp(min=1e-9)
            attn = w_tok / denom_safe[v_doc]
            sink_mass = w_sink / denom_safe

            o_ctx = torch.zeros((b_sz, self.ctx_dim), device=dev, dtype=torch.float32)
            o_ctx.index_add_(0, v_doc, (attn.unsqueeze(-1) * v_ctx).reshape(-1, self.ctx_dim))

            o_num = torch.zeros((b_sz, self.num_dim), device=dev, dtype=torch.float32)
            o_num.index_add_(
                0, v_doc, (attn.unsqueeze(-1) * n_t.unsqueeze(1)).reshape(-1, self.num_dim)
            )
            log_norm = 0.5 * torch.log1p((o_ctx.view(b_sz, k_q, self.d_v) ** 2).sum(dim=-1))
        return o_ctx, o_num, sink_mass, log_norm


class StructuredNullKeyEP(nn.Module):
    """Unified zero-side-channel Structured Null-Key Efficient Probing (Apollo v4).

    Purely reads backbone representations ``(h, x0)`` with ZERO hand-engineered raw numeric
    side-channel while retaining every structural advantage validated on both acute ICU and
    long-horizon primary-care timelines:
      1. Explicitly preserves ``[PATIENT]`` prefix tokens with exact 0.0 temporal penalty.
      2. Independent per-query value slices (default ``K=16, d_v=32 -> 512``) + 8 monotonic
         (spanning chronic ``0.001`` to acute ``2.0``) and 8 log-time band-pass queries over
         clinical-relative recency ``rel_rec_min = t_last - t_i``.
      3. Routes ``pred_gap_min`` strictly to the null-sink logit (clean missingness/staleness).
      4. Emits ``(o_ctx, sink_mass, log_norm)`` so missingness and extreme norms bypass RMSNorm.
    """

    _BAND_ANCHORS_MIN: tuple[float, ...] = (
        0.0,
        240.0,
        720.0,
        1440.0,
        4320.0,
        10080.0,
        43200.0,
        525600.0,
    )

    def __init__(
        self,
        hidden_size: int,
        *,
        n_queries: int = 16,
        d_q: int = 64,
        d_v: int = 32,
    ) -> None:
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.n_queries = int(n_queries)
        self.d_q = int(d_q)
        self.d_v = int(d_v)
        self.ctx_dim = self.n_queries * self.d_v

        self.norm_h = RMSNorm(hidden_size)
        self.norm_x0 = RMSNorm(hidden_size)
        self.k_h_proj = nn.Linear(hidden_size, d_q, bias=False)
        self.k_x0_proj = nn.Linear(hidden_size, d_q, bias=False)
        self.v_h_proj = nn.Linear(hidden_size, self.ctx_dim, bias=False)
        self.v_x0_proj = nn.Linear(hidden_size, self.ctx_dim, bias=False)
        for lin in (self.k_h_proj, self.k_x0_proj, self.v_h_proj, self.v_x0_proj):
            nn.init.normal_(lin.weight, mean=0.0, std=0.02)

        self.queries = nn.Parameter(torch.randn(self.n_queries, d_q, dtype=torch.float32) * 0.02)

        n_mono = self.n_queries // 2
        n_band = self.n_queries - n_mono
        alpha_parts: list[torch.Tensor] = []
        beta_parts: list[torch.Tensor] = []
        mu_parts: list[torch.Tensor] = []
        if n_mono > 0:
            alpha_parts.append(
                torch.logspace(math.log10(0.001), math.log10(2.0), n_mono, dtype=torch.float32)
            )
            beta_parts.append(torch.full((n_mono,), 0.002, dtype=torch.float32))
            mu_parts.append(torch.zeros(n_mono, dtype=torch.float32))
        if n_band > 0:
            alpha_parts.append(torch.full((n_band,), 0.01, dtype=torch.float32))
            beta_parts.append(torch.full((n_band,), 0.15, dtype=torch.float32))
            ref_log = np.log1p(np.asarray(self._BAND_ANCHORS_MIN, dtype=np.float64))
            grid = np.interp(
                np.linspace(0.0, len(ref_log) - 1.0, n_band), np.arange(len(ref_log)), ref_log
            )
            mu_parts.append(torch.from_numpy(grid.astype(np.float32)))

        alpha_init = torch.cat(alpha_parts)
        beta_init = torch.cat(beta_parts)
        mu_init = torch.cat(mu_parts)
        self.alpha_raw = nn.Parameter(torch.log(torch.expm1(alpha_init)))
        self.beta_raw = nn.Parameter(torch.log(torch.expm1(beta_init)))
        self.band_mu = nn.Parameter(mu_init)
        self.null_sink_tau = nn.Parameter(torch.full((self.n_queries,), -2.0, dtype=torch.float32))
        self.gap_sink_raw = nn.Parameter(
            torch.full((self.n_queries,), math.log(math.expm1(0.05)), dtype=torch.float32)
        )

    def forward(
        self,
        h: torch.Tensor,
        batch: PackedBatch,
        x0: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Pool packed sequences into ``(o_ctx, sink_mass, log_norm)``."""
        h_2d = h[0]
        b_sz = int(batch.last_idx.numel())
        k_q = self.n_queries
        dev = h_2d.device

        # Fast Triton path on CUDA (unique_doc=True => zero-atomic backward, zero syncs)
        if can_use_triton_pooler(h, self.d_v) and batch.real_tot > 0:
            rt = int(batch.real_tot)
            # Run dense KV GEMMs in bf16 tensor cores on CUDA, then promote to FP32 for exact
            # temporal log-decay, softmax, and Triton null-key reduction.
            with torch.amp.autocast(
                device_type=dev.type, dtype=torch.bfloat16, enabled=(dev.type == "cuda")
            ):
                h_v = self.norm_h(h_2d[:rt])
                k_proj = self.k_h_proj(h_v)
                v_proj = self.v_h_proj(h_v)
                if x0 is not None:
                    x0_v = self.norm_x0(x0[0, :rt])
                    k_proj = k_proj + self.k_x0_proj(x0_v)
                    v_proj = v_proj + self.v_x0_proj(x0_v)
            with torch.amp.autocast(device_type=dev.type, enabled=False):
                k = k_proj.float()
                v_ctx = v_proj.float().view(rt, k_q, self.d_v)
                content_scores = (k @ self.queries.float().t()) * (self.d_q**-0.5)
                t_all = batch.time_min[0, :rt].float()
                valid_rt = (batch.doc_id[:rt] < b_sz) & (batch.code[0, :rt] != PAD_ID)
                gap_m = (
                    batch.pred_gap_min.float().clamp(min=0.0)
                    if batch.pred_gap_min is not None
                    else torch.zeros(b_sz, device=dev, dtype=torch.float32)
                )
                tau_doc = self.null_sink_tau.float().unsqueeze(0) + torch.log1p(gap_m).unsqueeze(
                    -1
                ) * F.softplus(self.gap_sink_raw.float()).unsqueeze(0)
                anc_doc = torch.arange(b_sz, device=dev, dtype=torch.long)
                return causal_null_key_pool_triton(
                    content_scores,
                    v_ctx,
                    t_all,
                    batch.is_prefix[0, :rt],
                    valid_rt,
                    batch.cu_seqlens,
                    batch.last_idx,
                    anc_doc,
                    tau_doc,
                    F.softplus(self.alpha_raw.float()),
                    F.softplus(self.beta_raw.float()),
                    self.band_mu.float().clamp(0.0, 16.0),
                    unique_doc=True,
                )

        valid = (batch.doc_id < b_sz) & (batch.code[0] != PAD_ID)
        v_doc = batch.doc_id[valid]
        if int(v_doc.numel()) == 0:
            zero_anchor = h_2d.float().sum() * 0.0
            if x0 is not None:
                zero_anchor = zero_anchor + x0[0].float().sum() * 0.0
            return (
                torch.zeros((b_sz, self.ctx_dim), device=dev, dtype=torch.float32) + zero_anchor,
                torch.ones((b_sz, k_q), device=dev, dtype=torch.float32) + zero_anchor,
                torch.zeros((b_sz, k_q), device=dev, dtype=torch.float32) + zero_anchor,
            )

        is_pref_v = batch.is_prefix[0, valid]
        t_m_all = batch.time_min[0].float()
        t_last = t_m_all[batch.last_idx]
        rel_rec_min = (t_last[v_doc] - t_m_all[valid]).clamp(min=0.0)
        rel_rec_min = torch.where(is_pref_v, torch.zeros_like(rel_rec_min), rel_rec_min)
        log_r = torch.log1p(rel_rec_min)
        gap_m = (
            batch.pred_gap_min.float().clamp(min=0.0)
            if batch.pred_gap_min is not None
            else torch.zeros(b_sz, device=dev, dtype=torch.float32)
        )
        gap_log = torch.log1p(gap_m)

        with torch.amp.autocast(device_type=dev.type, enabled=False):
            h_v = self.norm_h(h_2d[valid].float())
            k = self.k_h_proj(h_v)
            v_ctx = self.v_h_proj(h_v)
            if x0 is not None:
                x0_v = self.norm_x0(x0[0, valid].float())
                k = k + self.k_x0_proj(x0_v)
                v_ctx = v_ctx + self.v_x0_proj(x0_v)
            v_ctx = v_ctx.view(-1, k_q, self.d_v)

            alpha_w = F.softplus(self.alpha_raw.float())
            beta_w = F.softplus(self.beta_raw.float())
            mu = self.band_mu.float().clamp(0.0, 16.0)
            diff = log_r.unsqueeze(-1) - mu.unsqueeze(0)
            time_pen = log_r.unsqueeze(-1) * alpha_w.unsqueeze(0) + (
                diff * diff
            ) * beta_w.unsqueeze(0)
            time_pen = time_pen.masked_fill(is_pref_v.unsqueeze(-1), 0.0)
            scores = (k @ self.queries.float().t()) * (self.d_q**-0.5) - time_pen

            tau = self.null_sink_tau.float().unsqueeze(0) + gap_log.unsqueeze(-1) * F.softplus(
                self.gap_sink_raw.float()
            ).unsqueeze(0)
            with torch.no_grad():
                m = tau.detach().clone()
                m.scatter_reduce_(
                    0,
                    v_doc.unsqueeze(-1).expand(-1, k_q),
                    scores.detach(),
                    reduce="amax",
                    include_self=True,
                )
            w_tok = torch.exp((scores - m[v_doc]).clamp(min=-80.0, max=0.0))
            w_sink = torch.exp((tau - m).clamp(min=-80.0, max=0.0))

            denom = w_sink + torch.zeros_like(w_sink).index_add(0, v_doc, w_tok)
            denom_safe = denom.clamp(min=1e-12)
            attn = w_tok / denom_safe[v_doc]
            sink_mass = w_sink / denom_safe

            o_ctx = torch.zeros((b_sz, self.ctx_dim), device=dev, dtype=torch.float32).index_add(
                0, v_doc, (attn.unsqueeze(-1) * v_ctx).reshape(-1, self.ctx_dim)
            )
            log_norm = 0.5 * torch.log1p((o_ctx.view(b_sz, k_q, self.d_v) ** 2).sum(dim=-1))
        return o_ctx, sink_mass, log_norm

    def forward_at_anchors(
        self,
        h: torch.Tensor,
        batch: PackedBatch,
        anc_idx: torch.Tensor,
        anc_doc: torch.Tensor,
        *,
        anc_gap_min: torch.Tensor | None = None,
        x0: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Strictly causal multi-anchor pooling (exact match to ``forward()`` at ``last_idx``)."""
        s_n = int(anc_idx.numel())
        b_sz = int(batch.last_idx.numel())
        dev = h.device
        k_q = self.n_queries
        if s_n == 0:
            zero_anchor = h.float().sum() * 0.0 + (
                x0.float().sum() * 0.0 if x0 is not None else 0.0
            )
            return (
                torch.zeros((0, self.ctx_dim), device=dev, dtype=torch.float32) + zero_anchor,
                torch.ones((0, k_q), device=dev, dtype=torch.float32) + zero_anchor,
                torch.zeros((0, k_q), device=dev, dtype=torch.float32) + zero_anchor,
            )

        # Fast Fused Triton Causal Null-Key Pooling path on CUDA
        if can_use_triton_pooler(h, self.d_v) and batch.real_tot > 0:
            rt = int(batch.real_tot)
            # Run dense KV GEMMs in bf16 tensor cores on CUDA, then promote to FP32 for exact
            # temporal log-decay, softmax, and Triton null-key reduction.
            with torch.amp.autocast(
                device_type=dev.type, dtype=torch.bfloat16, enabled=(dev.type == "cuda")
            ):
                h_n = self.norm_h(h[0, :rt])
                k_proj = self.k_h_proj(h_n)
                v_proj = self.v_h_proj(h_n)
                if x0 is not None:
                    x0_n = self.norm_x0(x0[0, :rt])
                    k_proj = k_proj + self.k_x0_proj(x0_n)
                    v_proj = v_proj + self.v_x0_proj(x0_n)
            with torch.amp.autocast(device_type=dev.type, enabled=False):
                k_t = k_proj.float()
                v_ctx = v_proj.float().view(rt, k_q, self.d_v)
                content_scores = (k_t @ self.queries.float().t()) * (self.d_q**-0.5)
                t_all = batch.time_min[0, :rt].float()
                valid_rt = (batch.doc_id[:rt] < b_sz) & (batch.code[0, :rt] != PAD_ID)
                gap_all = (
                    anc_gap_min.float().clamp(min=0.0)
                    if anc_gap_min is not None
                    else torch.zeros(s_n, device=dev, dtype=torch.float32)
                )
                tau_s = self.null_sink_tau.float().unsqueeze(0) + torch.log1p(gap_all).unsqueeze(
                    -1
                ) * F.softplus(self.gap_sink_raw.float()).unsqueeze(0)
                return causal_null_key_pool_triton(
                    content_scores,
                    v_ctx,
                    t_all,
                    batch.is_prefix[0, :rt],
                    valid_rt,
                    batch.cu_seqlens,
                    anc_idx,
                    anc_doc,
                    tau_s,
                    F.softplus(self.alpha_raw.float()),
                    F.softplus(self.beta_raw.float()),
                    self.band_mu.float().clamp(0.0, 16.0),
                    unique_doc=False,
                )

        # Exact PyTorch fallback (CPU or non-power-of-2 d_v)
        valid = (batch.doc_id < b_sz) & (batch.code[0] != PAD_ID)
        v_idx = torch.nonzero(valid, as_tuple=False).squeeze(-1)
        if int(v_idx.numel()) == 0:
            zero_anchor = h.float().sum() * 0.0 + (
                x0.float().sum() * 0.0 if x0 is not None else 0.0
            )
            return (
                torch.zeros((s_n, self.ctx_dim), device=dev, dtype=torch.float32) + zero_anchor,
                torch.ones((s_n, k_q), device=dev, dtype=torch.float32) + zero_anchor,
                torch.zeros((s_n, k_q), device=dev, dtype=torch.float32) + zero_anchor,
            )

        v_doc = batch.doc_id[v_idx]
        t_all = batch.time_min[0].float()
        is_pref_all = batch.is_prefix[0]
        with torch.amp.autocast(device_type=dev.type, enabled=False):
            h_n = self.norm_h(h[0, v_idx].float())
            k_t = self.k_h_proj(h_n).float()
            v_ctx = self.v_h_proj(h_n).float()
            if x0 is not None:
                x0_n = self.norm_x0(x0[0, v_idx].float())
                k_t = k_t + self.k_x0_proj(x0_n).float()
                v_ctx = v_ctx + self.v_x0_proj(x0_n).float()
            v_ctx = v_ctx.view(-1, k_q, self.d_v)
            content_scores = (k_t @ self.queries.float().t()) * (self.d_q**-0.5)

            alpha_w = F.softplus(self.alpha_raw.float())
            beta_w = F.softplus(self.beta_raw.float())
            mu = self.band_mu.float().clamp(0.0, 16.0)
            gap_all = (
                anc_gap_min.float().clamp(min=0.0)
                if anc_gap_min is not None
                else torch.zeros(s_n, device=dev, dtype=torch.float32)
            )
            tau_all = self.null_sink_tau.float().unsqueeze(0) + torch.log1p(gap_all).unsqueeze(
                -1
            ) * F.softplus(self.gap_sink_raw.float()).unsqueeze(0)

            o_out = torch.zeros((s_n, self.ctx_dim), device=dev, dtype=torch.float32)
            sink_out = torch.ones((s_n, k_q), device=dev, dtype=torch.float32)

            # Group anchors into per-document rank slots to vectorize across documents
            doc_counts = torch.bincount(anc_doc, minlength=b_sz)
            max_slots = int(doc_counts.max().item()) if int(doc_counts.numel()) > 0 else 0
            order = torch.argsort(anc_doc, stable=True)
            sorted_doc = anc_doc[order]
            slot_in_doc = torch.empty_like(order)
            cum_doc = torch.cumsum(doc_counts, dim=0)
            starts = cum_doc - doc_counts
            slot_in_doc[order] = (
                torch.arange(s_n, device=dev, dtype=torch.long) - starts[sorted_doc]
            )

            for r in range(max_slots):
                sel_s = torch.nonzero(slot_in_doc == r, as_tuple=False).squeeze(-1)
                if int(sel_s.numel()) == 0:
                    continue
                d_r = anc_doc[sel_s]
                doc_to_s = torch.full((b_sz,), -1, device=dev, dtype=torch.long)
                doc_to_s[d_r] = sel_s
                tok_s = doc_to_s[v_doc]
                ok = (tok_s >= 0) & (v_idx <= anc_idx[torch.clamp(tok_s, min=0)])
                if not bool(ok.any()):
                    continue
                s_ok = tok_s[ok]
                t_anc_ok = t_all[anc_idx[s_ok]]
                rel_rec = (t_anc_ok - t_all[v_idx[ok]]).clamp(min=0.0)
                is_p_ok = is_pref_all[v_idx[ok]]
                rel_rec = torch.where(is_p_ok, torch.zeros_like(rel_rec), rel_rec)
                log_r = torch.log1p(rel_rec)
                diff = log_r.unsqueeze(-1) - mu.unsqueeze(0)
                time_pen = log_r.unsqueeze(-1) * alpha_w.unsqueeze(0) + (
                    diff * diff
                ) * beta_w.unsqueeze(0)
                time_pen = time_pen.masked_fill(is_p_ok.unsqueeze(-1), 0.0)
                sc = content_scores[ok] - time_pen

                # Local dense index 0..len(sel_s)-1
                inv_s = torch.full((s_n,), -1, device=dev, dtype=torch.long)
                inv_s[sel_s] = torch.arange(int(sel_s.numel()), device=dev, dtype=torch.long)
                loc_s = inv_s[s_ok]
                tau_r = tau_all[sel_s]
                with torch.no_grad():
                    m_r = tau_r.detach().clone()
                    m_r.scatter_reduce_(
                        0,
                        loc_s.unsqueeze(-1).expand(-1, k_q),
                        sc.detach(),
                        reduce="amax",
                        include_self=True,
                    )
                w_tok = torch.exp((sc - m_r[loc_s]).clamp(min=-80.0, max=0.0))
                w_sink = torch.exp((tau_r - m_r).clamp(min=-80.0, max=0.0))
                denom = (w_sink + torch.zeros_like(w_sink).index_add(0, loc_s, w_tok)).clamp(
                    min=1e-12
                )
                attn = w_tok / denom[loc_s]
                o_r = torch.zeros(
                    (int(sel_s.numel()), self.ctx_dim), device=dev, dtype=torch.float32
                ).index_add(0, loc_s, (attn.unsqueeze(-1) * v_ctx[ok]).reshape(-1, self.ctx_dim))
                o_out[sel_s] = o_r
                sink_out[sel_s] = w_sink / denom

            log_norm = 0.5 * torch.log1p((o_out.view(s_n, k_q, self.d_v) ** 2).sum(dim=-1))
        return o_out, sink_out, log_norm


class PromptProbeHead(nn.Module):
    """Ultra-lean (~0.8K params) learned virtual-concept query for ``ApolloQuerySurvHead``.

    Learns a single query embedding ``e_task in R^H`` plus a linear bin mixer ``K -> out_dim``
    over the frozen pretrained ``ApolloQuerySurvHead`` log-hazard vector. Supports both binary
    classification (``out_dim=1``) and 2-cause competing-risk PE survival (``out_dim=2*K_task``).
    """

    def __init__(
        self,
        hidden_size: int,
        *,
        n_surv_bins_pretrain: int,
        out_dim: int = 1,
        prior_logit: float = 0.0,
        n_prompts: int = 1,
    ) -> None:
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.n_surv_bins_pretrain = int(n_surv_bins_pretrain)
        self.out_dim = int(out_dim)
        self.n_prompts = max(1, int(n_prompts))
        self.prompt_emb = nn.Parameter(
            torch.randn(self.n_prompts, self.hidden_size, dtype=torch.float32) * 0.02
        )
        self.bin_mix = nn.Linear(
            self.n_prompts * self.n_surv_bins_pretrain, self.out_dim, bias=True
        )
        nn.init.normal_(self.bin_mix.weight, mean=0.0, std=0.05)
        with torch.no_grad():
            self.bin_mix.bias.fill_(float(prior_logit))


class CanonicalLinearHead(nn.Module):
    """Pure linear head on frozen ``h_last`` (binary logistic or proportional-hazards PE)."""

    def __init__(
        self,
        hidden_size: int,
        *,
        task_type: TaskType = "binary",
        n_surv_bins: int = 6,
        prior_logit: float = 0.0,
        init_log_haz: NDArray[np.float64] | None = None,
    ) -> None:
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.task_type: TaskType = task_type
        self.n_surv_bins = int(n_surv_bins)
        if task_type == "binary":
            self.weight = nn.Parameter(torch.zeros(1, self.hidden_size, dtype=torch.float32))
            self.bias = nn.Parameter(torch.tensor([float(prior_logit)], dtype=torch.float32))
        else:
            self.weight = nn.Parameter(torch.zeros(2, self.hidden_size, dtype=torch.float32))
            if init_log_haz is not None:
                b_init = torch.as_tensor(init_log_haz, dtype=torch.float32).reshape(
                    2, self.n_surv_bins
                )
            else:
                b_init = torch.full((2, self.n_surv_bins), -8.0, dtype=torch.float32)
            self.bias = nn.Parameter(b_init)

    def forward(self, h_last: torch.Tensor) -> torch.Tensor:
        """Return binary logits ``[B, 1]`` or competing-risk natural-log hazards ``[B, 2, K]``."""
        with torch.amp.autocast(device_type=h_last.device.type, enabled=False):
            hf = h_last.float()
            if self.task_type == "binary":
                return F.linear(hf, self.weight.float(), self.bias.float())
            lin = F.linear(hf, self.weight.float())  # [B, 2]
            return lin.unsqueeze(-1) + self.bias.float().unsqueeze(0)


class MotorCanonicalSurvHead(nn.Module):
    """Stanford FEMR MOTOR-native low-rank survival probe reusing pretrained ``final_layer``.

    Matches ``femr/src/femr/models/linear_probe.py:228-265`` & ``scripts.py:261-268``: projects
    ``h_last`` through pretrained ``MotorSurvivalHead.final_layer`` into ``[B, K_pretrain, D-1]``,
    slices the ``n_active_bins`` intervals intersecting ``(0, tar_days]``, and scores each cause
    with a single low-rank vector ``(cause_weight[c], cause_bias[c])`` in base-2 hazard space,
    returning natural-log daily hazards ``ln(2) * log2_haz`` of shape ``[B, 2, n_active_bins]``.
    """

    def __init__(self, surv_head: MotorSurvivalHead, *, n_active_bins: int) -> None:
        super().__init__()
        if not isinstance(surv_head.final_layer, nn.Linear):
            raise SpecError("MotorCanonicalSurvHead requires MotorSurvivalHead.final_layer")
        self.n_pretrain_bins = int(surv_head.n_bins)
        self.dim = int(surv_head.dim)
        self.n_active_bins = max(1, min(int(n_active_bins), self.n_pretrain_bins))
        self.final_layer: nn.Linear = copy.deepcopy(surv_head.final_layer)
        self.cause_weight = nn.Parameter(torch.zeros(2, self.dim - 1, dtype=torch.float32))
        self.cause_bias = nn.Parameter(torch.full((2, 1), -10.0, dtype=torch.float32))

    def project_binned(self, h_last: torch.Tensor) -> torch.Tensor:
        """Compute active time-binned representations ``[B, n_active_bins, D - 1]`` in FP32."""
        b_sz = int(h_last.shape[0])
        h_in = (
            h_last
            if torch.is_autocast_enabled(h_last.device.type)
            else h_last.to(self.final_layer.weight.dtype)
        )
        binned = self.final_layer(h_in).float().view(b_sz, self.n_pretrain_bins, self.dim - 1)
        return binned[:, : self.n_active_bins, :]

    def forward(self, h_last: torch.Tensor, *, frozen_final: bool = False) -> torch.Tensor:
        """Return competing-risk natural-log daily hazards ``[B, 2, n_active_bins]``."""
        if frozen_final:
            with torch.no_grad():
                binned = self.project_binned(h_last)
        else:
            binned = self.project_binned(h_last)
        with torch.amp.autocast(device_type=h_last.device.type, enabled=False):
            log2_h = torch.einsum("bkd,cd->bck", binned.float(), self.cause_weight.float())
            log2_h = log2_h + self.cause_bias.float().view(1, 2, 1)
            return (math.log(2.0) * log2_h).clamp(-25.0, 5.0)


class ResidualSwiGLUHead(nn.Module):
    """Norm-preserving linear + SwiGLU residual head with near-exact step-0 prior calibration."""

    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        *,
        hidden_dim: int = 192,
        dropout: float = 0.15,
    ) -> None:
        super().__init__()
        self.w_lin = nn.Linear(int(in_dim), int(out_dim), bias=True)
        self.w_gu = nn.Linear(int(in_dim), 2 * int(hidden_dim), bias=True)
        self.drop: nn.Module = nn.Dropout(float(dropout)) if dropout > 0.0 else nn.Identity()
        self.w_out = nn.Linear(int(hidden_dim), int(out_dim), bias=False)
        nn.init.normal_(self.w_lin.weight, mean=0.0, std=1e-3)
        nn.init.zeros_(self.w_lin.bias)
        nn.init.normal_(self.w_gu.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.w_gu.bias)
        nn.init.zeros_(self.w_out.weight)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        """Compute ``w_lin(z) + w_out(drop(SiLU(W_g(z)) * W_u(z)))``."""
        g, u = self.w_gu(z).chunk(2, dim=-1)
        h = self.drop(F.silu(g) * u)
        return self.w_lin(z) + self.w_out(h)


class DownstreamClassifier(nn.Module):
    """Unified downstream predictor supporting binary and 2-cause competing-risk PE survival.

    Supports ``readout="ep"`` (lean Null-Key EP), ``readout="structured_ep"`` (zero-side-channel
    StructuredNullKeyEP + norm-preserving ResidualSwiGLUHead), ``readout="numeric_ep_v3"``
    (dual-stream numeric-aware EP + ResidualSwiGLUHead), and ``readout="linear"``.
    Owns its own trainable ``query_time_plr`` (warm-initialized from ``model.time_plr`` when
    present, or trained from scratch alongside the probe head) so baselines without pretrained
    ``time_plr`` (CLMBR-T, MOTOR, CEHR-GPT, Delphi-2M, ETHOS) never receive frozen random noise.
    """

    def __init__(
        self,
        model: FoundationModel,
        *,
        task_type: TaskType = "binary",
        n_queries: int = 8,
        attn_dq: int = 64,
        attn_dv: int = 64,
        attn_dropout: float = 0.0,
        ep_use_x0: bool = False,
        prior_logit: float = 0.0,
        n_surv_bins: int = 6,
        init_log_haz: NDArray[np.float64] | None = None,
        readout: str = "ep",
        warmstart_ep: bool = True,
        structured_head_hidden_dim: int = 64,
        structured_hlast_skip: bool = False,
        prompt_n_queries: int = 1,
    ) -> None:
        super().__init__()
        self.model = model
        self.task_type: TaskType = task_type
        self.n_surv_bins = int(n_surv_bins)
        self.readout = str(readout)
        h_dim = model.spec.hidden_size
        time_dim = model.spec.time_dim
        out_dim = 1 if task_type == "binary" else (2 * self.n_surv_bins)

        self.query_time_plr = TimePLR(d_c=time_dim)
        pretrained_plr = getattr(model, "time_plr", None)
        if isinstance(pretrained_plr, TimePLR):
            self.query_time_plr.load_state_dict(pretrained_plr.state_dict())

        self.ep_pool: NullKeyEfficientProbing | None = None
        self.ep_norm: RMSNorm | None = None
        self.ep_head: nn.Linear | None = None
        self.s4_pool: StructuredNullKeyEP | None = None
        self.s4_ctx_norm: RMSNorm | None = None
        self.s4_hlast_norm: RMSNorm | None = None
        self.s4_hlast_proj: nn.Linear | None = None
        self.s4_q_norm: RMSNorm | None = None
        self.s4_head: ResidualSwiGLUHead | None = None
        self.s4_hlast_skip: nn.Linear | None = None
        self.v3_pool: NumericAwareEP | None = None
        self.v3_ctx_norm: RMSNorm | None = None
        self.v3_hlast_norm: RMSNorm | None = None
        self.v3_hlast_proj: nn.Linear | None = None
        self.v3_q_norm: RMSNorm | None = None
        self.v3_head: ResidualSwiGLUHead | None = None
        self.prompt_head: PromptProbeHead | None = None
        self.canon_lin: CanonicalLinearHead | None = None
        self.motor_canon_surv: MotorCanonicalSurvHead | None = None
        self.warmstarted_from_query_surv: bool = False

        from apollo.modeling.objectives.motor import MotorSurvivalHead
        from apollo.modeling.objectives.unified_gen_surv import ApolloQuerySurvHead

        surv_head = getattr(model, "surv_head", None)
        bias_target: nn.Parameter | None = None
        if self.readout == "canonical_linear":
            if task_type == "competing_risk" and isinstance(surv_head, MotorSurvivalHead):
                self.motor_canon_surv = MotorCanonicalSurvHead(
                    surv_head, n_active_bins=self.n_surv_bins
                )
                self.n_surv_bins = self.motor_canon_surv.n_active_bins
            else:
                self.canon_lin = CanonicalLinearHead(
                    h_dim,
                    task_type=task_type,
                    n_surv_bins=self.n_surv_bins,
                    prior_logit=prior_logit,
                    init_log_haz=init_log_haz,
                )
        elif self.readout == "prompt_probe":
            if not isinstance(surv_head, ApolloQuerySurvHead):
                raise SpecError(
                    "readout='prompt_probe' requires a checkpoint pretrained with "
                    "use_query_surv=True (ApolloQuerySurvHead / unified_v4)"
                )
            self.prompt_head = PromptProbeHead(
                h_dim,
                n_surv_bins_pretrain=surv_head.n_bins,
                out_dim=out_dim,
                prior_logit=prior_logit,
                n_prompts=prompt_n_queries,
            )
            bias_target = self.prompt_head.bin_mix.bias
        elif self.readout == "structured_ep":
            self.s4_pool = StructuredNullKeyEP(h_dim, n_queries=n_queries, d_q=attn_dq, d_v=attn_dv)
            self.s4_ctx_norm = RMSNorm(self.s4_pool.ctx_dim)
            h_last_dim = min(128, h_dim)
            self.s4_hlast_norm = RMSNorm(h_dim)
            self.s4_hlast_proj = nn.Linear(h_dim, h_last_dim, bias=False)
            nn.init.normal_(self.s4_hlast_proj.weight, mean=0.0, std=0.02)
            self.s4_q_norm = RMSNorm(time_dim)
            in_dim = self.s4_pool.ctx_dim + h_last_dim + time_dim + 2 * self.s4_pool.n_queries
            self.s4_head = ResidualSwiGLUHead(
                in_dim=in_dim,
                out_dim=out_dim,
                hidden_dim=int(structured_head_hidden_dim),
                dropout=attn_dropout,
            )
            if structured_hlast_skip:
                self.s4_hlast_skip = nn.Linear(h_dim, out_dim, bias=False)
                nn.init.zeros_(self.s4_hlast_skip.weight)
            if (
                warmstart_ep
                and isinstance(surv_head, ApolloQuerySurvHead)
                and surv_head.pooler.n_queries == self.s4_pool.n_queries
                and surv_head.pooler.d_q == self.s4_pool.d_q
                and surv_head.pooler.d_v == self.s4_pool.d_v
                and surv_head.time_cond_dim == time_dim
            ):
                self.s4_pool.load_state_dict(surv_head.pooler.state_dict(), strict=True)
                self.s4_ctx_norm.load_state_dict(surv_head.ctx_norm.state_dict(), strict=True)
                self.s4_hlast_norm.load_state_dict(surv_head.hlast_norm.state_dict(), strict=True)
                self.s4_hlast_proj.load_state_dict(surv_head.hlast_proj.state_dict(), strict=True)
                self.s4_q_norm.load_state_dict(surv_head.q_norm.state_dict(), strict=True)
                self.warmstarted_from_query_surv = True
            bias_target = self.s4_head.w_lin.bias
        elif self.readout == "numeric_ep_v3":
            self.v3_pool = NumericAwareEP(h_dim, n_queries=n_queries, d_q=attn_dq, d_v=attn_dv)
            self.v3_ctx_norm = RMSNorm(self.v3_pool.ctx_dim)
            h_last_dim = min(128, h_dim)
            self.v3_hlast_norm = RMSNorm(h_dim)
            self.v3_hlast_proj = nn.Linear(h_dim, h_last_dim, bias=False)
            nn.init.normal_(self.v3_hlast_proj.weight, mean=0.0, std=0.02)
            self.v3_q_norm = RMSNorm(time_dim)
            in_dim = (
                self.v3_pool.ctx_dim
                + h_last_dim
                + time_dim
                + self.v3_pool.num_dim
                + 2 * self.v3_pool.n_queries
            )
            self.v3_head = ResidualSwiGLUHead(
                in_dim=in_dim,
                out_dim=out_dim,
                hidden_dim=192,
                dropout=attn_dropout,
            )
            bias_target = self.v3_head.w_lin.bias
        else:
            if self.readout == "linear":
                feat_dim = h_dim + time_dim
            else:
                self.ep_pool = NullKeyEfficientProbing(
                    h_dim,
                    n_queries=n_queries,
                    d_q=attn_dq,
                    d_v=attn_dv,
                    attn_dropout=attn_dropout,
                    use_x0=ep_use_x0,
                )
                feat_dim = self.ep_pool.out_dim + time_dim
            self.ep_norm = RMSNorm(feat_dim)
            self.ep_head = nn.Linear(feat_dim, out_dim)
            nn.init.zeros_(self.ep_head.weight)
            bias_target = self.ep_head.bias

        if bias_target is not None:
            with torch.no_grad():
                if task_type == "binary":
                    bias_target.fill_(float(prior_logit))
                elif init_log_haz is not None:
                    bias_target.copy_(
                        torch.as_tensor(init_log_haz.reshape(-1), dtype=torch.float32)
                    )
                else:
                    bias_target.fill_(-8.0)

    def warmstart_pool_modules(self) -> list[nn.Module]:
        """Return pretrained pooler modules warm-started from ``ApolloQuerySurvHead``."""
        if self.readout == "structured_ep" and self.warmstarted_from_query_surv:
            assert (
                self.s4_pool is not None
                and self.s4_ctx_norm is not None
                and self.s4_hlast_norm is not None
                and self.s4_hlast_proj is not None
                and self.s4_q_norm is not None
            )
            return [
                self.s4_pool,
                self.query_time_plr,
                self.s4_ctx_norm,
                self.s4_hlast_norm,
                self.s4_hlast_proj,
                self.s4_q_norm,
            ]
        return []

    def probe_head_modules(self) -> list[nn.Module]:
        """Return trainable readout head modules for frozen probing and caching."""
        if self.readout == "canonical_linear":
            if self.motor_canon_surv is not None:
                return [self.motor_canon_surv]
            assert self.canon_lin is not None
            return [self.canon_lin]
        if self.readout == "prompt_probe":
            assert self.prompt_head is not None
            return [self.prompt_head]
        if self.readout == "structured_ep":
            assert (
                self.s4_pool is not None
                and self.s4_ctx_norm is not None
                and self.s4_hlast_norm is not None
                and self.s4_hlast_proj is not None
                and self.s4_q_norm is not None
                and self.s4_head is not None
            )
            mods_s4: list[nn.Module] = [
                self.s4_pool,
                self.query_time_plr,
                self.s4_ctx_norm,
                self.s4_hlast_norm,
                self.s4_hlast_proj,
                self.s4_q_norm,
                self.s4_head,
            ]
            if self.s4_hlast_skip is not None:
                mods_s4.append(self.s4_hlast_skip)
            return mods_s4
        if self.readout == "numeric_ep_v3":
            assert (
                self.v3_pool is not None
                and self.v3_ctx_norm is not None
                and self.v3_hlast_norm is not None
                and self.v3_hlast_proj is not None
                and self.v3_q_norm is not None
                and self.v3_head is not None
            )
            return [
                self.v3_pool,
                self.query_time_plr,
                self.v3_ctx_norm,
                self.v3_hlast_norm,
                self.v3_hlast_proj,
                self.v3_q_norm,
                self.v3_head,
            ]
        assert self.ep_norm is not None and self.ep_head is not None
        mods: list[nn.Module] = [self.query_time_plr, self.ep_norm, self.ep_head]
        if self.ep_pool is not None:
            mods.insert(0, self.ep_pool)
        return mods

    def forward_logits(self, batch: PackedBatch, *, frozen_backbone: bool = False) -> torch.Tensor:
        """Return binary logits ``[B]`` or competing-risk daily log-hazards ``[B, 2, K]``."""
        dev = batch.code.device
        use_amp = dev.type == "cuda"
        if frozen_backbone:
            with (
                torch.no_grad(),
                torch.amp.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=use_amp),
            ):
                h, x0 = self.model.encode(batch, return_x0=True)
        else:
            with torch.amp.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=use_amp):
                h, x0 = self.model.encode(batch, return_x0=True)

        if self.readout == "canonical_linear":
            h_last = h[0, batch.last_idx].float()
            if self.motor_canon_surv is not None:
                return self.motor_canon_surv(h_last, frozen_final=frozen_backbone)
            assert self.canon_lin is not None
            out_cl = self.canon_lin(h_last).float()
            return out_cl.squeeze(-1) if self.task_type == "binary" else out_cl

        if batch.pred_gap_min is None or batch.pred_age_yrs is None:
            raise DataError(
                "DownstreamClassifier requires batch.pred_gap_min and batch.pred_age_yrs"
            )
        c_query = self.query_time_plr(batch.pred_gap_min, batch.pred_age_yrs).float()

        if self.readout == "prompt_probe":
            from apollo.modeling.objectives.unified_gen_surv import ApolloQuerySurvHead

            surv_head = getattr(self.model, "surv_head", None)
            assert self.prompt_head is not None and isinstance(surv_head, ApolloQuerySurvHead)
            b_sz = int(batch.last_idx.numel())
            anc_doc = torch.arange(b_sz, device=dev, dtype=torch.long)
            if frozen_backbone:
                with torch.no_grad():
                    z_base, o_ctx_n = surv_head.encode_anchors(
                        h,
                        x0,
                        batch,
                        self.query_time_plr,
                        batch.last_idx,
                        anc_doc,
                        anc_gap_min=batch.pred_gap_min,
                        anc_age_yrs=batch.pred_age_yrs,
                    )
                    u_proj = surv_head._project_u(z_base)
            else:
                z_base, o_ctx_n = surv_head.encode_anchors(
                    h,
                    x0,
                    batch,
                    self.query_time_plr,
                    batch.last_idx,
                    anc_doc,
                    anc_gap_min=batch.pred_gap_min,
                    anc_age_yrs=batch.pred_age_yrs,
                )
                u_proj = surv_head._project_u(z_base)
            zeros_base = torch.zeros(
                (self.prompt_head.n_prompts, surv_head.n_bins), device=dev, dtype=torch.float32
            )
            eta_q = surv_head.score_queries_from_u(
                u_proj, o_ctx_n, self.prompt_head.prompt_emb, zeros_base
            ).reshape(b_sz, -1)
            out = self.prompt_head.bin_mix(eta_q.float()).float()
        elif self.readout == "structured_ep":
            assert (
                self.s4_pool is not None
                and self.s4_ctx_norm is not None
                and self.s4_hlast_norm is not None
                and self.s4_hlast_proj is not None
                and self.s4_q_norm is not None
                and self.s4_head is not None
            )
            o_ctx, sink_mass, log_norm = self.s4_pool(h, batch, x0=x0)
            o_ctx_n = self.s4_ctx_norm(o_ctx)
            h_last_n = self.s4_hlast_norm(h[0, batch.last_idx].float())
            h_last_p = self.s4_hlast_proj(h_last_n)
            c_q_n = self.s4_q_norm(c_query)
            z = torch.cat([o_ctx_n, h_last_p, c_q_n, sink_mass, log_norm], dim=-1)
            out = self.s4_head(z).float()
            if self.s4_hlast_skip is not None:
                out = out + self.s4_hlast_skip(h_last_n).float()
        elif self.readout == "numeric_ep_v3":
            assert (
                self.v3_pool is not None
                and self.v3_ctx_norm is not None
                and self.v3_hlast_norm is not None
                and self.v3_hlast_proj is not None
                and self.v3_q_norm is not None
                and self.v3_head is not None
            )
            o_ctx, o_num, sink_mass, log_norm = self.v3_pool(h, x0, batch)
            o_ctx_n = self.v3_ctx_norm(o_ctx)
            h_last_p = self.v3_hlast_proj(self.v3_hlast_norm(h[0, batch.last_idx].float()))
            c_q_n = self.v3_q_norm(c_query)
            z = torch.cat([o_ctx_n, h_last_p, c_q_n, o_num, sink_mass, log_norm], dim=-1)
            out = self.v3_head(z).float()
        else:
            assert self.ep_norm is not None and self.ep_head is not None
            if self.ep_pool is not None:
                pooled = self.ep_pool(h, batch, x0=x0 if self.ep_pool.use_x0 else None)
            else:
                pooled = h[0, batch.last_idx].float()
            feat = self.ep_norm(torch.cat([pooled.float(), c_query], dim=-1))
            out = self.ep_head(feat).float()

        if self.task_type == "binary":
            return out.squeeze(-1)
        return out.view(-1, 2, self.n_surv_bins)
