"""Unified Architecture v2 generative (HL-Gauss + Hurdle-dt) and PE survival heads."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from apollo.core.errors import SpecError
from apollo.core.specs import SURV_DEFAULT_EDGES_DAYS
from apollo.data.store import SurvivalTargetSpec
from apollo.modeling.embeddings import RMSNorm
from apollo.modeling.objectives._utils import pe_hazards_to_risk, zero_params_touch
from apollo.modeling.packing import PackedBatch


class HLGaussNumericHead(nn.Module):
    """48-bin HL-Gauss over outlier-proof ``u = clip(asinh(z_rob), v_min, v_max)``."""

    edges: torch.Tensor
    centers: torch.Tensor

    def __init__(
        self,
        hidden_size: int,
        *,
        n_bins: int = 48,
        v_min: float = -4.5,
        v_max: float = 4.5,
        sigma_ratio: float = 0.75,
        huber_weight: float = 0.0,
    ) -> None:
        super().__init__()
        self.n_bins = int(n_bins)
        self.v_min = float(v_min)
        self.v_max = float(v_max)
        self.huber_weight = float(huber_weight)
        self.bin_width = (self.v_max - self.v_min) / self.n_bins
        self.sigma = float(sigma_ratio) * self.bin_width
        edges = torch.linspace(self.v_min, self.v_max, self.n_bins + 1)
        centers = 0.5 * (edges[:-1] + edges[1:])
        self.register_buffer("edges", edges, persistent=False)
        self.register_buffer("centers", centers, persistent=False)
        self.proj = nn.Sequential(
            nn.Linear(2 * hidden_size, hidden_size),
            nn.SiLU(),
            nn.Linear(hidden_size, self.n_bins),
        )

    def target_distribution(self, u: torch.Tensor) -> torch.Tensor:
        """Compute HL-Gauss soft target bin probabilities."""
        u_c = u.float().clamp(self.v_min, self.v_max).unsqueeze(-1)
        denom = math.sqrt(2.0) * self.sigma
        edges = self.edges.float()
        cdf = 0.5 * (1.0 + torch.erf((edges.unsqueeze(0) - u_c) / denom))
        probs = (cdf[:, 1:] - cdf[:, :-1]).clamp(min=1e-8)
        return probs / probs.sum(dim=-1, keepdim=True)

    def forward_loss_sum(
        self, h_sel: torch.Tensor, concept_emb_sel: torch.Tensor, num_z_target: torch.Tensor
    ) -> torch.Tensor:
        """Return summed HL-Gauss NLL (+ optional expected-value Huber loss) over numeric tokens."""
        inp = torch.cat([h_sel, concept_emb_sel], dim=-1)
        first_lin = self.proj[0]
        assert isinstance(first_lin, nn.Linear)
        if not torch.is_autocast_enabled(inp.device.type):
            inp = inp.to(first_lin.weight.dtype)
        logits = self.proj(inp)
        u_tgt = torch.clamp(torch.asinh(num_z_target.float()), self.v_min, self.v_max)
        target_p = self.target_distribution(u_tgt)
        log_p = F.log_softmax(logits.float(), dim=-1)
        ce_sum = -(target_p * log_p).sum()
        if self.huber_weight > 0.0:
            probs = log_p.exp()
            u_pred = (probs * self.centers.float().unsqueeze(0)).sum(dim=-1)
            ce_sum = ce_sum + self.huber_weight * F.smooth_l1_loss(
                u_pred, u_tgt, beta=0.5, reduction="sum"
            )
        return ce_sum

    def _tail_u_cutoffs(
        self,
        *,
        tails: Sequence[int],
        crit_z_thresh: float = 2.5,
        low_q_thresh: float = 0.10,
        high_q_thresh: float = 0.90,
        low_q_u_override: float | None = None,
        high_q_u_override: float | None = None,
    ) -> tuple[float | None, float | None]:
        """Return ``(u_lo, u_hi)`` cutoffs in ``u = asinh(z)`` space for the union of ``tails``."""
        t_set = {int(t) for t in tails}
        lo_u_cands: list[float] = []
        hi_u_cands: list[float] = []
        if 1 in t_set:
            lo_u_cands.append(math.asinh(-abs(float(crit_z_thresh))))
        if 2 in t_set:
            if low_q_u_override is not None and math.isfinite(low_q_u_override):
                lo_u_cands.append(float(low_q_u_override))
            else:
                z_lo = float(
                    torch.erfinv(
                        torch.tensor(max(-0.999999, min(0.999999, 2.0 * low_q_thresh - 1.0)))
                    ).item()
                    * math.sqrt(2.0)
                    / 1.349
                )
                lo_u_cands.append(math.asinh(z_lo))
        if 3 in t_set:
            if high_q_u_override is not None and math.isfinite(high_q_u_override):
                hi_u_cands.append(float(high_q_u_override))
            else:
                z_hi = float(
                    torch.erfinv(
                        torch.tensor(max(-0.999999, min(0.999999, 2.0 * high_q_thresh - 1.0)))
                    ).item()
                    * math.sqrt(2.0)
                    / 1.349
                )
                hi_u_cands.append(math.asinh(z_hi))
        if 4 in t_set:
            hi_u_cands.append(math.asinh(abs(float(crit_z_thresh))))

        u_lo = max(lo_u_cands) if lo_u_cands else None
        u_hi = min(hi_u_cands) if hi_u_cands else None
        return u_lo, u_hi

    def _tail_bin_fractions(
        self,
        *,
        tails: Sequence[int],
        crit_z_thresh: float = 2.5,
        low_q_thresh: float = 0.10,
        high_q_thresh: float = 0.90,
        low_q_u_override: float | None = None,
        high_q_u_override: float | None = None,
    ) -> torch.Tensor:
        """Return per-bin overlap fraction ``[n_bins]`` in ``[0, 1]`` for the union of ``tails``."""
        edges = self.edges.float()
        e_lo = edges[:-1]
        e_hi = edges[1:]
        frac = torch.zeros_like(e_lo)
        u_lo, u_hi = self._tail_u_cutoffs(
            tails=tails,
            crit_z_thresh=crit_z_thresh,
            low_q_thresh=low_q_thresh,
            high_q_thresh=high_q_thresh,
            low_q_u_override=low_q_u_override,
            high_q_u_override=high_q_u_override,
        )
        if u_lo is not None:
            frac = frac + (
                (torch.minimum(e_hi, torch.tensor(u_lo, device=edges.device)) - e_lo)
                / self.bin_width
            ).clamp(0.0, 1.0)
        if u_hi is not None:
            frac = frac + (
                (e_hi - torch.maximum(e_lo, torch.tensor(u_hi, device=edges.device)))
                / self.bin_width
            ).clamp(0.0, 1.0)
        return frac.clamp(0.0, 1.0)

    @torch.no_grad()
    def sample(
        self,
        h_last: torch.Tensor,
        concept_emb: torch.Tensor,
        *,
        temperature: float = 1.0,
        exclude_tails: Sequence[int] | None = None,
        crit_z_thresh: float = 2.5,
        low_q_thresh: float = 0.10,
        high_q_thresh: float = 0.90,
        low_q_u_override: float | None = None,
        high_q_u_override: float | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Sample ``(u, z_rob = sinh(u))`` conditioned on ``(h_last, concept_emb)``.

        When ``exclude_tails`` is provided, samples from the exact conditional non-tail
        distribution strictly over the admissible subinterval of each partially excluded bin
        (used by exact survival-weighted Rao-Blackwellized rollouts).
        """
        first_lin = self.proj[0]
        assert isinstance(first_lin, nn.Linear)
        inp = torch.cat([h_last, concept_emb], dim=-1).to(first_lin.weight.dtype)
        logits = self.proj(inp).float()
        probs = F.softmax(logits / max(1e-4, float(temperature)), dim=-1)
        edges = self.edges.float()
        if exclude_tails:
            e_lo = edges[:-1]
            e_hi = edges[1:]
            u_lo, u_hi = self._tail_u_cutoffs(
                tails=exclude_tails,
                crit_z_thresh=crit_z_thresh,
                low_q_thresh=low_q_thresh,
                high_q_thresh=high_q_thresh,
                low_q_u_override=low_q_u_override,
                high_q_u_override=high_q_u_override,
            )
            adj_lo = (
                torch.maximum(e_lo, torch.tensor(u_lo, device=edges.device))
                if u_lo is not None
                else e_lo
            )
            adj_hi = (
                torch.minimum(e_hi, torch.tensor(u_hi, device=edges.device))
                if u_hi is not None
                else e_hi
            )
            adj_width = (adj_hi - adj_lo).clamp(min=0.0)
            keep_frac = (adj_width / self.bin_width).clamp(0.0, 1.0)
            w_probs = probs * keep_frac.unsqueeze(0)
            denom = w_probs.sum(dim=-1, keepdim=True)
            has_mass = denom.squeeze(-1) > 1e-12
            safe_probs = torch.where(denom > 1e-12, w_probs / denom.clamp(min=1e-12), probs)
            bin_idx = torch.multinomial(safe_probs, num_samples=1).squeeze(-1)
            lo_full = edges[bin_idx]
            u_full = lo_full + torch.rand_like(lo_full) * self.bin_width
            lo_adm = adj_lo[bin_idx]
            u_adm = lo_adm + torch.rand_like(lo_adm) * adj_width[bin_idx]
            u = torch.where(has_mass, u_adm, u_full)
            return u, torch.sinh(u)
        bin_idx = torch.multinomial(probs, num_samples=1).squeeze(-1)
        lo = edges[bin_idx]
        u = lo + torch.rand_like(lo) * self.bin_width
        return u, torch.sinh(u)

    @torch.no_grad()
    def tail_probability(
        self,
        h_last: torch.Tensor,
        concept_emb: torch.Tensor,
        *,
        tails: Sequence[int],
        temperature: float = 1.0,
        crit_z_thresh: float = 2.5,
        low_q_thresh: float = 0.10,
        high_q_thresh: float = 0.90,
        low_q_u_override: float | None = None,
        high_q_u_override: float | None = None,
    ) -> torch.Tensor:
        """Exact piecewise-uniform tail probability ``P(value in union(tails) | h_last, code)``.

        Tail IDs follow ``SurvivalTargetSpec`` conventions:
          ``1`` = critical low (``z <= -crit_z_thresh``),
          ``2`` = low (``q <= low_q_thresh``),
          ``3`` = high (``q >= high_q_thresh``),
          ``4`` = critical high (``z >= +crit_z_thresh``).
        """
        if not tails:
            return torch.zeros(h_last.shape[0], device=h_last.device, dtype=torch.float32)
        first_lin = self.proj[0]
        assert isinstance(first_lin, nn.Linear)
        inp = torch.cat([h_last, concept_emb], dim=-1).to(first_lin.weight.dtype)
        logits = self.proj(inp).float()
        probs = F.softmax(logits / max(1e-4, float(temperature)), dim=-1)
        frac = self._tail_bin_fractions(
            tails=tails,
            crit_z_thresh=crit_z_thresh,
            low_q_thresh=low_q_thresh,
            high_q_thresh=high_q_thresh,
            low_q_u_override=low_q_u_override,
            high_q_u_override=high_q_u_override,
        )
        return (probs * frac.unsqueeze(0)).sum(dim=-1).clamp(0.0, 1.0)


class HurdleHLGaussDtHead(nn.Module):
    """Exact Zero-Inflated (Hurdle) HL-Gauss waiting-time head over ``log1p(dt_min)``."""

    edges: torch.Tensor

    def __init__(
        self,
        hidden_size: int,
        *,
        n_bins: int = 32,
        max_log_dt_min: float = 15.0,
        sigma_ratio: float = 0.75,
    ) -> None:
        super().__init__()
        self.n_bins = int(n_bins)
        self.max_log_dt_min = float(max_log_dt_min)
        self.bin_width = self.max_log_dt_min / self.n_bins
        self.sigma = float(sigma_ratio) * self.bin_width
        self.register_buffer(
            "edges", torch.linspace(0.0, self.max_log_dt_min, self.n_bins + 1), persistent=False
        )
        self.proj = nn.Linear(hidden_size, 1 + self.n_bins)
        nn.init.normal_(self.proj.weight, mean=0.0, std=0.01)
        nn.init.zeros_(self.proj.bias)

    def target_distribution(self, log_dt_min: torch.Tensor) -> torch.Tensor:
        """Compute HL-Gauss soft target probabilities for strictly positive waiting times."""
        u_c = log_dt_min.clamp(0.0, self.max_log_dt_min).unsqueeze(-1)
        denom = math.sqrt(2.0) * self.sigma
        edges = self.edges.float()
        cdf = 0.5 * (1.0 + torch.erf((edges.unsqueeze(0) - u_c) / denom))
        probs = (cdf[:, 1:] - cdf[:, :-1]).clamp(min=1e-8)
        return probs / probs.sum(dim=-1, keepdim=True)

    def forward_loss_sum(self, h_sel: torch.Tensor, dt_min_target: torch.Tensor) -> torch.Tensor:
        """Return summed Bernoulli hurdle + positive HL-Gauss NLL (caller divides by ``|K|``)."""
        h_in = (
            h_sel
            if torch.is_autocast_enabled(h_sel.device.type)
            else h_sel.to(self.proj.weight.dtype)
        )
        logits = self.proj(h_in).float()
        dt_f = dt_min_target.float().clamp(min=0.0)
        is_zero = (dt_f <= 0.0).float()
        bce_sum = F.binary_cross_entropy_with_logits(logits[:, 0], is_zero, reduction="sum")
        pos = dt_f > 0.0
        if bool(pos.any()):
            u_pos = torch.log1p(dt_f[pos]).clamp(0.0, self.max_log_dt_min)
            tgt_p = self.target_distribution(u_pos)
            log_p = F.log_softmax(logits[pos, 1:], dim=-1)
            hlg_sum = -(tgt_p * log_p).sum()
        else:
            hlg_sum = logits.sum() * 0.0
        return bce_sum + hlg_sum

    @torch.no_grad()
    def sample(
        self,
        h_last: torch.Tensor,
        *,
        temperature: float = 1.0,
        min_dt_min: float | torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Sample exact non-negative waiting time ``dt_min >= 0`` (minutes).

        When ``min_dt_min > 0`` (e.g. conditioning the first rollout event on
        ``dt > pred_gap_min`` given no events observed between the last record and
        prediction time), samples from the exact truncated piecewise-uniform HL-Gauss
        conditional density ``p(dt | dt > min_dt_min)`` with zero probability on the
        ``dt == 0`` hurdle spike.
        """
        logits = self.proj(h_last.to(self.proj.weight.dtype)).float()
        t = max(1e-4, float(temperature))
        p_zero = torch.sigmoid(logits[..., 0] / t)
        is_zero = torch.rand_like(p_zero) < p_zero
        probs = F.softmax(logits[..., 1:] / t, dim=-1)
        edges = self.edges.float()

        if min_dt_min is not None:
            if isinstance(min_dt_min, torch.Tensor):
                min_dt = (
                    min_dt_min.to(device=logits.device, dtype=torch.float32)
                    .reshape(p_zero.shape)
                    .nan_to_num(nan=0.0, posinf=0.0, neginf=0.0)
                    .clamp(min=0.0)
                )
            else:
                g_val = float(min_dt_min)
                min_dt = torch.full_like(p_zero, max(0.0, g_val) if math.isfinite(g_val) else 0.0)
            g_mask = min_dt > 0.0
            if bool(g_mask.any().item()):
                is_zero = is_zero & (~g_mask)
                u_min = torch.log1p(min_dt)
                e_lo = edges[:-1]
                e_hi = edges[1:]
                # Exact fraction of each positive bin strictly above u_min
                frac = ((e_hi - torch.maximum(e_lo, u_min.unsqueeze(-1))) / self.bin_width).clamp(
                    0.0, 1.0
                )
                w_probs = torch.where(g_mask.unsqueeze(-1), probs * frac, probs)
                denom = w_probs.sum(dim=-1, keepdim=True)
                fallback = torch.zeros_like(w_probs)
                fallback[..., -1] = 1.0
                safe_probs = torch.where(denom > 1e-12, w_probs / denom.clamp(min=1e-12), fallback)
                bin_idx = torch.multinomial(
                    safe_probs.reshape(-1, self.n_bins), num_samples=1
                ).reshape(p_zero.shape)
                lo_raw = e_lo[bin_idx]
                hi_raw = e_hi[bin_idx]
                lo_eff = torch.where(
                    g_mask,
                    torch.maximum(lo_raw, u_min.clamp(max=self.max_log_dt_min)),
                    lo_raw,
                )
                span = (hi_raw - lo_eff).clamp(min=0.0)
                u = (lo_eff + torch.rand_like(lo_eff) * span).clamp(0.0, self.max_log_dt_min)
                # Extrapolate an exponential tail in log1p(dt) when min_dt >= expm1(max_log_dt_min)
                # (~6.22 yr) instead of collapsing dt_pos == min_dt (elapsed == 0 on every path).
                beyond = g_mask & (u_min >= self.max_log_dt_min)
                if bool(beyond.any().item()):
                    rand_u = torch.rand_like(u).clamp(min=1e-6, max=1.0 - 1e-6)
                    exp_step = (-torch.log(rand_u) * self.bin_width).clamp(max=12.0)
                    u_tail = (u_min + exp_step).clamp(max=30.0)
                    u = torch.where(beyond, u_tail, u)
                dt_pos = torch.expm1(u)
                dt_pos = torch.where(g_mask, torch.maximum(dt_pos, min_dt), dt_pos)
                return torch.where(is_zero, torch.zeros_like(dt_pos), dt_pos)

        bin_idx = torch.multinomial(probs.reshape(-1, self.n_bins), num_samples=1).reshape(
            p_zero.shape
        )
        lo = edges[bin_idx]
        u = (lo + torch.rand_like(lo) * self.bin_width).clamp(0.0, self.max_log_dt_min)
        dt_pos = torch.expm1(u)
        return torch.where(is_zero, torch.zeros_like(dt_pos), dt_pos)


class UnifiedPESurvivalHead(nn.Module):
    """Concept-factorized 9-horizon piecewise-exponential survival head (GLM Poisson Deviance)."""

    edges: torch.Tensor
    target_code_ids: torch.Tensor
    target_tail_ids: torch.Tensor
    is_death_target: torch.Tensor
    null_nll: torch.Tensor
    target_weights: torch.Tensor
    null_denom: torch.Tensor

    def __init__(
        self,
        hidden_size: int,
        *,
        n_targets: int,
        edges_days: tuple[float, ...] = SURV_DEFAULT_EDGES_DAYS,
        rank: int = 128,
        soft_code_emb_grad: float = 0.0,
        log_haz_min: float = -15.0,
    ) -> None:
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.n_targets = int(n_targets)
        self.n_bins = len(edges_days) - 1
        self.rank = int(rank)
        self.soft_code_emb_grad = float(soft_code_emb_grad)
        self.log_haz_min = float(log_haz_min)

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
        self.register_buffer(
            "null_nll", torch.ones(self.n_targets, dtype=torch.float32), persistent=True
        )
        self.register_buffer(
            "target_weights", torch.ones(self.n_targets, dtype=torch.float32), persistent=True
        )
        self.register_buffer("null_denom", torch.tensor(1.0, dtype=torch.float32), persistent=True)

        self.tail_emb = nn.Embedding(5, self.hidden_size)
        nn.init.zeros_(self.tail_emb.weight)
        self.concept_norm = RMSNorm(self.hidden_size)
        self.w_e = nn.Linear(self.hidden_size, self.rank, bias=False)
        self.w_h = nn.Linear(self.hidden_size, self.n_bins * self.rank, bias=False)
        nn.init.normal_(self.w_e.weight, mean=0.0, std=0.02)
        nn.init.normal_(self.w_h.weight, mean=0.0, std=0.02)
        self.bias = nn.Parameter(
            torch.full((self.n_targets, self.n_bins), -8.0, dtype=torch.float32)
        )

    @torch.no_grad()
    def set_spec_and_null_stats(
        self, surv_spec: SurvivalTargetSpec, null_stats: dict[str, Any] | None = None
    ) -> None:
        """Register train-split target maps, null Poisson deviances, and tempered weights."""
        if surv_spec.n_targets != self.n_targets:
            raise SpecError(
                f"UnifiedPESurvivalHead expects n_targets={self.n_targets}, "
                f"got {surv_spec.n_targets}"
            )
        self.target_code_ids.copy_(torch.as_tensor(surv_spec.target_code_ids, dtype=torch.long))
        self.target_tail_ids.copy_(torch.as_tensor(surv_spec.target_tail_ids, dtype=torch.long))
        self.is_death_target.copy_(torch.as_tensor(surv_spec.is_death_target, dtype=torch.bool))
        if null_stats is not None:
            self.null_nll.copy_(torch.as_tensor(null_stats["null_nll"], dtype=torch.float32))
            self.target_weights.copy_(
                torch.as_tensor(null_stats["target_weights"], dtype=torch.float32)
            )
            self.null_denom.fill_(float(null_stats["null_denom"]))
            if "null_log_haz" in null_stats:
                self.bias.copy_(torch.as_tensor(null_stats["null_log_haz"], dtype=torch.float32))

    def forward_log_hazards(
        self, h_sel: torch.Tensor, code_emb_weight: torch.Tensor
    ) -> torch.Tensor:
        """Compute daily log-hazards ``[S, M, K]`` via concept-factorized shared ``W_e``."""
        s_len = h_sel.shape[0]
        c_raw = code_emb_weight[self.target_code_ids]
        if self.soft_code_emb_grad > 0.0:
            a = self.soft_code_emb_grad
            c_in = a * c_raw + (1.0 - a) * c_raw.detach()
        else:
            c_in = c_raw.detach()
        e_m = c_in + self.tail_emb(self.target_tail_ids)
        e_norm = self.concept_norm(e_m)
        e_in = (
            e_norm
            if torch.is_autocast_enabled(e_norm.device.type)
            else e_norm.to(self.w_e.weight.dtype)
        )
        t_proj = self.w_e(e_in).float()
        h_in = (
            h_sel
            if torch.is_autocast_enabled(h_sel.device.type)
            else h_sel.to(self.w_h.weight.dtype)
        )
        h_proj = self.w_h(h_in).float().view(s_len, self.n_bins, self.rank)
        eta = torch.einsum("skd,md->smk", h_proj, t_proj) * (self.rank**-0.5)
        eta = eta + self.bias.float().unsqueeze(0)
        return eta.clamp(self.log_haz_min, 5.0)

    def forward_loss(
        self, h: torch.Tensor, batch: PackedBatch, code_emb_weight: torch.Tensor
    ) -> torch.Tensor:
        """Compute Tempered Composite GLM Poisson Deviance over CPU-worker survival targets."""
        if (
            batch.surv_anc_idx is None
            or batch.surv_c_days is None
            or batch.surv_next_dt is None
            or batch.surv_anc_idx.numel() == 0
        ):
            return zero_params_touch(h, self)

        h_sel = h[0, batch.surv_anc_idx]
        log_haz = self.forward_log_hazards(h_sel, code_emb_weight)

        k_bins = self.n_bins
        edges = self.edges
        assert isinstance(edges, torch.Tensor)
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
            log_expo = torch.where(in_bin, torch.log(expo.clamp(min=1e-7)), torch.zeros_like(expo))

        r = expo * torch.exp(log_haz)
        dev = torch.where(in_bin, r - 1.0 - (log_haz + log_expo), r).sum(dim=-1)
        per_target = dev.mean(dim=0)
        return (self.target_weights.float() * per_target).mean() / self.null_denom.float().clamp(
            min=1e-6
        )

    @torch.no_grad()
    def predict_risk(
        self,
        h_anchor: torch.Tensor,
        code_emb_weight: torch.Tensor,
        horizon_days: float,
        *,
        pred_gap_days: float | torch.Tensor | None = None,
        competing_death: bool = False,
        target_slots: Sequence[int] | None = None,
    ) -> torch.Tensor:
        """1-pass zero-shot cumulative probability over conditional window ``(g, g + T]``.

        When ``pred_gap_days > 0``, integrates shifted bin exposures ``dt_k(g, g + T)`` given
        event-free survival through ``g`` from the last recorded event. When
        ``competing_death=True`` and death targets are present in ``is_death_target``,
        computes competing-risk CIF against all-cause death. When ``target_slots`` is provided,
        sums cause-specific hazards across ``target_slots`` *inside* the CIF integral and
        returns ``[S]``; otherwise returns ``[S, M]``.
        """
        log_haz = self.forward_log_hazards(h_anchor, code_emb_weight)
        lam = torch.exp(log_haz)  # [S, M, K]
        return pe_hazards_to_risk(
            lam,
            self.edges,
            horizon_days=horizon_days,
            pred_gap_days=pred_gap_days,
            competing_death=competing_death,
            is_death_target=self.is_death_target,
            target_slots=target_slots,
        )
