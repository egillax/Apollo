"""Unified Architecture v2 generative (HL-Gauss + Hurdle-dt) and PE survival heads."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any, Literal

import torch
import torch.nn as nn
import torch.nn.functional as F

from apollo.core.errors import SpecError
from apollo.core.specs import SURV_DEFAULT_EDGES_DAYS
from apollo.data.store import SurvivalTargetSpec
from apollo.modeling.adapters.null_key_ep import StructuredNullKeyEP
from apollo.modeling.embeddings import RMSNorm, TimePLR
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
        target_space: Literal["asinh_z", "quantile"] = "asinh_z",
    ) -> None:
        super().__init__()
        self.n_bins = int(n_bins)
        self.v_min = float(v_min)
        self.v_max = float(v_max)
        self.huber_weight = float(huber_weight)
        self.target_space: Literal["asinh_z", "quantile"] = target_space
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
        self,
        h_sel: torch.Tensor,
        concept_emb_sel: torch.Tensor,
        num_z_target: torch.Tensor,
        *,
        weights: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Return summed (optionally weighted) HL-Gauss NLL (+ optional expected-value Huber)."""
        inp = torch.cat([h_sel, concept_emb_sel], dim=-1)
        first_lin = self.proj[0]
        assert isinstance(first_lin, nn.Linear)
        if not torch.is_autocast_enabled(inp.device.type):
            inp = inp.to(first_lin.weight.dtype)
        logits = self.proj(inp)
        if self.target_space == "quantile":
            u_tgt = torch.clamp(num_z_target.float(), self.v_min, self.v_max)
        else:
            u_tgt = torch.clamp(torch.asinh(num_z_target.float()), self.v_min, self.v_max)
        target_p = self.target_distribution(u_tgt)
        log_p = F.log_softmax(logits.float(), dim=-1)
        ce_vec = -(target_p * log_p).sum(dim=-1)
        if self.huber_weight > 0.0:
            probs = log_p.exp()
            u_pred = (probs * self.centers.float().unsqueeze(0)).sum(dim=-1)
            ce_vec = ce_vec + self.huber_weight * F.smooth_l1_loss(
                u_pred, u_tgt, beta=0.5, reduction="none"
            )
        if weights is not None:
            return (ce_vec * weights.float()).sum()
        return ce_vec.sum()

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
            if low_q_u_override is not None and not math.isnan(low_q_u_override):
                # -inf sentinel means boundary ties make q <= low_q_thresh empty
                if low_q_u_override != -float("inf"):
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
            if high_q_u_override is not None and not math.isnan(high_q_u_override):
                # +inf sentinel means boundary ties make q >= high_q_thresh empty
                if high_q_u_override != float("inf"):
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

    @staticmethod
    def _gaussian_q_to_u(q_val: float) -> float:
        z = float(
            torch.erfinv(torch.tensor(max(-0.999999, min(0.999999, 2.0 * q_val - 1.0)))).item()
            * math.sqrt(2.0)
            / 1.349
        )
        return math.asinh(z)

    @classmethod
    def _resolve_quintile_u_edges(
        cls, quintile_u_edges: tuple[float, float, float, float] | None
    ) -> tuple[float, float, float, float]:
        if quintile_u_edges is not None and len(quintile_u_edges) == 4:
            vals = tuple(float(x) for x in quintile_u_edges)
            if all(math.isfinite(x) for x in vals):
                return (vals[0], vals[1], vals[2], vals[3])
        return (
            cls._gaussian_q_to_u(0.10),
            cls._gaussian_q_to_u(0.25),
            cls._gaussian_q_to_u(0.75),
            cls._gaussian_q_to_u(0.90),
        )

    def _tail_intervals(
        self,
        *,
        tails: Sequence[int],
        crit_z_thresh: float = 2.5,
        low_q_thresh: float = 0.10,
        high_q_thresh: float = 0.90,
        low_q_u_override: float | None = None,
        high_q_u_override: float | None = None,
        val_quintiles: bool = False,
        quintile_u_edges: tuple[float, float, float, float] | None = None,
        quintile_u_bounds: tuple[float, float, int, int] | None = None,
    ) -> list[tuple[float, float]]:
        """Return sorted disjoint ``(lo, hi)`` intervals in ``u = asinh(z)`` space for ``tails``."""
        t_set = {int(t) for t in tails}
        if not t_set:
            return []
        if self.target_space == "quantile":
            if val_quintiles:
                q_strata: dict[int, tuple[float, float]] = {
                    1: (0.0, 0.10),
                    2: (0.10, 0.25),
                    3: (0.25, 0.75),
                    4: (0.75, 0.90),
                    5: (0.90, 1.0),
                }
                raw_ivs = [q_strata[t] for t in sorted(t_set) if t in q_strata]
            else:
                q_tail_map: dict[int, tuple[float, float]] = {
                    1: (0.0, 0.05),
                    2: (0.0, float(low_q_thresh)),
                    3: (float(high_q_thresh), 1.0),
                    4: (0.95, 1.0),
                }
                raw_ivs = [q_tail_map[t] for t in sorted(t_set) if t in q_tail_map]
        elif val_quintiles:
            u10, u25, u75, u90 = self._resolve_quintile_u_edges(quintile_u_edges)
            if quintile_u_bounds is not None:
                u_min, u_max, s_min, s_max = quintile_u_bounds
                u_min_f = min(float(u_min), u10)
                u_max_f = max(float(u_max), u90)
                by_stratum: dict[int, list[tuple[float, float]]] = {
                    1: [(u_min_f, u10)],
                    2: [(u10, u25)],
                    3: [(u25, u75)],
                    4: [(u75, u90)],
                    5: [(u90, u_max_f)],
                }
                if int(s_min) in by_stratum:
                    by_stratum[int(s_min)].append((-float("inf"), u_min_f))
                if int(s_max) in by_stratum:
                    by_stratum[int(s_max)].append((u_max_f, float("inf")))
                raw_ivs = [iv for t in sorted(t_set) if t in by_stratum for iv in by_stratum[t]]
            else:
                strata: dict[int, tuple[float, float]] = {
                    1: (-float("inf"), u10),
                    2: (u10, u25),
                    3: (u25, u75),
                    4: (u75, u90),
                    5: (u90, float("inf")),
                }
                raw_ivs = [strata[t] for t in sorted(t_set) if t in strata]
        else:
            u_lo, u_hi = self._tail_u_cutoffs(
                tails=tails,
                crit_z_thresh=crit_z_thresh,
                low_q_thresh=low_q_thresh,
                high_q_thresh=high_q_thresh,
                low_q_u_override=low_q_u_override,
                high_q_u_override=high_q_u_override,
            )
            raw_ivs = []
            if u_lo is not None:
                raw_ivs.append((-float("inf"), u_lo))
            if u_hi is not None:
                raw_ivs.append((u_hi, float("inf")))
        # Merge overlapping or touching intervals so overlap sums stay exact without double-count
        merged: list[tuple[float, float]] = []
        for lo, hi in sorted(raw_ivs):
            if hi <= lo:
                continue
            if merged and lo <= merged[-1][1]:
                merged[-1] = (merged[-1][0], max(merged[-1][1], hi))
            else:
                merged.append((lo, hi))
        return merged

    def _tail_bin_fractions(
        self,
        *,
        tails: Sequence[int],
        crit_z_thresh: float = 2.5,
        low_q_thresh: float = 0.10,
        high_q_thresh: float = 0.90,
        low_q_u_override: float | None = None,
        high_q_u_override: float | None = None,
        val_quintiles: bool = False,
        quintile_u_edges: tuple[float, float, float, float] | None = None,
        quintile_u_bounds: tuple[float, float, int, int] | None = None,
    ) -> torch.Tensor:
        """Return per-bin overlap fraction ``[n_bins]`` in ``[0, 1]`` for the union of ``tails``."""
        edges = self.edges.float()
        e_lo = edges[:-1]
        e_hi = edges[1:]
        frac = torch.zeros_like(e_lo)
        ivs = self._tail_intervals(
            tails=tails,
            crit_z_thresh=crit_z_thresh,
            low_q_thresh=low_q_thresh,
            high_q_thresh=high_q_thresh,
            low_q_u_override=low_q_u_override,
            high_q_u_override=high_q_u_override,
            val_quintiles=val_quintiles,
            quintile_u_edges=quintile_u_edges,
            quintile_u_bounds=quintile_u_bounds,
        )
        for lo, hi in ivs:
            a = (
                torch.maximum(e_lo, torch.tensor(lo, device=edges.device))
                if math.isfinite(lo)
                else e_lo
            )
            b = (
                torch.minimum(e_hi, torch.tensor(hi, device=edges.device))
                if math.isfinite(hi)
                else e_hi
            )
            frac = frac + ((b - a) / self.bin_width).clamp(0.0, 1.0)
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
        val_quintiles: bool = False,
        quintile_u_edges: tuple[float, float, float, float] | None = None,
        quintile_u_bounds: tuple[float, float, int, int] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Sample ``(u, z_rob = sinh(u))`` conditioned on ``(h_last, concept_emb)``.

        When ``exclude_tails`` is provided, samples from the exact conditional non-tail
        distribution strictly over the admissible subintervals of every bin (used by exact
        survival-weighted Rao-Blackwellized rollouts for both 4-tail and 5-stratum quintiles).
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
            excl_ivs = self._tail_intervals(
                tails=exclude_tails,
                crit_z_thresh=crit_z_thresh,
                low_q_thresh=low_q_thresh,
                high_q_thresh=high_q_thresh,
                low_q_u_override=low_q_u_override,
                high_q_u_override=high_q_u_override,
                val_quintiles=val_quintiles,
                quintile_u_edges=quintile_u_edges,
                quintile_u_bounds=quintile_u_bounds,
            )
            # Complement of excluded intervals on [v_min, v_max]
            keep_ivs: list[tuple[float, float]] = []
            cur = float(self.v_min)
            hi_lim = float(self.v_max)
            for lo, hi in excl_ivs:
                if lo > cur:
                    keep_ivs.append((cur, min(lo, hi_lim)))
                cur = max(cur, hi)
                if cur >= hi_lim:
                    break
            if cur < hi_lim:
                keep_ivs.append((cur, hi_lim))

            if keep_ivs:
                sub_lo_parts: list[torch.Tensor] = []
                sub_w_parts: list[torch.Tensor] = []
                for k_lo, k_hi in keep_ivs:
                    a = torch.maximum(e_lo, torch.tensor(k_lo, device=edges.device))
                    b = torch.minimum(e_hi, torch.tensor(k_hi, device=edges.device))
                    sub_lo_parts.append(a)
                    sub_w_parts.append((b - a).clamp(min=0.0))
                sub_lo = torch.cat(sub_lo_parts, dim=0)  # [M_sub]
                sub_w = torch.cat(sub_w_parts, dim=0)  # [M_sub]
                sub_frac = (sub_w / self.bin_width).clamp(0.0, 1.0)
                probs_rep = probs.repeat(1, len(keep_ivs))
                w_probs = probs_rep * sub_frac.unsqueeze(0)
                denom = w_probs.sum(dim=-1, keepdim=True)
                has_mass = denom.squeeze(-1) > 1e-12
                safe_w = torch.where(
                    denom > 1e-12,
                    w_probs / denom.clamp(min=1e-12),
                    torch.full_like(w_probs, 1.0 / float(w_probs.shape[-1])),
                )
                sub_idx = torch.multinomial(safe_w, num_samples=1).squeeze(-1)
                u_adm = sub_lo[sub_idx] + torch.rand_like(sub_lo[sub_idx]) * sub_w[sub_idx]
                bin_full = torch.multinomial(probs, num_samples=1).squeeze(-1)
                u_full = edges[bin_full] + torch.rand_like(edges[bin_full]) * self.bin_width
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
        val_quintiles: bool = False,
        quintile_u_edges: tuple[float, float, float, float] | None = None,
        quintile_u_bounds: tuple[float, float, int, int] | None = None,
    ) -> torch.Tensor:
        """Exact piecewise-uniform tail probability ``P(value in union(tails) | h_last, code)``.

        Tail IDs follow ``SurvivalTargetSpec`` conventions:
          - 4-tail (``val_quintiles=False``): ``1``=crit_low, ``2``=low, ``3``=high, ``4``=crit_high
          - 5-stratum (``val_quintiles=True``): ``1``=[0,0.10), ``2``=[0.10,0.25),
            ``3``=[0.25,0.75) normal, ``4``=[0.75,0.90) high, ``5``=[0.90,1.0] crit_high.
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
            val_quintiles=val_quintiles,
            quintile_u_edges=quintile_u_edges,
            quintile_u_bounds=quintile_u_bounds,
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
        with torch.amp.autocast(device_type=h_sel.device.type, enabled=False):
            eta = torch.einsum("skd,md->smk", h_proj.float(), t_proj.float()) * (self.rank**-0.5)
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


_UNSET: Any = object()


class _ChunkedQuerySurvCoreFn(torch.autograd.Function):
    """Exact chunked core survival loss with analytical backward (saves ~2.2 GB VRAM).

    Computes the Tempered Composite GLM Poisson Deviance over ``[S, M, K]`` in anchor chunks
    of ``chunk_s = 512`` without ever materializing full ``[S, M, K]`` activation tensors.
    Supports both legacy additive ``o_ctx @ q_ctx.T`` (``bin_mod=None``) and gated temporal-head
    horizon modulation ``(o_ctx @ q_ctx.T) * bin_mod`` (``bin_mod: [M, K]``).
    """

    @staticmethod
    def forward(  # type: ignore[override]
        ctx: Any,  # noqa: ANN401
        u_proj: torch.Tensor,  # [S, K, R] fp32
        t_proj: torch.Tensor,  # [M, R] fp32
        o_ctx_n: torch.Tensor,  # [S, C] fp32
        q_ctx: torch.Tensor,  # [M, C] fp32
        bias: torch.Tensor,  # [M, K] fp32
        c_cap: torch.Tensor,  # [S, 1] fp32
        ndt: torch.Tensor,  # [S, M] fp32
        edges: torch.Tensor,  # [K+1] fp32
        target_weights: torch.Tensor,  # [M] fp32
        null_denom: torch.Tensor,  # scalar fp32
        log_haz_min: float,
        chunk_s: int,
        bin_mod: torch.Tensor | None = None,  # [M, K] fp32 or None
        ctx_scale: float | None = None,
        log_haz_max: Any = _UNSET,  # noqa: ANN401
    ) -> torch.Tensor:
        s_n, k_bins, rank = u_proj.shape
        m_tot = t_proj.shape[0]
        c_dim = o_ctx_n.shape[1]
        scale_r = rank**-0.5
        scale_c = float(c_dim**-0.5 if ctx_scale is None else ctx_scale)
        if log_haz_max is _UNSET:
            haz_hi = 5.0
            n_ret = 14
        else:
            haz_hi = float(log_haz_max)
            n_ret = 15
        e0 = edges[:-1].view(1, 1, k_bins)
        e1 = edges[1:].view(1, 1, k_bins)
        tw_over_md = target_weights / (float(m_tot) * float(s_n) * null_denom.clamp(min=1e-6))

        total = u_proj.new_zeros(())
        for i0 in range(0, s_n, chunk_s):
            i1 = min(s_n, i0 + chunk_s)
            u_c = u_proj[i0:i1]
            o_c = o_ctx_n[i0:i1]
            cc_c = c_cap[i0:i1]
            ndt_c = ndt[i0:i1]

            head_sc = (o_c @ q_ctx.t()) * scale_c  # [Sc, M]
            eta_ctx = (
                head_sc.unsqueeze(-1) * bin_mod.unsqueeze(0)
                if bin_mod is not None
                else head_sc.unsqueeze(-1)
            )
            eta = torch.einsum("skd,md->smk", u_c, t_proj) * scale_r + eta_ctx + bias.unsqueeze(0)
            eta = eta.clamp(log_haz_min, haz_hi)

            ev_flag = torch.isfinite(ndt_c) & (ndt_c <= cc_c)
            tau = torch.where(ev_flag, ndt_c, cc_c).unsqueeze(-1)
            expo = (torch.minimum(tau, e1) - e0).clamp(min=0.0)
            in_bin = ev_flag.unsqueeze(-1) & (tau > e0) & (tau <= e1)
            log_expo = torch.where(in_bin, torch.log(expo.clamp(min=1e-7)), torch.zeros_like(expo))
            r = expo * torch.exp(eta)
            dev = torch.where(in_bin, r - 1.0 - (eta + log_expo), r).sum(dim=-1)  # [Sc, M]
            total = total + (dev * tw_over_md.unsqueeze(0)).sum()

        ctx.save_for_backward(
            u_proj,
            t_proj,
            o_ctx_n,
            q_ctx,
            bias,
            c_cap,
            ndt,
            edges,
            target_weights,
            null_denom,
            bin_mod,
        )
        ctx.log_haz_min = float(log_haz_min)
        ctx.log_haz_max = haz_hi
        ctx.n_ret = n_ret
        ctx.chunk_s = int(chunk_s)
        ctx.scale_c = scale_c
        return total

    @staticmethod
    def backward(  # type: ignore[override]
        ctx: Any,  # noqa: ANN401
        grad_out: torch.Tensor,
    ) -> tuple[torch.Tensor | None, ...]:
        (
            u_proj,
            t_proj,
            o_ctx_n,
            q_ctx,
            bias,
            c_cap,
            ndt,
            edges,
            target_weights,
            null_denom,
            bin_mod,
        ) = ctx.saved_tensors
        s_n, k_bins, rank = u_proj.shape
        m_tot = t_proj.shape[0]
        scale_r = rank**-0.5
        scale_c = float(ctx.scale_c)
        e0 = edges[:-1].view(1, 1, k_bins)
        e1 = edges[1:].view(1, 1, k_bins)
        log_haz_min = ctx.log_haz_min
        log_haz_max = ctx.log_haz_max
        chunk_s = ctx.chunk_s

        w_scale = (
            grad_out.float()
            * target_weights
            / (float(m_tot) * float(s_n) * null_denom.clamp(min=1e-6))
        )
        d_u = torch.empty_like(u_proj)
        d_t = torch.zeros_like(t_proj)
        d_o = torch.empty_like(o_ctx_n)
        d_q = torch.zeros_like(q_ctx)
        d_b = torch.zeros_like(bias)
        d_bm = torch.zeros_like(bin_mod) if bin_mod is not None else None

        for i0 in range(0, s_n, chunk_s):
            i1 = min(s_n, i0 + chunk_s)
            u_c = u_proj[i0:i1]
            o_c = o_ctx_n[i0:i1]
            cc_c = c_cap[i0:i1]
            ndt_c = ndt[i0:i1]

            head_sc = (o_c @ q_ctx.t()) * scale_c  # [Sc, M]
            eta_ctx = (
                head_sc.unsqueeze(-1) * bin_mod.unsqueeze(0)
                if bin_mod is not None
                else head_sc.unsqueeze(-1)
            )
            eta_raw = (
                torch.einsum("skd,md->smk", u_c, t_proj) * scale_r + eta_ctx + bias.unsqueeze(0)
            )
            eta = eta_raw.clamp(log_haz_min, log_haz_max)

            ev_flag = torch.isfinite(ndt_c) & (ndt_c <= cc_c)
            tau = torch.where(ev_flag, ndt_c, cc_c).unsqueeze(-1)
            expo = (torch.minimum(tau, e1) - e0).clamp(min=0.0)
            in_bin = ev_flag.unsqueeze(-1) & (tau > e0) & (tau <= e1)
            r = expo * torch.exp(eta)

            # One-sided restoring-gradient clamp: allow gradients that pull saturated logits
            # back into [log_haz_min, log_haz_max] while blocking outward-pushing gradients.
            g_raw = r - in_bin.float()
            pass_grad = (
                ((eta_raw > log_haz_min) & (eta_raw < log_haz_max))
                | ((eta_raw >= log_haz_max) & (g_raw > 0.0))
                | ((eta_raw <= log_haz_min) & (g_raw < 0.0))
            )
            d_eta = torch.where(pass_grad, g_raw, torch.zeros_like(g_raw))
            d_eta = d_eta * w_scale.view(1, m_tot, 1)

            d_b.add_(d_eta.sum(dim=0))
            d_u[i0:i1] = torch.einsum("smk,md->skd", d_eta, t_proj) * scale_r
            d_t.add_(torch.einsum("smk,skd->md", d_eta, u_c) * scale_r)
            if bin_mod is not None:
                assert d_bm is not None
                d_bm.add_(torch.einsum("smk,sm->mk", d_eta, head_sc))
                d_head = (d_eta * bin_mod.unsqueeze(0)).sum(dim=-1)  # [Sc, M]
            else:
                d_head = d_eta.sum(dim=-1)  # [Sc, M]
            d_o[i0:i1] = (d_head @ q_ctx) * scale_c
            d_q.add_((d_head.t() @ o_c) * scale_c)

        grads = (
            d_u,
            d_t,
            d_o,
            d_q,
            d_b,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            d_bm,
            None,
            None,
        )
        return grads[: int(ctx.n_ret)]


class ApolloQuerySurvHead(nn.Module):
    """Unified Apollo v4 Pretrained Causal ``StructuredNullKeyEP`` + Open-Vocab Query Survival Head.

    Unifies pretraining and downstream readout into a single module:
      1. Causal ``StructuredNullKeyEP`` pools patient history ``(h, x0)`` at every survival anchor
         using the exact same pooler architecture that warm-starts downstream ``structured_ep``.
      2. Scores any concept embedding ``e_q`` (top-M core codes + V=5 lab quintiles + Horvitz-
         Thompson open-vocabulary tail codes) across ``K`` piecewise-exponential hazard bins.
      3. Enables 1-pass zero-shot risk (both core & unseen open-vocab concepts) AND ultra-lean
         (~0.8K param) ``PromptProbeHead`` adaptation on frozen representations.
    """

    edges: torch.Tensor
    target_code_ids: torch.Tensor
    target_tail_ids: torch.Tensor
    is_death_target: torch.Tensor
    null_nll: torch.Tensor
    target_weights: torch.Tensor
    null_denom: torch.Tensor
    tail_sample_prob_v: torch.Tensor
    tail_null_log_haz: torch.Tensor
    tail_null_denom: torch.Tensor

    def __init__(
        self,
        hidden_size: int,
        *,
        vocab_size: int,
        n_targets: int,
        time_cond_dim: int = 64,
        edges_days: tuple[float, ...] = SURV_DEFAULT_EDGES_DAYS,
        rank: int = 128,
        n_queries: int = 16,
        d_q: int = 64,
        d_v: int = 32,
        n_tail_roles: int = 6,
        soft_code_emb_grad: float = 0.2,
        log_haz_min: float = -25.0,
        log_haz_max: float | None = None,
        open_vocab: bool = True,
        open_vocab_weight: float = 0.25,
        open_vocab_neg: int = 256,
        gated_interaction: bool = False,
    ) -> None:
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.vocab_size = int(vocab_size)
        self.n_targets = int(n_targets)
        self.time_cond_dim = int(time_cond_dim)
        self.n_bins = len(edges_days) - 1
        self.rank = int(rank)
        self.soft_code_emb_grad = float(soft_code_emb_grad)
        self.log_haz_min = float(log_haz_min)
        self.gated_interaction = bool(gated_interaction)
        self.log_haz_max = (
            float(7.0 if self.gated_interaction else 5.0)
            if log_haz_max is None
            else float(log_haz_max)
        )
        self.open_vocab = bool(open_vocab)
        self.open_vocab_weight = float(open_vocab_weight)
        self.open_vocab_neg = int(open_vocab_neg)
        self._h_max = float(edges_days[-1])
        self._last_loss_core_t: torch.Tensor | None = None
        self._last_loss_tail_t: torch.Tensor | None = None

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

        # Open-vocab Horvitz-Thompson tail buffers (persisted in checkpoint)
        self.register_buffer(
            "tail_sample_prob_v", torch.zeros(self.vocab_size, dtype=torch.float32), persistent=True
        )
        self.register_buffer(
            "tail_null_log_haz",
            torch.full((self.vocab_size,), -12.0, dtype=torch.float32),
            persistent=True,
        )
        self.register_buffer(
            "tail_null_denom", torch.tensor(1.0, dtype=torch.float32), persistent=True
        )
        self._has_tail_stats = False

        # Shared causal StructuredNullKeyEP readout (directly warm-starts downstream structured_ep!)
        self.pooler = StructuredNullKeyEP(self.hidden_size, n_queries=n_queries, d_q=d_q, d_v=d_v)
        self.ctx_norm = RMSNorm(self.pooler.ctx_dim)
        h_last_dim = min(128, self.hidden_size)
        self.hlast_norm = RMSNorm(self.hidden_size)
        self.hlast_proj = nn.Linear(self.hidden_size, h_last_dim, bias=False)
        nn.init.normal_(self.hlast_proj.weight, mean=0.0, std=0.02)
        self.q_norm = RMSNorm(self.time_cond_dim)
        self.z_dim = (
            self.pooler.ctx_dim + h_last_dim + self.time_cond_dim + 2 * self.pooler.n_queries
        )

        # Query-conditioned hazard scorer (factorized rank R + ctx-query bridge)
        self.tail_emb = nn.Embedding(int(n_tail_roles), self.hidden_size)
        nn.init.zeros_(self.tail_emb.weight)
        self.concept_norm = RMSNorm(self.hidden_size)
        self.w_e = nn.Linear(self.hidden_size, self.rank, bias=False)
        self.w_u = nn.Linear(self.z_dim, self.n_bins * self.rank, bias=False)
        nn.init.normal_(self.w_e.weight, mean=0.0, std=0.02)
        nn.init.normal_(self.w_u.weight, mean=0.0, std=0.02)

        if self.gated_interaction:
            # Pre-normed multiplicative (code, tail) FiLM + residual SiLU query MLP +
            # L2-normalized per-head gated temporal readout + sign-free horizon modulation.
            self.tail_scale: nn.Embedding | None = nn.Embedding(
                int(n_tail_roles), self.hidden_size
            )
            nn.init.zeros_(self.tail_scale.weight)
            self.q_in_norm: RMSNorm | None = RMSNorm(self.hidden_size)
            q_mid = min(512, self.hidden_size)
            self.q_mlp_up: nn.Linear | None = nn.Linear(self.hidden_size, q_mid, bias=False)
            self.q_mlp_down: nn.Linear | None = nn.Linear(q_mid, self.hidden_size, bias=False)
            self.q_out_norm: RMSNorm | None = RMSNorm(self.hidden_size)
            nn.init.normal_(self.q_mlp_up.weight, mean=0.0, std=0.02)
            nn.init.normal_(self.q_mlp_down.weight, mean=0.0, std=0.01)
            self.w_head_gate: nn.Linear | None = nn.Linear(
                self.hidden_size, self.pooler.n_queries, bias=True
            )
            self.w_head_v: nn.Linear | None = nn.Linear(
                self.hidden_size, self.pooler.ctx_dim, bias=False
            )
            self.w_head_bin: nn.Linear | None = nn.Linear(
                self.hidden_size, self.n_bins, bias=False
            )
            nn.init.normal_(self.w_head_gate.weight, mean=0.0, std=0.02)
            nn.init.zeros_(self.w_head_gate.bias)
            nn.init.normal_(self.w_head_v.weight, mean=0.0, std=0.01)
            nn.init.zeros_(self.w_head_bin.weight)
            self.w_q_ctx: nn.Linear | None = None
        else:
            self.tail_scale = None
            self.q_in_norm = None
            self.q_mlp_up = None
            self.q_mlp_down = None
            self.q_out_norm = None
            self.w_head_gate = None
            self.w_head_v = None
            self.w_head_bin = None
            self.w_q_ctx = nn.Linear(self.hidden_size, self.pooler.ctx_dim, bias=False)
            nn.init.normal_(self.w_q_ctx.weight, mean=0.0, std=0.01)

        self.bias = nn.Parameter(
            torch.full((self.n_targets, self.n_bins), -8.0, dtype=torch.float32)
        )
        self.tail_bin_bias = nn.Parameter(torch.zeros(self.n_bins, dtype=torch.float32))

    def _load_from_state_dict(
        self,
        state_dict: dict[str, Any],
        prefix: str,
        local_metadata: dict[str, Any],
        strict: bool,
        missing_keys: list[str],
        unexpected_keys: list[str],
        error_msgs: list[str],
    ) -> None:
        super()._load_from_state_dict(
            state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
        )
        self._has_tail_stats = bool((self.tail_sample_prob_v.sum() > 0.0).item())
        self._h_max = float(self.edges[-1].item())

    @torch.no_grad()
    def set_spec_and_null_stats(
        self, surv_spec: SurvivalTargetSpec, null_stats: dict[str, Any] | None = None
    ) -> None:
        """Register core target maps, null Poisson deviances, and tempered weights."""
        if surv_spec.n_targets != self.n_targets:
            raise SpecError(
                f"ApolloQuerySurvHead expects n_targets={self.n_targets}, got {surv_spec.n_targets}"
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

    @torch.no_grad()
    def set_tail_stats(self, tail_stats: dict[str, Any]) -> None:
        """Register open-vocabulary Horvitz-Thompson proposal probabilities and null log-hazards."""
        t_cids = torch.as_tensor(tail_stats.get("tail_code_ids", []), dtype=torch.long)
        t_probs = torch.as_tensor(tail_stats.get("tail_sample_prob", []), dtype=torch.float32)
        prob_v = torch.zeros(self.vocab_size, dtype=torch.float32)
        if t_cids.numel() > 0 and t_probs.numel() == t_cids.numel():
            ok = (t_cids >= 3) & (t_cids < self.vocab_size)
            prob_v[t_cids[ok]] = t_probs[ok]
            ps = float(prob_v.sum().item())
            if ps > 0.0:
                prob_v /= ps
        self.tail_sample_prob_v.copy_(prob_v)
        if "tail_null_log_haz" in tail_stats:
            nlh = torch.as_tensor(tail_stats["tail_null_log_haz"], dtype=torch.float32)
            n_cp = min(self.vocab_size, int(nlh.numel()))
            self.tail_null_log_haz[:n_cp].copy_(nlh[:n_cp])
        if "tail_null_denom" in tail_stats:
            self.tail_null_denom.fill_(max(1e-3, float(tail_stats["tail_null_denom"])))
        self._has_tail_stats = bool((self.tail_sample_prob_v.sum() > 0.0).item())

    def _get_code_emb(self, code_ids: torch.Tensor, code_emb_weight: torch.Tensor) -> torch.Tensor:
        c_raw = code_emb_weight[code_ids]
        if self.soft_code_emb_grad > 0.0:
            a = self.soft_code_emb_grad
            return a * c_raw + (1.0 - a) * c_raw.detach()
        return c_raw.detach()

    def encode_anchors(
        self,
        h: torch.Tensor,
        x0: torch.Tensor | None,
        batch: PackedBatch,
        time_plr: TimePLR | None,
        anc_idx: torch.Tensor,
        anc_doc: torch.Tensor,
        *,
        anc_gap_min: torch.Tensor | None = None,
        anc_age_yrs: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Pool ``(h, x0)`` causally at ``anc_idx`` into ``(z_base [S, z_dim], o_ctx_n [S, C])``."""
        dev = h.device
        s_n = int(anc_idx.numel())
        o_ctx, sink_mass, log_norm = self.pooler.forward_at_anchors(
            h, batch, anc_idx, anc_doc, anc_gap_min=anc_gap_min, x0=x0
        )
        with torch.amp.autocast(device_type=dev.type, enabled=False):
            o_ctx_n = self.ctx_norm(o_ctx.float())
            h_last_p = self.hlast_proj(self.hlast_norm(h[0, anc_idx].float()))
            gap_m = (
                anc_gap_min.float().clamp(min=0.0)
                if anc_gap_min is not None
                else torch.zeros(s_n, device=dev, dtype=torch.float32)
            )
            age_y = (
                anc_age_yrs.float()
                if anc_age_yrs is not None
                else batch.age_yrs[0, anc_idx].float()
            )
            if time_plr is not None:
                c_q = time_plr(gap_m, age_y).float()
            else:
                c_q = torch.zeros((s_n, self.time_cond_dim), device=dev, dtype=torch.float32)
            c_q_n = self.q_norm(c_q)
            z_base = torch.cat(
                [o_ctx_n, h_last_p, c_q_n, sink_mass.float(), log_norm.float()], dim=-1
            )
        return z_base, o_ctx_n

    def _project_u(self, z_base: torch.Tensor) -> torch.Tensor:
        s_n = z_base.shape[0]
        with torch.amp.autocast(device_type=z_base.device.type, enabled=False):
            return self.w_u(z_base.float()).view(s_n, self.n_bins, self.rank)

    def _compose_query_emb(
        self, code_embs: torch.Tensor, tail_ids: torch.Tensor | int
    ) -> torch.Tensor:
        """Compose concept and lab-stratum embeddings (pre-normed FiLM when gated)."""
        c_f = code_embs.float()
        if isinstance(tail_ids, int):
            t_b = self.tail_emb.weight[tail_ids].float()
            if c_f.ndim == 2:
                t_b = t_b.unsqueeze(0)
            if self.gated_interaction and self.tail_scale is not None:
                # Pre-normalize tied code_emb (RMS ~0.02-0.04) before FiLM so multiplicative
                # tail_scale and additive tail_emb have matched O(1) Jacobians.
                c_n = self.concept_norm(c_f)
                t_s = self.tail_scale.weight[tail_ids].float()
                if c_f.ndim == 2:
                    t_s = t_s.unsqueeze(0)
                return c_n * (1.0 + t_s) + t_b
            return c_f + t_b
        t_b = self.tail_emb(tail_ids).float()
        if self.gated_interaction and self.tail_scale is not None:
            c_n = self.concept_norm(c_f)
            t_s = self.tail_scale(tail_ids).float()
            return c_n * (1.0 + t_s) + t_b
        return c_f + t_b

    def _project_queries(
        self, query_embs: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, float]:
        """Project query embeddings ``[Q, H]`` -> ``(t_proj, w_q, bin_mod, ctx_scale)``."""
        if self.gated_interaction:
            assert (
                self.q_in_norm is not None
                and self.q_mlp_up is not None
                and self.q_mlp_down is not None
                and self.q_out_norm is not None
                and self.w_head_gate is not None
                and self.w_head_v is not None
                and self.w_head_bin is not None
            )
            e_n = self.q_in_norm(query_embs.float())
            e_q = self.q_out_norm(e_n + self.q_mlp_down(F.silu(self.q_mlp_up(e_n))))
            t_proj = self.w_e(e_q).float()
            # Unit L2-norm temporal head gate keeps Var(head_sc) invariant to sharpness;
            # per-head w_head_v gives each temporal band its own concept-specific d_v readout.
            gamma = F.softmax(self.w_head_gate(e_q).float(), dim=-1)  # [Q, K_q]
            gamma = gamma / gamma.norm(dim=-1, keepdim=True).clamp(min=1e-6)
            q_v = self.w_head_v(e_q).float().view(
                e_q.shape[0], self.pooler.n_queries, self.pooler.d_v
            )
            w_q = (gamma.unsqueeze(-1) * q_v).reshape(e_q.shape[0], self.pooler.ctx_dim)
            # Sign-unconstrained horizon modulation in (-1, 3), initialized at 1.0
            bin_mod = 1.0 + 2.0 * torch.tanh(self.w_head_bin(e_q).float())  # [Q, K]
            return t_proj, w_q, bin_mod, float(self.pooler.d_v**-0.5)
        e_n = self.concept_norm(query_embs.float())
        assert self.w_q_ctx is not None
        t_proj = self.w_e(e_n).float()
        q_ctx = self.w_q_ctx(e_n).float()
        return t_proj, q_ctx, None, float(self.pooler.ctx_dim**-0.5)

    def score_queries_from_u(
        self,
        u_proj: torch.Tensor,
        o_ctx_n: torch.Tensor,
        query_embs: torch.Tensor,
        base_log_haz: torch.Tensor,
    ) -> torch.Tensor:
        """Score query embeddings ``[Q, H]`` against ``(u_proj, o_ctx_n)`` -> ``[S, Q, K]``."""
        with torch.amp.autocast(device_type=u_proj.device.type, enabled=False):
            t_proj, w_q, bin_mod, scale_c = self._project_queries(query_embs)
            head_sc = (o_ctx_n.float() @ w_q.t()) * scale_c  # [S, Q]
            eta_ctx = (
                head_sc.unsqueeze(-1) * bin_mod.unsqueeze(0)
                if bin_mod is not None
                else head_sc.unsqueeze(-1)
            )
            eta = (
                torch.einsum("skd,qd->sqk", u_proj.float(), t_proj) * (self.rank**-0.5)
                + eta_ctx
                + base_log_haz.float().unsqueeze(0)
            )
            return eta.clamp(self.log_haz_min, self.log_haz_max)

    def forward_loss(
        self,
        h: torch.Tensor,
        batch: PackedBatch,
        code_emb_weight: torch.Tensor,
        *,
        x0: torch.Tensor | None = None,
        time_plr: TimePLR | None = None,
    ) -> torch.Tensor:
        """Compute core + optional Horvitz-Thompson open-vocabulary survival deviance."""
        if (
            batch.surv_anc_idx is None
            or batch.surv_c_days is None
            or batch.surv_next_dt is None
            or batch.surv_anc_idx.numel() == 0
        ):
            return zero_params_touch(h, self)

        anc_idx = batch.surv_anc_idx
        anc_doc = batch.surv_anc_doc if batch.surv_anc_doc is not None else batch.doc_id[anc_idx]
        s_n = int(anc_idx.numel())
        dev = h.device
        k_bins = self.n_bins

        z_base, o_ctx_n = self.encode_anchors(
            h,
            x0,
            batch,
            time_plr,
            anc_idx,
            anc_doc,
            anc_gap_min=batch.surv_anc_gap_min,
            anc_age_yrs=batch.surv_anc_age_yrs,
        )
        u_proj = self._project_u(z_base)

        with torch.amp.autocast(device_type=dev.type, enabled=False):
            e_core = self._compose_query_emb(
                self._get_code_emb(self.target_code_ids, code_emb_weight),
                self.target_tail_ids,
            )
            t_proj, w_q, bin_mod, scale_c = self._project_queries(e_core)

            c_cap = batch.surv_c_days.float().clamp(min=1e-4, max=self._h_max).unsqueeze(-1)
            ndt = batch.surv_next_dt.float()
            loss_core: torch.Tensor = _ChunkedQuerySurvCoreFn.apply(
                u_proj,
                t_proj,
                o_ctx_n,
                w_q,
                self.bias.float(),
                c_cap,
                ndt,
                self.edges.float(),
                self.target_weights.float(),
                self.null_denom.float(),
                self.log_haz_min,
                512,
                bin_mod,
                scale_c,
                self.log_haz_max,
            )

            loss_tail = loss_core * 0.0 + self.tail_bin_bias.sum() * 0.0
            if (
                self.open_vocab
                and self._has_tail_stats
                and batch.surv_tail_codes is not None
                and batch.surv_tail_dt is not None
            ):
                e0_s = self.edges[:-1].view(1, k_bins)
                e1_s = self.edges[1:].view(1, k_bins)
                with torch.no_grad():
                    expo_s = (torch.minimum(c_cap, e1_s) - e0_s).clamp(min=0.0)

                # Unbiased reservoir-Horvitz-Thompson decomposition:
                #   L_s = sum_{c in V_tail} H_{sc}(C_s) + sum_{c in P_s} (l^+_{sc} - H_{sc}(C_s))
                # Eliminates the #9+ truncated-positive negative-suppression bias and removes the
                # is_hit mask tensor completely.
                if batch.surv_tail_pos_s is not None and batch.surv_tail_pos_s.numel() > 0:
                    s_i = batch.surv_tail_pos_s
                    c_i = batch.surv_tail_pos_c
                    dt_i = batch.surv_tail_pos_dt
                    assert c_i is not None and dt_i is not None
                    e_pos = self._compose_query_emb(self._get_code_emb(c_i, code_emb_weight), 0)
                    t_p, w_qp, bm_p, scale_p = self._project_queries(e_pos)
                    base_p = self.tail_null_log_haz[c_i].unsqueeze(
                        -1
                    ) + self.tail_bin_bias.float().unsqueeze(0)
                    h_sc_p = (o_ctx_n[s_i] * w_qp).sum(dim=-1, keepdim=True) * scale_p
                    eta_ctx_p = h_sc_p * bm_p if bm_p is not None else h_sc_p
                    eta_p = (
                        torch.einsum("pkd,pd->pk", u_proj[s_i], t_p) * (self.rank**-0.5)
                        + eta_ctx_p
                        + base_p
                    ).clamp(self.log_haz_min, self.log_haz_max)
                    with torch.no_grad():
                        tau_p = dt_i.float().clamp(min=1e-4, max=self._h_max).unsqueeze(-1)
                        expo_p = (torch.minimum(tau_p, e1_s) - e0_s).clamp(min=0.0)
                        expo_cens_p = expo_s[s_i]
                        in_b_p = (tau_p > e0_s) & (tau_p <= e1_s)
                        log_expo_p = torch.where(
                            in_b_p, torch.log(expo_p.clamp(min=1e-7)), torch.zeros_like(expo_p)
                        )
                    exp_eta_p = torch.exp(eta_p)
                    r_p = expo_p * exp_eta_p
                    dev_p = torch.where(in_b_p, r_p - 1.0 - (eta_p + log_expo_p), r_p).sum(dim=-1)
                    h_cens_p = (expo_cens_p * exp_eta_p).sum(dim=-1)
                    corr_p = dev_p - h_cens_p
                    if batch.surv_tail_pos_inv_p is not None:
                        corr_p = corr_p * batch.surv_tail_pos_inv_p.float()
                    pos_term = corr_p.sum() / float(s_n)
                else:
                    pos_term = loss_core * 0.0

                # Unbiased Hansen-Hurwitz estimate of sum_{c in V_tail} H_{sc}(C_s)
                k_neg = int(self.open_vocab_neg)
                neg_codes = torch.multinomial(
                    self.tail_sample_prob_v, num_samples=k_neg, replacement=True
                )
                neg_q = self.tail_sample_prob_v[neg_codes].clamp(min=1e-9)
                e_neg = self._compose_query_emb(self._get_code_emb(neg_codes, code_emb_weight), 0)
                base_neg = self.tail_null_log_haz[neg_codes].unsqueeze(
                    -1
                ) + self.tail_bin_bias.float().unsqueeze(0)
                eta_neg = self.score_queries_from_u(u_proj, o_ctx_n, e_neg, base_neg)

                r_neg = (expo_s.unsqueeze(1) * torch.exp(eta_neg)).sum(dim=-1)
                w_ht = 1.0 / (float(k_neg) * neg_q.unsqueeze(0))
                neg_term = (r_neg * w_ht).sum(dim=-1).mean()
                loss_tail = (pos_term + neg_term) / self.tail_null_denom.float().clamp(min=1e-3)

            self._last_loss_core_t = loss_core.detach()
            self._last_loss_tail_t = loss_tail.detach()
            return loss_core + self.open_vocab_weight * loss_tail

    @torch.no_grad()
    def predict_risk(
        self,
        h: torch.Tensor,
        x0: torch.Tensor | None,
        batch: PackedBatch,
        code_emb_weight: torch.Tensor,
        horizon_days: float,
        *,
        time_plr: TimePLR | None = None,
        competing_death: bool = False,
        target_slots: Sequence[int] | None = None,
        target_pairs: Sequence[tuple[int, int]] | None = None,
    ) -> torch.Tensor:
        """1-pass zero-shot cumulative risk supporting BOTH core slots AND open-vocab concepts.

        Note: ``ApolloQuerySurvHead`` already conditions on ``batch.pred_gap_min`` directly inside
        the causal null-key pooler + ``time_plr(pred_gap_min, pred_age_yrs)``, so hazards are
        integrated directly over ``[0, horizon_days]`` from prediction time ``t*``.
        """
        b_sz = int(batch.last_idx.numel())
        dev = h.device
        anc_doc = torch.arange(b_sz, device=dev, dtype=torch.long)
        z_base, o_ctx_n = self.encode_anchors(
            h,
            x0,
            batch,
            time_plr,
            batch.last_idx,
            anc_doc,
            anc_gap_min=batch.pred_gap_min,
            anc_age_yrs=batch.pred_age_yrs,
        )
        u_proj = self._project_u(z_base)

        if target_pairs is not None:
            # Hybrid core + open-vocabulary scoring for arbitrary (code_id, tail_id) targets!
            slot_lookup: dict[tuple[int, int], int] = {
                (int(c), int(t)): i
                for i, (c, t) in enumerate(
                    zip(
                        self.target_code_ids.detach().cpu().tolist(),
                        self.target_tail_ids.detach().cpu().tolist(),
                        strict=True,
                    )
                )
            }
            q_embs: list[torch.Tensor] = []
            q_bases: list[torch.Tensor] = []
            max_tail_role = int(self.tail_emb.num_embeddings) - 1
            for cid, tid in target_pairs:
                ci, ti = int(cid), min(max(0, int(tid)), max_tail_role)
                e_vec = self._compose_query_emb(code_emb_weight[ci], ti)
                q_embs.append(e_vec)
                slot = slot_lookup.get((ci, ti))
                if slot is not None:
                    q_bases.append(self.bias[slot].float())
                else:
                    q_bases.append(self.tail_null_log_haz[ci].float() + self.tail_bin_bias.float())
            q_emb_t = torch.stack(q_embs, dim=0)
            q_base_t = torch.stack(q_bases, dim=0)
            lam_q = torch.exp(self.score_queries_from_u(u_proj, o_ctx_n, q_emb_t, q_base_t))
            if competing_death and bool(self.is_death_target.any().item()):
                # Exclude any death code already queried inside target_pairs (tail=0) so composite
                # death-inclusive endpoints (e.g. MACE = MI + stroke + death) never double-count
                # death as both endpoint and competing risk.
                queried_plain_cids = {int(cid) for cid, tid in target_pairs if int(tid) == 0}
                d_slots_raw = torch.nonzero(self.is_death_target, as_tuple=False).reshape(-1)
                d_slots_keep = [
                    int(s)
                    for s in d_slots_raw.detach().cpu().tolist()
                    if int(self.target_code_ids[int(s)].item()) not in queried_plain_cids
                ]
                if d_slots_keep:
                    d_slots = torch.tensor(d_slots_keep, device=dev, dtype=torch.long)
                    e_d = self._compose_query_emb(
                        code_emb_weight[self.target_code_ids[d_slots]],
                        self.target_tail_ids[d_slots],
                    )
                    b_d = self.bias[d_slots].float()
                    lam_d = torch.exp(self.score_queries_from_u(u_proj, o_ctx_n, e_d, b_d))
                    lam_all = torch.cat([lam_q, lam_d], dim=1)
                    is_d_all = torch.cat(
                        [
                            torch.zeros(lam_q.shape[1], dtype=torch.bool, device=dev),
                            torch.ones(lam_d.shape[1], dtype=torch.bool, device=dev),
                        ],
                        dim=0,
                    )
                    return pe_hazards_to_risk(
                        lam_all,
                        self.edges,
                        horizon_days=horizon_days,
                        pred_gap_days=None,
                        competing_death=True,
                        is_death_target=is_d_all,
                        target_slots=list(range(lam_q.shape[1])),
                    )
            return pe_hazards_to_risk(
                lam_q,
                self.edges,
                horizon_days=horizon_days,
                pred_gap_days=None,
                competing_death=False,
                target_slots=list(range(lam_q.shape[1])),
            )

        e_core = self._compose_query_emb(
            code_emb_weight[self.target_code_ids],
            self.target_tail_ids,
        )
        lam = torch.exp(self.score_queries_from_u(u_proj, o_ctx_n, e_core, self.bias.float()))
        return pe_hazards_to_risk(
            lam,
            self.edges,
            horizon_days=horizon_days,
            pred_gap_days=None,
            competing_death=competing_death,
            is_death_target=self.is_death_target,
            target_slots=target_slots,
        )
