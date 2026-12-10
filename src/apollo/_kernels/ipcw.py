"""Pure-NumPy competing-risk survival math, Blanche (2013) IPCW metrics, and binary metrics."""

from __future__ import annotations

import math
from typing import Literal

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import minimize
from scipy.special import expit

from apollo.core.errors import SpecError
from apollo.core.specs import LOG_HAZ_MAX, LOG_HAZ_MIN


def make_interval_edges(
    tar_days: float,
    n_bins: int | None = None,
    *,
    spacing: Literal["linear", "geometric", "quantile"] = "linear",
    event_times: NDArray[np.float64] | None = None,
) -> NDArray[np.float64]:
    """Construct piecewise-exponential interval edges ``[0, ..., tar_days]`` in days.

    Supports ``"linear"`` (uniform bins), ``"geometric"`` (fine acute resolution early,
    wider bins over multi-year follow-up), and ``"quantile"`` (empirical event-time quantiles
    with graceful fallback to ``"geometric"`` on sparse or heavily tied cohorts).
    """
    tar = float(tar_days)
    if not math.isfinite(tar) or tar <= 0.0:
        raise SpecError(f"tar_days must be finite and positive, got {tar_days}")
    if spacing not in ("linear", "geometric", "quantile"):
        raise SpecError(
            f"Unsupported interval spacing {spacing!r}; "
            "expected 'linear', 'geometric', or 'quantile'"
        )
    if n_bins is None:
        if tar <= 45.0:
            n_bins = 3
        elif tar <= 400.0:
            n_bins = 4
        else:
            n_bins = max(4, min(10, round(tar / 182.5)))
    k = int(n_bins)
    if k <= 0:
        raise SpecError(f"n_bins must be positive, got {n_bins}")
    if spacing == "linear" or k == 1:
        return np.linspace(0.0, tar, k + 1, dtype=np.float64)

    def _geom_edges() -> NDArray[np.float64]:
        first = min(tar / float(k), max(tar / 100.0, tar / (2.0 ** min(k - 1, 10))))
        knots = np.geomspace(first, tar, k, dtype=np.float64)
        knots[-1] = tar
        return np.concatenate([np.array([0.0], dtype=np.float64), knots])

    if spacing == "geometric":
        return _geom_edges()

    if event_times is None:
        return _geom_edges()
    t_arr = np.asarray(event_times, dtype=np.float64)
    valid = t_arr[np.isfinite(t_arr) & (t_arr > 0.0) & (t_arr < tar)]
    if valid.size < k:
        return _geom_edges()
    qs = np.linspace(0.0, 1.0, k + 1, dtype=np.float64)[1:-1]
    cuts = np.quantile(valid, qs)
    edges = np.concatenate(
        [np.array([0.0], dtype=np.float64), cuts, np.array([tar], dtype=np.float64)]
    )
    if bool(np.any(np.diff(edges) <= 1e-9)):
        return _geom_edges()
    return edges


def compute_exposures(
    event_time_days: NDArray[np.float64],
    event_type: NDArray[np.int8],
    edges: NDArray[np.float64],
) -> tuple[NDArray[np.float64], NDArray[np.int64], NDArray[np.int8]]:
    """Compute exact continuous person-day exposures and event interval indices.

    Non-finite or non-positive event times are sanitized to zero exposure and right-censored
    (``event_cause == 0``) so downstream ``np.bincount`` / NLL calculations never see ``-1``
    indices or ``NaN`` exposures.
    """
    t = np.asarray(event_time_days, dtype=np.float64)
    e = np.asarray(event_type, dtype=np.int8).copy()
    ed = np.asarray(edges, dtype=np.float64)
    if ed.ndim != 1 or ed.size < 2 or ed[0] != 0.0 or bool(np.any(np.diff(ed) <= 0.0)):
        raise SpecError("edges must be strictly increasing starting at 0.0")
    k_bins = ed.size - 1
    tar = ed[-1]

    bad = ~np.isfinite(t)
    t_safe = np.where(bad, 0.0, t)
    e[bad | (t_safe > tar) | (t_safe <= 0.0)] = 0
    t_clip = np.clip(t_safe, 0.0, tar)

    lo = ed[:-1][None, :]
    hi = ed[1:][None, :]
    exposure = np.clip(np.minimum(t_clip[:, None], hi) - lo, 0.0, None)

    event_bin = np.full(t.size, -1, dtype=np.int64)
    has_ev = (e > 0) & (t_clip > 0.0)
    if np.any(has_ev):
        idx = np.searchsorted(ed, t_clip[has_ev], side="left") - 1
        event_bin[has_ev] = np.clip(idx, 0, k_bins - 1)
    return exposure, event_bin, e


def marginal_log_hazards(
    exposure: NDArray[np.float64],
    event_bin: NDArray[np.int64],
    event_cause: NDArray[np.int8],
    *,
    eps: float = 1e-8,
) -> NDArray[np.float64]:
    """Compute marginal training log-hazards ``[2, K]`` (Cause 1, Cause 2) for head bias init."""
    k_bins = exposure.shape[1]
    tot_exp = np.maximum(exposure.sum(axis=0), 1.0)
    out = np.zeros((2, k_bins), dtype=np.float64)
    for c_idx, cause in enumerate((1, 2)):
        bins_c = event_bin[(event_cause == cause) & (event_bin >= 0)]
        counts = np.bincount(bins_c, minlength=k_bins)[:k_bins].astype(np.float64)
        out[c_idx] = np.log(np.maximum(counts / tot_exp, eps))
    return out


def hazards_to_cif(
    log_hazards: NDArray[np.float64],
    edges: NDArray[np.float64],
    *,
    horizon: float | None = None,
    cause: int = 1,
    extrapolate: bool = True,
) -> NDArray[np.float64]:
    """Closed-form Cause-1 (or Cause-2) Cumulative Incidence Function at ``horizon``.

    For ``horizon > edges[-1]``:
      - If ``extrapolate=True`` (default), extends the piecewise-constant final interval hazard
        ``lam[..., -1]`` smoothly across ``(edges[-1], horizon]`` so predicted CIF remains
        strictly monotonic rather than freezing flat.
      - If ``extrapolate=False``, raises ``SpecError``.
    """
    lh = np.asarray(log_hazards, dtype=np.float64)
    ed = np.asarray(edges, dtype=np.float64)
    t_hor = float(ed[-1] if horizon is None else horizon)
    if t_hor <= 0.0:
        return np.zeros(lh.shape[:-2], dtype=np.float64)
    if t_hor > float(ed[-1]) + 1e-9 and not extrapolate:
        raise SpecError(
            f"Requested horizon={t_hor} exceeds final survival knot edges[-1]={float(ed[-1])} "
            "(pass extrapolate=True to extend the final interval hazard)"
        )
    lam = np.exp(np.clip(lh, LOG_HAZ_MIN, LOG_HAZ_MAX))
    lam1 = lam[..., 0, :]
    lam2 = lam[..., 1, :]
    lam_c = lam1 if cause == 1 else lam2
    lam_tot = lam1 + lam2

    dt = np.clip(np.minimum(t_hor, ed[1:]) - ed[:-1], 0.0, None)
    if t_hor > float(ed[-1]) and extrapolate:
        dt = dt.copy()
        dt[-1] += t_hor - float(ed[-1])
    x = lam_tot * dt
    cum_x = np.cumsum(x, axis=-1) - x
    s_prev = np.exp(-cum_x)
    safe_x = np.where(x > 1e-8, x, 1.0)
    factor = np.where(x > 1e-8, -np.expm1(-x) / safe_x, 1.0 - 0.5 * x + (x * x) / 6.0)
    contrib = s_prev * lam_c * dt * factor
    return np.clip(contrib.sum(axis=-1), 0.0, 1.0)


def hazards_to_cause_specific_risk(
    log_hazards: NDArray[np.float64],
    edges: NDArray[np.float64],
    horizon: float | None = None,
    *,
    cause: int = 1,
    extrapolate: bool = False,
) -> NDArray[np.float64]:
    """Compute cause-specific marginal risk ``1 - exp(-H_c(horizon))`` ignoring competing causes."""
    lh = np.asarray(log_hazards, dtype=np.float64)
    ed = np.asarray(edges, dtype=np.float64)
    if lh.ndim < 2 or lh.shape[-2] != 2 or lh.shape[-1] != ed.size - 1:
        raise SpecError(
            f"log_hazards must have shape (..., 2, {ed.size - 1}), got {tuple(lh.shape)}"
        )
    if cause not in (1, 2):
        raise SpecError(f"cause must be 1 or 2, got {cause}")
    t_hor = float(ed[-1] if horizon is None else horizon)
    if t_hor <= 0.0:
        return np.zeros(lh.shape[:-2], dtype=np.float64)
    if t_hor > float(ed[-1]) and not extrapolate:
        raise SpecError(
            f"horizon ({t_hor}) exceeds edges[-1] ({float(ed[-1])}); "
            "pass extrapolate=True to extend"
        )
    lam_c = np.exp(np.clip(lh[..., cause - 1, :], LOG_HAZ_MIN, LOG_HAZ_MAX))
    dt = np.clip(np.minimum(t_hor, ed[1:]) - ed[:-1], 0.0, None)
    if t_hor > float(ed[-1]) and extrapolate:
        dt = dt.copy()
        dt[-1] += t_hor - float(ed[-1])
    cum_haz = np.sum(lam_c * dt, axis=-1)
    return np.clip(-np.expm1(-cum_haz), 0.0, 1.0)


def pe_competing_risk_nll_numpy(
    log_hazards: NDArray[np.float64],
    exposure: NDArray[np.float64],
    event_bin: NDArray[np.int64],
    event_cause: NDArray[np.int8],
    *,
    cause1_weight: float = 1.0,
    cause2_weight: float = 1.0,
) -> tuple[float, float, float]:
    """Exact piecewise-exponential competing-risk mean NLL ``(total, cause1, cause2)``."""
    lh = np.clip(np.asarray(log_hazards, dtype=np.float64), LOG_HAZ_MIN, LOG_HAZ_MAX)
    if lh.shape[0] == 0:
        return float("nan"), float("nan"), float("nan")
    lam = np.exp(lh)
    row = np.arange(lh.shape[0])

    nll1 = (exposure * lam[:, 0, :]).sum(axis=1)
    m1 = (event_cause == 1) & (event_bin >= 0)
    if np.any(m1):
        nll1[m1] -= lh[row[m1], 0, event_bin[m1]]

    nll2 = (exposure * lam[:, 1, :]).sum(axis=1)
    m2 = (event_cause == 2) & (event_bin >= 0)
    if np.any(m2):
        nll2[m2] -= lh[row[m2], 1, event_bin[m2]]

    c1 = float(nll1.mean())
    c2 = float(nll2.mean())
    return float(cause1_weight * c1 + cause2_weight * c2), c1, c2


def fit_baseline_hazard_recalibration(
    log_hazards: NDArray[np.float64],
    exposure: NDArray[np.float64],
    event_bin: NDArray[np.int64],
    event_cause: NDArray[np.int8],
    *,
    max_abs_delta: float = 3.0,
) -> tuple[float, float]:
    """Exact closed-form MLE cause-specific baseline log-hazard recalibration on tuning.

    Computes scalar additive offsets ``(delta_c1, delta_c2)`` maximizing the piecewise-exponential
    competing-risk log-likelihood on tuning data, forcing tuning Cause-1 and Cause-2 expected
    event counts to match observed counts (``O/E == 1.0``) while preserving within-cause hazard
    ratios.
    """
    lh = np.clip(np.asarray(log_hazards, dtype=np.float64), LOG_HAZ_MIN, LOG_HAZ_MAX)
    exp_arr = np.asarray(exposure, dtype=np.float64)
    eb = np.asarray(event_bin, dtype=np.int64)
    ec = np.asarray(event_cause, dtype=np.int8)
    if lh.shape[0] == 0 or not np.all(np.isfinite(lh)):
        return 0.0, 0.0
    lam = np.exp(lh)
    lim = max(0.0, float(max_abs_delta))
    deltas: list[float] = []
    for c_idx, cause in enumerate((1, 2)):
        obs = float(np.sum((ec == cause) & (eb >= 0)))
        pred = float(np.sum(exp_arr * lam[:, c_idx, :]))
        if obs <= 0.0 or pred <= 1e-12 or not np.isfinite(pred):
            deltas.append(0.0)
        else:
            deltas.append(float(np.clip(np.log(obs / pred), -lim, lim)))
    return deltas[0], deltas[1]


def apply_baseline_hazard_recalibration(
    log_hazards: NDArray[np.float64],
    delta_c1: float,
    delta_c2: float,
) -> NDArray[np.float64]:
    """Apply scalar cause-specific baseline log-hazard offsets ``(delta_c1, delta_c2)``."""
    out = np.clip(np.asarray(log_hazards, dtype=np.float64), LOG_HAZ_MIN, LOG_HAZ_MAX)
    out[..., 0, :] = np.clip(out[..., 0, :] + float(delta_c1), LOG_HAZ_MIN, LOG_HAZ_MAX)
    out[..., 1, :] = np.clip(out[..., 1, :] + float(delta_c2), LOG_HAZ_MIN, LOG_HAZ_MAX)
    return out


def fit_hazard_temperature_and_baseline(
    log_hazards: NDArray[np.float64],
    exposure: NDArray[np.float64],
    event_bin: NDArray[np.int64],
    event_cause: NDArray[np.int8],
    *,
    alpha_bounds: tuple[float, float] = (0.25, 4.0),
    max_abs_delta: float = 3.0,
) -> tuple[float, float, float, NDArray[np.float64]]:
    """Fit 1D convex Cause-1 log-hazard slope ``alpha_c1`` + exact MLE baseline shifts.

    Competing-risk counterpart to binary temperature scaling: centers Cause-1 log-hazards around
    their per-bin mean ``mu1``, optimizes scalar inverse-temperature ``alpha_c1 in alpha_bounds``
    with exact closed-form ``delta_c1(alpha_c1)`` minimizing Cause-1 PE-NLL, and applies exact
    closed-form ``delta_c2`` to Cause-2. Returns ``(alpha_c1, delta_c1, delta_c2, lh_cal)``.
    """
    from scipy.optimize import minimize_scalar

    lh = np.clip(np.asarray(log_hazards, dtype=np.float64), LOG_HAZ_MIN, LOG_HAZ_MAX)
    exp_arr = np.asarray(exposure, dtype=np.float64)
    eb = np.asarray(event_bin, dtype=np.int64)
    ec = np.asarray(event_cause, dtype=np.int8)
    d1_0, d2 = fit_baseline_hazard_recalibration(lh, exp_arr, eb, ec, max_abs_delta=max_abs_delta)
    if lh.shape[0] == 0 or not np.all(np.isfinite(lh)):
        return 1.0, d1_0, d2, apply_baseline_hazard_recalibration(lh, d1_0, d2)

    m1 = (ec == 1) & (eb >= 0)
    obs1 = float(np.sum(m1))
    if obs1 <= 0.0:
        return 1.0, d1_0, d2, apply_baseline_hazard_recalibration(lh, d1_0, d2)

    lh1 = lh[:, 0, :]
    mu1 = np.mean(lh1, axis=0, keepdims=True)
    dev1 = lh1 - mu1
    if float(np.max(np.abs(dev1))) < 1e-8:
        return 1.0, d1_0, d2, apply_baseline_hazard_recalibration(lh, d1_0, d2)

    row_m1 = np.flatnonzero(m1)
    eb_m1 = eb[row_m1]
    lim = float(max_abs_delta)

    def _delta_for_alpha(alpha: float) -> tuple[float, NDArray[np.float64]]:
        base = np.clip(mu1 + float(alpha) * dev1, LOG_HAZ_MIN, LOG_HAZ_MAX)
        pred = float(np.sum(exp_arr * np.exp(base)))
        if pred <= 1e-12 or not np.isfinite(pred):
            d1 = 0.0
        else:
            d1 = float(np.clip(math.log(obs1 / pred), -lim, lim))
        return d1, np.clip(base + d1, LOG_HAZ_MIN, LOG_HAZ_MAX)

    def _c1_nll(alpha: float) -> float:
        _, h1 = _delta_for_alpha(alpha)
        nll = float(np.sum(exp_arr * np.exp(h1)) - np.sum(h1[row_m1, eb_m1]))
        return nll / float(lh.shape[0])

    lo, hi = float(alpha_bounds[0]), float(alpha_bounds[1])
    res = minimize_scalar(_c1_nll, bounds=(lo, hi), method="bounded", options={"xatol": 1e-3})
    alpha_opt = float(res.x) if (res.success and math.isfinite(float(res.x))) else 1.0
    if _c1_nll(1.0) <= _c1_nll(alpha_opt) + 1e-12:
        alpha_opt = 1.0
    d1_opt, h1_opt = _delta_for_alpha(alpha_opt)
    lh_cal = lh.copy()
    lh_cal[:, 0, :] = h1_opt
    lh_cal[:, 1, :] = np.clip(lh[:, 1, :] + float(d2), LOG_HAZ_MIN, LOG_HAZ_MAX)
    return alpha_opt, d1_opt, float(d2), lh_cal


class CensoringKM:
    """Kaplan-Meier estimator of censoring survival ``G(t) = P(C > t)``.

    Follows the standard event-before-censoring tie-breaking convention (Blanche et al. 2013 /
    Aalen-Johansen): subjects experiencing an event at time ``t`` leave the risk set before
    censoring at ``t``, so ``Y_c(t) = Y(t) - d_event(t)`` and the IPCW weights sum identically
    to ``n`` on discrete integer-day timelines.
    """

    def __init__(
        self,
        times: NDArray[np.float64],
        is_censored: NDArray[np.bool_],
        weights: NDArray[np.float64] | None = None,
        *,
        is_event: NDArray[np.bool_] | None = None,
    ) -> None:
        t = np.asarray(times, dtype=np.float64)
        c = np.asarray(is_censored, dtype=bool)
        w = np.ones_like(t) if weights is None else np.asarray(weights, dtype=np.float64)
        ev = np.zeros_like(c) if is_event is None else np.asarray(is_event, dtype=bool)

        order = np.argsort(t, kind="mergesort")
        t_s, c_s, ev_s, w_s = t[order], c[order], ev[order], w[order]
        uniq = np.unique(t_s)
        gid = np.searchsorted(uniq, t_s)
        n_u = uniq.size
        d_c = np.bincount(gid, weights=w_s * c_s, minlength=n_u)
        d_ev = np.bincount(gid, weights=w_s * ev_s, minlength=n_u)
        d_tot = np.bincount(gid, weights=w_s, minlength=n_u)
        at_risk = np.cumsum(d_tot[::-1])[::-1]
        at_risk_c = np.maximum(0.0, at_risk - d_ev)

        haz = np.where(at_risk_c > 0.0, d_c / np.maximum(at_risk_c, 1e-12), 0.0)
        self.times = uniq
        self.surv = np.cumprod(np.clip(1.0 - haz, 0.0, 1.0))

    def eval_left(self, t: NDArray[np.float64]) -> NDArray[np.float64]:
        """Evaluate left-continuous ``G(t-) = P(C >= t)``."""
        t_arr = np.asarray(t, dtype=np.float64)
        if self.times.size == 0:
            return np.ones_like(t_arr, dtype=np.float64)
        idx = np.searchsorted(self.times, t_arr, side="left") - 1
        return np.where(idx < 0, 1.0, self.surv[np.clip(idx, 0, self.surv.size - 1)])


def _ipcw_weights_detailed(
    event_time_days: NDArray[np.float64],
    event_type: NDArray[np.int8],
    horizon: float,
    *,
    base_weights: NDArray[np.float64] | None = None,
    min_g: float = 0.02,
) -> tuple[NDArray[np.int8], NDArray[np.float64], bool, float]:
    t = np.asarray(event_time_days, dtype=np.float64)
    e = np.asarray(event_type, dtype=np.int8)
    bw = (
        np.ones(t.size, dtype=np.float64)
        if base_weights is None
        else np.asarray(base_weights, dtype=np.float64)
    )
    h_day = float(horizon)

    valid = np.isfinite(t) & (t > 0.0)
    t_safe = np.where(valid, t, 0.0)
    e_safe = np.where(valid, e, 0).astype(np.int8)
    bw_safe = np.where(valid, bw, 0.0)

    is_cens_before = (e_safe == 0) & (t_safe < h_day) & valid
    is_event = (e_safe > 0) & valid
    km = CensoringKM(
        t_safe[valid], is_cens_before[valid], weights=bw_safe[valid], is_event=is_event[valid]
    )

    is_case = (e_safe == 1) & (t_safe <= h_day) & valid
    is_competing = (e_safe == 2) & (t_safe <= h_day) & valid
    is_surv_full = (~is_case) & (~is_competing) & (t_safe >= h_day) & valid

    raw_g_h = float(km.eval_left(np.array([h_day]))[0])
    # Identifiable whenever censoring survival G(h-) > 0 and at least one valid subject has
    # observed status by horizon h (including 100%-uncensored cohorts with no survivor past h).
    identifiable = bool(np.any(is_case | is_competing | is_surv_full)) and raw_g_h > 0.0

    g_ev = np.maximum(km.eval_left(t_safe), min_g)
    g_h = float(max(raw_g_h, min_g))

    w = np.zeros(t.size, dtype=np.float64)
    if identifiable:
        w[is_case] = bw_safe[is_case] / g_ev[is_case]
        w[is_competing] = bw_safe[is_competing] / g_ev[is_competing]
        w[is_surv_full] = bw_safe[is_surv_full] / g_h
    return is_case.astype(np.int8), w, identifiable, raw_g_h


def ipcw_weights(
    event_time_days: NDArray[np.float64],
    event_type: NDArray[np.int8],
    horizon: float,
    *,
    base_weights: NDArray[np.float64] | None = None,
    min_g: float = 0.02,
) -> tuple[NDArray[np.int8], NDArray[np.float64]]:
    """Blanche et al. (2013) competing-risk IPCW indicator and weights at ``horizon``."""
    y, w, _, _ = _ipcw_weights_detailed(
        event_time_days, event_type, horizon, base_weights=base_weights, min_g=min_g
    )
    return y, w


def weighted_auroc_auprc(
    scores: NDArray[np.float64],
    y: NDArray[np.int8] | NDArray[np.float64],
    w: NDArray[np.float64],
) -> tuple[float, float]:
    """Exact tie-aware weighted AUROC and AUPRC in pure NumPy (NaN-safe)."""
    w_arr = np.asarray(w, dtype=np.float64)
    mask = np.isfinite(w_arr) & (w_arr > 0.0)
    s = np.asarray(scores, dtype=np.float64)[mask]
    yb = np.asarray(y, dtype=np.float64)[mask]
    wb = w_arr[mask]
    if s.size == 0 or not (np.all(np.isfinite(s)) and np.all(np.isfinite(yb))):
        return float("nan"), float("nan")
    tot_pos = float((wb * yb).sum())
    tot_neg = float((wb * (1.0 - yb)).sum())
    if tot_pos <= 0.0 or tot_neg <= 0.0:
        return float("nan"), float("nan")

    order = np.argsort(-s, kind="mergesort")
    s_s = s[order]
    wp = wb[order] * yb[order]
    wn = wb[order] * (1.0 - yb[order])

    cuts = np.r_[0, np.flatnonzero(s_s[1:] != s_s[:-1]) + 1, s_s.size]
    tp = np.cumsum(np.add.reduceat(wp, cuts[:-1]))
    fp = np.cumsum(np.add.reduceat(wn, cuts[:-1]))
    tpr = np.r_[0.0, tp / tot_pos]
    fpr = np.r_[0.0, fp / tot_neg]
    auroc = float(np.trapezoid(tpr, fpr))

    prec = tp / np.maximum(tp + fp, 1e-12)
    rec = tp / tot_pos
    rec_prev = np.r_[0.0, rec[:-1]]
    auprc = float(np.sum((rec - rec_prev) * prec))
    return auroc, auprc


def ipcw_metrics(
    scores: NDArray[np.float64],
    event_time_days: NDArray[np.float64],
    event_type: NDArray[np.int8],
    horizon: float,
    *,
    base_weights: NDArray[np.float64] | None = None,
    min_g: float = 0.02,
) -> dict[str, float]:
    """Compute Blanche et al. (2013) IPCW AUROC, AUPRC, Brier, and O/E ratio at ``horizon``."""
    s = np.asarray(scores, dtype=np.float64)
    y_ipcw, w_ipcw, identifiable, raw_g_h = _ipcw_weights_detailed(
        event_time_days, event_type, horizon, base_weights=base_weights, min_g=min_g
    )
    if not identifiable or s.size == 0 or not np.all(np.isfinite(s[w_ipcw > 0.0])):
        return {
            "auroc": float("nan"),
            "auprc": float("nan"),
            "brier": float("nan"),
            "ipcw_obs": float("nan"),
            "ipcw_exp": float("nan"),
            "ipcw_oe": float("nan"),
            "eff_weight_sum": 0.0,
            "censoring_g_h": raw_g_h,
        }
    auroc, auprc = weighted_auroc_auprc(s, y_ipcw, w_ipcw)
    w_sum = float(w_ipcw.sum())
    brier = float(np.sum(w_ipcw * (s - y_ipcw) ** 2) / w_sum) if w_sum > 0 else float("nan")
    obs = float(np.sum(w_ipcw * y_ipcw) / w_sum) if w_sum > 0 else float("nan")
    exp = float(np.sum(w_ipcw * s) / w_sum) if w_sum > 0 else float("nan")
    oe = float(obs / exp) if (exp > 1e-12 and np.isfinite(obs)) else float("nan")
    return {
        "auroc": auroc,
        "auprc": auprc,
        "brier": brier,
        "ipcw_obs": obs,
        "ipcw_exp": exp,
        "ipcw_oe": oe,
        "eff_weight_sum": w_sum,
        "censoring_g_h": raw_g_h,
    }


def apply_cif_hazard_recalibration(
    probs: NDArray[np.float64], log_hazard_shift: float, *, max_delta: float = 8.0
) -> NDArray[np.float64]:
    """Apply 1-parameter proportional-hazard CIF recalibration ``1 - (1 - p) ** exp(delta)``.

    Exact zeros remain ``0.0`` (matching ``fit_cif_hazard_recalibration``) and ordering is
    strictly monotone up to IEEE-754 float64 saturation near ``1.0``.
    """
    d_raw = float(log_hazard_shift)
    if not np.isfinite(d_raw):
        raise ValueError(f"log_hazard_shift must be finite, got {log_hazard_shift!r}")
    p_c = np.clip(np.asarray(probs, dtype=np.float64), 0.0, 1.0 - 1e-12)
    delta = float(np.clip(d_raw, -abs(max_delta), abs(max_delta)))
    scale = float(np.exp(delta))
    out = np.clip(-np.expm1(scale * np.log1p(-p_c)), 0.0, 1.0)
    return np.where(p_c <= 0.0, 0.0, out)


def fit_cif_hazard_recalibration(
    scores: NDArray[np.float64],
    event_time_days: NDArray[np.float64],
    event_type: NDArray[np.int8],
    horizon: float,
    *,
    base_weights: NDArray[np.float64] | None = None,
    min_g: float = 0.02,
    max_delta: float = 8.0,
) -> dict[str, float | bool]:
    """Fit 1-parameter IPCW calibration-in-the-large shift ``delta`` for scalar CIF probabilities.

    Solves ``E_IPCW[apply_cif_hazard_recalibration(p, delta)] == E_IPCW[Y(horizon)]`` by exact
    bisection on ``[-max_delta, +max_delta]`` using the exact same zero-preserving clipping as
    ``apply_cif_hazard_recalibration``. Returns ``fitted=False`` when scores are all zero/one or
    the target IPCW incidence is unattainable within ``[-max_delta, +max_delta]``.
    """
    s = np.asarray(scores, dtype=np.float64)
    et = np.asarray(event_time_days, dtype=np.float64)
    ev = np.asarray(event_type, dtype=np.int8)
    if s.ndim != 1 or s.shape != et.shape or s.shape != ev.shape:
        raise ValueError(
            f"scores, event_time_days, and event_type must be 1D with matching shapes, "
            f"got {s.shape}, {et.shape}, {ev.shape}"
        )
    y_ipcw, w_ipcw, identifiable, _ = _ipcw_weights_detailed(
        et, ev, horizon, base_weights=base_weights, min_g=min_g
    )
    w_sum = float(w_ipcw.sum())
    if (
        (not identifiable)
        or s.size == 0
        or w_sum <= 0.0
        or not np.all(np.isfinite(s[w_ipcw > 0.0]))
    ):
        return {"log_hazard_shift": 0.0, "hazard_scale": 1.0, "fitted": False}
    mask = w_ipcw > 0.0
    w_m = w_ipcw[mask] / w_sum
    obs = float(np.sum(w_m * y_ipcw[mask]))
    if not (0.0 < obs < 1.0):
        return {"log_hazard_shift": 0.0, "hazard_scale": 1.0, "fitted": False}
    p_m = np.clip(s[mask], 0.0, 1.0 - 1e-12)
    pos_mass = float(np.sum(w_m[p_m > 0.0]))
    if pos_mass <= 0.0:
        return {"log_hazard_shift": 0.0, "hazard_scale": 1.0, "fitted": False}

    lo = -abs(float(max_delta))
    hi = abs(float(max_delta))
    exp_lo = float(np.sum(w_m * apply_cif_hazard_recalibration(p_m, lo, max_delta=hi)))
    exp_hi = float(np.sum(w_m * apply_cif_hazard_recalibration(p_m, hi, max_delta=hi)))
    if obs >= pos_mass - 1e-12 or obs > exp_hi + 1e-12 or obs < exp_lo - 1e-12:
        # Target incidence lies outside the feasible range of positive-probability patients
        return {"log_hazard_shift": 0.0, "hazard_scale": 1.0, "fitted": False}

    for _ in range(60):
        mid = 0.5 * (lo + hi)
        exp_mid = float(
            np.sum(w_m * apply_cif_hazard_recalibration(p_m, mid, max_delta=abs(max_delta)))
        )
        if exp_mid < obs:
            lo = mid
        else:
            hi = mid
    delta = 0.5 * (lo + hi)
    return {
        "log_hazard_shift": float(delta),
        "hazard_scale": float(np.exp(delta)),
        "fitted": True,
    }


def bce_logloss(y: NDArray[np.int8] | NDArray[np.float64], p: NDArray[np.float64]) -> float:
    """Strictly proper binary cross-entropy log-loss (NaN-safe)."""
    y_f = np.asarray(y, dtype=np.float64)
    p_f = np.asarray(p, dtype=np.float64)
    if y_f.size == 0 or not (np.all(np.isfinite(y_f)) and np.all(np.isfinite(p_f))):
        return float("nan")
    p_c = np.clip(p_f, 1e-7, 1.0 - 1e-7)
    return float(-np.mean(y_f * np.log(p_c) + (1.0 - y_f) * np.log(1.0 - p_c)))


def calc_ece(
    y: NDArray[np.int8] | NDArray[np.float64],
    p: NDArray[np.float64],
    *,
    n_bins: int = 15,
) -> float:
    """Quantile-binned Expected Calibration Error (ECE, NaN-safe)."""
    y_f = np.asarray(y, dtype=np.float64)
    p_f = np.asarray(p, dtype=np.float64)
    if y_f.size == 0 or not (np.all(np.isfinite(p_f)) and np.all(np.isfinite(y_f))):
        return float("nan")
    edges = np.quantile(p_f, np.linspace(0.0, 1.0, n_bins + 1))
    edges[0], edges[-1] = -np.inf, np.inf
    ece = 0.0
    n = float(y_f.size)
    for b in range(n_bins):
        mask = (p_f > edges[b]) & (p_f <= edges[b + 1])
        if np.any(mask):
            ece += (float(mask.sum()) / n) * abs(float(y_f[mask].mean()) - float(p_f[mask].mean()))
    return float(ece)


def binary_metrics(
    y: NDArray[np.int8] | NDArray[np.float64],
    p: NDArray[np.float64],
) -> dict[str, float]:
    """Compute binary AUROC, AUPRC, Brier score, log-loss, and ECE."""
    y_f = np.asarray(y, dtype=np.float64)
    p_f = np.asarray(p, dtype=np.float64)
    if y_f.size == 0 or not (np.all(np.isfinite(y_f)) and np.all(np.isfinite(p_f))):
        return {
            "auroc": float("nan"),
            "auprc": float("nan"),
            "brier": float("nan"),
            "logloss": float("nan"),
            "ece": float("nan"),
        }
    auroc, auprc = weighted_auroc_auprc(p_f, y_f, np.ones_like(y_f))
    return {
        "auroc": auroc,
        "auprc": auprc,
        "brier": float(np.mean((p_f - y_f) ** 2)),
        "logloss": bce_logloss(y_f, p_f),
        "ece": calc_ece(y_f, p_f),
    }


def fit_platt(
    y_tu: NDArray[np.int8] | NDArray[np.float64],
    p_tu: NDArray[np.float64],
    p_ho: NDArray[np.float64],
    *,
    l2: float = 1e-4,
) -> tuple[NDArray[np.float64], dict[str, float]]:
    """Fit L2-regularized Platt scaling strictly on tuning logits and apply to held-out scores."""
    y_t = np.asarray(y_tu, dtype=np.float64)
    p_t_raw = np.asarray(p_tu, dtype=np.float64)
    p_h_raw = np.asarray(p_ho, dtype=np.float64)
    p_h = np.clip(p_h_raw, 1e-6, 1.0 - 1e-6)
    if (
        y_t.size == 0
        or not (np.all(np.isfinite(y_t)) and np.all(np.isfinite(p_t_raw)))
        or float(np.min(y_t)) == float(np.max(y_t))
    ):
        return p_h_raw.copy(), {"a": 1.0, "b": 0.0}

    p_t = np.clip(p_t_raw, 1e-6, 1.0 - 1e-6)
    z_t = np.log(p_t / (1.0 - p_t))
    z_h = np.log(p_h / (1.0 - p_h))

    def obj_and_grad(params: NDArray[np.float64]) -> tuple[float, NDArray[np.float64]]:
        a, b = float(params[0]), float(params[1])
        eta = a * z_t + b
        loss = float(np.mean(np.logaddexp(0.0, eta) - y_t * eta))
        loss += 0.5 * l2 * ((a - 1.0) ** 2 + b * b)
        diff = (expit(eta) - y_t) / float(y_t.size)
        ga = float(np.dot(diff, z_t) + l2 * (a - 1.0))
        gb = float(np.sum(diff) + l2 * b)
        return loss, np.array([ga, gb], dtype=np.float64)

    res = minimize(
        obj_and_grad,
        np.array([1.0, 0.0], dtype=np.float64),
        method="L-BFGS-B",
        jac=True,
        bounds=[(1e-3, 100.0), (-50.0, 50.0)],
    )
    if not res.success or not np.all(np.isfinite(res.x)):
        return p_h_raw.copy(), {"a": 1.0, "b": 0.0}
    a_hat, b_hat = float(res.x[0]), float(res.x[1])
    p_cal = np.asarray(expit(a_hat * z_h + b_hat), dtype=np.float64)
    return p_cal, {"a": a_hat, "b": b_hat}


def paired_patient_bootstrap(
    subject_ids: NDArray[np.int64],
    y: NDArray[np.int8] | NDArray[np.float64],
    p_model: NDArray[np.float64],
    p_ref: NDArray[np.float64],
    *,
    n_boot: int = 500,
    seed: int = 42,
) -> dict[str, float]:
    """Patient-clustered paired bootstrap for delta AUROC and delta AUPRC."""
    sids = np.asarray(subject_ids, dtype=np.int64)
    y_f = np.asarray(y, dtype=np.float64)
    pm = np.asarray(p_model, dtype=np.float64)
    pr = np.asarray(p_ref, dtype=np.float64)

    if sids.size == 0 or y_f.size == 0:
        return {
            "delta_auroc": float("nan"),
            "auroc_ci95_lo": float("nan"),
            "auroc_ci95_hi": float("nan"),
            "p_auroc": float("nan"),
            "delta_auprc": float("nan"),
            "auprc_ci95_lo": float("nan"),
            "auprc_ci95_hi": float("nan"),
        }

    ones = np.ones_like(y_f)
    m_roc, m_ap = weighted_auroc_auprc(pm, y_f, ones)
    r_roc, r_ap = weighted_auroc_auprc(pr, y_f, ones)
    d_roc_obs = m_roc - r_roc
    d_ap_obs = m_ap - r_ap

    _, inv = np.unique(sids, return_inverse=True)
    n_pat = int(np.max(inv)) + 1
    rng = np.random.default_rng(seed)
    d_rocs = np.empty(n_boot, dtype=np.float64)
    d_aps = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        pat_w = np.bincount(rng.integers(0, n_pat, size=n_pat), minlength=n_pat).astype(np.float64)
        w = pat_w[inv]
        mr, ma = weighted_auroc_auprc(pm, y_f, w)
        rr, ra = weighted_auroc_auprc(pr, y_f, w)
        d_rocs[b] = mr - rr
        d_aps[b] = ma - ra

    valid_r = d_rocs[np.isfinite(d_rocs)]
    valid_a = d_aps[np.isfinite(d_aps)]
    lo_r, hi_r = (
        np.quantile(valid_r, [0.025, 0.975]) if valid_r.size else (float("nan"), float("nan"))
    )
    lo_a, hi_a = (
        np.quantile(valid_a, [0.025, 0.975]) if valid_a.size else (float("nan"), float("nan"))
    )
    if valid_r.size:
        p_lo = (1.0 + float(np.sum(valid_r <= 0.0))) / float(valid_r.size + 1)
        p_hi = (1.0 + float(np.sum(valid_r >= 0.0))) / float(valid_r.size + 1)
        p_two = float(min(1.0, 2.0 * min(p_lo, p_hi)))
    else:
        p_two = float("nan")
    return {
        "delta_auroc": float(d_roc_obs),
        "auroc_ci95_lo": float(lo_r),
        "auroc_ci95_hi": float(hi_r),
        "p_auroc": p_two,
        "delta_auprc": float(d_ap_obs),
        "auprc_ci95_lo": float(lo_a),
        "auprc_ci95_hi": float(hi_a),
    }
