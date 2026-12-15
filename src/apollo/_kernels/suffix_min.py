"""Vectorized suffix-min lookahead survival target extraction kernel."""

from __future__ import annotations

import math

import numpy as np
from numpy.typing import NDArray

from apollo.core.specs import INF_SEC, SEC_PER_DAY


def compute_suffix_min_targets(
    *,
    anc_t_sec: NDArray[np.int64],
    t_cens_sec: int | NDArray[np.int64],
    fut_codes: NDArray[np.int64],
    fut_times_sec: NDArray[np.int64],
    fut_num_q: NDArray[np.float32],
    fut_num_z: NDArray[np.float32],
    code_to_slot: NDArray[np.int32],
    lab_to_base_slot: NDArray[np.int32],
    n_targets: int,
    h_max_days: float,
    crit_z_thresh: float = 2.5,
    low_q_thresh: float = 0.10,
    high_q_thresh: float = 0.90,
    val_quintiles: bool = False,
    anc_cut_sec: NDArray[np.int64] | None = None,
) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
    """Compute exact death- and observation-period-censored earliest time-to-event per anchor.

    Uses ``np.float32(np.inf)`` as the exact IEEE-754 right-censored sentinel so long horizons
    (such as MOTOR's 3650-day / 10-year window) retain sub-second precision without float16 ULP
    rounding and can never collide with a finite sentinel value.

    Args:
        anc_t_sec: Strictly increasing anchor timestamps in epoch seconds, shape ``(K,)``.
        t_cens_sec: Either a single subject-level censoring timestamp ``min(obs_end, death_sec)``
            or a per-anchor array of shape ``(K,)`` (for multi-observation-period timelines).
        fut_codes: Future clinical code IDs ``(N_fut,)`` strictly after ``anc_t_sec[0]``.
        fut_times_sec: Future event timestamps ``(N_fut,)`` aligned with ``fut_codes``.
        fut_num_q: Future numeric quantile values ``(N_fut,)`` in ``[0, 1]`` or ``-1`` if absent.
        fut_num_z: Future robust z-scores ``(N_fut,)``.
        code_to_slot: Lookup array mapping ``code_id -> target_slot`` (``-1`` if unused).
        lab_to_base_slot: Lookup array mapping lab ``code_id -> base_slot`` for 4 nested tails
            ``[crit_low, low, high, crit_high]`` (``-1`` if unused).
        n_targets: Total number of survival targets ``M``.
        h_max_days: Maximum prediction horizon in days.
        crit_z_thresh: Robust z-score threshold for critical tails (default ``2.5``).
        low_q_thresh: Quantile threshold for low tail (default ``0.10``).
        high_q_thresh: Quantile threshold for high tail (default ``0.90``).
        val_quintiles: If True, bucket labs into 5 disjoint clinical value strata.
        anc_cut_sec: Optional strictly-after future cutoff timestamps ``(K,)`` (defaults to
            ``anc_t_sec``). Used with ``daily_anchors=True`` to exclude same-day repeats while
            measuring ``dt`` from ``anc_t_sec``.

    Returns:
        Tuple ``(c_days_f32, next_dt_f32)`` with shapes ``(K,)`` and ``(K, M)``.
        Uncensored events within ``min(t_cens_sec, h_max_days)`` carry ``next_dt_f32 <= c_days_f32``
        (bitwise safe in float32); right-censored entries carry ``np.float32(np.inf)``.
    """
    k_anc = int(anc_t_sec.size)
    if k_anc == 0 or n_targets == 0:
        return (
            np.zeros(0, dtype=np.float32),
            np.zeros((0, n_targets), dtype=np.float32),
        )

    if isinstance(t_cens_sec, np.ndarray):
        t_cens_arr = np.asarray(t_cens_sec, dtype=np.int64)
    else:
        t_cens_arr = np.full(k_anc, int(t_cens_sec), dtype=np.int64)

    c_days_f32 = np.clip(
        (t_cens_arr.astype(np.float64) - anc_t_sec.astype(np.float64)) / SEC_PER_DAY,
        1e-4,
        h_max_days,
    ).astype(np.float32)
    max_t_cens = int(np.max(t_cens_arr))

    cut_sec = anc_t_sec if anc_cut_sec is None else np.asarray(anc_cut_sec, dtype=np.int64)
    earliest = np.full((k_anc, n_targets), INF_SEC, dtype=np.int64)
    if fut_codes.size > 0:
        valid_t = (fut_times_sec > int(cut_sec[0])) & (fut_times_sec <= max_t_cens)
        if np.any(valid_t):
            ev_t_parts: list[NDArray[np.int64]] = []
            ev_id_parts: list[NDArray[np.int64]] = []

            cs_ok = (fut_codes >= 0) & (fut_codes < code_to_slot.size)
            cs = np.where(cs_ok, code_to_slot[np.clip(fut_codes, 0, code_to_slot.size - 1)], -1)
            mc = valid_t & (cs >= 0)
            if np.any(mc):
                ev_t_parts.append(fut_times_sec[mc])
                ev_id_parts.append(cs[mc].astype(np.int64))

            lb_ok = (fut_codes >= 0) & (fut_codes < lab_to_base_slot.size)
            lb = np.where(
                lb_ok, lab_to_base_slot[np.clip(fut_codes, 0, lab_to_base_slot.size - 1)], -1
            )
            has_lab = valid_t & (lb >= 0) & (fut_num_q >= 0.0)
            if np.any(has_lab):
                if val_quintiles:
                    # Single-pass 5 strictly disjoint clinical value strata:
                    # [0,0.10)->0 (crit low), [0.10,0.25)->1 (low), [0.25,0.75)->2 (normal),
                    # [0.75,0.90)->3 (high), [0.90,1.0]->4 (crit high)
                    fq_l = fut_num_q[has_lab]
                    q_bin = (
                        (fq_l >= 0.10).astype(np.int64)
                        + (fq_l >= 0.25).astype(np.int64)
                        + (fq_l >= 0.75).astype(np.int64)
                        + (fq_l >= 0.90).astype(np.int64)
                    )
                    ev_t_parts.append(fut_times_sec[has_lab])
                    ev_id_parts.append(lb[has_lab].astype(np.int64) + q_bin)
                else:
                    for offset, cond in (
                        (0, fut_num_z <= -crit_z_thresh),
                        (1, fut_num_q <= low_q_thresh),
                        (2, fut_num_q >= high_q_thresh),
                        (3, fut_num_z >= crit_z_thresh),
                    ):
                        ml = has_lab & cond
                        if np.any(ml):
                            ev_t_parts.append(fut_times_sec[ml])
                            ev_id_parts.append(lb[ml].astype(np.int64) + offset)

            if ev_t_parts:
                ev_t = np.concatenate(ev_t_parts) if len(ev_t_parts) > 1 else ev_t_parts[0]
                ev_tid = np.concatenate(ev_id_parts) if len(ev_id_parts) > 1 else ev_id_parts[0]
                ev_b = np.searchsorted(cut_sec, ev_t, side="left") - 1
                ok_b = (ev_b >= 0) & (ev_b < k_anc)
                if np.any(ok_b):
                    np.minimum.at(earliest, (ev_b[ok_b], ev_tid[ok_b]), ev_t[ok_b])
                    earliest = np.minimum.accumulate(earliest[::-1], axis=0)[::-1]

    has_fut = (earliest < INF_SEC) & (earliest <= t_cens_arr[:, None])
    dt_f64 = np.where(
        has_fut,
        (earliest.astype(np.float64) - anc_t_sec[:, None].astype(np.float64)) / SEC_PER_DAY,
        np.inf,
    )
    within = has_fut & (dt_f64 <= h_max_days)
    # Bitwise-safe float32 clamp guarantees events occurring exactly at t_cens stay uncensored.
    dt_obs_f32 = np.maximum(
        np.minimum(
            np.clip(np.where(within, dt_f64, 0.0), 0.0, h_max_days).astype(np.float32),
            c_days_f32[:, None],
        ),
        np.float32(1e-4),
    )
    next_dt_f32 = np.where(within, dt_obs_f32, np.float32(np.inf)).astype(np.float32)
    return c_days_f32, next_dt_f32


def compute_open_vocab_tail_targets(
    *,
    anc_t_sec: NDArray[np.int64],
    t_cens_sec: int | NDArray[np.int64],
    c_days_f32: NDArray[np.float32],
    fut_codes: NDArray[np.int64],
    fut_times_sec: NDArray[np.int64],
    open_vocab_mask: NDArray[np.bool_],
    h_max_days: float,
    max_tail_pos: int = 8,
    rng: np.random.Generator | None = None,
    return_inv_prob: bool = False,
) -> (
    tuple[NDArray[np.int64], NDArray[np.float32]]
    | tuple[NDArray[np.int64], NDArray[np.float32], NDArray[np.float32]]
):
    """Extract unbiased uniform-reservoir per-anchor open-vocab tail positives.

    For each anchor ``a``, finds ALL distinct future tail codes (``open_vocab_mask[code]``)
    occurring strictly after ``anc_t_sec[a]`` and within ``min(t_cens_sec[a], anc_t_sec[a] +
    h_max_days)``, keeping each code's earliest first-hit time. If ``N_dist > max_tail_pos``,
    draws a uniform sample without replacement of size ``max_tail_pos`` with exact inverse
    inclusion probability ``inv_p = N_dist / max_tail_pos`` (else ``1.0``).
    """
    k_anc = int(anc_t_sec.size)
    p_max = int(max_tail_pos)
    tail_codes = np.zeros((k_anc, p_max), dtype=np.int64)
    tail_dt = np.full((k_anc, p_max), np.inf, dtype=np.float32)
    tail_inv_p = np.ones(k_anc, dtype=np.float32)
    if k_anc == 0 or p_max <= 0 or fut_codes.size == 0:
        return (tail_codes, tail_dt, tail_inv_p) if return_inv_prob else (tail_codes, tail_dt)

    t_cens_arr = (
        np.asarray(t_cens_sec, dtype=np.int64)
        if isinstance(t_cens_sec, np.ndarray)
        else np.full(k_anc, int(t_cens_sec), dtype=np.int64)
    )
    max_t_cens = int(np.max(t_cens_arr))
    in_bounds = (fut_codes >= 0) & (fut_codes < open_vocab_mask.size)
    safe_c = np.where(in_bounds, fut_codes, 0)
    mt = (
        in_bounds
        & open_vocab_mask[safe_c]
        & (fut_times_sec > int(anc_t_sec[0]))
        & (fut_times_sec <= max_t_cens)
    )
    if not np.any(mt):
        return (tail_codes, tail_dt, tail_inv_p) if return_inv_prob else (tail_codes, tail_dt)

    tc_f = fut_codes[mt]
    tt_f = fut_times_sec[mt]
    # Keep sorted by timestamp so first index returned by np.unique is the earliest hit.
    if tt_f.size > 1 and np.any(tt_f[1:] < tt_f[:-1]):
        order = np.argsort(tt_f, kind="mergesort")
        tc_f = tc_f[order]
        tt_f = tt_f[order]

    finite_h = math.isfinite(h_max_days)
    h_max_sec = math.ceil(h_max_days * SEC_PER_DAY) if finite_h else INF_SEC
    for a_i in range(k_anc):
        ta = int(anc_t_sec[a_i])
        t_lim = min(int(t_cens_arr[a_i]), ta + h_max_sec) if finite_h else int(t_cens_arr[a_i])
        if t_lim <= ta:
            continue
        lo = int(np.searchsorted(tt_f, ta, side="right"))
        hi = int(np.searchsorted(tt_f, t_lim, side="right"))
        if hi <= lo:
            continue
        sub_c = tc_f[lo:hi]
        u_codes, first_idx = np.unique(sub_c, return_index=True)
        n_dist = int(u_codes.size)
        if n_dist == 0:
            continue
        if n_dist > p_max:
            local_rng = (
                rng
                if rng is not None
                else np.random.default_rng((ta ^ (n_dist * 2_654_435_761)) & 0x7FFFFFFF)
            )
            pick = local_rng.choice(n_dist, size=p_max, replace=False)
            u_codes = u_codes[pick]
            first_idx = first_idx[pick]
            tail_inv_p[a_i] = np.float32(float(n_dist) / float(p_max))
        k_take = int(u_codes.size)
        c_cap = float(c_days_f32[a_i])
        dts = np.clip((tt_f[lo + first_idx] - ta).astype(np.float64) / SEC_PER_DAY, 1e-4, c_cap)
        tail_codes[a_i, :k_take] = u_codes
        tail_dt[a_i, :k_take] = dts.astype(np.float32)
    return (tail_codes, tail_dt, tail_inv_p) if return_inv_prob else (tail_codes, tail_dt)
