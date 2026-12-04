"""Vectorized suffix-min lookahead survival target extraction kernel."""

from __future__ import annotations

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

    earliest = np.full((k_anc, n_targets), INF_SEC, dtype=np.int64)
    if fut_codes.size > 0:
        valid_t = (fut_times_sec > int(anc_t_sec[0])) & (fut_times_sec <= max_t_cens)
        if np.any(valid_t):
            ev_t_parts: list[NDArray[np.int64]] = []
            ev_id_parts: list[NDArray[np.int64]] = []

            cs = code_to_slot[fut_codes]
            mc = valid_t & (cs >= 0)
            if np.any(mc):
                ev_t_parts.append(fut_times_sec[mc])
                ev_id_parts.append(cs[mc].astype(np.int64))

            lb = lab_to_base_slot[fut_codes]
            has_lab = valid_t & (lb >= 0) & (fut_num_q >= 0.0)
            if np.any(has_lab):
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
                ev_b = np.searchsorted(anc_t_sec, ev_t, side="left") - 1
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
