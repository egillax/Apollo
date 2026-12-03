"""Pure-NumPy ETHOS / MEICAR decile numeric binning and logarithmic time-interval kernels.

Implements tokenized EHR serialization (Renc et al., npj Digital Medicine 2024; MEDS_EIC_AR):
  - 10 decile numeric bin tokens ``Q1..Q10`` emitted immediately after numeric lab/vital codes
  - 14 logarithmic time-interval tokens ``DT_5m..DT_1y`` emitted between timestamps with
    ``dt_min >= 5.0`` (1 bucket token per sub-year gap, repeating ``DT_1y`` only for multi-year
    gaps) and invertible to exact minutes for Monte Carlo trajectory rollouts.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from apollo.core.specs import BOS_ID

# 14 canonical logarithmic time-interval buckets (minutes)
ETHOS_DT_BUCKETS_MIN: tuple[tuple[str, float], ...] = (
    ("DT_5m", 5.0),
    ("DT_15m", 15.0),
    ("DT_1h", 60.0),
    ("DT_2h", 120.0),
    ("DT_6h", 360.0),
    ("DT_12h", 720.0),
    ("DT_1d", 1440.0),
    ("DT_3d", 4320.0),
    ("DT_1w", 10080.0),
    ("DT_2w", 20160.0),
    ("DT_1m", 43200.0),
    ("DT_3m", 129600.0),
    ("DT_6m", 259200.0),
    ("DT_1y", 525600.0),
)
N_DECILE_BINS: int = 10


def quantile_to_decile_bin(num_q: float) -> int:
    """Map an empirical quantile ``num_q in [0, 1]`` to decile index ``0..9``."""
    return max(0, min(N_DECILE_BINS - 1, int(float(num_q) * N_DECILE_BINS)))


def dt_min_to_bucket_indices(dt_min: float, *, max_tokens: int = 3) -> list[int]:
    """Map a waiting time ``dt_min >= 5.0`` to ETHOS log-interval token indices.

    Emits a single bucket token for any gap ``<= 1 year`` (avoiding multi-token sequence bloat),
    repeating ``DT_1y`` (up to ``max_tokens``) only for multi-year quiet stretches.
    """
    rem = float(dt_min)
    if rem < ETHOS_DT_BUCKETS_MIN[0][1]:
        return []
    max_idx = len(ETHOS_DT_BUCKETS_MIN) - 1
    max_bucket_min = ETHOS_DT_BUCKETS_MIN[max_idx][1]
    if rem >= max_bucket_min:
        n_rep = min(max(1, int(max_tokens)), int(rem // max_bucket_min))
        return [max_idx] * n_rep
    chosen = 0
    for idx, (_, mins) in enumerate(ETHOS_DT_BUCKETS_MIN):
        if mins <= rem:
            chosen = idx
        else:
            break
    return [chosen]


@dataclass(frozen=True, slots=True)
class EthosTokenLayout:
    """Deterministic token ID layout for ETHOS/MEICAR decile and time-interval tokens."""

    base_vocab_size: int

    @property
    def decile_base(self) -> int:
        """Base token ID for ``Q1..Q10`` decile value tokens."""
        return self.base_vocab_size

    @property
    def dt_base(self) -> int:
        """Base token ID for ``DT_5m..DT_1y`` time-interval tokens."""
        return self.base_vocab_size + N_DECILE_BINS

    @property
    def sex_base(self) -> int:
        """Base token ID for ETHOS static sex tokens ``[SEX_M, SEX_F, SEX_U]``."""
        return self.dt_base + len(ETHOS_DT_BUCKETS_MIN)

    @property
    def age_base(self) -> int:
        """Base token ID for ETHOS 5-year age-bucket prefix tokens (21 bins: 0..100+)."""
        return self.sex_base + 3

    @property
    def total_vocab_size(self) -> int:
        """Total vocab size including base concepts, 10 deciles, 14 dt, 3 sex, and 21 age tokens."""
        return self.age_base + 21

    def sex_id(self, sex: int) -> int:
        """Return token ID for sex code (``0=F, 1=M, else=Unknown`` matching TimelineStore)."""
        if sex == 0:
            return self.sex_base
        if sex == 1:
            return self.sex_base + 1
        return self.sex_base + 2

    def age_id(self, age_yrs: float) -> int:
        """Return 5-year age bucket token ID in ``[0..20]``."""
        b = max(0, min(20, int(age_yrs // 5.0)))
        return self.age_base + b

    def decile_id(self, num_q: float) -> int:
        """Return token ID for a numeric quantile ``num_q in [0, 1]``."""
        return self.decile_base + quantile_to_decile_bin(num_q)

    def dt_id(self, bucket_idx: int) -> int:
        """Return token ID for time-interval bucket index ``0..13``."""
        return self.dt_base + int(bucket_idx)

    def token_id_to_dt_min(self, token_id: int) -> float:
        """Return duration in minutes if ``token_id`` is a ``DT_*`` token, else ``0.0``."""
        if self.dt_base <= token_id < self.sex_base:
            return ETHOS_DT_BUCKETS_MIN[token_id - self.dt_base][1]
        return 0.0

    def is_dt_token(self, token_id: int) -> bool:
        """Return True if ``token_id`` is a time-interval token."""
        return self.dt_base <= token_id < self.sex_base

    def is_decile_token(self, token_id: int) -> bool:
        """Return True if ``token_id`` is a numeric decile token."""
        return self.decile_base <= token_id < self.dt_base


def build_ethos_binned_sequence(
    *,
    codes: NDArray[np.int64],
    times_sec: NDArray[np.int64],
    num_q: NDArray[np.float32],
    layout: EthosTokenLayout,
    max_len: int = 2048,
    sex: int | None = None,
    birth_sec: int | None = None,
    fallback_age_yrs: float | None = None,
) -> tuple[NDArray[np.int64], NDArray[np.float32], NDArray[np.bool_]]:
    """Serialize events into ETHOS/MEICAR interleaved ``[CODE, Q_bin?, DT_*?]`` tokens.

    When ``birth_sec`` or ``sex`` is provided (Renc et al., npj Digital Medicine 2024), prepends
    static demographic prefix tokens ``[BOS, SEX, AGE]`` (marked ``is_prefix=True``).
    Guarantees boundary-safe truncation: never separates a ``(CODE, Q_bin)`` pair or starts a
    truncated sequence with an orphaned ``Q*`` decile token.
    """
    use_demo = (birth_sec is not None) or (sex is not None)
    n_ev = int(codes.size)

    def _prefix_tokens(first_t_sec: int | None) -> list[int]:
        if not use_demo:
            return [BOS_ID]
        if first_t_sec is not None and birth_sec is not None:
            age_y = max(0.0, min(120.0, (float(first_t_sec) - float(birth_sec)) / 31556952.0))
        elif fallback_age_yrs is not None:
            age_y = max(0.0, min(120.0, float(fallback_age_yrs)))
        else:
            age_y = 50.0
        return [BOS_ID, layout.sex_id(-1 if sex is None else int(sex)), layout.age_id(age_y)]

    if n_ev == 0:
        pref = _prefix_tokens(None)
        if len(pref) > int(max_len):
            pref = pref[: max(1, int(max_len))]
        return (
            np.asarray(pref, dtype=np.int64),
            np.zeros(len(pref), dtype=np.float32),
            np.ones(len(pref), dtype=bool),
        )

    toks: list[int] = []
    t_secs: list[int] = []
    prev_t: int | None = None
    for i in range(n_ev):
        cur_t = int(times_sec[i])
        if prev_t is not None:
            gap_min = max(0.0, float(cur_t - prev_t) / 60.0)
            for b_idx in dt_min_to_bucket_indices(gap_min):
                toks.append(layout.dt_id(b_idx))
                t_secs.append(cur_t)
        toks.append(int(codes[i]))
        t_secs.append(cur_t)
        q_i = float(num_q[i])
        if np.isfinite(q_i) and q_i >= 0.0:
            toks.append(layout.decile_id(q_i))
            t_secs.append(cur_t)
        prev_t = cur_t

    n_pref = 3 if use_demo else 1
    budget = max(1, int(max_len) - n_pref)
    if len(toks) > budget:
        toks = toks[-budget:]
        t_secs = t_secs[-budget:]
        # Never leave an orphaned decile Q* token at index 0 after prefix
        while toks and layout.is_decile_token(toks[0]):
            toks = toks[1:]
            t_secs = t_secs[1:]

    first_t = t_secs[0] if t_secs else int(times_sec[0])
    pref = _prefix_tokens(first_t)
    n_p = len(pref)
    full_toks = np.empty(len(toks) + n_p, dtype=np.int64)
    full_toks[:n_p] = np.asarray(pref, dtype=np.int64)
    if toks:
        full_toks[n_p:] = np.asarray(toks, dtype=np.int64)

    t_min = np.zeros(full_toks.size, dtype=np.float32)
    if t_secs:
        t_min[n_p:] = np.clip(
            (np.asarray(t_secs, dtype=np.float64) - float(first_t)) / 60.0, 0.0, 1e8
        )
    is_pref = np.zeros(full_toks.size, dtype=bool)
    is_pref[:n_p] = True
    return full_toks, t_min, is_pref
