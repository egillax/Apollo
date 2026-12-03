"""Pure-NumPy CEHR-GPT visit serialization and Artificial Time Token ([ATT]) kernels.

Implements exact CEHR-GPT (Pang et al., 2024; ``cehrgpt/gpt_utils.py``) visit structure with
strict temporal causality:
  - Demographic prefix: ``[SEX]``, ``[AGE(chunk_start)]``
  - Visit envelope: ``[VS]``, ``[VISIT_TYPE]``, chronological visit events, optional inpatient
    duration ``i-D<k>`` emitted at visit **end** immediately before ``[VE]`` (omitted along with
    ``[VE]`` for visits still ongoing at ``pred_sec`` so future length-of-stay never leaks)
  - Inter-visit artificial time tokens ``[ATT]`` with bijective compact/fine day mapping.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import NDArray

from apollo.core.errors import SpecError
from apollo.core.specs import SEC_PER_DAY

# Compact CEHR-GPT ATT palette (27 reachable tokens: D0..D6, W1..W3, M1..M11, Y1..Y5, LT)
COMPACT_ATT_TOKENS: tuple[str, ...] = (
    *(f"D{d}" for d in range(7)),
    *(f"W{w}" for w in range(1, 4)),
    *(f"M{m}" for m in range(1, 12)),
    *(f"Y{y}" for y in range(1, 6)),
    "LT",
)
FINE_ATT_TOKENS: tuple[str, ...] = (*(f"D{d}" for d in range(1081)), "LT")
INPATIENT_SPAN_TOKENS: tuple[str, ...] = (*(f"i-D{d}" for d in range(1, 31)), "i-LT")
VISIT_TYPE_SLOTS: int = 8  # Reserve 8 compact visit-type buckets (OP, IP, ER, etc.)
SEX_SLOTS: int = 3  # F, M, UNK
AGE_BIN_SLOTS: int = 21  # 5-year age bins 0..100+


def days_to_att_token(
    delta_days: float, *, granularity: Literal["compact", "fine"] = "compact"
) -> str:
    """Map a non-negative inter-visit day gap to an exact CEHR-GPT ``[ATT]`` token."""
    d = max(0, round(float(delta_days)))
    if granularity == "fine":
        return f"D{d}" if d <= 1080 else "LT"
    if d <= 6:
        return f"D{d}"
    if d <= 27:
        return f"W{d // 7}"
    if d < 365:
        m = max(1, min(11, d // 30))
        return f"M{m}"
    if d < 365 * 6:
        y = max(1, min(5, d // 365))
        return f"Y{y}"
    return "LT"


def att_token_to_days(token: str) -> int:
    """Invert a CEHR-GPT ``[ATT]`` or inpatient span token to days (consistent with encoder)."""
    tok = token.strip()
    if tok == "LT":
        return 365 * 6
    if tok == "i-LT":
        return 31
    if tok.startswith("i-D") and tok[3:].isdigit():
        return int(tok[3:])
    if tok.startswith("D") and tok[1:].isdigit():
        return int(tok[1:])
    if tok.startswith("W") and tok[1:].isdigit():
        return int(tok[1:]) * 7
    if tok.startswith("M") and tok[1:].isdigit():
        return int(tok[1:]) * 30
    if tok.startswith("Y") and tok[1:].isdigit():
        return int(tok[1:]) * 365
    raise SpecError(f"Unrecognized CEHR-GPT ATT token: {token!r}")


@dataclass(frozen=True, slots=True)
class CehrGptTokenLayout:
    """Deterministic offset layout appending CEHR-GPT structural tokens above base vocab."""

    base_vocab_size: int
    granularity: Literal["compact", "fine"] = "compact"

    @property
    def att_tokens(self) -> tuple[str, ...]:
        """Ordered tuple of ATT token names for this granularity."""
        return COMPACT_ATT_TOKENS if self.granularity == "compact" else FINE_ATT_TOKENS

    @property
    def vs_id(self) -> int:
        """Token ID for ``[VS]`` (Visit Start)."""
        return self.base_vocab_size

    @property
    def ve_id(self) -> int:
        """Token ID for ``[VE]`` (Visit End)."""
        return self.base_vocab_size + 1

    @property
    def end_id(self) -> int:
        """Token ID for ``[END]``."""
        return self.base_vocab_size + 2

    @property
    def sex_base(self) -> int:
        """Base token ID for sex prefix tokens."""
        return self.base_vocab_size + 3

    @property
    def age_base(self) -> int:
        """Base token ID for 5-year age prefix tokens."""
        return self.sex_base + SEX_SLOTS

    @property
    def visit_type_base(self) -> int:
        """Base token ID for visit-type tokens."""
        return self.age_base + AGE_BIN_SLOTS

    @property
    def inpatient_span_base(self) -> int:
        """Base token ID for inpatient duration tokens ``i-D1..i-D30, i-LT``."""
        return self.visit_type_base + VISIT_TYPE_SLOTS

    @property
    def att_base(self) -> int:
        """Base token ID for inter-visit ``[ATT]`` tokens."""
        return self.inpatient_span_base + len(INPATIENT_SPAN_TOKENS)

    @property
    def total_vocab_size(self) -> int:
        """Total vocabulary size including base clinical codes and CEHR-GPT structural tokens."""
        return self.att_base + len(self.att_tokens)

    def att_id(self, delta_days: float) -> int:
        """Return token ID for an inter-visit ``delta_days`` gap."""
        tok = days_to_att_token(delta_days, granularity=self.granularity)
        idx = self.att_tokens.index(tok)
        return self.att_base + idx

    def is_att_id(self, token_id: int) -> bool:
        """Return True if ``token_id`` is an inter-visit ATT or inpatient span token."""
        return self.inpatient_span_base <= token_id < self.total_vocab_size

    def token_id_to_days(self, token_id: int) -> float:
        """Return elapsed days for an ATT/inpatient-span token ID, else ``0.0``."""
        if self.inpatient_span_base <= token_id < self.att_base:
            return float(
                att_token_to_days(INPATIENT_SPAN_TOKENS[token_id - self.inpatient_span_base])
            )
        if self.att_base <= token_id < self.total_vocab_size:
            return float(att_token_to_days(self.att_tokens[token_id - self.att_base]))
        return 0.0

    def visit_type_id(self, raw_visit_type: int) -> int:
        """Map raw store visit-type index into a bounded visit-type token ID."""
        slot = max(0, int(raw_visit_type)) % VISIT_TYPE_SLOTS
        return self.visit_type_base + slot

    def sex_id(self, sex: int) -> int:
        """Map store sex encoding (0=F, 1=M, -1=UNK) to its prefix token ID."""
        slot = 0 if sex == 0 else (1 if sex == 1 else 2)
        return self.sex_base + slot

    def age_id(self, age_yrs: float) -> int:
        """Map age in years to a 5-year age prefix token ID."""
        slot = max(0, min(AGE_BIN_SLOTS - 1, int(max(0.0, age_yrs) // 5.0)))
        return self.age_base + slot

    def inpatient_span_id(self, span_days: float) -> int:
        """Return ``i-D1..i-D30`` or ``i-LT`` token ID for multi-day visits."""
        d = max(1, round(float(span_days)))
        if d <= 30:
            return self.inpatient_span_base + (d - 1)
        return self.inpatient_span_base + len(INPATIENT_SPAN_TOKENS) - 1


def _serialize_visits_body(
    *,
    codes: NDArray[np.int64],
    times_sec: NDArray[np.int64],
    layout: CehrGptTokenLayout,
    visit_ids: NDArray[np.int32] | None = None,
    visit_types: NDArray[np.int16] | None = None,
    visit_spans_sec: NDArray[np.int64] | None = None,
    pred_sec: int | None = None,
    append_end: bool = False,
) -> tuple[list[int], list[int], list[int]]:
    """Serialize visits into ``(body_toks, body_t_sec, visit_start_offsets)`` causally."""
    n_ev = int(codes.size)
    # Group contiguous events into visits (explicit visit_id when >= 0, else calendar day)
    # Tuple: (start_idx, end_idx, visit_type, span_days, visit_end_sec, is_ongoing)
    groups: list[tuple[int, int, int, float, int, bool]] = []
    i = 0
    while i < n_ev:
        j = i + 1
        vid = int(visit_ids[i]) if visit_ids is not None else -1
        day_i = int(times_sec[i] // 86400)
        if vid >= 0 and visit_ids is not None:
            while j < n_ev and int(visit_ids[j]) == vid:
                j += 1
            vtype = (
                int(visit_types[vid]) if (visit_types is not None and vid < visit_types.size) else 0
            )
            ev_last_sec = int(times_sec[j - 1])
            is_ongoing = False
            if visit_spans_sec is not None and vid < visit_spans_sec.shape[0]:
                if visit_spans_sec.ndim == 2 and visit_spans_sec.shape[1] >= 2:
                    v_st = int(visit_spans_sec[vid, 0])
                    v_ed = int(visit_spans_sec[vid, 1])
                    if pred_sec is not None and v_ed > pred_sec:
                        # Ongoing visit at prediction_time: NEVER leak future discharge/LOS!
                        is_ongoing = True
                        v_ed_eff = max(ev_last_sec, int(pred_sec))
                        span_s = 0.0
                    else:
                        v_ed_eff = max(ev_last_sec, v_ed)
                        span_s = float(max(0, v_ed - v_st))
                else:
                    raw_span = float(max(0, int(visit_spans_sec[vid])))
                    v_ed_est = int(times_sec[i]) + round(raw_span)
                    if pred_sec is not None and v_ed_est > pred_sec:
                        is_ongoing = True
                        v_ed_eff = max(ev_last_sec, int(pred_sec))
                        span_s = 0.0
                    else:
                        v_ed_eff = max(ev_last_sec, v_ed_est)
                        span_s = raw_span
            else:
                v_ed_eff = ev_last_sec
                span_s = float(max(0, ev_last_sec - int(times_sec[i])))
            groups.append((i, j, vtype, max(0.0, span_s / SEC_PER_DAY), v_ed_eff, is_ongoing))
        else:
            while (
                j < n_ev
                and (int(times_sec[j] // 86400) == day_i)
                and (visit_ids is None or int(visit_ids[j]) < 0)
            ):
                j += 1
            ev_last_sec = int(times_sec[j - 1])
            span_d = float(max(0, ev_last_sec - int(times_sec[i]))) / SEC_PER_DAY
            groups.append((i, j, 0, span_d, ev_last_sec, False))
        i = j

    body_toks: list[int] = []
    body_t_sec: list[int] = []
    vs_offsets: list[int] = []
    prev_visit_end_sec: int | None = None

    for st_i, ed_i, vtype, span_days, v_end_eff, is_ongoing in groups:
        v_start_sec = int(times_sec[st_i])
        if prev_visit_end_sec is not None:
            gap_days = max(0.0, float(v_start_sec - prev_visit_end_sec) / SEC_PER_DAY)
            body_toks.append(layout.att_id(gap_days))
            body_t_sec.append(v_start_sec)

        vs_offsets.append(len(body_toks))
        body_toks.append(layout.vs_id)
        body_t_sec.append(v_start_sec)
        body_toks.append(layout.visit_type_id(vtype))
        body_t_sec.append(v_start_sec)

        for k in range(st_i, ed_i):
            body_toks.append(int(codes[k]))
            body_t_sec.append(int(times_sec[k]))

        if not is_ongoing:
            # Emit inpatient duration i-D<k> at visit END immediately before [VE] so future LOS
            # never leaks to intra-visit tokens and never leaks for ongoing visits at pred_sec.
            if span_days >= 1.0:
                body_toks.append(layout.inpatient_span_id(span_days))
                body_t_sec.append(v_end_eff)
            body_toks.append(layout.ve_id)
            body_t_sec.append(v_end_eff)
        prev_visit_end_sec = v_end_eff

    if append_end and body_toks:
        body_toks.append(layout.end_id)
        body_t_sec.append(body_t_sec[-1])

    return body_toks, body_t_sec, vs_offsets


def _wrap_cehrgpt_window(
    body_toks: list[int],
    body_t_sec: list[int],
    *,
    birth_sec: int,
    sex: int,
    layout: CehrGptTokenLayout,
    fallback_age_yrs: float = 0.0,
) -> tuple[NDArray[np.int64], NDArray[np.float32], NDArray[np.bool_]]:
    t0 = body_t_sec[0] if body_t_sec else None
    win_age = (
        max(0.0, min(120.0, (float(t0) - float(birth_sec)) / 31556952.0))
        if t0 is not None
        else max(0.0, min(120.0, float(fallback_age_yrs)))
    )
    prefix_toks = [layout.sex_id(sex), layout.age_id(win_age)]
    full_toks = np.asarray(prefix_toks + body_toks, dtype=np.int64)
    t_min = np.zeros(full_toks.size, dtype=np.float32)
    if body_t_sec:
        t0_f = float(body_t_sec[0])
        t_min[2:] = np.clip((np.asarray(body_t_sec, dtype=np.float64) - t0_f) / 60.0, 0.0, 1e8)
    is_pref = np.zeros(full_toks.size, dtype=bool)
    is_pref[:2] = True
    return full_toks, t_min, is_pref


def build_cehrgpt_visit_sequence(
    *,
    codes: NDArray[np.int64],
    times_sec: NDArray[np.int64],
    birth_sec: int,
    sex: int,
    layout: CehrGptTokenLayout,
    visit_ids: NDArray[np.int32] | None = None,
    visit_types: NDArray[np.int16] | None = None,
    visit_spans_sec: NDArray[np.int64] | None = None,
    max_len: int = 2048,
    pred_sec: int | None = None,
    fallback_age_yrs: float | None = None,
    append_end: bool = False,
) -> tuple[NDArray[np.int64], NDArray[np.float32], NDArray[np.bool_]]:
    """Serialize a patient's chronological events into CEHR-GPT visit + ``[ATT]`` token sequence.

    Strictly causal:
      - When ``pred_sec`` is supplied (downstream inference), visits whose ``visit_end_sec``
        exceeds ``pred_sec`` are treated as ongoing: both ``i-D*`` and ``[VE]`` are omitted.
      - When truncating to ``max_len``, aligns the cut to the earliest ``[VS]`` visit boundary
        that fits and recomputes the ``[AGE]`` prefix token at the truncated window start.
    """
    n_ev = int(codes.size)
    if n_ev == 0:
        age0 = float(fallback_age_yrs) if fallback_age_yrs is not None else 0.0
        tok = np.array([layout.sex_id(sex), layout.age_id(age0)], dtype=np.int64)
        return tok, np.zeros(2, dtype=np.float32), np.array([True, True], dtype=bool)

    body_toks, body_t_sec, vs_offsets = _serialize_visits_body(
        codes=codes,
        times_sec=times_sec,
        layout=layout,
        visit_ids=visit_ids,
        visit_types=visit_types,
        visit_spans_sec=visit_spans_sec,
        pred_sec=pred_sec,
        append_end=append_end,
    )

    budget = max(1, int(max_len) - 2)
    if len(body_toks) > budget:
        min_start = len(body_toks) - budget
        # Align truncation to the earliest [VS] visit boundary >= min_start if one fits
        cut = min_start
        for off in vs_offsets:
            if off >= min_start:
                cut = off
                break
        body_toks = body_toks[cut:]
        body_t_sec = body_t_sec[cut:]

    return _wrap_cehrgpt_window(
        body_toks,
        body_t_sec,
        birth_sec=birth_sec,
        sex=sex,
        layout=layout,
        fallback_age_yrs=float(fallback_age_yrs or 0.0),
    )
