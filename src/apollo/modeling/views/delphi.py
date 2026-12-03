"""Delphi-2M continuous age-in-days views with Poisson/gap ``no-event`` padding tokens."""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray
from torch.utils.data import Dataset

from apollo.core.specs import BOS_ID, SEC_PER_DAY
from apollo.data.cohorts import SplitCohort
from apollo.data.store import TimelineStore
from apollo.modeling.views.continuous import _vectorized_chunk_bounds


def build_delphi_sequence(
    *,
    codes: NDArray[np.int64],
    times_sec: NDArray[np.int64],
    birth_sec: int,
    no_event_token_id: int,
    no_event_gap_days: float = 1826.25,
    max_len: int = 2048,
    max_pad_tokens: int | None = None,
    fallback_age_yrs: float | None = None,
    rng: np.random.Generator | None = None,
) -> tuple[NDArray[np.int64], NDArray[np.float32], NDArray[np.bool_]]:
    """Build Delphi-2M ``(token_ids, age_days, is_prefix)`` with ``no-event`` padding.

    When ``rng`` is provided (pretraining), samples Poisson ``no-event`` tokens at rate
    ``1 / no_event_gap_days`` matching upstream ``Delphi/utils.py``; when ``rng is None``
    (deterministic evaluation/inference), inserts ``no-event`` tokens deterministically across
    quiet intervals longer than ``no_event_gap_days``.

    When ``max_pad_tokens`` is provided, caps total inserted ``no-event`` tokens so
    ``len(full_toks) <= min(max_len, 1 + n_ev + max_pad_tokens)`` holds as an exact invariant.
    """
    n_ev = int(codes.size)
    if n_ev == 0:
        a0 = float(fallback_age_yrs) * 365.25 if fallback_age_yrs is not None else 0.0
        return (
            np.array([BOS_ID], dtype=np.int64),
            np.array([max(0.0, a0)], dtype=np.float32),
            np.array([True], dtype=bool),
        )

    gap_d = max(1.0, float(no_event_gap_days))
    ages = np.clip(
        (times_sec.astype(np.float64) - float(birth_sec)) / SEC_PER_DAY, 0.0, 120.0 * 365.25
    )

    budget = max(1, int(max_len) - 1)
    # Cap total inserted no-event tokens so clinical codes are never evicted AND exact_lens holds
    eff_max_pad = max(0, budget - n_ev)
    if max_pad_tokens is not None:
        eff_max_pad = min(eff_max_pad, max(0, int(max_pad_tokens)))

    toks: list[int] = []
    age_out: list[float] = []
    prev_age: float | None = None
    pad_used = 0
    for i in range(n_ev):
        cur_a = float(ages[i])
        if prev_age is not None and pad_used < eff_max_pad:
            span = cur_a - prev_age
            if rng is not None and span > 0.0:
                # Poisson process at rate 1/gap_d (upstream Delphi/utils.py)
                n_ins = min(
                    16,
                    eff_max_pad - pad_used,
                    int(rng.poisson(min(16.0, span / gap_d))),
                )
                if n_ins > 0:
                    ins_ages = np.sort(rng.uniform(prev_age, cur_a, size=n_ins))
                    for ia in ins_ages.tolist():
                        toks.append(int(no_event_token_id))
                        age_out.append(float(ia))
                    pad_used += n_ins
            elif rng is None and span > gap_d:
                cursor = prev_age + gap_d
                inserted = 0
                while cursor < cur_a and inserted < 16 and pad_used < eff_max_pad:
                    toks.append(int(no_event_token_id))
                    age_out.append(cursor)
                    cursor += gap_d
                    inserted += 1
                    pad_used += 1
        toks.append(int(codes[i]))
        age_out.append(cur_a)
        prev_age = cur_a

    if len(toks) > budget:
        toks = toks[-budget:]
        age_out = age_out[-budget:]

    full_toks = np.empty(len(toks) + 1, dtype=np.int64)
    full_toks[0] = BOS_ID
    full_toks[1:] = np.asarray(toks, dtype=np.int64)

    full_age = np.empty(len(toks) + 1, dtype=np.float32)
    full_age[0] = age_out[0] if age_out else 0.0
    full_age[1:] = np.asarray(age_out, dtype=np.float32)

    is_pref = np.zeros(full_toks.size, dtype=bool)
    is_pref[0] = True
    return full_toks, full_age, is_pref


def _pack_delphi_item(
    toks: NDArray[np.int64],
    age_days: NDArray[np.float32],
    is_pref: NDArray[np.bool_],
    *,
    row_index: int,
    pred_gap_min: float = 0.0,
    pred_age_yrs: float | None = None,
) -> dict[str, Any]:
    ln = int(toks.size)
    t_min = np.clip((age_days - age_days[0]) * 1440.0, 0.0, 1e8).astype(np.float32)
    dt_min = np.zeros(ln, dtype=np.float32)
    if ln > 1:
        dt_min[1:] = np.maximum(0.0, t_min[1:] - t_min[:-1]).astype(np.float32)
    age_yrs = (age_days / 365.25).astype(np.float32)
    return {
        "code": toks,
        "num_q": np.zeros(ln, dtype=np.float32),
        "num_z": np.zeros(ln, dtype=np.float32),
        "has_num": np.zeros(ln, dtype=np.float32),
        "age_yrs": age_yrs,
        "age_days": age_days,
        "dt_min": dt_min,
        "time_min": t_min,
        "ts_pos_id": np.arange(ln, dtype=np.int64),
        "is_prefix": is_pref,
        "patient_feats": np.zeros(5, dtype=np.float32),
        "row_index": int(row_index),
        "pred_gap_min": float(pred_gap_min),
        "pred_age_yrs": float(age_yrs[-1]) if pred_age_yrs is None else float(pred_age_yrs),
    }


class DelphiPretrainDataset(Dataset[dict[str, Any]]):
    """Delphi-2M full-timeline chunked pretraining dataset (O(N) vectorized init)."""

    def __init__(
        self,
        store: TimelineStore,
        *,
        max_seq_len: int = 2048,
        no_event_gap_days: float = 1826.25,
        base_vocab_size: int | None = None,
        code_remap: NDArray[np.int32] | None = None,
        seed: int = 1,
        poisson_no_event: bool = True,
    ) -> None:
        self.store = store
        self.max_seq_len = int(max_seq_len)
        self.no_event_gap_days = float(no_event_gap_days)
        self.no_event_token_id = int(base_vocab_size or store.vocab_size)
        self.code_remap = code_remap
        self.seed = int(seed)
        self.poisson_no_event = bool(poisson_no_event)
        self.epoch = 0

        ev_budget = max(2, (self.max_seq_len - 1) // 2)
        self.chunk_subj, self.chunk_st, self.chunk_end, _ = _vectorized_chunk_bounds(
            store.offsets, ev_budget, min_events=2
        )
        raw_ev_lens = self.chunk_end - self.chunk_st
        # Vectorized span-aware upper bound on inserted no-event tokens so
        # len(toks) <= exact_lens[i] holds with 100% certainty under strict_no_drop=True.
        gap_d = max(1.0, self.no_event_gap_days)
        n_chunks = int(self.chunk_subj.size)
        if n_chunks > 0:
            s_abs = store.offsets[self.chunk_subj] + self.chunk_st
            e_abs = np.minimum(
                store.offsets[self.chunk_subj + 1], store.offsets[self.chunk_subj] + self.chunk_end
            )
            t_start = np.asarray(store.times_sec[s_abs], dtype=np.float64)
            t_end = np.asarray(store.times_sec[np.maximum(s_abs, e_abs - 1)], dtype=np.float64)
            span_days = np.maximum(0.0, (t_end - t_start) / SEC_PER_DAY)
            room = np.maximum(0, self.max_seq_len - 1 - raw_ev_lens)
            # Deterministic needs <= ceil(span/gap_d); Poisson adds generous 2x + 16 headroom
            # capped at 16 * (n_ev - 1) so no chunk ever overflows exact_lens.
            pad_cap = np.minimum(
                room,
                np.minimum(
                    16 * np.maximum(0, raw_ev_lens - 1),
                    np.maximum(raw_ev_lens, np.ceil(2.0 * span_days / gap_d).astype(np.int64) + 16),
                ),
            )
        else:
            pad_cap = np.zeros(0, dtype=np.int64)
        self._max_pad = pad_cap.astype(np.int64)
        self.exact_lens = np.minimum(self.max_seq_len, raw_ev_lens + 1 + self._max_pad).astype(
            np.int64
        )

    def set_epoch(self, epoch: int) -> None:
        """Advance epoch RNG seed for stochastic Poisson ``no-event`` sampling."""
        self.epoch = int(epoch)

    def _build(
        self, si: int, s: int, e: int, *, index: int
    ) -> tuple[NDArray[np.int64], NDArray[np.float32], NDArray[np.bool_]]:
        c = np.asarray(self.store.codes[s:e], dtype=np.int64)
        if self.code_remap is not None:
            c = self.code_remap[np.clip(c, 0, self.code_remap.size - 1)].astype(np.int64)
        t = np.asarray(self.store.times_sec[s:e], dtype=np.int64)
        rng = (
            np.random.default_rng(self.seed + 1_000_037 * index + 10_000_019 * self.epoch)
            if self.poisson_no_event
            else None
        )
        return build_delphi_sequence(
            codes=c,
            times_sec=t,
            birth_sec=int(self.store.birth_sec[si]),
            no_event_token_id=self.no_event_token_id,
            no_event_gap_days=self.no_event_gap_days,
            max_len=self.max_seq_len,
            max_pad_tokens=int(self._max_pad[index]),
            rng=rng,
        )

    def __len__(self) -> int:
        return int(self.chunk_subj.size)

    def __getitem__(self, index: int) -> dict[str, Any]:
        si = int(self.chunk_subj[index])
        off0 = int(self.store.offsets[si])
        s = off0 + int(self.chunk_st[index])
        e = min(int(self.store.offsets[si + 1]), off0 + int(self.chunk_end[index]))
        toks, age_d, is_pref = self._build(si, s, e, index=index)
        return _pack_delphi_item(toks, age_d, is_pref, row_index=index)


class DelphiDownstreamDataset(Dataset[dict[str, Any]]):
    """Causal Delphi-2M downstream dataset aligned to exact ``prediction_time``."""

    def __init__(
        self,
        store: TimelineStore,
        cohort: SplitCohort,
        *,
        max_seq_len: int = 2048,
        no_event_gap_days: float = 1826.25,
        base_vocab_size: int | None = None,
        code_remap: NDArray[np.int32] | None = None,
    ) -> None:
        self.store = store
        self.cohort = cohort
        self.max_seq_len = int(max_seq_len)
        self.no_event_gap_days = float(no_event_gap_days)
        self.no_event_token_id = int(base_vocab_size or store.vocab_size)
        self.code_remap = code_remap
        n_rows = len(cohort)
        gap_d = max(1.0, self.no_event_gap_days)
        if n_rows > 0:
            si_arr = cohort.subj_idx
            off0 = store.offsets[si_arr]
            end_abs = np.minimum(store.offsets[si_arr + 1], off0 + cohort.end_pos)
            s_abs = np.maximum(off0, end_abs - max(2, self.max_seq_len))
            ev_n = np.maximum(0, end_abs - s_abs)
            non_empty = ev_n > 1
            span_days = np.zeros(n_rows, dtype=np.float64)
            if bool(np.any(non_empty)):
                ts_s = np.asarray(store.times_sec[s_abs[non_empty]], dtype=np.float64)
                ts_e = np.asarray(store.times_sec[end_abs[non_empty] - 1], dtype=np.float64)
                span_days[non_empty] = np.maximum(0.0, (ts_e - ts_s) / SEC_PER_DAY)
            room = np.maximum(0, self.max_seq_len - 1 - ev_n)
            pad_cap = np.minimum(
                room,
                np.minimum(
                    16 * np.maximum(0, ev_n - 1),
                    np.ceil(span_days / gap_d).astype(np.int64) + 16,
                ),
            )
            pad_cap = np.where(ev_n > 1, pad_cap, 0)
        else:
            ev_n = np.zeros(0, dtype=np.int64)
            pad_cap = np.zeros(0, dtype=np.int64)
        self._max_pad = pad_cap.astype(np.int64)
        self.exact_lens = np.minimum(self.max_seq_len, ev_n + 1 + self._max_pad).astype(np.int64)

    def _build_row(
        self, index: int
    ) -> tuple[NDArray[np.int64], NDArray[np.float32], NDArray[np.bool_]]:
        si = int(self.cohort.subj_idx[index])
        off0 = int(self.store.offsets[si])
        end = min(int(self.store.offsets[si + 1]), off0 + int(self.cohort.end_pos[index]))
        s = max(off0, end - max(2, self.max_seq_len))
        c = np.asarray(self.store.codes[s:end], dtype=np.int64)
        if self.code_remap is not None:
            c = self.code_remap[np.clip(c, 0, self.code_remap.size - 1)].astype(np.int64)
        t = np.asarray(self.store.times_sec[s:end], dtype=np.int64)
        return build_delphi_sequence(
            codes=c,
            times_sec=t,
            birth_sec=int(self.store.birth_sec[si]),
            no_event_token_id=self.no_event_token_id,
            no_event_gap_days=self.no_event_gap_days,
            max_len=self.max_seq_len,
            max_pad_tokens=int(self._max_pad[index]),
            fallback_age_yrs=float(self.cohort.pred_age_yrs[index]),
            rng=None,
        )

    def __len__(self) -> int:
        return len(self.cohort)

    def __getitem__(self, index: int) -> dict[str, Any]:
        toks, age_d, is_pref = self._build_row(index)
        return _pack_delphi_item(
            toks,
            age_d,
            is_pref,
            row_index=index,
            pred_gap_min=float(self.cohort.pred_gap_min[index]),
            pred_age_yrs=float(self.cohort.pred_age_yrs[index]),
        )
