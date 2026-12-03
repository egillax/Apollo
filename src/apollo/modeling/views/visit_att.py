"""CEHR-GPT visit-structured ``[VS] [VISIT_TYPE] ... [VE] [ATT]`` views."""

from __future__ import annotations

from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray
from torch.utils.data import Dataset

from apollo._kernels.visits import CehrGptTokenLayout, build_cehrgpt_visit_sequence
from apollo.data.cohorts import SplitCohort
from apollo.data.store import TimelineStore
from apollo.modeling.views.continuous import _vectorized_chunk_bounds


def _slice_visit_arrays(
    store: TimelineStore,
    subj_idx: int,
    s: int,
    e: int,
) -> tuple[NDArray[np.int32] | None, NDArray[np.int16] | None, NDArray[np.int64] | None]:
    """Slice per-event local visit IDs and per-subject visit metadata if available."""
    if (
        not store.has_visits
        or store.visit_id is None
        or store.visit_offsets is None
        or store.visit_type is None
        or store.visit_span_sec is None
    ):
        return None, None, None
    v0 = int(store.visit_offsets[subj_idx])
    v1 = int(store.visit_offsets[subj_idx + 1])
    ev_vid = np.asarray(store.visit_id[s:e], dtype=np.int32)
    v_types = np.asarray(store.visit_type[v0:v1], dtype=np.int16)
    v_spans = np.asarray(store.visit_span_sec[v0:v1], dtype=np.int64)
    return ev_vid, v_types, v_spans


def _pack_token_item(
    toks: NDArray[np.int64],
    t_min: NDArray[np.float32],
    is_pref: NDArray[np.bool_],
    *,
    age_end: float,
    row_index: int,
    pred_gap_min: float = 0.0,
) -> dict[str, Any]:
    ln = int(toks.size)
    dt_min = np.zeros(ln, dtype=np.float32)
    if ln > 1:
        dt_min[1:] = np.maximum(0.0, t_min[1:] - t_min[:-1]).astype(np.float32)
    return {
        "code": toks,
        "num_q": np.zeros(ln, dtype=np.float32),
        "num_z": np.zeros(ln, dtype=np.float32),
        "has_num": np.zeros(ln, dtype=np.float32),
        "age_yrs": np.full(ln, float(np.clip(age_end, 0.0, 120.0)), dtype=np.float32),
        "dt_min": dt_min,
        "time_min": t_min,
        "ts_pos_id": np.arange(ln, dtype=np.int64),
        "is_prefix": is_pref,
        "patient_feats": np.zeros(5, dtype=np.float32),
        "row_index": int(row_index),
        "pred_gap_min": float(pred_gap_min),
        "pred_age_yrs": float(np.clip(age_end, 0.0, 120.0)),
    }


class CehrGptPretrainDataset(Dataset[dict[str, Any]]):
    """CEHR-GPT full-timeline chunked pretraining dataset (O(N) init, zero dropped events)."""

    def __init__(
        self,
        store: TimelineStore,
        *,
        max_seq_len: int = 2048,
        granularity: Literal["compact", "fine"] = "compact",
        base_vocab_size: int | None = None,
        code_remap: NDArray[np.int32] | None = None,
    ) -> None:
        self.store = store
        self.max_seq_len = int(max_seq_len)
        self.layout = CehrGptTokenLayout(
            base_vocab_size=int(base_vocab_size or store.vocab_size),
            granularity=granularity,
        )
        self.code_remap = code_remap
        # Worst-case expansion/event <= 6 tokens ([ATT],[VS],[VTYPE],CODE,i-D*,[VE]) + 3 header/end.
        # Partitioning raw events by ev_budget guarantees 100% event coverage across long timelines
        # AND an exact safe upper bound on serialized length without Python loops in __init__.
        ev_budget = max(2, (self.max_seq_len - 3) // 6)
        self.chunk_subj, self.chunk_st, self.chunk_end, _ = _vectorized_chunk_bounds(
            store.offsets, ev_budget, min_events=2
        )
        raw_ev_lens = self.chunk_end - self.chunk_st
        # Tighten exact_lens via bounded chunk-sliced contiguous visit-block counts (<35 MB peak
        # RAM even at 2B+ events / 8 DDP ranks, while handling NULL visit_id==-1 per chunk).
        self.exact_lens = np.minimum(self.max_seq_len, 6 * raw_ev_lens + 3).astype(np.int64)
        if self.chunk_subj.size > 0 and store.visit_id is not None and store.n_events > 0:
            s_abs = store.offsets[self.chunk_subj] + self.chunk_st
            e_abs = np.minimum(
                store.offsets[self.chunk_subj + 1], store.offsets[self.chunk_subj] + self.chunk_end
            )
            n_ch = int(self.chunk_subj.size)
            step_ch = 4096
            for c0 in range(0, n_ch, step_ch):
                c1 = min(n_ch, c0 + step_ch)
                ev0 = int(np.min(s_abs[c0:c1]))
                ev1 = int(np.max(e_abs[c0:c1]))
                if ev1 <= ev0:
                    continue
                vid_sl = np.asarray(store.visit_id[ev0:ev1], dtype=np.int32)
                m = vid_sl.size
                is_new = np.empty(m, dtype=np.uint8)
                is_new[0] = 1
                if m > 1:
                    is_new[1:] = vid_sl[1:] != vid_sl[:-1]
                v_pref = np.empty(m + 1, dtype=np.int64)
                v_pref[0] = 0
                np.cumsum(is_new, dtype=np.int64, out=v_pref[1:])
                neg_pref = np.empty(m + 1, dtype=np.int64)
                neg_pref[0] = 0
                np.cumsum(vid_sl < 0, dtype=np.int64, out=neg_pref[1:])
                rs = s_abs[c0:c1] - ev0
                re = e_abs[c0:c1] - ev0
                has_neg = (neg_pref[re] - neg_pref[rs]) > 0
                n_blk = np.minimum(raw_ev_lens[c0:c1], (v_pref[re] - v_pref[rs]) + 1)
                tight = np.minimum(self.max_seq_len, raw_ev_lens[c0:c1] + 5 * n_blk + 3)
                self.exact_lens[c0:c1] = np.where(has_neg, self.exact_lens[c0:c1], tight)

    def set_epoch(self, epoch: int) -> None:
        """No-op epoch hook for uniform engine interface."""
        del epoch

    def _build_chunk(
        self, subj_idx: int, st: int, end: int
    ) -> tuple[NDArray[np.int64], NDArray[np.float32], NDArray[np.bool_]]:
        off0 = int(self.store.offsets[subj_idx])
        off1 = int(self.store.offsets[subj_idx + 1])
        s = off0 + st
        e = min(off1, off0 + end)
        c = np.asarray(self.store.codes[s:e], dtype=np.int64)
        if self.code_remap is not None:
            c = self.code_remap[np.clip(c, 0, self.code_remap.size - 1)].astype(np.int64)
        t = np.asarray(self.store.times_sec[s:e], dtype=np.int64)
        ev_vid, v_types, v_spans = _slice_visit_arrays(self.store, subj_idx, s, e)
        return build_cehrgpt_visit_sequence(
            codes=c,
            times_sec=t,
            birth_sec=int(self.store.birth_sec[subj_idx]),
            sex=int(self.store.static_sex[subj_idx]),
            layout=self.layout,
            visit_ids=ev_vid,
            visit_types=v_types,
            visit_spans_sec=v_spans,
            max_len=self.max_seq_len,
            append_end=(e == off1),
        )

    def __len__(self) -> int:
        return int(self.chunk_subj.size)

    def __getitem__(self, index: int) -> dict[str, Any]:
        si = int(self.chunk_subj[index])
        st = int(self.chunk_st[index])
        ed = int(self.chunk_end[index])
        toks, t_min, is_pref = self._build_chunk(si, st, ed)
        off0 = int(self.store.offsets[si])
        e = min(int(self.store.offsets[si + 1]), off0 + ed)
        t_last = (
            int(self.store.times_sec[e - 1]) if e > off0 + st else int(self.store.birth_sec[si])
        )
        age_end = (float(t_last) - float(self.store.birth_sec[si])) / 31556952.0
        return _pack_token_item(toks, t_min, is_pref, age_end=age_end, row_index=index)


class CehrGptDownstreamDataset(Dataset[dict[str, Any]]):
    """Causal CEHR-GPT downstream dataset aligned to exact ``prediction_time`` (zero LOS leak)."""

    def __init__(
        self,
        store: TimelineStore,
        cohort: SplitCohort,
        *,
        max_seq_len: int = 2048,
        granularity: Literal["compact", "fine"] = "compact",
        base_vocab_size: int | None = None,
        code_remap: NDArray[np.int32] | None = None,
    ) -> None:
        self.store = store
        self.cohort = cohort
        self.max_seq_len = int(max_seq_len)
        self.layout = CehrGptTokenLayout(
            base_vocab_size=int(base_vocab_size or store.vocab_size),
            granularity=granularity,
        )
        self.code_remap = code_remap
        # Safe vectorized upper bound (zero per-row Python materialization at 1M+ cohort scale)
        self.exact_lens = np.minimum(self.max_seq_len, 6 * cohort.end_pos + 3).astype(np.int64)

    def _build_row(
        self, index: int
    ) -> tuple[NDArray[np.int64], NDArray[np.float32], NDArray[np.bool_]]:
        si = int(self.cohort.subj_idx[index])
        off0 = int(self.store.offsets[si])
        end = min(int(self.store.offsets[si + 1]), off0 + int(self.cohort.end_pos[index]))
        # Slice trailing clinical events so we never allocate huge arrays for 100k-event patients
        s = max(off0, end - max(2, self.max_seq_len))
        c = np.asarray(self.store.codes[s:end], dtype=np.int64)
        if self.code_remap is not None:
            c = self.code_remap[np.clip(c, 0, self.code_remap.size - 1)].astype(np.int64)
        t = np.asarray(self.store.times_sec[s:end], dtype=np.int64)
        ev_vid, v_types, v_spans = _slice_visit_arrays(self.store, si, s, end)
        return build_cehrgpt_visit_sequence(
            codes=c,
            times_sec=t,
            birth_sec=int(self.store.birth_sec[si]),
            sex=int(self.store.static_sex[si]),
            layout=self.layout,
            visit_ids=ev_vid,
            visit_types=v_types,
            visit_spans_sec=v_spans,
            max_len=self.max_seq_len,
            pred_sec=int(self.cohort.pred_sec[index]),
            fallback_age_yrs=float(self.cohort.pred_age_yrs[index]),
        )

    def __len__(self) -> int:
        return len(self.cohort)

    def __getitem__(self, index: int) -> dict[str, Any]:
        toks, t_min, is_pref = self._build_row(index)
        return _pack_token_item(
            toks,
            t_min,
            is_pref,
            age_end=float(self.cohort.pred_age_yrs[index]),
            row_index=index,
            pred_gap_min=float(self.cohort.pred_gap_min[index]),
        )
