"""ETHOS / MEICAR decile numeric + logarithmic time-interval tokenized views."""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray
from torch.utils.data import Dataset

from apollo._kernels.binning import EthosTokenLayout, build_ethos_binned_sequence
from apollo.data.cohorts import SplitCohort
from apollo.data.store import TimelineStore
from apollo.modeling.views.continuous import _vectorized_chunk_bounds
from apollo.modeling.views.visit_att import _pack_token_item


class EthosPretrainDataset(Dataset[dict[str, Any]]):
    """ETHOS / MEICAR full-timeline chunked pretraining view (O(N) vectorized init)."""

    def __init__(
        self,
        store: TimelineStore,
        *,
        max_seq_len: int = 2048,
        base_vocab_size: int | None = None,
        code_remap: NDArray[np.int32] | None = None,
    ) -> None:
        self.store = store
        self.max_seq_len = int(max_seq_len)
        self.layout = EthosTokenLayout(base_vocab_size=int(base_vocab_size or store.vocab_size))
        self.code_remap = code_remap
        # Exact worst-case length: 3 prefix ([BOS, SEX, AGE]) + 2 for first event + 5 per
        # subsequent event (3 DT_1y + CODE + Q_bin) = 5 * n_ev (or 3 when n_ev == 0).
        # Using factor 5 guarantees actual_len <= exact_lens[i] under strict_no_drop=True.
        ev_budget = max(2, (self.max_seq_len - 3) // 5)
        self.chunk_subj, self.chunk_st, self.chunk_end, _ = _vectorized_chunk_bounds(
            store.offsets, ev_budget, min_events=2
        )
        raw_ev_lens = self.chunk_end - self.chunk_st
        self.exact_lens = np.minimum(self.max_seq_len, np.maximum(3, 5 * raw_ev_lens)).astype(
            np.int64
        )

    def set_epoch(self, epoch: int) -> None:
        """No-op epoch hook for uniform engine interface."""
        del epoch

    def _build_slice(
        self, si: int, s: int, e: int
    ) -> tuple[NDArray[np.int64], NDArray[np.float32], NDArray[np.bool_]]:
        c = np.asarray(self.store.codes[s:e], dtype=np.int64)
        if self.code_remap is not None:
            c = self.code_remap[np.clip(c, 0, self.code_remap.size - 1)].astype(np.int64)
        t = np.asarray(self.store.times_sec[s:e], dtype=np.int64)
        q = np.asarray(self.store.num_q[s:e], dtype=np.float32)
        return build_ethos_binned_sequence(
            codes=c,
            times_sec=t,
            num_q=q,
            layout=self.layout,
            max_len=self.max_seq_len,
            sex=int(self.store.static_sex[si]),
            birth_sec=int(self.store.birth_sec[si]),
        )

    def __len__(self) -> int:
        return int(self.chunk_subj.size)

    def __getitem__(self, index: int) -> dict[str, Any]:
        si = int(self.chunk_subj[index])
        off0 = int(self.store.offsets[si])
        s = off0 + int(self.chunk_st[index])
        e = min(int(self.store.offsets[si + 1]), off0 + int(self.chunk_end[index]))
        toks, t_min, is_pref = self._build_slice(si, s, e)
        t_last = int(self.store.times_sec[e - 1]) if e > s else int(self.store.birth_sec[si])
        age_end = (float(t_last) - float(self.store.birth_sec[si])) / 31556952.0
        return _pack_token_item(toks, t_min, is_pref, age_end=age_end, row_index=index)


class EthosDownstreamDataset(Dataset[dict[str, Any]]):
    """Causal ETHOS / MEICAR downstream view aligned to exact ``prediction_time``."""

    def __init__(
        self,
        store: TimelineStore,
        cohort: SplitCohort,
        *,
        max_seq_len: int = 2048,
        base_vocab_size: int | None = None,
        code_remap: NDArray[np.int32] | None = None,
    ) -> None:
        self.store = store
        self.cohort = cohort
        self.max_seq_len = int(max_seq_len)
        self.layout = EthosTokenLayout(base_vocab_size=int(base_vocab_size or store.vocab_size))
        self.code_remap = code_remap
        self.exact_lens = np.minimum(self.max_seq_len, np.maximum(3, 5 * cohort.end_pos)).astype(
            np.int64
        )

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
        q = np.asarray(self.store.num_q[s:end], dtype=np.float32)
        return build_ethos_binned_sequence(
            codes=c,
            times_sec=t,
            num_q=q,
            layout=self.layout,
            max_len=self.max_seq_len,
            sex=int(self.store.static_sex[si]),
            birth_sec=int(self.store.birth_sec[si]),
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
