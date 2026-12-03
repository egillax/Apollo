"""MOTOR ontology-rolled survival pretraining and downstream views."""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray
from torch.utils.data import Dataset

from apollo.data.cohorts import SplitCohort
from apollo.data.store import SurvivalTargetSpec, TimelineStore
from apollo.modeling.views.continuous import ContinuousDownstreamDataset, ContinuousPretrainDataset


def rollup_future_events_with_ontology(
    store: TimelineStore,
    fut_codes: NDArray[np.int64],
    fut_times_sec: NDArray[np.int64],
    fut_num_q: NDArray[np.float32],
    fut_num_z: NDArray[np.float32],
    code_to_slot: NDArray[np.int32],
) -> tuple[NDArray[np.int64], NDArray[np.int64], NDArray[np.float32], NDArray[np.float32]]:
    """Vectorized OMOP ``concept_ancestor`` rollup of descendant codes onto ancestor targets."""
    if (
        not store.has_ontology
        or store.ontology_indptr is None
        or store.ontology_ancestors is None
        or fut_codes.size == 0
    ):
        return fut_codes, fut_times_sec, fut_num_q, fut_num_z

    indptr = store.ontology_indptr
    ancs = store.ontology_ancestors
    v_lim = int(code_to_slot.size)
    valid_c = (fut_codes >= 0) & (fut_codes < indptr.size - 1)
    c_safe = np.where(valid_c, fut_codes, 0)
    a0 = indptr[c_safe]
    a1 = np.where(valid_c, indptr[c_safe + 1], a0)
    cnts = (a1 - a0).astype(np.int64)
    tot_anc = int(cnts.sum())
    if tot_anc == 0:
        return fut_codes, fut_times_sec, fut_num_q, fut_num_z

    nz = np.flatnonzero(cnts > 0)
    nz_cnts = cnts[nz]
    starts = np.repeat(a0[nz], nz_cnts)
    cum = np.cumsum(nz_cnts)
    group_start = np.repeat(cum - nz_cnts, nz_cnts)
    idx_in_anc = starts + (np.arange(tot_anc, dtype=np.int64) - group_start)
    anc_codes = ancs[idx_in_anc].astype(np.int64)
    anc_times = np.repeat(fut_times_sec[nz], nz_cnts)
    keep = (
        (anc_codes >= 0)
        & (anc_codes < v_lim)
        & (code_to_slot[np.clip(anc_codes, 0, v_lim - 1)] >= 0)
    )
    if not np.any(keep):
        return fut_codes, fut_times_sec, fut_num_q, fut_num_z

    ac_k = anc_codes[keep]
    at_k = anc_times[keep]
    n_add = int(ac_k.size)
    return (
        np.concatenate([fut_codes, ac_k]),
        np.concatenate([fut_times_sec, at_k]),
        np.concatenate([fut_num_q, np.full(n_add, -1.0, dtype=np.float32)]),
        np.concatenate([fut_num_z, np.zeros(n_add, dtype=np.float32)]),
    )


class MotorPretrainDataset(Dataset[dict[str, Any]]):
    """MOTOR pretraining dataset with vectorized OMOP ontology rollup, anchor cap & multi-OP."""

    def __init__(
        self,
        store: TimelineStore,
        *,
        max_seq_len: int = 2048,
        surv_spec: SurvivalTargetSpec | None = None,
        rollup_ancestors: bool = True,
        seed: int = 1,
        code_remap: NDArray[np.int32] | None = None,
    ) -> None:
        self.store = store
        self.surv_spec = surv_spec
        self.rollup_ancestors = bool(rollup_ancestors and store.has_ontology)
        self._base = ContinuousPretrainDataset(
            store,
            max_seq_len=max_seq_len,
            surv_spec=surv_spec,
            permute_same_ts=True,
            seed=seed,
            code_remap=code_remap,
            rollup_ancestors=self.rollup_ancestors,
        )
        self.exact_lens = self._base.exact_lens

    def set_epoch(self, epoch: int) -> None:
        """Forward epoch update to underlying chunked dataset."""
        self._base.set_epoch(epoch)

    def __len__(self) -> int:
        return len(self._base)

    def __getitem__(self, index: int) -> dict[str, Any]:
        return self._base[index]


class MotorDownstreamDataset(ContinuousDownstreamDataset):
    """Causal downstream cohort view for MOTOR."""

    def __init__(
        self,
        store: TimelineStore,
        cohort: SplitCohort,
        *,
        max_seq_len: int = 4096,
        code_remap: NDArray[np.int32] | None = None,
    ) -> None:
        super().__init__(store, cohort, max_seq_len=max_seq_len, code_remap=code_remap)
