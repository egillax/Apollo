"""MOTOR ontology-rolled survival pretraining and downstream views."""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray
from torch.utils.data import Dataset

from apollo.data.cohorts import SplitCohort
from apollo.data.store import SurvivalTargetSpec, TimelineStore, rollup_future_events_csr
from apollo.modeling.views.continuous import ContinuousDownstreamDataset, ContinuousPretrainDataset


def rollup_future_events_with_ontology(
    store: TimelineStore,
    fut_codes: NDArray[np.int64],
    fut_times_sec: NDArray[np.int64],
    fut_num_q: NDArray[np.float32],
    fut_num_z: NDArray[np.float32],
    code_to_slot: NDArray[np.int32],
    *,
    code_remap: NDArray[np.int32] | None = None,
    exclude_numeric: bool = False,
) -> tuple[NDArray[np.int64], NDArray[np.int64], NDArray[np.float32], NDArray[np.float32]]:
    """Delegate OMOP ``concept_ancestor`` rollup to the shared production CSR kernel."""
    mapped = (
        code_remap[np.clip(fut_codes, 0, code_remap.size - 1)].astype(np.int64)
        if code_remap is not None
        else fut_codes
    )
    return rollup_future_events_csr(
        store,
        fut_codes_site=fut_codes,
        fut_codes_mapped=mapped,
        fut_times_sec=fut_times_sec,
        fut_num_q=fut_num_q,
        fut_num_z=fut_num_z,
        code_to_slot=code_to_slot,
        code_remap=code_remap,
        exclude_numeric=exclude_numeric,
        include_num_z=True,
    )


class MotorPretrainDataset(Dataset[dict[str, Any]]):
    """MOTOR pretraining dataset with OMOP ontology rollup, same-day dedup & exact ``age_days``."""

    def __init__(
        self,
        store: TimelineStore,
        *,
        max_seq_len: int = 2048,
        surv_spec: SurvivalTargetSpec | None = None,
        rollup_ancestors: bool = True,
        seed: int = 1,
        code_remap: NDArray[np.int32] | None = None,
        dedup_same_day: bool = True,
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
            dedup_same_day=bool(dedup_same_day),
            emit_age_days=True,
            compute_delta_z=False,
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
    """Causal downstream cohort view for MOTOR with same-day dedup and exact ``age_days``."""

    def __init__(
        self,
        store: TimelineStore,
        cohort: SplitCohort,
        *,
        max_seq_len: int = 4096,
        code_remap: NDArray[np.int32] | None = None,
        dedup_same_day: bool = True,
    ) -> None:
        super().__init__(
            store,
            cohort,
            max_seq_len=max_seq_len,
            code_remap=code_remap,
            dedup_same_day=bool(dedup_same_day),
            emit_age_days=True,
            compute_delta_z=False,
        )
