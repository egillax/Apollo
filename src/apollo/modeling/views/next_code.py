"""CLMBR-T chronological discrete code pretraining and downstream views."""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray
from torch.utils.data import Dataset

from apollo.data.cohorts import SplitCohort
from apollo.data.store import TimelineStore
from apollo.modeling.views.continuous import ContinuousDownstreamDataset, ContinuousPretrainDataset


class ClmbrPretrainDataset(Dataset[dict[str, Any]]):
    """FEMR-faithful CLMBR-T pretraining view (same-day dedup + exact age_days + deciles)."""

    def __init__(
        self,
        store: TimelineStore,
        *,
        max_seq_len: int = 2048,
        seed: int = 1,
        code_remap: NDArray[np.int32] | None = None,
        dedup_same_day: bool = True,
    ) -> None:
        self._inner = ContinuousPretrainDataset(
            store,
            max_seq_len=max_seq_len,
            surv_spec=None,
            permute_same_ts=True,
            seed=seed,
            code_remap=code_remap,
            dedup_same_day=dedup_same_day,
            emit_age_days=True,
            compute_delta_z=False,
        )
        self.exact_lens = self._inner.exact_lens

    def set_epoch(self, epoch: int) -> None:
        """Advance epoch seed for same-timestamp permutation diversity."""
        self._inner.set_epoch(epoch)

    def __len__(self) -> int:
        return len(self._inner)

    def __getitem__(self, index: int) -> dict[str, Any]:
        return self._inner[index]


class ClmbrDownstreamDataset(ContinuousDownstreamDataset):
    """Causal downstream cohort view for FEMR-faithful CLMBR-T."""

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
            dedup_same_day=dedup_same_day,
            emit_age_days=True,
            compute_delta_z=False,
        )
