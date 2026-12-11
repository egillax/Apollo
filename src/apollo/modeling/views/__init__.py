"""Timeline view registry dispatching pretraining and downstream datasets for all 7 recipes."""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray

from apollo.core.errors import SpecError
from apollo.core.specs import ModelSpec
from apollo.data.cohorts import SplitCohort
from apollo.data.store import SurvivalTargetSpec, TimelineStore
from apollo.modeling.views.binned import EthosDownstreamDataset, EthosPretrainDataset
from apollo.modeling.views.continuous import (
    ContinuousDownstreamDataset,
    ContinuousPretrainDataset,
    estimate_motor_time_bins,
    estimate_null_survival_stats,
    estimate_tail_survival_stats,
)
from apollo.modeling.views.delphi import DelphiDownstreamDataset, DelphiPretrainDataset
from apollo.modeling.views.every_query import (
    EveryQueryDownstreamDataset,
    EveryQueryPretrainDataset,
)
from apollo.modeling.views.motor import MotorDownstreamDataset, MotorPretrainDataset
from apollo.modeling.views.next_code import ClmbrDownstreamDataset, ClmbrPretrainDataset
from apollo.modeling.views.visit_att import CehrGptDownstreamDataset, CehrGptPretrainDataset

PretrainViewDataset = (
    ContinuousPretrainDataset
    | ClmbrPretrainDataset
    | MotorPretrainDataset
    | CehrGptPretrainDataset
    | EveryQueryPretrainDataset
    | DelphiPretrainDataset
    | EthosPretrainDataset
)
DownstreamViewDataset = (
    ContinuousDownstreamDataset
    | ClmbrDownstreamDataset
    | MotorDownstreamDataset
    | CehrGptDownstreamDataset
    | EveryQueryDownstreamDataset
    | DelphiDownstreamDataset
    | EthosDownstreamDataset
)


def build_pretrain_dataset(
    spec: ModelSpec,
    store: TimelineStore,
    *,
    max_seq_len: int,
    surv_spec: SurvivalTargetSpec | None = None,
    permute_same_ts: bool = True,
    seed: int = 1,
    code_remap: NDArray[np.int32] | None = None,
    eq_code_pool: NDArray[np.int64] | None = None,
    delphi_poisson_no_event: bool = True,
) -> PretrainViewDataset:
    """Instantiate the recipe-appropriate pretraining dataset over ``store``."""
    base_v = spec.base_vocab_size if spec.base_vocab_size > 0 else store.vocab_size
    name = spec.recipe_name
    if name in ("unified_v2", "unified_v3", "unified_v4"):
        return ContinuousPretrainDataset(
            store,
            max_seq_len=max_seq_len,
            surv_spec=surv_spec,
            permute_same_ts=permute_same_ts,
            seed=seed,
            code_remap=code_remap,
            rollup_ancestors=spec.surv_rollup_ontology,
        )
    if name == "clmbr_t":
        return ClmbrPretrainDataset(
            store, max_seq_len=max_seq_len, seed=seed, code_remap=code_remap
        )
    if name == "motor":
        return MotorPretrainDataset(
            store,
            max_seq_len=max_seq_len,
            surv_spec=surv_spec,
            rollup_ancestors=spec.motor_hierarchical,
            seed=seed,
            code_remap=code_remap,
        )
    if name == "cehr_gpt":
        return CehrGptPretrainDataset(
            store,
            max_seq_len=max_seq_len,
            granularity=spec.cehrgpt_att_granularity,
            base_vocab_size=base_v,
            code_remap=code_remap,
        )
    if name == "every_query":
        q_per_chunk = max(16, min(64, int(spec.every_query_n_queries_per_pack)))
        return EveryQueryPretrainDataset(
            store,
            max_seq_len=max_seq_len,
            horizons_days=spec.every_query_horizons_days,
            queries_per_chunk=q_per_chunk,
            seed=seed,
            code_remap=code_remap,
            code_pool=eq_code_pool,
        )
    if name == "delphi_2m":
        return DelphiPretrainDataset(
            store,
            max_seq_len=max_seq_len,
            no_event_gap_days=spec.delphi_no_event_gap_days,
            base_vocab_size=base_v,
            code_remap=code_remap,
            seed=seed,
            poisson_no_event=delphi_poisson_no_event,
        )
    if name == "ethos":
        return EthosPretrainDataset(
            store,
            max_seq_len=max_seq_len,
            base_vocab_size=base_v,
            code_remap=code_remap,
        )
    raise SpecError(f"Unsupported recipe_name for pretrain view: {name!r}")


def build_downstream_dataset(
    spec: ModelSpec,
    store: TimelineStore,
    cohort: SplitCohort,
    *,
    max_seq_len: int,
    code_remap: NDArray[np.int32] | None = None,
) -> DownstreamViewDataset:
    """Instantiate the recipe-appropriate causal downstream cohort dataset."""
    base_v = spec.base_vocab_size if spec.base_vocab_size > 0 else store.vocab_size
    name = spec.recipe_name
    if name in ("unified_v2", "unified_v3", "unified_v4"):
        return ContinuousDownstreamDataset(
            store, cohort, max_seq_len=max_seq_len, code_remap=code_remap
        )
    if name == "clmbr_t":
        return ClmbrDownstreamDataset(store, cohort, max_seq_len=max_seq_len, code_remap=code_remap)
    if name == "motor":
        return MotorDownstreamDataset(store, cohort, max_seq_len=max_seq_len, code_remap=code_remap)
    if name == "cehr_gpt":
        return CehrGptDownstreamDataset(
            store,
            cohort,
            max_seq_len=max_seq_len,
            granularity=spec.cehrgpt_att_granularity,
            base_vocab_size=base_v,
            code_remap=code_remap,
        )
    if name == "every_query":
        return EveryQueryDownstreamDataset(
            store, cohort, max_seq_len=max_seq_len, code_remap=code_remap
        )
    if name == "delphi_2m":
        return DelphiDownstreamDataset(
            store,
            cohort,
            max_seq_len=max_seq_len,
            no_event_gap_days=spec.delphi_no_event_gap_days,
            base_vocab_size=base_v,
            code_remap=code_remap,
        )
    if name == "ethos":
        return EthosDownstreamDataset(
            store,
            cohort,
            max_seq_len=max_seq_len,
            base_vocab_size=base_v,
            code_remap=code_remap,
        )
    raise SpecError(f"Unsupported recipe_name for downstream view: {name!r}")


__all__: list[str] = [
    "CehrGptDownstreamDataset",
    "CehrGptPretrainDataset",
    "ClmbrDownstreamDataset",
    "ClmbrPretrainDataset",
    "ContinuousDownstreamDataset",
    "ContinuousPretrainDataset",
    "DelphiDownstreamDataset",
    "DelphiPretrainDataset",
    "DownstreamViewDataset",
    "EthosDownstreamDataset",
    "EthosPretrainDataset",
    "EveryQueryDownstreamDataset",
    "EveryQueryPretrainDataset",
    "MotorDownstreamDataset",
    "MotorPretrainDataset",
    "PretrainViewDataset",
    "build_downstream_dataset",
    "build_pretrain_dataset",
    "estimate_motor_time_bins",
    "estimate_null_survival_stats",
    "estimate_tail_survival_stats",
]
del Any
