"""Core domain specifications, protocols, provenance, and errors (zero ML/DB imports)."""

from __future__ import annotations

from apollo.core.errors import (
    ApolloError,
    CausalityError,
    CheckpointError,
    DataError,
    MissingDependencyError,
    SpecError,
    VocabAlignmentError,
)
from apollo.core.protocols import (
    Backbone,
    DownstreamAdapter,
    PretrainObjective,
    Recipe,
    TimelineView,
)
from apollo.core.provenance import (
    CKPT_SCHEMA_VERSION,
    STORE_SCHEMA_VERSION,
    build_provenance,
    canonical_json,
    sha256_file,
)
from apollo.core.seeds import derive_seed
from apollo.core.specs import (
    BOS_ID,
    INF_SEC,
    PAD_ID,
    SEC_PER_DAY,
    SEC_PER_MIN,
    SEC_PER_YEAR,
    SURV_DEFAULT_EDGES_DAYS,
    SURV_SENTINEL_DAYS,
    UNK_ID,
    AdaptSpec,
    ExportSpec,
    ModelSpec,
    PretrainSpec,
    ReadoutType,
    SplitName,
    TaskType,
)

__all__ = [
    "BOS_ID",
    "CKPT_SCHEMA_VERSION",
    "INF_SEC",
    "PAD_ID",
    "SEC_PER_DAY",
    "SEC_PER_MIN",
    "SEC_PER_YEAR",
    "STORE_SCHEMA_VERSION",
    "SURV_DEFAULT_EDGES_DAYS",
    "SURV_SENTINEL_DAYS",
    "UNK_ID",
    "AdaptSpec",
    "ApolloError",
    "Backbone",
    "CausalityError",
    "CheckpointError",
    "DataError",
    "DownstreamAdapter",
    "ExportSpec",
    "MissingDependencyError",
    "ModelSpec",
    "PretrainObjective",
    "PretrainSpec",
    "ReadoutType",
    "Recipe",
    "SpecError",
    "SplitName",
    "TaskType",
    "TimelineView",
    "VocabAlignmentError",
    "build_provenance",
    "canonical_json",
    "derive_seed",
    "sha256_file",
]
