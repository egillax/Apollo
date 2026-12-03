"""OHDSI/Apollo v2: foundation models for longitudinal EHR data on OMOP CDM and MEDS."""

from __future__ import annotations

from importlib.metadata import PackageNotFoundError
from importlib.metadata import version as _pkg_version

from apollo import recipes as recipes
from apollo.core.specs import AdaptSpec, ExportSpec, ModelSpec, PretrainSpec
from apollo.data.cohorts import SplitCohort, TaskCohort
from apollo.data.eunomia import build_synthetic_omop
from apollo.data.ingest_meds import ingest_meds
from apollo.data.ingest_omop import ingest_omop, ingest_omop_duckdb
from apollo.data.store import TimelineStore, VocabAligner
from apollo.workflows.api import adapt, export_study, open_store, pretrain
from apollo.workflows.benchmark import benchmark_recipes

try:
    __version__ = _pkg_version("ohdsi-apollo")
except PackageNotFoundError:
    __version__ = "2.0.0.dev0"

__all__ = [
    "AdaptSpec",
    "ExportSpec",
    "ModelSpec",
    "PretrainSpec",
    "SplitCohort",
    "TaskCohort",
    "TimelineStore",
    "VocabAligner",
    "__version__",
    "adapt",
    "benchmark_recipes",
    "build_synthetic_omop",
    "export_study",
    "ingest_meds",
    "ingest_omop",
    "ingest_omop_duckdb",
    "open_store",
    "pretrain",
    "recipes",
]
