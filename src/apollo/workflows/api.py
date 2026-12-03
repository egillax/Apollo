"""High-level functional API for opening stores, pretraining, adapting, and exporting."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from apollo.core.errors import DataError
from apollo.core.protocols import Recipe
from apollo.core.specs import AdaptSpec, ExportSpec, ModelSpec, PretrainSpec, SplitName
from apollo.data.cohorts import TaskCohort
from apollo.data.store import TimelineStore
from apollo.engine.adapt import run_adapt
from apollo.engine.export import export_aggregate_study
from apollo.engine.pretrain import run_pretrain


def open_store(store_dir: Path | str) -> dict[SplitName, TimelineStore]:
    """Open all available splits (train, tuning, held_out) of a TimelineStore on disk."""
    root = Path(store_dir)
    if not root.exists():
        raise DataError(f"TimelineStore directory not found: {root}")
    out: dict[SplitName, TimelineStore] = {}
    for sp in ("train", "tuning", "held_out"):
        if (root / sp).is_dir():
            out[sp] = TimelineStore(root, sp)  # type: ignore[index]
    if not out:
        raise DataError(
            f"No split subdirectories ('train', 'tuning', 'held_out') found under {root}"
        )
    return out


def pretrain(
    store: Path | str | dict[SplitName, TimelineStore],
    *,
    model_spec: ModelSpec | None = None,
    recipe: Recipe | None = None,
    pretrain_spec: PretrainSpec | None = None,
    out_dir: Path | str,
) -> Path:
    """Pretrain an Apollo v2 foundation model from a ModelSpec or paper Recipe."""
    stores = open_store(store) if isinstance(store, (str, Path)) else store
    if "train" not in stores:
        raise DataError("pretrain requires a 'train' split in store")
    if model_spec is None:
        if recipe is None:
            model_spec = ModelSpec.from_size("100m", vocab_size=stores["train"].vocab_size)
        else:
            model_spec = recipe.build_model_spec(stores["train"].vocab_size)
    pt_spec = pretrain_spec or PretrainSpec()
    return run_pretrain(stores, model_spec, pt_spec, out_dir)


def adapt(
    ckpt_dir: Path | str,
    store: Path | str | dict[SplitName, TimelineStore],
    cohort: TaskCohort,
    *,
    adapt_spec: AdaptSpec | None = None,
    out_dir: Path | str,
    reference_preds: dict[str, Path] | None = None,
) -> dict[str, Any]:
    """Run zero-shot, frozen probe (EP/linear), and/or warm-started LLRD FT on a TaskCohort."""
    stores = open_store(store) if isinstance(store, (str, Path)) else store
    return run_adapt(
        ckpt_dir,
        stores,
        cohort,
        adapt_spec or AdaptSpec(task_type=cohort.task_type),
        out_dir,
        reference_preds=reference_preds,
    )


def export_study(
    run_dir: Path | str,
    out_dir: Path | str,
    *,
    spec: ExportSpec | None = None,
) -> Path:
    """Export strictly aggregate-only study summaries with OHDSI small-cell suppression."""
    return export_aggregate_study(run_dir, out_dir, spec=spec)
