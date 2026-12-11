"""Multi-recipe apples-to-apples foundation model shootout benchmark workflow."""

from __future__ import annotations

import hashlib
import json
import math
import re
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import polars as pl

from apollo.core.errors import SpecError
from apollo.core.protocols import Recipe
from apollo.core.specs import AdaptSpec, PretrainSpec, SplitName
from apollo.data.cohorts import TaskCohort
from apollo.data.store import TimelineStore
from apollo.modeling.io import checkpoint_weights_sha256
from apollo.workflows.api import adapt, open_store, pretrain

_SAFE_RECIPE_NAME_RE = re.compile(r"^[A-Za-z0-9._-]+$")


def _json_safe(obj: Any) -> Any:  # noqa: ANN401
    if isinstance(obj, float) and not math.isfinite(obj):
        return None
    if isinstance(obj, dict):
        return {k: _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_json_safe(x) for x in obj]
    return obj


def _opt_float(val: Any, default: float = float("nan")) -> float:  # noqa: ANN401
    if val is None or isinstance(val, bool):
        return default
    try:
        return float(val)
    except (TypeError, ValueError):
        return default


def _opt_int(val: Any, default: int = 0) -> int:  # noqa: ANN401
    if val is None or isinstance(val, bool):
        return default
    try:
        return int(val)
    except (TypeError, ValueError):
        return default


def _read_json_dict(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    try:
        doc = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError):
        return None
    return doc if isinstance(doc, dict) else None


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.tmp")
    tmp.write_text(json.dumps(_json_safe(payload), indent=2, sort_keys=True, allow_nan=False))
    tmp.replace(path)


def _sha256_file_if_exists(path: Path) -> str | None:
    if not path.exists():
        return None
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _expected_adapt_stages(mode: str, readout: str = "ep") -> tuple[str, ...]:
    is_lin = mode == "linear_probe" or readout in ("linear", "canonical_linear")
    probe_stage = "linear_probe" if is_lin else "ep_probe"
    if mode == "both":
        return (probe_stage, "ft")
    if mode in ("ep_probe", "linear_probe"):
        return (probe_stage,)
    return (mode,)


def _store_fingerprint(stores: dict[SplitName, TimelineStore]) -> dict[str, Any]:
    return {
        sp: {
            "vocab_size": int(st.vocab_size),
            "n_subjects": int(st.n_subjects),
            "n_events": int(st.n_events),
        }
        for sp, st in sorted(stores.items())
    }


def _cohort_fingerprint(cohort: TaskCohort) -> dict[str, Any]:
    splits_fp: dict[str, Any] = {}
    for sp, sc in sorted(cohort.splits.items()):
        splits_fp[sp] = {
            "n": len(sc),
            "pos": int(sc.labels.sum()),
            "c1": int((sc.event_type == 1).sum()),
            "c2": int((sc.event_type == 2).sum()),
        }
    return {
        "name": str(cohort.name),
        "task_type": str(cohort.task_type),
        "splits": splits_fp,
    }


def benchmark_recipes(
    store: Path | str | dict[SplitName, TimelineStore],
    cohort: TaskCohort,
    recipes: Sequence[Recipe],
    *,
    pretrain_spec: PretrainSpec,
    adapt_spec: AdaptSpec,
    out_dir: Path | str,
    reference_preds: dict[str, Path] | None = None,
    resume: bool = True,
) -> dict[str, Any]:
    """Train and evaluate multiple paper recipes apples-to-apples on one store and cohort.

    When ``resume=True`` (default), skips any recipe pretrain whose persisted config/store
    fingerprint and checkpoint artifacts match the current request, and skips adaptation when all
    expected stage ``summary.json`` + ``predictions.parquet`` files and the adapt/cohort
    fingerprint match. Writes ``benchmark_summary.json`` and ``benchmark_table.parquet``
    atomically under ``out_dir``.
    """
    if not recipes:
        raise SpecError("benchmark_recipes requires at least one Recipe")
    seen_names: set[str] = set()
    for rec in recipes:
        if rec.name in (".", "..") or not _SAFE_RECIPE_NAME_RE.match(rec.name):
            raise SpecError(
                f"Invalid recipe name {rec.name!r} in benchmark_recipes "
                "(must match ^[A-Za-z0-9._-]+$ and not be '.' or '..')"
            )
        if rec.name in seen_names:
            raise SpecError(
                f"Duplicate recipe name {rec.name!r} in benchmark_recipes; "
                "each recipe must have a unique name"
            )
        seen_names.add(rec.name)

    stores = open_store(store) if isinstance(store, (str, Path)) else store
    od = Path(out_dir)
    od.mkdir(parents=True, exist_ok=True)
    exp_stages = _expected_adapt_stages(adapt_spec.mode, adapt_spec.readout)
    store_fp = _store_fingerprint(stores)
    cohort_fp = _cohort_fingerprint(cohort)
    refs_fp = (
        {str(k): _sha256_file_if_exists(Path(v)) for k, v in sorted(reference_preds.items())}
        if reference_preds
        else {}
    )
    tr_vocab_size = int(stores["train"].vocab_size) if "train" in stores else 0

    rows: list[dict[str, Any]] = []
    per_recipe: dict[str, Any] = {}

    for rec in recipes:
        r_name = rec.name
        r_dir = od / r_name
        pt_dir = r_dir / "pretrain"
        ad_dir = r_dir / "adapt"
        pt_fp_path = pt_dir / "_benchmark_pretrain_fp.json"
        ad_fp_path = ad_dir / "_benchmark_adapt_fp.json"

        pt_fp_expected = _json_safe(
            {
                "recipe": r_name,
                "model_spec": rec.build_model_spec(tr_vocab_size).to_dict(),
                "pretrain_spec": pretrain_spec.to_dict(),
                "store": store_fp,
            }
        )
        saved_pt_summary = _read_json_dict(pt_dir / "summary.json") if resume else None
        saved_pt_fp = _read_json_dict(pt_fp_path) if resume else None
        pt_done = (
            resume
            and saved_pt_summary is not None
            and saved_pt_fp == pt_fp_expected
            and (pt_dir / "best" / "model.safetensors").exists()
            and (pt_dir / "best" / "config.json").exists()
            and (pt_dir / "best" / "provenance.json").exists()
        )
        t_pt0 = time.perf_counter()
        if pt_done:
            assert saved_pt_summary is not None
            best_ckpt = pt_dir / "best"
            pt_summary = saved_pt_summary
            pt_sec = _opt_float(pt_summary.get("seconds"), 0.0)
        else:
            best_ckpt = pretrain(
                stores,
                recipe=rec,
                pretrain_spec=pretrain_spec,
                out_dir=pt_dir,
            )
            pt_sec = round(time.perf_counter() - t_pt0, 2)
            pt_summary = _read_json_dict(pt_dir / "summary.json") or {}
            _write_json_atomic(pt_fp_path, pt_fp_expected)

        ckpt_sha = checkpoint_weights_sha256(best_ckpt)
        ad_fp_expected = _json_safe(
            {
                "ckpt_sha256": ckpt_sha,
                "cohort": cohort_fp,
                "adapt_spec": adapt_spec.to_dict(),
                "reference_preds": refs_fp,
            }
        )
        saved_ad_fp = _read_json_dict(ad_fp_path) if (resume and pt_done) else None
        saved_ad_stages: dict[str, dict[str, Any]] = {}
        ad_done = False
        if resume and pt_done and saved_ad_fp == ad_fp_expected:
            all_ok = True
            for st in exp_stages:
                st_sum = _read_json_dict(ad_dir / st / "summary.json")
                if st_sum is None or not (ad_dir / st / "predictions.parquet").exists():
                    all_ok = False
                    break
                if (
                    st == "zeroshot"
                    and adapt_spec.task_type == "competing_risk"
                    and adapt_spec.recalibrate_baseline_hazard
                    and not (ad_dir / st / "predictions_recalibrated.parquet").exists()
                ):
                    all_ok = False
                    break
                saved_ad_stages[st] = st_sum
            ad_done = all_ok

        t_ad0 = time.perf_counter()
        if ad_done:
            ad_res = saved_ad_stages
            ad_sec = round(sum(_opt_float(v.get("seconds"), 0.0) for v in ad_res.values()), 2)
        else:
            ad_res = adapt(
                best_ckpt,
                stores,
                cohort,
                adapt_spec=adapt_spec,
                out_dir=ad_dir,
                reference_preds=reference_preds,
            )
            ad_sec = round(time.perf_counter() - t_ad0, 2)
            _write_json_atomic(ad_fp_path, ad_fp_expected)

        per_recipe[r_name] = {
            "citation": rec.citation,
            "pretrain_seconds": pt_sec,
            "adapt_seconds": ad_sec,
            "pretrain": pt_summary,
            "adapt": ad_res,
        }

        for stage_name, stage_res in ad_res.items():
            ho_raw = stage_res.get("held_out")
            ho = ho_raw if isinstance(ho_raw, dict) else {}
            brier_raw = ho.get("brier")
            if brier_raw is None:
                brier_raw = ho.get("ipcw_brier")
            row_entry: dict[str, Any] = {
                "recipe": r_name,
                "citation": rec.citation,
                "stage": stage_name,
                "task_name": cohort.name,
                "task_type": cohort.task_type,
                "total_params": _opt_int(pt_summary.get("total_params"), 0),
                "non_embedding_params": _opt_int(pt_summary.get("non_embedding_params"), 0),
                "tokens_seen": _opt_int(pt_summary.get("tokens_seen"), 0),
                "pretrain_tok_per_s": _opt_float(pt_summary.get("mean_tok_per_s"), 0.0),
                "pretrain_seconds": pt_sec,
                "adapt_seconds": ad_sec,
                "auroc": _opt_float(ho.get("auroc")),
                "auprc": _opt_float(ho.get("auprc")),
                "brier": _opt_float(brier_raw),
                "ece": _opt_float(ho.get("ece")),
                "ipcw_oe": _opt_float(ho.get("ipcw_oe")),
            }
            # Attach held-out counts so privacy exporters can directly suppress small cells on rows
            for ck in ("n_ho", "pos_ho", "cause1_ho", "cause2_ho"):
                if ck in stage_res:
                    row_entry[ck] = stage_res[ck]
            rows.append(row_entry)

    table_fp = od / "benchmark_table.parquet"
    has_table = False
    if rows:
        table_tmp = od / "benchmark_table.parquet.tmp"
        pl.DataFrame(rows).write_parquet(table_tmp)
        table_tmp.replace(table_fp)
        has_table = True

    summary = _json_safe(
        {
            "task_name": cohort.name,
            "task_type": cohort.task_type,
            "recipes": [r.name for r in recipes],
            "table_file": table_fp.name if has_table else None,
            "rows": rows,
            "details": per_recipe,
        }
    )
    _write_json_atomic(od / "benchmark_summary.json", summary)
    return summary
