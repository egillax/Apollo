"""Privacy-preserving aggregate-only study exports with OHDSI small-cell suppression."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

from apollo.core.errors import DataError
from apollo.core.provenance import build_provenance
from apollo.core.specs import ExportSpec

EXPORT_SCHEMA_VERSION: int = 1

_INT_COUNT_KEYS = frozenset(
    {
        "n_tu",
        "pos_tu",
        "cause1_tu",
        "cause2_tu",
        "n_ho",
        "pos_ho",
        "cause1_ho",
        "cause2_ho",
        "n_subjects",
        "n_events",
    }
)
_FLOAT_COUNT_KEYS = frozenset({"eff_weight_sum"})
_OUTCOME_METRIC_KEYS = frozenset(
    {
        "held_out",
        "held_out_cause_specific",
        "held_out_binary",
        "held_out_platt",
        "held_out_raw",
        "held_out_recalibrated",
        "held_out_by_horizon",
        "platt",
        "baseline_recal",
        "temp_cal",
        "censoring_g_h",
        "tuning_logloss",
        "tuning_pe_nll",
        "tuning_pe_nll_cause1",
        "tuning_pe_nll_cause2",
        "vs_reference",
        "auroc",
        "auprc",
        "brier",
        "ipcw_brier",
        "ece",
        "logloss",
        "ipcw_obs",
        "ipcw_exp",
        "ipcw_oe",
        "pe_nll",
        "pe_nll_cause1",
        "pe_nll_cause2",
        "rollout_coverage_mean",
        "tuning_rollout_coverage_mean",
        "epoch_logs",
    }
)
_CALIBRATION_KEYS = frozenset(
    {
        "platt",
        "held_out_platt",
        "baseline_recal",
        "held_out_recalibrated",
        "calibration_bins",
    }
)
_HOST_PATH_KEYS = frozenset(
    {
        "table_path",
        "table_file",
        "meds_source_dir",
        "checkpoint",
        "checkpoint_dir",
        "store_dir",
        "out_dir",
        "run_dir",
        "row_lookup_path",
    }
)


def _is_small_int(v: Any, min_cell: int) -> bool:  # noqa: ANN401
    return isinstance(v, int) and not isinstance(v, bool) and 0 < v < min_cell


def _is_small_float(v: Any, min_cell: int) -> bool:  # noqa: ANN401
    return (
        isinstance(v, (int, float))
        and not isinstance(v, bool)
        and math.isfinite(float(v))
        and 0.0 < float(v) < float(min_cell)
    )


def _sanitize_json_value(v: Any) -> Any:  # noqa: ANN401
    """Convert non-finite floats (NaN/Inf) to ``None`` for strict RFC-8259 JSON."""
    if isinstance(v, float) and not math.isfinite(v):
        return None
    if isinstance(v, dict):
        return {k: _sanitize_json_value(val) for k, val in v.items()}
    if isinstance(v, list):
        return [_sanitize_json_value(x) for x in v]
    return v


def _dict_has_suppression(obj: Any, min_cell_count: int) -> bool:  # noqa: ANN401
    """Return True if an already-processed summary subtree contains any suppression token."""
    if min_cell_count <= 0:
        return False
    tok_small = f"<{min_cell_count}"
    tok_comp = f"<suppressed:{min_cell_count}>"
    if isinstance(obj, str):
        return obj in (tok_small, tok_comp)
    if isinstance(obj, dict):
        return any(_dict_has_suppression(v, min_cell_count) for v in obj.values())
    if isinstance(obj, list):
        return any(_dict_has_suppression(x, min_cell_count) for x in obj)
    return False


def _suppress_dict(
    obj: dict[str, Any], *, min_cell_count: int, include_calibration_bins: bool
) -> dict[str, Any]:
    out: dict[str, Any] = {}
    redacted_any_cell = False

    def _int_val(key: str) -> int | None:
        v = obj.get(key)
        if isinstance(v, int) and not isinstance(v, bool):
            return v
        return None

    direct_small_keys: set[str] = set()
    complementary_keys: set[str] = set()
    if min_cell_count > 0:
        for k, v in obj.items():
            if k in _INT_COUNT_KEYS and _is_small_int(v, min_cell_count):
                direct_small_keys.add(k)
            elif k in _FLOAT_COUNT_KEYS and _is_small_float(v, min_cell_count):
                direct_small_keys.add(k)

        # Complementary binary suppression: if 0 < (n - pos) < min_cell, mark pos complementary
        for n_k, p_k in (("n_ho", "pos_ho"), ("n_tu", "pos_tu")):
            nv, pv = _int_val(n_k), _int_val(p_k)
            if nv is not None and pv is not None:
                neg = nv - pv
                if 0 < neg < min_cell_count and p_k not in direct_small_keys:
                    complementary_keys.add(p_k)
                if 0 < pv < min_cell_count or 0 < neg < min_cell_count or 0 < nv < min_cell_count:
                    redacted_any_cell = True

        # Complementary competing-risk suppression: (c1, c2, n - c1 - c2)
        for n_k, c1_k, c2_k in (
            ("n_ho", "cause1_ho", "cause2_ho"),
            ("n_tu", "cause1_tu", "cause2_tu"),
        ):
            nv, c1v, c2v = _int_val(n_k), _int_val(c1_k), _int_val(c2_k)
            if nv is not None and c1v is not None and c2v is not None:
                cens = nv - c1v - c2v
                if 0 < cens < min_cell_count:
                    if c1_k not in direct_small_keys:
                        complementary_keys.add(c1_k)
                    if c2_k not in direct_small_keys:
                        complementary_keys.add(c2_k)
                if 0 < c1v < min_cell_count and (nv - c2v) < min_cell_count:
                    if c2_k not in direct_small_keys:
                        complementary_keys.add(c2_k)
                if 0 < c2v < min_cell_count and (nv - c1v) < min_cell_count:
                    if c1_k not in direct_small_keys:
                        complementary_keys.add(c1_k)
                if (
                    0 < c1v < min_cell_count
                    or 0 < c2v < min_cell_count
                    or 0 < cens < min_cell_count
                    or 0 < nv < min_cell_count
                ):
                    redacted_any_cell = True

        # Per-horizon / IPCW implied case & non-case small-cell check (catches small early horizons
        # even when full-TAR total counts exceed min_cell_count).
        ipcw_obs_v = obj.get("ipcw_obs")
        eff_w_v = obj.get("eff_weight_sum")
        if (
            isinstance(ipcw_obs_v, (int, float))
            and not isinstance(ipcw_obs_v, bool)
            and isinstance(eff_w_v, (int, float))
            and not isinstance(eff_w_v, bool)
            and math.isfinite(float(ipcw_obs_v))
            and math.isfinite(float(eff_w_v))
            and float(eff_w_v) > 0.0
        ):
            est_cases = float(ipcw_obs_v) * float(eff_w_v)
            est_non = (1.0 - float(ipcw_obs_v)) * float(eff_w_v)
            if (0.0 < est_cases < float(min_cell_count) - 1e-6) or (
                0.0 < est_non < float(min_cell_count) - 1e-6
            ):
                redacted_any_cell = True

        if direct_small_keys or complementary_keys:
            redacted_any_cell = True

    for k, v in obj.items():
        if k in _HOST_PATH_KEYS:
            # Never leak host directory structure in aggregate study exports
            continue
        if not include_calibration_bins and k in _CALIBRATION_KEYS:
            continue
        if k in direct_small_keys:
            out[k] = f"<{min_cell_count}"
        elif k in complementary_keys:
            # Distinguish complementary suppression (e.g. pos_ho=98 of n_ho=100) from <min_cell
            out[k] = f"<suppressed:{min_cell_count}>"
        elif redacted_any_cell and k in _OUTCOME_METRIC_KEYS:
            # Redact all outcome-derived metrics whenever any cell or complement is suppressed
            # so small counts cannot be reconstructed from ipcw_obs * eff_weight_sum or AUROC.
            out[k] = f"<suppressed:{min_cell_count}>"
        else:
            out[k] = _suppress_small_cells(
                v,
                min_cell_count=min_cell_count,
                include_calibration_bins=include_calibration_bins,
            )

    # Propagate any nested suppression inside held_out* subtrees to sibling calibration/outcome
    # fields (e.g. baseline_recal, platt, temp_cal, rollout_coverage_mean) so a small-cell
    # IPCW sub-horizon cannot leak via unredacted calibration shifts.
    if min_cell_count > 0:
        nested_ho_suppressed = any(
            k in ("held_out", "held_out_raw", "held_out_recalibrated", "held_out_platt")
            and _dict_has_suppression(out.get(k), min_cell_count)
            for k in out
        )
        if nested_ho_suppressed:
            for sib_k in (
                "baseline_recal",
                "platt",
                "temp_cal",
                "held_out_raw",
                "held_out_recalibrated",
                "held_out_platt",
                "rollout_coverage_mean",
                "tuning_rollout_coverage_mean",
                "epoch_logs",
            ):
                if sib_k in out:
                    out[sib_k] = f"<suppressed:{min_cell_count}>"

    # Belt-and-suspenders propagation for benchmark_summary.json: if details[recipe]["adapt"][stage]
    # had any suppressed cell, redact outcome metrics in the sibling flat "rows" summary table too.
    if (
        min_cell_count > 0
        and isinstance(out.get("rows"), list)
        and isinstance(out.get("details"), dict)
    ):
        suppressed_pairs: set[tuple[str, str]] = set()
        for r_name, det in out["details"].items():
            if not isinstance(det, dict):
                continue
            adapt_map = det.get("adapt")
            if not isinstance(adapt_map, dict):
                continue
            for st_name, st_res in adapt_map.items():
                if _dict_has_suppression(st_res, min_cell_count):
                    suppressed_pairs.add((str(r_name), str(st_name)))
        if suppressed_pairs:
            new_rows: list[Any] = []
            for row in out["rows"]:
                if (
                    isinstance(row, dict)
                    and (str(row.get("recipe", "")), str(row.get("stage", ""))) in suppressed_pairs
                ):
                    red_row = dict(row)
                    for rk in list(red_row.keys()):
                        if rk in _OUTCOME_METRIC_KEYS:
                            red_row[rk] = f"<suppressed:{min_cell_count}>"
                    new_rows.append(red_row)
                else:
                    new_rows.append(row)
            out["rows"] = new_rows
    return out


def _suppress_small_cells(
    obj: Any,  # noqa: ANN401
    *,
    min_cell_count: int,
    include_calibration_bins: bool = True,
) -> Any:  # noqa: ANN401
    """Recursively suppress small cells, complementary counts, and reconstructible metrics."""
    if isinstance(obj, dict):
        return _suppress_dict(
            obj,
            min_cell_count=min_cell_count,
            include_calibration_bins=include_calibration_bins,
        )
    if isinstance(obj, list):
        return [
            _suppress_small_cells(
                x,
                min_cell_count=min_cell_count,
                include_calibration_bins=include_calibration_bins,
            )
            for x in obj
        ]
    return obj


def export_aggregate_study(
    run_dir: Path | str,
    out_dir: Path | str,
    *,
    spec: ExportSpec | None = None,
) -> Path:
    """Export strictly aggregate JSON summaries (never parquets, weights, or patient data).

    Enforces OHDSI small-cell suppression (``min_cell_count=5`` by default) including
    complementary-cell suppression and redaction of reconstructible outcome metrics across
    every discovered ``summary.json`` and ``benchmark_summary.json`` (including flat ``rows``)
    beneath ``run_dir``. Emits strict RFC-8259 JSON (``allow_nan=False``).
    """
    cfg = spec or ExportSpec()
    src = Path(run_dir)
    if not src.exists():
        raise DataError(f"export_aggregate_study run_dir not found: {src}")
    dst = Path(out_dir)
    dst.mkdir(parents=True, exist_ok=True)

    src_res = src.resolve()
    summaries: dict[str, Any] = {}
    found_files = sorted(set(src.rglob("summary.json")) | set(src.rglob("benchmark_summary.json")))
    for fp in found_files:
        if fp.is_symlink() or not fp.resolve().is_relative_to(src_res):
            raise DataError(f"Refusing symlink or path outside run_dir during export: {fp}")
        rel = str(fp.relative_to(src))
        try:
            raw = json.loads(fp.read_text())
        except (OSError, json.JSONDecodeError) as exc:
            raise DataError(f"Malformed summary JSON at {fp}: {exc}") from exc
        summaries[rel] = _suppress_small_cells(
            raw,
            min_cell_count=cfg.min_cell_count,
            include_calibration_bins=cfg.include_calibration_bins,
        )

    payload = _sanitize_json_value(
        {
            "provenance": build_provenance(
                kind="apollo_aggregate_export",
                schema_version=EXPORT_SCHEMA_VERSION,
                extra={
                    "min_cell_count": cfg.min_cell_count,
                    "include_calibration_bins": cfg.include_calibration_bins,
                    "n_summaries": len(summaries),
                },
            ),
            "summaries": summaries,
        }
    )
    out_fp = dst / "aggregate_results.json"
    tmp_fp = dst / "aggregate_results.json.tmp"
    tmp_fp.write_text(json.dumps(payload, indent=2, sort_keys=True, allow_nan=False))
    tmp_fp.replace(out_fp)
    return out_fp
