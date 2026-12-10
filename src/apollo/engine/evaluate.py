"""Binary and competing-risk Arrow-backed downstream evaluation and prediction writing."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
from numpy.typing import NDArray

from apollo._kernels.ipcw import (
    apply_baseline_hazard_recalibration,
    apply_cif_hazard_recalibration,
    bce_logloss,
    binary_metrics,
    compute_exposures,
    fit_baseline_hazard_recalibration,
    fit_cif_hazard_recalibration,
    fit_platt,
    hazards_to_cause_specific_risk,
    hazards_to_cif,
    ipcw_metrics,
    paired_patient_bootstrap,
    pe_competing_risk_nll_numpy,
)
from apollo.core.errors import DataError
from apollo.data.cohorts import SplitCohort


def _json_safe(obj: Any) -> Any:  # noqa: ANN401
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {k: _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_json_safe(x) for x in obj]
    return obj


def _write_strict_json(path: Path, payload: dict[str, Any]) -> None:
    tmp = path.with_name(f"{path.name}.tmp")
    tmp.write_text(json.dumps(_json_safe(payload), indent=2, sort_keys=True, allow_nan=False))
    tmp.replace(path)


def _align_reference_predictions(
    ho_cohort: SplitCohort, p_ho: NDArray[np.float64], rdf: pl.DataFrame, ref_name: str
) -> tuple[NDArray[np.int64], NDArray[np.int8], NDArray[np.float64], NDArray[np.float64]]:
    """Align external reference predictions strictly by (subject_id, prediction_time) keys."""
    if "p_hat" not in rdf.columns:
        raise DataError(f"Reference predictions {ref_name!r} missing 'p_hat' column")
    if "subject_id" not in rdf.columns:
        raise DataError(
            f"Reference predictions {ref_name!r} missing 'subject_id' for key alignment"
        )
    pcol = "prediction_time" if "prediction_time" in ho_cohort.df.columns else "index_time"
    r_pcol = (
        "prediction_time"
        if "prediction_time" in rdf.columns
        else ("index_time" if "index_time" in rdf.columns else None)
    )
    left = pl.DataFrame(
        {
            "subject_id": ho_cohort.df["subject_id"].cast(pl.Int64),
            "_pred_sec": pl.Series(ho_cohort.pred_sec, dtype=pl.Int64),
            "_y": pl.Series(ho_cohort.labels, dtype=pl.Int8),
            "_p_model": pl.Series(p_ho, dtype=pl.Float64),
        }
    )
    if r_pcol is not None and pcol in ho_cohort.df.columns:
        rdt = rdf.schema[r_pcol]
        if isinstance(rdt, pl.Datetime):
            r_psec = rdf[r_pcol].dt.epoch(time_unit="s").cast(pl.Int64)
        elif rdt == pl.Date:
            r_psec = rdf[r_pcol].cast(pl.Datetime("us")).dt.epoch(time_unit="s").cast(pl.Int64)
        else:
            r_psec = rdf[r_pcol].cast(pl.Int64)
        right = pl.DataFrame(
            {
                "subject_id": rdf["subject_id"].cast(pl.Int64),
                "_pred_sec": r_psec,
                "_p_ref": rdf["p_hat"].cast(pl.Float64),
            }
        ).unique(["subject_id", "_pred_sec"])
        joined = left.join(right, on=["subject_id", "_pred_sec"], how="inner")
    else:
        right = pl.DataFrame(
            {
                "subject_id": rdf["subject_id"].cast(pl.Int64),
                "_p_ref": rdf["p_hat"].cast(pl.Float64),
            }
        ).unique(["subject_id"])
        joined = left.join(right, on=["subject_id"], how="inner")
    if joined.height != left.height:
        raise DataError(
            f"Reference predictions {ref_name!r} matched {joined.height}/{left.height} held-out "
            "rows on (subject_id, prediction_time)"
        )
    return (
        joined["subject_id"].to_numpy().astype(np.int64),
        joined["_y"].to_numpy().astype(np.int8),
        joined["_p_model"].to_numpy().astype(np.float64),
        joined["_p_ref"].to_numpy().astype(np.float64),
    )


def evaluate_and_save_binary(
    *,
    out_dir: Path | str,
    tu_cohort: SplitCohort,
    p_tu: NDArray[np.float64],
    ho_cohort: SplitCohort,
    p_ho: NDArray[np.float64],
    extra: dict[str, Any] | None = None,
    reference_preds: dict[str, Path] | None = None,
) -> dict[str, Any]:
    """Save tuning/held-out binary predictions and compute calibration + optional bootstrap."""
    od = Path(out_dir)
    od.mkdir(parents=True, exist_ok=True)
    tu_cohort.df.with_columns(pl.Series("p_hat", p_tu)).write_parquet(
        od / "tuning_predictions.parquet"
    )
    ho_cohort.df.with_columns(pl.Series("p_hat", p_ho)).write_parquet(od / "predictions.parquet")

    m_ho = binary_metrics(ho_cohort.labels, p_ho)
    p_cal, platt_ab = fit_platt(tu_cohort.labels, p_tu, p_ho)
    m_cal = binary_metrics(ho_cohort.labels, p_cal)

    summary: dict[str, Any] = {
        "task_type": "binary",
        "n_tu": int(tu_cohort.labels.size),
        "pos_tu": int(tu_cohort.labels.sum()),
        "n_ho": int(ho_cohort.labels.size),
        "pos_ho": int(ho_cohort.labels.sum()),
        "tuning_logloss": bce_logloss(tu_cohort.labels, p_tu),
        "held_out": m_ho,
        "held_out_platt": m_cal,
        "platt": platt_ab,
        **(extra or {}),
    }

    if reference_preds:
        vs: dict[str, Any] = {}
        for ref_name, ref_fp in reference_preds.items():
            if ref_fp.exists():
                rdf = pl.read_parquet(ref_fp)
                sids_a, y_a, pm_a, pr_a = _align_reference_predictions(
                    ho_cohort, p_ho, rdf, ref_name
                )
                vs[ref_name] = paired_patient_bootstrap(sids_a, y_a, pm_a, pr_a)
        if vs:
            summary["vs_reference"] = vs

    _write_strict_json(od / "summary.json", summary)
    return summary


def evaluate_and_save_competing_risk(
    *,
    out_dir: Path | str,
    tu_cohort: SplitCohort,
    lh_tu: NDArray[np.float64],
    ho_cohort: SplitCohort,
    lh_ho: NDArray[np.float64],
    edges: NDArray[np.float64],
    horizons: tuple[float, ...] = (),
    apply_recalibration: bool = False,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Save competing-risk CIF predictions, log-hazards, and Blanche (2013) IPCW metrics."""
    od = Path(out_dir)
    od.mkdir(parents=True, exist_ok=True)
    tar = float(edges[-1])

    exp_tu, bin_tu, cause_tu = compute_exposures(
        tu_cohort.event_time_days, tu_cohort.event_type, edges
    )
    exp_ho, bin_ho, cause_ho = compute_exposures(
        ho_cohort.event_time_days, ho_cohort.event_type, edges
    )
    delta_c1, delta_c2 = fit_baseline_hazard_recalibration(lh_tu, exp_tu, bin_tu, cause_tu)
    lh_tu_recal = apply_baseline_hazard_recalibration(lh_tu, delta_c1, delta_c2)
    lh_ho_recal = apply_baseline_hazard_recalibration(lh_ho, delta_c1, delta_c2)

    lh_tu_save = lh_tu_recal if apply_recalibration else lh_tu
    lh_ho_save = lh_ho_recal if apply_recalibration else lh_ho

    cif_tu = hazards_to_cif(lh_tu_save, edges, horizon=tar, cause=1)
    cif_ho = hazards_to_cif(lh_ho_save, edges, horizon=tar, cause=1)
    cif_ho_raw = hazards_to_cif(lh_ho, edges, horizon=tar, cause=1)
    cif_ho_recal = hazards_to_cif(lh_ho_recal, edges, horizon=tar, cause=1)

    tu_cohort.df.with_columns(pl.Series("p_hat", cif_tu)).write_parquet(
        od / "tuning_predictions.parquet"
    )
    ho_cohort.df.with_columns(pl.Series("p_hat", cif_ho)).write_parquet(od / "predictions.parquet")
    np.save(od / "held_out_log_hazards.npy", lh_ho_save.astype(np.float32))

    tu_nll, tu_c1, tu_c2 = pe_competing_risk_nll_numpy(lh_tu, exp_tu, bin_tu, cause_tu)
    ho_nll, ho_c1, ho_c2 = pe_competing_risk_nll_numpy(lh_ho, exp_ho, bin_ho, cause_ho)
    ho_nll_cal, ho_c1_cal, ho_c2_cal = pe_competing_risk_nll_numpy(
        lh_ho_recal, exp_ho, bin_ho, cause_ho
    )

    m_raw = ipcw_metrics(cif_ho_raw, ho_cohort.event_time_days, ho_cohort.event_type, horizon=tar)
    m_raw["pe_nll"] = ho_nll
    m_raw["pe_nll_cause1"] = ho_c1
    m_raw["pe_nll_cause2"] = ho_c2

    m_recal = ipcw_metrics(
        cif_ho_recal, ho_cohort.event_time_days, ho_cohort.event_type, horizon=tar
    )
    m_recal["pe_nll"] = ho_nll_cal
    m_recal["pe_nll_cause1"] = ho_c1_cal
    m_recal["pe_nll_cause2"] = ho_c2_cal

    m_primary = m_recal if apply_recalibration else m_raw

    cs_risk_ho = hazards_to_cause_specific_risk(lh_ho_save, edges, horizon=tar, cause=1)
    ev_cs = np.where(ho_cohort.event_type == 2, 0, ho_cohort.event_type).astype(np.int8)
    m_cs = ipcw_metrics(cs_risk_ho, ho_cohort.event_time_days, ev_cs, horizon=tar)
    y_bin_ho = (
        (ho_cohort.event_type == 1)
        & np.isfinite(ho_cohort.event_time_days)
        & (ho_cohort.event_time_days > 0.0)
        & (ho_cohort.event_time_days <= tar)
    ).astype(np.int8)
    m_bin = binary_metrics(y_bin_ho, cif_ho)

    eval_h = horizons if horizons else (tar,)
    by_h: dict[str, Any] = {}
    for h_d in eval_h:
        cif_h = hazards_to_cif(lh_ho_save, edges, horizon=float(h_d), cause=1)
        by_h[f"{float(h_d):g}d"] = ipcw_metrics(
            cif_h, ho_cohort.event_time_days, ho_cohort.event_type, horizon=float(h_d)
        )

    summary: dict[str, Any] = {
        "task_type": "competing_risk",
        "tar_days": tar,
        "edges_days": [float(x) for x in edges.tolist()],
        "n_tu": len(tu_cohort),
        "cause1_tu": int((cause_tu == 1).sum()),
        "cause2_tu": int((cause_tu == 2).sum()),
        "n_ho": len(ho_cohort),
        "cause1_ho": int((cause_ho == 1).sum()),
        "cause2_ho": int((cause_ho == 2).sum()),
        "tuning_pe_nll": tu_nll,
        "tuning_pe_nll_cause1": tu_c1,
        "tuning_pe_nll_cause2": tu_c2,
        "baseline_recal": {"delta_c1": float(delta_c1), "delta_c2": float(delta_c2)},
        "recalibration_applied": bool(apply_recalibration),
        "held_out": m_primary,
        "held_out_cause_specific": m_cs,
        "held_out_binary": m_bin,
        "held_out_raw": m_raw,
        "held_out_recalibrated": m_recal,
        "held_out_by_horizon": by_h,
        **(extra or {}),
    }
    _write_strict_json(od / "summary.json", summary)
    return summary


def evaluate_and_save_competing_risk_probs(
    *,
    out_dir: Path | str,
    tu_cohort: SplitCohort,
    p_tu: NDArray[np.float64],
    ho_cohort: SplitCohort,
    p_ho: NDArray[np.float64],
    tar_days: float,
    recalibrate_baseline_hazard: bool = False,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Save zero-shot competing-risk CIF probabilities and Blanche (2013) IPCW metrics.

    ``held_out`` always reports raw zero-shot IPCW metrics (strictly zero downstream labels).
    When ``recalibrate_baseline_hazard=True``, additionally fits a 1-parameter rank-preserving
    IPCW proportional-hazard intercept shift on ``tuning`` and records ``held_out_raw``,
    ``held_out_recalibrated``, and ``baseline_recal`` plus ``predictions_recalibrated.parquet``.
    """
    od = Path(out_dir)
    od.mkdir(parents=True, exist_ok=True)
    tu_cohort.df.with_columns(pl.Series("p_hat", p_tu)).write_parquet(
        od / "tuning_predictions.parquet"
    )
    ho_cohort.df.with_columns(pl.Series("p_hat", p_ho)).write_parquet(od / "predictions.parquet")

    tar = float(tar_days)
    m_primary = ipcw_metrics(p_ho, ho_cohort.event_time_days, ho_cohort.event_type, horizon=tar)
    ev_cs = np.where(ho_cohort.event_type == 2, 0, ho_cohort.event_type).astype(np.int8)
    m_cs = ipcw_metrics(p_ho, ho_cohort.event_time_days, ev_cs, horizon=tar)
    tu_ok = (
        np.isfinite(tu_cohort.event_time_days)
        & (tu_cohort.event_time_days > 0.0)
        & (tu_cohort.event_time_days <= tar)
    )
    ho_ok = (
        np.isfinite(ho_cohort.event_time_days)
        & (ho_cohort.event_time_days > 0.0)
        & (ho_cohort.event_time_days <= tar)
    )
    m_bin = binary_metrics(((ho_cohort.event_type == 1) & ho_ok).astype(np.int8), p_ho)
    summary: dict[str, Any] = {
        "task_type": "competing_risk",
        "tar_days": tar,
        "n_tu": len(tu_cohort),
        "cause1_tu": int(((tu_cohort.event_type == 1) & tu_ok).sum()),
        "cause2_tu": int(((tu_cohort.event_type == 2) & tu_ok).sum()),
        "n_ho": len(ho_cohort),
        "cause1_ho": int(((ho_cohort.event_type == 1) & ho_ok).sum()),
        "cause2_ho": int(((ho_cohort.event_type == 2) & ho_ok).sum()),
        "held_out": m_primary,
        "held_out_cause_specific": m_cs,
        "held_out_binary": m_bin,
        **(extra or {}),
    }
    if recalibrate_baseline_hazard:
        recal = fit_cif_hazard_recalibration(
            p_tu, tu_cohort.event_time_days, tu_cohort.event_type, horizon=tar
        )
        p_ho_cal = apply_cif_hazard_recalibration(p_ho, float(recal["log_hazard_shift"]))
        ho_cohort.df.with_columns(pl.Series("p_hat", p_ho_cal)).write_parquet(
            od / "predictions_recalibrated.parquet"
        )
        summary["held_out_raw"] = m_primary
        summary["baseline_recal"] = recal
        summary["held_out_recalibrated"] = ipcw_metrics(
            p_ho_cal, ho_cohort.event_time_days, ho_cohort.event_type, horizon=tar
        )
    _write_strict_json(od / "summary.json", summary)
    return summary
