"""Unit tests for cause-specific + binary estimands alongside Blanche CR metrics."""

from __future__ import annotations

import datetime as dt
from pathlib import Path

import numpy as np
import polars as pl

from apollo._kernels.ipcw import (
    apply_baseline_hazard_recalibration,
    compute_exposures,
    fit_baseline_hazard_recalibration,
    fit_hazard_temperature_and_baseline,
    hazards_to_cause_specific_risk,
    hazards_to_cif,
    pe_competing_risk_nll_numpy,
)
from apollo.data.cohorts import SplitCohort
from apollo.engine.adapt import _count_opt_steps_per_epoch, _resolve_effective_batch_patients
from apollo.engine.evaluate import evaluate_and_save_competing_risk


def _make_cohort(n: int, seed: int) -> SplitCohort:
    rng = np.random.default_rng(seed)
    t = rng.uniform(5.0, 365.0, size=n)
    # 15% cause 1, 30% competing death cause 2, 55% censored / event-free
    u = rng.random(n)
    ev = np.where(u < 0.15, 1, np.where(u < 0.45, 2, 0)).astype(np.int8)
    t = np.where(ev == 0, np.where(rng.random(n) < 0.5, 365.0, t), t)
    y_bin = ((ev == 1) & (t <= 365.0)).astype(np.int8)
    sids = np.arange(1, n + 1, dtype=np.int64)
    pdt = [dt.datetime(2020, 1, 1) for _ in range(n)]
    df = pl.DataFrame(
        {
            "subject_id": sids,
            "prediction_time": pdt,
            "boolean_value": y_bin,
        }
    )
    return SplitCohort(
        split="held_out",
        task_type="competing_risk",
        df=df,
        subj_idx=np.arange(n, dtype=np.int64),
        end_pos=np.ones(n, dtype=np.int64),
        pred_sec=np.full(n, 1_577_836_800, dtype=np.int64),
        pred_gap_min=np.zeros(n, dtype=np.float32),
        pred_age_yrs=np.full(n, 65.0, dtype=np.float32),
        labels=y_bin,
        event_time_days=t.astype(np.float64),
        event_type=ev,
        exact_lens=np.ones(n, dtype=np.int64),
    )


def test_cause_specific_risk_matches_cif_when_cause2_absent() -> None:
    edges = np.array([0.0, 30.0, 180.0, 365.0], dtype=np.float64)
    lh = np.zeros((16, 2, 3), dtype=np.float64)
    lh[:, 0, :] = np.linspace(-7.0, -5.0, 16)[:, None]
    lh[:, 1, :] = -20.0  # negligible competing hazard
    cif = hazards_to_cif(lh, edges, horizon=365.0, cause=1)
    cs = hazards_to_cause_specific_risk(lh, edges, horizon=365.0, cause=1)
    np.testing.assert_allclose(cs, cif, atol=1e-5)

    # With strong competing hazard, cause-specific risk strictly exceeds CIF
    lh[:, 1, :] = -5.5
    cif_hi = hazards_to_cif(lh, edges, horizon=365.0, cause=1)
    assert bool(np.all(cs > cif_hi))


def test_evaluate_competing_risk_reports_cause_specific_and_binary(tmp_path: Path) -> None:
    tu = _make_cohort(120, seed=1)
    ho = _make_cohort(200, seed=2)
    edges = np.array([0.0, 90.0, 180.0, 365.0], dtype=np.float64)
    # Give higher cause-1 hazard to cause-1 subjects AND higher cause-2 hazard to cause-2 subjects
    lh_tu = np.full((len(tu), 2, 3), -7.5, dtype=np.float64)
    lh_tu[tu.event_type == 1, 0, :] = -5.5
    lh_tu[tu.event_type == 2, 1, :] = -5.0
    lh_ho = np.full((len(ho), 2, 3), -7.5, dtype=np.float64)
    lh_ho[ho.event_type == 1, 0, :] = -5.5
    lh_ho[ho.event_type == 2, 1, :] = -5.0

    summ = evaluate_and_save_competing_risk(
        out_dir=tmp_path / "eval_out",
        tu_cohort=tu,
        lh_tu=lh_tu,
        ho_cohort=ho,
        lh_ho=lh_ho,
        edges=edges,
        apply_recalibration=True,
    )
    assert "held_out" in summ
    assert "held_out_cause_specific" in summ
    assert "held_out_binary" in summ
    assert 0.5 < float(summ["held_out"]["auroc"]) <= 1.0 + 1e-12
    assert 0.5 < float(summ["held_out_cause_specific"]["auroc"]) <= 1.0 + 1e-12
    assert 0.5 < float(summ["held_out_binary"]["auroc"]) <= 1.0 + 1e-12


def test_hazard_temperature_recal_invariance_and_overconfidence_fix() -> None:
    co = _make_cohort(400, seed=9)
    edges = np.array([0.0, 90.0, 180.0, 365.0], dtype=np.float64)
    exp_a, eb_a, ec_a = compute_exposures(co.event_time_days, co.event_type, edges)
    rng = np.random.default_rng(13)
    signal = np.where(
        co.event_type == 1, rng.normal(0.8, 0.5, len(co)), rng.normal(0.0, 0.5, len(co))
    )
    lh = np.zeros((len(co), 2, 3), dtype=np.float64)
    lh[:, 0, :] = (-7.0 + signal)[:, None]
    lh[:, 1, :] = -7.0

    # Create severely overconfident + intercept-shifted predictions (2.5x slope + 1.2 intercept)
    mu1 = np.mean(lh[:, 0, :], axis=0, keepdims=True)
    lh_over = lh.copy()
    lh_over[:, 0, :] = mu1 + 2.5 * (lh[:, 0, :] - mu1) + 1.2

    d1_base, d2_base = fit_baseline_hazard_recalibration(lh_over, exp_a, eb_a, ec_a)
    lh_base = apply_baseline_hazard_recalibration(lh_over, d1_base, d2_base)
    _, c1_base_only, _ = pe_competing_risk_nll_numpy(lh_base, exp_a, eb_a, ec_a)

    alpha_orig, _, _, lh_cal_orig = fit_hazard_temperature_and_baseline(lh, exp_a, eb_a, ec_a)
    alpha_over, _, _, lh_cal_over = fit_hazard_temperature_and_baseline(lh_over, exp_a, eb_a, ec_a)
    _, c1_cal_orig, _ = pe_competing_risk_nll_numpy(lh_cal_orig, exp_a, eb_a, ec_a)
    _, c1_cal_over, _ = pe_competing_risk_nll_numpy(lh_cal_over, exp_a, eb_a, ec_a)

    # Temperature + baseline recalibration beats intercept-only recalibration when overconfident
    assert c1_cal_over < c1_base_only - 1e-3
    # And recovers essentially the same calibrated Cause-1 NLL regardless of 2.5x slope + shift
    assert abs(c1_cal_over - c1_cal_orig) < 2e-3
    assert alpha_over < alpha_orig


def test_resolve_effective_batch_patients_scales_huge_cohorts() -> None:
    # Small cohort (200 batches of 100 patients) stays untouched under target=600
    small_batches = [[0] * 100 for _ in range(200)]
    assert _resolve_effective_batch_patients(small_batches, 128, 600) == 128

    # Giant cohort (6000 batches of 250 patients = 1.5M patients) auto-scales to ~600 steps/epoch
    huge_batches = [[0] * 250 for _ in range(6000)]
    eff_bp = _resolve_effective_batch_patients(huge_batches, 128, 600)
    assert eff_bp >= 2500
    steps = _count_opt_steps_per_epoch(huge_batches, eff_bp)
    assert 500 <= steps <= 650

    # target_steps_per_epoch=0 disables auto-scaling cleanly
    assert _resolve_effective_batch_patients(huge_batches, 128, 0) == 128
