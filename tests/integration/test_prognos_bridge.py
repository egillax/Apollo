from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import polars as pl
import pyarrow as pa
import pytest

import apollo
from apollo.core.specs import PretrainSpec
from apollo.data.eunomia import build_synthetic_omop
from apollo.data.ingest_omop import ingest_omop
from apollo.recipes.unified_v2 import UnifiedV2


def _import_prognos():
    env_src = os.environ.get("PROGNOS_SRC")
    if env_src:
        p = Path(env_src)
        if p.is_dir() and str(p) not in sys.path:
            sys.path.insert(0, str(p))
    return pytest.importorskip("prognos", reason="OHDSI/prognos not available in test environment")


def _make_dated_prognos_features(n_rows: int, seed: int) -> tuple[object, np.ndarray, np.ndarray]:
    from prognos.extend import Features  # type: ignore[import-not-found]

    rng = np.random.default_rng(seed)
    reference = pa.table(
        {
            "covariate_id": pa.array([1001, 1002, 1003, 1004], type=pa.int64()),
            "concept_id": pa.array([201826, 320128, 3004501, 1503297], type=pa.int64()),
            "is_binary": pa.array([True, True, False, True], type=pa.bool_()),
            "covariate_name": pa.array(["T2DM", "HTN", "Glucose", "Metformin"], type=pa.string()),
        }
    )
    row_ids = np.arange(100, 100 + n_rows, dtype=np.int64)
    r_list: list[int] = []
    c_list: list[int] = []
    v_list: list[float] = []
    d_list: list[int | None] = []
    outcomes = np.zeros(n_rows, dtype=np.bool_)
    days_at_risk = np.full(n_rows, 365, dtype=np.int64)

    for i, rid in enumerate(row_ids.tolist()):
        high_risk = (i % 3) == 0
        # Static baseline flag (day_offset=None)
        r_list.append(rid)
        c_list.append(1001 if high_risk else 1002)
        v_list.append(1.0)
        d_list.append(None)
        # Dated lab & drug events (strictly <= 0)
        for d_off in (-90, -30, -5):
            r_list.append(rid)
            c_list.append(1003)
            v_list.append(float(rng.normal(2.0 if high_risk else -0.5, 0.4)))
            d_list.append(d_off)
        r_list.append(rid)
        c_list.append(1004)
        v_list.append(1.0)
        d_list.append(-14)

        outcomes[i] = high_risk and (rng.random() < 0.75)
        days_at_risk[i] = int(rng.integers(15, 365)) if outcomes[i] else int(rng.integers(90, 730))

    table = pa.table(
        {
            "row_id": pa.array(r_list, type=pa.int64()),
            "covariate_id": pa.array(c_list, type=pa.int64()),
            "value": pa.array(v_list, type=pa.float64()),
            "day_offset": pa.array(d_list, type=pa.int32()),
        }
    )
    feats = Features.from_arrow(table, reference, row_ids=row_ids)
    return feats, outcomes, days_at_risk


def test_prognos_binary_and_survival_estimators_roundtrip(tmp_path: Path) -> None:
    _import_prognos()
    from prognos import _codec  # type: ignore[import-not-found]
    from prognos.extend import Estimator, TrainingData  # type: ignore[import-not-found]

    from apollo.bridge.prognos import (
        ApolloBinaryEstimator,
        ApolloSurvivalEstimator,
        to_arrow_predictions,
    )

    # 1. Pretrain tiny Apollo v2 checkpoint on synthetic OMOP
    db_fp = build_synthetic_omop(tmp_path / "syn.duckdb", n_subjects=48, seed=5)
    stores = ingest_omop(db_fp, tmp_path / "store")
    ckpt_dir = apollo.pretrain(
        tmp_path / "store",
        recipe=UnifiedV2(size="tiny", backbone="causal_transformer", compile_flex=False),
        pretrain_spec=PretrainSpec(
            max_seq_len=64,
            pack_tokens=256,
            target_tokens=512,
            eval_every=4,
            val_batches=2,
            surv_code_targets=6,
            surv_lab_targets=2,
            num_workers=0,
            compile_flex=False,
            seed=1,
        ),
        out_dir=tmp_path / "pretrain",
    )

    # 2. Binary estimator on portable dated prognos.Features + early stopping + codec roundtrip
    tr_f, tr_y, tr_dar = _make_dated_prognos_features(36, seed=1)
    va_f, va_y, va_dar = _make_dated_prognos_features(18, seed=2)
    te_f, _, _ = _make_dated_prognos_features(12, seed=3)

    va_td = TrainingData(
        features=va_f, outcome=va_y, days_at_risk=va_dar, validation=None, seed=1, threads=1
    )
    tr_td = TrainingData(
        features=tr_f, outcome=tr_y, days_at_risk=tr_dar, validation=va_td, seed=1, threads=1
    )

    bin_est = ApolloBinaryEstimator(
        checkpoint_dir=str(ckpt_dir),
        mode="ep_probe",
        max_seq_len=64,
        pack_tokens=256,
        epochs=2,
        compile_flex=False,
        device="cpu",
    )
    assert bin_est.outcome_type == "binary"
    encoded = _codec.encode(bin_est)
    decoded = _codec.decode(encoded, Estimator)
    assert decoded == bin_est
    assert bin_est.with_rounds(5).epochs == 5

    fitted_bin = bin_est.fit(tr_td)
    assert fitted_bin.best_rounds is not None and fitted_bin.best_rounds >= 1
    p_bin = fitted_bin.predict_risk(te_f)
    assert p_bin.shape == (12,)
    assert p_bin.dtype == np.float64
    assert np.all((p_bin >= 0.0) & (p_bin <= 1.0))

    # Zero-pickle safetensors save + load_fitted exact prediction roundtrip
    save_bin = tmp_path / "saved_bin"
    fitted_bin.save(save_bin)
    assert (save_bin / "head_state.safetensors").exists()
    assert (save_bin / "apollo_fitted.json").exists()
    assert not list(save_bin.rglob("*.pt"))
    assert not list(save_bin.rglob("*.pkl"))
    reloaded_bin = bin_est.load_fitted(save_bin)
    p_bin_reload = reloaded_bin.predict_risk(te_f)
    np.testing.assert_allclose(p_bin, p_bin_reload, atol=1e-6)

    arr_bin = to_arrow_predictions(te_f.row_ids, p_bin)
    assert arr_bin.num_rows == 12
    assert arr_bin.column_names == ["row_id", "risk"]

    # 3. Survival estimator with store-backed sub-day slicing + monotonic multi-horizon risks
    tr_store = stores["train"]
    n_sub = min(20, tr_store.n_subjects)
    lookup_rows = []
    for i in range(n_sub):
        o0 = int(tr_store.offsets[i])
        o1 = int(tr_store.offsets[i + 1])
        mid_t = int(tr_store.times_sec[o0 + max(0, (o1 - o0) // 2)])
        lookup_rows.append(
            {
                "row_id": 100 + i,
                "subject_id": int(tr_store.subject_ids[i]),
                "prediction_time_sec": mid_t,
            }
        )
    lookup_fp = tmp_path / "row_lookup.parquet"
    pl.DataFrame(lookup_rows).write_parquet(lookup_fp)

    s_f, s_y, s_dar = _make_dated_prognos_features(n_sub, seed=9)
    s_td = TrainingData(
        features=s_f, outcome=s_y, days_at_risk=s_dar, validation=None, seed=1, threads=1
    )
    surv_est = ApolloSurvivalEstimator(
        checkpoint_dir=str(ckpt_dir),
        mode="ft",
        store_dir=str(tmp_path / "store"),
        row_lookup_path=str(lookup_fp),
        max_seq_len=64,
        pack_tokens=256,
        epochs=1,
        n_surv_bins=6,
        bundle_backbone=True,
        compile_flex=False,
        device="cpu",
    )
    assert surv_est.outcome_type == "survival"
    assert _codec.decode(_codec.encode(surv_est), Estimator) == surv_est

    fitted_surv = surv_est.fit(s_td)
    horizons = [30, 180, 365, 1095]
    p_surv = fitted_surv.predict_risk(s_f, horizons=horizons)
    assert p_surv.shape == (n_sub, 4)
    assert p_surv.dtype == np.float64
    assert np.all((p_surv >= 0.0) & (p_surv <= 1.0))
    # Strict survival monotonicity along every row
    assert np.all(np.diff(p_surv, axis=1) >= -1e-12)

    # Unsorted horizons preserve exact per-horizon alignment
    p_surv_rev = fitted_surv.predict_risk(s_f, horizons=[1095, 30, 365, 180])
    np.testing.assert_allclose(p_surv_rev[:, 0], p_surv[:, 3], atol=1e-12)
    np.testing.assert_allclose(p_surv_rev[:, 1], p_surv[:, 0], atol=1e-12)

    # Bundled backbone save + load_fitted roundtrip (zero pickle)
    save_surv = tmp_path / "saved_surv"
    fitted_surv.save(save_surv)
    assert (save_surv / "backbone" / "model.safetensors").exists()
    assert (save_surv / "head_state.safetensors").exists()
    reloaded_surv = surv_est.load_fitted(save_surv)
    p_surv_reload = reloaded_surv.predict_risk(s_f, horizons=horizons)
    np.testing.assert_allclose(p_surv, p_surv_reload, atol=1e-6)

    arr_surv = to_arrow_predictions(s_f.row_ids, p_surv, horizons=horizons)
    assert arr_surv.num_rows == n_sub * 4
    assert arr_surv.column_names == ["row_id", "horizon_days", "risk"]

    # 4. Survival estimator with geometric edges, baseline recalibration, L2-SP, and EMA roundtrip
    s_va_td = TrainingData(
        features=s_f, outcome=s_y, days_at_risk=s_dar, validation=None, seed=2, threads=1
    )
    s_td_cal = TrainingData(
        features=s_f,
        outcome=s_y,
        days_at_risk=s_dar,
        validation=s_va_td,
        seed=2,
        threads=1,
    )
    surv_v3 = ApolloSurvivalEstimator(
        checkpoint_dir=str(ckpt_dir),
        mode="ft",
        store_dir=str(tmp_path / "store"),
        row_lookup_path=str(lookup_fp),
        max_seq_len=64,
        pack_tokens=256,
        epochs=1,
        ep_use_x0=True,
        l2_sp=0.05,
        ema_decay=0.95,
        n_surv_bins=6,
        surv_edge_spacing="geometric",
        recalibrate_baseline_hazard=True,
        bundle_backbone=True,
        compile_flex=False,
        device="cpu",
    )
    fitted_v3 = surv_v3.fit(s_td_cal)
    p_v3 = fitted_v3.predict_risk(s_f, horizons=horizons)
    assert np.all((p_v3 >= 0.0) & (p_v3 <= 1.0))
    assert np.all(np.diff(p_v3, axis=1) >= -1e-12)
    save_v3 = tmp_path / "saved_surv_v3"
    fitted_v3.save(save_v3)
    p_v3_reload = surv_v3.load_fitted(save_v3).predict_risk(s_f, horizons=horizons)
    np.testing.assert_allclose(p_v3, p_v3_reload, atol=1e-6)
