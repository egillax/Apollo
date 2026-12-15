"""Comprehensive regression tests covering all Round 1-3 4-reviewer findings."""

from __future__ import annotations

import dataclasses
import json
import math
import os
import pickle
import sys
import types
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import duckdb
import numpy as np
import polars as pl
import pyarrow as pa
import pytest
import torch

import apollo
from apollo._kernels.ipcw import (
    CensoringKM,
    calc_ece,
    compute_exposures,
    hazards_to_cif,
    ipcw_metrics,
    paired_patient_bootstrap,
    weighted_auroc_auprc,
)
from apollo._kernels.suffix_min import compute_suffix_min_targets
from apollo._kernels.visits import (
    COMPACT_ATT_TOKENS,
    CehrGptTokenLayout,
    build_cehrgpt_visit_sequence,
    days_to_att_token,
)
from apollo.cli import main as cli_main
from apollo.core.errors import CheckpointError, DataError, SpecError
from apollo.core.specs import (
    MOTOR_DEFAULT_EDGES_DAYS,
    SEC_PER_DAY,
    AdaptSpec,
    ExportSpec,
    ModelSpec,
    PretrainSpec,
)
from apollo.data.builder import TimelineStoreBuilder
from apollo.data.cohorts import (
    SplitCohort,
    TaskCohort,
    _translate_circe_sql_to_duckdb,
    load_task_cohort_from_circepy,
)
from apollo.data.eunomia import build_synthetic_omop
from apollo.data.ingest_meds import ingest_meds
from apollo.data.ingest_omop import ingest_omop
from apollo.data.store import TimelineStore, VocabAligner, build_survival_target_spec
from apollo.engine.evaluate import evaluate_and_save_binary
from apollo.engine.pretrain import _build_adamw
from apollo.modeling.adapters.null_key_ep import NullKeyEfficientProbing
from apollo.modeling.io import load_checkpoint
from apollo.modeling.objectives.delphi import DelphiFoundationModel, _compute_delphi_tie_tensors
from apollo.modeling.objectives.every_query import EveryQueryHead
from apollo.modeling.objectives.motor import MotorFoundationModel, MotorSurvivalHead
from apollo.modeling.packing import PackedBatch, PackedBatchSampler, collate_packed
from apollo.modeling.views.binned import EthosDownstreamDataset, EthosPretrainDataset
from apollo.modeling.views.continuous import estimate_null_survival_stats
from apollo.modeling.views.delphi import DelphiDownstreamDataset, DelphiPretrainDataset
from apollo.modeling.views.every_query import EveryQueryPretrainDataset
from apollo.modeling.views.visit_att import CehrGptPretrainDataset
from apollo.recipes import CEHRGPT, CLMBRT, MOTOR, Delphi2M, UnifiedV2


def test_b1_motor_gt_2000d_censoring_no_false_events() -> None:
    """B1: >2000d follow-up with 0 events stays censored (+inf), never fabricated at day 2000."""
    t0 = 1_500_000_000
    t_cens = t0 + int(3000 * SEC_PER_DAY)  # 3000d follow-up (> old 2000d sentinel!)
    anc_t = np.array([t0, t0 + 86400, t0 + 2 * 86400], dtype=np.int64)
    fut_codes = np.array([11, 12], dtype=np.int64)
    fut_times = np.array([t0 + 86400, t0 + 2 * 86400], dtype=np.int64)
    code_to_slot = np.full(128, -1, dtype=np.int32)
    code_to_slot[99] = 0  # Target code 99 never occurs across the 3000d follow-up
    lab_to_base = np.full(128, -1, dtype=np.int32)

    cens_d, next_dt = compute_suffix_min_targets(
        anc_t_sec=anc_t,
        t_cens_sec=t_cens,
        fut_codes=fut_codes,
        fut_times_sec=fut_times,
        fut_num_q=np.full(2, -1.0, dtype=np.float32),
        fut_num_z=np.zeros(2, dtype=np.float32),
        code_to_slot=code_to_slot,
        lab_to_base_slot=lab_to_base,
        n_targets=1,
        h_max_days=3650.0,
    )
    assert np.all(np.isinf(next_dt)), f"Expected +inf censored sentinel, got {next_dt}"
    assert np.all(cens_d > 2500.0)

    # Feed into MotorSurvivalHead with 10y MOTOR edges: zero false positive events!
    head = MotorSurvivalHead(hidden_size=16, n_targets=1, edges_days=MOTOR_DEFAULT_EDGES_DAYS)
    item = {
        "code": np.array([1, 10, 11, 12], dtype=np.int64),
        "num_q": np.zeros(4, dtype=np.float32),
        "num_z": np.zeros(4, dtype=np.float32),
        "has_num": np.zeros(4, dtype=np.float32),
        "age_yrs": np.full(4, 50.0, dtype=np.float32),
        "dt_min": np.zeros(4, dtype=np.float32),
        "time_min": np.zeros(4, dtype=np.float32),
        "ts_pos_id": np.arange(4, dtype=np.int64),
        "is_prefix": np.array([True, False, False, False], dtype=bool),
        "patient_feats": np.zeros(5, dtype=np.float32),
        "surv_anc_pos": np.array([1, 2, 3], dtype=np.int64),
        "surv_c_days": cens_d,
        "surv_next_dt": next_dt,
    }
    pb = collate_packed([item], fixed_total_len=16)
    h = torch.randn(1, 16, 16)
    loss = head.forward_loss(h, pb)
    assert torch.isfinite(loss)

    # Manually check ev_flag logic: with +inf sentinel, ev_flag must be False even though c_cap=3000
    ndt_t = torch.from_numpy(next_dt.astype(np.float32))
    cd_t = torch.from_numpy(cens_d.astype(np.float32))
    c_cap = cd_t.unsqueeze(1).clamp(min=1e-4)
    ev_flag = torch.isfinite(ndt_t) & (ndt_t <= c_cap)
    assert not bool(ev_flag.any().item())


def test_b2_h7_cehrgpt_ongoing_visit_los_non_leakage_and_att_reachability(tmp_path: Path) -> None:
    """B2 & H7: No future LOS leak on ongoing visit, reachable ATT tokens, prefix recency pin."""
    # All compact ATT tokens must be reachable from days_to_att_token
    produced = {days_to_att_token(d, granularity="compact") for d in range(0, 3000)}
    missing = set(COMPACT_ATT_TOKENS) - produced
    assert not missing, f"Unreachable COMPACT_ATT_TOKENS: {missing}"

    layout = CehrGptTokenLayout(base_vocab_size=32, granularity="compact")
    t0 = 1_600_000_000
    pred_sec = t0 + int(1 * SEC_PER_DAY)  # Predict on Day 1 of an ongoing hospital stay
    codes = np.array([5, 6], dtype=np.int64)
    times = np.array([t0, t0 + 3600], dtype=np.int64)
    vids = np.array([0, 0], dtype=np.int32)
    vtypes = np.array([1], dtype=np.int16)

    # Mutate future discharge date: Day 2 vs Day 30 (strictly after pred_sec)
    toks_short, _, pref_short = build_cehrgpt_visit_sequence(
        codes=codes,
        times_sec=times,
        birth_sec=t0 - int(55 * 365.25 * SEC_PER_DAY),
        sex=1,
        layout=layout,
        visit_ids=vids,
        visit_types=vtypes,
        visit_spans_sec=np.array([int(2 * SEC_PER_DAY)], dtype=np.int64),
        max_len=64,
        pred_sec=pred_sec,
    )
    toks_long, _, _ = build_cehrgpt_visit_sequence(
        codes=codes,
        times_sec=times,
        birth_sec=t0 - int(55 * 365.25 * SEC_PER_DAY),
        sex=1,
        layout=layout,
        visit_ids=vids,
        visit_types=vtypes,
        visit_spans_sec=np.array([int(30 * SEC_PER_DAY)], dtype=np.int64),
        max_len=64,
        pred_sec=pred_sec,
    )
    np.testing.assert_array_equal(toks_short, toks_long)
    assert layout.ve_id not in toks_short.tolist()
    assert layout.inpatient_span_id(2.0) not in toks_short.tolist()
    assert layout.inpatient_span_id(30.0) not in toks_long.tolist()

    # Completed visit must emit i-D* AFTER intra-visit codes (right before [VE]), not after [VS]
    toks_done, _, _ = build_cehrgpt_visit_sequence(
        codes=codes,
        times_sec=times,
        birth_sec=t0 - int(55 * 365.25 * SEC_PER_DAY),
        sex=1,
        layout=layout,
        visit_ids=vids,
        visit_types=vtypes,
        visit_spans_sec=np.array([int(5 * SEC_PER_DAY)], dtype=np.int64),
        max_len=64,
        pred_sec=None,
    )
    tl = toks_done.tolist()
    los_tok = layout.inpatient_span_id(5.0)
    assert tl.index(6) < tl.index(los_tok) < tl.index(layout.ve_id)

    # collate_packed pins ALL is_prefix=True tokens (including [AGE] at index 1) to recency_min=0
    seq_len = len(toks_short)
    item = {
        "code": toks_short,
        "num_q": np.zeros(seq_len, dtype=np.float32),
        "num_z": np.zeros(seq_len, dtype=np.float32),
        "has_num": np.zeros(seq_len, dtype=np.float32),
        "age_yrs": np.full(seq_len, 55.0, dtype=np.float32),
        "dt_min": np.full(seq_len, 100.0, dtype=np.float32),
        "time_min": np.arange(seq_len, dtype=np.float32) * 100.0,
        "ts_pos_id": np.arange(seq_len, dtype=np.int64),
        "is_prefix": pref_short,
        "patient_feats": np.zeros(5, dtype=np.float32),
    }
    batch = collate_packed([item], fixed_total_len=64)
    assert float(batch.recency_min[0].item()) == 0.0
    assert float(batch.recency_min[1].item()) == 0.0  # [AGE] prefix also pinned!

    # Full-timeline chunking in CehrGptPretrainDataset produces >1 chunk on long timelines
    db_fp = build_synthetic_omop(tmp_path / "syn.duckdb", n_subjects=20, seed=11)
    stores = ingest_omop(db_fp, tmp_path / "store")
    ds_small = CehrGptPretrainDataset(stores["train"], max_seq_len=24)
    assert len(ds_small) > stores["train"].n_subjects


def test_b5_h9_exact_blanche_ipcw_tied_day_identity_and_nan_guards(tmp_path: Path) -> None:
    """B5 & H9: Exact Blanche (2013) tied-day IPCW identity, G(h-)=0 NaN, NaN guards, key join."""
    # Exact 4-patient counterexample:
    # Patient 0: event at day 10; Patient 1: censored at day 10;
    # Patient 2: censored at day 20; Patient 3: censored at day 30. Horizon h = 25.
    times = np.array([10.0, 10.0, 20.0, 30.0], dtype=np.float64)
    ev = np.array([1, 0, 0, 0], dtype=np.int8)
    probs = np.array([0.8, 0.4, 0.3, 0.1], dtype=np.float64)

    km = CensoringKM(times, ev == 0, is_event=ev > 0)
    # At t=10: 1 event + 1 censoring out of 4 at risk -> Y_c(10) = 4 - 1 = 3 -> G(10) = 2/3
    np.testing.assert_allclose(km.eval_left(np.array([10.0]))[0], 1.0, atol=1e-12)
    np.testing.assert_allclose(km.eval_left(np.array([10.001]))[0], 2.0 / 3.0, atol=1e-12)
    # At t=20: 1 censoring out of 2 -> G(20) = (2/3) * (1/2) = 1/3
    np.testing.assert_allclose(km.eval_left(np.array([25.0]))[0], 1.0 / 3.0, atol=1e-12)

    m = ipcw_metrics(probs, times, ev, horizon=25.0, min_g=1e-6)
    np.testing.assert_allclose(m["eff_weight_sum"], 4.0, atol=1e-12)
    np.testing.assert_allclose(m["ipcw_obs"], 0.25, atol=1e-12)

    # Unidentifiable horizon h=100 where nobody reaches h (G(100-) == 0): must return NaN!
    m_unid = ipcw_metrics(probs, times, ev, horizon=100.0)
    assert math.isnan(m_unid["auroc"])
    assert math.isnan(m_unid["ipcw_obs"])
    assert m_unid["censoring_g_h"] == 0.0

    # NaN guards across calc_ece, weighted_auroc_auprc, compute_exposures, bootstrap
    assert math.isnan(calc_ece(np.array([0, 1]), np.array([0.2, float("nan")])))
    auc_nan, auprc_nan = weighted_auroc_auprc(
        np.array([0.0, 1.0]), np.array([float("nan"), 0.5]), np.array([1.0, 1.0])
    )
    assert math.isnan(auc_nan) and math.isnan(auprc_nan)
    exp_e, _, _ = compute_exposures(
        np.array([float("nan"), -5.0, 10.0]), np.array([0, 1, 1]), np.array([0.0, 30.0])
    )
    assert np.all(np.isfinite(exp_e)) and np.all(exp_e >= 0.0)
    empty_boot = paired_patient_bootstrap(
        np.zeros(0, dtype=np.int64),
        np.zeros(0, dtype=np.int8),
        np.zeros(0, dtype=np.float64),
        np.zeros(0, dtype=np.float64),
    )
    assert math.isnan(empty_boot["delta_auroc"])

    # hazards_to_cif extrapolation past edges[-1] vs extrapolate=False
    lh = np.array([[[-5.0, -5.0], [-10.0, -10.0]]], dtype=np.float64)
    edges = np.array([0.0, 180.0, 365.0], dtype=np.float64)
    r365 = hazards_to_cif(lh, edges, horizon=365.0, cause=1, extrapolate=True)[0]
    r730 = hazards_to_cif(lh, edges, horizon=730.0, cause=1, extrapolate=True)[0]
    assert r730 > r365
    with pytest.raises(SpecError):
        hazards_to_cif(lh, edges, horizon=730.0, cause=1, extrapolate=False)

    # Key-aligned reference_preds join handles shuffled order cleanly
    ref_fp = tmp_path / "ref_preds.parquet"
    pl.DataFrame(
        {
            "subject_id": [3, 1, 2, 4],
            "prediction_time": [100, 100, 100, 100],
            "p_hat": [0.9, 0.1, 0.2, 0.8],
        }
    ).write_parquet(ref_fp)
    coh_s = SplitCohort(
        split="held_out",
        task_type="binary",
        df=pl.DataFrame({"subject_id": [1, 2, 3, 4], "prediction_time": [100, 100, 100, 100]}),
        subj_idx=np.arange(4, dtype=np.int64),
        end_pos=np.ones(4, dtype=np.int64),
        pred_sec=np.full(4, 100, dtype=np.int64),
        pred_gap_min=np.zeros(4, dtype=np.float32),
        pred_age_yrs=np.full(4, 50.0, dtype=np.float32),
        labels=np.array([0, 0, 1, 1], dtype=np.int8),
        event_time_days=np.zeros(4, dtype=np.float64),
        event_type=np.array([0, 0, 1, 1], dtype=np.int8),
        exact_lens=np.full(4, 2, dtype=np.int64),
    )
    res = evaluate_and_save_binary(
        out_dir=tmp_path / "eval_ref",
        tu_cohort=coh_s,
        p_tu=np.array([0.1, 0.2, 0.9, 0.8], dtype=np.float64),
        ho_cohort=coh_s,
        p_ho=np.array([0.1, 0.2, 0.9, 0.8], dtype=np.float64),
        reference_preds={"ref": ref_fp},
    )
    assert "vs_reference" in res and "ref" in res["vs_reference"]
    np.testing.assert_allclose(res["vs_reference"]["ref"]["delta_auroc"], 0.0, atol=1e-12)


def test_b6_b7_b8_h4_omop_sql_safety_dirty_dates_multi_op_and_cohorts(tmp_path: Path) -> None:
    """B6/B7/B8/H4: SQL quoting, dirty birth_datetime, multi-OP censoring, cohort bounds, death."""
    # Invalid memory_limit must be rejected before DuckDB executes anything
    db_fp = tmp_path / "dirty_omop.duckdb"
    con_init = duckdb.connect(str(db_fp))
    con_init.close()
    with pytest.raises(SpecError, match="memory_limit"):
        ingest_omop(db_fp, tmp_path / "bad_out", memory_limit="1GB; DROP TABLE person")

    # Build a small OMOP DB inside a SQL-keyword schema ("user") with dirty dates + multi-OP gaps
    con = duckdb.connect(str(db_fp))
    con.execute('CREATE SCHEMA "user"')
    con.execute(
        """
        CREATE TABLE "user".person (
            person_id BIGINT, gender_concept_id INTEGER,
            year_of_birth INTEGER, month_of_birth INTEGER, day_of_birth INTEGER,
            birth_datetime TIMESTAMP, race_concept_id INTEGER, ethnicity_concept_id INTEGER,
            care_site_id INTEGER
        );
        CREATE TABLE "user".observation_period (
            observation_period_id BIGINT, person_id BIGINT,
            observation_period_start_date DATE, observation_period_end_date DATE
        );
        CREATE TABLE "user".condition_occurrence (
            condition_occurrence_id BIGINT, person_id BIGINT, condition_concept_id INTEGER,
            condition_start_date DATE, condition_start_datetime TIMESTAMP,
            visit_occurrence_id BIGINT
        );
        CREATE TABLE "user".measurement (
            measurement_id BIGINT, person_id BIGINT, measurement_concept_id INTEGER,
            measurement_date DATE, measurement_datetime TIMESTAMP,
            value_as_number DOUBLE, value_as_concept_id INTEGER, unit_concept_id INTEGER,
            visit_occurrence_id BIGINT
        );
        CREATE TABLE "user".device_exposure (
            device_exposure_id BIGINT, person_id BIGINT, device_concept_id INTEGER,
            device_exposure_start_date DATE, device_exposure_start_datetime TIMESTAMP,
            visit_occurrence_id BIGINT
        );
        CREATE TABLE "user".death (
            person_id BIGINT, death_date DATE, death_datetime TIMESTAMP
        );
        CREATE TABLE "user".cohort (
            cohort_definition_id INTEGER, subject_id BIGINT,
            cohort_start_date DATE, cohort_end_date DATE
        );
        """
    )
    # 12 subjects:
    # - Subject 1 has dirty month_of_birth=0, day_of_birth=31, birth_datetime=NULL
    # - Subject 1 has TWO observation periods with a 1.5y gap:
    #   [2020-01-01..2020-06-01] and [2022-01-01..2023-01-01],
    #   and an outcome in the gap (2020-09-01) that MUST be censored at OP1 end (2020-06-01)!
    # - Subject 2 dies BEFORE tar_start (index=2020-03-01, death=2020-02-20) -> MUST be excluded!
    # - Subject 3 has target entry outside any observation_period -> MUST be excluded!
    # - Subject 4 has a rare death (only 1 dead subject in train -> < min_patient_count=5)
    # - Large race/care_site concept IDs > 1_000_000 (tests dense static_vocab without %32767)
    for pid in range(1, 13):
        mob = 0 if pid == 1 else 2
        dob = 31 if pid in (1, 2) else 15
        race = 8527 if pid % 2 == 0 else 1_500_000 + (pid % 3)
        csid = 2_000_000 + pid
        con.execute(
            'INSERT INTO "user".person VALUES (?, ?, 1970, ?, ?, NULL, ?, 38003564, ?)',
            [pid, 8507 if pid % 2 == 0 else 8532, mob, dob, race, csid],
        )
        if pid == 1:
            con.execute(
                'INSERT INTO "user".observation_period '
                "VALUES (1, 1, DATE '2020-01-01', DATE '2020-06-01')"
            )
            con.execute(
                'INSERT INTO "user".observation_period '
                "VALUES (2, 1, DATE '2022-01-01', DATE '2023-01-01')"
            )
        elif pid != 3:
            con.execute(
                'INSERT INTO "user".observation_period '
                "VALUES (?, ?, DATE '2020-01-01', DATE '2022-12-31')",
                [10 + pid, pid],
            )
        con.execute(
            'INSERT INTO "user".condition_occurrence '
            "VALUES (?, ?, 201826, DATE '2020-02-01', NULL, NULL)",
            [pid, pid],
        )
        con.execute(
            'INSERT INTO "user".measurement '
            "VALUES (?, ?, 3004501, DATE '2020-02-15', NULL, NULL, 45877985, 0, NULL)",
            [pid, pid],
        )
        con.execute(
            'INSERT INTO "user".device_exposure '
            "VALUES (?, ?, 4222966, DATE '2020-02-10', NULL, NULL)",
            [pid, pid],
        )
        # Target cohort entries
        con.execute(
            "INSERT INTO \"user\".cohort VALUES (1, ?, DATE '2020-03-01', DATE '2020-03-01')",
            [pid],
        )

    # Subject 1: outcome AFTER OP1 end (2020-09-01 is in gap!) -> must be censored at OP1 end!
    con.execute("INSERT INTO \"user\".cohort VALUES (2, 1, DATE '2020-09-01', DATE '2020-09-01')")
    # Subject 2: died BEFORE index_date (2020-02-20 < 2020-03-01) -> excluded from cohort!
    con.execute("INSERT INTO \"user\".death VALUES (2, DATE '2020-02-20', NULL)")
    # Subject 4: valid outcome on 2020-05-01 (day 61)
    con.execute("INSERT INTO \"user\".cohort VALUES (2, 4, DATE '2020-05-01', DATE '2020-05-01')")
    # Subject 5: rare death inside follow-up (only 2 deaths total < min_patient_count=5)
    con.execute("INSERT INTO \"user\".death VALUES (5, DATE '2020-06-01', NULL)")
    con.close()

    # Use a temp_dir containing a single quote (SQL quote breakout test!)
    quoted_tmp = tmp_path / "site's_tmp"
    quoted_tmp.mkdir()
    store_dir = tmp_path / "store's_out"
    stores = ingest_omop(
        db_fp,
        store_dir,
        cdm_schema="user",
        temp_dir=quoted_tmp,
        builder_config=TimelineStoreBuilder(min_patient_count=5, min_numeric_count=5),
        train_frac=1.0,
        tuning_frac=0.0,
    )
    tr = stores["train"]
    assert tr.vocab_df is not None
    keys = set(tr.vocab_df["canonical_key"].to_list())
    # Qualitative measurement value_as_concept_id + device_exposure + rare OMOP_DEATH preserved!
    assert "OMOP:3004501:VAL:45877985" in keys
    assert "OMOP:4222966" in keys
    assert "OMOP_DEATH" in keys
    assert (store_dir / "static_vocab.json").exists()

    # Multi-observation_period censoring for Subject 1 inside OP1 returns OP1 end, NOT OP2 end!
    idx1 = tr.subject_index(1)
    assert idx1 >= 0
    anc_in_op1 = np.array([int(datetime(2020, 2, 1, tzinfo=UTC).timestamp())], dtype=np.int64)
    op_end_1 = tr.obs_end_sec_for_anchors(idx1, anc_in_op1)[0]
    expected_op1_end = int(datetime(2020, 6, 1, 23, 59, 59, tzinfo=UTC).timestamp())
    assert op_end_1 == expected_op1_end

    # Cohort extraction checks:
    cohort = TaskCohort.from_omop_table(
        db_fp,
        stores,
        target_cohort_id=1,
        outcome_cohort_id=2,
        cohort_schema="user",
        cdm_schema="user",
        tar_start_days=1,
        tar_end_days=365,
        task_type="competing_risk",
    )
    tr_df = cohort["train"].df
    sids_present = set(tr_df["subject_id"].to_list())
    assert 2 not in sids_present, "Dead-before-TAR subject must be excluded"
    assert 3 not in sids_present, "Subject without covering observation_period must be excluded"
    row1 = tr_df.filter(pl.col("subject_id") == 1)
    assert row1["event_type"][0] == 0, "Post-OP1-end outcome must be censored at OP1 end"
    assert abs(float(row1["event_time_days"][0]) - 92.0) < 1.5  # 2020-03-01 -> 2020-06-01


def test_h3_meds_split_override_non_utc_tz_and_overlap_guard(tmp_path: Path) -> None:
    """H3: subject_splits_path reads all split dirs, rejects overlap, and converts non-UTC tz."""
    meds_dir = tmp_path / "meds"
    base = datetime(2021, 5, 1, 12, 0, tzinfo=UTC)
    for sp, sids in (("train", [1, 2, 3]), ("tuning", [4, 5]), ("held_out", [6])):
        d = meds_dir / "data" / sp
        d.mkdir(parents=True)
        rows = []
        for sid in sids:
            rows.append({"subject_id": sid, "time": base, "code": "DIAG//A", "numeric_value": None})
            rows.append(
                {
                    "subject_id": sid,
                    "time": base + timedelta(hours=2),
                    "code": "DIAG//B",
                    "numeric_value": None,
                }
            )
        pl.DataFrame(rows).write_parquet(d / "p0.parquet")

    # Custom splits file (UPPERCASE) overrides split dirs & must read ALL 6 subjects
    splits_fp = tmp_path / "splits.parquet"
    pl.DataFrame(
        {
            "subject_id": [1, 2, 3, 4, 5, 6],
            "split": ["TRAIN", "TRAIN", "TRAIN", "VAL", "TEST", "TEST"],
        }
    ).write_parquet(splits_fp)
    stores = ingest_meds(
        meds_dir,
        tmp_path / "store",
        subject_splits_path=splits_fp,
        builder_config=TimelineStoreBuilder(min_patient_count=1),
    )
    total_subj = sum(st.n_subjects for st in stores.values())
    assert total_subj == 6, f"Expected all 6 subjects across split dirs, got {total_subj}"

    # Non-UTC prediction_time (America/New_York = UTC-4 in May):
    # 08:30 EDT == 12:30 UTC -> strictly between 12:00 UTC and 14:00 UTC -> end_pos=1!
    lbl_dir = tmp_path / "labels"
    lbl_dir.mkdir()
    edt_time = datetime(2021, 5, 1, 8, 30, tzinfo=ZoneInfo("America/New_York"))
    for sp, sids in (("train", [1, 2]), ("tuning", [4]), ("held_out", [5, 6])):
        pl.DataFrame(
            {
                "subject_id": sids,
                "prediction_time": [edt_time] * len(sids),
                "boolean_value": [i % 2 == 0 for i in range(len(sids))],
            }
        ).write_parquet(lbl_dir / f"{sp}.parquet")
    coh = TaskCohort.from_meds(lbl_dir, stores, task_type="binary")
    assert int(coh["train"].end_pos[0]) == 1

    # Duplicate subject across two splits must raise DataError
    bad_splits = tmp_path / "bad_splits.parquet"
    pl.DataFrame({"subject_id": [1, 1, 2], "split": ["train", "held_out", "train"]}).write_parquet(
        bad_splits
    )
    with pytest.raises(DataError, match="multiple splits"):
        ingest_meds(
            meds_dir,
            tmp_path / "store_bad",
            subject_splits_path=bad_splits,
            builder_config=TimelineStoreBuilder(min_patient_count=1),
        )


def test_b9_ohdsi_small_cell_complementary_suppression_and_vocab_scrub(tmp_path: Path) -> None:
    """B9: Complementary suppression, full outcome redaction, missing run_dir, vocab scrub."""
    # Missing run_dir must raise DataError
    with pytest.raises(DataError):
        apollo.export_study(tmp_path / "does_not_exist", tmp_path / "exp_fail")

    # Summary with n_ho=100, pos_ho=98 -> complement n - pos = 2 < 5 -> must redact ALL metrics!
    run_dir = tmp_path / "run"
    ev_dir = run_dir / "eval" / "task_a"
    ev_dir.mkdir(parents=True)
    summary = {
        "n_ho": 100,
        "pos_ho": 98,
        "held_out": {
            "auroc": 0.87,
            "auprc": 0.91,
            "brier": 0.05,
            "ipcw_obs": 0.98,
            "eff_weight_sum": 100.0,
        },
        "platt": {"a": 1.1, "b": -0.2},
        "checkpoint": "/secret/hospital/enclave/model_dir",
    }
    (ev_dir / "summary.json").write_text(json.dumps(summary))

    exp_fp = apollo.export_study(run_dir, tmp_path / "exp", spec=ExportSpec(min_cell_count=5))
    payload = json.loads(exp_fp.read_text())
    rec = next(iter(payload["summaries"].values()))
    assert rec["pos_ho"] == "<suppressed:5>"
    # Entire held_out & platt blocks are redacted to "<suppressed:5>" whenever cell/complement <5
    assert rec["held_out"] == "<suppressed:5>"
    assert rec["platt"] == "<suppressed:5>"
    assert "/secret/hospital" not in exp_fp.read_text()

    # Checkpoint vocab scrubbing: counts 1..4 must be nulled out in saved vocab.parquet
    db_fp = build_synthetic_omop(tmp_path / "syn.duckdb", n_subjects=20, seed=1)
    stores = ingest_omop(
        db_fp,
        tmp_path / "store",
        builder_config=TimelineStoreBuilder(min_patient_count=1, min_numeric_count=5),
    )
    ckpt = apollo.pretrain(
        stores,
        recipe=UnifiedV2(size="tiny", backbone="causal_transformer", compile_flex=False),
        pretrain_spec=PretrainSpec(
            max_seq_len=32,
            pack_tokens=128,
            target_tokens=256,
            eval_every=2,
            val_batches=1,
            surv_code_targets=4,
            surv_lab_targets=2,
            num_workers=0,
            compile_flex=False,
        ),
        out_dir=tmp_path / "pt",
    )
    saved_vocab = pl.read_parquet(ckpt / "vocab.parquet")
    if "train_patient_count" in saved_vocab.columns:
        non_null_pos = saved_vocab.filter(
            pl.col("train_patient_count").is_not_null() & (pl.col("train_patient_count") > 0)
        )
        assert non_null_pos.filter(pl.col("train_patient_count") < 5).height == 0


def test_b11_h1_h2_checkpoint_tamper_modes_probe_cache_and_ft_weights(tmp_path: Path) -> None:
    """B11/H1/H2: SHA-256 tamper -> CheckpointError, linear_probe & zeroshot, FT weight save."""
    db_fp = build_synthetic_omop(tmp_path / "syn.duckdb", n_subjects=40, seed=2)
    stores = ingest_omop(db_fp, tmp_path / "store")
    ckpt = apollo.pretrain(
        stores,
        recipe=UnifiedV2(size="tiny", backbone="causal_transformer", compile_flex=False),
        pretrain_spec=PretrainSpec(
            max_seq_len=64,
            pack_tokens=256,
            target_tokens=512,
            eval_every=4,
            val_batches=1,
            surv_code_targets=6,
            surv_lab_targets=2,
            num_workers=0,
            compile_flex=False,
        ),
        out_dir=tmp_path / "pt",
    )

    # Corrupt 1 byte in a copy of model.safetensors -> load_checkpoint must raise CheckpointError
    tampered = tmp_path / "tampered_ckpt"
    tampered.mkdir()
    for f in ckpt.iterdir():
        (tampered / f.name).write_bytes(f.read_bytes())
    raw = bytearray((tampered / "model.safetensors").read_bytes())
    raw[-1] ^= 0xFF
    (tampered / "model.safetensors").write_bytes(bytes(raw))
    with pytest.raises(CheckpointError):
        load_checkpoint(tampered, compile_flex=False)

    # Adapt modes: linear_probe, zeroshot, and both (saving FT weights!)
    cohort = TaskCohort.from_omop_table(
        db_fp,
        stores,
        target_cohort_id=1,
        outcome_cohort_id=2,
        tar_start_days=1,
        tar_end_days=1095,
        task_type="binary",
        require_time_at_risk=False,
        max_seq_len=64,
    )
    lp = apollo.adapt(
        ckpt,
        stores,
        cohort,
        adapt_spec=AdaptSpec(
            task_type="binary",
            mode="linear_probe",
            max_seq_len=64,
            pack_tokens=256,
            probe_epochs=1,
            probe_max_steps=3,
            num_workers=0,
            compile_flex=False,
        ),
        out_dir=tmp_path / "eval_lp",
    )
    assert (
        "linear_probe" in lp
        and (tmp_path / "eval_lp" / "linear_probe" / "head_state.safetensors").exists()
    )

    zs = apollo.adapt(
        ckpt,
        stores,
        cohort,
        adapt_spec=AdaptSpec(
            task_type="binary",
            mode="zeroshot",
            max_seq_len=64,
            pack_tokens=256,
            tar_days=365.0,
            zeroshot_target_codes=(4, 5),
            zeroshot_n_rollouts=2,
            num_workers=0,
            compile_flex=False,
        ),
        out_dir=tmp_path / "eval_zs",
    )
    assert "zeroshot" in zs

    both_dir = tmp_path / "eval_both"
    res_both = apollo.adapt(
        ckpt,
        stores,
        cohort,
        adapt_spec=AdaptSpec(
            task_type="binary",
            mode="both",
            max_seq_len=64,
            pack_tokens=256,
            probe_epochs=1,
            probe_max_steps=3,
            ft_epochs=1,
            ft_max_epochs=1,
            ft_max_steps=3,
            min_steps=1,
            save_ft_checkpoint=True,
            num_workers=0,
            compile_flex=False,
        ),
        out_dir=both_dir,
    )
    assert "ep_probe" in res_both and "ft" in res_both
    assert (both_dir / "ft" / "backbone" / "model.safetensors").exists()
    assert (both_dir / "ft" / "head_state.safetensors").exists()

    # Re-run with reuse_cached_probe=True must reload ep_probe summary into return dict
    res_cached = apollo.adapt(
        ckpt,
        stores,
        cohort,
        adapt_spec=AdaptSpec(
            task_type="binary",
            mode="both",
            max_seq_len=64,
            pack_tokens=256,
            probe_epochs=1,
            probe_max_steps=3,
            ft_epochs=1,
            ft_max_epochs=1,
            ft_max_steps=3,
            min_steps=1,
            reuse_cached_probe=True,
            save_ft_checkpoint=False,
            num_workers=0,
            compile_flex=False,
        ),
        out_dir=both_dir,
    )
    assert "ep_probe" in res_cached and "ft" in res_cached

    with pytest.raises(SpecError):
        AdaptSpec(mode="bogus_mode")  # type: ignore[arg-type]


def test_b12_h5_every_query_unbiased_censoring_and_delphi_mask_ties(tmp_path: Path) -> None:
    """B12 & H5: EveryQuery unbiased censoring + chunked attn; Delphi mask_ties & no-event CIF."""
    # 1. EveryQueryHead chunked attention matches small-pack output & handles Q=600 cleanly
    head = EveryQueryHead(hidden_size=32, num_heads=4, query_chunk_size=128)
    item_eq1 = {
        "code": np.ones(128, dtype=np.int64),
        "num_q": np.zeros(128, dtype=np.float32),
        "num_z": np.zeros(128, dtype=np.float32),
        "has_num": np.zeros(128, dtype=np.float32),
        "age_yrs": np.full(128, 50.0, dtype=np.float32),
        "dt_min": np.zeros(128, dtype=np.float32),
        "time_min": np.zeros(128, dtype=np.float32),
        "ts_pos_id": np.arange(128, dtype=np.int64),
        "is_prefix": np.array([True] + [False] * 127, dtype=bool),
        "patient_feats": np.zeros(5, dtype=np.float32),
    }
    pb_eq = collate_packed([item_eq1, item_eq1], fixed_total_len=256)
    h_tok = torch.randn(1, 256, 32)
    q_doc = torch.randint(0, 2, (600,), dtype=torch.long)
    q_anc = torch.where(q_doc == 0, torch.randint(0, 128, (600,)), torch.randint(128, 256, (600,)))
    q_code = torch.randint(4, 20, (600,), dtype=torch.long)
    q_hor = torch.tensor([30.0, 180.0, 365.0], dtype=torch.float32)[
        torch.randint(0, 3, (600,), dtype=torch.long)
    ]
    emb_w = torch.randn(32, 32)
    l_occ, l_cens = head.forward_queries(
        h_tok,
        pb_eq,
        emb_w,
        anc_idx=q_anc,
        q_doc_id=q_doc,
        target_code=q_code,
        horizon_days=q_hor,
    )
    assert l_occ.shape == (600,) and l_cens.shape == (600,)
    assert torch.isfinite(l_occ).all() and torch.isfinite(l_cens).all()

    # 2. EveryQueryPretrainDataset censoring flag is purely administrative (independent of hit)
    db_fp = build_synthetic_omop(tmp_path / "syn.duckdb", n_subjects=20, seed=6)
    stores = ingest_omop(db_fp, tmp_path / "store")
    eq_ds = EveryQueryPretrainDataset(
        stores["train"], max_seq_len=64, horizons_days=(36500.0,), queries_per_chunk=16, seed=1
    )
    item = eq_ds[0]
    # 100-year horizon strictly exceeds 5-year OP -> ALL queries administratively censored!
    assert np.all(item["eq_y_cens"] == 1.0)

    # 3. Delphi mask_ties=True prevents simultaneous same-day code leakage
    spec = Delphi2M(size="tiny", compile_flex=False).build_model_spec(32)
    assert spec.delphi_t_min_days == 0.0
    model = DelphiFoundationModel(spec).eval()
    base_item = {
        "code": np.array([1, 5, 6, 7, 8], dtype=np.int64),
        "num_q": np.zeros(5, dtype=np.float32),
        "num_z": np.zeros(5, dtype=np.float32),
        "has_num": np.zeros(5, dtype=np.float32),
        # Token 0 is BOS at age 49.0; tokens 1, 2, 3 share EXACT same age 50.0; token 4 at 51.0.
        "age_yrs": np.array([49.0, 50.0, 50.0, 50.0, 51.0], dtype=np.float32),
        "dt_min": np.array([0.0, 365.25 * 1440.0, 0.0, 0.0, 365.25 * 1440.0], dtype=np.float32),
        "time_min": np.array(
            [0.0, 365.25 * 1440.0, 365.25 * 1440.0, 365.25 * 1440.0, 730.5 * 1440.0],
            dtype=np.float32,
        ),
        "ts_pos_id": np.array([0, 1, 1, 1, 2], dtype=np.int64),
        "is_prefix": np.array([True, False, False, False, False], dtype=bool),
        "patient_feats": np.zeros(5, dtype=np.float32),
    }
    mut_item = dict(base_item)
    mut_item["code"] = np.array([1, 19, 6, 7, 8], dtype=np.int64)  # Mutate simultaneous token 1!
    b1 = collate_packed([base_item], fixed_total_len=16)
    b2 = collate_packed([mut_item], fixed_total_len=16)
    with torch.no_grad():
        h1 = model.encode(b1, mask_ties=True)
        h2 = model.encode(b2, mask_ties=True)
    # Pos 2 predicts token 3 (also at age 50.0): mask_ties restricts attention strictly to age<50.0
    # (only pos 0), so mutating simultaneous token 1 at age 50.0 CANNOT leak into h[0, 2]!
    torch.testing.assert_close(h1[0, 2], h2[0, 2], atol=1e-6, rtol=1e-6)
    # Pos 3 predicts token 4 at age 51.0 (>50.0), so it CAN attend to age 50.0 (token 1) -> differs!
    assert not torch.allclose(h1[0, 3], h2[0, 3], atol=1e-5)

    # Zero-shot competing CIF excludes no_event_token_id from hazard total
    cif1 = model.predict_zeroshot_risk(b1, horizon_days=365.0, competing=True)
    assert cif1.shape == (1, spec.vocab_size) and 0.0 <= float(cif1[0, 7].item()) <= 1.0
    with torch.no_grad():
        model.lm_head.weight[model.no_event_token_id].add_(50.0)
    cif2 = model.predict_zeroshot_risk(b1, horizon_days=365.0, competing=True)
    torch.testing.assert_close(cif1[0, 7], cif2[0, 7], atol=1e-6, rtol=1e-6)


def test_b13_packing_null_key_gradcheck_and_store_spawn_pickle(tmp_path: Path) -> None:
    """B13: Zero-len rejection, per-token pad doc_id, NullKey gradcheck, tiny store pickle."""
    # Zero-length segment rejected in collate_packed and PackedBatch
    with pytest.raises(DataError):
        collate_packed(
            [
                {
                    "code": np.zeros(0, dtype=np.int64),
                    "num_q": np.zeros(0, dtype=np.float32),
                    "num_z": np.zeros(0, dtype=np.float32),
                    "has_num": np.zeros(0, dtype=np.float32),
                    "age_yrs": np.zeros(0, dtype=np.float32),
                    "dt_min": np.zeros(0, dtype=np.float32),
                    "time_min": np.zeros(0, dtype=np.float32),
                    "ts_pos_id": np.zeros(0, dtype=np.int64),
                    "is_prefix": np.zeros(0, dtype=bool),
                    "patient_feats": np.zeros(5, dtype=np.float32),
                }
            ],
            fixed_total_len=16,
        )

    # Per-token distinct doc_id on trailing pad tokens (eliminates O(pad^2) dense FlexAttention)
    item = {
        "code": np.array([1, 5, 6], dtype=np.int64),
        "num_q": np.zeros(3, dtype=np.float32),
        "num_z": np.zeros(3, dtype=np.float32),
        "has_num": np.zeros(3, dtype=np.float32),
        "age_yrs": np.full(3, 40.0, dtype=np.float32),
        "dt_min": np.zeros(3, dtype=np.float32),
        "time_min": np.zeros(3, dtype=np.float32),
        "ts_pos_id": np.arange(3, dtype=np.int64),
        "is_prefix": np.array([True, False, False], dtype=bool),
        "patient_feats": np.zeros(5, dtype=np.float32),
    }
    pb = collate_packed([item], fixed_total_len=16)
    pad_dids = pb.doc_id[3:].tolist()
    assert len(set(pad_dids)) == 13 and min(pad_dids) >= 1

    # PackedBatch rejects non-strictly increasing cu_seqlens directly
    with pytest.raises(DataError):
        PackedBatch(
            code=pb.code,
            num_q=pb.num_q,
            num_z=pb.num_z,
            has_num=pb.has_num,
            age_yrs=pb.age_yrs,
            dt_min=pb.dt_min,
            time_min=pb.time_min,
            position_ids=pb.position_ids,
            ts_pos_id=pb.ts_pos_id,
            is_prefix=pb.is_prefix,
            doc_id=pb.doc_id,
            cu_seqlens=torch.tensor([0, 3, 3, 16], dtype=torch.long),
            last_idx=pb.last_idx,
            recency_min=pb.recency_min,
            row_indices=pb.row_indices,
            patient_feats=pb.patient_feats,
            pred_gap_min=pb.pred_gap_min,
            pred_age_yrs=pb.pred_age_yrs,
        )

    # NullKeyEfficientProbing finite-difference gradient check (verifies detached shift `m`)
    torch.manual_seed(0)
    ep = NullKeyEfficientProbing(hidden_size=8, n_queries=2, d_q=4, d_v=4, use_x0=False)
    h = torch.randn(1, 16, 8, dtype=torch.float32, requires_grad=True)
    # Give token 2 a huge recency so (scores - m) hits the -50 clamp, testing zero phantom grad!
    pb_g = collate_packed(
        [{**item, "dt_min": np.array([0.0, 0.0, 1e6], dtype=np.float32)}], fixed_total_len=16
    )
    out = ep(h, pb_g)
    loss_ep = (out**2).sum()
    loss_ep.backward()
    assert h.grad is not None and torch.isfinite(h.grad).all()
    # Numerical central-difference check on active token 1
    eps = 1e-3
    h_base = h.detach().clone()
    g_ana = h.grad[0, 1, 0].item()
    with torch.no_grad():
        hp = h_base.clone()
        hp[0, 1, 0] += eps
        hm = h_base.clone()
        hm[0, 1, 0] -= eps
        g_num = (((ep(hp, pb_g) ** 2).sum() - (ep(hm, pb_g) ** 2).sum()) / (2 * eps)).item()
    assert abs(g_ana - g_num) < 2e-2, f"grad mismatch: analytic={g_ana}, numeric={g_num}"

    # TimelineStore spawn-safe pickle size < 10 KB and roundtrip preserves arrays
    db_fp = build_synthetic_omop(tmp_path / "syn.duckdb", n_subjects=20, seed=3)
    stores = ingest_omop(db_fp, tmp_path / "store")
    tr = stores["train"]
    blob = pickle.dumps(tr)
    assert len(blob) < 10_000, f"TimelineStore pickle too large ({len(blob)} bytes)"
    tr_rt: TimelineStore = pickle.loads(blob)
    assert tr_rt.n_subjects == tr.n_subjects
    np.testing.assert_array_equal(tr_rt.subject_ids, tr.subject_ids)

    # estimate_null_survival_stats runs cleanly with ontology rollup & produces finite hazards
    surv_spec = build_survival_target_spec(tr, n_code_targets=4, n_lab_targets=2)
    null_stats = estimate_null_survival_stats(tr, surv_spec, rollup_ancestors=True, n_chunks=20)
    assert np.all(np.isfinite(null_stats["null_log_haz"]))


def test_b10_h10_prognos_bridge_scaling_demographics_recipes_and_refit(tmp_path: Path) -> None:
    """B10 & H10: prognos robust scaling, binary 0 skip, Demographics, recipes, with_rounds(0)."""
    env_src = os.environ.get("PROGNOS_SRC")
    if env_src:
        prognos_src = Path(env_src)
        if prognos_src.is_dir() and str(prognos_src) not in sys.path:
            sys.path.insert(0, str(prognos_src))
    pytest.importorskip("prognos", reason="OHDSI/prognos not available")
    from prognos.extend import Features, TrainingData  # type: ignore[import-not-found]

    from apollo.bridge.prognos import (
        ApolloBinaryEstimator,
        ApolloSurvivalEstimator,
        _fit_column_numeric_stats,
        _parse_reference_metadata,
        _PrognosFeaturesDataset,
    )

    # Pretrain UnifiedV2 + CEHR-GPT tiny checkpoints
    db_fp = build_synthetic_omop(tmp_path / "syn.duckdb", n_subjects=32, seed=8)
    stores = ingest_omop(db_fp, tmp_path / "store")
    pt_spec = PretrainSpec(
        max_seq_len=64,
        pack_tokens=256,
        target_tokens=512,
        eval_every=4,
        val_batches=1,
        surv_code_targets=4,
        surv_lab_targets=2,
        num_workers=0,
        compile_flex=False,
    )
    ckpt_uv2 = apollo.pretrain(
        stores,
        recipe=UnifiedV2(size="tiny", backbone="causal_transformer", compile_flex=False),
        pretrain_spec=pt_spec,
        out_dir=tmp_path / "pt_uv2",
    )
    ckpt_cgpt = apollo.pretrain(
        stores,
        recipe=CEHRGPT(size="tiny", compile_flex=False),
        pretrain_spec=pt_spec,
        out_dir=tmp_path / "pt_cgpt",
    )

    # Partial store_dir without row_lookup_path must raise SpecError
    with pytest.raises(SpecError):
        ApolloBinaryEstimator(checkpoint_dir=str(ckpt_uv2), store_dir=str(tmp_path / "store"))

    # Standalone Features with raw 105 mg/dL Glucose, explicit binary 0.0, and OMOP Demographics
    ref = pa.table(
        {
            "covariate_id": pa.array([101, 102, 103, 104, 105], type=pa.int64()),
            "concept_id": pa.array([-1, 8507, 201826, 3004501, 320128], type=pa.int64()),
            "is_binary": pa.array([False, True, True, False, True], type=pa.bool_()),
            "covariate_name": pa.array(
                ["age in years", "sex = male", "T2DM", "Glucose mg/dL", "HTN"], type=pa.string()
            ),
        }
    )
    rng = np.random.default_rng(42)
    r_l, c_l, v_l, d_l = [], [], [], []
    n_rows = 24
    rids = np.arange(1, n_rows + 1, dtype=np.int64)
    for i, rid in enumerate(rids.tolist()):
        # Age = 65 + i%10, Sex = male on even rows
        r_l.extend([rid, rid, rid, rid])
        c_l.extend([101, 102, 103, 105])
        v_l.extend([65.0 + (i % 10), 1.0 if i % 2 == 0 else 0.0, 1.0, 0.0])  # HTN is explicit 0.0!
        d_l.extend([None, None, None, None])
        # Raw mg/dL Glucose around 105 +/- 15 (would saturate old raw clip to z=20, q=1.0!)
        for d_off in (-60, -10):
            r_l.append(rid)
            c_l.append(104)
            v_l.append(float(rng.normal(105.0, 15.0)))
            d_l.append(d_off)

    tbl = pa.table(
        {
            "row_id": pa.array(r_l, type=pa.int64()),
            "covariate_id": pa.array(c_l, type=pa.int64()),
            "value": pa.array(v_l, type=pa.float64()),
            "day_offset": pa.array(d_l, type=pa.int32()),
        }
    )
    feats = Features.from_arrow(tbl, ref, row_ids=rids)
    model_uv2, _, vocab_uv2 = load_checkpoint(ckpt_uv2, compile_flex=False)
    _, is_bin, cov_keys, demo = _parse_reference_metadata(
        feats.reference, vocab_uv2, model_uv2.spec.vocab_size
    )
    nstats = _fit_column_numeric_stats(feats, is_binary=is_bin, cov_keys=cov_keys, demo=demo)
    ds = _PrognosFeaturesDataset(
        feats,
        model_spec=model_uv2.spec,
        ckpt_vocab=vocab_uv2,
        max_seq_len=64,
        numeric_stats=nstats,
    )
    item0 = ds[0]
    # Demographics parsed (age 65.0, male=1.0) rather than hardcoded 50.0 / 0.0!
    assert abs(float(item0["pred_age_yrs"]) - 65.0) < 1e-4
    assert float(item0["patient_feats"][0]) == 1.0
    # Raw 105 mg/dL Glucose is robustly scaled near z ~ 0 (NOT clamped at +20.0!)
    num_mask = item0["has_num"] > 0.5
    assert bool(num_mask.any())
    assert float(np.max(np.abs(item0["num_z"][num_mask]))) < 5.0
    # Explicit binary 0.0 (HTN) was skipped: BOS + T2DM + 2 Glucose = 4 tokens total!
    assert len(item0["code"]) == 4

    # Tokenized recipe (CEHR-GPT) rejected cleanly in standalone mode
    td = TrainingData(
        features=feats,
        outcome=np.array([i % 2 == 0 for i in range(n_rows)], dtype=np.bool_),
        days_at_risk=np.full(n_rows, 180, dtype=np.int64),
        validation=None,
        seed=1,
        threads=1,
    )
    with pytest.raises(SpecError, match=r"Standalone prognos\.Features"):
        ApolloBinaryEstimator(checkpoint_dir=str(ckpt_cgpt), epochs=1, device="cpu").fit(td)

    # Survival extrapolation past max(dar_tr)=180 -> risk(730) > risk(180) (no flat freeze!)
    surv_est = ApolloSurvivalEstimator(
        checkpoint_dir=str(ckpt_uv2),
        mode="ft",
        epochs=1,
        max_seq_len=64,
        pack_tokens=256,
        device="cpu",
    )
    # with_rounds(0) on mode="ft" preserves Stage-1 epochs and skips Stage-2 FT cleanly
    est_zero_ft = surv_est.with_rounds(0)
    assert est_zero_ft.epochs == 1 and est_zero_ft.ft_epochs == 0
    fitted_s = est_zero_ft.fit(td)
    p_s = fitted_s.predict_risk(feats, horizons=[90, 180, 730])
    assert np.all(p_s[:, 2] > p_s[:, 1])

    # Store mode supports CEHR-GPT AND verifies row_lookup SHA-256 on load_fitted
    ho_st = stores["held_out"]
    n_ho = min(6, ho_st.n_subjects)
    l_rows = []
    for i in range(n_ho):
        o0 = int(ho_st.offsets[i])
        o1 = int(ho_st.offsets[i + 1])
        l_rows.append(
            {
                "row_id": i + 1,
                "subject_id": int(ho_st.subject_ids[i]),
                "prediction_time_sec": int(ho_st.times_sec[o0 + max(0, (o1 - o0) // 2)]),
            }
        )
    l_fp = tmp_path / "lookup_a.parquet"
    pl.DataFrame(l_rows).write_parquet(l_fp)
    l_fp_b = tmp_path / "lookup_b.parquet"
    pl.DataFrame(
        [{**r, "prediction_time_sec": r["prediction_time_sec"] + 60} for r in l_rows]
    ).write_parquet(l_fp_b)

    f_ho = Features.from_arrow(
        tbl.filter(pa.compute.is_in(tbl["row_id"], value_set=pa.array(list(range(1, n_ho + 1))))),
        ref,
        row_ids=np.arange(1, n_ho + 1, dtype=np.int64),
    )
    td_ho = TrainingData(
        features=f_ho,
        outcome=np.array([i % 2 == 0 for i in range(n_ho)], dtype=np.bool_),
        days_at_risk=np.full(n_ho, 180, dtype=np.int64),
        validation=None,
        seed=1,
        threads=1,
    )
    cgpt_est = ApolloBinaryEstimator(
        checkpoint_dir=str(ckpt_cgpt),
        store_dir=str(tmp_path / "store"),
        row_lookup_path=str(l_fp),
        allowed_splits=("held_out",),
        epochs=1,
        max_seq_len=64,
        pack_tokens=256,
        device="cpu",
    )
    fitted_cgpt = cgpt_est.fit(td_ho)
    p_cgpt = fitted_cgpt.predict_risk(f_ho)
    assert p_cgpt.shape == (n_ho,) and np.all(np.isfinite(p_cgpt))
    save_dir = tmp_path / "saved_cgpt"
    fitted_cgpt.save(save_dir)
    # Loading with mismatched row_lookup_path must raise DataError
    bad_est = ApolloBinaryEstimator(
        checkpoint_dir=str(ckpt_cgpt),
        store_dir=str(tmp_path / "store"),
        row_lookup_path=str(l_fp_b),
        allowed_splits=("held_out",),
        device="cpu",
    )
    with pytest.raises(DataError, match="SHA-256 mismatch"):
        bad_est.load_fitted(save_dir)
    # Explicit rebind via fitted.with_store(...) succeeds cleanly!
    rebound = cgpt_est.load_fitted(save_dir).with_store(
        tmp_path / "store", l_fp_b, allowed_splits=("held_out",)
    )
    assert rebound.predict_risk(f_ho).shape == (n_ho,)


# ======================================================================================
# Round 3 regression tests (covering ALL Round 2 BLOCKER / HIGH / MEDIUM review findings)
# ======================================================================================


def test_r3_b1_prognos_multi_split_missing_subject_and_ft_rounds(tmp_path: Path) -> None:
    """R3-B1 / H-R2-4 / R1-M1: Multi-split subject lookup (>=0), missing sid error, 1-based FT."""
    env_src = os.environ.get("PROGNOS_SRC")
    if env_src:
        prognos_src = Path(env_src)
        if prognos_src.is_dir() and str(prognos_src) not in sys.path:
            sys.path.insert(0, str(prognos_src))
    pytest.importorskip("prognos", reason="OHDSI/prognos not available")
    from prognos.extend import Features, TrainingData  # type: ignore[import-not-found]

    from apollo.bridge.prognos import (
        ApolloBinaryEstimator,
        _fit_column_numeric_stats,
        _open_store_splits,
        _parse_reference_metadata,
        _PrognosFeaturesDataset,
        _StoreFeaturesDataset,
    )

    db_fp = build_synthetic_omop(tmp_path / "syn.duckdb", n_subjects=45, seed=21)
    stores = ingest_omop(db_fp, tmp_path / "store")
    pt_spec = PretrainSpec(
        max_seq_len=64,
        pack_tokens=256,
        target_tokens=256,
        eval_every=4,
        val_batches=1,
        surv_code_targets=4,
        surv_lab_targets=2,
        num_workers=0,
        compile_flex=False,
    )
    ckpt = apollo.pretrain(
        stores,
        recipe=UnifiedV2(size="tiny", backbone="causal_transformer", compile_flex=False),
        pretrain_spec=pt_spec,
        out_dir=tmp_path / "pt",
    )
    model, _, ckpt_vocab = load_checkpoint(ckpt, compile_flex=False)

    # Multi-split lookup MUST route tuning & held_out subjects to their TRUE stores (not train[-1]!)
    open_sts = _open_store_splits(
        tmp_path / "store", allowed_splits=("train", "tuning", "held_out")
    )
    tu_st, ho_st = stores["tuning"], stores["held_out"]
    tu_sid = int(tu_st.subject_ids[0])
    ho_sid = int(ho_st.subject_ids[0])
    tu_t = int(tu_st.times_sec[int(tu_st.offsets[1]) - 1])
    ho_t = int(ho_st.times_sec[int(ho_st.offsets[1]) - 1])
    lookup = {1: (tu_sid, tu_t), 2: (ho_sid, ho_t)}

    ds_multi = _StoreFeaturesDataset(
        np.array([1, 2], dtype=np.int64),
        model_spec=model.spec,
        stores=open_sts,
        row_lookup=lookup,
        ckpt_vocab=ckpt_vocab,
        max_seq_len=64,
        warn_train_split=False,
    )
    item_tu = ds_multi[0]
    item_ho = ds_multi[1]
    exp_tu_age = (float(tu_t) - float(tu_st.birth_sec[0])) / 31556952.0
    exp_ho_age = (float(ho_t) - float(ho_st.birth_sec[0])) / 31556952.0
    assert abs(float(item_tu["pred_age_yrs"]) - exp_tu_age) < 1e-3
    assert abs(float(item_ho["pred_age_yrs"]) - exp_ho_age) < 1e-3
    assert len(item_tu["code"]) >= 2 and len(item_ho["code"]) >= 2

    # Nonexistent subject_id MUST raise DataError (never silently index train[-1]!)
    with pytest.raises(DataError, match="not found"):
        _StoreFeaturesDataset(
            np.array([99], dtype=np.int64),
            model_spec=model.spec,
            stores=open_sts,
            row_lookup={99: (999_999_999, tu_t)},
            ckpt_vocab=ckpt_vocab,
            max_seq_len=64,
            warn_train_split=False,
        )

    # 1-based best_rounds for mode="ft" (prognos CV rejects best_rounds < 1) + IQR scaling parity
    ref = pa.table(
        {
            "covariate_id": pa.array([101, 102], type=pa.int64()),
            "concept_id": pa.array([201826, 3004501], type=pa.int64()),
            "is_binary": pa.array([True, False], type=pa.bool_()),
            "covariate_name": pa.array(["T2DM", "Glucose"], type=pa.string()),
        }
    )
    n_r = 16
    rids = np.arange(1, n_r + 1, dtype=np.int64)
    vals = np.linspace(80.0, 120.0, n_r)
    tbl = pa.table(
        {
            "row_id": pa.array(np.repeat(rids, 2), type=pa.int64()),
            "covariate_id": pa.array([101, 102] * n_r, type=pa.int64()),
            "value": pa.array([v for x in vals for v in (1.0, float(x))], type=pa.float64()),
            "day_offset": pa.array([-10, -5] * n_r, type=pa.int32()),
        }
    )
    feats = Features.from_arrow(tbl, ref, row_ids=rids)
    _, is_bin, cov_keys, demo = _parse_reference_metadata(
        feats.reference, ckpt_vocab, model.spec.vocab_size
    )
    nstats = _fit_column_numeric_stats(feats, is_binary=is_bin, cov_keys=cov_keys, demo=demo)
    ds_f = _PrognosFeaturesDataset(
        feats,
        model_spec=model.spec,
        ckpt_vocab=ckpt_vocab,
        max_seq_len=64,
        numeric_stats=nstats,
    )
    # Exact IQR parity with TimelineStoreBuilder (no 1.349x factor)
    med_exp = float(np.median(vals))
    iqr_exp = float(np.percentile(vals, 75) - np.percentile(vals, 25))
    assert abs(float(ds_f._scale[1]) - max(iqr_exp, 1e-6)) < 1e-6
    assert abs(float(ds_f._med[1]) - med_exp) < 1e-6

    est_ft = ApolloBinaryEstimator(
        checkpoint_dir=str(ckpt),
        mode="ft",
        epochs=1,
        ft_epochs=2,
        max_seq_len=64,
        pack_tokens=256,
        device="cpu",
    )
    assert est_ft.with_rounds(1).ft_epochs == 0
    assert est_ft.with_rounds(3).ft_epochs == 2
    va_td = TrainingData(
        features=feats,
        outcome=np.array([i % 2 == 0 for i in range(n_r)], dtype=np.bool_),
        days_at_risk=np.full(n_r, 180, dtype=np.int64),
        validation=None,
        seed=1,
        threads=1,
    )
    td_val = TrainingData(
        features=feats,
        outcome=np.array([i % 2 == 0 for i in range(n_r)], dtype=np.bool_),
        days_at_risk=np.full(n_r, 180, dtype=np.int64),
        validation=va_td,
        seed=1,
        threads=1,
    )
    fitted_ft = est_ft.fit(td_val)
    assert fitted_ft.best_rounds is not None and fitted_ft.best_rounds >= 1


def test_r3_b2_cli_benchmark_default_backbone_omitted(tmp_path: Path) -> None:
    """R3-B2: `apollo benchmark` without --backbone works on clmbr_t,motor (no TypeError)."""
    db_fp = build_synthetic_omop(tmp_path / "syn.duckdb", n_subjects=36, seed=22)
    store_dir = tmp_path / "store"
    ingest_omop(db_fp, store_dir)
    out_dir = tmp_path / "bench"
    rc = cli_main(
        [
            "benchmark",
            "--store-dir",
            str(store_dir),
            "--out-dir",
            str(out_dir),
            "--recipes",
            "clmbr_t,motor",
            "--omop-db",
            str(db_fp),
            "--target-cohort-id",
            "1",
            "--outcome-cohort-id",
            "2",
            "--tar-end-days",
            "1095",
            "--tar-days",
            "1095",
            "--horizons",
            "365",
            "--task-type",
            "competing_risk",
            "--mode",
            "ep_probe",
            "--size",
            "tiny",
            "--max-seq-len",
            "64",
            "--pack-tokens",
            "256",
            "--target-tokens",
            "256",
            "--num-workers",
            "0",
            "--no-compile",
        ]
    )
    assert rc == 0
    doc = json.loads((out_dir / "benchmark_summary.json").read_text())
    assert len(doc["rows"]) == 2
    assert {r["recipe"] for r in doc["rows"]} == {"clmbr_t", "motor"}
    # Held-out count fields must be attached to rows for small-cell export protection
    for row in doc["rows"]:
        assert "n_ho" in row and "cause1_ho" in row and "cause2_ho" in row


def test_r3_b3_delphi_and_ethos_tight_pack_strict_no_drop(tmp_path: Path) -> None:
    """R3-B3: Delphi & ETHOS exact_lens upper bounds never overflow strict_no_drop=True packs."""
    # Construct a TimelineStore with 16 subjects, each having 4-10 numeric labs spaced 4-20y apart!
    st_dir = tmp_path / "sparse_store"
    sp = st_dir / "train"
    sp.mkdir(parents=True)
    n_subj = 16
    t_base = 946_684_800  # 2000-01-01
    rng = np.random.default_rng(7)
    all_c, all_t, all_q = [], [], []
    offs = [0]
    births = []
    sexes = []
    for i in range(n_subj):
        births.append(t_base - int((30 + i) * 365.25 * SEC_PER_DAY))
        sexes.append(i % 2)
        n_ev = 4 + (i % 7)  # 4..10 events
        cur_t = t_base
        for k in range(n_ev):
            if k > 0:
                gap_y = float(rng.uniform(4.0, 20.0))
                cur_t += int(gap_y * 365.25 * SEC_PER_DAY)
            all_c.append(4 + (k % 6))
            all_t.append(cur_t)
            all_q.append(float((k + 0.5) / n_ev))  # Every event is numeric -> +Q token!
        offs.append(len(all_c))

    tot = len(all_c)
    np.save(sp / "subject_ids.npy", np.arange(1, n_subj + 1, dtype=np.int64))
    np.save(sp / "offsets.npy", np.asarray(offs, dtype=np.int64))
    np.save(sp / "codes.npy", np.asarray(all_c, dtype=np.int32))
    np.save(sp / "times_sec.npy", np.asarray(all_t, dtype=np.int64))
    np.save(sp / "time_prec.npy", np.full(tot, 2, dtype=np.uint8))
    np.save(sp / "unit_id.npy", np.zeros(tot, dtype=np.int16))
    np.save(sp / "num_val.npy", np.zeros(tot, dtype=np.float32))
    np.save(sp / "num_z.npy", np.zeros(tot, dtype=np.float32))
    np.save(sp / "num_q.npy", np.asarray(all_q, dtype=np.float32))
    np.save(sp / "birth_sec.npy", np.asarray(births, dtype=np.int64))
    np.save(sp / "obs_end_sec.npy", np.full(n_subj, t_base + int(150 * 365.25 * SEC_PER_DAY)))
    np.save(sp / "death_sec.npy", np.full(n_subj, -1, dtype=np.int64))
    np.save(sp / "static_sex.npy", np.asarray(sexes, dtype=np.int8))
    np.save(sp / "static_race.npy", np.zeros(n_subj, dtype=np.int16))
    np.save(sp / "static_eth.npy", np.zeros(n_subj, dtype=np.int16))
    np.save(sp / "static_site.npy", np.zeros(n_subj, dtype=np.int16))
    pl.DataFrame(
        {
            "code_id": list(range(16)),
            "code": [f"C{i}" for i in range(16)],
            "domain": ["MEAS"] * 16,
            "train_patient_count": [n_subj] * 16,
        }
    ).write_parquet(st_dir / "vocab.parquet")
    (st_dir / "manifest.json").write_text(json.dumps({"vocab_size": 16, "schema_version": 2}))
    store = TimelineStore(st_dir, "train")

    # Downstream SplitCohort covering all subjects
    cohort = SplitCohort(
        split="train",
        task_type="binary",
        df=pl.DataFrame({"subject_id": store.subject_ids}),
        subj_idx=np.arange(n_subj, dtype=np.int64),
        end_pos=np.diff(store.offsets).astype(np.int64),
        pred_sec=np.array([int(store.times_sec[o1 - 1]) for o1 in store.offsets[1:]], np.int64),
        pred_gap_min=np.zeros(n_subj, dtype=np.float32),
        pred_age_yrs=np.full(n_subj, 65.0, dtype=np.float32),
        labels=np.zeros(n_subj, dtype=np.int8),
        event_time_days=np.full(n_subj, 365.0, dtype=np.float64),
        event_type=np.zeros(n_subj, dtype=np.int8),
        exact_lens=np.diff(store.offsets).astype(np.int64) + 1,
    )

    pack_len = 64
    for ds_name, ds in (
        (
            "delphi_pre_pois",
            DelphiPretrainDataset(store, max_seq_len=64, poisson_no_event=True, seed=3),
        ),
        (
            "delphi_pre_det",
            DelphiPretrainDataset(store, max_seq_len=64, poisson_no_event=False, seed=3),
        ),
        ("delphi_down", DelphiDownstreamDataset(store, cohort, max_seq_len=64)),
        ("ethos_pre", EthosPretrainDataset(store, max_seq_len=64)),
        ("ethos_down", EthosDownstreamDataset(store, cohort, max_seq_len=64)),
    ):
        for idx in range(len(ds)):
            item = ds[idx]
            assert len(item["code"]) <= int(ds.exact_lens[idx]), (
                f"{ds_name} idx={idx}: actual={len(item['code'])} > exact_lens={ds.exact_lens[idx]}"
            )
        sampler = PackedBatchSampler(
            ds.exact_lens, pack_tokens=pack_len, shuffle=False, drop_last=False
        )
        for batch_idxs in sampler:
            pb = collate_packed(
                [ds[i] for i in batch_idxs], fixed_total_len=pack_len, strict_no_drop=True
            )
            assert int(pb.code.numel()) == pack_len


def test_r3_b4_every_query_observed_death_not_masked(tmp_path: Path) -> None:
    """R3-B4: Observed death & pre-mortem hits resolve y_cens=0, y_occ=1 even if obs_end==death."""
    st_dir = tmp_path / "eq_death_store"
    sp = st_dir / "train"
    sp.mkdir(parents=True)
    t0 = 1_600_000_000
    d_sec = t0 + int(30 * SEC_PER_DAY)
    mi_sec = t0 + int(10 * SEC_PER_DAY)
    far_sec = t0 + int(1500 * SEC_PER_DAY)
    death_id = 5
    mi_id = 6
    base_id = 4

    # Subject 0: dies at t0+30d, obs_end > d_sec (far_sec), pre-mortem MI at t0+10d
    # Subject 1: OMOP-style obs_end == d_sec (dies at t0+30d, MI at t0+10d, post-death noise t0+40d)
    # Subjects 2..11: alive long follow-up to set db_end_sec = far_sec
    sids = list(range(1, 13))
    all_c, all_t = [], []
    offs = [0]
    obs_ends = []
    deaths = []
    # Subj 0
    all_c.extend([base_id, mi_id, death_id])
    all_t.extend([t0, mi_sec, d_sec])
    offs.append(len(all_c))
    obs_ends.append(far_sec)
    deaths.append(d_sec)
    # Subj 1 (obs_end truncated at death, plus a post-death event at d_sec + 10d)
    all_c.extend([base_id, mi_id, death_id, base_id])
    all_t.extend([t0, mi_sec, d_sec, d_sec + int(10 * SEC_PER_DAY)])
    offs.append(len(all_c))
    obs_ends.append(d_sec)
    deaths.append(d_sec)
    # Alive subjects 2..11
    for _ in range(10):
        all_c.extend([base_id, base_id])
        all_t.extend([t0, far_sec])
        offs.append(len(all_c))
        obs_ends.append(far_sec)
        deaths.append(-1)

    n_subj = len(sids)
    tot = len(all_c)
    np.save(sp / "subject_ids.npy", np.asarray(sids, dtype=np.int64))
    np.save(sp / "offsets.npy", np.asarray(offs, dtype=np.int64))
    np.save(sp / "codes.npy", np.asarray(all_c, dtype=np.int32))
    np.save(sp / "times_sec.npy", np.asarray(all_t, dtype=np.int64))
    np.save(sp / "time_prec.npy", np.full(tot, 2, dtype=np.uint8))
    np.save(sp / "unit_id.npy", np.zeros(tot, dtype=np.int16))
    np.save(sp / "num_val.npy", np.full(tot, np.nan, dtype=np.float32))
    np.save(sp / "num_z.npy", np.zeros(tot, dtype=np.float32))
    np.save(sp / "num_q.npy", np.full(tot, -1.0, dtype=np.float32))
    np.save(sp / "birth_sec.npy", np.full(n_subj, t0 - int(60 * 365.25 * SEC_PER_DAY)))
    np.save(sp / "obs_end_sec.npy", np.asarray(obs_ends, dtype=np.int64))
    np.save(sp / "death_sec.npy", np.asarray(deaths, dtype=np.int64))
    np.save(sp / "static_sex.npy", np.zeros(n_subj, dtype=np.int8))
    np.save(sp / "static_race.npy", np.zeros(n_subj, dtype=np.int16))
    np.save(sp / "static_eth.npy", np.zeros(n_subj, dtype=np.int16))
    np.save(sp / "static_site.npy", np.zeros(n_subj, dtype=np.int16))
    pl.DataFrame(
        {
            "code_id": list(range(10)),
            "code": ["PAD", "BOS", "UNK", "C3", "BASE", "MEDS_DEATH", "MI", "C7", "C8", "C9"],
            "domain": [
                "SPEC",
                "SPEC",
                "SPEC",
                "COND",
                "COND",
                "DEATH",
                "COND",
                "COND",
                "COND",
                "COND",
            ],
            "train_patient_count": [n_subj] * 10,
        }
    ).write_parquet(st_dir / "vocab.parquet")
    (st_dir / "manifest.json").write_text(json.dumps({"vocab_size": 10, "schema_version": 2}))
    store = TimelineStore(st_dir, "train")

    eq_ds = EveryQueryPretrainDataset(
        store,
        max_seq_len=32,
        queries_per_chunk=32,
        horizons_days=(365.0,),
        code_pool=np.array([death_id, mi_id], dtype=np.int64),
        seed=0,
    )
    for si in (0, 1):
        item = eq_ds[si]
        anc_pos = item["eq_anc_pos"]
        q_code = item["eq_target_code"]
        y_occ = item["eq_y_occurs"]
        y_cens = item["eq_y_cens"]
        assert anc_pos.size > 0
        # Anchor at t0 (index 1 after BOS) is pre-death: both death_id and mi_id MUST resolve!
        at_t0 = anc_pos == 1
        assert bool(at_t0.any())
        for tgt in (death_id, mi_id):
            m = at_t0 & (q_code == tgt)
            if bool(m.any()):
                assert np.all(y_cens[m] == 0.0), f"si={si} tgt={tgt} falsely masked as censored!"
                assert np.all(y_occ[m] == 1.0), f"si={si} tgt={tgt} missed observed event!"
        # No query may be anchored at or after death (t >= d_sec -> positions >= 3)
        assert int(np.max(anc_pos)) <= 2


def test_r3_b5_delphi_zeroshot_mortality_not_capped_at_half() -> None:
    """R3-B5: Delphi competing zero-shot mortality does not double-count death in denominator."""
    spec = dataclasses.replace(
        Delphi2M(size="tiny", compile_flex=False).build_model_spec(vocab_size=32),
        untie_lm_head=True,
    )
    model = DelphiFoundationModel(spec)
    death_id = 7
    with torch.no_grad():
        # Force h_last -> lm_head logit for death_id to +10.0 (clamped +5.0), all others -15.0
        for p in model.parameters():
            p.zero_()
        model.input_emb.code_emb.weight[4, 0] = 1.0  # Last token -> +1 hidden unit component
        model.backbone.final_norm.weight.fill_(1.0)
        model.lm_head.weight.zero_()
        model.lm_head.weight[death_id, 0] = 10.0
        for c in range(3, spec.vocab_size):
            if c != death_id:
                model.lm_head.weight[c, 0] = -15.0
    item = {
        "code": np.array([1, 4], dtype=np.int64),
        "num_q": np.zeros(2, dtype=np.float32),
        "num_z": np.zeros(2, dtype=np.float32),
        "has_num": np.zeros(2, dtype=np.float32),
        "age_yrs": np.array([60.0, 60.0], dtype=np.float32),
        "age_days": np.array([60.0 * 365.25, 60.0 * 365.25], dtype=np.float32),
        "dt_min": np.zeros(2, dtype=np.float32),
        "time_min": np.zeros(2, dtype=np.float32),
        "ts_pos_id": np.array([0, 1], dtype=np.int64),
        "is_prefix": np.array([True, False], dtype=bool),
        "patient_feats": np.zeros(5, dtype=np.float32),
    }
    pb = collate_packed([item], fixed_total_len=16)
    cif_comp = model.predict_zeroshot_risk(
        pb, horizon_days=365.0, competing=True, death_ids=[death_id]
    )
    cif_marg = model.predict_zeroshot_risk(pb, horizon_days=365.0, competing=False)
    p_death_comp = float(cif_comp[0, death_id].item())
    p_death_marg = float(cif_marg[0, death_id].item())
    # Must be > 0.9999 (NOT capped at 0.50!) and equal to marginal 1 - exp(-lam_d * dt)
    assert p_death_comp > 0.9999, f"Mortality capped at {p_death_comp}!"
    assert abs(p_death_comp - p_death_marg) < 1e-5


def test_r3_b6_export_benchmark_rows_privacy_and_strict_json(tmp_path: Path) -> None:
    """R3-B6: Export redacts benchmark rows, separates <5 vs <suppressed:5>, strict JSON."""
    run_dir = tmp_path / "run"
    (run_dir / "bench").mkdir(parents=True)
    bench_doc = {
        "task": "t2dm_mi",
        "rows": [
            {
                "recipe": "r_direct_small",
                "n_ho": 50,
                "pos_ho": 3,
                "auroc": 0.91,
                "auprc": 0.85,
                "brier": 0.04,
                "ece": 0.02,
                "ipcw_oe": float("nan"),
            },
            {
                "recipe": "r_complement_small",
                "n_ho": 100,
                "pos_ho": 98,
                "auroc": 0.88,
                "auprc": 0.96,
                "brier": 0.03,
            },
            {
                "recipe": "r_safe",
                "n_ho": 100,
                "pos_ho": 30,
                "auroc": 0.80,
                "brier": 0.14,
                "ece": 0.03,
                "platt": {"a": 1.0, "b": 0.0},
            },
        ],
        "details": {
            "r_direct_small": {"n_ho": 50, "pos_ho": 3, "held_out": {"auroc": 0.91}},
            "r_complement_small": {"n_ho": 100, "pos_ho": 98, "held_out": {"auroc": 0.88}},
            "r_safe": {
                "n_ho": 100,
                "pos_ho": 30,
                "held_out": {"auroc": 0.80, "brier": 0.14, "ece": 0.03},
                "platt": {"a": 1.0, "b": 0.0},
            },
        },
    }
    (run_dir / "bench" / "benchmark_summary.json").write_text(json.dumps(bench_doc))

    exp_fp = apollo.export_study(
        run_dir,
        tmp_path / "exp",
        spec=ExportSpec(min_cell_count=5, include_calibration_bins=False),
    )
    raw_txt = exp_fp.read_text()

    # Must be strict RFC-8259 JSON with ZERO bare NaN/Infinity tokens!
    def _reject_const(tok: str) -> Any:
        raise ValueError(f"Non-standard JSON token: {tok}")

    payload = json.loads(raw_txt, parse_constant=_reject_const)
    rec = payload["summaries"]["bench/benchmark_summary.json"]
    rows_by_name = {r["recipe"]: r for r in rec["rows"]}

    # Direct small cell -> "<5" + ALL scalar metrics redacted to "<suppressed:5>"
    r_dir = rows_by_name["r_direct_small"]
    assert r_dir["pos_ho"] == "<5"
    for k in ("auroc", "auprc", "brier", "ece", "ipcw_oe"):
        assert r_dir[k] == "<suppressed:5>"

    # Complementary small cell (100 - 98 = 2 < 5) -> "<suppressed:5>" (NOT falsely "<5"!)
    r_cmp = rows_by_name["r_complement_small"]
    assert r_cmp["pos_ho"] == "<suppressed:5>"
    assert r_cmp["auroc"] == "<suppressed:5>" and r_cmp["brier"] == "<suppressed:5>"

    # Safe row preserves scalar brier/ece even with include_calibration=False, strips platt curves!
    r_safe = rows_by_name["r_safe"]
    assert r_safe["auroc"] == 0.80 and r_safe["brier"] == 0.14 and r_safe["ece"] == 0.03
    assert "platt" not in r_safe
    assert "platt" not in rec["details"]["r_safe"]
    assert rec["details"]["r_safe"]["held_out"]["brier"] == 0.14


def test_r3_h1_ipcw_100pct_uncensored_competing_risk() -> None:
    """R3-H1: 100% uncensored competing-risk cohort (0 survivors past h) stays identifiable."""
    n = 100
    t_ev = np.concatenate([np.full(60, 100.0), np.full(40, 150.0)])
    e_ev = np.concatenate([np.ones(60, dtype=np.int8), np.full(40, 2, dtype=np.int8)])
    prob = np.concatenate([np.full(60, 0.80), np.full(40, 0.20)])
    res = ipcw_metrics(prob, t_ev, e_ev, horizon=365.0)
    assert math.isfinite(res["ipcw_obs"]) and abs(res["ipcw_obs"] - 0.60) < 1e-9
    assert math.isfinite(res["eff_weight_sum"]) and abs(res["eff_weight_sum"] - float(n)) < 1e-9
    assert math.isfinite(res["brier"]) and math.isfinite(res["auroc"])


def test_r3_h2_h3_motor_bias_no_wd_delphi_gpu_ties_and_chunked_loss() -> None:
    """R3-H2/H3: MOTOR code_weight_bias WD=0, vectorized Delphi ties, checkpointed chunked loss."""
    # 1. MOTOR surv_head.code_weight_bias MUST be in weight_decay=0.0 group
    m_spec = MOTOR(size="tiny", compile_flex=False).build_model_spec(vocab_size=32)
    m_spec = dataclasses.replace(m_spec, surv_n_targets=8)
    m_model = MotorFoundationModel(m_spec)
    opt = _build_adamw(m_model, lr=1e-3, weight_decay=0.05)
    nodec_ids = {id(p) for p in opt.param_groups[1]["params"]}
    assert id(m_model.surv_head.code_weight_bias) in nodec_ids

    # 2. Vectorized _compute_delphi_tie_tensors matches reference Python loop on multi-doc ties
    age_d = torch.tensor(
        [100.0, 100.0, 100.0, 105.0, 105.0, 120.0, 50.0, 50.0, 75.0, 75.0, 75.0],
        dtype=torch.float32,
    )
    doc_id = torch.tensor([0, 0, 0, 0, 0, 0, 1, 1, 1, 2, 3], dtype=torch.long)
    tk, tt, the, udt = _compute_delphi_tie_tensors(age_d, doc_id)
    # Reference loop
    a_np, d_np = age_d.tolist(), doc_id.tolist()
    n_t = len(a_np)
    ref_tt = [
        a_np[i + 1] if (i + 1 < n_t and d_np[i] == d_np[i + 1]) else a_np[i] for i in range(n_t)
    ]
    ref_the = []
    ref_udt = []
    for i in range(n_t):
        has_e = any(d_np[j] == d_np[i] and a_np[j] != ref_tt[i] for j in range(i + 1))
        ref_the.append(has_e)
        if i + 1 < n_t:
            earlier = [a_np[j] for j in range(i + 1) if d_np[j] == d_np[i] and a_np[j] != ref_tt[i]]
            last_u = earlier[-1] if earlier else a_np[i]
            ref_udt.append(max(0.0, ref_tt[i] - last_u))
    torch.testing.assert_close(tk, age_d)
    torch.testing.assert_close(tt, torch.tensor(ref_tt, dtype=torch.float32))
    assert the.tolist() == ref_the
    torch.testing.assert_close(udt, torch.tensor(ref_udt, dtype=torch.float32))

    # 3. DelphiFoundationModel.pretrain_loss chunked (>4096 tokens) matches exact unchunked grads!
    torch.manual_seed(11)
    d_spec = ModelSpec(
        recipe_name="delphi_2m",
        backbone="causal_transformer",
        vocab_size=32,
        base_vocab_size=31,
        hidden_size=16,
        num_layers=1,
        num_heads=2,
        num_kv_heads=2,
        intermediate_size=32,
        max_position_embeddings=5120,
        compile_flex=False,
    )
    d_model = DelphiFoundationModel(d_spec)
    # Pack 180 short docs of length 24 -> 4320 valid transitions (> 4096 chunk threshold!)
    rng = np.random.default_rng(5)
    items = []
    for _ in range(180):
        ln = 24
        ages = np.cumsum(rng.uniform(1.0, 20.0, size=ln)).astype(np.float32)
        items.append(
            {
                "code": np.concatenate([[1], rng.integers(3, 30, size=ln - 1)]).astype(np.int64),
                "num_q": np.zeros(ln, dtype=np.float32),
                "num_z": np.zeros(ln, dtype=np.float32),
                "has_num": np.zeros(ln, dtype=np.float32),
                "age_yrs": ages / 365.25,
                "age_days": ages,
                "dt_min": np.zeros(ln, dtype=np.float32),
                "time_min": (ages - ages[0]) * 1440.0,
                "ts_pos_id": np.arange(ln, dtype=np.int64),
                "is_prefix": np.array([True] + [False] * (ln - 1), dtype=bool),
                "patient_feats": np.zeros(5, dtype=np.float32),
            }
        )
    pb_big = collate_packed(items, fixed_total_len=4352)
    d_model.zero_grad(set_to_none=True)
    loss_chunked, m_ch = d_model.pretrain_loss(pb_big)
    assert m_ch["n_tok"] > 4096
    loss_chunked.backward()
    g_chunked = d_model.lm_head.weight.grad.detach().clone()

    # Exact unchunked reference via delphi_competing_risk_loss on the exact same batch
    from apollo.modeling.objectives.delphi import delphi_competing_risk_loss

    d_model.zero_grad(set_to_none=True)
    age_d_b = pb_big.age_days[0].float()
    doc_b = pb_big.doc_id
    _, _, _, udt_b = _compute_delphi_tie_tensors(age_d_b, doc_b)
    h_ref = d_model.encode(pb_big, mask_ties=True)
    same_doc = (doc_b[:-1] == doc_b[1:]) & (pb_big.code[0, 1:] > 0) & (~pb_big.is_prefix[0, 1:])
    h_p = h_ref[0, :-1][same_doc]
    y_p = pb_big.code[0, 1:][same_doc]
    dt_p = udt_b[same_doc]
    lg = torch.nn.functional.linear(h_p.float(), d_model.lm_head.weight.float())
    loss_ref, _, _ = delphi_competing_risk_loss(lg, y_p, dt_p, t_min=d_spec.delphi_t_min_days)
    loss_ref.backward()
    g_ref = d_model.lm_head.weight.grad.detach().clone()

    assert abs(float(loss_chunked.item()) - float(loss_ref.item())) < 1e-4
    torch.testing.assert_close(g_chunked, g_ref, rtol=1e-4, atol=1e-4)


def test_r3_h4_zeroshot_competing_risk_cross_site_and_clmbr_t(tmp_path: Path) -> None:
    """R3-H4: Cross-site zeroshot competing_risk remaps death_ids, rejects bad targets, CLMBR-T."""
    db_a = build_synthetic_omop(tmp_path / "site_a.duckdb", n_subjects=40, seed=31)
    stores_a = ingest_omop(db_a, tmp_path / "store_a")
    ckpt_uv2 = apollo.pretrain(
        stores_a,
        recipe=UnifiedV2(size="tiny", backbone="causal_transformer", compile_flex=False),
        pretrain_spec=PretrainSpec(
            max_seq_len=64,
            pack_tokens=256,
            target_tokens=256,
            eval_every=4,
            val_batches=1,
            surv_code_targets=6,
            surv_lab_targets=2,
            num_workers=0,
            compile_flex=False,
        ),
        out_dir=tmp_path / "pt_uv2",
    )

    # Permute site B vocab so every code_id != checkpoint code_id (forces code_remap!)
    db_b = build_synthetic_omop(tmp_path / "site_b.duckdb", n_subjects=40, seed=32)
    stores_b = ingest_omop(db_b, tmp_path / "store_b")
    cohort_cr = TaskCohort.from_omop_table(
        db_b,
        stores_b,
        target_cohort_id=1,
        outcome_cohort_id=2,
        tar_start_days=1,
        tar_end_days=1095,
        task_type="competing_risk",
        max_seq_len=64,
    )
    # 1. Explicit unmatched zeroshot_target_codes MUST raise SpecError (never silently pick top-1!)
    with pytest.raises(SpecError, match=r"matched 0|mapped to 0"):
        apollo.adapt(
            ckpt_uv2,
            stores_b,
            cohort_cr,
            adapt_spec=AdaptSpec(
                mode="zeroshot",
                task_type="competing_risk",
                tar_days=1095,
                horizons_days=(365.0, 1095.0),
                zeroshot_target_codes=(999_999,),
                max_seq_len=64,
                pack_tokens=256,
                num_workers=0,
                compile_flex=False,
            ),
            out_dir=tmp_path / "zs_bad",
        )

    # 2. Cross-site competing-risk zeroshot evaluates IPCW metrics cleanly
    res_zs = apollo.adapt(
        ckpt_uv2,
        stores_b,
        cohort_cr,
        adapt_spec=AdaptSpec(
            mode="zeroshot",
            task_type="competing_risk",
            tar_days=1095,
            horizons_days=(365.0, 1095.0),
            max_seq_len=64,
            pack_tokens=256,
            num_workers=0,
            compile_flex=False,
        ),
        out_dir=tmp_path / "zs_cr",
    )
    zs_sum = res_zs["zeroshot"]
    assert zs_sum["task_type"] == "competing_risk"
    assert "ipcw_obs" in zs_sum["held_out"] and "auroc" in zs_sum["held_out"]

    # 3. CLMBR-T zero-shot with pred_gap_min > 0 records generated tokens (no elapsed>=gap bug!)
    clmbr_spec = CLMBRT(size="tiny", compile_flex=False).build_model_spec(vocab_size=24)
    from apollo.modeling.objectives.causal_lm import CausalLMFoundationModel

    clmbr_model = CausalLMFoundationModel(clmbr_spec)
    with torch.no_grad():
        # Force generation to always predict target code 7 with ~100% probability
        for p in clmbr_model.parameters():
            p.zero_()
        clmbr_model.input_emb.code_emb.weight.fill_(1.0)
        if hasattr(clmbr_model.input_emb, "in_norm") and hasattr(
            clmbr_model.input_emb.in_norm, "weight"
        ):
            clmbr_model.input_emb.in_norm.weight.fill_(1.0)
        clmbr_model.lm_head.weight[7].fill_(10.0)
        clmbr_model.backbone.final_norm.weight.fill_(1.0)
    item = {
        "code": np.array([1, 5, 6], dtype=np.int64),
        "num_q": np.zeros(3, dtype=np.float32),
        "num_z": np.zeros(3, dtype=np.float32),
        "has_num": np.zeros(3, dtype=np.float32),
        "age_yrs": np.full(3, 55.0, dtype=np.float32),
        "dt_min": np.zeros(3, dtype=np.float32),
        "time_min": np.array([0.0, 0.0, 60.0], dtype=np.float32),
        "ts_pos_id": np.arange(3, dtype=np.int64),
        "is_prefix": np.array([True, False, False], dtype=bool),
        "patient_feats": np.zeros(5, dtype=np.float32),
        "pred_gap_min": 1440.0,  # > 0 gap with token_to_dt_min=None!
    }
    prob_clmbr = clmbr_model.predict_rollout_risk(
        item,
        target_codes=[7],
        horizon_min=30.0 * 1440.0,
        n_rollouts=2,
        max_new_tokens=4,
        token_to_dt_min=None,
    )
    assert float(prob_clmbr) == 1.0


def test_r3_h5_h6_val_collision_ontology_visits_and_circe_tsql(tmp_path: Path) -> None:
    """R3-H5/H6/H7/H8: :VAL: non-collision, pure vocab, fixed visits, Circe T-SQL."""
    # 1. VocabAligner never lets :VAL: qualitative rows overwrite numeric omop_concept_id fallback
    ckpt_v = pl.DataFrame(
        {
            "code_id": [0, 1, 2, 3, 4],
            "canonical_key": ["PAD", "BOS", "UNK", "OMOP:3004501", "OMOP:3004501:VAL:45877985"],
            "domain": ["SPEC", "SPEC", "SPEC", "MEAS", "MEAS"],
            "omop_concept_id": [None, None, None, 3004501, 3004501],
        }
    )
    site_v = pl.DataFrame(
        {
            "code_id": [0, 1, 2, 3, 4, 5],
            "canonical_key": [
                "PAD",
                "BOS",
                "UNK",
                "LOINC:2345-7",  # Different string, same concept_id 3004501 -> maps to 3!
                "OMOP:3004501:VAL:45877985",  # Exact match -> must map to 4!
                "OMOP:3004501:VAL:99999999",  # Unseen qualitative :VAL: -> must map to UNK (2)!
            ],
            "domain": ["SPEC", "SPEC", "SPEC", "MEAS", "MEAS", "MEAS"],
            "omop_concept_id": [None, None, None, 3004501, 3004501, 3004501],
        }
    )
    remap = VocabAligner.align(site_v, ckpt_v).site_to_ckpt
    assert int(remap[3]) == 3  # Numeric concept matched 3, NOT overwritten by :VAL: row 4!
    assert int(remap[4]) == 4  # Exact qualitative :VAL: matched 4!
    assert int(remap[5]) == 2  # Unseen qualitative :VAL: mapped to UNK_ID (2), NOT numeric 3!

    # 2. Pure vocab + virtual SNOMED ancestors in ontology.npz + canonical OMOP visit slots 1..8
    db_fp = build_synthetic_omop(tmp_path / "syn.duckdb", n_subjects=40, seed=33)
    stores = ingest_omop(db_fp, tmp_path / "store")
    tr = stores["train"]
    # vocab.parquet contains NO synthetic ONT_ANCESTOR rows
    vocab_df = pl.read_parquet(tr.root / "vocab.parquet")
    assert "ONT_ANCESTOR" not in set(vocab_df["domain_id"].to_list())
    assert "Ontology" not in set(vocab_df["domain_id"].to_list())
    # ontology.npz exists and preserves virtual ancestor space >= vocab_size
    assert tr.has_ontology and tr.ontology_vocab_size >= tr.vocab_size
    # Canonical OMOP visit slots: 9201 (IP)->1, 9202 (OP)->2, 9203 (ED)->3
    vv = pl.read_parquet(tr.root / "visit_type_vocab.parquet")
    vmap = dict(zip(vv["visit_concept_id"].to_list(), vv["visit_type_id"].to_list(), strict=True))
    if 9201 in vmap:
        assert vmap[9201] == 1
    if 9202 in vmap:
        assert vmap[9202] == 2
    if 9203 in vmap:
        assert vmap[9203] == 3

    # 3. _translate_circe_sql_to_duckdb executes T-SQL SELECT..INTO, WITH..INTO, nested DATEADD,
    #    DATEDIFF, DATEFROMPARTS, ISNULL on live DuckDB!
    tsql = """
    CREATE TABLE #base (person_id BIGINT, dt DATE, alt_dt DATE);
    INSERT INTO #base VALUES (1, DATEFROMPARTS(2020, 1, 15), NULL), (2, NULL, DATE '2020-03-01');
    WITH norm AS (
        SELECT person_id, ISNULL(dt, alt_dt) AS start_dt FROM #base
    )
    SELECT
        person_id,
        DATEADD(d, 10, DATEADD(month, 1, start_dt)) AS end_dt,
        DATEDIFF(d, start_dt, DATEADD(year, 1, start_dt)) AS yr_days
    INTO #out
    FROM norm;
    """
    duck_sql = _translate_circe_sql_to_duckdb(tsql)
    con = duckdb.connect(":memory:")
    try:
        con.execute(duck_sql)
        rows = con.execute(
            "SELECT person_id, end_dt, yr_days FROM _circe_tmp_out ORDER BY person_id"
        ).fetchall()
        assert len(rows) == 2
        assert rows[0][0] == 1 and int(rows[0][2]) == 366  # 2020 leap year!
        assert rows[1][0] == 2 and int(rows[1][2]) == 365
    finally:
        con.close()

    # 4. Mocked ohdsi-circepy with >5 KB inline JSON string + reserved keyword cdm_schema="user"
    db_kw = tmp_path / "kw_omop.duckdb"
    con_kw = duckdb.connect(str(db_kw))
    con_kw.execute('CREATE SCHEMA "user"')
    con_kw.execute(
        """
        CREATE TABLE "user".person (
            person_id BIGINT, gender_concept_id INTEGER,
            year_of_birth INTEGER, month_of_birth INTEGER, day_of_birth INTEGER
        );
        CREATE TABLE "user".observation_period (
            person_id BIGINT, observation_period_start_date DATE, observation_period_end_date DATE
        );
        CREATE TABLE "user".condition_occurrence (
            person_id BIGINT, condition_concept_id INTEGER, condition_start_date DATE
        );
        CREATE TABLE "user".death (person_id BIGINT, death_date DATE);
        """
    )
    for pid in range(1, 21):
        con_kw.execute('INSERT INTO "user".person VALUES (?, 8507, 1970, 5, 10)', [pid])
        con_kw.execute(
            'INSERT INTO "user".observation_period '
            "VALUES (?, DATE '2019-01-01', DATE '2023-12-31')",
            [pid],
        )
        con_kw.execute(
            "INSERT INTO \"user\".condition_occurrence VALUES (?, 201826, DATE '2020-01-10')",
            [pid],
        )
    con_kw.close()
    st_kw = ingest_omop(db_kw, tmp_path / "st_kw", cdm_schema="user")

    # Inject mock `circe.cohortdefinition` module to verify _load_expr & schema quoting
    fake_circe = types.ModuleType("circe")
    fake_cd = types.ModuleType("circe.cohortdefinition")

    class _FakeOpts:
        cdm_schema: str = ""
        vocabulary_schema: str = ""
        target_table: str = ""
        cohort_id: int = 1

    class _FakeExpr:
        def __init__(self, raw: str) -> None:
            self.raw = raw

        @classmethod
        def model_validate_json(cls, raw: str) -> _FakeExpr:
            json.loads(raw)
            return cls(raw)

    class _FakeBuilder:
        def build_expression_query(self, expr: _FakeExpr, opts: _FakeOpts) -> str:
            assert '"user"' in opts.cdm_schema
            if opts.cohort_id == 1:
                return (
                    f"SELECT person_id AS subject_id, DATE '2020-02-01' AS cohort_start_date, "
                    f"DATE '2020-02-01' AS cohort_end_date INTO #t1 FROM {opts.cdm_schema}.person; "
                    f"INSERT INTO {opts.target_table} "
                    f"SELECT 1, subject_id, cohort_start_date, cohort_end_date FROM #t1;"
                )
            return (
                f"INSERT INTO {opts.target_table} "
                f"SELECT 2, person_id, DATE '2020-06-01', DATE '2020-06-01' "
                f"FROM {opts.cdm_schema}.person WHERE person_id % 3 = 0;"
            )

    fake_cd.BuildExpressionQueryOptions = _FakeOpts  # type: ignore[attr-defined]
    fake_cd.CohortExpression = _FakeExpr  # type: ignore[attr-defined]
    fake_cd.CohortExpressionQueryBuilder = _FakeBuilder  # type: ignore[attr-defined]
    fake_circe.cohortdefinition = fake_cd  # type: ignore[attr-defined]

    big_inline_json = json.dumps({"pad": "x" * 5000})  # > 5 KB inline JSON (would raise Errno 36!)
    old_circe = sys.modules.get("circe")
    old_cd = sys.modules.get("circe.cohortdefinition")
    sys.modules["circe"] = fake_circe
    sys.modules["circe.cohortdefinition"] = fake_cd
    try:
        coh_circe = load_task_cohort_from_circepy(
            db=db_kw,
            stores=st_kw,
            target_json=big_inline_json,
            outcome_json=big_inline_json,
            cdm_schema="user",
            tar_start_days=1,
            tar_end_days=365,
            task_type="competing_risk",
        )
        assert len(coh_circe["train"]) > 0
    finally:
        if old_circe is None:
            sys.modules.pop("circe", None)
        else:
            sys.modules["circe"] = old_circe
        if old_cd is None:
            sys.modules.pop("circe.cohortdefinition", None)
        else:
            sys.modules["circe.cohortdefinition"] = old_cd


def test_r4_ingest_omop_zero_event_split_manifest_exact(tmp_path: Path) -> None:
    """R3-H2: Zero-event split after populated split (or as first split) records n_events=0."""
    # Case A: train has events, tuning has subjects with 0 events (would leak stale write_pos!)
    db_a = tmp_path / "empty_tuning.duckdb"
    con_a = duckdb.connect(str(db_a))
    con_a.execute(
        """
        CREATE TABLE person (
            person_id BIGINT, gender_concept_id INTEGER,
            year_of_birth INTEGER, month_of_birth INTEGER, day_of_birth INTEGER
        );
        CREATE TABLE observation_period (
            person_id BIGINT, observation_period_start_date DATE, observation_period_end_date DATE
        );
        CREATE TABLE condition_occurrence (
            person_id BIGINT, condition_concept_id INTEGER, condition_start_date DATE
        );
        """
    )
    splits_a = []
    for pid in range(1, 14):
        con_a.execute("INSERT INTO person VALUES (?, 8507, 1970, 5, 10)", [pid])
        con_a.execute(
            "INSERT INTO observation_period VALUES (?, DATE '2020-01-01', DATE '2023-12-31')", [pid]
        )
        sp = "train" if pid <= 6 else ("tuning" if pid <= 10 else "held_out")
        splits_a.append({"subject_id": pid, "split": sp})
        if sp in ("train", "held_out"):
            con_a.execute(
                "INSERT INTO condition_occurrence VALUES (?, 201826, DATE '2021-01-01')", [pid]
            )
    con_a.close()
    sp_a_fp = tmp_path / "splits_a.parquet"
    pl.DataFrame(splits_a).write_parquet(sp_a_fp)
    out_a = tmp_path / "store_a"
    ingest_omop(
        db_a,
        out_a,
        subject_splits_path=sp_a_fp,
        builder_config=TimelineStoreBuilder(min_patient_count=1, min_numeric_count=1),
    )
    man_a = json.loads((out_a / "manifest.json").read_text())
    assert man_a["splits"]["train"]["n_events"] == 6
    assert man_a["splits"]["tuning"]["n_subjects"] == 4
    assert man_a["splits"]["tuning"]["n_events"] == 0
    assert man_a["splits"]["held_out"]["n_subjects"] == 3
    assert man_a["splits"]["held_out"]["n_events"] == 3

    # Case B: Completely empty train split raises clean DataError (not UnboundLocalError!)
    db_b = tmp_path / "empty_train.duckdb"
    con_b = duckdb.connect(str(db_b))
    con_b.execute(
        """
        CREATE TABLE person (
            person_id BIGINT, gender_concept_id INTEGER,
            year_of_birth INTEGER, month_of_birth INTEGER, day_of_birth INTEGER
        );
        CREATE TABLE observation_period (
            person_id BIGINT, observation_period_start_date DATE, observation_period_end_date DATE
        );
        CREATE TABLE condition_occurrence (
            person_id BIGINT, condition_concept_id INTEGER, condition_start_date DATE
        );
        """
    )
    splits_b = []
    for pid in range(1, 7):
        con_b.execute("INSERT INTO person VALUES (?, 8507, 1970, 5, 10)", [pid])
        con_b.execute(
            "INSERT INTO observation_period VALUES (?, DATE '2020-01-01', DATE '2023-12-31')", [pid]
        )
        splits_b.append({"subject_id": pid, "split": "train" if pid <= 4 else "tuning"})
    con_b.close()
    sp_b_fp = tmp_path / "splits_b.parquet"
    pl.DataFrame(splits_b).write_parquet(sp_b_fp)
    with pytest.raises(DataError, match="Zero concepts"):
        ingest_omop(
            db_b,
            tmp_path / "store_b",
            subject_splits_path=sp_b_fp,
            builder_config=TimelineStoreBuilder(min_patient_count=1, min_numeric_count=1),
        )


def test_r4_cehrgpt_partial_null_visit_id_and_chunked_monotonic_store(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """R3-H1 & R3-M1: Chunked CEHR-GPT exact_lens handles partial visit_id=-1; chunked monotonic."""
    st_dir = tmp_path / "mixed_visits_store"
    sp = st_dir / "train"
    sp.mkdir(parents=True)
    t0 = 1_600_000_000
    # Subject 0: 8 events in 1 visit (visit_id=0 -> tightened exact_lens = 8 + 5*1 + 3 = 16!)
    # Subject 1: 6 events with NULL visit_occurrence_id (visit_id=-1 -> fallback 6*6 + 3 = 39!)
    codes = np.array([4, 5, 6, 7, 8, 9, 4, 5, 4, 5, 6, 7, 8, 9], dtype=np.int32)
    times = np.array(
        [t0 + k * 60 for k in range(8)] + [t0 + k * int(2 * SEC_PER_DAY) for k in range(6)],
        dtype=np.int64,
    )
    vids = np.array([0] * 8 + [-1] * 6, dtype=np.int32)
    offs = np.array([0, 8, 14], dtype=np.int64)
    np.save(sp / "subject_ids.npy", np.array([1, 2], dtype=np.int64))
    np.save(sp / "offsets.npy", offs)
    np.save(sp / "codes.npy", codes)
    np.save(sp / "times_sec.npy", times)
    np.save(sp / "time_prec.npy", np.full(14, 2, dtype=np.uint8))
    np.save(sp / "unit_id.npy", np.zeros(14, dtype=np.int16))
    np.save(sp / "num_val.npy", np.full(14, np.nan, dtype=np.float32))
    np.save(sp / "num_z.npy", np.zeros(14, dtype=np.float32))
    np.save(sp / "num_q.npy", np.full(14, -1.0, dtype=np.float32))
    np.save(sp / "visit_id.npy", vids)
    np.save(sp / "visit_offsets.npy", np.array([0, 1, 1], dtype=np.int64))
    np.save(sp / "visit_type.npy", np.array([1], dtype=np.int16))
    np.save(sp / "visit_span_sec.npy", np.array([[t0, t0 + 86400]], dtype=np.int64))
    np.save(sp / "birth_sec.npy", np.full(2, t0 - int(55 * 365.25 * SEC_PER_DAY), dtype=np.int64))
    np.save(sp / "obs_end_sec.npy", np.full(2, t0 + int(365 * SEC_PER_DAY), dtype=np.int64))
    np.save(sp / "death_sec.npy", np.full(2, -1, dtype=np.int64))
    np.save(sp / "static_sex.npy", np.zeros(2, dtype=np.int8))
    np.save(sp / "static_race.npy", np.zeros(2, dtype=np.int16))
    np.save(sp / "static_eth.npy", np.zeros(2, dtype=np.int16))
    np.save(sp / "static_site.npy", np.zeros(2, dtype=np.int16))
    pl.DataFrame(
        {
            "code_id": list(range(12)),
            "canonical_key": [f"C{i}" for i in range(12)],
            "domain_id": ["Condition"] * 12,
            "train_patient_count": [2] * 12,
        }
    ).write_parquet(st_dir / "vocab.parquet")
    (st_dir / "manifest.json").write_text(json.dumps({"vocab_size": 12, "schema_version": 2}))

    # 1. Verify chunked CEHR-GPT exact_lens tightens valid-visit chunk and guards visit_id=-1 chunk
    store = TimelineStore(st_dir, "train")
    ds = CehrGptPretrainDataset(store, max_seq_len=64)
    assert len(ds) == 2
    assert int(ds.exact_lens[0]) < 6 * 8 + 3  # Valid-visit chunk tightened!
    assert int(ds.exact_lens[1]) == 6 * 6 + 3  # NULL visit_id=-1 chunk keeps safe bound!
    for i in range(len(ds)):
        item = ds[i]
        assert len(item["code"]) <= int(ds.exact_lens[i])
    sampler = PackedBatchSampler(ds.exact_lens, pack_tokens=64, shuffle=False, drop_last=False)
    for idxs in sampler:
        pb = collate_packed([ds[i] for i in idxs], fixed_total_len=64, strict_no_drop=True)
        assert int(pb.code.numel()) == 64

    # 2. Chunked monotonicity catches exact chunk-boundary violation & __setstate__ skips rescan
    monkeypatch.setattr(TimelineStore, "_MONOTONIC_CHUNK_EV", 4)
    # Valid store passes across boundaries (14 events -> chunks [0..4],[4..8],[8..12],[12..13])
    valid_st = TimelineStore(st_dir, "train")
    rt_st: TimelineStore = pickle.loads(pickle.dumps(valid_st))
    assert rt_st.n_events == 14

    # Corrupt index 4 < index 3 (exact chunk boundary e0=0..4!) within Subject 0 -> DataError!
    bad_times = times.copy()
    bad_times[4] = bad_times[3] - 10
    np.save(sp / "times_sec.npy", bad_times)
    with pytest.raises(DataError, match="monotonic"):
        TimelineStore(st_dir, "train")
    # Unpickling skips re-scanning when verify_monotonic=False (parent validated)
    assert pickle.loads(pickle.dumps(valid_st)).n_events == 14
