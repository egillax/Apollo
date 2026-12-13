from __future__ import annotations

import json
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import duckdb
import numpy as np
import polars as pl

import apollo
from apollo.data.builder import TimelineStoreBuilder


def test_ingest_omop_duckdb_and_followup_join(tmp_path: Path) -> None:
    db_path = tmp_path / "omop.duckdb"
    splits_fp = tmp_path / "subject_splits.parquet"
    labels_dir = tmp_path / "labels"
    labels_dir.mkdir()
    fu_fp = tmp_path / "followup.parquet"

    con = duckdb.connect(str(db_path))
    con.execute(
        """
        CREATE TABLE person (
            person_id BIGINT, gender_concept_id INTEGER,
            year_of_birth INTEGER, month_of_birth INTEGER, day_of_birth INTEGER,
            care_site_id INTEGER
        );
        CREATE TABLE observation_period (
            person_id BIGINT, observation_period_start_date DATE, observation_period_end_date DATE
        );
        CREATE TABLE death (person_id BIGINT, death_date DATE);
        CREATE TABLE condition_occurrence (
            person_id BIGINT, condition_concept_id INTEGER, condition_start_date DATE
        );
        CREATE TABLE measurement (
            person_id BIGINT, measurement_concept_id INTEGER, measurement_date DATE,
            value_as_number DOUBLE, unit_concept_id INTEGER
        );
        """
    )

    rng = np.random.default_rng(42)
    split_rows = []
    label_rows_by_split: dict[str, list[dict[str, object]]] = {
        "train": [],
        "tuning": [],
        "held_out": [],
    }
    fu_rows = []

    for split, s0, n_subj in (("train", 1, 30), ("tuning", 101, 10), ("held_out", 201, 10)):
        for i in range(n_subj):
            pid = s0 + i
            split_rows.append({"subject_id": pid, "split": split})
            g = 8507 if i % 2 == 0 else 8532
            con.execute("INSERT INTO person VALUES (?, ?, 1962, 5, 10, ?)", [pid, g, i % 4])
            con.execute(
                "INSERT INTO observation_period VALUES (?, DATE '2015-01-01', DATE '2024-12-31')",
                [pid],
            )
            if i % 5 == 0:
                con.execute("INSERT INTO death VALUES (?, DATE '2023-06-01')", [pid])
            con.execute(
                "INSERT INTO condition_occurrence VALUES (?, 320128, DATE '2019-03-10')", [pid]
            )
            use_mmol = i % 2 == 1
            for k in range(6):
                z = float(rng.normal(0.0, 1.0))
                val = (5.5 + z) if use_mmol else (99.0 + 18.0 * z)
                unit = 8753 if use_mmol else 8840
                dt = date(2020, 1, 1) + timedelta(days=k * 30)
                con.execute(
                    "INSERT INTO measurement VALUES (?, 3004501, ?, ?, ?)", [pid, dt, val, unit]
                )
            pred_t = datetime(2021, 1, 1, tzinfo=UTC)
            label_rows_by_split[split].append(
                {"subject_id": pid, "prediction_time": pred_t, "boolean_value": i % 3 == 0}
            )
            ev_type = 1 if i % 3 == 0 else (2 if i % 5 == 0 else 0)
            fu_rows.append(
                {
                    "subject_id": pid,
                    "prediction_time": datetime(2021, 1, 1),  # tz-naive on purpose
                    "event_time_days": 300.0 if ev_type > 0 else 1095.0,
                    "event_type": ev_type,
                }
            )
    con.close()

    pl.DataFrame(split_rows).write_parquet(splits_fp)
    for sp, rows in label_rows_by_split.items():
        pl.DataFrame(rows).write_parquet(labels_dir / f"{sp}.parquet")
    pl.DataFrame(fu_rows).write_parquet(fu_fp)

    stores = apollo.ingest_omop_duckdb(
        db_path,
        tmp_path / "omop_store",
        subject_splits_path=splits_fp,
        builder_config=TimelineStoreBuilder(min_patient_count=2, min_numeric_count=10),
    )
    tr = stores["train"]
    assert tr.n_subjects == 30
    assert len(tr.detect_death_ids()) == 1
    assert tr.vocab_df is not None
    gluc_cid = int(tr.vocab_df.filter(pl.col("omop_concept_id") == 3004501)["code_id"][0])
    mask = np.asarray(tr.codes) == gluc_cid
    units = np.asarray(tr.unit_id)[mask]
    zs = np.asarray(tr.num_z)[mask]
    uniq_u = sorted(int(u) for u in np.unique(units) if int(u) > 0)
    assert len(uniq_u) == 2
    for u in uniq_u:
        assert abs(float(np.median(zs[units == u]))) < 0.05

    cohort = apollo.TaskCohort.from_meds(
        labels_dir,
        stores,
        task_type="competing_risk",
        followup_parquet=fu_fp,
        max_seq_len=64,
    )
    assert len(cohort["train"]) == 30
    assert len(cohort["held_out"]) == 10
    assert int((cohort["train"].event_type == 1).sum()) > 0
    assert int((cohort["train"].event_type == 2).sum()) > 0


def test_ingest_omop_preserves_mimic_shifted_birth_years_gt_2100(tmp_path: Path) -> None:
    """Date-shifted CDMs (MIMIC-IV year_of_birth > 2100, birth_datetime NULL) keep exact age."""
    db_path = tmp_path / "mimic_shifted.duckdb"
    splits_fp = tmp_path / "splits.parquet"
    con = duckdb.connect(str(db_path))
    con.execute(
        """
        CREATE TABLE person (
            person_id BIGINT, gender_concept_id INTEGER,
            year_of_birth INTEGER, month_of_birth INTEGER, day_of_birth INTEGER,
            birth_datetime TIMESTAMP
        );
        CREATE TABLE observation_period (
            person_id BIGINT, observation_period_start_date DATE, observation_period_end_date DATE
        );
        CREATE TABLE condition_occurrence (
            person_id BIGINT, condition_concept_id INTEGER, condition_start_date DATE
        );
        """
    )
    split_rows = []
    for i in range(1, 13):
        split_rows.append({"subject_id": i, "split": "train"})
        if i % 2 == 1:
            # MIMIC-IV style: year_of_birth=2128, birth_datetime=NULL, visit in 2180 -> age ~52
            con.execute("INSERT INTO person VALUES (?, 8507, 2128, 6, 15, NULL)", [i])
        else:
            # Explicit birth_datetime in 2140, visit in 2180 -> age ~40
            con.execute(
                "INSERT INTO person VALUES (?, 8532, 2140, 6, 15, TIMESTAMP '2140-06-15 00:00:00')",
                [i],
            )
        con.execute(
            "INSERT INTO observation_period VALUES (?, DATE '2179-01-01', DATE '2181-12-31')",
            [i],
        )
        con.execute(
            "INSERT INTO condition_occurrence VALUES (?, 320128, DATE '2180-06-15')",
            [i],
        )
    con.close()
    pl.DataFrame(split_rows).write_parquet(splits_fp)

    stores = apollo.ingest_omop_duckdb(
        db_path,
        tmp_path / "store",
        subject_splits_path=splits_fp,
        builder_config=TimelineStoreBuilder(min_patient_count=2, min_numeric_count=2),
    )
    tr = stores["train"]
    for i in range(tr.n_subjects):
        pid = int(tr.subject_ids[i])
        item = tr.slice_continuous_v2(i, 0, int(tr.offsets[i + 1] - tr.offsets[i]), max_len=16)
        age = float(item["age_yrs"][-1])
        expected = 52.0 if pid % 2 == 1 else 40.0
        assert abs(age - expected) < 0.25, f"pid={pid}: got age={age:.2f}, expected ~{expected}"


def test_ingest_omop_shift_billing_to_visit_end_all_four_tables(tmp_path: Path) -> None:
    """Billing records (32821) at visit_start shift to visit_end across all 4 routed tables.

    Genuine admission-time clinical findings (32817/32856) at visit_start and mid-stay billing
    records stay untouched, and duplicate visit_occurrence rows must never duplicate events.
    """
    db_path = tmp_path / "billing_leak.duckdb"
    splits_fp = tmp_path / "splits.parquet"
    con = duckdb.connect(str(db_path))
    con.execute(
        """
        CREATE TABLE person (
            person_id BIGINT, gender_concept_id INTEGER,
            year_of_birth INTEGER, month_of_birth INTEGER, day_of_birth INTEGER
        );
        CREATE TABLE observation_period (
            person_id BIGINT, observation_period_start_date DATE, observation_period_end_date DATE
        );
        CREATE TABLE visit_occurrence (
            visit_occurrence_id BIGINT, person_id BIGINT, visit_concept_id INTEGER,
            visit_start_date DATE, visit_start_datetime TIMESTAMP,
            visit_end_date DATE, visit_end_datetime TIMESTAMP
        );
        CREATE TABLE condition_occurrence (
            person_id BIGINT, condition_concept_id INTEGER,
            condition_start_date DATE, condition_start_datetime TIMESTAMP,
            condition_type_concept_id INTEGER, visit_occurrence_id BIGINT
        );
        CREATE TABLE observation (
            person_id BIGINT, observation_concept_id INTEGER,
            observation_date DATE, observation_datetime TIMESTAMP,
            observation_type_concept_id INTEGER, visit_occurrence_id BIGINT
        );
        CREATE TABLE measurement (
            person_id BIGINT, measurement_concept_id INTEGER,
            measurement_date DATE, measurement_datetime TIMESTAMP,
            measurement_type_concept_id INTEGER, visit_occurrence_id BIGINT
        );
        CREATE TABLE procedure_occurrence (
            person_id BIGINT, procedure_concept_id INTEGER,
            procedure_date DATE, procedure_datetime TIMESTAMP,
            procedure_type_concept_id INTEGER, visit_occurrence_id BIGINT
        );
        """
    )

    v_start = datetime(2021, 5, 1, 10, 0, 0)
    v_mid = datetime(2021, 5, 2, 14, 0, 0)
    v_end = datetime(2021, 5, 6, 16, 30, 0)
    v_start_sec = int(v_start.replace(tzinfo=UTC).timestamp())
    v_mid_sec = int(v_mid.replace(tzinfo=UTC).timestamp())
    v_end_sec = int(v_end.replace(tzinfo=UTC).timestamp())

    split_rows = []
    for pid in range(1, 9):
        vid = 1000 + pid
        split_rows.append({"subject_id": pid, "split": "train"})
        con.execute("INSERT INTO person VALUES (?, 8507, 1960, 1, 1)", [pid])
        con.execute(
            "INSERT INTO observation_period VALUES (?, DATE '2020-01-01', DATE '2022-12-31')",
            [pid],
        )
        # Insert duplicate visit_occurrence row for pid==1 to verify 1-to-1 join cardinality
        con.execute(
            "INSERT INTO visit_occurrence VALUES (?, ?, 9201, ?, ?, ?, ?)",
            [vid, pid, v_start.date(), v_start, v_end.date(), v_end],
        )
        if pid == 1:
            con.execute(
                "INSERT INTO visit_occurrence VALUES (?, ?, 9201, ?, ?, ?, ?)",
                [vid, pid, v_start.date(), v_start, v_end.date(), v_end],
            )
        # Condition: billing dx (32821) at v_start + clinical admission problem (32817) at v_start
        con.execute(
            "INSERT INTO condition_occurrence VALUES (?, 1001, ?, ?, 32821, ?)",
            [pid, v_start.date(), v_start, vid],
        )
        con.execute(
            "INSERT INTO condition_occurrence VALUES (?, 1002, ?, ?, 32817, ?)",
            [pid, v_start.date(), v_start, vid],
        )
        # Observation: domain-routed billing dx (32821) at v_start + admission triage (32817)
        con.execute(
            "INSERT INTO observation VALUES (?, 2001, ?, ?, 32821, ?)",
            [pid, v_start.date(), v_start, vid],
        )
        con.execute(
            "INSERT INTO observation VALUES (?, 2002, ?, ?, 32817, ?)",
            [pid, v_start.date(), v_start, vid],
        )
        # Measurement: domain-routed billing dx (32821) at v_start + admission lab (32856)
        con.execute(
            "INSERT INTO measurement VALUES (?, 3001, ?, ?, 32821, ?)",
            [pid, v_start.date(), v_start, vid],
        )
        con.execute(
            "INSERT INTO measurement VALUES (?, 3002, ?, ?, 32856, ?)",
            [pid, v_start.date(), v_start, vid],
        )
        # Procedure: billing at v_start (32821), mid-stay billing (32821), clinical (32817)
        con.execute(
            "INSERT INTO procedure_occurrence VALUES (?, 4001, ?, ?, 32821, ?)",
            [pid, v_start.date(), v_start, vid],
        )
        con.execute(
            "INSERT INTO procedure_occurrence VALUES (?, 4002, ?, ?, 32821, ?)",
            [pid, v_mid.date(), v_mid, vid],
        )
        con.execute(
            "INSERT INTO procedure_occurrence VALUES (?, 4003, ?, ?, 32817, ?)",
            [pid, v_start.date(), v_start, vid],
        )
    con.close()
    pl.DataFrame(split_rows).write_parquet(splits_fp)

    raw_dir = tmp_path / "store_raw"
    clean_dir = tmp_path / "store_clean"
    cfg = TimelineStoreBuilder(min_patient_count=2, min_numeric_count=2)
    raw_tr = apollo.ingest_omop_duckdb(
        db_path, raw_dir, subject_splits_path=splits_fp, builder_config=cfg
    )["train"]
    clean_tr = apollo.ingest_omop_duckdb(
        db_path,
        clean_dir,
        subject_splits_path=splits_fp,
        builder_config=cfg,
        shift_billing_to_visit_end=True,
    )["train"]

    raw_manifest = json.loads((raw_dir / "manifest.json").read_text())
    clean_manifest = json.loads((clean_dir / "manifest.json").read_text())
    assert raw_manifest["shift_billing_to_visit_end"] is False
    assert clean_manifest["shift_billing_to_visit_end"] is True
    assert clean_tr.n_events == raw_tr.n_events

    assert clean_tr.vocab_df is not None
    cid_to_code = {
        int(r["omop_concept_id"]): int(r["code_id"])
        for r in clean_tr.vocab_df.iter_rows(named=True)
        if int(r["omop_concept_id"]) > 0
    }
    codes = np.asarray(clean_tr.codes)
    times = np.asarray(clean_tr.times_sec)

    # All 4 domain-routed billing records (32821) at visit_start shifted to visit_end
    for cid in (1001, 2001, 3001, 4001):
        t_vals = times[codes == cid_to_code[cid]]
        assert t_vals.size == 8
        assert np.all(t_vals == v_end_sec), f"concept {cid} not shifted to v_end"

    # All 4 genuine admission-time clinical findings (32817/32856) stayed at visit_start
    for cid in (1002, 2002, 3002, 4003):
        t_vals = times[codes == cid_to_code[cid]]
        assert t_vals.size == 8
        assert np.all(t_vals == v_start_sec), f"clinical concept {cid} was erroneously shifted"

    # Mid-stay billing procedure stayed at its actual mid-stay timestamp
    t_mid = times[codes == cid_to_code[4002]]
    assert t_mid.size == 8
    assert np.all(t_mid == v_mid_sec)
