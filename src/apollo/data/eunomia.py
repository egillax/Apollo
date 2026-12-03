"""Self-contained synthetic OMOP CDM 5.x fixture (air-gap Eunomia equivalent for CI)."""

from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path

import duckdb
import numpy as np

from apollo.data._sql import quote_ident, sql_str


def build_synthetic_omop(
    out_path: Path | str,
    *,
    n_subjects: int = 90,
    seed: int = 7,
    as_parquet_dir: bool = False,
) -> Path:
    """Create a synthetic OMOP CDM 5.4 database with visits, mixed-unit labs, ontology, and cohorts.

    Zero network access required — designed for fast end-to-end OMOP CI testing.

    Args:
        out_path: Destination ``.duckdb`` file path (or directory if ``as_parquet_dir=True``).
        n_subjects: Number of synthetic patients to generate.
        seed: Deterministic RNG seed.
        as_parquet_dir: If True, write individual ``<table>.parquet`` files into ``out_path``.

    Returns:
        Path to the created DuckDB file or Parquet directory.
    """
    dst = Path(out_path)
    if as_parquet_dir:
        dst.mkdir(parents=True, exist_ok=True)
        con = duckdb.connect(":memory:")
    else:
        dst.parent.mkdir(parents=True, exist_ok=True)
        if dst.exists():
            dst.unlink()
        con = duckdb.connect(str(dst))

    try:
        con.execute(
            """
            CREATE TABLE person (
                person_id BIGINT, gender_concept_id INTEGER,
                year_of_birth INTEGER, month_of_birth INTEGER, day_of_birth INTEGER,
                race_concept_id INTEGER, care_site_id INTEGER
            );
            CREATE TABLE observation_period (
                person_id BIGINT, observation_period_start_date DATE,
                observation_period_end_date DATE
            );
            CREATE TABLE death (person_id BIGINT, death_date DATE);
            CREATE TABLE visit_occurrence (
                visit_occurrence_id BIGINT, person_id BIGINT, visit_concept_id INTEGER,
                visit_start_date DATE, visit_end_date DATE
            );
            CREATE TABLE condition_occurrence (
                person_id BIGINT, condition_concept_id INTEGER, condition_start_date DATE,
                visit_occurrence_id BIGINT
            );
            CREATE TABLE drug_exposure (
                person_id BIGINT, drug_concept_id INTEGER, drug_exposure_start_date DATE,
                visit_occurrence_id BIGINT
            );
            CREATE TABLE measurement (
                person_id BIGINT, measurement_concept_id INTEGER, measurement_date DATE,
                value_as_number DOUBLE, unit_concept_id INTEGER, visit_occurrence_id BIGINT
            );
            CREATE TABLE concept_ancestor (
                ancestor_concept_id INTEGER, descendant_concept_id INTEGER,
                min_levels_of_separation INTEGER, max_levels_of_separation INTEGER
            );
            CREATE TABLE cohort (
                cohort_definition_id INTEGER, subject_id BIGINT,
                cohort_start_date DATE, cohort_end_date DATE
            );
            """
        )

        # Mini clinical ontology: T2DM (201826) -> Diabetes (201820) -> Metabolic disorder (436670)
        # Essential HTN (320128) -> Hypertensive disorder (316866)
        con.executemany(
            "INSERT INTO concept_ancestor VALUES (?, ?, ?, ?)",
            [
                (201820, 201826, 1, 1),
                (436670, 201820, 1, 1),
                (436670, 201826, 2, 2),
                (316866, 320128, 1, 1),
            ],
        )

        rng = np.random.default_rng(seed)
        person_rows = []
        op_rows = []
        death_rows = []
        visit_rows = []
        cond_rows = []
        drug_rows = []
        meas_rows = []
        cohort_rows = []

        vid = 1
        for i in range(n_subjects):
            pid = i + 1
            high_risk = (i % 3) == 0
            gender = 8507 if (i % 2 == 0) else 8532
            yob = int(1950 + (i % 35))
            person_rows.append((pid, gender, yob, 6, 15, 8527, i % 5))

            op_start = date(2016, 1, 1)
            op_end = date(2024, 12, 31) if (i % 4 != 0) else date(2022, 6, 30)
            op_rows.append((pid, op_start, op_end))

            index_d = date(2021, 1, 15) + timedelta(days=int(rng.integers(0, 180)))
            cohort_rows.append((1, pid, index_d, index_d))

            # 4 pre-index visits (mix of outpatient 9202 and inpatient 9201)
            for v_k in range(4):
                v_start = index_d - timedelta(days=int(30 * (4 - v_k)))
                vtype = 9201 if (high_risk and v_k == 3) else 9202
                v_end = v_start + timedelta(days=3 if vtype == 9201 else 0)
                visit_rows.append((vid, pid, vtype, v_start, v_end))

                cond_id = 201826 if high_risk else 320128
                cond_rows.append((pid, cond_id, v_start, vid))
                if v_k == 0:
                    cond_rows.append((pid, 201820 if high_risk else 316866, v_start, vid))
                drug_rows.append((pid, 1503297 if high_risk else 1308216, v_start, vid))

                # Glucose in mixed units (8753 mmol/L vs 8840 mg/dL)
                use_mmol = i % 2 == 1
                z_lat = float(rng.normal(1.5 if high_risk else -0.5, 0.7))
                val = (5.5 + z_lat) if use_mmol else (99.0 + 18.0 * z_lat)
                unit = 8753 if use_mmol else 8840
                meas_rows.append((pid, 3004501, v_start, val, unit, vid))
                vid += 1

            # Post-index outcome (cohort 2) or competing death
            if high_risk and (i % 6 != 0):
                out_d = index_d + timedelta(days=int(rng.integers(30, 320)))
                if out_d <= op_end:
                    cohort_rows.append((2, pid, out_d, out_d))
                    cond_rows.append((pid, 4329847, out_d, None))
            elif i % 5 == 0:
                dth_d = index_d + timedelta(days=int(rng.integers(45, 340)))
                if dth_d <= op_end:
                    death_rows.append((pid, dth_d))

        con.executemany("INSERT INTO person VALUES (?, ?, ?, ?, ?, ?, ?)", person_rows)
        con.executemany("INSERT INTO observation_period VALUES (?, ?, ?)", op_rows)
        if death_rows:
            con.executemany("INSERT INTO death VALUES (?, ?)", death_rows)
        con.executemany("INSERT INTO visit_occurrence VALUES (?, ?, ?, ?, ?)", visit_rows)
        con.executemany("INSERT INTO condition_occurrence VALUES (?, ?, ?, ?)", cond_rows)
        con.executemany("INSERT INTO drug_exposure VALUES (?, ?, ?, ?)", drug_rows)
        con.executemany("INSERT INTO measurement VALUES (?, ?, ?, ?, ?, ?)", meas_rows)
        con.executemany("INSERT INTO cohort VALUES (?, ?, ?, ?)", cohort_rows)

        if as_parquet_dir:
            for tbl in (
                "person",
                "observation_period",
                "death",
                "visit_occurrence",
                "condition_occurrence",
                "drug_exposure",
                "measurement",
                "concept_ancestor",
                "cohort",
            ):
                p = dst / f"{tbl}.parquet"
                con.execute(f"COPY {quote_ident(tbl)} TO {sql_str(p.as_posix())} (FORMAT PARQUET)")
    finally:
        con.close()
    return dst
