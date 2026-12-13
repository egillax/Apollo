"""Streaming DuckDB OMOP CDM 5.x ingestion into zero-copy TimelineStore v2.

Supports:
  - DuckDB OMOP CDM databases (for example ``omop.duckdb``)
  - Local directories of OMOP Parquet tables (for example ``mimic-omop``)
  - Already-open ``duckdb.DuckDBPyConnection`` handles

Extracts:
  - Canonical ``OMOP:<concept_id>`` (plus qualitative ``OMOP:<cid>:VAL:<vcid>``) events across
    condition, drug, measurement, procedure, observation, device, visit, and death tables
  - Train-only per-``(concept, unit)`` robust median/IQR & 33-point tail-refined quantiles in DuckDB
  - Per-subject observation-period interval CSR (``obs_period_offsets``, ``obs_period_spans_sec``)
  - Structured visit spans (``visit_offsets``, ``visit_id``, ``visit_type``, ``visit_span_sec``)
    when ``visit_occurrence_id`` is present (for paper-faithful CEHR-GPT)
  - Compact CSR ontology ancestor table (``ontology.npz``) including rolled-up abstract ancestors
    when ``concept_ancestor`` is present (for paper-faithful MOTOR)
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import polars as pl
from numpy.lib.format import open_memmap

from apollo.core.errors import DataError, SpecError
from apollo.core.provenance import STORE_SCHEMA_VERSION, build_provenance
from apollo.core.specs import BOS_ID, INF_SEC, PAD_ID, UNK_ID, SplitName
from apollo.data._sql import (
    quote_ident,
    quote_qualified_ident,
    split_catalog_schema,
    sql_str,
    validate_memory_limit,
)
from apollo.data.builder import TimelineStoreBuilder, _apply_numeric_stats, quantile_grid_probs
from apollo.data.store import TimelineStore

# Standard OMOP CDM v5.3/v5.4/v5.5 clinical event tables
# (table, domain, concept_col, date_col, datetime_col, num_col, unit_col, val_concept_col)
_OMOP_EVENT_TABLES: tuple[
    tuple[str, str, str, str, str, str | None, str | None, str | None], ...
] = (
    (
        "condition_occurrence",
        "Condition",
        "condition_concept_id",
        "condition_start_date",
        "condition_start_datetime",
        None,
        None,
        None,
    ),
    (
        "drug_exposure",
        "Drug",
        "drug_concept_id",
        "drug_exposure_start_date",
        "drug_exposure_start_datetime",
        None,
        None,
        None,
    ),
    (
        "measurement",
        "Measurement",
        "measurement_concept_id",
        "measurement_date",
        "measurement_datetime",
        "value_as_number",
        "unit_concept_id",
        "value_as_concept_id",
    ),
    (
        "procedure_occurrence",
        "Procedure",
        "procedure_concept_id",
        "procedure_date",
        "procedure_datetime",
        None,
        None,
        None,
    ),
    (
        "observation",
        "Observation",
        "observation_concept_id",
        "observation_date",
        "observation_datetime",
        "value_as_number",
        "unit_concept_id",
        "value_as_concept_id",
    ),
    (
        "device_exposure",
        "Device",
        "device_concept_id",
        "device_exposure_start_date",
        "device_exposure_start_datetime",
        None,
        None,
        None,
    ),
)

# OMOP Standard Type Concept IDs identifying post-hoc billing / discharge-summary records:
#   32821 = EHR billing record
#   32823 = EHR discharge record
#   32824 = EHR discharge summary
# Genuine admission-time clinical findings use e.g. 32817 (EHR), 32818 (EHR administration),
# 32833 (EHR order), 32838 (EHR prescription), or 32856 (Lab), so filtering on these type
# concepts shifts discharge-billed codes across all domain-routed tables without moving real
# admission-time vitals, labs, or clinical observations.
_BILLING_TYPE_CONCEPT_IDS: tuple[int, ...] = (32821, 32823, 32824)
_BILLING_TYPE_ID_SQL: str = "(" + ", ".join(str(x) for x in _BILLING_TYPE_CONCEPT_IDS) + ")"
_OMOP_TYPE_CONCEPT_COLS: dict[str, str] = {
    "condition_occurrence": "condition_type_concept_id",
    "observation": "observation_type_concept_id",
    "measurement": "measurement_type_concept_id",
    "procedure_occurrence": "procedure_type_concept_id",
    "drug_exposure": "drug_type_concept_id",
    "device_exposure": "device_type_concept_id",
}

_PARQUET_OMOP_TABLES: tuple[str, ...] = (
    "person",
    "observation_period",
    "death",
    "visit_occurrence",
    "condition_occurrence",
    "drug_exposure",
    "measurement",
    "procedure_occurrence",
    "observation",
    "device_exposure",
    "concept",
    "concept_ancestor",
)


def _query_pl(
    con: duckdb.DuckDBPyConnection, sql: str, params: list[Any] | None = None
) -> pl.DataFrame:
    rel = con.sql(sql, params=params) if params is not None else con.sql(sql)
    df = pl.from_arrow(rel.to_arrow_table())
    assert isinstance(df, pl.DataFrame)
    return df


def _table_columns(con: duckdb.DuckDBPyConnection, schema: str, table: str) -> set[str]:
    cat, sch = split_catalog_schema(schema)
    if cat is not None:
        rows = con.execute(
            """
            SELECT lower(column_name)
            FROM information_schema.columns
            WHERE lower(table_catalog) = lower(?)
              AND lower(table_schema) = lower(?)
              AND lower(table_name) = lower(?)
            """,
            [cat, sch, table],
        ).fetchall()
    else:
        rows = con.execute(
            """
            SELECT lower(column_name)
            FROM information_schema.columns
            WHERE lower(table_schema) = lower(?) AND lower(table_name) = lower(?)
            """,
            [sch, table],
        ).fetchall()
    return {str(r[0]) for r in rows}


def _mount_parquet_dir(con: duckdb.DuckDBPyConnection, parquet_dir: Path) -> None:
    """Register OMOP Parquet files (or table subdirectories) as DuckDB views in ``main``."""
    found = 0
    for tbl in _PARQUET_OMOP_TABLES:
        single = parquet_dir / f"{tbl}.parquet"
        sub = parquet_dir / tbl
        q_tbl = quote_ident(tbl)
        if single.is_file():
            con.execute(
                f"CREATE VIEW {q_tbl} AS SELECT * FROM read_parquet({sql_str(single.as_posix())})"
            )
            found += 1
        elif sub.is_dir() and list(sub.glob("*.parquet")):
            glob_p = (sub / "*.parquet").as_posix()
            con.execute(f"CREATE VIEW {q_tbl} AS SELECT * FROM read_parquet({sql_str(glob_p)})")
            found += 1
    if found == 0:
        raise DataError(f"No OMOP Parquet tables found under {parquet_dir}")


def _event_union_sql(
    con: duckdb.DuckDBPyConnection,
    schema: str,
    q_schema: str,
    *,
    include_visit_events: bool = True,
    shift_billing_to_visit_end: bool = False,
    shift_discharge_conditions: bool = False,
) -> tuple[str, list[str]]:
    """Build a schema-introspected UNION ALL SQL view across all present OMOP event tables."""
    parts: list[str] = []
    tables_used: list[str] = []
    eff_shift = bool(shift_billing_to_visit_end or shift_discharge_conditions)
    vcols_shared = _table_columns(con, schema, "visit_occurrence")
    can_shift_billing = (
        eff_shift
        and "visit_occurrence_id" in vcols_shared
        and ("visit_start_datetime" in vcols_shared or "visit_start_date" in vcols_shared)
        and ("visit_end_datetime" in vcols_shared or "visit_end_date" in vcols_shared)
    )
    v_subquery = ""
    v_person_join = ""
    if can_shift_billing:
        if "visit_start_datetime" in vcols_shared and "visit_start_date" in vcols_shared:
            v_st_expr = (
                "COALESCE(TRY_CAST(visit_start_datetime AS TIMESTAMP), "
                "TRY_CAST(visit_start_date AS TIMESTAMP))"
            )
        elif "visit_start_datetime" in vcols_shared:
            v_st_expr = "TRY_CAST(visit_start_datetime AS TIMESTAMP)"
        else:
            v_st_expr = "TRY_CAST(visit_start_date AS TIMESTAMP)"

        if "visit_end_datetime" in vcols_shared and "visit_end_date" in vcols_shared:
            v_ed_expr = (
                "COALESCE(TRY_CAST(visit_end_datetime AS TIMESTAMP), "
                "TRY_CAST(visit_end_date AS TIMESTAMP) + INTERVAL 86399 SECOND)"
            )
            v_ed_prec = (
                "CASE WHEN TRY_CAST(visit_end_datetime AS TIMESTAMP) IS NULL THEN 1 ELSE 0 END"
            )
        elif "visit_end_datetime" in vcols_shared:
            v_ed_expr = "TRY_CAST(visit_end_datetime AS TIMESTAMP)"
            v_ed_prec = "0"
        else:
            v_ed_expr = "TRY_CAST(visit_end_date AS TIMESTAMP) + INTERVAL 86399 SECOND"
            v_ed_prec = "1"

        has_v_pid = "person_id" in vcols_shared
        v_pid_sel = "CAST(person_id AS BIGINT) AS person_id, " if has_v_pid else ""
        v_part_by = (
            "CAST(person_id AS BIGINT), CAST(visit_occurrence_id AS BIGINT)"
            if has_v_pid
            else "CAST(visit_occurrence_id AS BIGINT)"
        )
        v_person_join = "CAST(t.person_id AS BIGINT) = v.person_id AND " if has_v_pid else ""
        v_pid_where = "AND person_id IS NOT NULL " if has_v_pid else ""
        v_subquery = (
            f"SELECT {v_pid_sel}"
            f"CAST(visit_occurrence_id AS BIGINT) AS visit_occurrence_id, "
            f"{v_st_expr} AS v_start, "
            f"{v_ed_expr} AS v_end, "
            f"{v_ed_prec} AS v_end_prec "
            f'FROM {q_schema}."visit_occurrence" '
            f"WHERE visit_occurrence_id IS NOT NULL {v_pid_where}"
            f"AND ({v_st_expr}) IS NOT NULL "
            f"AND ({v_ed_expr}) IS NOT NULL "
            f"AND ({v_ed_expr}) > ({v_st_expr}) "
            f"QUALIFY ROW_NUMBER() OVER ("
            f"PARTITION BY {v_part_by} "
            f"ORDER BY ({v_st_expr}) ASC, ({v_ed_expr}) DESC"
            f") = 1"
        )

    for tbl, dom, cid_col, d_col, dt_col, num_col, unit_col, vcid_col in _OMOP_EVENT_TABLES:
        cols = _table_columns(con, schema, tbl)
        if "person_id" not in cols or cid_col not in cols:
            continue
        has_dt = dt_col in cols
        has_d = d_col in cols
        if not has_dt and not has_d:
            continue
        type_col = _OMOP_TYPE_CONCEPT_COLS.get(tbl)
        do_shift_tbl = (
            can_shift_billing
            and type_col is not None
            and type_col in cols
            and "visit_occurrence_id" in cols
        )
        p_t = "t." if do_shift_tbl else ""
        if has_dt and has_d:
            raw_ts = (
                f"COALESCE(TRY_CAST({p_t}{dt_col} AS TIMESTAMP), "
                f"TRY_CAST({p_t}{d_col} AS TIMESTAMP))"
            )
            raw_prec = f"CASE WHEN TRY_CAST({p_t}{dt_col} AS TIMESTAMP) IS NULL THEN 1 ELSE 0 END"
        elif has_dt:
            raw_ts = f"TRY_CAST({p_t}{dt_col} AS TIMESTAMP)"
            raw_prec = "0"
        else:
            raw_ts = f"TRY_CAST({p_t}{d_col} AS TIMESTAMP)"
            raw_prec = "1"

        if do_shift_tbl:
            shift_cond = f"v.visit_occurrence_id IS NOT NULL AND ({raw_ts}) = v.v_start"
            ts_expr = f"CASE WHEN {shift_cond} THEN v.v_end ELSE ({raw_ts}) END"
            prec_expr = f"CASE WHEN {shift_cond} THEN v.v_end_prec ELSE ({raw_prec}) END"
        else:
            ts_expr = raw_ts
            prec_expr = raw_prec

        num_expr = (
            f"TRY_CAST({p_t}{num_col} AS DOUBLE)"
            if (num_col and num_col in cols)
            else "NULL::DOUBLE"
        )
        if unit_col and unit_col in cols:
            unit_expr = (
                f"CASE WHEN {p_t}{unit_col} IS NOT NULL "
                f"AND TRY_CAST({p_t}{unit_col} AS BIGINT) > 0 "
                f"THEN 'UNIT:' || CAST(TRY_CAST({p_t}{unit_col} AS BIGINT) AS VARCHAR) ELSE '' END"
            )
        else:
            unit_expr = "''"

        if vcid_col and vcid_col in cols:
            key_expr = (
                f"CASE WHEN ({num_expr} IS NULL OR NOT isfinite({num_expr})) "
                f"AND {p_t}{vcid_col} IS NOT NULL AND TRY_CAST({p_t}{vcid_col} AS BIGINT) > 0 "
                f"THEN 'OMOP:' || CAST(CAST({p_t}{cid_col} AS BIGINT) AS VARCHAR) "
                f"|| ':VAL:' || CAST(TRY_CAST({p_t}{vcid_col} AS BIGINT) AS VARCHAR) "
                f"ELSE 'OMOP:' || CAST(CAST({p_t}{cid_col} AS BIGINT) AS VARCHAR) END"
            )
        else:
            key_expr = f"'OMOP:' || CAST(CAST({p_t}{cid_col} AS BIGINT) AS VARCHAR)"

        vis_expr = (
            f"TRY_CAST({p_t}visit_occurrence_id AS BIGINT)"
            if "visit_occurrence_id" in cols
            else "NULL::BIGINT"
        )

        q_tbl = quote_ident(tbl)
        if do_shift_tbl and type_col is not None:
            q_type_col = quote_ident(type_col)
            from_clause = (
                f"{q_schema}.{q_tbl} t LEFT JOIN ({v_subquery}) v "
                f"ON {v_person_join}"
                f"TRY_CAST(t.visit_occurrence_id AS BIGINT) = v.visit_occurrence_id "
                f"AND TRY_CAST(t.{q_type_col} AS BIGINT) IN {_BILLING_TYPE_ID_SQL}"
            )
        else:
            from_clause = f"{q_schema}.{q_tbl}"
        parts.append(
            f"""
            SELECT
                CAST({p_t}person_id AS BIGINT) AS subject_id,
                CAST(FLOOR(EPOCH({ts_expr})) AS BIGINT) AS time_sec,
                CAST({prec_expr} AS UTINYINT) AS time_prec,
                {key_expr} AS canonical_key,
                CAST({p_t}{cid_col} AS BIGINT) AS omop_concept_id,
                {sql_str(dom)} AS domain_id,
                {num_expr} AS num_val,
                {unit_expr} AS unit_str,
                {vis_expr} AS visit_occurrence_id
            FROM {from_clause}
            WHERE {p_t}{cid_col} IS NOT NULL
              AND TRY_CAST({p_t}{cid_col} AS BIGINT) > 0
              AND {raw_ts} IS NOT NULL
            """
        )
        tables_used.append(tbl)

    if include_visit_events:
        vcols = _table_columns(con, schema, "visit_occurrence")
        if (
            "person_id" in vcols
            and "visit_concept_id" in vcols
            and ("visit_start_date" in vcols or "visit_start_datetime" in vcols)
        ):
            if "visit_start_datetime" in vcols and "visit_start_date" in vcols:
                ts_e = (
                    "COALESCE(TRY_CAST(visit_start_datetime AS TIMESTAMP), "
                    "TRY_CAST(visit_start_date AS TIMESTAMP))"
                )
                prec_v = (
                    "CASE WHEN TRY_CAST(visit_start_datetime AS TIMESTAMP) IS NULL "
                    "THEN 1 ELSE 0 END"
                )
            elif "visit_start_datetime" in vcols:
                ts_e = "TRY_CAST(visit_start_datetime AS TIMESTAMP)"
                prec_v = "0"
            else:
                ts_e = "TRY_CAST(visit_start_date AS TIMESTAMP)"
                prec_v = "1"
            vis_e = (
                "TRY_CAST(visit_occurrence_id AS BIGINT)"
                if "visit_occurrence_id" in vcols
                else "NULL::BIGINT"
            )
            parts.append(
                f"""
                SELECT
                    CAST(person_id AS BIGINT) AS subject_id,
                    CAST(FLOOR(EPOCH({ts_e})) AS BIGINT) AS time_sec,
                    CAST({prec_v} AS UTINYINT) AS time_prec,
                    'OMOP:' || CAST(CAST(visit_concept_id AS BIGINT) AS VARCHAR) AS canonical_key,
                    CAST(visit_concept_id AS BIGINT) AS omop_concept_id,
                    'Visit' AS domain_id,
                    NULL::DOUBLE AS num_val,
                    '' AS unit_str,
                    {vis_e} AS visit_occurrence_id
                FROM {q_schema}."visit_occurrence"
                WHERE visit_concept_id IS NOT NULL
                  AND TRY_CAST(visit_concept_id AS BIGINT) > 0
                  AND {ts_e} IS NOT NULL
                """
            )
            tables_used.append("visit_occurrence")

    dcols = _table_columns(con, schema, "death")
    if "person_id" in dcols and ("death_date" in dcols or "death_datetime" in dcols):
        if "death_datetime" in dcols and "death_date" in dcols:
            # Date-only death placed at end-of-day (+86399s) so same-day pre-death labs stay visible
            ts_d = (
                "COALESCE("
                "CAST(FLOOR(EPOCH(TRY_CAST(death_datetime AS TIMESTAMP))) AS BIGINT), "
                "CAST(FLOOR(EPOCH(TRY_CAST(death_date AS TIMESTAMP))) AS BIGINT) + 86399)"
            )
            prec_d = "CASE WHEN TRY_CAST(death_datetime AS TIMESTAMP) IS NULL THEN 1 ELSE 0 END"
            not_null_d = (
                "(TRY_CAST(death_datetime AS TIMESTAMP) IS NOT NULL "
                "OR TRY_CAST(death_date AS TIMESTAMP) IS NOT NULL)"
            )
        elif "death_datetime" in dcols:
            ts_d = "CAST(FLOOR(EPOCH(TRY_CAST(death_datetime AS TIMESTAMP))) AS BIGINT)"
            prec_d = "0"
            not_null_d = "TRY_CAST(death_datetime AS TIMESTAMP) IS NOT NULL"
        else:
            ts_d = "CAST(FLOOR(EPOCH(TRY_CAST(death_date AS TIMESTAMP))) AS BIGINT) + 86399"
            prec_d = "1"
            not_null_d = "TRY_CAST(death_date AS TIMESTAMP) IS NOT NULL"
        parts.append(
            f"""
            SELECT
                CAST(person_id AS BIGINT) AS subject_id,
                {ts_d} AS time_sec,
                CAST({prec_d} AS UTINYINT) AS time_prec,
                'OMOP_DEATH' AS canonical_key,
                CAST(0 AS BIGINT) AS omop_concept_id,
                'Death' AS domain_id,
                NULL::DOUBLE AS num_val,
                '' AS unit_str,
                NULL::BIGINT AS visit_occurrence_id
            FROM {q_schema}."death"
            WHERE {not_null_d}
            """
        )
        tables_used.append("death")

    if not parts:
        raise DataError(f"No readable OMOP clinical event tables found in schema {schema!r}")
    return "\nUNION ALL\n".join(parts), tables_used


def _export_ontology_csr(
    con: duckdb.DuckDBPyConnection,
    schema: str,
    q_schema: str,
    vocab_df: pl.DataFrame,
    root: Path,
    *,
    min_patient_count: int = 5,
    n_train_subjects: int = 0,
    max_abstract_ancestors: int = 16384,
) -> tuple[pl.DataFrame, bool]:
    """Export CSR ``ontology.npz`` from ``concept_ancestor`` without bloating ``vocab.parquet``.

    Observed concepts keep IDs ``[0..base_vocab-1]`` so non-MOTOR recipes pay zero dead softmax
    or hazard parameters. Abstract OMOP ancestors reachable from observed concepts are assigned
    virtual ontology IDs ``[base_vocab..ont_vocab_size-1]`` inside ``ontology.npz`` (together with
    ``abs_omop_concept_ids`` and ``abs_indptr``/``abs_ancestors`` DAG edges) for MOTOR's
    ``HierarchicalTokenEmbedding``, ontology rollup, and conditional hierarchical entropy targets.
    """
    del n_train_subjects
    ca_cols = _table_columns(con, schema, "concept_ancestor")
    if not {"descendant_concept_id", "ancestor_concept_id"}.issubset(ca_cols):
        return vocab_df, False
    has_min_lvl = "min_levels_of_separation" in ca_cols
    min_col = (
        "MIN(CAST(ca.min_levels_of_separation AS SMALLINT))"
        if has_min_lvl
        else "CAST(1 AS SMALLINT)"
    )
    lvl_filter = "AND CAST(ca.min_levels_of_separation AS INTEGER) >= 1" if has_min_lvl else ""
    concept_cols = _table_columns(con, schema, "concept")
    has_vocab_col = {"concept_id", "vocabulary_id"}.issubset(concept_cols)
    # Exclude non-ontological FDA drug-packaging/labeling vocabularies (e.g., 140k flat SPL
    # package inserts in Athena OMOP concept_ancestor) that lack parent DAG edges and would
    # otherwise crowd out true clinical SNOMED/ATC/RxNorm/LOINC/ICD10PCS/CPT4 ancestors.
    excl_vocabs = "('SPL', 'NDC', 'GPI', 'GCN_SEQNO', 'MULTUM')"
    vocab_join = (
        f'LEFT JOIN {q_schema}."concept" c '
        f"ON CAST(ca.ancestor_concept_id AS BIGINT) = CAST(c.concept_id AS BIGINT)"
        if has_vocab_col
        else ""
    )
    vocab_filter = (
        "AND (c.vocabulary_id IS NULL "
        f"OR UPPER(CAST(c.vocabulary_id AS VARCHAR)) NOT IN {excl_vocabs})"
        if has_vocab_col
        else ""
    )
    omop_leaf = vocab_df.filter(
        (pl.col("omop_concept_id") > 0) & ~pl.col("canonical_key").str.contains(":VAL:")
    ).select(["omop_concept_id", "code_id", "train_patient_count"])
    if omop_leaf.height == 0:
        return vocab_df, False

    con.register("_omop_leaf", omop_leaf.to_arrow())
    abs_df = _query_pl(
        con,
        f"""
        SELECT
            CAST(ca.ancestor_concept_id AS BIGINT) AS anc_cid,
            SUM(d.train_patient_count)::BIGINT AS approx_pf
        FROM {q_schema}."concept_ancestor" ca
        INNER JOIN _omop_leaf d ON CAST(ca.descendant_concept_id AS BIGINT) = d.omop_concept_id
        LEFT JOIN _omop_leaf a ON CAST(ca.ancestor_concept_id AS BIGINT) = a.omop_concept_id
        {vocab_join}
        WHERE a.code_id IS NULL
          AND CAST(ca.ancestor_concept_id AS BIGINT) > 0
          AND CAST(ca.ancestor_concept_id AS BIGINT) <> CAST(ca.descendant_concept_id AS BIGINT)
          {lvl_filter}
          {vocab_filter}
        GROUP BY 1
        HAVING SUM(d.train_patient_count) >= {int(min_patient_count)}
        ORDER BY approx_pf DESC, anc_cid ASC
        LIMIT {int(max_abstract_ancestors)}
        """,
    )
    base_n = vocab_df.height
    omop_map_leaf = omop_leaf.select(["omop_concept_id", "code_id"])
    if abs_df.height > 0:
        abs_omop_ids = abs_df["anc_cid"].cast(pl.Int64).to_numpy().astype(np.int64)
        abs_map = pl.DataFrame(
            {
                "omop_concept_id": abs_df["anc_cid"].cast(pl.Int64),
                "code_id": pl.Series(list(range(base_n, base_n + abs_df.height)), dtype=pl.Int32),
            }
        )
        anc_lookup = pl.concat([omop_map_leaf, abs_map], how="vertical")
        ont_vocab_size = base_n + abs_df.height
    else:
        abs_omop_ids = np.zeros(0, dtype=np.int64)
        abs_map = pl.DataFrame(
            {
                "omop_concept_id": pl.Series([], dtype=pl.Int64),
                "code_id": pl.Series([], dtype=pl.Int32),
            }
        )
        anc_lookup = omop_map_leaf
        ont_vocab_size = base_n

    con.register("_omop_leaf_map", omop_map_leaf.to_arrow())
    con.register("_omop_anc_map", anc_lookup.to_arrow())
    edges = con.execute(
        f"""
        SELECT
            d.code_id AS child_id,
            a.code_id AS ancestor_id,
            {min_col} AS min_level
        FROM {q_schema}."concept_ancestor" ca
        INNER JOIN _omop_leaf_map d ON CAST(ca.descendant_concept_id AS BIGINT) = d.omop_concept_id
        INNER JOIN _omop_anc_map a ON CAST(ca.ancestor_concept_id AS BIGINT) = a.omop_concept_id
        WHERE d.code_id <> a.code_id
        GROUP BY 1, 2
        ORDER BY child_id, ancestor_id
        """
    ).fetchnumpy()
    child = np.asarray(edges["child_id"], dtype=np.int32)
    anc = np.asarray(edges["ancestor_id"], dtype=np.int32)
    lvl = np.asarray(edges["min_level"], dtype=np.int16)
    indptr = np.zeros(base_n + 1, dtype=np.int64)
    if child.size > 0:
        indptr[1:] = np.cumsum(np.bincount(child, minlength=base_n), dtype=np.int64)

    n_abs = int(abs_omop_ids.size)
    abs_indptr = np.zeros(n_abs + 1, dtype=np.int64)
    abs_anc = np.zeros(0, dtype=np.int32)
    if n_abs > 0:
        con.register("_omop_abs_map", abs_map.to_arrow())
        abs_edges = con.execute(
            f"""
            SELECT
                (d.code_id - {base_n})::INTEGER AS abs_idx,
                a.code_id AS ancestor_id
            FROM {q_schema}."concept_ancestor" ca
            INNER JOIN _omop_abs_map d
              ON CAST(ca.descendant_concept_id AS BIGINT) = d.omop_concept_id
            INNER JOIN _omop_anc_map a
              ON CAST(ca.ancestor_concept_id AS BIGINT) = a.omop_concept_id
            WHERE d.code_id <> a.code_id
            GROUP BY 1, 2
            ORDER BY abs_idx, ancestor_id
            """
        ).fetchnumpy()
        ac = np.asarray(abs_edges["abs_idx"], dtype=np.int32)
        abs_anc = np.asarray(abs_edges["ancestor_id"], dtype=np.int32)
        if ac.size > 0:
            abs_indptr[1:] = np.cumsum(np.bincount(ac, minlength=n_abs), dtype=np.int64)

    np.savez_compressed(
        root / "ontology.npz",
        indptr=indptr,
        ancestors=anc,
        min_levels=lvl,
        ont_vocab_size=np.int64(ont_vocab_size),
        abs_omop_concept_ids=abs_omop_ids,
        abs_indptr=abs_indptr,
        abs_ancestors=abs_anc,
    )
    return vocab_df, True


def _build_train_static_lookup(
    con: duckdb.DuckDBPyConnection,
    q_schema: str,
    col: str,
    pcols: set[str],
    table_name: str,
) -> tuple[dict[int, int], str]:
    """Fit a train-only dense Int16 lookup table for a person static categorical column."""
    if col not in pcols:
        return {}, "CAST(-1 AS SMALLINT)"
    q_col = quote_ident(col)
    rows = con.execute(
        f"""
        SELECT DISTINCT CAST(p.{q_col} AS BIGINT) AS raw_val
        FROM {q_schema}."person" p
        INNER JOIN _splits s ON CAST(p.person_id AS BIGINT) = s.subject_id AND s.split = 'train'
        WHERE p.{q_col} IS NOT NULL AND TRY_CAST(p.{q_col} AS BIGINT) > 0
        ORDER BY 1
        LIMIT 32766
        """
    ).fetchall()
    mapping = {int(r[0]): i for i, r in enumerate(rows)}
    if not mapping:
        return {}, "CAST(-1 AS SMALLINT)"
    tbl_df = pl.DataFrame(
        {"raw_val": list(mapping.keys()), "mapped_id": list(mapping.values())}
    ).cast({"raw_val": pl.Int64, "mapped_id": pl.Int16})
    con.register(table_name, tbl_df.to_arrow())
    return mapping, f"COALESCE({table_name}.mapped_id, CAST(-1 AS SMALLINT))"


def ingest_omop(
    source: Path | str | duckdb.DuckDBPyConnection,
    out_dir: Path | str,
    *,
    cdm_schema: str = "main",
    subject_splits_path: Path | str | None = None,
    builder_config: TimelineStoreBuilder | None = None,
    threads: int = 0,
    memory_limit: str | None = None,
    temp_dir: Path | str | None = None,
    train_frac: float = 0.70,
    tuning_frac: float = 0.15,
    chunk_subjects: int = 200_000,
    shift_billing_to_visit_end: bool = False,
    shift_discharge_conditions: bool = False,
) -> dict[SplitName, TimelineStore]:
    """Stream an OMOP CDM DuckDB database, Parquet directory, or connection to TimelineStore v2.

    Args:
        source: Path to a ``.duckdb`` file, path to a directory of OMOP ``.parquet`` tables,
            or an open ``duckdb.DuckDBPyConnection``.
        out_dir: Output directory where TimelineStore v2 shards will be written.
        cdm_schema: Schema (or ``catalog.schema``) containing OMOP tables (default ``"main"``).
        subject_splits_path: Optional Parquet file with ``(subject_id, split)`` columns.
        builder_config: Vocabulary pruning and numeric normalization thresholds.
        threads: DuckDB worker threads (``0`` = DuckDB default).
        memory_limit: Optional DuckDB memory limit (for example ``"96GB"``).
        temp_dir: Optional DuckDB spill directory for out-of-core sorts.
        train_frac: Deterministic hash split train fraction when ``subject_splits_path`` is None.
        tuning_frac: Deterministic hash split tuning fraction when ``subject_splits_path`` is None.
        chunk_subjects: Subject batch size for streaming memmap writes (keeps peak RAM <4 GB
            even at 10M patients / 2B events).
        shift_billing_to_visit_end: If True, shifts OMOP billing/discharge records
            (``*_type_concept_id`` in ``{32821, 32823, 32824}``) stamped identically to
            ``visit_start_datetime`` across all clinical event tables (including domain-routed
            ``condition_occurrence``, ``observation``, ``measurement``, and
            ``procedure_occurrence``) to ``visit_end_datetime`` when ``visit_end > visit_start``,
            leaving genuine admission-time clinical findings untouched.
        shift_discharge_conditions: Deprecated alias for ``shift_billing_to_visit_end``.

    Returns:
        Dictionary mapping each written split name to its opened ``TimelineStore``.
    """
    if (
        not (0.0 < train_frac <= 1.0)
        or tuning_frac < 0.0
        or (train_frac + tuning_frac) > 1.0 + 1e-9
    ):
        raise SpecError(
            f"Invalid split fractions train_frac={train_frac}, tuning_frac={tuning_frac}; "
            "require 0 < train_frac <= 1, tuning_frac >= 0, and train_frac + tuning_frac <= 1"
        )
    q_schema = quote_qualified_ident(cdm_schema)
    schema = cdm_schema
    cfg = builder_config or TimelineStoreBuilder()
    root = Path(out_dir)
    root.mkdir(parents=True, exist_ok=True)
    del chunk_subjects

    owns_con = not isinstance(source, duckdb.DuckDBPyConnection)
    source_kind = "omop_duckdb"
    if isinstance(source, duckdb.DuckDBPyConnection):
        con = source
    else:
        src_p = Path(source)
        if not src_p.exists():
            raise DataError(f"OMOP source path not found: {src_p}")
        if src_p.is_dir():
            con = duckdb.connect(":memory:")
            _mount_parquet_dir(con, src_p)
            schema = "main"
            q_schema = quote_qualified_ident("main")
            source_kind = "omop_parquet"
        else:
            con = duckdb.connect(str(src_p), read_only=True)

    try:
        if threads > 0:
            con.execute(f"PRAGMA threads={int(threads)}")
        if memory_limit:
            valid_mem = validate_memory_limit(memory_limit)
            con.execute(f"SET memory_limit={sql_str(valid_mem)}")
        if temp_dir is not None:
            tdir = Path(temp_dir)
            tdir.mkdir(parents=True, exist_ok=True)
            con.execute(f"SET temp_directory={sql_str(tdir.as_posix())}")

        pcols = _table_columns(con, schema, "person")
        if "person_id" not in pcols:
            raise DataError(f"Table {schema}.person missing or lacks person_id")

        # 1. Resolve canonical subject splits & enforce strict pairwise disjointness
        if subject_splits_path is not None:
            sp_fp = Path(subject_splits_path)
            if not sp_fp.exists():
                raise DataError(f"subject_splits_path not found: {sp_fp}")
            con.execute(
                """
                CREATE OR REPLACE TEMP TABLE _splits AS
                SELECT DISTINCT
                    CAST(subject_id AS BIGINT) AS subject_id,
                    CASE lower(trim(CAST(split AS VARCHAR)))
                        WHEN 'train' THEN 'train'
                        WHEN 'tuning' THEN 'tuning'
                        WHEN 'val' THEN 'tuning'
                        WHEN 'validation' THEN 'tuning'
                        WHEN 'held_out' THEN 'held_out'
                        WHEN 'test' THEN 'held_out'
                        ELSE NULL
                    END AS split
                FROM read_parquet(?)
                """,
                [sp_fp.as_posix()],
            )
            con.execute("DELETE FROM _splits WHERE split IS NULL")
            dup = con.execute(
                "SELECT subject_id FROM _splits GROUP BY 1 HAVING COUNT(*) > 1 LIMIT 1"
            ).fetchone()
            if dup is not None:
                raise DataError(
                    f"subject_splits_path {sp_fp} assigns subject {int(dup[0])} to multiple splits"
                )
        else:
            tr_cut = round(train_frac * 10000)
            tu_cut = round((train_frac + tuning_frac) * 10000)
            con.execute(
                f"""
                CREATE OR REPLACE TEMP TABLE _splits AS
                SELECT DISTINCT
                    CAST(person_id AS BIGINT) AS subject_id,
                    CASE
                        WHEN (hash(CAST(person_id AS BIGINT)) % 10000) < {tr_cut} THEN 'train'
                        WHEN (hash(CAST(person_id AS BIGINT)) % 10000) < {tu_cut} THEN 'tuning'
                        ELSE 'held_out'
                    END AS split
                FROM {q_schema}."person"
                """
            )

        # 2. Subject demographics + train-only dense categorical lookups + obs_period + death_sec
        y_expr = "COALESCE(p.year_of_birth, 1970)" if "year_of_birth" in pcols else "1970"
        m_expr = "COALESCE(p.month_of_birth, 6)" if "month_of_birth" in pcols else "6"
        d_expr = "COALESCE(p.day_of_birth, 15)" if "day_of_birth" in pcols else "15"
        # Allow date-shifted de-identified CDMs (e.g., MIMIC-IV shifted years ~2100-2210)
        # while still guarding make_date() against corrupt sentinel years like 0 or 9999.
        clamped_dob = (
            f"FLOOR(EPOCH(make_date("
            f"GREATEST(1800, LEAST(2500, TRY_CAST({y_expr} AS INTEGER))), "
            f"GREATEST(1, LEAST(12, TRY_CAST({m_expr} AS INTEGER))), "
            f"GREATEST(1, LEAST(28, TRY_CAST({d_expr} AS INTEGER))))))"
        )
        if "birth_datetime" in pcols:
            birth_expr = (
                f"COALESCE(FLOOR(EPOCH(TRY_CAST(p.birth_datetime AS TIMESTAMP))), {clamped_dob})"
            )
        else:
            birth_expr = clamped_dob

        sex_expr = (
            "CASE WHEN p.gender_concept_id = 8507 THEN 1 "
            "WHEN p.gender_concept_id = 8532 THEN 0 ELSE -1 END"
            if "gender_concept_id" in pcols
            else "-1"
        )

        race_map, race_expr = _build_train_static_lookup(
            con, q_schema, "race_concept_id", pcols, "_race_map"
        )
        eth_map, eth_expr = _build_train_static_lookup(
            con, q_schema, "ethnicity_concept_id", pcols, "_eth_map"
        )
        site_map, site_expr = _build_train_static_lookup(
            con, q_schema, "care_site_id", pcols, "_site_map"
        )
        race_join = (
            "LEFT JOIN _race_map ON TRY_CAST(p.race_concept_id AS BIGINT) = _race_map.raw_val"
            if race_map
            else ""
        )
        eth_join = (
            "LEFT JOIN _eth_map ON TRY_CAST(p.ethnicity_concept_id AS BIGINT) = _eth_map.raw_val"
            if eth_map
            else ""
        )
        site_join = (
            "LEFT JOIN _site_map ON TRY_CAST(p.care_site_id AS BIGINT) = _site_map.raw_val"
            if site_map
            else ""
        )

        op_cols = _table_columns(con, schema, "observation_period")
        has_op_table = "person_id" in op_cols and "observation_period_end_date" in op_cols
        has_op_spans = has_op_table and "observation_period_start_date" in op_cols
        if has_op_table:
            op_join = f"""
            LEFT JOIN (
                SELECT CAST(person_id AS BIGINT) AS subject_id,
                       MAX(CAST(
                           FLOOR(EPOCH(
                               TRY_CAST(observation_period_end_date AS TIMESTAMP)
                           )) AS BIGINT
                       ) + 86399) AS obs_end_sec
                FROM {q_schema}."observation_period"
                WHERE observation_period_end_date IS NOT NULL
                GROUP BY 1
            ) op USING (subject_id)
            """
            op_sel = f"COALESCE(op.obs_end_sec, {INF_SEC}) AS obs_end_sec"
        else:
            op_join = ""
            op_sel = f"CAST({INF_SEC} AS BIGINT) AS obs_end_sec"

        d_cols = _table_columns(con, schema, "death")
        if "person_id" in d_cols and ("death_date" in d_cols or "death_datetime" in d_cols):
            if "death_datetime" in d_cols and "death_date" in d_cols:
                dt_d_sec = (
                    "COALESCE("
                    "CAST(FLOOR(EPOCH(TRY_CAST(death_datetime AS TIMESTAMP))) AS BIGINT), "
                    "CAST(FLOOR(EPOCH(TRY_CAST(death_date AS TIMESTAMP))) AS BIGINT) + 86399)"
                )
                d_where = (
                    "TRY_CAST(death_datetime AS TIMESTAMP) IS NOT NULL "
                    "OR TRY_CAST(death_date AS TIMESTAMP) IS NOT NULL"
                )
            elif "death_datetime" in d_cols:
                dt_d_sec = "CAST(FLOOR(EPOCH(TRY_CAST(death_datetime AS TIMESTAMP))) AS BIGINT)"
                d_where = "TRY_CAST(death_datetime AS TIMESTAMP) IS NOT NULL"
            else:
                dt_d_sec = "CAST(FLOOR(EPOCH(TRY_CAST(death_date AS TIMESTAMP))) AS BIGINT) + 86399"
                d_where = "TRY_CAST(death_date AS TIMESTAMP) IS NOT NULL"
            d_join = f"""
            LEFT JOIN (
                SELECT CAST(person_id AS BIGINT) AS subject_id,
                       MIN({dt_d_sec}) AS death_sec
                FROM {q_schema}."death"
                WHERE {d_where}
                GROUP BY 1
            ) d USING (subject_id)
            """
            d_sel = f"COALESCE(d.death_sec, {INF_SEC}) AS death_sec"
        else:
            d_join = ""
            d_sel = f"CAST({INF_SEC} AS BIGINT) AS death_sec"

        con.execute(
            f"""
            CREATE OR REPLACE TEMP TABLE _subjects AS
            SELECT
                s.subject_id,
                s.split,
                CAST(COALESCE({birth_expr}, 0) AS BIGINT) AS birth_sec,
                CAST({sex_expr} AS SMALLINT) AS sex,
                CAST({race_expr} AS SMALLINT) AS race,
                CAST({eth_expr} AS SMALLINT) AS ethnicity,
                CAST({site_expr} AS SMALLINT) AS site_id,
                {op_sel},
                {d_sel}
            FROM _splits s
            INNER JOIN {q_schema}."person" p ON CAST(p.person_id AS BIGINT) = s.subject_id
            {race_join}
            {eth_join}
            {site_join}
            {op_join}
            {d_join}
            QUALIFY ROW_NUMBER() OVER (PARTITION BY s.subject_id ORDER BY s.subject_id) = 1
            """
        )

        # 3. Unified event view + train-only vocab, units, visit_types, and robust numeric stats
        eff_shift_billing = bool(shift_billing_to_visit_end or shift_discharge_conditions)
        union_sql, tables_used = _event_union_sql(
            con,
            schema,
            q_schema,
            shift_billing_to_visit_end=eff_shift_billing,
        )
        con.execute(f"CREATE OR REPLACE TEMP VIEW _all_events AS {union_sql}")

        v_df = _query_pl(
            con,
            f"""
            SELECT
                e.canonical_key,
                ANY_VALUE(e.omop_concept_id) AS omop_concept_id,
                ANY_VALUE(e.domain_id) AS domain_id,
                BOOL_OR(e.num_val IS NOT NULL AND isfinite(e.num_val)) AS is_numeric,
                COUNT(*)::BIGINT AS train_count,
                COUNT(DISTINCT e.subject_id)::BIGINT AS train_patient_count
            FROM _all_events e
            INNER JOIN _subjects s ON e.subject_id = s.subject_id AND s.split = 'train'
            GROUP BY e.canonical_key
            HAVING COUNT(DISTINCT e.subject_id) >= {int(cfg.min_patient_count)}
                OR e.canonical_key = 'OMOP_DEATH'
            ORDER BY train_patient_count DESC, train_count DESC, e.canonical_key ASC
            """,
        )
        if v_df.height == 0:
            raise DataError(
                f"Zero concepts met min_patient_count={cfg.min_patient_count} in train split"
            )

        vocab_rows: list[dict[str, Any]] = [
            {
                "code_id": PAD_ID,
                "canonical_key": "<PAD>",
                "omop_concept_id": 0,
                "domain_id": "Special",
                "is_numeric": False,
                "is_death": False,
                "train_count": 0,
                "train_patient_count": 0,
            },
            {
                "code_id": BOS_ID,
                "canonical_key": "<PATIENT>",
                "omop_concept_id": 0,
                "domain_id": "Special",
                "is_numeric": False,
                "is_death": False,
                "train_count": 0,
                "train_patient_count": 0,
            },
            {
                "code_id": UNK_ID,
                "canonical_key": "<UNK>",
                "omop_concept_id": 0,
                "domain_id": "Special",
                "is_numeric": False,
                "is_death": False,
                "train_count": 0,
                "train_patient_count": 0,
            },
        ]
        for row in v_df.iter_rows(named=True):
            key = str(row["canonical_key"])
            vocab_rows.append(
                {
                    "code_id": len(vocab_rows),
                    "canonical_key": key,
                    "omop_concept_id": int(row["omop_concept_id"] or 0),
                    "domain_id": str(row["domain_id"] or ""),
                    "is_numeric": bool(row["is_numeric"]),
                    "is_death": key == "OMOP_DEATH",
                    "train_count": int(row["train_count"]),
                    "train_patient_count": int(row["train_patient_count"]),
                }
            )
        vocab_df = pl.DataFrame(vocab_rows).cast(
            {
                "code_id": pl.Int32,
                "omop_concept_id": pl.Int64,
                "train_count": pl.Int64,
                "train_patient_count": pl.Int64,
            }
        )
        vocab_df.write_parquet(root / "vocab.parquet")

        n_train_row = con.execute(
            "SELECT COUNT(*)::BIGINT FROM _subjects WHERE split = 'train'"
        ).fetchone()
        n_train_subj = int(n_train_row[0]) if n_train_row is not None else 0
        # Optional ontology CSR from concept_ancestor (keeps vocab.parquet strictly observed)
        vocab_df, has_ontology = _export_ontology_csr(
            con,
            schema,
            q_schema,
            vocab_df,
            root,
            min_patient_count=cfg.min_patient_count,
            n_train_subjects=n_train_subj,
        )
        vocab_size = vocab_df.height
        death_ids = [
            int(r["code_id"])
            for r in vocab_df.filter(pl.col("is_death")).iter_rows(named=True)
            if int(r["code_id"]) >= 3
        ]

        # Unit vocabulary strictly on train split
        u_vals = con.execute(
            """
            SELECT DISTINCT e.unit_str
            FROM _all_events e
            INNER JOIN _subjects s ON e.subject_id = s.subject_id AND s.split = 'train'
            WHERE e.unit_str IS NOT NULL AND e.unit_str <> ''
            ORDER BY e.unit_str
            """
        ).fetchall()
        if len(u_vals) >= 32766:
            raise DataError(
                f"Unit vocabulary exceeds Int16 capacity (32765): found {len(u_vals)} unique units"
            )
        # 0 = "" (unitless), 1 = "<UNK_UNIT>" (unseen non-empty units in tuning/held_out),
        # >=2 = observed non-empty train units (prevents unseen units colliding with unit_id=0).
        unit_rows = [
            {"unit_id": 0, "unit_concept_id": 0, "unit_str": ""},
            {"unit_id": 1, "unit_concept_id": 0, "unit_str": "<UNK_UNIT>"},
        ]
        for (us,) in u_vals:
            u_s = str(us)
            if u_s == "<UNK_UNIT>":
                continue
            ucid = int(u_s.split(":", 1)[1]) if u_s.startswith("UNIT:") and u_s[5:].isdigit() else 0
            unit_rows.append({"unit_id": len(unit_rows), "unit_concept_id": ucid, "unit_str": u_s})
        unit_df = pl.DataFrame(unit_rows).cast({"unit_id": pl.Int16, "unit_concept_id": pl.Int64})
        unit_df.write_parquet(root / "unit_vocab.parquet")

        con.register("_vocab_map", vocab_df.select(["canonical_key", "code_id"]).to_arrow())
        con.register("_unit_map", unit_df.select(["unit_str", "unit_id"]).to_arrow())

        # Structured visit_occurrence table detection strictly on TRAIN split (zero split leakage)
        v_cols = _table_columns(con, schema, "visit_occurrence")
        has_visits = {"person_id", "visit_occurrence_id", "visit_concept_id"}.issubset(v_cols) and (
            "visit_start_date" in v_cols or "visit_start_datetime" in v_cols
        )
        if has_visits:
            vt_rows = con.execute(
                f"""
                SELECT DISTINCT CAST(v.visit_concept_id AS BIGINT) AS vcid
                FROM {q_schema}."visit_occurrence" v
                INNER JOIN _subjects s
                    ON CAST(v.person_id AS BIGINT) = s.subject_id AND s.split = 'train'
                WHERE v.visit_concept_id IS NOT NULL AND TRY_CAST(v.visit_concept_id AS BIGINT) > 0
                ORDER BY 1
                """
            ).fetchall()
            # Canonical fixed OMOP visit concept slots so cross-site CEHR-GPT [VISIT_TYPE] tokens
            # stay invariant across hospitals regardless of which visit types exist at each site.
            canonical_visits: tuple[tuple[int, int], ...] = (
                (0, 0),
                (1, 9201),  # Inpatient Visit
                (2, 9202),  # Outpatient Visit
                (3, 9203),  # Emergency Room Visit
                (4, 262),  # Emergency Room and Inpatient Visit
                (5, 581477),  # Office Visit
                (6, 32037),  # Intensive Care
                (7, 42898160),  # Non-hospital institution Visit
                (8, 581476),  # Home Visit
            )
            canonical_cids = {vc for _, vc in canonical_visits}
            vt_tbl_rows = [
                {"visit_type_id": vtid, "visit_concept_id": vcid} for vtid, vcid in canonical_visits
            ]
            next_vtid = len(vt_tbl_rows)
            for (vcid,) in vt_rows:
                ivc = int(vcid)
                if ivc in canonical_cids:
                    continue
                if next_vtid >= 32767:
                    raise DataError(
                        "visit_type_vocab exceeds Int16 capacity (32766 distinct visit concepts)"
                    )
                vt_tbl_rows.append({"visit_type_id": next_vtid, "visit_concept_id": ivc})
                next_vtid += 1
            vt_df = pl.DataFrame(vt_tbl_rows).cast(
                {"visit_type_id": pl.Int16, "visit_concept_id": pl.Int64}
            )
            vt_df.write_parquet(root / "visit_type_vocab.parquet")
            con.register("_vtype_map", vt_df.to_arrow())

        # Train-only exact per-(code_id, unit_id) robust quantiles inside DuckDB (deterministic;
        # no mixed-unit fallback across heterogeneous units)
        q_probs = [float(p) for p in quantile_grid_probs(cfg.quantile_grid).tolist()]
        q_list_sql = "[" + ", ".join(f"{p:.6g}" for p in q_probs) + "]"
        ns_raw = _query_pl(
            con,
            f"""
            WITH tr_num AS (
                SELECT
                    v.code_id,
                    CASE
                        WHEN COALESCE(e.unit_str, '') = '' THEN CAST(0 AS SMALLINT)
                        ELSE COALESCE(u.unit_id, CAST(1 AS SMALLINT))
                    END AS unit_id,
                    e.num_val
                FROM _all_events e
                INNER JOIN _subjects s ON e.subject_id = s.subject_id AND s.split = 'train'
                INNER JOIN _vocab_map v ON e.canonical_key = v.canonical_key
                LEFT JOIN _unit_map u ON e.unit_str = u.unit_str
                WHERE v.code_id >= 3
                  AND e.num_val IS NOT NULL
                  AND isfinite(e.num_val)
                  AND TRY_CAST(e.num_val AS FLOAT) IS NOT NULL
                  AND isfinite(TRY_CAST(e.num_val AS FLOAT))
                  AND (
                      COALESCE(e.unit_str, '') = ''
                      OR COALESCE(u.unit_id, CAST(1 AS SMALLINT)) != 1
                  )
            )
            SELECT
                code_id,
                unit_id,
                COUNT(*)::BIGINT AS n,
                quantile_cont(num_val, 0.25) AS q25,
                quantile_cont(num_val, 0.50) AS median,
                quantile_cont(num_val, 0.75) AS q75,
                stddev_pop(num_val) AS sd,
                quantile_cont(num_val, {q_list_sql}) AS q_grid
            FROM tr_num
            GROUP BY code_id, unit_id
            HAVING COUNT(*) >= {int(cfg.min_numeric_count)}
            ORDER BY code_id ASC, unit_id ASC
            """,
        )

        stats_lookup: dict[tuple[int, int], tuple[float, float, np.ndarray]] = {}
        ns_rows: list[dict[str, Any]] = []
        for row in ns_raw.iter_rows(named=True):
            key_cu = (int(row["code_id"]), int(row["unit_id"]))
            med = float(row["median"])
            iqr = float(row["q75"] - row["q25"])
            if not math.isfinite(iqr) or iqr < 1e-6:
                sd = float(row["sd"] or 0.0)
                iqr = sd * 1.349 if (math.isfinite(sd) and sd > 1e-6) else 1.0
            grid = np.asarray(row["q_grid"], dtype=np.float64)
            stats_lookup[key_cu] = (med, iqr, grid)
            ns_rows.append(
                {
                    "code_id": key_cu[0],
                    "unit_id": key_cu[1],
                    "n": int(row["n"]),
                    "median": med,
                    "iqr": iqr,
                    "q_grid": [float(x) for x in grid.tolist()],
                }
            )
        if ns_rows:
            nstats_df = pl.DataFrame(ns_rows).cast({"code_id": pl.Int32, "unit_id": pl.Int16})
        else:
            nstats_df = pl.DataFrame(
                schema={
                    "code_id": pl.Int32,
                    "unit_id": pl.Int16,
                    "n": pl.Int64,
                    "median": pl.Float64,
                    "iqr": pl.Float64,
                    "q_grid": pl.List(pl.Float64),
                }
            )
        nstats_df.write_parquet(root / "numeric_stats.parquet")

        # 4. Stream one split at a time into flat zero-copy .npy shards via subject-chunked memmap
        split_counts: dict[str, dict[str, int]] = {}
        for split_name in ("train", "tuning", "held_out"):
            subj_df = _query_pl(
                con,
                """
                SELECT subject_id, birth_sec, sex, race, ethnicity, site_id, obs_end_sec, death_sec
                FROM _subjects
                WHERE split = ?
                ORDER BY subject_id
                """,
                [split_name],
            )
            if subj_df.height == 0:
                continue

            sp_dir = root / split_name
            sp_dir.mkdir(parents=True, exist_ok=True)
            sids = subj_df["subject_id"].to_numpy().astype(np.int64, copy=False)
            n_subj = int(sids.size)
            birth_sec = subj_df["birth_sec"].to_numpy().astype(np.int64, copy=False)
            obs_end = subj_df["obs_end_sec"].to_numpy().astype(np.int64, copy=False).copy()
            death_sec = subj_df["death_sec"].to_numpy().astype(np.int64, copy=False).copy()
            static_cat = np.stack(
                [
                    subj_df["sex"].to_numpy().astype(np.int16, copy=False),
                    subj_df["race"].to_numpy().astype(np.int16, copy=False),
                    subj_df["ethnicity"].to_numpy().astype(np.int16, copy=False),
                    subj_df["site_id"].to_numpy().astype(np.int16, copy=False),
                ],
                axis=1,
            )

            # Materialize per-subject observation_period CSR spans (prevents multi-OP immortal time)
            if has_op_spans:
                op_np = con.execute(
                    f"""
                    SELECT
                        CAST(op.person_id AS BIGINT) AS subject_id,
                        CAST(
                            FLOOR(EPOCH(TRY_CAST(op.observation_period_start_date AS TIMESTAMP)))
                            AS BIGINT
                        ) AS st_sec,
                        GREATEST(
                            CAST(
                                FLOOR(
                                    EPOCH(TRY_CAST(op.observation_period_start_date AS TIMESTAMP))
                                ) AS BIGINT
                            ),
                            CAST(
                                FLOOR(
                                    EPOCH(TRY_CAST(op.observation_period_end_date AS TIMESTAMP))
                                ) AS BIGINT
                            ) + 86399
                        ) AS ed_sec
                    FROM {q_schema}."observation_period" op
                    INNER JOIN _subjects s
                        ON CAST(op.person_id AS BIGINT) = s.subject_id AND s.split = ?
                    WHERE TRY_CAST(op.observation_period_start_date AS TIMESTAMP) IS NOT NULL
                      AND TRY_CAST(op.observation_period_end_date AS TIMESTAMP) IS NOT NULL
                    ORDER BY subject_id, st_sec, ed_sec
                    """,
                    [split_name],
                ).fetchnumpy()
                op_sids = np.asarray(op_np["subject_id"], dtype=np.int64)
                op_offs = np.zeros(n_subj + 1, dtype=np.int64)
                if op_sids.size > 0 and n_subj > 0:
                    op_sidx = np.searchsorted(sids, op_sids)
                    op_offs[1:] = np.cumsum(np.bincount(op_sidx, minlength=n_subj), dtype=np.int64)
                op_spans = np.stack(
                    [
                        np.asarray(op_np["st_sec"], dtype=np.int64),
                        np.asarray(op_np["ed_sec"], dtype=np.int64),
                    ],
                    axis=1,
                )
                np.save(sp_dir / "obs_period_offsets.npy", op_offs)
                np.save(sp_dir / "obs_period_spans_sec.npy", op_spans)

            # Materialize deduplicated structured visits for this split if visit_occurrence exists
            if has_visits:
                vs_e = (
                    "COALESCE(TRY_CAST(v.visit_start_datetime AS TIMESTAMP), "
                    "TRY_CAST(v.visit_start_date AS TIMESTAMP))"
                    if ("visit_start_datetime" in v_cols and "visit_start_date" in v_cols)
                    else (
                        "TRY_CAST(v.visit_start_datetime AS TIMESTAMP)"
                        if "visit_start_datetime" in v_cols
                        else "TRY_CAST(v.visit_start_date AS TIMESTAMP)"
                    )
                )
                if "visit_end_datetime" in v_cols and "visit_end_date" in v_cols:
                    ve_sec_e = (
                        "COALESCE("
                        "CAST(FLOOR(EPOCH(TRY_CAST(v.visit_end_datetime AS TIMESTAMP))) "
                        "AS BIGINT), "
                        "CAST(FLOOR(EPOCH(TRY_CAST(v.visit_end_date AS TIMESTAMP))) "
                        "AS BIGINT) + 86399, "
                        f"CAST(FLOOR(EPOCH({vs_e})) AS BIGINT))"
                    )
                elif "visit_end_datetime" in v_cols:
                    ve_sec_e = (
                        "COALESCE("
                        "CAST(FLOOR(EPOCH(TRY_CAST(v.visit_end_datetime AS TIMESTAMP))) "
                        "AS BIGINT), "
                        f"CAST(FLOOR(EPOCH({vs_e})) AS BIGINT))"
                    )
                elif "visit_end_date" in v_cols:
                    ve_sec_e = (
                        "COALESCE("
                        "CAST(FLOOR(EPOCH(TRY_CAST(v.visit_end_date AS TIMESTAMP))) "
                        "AS BIGINT) + 86399, "
                        f"CAST(FLOOR(EPOCH({vs_e})) AS BIGINT))"
                    )
                else:
                    ve_sec_e = f"CAST(FLOOR(EPOCH({vs_e})) AS BIGINT)"

                con.execute(
                    f"""
                    CREATE OR REPLACE TEMP TABLE _sp_visits AS
                    WITH dedup AS (
                        SELECT
                            CAST(v.person_id AS BIGINT) AS subject_id,
                            CAST(v.visit_occurrence_id AS BIGINT) AS visit_occurrence_id,
                            COALESCE(vm.visit_type_id, CAST(0 AS SMALLINT)) AS visit_type_id,
                            CAST(FLOOR(EPOCH({vs_e})) AS BIGINT) AS start_sec,
                            {ve_sec_e} AS end_sec
                        FROM {q_schema}."visit_occurrence" v
                        INNER JOIN _subjects s
                            ON CAST(v.person_id AS BIGINT) = s.subject_id AND s.split = ?
                        LEFT JOIN _vtype_map vm
                            ON CAST(v.visit_concept_id AS BIGINT) = vm.visit_concept_id
                        WHERE {vs_e} IS NOT NULL AND v.visit_occurrence_id IS NOT NULL
                        QUALIFY ROW_NUMBER() OVER (
                            PARTITION BY CAST(v.person_id AS BIGINT),
                                         CAST(v.visit_occurrence_id AS BIGINT)
                            ORDER BY CAST(FLOOR(EPOCH({vs_e})) AS BIGINT)
                        ) = 1
                    )
                    SELECT
                        subject_id,
                        visit_occurrence_id,
                        CAST(
                            ROW_NUMBER() OVER (
                                PARTITION BY subject_id
                                ORDER BY start_sec, visit_occurrence_id
                            ) - 1 AS INTEGER
                        ) AS local_visit_id,
                        visit_type_id,
                        start_sec,
                        GREATEST(start_sec, end_sec) AS end_sec
                    FROM dedup
                    ORDER BY subject_id, local_visit_id
                    """,
                    [split_name],
                )
                v_np = con.execute(
                    "SELECT subject_id, visit_type_id, start_sec, end_sec "
                    "FROM _sp_visits ORDER BY subject_id, local_visit_id"
                ).fetchnumpy()
                v_sids = np.asarray(v_np["subject_id"], dtype=np.int64)
                v_offs = np.zeros(n_subj + 1, dtype=np.int64)
                if v_sids.size > 0 and n_subj > 0:
                    vs_idx = np.searchsorted(sids, v_sids)
                    v_offs[1:] = np.cumsum(np.bincount(vs_idx, minlength=n_subj), dtype=np.int64)
                v_types = np.asarray(v_np["visit_type_id"], dtype=np.int16)
                v_spans = np.stack(
                    [
                        np.asarray(v_np["start_sec"], dtype=np.int64),
                        np.asarray(v_np["end_sec"], dtype=np.int64),
                    ],
                    axis=1,
                )
                np.save(sp_dir / "visit_offsets.npy", v_offs)
                np.save(sp_dir / "visit_type.npy", v_types)
                np.save(sp_dir / "visit_span_sec.npy", v_spans)
                vis_join_sql = (
                    "LEFT JOIN _sp_visits sv "
                    "ON e.subject_id = sv.subject_id "
                    "AND e.visit_occurrence_id = sv.visit_occurrence_id"
                )
                vis_col_sql = "COALESCE(sv.local_visit_id, CAST(-1 AS INTEGER)) AS local_visit_id"
            else:
                vis_join_sql = ""
                vis_col_sql = "CAST(-1 AS INTEGER) AS local_visit_id"

            # Pre-count exact events per split so we can stream-write into zero-copy memmaps.
            # Use fetchall() so DuckDB 2.x fully drains the DB-API cursor before con.sql().
            cnt_rows = con.execute(
                """
                SELECT COUNT(*)::BIGINT
                FROM _all_events e
                INNER JOIN _subjects s ON e.subject_id = s.subject_id AND s.split = ?
                """,
                [split_name],
            ).fetchall()
            tot_ev = int(cnt_rows[0][0]) if cnt_rows else 0

            subj_counts = np.zeros(n_subj, dtype=np.int64)
            write_pos = 0
            if tot_ev == 0:
                np.save(sp_dir / "codes.npy", np.zeros(0, dtype=np.int32))
                np.save(sp_dir / "times_sec.npy", np.zeros(0, dtype=np.int64))
                np.save(sp_dir / "time_prec.npy", np.zeros(0, dtype=np.uint8))
                np.save(sp_dir / "unit_id.npy", np.zeros(0, dtype=np.int16))
                np.save(sp_dir / "num_val.npy", np.zeros(0, dtype=np.float32))
                np.save(sp_dir / "num_z.npy", np.zeros(0, dtype=np.float32))
                np.save(sp_dir / "num_q.npy", np.zeros(0, dtype=np.float32))
                if has_visits:
                    np.save(sp_dir / "visit_id.npy", np.zeros(0, dtype=np.int32))
            else:
                mm_codes = open_memmap(
                    sp_dir / "codes.npy", mode="w+", dtype=np.int32, shape=(tot_ev,)
                )
                mm_times = open_memmap(
                    sp_dir / "times_sec.npy", mode="w+", dtype=np.int64, shape=(tot_ev,)
                )
                mm_prec = open_memmap(
                    sp_dir / "time_prec.npy", mode="w+", dtype=np.uint8, shape=(tot_ev,)
                )
                mm_units = open_memmap(
                    sp_dir / "unit_id.npy", mode="w+", dtype=np.int16, shape=(tot_ev,)
                )
                mm_vals = open_memmap(
                    sp_dir / "num_val.npy", mode="w+", dtype=np.float32, shape=(tot_ev,)
                )
                mm_z = open_memmap(
                    sp_dir / "num_z.npy", mode="w+", dtype=np.float32, shape=(tot_ev,)
                )
                mm_q = open_memmap(
                    sp_dir / "num_q.npy", mode="w+", dtype=np.float32, shape=(tot_ev,)
                )
                mm_vid = (
                    open_memmap(sp_dir / "visit_id.npy", mode="w+", dtype=np.int32, shape=(tot_ev,))
                    if has_visits
                    else None
                )

                # Single-pass streaming Arrow record batches keep Python RAM <300 MB at 10M+
                # patients while scanning each OMOP table only ONCE per split (no 35x rescans).
                reader = con.sql(
                    f"""
                    SELECT
                        e.subject_id,
                        COALESCE(v.code_id, CAST({UNK_ID} AS INTEGER)) AS code_id,
                        e.time_sec,
                        e.time_prec,
                        CASE
                            WHEN COALESCE(e.unit_str, '') = '' THEN CAST(0 AS SMALLINT)
                            ELSE COALESCE(u.unit_id, CAST(1 AS SMALLINT))
                        END AS unit_id,
                        TRY_CAST(e.num_val AS FLOAT) AS num_val,
                        {vis_col_sql}
                    FROM _all_events e
                    INNER JOIN _subjects s
                        ON e.subject_id = s.subject_id
                       AND s.split = ?
                    LEFT JOIN _vocab_map v ON e.canonical_key = v.canonical_key
                    LEFT JOIN _unit_map u ON e.unit_str = u.unit_str
                    {vis_join_sql}
                    ORDER BY e.subject_id, e.time_sec, code_id
                    """,
                    params=[split_name],
                ).to_arrow_reader(1_000_000)

                for rb in reader:
                    n_ch = int(rb.num_rows)
                    if n_ch == 0:
                        continue
                    end_pos = write_pos + n_ch
                    if end_pos > tot_ev:
                        raise DataError(
                            f"Split {split_name!r} Arrow stream exceeded pre-counted events "
                            f"({end_pos} > {tot_ev})"
                        )
                    ev_sids = (
                        rb.column(0).to_numpy(zero_copy_only=False).astype(np.int64, copy=False)
                    )
                    ev_codes = (
                        rb.column(1).to_numpy(zero_copy_only=False).astype(np.int32, copy=False)
                    )
                    ev_times = (
                        rb.column(2).to_numpy(zero_copy_only=False).astype(np.int64, copy=False)
                    )
                    ev_prec = (
                        rb.column(3).to_numpy(zero_copy_only=False).astype(np.uint8, copy=False)
                    )
                    ev_units = (
                        rb.column(4).to_numpy(zero_copy_only=False).astype(np.int16, copy=False)
                    )
                    ev_vals = (
                        rb.column(5).to_numpy(zero_copy_only=False).astype(np.float32, copy=False)
                    )
                    num_z, num_q = _apply_numeric_stats(
                        ev_codes, ev_units, ev_vals, stats_lookup, z_clip=cfg.z_clip
                    )

                    mm_codes[write_pos:end_pos] = ev_codes
                    mm_times[write_pos:end_pos] = ev_times
                    mm_prec[write_pos:end_pos] = ev_prec
                    mm_units[write_pos:end_pos] = ev_units
                    mm_vals[write_pos:end_pos] = ev_vals
                    mm_z[write_pos:end_pos] = num_z
                    mm_q[write_pos:end_pos] = num_q
                    if mm_vid is not None:
                        ev_vid = (
                            rb.column(6).to_numpy(zero_copy_only=False).astype(np.int32, copy=False)
                        )
                        mm_vid[write_pos:end_pos] = ev_vid

                    local_idx = np.searchsorted(sids, ev_sids)
                    subj_counts += np.bincount(local_idx, minlength=n_subj)
                    write_pos = end_pos

                if write_pos != tot_ev:
                    raise DataError(
                        f"Split {split_name!r} Arrow stream wrote {write_pos} events, "
                        f"expected {tot_ev}"
                    )
                for mm in (mm_codes, mm_times, mm_prec, mm_units, mm_vals, mm_z, mm_q):
                    mm.flush()
                if mm_vid is not None:
                    mm_vid.flush()

            offsets = np.zeros(n_subj + 1, dtype=np.int64)
            offsets[1:] = np.cumsum(subj_counts, dtype=np.int64)

            np.save(sp_dir / "subject_ids.npy", sids)
            np.save(sp_dir / "offsets.npy", offsets)
            np.save(sp_dir / "birth_sec.npy", birth_sec)
            np.save(sp_dir / "static_cat.npy", static_cat)
            np.save(sp_dir / "obs_end_sec.npy", obs_end)
            np.save(sp_dir / "death_sec.npy", death_sec)

            split_counts[split_name] = {"n_subjects": n_subj, "n_events": int(write_pos)}

        if race_map or eth_map or site_map:
            (root / "static_vocab.json").write_text(
                json.dumps(
                    {
                        "race": {str(k): v for k, v in race_map.items()},
                        "ethnicity": {str(k): v for k, v in eth_map.items()},
                        "site": {str(k): v for k, v in site_map.items()},
                    },
                    indent=2,
                    sort_keys=True,
                )
            )

        manifest = build_provenance(
            kind="timeline_store",
            schema_version=STORE_SCHEMA_VERSION,
            extra={
                "source": source_kind,
                "cdm_schema": schema,
                "tables_used": tables_used,
                "vocab_size": int(vocab_size),
                "n_units": int(unit_df.height),
                "has_visits": bool(has_visits),
                "has_obs_periods": bool(has_op_spans),
                "has_ontology": bool(has_ontology),
                "shift_billing_to_visit_end": bool(eff_shift_billing),
                "death_ids": death_ids,
                "splits": split_counts,
            },
        )
        (root / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True))
    finally:
        if owns_con:
            con.close()

    return {
        sp: TimelineStore(root, sp)  # type: ignore[misc]
        for sp in ("train", "tuning", "held_out")
        if sp in split_counts
    }


# Backward-compatible alias
ingest_omop_duckdb = ingest_omop
