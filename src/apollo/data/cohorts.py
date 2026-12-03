"""Unified binary and competing-risk downstream TaskCohort loaders (MEDS, OMOP, Circepy)."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import polars as pl
from numpy.typing import NDArray

from apollo.core.errors import DataError, MissingDependencyError, SpecError
from apollo.core.specs import SEC_PER_MIN, SEC_PER_YEAR, SplitName, TaskType
from apollo.data._sql import quote_ident, quote_qualified_ident, split_catalog_schema, sql_str
from apollo.data.store import TimelineStore


@dataclass
class SplitCohort:
    """Subject-aligned downstream cohort rows for a single split (train, tuning, or held_out)."""

    split: SplitName
    task_type: TaskType
    df: pl.DataFrame
    subj_idx: NDArray[np.int64]
    end_pos: NDArray[np.int64]
    pred_sec: NDArray[np.int64]
    pred_gap_min: NDArray[np.float32]
    pred_age_yrs: NDArray[np.float32]
    labels: NDArray[np.int8]
    event_time_days: NDArray[np.float64]
    event_type: NDArray[np.int8]
    exact_lens: NDArray[np.int64]

    def __len__(self) -> int:
        return int(self.subj_idx.size)


@dataclass
class TaskCohort:
    """Three-split downstream task container supporting both binary and competing-risk survival."""

    name: str
    task_type: TaskType
    splits: dict[SplitName, SplitCohort]

    def __getitem__(self, split: SplitName) -> SplitCohort:
        return self.splits[split]

    @classmethod
    def from_meds(
        cls,
        labels_dir: Path | str,
        stores: dict[SplitName, TimelineStore],
        *,
        task_type: TaskType = "binary",
        followup_parquet: Path | str | None = None,
        max_seq_len: int = 4096,
        limit_rows: int = 0,
        name: str | None = None,
    ) -> TaskCohort:
        """Load split-aligned MEDS label parquets (plus optional competing-risk followup join)."""
        return load_task_cohort_from_meds(
            labels_dir=labels_dir,
            stores=stores,
            task_type=task_type,
            followup_parquet=followup_parquet,
            max_seq_len=max_seq_len,
            limit_rows=limit_rows,
            name=name,
        )

    @classmethod
    def from_omop_table(
        cls,
        db: Path | str | duckdb.DuckDBPyConnection,
        stores: dict[SplitName, TimelineStore],
        *,
        target_cohort_id: int,
        outcome_cohort_id: int,
        cohort_table: str = "cohort",
        cohort_schema: str = "main",
        cdm_schema: str = "main",
        tar_start_days: int = 1,
        tar_end_days: int = 365,
        remove_prior_outcome: bool = True,
        require_time_at_risk: bool = True,
        min_time_at_risk: int | None = None,
        task_type: TaskType = "competing_risk",
        max_seq_len: int = 4096,
        limit_rows: int = 0,
        name: str | None = None,
    ) -> TaskCohort:
        """Build a split-aligned TaskCohort directly from an OMOP cohort table + CDM censoring."""
        return load_task_cohort_from_omop(
            db=db,
            stores=stores,
            target_cohort_id=target_cohort_id,
            outcome_cohort_id=outcome_cohort_id,
            cohort_table=cohort_table,
            cohort_schema=cohort_schema,
            cdm_schema=cdm_schema,
            tar_start_days=tar_start_days,
            tar_end_days=tar_end_days,
            remove_prior_outcome=remove_prior_outcome,
            require_time_at_risk=require_time_at_risk,
            min_time_at_risk=min_time_at_risk,
            task_type=task_type,
            max_seq_len=max_seq_len,
            limit_rows=limit_rows,
            name=name,
        )

    @classmethod
    def from_circepy(
        cls,
        db: Path | str | duckdb.DuckDBPyConnection,
        stores: dict[SplitName, TimelineStore],
        *,
        target_json: Path | str | dict[str, Any],
        outcome_json: Path | str | dict[str, Any],
        cdm_schema: str = "main",
        tar_start_days: int = 1,
        tar_end_days: int = 365,
        remove_prior_outcome: bool = True,
        require_time_at_risk: bool = True,
        min_time_at_risk: int | None = None,
        task_type: TaskType = "competing_risk",
        max_seq_len: int = 4096,
        limit_rows: int = 0,
        name: str | None = None,
    ) -> TaskCohort:
        """Generate target & outcome cohorts via ``ohdsi-circepy`` and return a TaskCohort."""
        return load_task_cohort_from_circepy(
            db=db,
            stores=stores,
            target_json=target_json,
            outcome_json=outcome_json,
            cdm_schema=cdm_schema,
            tar_start_days=tar_start_days,
            tar_end_days=tar_end_days,
            remove_prior_outcome=remove_prior_outcome,
            require_time_at_risk=require_time_at_risk,
            min_time_at_risk=min_time_at_risk,
            task_type=task_type,
            max_seq_len=max_seq_len,
            limit_rows=limit_rows,
            name=name,
        )


def _read_split_labels(labels_dir: Path, split: SplitName) -> pl.DataFrame:
    cands = [
        labels_dir / f"{split}.parquet",
        labels_dir / f"{split}_labels.parquet",
    ]
    for fp in cands:
        if fp.exists():
            return pl.read_parquet(fp)
    sub = labels_dir / split
    if sub.is_dir():
        files = sorted(sub.glob("*.parquet"))
        if files:
            return pl.concat([pl.read_parquet(p) for p in files], how="diagonal_relaxed")
    all_parq = sorted(labels_dir.glob("*.parquet"))
    if all_parq:
        return pl.concat([pl.read_parquet(p) for p in all_parq], how="diagonal_relaxed")
    raise DataError(f"No label parquet found for split {split!r} in {labels_dir}")


def _extract_pred_sec(df: pl.DataFrame) -> NDArray[np.int64]:
    col = "prediction_time" if "prediction_time" in df.columns else "index_time"
    if col not in df.columns:
        raise DataError(f"Label table missing 'prediction_time' (columns={df.columns})")
    dt = df.schema[col]
    if isinstance(dt, pl.Datetime):
        return df[col].dt.epoch(time_unit="s").cast(pl.Int64).to_numpy()
    if dt == pl.Date:
        return df[col].cast(pl.Datetime("us")).dt.epoch(time_unit="s").cast(pl.Int64).to_numpy()
    return df[col].cast(pl.Int64).to_numpy()


def _normalize_pred_time(df: pl.DataFrame, col: str) -> pl.DataFrame:
    """Normalize prediction_time to UTC timezone-naive Datetime('us') for exact followup joins."""
    dt = df.schema[col]
    if isinstance(dt, pl.Datetime):
        expr = pl.col(col)
        if dt.time_zone is not None:
            expr = expr.dt.convert_time_zone("UTC").dt.replace_time_zone(None)
        return df.with_columns(expr.cast(pl.Datetime("us")).alias(col))
    if dt == pl.Date:
        return df.with_columns(pl.col(col).cast(pl.Datetime("us")).alias(col))
    return df


def _align_dataframe_to_store(
    *,
    df: pl.DataFrame,
    store: TimelineStore,
    split: SplitName,
    task_type: TaskType,
    max_seq_len: int,
    limit_rows: int,
    strict_before_index: bool = False,
) -> SplitCohort:
    """Align a Polars label DataFrame causally to a single split's TimelineStore."""
    sid_set = pl.DataFrame({"subject_id": store.subject_ids.astype(np.int64)})
    aligned = df.with_columns(pl.col("subject_id").cast(pl.Int64)).join(
        sid_set, on="subject_id", how="semi"
    )
    if limit_rows > 0 and aligned.height > limit_rows:
        aligned = aligned.head(limit_rows)
    if aligned.height == 0:
        raise DataError(f"Zero matching subjects for split {split!r}")

    sids = aligned["subject_id"].to_numpy().astype(np.int64)
    pred_sec = _extract_pred_sec(aligned)
    n = int(sids.size)
    subj_idx = store.lookup_subject_indices(sids)
    end_pos = np.empty(n, dtype=np.int64)
    pred_gap_min = np.zeros(n, dtype=np.float32)
    pred_age_yrs = np.zeros(n, dtype=np.float32)
    exact_lens = np.empty(n, dtype=np.int64)
    search_side = "left" if strict_before_index else "right"

    for i in range(n):
        si = int(subj_idx[i])
        o0 = int(store.offsets[si])
        o1 = int(store.offsets[si + 1])
        p_sec = int(pred_sec[i])
        ts = store.times_sec[o0:o1]
        ep = int(np.searchsorted(ts, p_sec, side=search_side))
        end_pos[i] = ep
        exact_lens[i] = min(max_seq_len, ep + 1)
        if ep > 0:
            last_t = int(ts[ep - 1])
            pred_gap_min[i] = max(0.0, float(p_sec - last_t) / SEC_PER_MIN)
        b_sec = int(store.birth_sec[si])
        pred_age_yrs[i] = float(np.clip((float(p_sec) - float(b_sec)) / SEC_PER_YEAR, 0.0, 120.0))

    if task_type == "binary":
        y_col = "boolean_value" if "boolean_value" in aligned.columns else "label"
        if y_col not in aligned.columns:
            raise DataError(f"Binary labels missing 'boolean_value' (cols={aligned.columns})")
        if aligned[y_col].null_count() > 0:
            raise DataError(
                f"Binary labels column {y_col!r} in split {split!r} contains "
                f"{aligned[y_col].null_count()} null values"
            )
        labels = aligned[y_col].cast(pl.Int8).to_numpy()
        ev_t = np.zeros(n, dtype=np.float64)
        ev_e = labels.copy()
    else:
        t_col = next(
            (
                c
                for c in ("event_time_days", "time_to_event_days", "survival_time_days")
                if c in aligned.columns
            ),
            None,
        )
        e_col = next(
            (c for c in ("event_type", "event_cause", "status") if c in aligned.columns),
            None,
        )
        if t_col is None or e_col is None:
            raise DataError(
                f"Competing-risk labels need event_time_days & event_type (cols={aligned.columns})"
            )
        if aligned[t_col].null_count() > 0 or aligned[e_col].null_count() > 0:
            raise DataError(
                f"Competing-risk labels in split {split!r} contain null values "
                f"({t_col}={aligned[t_col].null_count()}, {e_col}={aligned[e_col].null_count()})"
            )
        ev_t = aligned[t_col].cast(pl.Float64).to_numpy()
        ev_e = aligned[e_col].cast(pl.Int8).to_numpy()
        labels = (ev_e == 1).astype(np.int8)

    return SplitCohort(
        split=split,
        task_type=task_type,
        df=aligned,
        subj_idx=subj_idx,
        end_pos=end_pos,
        pred_sec=pred_sec,
        pred_gap_min=pred_gap_min,
        pred_age_yrs=pred_age_yrs,
        labels=labels,
        event_time_days=ev_t,
        event_type=ev_e,
        exact_lens=exact_lens,
    )


def load_task_cohort_from_meds(
    *,
    labels_dir: Path | str,
    stores: dict[SplitName, TimelineStore],
    task_type: TaskType = "binary",
    followup_parquet: Path | str | None = None,
    max_seq_len: int = 4096,
    limit_rows: int = 0,
    name: str | None = None,
) -> TaskCohort:
    """Align MEDS binary or competing-risk label parquets against split TimelineStores."""
    ldir = Path(labels_dir)
    task_name = name or ldir.name
    splits: dict[SplitName, SplitCohort] = {}

    fu_df: pl.DataFrame | None = None
    if followup_parquet is not None:
        fu_raw = pl.read_parquet(followup_parquet)
        fu_pcol = "prediction_time" if "prediction_time" in fu_raw.columns else "index_time"
        fu_norm = _normalize_pred_time(fu_raw, fu_pcol)
        fu_df = fu_norm.select(
            pl.col("subject_id").cast(pl.Int64),
            pl.col(fu_pcol).alias("prediction_time"),
            pl.col("event_time_days").cast(pl.Float64),
            pl.col("event_type").cast(pl.Int8),
        ).unique(["subject_id", "prediction_time"])

    for sp in ("train", "tuning", "held_out"):
        if sp not in stores:
            continue
        raw = _read_split_labels(ldir, sp)
        if "subject_id" not in raw.columns:
            raise DataError(f"Label parquet for {sp} missing 'subject_id'")
        df = raw
        if fu_df is not None:
            pcol = "prediction_time" if "prediction_time" in df.columns else "index_time"
            df = _normalize_pred_time(df, pcol)
            if pcol != "prediction_time":
                df = df.rename({pcol: "prediction_time"})
            df = (
                df.with_columns(pl.col("subject_id").cast(pl.Int64))
                .drop([c for c in ("event_time_days", "event_type") if c in df.columns])
                .join(fu_df, on=["subject_id", "prediction_time"], how="inner")
            )
        splits[sp] = _align_dataframe_to_store(
            df=df,
            store=stores[sp],
            split=sp,
            task_type=task_type,
            max_seq_len=max_seq_len,
            limit_rows=limit_rows,
        )

    return TaskCohort(name=task_name, task_type=task_type, splits=splits)


def _schema_tables_and_cols(
    con: duckdb.DuckDBPyConnection, schema: str
) -> tuple[set[str], dict[str, set[str]]]:
    cat, sch = split_catalog_schema(schema)
    if cat is not None:
        rows = con.execute(
            """
            SELECT lower(table_name), lower(column_name)
            FROM information_schema.columns
            WHERE lower(table_catalog) = lower(?) AND lower(table_schema) = lower(?)
            """,
            [cat, sch],
        ).fetchall()
    else:
        rows = con.execute(
            """
            SELECT lower(table_name), lower(column_name)
            FROM information_schema.columns
            WHERE lower(table_schema) = lower(?)
            """,
            [sch],
        ).fetchall()
    cols_by_tbl: dict[str, set[str]] = {}
    for tbl, col in rows:
        cols_by_tbl.setdefault(str(tbl), set()).add(str(col))
    return set(cols_by_tbl), cols_by_tbl


def load_task_cohort_from_omop(
    *,
    db: Path | str | duckdb.DuckDBPyConnection,
    stores: dict[SplitName, TimelineStore],
    target_cohort_id: int,
    outcome_cohort_id: int,
    cohort_table: str = "cohort",
    cohort_schema: str = "main",
    cdm_schema: str = "main",
    tar_start_days: int = 1,
    tar_end_days: int = 365,
    remove_prior_outcome: bool = True,
    require_time_at_risk: bool = True,
    min_time_at_risk: int | None = None,
    task_type: TaskType = "competing_risk",
    max_seq_len: int = 4096,
    limit_rows: int = 0,
    name: str | None = None,
) -> TaskCohort:
    """Compute binary & competing-risk labels directly from an OMOP cohort table in DuckDB.

    Clinical epidemiology guarantees:
      - Requires ``0 <= tar_start_days <= tar_end_days`` and ``tar_end_days > 0``.
      - Excludes subjects already dead before TAR start (``death_date < index_date + tar_start``).
      - Requires a covering ``observation_period`` (when present) and right-censors outcomes &
        deaths strictly at ``LEAST(op_end, index_date + tar_end_days)`` (never counting outcomes
        from a later disjoint observation period).
      - Uses consistent index-day cutoff semantics: for ``tar_start_days >= 1`` (index day is part
        of baseline history), sets ``prediction_time = index_date 23:59:59`` (``side="right"``);
        for ``tar_start_days == 0`` (strictly prior history only), sets ``index_date 00:00:00``
        and slices strictly ``< index_date 00:00:00`` (``side="left"``), preventing same-day
        midnight outcome/death leakage.
      - For ``task_type="binary"`` with ``require_time_at_risk=True`` (OHDSI PLP convention),
        excludes non-cases with follow-up ``< min_time_at_risk`` (default ``tar_end_days``).
    """
    if tar_start_days < 0 or tar_end_days <= 0 or tar_start_days > tar_end_days:
        raise SpecError(
            f"Invalid TAR window: tar_start_days={tar_start_days}, tar_end_days={tar_end_days} "
            "(require 0 <= tar_start_days <= tar_end_days and tar_end_days > 0)"
        )
    q_c_sch = quote_qualified_ident(cohort_schema)
    q_c_tbl = quote_ident(cohort_table)
    q_cdm_sch = quote_qualified_ident(cdm_schema)

    owns_con = not isinstance(db, duckdb.DuckDBPyConnection)
    con = duckdb.connect(str(db), read_only=True) if owns_con else db
    assert isinstance(con, duckdb.DuckDBPyConnection)
    try:
        tables, cols_by_tbl = _schema_tables_and_cols(con, cdm_schema)
        has_op = "observation_period" in tables
        has_death = "death" in tables
        dcols = cols_by_tbl.get("death", set())

        op_cte = (
            f"""
            SELECT CAST(person_id AS BIGINT) AS subject_id,
                   CAST(observation_period_start_date AS DATE) AS op_start,
                   CAST(observation_period_end_date AS DATE) AS op_end
            FROM {q_cdm_sch}."observation_period"
            WHERE observation_period_start_date IS NOT NULL
              AND observation_period_end_date IS NOT NULL
            """
            if has_op
            else "SELECT CAST(NULL AS BIGINT) AS subject_id, "
            "CAST(NULL AS DATE) AS op_start, CAST(NULL AS DATE) AS op_end WHERE FALSE"
        )
        if has_death and ("death_date" in dcols or "death_datetime" in dcols):
            if "death_date" in dcols and "death_datetime" in dcols:
                d_date_expr = (
                    "COALESCE(TRY_CAST(death_date AS DATE), TRY_CAST(death_datetime AS DATE))"
                )
            elif "death_date" in dcols:
                d_date_expr = "TRY_CAST(death_date AS DATE)"
            else:
                d_date_expr = "TRY_CAST(death_datetime AS DATE)"
            death_cte = f"""
            SELECT CAST(person_id AS BIGINT) AS subject_id,
                   MIN({d_date_expr}) AS death_date
            FROM {q_cdm_sch}."death"
            WHERE {d_date_expr} IS NOT NULL
            GROUP BY 1
            """
        else:
            death_cte = (
                "SELECT CAST(NULL AS BIGINT) AS subject_id, "
                "CAST(NULL AS DATE) AS death_date WHERE FALSE"
            )

        prior_filter = (
            """
            AND NOT EXISTS (
                SELECT 1 FROM out_c o
                WHERE o.subject_id = t.subject_id
                  AND o.outcome_date < t.index_date + CAST(? AS INTEGER)
            )
            """
            if remove_prior_outcome
            else ""
        )

        # Require a covering observation_period when the table exists, preventing fabricated
        # full follow-up for subjects outside any enrollment period.
        op_req_filter = (
            "AND op_end IS NOT NULL AND op_end >= index_date + CAST(? AS INTEGER)" if has_op else ""
        )

        # Index timestamp semantics: include full index day (23:59:59) when tar_start >= 1;
        # use 00:00:00 (with strict '<' slice) when tar_start == 0.
        pred_ts_expr = (
            "(CAST(index_date AS TIMESTAMP) + INTERVAL 86399 SECOND)"
            if tar_start_days >= 1
            else "CAST(index_date AS TIMESTAMP)"
        )

        # Binary OHDSI PLP min_time_at_risk filter (for non-cases): retain cases, competing
        # deaths during TAR (whose observation_period_end_date is often truncated at death in
        # OMOP ETLs), and administrative controls with follow-up >= eff_min_tar.
        eff_min_tar = int(min_time_at_risk) if min_time_at_risk is not None else int(tar_end_days)
        binary_tar_filter = (
            f"""
            WHERE (
                (outcome_days IS NOT NULL AND (death_days IS NULL OR outcome_days <= death_days))
                OR death_days IS NOT NULL
                OR COALESCE(op_fu_days, {int(tar_end_days)}) >= {eff_min_tar}
            )
            """
            if (task_type == "binary" and require_time_at_risk)
            else ""
        )

        sql = f"""
        WITH tgt AS (
            SELECT
                CAST(subject_id AS BIGINT) AS subject_id,
                CAST(cohort_start_date AS DATE) AS index_date
            FROM {q_c_sch}.{q_c_tbl}
            WHERE cohort_definition_id = ?
        ),
        out_c AS (
            SELECT
                CAST(subject_id AS BIGINT) AS subject_id,
                CAST(cohort_start_date AS DATE) AS outcome_date
            FROM {q_c_sch}.{q_c_tbl}
            WHERE cohort_definition_id = ?
        ),
        op AS ({op_cte}),
        dth AS ({death_cte}),
        base AS (
            SELECT
                t.subject_id,
                t.index_date,
                MAX(CASE
                    WHEN op.op_start <= t.index_date AND op.op_end >= t.index_date
                    THEN op.op_end
                END) AS op_end,
                MIN(d.death_date) AS death_date
            FROM tgt t
            LEFT JOIN op ON t.subject_id = op.subject_id
            LEFT JOIN dth d ON t.subject_id = d.subject_id
            WHERE 1=1
            {prior_filter}
            GROUP BY t.subject_id, t.index_date
        ),
        elig AS (
            SELECT
                subject_id,
                index_date,
                op_end,
                death_date,
                CASE
                    WHEN op_end IS NOT NULL THEN DATE_DIFF('day', index_date, op_end)
                    ELSE NULL
                END AS op_fu_days,
                CASE
                    WHEN op_end IS NOT NULL
                    THEN LEAST(op_end, index_date + CAST(? AS INTEGER))
                    ELSE index_date + CAST(? AS INTEGER)
                END AS cens_end_date
            FROM base
            WHERE (death_date IS NULL OR death_date >= index_date + CAST(? AS INTEGER))
            {op_req_filter}
        ),
        joined AS (
            SELECT
                e.subject_id,
                e.index_date,
                e.op_fu_days,
                MIN(CASE
                    WHEN o.outcome_date >= e.index_date + CAST(? AS INTEGER)
                     AND o.outcome_date <= e.cens_end_date
                    THEN DATE_DIFF('day', e.index_date, o.outcome_date)
                END) AS outcome_days,
                CASE
                    WHEN e.death_date IS NOT NULL
                     AND e.death_date >= e.index_date + CAST(? AS INTEGER)
                     AND e.death_date <= e.cens_end_date
                    THEN DATE_DIFF('day', e.index_date, e.death_date)
                END AS death_days
            FROM elig e
            LEFT JOIN out_c o ON e.subject_id = o.subject_id
            GROUP BY e.subject_id, e.index_date, e.op_fu_days, e.death_date, e.cens_end_date
        )
        SELECT
            subject_id,
            {pred_ts_expr} AS prediction_time,
            (outcome_days IS NOT NULL AND (death_days IS NULL OR outcome_days <= death_days))
                AS boolean_value,
            CASE
                WHEN outcome_days IS NOT NULL
                 AND (death_days IS NULL OR outcome_days <= death_days)
                    THEN CAST(
                        GREATEST(1e-4, LEAST(CAST(outcome_days AS DOUBLE), CAST(? AS DOUBLE)))
                        AS DOUBLE
                    )
                WHEN death_days IS NOT NULL
                    THEN CAST(
                        GREATEST(1e-4, LEAST(CAST(death_days AS DOUBLE), CAST(? AS DOUBLE)))
                        AS DOUBLE
                    )
                ELSE CAST(
                    GREATEST(
                        1e-4,
                        LEAST(CAST(COALESCE(op_fu_days, ?) AS DOUBLE), CAST(? AS DOUBLE))
                    ) AS DOUBLE
                )
            END AS event_time_days,
            CASE
                WHEN outcome_days IS NOT NULL
                 AND (death_days IS NULL OR outcome_days <= death_days)
                    THEN CAST(1 AS TINYINT)
                WHEN death_days IS NOT NULL
                    THEN CAST(2 AS TINYINT)
                ELSE CAST(0 AS TINYINT)
            END AS event_type
        FROM joined
        {binary_tar_filter}
        ORDER BY subject_id, prediction_time
        """
        params: list[Any] = [int(target_cohort_id), int(outcome_cohort_id)]
        if remove_prior_outcome:
            params.append(int(tar_start_days))
        params.extend([int(tar_end_days), int(tar_end_days), int(tar_start_days)])
        if has_op:
            params.append(int(tar_start_days))
        params.extend(
            [
                int(tar_start_days),
                int(tar_start_days),
                int(tar_end_days),
                int(tar_end_days),
                int(tar_end_days),
                int(tar_end_days),
            ]
        )
        all_df = pl.from_arrow(con.sql(sql, params=params).to_arrow_table())
        assert isinstance(all_df, pl.DataFrame)
    finally:
        if owns_con:
            con.close()

    splits: dict[SplitName, SplitCohort] = {}
    strict_before = tar_start_days == 0
    for sp in ("train", "tuning", "held_out"):
        if sp not in stores:
            continue
        splits[sp] = _align_dataframe_to_store(
            df=all_df,
            store=stores[sp],
            split=sp,
            task_type=task_type,
            max_seq_len=max_seq_len,
            limit_rows=limit_rows,
            strict_before_index=strict_before,
        )
    tname = name or f"omop_T{target_cohort_id}_O{outcome_cohort_id}_{tar_end_days}d"
    return TaskCohort(name=tname, task_type=task_type, splits=splits)


def _rewrite_tsql_call(
    sql: str,
    func_name: str,
    replacer: Any,  # noqa: ANN401
) -> str:
    """Balanced-parenthesis rewriter for nested T-SQL function calls (DATEADD/DATEDIFF/etc.)."""
    pat = re.compile(rf"\b{func_name}\s*\(", re.IGNORECASE)
    out_parts: list[str] = []
    pos = 0
    n = len(sql)
    while pos < n:
        m = pat.search(sql, pos)
        if m is None:
            out_parts.append(sql[pos:])
            break
        out_parts.append(sql[pos : m.start()])
        i = m.end()
        depth = 1
        in_sq = False
        args: list[str] = []
        arg_start = i
        while i < n and depth > 0:
            ch = sql[i]
            if in_sq:
                if ch == "'":
                    if i + 1 < n and sql[i + 1] == "'":
                        i += 2
                        continue
                    in_sq = False
            else:
                if ch == "'":
                    in_sq = True
                elif ch == "(":
                    depth += 1
                elif ch == ")":
                    depth -= 1
                    if depth == 0:
                        args.append(sql[arg_start:i].strip())
                        i += 1
                        break
                elif ch == "," and depth == 1:
                    args.append(sql[arg_start:i].strip())
                    arg_start = i + 1
            i += 1
        if depth == 0:
            # Recursively translate nested calls inside arguments first
            norm_args = [_rewrite_tsql_call(a, func_name, replacer) for a in args]
            out_parts.append(replacer(norm_args))
            pos = i
        else:
            out_parts.append(sql[m.start() : m.end()])
            pos = m.end()
    return "".join(out_parts)


def _split_sql_statements(sql: str) -> list[str]:
    """Split SQL script on semicolons outside single-quoted string literals."""
    stmts: list[str] = []
    cur: list[str] = []
    in_sq = False
    i = 0
    n = len(sql)
    while i < n:
        ch = sql[i]
        if in_sq:
            cur.append(ch)
            if ch == "'":
                if i + 1 < n and sql[i + 1] == "'":
                    cur.append("'")
                    i += 2
                    continue
                in_sq = False
        else:
            if ch == "'":
                in_sq = True
                cur.append(ch)
            elif ch == ";":
                stmts.append("".join(cur))
                cur = []
            else:
                cur.append(ch)
        i += 1
    if cur:
        stmts.append("".join(cur))
    return stmts


def _rewrite_select_into_stmt(stmt: str) -> str:
    """Rewrite statement-level T-SQL ``[WITH ...] SELECT ... INTO _circe_tmp_X FROM ...``."""
    stripped = stmt.lstrip()
    lead_ws = stmt[: len(stmt) - len(stripped)]
    if re.match(r"^(?:INSERT|CREATE|UPDATE|DELETE|DROP|TRUNCATE)\b", stripped, re.IGNORECASE):
        return stmt
    m = re.search(r"\bINTO\s+(_circe_tmp_[A-Za-z0-9_]+)\s+FROM\b", stripped, re.IGNORECASE)
    if m is None:
        return stmt
    tbl_name = m.group(1)
    rewritten = stripped[: m.start()] + "FROM" + stripped[m.end() :]
    return f"{lead_ws}CREATE OR REPLACE TEMP TABLE {tbl_name} AS {rewritten}"


def _translate_circe_sql_to_duckdb(sql: str) -> str:
    """Translate OHDSI Circe/SqlRender T-SQL dialect constructs into DuckDB SQL."""
    out = sql
    # 1. Rewrite T-SQL #temp_table identifiers to valid DuckDB TEMP TABLE names
    out = re.sub(r"#([A-Za-z_][A-Za-z0-9_]*)", r"_circe_tmp_\1", out)
    # 2. Rewrite CREATE TABLE _circe_tmp_... -> CREATE OR REPLACE TEMP TABLE _circe_tmp_...
    out = re.sub(
        r"\bCREATE\s+TABLE\s+(_circe_tmp_[A-Za-z0-9_]+)",
        r"CREATE OR REPLACE TEMP TABLE \1",
        out,
        flags=re.IGNORECASE,
    )
    # 3. Statement-safe rewrite of T-SQL `[WITH ...] SELECT ... INTO _circe_tmp_X FROM`
    out = ";".join(_rewrite_select_into_stmt(s) for s in _split_sql_statements(out))

    # 4. Balanced-parenthesis DATEADD(unit, n, expr) (supports d/day, m/month, y/year/yy)
    def _rep_dateadd(args: list[str]) -> str:
        if len(args) != 3:
            return f"DATEADD({', '.join(args)})"
        unit = args[0].strip().strip("'\"").lower()
        n_expr, dt_expr = args[1], args[2]
        if unit in ("d", "dd", "day", "days"):
            return f"(CAST({dt_expr} AS DATE) + CAST({n_expr} AS INTEGER))"
        if unit in ("m", "mm", "month", "months"):
            return f"(CAST({dt_expr} AS DATE) + TO_MONTHS(CAST({n_expr} AS INTEGER)))"
        if unit in ("y", "yy", "yyyy", "year", "years"):
            return f"(CAST({dt_expr} AS DATE) + TO_YEARS(CAST({n_expr} AS INTEGER)))"
        return f"DATEADD({', '.join(args)})"

    def _rep_datediff(args: list[str]) -> str:
        if len(args) != 3:
            return f"DATEDIFF({', '.join(args)})"
        unit = args[0].strip().strip("'\"").lower()
        u_map = {
            "d": "day",
            "dd": "day",
            "day": "day",
            "days": "day",
            "m": "month",
            "mm": "month",
            "month": "month",
            "y": "year",
            "yy": "year",
            "yyyy": "year",
            "year": "year",
        }
        du = u_map.get(unit, unit)
        return f"DATEDIFF('{du}', CAST({args[1]} AS DATE), CAST({args[2]} AS DATE))"

    def _rep_datefromparts(args: list[str]) -> str:
        if len(args) != 3:
            return f"DATEFROMPARTS({', '.join(args)})"
        return (
            f"MAKE_DATE(CAST({args[0]} AS INTEGER), "
            f"CAST({args[1]} AS INTEGER), CAST({args[2]} AS INTEGER))"
        )

    def _rep_isnull(args: list[str]) -> str:
        if len(args) != 2:
            return f"ISNULL({', '.join(args)})"
        return f"COALESCE({args[0]}, {args[1]})"

    out = _rewrite_tsql_call(out, "ISNULL", _rep_isnull)
    out = _rewrite_tsql_call(out, "DATEFROMPARTS", _rep_datefromparts)
    out = _rewrite_tsql_call(out, "DATEADD", _rep_dateadd)
    out = _rewrite_tsql_call(out, "DATEDIFF", _rep_datediff)
    out = re.sub(r"\bDATETIME\b", "TIMESTAMP", out, flags=re.IGNORECASE)
    return out


def load_task_cohort_from_circepy(
    *,
    db: Path | str | duckdb.DuckDBPyConnection,
    stores: dict[SplitName, TimelineStore],
    target_json: Path | str | dict[str, Any],
    outcome_json: Path | str | dict[str, Any],
    cdm_schema: str = "main",
    tar_start_days: int = 1,
    tar_end_days: int = 365,
    remove_prior_outcome: bool = True,
    require_time_at_risk: bool = True,
    min_time_at_risk: int | None = None,
    task_type: TaskType = "competing_risk",
    max_seq_len: int = 4096,
    limit_rows: int = 0,
    name: str | None = None,
) -> TaskCohort:
    """Compile ATLAS/Circe JSON cohort definitions via optional ``ohdsi-circepy`` on DuckDB.

    Always attaches file-backed DuckDB CDM paths in ``READ_ONLY`` mode inside an isolated
    in-memory DuckDB session so generated Circe SQL can never mutate production CDM tables.
    """
    # Validate cdm_schema strictly before passing to Circe SQL builder
    quote_qualified_ident(cdm_schema)

    try:
        import importlib

        circe_cd = importlib.import_module("circe.cohortdefinition")
        build_options_cls = circe_cd.BuildExpressionQueryOptions
        cohort_expr_cls = circe_cd.CohortExpression
        query_builder_cls = circe_cd.CohortExpressionQueryBuilder
    except ImportError as exc:
        raise MissingDependencyError(
            "TaskCohort.from_circepy requires optional 'ohdsi-circepy'. "
            "Install with: pip install 'ohdsi-apollo[cohorts]'."
        ) from exc

    def _load_expr(src: Path | str | dict[str, Any]) -> Any:  # noqa: ANN401
        if isinstance(src, dict):
            raw = json.dumps(src)
        elif isinstance(src, Path):
            raw = src.read_text()
        else:
            s_str = str(src)
            # Never pass large inline JSON strings to Path.exists() (triggers Linux ENAMETOOLONG)
            if not s_str.lstrip().startswith("{") and len(s_str) < 1024 and Path(s_str).exists():
                raw = Path(s_str).read_text()
            else:
                raw = s_str
        return cohort_expr_cls.model_validate_json(raw)

    owns_con = not isinstance(db, duckdb.DuckDBPyConnection)
    if owns_con:
        con = duckdb.connect(":memory:")
        con.execute(f"ATTACH {sql_str(str(db))} AS _apollo_cdm (READ_ONLY)")
        _, raw_sch = split_catalog_schema(cdm_schema)
        eff_cdm_schema = f"_apollo_cdm.{raw_sch}"
    else:
        con = db
        eff_cdm_schema = cdm_schema
    q_eff_cdm_schema = quote_qualified_ident(eff_cdm_schema)
    assert isinstance(con, duckdb.DuckDBPyConnection)
    try:
        con.execute(
            """
            CREATE OR REPLACE TEMP TABLE _apollo_circe_cohort (
                cohort_definition_id INTEGER,
                subject_id BIGINT,
                cohort_start_date DATE,
                cohort_end_date DATE
            )
            """
        )
        builder = query_builder_cls()
        for cid, src in ((1, target_json), (2, outcome_json)):
            opts = build_options_cls()
            opts.cdm_schema = q_eff_cdm_schema
            opts.vocabulary_schema = q_eff_cdm_schema
            opts.target_table = "_apollo_circe_cohort"
            opts.cohort_id = cid
            raw_sql = builder.build_expression_query(_load_expr(src), opts)
            con.execute(_translate_circe_sql_to_duckdb(str(raw_sql)))
        return load_task_cohort_from_omop(
            db=con,
            stores=stores,
            target_cohort_id=1,
            outcome_cohort_id=2,
            cohort_table="_apollo_circe_cohort",
            cohort_schema="temp",
            cdm_schema=eff_cdm_schema,
            tar_start_days=tar_start_days,
            tar_end_days=tar_end_days,
            remove_prior_outcome=remove_prior_outcome,
            require_time_at_risk=require_time_at_risk,
            min_time_at_risk=min_time_at_risk,
            task_type=task_type,
            max_seq_len=max_seq_len,
            limit_rows=limit_rows,
            name=name or "circepy_task",
        )
    finally:
        if owns_con:
            con.close()
