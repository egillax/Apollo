"""Streaming SQL-to-Parquet OMOP CDM exporter for Databricks, ADBC, and remote OHDSI databases.

Exports only the minimal OMOP CDM v5.3/v5.4/v5.5 columns required by :func:`apollo.data.ingest_omop`
(and downstream cohort/tabular tools such as ``OHDSI/prognos``), omitting wide free-text and
``*_source_value`` columns to cut warehouse egress and disk usage by 3-5x.

The output directory layout (``<out_dir>/<table>/part_00000.parquet``) is consumed directly by::

    apollo ingest-omop --db-path <out_dir> --out-dir <store_dir>
"""

from __future__ import annotations

import datetime as dt
import json
import os
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal, Protocol

import pyarrow as pa
import pyarrow.parquet as pq

from apollo.core.errors import DataError, MissingDependencyError, SpecError
from apollo.data._sql import quote_ident, quote_qualified_ident

ExportBackend = Literal["duckdb", "databricks", "postgresql", "snowflake", "adbc"]


class _DbConnection(Protocol):
    """Minimal DB-API 2.0 / ADBC / Databricks / DuckDB connection protocol."""

    def cursor(self) -> object: ...

# Minimal OMOP CDM v5.3/v5.4/v5.5 columns needed by TimelineStore v2 + Circe/prognos cohorts.
OMOP_PARQUET_COLUMNS: dict[str, tuple[str, ...]] = {
    "person": (
        "person_id",
        "gender_concept_id",
        "year_of_birth",
        "month_of_birth",
        "day_of_birth",
        "birth_datetime",
        "race_concept_id",
        "ethnicity_concept_id",
        "care_site_id",
    ),
    "observation_period": (
        "person_id",
        "observation_period_start_date",
        "observation_period_end_date",
    ),
    "death": (
        "person_id",
        "death_date",
        "death_datetime",
    ),
    "visit_occurrence": (
        "visit_occurrence_id",
        "person_id",
        "visit_concept_id",
        "visit_start_date",
        "visit_start_datetime",
        "visit_end_date",
    ),
    "condition_occurrence": (
        "person_id",
        "condition_concept_id",
        "condition_start_date",
        "condition_start_datetime",
        "condition_end_date",
        "visit_occurrence_id",
    ),
    "drug_exposure": (
        "person_id",
        "drug_concept_id",
        "drug_exposure_start_date",
        "drug_exposure_start_datetime",
        "drug_exposure_end_date",
        "visit_occurrence_id",
    ),
    "measurement": (
        "person_id",
        "measurement_concept_id",
        "measurement_date",
        "measurement_datetime",
        "value_as_number",
        "unit_concept_id",
        "value_as_concept_id",
        "range_low",
        "range_high",
        "visit_occurrence_id",
    ),
    "procedure_occurrence": (
        "person_id",
        "procedure_concept_id",
        "procedure_date",
        "procedure_datetime",
        "visit_occurrence_id",
    ),
    "observation": (
        "person_id",
        "observation_concept_id",
        "observation_date",
        "observation_datetime",
        "value_as_number",
        "unit_concept_id",
        "value_as_concept_id",
        "visit_occurrence_id",
    ),
    "device_exposure": (
        "person_id",
        "device_concept_id",
        "device_exposure_start_date",
        "device_exposure_start_datetime",
        "device_exposure_end_date",
        "visit_occurrence_id",
    ),
    "concept": (
        "concept_id",
        "concept_name",
        "domain_id",
        "vocabulary_id",
        "concept_class_id",
        "standard_concept",
        "invalid_reason",
    ),
    "concept_ancestor": (
        "ancestor_concept_id",
        "descendant_concept_id",
        "min_levels_of_separation",
        "max_levels_of_separation",
    ),
}

_VOCAB_TABLES: frozenset[str] = frozenset({"concept", "concept_ancestor"})
_PERSON_PARTITIONABLE_TABLES: frozenset[str] = frozenset(
    {
        "condition_occurrence",
        "drug_exposure",
        "measurement",
        "procedure_occurrence",
        "observation",
        "device_exposure",
        "visit_occurrence",
    }
)


def _quote_for_dialect(ident: str, *, dialect: str) -> str:
    """Quote a SQL identifier (or dotted catalog.schema) safely for the target SQL dialect."""
    if dialect == "databricks":
        parts = [p.strip() for p in ident.split(".") if p.strip()]
        if not parts:
            raise SpecError(f"Invalid SQL identifier: {ident!r}")
        for p in parts:
            if "`" in p or ";" in p or "--" in p or "\n" in p:
                raise SpecError(f"Unsafe SQL identifier component: {p!r}")
        return ".".join(f"`{p}`" for p in parts)
    return quote_qualified_ident(ident)


def _quote_col(col: str, *, dialect: str) -> str:
    if dialect == "databricks":
        if "`" in col or ";" in col or "\n" in col:
            raise SpecError(f"Unsafe column name: {col!r}")
        return f"`{col}`"
    return quote_ident(col)


def _probe_table_columns(
    con: _DbConnection,
    qualified_table: str,
) -> list[str] | None:
    """Return lowercase column names present in ``qualified_table``, or ``None`` if absent."""
    sql = f"SELECT * FROM {qualified_table} WHERE 1 = 0"
    cur: Any = con.cursor()
    try:
        cur.execute(sql)
        desc = getattr(cur, "description", None)
        if not desc:
            return None
        return [str(d[0]).lower() for d in desc]
    except Exception:
        return None
    finally:
        try:
            cur.close()
        except Exception:
            pass


def _stream_query_to_parquet(
    con: _DbConnection,
    sql: str,
    out_dir: Path,
    *,
    part_prefix: str = "part",
    batch_rows: int = 500_000,
    rows_per_file: int = 5_000_000,
    compression: str = "zstd",
) -> int:
    """Stream any Arrow-capable or DB-API cursor into zstd-compressed Parquet shard files."""
    con_any: Any = con
    out_dir.mkdir(parents=True, exist_ok=True)
    total_rows = 0
    file_idx = 0
    file_rows = 0
    writer: pq.ParquetWriter | None = None
    tmp_path: Path | None = None
    final_path: Path | None = None

    def _close_writer() -> None:
        nonlocal writer, tmp_path, final_path, file_rows
        if writer is not None:
            writer.close()
            writer = None
        if tmp_path is not None and final_path is not None and tmp_path.exists():
            tmp_path.replace(final_path)
        tmp_path = None
        final_path = None
        file_rows = 0

    def _write_table(tbl: pa.Table) -> None:
        nonlocal writer, tmp_path, final_path, file_idx, file_rows, total_rows
        if tbl.num_rows == 0:
            return
        if writer is not None and file_rows >= rows_per_file:
            _close_writer()
        if writer is None:
            final_path = out_dir / f"{part_prefix}_{file_idx:05d}.parquet"
            tmp_path = out_dir / f".{part_prefix}_{file_idx:05d}.parquet.tmp"
            writer = pq.ParquetWriter(tmp_path, tbl.schema, compression=compression)
            file_idx += 1
        writer.write_table(tbl)
        file_rows += int(tbl.num_rows)
        total_rows += int(tbl.num_rows)

    # Fast path for native DuckDB connections (zero-copy RecordBatchReader)
    if hasattr(con_any, "sql") and not hasattr(con_any, "adbc_clone"):
        try:
            rel = con_any.sql(sql)
            reader = rel.to_arrow_reader(batch_rows)
            for batch in reader:
                _write_table(pa.Table.from_batches([batch]))
            _close_writer()
            return total_rows
        except AttributeError:
            pass

    cur: Any = con_any.cursor()
    try:
        cur.execute(sql)
        if hasattr(cur, "fetch_record_batch"):
            # ADBC native Arrow RecordBatchReader
            reader = cur.fetch_record_batch()
            for batch in reader:
                _write_table(pa.Table.from_batches([batch]))
        elif hasattr(cur, "fetchmany_arrow"):
            # databricks-sql-connector Cloud Fetch Arrow streaming
            while True:
                tbl = cur.fetchmany_arrow(batch_rows)
                if tbl is None or tbl.num_rows == 0:
                    break
                _write_table(tbl)
        elif hasattr(cur, "fetch_arrow_table"):
            tbl = cur.fetch_arrow_table()
            if tbl is not None and tbl.num_rows > 0:
                _write_table(tbl)
        else:
            # Generic DB-API 2.0 fallback
            col_names = [str(d[0]).lower() for d in (cur.description or ())]
            while True:
                rows = cur.fetchmany(batch_rows)
                if not rows:
                    break
                cols_data = {
                    name: [row[i] for row in rows] for i, name in enumerate(col_names)
                }
                _write_table(pa.table(cols_data))
        _close_writer()
        return total_rows
    except Exception:
        if writer is not None:
            try:
                writer.close()
            except Exception:
                pass
        if tmp_path is not None and tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise
    finally:
        try:
            cur.close()
        except Exception:
            pass


def _query_person_id_bounds(
    con: _DbConnection, qualified_person: str
) -> tuple[int, int] | None:
    sql = (
        f"SELECT MIN(person_id), MAX(person_id) FROM {qualified_person} "
        "WHERE person_id IS NOT NULL"
    )
    cur: Any = con.cursor()
    try:
        cur.execute(sql)
        row = cur.fetchone()
        if not row or row[0] is None or row[1] is None:
            return None
        return int(row[0]), int(row[1])
    finally:
        try:
            cur.close()
        except Exception:
            pass


def open_omop_connection(
    backend: ExportBackend,
    *,
    uri: str | None = None,
    server_hostname: str | None = None,
    http_path: str | None = None,
    access_token: str | None = None,
    adbc_driver: str | None = None,
    db_path: Path | str | None = None,
) -> Any:  # noqa: ANN401
    """Open a read-only database connection for the requested OHDSI SQL backend."""
    if backend == "duckdb":
        import duckdb

        if db_path is None:
            raise SpecError("backend='duckdb' requires db_path")
        return duckdb.connect(str(db_path), read_only=True)

    if backend == "databricks":
        try:
            from databricks import sql as dbsql
        except ImportError as exc:
            raise MissingDependencyError(
                "databricks-sql-connector is required for backend='databricks'. "
                "Install with: pip install 'ohdsi-apollo[databricks]'"
            ) from exc
        host = server_hostname or os.environ.get("DATABRICKS_SERVER_HOSTNAME")
        path = http_path or os.environ.get("DATABRICKS_HTTP_PATH")
        token = access_token or os.environ.get("DATABRICKS_ACCESS_TOKEN")
        if not host or not path:
            raise SpecError(
                "Databricks export requires server_hostname & http_path "
                "(or DATABRICKS_SERVER_HOSTNAME / DATABRICKS_HTTP_PATH env vars)"
            )
        kwargs: dict[str, Any] = {
            "server_hostname": host,
            "http_path": path,
            "use_cloud_fetch": True,
        }
        if token:
            kwargs["access_token"] = token
        else:
            kwargs["auth_type"] = "databricks-oauth"
        return dbsql.connect(**kwargs)

    if backend == "postgresql":
        try:
            import adbc_driver_postgresql.dbapi as pg_dbapi
        except ImportError as exc:
            raise MissingDependencyError(
                "adbc-driver-postgresql is required for backend='postgresql'. "
                "Install with: pip install 'ohdsi-apollo[postgresql]'"
            ) from exc
        conn_uri = uri or os.environ.get("APOLLO_DB_URI")
        if not conn_uri:
            raise SpecError("backend='postgresql' requires uri (or APOLLO_DB_URI env var)")
        return pg_dbapi.connect(conn_uri)

    if backend == "snowflake":
        try:
            import adbc_driver_snowflake.dbapi as sf_dbapi
        except ImportError as exc:
            raise MissingDependencyError(
                "adbc-driver-snowflake is required for backend='snowflake'. "
                "Install with: pip install adbc-driver-snowflake"
            ) from exc
        conn_uri = uri or os.environ.get("APOLLO_DB_URI")
        if not conn_uri:
            raise SpecError("backend='snowflake' requires uri (or APOLLO_DB_URI env var)")
        return sf_dbapi.connect(conn_uri)

    if backend == "adbc":
        try:
            import adbc_driver_manager.dbapi as adbc_dbapi
        except ImportError as exc:
            raise MissingDependencyError(
                "adbc-driver-manager is required for backend='adbc'. "
                "Install with: pip install 'ohdsi-apollo[adbc]'"
            ) from exc
        if not adbc_driver:
            raise SpecError("backend='adbc' requires adbc_driver")
        conn_uri = uri or os.environ.get("APOLLO_DB_URI")
        db_kwargs = {"uri": conn_uri} if conn_uri else {}
        return adbc_dbapi.connect(driver=adbc_driver, db_kwargs=db_kwargs)

    raise SpecError(f"Unsupported export backend: {backend!r}")


def export_omop_parquet(
    connection: _DbConnection,
    out_dir: Path | str,
    *,
    cdm_schema: str = "main",
    vocab_schema: str | None = None,
    dialect: str = "standard",
    tables: Sequence[str] | None = None,
    person_buckets: int = 1,
    batch_rows: int = 500_000,
    rows_per_file: int = 5_000_000,
    compression: str = "zstd",
    overwrite: bool = False,
) -> Path:
    """Export minimal OMOP CDM tables from any SQL connection into a Parquet directory.

    The exported directory can be passed directly to :func:`apollo.data.ingest_omop`
    (``apollo ingest-omop --db-path <out_dir>``).

    Args:
        connection: Open Databricks, ADBC, DuckDB, or DB-API 2.0 connection.
        out_dir: Destination directory for ``<table>/part_*.parquet`` files.
        cdm_schema: Schema (or ``catalog.schema``) containing clinical OMOP tables.
        vocab_schema: Optional schema for ``concept`` and ``concept_ancestor`` (defaults to
            ``cdm_schema``).
        dialect: Identifier quoting dialect (``"databricks"`` for backticks, otherwise SQL
            double quotes).
        tables: Optional subset of OMOP table names to export (defaults to all 12 tables in
            :data:`OMOP_PARQUET_COLUMNS`).
        person_buckets: Split large clinical tables into ``N`` resumable ``person_id`` range
            queries (default ``1`` = single query per table; set e.g. ``8`` or ``16`` for
            billion-row tables on remote warehouses).
        batch_rows: Rows per Arrow fetch batch (default ``500_000``).
        rows_per_file: Approximate max rows per Parquet shard file (default ``5_000_000``).
        compression: Parquet compression codec (default ``"zstd"``).
        overwrite: Re-export tables that already have a ``_SUCCESS`` sentinel.

    Returns:
        Path to ``<out_dir>/export_manifest.json``.
    """
    if person_buckets < 1:
        raise SpecError(f"person_buckets must be >= 1, got {person_buckets}")

    root = Path(out_dir)
    root.mkdir(parents=True, exist_ok=True)
    v_schema = vocab_schema or cdm_schema
    q_cdm = _quote_for_dialect(cdm_schema, dialect=dialect)
    q_voc = _quote_for_dialect(v_schema, dialect=dialect)

    req_tables = list(tables) if tables is not None else list(OMOP_PARQUET_COLUMNS.keys())
    unknown = [t for t in req_tables if t not in OMOP_PARQUET_COLUMNS]
    if unknown:
        raise SpecError(f"Unsupported OMOP table(s) requested: {unknown}")

    person_bounds: tuple[int, int] | None = None
    if person_buckets > 1:
        q_person = f"{q_cdm}.{_quote_col('person', dialect=dialect)}"
        person_bounds = _query_person_id_bounds(connection, q_person)

    manifest_tables: dict[str, Any] = {}
    t_all0 = time.perf_counter()

    for tbl in req_tables:
        t0 = time.perf_counter()
        t_dir = root / tbl
        sentinel = t_dir / "_SUCCESS"
        if sentinel.exists() and not overwrite:
            prev = json.loads(sentinel.read_text(encoding="utf-8"))
            manifest_tables[tbl] = prev
            print(
                f"[export SKIP] {tbl} (already exported: {prev.get('rows', 0):,} rows)",
                flush=True,
            )
            continue

        sch_q = q_voc if tbl in _VOCAB_TABLES else q_cdm
        q_tbl = f"{sch_q}.{_quote_col(tbl, dialect=dialect)}"
        avail = _probe_table_columns(connection, q_tbl)
        if avail is None:
            if tbl == "person":
                raise DataError(f"Required OMOP table {q_tbl} not found or unreadable")
            print(f"[export MISS] {tbl} not present in {sch_q}; skipping", flush=True)
            continue

        avail_set = set(avail)
        sel_cols = [c for c in OMOP_PARQUET_COLUMNS[tbl] if c in avail_set]
        if not sel_cols:
            print(f"[export MISS] {tbl} has none of expected columns; skipping", flush=True)
            continue

        cols_sql = ", ".join(_quote_col(c, dialect=dialect) for c in sel_cols)
        t_dir.mkdir(parents=True, exist_ok=True)
        if overwrite:
            for old_p in t_dir.glob("*.parquet"):
                old_p.unlink(missing_ok=True)
            sentinel.unlink(missing_ok=True)

        use_buckets = (
            person_buckets > 1
            and person_bounds is not None
            and tbl in _PERSON_PARTITIONABLE_TABLES
            and "person_id" in avail_set
        )
        n_rows = 0
        if use_buckets:
            assert person_bounds is not None
            lo_id, hi_id = person_bounds
            span = max(1, (hi_id - lo_id + 1 + person_buckets - 1) // person_buckets)
            pid_col = _quote_col("person_id", dialect=dialect)
            for b in range(person_buckets):
                b_lo = lo_id + b * span
                b_hi = lo_id + (b + 1) * span
                b_sent = t_dir / f".bucket_{b:03d}.ok"
                if b_sent.exists() and not overwrite:
                    n_rows += int(json.loads(b_sent.read_text(encoding="utf-8"))["rows"])
                    continue
                if b == person_buckets - 1:
                    where = f"{pid_col} >= {b_lo} AND {pid_col} <= {hi_id}"
                else:
                    where = f"{pid_col} >= {b_lo} AND {pid_col} < {b_hi}"
                sql = f"SELECT {cols_sql} FROM {q_tbl} WHERE {where}"
                b_rows = _stream_query_to_parquet(
                    connection,
                    sql,
                    t_dir,
                    part_prefix=f"b{b:03d}_part",
                    batch_rows=batch_rows,
                    rows_per_file=rows_per_file,
                    compression=compression,
                )
                b_sent.write_text(json.dumps({"bucket": b, "rows": b_rows}), encoding="utf-8")
                n_rows += b_rows
        else:
            sql = f"SELECT {cols_sql} FROM {q_tbl}"
            n_rows = _stream_query_to_parquet(
                connection,
                sql,
                t_dir,
                part_prefix="part",
                batch_rows=batch_rows,
                rows_per_file=rows_per_file,
                compression=compression,
            )

        elapsed_s = round(time.perf_counter() - t0, 2)
        rec = {
            "table": tbl,
            "rows": n_rows,
            "columns": sel_cols,
            "elapsed_s": elapsed_s,
        }
        sentinel.write_text(json.dumps(rec, indent=2), encoding="utf-8")
        manifest_tables[tbl] = rec
        print(
            f"[export DONE] {tbl:22s} | rows={n_rows:12,d} | cols={len(sel_cols):2d} "
            f"| {elapsed_s:.1f}s",
            flush=True,
        )

    manifest = {
        "format": "apollo_omop_parquet_v1",
        "created_at": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
        "cdm_schema": cdm_schema,
        "vocab_schema": v_schema,
        "dialect": dialect,
        "total_elapsed_s": round(time.perf_counter() - t_all0, 2),
        "tables": manifest_tables,
    }
    manifest_fp = root / "export_manifest.json"
    manifest_fp.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest_fp
