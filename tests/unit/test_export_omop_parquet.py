"""Unit tests for streaming OMOP SQL-to-Parquet export (Databricks/ADBC/DuckDB) + ingest parity."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import duckdb
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from apollo.cli import main as cli_main
from apollo.core.errors import SpecError
from apollo.data.eunomia import build_synthetic_omop
from apollo.data.export_omop_parquet import (
    _quote_for_dialect,
    export_omop_parquet,
)
from apollo.data.ingest_omop import ingest_omop


def test_export_omop_parquet_roundtrip_exact_parity_with_buckets(tmp_path: Path) -> None:
    db_fp = tmp_path / "synth.duckdb"
    build_synthetic_omop(db_fp, n_subjects=60, seed=7)

    # Add an extra wide free-text column that should be omitted by minimal export
    con_w = duckdb.connect(str(db_fp))
    con_w.execute(
        "ALTER TABLE condition_occurrence ADD COLUMN condition_source_value VARCHAR DEFAULT 'WIDE'"
    )
    con_w.close()

    pq_dir = tmp_path / "omop_parquet"
    con_r = duckdb.connect(str(db_fp), read_only=True)
    try:
        manifest_fp = export_omop_parquet(
            con_r,
            pq_dir,
            cdm_schema="main",
            person_buckets=3,
            batch_rows=100,
            rows_per_file=250,
        )
        assert manifest_fp.exists()
        man = json.loads(manifest_fp.read_text(encoding="utf-8"))
        assert man["format"] == "apollo_omop_parquet_v1"
        assert man["tables"]["person"]["rows"] == 60
        assert "condition_source_value" not in man["tables"]["condition_occurrence"]["columns"]

        # Verify wide column omitted in actual Parquet schema
        c_parts = sorted((pq_dir / "condition_occurrence").glob("*.parquet"))
        assert len(c_parts) >= 1
        assert "condition_source_value" not in pq.read_schema(c_parts[0]).names

        # Resume call should skip all tables cleanly
        manifest_fp2 = export_omop_parquet(con_r, pq_dir, cdm_schema="main", person_buckets=3)
        assert manifest_fp2.exists()
    finally:
        con_r.close()

    # Exact parity: ingest directly from DuckDB vs ingest from exported Parquet directory
    store_db = ingest_omop(db_fp, tmp_path / "store_db")
    store_pq = ingest_omop(pq_dir, tmp_path / "store_pq")
    for sp in ("train", "tuning", "held_out"):
        assert store_pq[sp].n_subjects == store_db[sp].n_subjects
        assert store_pq[sp].n_events == store_db[sp].n_events
        assert store_pq[sp].vocab_size == store_db[sp].vocab_size


def test_databricks_cloud_fetch_cursor_and_quoting(tmp_path: Path) -> None:
    assert _quote_for_dialect("cat.cdm", dialect="databricks") == "`cat`.`cdm`"
    with pytest.raises(SpecError):
        _quote_for_dialect("cat;DROP TABLE x", dialect="databricks")

    class _FakeCloudFetchCursor:
        def __init__(self) -> None:
            self.description: list[tuple[str]] | None = None
            self._batches: list[pa.Table] = []
            self._idx = 0

        def execute(self, sql: str) -> None:
            if "WHERE 1 = 0" in sql:
                if "`person`" in sql:
                    self.description = [("person_id",), ("year_of_birth",), ("unused_text",)]
                else:
                    raise RuntimeError("table absent")
                return
            self._batches = [
                pa.table({"person_id": [1, 2], "year_of_birth": [1970, 1980]}),
                pa.table({"person_id": [3], "year_of_birth": [1990]}),
            ]
            self._idx = 0

        def fetchmany_arrow(self, size: int) -> pa.Table:
            del size
            if self._idx >= len(self._batches):
                return pa.table({"person_id": pa.array([], type=pa.int64())})
            tbl = self._batches[self._idx]
            self._idx += 1
            return tbl

        def close(self) -> None:
            pass

    class _FakeConn:
        def cursor(self) -> Any:
            return _FakeCloudFetchCursor()

    out_dir = tmp_path / "dbx_out"
    manifest_fp = export_omop_parquet(
        _FakeConn(),
        out_dir,
        cdm_schema="prod_cat.omop_cdm",
        dialect="databricks",
        tables=["person", "death"],
    )
    man = json.loads(manifest_fp.read_text(encoding="utf-8"))
    assert man["tables"]["person"]["rows"] == 3
    assert man["tables"]["person"]["columns"] == ["person_id", "year_of_birth"]
    assert "death" not in man["tables"]
    got = pq.read_table(out_dir / "person" / "part_00000.parquet")
    assert got.num_rows == 3


def test_cli_export_omop_parquet_duckdb(tmp_path: Path) -> None:
    db_fp = tmp_path / "cli_synth.duckdb"
    build_synthetic_omop(db_fp, n_subjects=30, seed=11)
    out_dir = tmp_path / "cli_pq"
    rc = cli_main(
        [
            "export-omop-parquet",
            "--backend",
            "duckdb",
            "--db-path",
            str(db_fp),
            "--out-dir",
            str(out_dir),
            "--person-buckets",
            "2",
        ]
    )
    assert rc == 0
    assert (out_dir / "export_manifest.json").exists()
    stores = ingest_omop(out_dir, tmp_path / "cli_store")
    assert sum(st.n_subjects for st in stores.values()) == 30
