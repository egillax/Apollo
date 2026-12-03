"""Direct MEDS v0.3/v0.4 Parquet ingestion into TimelineStore v2 (zero meds-torch-data)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import polars as pl

from apollo.core.errors import DataError
from apollo.core.specs import INF_SEC, SplitName
from apollo.data.builder import TimelineStoreBuilder, write_timeline_store
from apollo.data.store import TimelineStore

_BIRTH_CODES = ("MEDS_BIRTH", "BIRTH", "OMOP_BIRTH")
_OBS_END_CODES = ("MEDS_OBS_END", "OBSERVATION_PERIOD_END", "OBS_END")


def _time_to_epoch_sec(expr: pl.Expr, dtype: pl.DataType) -> pl.Expr:
    """Convert a Polars Datetime, Date, or integer epoch column to Int64 epoch seconds."""
    if isinstance(dtype, pl.Datetime):
        return expr.dt.epoch(time_unit="s").cast(pl.Int64)
    if dtype == pl.Date:
        return expr.cast(pl.Datetime("us")).dt.epoch(time_unit="s").cast(pl.Int64)
    return expr.cast(pl.Int64)


def _discover_split_parquets(meds_dir: Path) -> tuple[dict[SplitName, list[Path]], Path | None]:
    """Locate MEDS parquet shards either in data/{train,tuning,held_out} or via subject_splits."""
    data_dir = meds_dir / "data" if (meds_dir / "data").is_dir() else meds_dir
    split_files: dict[SplitName, list[Path]] = {}
    for sp in ("train", "tuning", "held_out"):
        sp_dir = data_dir / sp
        if sp_dir.is_dir():
            files = sorted(sp_dir.glob("*.parquet"))
            if files:
                split_files[sp] = files  # type: ignore[index]
    if split_files:
        return split_files, None

    all_files = sorted(data_dir.rglob("*.parquet"))
    splits_fp = meds_dir / "metadata" / "subject_splits.parquet"
    if not all_files:
        raise DataError(f"No parquet shards found under {data_dir}")
    if not splits_fp.exists():
        raise DataError(f"Found unsplit MEDS parquets under {data_dir}, but missing {splits_fp}")
    return {"train": all_files}, splits_fp


def _normalize_meds_frame(df: pl.DataFrame) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Split a raw MEDS DataFrame into (subjects_df, clinical_events_df)."""
    req = {"subject_id", "time", "code"}
    missing = req - set(df.columns)
    if missing:
        raise DataError(f"MEDS shard missing required columns: {sorted(missing)}")

    time_dtype = df.schema["time"]
    code_expr = pl.col("code").cast(pl.Utf8)
    work = df.with_columns(
        pl.col("subject_id").cast(pl.Int64),
        _time_to_epoch_sec(pl.col("time"), time_dtype).alias("time_sec"),
        code_expr.alias("canonical_key"),
    )
    if "numeric_value" in work.columns:
        work = work.with_columns(pl.col("numeric_value").cast(pl.Float32).alias("num_val"))
    else:
        work = work.with_columns(pl.lit(None, dtype=pl.Float32).alias("num_val"))

    if "unit" in work.columns:
        work = work.with_columns(pl.col("unit").cast(pl.Utf8).alias("unit_str"))
    elif "unit_concept_id" in work.columns:
        work = work.with_columns(pl.col("unit_concept_id").cast(pl.Utf8).alias("unit_str"))

    # Extract static demographics & observation_period_end from canonical MEDS marker rows
    all_sids = work.select("subject_id").unique().sort("subject_id")
    upper_code = pl.col("canonical_key").str.to_uppercase()

    birth_df = (
        work.filter(upper_code.is_in(_BIRTH_CODES) & pl.col("time_sec").is_not_null())
        .group_by("subject_id")
        .agg(pl.col("time_sec").min().alias("birth_sec"))
    )
    obs_df = (
        work.filter(upper_code.is_in(_OBS_END_CODES) & pl.col("time_sec").is_not_null())
        .group_by("subject_id")
        .agg(pl.col("time_sec").max().alias("obs_end_sec"))
    )
    sex_df = (
        work.filter(
            upper_code.str.starts_with("GENDER//")
            | upper_code.str.starts_with("SEX//")
            | upper_code.is_in(["GENDER_MALE", "GENDER_FEMALE", "SEX_M", "SEX_F"])
        )
        .with_columns(
            pl.when(
                upper_code.str.ends_with("//M")
                | upper_code.str.ends_with("//MALE")
                | upper_code.str.ends_with("_M")
                | upper_code.str.ends_with("_MALE")
            )
            .then(pl.lit(1, dtype=pl.Int16))
            .when(
                upper_code.str.ends_with("//F")
                | upper_code.str.ends_with("//FEMALE")
                | upper_code.str.ends_with("_F")
                | upper_code.str.ends_with("_FEMALE")
            )
            .then(pl.lit(0, dtype=pl.Int16))
            .otherwise(pl.lit(-1, dtype=pl.Int16))
            .alias("sex")
        )
        .group_by("subject_id")
        .agg(pl.col("sex").first())
    )

    subjects = (
        all_sids.join(birth_df, on="subject_id", how="left")
        .join(sex_df, on="subject_id", how="left")
        .join(obs_df, on="subject_id", how="left")
        .with_columns(
            pl.col("birth_sec").fill_null(0).cast(pl.Int64),
            pl.col("sex").fill_null(-1).cast(pl.Int16),
        )
    )

    # Keep all timed clinical events (excluding static birth/obs_end marker rows)
    clin = work.filter(
        pl.col("time_sec").is_not_null()
        & ~upper_code.is_in(_BIRTH_CODES)
        & ~upper_code.is_in(_OBS_END_CODES)
    )

    # Default obs_end_sec to last clinical timestamp if explicit OBS_END rows were absent
    last_t = clin.group_by("subject_id").agg(pl.col("time_sec").max().alias("_last_t"))
    subjects = (
        subjects.join(last_t, on="subject_id", how="left")
        .with_columns(
            pl.coalesce([pl.col("obs_end_sec"), pl.col("_last_t"), pl.lit(INF_SEC)])
            .cast(pl.Int64)
            .alias("obs_end_sec")
        )
        .drop("_last_t")
    )

    keep_cols = ["subject_id", "time_sec", "canonical_key", "num_val"]
    for opt in ("unit_str", "omop_concept_id", "domain_id", "time_prec"):
        if opt in clin.columns:
            keep_cols.append(opt)
    return subjects, clin.select(keep_cols)


def ingest_meds(
    meds_dir: Path | str,
    out_dir: Path | str,
    *,
    builder_config: TimelineStoreBuilder | None = None,
    subject_splits_path: Path | str | None = None,
) -> dict[SplitName, TimelineStore]:
    """Ingest a standard MEDS v0.3/v0.4 dataset directly into a zero-copy TimelineStore v2.

    Preserves exact ``train`` / ``tuning`` / ``held_out`` subject splits, extracts static
    demographics and observation-end timestamps, and fits vocabulary and per-``(code, unit)``
    numeric normalization strictly on ``train``.

    Args:
        meds_dir: Root directory containing MEDS ``data/`` and optional ``metadata/``.
        out_dir: Output directory where TimelineStore v2 shards will be written.
        builder_config: Optional thresholds for vocabulary pruning and numeric stats.
        subject_splits_path: Optional explicit override path to ``subject_splits.parquet``.

    Returns:
        Dictionary mapping each written split name to its opened ``TimelineStore``.
    """
    mroot = Path(meds_dir)
    split_files, discovered_splits = _discover_split_parquets(mroot)
    splits_fp = Path(subject_splits_path) if subject_splits_path is not None else discovered_splits

    events_by_split: dict[SplitName, pl.DataFrame] = {}
    subjects_by_split: dict[SplitName, pl.DataFrame] = {}

    if splits_fp is not None:
        all_files = sorted({p for files in split_files.values() for p in files})
        if not all_files:
            raise DataError(f"No MEDS parquet files found under {mroot}")
        sp_tbl_raw = pl.read_parquet(splits_fp).select(["subject_id", "split"])
        sp_map: dict[str, str] = {
            "train": "train",
            "tuning": "tuning",
            "val": "tuning",
            "validation": "tuning",
            "held_out": "held_out",
            "test": "held_out",
        }
        sp_tbl = (
            sp_tbl_raw.with_columns(
                pl.col("subject_id").cast(pl.Int64),
                pl.col("split")
                .cast(pl.Utf8)
                .str.strip_chars()
                .str.to_lowercase()
                .replace_strict(sp_map, default=None)
                .alias("canon_split"),
            )
            .filter(pl.col("canon_split").is_not_null())
            .select(["subject_id", "canon_split"])
            .unique()
        )
        # Reject overlapping subject_id assigned to multiple canonical splits
        dup_check = sp_tbl.group_by("subject_id").len().filter(pl.col("len") > 1)
        if dup_check.height > 0:
            bad_sid = int(dup_check["subject_id"][0])
            raise DataError(
                f"subject_splits file {splits_fp} assigns subject {bad_sid} to multiple splits"
            )
        # Stream per canonical split via lazy Polars scan so all splits are not materialized at once
        lazy_all = pl.concat([pl.scan_parquet(p) for p in all_files], how="diagonal_relaxed")
        for canon_sp in ("train", "tuning", "held_out"):
            sids_sp = sp_tbl.filter(pl.col("canon_split") == canon_sp).select("subject_id")
            if sids_sp.height == 0:
                continue
            part = (
                lazy_all.with_columns(pl.col("subject_id").cast(pl.Int64))
                .join(sids_sp.lazy(), on="subject_id", how="semi")
                .collect()
            )
            if part.height == 0:
                continue
            subj_df, ev_df = _normalize_meds_frame(part)
            subjects_by_split[canon_sp] = subj_df  # type: ignore[index]
            events_by_split[canon_sp] = ev_df  # type: ignore[index]
    else:
        for sp, files in split_files.items():
            part = pl.concat([pl.read_parquet(p) for p in files], how="diagonal_relaxed")
            subj_df, ev_df = _normalize_meds_frame(part)
            subjects_by_split[sp] = subj_df
            events_by_split[sp] = ev_df

    extra: dict[str, Any] = {"meds_source_name": mroot.name}
    return write_timeline_store(
        out_dir=out_dir,
        events_by_split=events_by_split,
        subjects_by_split=subjects_by_split,
        source="meds",
        config=builder_config,
        extra_manifest=extra,
    )
