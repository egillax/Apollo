"""Canonical TimelineStore v2 writer with strict train-only per-(concept, unit) normalization."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
import polars as pl

from apollo.core.errors import DataError
from apollo.core.provenance import STORE_SCHEMA_VERSION, build_provenance
from apollo.core.specs import BOS_ID, INF_SEC, PAD_ID, UNK_ID, SplitName
from apollo.data.store import TimelineStore, is_death_code_str

# 33-point tail-refined quantile grid (0.001..0.999): 10x tail resolution over uniform 21-point
# grids and immune to single-value train min/max data-entry outliers on clinical labs.
TAIL_REFINED_Q_PROBS: tuple[float, ...] = (
    0.001,
    0.0025,
    0.005,
    0.01,
    0.02,
    0.03,
    0.05,
    0.075,
    0.10,
    0.15,
    0.20,
    0.25,
    0.30,
    0.35,
    0.40,
    0.45,
    0.50,
    0.55,
    0.60,
    0.65,
    0.70,
    0.75,
    0.80,
    0.85,
    0.90,
    0.925,
    0.95,
    0.97,
    0.98,
    0.99,
    0.995,
    0.9975,
    0.999,
)


def quantile_grid_probs(
    mode: Literal["tail_refined", "uniform21"] = "tail_refined",
) -> np.ndarray:
    """Return canonical sorted probability knots for train-only per-(code, unit) quantiles."""
    if mode == "uniform21":
        return np.linspace(0.0, 1.0, 21, dtype=np.float64)
    return np.asarray(TAIL_REFINED_Q_PROBS, dtype=np.float64)


def q_probs_for_grid_len(grid_len: int) -> np.ndarray:
    """Infer matching probability knots for a stored ``q_grid`` (33 tail-refined or legacy)."""
    n = int(grid_len)
    if n == len(TAIL_REFINED_Q_PROBS):
        return np.asarray(TAIL_REFINED_Q_PROBS, dtype=np.float64)
    return np.linspace(0.0, 1.0, max(2, n), dtype=np.float64)


def midrank_quantile(
    x: float | np.ndarray,
    grid: np.ndarray,
    probs: np.ndarray | None = None,
    *,
    clamp_to_grid: bool = False,
) -> np.ndarray:
    """Tie-centered mid-rank interpolation on a monotone empirical ``q_grid``.

    Exact on strictly increasing grids and unbiased (midpoint of ``[p_lo, p_hi]``) on flat
    plateaus such as constant, zero-inflated, or capped clinical labs. When ``clamp_to_grid``
    is True (used by continuous-density rollouts), values outside ``[grid[0], grid[-1]]`` are
    clamped to the boundary plateau so continuous density mass on a degenerate or censored
    boundary maps to that boundary's mid-rank quantile rather than jumping to an out-of-support
    tail.
    """
    g = np.asarray(grid, dtype=np.float64)
    p = q_probs_for_grid_len(g.size) if probs is None else np.asarray(probs, dtype=np.float64)
    xv = np.asarray(x, dtype=np.float64)
    if clamp_to_grid and g.size >= 1:
        xv = np.clip(xv, float(g[0]), float(g[-1]))
        span = float(g[-1] - g[0])
        if span > 0.0 and g.size >= 2:
            ties = np.unique(g[:-1][g[1:] == g[:-1]])
            for vt in ties:
                tol = 1e-6 * span + 1e-12 * max(1.0, abs(float(vt)))
                xv = np.where(np.abs(xv - vt) <= tol, vt, xv)
    q_hi = np.interp(xv, g, p)
    q_lo = np.interp(-xv, -g[::-1], p[::-1])
    return np.clip(0.5 * (q_lo + q_hi), 0.0, 1.0)


@dataclass(frozen=True, slots=True)
class TimelineStoreBuilder:
    """Configuration for compiling tabular EHR events into a zero-copy TimelineStore v2."""

    min_patient_count: int = 5
    min_numeric_count: int = 10
    z_clip: float = 20.0
    quantile_grid: Literal["tail_refined", "uniform21"] = "tail_refined"


def _compute_train_numeric_stats(
    train_events: pl.DataFrame,
    *,
    min_numeric_count: int,
    quantile_grid: Literal["tail_refined", "uniform21"] = "tail_refined",
) -> tuple[pl.DataFrame, dict[tuple[int, int], tuple[float, float, np.ndarray]]]:
    """Fit robust median/IQR and quantile grids strictly on train per (code_id, unit_id)."""
    num_df = train_events.filter(
        (pl.col("code_id") >= 3)
        & (pl.col("unit_id") != 1)
        & pl.col("num_val").is_not_null()
        & pl.col("num_val").is_finite()
    )
    if num_df.height == 0:
        empty = pl.DataFrame(
            schema={
                "code_id": pl.Int32,
                "unit_id": pl.Int16,
                "n": pl.Int64,
                "median": pl.Float64,
                "iqr": pl.Float64,
                "q_grid": pl.List(pl.Float64),
            }
        )
        return empty, {}

    probs = quantile_grid_probs(quantile_grid)
    rows: list[dict[str, Any]] = []
    lookup: dict[tuple[int, int], tuple[float, float, np.ndarray]] = {}

    def add_group(cid: int, uid: int, vals: np.ndarray) -> None:
        if vals.size < min_numeric_count:
            return
        q25, med, q75 = np.quantile(vals, [0.25, 0.50, 0.75])
        iqr = float(q75 - q25)
        if not math.isfinite(iqr) or iqr < 1e-6:
            sd = float(np.std(vals))
            iqr = sd * 1.349 if (math.isfinite(sd) and sd > 1e-6) else 1.0
        grid = np.quantile(vals, probs)
        rows.append(
            {
                "code_id": int(cid),
                "unit_id": int(uid),
                "n": int(vals.size),
                "median": float(med),
                "iqr": float(iqr),
                "q_grid": [float(x) for x in grid.tolist()],
            }
        )
        lookup[(int(cid), int(uid))] = (float(med), float(iqr), grid.astype(np.float64))

    # Per-(code_id, unit_id) statistics for exact unit-invariant normalization.
    # Never synthesize a mixed-unit unit_id=0 fallback across heterogeneous units.
    for (cid, uid), part in num_df.group_by(["code_id", "unit_id"]):
        vals = part["num_val"].to_numpy().astype(np.float64, copy=False)
        add_group(int(cid), int(uid), vals)

    if not rows:
        empty = pl.DataFrame(
            schema={
                "code_id": pl.Int32,
                "unit_id": pl.Int16,
                "n": pl.Int64,
                "median": pl.Float64,
                "iqr": pl.Float64,
                "q_grid": pl.List(pl.Float64),
            }
        )
        return empty, {}
    return pl.DataFrame(rows).sort(["code_id", "unit_id"]), lookup


def _apply_numeric_stats(
    codes: np.ndarray,
    units: np.ndarray,
    vals: np.ndarray,
    lookup: dict[tuple[int, int], tuple[float, float, np.ndarray]],
    *,
    z_clip: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Apply frozen train-split per-(code_id, unit_id) robust z-score & quantile normalization."""
    n = vals.size
    num_z = np.zeros(n, dtype=np.float32)
    num_q = np.full(n, -1.0, dtype=np.float32)
    if not lookup or n == 0:
        return num_z, num_q

    finite_idx = np.flatnonzero(np.isfinite(vals))
    if finite_idx.size == 0:
        return num_z, num_q

    fc = codes[finite_idx]
    fu = units[finite_idx]
    fv = vals[finite_idx].astype(np.float64, copy=False)

    # Group finite entries by (code_id, unit_id) via 64-bit packed keys for O(N log N) speed
    keys = (fc.astype(np.int64) << 16) | (fu.astype(np.int64) & 0xFFFF)
    order = np.argsort(keys, kind="mergesort")
    ks = keys[order]
    cuts = np.r_[0, np.flatnonzero(ks[1:] != ks[:-1]) + 1, ks.size]
    q_y_cache: dict[int, np.ndarray] = {}

    for g in range(cuts.size - 1):
        a0, a1 = int(cuts[g]), int(cuts[g + 1])
        pos = order[a0:a1]
        k = int(ks[a0])
        cid = k >> 16
        uid = k & 0xFFFF
        stat = lookup.get((cid, uid))
        if stat is None:
            continue
        med, iqr, grid = stat
        g_len = int(grid.size)
        q_y = q_y_cache.get(g_len)
        if q_y is None:
            q_y = q_probs_for_grid_len(g_len)
            q_y_cache[g_len] = q_y
        x = fv[pos]
        z = np.clip((x - med) / iqr, -z_clip, z_clip).astype(np.float32)
        # Tie-centered mid-rank interpolation: exact on strictly increasing grids,
        # unbiased (0.5 on constant / capped / zero-inflated plateaus).
        q = midrank_quantile(x, grid, q_y, clamp_to_grid=False).astype(np.float32)
        out_idx = finite_idx[pos]
        num_z[out_idx] = z
        num_q[out_idx] = q

    return num_z, num_q


def write_timeline_store(
    *,
    out_dir: Path | str,
    events_by_split: dict[SplitName, pl.DataFrame],
    subjects_by_split: dict[SplitName, pl.DataFrame],
    source: str,
    config: TimelineStoreBuilder | None = None,
    extra_manifest: dict[str, Any] | None = None,
) -> dict[SplitName, TimelineStore]:
    """Compile normalized Polars event & subject DataFrames into a TimelineStore v2 on disk.

    Required columns in ``events_by_split[split]``:
      - ``subject_id`` (Int64)
      - ``time_sec`` (Int64)
      - ``canonical_key`` (Utf8)
      - ``num_val`` (Float32 / Float64, nullable)
    Optional columns in ``events_by_split[split]``:
      - ``omop_concept_id`` (Int64)
      - ``domain_id`` (Utf8)
      - ``unit_str`` (Utf8)
      - ``unit_concept_id`` (Int64)
      - ``time_prec`` (UInt8: 0=exact_sec, 1=date_only)
      - ``visit_id`` (Int64 / Int32, nullable)

    Required columns in ``subjects_by_split[split]``:
      - ``subject_id`` (Int64)
      - ``birth_sec`` (Int64)
      - ``sex`` (Int16: 0=F, 1=M, -1=unknown)
    Optional columns in ``subjects_by_split[split]``:
      - ``obs_end_sec`` (Int64)
      - ``death_sec`` (Int64)
      - ``race`` (Int16), ``ethnicity`` (Int16), ``site_id`` (Int16)
    """
    cfg = config or TimelineStoreBuilder()
    root = Path(out_dir)
    root.mkdir(parents=True, exist_ok=True)
    if "train" not in events_by_split or "train" not in subjects_by_split:
        raise DataError("events_by_split and subjects_by_split must contain 'train'")

    # Enforce strict subject_id disjointness across all splits (zero train/test leakage)
    seen_sids: dict[int, SplitName] = {}
    for sp_chk in ("train", "tuning", "held_out"):
        if sp_chk not in subjects_by_split:
            continue
        sp_sids = subjects_by_split[sp_chk]["subject_id"].cast(pl.Int64).unique().to_list()
        for sid in sp_sids:
            isid = int(sid)
            if isid in seen_sids:
                raise DataError(
                    f"Subject {isid} appears in multiple splits "
                    f"({seen_sids[isid]!r} and {sp_chk!r})"
                )
            seen_sids[isid] = sp_chk

    # 1. Fit concept vocabulary & unit vocabulary STRICTLY on train split
    tr_ev = events_by_split["train"]
    if tr_ev.height == 0:
        raise DataError("Train split contains zero clinical events")

    agg_exprs: list[pl.Expr] = [
        pl.len().alias("train_count"),
        pl.col("subject_id").n_unique().alias("train_patient_count"),
        pl.col("num_val").is_not_null().any().alias("is_numeric"),
    ]
    if "omop_concept_id" in tr_ev.columns:
        agg_exprs.append(pl.col("omop_concept_id").drop_nulls().first().alias("omop_concept_id"))
    if "domain_id" in tr_ev.columns:
        agg_exprs.append(pl.col("domain_id").drop_nulls().first().alias("domain_id"))

    v_stats_all = tr_ev.group_by("canonical_key").agg(agg_exprs)
    # Exempt terminal death codes from min_patient_count pruning so rare deaths are never lost
    death_keys_train = [
        str(k) for k in v_stats_all["canonical_key"].to_list() if is_death_code_str(str(k))
    ]
    v_stats = v_stats_all.filter(
        (pl.col("train_patient_count") >= cfg.min_patient_count)
        | pl.col("canonical_key").is_in(death_keys_train)
    ).sort(["train_patient_count", "train_count", "canonical_key"], descending=[True, True, False])
    special_rows = [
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
    vocab_rows = list(special_rows)
    key_to_id: dict[str, int] = {"<PAD>": PAD_ID, "<PATIENT>": BOS_ID, "<UNK>": UNK_ID}
    for row in v_stats.iter_rows(named=True):
        key = str(row["canonical_key"])
        if key in key_to_id:
            continue
        cid = len(vocab_rows)
        key_to_id[key] = cid
        vocab_rows.append(
            {
                "code_id": cid,
                "canonical_key": key,
                "omop_concept_id": int(row.get("omop_concept_id") or 0),
                "domain_id": str(row.get("domain_id") or ""),
                "is_numeric": bool(row["is_numeric"]),
                "is_death": is_death_code_str(key),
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
    vocab_size = vocab_df.height

    # Unit vocabulary strictly on train split:
    #   0 = "" (missing/unitless), 1 = "<UNK_UNIT>" (unseen non-empty units in tuning/held_out),
    #   >=2 = observed non-empty train units (prevents unseen units colliding with unit_id=0 stats).
    unit_to_id: dict[str, int] = {"": 0, "<UNK_UNIT>": 1}
    unit_rows: list[dict[str, Any]] = [
        {"unit_id": 0, "unit_concept_id": 0, "unit_str": ""},
        {"unit_id": 1, "unit_concept_id": 0, "unit_str": "<UNK_UNIT>"},
    ]
    if "unit_str" in tr_ev.columns:
        u_vals = (
            tr_ev.select("unit_str")
            .drop_nulls()
            .filter((pl.col("unit_str") != "") & (pl.col("unit_str") != "<UNK_UNIT>"))
            .unique()
            .sort("unit_str")["unit_str"]
            .to_list()
        )
        if len(u_vals) >= 32766:
            raise DataError(
                f"Unit vocabulary exceeds Int16 capacity (32765): found {len(u_vals)} unique units"
            )
        for u_s in u_vals:
            uid = len(unit_rows)
            unit_to_id[str(u_s)] = uid
            unit_rows.append({"unit_id": uid, "unit_concept_id": 0, "unit_str": str(u_s)})
    unit_df = pl.DataFrame(unit_rows).cast({"unit_id": pl.Int16, "unit_concept_id": pl.Int64})
    unit_df.write_parquet(root / "unit_vocab.parquet")

    code_map_df = vocab_df.select(["canonical_key", "code_id"])
    unit_map_df = unit_df.select(["unit_str", "unit_id"])

    def map_ids(ev_df: pl.DataFrame) -> pl.DataFrame:
        out = ev_df.join(code_map_df, on="canonical_key", how="left").with_columns(
            pl.col("code_id").fill_null(UNK_ID).cast(pl.Int32)
        )
        if "unit_str" in out.columns:
            out = (
                out.with_columns(pl.col("unit_str").fill_null("").cast(pl.Utf8))
                .join(unit_map_df, on="unit_str", how="left")
                .with_columns(
                    pl.when(pl.col("unit_str") == "")
                    .then(pl.lit(0, dtype=pl.Int16))
                    .otherwise(pl.col("unit_id").fill_null(1).cast(pl.Int16))
                    .alias("unit_id")
                )
            )
        else:
            out = out.with_columns(pl.lit(0, dtype=pl.Int16).alias("unit_id"))
        if "time_prec" not in out.columns:
            out = out.with_columns(pl.lit(0, dtype=pl.UInt8).alias("time_prec"))
        else:
            out = out.with_columns(pl.col("time_prec").fill_null(0).cast(pl.UInt8))
        return out

    # 2. Fit train-only per-(code_id, unit_id) robust numeric statistics
    tr_mapped = map_ids(tr_ev)
    nstats_df, stats_lookup = _compute_train_numeric_stats(
        tr_mapped,
        min_numeric_count=cfg.min_numeric_count,
        quantile_grid=cfg.quantile_grid,
    )
    nstats_df.write_parquet(root / "numeric_stats.parquet")

    # 3. Write each split into flat zero-copy .npy CSR arrays
    split_counts: dict[str, dict[str, int]] = {}
    death_ids = [int(r["code_id"]) for r in vocab_rows if r["is_death"] and int(r["code_id"]) >= 3]
    death_set_lut = np.zeros(vocab_size, dtype=bool)
    for dcid in death_ids:
        death_set_lut[dcid] = True

    for split_name in ("train", "tuning", "held_out"):
        if split_name not in subjects_by_split:
            continue
        sp_dir = root / split_name
        sp_dir.mkdir(parents=True, exist_ok=True)
        subj_df = subjects_by_split[split_name].sort("subject_id")
        ev_df = tr_mapped if split_name == "train" else map_ids(events_by_split[split_name])
        ev_df = ev_df.join(subj_df.select("subject_id"), on="subject_id", how="semi").sort(
            ["subject_id", "time_sec", "code_id"]
        )

        sids = subj_df["subject_id"].to_numpy().astype(np.int64, copy=False)
        n_subj = int(sids.size)
        birth_sec = subj_df["birth_sec"].fill_null(0).to_numpy().astype(np.int64, copy=False)
        sex = subj_df["sex"].fill_null(-1).to_numpy().astype(np.int16, copy=False)
        race = (
            subj_df["race"].fill_null(-1).to_numpy().astype(np.int16, copy=False)
            if "race" in subj_df.columns
            else np.full(n_subj, -1, dtype=np.int16)
        )
        eth = (
            subj_df["ethnicity"].fill_null(-1).to_numpy().astype(np.int16, copy=False)
            if "ethnicity" in subj_df.columns
            else np.full(n_subj, -1, dtype=np.int16)
        )
        site = (
            subj_df["site_id"].fill_null(-1).to_numpy().astype(np.int16, copy=False)
            if "site_id" in subj_df.columns
            else np.full(n_subj, -1, dtype=np.int16)
        )
        static_cat = np.stack([sex, race, eth, site], axis=1).astype(np.int16)

        ev_sids = ev_df["subject_id"].to_numpy().astype(np.int64, copy=False)
        ev_codes = ev_df["code_id"].to_numpy().astype(np.int32, copy=False)
        ev_times = ev_df["time_sec"].to_numpy().astype(np.int64, copy=False)
        ev_units = ev_df["unit_id"].to_numpy().astype(np.int16, copy=False)
        ev_prec = ev_df["time_prec"].to_numpy().astype(np.uint8, copy=False)
        ev_vals = ev_df["num_val"].fill_null(float("nan")).to_numpy().astype(np.float32, copy=False)

        # CSR subject offsets
        offsets = np.zeros(n_subj + 1, dtype=np.int64)
        if ev_sids.size > 0 and n_subj > 0:
            s_idx = np.searchsorted(sids, ev_sids)
            counts = np.bincount(s_idx, minlength=n_subj)
            offsets[1:] = np.cumsum(counts, dtype=np.int64)
        else:
            s_idx = np.zeros(0, dtype=np.int64)

        num_z, num_q = _apply_numeric_stats(
            ev_codes, ev_units, ev_vals, stats_lookup, z_clip=cfg.z_clip
        )

        # Subject-level obs_end_sec & death_sec
        if "obs_end_sec" in subj_df.columns:
            obs_end = subj_df["obs_end_sec"].fill_null(INF_SEC).to_numpy().astype(np.int64)
        else:
            obs_end = np.full(n_subj, INF_SEC, dtype=np.int64)
            for i in range(n_subj):
                if offsets[i + 1] > offsets[i]:
                    obs_end[i] = int(ev_times[offsets[i + 1] - 1])

        if "death_sec" in subj_df.columns:
            death_sec = subj_df["death_sec"].fill_null(INF_SEC).to_numpy().astype(np.int64).copy()
        else:
            death_sec = np.full(n_subj, INF_SEC, dtype=np.int64)
        # Belt-and-suspenders: detect deaths both from raw canonical_key (even if rare in non-train
        # splits) and from mapped vocab death_ids.
        if ev_df.height > 0 and "canonical_key" in ev_df.columns:
            raw_keys = ev_df["canonical_key"].cast(pl.Utf8).to_list()
            dm_raw = np.fromiter(
                (is_death_code_str(k) for k in raw_keys), dtype=bool, count=len(raw_keys)
            )
            if np.any(dm_raw):
                np.minimum.at(death_sec, s_idx[dm_raw], ev_times[dm_raw])
        if death_ids and ev_codes.size > 0:
            dm = death_set_lut[np.clip(ev_codes, 0, vocab_size - 1)]
            if np.any(dm):
                np.minimum.at(death_sec, s_idx[dm], ev_times[dm])

        np.save(sp_dir / "subject_ids.npy", sids)
        np.save(sp_dir / "offsets.npy", offsets)
        np.save(sp_dir / "birth_sec.npy", birth_sec)
        np.save(sp_dir / "static_cat.npy", static_cat)
        np.save(sp_dir / "obs_end_sec.npy", obs_end)
        np.save(sp_dir / "death_sec.npy", death_sec)
        np.save(sp_dir / "codes.npy", ev_codes)
        np.save(sp_dir / "times_sec.npy", ev_times)
        np.save(sp_dir / "time_prec.npy", ev_prec)
        np.save(sp_dir / "unit_id.npy", ev_units)
        np.save(sp_dir / "num_val.npy", ev_vals)
        np.save(sp_dir / "num_z.npy", num_z)
        np.save(sp_dir / "num_q.npy", num_q)

        split_counts[split_name] = {"n_subjects": n_subj, "n_events": int(ev_codes.size)}

    manifest = build_provenance(
        kind="timeline_store",
        schema_version=STORE_SCHEMA_VERSION,
        extra={
            "source": source,
            "vocab_size": int(vocab_size),
            "n_units": int(unit_df.height),
            "death_ids": death_ids,
            "splits": split_counts,
            **(extra_manifest or {}),
        },
    )
    (root / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True))

    return {
        sp: TimelineStore(root, sp)  # type: ignore[misc]
        for sp in ("train", "tuning", "held_out")
        if sp in split_counts
    }
