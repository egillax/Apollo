"""Isolated OHDSI/prognos Estimator bridge for pretrained OHDSI/Apollo v2 models.

Nothing in core ``apollo`` imports this module (enforced by ``import-linter``). Users who
install both ``ohdsi-apollo`` and ``OHDSI/prognos`` can drop ``ApolloBinaryEstimator`` or
``ApolloSurvivalEstimator`` directly into ``prognos.develop()``, ``prognos.Study``, or
``prognos.validate()`` with zero pickle serialization (``safetensors`` + JSON only).

Supports two seamless input modes:
  1. **Full sub-day TimelineStore mode** (``store_dir`` + ``row_lookup_path``): slices exact
     minute-resolution patient timelines from ``TimelineStore v2`` through the checkpoint's
     recipe-specific downstream view (all 7 recipes supported) with automatic cross-site
     ``OMOP:<concept_id>`` vocabulary alignment via ``VocabAligner``.
  2. **Standalone portable ``prognos.Features`` mode** (default when both ``store_dir`` and
     ``row_lookup_path`` are ``None``): converts ``prognos`` dated ``EventArrays`` (or sparse
     CSR matrices) directly into strictly causal ``PackedBatch`` timelines using
     ``OMOP:<concept_id>`` mapping, train-only robust numeric scaling, and OMOP Demographics
     extraction (supported for continuous/code recipes: ``unified_v2``, ``clmbr_t``,
     ``motor``, ``every_query``).
"""

from __future__ import annotations

import dataclasses
import functools
import hashlib
import json
import math
import os
import re
import warnings
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, ClassVar, Literal

import numpy as np
import polars as pl
import pyarrow as pa
import torch
import torch.nn as nn
import torch.nn.functional as F
from numpy.typing import NDArray
from torch.utils.data import DataLoader, Dataset

from apollo._kernels.ipcw import (
    apply_baseline_hazard_recalibration,
    bce_logloss,
    compute_exposures,
    fit_baseline_hazard_recalibration,
    hazards_to_cif,
    make_interval_edges,
    marginal_log_hazards,
    pe_competing_risk_nll_numpy,
)
from apollo.core.errors import (
    CheckpointError,
    DataError,
    MissingDependencyError,
    SpecError,
    TrainingError,
)
from apollo.core.specs import (
    BOS_ID,
    SEC_PER_MIN,
    SEC_PER_YEAR,
    UNK_ID,
    ModelSpec,
    SplitName,
    TaskType,
)
from apollo.data.builder import q_probs_for_grid_len, quantile_grid_probs
from apollo.data.cohorts import SplitCohort
from apollo.data.store import TimelineStore, VocabAligner, compute_causal_within_code_delta
from apollo.engine.adapt import (
    apply_temperature_probs,
    build_llrd_optimizer,
    fit_temperature_binary,
)
from apollo.modeling.adapters.null_key_ep import DownstreamClassifier
from apollo.modeling.io import (
    checkpoint_weights_sha256,
    load_adapter_state,
    load_checkpoint,
    save_adapter_state,
    save_checkpoint,
)
from apollo.modeling.packing import PackedBatchSampler, collate_packed
from apollo.modeling.survival import pe_competing_risk_loss_torch
from apollo.modeling.views import DownstreamViewDataset, build_downstream_dataset

try:
    from prognos.extend import (
        Estimator,
        Features,
        FittedEstimator,
        OutcomeType,
        TrainingData,
        register,
    )
except ImportError as exc:  # pragma: no cover - verified by unit test when prognos absent
    raise MissingDependencyError(
        "apollo.bridge.prognos requires OHDSI/prognos. Install prognos before importing "
        "apollo.bridge.prognos."
    ) from exc

__all__ = [
    "ApolloBinaryEstimator",
    "ApolloSurvivalEstimator",
    "FittedApolloEstimator",
    "to_arrow_predictions",
]

_STANDALONE_SUPPORTED_RECIPES = frozenset(
    {"unified_v2", "unified_v3", "clmbr_t", "motor", "every_query"}
)
_IQR_TO_STD = 1.3489795003921634
_AGE_GROUP_RE = re.compile(r"^\s*age\s*group\s*:\s*(\d+)\s*-\s*(\d+)\s*$", re.IGNORECASE)
_OMOP_MALE_CONCEPT_ID = 8507
_OMOP_FEMALE_CONCEPT_ID = 8532
_PROGNOS_AGE_YEARS_CONCEPT_ID = -1


def _resolve_device(device: str) -> torch.device:
    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


def _split_decay_groups(
    modules: list[nn.Module], *, lr: float, weight_decay: float
) -> list[dict[str, Any]]:
    dec, nodec = [], []
    seen: set[int] = set()
    for mod in modules:
        for name, p in mod.named_parameters():
            if not p.requires_grad or id(p) in seen:
                continue
            seen.add(id(p))
            is_bias = (
                name.endswith(".bias")
                or name.endswith("_bias")
                or name == "bias"
                or name.endswith(".queries")
                or name == "queries"
            )
            if p.ndim >= 2 and not is_bias and weight_decay > 0.0:
                dec.append(p)
            else:
                nodec.append(p)
    groups: list[dict[str, Any]] = []
    if dec:
        groups.append({"params": dec, "lr": lr, "weight_decay": weight_decay})
    if nodec:
        groups.append({"params": nodec, "lr": lr, "weight_decay": 0.0})
    return groups


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


@dataclass(frozen=True, slots=True)
class _DemographicColumns:
    """Parsed demographic column indices in a ``prognos.Features.reference`` table."""

    age_years_cols: frozenset[int]
    age_group_midpoints: dict[int, float]
    male_cols: frozenset[int]
    female_cols: frozenset[int]

    def all_demo_cols(self) -> frozenset[int]:
        return (
            self.age_years_cols
            | frozenset(self.age_group_midpoints.keys())
            | self.male_cols
            | self.female_cols
        )


def _parse_reference_metadata(
    reference: pa.Table, ckpt_vocab: pl.DataFrame | None, vocab_size: int
) -> tuple[NDArray[np.int64], NDArray[np.bool_], list[str], _DemographicColumns]:
    """Map prognos columns to checkpoint ``code_id``, binary flag, key, and demographics."""
    n_cols = int(reference.num_rows)
    col_to_code = np.full(n_cols, UNK_ID, dtype=np.int64)
    is_binary = np.ones(n_cols, dtype=np.bool_)

    if "is_binary" in reference.column_names:
        is_binary = np.array(
            [bool(v) if v is not None else True for v in reference.column("is_binary").to_pylist()],
            dtype=np.bool_,
        )

    key_to_id: dict[str, int] = {}
    concept_to_id: dict[int, int] = {}
    if ckpt_vocab is not None and ckpt_vocab.height > 0:
        if "canonical_key" in ckpt_vocab.columns and "code_id" in ckpt_vocab.columns:
            for k, cid in zip(
                ckpt_vocab["canonical_key"].to_list(),
                ckpt_vocab["code_id"].to_list(),
                strict=True,
            ):
                ic = int(cid)
                if 0 <= ic < vocab_size:
                    key_to_id[str(k)] = ic
        if "omop_concept_id" in ckpt_vocab.columns and "code_id" in ckpt_vocab.columns:
            ck_keys = (
                ckpt_vocab["canonical_key"].to_list()
                if "canonical_key" in ckpt_vocab.columns
                else [""] * ckpt_vocab.height
            )
            for k, c_id, cid in zip(
                ck_keys,
                ckpt_vocab["omop_concept_id"].to_list(),
                ckpt_vocab["code_id"].to_list(),
                strict=True,
            ):
                # Never let qualitative OMOP:<cid>:VAL:<vcid> overwrite numeric/plain concepts
                if ":VAL:" in str(k):
                    continue
                if c_id is not None and int(c_id) > 0:
                    ic = int(cid)
                    if 0 <= ic < vocab_size:
                        concept_to_id[int(c_id)] = ic

    cov_ids = reference.column("covariate_id").to_pylist()
    cov_keys = [str(v) for v in cov_ids]
    concept_ids = (
        reference.column("concept_id").to_pylist()
        if "concept_id" in reference.column_names
        else [None] * n_cols
    )
    value_concept_ids = (
        reference.column("value_concept_id").to_pylist()
        if "value_concept_id" in reference.column_names
        else [None] * n_cols
    )
    cov_names = (
        [str(v) if v is not None else "" for v in reference.column("covariate_name").to_pylist()]
        if "covariate_name" in reference.column_names
        else [""] * n_cols
    )

    age_years_cols: set[int] = set()
    age_group_midpoints: dict[int, float] = {}
    male_cols: set[int] = set()
    female_cols: set[int] = set()

    for j in range(n_cols):
        c_val = concept_ids[j]
        name_l = cov_names[j].strip().lower()
        ic_omop = (
            int(c_val)
            if (c_val is not None and (not isinstance(c_val, float) or math.isfinite(c_val)))
            else None
        )

        # Detect standard prognos / FeatureExtraction demographic columns
        if (ic_omop == _PROGNOS_AGE_YEARS_CONCEPT_ID and not is_binary[j]) or (
            not is_binary[j] and name_l in ("age in years", "age", "age_years", "age (years)")
        ):
            age_years_cols.add(j)
        else:
            m_age = _AGE_GROUP_RE.match(cov_names[j])
            if m_age is not None and is_binary[j]:
                lo = float(m_age.group(1))
                hi = float(m_age.group(2))
                age_group_midpoints[j] = 0.5 * (lo + hi)
            elif ic_omop is not None and -130 <= ic_omop <= -100 and is_binary[j]:
                grp = -(ic_omop + 100)
                age_group_midpoints[j] = grp * 5.0 + 2.5

        if is_binary[j] and (
            ic_omop == _OMOP_MALE_CONCEPT_ID
            or name_l in ("sex = male", "gender = male", "male", "gender: male")
        ):
            male_cols.add(j)
        elif is_binary[j] and (
            ic_omop == _OMOP_FEMALE_CONCEPT_ID
            or name_l in ("sex = female", "gender = female", "female", "gender: female")
        ):
            female_cols.add(j)

        if ic_omop is not None and ic_omop > 0:
            vc_raw = value_concept_ids[j]
            vc_int = (
                int(vc_raw)
                if (vc_raw is not None and (not isinstance(vc_raw, float) or math.isfinite(vc_raw)))
                else 0
            )
            if vc_int > 0:
                qual_key = f"OMOP:{ic_omop}:VAL:{vc_int}"
                if qual_key in key_to_id:
                    col_to_code[j] = key_to_id[qual_key]
                # Never collapse an unseen qualitative value_concept_id onto bare numeric/plain cid
                continue
            if ic_omop in concept_to_id:
                col_to_code[j] = concept_to_id[ic_omop]
                continue
            omop_key = f"OMOP:{ic_omop}"
            if omop_key in key_to_id:
                col_to_code[j] = key_to_id[omop_key]
                continue
        cov_s = cov_keys[j]
        if cov_s in key_to_id:
            col_to_code[j] = key_to_id[cov_s]
        elif f"OMOP:{cov_s}" in key_to_id:
            col_to_code[j] = key_to_id[f"OMOP:{cov_s}"]

    demo = _DemographicColumns(
        age_years_cols=frozenset(age_years_cols),
        age_group_midpoints=age_group_midpoints,
        male_cols=frozenset(male_cols),
        female_cols=frozenset(female_cols),
    )
    return col_to_code, is_binary, cov_keys, demo


def _fit_column_numeric_stats(
    features: Features,
    *,
    is_binary: NDArray[np.bool_],
    cov_keys: list[str],
    demo: _DemographicColumns,
) -> dict[str, dict[str, Any]]:
    """Fit train-only robust ``(median, iqr, q_grid[21])`` stats per non-binary column."""
    n_cols = int(is_binary.size)
    buckets: dict[int, list[NDArray[np.float64]]] = {}
    events = features._events if features.has_events else None
    csr = features.to_csr()

    skip_cols = demo.age_years_cols
    non_bin = np.flatnonzero(~is_binary)
    if non_bin.size == 0:
        return {}

    # Collect dated event values (strictly causal day_offset <= 0)
    if events is not None and events.data.size > 0:
        ev_mask = (
            (~is_binary[events.indices]) & (events.day_offsets <= 0) & np.isfinite(events.data)
        )
        if np.any(ev_mask):
            cols_e = events.indices[ev_mask]
            vals_e = events.data[ev_mask].astype(np.float64, copy=False)
            order = np.argsort(cols_e, kind="stable")
            cols_s = cols_e[order]
            vals_s = vals_e[order]
            u_cols, idx = np.unique(cols_s, return_index=True)
            splits = np.split(vals_s, idx[1:])
            for c_id, arr in zip(u_cols.tolist(), splits, strict=True):
                if c_id not in skip_cols:
                    buckets.setdefault(int(c_id), []).append(arr)

    # Collect non-event CSR values (or all CSR values when events is None)
    if csr.data.size > 0:
        csr_mask = (~is_binary[csr.indices]) & np.isfinite(csr.data)
        if events is not None:
            csr_mask &= ~events.event_columns[csr.indices]
        if np.any(csr_mask):
            cols_c = csr.indices[csr_mask]
            vals_c = csr.data[csr_mask].astype(np.float64, copy=False)
            order = np.argsort(cols_c, kind="stable")
            cols_s = cols_c[order]
            vals_s = vals_c[order]
            u_cols, idx = np.unique(cols_s, return_index=True)
            splits = np.split(vals_s, idx[1:])
            for c_id, arr in zip(u_cols.tolist(), splits, strict=True):
                if c_id not in skip_cols:
                    buckets.setdefault(int(c_id), []).append(arr)

    q_probs_fit = quantile_grid_probs("tail_refined")
    stats: dict[str, dict[str, Any]] = {}
    for col_j, chunks in buckets.items():
        if not (0 <= col_j < n_cols):
            continue
        vals = np.concatenate(chunks) if len(chunks) > 1 else chunks[0]
        if vals.size == 0:
            continue
        q25, med_v, q75 = np.quantile(vals, [0.25, 0.50, 0.75])
        q_grid = np.quantile(vals, q_probs_fit)
        med = float(med_v)
        iqr = float(q75 - q25)
        if not math.isfinite(iqr) or iqr <= 1e-9:
            std = float(np.std(vals))
            iqr = std * _IQR_TO_STD if (math.isfinite(std) and std > 1e-9) else 1.0
        stats[cov_keys[col_j]] = {
            "median": med,
            "iqr": iqr,
            "q_grid": [float(x) for x in q_grid.tolist()],
        }
    return stats


def _open_store_splits(
    store_dir: Path,
    allowed_splits: tuple[SplitName, ...] = ("train", "tuning", "held_out"),
) -> list[TimelineStore]:
    """Open either a multi-split TimelineStore root or a single split directory."""
    if (store_dir / "codes.npy").exists():
        if store_dir.name not in ("train", "tuning", "held_out"):
            raise DataError(f"Unsupported TimelineStore split directory name: {store_dir.name!r}")
        if store_dir.name not in allowed_splits:
            raise DataError(
                f"TimelineStore split {store_dir.name!r} excluded by "
                f"allowed_splits={allowed_splits}"
            )
        return [TimelineStore(store_dir.parent, store_dir.name)]
    stores: list[TimelineStore] = []
    for sp in allowed_splits:
        if (store_dir / sp / "codes.npy").exists():
            stores.append(TimelineStore(store_dir, sp))
    if not stores:
        raise DataError(
            f"No TimelineStore splits found under {store_dir} for allowed_splits={allowed_splits}"
        )
    return stores


def _load_row_lookup(
    lookup_path: Path, *, strict_before_index: bool = False
) -> dict[int, tuple[int, int]]:
    """Load ``row_id -> (subject_id, prediction_time_sec)`` from a Parquet table."""
    if not lookup_path.exists():
        raise DataError(f"row_lookup_path does not exist: {lookup_path}")
    df = pl.read_parquet(lookup_path)
    if "row_id" not in df.columns or "subject_id" not in df.columns:
        raise DataError(
            f"row_lookup_path {lookup_path} must contain 'row_id' and 'subject_id' columns"
        )
    t_col = next(
        (c for c in ("prediction_time_sec", "prediction_time", "index_time") if c in df.columns),
        None,
    )
    if t_col is None:
        raise DataError(
            f"row_lookup_path {lookup_path} missing prediction_time / prediction_time_sec column"
        )
    dt = df.schema[t_col]
    if isinstance(dt, pl.Datetime):
        s_dt = df[t_col]
        if dt.time_zone is not None:
            s_dt = s_dt.dt.convert_time_zone("UTC").dt.replace_time_zone(None)
        p_sec = s_dt.dt.epoch(time_unit="s").cast(pl.Int64).to_list()
    elif dt == pl.Date:
        # Match cohorts.py index-day semantics: include full index day (23:59:59) when
        # strict_before_index=False (tar_start >= 1); keep 00:00:00 for strict '<' when True.
        day_end_offset = 0 if strict_before_index else 86399
        p_sec = (
            df[t_col].cast(pl.Datetime("us")).dt.epoch(time_unit="s").cast(pl.Int64)
            + day_end_offset
        ).to_list()
    else:
        p_sec = df[t_col].cast(pl.Int64).to_list()

    out: dict[int, tuple[int, int]] = {}
    for rid, sid, ts in zip(
        df["row_id"].cast(pl.Int64).to_list(),
        df["subject_id"].cast(pl.Int64).to_list(),
        p_sec,
        strict=True,
    ):
        irid = int(rid)
        if irid in out:
            raise DataError(f"Duplicate row_id={irid} in row_lookup_path {lookup_path}")
        out[irid] = (int(sid), int(ts))
    return out


class _StoreFeaturesDataset(Dataset[dict[str, Any]]):
    """Exact sub-day TimelineStore dataset indexed by ``prognos.Features.row_ids``.

    Delegates timeline construction to ``build_downstream_dataset(model_spec, ...)`` so all
    7 Apollo v2 recipes (including ``cehr_gpt``, ``ethos``, and ``delphi_2m``) use their exact
    recipe-specific tokenization and causal truncation.
    """

    def __init__(
        self,
        row_ids: NDArray[np.int64],
        *,
        model_spec: ModelSpec,
        stores: list[TimelineStore],
        row_lookup: dict[int, tuple[int, int]],
        ckpt_vocab: pl.DataFrame | None,
        max_seq_len: int,
        warn_train_split: bool = True,
        strict_before_index: bool = False,
    ) -> None:
        self.max_seq_len = int(max_seq_len)
        search_side: Literal["left", "right"] = "left" if strict_before_index else "right"
        n = int(row_ids.size)
        self._store_pos = np.empty(n, dtype=np.int32)
        self._local_pos = np.empty(n, dtype=np.int64)
        self.exact_lens = np.empty(n, dtype=np.int64)
        self._views: list[DownstreamViewDataset | None] = [None] * len(stores)

        # Group requested rows by store using O(log N) binary search (no full sid_map dict)
        per_store_rows: list[list[tuple[int, int, int, int, float, float, int]]] = [
            [] for _ in stores
        ]
        hit_train_split = False

        for i, rid in enumerate(row_ids.tolist()):
            irid = int(rid)
            if irid not in row_lookup:
                raise DataError(f"row_id={irid} missing from row_lookup_path")
            sid, p_sec = row_lookup[irid]
            found_store = -1
            loc_i = -1
            for s_i, st in enumerate(stores):
                idx = st.subject_index(sid)
                if idx >= 0:
                    found_store = s_i
                    loc_i = idx
                    break
            if found_store < 0:
                raise DataError(f"subject_id={sid} (row_id={irid}) not found in TimelineStore")
            st = stores[found_store]
            if st.split == "train":
                hit_train_split = True
            o0 = int(st.offsets[loc_i])
            o1 = int(st.offsets[loc_i + 1])
            ts = st.times_sec[o0:o1]
            ep = int(np.searchsorted(ts, p_sec, side=search_side))
            gap_min = max(0.0, float(p_sec - int(ts[ep - 1])) / SEC_PER_MIN) if ep > 0 else 0.0
            b_sec = int(st.birth_sec[loc_i])
            age_yrs = float(np.clip((float(p_sec) - float(b_sec)) / SEC_PER_YEAR, 0.0, 120.0))
            per_store_rows[found_store].append((i, sid, loc_i, ep, gap_min, age_yrs, p_sec))

        if warn_train_split and hit_train_split:
            warnings.warn(
                "apollo.bridge.prognos matched rows from TimelineStore 'train' split; ensure "
                "pretraining and downstream evaluation splits do not overlap (or pass "
                "allowed_splits=('tuning', 'held_out')).",
                UserWarning,
                stacklevel=3,
            )

        for s_i, st in enumerate(stores):
            rows_s = per_store_rows[s_i]
            if not rows_s:
                continue
            remap: NDArray[np.int32] | None = None
            if ckpt_vocab is not None and st.vocab_df is not None:
                if ckpt_vocab.height != st.vocab_df.height or (
                    "canonical_key" in ckpt_vocab.columns
                    and "canonical_key" in st.vocab_df.columns
                    and ckpt_vocab["canonical_key"].to_list()
                    != st.vocab_df["canonical_key"].to_list()
                ):
                    remap = VocabAligner.align(st.vocab_df, ckpt_vocab).site_to_ckpt

            m = len(rows_s)
            orig_idx = np.array([r[0] for r in rows_s], dtype=np.int64)
            sids = np.array([r[1] for r in rows_s], dtype=np.int64)
            subj_idx = np.array([r[2] for r in rows_s], dtype=np.int64)
            end_pos = np.array([r[3] for r in rows_s], dtype=np.int64)
            pred_gap = np.array([r[4] for r in rows_s], dtype=np.float32)
            pred_age = np.array([r[5] for r in rows_s], dtype=np.float32)
            pred_sec = np.array([r[6] for r in rows_s], dtype=np.int64)
            exact_l = np.minimum(self.max_seq_len, end_pos + 1).astype(np.int64)

            cohort = SplitCohort(
                split=st.split,
                task_type="binary",
                df=pl.DataFrame({"subject_id": sids, "prediction_time_sec": pred_sec}),
                subj_idx=subj_idx,
                end_pos=end_pos,
                pred_sec=pred_sec,
                pred_gap_min=pred_gap,
                pred_age_yrs=pred_age,
                labels=np.zeros(m, dtype=np.int8),
                event_time_days=np.zeros(m, dtype=np.float64),
                event_type=np.zeros(m, dtype=np.int8),
                exact_lens=exact_l,
            )
            view = build_downstream_dataset(
                model_spec, st, cohort, max_seq_len=self.max_seq_len, code_remap=remap
            )
            self._views[s_i] = view
            self._store_pos[orig_idx] = s_i
            self._local_pos[orig_idx] = np.arange(m, dtype=np.int64)
            self.exact_lens[orig_idx] = view.exact_lens

    def __len__(self) -> int:
        return int(self._local_pos.size)

    def __getitem__(self, index: int) -> dict[str, Any]:
        s_i = int(self._store_pos[index])
        loc_j = int(self._local_pos[index])
        view = self._views[s_i]
        assert view is not None
        item = view[loc_j]
        item["row_index"] = int(index)
        return item


class _PrognosFeaturesDataset(Dataset[dict[str, Any]]):
    """Portable causal timeline dataset built directly from ``prognos.extend.Features``."""

    def __init__(
        self,
        features: Features,
        *,
        model_spec: ModelSpec,
        ckpt_vocab: pl.DataFrame | None,
        max_seq_len: int,
        numeric_stats: dict[str, dict[str, Any]],
    ) -> None:
        if model_spec.recipe_name not in _STANDALONE_SUPPORTED_RECIPES:
            raise SpecError(
                f"Standalone prognos.Features mode does not support tokenized recipe "
                f"{model_spec.recipe_name!r} (supported: {sorted(_STANDALONE_SUPPORTED_RECIPES)}). "
                "Provide both store_dir and row_lookup_path to run CEHR-GPT, ETHOS, or Delphi-2M "
                "through their exact TimelineStore v2 downstream views."
            )
        self.max_seq_len = int(max_seq_len)
        self.col_to_code, self.is_binary, self.cov_keys, self.demo = _parse_reference_metadata(
            features.reference, ckpt_vocab, model_spec.vocab_size
        )
        self._demo_skip_cols = frozenset(
            c for c in self.demo.all_demo_cols() if int(self.col_to_code[c]) == UNK_ID
        )
        # Pre-resolve per-column numeric scalers into fast arrays/lists
        n_cols = int(self.is_binary.size)
        self._has_scale = np.zeros(n_cols, dtype=np.bool_)
        self._med = np.zeros(n_cols, dtype=np.float64)
        self._scale = np.ones(n_cols, dtype=np.float64)
        self._q_grids: list[NDArray[np.float64] | None] = [None] * n_cols
        for j, k in enumerate(self.cov_keys):
            st = numeric_stats.get(k)
            if st is not None and not self.is_binary[j]:
                self._has_scale[j] = True
                self._med[j] = float(st["median"])
                # Match TimelineStoreBuilder/ingest_omop IQR scaling: num_z = (x - med) / iqr
                self._scale[j] = max(float(st["iqr"]), 1e-6)
                self._q_grids[j] = np.asarray(st["q_grid"], dtype=np.float64)

        self.csr = features.to_csr()
        self.events = features._events if features.has_events else None
        self.n_rows = int(features.n_rows)

        budget = max(1, self.max_seq_len - 1)
        lens = np.empty(self.n_rows, dtype=np.int64)
        for i in range(self.n_rows):
            n_tok = 0
            r0 = int(self.csr.indptr[i])
            r1 = int(self.csr.indptr[i + 1])
            if self.events is not None:
                for col_j, val in zip(
                    self.csr.indices[r0:r1].tolist(), self.csr.data[r0:r1].tolist(), strict=True
                ):
                    if self.events.event_columns[col_j] or col_j in self._demo_skip_cols:
                        continue
                    v_f = float(val)
                    if not math.isfinite(v_f):
                        continue
                    if self.is_binary[col_j] and v_f == 0.0:
                        continue
                    n_tok += 1
                e0 = int(self.events.indptr[i])
                e1 = int(self.events.indptr[i + 1])
                for col_j, val, d_off in zip(
                    self.events.indices[e0:e1].tolist(),
                    self.events.data[e0:e1].tolist(),
                    self.events.day_offsets[e0:e1].tolist(),
                    strict=True,
                ):
                    if int(d_off) > 0 or col_j in self._demo_skip_cols:
                        continue
                    v_f = float(val)
                    if not math.isfinite(v_f):
                        continue
                    if self.is_binary[col_j] and v_f == 0.0:
                        continue
                    n_tok += 1
            else:
                for col_j, val in zip(
                    self.csr.indices[r0:r1].tolist(), self.csr.data[r0:r1].tolist(), strict=True
                ):
                    if col_j in self._demo_skip_cols:
                        continue
                    v_f = float(val)
                    if not math.isfinite(v_f):
                        continue
                    if self.is_binary[col_j] and v_f == 0.0:
                        continue
                    n_tok += 1
            lens[i] = 1 + min(budget, n_tok)
        self.exact_lens = lens

    def _scale_numeric(self, col_j: int, v_f: float) -> tuple[float, float, float]:
        if self.is_binary[col_j]:
            return 0.0, 0.0, 0.0
        if not self._has_scale[col_j]:
            # Unseen non-binary covariate with no training distribution: emit neutral missing flag
            return 0.0, 0.5, 0.0
        zc = float(
            max(-20.0, min(20.0, (v_f - float(self._med[col_j])) / float(self._scale[col_j])))
        )
        qg = self._q_grids[col_j]
        assert qg is not None
        q_probs = q_probs_for_grid_len(int(qg.size))
        q_hi = float(np.interp(v_f, qg, q_probs))
        q_lo = float(np.interp(-v_f, -qg[::-1], q_probs[::-1]))
        qc = float(np.clip(0.5 * (q_lo + q_hi), 0.0, 1.0))
        return zc, qc, 1.0

    def __len__(self) -> int:
        return self.n_rows

    def __getitem__(self, index: int) -> dict[str, Any]:
        budget = max(1, self.max_seq_len - 1)
        codes_l: list[int] = []
        days_l: list[int] = []
        z_l: list[float] = []
        q_l: list[float] = []
        hv_l: list[float] = []

        r0 = int(self.csr.indptr[index])
        r1 = int(self.csr.indptr[index + 1])
        r_cols = self.csr.indices[r0:r1].tolist()
        r_vals = self.csr.data[r0:r1].tolist()

        # Extract OMOP Demographics covariates (age in years, 5-year age group, male/female)
        age_yrs: float | None = None
        age_grp_yrs: float | None = None
        is_male = 0.0
        is_female = 0.0
        for col_j, val in zip(r_cols, r_vals, strict=True):
            v_f = float(val)
            if not math.isfinite(v_f):
                continue
            if col_j in self.demo.age_years_cols:
                age_yrs = float(np.clip(v_f, 0.0, 120.0))
            elif col_j in self.demo.age_group_midpoints and v_f != 0.0:
                age_grp_yrs = self.demo.age_group_midpoints[col_j]
            elif col_j in self.demo.male_cols and v_f != 0.0:
                is_male = 1.0
            elif col_j in self.demo.female_cols and v_f != 0.0:
                is_female = 1.0
        resolved_age = (
            age_yrs if age_yrs is not None else (age_grp_yrs if age_grp_yrs is not None else 50.0)
        )

        if self.events is not None:
            e0 = int(self.events.indptr[index])
            e1 = int(self.events.indptr[index + 1])
            ev_cols = self.events.indices[e0:e1].tolist()
            ev_vals = self.events.data[e0:e1].tolist()
            ev_days = self.events.day_offsets[e0:e1].tolist()
            causal_days = [int(d) for d in ev_days if int(d) <= 0]
            min_day = min(causal_days) if causal_days else 0

            # Static non-event covariates anchored at the earliest causal day
            for col_j, val in zip(r_cols, r_vals, strict=True):
                if self.events.event_columns[col_j] or col_j in self._demo_skip_cols:
                    continue
                v_f = float(val)
                if not math.isfinite(v_f):
                    continue
                if self.is_binary[col_j] and v_f == 0.0:
                    continue
                zc, qc, hv = self._scale_numeric(col_j, v_f)
                codes_l.append(int(self.col_to_code[col_j]))
                days_l.append(min_day)
                z_l.append(zc)
                q_l.append(qc)
                hv_l.append(hv)

            # Dated events (strictly causal: ignore any positive day_offset if ever present)
            for col_j, val, d_off in zip(ev_cols, ev_vals, ev_days, strict=True):
                if int(d_off) > 0 or col_j in self._demo_skip_cols:
                    continue
                v_f = float(val)
                if not math.isfinite(v_f):
                    continue
                if self.is_binary[col_j] and v_f == 0.0:
                    continue
                zc, qc, hv = self._scale_numeric(col_j, v_f)
                codes_l.append(int(self.col_to_code[col_j]))
                days_l.append(int(d_off))
                z_l.append(zc)
                q_l.append(qc)
                hv_l.append(hv)
        else:
            for col_j, val in zip(r_cols, r_vals, strict=True):
                if col_j in self._demo_skip_cols:
                    continue
                v_f = float(val)
                if not math.isfinite(v_f):
                    continue
                if self.is_binary[col_j] and v_f == 0.0:
                    continue
                zc, qc, hv = self._scale_numeric(col_j, v_f)
                codes_l.append(int(self.col_to_code[col_j]))
                days_l.append(0)
                z_l.append(zc)
                q_l.append(qc)
                hv_l.append(hv)

        # Ensure strict chronological ordering before budget truncation and delta/time diffs
        if len(days_l) > 1 and any(days_l[i] > days_l[i + 1] for i in range(len(days_l) - 1)):
            order_d = sorted(range(len(days_l)), key=days_l.__getitem__)
            codes_l = [codes_l[k] for k in order_d]
            days_l = [days_l[k] for k in order_d]
            z_l = [z_l[k] for k in order_d]
            q_l = [q_l[k] for k in order_d]
            hv_l = [hv_l[k] for k in order_d]

        n_dropped = 0
        prior_span_min = 0.0
        if len(codes_l) > budget:
            n_dropped = len(codes_l) - budget
            first_dropped_day = days_l[0]
            first_kept_day = days_l[-budget]
            prior_span_min = max(0.0, float(first_kept_day - first_dropped_day) * 1440.0)
            codes_l = codes_l[-budget:]
            days_l = days_l[-budget:]
            z_l = z_l[-budget:]
            q_l = q_l[-budget:]
            hv_l = hv_l[-budget:]

        n_clin = len(codes_l)
        code_out = np.empty(n_clin + 1, dtype=np.int64)
        code_out[0] = BOS_ID
        q_out = np.zeros(n_clin + 1, dtype=np.float32)
        z_out = np.zeros(n_clin + 1, dtype=np.float32)
        hv_out = np.zeros(n_clin + 1, dtype=np.float32)
        dz_out = np.zeros(n_clin + 1, dtype=np.float32)
        hp_out = np.zeros(n_clin + 1, dtype=np.float32)
        age_out = np.full(n_clin + 1, resolved_age, dtype=np.float32)
        dt_out = np.zeros(n_clin + 1, dtype=np.float32)
        t_out = np.zeros(n_clin + 1, dtype=np.float32)
        ts_pos = np.zeros(n_clin + 1, dtype=np.int64)
        is_pref = np.zeros(n_clin + 1, dtype=bool)
        is_pref[0] = True

        pred_gap_min = 0.0
        if n_clin > 0:
            code_out[1:] = np.asarray(codes_l, dtype=np.int64)
            q_out[1:] = np.asarray(q_l, dtype=np.float32)
            z_out[1:] = np.asarray(z_l, dtype=np.float32)
            hv_out[1:] = np.asarray(hv_l, dtype=np.float32)
            d_arr_i64 = np.asarray(days_l, dtype=np.int64)
            dz_c, hp_c = compute_causal_within_code_delta(
                code_out[1:], d_arr_i64 * 86400, z_out[1:], hv_out[1:]
            )
            dz_out[1:] = dz_c
            hp_out[1:] = hp_c
            d_arr = d_arr_i64.astype(np.float64)
            age_clin = np.clip(resolved_age + d_arr / 365.25, 0.0, 120.0).astype(np.float32)
            age_out[0] = age_clin[0]
            age_out[1:] = age_clin
            t_clin = np.clip((d_arr - d_arr[0]) * 1440.0, 0.0, 1e8).astype(np.float32)
            dt_clin = np.zeros(n_clin, dtype=np.float32)
            if n_clin > 1:
                dt_clin[1:] = np.clip((d_arr[1:] - d_arr[:-1]) * 1440.0, 0.0, 1e8).astype(
                    np.float32
                )
            t_out[1:] = t_clin
            dt_out[1:] = dt_clin
            ts_pos[1:] = 1 + np.cumsum(dt_clin > 0.0, dtype=np.int64)
            pred_gap_min = float(np.clip(-d_arr[-1] * 1440.0, 0.0, 1e8))

        p_feats = np.array(
            [
                is_male,
                is_female,
                float(np.clip(float(age_out[0]) / 100.0, 0.0, 1.2)),
                float(math.log1p(n_dropped) / 10.0) if n_dropped > 0 else 0.0,
                float(math.log1p(prior_span_min) / 15.0) if n_dropped > 0 else 0.0,
            ],
            dtype=np.float32,
        )
        return {
            "code": code_out,
            "num_q": q_out,
            "num_z": z_out,
            "has_num": hv_out,
            "delta_z": dz_out,
            "has_prev": hp_out,
            "age_yrs": age_out,
            "dt_min": dt_out,
            "time_min": t_out,
            "ts_pos_id": ts_pos,
            "is_prefix": is_pref,
            "patient_feats": p_feats,
            "row_index": int(index),
            "pred_gap_min": pred_gap_min,
            "pred_age_yrs": float(np.clip(resolved_age, 0.0, 120.0)),
        }


def _make_dataset(
    features: Features,
    *,
    model_spec: ModelSpec,
    ckpt_vocab: pl.DataFrame | None,
    max_seq_len: int,
    numeric_stats: dict[str, dict[str, Any]],
    stores: list[TimelineStore] | None,
    row_lookup: dict[int, tuple[int, int]] | None,
    warn_train_split: bool = True,
    strict_before_index: bool = False,
) -> _StoreFeaturesDataset | _PrognosFeaturesDataset:
    if (stores is None) != (row_lookup is None):
        raise SpecError("store_dir and row_lookup_path must either both be set or both be None")
    if stores is not None and row_lookup is not None:
        return _StoreFeaturesDataset(
            features.row_ids,
            model_spec=model_spec,
            stores=stores,
            row_lookup=row_lookup,
            ckpt_vocab=ckpt_vocab,
            max_seq_len=max_seq_len,
            warn_train_split=warn_train_split,
            strict_before_index=strict_before_index,
        )
    return _PrognosFeaturesDataset(
        features,
        model_spec=model_spec,
        ckpt_vocab=ckpt_vocab,
        max_seq_len=max_seq_len,
        numeric_stats=numeric_stats,
    )


@torch.no_grad()
def _predict_dataset(
    clf: DownstreamClassifier,
    ds: _StoreFeaturesDataset | _PrognosFeaturesDataset,
    *,
    pack_tokens: int,
    device: torch.device,
) -> NDArray[np.float64]:
    clf.eval()
    n = len(ds)
    if n == 0:
        return (
            np.zeros(0, dtype=np.float64)
            if clf.task_type == "binary"
            else np.zeros((0, 2, clf.n_surv_bins), dtype=np.float64)
        )
    out = (
        np.zeros(n, dtype=np.float64)
        if clf.task_type == "binary"
        else np.zeros((n, 2, clf.n_surv_bins), dtype=np.float64)
    )
    seen = np.zeros(n, dtype=bool)
    min_pack = ((int(np.max(ds.exact_lens)) + 127) // 128) * 128
    eff_pack = max(128, max(int(pack_tokens), min_pack))
    sampler = PackedBatchSampler(ds.exact_lens, pack_tokens=eff_pack, shuffle=False)
    collate = functools.partial(collate_packed, fixed_total_len=eff_pack, strict_no_drop=True)
    loader = DataLoader(ds, batch_sampler=sampler, num_workers=0, collate_fn=collate)
    for batch in loader:
        bg = batch.to(device)
        logits = clf.forward_logits(bg, frozen_backbone=True)
        rn = batch.row_indices.numpy()
        if clf.task_type == "binary":
            out[rn] = torch.sigmoid(logits).cpu().numpy().astype(np.float64)
        else:
            out[rn] = logits.float().cpu().numpy().astype(np.float64)
        seen[rn] = True
    if not bool(seen.all()):
        raise DataError(f"Missing {int((~seen).sum())} rows during prognos bridge inference")
    return out


class FittedApolloEstimator(FittedEstimator):
    """Fitted state for ``ApolloBinaryEstimator`` and ``ApolloSurvivalEstimator``."""

    def __init__(
        self,
        *,
        clf: DownstreamClassifier,
        ckpt_vocab: pl.DataFrame | None,
        outcome_type: OutcomeType,
        mode: Literal["ep_probe", "ft"],
        checkpoint_dir: str,
        store_dir: str | None,
        row_lookup_path: str | None,
        allowed_splits: tuple[SplitName, ...],
        max_seq_len: int,
        pack_tokens: int,
        bundle_backbone: bool,
        device: torch.device,
        numeric_stats: dict[str, dict[str, Any]] | None = None,
        surv_edges: NDArray[np.float64] | None = None,
        baseline_recal: tuple[float, float] = (0.0, 0.0),
        binary_temp: float = 1.0,
        best_rounds: int | None = None,
        row_lookup_sha256: str | None = None,
        checkpoint_sha256: str | None = None,
        strict_before_index: bool = False,
        cached_stores: list[TimelineStore] | None = None,
        cached_row_lookup: dict[int, tuple[int, int]] | None = None,
    ) -> None:
        self._clf = clf
        self._ckpt_vocab = ckpt_vocab
        self._outcome_type: OutcomeType = outcome_type
        self._mode = mode
        self._checkpoint_dir = checkpoint_dir
        self._store_dir = store_dir
        self._row_lookup_path = row_lookup_path
        self._allowed_splits = tuple(allowed_splits)
        self._max_seq_len = int(max_seq_len)
        self._pack_tokens = int(pack_tokens)
        self._bundle_backbone = bool(bundle_backbone)
        self._device = device
        self._numeric_stats: dict[str, dict[str, Any]] = dict(numeric_stats or {})
        self._surv_edges = None if surv_edges is None else surv_edges.astype(np.float64)
        self._baseline_recal: tuple[float, float] = (
            float(baseline_recal[0]),
            float(baseline_recal[1]),
        )
        self._binary_temp = float(binary_temp)
        self._best_rounds = best_rounds
        self._row_lookup_sha256 = row_lookup_sha256
        self._checkpoint_sha256 = checkpoint_sha256
        self._strict_before_index = bool(strict_before_index)
        self._cached_stores = cached_stores
        self._cached_row_lookup = cached_row_lookup

    @property
    def best_rounds(self) -> int | None:
        """Best epoch count selected by validation early stopping, if any."""
        return self._best_rounds

    def with_store(
        self,
        store_dir: str | os.PathLike[str],
        row_lookup_path: str | os.PathLike[str],
        *,
        allowed_splits: tuple[SplitName, ...] | None = None,
        strict_before_index: bool | None = None,
    ) -> FittedApolloEstimator:
        """Explicitly bind this fitted estimator to a new external-validation TimelineStore."""
        s_dir = Path(store_dir)
        l_fp = Path(row_lookup_path)
        splits = self._allowed_splits if allowed_splits is None else tuple(allowed_splits)
        strict_idx = (
            self._strict_before_index if strict_before_index is None else bool(strict_before_index)
        )
        stores = _open_store_splits(s_dir, allowed_splits=splits)
        lookup = _load_row_lookup(l_fp, strict_before_index=strict_idx)
        return FittedApolloEstimator(
            clf=self._clf,
            ckpt_vocab=self._ckpt_vocab,
            outcome_type=self._outcome_type,
            mode=self._mode,
            checkpoint_dir=self._checkpoint_dir,
            store_dir=str(s_dir),
            row_lookup_path=str(l_fp),
            allowed_splits=splits,
            max_seq_len=self._max_seq_len,
            pack_tokens=self._pack_tokens,
            bundle_backbone=self._bundle_backbone,
            device=self._device,
            numeric_stats=self._numeric_stats,
            surv_edges=self._surv_edges,
            baseline_recal=self._baseline_recal,
            binary_temp=self._binary_temp,
            best_rounds=self._best_rounds,
            row_lookup_sha256=_sha256_file(l_fp),
            checkpoint_sha256=self._checkpoint_sha256,
            strict_before_index=strict_idx,
            cached_stores=stores,
            cached_row_lookup=lookup,
        )

    def _get_store_handles(
        self,
    ) -> tuple[list[TimelineStore] | None, dict[int, tuple[int, int]] | None]:
        if (self._store_dir is None) != (self._row_lookup_path is None):
            raise SpecError("store_dir and row_lookup_path must either both be set or both be None")
        if self._store_dir is None or self._row_lookup_path is None:
            return None, None
        if self._cached_stores is None or self._cached_row_lookup is None:
            l_fp = Path(self._row_lookup_path)
            cur_sha = _sha256_file(l_fp)
            if self._row_lookup_sha256 is not None and cur_sha != self._row_lookup_sha256:
                raise DataError(
                    f"row_lookup_path {l_fp} SHA-256 mismatch against fitted estimator "
                    "(possible cross-extraction row_id collision). Call fitted.with_store(...) "
                    "to explicitly rebind to a new external-validation TimelineStore."
                )
            self._cached_stores = _open_store_splits(
                Path(self._store_dir), allowed_splits=self._allowed_splits
            )
            self._cached_row_lookup = _load_row_lookup(
                l_fp, strict_before_index=self._strict_before_index
            )
        return self._cached_stores, self._cached_row_lookup

    def predict_risk(
        self, features: Features, *, horizons: Sequence[int] | None = None
    ) -> NDArray[np.float64]:
        """Predict binary probabilities ``(n_rows,)`` or monotonic survival CIF ``(n_rows, H)``."""
        stores, lookup = self._get_store_handles()
        ds = _make_dataset(
            features,
            model_spec=self._clf.model.spec,
            ckpt_vocab=self._ckpt_vocab,
            max_seq_len=self._max_seq_len,
            numeric_stats=self._numeric_stats,
            stores=stores,
            row_lookup=lookup,
            strict_before_index=self._strict_before_index,
        )
        raw = _predict_dataset(self._clf, ds, pack_tokens=self._pack_tokens, device=self._device)
        if self._outcome_type == "binary":
            p_bin = apply_temperature_probs(raw, self._binary_temp)
            return np.clip(p_bin, 0.0, 1.0).astype(np.float64)

        if horizons is None:
            raise SpecError("ApolloSurvivalEstimator.predict_risk requires explicit horizons")
        if self._surv_edges is None:
            raise CheckpointError("Missing survival interval edges on fitted Apollo survival model")

        dc1, dc2 = self._baseline_recal
        if abs(dc1) > 1e-9 or abs(dc2) > 1e-9:
            raw = apply_baseline_hazard_recalibration(raw, dc1, dc2)

        h_arr = np.asarray(list(horizons), dtype=np.float64)
        if not np.all(np.isfinite(h_arr)) or bool(np.any(h_arr < 0.0)):
            raise SpecError(f"horizons must be finite and non-negative, got {list(horizons)!r}")
        n_rows = int(features.n_rows)
        n_h = int(h_arr.size)
        if n_rows == 0 or n_h == 0:
            return np.zeros((n_rows, n_h), dtype=np.float64)

        order = np.argsort(h_arr, kind="stable")
        sorted_h = h_arr[order]
        cols = [
            np.clip(
                hazards_to_cif(
                    raw,
                    self._surv_edges,
                    horizon=float(h),
                    cause=1,
                    extrapolate=True,
                ),
                0.0,
                1.0,
            )
            for h in sorted_h.tolist()
        ]
        mat_sorted = np.stack(cols, axis=1)
        # Enforce strict numerical non-decreasing monotonicity along sorted horizons
        mat_sorted = np.maximum.accumulate(mat_sorted, axis=1)
        out = np.empty_like(mat_sorted)
        out[:, order] = mat_sorted
        return out.astype(np.float64)

    def save(self, directory: str | os.PathLike[str]) -> None:
        """Persist fitted adapter (and backbone when fine-tuned/bundled) with zero pickle."""
        od = Path(directory)
        od.mkdir(parents=True, exist_ok=True)
        has_backbone = bool(self._bundle_backbone or self._mode == "ft")
        if has_backbone:
            save_checkpoint(
                self._clf.model,
                od / "backbone",
                vocab_df=self._ckpt_vocab,
                extra_meta={"saved_by": "apollo.bridge.prognos"},
            )
        pool = self._clf.ep_pool or self._clf.s4_pool or self._clf.v3_pool
        if pool is None:
            raise CheckpointError("FittedApolloEstimator requires an EP pooling head")
        save_adapter_state(
            self._clf.probe_head_modules(),
            od,
            meta={
                "outcome_type": self._outcome_type,
                "mode": self._mode,
                "best_rounds": self._best_rounds,
                "recipe_name": self._clf.model.spec.recipe_name,
            },
        )
        meta = {
            "schema": "apollo.prognos_fitted/1.1",
            "outcome_type": self._outcome_type,
            "task_type": self._clf.task_type,
            "mode": self._mode,
            "readout": self._clf.readout,
            "recipe_name": self._clf.model.spec.recipe_name,
            "has_bundled_backbone": has_backbone,
            "checkpoint_name": Path(self._checkpoint_dir).name,
            "checkpoint_weights_sha256": self._checkpoint_sha256,
            "row_lookup_sha256": self._row_lookup_sha256,
            "n_queries": pool.n_queries,
            "attn_dq": pool.d_q,
            "attn_dv": pool.d_v,
            "ep_use_x0": bool(getattr(pool, "use_x0", False)),
            "n_surv_bins": self._clf.n_surv_bins,
            "surv_edges": (None if self._surv_edges is None else self._surv_edges.tolist()),
            "baseline_recal": [float(self._baseline_recal[0]), float(self._baseline_recal[1])],
            "binary_temp": float(self._binary_temp),
            "strict_before_index": bool(self._strict_before_index),
            "numeric_stats": self._numeric_stats,
            "best_rounds": self._best_rounds,
        }
        tmp = od / "apollo_fitted.json.tmp"
        tmp.write_text(json.dumps(meta, indent=2, sort_keys=True))
        tmp.replace(od / "apollo_fitted.json")


@dataclass(frozen=True, slots=True, kw_only=True)
class _ApolloBaseEstimator(Estimator):
    """Shared frozen hyperparameter specification for Apollo-backed prognos estimators."""

    validation_fraction: ClassVar[float] = 0.15

    checkpoint_dir: str
    mode: Literal["ep_probe", "ft"] = "ep_probe"
    store_dir: str | None = None
    row_lookup_path: str | None = None
    allowed_splits: tuple[SplitName, ...] = ("train", "tuning", "held_out")
    strict_before_index: bool = False
    max_seq_len: int = 2048
    pack_tokens: int = 16384
    readout: Literal["ep", "structured_ep", "numeric_ep_v3"] = "ep"
    n_queries: int = 8
    attn_dq: int = 64
    attn_dv: int = 64
    ep_use_x0: bool = False
    epochs: int = 4
    ft_epochs: int | None = None
    lr_probe: float = 1e-3
    lr_backbone: float = 1e-5
    lr_head: float = 1e-5
    lr_plr: float = 0.0
    llrd: float = 0.90
    weight_decay: float = 0.02
    l2_sp: float = 0.0
    ema_decay: float = 0.0
    post_warmup_ema: bool = False
    calibrated_early_stop: bool = False
    patience: int = 3
    bundle_backbone: bool = False
    compile_flex: bool = False
    device: str = "auto"

    def __post_init__(self) -> None:
        if self.mode not in ("ep_probe", "ft"):
            raise SpecError(f"Unsupported mode={self.mode!r}; expected 'ep_probe' or 'ft'")
        if self.readout not in ("ep", "structured_ep", "numeric_ep_v3"):
            raise SpecError(
                f"Unsupported readout={self.readout!r}; "
                "expected 'ep', 'structured_ep', or 'numeric_ep_v3'"
            )
        if (self.store_dir is None) != (self.row_lookup_path is None):
            raise SpecError("store_dir and row_lookup_path must either both be set or both be None")
        if self.max_seq_len < 4:
            raise SpecError(f"max_seq_len must be >= 4, got {self.max_seq_len}")
        if self.pack_tokens < 128:
            raise SpecError(f"pack_tokens must be >= 128, got {self.pack_tokens}")
        if self.epochs < 1:
            raise SpecError(f"epochs must be >= 1, got {self.epochs}")
        if self.ft_epochs is not None and self.ft_epochs < 0:
            raise SpecError(f"ft_epochs must be >= 0 when provided, got {self.ft_epochs}")
        if self.patience < 1:
            raise SpecError(f"patience must be >= 1, got {self.patience}")
        if self.lr_plr < 0.0:
            raise SpecError(f"lr_plr must be >= 0, got {self.lr_plr}")
        if self.l2_sp < 0.0:
            raise SpecError(f"l2_sp must be >= 0, got {self.l2_sp}")
        if not (0.0 <= self.ema_decay < 1.0):
            raise SpecError(f"ema_decay must be in [0, 1), got {self.ema_decay}")

    def with_rounds(self, rounds: int) -> _ApolloBaseEstimator:
        """Return a copy capped to ``rounds`` epochs for final refit.

        For ``mode="ep_probe"`` this sets ``epochs = max(1, rounds)``. For ``mode="ft"``,
        ``best_rounds`` uses 1-based encoding (``1 + best_ft_epoch``, satisfying ``prognos``'s
        ``best_rounds >= 1`` requirement), so ``with_rounds(rounds)`` preserves Stage-1 ``epochs``
        and sets Stage-2 ``ft_epochs = max(0, rounds - 1)`` (``rounds=1`` -> 0 FT epochs).
        """
        if self.mode == "ft":
            return dataclasses.replace(self, ft_epochs=max(0, int(rounds) - 1))
        return dataclasses.replace(self, epochs=max(1, int(rounds)))

    def _fit_impl(
        self,
        training: TrainingData,
        *,
        task_type: TaskType,
        n_surv_bins: int = 6,
        max_tar_days: float = 0.0,
        surv_edge_spacing: Literal["linear", "geometric", "quantile"] = "linear",
        recalibrate_baseline_hazard: bool = False,
    ) -> FittedApolloEstimator:
        dev = _resolve_device(self.device)
        torch.manual_seed(int(training.seed))
        np.random.seed(int(training.seed))
        if int(training.threads) > 0 and dev.type == "cpu":
            torch.set_num_threads(int(training.threads))

        model, _, ckpt_vocab = load_checkpoint(
            self.checkpoint_dir, compile_flex=self.compile_flex, device=dev
        )
        prov_fp = Path(self.checkpoint_dir) / "provenance.json"
        ckpt_sha: str | None = None
        if prov_fp.exists():
            try:
                p_doc = json.loads(prov_fp.read_text())
                if isinstance(p_doc, dict) and isinstance(p_doc.get("weights_sha256"), str):
                    ckpt_sha = str(p_doc["weights_sha256"])
            except (OSError, json.JSONDecodeError):
                ckpt_sha = None
        if ckpt_sha is None:
            ckpt_sha = checkpoint_weights_sha256(self.checkpoint_dir)
        max_len = min(int(self.max_seq_len), model.spec.max_position_embeddings)

        stores: list[TimelineStore] | None = None
        row_lookup: dict[int, tuple[int, int]] | None = None
        row_lookup_sha: str | None = None
        numeric_stats: dict[str, dict[str, Any]] = {}

        if self.store_dir is not None and self.row_lookup_path is not None:
            l_fp = Path(self.row_lookup_path)
            stores = _open_store_splits(Path(self.store_dir), allowed_splits=self.allowed_splits)
            row_lookup = _load_row_lookup(l_fp, strict_before_index=self.strict_before_index)
            row_lookup_sha = _sha256_file(l_fp)
        else:
            if model.spec.recipe_name not in _STANDALONE_SUPPORTED_RECIPES:
                raise SpecError(
                    f"Standalone prognos.Features mode does not support tokenized recipe "
                    f"{model.spec.recipe_name!r} (supported: "
                    f"{sorted(_STANDALONE_SUPPORTED_RECIPES)}). Provide both store_dir and "
                    "row_lookup_path."
                )
            col_to_code_tr, is_bin_tr, cov_keys_tr, demo_tr = _parse_reference_metadata(
                training.features.reference, ckpt_vocab, model.spec.vocab_size
            )
            # Fit local fallback stats first, then override with checkpoint general-population
            # numeric_stats.parquet whenever a column maps to a pretrained concept ID so narrow
            # disease cohorts (e.g., CKD/diabetes) never re-center abnormal labs to z=0, q=0.5.
            numeric_stats = _fit_column_numeric_stats(
                training.features, is_binary=is_bin_tr, cov_keys=cov_keys_tr, demo=demo_tr
            )
            ckpt_ns_fp = Path(self.checkpoint_dir) / "numeric_stats.parquet"
            if ckpt_ns_fp.exists():
                try:
                    ns_df = pl.read_parquet(ckpt_ns_fp)
                    if (
                        ns_df.height > 0
                        and "code_id" in ns_df.columns
                        and "median" in ns_df.columns
                        and "iqr" in ns_df.columns
                        and "q_grid" in ns_df.columns
                    ):
                        # Pick highest-n row per code_id when unit metadata is absent on Features
                        if "n" in ns_df.columns:
                            ns_df = ns_df.sort("n", descending=True)
                        by_cid: dict[int, dict[str, Any]] = {}
                        for row in ns_df.iter_rows(named=True):
                            cid = int(row["code_id"])
                            if cid not in by_cid and row["q_grid"] is not None:
                                by_cid[cid] = {
                                    "median": float(row["median"]),
                                    "iqr": float(row["iqr"]),
                                    "q_grid": [float(x) for x in row["q_grid"]],
                                }
                        for col_j, cid in enumerate(col_to_code_tr.tolist()):
                            if (
                                not is_bin_tr[col_j]
                                and col_j not in demo_tr.age_years_cols
                                and int(cid) in by_cid
                            ):
                                numeric_stats[cov_keys_tr[col_j]] = by_cid[int(cid)]
                except OSError:
                    pass

        tr_ds = _make_dataset(
            training.features,
            model_spec=model.spec,
            ckpt_vocab=ckpt_vocab,
            max_seq_len=max_len,
            numeric_stats=numeric_stats,
            stores=stores,
            row_lookup=row_lookup,
            warn_train_split=True,
            strict_before_index=self.strict_before_index,
        )
        val_ds = (
            _make_dataset(
                training.validation.features,
                model_spec=model.spec,
                ckpt_vocab=ckpt_vocab,
                max_seq_len=max_len,
                numeric_stats=numeric_stats,
                stores=stores,
                row_lookup=row_lookup,
                warn_train_split=False,
                strict_before_index=self.strict_before_index,
            )
            if training.validation is not None
            else None
        )

        y_tr = np.asarray(training.outcome, dtype=np.int8)
        dar_tr = np.asarray(training.days_at_risk, dtype=np.float64)
        if y_tr.size == 0:
            raise DataError("Empty training set passed to Apollo prognos estimator")

        surv_edges: NDArray[np.float64] | None = None
        surv_tr_t: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None
        surv_val_np: tuple[NDArray[np.float64], NDArray[np.int64], NDArray[np.int8]] | None = None
        init_log_haz: NDArray[np.float64] | None = None
        has_c2 = False

        if task_type == "competing_risk":
            # Strictly train-only TAR upper bound (zero validation leakage; ignore NaN/<=0 rows)
            if max_tar_days > 0.0:
                tar_max = float(max_tar_days)
            else:
                valid_dar = dar_tr[np.isfinite(dar_tr) & (dar_tr > 0.0)]
                if valid_dar.size == 0:
                    raise DataError(
                        "ApolloSurvivalEstimator requires at least one finite positive "
                        "days_at_risk entry in training data"
                    )
                tar_max = float(np.max(valid_dar))
            ev_t_q = (
                dar_tr[(y_tr == 1) & np.isfinite(dar_tr) & (dar_tr > 0.0)]
                if surv_edge_spacing == "quantile"
                else None
            )
            if ev_t_q is not None and ev_t_q.size < int(n_surv_bins):
                ev_t_q = dar_tr[(y_tr > 0) & np.isfinite(dar_tr) & (dar_tr > 0.0)]
            surv_edges = make_interval_edges(
                tar_max,
                n_bins=int(n_surv_bins),
                spacing=surv_edge_spacing,
                event_times=ev_t_q,
            )
            e_tr, b_tr, c_tr = compute_exposures(dar_tr, y_tr, surv_edges)
            has_c2 = bool(np.any(c_tr == 2))
            init_log_haz = marginal_log_hazards(e_tr, b_tr, c_tr)
            surv_tr_t = (
                torch.from_numpy(e_tr.astype(np.float32)).to(dev),
                torch.from_numpy(b_tr.astype(np.int64)).to(dev),
                torch.from_numpy(c_tr.astype(np.int8)).to(dev),
            )
            if training.validation is not None:
                y_va = np.asarray(training.validation.outcome, dtype=np.int8)
                dar_va = np.asarray(training.validation.days_at_risk, dtype=np.float64)
                surv_val_np = compute_exposures(dar_va, y_va, surv_edges)

        prior_p = float(np.clip(y_tr.mean(), 1e-5, 1.0 - 1e-5))
        prior_logit = math.log(prior_p / (1.0 - prior_p))
        clf = DownstreamClassifier(
            model,
            task_type=task_type,
            n_queries=self.n_queries,
            attn_dq=self.attn_dq,
            attn_dv=self.attn_dv,
            ep_use_x0=self.ep_use_x0,
            prior_logit=prior_logit,
            n_surv_bins=int(n_surv_bins),
            init_log_haz=init_log_haz,
            readout=self.readout,
        ).to(device=dev, dtype=torch.float32)

        y_tr_t = torch.from_numpy(y_tr.astype(np.float32)).to(dev)

        def loss_fn(logits: torch.Tensor, ridx: torch.Tensor) -> torch.Tensor:
            if task_type == "binary":
                return F.binary_cross_entropy_with_logits(logits, y_tr_t[ridx])
            assert surv_tr_t is not None
            return pe_competing_risk_loss_torch(
                logits,
                surv_tr_t[0][ridx],
                surv_tr_t[1][ridx],
                surv_tr_t[2][ridx],
                cause2_weight=1.0 if has_c2 else 0.0,
            )

        def eval_val_nll(preds_va: NDArray[np.float64]) -> tuple[float, float]:
            assert training.validation is not None
            if task_type == "binary":
                y_va_b = np.asarray(training.validation.outcome, dtype=np.int8)
                if self.calibrated_early_stop:
                    t_opt, ll_cal, _ = fit_temperature_binary(y_va_b, preds_va)
                    return ll_cal, t_opt
                return bce_logloss(y_va_b, preds_va), 1.0
            assert surv_val_np is not None
            has_c2_va = has_c2 or bool(np.any(surv_val_np[2] == 2))
            if self.calibrated_early_stop:
                d1, d2 = fit_baseline_hazard_recalibration(preds_va, *surv_val_np)
                lh_cal = apply_baseline_hazard_recalibration(preds_va, d1, d2)
                tot_cal, c1_cal, _ = pe_competing_risk_nll_numpy(lh_cal, *surv_val_np)
                return (tot_cal if has_c2_va else c1_cal), 1.0
            tot_nll, c1_nll, _ = pe_competing_risk_nll_numpy(preds_va, *surv_val_np)
            return (tot_nll if has_c2_va else c1_nll), 1.0

        min_pack = ((int(np.max(tr_ds.exact_lens)) + 127) // 128) * 128 if len(tr_ds) else 128
        eff_pack = max(128, max(int(self.pack_tokens), min_pack))
        head_mods = clf.probe_head_modules()
        n_ep = max(1, int(self.epochs))
        best_rounds: int | None = None
        best_binary_temp = 1.0

        # Stage 1: Frozen Null-Key EP probing
        for p in clf.model.parameters():
            p.requires_grad = False
        head_params = [p for m in head_mods for p in m.parameters() if p.requires_grad]
        opt_p = torch.optim.AdamW(
            _split_decay_groups(head_mods, lr=self.lr_probe, weight_decay=self.weight_decay),
            betas=(0.9, 0.95),
            fused=(dev.type == "cuda"),
        )
        sampler = PackedBatchSampler(
            tr_ds.exact_lens, pack_tokens=eff_pack, shuffle=True, seed=int(training.seed)
        )
        collate = functools.partial(collate_packed, fixed_total_len=eff_pack, strict_no_drop=True)
        steps_ep = max(1, len(sampler))
        tot_steps = steps_ep * n_ep
        warm = max(1, int(0.10 * tot_steps))

        best_val = float("inf")
        best_head_states: list[dict[str, torch.Tensor]] | None = None
        no_imp = 0
        step_i = 0

        for ep in range(1, n_ep + 1):
            sampler.set_epoch(ep)
            loader = DataLoader(tr_ds, batch_sampler=sampler, num_workers=0, collate_fn=collate)
            clf.model.eval()
            for mod in head_mods:
                mod.train()
            for batch in loader:
                mult = (
                    (step_i + 1) / warm
                    if step_i < warm
                    else 0.05
                    + 0.95
                    * 0.5
                    * (
                        1.0
                        + math.cos(math.pi * min(1.0, (step_i - warm) / max(1, tot_steps - warm)))
                    )
                )
                for pg in opt_p.param_groups:
                    pg["lr"] = self.lr_probe * mult
                bg = batch.to(dev)
                opt_p.zero_grad(set_to_none=True)
                loss = loss_fn(clf.forward_logits(bg, frozen_backbone=True), bg.row_indices)
                if not bool(torch.isfinite(loss).item()):
                    raise TrainingError(f"Non-finite prognos probe loss at epoch={ep}")
                loss.backward()
                gn = torch.nn.utils.clip_grad_norm_(head_params, 1.0)
                if not bool(torch.isfinite(gn).item()):
                    opt_p.zero_grad(set_to_none=True)
                    raise TrainingError(f"Non-finite prognos probe grad_norm at epoch={ep}")
                opt_p.step()
                step_i += 1

            if val_ds is not None:
                p_va = _predict_dataset(clf, val_ds, pack_tokens=eff_pack, device=dev)
                va_nll, va_temp = eval_val_nll(p_va)
                if not math.isfinite(va_nll):
                    raise TrainingError(f"Non-finite prognos probe validation NLL at epoch={ep}")
                if va_nll < best_val - 1e-5:
                    best_val = va_nll
                    best_binary_temp = va_temp
                    best_rounds = ep
                    no_imp = 0
                    best_head_states = [
                        {k: v.detach().cpu().clone() for k, v in m.state_dict().items()}
                        for m in head_mods
                    ]
                else:
                    no_imp += 1
                    if no_imp >= self.patience:
                        break

        if best_head_states is not None:
            for mod, st in zip(head_mods, best_head_states, strict=True):
                mod.load_state_dict(st, strict=True)

        # Optional Stage 2: Warm-started LLRD fine-tuning with optional L2-SP / EMA / cal-NLL
        if self.mode == "ft":
            n_ft = n_ep if self.ft_epochs is None else int(self.ft_epochs)
            if val_ds is not None:
                # 1-based encoding for prognos (best_rounds >= 1): 1 => 0 FT epochs, 1+k => k FT
                best_rounds = 1
            if n_ft > 0:
                for p in clf.parameters():
                    p.requires_grad = True
                use_l2_sp = self.l2_sp > 0.0
                opt_ft = build_llrd_optimizer(
                    clf,
                    lr_backbone=self.lr_backbone,
                    lr_head=self.lr_head,
                    llrd=self.llrd,
                    weight_decay=self.weight_decay,
                    lr_plr=self.lr_plr if self.lr_plr > 0.0 else None,
                    backbone_weight_decay=0.0 if use_l2_sp else self.weight_decay,
                )
                l2_sp_groups: list[
                    tuple[dict[str, Any], list[torch.Tensor], list[torch.Tensor]]
                ] = []
                if use_l2_sp:
                    bb_anchor: dict[int, torch.Tensor] = {}
                    for name, p in clf.model.named_parameters():
                        is_emb = (
                            "code_emb" in name or "tail_emb" in name or "tail_scale" in name
                        )
                        is_bias = name.endswith(".bias") or name.endswith("_bias") or name == "bias"
                        is_scale = "x0_res_scale" in name or "x0_in_scale" in name
                        if (
                            p.requires_grad
                            and p.ndim >= 2
                            and not is_emb
                            and not is_bias
                            and not is_scale
                        ):
                            bb_anchor[id(p)] = p.detach().clone()
                    for pg in opt_ft.param_groups:
                        ps = [p for p in pg["params"] if id(p) in bb_anchor]
                        if ps:
                            l2_sp_groups.append((pg, ps, [bb_anchor[id(p)] for p in ps]))

                use_ema = self.ema_decay > 0.0
                ema_shadow: dict[str, torch.Tensor] | None = (
                    {
                        k: v.detach().clone()
                        for k, v in clf.state_dict().items()
                        if v.is_floating_point()
                    }
                    if use_ema
                    else None
                )
                base_lrs = [float(pg["lr"]) for pg in opt_ft.param_groups]
                best_ft_state = {k: v.detach().cpu().clone() for k, v in clf.state_dict().items()}
                tot_ft_steps = steps_ep * n_ft
                warm_ft = max(1, int(0.10 * tot_ft_steps))
                ft_step = 0
                ft_no_imp = 0
                for ep in range(1, n_ft + 1):
                    sampler.set_epoch(100 + ep)
                    loader = DataLoader(
                        tr_ds, batch_sampler=sampler, num_workers=0, collate_fn=collate
                    )
                    clf.train()
                    for batch in loader:
                        mult = (
                            (ft_step + 1) / warm_ft
                            if ft_step < warm_ft
                            else 0.05
                            + 0.95
                            * 0.5
                            * (
                                1.0
                                + math.cos(
                                    math.pi
                                    * min(1.0, (ft_step - warm_ft) / max(1, tot_ft_steps - warm_ft))
                                )
                            )
                        )
                        for pg, blr in zip(opt_ft.param_groups, base_lrs, strict=True):
                            pg["lr"] = blr * mult
                        bg = batch.to(dev)
                        opt_ft.zero_grad(set_to_none=True)
                        loss = loss_fn(
                            clf.forward_logits(bg, frozen_backbone=False), bg.row_indices
                        )
                        if not bool(torch.isfinite(loss).item()):
                            raise TrainingError(f"Non-finite prognos FT loss at epoch={ep}")
                        loss.backward()
                        gn = torch.nn.utils.clip_grad_norm_(clf.parameters(), 1.0)
                        if not bool(torch.isfinite(gn).item()):
                            opt_ft.zero_grad(set_to_none=True)
                            raise TrainingError(f"Non-finite prognos FT grad_norm at epoch={ep}")
                        opt_ft.step()
                        if use_l2_sp and l2_sp_groups:
                            with torch.no_grad():
                                for pg, ps, p0s in l2_sp_groups:
                                    step_sp = min(0.5, float(pg["lr"]) * self.l2_sp)
                                    if step_sp > 0.0:
                                        for p, p0 in zip(ps, p0s, strict=True):
                                            p.lerp_(p0, step_sp)
                        ft_step += 1
                        if use_ema and ema_shadow is not None:
                            if self.post_warmup_ema and ft_step <= warm_ft:
                                with torch.no_grad():
                                    for k, v in clf.state_dict().items():
                                        if k in ema_shadow:
                                            ema_shadow[k].copy_(v.detach())
                            else:
                                ema_step = (ft_step - warm_ft) if self.post_warmup_ema else ft_step
                                d_eff = min(self.ema_decay, (1.0 + ema_step) / (10.0 + ema_step))
                                with torch.no_grad():
                                    for k, v in clf.state_dict().items():
                                        if k in ema_shadow:
                                            ema_shadow[k].lerp_(v.detach(), 1.0 - d_eff)

                    if val_ds is not None:
                        live_backup: dict[str, torch.Tensor] | None = None
                        if use_ema and ema_shadow is not None:
                            live_backup = {
                                k: v.detach().clone()
                                for k, v in clf.state_dict().items()
                                if k in ema_shadow
                            }
                            with torch.no_grad():
                                sd_cur = clf.state_dict()
                                for k, v_ema in ema_shadow.items():
                                    sd_cur[k].copy_(v_ema)
                        p_va = _predict_dataset(clf, val_ds, pack_tokens=eff_pack, device=dev)
                        va_nll, va_temp = eval_val_nll(p_va)
                        if not math.isfinite(va_nll):
                            raise TrainingError(
                                f"Non-finite prognos FT validation NLL at epoch={ep}"
                            )
                        if va_nll < best_val - 1e-5:
                            best_val = va_nll
                            best_binary_temp = va_temp
                            best_rounds = 1 + ep
                            ft_no_imp = 0
                            best_ft_state = {
                                k: v.detach().cpu().clone() for k, v in clf.state_dict().items()
                            }
                        else:
                            ft_no_imp += 1
                        if live_backup is not None:
                            with torch.no_grad():
                                sd_cur = clf.state_dict()
                                for k, v_live in live_backup.items():
                                    sd_cur[k].copy_(v_live)
                        if ep >= max(1, math.ceil(0.65 * n_ft)) and ft_no_imp >= self.patience:
                            break
                if val_ds is not None:
                    clf.load_state_dict(best_ft_state, strict=True)
                elif use_ema and ema_shadow is not None:
                    with torch.no_grad():
                        sd_cur = clf.state_dict()
                        for k, v_ema in ema_shadow.items():
                            sd_cur[k].copy_(v_ema)

        clf.eval()
        baseline_recal = (0.0, 0.0)
        if val_ds is None and (
            (task_type == "binary" and self.calibrated_early_stop)
            or (task_type == "competing_risk" and recalibrate_baseline_hazard)
        ):
            warnings.warn(
                "apollo.bridge.prognos skipped post-hoc calibration (binary temperature / "
                "baseline hazard recalibration) because training.validation is None.",
                UserWarning,
                stacklevel=2,
            )
        if (
            task_type == "competing_risk"
            and recalibrate_baseline_hazard
            and val_ds is not None
            and surv_val_np is not None
        ):
            p_va_best = _predict_dataset(clf, val_ds, pack_tokens=eff_pack, device=dev)
            baseline_recal = fit_baseline_hazard_recalibration(p_va_best, *surv_val_np)

        return FittedApolloEstimator(
            clf=clf,
            ckpt_vocab=ckpt_vocab,
            outcome_type=self.outcome_type,
            mode=self.mode,
            checkpoint_dir=self.checkpoint_dir,
            store_dir=self.store_dir,
            row_lookup_path=self.row_lookup_path,
            allowed_splits=self.allowed_splits,
            max_seq_len=max_len,
            pack_tokens=eff_pack,
            bundle_backbone=self.bundle_backbone,
            device=dev,
            numeric_stats=numeric_stats,
            surv_edges=surv_edges,
            baseline_recal=baseline_recal,
            binary_temp=best_binary_temp if self.calibrated_early_stop else 1.0,
            best_rounds=best_rounds,
            row_lookup_sha256=row_lookup_sha,
            checkpoint_sha256=ckpt_sha,
            strict_before_index=self.strict_before_index,
            cached_stores=stores,
            cached_row_lookup=row_lookup,
        )

    def load_fitted(self, directory: str | os.PathLike[str]) -> FittedApolloEstimator:
        """Reload a fitted Apollo estimator saved by ``FittedApolloEstimator.save``."""
        od = Path(directory)
        meta_fp = od / "apollo_fitted.json"
        if not meta_fp.exists():
            raise CheckpointError(f"Missing apollo_fitted.json in {od}")
        try:
            meta = json.loads(meta_fp.read_text())
        except (OSError, json.JSONDecodeError) as exc:
            raise CheckpointError(f"Malformed apollo_fitted.json in {od}: {exc}") from exc
        if not isinstance(meta, dict):
            raise CheckpointError(
                f"Malformed apollo_fitted.json in {od}: expected JSON object, got "
                f"{type(meta).__name__}"
            )

        try:
            task_type: TaskType = meta["task_type"]
            outcome_type: OutcomeType = meta["outcome_type"]
            mode_val: Literal["ep_probe", "ft"] = meta["mode"]
            readout_val = str(meta.get("readout", "ep"))
            if readout_val not in ("ep", "structured_ep", "numeric_ep_v3"):
                raise CheckpointError(f"Unsupported readout={readout_val!r} in {od}")
            n_queries = int(meta["n_queries"])
            attn_dq = int(meta["attn_dq"])
            attn_dv = int(meta["attn_dv"])
            ep_use_x0 = bool(meta["ep_use_x0"])
            n_surv_bins = int(meta["n_surv_bins"])
        except (KeyError, TypeError, ValueError) as exc:
            raise CheckpointError(f"Invalid apollo_fitted.json schema in {od}: {exc}") from exc

        dev = _resolve_device(self.device)
        if meta.get("has_bundled_backbone"):
            backbone_dir = od / "backbone"
            if not backbone_dir.exists():
                raise CheckpointError(
                    f"Saved estimator in {od} expects a bundled fine-tuned backbone at "
                    f"{backbone_dir}, but the directory is missing"
                )
        else:
            backbone_dir = Path(self.checkpoint_dir)
        model, _, ckpt_vocab = load_checkpoint(
            backbone_dir, compile_flex=self.compile_flex, device=dev
        )
        saved_ckpt_sha = meta.get("checkpoint_weights_sha256")
        if saved_ckpt_sha and not meta.get("has_bundled_backbone"):
            prov_fp = backbone_dir / "provenance.json"
            cur_ckpt_sha: str | None = None
            if prov_fp.exists():
                try:
                    p_doc = json.loads(prov_fp.read_text())
                    if isinstance(p_doc, dict) and isinstance(p_doc.get("weights_sha256"), str):
                        cur_ckpt_sha = str(p_doc["weights_sha256"])
                except (OSError, json.JSONDecodeError):
                    cur_ckpt_sha = None
            if cur_ckpt_sha is None:
                cur_ckpt_sha = checkpoint_weights_sha256(backbone_dir)
            if cur_ckpt_sha != saved_ckpt_sha:
                raise CheckpointError(
                    f"Backbone checkpoint at {backbone_dir} SHA-256 does not match fitted adapter "
                    f"metadata in {od}"
                )

        clf = DownstreamClassifier(
            model,
            task_type=task_type,
            n_queries=n_queries,
            attn_dq=attn_dq,
            attn_dv=attn_dv,
            ep_use_x0=ep_use_x0,
            n_surv_bins=n_surv_bins,
            readout=readout_val,
        ).to(device=dev, dtype=torch.float32)
        expected_adapter_meta = {
            "outcome_type": outcome_type,
            "mode": mode_val,
        }
        if not load_adapter_state(
            clf.probe_head_modules(), od, expected_meta=expected_adapter_meta
        ):
            raise CheckpointError(f"Failed to restore head_state.safetensors from {od}")
        clf.eval()
        raw_edges = meta.get("surv_edges")
        surv_edges = None if raw_edges is None else np.asarray(raw_edges, dtype=np.float64)
        raw_recal = meta.get("baseline_recal")
        baseline_recal = (
            (float(raw_recal[0]), float(raw_recal[1]))
            if isinstance(raw_recal, list) and len(raw_recal) == 2
            else (0.0, 0.0)
        )
        binary_temp = float(meta.get("binary_temp", 1.0))
        numeric_stats = dict(meta.get("numeric_stats") or {})
        saved_lookup_sha = meta.get("row_lookup_sha256")
        if saved_lookup_sha is not None and self.row_lookup_path is not None:
            l_fp = Path(self.row_lookup_path)
            if not l_fp.exists():
                raise DataError(f"row_lookup_path does not exist: {l_fp}")
            if _sha256_file(l_fp) != saved_lookup_sha:
                raise DataError(
                    f"row_lookup_path {l_fp} SHA-256 mismatch against saved estimator in {od}. "
                    "Load with matching row_lookup_path or rebind explicitly via "
                    "fitted.with_store(store_dir, row_lookup_path)."
                )
        return FittedApolloEstimator(
            clf=clf,
            ckpt_vocab=ckpt_vocab,
            outcome_type=meta["outcome_type"],
            mode=meta["mode"],
            checkpoint_dir=str(backbone_dir),
            store_dir=self.store_dir,
            row_lookup_path=self.row_lookup_path,
            allowed_splits=self.allowed_splits,
            max_seq_len=min(int(self.max_seq_len), model.spec.max_position_embeddings),
            pack_tokens=int(self.pack_tokens),
            bundle_backbone=bool(meta.get("has_bundled_backbone", False)),
            device=dev,
            numeric_stats=numeric_stats,
            surv_edges=surv_edges,
            baseline_recal=baseline_recal,
            binary_temp=binary_temp,
            best_rounds=meta.get("best_rounds"),
            row_lookup_sha256=saved_lookup_sha,
            checkpoint_sha256=saved_ckpt_sha,
            strict_before_index=bool(meta.get("strict_before_index", self.strict_before_index)),
        )


@register("apollo.ApolloBinaryEstimator")
@dataclass(frozen=True, slots=True, kw_only=True)
class ApolloBinaryEstimator(_ApolloBaseEstimator):
    """OHDSI/prognos binary-outcome Estimator backed by a pretrained Apollo v2 foundation model."""

    outcome_type: ClassVar[OutcomeType] = "binary"

    def fit(self, training: TrainingData) -> FittedApolloEstimator:
        """Fit a Null-Key EP probe (or warm-started LLRD fine-tune) on binary ``TrainingData``."""
        return self._fit_impl(training, task_type="binary")


@register("apollo.ApolloSurvivalEstimator")
@dataclass(frozen=True, slots=True, kw_only=True)
class ApolloSurvivalEstimator(_ApolloBaseEstimator):
    """OHDSI/prognos survival Estimator predicting monotonic multi-horizon risks."""

    outcome_type: ClassVar[OutcomeType] = "survival"

    n_surv_bins: int = 6
    max_tar_days: float = 0.0
    surv_edge_spacing: Literal["linear", "geometric", "quantile"] = "linear"
    recalibrate_baseline_hazard: bool = False

    def fit(self, training: TrainingData) -> FittedApolloEstimator:
        """Fit a piecewise-exponential survival adapter on right-censored ``TrainingData``."""
        return self._fit_impl(
            training,
            task_type="competing_risk",
            n_surv_bins=self.n_surv_bins,
            max_tar_days=self.max_tar_days,
            surv_edge_spacing=self.surv_edge_spacing,
            recalibrate_baseline_hazard=self.recalibrate_baseline_hazard,
        )


def to_arrow_predictions(
    row_ids: Sequence[int] | NDArray[np.int64],
    risk: NDArray[np.float64],
    *,
    horizons: Sequence[int] | None = None,
) -> pa.Table:
    """Export binary or multi-horizon survival predictions as an Apache Arrow table."""
    rids = np.asarray(row_ids, dtype=np.int64)
    arr = np.asarray(risk, dtype=np.float64)
    if arr.ndim == 1:
        if arr.size != rids.size:
            raise DataError(f"row_ids length ({rids.size}) != risk length ({arr.size})")
        return pa.table(
            {
                "row_id": pa.array(rids, type=pa.int64()),
                "risk": pa.array(arr, type=pa.float64()),
            }
        )
    if arr.ndim == 2:
        if horizons is None or len(horizons) != arr.shape[1]:
            raise DataError("2D survival risk array requires horizons matching axis 1")
        if arr.shape[0] != rids.size:
            raise DataError(f"row_ids length ({rids.size}) != risk rows ({arr.shape[0]})")
        h_arr = np.asarray(list(horizons), dtype=np.int64)
        return pa.table(
            {
                "row_id": pa.array(np.repeat(rids, h_arr.size), type=pa.int64()),
                "horizon_days": pa.array(np.tile(h_arr, rids.size), type=pa.int64()),
                "risk": pa.array(arr.reshape(-1), type=pa.float64()),
            }
        )
    raise DataError(f"Expected 1D or 2D risk array, got shape {arr.shape}")
