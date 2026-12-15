"""Zero-copy memory-mapped TimelineStore v2 reader, cross-site VocabAligner, and survival specs."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import numpy as np
import polars as pl
from numpy.typing import NDArray
from scipy import sparse

from apollo._kernels.suffix_min import (
    compute_open_vocab_tail_targets,
    compute_suffix_min_targets,
)
from apollo.core.errors import DataError, VocabAlignmentError
from apollo.core.specs import (
    BOS_ID,
    INF_SEC,
    SEC_PER_DAY,
    SEC_PER_MIN,
    SEC_PER_YEAR,
    SURV_DEFAULT_EDGES_DAYS,
    UNK_ID,
    SplitName,
)


def is_death_code_str(code: str) -> bool:
    """Return True if a canonical concept string denotes a terminal death event."""
    u = str(code).strip().upper()
    return (
        u in ("MEDS_DEATH", "DEATH", "OMOP_DEATH")
        or u.startswith("DEATH//")
        or u.endswith("//DEATH")
        or u.endswith(":DEATH")
    )


def compute_causal_within_code_delta(
    codes: NDArray[np.int64],
    times_sec: NDArray[np.int64],
    num_z: NDArray[np.float32],
    has_num: NDArray[np.float32],
) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
    """Compute causal within-code ``delta_z`` strictly from earlier timestamps (``t_j < t_i``).

    Order-invariant within simultaneous timestamp groups, returning ``(delta_z, has_prev)`` where
    ``delta_z[i] = asinh(z_i - z_prev(code_i)) / 3.7`` when a strictly prior numeric observation
    of ``code_i`` exists in the slice, else ``0.0``.
    """
    n = int(codes.size)
    delta_z = np.zeros(n, dtype=np.float32)
    has_prev = np.zeros(n, dtype=np.float32)
    num_idx = np.flatnonzero((has_num > 0.5) & (codes >= 3))
    k_n = int(num_idx.size)
    if k_n <= 1:
        return delta_z, has_prev

    c_n = codes[num_idx]
    t_n = times_sec[num_idx]
    z_n = num_z[num_idx].astype(np.float64, copy=False)

    order = np.lexsort((t_n, c_n))
    c_s = c_n[order]
    t_s = t_n[order]
    z_s = z_n[order]

    new_grp = np.empty(k_n, dtype=bool)
    new_grp[0] = True
    new_grp[1:] = (c_s[1:] != c_s[:-1]) | (t_s[1:] != t_s[:-1])
    grp_starts = np.flatnonzero(new_grp)
    if grp_starts.size <= 1:
        return delta_z, has_prev

    grp_cnt = np.empty(grp_starts.size, dtype=np.int64)
    grp_cnt[:-1] = grp_starts[1:] - grp_starts[:-1]
    grp_cnt[-1] = k_n - grp_starts[-1]
    grp_mean = np.add.reduceat(z_s, grp_starts) / grp_cnt
    grp_code = c_s[grp_starts]

    has_p_grp = np.zeros(grp_starts.size, dtype=bool)
    has_p_grp[1:] = grp_code[1:] == grp_code[:-1]
    if not np.any(has_p_grp):
        return delta_z, has_prev

    prev_mean_grp = np.empty_like(grp_mean)
    prev_mean_grp[0] = 0.0
    prev_mean_grp[1:] = grp_mean[:-1]

    has_p_s = np.repeat(has_p_grp, grp_cnt)
    prev_s = np.repeat(prev_mean_grp, grp_cnt)
    orig_valid = num_idx[order[has_p_s]]
    delta_z[orig_valid] = (np.arcsinh(z_s[has_p_s] - prev_s[has_p_s]) * (1.0 / 3.7)).astype(
        np.float32
    )
    has_prev[orig_valid] = 1.0
    return delta_z, has_prev


class TimelineStore:
    """Zero-copy mmap CSR reader for Apollo TimelineStore v2 (and legacy mimic_v3 shards)."""

    _MONOTONIC_CHUNK_EV: int = 16_000_000

    def __init__(
        self, root: Path | str, split: SplitName, *, verify_monotonic: bool = True
    ) -> None:
        self.root = Path(root)
        self.split: SplitName = split
        self.split_dir = self.root / split
        if not self.split_dir.exists():
            raise DataError(f"Split directory not found: {self.split_dir}")

        manifest_fp = self.root / "manifest.json"
        legacy_meta_fp = self.root / "meta.json"
        if manifest_fp.exists():
            self.manifest: dict[str, Any] = json.loads(manifest_fp.read_text())
            self.schema_version = int(self.manifest.get("schema_version", 2))
            self.vocab_size = int(self.manifest["vocab_size"])
        elif legacy_meta_fp.exists():
            self.manifest = json.loads(legacy_meta_fp.read_text())
            self.schema_version = 1
            self.vocab_size = int(self.manifest["vocab_size"])
        else:
            raise DataError(f"Neither manifest.json nor meta.json found in {self.root}")

        # Load vocabulary table if present (mandatory in v2, optional in legacy v1)
        vparq = self.root / "vocab.parquet"
        self.vocab_df: pl.DataFrame | None = pl.read_parquet(vparq) if vparq.exists() else None

        # Determine which concept IDs have train-fit numeric statistics
        nstats_parq = self.root / "numeric_stats.parquet"
        nstats_npz = self.root / "numeric_stats.npz"
        self.has_num_stats = np.zeros(self.vocab_size, dtype=bool)
        self.numeric_stats_df: pl.DataFrame | None = None
        if nstats_parq.exists():
            self.numeric_stats_df = pl.read_parquet(nstats_parq)
            if "code_id" in self.numeric_stats_df.columns and self.numeric_stats_df.height > 0:
                cids = self.numeric_stats_df["code_id"].to_numpy()
                valid = (cids >= 3) & (cids < self.vocab_size)
                self.has_num_stats[cids[valid]] = True
        elif nstats_npz.exists():
            npz = np.load(nstats_npz, allow_pickle=False)
            arr = npz["has_num_stats"].astype(bool)
            n_copy = min(self.vocab_size, arr.size)
            self.has_num_stats[:n_copy] = arr[:n_copy]

        # Required split arrays (zero-copy mmap)
        sd = self.split_dir
        self.subject_ids: NDArray[np.int64] = np.load(
            sd / "subject_ids.npy", mmap_mode="r", allow_pickle=False
        )
        self.offsets: NDArray[np.int64] = np.load(
            sd / "offsets.npy", mmap_mode="r", allow_pickle=False
        )
        self.birth_sec: NDArray[np.int64] = np.load(
            sd / "birth_sec.npy", mmap_mode="r", allow_pickle=False
        )
        self.codes: NDArray[np.int32] = np.load(sd / "codes.npy", mmap_mode="r", allow_pickle=False)
        self.times_sec: NDArray[np.int64] = np.load(
            sd / "times_sec.npy", mmap_mode="r", allow_pickle=False
        )
        self.num_val: NDArray[np.float32] = np.load(
            sd / "num_val.npy", mmap_mode="r", allow_pickle=False
        )
        self.num_z: NDArray[np.float32] = np.load(
            sd / "num_z.npy", mmap_mode="r", allow_pickle=False
        )
        self.num_q: NDArray[np.float32] = np.load(
            sd / "num_q.npy", mmap_mode="r", allow_pickle=False
        )

        # Static demographics (v2 static_cat[:, 0] == sex, or v1 static_sex)
        static_cat_fp = sd / "static_cat.npy"
        static_sex_fp = sd / "static_sex.npy"
        if static_cat_fp.exists():
            sc_arr: NDArray[np.int16] = np.load(static_cat_fp, mmap_mode="r", allow_pickle=False)
            self.static_cat: NDArray[np.int16] | None = sc_arr
            self.static_sex: NDArray[np.int16] = sc_arr[:, 0]
        elif static_sex_fp.exists():
            self.static_cat = None
            self.static_sex = np.load(static_sex_fp, mmap_mode="r", allow_pickle=False)
        else:
            self.static_cat = None
            self.static_sex = np.full(self.subject_ids.size, -1, dtype=np.int16)

        # Optional v2 arrays (zero cost when absent)
        self.obs_end_sec: NDArray[np.int64] | None = self._maybe_mmap(sd / "obs_end_sec.npy")
        self.obs_period_offsets: NDArray[np.int64] | None = self._maybe_mmap(
            sd / "obs_period_offsets.npy"
        )
        self.obs_period_spans_sec: NDArray[np.int64] | None = self._maybe_mmap(
            sd / "obs_period_spans_sec.npy"
        )
        self.death_sec: NDArray[np.int64] | None = self._maybe_mmap(sd / "death_sec.npy")
        self.unit_id: NDArray[np.int16] | None = self._maybe_mmap(sd / "unit_id.npy")
        self.time_prec: NDArray[np.uint8] | None = self._maybe_mmap(sd / "time_prec.npy")
        self.visit_offsets: NDArray[np.int64] | None = self._maybe_mmap(sd / "visit_offsets.npy")
        self.visit_id: NDArray[np.int32] | None = self._maybe_mmap(sd / "visit_id.npy")
        self.visit_type: NDArray[np.int16] | None = self._maybe_mmap(sd / "visit_type.npy")
        self.visit_span_sec: NDArray[np.int64] | None = self._maybe_mmap(sd / "visit_span_sec.npy")

        ont_fp = self.root / "ontology.npz"
        if ont_fp.exists():
            ont = np.load(ont_fp, allow_pickle=False)
            self.ontology_indptr: NDArray[np.int64] | None = ont["indptr"].astype(np.int64)
            self.ontology_ancestors: NDArray[np.int32] | None = ont["ancestors"].astype(np.int32)
            self.ontology_min_levels: NDArray[np.int16] | None = (
                ont["min_levels"].astype(np.int16) if "min_levels" in ont.files else None
            )
            self.ontology_vocab_size: int = (
                int(ont["ont_vocab_size"].item())
                if "ont_vocab_size" in ont.files
                else self.vocab_size
            )
            self.ontology_abs_omop_ids: NDArray[np.int64] | None = (
                ont["abs_omop_concept_ids"].astype(np.int64)
                if "abs_omop_concept_ids" in ont.files
                else None
            )
            self.ontology_abs_indptr: NDArray[np.int64] | None = (
                ont["abs_indptr"].astype(np.int64) if "abs_indptr" in ont.files else None
            )
            self.ontology_abs_ancestors: NDArray[np.int32] | None = (
                ont["abs_ancestors"].astype(np.int32) if "abs_ancestors" in ont.files else None
            )
        else:
            self.ontology_indptr = None
            self.ontology_ancestors = None
            self.ontology_min_levels = None
            self.ontology_vocab_size = self.vocab_size
            self.ontology_abs_omop_ids = None
            self.ontology_abs_indptr = None
            self.ontology_abs_ancestors = None

        self.n_subjects = int(self.subject_ids.size)
        self.n_events = int(self.codes.size)
        self._sorted_sids = np.asarray(self.subject_ids, dtype=np.int64)
        if self.n_subjects > 1 and not bool(
            np.all(self._sorted_sids[1:] >= self._sorted_sids[:-1])
        ):
            raise DataError(f"subject_ids in {sd} must be sorted ascending")
        # Chunked O(N) check (<16 MB peak RAM at 2B+ events) that per-subject times are monotonic
        if verify_monotonic and self.n_events > 1 and self.n_subjects > 0:
            offs = np.asarray(self.offsets, dtype=np.int64)
            internal_bounds = offs[1:-1]
            valid_b = internal_bounds[(internal_bounds > 0) & (internal_bounds < self.n_events)]
            chunk_ev = max(1, int(self._MONOTONIC_CHUNK_EV))
            for e0 in range(0, self.n_events - 1, chunk_ev):
                e1 = min(self.n_events - 1, e0 + chunk_ev)
                ts_sl = np.asarray(self.times_sec[e0 : e1 + 1], dtype=np.int64)
                decr = ts_sl[1:] < ts_sl[:-1]
                if bool(np.any(decr)):
                    b0 = int(np.searchsorted(valid_b, e0 + 1, side="left"))
                    b1 = int(np.searchsorted(valid_b, e1 + 1, side="left"))
                    if b1 > b0:
                        decr[valid_b[b0:b1] - 1 - e0] = False
                    if bool(np.any(decr)):
                        raise DataError(
                            f"times_sec in {sd} must be monotonic non-decreasing per subject"
                        )
        self._death_sec_cache: dict[tuple[int, ...], NDArray[np.int64]] = {}

    def __getstate__(self) -> dict[str, Any]:
        """Serialize only (root, split) so spawn DataLoader workers reopen zero-copy mmaps."""
        return {"root": str(self.root), "split": self.split}

    def __setstate__(self, state: dict[str, Any]) -> None:
        # Parent already validated monotonicity; avoid re-scanning 16 GB per worker per epoch
        self.__init__(state["root"], state["split"], verify_monotonic=False)

    @staticmethod
    def _maybe_mmap(path: Path) -> Any:  # noqa: ANN401
        return np.load(path, mmap_mode="r", allow_pickle=False) if path.exists() else None

    @property
    def has_visits(self) -> bool:
        """Whether this store carries structured visit spans for visit-aware views (CEHR-GPT)."""
        return self.visit_offsets is not None and self.visit_id is not None

    @property
    def has_ontology(self) -> bool:
        """Whether this store carries an OMOP/ICD ancestor CSR table (for MOTOR)."""
        return self.ontology_indptr is not None and self.ontology_ancestors is not None

    def ancestors_of(self, code_id: int) -> NDArray[np.int32]:
        """Return all ancestor ``code_id`` values for ``code_id`` (empty if no ontology)."""
        if (
            self.ontology_indptr is None
            or self.ontology_ancestors is None
            or code_id < 0
            or code_id + 1 >= self.ontology_indptr.size
        ):
            return np.zeros(0, dtype=np.int32)
        a0 = int(self.ontology_indptr[code_id])
        a1 = int(self.ontology_indptr[code_id + 1])
        return self.ontology_ancestors[a0:a1]

    def lookup_subject_indices(self, subject_ids: NDArray[np.int64]) -> NDArray[np.int64]:
        """Vectorized binary search mapping ``subject_ids`` to indices (``-1`` if absent)."""
        q = np.asarray(subject_ids, dtype=np.int64)
        idx = np.searchsorted(self._sorted_sids, q).astype(np.int64)
        in_bounds = idx < self.n_subjects
        safe_idx = np.minimum(idx, max(0, self.n_subjects - 1))
        matched = in_bounds & (self.n_subjects > 0) & (self._sorted_sids[safe_idx] == q)
        return np.where(matched, idx, -1).astype(np.int64)

    def subject_index(self, subject_id: int) -> int:
        """Return 0-based subject index via binary search, or ``-1`` if absent."""
        idx = int(np.searchsorted(self._sorted_sids, subject_id))
        if idx >= self.n_subjects or int(self._sorted_sids[idx]) != int(subject_id):
            return -1
        return idx

    def subject_obs_end_sec(self, subj_idx: int) -> int:
        """Return subject right-censoring timestamp (obs_end_sec if present, else last event)."""
        if self.obs_end_sec is not None:
            v = int(self.obs_end_sec[subj_idx])
            if v < INF_SEC // 2:
                return v
        o0 = int(self.offsets[subj_idx])
        o1 = int(self.offsets[subj_idx + 1])
        return int(self.times_sec[o1 - 1]) if o1 > o0 else 0

    def obs_end_sec_for_anchors(
        self, subj_idx: int, anc_t_sec: NDArray[np.int64]
    ) -> NDArray[np.int64]:
        """Resolve each anchor timestamp to the end of its covering observation period.

        Prevents multi-observation-period immortal-time bias across enrollment gaps whenever
        ``obs_period_offsets.npy`` and ``obs_period_spans_sec.npy`` are present.
        """
        k = int(anc_t_sec.size)
        fallback = self.subject_obs_end_sec(subj_idx)
        if (
            k == 0
            or self.obs_period_offsets is None
            or self.obs_period_spans_sec is None
            or subj_idx + 1 >= self.obs_period_offsets.size
        ):
            return np.full(k, fallback, dtype=np.int64)
        p0 = int(self.obs_period_offsets[subj_idx])
        p1 = int(self.obs_period_offsets[subj_idx + 1])
        if p1 <= p0:
            return np.full(k, fallback, dtype=np.int64)
        spans = np.asarray(self.obs_period_spans_sec[p0:p1], dtype=np.int64)
        if spans.shape[0] == 1:
            # Fast path: single observation period covering the patient
            st0, ed0 = int(spans[0, 0]), int(spans[0, 1])
            return np.where((anc_t_sec >= st0) & (anc_t_sec <= ed0), ed0, anc_t_sec).astype(
                np.int64
            )
        # Multi-period: for each anchor find max end among periods covering anc_t_sec;
        # anchors falling strictly outside all enrollment periods get 0 follow-up (anc_t_sec).
        starts = spans[:, 0]
        ends = spans[:, 1]
        covers = (anc_t_sec[:, None] >= starts[None, :]) & (anc_t_sec[:, None] <= ends[None, :])
        any_cov = np.any(covers, axis=1)
        masked_ends = np.where(covers, ends[None, :], np.iinfo(np.int64).min)
        best_end = np.max(masked_ends, axis=1)
        return np.where(any_cov, best_end, anc_t_sec).astype(np.int64)

    def detect_death_ids(self) -> list[int]:
        """Auto-detect terminal death concept IDs from manifest or vocabulary metadata."""
        found: set[int] = set()
        for key in ("death_ids", "death_code_ids"):
            vals = self.manifest.get(key)
            if isinstance(vals, list):
                for cid in vals:
                    if 3 <= int(cid) < self.vocab_size:
                        found.add(int(cid))
        if self.vocab_df is not None:
            if "is_death" in self.vocab_df.columns and "code_id" in self.vocab_df.columns:
                sub = self.vocab_df.filter(pl.col("is_death"))
                for cid in sub["code_id"].to_list():
                    if 3 <= int(cid) < self.vocab_size:
                        found.add(int(cid))
            code_col = next(
                (c for c in ("canonical_key", "code_str", "code") if c in self.vocab_df.columns),
                None,
            )
            id_col = next((c for c in ("code_id", "id") if c in self.vocab_df.columns), None)
            if code_col is not None and id_col is not None:
                for cid, tok in zip(
                    self.vocab_df[id_col].to_list(), self.vocab_df[code_col].to_list(), strict=False
                ):
                    if 3 <= int(cid) < self.vocab_size and is_death_code_str(str(tok)):
                        found.add(int(cid))
        return sorted(found)

    def get_subject_death_sec(
        self, death_ids: list[int] | tuple[int, ...] | None = None
    ) -> NDArray[np.int64]:
        """Return earliest death timestamp per subject (``INF_SEC`` if alive)."""
        if self.death_sec is not None:
            if death_ids is None:
                return np.asarray(self.death_sec, dtype=np.int64)
            manifest_dids = tuple(
                sorted(
                    {
                        int(c)
                        for c in self.manifest.get("death_ids", [])
                        if 3 <= int(c) < self.vocab_size
                    }
                )
            )
            req_dids = tuple(sorted({int(c) for c in death_ids if 3 <= int(c) < self.vocab_size}))
            if req_dids == manifest_dids:
                return np.asarray(self.death_sec, dtype=np.int64)
        ids = self.detect_death_ids() if death_ids is None else list(death_ids)
        key = tuple(sorted({int(c) for c in ids if 3 <= int(c) < self.vocab_size}))
        if key in self._death_sec_cache:
            return self._death_sec_cache[key]

        if self.death_sec is not None:
            out = np.asarray(self.death_sec, dtype=np.int64).copy()
        else:
            out = np.full(self.n_subjects, INF_SEC, dtype=np.int64)

        if key and self.n_subjects > 0:
            lut = np.zeros(self.vocab_size, dtype=bool)
            lut[list(key)] = True
            chunk_s = 16384
            for s0 in range(0, self.n_subjects, chunk_s):
                s1 = min(self.n_subjects, s0 + chunk_s)
                offs = np.asarray(self.offsets[s0 : s1 + 1], dtype=np.int64)
                e0, e1 = int(offs[0]), int(offs[-1])
                if e1 <= e0:
                    continue
                c_ch = np.asarray(self.codes[e0:e1], dtype=np.int64)
                mask = lut[np.clip(c_ch, 0, self.vocab_size - 1)]
                if not np.any(mask):
                    continue
                t_ch = np.asarray(self.times_sec[e0:e1], dtype=np.int64)
                lens = np.diff(offs)
                subj_of_ev = np.repeat(np.arange(s0, s1, dtype=np.int64), lens)
                np.minimum.at(out, subj_of_ev[mask], t_ch[mask])
        self._death_sec_cache[key] = out
        return out

    def compute_unique_patient_freq(self) -> NDArray[np.int64]:
        """Exact unique-patient frequency per vocabulary concept ID (chunked O(N) NumPy)."""
        pf = np.zeros(self.vocab_size, dtype=np.int64)
        if self.n_subjects == 0:
            return pf
        chunk_s = 8192
        shift = max(20, math.ceil(math.log2(max(2, self.vocab_size + 1))))
        mask_c = (1 << shift) - 1
        for s0 in range(0, self.n_subjects, chunk_s):
            s1 = min(self.n_subjects, s0 + chunk_s)
            offs = np.asarray(self.offsets[s0 : s1 + 1], dtype=np.int64)
            e0, e1 = int(offs[0]), int(offs[-1])
            if e1 <= e0:
                continue
            lens = np.diff(offs)
            s_local = np.repeat(np.arange(s1 - s0, dtype=np.int64), lens)
            c_ch = np.clip(np.asarray(self.codes[e0:e1], dtype=np.int64), 0, self.vocab_size - 1)
            uniq_keys = np.unique((s_local << shift) | c_ch)
            pf += np.bincount(uniq_keys & mask_c, minlength=self.vocab_size)
        pf[:3] = 0
        return pf

    def compute_unique_patient_freq_rolled(
        self,
        *,
        exclude_numeric: bool = True,
        include_abstract: bool = True,
        max_subjects: int = 500_000,
        seed: int = 42,
    ) -> tuple[NDArray[np.int64], int]:
        """Compute exact unique-patient union prevalence across leaves and ontology ancestors.

        Avoids additive double-counting across correlated sibling codes by taking per-subject
        set unions ``{code} U ancestors(code)`` via exact int32 sparse CSR matrix multiplication
        ``X @ A`` before counting patients. Streams subjects in compact chunks and uses a
        deterministic uniform subsample only above ``max_subjects``.
        """
        base_v = self.vocab_size
        v_out = self.ontology_vocab_size if (include_abstract and self.has_ontology) else base_v
        pf = np.zeros(v_out, dtype=np.int64)
        if self.n_subjects == 0:
            return pf, 0

        if self.n_subjects > max_subjects:
            rng = np.random.default_rng(seed)
            subj_ids = np.sort(rng.choice(self.n_subjects, size=int(max_subjects), replace=False))
        else:
            subj_ids = np.arange(self.n_subjects, dtype=np.int64)
        n_used = int(subj_ids.size)
        is_contiguous = n_used == self.n_subjects

        use_ont = (
            self.has_ontology
            and self.ontology_indptr is not None
            and self.ontology_ancestors is not None
        )
        # Build static int32 sparse CSR rollup matrix A of shape [base_v, v_out] with
        # A[c, a] = 1 iff a in ({c} U ancestors(c)). Int32 entries cannot overflow for base_v < 2^31
        a_csr: sparse.csr_matrix | None = None
        if use_ont and self.ontology_indptr is not None and self.ontology_ancestors is not None:
            indptr = self.ontology_indptr
            ancs = self.ontology_ancestors
            n_rows = min(base_v, int(indptr.size - 1))
            row_deg = np.diff(indptr[: n_rows + 1]).astype(np.int64)
            anc_rows = np.repeat(np.arange(n_rows, dtype=np.int32), row_deg)
            anc_cols = ancs[: int(indptr[n_rows])].astype(np.int32)
            keep_e = (anc_rows >= 3) & (anc_cols >= 3) & (anc_cols < v_out)
            self_ids = np.arange(3, base_v, dtype=np.int32)
            all_r = np.concatenate([self_ids, anc_rows[keep_e]])
            all_c = np.concatenate([self_ids, anc_cols[keep_e]])
            a_csr = sparse.coo_matrix(
                (np.ones(all_r.size, dtype=np.int32), (all_r, all_c)),
                shape=(base_v, v_out),
            ).tocsr()
            a_csr.sum_duplicates()
            a_csr.data[:] = 1

        shift = max(1, (base_v + 1).bit_length())
        mask_c = (1 << shift) - 1
        chunk_s = 16_384

        for idx0 in range(0, n_used, chunk_s):
            idx1 = min(n_used, idx0 + chunk_s)
            n_ch = idx1 - idx0
            if is_contiguous:
                offs = np.asarray(self.offsets[idx0 : idx1 + 1], dtype=np.int64)
                e0, e1 = int(offs[0]), int(offs[-1])
                if e1 <= e0:
                    continue
                lens = np.diff(offs)
                s_local = np.repeat(np.arange(n_ch, dtype=np.int64), lens)
                c_ch = np.asarray(self.codes[e0:e1], dtype=np.int64)
                if exclude_numeric:
                    q_ch = np.asarray(self.num_q[e0:e1], dtype=np.float32)
                    keep = (c_ch >= 3) & (c_ch < base_v) & (~(np.isfinite(q_ch) & (q_ch >= 0.0)))
                else:
                    keep = (c_ch >= 3) & (c_ch < base_v)
                s_local = s_local[keep]
                c_ch = c_ch[keep]
            else:
                sel = subj_ids[idx0:idx1]
                s_parts: list[NDArray[np.int64]] = []
                c_parts: list[NDArray[np.int64]] = []
                for loc_i, si in enumerate(sel.tolist()):
                    e0 = int(self.offsets[si])
                    e1 = int(self.offsets[si + 1])
                    if e1 <= e0:
                        continue
                    c_s = np.asarray(self.codes[e0:e1], dtype=np.int64)
                    if exclude_numeric:
                        q_s = np.asarray(self.num_q[e0:e1], dtype=np.float32)
                        keep_s = (c_s >= 3) & (c_s < base_v) & (~(np.isfinite(q_s) & (q_s >= 0.0)))
                    else:
                        keep_s = (c_s >= 3) & (c_s < base_v)
                    if np.any(keep_s):
                        c_k = np.unique(c_s[keep_s])
                        c_parts.append(c_k)
                        s_parts.append(np.full(c_k.size, loc_i, dtype=np.int64))
                if not c_parts:
                    continue
                s_local = np.concatenate(s_parts)
                c_ch = np.concatenate(c_parts)

            if c_ch.size == 0:
                continue
            uniq_leaf = np.unique((s_local << shift) | c_ch)
            u_s = (uniq_leaf >> shift).astype(np.int32)
            u_c = (uniq_leaf & mask_c).astype(np.int32)

            if a_csr is not None:
                x_csr = sparse.coo_matrix(
                    (np.ones(u_s.size, dtype=np.int32), (u_s, u_c)),
                    shape=(n_ch, base_v),
                ).tocsr()
                y_csr = x_csr @ a_csr
                pf += np.bincount(y_csr.indices, minlength=v_out)
            else:
                pf += np.bincount(u_c, minlength=v_out)

        pf[:3] = 0
        return pf, n_used

    def patient_prefix_features(
        self,
        subj_idx: int,
        st_eff: int,
        age_start: float,
        t_start_sec: int | None,
    ) -> NDArray[np.float32]:
        """Causal static + pre-window density covariates carried by the ``[PATIENT]`` token."""
        sex = int(self.static_sex[subj_idx])
        sex_m = 1.0 if sex == 1 else 0.0
        sex_f = 1.0 if sex == 0 else 0.0
        prior_ev = float(max(0, st_eff))
        if st_eff > 0 and t_start_sec is not None:
            off0 = int(self.offsets[subj_idx])
            t_first = int(self.times_sec[off0])
            prior_span_min = max(0.0, float(t_start_sec - t_first) / SEC_PER_MIN)
        else:
            prior_span_min = 0.0
        return np.array(
            [
                sex_m,
                sex_f,
                float(np.clip(age_start, 0.0, 120.0)) / 100.0,
                math.log1p(prior_ev) / 10.0,
                math.log1p(prior_span_min) / 15.0,
            ],
            dtype=np.float32,
        )

    def slice_continuous_v2(
        self,
        subj_idx: int,
        st: int,
        end: int,
        max_len: int,
        *,
        rng: np.random.Generator | None = None,
        permute_same_ts: bool = False,
        surv_spec: SurvivalTargetSpec | None = None,
        death_sec_arr: NDArray[np.int64] | None = None,
        code_remap: NDArray[np.int32] | None = None,
        fallback_age_yrs: float | None = None,
        rollup_ancestors: bool = False,
        dedup_same_day: bool = False,
        emit_age_days: bool = False,
        compute_delta_z: bool = True,
    ) -> dict[str, Any]:
        """Extract canonical minute-scale Unified Architecture v2 sequence with ``[PATIENT]``."""
        off0 = int(self.offsets[subj_idx])
        off1 = int(self.offsets[subj_idx + 1])
        s = off0 + st
        e = min(off1, off0 + end)
        budget = max(1, max_len - 1)
        if e - s > budget:
            s = e - budget
        st_eff = s - off0

        b_sec = int(self.birth_sec[subj_idx])
        c = np.asarray(self.codes[s:e], dtype=np.int64).copy()
        if code_remap is not None:
            c = code_remap[np.clip(c, 0, code_remap.size - 1)].astype(np.int64)
        t = np.asarray(self.times_sec[s:e], dtype=np.int64).copy()
        q = np.asarray(self.num_q[s:e], dtype=np.float32).copy()
        z = np.asarray(self.num_z[s:e], dtype=np.float32).copy()
        valid_num = np.isfinite(q) & np.isfinite(z) & (q >= 0.0)
        has_v = valid_num.astype(np.float32)
        q_clean = np.where(valid_num, np.clip(q, 0.0, 1.0), 0.0).astype(np.float32)
        z_clean = np.where(valid_num, np.clip(z, -20.0, 20.0), 0.0).astype(np.float32)

        if dedup_same_day and t.size > 1:
            # FEMR-style same-calendar-day deduplication on (day, code, numeric_decile_or_neg1)
            # keeping the first occurrence of each distinct state while preserving transitions.
            days = t // int(SEC_PER_DAY)
            dec = np.where(
                valid_num,
                np.clip(np.floor(q_clean * 10.0).astype(np.int64), 0, 9),
                -1,
            )
            seen_day: set[tuple[int, int]] = set()
            cur_day = int(days[0])
            keep_d = np.ones(t.size, dtype=bool)
            for idx_d in range(t.size):
                d_val = int(days[idx_d])
                if d_val != cur_day:
                    seen_day.clear()
                    cur_day = d_val
                key_d = (int(c[idx_d]), int(dec[idx_d]))
                if key_d in seen_day:
                    keep_d[idx_d] = False
                else:
                    seen_day.add(key_d)
            if not bool(np.all(keep_d)):
                c = c[keep_d]
                t = t[keep_d]
                q_clean = q_clean[keep_d]
                z_clean = z_clean[keep_d]
                has_v = has_v[keep_d]

        if permute_same_ts and rng is not None and t.size > 1:
            cuts = np.flatnonzero(t[1:] != t[:-1]) + 1
            starts = np.r_[0, cuts]
            ends = np.r_[cuts, t.size]
            multi = np.flatnonzero((ends - starts) > 1)
            if multi.size > 0:
                perm = np.arange(t.size, dtype=np.int64)
                for m_i in multi.tolist():
                    a0, a1 = int(starts[m_i]), int(ends[m_i])
                    perm[a0:a1] = rng.permutation(perm[a0:a1])
                c = c[perm]
                q_clean = q_clean[perm]
                z_clean = z_clean[perm]
                has_v = has_v[perm]

        n_clin = t.size
        if compute_delta_z:
            dz_clin, hp_clin = compute_causal_within_code_delta(c, t, z_clean, has_v)
        else:
            dz_clin = np.zeros(n_clin, dtype=np.float32)
            hp_clin = np.zeros(n_clin, dtype=np.float32)
        t_f64 = t.astype(np.float64)
        age_yrs = (
            np.clip((t_f64 - float(b_sec)) / SEC_PER_YEAR, 0.0, 120.0).astype(np.float32)
            if n_clin
            else np.zeros(0, dtype=np.float32)
        )
        t_min = (
            np.clip((t_f64 - float(t_f64[0])) / SEC_PER_MIN, 0.0, 1e8).astype(np.float32)
            if n_clin
            else np.zeros(0, dtype=np.float32)
        )
        dt_min = np.zeros(n_clin, dtype=np.float32)
        if n_clin > 1:
            dt_min[1:] = np.clip((t_f64[1:] - t_f64[:-1]) / SEC_PER_MIN, 0.0, 1e8).astype(
                np.float32
            )

        ts_pos_clin = (
            1 + np.cumsum(dt_min > 0.0, dtype=np.int64) if n_clin else np.zeros(0, dtype=np.int64)
        )
        t0_age = (
            float(age_yrs[0])
            if n_clin
            else (
                float(np.clip(fallback_age_yrs, 0.0, 120.0))
                if fallback_age_yrs is not None
                else 0.0
            )
        )
        p_feats = self.patient_prefix_features(
            subj_idx, st_eff, t0_age, int(t[0]) if n_clin else None
        )

        code_out = np.empty(n_clin + 1, dtype=np.int64)
        code_out[0] = BOS_ID
        code_out[1:] = c

        q_out = np.zeros(n_clin + 1, dtype=np.float32)
        z_out = np.zeros(n_clin + 1, dtype=np.float32)
        hv_out = np.zeros(n_clin + 1, dtype=np.float32)
        dz_out = np.zeros(n_clin + 1, dtype=np.float32)
        hp_out = np.zeros(n_clin + 1, dtype=np.float32)
        age_out = np.empty(n_clin + 1, dtype=np.float32)
        dt_min_out = np.zeros(n_clin + 1, dtype=np.float32)
        t_min_out = np.zeros(n_clin + 1, dtype=np.float32)
        ts_pos_out = np.zeros(n_clin + 1, dtype=np.int64)
        is_pref = np.zeros(n_clin + 1, dtype=bool)
        is_pref[0] = True
        age_out[0] = t0_age

        if n_clin > 0:
            q_out[1:] = q_clean
            z_out[1:] = z_clean
            hv_out[1:] = has_v
            dz_out[1:] = dz_clin
            hp_out[1:] = hp_clin
            age_out[1:] = age_yrs
            dt_min_out[1:] = dt_min
            t_min_out[1:] = t_min
            ts_pos_out[1:] = ts_pos_clin

        out: dict[str, Any] = {
            "code": code_out,
            "num_q": q_out,
            "num_z": z_out,
            "has_num": hv_out,
            "delta_z": dz_out,
            "has_prev": hp_out,
            "age_yrs": age_out,
            "dt_min": dt_min_out,
            "time_min": t_min_out,
            "ts_pos_id": ts_pos_out,
            "is_prefix": is_pref,
            "patient_feats": p_feats,
            "pred_gap_min": 0.0,
            "pred_age_yrs": float(age_out[-1]),
        }
        if emit_age_days:
            age_d_out = np.empty(n_clin + 1, dtype=np.float32)
            if n_clin > 0:
                age_d_clin = np.clip(
                    (t_f64 - float(b_sec)) / SEC_PER_DAY, 0.0, 120.0 * 365.25
                ).astype(np.float32)
                age_d_out[0] = age_d_clin[0]
                age_d_out[1:] = age_d_clin
            else:
                age_d_out[0] = np.float32(t0_age * 365.25)
            out["age_days"] = age_d_out

        if surv_spec is not None and n_clin > 0:
            d_sec = int(death_sec_arr[subj_idx]) if death_sec_arr is not None else INF_SEC
            obs_sec = self.subject_obs_end_sec(subj_idx)
            if surv_spec.sample_gap or surv_spec.open_vocab_tail:
                rich = surv_spec.compute_chunk_targets_rich(
                    store=self,
                    subj_idx=subj_idx,
                    s=s,
                    e=e,
                    t_chunk=t,
                    death_sec_subj=d_sec,
                    obs_end_sec_subj=obs_sec,
                    rng=rng,
                    code_remap=code_remap,
                    rollup_ancestors=rollup_ancestors,
                )
                out["surv_anc_pos"] = rich["anc_pos"]
                out["surv_c_days"] = rich["c_days"]
                out["surv_next_dt"] = rich["next_dt"]
                if "anc_gap_min" in rich:
                    out["surv_anc_gap_min"] = rich["anc_gap_min"]
                if "anc_age_yrs" in rich:
                    out["surv_anc_age_yrs"] = rich["anc_age_yrs"]
                if "tail_codes" in rich:
                    out["surv_tail_codes"] = rich["tail_codes"]
                    out["surv_tail_dt"] = rich["tail_dt"]
                    if "tail_inv_p" in rich:
                        out["surv_tail_inv_p"] = rich["tail_inv_p"]
            else:
                anc_pos, anc_c_f16, next_dt_f16 = surv_spec.compute_chunk_targets(
                    store=self,
                    subj_idx=subj_idx,
                    s=s,
                    e=e,
                    t_chunk=t,
                    death_sec_subj=d_sec,
                    obs_end_sec_subj=obs_sec,
                    rng=rng,
                    code_remap=code_remap,
                    rollup_ancestors=rollup_ancestors,
                )
                out["surv_anc_pos"] = anc_pos
                out["surv_c_days"] = anc_c_f16
                out["surv_next_dt"] = next_dt_f16

        return out


@dataclass(frozen=True, slots=True)
class VocabAligner:
    """Maps concept IDs from an external site TimelineStore to a checkpoint vocabulary."""

    site_to_ckpt: NDArray[np.int32]
    matched_concepts: int
    total_site_concepts: int

    @classmethod
    def align(cls, site_vocab: pl.DataFrame, ckpt_vocab: pl.DataFrame) -> VocabAligner:
        """Build an exact ``int32`` code remapping LUT via canonical_key / omop_concept_id."""
        for name, df in (("site_vocab", site_vocab), ("ckpt_vocab", ckpt_vocab)):
            if "code_id" not in df.columns or "canonical_key" not in df.columns:
                raise VocabAlignmentError(
                    f"{name} must contain 'code_id' and 'canonical_key' columns"
                )
        ckpt_by_key: dict[str, int] = {
            str(k): int(cid)
            for cid, k in zip(
                ckpt_vocab["code_id"].to_list(), ckpt_vocab["canonical_key"].to_list(), strict=False
            )
        }
        ckpt_by_omop: dict[int, int] = {}
        if "omop_concept_id" in ckpt_vocab.columns:
            for cid, k, oid in zip(
                ckpt_vocab["code_id"].to_list(),
                ckpt_vocab["canonical_key"].to_list(),
                ckpt_vocab["omop_concept_id"].to_list(),
                strict=False,
            ):
                # Never let qualitative OMOP:<cid>:VAL:<vcid> overwrite plain/numeric concepts
                if ":VAL:" in str(k):
                    continue
                if oid is not None and int(oid) > 0:
                    ckpt_by_omop[int(oid)] = int(cid)

        max_site_id = int(site_vocab["code_id"].to_numpy().max()) if site_vocab.height > 0 else 2
        lut = np.full(max(3, max_site_id + 1), UNK_ID, dtype=np.int32)
        lut[0], lut[1], lut[2] = 0, 1, 2
        matched = 0
        has_site_omop = "omop_concept_id" in site_vocab.columns
        omop_col = (
            site_vocab["omop_concept_id"].to_list() if has_site_omop else [None] * site_vocab.height
        )
        for cid, key, oid in zip(
            site_vocab["code_id"].to_list(),
            site_vocab["canonical_key"].to_list(),
            omop_col,
            strict=False,
        ):
            ic = int(cid)
            if ic < 3:
                continue
            key_s = str(key)
            target = ckpt_by_key.get(key_s)
            # Qualitative :VAL: tokens must match exact canonical_key only (never collapse onto
            # numeric or opposite-polarity qualitative tokens sharing the same omop_concept_id).
            if target is None and ":VAL:" not in key_s and oid is not None and int(oid) > 0:
                target = ckpt_by_omop.get(int(oid))
            if target is not None:
                lut[ic] = int(target)
                matched += 1
        return cls(
            site_to_ckpt=lut,
            matched_concepts=matched,
            total_site_concepts=max(0, site_vocab.height - 3),
        )

    def recover_with_ontology(
        self,
        site_store: TimelineStore,
        *,
        ckpt_vocab: pl.DataFrame | None = None,
    ) -> VocabAligner:
        """Recover unmapped site codes via closest known checkpoint ontology ancestor.

        Matches FEMR's ``get_all_parents_recovery``: when an external site concept maps to
        ``UNK_ID`` and ``site_store`` has ``ontology.npz``, resolves it to the most specific
        (minimum ``min_level``) ancestor that exists in the checkpoint vocabulary.
        """
        if (
            not site_store.has_ontology
            or site_store.ontology_indptr is None
            or site_store.ontology_ancestors is None
        ):
            return self
        orig_lut = self.site_to_ckpt
        lut = orig_lut.copy()
        indptr = site_store.ontology_indptr
        ancs = site_store.ontology_ancestors
        lvls = site_store.ontology_min_levels
        base_n = site_store.vocab_size

        # Optional lookup from abstract site ontology IDs (via abs_omop_concept_ids) -> ckpt code_id
        abs_to_ckpt: dict[int, int] = {}
        if (
            ckpt_vocab is not None
            and site_store.ontology_abs_omop_ids is not None
            and "omop_concept_id" in ckpt_vocab.columns
            and "code_id" in ckpt_vocab.columns
        ):
            omop_to_ckpt: dict[int, int] = {}
            for cid, k, oid in zip(
                ckpt_vocab["code_id"].to_list(),
                ckpt_vocab["canonical_key"].to_list(),
                ckpt_vocab["omop_concept_id"].to_list(),
                strict=False,
            ):
                if ":VAL:" not in str(k) and oid is not None and int(oid) > 0:
                    omop_to_ckpt[int(oid)] = int(cid)
            for idx_a, oid_a in enumerate(site_store.ontology_abs_omop_ids.tolist()):
                ck = omop_to_ckpt.get(int(oid_a))
                if ck is not None and ck >= 3:
                    abs_to_ckpt[base_n + idx_a] = ck

        recovered = 0
        n_lim = min(orig_lut.size, indptr.size - 1)
        for sc in range(3, n_lim):
            if int(orig_lut[sc]) != UNK_ID:
                continue
            a0, a1 = int(indptr[sc]), int(indptr[sc + 1])
            if a1 <= a0:
                continue
            best_ckpt = -1
            best_lvl = 1 << 30
            for pos in range(a0, a1):
                aid = int(ancs[pos])
                if 3 <= aid < orig_lut.size and int(orig_lut[aid]) >= 3:
                    ck_id = int(orig_lut[aid])
                elif aid in abs_to_ckpt:
                    ck_id = abs_to_ckpt[aid]
                else:
                    continue
                lv = int(lvls[pos]) if lvls is not None else 1
                if lv < best_lvl:
                    best_lvl = lv
                    best_ckpt = ck_id
            if best_ckpt >= 3:
                lut[sc] = best_ckpt
                recovered += 1
        return VocabAligner(
            site_to_ckpt=lut,
            matched_concepts=self.matched_concepts + recovered,
            total_site_concepts=self.total_site_concepts,
        )


def build_pruned_ontology_csr(
    store: TimelineStore,
    code_to_slot: NDArray[np.int32],
    *,
    code_remap: NDArray[np.int32] | None = None,
) -> tuple[NDArray[np.int64], NDArray[np.int64]] | None:
    """Precompute a static ontology CSR retaining only ancestors with ``code_to_slot >= 0``.

    Produces bit-for-bit identical expansion to ``rollup_future_events_csr`` while eliminating
    ~98% of wasted per-chunk ancestor expansion (including numeric vitals/labs with no code-slot
    ancestors).
    """
    if (
        not store.has_ontology
        or store.ontology_indptr is None
        or store.ontology_ancestors is None
    ):
        return None
    indptr = np.asarray(store.ontology_indptr, dtype=np.int64)
    raw_anc = np.asarray(store.ontology_ancestors, dtype=np.int64)
    v_lim = int(code_to_slot.size)
    if raw_anc.size == 0:
        return np.zeros_like(indptr), np.zeros(0, dtype=np.int64)
    if code_remap is not None:
        in_lut = (raw_anc >= 0) & (raw_anc < code_remap.size)
        anc_mapped = np.where(
            in_lut,
            code_remap[np.clip(raw_anc, 0, code_remap.size - 1)],
            UNK_ID,
        ).astype(np.int64)
    else:
        anc_mapped = raw_anc
    in_vocab = (anc_mapped >= 3) & (anc_mapped < v_lim)
    anc_safe = np.where(in_vocab, anc_mapped, 0)
    keep = in_vocab & (code_to_slot[anc_safe] >= 0)
    pruned_ancs = anc_safe[keep].astype(np.int64, copy=False)
    csum = np.empty(raw_anc.size + 1, dtype=np.int64)
    csum[0] = 0
    np.cumsum(keep.astype(np.int64), out=csum[1:])
    pruned_indptr = csum[indptr]
    return pruned_indptr, pruned_ancs


def rollup_future_events_csr(
    store: TimelineStore,
    *,
    fut_codes_site: NDArray[np.int64],
    fut_codes_mapped: NDArray[np.int64],
    fut_times_sec: NDArray[np.int64],
    fut_num_q: NDArray[np.float32],
    fut_num_z: NDArray[np.float32],
    code_to_slot: NDArray[np.int32],
    code_remap: NDArray[np.int32] | None = None,
    exclude_numeric: bool = False,
    include_num_z: bool = True,
    pruned_csr: tuple[NDArray[np.int64], NDArray[np.int64]] | None = None,
) -> tuple[NDArray[np.int64], NDArray[np.int64], NDArray[np.float32], NDArray[np.float32]]:
    """Single-source-of-truth vectorized OMOP ``concept_ancestor`` rollup onto target slots.

    Supports both observed concepts and virtual abstract ontology IDs ``[base_vocab .. ont_vocab)``,
    optional cross-site ``code_remap``, FEMR's ``ValueType::NONE`` numeric exclusion filter, and
    precomputed ``pruned_csr`` for ~20-50x faster target-only expansion.
    """
    if (
        not store.has_ontology
        or store.ontology_indptr is None
        or store.ontology_ancestors is None
        or fut_codes_site.size == 0
    ):
        return fut_codes_mapped, fut_times_sec, fut_num_q, fut_num_z

    if pruned_csr is not None:
        indptr, ancs = pruned_csr
        valid_c = (fut_codes_site >= 0) & (fut_codes_site < (indptr.size - 1))
        if exclude_numeric and fut_num_q.size == fut_codes_site.size:
            valid_c = valid_c & (~(np.isfinite(fut_num_q) & (fut_num_q >= 0.0)))
        c_safe = np.where(valid_c, fut_codes_site, 0)
        a0 = indptr[c_safe]
        a1 = np.where(valid_c, indptr[c_safe + 1], a0)
        cnts = (a1 - a0).astype(np.int64)
        tot_anc = int(cnts.sum())
        if tot_anc == 0:
            return fut_codes_mapped, fut_times_sec, fut_num_q, fut_num_z
        nz = np.flatnonzero(cnts > 0)
        nz_cnts = cnts[nz]
        starts = np.repeat(a0[nz], nz_cnts)
        cum = np.cumsum(nz_cnts)
        group_start = np.repeat(cum - nz_cnts, nz_cnts)
        idx_in_anc = starts + (np.arange(tot_anc, dtype=np.int64) - group_start)
        ac_k = ancs[idx_in_anc]
        at_k = np.repeat(fut_times_sec[nz], nz_cnts)
        n_add = int(ac_k.size)
        out_z = (
            np.concatenate([fut_num_z, np.zeros(n_add, dtype=np.float32)])
            if include_num_z
            else fut_num_z
        )
        return (
            np.concatenate([fut_codes_mapped, ac_k]),
            np.concatenate([fut_times_sec, at_k]),
            np.concatenate([fut_num_q, np.full(n_add, -1.0, dtype=np.float32)]),
            out_z,
        )

    indptr = store.ontology_indptr
    ancs = store.ontology_ancestors
    v_lim = int(code_to_slot.size)
    valid_c = (fut_codes_site >= 0) & (fut_codes_site < (indptr.size - 1))
    if exclude_numeric and fut_num_q.size == fut_codes_site.size:
        valid_c = valid_c & (~(np.isfinite(fut_num_q) & (fut_num_q >= 0.0)))
    c_safe = np.where(valid_c, fut_codes_site, 0)
    a0 = indptr[c_safe]
    a1 = np.where(valid_c, indptr[c_safe + 1], a0)
    cnts = (a1 - a0).astype(np.int64)
    tot_anc = int(cnts.sum())
    if tot_anc == 0:
        return fut_codes_mapped, fut_times_sec, fut_num_q, fut_num_z

    nz = np.flatnonzero(cnts > 0)
    nz_cnts = cnts[nz]
    starts = np.repeat(a0[nz], nz_cnts)
    cum = np.cumsum(nz_cnts)
    group_start = np.repeat(cum - nz_cnts, nz_cnts)
    idx_in_anc = starts + (np.arange(tot_anc, dtype=np.int64) - group_start)
    raw_anc = ancs[idx_in_anc].astype(np.int64)
    if code_remap is not None:
        in_lut = (raw_anc >= 0) & (raw_anc < code_remap.size)
        anc_mapped = np.where(
            in_lut,
            code_remap[np.clip(raw_anc, 0, code_remap.size - 1)],
            UNK_ID,
        ).astype(np.int64)
    else:
        anc_mapped = raw_anc
    in_vocab = (anc_mapped >= 3) & (anc_mapped < v_lim)
    anc_safe = np.where(in_vocab, anc_mapped, 0)
    anc_times = np.repeat(fut_times_sec[nz], nz_cnts)
    keep_a = in_vocab & (code_to_slot[anc_safe] >= 0)
    if not np.any(keep_a):
        return fut_codes_mapped, fut_times_sec, fut_num_q, fut_num_z

    ac_k = anc_safe[keep_a]
    at_k = anc_times[keep_a]
    n_add = int(ac_k.size)
    out_z = (
        np.concatenate([fut_num_z, np.zeros(n_add, dtype=np.float32)])
        if include_num_z
        else fut_num_z
    )
    return (
        np.concatenate([fut_codes_mapped, ac_k]),
        np.concatenate([fut_times_sec, at_k]),
        np.concatenate([fut_num_q, np.full(n_add, -1.0, dtype=np.float32)]),
        out_z,
    )


@dataclass
class SurvivalTargetSpec:
    """Disjoint patient-frequency or FEMR-entropy survival target table and suffix-min extractor."""

    vocab_size: int
    target_code_ids: NDArray[np.int64]
    target_tail_ids: NDArray[np.int64]
    is_death_target: NDArray[np.bool_]
    code_to_slot: NDArray[np.int32]
    lab_to_base_slot: NDArray[np.int32]
    death_ids: tuple[int, ...]
    edges_days: tuple[float, ...] = SURV_DEFAULT_EDGES_DAYS
    max_anchors_per_doc: int = 32
    crit_z_thresh: float = 2.5
    low_q_thresh: float = 0.10
    high_q_thresh: float = 0.90
    val_quintiles: bool = False
    sample_gap: bool = False
    gap_prob: float = 0.5
    max_gap_days: float = 30.0
    open_vocab_tail: bool = False
    max_tail_pos_per_anchor: int = 8
    base_vocab_size: int = 0
    min_anchor_gap_sec: int = 0
    min_anchor_age_sec: int = 0
    daily_anchors: bool = False
    exclude_numeric_targets: bool = False
    half_open_bins: bool = False
    abs_omop_concept_ids: tuple[int, ...] = ()
    _open_vocab_mask_cache: NDArray[np.bool_] | None = field(
        default=None, init=False, repr=False, compare=False
    )
    _pruned_csr_cache: dict[
        tuple[int, int | None], tuple[NDArray[np.int64], NDArray[np.int64]] | None
    ] = field(default_factory=dict, init=False, repr=False, compare=False)

    def _get_pruned_ontology_csr(
        self, store: TimelineStore, code_remap: NDArray[np.int32] | None
    ) -> tuple[NDArray[np.int64], NDArray[np.int64]] | None:
        key = (id(store), id(code_remap) if code_remap is not None else None)
        if key not in self._pruned_csr_cache:
            self._pruned_csr_cache[key] = build_pruned_ontology_csr(
                store, self.code_to_slot, code_remap=code_remap
            )
        return self._pruned_csr_cache[key]

    @property
    def n_targets(self) -> int:
        """Total number of survival targets ``M``."""
        return int(self.target_code_ids.size)

    @property
    def n_bins(self) -> int:
        """Number of piecewise-exponential time intervals ``K``."""
        return len(self.edges_days) - 1

    @property
    def n_lab_strata(self) -> int:
        """Number of value strata per numeric lab target (5 quintiles or 4 tails)."""
        return 5 if self.val_quintiles else 4

    def open_vocab_mask(self) -> NDArray[np.bool_]:
        """Boolean mask ``[V_base]`` of non-core codes eligible for HT open-vocab survival."""
        if self._open_vocab_mask_cache is not None:
            return self._open_vocab_mask_cache
        v_base = self.base_vocab_size if self.base_vocab_size > 0 else self.vocab_size
        mask = np.ones(v_base, dtype=bool)
        mask[: min(3, v_base)] = False
        mask[self.code_to_slot[:v_base] >= 0] = False
        mask[self.lab_to_base_slot[:v_base] >= 0] = False
        for d in self.death_ids:
            if 0 <= int(d) < v_base:
                mask[int(d)] = False
        self._open_vocab_mask_cache = mask
        return mask

    def to_meta_dict(self) -> dict[str, Any]:
        """Serialize target specification metadata into JSON-compatible dict."""
        return {
            "vocab_size": int(self.vocab_size),
            "base_vocab_size": int(self.base_vocab_size),
            "target_code_ids": [int(x) for x in self.target_code_ids.tolist()],
            "target_tail_ids": [int(x) for x in self.target_tail_ids.tolist()],
            "is_death_target": [bool(x) for x in self.is_death_target.tolist()],
            "death_ids": [int(x) for x in self.death_ids],
            "edges_days": [
                "inf" if (math.isinf(float(x)) and float(x) > 0.0) else float(x)
                for x in self.edges_days
            ],
            "max_anchors_per_doc": int(self.max_anchors_per_doc),
            "crit_z_thresh": float(self.crit_z_thresh),
            "low_q_thresh": float(self.low_q_thresh),
            "high_q_thresh": float(self.high_q_thresh),
            "val_quintiles": bool(self.val_quintiles),
            "sample_gap": bool(self.sample_gap),
            "gap_prob": float(self.gap_prob),
            "max_gap_days": float(self.max_gap_days),
            "open_vocab_tail": bool(self.open_vocab_tail),
            "max_tail_pos_per_anchor": int(self.max_tail_pos_per_anchor),
            "min_anchor_gap_sec": int(self.min_anchor_gap_sec),
            "min_anchor_age_sec": int(self.min_anchor_age_sec),
            "daily_anchors": bool(self.daily_anchors),
            "exclude_numeric_targets": bool(self.exclude_numeric_targets),
            "half_open_bins": bool(self.half_open_bins),
            "abs_omop_concept_ids": [int(x) for x in self.abs_omop_concept_ids],
        }

    @classmethod
    def from_meta_dict(cls, d: dict[str, Any]) -> SurvivalTargetSpec:
        """Reconstruct a SurvivalTargetSpec from its JSON metadata dictionary."""
        if not isinstance(d, dict):
            raise DataError("SurvivalTargetSpec metadata must be a JSON object")
        for req_k in (
            "vocab_size",
            "target_code_ids",
            "target_tail_ids",
            "is_death_target",
            "edges_days",
        ):
            if req_k not in d:
                raise DataError(f"SurvivalTargetSpec metadata missing required key {req_k!r}")
        v = int(d["vocab_size"])
        if v < 3:
            raise DataError(f"SurvivalTargetSpec invalid vocab_size={v}")
        t_codes = np.array(d["target_code_ids"], dtype=np.int64)
        t_tails = np.array(d["target_tail_ids"], dtype=np.int64)
        t_death = np.array(d["is_death_target"], dtype=bool)
        if not (t_codes.size == t_tails.size == t_death.size):
            raise DataError("SurvivalTargetSpec target arrays must have identical length")
        code_to_slot = np.full(v, -1, dtype=np.int32)
        lab_to_base = np.full(v, -1, dtype=np.int32)
        for slot, (cid, tid) in enumerate(zip(t_codes.tolist(), t_tails.tolist(), strict=False)):
            if cid < 0 or cid >= v:
                raise DataError(f"SurvivalTargetSpec target_code_id={cid} out of range [0, {v})")
            if tid == 0:
                code_to_slot[cid] = slot
            elif tid == 1:
                lab_to_base[cid] = slot
        edges_parsed = tuple(
            float("inf") if (x is None or str(x).lower() in ("inf", "+inf")) else float(x)
            for x in d["edges_days"]
        )
        return cls(
            vocab_size=v,
            base_vocab_size=int(d.get("base_vocab_size", 0)),
            target_code_ids=t_codes,
            target_tail_ids=t_tails,
            is_death_target=t_death,
            code_to_slot=code_to_slot,
            lab_to_base_slot=lab_to_base,
            death_ids=tuple(int(x) for x in d.get("death_ids", ())),
            edges_days=edges_parsed,
            max_anchors_per_doc=int(d.get("max_anchors_per_doc", 32)),
            crit_z_thresh=float(d.get("crit_z_thresh", 2.5)),
            low_q_thresh=float(d.get("low_q_thresh", 0.10)),
            high_q_thresh=float(d.get("high_q_thresh", 0.90)),
            val_quintiles=bool(d.get("val_quintiles", False)),
            sample_gap=bool(d.get("sample_gap", False)),
            gap_prob=float(d.get("gap_prob", 0.5)),
            max_gap_days=float(d.get("max_gap_days", 30.0)),
            open_vocab_tail=bool(d.get("open_vocab_tail", False)),
            max_tail_pos_per_anchor=int(d.get("max_tail_pos_per_anchor", 8)),
            min_anchor_gap_sec=int(d.get("min_anchor_gap_sec", 0)),
            min_anchor_age_sec=int(d.get("min_anchor_age_sec", 0)),
            daily_anchors=bool(d.get("daily_anchors", False)),
            exclude_numeric_targets=bool(d.get("exclude_numeric_targets", False)),
            half_open_bins=bool(d.get("half_open_bins", False)),
            abs_omop_concept_ids=tuple(int(x) for x in d.get("abs_omop_concept_ids", ())),
        )

    def _select_anchor_indices(
        self,
        *,
        store: TimelineStore,
        subj_idx: int,
        s: int,
        e: int,
        t_chunk: NDArray[np.int64],
        per_ev_cens: NDArray[np.int64],
        death_sec_subj: int,
        rng: np.random.Generator | None,
    ) -> NDArray[np.int64]:
        n_clin = int(t_chunk.size)
        off0 = int(store.offsets[subj_idx])
        off1 = int(store.offsets[subj_idx + 1])

        is_ts_end = np.empty(n_clin, dtype=bool)
        if self.daily_anchors:
            day_sec = int(SEC_PER_DAY)
            days = t_chunk // day_sec
            if n_clin > 1:
                is_ts_end[:-1] = days[:-1] < days[1:]
            is_ts_end[-1] = (e == off1) or ((int(store.times_sec[e]) // day_sec) > int(days[-1]))
        else:
            if n_clin > 1:
                is_ts_end[:-1] = t_chunk[:-1] < t_chunk[1:]
            is_ts_end[-1] = (e == off1) or (int(store.times_sec[e]) > int(t_chunk[-1]))

        # Chunk-start mid-timestamp guard: if chunk starts mid-simultaneous-timestamp, suppress
        # placing an anchor on that truncated leading timestamp group.
        if s > off0 and int(store.times_sec[s - 1]) == int(t_chunk[0]):
            is_ts_end[t_chunk == t_chunk[0]] = False

        if self.daily_anchors:
            day_sec = int(SEC_PER_DAY)
            days = t_chunk // day_sec
            # Require strictly future calendar-day follow-up so partial-last-day anchors
            # cannot be admitted solely to predict dropped same-day repeats.
            elig = is_ts_end & (t_chunk < death_sec_subj) & ((per_ev_cens // day_sec) > days)
        else:
            elig = is_ts_end & (t_chunk < death_sec_subj) & ((per_ev_cens - t_chunk) > 1)
        if self.min_anchor_age_sec > 0:
            b_sec = int(store.birth_sec[subj_idx])
            age_ok = (t_chunk - b_sec) >= int(self.min_anchor_age_sec)
            if np.any(elig & age_ok):
                elig = elig & age_ok

        elig_idx = np.flatnonzero(elig)
        if elig_idx.size == 0:
            return elig_idx

        if self.min_anchor_gap_sec > 0 and elig_idx.size > 1:
            gap_s = int(self.min_anchor_gap_sec)
            kept: list[int] = [int(elig_idx[0])]
            last_t = int(t_chunk[elig_idx[0]])
            for idx_i in elig_idx[1:].tolist():
                ti = int(t_chunk[idx_i])
                if ti - last_t >= gap_s:
                    kept.append(idx_i)
                    last_t = ti
            elig_idx = np.asarray(kept, dtype=np.int64)

        n_elig = int(elig_idx.size)
        if self.max_anchors_per_doc > 0 and n_elig > int(self.max_anchors_per_doc):
            k_anc = int(self.max_anchors_per_doc)
            if rng is not None:
                return np.sort(rng.choice(elig_idx, size=k_anc, replace=False))
            return elig_idx[np.linspace(0, n_elig - 1, k_anc, dtype=np.int64)]
        return elig_idx

    def compute_chunk_targets(
        self,
        *,
        store: TimelineStore,
        subj_idx: int,
        s: int,
        e: int,
        t_chunk: NDArray[np.int64],
        death_sec_subj: int,
        obs_end_sec_subj: int,
        rng: np.random.Generator | None = None,
        code_remap: NDArray[np.int32] | None = None,
        rollup_ancestors: bool = False,
    ) -> tuple[NDArray[np.int64], NDArray[np.float32], NDArray[np.float32]]:
        """Extract true-lookahead death- & obs-period-censored survival targets for a chunk."""
        m_tot = self.n_targets
        h_max = float(self.edges_days[-1])
        n_clin = int(t_chunk.size)
        if n_clin == 0 or m_tot == 0:
            return (
                np.zeros(0, dtype=np.int64),
                np.zeros(0, dtype=np.float32),
                np.zeros((0, m_tot), dtype=np.float32),
            )

        off1 = int(store.offsets[subj_idx + 1])
        # Resolve per-event observation-period end to avoid multi-period immortal-time bias
        if store.obs_period_offsets is not None and store.obs_period_spans_sec is not None:
            per_ev_obs_end = store.obs_end_sec_for_anchors(subj_idx, t_chunk)
        else:
            per_ev_obs_end = np.full(n_clin, int(obs_end_sec_subj), dtype=np.int64)
        per_ev_cens = np.minimum(per_ev_obs_end, int(death_sec_subj))

        a_j = self._select_anchor_indices(
            store=store,
            subj_idx=subj_idx,
            s=s,
            e=e,
            t_chunk=t_chunk,
            per_ev_cens=per_ev_cens,
            death_sec_subj=death_sec_subj,
            rng=rng,
        )
        if a_j.size == 0:
            return (
                np.zeros(0, dtype=np.int64),
                np.zeros(0, dtype=np.float32),
                np.zeros((0, m_tot), dtype=np.float32),
            )

        anc_t_sec = t_chunk[a_j]
        anc_t_cens = per_ev_cens[a_j]
        max_cens_subj = int(np.max(anc_t_cens))
        # When daily_anchors=True, filter future targets strictly after calendar end-of-day
        # (23:59:59) so same-day repeats dropped by dedup_same_day never leak as future targets,
        # while still measuring dt from anc_t_sec (preserving exact dt=1.0d on date-only data).
        if self.daily_anchors:
            day_sec = int(SEC_PER_DAY)
            anc_cut = (anc_t_sec // day_sec + 1) * day_sec - 1
        else:
            anc_cut = anc_t_sec
        s_fut = s + int(np.searchsorted(store.times_sec[s:off1], int(anc_cut[0]), side="right"))
        if math.isfinite(h_max):
            max_fut_sec = min(
                max_cens_subj, int(anc_t_sec[-1]) + math.ceil(h_max * SEC_PER_DAY) + 1
            )
        else:
            max_fut_sec = max_cens_subj
        if s_fut < off1:
            ts_rem = store.times_sec[s_fut:off1]
            e_fut = s_fut + int(np.searchsorted(ts_rem, max_fut_sec, side="right"))
        else:
            e_fut = s_fut

        if e_fut > s_fut:
            fc_site = np.asarray(store.codes[s_fut:e_fut], dtype=np.int64)
            ft = np.asarray(store.times_sec[s_fut:e_fut], dtype=np.int64)
            fq = np.asarray(store.num_q[s_fut:e_fut], dtype=np.float32)
            fz = np.asarray(store.num_z[s_fut:e_fut], dtype=np.float32)
            if self.exclude_numeric_targets and fc_site.size > 0:
                non_num = ~(np.isfinite(fq) & (fq >= 0.0))
                fc_site = fc_site[non_num]
                ft = ft[non_num]
                fq = fq[non_num]
                fz = fz[non_num]
            if code_remap is not None:
                fc_mapped = code_remap[np.clip(fc_site, 0, code_remap.size - 1)].astype(np.int64)
            else:
                fc_mapped = fc_site
            fc = np.clip(fc_mapped, 0, self.code_to_slot.size - 1)
            if rollup_ancestors and fc_site.size > 0:
                fc, ft, fq, fz = rollup_future_events_csr(
                    store,
                    fut_codes_site=fc_site,
                    fut_codes_mapped=fc,
                    fut_times_sec=ft,
                    fut_num_q=fq,
                    fut_num_z=fz,
                    code_to_slot=self.code_to_slot,
                    code_remap=code_remap,
                    exclude_numeric=self.exclude_numeric_targets,
                    include_num_z=True,
                    pruned_csr=self._get_pruned_ontology_csr(store, code_remap),
                )
        else:
            fc = np.zeros(0, dtype=np.int64)
            ft = np.zeros(0, dtype=np.int64)
            fq = np.zeros(0, dtype=np.float32)
            fz = np.zeros(0, dtype=np.float32)

        c_days_f32, next_dt_f32 = compute_suffix_min_targets(
            anc_t_sec=anc_t_sec,
            t_cens_sec=anc_t_cens,
            fut_codes=fc,
            fut_times_sec=ft,
            fut_num_q=fq,
            fut_num_z=fz,
            code_to_slot=self.code_to_slot,
            lab_to_base_slot=self.lab_to_base_slot,
            n_targets=m_tot,
            h_max_days=h_max,
            crit_z_thresh=self.crit_z_thresh,
            low_q_thresh=self.low_q_thresh,
            high_q_thresh=self.high_q_thresh,
            val_quintiles=self.val_quintiles,
            anc_cut_sec=anc_cut if self.daily_anchors else None,
        )
        return (a_j + 1).astype(np.int64), c_days_f32, next_dt_f32

    def compute_chunk_targets_rich(
        self,
        *,
        store: TimelineStore,
        subj_idx: int,
        s: int,
        e: int,
        t_chunk: NDArray[np.int64],
        death_sec_subj: int,
        obs_end_sec_subj: int,
        rng: np.random.Generator | None = None,
        code_remap: NDArray[np.int32] | None = None,
        rollup_ancestors: bool = False,
    ) -> dict[str, NDArray[Any]]:
        """Apollo v4 target extraction with landmark-gap sampling and HT open-vocab tail."""
        m_tot = self.n_targets
        h_max = float(self.edges_days[-1])
        n_clin = int(t_chunk.size)
        p_max = int(self.max_tail_pos_per_anchor)

        def _empty() -> dict[str, NDArray[Any]]:
            res: dict[str, NDArray[Any]] = {
                "anc_pos": np.zeros(0, dtype=np.int64),
                "c_days": np.zeros(0, dtype=np.float32),
                "next_dt": np.zeros((0, m_tot), dtype=np.float32),
                "anc_gap_min": np.zeros(0, dtype=np.float32),
                "anc_age_yrs": np.zeros(0, dtype=np.float32),
            }
            if self.open_vocab_tail:
                res["tail_codes"] = np.zeros((0, p_max), dtype=np.int64)
                res["tail_dt"] = np.full((0, p_max), np.inf, dtype=np.float32)
                res["tail_inv_p"] = np.ones(0, dtype=np.float32)
            return res

        if n_clin == 0 or m_tot == 0:
            return _empty()

        off1 = int(store.offsets[subj_idx + 1])
        if store.obs_period_offsets is not None and store.obs_period_spans_sec is not None:
            per_ev_obs_end = store.obs_end_sec_for_anchors(subj_idx, t_chunk)
        else:
            per_ev_obs_end = np.full(n_clin, int(obs_end_sec_subj), dtype=np.int64)
        per_ev_cens = np.minimum(per_ev_obs_end, int(death_sec_subj))

        a_j = self._select_anchor_indices(
            store=store,
            subj_idx=subj_idx,
            s=s,
            e=e,
            t_chunk=t_chunk,
            per_ev_cens=per_ev_cens,
            death_sec_subj=death_sec_subj,
            rng=rng,
        )
        k_anc = int(a_j.size)
        if k_anc == 0:
            return _empty()

        anc_t_sec = t_chunk[a_j]
        anc_t_cens = per_ev_cens[a_j]
        max_cens_subj = int(np.max(anc_t_cens))
        if self.daily_anchors:
            day_sec = int(SEC_PER_DAY)
            anc_cut_r = (anc_t_sec // day_sec + 1) * day_sec - 1
        else:
            anc_cut_r = anc_t_sec
        s_fut = s + int(np.searchsorted(store.times_sec[s:off1], int(anc_cut_r[0]), side="right"))
        gap_pad_sec = math.ceil(self.max_gap_days * SEC_PER_DAY) if self.sample_gap else 0
        if math.isfinite(h_max):
            max_fut_sec = min(
                max_cens_subj,
                int(anc_t_sec[-1]) + math.ceil(h_max * SEC_PER_DAY) + gap_pad_sec + 1,
            )
        else:
            max_fut_sec = max_cens_subj
        if s_fut < off1:
            ts_rem = store.times_sec[s_fut:off1]
            e_fut = s_fut + int(np.searchsorted(ts_rem, max_fut_sec, side="right"))
        else:
            e_fut = s_fut

        if e_fut > s_fut:
            fc_site = np.asarray(store.codes[s_fut:e_fut], dtype=np.int64)
            ft = np.asarray(store.times_sec[s_fut:e_fut], dtype=np.int64)
            fq = np.asarray(store.num_q[s_fut:e_fut], dtype=np.float32)
            fz = (
                np.zeros(0, dtype=np.float32)
                if self.val_quintiles
                else np.asarray(store.num_z[s_fut:e_fut], dtype=np.float32)
            )
            if code_remap is not None:
                fc_mapped = code_remap[np.clip(fc_site, 0, code_remap.size - 1)].astype(np.int64)
            else:
                fc_mapped = fc_site
            fc = np.clip(fc_mapped, 0, self.code_to_slot.size - 1)
            fc_raw_for_tail = fc
            ft_raw_for_tail = ft
            if rollup_ancestors and fc_site.size > 0:
                fc, ft, fq, fz = rollup_future_events_csr(
                    store,
                    fut_codes_site=fc_site,
                    fut_codes_mapped=fc,
                    fut_times_sec=ft,
                    fut_num_q=fq,
                    fut_num_z=fz,
                    code_to_slot=self.code_to_slot,
                    code_remap=code_remap,
                    exclude_numeric=self.exclude_numeric_targets,
                    include_num_z=not self.val_quintiles,
                    pruned_csr=self._get_pruned_ontology_csr(store, code_remap),
                )
        else:
            fc = np.zeros(0, dtype=np.int64)
            ft = np.zeros(0, dtype=np.int64)
            fq = np.zeros(0, dtype=np.float32)
            fz = np.zeros(0, dtype=np.float32)
            fc_raw_for_tail = fc
            ft_raw_for_tail = ft

        # Zero-leakage landmark-gap sampling strictly in [0, min(t_next - t_a, t_cens - t_a, cap)]
        gap_sec = np.zeros(k_anc, dtype=np.int64)
        if self.sample_gap and rng is not None and k_anc > 0:
            if ft_raw_for_tail.size > 0:
                nxt_pos = np.searchsorted(ft_raw_for_tail, anc_t_sec, side="right")
                t_nxt = np.where(
                    nxt_pos < ft_raw_for_tail.size,
                    ft_raw_for_tail[np.minimum(nxt_pos, ft_raw_for_tail.size - 1)],
                    anc_t_cens,
                )
                t_lim = np.minimum(t_nxt, anc_t_cens)
            else:
                t_lim = anc_t_cens
            cap_sec = round(self.max_gap_days * SEC_PER_DAY)
            max_g = np.minimum(np.maximum(0, t_lim - anc_t_sec - 60), cap_sec)
            do_g = (max_g >= 60) & (rng.random(k_anc) < float(self.gap_prob))
            if np.any(do_g):
                log_lo = math.log(60.0)
                log_hi = np.log(max_g[do_g].astype(np.float64))
                u = rng.random(int(do_g.sum()))
                g_draw = np.floor(np.exp(log_lo + u * np.maximum(0.0, log_hi - log_lo))).astype(
                    np.int64
                )
                gap_sec[do_g] = np.clip(g_draw, 60, max_g[do_g])

        anc_t_star = anc_t_sec + gap_sec
        b_sec = int(store.birth_sec[subj_idx])
        anc_age_yrs = np.clip(
            (anc_t_star.astype(np.float64) - float(b_sec)) / SEC_PER_YEAR, 0.0, 120.0
        ).astype(np.float32)
        anc_gap_min = (gap_sec.astype(np.float64) / SEC_PER_MIN).astype(np.float32)

        c_days_f32, next_dt_f32 = compute_suffix_min_targets(
            anc_t_sec=anc_t_star,
            t_cens_sec=anc_t_cens,
            fut_codes=fc,
            fut_times_sec=ft,
            fut_num_q=fq,
            fut_num_z=fz,
            code_to_slot=self.code_to_slot,
            lab_to_base_slot=self.lab_to_base_slot,
            n_targets=m_tot,
            h_max_days=h_max,
            crit_z_thresh=self.crit_z_thresh,
            low_q_thresh=self.low_q_thresh,
            high_q_thresh=self.high_q_thresh,
            val_quintiles=self.val_quintiles,
            anc_cut_sec=anc_cut_r if self.daily_anchors else None,
        )
        res_out: dict[str, NDArray[Any]] = {
            "anc_pos": (a_j + 1).astype(np.int64),
            "c_days": c_days_f32,
            "next_dt": next_dt_f32,
            "anc_gap_min": anc_gap_min,
            "anc_age_yrs": anc_age_yrs,
        }
        if self.open_vocab_tail:
            tail_out = compute_open_vocab_tail_targets(
                anc_t_sec=anc_t_star,
                t_cens_sec=anc_t_cens,
                c_days_f32=c_days_f32,
                fut_codes=fc_raw_for_tail,
                fut_times_sec=ft_raw_for_tail,
                open_vocab_mask=self.open_vocab_mask(),
                h_max_days=h_max,
                max_tail_pos=p_max,
                rng=rng,
                return_inv_prob=True,
            )
            assert len(tail_out) == 3
            tc_arr, tdt_arr, tinvp_arr = tail_out
            res_out["tail_codes"] = tc_arr
            res_out["tail_dt"] = tdt_arr
            res_out["tail_inv_p"] = tinvp_arr
        return res_out


def build_survival_target_spec(
    store: TimelineStore,
    *,
    n_code_targets: int = 512,
    n_lab_targets: int = 128,
    death_ids: list[int] | None = None,
    edges_days: tuple[float, ...] = SURV_DEFAULT_EDGES_DAYS,
    max_anchors_per_doc: int = 32,
    include_numeric_in_codes: bool = False,
    rollup_ontology: bool = False,
    low_q_thresh: float = 0.10,
    high_q_thresh: float = 0.90,
    val_quintiles: bool = False,
    sample_gap: bool = False,
    open_vocab_tail: bool = False,
    selection: Literal["freq", "femr_entropy"] = "freq",
    include_abstract_ancestors: bool = False,
    min_anchor_gap_sec: int = 0,
    min_anchor_age_sec: int = 0,
    daily_anchors: bool = False,
    exclude_numeric_targets: bool = False,
    half_open_bins: bool = False,
) -> SurvivalTargetSpec:
    """Build disjoint survival target set strictly on the train split.

    Supports ``selection="freq"`` (unique-patient frequency) and ``selection="femr_entropy"``
    (exact Stanford FEMR conditional hierarchical Shannon entropy over exact unique-patient
    union counts across observed leaves and optional abstract OMOP ontology ancestors).
    """
    base_v = store.vocab_size
    use_abs = bool(
        include_abstract_ancestors
        and rollup_ontology
        and store.has_ontology
        and store.ontology_vocab_size > base_v
    )
    v = store.ontology_vocab_size if use_abs else base_v

    if rollup_ontology and store.has_ontology:
        pf_rolled, n_used = store.compute_unique_patient_freq_rolled(
            exclude_numeric=exclude_numeric_targets,
            include_abstract=use_abs,
        )
        pf_base = store.compute_unique_patient_freq()
    else:
        pf_base = store.compute_unique_patient_freq()
        pf_rolled = pf_base[:v].copy()
        n_used = max(1, store.n_subjects)

    d_ids = (
        store.detect_death_ids()
        if death_ids is None
        else [int(c) for c in death_ids if 3 <= int(c) < base_v]
    )
    death_cids = [c for c in sorted(set(d_ids)) if pf_base[c] > 0]
    death_set = set(death_cids)

    lab_pf = np.where(store.has_num_stats[:base_v], pf_base, 0)
    for c in death_set:
        lab_pf[c] = 0
    lab_cids = [int(c) for c in np.argsort(-lab_pf) if lab_pf[c] > 0][: int(n_lab_targets)]
    lab_set = set(lab_cids)

    is_num_mask = np.zeros(v, dtype=bool)
    is_num_mask[:base_v] = store.has_num_stats[:base_v]

    if selection == "femr_entropy":
        # Exact FEMR create_survival_dictionary.cc:195-214 conditional hierarchical Shannon entropy:
        #   baseline(c) = min(1.0, min_{p in ancestors(c)} P(p))
        #   w = P(c) / baseline(c)
        #   info(c) = baseline(c) * (w * ln(w) + (1 - w) * ln(1 - w))   [most negative first]
        probs = pf_rolled.astype(np.float64) / float(max(1, n_used))
        indptr = store.ontology_indptr
        ancs = store.ontology_ancestors
        abs_indptr = store.ontology_abs_indptr
        abs_ancs = store.ontology_abs_ancestors
        scored: list[tuple[float, int, int]] = []
        for cid in range(3, v):
            if cid in death_set or cid in lab_set:
                continue
            if (not include_numeric_in_codes) and is_num_mask[cid]:
                continue
            cnt = int(pf_rolled[cid])
            if cnt <= 0:
                continue
            p_c = float(probs[cid])
            baseline = 1.0
            if store.has_ontology and indptr is not None and ancs is not None:
                if cid < (indptr.size - 1):
                    a0, a1 = int(indptr[cid]), int(indptr[cid + 1])
                    if a1 > a0:
                        pa = ancs[a0:a1]
                        pa = pa[(pa >= 3) & (pa < v)]
                        if pa.size > 0:
                            pp = probs[pa]
                            pos_p = pp[pp > 0.0]
                            if pos_p.size > 0:
                                baseline = min(baseline, float(np.min(pos_p)))
                elif cid >= base_v and abs_indptr is not None and abs_ancs is not None:
                    ai = cid - base_v
                    if ai < (abs_indptr.size - 1):
                        a0, a1 = int(abs_indptr[ai]), int(abs_indptr[ai + 1])
                        if a1 > a0:
                            pa = abs_ancs[a0:a1]
                            pa = pa[(pa >= 3) & (pa < v)]
                            if pa.size > 0:
                                pp = probs[pa]
                                pos_p = pp[pp > 0.0]
                                if pos_p.size > 0:
                                    baseline = min(baseline, float(np.min(pos_p)))
            w = min(1.0, p_c / baseline) if baseline > 0.0 else 0.0
            if 0.0 < w < 1.0:
                info = baseline * (w * math.log(w) + (1.0 - w) * math.log(1.0 - w))
            else:
                info = 0.0
            scored.append((info, -cnt, cid))
        scored.sort()
        code_cids = [cid for _, _, cid in scored[: int(n_code_targets)]]
    else:
        pf = pf_rolled.copy()
        if rollup_ontology and store.has_ontology and n_used >= 20:
            # Exclude ultra-broad rolled root ancestors (>50% union prevalence) that weren't
            # already prevalent leaf concepts.
            base_pad = np.zeros(v, dtype=np.int64)
            base_pad[:base_v] = pf_base[:base_v]
            root_mask = (pf > int(0.5 * n_used)) & (pf > base_pad)
            pf = np.where(root_mask, base_pad, pf)
        code_pf = pf.copy() if include_numeric_in_codes else np.where(~is_num_mask, pf, 0)
        for c in death_set | lab_set:
            code_pf[c] = 0
        code_cids = [int(c) for c in np.argsort(-code_pf) if code_pf[c] > 0][: int(n_code_targets)]

    t_codes: list[int] = []
    t_tails: list[int] = []
    t_is_death: list[bool] = []
    code_to_slot = np.full(v, -1, dtype=np.int32)
    lab_to_base = np.full(v, -1, dtype=np.int32)

    for c in death_cids:
        code_to_slot[c] = len(t_codes)
        t_codes.append(c)
        t_tails.append(0)
        t_is_death.append(True)
    for c in code_cids:
        code_to_slot[c] = len(t_codes)
        t_codes.append(c)
        t_tails.append(0)
        t_is_death.append(False)
    lab_tail_ids = (1, 2, 3, 4, 5) if val_quintiles else (1, 2, 3, 4)
    for c in lab_cids:
        lab_to_base[c] = len(t_codes)
        for tail_id in lab_tail_ids:
            t_codes.append(c)
            t_tails.append(tail_id)
            t_is_death.append(False)

    abs_omop = (
        tuple(int(x) for x in store.ontology_abs_omop_ids.tolist())
        if (use_abs and store.ontology_abs_omop_ids is not None)
        else ()
    )
    return SurvivalTargetSpec(
        vocab_size=v,
        base_vocab_size=base_v,
        target_code_ids=np.array(t_codes, dtype=np.int64),
        target_tail_ids=np.array(t_tails, dtype=np.int64),
        is_death_target=np.array(t_is_death, dtype=bool),
        code_to_slot=code_to_slot,
        lab_to_base_slot=lab_to_base,
        death_ids=tuple(death_cids),
        edges_days=tuple(float(x) for x in edges_days),
        max_anchors_per_doc=int(max_anchors_per_doc),
        low_q_thresh=float(low_q_thresh),
        high_q_thresh=float(high_q_thresh),
        val_quintiles=bool(val_quintiles),
        sample_gap=bool(sample_gap),
        open_vocab_tail=bool(open_vocab_tail),
        min_anchor_gap_sec=int(min_anchor_gap_sec),
        min_anchor_age_sec=int(min_anchor_age_sec),
        daily_anchors=bool(daily_anchors),
        exclude_numeric_targets=bool(exclude_numeric_targets),
        half_open_bins=bool(half_open_bins),
        abs_omop_concept_ids=abs_omop,
    )
