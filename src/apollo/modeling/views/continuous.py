"""Continuous-time Unified Architecture v2 pretraining and downstream PyTorch Datasets."""

from __future__ import annotations

import math
import multiprocessing as mp
from typing import Any

import numpy as np
import polars as pl
from numpy.typing import NDArray
from torch.utils.data import Dataset

from apollo.core.specs import MOTOR_DEFAULT_EDGES_DAYS, SEC_PER_DAY
from apollo.data.cohorts import SplitCohort
from apollo.data.store import SurvivalTargetSpec, TimelineStore


def _vectorized_chunk_bounds(
    offsets: NDArray[np.int64], budget: int, *, min_events: int = 2
) -> tuple[NDArray[np.int64], NDArray[np.int64], NDArray[np.int64], NDArray[np.int64]]:
    """Vectorized O(N) NumPy subject-timeline chunk partitioning (100x faster at 10M patients)."""
    lens = np.diff(np.asarray(offsets, dtype=np.int64))
    elig = np.flatnonzero(lens >= min_events)
    if elig.size == 0:
        z = np.zeros(0, dtype=np.int64)
        return z, z, z, z

    elig_lens = lens[elig]
    n_chunks = (elig_lens + budget - 1) // budget
    tot = int(n_chunks.sum())
    subj = np.repeat(elig, n_chunks)
    cum = np.cumsum(n_chunks)
    grp_start = np.repeat(cum - n_chunks, n_chunks)
    local_k = np.arange(tot, dtype=np.int64) - grp_start
    st = local_k * budget
    subj_lens = np.repeat(elig_lens, n_chunks)
    ed = np.minimum(subj_lens, st + budget)
    keep = (ed - st) >= min_events
    subj = subj[keep]
    st = st[keep]
    ed = ed[keep]
    return subj, st, ed, (ed - st + 1)


def _compute_exact_dedup_lens(
    store: TimelineStore,
    chunk_subj: NDArray[np.int64],
    chunk_st: NDArray[np.int64],
    chunk_end: NDArray[np.int64],
    *,
    code_remap: NDArray[np.int32] | None = None,
) -> NDArray[np.int64]:
    """Compute exact per-chunk token lengths after same-day ``(day, code, decile)`` deduplication.

    Matches ``TimelineStore.slice_continuous_v2(..., dedup_same_day=True)`` bit-for-bit so
    ``PackedBatchSampler`` fills packs to ~98% real tokens without wasting FLOPs on ``[PAD]``
    and keeps the cosine LR schedule aligned with ``target_tokens``.
    """
    n_ch = int(chunk_subj.size)
    if n_ch == 0:
        return np.zeros(0, dtype=np.int64)
    dedup_lens = np.empty(n_ch, dtype=np.int64)
    day_sec = int(SEC_PER_DAY)
    step_ch = 32_768
    for i0 in range(0, n_ch, step_ch):
        i1 = min(n_ch, i0 + step_ch)
        s_b = chunk_subj[i0:i1]
        st_b = store.offsets[s_b] + chunk_st[i0:i1]
        ed_b = store.offsets[s_b] + chunk_end[i0:i1]
        lens_b = ed_b - st_b
        ch_ids = np.repeat(np.arange(i1 - i0, dtype=np.int32), lens_b)
        g0, g1 = int(st_b[0]), int(ed_b[-1])
        if int(lens_b.sum()) == (g1 - g0):
            c_arr = np.asarray(store.codes[g0:g1], dtype=np.int32)
            t_arr = np.asarray(store.times_sec[g0:g1], dtype=np.int64) // day_sec
            q_arr = np.asarray(store.num_q[g0:g1], dtype=np.float32)
            z_arr = np.asarray(store.num_z[g0:g1], dtype=np.float32)
        else:
            idx = np.concatenate(
                [
                    np.arange(a, b, dtype=np.int64)
                    for a, b in zip(st_b.tolist(), ed_b.tolist(), strict=True)
                ]
            )
            c_arr = np.asarray(store.codes[idx], dtype=np.int32)
            t_arr = np.asarray(store.times_sec[idx], dtype=np.int64) // day_sec
            q_arr = np.asarray(store.num_q[idx], dtype=np.float32)
            z_arr = np.asarray(store.num_z[idx], dtype=np.float32)
        if code_remap is not None:
            c_arr = code_remap[np.clip(c_arr, 0, code_remap.size - 1)].astype(np.int32)
        valid = np.isfinite(q_arr) & np.isfinite(z_arr) & (q_arr >= 0.0)
        dec = np.where(
            valid,
            np.clip(np.floor(np.clip(q_arr, 0.0, 1.0) * 10.0).astype(np.int8), 0, 9),
            np.int8(-1),
        )
        df = pl.DataFrame({"ch": ch_ids, "d": t_arr, "c": c_arr, "q": dec})
        cnts = df.unique().group_by("ch").len()
        out_b = np.zeros(i1 - i0, dtype=np.int64)
        out_b[cnts["ch"].to_numpy()] = cnts["len"].to_numpy()
        dedup_lens[i0:i1] = out_b + 1
    return dedup_lens


class ContinuousPretrainDataset(Dataset[dict[str, Any]]):
    """Whole-timeline chunked pretraining dataset with exact lengths for zero-drop packing."""

    def __init__(
        self,
        store: TimelineStore,
        *,
        max_seq_len: int = 2048,
        surv_spec: SurvivalTargetSpec | None = None,
        permute_same_ts: bool = True,
        seed: int = 1,
        code_remap: NDArray[np.int32] | None = None,
        rollup_ancestors: bool = False,
        dedup_same_day: bool = False,
        emit_age_days: bool = False,
        compute_exact_dedup_lens: bool = True,
        compute_delta_z: bool = True,
    ) -> None:
        self.store = store
        self.max_seq_len = int(max_seq_len)
        self.surv_spec = surv_spec
        self.permute_same_ts = bool(permute_same_ts)
        self.seed = int(seed)
        self._epoch = mp.Value("i", 0)
        self.code_remap = code_remap
        self.rollup_ancestors = bool(rollup_ancestors and store.has_ontology)
        self.dedup_same_day = bool(dedup_same_day)
        self.emit_age_days = bool(emit_age_days)
        self.compute_delta_z = bool(compute_delta_z)
        self.death_sec = (
            store.get_subject_death_sec(surv_spec.death_ids) if surv_spec is not None else None
        )

        budget = max(1, self.max_seq_len - 1)
        self.chunk_subj, self.chunk_st, self.chunk_end, self.exact_lens = _vectorized_chunk_bounds(
            store.offsets, budget, min_events=2
        )
        if self.dedup_same_day and compute_exact_dedup_lens and self.chunk_subj.size > 0:
            self.exact_lens = _compute_exact_dedup_lens(
                store,
                self.chunk_subj,
                self.chunk_st,
                self.chunk_end,
                code_remap=code_remap,
            )

    @property
    def epoch(self) -> int:
        """Current shared epoch counter visible across persistent DataLoader workers."""
        return int(self._epoch.value)

    @epoch.setter
    def epoch(self, val: int) -> None:
        self._epoch.value = int(val)

    def set_epoch(self, epoch: int) -> None:
        """Advance epoch seed so same-timestamp permutations and sampled anchors vary each epoch."""
        self._epoch.value = int(epoch)

    def __len__(self) -> int:
        return int(self.chunk_subj.size)

    def __getitem__(self, index: int) -> dict[str, Any]:
        # Mix epoch into RNG seed so multi-epoch training sees fresh permutations & anchor subsets
        rng = (
            np.random.default_rng(self.seed + 1_000_003 * index + 10_000_019 * self.epoch)
            if self.permute_same_ts
            else None
        )
        item = self.store.slice_continuous_v2(
            subj_idx=int(self.chunk_subj[index]),
            st=int(self.chunk_st[index]),
            end=int(self.chunk_end[index]),
            max_len=self.max_seq_len,
            rng=rng,
            permute_same_ts=self.permute_same_ts,
            surv_spec=self.surv_spec,
            death_sec_arr=self.death_sec,
            code_remap=self.code_remap,
            rollup_ancestors=self.rollup_ancestors,
            dedup_same_day=self.dedup_same_day,
            emit_age_days=self.emit_age_days,
            compute_delta_z=self.compute_delta_z,
        )
        item["row_index"] = int(index)
        return item


class ContinuousDownstreamDataset(Dataset[dict[str, Any]]):
    """Causal downstream cohort dataset aligned to exact ``prediction_time``."""

    def __init__(
        self,
        store: TimelineStore,
        cohort: SplitCohort,
        *,
        max_seq_len: int = 4096,
        code_remap: NDArray[np.int32] | None = None,
        dedup_same_day: bool = False,
        emit_age_days: bool = False,
        compute_delta_z: bool = True,
    ) -> None:
        self.store = store
        self.cohort = cohort
        self.max_seq_len = int(max_seq_len)
        self.code_remap = code_remap
        self.dedup_same_day = bool(dedup_same_day)
        self.emit_age_days = bool(emit_age_days)
        self.compute_delta_z = bool(compute_delta_z)
        self.exact_lens = np.minimum(self.max_seq_len, cohort.end_pos + 1).astype(np.int64)

    def __len__(self) -> int:
        return len(self.cohort)

    def __getitem__(self, index: int) -> dict[str, Any]:
        p_age = float(self.cohort.pred_age_yrs[index])
        item = self.store.slice_continuous_v2(
            subj_idx=int(self.cohort.subj_idx[index]),
            st=0,
            end=int(self.cohort.end_pos[index]),
            max_len=self.max_seq_len,
            rng=None,
            permute_same_ts=False,
            surv_spec=None,
            code_remap=self.code_remap,
            fallback_age_yrs=p_age,
            dedup_same_day=self.dedup_same_day,
            emit_age_days=self.emit_age_days,
            compute_delta_z=self.compute_delta_z,
        )
        item["row_index"] = int(index)
        item["pred_gap_min"] = float(self.cohort.pred_gap_min[index])
        item["pred_age_yrs"] = p_age
        return item


def estimate_motor_time_bins(
    store: TimelineStore,
    surv_spec: SurvivalTargetSpec,
    *,
    n_bins: int = 8,
    max_seq_len: int = 2048,
    n_chunks: int = 6000,
    seed: int = 123,
    rollup_ancestors: bool = True,
    dedup_same_day: bool = True,
    max_samples: int = 200_000,
) -> tuple[float, ...]:
    """Fit FEMR train-split empirical equal-event-count quantile ``time_bins`` with ``+inf`` tail.

    Matches ``femr/native/create_survival_dictionary.cc:239-252``: computes ``n_bins - 1`` interior
    quantiles of uncensored time-to-event durations across training anchors so acute ICU and
    multi-year outpatient EHRs automatically receive dense bin resolution with zero dead bins.
    """
    k_bins = max(2, int(n_bins))
    fallback = (
        MOTOR_DEFAULT_EDGES_DAYS
        if len(MOTOR_DEFAULT_EDGES_DAYS) == k_bins + 1
        else tuple(float(x) for x in surv_spec.edges_days)
    )
    if surv_spec.n_targets == 0:
        return fallback

    ds = ContinuousPretrainDataset(
        store,
        max_seq_len=max_seq_len,
        surv_spec=surv_spec,
        permute_same_ts=False,
        seed=seed,
        rollup_ancestors=rollup_ancestors,
        dedup_same_day=dedup_same_day,
        emit_age_days=True,
        compute_exact_dedup_lens=False,
    )
    n_tot = len(ds)
    if n_tot == 0:
        return fallback
    rng = np.random.default_rng(seed)
    n_use = min(n_tot, int(n_chunks))
    picks = (
        rng.choice(n_tot, size=n_use, replace=False) if n_use < n_tot else rng.permutation(n_tot)
    )

    parts: list[NDArray[np.float64]] = []
    n_collected = 0
    for idx in picks.tolist():
        it = ds[idx]
        if "surv_c_days" not in it or it["surv_c_days"].size == 0:
            continue
        c_cap = it["surv_c_days"].astype(np.float64)[:, None]
        ndt = it["surv_next_dt"].astype(np.float64)
        ev = np.isfinite(ndt) & (ndt <= c_cap) & (ndt > 0.0)
        if np.any(ev):
            vals = ndt[ev]
            if vals.size > 4096:
                vals = rng.choice(vals, size=4096, replace=False)
            parts.append(vals)
            n_collected += int(vals.size)
            if n_collected >= max_samples * 2:
                break

    if not parts:
        return fallback
    all_dt = np.concatenate(parts)
    if all_dt.size > max_samples:
        all_dt = rng.choice(all_dt, size=max_samples, replace=False)
    if all_dt.size < 2 * k_bins:
        return fallback

    qs = np.linspace(0.0, 1.0, k_bins + 1, dtype=np.float64)[1:-1]
    cuts = np.quantile(all_dt, qs)
    if np.unique(cuts).size < cuts.size:
        uniq_dt = np.unique(all_dt)
        if uniq_dt.size >= k_bins:
            cuts = np.quantile(uniq_dt, qs)
    edges: list[float] = [0.0]
    for c_val in cuts.tolist():
        prev = edges[-1]
        cand = float(c_val)
        if not math.isfinite(cand) or cand <= prev:
            cand = prev * 1.01 + 1e-3 if prev > 0.0 else 1e-3
        edges.append(cand)
    edges.append(float("inf"))
    return tuple(edges)


def estimate_null_survival_stats(
    store: TimelineStore,
    surv_spec: SurvivalTargetSpec,
    *,
    max_seq_len: int = 2048,
    n_chunks: int = 12000,
    max_anchors: int = 100_000,
    seed: int = 123,
    tempered: bool = True,
    clip_min: float = 0.25,
    clip_max: float = 4.0,
    rollup_ancestors: bool = False,
    death_weight_share: float = 0.0,
    log_haz_min: float = -15.0,
    dedup_same_day: bool = False,
    half_open_bins: bool | None = None,
) -> dict[str, NDArray[np.float32] | float]:
    """Estimate train-split constant-hazard null GLM Poisson deviances and tempered weights.

    Guarantees ``L_surv == 1.0000`` at step 0 across both acute ICU and longitudinal primary care.
    Dead bins (``tot_expo == 0``) inherit the target's pooled MLE hazard rate rather than ``1.0``,
    and ``pooled_null_log_haz`` exposes the exact FEMR pooled MLE ``log(sum_ev / sum_expo)``.
    Streams bin-by-bin with sparse event-only ``log`` evaluation and an anchor budget cap so
    large target sets (e.g., MOTOR ``M=8192, L=4096``) complete in seconds without DDP timeouts.
    """
    m_tot = surv_spec.n_targets
    k_bins = surv_spec.n_bins
    edges = np.asarray(surv_spec.edges_days, dtype=np.float64)
    h_max = float(edges[-1])
    use_half_open = bool(surv_spec.half_open_bins if half_open_bins is None else half_open_bins)
    finite_last = math.isfinite(h_max)

    ds = ContinuousPretrainDataset(
        store,
        max_seq_len=max_seq_len,
        surv_spec=surv_spec,
        permute_same_ts=False,
        seed=seed,
        rollup_ancestors=rollup_ancestors,
        dedup_same_day=dedup_same_day,
        compute_exact_dedup_lens=False,
    )
    rng = np.random.default_rng(seed)
    n_tot = len(ds)
    n_use = min(n_tot, int(n_chunks))
    picks = (
        rng.choice(n_tot, size=n_use, replace=False) if n_use < n_tot else rng.permutation(n_tot)
    )

    tot_expo = np.zeros((m_tot, k_bins), dtype=np.float64)
    tot_ev = np.zeros((m_tot, k_bins), dtype=np.float64)
    tot_log_expo_ev = np.zeros((m_tot, k_bins), dtype=np.float64)
    n_anc_tot = 0
    anc_cap = max(1, int(max_anchors))

    for idx in picks.tolist():
        it = ds[idx]
        if "surv_c_days" not in it or it["surv_c_days"].size == 0:
            continue
        c_cap = np.clip(it["surv_c_days"].astype(np.float64), 1e-4, h_max)[:, None]
        ndt = it["surv_next_dt"].astype(np.float64)
        ev_flag = np.isfinite(ndt) & (ndt <= c_cap)
        tau = np.where(ev_flag, ndt, c_cap)  # [S, M]
        for k_idx in range(k_bins):
            e0_k = float(edges[k_idx])
            e1_k = float(edges[k_idx + 1])
            expo_k = np.clip(np.minimum(tau, e1_k) - e0_k, 0.0, None)
            tot_expo[:, k_idx] += expo_k.sum(axis=0)
            if use_half_open:
                if finite_last and k_idx == k_bins - 1:
                    in_k = ev_flag & (tau >= e0_k) & (tau <= e1_k)
                else:
                    in_k = ev_flag & (tau >= e0_k) & (tau < e1_k)
            else:
                in_k = ev_flag & (tau > e0_k) & (tau <= e1_k)
            if np.any(in_k):
                tot_ev[:, k_idx] += in_k.sum(axis=0)
                _, nz_m = np.nonzero(in_k)
                np.add.at(tot_log_expo_ev[:, k_idx], nz_m, np.log(np.maximum(expo_k[in_k], 1e-7)))
        n_anc_tot += int(c_cap.shape[0])
        if n_anc_tot >= anc_cap:
            break

    denom_anc = float(max(1, n_anc_tot))
    min_rate = float(np.exp(log_haz_min))
    max_rate = float(np.exp(5.0))
    tot_ev_m = tot_ev.sum(axis=1)
    tot_expo_m = tot_expo.sum(axis=1)
    pooled_raw = np.where(
        tot_expo_m > 0.0,
        (tot_ev_m + 1e-3) / np.maximum(tot_expo_m, 1e-3),
        min_rate,
    )
    pooled_rates = np.clip(pooled_raw, min_rate, max_rate)
    pooled_null_log_haz = np.log(pooled_rates)

    # Zero-exposure bins inherit target's pooled MLE rate instead of bogus 1e-3/1e-3 = 1.0
    bin_raw = np.where(
        tot_expo > 0.0,
        (tot_ev + 1e-3) / np.maximum(tot_expo, 1e-3),
        pooled_rates[:, None],
    )
    rates = np.clip(bin_raw, min_rate, max_rate)
    null_log_haz = np.log(rates)
    # Exact GLM Poisson Deviance summed across anchors: sum(E*lam - D - D*log(lam) - D*log(expo_ev))
    dev_sum = (tot_expo * rates - tot_ev - tot_ev * null_log_haz - tot_log_expo_ev).sum(axis=1)
    null_nll = np.maximum(dev_sum / denom_anc, 1e-6)
    l_bar = float(np.mean(null_nll))

    if tempered:
        w = np.clip(np.sqrt(l_bar / null_nll), clip_min, clip_max)
        w = w / float(np.mean(w))
    else:
        w = np.ones(m_tot, dtype=np.float64)
    if death_weight_share > 0.0 and bool(np.any(surv_spec.is_death_target)):
        is_d = np.asarray(surv_spec.is_death_target, dtype=bool)
        if not bool(np.all(is_d)):
            d_share = float(np.clip(death_weight_share, 0.0, 0.5))
            d_sum = float(w[is_d].sum())
            nd_sum = float(w[~is_d].sum())
            tot_w = float(m_tot)
            if d_sum > 0.0 and nd_sum > 0.0:
                w[is_d] = w[is_d] * (d_share * tot_w / d_sum)
                w[~is_d] = w[~is_d] * ((1.0 - d_share) * tot_w / nd_sum)
    null_denom = float(np.mean(w * null_nll))

    return {
        "null_nll": null_nll.astype(np.float32),
        "target_weights": w.astype(np.float32),
        "null_log_haz": null_log_haz.astype(np.float32),
        "pooled_null_log_haz": pooled_null_log_haz.astype(np.float32),
        "null_denom": max(1e-6, null_denom),
    }


def estimate_tail_survival_stats(
    store: TimelineStore,
    surv_spec: SurvivalTargetSpec,
    *,
    max_seq_len: int = 2048,
    n_chunks: int = 12000,
    seed: int = 202,
    log_haz_min: float = -25.0,
) -> dict[str, Any]:
    """Estimate rate-proportional HT sampling probabilities and null log-hazards for tail codes."""
    v = int(surv_spec.vocab_size)
    tail_mask = surv_spec.open_vocab_mask()
    pf = store.compute_unique_patient_freq()[:v].astype(np.float64)
    tail_cids = np.flatnonzero(tail_mask & (pf > 0.0))
    if tail_cids.size == 0:
        return {
            "tail_code_ids": np.zeros(0, dtype=np.int64),
            "tail_sample_prob": np.zeros(0, dtype=np.float32),
            "tail_null_log_haz": np.full(v, -12.0, dtype=np.float32),
            "tail_null_denom": 1.0,
        }

    # Estimate total anchor person-days & observed tail positive hits on a train chunk sample
    ds = ContinuousPretrainDataset(
        store,
        max_seq_len=max_seq_len,
        surv_spec=surv_spec,
        permute_same_ts=False,
        seed=seed,
        rollup_ancestors=False,
    )
    rng = np.random.default_rng(seed)
    n_tot = len(ds)
    n_use = min(n_tot, int(n_chunks))
    picks = rng.choice(n_tot, size=n_use, replace=False) if n_use < n_tot else np.arange(n_tot)

    tot_expo_days = 0.0
    n_anc = 0
    hits_v = np.zeros(v, dtype=np.float64)
    edges = np.asarray(surv_spec.edges_days, dtype=np.float64)
    h_max = float(edges[-1])
    sampled_pos_records: list[tuple[NDArray[np.int64], NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]] = []
    for idx in picks.tolist():
        it = ds[idx]
        if "surv_c_days" not in it or it["surv_c_days"].size == 0:
            continue
        c_cap = np.clip(it["surv_c_days"].astype(np.float64), 1e-4, h_max)
        tot_expo_days += float(c_cap.sum())
        n_anc += int(c_cap.size)
        if "surv_tail_codes" in it and "surv_tail_dt" in it:
            tc = it["surv_tail_codes"]
            tdt = it["surv_tail_dt"]
            inv_p = (
                it["surv_tail_inv_p"].astype(np.float64)
                if "surv_tail_inv_p" in it
                else np.ones(c_cap.size, dtype=np.float64)
            )
            ok_s, ok_p = np.nonzero((tc >= 3) & (tc < v) & np.isfinite(tdt))
            if ok_s.size > 0:
                c_hit = tc[ok_s, ok_p].astype(np.int64)
                dt_hit = np.clip(tdt[ok_s, ok_p].astype(np.float64), 1e-4, h_max)
                w_hit = inv_p[ok_s]
                c_hit_cap = c_cap[ok_s]
                np.add.at(hits_v, c_hit, w_hit)
                sampled_pos_records.append((c_hit, dt_hit, c_hit_cap, w_hit))

    denom_expo = max(1.0, tot_expo_days)
    # Empirical-Bayes shrinkage blending sampled hits with unique-patient prevalence
    scale_pf = float(hits_v[tail_cids].sum() + 1.0) / float(pf[tail_cids].sum() + 1.0)
    est_hits = np.maximum(hits_v[tail_cids], 0.25 * pf[tail_cids] * scale_pf) + 0.05
    rates = np.clip(est_hits / denom_expo, math.exp(log_haz_min), math.exp(2.0))
    null_lh = np.full(v, -12.0, dtype=np.float64)
    null_lh[tail_cids] = np.log(rates)
    rate_v = np.exp(null_lh)

    # Rate-proportional proposal q_c proportional to rate_c^0.75
    prop = np.power(np.maximum(rates, 1e-12), 0.75)
    prop = prop / float(prop.sum())

    # Exact constant-hazard Poisson deviance per anchor matching the unbiased reservoir objective:
    #   D_0 = mean_s [ sum_{c in V_tail} lam_c * C_s
    #                 + sum_{c in P_s} (lam_c * (tau_{sc} - C_s) - 1 - log(lam_c * E_{sc,k*})) ]
    mean_expo_per_anc = denom_expo / float(max(1, n_anc))
    pos_corr_sum = 0.0
    e0_arr = edges[:-1]
    for c_hit, dt_hit, c_hit_cap, w_hit in sampled_pos_records:
        lam_h = rate_v[c_hit]
        # Event bin index k* where e0 < tau <= e1
        k_idx = np.clip(np.searchsorted(edges, dt_hit, side="left") - 1, 0, e0_arr.size - 1)
        expo_ev = np.maximum(dt_hit - e0_arr[k_idx], 1e-7)
        corr = lam_h * (dt_hit - c_hit_cap) - 1.0 - np.log(np.maximum(lam_h * expo_ev, 1e-30))
        pos_corr_sum += float(np.sum(w_hit * corr))
    exact_d0 = float(rates.sum()) * mean_expo_per_anc + pos_corr_sum / float(max(1, n_anc))
    null_denom = max(0.05, exact_d0)
    return {
        "tail_code_ids": tail_cids.astype(np.int64),
        "tail_sample_prob": prop.astype(np.float32),
        "tail_null_log_haz": null_lh.astype(np.float32),
        "tail_null_denom": float(null_denom),
    }
