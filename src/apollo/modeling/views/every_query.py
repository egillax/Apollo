"""EveryQuery (arXiv:2603.07900) unbiased query-sampled pretraining and downstream views."""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray
from torch.utils.data import Dataset

from apollo.core.specs import SEC_PER_DAY
from apollo.data.cohorts import SplitCohort
from apollo.data.store import TimelineStore
from apollo.modeling.views.continuous import ContinuousDownstreamDataset, ContinuousPretrainDataset


class EveryQueryPretrainDataset(Dataset[dict[str, Any]]):
    """Samples strictly causal, administratively censored ``(anchor, code, horizon)`` queries.

    Censoring indicator ``y_cens = 1.0 if t_cens < anc_t + horizon else 0.0`` is determined
    strictly by administrative/death follow-up independently of ``y_occurs``, and target codes
    are sampled from ``code_pool`` without positive-forcing distortion so ``(1 - y_cens) * BCE``
    yields unbiased calibrated probabilities under independent censoring.
    """

    def __init__(
        self,
        store: TimelineStore,
        *,
        max_seq_len: int = 2048,
        horizons_days: tuple[float, ...] = (1.0, 7.0, 30.0, 180.0, 365.0, 1095.0),
        queries_per_chunk: int = 32,
        n_target_codes: int = 512,
        seed: int = 1,
        code_remap: NDArray[np.int32] | None = None,
        code_pool: NDArray[np.int64] | None = None,
    ) -> None:
        self.store = store
        self.horizons_days = tuple(float(h) for h in horizons_days)
        self.queries_per_chunk = max(1, int(queries_per_chunk))
        self.seed = int(seed)
        self.epoch = 0
        self.code_remap = code_remap
        self._base = ContinuousPretrainDataset(
            store,
            max_seq_len=max_seq_len,
            surv_spec=None,
            permute_same_ts=True,
            seed=seed,
            code_remap=code_remap,
        )
        self.death_sec = store.get_subject_death_sec()
        # Store-level calendar administrative cutoff so OMOP stores that truncate
        # observation_period_end_date at death_date still treat observed death as uncensored.
        if store.obs_end_sec is not None and store.obs_end_sec.size > 0:
            obs_arr = np.asarray(store.obs_end_sec, dtype=np.int64)
            valid_obs = obs_arr[obs_arr < (1 << 50)]
            self.db_end_sec = int(np.quantile(valid_obs, 0.99)) if valid_obs.size > 0 else 0
        else:
            self.db_end_sec = 0
        self._max_hor_sec = round(max(self.horizons_days) * SEC_PER_DAY) + 1

        if code_pool is not None and code_pool.size > 0:
            self.code_pool = np.asarray(code_pool, dtype=np.int64)
        else:
            pf = store.compute_unique_patient_freq()
            top = np.argsort(-pf)
            valid = [int(c) for c in top if int(c) >= 3 and pf[c] > 0][: int(n_target_codes)]
            for did in store.detect_death_ids():
                if int(did) >= 3 and int(did) not in valid:
                    valid.append(int(did))
            if not valid:
                valid = [3] if store.vocab_size > 3 else [1]
            self.code_pool = np.asarray(valid, dtype=np.int64)
        self.exact_lens = self._base.exact_lens

    def set_epoch(self, epoch: int) -> None:
        """Advance epoch seed so query anchors, targets, and horizons vary across epochs."""
        self.epoch = int(epoch)
        self._base.set_epoch(epoch)

    def __len__(self) -> int:
        return len(self._base)

    def __getitem__(self, index: int) -> dict[str, Any]:
        item = self._base[index]
        si = int(self._base.chunk_subj[index])
        st = int(self._base.chunk_st[index])
        end = int(self._base.chunk_end[index])
        off0 = int(self.store.offsets[si])
        off1 = int(self.store.offsets[si + 1])
        s = off0 + st
        e = min(off1, off0 + end)
        budget = max(1, self._base.max_seq_len - 1)
        if e - s > budget:
            s = e - budget

        t_win = np.asarray(self.store.times_sec[s:e], dtype=np.int64)
        n_clin = int(t_win.size)
        if n_clin < 2:
            return item

        # Guard chunk-end simultaneous-timestamp split (matching SurvivalTargetSpec)
        is_ts_end = np.empty(n_clin, dtype=bool)
        is_ts_end[:-1] = t_win[:-1] < t_win[1:]
        is_ts_end[-1] = (e == off1) or (int(self.store.times_sec[e]) > int(t_win[-1]))
        last_in_ts = np.flatnonzero(is_ts_end)
        if last_in_ts.size == 0:
            return item

        # Skip post-death anchors (matching SurvivalTargetSpec)
        d_sec = int(self.death_sec[si])
        last_in_ts = last_in_ts[t_win[last_in_ts] < d_sec]
        if last_in_ts.size == 0:
            return item

        # Per-anchor multi-observation-period administrative follow-up (do NOT fold death_sec into
        # administrative censoring — observed death is a terminal event, not loss to follow-up!).
        per_anc_obs = self.store.obs_end_sec_for_anchors(si, t_win[last_in_ts])

        # Slice up to max horizon past last anchor (O(log N) searchsorted, no full-tail copy)
        s_fut = s + int(last_in_ts[0])
        max_fut_t = int(t_win[last_in_ts[-1]]) + self._max_hor_sec
        e_fut = s_fut + int(
            np.searchsorted(self.store.times_sec[s_fut:off1], max_fut_t, side="right")
        )

        rng = np.random.default_rng(self.seed + 1_000_033 * index + 10_000_019 * self.epoch)
        fut_c = np.asarray(self.store.codes[s_fut:e_fut], dtype=np.int64)
        if self.code_remap is not None:
            fut_c = self.code_remap[np.clip(fut_c, 0, self.code_remap.size - 1)].astype(np.int64)
        fut_t = np.asarray(self.store.times_sec[s_fut:e_fut], dtype=np.int64)

        anc_out: list[int] = []
        tgt_out: list[int] = []
        hor_out: list[float] = []
        occ_out: list[float] = []
        cens_out: list[float] = []

        n_q = min(self.queries_per_chunk, max(2, 2 * int(last_in_ts.size)))
        for _ in range(n_q):
            pick_i = int(rng.integers(0, int(last_in_ts.size)))
            a_local = int(last_in_ts[pick_i])
            anc_pos = a_local + 1  # +1 for [PATIENT] BOS token
            anc_t = int(t_win[a_local])
            t_obs = int(per_anc_obs[pick_i])
            horizon = float(self.horizons_days[int(rng.integers(0, len(self.horizons_days)))])
            hor_sec = round(horizon * SEC_PER_DAY)

            # Observed death inside follow-up resolves all outcomes up to horizon (exact CIF):
            # death itself and pre-mortem events get y_occ=1.0, y_cens=0.0; non-occurring codes
            # get y_occ=0.0, y_cens=0.0 (never masked out as administratively censored).
            died_in_obs = (d_sec > anc_t) and (d_sec <= t_obs) and (d_sec <= anc_t + hor_sec)
            death_resolves = died_in_obs and (
                t_obs >= anc_t + hor_sec
                or (self.db_end_sec > 0 and anc_t + hor_sec <= self.db_end_sec)
            )
            if death_resolves:
                is_admin_cens = False
                end_t = d_sec
            else:
                is_admin_cens = t_obs < anc_t + hor_sec
                end_t = min(t_obs, anc_t + hor_sec)

            tc = int(rng.choice(self.code_pool))
            in_win = (fut_t > anc_t) & (fut_t <= end_t)
            hit = bool(np.any(in_win & (fut_c == tc)))

            # Strictly unbiased censoring: y_cens depends ONLY on follow-up/death status, never hit.
            y_cens = 1.0 if is_admin_cens else 0.0
            y_occ = 1.0 if (hit and not is_admin_cens) else 0.0

            anc_out.append(anc_pos)
            tgt_out.append(tc)
            hor_out.append(horizon)
            occ_out.append(y_occ)
            cens_out.append(y_cens)

        item["eq_anc_pos"] = np.asarray(anc_out, dtype=np.int64)
        item["eq_target_code"] = np.asarray(tgt_out, dtype=np.int64)
        item["eq_horizon_days"] = np.asarray(hor_out, dtype=np.float32)
        item["eq_y_occurs"] = np.asarray(occ_out, dtype=np.float32)
        item["eq_y_cens"] = np.asarray(cens_out, dtype=np.float32)
        return item


class EveryQueryDownstreamDataset(ContinuousDownstreamDataset):
    """Causal downstream cohort view for EveryQuery."""

    def __init__(
        self,
        store: TimelineStore,
        cohort: SplitCohort,
        *,
        max_seq_len: int = 4096,
        code_remap: NDArray[np.int32] | None = None,
    ) -> None:
        super().__init__(store, cohort, max_seq_len=max_seq_len, code_remap=code_remap)
