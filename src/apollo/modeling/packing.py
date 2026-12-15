"""Packed variable-length batch representation, zero-drop collator, and batch sampler."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
from numpy.typing import NDArray

from apollo._kernels.packing import pack_indices
from apollo.core.errors import DataError
from apollo.core.specs import PAD_ID


@dataclass
class PackedBatch:
    """Flat packed multi-patient batch with zero padding waste and document isolation."""

    code: torch.Tensor  # [1, T] long
    num_q: torch.Tensor  # [1, T] float32
    num_z: torch.Tensor  # [1, T] float32
    has_num: torch.Tensor  # [1, T] float32
    age_yrs: torch.Tensor  # [1, T] float32
    dt_min: torch.Tensor  # [1, T] float32
    time_min: torch.Tensor  # [1, T] float32
    position_ids: torch.Tensor  # [1, T] long
    ts_pos_id: torch.Tensor  # [1, T] long
    is_prefix: torch.Tensor  # [1, T] bool
    doc_id: torch.Tensor  # [T] long (0..B-1; B for trailing pad)
    cu_seqlens: torch.Tensor  # [B+1 (+1 if trailing pad)] long
    last_idx: torch.Tensor  # [B] long
    recency_min: torch.Tensor  # [T] float32
    row_indices: torch.Tensor  # [B] long
    patient_feats: torch.Tensor | None = None  # [B, 5] float32
    pred_gap_min: torch.Tensor | None = None  # [B] float32
    pred_age_yrs: torch.Tensor | None = None  # [B] float32
    surv_anc_idx: torch.Tensor | None = None  # [S] long
    surv_anc_doc: torch.Tensor | None = None  # [S] long
    surv_c_days: torch.Tensor | None = None  # [S] float32
    surv_next_dt: torch.Tensor | None = None  # [S, M] float32
    surv_anc_gap_min: torch.Tensor | None = None  # [S] float32
    surv_anc_age_yrs: torch.Tensor | None = None  # [S] float32
    surv_tail_codes: torch.Tensor | None = None  # [S, P] long
    surv_tail_dt: torch.Tensor | None = None  # [S, P] float32
    surv_tail_pos_s: torch.Tensor | None = None  # [N_pos] long (pre-packed nonzero tail indices)
    surv_tail_pos_c: torch.Tensor | None = None  # [N_pos] long
    surv_tail_pos_dt: torch.Tensor | None = None  # [N_pos] float32
    surv_tail_pos_inv_p: torch.Tensor | None = None  # [N_pos] float32 (reservoir 1/pi_s weights)
    real_tot: int = 0
    # Optional Delphi-2M exact age-in-days tensors
    age_days: torch.Tensor | None = None  # [1, T] float32
    # Optional EveryQuery conditional query batch tensors
    eq_anc_idx: torch.Tensor | None = None  # [Q] long
    eq_doc_id: torch.Tensor | None = None  # [Q] long
    eq_target_code: torch.Tensor | None = None  # [Q] long
    eq_horizon_days: torch.Tensor | None = None  # [Q] float32
    eq_y_occurs: torch.Tensor | None = None  # [Q] float32
    eq_y_cens: torch.Tensor | None = None  # [Q] float32
    # Optional causal within-code numeric trajectory tensors (zero disk change, strictly t_j < t_i)
    delta_z: torch.Tensor | None = None  # [1, T] float32
    has_prev: torch.Tensor | None = None  # [1, T] float32

    def __post_init__(self) -> None:
        """Enforce packed varlen invariants on CPU (zero CUDA sync overhead on GPU)."""
        t_len = int(self.code.shape[1])
        if self.cu_seqlens.ndim != 1 or int(self.cu_seqlens.numel()) < 2:
            raise DataError(
                f"PackedBatch.cu_seqlens must be 1D with >=2 entries, got {self.cu_seqlens.shape}"
            )
        if self.cu_seqlens.device.type == "cpu":
            cu0 = int(self.cu_seqlens[0].item())
            cu_end = int(self.cu_seqlens[-1].item())
            if cu0 != 0 or cu_end != t_len:
                raise DataError(
                    f"PackedBatch.cu_seqlens must span [0, {t_len}] (including trailing pad "
                    f"segment for fla varlen kernels), got [{cu0}, {cu_end}]"
                )
            if bool((self.cu_seqlens[1:] <= self.cu_seqlens[:-1]).any().item()):
                raise DataError(
                    "PackedBatch.cu_seqlens must be strictly increasing "
                    "(zero-length segments forbidden)"
                )

    def pin_memory(self) -> PackedBatch:
        """Pin all CPU tensor fields so PyTorch DataLoader(pin_memory=True) uses async DMA."""

        def pm(t: torch.Tensor | None) -> torch.Tensor | None:
            return None if t is None else t.pin_memory()

        return PackedBatch(
            code=self.code.pin_memory(),
            num_q=self.num_q.pin_memory(),
            num_z=self.num_z.pin_memory(),
            has_num=self.has_num.pin_memory(),
            age_yrs=self.age_yrs.pin_memory(),
            dt_min=self.dt_min.pin_memory(),
            time_min=self.time_min.pin_memory(),
            position_ids=self.position_ids.pin_memory(),
            ts_pos_id=self.ts_pos_id.pin_memory(),
            is_prefix=self.is_prefix.pin_memory(),
            doc_id=self.doc_id.pin_memory(),
            cu_seqlens=self.cu_seqlens.pin_memory(),
            last_idx=self.last_idx.pin_memory(),
            recency_min=self.recency_min.pin_memory(),
            row_indices=self.row_indices.pin_memory(),
            patient_feats=pm(self.patient_feats),
            pred_gap_min=pm(self.pred_gap_min),
            pred_age_yrs=pm(self.pred_age_yrs),
            surv_anc_idx=pm(self.surv_anc_idx),
            surv_anc_doc=pm(self.surv_anc_doc),
            surv_c_days=pm(self.surv_c_days),
            surv_next_dt=pm(self.surv_next_dt),
            surv_anc_gap_min=pm(self.surv_anc_gap_min),
            surv_anc_age_yrs=pm(self.surv_anc_age_yrs),
            surv_tail_codes=pm(self.surv_tail_codes),
            surv_tail_dt=pm(self.surv_tail_dt),
            surv_tail_pos_s=pm(self.surv_tail_pos_s),
            surv_tail_pos_c=pm(self.surv_tail_pos_c),
            surv_tail_pos_dt=pm(self.surv_tail_pos_dt),
            surv_tail_pos_inv_p=pm(self.surv_tail_pos_inv_p),
            real_tot=self.real_tot,
            age_days=pm(self.age_days),
            eq_anc_idx=pm(self.eq_anc_idx),
            eq_doc_id=pm(self.eq_doc_id),
            eq_target_code=pm(self.eq_target_code),
            eq_horizon_days=pm(self.eq_horizon_days),
            eq_y_occurs=pm(self.eq_y_occurs),
            eq_y_cens=pm(self.eq_y_cens),
            delta_z=pm(self.delta_z),
            has_prev=pm(self.has_prev),
        )

    def to(self, device: torch.device, *, non_blocking: bool = True) -> PackedBatch:
        """Move all tensor fields to ``device``."""

        def mv(t: torch.Tensor | None) -> torch.Tensor | None:
            return None if t is None else t.to(device, non_blocking=non_blocking)

        return PackedBatch(
            code=self.code.to(device, non_blocking=non_blocking),
            num_q=self.num_q.to(device, non_blocking=non_blocking),
            num_z=self.num_z.to(device, non_blocking=non_blocking),
            has_num=self.has_num.to(device, non_blocking=non_blocking),
            age_yrs=self.age_yrs.to(device, non_blocking=non_blocking),
            dt_min=self.dt_min.to(device, non_blocking=non_blocking),
            time_min=self.time_min.to(device, non_blocking=non_blocking),
            position_ids=self.position_ids.to(device, non_blocking=non_blocking),
            ts_pos_id=self.ts_pos_id.to(device, non_blocking=non_blocking),
            is_prefix=self.is_prefix.to(device, non_blocking=non_blocking),
            doc_id=self.doc_id.to(device, non_blocking=non_blocking),
            cu_seqlens=self.cu_seqlens.to(device, non_blocking=non_blocking),
            last_idx=self.last_idx.to(device, non_blocking=non_blocking),
            recency_min=self.recency_min.to(device, non_blocking=non_blocking),
            row_indices=self.row_indices.to(device, non_blocking=non_blocking),
            patient_feats=mv(self.patient_feats),
            pred_gap_min=mv(self.pred_gap_min),
            pred_age_yrs=mv(self.pred_age_yrs),
            surv_anc_idx=mv(self.surv_anc_idx),
            surv_anc_doc=mv(self.surv_anc_doc),
            surv_c_days=mv(self.surv_c_days),
            surv_next_dt=mv(self.surv_next_dt),
            surv_anc_gap_min=mv(self.surv_anc_gap_min),
            surv_anc_age_yrs=mv(self.surv_anc_age_yrs),
            surv_tail_codes=mv(self.surv_tail_codes),
            surv_tail_dt=mv(self.surv_tail_dt),
            surv_tail_pos_s=mv(self.surv_tail_pos_s),
            surv_tail_pos_c=mv(self.surv_tail_pos_c),
            surv_tail_pos_dt=mv(self.surv_tail_pos_dt),
            surv_tail_pos_inv_p=mv(self.surv_tail_pos_inv_p),
            real_tot=self.real_tot,
            age_days=mv(self.age_days),
            eq_anc_idx=mv(self.eq_anc_idx),
            eq_doc_id=mv(self.eq_doc_id),
            eq_target_code=mv(self.eq_target_code),
            eq_horizon_days=mv(self.eq_horizon_days),
            eq_y_occurs=mv(self.eq_y_occurs),
            eq_y_cens=mv(self.eq_y_cens),
            delta_z=mv(self.delta_z),
            has_prev=mv(self.has_prev),
        )


def collate_packed(
    items: list[dict[str, Any]],
    *,
    fixed_total_len: int | None = None,
    strict_no_drop: bool = True,
    surv_max_anchors_pack: int = 0,
    eq_max_queries_pack: int = 0,
) -> PackedBatch:
    """Pack a list of variable-length patient slices into a single fixed-size PackedBatch."""
    if not items:
        raise DataError("collate_packed received an empty batch")

    lens = [int(it["code"].size) for it in items]
    if any(ln <= 0 for ln in lens):
        raise DataError(
            "collate_packed received a zero-length sequence; every item must have >= 1 token"
        )
    tot_real = sum(lens)
    if fixed_total_len is not None:
        if tot_real > fixed_total_len:
            if strict_no_drop:
                raise DataError(
                    f"Packed batch length {tot_real} exceeds fixed_total_len={fixed_total_len}"
                )
            tot_len = ((tot_real + 127) // 128) * 128
        else:
            tot_len = int(fixed_total_len)
    else:
        tot_len = max(128, ((tot_real + 127) // 128) * 128)

    b_sz = len(items)
    code = np.full(tot_len, PAD_ID, dtype=np.int64)
    num_q = np.zeros(tot_len, dtype=np.float32)
    num_z = np.zeros(tot_len, dtype=np.float32)
    has_num = np.zeros(tot_len, dtype=np.float32)
    delta_z = np.zeros(tot_len, dtype=np.float32)
    has_prev = np.zeros(tot_len, dtype=np.float32)
    age_yrs = np.zeros(tot_len, dtype=np.float32)
    dt_min = np.zeros(tot_len, dtype=np.float32)
    time_min = np.zeros(tot_len, dtype=np.float32)
    pos_ids = np.zeros(tot_len, dtype=np.int64)
    ts_pos = np.zeros(tot_len, dtype=np.int64)
    is_pref = np.ones(tot_len, dtype=bool)
    doc_id = np.full(tot_len, b_sz, dtype=np.int64)
    rec_min = np.full(tot_len, 1e9, dtype=np.float32)

    pad_len = tot_len - tot_real
    cu = np.zeros(b_sz + 1 + (1 if pad_len > 0 else 0), dtype=np.int64)
    last_idx = np.zeros(b_sz, dtype=np.int64)
    row_indices = np.zeros(b_sz, dtype=np.int64)
    p_feats = np.zeros((b_sz, 5), dtype=np.float32)
    pred_gap = np.zeros(b_sz, dtype=np.float32)
    pred_age = np.zeros(b_sz, dtype=np.float32)

    anc_idx_parts: list[np.ndarray] = []
    anc_doc_parts: list[np.ndarray] = []
    anc_c_parts: list[np.ndarray] = []
    anc_dt_parts: list[np.ndarray] = []
    anc_gap_parts: list[np.ndarray] = []
    anc_age_parts: list[np.ndarray] = []
    anc_tc_parts: list[np.ndarray] = []
    anc_tdt_parts: list[np.ndarray] = []
    anc_tinvp_parts: list[np.ndarray] = []
    has_age_days = any("age_days" in it for it in items)
    age_days_arr = np.zeros(tot_len, dtype=np.float32) if has_age_days else None
    eq_anc_parts: list[np.ndarray] = []
    eq_doc_parts: list[np.ndarray] = []
    eq_tgt_parts: list[np.ndarray] = []
    eq_hor_parts: list[np.ndarray] = []
    eq_occ_parts: list[np.ndarray] = []
    eq_cens_parts: list[np.ndarray] = []

    off = 0
    for i, it in enumerate(items):
        ln = lens[i]
        end = off + ln
        code[off:end] = it["code"]
        num_q[off:end] = it["num_q"]
        num_z[off:end] = it["num_z"]
        has_num[off:end] = it["has_num"]
        if "delta_z" in it:
            delta_z[off:end] = it["delta_z"]
        if "has_prev" in it:
            has_prev[off:end] = it["has_prev"]
        age_yrs[off:end] = it["age_yrs"]
        dt_min[off:end] = it["dt_min"]
        t_m = it["time_min"]
        time_min[off:end] = t_m
        pos_ids[off:end] = np.arange(ln, dtype=np.int64)
        ts_pos[off:end] = it["ts_pos_id"]
        is_pref[off:end] = it["is_prefix"]
        doc_id[off:end] = i

        pg = float(it.get("pred_gap_min", 0.0))
        pred_gap[i] = pg
        pred_age[i] = float(it.get("pred_age_yrs", float(it["age_yrs"][-1]) if ln else 0.0))
        # All prefix tokens ([PATIENT], CEHR-GPT [SEX]/[AGE]) stay at recency 0.0;
        # clinical tokens measure exact recency to prediction_time t*
        if ln > 0:
            t_last = float(t_m[-1])
            rec_min[off:end] = np.where(
                it["is_prefix"], 0.0, np.maximum(0.0, (t_last - t_m) + pg)
            ).astype(np.float32)

        cu[i + 1] = end
        last_idx[i] = end - 1
        row_indices[i] = int(it.get("row_index", i))
        if "patient_feats" in it:
            p_feats[i] = it["patient_feats"]

        if age_days_arr is not None:
            if "age_days" in it:
                age_days_arr[off:end] = it["age_days"]
            else:
                age_days_arr[off:end] = np.asarray(it["age_yrs"], dtype=np.float32) * 365.25

        if "surv_anc_pos" in it and it["surv_anc_pos"].size > 0:
            n_a = int(it["surv_anc_pos"].size)
            anc_idx_parts.append(it["surv_anc_pos"] + off)
            anc_doc_parts.append(np.full(n_a, i, dtype=np.int64))
            anc_c_parts.append(it["surv_c_days"])
            anc_dt_parts.append(it["surv_next_dt"])
            if "surv_anc_gap_min" in it:
                anc_gap_parts.append(it["surv_anc_gap_min"])
            if "surv_anc_age_yrs" in it:
                anc_age_parts.append(it["surv_anc_age_yrs"])
            if "surv_tail_codes" in it:
                anc_tc_parts.append(it["surv_tail_codes"])
                anc_tdt_parts.append(it["surv_tail_dt"])
                if "surv_tail_inv_p" in it:
                    anc_tinvp_parts.append(it["surv_tail_inv_p"])
        if "eq_anc_pos" in it and it["eq_anc_pos"].size > 0:
            n_q = int(it["eq_anc_pos"].size)
            eq_anc_parts.append(it["eq_anc_pos"] + off)
            eq_doc_parts.append(np.full(n_q, i, dtype=np.int64))
            eq_tgt_parts.append(it["eq_target_code"])
            eq_hor_parts.append(it["eq_horizon_days"])
            eq_occ_parts.append(it["eq_y_occurs"])
            eq_cens_parts.append(it["eq_y_cens"])
        off = end

    # Close trailing pad segment so fla varlen kernels cover [0, tot_len] with zero uninit memory.
    # Give every pad token a distinct doc_id >= b_sz so FlexAttention is O(T) diagonal on tail packs
    # instead of dense O(pad_len^2), while still excluding pad from real docs (< b_sz).
    if pad_len > 0:
        doc_id[off:] = b_sz + np.arange(pad_len, dtype=np.int64)
        pos_ids[off:] = np.arange(pad_len, dtype=np.int64)
        ts_pos[off:] = np.arange(pad_len, dtype=np.int64)
        cu[b_sz + 1] = tot_len

    surv_anc_t: torch.Tensor | None = None
    surv_doc_t: torch.Tensor | None = None
    surv_c_t: torch.Tensor | None = None
    surv_dt_t: torch.Tensor | None = None
    surv_gap_t: torch.Tensor | None = None
    surv_age_t: torch.Tensor | None = None
    surv_tc_t: torch.Tensor | None = None
    surv_tdt_t: torch.Tensor | None = None
    surv_pos_s_t: torch.Tensor | None = None
    surv_pos_c_t: torch.Tensor | None = None
    surv_pos_dt_t: torch.Tensor | None = None
    surv_pos_inv_p_t: torch.Tensor | None = None
    if anc_idx_parts:
        a_idx = np.concatenate(anc_idx_parts)
        a_doc = np.concatenate(anc_doc_parts)
        a_c = np.concatenate(anc_c_parts)
        a_dt = np.concatenate(anc_dt_parts, axis=0)
        a_gap = np.concatenate(anc_gap_parts) if len(anc_gap_parts) == len(anc_idx_parts) else None
        a_age = np.concatenate(anc_age_parts) if len(anc_age_parts) == len(anc_idx_parts) else None
        a_tc = (
            np.concatenate(anc_tc_parts, axis=0)
            if len(anc_tc_parts) == len(anc_idx_parts)
            else None
        )
        a_tdt = (
            np.concatenate(anc_tdt_parts, axis=0)
            if len(anc_tdt_parts) == len(anc_idx_parts)
            else None
        )
        a_tinvp = (
            np.concatenate(anc_tinvp_parts, axis=0)
            if len(anc_tinvp_parts) == len(anc_idx_parts)
            else None
        )
        if surv_max_anchors_pack > 0 and a_idx.size > surv_max_anchors_pack:
            # Unbiased reproducible random subsampling (avoids deterministic spacing bias)
            seed_sub = (
                int(a_idx.size) * 1_000_003 + int(row_indices[0]) * 9_176 + int(a_idx[-1]) * 31
            ) & 0x7FFFFFFF
            rng_sub = np.random.default_rng(seed_sub)
            pick = np.sort(
                rng_sub.choice(a_idx.size, size=int(surv_max_anchors_pack), replace=False)
            )
            a_idx, a_doc, a_c, a_dt = a_idx[pick], a_doc[pick], a_c[pick], a_dt[pick]
            if a_gap is not None:
                a_gap = a_gap[pick]
            if a_age is not None:
                a_age = a_age[pick]
            if a_tc is not None and a_tdt is not None:
                a_tc, a_tdt = a_tc[pick], a_tdt[pick]
            if a_tinvp is not None:
                a_tinvp = a_tinvp[pick]
        surv_anc_t = torch.from_numpy(a_idx)
        surv_doc_t = torch.from_numpy(a_doc)
        surv_c_t = torch.from_numpy(a_c)
        surv_dt_t = torch.from_numpy(a_dt)
        if a_gap is not None:
            surv_gap_t = torch.from_numpy(a_gap)
        if a_age is not None:
            surv_age_t = torch.from_numpy(a_age)
        if a_tc is not None and a_tdt is not None:
            surv_tc_t = torch.from_numpy(a_tc)
            surv_tdt_t = torch.from_numpy(a_tdt)
            nz_s, nz_p = np.nonzero((a_tc >= 3) & np.isfinite(a_tdt))
            surv_pos_s_t = torch.from_numpy(nz_s.astype(np.int64))
            surv_pos_c_t = torch.from_numpy(a_tc[nz_s, nz_p].astype(np.int64))
            surv_pos_dt_t = torch.from_numpy(a_tdt[nz_s, nz_p].astype(np.float32))
            if a_tinvp is not None:
                surv_pos_inv_p_t = torch.from_numpy(a_tinvp[nz_s].astype(np.float32))

    eq_anc_t: torch.Tensor | None = None
    eq_doc_t: torch.Tensor | None = None
    eq_tgt_t: torch.Tensor | None = None
    eq_hor_t: torch.Tensor | None = None
    eq_occ_t: torch.Tensor | None = None
    eq_cens_t: torch.Tensor | None = None
    if eq_anc_parts:
        ea = np.concatenate(eq_anc_parts).astype(np.int64, copy=False)
        ed = np.concatenate(eq_doc_parts).astype(np.int64, copy=False)
        et = np.concatenate(eq_tgt_parts).astype(np.int64, copy=False)
        eh = np.concatenate(eq_hor_parts).astype(np.float32, copy=False)
        eo = np.concatenate(eq_occ_parts).astype(np.float32, copy=False)
        ec = np.concatenate(eq_cens_parts).astype(np.float32, copy=False)
        if eq_max_queries_pack > 0 and ea.size > eq_max_queries_pack:
            pick_q = np.linspace(0, ea.size - 1, eq_max_queries_pack, dtype=np.int64)
            ea, ed, et, eh, eo, ec = (
                ea[pick_q],
                ed[pick_q],
                et[pick_q],
                eh[pick_q],
                eo[pick_q],
                ec[pick_q],
            )
        eq_anc_t = torch.from_numpy(ea)
        eq_doc_t = torch.from_numpy(ed)
        eq_tgt_t = torch.from_numpy(et)
        eq_hor_t = torch.from_numpy(eh)
        eq_occ_t = torch.from_numpy(eo)
        eq_cens_t = torch.from_numpy(ec)

    return PackedBatch(
        code=torch.from_numpy(code).unsqueeze(0),
        num_q=torch.from_numpy(num_q).unsqueeze(0),
        num_z=torch.from_numpy(num_z).unsqueeze(0),
        has_num=torch.from_numpy(has_num).unsqueeze(0),
        age_yrs=torch.from_numpy(age_yrs).unsqueeze(0),
        dt_min=torch.from_numpy(dt_min).unsqueeze(0),
        time_min=torch.from_numpy(time_min).unsqueeze(0),
        position_ids=torch.from_numpy(pos_ids).unsqueeze(0),
        ts_pos_id=torch.from_numpy(ts_pos).unsqueeze(0),
        is_prefix=torch.from_numpy(is_pref).unsqueeze(0),
        doc_id=torch.from_numpy(doc_id),
        cu_seqlens=torch.from_numpy(cu),
        last_idx=torch.from_numpy(last_idx),
        recency_min=torch.from_numpy(rec_min),
        row_indices=torch.from_numpy(row_indices),
        patient_feats=torch.from_numpy(p_feats),
        pred_gap_min=torch.from_numpy(pred_gap),
        pred_age_yrs=torch.from_numpy(pred_age),
        surv_anc_idx=surv_anc_t,
        surv_anc_doc=surv_doc_t,
        surv_c_days=surv_c_t,
        surv_next_dt=surv_dt_t,
        surv_anc_gap_min=surv_gap_t,
        surv_anc_age_yrs=surv_age_t,
        surv_tail_codes=surv_tc_t,
        surv_tail_dt=surv_tdt_t,
        surv_tail_pos_s=surv_pos_s_t,
        surv_tail_pos_c=surv_pos_c_t,
        surv_tail_pos_dt=surv_pos_dt_t,
        surv_tail_pos_inv_p=surv_pos_inv_p_t,
        real_tot=int(tot_real),
        age_days=None if age_days_arr is None else torch.from_numpy(age_days_arr).unsqueeze(0),
        eq_anc_idx=eq_anc_t,
        eq_doc_id=eq_doc_t,
        eq_target_code=eq_tgt_t,
        eq_horizon_days=eq_hor_t,
        eq_y_occurs=eq_occ_t,
        eq_y_cens=eq_cens_t,
        delta_z=torch.from_numpy(delta_z).unsqueeze(0),
        has_prev=torch.from_numpy(has_prev).unsqueeze(0),
    )


class PackedBatchSampler:
    """Deterministic multi-rank-aware variable-length batch sampler with zero dropped tokens."""

    def __init__(
        self,
        lengths: NDArray[np.int64],
        *,
        pack_tokens: int,
        shuffle: bool = True,
        drop_last: bool = False,
        seed: int = 1,
        safety_margin: float = 1.0,
        rank: int = 0,
        world_size: int = 1,
    ) -> None:
        self.lengths = np.asarray(lengths, dtype=np.int64)
        self.pack_tokens = int(pack_tokens)
        self.shuffle = bool(shuffle)
        self.drop_last = bool(drop_last)
        self.seed = int(seed)
        self.safety_margin = float(safety_margin)
        self.rank = int(rank)
        self.world_size = max(1, int(world_size))
        self.epoch = 0
        self._batches = self._build()

    def _build(self) -> list[list[int]]:
        all_b = pack_indices(
            self.lengths,
            pack_tokens=self.pack_tokens,
            shuffle=self.shuffle,
            drop_last=self.drop_last,
            seed=self.seed,
            epoch=self.epoch,
            safety_margin=self.safety_margin,
        )
        if self.world_size == 1:
            return all_b
        # Truncate to exact multiple of world_size so all DDP ranks execute identical steps
        usable = (len(all_b) // self.world_size) * self.world_size
        if usable == 0 and all_b:
            return [all_b[self.rank % len(all_b)]]
        return all_b[self.rank : usable : self.world_size]

    def set_epoch(self, epoch: int) -> None:
        """Advance epoch index and rebuild deterministic packed batches."""
        self.epoch = int(epoch)
        self._batches = self._build()

    def __len__(self) -> int:
        return len(self._batches)

    def __iter__(self) -> Iterator[list[int]]:
        return iter(self._batches)
