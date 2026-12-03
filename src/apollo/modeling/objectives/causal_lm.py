"""Pure autoregressive causal language-modeling objective and foundation model.

Shared by paper-faithful discrete-token baselines:
  - ``CLMBR-T`` (chronological clinical code sequences)
  - ``CEHR-GPT`` (visit-structured ``[VS] ... [VE] [ATT]`` sequences)
  - ``ETHOS / MEICAR`` (decile numeric ``Q1..Q10`` + log time-delta ``DT_*`` sequences)
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any, Literal, overload

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from numpy.typing import NDArray

from apollo.core.errors import SpecError
from apollo.core.specs import BOS_ID, PAD_ID, UNK_ID, ModelSpec
from apollo.modeling.backbones import build_backbone
from apollo.modeling.embeddings import RMSNorm, TimePLR
from apollo.modeling.objectives._utils import (
    chunked_lm_cross_entropy_sum,
    pow2_pad_len,
    zero_params_touch,
)
from apollo.modeling.packing import PackedBatch, collate_packed


def _pred_gap_dt_step_mask(
    base_valid: torch.Tensor,
    dt_table: torch.Tensor,
    gap_dt_mask: torch.Tensor,
    rem_gap: float,
) -> tuple[torch.Tensor, float]:
    """Return ``(valid_token_mask, snap_floor_dt)`` for discrete-bucket ``pred_gap`` conditioning.

    ETHOS and CEHR-GPT encode waiting times by flooring to the largest bucket ``<= dt`` (and
    repeating the max bucket for multi-year gaps). Accordingly:
      - When ``rem_gap >= max_dt``, restrict strictly to the max-DT bucket (preventing stalls on
        short ``DT_5m`` tokens).
      - When ``0 < rem_gap < max_dt``, allow the unique floor bucket containing ``rem_gap`` plus
        all larger buckets (preventing floor-bucket overshoot that kills short horizons).
        Sampling that floor bucket snaps elapsed time cleanly to ``pred_gap``.
    """
    avail = base_valid & gap_dt_mask
    if not bool(avail.any().item()):
        return base_valid, 0.0
    pos_dts = dt_table[avail]
    max_dt = float(pos_dts.max().item())
    if rem_gap >= max_dt:
        return avail & (dt_table >= max_dt - 1e-6), 0.0
    le = pos_dts[pos_dts <= rem_gap + 1e-6]
    floor_dt = float(le.max().item()) if le.numel() > 0 else 0.0
    if floor_dt > 0.0:
        return avail & (dt_table >= floor_dt - 1e-6), floor_dt
    return avail & (dt_table >= rem_gap - 1e-6), 0.0


class TokenInputEmbedding(nn.Module):
    """Standard discrete token embedding exposing ``code_emb`` for uniform checkpointing."""

    def __init__(self, vocab_size: int, hidden_size: int, *, use_in_norm: bool = False) -> None:
        super().__init__()
        self.vocab_size = int(vocab_size)
        self.hidden_size = int(hidden_size)
        self.code_emb = nn.Embedding(self.vocab_size, self.hidden_size, padding_idx=PAD_ID)
        nn.init.normal_(self.code_emb.weight, mean=0.0, std=0.02)
        with torch.no_grad():
            self.code_emb.weight[PAD_ID].zero_()
        self.in_norm: nn.Module = RMSNorm(self.hidden_size) if use_in_norm else nn.Identity()

    def forward(self, batch: PackedBatch, c_t: torch.Tensor | None = None) -> torch.Tensor:
        """Embed discrete token IDs ``[1, T] -> [1, T, H]``."""
        del c_t
        x = self.in_norm(self.code_emb(batch.code))
        if x.is_cuda and torch.is_autocast_enabled("cuda"):
            x = x.to(torch.get_autocast_dtype("cuda"))
        return x


def causal_lm_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    keep_mask: torch.Tensor,
) -> tuple[torch.Tensor, float]:
    """Compute exact masked next-token cross-entropy loss over non-prefix clinical tokens."""
    n_k = int(keep_mask.sum().item())
    if n_k == 0:
        return logits.sum() * 0.0, 0.0
    loss = F.cross_entropy(logits[keep_mask].float(), targets[keep_mask], reduction="mean")
    return loss, float(n_k)


class CausalLMFoundationModel(nn.Module):
    """Autoregressive causal decoder foundation model for CLMBR-T, CEHR-GPT, and ETHOS/MEICAR."""

    def __init__(self, spec: ModelSpec) -> None:
        super().__init__()
        self.spec = spec
        # Only instantiate time_plr when the backbone actually consumes c_t (prevents DDP unused
        # parameter crashes on causal_transformer baselines).
        self.time_plr: TimePLR | None = (
            TimePLR(d_c=spec.time_dim)
            if (spec.backbone == "hybrid_gdn2" and spec.use_ada_rmsnorm)
            else None
        )
        self.input_emb = TokenInputEmbedding(spec.vocab_size, spec.hidden_size)
        self.backbone = build_backbone(spec)
        self.lm_head = nn.Linear(spec.hidden_size, spec.vocab_size, bias=False)
        if not spec.untie_lm_head:
            self.lm_head.weight = self.input_emb.code_emb.weight
        else:
            nn.init.normal_(self.lm_head.weight, mean=0.0, std=0.02)
        self.surv_head: nn.Module | None = None

    @overload
    def encode(self, batch: PackedBatch, *, return_x0: Literal[False] = False) -> torch.Tensor: ...

    @overload
    def encode(
        self, batch: PackedBatch, *, return_x0: Literal[True]
    ) -> tuple[torch.Tensor, torch.Tensor]: ...

    def encode(
        self, batch: PackedBatch, *, return_x0: bool = False
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """Encode a packed token sequence into contextual hidden states ``[1, T, H]``."""
        c_t = self.time_plr(batch.dt_min, batch.age_yrs) if self.time_plr is not None else None
        x0 = self.input_emb(batch, c_t)
        h = self.backbone.forward_packed(
            x0,
            time_min=batch.time_min,
            ts_pos_id=batch.position_ids,
            cu_seqlens=batch.cu_seqlens,
            doc_ids=batch.doc_id,
            c_t=c_t,
            dt_min=batch.dt_min,
            is_prefix_1d=batch.is_prefix[0],
        )
        if return_x0:
            return h, x0
        return h

    def forward(
        self, batch: PackedBatch, *, surv_weight: float = 0.0
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """DDP-compatible pretraining forward entrypoint."""
        return self.pretrain_loss(batch, surv_weight=surv_weight)

    def pretrain_loss(
        self, batch: PackedBatch, *, surv_weight: float = 0.0
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Compute pure causal next-token cross-entropy loss (chunked FP32 CE)."""
        del surv_weight
        h = self.encode(batch)
        h_in = h[0, :-1]
        tgt = batch.code[0, 1:]
        keep = (tgt != PAD_ID) & (batch.position_ids[0, 1:] != 0) & (~batch.is_prefix[0, 1:])
        n_k = int(keep.sum().item())
        if n_k == 0:
            zero = zero_params_touch(h, self.lm_head)
            return zero, {
                "loss_total": 0.0,
                "loss_event": 0.0,
                "loss_code": 0.0,
                "loss_val": 0.0,
                "loss_dt": 0.0,
                "loss_surv": 0.0,
                "n_tok": 0.0,
            }
        loss_code = chunked_lm_cross_entropy_sum(self.lm_head, h_in[keep], tgt[keep]) / float(n_k)
        lc = float(loss_code.detach())
        return loss_code, {
            "loss_total": lc,
            "loss_event": lc,
            "loss_code": lc,
            "loss_val": 0.0,
            "loss_dt": 0.0,
            "loss_surv": 0.0,
            "n_tok": float(n_k),
        }

    @torch.no_grad()
    def generate(
        self,
        prefix_item: dict[str, Any],
        *,
        max_new_tokens: int = 256,
        max_horizon_min: float | None = None,
        token_to_dt_min: Callable[[int], float] | None = None,
        gap_token_ids: set[int] | Sequence[int] | None = None,
        visit_end_token_id: int | None = None,
        stop_token_ids: set[int] | list[int] | None = None,
        temperature: float = 1.0,
        max_context_len: int | None = None,
    ) -> dict[str, Any]:
        """Autoregressive discrete token trajectory rollout (for CEHR-GPT and ETHOS/MEICAR)."""
        was_training = self.training
        self.eval()
        dev = next(self.parameters()).device
        stop_set = {int(c) for c in (stop_token_ids or ())}
        max_ctx = int(max_context_len or self.spec.max_position_embeddings)

        codes = [int(x) for x in np.asarray(prefix_item["code"]).tolist()]
        t_min = [float(x) for x in np.asarray(prefix_item["time_min"]).tolist()]
        is_pref = [bool(x) for x in np.asarray(prefix_item["is_prefix"]).tolist()]
        n_pref = 0
        while n_pref < len(is_pref) and is_pref[n_pref]:
            n_pref += 1
        n_pref = max(1, min(n_pref, max_ctx - 1))

        pred_gap = max(0.0, float(prefix_item.get("pred_gap_min", 0.0)))
        v_sz = int(self.spec.vocab_size)
        dt_table: torch.Tensor | None = None
        gap_dt_mask: torch.Tensor | None = None
        has_dt_tokens = False
        if token_to_dt_min is not None:
            dt_vals = [max(0.0, float(token_to_dt_min(tid))) for tid in range(v_sz)]
            dt_table = torch.tensor(dt_vals, device=dev, dtype=torch.float32)
            if gap_token_ids is not None:
                gap_dt_mask = torch.zeros(v_sz, dtype=torch.bool, device=dev)
                for tid in gap_token_ids:
                    ti = int(tid)
                    if 0 <= ti < v_sz and dt_vals[ti] > 0.0:
                        gap_dt_mask[ti] = True
            else:
                gap_dt_mask = dt_table > 0.0
            has_dt_tokens = bool(gap_dt_mask.any().item())

        base_valid = torch.ones(v_sz, dtype=torch.bool, device=dev)
        base_valid[PAD_ID] = False
        base_valid[BOS_ID] = False
        if v_sz > 3:
            base_valid[UNK_ID] = False

        # For CEHR-GPT, an ongoing visit ends on a clinical code rather than [VE]; do not force
        # an inter-visit ATT token mid-visit until the open visit closes.
        in_open_visit = bool(
            visit_end_token_id is not None
            and len(codes) > n_pref
            and codes[-1] != int(visit_end_token_id)
        )

        elapsed_from_last = 0.0
        gen_tokens: list[int] = []
        stopped = False
        hit_horizon = False

        for _ in range(int(max_new_tokens)):
            if len(codes) >= max_ctx:
                keep_tail = max(1, max_ctx - n_pref)
                tail_t = t_min[-keep_tail:]
                base_t = tail_t[0] if tail_t else 0.0
                codes = [*codes[:n_pref], *codes[-keep_tail:]]
                t_min = [*([0.0] * n_pref), *(max(0.0, t - base_t) for t in tail_t)]
                is_pref = [*([True] * n_pref), *([False] * keep_tail)]

            ln = len(codes)
            t_arr = np.array(t_min, dtype=np.float32)
            dt_arr = np.zeros(ln, dtype=np.float32)
            if ln > 1:
                dt_arr[1:] = np.maximum(0.0, t_arr[1:] - t_arr[:-1])
            item = {
                "code": np.array(codes, dtype=np.int64),
                "num_q": np.zeros(ln, dtype=np.float32),
                "num_z": np.zeros(ln, dtype=np.float32),
                "has_num": np.zeros(ln, dtype=np.float32),
                "age_yrs": np.full(
                    ln, float(prefix_item.get("pred_age_yrs", 50.0)), dtype=np.float32
                ),
                "dt_min": dt_arr,
                "time_min": t_arr,
                "ts_pos_id": np.arange(ln, dtype=np.int64),
                "is_prefix": np.array(is_pref, dtype=bool),
                "patient_feats": np.zeros(5, dtype=np.float32),
            }
            pad_len = pow2_pad_len(ln, min_pad=128, max_pad=max_ctx)
            batch = collate_packed([item], fixed_total_len=pad_len).to(dev)
            with torch.amp.autocast(
                device_type=dev.type, dtype=torch.bfloat16, enabled=(dev.type == "cuda")
            ):
                h = self.encode(batch)
            h_last = h[0, batch.last_idx]
            logits = self.lm_head(h_last.to(self.lm_head.weight.dtype)).float()[0]
            step_valid = base_valid
            snap_floor_dt = 0.0
            if (
                has_dt_tokens
                and dt_table is not None
                and gap_dt_mask is not None
                and (not in_open_visit)
                and elapsed_from_last < pred_gap
            ):
                step_valid, snap_floor_dt = _pred_gap_dt_step_mask(
                    base_valid, dt_table, gap_dt_mask, pred_gap - elapsed_from_last
                )
            logits = logits.masked_fill(~step_valid, -float("inf"))
            probs = F.softmax(logits / max(1e-4, float(temperature)), dim=-1)
            tok = int(torch.multinomial(probs, num_samples=1).item())
            dt_step = float(dt_table[tok].item()) if dt_table is not None else 0.0
            if snap_floor_dt > 0.0 and abs(dt_step - snap_floor_dt) <= 1e-6:
                elapsed_from_last = max(elapsed_from_last + dt_step, pred_gap)
            else:
                elapsed_from_last += max(0.0, dt_step)
            if in_open_visit and visit_end_token_id is not None and tok == int(visit_end_token_id):
                in_open_visit = False
            elapsed_after_pred = elapsed_from_last - pred_gap
            if max_horizon_min is not None and elapsed_after_pred > float(max_horizon_min):
                hit_horizon = True
                break
            if (not has_dt_tokens) or in_open_visit or elapsed_from_last >= pred_gap:
                gen_tokens.append(tok)
            codes.append(tok)
            t_min.append((t_min[-1] if t_min else 0.0) + max(0.0, dt_step))
            is_pref.append(False)
            if tok in stop_set:
                stopped = True
                break

        if was_training:
            self.train()
        return {
            "generated_tokens": gen_tokens,
            "stopped_by_terminal": stopped,
            "hit_horizon": hit_horizon,
            "truncated_by_token_cap": not (stopped or hit_horizon),
            "total_elapsed_min": max(0.0, elapsed_from_last - pred_gap),
        }

    @torch.no_grad()
    def predict_rollout_risk_batch(
        self,
        prefix_items: Sequence[dict[str, Any]],
        *,
        target_codes: set[int] | Sequence[int],
        horizon_min: float,
        n_rollouts: int = 16,
        max_new_tokens: int = 256,
        method: Literal["rao_blackwell", "mc"] = "rao_blackwell",
        token_to_dt_min: Callable[[int], float] | None = None,
        gap_token_ids: set[int] | Sequence[int] | None = None,
        visit_end_token_id: int | None = None,
        stop_token_ids: set[int] | list[int] | None = None,
        allowed_vocab_mask: torch.Tensor | NDArray[np.bool_] | None = None,
        temperature: float = 1.0,
        pack_tokens: int = 32768,
        max_context_len: int | None = None,
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Batched discrete-token rollout zero-shot risk (survival-weighted RB or MC).

        Returns ``(probs, coverage)`` of shape ``(len(prefix_items),)``.
        """
        n_items = len(prefix_items)
        if n_items == 0:
            return np.zeros(0, dtype=np.float64), np.zeros(0, dtype=np.float64)
        if method not in ("rao_blackwell", "mc"):
            raise SpecError(f"Invalid rollout method {method!r}; expected 'rao_blackwell' or 'mc'")

        v_sz = int(self.spec.vocab_size)
        targets = sorted({int(c) for c in target_codes if 3 <= int(c) < v_sz})
        if not targets:
            raise SpecError(
                f"target_codes={list(target_codes)} matched 0 valid clinical tokens "
                f"(vocab_size={v_sz})"
            )

        was_training = self.training
        self.eval()
        dev = next(self.parameters()).device
        stop_set = {int(c) for c in (stop_token_ids or ())}
        target_set = set(targets)
        target_t = torch.tensor(targets, device=dev, dtype=torch.long)
        max_ctx = int(max_context_len or self.spec.max_position_embeddings)
        n_r = max(1, int(n_rollouts))
        h_min = float(horizon_min)

        dt_table: torch.Tensor | None = None
        gap_dt_mask: torch.Tensor | None = None
        has_dt_tokens = False
        if token_to_dt_min is not None:
            dt_vals = [max(0.0, float(token_to_dt_min(tid))) for tid in range(v_sz)]
            dt_table = torch.tensor(dt_vals, device=dev, dtype=torch.float32)
            if gap_token_ids is not None:
                gap_dt_mask = torch.zeros(v_sz, dtype=torch.bool, device=dev)
                for tid in gap_token_ids:
                    ti = int(tid)
                    if 0 <= ti < v_sz and dt_vals[ti] > 0.0:
                        gap_dt_mask[ti] = True
            else:
                gap_dt_mask = dt_table > 0.0
            has_dt_tokens = bool(gap_dt_mask.any().item())

        base_valid = torch.ones(v_sz, dtype=torch.bool, device=dev)
        base_valid[PAD_ID] = False
        base_valid[BOS_ID] = False
        if v_sz > 3:
            base_valid[UNK_ID] = False
        if allowed_vocab_mask is not None:
            am = torch.as_tensor(allowed_vocab_mask, dtype=torch.bool, device=dev).reshape(-1)
            if am.numel() != v_sz:
                raise SpecError(f"allowed_vocab_mask length ({am.numel()}) != vocab_size ({v_sz})")
            base_valid = base_valid & am
        if not bool(base_valid.any().item()):
            raise SpecError("allowed_vocab_mask leaves 0 valid clinical vocabulary tokens")
        if not any(bool(base_valid[c].item()) for c in targets):
            raise SpecError(
                f"All requested rollout targets {targets} are masked out by allowed_vocab_mask"
            )

        probs_out = np.zeros(n_items, dtype=np.float64)
        cov_out = np.zeros(n_items, dtype=np.float64)
        if h_min <= 0.0:
            cov_out.fill(1.0)
            if was_training:
                self.train()
            return probs_out, cov_out

        max_init_len = max(len(it["code"]) for it in prefix_items)
        est_len = min(max_ctx, max_init_len + min(int(max_new_tokens), 64))
        paths_per_chunk = max(n_r, int(pack_tokens) // max(64, est_len))
        patients_per_chunk = max(1, paths_per_chunk // n_r)

        for p0 in range(0, n_items, patients_per_chunk):
            p1 = min(n_items, p0 + patients_per_chunk)
            b_cur = p1 - p0
            n_paths = b_cur * n_r

            states: list[dict[str, Any]] = []
            for bi in range(b_cur):
                src = prefix_items[p0 + bi]
                base_codes = [int(x) for x in np.asarray(src["code"]).tolist()]
                base_t = [float(x) for x in np.asarray(src["time_min"]).tolist()]
                base_pref = [bool(x) for x in np.asarray(src["is_prefix"]).tolist()]
                n_pref = 0
                while n_pref < len(base_pref) and base_pref[n_pref]:
                    n_pref += 1
                n_pref = max(1, min(n_pref, max_ctx - 1))
                pg = max(0.0, float(src.get("pred_gap_min", 0.0)))
                pred_age = float(src.get("pred_age_yrs", 50.0))
                open_v = bool(
                    visit_end_token_id is not None
                    and len(base_codes) > n_pref
                    and base_codes[-1] != int(visit_end_token_id)
                )
                for _ in range(n_r):
                    states.append(
                        {
                            "codes": list(base_codes),
                            "t_min": list(base_t),
                            "is_pref": list(base_pref),
                            "n_pref": n_pref,
                            "pred_gap": pg,
                            "pred_age": pred_age,
                            "elapsed_from_last": 0.0,
                            "in_open_visit": open_v,
                        }
                    )

            alive = np.ones(n_paths, dtype=bool)
            hit = np.zeros(n_paths, dtype=bool)
            covered = np.zeros(n_paths, dtype=bool)
            rb_sum = np.zeros(n_paths, dtype=np.float64)
            surv_w = np.ones(n_paths, dtype=np.float64)

            for _ in range(int(max_new_tokens)):
                act_idx = np.flatnonzero(alive)
                if act_idx.size == 0:
                    break

                items_act: list[dict[str, Any]] = []
                for idx in act_idx:
                    st = states[int(idx)]
                    codes = st["codes"]
                    n_pref = st["n_pref"]
                    if len(codes) >= max_ctx:
                        keep_tail = max(1, max_ctx - n_pref)
                        tail_t = st["t_min"][-keep_tail:]
                        base_t = tail_t[0] if tail_t else 0.0
                        st["codes"] = [*codes[:n_pref], *codes[-keep_tail:]]
                        st["t_min"] = [*([0.0] * n_pref), *(max(0.0, t - base_t) for t in tail_t)]
                        st["is_pref"] = [*([True] * n_pref), *([False] * keep_tail)]
                        codes = st["codes"]
                    ln = len(codes)
                    t_arr = np.array(st["t_min"], dtype=np.float32)
                    dt_arr = np.zeros(ln, dtype=np.float32)
                    if ln > 1:
                        dt_arr[1:] = np.maximum(0.0, t_arr[1:] - t_arr[:-1])
                    items_act.append(
                        {
                            "code": np.array(codes, dtype=np.int64),
                            "num_q": np.zeros(ln, dtype=np.float32),
                            "num_z": np.zeros(ln, dtype=np.float32),
                            "has_num": np.zeros(ln, dtype=np.float32),
                            "age_yrs": np.full(ln, st["pred_age"], dtype=np.float32),
                            "dt_min": dt_arr,
                            "time_min": t_arr,
                            "ts_pos_id": np.arange(ln, dtype=np.int64),
                            "is_prefix": np.array(st["is_pref"], dtype=bool),
                            "patient_feats": np.zeros(5, dtype=np.float32),
                        }
                    )

                tot_len = sum(int(it["code"].size) for it in items_act)
                max_pack = max(int(pack_tokens), max(int(it["code"].size) for it in items_act))
                sub_groups: list[tuple[list[int], list[dict[str, Any]]]] = []
                if tot_len <= max_pack:
                    sub_groups.append(([int(x) for x in act_idx], items_act))
                else:
                    cur_ids: list[int] = []
                    cur_its: list[dict[str, Any]] = []
                    cur_l = 0
                    for g_id, it in zip(act_idx, items_act, strict=True):
                        il = int(it["code"].size)
                        if cur_its and (cur_l + il > max_pack):
                            sub_groups.append((cur_ids, cur_its))
                            cur_ids, cur_its, cur_l = [], [], 0
                        cur_ids.append(int(g_id))
                        cur_its.append(it)
                        cur_l += il
                    if cur_its:
                        sub_groups.append((cur_ids, cur_its))

                for g_ids, g_its in sub_groups:
                    g_tot = sum(int(it["code"].size) for it in g_its)
                    g_pad = pow2_pad_len(g_tot, min_pad=128, max_pad=max(max_ctx, max_pack))
                    batch = collate_packed(g_its, fixed_total_len=g_pad).to(dev)
                    with torch.amp.autocast(
                        device_type=dev.type, dtype=torch.bfloat16, enabled=(dev.type == "cuda")
                    ):
                        h = self.encode(batch)
                    h_last = h[0, batch.last_idx]
                    logits = self.lm_head(h_last.to(self.lm_head.weight.dtype)).float()  # [G, V]

                    mask_g = base_valid.unsqueeze(0).expand(len(g_ids), -1).clone()
                    at_or_after_pred = np.ones(len(g_ids), dtype=bool)
                    snap_floors = np.zeros(len(g_ids), dtype=np.float64)
                    if has_dt_tokens and dt_table is not None and gap_dt_mask is not None:
                        for loc_i, gi in enumerate(g_ids):
                            st = states[gi]
                            if (not st["in_open_visit"]) and (
                                st["elapsed_from_last"] < st["pred_gap"]
                            ):
                                at_or_after_pred[loc_i] = False
                                m_i, fl_i = _pred_gap_dt_step_mask(
                                    base_valid,
                                    dt_table,
                                    gap_dt_mask,
                                    st["pred_gap"] - st["elapsed_from_last"],
                                )
                                mask_g[loc_i] = m_i
                                snap_floors[loc_i] = fl_i

                    logits = logits.masked_fill(~mask_g, -float("inf"))
                    probs = F.softmax(logits / max(1e-4, float(temperature)), dim=-1)

                    probs_for_sample = probs
                    if method == "rao_blackwell":
                        p_step_np = (
                            probs.index_select(1, target_t)
                            .sum(dim=-1)
                            .clamp(0.0, 1.0)
                            .cpu()
                            .numpy()
                            .astype(np.float64)
                        )
                        for loc_i, gi in enumerate(g_ids):
                            if at_or_after_pred[loc_i]:
                                ps = float(p_step_np[loc_i])
                                rb_sum[gi] += surv_w[gi] * ps
                                surv_w[gi] *= max(0.0, 1.0 - ps)
                                if surv_w[gi] <= 1e-12:
                                    alive[gi] = False
                                    covered[gi] = True
                        probs_nh = probs.clone()
                        # Zero target probability only on post-pred rows where targets were scored
                        post_rows = [i for i, flag in enumerate(at_or_after_pred) if flag]
                        if post_rows:
                            pr_t = torch.tensor(post_rows, device=dev, dtype=torch.long)
                            probs_nh[pr_t.unsqueeze(1), target_t.unsqueeze(0)] = 0.0
                        row_s = probs_nh.sum(dim=-1, keepdim=True)
                        probs_for_sample = torch.where(
                            row_s > 1e-12, probs_nh / row_s.clamp(min=1e-12), probs
                        )

                    toks = (
                        torch.multinomial(probs_for_sample, num_samples=1)
                        .squeeze(-1)
                        .cpu()
                        .tolist()
                    )
                    for loc_i, gi in enumerate(g_ids):
                        if not alive[gi]:
                            continue
                        st = states[gi]
                        tok = int(toks[loc_i])
                        dt_step = float(dt_table[tok].item()) if dt_table is not None else 0.0
                        fl_i = float(snap_floors[loc_i])
                        if fl_i > 0.0 and abs(dt_step - fl_i) <= 1e-6:
                            st["elapsed_from_last"] = max(
                                st["elapsed_from_last"] + dt_step, st["pred_gap"]
                            )
                        else:
                            st["elapsed_from_last"] += max(0.0, dt_step)
                        if (
                            st["in_open_visit"]
                            and visit_end_token_id is not None
                            and tok == int(visit_end_token_id)
                        ):
                            st["in_open_visit"] = False
                        elapsed_after_pred = st["elapsed_from_last"] - st["pred_gap"]
                        if elapsed_after_pred > h_min:
                            alive[gi] = False
                            covered[gi] = True
                            continue
                        if (
                            method == "mc"
                            and (
                                (not has_dt_tokens)
                                or st["in_open_visit"]
                                or st["elapsed_from_last"] >= st["pred_gap"]
                            )
                            and (tok in target_set)
                        ):
                            hit[gi] = True
                            alive[gi] = False
                            covered[gi] = True
                            continue
                        if tok in stop_set:
                            alive[gi] = False
                            covered[gi] = True
                            continue
                        st["codes"].append(tok)
                        st["t_min"].append(
                            (st["t_min"][-1] if st["t_min"] else 0.0) + max(0.0, dt_step)
                        )
                        st["is_pref"].append(False)

            if method == "rao_blackwell":
                p_chunk = np.clip(rb_sum.reshape(b_cur, n_r).mean(axis=1), 0.0, 1.0)
            else:
                p_chunk = hit.astype(np.float64).reshape(b_cur, n_r).mean(axis=1)
            probs_out[p0:p1] = p_chunk
            cov_out[p0:p1] = covered.astype(np.float64).reshape(b_cur, n_r).mean(axis=1)

        if was_training:
            self.train()
        return probs_out, cov_out

    @torch.no_grad()
    def predict_rollout_risk(
        self,
        prefix_item: dict[str, Any],
        *,
        target_codes: set[int] | list[int],
        horizon_min: float,
        n_rollouts: int = 8,
        max_new_tokens: int = 256,
        method: Literal["mc", "rao_blackwell"] = "mc",
        token_to_dt_min: Callable[[int], float] | None = None,
        gap_token_ids: set[int] | Sequence[int] | None = None,
        visit_end_token_id: int | None = None,
        stop_token_ids: set[int] | list[int] | None = None,
        allowed_vocab_mask: torch.Tensor | NDArray[np.bool_] | None = None,
        temperature: float = 1.0,
        pack_tokens: int = 32768,
    ) -> float:
        """Estimate trajectory probability ``P(target occurs within horizon_min)``."""
        probs, _ = self.predict_rollout_risk_batch(
            [prefix_item],
            target_codes=target_codes,
            horizon_min=horizon_min,
            n_rollouts=n_rollouts,
            max_new_tokens=max_new_tokens,
            method=method,
            token_to_dt_min=token_to_dt_min,
            gap_token_ids=gap_token_ids,
            visit_end_token_id=visit_end_token_id,
            stop_token_ids=stop_token_ids,
            allowed_vocab_mask=allowed_vocab_mask,
            temperature=temperature,
            pack_tokens=pack_tokens,
        )
        return float(probs[0])
