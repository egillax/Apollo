"""Downstream frozen probing (EP & linear), zero-shot evaluation, and warm-started LLRD FT."""

from __future__ import annotations

import functools
import json
import math
import time
import warnings
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal

import numpy as np
import polars as pl
import torch
import torch.nn as nn
import torch.nn.functional as F
from numpy.typing import NDArray
from scipy.optimize import minimize
from scipy.special import expit
from torch.utils.data import DataLoader

from apollo._kernels.binning import EthosTokenLayout
from apollo._kernels.ipcw import (
    bce_logloss,
    binary_metrics,
    compute_exposures,
    fit_hazard_temperature_and_baseline,
    hazards_to_cif,
    ipcw_metrics,
    make_interval_edges,
    marginal_log_hazards,
    pe_competing_risk_nll_numpy,
)
from apollo._kernels.visits import CehrGptTokenLayout
from apollo.core.errors import DataError, SpecError, TrainingError
from apollo.core.specs import AdaptSpec, SplitName
from apollo.data.builder import q_probs_for_grid_len, quantile_grid_probs
from apollo.data.cohorts import TaskCohort
from apollo.data.store import (
    SurvivalTargetSpec,
    TimelineStore,
    VocabAligner,
    is_death_code_str,
)
from apollo.engine.evaluate import (
    evaluate_and_save_binary,
    evaluate_and_save_competing_risk,
    evaluate_and_save_competing_risk_probs,
)
from apollo.modeling.adapters.null_key_ep import DownstreamClassifier
from apollo.modeling.io import (
    checkpoint_weights_sha256,
    load_adapter_state,
    load_checkpoint,
    save_adapter_state,
    save_checkpoint,
)
from apollo.modeling.model import ApolloFoundationModel
from apollo.modeling.objectives.causal_lm import CausalLMFoundationModel
from apollo.modeling.objectives.delphi import DelphiFoundationModel
from apollo.modeling.objectives.every_query import EveryQueryFoundationModel
from apollo.modeling.objectives.motor import MotorFoundationModel
from apollo.modeling.objectives.unified_gen_surv import ApolloQuerySurvHead
from apollo.modeling.packing import PackedBatch, PackedBatchSampler, collate_packed
from apollo.modeling.registry import FoundationModel
from apollo.modeling.survival import pe_competing_risk_loss_torch
from apollo.modeling.views import DownstreamViewDataset, build_downstream_dataset


def _all_params_cuda(groups: list[dict[str, Any]]) -> bool:
    params = [p for g in groups for p in g["params"]]
    return bool(params) and all(p.is_cuda for p in params)


def _json_safe(v: Any) -> Any:  # noqa: ANN401
    if isinstance(v, float) and not math.isfinite(v):
        return None
    if isinstance(v, dict):
        return {k: _json_safe(val) for k, val in v.items()}
    if isinstance(v, list):
        return [_json_safe(x) for x in v]
    return v


def _reset_progress_jsonl(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("", encoding="utf-8")


def _append_progress_jsonl(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(_json_safe(row), allow_nan=False) + "\n"
    with path.open("a", encoding="utf-8") as f:
        f.write(line)
        f.flush()


def _fmt_metric(v: Any, prec: int = 4) -> str:  # noqa: ANN401
    if v is None or isinstance(v, bool):
        return "nan"
    try:
        fv = float(v)
    except (TypeError, ValueError):
        return "nan"
    return f"{fv:.{prec}f}" if math.isfinite(fv) else "nan"


def _format_eval_progress_line(stage: str, cohort_name: str, row: dict[str, Any]) -> str:
    star = " *" if row.get("is_best") else ""
    parts = [
        f"[{stage} {cohort_name}]",
        f"ep={_fmt_metric(row.get('epoch'), 2)}",
        f"step={int(row.get('step', 0))}/{int(row.get('total_steps', 0))}",
        f"tr_nll={_fmt_metric(row.get('train_nll'), 4)}",
        f"tu_nll={_fmt_metric(row.get('tuning_nll'), 4)}",
        f"best={_fmt_metric(row.get('best_tuning_nll'), 4)}",
        f"tu_roc={_fmt_metric(row.get('tuning_auroc'), 4)}",
    ]
    if row.get("tuning_auprc") is not None:
        parts.append(f"tu_ap={_fmt_metric(row.get('tuning_auprc'), 4)}")
    if row.get("tuning_oe") is not None:
        parts.append(f"tu_oe={_fmt_metric(row.get('tuning_oe'), 3)}")
    if row.get("tuning_temp") is not None:
        parts.append(f"T={_fmt_metric(row.get('tuning_temp'), 2)}")
    pat = int(row.get("patience", 0))
    no_imp = int(row.get("no_improve", 0))
    parts.append(f"no_imp={no_imp}/{pat}" if pat > 0 else f"no_imp={no_imp}")
    parts.append(f"t={_fmt_metric(row.get('elapsed_s'), 1)}s{star}")
    return " ".join(parts)


def _probs_to_logits(p: NDArray[np.float64], eps: float = 1e-7) -> NDArray[np.float64]:
    pc = np.clip(np.asarray(p, dtype=np.float64), eps, 1.0 - eps)
    return np.log(pc / (1.0 - pc))


def apply_temperature_probs(p: NDArray[np.float64], temp: float) -> NDArray[np.float64]:
    """Apply positive scalar temperature scaling ``sigmoid(logit(p) / temp)``."""
    t = float(temp)
    if abs(t - 1.0) < 1e-7:
        return np.asarray(p, dtype=np.float64)
    z = _probs_to_logits(p) / t
    return 1.0 / (1.0 + np.exp(-np.clip(z, -35.0, 35.0)))


def fit_temperature_binary(
    y_tu: NDArray[np.int8] | NDArray[np.float64],
    p_tu: NDArray[np.float64],
    *,
    t_min: float = 0.25,
    t_max: float = 4.0,
) -> tuple[float, float, NDArray[np.float64]]:
    """Exact strictly-convex 1-DOF temperature scaling on tuning logits.

    Returns ``(best_temp, cal_nll, p_tu_cal)`` with guaranteed ``cal_nll <= raw_nll``.
    Falls back cleanly to ``temp=1.0`` on empty, non-finite, or single-class tuning splits.
    """
    yf = np.asarray(y_tu, dtype=np.float64)
    pf = np.asarray(p_tu, dtype=np.float64)
    if (
        yf.size == 0
        or not np.all(np.isfinite(yf))
        or not np.all(np.isfinite(pf))
        or float(np.min(yf)) == float(np.max(yf))
    ):
        return 1.0, bce_logloss(yf, pf), pf
    z = _probs_to_logits(pf)
    a_lo, a_hi = 1.0 / float(t_max), 1.0 / float(t_min)

    def _nll(a_val: float) -> float:
        az = np.clip(a_val * z, -35.0, 35.0)
        return float(np.mean(np.logaddexp(0.0, az) - yf * az))

    a = 1.0
    cur_loss = _nll(a)
    for _ in range(20):
        az = np.clip(a * z, -35.0, 35.0)
        sig = 1.0 / (1.0 + np.exp(-az))
        grad = float(np.mean((sig - yf) * z))
        hess = float(np.mean(sig * (1.0 - sig) * z * z))
        if hess < 1e-12 or abs(grad) < 1e-9:
            break
        a_cand = float(np.clip(a - grad / hess, a_lo, a_hi))
        if abs(a_cand - a) < 1e-9:
            break
        cand_loss = _nll(a_cand)
        bt = 0
        while cand_loss > cur_loss + 1e-12 and bt < 10:
            a_cand = 0.5 * (a + a_cand)
            cand_loss = _nll(a_cand)
            bt += 1
        if cand_loss <= cur_loss + 1e-12:
            a, cur_loss = a_cand, cand_loss
        else:
            break

    best_temp = 1.0 / a
    p_cal = 1.0 / (1.0 + np.exp(-np.clip(a * z, -35.0, 35.0)))
    return float(best_temp), float(cur_loss), p_cal


def _count_opt_steps_per_epoch(batches: list[list[int]], min_batch_patients: int) -> int:
    if not batches:
        return 1
    if min_batch_patients <= 0:
        return len(batches)
    n_steps = 0
    acc = 0
    for mb in batches:
        acc += len(mb)
        if acc >= min_batch_patients:
            n_steps += 1
            acc = 0
    if acc > 0:
        n_steps += 1
    return max(1, n_steps)


def _resolve_effective_batch_patients(
    batches: list[list[int]],
    min_batch_patients: int,
    target_steps_per_epoch: int,
) -> int:
    """Auto-scale accumulated patients/step so optimizer steps/epoch stay bounded."""
    eff_bp = max(0, int(min_batch_patients))
    if target_steps_per_epoch <= 0 or not batches:
        return eff_bp
    cur_steps = _count_opt_steps_per_epoch(batches, eff_bp)
    if cur_steps <= target_steps_per_epoch:
        return eff_bp
    n_patients = sum(len(mb) for mb in batches)
    auto_bp = max(1, math.ceil(n_patients / float(target_steps_per_epoch)))
    return max(eff_bp, auto_bp)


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
            is_emb = (
                "code_emb" in name
                or "tail_emb" in name
                or "tail_scale" in name
                or "num_decile" in name
            )
            is_bias = name.endswith(".bias") or name.endswith("_bias") or name == "bias"
            is_query = "queries" in name
            if p.ndim >= 2 and not is_emb and not is_bias and not is_query and weight_decay > 0.0:
                dec.append(p)
            else:
                nodec.append(p)
    groups: list[dict[str, Any]] = []
    if dec:
        groups.append({"params": dec, "lr": lr, "weight_decay": weight_decay})
    if nodec:
        groups.append({"params": nodec, "lr": lr, "weight_decay": 0.0})
    return groups


def build_llrd_optimizer(
    clf: DownstreamClassifier,
    *,
    lr_backbone: float,
    lr_head: float,
    llrd: float,
    weight_decay: float,
    lr_attn: float | None = None,
    lr_plr: float | None = None,
    backbone_weight_decay: float | None = None,
    head_weight_decay: float | None = None,
) -> torch.optim.AdamW:
    """Build AdamW optimizer with layer-wise learning rate decay (LLRD) and bias/norm exclusion."""
    bb_wd = float(weight_decay if backbone_weight_decay is None else backbone_weight_decay)
    h_wd = float(weight_decay if head_weight_decay is None else head_weight_decay)
    a_lr = float(lr_head if lr_attn is None else lr_attn)
    groups: list[dict[str, Any]] = []
    seen: set[int] = set()

    def add_mod(mod: nn.Module | None, lr: float, wd: float = weight_decay) -> None:
        if mod is None:
            return
        dec, nodec = [], []
        for name, p in mod.named_parameters():
            if not p.requires_grad or id(p) in seen:
                continue
            seen.add(id(p))
            is_emb = (
                "code_emb" in name
                or "tail_emb" in name
                or "tail_scale" in name
                or "num_decile" in name
            )
            is_bias = name.endswith(".bias") or name.endswith("_bias") or name == "bias"
            is_query = "queries" in name
            is_scale = "x0_res_scale" in name or "x0_in_scale" in name
            if (
                p.ndim >= 2
                and not is_emb
                and not is_bias
                and not is_query
                and not is_scale
                and wd > 0.0
            ):
                dec.append(p)
            else:
                nodec.append(p)
        if dec:
            groups.append({"params": dec, "lr": lr, "weight_decay": wd})
        if nodec:
            groups.append({"params": nodec, "lr": lr, "weight_decay": 0.0})

    if clf.motor_canon_surv is not None:
        # Route pretrained 3.14M final_layer to lr_backbone + bb_wd (matching LLRD & L2-SP);
        # route only the newly fitted low-rank cause_weight / cause_bias to lr_head.
        add_mod(clf.motor_canon_surv.final_layer, lr_backbone, wd=bb_wd)
        cw = clf.motor_canon_surv.cause_weight
        cb = clf.motor_canon_surv.cause_bias
        if cw.requires_grad and id(cw) not in seen:
            seen.add(id(cw))
            groups.append({"params": [cw], "lr": lr_head, "weight_decay": h_wd})
        if cb.requires_grad and id(cb) not in seen:
            seen.add(id(cb))
            groups.append({"params": [cb], "lr": lr_head, "weight_decay": 0.0})
    elif clf.canon_lin is not None:
        add_mod(clf.canon_lin, lr_head, wd=h_wd)
    elif clf.prompt_head is not None:
        add_mod(clf.prompt_head, lr_head, wd=h_wd)
        add_mod(clf.query_time_plr, a_lr, wd=h_wd)
        surv_h = getattr(clf.model, "surv_head", None)
        if isinstance(surv_h, nn.Module):
            add_mod(surv_h, a_lr, wd=bb_wd)
    elif clf.v3_pool is not None:
        add_mod(clf.v3_pool, a_lr, wd=h_wd)
        add_mod(clf.query_time_plr, a_lr, wd=h_wd)
        add_mod(clf.v3_ctx_norm, a_lr, wd=0.0)
        add_mod(clf.v3_hlast_norm, a_lr, wd=0.0)
        add_mod(clf.v3_q_norm, a_lr, wd=0.0)
        add_mod(clf.v3_hlast_proj, lr_head, wd=h_wd)
        add_mod(clf.v3_head, lr_head, wd=h_wd)
    elif clf.s4_pool is not None:
        add_mod(clf.s4_pool, a_lr, wd=h_wd)
        add_mod(clf.query_time_plr, a_lr, wd=h_wd)
        add_mod(clf.s4_ctx_norm, a_lr, wd=0.0)
        add_mod(clf.s4_hlast_norm, a_lr, wd=0.0)
        add_mod(clf.s4_q_norm, a_lr, wd=0.0)
        # Warm-started s4_hlast_proj belongs to the pretrained QuerySurv pooler -> route to a_lr
        hlast_lr = a_lr if clf.warmstarted_from_query_surv else lr_head
        add_mod(clf.s4_hlast_proj, hlast_lr, wd=h_wd)
        add_mod(clf.s4_head, lr_head, wd=h_wd)
        add_mod(clf.s4_hlast_skip, lr_head, wd=h_wd)
    else:
        add_mod(clf.ep_pool, a_lr, wd=h_wd)
        add_mod(clf.query_time_plr, a_lr, wd=h_wd)
        add_mod(clf.ep_norm, a_lr, wd=0.0)
        add_mod(clf.ep_head, lr_head, wd=h_wd)

    layers = clf.model.backbone.layers
    n_layers = len(layers)
    add_mod(clf.model.backbone.final_norm, lr_backbone, wd=0.0)
    for i in range(n_layers - 1, -1, -1):
        add_mod(layers[i], lr_backbone * (llrd ** (n_layers - 1 - i)), wd=bb_wd)
    lr_bottom = lr_backbone * (llrd**n_layers)
    add_mod(clf.model.backbone.v0_norm, lr_bottom, wd=0.0)
    add_mod(clf.model.backbone.v0_proj, lr_bottom, wd=bb_wd)
    add_mod(getattr(clf.model.backbone, "x0_mix_norm", None), lr_bottom, wd=0.0)
    for x0_attr in ("x0_res_scale", "x0_in_scale"):
        x0_p = getattr(clf.model.backbone, x0_attr, None)
        if isinstance(x0_p, nn.Parameter) and x0_p.requires_grad and id(x0_p) not in seen:
            seen.add(id(x0_p))
            groups.append({"params": [x0_p], "lr": lr_bottom, "weight_decay": 0.0})
    add_mod(getattr(clf.model, "time_plr", None), lr_bottom, wd=bb_wd)
    if lr_plr is not None and float(lr_plr) > 0.0:
        plr_mod = getattr(clf.model.input_emb, "plr", None)
        if isinstance(plr_mod, nn.Module):
            add_mod(plr_mod, float(lr_plr), wd=bb_wd)
        ab = getattr(clf.model.input_emb, "alpha_beta", None)
        if isinstance(ab, nn.Parameter) and ab.requires_grad and id(ab) not in seen:
            seen.add(id(ab))
            groups.append({"params": [ab], "lr": float(lr_plr), "weight_decay": 0.0})
    add_mod(clf.model.input_emb, lr_bottom, wd=bb_wd)
    return torch.optim.AdamW(groups, betas=(0.9, 0.95), eps=1e-8, fused=_all_params_cuda(groups))


# Backward-compatible private alias
_build_llrd_optimizer = build_llrd_optimizer


def _build_eval_batch_cache(
    ds: DownstreamViewDataset,
    *,
    pack_tokens: int,
    device: torch.device,
    num_workers: int,
    max_packs: int = 256,
) -> list[PackedBatch] | None:
    """Materialize compact tuning eval packs once in pinned CPU RAM to avoid worker respawns."""
    if len(ds) == 0:
        return []
    sampler = PackedBatchSampler(ds.exact_lens, pack_tokens=pack_tokens, shuffle=False)
    if len(sampler) > max_packs:
        return None
    collate = functools.partial(collate_packed, fixed_total_len=pack_tokens, strict_no_drop=True)
    loader = DataLoader(
        ds,
        batch_sampler=sampler,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
        collate_fn=collate,
    )
    return list(loader)


@torch.no_grad()
def predict_all(
    clf: DownstreamClassifier,
    ds: DownstreamViewDataset,
    *,
    pack_tokens: int,
    device: torch.device,
    num_workers: int,
    cached_batches: list[PackedBatch] | None = None,
) -> NDArray[np.float64]:
    """Run deterministic zero-drop packed inference over an entire downstream dataset."""
    clf.eval()
    n = len(ds)
    out = (
        np.zeros(n, dtype=np.float64)
        if clf.task_type == "binary"
        else np.zeros((n, 2, clf.n_surv_bins), dtype=np.float64)
    )
    if n == 0:
        return out
    seen = np.zeros(n, dtype=bool)
    if cached_batches is not None:
        batches_iter: Any = cached_batches
    else:
        sampler = PackedBatchSampler(ds.exact_lens, pack_tokens=pack_tokens, shuffle=False)
        collate = functools.partial(
            collate_packed, fixed_total_len=pack_tokens, strict_no_drop=True
        )
        batches_iter = DataLoader(
            ds,
            batch_sampler=sampler,
            num_workers=num_workers,
            pin_memory=(device.type == "cuda"),
            collate_fn=collate,
        )
    for batch in batches_iter:
        bg = batch.to(device)
        logits = clf.forward_logits(bg, frozen_backbone=True)
        rn = batch.row_indices.numpy()
        if clf.task_type == "binary":
            out[rn] = torch.sigmoid(logits).cpu().numpy().astype(np.float64)
        else:
            out[rn] = logits.float().cpu().numpy().astype(np.float64)
        seen[rn] = True
    if not bool(seen.all()):
        raise DataError(f"Missing {int((~seen).sum())} rows during packed downstream inference")
    return out


_predict_all = predict_all


# 4-tail mapping (val_quintiles=False: UnifiedV2 / UnifiedV3)
_LAB_TAIL_ALIASES: dict[str, int] = {
    "crit_low": 1,
    "very_low": 1,
    "tail1": 1,
    "low": 2,
    "tail2": 2,
    "high": 3,
    "tail3": 3,
    "crit_high": 4,
    "very_high": 4,
    "tail4": 4,
}

# 5-stratum disjoint clinical quintile mapping (val_quintiles=True: UnifiedV4 / ApolloQuerySurv):
#   1 = [0.00, 0.10) crit_low, 2 = [0.10, 0.25) low, 3 = [0.25, 0.75) normal,
#   4 = [0.75, 0.90) high,     5 = [0.90, 1.00] crit_high.
_LAB_QUINTILE_ALIASES: dict[str, int] = {
    "crit_low": 1,
    "very_low": 1,
    "q1": 1,
    "tail1": 1,
    "low": 2,
    "q2": 2,
    "tail2": 2,
    "normal": 3,
    "q3": 3,
    "tail3": 3,
    "high": 4,
    "q4": 4,
    "tail4": 4,
    "crit_high": 5,
    "very_high": 5,
    "q5": 5,
    "tail5": 5,
}


def _build_rollout_numeric_stats(
    ns_df: pl.DataFrame | None,
) -> tuple[dict[int, tuple[float, float, NDArray[np.float64]]], set[int]]:
    """Build standardized rollout quantile tables pooled across all units per ``code_id``.

    Single-unit concepts keep their exact ``(median, iqr, q_grid)``. Multi-unit concepts compute
    the exact count-weighted mixture CDF in unitless robust ``z = (x - median) / iqr`` space so
    no unit stratum is silently discarded; also returns the set of multi-unit ``code_id``s.
    """
    out: dict[int, tuple[float, float, NDArray[np.float64]]] = {}
    multi_unit_codes: set[int] = set()
    if (
        ns_df is None
        or ns_df.height == 0
        or not {"code_id", "median", "iqr", "q_grid"}.issubset(ns_df.columns)
    ):
        return out, multi_unit_codes

    has_n = "n" in ns_df.columns
    grouped: dict[int, list[tuple[float, float, float, NDArray[np.float64]]]] = {}
    for row in ns_df.iter_rows(named=True):
        if row["q_grid"] is None:
            continue
        cid = int(row["code_id"])
        med = float(row["median"])
        iqr = float(row["iqr"])
        qg = np.asarray(row["q_grid"], dtype=np.float64)
        cnt = float(row["n"]) if (has_n and row["n"] is not None and float(row["n"]) > 0) else 1.0
        if qg.size >= 2 and math.isfinite(med) and math.isfinite(iqr) and iqr > 0.0:
            grouped.setdefault(cid, []).append((cnt, med, iqr, qg))

    target_probs = quantile_grid_probs("tail_refined")
    for cid, entries in grouped.items():
        if len(entries) == 1:
            _, med, iqr, qg = entries[0]
            out[cid] = (med, iqr, qg)
            continue
        multi_unit_codes.add(cid)
        z_grids: list[tuple[float, NDArray[np.float64], NDArray[np.float64]]] = []
        tot_n = 0.0
        for cnt, med, iqr, qg in entries:
            p_u = q_probs_for_grid_len(qg.size)
            z_u = (qg - med) / iqr
            z_grids.append((cnt, z_u, p_u))
            tot_n += cnt
        z_knots = np.unique(np.concatenate([zg for _, zg, _ in z_grids]))
        f_lo = np.zeros_like(z_knots, dtype=np.float64)
        f_hi = np.zeros_like(z_knots, dtype=np.float64)
        for cnt, z_u, p_u in z_grids:
            w = cnt / max(1e-12, tot_n)
            f_hi += w * np.interp(z_knots, z_u, p_u)
            f_lo += w * np.interp(-z_knots, -z_u[::-1], p_u[::-1])
        # Preserve point-mass jumps as flat plateaus when inverting the pooled CDF
        f_pts = np.empty(2 * z_knots.size, dtype=np.float64)
        z_pts = np.empty(2 * z_knots.size, dtype=np.float64)
        f_pts[0::2] = f_lo
        f_pts[1::2] = f_hi
        z_pts[0::2] = z_knots
        z_pts[1::2] = z_knots
        z_mix = np.interp(target_probs, f_pts, z_pts)
        out[cid] = (0.0, 1.0, z_mix)
    return out, multi_unit_codes


def _vocab_lookup_maps(
    vocab_df: pl.DataFrame | None,
) -> tuple[dict[str, list[int]], dict[int, list[int]]]:
    """Build ``canonical_str -> [code_ids]`` and ``omop_concept_id -> [code_ids]`` maps."""
    key_map: dict[str, list[int]] = {}
    omop_map: dict[int, list[int]] = {}
    if vocab_df is None or vocab_df.height == 0:
        return key_map, omop_map
    id_col = next((c for c in ("code_id", "id") if c in vocab_df.columns), None)
    if id_col is None:
        return key_map, omop_map
    str_cols = [c for c in ("canonical_key", "code_str", "code") if c in vocab_df.columns]
    has_omop = "omop_concept_id" in vocab_df.columns
    ids = vocab_df[id_col].to_list()
    str_lists = {c: vocab_df[c].to_list() for c in str_cols}
    omop_vals = vocab_df["omop_concept_id"].to_list() if has_omop else [None] * len(ids)

    # Prefer non-":VAL:" rows for bare OMOP concept IDs; keep ":VAL:" fallback if only those exist
    omop_nonval: dict[int, list[int]] = {}
    omop_val: dict[int, list[int]] = {}
    for idx, cid_raw in enumerate(ids):
        if cid_raw is None:
            continue
        cid = int(cid_raw)
        if cid < 3:
            continue
        is_val_tok = False
        for c in str_cols:
            sv = str_lists[c][idx]
            if sv is not None:
                s = str(sv)
                if ":VAL:" in s:
                    is_val_tok = True
                key_map.setdefault(s, [])
                if cid not in key_map[s]:
                    key_map[s].append(cid)
        ov = omop_vals[idx]
        if ov is not None and int(ov) > 0:
            oc = int(ov)
            bucket = omop_val if is_val_tok else omop_nonval
            bucket.setdefault(oc, [])
            if cid not in bucket[oc]:
                bucket[oc].append(cid)
    for oc, cids in omop_val.items():
        omop_map[oc] = list(cids)
    for oc, cids in omop_nonval.items():
        omop_map[oc] = list(cids)
    return key_map, omop_map


def _resolve_zeroshot_targets(
    raw_targets: Sequence[int | str],
    *,
    vocab_size: int,
    site_vocab: pl.DataFrame | None,
    ckpt_vocab: pl.DataFrame | None,
    code_remap: NDArray[np.int32] | None,
    death_ids: Sequence[int],
    surv_spec: SurvivalTargetSpec | None = None,
) -> list[tuple[int, int]]:
    """Resolve user zero-shot target specs into deduplicated ``(ckpt_code_id, tail_id)`` pairs.

    Supports internal integer vocab IDs, ``"id:<int>"``, ``"omop:<concept_id>"`` (including
    abstract OMOP ontology ancestor targets persisted in ``surv_spec.abs_omop_concept_ids``),
    bare OMOP concept IDs, canonical code strings, and lab-tail suffixes (``:crit_low``,
    ``:very_low``, ``:low``, ``:high``, ``:crit_high``, ``:very_high``, ``:tail1``..``:tail4``).
    Fails closed with ``SpecError`` when any explicit target cannot be resolved or when omitted
    targets have no ``death_ids``.
    """
    if not raw_targets:
        d_valid = sorted({int(c) for c in death_ids if 3 <= int(c) < vocab_size})
        if not d_valid:
            raise SpecError(
                "Zero-shot mode with empty zeroshot_target_codes defaults strictly to mortality, "
                "but no death concepts exist in the store vocabulary; pass explicit "
                "zeroshot_target_codes"
            )
        return [(c, 0) for c in d_valid]

    site_keys, site_omop = _vocab_lookup_maps(site_vocab)
    ckpt_keys, ckpt_omop = _vocab_lookup_maps(ckpt_vocab)
    max_id = int(vocab_size)
    if surv_spec is not None and surv_spec.abs_omop_concept_ids:
        base_v = surv_spec.base_vocab_size if surv_spec.base_vocab_size > 0 else int(vocab_size)
        max_id = max(max_id, int(surv_spec.vocab_size))
        for idx_a, omop_a in enumerate(surv_spec.abs_omop_concept_ids):
            vid = base_v + idx_a
            if 3 <= vid < max_id and int(omop_a) > 0:
                ckpt_omop.setdefault(int(omop_a), [])
                if vid not in ckpt_omop[int(omop_a)]:
                    ckpt_omop[int(omop_a)].append(vid)

    def _remap_site_ids(site_cids: Sequence[int]) -> list[int]:
        out: list[int] = []
        for sc in site_cids:
            sci = int(sc)
            if code_remap is not None:
                if 0 <= sci < code_remap.size:
                    mapped = int(code_remap[sci])
                    if 3 <= mapped < max_id and mapped not in out:
                        out.append(mapped)
            elif 3 <= sci < max_id and sci not in out:
                out.append(sci)
        return out

    has_omop_vocab = bool(ckpt_omop) or bool(site_omop)
    tail_aliases = (
        _LAB_QUINTILE_ALIASES
        if (surv_spec is not None and surv_spec.val_quintiles)
        else _LAB_TAIL_ALIASES
    )
    resolved: list[tuple[int, int]] = []
    seen: set[tuple[int, int]] = set()
    for raw in raw_targets:
        if isinstance(raw, bool):
            raise SpecError(f"Invalid boolean zero-shot target specifier: {raw!r}")
        if isinstance(raw, int):
            mapped_ids = _remap_site_ids([raw])
            if not mapped_ids:
                raise SpecError(
                    f"Zero-shot target code {raw} mapped to 0 valid concepts in checkpoint "
                    f"vocabulary (base_vocab_size={vocab_size})"
                )
            for cid in mapped_ids:
                if (cid, 0) not in seen:
                    seen.add((cid, 0))
                    resolved.append((cid, 0))
            continue

        s = str(raw).strip()
        if not s:
            continue
        tail_id = 0
        # Only strip a lab-tail suffix when the full raw string is not itself a verbatim vocab key
        if s not in ckpt_keys and s not in site_keys and ":" in s:
            base_part, maybe_tail = s.rsplit(":", 1)
            t_alias = tail_aliases.get(maybe_tail.strip().lower())
            if t_alias is not None:
                tail_id = t_alias
                s = base_part.strip()

        matched: list[int] = []
        low = s.lower()
        if low.startswith("id:"):
            try:
                idx_val = int(s[3:].strip())
            except ValueError as exc:
                raise SpecError(f"Invalid internal code ID target {raw!r}") from exc
            matched = _remap_site_ids([idx_val])
        elif low.startswith("omop:"):
            try:
                omop_id = int(s[5:].strip())
            except ValueError as exc:
                raise SpecError(f"Invalid OMOP concept ID target {raw!r}") from exc
            # Resolve against checkpoint vocab first so external :VAL: rows never shadow checkpoint
            # concepts and all checkpoint domain synonyms are retained.
            if omop_id in ckpt_omop:
                matched = [c for c in ckpt_omop[omop_id] if 3 <= c < max_id]
            if not matched and omop_id in site_omop:
                matched = _remap_site_ids(site_omop[omop_id])
        else:
            if s in ckpt_keys:
                matched = [c for c in ckpt_keys[s] if 3 <= c < max_id]
            if not matched and s in site_keys:
                matched = _remap_site_ids(site_keys[s])
            if not matched and s.isdigit():
                num_val = int(s)
                if num_val in ckpt_omop:
                    matched = [c for c in ckpt_omop[num_val] if 3 <= c < max_id]
                if not matched and num_val in site_omop:
                    matched = _remap_site_ids(site_omop[num_val])
                # Never fall back from an unmatched OMOP concept ID to an unrelated internal vocab
                # row on OMOP stores; pass 'id:<idx>' explicitly for internal vocab indices.
                if not matched and not has_omop_vocab:
                    matched = _remap_site_ids([num_val])

        if not matched:
            hint = (
                " (pass 'id:<code_id>' to address an internal vocabulary row directly)"
                if (s.isdigit() and has_omop_vocab)
                else ""
            )
            raise SpecError(
                f"Zero-shot target {raw!r} mapped to 0 valid concepts in checkpoint vocabulary "
                f"(base_vocab_size={vocab_size}){hint}"
            )
        for cid in matched:
            pair = (cid, tail_id)
            if pair not in seen:
                seen.add(pair)
                resolved.append(pair)

    if not resolved:
        raise SpecError("Zero-shot target codes resolved to 0 valid checkpoint concepts")
    return resolved


def _resolve_survival_slots(
    targets: Sequence[tuple[int, int]],
    *,
    model: ApolloFoundationModel | MotorFoundationModel,
    surv_spec: SurvivalTargetSpec | None,
) -> tuple[list[int], list[tuple[int, int]]]:
    """Map ``(ckpt_code_id, tail_id)`` pairs to survival head slots; also return unmatched pairs."""
    slot_lookup: dict[tuple[int, int], int] = {}
    if surv_spec is not None:
        for idx, (c_raw, t_raw) in enumerate(
            zip(surv_spec.target_code_ids.tolist(), surv_spec.target_tail_ids.tolist(), strict=True)
        ):
            slot_lookup[(int(c_raw), int(t_raw))] = idx
    elif model.surv_head is not None and hasattr(model.surv_head, "target_code_ids"):
        t_cids = model.surv_head.target_code_ids.detach().cpu().tolist()
        t_tails = (
            model.surv_head.target_tail_ids.detach().cpu().tolist()
            if hasattr(model.surv_head, "target_tail_ids")
            else [0] * len(t_cids)
        )
        for idx, (c_raw, t_raw) in enumerate(zip(t_cids, t_tails, strict=True)):
            slot_lookup[(int(c_raw), int(t_raw))] = idx

    matched: list[int] = []
    unmatched: list[tuple[int, int]] = []
    for pair in targets:
        slot = slot_lookup.get((int(pair[0]), int(pair[1])))
        if slot is not None:
            if slot not in matched:
                matched.append(slot)
        else:
            unmatched.append((int(pair[0]), int(pair[1])))
    return matched, unmatched


def _build_allowed_vocab_mask(
    model: FoundationModel, ckpt_vocab: pl.DataFrame | None
) -> NDArray[np.bool_] | None:
    """Return boolean mask of train-seen clinical + structural tokens for rollout normalization."""
    if ckpt_vocab is None or ckpt_vocab.height == 0:
        return None
    if "code_id" not in ckpt_vocab.columns or "train_count" not in ckpt_vocab.columns:
        return None
    v_sz = int(model.spec.vocab_size)
    base_v = int(model.spec.base_vocab_size or v_sz)
    mask = np.zeros(v_sz, dtype=bool)
    # Keep structural tokens (DT_*, Q1..Q10, [VS]/[VE]/[ATT]) active for discrete CausalLM recipes
    if base_v < v_sz:
        mask[base_v:v_sz] = True
    # Small positive counts (<5) are scrubbed to null in shareable vocab.parquet; only 0 is unseen
    seen_df = ckpt_vocab.filter(pl.col("train_count").is_null() | (pl.col("train_count") > 0))
    for cid_raw in seen_df["code_id"].to_list():
        if cid_raw is not None:
            ci = int(cid_raw)
            if 3 <= ci < v_sz:
                mask[ci] = True
    if not bool(mask[3:].any()):
        return None
    return mask


@torch.no_grad()
def _predict_zeroshot_probs(
    model: FoundationModel,
    ds: DownstreamViewDataset,
    *,
    surv_spec: SurvivalTargetSpec | None,
    targets: Sequence[tuple[int, int]],
    zeroshot_method: Literal["auto", "survival", "rollout_rb", "rollout_mc"],
    horizon_days: float,
    n_rollouts: int,
    max_new_tokens: int,
    pack_tokens: int,
    device: torch.device,
    num_workers: int,
    death_ids: list[int],
    target_is_death: bool,
    competing_death: bool,
    has_num_stats: NDArray[np.bool_] | None = None,
    numeric_stats: dict[int, tuple[float, float, NDArray[np.float64]]] | None = None,
    allowed_vocab_mask: NDArray[np.bool_] | None = None,
) -> tuple[NDArray[np.float64], dict[str, Any]]:
    """Dispatch native zero-shot probability prediction (fail-closed, pred_gap-aware)."""
    model.eval()
    n = len(ds)
    probs = np.zeros(n, dtype=np.float64)
    if not targets:
        raise SpecError("Zero-shot prediction requires at least one resolved target")
    use_val_quintiles = bool(surv_spec.val_quintiles) if surv_spec is not None else False
    valid_tails = (1, 2, 3, 4, 5) if use_val_quintiles else (1, 2, 3, 4)
    code_targets = sorted({int(c) for c, t in targets if int(t) == 0})
    lab_tail_targets = sorted({(int(c), int(t)) for c, t in targets if int(t) in valid_tails})
    all_target_codes = sorted({int(c) for c, _ in targets})
    code_target_set = set(code_targets)
    non_target_death_ids = [int(d) for d in death_ids if int(d) not in code_target_set]
    meta: dict[str, Any] = {
        "resolved_targets": [{"code_id": int(c), "tail_id": int(t)} for c, t in targets],
        "val_quintiles": use_val_quintiles,
    }

    # Resolve effective method per recipe and fail closed on invalid combinations
    if isinstance(model, CausalLMFoundationModel):
        if zeroshot_method == "survival":
            raise SpecError(
                f"zeroshot_method='survival' is unsupported for CausalLM recipe "
                f"{model.spec.recipe_name!r}; use 'auto', 'rollout_rb', or 'rollout_mc'"
            )
        if lab_tail_targets:
            raise SpecError(
                f"Lab-tail targets {lab_tail_targets} are unsupported for discrete-token "
                f"CausalLM recipe {model.spec.recipe_name!r}"
            )
        roll_method: Literal["rao_blackwell", "mc"] = (
            "mc" if zeroshot_method == "rollout_mc" else "rao_blackwell"
        )
        meta["zeroshot_method_used"] = "rollout_mc" if roll_method == "mc" else "rollout_rb"
        if n == 0:
            meta["rollout_coverage_mean"] = 1.0
            return probs, meta
        base_v = model.spec.base_vocab_size or model.spec.vocab_size
        tok_to_dt = None
        gap_tok_ids: list[int] | None = None
        ve_tok_id: int | None = None
        stop_ids_set: set[int] = (
            set(non_target_death_ids) if (not target_is_death and non_target_death_ids) else set()
        )
        if model.spec.recipe_name == "cehr_gpt":
            c_lay = CehrGptTokenLayout(
                base_vocab_size=base_v, granularity=model.spec.cehrgpt_att_granularity
            )
            tok_to_dt = lambda tid: c_lay.token_id_to_days(tid) * 1440.0  # noqa: E731
            gap_tok_ids = list(range(c_lay.att_base, c_lay.total_vocab_size))
            ve_tok_id = c_lay.ve_id
            stop_ids_set.add(c_lay.end_id)
        elif model.spec.recipe_name == "ethos":
            e_lay = EthosTokenLayout(base_vocab_size=base_v)
            tok_to_dt = e_lay.token_id_to_dt_min
            gap_tok_ids = list(range(e_lay.dt_base, e_lay.sex_base))
        stop_ids = sorted(stop_ids_set) if stop_ids_set else None
        items = [ds[i] for i in range(n)]
        p_arr, cov_arr = model.predict_rollout_risk_batch(
            items,
            target_codes=code_targets,
            horizon_min=float(horizon_days) * 1440.0,
            n_rollouts=max(1, int(n_rollouts)),
            max_new_tokens=max(1, int(max_new_tokens)),
            method=roll_method,
            token_to_dt_min=tok_to_dt,
            gap_token_ids=gap_tok_ids,
            visit_end_token_id=ve_tok_id,
            stop_token_ids=stop_ids,
            allowed_vocab_mask=allowed_vocab_mask,
            pack_tokens=pack_tokens,
        )
        meta["rollout_coverage_mean"] = float(cov_arr.mean())
        return p_arr, meta

    if isinstance(model, ApolloFoundationModel) and zeroshot_method in ("rollout_rb", "rollout_mc"):
        roll_method = "mc" if zeroshot_method == "rollout_mc" else "rao_blackwell"
        meta["zeroshot_method_used"] = zeroshot_method
        if lab_tail_targets and has_num_stats is not None:
            bad_labs = [
                (c, t)
                for c, t in lab_tail_targets
                if not (0 <= c < len(has_num_stats) and bool(has_num_stats[c]))
            ]
            if bad_labs:
                raise SpecError(
                    f"Lab-tail rollout targets {bad_labs} refer to non-numeric concepts with no "
                    f"numeric value statistics"
                )
        if n == 0:
            meta["rollout_coverage_mean"] = 1.0
            return probs, meta
        # Always absorb non-target terminal death on generative rollouts (binary & competing_risk)
        stop_ids = non_target_death_ids if (not target_is_death and non_target_death_ids) else None
        items = [ds[i] for i in range(n)]
        crit_z = float(surv_spec.crit_z_thresh) if surv_spec is not None else 2.5
        low_q = float(surv_spec.low_q_thresh) if surv_spec is not None else 0.10
        high_q = float(surv_spec.high_q_thresh) if surv_spec is not None else 0.90
        p_arr, cov_arr = model.predict_rollout_risk_batch(
            items,
            target_codes=code_targets,
            target_lab_tails=lab_tail_targets,
            horizon_min=float(horizon_days) * 1440.0,
            n_rollouts=max(1, int(n_rollouts)),
            max_new_events=max(1, int(max_new_tokens)),
            method=roll_method,
            has_num_stats=has_num_stats,
            numeric_stats=numeric_stats,
            death_ids=stop_ids,
            allowed_vocab_mask=allowed_vocab_mask,
            pack_tokens=pack_tokens,
            crit_z_thresh=crit_z,
            low_q_thresh=low_q,
            high_q_thresh=high_q,
            val_quintiles=use_val_quintiles,
        )
        meta["rollout_coverage_mean"] = float(cov_arr.mean())
        return p_arr, meta

    if zeroshot_method in ("rollout_rb", "rollout_mc"):
        raise SpecError(
            f"zeroshot_method={zeroshot_method!r} requires a generative model "
            f"(UnifiedV2/UnifiedV3 or CausalLM), got {model.spec.recipe_name!r}"
        )

    # Pre-validate analytical survival / query / Delphi targets strictly before running batches
    surv_slots: list[int] = []
    use_query_surv_pairs = False
    if isinstance(model, (ApolloFoundationModel, MotorFoundationModel)):
        if model.surv_head is None:
            raise SpecError(
                f"Analytical survival zero-shot for {model.spec.recipe_name!r} requires a "
                f"survival head"
            )
        surv_slots, unmatched = _resolve_survival_slots(targets, model=model, surv_spec=surv_spec)
        if isinstance(model, ApolloFoundationModel) and isinstance(
            model.surv_head, ApolloQuerySurvHead
        ):
            # ApolloQuerySurvHead supports core slots AND open-vocab clinical concepts in 1 pass!
            use_query_surv_pairs = True
            meta["matched_survival_slots"] = list(surv_slots)
            meta["open_vocab_targets"] = [
                {"code_id": int(c), "tail_id": int(t)} for c, t in unmatched
            ]
            untrained_lab_tails = [
                {"code_id": int(c), "tail_id": int(t)} for c, t in unmatched if int(t) > 0
            ]
            if untrained_lab_tails:
                meta["untrained_lab_tail_targets"] = untrained_lab_tails
                warnings.warn(
                    f"ApolloQuerySurv open-vocab tail training only supervises tail_id=0; "
                    f"non-core lab-tail queries {untrained_lab_tails} extrapolate from the "
                    f"code-level baseline hazard.",
                    UserWarning,
                    stacklevel=2,
                )
            meta["zeroshot_method_used"] = "query_surv"
        else:
            if not surv_slots or unmatched:
                hint = (
                    " (or pass --zeroshot-method rollout_rb to score out-of-set codes via "
                    "Rao-Blackwellized rollouts)"
                    if isinstance(model, ApolloFoundationModel)
                    else ""
                )
                if not surv_slots:
                    raise SpecError(
                        f"Zero-shot targets {list(targets)} matched 0 survival slots in "
                        f"{model.spec.recipe_name!r} checkpoint surv_spec{hint}"
                    )
                raise SpecError(
                    f"Zero-shot composite targets {unmatched} are missing from "
                    f"{model.spec.recipe_name!r} checkpoint surv_spec (refusing to silently drop "
                    f"unmatched outcome components){hint}"
                )
            meta["matched_survival_slots"] = list(surv_slots)
            meta["zeroshot_method_used"] = "survival"
    elif isinstance(model, EveryQueryFoundationModel):
        if lab_tail_targets:
            raise SpecError(
                f"Lab-tail targets {lab_tail_targets} are unsupported for EveryQuery zero-shot"
            )
        if zeroshot_method == "survival":
            raise SpecError("zeroshot_method='survival' is unsupported for EveryQuery")
        meta["zeroshot_method_used"] = "every_query"
    elif isinstance(model, DelphiFoundationModel):
        if lab_tail_targets:
            raise SpecError(
                f"Lab-tail targets {lab_tail_targets} are unsupported for Delphi zero-shot"
            )
        if zeroshot_method == "survival":
            raise SpecError("zeroshot_method='survival' is unsupported for Delphi")
        valid_c = [c for c in all_target_codes if 3 <= c < model.spec.vocab_size]
        if not valid_c:
            raise SpecError(
                f"Delphi zero-shot targets {all_target_codes} matched 0 valid concepts "
                f"(vocab_size={model.spec.vocab_size})"
            )
        meta["zeroshot_method_used"] = "delphi"

    if n == 0:
        return probs, meta

    sampler = PackedBatchSampler(ds.exact_lens, pack_tokens=pack_tokens, shuffle=False)
    collate = functools.partial(collate_packed, fixed_total_len=pack_tokens, strict_no_drop=True)
    loader = DataLoader(
        ds,
        batch_sampler=sampler,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
        collate_fn=collate,
    )

    for batch in loader:
        bg = batch.to(device)
        rn = batch.row_indices.numpy()
        if isinstance(model, (ApolloFoundationModel, MotorFoundationModel)):
            if use_query_surv_pairs and isinstance(model, ApolloFoundationModel):
                p_vec = model.predict_zeroshot_risk(
                    bg,
                    horizon_days=horizon_days,
                    competing_death=competing_death,
                    target_pairs=list(targets),
                    use_pred_gap=True,
                )  # [B]
            else:
                p_vec = model.predict_zeroshot_risk(
                    bg,
                    horizon_days=horizon_days,
                    competing_death=competing_death,
                    target_slots=surv_slots,
                    use_pred_gap=True,
                )  # [B]
            probs[rn] = p_vec.cpu().numpy().astype(np.float64)
        elif isinstance(model, EveryQueryFoundationModel):
            p_occ, _ = model.predict_query_risk(
                bg, target_codes=code_targets, horizon_days=horizon_days
            )
            p_vec = 1.0 - torch.prod(1.0 - p_occ.clamp(0.0, 1.0), dim=-1)
            probs[rn] = p_vec.cpu().numpy().astype(np.float64)
        elif isinstance(model, DelphiFoundationModel):
            p_vec = model.predict_zeroshot_risk(
                bg,
                horizon_days=horizon_days,
                competing=(competing_death and bool(death_ids)),
                death_ids=death_ids if (competing_death and death_ids) else None,
                target_codes=code_targets,
            )
            probs[rn] = p_vec.cpu().numpy().astype(np.float64)
    return probs, meta


_FEMR_L2_GRID: tuple[float, ...] = tuple(
    float(x) for x in np.concatenate([np.logspace(1.0, -5.0, 19), np.array([0.0])])
)


@torch.no_grad()
def _extract_frozen_last_features(
    clf: DownstreamClassifier,
    split_ds: DownstreamViewDataset,
    *,
    pack_tokens: int,
    device: torch.device,
    num_workers: int,
    cached_batches: list[PackedBatch] | None = None,
) -> NDArray[np.float32]:
    """Single-pass frozen feature extraction: ``[N, K_act, D-1]`` for MOTOR surv or ``[N, H]``."""
    clf.model.eval()
    n_s = len(split_ds)
    use_motor_surv = clf.motor_canon_surv is not None
    if use_motor_surv:
        assert clf.motor_canon_surv is not None
        out = np.zeros(
            (n_s, clf.motor_canon_surv.n_active_bins, clf.motor_canon_surv.dim - 1),
            dtype=np.float32,
        )
    else:
        out = np.zeros((n_s, clf.model.spec.hidden_size), dtype=np.float32)
    if n_s == 0:
        return out

    if cached_batches is not None:
        b_iter: Any = cached_batches
    else:
        s_samp = PackedBatchSampler(split_ds.exact_lens, pack_tokens=pack_tokens, shuffle=False)
        s_col = functools.partial(collate_packed, fixed_total_len=pack_tokens, strict_no_drop=True)
        b_iter = DataLoader(
            split_ds,
            batch_sampler=s_samp,
            num_workers=num_workers,
            pin_memory=(device.type == "cuda"),
            collate_fn=s_col,
        )
    use_amp = device.type == "cuda"
    for b_s in b_iter:
        bg_s = b_s.to(device)
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
            h_s = clf.model.encode(bg_s)
        h_last = h_s[0, bg_s.last_idx].float()
        if use_motor_surv:
            assert clf.motor_canon_surv is not None
            feat = clf.motor_canon_surv.project_binned(h_last)
        else:
            feat = h_last
        loc = b_s.row_indices.numpy()
        out[loc] = feat.detach().cpu().numpy().astype(np.float32)
    return out


def _matvec_f64(
    mat: NDArray[np.float32] | NDArray[np.float64],
    vec: NDArray[np.float64],
    chunk_rows: int = 65536,
) -> NDArray[np.float64]:
    """Exact float64 matrix-vector product (chunked for large float32 matrices to bound RAM)."""
    if mat.dtype == np.float64:
        return np.asarray(mat @ vec, dtype=np.float64)
    n_rows = mat.shape[0]
    if n_rows <= chunk_rows:
        return np.asarray(mat.astype(np.float64) @ vec, dtype=np.float64)
    out = np.empty(n_rows, dtype=np.float64)
    for r0 in range(0, n_rows, chunk_rows):
        r1 = min(n_rows, r0 + chunk_rows)
        out[r0:r1] = mat[r0:r1].astype(np.float64) @ vec
    return out


def _rmatvec_f64(
    mat: NDArray[np.float32] | NDArray[np.float64],
    vec: NDArray[np.float64],
    chunk_rows: int = 65536,
) -> NDArray[np.float64]:
    """Exact float64 transposed matrix-vector product ``mat.T @ vec``."""
    if mat.dtype == np.float64:
        return np.asarray(mat.T @ vec, dtype=np.float64)
    n_rows, n_cols = mat.shape
    if n_rows <= chunk_rows:
        return np.asarray(mat.astype(np.float64).T @ vec, dtype=np.float64)
    out = np.zeros(n_cols, dtype=np.float64)
    for r0 in range(0, n_rows, chunk_rows):
        r1 = min(n_rows, r0 + chunk_rows)
        out += mat[r0:r1].astype(np.float64).T @ vec[r0:r1]
    return out


def _maybe_upcast_f64(
    arr: NDArray[np.float32], max_bytes: int = 512_000_000
) -> NDArray[np.float32] | NDArray[np.float64]:
    """Upcast feature matrix to float64 once outside L2 sweep when <= ``max_bytes``."""
    return arr.astype(np.float64) if arr.nbytes * 2 <= max_bytes else arr


def _solve_l2_logistic_lbfgs(
    x_tr: NDArray[np.float32] | NDArray[np.float64],
    y_tr: NDArray[np.float64],
    l2: float,
    theta_init: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Exact float64 convex L2-regularized logistic regression via L-BFGS-B."""
    n_tr = float(max(1, x_tr.shape[0]))
    l2_f = float(l2)

    def _obj_grad(theta: NDArray[np.float64]) -> tuple[float, NDArray[np.float64]]:
        w = theta[:-1]
        b = float(theta[-1])
        z = _matvec_f64(x_tr, w) + b
        loss = float(np.mean(np.logaddexp(0.0, z) - y_tr * z)) + 0.5 * l2_f * float(np.dot(w, w))
        diff = (expit(z) - y_tr) / n_tr
        gw = _rmatvec_f64(x_tr, diff) + l2_f * w
        gb = float(np.sum(diff))
        grad = np.empty_like(theta)
        grad[:-1] = gw
        grad[-1] = gb
        return loss, grad

    res = minimize(_obj_grad, theta_init, method="L-BFGS-B", jac=True, options={"maxiter": 200})
    return np.asarray(res.x, dtype=np.float64) if np.all(np.isfinite(res.x)) else theta_init


def _solve_l2_motor_surv_lbfgs(
    b_tr: NDArray[np.float32] | NDArray[np.float64],  # [N, K, D-1]
    expo_tr: NDArray[np.float64],  # [N, K]
    ev_ind_tr: NDArray[np.float64],  # [N, K] in {0, 1}
    l2: float,
    theta_init: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Exact float64 FEMR base-2 low-rank survival probe solver via L-BFGS-B."""
    n_tr, k_bins, d_m1 = b_tr.shape
    b_2d = b_tr.reshape(n_tr * k_bins, d_m1)
    inv_n = 1.0 / float(max(1, n_tr))
    ln2 = math.log(2.0)
    l2_f = float(l2)

    def _obj_grad(theta: NDArray[np.float64]) -> tuple[float, NDArray[np.float64]]:
        w = theta[:-1]
        bias = float(theta[-1])
        raw = _matvec_f64(b_2d, w).reshape(n_tr, k_bins) + bias
        in_c = (raw > -30.0) & (raw < 10.0)
        eta = np.clip(raw, -30.0, 10.0)
        h2 = np.exp2(eta)
        loss = float(np.sum(expo_tr * h2 - ln2 * ev_ind_tr * eta)) * inv_n + 0.5 * l2_f * float(
            np.dot(w, w)
        )
        d_eta = np.where(in_c, (ln2 * inv_n) * (expo_tr * h2 - ev_ind_tr), 0.0)
        gw = _rmatvec_f64(b_2d, d_eta.reshape(-1)) + l2_f * w
        gb = float(np.sum(d_eta))
        grad = np.empty_like(theta)
        grad[:-1] = gw
        grad[-1] = gb
        return loss, grad

    res = minimize(_obj_grad, theta_init, method="L-BFGS-B", jac=True, options={"maxiter": 200})
    return np.asarray(res.x, dtype=np.float64) if np.all(np.isfinite(res.x)) else theta_init


def _solve_l2_pe_linear_surv_lbfgs(
    x_tr: NDArray[np.float32] | NDArray[np.float64],  # [N, H]
    expo_tr: NDArray[np.float64],  # [N, K]
    ev_ind_tr: NDArray[np.float64],  # [N, K] in {0, 1}
    l2: float,
    theta_init: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Exact float64 L2-regularized proportional-hazards PE linear probe solver via L-BFGS-B."""
    n_tr, h_dim = x_tr.shape
    inv_n = 1.0 / float(max(1, n_tr))
    l2_f = float(l2)

    def _obj_grad(theta: NDArray[np.float64]) -> tuple[float, NDArray[np.float64]]:
        w = theta[:h_dim]
        alpha = theta[h_dim:]
        lin = _matvec_f64(x_tr, w)
        raw = lin[:, None] + alpha[None, :]
        in_c = (raw > -25.0) & (raw < 5.0)
        eta = np.clip(raw, -25.0, 5.0)
        r = expo_tr * np.exp(eta)
        loss = float(np.sum(r - ev_ind_tr * eta)) * inv_n + 0.5 * l2_f * float(np.dot(w, w))
        diff = np.where(in_c, (r - ev_ind_tr) * inv_n, 0.0)
        gw = _rmatvec_f64(x_tr, diff.sum(axis=1)) + l2_f * w
        ga = diff.sum(axis=0)
        grad = np.empty_like(theta)
        grad[:h_dim] = gw
        grad[h_dim:] = ga
        return loss, grad

    res = minimize(_obj_grad, theta_init, method="L-BFGS-B", jac=True, options={"maxiter": 200})
    return np.asarray(res.x, dtype=np.float64) if np.all(np.isfinite(res.x)) else theta_init


def _fit_canonical_linear_probe(
    clf: DownstreamClassifier,
    ds: dict[SplitName, DownstreamViewDataset],
    cohort: TaskCohort,
    *,
    eval_pack: int,
    device: torch.device,
    num_workers: int,
    tu_batches_cache: list[PackedBatch] | None,
    prior_logit: float,
    surv_tr_np: tuple[NDArray[np.float64], NDArray[np.int64], NDArray[np.int8]] | None,
    surv_tu_np: tuple[NDArray[np.float64], NDArray[np.int64], NDArray[np.int8]] | None,
    init_log_haz: NDArray[np.float64] | None,
    eval_tuning_nll: Any,  # noqa: ANN401
    l2_grid: Sequence[float] = _FEMR_L2_GRID,
) -> tuple[NDArray[np.float64], NDArray[np.float64], float, float, dict[str, Any]]:
    """Run 1-pass frozen feature extraction + exact FEMR 20-point L2-swept linear/survival probe."""
    f_tr = _extract_frozen_last_features(
        clf, ds["train"], pack_tokens=eval_pack, device=device, num_workers=num_workers
    )
    f_tu = _extract_frozen_last_features(
        clf,
        ds["tuning"],
        pack_tokens=eval_pack,
        device=device,
        num_workers=num_workers,
        cached_batches=tu_batches_cache,
    )
    f_ho = _extract_frozen_last_features(
        clf, ds["held_out"], pack_tokens=eval_pack, device=device, num_workers=num_workers
    )

    f_tr_num = _maybe_upcast_f64(f_tr)
    if clf.task_type == "binary":
        assert clf.canon_lin is not None
        y_tr = cohort["train"].labels.astype(np.float64)
        h_dim = f_tr.shape[1]
        theta = np.zeros(h_dim + 1, dtype=np.float64)
        theta[-1] = float(prior_logit)
        single_class = y_tr.size == 0 or float(np.min(y_tr)) == float(np.max(y_tr))
        best_theta = theta.copy()
        best_l2 = 0.0
        best_nll = float("inf")
        best_temp = 1.0
        best_p_tu: NDArray[np.float64] | None = None
        grid_use = (0.0,) if single_class else tuple(l2_grid)
        for l2 in grid_use:
            if not single_class:
                theta = _solve_l2_logistic_lbfgs(f_tr_num, y_tr, float(l2), theta)
            z_tu = _matvec_f64(f_tu, theta[:-1]) + theta[-1]
            p_tu_raw = expit(z_tu)
            tu_nll, tu_temp, p_tu_sel, _ = eval_tuning_nll(p_tu_raw)
            if math.isfinite(tu_nll) and (best_p_tu is None or tu_nll < best_nll - 1e-7):
                best_nll = tu_nll
                best_temp = tu_temp
                best_p_tu = p_tu_sel
                best_theta = theta.copy()
                best_l2 = float(l2)
        assert best_p_tu is not None
        with torch.no_grad():
            clf.canon_lin.weight.copy_(
                torch.as_tensor(best_theta[:-1], dtype=torch.float32, device=device).view(1, h_dim)
            )
            clf.canon_lin.bias.copy_(
                torch.as_tensor([best_theta[-1]], dtype=torch.float32, device=device)
            )
        z_ho = _matvec_f64(f_ho, best_theta[:-1]) + best_theta[-1]
        p_ho = expit(z_ho)
        return (
            best_p_tu,
            p_ho,
            best_nll,
            best_temp,
            {
                "best_l2": best_l2,
                "l2_grid_size": len(grid_use),
                "motor_native_final_layer": False,
            },
        )

    assert surv_tr_np is not None and surv_tu_np is not None
    e_tr, b_tr_idx, c_tr = surv_tr_np
    e_tu, b_tu_idx, c_tu = surv_tu_np
    n_tr, k_bins = e_tr.shape
    n_tu = e_tu.shape[0]
    n_ho = f_ho.shape[0]
    ln2 = math.log(2.0)

    def _ev_matrix(
        n_rows: int, b_idx: NDArray[np.int64], c_arr: NDArray[np.int8], cause: int
    ) -> NDArray[np.float64]:
        mat = np.zeros((n_rows, k_bins), dtype=np.float64)
        mask = (c_arr == cause) & (b_idx >= 0) & (b_idx < k_bins)
        if np.any(mask):
            rows = np.flatnonzero(mask)
            mat[rows, b_idx[rows]] = 1.0
        return mat

    lh_tu_out = np.zeros((n_tu, 2, k_bins), dtype=np.float64)
    lh_ho_out = np.zeros((n_ho, 2, k_bins), dtype=np.float64)
    best_l2_by_cause: list[float] = [0.0, 0.0]

    if clf.motor_canon_surv is not None:
        d_m1 = f_tr.shape[2]
        f_tu_2d = f_tu.reshape(n_tu * k_bins, d_m1)
        f_ho_2d = f_ho.reshape(n_ho * k_bins, d_m1)
        for c_idx, cause in enumerate((1, 2)):
            i_tr = _ev_matrix(n_tr, b_tr_idx, c_tr, cause)
            i_tu = _ev_matrix(n_tu, b_tu_idx, c_tu, cause)
            tot_ev = float(i_tr.sum())
            tot_exp = max(1.0, float(e_tr.sum()))
            b0 = math.log2(max(1e-7, (tot_ev + 1e-3) / tot_exp))
            theta = np.zeros(d_m1 + 1, dtype=np.float64)
            theta[-1] = b0
            if tot_ev <= 0.0:
                best_theta = theta
                best_l2_by_cause[c_idx] = 0.0
            else:
                best_theta = theta.copy()
                best_c_nll = float("inf")
                for l2 in l2_grid:
                    theta = _solve_l2_motor_surv_lbfgs(f_tr_num, e_tr, i_tr, float(l2), theta)
                    raw_tu = _matvec_f64(f_tu_2d, theta[:-1]).reshape(n_tu, k_bins) + theta[-1]
                    eta_tu = np.clip(raw_tu, -30.0, 10.0)
                    c_nll = float(np.sum(e_tu * np.exp2(eta_tu) - ln2 * i_tu * eta_tu)) / float(
                        max(1, n_tu)
                    )
                    if math.isfinite(c_nll) and c_nll < best_c_nll - 1e-7:
                        best_c_nll = c_nll
                        best_theta = theta.copy()
                        best_l2_by_cause[c_idx] = float(l2)
            with torch.no_grad():
                clf.motor_canon_surv.cause_weight[c_idx].copy_(
                    torch.as_tensor(best_theta[:-1], dtype=torch.float32, device=device)
                )
                clf.motor_canon_surv.cause_bias[c_idx, 0].fill_(float(best_theta[-1]))
            log2_tu = _matvec_f64(f_tu_2d, best_theta[:-1]).reshape(n_tu, k_bins) + best_theta[-1]
            log2_ho = _matvec_f64(f_ho_2d, best_theta[:-1]).reshape(n_ho, k_bins) + best_theta[-1]
            lh_tu_out[:, c_idx, :] = np.clip(ln2 * log2_tu, -25.0, 5.0)
            lh_ho_out[:, c_idx, :] = np.clip(ln2 * log2_ho, -25.0, 5.0)
        used_motor_final = True
    else:
        assert clf.canon_lin is not None
        h_dim = f_tr.shape[1]
        for c_idx, cause in enumerate((1, 2)):
            i_tr = _ev_matrix(n_tr, b_tr_idx, c_tr, cause)
            i_tu = _ev_matrix(n_tu, b_tu_idx, c_tu, cause)
            theta = np.zeros(h_dim + k_bins, dtype=np.float64)
            if init_log_haz is not None:
                theta[h_dim:] = init_log_haz[c_idx]
            else:
                theta[h_dim:] = -8.0
            if float(i_tr.sum()) <= 0.0:
                best_theta = theta
                best_l2_by_cause[c_idx] = 0.0
            else:
                best_theta = theta.copy()
                best_c_nll = float("inf")
                for l2 in l2_grid:
                    theta = _solve_l2_pe_linear_surv_lbfgs(f_tr_num, e_tr, i_tr, float(l2), theta)
                    lin_tu = _matvec_f64(f_tu, theta[:h_dim])
                    eta_tu = np.clip(lin_tu[:, None] + theta[h_dim:][None, :], -25.0, 5.0)
                    c_nll = float(np.sum(e_tu * np.exp(eta_tu) - i_tu * eta_tu)) / float(
                        max(1, n_tu)
                    )
                    if math.isfinite(c_nll) and c_nll < best_c_nll - 1e-7:
                        best_c_nll = c_nll
                        best_theta = theta.copy()
                        best_l2_by_cause[c_idx] = float(l2)
            with torch.no_grad():
                clf.canon_lin.weight[c_idx].copy_(
                    torch.as_tensor(best_theta[:h_dim], dtype=torch.float32, device=device)
                )
                clf.canon_lin.bias[c_idx].copy_(
                    torch.as_tensor(best_theta[h_dim:], dtype=torch.float32, device=device)
                )
            lin_tu_b = _matvec_f64(f_tu, best_theta[:h_dim])
            lin_ho_b = _matvec_f64(f_ho, best_theta[:h_dim])
            lh_tu_out[:, c_idx, :] = np.clip(
                lin_tu_b[:, None] + best_theta[h_dim:][None, :], -25.0, 5.0
            )
            lh_ho_out[:, c_idx, :] = np.clip(
                lin_ho_b[:, None] + best_theta[h_dim:][None, :], -25.0, 5.0
            )
        used_motor_final = False

    tu_nll, tu_temp, lh_tu_sel, _ = eval_tuning_nll(lh_tu_out)
    return (
        lh_tu_sel,
        lh_ho_out,
        tu_nll,
        tu_temp,
        {
            "best_l2_c1": best_l2_by_cause[0],
            "best_l2_c2": best_l2_by_cause[1],
            "l2_grid_size": len(l2_grid),
            "motor_native_final_layer": used_motor_final,
        },
    )


def run_adapt(
    ckpt_dir: Path | str,
    stores: dict[SplitName, TimelineStore],
    cohort: TaskCohort,
    spec: AdaptSpec,
    out_dir: Path | str,
    *,
    reference_preds: dict[str, Path] | None = None,
) -> dict[str, Any]:
    """Run zero-shot, frozen probe (EP or linear), and/or warm-started full FP32 LLRD FT."""
    for req_sp in ("train", "tuning", "held_out"):
        if req_sp not in stores:
            raise DataError(f"run_adapt requires {req_sp!r} split in stores")
        if req_sp not in cohort.splits:
            raise DataError(f"run_adapt requires {req_sp!r} split in cohort")

    torch.set_float32_matmul_precision("high")
    torch.manual_seed(spec.seed)
    np.random.seed(spec.seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    od = Path(out_dir)
    od.mkdir(parents=True, exist_ok=True)

    model, surv_spec, ckpt_vocab = load_checkpoint(
        ckpt_dir,
        compile_flex=spec.compile_flex,
        dropout=spec.ft_backbone_dropout if spec.ft_backbone_dropout > 0.0 else None,
        device=dev,
    )
    prov_fp = Path(ckpt_dir) / "provenance.json"
    ckpt_sha: str | None = None
    if prov_fp.exists():
        try:
            p_doc = json.loads(prov_fp.read_text())
            if isinstance(p_doc, dict) and isinstance(p_doc.get("weights_sha256"), str):
                ckpt_sha = str(p_doc["weights_sha256"])
        except (OSError, json.JSONDecodeError):
            ckpt_sha = None
    if ckpt_sha is None:
        ckpt_sha = checkpoint_weights_sha256(ckpt_dir)

    # Automatic cross-site vocabulary alignment + ontology ancestor recovery when vocab differs
    code_remap: NDArray[np.int32] | None = None
    tr_vocab = stores["train"].vocab_df
    if ckpt_vocab is not None and tr_vocab is not None:
        if ckpt_vocab.height != tr_vocab.height or (
            "canonical_key" in ckpt_vocab.columns
            and "canonical_key" in tr_vocab.columns
            and ckpt_vocab["canonical_key"].to_list() != tr_vocab["canonical_key"].to_list()
        ):
            aligner = VocabAligner.align(tr_vocab, ckpt_vocab)
            if stores["train"].has_ontology:
                aligner = aligner.recover_with_ontology(stores["train"], ckpt_vocab=ckpt_vocab)
            code_remap = aligner.site_to_ckpt

    max_len = min(spec.max_seq_len, model.spec.max_position_embeddings)
    min_pack = ((max_len + 256 + 127) // 128) * 128
    pack_tokens = max(spec.pack_tokens, min_pack)
    if spec.eval_pack_tokens > 0:
        eval_pack = max(pack_tokens, ((spec.eval_pack_tokens + 127) // 128) * 128)
    elif (
        spec.compile_flex
        and dev.type == "cuda"
        and torch.cuda.get_device_properties(dev).total_memory >= 48_000_000_000
    ):
        eval_pack = max(pack_tokens, 98304)
    else:
        eval_pack = pack_tokens

    ds: dict[SplitName, DownstreamViewDataset] = {
        sp: build_downstream_dataset(
            model.spec, stores[sp], cohort[sp], max_seq_len=max_len, code_remap=code_remap
        )
        for sp in ("train", "tuning", "held_out")
    }

    # Mode: zero-shot evaluation (1-pass analytical survival/query or batched rollout)
    if spec.mode == "zeroshot":
        tz0 = time.perf_counter()
        zs_dir = od / "zeroshot"
        base_vocab_n = int(model.spec.base_vocab_size or model.spec.vocab_size)
        if isinstance(model, DelphiFoundationModel) and 0 <= model.no_event_token_id < base_vocab_n:
            base_vocab_n = int(model.no_event_token_id)

        # Combine checkpoint metadata (surv_spec + ckpt_vocab) with remapped site metadata so
        # cross-site zero-shot retains all checkpoint death codes and numeric lab indicators.
        death_set_all: set[int] = set()
        if surv_spec is not None:
            for d_id in surv_spec.death_ids:
                if 3 <= int(d_id) < base_vocab_n:
                    death_set_all.add(int(d_id))
        if ckpt_vocab is not None and "code_id" in ckpt_vocab.columns:
            if "is_death" in ckpt_vocab.columns:
                for d_raw in ckpt_vocab.filter(pl.col("is_death"))["code_id"].to_list():
                    if d_raw is not None and 3 <= int(d_raw) < base_vocab_n:
                        death_set_all.add(int(d_raw))
            c_col = next(
                (c for c in ("canonical_key", "code_str", "code") if c in ckpt_vocab.columns),
                None,
            )
            if c_col is not None:
                for cid_r, tok_r in zip(
                    ckpt_vocab["code_id"].to_list(), ckpt_vocab[c_col].to_list(), strict=False
                ):
                    if (
                        cid_r is not None
                        and 3 <= int(cid_r) < base_vocab_n
                        and is_death_code_str(str(tok_r))
                    ):
                        death_set_all.add(int(cid_r))

        raw_death_ids = stores["train"].detect_death_ids()
        ckpt_has_num = np.zeros(int(model.spec.vocab_size), dtype=bool)
        if (
            ckpt_vocab is not None
            and "code_id" in ckpt_vocab.columns
            and "is_numeric" in ckpt_vocab.columns
        ):
            for c_raw in ckpt_vocab.filter(pl.col("is_numeric"))["code_id"].to_list():
                if c_raw is not None and 3 <= int(c_raw) < base_vocab_n:
                    ckpt_has_num[int(c_raw)] = True
        if code_remap is not None:
            for c in raw_death_ids:
                if 0 <= int(c) < code_remap.size:
                    mc = int(code_remap[int(c)])
                    if 3 <= mc < base_vocab_n:
                        death_set_all.add(mc)
            site_hn = stores["train"].has_num_stats
            for sc in np.flatnonzero(site_hn):
                if 0 <= int(sc) < code_remap.size:
                    mc = int(code_remap[int(sc)])
                    if 3 <= mc < base_vocab_n:
                        ckpt_has_num[mc] = True
        else:
            for c in raw_death_ids:
                if 3 <= int(c) < base_vocab_n:
                    death_set_all.add(int(c))
            site_hn = np.asarray(stores["train"].has_num_stats, dtype=bool)
            n_copy = min(base_vocab_n, site_hn.size)
            ckpt_has_num[:n_copy] |= site_hn[:n_copy]
        death_ids = sorted(death_set_all)

        resolved_targets = _resolve_zeroshot_targets(
            spec.zeroshot_target_codes,
            vocab_size=base_vocab_n,
            site_vocab=tr_vocab,
            ckpt_vocab=ckpt_vocab,
            code_remap=code_remap,
            death_ids=death_ids,
            surv_spec=surv_spec,
        )
        death_set = set(death_ids)
        # If any queried target component is death itself (including death-inclusive composites
        # like MACE = MI + stroke + death), death cannot simultaneously act as a competing event.
        target_is_death = bool(death_set) and any(
            tail == 0 and cid in death_set for cid, tail in resolved_targets
        )
        use_competing_death = (spec.task_type == "competing_risk") and (not target_is_death)
        allowed_vocab = _build_allowed_vocab_mask(model, ckpt_vocab)
        ckpt_ns_fp = Path(ckpt_dir) / "numeric_stats.parquet"
        ns_df_src: pl.DataFrame | None = None
        if ckpt_ns_fp.exists():
            try:
                ns_df_src = pl.read_parquet(ckpt_ns_fp)
            except OSError:
                ns_df_src = None
        if ns_df_src is None and code_remap is None:
            ns_df_src = stores["train"].numeric_stats_df
        rollout_num_stats, multi_unit_codes = _build_rollout_numeric_stats(ns_df_src)
        queried_multi_unit = sorted(
            {int(c) for c, t in resolved_targets if int(t) > 0 and int(c) in multi_unit_codes}
        )

        p_tu, zs_meta_tu = _predict_zeroshot_probs(
            model,
            ds["tuning"],
            surv_spec=surv_spec,
            targets=resolved_targets,
            zeroshot_method=spec.zeroshot_method,
            horizon_days=spec.tar_days,
            n_rollouts=spec.zeroshot_n_rollouts,
            max_new_tokens=spec.zeroshot_max_new_tokens,
            pack_tokens=eval_pack,
            device=dev,
            num_workers=spec.num_workers,
            death_ids=death_ids,
            target_is_death=target_is_death,
            competing_death=use_competing_death,
            has_num_stats=ckpt_has_num,
            numeric_stats=rollout_num_stats or None,
            allowed_vocab_mask=allowed_vocab,
        )
        p_ho, zs_meta_ho = _predict_zeroshot_probs(
            model,
            ds["held_out"],
            surv_spec=surv_spec,
            targets=resolved_targets,
            zeroshot_method=spec.zeroshot_method,
            horizon_days=spec.tar_days,
            n_rollouts=spec.zeroshot_n_rollouts,
            max_new_tokens=spec.zeroshot_max_new_tokens,
            pack_tokens=eval_pack,
            device=dev,
            num_workers=spec.num_workers,
            death_ids=death_ids,
            target_is_death=target_is_death,
            competing_death=use_competing_death,
            has_num_stats=ckpt_has_num,
            numeric_stats=rollout_num_stats or None,
            allowed_vocab_mask=allowed_vocab,
        )
        extra_zs: dict[str, Any] = {
            "recipe": model.spec.recipe_name,
            "horizon_days": float(spec.tar_days),
            "competing_death": bool(use_competing_death),
            "seconds": round(time.perf_counter() - tz0, 2),
            **zs_meta_ho,
        }
        if "rollout_coverage_mean" in zs_meta_tu:
            extra_zs["tuning_rollout_coverage_mean"] = zs_meta_tu["rollout_coverage_mean"]
        if queried_multi_unit:
            extra_zs["multi_unit_rollout_codes"] = queried_multi_unit
        if spec.task_type == "competing_risk":
            return {
                "zeroshot": evaluate_and_save_competing_risk_probs(
                    out_dir=zs_dir,
                    tu_cohort=cohort["tuning"],
                    p_tu=p_tu,
                    ho_cohort=cohort["held_out"],
                    p_ho=p_ho,
                    tar_days=spec.tar_days,
                    recalibrate_baseline_hazard=spec.recalibrate_baseline_hazard,
                    extra=extra_zs,
                )
            }
        return {
            "zeroshot": evaluate_and_save_binary(
                out_dir=zs_dir,
                tu_cohort=cohort["tuning"],
                p_tu=p_tu,
                ho_cohort=cohort["held_out"],
                p_ho=p_ho,
                extra=extra_zs,
                reference_preds=reference_preds,
            )
        }

    readout_kind = (
        spec.readout
        if (spec.mode == "linear_probe" and spec.readout in ("linear", "canonical_linear"))
        else ("linear" if spec.mode == "linear_probe" else spec.readout)
    )

    # Precompute competing-risk exposures when task_type == "competing_risk"
    surv_edges: NDArray[np.float64] | None = None
    surv_tr_np: tuple[NDArray[np.float64], NDArray[np.int64], NDArray[np.int8]] | None = None
    surv_tr_t: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None
    surv_tu_np: tuple[NDArray[np.float64], NDArray[np.int64], NDArray[np.int8]] | None = None
    init_log_haz: NDArray[np.float64] | None = None
    cause1_weight = 1.0
    n_surv_bins_eff = int(spec.n_surv_bins)
    if spec.task_type == "competing_risk":
        if (
            readout_kind == "canonical_linear"
            and isinstance(model, MotorFoundationModel)
            and model.surv_head is not None
        ):
            # Reuse MOTOR's exact pretraining time-bin grid truncated cleanly at tar_days
            # so MotorCanonicalSurvHead aligns 1:1 with pretrained MotorSurvivalHead.final_layer.
            m_edges = model.surv_head.edges.detach().cpu().numpy().astype(np.float64)
            pre_cuts = [
                float(e)
                for e in m_edges[:-1]
                if math.isfinite(float(e)) and float(e) < float(spec.tar_days) - 1e-9
            ]
            if not pre_cuts or pre_cuts[0] != 0.0:
                pre_cuts = [0.0] + [c for c in pre_cuts if c > 0.0]
            surv_edges = np.asarray([*pre_cuts, float(spec.tar_days)], dtype=np.float64)
            n_surv_bins_eff = int(surv_edges.size - 1)
        else:
            tr_et = cohort["train"].event_time_days
            tr_ev = cohort["train"].event_type
            ev_times_q = tr_et[tr_ev == 1]
            if ev_times_q.size < spec.n_surv_bins:
                ev_times_q = tr_et[tr_ev > 0]
            surv_edges = make_interval_edges(
                spec.tar_days,
                n_bins=spec.n_surv_bins,
                spacing=spec.surv_edge_spacing,
                event_times=ev_times_q if spec.surv_edge_spacing == "quantile" else None,
            )
            n_surv_bins_eff = int(surv_edges.size - 1)
        e_tr, b_tr, c_tr = compute_exposures(
            cohort["train"].event_time_days, cohort["train"].event_type, surv_edges
        )
        surv_tr_np = (e_tr, b_tr, c_tr)
        init_log_haz = marginal_log_hazards(e_tr, b_tr, c_tr)
        if spec.cause1_balance:
            n_c1 = int((c_tr == 1).sum())
            n_c2 = int((c_tr == 2).sum())
            cause1_weight = float(np.clip(math.sqrt(max(1, n_c2) / max(1, n_c1)), 1.0, 5.0))
        surv_tr_t = (
            torch.from_numpy(e_tr.astype(np.float32)).to(dev),
            torch.from_numpy(b_tr.astype(np.int64)).to(dev),
            torch.from_numpy(c_tr.astype(np.int8)).to(dev),
        )
        surv_tu_np = compute_exposures(
            cohort["tuning"].event_time_days, cohort["tuning"].event_type, surv_edges
        )

    prior_p = float(np.clip(cohort["train"].labels.mean(), 1e-5, 1.0 - 1e-5))
    prior_logit = math.log(prior_p / (1.0 - prior_p))
    clf = DownstreamClassifier(
        model,
        task_type=spec.task_type,
        n_queries=spec.n_queries,
        attn_dq=spec.attn_dq,
        attn_dv=spec.attn_dv,
        attn_dropout=spec.attn_dropout,
        ep_use_x0=spec.ep_use_x0,
        prior_logit=prior_logit,
        n_surv_bins=n_surv_bins_eff,
        init_log_haz=init_log_haz,
        readout=readout_kind,
        warmstart_ep=spec.warmstart_ep,
        structured_head_hidden_dim=spec.structured_head_hidden_dim,
        structured_hlast_skip=spec.structured_hlast_skip,
        prompt_n_queries=spec.prompt_n_queries,
    ).to(device=dev, dtype=torch.float32)
    if clf.warmstarted_from_query_surv:
        print(
            f"[WARMSTART] Initialized StructuredNullKeyEP from pretrained ApolloQuerySurvHead "
            f"(K={spec.n_queries}, d_q={spec.attn_dq}, d_v={spec.attn_dv})",
            flush=True,
        )
    elif (
        readout_kind == "structured_ep"
        and spec.warmstart_ep
        and isinstance(getattr(model, "surv_head", None), ApolloQuerySurvHead)
    ):
        qs_w = getattr(model, "surv_head")
        assert isinstance(qs_w, ApolloQuerySurvHead)
        warnings.warn(
            f"warmstart_ep=True skipped for readout='structured_ep': requested "
            f"(K={spec.n_queries}, d_q={spec.attn_dq}, d_v={spec.attn_dv}) does not match "
            f"pretrained ApolloQuerySurvHead (K={qs_w.pooler.n_queries}, "
            f"d_q={qs_w.pooler.d_q}, d_v={qs_w.pooler.d_v}).",
            UserWarning,
            stacklevel=2,
        )

    y_tr_t = torch.from_numpy(cohort["train"].labels.astype(np.float32)).to(dev)

    def train_loss(
        logits: torch.Tensor, ridx: torch.Tensor, reduction: str = "mean"
    ) -> torch.Tensor:
        if spec.task_type == "binary":
            return F.binary_cross_entropy_with_logits(logits, y_tr_t[ridx], reduction=reduction)
        assert surv_tr_t is not None
        return pe_competing_risk_loss_torch(
            logits,
            surv_tr_t[0][ridx],
            surv_tr_t[1][ridx],
            surv_tr_t[2][ridx],
            cause1_weight=cause1_weight,
            cause2_weight=1.0,
            reduction=reduction,
        )

    def eval_tuning_nll(
        preds_tu: NDArray[np.float64],
    ) -> tuple[float, float, NDArray[np.float64], dict[str, Any]]:
        if spec.task_type == "binary":
            ll_raw = bce_logloss(cohort["tuning"].labels, preds_tu)
            if spec.calibrated_early_stop:
                t_opt, ll_cal, p_cal = fit_temperature_binary(cohort["tuning"].labels, preds_tu)
                sel = ll_cal
                preds_sel = p_cal
            else:
                t_opt = 1.0
                sel = ll_raw
                preds_sel = preds_tu
            m_tu = binary_metrics(cohort["tuning"].labels, preds_sel)
            tu_log: dict[str, Any] = {
                "tuning_nll": round(float(sel), 6) if math.isfinite(sel) else None,
                "tuning_nll_raw": round(float(ll_raw), 6) if math.isfinite(ll_raw) else None,
                "tuning_temp": round(float(t_opt), 4),
                "tuning_auroc": (
                    round(float(m_tu["auroc"]), 5) if math.isfinite(m_tu["auroc"]) else None
                ),
                "tuning_auprc": (
                    round(float(m_tu["auprc"]), 5) if math.isfinite(m_tu["auprc"]) else None
                ),
            }
            return sel, t_opt, preds_sel, tu_log
        assert surv_tu_np is not None and surv_edges is not None
        nll_raw, c1_raw, _ = pe_competing_risk_nll_numpy(preds_tu, *surv_tu_np)
        has_c1_tu = bool(np.any(surv_tu_np[2] == 1))
        if spec.calibrated_early_stop:
            alpha_c1, _d1, _d2, lh_cal = fit_hazard_temperature_and_baseline(preds_tu, *surv_tu_np)
            nll_cal, c1_cal, _ = pe_competing_risk_nll_numpy(lh_cal, *surv_tu_np)
            # Select on Cause-1 PE-NLL whenever Cause-1 events exist so frequent competing
            # mortality cannot dominate early stopping on rare clinical endpoints.
            sel = c1_cal if has_c1_tu else nll_cal
            c1_rep = c1_cal
            lh_for_cif = lh_cal
            tu_alpha = alpha_c1
        else:
            sel = c1_raw if has_c1_tu else nll_raw
            c1_rep = c1_raw
            lh_for_cif = preds_tu
            tu_alpha = 1.0
        h_ref = float(spec.horizons_days[-1]) if spec.horizons_days else float(surv_edges[-1])
        tu_cif = hazards_to_cif(lh_for_cif, surv_edges, horizon=h_ref, cause=1)
        tu_ipcw = ipcw_metrics(
            tu_cif, cohort["tuning"].event_time_days, cohort["tuning"].event_type, h_ref
        )
        tu_log = {
            "tuning_nll": round(float(sel), 6) if math.isfinite(sel) else None,
            "tuning_nll_raw": round(float(nll_raw), 6) if math.isfinite(nll_raw) else None,
            "tuning_c1_nll": round(float(c1_rep), 6) if math.isfinite(c1_rep) else None,
            "tuning_temp": round(float(tu_alpha), 4) if math.isfinite(tu_alpha) else None,
            "tuning_auroc": (
                round(float(tu_ipcw["auroc"]), 5) if math.isfinite(tu_ipcw["auroc"]) else None
            ),
            "tuning_auprc": (
                round(float(tu_ipcw["auprc"]), 5) if math.isfinite(tu_ipcw["auprc"]) else None
            ),
            "tuning_oe": (
                round(float(tu_ipcw["ipcw_oe"]), 4) if math.isfinite(tu_ipcw["ipcw_oe"]) else None
            ),
        }
        return sel, tu_alpha, preds_tu, tu_log

    results: dict[str, Any] = {}
    probe_key = "linear_probe" if readout_kind in ("linear", "canonical_linear") else "ep_probe"
    ep_dir = od / probe_key
    head_mods = clf.probe_head_modules()
    warm_tu_nll = float("inf")
    warm_temp = 1.0
    warm_preds_tu: NDArray[np.float64] | None = None

    cache_fingerprint: dict[str, Any] = {
        "ckpt_sha256": ckpt_sha,
        "cohort_name": cohort.name,
        "task_type": spec.task_type,
        "readout": readout_kind,
        "calibrated_early_stop": bool(spec.calibrated_early_stop),
        "cause1_balance": bool(spec.cause1_balance),
        "recalibrate_baseline_hazard": bool(spec.recalibrate_baseline_hazard),
        "tar_days": float(spec.tar_days),
        "n_surv_bins": int(clf.n_surv_bins),
        "surv_edge_spacing": str(spec.surv_edge_spacing),
        "horizons_days": [float(h) for h in spec.horizons_days],
        "n_queries": int(spec.n_queries),
        "attn_dq": int(spec.attn_dq),
        "attn_dv": int(spec.attn_dv),
        "attn_dropout": float(spec.attn_dropout),
        "ep_use_x0": bool(spec.ep_use_x0),
        "warmstart_ep": bool(spec.warmstart_ep),
        "warmstart_pool_lr_mult": float(spec.warmstart_pool_lr_mult),
        "warmstart_head_warmup_frac": float(spec.warmstart_head_warmup_frac),
        "lr_probe": float(spec.lr_probe),
        "weight_decay": float(spec.weight_decay),
        "probe_epochs": int(spec.probe_epochs),
        "probe_max_steps": int(spec.probe_max_steps),
        "probe_patience": (None if spec.probe_patience is None else int(spec.probe_patience)),
        "max_seq_len": int(max_len),
        "n_tr": len(cohort["train"]),
        "n_tu": len(cohort["tuning"]),
        "n_ho": len(cohort["held_out"]),
        "pos_tr": int(cohort["train"].labels.sum()),
        "pos_tu": int(cohort["tuning"].labels.sum()),
        "seed": int(spec.seed),
    }
    if int(spec.structured_head_hidden_dim) != 64:
        cache_fingerprint["structured_head_hidden_dim"] = int(spec.structured_head_hidden_dim)
    if bool(spec.structured_hlast_skip):
        cache_fingerprint["structured_hlast_skip"] = True
    if int(spec.prompt_n_queries) != 1:
        cache_fingerprint["prompt_n_queries"] = int(spec.prompt_n_queries)

    # Materialize tuning eval packs once in pinned CPU RAM when compact (avoids worker respawns)
    tu_batches_cache = _build_eval_batch_cache(
        ds["tuning"],
        pack_tokens=eval_pack,
        device=dev,
        num_workers=spec.num_workers,
        max_packs=256,
    )

    # Stage 1: Frozen Readout Probe (reuse cached safetensors ONLY when explicitly enabled AND
    # fingerprint matches ckpt/cohort/head dims/seed)
    cache_hit = (
        spec.mode in ("ft", "both")
        and spec.reuse_cached_probe
        and load_adapter_state(head_mods, ep_dir, expected_meta=cache_fingerprint)
    )
    if cache_hit:
        raw_cached_tu = predict_all(
            clf,
            ds["tuning"],
            pack_tokens=eval_pack,
            device=dev,
            num_workers=spec.num_workers,
            cached_batches=tu_batches_cache,
        )
        warm_tu_nll, warm_temp, warm_preds_tu, _ = eval_tuning_nll(raw_cached_tu)
        if spec.mode == "both":
            sum_fp = ep_dir / "summary.json"
            if sum_fp.exists():
                results[probe_key] = json.loads(sum_fp.read_text())
            else:
                preds_ho_cached = predict_all(
                    clf,
                    ds["held_out"],
                    pack_tokens=eval_pack,
                    device=dev,
                    num_workers=spec.num_workers,
                )
                if spec.task_type == "binary" and spec.calibrated_early_stop:
                    preds_ho_cached = apply_temperature_probs(preds_ho_cached, warm_temp)
                if spec.task_type == "binary":
                    results[probe_key] = evaluate_and_save_binary(
                        out_dir=ep_dir,
                        tu_cohort=cohort["tuning"],
                        p_tu=warm_preds_tu,
                        ho_cohort=cohort["held_out"],
                        p_ho=preds_ho_cached,
                        reference_preds=reference_preds,
                    )
                else:
                    assert surv_edges is not None
                    results[probe_key] = evaluate_and_save_competing_risk(
                        out_dir=ep_dir,
                        tu_cohort=cohort["tuning"],
                        lh_tu=warm_preds_tu,
                        ho_cohort=cohort["held_out"],
                        lh_ho=preds_ho_cached,
                        edges=surv_edges,
                        horizons=spec.horizons_days,
                        apply_recalibration=spec.recalibrate_baseline_hazard,
                    )
    elif (
        spec.mode in ("ep_probe", "linear_probe", "both", "ft")
        and readout_kind == "canonical_linear"
    ):
        ta0 = time.perf_counter()
        for p in clf.model.parameters():
            p.requires_grad = False
        if clf.motor_canon_surv is not None:
            for p in clf.motor_canon_surv.final_layer.parameters():
                p.requires_grad = False
            fitted_head_params = [
                clf.motor_canon_surv.cause_weight,
                clf.motor_canon_surv.cause_bias,
            ]
            final_layer_n_params = int(
                sum(p.numel() for p in clf.motor_canon_surv.final_layer.parameters())
            )
        else:
            fitted_head_params = [p for m in head_mods for p in m.parameters()]
            final_layer_n_params = 0
        best_ap_preds_tu, preds_ho_ap, best_ap_nll, best_ap_temp, canon_extra = (
            _fit_canonical_linear_probe(
                clf,
                ds,
                cohort,
                eval_pack=eval_pack,
                device=dev,
                num_workers=spec.num_workers,
                tu_batches_cache=tu_batches_cache,
                prior_logit=prior_logit,
                surv_tr_np=surv_tr_np,
                surv_tu_np=surv_tu_np,
                init_log_haz=init_log_haz,
                eval_tuning_nll=eval_tuning_nll,
            )
        )
        warm_preds_tu = best_ap_preds_tu
        warm_tu_nll = best_ap_nll
        warm_temp = best_ap_temp
        save_adapter_state(
            head_mods,
            ep_dir,
            meta={**cache_fingerprint, "best_epoch": 1.0, "steps_run": len(_FEMR_L2_GRID)},
        )
        if spec.task_type == "binary" and spec.calibrated_early_stop:
            preds_ho_ap = apply_temperature_probs(preds_ho_ap, best_ap_temp)
        extra_ap = {
            "readout": readout_kind,
            "best_epoch": 1.0,
            "steps_run": len(_FEMR_L2_GRID),
            "head_params": int(sum(p.numel() for p in fitted_head_params)),
            "final_layer_params": final_layer_n_params,
            "calibrated_early_stop": bool(spec.calibrated_early_stop),
            "temp_cal": float(best_ap_temp),
            "seconds": round(time.perf_counter() - ta0, 2),
            **canon_extra,
        }
        if spec.task_type == "binary":
            ep_summary = evaluate_and_save_binary(
                out_dir=ep_dir,
                tu_cohort=cohort["tuning"],
                p_tu=best_ap_preds_tu,
                ho_cohort=cohort["held_out"],
                p_ho=preds_ho_ap,
                extra=extra_ap,
                reference_preds=reference_preds,
            )
        else:
            assert surv_edges is not None
            ep_summary = evaluate_and_save_competing_risk(
                out_dir=ep_dir,
                tu_cohort=cohort["tuning"],
                lh_tu=best_ap_preds_tu,
                ho_cohort=cohort["held_out"],
                lh_ho=preds_ho_ap,
                edges=surv_edges,
                horizons=spec.horizons_days,
                apply_recalibration=spec.recalibrate_baseline_hazard,
                extra=extra_ap,
            )
        if spec.mode in ("ep_probe", "linear_probe", "both"):
            results[probe_key] = ep_summary
    elif spec.mode in ("ep_probe", "linear_probe", "both", "ft"):
        ta0 = time.perf_counter()
        for p in clf.model.parameters():
            p.requires_grad = False
        for mod in head_mods:
            for p in mod.parameters():
                p.requires_grad = True

        warm_pool_mods = clf.warmstart_pool_modules()
        warm_pool_ids = {id(p) for m in warm_pool_mods for p in m.parameters()}
        pool_lr_mult = float(spec.warmstart_pool_lr_mult) if warm_pool_ids else 1.0
        warm_pool_lr = float(spec.lr_probe) * max(0.0, pool_lr_mult)

        if warm_pool_ids and pool_lr_mult != 1.0:
            cold_mods = [m for m in head_mods if m not in warm_pool_mods]
            cold_groups = _split_decay_groups(
                cold_mods, lr=spec.lr_probe, weight_decay=spec.weight_decay
            )
            for g in cold_groups:
                g["base_lr"] = float(spec.lr_probe)
                g["is_warmstart_pool"] = False
            pool_groups = _split_decay_groups(
                warm_pool_mods, lr=warm_pool_lr, weight_decay=spec.weight_decay
            )
            for g in pool_groups:
                g["base_lr"] = warm_pool_lr
                g["is_warmstart_pool"] = True
            probe_groups = cold_groups + pool_groups
        else:
            probe_groups = _split_decay_groups(
                head_mods, lr=spec.lr_probe, weight_decay=spec.weight_decay
            )
            for g in probe_groups:
                g["base_lr"] = float(spec.lr_probe)
                g["is_warmstart_pool"] = False

        warm_pool_params = [p for m in warm_pool_mods for p in m.parameters() if p.requires_grad]
        head_params = [p for m in head_mods for p in m.parameters() if p.requires_grad]
        opt_a = torch.optim.AdamW(
            probe_groups, betas=(0.9, 0.95), eps=1e-8, fused=_all_params_cuda(probe_groups)
        )
        # Decouple Stage-1 probe training pack size from inference eval_pack so large-VRAM GPUs
        # (which auto-scale eval_pack to 98K) do not halve probe optimizer steps per epoch.
        ap_pack = pack_tokens
        if float(ds["train"].exact_lens.sum()) / max(1, ap_pack) < 40.0:
            ap_pack = max(min_pack, min(ap_pack, 16384))
        ap_sampler = PackedBatchSampler(
            ds["train"].exact_lens, pack_tokens=ap_pack, shuffle=True, seed=spec.seed
        )
        if len(ap_sampler) == 0:
            raise DataError("Training cohort produced 0 packed batches for probing")
        ap_collate = functools.partial(collate_packed, fixed_total_len=ap_pack, strict_no_drop=True)
        ap_min_bp = _resolve_effective_batch_patients(
            ap_sampler._batches, spec.min_batch_patients, spec.target_steps_per_epoch
        )
        ap_steps_ep = _count_opt_steps_per_epoch(ap_sampler._batches, ap_min_bp)
        ap_epochs = min(8, max(spec.probe_epochs, math.ceil(250 / ap_steps_ep)))
        ap_tot = ap_steps_ep * ap_epochs
        if spec.probe_max_steps > 0 and ap_tot > spec.probe_max_steps:
            ap_tot = int(spec.probe_max_steps)
            ap_epochs = max(1, math.ceil(ap_tot / ap_steps_ep))
        ap_eval_every = max(500, ap_tot // 5) if ap_steps_ep > 1500 else 0
        ap_warm = max(1, int(0.10 * ap_tot))
        ap_patience = spec.patience if spec.probe_patience is None else int(spec.probe_patience)
        pool_freeze_steps = (
            round(max(0.0, min(0.8, float(spec.warmstart_head_warmup_frac))) * ap_tot)
            if (warm_pool_params and float(spec.warmstart_head_warmup_frac) > 0.0)
            else 0
        )
        pool_ramp_steps = max(1, min(ap_warm, max(1, (ap_tot - pool_freeze_steps) // 4)))
        ap_min_es_step = max(ap_warm, pool_freeze_steps)
        if warm_pool_ids and (pool_lr_mult != 1.0 or pool_freeze_steps > 0):
            print(
                f"[WARMSTART_LPFT] pool_lr_mult={pool_lr_mult:.2f} (pool_lr={warm_pool_lr:.1e}, "
                f"head_lr={spec.lr_probe:.1e}) pool_freeze_steps={pool_freeze_steps}/{ap_tot} "
                f"({100.0 * pool_freeze_steps / max(1, ap_tot):.0f}%)",
                flush=True,
            )

        best_ap_nll = float("inf")
        best_ap_temp = 1.0
        best_ap_preds_tu: NDArray[np.float64] | None = None
        best_ap_states: list[dict[str, torch.Tensor]] | None = None
        best_ap_ep = 0.0
        ap_step = 0
        ap_no_imp = 0
        ap_done = False
        ep_logs: list[dict[str, Any]] = []
        ep_progress_path = ep_dir / "progress.jsonl"
        _reset_progress_jsonl(ep_progress_path)
        print(
            f"[{probe_key.upper()}_START {cohort.name}] "
            f"head_params={sum(p.numel() for p in head_params)} "
            f"epochs={ap_epochs} total_steps={ap_tot} min_bp={ap_min_bp} "
            f"eval_every={ap_eval_every} patience={ap_patience}",
            flush=True,
        )
        ap_tr_loss_t = torch.zeros((), device=dev, dtype=torch.float64)
        ap_tr_n = 0

        # Fast 1-pass (u_proj, o_ctx_n) feature caching for prompt_probe (~10x faster, exact parity)
        surv_h = getattr(clf.model, "surv_head", None)
        use_pp_cache = (
            readout_kind == "prompt_probe"
            and isinstance(surv_h, ApolloQuerySurvHead)
            and clf.prompt_head is not None
            and len(ds["train"]) <= 500_000
        )
        u_ho_c: torch.Tensor | None = None
        o_ho_c: torch.Tensor | None = None
        if use_pp_cache:
            assert isinstance(surv_h, ApolloQuerySurvHead) and clf.prompt_head is not None
            qs = surv_h
            prompt_head = clf.prompt_head

            @torch.no_grad()
            def _extract_pp_split(
                split_ds: DownstreamViewDataset,
                cached_b: list[PackedBatch] | None = None,
            ) -> tuple[torch.Tensor, torch.Tensor]:
                clf.model.eval()
                n_s = len(split_ds)
                u_arr = torch.empty((n_s, qs.n_bins, qs.rank), dtype=torch.float32)
                o_arr = torch.empty((n_s, qs.pooler.ctx_dim), dtype=torch.float32)
                if n_s == 0:
                    return u_arr, o_arr
                if cached_b is not None:
                    b_iter: Any = cached_b
                else:
                    s_samp = PackedBatchSampler(
                        split_ds.exact_lens, pack_tokens=eval_pack, shuffle=False
                    )
                    s_col = functools.partial(
                        collate_packed, fixed_total_len=eval_pack, strict_no_drop=True
                    )
                    b_iter = DataLoader(
                        split_ds,
                        batch_sampler=s_samp,
                        num_workers=spec.num_workers,
                        pin_memory=(dev.type == "cuda"),
                        collate_fn=s_col,
                    )
                use_amp = dev.type == "cuda"
                for b_s in b_iter:
                    bg_s = b_s.to(dev)
                    b_n = int(bg_s.last_idx.numel())
                    anc_doc = torch.arange(b_n, device=dev, dtype=torch.long)
                    with torch.amp.autocast(
                        device_type=dev.type, dtype=torch.bfloat16, enabled=use_amp
                    ):
                        h_s, x0_s = clf.model.encode(bg_s, return_x0=True)
                    z_b, o_b = qs.encode_anchors(
                        h_s,
                        x0_s,
                        bg_s,
                        clf.query_time_plr,
                        bg_s.last_idx,
                        anc_doc,
                        anc_gap_min=bg_s.pred_gap_min,
                        anc_age_yrs=bg_s.pred_age_yrs,
                    )
                    u_b = qs._project_u(z_b)
                    loc = b_s.row_indices
                    u_arr[loc] = u_b.detach().cpu().float()
                    o_arr[loc] = o_b.detach().cpu().float()
                return u_arr, o_arr

            u_tr_c, o_tr_c = _extract_pp_split(ds["train"])
            u_tu_c, o_tu_c = _extract_pp_split(ds["tuning"], cached_b=tu_batches_cache)
            u_ho_c, o_ho_c = _extract_pp_split(ds["held_out"])
            if dev.type == "cuda" and (u_tr_c.numel() + o_tr_c.numel()) * 4 < 2_000_000_000:
                u_tr_dev, o_tr_dev = u_tr_c.to(dev), o_tr_c.to(dev)
            else:
                u_tr_dev, o_tr_dev = u_tr_c, o_tr_c
            zeros_base = torch.zeros(
                (prompt_head.n_prompts, qs.n_bins), device=dev, dtype=torch.float32
            )

            @torch.no_grad()
            def _score_pp_cache(u_src: torch.Tensor, o_src: torch.Tensor) -> NDArray[np.float64]:
                prompt_head.eval()
                n_e = int(u_src.shape[0])
                out_e = (
                    np.zeros(n_e, dtype=np.float64)
                    if clf.task_type == "binary"
                    else np.zeros((n_e, 2, clf.n_surv_bins), dtype=np.float64)
                )
                for i0 in range(0, n_e, 4096):
                    i1 = min(n_e, i0 + 4096)
                    ub = u_src[i0:i1].to(dev, non_blocking=True)
                    ob = o_src[i0:i1].to(dev, non_blocking=True)
                    eta = qs.score_queries_from_u(
                        ub, ob, prompt_head.prompt_emb, zeros_base
                    ).reshape(i1 - i0, -1)
                    raw_e = prompt_head.bin_mix(eta.float()).float()
                    if clf.task_type == "binary":
                        out_e[i0:i1] = (
                            torch.sigmoid(raw_e.squeeze(-1)).cpu().numpy().astype(np.float64)
                        )
                    else:
                        out_e[i0:i1] = (
                            raw_e.view(-1, 2, clf.n_surv_bins).cpu().numpy().astype(np.float64)
                        )
                return out_e

            for ep in range(1, ap_epochs + 1):
                ap_sampler.set_epoch(1000 + ep)
                cur_micro = max(1, len(ap_sampler))
                cur_ep_steps = _count_opt_steps_per_epoch(ap_sampler._batches, ap_min_bp)
                prompt_head.train()
                opt_a.zero_grad(set_to_none=True)
                ap_acc_patients = 0
                ap_opt_step = 0
                for b_idx, row_idx_list in enumerate(ap_sampler, start=1):
                    ridx_cpu = torch.tensor(row_idx_list, dtype=torch.long)
                    ridx_dev = ridx_cpu.to(dev)
                    r_src = ridx_dev if u_tr_dev.device.type == dev.type else ridx_cpu
                    ub = u_tr_dev[r_src].to(dev, non_blocking=True)
                    ob = o_tr_dev[r_src].to(dev, non_blocking=True)
                    eta = qs.score_queries_from_u(
                        ub, ob, prompt_head.prompt_emb, zeros_base
                    ).reshape(int(ridx_dev.numel()), -1)
                    raw_l = prompt_head.bin_mix(eta.float()).float()
                    logits = (
                        raw_l.squeeze(-1)
                        if clf.task_type == "binary"
                        else raw_l.view(-1, 2, clf.n_surv_bins)
                    )
                    n_b = int(ridx_dev.numel())
                    if ap_min_bp > 0:
                        loss_sum_p = train_loss(logits, ridx_dev, reduction="sum")
                        ap_tr_loss_t = ap_tr_loss_t + loss_sum_p.detach().double()
                        ap_tr_n += n_b
                        (loss_sum_p / float(ap_min_bp)).backward()
                        ap_acc_patients += n_b
                        if ap_acc_patients < ap_min_bp and b_idx < cur_micro:
                            continue
                        p_scale = float(ap_min_bp) / float(max(1, ap_acc_patients))
                        if abs(p_scale - 1.0) > 1e-6:
                            for p in head_params:
                                if p.grad is not None:
                                    p.grad.mul_(p_scale)
                        ap_acc_patients = 0
                    else:
                        loss = train_loss(logits, ridx_dev, reduction="mean")
                        ap_tr_loss_t = ap_tr_loss_t + loss.detach().double() * float(n_b)
                        ap_tr_n += n_b
                        loss.backward()

                    mult = (
                        (ap_step + 1) / ap_warm
                        if ap_step < ap_warm
                        else 0.05
                        + 0.95
                        * 0.5
                        * (
                            1.0
                            + math.cos(
                                math.pi * min(1.0, (ap_step - ap_warm) / max(1, ap_tot - ap_warm))
                            )
                        )
                    )
                    for pg in opt_a.param_groups:
                        pg["lr"] = pg["base_lr"] * mult
                    gn = torch.nn.utils.clip_grad_norm_(head_params, 1.0)
                    if not bool(torch.isfinite(gn).item()):
                        opt_a.zero_grad(set_to_none=True)
                        raise TrainingError(f"Non-finite probe grad_norm at step={ap_step + 1}")
                    opt_a.step()
                    opt_a.zero_grad(set_to_none=True)
                    ap_step += 1
                    ap_opt_step += 1

                    is_last_batch_of_run = ep == ap_epochs and b_idx == cur_micro
                    do_eval = (
                        ap_eval_every > 0
                        and (
                            ap_step % ap_eval_every == 0
                            or ap_step >= ap_tot
                            or is_last_batch_of_run
                        )
                    ) or (
                        ap_eval_every == 0
                        and (b_idx == cur_micro or ap_step >= ap_tot or is_last_batch_of_run)
                    )
                    if do_eval:
                        ep_frac = round((ep - 1) + ap_opt_step / cur_ep_steps, 2)
                        tr_nll = (
                            float(ap_tr_loss_t.item()) / ap_tr_n if ap_tr_n > 0 else float("nan")
                        )
                        ap_tr_loss_t.zero_()
                        ap_tr_n = 0
                        preds_tu_raw = _score_pp_cache(u_tu_c, o_tu_c)
                        prompt_head.train()
                        tu_nll, tu_temp, preds_tu_sel, tu_log = eval_tuning_nll(preds_tu_raw)
                        if not math.isfinite(tu_nll):
                            raise TrainingError(
                                f"Non-finite tuning NLL ({tu_nll}) during prompt_probe "
                                f"at step={ap_step}"
                            )
                        improved = tu_nll < best_ap_nll - 1e-5
                        if improved:
                            best_ap_nll = tu_nll
                            best_ap_temp = tu_temp
                            best_ap_preds_tu = preds_tu_sel
                            best_ap_ep = ep_frac
                            ap_no_imp = 0
                            best_ap_states = [
                                {k: v.detach().cpu().clone() for k, v in m.state_dict().items()}
                                for m in head_mods
                            ]
                        else:
                            if ap_step >= ap_warm:
                                ap_no_imp += 1
                        ap_row_pp: dict[str, Any] = {
                            "stage": probe_key,
                            "cohort": cohort.name,
                            "epoch": ep_frac,
                            "step": ap_step,
                            "total_steps": ap_tot,
                            "train_nll": round(tr_nll, 6) if math.isfinite(tr_nll) else None,
                            **tu_log,
                            "best_tuning_nll": round(float(best_ap_nll), 6),
                            "is_best": bool(improved),
                            "no_improve": int(ap_no_imp),
                            "patience": int(ap_patience),
                            "elapsed_s": round(time.perf_counter() - ta0, 2),
                        }
                        ep_logs.append(ap_row_pp)
                        _append_progress_jsonl(ep_progress_path, ap_row_pp)
                        print(
                            _format_eval_progress_line(
                                f"{probe_key.upper()}_EVAL", cohort.name, ap_row_pp
                            ),
                            flush=True,
                        )
                        if ap_step >= ap_tot or (
                            ap_patience > 0 and ap_step >= ap_warm and ap_no_imp >= ap_patience
                        ):
                            ap_done = True
                            break
                if ap_done:
                    break
        else:
            tr_loader = DataLoader(
                ds["train"],
                batch_sampler=ap_sampler,
                num_workers=spec.num_workers,
                pin_memory=(dev.type == "cuda"),
                collate_fn=ap_collate,
                persistent_workers=(spec.num_workers > 0),
                prefetch_factor=4 if spec.num_workers > 0 else None,
            )
            pool_frozen = pool_freeze_steps > 0
            if pool_frozen:
                for p in warm_pool_params:
                    p.requires_grad = False
            for ep in range(1, ap_epochs + 1):
                ap_sampler.set_epoch(1000 + ep)
                ap_opt_total = _count_opt_steps_per_epoch(ap_sampler._batches, ap_min_bp)
                if ap_eval_every == 0:
                    if spec.probe_evals_per_epoch > 1 and ap_opt_total >= 200:
                        k_ev_p = int(spec.probe_evals_per_epoch)
                        ap_eval_pts = {
                            max(1, round(k * ap_opt_total / k_ev_p)) for k in range(1, k_ev_p + 1)
                        }
                    else:
                        ap_eval_pts = {ap_opt_total}
                else:
                    ap_eval_pts = set()
                cur_micro = max(1, len(tr_loader))
                clf.model.eval()
                for mod in head_mods:
                    mod.train()
                opt_a.zero_grad(set_to_none=True)
                ap_acc_patients = 0
                ap_opt_step = 0
                for b_idx, batch in enumerate(tr_loader, start=1):
                    if pool_frozen and ap_step >= pool_freeze_steps:
                        for p in warm_pool_params:
                            p.requires_grad = True
                        pool_frozen = False
                    bg = batch.to(dev)
                    n_b = int(bg.row_indices.numel())
                    logits_p = clf.forward_logits(bg, frozen_backbone=True)
                    if ap_min_bp > 0:
                        loss_sum_p = train_loss(logits_p, bg.row_indices, reduction="sum")
                        ap_tr_loss_t = ap_tr_loss_t + loss_sum_p.detach().double()
                        ap_tr_n += n_b
                        (loss_sum_p / float(ap_min_bp)).backward()
                        ap_acc_patients += n_b
                        if ap_acc_patients < ap_min_bp and b_idx < cur_micro:
                            continue
                        p_scale = float(ap_min_bp) / float(max(1, ap_acc_patients))
                        if abs(p_scale - 1.0) > 1e-6:
                            for p in head_params:
                                if p.grad is not None:
                                    p.grad.mul_(p_scale)
                        ap_acc_patients = 0
                    else:
                        loss = train_loss(logits_p, bg.row_indices, reduction="mean")
                        ap_tr_loss_t = ap_tr_loss_t + loss.detach().double() * float(n_b)
                        ap_tr_n += n_b
                        loss.backward()

                    mult = (
                        (ap_step + 1) / ap_warm
                        if ap_step < ap_warm
                        else 0.05
                        + 0.95
                        * 0.5
                        * (
                            1.0
                            + math.cos(
                                math.pi * min(1.0, (ap_step - ap_warm) / max(1, ap_tot - ap_warm))
                            )
                        )
                    )
                    if pool_frozen:
                        p_mult = 0.0
                    elif pool_freeze_steps > 0:
                        p_step = ap_step - pool_freeze_steps
                        p_tot = max(1, ap_tot - pool_freeze_steps)
                        p_mult = (
                            (p_step + 1) / pool_ramp_steps
                            if p_step < pool_ramp_steps
                            else 0.05
                            + 0.95
                            * 0.5
                            * (
                                1.0
                                + math.cos(
                                    math.pi
                                    * min(
                                        1.0,
                                        (p_step - pool_ramp_steps)
                                        / max(1, p_tot - pool_ramp_steps),
                                    )
                                )
                            )
                        )
                    else:
                        p_mult = mult
                    for pg in opt_a.param_groups:
                        pg["lr"] = pg["base_lr"] * (
                            p_mult if pg.get("is_warmstart_pool", False) else mult
                        )
                    gn = torch.nn.utils.clip_grad_norm_(head_params, 1.0)
                    if not bool(torch.isfinite(gn).item()):
                        opt_a.zero_grad(set_to_none=True)
                        raise TrainingError(f"Non-finite probe grad_norm at step={ap_step + 1}")
                    opt_a.step()
                    opt_a.zero_grad(set_to_none=True)
                    ap_step += 1
                    ap_opt_step += 1

                    is_last_batch_of_run = ep == ap_epochs and ap_opt_step == ap_opt_total
                    do_eval = (
                        ap_eval_every > 0
                        and (
                            ap_step % ap_eval_every == 0
                            or ap_step >= ap_tot
                            or is_last_batch_of_run
                        )
                    ) or (
                        ap_eval_every == 0
                        and (
                            ap_opt_step in ap_eval_pts or ap_step >= ap_tot or is_last_batch_of_run
                        )
                    )
                    if do_eval:
                        ep_frac = round((ep - 1) + ap_opt_step / max(1, ap_opt_total), 2)
                        tr_nll = (
                            float(ap_tr_loss_t.item()) / ap_tr_n if ap_tr_n > 0 else float("nan")
                        )
                        ap_tr_loss_t.zero_()
                        ap_tr_n = 0
                        preds_tu_raw = predict_all(
                            clf,
                            ds["tuning"],
                            pack_tokens=eval_pack,
                            device=dev,
                            num_workers=spec.num_workers,
                            cached_batches=tu_batches_cache,
                        )
                        clf.model.eval()
                        for mod in head_mods:
                            mod.train()
                        tu_nll, tu_temp, preds_tu_sel, tu_log = eval_tuning_nll(preds_tu_raw)
                        if not math.isfinite(tu_nll):
                            raise TrainingError(
                                f"Non-finite tuning NLL ({tu_nll}) during Stage-1 probe "
                                f"at step={ap_step}"
                            )
                        improved = tu_nll < best_ap_nll - 1e-5
                        if improved:
                            best_ap_nll = tu_nll
                            best_ap_temp = tu_temp
                            best_ap_preds_tu = preds_tu_sel
                            best_ap_ep = ep_frac
                            ap_no_imp = 0
                            best_ap_states = [
                                {k: v.detach().cpu().clone() for k, v in m.state_dict().items()}
                                for m in head_mods
                            ]
                        else:
                            if ap_step >= ap_min_es_step:
                                ap_no_imp += 1
                        ap_row: dict[str, Any] = {
                            "stage": probe_key,
                            "cohort": cohort.name,
                            "epoch": ep_frac,
                            "step": ap_step,
                            "total_steps": ap_tot,
                            "train_nll": round(tr_nll, 6) if math.isfinite(tr_nll) else None,
                            **tu_log,
                            "best_tuning_nll": round(float(best_ap_nll), 6),
                            "is_best": bool(improved),
                            "no_improve": int(ap_no_imp),
                            "patience": int(ap_patience),
                            "elapsed_s": round(time.perf_counter() - ta0, 2),
                        }
                        ep_logs.append(ap_row)
                        _append_progress_jsonl(ep_progress_path, ap_row)
                        print(
                            _format_eval_progress_line(
                                f"{probe_key.upper()}_EVAL", cohort.name, ap_row
                            ),
                            flush=True,
                        )
                        if ap_step >= ap_tot or (
                            ap_patience > 0
                            and ap_step >= ap_min_es_step
                            and ap_no_imp >= ap_patience
                        ):
                            ap_done = True
                            break
                if ap_done:
                    break
            if pool_frozen:
                for p in warm_pool_params:
                    p.requires_grad = True
                pool_frozen = False

        if best_ap_states is not None:
            for mod, st in zip(head_mods, best_ap_states, strict=True):
                mod.load_state_dict(st, strict=True)
        if best_ap_preds_tu is None:
            raise TrainingError(
                "Stage-1 probe completed without producing finite tuning predictions"
            )
        warm_preds_tu = best_ap_preds_tu
        warm_tu_nll = best_ap_nll
        warm_temp = best_ap_temp
        save_adapter_state(
            head_mods,
            ep_dir,
            meta={**cache_fingerprint, "best_epoch": best_ap_ep, "steps_run": ap_step},
        )
        if use_pp_cache and u_ho_c is not None and o_ho_c is not None:
            preds_ho_ap = _score_pp_cache(u_ho_c, o_ho_c)
        else:
            preds_ho_ap = predict_all(
                clf,
                ds["held_out"],
                pack_tokens=eval_pack,
                device=dev,
                num_workers=spec.num_workers,
            )
        if spec.task_type == "binary" and spec.calibrated_early_stop:
            preds_ho_ap = apply_temperature_probs(preds_ho_ap, best_ap_temp)
        extra_ap = {
            "readout": readout_kind,
            "best_epoch": best_ap_ep,
            "steps_run": ap_step,
            "head_params": int(sum(p.numel() for p in head_params)),
            "calibrated_early_stop": bool(spec.calibrated_early_stop),
            "temp_cal": float(best_ap_temp),
            "epoch_logs": ep_logs,
            "seconds": round(time.perf_counter() - ta0, 2),
        }
        if spec.task_type == "binary":
            ep_summary = evaluate_and_save_binary(
                out_dir=ep_dir,
                tu_cohort=cohort["tuning"],
                p_tu=best_ap_preds_tu,
                ho_cohort=cohort["held_out"],
                p_ho=preds_ho_ap,
                extra=extra_ap,
                reference_preds=reference_preds,
            )
        else:
            assert surv_edges is not None
            ep_summary = evaluate_and_save_competing_risk(
                out_dir=ep_dir,
                tu_cohort=cohort["tuning"],
                lh_tu=best_ap_preds_tu,
                ho_cohort=cohort["held_out"],
                lh_ho=preds_ho_ap,
                edges=surv_edges,
                horizons=spec.horizons_days,
                apply_recalibration=spec.recalibrate_baseline_hazard,
                extra=extra_ap,
            )
        if spec.mode in ("ep_probe", "linear_probe", "both"):
            results[probe_key] = ep_summary

    # Stage 2: Warm-started End-to-End FP32 Fine-Tuning with LLRD, optional L2-SP/EMA/grad-accum
    if spec.mode in ("ft", "both"):
        tf0 = time.perf_counter()
        if warm_preds_tu is None:
            raw_warm_tu = predict_all(
                clf,
                ds["tuning"],
                pack_tokens=eval_pack,
                device=dev,
                num_workers=spec.num_workers,
                cached_batches=tu_batches_cache,
            )
            warm_tu_nll, warm_temp, warm_preds_tu, _ = eval_tuning_nll(raw_warm_tu)

        for p in clf.parameters():
            p.requires_grad = True
        use_l2_sp = spec.l2_sp > 0.0
        eff_l2_sp_head = float(spec.l2_sp if spec.l2_sp_head is None else spec.l2_sp_head)
        use_head_l2_sp = eff_l2_sp_head > 0.0 and warm_preds_tu is not None
        opt = build_llrd_optimizer(
            clf,
            lr_backbone=spec.lr_backbone,
            lr_head=spec.lr_head,
            llrd=spec.llrd,
            weight_decay=spec.weight_decay,
            lr_attn=spec.lr_attn,
            lr_plr=spec.lr_plr if spec.lr_plr > 0.0 else None,
            backbone_weight_decay=0.0 if use_l2_sp else spec.weight_decay,
            head_weight_decay=0.0 if use_head_l2_sp else spec.weight_decay,
        )
        l2_sp_groups: list[
            tuple[dict[str, Any], list[torch.Tensor], list[torch.Tensor], float]
        ] = []
        if use_l2_sp or use_head_l2_sp:
            bb_anchor: dict[int, torch.Tensor] = {}
            head_anchor: dict[int, torch.Tensor] = {}
            if use_l2_sp:
                for name, p in clf.model.named_parameters():
                    is_emb = (
                        "code_emb" in name
                        or "tail_emb" in name
                        or "tail_scale" in name
                        or "num_decile" in name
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
                if (
                    clf.motor_canon_surv is not None
                    and clf.motor_canon_surv.final_layer.weight.requires_grad
                ):
                    fl_w = clf.motor_canon_surv.final_layer.weight
                    bb_anchor[id(fl_w)] = fl_w.detach().clone()
            if use_head_l2_sp:
                for mod in head_mods:
                    for name, p in mod.named_parameters():
                        if id(p) in bb_anchor or id(p) in head_anchor:
                            continue
                        is_emb = (
                            "code_emb" in name
                            or "tail_emb" in name
                            or "tail_scale" in name
                            or "num_decile" in name
                        )
                        is_bias = (
                            name.endswith(".bias") or name.endswith("_bias") or name == "bias"
                        )
                        if p.requires_grad and p.ndim >= 2 and not is_emb and not is_bias:
                            head_anchor[id(p)] = p.detach().clone()
            for pg in opt.param_groups:
                ps_bb = [p for p in pg["params"] if id(p) in bb_anchor]
                if ps_bb:
                    l2_sp_groups.append(
                        (pg, ps_bb, [bb_anchor[id(p)] for p in ps_bb], float(spec.l2_sp))
                    )
                ps_hd = [p for p in pg["params"] if id(p) in head_anchor]
                if ps_hd:
                    l2_sp_groups.append(
                        (pg, ps_hd, [head_anchor[id(p)] for p in ps_hd], eff_l2_sp_head)
                    )

        use_ema = spec.ema_decay > 0.0
        ema_shadow: dict[str, torch.Tensor] | None = (
            {k: v.detach().clone() for k, v in clf.state_dict().items() if v.is_floating_point()}
            if use_ema
            else None
        )

        ft_pack = pack_tokens
        if float(ds["train"].exact_lens.sum()) / max(1, ft_pack) < 40.0:
            ft_pack = max(min_pack, min(ft_pack, 16384))
        tr_sampler = PackedBatchSampler(
            ds["train"].exact_lens, pack_tokens=ft_pack, shuffle=True, seed=spec.seed
        )
        if len(tr_sampler) == 0:
            raise DataError("Training cohort produced 0 packed batches for fine-tuning")
        ft_collate = functools.partial(collate_packed, fixed_total_len=ft_pack, strict_no_drop=True)
        min_bp = _resolve_effective_batch_patients(
            tr_sampler._batches, spec.min_batch_patients, spec.target_steps_per_epoch
        )
        steps_ep = _count_opt_steps_per_epoch(tr_sampler._batches, min_bp)
        n_epochs = min(
            spec.ft_max_epochs, max(spec.ft_epochs, math.ceil(spec.min_steps / steps_ep))
        )
        total_steps = steps_ep * n_epochs
        if spec.ft_max_steps > 0 and total_steps > spec.ft_max_steps:
            total_steps = int(spec.ft_max_steps)
            n_epochs = max(1, math.ceil(total_steps / steps_ep))
        if spec.evals_per_epoch > 0:
            ft_eval_every = (
                max(250, total_steps // max(6, spec.evals_per_epoch * n_epochs))
                if steps_ep > 1500
                else 0
            )
            min_early_stop_step = min(steps_ep, total_steps // 2)
        else:
            ft_eval_every = max(500, total_steps // 6) if steps_ep > 1500 else 0
            min_early_stop_step = (
                int(0.65 * total_steps)
                if ft_eval_every > 0
                else max(steps_ep, int(0.65 * total_steps))
            )
        warmup = max(1, int(0.10 * total_steps))
        base_lrs = [float(pg["lr"]) for pg in opt.param_groups]

        best_tu_nll = warm_tu_nll
        best_temp = warm_temp
        best_preds_tu = warm_preds_tu.copy()
        best_state = {k: v.detach().cpu().clone() for k, v in clf.state_dict().items()}
        best_ep = 0.0
        no_imp = 0
        gstep = 0
        stop_early = False
        ft_dir = od / "ft"
        ft_logs: list[dict[str, Any]] = []
        ft_progress_path = ft_dir / "progress.jsonl"
        _reset_progress_jsonl(ft_progress_path)
        print(
            f"[FT_START {cohort.name}] warm_tu_nll={_fmt_metric(warm_tu_nll, 4)} "
            f"epochs={n_epochs} total_steps={total_steps} min_bp={min_bp} "
            f"eval_every={ft_eval_every} min_es_step={min_early_stop_step} "
            f"patience={spec.patience}",
            flush=True,
        )
        ft_tr_loss_sum = 0.0
        ft_tr_n = 0

        ft_loader_persist = DataLoader(
            ds["train"],
            batch_sampler=tr_sampler,
            num_workers=spec.num_workers,
            pin_memory=(dev.type == "cuda"),
            collate_fn=ft_collate,
            persistent_workers=(spec.num_workers > 0),
            prefetch_factor=4 if spec.num_workers > 0 else None,
        )

        for ep in range(1, n_epochs + 1):
            tr_sampler.set_epoch(ep)
            ep_opt_total = _count_opt_steps_per_epoch(tr_sampler._batches, min_bp)
            if ft_eval_every == 0:
                if spec.evals_per_epoch > 0:
                    k_ev = int(spec.evals_per_epoch)
                    eval_pts = {max(1, round(k * ep_opt_total / k_ev)) for k in range(1, k_ev + 1)}
                elif ep_opt_total >= 300:
                    eval_pts = {max(1, ep_opt_total // 2), ep_opt_total}
                else:
                    eval_pts = {ep_opt_total}
            else:
                eval_pts = set()

            tr_loader = ft_loader_persist
            n_micro = len(tr_loader)
            clf.train()
            opt.zero_grad(set_to_none=True)
            acc_patients = 0
            ep_opt_step = 0

            for b_idx, batch in enumerate(tr_loader, start=1):
                bg = batch.to(dev)
                n_b = int(bg.row_indices.numel())
                logits = clf.forward_logits(bg, frozen_backbone=False)

                if min_bp > 0:
                    loss_sum = train_loss(logits, bg.row_indices, reduction="sum")
                    if not bool(torch.isfinite(loss_sum).item()):
                        raise TrainingError(f"Non-finite fine-tune loss at step={gstep + 1}")
                    ft_tr_loss_sum += float(loss_sum.detach().item())
                    ft_tr_n += n_b
                    (loss_sum / float(min_bp)).backward()
                    acc_patients += n_b
                    if acc_patients < min_bp and b_idx < n_micro:
                        continue
                    scale = float(min_bp) / float(max(1, acc_patients))
                    if abs(scale - 1.0) > 1e-6:
                        for p in clf.parameters():
                            if p.grad is not None:
                                p.grad.mul_(scale)
                    acc_patients = 0
                else:
                    loss = train_loss(logits, bg.row_indices, reduction="mean")
                    if not bool(torch.isfinite(loss).item()):
                        raise TrainingError(f"Non-finite fine-tune loss at step={gstep + 1}")
                    ft_tr_loss_sum += float(loss.detach().item()) * n_b
                    ft_tr_n += n_b
                    loss.backward()

                mult = (
                    (gstep + 1) / warmup
                    if gstep < warmup
                    else 0.05
                    + 0.95
                    * 0.5
                    * (
                        1.0
                        + math.cos(
                            math.pi * min(1.0, (gstep - warmup) / max(1, total_steps - warmup))
                        )
                    )
                )
                for pg, blr in zip(opt.param_groups, base_lrs, strict=True):
                    pg["lr"] = blr * mult

                gn = torch.nn.utils.clip_grad_norm_(clf.parameters(), 1.0)
                if not bool(torch.isfinite(gn).item()):
                    opt.zero_grad(set_to_none=True)
                    raise TrainingError(f"Non-finite fine-tune grad_norm at step={gstep + 1}")
                opt.step()
                if l2_sp_groups:
                    with torch.no_grad():
                        for pg, ps, p0s, sp_coeff in l2_sp_groups:
                            step_sp = min(0.5, float(pg["lr"]) * sp_coeff)
                            if step_sp > 0.0:
                                torch._foreach_lerp_(ps, p0s, step_sp)
                opt.zero_grad(set_to_none=True)
                gstep += 1
                ep_opt_step += 1

                if use_ema and ema_shadow is not None:
                    sd_cur_ema = clf.state_dict()
                    ema_vals = [ema_shadow[k] for k in ema_shadow]
                    cur_vals = [sd_cur_ema[k].detach() for k in ema_shadow]
                    if spec.post_warmup_ema and gstep <= warmup:
                        with torch.no_grad():
                            torch._foreach_copy_(ema_vals, cur_vals)
                    else:
                        ema_step = (gstep - warmup) if spec.post_warmup_ema else gstep
                        d_eff = min(spec.ema_decay, (1.0 + ema_step) / (10.0 + ema_step))
                        with torch.no_grad():
                            torch._foreach_lerp_(ema_vals, cur_vals, 1.0 - d_eff)

                is_final_ft_step = ep == n_epochs and ep_opt_step == ep_opt_total
                do_eval = (
                    ft_eval_every > 0
                    and (gstep % ft_eval_every == 0 or gstep >= total_steps or is_final_ft_step)
                ) or (
                    ft_eval_every == 0
                    and (ep_opt_step in eval_pts or gstep >= total_steps or is_final_ft_step)
                )
                if do_eval:
                    ep_frac = round((ep - 1) + ep_opt_step / max(1, ep_opt_total), 2)
                    tr_nll = (ft_tr_loss_sum / ft_tr_n) if ft_tr_n > 0 else float("nan")
                    ft_tr_loss_sum = 0.0
                    ft_tr_n = 0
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
                    preds_tu_raw = predict_all(
                        clf,
                        ds["tuning"],
                        pack_tokens=eval_pack,
                        device=dev,
                        num_workers=spec.num_workers,
                        cached_batches=tu_batches_cache,
                    )
                    tu_nll, tu_temp, preds_tu_sel, tu_log = eval_tuning_nll(preds_tu_raw)
                    if not math.isfinite(tu_nll):
                        raise TrainingError(
                            f"Non-finite tuning NLL ({tu_nll}) during fine-tuning at step={gstep}"
                        )
                    improved = tu_nll < best_tu_nll - 1e-5
                    if improved:
                        best_tu_nll = tu_nll
                        best_temp = tu_temp
                        best_preds_tu = preds_tu_sel
                        best_ep = ep_frac
                        no_imp = 0
                        best_state = {
                            k: v.detach().cpu().clone() for k, v in clf.state_dict().items()
                        }
                    else:
                        if gstep >= warmup:
                            no_imp += 1
                    ft_row: dict[str, Any] = {
                        "stage": "ft",
                        "cohort": cohort.name,
                        "epoch": ep_frac,
                        "step": gstep,
                        "total_steps": total_steps,
                        "train_nll": round(tr_nll, 6) if math.isfinite(tr_nll) else None,
                        **tu_log,
                        "best_tuning_nll": round(float(best_tu_nll), 6),
                        "is_best": bool(improved),
                        "no_improve": int(no_imp),
                        "patience": int(spec.patience),
                        "elapsed_s": round(time.perf_counter() - tf0, 2),
                    }
                    ft_logs.append(ft_row)
                    _append_progress_jsonl(ft_progress_path, ft_row)
                    print(
                        _format_eval_progress_line("FT_EVAL", cohort.name, ft_row),
                        flush=True,
                    )
                    if live_backup is not None:
                        with torch.no_grad():
                            sd_cur = clf.state_dict()
                            for k, v_live in live_backup.items():
                                sd_cur[k].copy_(v_live)
                    clf.train()
                    if gstep >= total_steps or (
                        spec.patience > 0
                        and gstep >= min_early_stop_step
                        and no_imp >= spec.patience
                    ):
                        stop_early = True
                        break
            if stop_early:
                break

        clf.load_state_dict(best_state, strict=True)
        if spec.save_ft_checkpoint:
            save_checkpoint(
                clf.model,
                ft_dir / "backbone",
                surv_spec=surv_spec,
                vocab_df=ckpt_vocab,
                extra_meta={"best_epoch": best_ep, "steps_run": gstep, "cohort": cohort.name},
            )
            save_adapter_state(
                clf.probe_head_modules(),
                ft_dir,
                meta={**cache_fingerprint, "best_epoch": best_ep, "steps_run": gstep},
            )
        preds_ho_ft = predict_all(
            clf, ds["held_out"], pack_tokens=eval_pack, device=dev, num_workers=spec.num_workers
        )
        if spec.task_type == "binary" and spec.calibrated_early_stop:
            preds_ho_ft = apply_temperature_probs(preds_ho_ft, best_temp)
        extra_ft = {
            "readout": readout_kind,
            "best_epoch": best_ep,
            "steps_run": gstep,
            "l2_sp": float(spec.l2_sp),
            "ema_decay": float(spec.ema_decay),
            "post_warmup_ema": bool(spec.post_warmup_ema),
            "min_batch_patients": min_bp,
            "calibrated_early_stop": bool(spec.calibrated_early_stop),
            "temp_cal": float(best_temp),
            "cause1_weight": float(cause1_weight),
            "epoch_logs": ft_logs,
            "seconds": round(time.perf_counter() - tf0, 2),
        }
        if spec.task_type == "binary":
            results["ft"] = evaluate_and_save_binary(
                out_dir=ft_dir,
                tu_cohort=cohort["tuning"],
                p_tu=best_preds_tu,
                ho_cohort=cohort["held_out"],
                p_ho=preds_ho_ft,
                extra=extra_ft,
                reference_preds=reference_preds,
            )
        else:
            assert surv_edges is not None
            results["ft"] = evaluate_and_save_competing_risk(
                out_dir=ft_dir,
                tu_cohort=cohort["tuning"],
                lh_tu=best_preds_tu,
                ho_cohort=cohort["held_out"],
                lh_ho=preds_ho_ft,
                edges=surv_edges,
                horizons=spec.horizons_days,
                apply_recalibration=spec.recalibrate_baseline_hazard,
                extra=extra_ft,
            )

    return results
