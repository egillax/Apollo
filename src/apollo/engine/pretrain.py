"""Single-GPU and torchrun DDP pretraining engine for Apollo v2."""

from __future__ import annotations

import functools
import json
import math
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.distributed as dist
from numpy.typing import NDArray
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader

from apollo.core.errors import DataError, TrainingError
from apollo.core.specs import ModelSpec, PretrainSpec, SplitName
from apollo.data.store import SurvivalTargetSpec, TimelineStore, build_survival_target_spec
from apollo.engine.ddp import (
    DistContext,
    all_reduce_scalar,
    barrier,
    cleanup_distributed,
    init_distributed,
)
from apollo.modeling.io import save_checkpoint
from apollo.modeling.model import ApolloFoundationModel
from apollo.modeling.objectives.causal_lm import CausalLMFoundationModel
from apollo.modeling.objectives.motor import MotorFoundationModel
from apollo.modeling.objectives.unified_gen_surv import ApolloQuerySurvHead
from apollo.modeling.packing import PackedBatchSampler, collate_packed
from apollo.modeling.registry import FoundationModel, build_model
from apollo.modeling.views import (
    ClmbrPretrainDataset,
    ContinuousPretrainDataset,
    MotorPretrainDataset,
    build_pretrain_dataset,
    estimate_motor_time_bins,
    estimate_null_survival_stats,
    estimate_tail_survival_stats,
)
from apollo.modeling.views.every_query import EveryQueryPretrainDataset


def _json_safe(obj: Any) -> Any:  # noqa: ANN401
    """Replace non-finite floats with None so emitted JSON/JSONL strictly conforms to RFC 8259."""
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {k: _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_json_safe(x) for x in obj]
    return obj


def _all_params_cuda(groups: list[dict[str, Any]]) -> bool:
    params = [p for g in groups for p in g["params"]]
    return bool(params) and all(p.is_cuda for p in params)


def _count_non_embedding_params(model: torch.nn.Module) -> int:
    """Count parameters excluding vocabulary lookup embedding tables (for fair model comparison)."""
    tot = 0
    seen: set[int] = set()
    for name, p in model.named_parameters():
        if id(p) in seen:
            continue
        seen.add(id(p))
        if (
            "code_emb" in name
            or "tail_emb" in name
            or "tail_scale" in name
            or "num_decile" in name
            or "lm_head" in name
        ):
            continue
        tot += int(p.numel())
    return tot


def _build_adamw(
    model: torch.nn.Module, *, lr: float, weight_decay: float, beta2: float = 0.95
) -> torch.optim.AdamW:
    dec, nodec = [], []
    seen: set[int] = set()
    for name, p in model.named_parameters():
        if not p.requires_grad or id(p) in seen:
            continue
        seen.add(id(p))
        is_embedding_table = (
            "code_emb" in name
            or "tail_emb" in name
            or "tail_scale" in name
            or "num_decile" in name
        )
        is_bias = name.endswith(".bias") or name.endswith("_bias") or name == "bias"
        is_scale = "x0_res_scale" in name or "x0_in_scale" in name
        if (
            p.ndim >= 2
            and not is_embedding_table
            and not is_bias
            and not is_scale
            and weight_decay > 0.0
        ):
            dec.append(p)
        else:
            nodec.append(p)
    groups = [
        {"params": dec, "lr": lr, "weight_decay": weight_decay},
        {"params": nodec, "lr": lr, "weight_decay": 0.0},
    ]
    return torch.optim.AdamW(
        groups, betas=(0.9, float(beta2)), eps=1e-8, fused=_all_params_cuda(groups)
    )


def _find_non_finite_grad_names(model: torch.nn.Module, *, limit: int = 6) -> list[str]:
    """Identify offending parameters with non-finite grads BEFORE clip_grad_norm_ mutates them."""
    bad: list[str] = []
    for name, p in model.named_parameters():
        if p.grad is not None and not bool(torch.isfinite(p.grad).all().item()):
            bad.append(name)
            if len(bad) >= limit:
                break
    return bad


@torch.no_grad()
def _evaluate_val(
    model: FoundationModel,
    val_loader: DataLoader[Any],
    *,
    ctx: DistContext,
    surv_weight: float,
    max_batches: int,
) -> dict[str, float]:
    model.eval()
    sums = {
        "loss_total": 0.0,
        "loss_code": 0.0,
        "loss_val": 0.0,
        "loss_dt": 0.0,
        "loss_surv": 0.0,
        "loss_surv_core": 0.0,
        "loss_surv_tail": 0.0,
    }
    n_tok = 0.0
    n_anc = 0.0
    is_motor_val = model.spec.recipe_name == "motor"
    for b_i, batch in enumerate(val_loader):
        if b_i >= max_batches:
            break
        bg = batch.to(ctx.device)
        with torch.amp.autocast(
            device_type=ctx.device.type, dtype=torch.bfloat16, enabled=(ctx.device.type == "cuda")
        ):
            _, m = model.pretrain_loss(bg, surv_weight=surv_weight)
        nt = float(m["n_tok"])
        na = float(m.get("n_surv_anc", 0.0))
        if nt <= 0.0 and na <= 0.0:
            continue
        if is_motor_val:
            # Weight pure-survival MOTOR validation loss strictly by survival anchor count S
            # (matching FEMR scripts.py:368-369; 0-anchor batches do not dilute val_loss_surv).
            if na > 0.0:
                sums["loss_total"] += float(m["loss_total"]) * na
                sums["loss_surv"] += float(m["loss_surv"]) * na
                n_anc += na
            n_tok += nt
        else:
            if nt <= 0.0:
                continue
            for k in sums:
                sums[k] += float(m.get(k, 0.0)) * nt
            n_tok += nt

    tot_tok = all_reduce_scalar(n_tok, ctx, average=False)
    tot_anc = all_reduce_scalar(n_anc, ctx, average=False)
    if is_motor_val:
        if tot_anc <= 0.0:
            out = {f"val_{k}": float("nan") for k in sums}
            out["val_ppl_code"] = float("nan")
            model.train()
            return out
        val_s = all_reduce_scalar(sums["loss_surv"], ctx, average=False) / tot_anc
        out = {
            "val_loss_total": val_s,
            "val_loss_code": 0.0,
            "val_loss_val": 0.0,
            "val_loss_dt": 0.0,
            "val_loss_surv": val_s,
            "val_ppl_code": float("nan"),
        }
        model.train()
        return out
    if tot_tok <= 0.0:
        out = {f"val_{k}": float("nan") for k in sums}
        out["val_ppl_code"] = float("nan")
        model.train()
        return out
    out = {f"val_{k}": all_reduce_scalar(v, ctx, average=False) / tot_tok for k, v in sums.items()}
    vlc = out["val_loss_code"]
    if not math.isfinite(vlc):
        out["val_ppl_code"] = float("nan")
    elif model.spec.recipe_name in ("motor", "every_query") and vlc == 0.0:
        out["val_ppl_code"] = float("nan")
    else:
        out["val_ppl_code"] = math.exp(min(20.0, vlc))
    model.train()
    return out


def run_pretrain(
    stores: dict[SplitName, TimelineStore],
    model_spec: ModelSpec,
    pretrain_spec: PretrainSpec,
    out_dir: Path | str,
    *,
    ctx: DistContext | None = None,
) -> Path:
    """Run FP32-master / bf16-autocast pretraining (single-device or torchrun DDP).

    Saves ``best/`` and ``last/`` checkpoints via zero-pickle ``safetensors`` + JSON.
    Returns the path to the best checkpoint directory.
    """
    if "train" not in stores:
        raise DataError("run_pretrain requires a 'train' split in stores")

    owns_ctx = ctx is None
    dctx = init_distributed() if ctx is None else ctx
    try:
        torch.set_float32_matmul_precision("high")
        torch.manual_seed(pretrain_spec.seed + dctx.rank)
        np.random.seed(pretrain_spec.seed + dctx.rank)

        od = Path(out_dir)
        if dctx.is_main:
            od.mkdir(parents=True, exist_ok=True)
        barrier(dctx)

        tr_store = stores["train"]
        val_split_name = "tuning" if "tuning" in stores else "train_fallback"
        val_store = stores.get("tuning", tr_store)
        if val_split_name == "train_fallback" and dctx.is_main:
            print(
                "[pretrain WARN] 'tuning' split missing; using 'train' split for validation",
                flush=True,
            )

        eff_compile = (
            model_spec.compile_flex
            if pretrain_spec.compile_flex is None
            else bool(pretrain_spec.compile_flex)
        )
        eff_tempered = (
            model_spec.surv_tempered
            if pretrain_spec.surv_tempered is None
            else bool(pretrain_spec.surv_tempered)
        )
        eff_vocab = (
            model_spec.vocab_size
            if model_spec.vocab_size >= tr_store.vocab_size
            else tr_store.vocab_size
        )
        eff_base_vocab = (
            model_spec.base_vocab_size if model_spec.base_vocab_size > 0 else tr_store.vocab_size
        )
        eff_max_pos = max(model_spec.max_position_embeddings, pretrain_spec.max_seq_len)
        is_motor_recipe = model_spec.recipe_name == "motor"
        pack_tokens = max(
            pretrain_spec.pack_tokens, ((pretrain_spec.max_seq_len + 127) // 128) * 128
        )
        eff_lr = (
            float(pretrain_spec.lr)
            if pretrain_spec.lr is not None
            else (1e-4 if is_motor_recipe else 4e-4)
        )
        eff_wd = (
            float(pretrain_spec.weight_decay)
            if pretrain_spec.weight_decay is not None
            else (0.01 if is_motor_recipe else 0.1)
        )
        eff_beta2 = (
            float(pretrain_spec.adam_beta2)
            if pretrain_spec.adam_beta2 is not None
            else (0.999 if is_motor_recipe else 0.95)
        )
        eff_surv_code_targets = (
            int(pretrain_spec.surv_code_targets)
            if pretrain_spec.surv_code_targets is not None
            else (8192 if is_motor_recipe else 512)
        )
        eff_surv_max_anchors = (
            int(pretrain_spec.surv_max_anchors_pack)
            if pretrain_spec.surv_max_anchors_pack is not None
            else (max(4096, pack_tokens // 4) if is_motor_recipe else 1536)
        )

        # Compute survival target spec & null stats once on rank 0, then broadcast across DDP ranks
        surv_spec: SurvivalTargetSpec | None = None
        null_stats: dict[str, Any] | None = None
        tail_stats: dict[str, Any] | None = None
        if model_spec.use_survival_head:
            is_motor = is_motor_recipe
            n_lab = 0 if is_motor else pretrain_spec.surv_lab_targets
            use_v3_surv = (not is_motor) and bool(model_spec.use_obj_num_v3)
            use_q_surv = (not is_motor) and bool(model_spec.use_query_surv)
            rollup_ont = (
                bool(model_spec.motor_hierarchical)
                if is_motor
                else bool(model_spec.surv_rollup_ontology)
            )
            if is_motor and rollup_ont and not tr_store.has_ontology and dctx.is_main:
                print(
                    "[pretrain WARN] MOTOR hierarchical mode enabled, but store has no "
                    "ontology.npz (hierarchical embeddings and ancestor rollup are inactive).",
                    flush=True,
                )
            if dctx.is_main:
                motor_max_anc = max(256, pretrain_spec.max_seq_len // 4)
                eff_max_anc_doc = (
                    int(pretrain_spec.surv_max_anchors_per_doc)
                    if pretrain_spec.surv_max_anchors_per_doc is not None
                    else (motor_max_anc if is_motor else 32)
                )
                surv_spec = build_survival_target_spec(
                    tr_store,
                    n_code_targets=eff_surv_code_targets,
                    n_lab_targets=n_lab,
                    edges_days=model_spec.surv_edges_days,
                    max_anchors_per_doc=eff_max_anc_doc,
                    include_numeric_in_codes=False,
                    rollup_ontology=rollup_ont,
                    low_q_thresh=0.20 if use_v3_surv else 0.10,
                    high_q_thresh=0.80 if use_v3_surv else 0.90,
                    val_quintiles=bool(use_q_surv and model_spec.surv_val_quintiles),
                    sample_gap=bool(use_q_surv and model_spec.surv_sample_gap),
                    open_vocab_tail=bool(use_q_surv and model_spec.surv_open_vocab),
                    selection="femr_entropy" if is_motor else "freq",
                    include_abstract_ancestors=bool(is_motor and rollup_ont),
                    min_anchor_gap_sec=86400 if is_motor else 0,
                    min_anchor_age_sec=2 * 86400 if is_motor else 0,
                    daily_anchors=bool(is_motor),
                    exclude_numeric_targets=bool(is_motor),
                    half_open_bins=bool(is_motor),
                )
                if is_motor and model_spec.motor_data_driven_bins and surv_spec.n_targets > 0:
                    motor_edges = estimate_motor_time_bins(
                        tr_store,
                        surv_spec,
                        n_bins=model_spec.surv_n_bins,
                        max_seq_len=pretrain_spec.max_seq_len,
                        seed=pretrain_spec.seed + 53,
                        rollup_ancestors=rollup_ont,
                        dedup_same_day=True,
                    )
                    surv_spec = replace(surv_spec, edges_days=motor_edges)
                if surv_spec.n_targets > 0:
                    null_stats = estimate_null_survival_stats(
                        tr_store,
                        surv_spec,
                        max_seq_len=pretrain_spec.max_seq_len,
                        seed=pretrain_spec.seed + 101,
                        tempered=eff_tempered,
                        rollup_ancestors=rollup_ont,
                        death_weight_share=0.08 if use_v3_surv else 0.0,
                        log_haz_min=-25.0 if (use_v3_surv or is_motor) else -15.0,
                        dedup_same_day=bool(is_motor),
                        half_open_bins=bool(is_motor),
                    )
                    if use_q_surv and model_spec.surv_open_vocab:
                        tail_stats = estimate_tail_survival_stats(
                            tr_store,
                            surv_spec,
                            max_seq_len=pretrain_spec.max_seq_len,
                            seed=pretrain_spec.seed + 202,
                            log_haz_min=-25.0 if use_v3_surv else -15.0,
                        )
            if dctx.distributed:
                payload: list[Any] = [
                    surv_spec.to_meta_dict() if surv_spec is not None else None,
                    null_stats,
                    tail_stats,
                ]
                dist.broadcast_object_list(payload, src=0)
                if not dctx.is_main:
                    surv_spec = (
                        SurvivalTargetSpec.from_meta_dict(payload[0])
                        if payload[0] is not None
                        else None
                    )
                    null_stats = payload[1]
                    tail_stats = payload[2]
            eff_edges = (
                surv_spec.edges_days if surv_spec is not None else model_spec.surv_edges_days
            )
            eff_spec = replace(
                model_spec,
                vocab_size=eff_vocab,
                base_vocab_size=eff_base_vocab,
                motor_ont_vocab_size=(
                    tr_store.ontology_vocab_size if (is_motor and tr_store.has_ontology) else 0
                ),
                max_position_embeddings=eff_max_pos,
                surv_n_targets=surv_spec.n_targets if surv_spec is not None else 0,
                surv_n_bins=len(eff_edges) - 1,
                surv_edges_days=eff_edges,
                surv_tempered=eff_tempered,
                compile_flex=eff_compile,
            )
        else:
            eff_spec = replace(
                model_spec,
                vocab_size=eff_vocab,
                base_vocab_size=eff_base_vocab,
                max_position_embeddings=eff_max_pos,
                surv_tempered=eff_tempered,
                compile_flex=eff_compile,
            )

        base_model = build_model(eff_spec).to(device=dctx.device, dtype=torch.float32)
        if (
            isinstance(base_model, (ApolloFoundationModel, MotorFoundationModel))
            and base_model.surv_head is not None
            and surv_spec is not None
        ):
            base_model.surv_head.set_spec_and_null_stats(surv_spec, null_stats)
            if isinstance(base_model.surv_head, ApolloQuerySurvHead) and tail_stats is not None:
                base_model.surv_head.set_tail_stats(tail_stats)
        if (
            isinstance(base_model, MotorFoundationModel)
            and tr_store.has_ontology
            and tr_store.ontology_indptr is not None
            and tr_store.ontology_ancestors is not None
        ):
            base_model.input_emb.set_ontology(tr_store.ontology_indptr, tr_store.ontology_ancestors)

        model: torch.nn.Module = (
            DDP(base_model, device_ids=[dctx.local_rank] if dctx.device.type == "cuda" else None)
            if dctx.distributed
            else base_model
        )

        # Avoid 8x redundant compute_unique_patient_freq() scans across DDP ranks for EveryQuery
        eq_pool: NDArray[np.int64] | None = None
        if eff_spec.recipe_name == "every_query":
            if dctx.is_main:
                pf = tr_store.compute_unique_patient_freq()
                top = np.argsort(-pf)
                valid_eq = [int(c) for c in top if int(c) >= 3 and pf[c] > 0][:512]
                for did in tr_store.detect_death_ids():
                    if int(did) >= 3 and int(did) not in valid_eq:
                        valid_eq.append(int(did))
                if not valid_eq:
                    valid_eq = [3] if tr_store.vocab_size > 3 else [1]
                eq_pool = np.asarray(valid_eq, dtype=np.int64)
            if dctx.distributed:
                eq_box: list[Any] = [eq_pool.tolist() if eq_pool is not None else None]
                dist.broadcast_object_list(eq_box, src=0)
                eq_pool = np.asarray(eq_box[0], dtype=np.int64) if eq_box[0] is not None else None

        tr_ds = build_pretrain_dataset(
            eff_spec,
            tr_store,
            max_seq_len=pretrain_spec.max_seq_len,
            surv_spec=surv_spec,
            permute_same_ts=True,
            seed=pretrain_spec.seed + 17 * dctx.rank,
            eq_code_pool=eq_pool,
            delphi_poisson_no_event=True,
        )
        if eq_pool is None and isinstance(tr_ds, EveryQueryPretrainDataset):
            eq_pool = tr_ds.code_pool
        val_ds = build_pretrain_dataset(
            eff_spec,
            val_store,
            max_seq_len=pretrain_spec.max_seq_len,
            surv_spec=surv_spec,
            permute_same_ts=True,
            seed=pretrain_spec.seed + 999,
            eq_code_pool=eq_pool,
            delphi_poisson_no_event=False,
        )

        tr_sampler = PackedBatchSampler(
            tr_ds.exact_lens,
            pack_tokens=pack_tokens,
            shuffle=True,
            drop_last=False,
            seed=pretrain_spec.seed,
            rank=dctx.rank,
            world_size=dctx.world_size,
        )
        if len(tr_sampler) == 0:
            raise DataError(
                "Training dataset produced 0 packed batches (all subjects have < 2 events)"
            )
        val_sampler = PackedBatchSampler(
            val_ds.exact_lens,
            pack_tokens=pack_tokens,
            shuffle=False,
            drop_last=False,
            seed=pretrain_spec.seed,
            rank=dctx.rank,
            world_size=dctx.world_size,
        )
        collate_fn = functools.partial(
            collate_packed,
            fixed_total_len=pack_tokens,
            strict_no_drop=True,
            surv_max_anchors_pack=eff_surv_max_anchors,
            eq_max_queries_pack=eff_spec.every_query_n_queries_per_pack,
        )
        val_loader = DataLoader(
            val_ds,
            batch_sampler=val_sampler,
            num_workers=min(2, pretrain_spec.num_workers),
            pin_memory=(dctx.device.type == "cuda"),
            collate_fn=collate_fn,
        )

        opt = _build_adamw(base_model, lr=eff_lr, weight_decay=eff_wd, beta2=eff_beta2)
        est_steps = max(
            1, math.ceil(pretrain_spec.target_tokens / max(1, pack_tokens * dctx.world_size))
        )
        warm = min(pretrain_spec.warmup_steps, max(1, est_steps // 10))
        log_fp = od / "train_log.jsonl"
        best_dir = od / "best"
        last_dir = od / "last"

        tokens_seen = 0
        warm_tokens = 0
        step = 0
        epoch = 0
        nan_streak = 0
        best_val_loss = float("inf")
        best_val_metrics: dict[str, float] = {}
        saved_best_this_run = False
        t0 = time.perf_counter()

        if dctx.is_main:
            n_params = sum(p.numel() for p in base_model.parameters())
            n_non_emb = _count_non_embedding_params(base_model)
            print(
                f"[pretrain] starting {eff_spec.recipe_name}/{eff_spec.backbone} "
                f"({n_params / 1e6:.2f}M total / {n_non_emb / 1e6:.2f}M non-emb) "
                f"lr={eff_lr:.1e} wd={eff_wd:g} world_size={dctx.world_size} pack={pack_tokens} "
                f"est_steps={est_steps} target_tok={pretrain_spec.target_tokens / 1e6:.0f}M",
                flush=True,
            )

        snap_targets = sorted({int(t) for t in pretrain_spec.snapshot_tokens if int(t) > 0})
        snap_saved: set[int] = set()
        use_persist_tr = (
            isinstance(
                tr_ds, (ContinuousPretrainDataset, MotorPretrainDataset, ClmbrPretrainDataset)
            )
            and pretrain_spec.num_workers > 0
        )
        tr_prefetch = 2 if (is_motor_recipe and eff_surv_code_targets >= 4096) else 4
        tr_loader_persist: DataLoader[Any] | None = (
            DataLoader(
                tr_ds,
                batch_sampler=tr_sampler,
                num_workers=pretrain_spec.num_workers,
                pin_memory=(dctx.device.type == "cuda"),
                collate_fn=collate_fn,
                persistent_workers=True,
                prefetch_factor=tr_prefetch,
            )
            if use_persist_tr
            else None
        )
        supports_return_metrics = isinstance(
            base_model, (ApolloFoundationModel, MotorFoundationModel, CausalLMFoundationModel)
        )
        t_win = time.perf_counter()
        win_tok = 0
        win_steps = 0
        win_data_s = 0.0

        while tokens_seen < pretrain_spec.target_tokens:
            epoch += 1
            tokens_before_epoch = tokens_seen
            tr_ds.set_epoch(epoch)
            tr_sampler.set_epoch(epoch)
            tr_loader = (
                tr_loader_persist
                if tr_loader_persist is not None
                else DataLoader(
                    tr_ds,
                    batch_sampler=tr_sampler,
                    num_workers=pretrain_spec.num_workers,
                    pin_memory=(dctx.device.type == "cuda"),
                    collate_fn=collate_fn,
                )
            )
            model.train()
            t_wait0 = time.perf_counter()
            for batch in tr_loader:
                win_data_s += max(0.0, time.perf_counter() - t_wait0)
                if tokens_seen >= pretrain_spec.target_tokens:
                    break
                step += 1
                if step <= warm:
                    mult = step / max(1, warm)
                    if step == warm:
                        warm_tokens = tokens_seen
                else:
                    # Smooth post-warmup cosine decay from 1.0 down to min_lr_ratio
                    denom_tok = max(1, pretrain_spec.target_tokens - warm_tokens)
                    prog = min(1.0, max(0.0, float(tokens_seen - warm_tokens)) / float(denom_tok))
                    mult = pretrain_spec.min_lr_ratio + (1.0 - pretrain_spec.min_lr_ratio) * 0.5 * (
                        1.0 + math.cos(math.pi * prog)
                    )
                for pg in opt.param_groups:
                    pg["lr"] = eff_lr * mult

                want_log = step % pretrain_spec.log_every == 0 or step == 1
                bg = batch.to(dctx.device)
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast(
                    device_type=dctx.device.type,
                    dtype=torch.bfloat16,
                    enabled=(dctx.device.type == "cuda"),
                ):
                    if supports_return_metrics:
                        loss, m = model(
                            bg, surv_weight=pretrain_spec.surv_weight, return_metrics=want_log
                        )
                    else:
                        loss, m = model(bg, surv_weight=pretrain_spec.surv_weight)
                # Avoid a mid-pipeline host-device CUDA sync between forward and backward on
                # steady-state single-GPU steps; clip_grad_norm_ below catches any non-finite
                # forward/backward cleanly before opt.step(). Keep explicit pre-backward check
                # under DDP (to avoid hanging reducers) and during initial warmup steps.
                if dctx.distributed or step <= 5:
                    any_bad = all_reduce_scalar(
                        0.0 if bool(torch.isfinite(loss).item()) else 1.0, dctx, average=False
                    )
                    if any_bad > 0.0:
                        # Free dead forward activations before flushing DDP reducer with finite zeros
                        del loss
                        if dctx.distributed:
                            zero_sync = (
                                sum(
                                    (p.sum() for p in base_model.parameters() if p.requires_grad),
                                    torch.zeros((), device=dctx.device),
                                )
                                * 0.0
                            )
                            zero_sync.backward()
                            opt.zero_grad(set_to_none=True)
                        nan_streak += 1
                        if dctx.is_main:
                            print(
                                f"[pretrain WARN] non-finite loss at step={step} "
                                f"(streak={nan_streak}/3)",
                                flush=True,
                            )
                        if nan_streak >= 3:
                            raise TrainingError(
                                f"Pretraining diverged to non-finite loss at step={step}"
                            )
                        continue

                loss.backward()
                # Single-sync non-finite guard via fused clip_grad_norm_ (avoids per-param sync)
                grad_norm = torch.nn.utils.clip_grad_norm_(
                    base_model.parameters(), pretrain_spec.grad_clip
                )
                grad_ok = bool(torch.isfinite(grad_norm).item())
                any_bad_grad = all_reduce_scalar(
                    0.0 if grad_ok else 1.0,
                    dctx,
                    average=False,
                )
                if any_bad_grad > 0.0:
                    bad_names = _find_non_finite_grad_names(base_model) if not grad_ok else []
                    nan_streak += 1
                    if dctx.is_main:
                        print(
                            f"[pretrain WARN] non-finite grad_norm at step={step} "
                            f"(streak={nan_streak}/3, bad={bad_names}); skipping opt.step()",
                            flush=True,
                        )
                    opt.zero_grad(set_to_none=True)
                    if nan_streak >= 3:
                        raise TrainingError(
                            f"Pretraining produced non-finite gradients for 3 consecutive steps "
                            f"at step={step}"
                        )
                    continue

                nan_streak = 0
                opt.step()

                step_tok = int(all_reduce_scalar(float(m["n_tok"]), dctx, average=False))
                tokens_seen += step_tok
                win_tok += step_tok
                win_steps += 1

                if want_log:
                    mean_loss_tot = all_reduce_scalar(float(m["loss_total"]), dctx, average=True)
                    now_t = time.perf_counter()
                    if dctx.is_main:
                        win_elapsed = max(1e-3, now_t - t_win)
                        cum_elapsed = max(1e-3, now_t - t0)
                        tps = round(win_tok / win_elapsed, 1)
                        cum_tps = round(tokens_seen / cum_elapsed, 1)
                        ms_step = round(1000.0 * win_elapsed / max(1, win_steps), 1)
                        data_ms = round(1000.0 * win_data_s / max(1, win_steps), 1)
                        rem_tok = max(0, pretrain_spec.target_tokens - tokens_seen)
                        eta_s = (rem_tok / tps) if tps > 0.0 else float("inf")
                        if not math.isfinite(eta_s) or step == 1:
                            eta_str = "--"
                        elif eta_s >= 3600.0:
                            eta_str = f"{int(eta_s // 3600)}h{int((eta_s % 3600) // 60):02d}m"
                        else:
                            eta_str = f"{int(eta_s // 60)}m{int(eta_s % 60):02d}s"
                        rec = {
                            "type": "train",
                            "step": step,
                            "tokens_seen": tokens_seen,
                            "tok_per_s": tps,
                            "cum_tok_per_s": cum_tps,
                            "ms_per_step": ms_step,
                            "data_wait_ms": data_ms,
                            "eta_s": (round(eta_s, 1) if math.isfinite(eta_s) else None),
                            **{k: round(float(v), 5) for k, v in m.items()},
                            "loss_total": round(mean_loss_tot, 5),
                        }
                        with log_fp.open("a") as fh:
                            fh.write(json.dumps(_json_safe(rec), allow_nan=False) + "\n")
                        surv_detail = (
                            f" (core={rec['loss_surv_core']:.4f} tail={rec['loss_surv_tail']:.4f})"
                            if "loss_surv_core" in rec and "loss_surv_tail" in rec
                            else ""
                        )
                        print(
                            f"[pretrain] step={step}/{est_steps} tok={tokens_seen / 1e6:.1f}M "
                            f"({tps / 1e3:.1f}k tok/s | {ms_step:.0f}ms/st | "
                            f"data_wait={data_ms:.0f}ms | eta={eta_str}) "
                            f"loss={rec['loss_total']:.4f} "
                            f"code={rec['loss_code']:.4f} val={rec['loss_val']:.4f} "
                            f"dt={rec['loss_dt']:.4f} surv={rec['loss_surv']:.4f}{surv_detail}",
                            flush=True,
                        )
                    t_win = time.perf_counter()
                    win_tok = 0
                    win_steps = 0
                    win_data_s = 0.0

                for st_tok in snap_targets:
                    if st_tok not in snap_saved and tokens_seen >= st_tok:
                        snap_saved.add(st_tok)
                        if dctx.is_main:
                            snap_lbl = (
                                f"tok_{st_tok // 1_000_000}M"
                                if st_tok >= 1_000_000
                                else f"tok_{st_tok}"
                            )
                            snap_dir = od / "snapshots" / snap_lbl
                            save_checkpoint(
                                base_model,
                                snap_dir,
                                surv_spec=surv_spec,
                                vocab_df=tr_store.vocab_df,
                                numeric_stats_df=tr_store.numeric_stats_df,
                                metrics=_json_safe(best_val_metrics),
                                extra_meta={"step": step, "tokens_seen": tokens_seen},
                            )
                            print(
                                f"[pretrain SNAPSHOT] saved {snap_dir} at step={step} "
                                f"tok={tokens_seen / 1e6:.1f}M",
                                flush=True,
                            )
                        barrier(dctx)
                        t_win = time.perf_counter()
                        win_tok = 0
                        win_steps = 0
                        win_data_s = 0.0

                if (
                    step % pretrain_spec.eval_every == 0
                    or tokens_seen >= pretrain_spec.target_tokens
                ):
                    vm = _evaluate_val(
                        base_model,
                        val_loader,
                        ctx=dctx,
                        surv_weight=pretrain_spec.surv_weight,
                        max_batches=pretrain_spec.val_batches,
                    )
                    if dctx.is_main:
                        with log_fp.open("a") as fh:
                            fh.write(
                                json.dumps(
                                    _json_safe(
                                        {
                                            "type": "val",
                                            "step": step,
                                            "tokens_seen": tokens_seen,
                                            **vm,
                                        }
                                    ),
                                    allow_nan=False,
                                )
                                + "\n"
                            )
                        ppl_s = (
                            f"{vm['val_ppl_code']:.2f}"
                            if math.isfinite(vm["val_ppl_code"])
                            else "n/a"
                        )
                        val_surv_detail = (
                            f" (core={vm['val_loss_surv_core']:.4f}"
                            f" tail={vm['val_loss_surv_tail']:.4f})"
                            if (
                                "val_loss_surv_core" in vm
                                and "val_loss_surv_tail" in vm
                                and (
                                    vm["val_loss_surv_core"] > 0.0
                                    or vm["val_loss_surv_tail"] > 0.0
                                )
                            )
                            else ""
                        )
                        print(
                            f"[val] step={step} tok={tokens_seen / 1e6:.1f}M "
                            f"val_loss={vm['val_loss_total']:.4f} "
                            f"ppl={ppl_s} "
                            f"val_surv={vm['val_loss_surv']:.4f}{val_surv_detail}",
                            flush=True,
                        )
                        if (
                            math.isfinite(vm["val_loss_total"])
                            and vm["val_loss_total"] < best_val_loss
                        ):
                            best_val_loss = vm["val_loss_total"]
                            best_val_metrics = vm
                            saved_best_this_run = True
                            save_checkpoint(
                                base_model,
                                best_dir,
                                surv_spec=surv_spec,
                                vocab_df=tr_store.vocab_df,
                                numeric_stats_df=tr_store.numeric_stats_df,
                                metrics=_json_safe(vm),
                                extra_meta={"step": step, "tokens_seen": tokens_seen},
                            )
                    barrier(dctx)
                    t_win = time.perf_counter()
                    win_tok = 0
                    win_steps = 0
                    win_data_s = 0.0
                t_wait0 = time.perf_counter()

            if tokens_seen == tokens_before_epoch:
                raise DataError(
                    f"Pretraining epoch {epoch} processed 0 valid tokens; "
                    "aborting to avoid infinite loop"
                )

        if dctx.is_main:
            if not saved_best_this_run:
                save_checkpoint(
                    base_model,
                    best_dir,
                    surv_spec=surv_spec,
                    vocab_df=tr_store.vocab_df,
                    numeric_stats_df=tr_store.numeric_stats_df,
                    metrics=_json_safe(best_val_metrics),
                    extra_meta={"step": step, "tokens_seen": tokens_seen},
                )
            save_checkpoint(
                base_model,
                last_dir,
                surv_spec=surv_spec,
                vocab_df=tr_store.vocab_df,
                numeric_stats_df=tr_store.numeric_stats_df,
                metrics=_json_safe(best_val_metrics),
                extra_meta={"step": step, "tokens_seen": tokens_seen},
            )
            elapsed = max(1e-3, time.perf_counter() - t0)
            peak_gb = (
                float(torch.cuda.max_memory_allocated(dctx.device)) / 1e9
                if dctx.device.type == "cuda"
                else 0.0
            )
            summary = _json_safe(
                {
                    "total_params": int(sum(p.numel() for p in base_model.parameters())),
                    "non_embedding_params": int(_count_non_embedding_params(base_model)),
                    "effective_lr": eff_lr,
                    "effective_weight_decay": eff_wd,
                    "effective_adam_beta2": eff_beta2,
                    "effective_surv_code_targets": eff_surv_code_targets,
                    "effective_surv_max_anchors_pack": eff_surv_max_anchors,
                    "steps": step,
                    "tokens_seen": tokens_seen,
                    "seconds": round(elapsed, 2),
                    "mean_tok_per_s": round(tokens_seen / elapsed, 1),
                    "peak_vram_gb": round(peak_gb, 3),
                    "val_split": val_split_name,
                    "best_val": best_val_metrics,
                    "model_spec": eff_spec.to_dict(),
                    "pretrain_spec": pretrain_spec.to_dict(),
                }
            )
            sum_fp = od / "summary.json"
            sum_tmp = od / "summary.json.tmp"
            sum_tmp.write_text(json.dumps(summary, indent=2, sort_keys=True, allow_nan=False))
            sum_tmp.replace(sum_fp)
        barrier(dctx)
        return best_dir
    finally:
        if owns_ctx:
            cleanup_distributed(dctx)
