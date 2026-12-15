"""Shared numerical, memory-efficient CE, DDP zero-touch, and padding helpers for objectives."""

from __future__ import annotations

import math
from collections.abc import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from apollo.core.errors import SpecError


def zero_params_touch(ref: torch.Tensor, *modules: nn.Module | nn.Parameter | None) -> torch.Tensor:
    """Return a zero-valued tensor connected to all trainable parameters in ``modules``.

    Ensures DDP (``find_unused_parameters=False``) never crashes when a microbatch skips a
    conditional head (for example 0 numeric labs or 0 survival/query anchors in a pack).
    """
    acc = ref.sum() * 0.0
    for mod in modules:
        if mod is None:
            continue
        if isinstance(mod, nn.Parameter):
            if mod.requires_grad:
                acc = acc + mod.sum() * 0.0
            continue
        for p in mod.parameters():
            if p.requires_grad:
                acc = acc + p.sum() * 0.0
    return acc


def _linear_ce_chunk(
    h_chunk: torch.Tensor,
    tgt_chunk: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
    tok_weights: torch.Tensor | None = None,
    mask_special_ids: int = 0,
) -> torch.Tensor:
    w_in = h_chunk if torch.is_autocast_enabled(h_chunk.device.type) else h_chunk.to(weight.dtype)
    logits = F.linear(w_in, weight).float()
    if bias is not None:
        logits = logits + bias.float().unsqueeze(0)
    if mask_special_ids > 0 and mask_special_ids < int(logits.shape[-1]):
        neg_inf = logits.new_full((logits.shape[0], mask_special_ids), -float("inf"))
        logits = torch.cat([neg_inf, logits[:, mask_special_ids:]], dim=-1)
    if tok_weights is not None:
        ce = F.cross_entropy(logits, tgt_chunk, reduction="none")
        return (ce * tok_weights.float()).sum()
    return F.cross_entropy(logits, tgt_chunk, reduction="sum")


def chunked_lm_cross_entropy_sum(
    lm_head: nn.Linear,
    h_sel: torch.Tensor,
    targets: torch.Tensor,
    *,
    chunk_size: int = 4096,
    bias: torch.Tensor | None = None,
    weights: torch.Tensor | None = None,
    mask_special_ids: int = 0,
) -> torch.Tensor:
    """Memory-efficient FP32 next-token CE sum avoiding full ``[T, V]`` logits materialization.

    Supports optional FP32 vocabulary bias (``lm_bias``), per-token weights (e.g., ``dt==0``
    downweighting), and masking reserved special-token logits ``[0:mask_special_ids]`` out of
    the softmax so ``PAD/BOS/UNK`` receive zero probability mass and zero gradient. At hospital
    vocabularies (``V = 50K-100K``) and ``T = 32768``, chunking in blocks of ``4096`` with
    activation checkpointing reduces peak logits VRAM by ~8x with bitwise-equivalent gradients.
    """
    n_tok = int(h_sel.shape[0])
    if n_tok == 0:
        acc = zero_params_touch(h_sel, lm_head)
        if bias is not None and bias.requires_grad:
            acc = acc + bias.sum() * 0.0
        return acc
    weight = lm_head.weight
    if n_tok <= chunk_size:
        return _linear_ce_chunk(h_sel, targets, weight, bias, weights, mask_special_ids)
    use_ckpt = torch.is_grad_enabled() and (
        h_sel.requires_grad or weight.requires_grad or (bias is not None and bias.requires_grad)
    )
    total = h_sel.new_zeros((), dtype=torch.float32)
    for start in range(0, n_tok, chunk_size):
        end = min(n_tok, start + chunk_size)
        h_c = h_sel[start:end]
        t_c = targets[start:end]
        w_c = None if weights is None else weights[start:end]
        if use_ckpt:
            part = checkpoint(
                _linear_ce_chunk,
                h_c,
                t_c,
                weight,
                bias,
                w_c,
                mask_special_ids,
                use_reentrant=False,
            )
            assert isinstance(part, torch.Tensor)
        else:
            part = _linear_ce_chunk(h_c, t_c, weight, bias, w_c, mask_special_ids)
        total = total + part
    return total


def pow2_pad_len(cur_len: int, *, min_pad: int = 128, max_pad: int = 8192) -> int:
    """Round ``cur_len`` up to the next power-of-2 bucket so Dynamo compile cache never thrashes."""
    p = max(128, int(min_pad))
    while p < cur_len and p < max_pad:
        p *= 2
    if p < cur_len:
        return ((cur_len + 127) // 128) * 128
    return p


def _cum_bin_exposures(t_days: torch.Tensor, edges: torch.Tensor) -> torch.Tensor:
    """Return cumulative piecewise-constant bin exposures ``[S, K]`` over ``[0, t_days]``.

    The final bin ``[edges[-2], edges[-1]]`` extends linearly past ``edges[-1]`` so horizons
    beyond the pretraining grid retain constant tail hazard without silent truncation.
    """
    t = t_days.float().clamp(min=0.0).unsqueeze(-1)  # [S, 1]
    e0 = edges[:-1].float().unsqueeze(0)  # [1, K]
    e1 = edges[1:].float().unsqueeze(0)  # [1, K]
    dt = (torch.minimum(t, e1) - e0).clamp(min=0.0)
    if edges.numel() >= 2:
        last_dt = (t[:, 0] - edges[-2].float()).clamp(min=0.0)
        dt = torch.cat([dt[:, :-1], last_dt.unsqueeze(-1)], dim=-1)
    return dt


def pe_hazards_to_risk(
    lam: torch.Tensor,
    edges: torch.Tensor,
    *,
    horizon_days: float,
    pred_gap_days: float | torch.Tensor | None = None,
    competing_death: bool = False,
    is_death_target: torch.Tensor | None = None,
    target_slots: Sequence[int] | None = None,
) -> torch.Tensor:
    """Integrate piecewise-exponential hazards over the conditional window ``(g, g + T]``.

    Integrating shifted exposures ``dt_k(g, g + T) = dt_k(g + T) - dt_k(g)`` directly is
    algebraically identical to ``(CIF(g + T) - CIF(g)) / S_tot(g)`` for competing-risk CIF and
    ``1 - exp(-(H(g + T) - H(g)))`` for net marginal risk, while avoiding ``0 / 0`` underflow
    when ``S_tot(g)`` is small.

    When ``target_slots`` is provided, sums cause-specific hazards across the deduplicated union
    ``lambda_union = sum_{m in S} lambda_m`` *inside* the competing-risk integral (avoiding
    double-counting competing death when combining multiple outcome codes), returning ``[S]``.
    Otherwise returns per-slot risks ``[S, M]``.
    """
    lam_f = lam.float()
    s_n, m_n, k_n = lam_f.shape
    dev = lam_f.device
    t_hor = float(horizon_days)
    if not math.isfinite(t_hor):
        raise SpecError(f"horizon_days must be finite, got {horizon_days!r}")

    if pred_gap_days is None:
        gap = torch.zeros(s_n, device=dev, dtype=torch.float32)
    elif isinstance(pred_gap_days, torch.Tensor):
        gap = pred_gap_days.to(device=dev, dtype=torch.float32).reshape(-1)
        if gap.numel() == 1 and s_n > 1:
            gap = gap.expand(s_n)
        if gap.numel() != s_n:
            raise SpecError(f"pred_gap_days length ({gap.numel()}) must match batch size ({s_n})")
        gap = torch.nan_to_num(gap, nan=0.0, posinf=0.0, neginf=0.0).clamp(min=0.0)
    else:
        g_val = float(pred_gap_days)
        gap = torch.full((s_n,), max(0.0, g_val) if math.isfinite(g_val) else 0.0, device=dev)

    if target_slots is not None:
        slots = sorted({int(x) for x in target_slots})
        if not slots:
            raise SpecError("target_slots must be non-empty when provided")
        if slots[0] < 0 or slots[-1] >= m_n:
            raise SpecError(f"target_slots {slots} out of bounds for n_targets={m_n}")
        if t_hor <= 0.0:
            return torch.zeros(s_n, device=dev, dtype=torch.float32)
    else:
        slots = None
        if t_hor <= 0.0:
            return torch.zeros((s_n, m_n), device=dev, dtype=torch.float32)

    dt_end = _cum_bin_exposures(gap + t_hor, edges.to(device=dev))
    dt_start = _cum_bin_exposures(gap, edges.to(device=dev))
    dt = (dt_end - dt_start).clamp(min=0.0)  # [S, K]
    assert dt.shape == (s_n, k_n)

    has_death = (
        competing_death
        and is_death_target is not None
        and bool(is_death_target.to(device=dev).any().item())
    )

    if slots is not None:
        slot_t = torch.tensor(slots, device=dev, dtype=torch.long)
        lam_cause = lam_f[:, slot_t, :].sum(dim=1)  # [S, K]
        if has_death:
            assert is_death_target is not None
            comp_mask = is_death_target.to(device=dev, dtype=torch.bool).clone()
            comp_mask[slot_t] = False
            if bool(comp_mask.any().item()):
                lam_comp = lam_f[:, comp_mask, :].sum(dim=1)  # [S, K]
                lam_tot = lam_cause + lam_comp
                x = lam_tot * dt
                cum_x = torch.cumsum(x, dim=-1) - x
                s_prev = torch.exp(-cum_x)
                safe_x = torch.where(x > 1e-6, x, torch.ones_like(x))
                factor = torch.where(
                    x > 1e-6, -torch.expm1(-x) / safe_x, 1.0 - 0.5 * x + (x * x) / 6.0
                )
                return (s_prev * lam_cause * dt * factor).sum(dim=-1).clamp(0.0, 1.0)
        cum_h = (lam_cause * dt).sum(dim=-1)
        return (-torch.expm1(-cum_h)).clamp(0.0, 1.0)

    dt_3d = dt.unsqueeze(1)  # [S, 1, K]
    if has_death:
        assert is_death_target is not None
        d_mask = is_death_target.to(device=dev, dtype=torch.bool)
        lam_death = lam_f[:, d_mask, :].sum(dim=1, keepdim=True)  # [S, 1, K]
        is_d = d_mask.view(1, -1, 1)
        lam_tot = torch.where(is_d, lam_f, lam_f + lam_death)
        x = lam_tot * dt_3d
        cum_x = torch.cumsum(x, dim=-1) - x
        s_prev = torch.exp(-cum_x)
        safe_x = torch.where(x > 1e-6, x, torch.ones_like(x))
        factor = torch.where(x > 1e-6, -torch.expm1(-x) / safe_x, 1.0 - 0.5 * x + (x * x) / 6.0)
        return (s_prev * lam_f * dt_3d * factor).sum(dim=-1).clamp(0.0, 1.0)

    cum_h = (lam_f * dt_3d).sum(dim=-1)
    return (-torch.expm1(-cum_h)).clamp(0.0, 1.0)
