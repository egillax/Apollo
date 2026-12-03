"""Differentiable PyTorch piecewise-exponential competing-risk survival loss."""

from __future__ import annotations

import torch

from apollo.core.specs import LOG_HAZ_MAX, LOG_HAZ_MIN


def pe_competing_risk_loss_torch(
    log_hazards: torch.Tensor,
    exposure: torch.Tensor,
    event_bin: torch.Tensor,
    event_cause: torch.Tensor,
    *,
    cause1_weight: float = 1.0,
    cause2_weight: float = 1.0,
    reduction: str = "mean",
) -> torch.Tensor:
    """Exact differentiable piecewise-exponential competing-risk NLL on ``[B, 2, K]``.

    Args:
        log_hazards: Predicted daily log-hazards of shape ``[B, 2, K]`` (Cause 1, Cause 2).
        exposure: Person-day exposures of shape ``[B, K]``.
        event_bin: Interval index ``0..K-1`` (``-1`` if censored) of shape ``[B]``.
        event_cause: Cause indicator ``0`` (censored), ``1`` (outcome), or ``2`` (death).
        cause1_weight: Scalar loss weight on Cause 1.
        cause2_weight: Scalar loss weight on Cause 2.
        reduction: ``"mean"`` or ``"sum"``.

    Returns:
        Scalar loss tensor in FP32.
    """
    lh = log_hazards.float().clamp(min=LOG_HAZ_MIN, max=LOG_HAZ_MAX)
    lam = torch.exp(lh)
    exp_f = exposure.float()
    loss1 = (exp_f * lam[:, 0, :]).sum(dim=1)
    loss2 = (exp_f * lam[:, 1, :]).sum(dim=1)

    safe_bin = event_bin.clamp(min=0).unsqueeze(1)
    lh1_ev = lh[:, 0, :].gather(1, safe_bin).squeeze(1)
    lh2_ev = lh[:, 1, :].gather(1, safe_bin).squeeze(1)

    loss1 = loss1 - torch.where(event_cause == 1, lh1_ev, torch.zeros_like(lh1_ev))
    loss2 = loss2 - torch.where(event_cause == 2, lh2_ev, torch.zeros_like(lh2_ev))
    tot = cause1_weight * loss1 + cause2_weight * loss2
    if reduction == "sum":
        return tot.sum()
    return tot.mean()
