"""Plain PyTorch torchrun DDP lifecycle and collective helpers (zero framework lock-in)."""

from __future__ import annotations

import inspect
import os
from dataclasses import dataclass

import torch
import torch.distributed as dist

from apollo.core.errors import SpecError


@dataclass(frozen=True, slots=True)
class DistContext:
    """Process-group state for single-GPU, CPU, or multi-GPU torchrun DDP execution."""

    rank: int
    world_size: int
    local_rank: int
    device: torch.device
    distributed: bool

    @property
    def is_main(self) -> bool:
        """Return True on rank 0 (or non-distributed execution)."""
        return self.rank == 0


def init_distributed(*, prefer_cuda: bool = True) -> DistContext:
    """Initialize DDP automatically when launched via ``torchrun``, else single-device."""
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))

    use_cuda = bool(prefer_cuda and torch.cuda.is_available())
    if world_size > 1:
        if "MASTER_ADDR" not in os.environ:
            raise SpecError(
                "WORLD_SIZE > 1 requires MASTER_ADDR (launch via torchrun --standalone or set "
                "MASTER_ADDR=127.0.0.1; under Docker --network none, pass --hostname localhost)."
            )
        backend = "nccl" if use_cuda else "gloo"
        if use_cuda:
            torch.cuda.set_device(local_rank)
            device = torch.device(f"cuda:{local_rank}")
        else:
            device = torch.device("cpu")
        if not dist.is_initialized():
            sig = inspect.signature(dist.init_process_group)
            if use_cuda and "device_id" in sig.parameters:
                dist.init_process_group(backend=backend, device_id=device)
            else:
                dist.init_process_group(backend=backend)
        return DistContext(
            rank=rank,
            world_size=world_size,
            local_rank=local_rank,
            device=device,
            distributed=True,
        )

    device = torch.device("cuda" if use_cuda else "cpu")
    return DistContext(
        rank=0,
        world_size=1,
        local_rank=0,
        device=device,
        distributed=False,
    )


def cleanup_distributed(ctx: DistContext) -> None:
    """Destroy process group cleanly when running under DDP."""
    if ctx.distributed and dist.is_initialized():
        dist.destroy_process_group()


def barrier(ctx: DistContext) -> None:
    """Synchronize all DDP ranks."""
    if ctx.distributed and dist.is_initialized():
        dist.barrier()


def all_reduce_scalar(value: float, ctx: DistContext, *, average: bool = True) -> float:
    """Reduce a Python scalar across all DDP ranks."""
    if not ctx.distributed or not dist.is_initialized():
        return float(value)
    t = torch.tensor([float(value)], device=ctx.device, dtype=torch.float64)
    dist.all_reduce(t, op=dist.ReduceOp.SUM)
    out = float(t.item())
    return out / float(ctx.world_size) if average else out
