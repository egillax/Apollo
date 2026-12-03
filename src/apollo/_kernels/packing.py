"""Exact zero-drop variable-length sequence bin-packing kernel."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray


def pack_indices(
    lengths: NDArray[np.int64],
    *,
    pack_tokens: int,
    shuffle: bool = True,
    drop_last: bool = False,
    seed: int = 1,
    epoch: int = 0,
    safety_margin: float = 1.0,
) -> list[list[int]]:
    """Group sequence indices into fixed-budget packs with zero dropped tokens per pack.

    Args:
        lengths: 1D array of exact (or tight upper-bound) token lengths per item.
        pack_tokens: Maximum total tokens allowed per pack.
        shuffle: Whether to deterministically shuffle item order for this epoch.
        drop_last: Whether to drop the final partially filled pack.
        seed: Base RNG seed.
        epoch: Epoch index mixed into the RNG seed.
        safety_margin: Fraction of ``pack_tokens`` used as soft budget (``1.0`` for exact lengths).

    Returns:
        List of index lists where every pack sums to ``<= pack_tokens`` (unless a single item
        alone exceeds the budget, in which case it forms a singleton pack).
    """
    n = int(lengths.size)
    if n == 0:
        return []
    budget = max(1, int(pack_tokens * safety_margin))
    if shuffle:
        rng = np.random.default_rng(seed + 10007 * epoch)
        order = rng.permutation(n).tolist()
    else:
        order = list(range(n))

    lens = lengths.tolist()
    batches: list[list[int]] = []
    cur: list[int] = []
    cur_len = 0
    for idx in order:
        item_len = int(lens[idx])
        if cur and cur_len + item_len > budget:
            batches.append(cur)
            cur = [idx]
            cur_len = item_len
        else:
            cur.append(idx)
            cur_len += item_len
    if cur and not drop_last:
        batches.append(cur)
    return batches
