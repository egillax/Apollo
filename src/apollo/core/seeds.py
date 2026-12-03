"""Deterministic seed derivation helpers."""

from __future__ import annotations

import hashlib


def derive_seed(base_seed: int, *tags: str | int) -> int:
    """Derive a deterministic 32-bit unsigned seed from a base seed and tags.

    Args:
        base_seed: Root integer seed.
        *tags: Ordered string or integer context tags (for example split or epoch).

    Returns:
        Deterministic integer in ``[0, 2**32 - 1]``.
    """
    h = hashlib.blake2b(digest_size=8)
    h.update(str(int(base_seed)).encode("utf-8"))
    for tag in tags:
        h.update(b"|")
        h.update(str(tag).encode("utf-8"))
    return int.from_bytes(h.digest(), "little") & 0xFFFFFFFF
