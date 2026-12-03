"""Provenance, schema versioning, and canonical JSON hashing utilities."""

from __future__ import annotations

import hashlib
import json
import platform
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

STORE_SCHEMA_VERSION: int = 2
CKPT_SCHEMA_VERSION: int = 2


def canonical_json(obj: Any) -> str:  # noqa: ANN401
    """Serialize an object to deterministic sorted-key JSON."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def sha256_file(path: Path | str, *, chunk_bytes: int = 1 << 20) -> str:
    """Compute the SHA-256 hex digest of a file on disk."""
    p = Path(path)
    h = hashlib.sha256()
    with p.open("rb") as fh:
        while True:
            chunk = fh.read(chunk_bytes)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def build_provenance(
    *,
    kind: str,
    schema_version: int,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Create a portable provenance payload for a store, checkpoint, or export."""
    payload: dict[str, Any] = {
        "kind": kind,
        "schema_version": int(schema_version),
        "created_utc": datetime.now(UTC).isoformat(),
        "python_version": sys.version.split()[0],
        "platform": platform.platform(),
    }
    if extra:
        payload.update(extra)
    return payload
