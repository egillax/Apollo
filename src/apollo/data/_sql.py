"""Safe DuckDB SQL identifier quoting, literal escaping, and parameter validation."""

from __future__ import annotations

import re

from apollo.core.errors import SpecError

_IDENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_MEM_LIMIT_RE = re.compile(
    r"^\d+(?:\.\d+)?\s*(?:B|KB|MB|GB|TB|KiB|MiB|GiB|TiB)$",
    re.IGNORECASE,
)


def sql_str(value: str) -> str:
    """Return a safely single-quoted SQL string literal with doubled internal quotes."""
    return "'" + value.replace("'", "''") + "'"


def quote_ident(name: str) -> str:
    """Validate a single SQL identifier segment and wrap it in double quotes."""
    if not _IDENT_RE.match(name):
        raise SpecError(f"Invalid SQL identifier: {name!r}")
    return f'"{name}"'


def quote_qualified_ident(name: str) -> str:
    """Validate and double-quote a ``schema`` or ``catalog.schema`` SQL identifier."""
    parts = name.split(".")
    if len(parts) not in (1, 2) or any(not _IDENT_RE.match(p) for p in parts):
        raise SpecError(f"Invalid qualified SQL identifier: {name!r}")
    return ".".join(f'"{p}"' for p in parts)


def split_catalog_schema(name: str) -> tuple[str | None, str]:
    """Validate ``schema`` or ``catalog.schema`` and return ``(catalog_or_none, schema)``."""
    parts = name.split(".")
    if len(parts) not in (1, 2) or any(not _IDENT_RE.match(p) for p in parts):
        raise SpecError(f"Invalid qualified SQL identifier: {name!r}")
    if len(parts) == 2:
        return parts[0], parts[1]
    return None, parts[0]


def validate_memory_limit(val: str) -> str:
    """Validate a DuckDB ``memory_limit`` string (for example ``'64GB'`` or ``'16GiB'``)."""
    cleaned = val.strip()
    if not _MEM_LIMIT_RE.match(cleaned):
        raise SpecError(
            f"Invalid DuckDB memory_limit {val!r}; expected size like '64GB' or '16GiB'"
        )
    return cleaned
