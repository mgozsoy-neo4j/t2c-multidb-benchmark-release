"""Inject values from a driver sub-query into a dependent sub-query (Group 3 correlate tier)."""

from __future__ import annotations

import re
from typing import Any

PROPAGATE_PLACEHOLDER = "{{PROPAGATE_KEYS}}"

JsonRecord = dict[str, Any]


def format_cypher_string_list(values: list[str]) -> str:
    """Render a Cypher list of string literals for ``IN`` filters."""
    if not values:
        return "[]"
    parts: list[str] = []
    for raw in values:
        text = str(raw).replace("\\", "\\\\").replace("'", "\\'")
        parts.append(f"'{text}'")
    return "[" + ", ".join(parts) + "]"


def inject_propagate_keys(cypher_template: str, keys: list[str]) -> str:
    if PROPAGATE_PLACEHOLDER not in cypher_template:
        raise ValueError(f"cypher missing propagate placeholder {PROPAGATE_PLACEHOLDER!r}")
    return cypher_template.replace(PROPAGATE_PLACEHOLDER, format_cypher_string_list(keys))


def extract_lookup_keys(
    records: list[JsonRecord],
    column: str,
    *,
    max_keys: int | None = None,
) -> list[str]:
    """Extract unique lookup keys without truncating validation by default."""
    seen: set[str] = set()
    out: list[str] = []
    for row in records:
        val = row.get(column)
        if val is None:
            continue
        text = str(val).strip()
        if not text or text in seen:
            continue
        seen.add(text)
        out.append(text)
        if max_keys is not None and len(out) >= max_keys:
            break
    return out


def propagate_spec(merge_spec: dict[str, Any]) -> dict[str, Any] | None:
    raw = merge_spec.get("propagate")
    return raw if isinstance(raw, dict) else None
