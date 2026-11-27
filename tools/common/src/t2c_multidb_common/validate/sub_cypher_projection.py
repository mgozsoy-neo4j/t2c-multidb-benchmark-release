"""Static checks for duplicate or redundant sub-cypher RETURN projections."""

from __future__ import annotations

import re
from typing import Any

from t2c_multidb_common.decompose.cypher_path import _RETURN_RE, parse_return_clause
from t2c_multidb_common.decompose.post_merge import _return_expr, _return_output_key

_WHITESPACE = re.compile(r"\s+")


def _normalize_expr(expr: str) -> str:
    return _WHITESPACE.sub(" ", expr.strip())


def return_items_from_cypher(cypher: str) -> list[str]:
    """Parse ``RETURN`` items from a Cypher string (empty when absent)."""
    match = _RETURN_RE.search(cypher)
    if not match:
        return []
    _, items = parse_return_clause(match.group(1).strip())
    return items


def return_output_keys_from_cypher(cypher: str) -> list[str]:
    """Output column names produced by a sub-cypher ``RETURN`` clause."""
    return [_return_output_key(item) for item in return_items_from_cypher(cypher)]


def validate_sub_cypher_projection(cypher: str) -> str | None:
    """Return an error detail when RETURN has duplicate/redundant columns."""
    items = return_items_from_cypher(cypher)
    if not items:
        return None

    keys = [_return_output_key(item) for item in items]
    dup_keys = _duplicate_strings(keys)
    if dup_keys:
        return f"duplicate_output_keys={','.join(dup_keys)}"

    exprs = [_normalize_expr(_return_expr(item)) for item in items]
    dup_exprs = _duplicate_strings(exprs)
    if dup_exprs:
        return f"redundant_return_expressions={','.join(dup_exprs)}"

    return None


def validate_merge_spec_return_projection(merge_spec: dict[str, Any]) -> str | None:
    """Check ``post_merge.return`` for duplicate projected column names."""
    post_merge = merge_spec.get("post_merge")
    if not isinstance(post_merge, dict):
        return None
    return_map = post_merge.get("return")
    if not isinstance(return_map, list):
        return None

    keys: list[str] = []
    for entry in return_map:
        if isinstance(entry, dict):
            alias = entry.get("as") or entry.get("column")
            if alias is not None:
                keys.append(str(alias))
        elif entry is not None:
            keys.append(str(entry))

    dup_keys = _duplicate_strings(keys)
    if dup_keys:
        return f"post_merge_duplicate_output_keys={','.join(dup_keys)}"
    return None


def validate_row_sub_cypher_projection(row: dict[str, Any]) -> str | None:
    """Validate all decomposition sub-cyphers (and optional post-merge return map)."""
    dec = row.get("phase2_decomposition")
    if not isinstance(dec, dict) or not dec.get("decomposable"):
        return None

    sub_cyphers = dec.get("sub_cyphers")
    if isinstance(sub_cyphers, dict):
        for alias, cypher in sub_cyphers.items():
            err = validate_sub_cypher_projection(str(cypher))
            if err:
                return f"{alias}:{err}"

    merge_spec = dec.get("merge_spec")
    if isinstance(merge_spec, dict):
        err = validate_merge_spec_return_projection(merge_spec)
        if err:
            return err

    return None


def _duplicate_strings(values: list[str]) -> list[str]:
    seen: set[str] = set()
    dupes: list[str] = []
    for value in values:
        if value in seen and value not in dupes:
            dupes.append(value)
        seen.add(value)
    return dupes
