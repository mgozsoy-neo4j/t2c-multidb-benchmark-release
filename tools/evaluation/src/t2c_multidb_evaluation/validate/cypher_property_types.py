"""Detect Cypher filter / property storage type mismatches at validation time."""

from __future__ import annotations

import re
from typing import Any

from t2c_multidb_common.synthetic.cross_db.cypher_types import (
    add_integer_coercion_to_comparisons,
    is_numeric_type,
    normalize_property_type,
    remove_integer_coercion_from_comparisons,
)
from t2c_multidb_common.validate.runner import CypherRunner

_NUMERIC_FILTER = re.compile(
    r"(?P<expr>(?:toInteger|toFloat)\()?([A-Za-z_]\w*)\.(?P<prop>[A-Za-z_]\w+)\)?"
    r"\s*(?P<op>>=|<=|>|<|=|<>|!=)\s*(?P<value>-?\d+(?:\.\d+)?)"
)
_RETURN_KEYWORD = re.compile(r"\bRETURN\b", re.IGNORECASE)


def rewrite_return_to_count(cypher: str) -> str:
    """Replace the first RETURN clause with ``RETURN count(*) AS c``.

    Must consume ``DISTINCT`` / projections. Replacing only the word ``RETURN``
    yields illegal Cypher (``RETURN count(*) AS c DISTINCT …``).
    """
    match = _RETURN_KEYWORD.search(cypher)
    if not match:
        return cypher.rstrip() + " RETURN count(*) AS c"
    return cypher[: match.start()].rstrip() + " RETURN count(*) AS c"


def _property_types_for_row(row: dict[str, Any], alias: str) -> dict[str, str]:
    raw = row.get("database_schemas")
    if not isinstance(raw, dict):
        return {}
    schema = raw.get(alias)
    if not isinstance(schema, dict):
        return {}
    types = schema.get("node_property_types")
    if not isinstance(types, dict):
        return {}
    flat: dict[str, str] = {}
    for _label, props in types.items():
        if not isinstance(props, dict):
            continue
        for name, typ in props.items():
            if isinstance(name, str) and isinstance(typ, str):
                flat[name] = typ
    return flat


def _count_rows(runner: CypherRunner, db: str, cypher: str) -> int:
    count_cypher = rewrite_return_to_count(cypher)
    rows = runner.run(db, count_cypher)
    if not rows:
        return 0
    val = rows[0].get("c")
    try:
        return int(val)
    except (TypeError, ValueError):
        return 0


def diagnose_filter_type_mismatch(
    runner: CypherRunner,
    db: str,
    cypher: str,
    *,
    row: dict[str, Any] | None = None,
    alias: str | None = None,
) -> str | None:
    """If an empty numeric filter would succeed after coercion (or vice versa), report it."""
    if not _NUMERIC_FILTER.search(cypher):
        return None

    try:
        base_count = _count_rows(runner, db, cypher)
    except Exception:
        return None
    if base_count > 0:
        return None

    coerced = add_integer_coercion_to_comparisons(cypher)
    if coerced != cypher:
        try:
            if _count_rows(runner, db, coerced) > 0:
                return "numeric_filter_needs_integer_coercion"
        except Exception:
            return None

    direct = remove_integer_coercion_from_comparisons(cypher)
    if direct != cypher:
        try:
            if _count_rows(runner, db, direct) > 0:
                return "numeric_filter_should_not_use_integer_coercion"
        except Exception:
            return None

    if row is not None and alias is not None:
        types = _property_types_for_row(row, alias)
        for match in _NUMERIC_FILTER.finditer(cypher):
            prop = match.group("prop")
            declared = normalize_property_type(types.get(prop))
            if declared and is_numeric_type(declared):
                return "numeric_filter_empty_for_declared_numeric_property"
    return None
