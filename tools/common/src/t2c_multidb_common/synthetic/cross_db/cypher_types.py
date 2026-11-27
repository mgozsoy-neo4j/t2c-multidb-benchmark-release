"""Schema-aware Cypher property access for cross-domain template generation."""

from __future__ import annotations

import re
from typing import Literal

NumericStoragePolicy = Literal["schema_strict", "coerce_integer", "coerce_float"]

DEFAULT_NUMERIC_STORAGE_POLICY: NumericStoragePolicy = "schema_strict"

_INTEGER_TYPES = frozenset({"INT8", "INT16", "INT32", "INT64", "INTEGER", "INT"})
_FLOAT_TYPES = frozenset({"DOUBLE", "FLOAT", "DECIMAL"})
_DATE_TYPES = frozenset({"DATE"})
_DATETIME_TYPES = frozenset({"DATETIME", "LOCALDATETIME", "ZONEDDATETIME"})

NUMERIC_COMPARE_PATTERN = re.compile(
    r"(?P<expr>(?:toInteger|toFloat)\()?([A-Za-z_]\w*)\.(?P<prop>[A-Za-z_]\w+)\)?"
    r"\s*(?P<op>>=|<=|>|<|=|<>|!=)\s*(?P<value>-?\d+(?:\.\d+)?)\b"
)

_NUMERIC_COMPARE = NUMERIC_COMPARE_PATTERN


def normalize_property_type(raw: str | None) -> str | None:
    if not raw:
        return None
    token = raw.strip().upper().split("(", 1)[0]
    return token or None


def is_integer_type(type_name: str | None) -> bool:
    return normalize_property_type(type_name) in _INTEGER_TYPES


def is_float_type(type_name: str | None) -> bool:
    return normalize_property_type(type_name) in _FLOAT_TYPES


def is_numeric_type(type_name: str | None) -> bool:
    token = normalize_property_type(type_name)
    return token in _INTEGER_TYPES or token in _FLOAT_TYPES


def property_access_expr(
    var: str,
    prop: str,
    *,
    declared_type: str | None,
    policy: NumericStoragePolicy = DEFAULT_NUMERIC_STORAGE_POLICY,
) -> str:
    """Return a Cypher property reference suitable for comparisons/filters."""
    token = normalize_property_type(declared_type)
    base = f"{var}.{prop}"
    if token in _INTEGER_TYPES:
        if policy == "schema_strict":
            return base
        if policy == "coerce_float":
            return f"toFloat({base})"
        return f"toInteger({base})"
    if token in _FLOAT_TYPES:
        if policy == "schema_strict":
            return base
        return f"toFloat({base})"
    return base


def numeric_filter_clause(
    var: str,
    prop: str,
    op: str,
    value: int | float,
    *,
    declared_type: str | None,
    policy: NumericStoragePolicy = DEFAULT_NUMERIC_STORAGE_POLICY,
) -> str:
    expr = property_access_expr(var, prop, declared_type=declared_type, policy=policy)
    return f"{expr} {op} {value}"


def add_integer_coercion_to_comparisons(cypher: str) -> str:
    """Wrap bare ``var.prop >= N`` comparisons with ``toInteger`` when not already coerced."""

    def _repl(match: re.Match[str]) -> str:
        if match.group(1):
            return match.group(0)
        var, prop, op, value = match.group(2), match.group("prop"), match.group("op"), match.group("value")
        return f"toInteger({var}.{prop}) {op} {value}"

    return _NUMERIC_COMPARE.sub(_repl, cypher)


def remove_integer_coercion_from_comparisons(cypher: str) -> str:
    """Strip ``toInteger(var.prop)`` back to ``var.prop`` for numeric comparisons."""

    def _repl(match: re.Match[str]) -> str:
        if not match.group(1):
            return match.group(0)
        var, prop, op, value = match.group(2), match.group("prop"), match.group("op"), match.group("value")
        return f"{var}.{prop} {op} {value}"

    return _NUMERIC_COMPARE.sub(_repl, cypher)
