"""Compare Cypher result sets from original vs decomposed execution."""

from __future__ import annotations

import math
from collections import Counter
from typing import Any

JsonRecord = dict[str, Any]


def _normalize_value(value: Any) -> Any:
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        if math.isnan(value):
            return "NaN"
        if math.isinf(value):
            return "Inf" if value > 0 else "-Inf"
        return round(value, 9)
    if isinstance(value, (list, tuple)):
        return tuple(_normalize_value(v) for v in value)
    if isinstance(value, dict):
        return tuple(sorted((k, _normalize_value(v)) for k, v in value.items()))
    return str(value)


def normalize_record(record: JsonRecord) -> tuple[tuple[str, Any], ...]:
    return tuple(sorted((k, _normalize_value(v)) for k, v in record.items()))


def records_to_multiset(records: list[JsonRecord]) -> frozenset[tuple[tuple[str, Any], ...]]:
    return frozenset(normalize_record(r) for r in records)


def _collapse_scalar_aggregate(
    records: list[JsonRecord],
    *,
    aggregate_keys: set[str] | None = None,
) -> list[JsonRecord]:
    """Sum numeric aggregate columns across rows (e.g. after join on join keys)."""
    if not records:
        return records
    if aggregate_keys is None:
        if len(original_keys := list(records[0].keys())) == 1:
            aggregate_keys = {original_keys[0]}
        else:
            return records
    out: JsonRecord = {}
    for key in aggregate_keys:
        values = [r[key] for r in records if key in r]
        if values and all(
            isinstance(v, (int, float)) and not isinstance(v, bool) for v in values
        ):
            out[key] = sum(values)
    if not out:
        return records
    return [out]


def _is_scalar_value(value: Any) -> bool:
    return value is None or isinstance(value, (bool, int, float, str))


def _scalar_keys(records: list[JsonRecord]) -> set[str] | None:
    """Column names whose values are scalar in every row, or ``None`` if no rows."""
    if not records:
        return set()
    keys = set(records[0].keys())
    for row in records:
        keys &= {k for k, v in row.items() if _is_scalar_value(v)}
    return keys


def _all_scalar_records(records: list[JsonRecord]) -> bool:
    if not records:
        return True
    for row in records:
        if not row:
            continue
        for value in row.values():
            if not _is_scalar_value(value):
                return False
    return True


def records_equivalent_scalar_projection(
    original: list[JsonRecord],
    merged: list[JsonRecord],
) -> bool:
    """Match when every original column is scalar and values agree (no node objects)."""
    if not _all_scalar_records(original):
        return False
    keys = _scalar_keys(original)
    if not keys:
        return False

    def _project(records: list[JsonRecord]) -> frozenset[tuple[tuple[str, Any], ...]]:
        projected: list[JsonRecord] = []
        for row in records:
            piece = {k: row[k] for k in keys if k in row and _is_scalar_value(row.get(k))}
            if len(piece) == len(keys):
                projected.append(piece)
        return records_to_multiset(projected)

    return _project(original) == _project(merged)


def records_equivalent_with_multiplicity(
    original: list[JsonRecord],
    merged: list[JsonRecord],
) -> bool:
    """True when normalized rows match including duplicate-row counts."""
    left = Counter(normalize_record(r) for r in original)
    right = Counter(normalize_record(r) for r in merged)
    return left == right


def _align_record_keys(original_keys: set[str], row: JsonRecord) -> JsonRecord:
    """Map merged row keys onto monolithic oracle column names."""
    if not original_keys or set(row.keys()) == original_keys:
        return row
    aligned: JsonRecord = {}
    for key in original_keys:
        if key in row:
            aligned[key] = row[key]
        elif "." in key:
            short = key.rsplit(".", 1)[-1]
            if short in row:
                aligned[key] = row[short]
    if len(aligned) == len(original_keys):
        return aligned
    join_only = set(row.keys()) - original_keys
    for key in original_keys:
        short = key.rsplit(".", 1)[-1] if "." in key else key
        join_only.discard(short)
    if not join_only:
        return aligned if aligned else row
    trimmed = {k: v for k, v in row.items() if k not in join_only}
    if trimmed == row:
        return aligned if aligned else row
    return _align_record_keys(original_keys, trimmed)


def _align_merged_records(
    original: list[JsonRecord],
    merged: list[JsonRecord],
) -> list[JsonRecord]:
    if not original or not merged:
        return merged
    orig_keys = set(original[0].keys())
    return [_align_record_keys(orig_keys, row) for row in merged]


def records_equivalent(
    original: list[JsonRecord],
    merged: list[JsonRecord],
    *,
    allow_aggregate_collapse: bool = True,
    allow_scalar_projection: bool = True,
) -> bool:
    """True when normalized row multisets match (order-insensitive)."""
    merged = _align_merged_records(original, merged)
    if records_to_multiset(original) == records_to_multiset(merged):
        return True
    if allow_scalar_projection and records_equivalent_scalar_projection(original, merged):
        return True
    if not allow_aggregate_collapse:
        return False
    if len(original) == 1 and len(merged) > 1:
        orig_keys = set(original[0].keys())
        collapsed = _collapse_scalar_aggregate(merged, aggregate_keys=orig_keys)
        if records_to_multiset(original) == records_to_multiset(collapsed):
            return True
    return False


def records_equivalent_strict(
    original: list[JsonRecord],
    merged: list[JsonRecord],
) -> bool:
    """G4-style oracle: aligned columns + row multiplicity must match.

    Unlike :func:`records_equivalent`, this rejects:
    - set-only equality that ignores duplicate-row counts
    - scalar projection that drops join keys then compares unique pairs
    - single-row aggregate collapse across inflated joins
    """
    aligned = _align_merged_records(original, merged)
    return records_equivalent_with_multiplicity(original, aligned)
