"""Merge per-partition sub-query result rows (``merge_spec``)."""

from __future__ import annotations

from typing import Any, Callable

JsonRecord = dict[str, Any]


def _cap_evaluation_rows(
    rows: list[JsonRecord],
    max_rows: int | None,
    *,
    stage: str,
    on_cap: Callable[[str, int, int], None] | None,
) -> list[JsonRecord]:
    if max_rows is None or max_rows <= 0 or len(rows) <= max_rows:
        return rows
    if on_cap is not None:
        on_cap(stage, len(rows), max_rows)
    return rows[:max_rows]


def _join_key(row: JsonRecord, keys: list[str]) -> tuple[Any, ...]:
    return tuple(row.get(k) for k in keys)


def _apply_aggregate_fn(fn: str, values: list[Any], *, distinct: bool = False) -> Any:
    if distinct:
        values = list(dict.fromkeys(values))
    nums = [v for v in values if isinstance(v, (int, float)) and not isinstance(v, bool)]
    upper = fn.upper()
    if upper == "SUM":
        return sum(nums) if nums else 0
    if upper == "COUNT":
        return len(values)
    if upper == "AVG":
        return sum(nums) / len(nums) if nums else None
    if upper == "MIN":
        return min(nums) if nums else None
    if upper == "MAX":
        return max(nums) if nums else None
    raise ValueError(f"unsupported aggregate function: {fn}")


def _passes_having(row: JsonRecord, having: dict[str, Any] | None) -> bool:
    if not having:
        return True
    col = having.get("column")
    op = having.get("operator")
    bound = having.get("value")
    if col is None or op is None or bound is None:
        return True
    value = row.get(col)
    if value is None:
        return False
    if op == ">":
        return value > bound
    if op == ">=":
        return value >= bound
    if op == "<":
        return value < bound
    if op == "<=":
        return value <= bound
    if op in ("=", "=="):
        return value == bound
    if op in ("!=", "<>"):
        return value != bound
    return True


def apply_post_merge_aggregate(
    rows: list[JsonRecord],
    post_merge: dict[str, Any],
) -> list[JsonRecord]:
    """Group joined rows, apply aggregates / ``having``, project ``return`` columns."""
    group_by = [str(c) for c in post_merge.get("group_by") or []]
    aggregates = post_merge.get("aggregates") or []
    return_map = post_merge.get("return") or []
    having = post_merge.get("having")

    buckets: dict[tuple[Any, ...], list[JsonRecord]] = {}
    for row in rows:
        key = tuple(row.get(c) for c in group_by)
        buckets.setdefault(key, []).append(row)

    out: list[JsonRecord] = []
    for key, group_rows in buckets.items():
        combined: JsonRecord = {group_by[i]: key[i] for i in range(len(group_by))}
        for spec in aggregates:
            if not isinstance(spec, dict):
                continue
            fn = str(spec.get("fn", "SUM"))
            source = str(spec.get("source_column", ""))
            alias = str(spec.get("as", source))
            distinct = bool(spec.get("distinct"))
            values = [r.get(source) for r in group_rows if source in r]
            combined[alias] = _apply_aggregate_fn(fn, values, distinct=distinct)
        if not _passes_having(combined, having if isinstance(having, dict) else None):
            continue
        projected: JsonRecord = {}
        for entry in return_map:
            if isinstance(entry, dict):
                projected[str(entry.get("as", entry.get("column")))] = combined.get(
                    str(entry.get("column"))
                )
            else:
                projected[str(entry)] = combined.get(str(entry))
        out.append(projected)
    return out


def apply_post_merge_projection(
    rows: list[JsonRecord],
    return_map: list[Any],
) -> list[JsonRecord]:
    """Project requested output columns while preserving row multiplicity."""
    out: list[JsonRecord] = []
    for row in rows:
        projected: JsonRecord = {}
        for entry in return_map:
            if isinstance(entry, dict):
                column = str(entry.get("column"))
                projected[str(entry.get("as", column))] = row.get(column)
            else:
                column = str(entry)
                projected[column] = row.get(column)
        out.append(projected)
    return out


def apply_post_merge(
    rows: list[JsonRecord],
    post_merge: dict[str, Any],
) -> list[JsonRecord]:
    """Apply aggregate or projection stage before distinct/order/limit."""
    if post_merge.get("group_by") or post_merge.get("aggregates"):
        return apply_post_merge_aggregate(rows, post_merge)
    return_map = post_merge.get("return")
    if isinstance(return_map, list) and return_map:
        return apply_post_merge_projection(rows, return_map)
    return rows


def _freeze_for_dedupe(value: Any) -> Any:
    """Hashable snapshot of a cell value (Neo4j rows may contain nested dicts/lists)."""
    if isinstance(value, dict):
        return tuple(sorted((str(k), _freeze_for_dedupe(v)) for k, v in value.items()))
    if isinstance(value, list):
        return tuple(_freeze_for_dedupe(v) for v in value)
    return value


def _dedupe_row_key(row: JsonRecord) -> tuple[tuple[str, Any], ...]:
    return tuple(sorted((str(k), _freeze_for_dedupe(row[k])) for k in row))


def _dedupe_rows(rows: list[JsonRecord]) -> list[JsonRecord]:
    seen: set[tuple[tuple[str, Any], ...]] = set()
    out: list[JsonRecord] = []
    for row in rows:
        key = _dedupe_row_key(row)
        if key in seen:
            continue
        seen.add(key)
        out.append(row)
    return out


def _sort_rows(rows: list[JsonRecord], order_by: list[dict[str, Any]]) -> list[JsonRecord]:
    def sort_key(row: JsonRecord) -> tuple[Any, ...]:
        out: list[Any] = []
        for spec in order_by:
            if not isinstance(spec, dict):
                continue
            col = str(spec.get("column", ""))
            direction = str(spec.get("direction", "ASC")).upper()
            value = row.get(col)
            if value is None:
                out.extend((1, ""))
                continue
            out.append(0)
            out.append(value if direction == "ASC" else _reverse_sort_value(value))
        return tuple(out)

    return sorted(rows, key=sort_key)


def _reverse_sort_value(value: Any) -> Any:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return -value
    if isinstance(value, str):
        return tuple(-ord(ch) for ch in value)
    return value


def apply_merge_modifiers(rows: list[JsonRecord], merge_spec: dict[str, Any]) -> list[JsonRecord]:
    """Apply ``distinct`` / ``order_by`` / ``limit`` from ``merge_spec`` or nested ``post_merge``."""
    mods = merge_spec.get("post_merge")
    if not isinstance(mods, dict):
        mods = merge_spec
    out = rows
    if mods.get("distinct"):
        out = _dedupe_rows(out)
    order_by = mods.get("order_by")
    if isinstance(order_by, list) and order_by:
        out = _sort_rows(out, order_by)
    limit = mods.get("limit")
    if isinstance(limit, int):
        out = out[:limit]
    return out


def merge_sequential_inner_join(
    results_by_db: list[tuple[str, list[JsonRecord]]],
    *,
    keys: list[str],
    target_db_order: list[str] | None = None,
    max_rows: int | None = None,
    on_cap: Callable[[str, int, int], None] | None = None,
) -> list[JsonRecord]:
    """Inner-join sub-query rows in ``target_db_order`` on ``keys``.

    ``results_by_db`` is ``[(target_db, records), ...]``. When ``target_db_order`` is
    set, only those databases are used (in that order); otherwise order follows the
    input list.
    """
    if not results_by_db:
        return []
    by_db = {db: rows for db, rows in results_by_db}
    order = target_db_order or [db for db, _ in results_by_db]
    if not order:
        return []
    merged: list[JsonRecord] | None = None
    for db in order:
        rows = by_db.get(db)
        if rows is None:
            raise KeyError(f"missing results for target_db {db!r}")
        if merged is None:
            merged = _cap_evaluation_rows(
                [dict(r) for r in rows],
                max_rows,
                stage="sequential_inner_join",
                on_cap=on_cap,
            )
            continue
        index: dict[tuple[Any, ...], list[JsonRecord]] = {}
        for row in merged:
            index.setdefault(_join_key(row, keys), []).append(row)
        next_merged: list[JsonRecord] = []
        capped = False
        for row in rows:
            k = _join_key(row, keys)
            for left in index.get(k, ()):
                if (
                    max_rows is not None
                    and max_rows > 0
                    and len(next_merged) >= max_rows
                ):
                    if on_cap is not None:
                        on_cap(
                            "sequential_inner_join",
                            max_rows + 1,
                            max_rows,
                        )
                    capped = True
                    break
                combined = dict(left)
                for col, val in row.items():
                    if col in keys:
                        continue
                    combined[col] = val
                next_merged.append(combined)
            else:
                continue
            if capped:
                break
        merged = next_merged
    return merged or []


def merge_concat(
    results_by_db: list[tuple[str, list[JsonRecord]]],
    *,
    target_db_order: list[str] | None = None,
    max_rows: int | None = None,
    on_cap: Callable[[str, int, int], None] | None = None,
) -> list[JsonRecord]:
    """Append sub-query rows in ``target_db_order`` (union / parallel results)."""
    by_db = {db: rows for db, rows in results_by_db}
    order = target_db_order or [db for db, _ in results_by_db]
    out: list[JsonRecord] = []
    for db in order:
        rows = by_db.get(db)
        if rows is None:
            raise KeyError(f"missing results for target_db {db!r}")
        out.extend(dict(r) for r in rows)
        out = _cap_evaluation_rows(
            out,
            max_rows,
            stage="concat",
            on_cap=on_cap,
        )
    return out


def merge_propagate_filter(
    results_by_db: list[tuple[str, list[JsonRecord]]],
    *,
    target_db_order: list[str] | None = None,
    consumer_db: str | None = None,
    max_rows: int | None = None,
    on_cap: Callable[[str, int, int], None] | None = None,
) -> list[JsonRecord]:
    """Return rows from the dependent (consumer) database after propagate execution."""
    by_db = {db: rows for db, rows in results_by_db}
    order = target_db_order or [db for db, _ in results_by_db]
    if consumer_db is None and len(order) >= 2:
        consumer_db = order[-1]
    if consumer_db is None:
        return []
    rows = by_db.get(consumer_db)
    if rows is None:
        raise KeyError(f"missing results for consumer target_db {consumer_db!r}")
    return _cap_evaluation_rows(
        [dict(r) for r in rows],
        max_rows,
        stage="propagate_filter",
        on_cap=on_cap,
    )


def merge_decomposed_results(
    results_by_db: list[tuple[str, list[JsonRecord]]],
    merge_spec: dict[str, Any],
    *,
    max_rows: int | None = None,
    on_cap: Callable[[str, int, int], None] | None = None,
) -> list[JsonRecord]:
    """Join (and optionally post-aggregate) sub-query rows per ``merge_spec``."""
    merge_type = str(merge_spec.get("type") or "sequential_inner_join")
    if merge_type == "propagate_filter":
        order = [str(x) for x in merge_spec.get("target_db_order") or []]
        propagate = merge_spec.get("propagate")
        consumer = None
        if isinstance(propagate, dict):
            consumer = propagate.get("consumer_db")
        merged = merge_propagate_filter(
            results_by_db,
            target_db_order=order or None,
            consumer_db=str(consumer) if consumer else None,
            max_rows=max_rows,
            on_cap=on_cap,
        )
        post_merge = merge_spec.get("post_merge")
        if isinstance(post_merge, dict):
            merged = apply_post_merge(merged, post_merge)
        return apply_merge_modifiers(merged, merge_spec)

    if merge_type == "concat":
        order = [str(x) for x in merge_spec.get("target_db_order") or []]
        merged = merge_concat(
            results_by_db,
            target_db_order=order or None,
            max_rows=max_rows,
            on_cap=on_cap,
        )
        post_merge = merge_spec.get("post_merge")
        if isinstance(post_merge, dict):
            merged = apply_post_merge(merged, post_merge)
        return apply_merge_modifiers(merged, merge_spec)

    order = [str(x) for x in merge_spec.get("target_db_order") or []]
    join_steps = merge_spec.get("join_steps")
    if isinstance(join_steps, list) and join_steps:
        by_db = {db: rows for db, rows in results_by_db}
        merged: list[JsonRecord] | None = None
        for i, db in enumerate(order):
            rows = by_db.get(db)
            if rows is None:
                raise KeyError(f"missing results for target_db {db!r}")
            if merged is None:
                merged = _cap_evaluation_rows(
                    [dict(r) for r in rows],
                    max_rows,
                    stage="join_steps",
                    on_cap=on_cap,
                )
                continue
            step = join_steps[i - 1] if i - 1 < len(join_steps) else {}
            keys = [str(k) for k in step.get("keys") or merge_spec.get("keys") or []]
            if not keys:
                raise ValueError(f"merge step {i - 1} missing keys")
            merged = merge_sequential_inner_join(
                [("__left__", merged), (db, rows)],
                keys=keys,
                target_db_order=["__left__", db],
                max_rows=max_rows,
                on_cap=on_cap,
            )
    else:
        keys = [str(k) for k in merge_spec.get("keys") or []]
        merged = merge_sequential_inner_join(
            results_by_db,
            keys=keys,
            target_db_order=order or None,
            max_rows=max_rows,
            on_cap=on_cap,
        )
    merged = merged or []
    post_merge = merge_spec.get("post_merge")
    if isinstance(post_merge, dict):
        merged = apply_post_merge(merged, post_merge)
    merged = _cap_evaluation_rows(
        merged,
        max_rows,
        stage="post_merge",
        on_cap=on_cap,
    )
    return apply_merge_modifiers(merged, merge_spec)
