"""Detect and build ``merge-then-aggregate`` decomposition plans."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from t2c_multidb_common.decompose.cypher_path import (
    AggregateExpr,
    LinearMatchPath,
    OrderLimitClause,
    WithClause,
    expression_has_aggregate,
    format_match_segment,
    format_return_clause,
    parse_aggregate_expr,
    parse_having_predicate,
    variables_in_expression,
)
from t2c_multidb_common.decompose.segments import (
    PathSegment,
    filter_clause_for_vars,
    join_var_for_segment,
)


@dataclass(frozen=True)
class GroupProjection:
    expr: str
    column: str
    output_key: str
    segment_idx: int = 0


@dataclass(frozen=True)
class MeasureProjection:
    expr: str
    column: str


@dataclass(frozen=True)
class AggregateMeasure:
    aggregate: AggregateExpr
    projection: MeasureProjection
    segment_idx: int
    count_join_column: str | None = None


@dataclass(frozen=True)
class PostMergePlan:
    group_projections: tuple[GroupProjection, ...]
    measures: tuple[AggregateMeasure, ...]
    having: dict[str, Any] | None
    return_keys: tuple[str, ...]
    return_distinct: bool = False
    order_limit: OrderLimitClause | None = None


def _label_owner_db(label: str, schemas: dict[str, dict[str, Any]]) -> str | None:
    owners = [
        db
        for db, sch in schemas.items()
        if isinstance(sch, dict) and label in (sch.get("node_labels") or [])
    ]
    if len(owners) == 1:
        return owners[0]
    return None


def _var_label(var: str, path: LinearMatchPath) -> str | None:
    for node in path.nodes:
        if node.var == var:
            return node.label
    return None


def _segment_index_for_var(
    var: str,
    path: LinearMatchPath,
    segments: list[PathSegment],
) -> int | None:
    for idx, seg in enumerate(segments):
        seg_vars = {n.var for n in path.nodes[seg.node_start : seg.node_end + 1]}
        if var in seg_vars:
            return idx
    return None


def _internal_column(expr: str) -> str:
    """Stable merge column name from a Cypher expression."""
    cleaned = re.sub(r"\s+AS\s+\w+\s*$", "", expr.strip(), flags=re.IGNORECASE)
    cleaned = cleaned.replace(".", "_").replace(" ", "_")
    cleaned = re.sub(r"[^\w]", "_", cleaned)
    return cleaned.strip("_") or "col"


def _return_output_key(item: str) -> str:
    as_m = re.search(r"\s+AS\s+(\w+)\s*$", item.strip(), flags=re.IGNORECASE)
    if as_m:
        return as_m.group(1)
    return item.strip()


def _return_expr(item: str) -> str:
    as_m = re.search(r"\s+AS\s+\w+\s*$", item.strip(), flags=re.IGNORECASE)
    if as_m:
        return item[: as_m.start()].strip()
    return item.strip()


def _group_projections_from_return(
    path: LinearMatchPath,
    group_vars: set[str],
    return_items: list[str],
    *,
    segment_idx: int,
) -> list[GroupProjection]:
    projections: list[GroupProjection] = []
    for item in return_items:
        refs = variables_in_expression(item)
        if not refs or not refs <= group_vars:
            continue
        expr = _return_expr(item)
        projections.append(
            GroupProjection(
                expr=expr,
                column=_internal_column(item),
                output_key=_return_output_key(item),
                segment_idx=segment_idx,
            )
        )
    if projections:
        return projections
    for var in sorted(group_vars):
        label = _var_label(var, path)
        if not label:
            continue
        prop_guess = f"{label.lower()}_id" if label.isupper() else "id"
        expr = f"{var}.{prop_guess}"
        projections.append(
            GroupProjection(
                expr=expr,
                column=_internal_column(expr),
                output_key=expr,
                segment_idx=segment_idx,
            )
        )
    return projections


def _segment_index_for_expression(
    expr: str,
    path: LinearMatchPath,
    segments: list[PathSegment],
) -> int | None:
    refs = variables_in_expression(expr)
    if not refs:
        return None
    seg_idxs = {
        idx
        for var in refs
        if (idx := _segment_index_for_var(var, path, segments)) is not None
    }
    if len(seg_idxs) == 1:
        return next(iter(seg_idxs))
    return None


def _measure_for_aggregate(
    aggregate: AggregateExpr,
    path: LinearMatchPath,
    segments: list[PathSegment],
    *,
    join_props: list[str],
) -> AggregateMeasure | None:
    inner = aggregate.inner.strip()
    fn = aggregate.fn.upper()
    if fn == "COUNT" and inner in ("*", ""):
        col = join_props[0] if join_props else "_row"
        return AggregateMeasure(
            aggregate=aggregate,
            projection=MeasureProjection(expr=col, column=col),
            segment_idx=0,
            count_join_column=col,
        )
    refs = variables_in_expression(inner)
    seg_idxs = {
        idx
        for var in refs
        if (idx := _segment_index_for_var(var, path, segments)) is not None
    }
    if len(seg_idxs) == 1:
        seg_idx = next(iter(seg_idxs))
        col = _internal_column(inner)
        return AggregateMeasure(
            aggregate=aggregate,
            projection=MeasureProjection(expr=inner, column=col),
            segment_idx=seg_idx,
        )
    if fn == "COUNT" and join_props:
        col = join_props[0]
        return AggregateMeasure(
            aggregate=aggregate,
            projection=MeasureProjection(expr=col, column=col),
            segment_idx=0,
            count_join_column=col,
        )
    return None


def analyze_return_post_merge_aggregate(
    path: LinearMatchPath,
    segments: list[PathSegment],
    return_items: list[str],
    *,
    return_distinct: bool,
    join_props: list[str],
    order_limit: OrderLimitClause | None = None,
) -> PostMergePlan | None:
    """Plan merge-then-aggregate when aggregates appear directly in ``RETURN``."""
    if len(segments) < 2:
        return None

    group_items: list[str] = []
    aggregates: list[AggregateExpr] = []
    for item in return_items:
        agg = parse_aggregate_expr(item)
        if agg is not None:
            aggregates.append(agg)
        elif not expression_has_aggregate(item):
            group_items.append(item)

    if not aggregates:
        return None

    group_projections: list[GroupProjection] = []
    for item in group_items:
        refs = variables_in_expression(item)
        if not refs:
            return None
        seg_idxs = {
            idx
            for var in refs
            if (idx := _segment_index_for_var(var, path, segments)) is not None
        }
        if len(seg_idxs) != 1:
            return None
        seg_idx = next(iter(seg_idxs))
        expr = _return_expr(item)
        group_projections.append(
            GroupProjection(
                expr=expr,
                column=_internal_column(item),
                output_key=_return_output_key(item),
                segment_idx=seg_idx,
            )
        )

    measures: list[AggregateMeasure] = []
    for aggregate in aggregates:
        measure = _measure_for_aggregate(
            aggregate,
            path,
            segments,
            join_props=join_props,
        )
        if measure is None:
            return None
        measures.append(measure)

    return_keys = tuple(_return_output_key(item) for item in return_items)
    return PostMergePlan(
        group_projections=tuple(group_projections),
        measures=tuple(measures),
        having=None,
        return_keys=return_keys,
        return_distinct=return_distinct,
        order_limit=order_limit,
    )


def analyze_post_merge_aggregate(
    path: LinearMatchPath,
    segments: list[PathSegment],
    with_clause: WithClause,
    schemas: dict[str, dict[str, Any]],
    return_items: list[str],
) -> PostMergePlan | None:
    """Return a plan when ``WITH`` groups on one shard and aggregates on another."""
    if len(segments) < 2:
        return None

    group_vars: set[str] = set()
    aggregates: list[AggregateExpr] = []
    for item in with_clause.items:
        agg = parse_aggregate_expr(item)
        if agg is not None:
            aggregates.append(agg)
        elif not expression_has_aggregate(item):
            group_vars |= variables_in_expression(item)

    if not aggregates or len(aggregates) != 1:
        return None
    aggregate = aggregates[0]
    if not group_vars:
        return None

    group_seg_idxs = {
        idx
        for var in group_vars
        if (idx := _segment_index_for_var(var, path, segments)) is not None
    }
    agg_vars = variables_in_expression(aggregate.inner)
    agg_seg_idxs = {
        idx
        for var in agg_vars
        if (idx := _segment_index_for_var(var, path, segments)) is not None
    }
    if not group_seg_idxs or not agg_seg_idxs:
        return None
    if len(group_seg_idxs) != 1 or len(agg_seg_idxs) != 1:
        return None
    group_idx = next(iter(group_seg_idxs))
    measure_idx = next(iter(agg_seg_idxs))
    if group_idx == measure_idx:
        return None

    group_projections = _group_projections_from_return(
        path,
        group_vars,
        return_items,
        segment_idx=group_idx,
    )
    if not group_projections:
        return None

    measure_col = _internal_column(aggregate.inner)
    measure = AggregateMeasure(
        aggregate=aggregate,
        projection=MeasureProjection(expr=aggregate.inner, column=measure_col),
        segment_idx=measure_idx,
    )

    return_keys: list[str] = []
    for item in return_items:
        return_keys.append(_return_output_key(item))

    having = parse_having_predicate(with_clause.where)
    if aggregate.alias and having and having.get("column") != aggregate.alias:
        having = None

    return PostMergePlan(
        group_projections=tuple(group_projections),
        measures=(measure,),
        having=having,
        return_keys=tuple(return_keys),
    )


def _join_projection(join_var: str, prop: str) -> str:
    return f"{join_var}.{prop} AS {prop}"


def _build_segment_sub_cypher(
    path: LinearMatchPath,
    segment: PathSegment,
    *,
    join_var: str,
    join_props: list[str],
    extra_return: list[str],
    match_where: str | None,
) -> str:
    nodes = path.nodes[segment.node_start : segment.node_end + 1]
    edges = path.edges[segment.node_start : segment.node_end]
    seg_vars = {n.var for n in nodes}
    match = format_match_segment(nodes, edges)
    where = filter_clause_for_vars(match_where, seg_vars)
    ret_items = [_join_projection(join_var, prop) for prop in join_props]
    for item in extra_return:
        if item not in ret_items:
            ret_items.append(item)
    q = match
    if where:
        q += f" WHERE {where}"
    q += " " + format_return_clause(distinct=False, items=ret_items)
    return q


def _map_order_column(column: str, plan: PostMergePlan) -> str:
    for gp in plan.group_projections:
        if column in (gp.output_key, gp.expr, gp.column):
            return gp.output_key
    for measure in plan.measures:
        alias = measure.aggregate.alias or _internal_column(measure.aggregate.inner)
        if column in (alias, measure.projection.expr, measure.projection.column):
            return alias
    return column


def _post_merge_spec_from_plan(plan: PostMergePlan, join_props: list[str]) -> dict[str, Any]:
    aggregates: list[dict[str, Any]] = []
    col_by_output: dict[str, str] = {
        gp.output_key: gp.column for gp in plan.group_projections
    }
    for measure in plan.measures:
        agg_alias = measure.aggregate.alias or _internal_column(measure.aggregate.inner)
        source = measure.count_join_column or measure.projection.column
        spec: dict[str, Any] = {
            "fn": measure.aggregate.fn,
            "source_column": source,
            "as": agg_alias,
        }
        if "DISTINCT" in measure.aggregate.inner.upper():
            spec["distinct"] = True
        aggregates.append(spec)
        col_by_output[agg_alias] = agg_alias

    return_map = [
        {"column": col_by_output[key], "as": key}
        for key in plan.return_keys
        if key in col_by_output
    ]

    post_merge: dict[str, Any] = {
        "group_by": [gp.column for gp in plan.group_projections],
        "aggregates": aggregates,
        "having": plan.having,
        "return": return_map,
    }
    if plan.return_distinct:
        post_merge["distinct"] = True
    if plan.order_limit is not None:
        if plan.order_limit.order_by:
            post_merge["order_by"] = [
                {"column": _map_order_column(col, plan), "direction": direction}
                for col, direction in plan.order_limit.order_by
            ]
        if plan.order_limit.limit is not None:
            post_merge["limit"] = plan.order_limit.limit
    return post_merge


def build_post_merge_decomposition(
    path: LinearMatchPath,
    segments: list[PathSegment],
    plan: PostMergePlan,
    *,
    join_label: str,
    join_props: list[str],
    match_where: str | None,
) -> tuple[dict[str, str], dict[str, Any]]:
    """Sub-cyphers and ``merge_spec`` for :func:`merge_decomposed_results`."""
    sub_cyphers: dict[str, str] = {}
    for idx, seg in enumerate(segments):
        join_var = join_var_for_segment(path, seg, join_label)
        if join_var is None:
            raise ValueError(f"join label {join_label} missing in segment {seg.target_db}")
        extra: list[str] = []
        for gp in plan.group_projections:
            if gp.segment_idx == idx:
                extra.append(f"{gp.expr} AS {gp.column}")
        for measure in plan.measures:
            if measure.count_join_column is not None:
                continue
            if measure.segment_idx == idx:
                mp = measure.projection
                extra.append(f"{mp.expr} AS {mp.column}")
        sub_cyphers[seg.target_db] = _build_segment_sub_cypher(
            path,
            seg,
            join_var=join_var,
            join_props=join_props,
            extra_return=extra,
            match_where=match_where,
        )

    merge_spec: dict[str, Any] = {
        "type": "sequential_inner_join_then_aggregate",
        "keys": list(join_props),
        "target_db_order": [s.target_db for s in segments],
        "post_merge": _post_merge_spec_from_plan(plan, join_props),
    }
    return sub_cyphers, merge_spec
