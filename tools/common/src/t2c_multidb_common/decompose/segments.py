"""Path segment types and sub-query helpers shared by decompose modules."""

from __future__ import annotations

import re
from dataclasses import dataclass

from t2c_multidb_common.decompose.cypher_path import (
    LinearMatchPath,
    variables_in_expression,
)


@dataclass(frozen=True)
class PathSegment:
    target_db: str
    node_start: int
    node_end: int
    join_var: str
    join_label: str


def segment_vars(path: LinearMatchPath, segment: PathSegment) -> set[str]:
    return {n.var for n in path.nodes[segment.node_start : segment.node_end + 1]}


def join_var_for_segment(
    path: LinearMatchPath,
    segment: PathSegment,
    join_label: str,
) -> str | None:
    for node in path.nodes[segment.node_start : segment.node_end + 1]:
        if node.label == join_label:
            return node.var
    return None


def filter_clause_for_vars(clause: str | None, allowed: set[str]) -> str | None:
    if not clause or not allowed:
        return None
    parts = re.split(r"\s+AND\s+", clause, flags=re.IGNORECASE)
    kept = [
        p.strip()
        for p in parts
        if p.strip() and variables_in_expression(p) <= allowed
    ]
    if not kept:
        return None
    return " AND ".join(kept)
