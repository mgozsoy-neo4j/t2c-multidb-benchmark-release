"""Validate enriched rows against rendered per-DB schemas."""

from __future__ import annotations

import logging
import re
from typing import Any

from t2c_multidb_common.data_types import NodeLabel, RelationshipType
from t2c_multidb_common.enrich.prune_stats import target_dbs_from_row

# Node pattern with required variable + label: ``(a:ASSET)`` or ``(a:ASSET {id: 1})``.
_NODE_RE = re.compile(r"\(\s*(\w+)\s*:\s*(\w+)(?:\s*\{[^}]*\})?[^)]*\)")
_REL_OUT_RE = re.compile(r"-\s*\[\s*:(\w+)\s*\]\s*->")
_REL_IN_RE = re.compile(r"<-\s*\[\s*:(\w+)\s*\]\s*-")
_MATCH_BODY_RE = re.compile(
    r"\bMATCH\b(.*?)(?=\bRETURN\b|\bWHERE\b|\bWITH\b|\bORDER\s+BY\b|\bCALL\b|\bCREATE\b|\bMERGE\b|\bUNWIND\b|\bDELETE\b|\bSET\b|\bREMOVE\b|\bFOREACH\b|\bUNION\b|$)",
    re.IGNORECASE | re.DOTALL,
)


def _tokenize_match_body(body: str) -> list[tuple[str, ...]]:
    """Split a MATCH pattern into node and relationship tokens in order."""
    tokens: list[tuple[str, ...]] = []
    pos = 0
    while pos < len(body):
        if body[pos] == ",":
            tokens.append(("comma",))
            pos += 1
            continue
        m = _NODE_RE.match(body, pos)
        if m:
            tokens.append(("node", m.group(1), m.group(2)))
            pos = m.end()
            continue
        m = _REL_IN_RE.match(body, pos)
        if m:
            tokens.append(("in", m.group(1)))
            pos = m.end()
            continue
        m = _REL_OUT_RE.match(body, pos)
        if m:
            tokens.append(("out", m.group(1)))
            pos = m.end()
            continue
        pos += 1
    return tokens


def cypher_match_edges(cypher: str | None) -> list[tuple[NodeLabel, RelationshipType, NodeLabel]]:
    """Directed edges implied by the first ``MATCH`` clause (source, type, target)."""
    if not cypher:
        return []
    match = _MATCH_BODY_RE.search(cypher)
    if not match:
        return []
    edges: list[tuple[NodeLabel, RelationshipType, NodeLabel]] = []
    prev_label: NodeLabel | None = None
    pending_rel: RelationshipType | None = None
    pending_dir: str | None = None

    for tok in _tokenize_match_body(match.group(1)):
        if tok[0] == "comma":
            prev_label = None
            pending_rel = None
            pending_dir = None
            continue
        if tok[0] == "node":
            _var, label = tok[1], tok[2]
            if pending_rel is not None and prev_label is not None:
                if pending_dir == "out":
                    edges.append((prev_label, pending_rel, label))
                else:
                    edges.append((label, pending_rel, prev_label))
            prev_label = label
            pending_rel = None
            pending_dir = None
            continue
        if tok[0] == "out":
            pending_rel = tok[1]
            pending_dir = "out"
            continue
        if tok[0] == "in":
            pending_rel = tok[1]
            pending_dir = "in"
    return edges


def _schema_has_edge(
    schema: dict[str, Any],
    source: NodeLabel,
    target: NodeLabel,
    rel_type: RelationshipType,
) -> bool:
    for rel in schema.get("relationships") or []:
        if not isinstance(rel, dict):
            continue
        if rel.get("source") == source and rel.get("target") == target and rel.get("type") == rel_type:
            return True
    return False


def missing_cypher_edges(row: dict[str, Any]) -> list[str]:
    """Edges required by Cypher but absent from every ``database_schemas`` entry."""
    cypher = row.get("cypher")
    if cypher is None:
        return []
    edges = cypher_match_edges(str(cypher))
    if not edges:
        return []

    schemas = row.get("database_schemas")
    if not isinstance(schemas, dict) or not schemas:
        return []

    missing: list[str] = []
    for source, rel_type, target in edges:
        if not any(
            _schema_has_edge(sch, source, target, rel_type)
            for sch in schemas.values()
            if isinstance(sch, dict)
        ):
            missing.append(f"{source}-[:{rel_type}]->{target}")
    return missing


def assess_row_answerability(row: dict[str, Any]) -> dict[str, Any]:
    """Answerability summary for one enriched row."""
    multi = len(target_dbs_from_row(row)) > 1
    missing = missing_cypher_edges(row)
    answerable = len(missing) == 0
    return {
        "multi_target_db": multi,
        "answerable": answerable,
        "missing_relationships": missing,
    }


def annotate_rows_answerability(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Attach ``answerability`` to each row (in place on copies)."""
    out: list[dict[str, Any]] = []
    for row in rows:
        annotated = dict(row)
        annotated["answerability"] = assess_row_answerability(row)
        out.append(annotated)
    return out


def row_is_answerable(row: dict[str, Any]) -> bool:
    """True when Cypher path requirements are covered by ``database_schemas``."""
    existing = row.get("answerability")
    if isinstance(existing, dict) and "answerable" in existing:
        return bool(existing["answerable"])
    return len(missing_cypher_edges(row)) == 0


def _is_multi_target_db_row(row: dict[str, Any]) -> bool:
    return len(target_dbs_from_row(row)) > 1


def filter_answerable_multi_partition_rows(
    rows: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Keep multi-target-db rows whose rendered schemas satisfy the Cypher."""
    return [
        row
        for row in rows
        if _is_multi_target_db_row(row) and row_is_answerable(row)
    ]


def summarize_answerability(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Counts of answerable vs unanswerable rows (all and multi-target-db only)."""
    multi_rows = [r for r in rows if _is_multi_target_db_row(r)]
    unanswerable_multi = [r for r in multi_rows if not row_is_answerable(r)]
    unanswerable_all = [r for r in rows if not row_is_answerable(r)]
    return {
        "multi_target_db_total": len(multi_rows),
        "multi_target_db_unanswerable": len(unanswerable_multi),
        "multi_target_db_answerable": len(multi_rows) - len(unanswerable_multi),
        "all_rows_unanswerable": len(unanswerable_all),
    }


def log_answerability_statistics(
    rows: list[dict[str, Any]],
    *,
    logger: logging.Logger | None = None,
) -> dict[str, Any]:
    """Log answerability summary; return the stats dict."""
    log = logger or logging.getLogger(__name__)
    stats = summarize_answerability(rows)
    log.info(
        "[answerability] multi-target-db: total=%d answerable=%d unanswerable=%d; "
        "all rows unanswerable=%d",
        stats["multi_target_db_total"],
        stats["multi_target_db_answerable"],
        stats["multi_target_db_unanswerable"],
        stats["all_rows_unanswerable"],
    )
    return stats
