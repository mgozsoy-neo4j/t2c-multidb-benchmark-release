"""Parse a single linear ``MATCH`` path (nodes, variables, directed edges)."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Literal

_NODE_RE = re.compile(
    r"\(\s*(\w+)\s*:\s*(\w+)(?:\s*(\{[^}]*\}))?[^)]*\)"
)
_REL_OUT_RE = re.compile(r"-\s*\[\s*(?:\w+\s*)?:(\w+)(?:\s*\{[^}]*\})?[^]]*\]\s*->")
_REL_IN_RE = re.compile(r"<-\s*\[\s*(?:\w+\s*)?:(\w+)(?:\s*\{[^}]*\})?[^]]*\]\s*-")
_MATCH_BODY_RE = re.compile(
    r"\bMATCH\b(.*?)(?=\bRETURN\b|\bWHERE\b|\bWITH\b|\bORDER\s+BY\b|\bCALL\b|\bCREATE\b|\bMERGE\b|\bUNWIND\b|\bDELETE\b|\bSET\b|\bREMOVE\b|\bFOREACH\b|\bUNION\b|$)",
    re.IGNORECASE | re.DOTALL,
)
_WHERE_RE = re.compile(
    r"\bWHERE\b(.*?)(?=\bRETURN\b|\bWITH\b|\bORDER\s+BY\b|\bUNION\b|$)",
    re.IGNORECASE | re.DOTALL,
)
_RETURN_RE = re.compile(r"\bRETURN\b(.+?)(?:\bORDER\s+BY\b|\bLIMIT\b|\bUNION\b|$)", re.IGNORECASE | re.DOTALL)
_WITH_BODY_RE = re.compile(
    r"\bWITH\b(.*?)(?=\bWHERE\b|\bRETURN\b|\bORDER\s+BY\b|\bUNION\b|$)",
    re.IGNORECASE | re.DOTALL,
)
_MATCH_WHERE_RE = re.compile(
    r"\bMATCH\b.*?\bWHERE\b(.*?)(?=\bWITH\b|\bRETURN\b|\bORDER\s+BY\b|\bUNION\b|$)",
    re.IGNORECASE | re.DOTALL,
)
_WITH_WHERE_RE = re.compile(
    r"\bWITH\b.*?\bWHERE\b(.*?)(?=\bRETURN\b|\bORDER\s+BY\b|\bUNION\b|$)",
    re.IGNORECASE | re.DOTALL,
)
_AGG_FN_RE = re.compile(
    r"\b(COUNT|SUM|AVG|MIN|MAX|COLLECT)\s*\(\s*(.+?)\s*\)",
    re.IGNORECASE | re.DOTALL,
)
_VAR_REF_RE = re.compile(r"\b(\w+)\.")


@dataclass(frozen=True)
class PathNode:
    var: str
    label: str
    properties: str | None = None


@dataclass(frozen=True)
class PathEdge:
    rel_type: str
    direction: Literal["out", "in"]


@dataclass(frozen=True)
class AggregateExpr:
    fn: str
    inner: str
    alias: str | None = None


@dataclass(frozen=True)
class WithClause:
    items: tuple[str, ...]
    where: str | None = None


@dataclass(frozen=True)
class OrderLimitClause:
  order_by: tuple[tuple[str, str], ...]
  limit: int | None = None


@dataclass(frozen=True)
class LinearMatchPath:
    nodes: tuple[PathNode, ...]
    edges: tuple[PathEdge, ...]
    where: str | None
    return_clause: str


def _tokenize_match_body(body: str) -> list[tuple[str, ...]] | None:
    if "," in body:
        return None
    if re.search(r"\[\s*[^]]*\*[^]]*\]", body):
        return None
    tokens: list[tuple[str, ...]] = []
    pos = 0
    while pos < len(body):
        if body[pos] == ",":
            return None
        m = _NODE_RE.match(body, pos)
        if m:
            tokens.append(("node", m.group(1), m.group(2), m.group(3)))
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


def parse_linear_match_path(cypher: str) -> LinearMatchPath | None:
    """First ``MATCH`` clause as one comma-free path, or ``None`` if unsupported."""
    if not cypher or cypher.upper().count("MATCH") != 1:
        return None
    match = _MATCH_BODY_RE.search(cypher)
    if not match:
        return None
    tokens = _tokenize_match_body(match.group(1).strip())
    if not tokens:
        return None

    nodes: list[PathNode] = []
    edges: list[PathEdge] = []
    for tok in tokens:
        if tok[0] == "node":
            props = tok[3] if len(tok) > 3 else None
            nodes.append(PathNode(var=tok[1], label=tok[2], properties=props))
        elif tok[0] in ("out", "in"):
            if not nodes:
                return None
            edges.append(PathEdge(rel_type=tok[1], direction=tok[0]))
    if len(nodes) < 2 or len(edges) != len(nodes) - 1:
        return None

    where = _parse_match_where(cypher)
    return_m = _RETURN_RE.search(cypher)
    if not return_m:
        return None
    return_clause = return_m.group(1).strip()
    return LinearMatchPath(
        nodes=tuple(nodes),
        edges=tuple(edges),
        where=where,
        return_clause=return_clause,
    )


def format_match_segment(
    nodes: tuple[PathNode, ...],
    edges: tuple[PathEdge, ...],
) -> str:
    """Rebuild ``MATCH`` for a contiguous sub-path."""
    if len(nodes) < 2 or len(edges) != len(nodes) - 1:
        raise ValueError("invalid segment")
    def _node_pattern(node: PathNode) -> str:
        base = f"({node.var}:{node.label}"
        if node.properties:
            return f"{base}{node.properties})"
        return f"{base})"

    parts: list[str] = [_node_pattern(nodes[0])]
    for i, edge in enumerate(edges):
        nxt = nodes[i + 1]
        if edge.direction == "out":
            parts.append(f"-[:{edge.rel_type}]->{_node_pattern(nxt)}")
        else:
            parts.append(f"<-[:{edge.rel_type}]-{_node_pattern(nxt)}")
    return "MATCH " + "".join(parts)


_CYPHER_KEYWORDS = frozenset(
    {
        "AND",
        "OR",
        "NOT",
        "XOR",
        "IN",
        "AS",
        "IS",
        "NULL",
        "TRUE",
        "FALSE",
        "DISTINCT",
        "COUNT",
        "SUM",
        "AVG",
        "MIN",
        "MAX",
        "COLLECT",
        "DATE",
        "DATETIME",
        "WHERE",
        "RETURN",
        "MATCH",
        "WITH",
        "ORDER",
        "BY",
        "LIMIT",
        "SKIP",
        "ASC",
        "DESC",
        "CASE",
        "WHEN",
        "THEN",
        "ELSE",
        "END",
        "UNION",
        "ALL",
        "SHORTEST",
        "PATH",
    }
)


def variables_in_clause(clause: str | None) -> set[str]:
    """Variables referenced as ``var.prop`` (legacy helper)."""
    if not clause:
        return set()
    return set(_VAR_REF_RE.findall(clause))


def variables_in_expression(expr: str | None) -> set[str]:
    """Cypher variables in an expression (``var.prop`` and bare ``var``)."""
    if not expr:
        return set()
    found = set(variables_in_clause(expr))
    stripped = re.sub(r"'[^']*'|\"[^\"]*\"", "", expr)
    stripped = re.sub(r"\b[A-Za-z_]\w*\.[A-Za-z_]\w*", " ", stripped)
    stripped = re.sub(r"\s+AS\s+[A-Za-z_]\w*\b", " ", stripped, flags=re.IGNORECASE)
    for match in re.finditer(r"\b([A-Za-z_]\w*)\b", stripped):
        word = match.group(1)
        if word.upper() in _CYPHER_KEYWORDS:
            continue
        found.add(word)
    return found


def split_return_items(return_clause: str) -> list[str]:
    """Split ``RETURN`` projections on commas outside parentheses."""
    items: list[str] = []
    depth = 0
    start = 0
    for idx, ch in enumerate(return_clause):
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
        elif ch == "," and depth == 0:
            piece = return_clause[start:idx].strip()
            if piece:
                items.append(piece)
            start = idx + 1
    tail = return_clause[start:].strip()
    if tail:
        items.append(tail)
    return items


def parse_return_clause(return_clause: str) -> tuple[bool, list[str]]:
    """``RETURN DISTINCT a, b`` → ``(True, ['a', 'b'])``."""
    clause = return_clause.strip()
    distinct = False
    upper = clause.upper()
    if upper.startswith("DISTINCT "):
        distinct = True
        clause = clause[len("DISTINCT ") :].strip()
    items: list[str] = []
    for raw in split_return_items(clause):
        item = raw.strip()
        if item.upper().startswith("DISTINCT "):
            distinct = True
            item = item[len("DISTINCT ") :].strip()
        if item:
            items.append(item)
    return distinct, items


def format_return_clause(*, distinct: bool, items: list[str]) -> str:
    body = ", ".join(items)
    if distinct:
        return f"RETURN DISTINCT {body}"
    return f"RETURN {body}"


def _has_with_clause(cypher: str) -> bool:
    return bool(re.search(r"\bWITH\b", cypher, flags=re.IGNORECASE))


def _parse_match_where(cypher: str) -> str | None:
    """``WHERE`` on the ``MATCH`` (not the post-``WITH`` filter)."""
    if _has_with_clause(cypher):
        match_where = _MATCH_WHERE_RE.search(cypher)
        return match_where.group(1).strip() if match_where else None
    where_m = _WHERE_RE.search(cypher)
    return where_m.group(1).strip() if where_m else None


def parse_with_clause(cypher: str) -> WithClause | None:
    """First ``WITH`` projection list and optional following ``WHERE``."""
    body_m = _WITH_BODY_RE.search(cypher)
    if not body_m:
        return None
    body = body_m.group(1).strip()
    if not body:
        return None
    items = tuple(split_return_items(body))
    where_m = _WITH_WHERE_RE.search(cypher)
    where = where_m.group(1).strip() if where_m else None
    return WithClause(items=items, where=where)


def expression_has_aggregate(expr: str) -> bool:
    return bool(_AGG_FN_RE.search(expr))


def parse_aggregate_expr(item: str) -> AggregateExpr | None:
    """``SUM(c.value) AS total`` → :class:`AggregateExpr`."""
    stripped = item.strip()
    alias: str | None = None
    as_m = re.search(r"\s+AS\s+(\w+)\s*$", stripped, flags=re.IGNORECASE)
    if as_m:
        alias = as_m.group(1)
        stripped = stripped[: as_m.start()].strip()
    agg_m = _AGG_FN_RE.search(stripped)
    if not agg_m:
        return None
    return AggregateExpr(fn=agg_m.group(1).upper(), inner=agg_m.group(2).strip(), alias=alias)


_ORDER_BY_RE = re.compile(
    r"\bORDER\s+BY\b(.+?)(?:\bLIMIT\b|\bUNION\b|$)",
    re.IGNORECASE | re.DOTALL,
)
_LIMIT_RE = re.compile(r"\bLIMIT\s+(\d+)\b", re.IGNORECASE)


def parse_order_limit_clause(cypher: str) -> OrderLimitClause | None:
    """Parse trailing ``ORDER BY`` / ``LIMIT`` from a Cypher string."""
    order_m = _ORDER_BY_RE.search(cypher)
    limit_m = _LIMIT_RE.search(cypher)
    if not order_m and not limit_m:
        return None
    order_by: list[tuple[str, str]] = []
    if order_m:
        for raw in split_return_items(order_m.group(1).strip()):
            piece = raw.strip()
            if not piece:
                continue
            parts = piece.rsplit(None, 1)
            if len(parts) == 2 and parts[1].upper() in ("ASC", "DESC"):
                order_by.append((parts[0], parts[1].upper()))
            else:
                order_by.append((piece, "ASC"))
    limit = int(limit_m.group(1)) if limit_m else None
    if not order_by and limit is None:
        return None
    return OrderLimitClause(order_by=tuple(order_by), limit=limit)


def parse_having_predicate(where: str | None) -> dict[str, Any] | None:
    """Parse simple ``alias op number`` filters (e.g. ``total > 2000000``)."""
    if not where:
        return None
    clause = where.strip()
    for op in (">=", "<=", "!=", "<>", ">", "<", "="):
        if op in ("<>", "!="):
            pattern = rf"^(\w+)\s*(?:<>|!=)\s*(-?\d+(?:\.\d+)?)\s*$"
        else:
            pattern = rf"^(\w+)\s*{re.escape(op)}\s*(-?\d+(?:\.\d+)?)\s*$"
        m = re.match(pattern, clause, flags=re.IGNORECASE)
        if m:
            value: int | float = float(m.group(2))
            if value.is_integer():
                value = int(value)
            return {"column": m.group(1), "operator": op, "value": value}
    return None
