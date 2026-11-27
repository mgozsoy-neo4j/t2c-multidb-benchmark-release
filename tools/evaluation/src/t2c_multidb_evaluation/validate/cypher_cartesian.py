"""Reject MATCH patterns that would cartesian-explode on Neo4j before execution."""

from __future__ import annotations

import re

_MATCH_CLAUSE = re.compile(
    r"\bMATCH\b\s+(.+?)(?=\s+\b(?:OPTIONAL\s+MATCH|MATCH|WHERE|WITH|RETURN|UNWIND|CALL)\b|$)",
    re.I | re.S,
)
_HOP = re.compile(r"-\[|\]-|\)\s*<?-+>?\s*\(")
_VAR = re.compile(r"\(\s*([A-Za-z_]\w*)\b|\[\s*([A-Za-z_]\w*)\s*:")


def _split_top_level_commas(pattern: str) -> list[str]:
    parts: list[str] = []
    depth_paren = 0
    depth_brack = 0
    start = 0
    for i, char in enumerate(pattern):
        if char == "(":
            depth_paren += 1
        elif char == ")":
            depth_paren -= 1
        elif char == "[":
            depth_brack += 1
        elif char == "]":
            depth_brack -= 1
        elif char == "," and depth_paren == 0 and depth_brack == 0:
            piece = pattern[start:i].strip()
            if piece:
                parts.append(piece)
            start = i + 1
    tail = pattern[start:].strip()
    if tail:
        parts.append(tail)
    return parts


def _pattern_vars(pattern: str) -> set[str]:
    found: set[str] = set()
    for node_var, rel_var in _VAR.findall(pattern):
        if node_var:
            found.add(node_var)
        if rel_var:
            found.add(rel_var)
    return found


class _UnionFind:
    def __init__(self) -> None:
        self.parent: dict[str, str] = {}

    def add(self, item: str) -> None:
        self.parent.setdefault(item, item)

    def find(self, item: str) -> str:
        self.add(item)
        while self.parent[item] != item:
            self.parent[item] = self.parent[self.parent[item]]
            item = self.parent[item]
        return item

    def union(self, left: str, right: str) -> None:
        root_left, root_right = self.find(left), self.find(right)
        if root_left != root_right:
            self.parent[root_right] = root_left


def disconnected_match_cartesian(cypher: str) -> str | None:
    """Return an error if MATCH pieces do not share variables (cartesian product)."""
    uf = _UnionFind()
    for clause in _MATCH_CLAUSE.finditer(cypher):
        for piece in _split_top_level_commas(clause.group(1)):
            vars_i = _pattern_vars(piece)
            if not vars_i:
                continue
            for var in vars_i:
                uf.add(var)
            if _HOP.search(piece):
                first = next(iter(vars_i))
                for var in vars_i:
                    uf.union(first, var)
    if len(uf.parent) < 2:
        return None
    roots = {uf.find(var) for var in uf.parent}
    if len(roots) < 2:
        return None
    return "disconnected MATCH patterns build a cartesian product"
