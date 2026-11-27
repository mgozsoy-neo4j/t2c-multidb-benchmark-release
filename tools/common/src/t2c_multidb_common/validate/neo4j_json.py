"""Make Neo4j driver values JSON-serializable (judge caches, logging)."""

from __future__ import annotations

from datetime import date, datetime, time
from typing import Any, cast

JsonRecord = dict[str, Any]

LIST_PREVIEW_LEN = 5


def _is_neo4j_node(value: Any) -> bool:
    if isinstance(value, dict):
        return False
    return hasattr(value, "labels") and callable(getattr(value, "items", None))


def _is_neo4j_relationship(value: Any) -> bool:
    if isinstance(value, dict):
        return False
    return (
        hasattr(value, "type")
        and callable(getattr(value, "items", None))
        and not hasattr(value, "labels")
    )


def _is_neo4j_path(value: Any) -> bool:
    return type(value).__name__ == "Path" and hasattr(value, "nodes") and hasattr(value, "relationships")


def neo4j_value_to_json(
    value: Any,
    *,
    prune_long_lists: bool = True,
    list_preview_len: int = LIST_PREVIEW_LEN,
    _depth: int = 0,
) -> Any:
    """Convert a Cypher result value to a JSON-safe structure."""
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        return value
    if isinstance(value, (datetime, date, time)):
        return value.isoformat()
    if _is_neo4j_node(value):
        return {
            "_neo4j": "Node",
            "labels": sorted(str(x) for x in value.labels),
            "properties": neo4j_record_to_json(
                dict(value.items()),
                prune_long_lists=prune_long_lists,
                list_preview_len=list_preview_len,
            ),
        }
    if _is_neo4j_relationship(value):
        return {
            "_neo4j": "Relationship",
            "type": str(value.type),
            "properties": neo4j_record_to_json(
                dict(value.items()),
                prune_long_lists=prune_long_lists,
                list_preview_len=list_preview_len,
            ),
        }
    if _is_neo4j_path(value):
        return {
            "_neo4j": "Path",
            "nodes": [
                neo4j_value_to_json(
                    n,
                    prune_long_lists=prune_long_lists,
                    list_preview_len=list_preview_len,
                    _depth=_depth + 1,
                )
                for n in value.nodes
            ],
            "relationships": [
                neo4j_value_to_json(
                    r,
                    prune_long_lists=prune_long_lists,
                    list_preview_len=list_preview_len,
                    _depth=_depth + 1,
                )
                for r in value.relationships
            ],
        }
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    if hasattr(value, "iso_format") and callable(value.iso_format):
        try:
            return value.iso_format()
        except Exception:
            pass
    if isinstance(value, (list, tuple)):
        seq = list(value)
        if prune_long_lists and len(seq) > list_preview_len:
            head = [
                neo4j_value_to_json(
                    v,
                    prune_long_lists=prune_long_lists,
                    list_preview_len=list_preview_len,
                    _depth=_depth + 1,
                )
                for v in seq[:list_preview_len]
            ]
            head.append(f"... ({len(seq) - list_preview_len} more items omitted)")
            return head
        return [
            neo4j_value_to_json(
                v,
                prune_long_lists=prune_long_lists,
                list_preview_len=list_preview_len,
                _depth=_depth + 1,
            )
            for v in seq
        ]
    if isinstance(value, dict):
        return neo4j_record_to_json(
            value,
            prune_long_lists=prune_long_lists,
            list_preview_len=list_preview_len,
        )
    if hasattr(value, "isoformat"):
        try:
            return value.isoformat()
        except Exception:
            pass
    if hasattr(value, "items") and callable(value.items):
        try:
            return neo4j_record_to_json(
                dict(cast(Any, value).items()),
                prune_long_lists=prune_long_lists,
                list_preview_len=list_preview_len,
            )
        except Exception:
            pass
    return str(value)


def neo4j_record_to_json(
    record: dict[Any, Any],
    *,
    prune_long_lists: bool = True,
    list_preview_len: int = LIST_PREVIEW_LEN,
) -> JsonRecord:
    return {
        str(k): neo4j_value_to_json(
            v,
            prune_long_lists=prune_long_lists,
            list_preview_len=list_preview_len,
        )
        for k, v in record.items()
    }


def neo4j_records_to_json(
    records: list[JsonRecord] | None,
    *,
    prune_long_lists: bool = True,
    list_preview_len: int = LIST_PREVIEW_LEN,
) -> list[JsonRecord]:
    if not records:
        return []
    return [
        neo4j_record_to_json(
            r,
            prune_long_lists=prune_long_lists,
            list_preview_len=list_preview_len,
        )
        for r in records
    ]
