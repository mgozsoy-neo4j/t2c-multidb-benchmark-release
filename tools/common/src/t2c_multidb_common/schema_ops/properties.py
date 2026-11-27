"""Node / relationship property maps on :class:`Schema` and shard slicing helpers."""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence

from t2c_multidb_common.data_types import NodeLabel, RelationshipType, Schema, SchemaRelationship

_DEFAULT_JOIN_PROP = "id"


def default_join_property_heuristic(label: str) -> str:
    """Fallback join key when properties are unknown (e.g. ``ASSET`` → ``asset_id``)."""
    base = re.sub(r"[^A-Za-z0-9]+", "_", label.strip()).strip("_").lower()
    if not base:
        return _DEFAULT_JOIN_PROP
    return f"{base}_id"


def join_properties_for_label(
    label: NodeLabel,
    property_names: Sequence[str] | None = None,
) -> list[str]:
    """Join key column names for an overlap label (usually one; list for composite keys)."""
    if not property_names:
        return [default_join_property_heuristic(label)]
    heuristic = default_join_property_heuristic(label)
    names = list(property_names)
    if heuristic in names:
        return [heuristic]
    for name in names:
        if name.endswith("_id"):
            return [name]
    return [names[0]]


def join_property_for_label(
    label: NodeLabel,
    property_names: Sequence[str] | None = None,
) -> str:
    """Primary join key (first of :func:`join_properties_for_label`)."""
    return join_properties_for_label(label, property_names)[0]


def join_properties_from_schemas(
    label: NodeLabel,
    schemas: Mapping[str, Schema | dict] | None,
) -> list[str]:
    """Resolve join keys using the first shard schema that declares ``label`` properties."""
    if schemas:
        for sch in schemas.values():
            if isinstance(sch, Schema):
                props = sch.node_properties.get(label)
            elif isinstance(sch, dict):
                raw = (sch.get("node_properties") or {}).get(label)
                props = tuple(raw) if isinstance(raw, list) else raw
            else:
                continue
            if props:
                return join_properties_for_label(label, props)
    return [default_join_property_heuristic(label)]


def join_property_from_schemas(
    label: NodeLabel,
    schemas: Mapping[str, Schema | dict] | None,
) -> str:
    """Primary join key (first of :func:`join_properties_from_schemas`)."""
    return join_properties_from_schemas(label, schemas)[0]


def slice_node_properties(
    schema: Schema,
    labels: set[NodeLabel] | frozenset[NodeLabel] | Sequence[NodeLabel],
) -> dict[NodeLabel, tuple[str, ...]]:
    if not schema.node_properties:
        return {}
    want = set(labels)
    return {
        label: props
        for label, props in schema.node_properties.items()
        if label in want
    }


def slice_relationship_properties(
    schema: Schema,
    relationships: Sequence[SchemaRelationship],
) -> dict[RelationshipType, tuple[str, ...]]:
    if not schema.relationship_properties:
        return {}
    rel_types = {r.type for r in relationships if r.type}
    return {
        rel_type: props
        for rel_type, props in schema.relationship_properties.items()
        if rel_type in rel_types
    }
