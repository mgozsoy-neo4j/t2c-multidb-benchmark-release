"""Validate sub-cypher property references against row database_schemas."""

from __future__ import annotations

import re
from typing import Any

from t2c_multidb_common.synthetic.cross_db.cypher_types import (
    NUMERIC_COMPARE_PATTERN,
    is_float_type,
    is_integer_type,
    normalize_property_type,
)

JsonSchema = dict[str, Any]

_MATCH_BINDING = re.compile(r"\(\s*([A-Za-z_]\w*)\s*:\s*([A-Za-z_]\w*)\s*\)")
_PROPERTY_REF = re.compile(r"\b([A-Za-z_]\w*)\.([A-Za-z_]\w*)\b")
_REL_BRACKET = re.compile(r"\[\s*([^\]]+)\s*\]")


def _schema_for_alias(row: dict[str, Any], alias: str) -> JsonSchema | None:
    raw = row.get("database_schemas")
    if not isinstance(raw, dict):
        return None
    schema = raw.get(alias)
    return schema if isinstance(schema, dict) else None


def _label_properties(schema: JsonSchema, label: str) -> set[str]:
    node_props = schema.get("node_properties")
    if not isinstance(node_props, dict):
        return set()
    props = node_props.get(label)
    if not isinstance(props, (list, tuple)):
        return set()
    return {str(p) for p in props}


def _known_labels(schema: JsonSchema) -> set[str]:
    labels = schema.get("node_labels")
    if not isinstance(labels, (list, tuple)):
        return set()
    return {str(label) for label in labels}


def _known_relationship_types(schema: JsonSchema) -> set[str]:
    out: set[str] = set()
    rel_props = schema.get("relationship_properties")
    if isinstance(rel_props, dict):
        out.update(str(k) for k in rel_props)
    relationships = schema.get("relationships")
    if isinstance(relationships, list):
        for rel in relationships:
            if isinstance(rel, dict) and rel.get("type"):
                out.add(str(rel["type"]))
    return out


_LIST_SLICE = re.compile(r"^\d*\.\.\d*$")
_INT_INDEX = re.compile(r"^\d+$")
_REL_TYPE_NAME = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_REL_MAP = re.compile(r"\{[^{}]*\}")
_REL_VARLEN = re.compile(r"\*\s*\d*(?:\.\.\d*)?")


def _relationship_types_in_bracket(content: str) -> list[str]:
    raw = content.strip()
    # ``collect(x)[..10]`` / ``xs[0]`` are list access, not relationships.
    if _LIST_SLICE.fullmatch(raw) or _INT_INDEX.fullmatch(raw):
        return []
    # ``IN ['France', 'England']`` / ``IN ["UK"]`` are list literals.
    if raw.startswith(("'", '"')):
        return []
    raw = _REL_MAP.sub("", raw)
    raw = _REL_VARLEN.sub("", raw).strip()
    out: list[str] = []
    for part in raw.split("|"):
        token = part.strip()
        if not token:
            continue
        if token.startswith(":"):
            token = token[1:].strip()
        elif ":" in token:
            # ``-[r:RATED]->`` bind variable + relationship type
            token = token.split(":", 1)[1].strip()
        if _REL_TYPE_NAME.fullmatch(token):
            out.append(token)
    return out


def union_row_schemas(row: dict[str, Any]) -> JsonSchema | None:
    """Full-graph schema for monolithic Cypher checks (``schema`` or union of shards)."""
    top = row.get("schema")
    if isinstance(top, dict) and top.get("node_labels"):
        return top

    raw = row.get("database_schemas")
    if not isinstance(raw, dict) or not raw:
        return None

    merged: JsonSchema = {
        "node_labels": [],
        "relationships": [],
        "node_properties": {},
        "relationship_properties": {},
    }
    seen_labels: set[str] = set()
    seen_rels: set[tuple[str, str, str]] = set()

    for schema in raw.values():
        if not isinstance(schema, dict):
            continue
        for label in schema.get("node_labels") or []:
            label_str = str(label)
            if label_str not in seen_labels:
                merged["node_labels"].append(label_str)
                seen_labels.add(label_str)
        for rel in schema.get("relationships") or []:
            if not isinstance(rel, dict):
                continue
            key = (str(rel.get("source", "")), str(rel.get("type", "")), str(rel.get("target", "")))
            if key not in seen_rels:
                merged["relationships"].append(
                    {"source": key[0], "type": key[1], "target": key[2]}
                )
                seen_rels.add(key)
        node_props = schema.get("node_properties")
        if isinstance(node_props, dict):
            for label, props in node_props.items():
                if not isinstance(props, list):
                    continue
                bucket = merged.setdefault("node_properties", {})
                existing = set(bucket.setdefault(str(label), []))
                for prop in props:
                    prop_str = str(prop)
                    if prop_str not in existing:
                        bucket[str(label)].append(prop_str)
                        existing.add(prop_str)
        node_types = schema.get("node_property_types")
        if isinstance(node_types, dict):
            type_bucket = merged.setdefault("node_property_types", {})
            for label, props in node_types.items():
                if not isinstance(props, dict):
                    continue
                label_bucket = type_bucket.setdefault(str(label), {})
                for prop, typ in props.items():
                    if isinstance(prop, str) and isinstance(typ, str):
                        label_bucket[prop] = typ
        rel_props = schema.get("relationship_properties")
        if isinstance(rel_props, dict):
            for rel_type, props in rel_props.items():
                if not isinstance(props, list):
                    continue
                bucket = merged.setdefault("relationship_properties", {})
                existing = set(bucket.setdefault(str(rel_type), []))
                for prop in props:
                    prop_str = str(prop)
                    if prop_str not in existing:
                        bucket[str(rel_type)].append(prop_str)
                        existing.add(prop_str)

    return merged if merged.get("node_labels") else None


def _property_types_for_label(schema: JsonSchema, label: str) -> dict[str, str]:
    node_types = schema.get("node_property_types")
    if not isinstance(node_types, dict):
        return {}
    props = node_types.get(label)
    if not isinstance(props, dict):
        return {}
    return {str(k): str(v) for k, v in props.items()}


def validate_numeric_property_filters(
    cypher: str,
    schema: JsonSchema,
    *,
    bindings: dict[str, str] | None = None,
) -> list[str]:
    """Flag numeric comparisons that disagree with declared property types."""
    if bindings is None:
        bindings = dict(_MATCH_BINDING.findall(cypher))
    errors: list[str] = []
    for match in NUMERIC_COMPARE_PATTERN.finditer(cypher):
        var = match.group(2)
        prop = match.group("prop")
        if var not in bindings:
            continue
        label = bindings[var]
        declared = normalize_property_type(_property_types_for_label(schema, label).get(prop))
        if not declared:
            continue
        coerced = match.group(1)
        if is_integer_type(declared) or is_float_type(declared):
            if coerced and coerced.startswith("toInteger") and is_integer_type(declared):
                errors.append(f"unnecessary_integer_coercion:{label}.{prop}")
            if coerced and coerced.startswith("toFloat") and is_float_type(declared):
                errors.append(f"unnecessary_float_coercion:{label}.{prop}")
        elif declared == "STRING" and not coerced:
            errors.append(f"numeric_compare_on_string_property:{label}.{prop}")
    return errors


def validate_sub_cypher_against_schema(
    cypher: str,
    schema: JsonSchema,
) -> list[str]:
    """Return human-readable errors for labels/properties not in ``schema``."""
    errors: list[str] = []
    known_labels = _known_labels(schema)
    bindings = dict(_MATCH_BINDING.findall(cypher))

    for _var, label in bindings.items():
        if known_labels and label not in known_labels:
            errors.append(f"unknown_label:{label}")

    for var, prop in _PROPERTY_REF.findall(cypher):
        if var not in bindings:
            continue
        label = bindings[var]
        allowed = _label_properties(schema, label)
        if allowed and prop not in allowed:
            errors.append(f"unknown_property:{label}.{prop}")

    errors.extend(validate_numeric_property_filters(cypher, schema, bindings=bindings))

    known_rels = _known_relationship_types(schema)
    for bracket in _REL_BRACKET.findall(cypher):
        rel_types = _relationship_types_in_bracket(bracket)
        if not rel_types:
            continue
        if known_rels and not any(rel_type in known_rels for rel_type in rel_types):
            errors.append(f"unknown_relationship:{rel_types[0]}")

    return errors


def validate_row_sub_cyphers_schema(row: dict[str, Any]) -> str | None:
    """Validate all sub-cyphers in ``phase2_decomposition`` against ``database_schemas``."""
    dec = row.get("phase2_decomposition")
    if not isinstance(dec, dict):
        return None
    sub_cyphers = dec.get("sub_cyphers")
    if not isinstance(sub_cyphers, dict):
        return None

    for alias, cypher in sub_cyphers.items():
        schema = _schema_for_alias(row, str(alias))
        if schema is None:
            continue
        errors = validate_sub_cypher_against_schema(str(cypher), schema)
        if errors:
            return f"{alias}:{errors[0]}"
    return None


def validate_row_monolithic_cypher_schema(row: dict[str, Any]) -> str | None:
    """Validate ``cypher`` against the row's full source schema."""
    cypher = row.get("cypher")
    if not cypher:
        return None
    schema = union_row_schemas(row)
    if schema is None:
        return None
    errors = validate_sub_cypher_against_schema(str(cypher), schema)
    if errors:
        return errors[0]
    return None
