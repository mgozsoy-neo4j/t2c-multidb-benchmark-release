"""Synonym / canonical-label lookups derived from a Schema."""

from __future__ import annotations

from t2c_multidb_common.data_types import NodeLabel, Schema


def build_label_2_canonical(
    schema: Schema,
) -> dict[NodeLabel, NodeLabel]:
    """Return label to canonical map"""
    label_2_canonical: dict[NodeLabel, NodeLabel] = {}
    for canonical, synonyms in schema.synonym_groups.items():
        for label in synonyms:
            label_2_canonical[label] = canonical
    return label_2_canonical


def build_label_2_synonyms(
    schema: Schema,
) -> dict[NodeLabel, list[NodeLabel]]:
    """Return label to synonyms map"""
    label_2_synonyms: dict[NodeLabel, list[NodeLabel]] = {}
    for synonyms in schema.synonym_groups.values():
        for label in synonyms:
            label_2_synonyms[label] = synonyms
    return label_2_synonyms

def same_synonym_group(
    label_a: NodeLabel,
    label_b: NodeLabel,
    label_2_canonical: dict[NodeLabel, NodeLabel],
) -> bool:
    """True if both labels resolve to the same canonical representative."""
    return label_2_canonical.get(label_a, label_a) == label_2_canonical.get(label_b, label_b)
