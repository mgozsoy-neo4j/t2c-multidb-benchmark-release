"""Render each shard: native labels + one bridge leg per cross-shard edge on the smaller partition."""

from __future__ import annotations

from dataclasses import dataclass

from t2c_multidb_common.data_types import (
    MultiDbShard,
    NodeLabel,
    Schema,
    SchemaRelationship,
    ShardId,
    ShardPair,
    SynonymGroup,
)
from t2c_multidb_common.schema_ops.properties import (
    slice_node_properties,
    slice_relationship_properties,
)
from t2c_multidb_repartition.schema_ops.synonyms import build_label_2_canonical, same_synonym_group


@dataclass(frozen=True)
class ShardSliceResult:
    """Per-partition schemas after bridge rendering (no explicit federation metadata)."""

    shardid_2_schema: dict[ShardId, Schema]


def _member_count_by_shard(shards: list[MultiDbShard]) -> dict[ShardId, int]:
    return {shard.shard_id: len(shard.member_nodes) for shard in shards}


def _bridge_host_shard(
    shardid_a: ShardId,
    shardid_b: ShardId,
    member_count: dict[ShardId, int],
) -> ShardId:
    """Partition that receives the bridge leg: fewer native ``member_nodes``, then ``db_N`` id."""
    count_a = member_count[shardid_a]
    count_b = member_count[shardid_b]
    if count_a < count_b:
        return shardid_a
    if count_b < count_a:
        return shardid_b
    return min(shardid_a, shardid_b)


def _borrowed_endpoint(
    rel: SchemaRelationship,
    host_shard_id: ShardId,
    endpoint_a: ShardId,
    endpoint_b: ShardId,
) -> NodeLabel:
    """Label on the other partition, copied onto the bridge host for join discovery."""
    if host_shard_id == endpoint_a:
        return rel.target
    return rel.source


def _classify_relationships(
    schema: Schema,
    shards: list[MultiDbShard],
    label_2_canonical: dict[NodeLabel, NodeLabel],
) -> tuple[dict[ShardId, list[SchemaRelationship]], dict[ShardId, set[NodeLabel]]]:
    """Intra-shard rels locally; each cross-shard rel bridged on the **smaller** partition.

    The smaller partition (by native ``member_nodes`` count) keeps the relationship and
    borrows the foreign endpoint. Ties break on sorted ``shard_id``. This avoids growing
    the large partition's schema and reduces spurious subsumption of small partitions.
    """
    nodeid_2_shardid: dict[NodeLabel, ShardId] = {
        node: shard.shard_id for shard in shards for node in shard.member_nodes
    }
    member_count = _member_count_by_shard(shards)
    seen_pairs: set[ShardPair] = set()
    shardid_2_rels: dict[ShardId, list[SchemaRelationship]] = {
        shard.shard_id: [] for shard in shards
    }
    shardid_2_borrowed: dict[ShardId, set[NodeLabel]] = {
        shard.shard_id: set() for shard in shards
    }
    for rel in schema.relationships:
        shardid_a = nodeid_2_shardid.get(rel.source)
        shardid_b = nodeid_2_shardid.get(rel.target)
        if shardid_a is None or shardid_b is None:
            continue
        if same_synonym_group(rel.source, rel.target, label_2_canonical):
            continue
        if shardid_a == shardid_b:
            shardid_2_rels[shardid_a].append(rel)
            continue
        pair = frozenset({shardid_a, shardid_b})
        if pair in seen_pairs:
            continue
        seen_pairs.add(pair)
        host = _bridge_host_shard(shardid_a, shardid_b, member_count)
        shardid_2_rels[host].append(rel)
        shardid_2_borrowed[host].add(
            _borrowed_endpoint(rel, host, shardid_a, shardid_b)
        )
    return shardid_2_rels, shardid_2_borrowed


def _synonym_groups_for_shard_labels(
    schema: Schema,
    shard_labels: set[NodeLabel],
) -> SynonymGroup:
    return {
        canonical: members
        for canonical, members in schema.synonym_groups.items()
        if all(member in shard_labels for member in members)
    }


def _render_per_shard_schemas(
    schema: Schema,
    shards: list[MultiDbShard],
    shardid_2_rels: dict[ShardId, list[SchemaRelationship]],
    shardid_2_borrowed: dict[ShardId, set[NodeLabel]],
) -> dict[ShardId, Schema]:
    """Native labels ∪ borrowed bridge endpoints, in declaration order."""
    shardid_2_schema: dict[ShardId, Schema] = {}
    for shard in shards:
        sid = shard.shard_id
        shard_labels: list[NodeLabel] = []
        for label in schema.node_labels:
            if label in shard.member_nodes or label in shardid_2_borrowed[sid]:
                shard_labels.append(label)
        label_set = set(shard_labels)
        rels = tuple(shardid_2_rels[sid])
        shardid_2_schema[sid] = Schema(
            node_labels=tuple(shard_labels),
            relationships=rels,
            synonym_groups=_synonym_groups_for_shard_labels(schema, label_set),
            node_properties=slice_node_properties(schema, label_set),
            relationship_properties=slice_relationship_properties(schema, rels),
        )
    return shardid_2_schema


def _prune_redundant_shards(
    shardid_2_schema: dict[ShardId, Schema],
) -> dict[ShardId, Schema]:
    """Drop shards whose rendered labels+rels (including bridge legs) are covered elsewhere.

    After asymmetric bridge rendering, a partition that only exists as a borrowed
    endpoint on another partition's schema is removed.
    """
    if len(shardid_2_schema) < 2:
        return shardid_2_schema
    shardid_2_schema = dict(shardid_2_schema)
    while len(shardid_2_schema) > 1:
        label_2_shardids: dict[NodeLabel, set[ShardId]] = {}
        rel_2_shardids: dict[SchemaRelationship, set[ShardId]] = {}
        for shardid, shard_schema in shardid_2_schema.items():
            for label in shard_schema.node_labels:
                label_2_shardids.setdefault(label, set()).add(shardid)
            for rel in shard_schema.relationships:
                rel_2_shardids.setdefault(rel, set()).add(shardid)

        redundant_shardids: list[ShardId] = []
        for shardid, shard_schema in shardid_2_schema.items():
            labels_covered_elsewhere = all(
                label_2_shardids[label] - {shardid}
                for label in shard_schema.node_labels
            )
            rels_covered_elsewhere = all(
                rel_2_shardids[rel] - {shardid}
                for rel in shard_schema.relationships
            )
            if labels_covered_elsewhere and rels_covered_elsewhere:
                redundant_shardids.append(shardid)
        if not redundant_shardids:
            break
        redundant_shardids.sort(key=lambda sid: (len(shardid_2_schema[sid].node_labels), sid))
        del shardid_2_schema[redundant_shardids[0]]
    return shardid_2_schema


def slice_schema_per_edge_shard(
    schema: Schema,
    shards: list[MultiDbShard],
) -> ShardSliceResult:
    """Edge-based (overlapping-node) partition: shared nodes, rels local to each shard."""
    shardid_2_schema: dict[ShardId, Schema] = {}
    for shard in shards:
        nodes = shard.member_nodes
        shard_labels = tuple(label for label in schema.node_labels if label in nodes)
        shard_relationships = tuple(
            r for r in schema.relationships
            if r.source in nodes and r.target in nodes
        )
        shardid_2_schema[shard.shard_id] = Schema(
            node_labels=shard_labels,
            relationships=shard_relationships,
            node_properties=slice_node_properties(schema, nodes),
            relationship_properties=slice_relationship_properties(schema, shard_relationships),
        )
    return ShardSliceResult(shardid_2_schema=shardid_2_schema)


def slice_schema_per_shard(
    schema: Schema,
    shards: list[MultiDbShard],
    *,
    label_2_canonical: dict[NodeLabel, NodeLabel] | None = None,
) -> ShardSliceResult:
    """Render shards with asymmetric bridge legs (smaller partition carries cross-shard rel)."""
    if label_2_canonical is None:
        label_2_canonical = build_label_2_canonical(schema)
    shardid_2_rels, shardid_2_borrowed = _classify_relationships(
        schema, shards, label_2_canonical
    )
    rendered = _render_per_shard_schemas(schema, shards, shardid_2_rels, shardid_2_borrowed)
    return ShardSliceResult(shardid_2_schema=_prune_redundant_shards(rendered))
