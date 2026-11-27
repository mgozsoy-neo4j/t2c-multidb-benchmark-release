"""Detect entities (labels or synonym groups) that span multiple shards."""

from __future__ import annotations

from t2c_multidb_common.data_types import (
    CrossShardOverlap,
    NodeLabel,
    Schema,
    ShardId,
    SynonymGroup,
)
from t2c_multidb_repartition.schema_ops.synonyms import build_label_2_canonical


def _classify_labels_per_shard(
    shardid_2_schema: dict[ShardId, Schema],
    label_2_canonical: dict[NodeLabel, NodeLabel],
    synonym_groups: SynonymGroup,
) -> tuple[
    dict[NodeLabel, dict[ShardId, NodeLabel]],   # canonical → {shardid: label-it-uses}
    dict[NodeLabel, list[ShardId]],              # label → shards-it-appears-in (non-group labels)
]:
    """Walk shards' labels once; split into synonym-group members vs. standalone."""
    canonical_2_shardid_2_label: dict[NodeLabel, dict[ShardId, NodeLabel]] = {
        canonical: {} for canonical in synonym_groups
    }
    label_2_shardids: dict[NodeLabel, list[ShardId]] = {}
    for shardid, shard_schema in shardid_2_schema.items():
        for label in shard_schema.node_labels:
            canonical = label_2_canonical.get(label)
            if canonical is not None:
                canonical_2_shardid_2_label[canonical][shardid] = label
            else:
                label_2_shardids.setdefault(label, []).append(shardid)
    return canonical_2_shardid_2_label, label_2_shardids


def _make_duplicate_label_overlaps(
    label_2_shardids: dict[NodeLabel, list[ShardId]],
) -> list[CrossShardOverlap]:
    """Emit one overlap per label that appears in 2+ shards."""
    overlaps: list[CrossShardOverlap] = []
    for label, shardids in sorted(label_2_shardids.items()):
        if len(shardids) <= 1:
            continue
        sorted_ids = sorted(shardids)
        overlaps.append(
            CrossShardOverlap(
                kind="duplicate_label",
                equivalent_labels=[label],
                shard_ids=sorted_ids,
                label_by_shard={sid: label for sid in sorted_ids},
            )
        )
    return overlaps


def _make_synonym_group_overlaps(
    canonical_2_shardid_2_label: dict[NodeLabel, dict[ShardId, NodeLabel]],
    synonym_groups: SynonymGroup,
) -> list[CrossShardOverlap]:
    """Emit one overlap per synonym group whose members span 2+ shards."""
    overlaps: list[CrossShardOverlap] = []
    for canonical in sorted(synonym_groups):
        shardid_2_label = canonical_2_shardid_2_label[canonical]
        if len(shardid_2_label) <= 1:
            continue
        overlaps.append(
            CrossShardOverlap(
                kind="synonym_group",
                equivalent_labels=synonym_groups[canonical],
                shard_ids=sorted(shardid_2_label),
                label_by_shard=dict(sorted(shardid_2_label.items())),
            )
        )
    return overlaps


def find_cross_shard_overlaps(
    shardid_2_schema: dict[ShardId, Schema],
    schema: Schema,
    *,
    label_2_canonical: dict[NodeLabel, NodeLabel] | None = None,
) -> list[CrossShardOverlap]:
    """Entities (labels or synonym groups) that span multiple shards.

    Two kinds emitted in this order (deterministic):

    - ``duplicate_label`` — same label string in 2+ shards
    - ``synonym_group`` — group's members split across shards
    """
    if label_2_canonical is None:
        label_2_canonical = build_label_2_canonical(schema)
    canonical_2_shardid_2_label, label_2_shardids = _classify_labels_per_shard(
        shardid_2_schema, label_2_canonical, schema.synonym_groups
    )
    return [
        *_make_duplicate_label_overlaps(label_2_shardids),
        *_make_synonym_group_overlaps(canonical_2_shardid_2_label, schema.synonym_groups),
    ]
