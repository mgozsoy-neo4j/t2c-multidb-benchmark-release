"""Partition-level metrics."""

from __future__ import annotations

from collections.abc import Iterable
from itertools import combinations

from t2c_multidb_common.data_types import MultiDbShard, NodeLabel, Schema, ShardId, InputSingleDbSample
from t2c_multidb_repartition.schema_ops.routing import CYPHER_LABEL_RE, route_labels_to_shardids
from t2c_multidb_repartition.schema_ops.synonyms import build_label_2_synonyms


def multi_db_fraction(
    examples: Iterable[InputSingleDbSample],
    shards: list[MultiDbShard],
    shardid_2_schema: dict[ShardId, Schema] | None = None,
    *,
    cypher_key: str = "cypher",
    schema: Schema | None = None,
) -> dict[str, float | int]:
    """Fraction of examples whose ground-truth Cypher touches >= 2 shards
    after partitioning + pruning.

    With ``shardid_2_schema``, uses rendered-schema min-cover (same as enrich ``partitions``).
    """
    label_2_primary_shardid: dict[NodeLabel, ShardId] = {
        node: shard.shard_id for shard in shards for node in shard.member_nodes
    }
    sorted_shardids = sorted(shardid_2_schema) if shardid_2_schema else None
    label_2_synonyms = build_label_2_synonyms(schema) if schema is not None else {}
    total_examples = 0
    multi_db_examples = 0
    distinct_counts: list[int] = []
    for example in examples:
        cypher = example.raw.get(cypher_key)
        if not isinstance(cypher, str) or not cypher:
            continue
        cypher_labels: set[NodeLabel] = set(CYPHER_LABEL_RE.findall(cypher))
        labels_to_route = set(cypher_labels)
        for label in cypher_labels:
            if label in label_2_synonyms:
                labels_to_route.update(label_2_synonyms[label])
        primary_shardids = route_labels_to_shardids(
            labels_to_route, label_2_primary_shardid, shardid_2_schema, sorted_shardids
        )
        if not primary_shardids:
            continue
        total_examples += 1
        distinct_counts.append(len(primary_shardids))
        if len(primary_shardids) > 1:
            multi_db_examples += 1
    avg = sum(distinct_counts) / len(distinct_counts) if distinct_counts else 0.0
    return {
        "examples_with_known_labels": total_examples,
        "multi_db_examples": multi_db_examples,
        "multi_db_fraction": (multi_db_examples / total_examples) if total_examples else 0.0,
        "avg_shards_per_example": avg,
    }


def _label_primary_shard(
    shards: list[MultiDbShard],
) -> dict[NodeLabel, ShardId]:
    return {node: shard.shard_id for shard in shards for node in shard.member_nodes}


def cross_shard_cooccurrence_pairs(
    shards: list[MultiDbShard],
    hyperedges: list[frozenset[NodeLabel]],
) -> int:
    """Label pairs that co-occur in a query but sit in different native shards (interfaces)."""
    primary = _label_primary_shard(shards)
    interfaces: set[tuple[NodeLabel, NodeLabel]] = set()
    for query_labels in hyperedges:
        assigned = [label for label in query_labels if label in primary]
        for u, v in combinations(sorted(assigned), 2):
            if primary[u] != primary[v]:
                interfaces.add((u, v))
    return len(interfaces)


def capability_decomposition_metrics(
    examples: Iterable[InputSingleDbSample],
    shards: list[MultiDbShard],
    hyperedges: list[frozenset[NodeLabel]],
    *,
    cypher_key: str = "cypher",
    schema: Schema | None = None,
    shardid_2_schema: dict[ShardId, Schema] | None = None,
    schema_label_count: int | None = None,
) -> dict[str, float | int]:
    """Capability-oriented metrics for comparing decomposition strategies.

    - ``local_answerability_fraction`` — queries routable to a single shard
      (inverse of ``multi_db_fraction`` under the same routing rules).
    - ``cross_shard_cooccurrence_pairs`` — query-driven interface count between
      native shard homes (capability boundaries).
    - ``labels_in_workload_fraction`` — schema labels appearing in >=1 hyperedge.
    """
    routing = multi_db_fraction(
        examples,
        shards,
        shardid_2_schema,
        cypher_key=cypher_key,
        schema=schema,
    )
    total_labels = schema_label_count
    if total_labels is None and schema is not None:
        total_labels = len(schema.node_labels)
    labels_in_workload: set[NodeLabel] = {label for q in hyperedges for label in q}
    return {
        **routing,
        "hyperedge_count": len(hyperedges),
        "local_answerability_fraction": 1.0 - float(routing["multi_db_fraction"]),
        "cross_shard_cooccurrence_pairs": cross_shard_cooccurrence_pairs(
            shards, hyperedges
        ),
        "labels_in_workload": len(labels_in_workload),
        "labels_in_schema": total_labels or 0,
        "labels_in_workload_fraction": (
            len(labels_in_workload) / total_labels
            if total_labels
            else 0.0
        ),
    }
