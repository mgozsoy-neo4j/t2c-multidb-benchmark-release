"""Build multi-db training rows and partitioned input rows from a layout."""

from __future__ import annotations

from typing import Any

from t2c_multidb_common.data_types import (
    InputSingleDbFieldMap,
    InputSingleDbSample,
    NodeLabel,
    OutputMultiDbSample,
    PartitionLayout,
    Schema,
    ShardId,
)
from t2c_multidb_repartition.enrich.overlaps import find_cross_shard_overlaps
from t2c_multidb_repartition.schema_ops.routing import (
    CYPHER_LABEL_RE,
    native_partitions_for_cypher,
    route_shards,
)
from t2c_multidb_repartition.schema_ops.shard_render import (
    slice_schema_per_edge_shard,
    slice_schema_per_shard,
)
from t2c_multidb_repartition.schema_ops.synonyms import build_label_2_canonical, build_label_2_synonyms


def partition_database_alias(base_name: str, shard_id: ShardId) -> str:
    """``Financial_Payment`` + ``db_0`` → ``Financial_Payment_db_0``."""
    return f"{base_name}_{shard_id}"


def _cypher_label_set(
    cypher: str | None,
    label_2_synonyms: dict[NodeLabel, list[NodeLabel]],
) -> set[NodeLabel]:
    if not cypher:
        return set()
    labels: set[NodeLabel] = set(CYPHER_LABEL_RE.findall(cypher))
    expanded: set[NodeLabel] = set(labels)
    for label in labels:
        expanded.update(label_2_synonyms.get(label, []))
    return expanded


def _filter_overlaps_for_query(
    overlaps: list,
    query_labels: set[NodeLabel],
) -> list:
    if not query_labels:
        return []
    return [o for o in overlaps if set(o.equivalent_labels) & query_labels]


def _resolve_row_shard_context(
    layout: PartitionLayout,
    example: InputSingleDbSample,
    fm: InputSingleDbFieldMap,
    default_shardid_2_schema: dict[ShardId, Schema],
    default_overlaps: list,
    layout_label_2_canonical: dict[NodeLabel, str],
    layout_label_2_synonyms: dict[NodeLabel, list[NodeLabel]],
    label_2_primary_shardid: dict[NodeLabel, ShardId],
    *,
    use_layout_rendering: bool = False,
) -> tuple[
    dict[ShardId, Schema],
    list,
    dict[NodeLabel, str],
    dict[NodeLabel, list[NodeLabel]],
    list[ShardId],
    list[ShardId],
]:
    """Shared per-row routing: ``partition_shardids`` (min-cover), ``native_shardids`` (data homes)."""
    row = example.raw
    cypher_raw = row.get(fm.ground_truth_cypher)
    cypher = None if cypher_raw is None else str(cypher_raw)
    per_row_schema_raw = row.get(fm.graph_schema)
    if per_row_schema_raw is None or use_layout_rendering:
        shardid_2_schema = default_shardid_2_schema
        cross_shard_overlaps = default_overlaps
        label_2_canonical = layout_label_2_canonical
        label_2_synonyms = layout_label_2_synonyms
    else:
        row_schema = Schema.model_validate(per_row_schema_raw)
        inherited_synonym_groups = layout.overall_graph_schema.synonym_groups
        row_labels = set(row_schema.node_labels)
        applicable_synonym_groups = {
            canonical: synonyms
            for canonical, synonyms in inherited_synonym_groups.items()
            if all(member in row_labels for member in synonyms)
        }
        effective_schema = Schema(
            node_labels=row_schema.node_labels,
            relationships=row_schema.relationships,
            synonym_groups=applicable_synonym_groups,
        )
        label_2_canonical = build_label_2_canonical(effective_schema)
        label_2_synonyms = build_label_2_synonyms(effective_schema)
        if layout.overlapping_shards:
            slice_result = slice_schema_per_edge_shard(effective_schema, layout.shards)
        else:
            slice_result = slice_schema_per_shard(
                effective_schema, layout.shards, label_2_canonical=label_2_canonical
            )
        shardid_2_schema = slice_result.shardid_2_schema
        cross_shard_overlaps = find_cross_shard_overlaps(
            shardid_2_schema, effective_schema, label_2_canonical=label_2_canonical
        )
    query_labels = _cypher_label_set(cypher, label_2_synonyms)
    cross_shard_overlaps = _filter_overlaps_for_query(cross_shard_overlaps, query_labels)
    surviving_shards = [s for s in layout.shards if s.shard_id in shardid_2_schema]
    native_shardids = native_partitions_for_cypher(
        cypher,
        surviving_shards,
        label_2_synonyms=label_2_synonyms,
        label_2_primary_shardid=label_2_primary_shardid,
    )
    native_shardids = [sid for sid in native_shardids if sid in shardid_2_schema]
    partition_shardids = route_shards(
        cypher,
        surviving_shards,
        shardid_2_schema,
        label_2_synonyms=label_2_synonyms,
        label_2_primary_shardid=label_2_primary_shardid,
    )
    partition_shardids = [sid for sid in partition_shardids if sid in shardid_2_schema]
    if not partition_shardids:
        partition_shardids = list(shardid_2_schema)
    return (
        shardid_2_schema,
        cross_shard_overlaps,
        label_2_canonical,
        label_2_synonyms,
        partition_shardids,
        native_shardids,
    )


def _overlap_to_json(overlap: Any, base_name: str) -> dict[str, Any]:
    """Serialize overlap with partition DB names instead of raw ``db_N`` ids."""
    data = overlap.model_dump(mode="json")
    data["partitions"] = [partition_database_alias(base_name, sid) for sid in data["shard_ids"]]
    del data["shard_ids"]
    data["label_by_partition"] = {
        partition_database_alias(base_name, sid): label
        for sid, label in data["label_by_shard"].items()
    }
    del data["label_by_shard"]
    return data


def build_enriched_input_rows(
    layout: PartitionLayout,
    rendered: dict[ShardId, Schema],
    field_map: InputSingleDbFieldMap | None = None,
    *,
    database_key: str | None = None,
    include_overlaps: bool = True,
) -> list[dict[str, Any]]:
    """Build enriched dataset rows (pipeline output, not raw input).

    Preserves ``question``, ``cypher``, ``instance_id``, ``data_source``, etc.
    Drops the monolithic ``schema`` field — use ``database_schemas`` instead.
    Adds ``target_dbs`` (DBs whose rendered schemas are needed for the Cypher —
    min-cover), ``database_schemas`` for those DBs only, and ``cross_shard_overlaps``
    for join keys. Native label homes are computed internally but not written.
    """
    fm = field_map or InputSingleDbFieldMap()
    layout_label_2_canonical = build_label_2_canonical(layout.overall_graph_schema)
    layout_label_2_synonyms = build_label_2_synonyms(layout.overall_graph_schema)
    default_shardid_2_schema = rendered
    default_overlaps = find_cross_shard_overlaps(
        default_shardid_2_schema, layout.overall_graph_schema, label_2_canonical=layout_label_2_canonical
    )
    label_2_primary_shardid: dict[NodeLabel, ShardId] = {
        node: shard.shard_id for shard in layout.shards for node in shard.member_nodes
    }
    db_key = database_key or fm.database
    default_base = str(layout.meta.get("database_name") or "graph")

    schema_key = fm.graph_schema
    out: list[dict[str, Any]] = []
    for example in layout.samples:
        row = dict(example.raw)
        row.pop(schema_key, None)
        for drop_key in (db_key, "database_reference_alias", "database"):
            if drop_key:
                row.pop(drop_key, None)
        base = example.row.database_name(db_key) or default_base
        shardid_2_schema, cross_shard_overlaps, _, _, partition_ids, _native_ids = (
            _resolve_row_shard_context(
                layout,
                example,
                fm,
                default_shardid_2_schema,
                default_overlaps,
                layout_label_2_canonical,
                layout_label_2_synonyms,
                label_2_primary_shardid,
                use_layout_rendering=True,
            )
        )
        row["target_dbs"] = [
            partition_database_alias(base, sid) for sid in partition_ids
        ]
        row["database_schemas"] = {
            partition_database_alias(base, sid): shardid_2_schema[sid].model_dump(mode="json")
            for sid in partition_ids
            if sid in shardid_2_schema
        }
        if include_overlaps and cross_shard_overlaps:
            row["cross_shard_overlaps"] = [_overlap_to_json(o, base) for o in cross_shard_overlaps]
        out.append(row)
    return out


def build_partitioned_input_rows(
    layout: PartitionLayout,
    rendered: dict[ShardId, Schema],
    field_map: InputSingleDbFieldMap | None = None,
    *,
    database_key: str | None = None,
) -> list[dict[str, Any]]:
    """Deprecated: use :func:`build_enriched_input_rows`."""
    return build_enriched_input_rows(
        layout, rendered, field_map, database_key=database_key, include_overlaps=False
    )


def build_train_examples(
    layout: PartitionLayout,
    field_map: InputSingleDbFieldMap | None = None,
) -> tuple[list[OutputMultiDbSample], dict[ShardId, Schema]]:
    """Build per-row training examples + the layout's rendered per-shard schemas."""
    fm = field_map or InputSingleDbFieldMap()
    layout_label_2_canonical = build_label_2_canonical(layout.overall_graph_schema)
    layout_label_2_synonyms = build_label_2_synonyms(layout.overall_graph_schema)
    if layout.overlapping_shards:
        slice_result = slice_schema_per_edge_shard(
            layout.overall_graph_schema, layout.shards
        )
    else:
        slice_result = slice_schema_per_shard(
            layout.overall_graph_schema, layout.shards, label_2_canonical=layout_label_2_canonical
        )
    default_shardid_2_schema = slice_result.shardid_2_schema
    default_overlaps = find_cross_shard_overlaps(
        default_shardid_2_schema, layout.overall_graph_schema, label_2_canonical=layout_label_2_canonical
    )
    label_2_primary_shardid: dict[NodeLabel, ShardId] = {
        node: shard.shard_id for shard in layout.shards for node in shard.member_nodes
    }

    train_examples: list[OutputMultiDbSample] = []
    for example in layout.samples:
        row = example.raw
        question = str(row.get(fm.question, "") or "")
        shardid_2_schema, cross_shard_overlaps, _, _, partition_ids, _ = _resolve_row_shard_context(
            layout,
            example,
            fm,
            default_shardid_2_schema,
            default_overlaps,
            layout_label_2_canonical,
            layout_label_2_synonyms,
            label_2_primary_shardid,
        )
        cypher_raw = row.get(fm.ground_truth_cypher)
        cypher = None if cypher_raw is None else str(cypher_raw)
        train_examples.append(
            OutputMultiDbSample(
                question=question,
                ground_truth_cypher=cypher,
                target_related_shard_ids=partition_ids,
                database_schemas=shardid_2_schema,
                cross_shard_overlaps=cross_shard_overlaps,
            )
        )
    return train_examples, default_shardid_2_schema
