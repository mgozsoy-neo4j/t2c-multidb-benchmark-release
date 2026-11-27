"""End-to-end orchestration: partition, then enrich."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from t2c_multidb_common.data_types import (
    InputSingleDbSample,
    PartitionLayout,
    OutputMultiDbSample,
    InputSingleDbDataset,
    InputSingleDbFieldMap,
    Schema,
    ShardId,
    SynonymGroup,
)
from t2c_multidb_repartition.enrich.builder import build_enriched_input_rows, build_train_examples
from t2c_multidb_common.json_io import (
    derive_dataset_schema,
    load_enriched_dataset,
    load_partition_intermediate,
    load_partition_plan,
    load_single_db_dataset,
    merge_synonym_groups,
    write_enriched_dataset,
    write_partition_plan,
    write_train_dataset,
)
from t2c_multidb_repartition.partition.metrics import (
    capability_decomposition_metrics,
    multi_db_fraction,
)
from t2c_multidb_repartition.partition.query_hyperedges import query_label_sets
from t2c_multidb_repartition.partition.strategies.base import SplitStrategy
from t2c_multidb_repartition.schema_ops.networkx_graph_schema import schema_to_networkx_graph
from t2c_multidb_repartition.schema_ops.shard_render import slice_schema_per_edge_shard, slice_schema_per_shard

log = logging.getLogger(__name__)


def _shards_overlap(shards: list) -> bool:
    seen: set = set()
    for shard in shards:
        for node in shard.member_nodes:
            if node in seen:
                return True
            seen.add(node)
    return False


def partition_schema(
    dataset: InputSingleDbDataset,
    output_path: Path | str | None,
    strategy: SplitStrategy,
    *,
    schema_key: str = "schema",
    synonym_groups: SynonymGroup | None = None,
    cypher_key: str = "cypher",
    log_prefix: str = "partition",
    extra_meta: dict[str, Any] | None = None,
) -> tuple[PartitionLayout, dict[ShardId, Schema]]:
    """Partition a dataset; optionally write ``partition_plan*.json``. Returns layout + rendered schemas."""
    schema = derive_dataset_schema(dataset, schema_key=schema_key)
    if synonym_groups:
        schema = merge_synonym_groups(schema, synonym_groups)
    shards = strategy.apply(schema_to_networkx_graph(schema))
    overlapping = _shards_overlap(shards)
    slice_result = (
        slice_schema_per_edge_shard(schema, shards)
        if overlapping
        else slice_schema_per_shard(schema, shards)
    )
    rendered = slice_result.shardid_2_schema
    hyperedges = query_label_sets(dataset.samples, cypher_key=cypher_key)
    metric = capability_decomposition_metrics(
        dataset.samples,
        shards,
        hyperedges,
        cypher_key=cypher_key,
        schema=schema,
        schema_label_count=len(schema.node_labels),
    )
    metric_rendered = capability_decomposition_metrics(
        dataset.samples,
        shards,
        hyperedges,
        cypher_key=cypher_key,
        schema=schema,
        shardid_2_schema=rendered,
        schema_label_count=len(schema.node_labels),
    )
    layout = PartitionLayout(
        shards=shards,
        samples=dataset.samples,
        schema=schema,
        overlapping_shards=overlapping,
        meta={
            **dataset.meta,
            **(extra_meta or {}),
            "strategy": type(strategy).__name__,
            "overlapping_shards": overlapping,
            "num_shards_raw": len(shards),
            "num_shards_after_pruning": len(rendered),
            "pruned_shards": sorted(s.shard_id for s in shards if s.shard_id not in rendered),
            "multi_db_fraction_on_input": metric,
            "capability_on_input_native": metric,
            "capability_on_input_rendered": metric_rendered,
        },
    )
    if output_path is not None:
        write_partition_plan(output_path, layout, database_schemas=rendered)
    pruned_note = (
        f" (pruned {len(shards) - len(rendered)} redundant)"
        if len(rendered) != len(shards)
        else ""
    )
    log.info(
        "[%s] strategy=%s shards=%d%s multi_db_fraction=%.3f (%d/%d examples), "
        "avg_shards_per_example=%.2f, local_answerability=%.3f (rendered=%.3f), "
        "interfaces=%d",
        log_prefix,
        type(strategy).__name__,
        len(rendered),
        pruned_note,
        metric["multi_db_fraction"],
        metric["multi_db_examples"],
        metric["examples_with_known_labels"],
        metric["avg_shards_per_example"],
        metric["local_answerability_fraction"],
        metric_rendered["local_answerability_fraction"],
        metric["cross_shard_cooccurrence_pairs"],
    )
    return layout, rendered


def enrich_layout(
    layout: PartitionLayout,
    field_map: InputSingleDbFieldMap | None = None,
    *,
    database_key: str | None = None,
) -> list[dict[str, Any]]:
    """Enrich rows in memory (no file write)."""
    fm = field_map or InputSingleDbFieldMap()
    _, rendered = build_train_examples(layout, fm)
    return build_enriched_input_rows(layout, rendered, fm, database_key=database_key)


def enrich_multi_db(
    layout_path: Path | str,
    output_path: Path | str,
    field_map: InputSingleDbFieldMap | None = None,
    *,
    samples: list[InputSingleDbSample] | None = None,
    input_path: Path | str | None = None,
    enriched_input_path: Path | str | None = None,
    database_key: str | None = None,
    write_legacy_train: bool = False,
    legacy_train_path: Path | str | None = None,
    write_output: bool = True,
    as_array: bool = False,
) -> list[dict[str, Any]]:
    plan_path = Path(layout_path)
    layout, _ = load_partition_plan(plan_path)
    if samples is not None:
        layout.samples = samples
    elif input_path is not None:
        layout.samples = load_single_db_dataset(input_path).samples
    elif enriched_input_path is not None:
        layout.samples = load_enriched_dataset(enriched_input_path).samples
    else:
        legacy = load_partition_intermediate(plan_path)
        if legacy.samples:
            layout.samples = legacy.samples
    if not layout.samples:
        raise ValueError(
            "no input rows for enrich: pass input_path= to the original dataset, "
            "or write multidb_dataset.json beside the plan"
        )

    fm = field_map or InputSingleDbFieldMap()
    enriched_rows = enrich_layout(layout, fm, database_key=database_key)
    if write_output:
        write_enriched_dataset(
            output_path,
            enriched_rows,
            meta={
                "partition_meta": layout.meta,
                "database_key": database_key or fm.database or "database_reference_alias",
                "partition_plan": str(plan_path.resolve()),
            },
            as_array=as_array,
        )
    train_rows, rendered = build_train_examples(layout, fm)

    if write_legacy_train:
        legacy_path = legacy_train_path or plan_path.parent / "multidb_train.json"
        write_train_dataset(
            legacy_path,
            train_rows,
            meta={
                "partition_meta": layout.meta,
                "field_map": fm.model_dump(by_alias=True),
                "schema": layout.overall_graph_schema.model_dump(mode="json"),
                "shards": [
                    {"shard_id": sid, "node_labels": list(rendered[sid].node_labels)}
                    for sid in (s.shard_id for s in layout.shards)
                    if sid in rendered
                ],
            },
        )
    return enriched_rows
