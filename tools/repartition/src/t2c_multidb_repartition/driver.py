"""Config-driven partition + enrich pipeline.

Strategy types
--------------
``louvain``
    Schema-only by default. Pass ``weights_from`` to enable schema + data mode:
    edges queried frequently in that corpus are down-weighted so cuts fall there.

``query-capability``
    Louvain on query label co-occurrence (hypergraph from workload corpus);
    schema graph attaches orphan labels. Targets semantic capability decomposition.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from t2c_multidb_common.data_types import InputSingleDbDataset, InputSingleDbFieldMap
from t2c_multidb_common.json_io import (
    group_by_database,
    input_json_format,
    load_single_db_dataset,
    load_synonym_groups,
    partition_plan_path,
    write_enriched_dataset,
    write_pruned_enriched_dataset,
)
from t2c_multidb_repartition.partition.strategies.base import SplitStrategy
from t2c_multidb_repartition.partition.strategies.louvain import (
    LouvainPartitionStrategy,
    edge_frequencies,
)
from t2c_multidb_repartition.partition.query_hyperedges import query_label_sets
from t2c_multidb_repartition.partition.strategies.query_capability import (
    QueryCapabilityPartitionStrategy,
)
from t2c_multidb_common.enrich.answerability import (
    annotate_rows_answerability,
    filter_answerable_multi_partition_rows,
    log_answerability_statistics,
    summarize_answerability,
)
from t2c_multidb_common.enrich.prune_stats import (
    log_prune_statistics,
    partition_stats_from_layout,
    write_run_statistics,
)
from t2c_multidb_common.json_io import filter_multi_partition_rows
from t2c_multidb_repartition.pipeline import enrich_layout, partition_schema

log = logging.getLogger(__name__)


class _StrategyBase(BaseModel):
    model_config = ConfigDict(extra="forbid")


class LouvainConfig(_StrategyBase):
    """Louvain community detection.

    Schema-only by default. Set ``weights_from`` to a corpus path to switch to
    schema + data mode: edge weights are divided by workload query frequency so
    the algorithm prefers cutting frequently-traversed edges.
    """

    type: Literal["louvain"]
    seed: int | None = None
    resolution: float = 1.0
    max_shards: int | None = None
    weights_from: Path | None = None
    alpha: float = 1.0


class QueryCapabilityConfig(_StrategyBase):
    """Query-hypergraph capability clustering (co-occurrence Louvain)."""

    type: Literal["query-capability"]
    workload_from: Path | None = None
    seed: int | None = None
    resolution: float = 1.0
    max_shards: int | None = None
    attach_orphans: bool = True


StrategyConfig = Annotated[
    LouvainConfig | QueryCapabilityConfig,
    Field(discriminator="type"),
]


class RunConfig(BaseModel):
    """One end-to-end run. Outputs land in ``output_dir``; ``config.json`` is mirrored there.

    Set ``database_key`` when the input mixes multiple databases (each row tagged
    with that key). Each logical database gets its own ``partition_plan.<name>.json``
    at the output root; enriched rows for **all** databases are merged into a single
    ``multidb_dataset.json`` (enriched corpus; same top-level shape as the input file).
    """

    model_config = ConfigDict(extra="forbid")

    input: Path
    output_dir: Path
    strategy: StrategyConfig
    synonym_groups: Path | None = None
    schema_key: str = "schema"
    cypher_key: str = "cypher"
    question_key: str = "question"
    database_key: str | None = None
    steps: Literal["partition", "enrich", "both"] = "both"
    prune_single_partition_rows: bool = True
    validate_answerability: bool = True


def _build_strategy(
    strategy_cfg: StrategyConfig,
    input_path: Path,
    cypher_key: str,
) -> SplitStrategy:
    if isinstance(strategy_cfg, LouvainConfig):
        freqs = None
        if strategy_cfg.weights_from is not None:
            corpus = load_single_db_dataset(strategy_cfg.weights_from)
            freqs = edge_frequencies(corpus.samples, cypher_key=cypher_key)
            log.info(
                "[louvain] read frequencies from %s (%d examples, %d edge keys)",
                strategy_cfg.weights_from,
                len(corpus.samples),
                len(freqs),
            )
        return LouvainPartitionStrategy(
            seed=strategy_cfg.seed,
            resolution=strategy_cfg.resolution,
            max_shards=strategy_cfg.max_shards,
            edge_frequencies=freqs,
            alpha=strategy_cfg.alpha,
        )
    if isinstance(strategy_cfg, QueryCapabilityConfig):
        workload_path = strategy_cfg.workload_from or input_path
        corpus = load_single_db_dataset(workload_path)
        sets = query_label_sets(corpus.samples, cypher_key=cypher_key)
        if strategy_cfg.workload_from is None:
            log.warning(
                "[query-capability] workload_from not set; using input as hyperedge "
                "corpus (%d examples, %d hyperedges).",
                len(corpus.samples),
                len(sets),
            )
        else:
            log.info(
                "[query-capability] read workload from %s (%d examples, %d hyperedges)",
                workload_path,
                len(corpus.samples),
                len(sets),
            )
        return QueryCapabilityPartitionStrategy(
            query_label_sets=sets,
            seed=strategy_cfg.seed,
            resolution=strategy_cfg.resolution,
            max_shards=strategy_cfg.max_shards,
            attach_orphans=strategy_cfg.attach_orphans,
        )
    raise SystemExit(f"unknown strategy type: {strategy_cfg!r}")


def _run_group(
    name: str | None,
    dataset: InputSingleDbDataset,
    output_dir: Path,
    config: RunConfig,
) -> tuple[list[dict], dict[str, Any] | None]:
    """Partition one logical database; return enriched rows and optional partition stats."""
    plan_path = partition_plan_path(output_dir, name)
    field_map = InputSingleDbFieldMap(
        question=config.question_key,
        schema=config.schema_key,
        ground_truth_cypher=config.cypher_key,
        database=config.database_key,
    )
    layout = None

    if config.steps in {"partition", "both"}:
        strategy = _build_strategy(config.strategy, config.input, config.cypher_key)
        synonym_groups = (
            load_synonym_groups(config.synonym_groups) if config.synonym_groups else None
        )
        extra_meta: dict[str, str] = {"source_input": str(config.input.resolve())}
        if name:
            extra_meta["database_name"] = name
        if config.database_key:
            extra_meta["database_key"] = config.database_key
        layout, _ = partition_schema(
            dataset,
            plan_path,
            strategy,
            schema_key=config.schema_key,
            synonym_groups=synonym_groups,
            cypher_key=config.cypher_key,
            log_prefix=f"partition:{name}" if name else "partition",
            extra_meta=extra_meta,
        )

    partition_stats: dict[str, Any] | None = None
    if layout is not None:
        partition_stats = partition_stats_from_layout(name, layout.meta)

    if config.steps not in {"enrich", "both"}:
        return [], partition_stats

    if layout is None:
        from t2c_multidb_common.json_io import load_partition_plan

        layout, _ = load_partition_plan(plan_path)
    layout.samples = dataset.samples
    return (
        enrich_layout(layout, field_map, database_key=config.database_key),
        partition_stats,
    )


def _finalize_enriched_output(
    enriched_path: Path,
    rows: list[dict],
    *,
    as_array: bool,
    prune_single_partition: bool,
    validate_answerability: bool,
) -> dict[str, Any]:
    if validate_answerability:
        rows = annotate_rows_answerability(rows)
    write_enriched_dataset(enriched_path, rows, as_array=as_array)
    log.info("[run] wrote %d enriched rows to %s", len(rows), enriched_path)
    result: dict[str, Any] = {
        "rows_written": len(rows),
        "enriched_path": str(enriched_path.resolve()),
    }
    if validate_answerability:
        result["answerability"] = summarize_answerability(rows)
        log_answerability_statistics(rows, logger=log)
    if prune_single_partition:
        pruned_path, kept, dropped = write_pruned_enriched_dataset(
            enriched_path,
            rows,
            as_array=as_array,
            validate_answerability=validate_answerability,
        )
        if validate_answerability:
            pruned_rows = filter_answerable_multi_partition_rows(rows)
        else:
            pruned_rows = filter_multi_partition_rows(rows)
        multi_only = filter_multi_partition_rows(rows)
        log.info(
            "[prune] kept %d / %d rows in pruned file (%d dropped) -> %s",
            kept,
            len(rows),
            dropped,
            pruned_path,
        )
        if validate_answerability:
            log.info(
                "[prune] multi-target-db before answerability filter: %d; "
                "unanswerable multi-target-db removed: %d",
                len(multi_only),
                len(multi_only) - len(pruned_rows),
            )
        prune_stats = log_prune_statistics(rows, pruned_rows, logger=log)
        result["prune"] = {
            **prune_stats,
            "kept": kept,
            "dropped": dropped,
            "pruned_path": str(pruned_path.resolve()),
        }
        if validate_answerability:
            result["prune"]["multi_target_db_before_answerability"] = len(multi_only)
            result["prune"]["unanswerable_multi_target_db_dropped"] = (
                len(multi_only) - len(pruned_rows)
            )
    return result


def run(config: RunConfig) -> None:
    config.output_dir.mkdir(parents=True, exist_ok=True)
    (config.output_dir / "config.json").write_text(
        config.model_dump_json(indent=2, exclude_none=False) + "\n",
        encoding="utf-8",
    )

    dataset = load_single_db_dataset(config.input)
    as_array = input_json_format(config.input) == "array"
    enriched_path = config.output_dir / "multidb_dataset.json"

    run_stats: dict[str, Any] = {
        "input": str(config.input.resolve()),
        "output_dir": str(config.output_dir.resolve()),
        "rows_total": len(dataset.samples),
    }

    if config.database_key is None:
        rows, partition_stats = _run_group(None, dataset, config.output_dir, config)
        if partition_stats is not None:
            run_stats["partitions"] = [partition_stats]
        if config.steps in {"enrich", "both"}:
            run_stats["enrich"] = _finalize_enriched_output(
                enriched_path,
                rows,
                as_array=as_array,
                prune_single_partition=config.prune_single_partition_rows,
                validate_answerability=config.validate_answerability,
            )
        stats_path = write_run_statistics(config.output_dir, run_stats)
        log.info("[run] wrote run statistics to %s", stats_path)
        return

    groups = group_by_database(dataset, config.database_key)
    databases = sorted(groups)
    log.info(
        "[run] grouped %d rows into %d databases: %s",
        len(dataset.samples),
        len(groups),
        databases,
    )
    run_stats["grouping"] = {
        "database_key": config.database_key,
        "database_count": len(groups),
        "databases": databases,
    }
    all_rows: list[dict] = []
    partition_stats_list: list[dict[str, Any]] = []
    for db_name, sub_dataset in groups.items():
        rows, partition_stats = _run_group(db_name, sub_dataset, config.output_dir, config)
        all_rows.extend(rows)
        if partition_stats is not None:
            partition_stats_list.append(partition_stats)
    if partition_stats_list:
        run_stats["partitions"] = partition_stats_list

    if config.steps in {"enrich", "both"}:
        run_stats["enrich"] = _finalize_enriched_output(
            enriched_path,
            all_rows,
            as_array=as_array,
            prune_single_partition=config.prune_single_partition_rows,
            validate_answerability=config.validate_answerability,
        )
    stats_path = write_run_statistics(config.output_dir, run_stats)
    log.info("[run] wrote run statistics to %s", stats_path)
