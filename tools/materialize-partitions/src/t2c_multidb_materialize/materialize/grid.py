"""Materialize all partition shard databases for one experiment grid folder."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from t2c_multidb_common.materialize.canonical import CANONICAL_GRID_DIR
from t2c_multidb_common.materialize.config import DualNeo4jConfig
from t2c_multidb_materialize.materialize.copy import create_partition_databases
from t2c_multidb_common.materialize.drivers import close_dual_drivers, open_dual_runners
from t2c_multidb_materialize.materialize.manifest import build_partition_manifest, write_partition_manifest
from t2c_multidb_materialize.validate.partition_plans import discover_partition_plans
from t2c_multidb_common.validate.names import neo4j_db_for_dataset

log = logging.getLogger(__name__)


def materialize_grid_partitions(
    grid_dir: Path,
    config: DualNeo4jConfig,
    *,
    password: str,
    only: frozenset[str] | None = None,
    dry_run: bool = False,
    use_apoc: bool = False,
    verbose: bool = True,
    name_suffix: str = "",
) -> dict[str, Any]:
    """Copy all shard databases from source instance to partition instance.

    With a non-empty ``name_suffix`` the shard databases get temporary names and the
    tracked partition manifest is not rewritten.
    """
    grid_dir = grid_dir.resolve()
    plans = discover_partition_plans(grid_dir)
    if not plans:
        raise FileNotFoundError(f"no partition_plan.*.json under {grid_dir}")
    if only:
        plans = {k: v for k, v in plans.items() if k in only}
        if not plans:
            raise ValueError(f"--only: no matching partition plans in {grid_dir}")

    per_db: dict[str, Any] = {}

    if dry_run:
        for db_name, plan_path in sorted(plans.items()):
            source = neo4j_db_for_dataset(db_name, config.db_map)
            if not source:
                per_db[db_name] = {"skipped": True, "reason": "unknown_source_database"}
                continue
            per_db[db_name] = create_partition_databases(
                plan_path,
                source_db=source,
                dry_run=True,
                name_suffix=name_suffix,
            )
        manifest = build_partition_manifest(grid_dir, config=config, per_db_stats=per_db)
        return {"dry_run": True, "grid_dir": str(grid_dir), "databases": per_db, "manifest": manifest}

    source_driver, partition_driver, _, _ = open_dual_runners(config, password=password)
    try:
        for db_name in sorted(plans):
            plan_path = plans[db_name]
            source = neo4j_db_for_dataset(db_name, config.db_map)
            if not source:
                log.warning("skip %s: unknown source Neo4j database", db_name)
                per_db[db_name] = {"skipped": True, "reason": "unknown_source_database"}
                continue

            log.info(
                "=== %s: %s -> %s ===",
                db_name,
                config.source.name,
                config.partition.name,
            )
            stats = create_partition_databases(
                plan_path,
                source_db=source,
                driver=source_driver,
                target_driver=partition_driver,
                use_apoc=use_apoc,
                verbose=verbose,
                name_suffix=name_suffix,
            )
            per_db[db_name] = stats
    finally:
        close_dual_drivers(source_driver, partition_driver, config)

    if name_suffix:
        return {
            "grid_dir": str(grid_dir),
            "name_suffix": name_suffix,
            "manifest_path": None,
            "source_instance": config.source.name,
            "partition_instance": config.partition.name,
            "databases": per_db,
        }
    manifest = build_partition_manifest(grid_dir, config=config, per_db_stats=per_db)
    manifest_path = write_partition_manifest(grid_dir, manifest)
    return {
        "grid_dir": str(grid_dir),
        "grid_id": config.grid_id,
        "manifest_path": str(manifest_path),
        "source_instance": config.source.name,
        "partition_instance": config.partition.name,
        "databases": per_db,
    }


def materialize_canonical_partitions(
    config: DualNeo4jConfig,
    *,
    password: str,
    only: frozenset[str] | None = None,
    dry_run: bool = False,
    use_apoc: bool = False,
) -> dict[str, Any]:
    """Materialize the canonical louvain_weighted/resolution_2.0_alpha_2.0 grid."""
    grid_dir = config.grid_dir if config.grid_dir.is_absolute() else Path.cwd() / config.grid_dir
    if not grid_dir.is_dir():
        fallback = Path.cwd() / CANONICAL_GRID_DIR
        if fallback.is_dir():
            grid_dir = fallback
        else:
            raise FileNotFoundError(f"canonical grid dir not found: {grid_dir}")
    return materialize_grid_partitions(
        grid_dir,
        config,
        password=password,
        only=only,
        dry_run=dry_run,
        use_apoc=use_apoc,
    )
