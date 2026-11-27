"""Manifest for materialized partition databases on Neo4j."""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from t2c_multidb_common.materialize.canonical import MANIFEST_NAME
from t2c_multidb_common.materialize.config import DualNeo4jConfig
from t2c_multidb_materialize.validate.partition_plans import discover_partition_plans
from t2c_multidb_common.validate.names import neo4j_db_for_dataset, partition_neo4j_db_name
from t2c_multidb_materialize.validate.neo4j_lifecycle import partition_neo4j_names_from_plan


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build_partition_manifest(
    grid_dir: Path,
    *,
    config: DualNeo4jConfig,
    per_db_stats: dict[str, Any],
) -> dict[str, Any]:
    plans = discover_partition_plans(grid_dir)
    databases: dict[str, Any] = {}
    for db_name, plan_path in sorted(plans.items()):
        source = neo4j_db_for_dataset(db_name, config.db_map)
        shard_names = (
            partition_neo4j_names_from_plan(plan_path, source)
            if source
            else []
        )
        databases[db_name] = {
            "partition_plan": plan_path.name,
            "partition_plan_sha256": _sha256(plan_path),
            "source_neo4j_db": source,
            "partition_neo4j_databases": shard_names,
            "materialize": per_db_stats.get(db_name),
        }

    return {
        "grid_id": config.grid_id,
        "grid_dir": str(grid_dir.resolve()),
        "materialized_at": datetime.now(UTC).isoformat(),
        "source_instance": {
            "name": config.source.name,
            "uri": config.source.uri,
        },
        "partition_instance": {
            "name": config.partition.name,
            "uri": config.partition.uri,
        },
        "logical_databases": databases,
    }


def write_partition_manifest(grid_dir: Path, manifest: dict[str, Any]) -> Path:
    path = grid_dir / MANIFEST_NAME
    path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return path


def load_partition_manifest(grid_dir: Path) -> dict[str, Any] | None:
    path = grid_dir / MANIFEST_NAME
    if not path.is_file():
        return None
    data = json.loads(path.read_text(encoding="utf-8"))
    return data if isinstance(data, dict) else None


def manifest_matches_plans(grid_dir: Path, manifest: dict[str, Any]) -> bool:
    """Return False when partition plans changed since last materialization."""
    logical = manifest.get("logical_databases")
    if not isinstance(logical, dict):
        return False
    plans = discover_partition_plans(grid_dir)
    for db_name, plan_path in plans.items():
        entry = logical.get(db_name)
        if not isinstance(entry, dict):
            return False
        expected = entry.get("partition_plan_sha256")
        if not expected or _sha256(plan_path) != expected:
            return False
    return True


def ensure_partition_manifest_valid(
    grid_dir: Path,
    *,
    require: bool = True,
) -> None:
    """Raise when materialized partitions are missing or stale."""
    if not require:
        return
    manifest = load_partition_manifest(grid_dir)
    if manifest is None:
        raise FileNotFoundError(
            f"missing {grid_dir / MANIFEST_NAME}; "
            "run: uv run scripts/database/materialize_partitions.py"
        )
    if not manifest_matches_plans(grid_dir, manifest):
        raise ValueError(
            f"stale {grid_dir / MANIFEST_NAME} (partition plans changed); "
            "re-run: uv run scripts/database/materialize_partitions.py"
        )
