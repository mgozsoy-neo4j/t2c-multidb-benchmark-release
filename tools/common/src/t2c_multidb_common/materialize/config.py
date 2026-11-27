"""Load Neo4j source + partition instance settings from JSON or CLI URIs."""

from __future__ import annotations

import json
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from t2c_multidb_common.materialize.canonical import CANONICAL_GRID_DIR, CANONICAL_GRID_ID
from t2c_multidb_common.validate.names import TEXT2GQL_NEO4J_DATABASES


@dataclass(frozen=True)
class Neo4jInstanceConfig:
    name: str
    uri: str
    user: str = "neo4j"


@dataclass(frozen=True)
class DualNeo4jConfig:
    grid_id: str
    grid_dir: Path
    source: Neo4jInstanceConfig
    partition: Neo4jInstanceConfig
    db_map: dict[str, str]

    @property
    def uses_separate_partition_instance(self) -> bool:
        return self.source.uri != self.partition.uri


def _instance_from_payload(payload: dict[str, Any], *, fallback_name: str) -> Neo4jInstanceConfig:
    return Neo4jInstanceConfig(
        name=str(payload.get("name") or fallback_name),
        uri=str(payload.get("uri") or "bolt://localhost:7687"),
        user=str(payload.get("user") or "neo4j"),
    )


def default_db_map() -> dict[str, str]:
    return dict(TEXT2GQL_NEO4J_DATABASES)


def dual_config_from_uris(
    *,
    grid_dir: Path,
    source_uri: str,
    partition_uri: str,
    db_map: dict[str, str] | None = None,
    grid_id: str | None = None,
    source_name: str = "tu-graph",
    partition_name: str = "tu-graph-partitioned",
    source_user: str = "neo4j",
    partition_user: str = "neo4j",
) -> DualNeo4jConfig:
    return DualNeo4jConfig(
        grid_id=grid_id or CANONICAL_GRID_ID,
        grid_dir=grid_dir,
        source=Neo4jInstanceConfig(name=source_name, uri=source_uri, user=source_user),
        partition=Neo4jInstanceConfig(
            name=partition_name, uri=partition_uri, user=partition_user
        ),
        db_map=db_map or default_db_map(),
    )


def load_dual_neo4j_config(path: Path) -> DualNeo4jConfig:
    """Parse ``artifacts/database/examples/configs/neo4j_dual_instance.example.json``."""
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"{path}: expected JSON object")

    grid_id = str(raw.get("grid_id") or CANONICAL_GRID_ID)
    grid_dir = Path(str(raw.get("grid_dir") or CANONICAL_GRID_DIR))

    source_payload = raw.get("source_instance") or {}
    partition_payload = raw.get("partition_instance") or {}
    if not isinstance(source_payload, dict):
        source_payload = {}
    if not isinstance(partition_payload, dict):
        partition_payload = {}

    # Back-compat: flat uri + databases-only map (single instance).
    if not source_payload and raw.get("uri"):
        source_payload = {
            "name": "tu-graph",
            "uri": raw["uri"],
            "user": raw.get("user", "neo4j"),
        }
    if not partition_payload:
        partition_payload = dict(source_payload)
        partition_payload["name"] = str(
            raw.get("partition_instance_name") or "tu-graph-partitioned"
        )

    # Nested instances{} layout from design docs.
    instances = raw.get("instances")
    if isinstance(instances, dict):
        if isinstance(instances.get("source"), dict):
            source_payload = instances["source"]
        if isinstance(instances.get("partition"), dict):
            partition_payload = instances["partition"]

    # Flat source_uri / partition_uri keys.
    if raw.get("source_uri"):
        source_payload = {
            **source_payload,
            "uri": raw["source_uri"],
            "name": source_payload.get("name") or raw.get("source_instance_name") or "tu-graph",
            "user": source_payload.get("user") or raw.get("source_user") or "neo4j",
        }
    if raw.get("partition_uri"):
        partition_payload = {
            **partition_payload,
            "uri": raw["partition_uri"],
            "name": partition_payload.get("name")
            or raw.get("partition_instance_name")
            or "tu-graph-partitioned",
            "user": partition_payload.get("user") or raw.get("partition_user") or "neo4j",
        }

    databases = raw.get("databases")
    if not isinstance(databases, dict):
        # Merge per-instance database maps when present.
        merged: dict[str, str] = {}
        for key in ("source", "partition"):
            inst = instances.get(key) if isinstance(instances, dict) else None
            if isinstance(inst, dict) and isinstance(inst.get("databases"), dict):
                merged.update({str(k): str(v) for k, v in inst["databases"].items()})
        if not merged:
            raise ValueError(f"{path}: missing 'databases' map")
        db_map = merged
    else:
        db_map = {str(k): str(v) for k, v in databases.items()}

    return DualNeo4jConfig(
        grid_id=grid_id,
        grid_dir=grid_dir,
        source=_instance_from_payload(source_payload, fallback_name="tu-graph"),
        partition=_instance_from_payload(partition_payload, fallback_name="tu-graph-partitioned"),
        db_map=db_map,
    )


def resolve_dual_neo4j_config(
    *,
    config_path: Path | None = None,
    grid_dir: Path | None = None,
    source_uri: str | None = None,
    partition_uri: str | None = None,
    source_user: str | None = None,
    partition_user: str | None = None,
    db_map: dict[str, str] | None = None,
) -> DualNeo4jConfig:
    """Build config from JSON file and/or CLI URI overrides."""
    if config_path is not None and config_path.is_file():
        config = load_dual_neo4j_config(config_path)
    elif source_uri and partition_uri:
        config = dual_config_from_uris(
            grid_dir=grid_dir or CANONICAL_GRID_DIR,
            source_uri=source_uri,
            partition_uri=partition_uri,
            db_map=db_map,
            source_user=source_user or "neo4j",
            partition_user=partition_user or "neo4j",
        )
    else:
        raise ValueError(
            "provide --neo4j-config or both --source-uri and --partition-uri"
        )

    source = config.source
    partition = config.partition
    if source_uri:
        source = replace(source, uri=source_uri)
    if partition_uri:
        partition = replace(partition, uri=partition_uri)
    if source_user:
        source = replace(source, user=source_user)
    if partition_user:
        partition = replace(partition, user=partition_user)

    resolved_grid = grid_dir or config.grid_dir
    merged_db_map = db_map if db_map is not None else config.db_map

    return replace(
        config,
        grid_dir=resolved_grid,
        source=source,
        partition=partition,
        db_map=merged_db_map,
    )
