"""Open Neo4j drivers for source and partition instances."""

from __future__ import annotations

from typing import Any

from t2c_multidb_common.materialize.config import DualNeo4jConfig
from t2c_multidb_common.validate.runner import Neo4jRunner


def open_dual_runners(
    config: DualNeo4jConfig,
    *,
    password: str,
) -> tuple[Any, Any, Neo4jRunner, Neo4jRunner]:
    """Return ``(source_driver, partition_driver, source_runner, partition_runner)``."""
    try:
        from neo4j import GraphDatabase
    except ImportError as exc:
        raise RuntimeError("neo4j driver required: uv sync --extra neo4j") from exc

    source_driver = GraphDatabase.driver(
        config.source.uri,
        auth=(config.source.user, password),
    )
    if config.uses_separate_partition_instance:
        partition_driver = GraphDatabase.driver(
            config.partition.uri,
            auth=(config.partition.user, password),
        )
    else:
        partition_driver = source_driver

    source_driver.verify_connectivity()
    if config.uses_separate_partition_instance:
        partition_driver.verify_connectivity()

    source_runner = Neo4jRunner(source_driver)
    partition_runner = Neo4jRunner(partition_driver)
    return source_driver, partition_driver, source_runner, partition_runner


def close_dual_drivers(source_driver: Any, partition_driver: Any, config: DualNeo4jConfig) -> None:
    source_driver.close()
    if config.uses_separate_partition_instance and partition_driver is not source_driver:
        partition_driver.close()
