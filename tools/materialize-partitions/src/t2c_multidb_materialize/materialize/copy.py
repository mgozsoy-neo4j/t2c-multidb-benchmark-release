"""Copy subgraph data from a source Neo4j DB into partition shard databases."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from t2c_multidb_common.json_io import load_partition_plan
from t2c_multidb_common.validate.names import partition_neo4j_db_name
from t2c_multidb_materialize.validate.neo4j_lifecycle import (
    drop_neo4j_databases,
    partition_neo4j_names_from_plan,
)


def _require_neo4j():
    try:
        from neo4j import GraphDatabase
    except ImportError as exc:
        raise RuntimeError("neo4j driver required: uv sync") from exc
    return GraphDatabase


def _schema_from_partition_entry(entry: dict[str, Any]) -> dict[str, Any]:
    sch = entry.get("schema")
    if isinstance(sch, dict):
        return sch
    raise ValueError(f"partition entry missing schema: {entry!r}")


def _rel_types(schema: dict[str, Any]) -> list[str]:
    rels = schema.get("relationships") or []
    return sorted({str(r["type"]) for r in rels if isinstance(r, dict) and r.get("type")})


def _copy_nodes(
    source_session: Any,
    target_session: Any,
    *,
    labels: list[str],
) -> int:
    rows = source_session.run(
        """
        MATCH (n)
        WHERE any(l IN labels(n) WHERE l IN $labels)
        RETURN labels(n) AS labels, properties(n) AS props
        """,
        labels=labels,
    ).data()
    if not rows:
        return 0
    batch = [
        {"label": r["labels"][0], "props": r["props"]}
        for r in rows
        if r.get("labels")
    ]
    target_session.run("MATCH (n) DETACH DELETE n").consume()
    target_session.run(
        """
        UNWIND $batch AS row
        CALL apoc.create.node([row.label], row.props) YIELD node
        RETURN count(node) AS c
        """,
        batch=batch,
    ).consume()
    return len(batch)


def _copy_relationships_by_id(
    source_session: Any,
    target_session: Any,
    *,
    labels: list[str],
    rel_types: list[str],
    id_property: str = "_pid",
) -> tuple[int, int]:
    """Copy nodes with a temporary id, then wire relationships (no APOC)."""
    source_session.run(
        f"MATCH (n) WHERE any(l IN labels(n) WHERE l IN $labels) "
        f"SET n.{id_property} = elementId(n)",
        labels=labels,
    ).consume()
    nodes = source_session.run(
        f"""
        MATCH (n)
        WHERE any(l IN labels(n) WHERE l IN $labels)
        RETURN n.{id_property} AS pid, labels(n)[0] AS label, properties(n) AS props
        """,
        labels=labels,
    ).data()
    target_session.run("MATCH (n) DETACH DELETE n").consume()
    for row in nodes:
        props = dict(row["props"])
        props[id_property] = row["pid"]
        target_session.run(
            f"CREATE (n:`{row['label']}`) SET n = $props",
            props=props,
        ).consume()
    rel_rows = source_session.run(
        """
        MATCH (a)-[r]->(b)
        WHERE type(r) IN $rel_types
          AND any(l IN labels(a) WHERE l IN $labels)
          AND any(l IN labels(b) WHERE l IN $labels)
        RETURN a._pid AS apid, type(r) AS rt, properties(r) AS pr, b._pid AS bpid
        """,
        labels=labels,
        rel_types=rel_types,
    ).data()
    for row in rel_rows:
        target_session.run(
            f"""
            MATCH (a), (b)
            WHERE a.{id_property} = $apid AND b.{id_property} = $bpid
            CREATE (a)-[r:`{row['rt']}`]->(b)
            SET r = $pr
            """,
            apid=row["apid"],
            bpid=row["bpid"],
            pr=row["pr"],
        ).consume()
    source_session.run(
        f"MATCH (n) WHERE n.{id_property} IS NOT NULL REMOVE n.{id_property}"
    ).consume()
    return len(nodes), len(rel_rows)


def drop_partition_databases(
    partition_plan_path: Path,
    *,
    source_db: str,
    uri: str = "bolt://localhost:7687",
    user: str = "neo4j",
    password: str = "",
    driver: Any | None = None,
    verbose: bool = True,
) -> list[str]:
    """Drop all shard databases for a partition plan."""
    names = partition_neo4j_names_from_plan(partition_plan_path, source_db)
    if not names:
        return names
    own_driver = driver is None
    if own_driver:
        GraphDatabase = _require_neo4j()
        driver = GraphDatabase.driver(uri, auth=(user, password))
    try:
        drop_neo4j_databases(driver, names, verbose=verbose)
    finally:
        if own_driver:
            driver.close()
    return names


def create_partition_databases(
    partition_plan_path: Path,
    *,
    source_db: str,
    uri: str = "bolt://localhost:7687",
    user: str = "neo4j",
    password: str = "",
    dry_run: bool = False,
    use_apoc: bool = False,
    driver: Any | None = None,
    target_driver: Any | None = None,
    verbose: bool = True,
    name_suffix: str = "",
) -> dict[str, Any]:
    """Create shard DBs and copy subgraph data from source to target Neo4j instance.

    ``name_suffix`` is appended to every shard database name (for example ``-tmp``)
    so a trial run cannot touch existing shards. A target database that already
    contains nodes is never written to.
    """
    layout, rendered = load_partition_plan(partition_plan_path)
    base = layout.meta.get("database_name") or source_db
    partitions_body = layout.meta.get("partitions") or {}
    if not partitions_body and rendered:
        partitions_body = {
            sid: {"member_nodes": list(sch.node_labels), "schema": sch.model_dump(mode="json")}
            for sid, sch in rendered.items()
        }
    plan_partitions = json.loads(partition_plan_path.read_text(encoding="utf-8")).get(
        "partitions", {}
    )
    stats: dict[str, Any] = {"source_db": source_db, "base": base, "shards": {}}

    if dry_run:
        for shard_id, entry in plan_partitions.items():
            sch = _schema_from_partition_entry(entry)
            target = partition_neo4j_db_name(source_db, shard_id) + name_suffix
            stats["shards"][shard_id] = {
                "neo4j_database": target,
                "node_labels": sch.get("node_labels"),
                "rel_types": _rel_types(sch),
            }
        return stats

    own_source_driver = driver is None
    if own_source_driver:
        GraphDatabase = _require_neo4j()
        driver = GraphDatabase.driver(uri, auth=(user, password))
    target = target_driver if target_driver is not None else driver
    try:
        with target.session(database="system") as sys_sess:
            for shard_id in plan_partitions:
                target_db = partition_neo4j_db_name(source_db, shard_id) + name_suffix
                sys_sess.run(f"CREATE DATABASE `{target_db}` IF NOT EXISTS").consume()
                if verbose:
                    print(f"  CREATE DATABASE {target_db}")

        for shard_id, entry in plan_partitions.items():
            sch = _schema_from_partition_entry(entry)
            labels = list(sch.get("node_labels") or [])
            rel_types = _rel_types(sch)
            target_db = partition_neo4j_db_name(source_db, shard_id) + name_suffix
            if verbose:
                print(
                    f"\n=== {target_db} (labels={len(labels)}, rel_types={len(rel_types)}) ==="
                )
            with driver.session(database=source_db) as src, target.session(database=target_db) as tgt:
                existing = tgt.run("MATCH (n) RETURN count(n) AS c").single()["c"]
                if existing:
                    raise RuntimeError(
                        f"refusing to write: target database {target_db!r} already has "
                        f"{existing} nodes (use a new --db-name-suffix)"
                    )
                if use_apoc:
                    n = _copy_nodes(src, tgt, labels=labels)
                    _, r = _copy_relationships_by_id(
                        src, tgt, labels=labels, rel_types=rel_types
                    )
                else:
                    n, r = _copy_relationships_by_id(
                        src, tgt, labels=labels, rel_types=rel_types
                    )
                stats["shards"][shard_id] = {
                    "neo4j_database": target_db,
                    "nodes": n,
                    "relationships": r,
                }
                if verbose:
                    print(f"  copied {n} nodes, {r} relationships")
    finally:
        if own_source_driver:
            driver.close()
    return stats
