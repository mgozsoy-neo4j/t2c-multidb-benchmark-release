"""Create and drop Neo4j partition databases for one ``partition_plan``."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from t2c_multidb_common.validate.names import partition_neo4j_db_name


def partition_neo4j_names_from_plan(
    partition_plan_path: Path,
    source_neo4j_db: str,
) -> list[str]:
    data = json.loads(partition_plan_path.read_text(encoding="utf-8"))
    partitions = data.get("partitions") or {}
    return [
        partition_neo4j_db_name(source_neo4j_db, str(shard_id))
        for shard_id in partitions
    ]


def drop_neo4j_databases(
    driver: Any,
    database_names: list[str],
    *,
    verbose: bool = True,
) -> None:
    with driver.session(database="system") as session:
        for name in database_names:
            session.run(f"DROP DATABASE `{name}` IF EXISTS").consume()
            if verbose:
                print(f"  DROP DATABASE {name}")
