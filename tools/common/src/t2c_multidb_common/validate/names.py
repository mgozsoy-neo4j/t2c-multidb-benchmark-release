"""Map partition aliases (``Financial_Payment_db_0``) to Neo4j database names."""

from __future__ import annotations

import re

from t2c_multidb_common.data_types import ShardId

_PARTITION_ALIAS_RE = re.compile(r"^(?P<base>.+)_(?P<shard>db_\d+)$")

# text2gql folder name → Neo4j database name (from setup_neo4j.py DATASETS).
TEXT2GQL_NEO4J_DATABASES: dict[str, str] = {
    "Financial_Payment": "financial-payment",
    "Information_Technology_IT_Asset_Management": "it-asset-management",
    "Knowledge_Graph_Geography": "knowledge-graph-geography",
    "Manufacturing_BOM(Bill_Of_Materials)": "manufacturing-bom",
    "Manufacturing_Production_Process": "manufacturing-production",
    "Social_Network_Twitter": "social-network-twitter",
}


def parse_partition_alias(alias: str) -> tuple[str, ShardId] | None:
    """``Financial_Payment_db_0`` → (``Financial_Payment``, ``db_0``)."""
    m = _PARTITION_ALIAS_RE.match(alias)
    if not m:
        return None
    return m.group("base"), m.group("shard")


def neo4j_db_for_dataset(base_name: str, db_map: dict[str, str] | None = None) -> str | None:
    """Resolve logical dataset name to Neo4j database name."""
    if db_map and base_name in db_map:
        return db_map[base_name]
    return TEXT2GQL_NEO4J_DATABASES.get(base_name)


def partition_neo4j_db_name(source_neo4j_db: str, shard_id: ShardId) -> str:
    """``it-asset-management`` + ``db_0`` → ``it-asset-management-db-0``."""
    suffix = shard_id.replace("_", "-")
    return f"{source_neo4j_db}-{suffix}"


def resolve_neo4j_database(
    target_db_alias: str,
    *,
    db_map: dict[str, str] | None = None,
) -> str | None:
    """Map a row ``target_dbs`` entry to a Neo4j database name."""
    if db_map and target_db_alias in db_map:
        return db_map[target_db_alias]
    from t2c_multidb_common.synthetic.cross_db.neo4jlabs.constants import (
        NEO4JLABS_ALIAS_TO_DB_NAME,
        resolve_neo4jlabs_db_name,
    )

    if target_db_alias in NEO4JLABS_ALIAS_TO_DB_NAME:
        return target_db_alias
    labs_db = resolve_neo4jlabs_db_name(target_db_alias)
    if labs_db is not None:
        return target_db_alias
    parsed = parse_partition_alias(target_db_alias)
    if parsed is None:
        full_source = neo4j_db_for_dataset(target_db_alias, db_map)
        if full_source is not None:
            return full_source
        return db_map.get(target_db_alias) if db_map else None
    base, shard = parsed
    source = neo4j_db_for_dataset(base, db_map)
    if source is None:
        return None
    return partition_neo4j_db_name(source, shard)
