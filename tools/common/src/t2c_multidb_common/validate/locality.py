"""Detect queries that are locally answerable on a single partition shard."""

from __future__ import annotations

import re
from typing import Any

from t2c_multidb_common.enrich.answerability import _schema_has_edge, cypher_match_edges
from t2c_multidb_common.enrich.prune_stats import target_dbs_from_row

_NODE_LABEL_RE = re.compile(r"\(\s*\w+\s*:\s*([A-Za-z_][A-Za-z0-9_]*)")


def cypher_labels(cypher: str) -> set[str]:
    """Node labels referenced in MATCH patterns (exclude relationship-type tokens)."""
    return set(_NODE_LABEL_RE.findall(cypher))


def schema_covers_cypher(schema: dict[str, Any], cypher: str) -> bool:
    """True when one rendered shard schema declares every label and MATCH edge."""
    labels = cypher_labels(cypher)
    known = {str(label) for label in schema.get("node_labels") or []}
    if labels and not labels <= known:
        return False
    edges = cypher_match_edges(cypher)
    return all(_schema_has_edge(schema, source, target, rel_type) for source, rel_type, target in edges)


def locally_answerable_schema_alias(row: dict[str, Any]) -> str | None:
    """Return a partition alias whose rendered schema alone covers the monolithic Cypher."""
    cypher = row.get("cypher")
    if not cypher:
        return None
    if len(target_dbs_from_row(row)) < 2:
        return None

    schemas = row.get("database_schemas")
    if not isinstance(schemas, dict):
        return None

    for alias, schema in schemas.items():
        if isinstance(schema, dict) and schema_covers_cypher(schema, str(cypher)):
            return str(alias)
    return None


def check_locality_neo4j(
    row: dict[str, Any],
    *,
    partition_runner: Any,
    db_map: dict[str, str] | None,
    original_records: list[dict[str, Any]],
) -> tuple[str, str | None] | None:
    """Return ``(reason, alias)`` when monolithic Cypher succeeds on a single partition DB."""
    from t2c_multidb_common.validate.compare import records_equivalent
    from t2c_multidb_common.validate.names import resolve_neo4j_database

    cypher = row.get("cypher")
    if not cypher:
        return None
    for alias in row.get("target_dbs") or []:
        partition_db = resolve_neo4j_database(str(alias), db_map=db_map)
        if not partition_db:
            continue
        try:
            local_records = partition_runner.run(partition_db, str(cypher))
        except Exception:
            continue
        if records_equivalent(original_records, local_records):
            return "locally_answerable_neo4j", str(alias)
    return None


def has_trivial_decomposition(row: dict[str, Any]) -> bool:
    """Multi-target-db row with only one sub-cypher (merge cannot add federation value)."""
    if len(target_dbs_from_row(row)) < 2:
        return False
    dec = row.get("phase2_decomposition")
    if not isinstance(dec, dict):
        return False
    sub_cyphers = dec.get("sub_cyphers")
    if not isinstance(sub_cyphers, dict):
        return False
    return len(sub_cyphers) <= 1


def check_locality_heuristic(row: dict[str, Any]) -> tuple[str, str | None] | None:
    """Return ``(reason, detail)`` when the row fails locality filtering."""
    alias = locally_answerable_schema_alias(row)
    if alias is not None:
        return "locally_answerable", alias
    if has_trivial_decomposition(row):
        return "trivial_decomposition", None
    return None
