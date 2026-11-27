"""Graph perturbations for robustness checks during G1/G2 validation."""

from __future__ import annotations

import uuid
from typing import Any, Protocol

from t2c_multidb_common.schema_ops.properties import join_properties_from_schemas
from t2c_multidb_common.validate.compare import records_equivalent_with_multiplicity
from t2c_multidb_common.validate.names import resolve_neo4j_database

PERTURB_MARK = "_t2c_perturb_id"
DEFAULT_DUPLICATE_LIMIT = 5


def _is_constraint_violation(exc: BaseException) -> bool:
    """True when Neo4j rejected a write due to a uniqueness/key constraint."""
    if "Constraint" in type(exc).__name__:
        return True
    code = str(getattr(exc, "code", "") or "")
    return "Constraint" in code


class CypherRunner(Protocol):
    def run(
        self,
        database: str,
        cypher: str,
        *,
        parameters: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]: ...


def overlap_join_targets(row: dict[str, Any]) -> list[tuple[str, str]]:
    """Overlap labels spanning ≥2 partitions with a resolvable join-key property."""
    overlaps = row.get("cross_shard_overlaps") or []
    schemas = row.get("database_schemas") or {}
    if not isinstance(schemas, dict):
        return []

    targets: list[tuple[str, str]] = []
    seen: set[tuple[str, str]] = set()
    for overlap in overlaps:
        if not isinstance(overlap, dict):
            continue
        partitions = overlap.get("partitions") or []
        if len(partitions) < 2:
            continue
        for label in overlap.get("equivalent_labels") or []:
            label_str = str(label)
            for prop in join_properties_from_schemas(label_str, schemas):
                key = (label_str, prop)
                if key not in seen:
                    seen.add(key)
                    targets.append(key)
    return targets


def build_join_key_duplication_cyphers(
    label: str,
    prop: str,
    *,
    limit: int = DEFAULT_DUPLICATE_LIMIT,
) -> tuple[str, str]:
    """Return ``(apply, cleanup)`` Cypher for duplicate join-key distractors."""
    apply_cypher = (
        f"MATCH (n:`{label}`) "
        f"WHERE n.`{prop}` IS NOT NULL AND n.`{PERTURB_MARK}` IS NULL "
        f"WITH n, n.`{prop}` AS key "
        f"LIMIT {limit} "
        f"CREATE (d:`{label}` {{ `{PERTURB_MARK}`: $tag }}) "
        f"SET d += properties(n), d.`{prop}` = key, d.`{PERTURB_MARK}` = $tag "
        f"RETURN count(d) AS created"
    )
    cleanup_cypher = f"MATCH (n:`{label}` {{ `{PERTURB_MARK}`: $tag }}) DETACH DELETE n"
    return apply_cypher, cleanup_cypher


def _runner_for_database(
    database: str,
    *,
    runner: CypherRunner,
    partition_runner: CypherRunner | None,
    source_database: str,
) -> CypherRunner:
    if database == source_database or partition_runner is None:
        return runner
    return partition_runner


def apply_join_key_duplication(
    row: dict[str, Any],
    runner: CypherRunner,
    *,
    source_database: str,
    db_map: dict[str, str] | None,
    partition_runner: CypherRunner | None = None,
    tag: str | None = None,
    limit: int = DEFAULT_DUPLICATE_LIMIT,
) -> tuple[str, list[tuple[CypherRunner, str, str]]]:
    """Duplicate join-key values on overlap labels; return tag and cleanup triples."""
    perturb_tag = tag or uuid.uuid4().hex
    targets = overlap_join_targets(row)
    if not targets:
        return perturb_tag, []

    databases = databases_for_perturbation(row, source_database=source_database, db_map=db_map)
    cleanup_ops: list[tuple[CypherRunner, str, str]] = []
    params = {"tag": perturb_tag}

    for label, prop in targets:
        apply_cypher, cleanup_cypher = build_join_key_duplication_cyphers(label, prop, limit=limit)
        for database in databases:
            active = _runner_for_database(
                database,
                runner=runner,
                partition_runner=partition_runner,
                source_database=source_database,
            )
            try:
                active.run(database, apply_cypher, parameters=params)
            except Exception as exc:
                # Join keys on uniquely constrained properties (e.g. transaction_id)
                # cannot be duplicated as second nodes — skip this target/DB.
                if _is_constraint_violation(exc):
                    continue
                raise
            cleanup_ops.append((active, database, cleanup_cypher))

    return perturb_tag, cleanup_ops


def databases_for_perturbation(
    row: dict[str, Any],
    *,
    source_database: str,
    db_map: dict[str, str] | None,
) -> list[str]:
    dbs = {source_database}
    for alias in row.get("target_dbs") or []:
        resolved = resolve_neo4j_database(str(alias), db_map=db_map)
        if resolved:
            dbs.add(resolved)
    return sorted(dbs)


def cleanup_join_key_duplication(
    cleanup_ops: list[tuple[CypherRunner, str, str]],
    *,
    tag: str,
) -> None:
    params = {"tag": tag}
    for active, database, cleanup_cypher in cleanup_ops:
        try:
            active.run(database, cleanup_cypher, parameters=params)
        except Exception:
            continue


def validate_perturbation_join_keys(
    row: dict[str, Any],
    runner: CypherRunner,
    baseline_outcome: Any,
    *,
    partition_runner: CypherRunner | None,
    db_map: dict[str, str] | None,
    source_database: str,
    execute_fn: Any,
) -> tuple[str, str | None] | None:
    """Re-run validation after join-key duplication; return ``(reason, error)`` if unstable."""
    if not baseline_outcome.valid:
        return None
    if baseline_outcome.original_records is None or baseline_outcome.merged_records is None:
        return None
    if not overlap_join_targets(row):
        return None

    _tag, cleanup_ops = apply_join_key_duplication(
        row,
        runner,
        source_database=source_database,
        db_map=db_map,
        partition_runner=partition_runner,
    )
    if not cleanup_ops:
        # Uniqueness constraints on join keys (common in TuGraph graphs) — skip check.
        return None
    try:
        perturbed = execute_fn(
            row,
            runner,
            partition_runner=partition_runner,
            db_map=db_map,
            source_database=source_database,
        )
        if not perturbed.valid:
            return "perturbation_execution_failed", perturbed.error or perturbed.reason
        if not records_equivalent_with_multiplicity(
            baseline_outcome.original_records,
            perturbed.original_records or [],
        ):
            return "perturbation_oracle_changed", None
        if not records_equivalent_with_multiplicity(
            baseline_outcome.merged_records,
            perturbed.merged_records or [],
        ):
            return "perturbation_merge_changed", None
        return None
    finally:
        if cleanup_ops:
            cleanup_join_key_duplication(cleanup_ops, tag=_tag)
