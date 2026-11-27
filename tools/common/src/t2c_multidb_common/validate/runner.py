"""Execute Cypher on Neo4j and validate one decomposed row."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol

from t2c_multidb_common.validate.compare import records_equivalent, records_equivalent_strict
from t2c_multidb_common.validate.decomposed_preflight import preflight_decomposed_row
from t2c_multidb_common.validate.locality import check_locality_neo4j
from t2c_multidb_common.validate.merge import merge_decomposed_results
from t2c_multidb_common.validate.names import neo4j_db_for_dataset, parse_partition_alias, resolve_neo4j_database
from t2c_multidb_common.validate.neo4j_json import neo4j_records_to_json
from t2c_multidb_common.validate.perturbation import overlap_join_targets, validate_perturbation_join_keys

JsonRecord = dict[str, Any]


class CypherRunner(Protocol):
    def run(
        self,
        database: str,
        cypher: str,
        *,
        parameters: dict[str, Any] | None = None,
    ) -> list[JsonRecord]: ...


@dataclass(frozen=True)
class ValidationOutcome:
    valid: bool
    reason: str | None = None
    original_records: list[JsonRecord] | None = None
    merged_records: list[JsonRecord] | None = None
    sub_records: dict[str, list[JsonRecord]] | None = None
    error: str | None = None
    perturbation_checked: bool = False


def _records_from_neo4j_result(records: Any) -> list[JsonRecord]:
    raw = [dict(rec) for rec in records]
    return neo4j_records_to_json(raw, prune_long_lists=False)


class Neo4jRunner:
    """Thin wrapper around the official Neo4j Python driver."""

    def __init__(self, driver: Any, *, query_timeout_s: float | None = None) -> None:
        self._driver = driver
        self._query_timeout_s = query_timeout_s

    def run(
        self,
        database: str,
        cypher: str,
        *,
        parameters: dict[str, Any] | None = None,
    ) -> list[JsonRecord]:
        with self._driver.session(database=database) as session:
            query: Any = cypher
            if self._query_timeout_s is not None:
                try:
                    from neo4j import Query
                except ImportError as exc:
                    raise RuntimeError("neo4j driver required") from exc
                query = Query(cypher, timeout=self._query_timeout_s)
            result = session.run(query, parameters or {})
            return _records_from_neo4j_result(result)


def _resolve_source_database(
    row: dict[str, Any],
    *,
    db_map: dict[str, str] | None,
    source_database: str | None,
) -> str | None:
    if source_database:
        return source_database
    target_dbs = row.get("target_dbs") or []
    if target_dbs:
        parsed = parse_partition_alias(str(target_dbs[0]))
        if parsed:
            return neo4j_db_for_dataset(parsed[0], db_map)
    return None


def _check_locality_neo4j(
    row: dict[str, Any],
    *,
    partition_runner: CypherRunner,
    db_map: dict[str, str] | None,
    original_records: list[JsonRecord],
) -> ValidationOutcome | None:
    failure = check_locality_neo4j(
        row,
        partition_runner=partition_runner,
        db_map=db_map,
        original_records=original_records,
    )
    if failure is None:
        return None
    reason, detail = failure
    return ValidationOutcome(
        valid=False,
        reason=reason,
        error=detail,
        original_records=original_records,
    )


def _execute_decomposed_row(
    row: dict[str, Any],
    runner: CypherRunner,
    *,
    partition_runner: CypherRunner | None = None,
    db_map: dict[str, str] | None = None,
    source_database: str | None = None,
    strict_oracle: bool = False,
) -> ValidationOutcome:
    sub_runner = partition_runner or runner
    dec = row.get("phase2_decomposition")
    if not isinstance(dec, dict) or not dec.get("decomposable"):
        return ValidationOutcome(valid=False, reason="not_decomposable")

    cypher = row.get("cypher")
    if not cypher:
        return ValidationOutcome(valid=False, reason="missing_cypher")

    sub_cyphers = dec.get("sub_cyphers")
    merge_spec = dec.get("merge_spec")
    if not isinstance(sub_cyphers, dict) or not isinstance(merge_spec, dict):
        return ValidationOutcome(valid=False, reason="invalid_decomposition")

    source_db = _resolve_source_database(row, db_map=db_map, source_database=source_database)
    if not source_db:
        return ValidationOutcome(valid=False, reason="unknown_source_database")

    try:
        original_records = runner.run(source_db, str(cypher))
    except Exception as exc:
        return ValidationOutcome(valid=False, reason="original_query_failed", error=str(exc))

    sub_records: dict[str, list[JsonRecord]] = {}
    results_by_db: list[tuple[str, list[JsonRecord]]] = []
    order = merge_spec.get("target_db_order") or list(sub_cyphers.keys())
    for alias in order:
        sub = sub_cyphers.get(alias)
        if not sub:
            return ValidationOutcome(valid=False, reason="missing_sub_cypher", error=alias)
        partition_db = resolve_neo4j_database(str(alias), db_map=db_map)
        if not partition_db:
            return ValidationOutcome(
                valid=False,
                reason="unknown_partition_database",
                error=str(alias),
            )
        try:
            recs = sub_runner.run(partition_db, str(sub))
        except Exception as exc:
            return ValidationOutcome(
                valid=False,
                reason="sub_query_failed",
                error=f"{alias}: {exc}",
                original_records=original_records,
            )
        sub_records[alias] = recs
        results_by_db.append((alias, recs))

    join_steps = merge_spec.get("join_steps")
    keys = merge_spec.get("keys") or []
    if not keys and not join_steps:
        return ValidationOutcome(valid=False, reason="missing_merge_keys")

    merged = merge_decomposed_results(
        results_by_db,
        {**merge_spec, "target_db_order": order},
    )
    if strict_oracle:
        valid = records_equivalent_strict(original_records, merged)
    else:
        valid = records_equivalent(original_records, merged)
    reason = None if valid else "result_mismatch"
    return ValidationOutcome(
        valid=valid,
        reason=reason,
        original_records=original_records,
        merged_records=merged,
        sub_records=sub_records,
    )


def validate_decomposed_row(
    row: dict[str, Any],
    runner: CypherRunner,
    *,
    partition_runner: CypherRunner | None = None,
    db_map: dict[str, str] | None = None,
    source_database: str | None = None,
    skip_preflight: bool = False,
    skip_locality: bool = False,
    skip_locality_neo4j: bool = False,
    skip_perturbation: bool = False,
    strict_oracle: bool = False,
) -> ValidationOutcome:
    """Run original Cypher on source DB, sub-cyphers on partitions, merge, compare."""
    if not skip_preflight:
        preflight = preflight_decomposed_row(row, skip_locality=skip_locality)
        if preflight is not None:
            reason, error = preflight
            return ValidationOutcome(valid=False, reason=reason, error=error)

    outcome = _execute_decomposed_row(
        row,
        runner,
        partition_runner=partition_runner,
        db_map=db_map,
        source_database=source_database,
        strict_oracle=strict_oracle,
    )
    if not outcome.valid:
        return outcome

    source_db = _resolve_source_database(row, db_map=db_map, source_database=source_database)
    if (
        not skip_locality_neo4j
        and partition_runner is not None
        and source_db
        and outcome.original_records is not None
        and len(row.get("target_dbs") or []) >= 2
    ):
        locality_neo4j = _check_locality_neo4j(
            row,
            partition_runner=partition_runner,
            db_map=db_map,
            original_records=outcome.original_records,
        )
        if locality_neo4j is not None:
            return locality_neo4j

    if skip_perturbation or source_db is None:
        return outcome

    perturbation_failure = validate_perturbation_join_keys(
        row,
        runner,
        outcome,
        partition_runner=partition_runner,
        db_map=db_map,
        source_database=source_db,
        execute_fn=_execute_decomposed_row,
    )
    if perturbation_failure is not None:
        reason, error = perturbation_failure
        return ValidationOutcome(valid=False, reason=reason, error=error)

    if overlap_join_targets(row):
        return ValidationOutcome(
            valid=True,
            reason=outcome.reason,
            original_records=outcome.original_records,
            merged_records=outcome.merged_records,
            sub_records=outcome.sub_records,
            perturbation_checked=True,
        )
    return outcome
