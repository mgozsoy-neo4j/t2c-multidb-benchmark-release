"""Safe execution of model-submitted benchmark plans."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Protocol

from t2c_multidb_common.materialize.canonical import (
    DEFAULT_PARTITION_HOST_NEO4J_CONFIG,
)
from t2c_multidb_common.validate.merge import merge_decomposed_results
from t2c_multidb_common.validate.names import resolve_neo4j_database
from t2c_multidb_common.validate.neo4j_json import (
    LIST_PREVIEW_LEN,
    neo4j_records_to_json,
)
from t2c_multidb_evaluation.validate.propagate import (
    PROPAGATE_PLACEHOLDER,
    extract_lookup_keys,
    inject_propagate_keys,
    propagate_spec,
)

JsonObject = dict[str, Any]
_BLOCKED_CLAUSES = re.compile(
    r"\b(?:CREATE|DELETE|DETACH|SET|REMOVE|DROP|MERGE|LOAD\s+CSV|FOREACH|CALL|USE)\b",
    re.IGNORECASE,
)
_LINE_COMMENT = re.compile(r"//[^\n]*")
_BLOCK_COMMENT = re.compile(r"/\*.*?\*/", re.DOTALL)
_QUOTED = re.compile(r"'(?:\\.|''|[^'])*'|\"(?:\\.|\"\"|[^\"])*\"")
_PLACEHOLDER_PASSWORDS = frozenset({"unused", "dummy", "changeme"})


class CypherRunner(Protocol):
    def run(self, database: str, cypher: str) -> list[JsonObject]: ...


@dataclass(frozen=True)
class PlanExecution:
    success: bool
    sub_records: dict[str, list[JsonObject]]
    merged_records: list[JsonObject] | None
    executed_cyphers: dict[str, str]
    error_stage: str | None = None
    error: str | None = None
    result_rows_capped: bool = False
    result_row_cap: int | None = None
    result_list_item_cap: int | None = None
    result_cap_events: list[JsonObject] = field(default_factory=list)

    def as_json(self) -> JsonObject:
        return {
            "success": self.success,
            "sub_records": self.sub_records,
            "merged_records": self.merged_records,
            "executed_cyphers": self.executed_cyphers,
            "error_stage": self.error_stage,
            "error": self.error,
            "result_rows_capped": self.result_rows_capped,
            "result_row_cap": self.result_row_cap,
            "result_list_item_cap": self.result_list_item_cap,
            "result_cap_events": self.result_cap_events,
        }


def _strip_non_code(cypher: str) -> str:
    value = _BLOCK_COMMENT.sub(" ", cypher)
    value = _LINE_COMMENT.sub(" ", value)
    return _QUOTED.sub(" ", value)


def read_only_violation(cypher: str) -> str | None:
    """Return a blocked clause when a query is not read-only."""
    match = _BLOCKED_CLAUSES.search(_strip_non_code(cypher))
    return match.group(0).upper() if match else None


def is_placeholder_neo4j_password(password: str | None) -> bool:
    if password is None:
        return True
    return str(password).strip().lower() in _PLACEHOLDER_PASSWORDS


def _failure(
    stage: str,
    error: str,
    *,
    sub_records: dict[str, list[JsonObject]] | None = None,
    executed: dict[str, str] | None = None,
    result_row_cap: int | None = None,
    result_list_item_cap: int | None = None,
    result_cap_events: list[JsonObject] | None = None,
) -> PlanExecution:
    return PlanExecution(
        success=False,
        sub_records=sub_records or {},
        merged_records=None,
        executed_cyphers=executed or {},
        error_stage=stage,
        error=error,
        result_rows_capped=bool(result_cap_events),
        result_row_cap=result_row_cap,
        result_list_item_cap=result_list_item_cap,
        result_cap_events=result_cap_events or [],
    )


def execute_plan(
    submission: JsonObject,
    *,
    runner: CypherRunner,
    db_map: dict[str, str] | None = None,
    evaluation_max_rows: int | None = None,
    evaluation_max_list_items: int | None = None,
) -> PlanExecution:
    """Execute one validated plan and apply its submitted merge specification."""
    if evaluation_max_rows is not None and evaluation_max_rows <= 0:
        evaluation_max_rows = None
    if (
        evaluation_max_list_items is not None
        and evaluation_max_list_items <= 0
    ):
        evaluation_max_list_items = None
    steps = submission.get("steps")
    merge_spec = submission.get("merge_spec")
    if not isinstance(steps, list) or not isinstance(merge_spec, dict):
        return _failure("plan", "invalid steps or merge_spec")

    cypher_by_db: dict[str, str] = {}
    step_order: list[str] = []
    for step in steps:
        if not isinstance(step, dict):
            return _failure("plan", "step is not an object")
        database_id = str(step.get("database_id") or "")
        cypher = str(step.get("cypher") or "")
        if not database_id or not cypher:
            return _failure("plan", "step is missing database_id or cypher")
        if database_id in cypher_by_db:
            return _failure("plan", f"duplicate database step: {database_id}")
        violation = read_only_violation(cypher)
        if violation:
            return _failure(
                "safety",
                f"blocked non-read-only clause {violation} in {database_id}",
            )
        cypher_by_db[database_id] = cypher
        step_order.append(database_id)

    order_value = merge_spec.get("target_db_order")
    order = (
        [str(value) for value in order_value]
        if isinstance(order_value, list) and order_value
        else step_order
    )
    if set(order) != set(step_order) or len(order) != len(step_order):
        return _failure("plan", "target_db_order must contain every step exactly once")

    merge_type = str(merge_spec.get("type") or "")
    propagate = propagate_spec(merge_spec) if merge_type == "propagate_filter" else None
    sub_records: dict[str, list[JsonObject]] = {}
    propagation_records: dict[str, list[JsonObject]] = {}
    executed: dict[str, str] = {}
    results_by_db: list[tuple[str, list[JsonObject]]] = []
    result_cap_events: list[JsonObject] = []

    for index, database_id in enumerate(order):
        cypher = cypher_by_db[database_id]
        if propagate and index > 0 and PROPAGATE_PLACEHOLDER in cypher:
            driver_db = str(propagate.get("driver_db") or order[0])
            lookup_column = str(propagate.get("lookup_column") or "lookup_key")
            driver_rows = propagation_records.get(driver_db)
            if driver_rows is None:
                return _failure(
                    "propagate",
                    f"driver results unavailable: {driver_db}",
                    sub_records=sub_records,
                    executed=executed,
                )
            try:
                cypher = inject_propagate_keys(
                    cypher,
                    extract_lookup_keys(driver_rows, lookup_column),
                )
            except ValueError as exc:
                return _failure(
                    "propagate",
                    str(exc),
                    sub_records=sub_records,
                    executed=executed,
                )

        database = resolve_neo4j_database(database_id, db_map=db_map)
        if not database:
            return _failure(
                "routing",
                f"unknown database: {database_id}",
                sub_records=sub_records,
                executed=executed,
            )
        try:
            raw_rows = runner.run(database, cypher)
            propagation_records[database_id] = raw_rows
        except Exception as exc:
            return _failure(
                "subquery",
                f"{database_id}: {exc}",
                sub_records=sub_records,
                executed=executed,
            )
        if (
            evaluation_max_rows is not None
            and evaluation_max_rows > 0
            and len(raw_rows) > evaluation_max_rows
        ):
            result_cap_events.append(
                {
                    "stage": "subquery",
                    "database_id": database_id,
                    "original_rows": len(raw_rows),
                    "kept_rows": evaluation_max_rows,
                }
            )
            raw_rows = raw_rows[:evaluation_max_rows]
        rows = neo4j_records_to_json(
            raw_rows,
            prune_long_lists=evaluation_max_list_items is not None,
            list_preview_len=evaluation_max_list_items or LIST_PREVIEW_LEN,
        )
        sub_records[database_id] = rows
        executed[database_id] = cypher
        results_by_db.append((database_id, rows))

    try:
        def record_merge_cap(stage: str, original_rows: int, kept_rows: int) -> None:
            result_cap_events.append(
                {
                    "stage": stage,
                    "original_rows": original_rows,
                    "kept_rows": kept_rows,
                }
            )

        merged = merge_decomposed_results(
            results_by_db,
            {**merge_spec, "target_db_order": order},
            max_rows=evaluation_max_rows,
            on_cap=record_merge_cap,
        )
        safe_merged = neo4j_records_to_json(
            merged,
            prune_long_lists=evaluation_max_list_items is not None,
            list_preview_len=evaluation_max_list_items or LIST_PREVIEW_LEN,
        )
    except Exception as exc:
        return _failure(
            "merge",
            str(exc),
            sub_records=sub_records,
            executed=executed,
        )
    return PlanExecution(
        success=True,
        sub_records=sub_records,
        merged_records=safe_merged,
        executed_cyphers=executed,
        result_rows_capped=bool(result_cap_events),
        result_row_cap=evaluation_max_rows,
        result_list_item_cap=evaluation_max_list_items,
        result_cap_events=result_cap_events,
    )


class LiveExecutionEnvironment:
    """Lazily open the two database backends used by the benchmark."""

    def __init__(
        self,
        *,
        password: str | None = None,
        neo4j_config: Path | None = None,
        query_timeout_s: float = 30.0,
        evaluation_max_rows: int | None = None,
        evaluation_max_list_items: int | None = None,
    ) -> None:
        self.password = password
        self.neo4j_config = neo4j_config or DEFAULT_PARTITION_HOST_NEO4J_CONFIG
        self.query_timeout_s = query_timeout_s
        self.evaluation_max_rows = evaluation_max_rows
        self.evaluation_max_list_items = evaluation_max_list_items
        self._partition_runner: CypherRunner | None = None
        self._partition_db_map: dict[str, str] | None = None
        self._partition_drivers: tuple[Any, Any, Any] | None = None
        self._labs_runner: Any = None

    def _open_partition(self) -> tuple[CypherRunner, dict[str, str] | None]:
        if self._partition_runner is None:
            from t2c_multidb_common.materialize.config import load_dual_neo4j_config
            from t2c_multidb_common.materialize.drivers import open_dual_runners
            from t2c_multidb_common.validate.runner import Neo4jRunner

            if is_placeholder_neo4j_password(self.password):
                raise ValueError("partition execution requires NEO4J_PASSWORD")
            config = load_dual_neo4j_config(self.neo4j_config)
            source_driver, partition_driver, _, _ = open_dual_runners(
                config,
                password=self.password or "",
            )
            self._partition_runner = Neo4jRunner(
                partition_driver,
                query_timeout_s=self.query_timeout_s,
            )
            self._partition_db_map = config.db_map
            self._partition_drivers = (source_driver, partition_driver, config)
        return self._partition_runner, self._partition_db_map

    def _open_labs(self) -> CypherRunner:
        if self._labs_runner is None:
            from t2c_multidb_evaluation.synthetic.cross_db.neo4jlabs.runner import (
                Neo4jLabsRunner,
            )

            self._labs_runner = Neo4jLabsRunner.connect(
                query_timeout_s=self.query_timeout_s,
            )
        return self._labs_runner

    def execute(self, submission: JsonObject) -> PlanExecution:
        databases = [
            str(step.get("database_id") or "")
            for step in submission.get("steps") or []
            if isinstance(step, dict)
        ]
        uses_labs = bool(databases) and all(
            database.startswith("neo4jlabs_") for database in databases
        )
        if uses_labs:
            return execute_plan(
                submission,
                runner=self._open_labs(),
                evaluation_max_rows=self.evaluation_max_rows,
                evaluation_max_list_items=self.evaluation_max_list_items,
            )
        runner, db_map = self._open_partition()
        return execute_plan(
            submission,
            runner=runner,
            db_map=db_map,
            evaluation_max_rows=self.evaluation_max_rows,
            evaluation_max_list_items=self.evaluation_max_list_items,
        )

    def close(self) -> None:
        if self._labs_runner is not None:
            self._labs_runner.close()
            self._labs_runner = None
        if self._partition_drivers is not None:
            from t2c_multidb_common.materialize.drivers import close_dual_drivers

            source_driver, partition_driver, config = self._partition_drivers
            close_dual_drivers(source_driver, partition_driver, config)
            self._partition_drivers = None
            self._partition_runner = None

    def __enter__(self) -> LiveExecutionEnvironment:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()


PlanExecutor = Callable[[str, JsonObject, JsonObject], PlanExecution]
