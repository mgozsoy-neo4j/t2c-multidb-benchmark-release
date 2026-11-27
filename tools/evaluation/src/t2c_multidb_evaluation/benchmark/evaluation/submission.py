"""Offline structural, routing, merge, and result evaluation for submissions."""

from __future__ import annotations

import gzip
import hashlib
import inspect
import json
import logging
import multiprocessing
import queue
import signal
import time
from collections import Counter
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Callable, Iterable, Iterator

from jsonschema.validators import validator_for

from t2c_multidb_evaluation.benchmark.evaluation.execution import PlanExecution
from t2c_multidb_evaluation.benchmark.evaluation.metrics import (
    canonical_result_text,
    result_cell_token_jaccard,
    result_jaccard,
    result_value_jaccard,
    set_precision_recall_f1,
)
from t2c_multidb_evaluation.benchmark.evaluation.worker import (
    WorkerResourceMonitor,
    evaluation_process_context,
)
from t2c_multidb_common.validate.merge import merge_decomposed_results
from t2c_multidb_common.validate.neo4j_json import (
    LIST_PREVIEW_LEN,
    neo4j_records_to_json,
)

JsonObject = dict[str, Any]
log = logging.getLogger(__name__)


class _EvaluationTimeout(TimeoutError):
    pass


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def iter_jsonl(path: Path) -> Iterator[JsonObject]:
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                value = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_number}: invalid JSON: {exc}") from exc
            if not isinstance(value, dict):
                raise ValueError(f"{path}:{line_number}: expected an object")
            yield value


def load_jsonl(path: Path) -> list[JsonObject]:
    rows: list[JsonObject] = []
    for value in iter_jsonl(path):
        rows.append(value)
    return rows


def _by_id(rows: Iterable[JsonObject], *, label: str) -> dict[str, JsonObject]:
    result: dict[str, JsonObject] = {}
    for row in rows:
        instance_id = str(row.get("instance_id") or "")
        if not instance_id:
            raise ValueError(f"{label}: row missing instance_id")
        if instance_id in result:
            raise ValueError(f"{label}: duplicate instance_id {instance_id!r}")
        result[instance_id] = row
    return result


def _execution_gold_for_ids(
    path: Path,
    instance_ids: Iterable[str],
    *,
    max_pending: int = 8,
) -> Iterator[JsonObject]:
    """Yield execution-gold rows in evaluation order without retaining all rows.

    The benchmark release writes public examples and execution gold in the same
    order. A small pending buffer tolerates minor reordering without allowing the
    full, memory-heavy execution-gold file to accumulate in RAM.
    """
    requested = [str(instance_id) for instance_id in instance_ids]
    if not path.is_file():
        for _instance_id in requested:
            yield {}
        return

    requested_set = set(requested)
    pending: dict[str, JsonObject] = {}
    seen: set[str] = set()
    rows = iter_jsonl(path)
    exhausted = False
    for wanted in requested:
        while wanted not in pending and not exhausted:
            try:
                row = next(rows)
            except StopIteration:
                exhausted = True
                break
            instance_id = str(row.get("instance_id") or "")
            if instance_id not in requested_set:
                continue
            if instance_id in seen:
                raise ValueError(
                    f"execution gold: duplicate instance_id {instance_id!r}"
                )
            seen.add(instance_id)
            pending[instance_id] = row
            if len(pending) > max_pending:
                pending_ids = sorted(pending)
                raise ValueError(
                    "execution gold order differs from evaluation order; "
                    f"pending records exceed {max_pending}: {pending_ids}"
                )
        if wanted in pending:
            yield pending.pop(wanted)
        else:
            log.warning("Execution gold missing for %s", wanted)
            yield {}


def _predicted_databases(submission: JsonObject) -> list[str]:
    steps = submission.get("steps")
    if not isinstance(steps, list):
        return []
    return [
        str(step.get("database_id"))
        for step in steps
        if isinstance(step, dict) and step.get("database_id")
    ]


def _validate_submission(
    submission: JsonObject,
    public: JsonObject,
) -> list[str]:
    errors: list[str] = []
    decomposable = submission.get("decomposable")
    if not isinstance(decomposable, bool):
        errors.append("decomposable_must_be_boolean")
    steps = submission.get("steps")
    if not isinstance(steps, list):
        errors.append("steps_must_be_array")
        return errors
    merge_spec = submission.get("merge_spec")
    if decomposable is False:
        if steps:
            errors.append("non_decomposable_steps_must_be_empty")
        if "merge_spec" not in submission:
            errors.append("non_decomposable_merge_spec_is_required")
        elif merge_spec is not None:
            errors.append("non_decomposable_merge_spec_must_be_null")
        return errors
    if len(steps) < 2:
        errors.append("decomposable_steps_must_have_at_least_two_items")

    candidates = set(str(value) for value in public.get("candidate_schema_ids") or [])
    step_databases: set[str] = set()
    for index, step in enumerate(steps):
        if not isinstance(step, dict):
            errors.append(f"step_{index}_must_be_object")
            continue
        database_id = str(step.get("database_id") or "")
        if not database_id:
            errors.append(f"step_{index}_missing_database_id")
        elif database_id not in candidates:
            errors.append(f"step_{index}_database_outside_candidate_pool:{database_id}")
        elif database_id in step_databases:
            errors.append(f"duplicate_step_database:{database_id}")
        step_databases.add(database_id)
        if not str(step.get("cypher") or "").strip():
            errors.append(f"step_{index}_missing_cypher")

    if not isinstance(merge_spec, dict):
        errors.append("merge_spec_must_be_object")
    else:
        if not str(merge_spec.get("type") or ""):
            errors.append("merge_spec_missing_type")
        order_sensitive = merge_spec.get("order_sensitive")
        if not isinstance(order_sensitive, bool):
            errors.append("order_sensitive_must_be_boolean")
        order = merge_spec.get("target_db_order")
        if order is not None and not isinstance(order, list):
            errors.append("target_db_order_must_be_array")
        elif isinstance(order, list):
            outside = [str(value) for value in order if str(value) not in candidates]
            if outside:
                errors.append(f"target_db_order_outside_candidate_pool:{outside}")
        if order_sensitive is True and not order:
            errors.append("order_sensitive_merge_requires_target_db_order")
    return errors


def _freeze(value: Any) -> Any:
    if isinstance(value, dict):
        return tuple(sorted((str(key), _freeze(item)) for key, item in value.items()))
    if isinstance(value, list):
        return tuple(_freeze(item) for item in value)
    if isinstance(value, float):
        return ("float", round(value, 12))
    return value


def results_equivalent(
    predicted: list[JsonObject],
    expected: list[JsonObject],
    semantics: JsonObject,
) -> bool:
    """Compare typed result rows under ordered/unordered and bag/set semantics."""
    predicted_frozen = [_freeze(row) for row in predicted]
    expected_frozen = [_freeze(row) for row in expected]
    duplicates = str(semantics.get("duplicates") or "bag")
    ordered = str(semantics.get("row_order") or "unordered") == "ordered"
    if duplicates == "set":
        predicted_frozen = list(dict.fromkeys(predicted_frozen))
        expected_frozen = list(dict.fromkeys(expected_frozen))
    if ordered:
        return predicted_frozen == expected_frozen
    return Counter(predicted_frozen) == Counter(expected_frozen)


def _mean(values: list[float]) -> float | None:
    return sum(values) / len(values) if values else None


def _comparison_semantics(merge_spec: JsonObject) -> JsonObject:
    post_merge = merge_spec.get("post_merge")
    post_merge = post_merge if isinstance(post_merge, dict) else {}
    return {
        "row_order": (
            "ordered"
            if merge_spec.get("order_by") or post_merge.get("order_by")
            else "unordered"
        ),
        "duplicates": (
            "set"
            if merge_spec.get("distinct") or post_merge.get("distinct")
            else "bag"
        ),
    }


@contextmanager
def _time_limit(seconds: float | None, message: str) -> Iterator[None]:
    if seconds is None or seconds <= 0 or not hasattr(signal, "setitimer"):
        yield
        return

    previous_handler = signal.getsignal(signal.SIGALRM)
    previous_timer = signal.setitimer(signal.ITIMER_REAL, 0)

    def _handle_timeout(_signum: int, _frame: object) -> None:
        raise _EvaluationTimeout(message)

    signal.signal(signal.SIGALRM, _handle_timeout)
    signal.setitimer(signal.ITIMER_REAL, seconds)
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous_handler)
        if previous_timer[0] > 0:
            signal.setitimer(signal.ITIMER_REAL, previous_timer[0], previous_timer[1])


def _contract_errors(schema: JsonObject, value: JsonObject) -> list[str]:
    validator_type = validator_for(schema)
    validator_type.check_schema(schema)
    validator = validator_type(schema)
    errors = sorted(
        validator.iter_errors(value),
        key=lambda error: (list(error.path), error.message),
    )
    return [
        f"{'.'.join(str(part) for part in error.path) or '<root>'}: {error.message}"
        for error in errors
    ]


def load_collection_statuses(path: Path | None) -> dict[str, JsonObject]:
    """Load local/exported records, retaining the latest retry for each ID."""
    if path is None or not path.is_file():
        return {}
    result: dict[str, JsonObject] = {}
    for record in load_jsonl(path):
        instance_id = str(record.get("instance_id") or "")
        if not instance_id:
            raise ValueError("collection records: row missing instance_id")
        result[instance_id] = record
    return result


def _rate(numerator: int, denominator: int) -> float | None:
    return numerator / denominator if denominator else None


def _domain(expected_databases: list[str]) -> str:
    if not expected_databases:
        return "unknown"
    first = expected_databases[0]
    if first.startswith("neo4jlabs_"):
        return "neo4jlabs"
    return first.rsplit("_db_", 1)[0] if "_db_" in first else first


def _report_data_source(public: JsonObject) -> str | None:
    data_source = str(public.get("data_source") or "")
    benchmark_group = str(public.get("benchmark_group") or "")
    if benchmark_group == "G2" and data_source == "T2C-MultiDB-Synth-G4":
        return "T2C-MultiDB-Synth"
    if (
        benchmark_group == "G3"
        and data_source == "T2C-MultiDB-CrossSynth-Neo4jLabs-G5"
    ):
        return "T2C-MultiDB-CrossSynth-Neo4jLabs"
    return data_source or None


def _oracle_merge(
    submission: JsonObject,
    execution_gold: JsonObject,
    expected_final: list[JsonObject],
    semantics: JsonObject,
    *,
    timeout_s: float | None = None,
    evaluation_max_rows: int | None = None,
) -> tuple[bool, bool, str | None]:
    steps = submission.get("steps")
    merge_spec = submission.get("merge_spec")
    expected_intermediate = execution_gold.get("expected_intermediate")
    if (
        not isinstance(steps, list)
        or not isinstance(merge_spec, dict)
        or not isinstance(expected_intermediate, dict)
    ):
        return False, False, None
    results: list[tuple[str, list[JsonObject]]] = []
    for step in steps:
        if not isinstance(step, dict):
            return True, False, "step is not an object"
        database_id = str(step.get("database_id") or "")
        rows = expected_intermediate.get(database_id)
        if not isinstance(rows, list):
            return True, False, f"no gold intermediate for {database_id}"
        results.append((database_id, rows))
    try:
        timeout_label = f"{timeout_s:g}" if timeout_s else "disabled"
        with _time_limit(
            timeout_s,
            f"oracle_merge_timeout_after_{timeout_label}_seconds",
        ):
            merged = merge_decomposed_results(
                results,
                merge_spec,
                max_rows=evaluation_max_rows,
            )
            exact = results_equivalent(merged, expected_final, semantics)
    except Exception as exc:
        return True, False, str(exc)
    return True, exact, None


def _oracle_merge_status(
    applicable: bool,
    exact: bool | None,
    error: str | None,
) -> str:
    if not applicable:
        return "not_applicable"
    if error:
        return "timeout" if "timeout" in error else "error"
    return "exact" if exact is True else "mismatch"


def _summarize_items(rows: list[JsonObject]) -> JsonObject:
    submitted = [row for row in rows if row.get("submitted")]
    execution_attempted = [row for row in rows if row.get("execution_attempted")]
    execution_enabled = any(row.get("execution_enabled") for row in rows)
    oracle_merge = [row for row in rows if row.get("oracle_merge_applicable")]
    oracle_merge_statuses = Counter(
        str(row.get("oracle_merge_status") or "unknown") for row in rows
    )
    oracle_merge_errors = Counter(
        str(row.get("oracle_merge_error"))
        for row in oracle_merge
        if row.get("oracle_merge_error")
    )
    target_order = [row for row in rows if row.get("target_order_applicable")]
    subquery_total = sum(int(row.get("subquery_reference_total") or 0) for row in rows)
    subquery_exact = sum(int(row.get("subquery_reference_exact") or 0) for row in rows)
    subquery_jaccard_sum = sum(
        float(row.get("subquery_jaccard_sum") or 0.0) for row in rows
    )
    subquery_value_jaccard_sum = sum(
        float(row.get("subquery_value_jaccard_sum") or 0.0) for row in rows
    )
    subquery_cell_token_jaccard_sum = sum(
        float(row.get("subquery_cell_token_jaccard_sum") or 0.0) for row in rows
    )
    collection_counts = Counter(str(row.get("collection_status") or "unknown") for row in rows)
    collection_errors = Counter(
        str(error.get("message") or error.get("type") or "unknown")
        for row in rows
        if isinstance((error := row.get("collection_error")), dict)
    )
    execution_failures = Counter(
        str(row.get("execution_error_stage"))
        for row in execution_attempted
        if row.get("execution_error_stage")
    )
    end_to_end_exact = sum(bool(row.get("end_to_end_exact")) for row in rows)

    result: JsonObject = {
        "examples": len(rows),
        "submitted": len(submitted),
        "coverage_rate": _rate(len(submitted), len(rows)),
        "format_valid": sum(bool(row.get("format_valid")) for row in rows),
        "contract_valid": sum(bool(row.get("contract_valid")) for row in rows),
        "decomposition_exact": sum(
            bool(row.get("decomposition_exact")) for row in rows
        ),
        "routing_exact": sum(bool(row.get("routing_exact")) for row in rows),
        "order_semantics_exact": sum(
            bool(row.get("order_semantics_exact")) for row in rows
        ),
        "target_order_applicable": len(target_order),
        "target_order_exact": sum(
            bool(row.get("target_order_exact")) for row in target_order
        ),
        "merge_type_exact": sum(bool(row.get("merge_type_exact")) for row in rows),
        "merge_spec_exact": sum(bool(row.get("merge_spec_exact")) for row in rows),
        "routing_precision_macro": _mean(
            [float(row["routing_precision"]) for row in rows if "routing_precision" in row]
        ),
        "routing_recall_macro": _mean(
            [float(row["routing_recall"]) for row in rows if "routing_recall" in row]
        ),
        "routing_f1_macro": _mean(
            [float(row["routing_f1"]) for row in rows if "routing_f1" in row]
        ),
        "execution_attempted": len(execution_attempted),
        "execution_success": sum(
            bool(row.get("execution_success")) for row in execution_attempted
        ),
        "execution_failure_stages": dict(sorted(execution_failures.items())),
        "evaluation_result_rows_capped": sum(
            bool(row.get("evaluation_result_rows_capped")) for row in rows
        ),
        "subquery_reference_total": subquery_total,
        "subquery_reference_exact": subquery_exact,
        "subquery_execution_accuracy": _rate(subquery_exact, subquery_total),
        "subquery_result_jaccard_macro": (
            subquery_jaccard_sum / subquery_total if subquery_total else None
        ),
        "subquery_result_value_jaccard_macro": (
            subquery_value_jaccard_sum / subquery_total if subquery_total else None
        ),
        "subquery_result_cell_token_jaccard_macro": (
            subquery_cell_token_jaccard_sum / subquery_total
            if subquery_total
            else None
        ),
        "merge_execution_success": sum(
            bool(row.get("merge_execution_success")) for row in execution_attempted
        ),
        "end_to_end_exact": end_to_end_exact,
        "end_to_end_accuracy": _rate(
            end_to_end_exact,
            len(rows),
        )
        if execution_enabled
        else None,
        "end_to_end_result_jaccard_macro": (
            sum(float(row.get("end_to_end_jaccard") or 0.0) for row in rows)
            / len(rows)
            if execution_enabled and rows
            else None
        ),
        "end_to_end_result_value_jaccard_macro": (
            sum(float(row.get("end_to_end_value_jaccard") or 0.0) for row in rows)
            / len(rows)
            if execution_enabled and rows
            else None
        ),
        "end_to_end_result_cell_token_jaccard_macro": (
            sum(float(row.get("end_to_end_cell_token_jaccard") or 0.0) for row in rows)
            / len(rows)
            if execution_enabled and rows
            else None
        ),
        "oracle_merge_applicable": len(oracle_merge),
        "oracle_merge_exact": sum(
            bool(row.get("oracle_merge_exact")) for row in oracle_merge
        ),
        "oracle_merge_error_count": sum(oracle_merge_errors.values()),
        "oracle_merge_errors": dict(sorted(oracle_merge_errors.items())),
        "oracle_merge_statuses": dict(sorted(oracle_merge_statuses.items())),
        "oracle_merge_accuracy": _rate(
            sum(bool(row.get("oracle_merge_exact")) for row in oracle_merge),
            len(oracle_merge),
        ),
        "collection_statuses": dict(sorted(collection_counts.items())),
        "collection_errors": dict(sorted(collection_errors.items())),
    }
    # Backward-compatible names for pre-execution result submissions.
    result["intermediate_result_comparable"] = subquery_total
    result["intermediate_result_exact"] = subquery_exact
    result["final_result_comparable"] = len(execution_attempted)
    result["final_result_exact"] = result["end_to_end_exact"]
    return result


def _grouped_reports(items: list[JsonObject]) -> JsonObject:
    dimensions = (
        "benchmark_group",
        "data_source",
        "difficulty",
        "merge_type",
        "database_count",
        "candidate_pool_size",
        "domain",
    )
    reports: JsonObject = {}
    for dimension in dimensions:
        values = sorted({str(item.get(dimension) or "unknown") for item in items})
        reports[dimension] = {
            value: _summarize_items(
                [
                    item
                    for item in items
                    if str(item.get(dimension) or "unknown") == value
                ]
            )
            for value in values
        }
    return reports


def write_text_metric_inputs(path: Path, items: list[JsonObject]) -> None:
    """Persist canonical text inputs separately so text metrics can be rerun."""
    path.parent.mkdir(parents=True, exist_ok=True)
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "wt", encoding="utf-8") as stream:
        for item in items:
            if (
                "_predicted_result_text" not in item
                or "_expected_result_text" not in item
            ):
                continue
            stream.write(
                json.dumps(
                    {
                        "instance_id": item.get("instance_id"),
                        "prediction": str(item.get("_predicted_result_text") or ""),
                        "reference": str(item.get("_expected_result_text") or ""),
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )


def _execution_cache_file(cache_dir: Path, instance_id: str) -> Path:
    digest = hashlib.sha256(instance_id.encode("utf-8")).hexdigest()[:16]
    return cache_dir / f"{digest}.json.gz"


def _plan_execution_from_json(value: JsonObject) -> PlanExecution:
    sub_records = value.get("sub_records")
    merged_records = value.get("merged_records")
    executed_cyphers = value.get("executed_cyphers")
    result_cap_events = value.get("result_cap_events")
    return PlanExecution(
        success=bool(value.get("success")),
        sub_records=sub_records if isinstance(sub_records, dict) else {},
        merged_records=merged_records if isinstance(merged_records, list) else None,
        executed_cyphers=executed_cyphers if isinstance(executed_cyphers, dict) else {},
        error_stage=(
            str(value["error_stage"]) if value.get("error_stage") is not None else None
        ),
        error=str(value["error"]) if value.get("error") is not None else None,
        result_rows_capped=bool(value.get("result_rows_capped")),
        result_row_cap=(
            int(value["result_row_cap"])
            if value.get("result_row_cap") is not None
            else None
        ),
        result_list_item_cap=(
            int(value["result_list_item_cap"])
            if value.get("result_list_item_cap") is not None
            else None
        ),
        result_cap_events=(
            result_cap_events if isinstance(result_cap_events, list) else []
        ),
    )


def _read_execution_cache(cache_dir: Path | None, instance_id: str) -> PlanExecution | None:
    if cache_dir is None:
        return None
    path = _execution_cache_file(cache_dir, instance_id)
    if not path.is_file():
        return None
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        payload = json.load(stream)
    if not isinstance(payload, dict) or payload.get("instance_id") != instance_id:
        return None
    execution = payload.get("execution")
    if not isinstance(execution, dict):
        return None
    return _plan_execution_from_json(execution)


def _write_execution_cache(
    cache_dir: Path | None,
    instance_id: str,
    execution: PlanExecution,
) -> None:
    if cache_dir is None:
        return
    cache_dir.mkdir(parents=True, exist_ok=True)
    path = _execution_cache_file(cache_dir, instance_id)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    with gzip.open(tmp_path, "wt", encoding="utf-8") as stream:
        json.dump(
            {
                "instance_id": instance_id,
                "execution": execution.as_json(),
            },
            stream,
            ensure_ascii=False,
        )
    tmp_path.replace(path)


def _append_item_checkpoint(path: Path | None, item: JsonObject) -> None:
    if path is None:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    compact = {key: value for key, value in item.items() if not key.startswith("_")}
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(compact, ensure_ascii=False) + "\n")
        stream.flush()


def _append_text_metric_input(path: Path | None, record: JsonObject | None) -> None:
    if path is None or record is None:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "at", encoding="utf-8") as stream:
        stream.write(json.dumps(record, ensure_ascii=False) + "\n")
        stream.flush()


def _is_worker_failure(item: JsonObject) -> bool:
    return item.get("execution_error_stage") == "evaluation_worker"


def _prefer_checkpoint_item(candidate: JsonObject, existing: JsonObject | None) -> bool:
    if existing is None:
        return True
    if _is_worker_failure(existing) and not _is_worker_failure(candidate):
        return True
    if _is_worker_failure(candidate) and not _is_worker_failure(existing):
        return False
    return True


def _load_item_checkpoints(path: Path | None) -> dict[str, JsonObject]:
    if path is None or not path.is_file():
        return {}
    result: dict[str, JsonObject] = {}
    with path.open("r", encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            record = json.loads(line)
            if not isinstance(record, dict):
                continue
            instance_id = str(record.get("instance_id") or "")
            if not instance_id:
                continue
            if _prefer_checkpoint_item(record, result.get(instance_id)):
                result[instance_id] = record
    return result


def _load_text_metric_inputs(path: Path | None) -> dict[str, JsonObject]:
    if path is None or not path.is_file():
        return {}
    return {
        str(row.get("instance_id") or ""): row
        for row in iter_jsonl(path)
        if row.get("instance_id")
    }


def _text_metric_input_from_execution_cache(
    *,
    instance_id: str,
    gold: JsonObject,
    execution_gold: JsonObject,
    execution_cache_dir: Path | None,
    text_metrics_max_rows: int | None,
    evaluation_max_rows: int | None,
    evaluation_max_list_items: int | None,
) -> JsonObject | None:
    expected_final = execution_gold.get("expected_final")
    expected_final = expected_final if isinstance(expected_final, list) else []
    if (
        evaluation_max_rows is not None
        and evaluation_max_rows > 0
        and len(expected_final) > evaluation_max_rows
    ):
        expected_final = expected_final[:evaluation_max_rows]
    expected_final = neo4j_records_to_json(
        expected_final,
        prune_long_lists=evaluation_max_list_items is not None,
        list_preview_len=evaluation_max_list_items or LIST_PREVIEW_LEN,
    )
    gold_merge = gold.get("merge_spec")
    gold_merge = gold_merge if isinstance(gold_merge, dict) else {}
    semantics = _comparison_semantics(gold_merge)
    expected_result_text = canonical_result_text(
        expected_final,
        ordered=semantics.get("row_order") == "ordered",
        duplicates=str(semantics.get("duplicates") or "bag"),
        prune_long_values=False,
        max_rows=text_metrics_max_rows,
        max_list_items=evaluation_max_list_items or LIST_PREVIEW_LEN,
    )
    predicted_result_text = ""
    execution = _read_execution_cache(execution_cache_dir, instance_id)
    if execution is not None and execution.merged_records is not None:
        merged_records = execution.merged_records
        if (
            evaluation_max_rows is not None
            and evaluation_max_rows > 0
            and len(merged_records) > evaluation_max_rows
        ):
            merged_records = merged_records[:evaluation_max_rows]
        merged_records = neo4j_records_to_json(
            merged_records,
            prune_long_lists=evaluation_max_list_items is not None,
            list_preview_len=evaluation_max_list_items or LIST_PREVIEW_LEN,
        )
        predicted_result_text = canonical_result_text(
            merged_records,
            ordered=semantics.get("row_order") == "ordered",
            duplicates=str(semantics.get("duplicates") or "bag"),
            prune_long_values=False,
            max_rows=text_metrics_max_rows,
            max_list_items=evaluation_max_list_items or LIST_PREVIEW_LEN,
        )
    return {
        "instance_id": instance_id,
        "prediction": predicted_result_text,
        "reference": expected_result_text,
    }


def _child_exit_error(prefix: str, exitcode: int | None) -> str:
    if exitcode is None:
        return f"{prefix}_child_exit_unknown"
    if exitcode < 0:
        return f"{prefix}_process_killed_signal_{abs(exitcode)}"
    return f"{prefix}_process_exit_{exitcode}"


def _mark_evaluation_worker_failure(
    item: JsonObject,
    *,
    error: str,
    worker_stage: str | None = None,
    peak_rss_bytes: int | None = None,
    peak_system_memory_percent: float | None = None,
    executor_enabled: bool,
    oracle_merge_enabled: bool,
) -> JsonObject:
    item["execution_enabled"] = executor_enabled
    item["execution_metrics_peak_rss_bytes"] = peak_rss_bytes
    item["execution_metrics_system_memory_percent_peak"] = (
        peak_system_memory_percent
    )
    if worker_stage:
        item["evaluation_worker_stage"] = worker_stage
    if oracle_merge_enabled and item.get("submitted"):
        item["oracle_merge_applicable"] = True
        item["oracle_merge_exact"] = False
        item["oracle_merge_error"] = error
        item["oracle_merge_status"] = "error"
    if executor_enabled and item.get("submitted") and item.get("format_valid"):
        item["execution_attempted"] = True
        item["execution_success"] = False
        item["execution_error_stage"] = "evaluation_worker"
        item["execution_error"] = error
        item["merge_execution_success"] = False
        item["end_to_end_exact"] = False
        item["end_to_end_jaccard"] = 0.0
        item["end_to_end_value_jaccard"] = 0.0
        item["end_to_end_cell_token_jaccard"] = 0.0
    return item


def apply_text_metrics_to_items(
    items: list[JsonObject],
    text_metrics: JsonObject,
) -> None:
    google_bleu_values = text_metrics.get("google_bleu_per_instance")
    if (
        isinstance(google_bleu_values, list)
        and len(google_bleu_values) == len(items)
    ):
        for item, value in zip(items, google_bleu_values, strict=True):
            if value is not None:
                item["end_to_end_google_bleu"] = float(value)
        text_metrics["google_bleu_per_instance_count"] = sum(
            value is not None for value in google_bleu_values
        )
        text_metrics.pop("google_bleu_per_instance", None)
    rouge_values = text_metrics.get("rouge_l_per_instance")
    if isinstance(rouge_values, list) and len(rouge_values) == len(items):
        for item, value in zip(items, rouge_values, strict=True):
            if value is not None:
                item["end_to_end_rouge_l"] = float(value)
        text_metrics["rouge_l_per_instance_count"] = sum(
            value is not None for value in rouge_values
        )
        text_metrics.pop("rouge_l_per_instance", None)
    per_instance_errors = text_metrics.get("per_instance_errors")
    if (
        isinstance(per_instance_errors, list)
        and len(per_instance_errors) == len(items)
    ):
        for item, error in zip(items, per_instance_errors, strict=True):
            if error:
                item["text_metrics_error"] = str(error)
        text_metrics["per_instance_error_count"] = sum(
            error is not None for error in per_instance_errors
        )
        text_metrics.pop("per_instance_errors", None)
    peak_rss_values = text_metrics.get("peak_rss_bytes_per_instance")
    if isinstance(peak_rss_values, list) and len(peak_rss_values) == len(items):
        for item, value in zip(items, peak_rss_values, strict=True):
            if value is not None:
                item["text_metrics_peak_rss_bytes"] = int(value)
        text_metrics.pop("peak_rss_bytes_per_instance", None)
    memory_percent_values = text_metrics.get(
        "system_memory_percent_peak_per_instance"
    )
    if (
        isinstance(memory_percent_values, list)
        and len(memory_percent_values) == len(items)
    ):
        for item, value in zip(items, memory_percent_values, strict=True):
            if value is not None:
                item["text_metrics_system_memory_percent_peak"] = float(value)
        text_metrics.pop("system_memory_percent_peak_per_instance", None)


def _evaluate_one_item(
    *,
    instance_id: str,
    public: JsonObject,
    gold: JsonObject,
    execution_gold: JsonObject,
    submission: JsonObject | None,
    collection_record: JsonObject,
    schema: JsonObject,
    executor: Callable[[str, JsonObject, JsonObject], PlanExecution] | None,
    oracle_merge_enabled: bool,
    oracle_merge_timeout_s: float | None,
    execution_cache_dir: Path | None,
    text_metrics_max_rows: int | None,
    evaluation_max_rows: int | None,
    evaluation_max_list_items: int | None,
    stage_callback: Callable[[str], None] | None = None,
) -> tuple[JsonObject, JsonObject | None]:
    def set_stage(stage: str) -> None:
        if stage_callback is not None:
            stage_callback(stage)

    gold_merge = gold.get("merge_spec")
    gold_merge = gold_merge if isinstance(gold_merge, dict) else {}
    expected_intermediate = execution_gold.get("expected_intermediate")
    expected_intermediate = (
        expected_intermediate if isinstance(expected_intermediate, dict) else {}
    )
    expected_final = execution_gold.get("expected_final")
    expected_final = expected_final if isinstance(expected_final, list) else []
    result_cap_events: list[JsonObject] = []
    if evaluation_max_rows is not None and evaluation_max_rows > 0:
        capped_intermediate: JsonObject = {}
        for database_id, rows in expected_intermediate.items():
            if isinstance(rows, list) and len(rows) > evaluation_max_rows:
                result_cap_events.append(
                    {
                        "source": "gold",
                        "stage": "subquery",
                        "database_id": database_id,
                        "original_rows": len(rows),
                        "kept_rows": evaluation_max_rows,
                    }
                )
                capped_intermediate[database_id] = rows[:evaluation_max_rows]
            else:
                capped_intermediate[database_id] = rows
        expected_intermediate = capped_intermediate
        if len(expected_final) > evaluation_max_rows:
            result_cap_events.append(
                {
                    "source": "gold",
                    "stage": "final",
                    "original_rows": len(expected_final),
                    "kept_rows": evaluation_max_rows,
                }
            )
            expected_final = expected_final[:evaluation_max_rows]
    normalized_intermediate: JsonObject = {}
    for database_id, rows in expected_intermediate.items():
        normalized_intermediate[database_id] = (
            neo4j_records_to_json(
                rows,
                prune_long_lists=evaluation_max_list_items is not None,
                list_preview_len=evaluation_max_list_items or LIST_PREVIEW_LEN,
            )
            if isinstance(rows, list)
            else rows
        )
    expected_intermediate = normalized_intermediate
    expected_final = neo4j_records_to_json(
        expected_final,
        prune_long_lists=evaluation_max_list_items is not None,
        list_preview_len=evaluation_max_list_items or LIST_PREVIEW_LEN,
    )
    expected_order = _predicted_databases(gold)
    expected_set = set(expected_order)
    semantics = _comparison_semantics(gold_merge)
    item: JsonObject = {
        "instance_id": instance_id,
        "benchmark_group": public.get("benchmark_group"),
        "data_source": _report_data_source(public),
        "data_source_raw": public.get("data_source"),
        "difficulty": public.get("difficulty"),
        "merge_type": gold_merge.get("type"),
        "database_count": len(expected_set),
        "candidate_pool_size": len(public.get("candidate_schema_ids") or []),
        "domain": _domain(expected_order),
        "expected_databases": sorted(expected_set),
        "target_order_applicable": gold_merge.get("order_sensitive") is True,
        "collection_status": collection_record.get("status") or (
            "parsed" if submission else "missing"
        ),
        "collection_error": collection_record.get("error"),
        "execution_enabled": executor is not None,
        "subquery_reference_total": (
            len(expected_intermediate) if executor is not None else 0
        ),
        "subquery_reference_exact": 0,
        "subquery_jaccard_sum": 0.0,
        "subquery_value_jaccard_sum": 0.0,
        "subquery_cell_token_jaccard_sum": 0.0,
        "evaluation_result_rows_capped": bool(result_cap_events),
        "evaluation_result_row_cap": evaluation_max_rows,
        "evaluation_result_list_item_cap": evaluation_max_list_items,
        "evaluation_result_cap_events": result_cap_events,
    }
    expected_result_text: str | None = None
    predicted_result_text = ""
    if executor is not None:
        ordered = semantics.get("row_order") == "ordered"
        expected_result_text = canonical_result_text(
            expected_final,
            ordered=ordered,
            duplicates=str(semantics.get("duplicates") or "bag"),
            prune_long_values=False,
            max_rows=text_metrics_max_rows,
            max_list_items=evaluation_max_list_items or LIST_PREVIEW_LEN,
        )
    if submission is None:
        item.update(
            {
                "submitted": False,
                "format_valid": False,
                "contract_valid": False,
                "errors": ["missing_submission"],
                "contract_errors": ["missing_submission"],
                "decomposition_exact": False,
                "routing_exact": False,
                "routing_precision": 0.0,
                "routing_recall": 0.0,
                "routing_f1": 0.0,
                "order_semantics_exact": False,
                "target_order_exact": (
                    False if item["target_order_applicable"] else None
                ),
                "merge_type_exact": False,
                "merge_spec_exact": False,
                "execution_attempted": False,
                "oracle_merge_applicable": False,
                "oracle_merge_status": "not_applicable",
            }
        )
        text_input = (
            {
                "instance_id": instance_id,
                "prediction": predicted_result_text,
                "reference": expected_result_text,
            }
            if expected_result_text is not None
            else None
        )
        return item, text_input

    errors = _validate_submission(submission, public)
    contract_errors = _contract_errors(schema, submission)
    predicted_order = _predicted_databases(submission)
    predicted_set = set(predicted_order)
    precision, recall, f1 = set_precision_recall_f1(
        predicted_set,
        expected_set,
    )
    submitted_merge = submission.get("merge_spec")
    submitted_merge = submitted_merge if isinstance(submitted_merge, dict) else {}
    submitted_target_order = [
        str(value) for value in submitted_merge.get("target_db_order") or []
    ]
    gold_target_order = [
        str(value) for value in gold_merge.get("target_db_order") or []
    ]
    item.update(
        {
            "submitted": True,
            "format_valid": not errors,
            "contract_valid": not contract_errors,
            "errors": errors,
            "contract_errors": contract_errors,
            "collection_validation_errors": collection_record.get(
                "validation_errors"
            )
            or [],
            "decomposition_exact": (
                submission.get("decomposable") == gold.get("decomposable")
            ),
            "predicted_databases": sorted(predicted_set),
            "routing_exact": predicted_set == expected_set,
            "routing_precision": precision,
            "routing_recall": recall,
            "routing_f1": f1,
            "order_semantics_exact": (
                submitted_merge.get("order_sensitive")
                == gold_merge.get("order_sensitive")
            ),
            "target_order_exact": (
                submitted_target_order == gold_target_order
                if item["target_order_applicable"]
                else None
            ),
            "merge_type_exact": (
                submitted_merge.get("type") == gold_merge.get("type")
            ),
            "merge_spec_exact": submitted_merge == gold_merge,
            "execution_attempted": False,
        }
    )

    if oracle_merge_enabled:
        set_stage("oracle_merge")
        oracle_applicable, oracle_exact, oracle_error = _oracle_merge(
            submission,
            execution_gold,
            expected_final,
            semantics,
            timeout_s=oracle_merge_timeout_s,
            evaluation_max_rows=evaluation_max_rows,
        )
    else:
        oracle_applicable, oracle_exact, oracle_error = False, None, None
    item.update(
        {
            "oracle_merge_applicable": oracle_applicable,
            "oracle_merge_exact": oracle_exact if oracle_applicable else None,
            "oracle_merge_error": oracle_error,
            "oracle_merge_status": _oracle_merge_status(
                oracle_applicable,
                oracle_exact if oracle_applicable else None,
                oracle_error,
            ),
        }
    )

    if executor is not None and not errors and submission.get("decomposable") is True:
        item["execution_attempted"] = True
        set_stage("read_execution_cache")
        execution = _read_execution_cache(execution_cache_dir, instance_id)
        execution_cache_hit = execution is not None
        if execution_cache_hit:
            assert execution is not None
            log.info("Using cached execution output for %s", instance_id)
        else:
            try:
                set_stage("execute_plan")
                execution = executor(instance_id, public, submission)
            except Exception as exc:
                execution = PlanExecution(
                    success=False,
                    sub_records={},
                    merged_records=None,
                    executed_cyphers={},
                    error_stage="environment",
                    error=str(exc),
                )
        if evaluation_max_rows is not None and evaluation_max_rows > 0:
            execution_cap_events = list(execution.result_cap_events)
            capped_sub_records: dict[str, list[JsonObject]] = {}
            for database_id, rows in execution.sub_records.items():
                if len(rows) > evaluation_max_rows:
                    execution_cap_events.append(
                        {
                            "source": "prediction",
                            "stage": "subquery",
                            "database_id": database_id,
                            "original_rows": len(rows),
                            "kept_rows": evaluation_max_rows,
                        }
                    )
                    capped_sub_records[database_id] = rows[:evaluation_max_rows]
                else:
                    capped_sub_records[database_id] = rows
            capped_merged_records = execution.merged_records
            if (
                capped_merged_records is not None
                and len(capped_merged_records) > evaluation_max_rows
            ):
                execution_cap_events.append(
                    {
                        "source": "prediction",
                        "stage": "final",
                        "original_rows": len(capped_merged_records),
                        "kept_rows": evaluation_max_rows,
                    }
                )
                capped_merged_records = capped_merged_records[:evaluation_max_rows]
            if execution_cap_events or execution.result_rows_capped:
                execution = PlanExecution(
                    success=execution.success,
                    sub_records=capped_sub_records,
                    merged_records=capped_merged_records,
                    executed_cyphers=execution.executed_cyphers,
                    error_stage=execution.error_stage,
                    error=execution.error,
                    result_rows_capped=True,
                    result_row_cap=evaluation_max_rows,
                    result_list_item_cap=evaluation_max_list_items,
                    result_cap_events=execution_cap_events,
                )
        if evaluation_max_list_items is not None:
            normalized_sub_records = {
                database_id: neo4j_records_to_json(
                    rows,
                    prune_long_lists=True,
                    list_preview_len=evaluation_max_list_items,
                )
                for database_id, rows in execution.sub_records.items()
            }
            normalized_merged_records = (
                neo4j_records_to_json(
                    execution.merged_records,
                    prune_long_lists=True,
                    list_preview_len=evaluation_max_list_items,
                )
                if execution.merged_records is not None
                else None
            )
            execution = PlanExecution(
                success=execution.success,
                sub_records=normalized_sub_records,
                merged_records=normalized_merged_records,
                executed_cyphers=execution.executed_cyphers,
                error_stage=execution.error_stage,
                error=execution.error,
                result_rows_capped=execution.result_rows_capped,
                result_row_cap=execution.result_row_cap,
                result_list_item_cap=evaluation_max_list_items,
                result_cap_events=execution.result_cap_events,
            )
        if not execution_cache_hit:
            set_stage("write_execution_cache")
            _write_execution_cache(execution_cache_dir, instance_id, execution)
        if execution.result_rows_capped:
            item["evaluation_result_rows_capped"] = True
            item["evaluation_result_cap_events"].extend(
                {
                    **event,
                    "source": event.get("source") or "prediction",
                }
                for event in execution.result_cap_events
            )
        set_stage("score_intermediate_results")
        per_database: JsonObject = {}
        exact_count = 0
        jaccard_sum = 0.0
        value_jaccard_sum = 0.0
        cell_token_jaccard_sum = 0.0
        for database_id, expected_rows in expected_intermediate.items():
            predicted_rows = execution.sub_records.get(database_id)
            exact = bool(
                isinstance(expected_rows, list)
                and isinstance(predicted_rows, list)
                and results_equivalent(
                    predicted_rows,
                    expected_rows,
                    {"row_order": "unordered", "duplicates": "bag"},
                )
            )
            per_database[database_id] = {
                "executed": isinstance(predicted_rows, list),
                "exact": exact,
            }
            if isinstance(expected_rows, list) and isinstance(predicted_rows, list):
                jaccard = result_jaccard(predicted_rows, expected_rows)
                value_jaccard = result_value_jaccard(predicted_rows, expected_rows)
                cell_token_jaccard = result_cell_token_jaccard(
                    predicted_rows,
                    expected_rows,
                )
                per_database[database_id]["jaccard"] = jaccard
                per_database[database_id]["value_jaccard"] = value_jaccard
                per_database[database_id]["cell_token_jaccard"] = cell_token_jaccard
                jaccard_sum += jaccard
                value_jaccard_sum += value_jaccard
                cell_token_jaccard_sum += cell_token_jaccard
            exact_count += int(exact)
        set_stage("score_final_result")
        final_jaccard = (
            result_jaccard(execution.merged_records, expected_final)
            if execution.merged_records is not None
            else None
        )
        final_value_jaccard = (
            result_value_jaccard(execution.merged_records, expected_final)
            if execution.merged_records is not None
            else None
        )
        final_cell_token_jaccard = (
            result_cell_token_jaccard(execution.merged_records, expected_final)
            if execution.merged_records is not None
            else None
        )
        item.update(
            {
                "execution_success": execution.success,
                "execution_error_stage": execution.error_stage,
                "execution_error": execution.error,
                "executed_cyphers": execution.executed_cyphers,
                "step_execution_count": len(execution.sub_records),
                "subquery_results": per_database,
                "subquery_reference_total": len(expected_intermediate),
                "subquery_reference_exact": exact_count,
                "subquery_jaccard_sum": jaccard_sum,
                "subquery_value_jaccard_sum": value_jaccard_sum,
                "subquery_cell_token_jaccard_sum": cell_token_jaccard_sum,
                "merge_execution_success": (
                    execution.merged_records is not None
                    and execution.error_stage != "merge"
                ),
                "end_to_end_exact": bool(
                    execution.merged_records is not None
                    and results_equivalent(
                        execution.merged_records,
                        expected_final,
                        semantics,
                    )
                ),
                "end_to_end_jaccard": (
                    final_jaccard if final_jaccard is not None else 0.0
                ),
                "end_to_end_value_jaccard": (
                    final_value_jaccard if final_value_jaccard is not None else 0.0
                ),
                "end_to_end_cell_token_jaccard": (
                    final_cell_token_jaccard
                    if final_cell_token_jaccard is not None
                    else 0.0
                ),
            }
        )
        if execution.merged_records is not None:
            set_stage("serialize_text_metric_input")
            predicted_result_text = canonical_result_text(
                execution.merged_records,
                ordered=semantics.get("row_order") == "ordered",
                duplicates=str(semantics.get("duplicates") or "bag"),
                prune_long_values=False,
                max_rows=text_metrics_max_rows,
                max_list_items=evaluation_max_list_items or LIST_PREVIEW_LEN,
            )
    text_input = (
        {
            "instance_id": instance_id,
            "prediction": predicted_result_text,
            "reference": expected_result_text,
        }
        if expected_result_text is not None
        else None
    )
    return item, text_input


def _evaluate_one_item_worker(
    kwargs: JsonObject,
    result_queue: multiprocessing.Queue,
) -> None:
    last_stage: str | None = None

    def report_stage(stage: str) -> None:
        nonlocal last_stage
        last_stage = stage
        result_queue.put({"kind": "progress", "stage": stage})

    try:
        item, text_input = _evaluate_one_item(
            **{
                **kwargs,
                "stage_callback": report_stage,
            }
        )
        result_queue.put(
            {
                "kind": "result",
                "item": item,
                "text_input": text_input,
                "error": None,
                "stage": last_stage,
            }
        )
    except BaseException as exc:  # noqa: BLE001 -- child errors become checkpoints
        result_queue.put(
            {
                "kind": "result",
                "item": None,
                "text_input": None,
                "error": f"{type(exc).__name__}: {exc}",
                "stage": last_stage,
            }
        )


def _evaluate_one_item_isolated(
    *,
    fallback_kwargs: JsonObject,
    per_example_timeout_s: float | None,
    system_memory_percent_limit: float | None,
) -> tuple[JsonObject, JsonObject | None]:
    context = evaluation_process_context()
    result_queue: multiprocessing.Queue = context.Queue()
    process = context.Process(
        target=_evaluate_one_item_worker,
        args=(fallback_kwargs, result_queue),
    )
    process.start()
    last_stage: str | None = None
    result: JsonObject | None = None
    monitor = WorkerResourceMonitor(process.pid)

    def drain_queue() -> None:
        nonlocal last_stage, result
        while True:
            try:
                message = result_queue.get_nowait()
            except queue.Empty:
                break
            if not isinstance(message, dict):
                continue
            if message.get("kind") == "progress":
                stage = message.get("stage")
                if isinstance(stage, str) and stage:
                    last_stage = stage
            elif message.get("kind") == "result":
                stage = message.get("stage")
                if isinstance(stage, str) and stage:
                    last_stage = stage
                result = message

    deadline = (
        time.monotonic() + per_example_timeout_s
        if per_example_timeout_s and per_example_timeout_s > 0
        else None
    )
    timeout_error: str | None = None
    memory_error: str | None = None
    try:
        while process.is_alive():
            drain_queue()
            memory_percent = monitor.sample()
            if (
                system_memory_percent_limit is not None
                and memory_percent is not None
                and memory_percent >= system_memory_percent_limit
            ):
                memory_error = (
                    "execution_metrics_system_memory_limit_"
                    f"{system_memory_percent_limit:g}_percent"
                )
                if last_stage:
                    memory_error = f"{memory_error}_during_{last_stage}"
                process.kill()
                break
            if deadline is not None and time.monotonic() >= deadline:
                timeout_label = f"{per_example_timeout_s:g}"
                timeout_error = (
                    f"execution_metrics_timeout_after_{timeout_label}_seconds"
                )
                if last_stage:
                    timeout_error = f"{timeout_error}_during_{last_stage}"
                process.kill()
                break
            time.sleep(0.1)
    except BaseException:
        if process.is_alive():
            process.kill()
        process.join(timeout=5)
        raise
    process.join(timeout=5)
    if process.is_alive():
        process.kill()
        process.join(timeout=5)
    drain_queue()
    monitor.sample()
    if timeout_error is not None or memory_error is not None:
        error = timeout_error or memory_error
    elif process.exitcode not in (0, None):
        error = _child_exit_error("execution_metrics", process.exitcode)
        if last_stage:
            error = f"{error}_during_{last_stage}"
    else:
        if result is None:
            try:
                message = result_queue.get(timeout=5)
            except queue.Empty:
                message = None
            if isinstance(message, dict) and message.get("kind") == "result":
                result = message
                stage = message.get("stage")
                if isinstance(stage, str) and stage:
                    last_stage = stage
        if result is None:
            error = _child_exit_error("execution_metrics", process.exitcode)
        else:
            if result.get("error"):
                error = str(result["error"])
            else:
                item = result.get("item")
                if isinstance(item, dict):
                    item["execution_metrics_peak_rss_bytes"] = (
                        monitor.peak_rss_bytes
                    )
                    item["execution_metrics_system_memory_percent_peak"] = (
                        monitor.peak_system_memory_percent
                    )
                    text_input = result.get("text_input")
                    return item, text_input if isinstance(text_input, dict) else None
                error = "execution_metrics_child_returned_no_item"
    assert error is not None
    structural_item, _ = _evaluate_one_item(
        **{
            **fallback_kwargs,
            "executor": None,
            "oracle_merge_enabled": False,
        }
    )
    item = _mark_evaluation_worker_failure(
        structural_item,
        error=error,
        worker_stage=last_stage,
        peak_rss_bytes=monitor.peak_rss_bytes,
        peak_system_memory_percent=monitor.peak_system_memory_percent,
        executor_enabled=fallback_kwargs.get("executor") is not None,
        oracle_merge_enabled=bool(fallback_kwargs.get("oracle_merge_enabled")),
    )
    execution_gold = fallback_kwargs.get("execution_gold")
    expected_intermediate = (
        execution_gold.get("expected_intermediate")
        if isinstance(execution_gold, dict)
        else None
    )
    if fallback_kwargs.get("executor") is not None and isinstance(
        expected_intermediate,
        dict,
    ):
        item["subquery_reference_total"] = len(expected_intermediate)
    text_input = None
    return item, text_input


def evaluate_submission(
    release_dir: Path,
    submission_path: Path,
    *,
    collection_records_path: Path | None = None,
    executor: Callable[[str, JsonObject, JsonObject], PlanExecution] | None = None,
    text_metric_evaluator: Callable[..., JsonObject] | None = None,
    oracle_merge_timeout_s: float | None = 30.0,
    text_metrics_timeout_s: float | None = 300.0,
    text_metrics_checkpoint_path: Path | None = None,
    text_metrics_input_path: Path | None = None,
    text_metrics_max_rows: int | None = None,
    execution_cache_dir: Path | None = None,
    execution_checkpoint_path: Path | None = None,
    oracle_merge_enabled: bool = True,
    isolate_execution_metrics: bool = False,
    execution_metrics_timeout_s: float | None = None,
    worker_memory_percent_limit: float | None = 98.0,
    evaluation_max_rows: int | None = 5000,
    evaluation_max_list_items: int | None = 15,
    limit: int | None = None,
) -> JsonObject:
    """Evaluate plan outputs structurally, with oracle merges, and optionally live."""
    if evaluation_max_rows is not None and evaluation_max_rows <= 0:
        evaluation_max_rows = None
    if (
        evaluation_max_list_items is not None
        and evaluation_max_list_items <= 0
    ):
        evaluation_max_list_items = None
    release_dir = release_dir.resolve()
    log.info(
        "Loading public benchmark examples from %s",
        release_dir / "public/examples.jsonl",
    )
    all_public_rows = load_jsonl(release_dir / "public/examples.jsonl")
    log.info("Loaded %s public examples", len(all_public_rows))
    all_public_by_id = _by_id(all_public_rows, label="all public examples")
    statuses = load_collection_statuses(collection_records_path)
    if collection_records_path is not None:
        log.info(
            "Loaded %s collection records from %s",
            len(statuses),
            collection_records_path,
        )
    public_rows = (
        [
            row
            for row in all_public_rows
            if str(row.get("instance_id") or "") in statuses
        ]
        if collection_records_path is not None
        else all_public_rows
    )
    if limit is not None:
        public_rows = public_rows[:limit]
        log.info("Applying evaluation limit: %s examples", len(public_rows))
    public_by_id = _by_id(public_rows, label="public examples")
    log.info("Loading gold examples from %s", release_dir / "gold/examples.jsonl")
    gold_by_id = _by_id(
        load_jsonl(release_dir / "gold/examples.jsonl"),
        label="gold examples",
    )
    execution_path = release_dir / "gold/execution_results.jsonl.gz"
    if not execution_path.is_file():
        execution_path = release_dir / "gold/execution_results.jsonl"
    log.info("Streaming execution gold from %s", execution_path)
    schema = json.loads(
        (release_dir / "contracts/submission.schema.json").read_text(encoding="utf-8")
    )
    log.info("Loading submission from %s", submission_path)
    submission_by_id = _by_id(load_jsonl(submission_path), label="submission")
    log.info("Loaded %s submitted plans", len(submission_by_id))

    unknown = sorted(set(submission_by_id) - set(all_public_by_id))
    if unknown:
        raise ValueError(f"submission contains unknown instance IDs: {unknown[:10]}")

    items: list[JsonObject] = []
    text_metric_inputs: list[JsonObject] = []
    total = len(public_by_id)
    log.info(
        "Starting %s evaluation for %s examples",
        "full execution" if executor is not None else "offline",
        total,
    )
    if not oracle_merge_enabled:
        log.info("Oracle merge diagnostic disabled")
    elif oracle_merge_timeout_s is not None and oracle_merge_timeout_s > 0:
        log.info(
            "Oracle merge timeout: %s seconds per example",
            oracle_merge_timeout_s,
        )
    if executor is not None and execution_cache_dir is not None:
        log.info("Using execution output cache: %s", execution_cache_dir)
    if executor is not None and execution_checkpoint_path is not None:
        log.info("Writing execution checkpoints to %s", execution_checkpoint_path)
    checkpoint_items = (
        _load_item_checkpoints(execution_checkpoint_path)
        if executor is not None
        else {}
    )
    if checkpoint_items:
        log.info("Loaded %s reusable execution checkpoint rows", len(checkpoint_items))
    previous_text_metric_inputs = (
        _load_text_metric_inputs(text_metrics_input_path)
        if executor is not None and text_metrics_input_path is not None
        else {}
    )
    if isolate_execution_metrics and executor is not None:
        timeout_label = (
            f"{execution_metrics_timeout_s:g} seconds"
            if execution_metrics_timeout_s
            else "disabled"
        )
        log.info("Isolated per-example execution metric timeout: %s", timeout_label)
        memory_label = (
            f"{worker_memory_percent_limit:g}%"
            if worker_memory_percent_limit is not None
            else "disabled"
        )
        log.info("Worker system-memory limit: %s", memory_label)
        row_cap_label = (
            str(evaluation_max_rows)
            if evaluation_max_rows is not None
            else "disabled"
        )
        log.info("Evaluator result-row cap: %s", row_cap_label)
        list_cap_label = (
            str(evaluation_max_list_items)
            if evaluation_max_list_items is not None
            else "disabled"
        )
        log.info("Evaluator nested-list item cap: %s", list_cap_label)
    execution_gold_rows = _execution_gold_for_ids(
        execution_path,
        public_by_id.keys(),
    )
    if executor is not None and text_metrics_input_path is not None:
        text_metrics_input_path.parent.mkdir(parents=True, exist_ok=True)
        text_metrics_input_path.unlink(missing_ok=True)
    for index, ((instance_id, public), execution_gold) in enumerate(
        zip(public_by_id.items(), execution_gold_rows, strict=True),
        1,
    ):
        if index == 1 or index % 25 == 0 or index == total:
            log.info("Evaluating example %s/%s: %s", index, total, instance_id)
        gold = gold_by_id[instance_id]
        collection_record = statuses.get(instance_id) or {}
        submission = submission_by_id.get(instance_id)
        item_kwargs: JsonObject = {
            "instance_id": instance_id,
            "public": public,
            "gold": gold,
            "execution_gold": execution_gold,
            "submission": submission,
            "collection_record": collection_record,
            "schema": schema,
            "executor": executor,
            "oracle_merge_enabled": oracle_merge_enabled,
            "oracle_merge_timeout_s": oracle_merge_timeout_s,
            "execution_cache_dir": execution_cache_dir,
            "text_metrics_max_rows": text_metrics_max_rows,
            "evaluation_max_rows": evaluation_max_rows,
            "evaluation_max_list_items": evaluation_max_list_items,
        }
        checkpoint_item = checkpoint_items.get(instance_id)
        checkpoint_text_input = previous_text_metric_inputs.get(instance_id)
        if (
            checkpoint_item is not None
            and checkpoint_text_input is None
            and text_metrics_input_path is not None
        ):
            checkpoint_text_input = _text_metric_input_from_execution_cache(
                instance_id=instance_id,
                gold=gold,
                execution_gold=execution_gold,
                execution_cache_dir=execution_cache_dir,
                text_metrics_max_rows=text_metrics_max_rows,
                evaluation_max_rows=evaluation_max_rows,
                evaluation_max_list_items=evaluation_max_list_items,
            )
        can_reuse_checkpoint = checkpoint_item is not None and (
            text_metrics_input_path is None or checkpoint_text_input is not None
        )
        if can_reuse_checkpoint:
            assert checkpoint_item is not None
            log.info(
                "Using checkpointed evaluation item for %s/%s: %s",
                index,
                total,
                instance_id,
            )
            item = checkpoint_item
            text_input = checkpoint_text_input
            append_checkpoint = False
        elif isolate_execution_metrics and executor is not None:
            log.info("Evaluating isolated example %s/%s: %s", index, total, instance_id)
            item, text_input = _evaluate_one_item_isolated(
                fallback_kwargs=item_kwargs,
                per_example_timeout_s=execution_metrics_timeout_s,
                system_memory_percent_limit=worker_memory_percent_limit,
            )
            append_checkpoint = True
            if item.get("execution_error_stage") == "evaluation_worker":
                log.warning(
                    "Isolated evaluation failed for %s/%s: %s: %s",
                    index,
                    total,
                    instance_id,
                    item.get("execution_error"),
                )
        else:
            item, text_input = _evaluate_one_item(**item_kwargs)
            append_checkpoint = True
        if text_metrics_input_path is not None:
            _append_text_metric_input(text_metrics_input_path, text_input)
        elif text_input is not None:
            text_metric_inputs.append(text_input)
        if append_checkpoint:
            _append_item_checkpoint(execution_checkpoint_path, item)
        items.append(item)

    text_metrics: JsonObject | None = None
    text_metrics_error: str | None = None
    if executor is not None and text_metric_evaluator is not None:
        log.info("Computing text metrics")
        try:
            timeout_label = (
                f"{text_metrics_timeout_s:g}"
                if text_metrics_timeout_s
                else "disabled"
            )
            instance_ids = [str(item.get("instance_id") or "") for item in items]
            text_inputs = (
                {
                    str(row.get("instance_id") or ""): row
                    for row in iter_jsonl(text_metrics_input_path)
                }
                if text_metrics_input_path is not None
                and text_metrics_input_path.is_file()
                else {
                    str(row.get("instance_id") or ""): row
                    for row in text_metric_inputs
                }
            )
            predictions = [
                str((text_inputs.get(instance_id) or {}).get("prediction") or "")
                for instance_id in instance_ids
            ]
            references = [
                str((text_inputs.get(instance_id) or {}).get("reference") or "")
                for instance_id in instance_ids
            ]
            signature = inspect.signature(text_metric_evaluator)
            supports_varargs = any(
                parameter.kind is inspect.Parameter.VAR_POSITIONAL
                for parameter in signature.parameters.values()
            )
            parameter_count = len(signature.parameters)
            if supports_varargs or parameter_count >= 5:
                if supports_varargs or parameter_count >= 6:
                    text_metrics = text_metric_evaluator(
                        predictions,
                        references,
                        instance_ids,
                        text_metrics_timeout_s,
                        text_metrics_checkpoint_path,
                        worker_memory_percent_limit,
                    )
                else:
                    text_metrics = text_metric_evaluator(
                        predictions,
                        references,
                        instance_ids,
                        text_metrics_timeout_s,
                        text_metrics_checkpoint_path,
                    )
            elif parameter_count >= 4:
                text_metrics = text_metric_evaluator(
                    predictions,
                    references,
                    instance_ids,
                    text_metrics_timeout_s,
                )
            elif parameter_count >= 3:
                with _time_limit(
                    text_metrics_timeout_s,
                    f"text_metrics_timeout_after_{timeout_label}_seconds",
                ):
                    text_metrics = text_metric_evaluator(
                        predictions,
                        references,
                        instance_ids,
                    )
            else:
                with _time_limit(
                    text_metrics_timeout_s,
                    f"text_metrics_timeout_after_{timeout_label}_seconds",
                ):
                    text_metrics = text_metric_evaluator(predictions, references)
            implementation = text_metrics.setdefault("implementation", {})
            if isinstance(implementation, dict):
                implementation["evaluation_max_rows"] = evaluation_max_rows
                implementation["evaluation_max_list_items"] = (
                    evaluation_max_list_items
                )
            apply_text_metrics_to_items(items, text_metrics)
        except Exception as exc:
            text_metrics_error = str(exc)
            log.warning("Text metrics failed: %s", text_metrics_error)
    log.info("Summarizing evaluation results")
    summary = _summarize_items(items)
    if text_metrics is not None:
        summary["end_to_end_google_bleu"] = text_metrics.get(
            "google_bleu",
            text_metrics.get("google_bleu_macro"),
        )
        summary["end_to_end_rouge_l_macro"] = text_metrics.get("rouge_l_macro")
        summary["text_metrics_completed"] = text_metrics.get("completed_count")
        summary["text_metrics_error_count"] = text_metrics.get(
            "per_instance_error_count",
            text_metrics.get("error_count"),
        )
    if text_metrics_error is not None:
        summary["text_metrics_error"] = text_metrics_error
    grouped = _grouped_reports(items)
    manifest_path = release_dir / "manifest.json"
    if not manifest_path.is_file():
        metadata_manifest = release_dir / "metadata/manifest.json"
        if metadata_manifest.is_file():
            manifest_path = metadata_manifest
    manifest = (
        json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest_path.is_file()
        else {}
    )
    return {
        "release": {
            "version": manifest.get("version") if isinstance(manifest, dict) else None,
            "manifest_sha256": (
                _sha256(manifest_path) if manifest_path.is_file() else None
            ),
        },
        "submission_file": submission_path.name,
        "submission_sha256": _sha256(submission_path),
        "execution_enabled": executor is not None,
        "text_metrics": text_metrics,
        "text_metrics_error": text_metrics_error,
        "summary": summary,
        "grouped": grouped,
        "items": items,
    }
