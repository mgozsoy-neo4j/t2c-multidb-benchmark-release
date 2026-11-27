"""Partial-credit metrics for typed benchmark execution results."""

from __future__ import annotations

import importlib
import importlib.metadata
import json
import logging
import multiprocessing
import queue
import re
import time
from pathlib import Path
from typing import Any, cast

from sklearn.metrics import jaccard_score, precision_recall_fscore_support
from t2c_multidb_evaluation.benchmark.evaluation.worker import (
    WorkerResourceMonitor,
    evaluation_process_context,
)
from t2c_multidb_common.validate.neo4j_json import (
    LIST_PREVIEW_LEN,
    neo4j_records_to_json,
)

JsonObject = dict[str, Any]
log = logging.getLogger(__name__)


def _mean_present(values: list[float | None]) -> float | None:
    present = [value for value in values if value is not None]
    return sum(present) / len(present) if present else None


def _metric_tokens(text: str) -> list[str]:
    return re.findall(r"\w+|[^\w\s]", text, flags=re.UNICODE)


def _sentence_google_bleu(prediction: str, reference: str) -> float:
    prediction_tokens = _metric_tokens(prediction)
    reference_tokens = _metric_tokens(reference)
    if not prediction_tokens and not reference_tokens:
        return 1.0
    if not prediction_tokens or not reference_tokens:
        return 0.0
    gleu_score = importlib.import_module("nltk.translate.gleu_score")
    return float(gleu_score.sentence_gleu([reference_tokens], prediction_tokens))


def _text_metric_worker(
    prediction: str,
    reference: str,
    result_queue: multiprocessing.Queue,
) -> None:
    try:
        rouge_scorer = importlib.import_module("rouge_score.rouge_scorer")
        rouge = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=False)
        google_bleu = _sentence_google_bleu(prediction, reference)
        rouge_result = rouge.score(reference, prediction)
        result_queue.put(
            {
                "end_to_end_google_bleu": google_bleu,
                "end_to_end_rouge_l": float(rouge_result["rougeL"].fmeasure),
                "text_metrics_error": None,
            }
        )
    except BaseException as exc:  # noqa: BLE001 -- child errors become checkpoints
        result_queue.put(
            {
                "end_to_end_google_bleu": None,
                "end_to_end_rouge_l": None,
                "text_metrics_error": f"{type(exc).__name__}: {exc}",
            }
        )


def _child_exit_error(exitcode: int | None) -> str:
    if exitcode is None:
        return "text_metrics_child_exit_unknown"
    if exitcode < 0:
        return f"text_metrics_process_killed_signal_{abs(exitcode)}"
    return f"text_metrics_process_exit_{exitcode}"


def _compute_text_metric_pair(
    prediction: str,
    reference: str,
    *,
    per_example_timeout_s: float | None,
    system_memory_percent_limit: float | None,
) -> JsonObject:
    timeout_label = (
        f"{per_example_timeout_s:g}" if per_example_timeout_s else "disabled"
    )
    context = evaluation_process_context()
    result_queue: multiprocessing.Queue = context.Queue()
    process = context.Process(
        target=_text_metric_worker,
        args=(prediction, reference, result_queue),
    )
    process.start()
    result: JsonObject | None = None
    monitor = WorkerResourceMonitor(process.pid)

    deadline = (
        time.monotonic() + per_example_timeout_s
        if per_example_timeout_s and per_example_timeout_s > 0
        else None
    )
    timeout_error: str | None = None
    memory_error: str | None = None
    try:
        while process.is_alive():
            try:
                queued_result = result_queue.get_nowait()
            except queue.Empty:
                queued_result = None
            if isinstance(queued_result, dict):
                result = queued_result
            memory_percent = monitor.sample()
            if (
                system_memory_percent_limit is not None
                and memory_percent is not None
                and memory_percent >= system_memory_percent_limit
            ):
                memory_error = (
                    "text_metrics_system_memory_limit_"
                    f"{system_memory_percent_limit:g}_percent"
                )
                process.kill()
                break
            if deadline is not None and time.monotonic() >= deadline:
                timeout_error = f"text_metrics_timeout_after_{timeout_label}_seconds"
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
    monitor.sample()

    if timeout_error is not None or memory_error is not None:
        return {
            "end_to_end_google_bleu": None,
            "end_to_end_rouge_l": None,
            "text_metrics_error": timeout_error or memory_error,
            "text_metrics_peak_rss_bytes": monitor.peak_rss_bytes,
            "text_metrics_system_memory_percent_peak": (
                monitor.peak_system_memory_percent
            ),
        }
    if result is None:
        try:
            queued_result = result_queue.get(timeout=5)
        except queue.Empty:
            queued_result = None
        if isinstance(queued_result, dict):
            result = queued_result
    if result is None:
        result = {
            "end_to_end_google_bleu": None,
            "end_to_end_rouge_l": None,
            "text_metrics_error": _child_exit_error(process.exitcode),
        }
    result["text_metrics_peak_rss_bytes"] = monitor.peak_rss_bytes
    result["text_metrics_system_memory_percent_peak"] = (
        monitor.peak_system_memory_percent
    )
    return result


def _load_text_metric_checkpoint(path: Path | None) -> dict[str, JsonObject]:
    if path is None or not path.is_file():
        return {}
    result: dict[str, JsonObject] = {}
    with path.open("r", encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            record = json.loads(line)
            if isinstance(record, dict) and record.get("instance_id"):
                result[str(record["instance_id"])] = record
    return result


def _append_text_metric_checkpoint(path: Path | None, record: JsonObject) -> None:
    if path is None:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(record, ensure_ascii=False) + "\n")
        stream.flush()


def freeze_value(value: Any) -> Any:
    if isinstance(value, dict):
        return tuple(sorted((str(key), freeze_value(item)) for key, item in value.items()))
    if isinstance(value, list):
        return tuple(freeze_value(item) for item in value)
    if isinstance(value, float):
        return ("float", round(value, 12))
    return value


def set_precision_recall_f1(
    predicted: set[str],
    expected: set[str],
) -> tuple[float, float, float]:
    """Score set membership with scikit-learn's binary metrics."""
    labels = sorted(predicted | expected)
    if not labels:
        return 1.0, 1.0, 1.0
    y_true = [int(label in expected) for label in labels]
    y_pred = [int(label in predicted) for label in labels]
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true,
        y_pred,
        average="binary",
        zero_division=cast(Any, 0),
    )
    return float(precision), float(recall), float(f1)


def result_jaccard(
    predicted: list[JsonObject],
    expected: list[JsonObject],
) -> float:
    """Compare unique typed rows using scikit-learn's Jaccard metric."""
    predicted_set = {freeze_value(row) for row in predicted}
    expected_set = {freeze_value(row) for row in expected}
    labels = list(predicted_set | expected_set)
    if not labels:
        return 1.0
    y_true = [int(label in expected_set) for label in labels]
    y_pred = [int(label in predicted_set) for label in labels]
    return float(
        jaccard_score(
            y_true,
            y_pred,
            average="binary",
            zero_division=cast(Any, 1),
        )
    )


def _leaf_values(value: Any) -> list[Any]:
    if isinstance(value, dict):
        leaves: list[Any] = []
        for item in value.values():
            leaves.extend(_leaf_values(item))
        return leaves
    if isinstance(value, list):
        leaves = []
        for item in value:
            leaves.extend(_leaf_values(item))
        return leaves
    return [freeze_value(value)]


def _jaccard_sets(predicted: set[Any], expected: set[Any]) -> float:
    labels = predicted | expected
    if not labels:
        return 1.0
    return len(predicted & expected) / len(labels)


def result_value_jaccard(
    predicted: list[JsonObject],
    expected: list[JsonObject],
) -> float:
    """Compare unique typed cell values while ignoring column names."""
    predicted_values = {
        value for row in predicted for cell in row.values() for value in _leaf_values(cell)
    }
    expected_values = {
        value for row in expected for cell in row.values() for value in _leaf_values(cell)
    }
    return _jaccard_sets(predicted_values, expected_values)


def result_cell_token_jaccard(
    predicted: list[JsonObject],
    expected: list[JsonObject],
) -> float:
    """Compare unique lexical tokens from cell values while ignoring column names."""
    predicted_tokens = {
        token.lower()
        for row in predicted
        for cell in row.values()
        for value in _leaf_values(cell)
        for token in _metric_tokens(str(value))
    }
    expected_tokens = {
        token.lower()
        for row in expected
        for cell in row.values()
        for value in _leaf_values(cell)
        for token in _metric_tokens(str(value))
    }
    return _jaccard_sets(predicted_tokens, expected_tokens)


def canonical_result_text(
    rows: list[JsonObject],
    *,
    ordered: bool,
    duplicates: str = "bag",
    prune_long_values: bool = False,
    max_rows: int | None = None,
    max_list_items: int = LIST_PREVIEW_LEN,
) -> str:
    """Serialize typed rows with deterministic columns and semantic row order."""
    if prune_long_values:
        rows = neo4j_records_to_json(
            rows,
            prune_long_lists=True,
            list_preview_len=max_list_items,
        )
    serialized = [
        json.dumps(row, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
        for row in rows
    ]
    if duplicates == "set":
        serialized = list(dict.fromkeys(serialized))
    if not ordered:
        serialized.sort()
    if max_rows is not None and max_rows > 0 and len(serialized) > max_rows:
        omitted = len(serialized) - max_rows
        serialized = serialized[:max_rows]
        serialized.append(f"__T2C_TEXT_METRIC_ROWS_OMITTED__:{omitted}")
    return "\n".join(serialized)


def compute_hf_text_metrics(
    predictions: list[str],
    references: list[str],
    instance_ids: list[str] | None = None,
    per_example_timeout_s: float | None = None,
    checkpoint_path: Path | None = None,
    system_memory_percent_limit: float | None = 98.0,
) -> JsonObject:
    """Compute Google-BLEU and ROUGE-L with per-example timeout isolation."""
    if len(predictions) != len(references):
        raise ValueError("predictions and references must have the same length")
    if instance_ids is not None and len(instance_ids) != len(predictions):
        raise ValueError("instance_ids must match predictions length")
    try:
        importlib.import_module("rouge_score.rouge_scorer")
        importlib.import_module("nltk.translate.gleu_score")
    except ImportError as exc:
        raise RuntimeError(
            "text metrics require the evaluation extra: uv sync --extra evaluation"
        ) from exc

    log.info("Loading text metric implementations")
    log.info(
        "Computing text metrics for %s examples with per-example timeout=%s "
        "and system-memory limit=%s",
        len(predictions),
        per_example_timeout_s if per_example_timeout_s else "disabled",
        (
            f"{system_memory_percent_limit:g}%"
            if system_memory_percent_limit is not None
            else "disabled"
        ),
    )
    google_bleu_values: list[float | None] = []
    rouge_values: list[float | None] = []
    per_instance_errors: list[str | None] = []
    peak_rss_values: list[int | None] = []
    system_memory_percent_values: list[float | None] = []
    checkpoint = _load_text_metric_checkpoint(checkpoint_path)
    if checkpoint:
        log.info(
            "Loaded %s text metric checkpoint records from %s",
            len(checkpoint),
            checkpoint_path,
        )
    for index, (prediction, reference) in enumerate(
        zip(predictions, references, strict=True),
        1,
    ):
        instance_id = (
            instance_ids[index - 1]
            if instance_ids is not None
            else f"example_{index}"
        )
        if index == 1 or index % 25 == 0 or index == len(predictions):
            log.info(
                "Computing ROUGE-L example %s/%s: %s",
                index,
                len(predictions),
                instance_id,
            )
        if instance_id in checkpoint:
            record = checkpoint[instance_id]
            google_bleu_values.append(
                float(record["end_to_end_google_bleu"])
                if record.get("end_to_end_google_bleu") is not None
                else None
            )
            rouge_values.append(
                float(record["end_to_end_rouge_l"])
                if record.get("end_to_end_rouge_l") is not None
                else None
            )
            error = record.get("text_metrics_error")
            per_instance_errors.append(str(error) if error else None)
            peak_rss = record.get("text_metrics_peak_rss_bytes")
            peak_rss_values.append(int(peak_rss) if peak_rss is not None else None)
            memory_percent = record.get("text_metrics_system_memory_percent_peak")
            system_memory_percent_values.append(
                float(memory_percent) if memory_percent is not None else None
            )
            continue
        result = _compute_text_metric_pair(
            prediction,
            reference,
            per_example_timeout_s=per_example_timeout_s,
            system_memory_percent_limit=system_memory_percent_limit,
        )
        google_bleu_values.append(
            float(result["end_to_end_google_bleu"])
            if result.get("end_to_end_google_bleu") is not None
            else None
        )
        rouge_values.append(
            float(result["end_to_end_rouge_l"])
            if result.get("end_to_end_rouge_l") is not None
            else None
        )
        error = result.get("text_metrics_error")
        per_instance_errors.append(str(error) if error else None)
        peak_rss = result.get("text_metrics_peak_rss_bytes")
        peak_rss_values.append(int(peak_rss) if peak_rss is not None else None)
        memory_percent = result.get("text_metrics_system_memory_percent_peak")
        system_memory_percent_values.append(
            float(memory_percent) if memory_percent is not None else None
        )
        checkpoint_record = {
            "instance_id": instance_id,
            "end_to_end_google_bleu": google_bleu_values[-1],
            "end_to_end_rouge_l": rouge_values[-1],
            "text_metrics_error": per_instance_errors[-1],
        }
        if result.get("text_metrics_peak_rss_bytes") is not None:
            checkpoint_record["text_metrics_peak_rss_bytes"] = result[
                "text_metrics_peak_rss_bytes"
            ]
        if result.get("text_metrics_system_memory_percent_peak") is not None:
            checkpoint_record["text_metrics_system_memory_percent_peak"] = result[
                "text_metrics_system_memory_percent_peak"
            ]
        _append_text_metric_checkpoint(
            checkpoint_path,
            checkpoint_record,
        )
    return {
        "google_bleu": _mean_present(google_bleu_values),
        "google_bleu_macro": _mean_present(google_bleu_values),
        "rouge_l_macro": _mean_present(rouge_values),
        "google_bleu_per_instance": google_bleu_values,
        "rouge_l_per_instance": rouge_values,
        "per_instance_errors": per_instance_errors,
        "peak_rss_bytes_per_instance": peak_rss_values,
        "peak_rss_bytes_max": max(
            (value for value in peak_rss_values if value is not None),
            default=None,
        ),
        "system_memory_percent_peak_per_instance": system_memory_percent_values,
        "system_memory_percent_peak": max(
            (
                value
                for value in system_memory_percent_values
                if value is not None
            ),
            default=None,
        ),
        "completed_count": sum(error is None for error in per_instance_errors),
        "error_count": sum(error is not None for error in per_instance_errors),
        "implementation": {
            "framework": "nltk-and-rouge-score",
            "nltk_version": importlib.metadata.version("nltk"),
            "rouge_score_version": importlib.metadata.version("rouge-score"),
            "google_bleu": "nltk.translate.gleu_score.sentence_gleu per-instance macro",
            "rouge": "rouge_score.RougeScorer rougeL",
            "per_example_timeout_seconds": per_example_timeout_s,
            "system_memory_percent_limit": system_memory_percent_limit,
        },
    }
