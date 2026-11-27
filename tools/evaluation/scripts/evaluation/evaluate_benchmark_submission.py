"""CLI: evaluate a system submission against canonical expected outputs."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import logging
import os
import shutil
import sys
import tempfile
from pathlib import Path

from t2c_multidb_evaluation.benchmark.evaluation.execution import (
    LiveExecutionEnvironment,
)
from t2c_multidb_evaluation.benchmark.evaluation.metrics import compute_hf_text_metrics
from t2c_multidb_evaluation.benchmark.evaluation.submission import (
    apply_text_metrics_to_items,
    evaluate_submission,
    iter_jsonl,
)

_REPO = Path(__file__).resolve().parents[4]
log = logging.getLogger(__name__)
_PLACEHOLDER_NEO4J_PASSWORDS = frozenset({"unused", "dummy", "changeme"})
_EVALUATION_CACHE_VERSION = "2026-10-15-v2"


def _missing_neo4j_password(password: str | None) -> bool:
    if password is None:
        return True
    return str(password).strip().lower() in _PLACEHOLDER_NEO4J_PASSWORDS


def _input_paths(
    path: Path,
) -> tuple[Path, Path | None, Path | None, Path | None]:
    if path.is_file():
        return path, None, None, None
    if not path.is_dir():
        raise ValueError(f"submission or run directory not found: {path}")
    output = path / "output.jsonl"
    if not output.is_file():
        raise ValueError(f"run directory is missing output.jsonl: {path}")
    candidates = (
        path / "collection_records.jsonl",
        path / "raw_responses.jsonl",
        path / "raw_responses.jsonl.gz",
    )
    records = next((candidate for candidate in candidates if candidate.is_file()), None)
    metadata = path / "run_metadata.json"
    return (
        output,
        records,
        path / "evaluation.json",
        metadata if metadata.is_file() else None,
    )


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_report_artifacts(report_path: Path, report: dict) -> None:
    report_path.parent.mkdir(parents=True, exist_ok=True)
    overall_report = {
        key: value for key, value in report.items() if key != "items"
    }
    report_path.write_text(
        json.dumps(overall_report, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    summary_path = report_path.with_name("evaluation_summary.json")
    summary_path.unlink(missing_ok=True)
    items_path = report_path.with_name("evaluation_items.jsonl")
    items_path.write_text(
        "".join(
            json.dumps(item, ensure_ascii=False) + "\n"
            for item in report["items"]
        ),
        encoding="utf-8",
    )


def _text_metrics_sidecar_path(report_path: Path) -> Path:
    return report_path.with_name("evaluation_text_metrics.json")


def _mean_present(values: list[float | None]) -> float | None:
    present = [value for value in values if value is not None]
    return sum(present) / len(present) if present else None


def _save_text_metrics_sidecar(
    report_path: Path,
    text_metrics: dict | None,
    text_metrics_error: str | None,
) -> None:
    if text_metrics is None and text_metrics_error is None:
        return
    report_path.parent.mkdir(parents=True, exist_ok=True)
    _text_metrics_sidecar_path(report_path).write_text(
        json.dumps(
            {
                "text_metrics": text_metrics,
                "text_metrics_error": text_metrics_error,
            },
            indent=2,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )


def _load_text_metrics_sidecar(report_path: Path) -> tuple[dict | None, str | None]:
    path = _text_metrics_sidecar_path(report_path)
    if not path.is_file():
        return None, None
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        return None, None
    text_metrics = payload.get("text_metrics")
    return (
        text_metrics if isinstance(text_metrics, dict) else None,
        payload.get("text_metrics_error"),
    )


def _load_text_metrics_checkpoint(
    checkpoint_path: Path,
    instance_ids: list[str],
) -> dict | None:
    if not checkpoint_path.is_file():
        return None
    records: dict[str, dict] = {}
    with checkpoint_path.open("r", encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            record = json.loads(line)
            if isinstance(record, dict) and record.get("instance_id"):
                records[str(record["instance_id"])] = record
    if any(instance_id not in records for instance_id in instance_ids):
        return None
    google_bleu = [
        (
            float(records[instance_id]["end_to_end_google_bleu"])
            if records[instance_id].get("end_to_end_google_bleu") is not None
            else None
        )
        for instance_id in instance_ids
    ]
    rouge_l = [
        (
            float(records[instance_id]["end_to_end_rouge_l"])
            if records[instance_id].get("end_to_end_rouge_l") is not None
            else None
        )
        for instance_id in instance_ids
    ]
    errors = [
        (
            str(records[instance_id]["text_metrics_error"])
            if records[instance_id].get("text_metrics_error")
            else None
        )
        for instance_id in instance_ids
    ]
    peak_rss = [
        (
            int(records[instance_id]["text_metrics_peak_rss_bytes"])
            if records[instance_id].get("text_metrics_peak_rss_bytes") is not None
            else None
        )
        for instance_id in instance_ids
    ]
    system_memory_percent = [
        (
            float(records[instance_id]["text_metrics_system_memory_percent_peak"])
            if records[instance_id].get(
                "text_metrics_system_memory_percent_peak"
            )
            is not None
            else None
        )
        for instance_id in instance_ids
    ]
    return {
        "google_bleu": _mean_present(google_bleu),
        "google_bleu_macro": _mean_present(google_bleu),
        "rouge_l_macro": _mean_present(rouge_l),
        "google_bleu_per_instance": google_bleu,
        "rouge_l_per_instance": rouge_l,
        "per_instance_errors": errors,
        "peak_rss_bytes_per_instance": peak_rss,
        "peak_rss_bytes_max": max(
            (value for value in peak_rss if value is not None),
            default=None,
        ),
        "system_memory_percent_peak_per_instance": system_memory_percent,
        "system_memory_percent_peak": max(
            (
                value
                for value in system_memory_percent
                if value is not None
            ),
            default=None,
        ),
        "completed_count": sum(error is None for error in errors),
        "error_count": sum(error is not None for error in errors),
        "implementation": {
            "framework": "checkpoint",
            "source": str(checkpoint_path),
        },
    }


def _merge_text_metrics(report: dict, text_metrics: dict, text_metrics_error: str | None) -> None:
    items = report.get("items")
    if isinstance(items, list):
        apply_text_metrics_to_items(items, text_metrics)
    report["text_metrics"] = text_metrics
    report["text_metrics_error"] = text_metrics_error
    summary = report.setdefault("summary", {})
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
    if text_metrics_error is None:
        summary.pop("text_metrics_error", None)
    else:
        summary["text_metrics_error"] = text_metrics_error


def _merge_saved_text_metrics(
    report_path: Path,
    report: dict,
    *,
    evaluation_max_rows: int | None,
    evaluation_max_list_items: int | None,
    worker_memory_percent_limit: float | None,
) -> None:
    if report.get("text_metrics") is not None:
        _save_text_metrics_sidecar(
            report_path,
            report.get("text_metrics"),
            report.get("text_metrics_error"),
        )
        return
    text_metrics, text_metrics_error = _load_text_metrics_sidecar(report_path)
    if text_metrics is not None:
        implementation = text_metrics.get("implementation")
        saved_max_rows = (
            implementation.get("evaluation_max_rows")
            if isinstance(implementation, dict)
            else None
        )
        saved_max_list_items = (
            implementation.get("evaluation_max_list_items")
            if isinstance(implementation, dict)
            else None
        )
        if (
            saved_max_rows != evaluation_max_rows
            or saved_max_list_items != evaluation_max_list_items
        ):
            log.info(
                "Ignoring text metrics sidecar with row/list policy %s/%s; "
                "current policy is %s/%s",
                saved_max_rows,
                saved_max_list_items,
                evaluation_max_rows,
                evaluation_max_list_items,
            )
            text_metrics = None
            text_metrics_error = None
    if text_metrics is None:
        items = report.get("items")
        if isinstance(items, list):
            text_metrics = _load_text_metrics_checkpoint(
                _text_metrics_checkpoint_path(
                    report_path,
                    None,
                    None,
                    worker_memory_percent_limit,
                    evaluation_max_rows,
                    evaluation_max_list_items,
                ),
                [str(item.get("instance_id") or "") for item in items],
            )
            text_metrics_error = None
    if text_metrics is None:
        return
    implementation = text_metrics.setdefault("implementation", {})
    if isinstance(implementation, dict):
        implementation["evaluation_max_rows"] = evaluation_max_rows
        implementation["evaluation_max_list_items"] = evaluation_max_list_items
    _merge_text_metrics(report, text_metrics, text_metrics_error)
    _save_text_metrics_sidecar(report_path, text_metrics, text_metrics_error)


def _cache_manifest_path() -> Path:
    return Path(tempfile.gettempdir()) / "t2c-evaluation-cache-manifest.json"


def _stable_settings_json(settings: dict) -> str:
    return json.dumps(settings, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def _cache_key(settings: dict) -> str:
    return hashlib.sha256(_stable_settings_json(settings).encode("utf-8")).hexdigest()[:16]


def _record_cache_manifest(
    *,
    kind: str,
    key: str,
    settings: dict,
    path: Path,
) -> None:
    manifest_path = _cache_manifest_path()
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest = manifest if isinstance(manifest, dict) else {}
    else:
        manifest = {}
    entries = manifest.setdefault("entries", {})
    entries[f"{kind}:{key}"] = {
        "kind": kind,
        "key": key,
        "settings": settings,
        "path": str(path),
    }
    manifest["cache_version"] = _EVALUATION_CACHE_VERSION
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def _cache_path(kind: str, settings: dict, directory: str, filename: str) -> Path:
    key = _cache_key(settings)
    path = Path(tempfile.gettempdir()) / directory / filename.format(key=key)
    _record_cache_manifest(kind=kind, key=key, settings=settings, path=path)
    return path


def _text_metric_inputs_path(
    report_path: Path,
    evaluation_max_rows: int | None,
    evaluation_max_list_items: int | None,
) -> Path:
    return _cache_path(
        "text_metric_inputs",
        {
            "cache_version": _EVALUATION_CACHE_VERSION,
            "report_path": str(report_path.resolve()),
            "evaluation_max_rows": evaluation_max_rows,
            "evaluation_max_list_items": evaluation_max_list_items,
        },
        "t2c-text-metric-inputs",
        "{key}.jsonl.gz",
    )


def _text_metrics_checkpoint_path(
    report_path: Path,
    text_metrics_max_rows: int | None,
    text_metrics_timeout_s: float | None,
    worker_memory_percent_limit: float | None = 98.0,
    evaluation_max_rows: int | None = 5000,
    evaluation_max_list_items: int | None = 15,
) -> Path:
    return _cache_path(
        "text_metrics_checkpoint",
        {
            "cache_version": _EVALUATION_CACHE_VERSION,
            "report_path": str(report_path.resolve()),
            "text_metrics_max_rows": text_metrics_max_rows,
            "text_metrics_timeout_s": text_metrics_timeout_s,
            "worker_memory_percent_limit": worker_memory_percent_limit,
            "evaluation_max_rows": evaluation_max_rows,
            "evaluation_max_list_items": evaluation_max_list_items,
        },
        "t2c-text-metric-checkpoints",
        "{key}.jsonl",
    )


def _execution_cache_dir(
    report_path: Path,
    *,
    submission_path: Path,
    release_dir: Path,
    neo4j_config: Path | None,
    query_timeout_s: float,
    evaluation_max_rows: int | None,
    evaluation_max_list_items: int | None,
) -> Path:
    manifest_path = release_dir / "manifest.json"
    manifest_sha = _file_sha256(manifest_path) if manifest_path.is_file() else "none"
    neo4j_config_sha = (
        _file_sha256(neo4j_config.resolve())
        if neo4j_config is not None and neo4j_config.is_file()
        else "default"
    )
    return _cache_path(
        "execution_cache",
        {
            "cache_version": _EVALUATION_CACHE_VERSION,
            "report_path": str(report_path.resolve()),
            "submission_sha256": _file_sha256(submission_path),
            "manifest_sha256": manifest_sha,
            "neo4j_config_sha256": neo4j_config_sha,
            "query_timeout_s": query_timeout_s,
            "evaluation_max_rows": evaluation_max_rows,
            "evaluation_max_list_items": evaluation_max_list_items,
        },
        "t2c-execution-cache",
        "{key}",
    )


def _legacy_execution_checkpoint_path(report_path: Path) -> Path:
    return _cache_path(
        "execution_checkpoint_legacy",
        {
            "cache_version": _EVALUATION_CACHE_VERSION,
            "report_path": str(report_path.resolve()),
        },
        "t2c-execution-checkpoints",
        "{key}.jsonl",
    )


def _execution_checkpoint_path(
    report_path: Path,
    *,
    execution_cache_dir: Path,
    execution_metrics_timeout_s: float | None,
    oracle_merge_enabled: bool,
    oracle_merge_timeout_s: float | None,
    worker_memory_percent_limit: float | None,
    evaluation_max_rows: int | None,
    evaluation_max_list_items: int | None,
) -> Path:
    return _cache_path(
        "execution_checkpoint",
        {
            "cache_version": _EVALUATION_CACHE_VERSION,
            "report_path": str(report_path.resolve()),
            "execution_cache_dir": str(execution_cache_dir.resolve()),
            "execution_metrics_timeout_s": execution_metrics_timeout_s,
            "oracle_merge_enabled": oracle_merge_enabled,
            "oracle_merge_timeout_s": oracle_merge_timeout_s,
            "worker_memory_percent_limit": worker_memory_percent_limit,
            "evaluation_max_rows": evaluation_max_rows,
            "evaluation_max_list_items": evaluation_max_list_items,
        },
        "t2c-execution-checkpoints",
        "{key}.jsonl",
    )


def _migrate_default_legacy_execution_checkpoint(
    report_path: Path,
    checkpoint_path: Path,
    *,
    execution_metrics_timeout_s: float | None,
    oracle_merge_enabled: bool,
    oracle_merge_timeout_s: float | None,
    worker_memory_percent_limit: float | None,
    evaluation_max_rows: int | None,
    evaluation_max_list_items: int | None,
) -> None:
    if (
        checkpoint_path.is_file()
        or execution_metrics_timeout_s != 300.0
        or not oracle_merge_enabled
        or oracle_merge_timeout_s != 30.0
        or worker_memory_percent_limit != 98.0
        or evaluation_max_rows is not None
        or evaluation_max_list_items is not None
    ):
        return
    legacy_path = _legacy_execution_checkpoint_path(report_path)
    if not legacy_path.is_file():
        return
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(legacy_path, checkpoint_path)
    log.info(
        "Migrated legacy execution checkpoint from %s to %s",
        legacy_path,
        checkpoint_path,
    )


def _delete_path(path: Path) -> None:
    if path.is_dir():
        shutil.rmtree(path)
    else:
        path.unlink(missing_ok=True)


def _overwrite_caches(
    *,
    report_path: Path,
    execution_cache_dir: Path | None,
    execution_checkpoint_path: Path | None,
    include_text_metrics: bool,
    text_metrics_max_rows: int | None,
    text_metrics_timeout_s: float | None,
    worker_memory_percent_limit: float | None,
    evaluation_max_rows: int | None,
    evaluation_max_list_items: int | None,
) -> None:
    if execution_cache_dir is not None:
        _delete_path(execution_cache_dir)
    if execution_checkpoint_path is not None:
        _delete_path(execution_checkpoint_path)
    _delete_path(_legacy_execution_checkpoint_path(report_path))
    _delete_path(
        _text_metric_inputs_path(
            report_path,
            evaluation_max_rows,
            evaluation_max_list_items,
        )
    )
    if include_text_metrics:
        _delete_path(
            _text_metrics_checkpoint_path(
                report_path,
                text_metrics_max_rows,
                text_metrics_timeout_s,
                worker_memory_percent_limit,
                evaluation_max_rows,
                evaluation_max_list_items,
            )
        )
        _delete_path(_text_metrics_sidecar_path(report_path))


def _cap_text_metric_rows(text: str, max_rows: int | None) -> str:
    if max_rows is None or max_rows <= 0:
        return text
    rows = text.splitlines()
    if len(rows) <= max_rows:
        return text
    omitted = len(rows) - max_rows
    return "\n".join(
        [*rows[:max_rows], f"__T2C_TEXT_METRIC_ROWS_OMITTED__:{omitted}"]
    )


def _compute_text_metrics_only(
    report_path: Path,
    *,
    text_metrics_timeout_s: float | None,
    text_metrics_max_rows: int | None,
    worker_memory_percent_limit: float | None,
    evaluation_max_rows: int | None,
    evaluation_max_list_items: int | None,
) -> dict:
    if not report_path.is_file():
        raise ValueError(f"evaluation report not found: {report_path}")
    items_path = report_path.with_name("evaluation_items.jsonl")
    checkpoint_path = _text_metrics_checkpoint_path(
        report_path,
        text_metrics_max_rows,
        text_metrics_timeout_s,
        worker_memory_percent_limit,
        evaluation_max_rows,
        evaluation_max_list_items,
    )
    if not items_path.is_file():
        raise ValueError(f"evaluation items not found: {items_path}")
    inputs_path = _text_metric_inputs_path(
        report_path,
        evaluation_max_rows,
        evaluation_max_list_items,
    )
    if not inputs_path.is_file():
        raise ValueError(
            "text metric input cache not found; rerun full evaluation once with "
            f"--text-metrics off to create {inputs_path}"
        )

    report = json.loads(report_path.read_text(encoding="utf-8"))
    items = list(iter_jsonl(items_path))
    text_inputs = {
        str(row.get("instance_id") or ""): row for row in iter_jsonl(inputs_path)
    }
    predictions: list[str] = []
    references: list[str] = []
    instance_ids: list[str] = []
    for item in items:
        instance_id = str(item.get("instance_id") or "")
        text_input = text_inputs.get(instance_id)
        if text_input is None:
            raise ValueError(f"text metric input missing for {instance_id}")
        instance_ids.append(instance_id)
        predictions.append(
            _cap_text_metric_rows(
                str(text_input.get("prediction") or ""),
                text_metrics_max_rows,
            )
        )
        references.append(
            _cap_text_metric_rows(
                str(text_input.get("reference") or ""),
                text_metrics_max_rows,
            )
        )

    text_metrics = compute_hf_text_metrics(
        predictions,
        references,
        instance_ids,
        text_metrics_timeout_s,
        checkpoint_path,
        worker_memory_percent_limit,
    )
    implementation = text_metrics.setdefault("implementation", {})
    if isinstance(implementation, dict):
        implementation["evaluation_max_rows"] = evaluation_max_rows
        implementation["evaluation_max_list_items"] = evaluation_max_list_items
    apply_text_metrics_to_items(items, text_metrics)
    _merge_text_metrics(report, text_metrics, None)
    _save_text_metrics_sidecar(report_path, text_metrics, None)
    summary = report["summary"]
    report_path.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    items_path.write_text(
        "".join(json.dumps(item, ensure_ascii=False) + "\n" for item in items),
        encoding="utf-8",
    )
    return summary


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate a submission file or collected model-run directory "
            "against benchmark structure and execution gold."
        )
    )
    parser.add_argument(
        "submission",
        type=Path,
        help="JSONL system submission or model-run/export directory",
    )
    parser.add_argument(
        "--release-dir",
        type=Path,
        default=_REPO / "artifacts/benchmark",
    )
    parser.add_argument("--report", type=Path, default=None, help="write detailed JSON report")
    parser.add_argument(
        "--mode",
        choices=("offline", "full", "text-metrics-only"),
        default="offline",
        help="offline metrics, or execute submitted plans against Neo4j",
    )
    parser.add_argument(
        "--execute",
        action="store_true",
        help="alias for --mode full",
    )
    parser.add_argument(
        "--neo4j-password",
        default=None,
        help="partition-host password; defaults to NEO4J_PASSWORD",
    )
    parser.add_argument("--neo4j-config", type=Path, default=None)
    parser.add_argument("--query-timeout", type=float, default=30.0)
    parser.add_argument(
        "--oracle-merge-timeout-seconds",
        type=float,
        default=30.0,
        help=(
            "maximum seconds per oracle-merge diagnostic; use 0 to disable "
            "the timeout"
        ),
    )
    parser.add_argument(
        "--skip-oracle-merge",
        action="store_true",
        help="skip optional oracle-merge diagnostic to speed up execution evaluation",
    )
    parser.add_argument(
        "--execution-metrics-timeout-seconds",
        type=float,
        default=300.0,
        help=(
            "maximum seconds per example for isolated full execution metrics; "
            "use 0 to disable per-example timeouts"
        ),
    )
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument(
        "--text-metrics",
        choices=("auto", "off", "required"),
        default="auto",
        help="use HF Google-BLEU/ROUGE-L in full mode when installed",
    )
    parser.add_argument(
        "--text-metrics-timeout-seconds",
        type=float,
        default=300.0,
        help=(
            "maximum seconds per example for text metrics; use 0 to disable "
            "per-example timeouts"
        ),
    )
    parser.add_argument(
        "--worker-memory-percent-limit",
        type=float,
        default=98.0,
        help=(
            "kill the active per-example worker when overall system memory usage "
            "reaches this percentage; use 0 to disable"
        ),
    )
    parser.add_argument(
        "--evaluation-max-rows",
        type=int,
        default=5000,
        help=(
            "maximum rows evaluator-side merge/result metrics may process per "
            "sample; larger results are capped for scoring, and 0 disables the cap"
        ),
    )
    parser.add_argument(
        "--evaluation-max-list-items",
        type=int,
        default=15,
        help=(
            "maximum items retained from nested list-valued cells for all "
            "evaluator metrics; 0 disables list pruning"
        ),
    )
    parser.add_argument(
        "--text-metrics-max-rows",
        type=int,
        default=0,
        help=(
            "optional per-output row cap for text-metric serialization; "
            "0 keeps all rows"
        ),
    )
    parser.add_argument(
        "--overwrite-cache",
        action="store_true",
        help=(
            "delete reusable evaluator caches/checkpoints for the selected mode "
            "before running"
        ),
    )
    parser.add_argument(
        "--log-level",
        default="INFO",
        choices=("DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"),
        help="progress log level",
    )
    args = parser.parse_args(argv)
    if not 0 <= args.worker_memory_percent_limit <= 100:
        parser.error("--worker-memory-percent-limit must be between 0 and 100")
    if args.evaluation_max_rows < 0:
        parser.error("--evaluation-max-rows must be non-negative")
    if args.evaluation_max_list_items < 0:
        parser.error("--evaluation-max-list-items must be non-negative")
    worker_memory_percent_limit = (
        None
        if args.worker_memory_percent_limit <= 0
        else args.worker_memory_percent_limit
    )
    evaluation_max_rows = (
        args.evaluation_max_rows if args.evaluation_max_rows > 0 else None
    )
    evaluation_max_list_items = (
        args.evaluation_max_list_items
        if args.evaluation_max_list_items > 0
        else None
    )
    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    submission_path, collection_path, default_report, metadata_path = _input_paths(
        args.submission.resolve()
    )
    report_path = args.report or default_report
    if args.mode == "text-metrics-only":
        if report_path is None:
            parser.error("--mode text-metrics-only requires a report path or run directory")
        if args.text_metrics == "off":
            parser.error("--mode text-metrics-only requires --text-metrics auto or required")
        text_metrics_available = (
            importlib.util.find_spec("rouge_score") is not None
            and importlib.util.find_spec("nltk") is not None
        )
        if args.text_metrics == "required" and not text_metrics_available:
            raise RuntimeError(
                "text metrics are not installed; run with --extra evaluation"
            )
        if args.overwrite_cache:
            _delete_path(
                _text_metrics_checkpoint_path(
                    report_path,
                    args.text_metrics_max_rows
                    if args.text_metrics_max_rows > 0
                    else None,
                    None
                    if args.text_metrics_timeout_seconds <= 0
                    else args.text_metrics_timeout_seconds,
                    worker_memory_percent_limit,
                    evaluation_max_rows,
                    evaluation_max_list_items,
                )
            )
            _delete_path(_text_metrics_sidecar_path(report_path))
        summary = _compute_text_metrics_only(
            report_path.resolve(),
            text_metrics_timeout_s=(
                None
                if args.text_metrics_timeout_seconds <= 0
                else args.text_metrics_timeout_seconds
            ),
            text_metrics_max_rows=(
                args.text_metrics_max_rows
                if args.text_metrics_max_rows > 0
                else None
            ),
            worker_memory_percent_limit=worker_memory_percent_limit,
            evaluation_max_rows=evaluation_max_rows,
            evaluation_max_list_items=evaluation_max_list_items,
        )
        print(json.dumps(summary, indent=2))
        print(f"Detailed report: {report_path.resolve()}")
        return
    full = args.execute or args.mode == "full"
    neo4j_password = args.neo4j_password or os.environ.get("NEO4J_PASSWORD")
    if full and _missing_neo4j_password(neo4j_password):
        parser.error(
            "full execution requires a real NEO4J_PASSWORD or --neo4j-password; "
            "run `uv run --group neo4j t2c-test-neo4j --list-databases` "
            "to verify credentials before evaluating"
        )
    execution_cache_dir = (
        _execution_cache_dir(
            report_path.resolve(),
            submission_path=submission_path,
            release_dir=args.release_dir,
            neo4j_config=args.neo4j_config,
            query_timeout_s=args.query_timeout,
            evaluation_max_rows=evaluation_max_rows,
            evaluation_max_list_items=evaluation_max_list_items,
        )
        if full and report_path is not None
        else None
    )
    execution_metrics_timeout_s = (
        None
        if args.execution_metrics_timeout_seconds <= 0
        else args.execution_metrics_timeout_seconds
    )
    oracle_merge_timeout_s = (
        None
        if args.oracle_merge_timeout_seconds <= 0
        else args.oracle_merge_timeout_seconds
    )
    oracle_merge_enabled = not args.skip_oracle_merge
    execution_checkpoint_path = (
        _execution_checkpoint_path(
            report_path.resolve(),
            execution_cache_dir=execution_cache_dir,
            execution_metrics_timeout_s=execution_metrics_timeout_s,
            oracle_merge_enabled=oracle_merge_enabled,
            oracle_merge_timeout_s=oracle_merge_timeout_s,
            worker_memory_percent_limit=worker_memory_percent_limit,
            evaluation_max_rows=evaluation_max_rows,
            evaluation_max_list_items=evaluation_max_list_items,
        )
        if full
        and report_path is not None
        and execution_cache_dir is not None
        else None
    )
    if args.overwrite_cache and report_path is not None:
        _overwrite_caches(
            report_path=report_path.resolve(),
            execution_cache_dir=execution_cache_dir,
            execution_checkpoint_path=execution_checkpoint_path,
            include_text_metrics=full and args.text_metrics != "off",
            text_metrics_max_rows=(
                args.text_metrics_max_rows if args.text_metrics_max_rows > 0 else None
            ),
            text_metrics_timeout_s=(
                None
                if args.text_metrics_timeout_seconds <= 0
                else args.text_metrics_timeout_seconds
            ),
            worker_memory_percent_limit=worker_memory_percent_limit,
            evaluation_max_rows=evaluation_max_rows,
            evaluation_max_list_items=evaluation_max_list_items,
        )
    elif (
        full
        and report_path is not None
        and execution_checkpoint_path is not None
    ):
        _migrate_default_legacy_execution_checkpoint(
            report_path.resolve(),
            execution_checkpoint_path,
            execution_metrics_timeout_s=execution_metrics_timeout_s,
            oracle_merge_enabled=oracle_merge_enabled,
            oracle_merge_timeout_s=oracle_merge_timeout_s,
            worker_memory_percent_limit=worker_memory_percent_limit,
            evaluation_max_rows=evaluation_max_rows,
            evaluation_max_list_items=evaluation_max_list_items,
        )
    try:
        executor = None
        if full:
            progress = {"completed": 0}

            def execute(instance_id: str, _public: dict, submission: dict):
                progress["completed"] += 1
                log.debug(
                    "[%s] executing %s",
                    progress["completed"],
                    instance_id,
                )
                with LiveExecutionEnvironment(
                    password=neo4j_password,
                    neo4j_config=args.neo4j_config,
                    query_timeout_s=args.query_timeout,
                    evaluation_max_rows=evaluation_max_rows,
                    evaluation_max_list_items=evaluation_max_list_items,
                ) as environment:
                    return environment.execute(submission)

            executor = execute
        text_metric_evaluator = None
        text_metrics_available = (
            importlib.util.find_spec("rouge_score") is not None
            and importlib.util.find_spec("nltk") is not None
        )
        if full and args.text_metrics == "required" and not text_metrics_available:
            raise RuntimeError(
                "text metrics are not installed; run with --extra evaluation"
            )
        if (
            full
            and args.text_metrics != "off"
            and text_metrics_available
        ):
            text_metric_evaluator = compute_hf_text_metrics
        report = evaluate_submission(
            args.release_dir,
            submission_path,
            collection_records_path=collection_path,
            executor=executor,
            text_metric_evaluator=text_metric_evaluator,
            text_metrics_checkpoint_path=(
                _text_metrics_checkpoint_path(
                    report_path,
                    args.text_metrics_max_rows
                    if args.text_metrics_max_rows > 0
                    else None,
                    None
                    if args.text_metrics_timeout_seconds <= 0
                    else args.text_metrics_timeout_seconds,
                    worker_memory_percent_limit,
                    evaluation_max_rows,
                    evaluation_max_list_items,
                )
                if report_path is not None
                else None
            ),
            text_metrics_input_path=(
                _text_metric_inputs_path(
                    report_path,
                    evaluation_max_rows,
                    evaluation_max_list_items,
                )
                if report_path is not None
                else None
            ),
            execution_cache_dir=execution_cache_dir,
            execution_checkpoint_path=execution_checkpoint_path,
            text_metrics_max_rows=(
                args.text_metrics_max_rows
                if args.text_metrics_max_rows > 0
                else None
            ),
            oracle_merge_timeout_s=oracle_merge_timeout_s,
            oracle_merge_enabled=oracle_merge_enabled,
            isolate_execution_metrics=full,
            execution_metrics_timeout_s=execution_metrics_timeout_s,
            worker_memory_percent_limit=worker_memory_percent_limit,
            evaluation_max_rows=evaluation_max_rows,
            evaluation_max_list_items=evaluation_max_list_items,
            text_metrics_timeout_s=(
                None
                if args.text_metrics_timeout_seconds <= 0
                else args.text_metrics_timeout_seconds
            ),
            limit=args.limit,
        )
        if metadata_path is not None:
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
            if isinstance(metadata, dict):
                report["run"] = {
                    key: metadata.get(key)
                    for key in (
                        "run_id",
                        "configuration_hash",
                        "settings",
                        "model_metadata",
                        "git_commit",
                    )
                    if key in metadata
                }
    finally:
        pass
    if report_path:
        _merge_saved_text_metrics(
            report_path.resolve(),
            report,
            evaluation_max_rows=evaluation_max_rows,
            evaluation_max_list_items=evaluation_max_list_items,
            worker_memory_percent_limit=worker_memory_percent_limit,
        )
        _write_report_artifacts(report_path.resolve(), report)
    print(json.dumps(report["summary"], indent=2))
    if report_path:
        print(f"Detailed report: {report_path.resolve()}")


if __name__ == "__main__":
    main(sys.argv[1:])
