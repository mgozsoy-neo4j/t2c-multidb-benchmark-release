"""Direct, resumable model-output collection for benchmark prompts."""

from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Callable

from jsonschema.validators import validator_for

from t2c_multidb_evaluation.benchmark.providers import (
    JsonObject,
    ModelProvider,
    OllamaProvider,
    ProviderRequestError,
    ProviderResult,
    RunSettings,
    create_provider,
    settings_payload,
)

_RUN_ID_UNSAFE = re.compile(r"[^a-zA-Z0-9._-]+")


def _now_iso() -> str:
    return datetime.now(UTC).isoformat()


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_json_atomic(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def _write_jsonl_atomic(path: Path, values: list[JsonObject]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        "".join(json.dumps(value, ensure_ascii=False) + "\n" for value in values),
        encoding="utf-8",
    )
    temporary.replace(path)


def _load_jsonl(path: Path) -> list[JsonObject]:
    if not path.is_file():
        return []
    rows: list[JsonObject] = []
    with path.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            value = json.loads(line)
            if not isinstance(value, dict):
                raise TypeError(f"{path}:{line_number}: expected an object")
            rows.append(value)
    return rows


def _git_commit(path: Path) -> str | None:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=path,
            check=True,
            capture_output=True,
            text=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    return result.stdout.strip() or None


def _validator(schema: JsonObject) -> Any:
    validator_class = validator_for(schema)
    validator_class.check_schema(schema)
    return validator_class(schema)


def _validation_messages(validator: Any, value: JsonObject) -> list[str]:
    errors = sorted(
        validator.iter_errors(value),
        key=lambda error: (list(error.path), error.message),
    )
    return [
        f"{'.'.join(str(part) for part in error.path) or '<root>'}: {error.message}"
        for error in errors
    ]


def _settings_payload(settings: RunSettings) -> JsonObject:
    return settings_payload(settings)


def _slug(value: str) -> str:
    cleaned = _RUN_ID_UNSAFE.sub("-", value).strip("-._").lower()
    return cleaned or "model"


def make_run_id(
    settings: RunSettings,
    *,
    prompt_config_sha256: str,
    requests_sha256: str,
    selected_ids: list[str],
) -> tuple[str, str]:
    payload = {
        "settings": _settings_payload(settings),
        "prompt_config_sha256": prompt_config_sha256,
        "requests_sha256": requests_sha256,
        "selected_ids": selected_ids,
    }
    config_hash = hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    temperature = (
        format(settings.temperature, "g").replace(".", "p")
        if settings.temperature is not None
        else "default"
    )
    run_id = "--".join(
        (
            _slug(settings.provider),
            _slug(settings.model),
            f"temp{temperature}",
            f"r{settings.repetition}",
            config_hash[:8],
        )
    )
    return run_id, config_hash


def _append_record(path: Path, record: JsonObject, lock: threading.Lock) -> None:
    line = json.dumps(record, ensure_ascii=False) + "\n"
    with lock, path.open("a", encoding="utf-8") as stream:
        stream.write(line)
        stream.flush()
        os.fsync(stream.fileno())


def _collect_one(
    request: JsonObject,
    *,
    provider: ModelProvider,
    system_message: JsonObject,
    response_schema: JsonObject,
    portable_validator: Any,
    canonical_validator: Any,
    settings: RunSettings,
) -> JsonObject:
    instance_id = str(request["instance_id"])
    started_at = _now_iso()
    attempts = 0
    for attempt in range(1, settings.retries + 2):
        attempts = attempt
        try:
            result = provider.generate(
                system_message,
                request["user_message"],
                response_schema,
            )
            break
        except ProviderRequestError as exc:
            if not exc.transient or attempt > settings.retries:
                return {
                    "instance_id": instance_id,
                    "status": "error",
                    "attempts": attempts,
                    "started_at": started_at,
                    "finished_at": _now_iso(),
                    "error": {
                        "type": type(exc).__name__,
                        "message": str(exc),
                        "transient": exc.transient,
                        "status_code": exc.status_code,
                    },
                }
            time.sleep(settings.retry_backoff_seconds * (2 ** (attempt - 1)))
        except Exception as exc:  # noqa: BLE001 -- provider bugs become run artifacts
            return {
                "instance_id": instance_id,
                "status": "error",
                "attempts": attempts,
                "started_at": started_at,
                "finished_at": _now_iso(),
                "error": {
                    "type": type(exc).__name__,
                    "message": str(exc),
                    "transient": False,
                },
            }
    else:  # pragma: no cover - loop always returns or breaks
        raise AssertionError("unreachable retry state")

    try:
        parsed = json.loads(result.content)
    except json.JSONDecodeError as exc:
        return {
            "instance_id": instance_id,
            "status": "invalid_output",
            "attempts": attempts,
            "started_at": started_at,
            "finished_at": _now_iso(),
            "response_text": result.content,
            "provider_response": result.raw_response,
            "usage": result.usage,
            "validation_errors": [f"invalid_json: {exc}"],
        }
    if not isinstance(parsed, dict):
        portable_errors = ["<root>: expected a JSON object"]
    else:
        portable_errors = _validation_messages(portable_validator, parsed)
    output = {"instance_id": instance_id, **parsed} if isinstance(parsed, dict) else None
    canonical_errors = (
        _validation_messages(canonical_validator, output)
        if isinstance(output, dict)
        else []
    )
    validation_errors = [
        *(f"portable: {message}" for message in portable_errors),
        *(f"canonical: {message}" for message in canonical_errors),
    ]
    return {
        "instance_id": instance_id,
        "status": "invalid_output" if validation_errors else "ok",
        "attempts": attempts,
        "started_at": started_at,
        "finished_at": _now_iso(),
        "response_text": result.content,
        "provider_response": result.raw_response,
        "usage": result.usage,
        "parsed_output": parsed,
        "validation_errors": validation_errors,
    }


def _summarize(
    selected_ids: list[str],
    records_by_id: dict[str, JsonObject],
) -> JsonObject:
    counts = {"ok": 0, "invalid_output": 0, "error": 0, "missing": 0}
    usage: dict[str, int | float] = {}
    for instance_id in selected_ids:
        record = records_by_id.get(instance_id)
        status = str(record.get("status")) if record else "missing"
        counts[status if status in counts else "error"] += 1
        if not record:
            continue
        record_usage = record.get("usage")
        if isinstance(record_usage, dict):
            for key, value in record_usage.items():
                if isinstance(value, (int, float)) and not isinstance(value, bool):
                    usage[key] = usage.get(key, 0) + value
    return {
        "selected": len(selected_ids),
        "counts": counts,
        "usage": usage,
    }


def collect_model_outputs(
    prompt_dir: Path,
    settings: RunSettings,
    *,
    selected_ids: list[str] | None = None,
    limit: int | None = None,
    run_id: str | None = None,
    output_root: Path | None = None,
    resume: bool = False,
    retry_errors: bool = False,
    provider: ModelProvider | None = None,
    progress_callback: Callable[[int, int, JsonObject | None], None] | None = None,
) -> JsonObject:
    """Collect and validate model plans without executing benchmark evaluation."""
    prompt_dir = prompt_dir.resolve()
    config_path = prompt_dir / "prompt_config.json"
    requests_path = prompt_dir / "requests.jsonl"
    prompt_config = json.loads(config_path.read_text(encoding="utf-8"))
    if not isinstance(prompt_config, dict):
        raise TypeError(f"{config_path}: expected an object")
    requests = _load_jsonl(requests_path)
    by_id = {str(request["instance_id"]): request for request in requests}
    if len(by_id) != len(requests):
        raise ValueError("requests.jsonl contains duplicate instance IDs")

    if selected_ids is not None:
        unknown = [instance_id for instance_id in selected_ids if instance_id not in by_id]
        if unknown:
            raise ValueError(f"unknown requested instance IDs: {unknown[:10]}")
        selected = [by_id[instance_id] for instance_id in selected_ids]
    else:
        selected = requests[:limit] if limit is not None else requests
    if not selected:
        raise ValueError("no benchmark requests selected")
    selected_instance_ids = [str(request["instance_id"]) for request in selected]

    prompt_config_sha256 = _sha256(config_path)
    requests_sha256 = _sha256(requests_path)
    generated_run_id, config_hash = make_run_id(
        settings,
        prompt_config_sha256=prompt_config_sha256,
        requests_sha256=requests_sha256,
        selected_ids=selected_instance_ids,
    )
    run_id = run_id or generated_run_id
    if (
        not run_id
        or _RUN_ID_UNSAFE.search(run_id)
        or run_id.startswith((".", "-"))
    ):
        raise ValueError("run_id may contain only letters, numbers, '.', '_', and '-'")
    if settings.concurrency < 1:
        raise ValueError("concurrency must be at least 1")
    if settings.retries < 0:
        raise ValueError("retries cannot be negative")
    output_root = (output_root or (prompt_dir / "outputs")).resolve()
    run_dir = output_root / run_id
    metadata_path = run_dir / "run_metadata.json"
    raw_path = run_dir / "raw_responses.jsonl"
    output_path = run_dir / "output.jsonl"
    summary_path = run_dir / "collection_summary.json"

    existing_metadata: JsonObject | None = None
    if run_dir.exists():
        if not resume:
            raise ValueError(f"run directory already exists; use --resume: {run_dir}")
        if metadata_path.is_file():
            value = json.loads(metadata_path.read_text(encoding="utf-8"))
            existing_metadata = value if isinstance(value, dict) else None
        if existing_metadata is None:
            raise ValueError(f"cannot resume without valid metadata: {metadata_path}")
        if existing_metadata.get("configuration_hash") != config_hash:
            raise ValueError("resume configuration does not match existing run")
        if existing_metadata.get("status") == "completed":
            raise ValueError(f"completed run cannot be overwritten: {run_dir}")
        if (
            existing_metadata.get("status") == "completed_with_errors"
            and not retry_errors
        ):
            raise ValueError(
                "run completed with errors; use --resume --retry-errors to retry them"
            )

    provider = provider or create_provider(settings)
    model_metadata = provider.describe_model()
    run_dir.mkdir(parents=True, exist_ok=True)
    metadata: JsonObject = {
        "format": 1,
        "run_id": run_id,
        "status": "running",
        "started_at": (
            existing_metadata.get("started_at")
            if existing_metadata
            else _now_iso()
        ),
        "updated_at": _now_iso(),
        "configuration_hash": config_hash,
        "settings": _settings_payload(settings),
        "model_metadata": model_metadata,
        "selection": {
            "count": len(selected_instance_ids),
            "instance_ids_sha256": hashlib.sha256(
                "\n".join(selected_instance_ids).encode("utf-8")
            ).hexdigest(),
        },
        "artifacts": {
            "prompt_config": str(config_path),
            "prompt_config_sha256": prompt_config_sha256,
            "requests": str(requests_path),
            "requests_sha256": requests_sha256,
        },
        "git_commit": _git_commit(prompt_dir),
    }
    _write_json_atomic(metadata_path, metadata)

    portable_schema = prompt_config.get("response_format", {}).get("schema")
    canonical_schema = prompt_config.get("canonical_output_schema")
    if not isinstance(portable_schema, dict) or not isinstance(canonical_schema, dict):
        raise TypeError("prompt_config.json is missing output schemas")
    portable_validator = _validator(portable_schema)
    canonical_validator = _validator(canonical_schema)
    system_message = prompt_config.get("system_message")
    if not isinstance(system_message, dict):
        raise TypeError("prompt_config.json is missing system_message")

    previous_records = _load_jsonl(raw_path)
    records_by_id = {
        str(record["instance_id"]): record
        for record in previous_records
        if record.get("instance_id")
    }
    pending: list[JsonObject] = []
    for request in selected:
        instance_id = str(request["instance_id"])
        previous = records_by_id.get(instance_id)
        if previous is None or (
            previous.get("status") == "error" and retry_errors
        ):
            pending.append(request)

    completed = len(selected_instance_ids) - len(pending)
    if progress_callback is not None:
        progress_callback(completed, len(selected_instance_ids), None)

    lock = threading.Lock()

    def collect(request: JsonObject) -> JsonObject:
        return _collect_one(
            request,
            provider=provider,
            system_message=system_message,
            response_schema=portable_schema,
            portable_validator=portable_validator,
            canonical_validator=canonical_validator,
            settings=settings,
        )

    try:
        if pending:
            probe = collect(pending.pop(0))
            _append_record(raw_path, probe, lock)
            records_by_id[str(probe["instance_id"])] = probe
            completed += 1
            if progress_callback is not None:
                progress_callback(completed, len(selected_instance_ids), probe)
            if probe.get("status") == "error":
                metadata.update(
                    {
                        "status": "failed_probe",
                        "updated_at": _now_iso(),
                        "finished_at": _now_iso(),
                    }
                )
                _write_json_atomic(metadata_path, metadata)
                summary = _summarize(selected_instance_ids, records_by_id)
                summary["status"] = "failed_probe"
                _write_json_atomic(summary_path, summary)
                _write_outputs(output_path, selected_instance_ids, records_by_id)
                return {
                    "run_dir": str(run_dir),
                    **summary,
                }

        with ThreadPoolExecutor(max_workers=settings.concurrency) as executor:
            futures = {executor.submit(collect, request): request for request in pending}
            for future in as_completed(futures):
                record = future.result()
                _append_record(raw_path, record, lock)
                records_by_id[str(record["instance_id"])] = record
                completed += 1
                if progress_callback is not None:
                    progress_callback(completed, len(selected_instance_ids), record)
    except KeyboardInterrupt:
        metadata.update({"status": "interrupted", "updated_at": _now_iso()})
        _write_json_atomic(metadata_path, metadata)
        summary = _summarize(selected_instance_ids, records_by_id)
        summary["status"] = "interrupted"
        _write_json_atomic(summary_path, summary)
        _write_outputs(output_path, selected_instance_ids, records_by_id)
        raise

    summary = _summarize(selected_instance_ids, records_by_id)
    terminal_count = sum(
        summary["counts"][key] for key in ("ok", "invalid_output", "error")
    )
    if terminal_count != len(selected_instance_ids):
        status = "interrupted"
    elif summary["counts"]["error"] or summary["counts"]["invalid_output"]:
        status = "completed_with_errors"
    else:
        status = "completed"
    summary["status"] = status
    _write_outputs(output_path, selected_instance_ids, records_by_id)
    _write_json_atomic(summary_path, summary)
    metadata.update(
        {
            "status": status,
            "updated_at": _now_iso(),
            "finished_at": _now_iso() if status == "completed" else None,
        }
    )
    _write_json_atomic(metadata_path, metadata)
    return {
        "run_dir": str(run_dir),
        **summary,
    }


def _write_outputs(
    output_path: Path,
    selected_ids: list[str],
    records_by_id: dict[str, JsonObject],
) -> None:
    outputs: list[JsonObject] = []
    for instance_id in selected_ids:
        record = records_by_id.get(instance_id)
        if not record:
            continue
        parsed = record.get("parsed_output")
        if isinstance(parsed, dict):
            outputs.append({"instance_id": instance_id, **parsed})
    _write_jsonl_atomic(output_path, outputs)
