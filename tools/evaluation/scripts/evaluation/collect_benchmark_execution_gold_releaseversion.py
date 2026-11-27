"""Collect execution gold from the public release-format benchmark files.

This script reads:

- ``public/examples.jsonl``
- ``gold/examples.jsonl``

from the shipped release layout and executes the gold sub-queries directly.

Unlike the older internal collector, it does not depend on a packed
``examples.json`` row format.
"""

from __future__ import annotations

import argparse
import gzip
import json
import logging
import os
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from t2c_multidb_common.materialize.config import resolve_dual_neo4j_config
from t2c_multidb_common.materialize.drivers import close_dual_drivers, open_dual_runners
from t2c_multidb_evaluation.synthetic.cross_db.neo4jlabs.runner import Neo4jLabsRunner
from t2c_multidb_evaluation.validate.cross_db import validate_cross_db_row

JsonObject = dict[str, Any]
log = logging.getLogger(__name__)
_REPO = Path(__file__).resolve().parents[4]


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _load_jsonl(path: Path) -> list[JsonObject]:
    opener = gzip.open if path.suffix == ".gz" else open
    rows: list[JsonObject] = []
    with opener(path, "rt", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            value = json.loads(line)
            if not isinstance(value, dict):
                raise ValueError(f"{path}:{line_number}: expected JSON object")
            rows.append(value)
    return rows


def _by_id(rows: list[JsonObject], *, label: str) -> dict[str, JsonObject]:
    result: dict[str, JsonObject] = {}
    for row in rows:
        instance_id = str(row.get("instance_id") or "")
        if not instance_id:
            raise ValueError(f"{label}: row missing instance_id")
        if instance_id in result:
            raise ValueError(f"{label}: duplicate instance_id {instance_id!r}")
        result[instance_id] = row
    return result


def _append_record(path: Path, record: JsonObject) -> None:
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "at", encoding="utf-8") as stream:
        stream.write(json.dumps(record, ensure_ascii=False) + "\n")


def _load_existing(path: Path) -> dict[str, JsonObject]:
    if not path.is_file():
        return {}
    return _by_id(_load_jsonl(path), label="existing execution gold")


def _write_records(path: Path, records: dict[str, JsonObject], order: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp")
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(tmp, "wt", encoding="utf-8") as stream:
        for instance_id in order:
            if instance_id in records:
                stream.write(json.dumps(records[instance_id], ensure_ascii=False) + "\n")
    tmp.replace(path)


def _record_succeeded(record: JsonObject | None) -> bool:
    return bool(
        record
        and "error" not in record
        and "expected_intermediate" in record
        and "expected_final" in record
    )


def _synthesized_row(public: JsonObject, gold: JsonObject) -> JsonObject:
    steps = gold.get("steps")
    merge_spec = gold.get("merge_spec")
    if not isinstance(steps, list) or not isinstance(merge_spec, dict):
        raise ValueError("gold row must contain steps[] and merge_spec")
    sub_cyphers: dict[str, str] = {}
    for index, step in enumerate(steps):
        if not isinstance(step, dict):
            raise ValueError(f"step {index} is not an object")
        database_id = str(step.get("database_id") or "")
        cypher = str(step.get("cypher") or "")
        if not database_id or not cypher:
            raise ValueError(f"step {index} is missing database_id or cypher")
        if database_id in sub_cyphers:
            raise ValueError(f"duplicate step database in gold row: {database_id}")
        sub_cyphers[database_id] = cypher
    return {
        "instance_id": public.get("instance_id"),
        "group": public.get("benchmark_group"),
        # For public release execution-gold collection we want result materialization,
        # not validator-style rejection on empty joins.
        "allow_empty_join_merge": True,
        "phase2_decomposition": {
            "decomposable": bool(gold.get("decomposable")),
            "sub_cyphers": sub_cyphers,
            "merge_spec": merge_spec,
        },
    }


def _uses_labs_backend(gold: JsonObject) -> bool:
    steps = gold.get("steps")
    if not isinstance(steps, list) or not steps:
        return False
    aliases = [str(step.get("database_id") or "") for step in steps if isinstance(step, dict)]
    return bool(aliases) and all(alias.startswith("neo4jlabs_demo_db_") for alias in aliases)


def _collect_one(
    public: JsonObject,
    gold: JsonObject,
    *,
    partition_runner: Any | None,
    partition_db_map: dict[str, str] | None,
    labs_runner: Any | None,
) -> JsonObject:
    row = _synthesized_row(public, gold)
    if _uses_labs_backend(gold):
        if labs_runner is None:
            raise RuntimeError("Neo4j Labs runner is not available")
        outcome = validate_cross_db_row(
            row,
            labs_runner,
            db_map=None,
            allow_empty_join_merge=True,
            require_consumer_rows=False,
        )
    else:
        if partition_runner is None or partition_db_map is None:
            raise RuntimeError(
                "partition-backed gold execution requires --neo4j-config or both "
                "--source-uri and --partition-uri"
            )
        outcome = validate_cross_db_row(
            row,
            partition_runner,
            db_map=partition_db_map,
            allow_empty_join_merge=True,
            require_consumer_rows=False,
        )
    if outcome.sub_records is None or outcome.merged_records is None:
        reason = str(outcome.reason or "execution_failed")
        detail = str(outcome.error or "").strip()
        return {
            "instance_id": str(public.get("instance_id") or ""),
            "error": f"{reason}: {detail}" if detail else reason,
        }
    # The release-format benchmark does not ship monolithic source Cypher, so
    # oracle_result mirrors the executed gold-plan final result.
    return {
        "instance_id": str(public.get("instance_id") or ""),
        "expected_intermediate": outcome.sub_records,
        "expected_final": outcome.merged_records,
        "oracle_result": outcome.merged_records,
        "executed_sub_cyphers": outcome.executed_sub_cyphers or {},
    }


def collect_execution_gold_releaseversion(
    benchmark_dir: Path,
    *,
    output_path: Path | None = None,
    resume: bool = True,
    limit: int | None = None,
    source_groups: set[str] | None = None,
    password: str | None = None,
    neo4j_config: Path | None = None,
    source_uri: str | None = None,
    partition_uri: str | None = None,
    source_user: str = "neo4j",
    partition_user: str = "neo4j",
) -> JsonObject:
    benchmark_dir = benchmark_dir.resolve()
    public_rows = _load_jsonl(benchmark_dir / "public/examples.jsonl")
    gold_rows = _load_jsonl(benchmark_dir / "gold/examples.jsonl")
    public_by_id = _by_id(public_rows, label="public examples")
    gold_by_id = _by_id(gold_rows, label="gold examples")
    order = [str(row.get("instance_id") or "") for row in public_rows]

    selected_ids = [
        instance_id
        for instance_id in order
        if instance_id in gold_by_id
        and (
            not source_groups
            or str((public_by_id[instance_id]).get("benchmark_group") or "") in source_groups
        )
    ]
    if limit is not None:
        selected_ids = selected_ids[:limit]

    output_path = (output_path or benchmark_dir / "gold/execution_results.jsonl.gz").resolve()
    records = _load_existing(output_path) if resume else {}
    records = {
        instance_id: record
        for instance_id, record in records.items()
        if instance_id in set(order)
    }
    if records:
        _write_records(output_path, records, order)
    elif output_path.exists():
        output_path.unlink()

    requested = 0
    skipped = 0
    completed = sum(1 for iid in selected_ids if _record_succeeded(records.get(iid)))

    need_partition = any(
        not _uses_labs_backend(gold_by_id[iid]) for iid in selected_ids
    )
    need_labs = any(_uses_labs_backend(gold_by_id[iid]) for iid in selected_ids)

    partition_runner = None
    partition_db_map = None
    source_driver = None
    partition_driver = None
    partition_config = None
    if need_partition:
        config_path = neo4j_config
        partition_config = resolve_dual_neo4j_config(
            config_path=config_path,
            source_uri=source_uri,
            partition_uri=partition_uri,
            source_user=source_user,
            partition_user=partition_user,
            grid_dir=benchmark_dir,
        )
        if not password:
            raise ValueError(
                "partition-backed execution requires NEO4J_PASSWORD or --password"
            )
        source_driver, partition_driver, _source_runner, partition_runner = open_dual_runners(
            partition_config,
            password=password,
        )
        partition_db_map = partition_config.db_map

    labs_runner = Neo4jLabsRunner.connect() if need_labs else None
    try:
        for index, instance_id in enumerate(selected_ids, 1):
            existing = records.get(instance_id)
            if resume and _record_succeeded(existing):
                skipped += 1
                continue
            requested += 1
            log.info("[%s/%s] %s", index, len(selected_ids), instance_id)
            public = public_by_id[instance_id]
            gold = gold_by_id[instance_id]
            try:
                record = _collect_one(
                    public,
                    gold,
                    partition_runner=partition_runner,
                    partition_db_map=partition_db_map,
                    labs_runner=labs_runner,
                )
            except Exception as exc:  # noqa: BLE001
                record = {"instance_id": instance_id, "error": str(exc)}
            _append_record(output_path, record)
            records[instance_id] = record
            if _record_succeeded(record):
                completed += 1
                log.info("[%s/%s] %s — ok", index, len(selected_ids), instance_id)
            else:
                log.info("[%s/%s] %s — error", index, len(selected_ids), instance_id)
    finally:
        if labs_runner is not None:
            labs_runner.close()
        if (
            source_driver is not None
            and partition_driver is not None
            and partition_config is not None
        ):
            close_dual_drivers(source_driver, partition_driver, partition_config)

    _write_records(output_path, records, order)
    statuses = Counter(
        "ok" if _record_succeeded(records.get(instance_id)) else "error"
        for instance_id in selected_ids
        if instance_id in records
    )
    summary = {
        "format": 1,
        "generated_at": _now_iso(),
        "mode": "release_format",
        "output_path": str(output_path),
        "selected_rows": len(selected_ids),
        "executed": requested,
        "skipped_existing_ok": skipped,
        "records": len(records),
        "statuses": dict(sorted(statuses.items())),
    }
    summary_path = output_path.with_name("execution_results_summary.json")
    summary_path.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return summary


def main(argv: list[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(
        description=(
            "Collect execution gold from the shipped release-format benchmark "
            "(public/examples.jsonl + gold/examples.jsonl)."
        )
    )
    parser.add_argument(
        "--benchmark-dir",
        type=Path,
        default=_REPO / "artifacts/benchmark",
    )
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument(
        "--source-group",
        action="append",
        choices=["G1", "G2", "G3", "G4", "G5"],
        help="repeat to restrict collection by benchmark group",
    )
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--no-resume", action="store_true")
    parser.add_argument("--password", default=os.environ.get("NEO4J_PASSWORD"))
    parser.add_argument("--neo4j-config", type=Path, default=None)
    parser.add_argument("--source-uri", default=os.environ.get("NEO4J_SOURCE_URI"))
    parser.add_argument(
        "--partition-uri", default=os.environ.get("NEO4J_PARTITION_URI")
    )
    parser.add_argument(
        "--source-user", default=os.environ.get("NEO4J_SOURCE_USER", "neo4j")
    )
    parser.add_argument(
        "--partition-user", default=os.environ.get("NEO4J_PARTITION_USER", "neo4j")
    )
    args = parser.parse_args(argv)
    summary = collect_execution_gold_releaseversion(
        args.benchmark_dir,
        output_path=args.output,
        resume=not args.no_resume,
        limit=args.limit,
        source_groups=set(args.source_group or []),
        password=args.password,
        neo4j_config=args.neo4j_config,
        source_uri=args.source_uri,
        partition_uri=args.partition_uri,
        source_user=args.source_user,
        partition_user=args.partition_user,
    )
    print(json.dumps(summary, indent=2))
    if summary["statuses"].get("error"):
        raise SystemExit(1)


if __name__ == "__main__":
    main(sys.argv[1:])
