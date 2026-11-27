"""Post-prune summary statistics for enriched datasets."""

from __future__ import annotations

import json
import logging
import re
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any

_TARGET_DB_ALIAS_RE = re.compile(r"^(?P<base>.+)_db_\d+$")


def target_dbs_from_row(row: dict[str, Any]) -> list[str]:
    dbs = row.get("target_dbs")
    if dbs is None:
        dbs = row.get("partitions")
    if not isinstance(dbs, list):
        return []
    return [str(x) for x in dbs]


def logical_database_from_target_db(alias: str) -> str:
    """``Finance_db_0`` → ``Finance``."""
    m = _TARGET_DB_ALIAS_RE.match(alias)
    return m.group("base") if m else alias


def _stdev(values: list[int]) -> float:
    if len(values) < 2:
        return 0.0
    return statistics.stdev(values)


def _mean(values: list[int]) -> float:
    if not values:
        return 0.0
    return statistics.mean(values)


def summarize_prune(
    rows_all: list[dict[str, Any]],
    rows_kept: list[dict[str, Any]],
) -> dict[str, Any]:
    """Aggregate counts for full vs pruned enriched rows."""
    kept_ids = {id(row) for row in rows_kept}
    per_db_all: dict[str, list[dict[str, Any]]] = defaultdict(list)
    per_db_kept: dict[str, list[dict[str, Any]]] = defaultdict(list)

    for row in rows_all:
        dbs = target_dbs_from_row(row)
        if not dbs:
            per_db_all["_unknown"].append(row)
            if id(row) in kept_ids:
                per_db_kept["_unknown"].append(row)
            continue
        db_name = logical_database_from_target_db(dbs[0])
        per_db_all[db_name].append(row)
        if id(row) in kept_ids:
            per_db_kept[db_name].append(row)

    all_counts = [len(target_dbs_from_row(r)) for r in rows_all]
    kept_counts = [len(target_dbs_from_row(r)) for r in rows_kept]

    per_database: dict[str, Any] = {}
    for db_name in sorted(per_db_all):
        all_rows = per_db_all[db_name]
        kept_rows = per_db_kept.get(db_name, [])
        kept_n = len(kept_rows)
        all_n = len(all_rows)
        kcounts = [len(target_dbs_from_row(r)) for r in kept_rows]
        acounts = [len(target_dbs_from_row(r)) for r in all_rows]
        multi_in_full = sum(1 for c in acounts if c > 1)
        per_database[db_name] = {
            "examples_total": all_n,
            "examples_kept": kept_n,
            "examples_dropped": all_n - kept_n,
            "multi_target_db_in_full_enriched": multi_in_full,
            "multi_target_db_fraction_in_full_enriched": (
                (multi_in_full / all_n) if all_n else 0.0
            ),
            "avg_target_dbs_all": _mean(acounts),
            "avg_target_dbs_kept": _mean(kcounts),
            "stdev_target_dbs_kept": _stdev(kcounts),
            "min_target_dbs_kept": min(kcounts) if kcounts else 0,
            "max_target_dbs_kept": max(kcounts) if kcounts else 0,
        }

    return {
        "examples_total": len(rows_all),
        "examples_kept": len(rows_kept),
        "examples_dropped": len(rows_all) - len(rows_kept),
        "avg_target_dbs_all": _mean(all_counts),
        "stdev_target_dbs_all": _stdev(all_counts),
        "avg_target_dbs_kept": _mean(kept_counts),
        "stdev_target_dbs_kept": _stdev(kept_counts),
        "min_target_dbs_kept": min(kept_counts) if kept_counts else 0,
        "max_target_dbs_kept": max(kept_counts) if kept_counts else 0,
        "per_database": per_database,
    }


def log_prune_statistics(
    rows_all: list[dict[str, Any]],
    rows_kept: list[dict[str, Any]],
    *,
    logger: logging.Logger | None = None,
) -> dict[str, Any]:
    """Log human-readable prune stats; return the summary dict."""
    log = logger or logging.getLogger(__name__)
    stats = summarize_prune(rows_all, rows_kept)

    log.info(
        "[prune:stats] pruned file (len(target_dbs)>1): n=%d avg_target_dbs=%.2f "
        "stdev=%.2f min=%d max=%d",
        stats["examples_kept"],
        stats["avg_target_dbs_kept"],
        stats["stdev_target_dbs_kept"],
        stats["min_target_dbs_kept"],
        stats["max_target_dbs_kept"],
    )
    log.info(
        "[prune:stats] full enriched file (all rows): n=%d avg_target_dbs=%.2f stdev=%.2f",
        stats["examples_total"],
        stats["avg_target_dbs_all"],
        stats["stdev_target_dbs_all"],
    )

    for db_name, db_stats in stats["per_database"].items():
        log.info(
            "[prune:stats] database=%s total=%d kept=%d dropped=%d "
            "multi_target_db_fraction_in_full_enriched=%.3f "
            "(%d/%d in full enriched file) avg_target_dbs_kept=%.2f stdev=%.2f",
            db_name,
            db_stats["examples_total"],
            db_stats["examples_kept"],
            db_stats["examples_dropped"],
            db_stats["multi_target_db_fraction_in_full_enriched"],
            db_stats["multi_target_db_in_full_enriched"],
            db_stats["examples_total"],
            db_stats["avg_target_dbs_kept"],
            db_stats["stdev_target_dbs_kept"],
        )

    return stats


def partition_stats_from_layout(
    database: str | None,
    layout_meta: dict[str, Any],
) -> dict[str, Any]:
    """Extract partition log-line fields from ``PartitionLayout.meta``."""
    metric = layout_meta.get("multi_db_fraction_on_input") or {}
    rendered = layout_meta.get("capability_on_input_rendered") or {}
    return {
        "database": database,
        "strategy": layout_meta.get("strategy"),
        "shards": layout_meta.get("num_shards_after_pruning"),
        "num_shards_raw": layout_meta.get("num_shards_raw"),
        "overlapping_shards": layout_meta.get("overlapping_shards"),
        "multi_db_fraction": metric.get("multi_db_fraction"),
        "multi_db_examples": metric.get("multi_db_examples"),
        "examples_with_known_labels": metric.get("examples_with_known_labels"),
        "avg_shards_per_example": metric.get("avg_shards_per_example"),
        "local_answerability_fraction": metric.get("local_answerability_fraction"),
        "local_answerability_fraction_rendered": rendered.get(
            "local_answerability_fraction"
        ),
        "cross_shard_cooccurrence_pairs": metric.get("cross_shard_cooccurrence_pairs"),
        "hyperedge_count": metric.get("hyperedge_count"),
        "labels_in_workload_fraction": metric.get("labels_in_workload_fraction"),
    }


def write_run_statistics(output_dir: Path, stats: dict[str, Any]) -> Path:
    """Write ``run_stats.json`` beside ``config.json`` in ``output_dir``."""
    path = output_dir / "run_stats.json"
    path.write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
    return path
