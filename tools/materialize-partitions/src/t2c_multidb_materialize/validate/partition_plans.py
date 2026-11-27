"""Discover partition plan JSON files (no Neo4j validation deps)."""

from __future__ import annotations

from pathlib import Path


def discover_partition_plans(output_dir: Path) -> dict[str, Path]:
    """``partition_plan.<Database>.json`` → logical database name."""
    plans: dict[str, Path] = {}
    for path in sorted(output_dir.glob("partition_plan.*.json")):
        name = path.name
        if not name.startswith("partition_plan.") or not name.endswith(".json"):
            continue
        db = name[len("partition_plan.") : -len(".json")]
        plans[db] = path
    return plans
