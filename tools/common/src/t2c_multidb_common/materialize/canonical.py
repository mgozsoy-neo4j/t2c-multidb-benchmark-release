"""Canonical partition grid chosen from experiment sweeps."""

from __future__ import annotations

from pathlib import Path

_REPO = Path(__file__).resolve().parents[5]

# Best grid from louvain_weighted sweeps (see experiments/tu_graph/outputs/grid_stats.md).
CANONICAL_GRID_ID = "louvain_weighted/resolution_2.0_alpha_2.0"

CANONICAL_GRID_DIR = (
    _REPO
    / "experiments/tu_graph/outputs"
    / "louvain_weighted"
    / "resolution_2.0_alpha_2.0"
)

MANIFEST_NAME = "partition_neo4j_manifest.json"

DEFAULT_NEO4J_CONFIG = _REPO / "artifacts/database/examples/configs/neo4j_dual_instance.example.json"

# Repeatable G1/G2 validation on pre-materialized shards (see docs/RUNBOOK.md).
DEFAULT_PARTITION_HOST_NEO4J_CONFIG = (
    _REPO / "artifacts/database/examples/configs/neo4j_partition_host.example.json"
)


def resolve_grid_dir(grid_dir: Path) -> Path:
    path = grid_dir if grid_dir.is_absolute() else Path.cwd() / grid_dir
    return path.resolve()


def is_canonical_grid_dir(folder: Path) -> bool:
    return resolve_grid_dir(folder) == resolve_grid_dir(CANONICAL_GRID_DIR)
