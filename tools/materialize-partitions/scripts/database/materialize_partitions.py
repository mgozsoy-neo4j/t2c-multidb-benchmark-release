"""CLI: materialize partition shard databases (Module B)."""

from __future__ import annotations

import argparse
import json
import logging
import os
import re
import sys
from pathlib import Path

from t2c_multidb_common.materialize.canonical import (
    CANONICAL_GRID_DIR,
    DEFAULT_NEO4J_CONFIG,
    resolve_grid_dir,
)
from t2c_multidb_common.materialize.config import resolve_dual_neo4j_config
from t2c_multidb_materialize.materialize.grid import materialize_grid_partitions

log = logging.getLogger(__name__)


def main(argv: list[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    p = argparse.ArgumentParser(
        description="Materialize partition shard DBs from tu-graph to tu-graph-partitioned."
    )
    p.add_argument("--grid-dir", type=Path, default=CANONICAL_GRID_DIR)
    p.add_argument("--neo4j-config", type=Path, default=None)
    p.add_argument("--source-uri", default=os.environ.get("NEO4J_SOURCE_URI"))
    p.add_argument("--partition-uri", default=os.environ.get("NEO4J_PARTITION_URI"))
    p.add_argument("--source-user", default=os.environ.get("NEO4J_SOURCE_USER", "neo4j"))
    p.add_argument("--partition-user", default=os.environ.get("NEO4J_PARTITION_USER", "neo4j"))
    p.add_argument("--only", nargs="*", default=None)
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--use-apoc", action="store_true")
    p.add_argument("--password", default=os.environ.get("NEO4J_PASSWORD"))
    p.add_argument(
        "--db-name-suffix",
        default="",
        help="append to every shard database name (e.g. -tmp); skips the manifest write",
    )
    args = p.parse_args(argv)
    if args.db_name_suffix and not re.fullmatch(r"[a-z0-9.-]+", args.db_name_suffix):
        raise SystemExit("--db-name-suffix may only contain a-z, 0-9, '.' and '-'")

    grid_dir = resolve_grid_dir(args.grid_dir)
    if not grid_dir.is_dir():
        raise SystemExit(f"grid dir not found: {grid_dir}")

    config_path = args.neo4j_config
    if config_path is None and DEFAULT_NEO4J_CONFIG.is_file():
        config_path = DEFAULT_NEO4J_CONFIG
    if config_path is None and not (args.source_uri and args.partition_uri):
        raise SystemExit(
            f"provide --neo4j-config or both --source-uri and --partition-uri "
            f"(or copy {DEFAULT_NEO4J_CONFIG})"
        )

    config = resolve_dual_neo4j_config(
        config_path=config_path,
        grid_dir=args.grid_dir,
        source_uri=args.source_uri,
        partition_uri=args.partition_uri,
        source_user=args.source_user,
        partition_user=args.partition_user,
    )

    password = args.password
    if not password and not args.dry_run:
        import getpass

        password = getpass.getpass("Neo4j password: ")

    only = frozenset(args.only) if args.only else None
    summary = materialize_grid_partitions(
        grid_dir,
        config,
        password=password or "",
        only=only,
        dry_run=args.dry_run,
        use_apoc=args.use_apoc,
        name_suffix=args.db_name_suffix,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main(sys.argv[1:])
