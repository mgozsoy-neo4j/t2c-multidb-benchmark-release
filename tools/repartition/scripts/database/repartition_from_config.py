"""Run user-defined repartitioning from a JSON config file.

This is the public-release wrapper around ``t2c_multidb_repartition.driver``.
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from t2c_multidb_repartition.driver import RunConfig, run


def main(argv: list[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(
        description=(
            "Partition source-graph data with user-defined settings and optionally "
            "build enriched multi-database outputs."
        )
    )
    parser.add_argument("config", type=Path, help="JSON config for t2c_multidb_repartition.driver.RunConfig")
    args = parser.parse_args(argv)
    config = RunConfig.model_validate_json(args.config.read_text(encoding="utf-8"))
    run(config)


if __name__ == "__main__":
    main(sys.argv[1:])
