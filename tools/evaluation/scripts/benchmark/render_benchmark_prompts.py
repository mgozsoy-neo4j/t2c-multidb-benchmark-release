"""CLI: render benchmark prompt requests from the shipped release artifacts."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from t2c_multidb_evaluation.benchmark.prompting import render_requests

_REPO = Path(__file__).resolve().parents[4]


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Render provider-neutral benchmark requests.jsonl plus "
            "prompt_config.json from the local benchmark release artifacts."
        )
    )
    parser.add_argument(
        "--release-dir",
        type=Path,
        default=_REPO / "artifacts/benchmark",
        help="benchmark release directory (default: repo-root/artifacts/benchmark)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="output requests.jsonl path; prompt_config.json is written beside it",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="overwrite existing output files",
    )
    return parser


def main(argv: list[str] | None = None) -> None:
    args = _parser().parse_args(argv)
    summary = render_requests(
        args.release_dir,
        args.output,
        overwrite=args.overwrite,
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main(sys.argv[1:])
