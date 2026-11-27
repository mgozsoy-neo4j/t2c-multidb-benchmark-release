"""
Read local Text2GQL benchmark tree (same layout as upload_to_hf.py collect_files):

  <data_root>/<Domain>/Cypher/*_cypher.json
  <data_root>/<Domain>/Cypher/schema.txt

For every domain folder, load schema once and every ``*_cypher.json`` in ``Cypher/``,
map each record to eval-style dicts, merge into one list, write one JSON file.

Record → row (same keys as load_text2gql_hf_as_eval.py):
  initial_question     → question
  schema.txt content   → schema
  initial_gql          → cypher
  id                   → instance_id
  database             → database_reference_alias
  source               → data_source
  difficulty           → difficulty

Rows without non-empty question, schema, and cypher are skipped.

Run as a script: edit ``data_root``, ``out_path``, and ``normalize_backslashes`` under
``if __name__ == "__main__"`` then ``python export_local_text2gql_to_eval_json.py``.

Reference paper: Text2GQL-Bench: A Text to Graph Query Language Benchmark
[Experiment, Analysis & Benchmark] - https://arxiv.org/pdf/2602.11745
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys
from pathlib import Path
from typing import Any

_REPO = os.path.dirname(
    os.path.dirname(
        os.path.dirname(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        )
    )
)


def local_text2gql_root_to_eval_rows(
    data_root: str,
) -> list[dict[str, Any]]:
    """
    Walk ``data_root`` for domain directories; read ``Cypher/schema.txt`` and each
    ``Cypher/*_cypher.json``; return one flat list of eval-style rows.
    """
    rows: list[dict[str, Any]] = []
    if not os.path.isdir(data_root):
        return rows

    for domain in sorted(os.listdir(data_root)):
        domain_path = os.path.join(data_root, domain)
        if not os.path.isdir(domain_path) or domain.startswith("."):
            continue

        cypher_dir = os.path.join(domain_path, "Cypher")
        schema_path = os.path.join(cypher_dir, "schema.txt")
        if not os.path.isfile(schema_path):
            print(f"  [WARN] missing schema.txt for domain {domain!r}, skipping")
            continue

        with open(schema_path, encoding="utf-8") as sf:
            schema_text = sf.read().strip()

        json_paths = sorted(glob.glob(os.path.join(cypher_dir, "*_cypher.json")))
        if not json_paths:
            print(f"  [WARN] no *_cypher.json in {cypher_dir}, skipping")
            continue

        for json_path in json_paths:
            with open(json_path, encoding="utf-8") as jf:
                records = json.load(jf)
            if not isinstance(records, list):
                print(f"  [WARN] expected list in {json_path}, skipping file")
                continue

            for rec in records:
                if not isinstance(rec, dict):
                    continue
                question = (rec.get("initial_question") or "").strip()
                cypher = (rec.get("initial_gql") or "").strip()

                if not question or not schema_text or not cypher:
                    continue
                rows.append(
                    {
                        "question": question,
                        "schema": schema_text,
                        "cypher": cypher,
                        "instance_id": rec.get("id"),
                        "database_reference_alias": rec.get("database"),
                        "data_source": rec.get("source"),
                        "difficulty": rec.get("difficulty"),
                    }
                )

    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=(
            "Convert a local Text2GQL benchmark tree into one eval-style JSON file."
        )
    )
    parser.add_argument(
        "--data-root",
        type=Path,
        default=Path(_REPO) / "artifacts" / "database" / "test",
        help="root directory containing per-domain Text2GQL folders",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path(_REPO) / "artifacts" / "database" / "text2gql_test_all.json",
        help="output JSON path",
    )
    args = parser.parse_args(sys.argv[1:])

    data_root = args.data_root.expanduser().resolve()
    out_path = args.out.expanduser().resolve()
    if not data_root.is_dir():
        raise SystemExit(f"Not a directory: {data_root}")

    data = local_text2gql_root_to_eval_rows(data_root=str(data_root))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(data, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(f"Wrote {len(data)} rows to {out_path}")
