#!/usr/bin/env python3
"""
End-to-end setup: copy CSVs, create databases, and load all data into Neo4j.

Combines steps 3–5 from the README:
  Step 3  Copy CSV files into Neo4j's import directory (one subdir per database)
  Step 4  Create all six databases in Neo4j
  Step 5  Execute neo4j_import.cypher for each database

Requires the Neo4j Python driver:
    uv sync

Usage:
    python3 setup_neo4j.py --import-dir <neo4j_import_dir> [--password PASSWORD]

Example (Neo4j Desktop, macOS):
    python3 setup_neo4j.py \
        --import-dir ~/Library/Application\\ Support/com.Neo4j.Relate/Data/dbmss/<id>/import \
        --password secret

Example (Neo4j Server):
    python3 setup_neo4j.py --import-dir /usr/local/var/neo4j/import --password secret

Optional flags (defaults shown):
    --uri       bolt://localhost:7687
    --user      neo4j
    --password  (prompted if omitted)
    --only      load only specific databases (space-separated)
    --test-dir  path to the directory containing dataset folders (default: ./artifacts/database/test)
    --skip-copy skip the CSV copy step (if already done)
    --skip-create skip the CREATE DATABASE step (if databases already exist)
"""

import argparse
import getpass
import re
import shutil
import sys
import time
from pathlib import Path

_REPO = Path(__file__).resolve().parents[4]

try:
    from neo4j import GraphDatabase
    from neo4j.exceptions import Neo4jError
except ImportError:
    sys.exit("ERROR: Neo4j driver not installed. Run:  pip install neo4j")


# Each tuple is:
# - dataset folder under ./test/
# - Neo4j database name (must be ascii letters/digits plus dots/dashes; underscores are rejected on many Neo4j 5.x installs)
# - subdirectory name under Neo4j's import/ directory (must match file:/// paths inside neo4j_import.cypher)
DATASETS = [
    ("Financial_Payment", "financial-payment", "financial_payment"),
    ("Information_Technology_IT_Asset_Management", "it-asset-management", "it_asset_management"),
    ("Knowledge_Graph_Geography", "knowledge-graph-geography", "knowledge_graph_geography"),
    ("Manufacturing_BOM(Bill_Of_Materials)", "manufacturing-bom", "manufacturing_bom"),
    ("Manufacturing_Production_Process", "manufacturing-production", "manufacturing_production"),
    ("Social_Network_Twitter", "social-network-twitter", "social_network_twitter"),
]


# ---------------------------------------------------------------------------
# Copy CSVs
# ---------------------------------------------------------------------------


def copy_csvs(import_dir: Path, only: list[str], test_dir: Path) -> None:
    print("\n" + "=" * 60)
    print("### Copying CSVs into Neo4j import directory")
    print("=" * 60)

    for folder_name, db_name, import_subdir in DATASETS:
        if only and db_name not in only:
            continue
        src_dir = test_dir / folder_name / "Cypher" / "TuGraph-DB_Instance"
        if not src_dir.exists():
            print(f"  SKIP (source not found): {folder_name}")
            continue

        csv_files = list(src_dir.glob("*.csv"))
        if not csv_files:
            print(f"  SKIP (no CSVs): {folder_name}")
            continue

        dest_dir = import_dir / import_subdir
        dest_dir.mkdir(parents=True, exist_ok=True)
        for f in csv_files:
            shutil.copy2(f, dest_dir / f.name)

        print(f"  {db_name:40}  {len(csv_files):2} CSVs  →  {dest_dir}")

    print("  Done.")


# ---------------------------------------------------------------------------
# Create databases
# ---------------------------------------------------------------------------


def create_databases(driver, only: list[str]) -> None:
    print("\n" + "=" * 60)
    print("### Creating databases")
    print("=" * 60)

    with driver.session(database="system") as session:
        for _, db_name, _ in DATASETS:
            if only and db_name not in only:
                continue
            # DDL wants a literal identifier; backticks also avoid parsing issues.
            session.run(f"CREATE DATABASE `{db_name}` IF NOT EXISTS").consume()
            print(f"  CREATE DATABASE {db_name}")

        print("\n  Current databases:")
        for record in session.run("SHOW DATABASES"):
            print(f"    {record['name']:45}  [{record['currentStatus']}]")


# ---------------------------------------------------------------------------
# Load data
# ---------------------------------------------------------------------------


def split_statements(text: str) -> list[str]:
    clean_lines = [line for line in text.splitlines() if line.strip() and not line.strip().startswith("//")]
    parts = re.split(r";\s*", "\n".join(clean_lines))
    return [p.strip() for p in parts if p.strip()]


def load_one(driver, folder_name: str, db_name: str, test_dir: Path) -> None:
    cypher_path = test_dir / folder_name / "Cypher" / "TuGraph-DB_Instance" / "neo4j_import.cypher"
    if not cypher_path.exists():
        print("  SKIP — neo4j_import.cypher not found")
        return

    statements = split_statements(cypher_path.read_text(encoding="utf-8"))
    print(f"  {len(statements)} statements ...")

    with driver.session(database=db_name) as session:
        for i, stmt in enumerate(statements, 1):
            label = stmt[:60].replace("\n", " ")
            print(f"    [{i:3}/{len(statements)}] {label} ...", end="", flush=True)
            t0 = time.time()
            try:
                summary = session.run(stmt).consume()
                elapsed = time.time() - t0
                c = summary.counters
                stats = []
                if c.nodes_created:
                    stats.append(f"+{c.nodes_created} nodes")
                if c.relationships_created:
                    stats.append(f"+{c.relationships_created} rels")
                if c.constraints_added:
                    stats.append(f"+{c.constraints_added} constraints")
                print(f"  ({', '.join(stats) or 'ok'})  {elapsed:.1f}s")
            except Neo4jError as e:
                print(f"  ERROR: {e.message}")


def load_databases(driver, only: list[str], test_dir: Path) -> None:
    print("\n" + "=" * 60)
    print("### Loading data")
    print("=" * 60)

    for folder_name, db_name, _ in DATASETS:
        if only and db_name not in only:
            continue
        print(f"\n  [{db_name}]")
        t0 = time.time()
        load_one(driver, folder_name, db_name, test_dir)
        print(f"  Finished in {time.time() - t0:.1f}s")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--import-dir", required=True, help="Path to Neo4j's import directory")
    parser.add_argument(
        "--test-dir",
        default=None,
        help="Path to the directory containing dataset folders (default: ./artifacts/database/test)",
    )
    parser.add_argument("--uri", default="bolt://localhost:7687")
    parser.add_argument("--user", default="neo4j")
    parser.add_argument("--password", default=None)
    parser.add_argument("--only", nargs="+", metavar="DB", help="Process only these database names")
    parser.add_argument("--skip-copy", action="store_true", help="Skip Step CSV copy")
    parser.add_argument("--skip-create", action="store_true", help="Skip Step CREATE DATABASE")
    args = parser.parse_args()

    import_dir = Path(args.import_dir).expanduser().resolve()
    test_dir = (
        Path(args.test_dir).expanduser().resolve()
        if args.test_dir
        else _REPO / "artifacts" / "database" / "test"
    )
    if not args.skip_copy:
        if not import_dir.exists():
            sys.exit(f"ERROR: import directory does not exist: {import_dir}")
        # Users often pass the DBMS directory (which contains an `import/` subdir)
        # instead of the `import/` directory itself. Auto-detect and fix.
        if import_dir.name != "import":
            candidate = import_dir / "import"
            if candidate.is_dir():
                print(
                    f"NOTE: You passed {import_dir}, which contains an `import/` subdirectory.\n"
                    f"      Using Neo4j import dir: {candidate}"
                )
                import_dir = candidate

    password = args.password or getpass.getpass(f"Password for {args.user}@{args.uri}: ")
    only = args.only or []

    t_total = time.time()
    print(f"Neo4j import dir : {import_dir}")
    print(f"Bolt URI         : {args.uri}")
    print(f"User             : {args.user}")
    if only:
        print(f"Databases        : {', '.join(only)}")

    if not args.skip_copy:
        copy_csvs(import_dir, only, test_dir)

    driver = GraphDatabase.driver(args.uri, auth=(args.user, password))
    try:
        if not args.skip_create:
            create_databases(driver, only)
        load_databases(driver, only, test_dir)
    finally:
        driver.close()

    print(f"\n{'=' * 60}")
    print(f"All done in {time.time() - t_total:.1f}s")
