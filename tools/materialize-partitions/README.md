# Materialize Tools

This subproject contains the Neo4j-specific database setup and partition
materialization workflow for the benchmark release.

## What It Does

`tools/materialize-partitions` supports:

- loading the six source Text2GQL databases into Neo4j
- exporting local Text2GQL trees into eval-style JSON
- materializing partition plans into shard databases

## Install

```bash
cd tools/materialize-partitions
uv sync
```

## Run

Materialize the canonical partition plans:

```bash
uv run scripts/database/materialize_partitions.py --dry-run
```

Load the source Text2GQL databases into Neo4j:

```bash
uv run scripts/database/setup_neo4j.py --help
```
