# Repartition Tools

This subproject contains the source-graph repartitioning workflow for the
benchmark release.

## What It Does

`tools/repartition` supports user-defined repartitioning from source-graph
inputs and optional workload/question corpora. It produces partition plans and
related derived outputs that can later be materialized into Neo4j by
`tools/materialize-partitions`.

## Install

```bash
cd tools/repartition
uv sync
```

## Run

```bash
uv run scripts/database/repartition_from_config.py path/to/config.json
```
