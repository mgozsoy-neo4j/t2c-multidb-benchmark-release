# Benchmark Partition Setup

This document covers the benchmark-database side of the setup.

Benchmark database identifiers such as `Financial_Payment_db_3` map to runtime
Neo4j databases through `artifacts/database/manifest.json`.

## What this setup covers

The benchmark uses:

- partition and shard databases derived from the source graphs
- a small number of hosted Neo4j Labs demo databases

This setup is separate from the source-data loading workflow described in
`source_data_setup.md`.

## Two supported paths

You can use the benchmark databases in one of two ways:

1. restore or otherwise access the released benchmark partition assets
2. generate new partition plans from the source graphs and materialize them

In both cases, use `artifacts/database/manifest.json` to map benchmark
`database_id` values to the Neo4j databases used at runtime.

## Using released partition assets

The `artifacts/database/partitions/` directory is reserved for benchmark
partition and shard dumps. These assets correspond to benchmark databases, not
the six full source graphs.

## Generating new partitions

To create new partition plans from source-graph data, use:

- `tools/repartition/scripts/database/repartition_from_config.py`
- `artifacts/database/examples/repartition_louvain.example.json`

This workflow uses the structured benchmark schemas under
`artifacts/benchmark/schemas/structured/` together with source-graph data and,
optionally, workload inputs.

A typical sequence is:

1. prepare the source-graph inputs in the expected JSON form
2. run `tools/repartition/scripts/database/repartition_from_config.py <config.json>`
3. inspect the generated `partition_plan.*.json` files
4. materialize the plans into Neo4j with
   `tools/materialize-partitions/scripts/database/materialize_partitions.py`
5. generate or evaluate benchmark outputs on top of those partitions

## Hosted demo databases

Neo4j Labs demo databases are accessed as hosted services rather than local
dumps.

If you need full execution comparison, generate execution gold after the
database setup is complete.
