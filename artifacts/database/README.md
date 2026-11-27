# Database

This directory contains the database-side resources needed to use the benchmark.

## Current contents

- `manifest.json`: benchmark database manifest, including schema mapping and dump metadata
- `examples/configs/`: example Neo4j configuration files used by the database scripts
- `partitions/`: benchmark partition/shard dumps only

## Two separate setup stories

There are two database-related workflows:

1. source-data setup: obtain the original source data and load the source graphs
   into Neo4j
2. benchmark partition setup: access or regenerate the benchmark shard/partition
   databases referenced by the benchmark

See:

- `../../docs/source_data_setup.md`
- `../../docs/benchmark_partition_setup.md`

## Important policy

- the original TuGraph data is not bundled here
