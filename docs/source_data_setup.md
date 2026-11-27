# Source Data Setup

This document covers the source-graph side of the benchmark setup.

The benchmark release does not bundle the original source-data tree. Instead,
it includes the scripts needed to load the source graphs into Neo4j after you
obtain the upstream data yourself.

## Included scripts

The source-data workflow uses these scripts under
`tools/materialize-partitions/scripts/database/`:

- `setup_neo4j.py`
- `export_local_text2gql_to_eval_json.py`

## Typical workflow

1. Obtain the original source data from its upstream source.
2. Point the loader at the source-data directory.
3. Load the six source graphs into Neo4j with
   `tools/materialize-partitions/scripts/database/setup_neo4j.py`.
4. If needed, export or flatten question data with
   `tools/materialize-partitions/scripts/database/export_local_text2gql_to_eval_json.py`.

After this step, your local Neo4j setup should contain the six source graph
databases. This is separate from the benchmark partition and shard databases
described in `benchmark_partition_setup.md`.

## Source references

The six source graphs come from the Text2GQL / TuGraph side of the pipeline.

- Text2GQL-Bench: `Text2GQL-Bench: A Text to Graph Query Language Benchmark`
- Public paper reference: <https://arxiv.org/abs/2602.11745>

The benchmark also uses hosted Neo4j Labs demo databases for part of the G3
cross-database benchmark:

- Demo server: <https://demo.neo4jlabs.com/>
- Hosted URI used in manifests: `neo4j+s://demo.neo4jlabs.com`
- Related public dataset reference:
  <https://huggingface.co/datasets/neo4j/text2cypher-2024v1>
