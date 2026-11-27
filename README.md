# T2C MultiDB Benchmark Release

This folder is a standalone public benchmark release for multi-database
Text2Cypher.

The repository is organized around top-level release artifacts plus three
independent tool subprojects, so users can install only the workflow they need.

## What this release provides

### Release artifacts

- `artifacts/benchmark/`: public benchmark examples, gold plans, prompt files,
  prompt-facing schemas, structured schemas, and contracts
- `artifacts/database/`: database manifests, partition dumps, and example
  configuration files
- `docs/`: setup notes, provenance, and reproducibility guidance

### Tool subprojects

- `tools/evaluation/`: prompt rendering, model-output collection, offline
  scoring, and optional execution-based evaluation
- `tools/materialize-partitions/`: Neo4j setup and partition materialization
  workflows
- `tools/repartition/`: optional user-defined repartitioning from source-graph
  inputs
- `tools/common/`: shared support package used by the tool subprojects

## Important Notes

- `artifacts/benchmark/schemas/prompt/` is the authoritative schema representation for
  benchmark use
- `artifacts/benchmark/schemas/structured/` is included for machine-readable workflows
  such as partitioning and repartitioning
- source-data setup and benchmark partition/shard setup are separate workflows

## Repository layout

This repository has two main groups of content:

1. Release artifacts at the top level:
   - `artifacts/benchmark/`: public benchmark artifacts, prompts, schemas, and contracts
   - `artifacts/database/`: database manifest, partition dumps, and example configs
   - `docs/`: setup, provenance, and reproducibility notes
2. Independent tool subprojects under `tools/`:
   - `tools/evaluation/`: prompt rendering, model collection, and benchmark
     evaluation
   - `tools/materialize-partitions/`: Neo4j setup and partition materialization
   - `tools/repartition/`: optional user-defined repartitioning from source
     graphs
   - `tools/common/`: shared support modules used by more than one tool

The release artifacts are the main deliverable. Each end-user tool folder is an
independent `uv` project with its own `pyproject.toml`, lockfile, scripts, and
code. `tools/common/` is a small shared dependency for the
tool subprojects.

## Which tool to install

### Evaluation only

```bash
cd tools/evaluation
uv sync
```

Optional extras:

- text metrics: `uv sync --extra evaluation`
- Neo4j-backed execution workflows: `uv sync --extra neo4j`
- OpenAI model access: `uv sync --extra openai`

### Neo4j materialization only

```bash
cd tools/materialize-partitions
uv sync
```

### Repartitioning only

```bash
cd tools/repartition
uv sync
```

## Main entrypoints

### Evaluation

- `tools/evaluation/scripts/benchmark/render_benchmark_prompts.py`
- `tools/evaluation/scripts/benchmark/run_benchmark_model.py`
- `tools/evaluation/scripts/evaluation/evaluate_benchmark_submission.py`
- `tools/evaluation/scripts/evaluation/collect_benchmark_execution_gold_releaseversion.py`

### Materialization

- `tools/materialize-partitions/scripts/database/materialize_partitions.py`
- `tools/materialize-partitions/scripts/database/setup_neo4j.py`
- `tools/materialize-partitions/scripts/database/export_local_text2gql_to_eval_json.py`

### Repartitioning

- `tools/repartition/scripts/database/repartition_from_config.py`

