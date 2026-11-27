# Quickstart Workflows

This document gives short end-to-end workflows for the main public use cases of
this repository.

All commands below assume you start at the repository root.

## 1. Repartition Source Graphs

Use this workflow when you want to create new partition plans from source-graph
inputs.

1. Copy the example config:

   ```bash
   cp artifacts/database/examples/repartition_louvain.example.json /tmp/repartition.json
   ```

2. Edit `/tmp/repartition.json` and set at least:
   - `input`
   - `output_dir`
   - `strategy.weights_from`

3. Run the repartition tool:

   ```bash
   cd tools/repartition
   uv sync
   uv run scripts/database/repartition_from_config.py /tmp/repartition.json
   ```

This writes partition-plan outputs to the `output_dir` you chose in the config.

## 2. Materialize Partitions Into Neo4j

Use this workflow when you want to create shard databases in Neo4j from an
existing partition-plan directory.

Start with a dry run:

```bash
cd tools/materialize-partitions
uv sync
uv run scripts/database/materialize_partitions.py \
  --grid-dir /path/to/partition-output \
  --source-uri bolt://localhost:7687 \
  --partition-uri bolt://localhost:7697 \
  --source-user neo4j \
  --partition-user neo4j \
  --dry-run
```

If you want a real materialization run without colliding with existing database
names, add a suffix:

```bash
uv run scripts/database/materialize_partitions.py \
  --grid-dir /path/to/partition-output \
  --source-uri bolt://localhost:7687 \
  --partition-uri bolt://localhost:7697 \
  --source-user neo4j \
  --partition-user neo4j \
  --db-name-suffix=-test
```

## 3. Render Prompts And Generate Outputs

Use this workflow when you want to prepare benchmark requests and collect model
outputs.

Render prompts:

```bash
cd tools/evaluation
uv sync --extra evaluation --extra openai
uv run scripts/benchmark/render_benchmark_prompts.py \
  --output ../../runs/prompts/requests.jsonl \
  --overwrite
```

Run a small collection example:

```bash
uv run scripts/benchmark/run_benchmark_model.py \
  --provider openai \
  --model gpt-5-mini \
  --prompt-dir ../../runs/prompts \
  --output-root ../../runs/model-runs \
  --run-id gpt-5-mini-smoke \
  --limit 3 \
  --no-temperature \
  --max-output-tokens 8192
```

You can replace the provider and model with your own environment and access
method.

Note: the historical paper run settings omitted temperature for all
OpenAI models. `gpt-5`, `gpt-5-mini`, and `gpt-5-nano` used
`--reasoning-effort minimal`, while `gpt-5.4-mini` and `gpt-4o-mini` omitted
reasoning effort entirely. If you see `invalid_output`, inspect
`raw_responses.jsonl` and compare your model/parameter combination against the
saved run metadata.

## 4. Evaluate Outputs

Disconnected evaluation (CLI mode `offline`):

```bash
cd tools/evaluation
uv run scripts/evaluation/evaluate_benchmark_submission.py \
  ../../runs/model-runs/gpt-5-mini-smoke \
  --mode offline \
  --report ../../runs/reports/gpt-5-mini-offline.json
```

Execution-backed evaluation against Neo4j:

Start the Neo4j Desktop DBMS that hosts the benchmark source graph and the
DBMS that hosts the partition databases before running the commands below. If
your setup keeps both on the same DBMS, starting that single DBMS is enough.

```bash
cd tools/evaluation
uv sync --extra evaluation --extra openai --extra neo4j
cp ../../artifacts/database/examples/configs/neo4j_dual_instance.example.json /tmp/neo4j_dual.json
```

Edit `/tmp/neo4j_dual.json` to match your Neo4j setup.

If your checkout does not already include `artifacts/benchmark/gold/execution_results.jsonl.gz`,
generate execution gold before running full evaluation.

### Generate Execution Gold

Use this workflow only after database setup is complete.

Create a temporary benchmark copy so generated execution gold does not modify the
shipped benchmark artifact tree:

```bash
rm -rf runs/releasecheck/benchmark_with_execution_gold
mkdir -p runs/releasecheck
cp -R artifacts/benchmark runs/releasecheck/benchmark_with_execution_gold
```

Then generate execution gold into that copy:

```bash
cd tools/evaluation
uv run scripts/evaluation/collect_benchmark_execution_gold_releaseversion.py \
  --benchmark-dir ../../runs/releasecheck/benchmark_with_execution_gold \
  --neo4j-config /tmp/neo4j_dual.json \
  --output ../../runs/releasecheck/benchmark_with_execution_gold/gold/execution_results.jsonl.gz \
  --limit 3 \
  --no-resume
```

After execution gold is available, evaluate against that generated benchmark copy.
For disconnected mode:

```bash
uv run scripts/evaluation/evaluate_benchmark_submission.py \
  ../../runs/model-runs/gpt-5-mini-smoke \
  --release-dir ../../runs/releasecheck/benchmark_with_execution_gold \
  --mode offline \
  --report ../../runs/reports/gpt-5-mini-offline-from-generated-gold.json
```

For live full evaluation:

```bash
uv run scripts/evaluation/evaluate_benchmark_submission.py \
  ../../runs/model-runs/gpt-5-mini-smoke \
  --release-dir ../../runs/releasecheck/benchmark_with_execution_gold \
  --mode full \
  --neo4j-config /tmp/neo4j_dual.json \
  --report ../../runs/reports/gpt-5-mini-full-from-generated-gold.json \
  --limit 3 \
  --skip-oracle-merge \
  --overwrite-cache
```

## Notes

- Use fresh output directories when testing commands.
- Use `--dry-run` before real partition materialization.
- Avoid `setup_neo4j.py` unless you intentionally want to load or reload the
  source graph databases into Neo4j.
