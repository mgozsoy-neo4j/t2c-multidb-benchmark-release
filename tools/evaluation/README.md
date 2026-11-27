# Evaluation Tools

This subproject contains the benchmark prompting, model-output collection, and
evaluation workflows for the multi-database Text2Cypher benchmark release.

## What It Does

`tools/evaluation` supports:

- rendering prompt requests from `artifacts/benchmark/`
- collecting model outputs with Ollama or OpenAI
- disconnected scoring of submissions (CLI mode `offline`) against shipped or generated execution gold
- full execution-based evaluation against Neo4j when execution gold is available
- generation or regeneration of `gold/execution_results.jsonl.gz`

## Install

Core evaluation and prompting:

```bash
cd tools/evaluation
uv sync
```

Add text metrics:

```bash
uv sync --extra evaluation
```

Add Neo4j-backed execution support:

```bash
uv sync --extra neo4j
```

Add OpenAI model support:

```bash
uv sync --extra openai
```

Some smaller OpenAI models can satisfy the JSON-output request but still fail
the benchmark's stricter canonical plan validation. If you see
`invalid_output`, inspect the run directory's `raw_responses.jsonl` and retry
with a stronger model.

## Run

Render benchmark prompts from the benchmark artifacts:

```bash
uv run scripts/benchmark/render_benchmark_prompts.py --output runs/prompts/requests.jsonl
```

Evaluate a submission in disconnected mode (`--mode offline`):

```bash
uv run scripts/evaluation/evaluate_benchmark_submission.py path/to/submission.jsonl
```
