# Benchmark

This directory contains the benchmark-facing release artifacts.

## Main files and directories

- `public/examples.jsonl`: the public benchmark instances exposed to users
- `gold/examples.jsonl`: the canonical gold plans in submission format
- `prompts/system.txt`: fixed system instructions
- `prompts/user.txt`: user-message template used to construct requests
- `schemas/prompt/`: authoritative model-facing schemas for benchmark use
- `schemas/structured/`: structured schema JSON used for partitioning,
  repartitioning, and other programmatic schema workflows
- `contracts/`: JSON Schemas for public examples, model outputs, and
  submissions

## Typical user workflow

1. Read `public/examples.jsonl` to obtain the benchmark questions and candidate
   schema IDs.
2. Build requests from the prompt files plus the relevant entries in
   `schemas/prompt/`.
3. Produce predictions in the submission format defined by `contracts/`.
4. Compare predictions against `gold/examples.jsonl` with the evaluator.
5. If execution-result comparison is needed, generate or provide
   `gold/execution_results.jsonl.gz`, then evaluate against that benchmark copy.
6. If repartitioning or schema-programmatic workflows are needed, use
   `schemas/structured/` rather than the prompt-facing text schemas.

## Notes

- `schemas/prompt/` is the authoritative schema representation for benchmark use
- `schemas/structured/` is included for machine-readable schema workflows such
  as partitioning and repartitioning
