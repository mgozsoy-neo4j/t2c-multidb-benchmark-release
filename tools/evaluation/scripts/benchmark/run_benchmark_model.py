"""CLI: collect structured benchmark plans from a model API."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from t2c_multidb_evaluation.benchmark.collection import (
    RunSettings,
    collect_model_outputs,
)
from t2c_multidb_evaluation.benchmark.providers import (
    PROVIDER_ENDPOINTS,
    create_provider,
    provider_endpoint,
)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Collect provider responses and parsed output.jsonl plans. "
            "This command does not execute benchmark evaluation."
        )
    )
    parser.add_argument(
        "--provider",
        choices=sorted(PROVIDER_ENDPOINTS),
        default="ollama",
    )
    parser.add_argument("--model", required=True, help="exact provider model identifier")
    parser.add_argument(
        "--prompt-dir",
        type=Path,
        required=True,
        help=(
            "prepared prompt-run directory containing requests.jsonl and "
            "prompt_config.json"
        ),
    )
    parser.add_argument("--output-root", type=Path, default=None)
    parser.add_argument("--run-id", default=None)
    parser.add_argument(
        "--endpoint",
        default=None,
        help="override the selected provider's default API endpoint",
    )
    parser.add_argument(
        "--structured-output",
        choices=["schema", "json", "prompt"],
        default="schema",
    )
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument(
        "--no-temperature",
        action="store_true",
        help="omit temperature for models that require their API default",
    )
    parser.add_argument("--top-p", type=float, default=None)
    parser.add_argument(
        "--reasoning-effort",
        choices=["minimal", "low", "medium", "high"],
        default="minimal",
        help="OpenAI reasoning effort",
    )
    parser.add_argument(
        "--no-reasoning-effort",
        action="store_true",
        help="omit OpenAI reasoning parameters",
    )
    parser.add_argument(
        "--ollama-think",
        choices=["true", "false"],
        default=None,
        help=(
            "set Ollama /api/chat think mode for models with thinking support; "
            "omit to use the model default"
        ),
    )
    parser.add_argument("--max-output-tokens", type=int, default=4096)
    parser.add_argument("--num-context", type=int, default=16384)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--no-seed", action="store_true")
    parser.add_argument("--timeout-seconds", type=float, default=300.0)
    parser.add_argument("--retries", type=int, default=3)
    parser.add_argument("--retry-backoff-seconds", type=float, default=2.0)
    parser.add_argument("--concurrency", type=int, default=1)
    parser.add_argument("--repetition", type=int, default=1)
    selection = parser.add_mutually_exclusive_group(required=True)
    selection.add_argument("--limit", type=int, help="collect the first N examples")
    selection.add_argument(
        "--id",
        action="append",
        dest="instance_ids",
        help="collect one instance ID; repeat for multiple IDs",
    )
    selection.add_argument(
        "--all",
        action="store_true",
        help="explicitly collect all benchmark examples",
    )
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--retry-errors",
        action="store_true",
        help="with --resume, retry only records whose prior status was error",
    )
    return parser


def main(argv: list[str] | None = None) -> None:
    parser = _parser()
    args = parser.parse_args(argv)
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be at least 1")
    if args.retry_errors and not args.resume:
        parser.error("--retry-errors requires --resume")
    if args.max_output_tokens < 1 or args.num_context < 1:
        parser.error("token and context limits must be positive")
    if args.timeout_seconds <= 0:
        parser.error("--timeout-seconds must be positive")
    if args.concurrency < 1:
        parser.error("--concurrency must be at least 1")
    if args.retries < 0:
        parser.error("--retries cannot be negative")

    settings = RunSettings(
        provider=args.provider,
        model=args.model,
        endpoint=args.endpoint or provider_endpoint(args.provider),
        google_project=None,
        google_location=None,
        structured_output=args.structured_output,
        temperature=None if args.no_temperature else args.temperature,
        top_p=args.top_p,
        reasoning_effort=(
            None if args.no_reasoning_effort else args.reasoning_effort
        ),
        ollama_think=(
            None if args.ollama_think is None else args.ollama_think == "true"
        ),
        max_output_tokens=args.max_output_tokens,
        num_context=args.num_context,
        seed=None if args.no_seed else args.seed,
        timeout_seconds=args.timeout_seconds,
        retries=args.retries,
        retry_backoff_seconds=args.retry_backoff_seconds,
        concurrency=args.concurrency,
        repetition=args.repetition,
    )
    try:
        provider = create_provider(settings)
    except (RuntimeError, ValueError) as exc:
        parser.error(str(exc))

    def report_progress(
        completed: int,
        total: int,
        record: dict[str, object] | None,
    ) -> None:
        if record is None:
            action = "Resuming" if completed else "Starting"
            print(f"{action} collection: {completed}/{total} complete", flush=True)
            return
        status = record.get("status", "unknown")
        instance_id = record.get("instance_id", "unknown")
        attempts = record.get("attempts", 0)
        print(
            f"Completed {completed}/{total}: {instance_id} "
            f"[{status}, attempts={attempts}]",
            flush=True,
        )

    summary = collect_model_outputs(
        args.prompt_dir,
        settings,
        selected_ids=args.instance_ids,
        limit=None if args.all else args.limit,
        run_id=args.run_id,
        output_root=args.output_root,
        resume=args.resume,
        retry_errors=args.retry_errors,
        provider=provider,
        progress_callback=report_progress,
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main(sys.argv[1:])
