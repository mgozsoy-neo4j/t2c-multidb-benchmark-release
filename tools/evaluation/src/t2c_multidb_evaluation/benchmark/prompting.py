"""Render provider-neutral prompts for the benchmark's foundation-model baseline."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

JsonObject = dict[str, Any]


def _load_prompt(path: Path) -> str:
    return path.read_text(encoding="utf-8").rstrip()


def _load_jsonl(path: Path) -> list[JsonObject]:
    rows: list[JsonObject] = []
    with path.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            value = json.loads(line)
            if not isinstance(value, dict):
                raise TypeError(f"{path}:{line_number}: expected an object")
            rows.append(value)
    return rows


def render_user_prompt(
    question: str,
    schemas: list[tuple[str, str]],
    *,
    user_prompt_template: str,
) -> str:
    """Render model-visible per-example input without internal metadata."""
    database_sections: list[str] = []
    for database_id, schema in schemas:
        database_sections.append(
            f'<database id="{database_id}">\n{schema.rstrip()}\n</database>'
        )
    return (
        user_prompt_template.replace("{{QUESTION}}", question)
        .replace("{{CANDIDATE_DATABASES}}", "\n\n".join(database_sections))
        + "\n"
    )


def render_requests(
    release_dir: Path,
    output_path: Path,
    *,
    overwrite: bool = False,
) -> JsonObject:
    """Write deterministic request records while keeping instance IDs out of messages."""
    release_dir = release_dir.resolve()
    output_path = output_path.resolve()
    config_path = output_path.with_name("prompt_config.json")
    public_path = release_dir / "public/examples.jsonl"
    system_prompt_path = release_dir / "prompts/system.txt"
    user_prompt_path = release_dir / "prompts/user.txt"
    prompt_schema_dir = release_dir / "schemas/prompt"
    response_schema_path = release_dir / "contracts/model-output.schema.json"
    canonical_schema_path = release_dir / "contracts/submission.schema.json"
    if not system_prompt_path.is_file():
        raise ValueError(f"missing system prompt: {system_prompt_path}")
    if not user_prompt_path.is_file():
        raise ValueError(f"missing user prompt template: {user_prompt_path}")
    if not response_schema_path.is_file():
        raise ValueError(f"missing model output schema: {response_schema_path}")
    if not canonical_schema_path.is_file():
        raise ValueError(f"missing canonical output schema: {canonical_schema_path}")
    system_prompt = _load_prompt(system_prompt_path)
    user_prompt_template = _load_prompt(user_prompt_path)
    response_schema = json.loads(response_schema_path.read_text(encoding="utf-8"))
    canonical_schema = json.loads(canonical_schema_path.read_text(encoding="utf-8"))
    if not isinstance(response_schema, dict):
        raise TypeError(f"{response_schema_path}: expected an object")
    if not isinstance(canonical_schema, dict):
        raise TypeError(f"{canonical_schema_path}: expected an object")
    rows = _load_jsonl(public_path)

    records: list[JsonObject] = []
    for row in rows:
        instance_id = str(row.get("instance_id") or "")
        question = str(row.get("question") or "")
        candidate_ids = [str(value) for value in row.get("candidate_schema_ids") or []]
        if not instance_id or not question or len(candidate_ids) < 2:
            raise ValueError(f"invalid public benchmark row: {instance_id!r}")
        schemas: list[tuple[str, str]] = []
        for database_id in candidate_ids:
            schema_path = prompt_schema_dir / f"{database_id}.txt"
            if not schema_path.is_file():
                raise ValueError(f"missing prompt schema: {schema_path}")
            schemas.append((database_id, schema_path.read_text(encoding="utf-8")))
        records.append(
            {
                "instance_id": instance_id,
                "user_message": {
                    "role": "user",
                    "content": render_user_prompt(
                        question,
                        schemas,
                        user_prompt_template=user_prompt_template,
                    ),
                },
            }
        )

    existing = [path for path in (output_path, config_path) if path.exists()]
    if existing and not overwrite:
        raise ValueError(
            "output already exists: " + ", ".join(str(path) for path in existing)
        )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    config_path.write_text(
        json.dumps(
            {
                "format": 1,
                "request_count": len(records),
                "system_message": {
                    "role": "system",
                    "content": system_prompt,
                },
                "response_format": {
                    "type": "json_schema",
                    "name": "multidb_text2cypher_plan",
                    "strict": True,
                    "schema": response_schema,
                },
                "canonical_output_schema": canonical_schema,
            },
            indent=2,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    output_path.write_text(
        "".join(
            json.dumps(record, ensure_ascii=False) + "\n"
            for record in records
        ),
        encoding="utf-8",
    )
    return {
        "requests": len(records),
        "output": str(output_path),
        "prompt_config": str(config_path),
    }
