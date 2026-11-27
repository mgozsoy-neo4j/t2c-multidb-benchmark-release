"""JSON loaders/writers for single-db, layout, and enriched datasets."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Literal

from t2c_multidb_common.data_types import (
    PartitionLayout,
    MultiDbShard,
    OutputMultiDbSample,
    Schema,
    InputSingleDbDataset,
    InputSingleDbRow,
    InputSingleDbSample,
    SynonymGroup,
)


def input_json_format(path: Path | str) -> Literal["array", "object"]:
    """Whether the dataset file is a top-level JSON array or ``{examples: [...]}``."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if isinstance(data, list):
        return "array"
    if isinstance(data, dict):
        return "object"
    raise ValueError("top-level JSON must be an array or object")


def load_single_db_dataset(path: Path | str) -> InputSingleDbDataset:
    """Load JSON file (array of rows, or ``{"examples": [...], "meta": {...}}``)."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if isinstance(data, list):
        return InputSingleDbDataset(
            samples=[InputSingleDbSample(row=InputSingleDbRow.model_validate(r)) for r in data]
        )
    if isinstance(data, dict):
        rows = data.get("examples")
        if not isinstance(rows, list):
            raise ValueError("dataset object must have 'examples' (list)")
        meta = data.get("meta") or {}
        if not isinstance(meta, dict):
            raise ValueError("'meta' must be an object if present")
        return InputSingleDbDataset(
            samples=[InputSingleDbSample(row=InputSingleDbRow.model_validate(r)) for r in rows],
            meta=dict(meta),
        )
    raise ValueError("top-level JSON must be an array or object")


def derive_dataset_schema(dataset: InputSingleDbDataset, schema_key: str = "schema") -> Schema:
    """Return the single canonical schema of a single-DB dataset.

    Each row must carry the **full** schema of its database under ``schema_key``
    (or the dataset must declare it once at ``dataset.meta[schema_key]``). All
    per-row declarations must agree; differing schemas raise ``ValueError`` —
    that typically means the input mixes multiple databases, in which case the
    caller should group rows by ``database`` before calling this.
    """
    canonical: Schema | None = None

    raw_meta_schema = dataset.meta.get(schema_key)
    if raw_meta_schema is not None:
        canonical = Schema.model_validate(raw_meta_schema)

    for ex in dataset.samples:
        raw = ex.raw.get(schema_key)
        if raw is None:
            continue
        row_schema = Schema.model_validate(raw)
        if canonical is None:
            canonical = row_schema
        elif row_schema != canonical:
            raise ValueError(
                "rows declare differing schemas; if the input mixes multiple "
                "databases, set ``database_key`` in the run config to group them."
            )

    if canonical is None:
        raise ValueError(
            f"no schemas found under key {schema_key!r}; "
            "each example (or dataset.meta) must carry a structured schema"
        )
    return canonical


def group_by_database(
    dataset: InputSingleDbDataset, database_key: str
) -> dict[str, InputSingleDbDataset]:
    """Split a dataset into one sub-dataset per distinct ``row[database_key]`` value.

    Every row must carry the key; rows missing it raise ``ValueError``. The
    parent ``dataset.meta`` is shared by reference into each sub-dataset.
    """
    groups: dict[str, list[InputSingleDbSample]] = {}
    for i, ex in enumerate(dataset.samples):
        db = ex.row.database_name(database_key) or ex.raw.get(database_key)
        if not isinstance(db, str) or not db:
            raise ValueError(
                f"row {i} is missing the database key {database_key!r}; either "
                f"set the value on every row or clear ``database_key`` in the config"
            )
        groups.setdefault(db, []).append(ex)
    return {
        name: InputSingleDbDataset(samples=examples, meta=dict(dataset.meta))
        for name, examples in groups.items()
    }


def load_synonym_groups(path: Path | str) -> SynonymGroup:
    """Load synonym groups from JSON: ``{"Budget": ["Budget", "Payment"], ...}``.

    Each value must include the canonical key itself and have at least 2 members.
    """
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(
            'synonym_groups JSON must be an object mapping canonical -> members, '
            'e.g. {"Budget": ["Budget", "Payment"]}'
        )
    out: SynonymGroup = {}
    for canonical, members in data.items():
        if not isinstance(canonical, str):
            raise ValueError(f"canonical label must be a string: {canonical!r}")
        if not isinstance(members, list) or not all(isinstance(x, str) for x in members):
            raise ValueError(f"members must be a list of strings: {members!r}")
        if canonical not in members:
            raise ValueError(
                f"synonym group {canonical!r} must include itself in its members: {members!r}"
            )
        if len(members) < 2:
            raise ValueError(f"synonym group {canonical!r} must have at least 2 members")
        out[canonical] = list(members)
    return out


def merge_synonym_groups(
    schema: Schema,
    extra: SynonymGroup,
) -> Schema:
    """Return a copy of ``schema`` with ``extra`` synonym groups merged in.

    **Collision policy:** on a canonical-label key collision between ``extra``
    and ``schema.synonym_groups``, the **schema's existing entry wins** and the
    one in ``extra`` is dropped (the schema's inline declaration is authoritative;
    a separate synonyms file can only *add* groups, not override them).

    Goes through ``Schema(...)`` (not ``model_copy``) so the model's validators
    re-run — catches a member added by ``extra`` that overlaps an existing
    group or references an undeclared label.
    """
    if not extra:
        return schema
    # Order matters: ``schema.synonym_groups`` is unpacked LAST so its entries
    # overwrite any colliding canonical keys from ``extra``.
    merged = {**extra, **schema.synonym_groups}
    return Schema(
        node_labels=schema.node_labels,
        relationships=schema.relationships,
        synonym_groups=merged,
    )


def _parse_partition_plan_body(
    data: dict[str, Any],
) -> tuple[Schema, list[MultiDbShard], dict[str, Any], dict[str, Schema] | None]:
    if "schema" not in data:
        raise ValueError("partition plan JSON requires 'schema'")
    schema = Schema.model_validate(data["schema"])
    meta = data.get("meta") or {}
    if not isinstance(meta, dict):
        raise ValueError("'meta' must be an object if present")

    raw_partitions = data.get("partitions")
    if raw_partitions is not None:
        if not isinstance(raw_partitions, dict) or not raw_partitions:
            raise ValueError("'partitions' must be a non-empty object")
        shards: list[MultiDbShard] = []
        rendered: dict[str, Schema] = {}
        for shard_id, part in raw_partitions.items():
            if not isinstance(part, dict):
                raise ValueError(f"partition {shard_id!r} must be an object")
            members = part.get("member_nodes", [])
            if not isinstance(members, list):
                raise ValueError(f"partition {shard_id!r}: 'member_nodes' must be a list")
            shards.append(
                MultiDbShard(
                    shard_id=str(shard_id),
                    member_nodes=frozenset(str(x) for x in members),
                )
            )
            raw_schema = part.get("schema")
            if raw_schema is None:
                raise ValueError(f"partition {shard_id!r}: missing 'schema'")
            rendered[str(shard_id)] = Schema.model_validate(raw_schema)
        return schema, shards, dict(meta), rendered

    # Legacy: pre-prune ``shards`` + ``database_schemas`` (kept for old output files).
    if "shards" not in data:
        raise ValueError(
            "partition plan JSON requires 'partitions' or legacy 'shards' + 'database_schemas'"
        )
    shards = [
        MultiDbShard(
            shard_id=str(shard_data["shard_id"]),
            member_nodes=frozenset(str(x) for x in shard_data.get("member_nodes", [])),
        )
        for shard_data in data["shards"]
    ]
    rendered = None
    raw_schemas = data.get("database_schemas")
    if raw_schemas is not None:
        if not isinstance(raw_schemas, dict):
            raise ValueError("'database_schemas' must be an object mapping shard_id -> schema")
        rendered = {str(sid): Schema.model_validate(sch) for sid, sch in raw_schemas.items()}
        shard_by_id = {s.shard_id: s for s in shards}
        shards = [
            shard_by_id[sid]
            for sid in rendered
            if sid in shard_by_id
        ]
    return schema, shards, dict(meta), rendered


def layout_plan_payload(
    layout: PartitionLayout,
    database_schemas: dict[str, Schema] | None = None,
) -> dict[str, Any]:
    """Serializable partition plan: one entry per surviving partition DB."""
    if not database_schemas:
        raise ValueError("partition plan requires rendered database_schemas")
    member_by_shard = {s.shard_id: s.member_nodes for s in layout.shards}
    partitions: dict[str, Any] = {}
    for shard_id, sch in database_schemas.items():
        members = member_by_shard.get(shard_id)
        if members is None:
            raise ValueError(f"no shard assignment for rendered partition {shard_id!r}")
        partitions[shard_id] = {
            "member_nodes": sorted(members),
            "schema": sch.model_dump(mode="json"),
        }
    return {
        "meta": layout.meta,
        "schema": layout.overall_graph_schema.model_dump(mode="json"),
        "partitions": partitions,
    }


def write_partition_plan(
    path: Path | str,
    layout: PartitionLayout,
    *,
    database_schemas: dict[str, Schema] | None = None,
) -> None:
    """Write schema + shard plan for preparing physical split databases (no input rows)."""
    Path(path).write_text(
        json.dumps(
            layout_plan_payload(layout, database_schemas),
            indent=2,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )


def partition_plan_path(output_dir: Path | str, database_name: str | None = None) -> Path:
    """Per-database plan at the output root: ``partition_plan.json`` or ``partition_plan.<db>.json``."""
    out = Path(output_dir)
    if not database_name:
        return out / "partition_plan.json"
    safe = database_name.replace("/", "_").replace("\\", "_")
    return out / f"partition_plan.{safe}.json"


def input_is_json_array(path: Path | str) -> bool:
    """True when the top-level JSON is an array (e.g. text2gql export)."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return isinstance(data, list)


def load_partition_plan(path: Path | str) -> tuple[PartitionLayout, dict[str, Schema] | None]:
    """Load a partition plan (no examples). Returns ``(layout, database_schemas)``."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("partition plan JSON must be an object")
    schema, shards, meta, rendered = _parse_partition_plan_body(data)
    overlapping_shards = bool(meta.get("overlapping_shards", False))
    layout = PartitionLayout(
        shards=shards,
        samples=[],
        schema=schema,
        overlapping_shards=overlapping_shards,
        meta=meta,
    )
    return layout, rendered


def write_enriched_dataset(
    path: Path | str,
    rows: list[dict[str, Any]],
    *,
    meta: dict[str, Any] | None = None,
    as_array: bool = False,
) -> None:
    """Write the enrich-step dataset (partition routing + per-DB schemas, no monolithic schema).

    When ``as_array`` is true, writes a top-level JSON array (same shape as many
    text2gql exports). Otherwise writes ``{"meta": ..., "examples": [...]}``.
    """
    if as_array:
        body: Any = rows
    else:
        body = {"meta": dict(meta or {}), "examples": rows}
    Path(path).write_text(
        json.dumps(body, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def load_enriched_dataset(path: Path | str) -> InputSingleDbDataset:
    return load_single_db_dataset(path)


def pruned_dataset_path(path: Path | str) -> Path:
    """``multidb_dataset.json`` → ``multidb_dataset_pruned.json``."""
    p = Path(path)
    return p.with_name(f"{p.stem}_pruned{p.suffix}")


def filter_multi_partition_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Keep rows that need two or more target DBs (``len(target_dbs) > 1``)."""
    kept: list[dict[str, Any]] = []
    for row in rows:
        dbs = row.get("target_dbs")
        if dbs is None:
            dbs = row.get("partitions")  # legacy enriched rows
        if isinstance(dbs, list) and len(dbs) > 1:
            kept.append(row)
    return kept


def write_pruned_enriched_dataset(
    enriched_path: Path | str,
    rows: list[dict[str, Any]] | None = None,
    *,
    as_array: bool | None = None,
    validate_answerability: bool = True,
) -> tuple[Path, int, int]:
    """Write multi-partition-only rows to ``<name>_pruned.json``.

    When ``validate_answerability`` is true (default), rows with
    ``len(target_dbs) > 1`` are kept only if every Cypher ``MATCH`` edge is
    present in at least one attached ``database_schemas`` entry.

    Returns ``(pruned_path, kept, dropped)``. Loads from ``enriched_path`` when
    ``rows`` is omitted.
    """
    path = Path(enriched_path)
    if rows is None:
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, list):
            rows = data
            file_as_array = True
        elif isinstance(data, dict):
            raw = data.get("examples")
            if not isinstance(raw, list):
                raise ValueError("enriched dataset object must have 'examples' (list)")
            rows = raw
            file_as_array = False
        else:
            raise ValueError("enriched dataset must be a JSON array or object")
        if as_array is None:
            as_array = file_as_array
    if as_array is None:
        as_array = False

    if validate_answerability:
        from t2c_multidb_common.enrich.answerability import (
            filter_answerable_multi_partition_rows,
        )

        pruned = filter_answerable_multi_partition_rows(rows)
    else:
        pruned = filter_multi_partition_rows(rows)
    out = pruned_dataset_path(path)
    write_enriched_dataset(out, pruned, as_array=as_array)
    return out, len(pruned), len(rows) - len(pruned)


def write_partitioned_input(
    path: Path | str,
    rows: list[dict[str, Any]],
    *,
    meta: dict[str, Any] | None = None,
) -> None:
    """Deprecated alias for :func:`write_enriched_dataset`."""
    write_enriched_dataset(path, rows, meta=meta)


def load_partitioned_input(path: Path | str) -> InputSingleDbDataset:
    return load_enriched_dataset(path)


def write_partition_intermediate(path: Path | str, layout: PartitionLayout) -> None:
    """Deprecated alias: writes ``partition_plan.json`` shape only (no examples)."""
    write_partition_plan(path, layout)


def load_partition_intermediate(
    path: Path | str,
    *,
    examples_path: Path | str | None = None,
) -> PartitionLayout:
    """Load a partition hand-off.

    Accepts:
    - ``partition_plan.json`` (no ``examples``) + optional ``partitioned_input.json`` or
      legacy ``partition_intermediate.json`` that still embeds ``examples``.
    """
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("partition JSON must be an object")

    if "examples" in data:
        schema, shards, meta, rendered = _parse_partition_plan_body(data)
        examples = [InputSingleDbSample(row=InputSingleDbRow.model_validate(r)) for r in data["examples"]]
        overlapping_shards = bool(meta.get("overlapping_shards", False))
        layout = PartitionLayout(
            shards=shards,
            samples=examples,
            schema=schema,
            overlapping_shards=overlapping_shards,
            meta=meta,
        )
        if rendered:
            layout.meta["database_schemas"] = {
                sid: sch.model_dump(mode="json") for sid, sch in rendered.items()
            }
        return layout

    layout, rendered = load_partition_plan(path)
    if rendered:
        layout.meta["database_schemas"] = {
            sid: sch.model_dump(mode="json") for sid, sch in rendered.items()
        }
    if examples_path is not None:
        layout.samples = load_partitioned_input(examples_path).samples
    return layout


def write_train_dataset(
    path: Path | str,
    examples: list[OutputMultiDbSample],
    *,
    meta: dict[str, Any] | None = None,
) -> None:
    payload = {
        "meta": dict(meta or {}),
        "examples": [ex.model_dump(mode="json") for ex in examples],
    }
    Path(path).write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


