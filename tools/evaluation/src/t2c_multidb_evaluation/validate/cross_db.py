"""Validate cross–source-domain rows (Group 3; no monolithic Cypher oracle)."""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from t2c_multidb_evaluation.validate.cypher_cartesian import disconnected_match_cartesian
from t2c_multidb_evaluation.validate.cypher_property_types import diagnose_filter_type_mismatch
from t2c_multidb_evaluation.validate.cross_db_question import validate_cross_db_question
from t2c_multidb_common.validate.supervision_fingerprint import question_dedup_set
from t2c_multidb_common.validate.cross_db_schema import validate_row_sub_cyphers_schema
from t2c_multidb_common.validate.sub_cypher_projection import validate_row_sub_cypher_projection
from t2c_multidb_common.validate.merge import merge_decomposed_results
from t2c_multidb_common.validate.names import resolve_neo4j_database
from t2c_multidb_evaluation.validate.propagate import (
    PROPAGATE_PLACEHOLDER,
    extract_lookup_keys,
    inject_propagate_keys,
    propagate_spec,
)
from t2c_multidb_common.validate.runner import CypherRunner

log = logging.getLogger(__name__)

JsonRecord = dict[str, Any]
_RETURN_ALIAS_RE = re.compile(r"\bAS\s+(`?)([A-Za-z_][\w]*)\1", re.IGNORECASE)


@dataclass(frozen=True)
class CrossDbValidationOutcome:
    valid: bool
    reason: str | None = None
    error: str | None = None
    merged_records: list[JsonRecord] | None = None
    sub_records: dict[str, list[JsonRecord]] | None = None
    executed_sub_cyphers: dict[str, str] | None = None
    propagate_lookup_key_count: int | None = None


def _return_aliases(cypher: str) -> set[str]:
    return {m.group(2) for m in _RETURN_ALIAS_RE.finditer(cypher)}


def _merge_keys_present(
    sub_cyphers: dict[str, str],
    merge_spec: dict[str, Any],
) -> str | None:
    merge_type = str(merge_spec.get("type") or "sequential_inner_join")
    if merge_type in ("concat", "propagate_filter"):
        return None
    keys = [str(k) for k in merge_spec.get("keys") or []]
    if not keys:
        return "missing_merge_keys"
    order = merge_spec.get("target_db_order") or list(sub_cyphers.keys())
    for alias in order:
        sub = sub_cyphers.get(str(alias))
        if not sub:
            return f"missing_sub_cypher:{alias}"
        aliases = _return_aliases(sub)
        missing = [k for k in keys if k not in aliases]
        if missing:
            return f"join_keys_missing_in_return:{alias}:{','.join(missing)}"
    return None


def _cartesian_explosion(
    sub_records: dict[str, list[JsonRecord]],
    merged: list[JsonRecord],
    *,
    factor: int = 2,
) -> bool:
    if len(sub_records) < 2:
        return False
    sizes = [len(rows) for rows in sub_records.values()]
    if not sizes:
        return False
    max_single = max(sizes)
    if max_single == 0:
        return False
    return len(merged) > max_single * factor


def _fail(
    *,
    reason: str,
    error: str | None = None,
    executed: dict[str, str] | None = None,
    sub_records: dict[str, list[JsonRecord]] | None = None,
    merged: list[JsonRecord] | None = None,
    lookup_count: int | None = None,
) -> CrossDbValidationOutcome:
    return CrossDbValidationOutcome(
        valid=False,
        reason=reason,
        error=error,
        executed_sub_cyphers=executed,
        sub_records=sub_records,
        merged_records=merged,
        propagate_lookup_key_count=lookup_count,
    )


def resolve_allow_empty_join_merge(row: dict[str, Any]) -> bool:
    """Packed G3 rows drop ``allow_empty_join_merge``; current alignments default true."""
    raw = row.get("allow_empty_join_merge")
    if raw is not None:
        return bool(raw)
    group = str(row.get("group") or "")
    if group == "G3" or group.startswith("G3"):
        return True
    return isinstance(row.get("cross_db_alignments"), list)


def validate_cross_db_row(
    row: dict[str, Any],
    runner: CypherRunner,
    *,
    db_map: dict[str, str] | None = None,
    allow_empty_join_merge: bool | None = None,
    require_consumer_rows: bool = False,
    max_cartesian_factor: int = 2,
) -> CrossDbValidationOutcome:
    """Execute sub-cyphers on full source graphs and validate merge contract."""
    dec = row.get("phase2_decomposition")
    if not isinstance(dec, dict) or not dec.get("decomposable"):
        return CrossDbValidationOutcome(valid=False, reason="not_decomposable")

    sub_cyphers = dec.get("sub_cyphers")
    merge_spec = dec.get("merge_spec")
    if not isinstance(sub_cyphers, dict) or not isinstance(merge_spec, dict):
        return CrossDbValidationOutcome(valid=False, reason="invalid_decomposition")

    key_err = _merge_keys_present(sub_cyphers, merge_spec)
    if key_err:
        return CrossDbValidationOutcome(valid=False, reason=key_err)

    schema_err = validate_row_sub_cyphers_schema(row)
    if schema_err:
        return CrossDbValidationOutcome(valid=False, reason="sub_cypher_schema", error=schema_err)

    projection_err = validate_row_sub_cypher_projection(row)
    if projection_err:
        return CrossDbValidationOutcome(
            valid=False,
            reason="sub_cypher_return_projection",
            error=projection_err,
        )

    if allow_empty_join_merge is None:
        allow_empty_join_merge = resolve_allow_empty_join_merge(row)

    merge_type = str(merge_spec.get("type") or "sequential_inner_join")
    propagate = propagate_spec(merge_spec) if merge_type == "propagate_filter" else None
    order = [str(a) for a in merge_spec.get("target_db_order") or list(sub_cyphers.keys())]
    sub_records: dict[str, list[JsonRecord]] = {}
    executed: dict[str, str] = {}
    results_by_db: list[tuple[str, list[JsonRecord]]] = []
    propagate_key_count: int | None = None

    for idx, alias in enumerate(order):
        sub = sub_cyphers.get(alias)
        if not sub:
            return _fail(reason="missing_sub_cypher", error=str(alias), executed=executed)
        cypher = str(sub)
        cart_err = disconnected_match_cartesian(cypher)
        if cart_err:
            return _fail(
                reason="disconnected_cartesian",
                error=f"{alias}: {cart_err}",
                executed=executed,
                sub_records=sub_records,
                lookup_count=propagate_key_count,
            )
        if propagate and idx > 0 and PROPAGATE_PLACEHOLDER in cypher:
            driver_alias = str(propagate.get("driver_db") or order[0])
            lookup_col = str(propagate.get("lookup_column") or "lookup_key")
            driver_rows = sub_records.get(driver_alias)
            if driver_rows is None:
                return _fail(
                    reason="propagate_missing_driver_results",
                    error=driver_alias,
                    executed=executed,
                    sub_records=sub_records,
                )
            keys = extract_lookup_keys(driver_rows, lookup_col)
            propagate_key_count = len(keys)
            if not keys:
                if not allow_empty_join_merge:
                    driver_cypher = executed.get(driver_alias) or str(
                        sub_cyphers.get(driver_alias) or ""
                    )
                    driver_neo_db = resolve_neo4j_database(driver_alias, db_map=db_map)
                    if driver_cypher and driver_neo_db:
                        mismatch = diagnose_filter_type_mismatch(
                            runner,
                            driver_neo_db,
                            driver_cypher,
                            row=row,
                            alias=driver_alias,
                        )
                        if mismatch:
                            return _fail(
                                reason="filter_type_mismatch",
                                error=mismatch,
                                executed=executed,
                                sub_records=sub_records,
                                lookup_count=0,
                            )
                    return _fail(
                        reason="propagate_empty_lookup_keys",
                        executed=executed,
                        sub_records=sub_records,
                        lookup_count=0,
                    )
                executed[str(alias)] = cypher
                sub_records[str(alias)] = []
                results_by_db.append((str(alias), []))
                continue
            try:
                cypher = inject_propagate_keys(cypher, keys)
            except ValueError as exc:
                return _fail(
                    reason="propagate_inject_failed",
                    error=str(exc),
                    executed=executed,
                    sub_records=sub_records,
                    lookup_count=propagate_key_count,
                )

        neo_db = resolve_neo4j_database(str(alias), db_map=db_map)
        if not neo_db:
            return _fail(
                reason="unknown_source_database",
                error=str(alias),
                executed=executed,
                sub_records=sub_records,
                lookup_count=propagate_key_count,
            )
        try:
            recs = runner.run(neo_db, cypher)
        except Exception as exc:
            return _fail(
                reason="sub_query_failed",
                error=f"{alias}: {exc}",
                executed=executed,
                sub_records=sub_records,
                lookup_count=propagate_key_count,
            )
        executed[str(alias)] = cypher
        sub_records[str(alias)] = recs
        results_by_db.append((str(alias), recs))

    try:
        merged = merge_decomposed_results(
            results_by_db,
            {**merge_spec, "target_db_order": list(order)},
        )
    except Exception as exc:
        return _fail(
            reason="merge_failed",
            error=str(exc),
            executed=executed,
            sub_records=sub_records,
            lookup_count=propagate_key_count,
        )

    if merge_type not in ("concat", "propagate_filter") and not merged and not allow_empty_join_merge:
        return _fail(
            reason="empty_join_merge",
            executed=executed,
            sub_records=sub_records,
            merged=merged,
            lookup_count=propagate_key_count,
        )

    if require_consumer_rows and merge_type == "propagate_filter" and propagate:
        consumer_db = str(propagate.get("consumer_db") or order[-1])
        had_keys = (propagate_key_count or 0) > 0
        consumer_rows = sub_records.get(consumer_db) or []
        if had_keys and not consumer_rows:
            return _fail(
                reason="propagate_consumer_empty",
                error=consumer_db,
                executed=executed,
                sub_records=sub_records,
                merged=merged,
                lookup_count=propagate_key_count,
            )

    if require_consumer_rows and merge_type == "sequential_inner_join" and not merged:
        return _fail(
            reason="join_merge_empty",
            executed=executed,
            sub_records=sub_records,
            merged=merged,
            lookup_count=propagate_key_count,
        )

    if _cartesian_explosion(sub_records, merged, factor=max_cartesian_factor):
        return _fail(
            reason="cartesian_explosion",
            executed=executed,
            sub_records=sub_records,
            merged=merged,
            lookup_count=propagate_key_count,
        )

    return CrossDbValidationOutcome(
        valid=True,
        sub_records=sub_records,
        merged_records=merged,
        executed_sub_cyphers=executed,
        propagate_lookup_key_count=propagate_key_count,
    )


def outcome_to_json(outcome: CrossDbValidationOutcome, *, include_records: bool) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "valid": outcome.valid,
        "reason": outcome.reason,
        "error": outcome.error,
    }
    if outcome.executed_sub_cyphers is not None:
        payload["executed_sub_cyphers"] = outcome.executed_sub_cyphers
    if outcome.propagate_lookup_key_count is not None:
        payload["propagate_lookup_key_count"] = outcome.propagate_lookup_key_count
    if include_records:
        if outcome.merged_records is not None:
            payload["merged_records"] = outcome.merged_records
        if outcome.sub_records is not None:
            payload["sub_records"] = outcome.sub_records
    return payload


def validate_cross_db_rows(
    rows: list[dict[str, Any]],
    runner: CypherRunner,
    *,
    db_map: dict[str, str] | None = None,
    limit: int | None = None,
    include_records: bool = False,
    require_consumer_rows: bool = False,
    allow_empty_join_merge_override: bool | None = None,
    require_cross_db_question: bool = False,
    reject_duplicate_questions: bool = False,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, int]]:
    validated: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []
    counts = {"checked": 0, "valid": 0, "rejected": 0, "skipped": 0}
    seen_fingerprints: set[tuple[Any, ...]] | None = (
        set() if reject_duplicate_questions else None
    )
    seen_question_text = (
        question_dedup_set()
        if require_cross_db_question or reject_duplicate_questions
        else None
    )

    for row in rows:
        dec = row.get("phase2_decomposition")
        if not isinstance(dec, dict) or not dec.get("decomposable"):
            counts["skipped"] += 1
            continue
        if limit is not None and counts["checked"] >= limit:
            break

        counts["checked"] += 1
        if counts["checked"] == 1 or counts["checked"] % 10 == 0:
            log.info(
                "validation progress checked=%s valid=%s rejected=%s",
                counts["checked"],
                counts["valid"],
                counts["rejected"],
            )
        if require_cross_db_question:
            question_reason = validate_cross_db_question(
                row,
                seen_fingerprints=seen_fingerprints,
                seen_question_text=seen_question_text,
                reject_duplicate_questions=reject_duplicate_questions,
            )
            if question_reason is not None:
                annotated = dict(row)
                annotated["cross_db_validation"] = {
                    "valid": False,
                    "reason": question_reason,
                    "error": None,
                }
                counts["rejected"] += 1
                rejected.append(annotated)
                continue

        allow_empty = allow_empty_join_merge_override
        if allow_empty is None:
            allow_empty = row.get("allow_empty_join_merge")
        if allow_empty is None and isinstance(row.get("cross_db_alignments"), list):
            allow_empty = True

        outcome = validate_cross_db_row(
            row,
            runner,
            db_map=db_map,
            allow_empty_join_merge=bool(allow_empty) if allow_empty is not None else None,
            require_consumer_rows=require_consumer_rows,
        )
        annotated = dict(row)
        annotated["cross_db_validation"] = outcome_to_json(outcome, include_records=include_records)

        if outcome.valid:
            counts["valid"] += 1
            validated.append(annotated)
        else:
            counts["rejected"] += 1
            rejected.append(annotated)

    return validated, rejected, counts


def filter_cross_db_questions(
    rows: list[dict[str, Any]],
    *,
    limit: int | None = None,
    reject_duplicate_questions: bool = False,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, int]]:
    """Reject rows whose question text lacks cross-database phrasing (no Neo4j execution)."""
    validated: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []
    counts = {"checked": 0, "valid": 0, "rejected": 0, "skipped": 0}
    seen_fingerprints: set[tuple[Any, ...]] | None = (
        set() if reject_duplicate_questions else None
    )
    seen_question_text = question_dedup_set() if reject_duplicate_questions else None

    for row in rows:
        dec = row.get("phase2_decomposition")
        if not isinstance(dec, dict) or not dec.get("decomposable"):
            counts["skipped"] += 1
            continue
        if limit is not None and counts["checked"] >= limit:
            break

        counts["checked"] += 1
        question_reason = validate_cross_db_question(
            row,
            seen_fingerprints=seen_fingerprints,
            seen_question_text=seen_question_text,
            reject_duplicate_questions=reject_duplicate_questions,
        )
        annotated = dict(row)
        if question_reason is None:
            counts["valid"] += 1
            validated.append(annotated)
        else:
            annotated["cross_db_validation"] = {
                "valid": False,
                "reason": question_reason,
                "error": None,
            }
            counts["rejected"] += 1
            rejected.append(annotated)

    return validated, rejected, counts


def validate_cross_db_on_neo4j(
    rows: list[dict[str, Any]],
    *,
    uri: str = "bolt://localhost:7687",
    user: str = "neo4j",
    password: str,
    db_map_path: Path | None = None,
    limit: int | None = None,
    require_consumer_rows: bool = False,
    allow_empty_join: bool | None = None,
    include_validation_records: bool = False,
    require_cross_db_question: bool = False,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, int]]:
    """Run cross-domain validation on a single Neo4j instance (tu-graph only)."""
    from t2c_multidb_common.validate.runner import Neo4jRunner

    try:
        from neo4j import GraphDatabase
    except ImportError as exc:
        raise SystemExit("neo4j driver required: uv sync --extra neo4j") from exc

    db_map: dict[str, str] | None = None
    if db_map_path and db_map_path.is_file():
        raw = json.loads(db_map_path.read_text(encoding="utf-8"))
        db_map = raw.get("databases", raw) if isinstance(raw, dict) else None

    driver = GraphDatabase.driver(uri, auth=(user, password))
    try:
        driver.verify_connectivity()
        runner = Neo4jRunner(driver)
        return validate_cross_db_rows(
            rows,
            runner,
            db_map=db_map,
            limit=limit,
            include_records=include_validation_records,
            require_consumer_rows=require_consumer_rows,
            allow_empty_join_merge_override=allow_empty_join,
            require_cross_db_question=require_cross_db_question,
        )
    finally:
        driver.close()
