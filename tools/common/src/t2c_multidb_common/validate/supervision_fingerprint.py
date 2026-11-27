"""Supervision dedup keys for cross-domain rows (generation and validation)."""

from __future__ import annotations

from typing import Any

from t2c_multidb_common.validate.question_common import (
    normalize_question_text,
    row_metadata_dict,
)

QuestionDedupSet = set[tuple[str]]
DUPLICATE_QUESTION_REASON = "question_duplicate_text"


def question_dedup_set() -> QuestionDedupSet:
    """Empty seen-set for incremental question dedup (G2/G3 generation and validation)."""
    return set()


def row_supervision_fingerprint(row: dict[str, Any]) -> tuple[Any, ...]:
    """Dedup key: template + alignment + NL + sub-cyphers (ignores instance_id)."""
    meta = row_metadata_dict(row)
    dec = (
        row.get("phase2_decomposition")
        if isinstance(row.get("phase2_decomposition"), dict)
        else {}
    )
    sub = dec.get("sub_cyphers") if isinstance(dec.get("sub_cyphers"), dict) else {}
    return (
        meta.get("template_id"),
        meta.get("alignment_id"),
        row.get("question"),
        tuple(sorted((str(db), str(cyp)) for db, cyp in sub.items())),
    )


def row_question_fingerprint(row: dict[str, Any]) -> tuple[str]:
    """Dedup key: normalized NL question only (ignores sub-cyphers and template_id)."""
    return (normalize_question_text(str(row.get("question") or "")),)


def row_content_fingerprint(row: dict[str, Any]) -> tuple[Any, ...]:
    """Dedup key: NL question + sub-cyphers only (ignores template_id and instance_id)."""
    dec = (
        row.get("phase2_decomposition")
        if isinstance(row.get("phase2_decomposition"), dict)
        else {}
    )
    sub = dec.get("sub_cyphers") if isinstance(dec.get("sub_cyphers"), dict) else {}
    return (
        row.get("question"),
        tuple(sorted((str(db), str(cyp)) for db, cyp in sub.items())),
    )


def question_dedup_is_seen(row: dict[str, Any], seen: QuestionDedupSet | None) -> bool:
    if seen is None:
        return False
    return row_question_fingerprint(row) in seen


def question_dedup_reject_reason(
    row: dict[str, Any],
    seen: QuestionDedupSet | None,
) -> str | None:
    """Return ``question_duplicate_text`` when this NL was already admitted."""
    if question_dedup_is_seen(row, seen):
        return DUPLICATE_QUESTION_REASON
    return None


def question_dedup_register(row: dict[str, Any], seen: QuestionDedupSet | None) -> None:
    """Record a validated/generated row's question in ``seen``."""
    if seen is not None:
        seen.add(row_question_fingerprint(row))


def question_dedup_try_admit(row: dict[str, Any], seen: QuestionDedupSet | None) -> bool:
    """Return ``False`` when the normalized question was already seen (and register if new)."""
    if seen is None:
        return True
    fp = row_question_fingerprint(row)
    if fp in seen:
        return False
    seen.add(fp)
    return True


def merge_rows_by_supervision_fingerprint(
    rows: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], int]:
    """Keep first row per supervision fingerprint; return ``(merged, skipped)``."""
    seen: set[tuple[Any, ...]] = set()
    kept: list[dict[str, Any]] = []
    skipped = 0
    for row in rows:
        fp = row_supervision_fingerprint(row)
        if fp in seen:
            skipped += 1
            continue
        seen.add(fp)
        kept.append(row)
    return kept, skipped


def merge_rows_by_content_fingerprint(
    rows: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], int]:
    """Keep first row per content fingerprint; return ``(merged, skipped)``."""
    seen: set[tuple[Any, ...]] = set()
    kept: list[dict[str, Any]] = []
    skipped = 0
    for row in rows:
        fp = row_content_fingerprint(row)
        if fp in seen:
            skipped += 1
            continue
        seen.add(fp)
        kept.append(row)
    return kept, skipped


def merge_rows_by_question_fingerprint(
    rows: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], int]:
    """Keep first row per normalized question; return ``(merged, skipped)``."""
    seen = question_dedup_set()
    kept: list[dict[str, Any]] = []
    skipped = 0
    for row in rows:
        if not question_dedup_try_admit(row, seen):
            skipped += 1
            continue
        kept.append(row)
    return kept, skipped


# Backward-compatible aliases (pack / tests).
dedupe_rows_by_question = merge_rows_by_question_fingerprint
merge_rows_by_supervision = merge_rows_by_supervision_fingerprint
