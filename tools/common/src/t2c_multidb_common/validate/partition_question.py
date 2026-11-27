"""Question quality checks for partition-based synthetic rows (G2 / path 1.2)."""

from __future__ import annotations

import re
from typing import Any, Literal

from t2c_multidb_common.validate.question_common import (
    question_has_procedural_meta,
    question_nl_template_artifact,
    row_metadata_dict,
    validate_question_supervision_hiding,
)
from t2c_multidb_common.validate.supervision_fingerprint import (
    QuestionDedupSet,
    question_dedup_register,
    question_dedup_reject_reason,
)

Variant = Literal["return_pair", "count_bridge", "filter_bool"]

_PARTITION_REF = re.compile(
    r"(?i)\b(?:db_\d+|partition(?:ed)?|shard)\b"
)

_CYPHER_REL_TOKEN = re.compile(
    r"(?i)\b(?:"
    r"Initiates|FundsFrom|ReceivesTo|GovernedBy|ProcessedFor|AuthorizedBy|HasAuditLog|"
    r"HasRiskAssessment|POSTS|CONTAINS_HASHTAG|ATTACHES_MEDIA|ORIGINATES_FROM|"
    r"ENGAGES_WITH|ASSIGNED_TO|OWNED_BY|COVERED_BY|LOCATED_AT|ConsistsOf|SourcedFrom|"
    r"CONSUMES|PROCESSED_AT|ContainsPoi|LocatedIn"
    r")\b"
)

_EMPTY_LEFT_SLOT = re.compile(
    r"(?i)\bby\s{2,}|\bby\s+(?:with|drawing|processed|authorized|governing)\b"
)

_UNFILLED_TEMPLATE = re.compile(r"\{left\}|\{right\}|\{bridge\}")

_CONSECUTIVE_REPEAT = re.compile(
    r"\b([\w][\w\s]{2,40}?)\s+\1\b",
    re.IGNORECASE,
)

_DOUBLE_WITH = re.compile(
    r"(?i)\bwith\s+(?:"
    r"initiated|associated|linked|hosting|ordered|verified|triggering|"
    r"drawing|processed|assigned|owned|built|sourced|requiring|operated|consuming|"
    r"for|used"
    r")\s+"
)

_AND_WITH = re.compile(r"(?i)\band\s+with\s+")

_COORDINATE_SYSTEM_AGENTIVE = re.compile(
    r"(?i)\b(?:list|which|find|retrieve)\s+coordinate\s+systems?\s+"
    r"(?:spanning|overlapping|serving|spanned)\b"
)

_EMPLOYEE_ASSETS_AT_LOCATIONS = re.compile(
    r"(?i)\bemployees?\b[^.?]{0,160}\bwith\s+assets\s+at\s+locations\b"
)

_SELF_ASSOCIATED = re.compile(
    r"(?i)\b([a-z][a-z\s]{3,40}?)\s+associated\s+with\s+\1\b"
)

_STUTTER_STOPWORDS = frozenset(
    {
        "attributes",
        "properties",
        "details",
        "requirements",
        "transactions",
        "rules",
        "records",
        "returns",
        "fields",
        "values",
        "results",
        "systems",
        "domains",
        "catalogs",
        "databases",
        "zones",
        "areas",
        "regions",
        "materials",
        "products",
        "assemblies",
    }
)

_GENERIC_PLACEHOLDER = re.compile(
    r"(?i)\b(?:matching results|which results apply)\b"
)

_INVENTED_MONITORING = re.compile(
    r"(?i)(?:"
    r"monitoring rules|compliance requirements|monitored for compliance|"
    r"being monitored|are monitored|is monitored|monitored by|"
    r"for monitoring|require monitoring|monitoring compliance|"
    r"monitoring the |monitoring purposes|monitored requirements|"
    r"environmental standards|return key fields|return key details"
    r")"
)

_GARBLED_FOR_CHAIN = re.compile(r"(?i)\bfor\s+(?:them\s+)?for\s+")

_VARIANT_QUESTION: dict[Variant, re.Pattern[str]] = {
    "count_bridge": re.compile(
        r"(?i)(?:\bcount\b|\bhow many\b|grouped by|for each\b.*\bhow many)"
    ),
    "filter_bool": re.compile(
        r"(?i)(?:monitoring|compliance|requirements apply|monitored compliance)"
    ),
    "return_pair": re.compile(
        r"(?i)(?:\blist\b|\bwhich\b|\bfind\b|\bretrieve\b|\breturn\b|\bidentify\b)"
    ),
}


def is_partition_synthetic_row(row: dict[str, Any]) -> bool:
    if row.get("data_source") == "T2C-MultiDB-Synth":
        return True
    meta = row.get("synthetic_meta")
    return isinstance(meta, dict) and "variant" in meta


def variant_from_row(row: dict[str, Any]) -> Variant | None:
    variant = row_metadata_dict(row).get("variant")
    if variant in ("return_pair", "count_bridge", "filter_bool"):
        return variant  # type: ignore[return-value]
    return None


def _humanize_plural(label: str) -> str:
    spaced = re.sub(r"([a-z])([A-Z])", r"\1 \2", label)
    base = spaced.replace("_", " ").lower()
    if base.endswith("s"):
        return base
    if base.endswith("y") and len(base) > 2 and base[-2] not in "aeiou":
        return base[:-1] + "ies"
    return base + "s"


def _bridge_label_for_count(node_labels: list[str] | tuple[str, ...]) -> str:
    labels = tuple(node_labels)
    if "PaymentTransaction" in labels:
        return "PaymentTransaction"
    if "TWEET" in labels:
        return "TWEET"
    if len(labels) >= 3:
        return labels[1]
    return labels[0]


def _bridge_word(label: str) -> str:
    mapping = {
        "TWEET": "tweets",
        "PaymentTransaction": "payment transactions",
        "ASSET": "assets",
        "ManufacturingOperation": "manufacturing operations",
        "AdministrativeArea": "administrative areas",
        "GeographicZone": "geographic zones",
        "Assembly": "assemblies",
        "Material": "materials",
        "Product": "products",
        "RiskAssessment": "risk assessments",
    }
    return mapping.get(label, _humanize_plural(label))


def _label_noun(label: str) -> str:
    return _bridge_word(label)


def _noun_in_question(noun: str, question: str) -> bool:
    low = noun.lower()
    escaped = re.escape(low).replace(r"\ ", r"\s+")
    if re.search(rf"(?i)\b{escaped}\b", question):
        return True
    if low.endswith("ies") and len(low) > 4:
        stem = low[:-3] + "y"
    elif low.endswith("s") and not low.endswith("ss"):
        stem = low[:-1]
    else:
        stem = low
    return bool(re.search(rf"(?i)\b{re.escape(stem)}", question))


def _required_path_nouns(meta: dict[str, Any], variant: Variant | None) -> list[str]:
    """Primary domain nouns that must appear (return entity + bridge for counts)."""
    labels = meta.get("path_labels")
    if not isinstance(labels, list) or len(labels) < 1:
        return []
    if variant not in ("return_pair", "count_bridge", "filter_bool"):
        return []

    subject = str(labels[-1])
    required: list[str] = [_label_noun(subject)]
    if variant == "count_bridge" and len(labels) >= 2:
        bridge = _bridge_label_for_count(labels)
        if bridge != subject:
            required.append(_label_noun(bridge))
    if "ComplianceRule" in labels:
        required.append("compliance rules")
    return required


def question_label_consistency(row: dict[str, Any]) -> bool:
    """True when path entity nouns expected in the trail appear in the question."""
    meta = row_metadata_dict(row)
    if not meta.get("path_labels"):
        return True
    variant = variant_from_row(row)
    required = _required_path_nouns(meta, variant)
    if not required:
        return True
    question = str(row.get("question") or "")
    return all(_noun_in_question(noun, question) for noun in required)


def question_entity_stutter(question: str) -> bool:
    """True when the same plural domain noun appears three or more times."""
    counts: dict[str, int] = {}
    for match in re.finditer(r"\b([a-z]{4,}s)\b", question.lower()):
        word = match.group(1)
        if word in _STUTTER_STOPWORDS:
            continue
        counts[word] = counts.get(word, 0) + 1
        if counts[word] >= 3:
            return True
    return False


def question_mentions_partition_meta(question: str) -> bool:
    return bool(_PARTITION_REF.search(question.strip()))


def question_mentions_cypher_rel_token(question: str) -> bool:
    return bool(_CYPHER_REL_TOKEN.search(question.strip()))


def question_mentions_schema_label_token(row: dict[str, Any]) -> bool:
    """True when the question uses a raw Cypher node label token from the path."""
    meta = row_metadata_dict(row)
    question = str(row.get("question") or "")
    for label in meta.get("path_labels") or []:
        label_s = str(label)
        if re.search(rf"(?<![a-z0-9_]){re.escape(label_s)}(?![a-z0-9_])", question):
            return True
    return False


def question_has_empty_template_slot(question: str) -> bool:
    return bool(_EMPTY_LEFT_SLOT.search(question.strip()))


def question_has_unfilled_template_marker(question: str) -> bool:
    return bool(_UNFILLED_TEMPLATE.search(question))


def question_has_repeated_phrase(question: str) -> bool:
    """Detect immediately duplicated phrases (e.g. 'audit logs audit logs')."""
    return bool(_CONSECUTIVE_REPEAT.search(question.strip()))


def question_has_double_with_artifact(question: str) -> bool:
    """Detect ``with initiated by`` / ``with associated with`` stacking bugs."""
    q = question.strip()
    return bool(_DOUBLE_WITH.search(q) or _AND_WITH.search(q))


def question_agent_on_wrong_entity(question: str) -> bool:
    """Detect agentive geography verbs on coordinate systems (networks span, not CS)."""
    return bool(_COORDINATE_SYSTEM_AGENTIVE.search(question.strip()))


def question_employee_assets_at_locations(question: str) -> bool:
    """Detect employees with assets at locations (should be assigned to assets at …)."""
    return bool(_EMPLOYEE_ASSETS_AT_LOCATIONS.search(question.strip()))


def question_has_self_associated_noun(question: str) -> bool:
    """Detect ``{noun} associated with {same noun}`` template artifacts."""
    return bool(_SELF_ASSOCIATED.search(question.strip()))


def question_template_artifact(question: str) -> str | None:
    """Return a rejection reason for broken NL template fills, else ``None``."""
    q = question.strip()
    if not q:
        return None
    shared = question_nl_template_artifact(q)
    if shared:
        return shared
    if question_has_unfilled_template_marker(q):
        return "question_unfilled_template_marker"
    if question_has_empty_template_slot(q):
        return "question_empty_template_slot"
    if question_has_repeated_phrase(q):
        return "question_repeated_phrase"
    if question_has_self_associated_noun(q):
        return "question_self_associated_noun"
    if question_has_double_with_artifact(q):
        return "question_double_with_artifact"
    return None


def question_is_generic_placeholder(question: str) -> bool:
    return bool(_GENERIC_PLACEHOLDER.search(question.strip()))


def question_has_garbled_for_chain(question: str) -> bool:
    """Detect ``for them for …`` / ``for X for Y`` stacking from modifier soup."""
    return bool(_GARBLED_FOR_CHAIN.search(question.strip()))


def question_repeats_bridge_noun(row: dict[str, Any]) -> bool:
    """True when the bridge entity noun appears twice (e.g. two ``payment transactions`` clauses)."""
    labels = row_metadata_dict(row).get("path_labels") or []
    if len(labels) < 2:
        return False
    bridge_label = _bridge_label_for_count(labels)
    noun = _label_noun(bridge_label).lower()
    if len(noun) < 6:
        return False
    question = str(row.get("question") or "").lower()
    return len(re.findall(rf"\b{re.escape(noun)}\b", question)) >= 2


def question_matches_variant(row: dict[str, Any]) -> bool:
    variant = variant_from_row(row)
    if variant is None:
        return True
    question = str(row.get("question") or "").strip()
    if not question:
        return False
    if variant == "filter_bool":
        labels = row_metadata_dict(row).get("path_labels")
        has_rule = isinstance(labels, list) and "ComplianceRule" in labels
        if has_rule:
            return bool(_VARIANT_QUESTION["filter_bool"].search(question))
        if isinstance(labels, list) and labels and _INVENTED_MONITORING.search(question):
            return False
        if isinstance(labels, list) and labels:
            return bool(_VARIANT_QUESTION["return_pair"].search(question))
        return bool(
            _VARIANT_QUESTION["filter_bool"].search(question)
            or _VARIANT_QUESTION["return_pair"].search(question)
        )
    pattern = _VARIANT_QUESTION.get(variant)
    if pattern is None:
        return True
    return bool(pattern.search(question))


def partition_path_nl_hints(path_labels: list[str] | tuple[str, ...]) -> dict[str, Any]:
    """NL constraints aligned with ``validate_partition_question`` (for LLM prompts)."""
    labels = [str(label) for label in path_labels]
    meta = {"path_labels": labels}
    humanized = {label: _label_noun(label) for label in labels}
    return {
        "humanized_entity_nouns": humanized,
        "required_nouns_by_variant": {
            variant: _required_path_nouns(meta, variant)
            for variant in ("return_pair", "count_bridge", "filter_bool")
        },
        "variant_question_phrasing": {
            "return_pair": "Use List / Which / Find / Retrieve / Identify …",
            "count_bridge": "Use How many / count / grouped by / for each … how many",
            "filter_bool": (
                "Mention monitoring or compliance only when ComplianceRule is on the path. "
                "Otherwise use List / Which / Find. Do not invent monitoring, compliance, "
                "environmental standards, or 'key fields'."
            ),
        },
        "never_in_question": [
            "partition, shard, db_0, db_1, or other database or shard identifiers",
            "raw Cypher node labels from the path (use humanized nouns from humanized_entity_nouns)",
            "relationship type tokens (FundsFrom, ASSIGNED_TO, Initiates, etc.)",
            "template placeholders, duplicated phrases, or stacked 'with … with …'",
            "generic placeholders like 'matching results'",
        ],
    }


def validate_partition_question(
    row: dict[str, Any],
    *,
    seen_questions: QuestionDedupSet | None = None,
) -> str | None:
    """Return a rejection reason when a partition-synthetic question is unsuitable."""
    if not is_partition_synthetic_row(row):
        return None

    question = str(row.get("question") or "")
    dup = question_dedup_reject_reason(row, seen_questions)
    if dup:
        return dup
    artifact = question_template_artifact(question)
    if artifact:
        return artifact
    if question and question_is_generic_placeholder(question):
        return "question_generic_placeholder"
    if question and question_has_garbled_for_chain(question):
        return "question_garbled_for_chain"
    if question and question_agent_on_wrong_entity(question):
        return "question_agent_on_wrong_entity"
    if question and question_employee_assets_at_locations(question):
        return "question_employee_assets_at_locations"
    if question_repeats_bridge_noun(row):
        return "question_repeats_bridge_noun"
    if question and question_entity_stutter(question):
        return "question_entity_stutter"
    leak = validate_question_supervision_hiding(row)
    if leak:
        return leak
    if question_mentions_partition_meta(question):
        return "question_mentions_partition"
    if question_mentions_schema_label_token(row):
        return "question_mentions_schema_label"
    if not question_label_consistency(row):
        return "question_label_inconsistency"
    if not question_matches_variant(row):
        return "question_variant_mismatch"
    question_dedup_register(row, seen_questions)
    return None


def validate_decomposed_question(
    row: dict[str, Any],
    *,
    seen_questions: QuestionDedupSet | None = None,
) -> str | None:
    """Lightweight NL checks for G1/G2 rows before Neo4j execution."""
    question = str(row.get("question") or "")
    if not is_partition_synthetic_row(row):
        dup = question_dedup_reject_reason(row, seen_questions)
        if dup:
            return dup
    artifact = question_template_artifact(question)
    if artifact:
        return artifact
    if question and question_entity_stutter(question):
        return "question_entity_stutter"
    leak = validate_question_supervision_hiding(row)
    if leak:
        return leak
    if is_partition_synthetic_row(row):
        return validate_partition_question(row, seen_questions=seen_questions)
    question_dedup_register(row, seen_questions)
    return None
