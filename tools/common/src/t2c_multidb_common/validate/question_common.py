"""Shared natural-language question checks for G2 and G3 validation."""

from __future__ import annotations

import re
from typing import Any

# Routing / decomposition leaks (catalog names, per-DB instructions).
_PROCEDURAL_META = re.compile(
    r"(?i)("
    r"\b(?:each|both|per)\s+(?:database|catalog|graph|store)s?\b"
    r"|\b(?:both|two)\s+(?:databases|catalogs|graphs|movie datasets|sides)\b"
    r"|per[- ]database|per catalog|per graph|per store"
    r"|from each (?:database|catalog|graph)"
    r"|in each (?:database|catalog|graph)"
    r"|including anyone appearing"
    r"|and separately,"
    r"|which catalog\b|source system|source domain|tagged by source"
    r"|across both (?:databases|catalogs|graphs)"
    r"|shared across both (?:databases|catalogs)"
    r"|up to \d+\b[^.?]{0,80}?\bfrom\b[^.?]{0,80}?\band up to \d+"
    r"|at most \d+ each"
    r"|movie titles? from movies"
    r"|genre names? from recommendations"
    r"|film titles? from neoflix"
    r"|titles? \(movies\).*\(recommendations\)"
    r"|bill-of-materials[^.?]{0,60}?\band\b[^.?]{0,60}?production[^.?]{0,40}?\bat most"
    r"|bill-of-materials material names? and\b[^.?]{0,40}?production"
    r"|\b(?:bom|production)\s+(?:database|catalog|graph)s?\b"
    r"|use (?:both |the )?(?:databases|db a and db b)"
    r"|from movies\b|from recommendations\b|from neoflix\b"
    r"|in movies\b|in recommendations\b|in neoflix\b"
    r"|versus recommendations\b|versus movies\b"
    r"|neo4jlabs\b|neoflix\b"
    r")"
)

# CamelCase / SCREAMING_SNAKE Cypher rel types only (not natural-language verbs).
_CYPHER_REL_TOKEN = re.compile(
    r"\b(?:"
    r"Initiates|FundsFrom|ReceivesTo|GovernedBy|ProcessedFor|AuthorizedBy|HasAuditLog|"
    r"HasRiskAssessment|POSTS|CONTAINS_HASHTAG|ATTACHES_MEDIA|ORIGINATES_FROM|"
    r"ENGAGES_WITH|ASSIGNED_TO|OWNED_BY|COVERED_BY|LOCATED_AT|HOSTS|ConsistsOf|SourcedFrom|"
    r"CONSUMES|PROCESSED_AT|ContainsPoi|LocatedIn|OverlapsWith|ServesDemographic|"
    r"UsesCoordinateSystem|Spans|Borders|HasBomVersion|ManufacturedAt|ModifiedBy|"
    r"MEMBER_OF_LIST|REQUIRES|USES_BOM|OPERATED_BY|VERIFIES_AGAINST|DEFINED_BY|TRIGGERS|"
    r"DIRECTED|ACTED_IN|IN_GENRE|RATED|WROTE|PRODUCED|REVIEWED|FOLLOWS|"
    r"CAST_FOR|CREW_FOR|HAS_KEYWORD|PRODUCED_BY|IN_COLLECTION"
    r")\b"
)

_PARTITION_REF = re.compile(
    r"(?i)\b(?:db_\d+|partition(?:ed)?|shard)\b"
)

# Database / catalog nicknames. Everyday domain words ("bill of materials") are allowed.
_STATIC_FORBIDDEN_PHRASES: tuple[str, ...] = (
    "neo4jlabs",
    "neoflix",
    "recommendations graph",
    "movies catalog",
    "movies graph",
    "production graph",
    "source domain",
    "target_db",
)


def humanize_label(label: str) -> str:
    spaced = re.sub(r"([a-z])([A-Z])", r"\1 \2", label)
    return spaced.replace("_", " ").lower()


def humanize_plural(label: str) -> str:
    base = humanize_label(label)
    if base.endswith("s"):
        return base
    if base.endswith("y") and len(base) > 2 and base[-2] not in "aeiou":
        return base[:-1] + "ies"
    return base + "s"


def row_metadata_dict(row: dict[str, Any]) -> dict[str, Any]:
    """Return ``synthetic_meta`` when present, else packed ``stratification``."""
    meta = row.get("synthetic_meta")
    if isinstance(meta, dict):
        return meta
    strat = row.get("stratification")
    if isinstance(strat, dict):
        return strat
    return {}


_meta_dict = row_metadata_dict


def _is_partition_synth_row(row: dict[str, Any]) -> bool:
    """True for G2/G4 partition synth — domain nouns allowed in NL; DBs/shards still hidden."""
    source = str(row.get("data_source") or "")
    if source == "T2C-MultiDB-Synth" or source.startswith("T2C-MultiDB-Synth-"):
        return True
    meta = row.get("synthetic_meta")
    return isinstance(meta, dict) and ("variant" in meta or meta.get("family") == "g4")


def forbidden_terms_from_row(row: dict[str, Any]) -> set[str]:
    """Terms that must not appear in NL when supervision should stay implicit."""
    meta = _meta_dict(row)
    # Partition / G4 synth may name domain entities; still hide DBs, shards, aliases.
    partition_synth = _is_partition_synth_row(row)
    terms: set[str] = set()
    if not partition_synth:
        terms.update(p.lower() for p in _STATIC_FORBIDDEN_PHRASES)

    if not partition_synth:
        for label in meta.get("path_labels") or []:
            label_s = str(label)
            terms.add(humanize_label(label_s))
            terms.add(humanize_plural(label_s))

    fp = meta.get("path_fingerprint")
    if isinstance(fp, list) and len(fp) == 2 and isinstance(fp[1], list):
        for hop in fp[1]:
            if isinstance(hop, (list, tuple)) and len(hop) > 1:
                rel = str(hop[1])
                terms.add(rel.lower())
                terms.add(rel)

    for db in row.get("target_dbs") or meta.get("target_dbs") or []:
        terms.add(str(db).lower())

    dec = row.get("phase2_decomposition") or {}
    for alias in dec.get("sub_cyphers") or {}:
        terms.add(str(alias).lower())

    return {t for t in terms if t and len(t) >= 3}


def _term_in_question(term: str, question: str) -> bool:
    if len(term) < 3:
        return False
    escaped = re.escape(term).replace(r"\ ", r"\s+")
    return bool(re.search(rf"(?<![a-z0-9_]){escaped}(?![a-z0-9_])", question, re.I))


def question_reveals_supervision(question: str, row: dict[str, Any] | None = None) -> bool:
    """True when the question names databases, node types, or relationship tokens."""
    q = question.strip()
    if not q:
        return False
    if _PARTITION_REF.search(q):
        return True
    if _CYPHER_REL_TOKEN.search(q):
        return True
    if row is not None:
        for term in sorted(forbidden_terms_from_row(row), key=len, reverse=True):
            if _term_in_question(term, q):
                return True
    return False


def question_has_procedural_meta(question: str, row: dict[str, Any] | None = None) -> bool:
    if _PROCEDURAL_META.search(question.strip()):
        return True
    return question_reveals_supervision(question, row)


def normalize_question_text(question: str) -> str:
    """Canonical form for duplicate-question dedup."""
    return re.sub(r"\s+", " ", question.strip().lower())


_WITH_AT_ARTIFACT = re.compile(r"(?i)\bwith\s+at\b(?!\s+least\b)")

_REFLEXIVE_AGENT_NOUN = re.compile(
    r"(?i)\b([a-z][a-z\s]{3,40}?)\s+"
    r"(?:operated|triggering|verified)\s+"
    r"(?:by|against)\s+\1\b"
)

_COUNT_GROUPBY_TAIL_REDUNDANT = re.compile(
    r"(?i)\b(?:count|for each)\b[^.?]{0,120}?\bby\s+([\w][\w\s]{2,40}?)\b[^.?]{0,80}?\bat\s+\1s?\b"
)


def question_has_with_at_artifact(question: str) -> bool:
    """Detect ``with at {noun}`` from attaching a standalone ``at`` modifier with ``with``."""
    return bool(_WITH_AT_ARTIFACT.search(question.strip()))


def question_has_reflexive_agent_noun(question: str) -> bool:
    """Detect ``personnels operated by personnels``-style reflexive template fills."""
    return bool(_REFLEXIVE_AGENT_NOUN.search(question.strip()))


def question_has_count_groupby_tail_redundant(question: str) -> bool:
    """Detect count questions that repeat the group-by entity in the tail (``by X … at X``)."""
    return bool(_COUNT_GROUPBY_TAIL_REDUNDANT.search(question.strip()))


_KEY_ATTRIBUTES_SLUDGE = re.compile(r"(?i)\breturn their key attributes\b")
_MAIN_PROPERTIES_SLUDGE = re.compile(r"(?i)\bincluding main properties\b")
_KEY_ATTRIBUTES_STRIP = re.compile(r"(?i)\s*Return their key attributes\.?")
_MAIN_PROPERTIES_STRIP = re.compile(r"(?i),?\s*including main properties\.?")


def question_has_vague_return_sludge(question: str) -> bool:
    """True for G2 template fillers ``Return their key attributes`` / ``including main properties``."""
    q = question.strip()
    return bool(_KEY_ATTRIBUTES_SLUDGE.search(q) or _MAIN_PROPERTIES_SLUDGE.search(q))


def strip_vague_return_sludge(question: str) -> str:
    """Drop those two fillers; keep the rest of the question. Gold Cypher is unchanged."""
    q = _KEY_ATTRIBUTES_STRIP.sub("", question)
    q = _MAIN_PROPERTIES_STRIP.sub("", q)
    q = re.sub(r"\s+", " ", q).strip()
    if q and q[-1] not in ".?!":
        q += "."
    return q


def question_nl_template_artifact(question: str) -> str | None:
    """Shared pre-filter for obvious broken NL before LLM judging (G1/G2/G3)."""
    q = question.strip()
    if not q:
        return None
    if question_has_with_at_artifact(q):
        return "question_with_at_artifact"
    if question_has_reflexive_agent_noun(q):
        return "question_reflexive_agent_noun"
    if question_has_count_groupby_tail_redundant(q):
        return "question_count_groupby_tail_redundant"
    if question_has_vague_return_sludge(q):
        return "question_vague_return_sludge"
    return None


def validate_question_supervision_hiding(row: dict[str, Any]) -> str | None:
    """Return rejection reason when NL exposes routing or schema supervision."""
    question = str(row.get("question") or "")
    if not question:
        return None
    if question_has_procedural_meta(question, row):
        return "question_reveals_supervision"
    return None
