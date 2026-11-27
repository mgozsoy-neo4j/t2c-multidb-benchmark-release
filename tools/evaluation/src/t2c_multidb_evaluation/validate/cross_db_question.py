"""Detect whether a natural-language question matches its cross-domain template."""

from __future__ import annotations

import re
from typing import Any, Literal

from t2c_multidb_common.data_types import Schema
from t2c_multidb_common.validate.question_common import (
    humanize_plural,
    question_has_procedural_meta,
    question_nl_template_artifact,
    row_metadata_dict,
    validate_question_supervision_hiding,
)
from t2c_multidb_common.validate.supervision_fingerprint import (
    QuestionDedupSet,
    question_dedup_register,
    question_dedup_reject_reason,
    row_supervision_fingerprint,
)

CrossDbTier = Literal["union", "join", "correlate"]

_UNION_COUNT_PERSONS_EXCLUDE = re.compile(
    r"(?i)(\bborn\b|\bdirected\b|\bacted\b|\bbefore\b|\bafter\b|\bwhere\b)"
)

_UNION_COUNT_TEMPLATES = frozenset(
    {
        "union_count_persons",
        "union_count_movies",
        "union_count_products",
        "union_count_material_inventory",
        "union_count_facility_sites",
    }
)

_CROSS_SOURCE_DOMAINS = re.compile(
    r"(?i)(?:bill-of-materials|bom\b).*(?:production|manufacturing)"
    r"|(?:production|manufacturing).*(?:bill-of-materials|bom\b)"
    r"|(?:neoflix).*(?:recommendations)|(?:recommendations).*(?:neoflix)"
    r"|(?:movies).*(?:recommendations)|(?:recommendations).*(?:movies)"
)

_SINGLE_DB_BOTH_PEOPLE = re.compile(
    r"(?i)\b(?:directed|acted|written|produced|starred) by both\b"
    r"|\bmovies directed by both\b"
)

_AT_MOST_TOTAL_LIMIT = re.compile(
    r"(?i)\bat most\s+\d+\s+(?:titles?|names?|records?)\b(?!.*\beach\b)"
)

_SOURCE_DOMAIN_TAG = re.compile(
    r"'[^']*'\s+AS\s+source_domain",
    re.IGNORECASE,
)

# Question NL signal → sub-cypher predicate that must appear when the signal is present.
_FILTER_SEMANTICS: tuple[tuple[re.Pattern[str], re.Pattern[str]], ...] = (
    (re.compile(r"(?i)\bborn\b"), re.compile(r"(?i)born")),
    (re.compile(r"(?i)\bbefore\s+\d{4}\b(?!-)"), re.compile(r"(?i)(?:<\s*\d{4}|born\s*<)")),
    (re.compile(r"(?i)\bafter\s+\d{4}\b(?!-)"), re.compile(r"(?i)(?:>\s*\d{4}|born\s*>)")),
    (re.compile(r"(?i)\bdirected\b"), re.compile(r"(?i)directed")),
    (re.compile(r"(?i)\bacted\b"), re.compile(r"(?i)acted")),
    (
        re.compile(r"(?i)\breleased\b"),
        re.compile(r"(?i)released|\.year\b|year\s*[><=]"),
    ),
    (re.compile(r"(?i)\bvotes?\b"), re.compile(r"(?i)votes|vote_count")),
    (re.compile(r"(?i)\bvote count\b"), re.compile(r"(?i)vote_count")),
    (re.compile(r"(?i)\bpriority\b"), re.compile(r"(?i)priority")),
    (re.compile(r"(?i)\bwhere\b"), re.compile(r"(?i)\bwhere\b")),
    (re.compile(r"(?i)\bactive\b"), re.compile(r"(?i)\bactive\b|status\s*=\s*'Active'")),
    (re.compile(r"(?i)\bcompleted\b"), re.compile(r"(?i)completed|status\s*=\s*'Completed'")),
    (re.compile(r"(?i)\bin progress\b"), re.compile(r"(?i)in\s*progress|status\s*=\s*'In Progress'")),
    (re.compile(r"(?i)\bdevelopment\b"), re.compile(r"(?i)development|status\s*=\s*'Development'")),
)

# Question must align with what sub_cyphers actually return for each template.
_TEMPLATE_QUESTION: dict[str, re.Pattern[str]] = {
    "join_movies_by_title": re.compile(
        r"(?i)(?:share(?:s|d)? (?:a|the same) (?:title|name)"
        r"|same (?:title|name)"
        r"|release year.*(?:tagline|plot)|(?:tagline|plot).*release year)"
    ),
    "join_persons_by_name": re.compile(
        r"(?i)(?:birth year.*biograph|biograph.*birth year|birth years and biograph)"
    ),
    "union_count_movies": re.compile(
        r"(?i)(?:how many.*\bmovie|movie count|films are listed|movies are on file)"
    ),
    "union_count_persons": re.compile(
        r"(?i)(?:how many.*\b(?:people|person|actors?|crew|persons)|headcount)"
    ),
    "union_sample_movie_titles": re.compile(
        r"(?i)(?:name up to|sample of|film titles|movie titles|list a sample)"
    ),
    "correlate_movie_actors_to_rec_titles": re.compile(
        r"(?i)(?:other films|acting credits|acted in|released after|post-\d{4}|post-2000)"
    ),
    "correlate_high_vote_movies_to_rec_ratings": re.compile(
        r"(?i)(?:votes|rating|popular|heavily voted)"
    ),
    "correlate_rec_directors_to_movies_born": re.compile(
        r"(?i)(?:director|directed).*(?:born|birth)|when were they born"
    ),
    "union_count_movies_and_genres": re.compile(
        r"(?i)(?:how many (?:movies|films)|movie count|how many genres|genre count|movie and genre)"
    ),
    "correlate_high_vote_movies_to_rec_genres": re.compile(
        r"(?i)(?:votes|genre|genres|heavily voted|popular)"
    ),
    "correlate_released_after_year_to_rec_genres": re.compile(
        r"(?i)(?:released after|genre|genres|post-\d{4})"
    ),
    "correlate_released_after_year_to_rec_ratings": re.compile(
        r"(?i)(?:released after|rating|rated|post-\d{4})"
    ),
    "correlate_movies_with_tagline_to_rec_genres": re.compile(
        r"(?i)(?:tagline|genre|genres|tagged)"
    ),
    "correlate_movies_directors_to_rec_titles": re.compile(
        r"(?i)(?:director|directed|acting credits|cast members)"
    ),
    "join_genres_by_name": re.compile(
        r"(?i)(?:genre(?:s)? (?:that )?share(?:s|d)? (?:a|the same) name"
        r"|same genre name"
        r"|genre labels appear in both)"
    ),
    "join_movies_by_title_with_genres": re.compile(
        r"(?i)(?:share.*title|same title|genre).*(?:release|released)|release.*genre"
    ),
    "join_tagline_movies_to_rec_ratings": re.compile(
        r"(?i)(?:tagline|tagged).*(?:rating|rate)|viewer rating.*tag"
    ),
    "join_released_movies_to_rec_actor_counts": re.compile(
        r"(?i)(?:released after|post-\d{4}).*(?:actor|cast)|actor.*released"
    ),
    "join_high_vote_movies_to_rec_ratings": re.compile(
        r"(?i)(?:votes?|vote count).*(?:rating|rate)"
    ),
    "join_cast_after_year_to_rec_actor_counts": re.compile(
        r"(?i)(?:cast|released).*(?:actor|credit)"
    ),
    "join_active_bom_to_work_order_stats": re.compile(
        r"(?i)(?:active products).*(?:work[- ]order)|work[- ]order.*active"
    ),
    "join_completed_wo_to_bom_material_stats": re.compile(
        r"(?i)(?:completed work orders).*(?:material)|material.*completed"
    ),
    "correlate_high_vote_count_to_rec_ratings": re.compile(
        r"(?i)(?:vote count|votes).*(?:rating|rated)"
    ),
    "correlate_high_vote_count_to_rec_genres": re.compile(
        r"(?i)(?:vote count|votes).*(?:genre)"
    ),
    "correlate_cast_after_year_to_rec_titles": re.compile(
        r"(?i)(?:cast|acted|acting).*(?:after|released|credit|titles)"
    ),
    "correlate_rec_directors_to_neoflix_people": re.compile(
        r"(?i)(?:director|directed).*(?:gender|person|people|match)"
    ),
    "correlate_movies_writers_to_rec_titles": re.compile(
        r"(?i)(?:wrote|writing credit|writers).*(?:acted|acting|cast|titles)"
    ),
    "correlate_movies_producers_to_rec_ratings": re.compile(
        r"(?i)(?:produced|producer).*(?:rate|rating|viewer)"
    ),
    "correlate_movies_reviewed_to_rec_ratings": re.compile(
        r"(?i)(?:person review|written review|reviewed titles).*(?:rate|rating|viewer)"
        r"|(?:viewer rating)"
    ),
    "correlate_followed_people_to_rec_titles": re.compile(
        r"(?i)(?:follows|followed|follow list).*(?:acted|acting|credits|titles)"
    ),
    "correlate_movies_tagline_to_rec_plot": re.compile(
        r"(?i)(?:tagline|tagged).*(?:plot)"
    ),
    "correlate_high_vote_movies_to_rec_runtime": re.compile(
        r"(?i)(?:votes).*(?:runtime|budget|countries)"
    ),
    "correlate_movies_directors_to_rec_bio": re.compile(
        r"(?i)(?:director|directed).*(?:born|birthplace|death|biograph)"
    ),
    "correlate_rated_titles_to_neoflix_keywords": re.compile(
        r"(?i)(?:rated|recommended at least|viewer).*(?:keyword)"
    ),
    "correlate_rated_titles_to_neoflix_companies": re.compile(
        r"(?i)(?:rated|viewer).*(?:compan|produced)"
    ),
    "correlate_neoflix_videos_to_rec_ratings": re.compile(
        r"(?i)(?:episode|video).*(?:rating|rate)"
    ),
    "correlate_neoflix_cast_to_rec_titles": re.compile(
        r"(?i)(?:cast|streaming).*(?:acting|acted|credits)"
    ),
    "correlate_neoflix_collections_to_rec_ratings": re.compile(
        r"(?i)(?:collection|franchise|collected).*(?:rating|rate)"
    ),
    "correlate_neoflix_writers_to_rec_directing": re.compile(
        r"(?i)(?:writer|writing crew).*(?:direct)"
    ),
    "correlate_neoflix_popularity_to_rec_genres": re.compile(
        r"(?i)(?:popularity|popular).*(?:genre)"
    ),
    "correlate_work_centers_to_stations": re.compile(
        r"(?i)(?:work center|station|site).*(?:capacity|station|site)"
    ),
    "correlate_development_products_to_operations_by_name": re.compile(
        r"(?i)(?:development).*(?:operation)"
    ),
    "correlate_prod_named_products_to_bom_revisions": re.compile(
        r"(?i)(?:work orders).*(?:revision|status)|(?:revision|status).*(?:work orders)"
    ),
    "correlate_bom_named_products_to_work_orders_by_name": re.compile(
        r"(?i)(?:work orders).*(?:product|status|quantity)|(?:named products|catalog products).*(?:work order)"
    ),
    "correlate_bom_named_products_to_operations_by_name": re.compile(
        r"(?i)(?:named products|catalog products|matching products).*(?:operation)|(?:operations).*(?:product)"
    ),
    "correlate_bom_materials_to_batches_by_label": re.compile(
        r"(?i)(?:material).*(?:batch)|(?:batch).*(?:material)"
    ),
    "union_count_products": re.compile(
        r"(?i)(?:how many products|products are (?:defined|recorded)|product count|product definitions)"
    ),
    "union_active_products_completed_work_orders": re.compile(
        r"(?i)(?:active products|completed work orders|products.*work orders)"
    ),
    "union_count_material_inventory": re.compile(
        r"(?i)(?:how many.*material|material batches|materials and batches|material and batch counts)"
    ),
    "union_count_facility_sites": re.compile(
        r"(?i)(?:work centers|production stations|facility|operational sites)"
    ),
    "union_sample_material_inventory": re.compile(
        r"(?i)(?:material names|batch types|bill-of-materials.*production)"
    ),
    "join_material_inventory": re.compile(
        r"(?i)(?:material.*batch|batch.*material|unit cost|material type)"
    ),
    "join_facility_sites": re.compile(
        r"(?i)(?:work center|production station|site label|location code|capacity)"
    ),
    "correlate_active_bom_to_consumed_batches": re.compile(
        r"(?i)(?:active bill-of-materials.*batch|material batch.*consumed|consumed.*batch)"
    ),
    "join_products_by_name": re.compile(
        r"(?i)(?:share a name|same name|revision level.*description)"
    ),
    "join_active_bom_products": re.compile(
        r"(?i)(?:active products|revision level.*description|matching records)"
    ),
    "correlate_active_bom_to_work_orders": re.compile(
        r"(?i)(?:active products.*work[- ]orders?|work[- ]orders?.*active products|"
        r"bills? of materials)"
    ),
    "correlate_completed_wo_to_bom_products": re.compile(
        r"(?i)(?:completed work orders|matching product|revision)"
    ),
    "correlate_in_progress_wo_to_bom_materials": re.compile(
        r"(?i)(?:in[- ]progress|materials|unit cost)"
    ),
    "correlate_development_bom_to_operations": re.compile(
        r"(?i)(?:development|manufacturing operations|operation name)"
    ),
    "correlate_high_priority_wo_to_bom": re.compile(
        r"(?i)(?:priority.*work orders|work orders.*priority)"
    ),
    "correlate_high_priority_wo_to_bom_materials": re.compile(
        r"(?i)(?:priority.*work orders|work orders.*priority|materials|unit cost)"
    ),
    "correlate_high_quantity_wo_to_bom": re.compile(
        r"(?i)(?:quantity|units|work orders.*(?:least|more|≥|>=))"
    ),
    "correlate_high_quantity_wo_to_bom_materials": re.compile(
        r"(?i)(?:quantity|units|materials|unit cost)"
    ),
    "correlate_pending_wo_to_bom_products": re.compile(
        r"(?i)(?:pending work orders|status pending|still pending)"
    ),
    "correlate_due_before_wo_to_bom_products": re.compile(
        r"(?i)(?:due before|due date|upcoming due|due soon)"
    ),
    "correlate_pending_high_priority_wo_to_bom": re.compile(
        r"(?i)(?:pending.*priority|priority.*pending)"
    ),
    "correlate_in_progress_high_quantity_wo_to_materials": re.compile(
        r"(?i)(?:in[- ]progress.*quantity|quantity.*in[- ]progress|materials)"
    ),
}


def tier_from_row(row: dict[str, Any]) -> CrossDbTier | None:
    tier = row_metadata_dict(row).get("tier")
    if tier in ("union", "join", "correlate"):
        return tier  # type: ignore[return-value]
    approx = str(row.get("approximation_tier") or "")
    if "join" in approx:
        return "join"
    if "correlate" in approx:
        return "correlate"
    if "union" in approx:
        return "union"
    return None


def template_id_from_row(row: dict[str, Any]) -> str | None:
    template_id = row_metadata_dict(row).get("template_id")
    return str(template_id) if template_id else None


def question_duplicate_fingerprint(row: dict[str, Any]) -> tuple[Any, ...]:
    """Supervision dedup key (template + alignment + question + sub-cyphers)."""
    return row_supervision_fingerprint(row)


def question_matches_sub_cypher_semantics(row: dict[str, Any]) -> bool:
    """True when every filter/year token in the question appears in some sub-cypher."""
    question = str(row.get("question") or "")
    if not question:
        return True

    dec = row.get("phase2_decomposition")
    if not isinstance(dec, dict):
        return False
    subs = dec.get("sub_cyphers")
    if not isinstance(subs, dict) or not subs:
        return True

    cyphers = [str(cypher) for cypher in subs.values()]
    for question_pat, cypher_pat in _FILTER_SEMANTICS:
        if not question_pat.search(question):
            continue
        if not any(cypher_pat.search(cypher) for cypher in cyphers):
            return False
    return True


def question_matches_template(row: dict[str, Any]) -> bool:
    question = str(row.get("question") or "").strip()
    if not question:
        return False

    if question_has_procedural_meta(question, row):
        return False

    if _SINGLE_DB_BOTH_PEOPLE.search(question):
        return False

    template_id = template_id_from_row(row)
    if template_id:
        if template_id == "union_count_persons" and _UNION_COUNT_PERSONS_EXCLUDE.search(
            question
        ):
            return False
        if template_id.startswith("correlate_high_priority_wo_to_bom_p") or (
            template_id.startswith("correlate_high_priority_p")
            and template_id != "correlate_high_priority_wo_to_bom"
        ):
            pattern = _TEMPLATE_QUESTION.get("correlate_high_priority_wo_to_bom")
            if pattern is not None:
                return bool(pattern.search(question))
        if template_id.startswith("correlate_high_priority_wo_to_materials_p") or template_id.startswith(
            "correlate_high_priority_materials_p"
        ):
            pattern = _TEMPLATE_QUESTION.get("correlate_high_priority_wo_to_bom_materials")
            if pattern is not None:
                return bool(pattern.search(question))
        if template_id.startswith("correlate_high_quantity_wo_to_bom_q"):
            pattern = _TEMPLATE_QUESTION.get("correlate_high_quantity_wo_to_bom")
            if pattern is not None:
                return bool(pattern.search(question))
        if template_id.startswith("correlate_high_quantity_wo_to_materials_q"):
            pattern = _TEMPLATE_QUESTION.get("correlate_high_quantity_wo_to_bom_materials")
            if pattern is not None:
                return bool(pattern.search(question))
        if template_id.startswith("correlate_due_before_wo_to_bom_d"):
            pattern = _TEMPLATE_QUESTION.get("correlate_due_before_wo_to_bom_products")
            if pattern is not None:
                return bool(pattern.search(question))
        if template_id.startswith("correlate_pending_high_priority_wo_p") or template_id.startswith(
            "correlate_pending_high_priority_p"
        ):
            pattern = _TEMPLATE_QUESTION.get("correlate_pending_high_priority_wo_to_bom")
            if pattern is not None:
                return bool(pattern.search(question))
        if template_id.startswith("correlate_in_progress_high_quantity_wo_to_materials_q"):
            pattern = _TEMPLATE_QUESTION.get(
                "correlate_in_progress_high_quantity_wo_to_materials"
            )
            if pattern is not None:
                return bool(pattern.search(question))
        if template_id == "correlate_high_priority_wo_to_bom":
            return bool(
                re.search(
                    r"(?i)(?:priority.*work orders|work orders.*priority)",
                    question,
                )
            )
        if template_id.startswith("correlate_high_vote_movies_v"):
            pattern = _TEMPLATE_QUESTION.get("correlate_high_vote_movies_to_rec_ratings")
            if pattern is not None:
                return bool(pattern.search(question))
        if template_id.startswith("correlate_movie_actors_y") or template_id.startswith(
            "correlate_movie_actors_to_rec_titles_y"
        ):
            pattern = _TEMPLATE_QUESTION.get("correlate_movie_actors_to_rec_titles")
            if pattern is not None:
                return bool(pattern.search(question))
        if template_id.startswith("correlate_high_vote_movies_to_rec_ratings_v"):
            pattern = _TEMPLATE_QUESTION.get("correlate_high_vote_movies_to_rec_ratings")
            if pattern is not None:
                return bool(pattern.search(question))
        if template_id.startswith("correlate_high_vote_movies_to_rec_runtime_v"):
            pattern = _TEMPLATE_QUESTION.get("correlate_high_vote_movies_to_rec_runtime")
            if pattern is not None:
                return bool(pattern.search(question))
        if template_id.startswith("correlate_high_vote_movies_to_rec_genres_v"):
            pattern = _TEMPLATE_QUESTION.get("correlate_high_vote_movies_to_rec_genres")
            if pattern is not None:
                return bool(pattern.search(question))
        if template_id.startswith("correlate_released_after_year_to_rec_genres_y"):
            pattern = _TEMPLATE_QUESTION.get("correlate_released_after_year_to_rec_genres")
            if pattern is not None:
                return bool(pattern.search(question))
        if template_id.startswith("correlate_released_after_year_to_rec_ratings_y"):
            pattern = _TEMPLATE_QUESTION.get("correlate_released_after_year_to_rec_ratings")
            if pattern is not None:
                return bool(pattern.search(question))
        if template_id.startswith("correlate_high_vote_count_to_rec_ratings_v"):
            pattern = _TEMPLATE_QUESTION.get("correlate_high_vote_count_to_rec_ratings")
            if pattern is not None:
                return bool(pattern.search(question))
        if template_id.startswith("correlate_high_vote_count_to_rec_genres_v"):
            pattern = _TEMPLATE_QUESTION.get("correlate_high_vote_count_to_rec_genres")
            if pattern is not None:
                return bool(pattern.search(question))
        if template_id.startswith("correlate_cast_after_year_to_rec_titles_y"):
            pattern = _TEMPLATE_QUESTION.get("correlate_cast_after_year_to_rec_titles")
            if pattern is not None:
                return bool(pattern.search(question))
        pattern = _TEMPLATE_QUESTION.get(template_id)
        if pattern is None:
            for name, pat in _TEMPLATE_QUESTION.items():
                if template_id.endswith("_" + name) or template_id.endswith(name):
                    pattern = pat
                    break
        if pattern is not None:
            return bool(pattern.search(question))
    return False


def _normalize_union_subcypher(cypher: str) -> str:
    normalized = _SOURCE_DOMAIN_TAG.sub("'DOMAIN' AS source_domain", str(cypher))
    return re.sub(r"\s+", " ", normalized).strip().lower()


def question_union_parallel_duplicate_sample(row: dict[str, Any]) -> bool:
    """True when every shard runs the same LIMIT sample (concat doubles the cap)."""
    template_id = template_id_from_row(row) or ""
    if template_id.startswith(
        (
            "union_sample_movie_titles",
            "union_sample_titles_and_genres",
            "union_sample_material_inventory",
            "union_materials_work_orders",
        )
    ):
        return True
    if tier_from_row(row) != "union":
        return False
    if template_id.startswith("union_count"):
        return False
    dec = row.get("phase2_decomposition") or {}
    subs = dec.get("sub_cyphers")
    if not isinstance(subs, dict) or len(subs) < 2:
        return False
    normed = [_normalize_union_subcypher(c) for c in subs.values()]
    if len(set(normed)) != 1:
        return False
    return "limit" in normed[0]


def question_union_limit_wording_mismatch(row: dict[str, Any]) -> bool:
    """True when NL promises a total cap but merge runs LIMIT on every shard."""
    if question_union_parallel_duplicate_sample(row):
        question = str(row.get("question") or "")
        return bool(_AT_MOST_TOTAL_LIMIT.search(question))
    return False


_TIER_QUESTION: dict[CrossDbTier, re.Pattern[str]] = {
    "union": re.compile(
        r"(?i)(?:\bhow many\b|\bcount\b|\blist\b|\bsample\b|\bname up to\b|"
        r"\bheadcount\b|\btotals?\b|\bwhat are the\b|\bshow\b)"
    ),
    "join": re.compile(
        r"(?i)(?:share(?:s|d)? (?:a|the same)|same (?:name|title|label|genre)|"
        r"matching|birth year|biograph|appears in both|common|joint|paired|"
        r"\bfor\b|\bhow many\b|\bwhich\b|\baverage\b|\bcount\b|"
        r"bills? of materials|work[- ]orders?)"
    ),
    "correlate": re.compile(
        r"(?i)(?:\bfor\b|\bamong\b|\bwhich\b|\bwhere\b|\bwith\b|\bhaving\b|\bwhose\b|\bthat\b|"
        r"\b(?:priority|active|completed|released|votes?|rated|rating|genre|director|sku|"
        r"pending|due|high|low|filter|reference|matching|link|list)\b)"
    ),
}


def is_llm_cross_db_row(row: dict[str, Any]) -> bool:
    meta = row_metadata_dict(row)
    if meta.get("generation_method") == "llm":
        return True
    template_id = meta.get("template_id")
    return isinstance(template_id, str) and template_id.startswith("llm_")


def is_seed_cross_db_row(row: dict[str, Any]) -> bool:
    meta = row_metadata_dict(row)
    if meta.get("generation_method") == "seed":
        return True
    template_id = meta.get("template_id")
    return isinstance(template_id, str) and template_id.startswith("seed_")


def is_schema_enum_row(row: dict[str, Any]) -> bool:
    meta = row_metadata_dict(row)
    if meta.get("generation_method") == "schema_enum":
        return True
    template_id = meta.get("template_id")
    return isinstance(template_id, str) and template_id.startswith("enum_")


def question_matches_tier(row: dict[str, Any]) -> bool:
    """Tier-based NL check for LLM-generated cross-domain rows."""
    question = str(row.get("question") or "").strip()
    if not question:
        return False
    if question_has_procedural_meta(question, row):
        return False
    tier = tier_from_row(row)
    if tier is None:
        return False
    if tier == "join" and _SINGLE_DB_BOTH_PEOPLE.search(question):
        return False
    if tier == "union" and _CROSS_SOURCE_DOMAINS.search(question):
        return False
    pattern = _TIER_QUESTION.get(tier)
    if pattern is None or not pattern.search(question):
        return False
    if tier == "union" and re.search(r"(?i)\bhow many\b|\bcount\b", question):
        if _UNION_COUNT_PERSONS_EXCLUDE.search(question):
            return False
    return True


_NL_LABEL_NOUNS = {
    "BomVersion": "bills of materials",
    "BillOfMaterials": "bills of materials",
}


def cross_db_tier_nl_hints(
    *,
    tier: CrossDbTier,
    schemas: dict[str, Schema],
    source_domains: tuple[str, ...] | list[str],
) -> dict[str, Any]:
    """NL constraints aligned with ``validate_cross_db_question`` for LLM prompts."""
    labels: set[str] = set()
    for schema in schemas.values():
        labels.update(schema.node_labels)
    humanized = {
        label: _NL_LABEL_NOUNS.get(label, humanize_plural(label))
        for label in sorted(labels)
    }
    return {
        "tier": tier,
        "humanized_entity_nouns": humanized,
        "tier_question_phrasing": {
            "union": (
                "Ask to count entities or list/sample names across the combined result. "
                "Use How many / count / list / sample / name up to …"
            ),
            "join": (
                "Ask one analytic question that needs a filter from one schema and a "
                "return from the other (e.g. active products → work-order counts). "
                "Do not say matching records or name the two databases."
            ),
            "correlate": (
                "Ask to filter entities in one graph and find related entities in the other. "
                "Use For / Where / With / priority / active / released / matching …"
            ),
        },
        "merge_hints_by_tier": {
            "union": "merge_spec.type is concat or sequential_inner_join",
            "join": "merge_spec.type is sequential_inner_join with keys",
            "correlate": (
                "merge_spec.type is propagate_filter; consumer sub_cypher uses "
                "the propagate placeholder"
            ),
        },
        "never_in_question": [
            "domain aliases or database/catalog/graph names (see source_domains — Cypher keys only)",
            "routing like 'from the BOM database', 'use db A and db B', 'each catalog'",
            "join-key jargon (structure version, structure id, version records)",
            "raw Cypher node labels (use humanized_entity_nouns; BomVersion is 'bills of materials')",
            "relationship type tokens (DIRECTED, ACTED_IN, CONSUMES, etc.)",
            "the propagate placeholder token",
            "stacked duplicate phrases or template placeholders",
        ],
        "ok_in_question": [
            "everyday domain words: bill of materials, work orders, products, materials",
        ],
        "sub_cypher_domain_keys": list(source_domains),
    }


def validate_cross_db_question(
    row: dict[str, Any],
    *,
    seen_fingerprints: set[tuple[Any, ...]] | None = None,
    seen_question_text: QuestionDedupSet | None = None,
    reject_duplicate_questions: bool = False,
) -> str | None:
    """Return a rejection reason when the question is unsuitable for the row template."""
    question = str(row.get("question") or "")
    artifact = question_nl_template_artifact(question)
    if artifact:
        return artifact
    leak = validate_question_supervision_hiding(row)
    if leak and not is_seed_cross_db_row(row):
        return leak
    dup = question_dedup_reject_reason(row, seen_question_text)
    if dup:
        return dup
    if reject_duplicate_questions or seen_fingerprints is not None:
        fp = question_duplicate_fingerprint(row)
        if seen_fingerprints is not None and fp in seen_fingerprints:
            return "question_duplicate_fingerprint"
    if question_union_parallel_duplicate_sample(row):
        return "question_union_parallel_duplicate_sample"
    if question_union_limit_wording_mismatch(row):
        return "question_union_limit_wording_mismatch"
    if is_seed_cross_db_row(row):
        question_dedup_register(row, seen_question_text)
        if seen_fingerprints is not None:
            seen_fingerprints.add(question_duplicate_fingerprint(row))
        return None
    if (
        is_llm_cross_db_row(row)
        or is_schema_enum_row(row)
    ):
        if not question_matches_tier(row):
            return "question_tier_mismatch"
    elif not question_matches_template(row):
        return "question_template_mismatch"
    if not question_matches_sub_cypher_semantics(row):
        return "question_filter_sub_cypher_mismatch"
    question_dedup_register(row, seen_question_text)
    if seen_fingerprints is not None:
        seen_fingerprints.add(question_duplicate_fingerprint(row))
    return None
