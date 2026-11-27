"""Pre-Neo4j validation gates shared by G1/G2 decomposed row execution."""

from __future__ import annotations

from typing import Any

from t2c_multidb_common.validate.cross_db_schema import (
    validate_row_monolithic_cypher_schema,
    validate_row_sub_cyphers_schema,
)
from t2c_multidb_common.validate.locality import check_locality_heuristic
from t2c_multidb_common.validate.partition_question import validate_decomposed_question
from t2c_multidb_common.validate.sub_cypher_projection import validate_row_sub_cypher_projection

PreflightFailure = tuple[str, str | None]


def preflight_decomposed_row(
    row: dict[str, Any],
    *,
    skip_locality: bool = False,
) -> PreflightFailure | None:
    """Return ``(reason, error)`` when the row fails static checks, else ``None``."""
    question_err = validate_decomposed_question(row)
    if question_err:
        return question_err, None

    schema_err = validate_row_sub_cyphers_schema(row)
    if schema_err:
        return "sub_cypher_schema", schema_err

    projection_err = validate_row_sub_cypher_projection(row)
    if projection_err:
        return "sub_cypher_return_projection", projection_err

    mono_err = validate_row_monolithic_cypher_schema(row)
    if mono_err:
        return "monolithic_cypher_schema", mono_err

    if not skip_locality:
        locality = check_locality_heuristic(row)
        if locality is not None:
            reason, detail = locality
            return reason, detail

    return None
