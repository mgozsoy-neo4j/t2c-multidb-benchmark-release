"""Extract label hyperedges from query corpora (one set per Cypher query)."""

from __future__ import annotations

from collections.abc import Iterable

from t2c_multidb_common.data_types import InputSingleDbSample, NodeLabel
from t2c_multidb_repartition.schema_ops.routing import CYPHER_LABEL_RE


def query_label_sets(
    corpus: Iterable[InputSingleDbSample],
    cypher_key: str = "cypher",
) -> list[frozenset[NodeLabel]]:
    """One ``frozenset`` of ``:Label`` references per query; empty queries omitted."""
    sets: list[frozenset[NodeLabel]] = []
    for ex in corpus:
        cypher = ex.raw.get(cypher_key)
        if not isinstance(cypher, str) or not cypher:
            continue
        labels = frozenset(CYPHER_LABEL_RE.findall(cypher))
        if labels:
            sets.append(labels)
    return sets
