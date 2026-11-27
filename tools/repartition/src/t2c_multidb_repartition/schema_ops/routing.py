"""Resolve labels (and Cypher ``:Label`` references) to surviving shards."""

from __future__ import annotations

import re

from t2c_multidb_common.data_types import (
    MultiDbShard,
    NodeLabel,
    Schema,
    ShardId,
)

# Matches ``:Label`` references in a Cypher string.
CYPHER_LABEL_RE = re.compile(r":([A-Za-z_][A-Za-z0-9_]*)")


def _candidate_shardids_for_label(
    label: NodeLabel,
    label_2_primary_shardid: dict[NodeLabel, ShardId],
    shardid_2_schema: dict[ShardId, Schema] | None,
    sorted_shardids: list[ShardId] | None,
) -> list[ShardId]:
    """All surviving shards that can answer for ``label``, in id-sorted order.

    Routing is **rendered-schema-based**: a shard can answer for a label iff
    that label appears in the shard's rendered ``node_labels`` — whether as a
    native member or as a borrowed cross-shard endpoint. Borrowed labels
    arrive together with the cross-shard relationship that bridges them, so
    a shard whose rendered schema declares both endpoints + the relationship
    is self-sufficient for queries over those endpoints.

    Special case: when ``shardid_2_schema`` is ``None`` (pre-enrich call from
    ``multi_db_fraction``), there are no rendered schemas to consult, so the
    function falls back to the native primary — the only shard that's
    guaranteed to know the label at that point.
    """
    if shardid_2_schema is None:
        primary = label_2_primary_shardid.get(label)
        return [primary] if primary is not None else []
    sids = sorted_shardids if sorted_shardids is not None else sorted(shardid_2_schema)
    return [sid for sid in sids if label in shardid_2_schema[sid].node_labels]


def route_labels_to_shardids(
    labels: set[NodeLabel],
    label_2_primary_shardid: dict[NodeLabel, ShardId],
    shardid_2_schema: dict[ShardId, Schema] | None,
    sorted_shardids: list[ShardId] | None = None,
) -> set[ShardId]:
    """Greedy min-set routing: cover a set of labels with as few shards as possible.

    Candidate-shard generation is **rendered-schema-based**: any surviving
    shard whose rendered ``node_labels`` declares a label (natively or as a
    borrowed cross-shard endpoint) is a valid home for that label. A shard
    whose schema covers all labels in a query — including their connecting
    relationship — can answer that query locally.

    Two passes so an ambiguous label can reuse a shard already committed by
    an unambiguous one:

    - Pass 1 — labels with a single candidate (only one surviving shard
      carries the label in its rendered schema). Locked in.
    - Pass 2 — labels with multiple candidates (label appears in 2+ rendered
      schemas: either as native + borrowed, or as borrowed-in-multiple after
      a pruned primary). For each, prefer a candidate already in the routed
      set; otherwise fall back to the sorted-first candidate.

    Greedy, not optimal: true min-cover is NP-hard. In practice the pass-2
    set is small and the greedy answer matches the optimum for realistic
    cases. Pass-2 labels are sorted before iteration for deterministic
    tie-breaking.

    When ``shardid_2_schema`` is ``None`` (pre-enrich call from
    ``multi_db_fraction``) candidates fall back to the native primary, since
    no rendered schemas exist yet to consult.
    """
    if sorted_shardids is None and shardid_2_schema is not None:
        sorted_shardids = sorted(shardid_2_schema)
    routed: set[ShardId] = set()
    ambiguous: list[tuple[NodeLabel, list[ShardId]]] = []
    for label in labels:
        candidates = _candidate_shardids_for_label(
            label, label_2_primary_shardid, shardid_2_schema, sorted_shardids
        )
        if not candidates:
            continue
        if len(candidates) == 1:
            routed.add(candidates[0])
        else:
            ambiguous.append((label, candidates))
    for _label, candidates in sorted(ambiguous):
        chosen = next((sid for sid in candidates if sid in routed), candidates[0])
        routed.add(chosen)
    return routed


def route_shards(
    cypher: str | None,
    shards: list[MultiDbShard],
    shardid_2_schema: dict[ShardId, Schema],
    *,
    label_2_synonyms: dict[NodeLabel, list[NodeLabel]],
    label_2_primary_shardid: dict[NodeLabel, ShardId],
) -> list[ShardId]:
    """Compute the shards a Cypher query touches; populates each enriched row's
    ``target_related_shard_ids`` field.

    Called only *after* partitioning is done — never used to decide the
    partition itself. The two consumers are:

    - ``build_train_examples`` (enrich phase): annotates each output row
      with the list of shards its ground-truth Cypher actually touches.
    - ``multi_db_fraction`` (partition-quality metric): counts the fraction
      of input queries that *become* genuinely multi-shard under the current
      partition. Used to score a partition, not to drive it.

    Algorithm:

    - Find every ``:Label`` reference in ``cypher`` via ``CYPHER_LABEL_RE``.
    - Expand each match to its full synonym group.
    - Resolve the whole label set to shards in one pass via
      ``route_labels_to_shardids`` — greedy min-set over rendered-schema
      coverage. A label is "in" a shard if it appears in that shard's
      rendered ``node_labels``, native or borrowed; ``label_2_primary_shardid``
      is consulted only on the pre-enrich path where rendered schemas don't
      exist yet.
    - Emit in ``shards`` declaration order for deterministic output.

    Parameters:

    - ``cypher`` — the query text. ``None``, empty, or no ``:Label`` match
      yields ``[]``. The caller chooses the fallback —
      ``build_train_examples`` treats an empty result as "route to every
      surviving shard" (safer than dropping the example).
    - ``shards`` — the layout's shards, used *only* to order the output list.
    - ``shardid_2_schema`` — the *post-pruning* per-shard schemas.
    - ``label_2_synonyms`` and ``label_2_primary_shardid`` — precomputed once
      by the caller so this stays a fast per-example loop.
    """
    if not cypher:
        return []
    cypher_labels: set[NodeLabel] = set(CYPHER_LABEL_RE.findall(cypher))
    if not cypher_labels:
        return []

    labels_to_route = set(cypher_labels)
    for label in cypher_labels:
        if label in label_2_synonyms:
            labels_to_route.update(label_2_synonyms[label])

    routed_shardids = route_labels_to_shardids(
        labels_to_route, label_2_primary_shardid, shardid_2_schema
    )
    return [shard.shard_id for shard in shards if shard.shard_id in routed_shardids]


def route_partition_union(
    cypher: str | None,
    shards: list[MultiDbShard],
    shardid_2_schema: dict[ShardId, Schema],
    *,
    label_2_synonyms: dict[NodeLabel, list[NodeLabel]],
    label_2_primary_shardid: dict[NodeLabel, ShardId],
) -> list[ShardId]:
    """All partitions whose rendered schema declares any ``:Label`` in the Cypher.

    Unlike :func:`route_shards` (greedy min-cover for metrics / legacy train rows),
    this lists every surviving shard that carries at least one query label — the
    intended semantics for ``multidb_dataset.json`` ``partitions``.
    """
    if not cypher:
        return []
    cypher_labels: set[NodeLabel] = set(CYPHER_LABEL_RE.findall(cypher))
    if not cypher_labels:
        return []

    labels_to_route: set[NodeLabel] = set(cypher_labels)
    for label in cypher_labels:
        if label in label_2_synonyms:
            labels_to_route.update(label_2_synonyms[label])

    sorted_sids = sorted(shardid_2_schema)
    touched: set[ShardId] = set()
    for label in labels_to_route:
        touched.update(
            _candidate_shardids_for_label(
                label, label_2_primary_shardid, shardid_2_schema, sorted_sids
            )
        )
    return [shard.shard_id for shard in shards if shard.shard_id in touched]


def native_partitions_for_cypher(
    cypher: str | None,
    shards: list[MultiDbShard],
    *,
    label_2_synonyms: dict[NodeLabel, list[NodeLabel]],
    label_2_primary_shardid: dict[NodeLabel, ShardId],
) -> list[ShardId]:
    """Partition ids where query labels are **natively** assigned (not borrowed copies).

    Used to decide true cross-partition queries: ASSET-only stays on one native
    home even if ASSET also appears as a borrowed label on another partition.
    """
    if not cypher:
        return []
    cypher_labels: set[NodeLabel] = set(CYPHER_LABEL_RE.findall(cypher))
    if not cypher_labels:
        return []

    labels_to_route: set[NodeLabel] = set(cypher_labels)
    for label in cypher_labels:
        if label in label_2_synonyms:
            labels_to_route.update(label_2_synonyms[label])

    touched_native: set[ShardId] = set()
    for label in labels_to_route:
        primary = label_2_primary_shardid.get(label)
        if primary is not None:
            touched_native.add(primary)
    return [shard.shard_id for shard in shards if shard.shard_id in touched_native]
