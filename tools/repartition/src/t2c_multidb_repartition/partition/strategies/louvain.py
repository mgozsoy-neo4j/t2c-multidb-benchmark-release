"""Louvain modularity partition, with optional workload-derived edge weights.

Schema-only mode (default): edge weights come from the structural ``capacity``
attribute set by ``schema_to_networkx_graph``.

Schema + data mode: pass ``edge_frequencies`` (built with the helper below)
to down-weight frequently-queried edges, biasing cuts toward them:

    weight(edge) = capacity(edge) / (1 + alpha * freq(edge))

Heavily-queried edges get small weight → preferred cuts (multi-DB queries).
Rarely-queried edges keep their structural weight → likely intra-shard.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass

import networkx as nx
from networkx.algorithms import community as nx_community

from t2c_multidb_common.data_types import (
    InputSingleDbSample,
    LabelPair,
    MultiDbShard,
    NodeLabel,
    RelationshipType,
)
from t2c_multidb_repartition.partition.strategies.base import make_shards

TypedTriple = tuple[NodeLabel, RelationshipType, NodeLabel]

_TRIPLE_RE = re.compile(
    r"""
    \(\s*\w*\s*:\s*([A-Za-z_][A-Za-z0-9_]*)[^)]*\)   # (a:Label1) — left node
    \s*(<-|-)\s*                                     # arrow head: <- or -
    \[\s*\w*\s*:\s*([A-Za-z_][A-Za-z0-9_]*)[^\]]*\]  # [:TYPE]
    \s*(->|-)\s*                                     # arrow tail: -> or -
    \(\s*\w*\s*:\s*([A-Za-z_][A-Za-z0-9_]*)          # (b:Label2)
    """,
    re.VERBOSE,
)


def extract_typed_triples(cypher: str) -> list[TypedTriple]:
    triples: list[TypedTriple] = []
    for m in _TRIPLE_RE.finditer(cypher):
        left, _arrow_head, type_, _arrow_tail, right = m.groups()
        triples.append((left, type_, right))
    return triples


def edge_frequencies(
    corpus: Iterable[InputSingleDbSample],
    cypher_key: str = "cypher",
) -> dict[LabelPair, int]:
    """Count how often each schema edge (label-pair) is referenced across the corpus.

    Keyed by ``frozenset({source_label, target_label})`` so direction doesn't matter.
    """
    freq: dict[LabelPair, int] = {}
    for ex in corpus:
        cypher = ex.raw.get(cypher_key)
        if not isinstance(cypher, str) or not cypher:
            continue
        for left, _type, right in extract_typed_triples(cypher):
            key: LabelPair = frozenset({left, right})
            freq[key] = freq.get(key, 0) + 1
    return freq


@dataclass
class LouvainPartitionStrategy:
    """Modularity-optimizing community partition.

    The number of communities is chosen automatically. ``resolution > 1`` biases
    toward more, smaller communities; ``resolution < 1`` toward fewer, larger ones.

    Schema-only mode: leave ``edge_frequencies`` as ``None`` — structural ``capacity``
    weights drive clustering.

    Schema + data mode: pass ``edge_frequencies`` (build with ``edge_frequencies()``)
    to down-weight frequently-queried edges so cuts fall there.
    """

    seed: int | None = None
    resolution: float = 1.0
    max_shards: int | None = None
    edge_frequencies: dict[LabelPair, int] | None = None
    alpha: float = 1.0

    def apply(self, graph: nx.Graph) -> list[MultiDbShard]:
        if graph.number_of_nodes() == 0:
            return [MultiDbShard(shard_id="db_0", member_nodes=frozenset())]

        g = self._weighted_graph(graph)
        communities = nx_community.louvain_communities(
            g,
            weight="capacity",
            resolution=self.resolution,
            seed=self.seed,
        )
        ordered: list[set[NodeLabel]] = [set(c) for c in communities if c]
        ordered.sort(key=lambda c: (-len(c), sorted(c)))

        if self.max_shards is not None and len(ordered) > self.max_shards:
            ordered = _cap_shards(ordered, self.max_shards, g)

        return make_shards(ordered)

    def _weighted_graph(self, graph: nx.Graph) -> nx.Graph:
        if self.edge_frequencies is None:
            return graph
        g = graph.copy()
        for u, v, data in g.edges(data=True):
            base = float(data.get("capacity", 1))
            f = self.edge_frequencies.get(frozenset({u, v}), 0)
            g.edges[u, v]["capacity"] = base / (1.0 + self.alpha * f)
        return g


def _cap_shards(
    communities: list[set[NodeLabel]],
    max_k: int,
    graph: nx.Graph,
) -> list[set[NodeLabel]]:
    """Iteratively merge the smallest community into its most-connected neighbour."""
    while len(communities) > max_k:
        smallest_idx = min(range(len(communities)), key=lambda i: len(communities[i]))
        smallest = communities[smallest_idx]
        best_idx = -1
        best_weight = -1.0
        for i, other in enumerate(communities):
            if i == smallest_idx:
                continue
            w = _cross_weight(smallest, other, graph)
            if w > best_weight:
                best_weight = w
                best_idx = i
        if best_idx < 0 or best_weight <= 0:
            best_idx = max(
                (i for i in range(len(communities)) if i != smallest_idx),
                key=lambda i: len(communities[i]),
            )
        merged = communities[best_idx] | smallest
        communities = [
            c for i, c in enumerate(communities) if i != smallest_idx and i != best_idx
        ] + [merged]
        communities.sort(key=lambda c: (-len(c), sorted(c)))
    return communities


def _cross_weight(a: set[NodeLabel], b: set[NodeLabel], graph: nx.Graph) -> float:
    total = 0.0
    for u in a:
        for v in graph.neighbors(u):
            if v in b:
                total += float(graph.edges[u, v].get("capacity", 0.0))
    return total
