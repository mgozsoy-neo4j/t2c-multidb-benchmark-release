"""Query-hypergraph capability clustering.

Treats each workload query as a hyperedge over ``:Label`` mentions. Builds a
**label co-occurrence graph** (edge weight = number of queries containing both
labels), then runs Louvain modularity on that graph to infer latent reasoning
domains.

Labels that never co-occur with another label in the corpus are **attached**
to a schema neighbor's community using structural ``capacity`` on the schema
graph passed to ``apply``.

This optimizes for *query-answering capability* (labels that reason together
in practice) rather than raw schema connectivity alone.
"""

from __future__ import annotations

import logging
from collections.abc import Iterable
from dataclasses import dataclass, field
from itertools import combinations

import networkx as nx
from networkx.algorithms import community as nx_community

from t2c_multidb_common.data_types import MultiDbShard, NodeLabel
from t2c_multidb_repartition.partition.strategies.base import make_shards
from t2c_multidb_repartition.partition.strategies.louvain import _cap_shards
from t2c_multidb_repartition.partition.query_hyperedges import query_label_sets

log = logging.getLogger(__name__)


def build_label_cooccurrence_graph(
    schema_nodes: Iterable[NodeLabel],
    hyperedges: list[frozenset[NodeLabel]],
) -> nx.Graph:
    """Undirected graph: nodes = labels, edge capacity = query co-occurrence count."""
    g = nx.Graph()
    for node in schema_nodes:
        g.add_node(node)
    for query_labels in hyperedges:
        for u, v in combinations(sorted(query_labels), 2):
            if g.has_edge(u, v):
                g.edges[u, v]["capacity"] += 1
            else:
                g.add_edge(u, v, capacity=1)
    return g


def _labels_with_cooccurrence(hyperedges: list[frozenset[NodeLabel]]) -> set[NodeLabel]:
    paired: set[NodeLabel] = set()
    for query_labels in hyperedges:
        if len(query_labels) < 2:
            continue
        paired.update(query_labels)
    return paired


def _attach_orphan_labels(
    communities: list[set[NodeLabel]],
    schema_graph: nx.Graph,
    hyperedges: list[frozenset[NodeLabel]],
) -> list[set[NodeLabel]]:
    """Merge labels with no co-occurrence pair into a neighbor's community."""
    paired = _labels_with_cooccurrence(hyperedges)
    label_to_idx: dict[NodeLabel, int] = {}
    for idx, comm in enumerate(communities):
        for label in comm:
            label_to_idx[label] = idx

    orphans = [
        str(n)
        for n in schema_graph.nodes()
        if str(n) not in paired and str(n) not in label_to_idx
    ]
    if not orphans:
        return communities

    merged = [set(c) for c in communities]
    for label in sorted(orphans):
        best_neighbor: NodeLabel | None = None
        best_weight = -1.0
        best_idx = 0
        for neighbor in schema_graph.neighbors(label):
            neighbor = str(neighbor)
            if neighbor not in label_to_idx:
                continue
            weight = float(schema_graph.edges[label, neighbor].get("capacity", 1))
            idx = label_to_idx[neighbor]
            if weight > best_weight:
                best_weight = weight
                best_neighbor = neighbor
                best_idx = idx
        if best_neighbor is None:
            merged.append({label})
            label_to_idx[label] = len(merged) - 1
        else:
            merged[best_idx].add(label)
            label_to_idx[label] = best_idx

    return merged


@dataclass
class QueryCapabilityPartitionStrategy:
    """Louvain on query co-occurrence; schema graph used for orphan attachment.

    - ``query_label_sets`` — one ``frozenset[NodeLabel]`` per query (``query_label_sets()``).
    - ``resolution`` / ``seed`` / ``max_shards`` — same semantics as ``LouvainPartitionStrategy``.
    - ``attach_orphans`` — when true (default), labels without co-occurrence in the
      workload are merged into a structurally adjacent community.
    """

    query_label_sets: list[frozenset[NodeLabel]] = field(default_factory=list)
    seed: int | None = None
    resolution: float = 1.0
    max_shards: int | None = None
    attach_orphans: bool = True

    def apply(self, graph: nx.Graph) -> list[MultiDbShard]:
        labels: list[NodeLabel] = sorted(str(n) for n in graph.nodes())
        if not labels:
            return [MultiDbShard(shard_id="db_0", member_nodes=frozenset())]

        known = set(labels)
        hyperedges = [q & known for q in self.query_label_sets if q & known]
        if not hyperedges:
            log.warning(
                "[query-capability] no query hyperedges intersect schema; "
                "falling back to schema Louvain on structural graph."
            )
            cooc = graph.copy()
        else:
            cooc = build_label_cooccurrence_graph(labels, hyperedges)
            log.info(
                "[query-capability] co-occurrence graph: %d nodes, %d edges from %d hyperedges",
                cooc.number_of_nodes(),
                cooc.number_of_edges(),
                len(hyperedges),
            )

        if cooc.number_of_edges() == 0:
            log.warning(
                "[query-capability] no co-occurrence edges (only single-label queries?); "
                "falling back to schema Louvain."
            )
            cooc = graph.copy()

        communities = nx_community.louvain_communities(
            cooc,
            weight="capacity",
            resolution=self.resolution,
            seed=self.seed,
        )
        ordered: list[set[NodeLabel]] = [set(c) for c in communities if c]
        if self.attach_orphans and hyperedges:
            ordered = _attach_orphan_labels(ordered, graph, hyperedges)

        ordered.sort(key=lambda c: (-len(c), sorted(c)))
        if self.max_shards is not None and len(ordered) > self.max_shards:
            ordered = _cap_shards(ordered, self.max_shards, graph)

        return make_shards(ordered)
