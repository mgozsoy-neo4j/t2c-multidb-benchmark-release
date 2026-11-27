"""Schema -> NetworkX graph for partitioning."""

from __future__ import annotations

import networkx as nx

from t2c_multidb_common.data_types import Schema


def schema_to_networkx_graph(schema: Schema) -> nx.Graph:
    """Undirected NetworkX graph: nodes = labels, edges = relationships.

    Each edge gets ``capacity=1`` so ``nx.minimum_cut`` and similar capacity-driven
    algorithms work without surprises. Multiple relationships between the same pair
    of labels accumulate capacity.
    """
    g = nx.Graph()
    for label in schema.node_labels:
        g.add_node(label)
    for r in schema.relationships:
        if g.has_edge(r.source, r.target):
            g.edges[r.source, r.target]["capacity"] += 1
        else:
            g.add_edge(r.source, r.target, capacity=1)
    return g
