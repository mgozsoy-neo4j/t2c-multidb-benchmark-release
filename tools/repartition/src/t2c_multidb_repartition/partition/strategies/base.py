"""Strategy interface."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any, Protocol

import networkx as nx

from t2c_multidb_common.data_types import MultiDbShard


class SplitStrategy(Protocol):
    """Partition a schema graph into a list of shards (one per logical DB)."""

    def apply(self, graph: nx.Graph) -> list[MultiDbShard]: ...


def make_shards(
    communities: Iterable[Iterable[Any]],
    *,
    drop_empty: bool = True,
) -> list[MultiDbShard]:
    """Build sequential ``db_{i}`` shards from communities of node labels.

    Members are stringified (NetworkX nodes are typed as ``Any``); ``shard_id``
    indices are dense (skipping empty communities when ``drop_empty=True``).
    """
    shards: list[MultiDbShard] = []
    for community in communities:
        members = frozenset(str(n) for n in community)
        if drop_empty and not members:
            continue
        shards.append(MultiDbShard(shard_id=f"db_{len(shards)}", member_nodes=members))
    return shards
