"""Dataset shapes."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import AliasChoices, BaseModel, ConfigDict, Field, model_validator


# =============================================================================
#  Type aliases
# =============================================================================
#
# All `str` at runtime — the names exist so readers (and type checkers) can
# tell a node label apart from a shard ID.

NodeLabel = str           # e.g. "Person", "Movie"
ShardId = str             # e.g. "db_0", "db_1"
RelationshipType = str    # e.g. "ACTED_IN"

# The whole synonym-groups structure for one schema: each canonical label maps
# to the full list of equivalent labels (canonical included). JSON shape::
#
#     {"Budget": ["Budget", "Payment"], "Person": ["Person", "Actor"]}
SynonymGroup = dict[NodeLabel, list[NodeLabel]]

# Partition-internal structural aliases.
ShardPair = frozenset[ShardId]            # unordered pair of cross-shard-linked shards
LabelPair = frozenset[NodeLabel]          # unordered pair of related labels


# =============================================================================
#  Schema (shared across all pipeline phases)
# =============================================================================

class SchemaRelationship(BaseModel):
    """Typed schema-level edge between two node labels."""

    model_config = ConfigDict(frozen=True)

    source: NodeLabel
    target: NodeLabel
    type: RelationshipType | None = None


class Schema(BaseModel):
    """Structured graph schema: node labels + typed relationships between labels.

    ``synonym_groups`` maps each **canonical label** to the full tuple of label
    names that refer to the same conceptual entity (canonical included). Labels
    in the same group are treated as different names for the same conceptual
    entity, which lets shards be connected via synonym groups (no duplication)
    instead of duplicating labels via cross-shard links. JSON shape::

        "synonym_groups": {"Budget": ["Budget", "Payment"], "Person": ["Person", "Actor"]}
    """

    model_config = ConfigDict(frozen=True)

    node_labels: tuple[NodeLabel, ...]
    relationships: tuple[SchemaRelationship, ...]
    synonym_groups: SynonymGroup = Field(default_factory=dict)
    # Optional maps from prepare_data / schema.txt (property names only).
    node_properties: dict[NodeLabel, tuple[str, ...]] = Field(default_factory=dict)
    node_property_types: dict[NodeLabel, dict[str, str]] = Field(default_factory=dict)
    relationship_properties: dict[RelationshipType, tuple[str, ...]] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _check_relationship_endpoints(self) -> "Schema":
        labels = set(self.node_labels)
        for rel in self.relationships:
            if rel.source not in labels:
                raise ValueError(
                    f"relationship references undeclared source label {rel.source!r}; "
                    f"add it to node_labels"
                )
            if rel.target not in labels:
                raise ValueError(
                    f"relationship references undeclared target label {rel.target!r}; "
                    f"add it to node_labels"
                )
        return self

    @model_validator(mode="after")
    def _check_synonym_groups(self) -> "Schema":
        labels = set(self.node_labels)
        owner: dict[NodeLabel, NodeLabel] = {}
        for canonical, members in self.synonym_groups.items():
            if canonical not in members:
                raise ValueError(
                    f"synonym group {canonical!r} must include itself in its members: {members!r}"
                )
            if len(members) < 2:
                raise ValueError(
                    f"synonym group {canonical!r} must have at least 2 members: {members!r}"
                )
            for member in members:
                if member not in labels:
                    raise ValueError(
                        f"synonym group {canonical!r} references undeclared label "
                        f"{member!r}; add it to node_labels"
                    )
                if member in owner and owner[member] != canonical:
                    raise ValueError(
                        f"label {member!r} appears in multiple synonym groups: "
                        f"{owner[member]!r} and {canonical!r}"
                    )
                owner[member] = canonical
        return self


# =============================================================================
#  Input (raw single-db dataset before partitioning)
# =============================================================================

# Text schema (schema.txt) or structured ``{node_labels, relationships}``.
InputSchemaPayload = str | dict[str, Any]


class InputSingleDbRow(BaseModel):
    """One input JSON object (e.g. text2gql_test_all.json row).

    **Required:** ``question``, ``schema`` (text or structured), ``cypher``.

    **Optional (typed):** ``instance_id`` (common on TuGraph / AT2G exports).

    **Optional (any other keys):** e.g. ``database_reference_alias``,
    ``database``, ``data_source``, ``difficulty`` — stored via ``extra="allow"``
    and readable from ``model_extra`` / ``raw``.
    """

    model_config = ConfigDict(extra="allow", populate_by_name=True)

    question: str
    graph_schema: InputSchemaPayload = Field(alias="schema")
    cypher: str
    instance_id: str | None = None

    def extra_field(self, key: str) -> Any | None:
        """Return an optional passthrough field (not part of the core trio)."""
        return (self.model_extra or {}).get(key)

    def database_name(self, database_key: str | None = None) -> str | None:
        """Resolve the logical database id for grouping / logging."""
        if database_key:
            if database_key == "instance_id":
                return self.instance_id
            value = self.extra_field(database_key)
            return value if isinstance(value, str) and value else None
        for key in ("database_reference_alias", "database"):
            value = self.extra_field(key)
            if isinstance(value, str) and value:
                return value
        return None


class InputSingleDbFieldMap(BaseModel):
    """JSON keys used to read raw input rows.

    ``graph_schema`` is the key holding the structured graph schema; the attribute
    is named ``graph_schema`` (not ``schema``, which would shadow a pydantic method)
    while the on-disk JSON key is still ``"schema"`` via the alias.

    ``database`` is an optional JSON key name for multi-db grouping (e.g.
    ``"database": "finance"`` or ``"database_reference_alias"`` on TuGraph rows).
    When ``None`` the input is treated as a single database.
    """

    model_config = ConfigDict(frozen=True, populate_by_name=True)

    question: str = "question"
    graph_schema: str = Field(default="schema", alias="schema")
    ground_truth_cypher: str = "cypher"
    database: str | None = None


class InputSingleDbSample(BaseModel):
    """One row of the input dataset."""

    model_config = ConfigDict(populate_by_name=True)

    row: InputSingleDbRow = Field(validation_alias=AliasChoices("row", "raw"))

    @classmethod
    def from_raw(cls, data: dict[str, Any]) -> "InputSingleDbSample":
        return cls.model_validate({"row": InputSingleDbRow.model_validate(data)})

    @classmethod
    def minimal(cls, *, cypher: str, **fields: Any) -> "InputSingleDbSample":
        """Build a row with placeholder ``question`` / ``schema`` (tests, metrics)."""
        payload: dict[str, Any] = {
            "question": "",
            "schema": {"node_labels": [], "relationships": []},
            "cypher": cypher,
            **fields,
        }
        return cls.from_raw(payload)

    @property
    def raw(self) -> dict[str, Any]:
        """Row as a plain dict (for partition I/O and passthrough to output)."""
        return self.row.model_dump(mode="json", by_alias=True)


class InputSingleDbDataset(BaseModel):
    """A collection of input rows + dataset-level meta."""

    samples: list[InputSingleDbSample]
    meta: dict[str, Any] = Field(default_factory=dict)


# =============================================================================
#  Partition (sharding result; hand-off blob from `partition` to `enrich`)
# =============================================================================

class MultiDbShard(BaseModel):
    """A subset of node labels carved out of the full schema (= one logical DB)."""

    model_config = ConfigDict(frozen=True)

    shard_id: ShardId
    member_nodes: frozenset[NodeLabel]


class PartitionLayout(BaseModel):
    """Hand-off blob between the ``partition`` and ``enrich`` steps.

    Serialized to ``partition_plan.json`` (schema + shards + per-shard schemas;
    no input rows). Input rows are written separately to ``partitioned_input.json``
    at enrich time, or supplied from the original input path.
    ``overall_graph_schema`` is the full database schema.
    On-disk JSON key for the schema is ``"schema"`` (via the alias).

    Set ``overlapping_shards=True`` for relationship-based partitions where
    nodes are intentionally shared across shards as join keys. The disjoint
    check is skipped and the enrich step uses a different renderer that
    assigns each relationship to exactly one shard without borrowing.
    """

    model_config = ConfigDict(populate_by_name=True)

    shards: list[MultiDbShard]
    samples: list[InputSingleDbSample]
    overall_graph_schema: Schema = Field(alias="schema")
    overlapping_shards: bool = False
    meta: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _check_shard_members_disjoint(self) -> "PartitionLayout":
        """Each node label must belong to at most one shard (unless overlapping_shards)."""
        if self.overlapping_shards:
            return self
        owner: dict[NodeLabel, ShardId] = {}
        for shard in self.shards:
            for node in shard.member_nodes:
                if node in owner:
                    raise ValueError(
                        f"node label {node!r} assigned to both "
                        f"{owner[node]!r} and {shard.shard_id!r}"
                    )
                owner[node] = shard.shard_id
        return self


# =============================================================================
#  Enrich output (per-row enriched multi-db training/eval data)
# =============================================================================

CrossShardOverlapKind = Literal["duplicate_label", "synonym_group"]


class CrossShardOverlap(BaseModel):
    """One conceptual entity referenced from more than one shard.

    - ``duplicate_label`` — the same label string appears in multiple shards.
    - ``synonym_group`` — declared equivalent labels are split across shards.
    """

    model_config = ConfigDict(frozen=True)

    kind: CrossShardOverlapKind
    equivalent_labels: list[NodeLabel]
    shard_ids: list[ShardId]
    label_by_shard: dict[ShardId, NodeLabel]


class OutputMultiDbSample(BaseModel):
    """One enriched training/eval row (JSON-serializable).

    The full schema is *not* duplicated per row — it lives once in the train
    dataset's ``meta.schema`` block. Each row only carries its per-shard slices
    and routing info.
    """

    question: str
    ground_truth_cypher: str | None
    target_related_shard_ids: list[ShardId]
    database_schemas: dict[ShardId, Schema]
    cross_shard_overlaps: list[CrossShardOverlap] = Field(default_factory=list)
