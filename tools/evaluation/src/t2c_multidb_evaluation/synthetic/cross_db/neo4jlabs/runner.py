"""Execute Cypher against Neo4j Labs demo databases (per-db credentials)."""

from __future__ import annotations

from typing import Any

from t2c_multidb_common.synthetic.cross_db.neo4jlabs.constants import (
    NEO4JLABS_DEMO_URI,
    resolve_neo4jlabs_db_name,
)

JsonRecord = dict[str, Any]


class Neo4jLabsRunner:
    """``CypherRunner`` adapter: ``database`` may be alias or raw db name."""

    def __init__(
        self,
        *,
        uri: str = NEO4JLABS_DEMO_URI,
        sleep_seconds: float = 0.0,
        query_timeout_s: float = 30.0,
    ) -> None:
        self._uri = uri
        self._sleep_seconds = sleep_seconds
        self._query_timeout_s = query_timeout_s
        self._drivers: dict[str, Any] = {}

    @classmethod
    def connect(
        cls,
        *,
        uri: str = NEO4JLABS_DEMO_URI,
        sleep_seconds: float = 0.0,
        query_timeout_s: float = 30.0,
    ) -> Neo4jLabsRunner:
        runner = cls(
            uri=uri,
            sleep_seconds=sleep_seconds,
            query_timeout_s=query_timeout_s,
        )
        runner.verify_connectivity()
        return runner

    def verify_connectivity(self) -> None:
        driver = self._driver_for("movies")
        driver.verify_connectivity()

    def close(self) -> None:
        for driver in self._drivers.values():
            driver.close()
        self._drivers.clear()

    def __enter__(self) -> Neo4jLabsRunner:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()

    def db_name_for(self, alias_or_db: str) -> str:
        db = resolve_neo4jlabs_db_name(alias_or_db)
        if db is None:
            raise ValueError(f"unknown Neo4j Labs alias or database: {alias_or_db!r}")
        return db

    @staticmethod
    def auth_for(db_name: str) -> tuple[str, str]:
        return db_name, db_name

    def _driver_for(self, alias_or_db: str) -> Any:
        db_name = self.db_name_for(alias_or_db)
        if db_name not in self._drivers:
            try:
                from neo4j import GraphDatabase
            except ImportError as exc:
                raise ImportError("neo4j driver required: uv sync --extra neo4j") from exc
            user, password = self.auth_for(db_name)
            self._drivers[db_name] = GraphDatabase.driver(
                self._uri,
                auth=(user, password),
            )
        return self._drivers[db_name]

    def run(self, database: str, cypher: str) -> list[JsonRecord]:
        import time

        db_name = self.db_name_for(database)
        driver = self._driver_for(database)
        try:
            from neo4j import Query
        except ImportError as exc:
            raise ImportError("neo4j driver required: uv sync --extra neo4j") from exc
        with driver.session(database=db_name) as session:
            result = session.run(
                Query(cypher, timeout=self._query_timeout_s)  # pyright: ignore[reportArgumentType]
            )
            rows = [dict(rec) for rec in result]
        if self._sleep_seconds > 0:
            time.sleep(self._sleep_seconds)
        return rows

    def extract_structured_schema(self, alias_or_db: str) -> dict[str, Any]:
        db_name = self.db_name_for(alias_or_db)
        driver = self._driver_for(alias_or_db)
        try:
            from neo4j_graphrag.schema import get_structured_schema
        except ImportError as exc:
            raise ImportError(
                "neo4j-graphrag required for live schema extraction: "
                "uv sync --extra neo4j"
            ) from exc
        return get_structured_schema(driver)

    def extract_prompt_schema(self, alias_or_db: str, *, sample: int = -1) -> str:
        """Return the base, non-enhanced GraphRAG schema text."""
        db_name = self.db_name_for(alias_or_db)
        driver = self._driver_for(alias_or_db)
        try:
            from neo4j_graphrag.schema import get_schema
        except ImportError as exc:
            raise ImportError(
                "neo4j-graphrag required for live schema extraction: "
                "uv sync --extra neo4j"
            ) from exc
        return get_schema(
            driver,
            is_enhanced=False,
            database=db_name,
            sanitize=False,
            sample=sample,
        )
