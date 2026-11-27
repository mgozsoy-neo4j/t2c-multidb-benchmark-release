"""Neo4j Labs demo database aliases (text2cypher-2024v1)."""

from __future__ import annotations

NEO4JLABS_DEMO_URI = "neo4j+s://demo.neo4jlabs.com"
NEO4JLABS_PROVIDER = "neo4jlabs_demo"
NEO4JLABS_ALIAS_PREFIX = "neo4jlabs_demo_db_"

# database_reference_alias → Neo4j database name (session database + auth user/password).
NEO4JLABS_ALIAS_TO_DB_NAME: dict[str, str] = {
    "neo4jlabs_demo_db_movies": "movies",
    "neo4jlabs_demo_db_companies": "companies",
    "neo4jlabs_demo_db_network": "network",
    "neo4jlabs_demo_db_recommendations": "recommendations",
    "neo4jlabs_demo_db_bluesky": "bluesky",
    "neo4jlabs_demo_db_buzzoverflow": "buzzoverflow",
    "neo4jlabs_demo_db_fincen": "fincen",
    "neo4jlabs_demo_db_gameofthrones": "gameofthrones",
    "neo4jlabs_demo_db_grandstack": "grandstack",
    "neo4jlabs_demo_db_eoflix": "neoflix",
    "neo4jlabs_demo_db_neoflix": "neoflix",
    "neo4jlabs_demo_db_northwind": "northwind",
    "neo4jlabs_demo_db_offshoreleaks": "offshoreleaks",
    "neo4jlabs_demo_db_openstreetmap": "openstreetmap",
    "neo4jlabs_demo_db_stackoverflow2": "stackoverflow2",
    "neo4jlabs_demo_db_twitch": "twitch",
    "neo4jlabs_demo_db_twitter": "twitter",
    "neo4jlabs_demo_db_stackoverflow": "stackoverflow",
}

DEFAULT_HF_DATASET = "neo4j/text2cypher-2024v1"
DEFAULT_HF_SPLIT = "test"


def is_neo4jlabs_alias(alias: str) -> bool:
    return alias in NEO4JLABS_ALIAS_TO_DB_NAME or alias.startswith(NEO4JLABS_ALIAS_PREFIX)


def resolve_neo4jlabs_db_name(alias_or_db: str) -> str | None:
    """Map ``database_reference_alias`` or raw db name to Neo4j session database."""
    if alias_or_db in NEO4JLABS_ALIAS_TO_DB_NAME:
        return NEO4JLABS_ALIAS_TO_DB_NAME[alias_or_db]
    if alias_or_db in NEO4JLABS_ALIAS_TO_DB_NAME.values():
        return alias_or_db
    if alias_or_db.startswith(NEO4JLABS_ALIAS_PREFIX):
        stem = alias_or_db[len(NEO4JLABS_ALIAS_PREFIX) :]
        if stem in ("eoflix", "neoflix"):
            return "neoflix"
        return stem
    return None
