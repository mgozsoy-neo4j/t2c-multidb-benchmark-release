"""Cross-source-domain helpers.

Keep this package init lightweight in the public release so evaluation and
database setup code can import `synthetic.cross_db.neo4jlabs.runner` without
pulling in the full synthetic generation stack.
"""

__all__: list[str] = []
