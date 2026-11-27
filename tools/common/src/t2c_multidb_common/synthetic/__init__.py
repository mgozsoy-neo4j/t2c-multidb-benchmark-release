"""Template-based synthetic multi-db question/Cypher generation from partition plans."""

# Keep this module free of heavy imports so validate/materialize can load
# synthetic.cross_db.* without pulling in generate → dataset_validate → runner.
