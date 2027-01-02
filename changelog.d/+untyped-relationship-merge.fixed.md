Relationship resolution, incremental merging, derivation, and storage writers now share one helper for untyped and
whitespace-only relationship types so they map to `RELATED_TO`. Previously `RelationshipResolver` normalized empty
types to `""` while `derive()` keyed them under `related_to`, leaving untyped and `RELATED_TO` edges split during
resolution and silently dropping one edge's weight, lineage, and description in `derive()`. Whitespace-only types also
failed to fall back to `RELATED_TO` in `relationship_key`, `derive()`, `neptune_codec.relationship_label`, and
`OpenSearchIndexer._prepare_relationship_doc`.
