Neptune: a connection lost, or a caller refused, in a read of the ingestion side (stored entities, relationships and
communities, the checks before a write, the graph census, the visualization data) keeps its error class:
`store_unreachable`, which may be retried, or `configuration`. It was reported as `failure`, not retryable. Where a
run removes documents, a read lost in the middle of the removal may still end the stage with `failure`.
