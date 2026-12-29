A query whose rerank call failed counts as answered without a step: in the `query_degraded` metric, in
`kg_rag.degraded` of its `kg_rag.query` span and in `degraded` of its audit record. With `bedrock:Rerank`
denied, every answer read the fused order while all three said the query was whole, so an alarm of yours on
`query_degraded` may fire after the upgrade. `metadata.degraded` does not list the reranker, whose outcome stays
in `metadata.rerank`; one that is off or could not be built does not count.
