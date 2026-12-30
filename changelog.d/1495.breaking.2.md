The Python names 0.4.0 deprecated are gone: `RAGInput.suffix` (use `RAGInput.namespace`), `RAGInput.enable_thinking`
(`RAGInput.effort`), `ainvoke(on_answer_chunk=...)` of `GraphRAGChain` (the `AnswerChunk` events of
`aquery_events()`), `unified_kg_rag.TransientRetryConfig` (`RetryPolicy`), the `suffix=` keyword of
`describe_namespace` and `export_graph` and the `index_value` attribute of the document parsing configuration
(`namespace`). The first three are refused with an error that names the replacement, and so is a `run-eval` dataset
item whose `metadata` sets `suffix` or `enable_thinking`.
