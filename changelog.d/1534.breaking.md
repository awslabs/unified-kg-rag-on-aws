The configuration keys 0.3.0 and 0.4.0 ignored with a WARNING are unknown keys: a file, a `UKR__` variable or a
`Config(...)` that sets one fails (exit 2), naming the key; with `--allow-unknown-keys` it is ignored, with a WARNING.
None had an effect in either release, so delete each. Where something else does the job, the table names it:
| Key | Instead |
|---|---|
| `aws.bedrock.guardrail.apply_to` | none: the guardrail screens the question and the answer |
| `aws.dynamodb.billing_mode` | none: the table is on-demand; for another mode create it yourself (`aws.dynamodb.create_table_if_missing: false`) |
| `cache.chunking` | none |
| `evaluation.langchain_metrics` | `evaluation.ragas_metrics` with `answer_correctness` |
| `evaluation.warm_up_query` | none: always on |
| `fixing` | `models.roles.fixing` for its model; always on |
| `graph.analysis` (`statistics.calculate_*`) | none |
| `graph.community_detection.auto_resolution` (`_candidates`, `_max_nodes`) | `graph.community_detection.resolution` |
| `graph.visualization.enabled`, `embedding_method`, `embeddings`, `layout`, `layout_method` | the `run-visualization` command |
| `graph.visualization.centrality.calculate_closeness`, `calculate_eigenvector`, `eigenvector_max_iter`, `eigenvector_tol` | none |
| `indexing.cross_run_merge` | none: always on |
| `indexing.opensearch.persist_embedding_cache`, `embedding_cache_s3_key` | `providers.doc_status.enabled` (incremental runs) |
| `models.roles.global_reduce`, `search.global_search.reduce_with_llm`, `search.global_search.map_reduce_model_id` | none: `global` makes no reduce call |
| `search.fusion.method` | none: always `rrf` |
| `search.lightrag_search.structured_keyword_output` | none |
| `search.reranking.enabled` | `providers.rerank.kind` (`none` turns reranking off) |
