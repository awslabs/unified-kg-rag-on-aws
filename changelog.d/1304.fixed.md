`indexing.opensearch.vector_search` refuses at load, naming the key (exit 2), the HNSW values OpenSearch refuses
later: `ef_search` below 2 (OpenSearch refuses the index setting `index.knn.algo_param.ef_search` below 2, so no
index was created) and, with the `lucene` engine, `ef_search` above 10000, `ef_construction` above 3200 and `m` above
512. `ef_search: 20000` loaded and then failed every query with OpenSearch's refusal of a kNN `k` above 10000 and
advice about the query filters; the other two failed the first document write of an ingestion. The faiss engine
takes the larger values and keeps them.
