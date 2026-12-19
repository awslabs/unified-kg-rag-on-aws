`indexing.opensearch.vector_search.engine` is read in any case and stored lowercase at load. OpenSearch builds a
lucene index for `Lucene` or `LUCENE`, but every rule keyed on the engine name compared it lowercase, so with a
capitalised name the lucene HNSW ceilings were skipped (`ef_search: 20000` loaded and failed every query; an
`ef_construction` or `m` above Lucene's limits failed the first document write), `vector_mode` and `compression_level`
were refused as needing the lucene or faiss engine, and the retriever's lucene kNN `k` (at least `ef_search`) fell
back to the hits requested, which lowers recall with no warning.
