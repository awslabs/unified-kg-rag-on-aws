A query that fails because a store read it needed failed and it has no context no longer says it found no context:
`RetrievalFailedError` reads `A store read the query needed failed (kNN search on <index>: <error>) and it has no
context`, and a hybrid search whose kNN or lexical request alone failed names that half (`kNN search on <index>`,
`lexical search on <index>`) in its degraded `retrieval` step and in that message. With a kNN-only fault (a k-NN
circuit breaker), `global` over more community reports than `search.global_search.max_reports_per_level` maps the
reports the lexical half found; when its map kept no point of them, the query failed with "Retrieval found no
context", which pointed at the corpus rather than at the failed kNN search.
