A store request that failed is no longer read as an empty answer in two places. `global` (and `auto` routed to it)
told a store outage from a namespace without community reports by a probe whose failed request the retriever answered
with no hits, so with every report search failing it declined `no_reports`, exit 0, with the advice to ingest with
GraphRAG; it now fails as the other strategies do (`RetrievalFailedError`, error class `failure`, exit 1), and
`no_reports` means the store answered that it holds none. A hybrid search (the default `search_type`) whose kNN or
lexical request alone failed dropped the hits of the one that answered, so a kNN-only fault (a k-NN circuit breaker)
left the query without that index's evidence; it now ranks the answered request's hits alone and records the failed
one as a degraded `retrieval` step.
