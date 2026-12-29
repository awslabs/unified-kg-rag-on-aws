On Neptune and Gremlin Server, a `structured` question whose graph query runs past its time limit falls back
(`timeout`) also when `search.structured.store_timeout_seconds` is as long as `search.store_timeout_seconds` or
longer. The query failed instead (`StoreTimeoutError`), as the client stopped waiting before the server stopped
the query: the server's limit is now at most 90% of `search.store_timeout_seconds`.
