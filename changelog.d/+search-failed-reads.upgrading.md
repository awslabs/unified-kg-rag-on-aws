Scripts that read `run-rag --mode search`'s exit code, MCP clients of `kg_search` and callers of the Python
`search`: a search that found no results after a store read it needed had failed now fails, exit 1, error class
`failure`, `error_type` `RetrievalFailedError` (*Changed*), where it succeeded with no results. Read it as the failed
answer of the same store outage: the log names the failed reads; an empty search now means every read answered.
