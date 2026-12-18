A search (`run-rag --mode search`, the MCP tool `kg_search`, the Python `search` and `asearch`) that found no results
while a store read it needed had failed now fails as an answer does (`RetrievalFailedError`, error class `failure`,
exit 1, a `kg_search` error result) instead of returning no results with exit 0, `status: completed` and the read
only in `degraded`: with the vector store answering HTTP 500 to every search, an agent read the outage as an empty
corpus slice. The error's message no longer says to retry the query, which its class (`retryable: false`) does not
promise. See Upgrading.
