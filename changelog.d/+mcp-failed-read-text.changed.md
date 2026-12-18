The MCP tools `kg_search` and `kg_answer` name a query that failed because a store read it needed failed: the tool
error reads `[failure] A store read this query needed failed and it found no context ...` instead of the generic
"The call failed with an unexpected error", so an agent can tell a store fault from a bug. The class stays `failure`
and the text names no index or endpoint; the server log names the failed reads.
