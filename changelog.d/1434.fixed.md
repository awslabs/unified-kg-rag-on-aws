A long-lived MCP server or console on Ollama or an OpenAI-compatible server no longer stops answering after many
abandoned questions. A question left in the moment its model connection opened kept one of the client's 100
connections, and once all were taken every later question failed, on a wait for a free connection or at its deadline.
The client caps its connections no more: there is one per model call in flight, which `search.max_concurrency` bounds
in each query.
