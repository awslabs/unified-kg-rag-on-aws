With a guardrail and `observability.capture_content` on, an MCP tool's span no longer records a question before the
guardrail has seen it: a question it blocked or masked went to the tracing backend as asked. The `kg_rag.query` span
under it has the question as screened.
