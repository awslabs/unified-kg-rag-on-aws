`run-mcp-server --transport streamable-http` (and `build_mcp_app`) answers `GET /ping` with 200
`{"status": "Healthy"}` before any other check: with `--trusted-identity-header`, the health checks of AgentCore
Runtime, which carry no caller's header, were refused (401) and the runtime never became ready. Every other request,
the MCP endpoint included, is checked as before. The [MCP guide](docs/guides/mcp.md#http-and-remote-deployment) now
covers AgentCore Runtime: a trusted identity header there is not a verified identity (AgentCore forwards the client's
copy and names no caller), the image needs `run-mcp-server` as its `CMD`, and AgentCore's own log groups have no
retention or key.
