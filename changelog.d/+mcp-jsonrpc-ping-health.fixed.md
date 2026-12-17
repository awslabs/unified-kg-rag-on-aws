With `--trusted-identity-header`, `run-mcp-server --transport streamable-http` (and `build_mcp_app`) serves a
header-less `POST /mcp` whose body is one JSON-RPC `ping` (no params), AgentCore Runtime's MCP health ping, which
was refused (401) so the runtime never became ready. Any other request, a batch holding a ping included, still needs
the header.
