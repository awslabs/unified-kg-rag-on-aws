`run-console` and `run-mcp-server` send a small response on a kept-alive connection at once, without the 40 to
50 ms wait for the client's delayed ACK (`TCP_NODELAY` was not set): an MCP `ping` took 50 ms on loopback and
now takes 2 ms.
