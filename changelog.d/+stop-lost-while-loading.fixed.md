A stop (SIGTERM) that arrives while `run-console`, the HTTP MCP server or another CLI is still loading ends it. Python
could drop the stop inside an import, and the process then ran on until a second signal, or for 100 seconds.
