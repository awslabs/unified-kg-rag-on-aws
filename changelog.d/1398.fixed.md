On an OpenAI-compatible model server, a streamed query answer that breaks before its first text is retried also with
openai 3, which a new install of the `local` extra gets. With openai 3 the query failed at once and reported the
server as unreachable. A server that accepts the connection and then drops it is no longer reported as unreachable
with either version, only one that no connection could be made to. A rejected model or setting that the server names
outside the error's `message` is again not counted against the document, and openai 3's HTTP client (`httpx2`) no
longer logs a line per request at `INFO`. The extra now declares openai (2.45.0 or later, before 4), and the lockfile
holds openai 3.74.1.
