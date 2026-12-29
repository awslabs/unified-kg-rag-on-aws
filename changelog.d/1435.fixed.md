A query on an OpenAI-compatible server whose answer stream fails with a `server_error` event before any answer text
is retried, as one the server refuses with HTTP 503 is. It failed at once, and with the client library's own error
class, not a `LanguageModelError`, as a stream that fails so after answer text did.
