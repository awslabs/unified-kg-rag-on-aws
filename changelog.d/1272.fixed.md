An Ollama or OpenAI-compatible model server's requests count in `sent_requests` and its HTTP 429 answers in
`throttled_requests` (and `query_throttled_requests`, `llm_throttles_<stage>`), each request its client sends, a
resend included, as Bedrock's are: a throttled local deployment showed `throttled_requests: 0` beside its failed
calls.
