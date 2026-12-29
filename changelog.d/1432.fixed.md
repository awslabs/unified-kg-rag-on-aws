An error of an OpenAI-compatible server that sends the HTTP status as its error code (vLLM) names the status once
with openai 3 (`BadRequestError, HTTP 400`, not `BadRequestError 400, HTTP 400`).
