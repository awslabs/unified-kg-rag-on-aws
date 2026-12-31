The package no longer accepts releases of its direct dependencies with an advisory that a later release fixes; a pip
install kept such a release where it was present. Required now: `pypdf` 7.2.0 (GHSA-vxwm-8m4v-3m2w, memory use of a
crafted PDF), `lxml` 6.1.0, `aiohttp` 3.14.4, `langsmith` 0.8.18 and `python-dotenv` 1.2.2, or later; with the
`console` extra `python-multipart` 0.0.31, with `otel` the three `opentelemetry` packages at 1.45.2, and with `eval`
`datasets` 5.0.1.
