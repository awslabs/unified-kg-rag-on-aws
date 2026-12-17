The three accepted `orjson` advisories (PYSEC-2026-4403, -4405, -4406) give the dependency path the lock has now:
`langsmith` takes `meteorjson`, which fixes them, and `orjson` comes only with the `eval` extra, through
`langgraph-sdk`, whose LangGraph Platform client nothing here imports. A test fails when an accepted advisory's reason
does not name every locked package that depends on it.
