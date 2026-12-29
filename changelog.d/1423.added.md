`global` search says what it does not see: the text that no community report covers, such as a one-line note
that shares no entity with another one. The build record counts those text units and their documents
(`report_coverage`), `run-ingestion` and `run-describe` print the count (also in their JSON), and a `global`
answer carries it (`uncovered_text_units` in the JSON of `run-rag` and the console and in the MCP `kg_answer`
result; a line after the answer in `run-rag`'s text). A namespace that an earlier version built says it after
the next run that writes its build record; nothing is indexed again. A vector store of your own implements
`StoreInspection.read_report_coverage` to count it
([Retrieval](docs/concepts/retrieval.md#what-global-does-not-see)).
