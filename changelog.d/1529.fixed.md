`run-ingestion --enabled-stages` with `document_parsing` and `indexing` but not `document_loading` is refused before
any model call (exit 2) while the doc-status registry is on. With `--reset` it completed, but the registry did not
know the texts it stored: the next run stored each a second time, and removing a document left its first copy in the
index.
