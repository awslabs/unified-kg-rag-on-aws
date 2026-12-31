With `indexing.methodologies: [raptor]` and `processing.claim_extraction.enabled: true`, the text of a deleted or
changed document leaves the namespace. The entities extracted for the claims were written to the vector store, which
no strategy of that namespace reads, and kept the document's sentences and file name there and in the exported graph
(`export_graph`, `run-describe --output-path`). They are no longer written or exported; the claims still are, with
the names of their subject and object. A namespace built before keeps those entities until one run with
`indexing.reset: true`.
