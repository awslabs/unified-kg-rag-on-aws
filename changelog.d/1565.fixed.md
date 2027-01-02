An incremental run that deletes or changes a document also deletes the stored model answers of the community reports
that were written from its text. They stayed in the extraction store, the removed text with them, until the next full
build (in 0.3.0 and 0.4.0 too). The next run that removes or changes a document deletes the ones earlier runs left
under the current report settings; `indexing.reset: true` drops them all. A reset after restoring a deleted document
asks the model for its reports again. What else may hold deleted text, and until when: [Caches and
prefixes](docs/operations.md#caches-and-prefixes).
