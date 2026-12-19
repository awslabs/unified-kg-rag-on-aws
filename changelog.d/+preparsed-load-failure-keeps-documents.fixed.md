An incremental run over pre-parsed `Document` JSON files (a run without `document_parsing`) no longer deletes the
document of a file that fails to load when its JSON records a source path under the corpus root (`file_path`, as when
the JSON files sit next to the files they were parsed from). Such a document is keyed by that path, but a failed file
was kept under the JSON file's own path only, so a file that was no longer JSON, or no valid `Document`, lost its
document's graph, text units and record in a run that completed. A failed file now also keeps the document its
recorded source path keys. One that records no source path (not JSON, no `file_path`) keeps every stored document
keyed by a recorded source path while it is unread, with a WARNING naming it, and the next run that reads it deletes
the documents that are gone ([Keep the corpus in place](docs/guides/incremental.md#keep-the-corpus-in-place)).
