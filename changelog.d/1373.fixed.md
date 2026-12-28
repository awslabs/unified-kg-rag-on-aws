A pre-parsed `Document` JSON that gives no text (an OCR that found nothing, say), or that has an `error_info`, no
longer deletes what its document had indexed: the run counts it as a failed file, with a WARNING naming it, and an
incremental run keeps the document, as it does for a source file that parses to no text. Next to another changed
document it was deleted with `files_failed` 0 and recorded as processed; with no other change the run failed at
`text_chunking`. A file without text beside one that gives text of the same source is a blank page, and no failure
([Keep the corpus in place](./docs/guides/incremental.md#keep-the-corpus-in-place)). Invisible characters alone (a
byte-order mark, a zero-width space) are no text either: a source file that holds nothing else is a failed file,
and `insert_documents` refuses such a text as empty. It replaced what the document had indexed.
