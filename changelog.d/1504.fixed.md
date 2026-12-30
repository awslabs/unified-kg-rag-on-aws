An incremental run under a pipeline id that is used again, over a corpus that had moved since, could complete
without most of its documents. A run resumed from the cached parse of an earlier one, with `indexing.reset` for
example, read the unchanged files at their old path and removed from the index each one it did not find there, with
`files_failed` 0. It reads them in its own source directory now. An unchanged file that can no longer be read when
the run needs its text stops the run before it writes, naming the file, where the document was removed. If an index
lost documents this way, run once with a new pipeline id.
