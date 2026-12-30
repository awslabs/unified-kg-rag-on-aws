An incremental `run-ingestion` no longer exits 1 when it cannot read a source file. A file without read permission, or
one file whose name is not valid UTF-8 (even a photo's), stopped every run, the second without saying which file. Such
a file now follows the rule of a folder that cannot be listed: the run names it in a WARNING, counts it in
`files_failed`, keeps the documents it gave as they are stored, indexes the rest and exits 0; only a full build stops
before it writes ([Keep the corpus in place](docs/guides/incremental.md#keep-the-corpus-in-place)). A file no loader
reads (the photo) is left out.
