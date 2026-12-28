Without the `document_parsing` stage, a source given by several `Document` JSON files that record its path (one
per page, say) was compared by its last file alone: an edit to another file, one added before it and one removed
were never indexed, however often the run was repeated. Every file of the source counts now. While one of them
cannot be read, the source stays as it is stored and a WARNING says so, instead of losing that file's text
([Keep the corpus in place](./docs/guides/incremental.md#keep-the-corpus-in-place)). The first run after the
upgrade indexes each such source once more.
