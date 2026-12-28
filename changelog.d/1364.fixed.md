A folder of the source directory that the run could not list (no read permission, a network mount that went away)
was passed over without a word, and the files below it read as removed: an incremental run deleted what they had
given, and a full build replaced the index without them, both with `files_failed` 0. An incremental run now keeps
those documents as they are stored, names the folder in a WARNING and counts it in `files_failed`, and a full
build stops before it writes ([Keep the corpus in place](./docs/guides/incremental.md#keep-the-corpus-in-place)).
A folder of a seed graph or of an ontology that cannot be listed fails the load, where what it states was dropped,
and `run-ingestion --estimate` names the folders it did not count.
