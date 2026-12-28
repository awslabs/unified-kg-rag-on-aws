`files_failed`, and so `run-ingestion --max-failure-rate` and the `DocumentsNotIndexed` alarm, now count a
pre-parsed `Document` JSON without text on every run (*Fixed*). If your export writes one for a document it found
no text in, leave the file out of the corpus.
