A full build (`run-ingestion --reset`, or without the doc-status registry) that built no text unit fails before it
writes (exit 1). It completed: the indexing stage alone under a mistyped `--pipeline-id` left the stored texts and a
build record without a methodology, so every query was refused; and a reset whose remaining documents are all
quarantined forgot the removed ones while their text stayed in the index.
