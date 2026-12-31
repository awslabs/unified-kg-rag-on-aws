Incremental runs: a community report the vector store failed to delete is no longer counted as deleted. It stays
flagged outdated and listed in the build record, and the next run deletes it; before, it stayed in the index for good,
stating what the removed documents said, and the run did not report it.
