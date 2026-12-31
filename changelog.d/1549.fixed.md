`DataIngestionPipeline(...)` refuses a config whose chunk sizes do not go together before any model call. Set by
assignment, which checks one field at a time (a `min_chunk_size` under `chunk_overlap`), they failed at indexing,
after the extraction was paid for.
