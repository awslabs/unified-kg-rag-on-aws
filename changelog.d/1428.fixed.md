`charset-normalizer` 3.4.2 or later is required. With 3.4.0 or 3.4.1, which an installer kept where they were
present, a short text file in CP949 (Korean) was read as other characters without an error: 15 of 20 files of
one sentence, none with 3.4.2. If you ingested such files with an older release, upgrade it and ingest them
again.
