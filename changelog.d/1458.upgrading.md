An incremental `run-ingestion` whose user cannot read a source file now completes with exit 0 and counts the file in
`files_failed`, where it stopped with exit 1 (*Breaking changes*). If a scheduler relies on that exit code, check
`files_failed` in the JSON output, or pass `--max-failure-rate 0`, which exits 1 when any file or document failed
([exit codes](docs/reference/exit-codes-and-json.md)).
