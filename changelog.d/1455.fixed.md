`run-prompt-tuning` and `prepare-benchmark assertions` read a source directory as ingestion does. Both passed over a
folder they could not list without a word; tuning skipped a `.txt` or `.md` file that is not UTF-8 (a CP949 or
Windows-1252 file, which ingestion reads), and the benchmark read it with replacement characters. Each now names in a
WARNING what it could not read. `prepare-benchmark assertions` also generates from every format `run-ingestion`
parses, not only from `.txt` and `.md`.
