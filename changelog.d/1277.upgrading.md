An index namespace whose entity names hold the Turkish dotted capital `İ` (U+0130) has those entities under ids
the new fold no longer makes (*Changed*): rebuild it (`run-ingestion --reset`, or `indexing.reset: true`). An
incremental run does not re-key them: it would add each such name again under its new id beside the old one.
A namespace without such a name keeps every id.
