An incremental run under a pipeline id that is used again deleted the stored documents of a file it could not
parse, when the corpus had gone back to an earlier state: the parse of that state came from the stage cache, and
the list of failed files from the last run, in which the file had parsed. The two are cached together now, so the
file keeps what it gave before, and `files_failed` and `total_files_failed` count the files of the corpus the run
read.
