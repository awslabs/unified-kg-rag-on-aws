`run-eval`: the interval of the `abstention/precision` delta resamples groups of linked questions
(`metadata.question_group`, set by `prepare-benchmark musique`), as every other metric's does. It resampled single
questions, so it was too narrow and a `--fail-if` on it could report a difference that is noise.
