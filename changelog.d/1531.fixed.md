Summary tree: the length a summary is asked for no longer depends on the script of its texts. It was counted on the
texts with the unit of the index language, so an English index (`processing.translation.source_language` left at `en`)
over untranslated Chinese, Japanese or Thai texts asked for a summary of a few words, over Korean for less than half
of the usual length, and a Japanese, Chinese or Korean index over English texts for three times what
`max_summary_tokens` holds. The rate is now that of the index language itself. Stored summaries are kept while their
cluster and settings stay: change `indexing.summary_tree.max_summary_tokens` (`301` for `300` is enough) to have the
next run write them all again, with no other language model call (under `summary_tree.refresh: on_reset`, the next
reset).
