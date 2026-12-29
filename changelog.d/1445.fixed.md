A corpus in a language without a profile is no longer taken for one in a profiled language. Such a text holds a few
words of one, so a Polish corpus was warned of as Portuguese under `processing.translation.source_language: pl` and
told to set `pt` under the default `en`, and `run-prompt-tuning` wrote `pt` into its configuration; Swedish and Czech
ones likewise. A language is named only when a tenth of the words are its function words. An English corpus under `pl`
is still warned of; a corpus of tables, which holds few such words in any language, may not be.
