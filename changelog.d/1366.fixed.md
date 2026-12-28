A removal that was interrupted (a deletion, or a reset that left the document out) is finished by the next run
even when that run cannot read every file. The run after it kept what was left of a document whose file was back
in the corpus but failed to load, as it keeps the document of any file that fails, so queries read entities and
relationships of text that was gone. A WARNING names the documents, and one whose file is back is indexed once a
run reads it ([Keep the corpus in place](./docs/guides/incremental.md#keep-the-corpus-in-place)).
