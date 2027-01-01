Runs on Ollama (`providers.llm.kind: ollama`) that used the pipeline id of an earlier run after the model, its
temperature or a token limit changed (the console's Start keeps one pipeline id for a corpus folder): the index
holds the earlier model's answers, and a later run replaces them only for documents that change. Rebuild it with
`run-ingestion --reset --force-rebuild`, which extracts every document again. A reset drops what other corpora
indexed into the namespace.
