`backend: local` loads its cross-encoder reranker, `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1`, at one Hugging Face
commit (`providers.rerank.revision`). It passed no revision, so each process that loaded the reranker online got the
commit that the model repository's default branch pointed to at that moment. `providers.rerank.revision` takes a
commit (40 hex digits) for another `models.rerank`; unset, a model loads from its default branch as before. A
`backend: local` run with the preset's reranker records the commit in its `answer_settings`, so the
`retrieval_config_sha256` of its `run-eval` manifests and the `config_fingerprint` of its query audit records change.
