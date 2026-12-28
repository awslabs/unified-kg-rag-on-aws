`insert_documents` and `delete_documents` run under the pipeline id of an earlier corpus run (`run`,
`run-ingestion --pipeline-id`). They were refused (`Stage 'document_parsing', upstream of this run's enabled
stages, has not completed`), and with `PipelineConfig(force_rebuild=True)` an insertion returned `COMPLETED` and
stored nothing: insert those documents again.
