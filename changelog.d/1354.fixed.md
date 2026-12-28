A `DataIngestionPipeline.delete_documents` call under a pipeline id an earlier deletion used
(`PipelineConfig(pipeline_id=...)`, or its `pipeline_id` argument) deleted nothing and returned `COMPLETED` with
one document deleted: it resumed the earlier deletion instead. When that one had been interrupted, the call
finished it, so a document inserted again since then was deleted and the one named was kept. Each call now
deletes the documents it names. One that leaves out a document an interrupted call under its id was changing logs
a WARNING naming it, and an interrupted deletion is retried under `PipelineConfig(pipeline_id=...)` as under the
argument, where it raised `DocumentNotFoundError` for the documents already deleted
([Documents from memory](./docs/guides/python-library.md#documents-from-memory)).
