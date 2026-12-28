If you called `DataIngestionPipeline.delete_documents` more than once under one pipeline id with 0.3.0 or 0.4.0
(`PipelineConfig(pipeline_id=...)`, or its `pipeline_id` argument), the calls after the first may have deleted
nothing, though they returned `COMPLETED` (*Fixed*). List what the namespace still holds
(`run-describe --documents processed,failed,pending`) and delete the documents they named again, under a new
pipeline id. If one of the calls was interrupted and the next named other documents, also look for a document you
had inserted again in between: it may have been deleted, so insert it again.
