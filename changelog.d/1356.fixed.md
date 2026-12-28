`DataIngestionPipeline.insert_documents` called again under the pipeline id of a run that failed or was stopped
resumes at the stage it stopped in, as the message of a run stopped by its budget says. It started over, and asked
again for every embedding and for each model call the LLM response cache did not hold.
