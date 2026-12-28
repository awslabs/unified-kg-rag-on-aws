Claims stay on their entity after an interrupted run of another document. With claims on, a run that died in its
commit (an `insert_documents` call, or a run of another source scope) could leave the claims of its document
stored without its entities. The next run that did not finish that document counted its spelling of a name when it
placed the claims of the others, so they could move to another spelling's entity, often one the graph does not
hold, and deleting the unfinished document did not move them back. Such claims are placed again when their
documents are, or by one run with `indexing.reset`.
