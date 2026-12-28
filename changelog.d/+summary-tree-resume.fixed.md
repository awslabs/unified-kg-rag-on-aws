With `raptor`, a pipeline id run again after it finished only built its summary tree again, over whatever the
stores held by then, and reported its corpus indexed. When another run had changed the namespace since, or the
same id had indexed another corpus, its own documents were not restored; a document whose store write had failed
stayed `FAILED`. Such a run now indexes its documents again, embeddings included, as it does without `raptor`. One
that stopped while it built the tree still builds only the tree, unless the stores no longer hold what it indexed:
it then indexes again, and a WARNING says why.
