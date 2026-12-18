An incremental run no longer commits over a graph store that lost part of its contents (an in-memory Gremlin Server
restarted while an earlier run wrote, after that run wrote back a merged entity citing some of the unchanged
documents): the check before the run's first write accepted the graph as soon as it held any entity citing the probed
documents, so the run completed and every later run reported the corpus `unchanged` over the remnant. The check now
decides per probed document: one whose entities the vector store holds while the graph cites none of its text units
stops the run with the store-loss error and its `indexing.reset: true` advice. Entities an earlier commit's graph
write failed and noted for the next commit are not counted as lost.
