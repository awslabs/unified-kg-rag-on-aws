An incremental run no longer commits over a graph store that lost entities while the run wrote, and the next run
no longer accepts it, when one entity the run writes back cites every probed document (a company named in each one,
a delete or edit of one such document). The check before the run's first write and the one before its registry
commit asked per document whether the graph cited any of its text units, and the rewritten entity answered yes for
all, so the run completed and every later run reported the corpus `unchanged` over a graph holding that one entity.
Both checks now compare by entity id: each entity the vector store holds citing a probed text unit must be in the
graph, except those an earlier commit's pending-writes or commit note names (a deferred graph write, an interrupted
re-key). A loss fails the run with the store-loss error and its `indexing.reset: true` advice.
