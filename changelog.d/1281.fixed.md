An incremental run no longer commits over a graph store that lost its contents while the run wrote (an in-memory
Gremlin Server restarted during `indexing`): it reconnected, merged its delta into the empty graph and ended
`completed`, and every later run reported the corpus `unchanged` over a graph holding only that delta. Right before
its registry commit the run now reads the graph again for the unchanged documents its first check found there and,
when any is gone, fails without committing; the next run then stops before it writes
([local mode](docs/guides/local-mode.md)).
