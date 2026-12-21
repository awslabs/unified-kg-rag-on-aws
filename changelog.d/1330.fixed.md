On Neptune engines 1.5.0.0 and 1.5.0.1, a write that returns no rows no longer fails with `InternalFailureException:
Could not locate exact method given the supplied arguments: NeptuneGraphTraversal.none()`. Its request now ends in
`count()`, not in the `none()` step that `iterate()` adds on gremlinpython 3.7. Such writes are the entity and
community vertex upserts, the schema annotations, the deletes by id, the drop of stale set values, and the vertex-id
switch record and its drop. Engine 1.5 is still not a supported engine: the documentation asks for an engine with
TinkerPop below 3.8 ([Network and versions](docs/getting-started/aws.md#network-and-versions)).
