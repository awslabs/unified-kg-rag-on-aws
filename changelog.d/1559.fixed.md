The lowest versions the package accepts are ones it works on. With `graspologic-native` 1.2.2 no graph could be
split into communities (`GraphError: Leiden partitioning failed ...`), and 1.2.1 and 1.2.5 split some graphs into
other communities than 1.3 at the same seed. With `pydantic` 2.11, assigning a `fallback_chunk_size` smaller than
the default overlap in code, before a smaller overlap, was refused. With NumPy 1 the `eval` extra did not import.
`graspologic-native` 1.3.0, `pydantic` 2.12.0 and `numpy` 2.0.0 or later are now required.
