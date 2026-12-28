A full build (`indexing.reset`, or the doc-status registry off) of a source directory with a folder the run's user
cannot list now exits 1 before it writes, where it left the folder's files out of the index in silence (*Fixed*).
Give the user read and execute permission on the folder, or choose a source directory without it. The same goes
for a seed graph or ontology directory, which exits 2.
