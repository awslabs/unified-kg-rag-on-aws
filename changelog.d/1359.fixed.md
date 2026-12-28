A run without `document_parsing` that finds no pre-parsed `Document` `.json` file fails at `document_loading` and
deletes nothing. With the doc-status registry on it deleted every document of its source scope and exited 0 (a
scope of ten documents or more was asked about): over a volume that was not mounted, over source files with the
parsing stage left out of `--enabled-stages`, and with `--force-rebuild` after an earlier phase had parsed them.
A run of an empty corpus whose seed graphs import no node fails too, and so does an `indexing.reset` of which no
file loads, which cleared the registry and left the stores as they were.
