A namespace's `communities_now` (the build record's community counters, which `rebuild_due` and
`indexing.community_compaction` read) is now the graph store's count of stored communities at each incremental commit
instead of a running sum of appended minus deleted communities. A run killed after its removal and recovered under a
new pipeline id subtracted the communities it deleted and wrote again, so the count fell below the stored one and the
`max_community_growth` rebuild reason could disappear; the sum also counted a delta community written under a stored
id twice ([incremental indexing](docs/guides/incremental.md#community-growth-across-runs)).
