The summary tree (`raptor`) clusters its text units on 100 principal axes instead of 10 with
`indexing.summary_tree.algorithm: kmeans`, the default. RAPTOR's 10 dimensions are of UMAP; the first 10 principal
axes put related text units into different clusters, and a summary covered passages with little in common.
`indexing.summary_tree.reduction_dims` is `null` by default (100 for `kmeans`, 10 for `gmm`, as before); a number set
in the config is kept ([evidence](docs/concepts/evidence-runs.md#raptor-summary-tree)).
