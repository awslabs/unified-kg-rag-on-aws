If a namespace holds `raptor`, its next run builds the summary tree again, once, an unchanged corpus included. With
`kmeans` nearly every summary is asked again: about one call of `models.roles.summary_tree` per five or six text
units (on the fast tier USD 0.22 for 3,318 short ones), and nothing is extracted or embedded again but the summaries.
With `gmm` the summaries are reused. Under `indexing.summary_tree.refresh: on_reset` an incremental run keeps the
stored tree until a reset. To keep the clusters you have, set `indexing.summary_tree.reduction_dims: 10` before the
upgrade.
