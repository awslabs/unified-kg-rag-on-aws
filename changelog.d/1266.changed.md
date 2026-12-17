A number setting refuses infinity and NaN when the configuration loads (`.inf` or `.nan` in the file, `inf` in a
`UKR__` variable), a configuration error naming the key (exit 2). 47 settings took `inf`; three of them
(`search.local_search.type_quota.*_multiplier`, `search.token_manager.type_budgets.*`,
`search.ppr_search.passage_node_weight`) then failed every query as an unexpected error (exit 1). An optional limit
is lifted with `null`, as documented.
