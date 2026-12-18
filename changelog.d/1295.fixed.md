A query refused because the index namespace lacks a methodology that a switch of the configuration turns off names
the switch: `mix`, `ppr` and `iterative` on a namespace built with
`indexing.opensearch.build_relationship_vector_index: false` said only to add `lightrag` or `hipporag` to
`indexing.methodologies`, and the ingestion that followed built the same namespace again (with a WARNING), so the next
query got the same refusal. A wrapper (`iterative`) refused over its base also names the bases the namespace serves
it over (`search.iterative_search.base: local`), which need no ingestion.
