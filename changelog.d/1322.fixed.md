On Neptune and Gremlin Server, a `structured` path question that matched more paths than
`search.structured.max_scan_rows` no longer shows other paths than the first by the plan's order while it calls them
exact: the store cut its page by path length alone, so among the paths of one length the server chose which it kept.
It now cuts by length, then the vertex ids, then the edge ids, as the embedded graph does. The store orders every
matching path by these ids, cut or not, so a path question there takes longer, and one that ended close to
`search.structured.store_timeout_seconds` can now time out and fall back (`timeout`); that limit can be raised up to
`search.store_timeout_seconds` and, on Neptune, its `neptune_query_timeout`.
