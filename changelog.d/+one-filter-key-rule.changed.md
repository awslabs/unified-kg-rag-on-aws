A document filter key follows one rule on every side ([Path filters](docs/reference/filters.md#path-filters)): a seed
graph's `filters`, a pre-parsed document's `filters` metadata and a query's `attr_<key>` refuse a key
`InputDocument.filters` refuses (a `.`, a space or another sign, more than 128 characters), and the first two refuse
`seed_graph` too. A seed graph with such a key fails at config load (exit 2), a pre-parsed document with one is not
loaded (a WARNING names its file, the run counts it failed and an incremental run keeps what it indexed), and a query
naming one is refused (exit 2, `invalid_filter`). A `.` makes a field name an object path to OpenSearch, and
`seed_graph` is the key a seed-scoped query (`attr_seed_graph`) reads as what a seed states.
