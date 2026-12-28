A pre-parsed `Document` JSON whose `metadata.filters` hold an object, in a list too, is not loaded: a WARNING
names the file, the run counts it as failed and an incremental run keeps what it indexed
([Path filters](docs/reference/filters.md#path-filters)). On OpenSearch the first such value mapped the filter's
field as an object, and the index then refused every document that gave the key a string, a number or a boolean:
runs failed, and in the end one completed with those documents missing. `null` and a list in a list still load.
