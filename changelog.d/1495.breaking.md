The configuration keys 0.4.0 deprecated are gone: `processing.document_parsing.index_value` (set
`processing.document_parsing.namespace`), `evaluation.prices` (`models.prices`) and the flat `retry` keys
(`retry.max_attempts`, `retry.base_delay_seconds`, `retry.max_delay_seconds`, `retry.max_total_seconds`,
`retry.model_server_max_attempts`, `retry.graph_store_max_attempts`, `retry.query_store_max_attempts`; the profile
keys, [listed here](docs/reference/configuration.md#renamed-keys)). A file, a `UKR__` variable or a `Config(...)`
that sets one fails, naming what to set; with `--allow-unknown-keys` it is ignored, with a WARNING.
