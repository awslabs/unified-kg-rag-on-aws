`export_graph` raises `InvalidArgumentError` for an unknown `format` or a `max_items` below 1, as 0.4.0 announced, and
as it does for a file that exists; it raised `ConfigurationError`, a sibling class. A caller that catches
`(ConfigurationError, InvalidArgumentError)` works with both releases. `run-describe` is unchanged.
