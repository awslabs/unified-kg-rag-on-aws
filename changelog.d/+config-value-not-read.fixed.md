A configuration value YAML takes for a date that does not exist (`2024-13-45`), or that is not the `!!` type written
before it, is a configuration error (exit 2) that says to quote it. It ended a command with an unexpected error, and
`run-console` with a traceback that quoted the value.
