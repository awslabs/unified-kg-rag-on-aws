An `auto` query on the shipped models reserves about 38k output tokens against the Bedrock quota, not the 28k
[the documentation](./docs/reference/models.md#model-selection-notes) stated: its entity and keyword extractions run
on the default tier. Size a quota by the new figure.
