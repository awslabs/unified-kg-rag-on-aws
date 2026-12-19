A seed graph's `processing.seed_graphs[].filters` or a pre-parsed `Document` JSON's `metadata.filters` with a key
that has a `.`, a space or another sign, is longer than 128 characters or is `seed_graph` is refused (*Changed*):
rename the key (`budget_owner` for `budget.owner`) in the configuration or the JSON files and run again, and the same
key in your queries. A pre-parsed document keeps what it indexed until a run reads it again; a seed graph imports
again under the new key.
