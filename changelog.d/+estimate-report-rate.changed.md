`run-ingestion --estimate` counts the community reports from the output the graph extraction is estimated to write
rather than from the text-unit tokens, at rates refitted on four large real builds: their report calls had come 40%
to 64% low on every build of 28,000 to 240,000 text-unit tokens, and within -17% to +12% now. Each estimated stage
names the model its output rate was measured on (`output_rate_model` in the JSON), and the table says when a row's
model is another (a Haiku 5.5 build is estimated about a third low). The [cost
estimate](docs/guides/ingest.md#run-budget-and-cost-estimate) gives the measured band, about ±35% of a run's USD.
