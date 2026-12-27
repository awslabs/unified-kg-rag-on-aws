`run-ingestion --estimate` estimates a row on Haiku 5.5 at its measured output ratio to the default models' rates
(1.79 for the graph extraction, 1.83 for gleaning and 2.42 for the community reports, fitted on two real builds;
`output_ratio` in the JSON, and a note under the table names them), and warns of the rows on a model without one,
which keep the default models' amount. Haiku 5.5 builds of 150 or more paragraph-sized units, 32% to 45% low at the
default models' rates, came within -8% to +13% of their USD; small corpora and one-sentence units are estimated
high, up to twice the run's USD, as the [cost estimate](docs/guides/ingest.md#run-budget-and-cost-estimate) shows.
