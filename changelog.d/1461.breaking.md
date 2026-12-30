Upgrading from 0.2.3, the snapshot before the first tagged release, goes through 0.4.0; 0.3.0 and 0.4.0 upgrade as
before. The CDK context key `legacy_doc_status_table` is gone (`cdk` fails with `Unknown context keys`), and without
it a deploy over a 0.2.3 stack set stops at the storage stack and rolls back unchanged (`Cannot update export
...DocStatusTable...`). The 53 configuration keys 0.3.0 and 0.4.0 refused as moved (`aws.bedrock.default_model_id`,
`processing.max_retries`, ...) are refused as unknown, no longer naming their replacement; with `--allow-unknown-keys`
they are ignored with a WARNING instead of refused. A 0.2.3 store is refused as before: a DynamoDB registry table
keyed by `doc_id` alone, an OpenSearch index without embedding settings.
