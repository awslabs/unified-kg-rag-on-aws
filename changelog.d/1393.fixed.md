`run-ingestion` reports a Bedrock it cannot reach as one: the JSON status says `model_unreachable` and
`retryable: true`, with the region and what to check. It said `failure`, not retryable, "Failed to create
OutputFixingParser", so a scheduler gave up on an outage. A model that cannot be built now fails with its own
error in every chain, a query's repair of a JSON answer included (`resource_exhausted` when the provider is out of
capacity). The message names `aws.bedrock.region_name`, not `aws.bedrock_region`, a key the config refuses. A
model without an inference profile and an effort its model does not take show what to change, which only the DEBUG
log had.
