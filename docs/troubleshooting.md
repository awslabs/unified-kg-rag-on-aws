# Troubleshooting

Answers to the questions users ask most, then every error message the CLIs
and the library print, with what it means and what to do. Messages are in
English, as the code prints them; search this page for a phrase of yours.
Procedures (recovering a run, alarms, upgrades) are in the
[Operator Runbook](./operations.md); exit codes and the JSON result in
[CLI exit codes and JSON output](./reference/exit-codes-and-json.md).

## Frequently asked questions

### Which source formats are read?

| Extension | Core install | With an extra |
|---|---|---|
| `.pdf`, `.txt`, `.csv`, `.json` | Read | — |
| `.md`, `.markdown` | Read as written (the Markdown syntax stays in the text) | `unstructured`: rendered to its text by unstructured's partitioner, in place of the core reader |
| `.html`, `.htm` | The text, by the standard library's parser: one paragraph per block element, list items as `- item`, table cells joined by ` \| `, no script or style | `unstructured`: its partitioner, in place of the core reader |
| `.docx` | Skipped, naming the extra | `docx` (python-docx): the body's paragraphs and tables in order; headers, footers and comments are not read |

When the `unstructured` extra is installed it always wins for Markdown and
HTML. The two readers write different text, so installing or removing it
changes those documents' content hashes: the next incremental run indexes
them again as changed documents. A file of a type no loader reads logs
`Skipping N file(s) in '<dir>' of a type no loader reads (...)`, naming the
extra that reads it, and is not indexed; an incremental run keeps what it
indexed before and does not treat it as deleted. Install an extra with
`uv sync --inexact --extra docx` (or `unstructured`), or build the image with
`--build-arg UV_EXTRAS="--extra docx"`
([`iac/README.md`: Build and push the app image](../iac/README.md#2-build-and-push-the-app-image)).

A file that parses to no text (empty, only whitespace, or a PDF with no text
layer: a scan or an image export) is not indexed: it logs
`Failed to parse '<type>' '<path>': Parsed text is empty` at ERROR (for a PDF
with `(the PDF has no text layer: a scanned PDF needs OCR first)`) and counts
in the run's `files_failed`. No loader runs OCR: convert a scanned PDF to one
with a text layer first (for example `ocrmypdf scan.pdf scan-ocr.pdf`), then
re-run. The run still exits 0 unless `--max-failure-rate` is set.

### Why does a run fail with "No supported source files found"?

The stage `document_parsing` found no file a loader reads in the source
directory: the directory is wrong or empty (a volume not mounted, an S3 sync
that copied nothing, a wrong prefix), or every file is of a type no loader
reads (see the question above). The message lists the supported extensions,
and the warnings before it name the skipped files. Check the directory and
its contents, then re-run. A run whose corpus is seed graphs alone does not
fail here ([Seed graphs: Lifecycle](./guides/seed-graphs.md#lifecycle)).

A run without `document_parsing` reads pre-parsed `Document` `.json` files
and fails at `document_loading` ("received 0 inputs") when the directory has
none. Over a directory of source files, enable `document_parsing` too, also
when an earlier run of the pipeline id parsed them and this one has
`--force-rebuild`, which ignores what that run left.

To delete the last document of a corpus, which an empty directory cannot do,
call `DataIngestionPipeline.delete_documents` with its relative path and
the directory's `source_scope`, or retire the scope with
`--retire-source-scope` from a run over another directory
([Incremental indexing: Workflows](./guides/incremental.md#workflows)).

### Why do Bedrock calls hang in a private VPC?

Bedrock is called in another region than the VPC endpoint's. A private VPC
(the CDK default `network_mode: private`) has no NAT: its only route to
Bedrock is its own region's VPC endpoint, so a call to another region gets
no answer. Every Bedrock call goes to `aws.bedrock.region_name`, or
`aws.region_name` when that is `null`. Keep `aws.bedrock.region_name` unset
or set it to the VPC's region; in the CDK stacks leave `bedrock_region`
unset in `private` mode
([`iac/README.md`: Configuration](../iac/README.md#configuration-cdkjson-context---c-keyvalue)).

### Why is reranking missing from my results?

Rerank models are offered in some regions only (not in `ap-northeast-2`, for
example), and `bedrock:Rerank` needs an IAM statement of its own. A query
whose rerank call fails keeps the fused order and reports
`metadata.rerank.status: failed` with the AWS error code as the reason;
`unavailable` means the rerank model could not be built
([Querying: Rerank status](./guides/query.md#rerank-status)). The codes
read against their causes:

- `AccessDeniedException` ("You are not authorized to invoke the Rerank
  operation"): the region does not offer the rerank model, or no statement
  grants `bedrock:Rerank`.
- `ValidationException` ("... is not authorized to perform:
  bedrock:InvokeModel on resource: ...foundation-model/cohere.rerank-v3-5:0"):
  the Rerank API also checks `bedrock:InvokeModel` on the reranking model,
  and the role's `InvokeModel` grant does not list it (a scoped
  `bedrock_model_arns` without the rerank model's ARN).

Point
`aws.bedrock.region_name` at a region with the model, grant `bedrock:Rerank`
on `Resource: "*"` and `bedrock:InvokeModel` on the rerank model
([IAM permissions](./getting-started/aws.md#iam-permissions)), or set
`providers.rerank.kind: none`
([Required models](./getting-started/aws.md#required-models)).

### Why did my run use another region after an SSO login?

`AWS_REGION` fills `aws.region_name` when the configuration file leaves it
unset, and SSO helpers and CloudShell export it. The stores' region then
follows the shell, and so do the Bedrock calls while
`aws.bedrock.region_name` is `null`. A region set in the file is not moved
by the variable, and `AWS_DEFAULT_REGION` is not read. Set `aws.region_name`
(and `aws.bedrock.region_name` if Bedrock runs elsewhere) in the file
([Configuration: Environment variable overrides](./guides/configure.md#environment-variable-overrides)).

### Why does index creation fail with "the cluster has no analyzer 'nori'"?

The library maps Korean to the `nori` analyzer by default
(`indexing.opensearch.language_analyzers`, `ko: nori`), and an
Amazon OpenSearch Service domain has `nori` only once the `analysis-nori`
package is associated with it. The CDK stacks map `ko` to
`cjk_script_split` (which the indexer defines from built-in components) for
this reason. Set
`UKR__INDEXING__OPENSEARCH__LANGUAGE_ANALYZERS__KO=cjk_script_split` (one
entry; in a config file the key replaces the whole map, so list the other
languages' analyzers too), or associate the package
([Operator Runbook: Korean with Nori](./operations.md#korean-with-nori)).
Analyzers of a live index cannot change: a switch needs one run with
`indexing.reset: true`
([Multilingual corpora: Analyzers](./guides/multilingual.md#analyzers)).

### Why does model creation fail with "only available through a cross-region inference profile"?

Claude Sonnet 5.5 and Haiku 5.5 have no on-demand throughput in most regions:
they are invoked through a cross-region inference profile, which the model factory
resolves by listing the profiles of the region. The message says which case
it is: the role may not list them (grant `bedrock:ListInferenceProfiles`),
the region has none for the model (choose another region), or it has only the
global one or another geography's (turn `aws.bedrock.enable_global_profile`
on, or configure the id it names, if the data may be processed there). With
the global profile off it also names the provider's models the region serves
itself, or the grant to list them (`bedrock:ListFoundationModels`)
([Where model calls are processed](./getting-started/aws.md#where-model-calls-are-processed),
[Model Catalog](./reference/models.md)).

### What does `NamespaceLeaseError` mean?

With the doc-status registry on, one run writes an index namespace at a
time: it holds the namespace's write lease from its first stage to its end.
`Index namespace '...' is being written by <host>:<pid>:<start>:<ns>:<id>` means
another run holds it: wait for that run and start again. A dead run's lease
expires within `indexing.lease_seconds` (default 600 s) of its last renewal
(with the local SQLite registry, a killed run of the same host's lease is taken
at once), and nothing needs cleaning up. `This run lost the write lease ...` means this
run's renewals failed or another run took the lease over: re-run once the
other run ended, and check that the registry is reachable
([Operator Runbook: Concurrent runs](./operations.md#concurrent-runs)).

### Why does a deployed ingestion stop with "needs confirmation, but stdin is not a terminal"?

The run asked a question no one could answer, before it wrote anything
(exit 1). Usually it is `This run deletes N of the M documents ...`: more
than `indexing.max_deletion_share` (default 0.5) of the scope's indexed
documents are missing from the corpus, which a partial S3 sync, an expired
prefix or a volume not mounted look like. Check the corpus first. If the
files are really gone, re-run once with `UKR_CONFIRM_DELETIONS=1` as an
environment override of the task (`--confirm-deletions` on a command line)
([Incremental indexing: Mass deletions](./guides/incremental.md#mass-deletions);
the override:
[Operator Runbook: Run a one-off ingestion task](./operations.md#run-a-one-off-ingestion-task)).
A reset that would drop another scope's seed graph documents asks too, and
takes `UKR_CONFIRM_RESET=1` (`--confirm-reset`). `--yes` answers every
question.

### Why do queries fail with `QueryTimeoutError` under load?

A query may take `search.query_timeout_seconds` (default 180 s) in all.
Under load the usual cause is the Bedrock tokens-per-minute quota: throttled
calls are retried inside the deadline, so a quota too small for the load
shows up as timeouts rather than as slower answers. Lower
`processing.max_concurrency` (for `run-eval`) or `search.max_concurrency`,
lower `models.default_max_output_tokens`, or ask for a higher quota.
Whether this is the cause: the `throttled_requests` of a `run-eval`
result's usage (the summary's `usage.answer_generation`, each answer's
`usage`; it publishes no query metrics), the dashboard's "Bedrock throttles (all
models)" widget (every caller in the account), or, for `run-rag`,
`run-mcp-server` and `run-console` with `--metrics-sink cloudwatch`, its
"Query outcomes" widget (`query_throttled_requests`, this deployment's
queries). The `BedrockThrottling` alarm reads the ingestion stages only. Raise the
deadline only for queries that are slow on their own (`drift`, long answers)
([Operator Runbook: Query deadlines and model timeouts](./operations.md#query-deadlines-and-model-timeouts)).

### Why does an incremental run exit 2 with "holds embeddings of ..." or "was built for other ... settings"?

The live indices were built with another embedding model or dimension
("holds embeddings of ..."), other translation languages or other
`language_analyzers` ("was built for other language settings") than the
run's configuration, and the run refuses to mix them, before its first model call.
Run once with `indexing.reset: true` (it re-embeds or re-translates the
whole corpus once), or restore the previous settings
([Incremental indexing: Workflows](./guides/incremental.md#workflows)).

### How do I find out why a document is `FAILED` or `QUARANTINED`?

`FAILED` documents failed in a stage and are retried by the next run;
`QUARANTINED` ones were set aside after runs repeatedly died while
processing them, and are skipped until their file changes or the limit is
raised. The runbook shows how to list them and their cause
([Failed documents](./operations.md#failed-documents),
[Quarantined documents](./operations.md#quarantined-documents)); the rules:
[Incremental indexing](./guides/incremental.md#failed-documents).

## Common errors

Messages are abridged; the log line names the key, file or stage. A store,
model or credential error fails a query rather than answering from no context.

### Configuration and start-up

| Message (abridged) | Meaning | Action |
|---|---|---|
| `Missing endpoint configuration for ...` / `Configuration validation error: ...` | An endpoint the run needs is unset, or a value has the wrong type | Set or fix the named key |
| `ConfigurationError: Unknown config keys: '<path>' ...` (exit 2) | A typo, or a key dropped without a replacement (a renamed key fails with `settings moved; replace <old> -> <new>`; a removed one, for example `indexing.cross_run_merge` or `aws.bedrock.guardrail.apply_to`, only logs `Config key ... is removed and ignored`; the configuration reference lists the [moved](./reference/configuration.md#moved-keys) and [removed](./reference/configuration.md#removed-keys) keys) | Fix or delete the key; `--allow-unknown-keys` loads anyway with a WARNING per key |
| Usage errors (exit 2): `--source-directory is required for pipeline execution`, `--s3-sync needs --s3-bucket-name or aws.s3.bucket_name`, `--pipeline-id is required for --resume-from-stage`, `--enabled-stages: invalid stage names ...`, `argument --resume-from-stage: Unknown pipeline stage ...` | A required flag is missing, or a stage name is unknown | Pass the flag, or a stage name from the message ([CLI Reference](./reference/cli.md#run-ingestion)) |
| `... needs confirmation, but stdin is not a terminal` | Completed stages' outputs are no longer cached under the current inputs | `--yes` (recomputes them), or a new `--pipeline-id` |
| `Stage '<stage>', upstream of this run's enabled stages, has not completed` | An earlier stage failed or lost its output | Run the earlier stages first |
| `Stage '<stage>' is in --enabled-stages, but no selected methodology needs it (indexing.methodologies: ...)` (`run-ingestion` exit 2, before any model call) | `--enabled-stages` lists a stage that builds only what an unselected methodology reads (`summary_tree` without `raptor`, `community_detection` without `graphrag`) | Add the methodology the message names (`--methodologies`, or `indexing.methodologies`), or leave the stage out |
| `observability.enabled is true but OpenTelemetry is not installed` | The `otel` extra is missing | `uv sync --inexact --extra otel`, or turn tracing off |
| `Skipping N file(s) in '<dir>' of a type no loader reads (2 '.docx', ...)` / `No supported source files found in '<dir>'` | The `docx` extra is not installed (`.docx`), or no loader is registered for the type. The files are not indexed; an incremental run keeps what they indexed before and lists them as `failed` (`total_files_skipped`) | Install the extra the message names (rebuild the image with it), or convert the files. Until then the skipped files' indexed content stays as it was, edits to them included |
| `Not installed: 'rdflib' (for processing.graph_extraction.schema_source.kind 'owl')` (exit 2) | The `ontology` extra is missing | `uv sync --inexact --extra ontology`, or build the image with it ([Ontology schema in the image](./operations.md#ontology-schema-in-the-image)) |
| `Ontology file '...' is OWL/XML ...` / `... names a remote JSON-LD context ...` / `... more than max_entity_types ...` (exit 2) | A format the `owl` source does not read, or a selection over a cap | Follow the message: convert the file, inline the context, or narrow the selection ([Ontology mapping](./reference/ontology-mapping.md#not-followed-not-read)) |
| `Ontology file '...' holds ... (MAX_XML_TEXT_CHUNKS)` / `... (MAX_XML_LITERAL_ELEMENTS)` / `... has a line of N bytes ... (MAX_LINE_BYTES)` / `... limit on input amplification factor ...` (exit 2) | A shape the RDF/XML or N-Triples parser takes quadratic time over (refused before parsing) | Convert the file to Turtle (`robot convert --input onto.rdf --output onto.ttl`) |
| `Ontology IRIs with whitespace: ...` / `Ontology rdf:List is cyclic ...` (exit 2) | An IRI the RDF/XML or JSON-LD parser let through, or a malformed list | Fix the named IRI (`%20` for a space), or end the list with `rdf:nil` |
| `SeedGraphError: seed graph '<name>': '<file>' line N: ...` (`duplicate node id ...`, `property ... is not a string, number, boolean or null`, `not valid JSON`, `"kind" is ...`) (exit 2) | A seed record the import refuses | Fix the named line ([Seed graph formats](./reference/seed-graph-formats.md)) |
| `seed graph '<name>': edges name unknown nodes ...` / `... the edge from ... has no type ...` (exit 2) | An edge to a node the seed does not state, or with neither a `type` nor a `predicate_iri` a relationship type declares | Add the node, set `options.dangling: skip`, or type the edge |
| `seed graph '<name>': N names are shared by distinct nodes (ids ...); set on_name_collision to merge or qualify` (exit 2) | Two nodes of the seed are one entity by name | Rename them, or set `on_name_collision` |
| `seed graph '<name>': ... more nodes than max_nodes (N)` (or edges, `max_edges`) / `... exceed max_property_keys ...` / `... more than max_bytes ...` / `shard N would hold M text units, over 2000 ...` (exit 2) | The seed is over a cap (nothing is truncated) | Raise the cap, or for a shard `shards` or `max_items_per_unit` |
| `Unknown processing.seed_graphs[].kind '<kind>'; registered: csv, jsonl, rdf` / `Not installed: 'rdflib' (for processing.seed_graphs '<name>' kind 'rdf')` (exit 2) | A kind no source registers (a custom source starts from Python after importing its module), or the `ontology` extra missing | Fix the kind, or install the extra ([Seed graphs in the image or S3](./operations.md#seed-graphs-in-the-image-or-s3)) |
| `Cannot list N folder(s) of seed source directory '...', which is read whole or not at all: '<folder>' (Permission denied) ...` (or `of ontology directory`; exit 2) | The run's user may not list a folder of the seed graph or the ontology, or its mount is gone. What it states would read as removed | Give the run's user read and execute permission on the folder, or fix the mount |
| `Access to seed source '<path>' denied (...)` / `Seed source '<path>' not found (no such S3 object)` (exit 2) | The ingestion task role cannot read the seed | Grant `s3:GetObject` (and `s3:ListBucket`), or move the seed ([Seed graphs in the image or S3](./operations.md#seed-graphs-in-the-image-or-s3)) |

### Credentials and models

| Message (abridged) | Meaning | Action |
|---|---|---|
| `No valid AWS credentials for Amazon Bedrock in region ... (<error>)` (exit 2) | No credentials, an SSO token that is expired, not cached (never logged in, or after `aws sso logout`) or refused, or a `credential_process` that fails | Run `aws sso login` for an SSO profile, fix the profile's `credential_process`, or refresh the credentials; check `AWS_PROFILE` / `aws.profile_name` |
| `Model '<id>' is only available through a cross-region inference profile, but none resolved ...` | No on-demand throughput and no profile found | Configure one of the profile or model ids the message lists or turn `aws.bedrock.enable_global_profile` on ([where that processes the calls](./getting-started/aws.md#where-model-calls-are-processed)), grant `bedrock:ListInferenceProfiles`, or use another region |
| `Amazon Bedrock refused model '<id>' in region ... (<error>): <remedy>` (exit 2) | Bedrock refuses the model to this account or role, whatever the request: no permission or no subscription (`AccessDeniedException`), the account's data retention mode (`ValidationException`: Claude Opus 5.6 needs `aws_review`), an id or a region without it, a model past its active life | Follow the remedy the message names; the subscription and the data retention mode are in the [Model Catalog](./reference/models.md#curated-language-models) |
| `Reranking failed: ...` (per query, `metadata.rerank.status: failed`) / `Reranking initialization failed; queries keep the fused order ...` (`unavailable`) | The Rerank call was denied or the model is not in the region (`AccessDeniedException`), `bedrock:InvokeModel` is not granted on the rerank model (`ValidationException`), or the rerank model could not be built | Grant `bedrock:Rerank` on `Resource: "*"` and `bedrock:InvokeModel` on the rerank model, use a region with the model, check `models.rerank` / `providers.rerank`, or set `providers.rerank.kind: none` |
| `RerankModelError: ...` | As above, with `search.reranking.required: true` | Fix the cause, or `required: false` to answer from the fused order |
| `ClientError: ... (ValidationException) ... InvokeModel ...` / `(ResourceNotFoundException)` / `NoCredentialsError` during a query | The query embedding call cannot succeed | Check `models.embedding.model_id`, `aws.bedrock.region_name`, model access and credentials |
| `EmbeddingModelError: Query embedding failed: ...` | The embedding call failed after retries (a crashed Ollama runner or vLLM engine, a persistent `InternalServerException`) | Check the embedding server and its logs; retry |
| WARNING `Giving up on '<operation>' after N attempts (S s retry budget exhausted): <error>` (or `(the query deadline is reached)`, or for a streamed answer `(the answer stream's first-chunk window (search.model_timeout_seconds) is reached)`) | A transient error (throttling, a 5xx, a timeout) lasted past the retry budget of the caller's `retry` profile (`max_total_seconds`: `retry.model` for Bedrock embedding and query-time calls, `retry.query_store` and `retry.bulk_item` for the stores, `retry.ingestion_item` for an ingestion item), or past the query's deadline (a streamed answer's first chunk: `search.model_timeout_seconds`); the call then fails with that error | Check the model's or store's health and throttling; for a longer outage raise the profile's `max_total_seconds` (or `max_attempts`), for throttling lower `processing.max_concurrency` or raise the quota ([Configuration Reference](./reference/configuration.md)) |
| `ThrottlingException` (`Too many tokens, please wait before trying again`) on every call of one model, from the first | The account's tokens-per-minute quota for the model is 0 in the region; it can be where the AWS default is not | Look the model up in Service Quotas (`Global cross-region model inference tokens per minute for <model>`; without `Global` for a geographic profile) and ask for an increase, or choose another model |
| Bedrock calls hang in a private VPC | Bedrock is called in another region than the VPC endpoint's | Keep `aws.bedrock.region_name` unset or the VPC's region |

### Stores: connection, permissions, requests

| Message (abridged) | Meaning | Action |
|---|---|---|
| `StoreConnectionError: ... Cannot connect to host ...` / `Failed to connect to OpenSearch at <host>:<port>: ...` / `Neptune is not reachable ...` / `... status=429 ... (still failing after the client's retries)` (a bulk write: `... HTTP 429 (still ...)`) | Refused or unresolved, closed by Neptune (restart, failover; reopened next time), or OpenSearch 429/502/503/504 for all `retry.query_store.max_attempts` attempts. An unreachable vector store fails `run-ingestion` at its store check, before any model call. A Neptune that stops answering during indexing fails the batch being written after its `retry.graph_store.max_attempts` attempts, without writing its items one by one, and the write's later batches are not sent while it stays unreachable: their items are noted for the next run, or, over `indexing.max_failure_rate`, fail the indexing stage (each attempt waits up to the 180 s ingestion request timeout) | Check endpoint, port, that the store runs, security groups and VPC endpoints |
| `OpenSearch did not answer a request on <index> within N s in M attempt(s)` / `Neptune did not answer within N s` | No answer within `search.store_timeout_seconds` (ingestion: Neptune fixed 180 s, item retried) | Check the store's health and load, or raise the timeout |
| `OpenSearch denied the search on <index>: ... status=403 ...` (or `401`), or `... error in '<call>' on '<index>': status=403, ... (OpenSearch denied the request: ...)`, or at the indexing client's connection check (`run-ingestion`'s store check) `Failed to connect to OpenSearch at <host>:<port>: status=403, ...` | Fine-grained access control: the role lacks `indices:data/read/search`, or an action a read before the search needs (`aindex_exists`: `indices:admin/get`; aliases, mappings, settings; the connection check reads the cluster info, `cluster:monitor/main`); the domain's access policy denies the role; or bad credentials | Grant them (`indices:admin/get`, `indices:admin/aliases/get`, `indices:admin/mappings/get`, `indices:monitor/settings/get`, `indices:data/read/search`), let the access policy allow the role, or fix the credentials |
| `Neptune refused the connection (HTTP 403)` | No `neptune-db:connect` on the cluster, or signed for another region | Grant it (and the needed `neptune-db:*` data actions); set `aws.region_name` to the cluster's region |
| OpenSearch authentication fails with `use_iam: false` | No basic-auth credentials | Set `UKR__AWS__OPENSEARCH__USERNAME` / `__PASSWORD` (for example in `.env`) |
| `OpenSearch rejected the search on <index>: ...` (on `backend: local`: `embedded SQLite search engine rejected the search on <index>: ...`, a query clause it does not implement) | 400 `query_shard_exception`: a filter value of the wrong type. 500 `too_many_clauses` / `too_many_nested_clauses`: `indices.query.bool.max_clause_count` below 1,024 | Fix the value, or keep the limit at 1,024 or more |
| `Cannot create the OpenSearch index '<index>': the cluster has no analyzer '<name>'` (`mapper_parsing_exception`) | An analyzer in `indexing.opensearch.language_analyzers` is missing, typically `ko: nori` without the Nori package | Use one the cluster has (`ko: cjk_script_split`, the CDK default), or associate the package ([Korean with Nori](./operations.md#korean-with-nori)); re-run |
| `The search engine refused to create an index: ...` (exit 2, before any model call) | Before its first model call, `run-ingestion` creates and deletes a probe index per index the run will create (all of them on a full build or reset, the missing ones on an incremental run), named `<extraction-records alias>-settings-probe-<12 hex digits>`; the store refused one (the error names the index it stood in for, `(a probe of '<alias>')`): an `indexing.opensearch.index_settings` key, the `vector_search` method, `vector_mode` / `compression_level` (`unknown parameter [mode]`: OpenSearch before 2.17) or an analyzer, or (`maximum shards open`) no room for the new indices' shards | Fix or remove the named setting, or delete unneeded indices or raise `cluster.max_shards_per_node`; re-run. A probe a stopped run left (an unaliased index of that name) is deleted by the namespace's next run |
| `... could not <operation> on SQLite database '<path>': ...: the disk is full or failing: free space on it, or move the database to another disk, then re-run` (`StoreConnectionError`; the registry's: `DocStatusRegistryError`; exit 1) | An embedded store's disk is full or failing (`SQLITE_FULL`, `SQLITE_IOERR`, `ENOSPC`, `EDQUOT`, `EIO`) | Free space on it, or move the file the message names (its `providers.<role>.sqlite_path`), then re-run; `--pipeline-id` resumes the run |
| `... (the store blocks writes: a disk past its flood-stage watermark ... or a write block an operator set ...)` (`StoreConnectionError`, from an HTTP 403 `cluster_block_exception` or `index_create_block_exception`; exit 1) | OpenSearch blocks writes: a node's disk passed the flood-stage watermark (its indices turn read-only), or an operator set `index.blocks.write` or `cluster.blocks.read_only` | Free disk space (OpenSearch lifts the watermark block itself) or lift the block, then re-run; it is the store's state, not the role's permissions |

### Ingestion runs and the doc-status registry

| Message (abridged) | Meaning | Action |
|---|---|---|
| `Pipeline failed at stage(s): ... First error (<stage>): ...` | A stage failed; exit 1. The message names the first failed stage's error, and a `Next step:` line the pipeline id to resume with | Fix the cause the error names and resume with the same `--pipeline-id` (`--force-rebuild` starts clean) |
| `Pipeline stopped at its budget: the run reached processing.max_run_model_calls N (the next model call would take it to N+1 calls) ...` (logged as `Stopping the run: the run reached ...`; also `processing.max_run_usd`; exit 1, `error_class` `limit_exceeded`, `error_type` `RunBudgetExhausted`) | Nothing failed: the run reached its budget and stopped once the calls in flight answered, its finished stages checkpointed and its responses cached. The stop line and the JSON status give what it paid for (`token_usage`, and `cost_usd` when `models.prices` prices it). On the CDK stack the execution fails and `PipelineFailures` fires as for a crash ([Alarms](./operations.md#alarms)) | Re-run with the same `--pipeline-id` and a higher budget, or none: it pays only for the calls not yet answered ([Run budget](./guides/ingest.md#run-budget-and-cost-estimate)). `processing.max_run_usd needs a models.prices entry for <model> (<roles>)` (exit 2, `error_class` `configuration`, before any stage runs; a call the check did not foresee stops the run at its budget instead): add the model's price, or unset `processing.max_run_usd`, then re-run |
| `The embedding model '<id>' returns vectors of dimension <n>, but the indices are mapped with <m> (models.embedding.dimension)` (`run-ingestion` exit 2, before any extraction) | The model (often a local server's) returns another dimension than the configured one; the run embeds one probe text before the first model stage to find out | Set `models.embedding.dimension` (`--embedding-dimension`) to `<n>`, or use a model that returns `<m>`; an index already built with another dimension needs a new namespace (`--namespace`) or `--reset` |
| `Pipeline resume failed: ...` (`PipelineResumeError`, exit 1, before any model call) | The pipeline id cannot be resumed as asked: a stage this run must rerun is not enabled (the message names it), an explicit `--resume-from-stage` past a stage whose cached output is gone, or its saved state could not be read | Enable the named stage or resume from it (`--resume-from-stage <stage>`); for unreadable state, a new `--pipeline-id` or `--force-rebuild` |
| `CacheSyncError` | The S3 stage-cache download or upload failed | Check bucket permissions and `aws.s3.encryption`; resume |
| `DocStatusRegistryError` | The registry table is missing, not accessible, or throttled | Create it or fix `aws.dynamodb.table_name`, grant the permissions the message names; resume |
| `The reset of index namespace '...' rebuilds it from this run's corpus alone, dropping the documents of source scope(s) A (N) ...` (or `drops the seed graph documents of source scope(s) ...`, `rebuilds it from this run's seed graphs alone ...`, or, with the registry off, `No source document reached this run, ... rebuild the index '...' from the seed graphs alone, replacing what it holds`) `; continue?` with `... needs confirmation, but stdin is not a terminal` or `No one can confirm it (run-ingestion --confirm-reset does)` (exit 1, before any write) | A reset would drop the documents another source scope indexed into the namespace (another corpus folder's or prefix's, or a seed graph's), or, from seeds alone, another scope's documents; or, with the registry off, seeds alone would replace an index that holds items; and no one answered yes | Re-run with `--confirm-reset`, `--yes` or `UKR_CONFIRM_RESET=1` ([Seed graphs in the image or S3](./operations.md#seed-graphs-in-the-image-or-s3)), or pass `confirm=` to `DataIngestionPipeline` (a no raises `ConfirmationDeclinedError`); then run the dropped scopes' corpora again, or give each corpus its own namespace |
| `The doc-status registry holds no document of index namespace '...', but the stores hold its items, written by runs that kept the registry ...` (`ConfigurationError`, before any write) | The registry was emptied or replaced: its database file deleted, copied without its `-wal` file, or `providers.doc_status` points at another registry. Indexed as new, the corpus would leave in the stores what a document deleted since stated | Restore the registry (with its `-wal` file), or re-run with `indexing.reset: true` to rebuild the stores and the registry |
| `This run deletes N of the M documents the doc-status registry holds for source scope '...' (P%, over indexing.max_deletion_share S) ...; continue?` with `... needs confirmation, but stdin is not a terminal` or `No one can confirm it (run-ingestion --confirm-deletions does, or DataIngestionPipeline(confirm_deletions=...) from Python)` (exit 1, at `document_loading`, before any write) | More than `indexing.max_deletion_share` of the scope's indexed documents are missing from the corpus | Check the corpus (sync, prefix, mount) and re-run. If the files are really gone, re-run with `--confirm-deletions` (or `UKR_CONFIRM_DELETIONS=1`, or `--yes`), or pass `confirm_deletions=` to `DataIngestionPipeline` ([Incremental indexing: Mass deletions](./guides/incremental.md#mass-deletions)) |
| `N file(s) or folder(s) of the source directory '...' could not be read: '<path>' (Permission denied). ...`, as a WARNING, or for a full build as its error (`A full build (incremental indexing off, or indexing.reset) replaces the index ...`; exit 1, before any model call or write) | The run's user may not read the file or list the folder, its mount is gone, or the file's name is not valid UTF-8 (shown with its bytes escaped, `\xb0`). An incremental run keeps the documents it gave as they are stored and counts it in `files_failed`; a full build would lose them from the index | Give the run's user the permission, fix the mount, rename the file, or take it out of the source directory, and re-run ([Keep the corpus in place](./guides/incremental.md#keep-the-corpus-in-place)) |
| `No source document reached this run, only its seed graphs, but the doc-status registry holds N documents of source scope '...'` (exit 1, at `document_loading`, before any write) | The corpus is empty (a volume not mounted, an S3 sync that copied nothing) while seeds are configured and the scope has documents | Put the corpus in place and re-run. To delete the scope's documents, retire it from a run of another scope (`--retire-source-scope`); for seeds of their own, use a seed-only scope ([Seed graphs: Lifecycle](./guides/seed-graphs.md#lifecycle)) |
| `Embedding failed for N of M unique texts after retries (K refused by the model for their own input, such as one too long: counted against their documents)` and `N documents have text units the embedding model or the store refused for their own content ...` (`failed_documents` in the JSON; exit 1 when the refused units are over `indexing.max_failure_rate` of the run's text-unit writes) | The embedding model refused a chunk for its input (Bedrock: `ValidationException`, `Too many input tokens`): it is refused again on every run, so its document is recorded `FAILED` and counted toward `indexing.max_document_failures`, after which runs skip it (`documents_excluded`) and complete | Lower `processing.chunking.max_chunk_size` for the corpus's script, then edit the files or raise `indexing.max_document_failures` to index them ([Text units refused for their content](./operations.md#failed-documents)) |
| `'<prompt>' response from model '<id>' was cut at the output token limit (...)` / `... was cut off: it ended before the provider's final message (...)` (`LLMOutputTruncatedError`; a query exits 1) | The answer stopped at the request's `max_tokens` (a long answer, or a model that repeats itself), or the server or a proxy closed the stream mid-answer. Not retried: the same input meets the same limit | In a run, the text unit fails for its own error (`units_failed`, counted toward `indexing.max_document_failures`); raise `models.default_max_output_tokens` (and `providers.llm.max_output_tokens` for a model outside Bedrock), use a model that does not repeat itself, or check the server or proxy that closed the stream ([Local mode](./guides/local-mode.md)) |
| `Incremental indexing is enabled but no document delta was computed` | Indexing ran without a registry diff (loading failed under `continue_on_error`) | Re-run from `document_loading` once the registry is reachable |
| `Error: Index namespace '...' is being written by ...` (exit 1, `error_type` `NamespaceLeaseError` in the JSON) | Another run holds the write lease | Wait; a dead run's lease expires within `indexing.lease_seconds` ([Concurrent runs](./operations.md#concurrent-runs)) |
| `Error: This run lost the write lease ...` (exit 1, `error_type` `NamespaceLeaseError`) | Renewals failed until the lease expired, or another run took it | Re-run after the other run; check the registry is reachable |
| `ConfigurationError: Doc-status registry: DynamoDB table '...' has the key schema ... of an earlier release` | A table keyed by `doc_id` alone | Point `aws.dynamodb.table_name` at a new table (or the stack's), and run once with `indexing.reset: true` ([Incremental indexing: Enable it](./guides/incremental.md#enable-it)) |
| `ConfigurationError: The OpenSearch (on `backend: local`, embedded SQLite search engine) index '...' records no embedding settings ...` | The index has no recorded embedding settings (`_meta`), which every index this version builds carries | Run once with `indexing.reset: true` |
| `ConfigurationError: The OpenSearch (on `backend: local`, embedded SQLite search engine) index '...' maps 'attributes.seed_properties' field by field ...` (exit 2, before any model call) | The live entities index maps seed graph properties (`attributes.seed_properties`), which this version stores unmapped | Run once with `indexing.reset: true` |
| `ConfigurationError: The OpenSearch index '...' maps the document filter field(s) attr_... as an object ...` (exit 2, before any model call), or the same as a WARNING | 0.4.0 or earlier loaded a pre-parsed `Document` whose value for that filter key was an object (or a key with a `.`), which set the field's type: the index refuses every document that gives the key a string, a number or a boolean. The run stops when one of its documents does, and removes nothing | Give the key plain values in every file ([Path filters](./reference/filters.md#path-filters)), then run once with `indexing.reset: true` |
| `ConfigurationError: The OpenSearch index '...' stores the vectors of '...' as ...` (exit 2, before any model call) | `indexing.opensearch.vector_mode` / `compression_level` changed since the live index was built | Run once with `indexing.reset: true`, or restore the previous values ([On-disk vector storage](./operations.md#on-disk-vector-storage)) |
| `ConfigurationError: The OpenSearch (on `backend: local`, embedded SQLite search engine) index '...' holds embeddings of ...` / `... was built for other language settings ...` (exit 2, before any model call) | An incremental run's embedding model or dimension, translation languages or `language_analyzers` differ from those the live index was built with (also a run with nothing to extract: no change, or only deletions) | Run once with `indexing.reset: true` (it re-embeds or re-translates the whole corpus once), or restore the previous settings |
| `ConfigurationError: The OpenSearch (on `backend: local`, embedded SQLite search engine) index '...' was built by a run with the doc-status registry off ...` (exit 2, before any model call) | The live index was built by a run with `providers.doc_status.enabled: false`, so the registry this run turned on does not list the documents it holds (also on `backend: local`) | Run once with `indexing.reset: true` and the registry on, which rebuilds the stores and fills the registry; or keep the registry off for this namespace |
| `The doc-status registry lists indexed documents of this namespace whose entities the graph store does not hold` (or `whose text units the vector store does not hold`, or `whose entities the graph store lost while this run wrote`) | A store lost what the registry records (a restarted Gremlin Server, `down -v`, a restored graph, deleted indices, a moved `vector.sqlite3`), before or during the run | Re-run with `indexing.reset: true`, or delete the namespace's records; locally delete the three store files together or restore the moved one |

### Queries

| Message (abridged) | Meaning | Action |
|---|---|---|
| `No indices found for namespace '<namespace>' ... Namespaces ingested on this store: ...` (`run-rag` exit 2) | Nothing was ingested under that namespace (a typo) | Query one of the namespaces the message lists (`--namespace`), or ingest under this one |
| `QueryTimeoutError: The query did not finish within N s (search.query_timeout_seconds)` (or `(what the call's limits.deadline_seconds left it)`, `(what the call's search.query_timeout_seconds left it)`: an MCP call's time left after its wait for a call slot) / `The answer stream sent no first chunk within N s (search.model_timeout_seconds)` | The query, or a stream's first chunk, ran past its deadline: a stalled or throttled model call, a slow store, or a long strategy | [Query deadlines and model timeouts](./operations.md#query-deadlines-and-model-timeouts) |
| `Read timeout on endpoint URL ...` (`ReadTimeoutError`) on a query | A query-time Bedrock request got no answer within `search.model_timeout_seconds`, on every attempt | Check Bedrock's health and the VPC endpoint; raise `search.model_timeout_seconds` if answers are legitimately long |
| `InvalidFilterError: Unknown filter key(s) ...` / `... has no value (null)` / `... not a scalar` / `... lists N values ...` | No store the strategy reads declares the filter key; a filter value is null (`None` from Python; alone, in a list or as a range bound: OpenSearch rejects such a query); a list holds a list or mapping; or a list filter holds more values than one `terms` query takes (`index.max_terms_count`, default 65,536) | Use a key the message lists (a document filter, `file` and `folder` included, is `attr_<key>`: the message names `attr_file` for `file`); drop the null or give the value to match; list strings, numbers or booleans; narrow the list (or raise `max_terms_count` in `indexing.opensearch.index_settings` and reindex) |
| `MethodologyNotIndexedError: Search strategy '<strategy>' reads the <methodology> methodology, which the index namespace '<namespace>' does not hold ...` (`run-rag` and `run-eval` exit 2) | The namespace was last written without that methodology in `indexing.methodologies` (or with a switch that turns off what it needs, such as `graph.community_detection.enabled: false`; for `global` and `drift` also `graph.community_detection.report_generation.enabled: false`, which the message names) | Use a strategy the message lists, or add the methodology and re-run ingestion ([methodology profiles](./guides/ingest.md#methodology-profiles)). For `tree`, `run-ingestion --methodologies <yours>,raptor --enabled-stages summary_tree` builds only the tree; without `raptor` selected the stage is refused ([summary tree](./guides/ingest.md#a-raptor-summary-tree-opt-in)) |
| `UsageLimitExceededError: A model call would take <limit> to <n>, past its limit <value>; it was not sent` / `The query's model call limit ... leaves N calls, and every strategy auto may route to needs at least M ...` (`run-rag` exit 1, error class `limit_exceeded`) | The query's limits (`search.query_max_model_calls`, `search.query_max_input_tokens`, lowered by the caller's `limits`) leave its answer call no room (a retry of a call that failed transiently counts as that one call, so it is never what a limit refuses). A query they only cut short answers without the steps that did not fit (degraded reason `query_limit`) or declines (`abstention_reason` `query_limit`); the `query_limited` metric counts both | Raise the limit, or pick a strategy that makes fewer calls; on a server, watch `query_limited` ([Model-call and input-token limits](./guides/query.md#model-call-and-input-token-limits)) |
| `InvalidArgumentError: effort '<level>' cannot apply: the answer model '<id>' does not reason ...` / `effort '<level>' is not a level the answer model '<id>' takes: ...` (exit 2, error class `invalid_argument`) | `RAGInput.effort` asks for reasoning the answer model cannot give: a model without reasoning (a local server's, a Bedrock model without thinking), or a level it does not take | Unset `effort`, pick a level the message lists, or answer with a model that reasons (`models.roles.answer_generation`) ([Reasoning effort](./guides/query.md#reasoning-effort)) |
| WARNING `Query keyword extraction (model role entity_extraction, '<model>') returned no usable keyword JSON (...); searching without keywords`, the answer's `metadata.degraded` has a `keyword_extraction` entry | The model answering `mix`, `hybrid` (and `iterative` over them) keyword extraction wrote no JSON object with `high_level_keywords` / `low_level_keywords` even after the repair (a small local model, a cut-off answer). As upstream LightRAG does, a query shorter than `search.lightrag_search.raw_query_fallback_max_len` characters is then searched as its own low-level keyword (the entry's reason: `searched the raw query as its low-level keyword`); a longer one searches no entity or relationship (`no raw-query fallback (...)`), so `hybrid` returns nothing and `mix` only chunks | Set `models.roles.entity_extraction` to a model that follows the JSON instructions |
| WARNING `The graph store (<kind> at <path or endpoint>) holds nothing for the index namespace '<namespace>', whose build record names an extracted graph (the vector store, ..., holds it) ...`, the answer's `metadata.degraded` has a `graph_store_empty` entry (error class `configuration`) | The vector store holds the namespace and its build extracted a graph, but the graph store the config names holds none of it: `providers.graph` points at another file or endpoint (a relative `sqlite_path` resolves against the config file's directory), or the graph was restored or recreated. `local`, `drift`, `mix`, `hybrid`, `ppr`, `iterative` and `structured` still answer, from the entity index alone, without the entities' neighbourhoods; the query still exits 0. Checked once per namespace every 5 minutes | Point `providers.graph` at the store ingestion wrote, or re-run ingestion into it |
| LightRAG `mix` / `hybrid` returns nothing | No relationship index, or no keywords extracted | Check the relationships index exists; a query without keywords falls back to the raw query only when shorter than `raw_query_fallback_max_len` characters (WARNING `the query is too long ... for the raw-query fallback`) |

### Local mode

| Message (abridged) | Meaning | Action |
|---|---|---|
| `... stayed locked ...` (`database is locked`; a query's ends `(searching <index>)`) | Another process held the SQLite write lock longer than `search.store_timeout_seconds` | One ingestion per store file at a time, or raise the timeout; use a local disk |
| `ModelUnreachableError: A model server could not be reached (...): providers.llm and providers.embedding (ollama at http://localhost:11434)` | Ollama or the OpenAI-compatible server is not reachable at `providers.llm.base_url` / `providers.embedding.base_url`: `run-ingestion` stops at its embedding probe, before any extraction, and a query fails (the console's Ask page shows a model server error) | Start it (`ollama serve`, or `docker compose -f docker/compose.local.yaml --profile models up -d --wait`), check `base_url` (`--model-base-url`), pull the models the message names |
| `LanguageModelError: A language model call failed (...): ...` naming `OpenAIConnectionError`, `APIConnectionError`, `RemoteProtocolError` or `ReadError` | The model server accepted the connection and dropped it: before its response on every attempt (`retry.model_server.max_attempts`), or during the answer. An answer that breaks before its first text is retried; one that breaks after it is not | Read the server's log (a crash, out of memory, a proxy's timeout) and ask again |
| `... processed N inputs but produced 0 outputs`, with `Connection refused` in the log | The model server stopped during the run | As above, then resume the run (`--pipeline-id`) |
| `AuthenticationError` / `NotFoundError` (401 / 404), `APITimeoutError`, `ResponseError: model ... not found` | Key refused, model not served, or server too slow | Check `base_url` and `api_key` under `providers.llm` / `providers.embedding` and the model names (`models.default`, `models.embedding.model_id`); pull the models |
