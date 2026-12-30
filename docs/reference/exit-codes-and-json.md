# CLI exit codes and JSON output

What every CLI (`run-ingestion`, `run-rag`, `run-eval`, `run-visualization`,
`run-describe`, `run-prompt-tuning`, `prepare-benchmark`, and the servers
`run-mcp-server` and `run-console`) returns to a script or a scheduler:
its exit code, what a signal does, and the document `--output-format json`
prints. Every flag: [CLI Reference](./cli.md); what an error message means:
[Troubleshooting](../troubleshooting.md).

## Exit codes

| Code | Meaning |
|---|---|
| `0` | Success |
| `1` | The run failed: a failed stage or query (in `run-ingestion` also an unreachable store or an unreachable model server, or a run stopped at its budget, `processing.max_run_*`: `error_class` `limit_exceeded`, `error_type` `RunBudgetExhausted`, the calls it paid for in `token_usage` and `cost_usd`, resumed with the same `--pipeline-id`), a breached `--max-failure-rate` (`run-eval`, `run-ingestion`), a failed `run-eval --fail-if` gate, a failed upload, nothing rendered or a failed renderer |
| `2` | Usage or configuration error: before any work, outside a stage, or a `run-ingestion` stage that failed on one ([exit code 2](#exit-code-2)) |
| `130` | Interrupted with Ctrl-C (SIGINT) |
| `143` | Stopped by SIGTERM (ECS `StopTask`, a Step Functions timeout); `run-ingestion` checkpoints its finished stages first, and `run-eval` uploads the finished runs' results to an `s3://` output (or keeps them locally and logs the path) |

<a id="exit-code-2"></a>

Exit code `2` covers:

- **Usage.** A bad flag.
- **What the run reads.** A `run-rag` or `run-eval` `--namespace` nothing was
  ingested under (the message lists the ingested ones; the error answer of
  `processing.ignore_errors` does not, since a surface serving some
  namespaces only must not name the others); a filter key no
  index declares; a `run-rag` or `run-eval`
  `--search-strategy` (or a `run-eval` query's own strategy) whose
  methodology the index namespace does not hold
  ([methodology profiles](../concepts/overview.md#methodology-profiles));
  a missing or invalid input (a `run-eval` dataset, a `run-visualization`
  data file, a `prepare-benchmark` data file); a `run-visualization`
  namespace that holds no graph; a `run-rag` (or Python API) question that
  alone fills the answer's context budget ("The question alone is N tokens",
  naming the limit that set it: `search.token_manager.max_context_tokens`,
  the answer model's window less its output, or a Python answer's smaller
  `RAGInput.max_tokens`), refused before any model call.
- **Configuration**, all before any work: an invalid config file or
  override, an unset store endpoint, or a missing extra the selected
  providers need (`local`).
- **A `ConfigurationError` found outside a stage**, such as `run-ingestion`'s
  pre-run refusal before its first model call:
  - the search engine refused to create an index the run needs;
  - an incremental run's live indices (a deletion-only run's included) were
    built for other embedding, language or registry settings;
  - an incremental run would add a methodology to a namespace that also
    holds other source scopes' documents;
  - the embedding model returned vectors of another dimension than
    `models.embedding.dimension` for the probe text it embeds first;
  - the provider refused that probe for the model or the credentials (a
    `ModelConfigurationError`, below).
- **A model or credentials the provider refuses**
  (`ModelConfigurationError`), in `run-rag` at the first
  call and in `run-ingestion` at its embedding probe, before any
  extraction, or at a stage's model calls (a language model id, which no
  probe checks): no valid AWS credentials or an AWS profile that does not
  exist; a Bedrock model id it refuses (`ValidationException` of the id,
  `ResourceNotFoundException`) or one the account may not invoke
  (`AccessDeniedException`, or a `ValidationException` of its data
  retention mode); a local model the server does not hold (HTTP
  404: `ollama pull <model>`) or a key it refuses (HTTP 401/403). The
  message is the package's own: the model, the region or server and the
  setting to change, the provider's error by its type and status only.
- **A `ConfigurationError` a `run-ingestion` stage fails on**, such as
  the refused model above: the run's JSON has that stage's `error_class`
  `configuration` and message, its finished stages are kept; fix the
  setting and rerun with `--pipeline-id` to resume.

Flags must be spelled out in full: a prefix such as `--output` is rejected.

A query's failure maps to its code by its class (`ErrorClass`, the same for
`run-rag`, `run-eval`, the MCP server and the console), also when
`processing.ignore_errors` turned it into the error answer
(`metadata.error_class`):

| Class | Raised as | Exit code | Console HTTP status | Retryable |
|---|---|---|---|---|
| `invalid_filter` | `InvalidFilterError` | `2` | `400` | no |
| `invalid_argument` | `InvalidArgumentError`, `DocumentNotFoundError`, a refused command line | `2` | `400` (a refusal of its own: `403`, `409`, `413`, `415`, `422`) | no |
| `not_indexed` | `MethodologyNotIndexedError` | `2` | `404` | no |
| `index_not_found` | `IndexNotFoundError` | `2` | `404` | no |
| `configuration` | `ConfigurationError` (also a bad `format` or `max_items` of the Python `export_graph`, the one bad argument that is not `invalid_argument`: [Python library](../guides/python-library.md#results-and-errors)) | `2` | `400` | no |
| `timeout` | `QueryTimeoutError` | `1` | `504` | yes |
| `limit_exceeded` | `UsageLimitExceededError` (a model call past `search.query_max_model_calls`, `search.query_max_input_tokens` or `RAGInput.limits`), `RunBudgetExhausted` (an ingestion run stopped at `processing.max_run_model_calls` or `processing.max_run_usd`) | `1` | `422` | no |
| `store_unreachable` | `StoreConnectionError` | `1` | `503` | yes |
| `model_unreachable` | `ModelUnreachableError` | `1` | `503` | yes |
| `content_refused` | `LLMContentFilteredError` reaching the caller: the provider's content filter stopped a model call that read only the question (query entity or keyword extraction, translation, a rewrite, routing; one that read the context declines instead) | `1` | `422` | no |
| `resource_exhausted` | `ModelCapacityError`: a model call the provider refused for capacity after its retries (HTTP 429, 503 or 529, Bedrock `ThrottlingException`, `ServiceQuotaExceededException`, `ServiceUnavailableException`, `ModelNotReadyException`) | `1` | `503` | yes |
| `failure` | any other | `1` | `500` | no |

The class is the stable key a caller branches on, on every surface: the
CLIs' JSON `error_class` ([Failures and interruptions](#failures-and-interruptions)),
the MCP server's tool error, which names it in brackets
(`Error executing tool kg_search: [store_unreachable] ...`) and then carries the message of the first four,
`timeout`, `limit_exceeded`, `content_refused` and `resource_exhausted` (for the rest, whose message may name an
endpoint, its class's own: an unreachable store or model server says to retry later), and the console's
`error_class`: an API error's, with the
status of its class above (`invalid_argument` for a request it refuses), and
an Ask stream's error event (a `failure`'s message is the generic one, as on
the MCP server; the ids find its logged error). A new class may
be added; a value is never renamed. `retryable` (in the CLIs' JSON failure keys, the console's API errors and
Ask error events) says whether the same request can succeed later unchanged: `true` for the classes marked yes
above. `run-rag`'s interactive session keeps
going after any of them.

`run-mcp-server` uses the same codes: `0` once the client closes stdio (or
the HTTP server stops), `2` for a usage or configuration error (the `mcp`
extra missing, a non-loopback `--host` without `--allow-remote`,
`--allowed-origin` without `--allowed-host` on such a host), `1`
for a failure (over streamable HTTP also an address it cannot listen on,
such as a port in use, before it builds anything: `Cannot listen on
<host>:<port>: <reason>` on stderr, as `run-console` prints it), `130` and
`143` for a signal. Over streamable HTTP a Ctrl-C
to a server started in the background, with SIGINT inherited ignored,
exits `130` too, and a second signal keeps the first one's code; over
stdio a SIGINT inherited ignored stays ignored. It has no `--output-format`:
over stdio its stdout carries the MCP messages only
([MCP server](../guides/mcp.md)).

`run-console` exits `130` when Ctrl-C stops it (the server finishes running
requests first, up to 60 s, retrying no model call meanwhile; a second
Ctrl-C cuts them short; an Ask cut either way ends its stream with an
`error` event, `error_kind` `shutdown`), `143` on
SIGTERM, as `run-mcp-server` does (a second signal keeps the first one's
code: SIGTERM and then Ctrl-C exits `143`), `2` for a usage error (the
`console` extra missing, a non-loopback `--host` without `--allow-remote`,
a `--source-directory` that is not a directory) and `1` when it cannot
listen on the address. A config file that does not load is no error: the
console starts and its Settings page shows why. With `--output-format json`
it prints one `{"status": "serving", "url": ..., "web_built": ...,
"version": ...}` document once it listens; the URL carries the access token
([Console](../guides/console.md)).

## Signals

A run stopped with `130` or `143` ends its process at once: model calls in
flight are abandoned rather than waited for, the logs, tracing and stdout
are flushed first, and a process pool's workers are ended with it.

- **Query CLIs.** A SIGTERM or Ctrl-C cancels a query CLI's work at its next
  await, so its cleanup (closing store connections, `run-eval`'s upload)
  runs. At the interactive prompt a SIGTERM ends the session at once and a
  Ctrl-C the conversation; a Ctrl-C while `run-rag --interactive` answers
  stops that question and returns to the prompt (a second one while it
  stops ends the run with `130`). A query CLI stopped by a SIGTERM, or by a Ctrl-C
  while its event loop runs, that is still running 100 seconds later is
  ended then (inside the 120 s StopTimeout of the app container), with the
  status document if none was printed, and a second signal ends it at once.
- **`run-ingestion`** stops at a SIGTERM or Ctrl-C after the checkpoint or
  metadata write in progress instead, bounded by the StopTimeout.
- **A CLI that finished** ends its process with its exit code as soon as its
  exit handlers ran, so a signal while it exits cannot turn `0`, `1` or `2`
  into `-15` or `-2`.

## JSON output

In either output format the logs and the EMF records of `--metrics-sink
cloudwatch` go to stderr, so stdout holds only the run's output. In text
mode on a console stream that is no terminal (a file, a pipe, a task's
log stream) no line is wrapped or cropped at 80 columns, a panel's or a
table's included (each is drawn as wide as its widest line), and every CLI
prints its result alone on stdout, with the banner, settings, progress,
warnings and errors on stderr: `run-ingestion ... > summary.txt` keeps the
results summary (and `--estimate`'s table), `run-eval ... > scores.txt` the
summaries and the comparison, `prepare-benchmark ... > out.txt` what it
wrote. `run-rag --query` prints its result as plain text, the answer, its
citations and a sources line (`--verbose`: every source):
`run-rag --query ... > answer.txt` keeps the answer.
`--output-format json` prints one JSON document to stdout and moves the
banner, progress and logs to stderr, so the output pipes into `jq`. Every document
starts with `version`, the package version that wrote it, and has the run's
`status` and `exit_code`: `"completed"` and `0` for a success (a
`run-ingestion` result keeps its run's status), the failure keys of
[Failures and interruptions](#failures-and-interruptions) otherwise. A
script can branch on them alike for every CLI; `run-console`'s `serving`
document, printed while it serves, has no `exit_code`. The document holds:

- **`run-rag`**: `success` and the answer or the search results; a failed
  query has `"success": false` and its `error` (exit `1`). An answer's
  `search_results` leaves out `results`, which repeat its `sources`, unless
  `--verbose` (they also hold the results the context budget cut). From the
  one view of an answer every surface reads (`AnswerView`): `degraded` (the
  steps it was given without: `step`, `reason`, `error_type` and
  `error_class`, the failed step's [class](#exit-code-2), `null` for a step
  that failed without an error),
  `degraded_error`, `citations_unresolved` (the lineage reads that failed,
  in the same shape), `uncovered_text_units` (of a `global` search: how many
  text units of the namespace no community report covers, so it
  [did not see](../concepts/retrieval.md#what-global-does-not-see); else
  `0`), `error_class` (of the error answer under
  `processing.ignore_errors`, else `null`) and an answer's `written` (the
  model-written sections it may cite). Its `metadata.query_id` and
  `metadata.trace_id` are the ids of the query's log lines and trace (no
  trace id when tracing is off or the trace was not sampled), and
  `metadata.outcome` how the query ended, the value its
  [audit record](./telemetry.md#audit-record) names (`answered`,
  `abstained`, `blocked`, `error` for the error answer of
  `processing.ignore_errors`, `refused`). An answer always holds
  `metadata.abstained` (`false`) and `metadata.abstention_reason` (`null`)
  unless it declined: a declined
  answer is a success (exit `0`) with `metadata.abstained: true` and
  `metadata.abstention_reason`: `no_context` (every store read answered and
  none found a context; one that failed fails the query instead, under a
  query limit too: `RetrievalFailedError`, `failure`, exit `1`),
  `no_reports`, `query_limit`,
  `marker`, `insufficient_context`
  ([Declined answers](../guides/query.md#declined-answers)),
  `no_relevant_report` (`global` read its community reports and none answers
  the question; not a verdict on the documents) or
  `content_filtered`, when the model provider's content filter or
  guardrail stopped the answer model's response or a step that read the
  retrieved context (a `global` map, a `drift` primer or expansion, the
  `iterative` controller) (Bedrock `stopReason`
  `content_filtered` or `guardrail_intervened`, an Anthropic `refusal`, an
  OpenAI-compatible `finish_reason` `content_filter`): the answer is then
  the fixed decline, not the text the filter left, and one WARNING names
  the stop reason. A new reason may be added; a value is never renamed.
  A `--mode search` (as `kg_search` and the Python `search`) that found no
  results while a store read it needed had failed fails the same way
  (`RetrievalFailedError`, `failure`, exit `1`) rather than returning none.
- **`run-ingestion`**: with `--verify-metadata`, `pipeline_id` and
  `"metadata_valid": true` (a missing or corrupt record exits `1` with the
  status document below). Otherwise the pipeline id, the status, the run's
  wall-clock time (`duration_seconds`), `visualization_data` (the path of
  the namespace's `visualization_data.json` for `run-visualization`: the
  one a full build wrote, or an earlier one that already shows the stores;
  `null` when there is none, as after an incremental run that changed the
  graph: [Visualization](../guides/visualize.md#input-and-output)), the model
  calls and tokens of the stages the run executed (`token_usage`; also in
  the status document of a run stopped at its budget, the stage it stopped
  in included), with `models.prices` set their USD, priced as a query's:
  `cost_usd` when every language model and reranker they called has a
  price, else `unpriced_models` naming those without one (an embedding
  model without one is left out of `cost_usd` and named there too), the
  per-stage results, and these counts:
  - `failed_documents`: the documents the run recorded `FAILED`. A model
    outage that fails every unit records none; one that fails some units
    records their documents, retried by the next run without counting toward
    `indexing.max_document_failures`. A document whose text unit the
    embedding model or the store refused for its content (a chunk over the
    model's input) is counted toward it, also by a run the indexing stage's
    failure rate failed (exit `1`), and is skipped once it reaches it
    (`documents_excluded`; see [Operations](../operations.md), "Text units
    refused for their content").
  - `units_failed`: the text units a stage failed on, indexed without that
    stage's output (not indexed at all when the run stopped before its
    indexing stage) and extracted again by the next run. Counted in a full
    build too, where no registry records a document `FAILED` and
    `failed_documents` stays 0; the run ends with a WARNING naming them by
    stage and cause.
  - `pending_writes`: the item writes (entities, relationships, claims,
    communities, reports) that failed and are noted for the next run, which
    writes them again; their documents stay indexed. 0 when every write
    landed (see [Operations](../operations.md), "Write failures").
  - `writes_given_up`: the noted items the run gave up because the stores
    refused them `indexing.max_document_failures` consecutive runs; a
    WARNING names each by kind and id.
  - `documents_retrying`: the documents failing another consecutive run for
    an error not their own. An outage or a setting never excludes them; each
    file and its run count is also warned of.
  - `documents_without_claims`: the documents indexed without the claims of
    some text units, whose claim extraction failed for an error of their own.
    Not counted as failed; also in the summary.
  - `documents_excluded`: the documents left out because they failed
    `indexing.max_document_failures` consecutive runs unchanged, at the same
    extraction settings and, if only their community reports counted a
    failure in the last run that counted one, the same report settings (a
    change of either starts the count over); also in
    the summary.
  - `documents_quarantined`: the documents this run quarantined, not
    processed because processing their content killed
    `indexing.max_document_attempts` consecutive runs (what those attempts
    wrote is removed). Failures of the run: `--max-failure-rate` counts
    them. Later runs count such a document as unchanged, as an excluded one.
  - `documents_deferred`: the new or changed documents left for a later run
    while runs keep dying (the run processes half of the suspects); not
    failures, and not counted by `--max-failure-rate`.
  - `files_skipped`: the corpus files of a type no loader reads (a `.docx`
    without the `docx` extra, a suffix no loader registers), which one
    WARNING names with the remedy.
  - `files_failed`: the corpus files that failed to parse or load (an empty
    or broken file, a binary file with a text suffix), not indexed, and the
    files and folders that could not be read (each counts once, whatever it
    holds); an
    incremental run keeps what they indexed before (for a pre-parsed
    `Document` JSON, see
    [Keep the corpus in place](../guides/incremental.md#keep-the-corpus-in-place)).
  - `documents_processed` and `entities_extracted`: the documents the run
    processed and the distinct entities their extraction found (a run that
    processed some and extracted none indexed no graph of them).
  - `delta`: what the doc-status registry's diff found, `new`, `changed`,
    `unchanged` and `deleted` documents (an `indexing.reset` run counts every
    document of its corpus new, and in `deleted` the documents it drops:
    those gone from the corpus and those of the namespace's other source
    scopes, which a WARNING names by scope), or `null` with the registry off. `retried` counts the
    `changed` documents whose content did not change: recorded `FAILED`,
    they are processed again. `reused` is `true` for a run that ran no
    diff: one that resumed its pipeline id (a finished pipeline id run
    again, a run after a stop, a later `--enabled-stages` window) reports the
    delta of the run of that id that loaded the documents, and indexes it
    again; a run under a new pipeline id diffs the corpus. The documents a
    run deletes are named in one INFO line (the first 20).

  `--max-failure-rate RATE` (off by default) exits `1` when more than `RATE`
  of the corpus the run covered failed: `files_failed`, the documents
  recorded `FAILED`, the documents indexed without the output of a stage
  that failed one of their text units and the documents it quarantined,
  over those, the documents the run processed and the `unchanged` documents
  of its `delta` (a run all of whose
  documents failed breaches it at any value). So a file that keeps failing
  counts as one of the corpus on every rerun, not as the whole of a rerun
  that changed nothing. The document then also has the `error`, `exit_code`
  and `status` `failed`, and the stage results stand: rerun to retry the
  failed documents.

  And `build_record`, the namespace's build record after the run: `written`,
  `kept` (the run wrote nothing; the stored one stands), `failed` (no index
  took it; the next run writes it again), `missing` (none stored, none
  written), `unsupported` (a vector store without index metadata), or
  `null` when the indexing stage did not run. Until a record is stored,
  queries take the namespace to hold what their config builds; a run that
  exits `0` with `failed` or `missing` also says so in its summary. And
  `rebuild_due`: by namespace, the reasons the records it wrote are due for a
  rebuild (each `kind`, `remedy`, `detail` and `settings`, as
  `run-describe`'s `rebuild`; the run's community drift too), `{}` when none
  is
  ([Incremental indexing: Rebuild due](../guides/incremental.md#rebuild-due)).
  And `report_coverage`: by namespace, what the community reports leave out by
  the records it wrote (`reports`, `uncovered_text_units`,
  `uncovered_documents`), `{}` when it wrote none, the namespace keeps no
  reports or the store could not tell.
- **`run-ingestion --estimate`** (nothing is run): `documents` (those
  left after `processing.deduplicate`), `text_units`, `text_unit_tokens`,
  `stages` (each estimated stage's `stage`, `role`, `model`, `calls`,
  `input_tokens`, `output_tokens`, `usd`, `null` without a price;
  `bound`: `exact`, `at most` or `about`, over the units of an intelligent
  chunking, text translated into another language or the community reports,
  counted at their measured rate per output token the extraction is
  estimated to write; `output_rate_model`, the model its output rate was
  measured on, `null` for a stage whose output was not measured; and
  `output_ratio`, what its `output_tokens` are of that rate's amount: `1.0`
  on that model, its model's measured ratio, or `null` where none was
  measured), their totals `calls`, `input_tokens`, `output_tokens` and `usd`
  (`null` when a model has no price), the `unpriced_models`, `not_estimated`
  (the graph-dependent stages without a measured rate, each with what it
  calls the model for) and
  `output_tokens_per_input_token`
  ([Ingest: Run budget and cost estimate](../guides/ingest.md#run-budget-and-cost-estimate)).
- **`run-eval`**: the `output_directory`, `upload_error`, the `files` it
  wrote there, relative to `output_directory` (`runs`: each run's
  `strategy`, `repeat` and its `results`, `reports` and `summary` file, the
  ones written: `evaluation.save_detailed_results: false` writes the summary
  only; `comparison`: its `json`, `csv` and `md` file, `null` for a single
  run), each run's summary
  (`runs`), the `comparison`, the failure-budget breaches
  (`failure_budget_breaches`) and the failed gates (`gate_failures`); a
  breach, a failed gate or an upload error exits `1`.
- **`run-visualization`**: the `data_path` it rendered (an export, or the
  file it built from the stores), the `output_directory`, the written `files`,
  the `failed_renderers` (each failed renderer's error) and the
  `skipped_renderers` (each default renderer left out for a missing extra,
  with why); an empty list (nothing rendered) or a failed renderer exits `1`.
- **`run-describe`**: the namespace's description (`suffix`, the namespace
  (`--namespace`, `processing.document_parsing.namespace`; the key keeps
  its old name), `namespace`, the registry namespace (the namespace,
  `indexing.additional_suffix` and the store tag),
  `build`, `build_record` (`present` or `missing`: then `artifacts` are
  what the config builds), `artifacts`, `methodologies`, `strategies`, `auto_routes`,
  `report_coverage` (`reports`, `uncovered_text_units` and
  `uncovered_documents` of the build record, or `null`),
  `indices`, `registry`, `rebuild` (each reason's `kind`, `remedy`, `detail`
  and `settings`), `registry_unavailable` (why the registry could not
  be read, else `null`), `exists`, `artifacts_from` (`build_record` or
  `config`), with `--documents` the `documents` of those statuses, each with
  `doc_id`, `file_path`, `status`, `error_info`, `failure_count`,
  `retry_count`, `attempt_count`, `written_by` and `updated_at`) and
  `export` (its `path`, `format`, `suffix`, `counts`, `truncated` and
  `missing` kinds, `graph`, the graph store's census of its entity vertices
  and relationship edges, and `graph_unavailable`, why it could not be read,
  else `null`; or `null` without `--output-path`); a namespace that holds no
  index exits `2`,
  unless the registry holds records of it and nothing is exported
  ([Inspect and export](../guides/inspect.md)).
- **`run-prompt-tuning`**: the `output_path`, the `profile` and, with
  `--schema-out`, the `schema_path`.
- **`prepare-benchmark musique`**: the `output_directory`, the `benchmark`
  label and the counts written (`questions`, `paragraphs`); with `--hops`, the
  answerable questions per hop count (`hops`); with `--unanswerable`, the
  `answerable` and `unanswerable` counts and `unanswerable_filter`
  (`requested`, `kept`, `examined`, `excluded_twin`, `excluded_contaminated`,
  `excluded_no_twin`). Too few unanswerable questions passing the filters,
  `--unanswerable` with an answerable-only file, `--hops` quotas with
  `--limit` or above the questions of a hop count exit `2`.
- **`prepare-benchmark structural`**: the `output_directory`, `benchmark`,
  `seed`, `size`, and the counts written: `questions`, `documents` (corpus
  files), `nodes` and `edges` (the seed graph) and `templates` (the
  questions per question template).
- **`prepare-benchmark assertions`**: the `output_directory` and the
  generation report (also `generation_report.json`): `benchmark`, `license`,
  `seed`, `settings`, `language`, `models` (`generation`, `embedding`),
  `corpus` (`text_units`, `sampled_units`, `clusters`), `questions` (per
  class), `assertions` (their total), `dropped` (per reason) and `usage`
  (the model calls and tokens per step). A run that generated no question
  exits `1`.

A flag of another benchmark than the one named (`structural --limit`) exits
`2`.

### Failures and interruptions

Every failure has the same keys, in a status document or in a result that
shows the failure:

| Key | Value |
|---|---|
| `status` | `"failed"` (`"interrupted"` for a stopped run; a `run-ingestion` result keeps the run's own status) |
| `exit_code` | The process's exit code |
| `error` | The message, when there is one |
| `error_class` | The class of the failure ([`ErrorClass`](#exit-code-2): `invalid_argument` for a refused command line, `configuration` for a config that does not load, `failure` for a run that failed without an exception); the stable key to branch on. A stopped run has none |
| `retryable` | Whether the same request can succeed later unchanged: the class's ([table](#exit-code-2)) |
| `error_type` | Informational, may change between releases: the exception's class name (`ConfigurationError`, `QueryTimeoutError`, `StoreConnectionError`, `ModelUnreachableError`, `PipelineExecutionError`, ...), `UsageError` for a refused command line, `FailureBudgetExceeded` or `RegressionGateFailed` for `run-eval`, `RunFailed` for a run that failed without an exception (nothing rendered), `Interrupted` for a stopped run |
| `outcome` | A failed query's only (`run-rag`): how it ended, as its audit record names it (`failed`, or `refused` for a request to change) |
| `query_id`, `trace_id` | A failed query's only (`run-rag`): the ids of its log lines and trace, when known (`trace_id` with a sampled trace). The MCP server ends a tool error's message with them (`(query_id: ..., trace_id: ...)`) and the console's error event carries them |

A run that printed its result prints nothing more; the result shows the
failure with these keys: a failed `run-rag` query (also with
`"success": false`), a `run-ingestion` run a stage failed, a `run-eval`
breach, gate or upload error, a `run-visualization` run that rendered
nothing or lost a renderer. A run that did not prints a status document
instead:

- A run stopped by a signal before it printed prints
  `{"status": "interrupted", "exit_code": 143, "error_type": "Interrupted"}`
  (`130` for Ctrl-C).
- A run that fails before it printed prints
  `{"status": "failed", "exit_code": 1, "error_class": ..., "error_type": ...}`
  (or `2`) with the `error` it failed with, an argparse error included.
- That holds from the first moment: a SIGTERM while the CLI still loads, or
  after it printed its result while the process exits, exits `143` too, and
  a Ctrl-C while it loads `130` (the status document only while loading; a
  SIGINT the parent ignores, as `nohup` does, stays ignored).
- A `run-ingestion` result whose run a stage failed carries the same `error`,
  `exit_code`, `error_class` and `error_type`: the first failed stage's, its
  items' dominant cause when they failed (`model_unreachable` and
  `ModelUnreachableError`, naming the server, when every call was refused by
  a model server that was down; the throttling or server error that
  outlasted the calls' retries, by its type, error code and HTTP status and
  how many calls it ended, as the model's, its quota's or the service's, not
  the documents'; calls that passed their call timeout as a timeout, with
  that timeout and the settings to change, `providers.llm.timeout_seconds`
  and `processing.max_concurrency`; each stage also has its `error_class`). `run-ingestion` adds the `pipeline_id` to resume with
  (once the run resolved it) and, when a stopped run's next run on the
  namespace must wait for writes possibly still in flight (this run's, or
  those of the run whose expired lease it took over),
  `next_run_writes_from` (UTC, ISO 8601).

One run prints no JSON: a `run-ingestion` resume whose cached stages fail
the integrity check (a changed setting or an incomplete cache; not a
corpus that changed under an incremental pipeline id) asks on the terminal
whether to continue, naming the cause (a loading setting, a stage's settings
or cache, or a corpus that changed with the doc-status registry off), and an
answer of no exits `0` with nothing on stdout. Pass `--yes`
(or `--confirm-integrity`) to continue; without a terminal the question stops
the run with exit `1` and the status document, whose `error` holds the
question. A `--force-rebuild` or
`--reset` run (`indexing.reset`) asks no such question, nor does the run after
a reset.
