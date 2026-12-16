# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Upgrading

From 0.4.0.
1. Library code that catches `AWSServiceError` for a credential error met while a Bedrock model id is resolved
   (building a Bedrock model or chain with no valid AWS credentials) now gets `ModelConfigurationError` (an internal
   class, not exported: a `ConfigurationError` and a `ModelError`), not an `AWSServiceError` (*Fixed*; `run-rag` exits
   2 on it): catch `ConfigurationError` there. A query embedding the provider refuses for its model or credentials is
   raised as that error too, no longer wrapped in `EmbeddingModelError` (`ModelError` catches both), and an AWS profile
   in no config file is a `ConfigurationError` where boto3's `ProfileNotFound` was raised.
2. A `run-ingestion` run a stage failed on a `ConfigurationError` (such as a model id the provider refuses) exits 2,
   not 1 (*Fixed*): a script that reads only exit 1 as a failed run reads 2 as one too.
3. An `indexing.reset` run that would drop another source scope's documents now asks first (*Changed*), as one that
   drops another scope's seed graph documents did: a run with no terminal (a deployed task, CI, a pipe) stops before it
   writes, exit 1 (`ConfirmationDeclinedError`, naming `--confirm-reset`). Add `--confirm-reset` (or
   `UKR_CONFIRM_RESET=1`, or `--yes`) to a non-interactive reset of a namespace that also holds other corpora, or pass
   `DataIngestionPipeline(..., confirm=...)` from Python; a namespace of one source scope asks nothing.
4. `DataIngestionPipeline.insert_documents` raises `InvalidArgumentError` for a mapping that is no valid document (an
   id that is no relative path, a misspelled key), naming its index and each invalid field, where pydantic's
   `ValidationError` escaped (*Changed*). Both are `ValueError`s; code that catches `pydantic.ValidationError` from
   `insert_documents` catches `InvalidArgumentError` (or `ValueError`) instead.
5. A `run-eval` result saved with `answer_scoring.answer_contains_reads: first_line_v2` (0.4.0 and earlier
   development builds) is not compared with a run of now, which records `first_line_v3` (*Fixed*): it read a bold
   answer sentence with the line after it, so its `answer_contains`, and its `exact_match` and `token_f1` under a
   `first_line` or `extracted` `answer_span`, read other text. Score its saved answers again:
   `run-eval --from-results <its results> --rescore`.
6. `prepare-benchmark musique` assigns the tune and test halves by groups of questions that share a sub-question
   (*Changed*), so a MuSiQue dataset prepared before holds some questions in the other half: on the full dev set
   925 of 2,417 move (a question linked to no other keeps its half). Prepare it again for `--split`, and read
   tune and test results published under the earlier rule (`prepared.json` without `split_rule`) as that rule's.
7. A corpus in Bengali, Tamil, Telugu, Kannada, Malayalam, Gujarati, Gurmukhi, Odia, Sinhala, Tibetan, Georgian,
   Armenian, Ethiopic, Lao, Myanmar, Khmer, Syriac or Thaana text is chunked at the token estimate's measured rates
   for those scripts (*Fixed*): a new chunk holds fewer characters. A document indexed before keeps its chunks, sized
   at the old rate, until its file is edited or a reset run (`--reset`) re-chunks and re-extracts every document of
   the scope; an incremental run reports them `unchanged` and warns about nothing. A reset of a namespace that also
   holds other source scopes asks first and drops their documents (step 3: `--confirm-reset`). A document recorded
   `FAILED` (a chunk the embedding model refused, step 8) is re-chunked when it is retried. No setting changes.
   Switching to `processing.chunking.length_unit: chars` does not keep the old chunks either: like any chunking
   setting, it re-chunks and re-extracts every document of the scope.
8. A document whose text unit the embedding model refuses for its input (a chunk over the model's limit: Titan's
   `Too many input tokens`) now counts toward `indexing.max_document_failures` (*Changed*): after that many runs
   (default 3) it is no longer retried, stays `FAILED` with its other text units indexed, and is counted in
   `documents_excluded`, not `failed_documents`. A job that waited for such a document to index on a later run of
   unchanged content must lower `processing.chunking.max_chunk_size` for the corpus, then edit the file or raise the
   limit (a changed file is retried at once). Library code that implements a custom embedding factory may define
   `is_item_error(exc)` to say which of its errors are the text's own; without it an HTTP 400/413/422 counts.
9. A document given with filters (`InputDocument.filters`, a pre-parsed document's `filters` metadata, a seed graph's
   `filters`) or with a cited name other than its id's last segment (`InputDocument.file_name`) is classified changed
   once by the first incremental run after the upgrade (*Fixed*): its content hash now covers those attributes. It is
   indexed again from its stored extractions (no model call; its texts are embedded again). Corpus files hash as
   before.
10. A namespace indexed with `aws.bedrock.ingestion_effort` set and `aws.bedrock.default_effort` at another value
   than its default (or `fast_effort` at another value while no ingestion role runs on the fast tier) re-extracts its
   documents once on the first incremental run after the upgrade (*Fixed*): that knob no longer keys ingestion. Every
   other configuration keeps its keys.
11. Scripts that read `run-rag`'s exit code or `metadata.abstention_reason`: a query that found no context after a
   store read it needed had failed (an OpenSearch search answering HTTP 500, a transient graph traversal failure)
   now fails, exit 1, error class `failure`, `error_type` `RetrievalFailedError` (*Changed*), where it declined with
   exit 0 and `abstention_reason: no_context`. Read it as the store's outage it is: retry the query, or read the log
   for the failed reads; a `run-eval` counts it as a failed query, not a correct decline. A `no_context` decline now
   means every read answered.
12. A `run-mcp-server --transport streamable-http --allow-remote` that clients reach with no proxy in front (the MCP
   guide's private network whose every client may read the namespace) needs `--allowed-host`, once for each host name
   and address its clients use (*Security*). A server behind a proxy or gateway that owns the headers needs no change.
13. A parsed file's metadata no longer sets a key ingestion sets (*Fixed*, see Security): a PDF whose information
   dictionary holds an `/Index` entry is written into the run's namespace (`--namespace`), with a WARNING that names
   the files. `run-describe --namespace <ns> --documents processed` lists each document of a namespace with the
   pipeline id that wrote it, a document that a run of another namespace wrote included; a reset of the namespace
   (`--reset --confirm-reset`, whose question names the namespace and source of the run that wrote it) rebuilds it
   from its own corpus without such documents. A record whose content hash a file's `/Unparsed_content_hash` entry set
   is read again by the first run (one re-extraction). The first run of a namespace that held such a file can stop
   with the reset advice of `The doc-status registry lists indexed documents ...`: that reset rebuilds the run's
   namespace alone. A pipeline id whose parsing an earlier run completed parses again when resumed (the stage cache
   format moved; `--confirm-integrity` answers the question). A pre-parsed `Document` JSON with
   `unparsed_content_hash`, `source_kind` or `seed_graph` is loaded as an ordinary document (a WARNING names it), and
   `DataIngestionPipeline.insert_documents` now refuses those three metadata keys, as it refused `index` (*Changed*).
   A reset whose documents name another namespace in their `index` metadata (a pre-parsed `Document` JSON) asks first
   (`--confirm-reset`).
14. A document that an earlier release excluded because only its community reports counted a failure
   (`indexing.max_document_failures` runs) stays excluded when a report setting changes (*Fixed*): its record holds no
   `DocStatusRecord.report_settings_fingerprint`. Raise `indexing.max_document_failures` for one run, or edit the
   file, to retry it; the raised limit also retries the documents that their extraction excluded. A document that is
   not excluded yet gets the field in the next run in which only its community reports count a failure.

### Added

- Tracing: a retriever call's `kg_rag.retrieve` span is also an OpenTelemetry GenAI retrieval span
  (`gen_ai.operation.name` `retrieval`, `gen_ai.retrieval.top_k`, and with `observability.capture_content`
  `gen_ai.retrieval.documents`, ids and scores only), so a generic GenAI trace backend classifies it without a vendor
  mapping ([Telemetry](docs/reference/telemetry.md)). The `kg_rag.*` attributes stay; the attribute-filter check and
  the neighbourhood edge read are not labelled retrievals.
- A query of a graph-reading strategy (`local`, `drift`, `mix`, `hybrid`, `ppr`, `iterative`, `structured`) on a
  namespace whose build record names an extracted graph that the graph store holds nothing of (`providers.graph`
  pointing at another file or endpoint, a relative `sqlite_path` read from another directory, a restored or recreated
  graph) is reported degraded: a `graph_store_empty` entry in `metadata.degraded`, error class `configuration`, and
  one WARNING per namespace naming both stores ([Troubleshooting: Queries](docs/troubleshooting.md#queries)). It
  still answers, from the entity index alone, and exits 0. Such a query read as a full answer: on 100 questions every
  top 10 changed with no query flagged degraded. The check is one one-vertex read per namespace every 5 minutes.
- The CDK observability stack saves three Logs Insights queries over the task log group (free): `<prefix>/run-errors`
  (the runs' ERROR records with their `pipeline_id`, `stage` and `error_class`), `<prefix>/query-outcomes` (the queries
  by `outcome`, `error_class` and `strategy`, from their audit records) and `<prefix>/spend-per-day` (the queries' and
  ingestion runs' model USD per day) ([Alarms](docs/operations.md#saved-log-queries)). The failure notification names
  the first (`logs_insights_query`), and a failed stage's log record carries its `error_class` beside its `stage`:
  why a run failed took a hand-written query.
- `search.iterative_search.base: ppr`: `iterative` over HippoRAG 2's PageRank, which
  now reads a query's `entity_focus` (the bridge entities of each follow-up round) as extra entity seeds, picked as
  `local` picks its query entities. On a MuSiQue index of all four methodologies it answered at least as well as over
  `mix` (`answer_contains` +4.3 [-1.4, +10.0], exact match +7.9 [+2.1, +15.0]) at 30% of its cost a query
  ([evidence](docs/concepts/defaults-and-evidence.md#a-ppr-base)). It needs a namespace that holds `hipporag`.
- `scripts/pack_evidence_record.py` packs one evidence run (its saved runs and comparison, with a `record.json` index
  of SHA-256s, versions and the dataset hash) as `<name>.tar.gz`, the release asset the maintainer uploads and an
  evidence section names; it refuses a dataset that is not a public benchmark the package prepares, and uploads
  nothing. The 2026-12-04 record packs to 5.6 MB and rebuilds from the extracted asset with all 1,941 comparison
  numbers equal.
- `run-eval --from-results ... --export bedrock-rag` writes each saved run as the dataset of an Amazon Bedrock
  Evaluations retrieve-and-generate job that brings its own inference responses (JSON Lines, one record per answered
  question with its gold answer, answer, answer model and retrieved passages), so the same answers can be judged by
  Bedrock's RAG metrics. The JSON result lists the files in `files.exports`.
- `run-eval` says in one WARNING which answers its evaluators will not score: the items that carry `assertions` while
  the `assertion` evaluator is off, and those with no gold answer, reference sources, expected entities or assertions,
  which only `--pairwise-judge` scores. A run on `prepare-benchmark assertions` output with the default evaluators
  scored no answer and said nothing. `prepare-benchmark assertions` ends with the `run-eval` line that scores what it
  wrote.
- Every paired delta of a `run-eval` comparison says what the run could detect: `standard_error`, `mde` (the smallest
  difference found with 80% power at the interval's level; `adjusted_mde` at its family's alpha / m) and, with
  repeats, `variance` (the shares between `questions` and `repeats`). One line under the comparison table states it
  for the primary metric, with what twice the questions or twice the repeats would detect.
- `models.prices.<model>.cache_write_1h_per_million_tokens` prices the writes to the 1-hour prompt cache
  (`aws.bedrock.query_prompt_cache_ttl: 1h`), and the usage records count them apart, `cache_write_1h_input_tokens`
  (part of `cache_write_input_tokens`, from Bedrock's per-TTL `cacheDetails`). Unset, they are priced at
  `cache_write_per_million_tokens` as before, a lower bound.
- `run-eval --output-format json` names the files it wrote (`files`, relative to `output_directory`): each run's
  `strategy`, `repeat` and its `results`, `reports` and `summary` file, and the comparison's `json`, `csv` and `md`
  file, where a script had to glob the `<strategy>_<timestamp>_<random>` names. The names are unchanged.
- The MCP server sends a client that asks for progress (a `progressToken`, an SDK's `progress_callback`) the steps
  of a `kg_answer` call as `notifications/progress`: `start <query_id>`, `routed <strategy>`, `sources` and
  `answering` (on the fake models over stdio the first arrives at 0.02 s of a 0.64 s call); `kg_search` sends
  `routed <strategy>`. A client that asks for none gets the same result, read as before; a failed notification
  never fails the call.
- Every query's outcome is computed once, by the chain, and every surface reports that one: a result's
  `metadata.outcome` (`RAGOutput`, `SearchOutput`, `run-rag --output-format json`), a failed query's `outcome` in the
  `run-rag` failure keys, and the console's history row, which re-derived it; the value is its audit record's
  (`answered`, `abstained`, `blocked`, `error`, `failed`, `refused`). A `run-rag` answer document always holds
  `metadata.abstained` (`false`) and `metadata.abstention_reason` (`null`) when it did not decline, as the MCP result
  always did.
- Two error classes name conditions that were `failure` (masked as an unexpected error on every surface), and every
  failure says whether a retry can clear it. `resource_exhausted`: a model call the provider refused for capacity
  after its retries (HTTP 429, 503 or 529, Bedrock `ThrottlingException`, `ServiceQuotaExceededException`,
  `ServiceUnavailableException`, `ModelNotReadyException`), with a message naming the error and the remedy (retry
  later, lower `processing.max_concurrency` / `search.max_concurrency`, raise the quota); `content_refused`: a model
  call that read only the question stopped by the provider's content filter (a call that read the context still
  declines, `content_filtered`). `retryable` (`true` for `timeout`, `store_unreachable`, `model_unreachable` and
  `resource_exhausted`) is in the CLIs' JSON failure keys, the console's API errors and its Ask error event. Exit
  codes are unchanged (both exit 1); the console answers `content_refused` with HTTP 422 and `resource_exhausted`
  with 503 where both were 500 ([exit codes](docs/reference/exit-codes-and-json.md#exit-code-2)).
- Each degraded step (`degraded`, `citations_unresolved` on every surface: `run-rag` JSON, the MCP `kg_answer` and
  `kg_search` results, the console, `RAGOutput.metadata`) carries `error_class`, the failed step's error class
  (`store_unreachable`, `timeout`, `failure`, ...; `null` for a step that failed without an error) beside its
  `error_type`, so a throttled map call and a bug in one read apart.
- The wheel carries the console's built web client (about 8 MB more, mostly the fonts, with the licences of the fonts
  and npm packages it bundles), so `pip install 'unified-kg-rag-on-aws[console]'` and `run-console` open the console
  with no Node.js and no clone: an installed `run-console` serves the copy in the package when neither
  `UKR_CONSOLE_WEB_DIRECTORY` nor a source checkout's `console/web/dist` applies. A `console-wheel` CI job installs a
  wheel built that way in a clean environment and checks that `run-console --backend local` serves the client's
  `index.html`; the release build runs the same check on the wheel it publishes.
- `--show-config` on every CLI that takes the provider flags prints the effective configuration (defaults, `backend`
  preset, file, `UKR__` variables and flags applied; secrets masked) and exits 0 without running; with `--origin` it
  prints each setting a layer sets or that is not at its default with where its value comes from (`flag`,
  `env <variable>`, `file <path>`, `preset backend=<backend>`, `derived`), as text or, under `--output-format json`,
  JSON ([Configuration](docs/guides/configure.md)).
- [Configuration Essentials](docs/reference/configuration-essentials.md): a generated page of the settings most
  deployments set (the keys `config-template.yaml` shows and the configure guide's table names), each tagged
  `tier: essential` in its field's JSON schema; every other setting is advanced. A test keeps the tags equal to those
  keys.
- `run-describe --export-format nquads` (and `export_graph(format="nquads")`) writes the entities and relationships
  as RDF N-Quads, each statement in the named graph of every document whose text units state it, so the provenance
  stays queryable in an RDF store ([Inspect and export](docs/guides/inspect.md#exported-graph)). The file reads back
  as a `kind: rdf` seed graph with the same entity and relationship ids and types. Opt-in; the default export is
  unchanged.

- `run-describe --entity NAME|ID [--max-hops N] [--limit N]` looks up one entity and, with `--max-hops`, its
  neighbours and the relationships among them, printing the records the MCP server's `kg_get_entity` and
  `kg_neighbors` return, read by the same tools ([Inspect and export](docs/guides/inspect.md#look-up-an-entity)).
  Before it, only the MCP server and the console reached one entity of an index.

- An agent skill, [`skills/unified-kg-rag/SKILL.md`](skills/unified-kg-rag/SKILL.md): when to use which CLI, the
  ingest, ask/search, inspect and compare flows with `--output-format json`, and how to branch on `exit_code`,
  `error_class` and `metadata.abstained`, with the MCP server as the alternative. `tests/unit/test_docs_cli_flags.py`
  checks every `run-*` command line in it, the guides, the READMEs and CONTRIBUTING.md against the CLI parsers (a
  page that names a removed flag now fails) and the skill's JSON keys against the references.

- Docs: a generated [Python API Reference](docs/reference/python-api.md) lists every name `unified_kg_rag` exports, by
  group, with its kind, defining module and summary, and a "Start here" list of the names a first program uses.
  Fourteen exports (`ConversationKey`, `RebuildReason`, `StoredAnnotation`, ...) were named on no page.
  `scripts/gen_api_reference.py --check` and `tests/unit/test_api_reference.py` keep it current.

- `GraphQueryExecutionError` is importable from the package root (`from unified_kg_rag import
  GraphQueryExecutionError`): a `GraphQueryPort` plugin raises it for a query the store failed without being
  unusable, and had to import it from an internal module.
- Python 3.13 is supported: `requires-python` is `>=3.11.5, <3.14` and the package carries the 3.13 classifier. CI
  runs the suite on 3.13 as a required check (`newest-python`, which replaces the non-blocking `python-3-13` early
  warning that lifted the cap in its own checkout), and the optional-parser and licence checks on 3.13 too. The lock
  keeps every version and gains their 3.13 wheels.
- Saved evaluation results map each `[n]` of an answer to its context: a result's `citations` lists every numbered
  section of the context in marker order (`marker`, `cited`, `section_type`, `source_id`, `title`, `file_names`) with
  `context_index`, the index of the reported source it is in `retrieved_contexts`, which is in retrieval order, not
  marker order. An additive field; results saved before it read back with `citations: null`
  ([evaluation output](docs/reference/evaluation-output.md)).

### Changed

- The data-plane image installs `libgomp1` (numba's OpenMP runtime) only when built with the `unstructured` extra, which
  is the only one that loads it, and drops the base image's own pip, which nothing in the image runs: a default image
  has one apt pin fewer to keep current and one package fewer to patch. The CI docker jobs check both.
- The embedded search engine loads an index's vectors without two full copies of them: it fills one matrix row by row
  and computes the row norms without a squared copy. At 100,000 vectors of 1,024 dimensions a cold first query peaked at
  1,269 MB above the interpreter and now at 472 MB (the file is 484 MB), with the same results and scores
  ([local mode](docs/guides/local-mode.md) states the measured memory rule).
- `search.global_search.max_map_reduce_tokens` defaults to MS GraphRAG's 12,000, where it was 8,000: on 50 sensemaking
  questions 8,000 dropped the lowest-scored key points of 6 queries, 12,000 none (at most about 1,300 more answer input
  tokens a query, none in 88% of them). Set 8000 to keep the previous budget.
- `iterative`'s default base (`search.iterative_search.base`) is `ppr`, where it was `mix`: on a MuSiQue index it
  answered at least as well (`answer_contains` +4.3 [-1.4, +10.0], exact match +7.9 [+2.1, +15.0]) at 30% of the cost
  a query, and it makes no keyword-extraction call. `hipporag` needs exactly the artifacts `lightrag` does, so every
  namespace that served `iterative` over `mix` serves it over `ppr`. Set `base: mix` to keep the previous base; an
  evaluation baseline of `iterative` (or of `auto`, which routes multi-hop questions to it) moves with it.
- A search strategy's own result (`BaseSearchStrategy.asearch`, a strategy built directly) names it by its
  `SearchStrategy` value in `SearchResult.search_strategy` (`simple`, `ppr`, `naive`), as `GraphRAGChain`'s results
  always did, where each strategy wrote a label of its own (`simple_search`, `ppr_search`, `lightrag_naive`). Code that
  compared a direct strategy call's label with those strings compares with the strategy's value.
- `iterative`'s controller call follows `processing.ignore_errors` as every other step does: one that fails (a
  throttled or failed model call, after its retries) fails the query when `ignore_errors` is off, where the rounds
  stopped there and the answer read what the earlier rounds had found (marked degraded, `controller_failed`). With
  `ignore_errors` set the run degrades as before.
- A `run-eval` dataset whose items carry assertions and no gold answer selects the `assertion` evaluator when the
  evaluators are left at their defaults (no `--evaluators`, no `evaluation.enabled_evaluators`), with a WARNING naming
  the judge: the default evaluators scored none of those answers, and scoring them took another `run-eval`. Choosing
  the evaluators keeps them as chosen.
- A `run-eval` comparison tests the diagnostics `answer_length` and `attributable_fraction` in no Holm family: they
  describe the answers and decide nothing (`attributable_fraction` never varied on 1,243 kept pairs), and each added
  one test per strategy to the secondary family. Their deltas keep `p_value` and the interval; the other secondary
  metrics' `adjusted_p_value` and adjusted intervals move slightly (one more rejection over 27 kept comparisons). The
  evaluation guide names the metrics that decide which strategy is better on each kind of dataset.
- `run-ingestion --estimate` prices the community reports: a `community_detection` row (`about`) at the stage's
  measured calls, input and output tokens per text-unit token, which `not_estimated` no longer names. The reports were
  32% to 38% of three held-out runs' USD, and the estimate that left them out came 23% to 41% under the run; with the
  row it came within +10%, +4% and -16% ([Ingest: Run budget and cost
  estimate](docs/guides/ingest.md#run-budget-and-cost-estimate)). A `processing.max_run_usd` sized from an earlier
  estimate was sized without them.
- An ingestion call reserves a thinking budget only on a model that reasons there: the output floors of the long
  ingestion prompts added the tier effort's budget (8,192 tokens at the default `high`) for every model, so a model
  that never reasons in ingestion (Claude Haiku 4.5, Claude 4.6, a local model that cannot think) asked for 1.5x the
  `max_tokens` it needs, which Bedrock reserves against the tokens-per-minute quota: Haiku 4.5 extraction asks 16,384
  (the cap), not 23,192. Models that always reason (Claude 4.7 and later, GPT) keep their `max_tokens`; the model
  factories add the budget, and `BasePrompt.output_floor` is the answer alone.
- `run-visualization`'s static centrality chart (`centrality_comparison.html`) shows each node's degree and PageRank
  and no betweenness bars by default: `graph.visualization.centrality.calculate_betweenness` is `false` at every graph
  size. Above `betweenness_auto_sample_threshold` (2,000 nodes) betweenness searches from 2,000 sampled source nodes,
  and its time still grows with the graph. On a 10,000-node scale-free graph the centrality step took 57 s with it and
  0.08 s without; on a 74,368-node graph the betweenness call alone took 7 min 45 s on one CPU. Set
  `graph.visualization.centrality.calculate_betweenness: true` for the bars. A render with betweenness off no longer
  logs that it uses sampled betweenness. The configuration reference says that sampling bounds the number of source
  nodes and that `betweenness_seed` also applies to the automatic sampling.
- A query whose retrieval found no context while a store read it needed had failed fails (`RetrievalFailedError`,
  error class `failure`, exit 1) on every surface (Python, `run-rag`, the MCP server, the console, the audit record
  `failed`), naming the first failed read and how many others failed, instead of declining `no_context` with exit 0
  (*Upgrading* 11). With the vector store answering HTTP 500 to every search the query read as a corpus without an
  answer. A failed read beside context that was found still answers, the read listed in `degraded`; a citation
  lineage read's failure still marks only the citations.
- CI: a new advisory (`pip-audit`, the `console-web` job's `npm audit`, the image scans) fails only a pull request
  that changes a dependency input (the locks, `pyproject.toml`, `docker/`, an accepted-advisory list, the scans
  themselves) and is a warning on any other; pushes to `main` and a new daily scheduled run of the `quality` and
  `security` workflows fail on any finding. An advisory published against a dependency `main` already had stopped
  every pull request until a fix landed (seven times in three weeks).
- Tests: a known flaky test can be quarantined with `@pytest.mark.quarantine(issue=..., expires=..., reason=...)`
  for 14 days at most: every job deselects it but a non-required `quarantine` CI job, which reports its outcome in
  the job summary, and past the expiry (or without an issue) collection fails in every job
  ([CONTRIBUTING.md: Flaky tests](CONTRIBUTING.md#flaky-tests)). Flaky tests had stopped pull requests one at a time
  until each was fixed.
- The release workflow builds the sdist and wheel a second time and fails unless both builds are byte-identical
  (`cmp`): the build was reproducible, but nothing checked it, so a build hook writing a timestamp would have ended
  it unnoticed.
- CI: the `test-isolation` job runs in two shards, `test-isolation (unit)` and `test-isolation (integration-property)`,
  the names the `main` ruleset now requires instead of `test-isolation`; in one job it took about 20 minutes (median),
  longer than the `quality` job, and so set every pull request's wall time. `gitleaks` is a required check too.
- `backend: local` with a Bedrock language model (local stores with Bedrock models) keeps the default
  `processing.max_concurrency` (40): the preset's 20 is sized for a local model server that queues what it cannot run
  at once, and now applies only to a local LLM, as its search budgets already did. Such a config ingests with up to 40
  model calls in flight; set `processing.max_concurrency: 20` to keep the earlier value.
- `get_config()` without a path loads a new config on every call, as it does with one: it kept one module-wide
  config, so a `UKR__` variable set after the first call was never read and one caller's change to it was the next
  caller's. Loading takes a fraction of a millisecond.
- The load WARNING for provider settings no provider reads also names `aws.bedrock.query_prompt_cache_ttl` under a
  local language model, `aws.bedrock.enable_global_profile` with no Bedrock model, and `models.rerank` with
  `providers.rerank.kind: none`, and the one for settings without effect names those the setting that selects them
  rules out (`processing.deduplicate_similarity_threshold` without `processing.deduplicate`, a role's model while its
  stage is off). One table of provider gates (`PROVIDER_GATES`) decides the warning and the stage-cache keys.
- A setting given another value than its default under a block switched off (`enabled: false`: gleaning, claim
  extraction, entity grounding, observability) is named in a load WARNING, where it was silently ignored; a value a
  `backend` preset fills in is not named. The stage-cache keys and the warning read one rule (`switched_off`).
- The console gzips a read (GET) response of 4 KiB or more for a browser that accepts it: the Graph page's payload of
  a 19,668-entity namespace crosses the documented SSH forward as 1.8 MB instead of 4.2 MB. The Ask stream (a POST)
  stays uncompressed, so its events arrive as they are sent.

- The console loads a locale's UI catalog when the locale is chosen (English stays bundled as the fallback): the
  main script chunk is 403 kB instead of 916 kB (gzip 119 kB instead of 271 kB), and the build no longer warns of a
  chunk over 900 kB. The first page waits for the start locale's catalog, so it never shows in English first.

- In text mode on a stdout that is no terminal (a file, a pipe), every CLI keeps stdout for its result, as `run-rag
  --query` did: `run-ingestion ... > summary.txt` holds the results summary alone (it held the banner, the settings
  panel and the progress lines too, about 100 lines), `run-eval` its summaries and comparison, `prepare-benchmark`
  what it wrote; the banner, settings, progress, warnings and error lines go to stderr. An error is no longer
  printed on stdout. On a terminal and with `--output-format json` nothing changes. A script that read the banner
  or an error from text stdout reads stderr (or `--output-format json`, the documented machine format).

- `<cli> --version` alone prints the version before the CLI loads (about 0.05 s instead of 1.2-3.4 s on every CLI);
  the text is the one the parser prints. `--help` still loads the CLI.

- New indexes analyze Lao, Khmer and Myanmar text (`lo`, `km`, `my`) with `icu_words`, the `analysis-icu` plugin's
  `icu_tokenizer` the indexer defines (every Amazon OpenSearch Service domain includes the plugin), instead of
  `standard`, which kept a whole run of these unspaced scripts as one token: a query word's documents were found at
  0.04-0.14 recall, 0.33-0.50 with it (FLORES-200 dev). An index built before keeps `standard` (no reset is asked);
  a reset (`indexing.reset: true`) rebuilds it with `icu_words`. A cluster without the plugin keeps
  `default_analyzer` for these languages, with one WARNING. The embedded engine splits such runs into character
  pairs, as for Thai.

- The evaluation's answer normalization (`exact_match`, `token_f1`, `answer_contains`, the graph-aware coverage)
  folds text as entity names key: it drops a zero-width space or soft hyphen inside a word, Arabic short vowels and
  Hebrew points, and casefolds (`STRASSE` is `Straße`, a final sigma a sigma), where these scored 0 against a gold
  their name key equals. One `match_fold` in `shared.utils` now holds the steps `entity_key` and the evaluation share
  (keys are unchanged). Saved scores can rise; rescore with `run-eval --from-results <results> --rescore`.

- A query in a script no language profile writes (Greek, Khmer, Georgian, Amharic, Sinhala, Armenian, Bengali, Tamil,
  Telugu, Lao, Myanmar) is translated into the index language when that script is not the index language's
  ([multilingual guide](docs/guides/multilingual.md)), where it was searched as written because its words tell no
  language: on an English index its lexical (BM25) half found nothing. Measured on FLORES-200 dev (997 English
  documents, 150 queries per language, BM25 + vector RRF), hybrid hit@5 rose from 0.25 to 0.95 for Greek and from
  0.51 to 0.95 for Khmer. Such a query now costs one translator call. Latin-script names and keywords ("Acme Corp",
  "GPT-4o") are still searched as written, and so is every query on an index whose language has no profile.

- A model call before the answer that the provider's content filter stops is treated by what it read. One that read
  the retrieved context and that the query cannot do without (`global`'s map when every batch was stopped, DRIFT's
  primer when every fold was and its report-shaped expansion, `iterative`'s controller) declines the query as a
  stopped answer does: `abstained`, `abstention_reason: content_filtered`, no answer call, `run-rag` exit 0, where
  `global` and `drift` failed with exit 1 and `iterative` answered from its earlier rounds. One that read only the
  question still fails the query (`failure`, exit 1), its message now naming the prompt and the stop reason instead
  of "an unexpected error (a store or model error)".
- The embedded engine (`backend: local`) sorts a search's hits by one key a hit, not by a Python comparison of each
  pair, and the relevance order every retriever sends (score, then id) by the hit's score and id alone: on the
  MuSiQue M index built with fake models, its sorts of 87,160 hits over 72 queries of 12 strategies take 0.2 s, not
  0.6 s, in the same order, and the `simple` strategy's median query is about 15% faster. A sort with `search_after`,
  a field whose values mix numbers and keywords, or a NaN keeps the comparison.
- `NOTICE` carries the full MIT licence notice of each ported project (microsoft/graphrag, LightRAG, HippoRAG, RAPTOR)
  and Apache Lucene's own attribution notice as its `NOTICE.txt` writes it, and the ported Lucene filters' module
  names its origin; the wheel and sdist ship the new `NOTICE`.
- The embedded engine's `arabic`, `persian` and `hindi` analyzers run the ported Lucene filters once per distinct word,
  as its Snowball and English stemmers do: they ran them on every word occurrence, so analyzing a Hindi text took about
  3x as long as in 0.4.0. Tokens are unchanged (equal on the Wikipedia Moon articles); on those articles a pass over a
  fresh cache takes about 35% less (Hindi 6.6 to 4.1 ms), and a pass over words seen before 60-80% less.
- The token estimate (models without a counting API: every prompt's usage record, every context section's budget)
  prices each distinct character once and counts a text in a fixed number of passes, not one pass per script cost: the
  per-script rates had made it 2-4x slower on non-ASCII text than in 0.4.0. Counts are unchanged (equal on 27,009 texts
  of the MuSiQue, KorQuAD, JSQuAD, CMRC and Wikipedia corpora and random mixed-script strings). Per pass over 1.5 KB
  sections it is 2.2x faster than 0.4.0 on MuSiQue and as fast or faster on Korean, Japanese and Chinese; `iterative`
  queries on the embedded stores with fake models take about 15% less at the median.
- The AWS stack's query task runs with `MALLOC_ARENA_MAX=2` (the ingestion task does not). Without it the query path's
  worker threads grew glibc malloc arenas: a console under steady load rose +350 MB in 72 minutes before the
  allocator gave it back, +50 MB with two arenas. The console and MCP guides say to set it on a server that stays up.
- The console's records (`console.sqlite3`) are opened in WAL mode, written in one transaction per change and their
  errors typed as the embedded stores' are: a full disk is a `StoreConnectionError` that says so (`store_unreachable`),
  another console's lock past 5 s a `StoreTimeoutError`, where SQLite's own `OperationalError` escaped. Its
  `console.sqlite3-wal` and `-shm` files appear beside it while a console runs.
- The Chinese, Japanese and Korean date words that claim dates read (the date unit characters, the weekdays written
  after a day, the quarter words and the calendar eras with their first years) live in the language profiles
  (`LanguageProfile.date_units`, `weekday_words`, `quarter_words`, `quarter_prefixes`, `eras`,
  `first_era_year_words`), as the month words do, instead of a word list in the claim resolver. Claim dates read as
  before.
- A text unit the embedding model refuses for its own input (the embedding factory's new `is_item_error`: a Bedrock
  `ValidationException` such as Titan v2's `Too many input tokens. Max input tokens: 8192`, an HTTP 400/413/422 from a
  local server), or the store refuses for its content, counts against its document toward
  `indexing.max_document_failures`, as an extraction rejected for its content does. Such a document was recorded
  `FAILED` uncounted and retried on every run, refused again each time; a rerun of it alone, whose refused unit was
  over `indexing.max_failure_rate` of the run's writes, failed the indexing stage (exit 1) on every run, its record
  left `PENDING` and the JSON result's `failed_documents` 0. It is now recorded `FAILED` and counted, by a run that
  fails the gate too (`failed_documents` 1, exit 1), and skipped from the run that reaches the limit on (exit 0,
  `documents_excluded`). When the model refuses every text of a write, one known-good text decides, as for a failed
  extraction batch: refused too, the model or a setting is at fault and no document counts. On six real Wikipedia
  articles in Kannada, Malayalam, Sinhala, Myanmar, Armenian and Georgian (Titan v2, default chunk sizes), the one
  document with an over-long chunk was retried and failed every run before; it now stops after three runs.
- A `UKR__` variable set to `null` sets a key that may be null to null, as `null` does in the config file:
  `UKR__MODELS__FAST=null` clears the `models.fast` the file sets, and `UKR__AWS__BEDROCK__GUARDRAIL__IDENTIFIER=null`
  turns the guardrail off where it set the id `"null"` (every query then failed on a guardrail of that name). An
  integer key that may be null (`UKR__MODELS__EMBEDDING__DIMENSION`) took no `null` at all. On a key that is never null
  `null` stays the text `null` (`docs/guides/configure.md`).
- The answer prompts ask for the answer in the query's language as an output rule the model need not announce
  ("do not mention which language it is"). With "Respond in the same language as the user's query" the model opened
  5-7% of its answers to English questions over Korean, Japanese or Chinese context with "The query is in English, so
  I answer in English" (5 of 48 per run on a Japanese corpus; 2 of 48 now), and answered more of them in the corpus's
  language (25-26 first lines in Japanese script; 18-19 now). `answer_contains` against those Japanese golds falls
  (0.60 to 0.54) because more answers are now in English: each item whose score moved was answered correctly both
  times, and read against a gold in the other language.
- `prepare-benchmark musique` hashes a question's half by its group of questions linked by a shared sub-question
  (the smallest question id of the group, over every question of the source files), so no sub-question is in both
  halves: 983 of the 1,192 test questions of the full MuSiQue-Ans dev set shared one with a tune question, 0 now
  (at `--limit 400`, 93 of 205 before). Each row records its group as `metadata.question_group` and `prepared.json`
  the rule (`split_rule`). A comparison of rows that carry groups resamples the groups for its intervals and flips
  each group's sum in its sign-flip test, as linked questions are not independent; each such delta records `groups`
  and the `bootstrap` block `question_groups`
  ([Benchmarks: Tune and test halves](docs/guides/benchmarks.md#tune-and-test-halves)).
- `indexing.reset` asks before it drops another source scope's documents (`The reset of index namespace '...' rebuilds
  it from this run's corpus alone, dropping the documents of source scope(s) <scope> (<count>) ...; continue?`),
  answered by `--confirm-reset`, `UKR_CONFIRM_RESET=1`, `--yes` or the pipeline's `confirm`, as it already asked for
  another scope's seed graph documents (*Upgrading* 3). Records without a source scope (written before scopes were
  recorded) are dropped unasked, as before.
- `insert_documents` refuses an invalid document mapping with `InvalidArgumentError` (`invalid_argument`: a service's
  400, `classify_error`), naming `documents[<index>].<field>` and why without the values, as `RAGInput.checked` does
  for a query; it raised pydantic's `ValidationError`, classified as an internal `failure` (*Upgrading* 4).
- `run-ingestion --output-directory` (`processing.document_parsing.target_directory`) names each exported document
  after its path in the source directory, `<path>.json` (`a/notes.txt` -> `a/notes.txt.json`, in a mirrored
  subdirectory), instead of `<stem>.json` in one flat directory: files of one stem (`a/notes.txt`, `b/notes.txt`,
  `a/notes.md`) were indexed as three documents but exported as one `notes.json`, the last written, without a
  warning. Nothing reads the export back; a script that reads it finds each file under its new name. A name longer
  than the output directory holds (255 bytes on most file systems: a Korean file name of 84 characters plus `.json`)
  keeps as much of itself as fits and ends in `-<digest>.json`, a digest of the whole name, so it stays unique; a
  name that did not fit was not exported (an ERROR in the log, the run completed).
- A completed `run-ingestion --output-format json` result has `cost_usd`, the USD of the calls of the stages it ran
  at `models.prices`, when every language model and reranker it called has a price, as a query's metadata and a budget
  stop's status do; with a model unpriced it has `unpriced_models` naming it instead (a budget stop's status too). Only
  the budget stop priced its calls, so a run's cost was read from the CloudWatch `llm_cost_usd` metric or computed by
  hand.
- The lexical (BM25) search of a translated question also searches the question as asked, a document's scores for the
  two summed, in every strategy that searches the question's text, on both stores: a Korean, Japanese or Chinese
  question on documents indexed as written under the default `source_language: en` was translated to English and
  searched only in English, so BM25 found nothing in the documents' own language and hybrid search read as vector search
  alone. On 150 Korean, Japanese and Chinese documents each, lexical hit@5 on questions in the documents' language rises
  from 0.20-0.32 to 1.00 ([Multilingual corpora](docs/guides/multilingual.md#translation)); a question searched as
  written, and the vector search, are unchanged.

### Deprecated
Each name below warns and still works, and is removed in 0.5.0
([deprecation policy](CONTRIBUTING.md#deprecating-a-public-name)).

- `ToolArgumentError` (`unified_kg_rag.shared.exceptions`), the name before 0.3.0 of `InvalidArgumentError`: each
  read of it warns (a `DeprecationWarning` naming `InvalidArgumentError`, the same class, which the package root
  exports). Catch `InvalidArgumentError`.

### Removed

- The `LanguageModelId` members and capability records of the nine Claude models Bedrock no longer serves (Claude 3
  Haiku, Sonnet and Opus, 3.5 Haiku, 3.5 Sonnet v1 and v2, 3.7 Sonnet, Sonnet 4, Opus 4: GetFoundationModel answers
  `ResourceNotFoundException` in six regions). A config that names one of their ids gets its Claude family default
  and one WARNING, as any id without a record; its calls failed before as after.
- The console's `GET /api/methodologies` route: no page called it (the Settings page reads the methodologies from
  `GET /api/config/schema`, the namespace view from `GET /api/namespace/methodologies`), and no document listed it.

### Fixed

- Docs: the [MCP deployment note](docs/design/surfaces.md) builds the query image with the `mcp` extra
  (`--build-arg UV_EXTRAS="--extra mcp"`): it offered the default image, on which `run-mcp-server` stops with exit 2
  naming the missing extra.
- A read of the embedded graph store where nothing was ingested (`providers.graph.sqlite_path` pointing elsewhere, a
  relative path from another directory) creates no file: it reads an empty graph, and a query's first such read warns
  once with the resolved path ("No embedded graph store at '...' (providers.graph.sqlite_path; ...)"), as the embedded
  vector store and the registry read. It created the database and its directory, with the schema, logged nothing and
  expanded to no rows; an ingestion run still creates the file when it opens the store.
- On `backend: local`, a query the embedded search engine could not answer under another writer's lock fails with the
  engine's own message, naming the database, the lock and `search.store_timeout_seconds` ("Embedded search engine:
  could not ...: the SQLite database '...' stayed locked by another writer ... (searching <index>)"), where it read
  "OpenSearch did not answer a request on <index> within 3.0 s in 3 attempt(s)" (one attempt was made). A search or
  query vector the embedded engine rejects names it, without OpenSearch's cluster-setting advice; two filter refusals
  and the indexer's reset log no longer name OpenSearch on the embedded engine.
- A denied OpenSearch credential at the indexing client's connection check (`run-ingestion`'s store check and every
  write) is reported as denied: `StoreAccessDeniedError` "Failed to connect to OpenSearch at <host>:<port>:
  status=403, ..." naming the grants, error class `configuration` (exit 2), as the query path reports it. It read
  "Failed to connect to OpenSearch." with no endpoint, class `store_unreachable` (exit 1), the same text as a refused
  port or a cluster that did not answer, which now name `<host>:<port>` too (`StoreConnectionError`, and
  `StoreTimeoutError` for no answer; class `store_unreachable` as before).
- The container images upgrade login.defs and passwd to Debian's 1:4.17.5-0+deb13u1, which fixes CVE-2026-150246
  (HIGH): the pinned python:3.12-slim base still carries 1:4.17.4-2, and the image scan failed on it.
- A query's `processing_time` (`RAGOutput.metadata`, `SearchOutput.metadata`) is measured on the monotonic clock, as
  every other duration is: a wall clock stepped during the query (an NTP correction) made it wrong or negative.
- Under `processing.ignore_errors`, a fatal error in one of the chain's own steps (the `auto` router, the follow-up
  rewrite, query processing, context optimization) fails the query as the same error in a strategy step does (the
  error answer), where it was absorbed as a degraded step on every query: a router or rewrite model the provider
  denies (`AccessDeniedException`, an unknown model id, no credentials), a store that refuses the client, an index
  or filter key that does not exist. One rule decides for every step (`is_fatal_retrieval_error`, which now also
  reads a model error raised from a refused connection as fatal); an ordinary failed call is still absorbed.
- `run-eval --from-results` rebuilds a kept record without the config it ran with: with no `models.prices` it prices
  the comparison with the prices the saved comparison recorded (`cost.prices`; the USD measures disappeared and every
  adjusted cost interval moved), and it reads results, reports and summaries kept gzip-compressed (`.json.gz`), which
  it refused.
- A span model that fails every answer for a reason no answer causes (out of reach, no access or valid credentials, a
  model the provider refuses, capacity refused after its retries, a timeout) fails `exact_match` and `token_f1` for
  each item (`failed_metrics`, under `--max-failure-rate`); `answer_contains` is still scored. Every span fell back to
  the answer's first line instead, and the run said `answer_span: extracted` and exited 0: a `--rescore` of 560
  answers against an unreachable server finished in 5 s with all 560 on the first line. A span not found in the
  answer, an empty reply or a yes/no span for another gold still falls back. A `--rescore` now applies the failure
  budget to the metrics it scored (exit 1 past it), as a run that answers does.
- `run-eval --from-results ... --rescore` under `evaluation.answer_span: extracted` scores a saved run on its saved
  spans when it extracted them with this run's span model, effort and span prompt, with no span call; it asked the
  span model again for every answer, and the model's spans vary between calls: re-scoring a 560-answer record with
  the same settings moved 19 exact match and 42 token F1 values and turned a token F1 delta significant (Holm p 0.48
  to 0.023). Now 1,678 of its 1,680 scores repeat (the other two are first lines read by a later rule). Another span
  setting extracts the spans again, with a WARNING. The run manifest's `answer_scoring` records the span prompt's
  digest (`span_prompt`).
- `answer_contains` reads a bracket or a quotation mark as the end of the word it touches, in the answer and the gold
  alike: Korean, Japanese and Chinese write a gloss, a foreign name or a citation right after a word ("스티브
  윈우드(Steve Winwood)가", "“CHONa”[1]"), and deleting the bracket glued the two words, so the gold beside it scored 0.
  On 100 MKQA Korean questions the reference score goes from 0.32 to 0.44; on 3,136 kept same-language Korean,
  Japanese and Chinese answers 13 Korean and 19 Chinese scores rise and none falls. Exact match and token F1 keep the
  deletion. Entity grounding (`processing.graph_extraction.entity_grounding`, opt-in) reads Penn Treebank quote marks
  (``` `` ``` and `''`, which tokenized Wikipedia text carries) as quotation marks: on a 1,880-unit build's cached
  extraction answers the names its check misses go from 174 to 79.
- A write to the 1-hour prompt cache is priced at its own rate when `models.prices` gives one: Bedrock bills it at
  2 x the input price on Claude (Haiku 4.5 on a `us.` profile: 2.20 USD per million tokens), and the 5-minute write
  rate the USD figures used was 37.5% under it.
- A model the provider marked Legacy that Bedrock refuses to the account (`ResourceNotFoundException`: no call in the
  last 30 days) is reported as such ("the provider marked the model Legacy or past its end of life ...: choose an
  active model"), where the error said to check the model id and that the model is offered in the region, both of
  which were right.
- The Claude Sonnet 5 and Opus 5 capability records list their effort levels (`low` to `max`, as every sibling row),
  so an effort outside them is refused before the first call. The model guide says to price each inference profile a
  run uses: Amazon Bedrock bills a geographic profile (`us.`, `eu.`, `jp.`) about 10% above `global.`, which one
  `global.` price under-prices.
- `openai.gpt-5.5` and `openai.gpt-5.4` take effort `low` to `xhigh`: Bedrock refuses `max` on both ("The provided
  request is not valid", on every call), which the catalog listed. An effort `max` for either is refused before the
  first call and names the supported levels; GPT-5.6 and later keep `max`.
- An ingestion stage whose model responses were cut (at the output-token limit, before the provider's final message,
  by the content filter, or at a stop value that is no answer) names the cut and the setting to raise ("Stage
  'graph_extraction' failed: 5 of its 5 failed model calls ended alike, the first: 'GraphExtractionPrompt' response
  from model ... was cut at the output token limit (done_reason=length): raise models.default_max_output_tokens
  ..."), where it said "processed 5 inputs but produced 0 outputs. Check the stage configuration and input data
  quality", while a stage whose calls failed with HTTP 500 named its cause.
- The console's graph tooltip shows an entity's name and type as written. The graph library sets a string tooltip as
  HTML, so the tooltip read a name as markup: `vector<int>` showed as `vector`, `AT&amp;T` as `AT&T` and `<b>Acme</b>`
  as `Acme`.
- The release SBOM step and the `licenses` workflow resolve `pip-licenses` and its own dependencies as of a fixed date
  (the release build's `--exclude-newer` date), as the workflows resolve their other tools outside `uv.lock`:
  `prettytable`, which `pip-licenses` needs and the lock does not hold, resolved to the newest release on the day of
  the run (3.19.0, uploaded after that date). A unit test fails for a `uv build`, `uvx` or `uv run --with` command of
  the workflows without `--exclude-newer`.
- A `structured` query stops at its deadline (`search.query_timeout_seconds`) while it cuts the planner's schema to
  `search.structured.max_schema_tokens`. For an answer model that accepts CountTokens, the cut counts the schema again
  for each entry it drops, one request after another. It counted on the query's event loop, so the deadline fired
  only after the last count. The schema is now counted in a worker thread. The CountTokens client also sends no
  request once the query stopped (its reader's stop, its deadline), as the model clients send none (ADR-0007): the
  counts a stopped query left in worker threads went on after the stop.
- With `aws.bedrock.assumed_role_arn` set, a query extraction cache hit no longer blocks the query's event loop on an
  `sts:GetCallerIdentity` call. Each hit resolved its model's inference profile again for its usage record, and with
  the role each resolution checked the caller's identity through a new STS client and a new connection. The Bedrock
  model factory now keeps the id it invokes each model by and each inference profile it resolved, and records a hit
  under the kept id with no AWS call.
- Docs: the runbook's [Upgrading Neptune](docs/operations.md#upgrading-neptune) steps say what a cluster with
  `neptune_audit_log` needs: a target family that the stack accepts, a new cluster parameter group in the upgrade
  command (without it, Neptune refuses the command with `InvalidParameterCombination`), then a deploy with
  `neptune_parameter_group_family`, a reboot, and the deletion of the group made by hand. In
  [Alarms](docs/operations.md#alarms), the threshold of `NeptuneLowFreeableMemory` is 1/32 of the instance's memory
  (it said 512 MiB). The replica lag to check before an evaluation is
  `ClusterReplicaLagMaximum` (it said `ReplicaLag`, which Neptune does not publish), and the
  [start-up endpoint check](docs/operations.md#start-up-endpoint-check) names `structured` with the strategies that
  need the Neptune endpoint. [Troubleshooting](docs/troubleshooting.md) quotes the `run-ingestion` refusal of a stage
  that no selected methodology needs (`is in --enabled-stages`, it said `is in the run's enabled stages`), and
  [Releasing](CONTRIBUTING.md#releasing) says that the GitHub release stays published when a run fails in
  `publish-pypi`.
- A document excluded because only its community reports counted a failure in `indexing.max_document_failures`
  consecutive runs (output that did not parse, or that a report setting cut off: a tuned
  `custom_prompts.community_report_system`, a `models.roles.community_report` model) is retried when a report setting
  changes (`graph.community_detection`, the community report prompts or model). Only new content or other extraction
  settings started the count over: after the correction, each later run exited 0 with the documents in
  `documents_excluded`, also with `--max-failure-rate 0.0`, and the stores kept their old text. The record of such a
  failure holds the report settings of its run (`DocStatusRecord.report_settings_fingerprint`, a new attribute of the
  DynamoDB registry's items), and none if another stage also counted a failure of the document in that run (records of
  earlier releases: *Upgrading* 14). The WARNING of a run that community detection stops names the report settings
  when only the community reports of a document that it records counted a failure. The
  [incremental guide](docs/guides/incremental.md) no longer says that a bad setting excludes no document, nor the
  [runbook](docs/operations.md#failed-documents) that only a graph extraction stop records documents FAILED.
- The local preset's cross-encoder reranker on an install without the `cross-encoder` extra (the documented
  quickstart leaves its several-GB PyTorch out) is logged once at INFO, not as a WARNING with the install text on
  every `run-rag`, `run-eval` and `run-mcp-server` process, also at `UKR__LOGGING__LEVEL=WARNING`; every result
  still says `metadata.rerank.status: unavailable`. A `cross_encoder` the config, the environment or a flag sets
  still warns.
- `run-eval`'s progress rule for an interleaved comparison names its strategies and repeats ("3 Queries x 2
  strategies x 2 repeats, interleaved"), where "3 Queries x 4 runs" read as four strategies.
- `run-rag`'s text output explains every reason an answer declined (`Declined: ...` for `no_context`, `no_reports`,
  `marker`, `insufficient_context`, `query_limit` and `content_filtered`), where it explained only the last two
  and the console all six. One English table of the reasons (`domain/retrieval/abstention.py`) is the text of the
  `run-rag` line and of the MCP `abstention_reason` field description; a test keeps every reason in every console
  locale.
- A query whose deadline passed while the provider throttled its model requests says so: "The query did not finish
  within 15 s (search.query_timeout_seconds); its calls in flight were cancelled, after 3 throttled model requests
  (retry later, lower search.max_concurrency, or raise the model's quota)", where the timeout named no cause though
  its usage counted the throttled requests (`throttled_requests`). The class stays `timeout`.
- The console names a masked failure by its type as the CLIs do (`LanguageModelError from ResponseError, HTTP 500:
  The call failed with an unexpected error ...`): its Ask error event, history row, strategy check and API errors
  said only the generic sentence, so its operator could not tell a throttled model from a bug where `run-rag`
  could. An MCP caller still reads the class's masked text.
- An MCP caller reads what its error class means where it read "The call failed with an unexpected error (a store
  or model error)" for every class whose text it may not see: `store_unreachable` and `model_unreachable` say the
  store or model server could not be reached and to retry later, `configuration` that the server's configuration
  cannot serve the call (the operator's log has the details). No endpoint reaches the caller; `failure` keeps the
  old text.
- An answer model response that holds no text (whitespace only) although it stopped as an answer (`stop`,
  `end_turn`; a reasoning model whose reply is only the reasoning the answer drops) fails the query (`failure`, exit
  1, its message naming the answer prompt) instead of being reported as an empty answer with exit 0 and audit
  `answered` on every surface. A question retrieval found no context for still declines without a model call.
- A store request a retriever answered with no hits after it failed (an OpenSearch search's HTTP 500, a transient
  Neptune or SQLite graph traversal or neighbourhood-edge read) is a degraded step of the query (`degraded`: step
  `retrieval`, the index or read it failed on), as one `_safe_aretrieve` absorbed was. With the vector store
  failing every search, every surface reported `abstention_reason: no_context` with `degraded: []` (`run-rag` exit 0,
  audit `abstained`): a store outage read as a corpus without an answer, and a `run-eval` of it would score a correct
  decline. A read made for the citations' lineage is recorded as an unresolved lineage read, not a degraded step.
  The exit code is unchanged.
- A query whose model response was cut (at the output-token limit, before the provider's final message, or at a stop
  value that is no answer) names the cut on the operator's surfaces (`run-rag` text and JSON `error`, the console's
  Ask error and history) instead of "The call failed with an unexpected error (a store or model error)": the
  prompt, the model id and the stop reason, and for the output-token limit the setting to raise
  (`models.default_max_output_tokens`, and `providers.llm.max_output_tokens`, its cap for a non-Bedrock model). Its
  message was always the package's own; an MCP caller still reads the masked text of its class (`failure`).
- A model response whose stop value is not one that means an answer is no longer read as one: an OpenAI-compatible
  `finish_reason` of `abort` (vLLM drops a request mid-generation) or `error`, a Converse `stopReason` of
  `malformed_model_output` or `malformed_tool_use`, an Ollama `done_reason` of `load` or `unload`. Only the
  non-answer values the guard knew (the output limit, the content filter) failed the call, so a partial answer
  reached every surface as a success (`run-rag` exit 0, audit `answered`) and an extraction cut that way wrote its
  build. Such a response now fails as a cut one does (`LLMOutputTruncatedError`, its raw value in the message and the
  WARNING): the query fails (`failure`, exit 1), the ingestion item fails without a retry. The answer values are
  `end_turn`, `stop_sequence`, `tool_use`, `stop`, `tool_calls`, `function_call` and `eos_token`, under any of the
  four stop keys.
- Docs: the [ontology guide](docs/guides/ontology.md) has a recipe for a versioned ontology an ontology tool exports
  (the AWS Context Ontology Accelerator's shape): what maps, how its align and strict modes map onto `schema_mode`,
  and how to narrow a version over the class cap. A test runs it as written on a synthetic file of that shape.
- Docs: the [configuration reference](docs/reference/configuration.md) lists the six `models.prices.<key>` settings
  (their types and bounds; a mapping of models was left out) and names its "Deprecated keys" section in its contents.
- Changing `aws.bedrock.default_effort` while `aws.bedrock.ingestion_effort` is set (or `fast_effort` while no
  ingestion role runs on the fast tier) no longer marks every document `settings_changed` and re-extracts the corpus:
  such a knob reaches no ingestion call, and is keyed as its default (*Upgrading* 10).
- A `UKR__` variable sets a list setting that defaults to null (`UKR__MCP__STRATEGIES='["local"]'`,
  `UKR__PROCESSING__TRANSLATION__ADDITIONAL_TARGET_LANGUAGES='["ko"]'`) from its JSON value, as the configuration
  guide says, where the run stopped with "Input should be a valid list" (exit 2): the value is parsed by the
  setting's type, not by its current value.
- The `kg_rag.ingestion.run` span's `kg_rag.mode` says what the build record says: a reset, or a first build with
  the doc-status registry, is `full` (it said `incremental` for any run with a delta). The run summary no longer counts
  the `cached` and `skipped` stage statuses, which no stage writes (a restored stage is counted from the stages the
  run executed, as before).
- An index namespace whose communities were clustered under other `graph.community_detection` settings than the
  configuration's (`resolution`, `max_cluster_size`, `report_generation.max_entities_per_report`, ...) is due for a
  rebuild: `rebuild_due` names a `communities` reason (remedy `reset`), where incremental runs silently clustered
  their delta under the new settings beside the old communities. The full build records the fingerprint of the
  settings `CONFIG_KEYING` assigns to the community stage (`answer_fingerprints.communities`); a record written
  before names none until the next full build.
- Code that shapes stored output now keys it: a release that edits a built-in extraction prompt (chunking,
  translation, extraction, gleaning, claims) raises an `extraction_settings` rebuild reason with remedy `reset`,
  naming the prompt (`run-describe`, the run's `rebuild_due`), where unchanged documents silently kept what the
  earlier prompt extracted; the full build records the templates in its build record (`extraction_prompts`). A
  change to the local token estimate's rate tables re-keys the grounded extraction records, the tree summaries and a
  local embedding model's vectors (their lengths and input cut follow the tables), which were reused unchanged.
  Keys written before stay as they were.
- A document whose filters or cited name changed without its text (`insert_documents` of the same id with other
  `filters` or `file_name`) was classified unchanged, so its stored items kept the old `attr_<key>` values and
  filtered queries read them: the content hash now covers what the stored items carry beside the text and the path
  (`stored_attributes`), and such a change re-indexes the document from its stored extractions, with no model call
  (*Upgrading* 9).
- A first build that died before its commit (killed, or a stage failed) and was run again under a new pipeline id
  (a scheduled job that does not pass `--pipeline-id`) is recorded as the full build it is: its build record said
  `mode: incremental`, without the answer fingerprints (so a later model or prompt change raised no rebuild reason)
  or the community counters (`community_compaction` never started), and the run exported no visualization data. The
  PENDING records such a run leaves for its new documents no longer count as documents the namespace held; one
  predicate (`namespace_was_empty`) decides it for the build mode, the empty-registry check and the schema
  annotations.
- Console accessibility: a running job's state and counts (stages, answers, runs) and its end are announced through
  one polite live region present from the panel's first render, where only a progress bar showed them and the end
  notice was inserted with its text, which several screen readers do not announce. The header's namespace picker,
  the graph legend's entries and a link alone in a table cell (a saved evaluation run) are targets of at least
  24 px (WCAG 2.2 2.5.8).

- Docs: the [MCP server guide](docs/guides/mcp.md) shows the client block for a pip install (the environment's
  `run-mcp-server` by its absolute path) before the clone form, which was the only one: a pip user had no block to
  copy.

- Docs: the [overview](docs/concepts/overview.md#compared-with-amazon-bedrock-knowledge-bases) compares the framework
  with the Bedrock Managed Knowledge Base too (native connectors, ACL-aware filtering that does not authenticate,
  agentic retrieval, MCP through AgentCore Gateway), each managed cell linking its source (read 2026-12-14); it names
  the Context Ontology Accelerator as complementary and notes that microsoft/graphrag is in maintenance mode.

- A claim date written in another script's digits reads as a calendar date (`٢٠٢٤-٠٣-١٥` and `২০২৪-০৩-১৫` are
  2024-03-15, `۲۰۲۴/۰۳` March 2024), where it was stored as written, so a date range filter missed the claim. A date
  that still does not read as one (`١٠/٠٨/٢٠٢٤`: day and month order unknown) stays as written. Claims stored before
  keep the date they were stored with until a full build (`indexing.reset: true`) stores them again.

- Docs: the [multilingual guide](docs/guides/multilingual.md#analyzers) names the Amazon OpenSearch Service analysis
  plugins a Hebrew, Vietnamese, Ukrainian or Polish index can use (Hebrew Analysis, Vietnamese Analysis, Ukrainian
  Analysis, Stempel Polish; ICU Analysis on every domain) and how to associate one and name its analyzer in
  `language_analyzers`, where it said only that "a plugin's can be named".

- `answer_match` reads the Korean magnitudes 조 (10¹²) and 경 (10¹⁶) as it reads 억: `3조 원` is 3×10¹², `3조 2천억 원`
  3.2×10¹², where both read 3 (a right answer scored 0 against its gold). Before another Hangul word they start it
  (`3조각`, `3경기` stay 3) and the article `제3조` states no number. The Korean magnitude list the phrase rule reads is
  now the profile's `numeral_multipliers`, not a second copy. Saved Korean scores can rise: rescore with
  `run-eval --from-results <results> --rescore`.

- Docs: the [extension guide](docs/guides/extend.md) states four plugin contracts it left out: a `GraphQueryPort`
  backend raises `GraphQueryExecutionError` (`timed_out` for its time limit), and a store backend may raise the
  exported `ConfigurationError` where it named the internal `StoreConfigurationError`; `RenderContext.centrality`
  maps a node id to its `CentralityMetrics` (now typed so), a graph backend without `read_communities` keeps an
  incremental run's community ids, and an embedding factory may define `is_item_error(exc)` too (*Upgrading* 8).
- The WARNING a `search.auto_routable_strategies` listing `ppr` logs quotes the comparison's recorded interval for
  `answer_contains` against today's `local`, -2.7 [-7.3, +1.7] (it said [-7.3, +2.0], a separate bootstrap's bound).
- A model call a query's stop cuts mid-stream (its reader's stop, its deadline, a cancelled `ainvoke`) counts the
  output it had streamed, estimated from the chunks that arrived, in the query's usage and metrics, as a failed
  stream's does: it counted 0 output tokens, so a stopped Bedrock answer (every query call streams) was recorded
  below its bill. Such a call stays in `estimated_calls`.
- The output fixer's repair call passes the stop-reason check every model call does: a repair cut at the output-token
  limit, ended before the protocol's final message (an Ollama response without its `done` line) or stopped by the
  content filter fails its extraction, claim, gleaning, community report or chunk-boundary item (`units_failed`)
  instead of parsing what came before the stop, which could store a truncated entity name. A JSON answer whose repair
  stopped so stays unrepaired (its caller degrades, as for a repair that does not parse), and the pairwise overlap
  judge's repair gets the judge's output floor.
- A console dashboard view no longer stalls the answers streaming at the same time. It read up to 100,000 history
  rows under the history store's lock and summed them in Python while an Ask wrote its history row on the event loop
  behind that lock: at 100,000 rows every stream stopped for about 1.3 s per view. The view now aggregates in SQL on a
  read connection of its own (the same figures; 1.75 s rather than about 3 s at 100,000 rows) and the history row is
  written in a worker thread: the loop stays within a few milliseconds.
- The console's Evaluate page starts with the strategies the namespace serves (`local` against `mix` when it serves
  both, else the first two it serves) and drops a picked one the next namespace does not serve. It always started
  with `local` pressed and disabled, so on a namespace without `graphrag` (such as `methodologies: [lightrag,
  hipporag]`) every evaluation started there failed at once as not indexed; a strategy chip that is picked but not
  served can now be deselected.
- Docs: [Getting started locally](docs/getting-started/local.md) names the `./cache/` directory `run-ingestion`
  writes beside the stores, and [local mode](docs/guides/local-mode.md) names all four CLIs that default
  `OPENBLAS_NUM_THREADS` to 1 (`run-mcp-server` and `run-console` too).
- Docs: the evidence pages agree with their records. The `ppr` table on AWS
  ([evidence](docs/concepts/defaults-and-evidence.md#the-ppr-strategy)) quotes the run's comparison record
  (`answer_contains` -2.7 [-7.3, +1.7], it quoted another bootstrap's upper bounds) and says which column is
  recomputed; [benchmarks](docs/guides/benchmarks.md) names the draw its group intervals come from;
  [ingest](docs/guides/ingest.md) says the estimate's bands are one build per corpus, and that a build of the fitting
  leads wrote 13% more gleaning output than estimated; and [capacity sizing](docs/operations.md#capacity-sizing) plans
  for 200-500 KiB of task memory per text unit (it said 85-125), after a build at about 10 raw items a unit measured
  190 KiB, 2.3 times what the documented points predict for it (about 16,000-40,000 units on the default 8 GiB
  task, not 50,000-80,000). The evidence page's fixed values section no longer says every number that shapes
  results is a config field: it names each unmeasured constant that does (the lexical and fuzzy query-term caps, the
  `structured` pools, the language-detection shares, ...), and a unit test keeps that list complete.
- Docs: [troubleshooting](docs/troubleshooting.md) has a row for a model response cut at the output limit or ended
  before the provider's final message, an embedded store's full or failing disk, and an OpenSearch write block;
  [exit codes and JSON](docs/reference/exit-codes-and-json.md) names `run-ingestion`'s `duration_seconds` and
  `visualization_data`.
- The container images upgrade libc6 and libc-bin to Debian's 2.41-12+deb13u6, which fixes CVE-2026-136270 (HIGH):
  the pinned python:3.12-slim base still carries 2.41-12+deb13u5, and the image scan failed on it.
- Docs: the [multilingual guide](docs/guides/multilingual.md)'s query-translation rule says that on an index language
  without a profile (`sw`, `fa`) only a question its function words tell is translated, so a Korean question on a
  Swahili index is searched as written, its lexical half matching only words in the question's own language.
- Three config descriptions match the code ([configuration](docs/reference/configuration.md)):
  `processing.chunking.length_unit` names the scripts the token estimate rates (Bengali or Tamil ~0.75 characters a
  token, where it said every non-CJK text is ~4), `search.tree_search.summary_top_k` says RAPTOR's collapsed tree
  takes its 10 nodes of all layers together (not of every layer), and `graph.visualization.interactive.cdn_resources`
  says pyvis's page links Bootstrap from jsDelivr whatever it is set to, as the
  [visualization guide](docs/guides/visualize.md) now says too.
- Entity resolution compares entity types by the key the schema compares them by (`schema_key`: case, width and runs
  of spaces and underscores folded), so a type label has one equality. The resolver dropped punctuation too, so it
  merged entities whose types the schema keeps apart (`SUB-SIDIARY` and `SUB SIDIARY`, `Org.` and `ORG`); such
  entities now stay apart, in resolution and in the incremental match against stored entities. Labels that differ
  only in case or spacing merge as before.
- With `processing.chunking.length_unit: chars`, the output floors of claim extraction and document translation cover
  a maximum chunk of every script of the token-rate table: they priced a character at 1.35 tokens, so a 2,000-character
  Odia, Gurmukhi or Ethiopic chunk got 0.44-0.49x of the two copies a claim answer may hold, and its answer could be
  cut at the output limit. A floor now also covers the chunk's token estimate at the table's costliest rate (37/12
  tokens a character) times the same 1.35, which raises the floors sized in characters about 3x (the request's
  `max_tokens`, still clamped to the model's maximum). The default unit (`tokens`) keeps its floors.
- An indexing stage that fails the failure-rate gate only because the embedding model or the store refused some items
  for their own content (a text unit too long for the embedding model, say) now says so, and what follows: on an
  incremental run the document is skipped, and a noted item's write given up, after `indexing.max_document_failures`
  such runs. It said "This indicates a configuration or connectivity issue", which still stands for any other failure
  and for an index type that wrote nothing (a wrong vector dimension refuses every item).
- A reset run's metrics count the documents it drops (`total_documents_deleted`, the indexing stage's
  `documents_deleted`), as its `delta.deleted` does: they stayed 0 on a reset, whose deleted documents include those of
  the other source scopes it drops.
- An incremental run no longer breaks the stored community hierarchy when its delta clustering makes a community of a
  stored community's members at another place in the hierarchy (after an edit, or a move of a corpus with
  `--retire-source-scope`). Community ids are their level and members, so the delta's community was written over the
  stored one with the delta's parent (or none) while the stored parent still listed it as a child: the child named
  one parent, two named it, and the next refresh of the old parent's report covered the moved child's entities too
  (4 entities grew to 8 in the reproduction). Such a community is now written under an id of its own, next to the
  stored one, as a delta's communities are; one in its stored place keeps its id. Existing namespaces keep what was
  written; `indexing.reset: true` rebuilds a consistent hierarchy.
- A Neptune that stops answering during `run-ingestion` (connections time out: a security group change, a stopped
  cluster) fails the indexing write in bounded time. A batch that failed after its `retry.graph_store.max_attempts`
  attempts fell back to writing its items one by one, each with all its attempts again, under an outage about 9
  minutes an item (68 items: about 10 h for one batch) while the run kept renewing its namespace lease. A batch that
  fails because the store is unreachable (`store_unreachable`) now fails its items at once, and the same write's later
  batches send nothing while it stays so; an error the store answered with keeps the per-item fallback. On a local
  Gremlin Server behind a proxy that stops answering, 60 entities in 3 batches failed in 8.5 s over 4 connections
  instead of 528 s over 252.
- An item write the store refuses for its content (an HTTP 4xx bulk item error such as a zero vector the vector store
  refuses for `cosinesimil`) no longer fails every later run of an unchanged corpus. Noted for the next run, the item
  was written again and refused again by each run, and a run whose only writes were the noted ones failed the stage's
  failure-rate gate on it (exit 1, "This indicates a configuration or connectivity issue"), every run, until a reset.
  A noted item a run only writes again and the store refuses again is now rated apart from the run's own writes, and
  the run that reaches `indexing.max_document_failures` consecutive refusals gives it up with a WARNING naming its kind
  and id. A failure that is not a refusal (an outage, a timeout, throttling) counts toward no limit, as before. The
  `run-ingestion` JSON result gains `pending_writes` (item writes that failed and are noted for the next run, which
  only a WARNING and the `IndexingFailures` metric reported) and `writes_given_up`; `IndexingStats` gains
  `rejected_ids`, the failed ids the store refused for their content (empty from an indexer that cannot tell, whose
  failures are retried every run as before).
- Docs: the CDK README's teardown list names the network stack's CDK-provided Lambda log group too (it outlives `cdk
  destroy --all`, never expires and is not encrypted with the `use_cmk` key, as the storage stack's two are), and
  `use_cmk` and `log_retention_days` say which log groups they cover. It says that `corpus_bucket_name` must be in
  the deployment's region in `private` mode and that the roles get no `kms:Decrypt` for a customer managed key, that
  an idle environment bills by the hour with no budget or cost alarm, and that a corpus synced from S3 is cited by its
  path under `/tmp/graphrag-source`.
- The CDK stacks grant the task and query roles Bedrock's application inference profiles of the account
  (`application-inference-profile/*`), so a model id given as such an ARN is no longer denied unless
  `bedrock_model_arns` lists it, and drop the account-less `inference-profile/*` ARN, which matched no profile
  (system-defined profiles, global ones too, carry the account and were granted by the other ARN). The Step
  Functions role's `ecs:StopTask` and `ecs:DescribeTasks`, which CDK grants on every task of the account, are kept to
  the tasks of the deployment's cluster by an explicit Deny. The OpenSearch access policy's comment and the nag
  suppressions say what each grant does (its `aws:SourceVpc` condition is absent from requests to a VPC domain, so
  the callers' identity policies authorize them), and a networking suppression that matched no finding is removed.
- A config value of the wrong shape in two places, `aws` set to a scalar or list under `backend: local` (`aws:
  us-east-1`) and `evaluation.retrieval_k` holding a nested list or mapping, is a configuration error (exit 2,
  `Configuration validation error`) on every CLI, as any other invalid value is, instead of an `AttributeError` or
  `TypeError` that exited 1 as "an unexpected error (a store or model error)", which a scheduler retries.
- A query is searched, lexically and by its embedding, without the invisible format characters inside it (zero-width
  spaces and soft hyphens pasted from a web page, direction marks) and with full-width ASCII, half-width Katakana and
  ideographic spaces in their usual width, as a CJK analyzer folds them: on a KorQuAD/JSQuAD/CMRC index such a
  variant of a question retrieved other chunks than the plain one (0 to 50% of top-10 lists identical; half-width
  Katakana Japanese questions hit@5 1.00 -> 0.93 lexically), and now the same chunks (100% identical, 30 questions
  per language, every mode). Documents are indexed as before.
- The lexical half of a search counts a word written with combining marks (a vowel sign or virama in Devanagari,
  Bengali, Tamil and the other spaced Indic scripts) as one term, as the analyzers' tokenizers do, not two to four:
  a long question in these scripts was cut at the 150-term budget inside a word, dropping a third or more of it (a
  600-character Hindi passage counted 212 terms for OpenSearch's 123 tokens, now 124), and a short one lost its
  fuzziness.
- The embedded search engine (`backend: local`) analyzes Arabic, Hindi and Persian text as OpenSearch's `arabic`,
  `hindi` and `persian` analyzers do, with ports of their Lucene filters (`ArabicStemmer`, `HindiNormalizer` and
  `HindiStemmer`, `PersianCharFilter` and `PersianNormalizer`, decimal digits) in place of Snowball's stemmers: a
  query of "الأرض" (the earth) found 4 of the 28 sentences of an Arabic article that write "والأرض" (and the earth)
  where OpenSearch found all 28, and "चंद्रमा" did not find "चन्द्रमा". On real Wikipedia text the stems now
  conflate the same word pairs as OpenSearch's (Arabic recall 0.56 -> 1.00, Persian 0.60 -> 1.00, Hindi 0.87 ->
  1.00, precision 1.00). Stop words are still kept; a local index is analyzed anew when it is next loaded, no
  rebuild needed.
- A language code without a profile (`fa`, `ur`, `uk`, `bg`, `kn`, `el`, `yue`, ...) no longer claims the Latin
  script, and its text is no longer read as the profiled language of its script: a corpus in it under its own
  `source_language` was warned of at every build ("only 0% of the sampled text is Latin ... set it to 'ar'" for
  Persian, `'ru'` for Ukrainian), a question in it on its own index was read as Arabic, Russian, Hindi or Chinese
  and translated into its own language (one wasted model call per query), and the fixed decline of a Persian or
  Ukrainian question was Arabic or Russian. Only function words now tell such a text's language: it is searched as
  written and declined in English, and a corpus whose words read as a profiled language is still warned of. A question
  in another script than the index language's (Russian on a Persian index) is no longer translated either
  (`docs/guides/multilingual.md`, "Other languages").
- The local token estimate counts the characters of 18 scripts it had no rate for (the Indic scripts but Devanagari,
  Sinhala, Tibetan, Georgian, Armenian, Ethiopic, Lao, Myanmar, Khmer, Syriac, Thaana) at rates measured with Claude,
  Titan Text Embeddings v2 and Cohere Embed v4 on Wikipedia text, the largest of the three, instead of the Latin rate:
  those tokenizers count such text at 2.6 to 8.4 times the old estimate, so a default-sized chunk went over Titan's
  8,192-token input without being cut and was refused (`failed_documents` on every run, which still ended
  `completed`), chunks went over Cohere Rerank 3.5's 4,096-token document, the chunk-size warnings stayed silent,
  context budgets for models without CountTokens and `run-ingestion --estimate` counted 3 to 7 times low. A script
  no tokenizer was measured on, and a letter of no listed script, counts at the costliest measured rate
  (`docs/concepts/defaults-and-evidence.md#token-estimate`).
- Docs: the `ppr` strategy's evidence names its baseline and its measurement on AWS
  ([evidence](docs/concepts/defaults-and-evidence.md#the-ppr-strategy)). The published comparison (answers within the
  noise of `local`, 2.4x cheaper) was measured on 2026-11-06 against `local` with `text_unit_ranking: support`, the
  default then. On the 205 answerable test questions of a 7,523-paragraph MuSiQue sample, on the CDK dev stack (two
  repeats, gleaning off), `ppr` against today's `local` (its PPR ranking) is -2.7 [-7.3, +1.7] `answer_contains` and
  -1.1 recall@5, n.s., at half the cost and median latency; against `local` with the `support` ranking it is +7.3
  [+1.7, +12.9]. The page had read a 70-question run's -6.7 [-13.1, -0.5] (Holm p 0.054) as `ppr`'s answer gap. The
  WARNING of a `search.auto_routable_strategies` that lists `ppr`, the retrieval concept page, the query guide and the
  design doc say so.
- The fidelity record ([Design: retrieval](docs/design/retrieval-graphrag-lightrag.md#612-fidelity-to-ms-graphrag))
  no longer calls global search's one-cut selection MS GraphRAG's: at the pinned commit `read_indexer_reports` groups
  by the community title, one per community, so upstream maps every report at a level up to `community_level` (and
  DRIFT and local read them so too). Its selection on a three-level hierarchy is a recorded answer the weekly
  `fidelity` job checks. Two LightRAG deviations are listed: no cosine floor on vector hits (upstream drops those
  under 0.2, so an off-topic question gets its fail response without an answer call) and the no-keyword path of a long
  question (upstream fails every mode). The configuration reference tags `search.global_search.max_map_reduce_tokens`
  (8,000 against MS GraphRAG's 12,000) and `search.tree_search.summary_top_k` (RAPTOR's 10 nodes include the leaves)
  `deviation`.
- [Benchmarks: Tune and test halves](docs/guides/benchmarks.md#tune-and-test-halves) says the halves are held out by
  question, not by hop: a MuSiQue test question can share a sub-question and its supporting paragraph with a tune
  question (45% of the test questions at `--limit 400`, 82.5% on the full dev set), and gives the measured effect of
  linked questions on the comparison's intervals (each bound moves at most 0.3 points at `--limit 400`).
- A `run-eval --pairwise-repeats all` comparison records `evaluation.pairwise_repeats: all` in its run manifest's
  `answer_settings` (and so in its fingerprint), as `--pairwise-mode` is recorded: the flag was read only when the
  judge ran, so the manifest said `first` for a comparison that judged every repeat.
- `number_matches` reads digits grouped in threes by a space, the SI grouping French, Russian and Spanish text uses
  (`3 500 habitants`), as the number: it read 3 and 500, so the gold `3500` scored 0. A thin, no-break or narrow
  no-break space between the groups is also a thousands separator for exact match, token F1 and `answer_contains`, as
  a comma is. The reference lists a bare Han numeral without a counter as a known limit.
- The local-mode guide said a wrong local embedding dimension is not checked at start and fails at the first vector
  write or search; ingestion probes it and a query checks the index's, both before any model call (exit 2), and the
  guide now says so. The scopes and namespaces page says a document's registry key and ids take its path as the file
  system spells it (not Unicode-normalized, unlike its text and filter values), so a name in decomposed (NFD) and
  composed (NFC) form is two documents.
- The embedded (SQLite) doc-status registry is closed with its pipeline (`DataIngestionPipeline.close`, which
  `run-ingestion` and `with DataIngestionPipeline(...)` call), so a finished run's records are in its database file:
  they stayed in its `-wal` file, and a copy of the `*.sqlite3` files had an empty registry, over which the next run
  indexed every document as new and kept what a document deleted since stated. An incremental run whose registry holds
  none of the namespace's documents while the stores hold its items now stops before its first model call (exit 2,
  `ConfigurationError`; re-run with `indexing.reset: true`, or restore the registry), as one over indices built
  without the registry does. The SQLite registry's writes check the write fence, as the embedded stores' and the
  DynamoDB registry's do: a run that lost its namespace lease no longer writes records after the next holder started.
- An `indexing.reset` run counts the documents it drops in its result's `delta.deleted` (and the
  `kg_rag.delta.deleted` span attribute), those of its own source scope and of every other source scope of the
  namespace, where it reported 0, and logs a WARNING naming the other scopes and how many documents each loses: a
  reset from one corpus folder silently removed every other corpus indexed into the namespace. It now also asks first
  (*Changed*); the incremental, scopes and console guides say so, where they said no run deletes another scope's
  documents.
- A strategy refused on a namespace whose build record names no extraction (`run-rag`, MCP, `run-eval`) no longer
  says the namespace holds no graph and that the re-run costs a first build: after a run that left graph extraction
  out of `--enabled-stages`, the stored graph and extractions are still there and the next run reuses them (a measured
  3 model calls where the first build made 14). The advice now names both cases, as the build record cannot tell them
  apart.
- A model response that ends before its protocol's final message (an Ollama stream without its `done` line, an
  OpenAI-compatible response without a `finish_reason`, a Converse response without `messageStop`) is cut, as one
  stopped at the output token limit is (`LLMOutputTruncatedError`): the ingestion item fails and counts in
  `units_failed`, `run-rag` exits 1 and the console's answer stream sends its `error` event. It was taken as complete:
  a server or proxy that closed the stream cleanly mid-generation gave a partial (or empty) successful answer, and a
  build whose extractions were cut kept the entities before the cut and reported success.
- `cohere.embed-v4:0` can index: its record lists the output dimensions the model offers (256, 512, 1024, 1536) and
  the request asks for the configured one under Cohere's key (`output_dimension`; Titan Embed V2 keeps `dimensions`).
  Unset, `models.embedding.dimension` is 1536, the model's own default. Every run with the model exited 2 at the
  embedding probe: the record said 1024 while Bedrock returned 1536, and setting 1536 was refused, so no index can
  have been built with it.
- A cancelled caller of an unstreamed query (an MCP `kg_answer` whose client left, a library `ainvoke` under
  `asyncio.timeout` or a cancelled task) stops its Bedrock calls, as ADR-0007 says: a query's Bedrock calls stream
  (ConverseStream, InvokeModelWithResponseStream) under `ainvoke` too, so the stop closes the response. The
  unstreamed call ran on a worker thread the cancellation does not reach and generated to its end, billed, while the
  query recorded it as stopped with 0 output tokens. Ingestion and evaluation calls are unchanged.
- A CountTokens call Bedrock refuses for the caller's credentials or region (`AccessDeniedException`,
  `ResourceNotFoundException`) turns the API off for that client only: a counter with another client (after a
  profile or region change in the console, or a permission fix) calls it again. It turned the API off for that model
  id for the rest of the process, so token budgets stayed on the estimate until a restart. A model that does not
  support CountTokens is still known process-wide.
- A console Ask the server's shutdown cuts (past its 60 s drain, or at a second Ctrl-C) ends its stream with an `error`
  event (`error_kind` `shutdown`, "The server is shutting down ... ask again once it is back", which the Ask page
  shows in its language), as `run-mcp-server` answers such a call `503`; the stream was cut in the middle of its
  body after its `start` event. While a server (or any CLI) stops, a model call that fails transiently is no longer
  retried: the call timeout of a hung answer sent a new request 29 s into the drain, cut at its end.
- An OpenSearch 401/403 on any request says that OpenSearch denied it and which grants to check (the index-existence,
  alias, mapping and settings reads before a search included): a query whose role may not read the namespace's
  indices failed with `Async transport error in 'aindex_exists' on '<index>': status=403, error=`, a text no
  troubleshooting row matched.
- `answer_contains`, exact match and token F1 read the decimal digits of every script as ASCII, as the number rule
  and entity keys already did: a correct answer written in Persian, Bengali, Arabic-Indic, Devanagari or Thai digits
  (`১৮১৫ সালে`) scored 0 against the gold `1815`, because NFKC folds only full-width digits. Scores of such answers
  rise (or a native-digit gold now matches an ASCII answer); text without non-ASCII digits scores as before.
- `run-eval` warns once when `answer_match` items have golds in another language than their questions (`1997년`
  asked in English): the answer is in the question's language, so `answer_contains`, exact match and token F1 scored
  a correct cross-lingual answer 0 without a word.
  [Evaluation: Eval data format](docs/guides/evaluate.md#eval-data-format) says to write golds and aliases in the
  question's language.
- `answer_contains` (and exact match and token F1 under a `first_line` span) reads a bold answer sentence
  (`**The context gives only a century.**`) as the answer, not as a lead-in joined with the support line after it,
  which quotes the context and so can credit the gold beside a wrong answer. An emphasized line is a lead-in only
  when its emphasis ends in no sentence stop; a line ending in a colon still is. Run manifests record
  `answer_contains_reads: first_line_v3`.
- The lock moves filelock (a dependency of the `eval` and `cross-encoder` extras, through datasets and
  huggingface-hub) from 4.2.5 to 4.3.3, which fixes the advisories published for it on 2026-12-06 (CVE-2026-144334
  and others, fixed in 4.3.0): `pip-audit` failed every pull request on them.
- `run-ingestion`'s refusal of an embedding dimension names the configured model id (`The embedding model
  'cohere.embed-v4:0' returns vectors of dimension 1536 ...`), as does an unreachable Ollama server's list of models to
  pull, instead of the catalog's enum member (`EmbeddingModelId.EMBED_V4`).
- The container images upgrade libssl3t64, openssl and openssl-provider-legacy to Debian's 3.5.10-1~deb13u1, which
  fixes CVE-2026-107494 and CVE-2026-124709 (HIGH, denial of service in QUIC): the pinned python:3.12-slim base still
  carries 3.5.9, and the image scan failed on it.
- `run-ingestion --estimate` estimates each stage's output at its own measured rate (tokens per call plus tokens per
  text token read, from real builds with the default models; [Ingest: Run budget and cost
  estimate](docs/guides/ingest.md#run-budget-and-cost-estimate) gives the rates and their band) instead of one
  whole-build ratio of 0.52 output per input token, which priced the graph extraction's output at 17% to 36% of what
  the default model wrote. Gleaning reads each unit's extraction at that estimated output, so its `at most` row bounds
  the real runs (it was exceeded by up to 41% in input), and an intelligent chunking that asks for boundary answers
  makes every per-unit row `about` (gleaning's stayed `at most` over units the run cuts differently); one that asks
  for none keeps the fixed chunking's bounds. Estimates rise: the extraction's 3-6x, gleaning's USD by 15% to 66% on
  the measured corpora. The JSON `output_tokens_per_input_token` is now the estimate's own ratio (its output over
  its input).
- `answer_match`: a gold number matches the answer that writes it with an attached unit: a unit symbol (`8,848.86m`,
  `130TW`, `5km`, `64GB`: an SI prefix before an SI unit or one accepted for use with it, in the case the SI writes it,
  so `5M people`, `4G`, `3Ms` and `5KM` are no units, nor are the letters of a sum of money, `$5m`), any Korean unit
  word (`130테라와트이다`, `6,591세제곱킬로미터입니다`; `answer_contains` had a closed list of counters), or a bracket after a unit
  (`1912년(6월 23일)`). Magnitudes, ordinals and other letter runs still change the value (`3억`, `5천만`, `5k`, `5bn`, `3rd`,
  `1990s`), the percent sign stays part of the value (`3.5` is not `3.5%`), and token F1 is unchanged. Published
  `answer_contains` and number scores of answers that attach units (Korean ones most) can rise.
- Gleaning no longer stores the model's stub notes as descriptions ("Placeholder to avoid duplication; already
  present.", seen on 198 entities and 172 relationships of a 1,895-paragraph build): a MISSING_ENTITY or
  MISSING_RELATIONSHIP for an item the unit's extraction already has changes nothing (a change to a listed item is a
  correction's), and the refinement prompt says every issue is applied as written, never a placeholder, and that a
  listed item is corrected, not missing. On a 300-paragraph slice re-gleaned with the default model, the stored
  placeholder descriptions went from 28 entities and 30 relationships to 5 and 8. New and changed documents are
  gleaned the new way; an existing index keeps its stored descriptions until `indexing.reset: true` rebuilds it (a
  built-in prompt edit is not an extraction-settings change, and the reset re-extracts: the stored records are keyed
  by the prompts).
- A `backend: local` config that moves `providers.llm` or `providers.embedding` to `bedrock` (the documented
  "Local stores with Bedrock models" setup) no longer logs `Config key 'providers.llm.base_url' is ignored` (and the
  same for `providers.embedding.base_url`) on every command: the preset no longer fills in its Ollama `base_url` for a
  role moved to Bedrock. An `openai_compatible` role keeps the preset's local endpoint unless it sets its own.
- An ingestion stage that failed because its model calls timed out says so: the error names the call timeout they
  passed and the settings to change (`providers.llm.timeout_seconds` / `UKR__PROVIDERS__LLM__TIMEOUT_SECONDS`, or a
  lower `processing.max_concurrency`). It blamed "the model, its quota or the service", as for throttling or a server
  error, which on a slow CPU-only host pointed away from the README's remedy.
- `run-rag --output-format json` no longer writes the question and the `--filters` values to stderr: its settings
  panel names them by length and digest, as the log does (stdout's JSON document holds them). On AWS stderr goes to
  the CloudWatch log group. SECURITY.md says what the panel shows.
- `run-rag --verbose` lists each reference source with the `[n]` the answer cites it by (`-` for a source the
  answer's context did not show), then its rank: the list was numbered 1..N by rank, so an answer citing `[1]` and
  `[31]` read as citing the list's first and 31st items, which were other sources. Search results and the JSON
  output are unchanged (the JSON's `citations` map each marker to its source).
- Console: on the Ask page, a control reached with Tab (a suggested question, a citation) scrolls above the docked
  composer instead of under it (WCAG 2.2 2.4.11 Focus Not Obscured); at 1280x600 every suggested question of an
  empty page was hidden under it.
- Console: on every page, a control reached with Shift+Tab or on a zoomed window scrolls below the sticky top bar
  instead of under it (WCAG 2.2 2.4.11): the page's top scroll padding is the bar's measured height, which follows
  its opened menu and the zoom (its 56 px token is 1 px short of it). At 640x400 (1280x800 at 200 %) two of four
  suggested questions were hidden under the bar, and every page but the Dashboard had controls Shift+Tab left partly
  or wholly under it.
- A corpus file refused for holding no text (empty, only whitespace, or a PDF with no text layer) logs why at
  ERROR: `Failed to parse 'PDF' '<path>': Parsed text is empty (the PDF has no text layer: a scanned PDF needs OCR
  first)`; it logged only `DataProcessingError`, with the reason at DEBUG. A file that decodes in no encoding also
  logs its reason. [Troubleshooting](docs/troubleshooting.md#which-source-formats-are-read) says what to do with a
  scanned PDF.
- A configured seed graph that imports no node logs a WARNING naming what its source skipped and the likely cause
  (an `rdf` seed whose types are stated under another predicate than `rdf:type`, such as Wikidata's `wdt:P31`, or
  schema mode `strict` dropping every node); the run indexed nothing of it with only an INFO line of counts. Such a
  seed also no longer logs a blank `Seed graph '<name>': ` line.
  [Seed graph formats: From Wikidata](docs/reference/seed-graph-formats.md#from-wikidata) says how to import a
  Wikidata export.
- The loading stage's corpus-language WARNING names the whole fix: `source_language` together with
  `processing.translation.enabled: false` to index the corpus as written (with translation on, the default, the next
  build translates it into `target_language` and queries are searched in it), and one namespace per language for a
  corpus in several. It said only `set it to 'ko'`, which with the defaults made the next build translate a Korean
  corpus into English. [Multilingual corpora](docs/guides/multilingual.md#translation) says a namespace has one
  index language and is queried with the translation settings it was built with.
- The weekly `pin-freshness` workflow asks a GitHub API release lookup once more without the token when the token
  is refused (HTTP 403): every lookup is of a public endpoint, and the Trivy release lookup was refused with the
  workflow's token on both attempts of a run. A failed HTTP lookup also gives the reason in the response (GitHub's
  `message`).
- A sync `invoke()`, `search()` or stream step called from the chain's own event loop, refused with `RuntimeError`,
  no longer prints `RuntimeWarning: coroutine 'GraphRAGChain.ainvoke' was never awaited` (or `asearch`, or the
  stream step on Python 3.13): the refusal closes the call it will not run.
- Docs: the WARNING of an incremental run with `indexing.opensearch.refresh_after_batch: false`, and the field's
  description, say a run started before the last run's writes refreshed stops and asks for a reset it does not need
  (they read "stops asking for a reset").
- The weekly `pin-freshness` workflow scans the image even when a pin lookup fails (every scheduled run so far had
  skipped the scan): `scripts/check_pins.py` reports each failed lookup (a failed request names its URL) and still
  checks the other pins, the ADOT collector is also asked of Docker Hub after ECR Public, and a failed lookup opens or
  updates the pins issue before it fails the job. The image scans run Trivy 0.77.0.
- The release SBOM step tells a component that is not installed in the synced environment (another platform's
  marker) from one installed without licence metadata, and names the licence review `check_licenses.py` gives the
  latter (`cuda-toolkit`), or says it has none (it called both "not in the synced environment").
- Docs: [Getting started locally](docs/getting-started/local.md) installs from PyPI into a virtual environment and
  runs its commands bare, as the README quick start it continues does; a uv project and a clone are the alternatives,
  and the console's web-client build is marked as needing a clone (the page opened with the clone's `uv sync`, which
  exits 2 outside one).
- The weekly `pin-freshness` workflow opens or updates the pins issue when a check could not run: a Trivy error
  (exit above 1, a failed vulnerability-DB download, say), a scan pin it cannot read, or a pin check that ends without
  a result (exit above 2). Each is recorded as a failure with its findings unknown, named in the issue, and fails the
  job; it left a red run and no issue.
- An incremental run no longer warns of community drift, recommends `indexing.reset: true` or sets
  `community_rebuild_recommended` for a flagged community report that the same run deleted (every text unit it cites
  is gone) or wrote anew in its delta: the drift's outdated-report count, the "stay flagged outdated" WARNING and
  the build record now agree (the record already left those reports out).
- A store on a full or failing disk says so. An embedded store's `SQLITE_FULL` or `SQLITE_IOERR` (or `ENOSPC`)
  is a `StoreConnectionError` (`store_unreachable`, exit 1) naming the disk and the store's `sqlite_path`, not a
  `StoreConfigurationError` (`configuration`, exit 2) telling to check the file and its directory; and the error is
  SQLite's own: a write transaction SQLite had already rolled back is no longer rolled back again, whose failure
  ("cannot rollback - no transaction is active") was the reported cause. A failed `COMMIT` is rolled back too, so
  the next write does not fail on the open transaction. An OpenSearch write block answered HTTP 403
  (`cluster_block_exception`, `index_create_block_exception`: a disk past the flood-stage watermark, or an
  operator's block) is a `StoreConnectionError` naming the block (exit 1), not a `StoreAccessDeniedError` (exit 2).
- A batch item whose model call was abandoned at the call timeout and then ended with its output cut off at the
  output-token limit (a runaway generation on a slow local server) fails as the item's own error, counted toward
  `indexing.max_document_failures`: it was retried, sending the same input to the same limit again, or, when the
  call was still running one call timeout later, failed with `ModelCallStillRunningError`, counted as an outage, so
  every later run paid for it again. Docs: [local mode](docs/guides/local-mode.md) says that on a CPU server
  `providers.llm.max_output_tokens`, not the timeout, bounds what a runaway answer costs (it advised raising the
  timeout instead of lowering it), with measured answer lengths, and that a Bedrock language-model id unknown to
  the catalog is warned of at load, not refused (only the embedding and rerank ids validate against it).
- An answer the model provider's content filter stopped (Bedrock `stopReason` `content_filtered` or
  `guardrail_intervened`, an Anthropic `refusal`, an OpenAI-compatible `finish_reason` `content_filter`) is reported as
  declined, `metadata.abstained: true` with the new `abstention_reason` value `content_filtered`, the fixed decline as
  its answer and one WARNING naming the stop reason; it was a successful empty answer with no warning, which `run-eval`
  scored as a wrong answer; `run-rag`'s text output says below the answer that the content filter declined it, since the
  decline's sentence says no relevant information was found. An ingestion call it stops fails its item as the item's own
  error with a WARNING naming the filter, and is not retried (it was retried as unparseable output and paid again). A
  response that filled the model's context window (`model_context_window_exceeded`) counts as cut at the output limit.
- A model or credentials the provider refuses is a configuration error (`error_class` `configuration`, exit 2) whose
  message names the model, the region or server and the fix, not an unexpected failure with a masked reason (exit 1): no
  valid AWS credentials (none, an SSO token expired, never cached or refused, a failing `credential_process`) or an AWS
  profile that does not exist, a Bedrock model id Bedrock refuses (a typo such as `anthropic.claude-sonet-5-5`, which
  the catalog only warns of) or has no access to, a local model the server does not hold (HTTP 404: "pull it (`ollama
  pull <model>`)") or a key it refuses. `run-ingestion`'s embedding probe stops the run on it before any extraction (it
  logged it at DEBUG, paid for the extraction and failed at indexing). The provider's own message stays out of every
  surface, as before. A credential error met while a Bedrock model id was resolved is now a `ModelConfigurationError` (a
  `ConfigurationError`), no longer an `AWSServiceError`.
- A `run-ingestion` stage whose model calls the provider refuses for the model or the credentials (a mistyped
  `models.default` or `models.fast`, a local language model the server does not hold) fails with that
  `ModelConfigurationError`'s own message (the model id, the region or server and the fix) and exits 2,
  `error_class` `configuration`, as `run-rag` and `run-eval` do: the stage said "a failure of the model, its quota or
  the service, not of the documents" and the run exited 1, which a scheduler retries although no retry can succeed.
  Any `ConfigurationError` a stage fails on exits 2 now (it exited 1); the finished stages are kept, so fixing the
  setting and rerunning with `--pipeline-id` resumes the run
  ([exit codes and JSON](docs/reference/exit-codes-and-json.md#exit-code-2)).
- `run-ingestion`'s texts match what the run does: `--output-directory`'s help names the export `<path>.json` by the
  file's path in the source directory (it said `<stem>.json`), `--estimate` says its output comes from the stages'
  measured output rates (it named one benchmark ratio), and a run whose stage's model calls passed their call timeout
  ends with the next step to raise `providers.llm.timeout_seconds` or lower `processing.max_concurrency`, as
  [exit codes and JSON](docs/reference/exit-codes-and-json.md) now says too.

### Security

- A parsed file's metadata no longer sets the keys ingestion sets (`RESERVED_METADATA_KEYS`: the namespace `index`,
  `filters`, a document's identity and the run-state keys `unparsed_content_hash`, `source_kind` and `seed_graph`). A
  loader's metadata is the file's (the PDF loader keeps the information dictionary, for `PyPDFLoader` parity), and
  nothing filtered it, so a file's entries could set those keys: the namespace a document was written into, its
  content hash or its registry record. The document converter now moves each such key a loader returns under
  `ignored_metadata` (values no stage reads; one WARNING names the files), for every loader, a registered one
  included. A pre-parsed `Document` JSON keeps its own `index` and `filters` and no longer sets a run-state key, and
  `InputDocument` refuses those keys too. A model's `<attributes>` no longer set an item attribute ingestion sets
  (`index`, `filters`, the bookkeeping ones). A reset asks before it rebuilds a namespace other than the run's, and a
  resumed pipeline id parses again.
- `run-mcp-server --transport streamable-http` takes `--allowed-host` (repeatable: a host name or address, accepted
  on any port) and `--allowed-origin`, which it passes to `build_mcp_app(allowed_hosts=..., allowed_origins=...)`.
  With `--allowed-host` a server bound to a non-loopback address refuses a `Host` that names none of the given hosts
  (421) and an `Origin` that names none of them or of `--allowed-origin` (403), as one on loopback does. Without
  `--allowed-host` such a server checks neither header, as before, for a proxy in front that owns them. The guide's
  private-network deployment has no proxy: there no component validated `Host` or `Origin`, and the MCP
  specification says that a server MUST validate `Origin`, so the guide now requires `--allowed-host` for it
  ([MCP server](docs/guides/mcp.md#http-and-remote-deployment)).

## [0.4.0] - 2026-12-02

### Highlights
- Query limits beside the deadline: a query's model calls and input tokens can be bounded, for every query or one
  (`search.query_max_model_calls`, `search.query_max_input_tokens`, `RAGInput.limits`); a fan-out keeps to what fits
  and `auto` routes only to strategies that fit (#756, #759).
- An ingestion run's budget in model calls or USD, which stops a run that a re-run resumes, and
  `run-ingestion --estimate`, each stage's calls, tokens and USD counted without a model call (#756, #761, #762).
- One streaming path, `GraphRAGChain.aquery_events()`, which runs the whole query (limits, guardrail, metrics and
  memory included), and one query's answer reasoning effort (`RAGInput.effort`, `run-rag` and `run-eval --effort`)
  (#757, #759).
- `run-describe`, the console and the MCP server say why a namespace is due for a rebuild (#757).
- One `retry` profile per caller, an evidence tag on every numeric default, MinHash name matching and deduplication
  that propose the pairs at their threshold (deduplication also compares the numbers: a form filled in twice stays two
  documents) (#758, #762).
- A per-query audit record from every surface, its caller named by a trusted proxy's identity header (#820), and
  `namespace` as the one name of an index namespace, the old names deprecated (#834).
- Path filters (`attr_file`, `attr_folder`) that scope a question to a file or a folder (#835), and the MCP tool
  `kg_get_chunks`, which reads the chunks a record cites (#836).
- Held-out evaluation splits and retrieval nDCG@k (#818); Korean on a CDK deployment split from the Latin terms beside
  it (`cjk_script_split`, #819).
- The first release published on PyPI: `pip install unified-kg-rag-on-aws` (Python 3.11.5–3.12; with an extra,
  `pip install 'unified-kg-rag-on-aws[local]'`) (#948).
- Breaking: the CLIs log to stderr, stdout holding only a run's output (#833); a community report's `depth` counts
  from the first Leiden pass, as MS GraphRAG's `community_level` does (#828); `run-console` and a background
  `run-mcp-server --transport streamable-http` exit 130 when Ctrl-C stops them, where they exited 0 (and 143, not
  130, for SIGTERM followed by Ctrl-C).
- Upgrading: most namespaces need one run with `indexing.reset: true` (*Upgrading* steps 2-5), which stamps the path
  filters (`attr_file`, `attr_folder`), writes every community report at its new depth, matches the whole corpus's
  names again and rebuilds a CDK deployment's Korean indices with `cjk_script_split`.

### Breaking changes

- `EvaluationResult.enable_thinking` is gone: nothing recorded it (it was always false). A saved result that holds
  it still loads.
- `EvaluationManager.benchmarks_of(queries)` is gone (#818): `EvaluationManager.labels_of(queries, "benchmark")`
  counts the queries per benchmark label as it did (*Upgrading* step 21).
- `config.evaluation.prices` is gone from the Python surface: read and set `config.models.prices`
  (`EvaluationConfig(prices=...)` is refused as an unknown field; a config file or `UKR__` variable that sets
  `evaluation.prices` still loads, with a WARNING). `unified_kg_rag.evaluation.comparison.answer_cost_usd` is
  `unified_kg_rag.domain.pricing.usage_cost_usd`.
- `config.retry.max_attempts` and the other flat retry fields are gone from the Python surface, and
  `RetryConfig.transient_policy()` with them: read and set the profiles (`config.retry.model.max_attempts`,
  `config.retry.ingestion_item`, ...). Configs that set the flat keys still load (*Deprecated*).
- `RAGInput.search_type` defaults to `None` (the config's `search.search_type`, hybrid unless set), and
  `EvaluationConfig.retrieval_k` is a list of cutoffs (a number still loads, as a list of one).
- A community report's stored `depth` (and `max_cut_depth`), which `search.global_search.community_depth` cuts at, now
  counts as MS GraphRAG's `community_level` does: 0 is the first Leiden pass over the whole graph, the coarser levels
  built above it are negative (`Community.depth`, `HierarchicalCommunity.depth`; `build_hierarchy` returns a
  `Hierarchy` with its `first_pass_levels`). It counted from the coarser root, so depth D was upstream's level D - k,
  k the coarser levels a corpus produced. A cut at depth D now holds upstream's level-D communities (on LFR graphs of
  500 to 2,000 entities: 13/17/39 at depth 0, as upstream's level 0; 72/116/230 at depth 1, upstream's level 1 holding
  75/126/235 at its `max_cluster_size` 10), so the default depth 2 maps the reports it mapped before on those graphs
  (the 99-report cap steps it to the same cut, which `global_cut_depth` may name one lower). A cut over the cap steps
  down past depth 0 into the coarser levels (a negative `global_cut_depth`), as it stepped down to the root before:
  each report stores `min_cut_depth`, the shallowest cut it belongs to (`CommunityReport.min_cut_depth`), so a
  coarser cut holds the first-pass communities no coarser one groups too. On larger graphs the depth-0 cut outgrows
  the cap (on planted graphs at the defaults: 132 reports at 6,000 entities, 120 at 9,000), so the default query maps a
  coarser cut there, not the 99 depth-2 reports most similar to the query. With
  `use_dynamic_selection` the ratings start at the first pass's communities, as upstream's, instead of the 3 or 4
  coarser roots. Stored reports keep their depth until a reset (*Upgrading*): a namespace that holds a report written
  without `min_cut_depth` steps down to depth 0 only, the reports its later incremental runs write included, and gets
  a `community_depths` rebuild reason (remedy `reset`) in `run-describe`, the console, MCP and the run's
  `rebuild_due`. Both read the reports (one search for a report without the field), not the build record, which a
  principal without `indices:admin/mappings/get` cannot read and a record a later run rewrote does not date (a
  rewritten record stores no `package_version`).
- Custom backends: the old-report gate reads two new methods, `BaseGraphRAGRetriever.aholds_root_depth_reports` (global
  search) and `StoreInspection.holds_root_depth_reports` (the `community_depths` reason). Both default to `None`
  (cannot tell), so a custom document retriever that does not override the first steps no cut below depth 0 and maps
  the most similar reports of a cut over the cap (one WARNING names the retriever class), as before the coarser cut;
  one that does not override the second never gets the `community_depths` reason. A retriever without a build
  record used to be read off its reports alone. `docs/guides/extend.md` lists both.
- The CLIs log to stderr in text mode too, and write the EMF records of `--metrics-sink cloudwatch` there, so stdout
  holds only a run's output; on a stdout or stderr that is no terminal no line is wrapped or cropped at 80 columns (a
  panel or table is drawn as wide as its widest line: `run-ingestion`'s source and cache paths lost their ends), and
  `run-rag --query ... > answer.txt` keeps the answer, its citations and a sources line as plain text, its banner,
  settings panel and progress lines on stderr; `run-visualization`, whose result was its log line, prints the output
  directory and each file written; `setup_logging` without a `stream` logs to stderr. A script that read the logs from
  stdout reads stderr (`2>&1` keeps both on one stream).
- A filter on `attr_file` or `attr_folder` (*Added*: path filters) is refused on a namespace built before this
  release, a document's own `file` or `folder` filter included, until it is rebuilt (*Upgrading*).
- `VectorIndexer` is split by concern, for extenders: its other concerns are `Protocol`s of their own, exported from
  `unified_kg_rag` and `unified_kg_rag.ports`, and each caller takes the one it uses. `VectorIndexer` inherits all
  five, so a store that subclasses it keeps every method and default, and `VectorIndexer.<method>` still resolves.
  Old `VectorIndexer` methods by new port: `ExtractionRecordStore` (`read_` / `write_` / `delete_` /
  `retain_extraction_records`, `stored_extraction_record_keys`, `extraction_record_keys`,
  `prepare_extraction_records`); `SummaryTreeStore` (`scan_text_unit_pages`, `read_text_unit_fields`,
  `read_summary_nodes`, `read_summary_tree_record`, `embed_summary_texts`, `write_summary_tree`,
  `delete_summary_nodes_citing` / `_outside`, `delete_summary_tree`); `BuildRecordStore` (`record_build`,
  `read_build_record`, `add_` / `drop_build_artifacts`); `StoreInspection` (`describe_indices`, `ingested_suffixes`,
  `scan_items`, `holds_any_text_unit`); `SchemaAnnotationStore` (`read_` / `write_schema_annotations`,
  `holds_any_item`), which `GraphIndexer` inherits too, one contract for both stores. The rest stays on
  `VectorIndexer`. `VectorIndexer.scan_text_units` is gone, and `scan_text_unit_pages` no longer pages it by default:
  a store that implemented only `scan_text_units` implements `scan_text_unit_pages` or builds no summary tree.
- CDK: the stacks map `ko` to `cjk_script_split` (*Fixed*), so a redeployed stack's Korean indices, built with `cjk`,
  stop the first incremental run before any write until one run with `indexing.reset: true` rebuilds them (*Upgrading*
  step 2; `-c opensearch_korean_analyzer=cjk` keeps the old analyzer).
- With `processing.deduplicate` on, an incremental run deletes the near-copies 0.3.0 indexed beside their originals
  and indexes the template documents 0.3.0 dropped as copies (*Fixed*; *Upgrading* step 6).
- A custom language-model factory whose models cache prompts keeps a prompt-cache checkpoint on its system prompts
  only if it defines `prompt_cache_marker(llm)` (*Changed*; *Upgrading* step 16).
- `run-visualization` without `--output-directory` writes its pages to `visualization_outputs/<namespace>/`, not
  `visualization_outputs/` (*Changed*; *Upgrading* step 17).
- `run-console` exits 130 when Ctrl-C (SIGINT) stops it, a background launch included, where it exited 0 (*Fixed*;
  *Upgrading* step 19). A second signal while it drains keeps the first one's code: SIGTERM and then Ctrl-C exits 143,
  where it exited 130.
- `run-mcp-server --transport streamable-http` started in the background (SIGINT inherited ignored) exits 130 when
  Ctrl-C (SIGINT) stops it, where it exited 0 (*Fixed*; *Upgrading* step 20). A second signal while it drains keeps
  the first one's code, as for `run-console`: SIGTERM and then Ctrl-C exits 143, where it exited 130.

### Upgrading
From 0.3.0. The runbook's [Upgrading the library](docs/operations.md#upgrading-the-library) links here.
1. Move what the load's WARNINGs name: the flat `retry` keys to their profiles
   ([Deprecated keys](docs/reference/configuration.md#deprecated-keys) lists where each one goes) and
   `evaluation.prices` to `models.prices`. Python code that reads or sets them, or reads
   `EvaluationResult.enable_thinking`, needs the change now (*Breaking changes*); replace the deprecated Python names
   (`on_answer_chunk`, `RAGInput.enable_thinking`, `TransientRetryConfig`) before 0.5.0 removes them. The load's
   WARNINGs come before logging is set up, so they print to stderr as plain lines, also under `logging.log_format:
   structured`; a pipeline that reads stderr as JSON lines skips them, so read them from a run in a terminal.
2. A CDK deployment's Korean indices were built with `cjk`, and the stacks now map `ko` to `cjk_script_split` (*Fixed*):
   an incremental run stops before any store write (`'<field>' uses 'cjk' (needs 'cjk_script_split')`; the registry
   has by then marked the run's new documents pending, so the next run counts them as changed) until one run with
   `indexing.reset: true` rebuilds them ([Re-ingest](docs/operations.md#re-ingest)); deploy with
   `-c opensearch_korean_analyzer=cjk` to keep them until then.
3. A namespace indexed incrementally keeps the name matches 0.3.0's MinHash index made among the names it holds: a run
   matches its delta's names with the new index. Run with `indexing.reset: true` (on every backend) to match the whole
   corpus again.
4. A namespace indexed incrementally keeps its community reports at 0.3.0's depths, which global search reads one or
   more levels too coarse beside the depths a later run writes (*Breaking changes*). Run with `indexing.reset: true`
   (on every backend) to write every report at its depth.
5. The documents of a namespace indexed incrementally have no path filters (*Added*), so a query with `attr_file` or
   `attr_folder` is refused there. Run with `indexing.reset: true` (on every backend) to stamp them.
6. With `processing.deduplicate` on, deduplication decides otherwise both ways (*Fixed*): the numbers rule keeps
   template documents 0.3.0 dropped as copies, which the next run indexes as new documents, and the exact index finds
   near-copies 0.3.0 missed, so a run drops more of them and an incremental run deletes the copies 0.3.0 indexed
   beside their originals (its WARNING names them; `indexing.max_deletion_share` stops a run deleting past its share
   until confirmed, and its question counts these copies apart from files gone from the corpus). Raise
   `processing.deduplicate_similarity_threshold` to 0.97, which reads about as 0.3.0's 0.9 did, to keep them.
7. A build record written by 0.3.0 has no `answer_fingerprints`: a report or description summary setting changed since
   that build is named as a rebuild reason (`answer_settings`) only after the next full build records them.
8. The `text_chunking` and `description_summarization` prompts changed (*Fixed*): what they made re-keys, and no reset
   is needed (a `custom_prompts` human override of either keeps its keys). With `chunker_type: intelligent`, the
   default, the stored chunk-boundary answers no longer match: the next run asks the chunking model again once per
   pre-chunk worth a call (the boundary calls `run-ingestion --estimate` counts) for every document it chunks (each
   one on a full build, the delta on an incremental run), and a text unit whose boundaries move is extracted and
   embedded again. The last full build's description summaries read as made under other settings (`answer_settings`):
   incremental runs keep them, and the next full build summarizes every entity and relationship over the threshold
   again (one call each).
9. Name the namespace `namespace` where you set it (*Deprecated*): `--namespace` for `--suffix`,
   `processing.document_parsing.namespace` (`UKR__PROCESSING__DOCUMENT_PARSING__NAMESPACE`) for `index_value`,
   `RAGInput.namespace` for `suffix`, `run-eval --arm ...,namespace=` for `suffix=`. The old names still work until
   0.5.0.
10. `answer_contains` reads the answer's first line now (*Fixed*): a `run-eval` result saved before records no
   `answer_scoring.answer_contains_reads` and is refused as `--baseline-results` (or in a rebuilt comparison) beside a
   run of now. Score its saved answers again, with no new answer: `run-eval --from-results <old results> --rescore`
   (an `extracted` `answer_span` calls only the answer-span model), then compare against the re-scored run.
11. A script that reads the CLIs' log lines, or the EMF records of `--metrics-sink cloudwatch`, from stdout reads
    them from stderr now, in text mode too (*Breaking changes*): stdout holds only the run's output (`2>&1` keeps both
    on one stream).
12. A custom vector store that implements `VectorIndexer.scan_text_units` and not `scan_text_unit_pages` builds no
    summary tree (*Breaking changes*): the method is gone and nothing calls it. Implement
    `SummaryTreeStore.scan_text_unit_pages`, which yields the text units in id order, one page at a time.
13. A custom document retriever that does not override `BaseGraphRAGRetriever.aholds_root_depth_reports`, or a custom
    vector store that does not override `StoreInspection.holds_root_depth_reports`, answers `None` (cannot tell)
    (*Breaking changes*): global search then steps no cut below depth 0 on it (one WARNING names the retriever class),
    and the `community_depths` rebuild reason is never named for the store. Implement both
    (`docs/guides/extend.md`): each says whether the namespace's live report index holds a report written without
    `min_cut_depth`, `False` when it holds none.
14. Python code that reads `RAGInput.search_type` gets `None` where the caller set none (the query runs the config's
    `search.search_type`), and code that reads `EvaluationConfig.retrieval_k` gets a list of cutoffs (*Breaking
    changes*): read `config.search.search_type` for the type a query runs, and `retrieval_k[0]` for the cutoff that
    scores `hit_at_k`, `recall_at_k` and `ndcg_at_k`.
15. A `custom_prompts` block that 0.3.0's `run-prompt-tuning` wrote holds its few-shot examples (corpus text) bare in
    `graph_extraction_system`, and the profile's domain, language and persona as the model answered them
    (*Security*), so a sampled document can still add instructions to every extraction and report. Run
    `run-prompt-tuning` again and copy the prompts it writes
    ([Domain adaptation](docs/guides/domain-adaptation.md#prompt-tuning-run-prompt-tuning)), or edit the old block:
    the examples inside a `<domain_examples>` block the prompt declares as data, each profile answer one short line
    without `<`. A changed `graph_extraction_system` extracts every document again on the next run (model calls); a
    changed `community_report_system` is a rebuild reason (`answer_settings`) until the next full build.
16. A custom language-model factory whose model records set `supports_prompt_caching` puts no prompt-cache checkpoint
    on its system prompts unless it defines `prompt_cache_marker(llm)` (`"cache_point"` or `"cache_control"`): the
    choice moved from the provider-neutral chain builder into the Bedrock factory. Define it, as
    `BedrockLanguageModelFactory.prompt_cache_marker` does, to keep the checkpoint.
17. A script that reads `run-visualization`'s pages from `visualization_outputs/` without passing
    `--output-directory` finds them under `visualization_outputs/<namespace>/` (*Changed*); pass
    `--output-directory visualization_outputs` to keep the old place.
18. A DynamoDB doc-status registry or an S3 stage-cache sync that ran in the environment's region (`AWS_DEFAULT_REGION`
    or the profile's), not `aws.region_name`, now runs in `aws.region_name` (*Fixed*). If its table or bucket is in
    the other region, set `aws.region_name` to that region, or move the table; a registry left behind reads every
    document as new.
19. A script or supervisor that stops `run-console` with Ctrl-C (SIGINT) and reads its exit code gets 130 now, not 0
    (*Breaking changes*): read 130 as the stop it asked for, as for `run-mcp-server`
    ([Exit codes](docs/reference/exit-codes-and-json.md#exit-codes)).
20. A script or supervisor that starts `run-mcp-server --transport streamable-http` in the background and stops it
    with Ctrl-C (SIGINT) gets 130 now, not 0 (*Breaking changes*): read 130 as the stop it asked for
    ([Exit codes](docs/reference/exit-codes-and-json.md#exit-codes)).
21. Python code that calls `EvaluationManager.benchmarks_of(queries)` calls
    `EvaluationManager.labels_of(queries, "benchmark")` (*Breaking changes*): the same counts per
    `metadata.benchmark` label, and `labels_of(queries, "split")` counts the held-out halves.
22. From a `main` checkout: a namespace a development build of `main` before #852 wrote holds community reports
    without `min_cut_depth` too, though its build record names 0.4.0.dev0: `run-describe` names `community_depths` for
    it (it reads the reports, not the record), and global search steps no cut below depth 0 there. Run with
    `indexing.reset: true` to write every report at its depth.
23. From a `main` checkout: a `run-eval` result a development build of `main` saved with
    `answer_scoring.answer_contains_reads: first_line` cannot be compared with a run of now, which records
    `first_line_v2` (*Fixed*): its first line stopped at a lead-in line and ran on into a support line opening with a
    citation marker, so its `answer_contains`, and its `exact_match` and `token_f1` under a `first_line` or
    `extracted` `answer_span`, read other text. Score its saved answers again:
    `run-eval --from-results <its results> --rescore`.

### Added

- `graph.visualization.interactive.max_edges`: a drawn graph keeps at most this many relationships between its nodes
  (3000; 0 for all), by their links, each node's strongest first (a link merging several relationships of one pair
  counts each, and one that no longer fits whole is drawn with its heaviest relationships that fit, one kept for each
  node's own strongest link, so a pair merging more than the cap neither vanishes nor takes every other node's link;
  `run-visualization`'s tooltip of such a link says how many of them it draws): a dense graph's 600 drawn nodes sent
  all of their 27,863 links (8.1 MB) and blocked the Graph page's main thread 4-5 s; with the cap 1.1 MB and about 1 s
  ([measured](docs/concepts/defaults-and-evidence.md#graph-page-size)). The Graph page says how many it drew, and an
  entity's panel lists all of its links (the first 40, the rest on "Show all relationships"); `run-visualization`'s
  interactive page says at its top how many of the nodes and links it drew when it drew part of the graph, and the run
  logs it at WARNING (an INFO line before).
- The console's header picks the namespace Ask, Evaluate and Graph read, of those the stores hold (`/api/namespaces`;
  the Ask, evaluate and graph requests take `namespace`); Ingest writes into it unless told another. `run-console`
  takes the provider flags of the other CLIs (`--backend local` opens the local flow without a config file) and
  `--namespace`, and passes them on to its jobs. Ask's collapsed "Query processing" section shows the follow-up
  rewrite, the translation and the extracted entities and keywords.
- One name for the namespace on every surface: `--namespace` on every CLI that reads or writes one,
  `RAGInput.namespace`, `processing.document_parsing.namespace`, `run-eval --arm ...,namespace=`,
  `describe_namespace(config, namespace)`, `export_graph(namespace=)` and the console's requests (`namespace`).
  Messages, `--help` and `run-describe` say "namespace"; a `run-eval` manifest records `cli_args.namespace` and an
  arm run's `arm.namespace` (a saved run's `suffix` still pools). The old names are *Deprecated*.
- One owner of model prices: `models.prices` (`domain/pricing.py`) prices every USD figure, the `run-eval` comparison,
  the console's answers and dashboard alike. A price keyed by the bare model id, or by one inference profile's id,
  prices the model under every profile when no other entry disagrees. `evaluation.prices` is deprecated: it loads
  into `models.prices` with a WARNING (an entry both name keeps the `models.prices` price), through one rule for
  deprecated keys (`DEPRECATED_KEYS`, file and `UKR__` variables alike, listed in the configuration reference). The
  console's Settings page lists each deprecated key the file sets, and each removed one, with the loader's warning
  (a removed key's reason in the page's language), when it opens and in a review (a deprecated key set beside its
  replacement to another value too, which keeps the file from loading), and marks a field a deprecated key loads into
  as set by it, with the value in force (a mapping the file sets too starts from both merged). Editing that field,
  "Use the default" on it, or the notice's Remove, moves the key's value into each replacement the file does not set
  and drops it, so a reset field takes its default (removing `models.prices` removes `evaluation.prices` too).
  An ingestion run it prices publishes its USD as the `llm_cost_usd` metric (the CDK dashboard's "LLM cost" widget).
- Query limits beside the deadline
  ([Query: Model-call and input-token limits](docs/guides/query.md#model-call-and-input-token-limits)):
  - `search.query_max_model_calls` and `search.query_max_input_tokens` (off by default) bound one query's model calls
    and input tokens; `RAGInput.limits` (`QueryLimits`, exported; the MCP tools' `limits`) lowers them and the deadline
    for one query, never raising them. They count the calls a query plans (a transient retry reuses its attempt's
    room), while the usage counts every attempt sent. A call past a limit is refused before it is sent (the usage
    callback raises its refusal, which LangChain swallowed, and LangChain's own WARNING of it is dropped).
  - `global`, `drift` and `iterative` start only the calls that fit beside the answer and list the rest in
    `metadata.degraded` (reason `query_limit`); `auto` routes only to strategies whose fewest calls fit
    (`metadata.routing.over_limits`) and starts no speculative extraction; the answer's context is cut to the room
    left (`query_limit: N of M sections cut`); the optional calls (translation, extractions, follow-up rewrite,
    planner, output repair) never take the answer's call or least input.
  - An answer the limits left no context abstains (`abstention_reason: query_limit`); an `auto` query no strategy of
    which fits fails before any call with `UsageLimitExceededError` (exported; `limit_exceeded`, exit code 1, console
    HTTP 422, not counted in `query_failed`). An MCP deadline names the setting it came from
    ([MCP](docs/guides/mcp.md)).
  - The console's Ask page, `run-rag`'s text output and the Dashboard (`limited`; an older console store gains the
    column when opened) show the declines and skipped steps; the `query_limited` metric and the
    `kg_rag.query_limited` span attribute count a query its limits cut short
    ([Telemetry](docs/reference/telemetry.md)).
- One streaming path: `GraphRAGChain.aquery_events()` (sync `query_events()`) yields typed events (`QueryEvent`,
  exported with `QueryStart`, `QueryRouted`, `QuerySources`, `AnswerChunk` and `QueryResult`): the query `ainvoke`
  runs, its deadline, query limits, guardrail, metrics and memory included, ending with its `RAGOutput`. LangChain's
  `astream_events` is left as LangChain defines it. `astream` / `stream` yield the text of these events, so a streamed
  answer now reads its citations' lineage, records its answer on the query span and is traced in the query's trace, as
  an unstreamed one is. The query waits for its reader at each event; a reader that stops ends it as the Fixed entry
  on a cancelled streamed answer says, its query span naming the strategy it ran. Under the output guardrail the
  answer model still streams (its first chunk bounded by `search.model_timeout_seconds`) and nothing is shown until
  the whole answer is screened: then its sources and the screened answer, one chunk, before the turn is written. The
  console's Ask page reads the events. A transient retry while the stream waits for its first chunk starts only if it
  can end within that window, as in 0.3.0: past it the model's error is raised, not a first-chunk timeout.
- Rebuild due: `run-describe` (`rebuild`, `Rebuild due (...)` lines), the console's Ingest page
  (`/api/namespace/methodologies`, under the methodologies picked) and the MCP `kg_describe_schema` tool say why a
  namespace is due for a rebuild under the config, from one owner (`rebuild_due`; `RebuildReason`, `RebuildReasonKind`
  and `RebuildRemedy` exported): community counters past `indexing.community_compaction`, reports or description
  summaries its full build made under other settings (a run with `indexing.reset: true`), changed extraction settings
  or a methodology it lacks (applied by the next run). The build record gains `answer_fingerprints` (the full build's
  report and summary settings, kept by incremental records); a record written earlier names none. A run logs a WARNING
  per reason of the records it wrote and lists them by suffix in its JSON result (`rebuild_due`), their count as the
  `rebuild_due_reasons` metric (the CDK dashboard's "Incremental run health" widget).
- `RAGInput.effort` (`low` to `max`) sets one query's answer reasoning effort in place of its tier's
  `aws.bedrock.default_effort` / `fast_effort`: it turns reasoning on for a model that opts in, raises the answer's
  max_tokens to leave that level's reasoning room on every model family (its context sized to what the model's window
  leaves beside that output) and, on an older Claude model (4.5 and before), sizes its thinking budget; unset, nothing
  changes. An effort the answer model cannot apply (a level it does not take, or a model that does not reason, as a
  local server's) is refused before any answer's model call (`InvalidArgumentError`); a search, which makes no answer,
  takes any. `run-rag --effort` and `run-eval --effort` set it (a dataset item's `metadata.effort` wins in `run-eval`,
  which checks every effort each run asks for, an item's, an `--arm`'s and the closed-book arm's too, before any run
  answers in either run order, and fails one a model refuses, exit 2; the closed-book arm answers at it); the MCP
  tools and the console's Ask page do not take it. The query span (`kg_rag.effort`,
  `kg_rag.limits.max_model_calls`, `kg_rag.limits.max_input_tokens`) and the query metrics record (`effort`,
  `limits.*` properties) name the effort and the limits in force.
- An ingestion run's budget and cost estimate. `processing.max_run_model_calls` and `processing.max_run_usd` (off by
  default; USD priced by `models.prices`) refuse the model call that would pass them and stop the run once the calls
  already sent have answered (`RunBudgetExhausted`, exported, error class `limit_exceeded`, exit 1): its finished
  stages are checkpointed and those answers kept in the LLM response cache, whose hits take none of the budget, so a
  re-run with the same pipeline id (the stop's message names it, as does a refusal to index after a failed corpus
  stage) resumes and pays only for what was not answered. The stop's JSON status and message give the calls the run
  paid for (`token_usage`, `cost_usd` when priced), and the stage it stopped in keeps its calls in its record and
  publishes them (`llm_calls_<stage>`), so the stop and its resume count each paid call once. `run-ingestion` refuses
  a `max_run_usd` run whose stages call a model `models.prices` does not price before any stage runs (exit 2, error
  class `configuration`), naming it (the description summaries of the community detection and the indexing
  included). `run-ingestion --estimate` parses, deduplicates (`processing.deduplicate`) and chunks the corpus without
  a model call and prints each stage's calls, tokens and USD for the stages the text units decide (extraction,
  gleaning, claims, translation, intelligent chunking; `about` for the stages that read text translated into another
  language, counted at the source text), naming the graph-dependent ones it cannot count (its table folds a long
  model id or stage name at 80 columns rather than cutting it). The console's Ingest page offers to resume a run
  stopped at its budget (its options without the forced recompute), and its run lists and the Dashboard mark such a
  run as stopped at its budget, a warning, not failed, its card keeping its own stages after the resume. The
  Dashboard and the Ingest job card give a job's USD as its run recorded it (`cost_usd`), else an ingestion job's at
  `models.prices`.
- Every numeric configuration default says what it rests on: an evidence tag (`json_schema_extra=evidence(...)`,
  `domain/models/evidence.py`) of `measured` (linked to its run in Defaults and evidence), `upstream` or `deviation`
  (naming the original's value), `operational` or `unmeasured`. The configuration reference prints it in an Evidence
  column and lists the defaults no run compared; a unit test fails an untagged numeric default, and another a new
  numeric module constant not listed with its reason (`tests/fixtures/numeric_constants.py`).
- `processing.minhash_similarity_threshold`: the threshold of `resolution_method: minhash`, a Jaccard similarity of
  character 3-grams that reads lower than the `sequence_matcher` ratio of the same pair; unset, it is
  `similarity_threshold`, as before. It keys the stage caches only where it changes a match: under `minhash`, set to
  another value than `similarity_threshold`.
- `processing.deduplicate_similarity_threshold` (default 0.9, the fixed value before): the 3-gram similarity at which
  `processing.deduplicate` reads two documents as copies, up to 1.0 (its index takes name matching's layout).
- The `text_chunking` stage warns when chunk sizes counted in characters (`length_unit: chars`) meet a corpus whose
  characters cost at least twice Latin text's estimated tokens (Han, Hangul, Kana, Thai, Greek, Hebrew, Devanagari,
  Arabic: a chunk then holds that many times the tokens of an English one), and when text units are estimated over
  the embedding model's input, which embeds only their start; each names the size that made the units
  (`fallback_chunk_size` under the simple chunker). No backend's defaults warn; nothing else changes.
  `Providers.embedding_model_info()` (its `EmbeddingModelInfo` now exported) reads the limit from the Bedrock
  catalog without building a client, and a Bedrock rerank model given by profile id or ARN finds its record.
- The `retry` section has one profile per caller, each a `RetryPolicy` (`max_attempts`, `base_delay_seconds`,
  `max_delay_seconds`, `max_total_seconds`, `jitter`; exported): `model`, `ingestion_item`, `model_server`,
  `graph_store`, `query_store` (OpenSearch and graph-store query reads), `bulk_item` and `registry_batch`, beside
  `judge_max_attempts` (the flat keys are deprecated, see *Deprecated*). Each profile defaults to its caller's 0.3.0
  values, so nothing waits otherwise; the ingestion item backoff (30 s doubling to 120 s, which ignored the section),
  the OpenSearch and Neptune query, bulk-item and DynamoDB batch backoffs, fixed in code before, are set there now, and
  every caller draws its waits with one backoff function (a Neptune batch and its per-item fallback under one
  `max_total_seconds`). A profile set in part keeps its own defaults. The clients' own retries stacked under them are
  set there too: `client_max_attempts` of `retry.model` (botocore's requests per Bedrock call of ingestion and
  evaluation) and of `retry.bulk_item` (the OpenSearch indexing client's), both 6, their 0.3.0 counts; only those two
  profiles (`ClientRetryPolicy`) have the key, and setting it on another one is refused naming them, in a file, a
  `UKR__` variable, `Config(...)` or an assignment alike. No caller retries a call the usage limits refused.
- The load harness covers the answer stream: `load.py http --disconnect-share` disconnects that share of questions
  after their first answer chunk, then 16 at once at any concurrency, then asks one that must answer, and with
  `--models` gates on the connections left open to the chaos model server after each level
  (`held_model_connections`); the chaos model server streams reasoning chunks (`reasoning_chunks`) and drops answers
  after their reasoning or first chunk (`reasoning_drop_rate`, `answer_drop_rate`, one request body's reasoning at
  most `reasoning_drops_per_body` times within `reasoning_drops_window` seconds); the nightly runs one
  `sweep --stream` level under them, capped below its retry attempts, whose errors must equal the answers dropped
  after their first chunk, and one `http --disconnect-share --models` level against the console, which must leave no
  model connection held.
- `indexing.neptune.batch_max_steps` (default 1,500, the Gremlin steps Neptune's user guide advises a request at
  most): an entity or community write batch closes at it or at `batch_size` items, whichever comes first.
- Held-out evaluation: `prepare-benchmark` labels every row `metadata.split` (`tune`/`test`, the SHA-256 of its
  question id mod 2), `musique --split` draws one half, and `run-eval --split` answers one; `prepared.json` records
  the draw (seed, sizes, split, sources' SHA-256) and the dataset it describes, and the run manifest of that dataset
  copies it (`dataset.prepared`).
- The run manifest stores `answer_settings`, the map `retrieval_config_sha256` hashes; a refused pooling names the
  settings that differ.
- Retrieval `ndcg_at_k` (binary relevance, log2 discount), and several cutoffs: `evaluation.retrieval_k` takes a
  list, the first keeping the `*_at_k` names, each further k adding `hit_at_<k>`, `recall_at_<k>`, `ndcg_at_<k>`.
  nDCG credits a file to one reference: the one its full name is, else one its stem names. A reference spelled as
  others' stem is one with them when every file retrieved within the cutoff it matches one of them matches too, the
  specific spelling kept (`report-a` beside `Report-A.pdf` is one relevant document; a file past the cutoff never
  changes a score at it). A file only the stem matches is another document, so a title another title begins with
  (`Amazon` beside `Amazon.com`) stays its own reference, and two files of one stem stay two.
- `search.search_type`, the search type of a query that names none (hybrid), so a `run-eval --arm` compares hybrid
  with lexical or vector in one paired run. The console's questions, the MCP tools and the LangChain retriever
  interface (a retriever's `invoke` / `ainvoke`) read it too when they name none (they sent hybrid).
- Embedding usage for every provider (`embedding_calls`, `embedding_input_tokens`, `embedding_estimated_calls`;
  `usage_schema` 4) and `models.prices.<id>.embedding_per_million_tokens`, which every USD figure adds. The console's
  dashboard sums and prices the embedding role's and model's rows too, and names an embedding model without a price.
- With tracing on, `run-eval` reports per-span latency (`stage_latency_seconds`: answers, mean, p50, p95) in the run
  summary and per comparison strategy, from each answer's `stage_seconds`.
- `search.hybrid.lexical_fuzziness` (default `AUTO`, the fixed value before; `AUTO:<low>,<high>` with low <= high,
  each at most 2^31-1, as OpenSearch parses it, `1`, `2`, or `0` to match exactly, as text or a YAML number): the
  OpenSearch fuzziness of a short lexical query; a value OpenSearch refuses is refused when the config loads. A
  synthetic name-lookup A/B (dev and held-out splits) found no value better on both exact and misspelled names, so
  the default is unchanged
  ([Defaults and evidence](docs/concepts/defaults-and-evidence.md#lexical-fuzziness)).
- A per-query audit record: every query (an answer or a search, failed, timed out, refused or a stream closed early
  included) writes one INFO record on the `unified_kg_rag.audit` logger from the chain, so every surface writes the
  same one: who asked (`user_id`), the index build its admission read, the answer settings' fingerprint (the
  `run-eval` manifest's `retrieval_config_sha256`), the strategy, the ids it rests on and cites, its models, usage,
  `cost_usd` and outcome, the search type, `top_k` and filter keys (never the values) in force, with the question and
  the answer as SHA-256 digests, never their text (for verification, not anonymization: a guessed question can be
  confirmed) (`QueryAuditRecord`, `record_version` 2; [fields](docs/reference/telemetry.md#audit-record)). A query
  that sent no model call (refused, or ended before it ran) records `cost_usd` `0.0` and a usage of 0, and its query
  metrics `query_cost_usd` 0.
  `logging.library_levels: {unified_kg_rag.audit: WARNING}` turns it off.
- A query's spend and evidence in its trace and metrics: `metadata["cost_usd"]` (with `metadata["unpriced_models"]`,
  which names an unpriced embedding model too, left out of the USD)
  prices its usage by `models.prices`, also on the query span (`kg_rag.cost_usd`) and as the `query_cost_usd`,
  `query_input_tokens` and `query_output_tokens` query metrics; the query span names its `kg_rag.query_id` and the
  ids the answer cites (`kg_rag.cited_source_ids`); the retrieval and fusion spans the first 50 results' ids with
  their scores (`kg_rag.source_ids`, `kg_rag.scores`); the trace resource the package's `service.version`. The
  telemetry reference lists the iterative and structured strategies' spans and every query-span attribute.
- `--trusted-identity-header NAME` on `run-mcp-server --transport streamable-http` and `run-console`
  (`build_mcp_app(trusted_identity_header=...)`): off by default; on, each request's queries take that header (an
  authenticating proxy's, such as an Application Load Balancer's `x-amzn-oidc-identity`) as their `user_id`, and a
  request without exactly one valid value (UTF-8, no comma: a comma is a second copy folded into one line) is
  refused (401, saying whether it was missing, sent more than once or malformed). Only behind a proxy that replaces
  (removes or overwrites, never appends to) any copy a client sends. The console's `/api/history` rows name the
  `namespace` a question asked and, under the header, the `user_id` who asked it (new keys; the console's
  `console.sqlite3` gains a `user_id` column on open).
- A `golden-metrics` CI job: every strategy and search type answers the synthetic structural and bridge datasets on
  fake models, and the LLM-free scores and each answer's fingerprint (its ranked sources, the context it read and the
  answer) of the held-out `test` half must equal `tests/fixtures/golden_metrics.json`, which
  `scripts/gen_golden_metrics.py` regenerates
  ([Golden metrics](docs/guides/evaluate.md#golden-metrics-the-ci-regression-gate)). A deep case (a community
  hierarchy of depths -1 to 2, a two-level RAPTOR tree) and fake models that answer each strategy's own steps from
  the question (LightRAG keywords, report ratings, iterative follow-ups, DRIFT follow-ups) cover every methodology's
  own path, dynamic community selection and the global cut's step-down included. An incremental case builds the deep
  world with gleaning on (a unit whose second round fails keeps its ungleaned extraction), then adds, edits and
  deletes documents on reports an earlier release wrote, so the delta merge, the removal's strip, gleaning and global
  search on a mixed store are pinned too; the rebuild reasons and the notes of a killed run are not (their own tests
  are).
- Path filters: ingestion stamps each document's path relative to the corpus root as the document filter `file`, and
  each folder holding it as `folder`, so `attr_file` and `attr_folder` scope a question to a file or a folder at any
  depth on every store, from a directory corpus too (only `InputDocument.filters` gave a document filters before).
  A key a document's own filters give keeps its value, in NFC too. The values are NFC, and a query's values match
  their NFC form too, so a name the file system gave decomposed (NFD Hangul) matches as typed; a `:` in a name is kept
  (`a:b.txt` too, and a corpus folder named like a drive, `x:/`), and a path recorded for a document (a pre-parsed
  document's, an `InputDocument.id`) that starts with a Windows drive (`C:/`) or a URL scheme gets none: that
  document matches no path filter, and ingestion names it in a WARNING. The build record names the keys
  (`document_filter_keys`), and a namespace built without them refuses them, in `kg_get_chunks` too
  ([Path filters](docs/reference/filters.md#path-filters)). A document in a corpus folder named like a drive
  (`x:/y.txt`) is cited with that path too (`run-rag`, the console, MCP and `kg_get_chunks`' `relative_path`): the
  corpus walk marks such a path on its text units (`walked_drive_folder`), and a marked `relative_path` that is the
  unit's stamped `file` filter is read as its path. A document's own drive path stays unnamed even when its own
  `filters.file` equals it (a pre-parsed document's `C:/Users/...`). A text unit an earlier build wrote has no mark:
  re-chunking its document (a full build) names its path.
- MCP `kg_get_chunks(ids)`: an agent reads the chunks a record cites (`chunk_id`, `text_unit_ids`) by id, with their
  text, document, relative path, pages, communities and document filters, and no model call; at most
  `mcp.max_top_k` ids, each record's text cut to `mcp.max_text_chars`; the namespace and filters apply as in
  `kg_search`, and an id that names no chunk they pass is listed in `missing`. It is in `mcp.tools` by default, and
  the server's instructions name it ([MCP server](docs/guides/mcp.md#reading-the-chunks-a-record-cites)).
- MCP `kg_search` and `kg_answer` return the call's `cost_usd` and `unpriced_models`, as `run-rag`, the console and
  `RAGOutput.metadata` state them (`null` when a model called has no price in `models.prices`): they returned only
  `usage`, so an agent host that budgets per call priced the tokens itself.
- The `run-eval` manifest records the answer prompt each strategy's answers were written with (`answer_prompt_style`:
  `concise` or `comprehensive`, `search.answer_prompt_style` resolved), and a comparison of runs that differ warns
  that its deltas measure the prompt as well as the strategies (`global` is comprehensive by default, so a default
  `global` against another strategy warns), as it does for runs that differ in whether they cite. A run saved before
  it was recorded is unknown, named in one warning; `--rescore` keeps the answering run's. Two `auto` runs are
  compared by their whole maps (the default map is already mixed, so two `auto` runs of different maps warn). No score
  changes ([Evaluation output](docs/reference/evaluation-output.md#run-manifest)). `iterative` answers with its own
  `answer_prompt_style` entry, not its base's as `search.citations.strategies` reads it; the setting's description now
  says so.
- Published on PyPI as `unified-kg-rag-on-aws`: `pip install unified-kg-rag-on-aws`, with extras as
  `pip install 'unified-kg-rag-on-aws[mcp]'` (or `uv add`), without a clone. The release workflow uploads each
  version tag's sdist and wheel through PyPI trusted publishing, after the GitHub release, which still attaches them
  with their checksums and attestation. A missing extra's message names this install too
  ([Getting started on AWS](docs/getting-started/aws.md#install)).

### Changed

- An incremental ingestion run (`providers.doc_status.enabled`) on OpenSearch warns when
  `indexing.opensearch.refresh_after_batch` is false: its removal finds what earlier runs stored by search, which sees
  a write only once its index refreshed (never with `refresh_interval: "-1"`), so it could miss what a run wrote.
- The console's question history records a question its page stopped as `stopped`, as its audit record does (it was
  `cancelled`), with the strategy the record names (it had none); the Dashboard counts rows of either word in its
  Cancelled figures.
- The console's look is an engineer's computation pad: pad green and pencil graphite (carbon and chalk in the dark
  theme) in place of the GitHub-like palette and its indigo accent, the highlighter as the one colour (matched
  evidence, the current page, the chosen option), and the answer and every dashboard figure boxed in a double rule.
  Text and figures are set in Atkinson Hyperlegible Next and Mono (SIL OFL 1.1, bundled), whose 0/O, 1/l/I and 5/S
  never look alike; Hangul, Japanese and Chinese keep their faces (Pretendard, Pretendard JP, the system's), and
  JetBrains Mono stays for the data face's Cyrillic only. Contrast stays at WCAG AA or above in both themes
  (`console/web/DESIGN.md`).

- The community-counter WARNING reads `Index namespace '<suffix>' is due for a rebuild: its communities are due for
  re-clustering: ...` (it began `Communities of '<suffix>' are due for re-clustering`), one rule with the other
  rebuild reasons. The console's job card offers "Rebuild the namespace" when the run's `rebuild_due` holds a reason
  for it, naming those reasons, not when a warning's text names `indexing.reset: true`: a warning hinting at the
  setting for another cause no longer offers it, the run's community drift offers it as it recommends it
  (`indexing.community_compaction.on_drift_recommendation`), and the job record's `warnings.reset_advised` is gone.
- `search.auto_routable_strategies` accepts `ppr` and `tree`, loading with a WARNING that cites the measurement they
  were left out of the default on (`ppr`: within the noise of `local` at 2.4 times less cost, weaker on long chains;
  `tree`: +8 points of `answer_contains` over `naive`, below `mix` and `local`). It refused them, which made routing to
  them a code change rather than the operator's call.
- `Ctrl-C` while `run-rag --interactive` answers stops that question and returns to the prompt; it ended the session
  with exit code 130. `Ctrl-C` at the prompt, or a second one while the question stops, ends the session as before.
- Dependencies: pypdf 7.1.1, langchain-core 1.8.4, langchain-aws 1.10.0, langchain-openai 1.8.5, pydantic 2.14.4,
  fastapi 0.165.0, ragas 0.4.4, rich 15, boto3 1.44 (also in the CDK lock), aws-cdk-lib 2.278, the `ollama/ollama`
  0.40.17 image in `docker/compose.local.yaml`. The package admits rich 15 (`rich>=14.3.3,<16`; it capped it below 15
  for Instructor, which the `eval` extra pulls in through ragas and whose 1.18 admits rich 15): 15.0 drops Python 3.8
  and changes nothing the CLIs print. The `eval` extra requires ragas 0.4.4 (it allowed 0.4.3) and no longer caps
  langchain-community below 0.4 (locked at 0.4.2, dropping dataclasses-json, marshmallow and typing-inspect): ragas
  0.4.4 imports its Vertex AI chat model only when installed; 0.4.3 imported it from a module community 0.4 removed.
  With botocore 1.44, whose default retry mode is `standard`, the clients the package leaves at botocore's defaults
  (the Bedrock control plane client that resolves inference profiles, and STS: the role check of
  `aws.bedrock.assumed_role_arn` and credential refresh) make 3 attempts, not 5. Every client in standard or adaptive
  mode now also retries an unmodeled HTTP 429 as throttling. The Bedrock runtime, guardrail, DynamoDB and S3 clients set
  their own attempts (S3: 5 requests, see below). The IaC's Nori package handlers run on Python 3.15, the newest Python
  Lambda runtime aws-cdk-lib 2.278 knows (cdk-nag AwsSolutions-L1). aws-cdk-lib 2.277 adds nodejs26.x but keeps the
  functions it creates itself (the AwsCustomResource singleton, a custom-resource provider's `framework-*` functions) on
  nodejs24.x, and the stack leaves their runtime to aws-cdk-lib (the one override, the experimental
  `CustomResourceConfig`, reaches the singleton only and would move a deployed runtime untested), so L1 failed the
  synth on them: L1 is suppressed on those functions only, whatever their runtime ("aws-cdk-lib's default runtime"),
  and the stack's own handlers keep it. pypdf
  and langchain-core versions are part of the parser fingerprint, so the first ingestion after upgrading parses every
  file again once. pypdf 7 gives the same page text, labels and offsets as 6.21.4 on the repo's PDF fixtures, but
  separates words a line shifts between baselines (`AlphaBeta Gamma` for `AlphaBetaGamma`): such a document's text
  changes, so that first run also extracts and indexes it again once (model calls). pypdf 7.1 also no longer reads a
  positive (kerning) offset in a `TJ` array as a word gap, and counts character spacing (`Tc`) in one: a PDF set that
  way reads `AlphaBeta` where 7.0 read `Alpha Beta`, and is extracted and indexed again once too.
- Graph extraction builds each unit's record as its call completes, while the other calls are in flight, not all
  after the last call (500 units: 9 s after the last call to 0.01 s), and `entity_key` is cached (bounded LRU; record
  building takes 25-33% less CPU). Outputs are unchanged.
- Every final `--output-format json` document has the run's `status` and `exit_code` (`completed` and `0` for a
  success): `run-rag` said `success`, `run-ingestion` `status`, and a successful `run-eval` neither. Additive: no key
  was removed.
- `tenacity` is no longer a dependency of the package (langchain-core still installs it): a batch item retries through
  the package's one retry loop and schedule, with the same attempts, waits, budget, stops and log line.
- Every S3 client (the stage-cache sync, `run-eval`'s `s3://` paths, schema and seed sources) connects within 10 s
  (from botocore's 60 s) and retries under botocore's standard mode with 5 requests in all (the legacy mode's count):
  a stalled endpoint fails an attempt in seconds, and throttling (`SlowDown`) backs off with jitter.
- The lists of names and errors in log lines and messages (ingestion, incremental indexing, seed graphs, ontologies,
  saved evaluation runs, model output) all read `a, b and N more`: the first 10 names or 3 errors. They ended in `...`
  or in nothing, and showed 2 to 10 items.
- One layout and one node cap for a drawn graph: `run-visualization`'s interactive page lays out each connected
  component on its own, packed in rows largest first, as the console's Graph page did, and the Graph page draws
  `graph.visualization.interactive.max_nodes` nodes (it drew 600 whatever that said). Its default is 600 (from 2000):
  laying out 600 nodes takes about 1.4 s, 2000 about 15 s, on a sparse graph (2.1-2.9 s on a dense one). Set it to
  2000 for the former interactive page.
- A full build on a vector store that cannot page its items (`StoreInspection.scan_items` left at its default, as a
  custom backend may) skips the visualization export with one WARNING saying why, as the `summary_tree` stage skips its
  tree; it logged `Visualization data export failed: [configuration] ...` on every build. The store conformance suites
  also run on a custom backend that `UKR_TEST_BACKEND` names, without editing the test fixtures ([extend
  guide](docs/guides/extend.md#custom-backends-run-without-aws)): a test skips only on a method it reads that the
  backend leaves at its port's "cannot" default, naming the method (a default that derives its answer, as
  `holds_any_item`'s from `read_schema_annotations`, runs it), and the summary-tree suite runs on it too. Every
  optional method of the extraction-record, build-record and inspection stores is read by a test, and a backend on
  the embedded engine that declares `INDEX_ADMIN` runs the index-settings tests as that engine does. A run on
  such a store whose `ExtractionRecordStore` is left at its default logs one WARNING at its first recovery note: the
  notes of a removal and a commit (`pending-strip`, `pending-commit`, `pending-writes`, `stripped-summaries`,
  `outdated-reports`, `removed-records`) live in that store, so a run stopped mid-removal or mid-commit cannot resume
  them.
- `run-ingestion`'s sample-entities table and `run-rag`'s source snippets mark a cut text with "…", as the console
  does, not "..."; every CLI and console cut goes through one helper.
- The prompt-cache marker of a system prompt (Converse's `cachePoint` block or InvokeModel's `cache_control` key) is
  chosen by the language-model factory's optional `prompt_cache_marker(llm)` hook, not by the provider-neutral chain
  builder, which imported langchain-aws to tell the two Bedrock clients apart. Bedrock prompts are marked as before;
  see Upgrading for a custom factory.
- `run-visualization` without `--output-directory` writes to `visualization_outputs/<namespace>` (the namespace the
  data names, else `--namespace`'s) instead of `visualization_outputs/`, where a second namespace's render replaced
  the first's pages with no warning. A renderer also removes the pages it does not draw this time (the hierarchy and
  community-size pages of data without communities), which an earlier render had left beside the new ones.
- Docs: the CDK stack's Korean analyzer (`opensearch_korean_analyzer`, `cjk_script_split` or `nori`) applies only to
  a corpus whose `processing.translation.source_language` is `ko`; the stack sets no source language, so a Korean
  corpus under the image defaults (`en`) is analyzed `english`. The deployment guide and the runbook say so and how
  to set it ([Korean with Nori](docs/operations.md#korean-with-nori)).
- Docs: an MCP server behind an Application Load Balancer is stopped by the target group's deregistration delay, not
  by the server's 60 s grace: ECS sends `SIGTERM` only after the delay, and the ALB closes the calls still open
  (`502`, recorded as a client that left). Set the delay at or above `search.query_timeout_seconds`
  ([MCP server](docs/guides/mcp.md#http-and-remote-deployment)).

### Deprecated
Each name below warns and still works, and is removed in 0.5.0
([deprecation policy](CONTRIBUTING.md#deprecating-a-public-name)).

- The namespace's old names warn and still work: `--suffix`, `RAGInput.suffix`,
  `processing.document_parsing.index_value` (file key, `UKR__` variable and Python attribute),
  `run-eval --arm ...,suffix=`, the `suffix=` keyword of `describe_namespace` and `export_graph`, and the console's
  `index_value` and `suffix` (a `DeprecationWarning`, a WARNING for the config key, a stderr line for a flag). Each
  maps to `namespace` in one place (`domain/models/namespace.py`), and an old and a new name given different values
  are refused. `RAGInput.suffix` maps when a `RAGInput` is built or validated (`RAGInput(suffix=...)`,
  `model_validate`) and when the attribute is read or set, not through `model_copy(update={"suffix": ...})`, which
  pydantic does not validate: the copy keeps its `namespace` and no warning is given (update `namespace`).
  `model_dump()` and the JSON schema hold `namespace` only.
- `GraphRAGChain.ainvoke(on_answer_chunk=...)` warns (`DeprecationWarning`): read the `AnswerChunk` events of
  `aquery_events()`. Until it is removed it is one more reader of those events, so it now also streams an answer read
  for `[NO_ANSWER]` (`search.abstention`), the token held back and stripped.
- `RAGInput.enable_thinking` warns (`DeprecationWarning`): set `RAGInput.effort`. Until it is removed it turns the
  answer model's reasoning on at its tier's effort, as before.
- The flat `retry` keys (`retry.max_attempts`, `retry.base_delay_seconds`, `retry.max_delay_seconds`,
  `retry.max_total_seconds`, `retry.model_server_max_attempts`, `retry.graph_store_max_attempts`,
  `retry.query_store_max_attempts`) load, from a file or a `UKR__`
  variable, into every profile each one governed in 0.3.0 (`max_attempts` into `retry.model` and
  `retry.ingestion_item`, `base_delay_seconds` into `model`, `model_server` and `graph_store`, ...), with a WARNING
  naming them; one set beside a profile key to another value (a file key or a `UKR__` variable) fails the load,
  naming both (values compared as loaded: `3` and `03` agree). `DEPRECATED_KEYS` maps a key to one replacement or
  several.
- `evaluation.prices` (a file key or a `UKR__` variable) loads into its replacement, with a WARNING naming it; the
  Python attribute is gone (*Breaking changes*).
- `unified_kg_rag.TransientRetryConfig` warns (`DeprecationWarning`, at the importing line): it is `RetryPolicy`, its
  new name, and is no longer in `__all__` (`unified_kg_rag.domain.models.config.TransientRetryConfig`, an internal
  path, is gone). A warning the package emits for a deprecated API now names the caller's line under
  `from unified_kg_rag import ...` too (it named a frame of the import machinery).
- The package's deprecation warnings, log lines and CLI stderr lines name the release that removes the name
  (`... is deprecated (removed in 0.5.0): ...`).

### Fixed
Bugs present in 0.3.0.

- Closing a chain (or the garbage collector releasing a dropped one) whose retrievers are bound to an event loop that
  ends before it runs their close now closes them synchronously instead of leaving them open and waiting 30 s; that
  wait also held up the release of every chain dropped after it.
- The console's Dashboard no longer shows "Loading..." under the error of a failed read.
- The console's Ask page: an opened source keeps a line break that stands between two highlighted phrases (it read
  "Kestrel DepotKestrel Depot will add...").
- The console's Dashboard: the day labels under "Questions per day" and "Median time per day" no longer overlap
  ("11-2111-22") when adjacent days have bars; they thin out, counted back from the latest day.
- The console's Graph page: an entity's relationship types (`RELATED_TO`, `DELIVERS_TO`) no longer shrink to one or
  two letters per line beside a long description in the Entity panel.
- The guardrail's client made 4 requests per screening call, not 3: it set botocore's `max_attempts`, which counts
  retries only, where every other client of the package sets `total_max_attempts`. A stalled guardrail held a query for
  up to about 160 s (10 s connect + 30 s read per request); it is now about 120 s.
- Equal scores ranked in OpenSearch's index order, so a cut through a tie kept other results after a rebuild (an
  incremental index and a clean full build of the same corpus answered 3 to 9 of 36 questions differently on the
  containers, 1 on the embedded stores) and other results than the embedded engine, which ranks a tie by id. A search
  scored by relevance now sorts by score, then id, on OpenSearch, and the hybrid fusion (`combine_min_max`) ranks equal
  scores by id instead of by the order the hits came in. The sort is sent without `track_scores`: its hits carry
  their score anyway, and tracking it turned off Lucene's early termination, so a common-term search on a
  1M-document index took 5-14 times as long (p50 26-70 ms against 5 ms, single-shard OpenSearch 2.19.7).
- `top_k` did not bound what a search returns: `kg_search` with `top_k` 1 returned 49 records for `mix`, `hybrid` and
  `iterative`, 17 for `ppr` and 12 for `naive` (a strategy's own pools: LightRAG's per-type floors, iterative's
  rounds), so `mcp.max_top_k` bounded nothing. `GraphRAGChain.asearch` (`kg_search`, `run-rag --mode search`) cuts its
  results to `top_k` (times `retrieval_multiplier`), each kind of result keeping its share of the strategy's results
  and its own best-ranked records: one cut by score across kinds compares a reranked chunk's score (0-1) with a graph
  record's fusion score (about 0.016), and kept chunks only for every graph strategy. Kinds the reranker scored
  together compete by score (`tree`'s summaries and passages, RAPTOR's collapsed tree: cut per kind, `tree` at
  `top_k` 3 returned passages in place of the summaries ranked first), and the shares are Huntington-Hill's, compared in
  exact integers: every kind with records gets one once `top_k` reaches the number of kinds (the graph records survive
  beside the chunks that outnumber them: `top_k` 2 returns a chunk and a relationship), and a larger `top_k` never
  drops a record a smaller one returned. `mcp.max_response_chars` trims
  `kg_search` the same way, to the largest such cut that fits: it trimmed the tail, so with `mcp.max_top_k` raised to
  60 and long chunks the graph records were dropped again. An answer's context keeps the
  strategy's pools, and `kg_answer`'s `top_k` schema says so.
- The Graph page's layout, and `run-visualization`'s, moved from one process to the next: a component's nodes were laid
  out in a set's order, which follows the process's hash seed. They are laid out in the graph's own order.
- Entity and community writes to Neptune or a Gremlin Server closed a batch at `indexing.neptune.batch_size` items
  only, so hubs cited by hundreds of text units made one request of tens of thousands of steps. A Gremlin Server at
  its default thread stack answered `StackOverflowError`, retried 4 times, then wrote each item alone (300 documents:
  entities 22.0 s to 7.5 s, communities 17.2 s to 2.9 s). A batch now also closes at a step budget (Added); a
  request refused for its size is permanent and split in two instead of retried; `docker/compose.local.yaml` gives
  the server a 16 MiB stack (`-Xss16m`).
- The query translation was outside the extraction cache: every repeated question, run-eval arm and console retry of
  a non-English question paid a translator call, and paired arms could search different translations. It is now
  cached and shared in flight like the entities and keywords (`search.query_extraction_cache_size`), keyed also by
  the model's effort and `model_overrides`.
- Korean text on a CDK deployment was analyzed with OpenSearch's `cjk`, which keeps Latin letters or digits joined to
  the Hangul after them ("AWS를" is the token `aws를`): a lexical query for "S3", or for "AWS" beside a Korean word,
  found no Korean document writing a particle after the term (matched exactly, 9 of 10 Latin terms of a synthetic
  Korean corpus found none; fuzziness reached a Latin-only query of 3 letters or more). The stacks map `ko` to
  `cjk_script_split`, `cjk` with a Hangul run split from the Latin letters, digits and other characters next to it,
  which the indexer defines in each index from built-in components (no plugin;
  `adapters/storage/opensearch_analysis.py`) and tokenizes as the embedded engine and `nori` do (every term found).
  Its split reads halfwidth Katakana (U+FF65-FF9F) as Kana, as the embedded engine, which folds width first, does
  (`ｶﾀｶﾅ한글` keeps the `ナ한` bigram). Japanese and Chinese were not affected.
- A base-level community report that failed for an error of its own (cut off at the output limit, output that does
  not parse) recorded its documents `FAILED` uncounted, so every incremental run processed them again and, at
  temperature 0, failed the same way. It now counts toward `indexing.max_document_failures`, as an extraction's own
  error does (an outage still counts for none).
- Community detection failed a small run on the chance count of a few reports: its gate compared the share of reports
  without one to `indexing.max_failure_rate`, so a 5-document delta failed with 4 of 11 reports cut off (36%). The
  gate now reads the rate as the tolerated chance per report, a design choice no run has measured (the delta and its
  full build, which passed with 6 of 59, do not show one chance: Fisher's exact test gives p = 0.044), and fails when
  more reports failed than it explains (a one-sided binomial test at 5%), counting the reports asked of the model this
  run (a report that took its stored answer is no trial, so new reports that all fail cannot hide behind reused ones):
  4 of 11 passes at 0.2, 6 of 11 fails, and many reports fail close to the rate itself. Write failures keep the share
  gate.
- A community report written partly from a deleted or edited document was kept for the other documents' text units
  and served as it was: local, global and DRIFT answers could state the removed text, cited to the remaining
  documents, and once the run ended nothing said so (`rebuild_due_reasons` 0: the WARNING and the drift metric were
  the only trace). The incremental run now writes such a report again from its community's remaining members, by the
  summary tree's rule (a parent's too; a community without a member left loses its report), as a full build's
  detector reads them, one model call each in the indexing stage's usage and the run's budget (none when the input
  is unchanged: the answer is kept in the extraction store). One it cannot write again, and a parent that rolls up a
  child whose report failed in the same run (written without it, it would never be asked again), stays
  flagged `outdated` in the stores (a query reads it in the report's source metadata, and on a global key point drawn
  from it), listed in the build record (`outdated_reports`) and named by every reader of the record as an
  `outdated_reports` rebuild reason (remedy `next_run`; the console words it apart from re-clustering) whatever
  `on_drift_recommendation` says, until a later run writes it. A parent whose community lists a child stored without
  a report (one a removal deleted, a seed-only one, one whose report failed) is written again too, from its members
  read down the stored hierarchy, a child without a report through its graph vertex
  (`GraphIndexer.read_community_children`), as a full build packs it; a deleted child is no longer listed. On a graph
  backend that cannot read community vertices (`read_communities` and `read_community_children` at the port's
  defaults) such a parent stays until
  `indexing.reset: true`: the build record lists it in `reset_only_reports`, its rebuild reason says remedy `reset`,
  and its run's WARNING names that remedy alone. A note in
  the extraction store lists the flagged
  reports until the build record does: a run killed after the removal deleted the documents' registry records, before
  its refresh, left them flagged and listed nowhere, and the next run now writes them again (a run that writes no
  report again, after a write failure the run tolerates or under a profile without reports, lists them in its build
  record and keeps the note, with the members the refresh reads, for the run that does). A flagged report's text
  units, documents and path filters no longer name what was removed, so a filter on a deleted file stops matching it.
- A run killed after its removal and before its commit left the removed text units' extraction records in the
  extraction store for good (the removal held their keys in memory only); a note now lists them, and the next commit
  deletes those no stored text unit names, as the killed run's would have.
- A streamed answer whose caller was cancelled mid-answer (a console client that disconnects, a cancelled task, an
  `asyncio.timeout` around `astream`) was cancelled wherever it was. Cancelled while the model's stream waited for a
  chunk, LangChain left the response open, holding a model client connection: on an Ollama or OpenAI-compatible server
  the pool of 100 filled and the console stopped answering, the loop logging `aclose(): asynchronous generator is
  already running`. A reader that stops or is cancelled cancels the query at once, as its deadline does, and the query
  now closes every model response it opened (see the deadline entry below); no model request is sent after the stop
  (the Bedrock, OpenAI and Ollama clients' own resends included, and one whose connect lost the cancellation, on any
  Python; an attempt sent before it still counted in `sent_requests` and seen by botocore's adaptive rate limiter, and
  the retry quota botocore took for a resend it prevents given back), and the query records its latency and usage as
  a stream closed early (no failure, whatever it raised past the stop) instead of nothing. A stop ends only its
  reader's query: a call concurrent queries share (a query embedding) goes on for the others and stops once each of
  their readers stopped.
- A query embedding concurrent queries shared ran under the first query's retry deadline and counted in its usage
  alone: a query with a shorter deadline (its `limits.deadline_seconds`, or the same timeout started earlier) gave up
  the embedding at its deadline while the model was throttled or unavailable, failing a query with a longer one that
  waited for it (`EmbeddingModelError`), and the requests sent after the first query ended were in no query's usage.
  No retry of a shared call starts past the latest deadline of the queries still waiting for it, its requests count
  once, in the earliest of them still waiting (`sent_requests`, `throttled_requests`), and it takes no other per-query
  state from the first query; a query that shares no call counts as before.
- A query cut off by its deadline (`search.query_timeout_seconds`, `limits.deadline_seconds`) or by its answer
  stream's first-chunk window (`search.model_timeout_seconds`) could leave the answer model's response open. A cut
  that landed while a chunk was on its way up from the model's read left LangChain's and the model client's stream
  generators suspended, which close nothing until garbage collection: the response held a connection of the Ollama or
  OpenAI-compatible client's pool (1-2 of 96 queries that missed a 3 s window under load), and a Bedrock stream's
  worker thread read on until its read timeout. The query now closes every model response it opened when it ends,
  however it ends: its answer's, streamed or not (Ollama streams under `ainvoke` too), and its other calls' (a
  translation, an extraction); a Bedrock stream's socket is shut down first, ending a blocked read, and its worker
  thread sends no request after the query ended. Work the query keeps running past its end (`auto`'s speculative
  extraction its route did not read) closes its own responses and is no longer its reader's, so it still fills the
  extraction cache. A cut whose cancellation a library under the query lost (anyio's `connect_tcp` on any Python,
  langchain-openai's chunk read on 3.11) let the query run on to the model's read timeout (30 s; about 1 in 200 cuts
  under load). A limit now ends the query as a reader's stop does: no model request, resend, retry wait, answer chunk
  or event goes past it, a query sharing a call leaves it to the others, and the query fails with `QueryTimeoutError`
  at the limit, also when a model connect timed out with it (it read as `ModelUnreachableError` before).
- `Ctrl-C` while a sync `stream()` or `query_events()` waited for the answer's next chunk raised `RuntimeError:
  aclose(): asynchronous generator is already running` and left the query running on the chain's loop; it raises
  `KeyboardInterrupt` at once and cancels the query, as closing the stream does. That includes an interrupt that
  lands before the chain's loop starts the wait (Python 3.13's asyncio then cancels the wait before it runs, so it
  never reached the stream, and the query kept running), one that lands as the step returns its chunk, or a second
  one while the first is handled. `Ctrl-C` while such a stream closes (a `break`) closes it all the same, and one
  while a sync `invoke()` or `search()` waits for a query the loop has not started no longer prints
  `RuntimeWarning: coroutine ... was never awaited`. Nor does a sync call made from the chain's own event loop, which
  is refused with `RuntimeError`.
- An MCP client that disconnected from the streamable-HTTP server mid-call left its call running to the end, holding
  one of the `mcp.max_concurrent_calls` slots (128 callers that left after 0.3 s kept the next call waiting 8 s);
  the disconnect now cancels the call and frees its slot, logged as cancelled, not failed, and its span marked
  `kg_rag.cancelled` without the error status (a failure of the call still reaches a host application as raised,
  not in an `ExceptionGroup`; a `CancelledError` the call raised while its task was not cancelled is a failure). The
  chain records a cancelled `ainvoke` as a stopped query, as it records a console reader's stop: its query metrics
  and its audit record, its usage up to there; one cancelled after its deadline passed, at the server's backstop, is
  one timed-out query, not two. A `kg_search` or `kg_answer` call that ends waiting for a call slot, before the chain
  took it, is recorded once by the server through the chain's record path (`GraphRAGChain.record_unrun_query`, which
  takes `None` for a caller that left and `search=True`), with what the call asked and its caller: `stopped` when its
  client left, a timeout otherwise (a client that left there got no record, a `kg_search` timeout none, and a
  `kg_answer` timeout one without its `user_id`, `top_k` and `filter_keys`). A stopped query names the strategy it was
  routed to, else the explicit one it asked for, in its audit record and span as in its metrics (an `ainvoke` stopped
  after its route recorded `strategy: null`).
- The logging setup digested uvicorn's start line (`Uvicorn running on len=4 sha=...`): the line keeps the address
  the server listens on, and a record that matches it keeps no traceback, only the text and numbers it formats.
- The console's Settings page read a field a `UKR__` variable of the console sets as its default, and passed an edit
  of it that had no effect (the variable wins over the file): the field names the variable (`AWS_PROFILE` and
  `AWS_REGION` as filling it while the file leaves it unset), and a review lists such changes (removing a key
  `AWS_PROFILE` or `AWS_REGION` then fills as taking effect, the variable's value in force).
- The console's Dashboard gave its Declined and Refused tiles one word in Japanese, Spanish and French. A question
  cancelled (its page closed or stopped it) or failed was recorded with no usage or cost, though its model calls were
  spent, and a strategy's tokens per question divided by the cancelled ones (58 for about 700 per answer): it records
  what it spent, the per-question figures read the questions served (none for a row of cancelled questions only),
  and a Cancelled tile and column count them apart.
- Saving from the console's Fields form rewrote the whole config file in alphabetical key order, so the review's diff
  changed every line; it keeps the file's order (comments are still dropped, as the review says).
- A local reasoning model's streamed answer (`astream`, the console's Ask page) failed with `QueryTimeoutError` after
  `search.model_timeout_seconds` while the model was still reasoning, though `ainvoke` answered: the reasoning
  stripper held every reasoning chunk (inline `<think>`, and Ollama's native thinking, whose chunks have no text)
  until the answer began, so the first-chunk window timed the whole reasoning. The chunks pass on emptied as they
  come, so the window ends on the model's first chunk; the answer text is the same. A stream is still retried on a
  transient error (a connection dropped while the model reasons, a stall after an empty chunk) until answer text
  reaches the caller, past the window too: the window's retry bound ends with it.
- A Bedrock stream (`astream`, the console) that failed after its response started was never retried, though
  `ainvoke` was: a stream's error event is coded in camelCase (`throttlingException`), and urllib3's errors of a
  dropped or stalled stream reach the caller as they are, so neither read as transient. langchain-aws's
  `ConnectionError` for a stream cut before its last event even failed as an unreachable server: a bare
  `ConnectionError` now counts as one only when raised from a connect failure (as the Ollama client's is). They are
  retried now, with `ModelStreamErrorException` ("retry your request") and botocore's `ChecksumMismatch` (an event
  frame corrupted in transit), until answer text reaches the caller; validation and access errors still fail at once.
- An OpenAI-compatible stream that failed after its response started was not retried (its client retries only until
  then); it is retried as a Bedrock stream is.
- A model's read timeout failed as "an unexpected error"; it is named as one, with `search.model_timeout_seconds`.
  The OpenAI client's connect timeout (the same `APITimeoutError`) is an unreachable server, as Ollama's is.
- A call that failed once its response had started (a stream, or an Ollama `invoke`, whose client streams inside the
  call) counted as a failed call at 0 tokens; it keeps its estimated input tokens, and the output it streamed
  estimated (an estimated call, not a failed one), so a stream retry's spent attempts count in the usage. One whose
  response never started is still a failed call at 0 tokens.
- Once the retries ran out, urllib3's `ProtocolError` and botocore's `ChecksumMismatch` reached the caller raw; they
  are a `LanguageModelError`, and an httpx `PoolTimeout` is named a wait for a free connection of the client's pool,
  not a server that sent nothing within its read timeout.
- A context could read past its token budget: a section type whose next section fell below the truncation floor
  kept its unused share while that share was also handed to the other types (a 244-token budget built 262). A round
  that seats past the budget so now lends its spare once, the room the types held unseated pooled in it, and what no
  part of it seats, with the header room of the types left unseated, is offered to each type in turn by share; any
  other context is the one 0.3.0 built.
- The console's Ask page showed the raw key `ask.abstention.no_reports` for a `global` question on a namespace without
  community reports.
- The console's hovered primary button in the dark theme fell to 4.3:1 contrast; it keeps 4.7:1.
- A `GraphRAGChain` dropped without `close()` could hang another chain's query for up to 90 s: the garbage collector
  ran the dropped chain's finalizer wherever it triggered (once inside another chain's executor submit, under the
  executors' global lock), and the finalizer waited there for its own loop, whose closes needed that lock. The
  finalizer puts the release on a queue a daemon worker, started with the first chain, drains, and returns at once:
  it starts no thread either, whose start could hang on Python 3.11 and 3.12 under threading's shutdown lock.
- A JSON answer whose repair (`models.roles.fixing`) failed with a transient error re-ran the query's model call that
  had answered (the transient retry wraps the parser too), paying for it again: a repair that fails leaves the
  answer unrepaired, logged with the fixer's error by type.
- A query the input guardrail blocked was counted in the query metrics under `Strategy=invalid` (its output's
  strategy is `blocked`): it is counted under the strategy it asked for.
- A streamed answer (`astream`, `ainvoke(on_answer_chunk=...)`, the console) counted its model call twice in
  `metadata["usage"]`, one of them an estimate: LangChain starts the call in a task that ends before the stream
  does, and the usage callback let go of a call when its task ended. It lets go only of a cancelled task's call.
- An OpenSearch bulk write whose last retry round fails whole names the error by its type and status
  (`TransportError rejected, HTTP 429`), as each earlier round's warning does, in its ERROR line and the store error
  the indexing stage shows: the server's reason, which may quote a rejected document, is logged at DEBUG.
- A vector-store write whose embeddings failed records the embedding model's error after `Failed to prepare N
  documents`, by the same log-safe rule as every write error, so the indexing stage's "First error" names the cause,
  not only a count.
- A saved result (an evaluation report, a failed metric's reason) names an error whose whole message is the package's
  own by its type and the error it was raised from (`LanguageModelError from ConnectionRefusedError [Errno 111]
  Connection refused`) when that message does not name it; it named the type alone.
- Name matching with `processing.resolution_method: minhash` (the default; claim subjects and objects always, entities
  with fuzzy resolution on) missed most pairs near `processing.similarity_threshold`: datasketch's LSH split (8 bands
  of 16 rows at 0.85) proposed a pair at the threshold 46% of the time, so a typo of a name never matched, and the
  MinHash estimate, off by a few hundredths, decided the rest. The index now proposes 99% of the pairs at the
  threshold (16 bands of 8 rows) and their exact 3-gram Jaccard similarity decides. Below a threshold of about 0.8
  it proposes fewer, at most 5% of the pairs at half the threshold, which bounds its comparisons (63% at 0.6, where
  datasketch's split proposed 40%), and never fewer than datasketch's split. A threshold of about 0.985 or more, which
  the keys accept, raised `ValueError` (datasketch's split had fewer than the two bands its index takes); the
  search's split stands there.
- `processing.deduplicate` dropped template documents: two contracts of one form, with other amounts, dates and ids
  in a long shared text, read as copies at its fixed 0.9 3-gram similarity, and one went unindexed without a word.
  A near-duplicate now also holds the same numbers in the same order (digits of any script and the language
  profiles' Han numerals, the financial forms `壹拾万` and `金壱萬` included), so a number written so that differs keeps
  both (an edit of a word holding a numeral, `一起`, keeps both too); a document is dropped only as a copy of one that
  is kept (not of another dropped copy), and a WARNING names the dropped documents (the first 20) and the ones they
  copy. It also missed most copies
  near its threshold: datasketch's LSH split (5 bands of 25 rows at 0.9) proposed a pair at 0.90-0.92 a third of the
  time and the MinHash estimate decided, so 0.9 read as about 0.97. The index now takes name matching's layout (12
  bands of 10 rows at 0.9: 99% of the pairs at the threshold) and the pair's exact 3-gram similarity decides, each
  shingle set freed once no pair needs it (a dropped copy's when it is dropped).
- `insert_documents` with `processing.deduplicate` kept a document's replaced text: a batch that updated a stored
  document to a copy of another dropped the new text as a copy and kept the old one indexed (its record, text units
  and graph), as a document the call did not name; a corpus run deletes it. A copy dropped from a call's documents is
  now deleted when the registry holds it, asked about under `indexing.max_deletion_share` as in a corpus run, and the
  loading stage's metrics name the dropped copies (`deduplicated`, `documents_deduplicated`). A new copy gets no
  record, so `delete_documents` refuses its id as one the index does not hold, and stays out when its original later
  changes (insert it again). The question says the copies are in the batch and names Python's answer too
  (`DataIngestionPipeline(confirm_deletions=...)`).
- `insert_documents` left a stored document it was not sent `FAILED` without naming it: when a batch merges into an
  entity that document states too and the entity or relationship write fails with no note for the next run, a corpus
  run retries it but a call keeps it. The WARNING now names those documents (the first 10) and says to insert them
  again.
- `insert_documents` and `delete_documents` took an absolute directory given as `source_scope` as spelled, where a
  corpus run keys its records by its resolved directory: a path through a symlink opened a second scope and indexed
  the corpus's documents again. Both now use the registry's spelling of the scope: as given, with other trailing or
  doubled slashes, else, for a directory of this host, the stored scope naming it through a symlink. A corpus run, or
  a run of changes keyed by the scope as given, warns when another stored scope names the same directory (a document
  under both is stored twice), and `DocumentNotFoundError` names the other spelling a missing id is under.
- `processing.deduplicate` on an incremental run looked the copies up under the source scope as given, while the
  diff keys the run by the spelling the registry holds (a configured scope that gained a trailing slash, or an
  `insert_documents` scope through a symlink): no copy read as indexed or `FAILED`, so input order chose, and an
  indexed document sent unchanged beside a new copy of it was deleted and the copy extracted and indexed instead.
  The run now resolves the stored spelling once and keys deduplication's choice and the diff by it, so the indexed
  copy is kept (a `FAILED` one still gives way); the parsing stage looks up the files to skip under it too, where
  such a scope parsed every file again. A corpus run compares its scope as a string, deduplication on or off (it
  follows no symlink, as only a run of changes does), and the run reads the namespace's stored scopes at most once.
- A corpus of pre-parsed `Document` JSON (no parsing stage) stored each document's path as the JSON file's relative
  path, as for documents given from memory; it keeps the path the document records. A `summary_tree.scope: document`
  tree is one per document (by document id), so two documents recording one path are never summarized together.
- `answer_match` read Japanese sums in 兆 (10^12) wrong: `一兆二千億円` as 200,000,000,000 and `3兆円` as 3. 兆 is a
  multiplier of the Japanese and Chinese profiles, as 億 is, where it can close an amount (`新台币3兆元`, `3兆美元`);
  before another Han or Latin letter it is the Chinese prefix mega (the new `LanguageProfile.prefix_multipliers`), so
  `5兆瓦` and `2.4兆赫` read 5 and 2.4; in a Japanese answer, where 兆 is never mega, it multiplies there too (`3兆回`
  is 3×10^12). With no number before it, 兆 is a letter of a word and leads no number: `预兆三个` and `前兆三件` read
  3, not 10^12 + 3; before a currency counter too (`營收破兆元`, `数兆円` read none). It also reads sums in the
  financial numerals (`人民币壹拾万元`,
  `金壱萬円`, `叁佰圆整`), only as a well-formed number before 元, 圆 or 円: outside a sum they are letters of other
  words (`大陆人`, `古参社員`, `大陆元首`), and an ordinary amount after such a word keeps its reading (`人参二百円`
  is 200, `队伍五千元` 5000). A Chinese decimal that ends its number before 万 or 億 is read too, in an answer in any
  language as every Han numeral (`一点五万元` 15,000, not 50,000; `十点五万元` 105,000); `一点一万二千元` stays 12,000.
  The financial forms write no decimal point, so `收拾点五万元` holds no sum: it is 50,000. A long run of digits or
  numerals reads in time linear in its length.
- `answer_match` dropped or misread a Han numeral after a Chinese comma, which NFKC folds to `,`, as if it continued
  a digit group: `是的，五家供应商。` stated no number, `据报道，三千元。` 1000, and `没有，三家都未参与。` matched a gold
  of 0, and with a digit before the comma `价格为3，五千元。` read 1000 and `排名第3，五家公司并列。` no 5. Only a digit
  with a separator continues a number, and only with a digit after it (`1.5万`, `3,000万`).
- `answer_match` multiplied a decimal by 万, 億, 亿, 兆, 만 or 억 in binary floating point, so the reading missed the
  exact gold: `2.3亿元` read 229,999,999.99999997, and `1.1억원` and `4.1億円` scored 0 (a fifth of the one-place
  decimals before 億 or 억). The reading is exact decimal arithmetic.
- `answer_match` added a larger section multiplier after a smaller one instead of multiplying by it, so every
  万亿, 萬億, 万億 and 만억 amount was wrong: `两万亿元` read 100,020,000 and `1.5万亿元` 100,015,000. One larger than
  every section before it multiplies all of them, as in `mil millones` (`两万亿元` is 2×10¹², `1万亿5000亿元`
  1.5×10¹²); a smaller one adds, as before (`一亿二千万元` 120,000,000). Reading `not one` or `not a single` before a
  long run of spaces also took time quadratic in its length.
- A run stopped (a signal, Ctrl-C, its budget) after an ingestion item's answer failed to parse and before the item's
  next attempt kept that answer in the LLM response cache, so the resumed run replayed it and spent one of the item's
  attempts on it. A stop drops the answers of the item's failed attempts and keeps the one in flight.
- An ingestion LLM item whose output did not parse waited the backoff of a throttled call (up to 30 s, then 60 s,
  then 120 s) before it was asked again; it is asked again at once. Throttling, timeouts and transient errors keep
  the backoff (`retry.ingestion_item`).
- An `auto` query's speculative extraction left running past its query failed silently once its retries ran out; its
  failure is logged at WARNING (type and digest; the text at DEBUG).
- An Ollama model's capability check (`/api/show`) left its connection's socket unclosed; the client is closed.
- The console's Graph page drew the newest export of any namespace, so once a second namespace was ingested it, and an
  answer's "Show in the graph", opened another namespace's graph under the config's name. It opens the config
  namespace's current export (`/api/graphs` names it as `current.ref`), and "Show in the graph" the graph of the
  namespace the answer searched; the picker still lists the others.
- The console's filter box read its lines unlike `run-rag --filters`: a malformed line was dropped (the question ran
  unfiltered), a repeated key kept its last value and a number-like value was sent as a number (`attr_code: 007`
  matched no `"007"`). The page sends the text as typed (`filter_text`), the server reads it with the pair parser
  `run-rag --filters` uses (`filter_pairs`), and a malformed line or a repeated key refuses the question with the
  reason; the example is `attr_<key>: value`. `run-rag --filters` no longer keeps the space after a pair's `:` in its
  value (`attr_code: 007` matched nothing).
- The Graph page's Analysis tab cut off the last column of its schema conformance and evidence tables in the side
  panel (English and German, at 1440 and 1920 px): each table lists the parts as rows, entities and relationships as
  columns.
- The MCP server's instructions said the index holds the GraphRAG and LightRAG methodologies only; they name every
  methodology (HippoRAG 2 and RAPTOR too).
- With `aws.bedrock.assumed_role_arn` set and the caller already in an assumed role of the same name in another
  account (or partition), the role was not assumed and the Bedrock calls ran in the caller's account; the role is kept
  only when partition, account and name match.
- Bedrock's token-limit cut (`BedrockTokenCounter.truncate_to_token_limit`: embedding inputs, ragas contexts,
  summary-tree texts) could return text over the limit (15 of 300 mixed-script samples, by up to 202 tokens); it keeps
  the longest prefix that fits, by binary search as the local counter does.
- A gleaning call cut at the output cap (or unparseable) recorded its document FAILED and counted it toward
  `indexing.max_document_failures`, although the document's extraction was indexed: the 3B local baseline's registry
  held 35% of the corpus FAILED while 13% lacked an extraction. Gleaning is optional, as claims are: such a document is
  recorded FAILED once under an `error_info` that says it is indexed without that gleaning (not in
  `failed_documents`, counted for none), the next run extracts and gleans those units again, and failing so again it
  is recorded PROCESSED. Such a unit is indexed with its extraction (an earlier gleaning round's additions dropped)
  and the claims drawn from it, both stored as its ungleaned records, so a later deletion of a document sharing its
  entities derives them again (they kept the deleted text and file filter: the unit stored no record). A gleaning
  outage still fails the document, uncounted.
- `answer_contains` (the headline `answer_match` metric) read the whole answer, so a wrong first-line answer whose
  support quoted the context scored 1 (11 of 72 hits on the 3B local baseline's answers). It reads the answer's first
  line that is no heading, the one-sentence answer the answer prompt asks for; number and set golds read as before.
  The run manifest records it (`answer_scoring.answer_contains_reads: first_line`), and a run saved before it, read as
  `full`, is refused as a `--baseline-results` or rebuilt comparison against a run of now, the refusal naming
  `answer_contains` when only it differs and `run-eval --from-results <its results> --rescore`, which scores the saved
  answers again without answering them.
- `answer_match` with `evaluation.answer_span: extracted` scored a "yes"/"no" span for any question, so a span model
  that answered "yes" to "Who wrote it?" scored exact match and token F1 0 against "Tom Hood" (34 of 150 answers in
  the 3B local baseline). A yes/no span is the span only for a yes/no gold; otherwise the first line is scored and
  the fallback counted.
- The query entity prompt did not say what to answer for a query that names no entity, and a model's "none" was
  searched for as a focus entity. Local search now reads a focus that names no stored entity, no word of the query
  and does not hold its own top hit's whole name (a one-word placeholder such as "none" or "Empty", in any language;
  "New York City" for the stored "New York" is kept, "Beatles" for "The Beatles" or 京都 for 東京都 is not, as "none"
  for "None of the Above" is not) as no focus and searches by the query, and the prompt
  asks for an empty answer without naming a placeholder: a wording that named "none" made a 3B model answer "none"
  for 8 of 30 MuSiQue questions that do name entities.
- The embedded engine's `cjk` analyzer (the `ja` and `zh` default) did not fold width or drop stop words as
  OpenSearch's does: fullwidth "ＡＢＣ" and halfwidth "ｶﾀｶﾅ" did not match "abc" and "カタカナ". It follows OpenSearch 2.19's
  chain (checked with `_analyze`); queries see it at once (the engine analyzes stored text when it loads). A live
  field mapped `standard` no longer passes for `cjk`.
- An ingestion LLM call had a fixed 300 s wall-clock timeout whatever the client's: on a slow local server
  (`providers.llm.timeout_seconds` raised) long calls were abandoned and sent again while the server kept generating
  them. The call timeout is the factory's request timeout of ingestion calls (`providers.llm.timeout_seconds`;
  Bedrock's 330 s read timeout, from 300 s), an abandoned call sends no further request, and its item is retried only
  once it ended (`ModelCallStillRunningError` when it still runs a call timeout later).
- An index creation the search engine refused (a language analyzer whose plugin is not installed, say) said `..`
  between the engine's message and the hint when the message ended a sentence.
- An MCP `kg_answer` or `kg_search` whose client left once the chain took it (a cancelled call, not a stopped
  reader) named its strategy in its audit record and metrics but not on its `kg_rag.query` span: the span now names
  it by the same rule (the route, else an explicit request; none for a query cancelled past its deadline, a
  timeout). Telemetry reference: an `auto` query stopped before its route has audit `strategy: null` and a metric
  `Strategy` of `auto` (the requested one, as for a failed query), not `null`.
- The console's Settings page said a deprecated key is removed by "a later release"; every other surface names it
  (`removed in 0.5.0`). The settings view sends each deprecated key's `removed_in`, and the page names that release
  in all its languages.
- The console Graph page's "Show all relationships" left keyboard focus on the page once the list was whole (the
  button goes): focus moves to the first relationship it added.
- With the console's highlighter as its one accent, a warning and a chosen or seed marker shared a yellow (their
  washes a CIELAB difference of 2.8 apart under simulated tritanopia in the light theme, 5.9 in the dark one): a
  warning is now orange-brown with a warning sign, its wash at least 10 from the trace and error washes under normal
  vision and the three simulations in both themes, and a seed, running or pending badge is outlined in ink.
- On a custom vector store that keeps extraction records but leaves `find_documents` at its port's default (`None`:
  it cannot tell), a commit read "cannot tell" as "no text unit names these" and deleted every record the removed
  text units named, those a changed document's unchanged chunks still name too (extracted again on its next change).
  The records and their note are kept there now.
- A run killed after a deletion's strip noted the items it stripped (`stripped-summaries`) and before its commit
  deleted the note left the note for good when the resume had nothing to remove or index: its commit never read it.
  Every commit reads it now, delta or none, and deletes it once its writes succeed, as the unkilled run's does.
- A console job read `failed` before its error and question were set: its status was set, then its log's warnings
  were read (an await), and only then its error and integrity or deletions question. A poll in that window, which the
  job panel takes as the job's last (it stops polling there), showed no error and no confirm button until a reload,
  and a finished job's warnings as 0. Every await now runs first; the status, error, question and warnings change
  together.
- The console's `#n` links of a source's "Cited by" and "Stated in passages" were 13-20 px wide and 20 px high, under
  WCAG 2.2's 24 px target size: each is a 24 px target now.
- `run-mcp-server --help` said its `--log-level` logs are plain lines "with --output-format text", a flag it does not
  have: it names `logging.log_format` (structured JSON records by default), the format its logs take on stderr.
- A query its reader stopped ended its spans as errors, while its metrics and audit record count it as stopped: an
  MCP client that left a `kg_search` or `kg_answer` call left its `kg_rag.query` span `ERROR` (`CancelledError`), and
  the console's Stop or a closed page its `kg_rag.console.ask` root; the retrieval or model span in flight was `ERROR`
  on both. These spans now end with no error status, marked `kg_rag.stopped`: an MCP call runs its query as its
  reader, and the console sets its question's reader stop before it cancels it. A CLI's `Ctrl-C` or `SIGTERM` (a
  process stopping) and a timeout, an MCP client that leaves past the call's deadline included, keep `ERROR`
  ([telemetry reference](docs/reference/telemetry.md#spans-of-a-stopped-query)).
- Local search kept a focus whose top hit is a one-letter name in a script written without spaces and seeded that
  entity: 金 grounded 金正恩, 이 grounded 이순신, な the placeholder なし (10 of 16 shapes in a probe, none kept before
  #870), as a run of one letter starts every name that begins with it. Such a run now holds a focus only as a whole
  word of it; a run of two or more letters keeps the start rule (東京 for 東京都). A letter counts with its combining
  marks (Thai ก็, two code points, is one letter), and a Thai or Lao syllable with SARA AM (ดำ, น้ำ) is one letter, as
  a grapheme cluster groups it. A placeholder of several words one of which is a stored name ("N/A"
  with a stored "A", 정보 없음 with 정보, Thai ไม่มี with ไม่) is still kept, as the design page says.
- On a custom vector store that leaves `VectorIndexer.read_text_unit_attributes` at its port's default (`{}`), a
  removal and the report refresh wrote every kept or refreshed community report with no `document_ids` and no
  `filters`, so each attribute filter excluded it and its lineage was lost from the store. The default now reads as
  "cannot tell": a kept report's `text_unit_ids` are narrowed to the units left, its stored documents and filters are
  kept, and a stripped entity keeps its stored description, as before. On such a store the documents and filters of
  community reports, entities and relationships therefore stay as the last full build wrote them (a filter on a
  removed or renamed file keeps matching them, a report does not gain an added file) and the removed text units'
  extraction records are never collected (their keys are in those units' attributes); a WARNING names the store on
  every incremental run, one that changes nothing included. `docs/guides/extend.md` names the method.
- A sync `GraphRAGChain.close()` (or `OpenSearchClient.close()`) called from a coroutine left the OpenSearch async
  client's aiohttp session and every keep-alive socket open (7 of 7 after three searches inside `asyncio.run`), with
  "Unclosed client session" warnings: the awaited close it scheduled on the caller's loop was cancelled by
  `asyncio.run` before it ran. The connectors are now closed synchronously on that loop's thread (`await
  chain.aclose()` was not affected).
- An OpenSearch client whose event loop had closed (one `GraphRAGChain` used across several `asyncio.run` calls) was
  closed in name only: aiohttp's connector close returns early on a closed loop, so the chain's eviction of that
  loop's retrievers, and `close()` or `aclose()` after it, left every keep-alive socket open until the cyclic GC
  (14 of 14 after two runs of three searches, 6-7 more per run). The client now closes each pooled connection's
  socket itself (plain and TLS): 0 open after the close, none left for the GC. A pool or transport of a shape the
  release cannot read (another aiohttp or CPython) is left to the GC, and its connector, and every later one, is still
  closed: its session reads closed.
- MCP `kg_search` and `kg_answer`: `mcp.max_response_chars` measured each record before its `documents` were filled in
  (up to 20 file names a graph record), so with a raised `mcp.max_top_k` or a lower cap a response's records ran 1.5
  to 2.9 times the cap; and a kept chunk's `entities` could name entity records the cap had dropped. The records are
  now measured as returned, the chunks naming only the entity records kept.
- MCP `kg_search`: the response cap apportioned the seats of the search's cut again, so a trimmed response could
  differ by a seat between kinds from a search at the smaller `top_k` (trimmed to 10, a cut of 20 kept 6 chunks, 2
  entities, 1 relationship, 1 report; the search's own cut to 10 keeps 5, 2, 2, 1). The search carries its score
  groups' counts before its cut internally (never serialized, so not in `run-rag --mode search` output), and the cap
  apportions on them.
- A server stopped by a signal ended its in-flight queries as stopped readers: `Ctrl-C` or `SIGTERM` to
  `run-mcp-server` over stdio left a `kg_answer` or `kg_search` call's `kg_rag.query` span and the retrieval or model
  span in flight with no error status, marked `kg_rag.stopped`, as a client that left (and so would a console question
  its server's shutdown cancelled), while `run-rag`'s keep `ERROR`. A signal now marks the process stopping before it
  cancels anything, and a reader sets its stop only while the process is not stopping: such queries keep `ERROR`
  (`CancelledError`). A client's cancel, its disconnect or a closed stdin, and the console's Stop, stay a reader's
  stop. In `run-rag --interactive`, `Ctrl-C` on one question (the session goes on) ended its spans `ERROR`: it is now
  that question's reader stop, as the console's Stop (no error status, marked stopped); a `SIGTERM` stays `ERROR`. The
  [telemetry reference](docs/reference/telemetry.md#spans-of-a-stopped-query) has a table of every stop, and gives
  `kg_rag.mcp.tool`'s parent as the MCP SDK's `tools/call` span under a global tracer provider (it said root).
- A second `Ctrl-C` to `run-console` or `run-mcp-server --transport streamable-http` while it drains its requests did
  not cut them short on Python 3.12 and later (the image's): uvicorn's force exit then waits for every connection to
  close, so the queries answered and the server exited when they ended, though uvicorn logs "CTRL+C to force quit" and
  the telemetry reference says they end `ERROR`. The second `Ctrl-C` now cancels them, as `run-console`'s 60 s
  graceful-shutdown limit does: their queries end `ERROR` (`CancelledError`), recorded `stopped`, and the server exits
  at once.
- `run-mcp-server` over stdio, stopped by `SIGTERM` or `Ctrl-C` while its host kept stdin open (a `kill`, a
  supervisor), exited only at the stop's 100 s grace limit: the MCP SDK's stdin reader waits for its read in flight
  before a cancel ends it. Its calls had ended (`ERROR`, recorded `stopped`), but a batching span exporter flushes at
  the exit, so a platform's kill inside those 100 s lost their spans. The server now reads stdin itself, abandoning
  the read in flight on a stop, and exits at once (143 or 130), its spans flushed; stdin's end still exits 0.
- The console composer's "Search strategy" and "Options" toggles were 20 px high, under WCAG 2.2's 24 px target size
  (axe passed them only on their spacing): each is a 24 px target now.
- MCP `kg_neighbors` and `kg_get_entity` still measured their records against `mcp.max_response_chars` before their
  `documents` were filled in, and `kg_neighbors` left its start `entity` out of the budget, so a hub entity's
  neighbourhood ran 3.94 times the cap at the defaults (20 documents of 200-character file names a record). Both now
  resolve the documents first and cap the records as returned, through the same path as `kg_search`, the start entity
  counted (0.83 times the cap on the same hub).
- The MCP guide and the `mcp.max_response_chars` description said a trimmed `kg_search` response is the response of a
  search at a smaller `top_k`. It holds the records the search's own `top_k` cut would keep at that size, which differs
  for `local`, `ppr`, `simple` and `drift` (they size their candidate pools by `top_k`); the wording says that now.
- `answer_match` with citations on read a support line that opens with a citation marker as part of the answer's
  first line: stripping the markers took the line break before `[11]` with them, so a wrong answer ("Forest Acres")
  scored `answer_contains` 1 on the gold its support named ("Tucson"). The strip keeps line breaks now (the spaces
  before a marker on its line, full-width ones too, still go).
- `answer_contains` and the `first_line` span read no answer when the answer opened with a line of its own that
  carries none: a bold title (`**Parent Company of Apple Records**`, the comprehensive style `global` answers in by
  default), a label (`**Answer**`, `Answer:`), a preamble ending in a colon or a `---` rule each scored 0 on a correct
  answer. The first line is now the first line with a letter or digit that is no heading, read with the next one while
  it is a lead-in (wholly in emphasis, or ending in a colon); a lead-in is joined, not skipped, so an opening
  `**Yes.**` keeps its polarity. The run manifest records the rule (`answer_scoring.answer_contains_reads:
  first_line_v2`), and the refusal of a run that records `first_line` names `exact_match` and `token_f1` too when a
  first-line span scored them.
- `answer_match` with `evaluation.answer_span: extracted` scored a span the span model gave as none (`NO_ANSWER`) as
  exact match and token F1 0, uncounted, while a fallback is counted and warned about (24 of 75 spans on the 3B local
  baseline, 7 of them on an answer whose first line held the gold). The report marks it (`answer_span_empty`), the
  run summary counts it (`answer_span_statistics.empty`), and a comparison names each strategy with empty spans and
  warns when their rates differ, as it does for fallbacks.
- `visualization_data.json` kept one relationship per entity pair: an edge stands for every relationship of its pair,
  but the export dropped their list, so `run-visualization` and the console's Graph page showed only the smallest-id
  one (101 of 433 relationships on a 3B local index). An edge of two or more lists them again (`relationships`, each
  with only its id, ends, type, description, weight, text units, source kinds and schema fields); an edge of one
  carries none, as before. The interactive page's edge tooltip names each by type and description, and the Graph
  page lists each in the Entity panel and counts each in its statistics, while still drawing the pair as one line.
  An export written before is read as it was.
- A graph whose every edge weighs 0 (relationships of strength 0, as an incremental run over one such document
  clusters) gave one community, and one report call, per entity: its singletons skipped the merge of communities
  under `graph.community_detection.min_community_size`. They merge as Leiden's small leaves do (a 5-entity chain: one
  community, not 5).
- A `search.global_search.community_depth` deeper than the hierarchy ("a large value = the leaves") over
  `max_reports_per_level` stepped down through every empty depth, one store request each (25.9 s at depth 2,000 on a
  450-document store, against 2.2 s at depth 2 for the same 75 reports). A depth of
  `graph.community_detection.max_levels` or more now starts the step-down at the deepest depth the stores hold, found
  in about log2 of the depth one-report probes.
- The XML parser's last-resort fallbacks (they run when lxml recovery loses a section of a malformed model response)
  matched with backtracking regexes, which took cubic time on many unclosed opening tags: 1,600 bare `<e>` tags and a
  missing later section (4.8 KB) took 30 s, 800 unclosed `<entity>` lines (12 KB) 112 s, with the GIL held, so a
  model looping on a tag or a document written to provoke one stalled the whole ingestion process. One linear scan
  reads the tags once now (0.01 s for both); it finds the same elements, except that a tag's name no longer ends early
  (`<ab>x</a>` was read as an `<a>` element) and an opening tag no longer runs across other tags to a later `>`.
- The XML parser's main path still took time quadratic in the number of tags on deep nesting: each tag searched the
  open elements (or the sections read before it) again, so 8,000 nested tags, about what fits in a 16k-token output,
  held the GIL for 2-11 s per response. Each tag now finds what it closes in one step, and the same responses parse
  in 0.05-0.4 s; what they parse to is unchanged.
- `mypy --strict` rejected every import from the package root (`Module "unified_kg_rag" does not explicitly export
  attribute "GraphRAGChain"`): `__all__` was built from the lazy-import table, which a type checker cannot read, so it
  took each name as a private import. `__all__` is a literal list now; the exported names are unchanged.
- Seven argument checks raised a bare `ValueError`, which `classify_error` reads as a failure, not as an argument to
  fix: `insert_documents` with no document or a repeated id, `delete_documents` with no id, either with an empty
  `source_scope`, `providers=` given with a component it bundles (`DataIngestionPipeline`, `GraphRAGChain`), and an
  entity lookup naming not exactly one of id, IRI and name. They raise `InvalidArgumentError` (a `ValueError`, so an
  `except ValueError` still catches them), class `invalid_argument`.
- `run-ingestion` (and the console's Ingest job, which shows its JSON status) printed "The call failed with an
  unexpected error (a store or model error)" for a namespace another run is writing (`NamespaceLeaseError`), a resume
  that cannot go on (`Pipeline resume failed: PipelineResumeError`), a corrupt pipeline metadata file
  (`PipelineStateError`), a failed S3 cache sync (`CacheSyncError`) and an unknown or corrupt pipeline under
  `--verify-metadata`. Each now shows its own message (the lease's holder and when it expires, the stage to run and
  the flag, the file, the keys), as `docs/operations.md` documents, and a held lease no longer prints the recovery
  suggestions that end in "Use --force-rebuild".
- `run-rag --query Q --interactive` started the chat and never answered Q (exit 0 at stdin's end); the pair is
  refused as a usage error (exit 2), as the help's "exactly one" says.
- `run-console` exits 130 when Ctrl-C stops it, as `run-mcp-server` and the exit-code table say; the exit-code
  reference said 0. A Ctrl-C the process inherited ignored (a background launch) still stopped it but exited 0: it
  exits 130 too.
- `run-ingestion --output-format json`: a run that resumed its pipeline id (a finished id run again, as the console
  demo and the console's Ingest page do) reported the delta of the run that loaded the documents as if it were a new
  diff (`"new": 8` for an unchanged corpus). The `delta` now says so (`"reused": true`); the resume itself is
  unchanged. The console guide said such a re-run "finds nothing new": it resumes, calls no model and indexes the
  documents again.
- The DynamoDB doc-status registry and the S3 stage-cache sync, built through the provider bundle (every CLI and
  `build_providers`), ignored `aws.region_name`: their session named no region, so they went to `AWS_DEFAULT_REGION`
  or the profile's region, which the docs say is not read, and failed with a bare `NoRegionError` where neither was
  set (a laptop or an EC2 host). With `create_table_if_missing` a run then made an empty registry table in that
  region beside stores in the configured one. Every AWS session is now built in one place, from `aws.profile_name` and
  `aws.region_name`.
- `run-mcp-server --transport streamable-http` set no limit to its graceful shutdown, and a second `SIGTERM` does not
  force uvicorn, so one `SIGTERM` (all ECS sends before its kill) let a call in flight run to its end: one longer than
  the task's `stopTimeout` was killed with no span and no audit record. It now cuts the calls still running after
  60 s, the console's limit (one named constant for both servers): their queries end `ERROR`, recorded `stopped`. The
  MCP guide says to set the ECS container's `stopTimeout` to 120 s.
- The console answered an API request that carried a wrong access token "the console's access token is missing", as
  one that carried none; it says "wrong" for it now (both stay `401 unauthorized`).
- An idle `run-mcp-server --transport stdio` (its client silent, stdin open) could miss a `SIGTERM` or `Ctrl-C` and
  run until it was killed: Python runs a signal's handler on the main thread only when it next runs Python code, and
  a signal the kernel gave another of the process's threads, or one that came just as the event loop went to sleep,
  left the loop asleep with the stop pending. While a CLI's event loop runs its work, a stop signal now wakes it,
  whichever thread took it, so the stop runs as before (143 or 130, the same spans and audit records).
- `run-mcp-server --transport streamable-http` stopped by a second signal (a second Ctrl-C, or a Ctrl-C after a
  SIGTERM) exported none of the cut call's spans and wrote its audit record in only some runs: uvicorn raised both
  signals again once it had served, and the second ended the process at once, as a second stop does. The server
  raises the first alone and stops as it would, the call's spans flushed and its record written, and the process ends
  at once without waiting for the call's model request still running in a worker thread (a Bedrock call is one). The
  client of a call the shutdown cuts gets `503` with a JSON-RPC error (code `-32000`) saying the server is shutting
  down, not a bare `500`. Started in the background (SIGINT inherited ignored), the server exited `0` at a Ctrl-C; it
  exits `130`, as `run-console` does.
- An incremental run that removed some of the text units of a community stored without a report (a seed-only one,
  after an edit to one of its seed shards, or one whose report failed or was emptied) left the removed units in the
  community's graph vertex, since only a report's refresh wrote a vertex again. Such a vertex is now written again
  from the community's current members, as a refreshed report's is, and deleted when none is left (a parent written
  again in the same run no longer lists it as a child, in its report or its vertex); the removal lists it in its
  outdated-report note, so a run killed before its commit leaves it to the next. A graph backend reads the vertices
  through the new `GraphIndexer.read_communities` (`read_community_children` now reads through it); one that leaves it
  at its default keeps the vertex as stored, as before.
- A batch of model calls (`BatchProcessor.aexecute_with_fallback`) that ended on a `BaseException` that is not an
  `Exception` or a cancel (a closed generator, a test's simulated death) left the progress bar's own wrapper tasks
  holding that exception: asyncio logged "Task exception was never retrieved" at ERROR when the garbage collector took
  them, later and in other code. The batch awaits its items with a plain `gather`, which retrieves each item's ending,
  and cancels and waits for the rest as before.
- A `run-eval` comparison of two `auto` runs whose `search.citations.strategies` maps differ (`--baseline-results`
  of a run with another map) did not warn that their answers differ in citing when neither map was the same for every
  strategy: both read as "per strategy". An `auto` run is now compared by its whole map, and the warning names each
  map (`per strategy (drift, global off, else on)`).
- The package description, the PyPI project page, was `README.md` as written, whose 62 repository-relative links and
  3 images resolve on GitHub only. The build now makes them absolute (links to the file on GitHub, images to the raw
  file), in the tree of the release's tag (`blob/v<version>/`), since an uploaded description cannot be edited, while
  `README.md` keeps its relative ones, and the release workflow fails when the built description holds a relative
  link, one into another tree of the repository (`blob/main/`) or one naming a file the repository lacks. The package
  metadata also links the documentation, the changelog and the issue tracker.
- `run-console` started from an installed wheel, which carries no web client, told the reader to build the client
  inside `site-packages` (`cd console/web && npm ci && npm run build` next to a path that has no sources) and did not
  name `UKR_CONSOLE_WEB_DIRECTORY`. It now says, as the page it serves in its place does, to build the client in a
  source checkout and point `UKR_CONSOLE_WEB_DIRECTORY` at its `console/web/dist`; in a checkout it names the
  variable beside the build command, and with the variable set it names the directory it points at.
- `run-mcp-server --transport streamable-http` on an address it cannot listen on (a port in use) exited with
  uvicorn's code `3`, which no CLI documents, after building the chain, the reason only in a digested log line. It
  now binds the address first and exits `1` with `Cannot listen on <host>:<port>: <reason>` on stderr, before any
  store or model call, as `run-console` does. Both listen on the address as they bind it, so a second server
  started on the same port while the first one is still building its chain fails the same way, not after building
  its own (on Linux two bound sockets that are not yet listening can share a port); a client that connects before
  the server serves waits for it. `run-console` printed that line on stdout in text mode; both now print it on
  stderr in every mode, and the JSON status's `error` is that line, where it read "The call failed with an
  unexpected error (a store or model error)".
- An incremental run that removes documents could leave a kept text unit's `community_ids` naming a community
  differently from what the unkilled run leaves, until `indexing.reset: true`, which global and local search read to
  fetch a community's text units. A community whose graph vertex cited only removed text units was deleted and
  removed from the text units naming it, even when its report still cited a kept one; the run then wrote the
  community again under its id from its members, so a text unit its vertex cites no longer named it. A run killed
  between the vertex's delete and that removal resumed with nothing leading to the community, so its text units
  kept naming it, also when it was gone. Such a community is now kept on its text units and written again by the
  refresh, the text units stop naming a deleted community before its vertex goes, and the refresh's delete of a
  community with no member left removes it from its text units too (they named it for good).
- When an incremental run wrote again the community reports a removal left outdated and a community had no member
  left, a failure to remove the community from its text units or to delete its graph vertex (a store error, or
  failed items) still deleted its report, which was what led a later run back to it: the text units kept naming the
  community, and its vertex kept citing the removed text units, until `indexing.reset: true`. The report now stays
  flagged outdated (and listed in the build record), and the next run tries again; until then a query still reads it,
  with its `outdated` flag, and its text states the removed documents (the WARNING says so).
- An incremental run killed after its removal deleted a community (no text unit of its vertex and report left) and
  before it wrote the stripped entities' graph copies could leave those entities' `community_ids` naming the deleted
  community in the graph store, until `indexing.reset: true`: the resumed run no longer found the community (its
  vertex was gone), so its strip kept the id the unkilled run drops. The strip now also drops a community the
  entities name that the stores hold neither as a graph vertex nor as a report, nor the pending-writes note: a
  community whose vertex write a commit's store rejected (within `indexing.max_failure_rate`) is written by the next
  commit, after its removal, and its members keep naming it.
- An incremental run killed while it wrote again the community reports a removal left outdated could leave a
  community's graph vertex listing the removed members and text units for good, until `indexing.reset: true`: the
  run deleted the report of a community left seed-only (or with no member) before it wrote the vertex again, and the
  resumed run, finding the report gone, read it as deleted and did not look at the vertex. The vertex is now written
  first; a run killed between the two resumes to what the unkilled run leaves.
- `run-console --backend local` warned that a `providers.llm.base_url` or `providers.embedding.base_url` the config
  file or a `UKR__` variable sets "is ignored: its provider is not the one selected", then answered through it: it
  judged the config before its provider flags, under the default `aws` backend. It now loads the config as the other
  CLIs do and warns only of what stays unread once the flags apply; so do its pages. The Settings page's validation
  (shown on preview and save) judges the file with the flags applied too, and the page's own loads of it (on opening,
  preview and save) log none of these warnings: the page lists them.
- An incremental run killed between the summary tree's alias swap and the deletion of the previous tree's index left
  that index behind: its resume found the tree current and wrote none, so the index (its storage, and its shards on
  OpenSearch) stayed until a later run wrote the tree again. Every incremental run now deletes, before its first
  write, the indices of its namespace's aliases that are older than the live one and no longer aliased (only that
  alias's own, by their exact names), an extraction-records index a killed cleanup left included.

### Security
- The console web client's lock moves `cross-spawn` from 7.0.6 to 7.1.2, which fixes GHSA-ghv9-86vm-4v8m (critical),
  and `minimatch` from 11.0.5 to 11.0.10, which fixes GHSA-cf2h-pxjq-68xw (high), GHSA-c859-jr93-m5j4 and
  GHSA-hqmv-qgp3-jx75 (moderate); both come with the eslint dev tools, and the built client includes neither.
- The image upgrades `libzstd1` to the Debian security release fixing CVE-2026-124851 (HIGH, an information
  disclosure through uninitialized memory), which the `python:3.12-slim` base still carries; the pin goes once the
  base digest ships it.
- The image's base moves to the current `python:3.12-slim` digest (Debian 13.8, still Python 3.12.16): glibc
  `2.41-12+deb13u5` fixes 26 MEDIUM and 2 LOW findings the earlier digest carried, and OpenSSL moves to
  `3.5.9-1~deb13u1`. The new base ships the fixed `zlib1g`, so that apt pin goes; `libzstd1`'s stays.
- ragas 0.4.4 fixes the multi-modal SSRF (PYSEC-2026-3046 / GHSA-95ww-475f-pr4f), one of the two advisories 0.3.0
  accepted: the `eval` extra requires it (`ragas>=0.4.4`), and the pip-audit job no longer accepts the advisory
  (`.github/pip-audit-accepted.txt` lists only diskcache PYSEC-2026-2447).
- `run-prompt-tuning` wrote corpus-derived text into the tuned system prompts unfenced: the profile's sample sat in
  plain quotes, the model's domain, language and persona answers could span lines, and the few-shot examples were
  pasted bare, so a sampled document could add instructions to every later extraction and report. The sample and the
  examples sit in tag blocks the prompts declare as data (their tags neutralised), and each answer is one short line
  without `<`.
- More prompts pasted corpus-derived text outside a data tag: the `intelligent` chunker's boundary prompt
  (`text_chunking`) the document's numbered lines, the description summary prompt (`description_summarization`) the
  name of the entity or relationship, and the pairwise judge (`pairwise_comparison`) and the answer-span extractor
  (`answer_span_extraction`) the answers they read. Each value sits in a tag block the prompt declares as data, whose
  tags the chain neutralises in it, and the `structured` planner's refusal, quoted back for a repair, can no longer
  close its `<refusal>` block. Judge scores from before read the answers through the earlier prompts.
- The `unstructured` extra requires `unstructured>=0.27.37` (locked at 0.27.37, from 0.24.1), the first release that
  allows filelock 4, so the lockfile no longer overrides its filelock cap and a `pip install` gets the patched
  filelock too (4.2.1 or later: GHSA-v4x8-3wr5-3wq8 and the other advisories 0.3.0's override fixed in the lock
  only).
- `--trusted-identity-header` (*Added*) refuses a request that holds the header more than once or with a comma, a
  client's copy a proxy appended to, so a client cannot pass an identity of its own through a proxy that appends.
- Prompt fencing escaped a data block's closing tag only in its exact ASCII forms: a value holding `</context>` with
  a zero-width character inside, a fullwidth or small `<` (`＜/context＞`), a lookalike `/`, or a name with a fullwidth
  or Cyrillic letter (`</cоntext>`) passed through, and a list value was formatted into the prompt unescaped. Those
  forms are escaped too, and a list, tuple, set or dict value is escaped as the text it is formatted as. Whether a
  model honours such a tag was not measured.
- Prompt fencing read invisible characters from the Basic Multilingual Plane only and no combining marks: a closing
  tag with a tag character (U+E0020-E007F) or another format control beyond it inside (`</con\U000E0020text>`), a
  combining mark or variation selector after the `<` or in the name, or a name casefolding lengthens (`</İnput_text>`)
  passed through. Those are escaped too; a word with visible letters after the mark (`</context́ual>`) is kept, as a
  longer name is. The characters it counts as shown as nothing are now every Default_Ignorable_Code_Point of UAX #44
  (a Hangul filler, U+3164, or a reserved one such as U+E0002 passed through) and the control characters that are
  no white space (NUL, ESC, DEL, the other C1 controls); the white-space controls (tab, the line ends, VT, FF, the
  page break pdftotext writes, FS-US, NEL) are a gap as a space is, so `</context\x0cfoo>` is escaped. A braille
  blank (U+2800) counts as the space it shows as where a tag may have one (`<⠀/context>`). Korean text, a Hangul
  filler outside a tag and a line end in a name are kept.

## [0.3.0] - 2026-11-14

The first release after 0.2.3, the initial public snapshot (commit `81ea498`,
never tagged), which ran GraphRAG and LightRAG retrieval on one Amazon Bedrock,
Neptune, OpenSearch and DynamoDB stack. This release adds HippoRAG 2 and RAPTOR
retrieval, methodology profiles that build only what the selected methodologies
read, and a local mode that runs without an AWS account. Every entry compares
with 0.2.3. A fix to a feature added in this same cycle is folded
into that feature's entry, so *Fixed* lists only bugs 0.2.3 had. Nothing 0.2.3
stored is read again: follow *Upgrading* in order.

### Highlights
- Four retrieval methodologies on one stack, selectable at index time (`indexing.methodologies`) and per query:
  GraphRAG (`drift`/`global`/`local`/`simple`), LightRAG (`mix`/`hybrid`/`naive`), HippoRAG 2's Personalized
  PageRank (`ppr`) and an opt-in RAPTOR summary tree (`tree`); a namespace builds only what its methodologies read
  and refuses a strategy it cannot serve (#596, #597, #599, #602).
- `local` orders its text units by HippoRAG 2's PageRank, and `auto` routes multi-hop questions to `iterative`
  follow-up rounds over `mix`: both defaults are measured (#594, #598, #602).
- Global search and DRIFT follow MS GraphRAG: a cut of the community hierarchy, and DRIFT's primer, follow-up and
  reduce loop (#318, #323, #347).
- Local mode: `backend: local` runs on Ollama or an OpenAI-compatible server with embedded SQLite stores (#209,
  #271-#273).
- Incremental indexing that converges with a full build and survives interruption, with a namespace lease,
  quarantine and an online reset (#175, #186-#199, #325, #327, #331, #346).
- Re-runs pay only for unfinished work: an LLM response cache, a per-text-unit extraction store, and reused
  summaries, reports and vectors (#322, #326, #527, #537).
- One `models`, one `providers` and one `retry` section; unknown and moved keys fail the load (#334, #335, #468).
- The Bedrock guardrail screens the query and the answer with `ApplyGuardrail`, with an opt-in contextual grounding
  check (#319, #462).
- Document attribute filters apply to every index and to graph expansion (#354, #360, #370, #381).
- An optional extraction schema, inline, from a file, an OWL/RDFS ontology or S3, applied as `align` or `strict`
  (#475-#496).
- Seed graphs: an existing knowledge graph (JSONL, CSV, RDF) merged into the extracted one as virtual documents
  (#497-#515).
- Answers cite their evidence with `[n]` markers that name the documents and PDF pages behind each number, by default
  every strategy's but `global`'s and `drift`'s (#627).
- Structured graph queries: counts, rankings, lists and paths compiled from a checked JSON plan and run read-only
  by the graph store, opt-in (#630).
- A read-only MCP server for agents and a local web console, both opt-in (#616, #631).
- A query deadline and always-on LLM usage accounting (#522, #526).
- Evaluation: LLM-free evaluators, paired strategy comparison with cost and bootstrap intervals, a pairwise judge
  and a MuSiQue preparer (#121, #324, #526); declines on unanswerable questions, an assertion judge,
  length-controlled pairwise judging and a closed-book arm, all opt-in (#593, #595, #600).
- OpenTelemetry tracing over OTLP, Langfuse or Arize Phoenix (#207, #208).
- Claude Sonnet 5.5 and Haiku 5.5 are the default tiers (#117, #170).
- The CDK stack gains a read-only query role, alarms and a one-task Step Functions ingestion (#157, #211, #319,
  #328).
- A core install is about a third of the size: evaluation, visualization, local mode and others are extras (#467,
  #576).

### Breaking changes

#### Install and extras
- Python 3.11.5 or later 3.11, or 3.12, is required (`>=3.11.5, <3.13`); 3.10 is dropped (#430), and 3.11.0–3.11.4
  too: soupsieve 4, which fixes the soupsieve CVEs below, needs 3.11.5 (the lock kept the vulnerable 2.10 for them)
  (#746).
- A core install (`uv sync`, `pip install -e .`) is ingestion and queries: 145 to 78 packages, 937 to 335 MB on Linux.
  Extras: `eval` (ragas, datasets, pandas, langchain, langchain-community, langchain-openai), `viz` (pyvis, for the
  `interactive` renderer, which a `run-visualization` without `--renderers` leaves out with a WARNING without it),
  `local`, `cross-encoder` (the local reranker, with PyTorch), `otel`, `unstructured` (the richer Markdown and HTML
  parser), `docx` (Word files), `ontology` (rdflib), `mcp` (`run-mcp-server`), `console` (`run-console`: FastAPI,
  Uvicorn, python-multipart). A feature whose extra is missing fails naming it and its install (from a checkout `uv sync
  --inexact --extra X`, as `uv sync` removes the extras it is not given; from a release wheel `pip install '<wheel
  file>[X]'`): the CLIs exit 2 before any work, the library raises `ConfigurationError` (also under
  `processing.ignore_errors`). The LLM-free evaluators and the `static` renderer need no extra; the container image
  installs none (`--build-arg UV_EXTRAS="--extra eval"` adds the ragas judge) (#467, #472, #520, #576, #636).
- No longer dependencies: `graspologic` (Leiden runs on `graspologic-native`), `bokeh` (with `contourpy`, `tornado`,
  `xyzservices`), `umap-learn`, `scikit-learn`, `nest-asyncio`; `langchain` comes only with `eval` (#225, #226,
  #465, #520, #576). Security floors follow the package that pulls the pinned one in: `pillow` in `eval`, `llvmlite`
  in `unstructured`, `langchain-openai` in `eval` and `local`.
- The `static` renderer writes its three charts (file names unchanged) as self-contained HTML with an inline SVG
  instead of Bokeh documents: no script, a tooltip on every bar, no pan or zoom, no embedded Bokeh JSON (#576).
  Ingestion renders nothing: see *Configuration*.

#### Configuration
- Unknown keys, in the file or as `UKR__` variables, fail the load, and `Config.model_validate` refuses them too;
  `--allow-unknown-keys` (every CLI) or `allow_unknown_keys=True` (`get_config`, `ConfigLoader`) warns and drops
  them instead (#335). A moved key fails naming its replacement (`processing.chunk_concurrency` and
  `processing.batch_size` are `processing.max_concurrency`, one pool of in-flight calls, #296;
  `indexing.cross_run_fuzzy_merge` is `processing.fuzzy_entity_resolution`, #214), a removed key loads with a
  WARNING and is ignored: the generated [Moved
  keys](docs/reference/configuration.md#moved-keys) and [Removed keys](docs/reference/configuration.md#removed-keys)
  tables list them (#334, #344, #467, #468, #470, #577). [`config-template.yaml`](config-template.yaml) is a short
  starting file; every key is in the [configuration reference](docs/reference/configuration.md) (#468).
- Models: the 0.2.3 per-stage `*_model_id` keys moved to one `models` section: the tiers `models.default` and
  `models.fast`, `models.roles.<role>` (a model id or a tier name), `models.embedding` (model id and dimension, for the
  indices, queries, RAGAS and the visualization) and `models.rerank`. `providers.<llm|embedding|rerank>.kind` picks each
  family's provider, and `--llm-model`, `--embedding-model`, `--embedding-dimension` set the new keys; a setting of a
  provider the config does not select (after the CLI's provider flags) is ignored with a WARNING; under `backend: local`
  another embedding model needs its dimension too (#334). See [models](docs/reference/models.md).
- Graph expansion's settings moved from `indexing.neptune` to `search.graph_expansion`, as every graph store reads them
  at query time (the embedded SQLite graph too): `max_hops`, `max_results_per_hop`, `entity_importance_source`,
  `traversal_fetch_multiplier`, `deterministic_order`.
- `aws.dynamodb.enabled` moved to `providers.doc_status.enabled` (default `false`; `providers.doc_status.kind` picks
  DynamoDB or SQLite), the one switch for incremental indexing (#344). `graph.analysis.centrality` moved to
  `graph.visualization.centrality` (#335).
- Retries are one `retry` section whose knobs count total attempts: 0.2.3's `indexing.neptune.max_retries: N` is
  `retry.graph_store_max_attempts: N+1`, and `processing.max_retries` had no effect (each model call made 5
  attempts, the `retry.max_attempts` default). A Neptune retry backs off from `retry.base_delay_seconds` (2 s), as
  model calls do (#151, #216, #468, #470, #472).
- These 0.2.3 keys are gone and fail the load as unknown keys:
  - `search.context_building_model_id`, `custom_prompts.context_building_*`: no context-building call; the query
    rewrite reads the history (#212).
  - `search.drift_search.` `enable_query_refinement`, `enable_keyword_extraction`, `max_iterations`,
    `initial_top_k`, `summary_length`, `summary_char_limit`, `n_entities`, `convergence_threshold`,
    `improvement_threshold`, `enable_primer`, `primer_follow_ups`, `query_refinement_model_id`,
    `keyword_expansion_model_id`, `convergence_assessment_model_id`, and `custom_prompts.query_refinement_*` /
    `keyword_expansion_*`: DRIFT takes `k_followups` (default 10), `primer_folds` (5), `n_depth` (2),
    `local_context_tokens`, `max_answer_tokens` and `models.roles.drift_primer` / `drift_action`; a
    `custom_prompts.drift_primer_*` must emit a 0-100 integer `score` (#323, #347).
  - `search.global_search.max_communities`, `map_batch_size`, `max_text_units`: use `community_depth` (2),
    `max_reports_per_level` (100), `map_context_tokens` (12000); `text_unit_slots` is an integer, default `0`
    (#318). `graph_timeout_seconds` has no replacement (#161).
  - No replacement: `graph.community_detection.report_generation.include_statistics` / `include_key_entities`
    (#214); `processing.gleaning.quality_threshold`, `convergence_threshold`, `convergence_change_scale`,
    `min_improvement_threshold`, `quality_completeness_weight`, `initial_quality_entity_scale`,
    `initial_quality_relationship_scale` (gleaning stops per unit once it adds nothing new, #171);
    `indexing.neptune.min_entity_importance` (#155); `indexing.opensearch.hybrid_search_pipeline_name` (hybrid
    search fuses in the retriever, #306); `indexing.opensearch.terms_batch_size`, `max_total_clauses`,
    `reserved_clauses` (a list filter is one `terms` query; more values than `max_terms_count` raise
    `InvalidFilterError`, #258); `processing.chunking.content_type` (plain text, #289).
- Removed settings that change behaviour where you had set them (each loads with a WARNING):
  `search.reranking.enabled: false` no longer turns reranking off (set `providers.rerank.kind: none`);
  `search.fusion.method: weighted` fuses by RRF (weighted fusion is gone); `fixing.enabled: false` no longer stops
  output fixing; `cache.chunking` (an entry over 1,000 items or 50 MB is always chunked);
  `indexing.opensearch.persist_embedding_cache` (the S3 embedding cache is gone: an incremental run embeds only its
  delta) (#344, #468, #577); `graph.community_detection.auto_resolution` (on by default in 0.2.3),
  `auto_resolution_candidates` and `auto_resolution_max_nodes` no longer sweep resolutions for the most modular one,
  which merged unrelated communities on the upper levels and lost global search accuracy in testing (set
  `graph.community_detection.resolution`); `aws.dynamodb.billing_mode` (a table the library creates is on-demand,
  the only mode that worked; provision another yourself with `aws.dynamodb.create_table_if_missing: false`).
- `aws.opensearch.sigv4_service_name` takes only `es`: `aoss` (OpenSearch Serverless) fails the load, as its vector
  collections assign their own document ids and have no refresh API, which the indexes need.
  `evaluation.ragas_metrics` takes only the five metrics ragas scores (`answer_correctness`, `answer_relevancy`,
  `context_precision`, `context_recall`, `faithfulness`); another fails the load instead of the evaluator.
- Visualization: ingestion only writes `visualization_data.json` (`graph.visualization.export_data`, default
  `true`), at the end of a full build, from the namespace's stores once the run gave up the namespace's lease, and
  prints its path: the whole namespace's graph (other source scopes' documents too), not the run's own delta or
  corpus (or none, or `Communities must be detected before exporting`) (#640); an incremental run writes none (a
  scan of the whole graph per run: 36% of a one-document run at 3,200 entities), and any run that wrote nothing
  reports an export naming the build the stores hold (`built_at`), local or uploaded by the S3 cache sync from the
  run the build record names (`visualization_export_run`), so a no-change run at 10k text units, a deployed task's
  on an empty disk too, no longer rewrites a 59 MB file;
  `run-visualization` renders it (without `--data-path` the namespace's newest export when it shows the build the
  stores hold, else one it builds from the stores, as the console's Graph page does when opened; it
  takes the provider flags again) with a seeded spring layout, and the embedding layouts (UMAP, t-SNE, PCA) are
  gone.
  `graph.visualization.interactive` and `static` are typed sections: a misspelled setting is an unknown key (#344,
  #467). See [visualize](docs/guides/visualize.md).
- Environment variables: `UKR__<SECTION>__<KEY>` sets any key (double underscores between segments, any case, JSON
  for lists and mappings); the 0.2.3 names are no longer read (#335). `NEPTUNE_ENDPOINT` is
  `UKR__AWS__NEPTUNE__ENDPOINT`; `OPENSEARCH_ENDPOINT` / `_USERNAME` / `_PASSWORD` are
  `UKR__AWS__OPENSEARCH__ENDPOINT` / `__USERNAME` / `__PASSWORD`; `BEDROCK_REGION` is
  `UKR__AWS__BEDROCK__REGION_NAME`; `BEDROCK_GUARDRAIL_IDENTIFIER` is `UKR__AWS__BEDROCK__GUARDRAIL__IDENTIFIER`;
  `S3_BUCKET_NAME` is `UKR__AWS__S3__BUCKET_NAME`; `LOG_LEVEL` / `LOG_FORMAT` / `LOG_TO_FILE` / `LOG_FILE_PATH` are
  `UKR__LOGGING__LEVEL` / `__LOG_FORMAT` / `__LOG_TO_FILE` / `__LOG_FILE_PATH`; the container's
  `GRAPHRAG_SOURCE_DIRECTORY` / `GRAPHRAG_PIPELINE_ID` are `UKR_SOURCE_DIRECTORY` / `UKR_PIPELINE_ID`. Names 0.2.3
  never read (only development builds after it did) are gone as well: `BEDROCK_GUARDRAIL_VERSION` is
  `UKR__AWS__BEDROCK__GUARDRAIL__VERSION`; `OPENSEARCH_NUMBER_OF_REPLICAS` is
  `UKR__INDEXING__OPENSEARCH__INDEX_SETTINGS__NUMBER_OF_REPLICAS`; `OPENSEARCH_KOREAN_ANALYZER` is
  `UKR__INDEXING__OPENSEARCH__LANGUAGE_ANALYZERS__KO`; `GRAPHRAG_DOC_STATUS_TABLE` (which the 0.2.3 CDK stack set
  but the library ignored) / `_CREATE_TABLE` are `UKR__AWS__DYNAMODB__TABLE_NAME` / `__CREATE_TABLE_IF_MISSING`;
  `GRAPHRAG_SOURCE_SCOPE` is `UKR__PROCESSING__DOCUMENT_PARSING__SOURCE_SCOPE`; `GRAPHRAG_OBSERVABILITY_ENABLED` /
  `_BACKEND` are `UKR__OBSERVABILITY__ENABLED` / `__BACKEND`; `GRAPHRAG_METRICS_ENVIRONMENT` is
  `UKR_METRICS_ENVIRONMENT`. The CDK stacks and the container entrypoint set the new names.
- `AWS_REGION` and `AWS_PROFILE` fill `aws.region_name` / `aws.profile_name` only when the file leaves them unset
  (`UKR__AWS__REGION_NAME` overrides the file); switching `--backend` or a provider flag keeps a value you set even
  when it equals the old preset's (#335).
- `indexing.opensearch.index_settings` refuses the `knn` keys and a setting spelled both with and without `index.`
  (set ef_search with `vector_search.ef_search`); the `"NONE"` alias of `aws.s3.encryption.encryption_type` is gone
  (use `BUCKET_DEFAULT`) (#216, #408).
- Fusion buckets: a simple search fuses one per index (`simple_text_units`, `simple_entities`, `simple_relationships`,
  `simple_claims`, `simple_community_reports`, `simple_summary_nodes`); a weight on its former `opensearch_all`, on
  `opensearch_community_reports`, or on 0.2.3's `opensearch_candidate_community_reports` and
  `opensearch_expanded_community_reports` (in its template), is dropped with a WARNING, as no strategy emits them
  (#584, #588). A `lightrag_linked_chunks` weight weighs only the chunks the matched entities cite; the
  relationships' chunks are their own `lightrag_relation_chunks` stream, 1.0 unless set (#521, #530).
- Defaults (set the 0.2.3 value to keep its behaviour; the measured ones are explained in [defaults and
  evidence](docs/concepts/defaults-and-evidence.md)):

| Setting | 0.2.3 | Now |
|---|---|---|
| `models.default` / `models.fast` | per-stage ids, Claude Sonnet 4.5 or Haiku 4.5 | Claude Sonnet 5.5 / Haiku 5.5 (#117, #170) |
| `models.roles.evaluation` (the `run-eval` judges; was `evaluation.evaluation_model_id`) | Claude Sonnet 4.5 | Claude Opus 5.5 on Bedrock, about twice Sonnet 5.5's price; `default` judges with the answer model (#533) |
| `aws.region_name` / `aws.bedrock.region_name` | `ap-northeast-2` / `us-west-2` | `us-west-2` / `null`, following `aws.region_name` (#148) |
| `aws.s3.encryption.encryption_type` | `AES256` | `BUCKET_DEFAULT` (#105) |
| `aws.dynamodb.table_name` | `unified-kg-rag-on-aws-doc-status` | `unified-kg-rag-on-aws-doc-status-v2` (#327) |
| `processing.chunking.min_chunk_size` / `max_chunk_size` / `fallback_chunk_size` | 5000 / 50000 / 50000 characters | 250 / 2000 / 1200 tokens (`length_unit: tokens`; about 1000 / 8000 / 4800 English characters) (#125) |
| `processing.max_concurrency` | 20 | 40, 20 under `backend: local` (#310) |
| `processing.similarity_threshold` | 0.6 | 0.85; similarity matching is opt-in (`processing.fuzzy_entity_resolution`) (#214) |
| `indexing.neptune.property_max_length` | 1000 | 4000 (#132) |
| `indexing.cross_run_merge` | `false`: an incremental run overwrote the stored entities and relationships with its delta's | removed (loads with a WARNING): an incremental run always merges its delta into the stored graph (#344) |
| `indexing.max_deletion_share` | no guard | 0.5: an incremental run deleting more of its scope asks first (#518) |
| `indexing.opensearch.language_analyzers` | `en: english`, `ko: nori`, others `standard` | also `de`, `es`, `fr`, `it`, `pt`, `ru`, `ar`, `hi` stemmers, `th: thai` and `ja`/`zh: cjk` bigrams (#574, #663) |
| `graph.community_detection.auto_resolution` | `true` | removed (loads with a WARNING): `resolution` applies (#141) |
| `graph.visualization.outputs_directory` | `outputs/visualization` | `null`: `<cache directory>/<pipeline_id>/visualization` |
| `search.token_manager.max_context_tokens` | 200000 | 30000; 22000 under `backend: local` with a non-Bedrock LLM (#125, #224, #226) |
| `search.fusion.fusion_weights` | 10 entries of 1.0 | `{}`, every bucket 1.0 (#258) |
| `search.global_search.relevance_threshold` / `use_dynamic_selection` | 0.5 / `true` | 0.2 / `false` (#318) |
| `search.auto_routable_strategies` | fixed: `simple`, `local`, `global`, `drift` | `local`, `mix`, `global`, `iterative` (#347, #598) |
| `search.query_timeout_seconds` | no deadline | 180 s; `null` turns it off (#522) |
| `search.model_timeout_seconds` / `model_max_attempts` | the ingestion client's 300 s, 6 requests | 90 s / 2 for query-time calls (#522) |
| `search.auto_speculative_extraction` | extraction after the router | `true`: alongside the router call (#525) |
| `search.output_ceilings` | the model's maximum output | 1024 for routing, 4096 for query extraction and relevance ratings (#525) |
| `search.answer_prompt_style` | every strategy concise | `{global: comprehensive}`, merged under your map (#533) |
| `search.global_search.evidence_tokens` | every cited report the budget holds | 4000; `null` removes the cap (#533) |
| `search.local_search.text_unit_ranking` (local's text-unit order) | by how many expanded entities cite a unit (no setting) | `ppr`, HippoRAG 2's PageRank; `support` is the earlier order, which DRIFT's follow-ups keep (`search.drift_search.text_unit_ranking`) (#597, #602, #607) |
| `evaluation.enabled_evaluators` | `langchain`, `ragas` | `answer_match`, `retrieval`, `graph_aware`; `ragas` is opt-in, `langchain` is removed (#121, #576, #620) |
| `evaluation.max_context_tokens` | 8192 | `null`, the answer budget (#315) |
| `run-eval` warm-up | none | one unscored, untimed query per strategy and run, not configurable (#529, #577) |
| `logging.log_to_file` | `true` | `false`; the console carries every record (#520) |

#### CLI, exit codes and JSON output
See [exit codes and JSON output](docs/reference/exit-codes-and-json.md) and the
[CLI reference](docs/reference/cli.md).
- Renamed flags have no alias: `run-ingestion --target-directory` is `--output-directory`; `run-eval
  --eval-data-path` is `--data-path` and `--outputs-directory` `--output-directory`; `run-visualization
  --output-dir` is `--output-directory`; `run-prompt-tuning --output` is `--output-path` and `--source-dir` is
  `--source-directory`. An abbreviated flag is rejected (exit 2) (#333).
- `run-ingestion --repair-metadata` is removed (it repaired nothing): use `--verify-metadata` and `--force-rebuild`
  or a new `--pipeline-id` (#248).
- `run-eval --verbose` (`-v`) is removed: use `--log-level DEBUG`, which every CLI takes (`run-rag --verbose`
  prints more of each result). Either spelling fails with exit 2 saying so.
- `run-rag --use-memory` is removed (an `--interactive` session always keeps its memory and a single `--query` has
  none), and `run-rag` / `run-eval --enable-thinking` (the default Claude 5.x models always reason: tune their depth
  with `aws.bedrock.default_effort` / `fast_effort`; from Python, `RAGInput.enable_thinking` still turns thinking on
  for a model that opts in). Either flag fails with exit 2 saying so; run-eval results no longer record
  `enable_thinking` (#628).
- Exit codes: `2` for a usage or configuration error before any work (also one met while running or while `run-rag`
  builds its query chain), `1` for a failed run, `130` for Ctrl-C, `143` for SIGTERM (#333, #344).
- `--output-format json` prints one JSON document on stdout (a status document on failure, argparse errors included)
  and everything else on stderr; `run-ingestion` rejects it with `--metrics-sink cloudwatch` (#333, #359, #366,
  #420).
- JSON failures have one schema: `status` (`failed`, or `interrupted`), `exit_code`, `error`, a new `error_class`
  (the `ErrorClass` value, the stable key; a refused command line, `run-eval` dataset or `run-visualization` data
  file is `invalid_argument`) and `error_type`
  (informational: the exception's class, `UsageError`, `FailureBudgetExceeded`, `RegressionGateFailed`, `RunFailed` or
  `Interrupted`), in a status document and in a result that shows a failure: a failed `run-rag` query adds them to
  `success: false` (it had only `error`), and a failing `run-eval`, `run-ingestion` or `run-visualization` result has
  them (#629). Every JSON document starts with `version`, the package version that wrote it.
- `run-rag --output-format json`: an answer's `search_results` leaves out `results`, which repeated its `sources`;
  `--verbose` keeps them (#629).
- `run-eval --search-strategy` takes a list (`["auto"]` by default); with several strategies or `--repeats` it
  overrides an item's `search_strategy`; `abstention_statistics.unanswerable` has the overall block's shape
  (`completed`, `abstained`, `answered`, `abstention_rate`) (#292, #324, #600).
- `run-eval` writes each invocation into its own `<outputs>/run_<timestamp>_<id>/` directory (0.2.3 wrote
  `evaluation_results_<timestamp>.json` and its siblings into the outputs directory itself), and the result, report
  and summary file names carry the strategy when a run used one (`evaluation_results_<strategy>_<timestamp>.json`,
  the timestamp with a random suffix); the JSON output's
  `output_directory` names the run directory, and `evaluation.run_subdirectories: false` keeps the flat layout
  (#121, #620). See [evaluation output](docs/reference/evaluation-output.md).
- `pipeline_metadata.json`: the `document_parsing` stage's `success_rate` is a fraction (0.5), as every other rate
  there, not a percentage (50).
- The `indexing_results` stage metrics in `pipeline_metadata.json` (and the index types an `Indexing failed` error
  names) start `vector_` / `graph_` instead of `opensearch_` / `neptune_` (`vector_text_units`, `graph_entities`,
  ...); the EMF metrics are unchanged (#584).

#### Stored data and reindexing
- Nothing 0.2.3 stored is read: index mappings, ids, the registry format and the stage caches all changed. An index
  without recorded embedding settings (`_meta`) is refused, a 0.2.3 stage-cache entry is a miss, and a
  parsed-document JSON's `content.text` is not read (write `page_content`) (#289, #327, #331, #332, #344).
- The doc-status registry is a new table (partition key `namespace`, sort key `doc_id`); a table of the 0.2.3 key
  schema is rejected at first use (#327).
- Entity resolution merges only names equal after normalization, legal-form removal and dense-script spacing (fuzzy
  matching is opt-in). Legal forms (the language profiles, `domain/languages/legal_forms.py`): trailing Inc, Corp,
  Co, Ltd, LLC, LLP, LP, PLC, Pty, Pvt, Pte, GmbH, AG, KG, UG, SA, SAS, SARL, S.L., SRL, S.p.A., Ltda, S/A, BV,
  NV and KK in any dotting, as written or without all their accents ("Cong ty" is "Công ty"; a word is not read
  without its own: "Marcelo Sá", "Khu Phố Cổ" keep it), forms of several words (`GmbH & Co. KG`, `S.A. de C.V.`,
  `S.A.B. de C.V.`, `Private Limited`), Russian, Arabic, Hebrew, Hindi and Thai forms, those written before the name
  (`ООО`, `Công ty TNHH`, `شركة`, `บริษัท`) and the Korean, Japanese and Chinese company forms leading or trailing
  ("(주)", "合同会社", "股份有限公司"), so "Acme GmbH" and "Acme" of one type are one entity; not after "&"/"and" nor an
  article alone, and a form that is also a unit symbol not after a number ("500 kg"; "Channel 4 Ltd" is "Channel 4").
  Entity keys, which ids hash, drop the quote marks of every script («», „“, 「」, 《》), what is typed for an apostrophe
  (´, ʼ, ′; not the ʻokina) and the invisible format characters (soft hyphen, zero-width space, direction marks; not
  the joiners), read every dash as a space but a minus sign opening the name ("−40 °C" is not "40 °C"), drop a middle
  dot between Han, Hangul or Kana letters (and Korean's "ㆍ" between syllables), the Arabic and Hebrew vowel marks and
  a trailing "。" ("ジョン・スミス" is "ジョンスミス"); a key is its own key, and the fuzzy matcher reads a name's identifier
  tokens from its compact key, cut where a word passes between a Han, Hangul or Kana letter and another character
  (a dotted "한·빛" has none, as "한빛"; "제3조" and "제 3 조" both 제, 3 and 조, so spacing variants with a number are
  one entity, where they were two), with a space where a letter meets a digit ("PO1002" is "PO 1002", "ISO9001"
  "ISO 9001"; the decimal digits of every script read as ASCII digits, so "PO١٠٠٢" is too), and a numeral is an
  identifier of its own ("東京第一工場" never links "東京第二工場", and "百度" or "三菱商事" no longer hold one
  whole-word identifier that kept every variant apart), in the order the name writes them ("Version 1.2" never links
  "Version 2.1", nor "2024-03-04" "2024-04-03"). Of spellings with one key, the
  one its key folds least names the entity on a tie ("토지", not "「토지」"). Entity and relationship `rank` come from
  node degree, and a relationship's weight sums its strengths per text unit (#189, #214, #574).
- Entities have no `MemberOf` edges to communities; an entity lists its `community_ids` (#348).
- Hidden files, files under a hidden or `__pycache__` directory of the corpus (#213) and files that resolve outside it
  (a symlink to `/etc/hostname`; a WARNING names them) are not parsed; a scan resolves only the paths with a symlink
  below the corpus root.

#### Deployment (CDK)
See [`iac/README.md`](iac/README.md).
- `iac/` is a uv project (`cd iac && uv sync`; `requirements*.txt` are gone) and needs AWS CDK CLI 2.1146.1 or later
  (#251, #438).
- Ingestion is one Fargate task (state `Ingest`, result under `$.task`; was four phases and `$.last_phase`), and its
  task definition lives in `GraphRagOrchestration`: a deployed stack upgrades in three deploys (*Upgrading*) (#328,
  #558, #626).
- Queries get their own task definition and read-only role (`QueryTaskDefinitionArn` / `QueryTaskRoleArn` of
  `GraphRagCompute`); keep `run-eval` datasets and results under `s3://<cache bucket>/eval/` (#319).
- The registry table is `graphrag-doc-status-v2` (`<env>-graphrag-doc-status-v2`); the old one is retained outside
  `dev` (#327).
- EMF metrics carry an `Environment` dimension (`UKR_METRICS_ENVIRONMENT`) that the alarms and dashboard read:
  deploy the image and the stack together (#330).
- `create_guardrail` decides whether the stack owns a guardrail (`-c create_guardrail=false` to bring your own)
  (#103).
- In `network_mode=private` (the default) the VPC has no public subnets, internet gateway or `0.0.0.0/0` routes, and
  the OpenSearch domain publishes only its application logs (both in place) (#251). The STS interface endpoint is
  added only with `-c sts_endpoint=true`, needed only when the image config sets `aws.bedrock.assumed_role_arn`
  (#566).
- On the next deploy: the Step Functions role's trust policy gains `aws:SourceAccount` / `aws:SourceArn` (#438); the
  `owner` tag is applied only when `-c owner=...` is set; `GraphRagSecurity` is synthesized only with `use_cmk`; the
  OpenSearch domain requires `Policy-Min-TLS-1-2-PFS-2023-10` (TLS 1.2+ with ECDHE) (#566); a `removal_destroy`
  environment stops writing cache-bucket access logs and deletes `CacheAccessLogs` with its logs (#583).
- The OpenSearch domain runs 2.19 (was 2.13), and the local stack (`docker/compose.local.yaml`) 2.19.7. A 0.2.3 domain
  lacks the policy that makes a version change an in-place upgrade, so the stack deploys of the upgrade keep it on
  2.13 (adding the policy while changing the version could replace it with an empty domain) and it upgrades in place
  after them (same endpoint and indices, no reindex, a blue/green deployment of 15 minutes to several hours with
  slower queries and ingestion, and no downgrade; *Upgrading*). The application's defaults behave the same on both
  versions and it still runs on 2.13 clusters; `vector_mode` / `compression_level` and faiss with `cosinesimil` now
  work on the CDK domain, opt-in as before (#457, #622, #626).
- The app container runs on a read-only root filesystem, writing only to task volumes at `/tmp`, `/app/cache`,
  `/app/outputs` and `/app/logs` (Security Hub ECS.5), as does the trace collector sidecar
  (`enable_cloudwatch_tracing`) with a `/tmp` volume of its own, and a created VPC's default security group allows no
  traffic (EC2.2). An image of your own must declare those four paths as `VOLUME`s its user can write, as
  `docker/Dockerfile` does, and write nowhere else.

#### Library API
- 0.2.3 exported only `__version__`. The public API is what `unified_kg_rag` exports (`unified_kg_rag.__all__`):
  `Config` and `get_config`, `DataIngestionPipeline`, `GraphRAGChain` with `RAGInput` / `RAGOutput` /
  `SearchOutput`, `MemoryManager`, `EvaluationManager`, the errors they raise, and the extension surface (ports,
  `Providers`, the provider, strategy, parser, renderer, schema-source and seed-source registries; a failed model
  call is a `ModelError`: `LanguageModelError`, `EmbeddingModelError` or `RerankModelError`, #657) with every type
  their signatures name (the stored items, `SearchQuery`, `RetrievalResult`, `IndexBuildRecord`, `DocStatusRecord`,
  `RenderContext`, `TransientRetryConfig`, ...), and `load_seed_graphs` / `resolve_extraction_schema`. Import from the
  package root; every other module path is internal and many moved, so they have no entry here (#164, #210, #216,
  #312, #333, #365, #456, #464, #584). The `unified_kg_rag.visualization` package is gone (#467). See the [Python
  library guide](docs/guides/python-library.md). The registries keyed by a name (providers, renderers, schema and
  seed sources, analyzers, file loaders) follow one rule: a name is case-insensitive, a later registration replaces
  (a renderer's too), and an optional package is declared with `requires=` (a renderer's as well, in place of
  `BaseRenderer.check_dependencies`; a file loader's through `ParserFactory.register_loader(..., requires=...)`).
- `GraphRAGChain`: retrieval-only queries are `search()` / `asearch()`, returning a `SearchOutput`; `ChainMode` and
  `mode=` are gone (`GraphRAGChain(cfg).asearch(q)`, read `out.search_results.results`) (#333). It rejects unknown
  keyword arguments, and only `Providers` / `build_providers` take `boto_session` (`providers=Providers(config,
  boto_session=...)`, for `DataIngestionPipeline` too) (#218, #577). `DataIngestionPipeline` takes every argument
  after `target_directory` by keyword, so a session passed fifth fails instead of binding to `metrics_sink` (#589).
- One injection path: `doc_status=`, `vector_indexer=`, `graph_indexer=`, `model_factory=` and `retriever_builders=`
  cannot be combined with `providers=`; a subclass that overrode `_build_graph_retriever` /
  `_build_document_retriever` injects `retriever_builders` (#212, #216, #221).
- Conversation memory is per chain, keyed by index suffix, `user_id` and `conversation_id` (`ConversationKey`): pass
  one `MemoryManager` to share history. `get_memory_manager` is gone; `load_history` / `add_turn` (were
  `get_langchain_memory` / `add_message` / `load_context`) and `get_or_create_memory` take a `ConversationKey`
  (#212, #218, #333).
- `DocStatusPort`: a custom registry implements the whole port: `get_many`, `put_many`, `record_fits`,
  `list_namespace`, `get_extraction_settings` / `put_extraction_settings`, the lease (`try_acquire_lease`,
  `lease_holder`, `release_lease`), `get_annotation_digest` / `put_annotation_digest`, the `DocStatusRecord` fields
  (`text_unit_ids`, `extraction_fingerprint`, attempt and failure counts), `DocStatus.QUARANTINED` (with `PARSING` /
  `PROCESSING` gone), and a `diff` that takes the extraction fingerprint and fills `deferred` /
  `quarantined_unchanged`; `list_all` is gone (#214, #224, #327, #331, #332, #346, #488, #584).
- `GraphIndexer` / `VectorIndexer`: a custom backend implements `GraphIndexer.find_ids_citing` and
  `VectorIndexer.find_documents` / `delete_extraction_records`, or a removal cannot find what a removed document
  stated (a WARNING says so). Optional overrides: `find_entity_ids_by_name_key`, `count_neighbors`, `begin_rebuild`
  / `end_rebuild`, `check_index_creation`, `holds_any_item`, `holds_any_text_unit`, `update_relationship_ranks`,
  `repoint_report_findings`. Full-build `index_*` methods
  take a keyword-only `suffixes`; `initialize()` / `clear()` return `None` and raise the store's typed error;
  `get_stats` and `get_entity_count` are gone (#163, #169, #214, #294, #327, #331, #384, #416, #490, #514).
- `BaseSearchStrategy`: `asearch(query, config=None)`; `_fuse_and_rerank` takes a required `rerank_trace=`; the sync
  `search` and `get_metrics()` (also on retrievers) are gone (#156, #249, #253, #284). A retriever or backend whose
  error must fail the query raises a `ConnectionError` or `ConfigurationError` subclass; errors are classified by
  type only (#261).
- Model factory ports: `get_model_info` returns a `LanguageModelInfo`; `is_transient_error(exc)` and
  `transient_retry` opt into the chain-level retry; `get_model` may receive `output_ceiling` and, on an embedding
  factory, `model_purpose` (#216, #522, #525).
- `Config` reads models through `model_id(ModelRole.X)`, `tier_model_id`, `model_tier`, `embedding_model_id`,
  `embedding_dimension` and `rerank_model_id`; `ModelRole.GLOBAL_REDUCE` is gone (#334, #577).
- `PipelineContext.unit_extractions` replaces `entities`, `relationships` and `rejected_entities` (#322).
- An invalid assignment to a config setting (`config.search.max_concurrency = 0`) raises `ValidationError` and
  keeps the old value, as every config section validates an assignment against its field (`ConfigSection`), and
  `Config` itself (`config.search = "x"` raises; a section a whole-config check refuses is not kept); a section
  validated on its own (`SearchConfig.model_validate`) refuses an unknown key. Change settings across sections with
  `Config.updated({"dotted.key": value}, overlay={...})`, which returns a changed config validated whole, so the checks
  across sections run (every CLI flag, schema source and console selection that changes a config uses it): an
  assignment let the console run a methodology the config's switches leave nothing of. The `search.hybrid` weights
  keep the values set (relative weights; their sum must be above 0).
- `RAGInput` (a `history` turn's too, also on MCP) and `PipelineConfig` refuse an unknown key instead of ignoring it,
  as `Config` does: a dict query with MCP's `strategy` for `search_strategy` ran `auto` at full model cost, and
  `PipelineConfig(force_rebuld=True)` left `force_rebuild` off. A dict query raises `InvalidArgumentError` before any
  model call; the console's API refuses an unknown body key or query parameter too (422, `invalid_argument`), the
  Ask, graph and evaluation reads included.

#### Query behaviour
- The guardrail no longer wraps every model call: it screens the user query and the final answer through
  `ApplyGuardrail` (`aws.bedrock.guardrail.check_input` / `check_output`, both on); ingestion and evaluation models
  are never guarded. A blocked query gets the blocked message without retrieval (`RAGOutput.metadata.blocked`), a
  masked one continues with the masked text, interventions are in `metadata.guardrail`, a guardrail error fails the
  query, and with `check_output` a stream delivers the answer as one chunk after the check. The baseline guardrail
  `iac/` creates masks email, phone and card numbers in the query too (its PII settings acted on answers only; the
  next deploy publishes a new version). A role outside the CDK stack needs `bedrock:ApplyGuardrail` (#104, #319,
  #344).
- Answers of every strategy but `global` and `drift` carry `[n]` citation markers by default
  (`search.citations.enabled`, `search.citations.strategies`): their text and the judges' scores are not comparable
  with 0.2.3 runs; set `enabled: false` for the earlier context and prompt (#627).
- A query with conversation history is rewritten as a standalone question (`models.roles.query_rewrite`) that every
  step reads (#212).
- A filter key no retriever of the strategy declares raises `InvalidFilterError` (#123); a suffix nothing was
  ingested under raises `IndexNotFoundError` (#178).
- A `name` filter matches an entity's whole name exactly on every store (`name.keyword`; OpenSearch matched one
  analyzed token, so `name:Acme` matched nothing and a partial Korean name matched), and a filter on analyzed text
  (`description`, `text`, `summary`, the relationship and claim names, ...) or on the seed properties
  (`attributes.seed_properties...`, kept unindexed) raises `InvalidFilterError`; community reports no longer take
  `name` (#661).

### Upgrading
From 0.2.3; the sub-list after it is for a `main` checkout since. The runbook's
[Upgrading the library](docs/operations.md#upgrading-the-library) links here.
1. Install on Python 3.11.5–3.12 with the extras you use (`eval`, `viz`, `local`, `cross-encoder`, `otel`,
   `unstructured`, `docx`, `ontology`, `mcp`, `console`). A CLI whose configuration needs a missing extra exits 2 at
   start-up naming it (#472). Markdown and HTML files indexed with `unstructured` keep their text and ids only with
   that extra installed: without it the core readers write other text, so the next incremental run re-extracts
   those files as changed documents (#628).
2. Load your config once and fix what it reports: unknown keys (*Configuration* lists the 0.2.3 ones), moved keys
   (the load names the replacement) and removed keys (a WARNING names it). Rename environment variables to
   `UKR__...`.
3. Review the settings whose behaviour changed: set any 0.2.3 default you rely on (*Defaults*); replace
   `search.reranking.enabled: false` with `providers.rerank.kind: none` (otherwise a Bedrock Rerank call per query),
   and expect RRF ordering where you set `search.fusion.method: weighted` (#577). With
   `graph.community_detection.report_generation.enabled: false`, `global` and `drift` queries are refused (exit 2,
   naming the switch) and `auto` leaves them out; `local` answers as before (#612).
4. A custom `fusion_weights.lightrag_linked_chunks` weight: set `lightrag_relation_chunks` too (usually the same
   value) to keep weighting every LightRAG graph chunk; mix and hybrid recall are sensitive to it (#521, #530).
   Drop an `opensearch_all` weight (simple's buckets are per index: `simple_<index>`), `opensearch_community_reports`,
   `opensearch_candidate_community_reports` and `opensearch_expanded_community_reports` (#584, #588).
5. A role with a custom IAM policy needs `dynamodb:BatchGetItem`, `BatchWriteItem`, `Query` and `DescribeTable` on
   the registry table (`UpdateTimeToLive` where the library creates it), `bedrock:ApplyGuardrail` on the guardrail,
   and `bedrock:CountTokens` with `InvokeModel`. With `bedrock_model_arns`, list the reranking model too: the Rerank
   API checks `bedrock:InvokeModel` on it (#191, #194, #298, #319, #327, #331, #566).
6. CDK: install AWS CDK CLI 2.1146.1 or later, run `cd iac && uv sync`, and deploy the stacks with the new image
   (they share the environment names, EMF dimension, query task and registry table). Add `-c sts_endpoint=true` when
   a private-mode image config sets `aws.bedrock.assumed_role_arn` (or the role assumption hangs), and `-c
   opensearch_nori_package=true` for Korean on the CDK domain (or keep its `cjk`) (#282, #459, #566). Before the
   deploys of step 7, set `OPENSEARCH_VERSION = opensearch.EngineVersion.OPENSEARCH_2_13` in
   `iac/stacks/storage_stack.py`: a 0.2.3 domain has no `EnableVersionUpgrade` update policy, and a deploy that adds
   it and changes the engine version at once is not covered by it, so CloudFormation can replace the domain with a
   new, empty one (step 9 upgrades it) (#457, #622, #626).
7. A deployed stack, in three deploys with your usual `-c` flags and the new `image_tag`, and `-c
   legacy_doc_status_table=<the 0.2.3 registry table>` (`graphrag-doc-status` in `dev`, `<env>-graphrag-doc-status`
   otherwise, or the `doc_status_table` you set) on the first two: `cdk deploy GraphRagOrchestration --exclusively`
   (`GraphRag<Env>Orchestration` outside `dev`), then `cdk deploy --all`, then `cdk deploy --all` without
   `legacy_doc_status_table`. The registry table is replaced (another key schema and name), and the 0.2.3 compute
   and observability stacks import its ARN and name: without the setting the storage stack fails ("Cannot update
   export ...DocStatusTable... as it is in use") and rolls back unchanged; without the first deploy `GraphRagCompute`
   stops at "Cannot delete export ...". The old table is retained where `removal_destroy` is off (delete it in step
   12) and deleted with the stack update where it is on. A 0.2.3 `doc_status_table` of your own needs a new name
   too, as CloudFormation replaces no custom-named table under its own name. Container Insights series restart
   under the renamed ingestion task family (#558, #626).
8. On those deploys: pass `-c owner=aws-proserve` to keep the `owner` tag; without `use_cmk`, delete a leftover
   `GraphRagSecurity` stack (CDK metadata only) with `aws cloudformation delete-stack`; dry-run the TLS policy
   change (`aws opensearch update-domain-config ... --dry-run`) to see whether it runs blue/green; in a
   `removal_destroy` environment copy the `CacheAccessLogs` logs you need, as the bucket is deleted (#566, #583).
   With `opensearch_count` above 1, also pass `-c opensearch_master_instance=` the domain's `opensearch_instance`
   (`r6g.large.search` unless you set one; keep it on later deploys): 0.2.3's dedicated masters ran the data node
   type, the default is now `m6g.large.search`, and changing them is a blue/green deployment (every shard copied,
   slower for hours on a large domain) (#641).
9. OpenSearch 2.19: put back `OPENSEARCH_VERSION = opensearch.EngineVersion.OPENSEARCH_2_19` and upgrade the domain
   as the runbook's [Upgrading OpenSearch](docs/operations.md#upgrading-opensearch) says: stop ingestion, take a
   manual snapshot (the only way back to 2.13), run the eligibility check, and deploy `GraphRagStorage` once `cdk
   diff GraphRagStorage` changes only `EngineVersion` (no `UpdatePolicy` added). It takes 15 minutes to several
   hours with slower queries and ingestion, so run it before the rebuild of step 11. To stay on 2.13 for now, keep
   the pin: the application runs on both (#622).
10. Run queries with `QueryTaskDefinitionArn` and keep evaluation data under `s3://<cache bucket>/eval/` (#319).
11. Rebuild every index: one ingestion with `indexing.reset: true` and the registry on, in the new table, with
    `--force-rebuild` or a new `--pipeline-id` (never a 0.2.3 one). It costs a first build: every text unit is
    extracted (and gleaned) again and every vector embedded (#327, #331, #332).
12. After the rebuild succeeds: delete the old registry table, the OpenSearch pipeline 0.2.3 wrote (`DELETE
    _search/pipeline/graphrag-hybrid-search-pipeline`) and `s3://<bucket>/embedding-cache/` if you used it. Delete
    the three log groups 0.2.3 created that the stacks no longer manage (CloudFormation retains them, also with
    `removal_destroy`): the VPC flow-log group (logical id `VpcFlowLogsLogGroup...` in `GraphRagNetwork`, with
    `vpc_flow_logs`) and the OpenSearch slow-search and slow-index log groups (`OpenSearchSlowSearchLogs...` and
    `OpenSearchSlowIndexLogs...` in `GraphRagStorage`; `GraphRag<Env>...` outside `dev`), after copying what you
    keep: `aws logs describe-log-groups --log-group-name-prefix GraphRagNetwork-VpcFlowLogsLogGroup` (and
    `GraphRagStorage-OpenSearchSlow`) names them, `aws logs delete-log-group --log-group-name <name>` deletes each
    (#641).
13. Scripts: update the renamed flags, exit codes and JSON output (`run-eval --verbose` is `--log-level DEBUG`),
    `.States.PrepPhase` to `.States.Ingest` and `$.last_phase` to `$.task`, `indexing_results` keys to `vector_*` /
    `graph_*`, read the `document_parsing` stage's `success_rate` as a fraction (0.5, not 50), and read `run-eval`
    results from the run directory the JSON output's `output_directory` names (#328, #333, #584, #620).
14. Evaluation: list `ragas` in `evaluation.enabled_evaluators` (or `run-eval --evaluators ...,ragas`) to keep its
    scores, with the `eval` extra; a `--fail-if ragas/...` gate fails without it. The `langchain` evaluator is
    removed (a config naming it, or `evaluation.langchain_metrics`, loads with a WARNING and without it): gate on
    `ragas/answer_correctness` instead of `langchain/correctness`. `graph_aware` coverage matches by entity key and
    can read lower than before on the same answers: run baselines again before comparing. Re-render static charts
    to get the SVG pages (#563, #576, #620). The container image leaves the `eval` extra out: a query task that runs
    ragas needs an image built with `--build-arg UV_EXTRAS="--extra eval"` (about 390 MB more) (#636).
15. A Python script that runs ingestion (`DataIngestionPipeline`, `DirectoryLoader.deduplicate_documents`, the
    graph resolver) must keep its entry point behind `if __name__ == "__main__":`: the deduplication and fuzzy
    matching worker processes now start from a forkserver, which imports the main module, instead of forking a
    process that runs threads (a lock another thread held could hang the worker). The console scripts and a
    notebook need nothing; what a custom pool task gets must pickle (#628).
16. A `custom_prompts` override of `strategy_selection_*` should answer the strategy name alone, as the built-in
    prompt does, or `{"strategy": ...}` (*Changed*): another answer costs one output-fixer call per query. No stored
    data is re-keyed; the query-extraction cache keys on the prompts' text, so only its in-memory entries of changed
    prompts are re-extracted.

From a `main` checkout (formats and keys no release had):
- Local mode: a `backend: local` config that relied on the preset for the stores gets the embedded SQLite stores; add
  `providers.graph.kind: gremlin` and `providers.vector.kind: opensearch` (as `docker/config.local.yaml` does) to keep
  the containers (#273). Its reranker needs the `cross-encoder` extra: with `local` alone queries run with reranking
  off (#628). The preset turns the SQLite doc-status registry on, so runs are incremental: stores a run built with it
  off make the next run exit 2 until one run with `indexing.reset: true` rebuilds them (a first build's cost, less
  what the LLM response cache holds); `providers.doc_status.enabled: false` keeps full reloads.
- #622 OpenSearch 2.19: the next deploy of `GraphRagStorage` upgrades a 2.13 domain deployed from #457 on (it has
  the update policy; `cdk diff GraphRagStorage` must change only `EngineVersion`) in place; a domain deployed
  before #457 follows steps 6-9 above. It takes 15 minutes to several hours, queries and ingestion run slower
  meanwhile, and the only way back to 2.13 is a manual snapshot restored on a new domain: stop ingestion and take
  one first ([Upgrading OpenSearch](docs/operations.md#upgrading-opensearch)). Nothing is re-indexed or re-run. To
  postpone, set `OPENSEARCH_VERSION` back to `OPENSEARCH_2_13` before deploying. Local stores: `docker compose -f
  docker/compose.local.yaml up -d --build --wait` rebuilds the OpenSearch image and restarts it on 2.19 with its
  data volume, whose indices it reads as they are.
- `aws.bedrock.default_max_output_tokens` is `models.default_max_output_tokens` (the load fails until renamed;
  nothing re-runs). The pre-release `search.llm_retry`, `providers.llm.max_retries`,
  `providers.embedding.max_retries` and `evaluation.ragas_max_retries` are unknown keys: set `retry` (#216, #584).
- Filters: an index built before #360 (relationship and claim filters), #370/#376 (a removal clears its document's
  values), #446 (`attr_*` keywords) or #566 (numeric and boolean values as keywords on OpenSearch; a WARNING names
  each such field, and new fields map without a reset) needs one run with `indexing.reset: true`.
- Stored items: an index built before #508 (seed properties unmapped; such an entities index is refused, exit 2),
  #562 (relationships store their type, else `Relationship: A -> B`) or #383/#410 (removals written ahead) needs the
  same reset; for a deleted document restored mid-removal, deleting its registry record is enough.
- Analyzers: a namespace indexed in a language before the default `language_analyzers` named it (`de`, `es`, `fr`,
  `it`, `ja`, `pt`, `ru` and `zh` before #574; `nl`, `sv`, `tr` and the other built-in analyzers before #671) keeps
  the `default_analyzer` its fields were built with, one WARNING per run naming them, until one `indexing.reset: true`
  run gives them the language's stemming and stop words, also with `language_analyzers` set (as the CDK stack sets
  `ko`) while it gives the language the default's analyzer, decided per field by the language it holds (another
  language set to the same analyzer, `af: dutch` beside `nl`, keeps them too). A language it gives another analyzer
  than its fields hold stops the run before any model call (exit 2, `was built for other language settings`): reset,
  or set the map to what the fields hold.
- Stored edge ranks: a vector copy's rank a run killed between the stores left (before the rank was compared) is set
  by the next run deriving one of the edge's endpoints, or by a reset; a `pending-commit` note's `edge_entity_ids`
  (#694) is ignored.
- Re-keyed once before 0.3.0: entity ids and name keys fold quotes, apostrophes, invisible characters, dashes (not a
  leading minus), dense-script middle dots and Arabic and Hebrew marks and strip more legal forms, and dense-script
  spacing variants with a number and a letter run into a digit ("PO1002", "PO 1002") are one entity, as are the
  digits of every script ("PO١٠٠٢") (*Stored data and reindexing*); the description summary and claim
  prompts changed, claims keep a `suspected` status and are keyed by their statement (*Fixed*); chunk sizes count
  tokens (*Defaults*), which re-chunks Korean, Japanese and Chinese text units and English ones of short or long words
  (most others are kept); stage-cache keys
  hold the prompts in effect (a pipeline id resumed across a prompt change starts over); extraction records under
  earlier keys (other description summary settings, #541-#556) and claims under an earlier reading of their dates
  (#612, #624) are no longer looked up; a CSV or HTML file saved with a UTF-8 byte-order mark reads without it, so
  its text changes (an incremental run re-extracts it as a changed document; no other file changes). Run one reset
  (`indexing.reset: true`) with a new or no `--pipeline-id`: incremental runs keep stored entities under their
  earlier ids beside the new ones. That one reset covers every item of this list, and its cost depends on the index's
  age. On an index built with #565 or later it reuses the
  stored graph extraction and gleaning records and the vectors (entity and relationship ids are minted again from the
  names, as extraction mints them) and asks the model one summary, and one embedding, per entity or relationship over
  the summary threshold, every community's report (the report prompt cites sub-community reports now), with claim
  extraction on every unit's claims (one call per unit that states an entity), with the `intelligent` chunker each
  pre-chunk's boundaries once more (one fast-tier call each), and the extraction of a Korean, Japanese or Chinese
  corpus's re-chunked units. A record a build before #556 stored under other summary settings or `models` tiers is
  extracted again, and on an index built before #565 the reset costs a first build (the #565 prompts below).
- Stored communities keep positional names (`Level 0 Community 3`) until the next reset, which renames them and asks
  every report once more; later resets reuse the answers (#539).
- #640 claim statuses: claims stored before it keep the status the model wrote (`True.`, `Suspected`) until the
  reset, which asks every unit's claims again (above).
- Claims and report switches: with claim extraction on and the registry on, a namespace whose build record does not
  name claims (claims turned on after its build, or an incremental claims-off run since) is rebuilt once by its next
  run from its stored extractions, asking claims only of the units without a stored claim record (every unit after
  an incremental claims-off run of an earlier `main`, which deleted them). While a namespace holds other source
  scopes' documents, that rebuild, and a run turning report generation or claim extraction off for a namespace that
  holds reports or claims, are refused (exit 2): keep the switches the namespace was built with.
- Incremental runs may have stored a summary of a summary for an entity or relationship edited documents shared
  (#564, #589), also a run resumed after dying between its removal and its commit (#592), and a summary that kept
  the lines of a spelling a later run split off or lost those of a spelling a run folded in (#624), or the line of
  an edge a run's delta resolved under a spelling the stored graph keeps apart (#640), or the line of an edge of
  such a spelling stated in a unit beside the edge it kept (#644), or the line of a stored edge a delta's edge
  folded in: reset once to summarize from the lines (one call per such item over the threshold), or leave it.
- #565 changed the translation, description summary and gleaning prompts (gleaning re-keys every gleaned record,
  claims too): a reset translates, extracts and gleans every unit again, the cost of a first build; incremental runs
  use the new prompts for new and changed documents only. A reset also types untyped merges and re-cuts one-line
  `intelligent` pre-chunks.
- An index built before vector digests embeds its items once more on its next incremental run (#527); a build record
  written earlier has no community counters until the next full build (#540); the first incremental run of each
  namespace reads its stores once to record their schema annotations, with no model call (#488).
- Chunk sizes count tokens by default (`processing.chunking.length_unit: tokens`, sizes 250 / 2000 / 125 / 1200 /
  12500 / 125): a config that sets the sizes in characters must also set `length_unit: chars` (#460).
- `run-eval` results saved before usage accounting count in `answers_without_usage` / `answers_without_latency` and
  fail a `usage/*` or `latency/*` gate; results saved before #563 carry the earlier `graph_aware` scores, which
  `--from-results` and `--baseline-results` reuse: run them again to compare (#526, #529, #563).
- #577: `search.global_search.reduce_with_llm: true` no longer makes a reduce call and `evaluation.warm_up_query:
  false` no longer skips the warm-up (both warn); a run resumed across it finds no stage-cache entry
  (`fixing.enabled` keyed every stage), but the LLM response cache serves its model calls.
- #596 methodology profiles: a namespace ingested with `graph.community_detection.enabled: false` holds no
  `graphrag`: `local` is now refused there (`MethodologyNotIndexedError`, `run-rag` exits 2) where it answered
  without the report section, as are `global` and `drift`, while `naive` and `simple` still serve it (#607); `auto`
  routes among the strategies of `search.auto_routable_strategies` it serves (`mix` and `iterative` by default).
  Ingest with `graphrag` to use the others. A build record written earlier names no artifacts: queries take the
  namespace to hold every methodology whose artifacts a run of the configured `indexing.methodologies` builds (the
  default `[graphrag, lightrag]` holds `hipporag` too, #602) until the next run that writes the namespace records
  them, and that run rebuilds nothing. Default configurations run the same stages under the same stage-cache keys.
- #598 iterative routing: `auto` may now route a multi-hop question to `iterative`
  (`search.auto_routable_strategies` adds it): about 10 s more at the median and +$0.002 for the queries it takes,
  and a LightRAG-only namespace now makes a router call (between `mix` and `iterative`) where it made none. To keep
  the earlier routing, set `search.auto_routable_strategies: [local, mix, global]`; nothing is re-run.
- #599 RAPTOR: `raptor` can be selected (`indexing.methodologies`); without it nothing changes: no stage cache,
  extraction record or evaluation manifest is keyed by the new settings at their defaults, and the text units are
  stored as before. Adding `raptor` to a namespace builds its summary tree on the next run, or with `run-ingestion
  --enabled-stages summary_tree`, from the stored text units: no re-extraction, about one summary call per five or
  six text units on the default tier (the MuSiQue benchmark store's 3,318 text units: about 580 calls, $2-8 with
  Sonnet 5.5, $0.1-0.4 with `models.roles.summary_tree: fast`). A completed pipeline id re-run resumes at
  `indexing` as before. A tree built from a `main` checkout before #601 is summarized again by its next build (the
  summaries' length changed): as many calls as building it. `tree` retrieval scores saved before #601 rank a
  summary's lineage files above the passages; evaluate again to compare.
- #602 local ranking: `local` orders its text units by HippoRAG 2's PageRank by default
  (`search.local_search.text_unit_ranking: ppr`): answers can change. DRIFT's follow-up local searches keep the
  earlier order (`search.drift_search.text_unit_ranking: support`, #607). Nothing is re-indexed or re-run; each
  local query adds a text-unit search, a relationship kNN search, an edge read and one query embedding (about 0.1 s
  on the embedded stores), and without the relationship vector index the PageRank is seeded by the entities and
  passages alone. Set `search.local_search.text_unit_ranking: support` to keep the earlier order.
- #605 one index language: a namespace ingested with `processing.translation.enabled: false` and a `source_language`
  other than `target_language` was extracted, summarized and reported in `target_language`. Its extraction settings
  and stage caches now record the index language (#612), so its next incremental run stops before any model call where
  the analyzers differ (exit 2, `was built for other language settings`, the graph indexes' analyzers follow
  `source_language`) and otherwise extracts every document again (a WARNING names `index_language`); a re-run of a
  `--pipeline-id` does not resume from its stage caches either. Run one `indexing.reset: true`, which costs a first
  build (every unit extracted and gleaned again, every summary, report and vector made again). Any other configuration
  keeps its extraction records and indices; the community report prompt now names its language, so the next full build
  asks every report once more (one call per community), and later builds reuse them.
- `intelligent` chunking (the default) cuts a model chunk over `max_chunk_size` without pieces under
  `min_chunk_size` (#624): a reset re-cuts only the documents that had one, whose changed text units are extracted
  again (the boundary answers are kept); incremental runs cut new and changed documents so.
- With claim extraction on (`processing.claim_extraction.enabled`, off by default), the claim prompt changed (#624):
  the next run asks the claims of every text unit it extracts again (one claim call per unit that states an entity;
  the graph records are kept), a reset all of them. Stored claims keep their status until their claim is derived
  again: reset once for `disputed` statuses and the object-less claims an empty `<object>` dropped.
- #606 evaluation results: `run-eval` results saved before it record no `token_f1_tokens`: they tokenized by
  whitespace, so on a dataset with Han, Hangul or Kana text a default-normalization run is refused against them (exit
  2) until one side is scored again (an `official_squad` or `hotpotqa` run, or any run on a dataset without such text,
  still compares). Results saved from #606 until #613 record `script_aware`: their Korean token F1 dropped any one to
  three Hangul syllables after a gold word, so they are refused the same way. Their `abstention_statistics` left
  failed answers out (rate and recall over the completed answers), and pairwise length buckets are renamed (`<=0.67x`,
  `0.67-0.91x`, `0.91-1.1x`, `1.1-1.5x`, `>=1.5x`). `prepare-benchmark musique --unanswerable` without `--data-path`
  now also downloads the answerable split and draws the answerable questions from it (labelled `musique`); prepare
  again for that sample. Nothing else re-runs.
- #656 answer normalization: evaluation results of German, Spanish, French, Italian or Portuguese datasets saved
  before it scored exact match, token F1 and containment with English articles only: rescore them (`run-eval
  --from-results DIR --rescore`, no answer call; a span call per answer with `answer_span: extracted`) before
  comparing them with new runs.
- #656 A/A arms: `--arm` runs saved before it record no `arm.aa`, so a comparison rebuilt from them adjusts and
  gates an A/A arm with the others; run the arm again to mark it.
- #656 pairwise slots: differential pairwise results judged before it, in one answer order, favour the candidate:
  re-judge with `--from-results DIR --pairwise-judge` (two fast and four judge calls per pair).
- #607 rerank metering: a query's usage counts its rerank requests (`rerank_calls`, `rerank_search_units` under the
  `rerank` role and the rerank model's id), so `run-eval` with `evaluation.prices` gives no USD estimate until the
  rerank model has a price (`per_thousand_rerank_search_units`; 0 for a local cross-encoder). A price entry sets
  both token prices or the rerank price; one with neither, or one token price alone, is refused at load. Results
  saved before #613 record no `usage_schema`: a comparison against them gives no USD delta (a warning names them)
  until they are run again. Nothing is re-run.
- #608 stored translations: translations are stored from the first run after upgrading: that run still asks the model
  for every unit it translates, with the new translation prompt, so a reset of a translated namespace translates and
  re-extracts every unit once more (the cost of a first build; an incremental run only its new and changed documents),
  and later resets reuse them. Community report answers stored before are not found under the new key (the packed
  input): the full build after it pays that same report call per community that #605 names, once for both, and later
  builds reuse them. A graph with entities without relationships may lose its top community level at its next
  clustering (its reports go, no call is added, global search's `community_depth` cuts one level higher). A document
  with a paragraph longer than a chunk is cut otherwise when it is next chunked (a reset or an edit), and those chunks
  are extracted again. `graph_metrics` no longer holds `average_clustering` or `diameter`. A summary tree of more than
  100,000 text units now fails its stage (`indexing.summary_tree.max_leaves_in_memory`): raise it with
  `fargate_memory`. The tree stored before stays in the build record, so `tree` keeps serving the text units it covers
  (#612).
- #620 run directories: `run-eval` results land in `<outputs>/run_<timestamp>_<id>/`; scripts that read
  `<outputs>/evaluation_*` directly read the run subdirectory (the JSON output's `output_directory` names it), or set
  `evaluation.run_subdirectories: false`. A results directory that mixes runs of one strategy from several
  invocations (the earlier flat layout, filled by more than one `run-eval`) is refused by `--from-results` and
  `--baseline-results`: list the result files of one invocation, or add `--pool-runs`. Nothing re-runs.
- #620 run order: a `run-eval` comparison is answered interleaved, so one stopped part-way saves no run (all finish
  together); run `--run-order sequential` to complete an interrupted comparison by its missing strategies. With
  `--repeats N`, each repeat makes its own query extraction calls (fast model; one entity or keyword extraction per
  query and repeat instead of per query), and `repeat_stdev` can read higher than before on the same answers: it now
  includes the extraction's noise (`--repeat-extractions reuse` for the earlier numbers).
- #612 report generation off: a namespace built with `graph.community_detection.report_generation.enabled: false`
  holds `graphrag` again, so `local` answers on it (refused since #603); `global` and `drift`, which read the
  reports, are refused naming the switch. Nothing re-runs.
- #617 image and IaC hardening: the data-plane image has no AWS CLI and no uv, and its venv and `/app` are read-only
  to the app user, who writes only `/app/cache`, `/app/outputs`, `/app/logs`, `/tmp` and its home: a derived image
  that runs `aws` or `uv`, or a command that writes elsewhere under `/app` (`run-prompt-tuning`'s default
  `./tuned_prompts.yaml`), installs its own or writes under one of those. `aws.opensearch.use_iam: true` with a
  username or password and a negative `fusion_weights` value are refused at load (they were ignored or failed later):
  drop the setting the load names. CDK: the next deploy turns on the cache bucket's S3 Bucket Key with `use_cmk` (new
  objects only, no re-encryption; fewer KMS requests), tags the ingestion tasks and grants the state machine
  `ecs:TagResource` on them; an `env_name` too long for the bucket or guardrail name now fails the synth. Nothing
  re-runs. With `neptune_audit_log` on, the stack's audit log group is `/aws/neptune/<cluster id>/audit`, where
  Neptune writes (it was `/aws/neptune/cluster/<cluster id>/audit`): if Neptune already created that group itself,
  copy what you keep and delete it (`aws logs delete-log-group`) before the next deploy, which fails on an existing
  group otherwise.
- #618 community hierarchy and report references: stored communities and reports stay as they are until the namespace
  is clustered again. Its next full build (`indexing.reset: true`) keeps the level-0 communities and changes the
  levels above them where a community was split (it is now the parent of its pieces, so the hierarchy can be a level
  deeper and a `community_depth` cut maps other reports), and asks every report once more under the new report prompt:
  one report call per community and its embeddings, the report stage of a first build (no text unit is extracted
  again); later builds reuse them. An incremental run clusters and reports its own communities the new way (#618).
- #627 citations: answers now cite their context with `[n]` markers (`search.citations.enabled`, on), so answer texts
  and the LLM judges' scores differ from earlier runs (`answer_match`, `graph_aware`, the `ragas` and `assertion`
  judges and the pairwise judge read the words without the markers): compare
  runs of one setting, or set it `false` for the earlier context and prompt. `global` and `drift` answers no longer
  carry `[n]` markers or `RAGOutput.citations` by default, and their answer prompt drops the "cite where possible"
  instruction: set `search.citations.strategies: {global: true, drift: true}` to cite there again (with the plain
  citation instruction). A `run-eval` comparison of `global` or `drift` against the other strategies, or against a run
  saved before this change, warns that the answers differ in citing; a saved run without `citations.strategies` in its
  manifest is read and re-scored as citing in every strategy, as it did. Pages and relative paths are stored with the
  text units of documents indexed from this release on; to add them to an existing namespace, re-ingest it
  (`indexing.reset: true`): chunk boundaries and text-unit ids do not change, so the extraction store's records are
  reused and the cost is the embedding and indexing of the text units.
- Ingestion output floors add the thinking budget of the effort a call runs at, not always the `high` one (8192): a
  call on a fast-tier role (`translation` by default) or under `aws.bedrock.ingestion_effort` asks for another
  `max_tokens`, so its LLM response-cache entries miss once and a re-run of that stage pays its model calls again;
  extraction-store records are reused (they are keyed by the effort, not by `max_tokens`).
- A `custom_prompts` override of `query_rewrite_*` (#212) should answer `{"question": ...}`, or
  `{"question": "[CANNOT_REWRITE]"}` to keep the question as asked (*Changed*): another answer costs one
  output-fixer call per follow-up.
- #616 MCP `kg_answer` returns its answer and abstention fields first, then by default only the records the answer
  cites (`records: cited`; every source when it cites none, `records_kept` says which applied): an agent that read
  every source the answer model saw passes `records: all`. Nothing re-runs.
- #661 filters: on a graph store, filter an entity by its own extracted attribute as `attributes.<key>`, not
  `attr_<key>`, which now filters by document metadata on every store (a graph matched it against the entity's own
  attribute). A `name` filter needs the whole name (`name.keyword`), and a filter on analyzed text (`description`,
  `text`, `summary`, ...) or on the seed properties raises `InvalidFilterError`: filter by an exact field instead.
  Nothing is re-indexed.
- The removed `auto_resolution` keys keyed the community detection stage and the `run-eval` manifest's
  `retrieval_config_sha256`: a resumed `--pipeline-id` runs Leiden, indexing and the summary tree again (the reports
  come from the extraction store without a model call), and runs saved before pool with new ones only under
  `--pool-runs`.
- Languages: a Hindi, Arabic or Urdu document with a paragraph longer than a chunk is cut after `।`, `؟` or `۔`
  now, so a reset re-chunks it and extracts its text units again (an incremental run only its changed documents);
  names with Devanagari or Thai vowel signs may resolve otherwise on that reset.
- Token estimate: a Russian, Greek, Arabic, Hebrew, Hindi or Thai corpus is estimated at 1.7-2.7 times the
  tokens; with `length_unit: tokens` a reset re-chunks it and extracts it again, and the next run asks again the
  description and tree summaries whose input now reads over or under their budgets (`chars` re-chunks nothing).

### Added
- A query reports every step it answered without in `metadata["degraded"]` (each `step`, `reason`, `error_type`;
  `degraded_error` stays the first error type): a store read a strategy absorbed (simple and naive reported a clean
  empty search), global's rating and map calls, DRIFT's and iterative's model calls, and the chain's
  `processing.ignore_errors` fallbacks (auto's router, the follow-up rewrite, query processing, the context budget),
  from one per-query ledger (`DegradationLedger`; a failure recorded alike, as by a retriever on each of its calls, is
  one entry). A failed findings-lineage read of a strategy whose answers do not
  cite (global and DRIFT by default), or of the documents of the answer's graph citations, is listed in
  `metadata.citations_unresolved` instead, in the same shape. `run-eval` records `degraded_steps` per answer,
  `degraded_step_counts` and `degraded_queries`, which `--max-failure-rate` counts. The answer view (`AnswerView`)
  carries them with the class, type and message of an absorbed error (`degraded`, `degraded_error`,
  `citations_unresolved`, `error_class`, `error_type`, `error_message`; a search without an answer too): the
  console's Ask page shows a partial answer and unresolved citation reads as such, naming the steps in the page's
  language, MCP `kg_answer` and `kg_search` return them after the answer, and `run-rag` prints them (and its JSON
  document holds them).
- `ModelUnreachableError`: a model server that cannot be reached is named with its provider kind, `base_url` and how
  to start it (`ollama serve`, the models to pull), the one server the failed connection was made to when its
  transport says which; a bedrock one by its region's endpoint (not a `base_url` the local preset left), and a model
  that needs an inference profile in a region whose Bedrock control plane cannot be reached (one Bedrock is not
  offered in) is refused with it, naming the region, not with advice to grant ListInferenceProfiles. `run-ingestion`
  raises it at its embedding probe, before any extraction (it retried for
  minutes and ended with "produced 0 outputs"); a query raises it at once, without the transient retries' backoff
  (the error answer under `ignore_errors`, which no fallback absorbs), and `run-rag` exits 1 without a traceback.
  `ErrorClass` and `classify_error` name the class of a failure, which every surface maps: the CLIs' exit codes, the
  MCP server's caller messages and the console's error kind, also of an error answer (`metadata.error_class`). One
  rule (`shown_error_text`) decides the text each surface shows: an MCP caller sees a refusal's and the deadline's,
  the console all but a `failure`'s, also for an error answer, in the history and a strategy's reason; the hidden text
  is logged as a digest, in full at DEBUG, under the `query_id` every Ask event carries. A
  malformed filter value (a null, an empty or nested list) is `invalid_filter` with one message on every surface,
  `run-rag` naming the flag it came from.
- `run-eval` comparisons adjust for the many deltas they read: every paired delta has a sign-flip randomization
  `p_value` (exact on few pairs), and `multiplicity` Holm-adjusts them in families: a primary metric declared in advance
  (`--primary-metric`, `evaluation.primary_metric`, default `answer_match/answer_contains`) over the compared strategies
  only, every other metric, the cost measures and the pairwise judge's criteria (`pairwise`, each a sign-flip `p_value`
  of its per-query scores against a 0.5 win rate), each with `adjusted_p_value` and a simultaneous
  `adjusted_ci_low`/`adjusted_ci_high`. `--arm` runs against their own base runs form the same families apart
  (`arm_primary`, ...), and closed-book and A/A arms (`arm_roles`) are in none: they bound prior knowledge or measure
  the noise floor, and widened the other tests' adjustment. On simulated A/A comparisons ten unadjusted metrics showed a
  difference on noise in 30-40% of them, the Holm-adjusted family in about 5% or fewer. Each family reads at least 20 x
  tests / alpha resamples (`multiplicity.families.<f>.resamples`; `evaluation.resamples` sets the base, 2,000): the
  Monte Carlo p-value is never below 1 / (1 + resamples), so with a fixed 2,000 a family of 100 or more tests (15
  strategies x 7 metrics) could not reject at 0.05 however large the difference, and its simultaneous intervals read
  their tails from a fraction of one resample (#639). A family's tests of one size draw their resamples once for all of
  them (the same values; 120 tests over 300 queries adjust in 4.5 s instead of 25 s), holding at most 25 million
  resampled means at once (a group of tests at a time past it, the same values again), and the console's paired-delta
  help names the families' resample counts (#645, #646). `--fail-if` reads the four new statistics, and the tables print
  `Holm p` (#620).
- `run-eval --pairwise-repeats all` (`evaluation.pairwise_repeats`) judges every repeat's answers, repeat r against
  repeat r, at the judge's calls times `--repeats`; each query's repeats are averaged before the queries and the win
  rate's interval resamples queries. The default still judges the first repeat (#620).
- Document citations (#627): the answer context numbers its evidence sections `[1]`, `[2]`, ... (passages, entities,
  relationships, claims, reports, summaries) in every strategy, and global search's key points and DRIFT's
  intermediate answers one section each, with the text units and documents of the reports (or the local context) each
  was written from, as MS GraphRAG's reduce cites `[Data: Reports (...)]`: a report's are those of the entities and
  relationships its findings cite, read by id in the query's namespace without the caller's filters (the citation
  applies them to the units; its community's membership only for a report stored without findings, whose cited records
  are all gone, or whose read failed, reported as the search's `degraded_error`; a GraphRAG-only namespace has no
  relationships index and cites the entities), and a cited point names those documents even when the evidence budget
  left its reports out of the context; it stays model-written (screened, never a source) (#635, #643). The report
  sections of `local`, `global` and DRIFT cite the same lineage (`findings_text_unit_ids`), so a report and a point
  written from it name the same documents. The answer prompt (concise, comprehensive or a `custom_prompts` override)
  asks the model to cite them with those markers, ASCII in every answer language, in the same words for every
  strategy. Citations are selectable per strategy: `search.citations.strategies` is merged over the default `{global:
  false, drift: false}` and an entry wins over `enabled` either way; `auto` follows its route and `iterative` its base
  unless it is named itself. On 50 sensemaking questions the pairwise judge preferred the uncited `global` and `drift`
  answers on comprehensiveness (0.68 and 0.75, Holm-adjusted), and a "cite where possible" instruction for them won
  none back and cost `global` directness, so it is gone ([evidence](docs/concepts/defaults-and-evidence.md#citations));
  `{global: true, drift: true}` turns them on with the plain instruction. A strategy that does not cite gets an
  unnumbered context and no citations, and MCP `kg_answer` and the console show no markers for it.
  `RAGOutput.citations` lists one `Citation` per number: whether the answer cites it, its documents
  (`CitedDocument`: document id, file name, path relative to the corpus root, pages), text units, chunk id, title,
  seed-graph provenance and IRI; a graph section names the documents of up to `search.citations.lineage_units` (10) of
  its text units that its query's suffix and filters let through, read in batched fetches (an excluded or another
  tenant's document is never named; the next units fill its place, in at most four reads), alongside the answer call.
  A number the context did not show is reported in `metadata.unknown_citation_markers`, never as a citation (a marker
  has at most three digits: a bracketed year such as `[2020]` is text, and sections past the 999th get no number); a
  bracketed number in retrieved text (a footnote `[2]`) reads `(2)` in a numbered context, so an answer copying it
  cites no section; a blocked answer has none. Earlier answers reach the follow-up rewrite without their markers.
  `CitationMarkerScanner` reads the markers from streamed chunks; MCP `kg_answer` records carry their `citation`
  marker and `cited`, and a cited key point or intermediate answer is a record of its own (`key_point`,
  `intermediate_answer`) with its citation's documents and their text units. The document converter keeps where each
  PDF page starts and text units store `page_start` / `page_end`, `relative_path` and `document_id` in their
  attributes (ids and texts unchanged).
  `run-rag` prints the cited sources and its JSON output carries every citation. The retrieval evaluator adds
  `citation_precision` and `citation_recall` against `reference_sources`, each cited citation weighted by its files (a
  graph section of ten lineage files counts a tenth per reference file, not 1 when any matches), and
  `citation_precision_passages` over the cited passages alone, for the answers of a strategy that cites; the run
  manifest records `citations.enabled`, what it resolved to per strategy (`citations.strategies`) and the scoring, a
  comparison warns when its runs' answers differ in either, and `--rescore` reads each strategy's answers as they
  were written. The pairwise judge, `graph_aware`'s answer coverage
  and `answer_length` read the answers without their markers, as `answer_match` does ([Design
  §7.1](docs/design.md#71-document-citations), [query](docs/guides/query.md#citations)).
- `RAGInput.history` (#627): a stateless caller passes the conversation as `{role, content}` turns, which the
  follow-up rewrite reads where it reads memory otherwise, bounded to `memory.max_messages_per_conversation` turns
  and `memory.max_history_tokens` (4,000, estimated) and screened by the input guardrail like the query (a masked
  turn is used masked, a blocked one dropped); not with `use_memory`
  ([Design §7.2](docs/design.md#72-caller-supplied-conversation-history)).
- A read-only MCP (Model Context Protocol) server, opt-in through the new `mcp` extra and the `run-mcp-server` console
  script (#616): five tools serve one index namespace to agents (`kg_search`, `kg_answer`, `kg_get_entity`,
  `kg_neighbors`, `kg_describe_schema`), each annotated read-only, over stdio or stateless streamable HTTP (loopback
  by default; another address needs `--allow-remote`, and the server authenticates no caller). Results share one
  chunk-oriented record (chunk id, text, score, source document id and file name, cited entities with their IRIs,
  seed-graph provenance; a text record's document id as its text unit stores it; a structured query's
  `query_result` with its table up to 6000 characters and the entities it returned, by id and name); a graph
  record's documents are the files of its text units the caller's filters pass, read as the chain's citations read
  them (`text_units.fetch_text_units`). `kg_answer`
  returns the answer first, then by default only the records it cites (`records`: `cited`, `all`, `none`; the first
  `mcp.uncited_records`, `records_kept: top`, when it cites none; `all` lists the model-written sections too), and
  takes the caller's conversation as an optional bounded `history` for a follow-up question (`RAGInput.history`; the
  server keeps none) (#635, #643). The namespace is fixed at start (`--suffix`,
  else `index_value`) unless `mcp.allowed_namespaces` lists others; `mcp.tools`, `mcp.strategies` and the
  `mcp.max_*` bounds limit what a call may ask and costs (`mcp.strategies` binds the chain's new
  `allowed_strategies`: `auto` routes, and falls back, only within it, and is refused before any model call when the
  namespace serves none of it); every call runs under `search.query_timeout_seconds` (a query past it times out in the
  chain; a `kg_answer` past it, the wait for a call slot included, is one query in the query metrics, its error states
  the time the query had after that wait, and every failed call's error names its `query_id`) and returns its model
  `usage`.
  `kg_get_entity` matches a name folded as local search's seeds are.
  The graph tools read the stores through the chain's retrievers and make no model call, and check the namespace
  first, as a query does (one nothing was ingested under logs no retrieval failure per call; its error names only the
  served namespaces that hold an index: `IndexNotFoundError.ingested` holds the store's, out of the message, which
  `run-rag` and the console add); they look names, IRIs and
  ids up in NFC (and a name again in NFKC), as search composes a query. Over HTTP only POST is served (405
  otherwise), and on any loopback address the `Host` and `Origin` headers must name it or a loopback name (421/403).
  `build_mcp_server` and `build_mcp_app` (package root; the latter the stateless ASGI application, its
  `Host`/`Origin` checks on with `allowed_hosts`) mount the same server in a host's application; neither changes the
  chain given. Under `processing.ignore_errors` the error answer names its error in `metadata.error_type`. A tool
  error names its error class in brackets (`[store_unreachable] ...`), so an agent tells an outage to retry
  from an argument to fix; an unknown argument is refused (`additionalProperties: false` in every input schema;
  `kg_neighbors` with `depth` ran with the default `max_hops`), and a refused one is named on one line
  (`[invalid_argument] top_k: ...`), not with pydantic's text. Guide: [MCP server](docs/guides/mcp.md).
- Structured graph queries, opt-in and unmeasured (#630): the `structured` search strategy answers counts, rankings,
  lists, paths between two named entities and seed-entity properties from a query the graph store runs. One planner
  call (`models.roles.graph_query`, default tier; `custom_prompts.graph_query_*`;
  `search.output_ceilings.graph_query`) writes the question as a closed JSON plan over the graph's schema profile
  (declared types plus a sampled profile of what the suffix holds), never query text, its names and values in the
  index language whatever the question's; code validates it (one repair
  call with the refusal), links the names it mentions through the hybrid entity search (a name without a name match
  needs a lexical hit whose name holds every word of it, legal forms aside, Han, Hangul and Kana by character pairs
  and a word spelled alike past `processing.similarity_threshold`, so an absent entity that shares one word with a
  stored one links nothing and falls back; names compare folded at query time as local search's seeds do), compiles
  it to Gremlin bytecode (Neptune,
  Gremlin Server; each branch of a hop range ends in its own `simplePath()`, since Neptune ignores one after a
  `union`, and a fixed length walks one chain without a `union`, whose one-branch form Neptune rejects) or
  parameterised SQL (the embedded graph) scoped to the query's suffix label, checks the compiled
  form against a read-step allowlist (typed arguments only: no lambda) or a SQL checker backed by a SQLite authorizer
  (each alias's label restriction a top-level conjunct, no `NOT`, `IS`, `CASE` or outer join),
  and runs it read-only under a server-side time limit; every store cuts its page in the plan's order, so rankings and
  top rows are exact, and groups an integral float with the int it equals (5.0 with 5). The result table, the entities
  and paths it names (with seed provenance) and their passages are fused (buckets `structured_query_result`,
  `structured_entities`, `structured_relationships`, `structured_text_units`, `structured_text_hits`), the table
  numbered `[n]` like any evidence section and its citation naming the documents of its evidence rows (the units most of
  them cite first, as `local` orders its text units, ranked on a worker thread); counts are exact unless a document
  filter or seed-property condition makes code check up to `max_scan_rows` matches ("at least N" past it), and a
  count cites its first matches
  as entities, a minimum or a maximum the entities holding it and groups by a property their listed groups'. Filter keys
  are checked against the fallback that would run too. A count of 0 or a "no" over a string
  value no vertex holds (misspelled or translated) is no answer (`unknown_value`); a failed planner or store call and a
  plan still no JSON after the repair (`unreadable_plan`, error type `ModelOutputError`) are a degradation of the
  query (`metadata.degraded`, step `structured_query`), a designed fallback (`refused_plan`: a plan the checks still
  refuse) is not. A stored name or a value starting with `~` (a Gremlin hidden token) is refused at validation with a
  WARNING, not as a compiler bug; a type the sampled profile missed is refused saying so, and a count over a symmetric
  `both` pattern says it counts each pair twice. Without a structured
  answer the query runs `search.structured.fallback_strategy` (`local`) and records why in `metadata["structured"]`;
  `mode: augment` runs it beside the graph query. Served by every namespace holding the graph, on every graph
  store (refused on one without it, a `raptor`-only one, naming the methodologies that build it: graphrag, lightrag,
  hipporag); `auto` routes to it only once it is in `search.auto_routable_strategies`. With the output guardrail on, the
  model-written plan text is screened wherever it is returned: the search and answer metadata, the result table and
  the query-result source the console, MCP and `run-rag` JSON show (#635). `GraphQueryPort` is exported for custom graph
  backends, and `search.token_manager.type_budgets.query_result` sizes the result's context share (docs/design.md
  §6.6, [guide](docs/guides/structured-queries.md)). `run-eval`'s rank metrics put a query result's lineage files
  after the passages', as for every graph source (`SectionType.lineage_attributed`).
- `prepare-benchmark structural [--seed N] [--size small|medium|large]` (#630): a generated, never committed,
  procurement world for the `structured` strategy: a JSONL seed graph (`country`, `founded`, `employees`; `SUPPLIES`,
  `MAKES`), a document per vendor and buyer (part of those facts, and a chief executive only text states), the schema
  and seed config, and `eval_data.json` with count, ranking, two-hop, shared-buyer, yes/no, numeric and text-only
  control templates (`category`), absent-entity negatives, Korean and Japanese variants and a `large` size past the
  scan cap, each graph gold answer computed by the reference executor from its plan (`metadata.gold_plan`). `run-eval`
  keeps each answer's `structured` run record (`strategy_records`) and reports `structured_statistics` (status,
  fallback reasons, valid-plan, repair, truncation and exact rates), per arm under a comparison
  ([guide](docs/guides/benchmarks.md#structural-benchmark)). Its items say how `answer_match` reads them:
  `metadata.answer_type: number` matches when the answer's first line (the extracted span, with `extracted`)
  writes the gold number anywhere: digits, number words with their scale words, Korean native, Sino-Korean and Han
  numerals with their multipliers (十二, 一万二千, 만 이천, 一千零一; 1만 2천, 3万, 1.5万 and 3,000万 for digits), 两
  and 兩 among them, before a counter such as 곳, 군데, 가지, 개사, 대, 社, 台 or 円; list enumerators, citation
  markers and ordinals (두 번째, 三つ目, 第三) are no numbers. A gold of 0 matches a statement of none ("not ... any",
  "not one", "not a single", 한 곳도, 一社も, 没有, いません) that writes no number the question does not; which
  number is the count is left to the LLM judges. `set` needs every one of `metadata.answer_items` in any layout
  and, with `metadata.answer_candidates` (every vendor), no other candidate in the part that answers (the extracted
  span, else the first line and the list right after it), so listing them all is no match and a later "Delta is
  fourth" no pick, and `metadata.decline_is_correct` scores a decline of an absent vendor as right; the localized
  counts carry 3곳 / 세 곳 and 3社 / 三社 aliases (#639, #645). `structural-config.yaml` sets
  `evaluation.answer_span: extracted` (EM and F1 on the short span: one fast-model call per scored answer) (#645).
- A local web console, opt-in (the `console` extra, `run-console`; #631, #634): ask with a strategy picker (and how
  `auto` chose; an empty namespace leads to Ingest), the answer streamed as the answer model writes it, its citation
  markers `[n]` linked to the sources they cite, follow-ups sent with the page's conversation (`RAGInput.history`),
  and each source the answer read on a provenance trace back to its passage (a claim's too: the API marks each
  source `stated_by_passages`), file, seed graph and IRI and into the
  graph; ingest a workspace folder or an upload with a methodology profile (starting from what the namespace's build
  record holds; a run that would drop a held methodology for every corpus in the namespace starts only once
  confirmed), with live stage progress, the run's WARNINGs (a run that extracted no entity flagged; one whose
  warnings advise a rebuild offers it), a rebuild of the namespace for one run (`--reset`, one job: it asks
  no integrity question, nor does the run after it; with the doc-status registry on, nor does a run after files
  were added, edited or removed; a question names its cause in the page's language; an unexpected failure is
  named by its type in the page's language, as on Ask, on the Ingest and Evaluate pages) and a stop the pipeline
  checkpoints;
  run and compare evaluations (progress per answer;
  paired deltas called by their
  Holm-adjusted p-value with the family's simultaneous interval and the primary metric marked, falling back to the
  interval for older comparisons; gates, cost, declines, win rates by answer length, each metric described on hover,
  and per question every strategy's primary-metric score, its win, tie or loss and the answers side by side, a
  question marked unanswerable read by the share of its repeats that declined) and open saved runs; explore the
  namespace's graph, built from the stores (one provider bundle per config) when the Graph page opens and no export
  shows them, as no console job exports one (each export named by build time, namespace and run, a replaced one
  marked outdated; without one, the page says why: nothing ingested, no build record, or the export off; a build
  that failed is said over the newest export, still marked against the build record, and names what failed: the
  config read, a store setting refused, the stores or the export folder; search,
  neighbourhoods, communities, degree, schema conformance, seed versus document evidence); a dashboard of the
  questions and jobs run through it (time, tokens, cost per strategy, model and role; a question refused as asked,
  as on an empty namespace, counted apart from the errors and, like a cancelled one, left out of every time and of
  the decline rate, and of the strategies' questions; a failed one, which could not decline, out of the decline
  rate too; the Questions figure says so when one was refused); and edit the
  config file with validation, a diff before saving, a confirmation before a provider endpoint or a file or directory
  path changes (every config key that names one), each save logged (the key paths of the endpoints and directories it
  changed, never values), and secrets never shown or written. Jobs run the unchanged
  `run-ingestion` and `run-eval` in child processes. It binds `127.0.0.1` (another address needs `--allow-remote`),
  requires a per-launch access token, refuses paths outside its directories, cross-site requests and uploads of a
  file ingestion does not read (another type, or hidden) or naming one path as a file and a folder, writes an
  upload all or none (a refused one leaves no folder) and atomically (a temporary file 0600 until the rename, a
  re-upload keeping the replaced file's mode; a name past its folder's limit is refused up front, `path_refused`),
  names an error by its class (`ErrorClass`; `error_class` in every API error, with the class's HTTP status, and Ask
  error event; `invalid_argument` for a request it refuses, `store_unreachable` a 503; a `failure` said in the
  page's language with the query and trace ids its log lines carry), and loads nothing from another host. The web client
  (`console/web/`, Vite, React, TypeScript) is in English and nine more languages, in a light and a dark theme (the
  system's unless one is chosen in the top bar), set in Pretendard (Pretendard JP for Japanese, JetBrains Mono for
  figures; self-hosted, SIL OFL), with a force-directed canvas graph (laid out warm from the server's packed layout
  with a weak pull to the centre; labels in screen pixels, the focused node's and its neighbours' first, at the first
  clear side of each node, inside the canvas and over no drawn node (else over less connected ones only, so a dense
  centre's hubs are named), up to a share of the canvas; the rest dimmed,
  edges fading as they multiply, nodes edged at 3:1 in the light theme; the 600 best-connected entities
  drawn and sent whole, the rest by name, found by search or in a paged table and read on demand; a file read once
  per version; user content whose dominant script, counted in words, is not the page's marked with its `lang`, so
  a Korean or Japanese sentence quoting English names is), to the brief in `console/web/DESIGN.md`;
  `console/demo/demo.py` prepares a synthetic corpus of
  the formats the core install parses (multi-page PDFs, whose citations name their page, Markdown, HTML, CSV, JSON
  and text), a dataset and a config (kept on a restart, `--reset-config` to write it again) for fake, Ollama or
  Bedrock models, and stops before it writes anything without the `console` extra, the built web client, or the
  `local` extra the fake and Ollama models need, or with a `UKR_CONSOLE_TOKEN` under 16 characters; a SIGTERM to it
  stops its console ([Console](docs/guides/console.md)).
- `run-ingestion --confirm-integrity` answers only the question of a run that resumes a pipeline id whose settings
  changed or whose cache is incomplete (#631); the question names which: a loading setting, a stage's settings or
  cache, or a corpus that changed with the doc-status registry off. A `--reset` (`indexing.reset`) run asks none
  and logs the stages it recomputes at INFO. Nor does a corpus that changed under an incremental pipeline id, or the
  run after a reset (or after the rebuild an added methodology makes), which is treated as one: the delta decides
  what is processed, so with a downstream setting changed too every document is processed again without asking,
  while a changed loading setting still asks. Run metadata saved on a `main` checkout before the loading settings
  key, or by a reset run while that key still held `indexing.reset`, asks once after a corpus change.
- `GraphRAGChain.ainvoke(on_answer_chunk=...)` hands the answer's text chunks to a callback as the answer model
  streams them (the output, its citations included, is that of an unstreamed answer), and an `auto` query's output
  carries `metadata["routing"]` (how the strategy was chosen, among which candidates) (#631).
- `GraphRAGChain` and `DataIngestionPipeline` are context managers (`with`, and `async with` for the chain, close
  them).
- RAPTOR summary tree, opt-in (#599): on 100 MuSiQue multi-hop questions, one repeat, `tree` answered about 8
  points of `answer_contains` above `naive` (unadjusted interval) and well below the graph strategies
  ([evidence](docs/concepts/defaults-and-evidence.md#raptor-summary-tree)). The `raptor` methodology adds a
  `summary_tree` ingestion stage after indexing that clusters the stored text units by their vectors (numpy k-means
  by default, RAPTOR's Gaussian mixture with BIC as `algorithm: gmm`; PCA in place of UMAP), summarizes each
  cluster bottom-up in the index language (`models.roles.summary_tree`, `custom_prompts.tree_summary_*`) and swaps
  the rebuilt tree into its own index (`indexing.opensearch.summary_nodes_index_prefix`); a cluster whose children
  are unchanged reuses its summary. The tree is built again when a text unit's id, text, translation or document
  filters changed (a reset after re-filtering or re-translating the same units kept the old tree, its nodes' old
  filters passing queries filtered by the old value), over the translations with their own token counts (#624).
  Each summary is asked for the words (characters for Japanese, Chinese and Korean) 70% of its token budget
  (`max_summary_tokens`) holds at the token counter's rate over the cluster's texts, as Claude Haiku writes about
  1.4 times the length asked (at 90%, 70% of the summaries were cut), and one still over the budget keeps its whole
  sentences within it (#601, #626). `run-ingestion --enabled-stages summary_tree` builds the tree under the
  pipeline id that built the namespace even after an upgrade changed the earlier stages' cache keys, running none of
  them and probing only the indices the namespace lacks (#601). `raptor` alone runs no graph stage. The `tree`
  strategy (`auto` routes to it only on a `raptor`-only namespace) fuses BM25 + kNN searches of the text units and
  of every level of summaries, plus the summaries and passages citing the entities a raw-query search finds where
  the namespace has an entities index (buckets `tree_text_units`, `tree_summaries`, `tree_graph_summaries`,
  `tree_graph_text_units`), reranks them together, keeps `max_nodes_per_level` summaries of a level and expands each
  to `expand_children` of its passages; a summary is reported with its lineage, keeps a document filter only when
  all its documents share it, and goes, with every summary above it, when one of its text units is removed (also
  one it lists as a child past its lineage cut, in a removal and a full build's sweep alike). Under a filter key
  the text units store and the summary index does not (`community_ids`, `source_kinds`; not an entity key, which
  leaves both unfiltered alike, #613) `tree` reads no summary (`metadata.summaries_skipped_for_filters`)
  where it returned them unfiltered, the graph buckets run where the queried namespace holds the entities index
  (not where the config would build one), and their text units are the best-weighted that pass the filters (#607).
  Settings: `indexing.summary_tree`, `search.tree_search`, `search.token_manager.type_budgets.summary`; the
  `VectorIndexer` port gains the summary-tree methods (each with a "cannot" default). Differential tests against the
  original code ship with recorded fixtures. The build record keeps naming a live tree while a run rebuilds it (the
  summaries citing removed text deleted first, which marks the tree record `pruned`, so the tree is rebuilt over the
  same text units too; a FAILED document's retry that writes its text units back as the same leaves does not delete
  them (its commit replaces them) and keeps their summaries, asking for none, also when the run dies before the
  write-back under `refresh: on_reset`), so `tree` is served during and after a write run, and is refused
  only once a tree build fails; a full build without `raptor` deletes the tree's indices; a partial tree is built
  again under `refresh: on_reset`; the leaves' vectors are read as float32 arrays (about 15 KiB per leaf read instead
  of 40-60 KiB, about 50 KiB at the build's peak) and `max_leaves_in_memory` is checked before they are read, at a
  default of 100,000 (about 5 GiB; 200,000 did not fit the 8 GiB task) (#608). The leaf digest that tells whether a
  tree is current reads the texts a page at a time and keeps only their ids, attributes and text hashes
  (`VectorIndexer.scan_text_unit_pages`) (#640); the port's default pages a store's `scan_text_units`, so a store
  that implements only that one still builds the tree (#644). Several trees (`partition_by`, `scope: document`) are
  read and built a batch of at most `max_leaves_in_memory` leaves at a time, each batch reading its own text units by
  id (`VectorIndexer.read_text_unit_fields`), where every tree's vectors were held at once. Failed summaries and, with
  `refresh: on_reset`, the text units no summary covers are EMF metrics (`total_tree_summaries_failed`,
  `total_tree_uncovered_leaves`) on the CDK dashboard's "Summary tree (EMF)" widget (#603). See
  [ingest](docs/guides/ingest.md#a-raptor-summary-tree-opt-in) and
  [Design §6.5](docs/design.md#65-raptor-summary-tree-raptor-tree-opt-in).
- Methodology profiles (#596): `indexing.methodologies` (default `[graphrag, lightrag]`, what one ingestion built
  before) selects what ingestion builds, so a LightRAG-only corpus (`[lightrag]`) runs no community detection and
  makes no report call. On the CDK stack the `methodologies` context key sets it on both task definitions, so every
  state-machine run builds the profile (#603). The build record names the artifacts and methodologies a namespace
  holds; a query whose strategy reads what the namespace does not hold fails before any model call, naming what it
  holds and what adding the methodology costs (for `raptor`, the tree alone, with the `run-ingestion --methodologies
  ... --enabled-stages summary_tree` command that builds it) (#609, #629); an `--enabled-stages` stage no selected
  methodology needs (`summary_tree` without `raptor`) stops the run before any model call (exit 2), naming the
  methodology to add to `indexing.methodologies` (#629); `run-eval` refuses one before its first answer (exit 2, as
  `run-rag`) (#613), and `auto` routes only among the strategies it serves. A failed read of the record serves that
  query by the config and is not cached (#619). `GraphRAGChain.aread_build_record(suffix)` and `document_retriever()`
  are public (#619). Adding a methodology to an incremental namespace rebuilds it once from its stored extractions
  (only the added model calls are new); removing one stops maintaining its artifacts without deleting them, and the
  next run records them gone, one with no document change too (in every suffix its documents hold, which the
  registry's diff reads, `DocumentDelta.unchanged_suffixes`, rather than a second read of the records (#644)); while
  the namespace holds other source scopes' documents, a run (`insert_documents` and `delete_documents` too) that
  would drop a methodology it holds for them is refused before any model call (exit 2), naming the scopes and the
  ways out (the namespace's methodologies, a namespace of its own, a reset), as one that would add a methodology by
  a rebuild is, and so is one whose switches would stop building the reports or claims it holds
  (`report_generation.enabled: false`, which keeps `graphrag` for `local`, or claim extraction off), naming the
  switch (it passed, and its record dropped them for every scope, so turning the switch back on was refused and
  `global` refused for all); for `raptor` alone the refusal says adding it back needs no rebuild, its tree being
  built from every stored text unit; the build record names the source scopes it holds (`source_scopes`, absent
  from older records), so a query's refusal advises a rebuild only where one is allowed (#642); a reset to fewer
  methodologies keeps the extraction records, so adding one back extracts nothing again (#626), and so does any
  reset that builds nothing from them (`raptor` alone, a second time too) (#640); a reset prunes only the kinds of
  record it produces, so the report answers stay through any number of resets without `graphrag`, and the claim
  records through any number with claims off (the second such reset dropped them, and adding them back asked the
  model again), and so do incremental runs with claims off (they deleted the claim records of every unit they
  extracted again); claim extraction turned on for a namespace without claims rebuilds it once, as an added
  methodology does (an incremental run extracted them for its delta alone and its record never named them, so
  `local` did not read them); the `VectorIndexer` port gains `extraction_record_keys`, whose "cannot" default keeps
  every record (#644). Every strategy class declares
  `BaseSearchStrategy.methodology` (`iterative` reads its base's), and one that reads less declares its artifacts
  (`StrategySpec.required_artifacts`): `naive` and `simple` serve every namespace that holds the text units, and
  `simple` sweeps only the indexes it holds (#607). A filter key is checked, after the methodology check, against the
  indexes the strategy reads that the namespace holds and a run of the config builds, so a key only an absent index
  declares (`type` on a `raptor`-only namespace) is refused (`InvalidFilterError`) instead of being dropped; the
  default sweep and the optional indexes a strategy reads (claims, relationship vectors, reports) follow the same
  artifacts (#613). `hipporag` holds what `lightrag` builds, so `ppr` is served wherever `lightrag` is, and `raptor`
  reads a summary tree (#599). Without a build record (a namespace ingested before them), a query takes the namespace
  to hold what a run of the config builds, `hipporag` included (#602); a run writes the record before the registry
  records its documents, so a first build or reset killed between the two leaves it (the next run found nothing to
  index and wrote none, and queries took the namespace to hold what the config builds). A record any index rejected
  is written again once the documents are recorded, and a run with nothing to index writes a missing one: a full
  record naming only the artifacts the stores hold (claims with the text units and graph: a corpus stating none
  leaves them empty; relationship vectors too unless the graph holds an edge, `GraphIndexer.holds_any_relationship`,
  as a build with `build_relationship_vector_index: false` leaves it), the documents the registry records and
  community counters from
  the stored reports (a WARNING says what queries assume until one is written; the run result's `build_record` and
  `run-describe` say whether one is stored). With
  `graph.community_detection.report_generation.enabled: false` a run builds no reports, so an incremental run no
  longer takes them for missing and rebuilds the namespace, and the namespace holds `graphrag` for `local` while
  `global` and `drift`, which declare the reports among their artifacts, are refused naming the switch (a WARNING at
  load says so, #612); the rebuild that adds a methodology asks before deleting more than
  `indexing.max_deletion_share` of the scope's documents, as an incremental run does; a run without community
  detection (`[lightrag]`) exports `visualization_data.json` without communities; a run that builds no graph-store
  artifact (`[raptor]`) writes no graph store, so `run-ingestion` needs no Neptune endpoint for it (#608), and a run
  creates (and probes) no vector index of an artifact it does not build, emptying only a live one on a full build;
  that full build (a reset) also deletes the namespace's graph when a graph endpoint is configured (#612). See
  [methodology profiles](docs/concepts/overview.md#methodology-profiles) and [Design
  §4.6](docs/design.md#46-methodology-profiles).
- Plugins for the CLIs, the MCP server and the console: the entry points of the `unified_kg_rag.plugins` group (or the
  modules `UKR_PLUGINS` names instead) are imported once per process, before a CLI loads its config and in
  `build_providers`, so a provider kind, schema or seed source, renderer or file loader a plugin registers is
  selectable from the deployed image without a fork; one that cannot be loaded fails naming it. See [Loading
  plugins](docs/guides/extend.md#loading-plugins).
- Local mode: the `providers` section and provider registry (`@register_provider`), Ollama and OpenAI-compatible
  models, a sentence-transformers cross-encoder reranker, embedded SQLite graph and vector stores and registry, the
  `local` extra and an Ollama service in `docker/compose.local.yaml` (#154, #209, #271-#273). The cross-encoder is
  its own `cross-encoder` extra, since it pulls in PyTorch (the CUDA build on Linux, several GB): `local` alone runs
  with reranking off, logged once; `local` declares `httpx`, which its adapters import (#628). As on OpenSearch, the
  embedded vector store matches nothing inside an `enabled: false` object or an unmapped field of a `dynamic: false`
  one, and refuses a search of an `index: false` field. A reasoning model's leading `<think>`, `<thinking>` or
  `<reasoning>` block is dropped before every parser, streamed answers included: it began every answer, was stored
  in descriptions, misled the router and hid the `[NO_ANSWER]` token. An Ollama model whose `/api/show` lists
  `thinking` is built with `reasoning=True`, and an OpenAI-compatible server's `reasoning_content` is kept beside
  the answer. The preset adds anonymous OpenSearch access only without a password (#617). See
  [local mode](docs/guides/local-mode.md).
- Filter keys for a document's metadata, `attr_<key>`, on every index and graph store, and for an entity's own
  extracted attribute, `attributes.<key>` (the entities index's key), strictly on every store: a graph store no
  longer matches `attr_<key>` against an entity's own attribute (`attr_category:finance` dropped an entity of a
  finance document whose extracted `category` was `hardware`) (#446, #661). See
  [filters](docs/reference/filters.md).
- `processing.document_parsing.encoding`: the encoding the text formats that are not UTF-8 are read in instead of
  the one detected (cp1252 for a French file detected as cp1250); setting it parses those files again in the next
  incremental run, and no UTF-8 file. A text, CSV or HTML file is first read as UTF-8 under any locale (it was read
  in the locale's encoding, so a UTF-8 file decoded as Latin-1 text under a Latin-1 locale), without a leading
  byte-order mark (a CSV saved as Excel's "CSV UTF-8" kept it in its first header on every row after the first); an
  evaluation dataset, a JSON schema file (local or on S3), a pre-parsed Document JSON file, a dataset uploaded to
  the console and `run-prompt-tuning`'s corpus text are read without one too. See
  [ingest](docs/guides/ingest.md#large-and-heterogeneous-corpora).
- Documents from memory: `DataIngestionPipeline.insert_documents([InputDocument(id=..., text=..., filters=...)])`
  adds or updates documents, `delete_documents(ids)` deletes them, through the incremental path of `run` (one run
  each, under the namespace lease); the source scope's other documents are kept (`DocumentDelta.kept`). Needs the
  doc-status registry; an id the registry does not hold raises the new `DocumentNotFoundError` (error class
  `invalid_argument`) before any write (#628), unless the interrupted run of the same `pipeline_id` deleted it (a
  retry finishes the others), and a methodology the namespace does not hold yet raises `ConfigurationError` before the
  run, naming the methodologies held and the directory run that adds it (#640). See [Python
  library](docs/guides/python-library.md#documents-from-memory).
- `run-describe` (and `describe_namespace`, `export_graph`): what an index namespace holds (methodologies, the
  strategies it serves, each index's item count and embedding model, the build record, the registry's records), and
  its graph (every kind the vector store keeps) streamed from the vector store as JSON Lines (each record's `kind`
  the section type its sources name: `text`, `entity`, `relationship`, `community`, `claim`, `summary`, a RAPTOR
  summary node, which also keys the export's `counts`, `truncated` and `missing`) or GraphML with every item's text
  units and documents (a
  document by its path relative to the corpus root, else its file name, never the indexing host's path;
  `--output-path`, `--export-format`, `--max-items`; written atomically, so a failed export leaves the previous file
  and no partial one; an existing file is replaced only with `--force`, `export_graph(overwrite=True)`, and never the
  `--config-path` file or the schema file the config loads, by the guard `run-prompt-tuning` shares), with the
  graph store's census (`graph`: per-type counts, every stored copy counted, and digests of the types, ranks, cited
  text units, descriptions and edge endpoints and weights of its vertices and edges, from a projected read,
  `GraphIndexer.scan_census_rows`; none with `--max-items`; a graph store that cannot be read leaves `graph` null and
  `graph_unavailable` saying why, and the export stands); `VectorIndexer.describe_indices` and `scan_items` (#628).
  It, `kg_describe_schema` (which adds `auto_routes`), the console and the chain's refusal read what a namespace
  holds by one rule (`NamespaceHoldings`): without a build record the console shows what the config builds, as
  queries are served, not nothing held; a namespace nothing was
  ingested under holds nothing (`exists: false`, also in `kg_describe_schema`; `acheck_methodology` and a query raise
  `IndexNotFoundError`, not a methodology refusal naming the config's). A registry the caller cannot read (the CDK
  query task's role has no DynamoDB access) is reported unavailable, with the reason in `registry_unavailable` and a
  warning, and the rest is still described (#636). A missing extra and a namespace that holds no index exit 2 with the
  error on stderr (listing the namespaces the store holds, as `run-rag` does), and describing creates no store file
  where nothing was ingested (#641). `--documents failed,quarantined` (`describe_namespace(documents=...)`) lists the
  registry's documents of those statuses with their `error_info`, counts, writer and time (every run write stamps
  `updated_at`, and `created_at` once; a record written before has none), also of a namespace without an index whose
  first build failed (described with `exists: false`, exit 0); a run names the documents it deletes in one INFO line.
  See [inspect and export](docs/guides/inspect.md).
- Telemetry names the namespace (the tenant boundary) and ties a query to its logs: `kg_rag.namespace` on every span
  of a query or ingestion run (an MCP tool call's and a console question's root span included), `namespace` in their
  log context and an ingestion run's EMF properties; the ingestion root span has `kg_rag.mode` and the delta counts,
  the query span `kg_rag.degraded` and `kg_rag.error_class`; a result's `metadata.query_id` and `metadata.trace_id`
  (also MCP's `query_id` / `trace_id`) are the ids of its log lines and trace (a trace id only when the trace was
  sampled, so exported), and a console question's log lines carry its id. A query that raises carries them too
  (`exc.query_id`, `exc.trace_id`; its own error, also when concurrent queries share a query embedding in flight):
  `run-rag`'s failure document, an MCP tool error (and the server's log line of it) and the console's error event and
  history name them. A streamed answer's spans, its model call's included, name the namespace as `ainvoke`'s do, and
  admission log lines carry the query id.
- Observability: the `observability` section and `otel` extra, spans for runs, stages, batches and query steps,
  GenAI model-call spans, OTLP, Langfuse and Phoenix exporters with redacted content capture (an IPv6 endpoint keeps
  its brackets in the logged URL); CDK `enable_cloudwatch_tracing` with an ADOT sidecar (#207, #208, #211, #219,
  #269, #606). See
  [observability](docs/guides/observability.md).
- Incremental indexing: the extraction-settings fingerprint (#224, #332); `indexing.max_document_failures` with
  own-error accounting and `documents_retrying` (#175, #431); source scopes and `--retire-source-scope` (#134,
  #192), a scope's first run into a namespace that holds other scopes' documents recorded as the incremental build it
  is (#640); the namespace write lease (with the SQLite registry, a killed run's lease is taken at once on its host,
  and with every store embedded its first write does not wait for late writes)
  and quarantine (`indexing.max_document_attempts`) (#331, #346); the commit's
  note (`pending-commit`), which lists the old ids its derivation retires, so when a write fails, or the run dies,
  the next commit derives the items still stored under them again and deletes the old copies of those it re-keyed
  (another spelling took over their name) or dropped; the failed commit already deletes the old ids no failed write
  touches, so a hub whose write keeps failing holds back only the re-keys at it (a note keeps only the old ids still
  stored), and a suffix whose stored reports could not be pointed at the new ids keeps its old ids until a later run
  does both. The stored edges a commit or a removal's strip reads at the entities it derives are compared with their
  vector copies' rank and endpoint names too, at every edge read, and one whose rank alone differs is set in place in
  both stores: a commit writes the vector copy first, a strip the graph copy, so a run killed in between, or one whose
  graph write of an endpoint was rejected (its edges held back), left a rank the other copy did not have, kept for good
  once a later run derived the edge back to the graph copy. A removal's strip is all or retry: it writes in dependency
  order (claims under new ids, stored claims; new vertices, stored entities gaining a unit or a name key, graph edges,
  vector edges, vector entities, the kept entities' graph copies last), and the first phase with a rejected write stops
  it, so what it did not write still cites the removed text units or is in the `pending-strip` note and the retry
  derives it again. Writing on past a rejection lost a kept document's item for good (a split's origin, or the claim a
  claim was split off, overwritten while it held the rejected part's lines; an edge re-pointed at a rejected merge
  target; a stored neighbour of a split, which the strip had not read back, written with the new vertices and ranked
  with the rejected part's edge; a stored entity gaining another's name key but no unit, written with the kept ones
  after the entity that lost the key, which a later removal deleted with the key), or kept a stale vector edge after two
  failed removals in a row (also when they renamed an entity and back: its graph copy held the name derived again, so
  the edge looked current and kept the other name in its vector
  copy). The note lists the edges the strip writes under new ids too, and the stored edges that gain a statement (a
  unit, or another spelling's statement of a unit they cite: a strip stopped after the graph copy left the vector copy
  without the merged-in line and strength, and no copy cited a removed unit): a
  strip stopped (or killed) after an edge's graph copy left no vector copy, and the next one rewrote the edge from its
  graph copy, description cut at the graph's limit. While a store keeps rejecting a write, the strip writes only the
  phases before it (the claims come first), and the kept items it did not write state the removed text until the write
  succeeds. The commit writes its claims in the same order, those overwriting a stored claim only after those under new
  ids (when one of those fails, those dropping a text unit or line of their stored copy are held back and noted, the
  restated ones written): a run killed between two slices of its claim write lost a kept document's claim whose id
  another document's claim took. A failed removal stops the run before the commit, a deleted
  document's too, with an error naming the documents (a quarantined one it removes in the same pass too) and WARNING
  lines naming the rejected writes' items by id: the delta merged into the entities a failed strip left citing the
  removed text units, and dropped a new edge no later run wrote. A deleted document whose removal keeps failing so holds
  back the new documents, as a changed one does. The
  write of an edge whose rank alone changed compares the vector copies the derivation read, not read again, and
  leaves one whose vector copy cites a text unit its graph copy does not (written to one store only: a strip whose
  vector write was rejected) to the removal's retry: rewritten from those copies, it kept the removed document's
  line, which no later run found. An entity citing only removed text units with an edge citing a kept one at it is
  stripped, and retired once the edge is re-pointed, not deleted: a strip stopped before re-pointing the edge (the
  vertex it was at written first, without the edge's units) left it there, and deleting the vertex with a later
  removal deleted a kept document's edge for good.
  A write note (`pending-writes`) over 1 MiB is split into parts, each its own record,
  under a store's request limit (10 MiB on
  small OpenSearch instances). A noted edge the delta states again takes the endpoints the delta resolves, one whose
  endpoint a later removal re-keyed takes the stored spelling of its name its units state, and a noted
  claim derived again resolves its unit's statements against every stored spelling of their names (`Acme Inc` beside
  `Acme`), as the full build does. A removal resolves the claims it derives against the noted entities too (a
  rejected write of `Acme`): it pointed a claim about `Acme Corp` at an entity no store holds, and no later run
  touched it again. Not against the stored copy of an entity the run re-keyed away, though (it is still stored until its
  old id is deleted), and a claim endpoint none of the entities it derives takes follows the run's re-key: a retried
  strip derived that copy as itself and kept a claim about `Acme Corp` at its old id, beside the re-keyed one, about an
  entity the run then deleted. A claim endpoint a removal's claim derivation resolved outside the entities it was given
  (a part split off a noted entity, which its entity side never writes) is derived again by the commit, so every claim
  is about an entity written or stored: a strip stopped after writing such a claim left it about an id no run wrote.
  The stored claims about a noted entity are derived again when the commit merges it into
  another spelling (one kept a claim at its old id), and only then: one written again under its own id keeps them, where
  a hub whose write kept failing had each claim about it read and rewritten on every run. A removal counts the text
  units of an entity's graph copy beside its vector copy, which a rejected write left stale: retried after a kill,
  it deleted an entity a kept document states, with that document's edges. A removal's strip notes the edges it
  re-points (at an entity split off another, say), so a retry after a kill folds a stored duplicate there as the
  strip does; it stayed under its old id. A stored claim no statement of its units has the id of takes the one about
  its own names (by their compact keys) and of its type and dates, then the one in most of its units: it took the
  one an id tie-break gave, so a rejected claim derived again after a removal could be about another company's
  entity no store holds. See [incremental indexing](docs/guides/incremental.md) and
  [scopes and namespaces](docs/concepts/scopes-and-namespaces.md).
- Deletion guard: an incremental run that would delete more than `indexing.max_deletion_share` of a scope of 10 or
  more documents (seed shards and retired scopes not counted) stops at `document_loading` unless confirmed
  (`--confirm-deletions`, `UKR_CONFIRM_DELETIONS=1`, `--yes`, the prompt, or
  `DataIngestionPipeline(confirm_deletions=...)`) (#518, #531).
- Community drift: drift metrics (#320, #347), and per-suffix counters in the build record (`clustered_at`,
  `communities_at_clustering`, `communities_now`, `runs_since`) with a WARNING recommending `indexing.reset: true`
  past `indexing.community_compaction.max_runs_since_clustering` (20) or `max_community_growth` (1.5), and
  `community_growth_ratio` / `runs_since_clustering` metrics; nothing resets automatically (#540, #558).
- The extraction store (per-text-unit extraction records) and the LLM response cache (`cache.llm_responses`), so a
  resume or an edit asks only the model calls it lacks. Description summary settings key graph resolution, not
  extraction: changing them re-extracts nothing (#322, #326, #541, #545, #556).
- Extraction schema under `processing.graph_extraction`: `entity_types` items may be `{label, description, iri}`;
  new `relationship_types`, `relationship_patterns` (`"PERSON -WORKS_FOR-> ORGANIZATION"`), `schema_mode`
  (`off`/`align`/`strict`, default `align`) and `schema_source`, validated on load (labels unique by case and
  separators, patterns naming declared types). Declared types replace the prompt's example relationship types (the
  `{relationship_types}` variable a custom prompt may use) and normalise spellings; `strict` drops off-schema
  entities and relationships per unit (gleaning too), `align` keeps and counts them (`extraction_stats`,
  `gleaning_stats`). Only what the model sees keys extraction: the defaults, entity types alone or an IRI edit
  change no cache key or record (#475, #476, #481, #482). See [extraction schema](docs/guides/extraction-schema.md).
- Schema annotations: indexing writes `in_schema` and `type_iri` / `predicate_iri` on entities and relationships in
  every store, filter keys there (`filters: {in_schema: false}` returns what `align` kept). A filter on an
  annotation the schema writes on no item raises `InvalidFilterError`. An annotation-only schema edit is applied by
  the next incremental run without a model call, recorded once per namespace in the registry; a rewrite that stops
  is redone by the next run (#477, #478, #481, #482, #488, #490).
- Schema sources: `schema_source.kind: file` (YAML or JSON) and `@register_schema_source` (with
  `SchemaSourceContext`, `SchemaDocument`, `SchemaSourceError`; `requires=` declares an optional dependency the CLIs
  check, exit 2). A loader gets `path`, `options` and `secret_arn` (neither keyed), the config and an AWS session
  built only when asked for; logs show a URL without userinfo or query. Sources are keyed by content, not path; a
  local path may be a `file://` URL; reading the schema of a config whose source is not loaded raises
  `ConfigurationError` (#475, #480, #492, #520).
- Ontology schemas: the `ontology` extra (rdflib 7.6) and `schema_source.kind: owl` read an OWL or RDFS ontology
  (Turtle, RDF/XML, JSON-LD, N-Triples, N-Quads, TriG; a file or directory): named classes become entity types,
  object properties relationship types with patterns from an RDFS-style domain and range closure, labels from
  `skos:prefLabel` / `rdfs:label`. Nothing is fetched (`owl:imports` not followed, no external entities or remote
  JSON-LD contexts); quadratic-parse shapes are refused before parsing; collisions and caps fail instead of
  truncating (#491, #492, #495, #496). See [ontology](docs/guides/ontology.md) and the [mapping
  reference](docs/reference/ontology-mapping.md).
- Schema and seed sources in S3: a `path` may be an `s3://bucket/key` object or, for `owl` and seeds, a prefix read
  as a directory; sizes are checked before any byte is fetched, and a missing, denied (`s3:GetObject` /
  `s3:ListBucket`), empty or oversized source fails with what to fix. Moving between local and S3 re-extracts
  nothing; `run-rag` loads the schema on the first query with a schema filter key; an S3 ontology without a reader
  raises `SchemaSourceError` (#493, #495, #579, #617).
- `run-prompt-tuning --schema-out PATH` drafts a schema file: the profile's entity types, the relationship types the
  tuning examples state most (with counts), patterns seen at least twice per endpoint-type pair, and every
  configured type with its description and IRI; a draft over an `owl` source keeps that source's patterns and names
  the types it adds. It never overwrites the config, its schema file, or (without `--force`) any existing file
  (#478, #480, #483, #490, #492, #496).
- Seed graphs under `processing.seed_graphs`: a registered `kind`, a local or `s3://` `path`, `filters`,
  `on_name_collision` (`error`/`merge`/`qualify`), `description_properties`, `confidence`, `shards`, and caps that
  fail instead of truncating (100,000 nodes, 500,000 edges, 256 MiB, 32 MiB for `rdf`). `run-ingestion` loads each
  seed at start-up against the schema (exit 2 naming the file and line) and imports its shards as documents of the
  run's scope: the registry diffs them, an edit re-imports only its shards, and no extraction call reads them
  (#498-#500, #502, #503, #509, #510, #513, #514). See [seed graphs](docs/guides/seed-graphs.md).
- Seed merges are document-first: a seed fills a type, name or confidence only where no document states one, adds
  description lines after the documents', stores properties unindexed under `attributes.seed_properties`, and adds
  no degree to ranks; a community only seeds evidence gets no report (`communities_seed_only`), and an incremental
  run reports a seed's communities as a full build does (#502, #508, #515).
- Seed sources `jsonl`, `csv` and `rdf` (an A-Box, with the `ontology` extra), which refuse duplicate ids, dangling
  edges (unless `options.dangling: skip`), non-scalar properties and over-long lines naming the file and line; an
  `rdf` CURIE prefix bound to another namespace fails until `options.prefixes` settles it (#497, #500, #504, #510,
  #579). See [seed graph formats](docs/reference/seed-graph-formats.md).
- `Entity.iri` and `source_kinds` (`document`, `seed_graph`) on entities and relationships, in every store and
  filter keys. A seed's text units are left out of text search, so seed facts reach answers as entities and
  relationships with `provenance`; under a `source_kinds` filter that keeps one kind, `local`, `drift` and `simple`
  read no community report, `global` and `naive` refuse the key, and text chunks are never filtered by it (#499,
  #501, #505, #510, #534, #536, #562).
- A reset that would drop another scope's seed documents, or from seeds alone another scope's documents, asks first
  (`--confirm-reset`, `UKR_CONFIRM_RESET=1`, `--yes`, `DataIngestionPipeline(confirm=)`); a no stops with exit 1 and
  `ConfirmationDeclinedError`. With the registry off, seeds alone replace a non-empty index only when confirmed
  (#503, #509, #513, #514). The seed API is exported: `register_seed_source`, `SeedSourceContext`,
  `SeedSourceOptions`, `SeedGraph`, `SeedNode`, `SeedEdge`, `SeedGraphError` (#498, #500, #510, #513).
- Guardrail: the opt-in contextual grounding check `aws.bedrock.guardrail.contextual_grounding` (CDK `-c
  guardrail_contextual_grounding=true`; `GroundingCheck.blocked`); with `check_output`, model-written search results
  (DRIFT's intermediate answers, global key points) are screened too, in joined checks of at most 12,000 characters
  one after another (ApplyGuardrail's default quota is 25 text units of 1,000 characters a second), then one per
  result of a chunk whose check intervened (`search.max_concurrency` at a time; the joined intervention is recorded
  in `metadata.guardrail` with `scope: joined`); interventions name word lists
  (`wordPolicy:customWords`, `wordPolicy:PROFANITY`) (#462, #471, #567, #583, #643). See
  [guardrail](docs/guides/guardrail.md).
- Per-query rerank status (`metadata.rerank`) and opt-in `search.reranking.required` (#284). In `run-eval`, queries
  whose rerank call failed (a throttled rerank model keeps the fused order) and answers whose retrieval absorbed a step
  failure (each result's `degraded_error`, the summary's `degraded_error_counts`; a query translation or entity or
  keyword extraction that `processing.ignore_errors` skipped among them, in the chain's `metadata.degraded_error`)
  count against `--max-failure-rate`, so at the default 1.0 a run whose every rerank call failed exits 1; a
  comparison names each run's rerank failures and degraded answers with their rates and warns louder (`NOT
  COMPARABLE AS IS`) when the lowest and highest rate differ beyond chance (two-sided Fisher's exact p below 0.05),
  with a note when they differ within it (#645).
- Query deadline: `search.query_timeout_seconds` bounds every query and stream, from its admission on (the one
  build-record read of a query, where a stalled store held a new chain's first query before the deadline began); a
  stream must send a first chunk within `search.model_timeout_seconds`. Past it the query raises `QueryTimeoutError`
  (`run-rag` exits 1, `run-eval` counts a failure; under `processing.ignore_errors` the error answer, one past the
  deadline during the admission too); query-time model calls get their own clients (`search.model_timeout_seconds`,
  `model_max_attempts`; `backend: local` presets 300 s and a 900 s deadline), and Bedrock CountTokens uses them. No
  retry, OpenSearch request or global map call starts past the deadline; global map calls are cancelled with the query
  (#522, #530, #567, #579).
- Query-path options: `search.answer_prompt_style` (the comprehensive answer prompt,
  `custom_prompts.comprehensive_answer_*`), `search.global_search.evidence_tokens` (caps the cited report text after
  the key points; `0` sends key points only), `search.lightrag_search.kg_chunk_pick_method: vector` (upstream's
  `VECTOR` chunk pick), and `search.local_search.report_selection: membership` (MS GraphRAG local's reports of the
  expanded entities' communities, falling back to similar reports) (#521, #525, #530, #533, #535, #541). `drift`
  stays concise: with `{drift: comprehensive}` raise `search.query_timeout_seconds` (300 s). See
  [query](docs/guides/query.md).
- `iterative` search strategy (no default selects it; `auto` may route multi-hop questions to it, see *Changed*):
  `search.iterative_search.base` (`mix` or `local`) runs first, then a fast-model controller
  (`models.roles.query_controller`) judges the packed context and, when it does not answer the question, names the
  bridge entities and follow-up queries that seed up to `max_rounds` (2) more base searches and text-unit searches
  under the same filters; the rounds are fused (buckets `iterative_round_<n>`, `iterative_round_<n>_text`) and
  reranked, and the answer is generated once. A `mix` round that names no new bridge entity runs its text searches
  alone, where `mix` reran with no keyword (falling back to the search text, or no entity search past
  `raw_query_fallback_max_len`) (#598). Over `mix` it answered multi-hop questions significantly better than `mix`, at
  more than twice the p95 latency ([evidence](docs/concepts/defaults-and-evidence.md#iterative-follow-up-rounds)); a
  KAG-style decomposition into steps measured no better than the loop and is not offered (#628).
  `metadata["context_sufficient"]: false` reports a final insufficient verdict, `metadata["iterative"]` the rounds and
  their model usage, `run-eval` reports `iterative_statistics` (rounds histogram and mean, stop reasons, the share
  stopped at `max_rounds`, degraded runs) per run and comparison arm (#639); new `custom_prompts.iterative_controller_*`
  (#594). The controller reads the context packed to the answer's budget (`controller_context_tokens: null`; a smaller
  cap left it the first passages of long chunks), a round follows at most five bridge entities, a deadline that
  cancels the round an insufficient verdict started reports it (`insufficiency_reason: deadline`), and the follow-up
  queries and bridge entities in `metadata["iterative"]` are screened by the output guardrail with `check_output`
  (#607); bridge entities are told apart by names folded as local search's seeds are, and the controller writes its
  follow-up queries in the index language (#613, #619). A strategy declares the run record it keeps and the model
  text in it (`register_strategy(run_record=RunRecord(...))`): the chain screens and clears every declared record,
  not two named ones. See
  [query](docs/guides/query.md#follow-up-rounds-for-multi-hop-questions).
- LLM usage accounting, tracing or not: calls, input and output tokens, prompt-cache reads and writes, resent,
  sent and throttled requests (the Bedrock model clients': the language, embedding and rerank models'), failed calls and
  cache hits per model role and id, in `RAGOutput` / `SearchOutput.metadata["usage"]`,
  `EvaluationResult.usage`, `run-ingestion`'s JSON `token_usage` and per-stage EMF metrics on the CDK dashboard. A
  call counts from its start, so cancelled and background calls are billed at an estimated input; a response that
  reports no tokens keeps its resent requests and an output estimated from its text (#526, #530, #532, #533, #541,
  #563, #589). Rerank requests count apart (`rerank_calls`, `rerank_search_units`, one per 100 documents, a document
  of more than 500 estimated tokens with the query counting as several, as Amazon Bedrock bills it: about 2x the units
  of one per 100 at 4,800-character chunks) (#626), priced by `evaluation.prices.<rerank
  model>.per_thousand_rerank_search_units` (#607); the run manifest records the usage schema (`usage_schema: 3`), and
  a comparison gives no USD delta against a run saved with an earlier one (#613, #626).
- Corpus coverage: `run-ingestion`'s JSON `units_failed`, `files_failed`, `documents_processed`,
  `entities_extracted`, `documents_quarantined`, `documents_deferred` and `delta` (`new`, `changed`, of them
  `retried`, `unchanged`, `deleted`) and EMF metrics `total_units_failed`,
  `total_files_failed`, `total_files_skipped`,
  `total_documents_excluded` / `_deleted` / `_failed` / `_retrying` and `total_documents_without_claims`; a run with
  failed units ends with a WARNING naming them per stage (#518, #532). `run-ingestion --max-failure-rate` (off by
  default) exits 1, with status `failed`, when more of the corpus it covered failed (files that failed to load,
  documents recorded `FAILED`, indexed without a failed stage's output or quarantined by the run, over those, the
  documents it processed
  and the unchanged ones it skipped: a file that keeps failing does not breach every rerun).
- Evaluation: `retrieval` (hit@k, recall@k, MRR; the passages' files ranked before the lineage files of summaries,
  reports, entities, relationships and claims, so one high-ranked summary or report cannot fill the top k) and
  `answer_match` (exact match, token F1) evaluators, grouped statistics, the run manifest and index build record,
  `s3://` dataset and output paths, guardrail block counts (#113, #121, #206, #315, #321, #345, #355, #579, #601).
  See [evaluate](docs/guides/evaluate.md) and [evaluation output](docs/reference/evaluation-output.md).
- Answer scoring: `evaluation.answer_span` (`first_line` default, `full`, or `extracted` by a fast model, cached,
  falling back to the first line), `evaluation.answer_normalization` (`official_squad`, `hotpotqa`), recorded in the
  manifest's `answer_scoring` with the token-F1 tokenization; under `default`, token F1 counts a Han, Hangul or Kana
  letter as a token and drops a run of Korean particles (their closed class) on a gold word, so Chinese, Japanese and
  Korean answers get partial credit, and a German, Spanish, French, Italian, Portuguese or Russian answer (the
  question's language, `answer_language` in each report) drops that language's articles, splits a French or Italian
  elided word from the next ("d'Avignon" is "d avignon", not "davignon") and reads its written numbers
  ("vingt-quatre", "treinta y dos", "vierundzwanzig", "три тысячи"; Russian in every case: "около двадцати пяти",
  "с пятью") and its words and phrases for none ("aucun", "kein", "ни одного", "no hay", "il n'y a pas de",
  "Поставщиков нет", as English's "not ... any"; Spanish and Portuguese "no" is no 0) in place of English's. A
  `number` item is one rule in every language: a gold other than 0 matches any number the first line writes, a gold
  of 0 a statement of none with no number the question does not write ("En el lote 7 no hay proveedores" asked
  about lot 7 is 0, "No hay más de tres" no 0); a condition or comparative is not told from a count, so a line that
  writes the gold as either matches, a gold that states no number or several ("1990-1995", "3 (as of 2024)") is
  matched as a phrase, and a Unicode minus or en-dash is a minus ("−5" is -5) but an em-dash is not ("3 vendors —2"
  states 2). Thai, Lao, Myanmar and Khmer, which write no spaces between words, are matched as substrings and
  token-scored by letter as Chinese is, and a run of Hebrew or Arabic prefixed particles before a gold word
  (`LanguageProfile.proclitics`: "בירושלים", "وبيروت") is tolerated as a Korean particle after one is, in
  `answer_contains`, token F1, `graph_aware` coverage and the extracted-span check. A yes/no gold is read by
  polarity in every profiled language but Thai (`LanguageProfile.polarity_words`: "sí", "oui"/"non", "ja"/"nein",
  "sim"/"não", "да"/"нет", "có"/"không", "לא", "لا"); a word with a second meaning (`ambiguous_polarity_words`:
  "no", "non", "não", "нет") answers only before punctuation, so "não há dúvida" is no answer. A form of one that
  is also the article reads as one alone ("Hay uno.", "Nur einer.", "Há um."), as do Korean "하나입니다" and "Not a
  single one." (0); "ni uno" and "nem um" are words for none (#324, #516, #606, #613).
- Strategy comparison: `run-eval --search-strategy a,b --repeats N` with bootstrap intervals, `deltas_by_category`,
  a `--pairwise-judge` (LightRAG's verdicts with `evaluation.pairwise_overall`, `position_consistency`, a win-rate
  interval, `--judge-model`) and `prepare-benchmark musique` (#324, #516, #536); each benchmark (`musique`,
  `assertions`, `structural`) is a subcommand with its own flags, given after its name, and another one's (`structural
  --limit`) exits 2 instead of being ignored, as a flag before the name does, naming it (it worked before 0.3.0). See
  [benchmarks](docs/guides/benchmarks.md).
- Unanswerable questions and declines (opt-in; defaults unchanged): `prepare-benchmark musique --unanswerable N`
  adds MuSiQue-Full unanswerable questions (`metadata.answerable: false`, the full dev split downloaded at a pinned
  revision, SHA-256 checked), leaving out any whose answerable twin is sampled or whose removed supporting
  paragraph's exact text is in the pooled corpus (34-50% of candidates on the dev split), and reports the counts;
  `--hops 3,4` or `--hops 2=50,3=50,4=100` filters or sets per-hop quotas. `search.abstention.mode: mark` asks the
  answer model to start a declined answer with the fixed token `[NO_ANSWER]` (detected in any answer language,
  stripped by default) and reports it in `metadata.abstained` / `abstention_reason`, with its sources kept;
  `search.abstention.on_insufficient` (`hedge`, `abstain`) applies when a strategy sets its metadata
  `context_sufficient` to false (`iterative` does). `answer_match` scores a decline on an answerable question (the
  no-context reply included) 0 without a span call, and `abstention_statistics` counts `completed` = `abstained` +
  `answered` (not declined, as in coverage) and adds decline precision, recall and F1 and per `answer_match` metric
  coverage, accuracy, selective and overall accuracy; a failed answer counts as no decline (`failed`) and 0 in
  accuracy. The answerable questions stay the MuSiQue-Ans sample the seed draws without `--unanswerable` (the full
  split is downloaded beside it, or `--unanswerable-data-path`). A comparison pairs `abstention/recall` and
  `abstention/precision`, both `--fail-if` measures. Each saved result keeps `abstention_reason`,
  `context_sufficient`, `insufficiency_reason` and the strategy's run records (`strategy_records`, by the key of
  each strategy's `RunRecord`). Measured on 100 + 100 MuSiQue
  questions, `mark` stays opt-in and `hedge` the default (#593, #600, #606). Under `abstain` an answer the model
  writes instead of the decline is replaced by the no-context reply (invoke and stream), and a streamed decline
  keeps the space at a chunk boundary after the token (#607). See
  [evaluate](docs/guides/evaluate.md#unanswerable-questions-and-declines).
- Evaluation of open-ended answers, all opt-in: the pairwise judge reports win rates per answer-length bucket in
  estimated tokens (symmetric in the log ratio) and their correlation with length; `evaluation.pairwise_mode:
  differential` (`run-eval --pairwise-mode differential`, model role `models.roles.pairwise_overlap`, its output limit
  `models.default_max_output_tokens` above the judge effort's thinking budget) judges only the statements unique to each
  answer, split in both answer slots and averaged (`slots.<criterion>.slot_effect` reports the split model's slot
  preference: one slot gave an A/A pair 0.645), two fast and four judge calls per pair; the `assertion` evaluator
  (`assertion_recall`, `assertion_contradiction_rate`, `negative_assertion_violation_rate`;
  `evaluation.assertion_trials`, a majority over trials in distinct assertion orders, every judge call within
  `processing.max_concurrency`) scores a dataset's `assertions`; `prepare-benchmark assertions` generates questions in
  five classes and source-cited assertions from your corpus, after Microsoft BenchmarkQED (MIT; no BenchmarkQED data
  used), and exits 1 writing nothing when it generates no question; `run-eval --closed-book` adds an answer-model-only
  arm without retrieval, and `deltas_by_closed_book` splits the other runs' deltas into the questions it knows (a
  primary-metric mean of at least 0.5 over its repeats, a failed answer counting 0) and those it does not, exploratory
  (#595, #606). See [evaluation](docs/guides/evaluate.md#assertions-length-control-and-a-closed-book-bound).
- Comparison cost: per strategy calls, tokens and latency per query (mean, p50, p95) with paired deltas, a USD
  estimate from an optional `evaluation.prices` table (cache read and write rates too), and per-query CSV and
  Markdown; a failed answer counts with what it spent (#526, #529, #533).
- `run-eval --from-results` rebuilds or finishes a comparison from saved runs without answer calls and
  `--baseline-results` compares with an earlier run; `--fail-if <measure>:<stat><op><value>` gates exit 1 and fails on
  fewer than 10 paired queries, on metrics an evaluator could not compute (`failed_metrics`), or on a cost measure
  when the arms failed different numbers of answers. It warns when pooled runs differ in a query flag, the
  configuration, the commit, the index or the answer model (#526, #529, #541, #563).
- `run-eval --from-results ... --rescore [DATASET]` scores the saved answers again with this run's evaluators
  (`--evaluators`, the span and normalization, the judges) and compares the re-scored runs, saved in this run's
  directory; DATASET's golds and metadata replace the saved ones by query id. The run manifest records the judges'
  `judge_effort` and, with an extracted span, its model and effort in `answer_scoring` (runs without them are warned
  about, not refused) (#639).
- `run-eval --arm NAME=overlay.yaml[,suffix=SUFFIX][,aa=true]` (repeatable): a configuration arm answers the dataset
  with the run's config under a YAML overlay (validated like a config file, the relative paths it sets resolved against
  its directory and the run's own paths left as the run reads them; the run's `evaluation` section and scoring
  models are kept: an unset judge is chosen over the base and every arm's answer models and pinned first), as a chain
  and evaluation manager of its own, with every `--search-strategy`, interleaved with the base runs. Its runs
  (`<strategy>@NAME`) are compared with the same strategy's base run and Holm-adjusted in families of their own; the
  manifest records the overlay's path and sha256 (and `aa` for an A/A arm) and the comparison order, which
  `--from-results` keeps. An arm shares the base runs' query extractions only when its overlay leaves them alone (the
  extraction model, the default tier's effort, `search.output_ceilings.query_extraction`,
  `models.default_max_output_tokens`, the LLM provider with its context window and region, and a
  `search.query_extraction_cache_size` above 0). An arm whose merged config equals the run's but for cache sizes, on
  the run's own index, or one given `aa=true`, is an A/A arm: the noise floor, named in the comparison's `arm_roles`
  (with the closed-book arm), marked so in the report, the terminal table and the console (which marks none of its
  deltas better or worse) and left out of the Holm families and of `--fail-if` (an adjusted gate failed on it); it
  shares the extractions, so its floor leaves out the extraction's noise unless it sets
  `search.query_extraction_cache_size: 0` (#639, #645). See
  [evaluation](docs/guides/evaluate.md#configuration-arms).
- The `run-eval` judge defaults to Opus 5.5 on Bedrock (a judge judging its own answers shifted directness by
  -0.27): when the answer model, or the model that wrote re-judged answers, is Opus 5.5, an unset judge falls back
  to the default tier or Sonnet 5.5; a configured judge that is the answer model is kept with a warning. A comparison
  whose runs record different judges, judge efforts or ragas embedding models warns. The CDK
  stack's default Bedrock grant covers it (#533, #536, #645).
- Models: Claude Sonnet/Opus 5.5, Opus 4.6-4.8, Sonnet 4.6, Haiku 5.5 and OpenAI GPT models on Bedrock, free-form
  ids with `aws.bedrock.model_overrides`, reasoning effort per tier; a long-output ingestion prompt reserves its
  longest answer plus the thinking budget of the effort its call runs at (#113, #117, #127, #128, #162, #179);
  `aws.bedrock.query_prompt_cache_ttl: 1h` (#458). See [models](docs/reference/models.md).
- `processing.chunking.length_unit`: chunk sizes in a script-aware token estimate (`tokens`, the default) or in
  characters (`chars`) (#460).
- `indexing.neptune.vertex_ids: custom` (`<label>:<item id>` vertex ids); graph expansion reads either mode during a
  switch, and a running query service follows it without a restart (#466, #470, #473, #474).
- `indexing.opensearch.vector_mode` / `compression_level`: on-disk quantized vectors on OpenSearch 2.17+ (#461).
- `run-prompt-tuning` reads every format ingestion parses; each `run-*` `--help` ends with an example (#121).
- `run-rag --filters-json '{"start_date": {"gte": "2022-07-01"}, "category": ["a", "b"]}'`: the list and range
  filters the library, the MCP server and the console take, checked as a query checks them, beside `--filters`
  (each key in one of the two). See [filters](docs/reference/filters.md).
- `run-rag` text output: `--mode search` prints each hit (type, file or name, score, the start of its text) where it
  printed a header alone, and an answer is followed by one line naming its source files and counting its graph
  elements; `--verbose` lists every source with its score and text, in `--interactive` mode too (which printed
  the details on every answer) (#629).
- A LightRAG keyword extraction whose answer is no usable JSON even after the repair is a degraded step
  (`metadata.degraded`, step `keyword_extraction`), under `processing.ignore_errors: false` too: the query searches
  the raw question as its keyword when it is shorter than `raw_query_fallback_max_len` characters, as upstream
  LightRAG does (the entry's reason says whether it did), and a WARNING names the model role and model that
  answered. It failed the whole `mix`, `hybrid` or `iterative` query with the parser's `Expecting value` (#629).
- The document loading stage samples the corpus (the first 2,000 characters of 20 documents; an incremental run
  takes the unchanged ones from their stored text, each part its share of the corpus) and WARNs, naming
  `processing.translation.source_language`, when the sample disagrees with the setting: a Korean, Japanese, Chinese,
  Russian, Thai, Arabic or German corpus under the default `en` was extracted with prompts asking for English and
  analyzed as English without a word. Each sampled document votes for the script most of its text is in (by what its
  letters carry in tokens), and for the language it reads as by the rule a query's is (a Latin-script one by its
  function words) only when that language is written in that script; the sample reads as the language of the
  script most documents are in (four English documents and one Korean one, or English documents quoting Korean file
  names, read as English); a document
  votes once its letters carry ten tokens by the token estimate's rates (forty Latin letters, ten Han characters); a
  sample that reads as the setting is not reported, however few of its letters are in its script.
  `run-prompt-tuning` writes the `source_language` the sample reads as into its output (#629). Han, Hangul and Kana
  text reads by one rule (`domain.languages.dense_language`): Korean when a tenth or more of those letters are Hangul
  (and no fewer than Kana), so Korean written with Hanja reads as Korean, else Japanese when a tenth are Kana, else
  Chinese.
- `backend: local`: the refusals and retrieval logs of the embedded vector store name it ("The embedded SQLite search
  engine index ...") instead of OpenSearch, and a query where nothing was ingested reads an empty store with a
  WARNING naming `providers.vector.sqlite_path` instead of creating an empty `vector.sqlite3` (in the working
  directory, for the default path) (#629).
- `run-ingestion` failures say why: a run a stage failed names the first failed stage's error (it named the stage
  alone; the cause was only in the logs) and prints the next step, the pipeline id to resume with; and a run that
  writes vectors embeds one probe text before its first model stage and stops (exit 2) when the model returns
  another dimension than `models.embedding.dimension`, naming the setting, where every vector write failed at the
  indexing stage after the extraction was paid for (one embedding call per run) (#629).
- `run-rag --suffix` that nothing was ingested under (a typo) exits 2, not 1, and the message lists the suffixes
  ingested on the store (#629); so does a query-time `ConfigurationError` (an embedding dimension the index does not
  hold). `run-eval` stops (exit 2) when its warm-up query meets either, instead of answering the whole dataset with
  every query failing alike (#639).
- `run-eval`'s comparison and statistics tables fold a long metric name or value onto the next line instead of
  cutting it ("answer_match/answer_contai…") (#629).
- `run-rag`, `run-ingestion` and `run-prompt-tuning` load the chain, the pipeline and the tuner on first use, so
  `--help` and a refused command line import none of them: about 1 s of CPU instead of 2-4 s (#629); `run-eval` and
  `prepare-benchmark` too, whose evaluation package exports its names on first use (#639).
- Every CLI takes `--log-level` (over `logging.level`) and `--version`; with `--output-format text` the console logs
  are plain lines unless `logging.log_format` is set (they were JSON records between the CLI's own output whenever
  stdout was not a terminal; the CDK tasks set `structured` and keep them), and `prepare-benchmark assertions` logs
  to stderr with `--output-format json`. The banner and the `--help` descriptions name the product (they said "GRAPH
  RAG" and "GraphRAG", one of its methodologies) (#629).
- `run-ingestion --suffix`, `--methodologies a,b` and `--reset` set `processing.document_parsing.index_value`,
  `indexing.methodologies` and `indexing.reset` for one run, validated as the config keys are (a bad value exits
  2); `run-ingestion` and `run-rag` print the run's index namespace (suffix and `indexing.additional_suffix`) as
  one `Index Namespace` line (#629).
- Operability: run, stage and query ids in logs, extraction-failure metrics and alarms, start-up endpoint checks,
  and runbook sections on backup, restore (recovery objectives per failure, manual snapshots, a quarterly restore
  drill), replicas and store upgrades (#122, #178, #211, #457, #519).
- IaC options: `neptune_serverless_ncu`, `ingestion_ephemeral_storage_gib`, `opensearch_master_instance`,
  `flow_log_retention_days`, `sfn_timeout_hours`, `opensearch_volume_gib`, `guardrail_version` and a published
  `GuardrailVersion`, `opensearch_nori_package`, Fargate Spot and ARM64 tasks, an `EnableVersionUpgrade` policy,
  `log_retention_days`, the stores' maintenance windows, and `observability_secret_arn` / `_keys` for Langfuse or
  OTLP credentials (same-region only in private mode) (#157, #211, #319, #328, #345, #457, #459, #519, #528, #541,
  #566).
- IaC alarms: `BedrockThrottling` (the share of this deployment's model requests throttled, in a 5-minute period of at
  least 50 requests, so a stage of a few calls does not page), `IngestionTaskMemory` and `QueryTaskMemory`, OpenSearch
  snapshot failures, blocked writes, thread-pool and indexing-pressure rejections (where OpenSearch 2.x counts bulk
  429s), the rest of AWS's recommended OpenSearch alarms (CPU, old-generation heap, nodes, shards per GiB of heap, 5xx
  share, queues, dedicated masters), a yellow multi-node cluster, an unusable KMS key, Neptune reader CPU and replica
  lag, doc-status read throttles and system errors, ephemeral storage, `DocumentsNotIndexed`, and `QueryLatencyHigh`
  on `run-rag --metrics-sink cloudwatch`'s `query_latency_ms`, and `QueryFailures` on the failed share of queries
  (`query_failed`, in a period of at least 10 queries); each also notifies when it recovers, and the dashboard shows
  the stores' metrics and, on top, every alarm's state (#330, #519, #528). The chain emits the query metrics itself,
  through the new `Providers.metrics_sink`, so a library host, MCP app or console counts too: per answer
  `query_latency_ms` and the outcome `query_failed`, `query_degraded`, `query_abstained` (0 or 1), per `Strategy` that
  ran (`auto` queries no longer land under `auto`), with `namespace` (the ingestion records' key) and a failure's
  `error_class` log properties, and `query_throttled_requests` (on the "Query outcomes" widget too). Streamed answers
  (their degraded, abstained and throttled counts as `ainvoke`'s) and failed admissions (a build-record read, the
  deadline) count; a caller's error (`ErrorClass.is_caller_error`: an invalid argument or filter, a namespace without
  the index or methodology) is not a `query_failed`, and a refused input that names no strategy counts under
  `Strategy` `invalid`. `run-mcp-server` and `run-console` take `--metrics-sink cloudwatch` as `run-rag` does, one
  sink builder for every CLI; its EMF goes to stderr where stdout carries the protocol or `--output-format json`,
  which `run-rag`, `run-ingestion` and `run-console` no longer refuse with it. An embedding-only stage emits no
  always-zero `llm_calls_<stage>` or token series.
- The package ships a `py.typed` marker (#568). Between releases `main` reports the next version with a `.dev0`
  suffix, and a `v<version>` tag runs a release workflow that publishes a GitHub release: the tag must be on `main`,
  the notes are the section's introduction, *Highlights*, *Breaking changes*, *Upgrading* and *Security* with a link
  to the version's heading for the rest, and their repo-relative links point at the tagged tree (#572, #588). Its PyPI
  upload (trusted publishing, `pypi` environment) stays off until the repository variable `PYPI_PUBLISH` is `true`
  (CONTRIBUTING.md, "Releasing").
- HippoRAG 2's Personalized PageRank (docs/design.md §6.4): the opt-in `ppr` strategy and `local`'s default
  text-unit order. The `ppr` search strategy (`search.ppr_search`; `auto` never routes to it, and
  `search.auto_routable_strategies` refuses it until a measurement shows where it wins) seeds a Personalized
  PageRank with the question's relationship hits (kNN, `fact_search_type`) and text-unit hits (BM25 + vector), runs
  it over the graph neighbourhood of the facts' entities and the passages they cite, and fuses the ranked passages,
  the passage hits and the facts (fusion buckets `ppr_passages`, `ppr_seed_text_units`, `ppr_facts`) with the
  optional rerank; no query-time LLM call besides the answer. It reads methodology `hipporag`, which every namespace
  with the relationship vector index holds (the default, `[lightrag]`, `[hipporag]`, `[graphrag]` with its
  relationship vectors); one without it refuses `ppr`. `search.local_search.text_unit_ranking: ppr` (the default,
  see *Defaults*) orders local's text units by the same PageRank, seeded by local's entities, the question's passage
  hits and the endpoints of its `ppr_seed_relationships` (5) relationship hits: measured better than `support` on
  multi-hop questions, for about 0.1 s more retrieval a query
  ([evidence](docs/concepts/defaults-and-evidence.md#local-ppr-ranking)) (#602); DRIFT's follow-up local searches
  keep `support` (`search.drift_search.text_unit_ranking`) (#607). Graph retrievers gain `aneighbourhood_edges`
  (Neptune, Gremlin Server, SQLite; the relationships index under a document filter and on Neptune, which reads every
  edge within the set, not one 100-edge page of them, before the per-vertex cap, paged by `search_after` in one
  request per batch of sources), and `SearchQuery.max_hops` overrides the expansion depth (#597). A walk that stops at
  `max_iterations` before it converges is logged at WARNING, naming the settings to raise. Passages of equal score
  (those no seed reaches, all 0 when the edge read degraded) rank in the support order (the units most entities cite
  first), not by id, so the text quota does not fill in id order; that order, the PageRank graph and the entities'
  unit counts are computed on a worker thread, off the event loop, and local's frequency filter reads a lineage only
  up to its threshold; SQLite reads only the edges within the set, in one statement, not every edge leaving a hub
  (13 hubs of 4,200 edges: 220-260 ms to 20-50 ms; 2,000 members 350 ms to 255 ms). On that corpus `local`'s p50
  went from 2.0-2.5 s to 1.55 s, `ppr`'s from 0.5 s to 0.2 s, with the ranked units unchanged.
- CDK: `-c neptune_audit_log=true` turns on Neptune audit logs, exported to CloudWatch Logs
  (`/aws/neptune/<cluster id>/audit`, created before the instances) with the CMK and `log_retention_days`
  (`neptune_parameter_group_family` names the engine's family, `neptune1.4` by default); reboot the instances after
  the deploy (#617). A weekly `pin-freshness` workflow (`scripts/check_pins.py`) opens one issue when the base image
  or uv image digest, the ADOT collector or the AWS CDK CLI is behind upstream (#617); it also checks the Trivy image
  and the Dockerfile's apt pins, and builds and scans the image with the opt-in extras, so a fix released after the
  last pull request lands in the same issue (#636, #641), and a build that broke in an issue of its own; a week that
  finds them current closes them. A pin held on a release series (`HELD`: uv on 0.12) lists the newer series as held
  and a newer patch of its own series as behind. Dependabot also moves the console's npm lock (#636). The workflows
  are linted by actionlint, a pinned pre-commit hook the quality job runs.
- Ranking settings that were constants, with the same defaults, none measured: `search.local_search.type_quota`
  (the fusion slots per section type of local, DRIFT, ppr and iterative), `entity_candidates_per_focus`,
  `search.hybrid.normalization_window` and `search.iterative_search.max_bridge_entities` (#619).
- Languages (`domain/languages/`): one `LanguageProfile` per code holds the language's name, script, OpenSearch
  analyzer, decline and the words answers in it are read by; every consumer reads the profiles. Arabic, Hebrew,
  Hindi, Thai and Vietnamese have one (`ar: arabic`, `hi: hindi`, `th: thai`, `he` and `vi`: `standard`), and
  `source_language`/`target_language` take any other BCP-47 code with one WARNING and the defaults (a region is
  dropped: `pt-BR` is `pt`); such a code's text fields get OpenSearch's built-in analyzer of the language where it
  has one (`nl: dutch`, `sv: swedish`, `tr: turkish`, ... in the default `language_analyzers`; the embedded engine
  stems those with Snowball), not `standard` (`config-template.yaml` leaves the map unset: a copy listing a few
  replaced it). The embedded engine stems German, French, Spanish, Italian,
  Portuguese, Russian, Arabic and Hindi with Snowball, normalizes Arabic as Lucene does and splits Thai runs into
  character pairs. A
  Devanagari or Thai name keeps its vowel signs in fuzzy matching (`राहुल` was `र ह ल`), Arabic short vowels and
  Hebrew points are dropped there, a Thai span or name is grounded by character pairs (a Thai sentence was one
  token, too short to judge), the chunker and sentence ends cut after `।`, `॥`, `؟`, `۔`, `။` and `។`, the query
  entity list splits at `،` and `؛`, and a Thai summary's length hint counts characters.
- A local load, soak and chaos harness (`scripts/loadtest/`, [Load testing](docs/guides/load-testing.md)) on the
  fake models: concurrency sweeps with latency quantiles, errors by `ErrorClass` and event-loop lag, soaks with
  resource slopes, the console over HTTP, and model faults (429, 500, 503, drops, hangs), store pauses and kills,
  each checked to converge with a full build (every kind of item the vector store keeps, and the graph store's
  census). A nightly `load-test` workflow runs it on the embedded stores; it gates on errors, answers without
  evidence (no sources, abstained, empty) or degraded, loop lag, RSS growth past both a rate and an 8 MB floor (a
  short soak's slope alone failed a clean run), and convergence, the kill's resume started at once (the dead run's
  lease handed on), and only reports; a faulted run that failed nothing is reported `not_exercised`, one during which
  the model server injected no fault fails. The soak runs with `MALLOC_ARENA_MAX=2`: glibc's per-thread arenas grew
  RSS 22.5 MB in a 300 s soak once queries used worker threads (2.6 MB with two arenas). `load.py gate` checks any
  mode's report (an `http` one by the client's loop lag) and fails one that measured nothing (or holds only empty
  sections). `load.py` refuses a store or model kind that is not local, and reads no `~/.aws` profile.

### Changed
- A query's compute-only steps (OpenSearch hit parsing and fusion, citation lineages, PPR, LightRAG's chunk pick, a
  traversal's rows) run on a pool of their own (`to_cpu_thread`, one thread per available CPU: the lower of a
  container's CPU quota and cpuset) instead of queueing in the `io_workers` pool behind blocking model calls; with all
  64 threads busy and CPU to spare the median query was 0.4-0.5 s faster.
- `auto` falls back to the first routable of `local`, then `mix`, when the router's answer names no routable
  strategy, as it does when nothing configured is served and as `structured` falls back (one order,
  `GENERAL_FALLBACKS`, from the per-strategy `STRATEGY_TRAITS`); without `local` it took the first routable strategy.
- A query without a suffix (`RAGInput(suffix=None)`) reads the chain config's
  `processing.document_parsing.index_value`, as ingestion writes and the CLIs query (`resolve_namespace`, the one
  rule of every entry point); it read `default`, so the console's Ask page failed with `IndexNotFoundError` after a
  successful ingest under an `index_value`. A query checks its namespace's text-units index before its first model
  call (once per namespace), and refuses an empty or blank question (the query is stripped, invisible format
  characters such as a zero-width space too; the MCP tools refuse one as empty as well).
- `run-eval` exits 2 for a filter key no index declares, as `run-rag` does, and `run-rag` exits by the class of a
  failure `processing.ignore_errors` absorbed (2 for a `--suffix` nothing was ingested under; it exited 1).
- Global search on a namespace without community reports declines with `abstention_reason: no_reports`.
- Local and LightRAG ask the relationships incident to their entities in one request naming both endpoint fields,
  the best twice `max_query_size` of them, where each end got its own page of `max_query_size`. `SearchQuery` gains
  `any_of` (filter groups one of which a hit passes; a graph retriever refuses them) and `page_through` (a text-less
  search read in pages of `max_result_window` by `search_after`, which the embedded engine supports too).
- Every JSON answer is read one way (`parse_model_object`: prose and fences around it, comments, trailing commas,
  typographic quotes, invalid escapes, a Python literal, a self-correction ending on the answer), then repaired once
  by `models.roles.fixing`, before its step degrades (a `metadata.degraded` entry with the parse error): the
  keyword extraction, DRIFT's primer and actions, iterative's controller, the structured planner, global's map,
  prompt tuning and the LLM judges. A Python dict or a trailing comma failed `mix`, `hybrid` and `iterative`, and
  left DRIFT with no intermediate answer and no degraded mark; an unreadable DRIFT step, router, translation or
  rewrite answer is now recorded in the query's degradation ledger. A model server unreachable on the repair call
  still fails the query. A global map
  output that is not map JSON goes to the fixer, not to a second map call over its batch. A response cut inside
  its last object is not repaired.
- A query is translated exactly when it is written in another language than the index language (or the requested
  `target_language`): a Korean question on an English index is now searched in English (one fast-model call), and an
  English question after a ko→en ingest no longer pays a translator call. A query whose script and words do not tell
  its language (a name or keywords: "Acme Corp", "GPT-4o") is searched as written, on any index.
- The query translation, the follow-up rewrite and the community relevance rating answer JSON: `{"translation": ...}`,
  `{"question": ...}`, and MS GraphRAG's `{"reason": ..., "rating": 0-5}` (`rate_prompt.py`; the rating is divided by
  5, so `relevance_threshold: 0.2` is still a rating of 1 or more). The router answers the strategy name, read from
  the lines that are the name alone or a short label and the name when they all name one (a reasoning block, a
  preamble line, markdown, case and a full-width colon aside: "戦略：local"; an answer listing alternatives or a
  fallback after it goes to the JSON reader, one-line and multi-line JSON alike), and reads any other answer as
  `{"strategy": ...}` (a JSON answer wrote 2.9 times the output tokens, measured; its `max_tokens` is 1,024, a local
  model that may reason keeping its cap). A model that cannot translate or rewrite answers `[CANNOT_TRANSLATE]` or
  `[CANNOT_REWRITE]`, which replace the refusal phrase lists of four languages; the router no longer routes prose to
  a strategy one of its words names ("not global ... local", "a simple lookup"), and a rating's reason in any
  language no longer reads as the rating ("Auf einer Skala von 1 bis 10: 8" was 1).
- The local token estimate (models without CountTokens, embedding truncation, `length_unit: tokens`) counts each
  script at its rate: Cyrillic 2.4 characters a token, Arabic 2, Greek, Hebrew, Devanagari and Thai 1.5 (the
  geometric mean of the cl100k and o200k counts over a sample), where it counted 4, a quarter to a half of the Hindi,
  Thai and Hebrew tokens; Latin stays at 4 and Han, Hangul and Kana at one a character, now also the rarer blocks
  (Hanja extensions, compatibility Jamo). A model whose reported input tokens are twice the estimate or more, or half
  or less, over 20 calls logs one WARNING. A budget for Claude Opus 4.7 and later (no CountTokens) also counts a text
  at least at its language's characters per Claude token, measured on Bedrock (`LanguageProfile.chars_per_token`,
  `LanguageModelInfo.tokenizer`), 10% over: the script estimate times 1.3 counted German and Vietnamese at 0.67 and
  0.57 of their tokens and overfilled the window ([evidence](docs/concepts/defaults-and-evidence.md#token-estimate)).
  The rate counts its script's letters; other letters and digits (a Korean text's Latin names and ids) count at
  English's.
- Local search's incident relationships that leave the retrieved entities are ordered as MS GraphRAG local orders
  its out-of-network relationships: by how many retrieved entities the outside endpoint links, then by rank (rank
  alone before), after the edges between two retrieved entities (#619).
- The fixed reply to a query retrieval found nothing for (and to a decline that left no text) is written in the
  question's language, one sentence per supported language told by its script and function words (English, the 0.2.3
  reply, or the index language when they do not tell), by one scoring decision (`domain/languages/detection.py`): a
  Latin-script language claims the question with its function words, one more when the question opens on a capitalised
  Latin word, and another script with its runs; the larger claim wins, a tie the Latin words. Acronyms and codes
  ("AI", "OS", "ES6", "iPhone"), parts of compounds ("to-do", "AIとは"), of URLs, emails, paths and dotted names
  ("example.com", "admin@example.es", "/usr/bin/the") and the words of a quoted name ("Bank of America和…":
  capitalised words joined by a connective and an article at most, not by a sentence's other words) are no
  function words (in a text with Latin words outside its names, its capitalised first word before an article opens
  no name, and the article it governs counts: "List the Globex Sensors contracts signed in 東京" and "Show the Acme
  Robotics orders for 서울" are English, "Alexander the Great 의 업적은?" and "Seller 의 liability under the
  Agreement 한도는?" Korean, a lowercase "find the …" command too), so
  "AI 모델 추천", "AIとは", "OS 설치" and "example.com 无法访问" are Korean, Japanese, Korean and Chinese,
  "Who is the CEO of 한빛전자?" and "Compare 한빛전자 and 아크미" English, "with 문 사용법" Korean; a shouted text (three or more
  words, all in capitals; beside another script one longer than two letters, so "AS IS / TO BE 비교" is Korean)
  reads its words lowercased, so "QUI A SIGNÉ LE CONTRAT ?" is French; a colon joins a word only before "//", a digit
  or a colon ("Frage:Wer hat …" is German), and the whole "::" or "://" joins (`std::vector`, `https://the` count no
  words); among Latin-script languages, Spanish and Portuguese with their "how
  many" words ("como" both: the index language breaks the tie), an elision only one of them
  writes ("dell'", "qu'"; not "d'", French and
  Italian) counts with the function words, and a tie the index language is not in goes to the language whose own
  articles occur ("Qual è il prezzo?" is Italian, not English); evaluation counts a decline by `metadata.abstained`
  alone, no longer by the English text (#619).
- `run-eval` writes each invocation into a run subdirectory of its own of the outputs directory, `run_<timestamp>_<id>`
  (the manifest's `run_id`; `evaluation.run_subdirectories: false` for the flat layout), and `--from-results` /
  `--baseline-results` read a directory with its run subdirectories. They no longer pool unrelated runs silently: the
  saved runs of one strategy from several invocations, or with other settings, are refused (exit 2) unless
  `--pool-runs` is given, with a warning naming what the pooled runs mix (#620).
- `run-eval` answers the runs of a comparison interleaved: every query by every strategy and repeat before the next
  query, their order reversed on every other query (ABBA), in one batch. Answered one run after another, the later
  runs answered later, and runs of one configuration differed by 0.5 to 2.3 s of latency a query on average; the
  drift now lands on every run alike. `--run-order sequential` (`evaluation.run_order`) keeps the earlier order, and a
  comparison whose runs were not answered interleaved in one invocation (sequential, `--from-results` of several,
  `--baseline-results`) warns that its latency deltas measure time too. Each repeat extracts the query's entities and
  keywords again (`--repeat-extractions resample`, `evaluation.repeat_extractions`), so `repeat_stdev` includes the
  extraction's variance; `reuse` keeps one extraction for every repeat. The runs of one repeat share each query's
  extraction while it is in flight (the first pays, the others count a cache hit), so they retrieve on the same
  keywords; the order is also reversed on every other repeat, so an even `--repeats` balances an odd-sized dataset's
  every query. Run manifests record `run_id`, `run_order`, `repeat_extractions` and `repeat`, by which
  `--from-results` pairs the repeats (they share a start time) (#620, #639).
- `run-eval` scores with the three LLM-free evaluators by default (`answer_match`, `retrieval`, `graph_aware`): a
  core install no longer exits 2 for want of the `eval` extra, and a run calls no judge unless asked.
  `run-eval --evaluators a,b` picks the evaluators of one run; `ragas` and `assertion` are opt-in. The `langchain`
  evaluator is removed; its `correctness` repeated `ragas`' `answer_correctness`. The `eval` extra keeps
  `langchain-openai` as the security floor of the copy ragas depends on (#620).
- The document deduplication and fuzzy entity matching worker processes start from a forkserver (`spawn` where
  the platform has none) instead of forking the run, whose I/O and client-pool threads may hold a lock the forked
  worker would wait on forever; see *Upgrading* for scripts (#628). The forkserver imports both pools' modules
  whichever starts it (the second pool's workers each imported theirs again) (#640).
- Concurrent queries in one process (`run-eval`, a server) wait less on each other: the Han, Hangul and Kana test is
  one compiled pattern (MMR ran it character by character on every word of every candidate, about a third of a
  local search's CPU, under the GIL), and the embedded search engine lists neither the whole index for an id fetch
  beside `match_all` nor every other document for a kNN filter that only excludes (the seed-graph predicate on text
  units), and parses a search's `sort` once instead of at every comparison (a sorted 10k page of 50k hits: 2.1 s to
  0.8 s). `run-eval` and `run-rag` default `OPENBLAS_NUM_THREADS` to 1 (a value in the environment wins): with a BLAS
  thread per core for each kNN product, 40 concurrent local queries on the embedded stores spent about 8 times the
  CPU. Results are unchanged; on 200 MuSiQue questions on the embedded stores, 40 at once with the model calls faked,
  a local query's retrieval took about half as long (`support` 19-20 s to 9-10 s, `ppr` 23-25 s to 11 s on a loaded
  host) for a tenth of the process CPU (#602).
- Global search maps every report of one cut of the community hierarchy (packed by tokens, on the fast model), steps
  down to a shallower cut over `max_reports_per_level`, credits key points only to their reports (the numbers their
  ids hold after NFKC: "Report 2", "#2", "02", "２" and "2, 3" no longer credit the whole batch), and dynamic
  selection descends to the leaves; it makes no separate reduce call: the answer model reads the ranked key points
  (0.2.3 reduced them on `map_reduce_model_id`, Claude Haiku 4.5, into a `synthesized_summary` result) (#318, #347,
  #354).
- DRIFT is MS GraphRAG's DRIFT (HyDE primer, follow-up local searches, reduce), with one rerank per query and at
  most about 27 LLM calls at the defaults; each primer fold's reports are its answer's evidence, and its metadata
  counts follow-ups by `report_selection` (#323, #347, #541, #567).
- `auto` routes with the fast model, falls back to the first routable strategy, and starts the extractions its
  strategies read alongside the router call (one round trip fewer; the unread one still runs and is billed); query
  entities and keywords are cached (`search.query_extraction_cache_size`, 1024; 0 turns it off) per index namespace,
  so `--repeats` and comparison arms (on any namespace) pay the extraction once; short-answer calls ask for
  `search.output_ceilings` (and `evaluation.answer_span_output_ceiling`) tokens, never below the thinking budget plus
  1024 (#125, #132, #212, #224, #347, #525, #530).
- `auto` may route a question that chains facts through an entity it does not name to `iterative` (over `mix`),
  about 10 s slower at the median for those; it starts the extractions a wrapper's base reads alongside the router.
  Leave `iterative` out of `search.auto_routable_strategies` to opt out (#598).
- `mix`/`hybrid` retrievals, DRIFT steps and keyword extraction run concurrently; Neptune expansion is opt-in for
  LightRAG (#125, #132, #212, #224, #347).
- Fusion reranks before MMR and the per-type cut; hybrid search normalizes lexical and kNN hits in the retriever
  over at least 50 hits each; unused type budget goes to the others; RRF scores are plain `weight / (rrf_k + rank)`
  sums; context packing ranks by score alone (#287, #306, #317).
- Answer context: entity and relationship lines carry no `[id]` (passages, claims and reports keep theirs) and
  entity lines show the type (#521).
- Communities: Leiden leaves are bounded by `graph.community_detection.max_cluster_size` (20); a community split to
  fit stays the parent of its pieces, as MS GraphRAG's hierarchical Leiden keeps it (regrouping the pieces afresh
  recovered planted and LFR benchmark partitions worse: level purity 0.55-0.92 against 0.85-1.00), and coarser
  levels above it partition the graph of communities (more parents: 3-12% more communities, so report calls, on
  those graphs); components below `min_community_size` get no community (#314, #320, #347, #618). Names derive from
  the content id (`Level 0 Community 1a2b3c4d`) instead of the rank (#539).
- Community reports: the prompt allows only what the data supports (MS GraphRAG's evidence rule, no "strategic
  value" or "actionable intelligence" asks), numbers the entities and relationships it packs and asks each finding
  for `[Data: Entities (...); Relationships (...)]` references, kept as the cited record ids on the finding
  (`CommunityFinding.entity_ids` / `relationship_ids`) and taken out of the searched text (#618). A parent's rolled-up
  sub-community reports are numbered too and cited as `Reports (n)`, which a finding reads as the records the child's
  findings cite (a parent's roll-up findings cited nothing, so `global` and `drift` attributed a parent report to the
  few members packed raw); a range `(1-4)` reads as 1 to 4 (never past the records the input numbered),
  `【Data: ...】` as `[Data: ...]`, `Entities [1, 2]` and `Report 1` as `Entities (1, 2)` and `Reports (1)`, and
  `(2,000)` as one number, not 2 and 0, unless past the input and each listed number is a record (`(12,345)` of 400
  records cites 12 and 345). A report is titled by its name alone (an English "Report for Level 0
  Community ...:" was embedded with every report), and a rating written beside its scale reads as the rating ("10점
  만점에 7점" is 7, not 10; "10 (3 key risks)" is 10, not 3). The report stores the cited ids (an
  unindexed `findings` field): a retrieved report, and its source's metadata (each finding's ids, not its text),
  name the records each finding cites (`report_cited_ids`), pointed at the ids an incremental merge kept, and a
  stored report at the new id of a record a later run re-keys (found by its `findings_record_ids` list,
  `VectorIndexer.repoint_report_findings`); a removal leaves a removed record's id, which a query reading the records
  skips; a report stored before cites none until it is regenerated (#640, #643).
- Claims resolve only against the entities of their own text units, and ties of names, types and statuses break
  deterministically, so builds do not depend on document order (#398, #402, #404, #442).
- `indexing.reset` rebuilds without taking the suffix offline (new indices and an alias swap) and a failed reset
  keeps the previous graph and records (#331).
- An incremental run finds what a changed or deleted document contributed by the text units every item cites, strips
  shared items and re-derives them (summarizing from lines as a full build does, also when several edited documents
  share an item or spell it otherwise, when a delta folds two spellings or stored summaries into one item (one a
  removal stripped too) or splits a part off a summarized one (#624), and when the run dies between the removal and
  the commit and is resumed: the removal notes the items it stripped in the extraction store until a commit's writes
  succeed), moves an item to the id a full build gives it, and deletes extraction records nothing names (#325, #327,
  #564, #589, #592). With fuzzy resolution on, it folds a delta entity into its one best stored match (the higher
  score, then the shorter name, then the smaller one) and never joins two stored ones until a reset (#564).
- An incremental run sets the rank of a stored edge whose rank alone changed (a neighbour's degree changed) in place,
  batched, instead of dropping and adding the edge (`GraphIndexer.update_relationship_ranks`, whose default rewrites
  it): most of a delta's edge writes at a hub, 0.15 ms against 10.6 ms per edge on a Gremlin Server. A removal's
  strip does too, where it wrote each such graph edge whole (the graph write of 2,000 hub edges on a Gremlin
  Server: 0.3 to 1.0 s against 2.8 to 3.3 s, over four runs on a shared host). An id given twice is one edge with
  its last rank, on every backend.
- Re-runs reuse what is unchanged: vectors carry a digest of their text and model, so indexing embeds only changed
  texts; the `intelligent` chunker's boundary answers, the text units' translations and community report answers
  live in the extraction store; a full build keeps a stored summary of the same lines and settings; a no-op
  incremental run writes only its lease. `--force-rebuild` asks and embeds again (#527, #531, #537, #541). A reset or
  an edit translates only the text that changed (a translation asked again re-extracted the unit when the model
  answered otherwise); a report answer is keyed by its packed input, not the whole `report_generation` section, so
  a packing budget change asks only the reports whose input it changed (#608).
- The translation prompt translates a text unit as written: it no longer completes fragments, rewrites sentences or
  converts formatting to markdown, and fences the unit as data. It and the `intelligent` chunker's prompt are
  overridable (`custom_prompts.text_translation_*`, `custom_prompts.text_chunking_*`) (#608).
- The splitter cuts a paragraph longer than a chunk after a Latin or Korean sentence end (".", "!", "?" or "…"
  before a space) before it falls back to its last space (#608), and after the closing quotes or brackets of a CJK
  sentence end ("。」"), where the next chunk began with "」と言った。".
- The `graph_analysis` stage no longer computes the average clustering coefficient (about 10 s at 80,000 entities)
  or the diameter, which no stage read: `graph.analysis.statistics.calculate_clustering` and `calculate_diameter`
  load with a WARNING and are ignored (#608, #628).
- Embedding requests in flight are bounded by `processing.max_concurrency` too (at most 16 as before) (#608);
  `processing.embedding_concurrency` (16) and `processing.embedding_batch_size` (50 texts per request) set them.
- Stage cache keys cover the whole configuration and the package version (#332).
- `BatchProcessor` runs one pool of `processing.max_concurrency` items, connection pools follow the concurrency, and
  OpenSearch indexing embeds and writes 800 items of a type at a time (`embedding_batch_size` x
  `embedding_concurrency`, at most 1,000) (#296, #309, #310).
- With the doc-status registry on, a run parses only the source files whose bytes or parser changed since they were
  indexed: each record keeps its file's source digest (`DocStatusRecord.source_digest`), an unchanged file enters the
  diff with its record's content hash, and one the run processes after all (other extraction settings) is parsed
  before its attempt opens. A reset, `processing.deduplicate` or a `target_directory` export parses every file. Files
  parse in a process pool once the rest is expected to take longer than starting one. The first run after upgrading
  parses every file once and records their digests. The corpus fingerprint's read of each file computes its source
  digest too, so a run reads each file's bytes once for both (kept by inode, size, modification and change times: a
  file rewritten at its size and modification time is read again; keyed with `document_parsing.encoding` too).
- Stage-cache files are compact UTF-8 JSON, 1.2 to 1.6 times fewer bytes to write and hash on English text (more on
  text the ASCII escapes multiplied); entries written indented still load.
- Faster at query time and ingestion: the query path no longer imports datasketch and SciPy (about a second per
  process; the name keys are in `domain/ingestion/names.py`), the SQLite registry reads records by key (a full table
  scan per batch before), the local model clients share one TLS context (a model built in under 1 ms, 13-28 ms
  before), the contribution merge copies only the statement each id keeps, and an XML answer is scanned for its
  sections once.
- The `graph_analysis` stage computes no centrality (#248); `run-visualization` computes it only for a renderer that
  reads it (`BaseRenderer.needs_centrality`) (#563).
- The parser uses its own loaders on langchain-core (same text and ids; a 4,000-page PDF loads in about 1 s);
  `ParserFactory.register_loader` takes any `BaseLoader` (#460, #471). Markdown and HTML are read without an extra:
  Markdown as written, HTML through the standard library's parser (one paragraph per block element, no script or
  style); the `unstructured` extra, when installed, reads both in its place, its image installs its spaCy model
  (retried and checked against the SHA-256 unstructured pins: `scripts/install_spacy_model.py`), and an offline run
  without that model fails at once naming the install command (#534, #628). Word (`.docx`) files are
  read with the new `docx` extra (python-docx); without it they are skipped with a WARNING naming the extra (#628).
- Gleaning refines each text unit's own record and a correction changes only what that unit says (#322).
- `graph_aware`'s `retrieved_entity_coverage` and `retrieved_relationship_coverage` match by entity key (case, CJK
  spacing, quotes and legal forms ignored), not as a phrase inside a name, and count same-key expectations once
  (#563).
- `run-ingestion --s3-sync` takes the bucket from `aws.s3.bucket_name` when `--s3-bucket-name` is not given (#344).
- Settings set in code on `processing.chunking`, `indexing.neptune`, `retry` and `aws.bedrock.guardrail` are
  validated on assignment; a `chunk_overlap` not below `fallback_chunk_size` fails the load; `GraphRAGChain` refuses
  contextual grounding without `check_output` (#470, #472, #474).
- CDK: the ingestion runs one task per execution on the revision deployed with it and emits metrics per stage (#328,
  #330); queries read Neptune through the reader endpoint, so with `neptune_instances` above 1 a query right after
  an ingestion can miss its last writes for the replica lag (#566); synth warns when the guardrail stack's guardrail
  is not given to compute (#566).
- CDK: both task definitions drop every Linux capability (as `docker/compose.local.yaml`), and synth warns when an
  environment other than dev deploys the mutable `latest` image tag.
- CDK: the `awslogs` delivery mode is set, not left to the account's ECS default (non-blocking, which drops lines
  past its buffer): the ingestion task's app logs `blocking`, so the EMF records its alarms read are not dropped; the
  query task's app and the trace collectors `non-blocking` with a 25 MiB buffer.
- CDK: a plain `cdk deploy --all` attaches the guardrail it creates when `bedrock_region` is the deploy region (every
  private deploy): the tasks read its id and version from SSM parameters the guardrail stack writes, so queries and
  answers are screened without `-c guardrail_identifier`; across regions, and for a given identifier, the context
  path is unchanged. `-c create_guardrail=false` keeps a deployment without one.
- CDK: the cache bucket is versioned (noncurrent versions expire after 30 days, 1 under `pipeline-runs/`); Neptune
  keeps maintenance and backups in set windows (#519); `OpenSearchJvmPressure` follows AWS's recommendation,
  `NeptuneHighCpu` needs 3 periods, `NeptuneLowFreeableMemory` is 1/32 of the class memory, `PipelineFailures`
  treats no executions as no failure, and `cdk.json` pins strong cross-stack references (#298, #566).
- Log records of resume planning, run metrics, query processing, filter checks, the indexing collaborators and the
  Leiden clustering carry their own module's logger name (`unified_kg_rag.application.ingestion.resume`,
  `...ingestion.pipeline_metrics`, `...retrieval.query_processing`, `...retrieval.filter_validation`,
  `...storage.cross_run_merge`/`removal`/`reannotation`/`stored_items`,
  `unified_kg_rag.domain.ingestion.community_clustering`), not the pipeline's, chain's or indexing manager's; filter
  on the subpackage prefix (`unified_kg_rag.application.ingestion`, ...) (#586, #587, #590).
- Dependencies: pydantic 2.14, langchain-core 1.7.3, `langchain-aws>=1.8.1`, langchain-openai 1.7, langsmith 0.14,
  datasets 5.1, tiktoken 0.14, tenacity 9.2, boto3 1.43.122, soupsieve 4.1 (see Security); aws-cdk-lib 2.275 in the
  CDK lock (#241, #251, #265, #438, #465, #489).
- Documentation restructured around a hub ([docs/index.md](docs/index.md)) with tutorials, concepts, guides and
  references, Korean twins of the main pages and checked links; the 0.2.3 user guide is replaced by those pages
  (#337-#342, #351, #469, #542-#557, #582, #583).
- CI: development tools in the `dev` group, parallel suites on every vCPU, coverage across jobs, a layering test,
  weekly property-test exploration, license checks, and an ASH security gate (#119, #257, #297, #303, #428, #456,
  #464, #465, #470, #512, #541, #568, #578). A weekly `fidelity` workflow runs the parity tests against the original
  HippoRAG 2, RAPTOR and BenchmarkQED at pinned commits and versions (their dependencies resolved as of a fixed
  date), and the heavy RAPTOR fidelity cases that pull requests now sample (`weekly` marker); the build backend
  (`hatchling`) is pinned and ASH resolves its scanners as of a fixed date (#604, #611).
- CDK: ingestion tasks carry the task definition's tags (`project`, `cost-center`, `owner`) for cost allocation, and
  the `iac/README.md` run-task examples pass `--propagate-tags TASK_DEFINITION`; with `use_cmk` the cache bucket
  uses an S3 Bucket Key (#617).
- Internal: the configuration models module `config.py` became the package `domain/models/config/`,
  one module per section. No user-visible change; imports from `unified_kg_rag.domain.models.config` are unchanged.
- Docs: the design reference is split by topic. [`docs/design.md`](docs/design.md) is an index of every section
  with a summary and a link, the sections are in `docs/design/`, and the extension guide (§15) is
  [`docs/guides/extend.md`](docs/guides/extend.md); section numbers and heading ids are unchanged.
- `RAGOutput.sources` is typed: each is a `Source` (`content`, `source`, `score`, `metadata`; package root), a
  `TypedDict`, so still the plain dict it was. The id lists of a result's metadata (`text_unit_ids`, `document_ids`,
  `entity_ids`, `community_ids`, `source_kinds`, ...) are always lists of strings: a graph store's one-element value
  or JSON list string is decoded where the result is made. The console, MCP `kg_answer` and `run-rag` read an answer
  through one view, so they name a source's file (the last path segment, its stored attributes first), title (a
  relationship's `A -> B`) and `[n]` alike; `run-rag` builds its text and JSON output from it, the model-written
  sections an answer may cite included (`written`; `--verbose` lists them), and names a passage's file once in its
  citation line. A query a surface builds that the chain refuses (a blank question) is an `invalid_argument`
  (`RAGInput.checked`, the new `InvalidArgumentError`, exported; `ToolArgumentError` is the same class): `run-rag`
  exits 2 before any model call, the console names it.

### Fixed
Bugs present in 0.2.3.

Queries and retrieval.
- A `type` or `status` filter value matches its lowercase form too, as ingestion stores entity and claim types and
  claim statuses: `type:PERSON` matched nothing on every store.
- `@register_strategy` on a registered class with other arguments raises instead of replacing its record, which
  changed what that strategy reads for every caller in the process; the same arguments keep the record.
- A reranker that returns documents without a relevance score gives them `1 / rank`, not `1 - rank / 100`, which
  went negative past the 100th document (#619).
- Local search looks each query entity up on its own and seeds graph expansion with the entity of its name, else its
  top hit when that scores at least `search.local_search.seed_score_ratio` (0.6) of the best hit, read at equal hybrid
  weights; one lookup of the joined names seeded a wrong neighbour beside every right seed (#517, #530). A top hit
  sharing one word with the name and covering neither way (an absent "Zorblax Supplies" for "Acme Supplies") seeds
  nothing; semantic and alias hits ("NYC" for "New York City") seed as before. Local seeds compare names as entity
  keys fold them (*Stored data and reindexing*) and further at query time: a middle dot between kana, Han or Hangul
  letters ("オリオン・ラボ" for "オリオンラボ"), Arabic short vowels, tatweel, alef with or without hamza, alef maksura, Russian
  "ё" for "е" and a leading "شركة" no longer keep a name from linking, nor Latin accents a name from covering or
  seeding ("Cafe" for "Café", "Nguyen Van An" for "Nguyễn Văn An", and the letters with a stroke, a ligature or no
  dot: "Dang" for "Đặng", "Lodz" for "Łódź", "Yildiz" for "Yıldız", "Gudmundsson" for "Guðmundsson", "Izmir" for
  "İzmir"); an entity written as asked links alone ("شركة النور", not also "النور"; "Acme GmbH", not also "Acme").
  A word keeps its marks (Devanagari and Thai vowel signs: an absent "टाटा" no longer links "टीसीएस" through the
  fragment "ट") and a Thai, Lao, Myanmar, Khmer or Tai word reads as character bigrams as Han, Hangul and Kana do
  ("กรุงเทพ" links "ธนาคารกรุงเทพ"; an absent "ธนาคารกรุงเทพ" no longer links "ธนาคารกสิกรไทย"); the router reads a
  label's words the same way.
  `graph_aware`'s retrieved coverage compares names the same way, and entity grounding folds those letters as it folds
  accents.
- Local search orders its candidate text units by one shared rule (`domain/retrieval/lineage.py`, also the
  structured query result's lineage): the units most expanded entities cite, then the best-scored citing entity's,
  then first seen; an entity citing a unit twice counts once, and a lineage a graph store returns as its JSON text
  is read as its list (it was skipped).
- Graph expansion returns every seed and its neighbourhood ranked by distance (#161, #218), fetches at most its
  per-seed budget (#310), and no longer depends on the store's edge order (`search.graph_expansion.deterministic_order:
  false` keeps it) (#470, #473); an expanded entity shows its type (#567).
- A number or boolean document filter value is a keyword on OpenSearch, so a string value of the same key no longer
  fails to index (`mapper_parsing_exception`) and ranges compare as text, as documented (#566).
- Local search's frequency filter keeps the query's own entities (#218), and local search keeps its seeds when
  expansion degrades (#261); its chunk filter check and global search's step-down ask the document retriever's own
  schema (`filter_fields_for`) (#567).
- Earlier turns' entities no longer leak into a follow-up, and `memory.max_conversation_age_hours` is enforced
  (#176, #218).
- Korean BM25 recall, CJK fuzziness and NFC normalization in retrieval (#175, #177); MMR diversity compares words
  as entity linking does (`word_terms`: punctuation ignored, and Han, Hangul, Kana, Thai, Lao, Myanmar, Khmer and Tai
  runs by character bigrams), so a Thai or Khmer near-duplicate is no longer kept as distinct (#567); its words are
  read by one compiled pattern, the characters of a non-ASCII gap alone checked for marks (a walk over every
  character made the terms 5.6 times the cost of the old whitespace split); that gain is ASCII text's: Korean
  bigrams cost what they did, and Devanagari, whose vowel signs split the pattern's runs, up to 1.4 times more.
- A query is translated only when ingestion translates or the caller asks (`RAGInput.target_language`), and its
  entities and keywords are extracted in the index language even when the caller asks for another: only the text
  units carry the requested language, so they matched no entity, relationship or report (#567, #583, #619).
- DRIFT (primer, actions, HyDE) and global search's map points write in the index language (`source_language` with
  translation disabled), not always `target_language` nor a requested language, whose follow-up queries found no
  entity (#613, #619); query entities a model separates with `、`, `，` or `；` (or one per line) are split into
  entities, not read as one (#605).
- `simple` leaves the claims index out of its sweep when claim extraction found no claim (and built none), as
  `local` does: every query WARNed "Index not found" for it.
- Store failures fail the query instead of answering from no context (unreachable, denied, rejected or overloaded
  stores, a failing embedding call) (#249, #258, #261, #266); queries no longer hang on a silent store
  (`search.store_timeout_seconds`, a Neptune traversal timeout) (#258, #264); a stalled Bedrock call no longer holds
  a query for about half an hour (#522).
- Neptune reconnects after a closed websocket, a lost connection no longer leaks threads or hangs a write, and
  concurrent queries share one connection attempt (#258, #261, #263, #266, #267).
- A short OpenSearch throttling burst no longer fails a query or a bulk write (#263, #264), and a throttled Neptune or
  Gremlin read no longer empties a query's graph expansion: it is retried within the query deadline, as an OpenSearch
  query request is, for throttling, memory-limit, concurrent-modification and temporary server errors only (a
  deterministic traversal error fails on the first attempt); a long question no longer fails its lexical search, and
  long list filters no longer multiply searches (#258, #260).
- The text-units section is no longer empty for a corpus translated into five or more languages (#264).
- The answer context stays within `max_tokens`, a small budget no longer yields an empty context, and CJK sections
  truncate at a character (#247, #258); an entity hit renders as `Entity` / `Type` / `Description` lines and items
  are separated by one blank line (#567).
- A relationship without a description reached the answer prompt as `Relationship: A -> B`: the relationships index
  stores the type (`RELATED_TO` when untyped; not a filter key) and the line reads `A -[TYPE]-> B` (#562).
- With MMR on, `local` and `drift` keep every reserved text-chunk slot (#247).
- `simple` no longer ranks hits of different indexes by raw score, and each index brings its own `top_k` ×
  `retrieval_multiplier` candidates, fused on each index's min-max normalized score (rank fusion gave every index the
  same share without a reranker) and reranked as one pool before the `top_k` cut (one search kept that many across
  every index, two or three each, and lost to `naive`); it reads the summary tree where RAPTOR is built.
  Local and LightRAG incident-edge expansion keep no arbitrary hub edges; LightRAG keeps every typed edge between two
  entities; `hybrid` without keywords warns (#295, #317).
- LightRAG `mix`/`hybrid` context includes the chunks the matched relationships cite (offline hybrid one-hop
  gold-chunk recall 0.30, now 0.86, 0.96 with rerank), and incremental and full builds pick the same chunks (#521,
  #530); the pick and `local`'s support ranking of its entities' units run on a worker thread: on a corpus whose hub
  entities cite thousands of units each held the event loop for 0.2 s to seconds a query, stalling every concurrent
  one; so do the citations' lineage reads and graph expansion's results (16-39 ms of each `local` and `mix` query on
  13 hubs).
- An answer the output guardrail blocks writes no conversation memory, as a blocked query writes none (the refusal
  was saved and read by the next turn's follow-up rewrite).
- A context budget no retrieved section fits is a `context_optimization` degradation (reason `context_budget`), not
  a silent `no_context` decline, and a section-type header is paid only for a type seated: a small budget (`local` at
  `max_tokens=40`) went to the headers of every type present and seated nothing.
- LightRAG `mix`/`hybrid` (`kg_chunk_pick_method: weight`) take each matched hit's chunks as upstream does, those
  more matched hits of the side cite first, then by chunk id: in id (hash) order a chunk three hits cite, kept on the
  first, could miss that hit's slots. No run measured the change yet; one on `mix` and `hybrid` is queued.
- Hybrid search on OpenSearch 2.13 keeps the `size`-th lexical hit, kNN on lucene uses `vector_search.ef_search`,
  and a filter on an attribute an index never mapped no longer fails vector and hybrid searches (#295, #306).
- `auto` no longer routes to `global` or `drift` without community reports, and falls back to `local` only when it
  is routable (#224, #317).
- Global search: a map batch over the model's context is left unrated instead of failing, a map step that fails
  entirely fails the query or is recorded in `degraded_error`, and a fatal model error fails the query even under
  `processing.ignore_errors` (#264, #267, #348, #354, #360, #567). A dynamic-selection rating is MS GraphRAG's JSON
  rating (0-5; an unreadable one counts in `global_unrated_report_count`), not a number of a mention of the scale
  (`On a scale of 1-10, I'd rate 8` was 1) (#567, #589). A map output `json.loads` refuses is repaired as MS GraphRAG
  repairs it (a raw line break or an invalid escape in a string, a trailing comma, the points as a bare list, a quote
  left unescaped inside a description) and otherwise goes to the output fixer (one call), its shape logged (never its
  text); an object without `points` counts as unrated, no longer as a rated batch with no points. On a real model
  about 1% of map batches came back unparseable, so one global answer in five lost a batch's reports.
- A suffix nothing was ingested under fails with `No indices found` (#227); indices of another embedding model or
  dimension fail with a `ConfigurationError`, and queries embed with `models.embedding.dimension` (#232).
- `run-rag` and `run-eval` query `processing.document_parsing.index_value` when `--suffix` is not given (they
  queried `default`), and the suffix line names `indexing.additional_suffix` (#534, #536).
- A `GraphRAGChain` reused across event loops no longer stalls, and LangChain `ainvoke` on a package retriever runs
  on the caller's loop (#230, #232, #243, #300).
- A refusal to translate is no longer searched as the query, in any language or with a typographic apostrophe: the
  model answers `[CANNOT_TRANSLATE]` (*Changed*) (#292); Cohere Embed v3 no longer embeds every text as an empty
  string (#463).
- The first calls of a batch no longer fail with "dictionary changed size during iteration", and a call that failed
  once no longer fails its item for good (#369, #378).

Ingestion and incremental indexing.
- A `.txt`, `.md`, `.csv`, `.json` or `.html` file that is not UTF-8 and whose encoding is not detected (a binary file
  with a text suffix) fails to parse and counts as failed, as a pre-parsed document JSON of such bytes fails to load:
  it was decoded as latin-1 and indexed as text units of garbage.
- A chunk of whitespace only makes no text unit: a chunk size of a few characters or tokens (`fallback_chunk_size:
  1`) cut the spaces between words into units of their own, and the run failed with `missing embeddings`.
- A stage that failed because its model calls did keeps their dominant cause: a model server that was down fails
  it as the `ModelUnreachableError` naming the server (`error_class` `model_unreachable` on the stage result, the
  `run-ingestion` JSON and the run span), a store as its `StoreConnectionError`, a failure a known-good request
  met too as the model's or a setting's, and throttling, a server error or a timeout that outlasted the retries as
  the model's, its quota's or the service's, with how many calls it ended (`error_type` the model error's, named by
  type, code and status, never its text); it said "produced 0 outputs. Check the stage configuration", class
  `failure`. A failed batch item logs its error's digest, not its text, which may quote the item. The failed-units
  summary of a run that stopped before indexing no longer says they were indexed.
- An extraction, claims, gleaning, report-findings or chunk-boundary section that lists elements reads as empty when
  it holds a short "nothing here" marker, in any language (one line of at most three estimated tokens:
  `<relationships>없음</relationships>`, `なし`, `None.`, `Keine`): only `None`, `N/A`, `null`, `nil` and `-` did,
  so another answer failed its text unit, which was retried on every run. Longer text there may be the list written
  as prose: it gets one output-fixer call, and a repair that still holds text only is read as empty, counted
  (`sections_read_empty_from_text` in the graph and claim extraction stats) and logged with the section and its
  length.
- With description summaries on, an incremental run no longer extends a stored summary with a delta edge's
  description when the derivation moved part of it to another edge (a delta that resolved `Vendor Inc` into `Vendor`
  where the stored graph keeps them apart): the summary held a line the edge no longer states, unlike a full
  build's (#640). Nor when the moved and the kept lines share a text unit (a delta that resolved `(주)벤더` into
  `벤더`): an edge with an endpoint the derivation split off is summarized from its lines (#644). Nor when the
  derivation folded another stored spelling into the item (a delta `Depot -> Vendor` edge that folds the stored
  `Depot -> Vendor Inc` into it): the extended summary lost the folded edge's line (#648). An extended description
  is marked as made from the lines it stands for, also under the summary threshold, where it was left unmarked and
  every second run summarized all of the item's lines again (a hub in 600 documents: 28 KB of summary input every
  second one-document run); a stored extension a run before this left unmarked is summarized once more.
- A document's doc-status registry namespace and its artifacts' index suffix follow one rule
  (`store_names.index_suffix`): an `index` value no store accepts, which a pre-parsed `Document` JSON can carry,
  fails the loading stage naming it instead of keying the document's record under a namespace no index has (#628).
- One index language (`index_language`: `target_language` when translation runs, else `source_language`) for every
  component: with translation disabled, extraction, gleaning, description summaries and community reports were
  written in `target_language` and the graph indexes analyzed for it while the text units, the summary tree and the
  queries used `source_language`, so the graph held a second language. The community report prompt names its
  output language. Claim dates written as `2024年3月15日`, `2024년 3월 15일` or `2022年第3四半期` read as calendar
  dates and placeholders such as `不明` or `미상` as unknown (#605), and so do `2024. 3. 15.` and a day followed by
  its weekday, `2024年3月15日(金)` (#612), a month alone in the dotted form (`2024. 3.`), a Japanese era's or the
  Minguo calendar's year (`令和6年3月15日`, `令和元年`, `民國113年`), the German, Spanish, French, Italian, Portuguese
  and Russian month names (`15. März 2024`, `15 de marzo de 2024`, `15 марта 2024 г.`), and placeholders however
  spaced (`해당없음`, `未詳`) (#624).
- Claims: the claim prompt names the output language of `<description>` (the index language, as extraction's
  does), states that a claim's subject is one of the unit's listed entities (the resolver drops any other) and asks
  for `NONE` when a claim has no object; a claim with an empty, `NONE`, `UNKNOWN` (or another language's "none")
  object is kept under one `NONE` literal instead of dropped or split in two; a unit whose record states no entity
  is not asked (its claims could resolve to nothing); and a claim whose statements disagree (`TRUE` and `FALSE`) is
  `disputed`, in a full build and incrementally, where a majority vote read a tie as `FALSE` and an incremental run
  kept the stored status whatever the new documents said (#624). A status is read into the prompt's vocabulary
  (`true`, `false`, `suspected`, `disputed`, `unknown`, as stored: `True.` is `true`, an unrecognised word `unknown`)
  at extraction and in every merge, so a stored off-vocabulary status no longer disputes the same one (#640). The
  words read are the prompt's and a few plain synonyms, the same in English, Korean, Japanese and Chinese (#644):
  `confirmed` and `verified` are `true`, `denied` and `refuted` `false`, and `uncertain` and `unverified` (`불확실`,
  `未確認`) `suspected`, as MS GraphRAG's SUSPECTED ("not verified") says (Korean read them as unrecognised); the
  claims whose status is none of them are counted in the `total_unrecognised_claim_statuses` metric (#644). As MS
  GraphRAG's claim prompt, built around the allegations a text reports, the prompt takes an allegation or suspicion
  the text reports as a `SUSPECTED` claim saying who alleges it, where it left out all speculation, and keeps
  `DISPUTED` for conflicting information; only the author's own opinions are left out. A `true` or `false`
  restatement settles a `suspected` claim, `true` and `false` restatements together dispute it (a reworded statement
  is another claim). A claim's id holds its statement (the description's entity key, without the spacing a dense
  script leaves optional: `환경법 위반` is `환경법위반`) beside its subject, object, type and dates: claims of one
  type about one subject with no object or date were one claim, their statuses merged ("accused of bribery" read as
  confirmed by "fined for pollution"), where MS GraphRAG keeps one row per statement; only a restatement merges,
  under the spelling most of its statements write (then the smallest, where the smallest alone took a capitalised,
  double-spaced one).
- An entity without relationships no longer adds a level to the community hierarchy: it made a single root over
  the other communities read as a partition, so global search's cut depths depended on it (#608).
- A model answer that corrects itself is parsed by its last complete answer (each XML section keeps its last closed
  occurrence; the JSON reader the last object that parses, preferring the caller's keys); a single cut-off answer
  is still flagged, and nameless entities in complete sections are retried as malformed (#532, #536, #541, #560).
- Output that parsed with the wrong shape (sections saying `None`, one wrapping element, prose, no section) goes to
  the output fixer instead of failing or being read as empty; a field holding markup is read as its text
  (`coerce_llm_text`) (#565).
- Incremental runs strip shared items instead of deleting them, repair interrupted runs, keep resets and deletions
  inside their namespace, merge a claim another document stored, keep one claim across spellings of an entity, and
  carry the stored entity's name on a new edge (#163, #185, #200, #214, #252, #290, #325).
- An unreadable doc-status registry fails the loading stage (`DocStatusRegistryError`) instead of rebuilding (#186);
  incremental indexing follows the extraction settings and stops before writing after a change of the embedding
  model, languages or analyzers, or onto a suffix built with the registry off (#224, #231, #233).
- An entity none of whose statements gives a confidence keeps none (stored as 1.0) in every merge: the statements'
  merge and the incremental merge read a missing one as 0.0, graph resolution as 1.0, so an incremental run could
  store 0.0 where a full build stored 1.0 (`base_processor.merged_confidence`).
- Two relationships whose endpoint names or type hold a `:` no longer share an id: `A:B -> C` and `A -> B:C` hashed
  one string and merged into one edge. Such ids are hashed from a JSON list (`shared.utils.id_content`); others keep
  theirs. An edge an extraction record already holds keeps its id until the unit is extracted again.
- A vector write counts an item it could not prepare (its embedding failed) in its items: 8 such failures of 7
  written read "8/7 (114.3%)", so `indexing.max_failure_rate` failed the stage below the configured rate.
- `run-rag` text output prints a failed query's error once (it printed "Error executing query:" and "Error:").
- A rejected entity, relationship, claim, community or report write (under `indexing.max_failure_rate`) no longer
  records the documents owning it `FAILED`: the item is noted in the extraction store (`pending-writes`) and the next
  run writes it again without extracting anything. Re-extracting the owners re-extracted every document a hub entity
  cites, on every run its write kept failing. Only a failed text-unit write fails its document. A commit over the rate
  notes its rejected items too, though its documents stay unrecorded: it also wrote what its merge derived for other
  documents, and removing an unrecorded document then deleted a kept one's edge left at the removed one's entity.
  When the note itself cannot be written, the registry documents owning the failed items' text units are recorded
  `FAILED`, over the rate too, those outside the run included (only the run's were, so that kept edge was lost).
  So are, over the rate, those of a write that raised (a timeout) instead of naming its items: noted, the items as
  the commit merged them joined the next run's delta of the same documents and could drop one of its edges for good.
  The items of that kind in the notes the commit read stay noted, as read, and so do those it wrote citing no text
  unit of the run (an endpoint of a noted edge, with its new rank): deleted with the note or left unnoted, they were
  lost (or kept a stale vector rank) when the run ended (killed, or its registry write raising) before their
  documents were recorded `FAILED`.
  A noted item is cut to the units the next delta does not write again: a retried document's own units kept in it
  wrote it again as resolved when noted, beside the delta's item, at an entity a removal may have deleted since.
- Deleting a document under a non-default suffix strips it from shared claims, a deletion-only run checks the
  configured suffix, and a run whose new documents name no entity still commits them (#248, #252, #256).
- `indexing.reset` reusing a pipeline id rebuilds from the whole corpus, fails when the registry cannot be cleared,
  never keeps the old graph beside a partly written new one, and two rebuilds within a second no longer share an
  index (#221, #233, #299, #305, #346).
- Two corpora in one namespace holding the same file no longer share text units, and store sets with other index
  prefixes no longer share a registry namespace (#283, #327).
- Neptune no longer loses edges when interrupted, a vertex write replaces its stored properties, and OpenSearch no
  longer stores a description cut at the Neptune cap (#252, #294, #377); an edge write looks its endpoints up by
  vertex id (property-mode ids read in one request per batch), so its cost no longer grows with the vertex count of
  every tenant on the cluster (1.5 s an edge at 21k vertices) (#626). A vertex's multi-valued property is written
  1,000 values a request (a hub's 5,000 text units failed with `QueryTooLargeException` under load), and that error
  is no longer retried as it stands. Such a set's stored values are dropped only after every new value is added, so
  a run killed in between leaves the old values beside the new ones, never part of the set.
- A store error while preparing or clearing fails the stage, a lost create or delete response no longer fails a
  build, a failed delete batch counts every id, bulk errors name their cause, and indexing memory no longer grows
  with the corpus (#252, #265, #294, #431, #432, #440).
- Community detection survives NaN, infinite, zero and negative strengths, keeps its coarser levels, merges a small
  community into its heaviest neighbour and is the same in every process (#250, #288, #304, #308, #343); a failed
  parent report no longer marks its documents `FAILED` (#248).
- Community report input is packed edge by edge as MS GraphRAG's `sort_context`, with claims listed (241 instead of
  126 relationships in the same budget on a synthetic grid) (#517).
- The XML parser keeps `&`, `<`, repeated siblings and unclosed sections, fails truncated responses and no longer
  stores `{}` for an empty element (#165, #174, #182, #213, #407, #452).
- Graph quality: gleaning no longer revives rejected entities or overwrites descriptions; claims no longer resolve
  onto another entity; CJK names with another head character no longer merge; communities no longer duplicate (#201,
  #203, #213, #214); gleaning corrections resolve within the refined unit (#220, #291, #304, #308, #322).
- Gleaning lists each entity with its type, gives the schema's type blocks and asks for `<confidence>` and
  `<strength>` on extraction's scales (gleaned items took 1.0 for both) (#565).
- Entity resolution takes a merged entity's type from the member types documents state most when the winning name
  has none (#565); merged items carry every document's filters, edges follow merged names (#250, #304).
- `entity_confidence_threshold` applies per chunk, and `entity_grounding.action: penalize` applies to gleaning
  additions (#250, #291).
- Descriptions: an over-long one is re-summarized map-reduce (#250); a summary over the threshold is not summarized
  again (#523); the translation and summary prompts name the language ("Korean", not `LanguageCode.KO`) (#565). The
  summary prompt follows MS GraphRAG's: it names the entity (both ends of a relationship) in the third person, where
  it forbade the name, and resolves contradictions, stating one the descriptions do not settle.
- Unresolved claims are not indexed, an entity named only in a relationship gets its suffix and filters, and
  deduplication prefers an indexed copy (#220).
- Chunking and translation errors are no longer swallowed, a chunk-boundary error falls back to a size split with a
  WARNING, and the `intelligent` chunker splits a one-line pre-chunk by size without a call (#250, #289, #565). A
  chunk the model's boundaries left over `max_chunk_size` is split as the size fallback splits, its pieces under
  `min_chunk_size` folded into their neighbours (a three-character tail was a text unit of its own) (#624).
- `DataIngestionPipeline.run(source_directory)` ingests the directory it is given (#227).
- Resume and caching: a pipeline id resumes; switching a stage on runs it; a new suffix or scope recomputes; turning
  the registry off rebuilds; `--force-rebuild` writes its outputs; `--resume-from-stage` ignores case; generated ids
  no longer collide; a cached output that no longer validates is a miss (#223, #248, #259, #564).
- `--continue-on-error` records crashed documents `FAILED`, not `PROCESSED` (#223).
- A `pipeline_metadata.json` holding valid JSON but no run's record (an array, say) no longer fails every save of
  the run: `--force-rebuild` replaces it (#621).
- `run-ingestion --s3-sync` keeps a stopped task's finished stages, its checkpoints no longer expire after a day,
  and a SIGTERM no longer hangs it; the CDK tasks run under an init process (#316, #326, #433).
- A retried Step Functions execution resumes at the failed stage (#223).
- The summary reports cache hits and restored stages, `run-ingestion` says why it exits 1, and a failed stage's
  error is logged once (#227, #248, #439).
- A file no loader reads (a missing extra, an unimported plugin) no longer reads as deleted: an incremental run
  keeps what it indexed, and a WARNING names the extra to install (#518).
- A failed read of stored entity names under fuzzy resolution fails the run instead of storing near-duplicates
  (#564).

Evaluation, visualization and tuning.
- A judged context built from a hit's fields (one without `content`) holds the unit's translation into the index
  language: its field was named after the `LanguageCode` itself (`translated_text_LanguageCode.KO`), so none was read.
- Judge failures are recorded per query and failed scoring exits non-zero; a failed RAGAS run marks only its own
  metrics (#158, #210, #219).
- RAGAS skips `faithfulness` without context, counts each context once per batch, judges with its own metric
  objects, and stops when cancelled (#246, #366, #386, #393, #399).
- `run-eval` reports an invalid or missing dataset with exit 2 (#227, #230).
- `run-eval` result and comparison files (with their `.csv` and `.md`), `prepare-benchmark` datasets and corpora,
  `run-prompt-tuning` outputs, static charts and `Document.to_json_file` are written atomically: a run stopped
  mid-write left a truncated file (a JSON file a later `--from-results` refused, a tuned-prompts file over the
  previous one). A symlinked file stays a link (the file it points to is replaced), a replaced file keeps its
  permission bits, a fifo is written in place, and `/dev/stdout` (`/dev/fd/N`, `/proc/self/fd/N`, a link to one)
  is written through its descriptor, so `--output-path /dev/stdout > out.txt` (or `>>`) keeps what else the run
  prints (a file open to update ends where the write does; one open read-only is refused with its path). A file
  its directory will not let be replaced (read-only, on a read-only file system, a bind-mounted file) is staged in
  a temporary file and copied in once written, so a failed export still leaves it whole; a file that would refuse
  the copy too (read-only itself) fails before the export streams, with its own error and path. A copy that fails
  once begun (a full disk), or is refused because another writer replaced or removed the file meanwhile (checked
  just before the copy, also when the file is opened only then), keeps the staged file and names it in the error,
  and `fsync` flushes the copy too; a write that asks for `fsync` flushes the directory after the rename where it
  may. A valid name of 218-255 bytes (about
  73 or more Korean or Japanese characters) is written atomically: its temporary name is cut to fit the directory's
  name limit (255 bytes, 143 on eCryptfs, 255 where the file system says none).
- `graph_aware` matches a word through its possessive and finds a Latin word or number inside Chinese or Japanese
  text (`AWS` in `答案是AWS公司`) (#516, #563).
- `run-visualization` rejects unknown `--renderers` and invalid data (exit 2), lays out only the drawn nodes, keeps
  physics off when `interactive` omits it, and exits 1 naming each failed renderer (`failed_renderers`) when another
  succeeds; the centrality chart no longer draws a missing value as 0.0, and log-scale histograms include the
  largest value (#246, #255, #292, #353, #563, #576).
- `run-prompt-tuning` profiles with the `graph_extraction` model, writes types in uppercase, logs no model output at
  ERROR and rejects `--max-docs` below 1 (#227, #292, #353).

CLIs, configuration and library.
- A config with a wrong type, invalid YAML or a missing file is a usage error, an empty config loads the defaults,
  and `custom_prompts` overrides are validated at load (#158, #178, #230); `ConfigurationError` replaces bare
  `ValueError`s (#297).
- Index suffixes and prefixes are validated at load and on the command line (#367, #372, #374). Two index prefixes,
  or the two graph label prefixes, that can name the same store (equal, or one is the other followed by `-`) fail the
  load, and a search hit's section comes from its index's exact prefix: with nested prefixes every entity hit read as
  a text unit. `RAGInput.suffix` and every entry point's namespace (`resolve_namespace`) take the stores' rule too
  (lowercase letters, digits, `-`, `_`): a library query with the suffix `acme*` read the build record of every
  namespace the wildcard matched before the search refused it.
- `run-rag --filters`: repeated flags add up; a pair without `:`, a blank, duplicate, unknown or `None` value is a
  usage error (#373, #408, #411, #443). `run-rag --interactive`: a line is a command only as a whole, `set-filter`
  keeps whitespace and refuses unknown keys (#353, #413, #416, #426, #428).
- `run-rag` documents conversation memory as in-process (#224).
- `GraphIndexer.delete_by_id` without a suffix acts on the default suffix (#344).
- Used as a library, log records reach the host's handlers without raising on `structlog` fields, a host's root
  handler gets the plain message, and importing the package configures no logging and leaves `sys.path` alone (#178,
  #245, #251, #255, #528).
- `index_settings` keys reach the indices in either spelling (#260, #404).
- A query whose model client fails with its own error after its retries (Ollama's `ResponseError`, httpx's
  `RemoteProtocolError` or `ReadTimeout`) raises a `LanguageModelError` (a `ModelError`, as documented), the client's
  error as its cause; it raised the raw error.

Deployment (CDK).
- With a `bedrock_region` other than the deploy region the dashboard's Bedrock widgets read that region, where the
  calls publish their metrics; the synth warns that the `BedrockThrottling` alarm, which can read only the deploy
  region, cannot fire there.
- Alarms deliver notifications (the topic policy allows CloudWatch to publish), the corpus no longer expires with
  the cache prefixes, multi-node domains get replicas, timed-out runs alarm, and `cdk destroy` leaves no fixed-name
  resources (#157, #166, #211, #534).
- The failure notification renders any error and retries its publish; the Gremlin-errors alarm needs 3 minutes
  (#219, #254); dev and prod in one account no longer trip each other's alarms, and Neptune alarms watch the writer
  (#303, #330).
- A CDK deployment indexes Korean text (#282).
- Context values are validated at synth, a misspelled key names the closest one, `max_azs=1` and an odd
  `opensearch_count` over 2 AZs fail, and a zone-aware domain spans up to 3 AZs (#224, #227, #298, #345).
- The task role gets `bedrock:CountTokens`, so deployed stacks count tokens exactly (#298).
- A deploy that replaced the ingestion task definition (a new `image_tag`, guardrail, analyzer, size, tracing or
  secret) failed on the cross-stack export, or left the state machine on the old revision (#558).
- `cdk destroy` of a `removal_destroy` environment no longer fails on a late access log in `CacheAccessLogs` (#583).
- `bedrock_model_arns` with a `*` region, as documented, no longer fails the cdk-nag synth; an `env_name` too long
  for the cache bucket or guardrail name fails the synth (not the deploy); an odd `opensearch_count` synthesized
  without an account says why only 2 AZs are seen; the endpoint count in `iac/README.md` is six (#617).
- Configuration: `aws.opensearch.password` with `allow_anonymous` (the password was dropped) and `use_iam` with a
  username or password (ignored) are refused; a negative `search.fusion.fusion_weights` value is refused. A source
  directory that is a file raises `ConfigurationError`, and creating an OpenSearch index that exists raises
  `AWSServiceError` without being logged as an unexpected error (#617).

### Security
- An atomic write's temporary file (beside the file, or staged in the shared temp directory) is created 0600 and
  given the file's mode only at the rename, so other local users cannot read a private file's new text while an
  export streams; it was 0644 under the default umask.
- The image upgrades `zlib1g` to the Debian security release fixing CVE-2026-76844 and CVE-2026-85091 (HIGH),
  which the base image still carries, so the image scan passes (#632).
- Pinned floors for advisories: pypdf 6.21.4 (seven high-severity denial-of-service advisories, e.g.
  GHSA-5849-834g-hvw5), filelock 4.2.1 (nine advisories, GHSA-v4x8-3wr5-3wq8 high; an override lifts
  `unstructured`'s cap; locked at 4.2.5), Pillow 13.0.0 (GHSA-p4wg-p73j-c528 and others), `unstructured>=0.24.1`
  (GHSA-4mvj-m6j5-pmf7, GHSA-8mgp-746c-j5xp, the stored XSS GHSA-v5mq-3xhg-98m9), `langchain-openai>=1.1.14`
  (GHSA-r7w7-9xr2-qq2r), `langchain>=1.3.9` in `eval`, and pyarrow 26.0.1 in `eval` (CVE-2026-92287; no Parquet is
  read, so it was not reachable); the lock, not a floor, takes certifi 2026.10.23 (GHSA-6q48-6c7w-9gw2) and, on every
  supported Python, soupsieve 4.1 (CVE-2026-126189 to CVE-2026-126193) (#307, #426, #430, #455, #520, #580, #723, #746).
- Document attribute filters no longer leak excluded documents: they apply to relationships, claims, community
  reports (which carried the first entity's attributes) and graph expansion (which walked every edge), and a removed
  document's values stop matching what outlives it. The graph retrievers check filters as OpenSearch does (an
  unknown operator, a null or empty range raises `InvalidFilterError`), and a string value is converted to the
  field's type (`true`/`false`, `1`/`0`, `yes`/`no`; `in_schema:maybe` is refused) (#354, #356, #360, #370, #376,
  #381, #479, #483, #490, #581). See [filters](docs/reference/filters.md).
- A guardrail-blocked answer returns no sources, search results or model-written query texts, and the query span
  records only the screened query (#345). With `check_output`, the rewritten and translated query, its entities and
  LightRAG keywords (`processed_query`, `search_results.query`) are screened as model output, alongside the answer's
  check (with the synthesized results, not one round trip after another).
- IaC: queries run under a read-only role that cannot write through a `_search` path, lists only `eval/` and has no
  DynamoDB access; `bedrock:ApplyGuardrail` is granted on the configured guardrail only; unused Neptune, S3 delete
  and `GetInferenceProfile` actions are dropped, and private-mode endpoint policies admit only the account (#204,
  #211, #319, #345).
- Logs carry no query text, entity names or model output at INFO, no local variables in tracebacks, no ANSI codes
  when piped, and no relationship endpoints or output previews from gleaning; an evaluator or judge error, and a
  model call's a query, a search strategy, an ingestion step or prompt tuning absorbs (rerank, translation, planner,
  DRIFT, global and iterative steps, extraction, gleaning, chunking, reports, batch embedding), is logged as its type,
  a digest and where it happened (`log_failure`: the type chain and `file:line` frames, never the message), its text
  and traceback at DEBUG; an outage, the deadline or a refusal has its own message and is logged with it
  (`log_error`, one rule for MCP, the console, every CLI, ingestion and the stores' and retrievers' error lines,
  each logging all but a refusal and the deadline), as is a message the package composes itself (a stage failure
  named by its cause); the console answers an error no handler claimed itself, so the server logs no raw exception;
  a unit test over the whole package fails on a new INFO+ log call that passes an error (#156, #173, #245, #255,
  #606). An error is named by its type, the service's error code and HTTP status and, for an OS or decode error,
  its errno and path or its position (no data). A library's records at INFO and above on the CLIs' handlers (ragas's
  failed judge job, `langchain_aws`'s failed call) keep their logger, level and message template, their arguments
  and traceback replaced by digests. An unexpected failure's text is masked, as on the console's pages, in the CLIs'
  output and JSON `error` (it reached the Ingest and Evaluate pages), in a stage's recorded `error_message` (the
  run's metadata and S3 checkpoint), in a failed answer's `run-eval` result, which names its class and type, and in a
  degraded answer's `RAGOutput.search_metadata["error"]` (`processing.ignore_errors`); each answer's log lines carry
  its dataset `query_id`.
  The text is closed where it enters: a store write records an error by its name and digest (`IndexingStats.add_error`
  takes the exception or the package's own words) and a rejected bulk item by its error types, status and id (a vector
  dimension mismatch by its numbers), never its reason, which quoted the rejected value; so the indexing stage's
  failure names its first error again. A SQLite store's error names its cause by result code (`SQLITE_READONLY`), and
  a store error the package wraps shows its operation or URI and its cause's name (`caused_by`;
  its log line also says where the cause happened, a saved result names the cause once), and an evaluator that fails to
  start or a result that cannot be processed is named in the saved results as an answer's failure is. The guard also
  follows an alias, a gathered outcome, `traceback.format_exc()`, any logger, `bind` and an error's text kept for later,
  and fails on an `add_error` text the package did not compose (a call's result, a reply's field).
  A library's record is digested once for every handler, a non-string message and a Python warning (by category and
  location) too, uvicorn's access path drops its query string and the console's uvicorn logs through the same filter; an
  error is named by an OpenSearch, `openai` or Neptune engine code, an HTTP (urllib's too) or Gremlin status and a
  package error's cause. SECURITY.md says what stays outside the rule (file paths, a library's own stderr) and what
  result output holds.
- Spans carry an error's type and a digest of its message (`kg_rag.error_digest`), not its text or stack, unless
  `observability.capture_content` (then through `redact_patterns`): a judge's or parser's error quoting corpus text
  reached Langfuse or Phoenix with capture off. A model server that cannot be reached is named by its URL without
  userinfo or query, which may hold a key (the message reaches logs, `run-rag` JSON, MCP callers and the failure
  notification).
- CLI output escapes the data it prints, and `run-rag` strips terminal control characters (#173, #408).
- Prompts delimit corpus and retrieved text as data that cannot close its tags, the community report's claim lines
  included (#179, #182, #565); the LLM XML parser never resolves DOCTYPE entities (#578).
- Importing the package loads no `.env` file; the CLIs read only `./.env` and never override the environment (#224).
- ragas sends no usage telemetry unless `RAGAS_DO_NOT_TRACK=false` (#361).
- `pipeline_id` must be a single path segment; metadata filters are documented as relevance filters, not access
  control (#173).
- Interactive graph tooltips are escaped (#180).
- The compose containers drop all capabilities and run with `no-new-privileges`, the data-plane image declares
  `HEALTHCHECK NONE`, and retry jitter draws from `random.SystemRandom` (#307).
- The data-plane image drops the AWS CLI (the entrypoint syncs the corpus with `docker/s3_sync.py`, on boto3) and
  uv, is built on Python 3.12.16, and keeps the venv read-only to the app user: 939 MB instead of 1.98 GB, and no
  HIGH or CRITICAL finding with a fix. CI scans both images with Trivy (pinned by digest) and fails on such a
  finding (`.trivyignore.yaml` lists accepted ones with their reason and expiry) (#617). The build reinstalls the
  package from the copied source and fails unless the installed files are that source (uv's cache keys the project's
  wheel by its version, so a warm cache had put an earlier commit's code in an image); the image keeps the digest
  (`/app/.venv/unified-kg-rag-source.sha256`, `scripts/package_digest.py`), which the CI docker job checks.
- Releases attach SHA-256 checksums and a CycloneDX SBOM of the locked dependencies with each package's licence and
  the package version, with a signed build provenance attestation of the distributions (`gh attestation verify`)
  (#617).
- IaC: the ingestion role cannot change OpenSearch cluster settings or plugin configuration (writes under
  `_cluster`, `_plugins` and `_opendistro` are denied), nor write snapshot repositories, templates, ingest or search
  pipelines or stored scripts (`_snapshot`, `_index_template`, `_component_template`, `_template`, `_ingest`,
  `_search/pipeline`, `_scripts`) (#636, #641); the logger-credential semgrep finding is suppressed on each
  matched line, not the whole package (#617).
- CI audits every locked runtime dependency with pip-audit (`.github/pip-audit-accepted.txt` lists the two accepted
  advisories, diskcache PYSEC-2026-2447 and ragas PYSEC-2026-3046, in the `eval` extra on paths it never runs, each
  until a date past which it gates again) and
  checks the licenses of the npm packages the console bundles; the secret scan suppresses in tests only the three
  detectors synthetic credentials trip, so a real-format key there fails it.
- A failed query step (routing, query processing, follow-up rewrite, context optimization, the answer and its
  stream, conversation memory) or claim extraction step logs its error as its type and a digest, its text at DEBUG,
  as the evaluators do (#617).

[Unreleased]: https://github.com/awslabs/unified-kg-rag-on-aws/compare/v0.4.0...HEAD
[0.4.0]: https://github.com/awslabs/unified-kg-rag-on-aws/compare/v0.3.0...v0.4.0
[0.3.0]: https://github.com/awslabs/unified-kg-rag-on-aws/releases/tag/v0.3.0
