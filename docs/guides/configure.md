# Configuration

> 🇰🇷 한국어판: [configure.ko.md](./configure.ko.md)

Copy the template and point every CLI at it with `--config-path config.yaml`:

```bash
cp config-template.yaml config.yaml
```

A config file holds only the keys you change; the others keep their
defaults. Every key, its type, default and description is in the generated
[Configuration Reference](../reference/configuration.md), and the keys most
deployments set in its short [Essentials](../reference/configuration-essentials.md)
page; this page covers what needs more than a table row. Model choice is in the Model Catalog's
[Model selection notes](../reference/models.md#model-selection-notes), query
and answer screening in [Guardrail](./guardrail.md), and tracing in
[Observability](./observability.md).

## How configuration is loaded

Each layer overrides the one before:

1. **Built-in defaults** (`unified_kg_rag/domain/models/config/`). Without
   `--config-path`, a CLI runs on these plus the environment.
2. **The `backend` preset**: `backend: local` (or `--backend local`) fills in
   the local providers and stores for every key the file and the environment
   leave unset ([Local mode](./local-mode.md)).
3. **Your YAML file**. A dict-valued key (such as `logging.library_levels`)
   replaces the whole default dict, it does not merge.
4. **Environment variables** ([below](#environment-variable-overrides)).
5. **Provider flags** (`--backend`, `--llm-provider`, ...). Switching
   `--backend` drops only what the old preset filled in, never a value you set.

To see what a command will run with, add `--show-config` to it (any CLI that
takes the provider flags): it prints the effective configuration, secrets
masked, and exits 0 without running. With `--origin` it prints each setting a
layer sets or that is not at its default, with the layer its value comes from:
`flag`, `env <variable>`, `file <path>`, `preset backend=<backend>`, or
`derived` (a path resolved against the file's directory). `--output-format
json` prints the same as JSON where the command takes it: `config` (with
`--origin`, `settings`, a list of `key`, `value` and `origin`) in the
document every CLI prints, with `version`, `status` and `exit_code`.

```bash
run-ingestion --config-path config.yaml --show-config --origin
# processing.max_concurrency = 20  (preset backend=local)
# search.reranking.top_k = 7  (env UKR__SEARCH__RERANKING__TOP_K)
```

The layers are validated together, so a file may name a local embedding model
and leave `backend: local` to a flag or a variable. An error names the layer
that brings it. A wrong type or value
(`Configuration validation error: ...`; a number setting is finite, so
`.inf` and `.nan`, or `inf` in a `UKR__` variable, are refused: an optional
limit is lifted with `null`), invalid YAML, a missing
`--config-path` file and an unknown key (in the file or as a `UKR__` variable)
are usage errors (exit 2). Unknown keys are refused because a misspelled key
silently keeps its default (`Config.model_validate` in Python refuses them
too); `--allow-unknown-keys` (`allow_unknown_keys=True` for `get_config`) logs
a WARNING per key and drops it instead.
A moved key fails naming its replacement
([Moved keys](../reference/configuration.md#moved-keys)).
A setting that loads but does nothing is named in a WARNING: a provider
setting the configured provider does not read (`providers.llm.temperature`
with Bedrock models, the Bedrock model knobs with a local one,
`models.rerank` with `providers.rerank.kind: none`), and a setting you give
another value than its default where nothing reads it: under a block
switched off (`processing.gleaning.max_rounds` with
`processing.gleaning.enabled: false`) or ruled out by the setting that
selects it (`processing.deduplicate_similarity_threshold` without
`processing.deduplicate`). The stage caches leave such a setting out of
their keys by the same rules.

Retries are configured in one section, `retry`, with one profile per
caller: `model` (Bedrock embeddings and query-time calls), `ingestion_item`
(each ingestion LLM item), `model_server` (an OpenAI-compatible or Ollama
server), `graph_store` (Neptune and Gremlin indexer requests), `query_store`
(OpenSearch, Neptune and Gremlin query reads), `bulk_item` (OpenSearch bulk items) and
`registry_batch` (DynamoDB doc-status batches). Each profile sets
`max_attempts`, the backoff (`base_delay_seconds`, `max_delay_seconds`,
`jitter`) and a wall-clock budget (`max_total_seconds`), and keeps its own
defaults for the keys it leaves out; `judge_max_attempts` counts the RAGAS
judge's attempts. Every attempt count includes the first attempt; `1`
disables the retry. Two callers' clients also retry on their own inside each
attempt, and the counts stack: `retry.model.client_max_attempts` (6) is
botocore's requests per Bedrock call of ingestion and evaluation (a query
call's is `search.model_max_attempts`), `retry.bulk_item.client_max_attempts`
(6) the OpenSearch indexing client's; the other profiles have no such key.
The flat keys of earlier configs (`retry.max_attempts`,
`retry.base_delay_seconds`, ...) still load, with a WARNING, into every
profile each one governed
([Deprecated keys](../reference/configuration.md#deprecated-keys)); set the
profile keys instead.

```yaml
retry:
  ingestion_item:
    max_attempts: 8        # more patience with a throttled Bedrock quota
```

## Settings most runs change

| Key | Default | Change it when |
|---|---|---|
| `aws.region_name` | `"us-west-2"` | Stores in another region (Bedrock follows unless `aws.bedrock.region_name` is set) |
| `aws.neptune.endpoint`, `aws.opensearch.endpoint` | `null` | Always on AWS (the CDK stack injects them) |
| `providers.doc_status.enabled` | `false` | [Incremental indexing](../guides/incremental.md) |
| `models.default`, `models.fast` | Claude Sonnet 5.5, Claude Haiku 5.5 | Other models ([notes](../reference/models.md#model-selection-notes)) |
| `processing.max_concurrency` | `40` | Lower on `ThrottlingException` retries, raise if quota allows |
| `processing.graph_extraction.entity_types` | 7 generic types | [Domain adaptation](./domain-adaptation.md#entity-types) |
| `processing.translation.target_language` | `"en"` | Another corpus or answer language ([Multilingual](./multilingual.md)) |
| `processing.claim_extraction.enabled` | `false` | Claims in `local` search (one more LLM call per text unit) |
| `processing.document_parsing.namespace` | `null` (`default`) | Separate corpora or tenants ([Namespace](../concepts/scopes-and-namespaces.md#namespace)) |
| `indexing.methodologies` | `[graphrag, lightrag]` | Build only what one methodology reads: `[lightrag]` makes no community report call ([Methodology profiles](./ingest.md#methodology-profiles)) |
| `graph.community_detection.enabled` | `true` | `false` builds no communities, as `indexing.methodologies: [lightrag]` does (GraphRAG's strategies need them) |
| `providers.rerank.kind` | `bedrock` | `none`: no rerank model in the region, or no reranking wanted |
| `search.token_manager.max_context_tokens` | `30000` | More (or cheaper, less) context ([Context budget](../concepts/retrieval.md#context-budget)) |
| `indexing.reset` | `false` | One run that rebuilds the stores from the whole corpus (quarantined documents skipped) |
| `aws.bedrock.guardrail.identifier` | `null` | Screen queries and answers ([Guardrail](./guardrail.md)) |
| `observability.enabled` | `false` | OpenTelemetry traces ([Observability](./observability.md)) |

## Environment variable overrides

Any config key can be set from the environment as `UKR__` followed by its
path, with double underscores between the segments, in any case:
`UKR__AWS__NEPTUNE__ENDPOINT` sets `aws.neptune.endpoint`, and a segment past
a free-form mapping names one of its keys
(`UKR__INDEXING__OPENSEARCH__LANGUAGE_ANALYZERS__KO`). A variable wins over the
config file and the defaults. Values are converted and validated as the same
value in the file would be (`true`/`1`/`yes`/`on` or `false`/`0`/`no`/`off`,
in any case, for booleans; JSON for a list or mapping, e.g. `UKR__SEARCH__AUTO_ROUTABLE_STRATEGIES='["local", "mix"]'`;
`null` for no value on a key that may be null, so `UKR__MODELS__FAST=null` clears the
`models.fast` the file sets; on any other key it is the text `null`).
An invalid value, or a `UKR__` variable that names no key, is a usage error
(exit 2) naming the variable; `--allow-unknown-keys` turns the unknown name
into a WARNING. A deprecated variable is read into the key that replaced it,
with a WARNING; set beside that key's own variable to a different value it
is a usage error naming both, as an old and a new key in one file are.

- `AWS_PROFILE` and `AWS_REGION` fill `aws.profile_name` and
  `aws.region_name` only when the file leaves them unset, so a shell that
  exports `AWS_REGION` (SSO helpers and CloudShell do) does not move a file's
  region; `AWS_REGION` then also moves Bedrock calls while
  `aws.bedrock.region_name` is `null`. `AWS_DEFAULT_REGION` is not read.
- `UKR_PLUGINS` names the plugin modules a CLI loads instead of the
  installed `unified_kg_rag.plugins` entry points
  ([Loading plugins](./extend.md#loading-plugins)).
- `UKR_SOURCE_DIRECTORY`, `UKR_PIPELINE_ID` (one underscore: not config
  keys) and `UKR_METRICS_ENVIRONMENT` are read by `run-ingestion`
  ([CLI Reference](../reference/cli.md#run-ingestion)). The variables the CDK tasks get
  are listed in [`iac/README.md`](../../iac/README.md#2-build-and-push-the-app-image).
- The CLIs load `./.env` from the current working directory (python-dotenv),
  never one from a parent directory (a `~/.env` setting `AWS_PROFILE` would
  otherwise switch accounts unnoticed); a variable already set wins. Importing
  the package loads no `.env` and never changes `os.environ`: a Python
  caller loads one itself (`dotenv.load_dotenv()` before `get_config()`).

> **LangSmith tracing uploads content.** With `LANGSMITH_TRACING=true` (or
> `LANGCHAIN_TRACING_V2=true`), LangChain sends every traced run to
> LangSmith, prompts, retrieved text and model outputs included. The CLIs log
> a WARNING at startup (from `setup_logging`) but leave it on; unset the
> variable before running on a confidential corpus.

## What the logs contain

At `INFO` and above, user and corpus text is logged only as lengths, counts,
ids and a stable short hash (`query: len=42 sha=1a2b3c4d`). Query text,
rewritten queries, entity names and raw model output are logged only at
`DEBUG`. An error whose text may come from a model provider or a library (a
model call a step absorbs, a store write, a query's unexpected failure on
any surface) is logged at `INFO` and above by what it is: its type, the
service's error code and HTTP status (`ClientError ThrottlingException,
HTTP 429`), for an OS or decode error its errno and path or its position
(`PermissionError [Errno 13] Permission denied: '/exports'`), a digest of
its message and where it happened (the type chain and `file:line` frames),
never the message; its text and traceback only at `DEBUG`. An unreachable
store or model, the deadline, a refusal and a message the package composes
itself (a stage failure named by its cause) are logged with their text; one
that wraps an unexpected error (the operation that failed, named with the
error it caught) also says where that error happened. A
library's own records at `INFO` and above (ragas's failed judge job,
`langchain_aws`'s failed call) keep their logger, level and message
template, their arguments and traceback replaced by digests (uvicorn's
start line keeps its address, and its access lines their path without the
query string); a library's Python
warning is logged by its category and code location, its text digested; a
library at `DEBUG` in `logging.library_levels` logs everything. A store
error the package wraps is shown and logged with the package's own context
(`Failed to download 's3://bucket/eval.json': ClientError AccessDenied, HTTP
403`), never the store's reply. File paths (corpus files, exports, caches)
appear at `INFO` and above; a library that writes to stderr itself or formats
text into its message is not filtered (set its level in
`logging.library_levels`). Treat `DEBUG` logs
(`logging.level: DEBUG`, `UKR__LOGGING__LEVEL=DEBUG`, any CLI's `--log-level
DEBUG`; `run-rag --verbose` prints more
of each result but leaves the log level), and libraries set to `DEBUG` in
`logging.library_levels` (`botocore` logs request bodies), as containing user
and corpus data.

The CLIs' result output is not a log record and holds corpus and model text:
`run-ingestion`'s panels (entity names, community titles and summaries,
claims), `run-rag`'s answer and sources, `run-eval`'s saved results. An
error's text there, in the JSON status' `error`, in a stage's recorded
`error_message` (the run's `pipeline_metadata.json` and its S3 checkpoint)
and in a failed answer's result follows the rule above: an unexpected
failure's text is replaced by its type and "The call failed with an
unexpected error ...; the log has the details", an outage's is kept. On AWS the CDK tasks
send stdout and stderr to the task's CloudWatch log group with the
structured records: control access to it as to the corpus.

Every CLI takes `--log-level` (over `logging.level`) and `--version`. With
`--output-format text` the console logs are plain lines unless
`logging.log_format` is set (the CDK tasks set `structured`, JSON records for
CloudWatch); with `--output-format json` they are JSON records on stderr.

With `logging.log_to_file: true` the CLIs also write `logging.log_file_path`
(`logs/log.txt`, dated `log_YYYYMMDD.txt`, relative to the working directory,
which must be writable); it is off by default. As a library the
package configures no handler: the host's logging applies, with the
structured fields (`pipeline_id`, `trace_id`, ...) as record attributes.

## S3 cache encryption

`aws.s3.encryption.encryption_type: BUCKET_DEFAULT` sends no encryption
header, so the bucket default applies (the CMK with the CDK stack's
`use_cmk=true`; forcing `AES256` bypasses it). On a reused SSE-KMS bucket the
writer needs `kms:GenerateDataKey` and `kms:Decrypt` on its key.
