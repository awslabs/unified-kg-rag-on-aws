# Local mode

Local mode runs ingestion, querying and evaluation on one host without an AWS
account, for development and evaluation (AWS stays the default). For a first
run (install, the two Ollama models, a sample corpus, a judge-free
evaluation), follow [Getting started locally](../getting-started/local.md).
This page covers what you can change and how local mode differs from AWS
mode.

## Providers

`backend: local` (in the file, or `--backend local`) fills in these providers
for every key the config leaves unset; a key the file sets always wins
(`providers.<role>.kind`, an `aws.neptune` / `aws.opensearch` connection key,
an embedding or rerank model id). `config-template.yaml` leaves them
commented out, so a copy switches with `backend: local` alone. Roles can be
mixed, for example local stores with Bedrock models:

| Role | `providers.<role>.kind` | Local default |
|---|---|---|
| Language models | `llm`: `bedrock` \| `openai_compatible` \| `ollama` | `ollama`, `qwen2.5:7b-instruct` at `http://localhost:11434` |
| Embeddings | `embedding`: `bedrock` \| `openai_compatible` \| `ollama` | `ollama`, `bge-m3` (1024 dimensions) |
| Reranking | `rerank`: `bedrock` \| `cross_encoder` \| `none` | `cross_encoder`, `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1` |
| Graph store | `graph`: `neptune` \| `gremlin` \| `sqlite` | `sqlite` at `providers.graph.sqlite_path` (default `.unified-kg-rag/graph.sqlite3`) |
| Vector/lexical store | `vector`: `opensearch` \| `sqlite` | `sqlite` at `providers.vector.sqlite_path` (default `.unified-kg-rag/vector.sqlite3`) |
| Doc-status registry | `doc_status`: `dynamodb` \| `sqlite` | `sqlite` at `providers.doc_status.sqlite_path` (default `.unified-kg-rag/doc-status.sqlite3`), on (`enabled: true`) |

`gremlin` (a TinkerPop Gremlin Server) and `opensearch` (a local OpenSearch)
are reached through the `aws.neptune` and `aws.opensearch` keys, which the
preset points at `localhost` ([containers](#local-stores-in-containers)).

- **Models.** With a non-Bedrock LLM, `models.default` is required (the
  preset sets it) and `models.fast` defaults to it.
  `providers.llm.context_window_size` and `max_output_tokens` describe the
  model (the window goes to Ollama as `num_ctx`); the preset fits
  `search.token_manager.max_context_tokens` (22000) to the default
  32,768-token window, only for a non-Bedrock LLM left at that window (a
  Bedrock LLM or an explicit `context_window_size` keeps `30000`). An
  OpenAI-compatible server (vLLM, llama.cpp server, LM Studio) takes
  `base_url` (its `/v1` root) and, if needed, `api_key`.
- **Embeddings.** A non-Bedrock provider needs `models.embedding.model_id`
  and `dimension`. The dimension is fixed into the vector mappings, so
  changing either needs a full re-index; another model than `bge-m3` needs its
  own dimension. A wrong value stops a run before its first model call
  (exit 2): ingestion embeds one probe text and compares its dimension with
  the configured one, and a query compares the model and dimension the index
  was built with against those it embeds with.
- **Reranking.** The cross-encoder downloads its model from Hugging Face on
  the first query, at the commit that `providers.rerank.revision` names: the
  preset sets the commit of its own model, and another `models.rerank` without
  a `revision` loads from its repository's default branch. Without the
  `cross-encoder` extra (`uv sync --inexact --extra local --extra
  cross-encoder`; it pulls in PyTorch), or with `kind: none`, queries
  keep the fused order, logged once and reported as
  `metadata.rerank.status` `unavailable` (`disabled` for `kind: none`).
- **Embedded stores.** Each `sqlite` store is one file created on first use
  (a relative `sqlite_path` resolves against the config file's directory,
  or the working directory without a config file); the
  `indexing.neptune` and `indexing.opensearch` settings apply to them.
  Each is in SQLite's WAL mode: until a run closes it, recent writes are in
  the `-wal` file beside it, and a finished run leaves them in the database
  file. Copy or back up the three files together, with no run going. A
  registry that lost the namespace's documents while the stores hold them
  (deleted, or copied without its `-wal` file during a run) stops the next
  incremental run before its first model call (exit 2); re-run with
  `indexing.reset: true`, or restore the registry.
- **Token counting** uses the script-aware estimate
  (`providers.llm.tokenizer: tiktoken` for a BPE encoding).
- **Custom kinds** register a builder with
  `adapters.provider_registry.register_provider`
  ([design §15](./extend.md#15-extension-guide)).

## Differences from AWS mode

- **Quality.** Small local models extract noticeably worse (more failed
  chunks, weaker resolution and reports): use the largest model the hardware
  runs. The `ragas` and `assertion` judges score less reliably.
- **Model behaviour.** No prompt caching or reasoning effort. A response cut
  at the output limit is detected as on Bedrock (Ollama's `done_reason`, an
  OpenAI-compatible server's `finish_reason`): the ingestion item fails
  without a retry, as the same input stops at the same limit again, so a
  small model that repeats itself until `max_output_tokens` leaves its text
  unit without an extraction. A response that ends before the server's
  final message (no `done` line from Ollama, no `finish_reason` from an
  OpenAI-compatible server: a server or proxy that closed the stream
  cleanly mid-generation) is cut too, and fails the same way: the ingestion
  item, the query, the console's answer stream (its `error` event). So does
  a response whose stop value is no answer: only `stop`, `tool_calls`,
  `function_call`, `eos_token` and the Converse/Anthropic `end_turn`,
  `stop_sequence`, `tool_use` mean the model finished; any other value (vLLM's
  `abort` for a request it dropped mid-generation, a server's `error`) is
  named in the error and the WARNING.
  `providers.llm.timeout_seconds` (300) bounds
  each request and each ingestion call alike: raise it for a slow server. A
  call past it is abandoned and sends no further request, and its item is
  retried once it ended, never beside it; a call that ended cut off at the
  output limit fails its item as the item's own error instead (counted
  toward `indexing.max_document_failures`), also when it ends after its
  item stopped waiting for it. The limit counts a call's wait in the
  server's queue too: the preset sends up to `processing.max_concurrency` (20; a Bedrock LLM keeps 40) ingestion calls at
  once, and Ollama serves `OLLAMA_NUM_PARALLEL` of them at a time and queues
  the rest, so on a slow server lower `processing.max_concurrency` to that
  number or raise the limit. The preset also gives a query more time
  (`search.model_timeout_seconds` 300, `search.query_timeout_seconds` 900). Token counts and so context budgets are estimates. A
  server that refuses a call (HTTP 4xx) or stays unreachable fails the query
  with the client's error instead of answering "could not find".
- **Runaway answers on a CPU server.** There the output limit, not the
  timeout, bounds what a model that repeats itself costs: it generates up
  to `providers.llm.max_output_tokens` (8192) tokens, which take
  `max_output_tokens / tokens per second` of one server slot, and an
  abandoned call keeps generating on the server until then (the request is
  not closed). Measured on a CPU-only server: `qwen2.5:3b-instruct` at about
  4.5 tokens/s per slot, 3 of 44 smoke-build calls ran to the limit, each
  for 30 minutes; its normal answers were 1,048-1,193 tokens (graph
  extraction) and about 600-1,500 (community reports). For a small model on
  CPUs (3B measured), a `max_output_tokens` of about 3000 keeps twice the
  longest normal answer and bounds a runaway at about 11 minutes at that
  speed; an answer longer than the limit is cut off, and its item fails as
  above.
- **Reasoning models.** A leading `<think>` (or `<thinking>`, `<reasoning>`)
  block a model writes before its answer is dropped before any parser reads
  it, streamed answers included. An Ollama model whose `/api/show` lists the
  `thinking` capability is built with `reasoning=True`, so Ollama returns the
  reasoning beside the answer; a reasoning budget still counts against
  `max_output_tokens`, and an answer left empty by it is logged.
- **Guardrail.** With `aws.bedrock.guardrail.identifier` set, the query
  chain still screens queries and answers through Bedrock `ApplyGuardrail`
  (AWS credentials needed).

**The embedded vector store** differs from OpenSearch:

- Text mapped to `nori`, `kuromoji` or `smartcn` is split into overlapping
  CJK character bigrams instead of morphological analysis: a name still
  matches inside a longer word (홍길동 in 홍길동으로부터), but ranking differs.
- `english` stems only with `snowballstemmer` from the `[local]` extra (else
  one warning); emoji are not indexed. There is no fuzzy matching
  (`search.hybrid.lexical_fuzziness` applies on OpenSearch only), so a typo,
  and under `standard` an inflected form ("vendors"), matches only through
  the vector side.
- kNN is exact (every filtered document is scored), so cost grows linearly.
  The products run on numpy's BLAS: `run-eval`, `run-rag`,
  `run-mcp-server` and `run-console` default `OPENBLAS_NUM_THREADS` to 1,
  because concurrent queries each starting a thread per core spent about 8
  times the CPU for the same scores. Set it to 1 in the environment of any
  other process serving concurrent queries (a library host such as an
  async server or a worker) before numpy loads.
- Each searched index is held in memory, once per process: about its share
  of the `vector.sqlite3` file (the vectors, documents x dimension x 4 bytes
  per vector field, plus the documents' fields). With every index loaded a
  process holds 1.0 to 1.3 times the file's size (measured at 100,000 x
  1,024 and on an 80,000-vector corpus of six indices). Sized for about
  100,000 documents per index (a larger one logs a warning: use OpenSearch). The first query after a write reloads the
  index, and the first lexical one re-analyzes the searched field: about 10 s
  for 50,000 documents of 120 words, about three times slower under
  `english` above about 65,000 distinct words.

**SQLite files** allow one writer at a time: run one ingestion per store file
(queries can read alongside); a writer waiting longer than
`search.store_timeout_seconds` fails with "stayed locked". Keep the files on
a local disk, not NFS, SMB or Amazon EFS
([Troubleshooting: Local mode](../troubleshooting.md#local-mode)).

## Provider flags

`run-ingestion`, `run-rag`, `run-eval`, `run-prompt-tuning`, `run-describe`
and `run-visualization` take the provider flags (`--backend`, `--llm-provider`,
`--llm-model`, `--embedding-provider`, `--embedding-model`,
`--embedding-dimension`, `--rerank-provider`, `--model-base-url`). Each
overrides its key of the loaded config, a key the file sets included; an
omitted flag leaves the config as it is (`run-visualization` reads only the
stores, without `--data-path`). The keys each flag sets are in the
[CLI Reference](../reference/cli.md#provider-flags).

## Local stores in containers

[`docker/compose.local.yaml`](../../docker/compose.local.yaml) runs the stores
as servers: a Gremlin Server (in-memory TinkerGraph), a single-node
OpenSearch 2.19 (the CDK domain's version) with `analysis-nori` (security plugin off) and, under the
`models` profile, Ollama. OpenSearch is the engine of Amazon OpenSearch
Service, so use it to check ranking before an AWS deployment
([Multilingual corpora](./multilingual.md#analyzers) covers `nori` on AWS).
[`docker/config.local.yaml`](../../docker/config.local.yaml) selects
`providers.graph.kind: gremlin` and `providers.vector.kind: opensearch` and
turns on incremental indexing. It needs Docker Compose 2.23.1 or later.

```bash
uv sync --inexact --extra local
docker compose -f docker/compose.local.yaml --profile models up -d --wait
docker compose -f docker/compose.local.yaml exec ollama ollama pull qwen2.5:7b-instruct
docker compose -f docker/compose.local.yaml exec ollama ollama pull bge-m3
uv run run-ingestion --config-path docker/config.local.yaml --source-directory ./docs-in
uv run run-rag --config-path docker/config.local.yaml --query "..."
docker compose -f docker/compose.local.yaml down -v
```

- **`down -v`** deletes the stores' data but not the SQLite registry
  (`.unified-kg-rag/doc-status.sqlite3` at the repository root): delete it or
  set `indexing.reset: true` before ingesting into fresh stores, or the
  incremental run stops before writing anything.
- No model is pulled automatically; the preset connects with plain `ws://`
  and `http://`, without SigV4 or authentication.
- Smoke test without models:
  `LOCAL_STORES=1 uv run pytest tests/integration/test_local_stores.py`.

Differences from Neptune:

- TinkerGraph is in memory: after a Gremlin Server restart the next
  incremental run stops before writing and asks for `indexing.reset: true`
  (or deleting the registry). A restart while an incremental run writes fails
  that run before its registry commit, and the next run stops as well, also
  when the graph kept part of what it held (an entity the run wrote back
  citing every document included: both checks compare entity ids). A
  community vertex is not compared: one lost while every probed entity was
  kept is missing from the graph export and the console's graph until a run
  re-clusters its community (retrieval reads the reports, which the vector
  store keeps).
- A list property written at vertex creation keeps duplicate values.
- TinkerGraph has no transactions: keep `indexing.neptune.index_concurrency`
  at 1 (the default). With concurrent writers a retried edge rewrite can
  leave a duplicate edge.
- Writes look elements up by their `id` property, which the compose file's
  server indexes (without the index it slows down as the graph grows), or
  with `indexing.neptune.vertex_ids: custom` vertices by their vertex id,
  which the compose file's graph accepts as a string. Use it for
  development-sized corpora.
- A traversal's chained steps run recursively: at the JVM's default 1 MiB
  thread stack a Gremlin Server overflowed at 4,675 steps (answered as a
  `StackOverflowError`). Entity and community writes close a request at
  `indexing.neptune.batch_max_steps` (1,500, Neptune's guidance) and split
  one refused for its size; the compose file also gives the server a
  16 MiB stack (`-Xss16m`).
- The stores have no authentication or TLS; the compose file binds them to
  `127.0.0.1` and drops all Linux capabilities.

## Local stores with Bedrock models

Set `providers.llm.kind`, `providers.embedding.kind` and
`providers.rerank.kind` to `bedrock` in a config with `backend: local`
(the embedding and rerank model ids then validate against the catalog; a
language-model id the catalog has no capability record of is warned of at
load, not refused, so a misspelled one fails at its first call) and use AWS
credentials
with Bedrock access. For the containers, start only the stores
(`docker compose -f docker/compose.local.yaml up -d --wait`) and edit a copy
of `docker/config.local.yaml`.
The preset's sizing for a local model server does not apply to a Bedrock LLM:
ingestion keeps the default `processing.max_concurrency` (40, not the preset's
20, which spares a server that queues what it cannot run at once) and the
search budgets keep theirs (`search.token_manager.max_context_tokens` 30000).
