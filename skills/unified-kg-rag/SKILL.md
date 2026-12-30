---
name: unified-kg-rag
description: Build, query, inspect and evaluate a knowledge-graph RAG index with the unified-kg-rag-on-aws command line tools (run-ingestion, run-rag, run-eval, run-describe) or its MCP server. Use when an agent ingests a document folder into a GraphRAG, LightRAG, HippoRAG 2 or RAPTOR index, answers or searches questions over it with citations, compares retrieval strategies, or reads the JSON results and exit codes of those runs.
---

# unified-kg-rag

The package `unified-kg-rag-on-aws` turns a folder of documents into a
knowledge-graph index (on Amazon Bedrock, Neptune and OpenSearch, or fully
local) and answers questions over it. Drive it through its command line
tools with `--output-format json`, or through its MCP server. Every flag is
in `docs/reference/cli.md`; every JSON key and exit code in
`docs/reference/exit-codes-and-json.md`.

## Rules for an agent

- Always pass `--output-format json`: stdout then holds one JSON document
  and everything else (banner, progress, logs) goes to stderr.
- Branch on `exit_code` and `error_class`, never on message text or
  `error_type` (informational, may change).
- Pass the same `--config-path` and `--namespace` to every command of one
  index: a query must name the namespace the corpus was ingested into.
- Spell flags out in full: a prefix such as `--output` is rejected (exit `2`).
- Before an expensive build, run `run-ingestion --estimate` (no model call,
  no store) and read its `usd`.

## Flow 1: ingest a folder

```bash
run-ingestion --source-directory ./corpus --config-path config.yaml \
  --namespace demo --estimate --output-format json
run-ingestion --source-directory ./corpus --config-path config.yaml \
  --namespace demo --output-format json
```

Read from the result: `status`, `exit_code`, `pipeline_id`,
`failed_documents`, `files_failed`, `files_skipped`, `delta` (`new`,
`changed`, `unchanged`, `deleted`) and `cost_usd`. Run the same command
again after the folder changes: with the doc-status registry on, only new
and changed documents are processed. A run stopped part-way resumes with
`--pipeline-id <its pipeline_id>`. A run with no terminal stops (exit `1`)
at a confirmation question; pass `--yes` only when the user agreed to what
it asks (a reset that drops another corpus's documents, a mass deletion).

## Flow 2: ask or search

```bash
run-rag --query "Which vendor supplies the lidar units?" \
  --config-path config.yaml --namespace demo --output-format json
run-rag --query "lidar vendor" --mode search --top-k 10 \
  --config-path config.yaml --namespace demo --output-format json
```

- `--search-strategy` picks the method (`auto` by default routes per
  question; `local`, `global`, `drift`, `mix`, `hybrid`, `ppr`, `tree`, ...).
  A strategy whose methodology the namespace does not hold exits `2`
  (`error_class` `not_indexed`): run `run-describe` to see what it holds.
- A declined answer is a success: exit `0` with `metadata.abstained` true
  and `metadata.abstention_reason` (`no_context`, `insufficient_context`,
  `content_filtered`, ...). Report it as "the index does not say", not as
  a failure. After `no_relevant_report` only the community reports do not:
  ask again with `mix`, which searches the documents.
- `degraded` lists the steps the answer was given without (each `step`,
  `reason`, `error_type`): the answer is partial; say so.
- `uncovered_text_units` of a `global` answer is how many text units no
  community report covers: `global` read none of them; say so.
- The answer cites its sources with `[n]` markers; `sources` names their
  documents and pages. Quote the markers with the answer.
- Filters: `--filters key:value` or `--filters-json '{"key": ["a", "b"]}'`;
  a key no index declares exits `2` (`invalid_filter`).

## Flow 3: inspect

```bash
run-describe --config-path config.yaml --namespace demo --output-format json
run-describe --config-path config.yaml --namespace demo \
  --output-path graph.jsonl --output-format json
```

Read `methodologies`, `strategies` (what a query may name), `build`,
`rebuild` (why the namespace is due for a rebuild: each `kind`, `remedy`)
and `exists`. `--documents failed` lists the documents that failed, with
their `error_info`. A namespace that holds no index exits `2`.

## Flow 4: compare strategies

```bash
run-eval --data-path dataset.json --search-strategy local,mix,ppr \
  --repeats 3 --config-path config.yaml --namespace demo --output-format json
```

The first strategy is the baseline; the others are compared with it pairwise.
Read `runs`, `comparison`, `output_directory`, `failure_budget_breaches` and
`gate_failures`. A regression gate exits `1`:
`--fail-if answer_match/token_f1:adjusted_ci_high<-0.02`. Rescore saved
answers without answering again: `run-eval --from-results <directory>
--rescore`.

## Exit codes and error classes

| `exit_code` | Meaning | What to do |
|---|---|---|
| `0` | Success (a declined answer included) | Read the result |
| `1` | The run failed | Read `error_class`; retry when `retryable` is `true` |
| `2` | Usage or configuration error | Fix the command or the config; do not retry as is |
| `130`, `143` | Stopped by Ctrl-C or SIGTERM | Rerun; `run-ingestion` resumes with `--pipeline-id` |

A failure's JSON also holds `retryable`: whether the same command can succeed
later. The `error_class` values are listed in
`docs/reference/exit-codes-and-json.md`; one may be added, none is renamed.

## MCP instead of the CLIs

`run-mcp-server --config-path config.yaml --namespace demo` serves one
namespace over stdio as read-only tools: `kg_describe_schema` (call it
first), `kg_search`, `kg_answer`, `kg_get_entity`, `kg_neighbors` and
`kg_get_chunks`. A tool error names its class in brackets
(`[store_unreachable] ...`). The HTTP transport (`--transport
streamable-http`) authenticates no caller: keep it on loopback or behind an
authenticating proxy. Setup: `docs/guides/mcp.md`.

## Do not

- Do not parse text output: it is for people and may change.
- Do not pass `--reset` or `--yes` unless the user asked for a rebuild or
  agreed to the question: a reset re-extracts the whole corpus (model cost).
- Do not put secrets on the command line; the AWS credentials come from the
  environment or the instance role.
