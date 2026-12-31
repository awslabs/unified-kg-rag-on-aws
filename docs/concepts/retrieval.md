# Retrieval

> 🇰🇷 한국어판: [retrieval.ko.md](./retrieval.ko.md)

A query picks a strategy of one of four methodologies, GraphRAG
(community-summary), LightRAG (dual-level keyword), HippoRAG 2
(Personalized PageRank) or RAPTOR (summary tree, opt-in), or the
`iterative` wrapper or the opt-in `structured` graph query, or lets `auto`
(the default) route it. Every strategy runs in
one chain over the same indexes: query processing, retrieval, fusion and
rerank, then the context budget and the answer; every answer returns the
sources the answer model actually saw. This page explains the strategies and
the choices that shape an answer; running queries is in
[Querying](../guides/query.md), and
[Design §6](../design/retrieval-graphrag-lightrag.md#6-retrieval-methodologies) shows how each
strategy retrieves.

## Search strategies — when to use which

GraphRAG strategies excel at *summarization and thematic synthesis* over a
corpus; LightRAG strategies are faster and lean on *dual-level keyword*
retrieval, good for keyword-driven lookups and as a low-cost baseline. Every
strategy but `global` shares the hybrid scorer (BM25, vector, graph, RRF,
rerank); `simple` and `naive` read no graph.

Each strategy reads its methodology's index artifacts: on an index namespace
that does not hold that methodology
([methodology profiles](./overview.md#methodology-profiles)) it is refused
before any model call, and `auto` routes only among the strategies of the
methodologies the namespace holds.

**GraphRAG (community-summary):**

| Strategy | Use when | How it works |
|---|---|---|
| `simple` | A single-pass lookup across every index (`naive` is the measured fast lookup) | Searches each index the namespace holds (BM25 + kNN) for `top_k` × `retrieval_multiplier` hits, then fuses their union on each index's normalized scores, reranks it and keeps `top_k`; no graph traversal. Reads the claims index when claims are on and the summary tree when RAPTOR is built. |
| `local` | Questions about specific entities | Query entities → graph traversal to neighbors and relationships, with vector/keyword hits; claims when enabled. A query entity seeds the traversal by name, else by its top hit (never a one-word lookalike) when that scores at least `search.local_search.seed_score_ratio` of the best ([reference](../reference/configuration.md#searchlocal_search)). Community reports: the most similar to the query entities by default ([why not membership](./defaults-and-evidence.md#local-report-selection)). Its text units are ordered by HippoRAG 2's PageRank (`search.local_search.text_unit_ranking: ppr`, the default; `support` orders them by the entities citing each, [evidence](./defaults-and-evidence.md#local-ppr-ranking)). |
| `global` | Broad, thematic questions ("what are the main themes") | Maps the community reports of one cut of the hierarchy (`search.global_search.community_depth`, default 2; a cut over `max_reports_per_level`, 99 reports by default, falls back to the deepest shallower cut that fits, else, and under a report-key filter, to its 99 reports most similar to the query: on the MuSiQue-200 evidence store every query mapped 99 of 201, not the whole cut; [no run compared it](./evidence-runs.md#departures-from-upstream-with-no-run)) into scored key points on the fast model, one call per `map_context_tokens` of reports, and answers from the ranked points. Dynamic selection walks down from the communities of the first Leiden pass (depth 0) instead. It sees only what the reports cover ([below](#what-global-does-not-see)). On sensemaking questions no other strategy beat it on comprehensiveness or diversity, while `drift`, `mix`, `local` and `tree` won empowerment and directness ([evidence](./defaults-and-evidence.md#sensemaking-strategies)). |
| `drift` | Multi-part questions needing the broad picture and specific facts | Reports similar to a hypothetical answer (HyDE) draft intermediate answers and follow-ups; each follow-up runs a local search and raises more, for `n_depth` rounds; the answer model reduces the results. The most LLM calls (about `primer_folds + k_followups * n_depth`). It gave the best sensemaking answers measured, at about twice the cost and median latency of `global` on sensemaking questions ([evidence](./defaults-and-evidence.md#sensemaking-strategies)); on multi-hop questions about three times both (40 MuSiQue questions on Haiku 5.5, two runs: 2.9-3.0 times the cost, 3.0-3.5 times the median latency). |
| `auto` | General use (the default) | An LLM router (`models.roles.strategy_selection`) picks among `search.auto_routable_strategies` (default local, mix, global, iterative; drift, at up to 27 LLM calls a query, only when added), without `global` and `drift` in a namespace that holds no community report. It routes questions that chain facts through an entity they do not name to `iterative`, slower at the median ([evidence](./defaults-and-evidence.md#iterative-follow-up-rounds)); leave `iterative` out of the list to keep `auto` off it. The extractions the candidates read run alongside the router, so `auto` takes as long as the strategy it picks, and the one the route does not read is still billed, about one call on the default tier a query ([`search.auto_speculative_extraction`](../reference/configuration.md#search)). |

**LightRAG (dual-level keyword):**

| Strategy | Use when | How it works |
|---|---|---|
| `mix` | General LightRAG use | Low-level keywords → entity index, high-level keywords → relationship index, one-hop expansion to incident relationships and endpoint entities (Neptune multi-hop is opt-in: `search.lightrag_search.enable_graph_expansion`), **plus** naive chunk retrieval blended in. |
| `hybrid` | Keyword-driven graph questions | `mix` without the naive chunk blend. |
| `naive` | Fast baseline, comparison eval | Chunk retrieval only (`search.lightrag_search.chunk_stream_top_k`, default 20). The default `--search-type hybrid` adds BM25; `--search-type vector` approximates upstream LightRAG's pure-vector baseline, and MS GraphRAG's `basic` search. |

**HippoRAG 2 (Personalized PageRank):**

| Strategy | Use when | How it works |
|---|---|---|
| `ppr` | Multi-hop questions whose facts chain through a few entities; a namespace built for `hipporag` or `lightrag` alone, without community reports (methodology `hipporag`) | The question's relationship hits (the facts, by kNN) and text-unit hits (BM25 + vector) seed a Personalized PageRank over the graph neighbourhood of the facts' entities and the passages they cite (HippoRAG 2, damping 0.5); the ranked passages, the passage hits and the facts are fused and reranked as for every strategy. One LLM call a query: the answer. The cheap, fast option: about half the cost and a lower median latency than `local`, with answers and retrieval no different from `local`'s within about 7 points on 205 MuSiQue questions (gleaning off), weaker on the longest chains than `mix` ([evidence](./defaults-and-evidence.md#the-ppr-strategy)). `auto` does not route to it by default (adding it to `search.auto_routable_strategies` loads with a WARNING citing the evidence); select it explicitly ([`search.ppr_search`](../reference/configuration.md#searchppr_search), [design](../design/retrieval-hipporag-raptor.md#64-hipporag-2-personalized-pagerank-ppr-local-ranking)). `local` orders its text units by the same PageRank by default (`search.local_search.text_unit_ranking`). |

A `[lightrag]` namespace builds no communities or reports
([methodology profiles](./overview.md#methodology-profiles)): on
sensemaking questions `mix` with the comprehensive answer matched `global`
there ([evidence](./defaults-and-evidence.md#sensemaking-strategies)).

### What global does not see

`global` answers from the community reports, and only a group of at least
`graph.community_detection.min_community_size` connected entities (default
3) gets one. A note that shares no entity with another one can be in none
of them, and `global` then answers as if it did not exist. With documents
of a paragraph or more this hardly happens; with one-sentence notes, and
with a graph a small local model extracted, it does
([evidence](./defaults-and-evidence.md#text-no-community-report-covers)).

Ingestion counts that text in the build record. Its summary and
[`run-describe`](../guides/inspect.md#what-a-description-holds) print the
count, and a `global` answer carries it (`uncovered_text_units`, a line
after the answer in `run-rag`). Where every note matters, ask `mix`, or
`local` with its default `text_unit_ranking: ppr`: both search all the text
units. In a namespace without any report `auto` does not pick `global`, and
`global` asked for by name
[declines](../guides/query.md#declined-answers).

`mix` and `hybrid` read the relationships index ingestion builds; a short
query that yields no keywords is used as a low-level keyword itself (when
shorter than `search.lightrag_search.raw_query_fallback_max_len` characters,
as upstream LightRAG; a longer one searches no entity or relationship).

Both add the source chunks the matched entities cite and, as a stream of its
own, those the matched relationships cite (each up to
`search.lightrag_search.chunk_stream_top_k`; fusion interleaves them and the
merged chunks are cut to that width after the rerank).
`search.lightrag_search.kg_chunk_pick_method` decides which of an item's
chunks are taken: `weight` (the default) gives each matched item
`related_chunk_number` chunks on a decreasing gradient; `vector` takes the
cited chunks that best match the query, one search a side, as upstream
LightRAG does by default. `weight` stays the default, and MMR's
`search.fusion.diversity_lambda` keeps 0.5: the alternatives measured no
significant difference ([evidence](./defaults-and-evidence.md#lightrag-chunk-picking-and-mmr-diversity)).

**Follow-up rounds:**

| Strategy | Use when | How it works |
|---|---|---|
| `iterative` | Multi-hop questions whose last hop is about an entity the question does not name | Runs `search.iterative_search.base` (`ppr` by default, `mix` or `local`), then a fast-model controller (`models.roles.query_controller`) reads the packed context: if it does not answer the question, the base search reruns seeded with the bridge entities the controller names and its follow-up queries search the passages, for at most `max_rounds` (2) rounds; the rounds' candidates are fused and reranked, and the answer model answers once. About 1-3 fast-model calls more than the base a query. Over `mix` it answered multi-hop questions significantly better than `mix`, at more than twice the p95 latency, and over `ppr` at least as well as over `mix` at 30% of its cost ([evidence](./defaults-and-evidence.md#a-ppr-base)), and `auto` routed multi-hop questions to it while leaving sensemaking and single-hop ones to the other strategies ([evidence](./defaults-and-evidence.md#iterative-follow-up-rounds)). `auto` may route multi-hop questions to it; no default selects it ([design](../design/retrieval-graphrag-lightrag.md#63-iterative-bridge-follow-up-iterative_searchpy-opt-in)). |

**RAPTOR summary tree (opt-in; the `raptor` methodology):**

| Strategy | Use when | How it works |
|---|---|---|
| `tree` | A cheap index without graph extraction (`[raptor]`), or a comparison with RAPTOR; on multi-hop questions it answered better than `naive` (+8 points of `answer_contains`, one repeat, on a namespace that also held the graph, so with its graph signal; a `[raptor]`-only namespace was not measured), well below the graph strategies ([evidence](./defaults-and-evidence.md#raptor-summary-tree)) | Needs a namespace built with `raptor` in `indexing.methodologies`: after indexing, the text units are clustered by their vectors and each cluster summarized (`models.roles.summary_tree`), level by level, in the index language. A query fuses by RRF a BM25 + kNN search of the text units, one of every level of summaries (RAPTOR's collapsed tree) and, where the namespace also holds the entities index, the summaries and passages citing the entities the raw query finds (no model call); the cross-encoder reranks passages and summaries together, at most `max_nodes_per_level` (3) summaries of a level are kept, and each brings `expand_children` (2) of its own passages, so the answer cites original text. A summary is reported as a source with its lineage (`text_unit_ids`, `child_ids`). Costs a `naive` query plus a few searches and the summaries' context, and is slower. Selected explicitly: `auto` does not route to it by default (one repeat on one corpus, where the graph strategies won by more; adding it to `search.auto_routable_strategies` loads with a WARNING citing that), except on a `raptor`-only namespace, where `auto` falls back to it ([design](../design/retrieval-hipporag-raptor.md#65-raptor-summary-tree-raptor-tree-opt-in)). |

**Structured graph queries (opt-in, unmeasured):**

| Strategy | Use when | How it works |
|---|---|---|
| `structured` | Counting, ranking or listing entities by type, relationship and property; paths between two named entities; properties of seed entities | One planner call (`models.roles.graph_query`) writes the question as a JSON plan over the graph's types, relationships and properties (never query text); code validates it against the graph's profile (one repair call with the refusal), links the names it mentions through the hybrid entity search, compiles it to Gremlin or SQL scoped to the query's namespace, checks the compiled form and runs it read-only. The result table, the entities and paths it names and the passages they cite (fused with a hybrid passage search among them) reach the answer, which uses the result as computed. Counts are exact unless a document filter or seed-property condition makes code check up to `max_scan_rows` matches ("at least N" past the cap). Without a structured answer the query runs `search.structured.fallback_strategy` (`local`) and records why; `mode: augment` runs it beside the graph query. Served wherever the graph is (`graphrag`, `lightrag`, `hipporag`); on every graph store. Not routed by `auto` until added to `search.auto_routable_strategies` ([guide](../guides/structured-queries.md), [design](../design/structured-queries.md#66-structured-graph-queries-structured-opt-in)). |

## Hybrid scoring and rerank

Every strategy but `global` (which maps community reports, and fuses text
units only with `search.global_search.text_unit_slots`) fuses its
per-source results (BM25, vector and, except `simple` and `naive`, graph)
by reciprocal rank fusion (`simple`, whose buckets are whole indexes, by each
index's normalized scores), weighted per bucket by
`search.fusion.fusion_weights`, reranks them, applies MMR diversity and
cuts them to a per-type quota, in that order, so a cut on fused scores cannot
drop what the reranker ranks first
([Design §7](../design/scoring-and-citations.md#7-hybrid-scoring-and-token-management)). What the
rerank did is reported with every query:
[Rerank status](../guides/query.md#rerank-status).

## Answer style

`global` answers with the comprehensive prompt by default, every other
strategy with the concise one. The concise prompt writes a one-sentence
direct answer, then brief support (`custom_prompts.answer_generation_*`);
the comprehensive one a multi-paragraph markdown answer that explains every
key point, modelled on MS GraphRAG's global reduce prompt
(`custom_prompts.comprehensive_answer_*`). `search.answer_prompt_style` is
merged over that default, so naming one strategy leaves the others as they
are:

```yaml
search:
  answer_prompt_style: {drift: comprehensive}   # global stays comprehensive
  query_timeout_seconds: 300                    # see below
# answer_prompt_style: {global: concise}        # concise global answers
```

Comprehensive global answers cover more than concise ones but are less
direct, and pairwise LLM judges favour longer answers: a user who wants a
short answer should keep `{global: concise}`. `drift` stays concise by
default because the comprehensive answer brings its latency close to the
180 s `search.query_timeout_seconds`. With `{drift: comprehensive}`, raise
that deadline (300 s leaves room;
[runbook](../operations.md#query-deadlines-and-model-timeouts)). The
measurements: [Defaults and evidence](./defaults-and-evidence.md#answer-style).

`auto` uses the style of the strategy it routes to. `answer_match` scores
read the first line that is not a heading (`evaluation.answer_span`), so a
comprehensive answer scores lower on exact match whatever its quality.

Global search hands the answer model its ranked key points followed by the
reports they cite. `search.global_search.evidence_tokens` caps that report
text (whole reports, best point first) at 4000 tokens by default, which
cut the cost of a global query with no measured quality difference, and the
answer keeps its sources
([evidence](./defaults-and-evidence.md#global-evidence-cap)). `null` (no cap) keeps as much as the
context budget holds, which on a large cut is most of a global query's input
tokens; `0` (cheaper still) sends the key points only, as MS GraphRAG's reduce step reads
them, and the answer then reports no sources (the key points are model
output; each is still cited by the documents of the reports it credits), so the `retrieval` evaluator skips its rank metrics for a global
query (`no_sources_by_config`) instead of scoring a miss.

## Context budget

`search.token_manager.max_context_tokens` (`30000`, upstream LightRAG's
budget) is the retrieved context the answer prompt gets, clamped with a
warning to what `models.roles.answer_generation` accepts beside its output
reservation; `null` derives it from that model's window. Each section type
gets a capped share of it, in score order, and a share a type leaves unused
goes to the types that still have candidates
([Design §7](../design/scoring-and-citations.md#7-hybrid-scoring-and-token-management)). Per-type shares and
`local` slot quotas: [reference](../reference/configuration.md#searchtoken_manager).
