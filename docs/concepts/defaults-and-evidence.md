# Defaults and evidence

What each measured default is, why it is that, and how far the evidence
reaches. The numbers here are the ones that decide; every other number, how
each run was made and its raw settings are in [Evidence
runs](./evidence-runs.md). What was tried and decided against is in the
[decision records](../decisions/README.md), and the values fixed in the code
in [Fixed values](../reference/fixed-values.md).

## How to read this page

Unless a line says otherwise, a difference is in percentage points of the
default against the alternative named, on 200 questions of MuSiQue (English
multi-hop questions over Wikipedia paragraphs) or, for `global`, `drift` and
the comparisons of answer quality, on 50 sensemaking questions about the same
corpus, answered by Claude models on Amazon Bedrock.

- **Intervals.** `[a, b]` is a paired bootstrap interval over the questions:
  95% for that one difference, or, marked *adjusted*, wider so that it holds
  for its whole family of tests, as `run-eval` reports it ([evaluation
  output](../reference/evaluation-output.md)).
- **Significance.** A difference is significant when its Holm-adjusted p
  (*Holm p*) is below 0.05. A run that names no Holm p was read by its 95%
  interval alone, which is weaker evidence. *n.s.* is not significant, and a
  difference that is n.s. kept the default.
- **Which metric decides.** `answer_contains` (the answer names the gold
  answer) and the retrieval metrics. `answer_contains` read the whole answer
  until 2026-11-20 and reads its first line since. The two are not one scale:
  compare a number here with your own run only where it says *first line*.
  Exact match (EM) and token F1 are descriptive; a default that rests on them
  alone says so.
- **Win rate.** The share of question pairs an LLM judge gives to one side:
  0.5 is a tie.
- **In sample** means that the gain is reported on the questions the default
  was chosen on, so it is likely smaller on new ones. *No record* means that
  the run's saved answers are not kept, so its numbers cannot be rebuilt.

## Measured defaults at a glance

| Setting | Default | What decided it |
|---|---|---|
| `search.answer_prompt_style` | `{global: comprehensive}` | Wins comprehensiveness, diversity and empowerment at 0.89-0.95 even when only what each answer adds is judged; loses directness ([Answer style](#answer-style)) |
| `search.citations.enabled`, `.strategies` | `true`; `{global: false, drift: false}` | Free on `local` and `mix`; cost `global` and `drift` comprehensiveness ([Citations](#citations)) |
| `search.abstention.mode`, `.on_insufficient` | `off`, `hedge` | `mark` loses 12 points of EM for 8 of decline recall; `abstain` declines answerable questions ([Declines and abstention](#declines-and-abstention)) |
| `search.global_search.evidence_tokens` | 4000 | -41% cost a query, no consistent quality difference ([Global evidence cap](#global-evidence-cap)) |
| `search.global_search.max_map_reduce_tokens` | 12000 | Keeps every ranked point, as upstream; 8,000 dropped some in 6 of 50 queries ([Global reduce budget](#global-reduce-budget)) |
| `search.global_search.use_dynamic_selection` | `false` | +65% cost, and 24 of 50 queries timed out in a slow run ([decision 0011](../decisions/0011-dynamic-community-selection-off.md)) |
| `search.local_search.text_unit_ranking` | `ppr` | `answer_contains` (first line) +12.1 [+5.3, +18.9] and recall@5 +8.2 [+2.8, +13.5] on 103 questions not used for the choice ([Local PPR ranking](#local-ppr-ranking)) |
| `search.local_search.report_selection` | `similarity` | `membership`: EM -4.0, token F1 -4.1, both significant ([Local report selection](#local-report-selection)) |
| `search.local_search.entity_frequency_threshold` | 20 | Without the cut recall@5 -1.75 [-3.12, -0.50] ([Retrieval switches](#retrieval-switches)) |
| `search.lightrag_search.kg_chunk_pick_method` | `weight` | `vector` n.s. ([LightRAG chunk picking and MMR diversity](#lightrag-chunk-picking-and-mmr-diversity)) |
| `search.fusion.diversity_lambda` | 0.5 | 0.7 and 1.0 n.s. ([LightRAG chunk picking and MMR diversity](#lightrag-chunk-picking-and-mmr-diversity)) |
| `search.hybrid.lexical_weight`, `vector_weight` | 0.5, 0.5 | With the reranker, 0.3 and 0.7 moved no recall@5 by more than 2.7 ([Hybrid weights](#hybrid-weights)) |
| `search.hybrid.lexical_fuzziness` | `AUTO` | No setting wins on both exact and misspelled names ([Lexical fuzziness](#lexical-fuzziness)) |
| `providers.rerank.kind` | `bedrock` | Off: recall@5 -7.9 (`local`), -25.4 (`mix`), -9.7 (`ppr`), all significant ([Reranking](#reranking)) |
| `models.embedding.model_id` | `amazon.titan-embed-text-v2:0` | Level with Cohere Embed v4 behind the reranker (Thai); weaker without it in ten other languages ([Embedding model by language](#embedding-model-by-language)) |
| `search.auto_routable_strategies` | `local`, `mix`, `global`, `iterative` | `iterative` over `mix`: recall@5 +13.9 and the last hop in the context for 21.5 points more of the multi-hop questions; `answer_contains` +12.5 over the whole answer, n.s. by the first line ([Iterative follow-up rounds](#iterative-follow-up-rounds)); `ppr` and `tree` are left out ([The ppr strategy](#the-ppr-strategy), [RAPTOR summary tree](#raptor-summary-tree)) |
| `search.iterative_search.base` | `ppr` | -70% cost a query against `mix`, no loss found ([A ppr base](#a-ppr-base)) |
| `search.iterative_search.max_rounds` | 2 | 3: +1.5 [-0.5, +3.75] adjusted, n.s., +2.7 s ([Iterative settings](#iterative-settings)) |
| `search.token_manager.max_context_tokens` | 30000 | 12000: -40% cost on `mix`, `answer_contains` n.s., citation precision -3.4 ([Iterative settings](#iterative-settings)) |
| `search.ppr_search.fact_search_type` | `vector` | `hybrid` -0.7 [-2.9, +1.0], as upstream ([The ppr strategy](#the-ppr-strategy)) |
| `aws.bedrock.default_effort` | `high` | `medium`: 2 s faster, `answer_contains` n.s., token F1 about -4, n.s. ([Iterative settings](#iterative-settings)) |
| `aws.bedrock.ingestion_effort` | `null` (`high`) | `low`: -19% ingestion cost, answers n.s. on 30 questions ([Ingestion effort](#ingestion-effort)) |
| `indexing.methodologies` | `[graphrag, lightrag]` | The tree gains 8 points over `naive`, less than half of what the graph strategies gain ([RAPTOR summary tree](#raptor-summary-tree)) |
| `processing.gleaning.max_rounds` | 3 | Rounds 2 and 3 add little graph and did not decide the answers either way ([Gleaning rounds](#gleaning-rounds)) |
| `search.model_timeout_seconds`, `search.query_timeout_seconds` | 90 s, 180 s | About 1.5 and 3 times the slowest of 5,846 queries ([Query deadlines and model timeouts](#query-deadlines-and-model-timeouts)) |
| `models.roles.evaluation` | Opus 5.5 on Bedrock | A Sonnet 5.5 judge shifted directness by 0.27 against another model's answers ([The evaluation judge](#the-evaluation-judge)) |
| `evaluation.judge_effort` | `low` | `high` extracts no better spans, and 10 of 100 pair splits failed ([Judge effort](#judge-effort)) |
| `graph.visualization.interactive.max_nodes`, `max_edges` | 600, 3000 | Layout about 2-3 s, page about 1 MB, on dense graphs too ([Graph page size](#graph-page-size)) |

## Answers

### Answer style

`global` answers in the comprehensive style, every other strategy in the
concise one.

- **Why.** Comprehensive `global` answers won comprehensiveness, diversity and
  empowerment at 0.95-0.99 with three judges, and at 0.89-0.95 with a judge
  that compares only what each answer adds, so the lead is not length alone.
  They cost $0.016 a query more and lose directness (0.29 [0.19, 0.39] with
  that judge).
- **`drift` stays concise** although comprehensive answers won the same way
  there: its p95 comes close to the deadline ([Query deadlines and model
  timeouts](#query-deadlines-and-model-timeouts)).
- **Limits.** The second judge is one model on one question set.

`search.answer_prompt_style: {global: concise}` gives short answers ([Answer
style](./retrieval.md#answer-style)).

### Citations

`search.citations` numbers the answer context and asks for `[n]` markers
([Citations](../guides/query.md#citations)). It is on for every strategy but
`global` and `drift`.

- **Why on.** On `local` and `mix` it changed no answer metric
  (`answer_contains` without citations -0.75 [-2.5, +0.75] adjusted, and 0.0)
  and cost nothing measurable, with citation precision 0.75 and 0.82 and
  recall 0.88 and 0.85.
- **Why off for `global` and `drift`.** The answers without citations won
  comprehensiveness: 0.617 [0.540, 0.695], Holm p 0.037 (`global`), and 0.642
  [0.573, 0.708], Holm p 0.002 (`drift`); with `run-eval`'s present split
  0.742 (`global`, Holm p 0.002).
- **Limits.** One judge on one question set. On questions `global` mostly
  declines, its citations attribute little (precision 0.087): a point credits
  every report of its map batch.

Set `search.citations.strategies: {global: true, drift: true}` where
attribution matters more than coverage; they then get the plain citation
instruction ([decision
0012](../decisions/0012-no-cite-where-possible-instruction.md)). `auto`
follows the strategy it routes to, and `iterative` its base.

### Declines and abstention

`search.abstention.mode: mark` makes a declined answer start with
`[NO_ANSWER]`; `on_insufficient: abstain` declines whenever the strategy found
its own context insufficient ([Declined
answers](../guides/query.md#declined-answers)). Both are opt-in. Measured on
100 answerable and 100 unanswerable multi-hop questions:

- **`mark`** cost 12 points of EM [-20, -5] on `local` and 10 [-18, -3] on
  `mix`, and raised decline recall by 8 [+3, +13] on `local`: the model
  already declines 83-87% of the unanswerable questions in its own words, and
  with the marker it also marks hedged answers that were right. Turn it on
  when a caller must tell a decline from an answer without reading it.
- **`abstain`** with `iterative` cost 13.8 points of token F1 [-21.7, -6.0]
  and 9.0 of decline precision: the controller called the context insufficient
  for 45% of the answerable questions too. `hedge` answers those with a
  caveat.
- **Limits.** One repeat, English, EM and token F1; about 19 of the 100
  unanswerable questions could be answered from other paragraphs.

### Global evidence cap

`search.global_search.evidence_tokens` (4000) caps the report text a `global`
answer reads beside its ranked key points.

- **Why.** Against no cap it saves 41% a query ($0.1016 to $0.0597) with no
  quality difference that two judges agreed on, and unlike `0` (key points
  only, -49%) it keeps the sources that the user and the `retrieval` evaluator
  read.
- **Limits.** 50 questions show only a win-rate difference above about 0.08,
  and they were written from the report summaries, the text the cap cuts. No
  record.

### Global reduce budget

`search.global_search.max_map_reduce_tokens` (12000) caps the ranked key
points a `global` answer reads. It is MS GraphRAG's `data_max_tokens`. On 50
sensemaking questions the points held at most 9,249 tokens, so 12,000 kept all
of them; 8,000 dropped the lowest-scored ones in 6 queries. The answers with
and without them were not compared.

### Text no community report covers

A community report needs a community, and a community at least
`graph.community_detection.min_community_size` (3) connected entities. So a
text unit is in no report when its entities are linked to too few others, when
it states no entity, or when its community's report failed. `global` does not
see it; `mix` and `local` search it as any other.

- **How often.** With Claude as the extraction model, no unit of three corpora
  (1,895, 452 and 136 units). With one-sentence documents 3 of 24; with a 3B
  local model 25 of 103 and 6 of 24. The length of the documents decides, not
  their number.
- **What follows.** The count is reported and changes no route: `auto` leaves
  `global` out only where there is no report at all. `run-describe` prints the
  count of your own namespace ([Inspect and
  export](../guides/inspect.md#what-a-description-holds)).

## Retrieval

### Local PPR ranking

`search.local_search.text_unit_ranking` orders the text units of `local`'s
expanded entities before the text quota cuts them. `ppr` ranks them by
HippoRAG 2's Personalized PageRank over the expanded entities, their
relationships and the passages they cite, seeded by `local`'s entities, the
question's passage hits and the endpoints of its relationship hits ([Design
§6.4](../design/retrieval-hipporag-raptor.md#64-hipporag-2-personalized-pagerank-ppr-local-ranking)).
`support` ranks by how many expanded entities cite a unit.

- **Why.** `ppr` against `support`: `answer_contains` (first line) +10.0 [+5.6,
  +14.6] (Holm p 0.001) on 205 test questions on AWS. On the 103 of them that
  were not used for the choice, `answer_contains` +12.1 [+5.3, +18.9] and
  recall@5 +8.2 [+2.8, +13.5]. This is the one default confirmed on held-out
  questions. On the 200 questions it was chosen on: recall@5 +6.1 [+2.9, +9.4],
  supporting paragraphs in the context +12 to +13, `answer_contains` (whole
  answer) +3.5 [+0.5, +6.75].
- **Cost.** One query embedding and +0.10 s [+0.05, +0.18] of retrieval a
  query, one at a time. With 40 concurrent queries in one process it adds 1.6
  to 2.2 s: measure your own latency if you serve many from one process.
- **Limits.** English multi-hop text. `drift`'s follow-ups keep `support`
  (`search.drift_search.text_unit_ranking`), because only `local` was
  measured.

```yaml
search:
  local_search:
    text_unit_ranking: support
```

### Local report selection

`search.local_search.report_selection: similarity` reads the reports most
similar to the query entities; `membership` those of the leaf communities the
traversed entities belong to. MS GraphRAG's `local` reads each entity's
community at its `community_level` cut instead, which was not measured.

- **Why.** `membership` scored EM -4.0 [-7.75, -0.25] and token F1 -4.1 [-7.7,
  -0.6].
- **Limits.** In sample, EM and token F1 only, no record.

### Retrieval switches

Six retrieval switches were compared with their defaults, and none was better
on the answers:

- **`search.local_search.entity_frequency_threshold`** (20) stays for its
  retrieval: without it recall@5 -1.75 [-3.12, -0.50] and supporting
  paragraphs in the context -2.42 [-3.96, -1.04] (in sample, no record).
- **`search.local_search.seed_score_ratio`** (0.6): no value from 0 to 1 moved
  recall@5 by more than 0.3 points (416 questions in four languages, retrieval
  only, without the reranker, 2026-12-29).
- **LightRAG's chunks**: no cut per side before the rerank, and chunks picked
  from upstream's merged, token-truncated lists, both n.s.
- **Relationships embedded** as upstream LightRAG does (source, target and
  description), n.s.; it would re-embed every relationship.
- **`search.token_manager.type_budgets`** could not be measured: the shares
  never bound on MuSiQue. They need a corpus whose contexts fill their budget.

### LightRAG chunk picking and MMR diversity

`search.lightrag_search.kg_chunk_pick_method` is `weight`; `vector`, upstream
LightRAG's default, was n.s. (`answer_contains` -1.5 [-4.5, +1.25] on `mix`,
-1.25 [-4.5, +2.0] on `hybrid`). `search.fusion.diversity_lambda` is 0.5; 0.7
and 1.0 were n.s. on `mix`. The order in which `weight` takes a hit's chunks
(most cited first) is upstream's and was not in these runs.

### Hybrid weights

`search.hybrid.lexical_weight` and `vector_weight` (0.5 each) weigh the two
sides of every hybrid search. Retrieval only, 70 MuSiQue questions:

- **With the default reranker** lexical weights of 0.3 and 0.7 moved no
  strategy's recall@5 by more than 2.7 points. For `mix` this measures only
  the few units of the search output, not what its answer reads.
- **Without it the fused order decides**, and no pair suits everyone: a
  lexical weight of 0.1-0.3 raised `naive` by 4 to 5 points and `ppr` by 7 to
  8, but lowered `local`, whose entity lookups are name searches, by 3.1. And
  on single-passage questions in seven languages 0.3 put the right unit first
  less often, by 1.5 points in English to 9.1 in Thai.
- **Where that order shows.** With `providers.rerank.kind: none`, when a
  rerank call fails, and in every intermediate search that is never reranked
  (`ppr`'s seeds, `local`'s entity lookups, `iterative`'s follow-ups).

### Reranking

`providers.rerank.kind: bedrock` reranks the fused hits.

- **Why.** Off, recall@5 falls by 7.9 [-14.1, -1.8] adjusted (`local`), 25.4
  [-32.2, -18.8] adjusted (`mix`) and 9.7 (`ppr`), all significant, for a
  saving of about $0.002 and 0.3 to 0.6 s a query.
- **Limits.** Every answer estimate is negative too, but none is significant
  (`mix`: `answer_contains` -2.75 [-6.5, +0.5] adjusted). The loss is not all
  the reranker's: LightRAG's own retrieval, without one and with the question as
  its keywords, reaches recall@5 0.699 on 70 of these questions, and `mix` with
  it 0.718, so much of `mix`'s loss is its fusion order.

### Lexical fuzziness

`search.hybrid.lexical_fuzziness` (OpenSearch only) trades near-miss names for
typos. On synthetic names `AUTO` found a misspelled one first for 0.98 of the
queries, but put other names among the top 10 for 0.42-0.48 of the correctly
spelled ones; `0` puts none there and finds no misspelled name. Which is
better depends on how often queries misspell a name. Set `0` where names are
typed exactly (codes, identifiers) and near-miss names must not match.

### Embedding model by language

The default, Titan Text Embeddings V2, is [optimized for
English](https://docs.aws.amazon.com/bedrock/latest/userguide/titan-embedding-models.html).
For text units indexed in their own language, without a reranker, the share of
questions whose passage came first:

| | English | Ten other languages | Weakest |
|---|---|---|---|
| Keywords alone | 0.903 | 0.869 (Arabic) to 0.950 (Korean) | Arabic |
| Titan V2, hybrid (default) | 0.954 | 0.859 (Thai) to 0.949 (Korean) | Thai |
| Cohere Embed v4, hybrid | 0.962 | 0.924 (Turkish) to 0.967 (Korean) | Turkish |

- **Titan's hybrid search** beats keywords alone in most of the languages
  measured (English +5.1 [+3.4, +6.8]), is level in Greek, Hindi and
  Vietnamese, and loses in Thai (-4.0 [-6.4, -1.7]).
- **Behind the default reranker** the two models were level on 200 Thai
  questions (0.960 each), so the default stays.
- **Without a reranker**, in a language Titan is weak in, use Cohere Embed v4
  or lean on the keywords (`search.hybrid.lexical_weight: 0.7`: +5.0 points in
  Thai, +3.1 in Greek, -1.1 in English).
- **Limits.** Text units only; questions written with the passage in view,
  which favours keywords. A corpus translated into English is searched in
  English.

## Strategies

### The ppr strategy

`ppr` answers from HippoRAG 2's PageRank alone: no query extraction, one model
call. It is the cheap, fast option, and `auto` does not route to it by
default.

- **Against `local`**, on 205 test questions on AWS (an index without
  gleaning): `answer_contains` (first line) -2.7 [-7.3, +1.7] and recall@5
  -1.1 [-3.6, +1.3], both n.s., at half the cost ($0.015 against $0.032 an
  answer) and half the median latency (3.2 s against 6.4 s). Read over the
  whole answer it is -6.1 [-10.7, -1.7]. On the 70 questions of a smaller
  index, -6.7 [-13.1, -0.5] by the first line, Holm p 0.054.
- **Against `mix`**: n.s. at 3.4 times less cost, but weaker on 4-hop
  questions (token F1 -15.7 [-28.5, -5.2], a subgroup).
- **Its settings.** `search.ppr_search.fact_search_type: vector` is upstream's
  and lost nothing (`hybrid` -0.7 [-2.9, +1.0] recall@5). The bounds of the
  walk, which HippoRAG 2 does not have, moved recall@5 by at most 2.0 points,
  n.s.
- **The passage hits are fused in once more**, beside the PageRank they seed;
  HippoRAG 2 ranks by the PageRank alone. This holds the right text in first
  place for single-hop questions when nothing reranks them (without it -15.9
  [-18.7, -13.3]) and costs multi-hop ones 3.9 [+1.7, +6.5] to 5.6 [+1.9,
  +10.0] points of their supporting passages with the reranker on. It stays,
  as each form tried loses somewhere; no answer was measured. On a multi-hop
  corpus without a reranker set `search.fusion.fusion_weights:
  {ppr_seed_text_units: 0}`.

Select it by name, or add it to `search.auto_routable_strategies`: the config
then loads with a WARNING that cites this section, as the router was not
measured choosing it.

### Iterative follow-up rounds

`iterative` reruns its base strategy for the bridge entities a fast-model
controller says the answer still depends on ([Design
§6.3](../design/retrieval-graphrag-lightrag.md#63-iterative-bridge-follow-up-iterative_searchpy-opt-in)).
`auto` may route to it; no default selects it.

- **Why.** Over `mix`, against `mix`: recall@5 +13.9 and the last-hop
  paragraph in the context for 21.5 points more of the questions.
  `answer_contains` over the whole answer rose by 12.5 [+7.5, +18.0], in a
  second run by 13.0 [+8.0, +18.0]; by the first line it is n.s. on the 70
  questions whose answers were kept (+1.9 [-4.9, +8.9]). The gain comes from the
  questions whose first context lacked a paragraph; the others did not lose.
- **Cost.** Over the default `ppr` base about $0.021 a query, over `mix`
  $0.065-0.069; the median query takes about 10 s longer than `mix`.
- **Routing.** 95% of the MuSiQue questions went to `iterative`, and `auto`
  gained `answer_contains` (whole answer) +12.0 [+7.0, +17.0] over `mix`. Other
  multi-hop questions reach it less often, 75% of HotpotQA's and 84% of
  2WikiMultihopQA's, the rest going to `local`. Of 100 single-hop questions 2
  and 4 went there in two passes, and no sensemaking question did. How many
  sensemaking questions `auto` sends to `global` depends on how they are
  worded: 45 to 48 of 50 in one set, 14 to 16 in another, the rest mostly to
  `mix`, which answers those better ([decision
  0009](../decisions/0009-narrow-global-router-entry.md)). Route a sample of
  your own questions with `run-eval --search-strategy auto`, and ask with
  `--search-strategy global` when the answer must read the community reports.
- **Limits.** In sample, over the `mix` base; the answers are measured
  on MuSiQue only. Decomposing the question first was no better ([decision
  0013](../decisions/0013-no-question-decomposition.md)).

To keep `auto` off it, list the strategies without it:

```yaml
search:
  auto_routable_strategies: [local, mix, global]
```

### A ppr base

`search.iterative_search.base: ppr` runs HippoRAG 2's PageRank as round 0 and
again in each follow-up round, with the controller's bridge entities added to
its seeds.

- **Why.** 30% of the cost of a `mix` base with no loss found: -70% a query
  (Holm p 0.0025) on 70 questions, and on 300 over Korean, Japanese and
  Chinese text `answer_contains` (first line) -1.0 [-4.0, +2.0] at -59% cost.
- **No claim of better answers.** On the questions the default was chosen on,
  `answer_contains` by the first line rose by 7.9 [+2.1, +15.0] (Holm p 0.024)
  in the latest run and 5.5 [+1.4, +10.0] over three; over the whole answer the
  three give -0.9 [-2.9, +1.1].
- **Needs** a namespace that holds `hipporag`, which takes exactly the
  artifacts `lightrag` does; a query on another is refused before any model
  call.

### Iterative settings

Each was n.s. on the answers, so each default stays; three are levers:

- **`search.iterative_search.max_rounds`** (2): 3 gave `answer_contains` +1.5
  [-0.5, +3.75] adjusted for +2.7 s and +$0.0024 a query. The controller
  rarely calls the context sufficient, so 44% of the questions stop at the cap
  even then.
- **`search.token_manager.max_context_tokens`** (30000): 12000 saves 40% a
  query on `mix` and 13% on `local`, with a possible small loss on `mix`
  (`answer_contains` -2.25 [-5.75, +0.75] adjusted) and a real one of citation
  precision (-3.4 [-6.0, -1.1] adjusted).
- **`aws.bedrock.default_effort`** (`high`): `medium` answers about 2 s faster
  and 4% cheaper, with a possible small loss of token F1 (-3.6 and -4.4, n.s.
  after the correction).

### RAPTOR summary tree

`tree` searches the text units and every level of a summary tree ([Design
§6.5](../design/retrieval-hipporag-raptor.md#65-raptor-summary-tree-raptor-tree-opt-in)).
It is opt-in: `raptor` is not in `indexing.methodologies`, and `auto` does not
route to `tree` (adding it loads with a WARNING that cites this section).

- **What it gives.** Against `naive`, `answer_contains` (whole answer) +8.0
  [+3.0, +14.0] for $0.0060 and 1.2 s a query; the tree of 3,318 text units
  cost $0.22 to build.
- **Why opt-in.** `mix` and `local` gained 19 and 18 points over `naive` on
  the same questions, and this is one repeat of 100 questions on one corpus.
- **Clusters.** `kmeans` groups the vectors on 100 principal axes: on 10, the
  summaries nearest to a multi-hop question covered 12.8 points less of its
  supporting text ([the runs](./evidence-runs.md#raptor-summary-tree)). The
  answers above are of 10.
- **Not measured.** A `[raptor]`-only namespace (the measured one also held
  the graph, which `tree` fuses), long documents, `scope: document` and
  `algorithm: gmm`.

### Sensemaking strategies

Every strategy against `global` on the 50 sensemaking questions, all with the
comprehensive answer; the win rate is the strategy's (bold: Holm p below
0.05):

| Strategy | Comprehensiveness | Diversity | Empowerment | Directness | Cost a query | p50 |
|---|---|---|---|---|---|---|
| `drift` | 0.655 | 0.472 | **0.746** | **0.829** | $0.132 | 53 s |
| `tree` | 0.627 | 0.569 | **0.706** | **0.746** | $0.049 | 20 s |
| `mix` | 0.576 | 0.569 | **0.674** | **0.757** | $0.095 | 27 s |
| `local` | 0.542 | 0.568 | **0.675** | **0.710** | $0.066 | 25 s |
| `naive` | 0.445 | 0.473 | 0.625 | **0.652** | $0.038 | 18 s |
| `global` | — | — | — | — | $0.071 | 29 s |

- **No strategy beat `global`** on comprehensiveness or diversity.
- **`drift` answered best**, ahead of `local` on three of the four criteria,
  at about twice `global`'s cost and latency.
- **`mix` matched `global` without community reports**, which are about a
  quarter of an index's cost: a `[lightrag]` namespace builds none
  ([methodology profiles](./overview.md#methodology-profiles)).
- **`simple`** was not compared ([decision
  0001](../decisions/0001-simple-strategy-kept.md)).
- **Limits.** One corpus, one judge, and questions written from the report
  summaries `global` reads. By default every strategy but `global` answers
  concisely, which this comparison does not show.

## Ingestion

### Gleaning rounds

`processing.gleaning.max_rounds` (3) asks the extraction model again for what
it missed.

- **What it adds.** Round 1 adds 6.0 points of the relationships that link one
  hop to the next, rounds 2 and 3 another 2.0. Gleaning is 47% of the cost of
  an ingestion, rounds 2 and 3 about two thirds of that.
- **Why 3.** The answers with one round were mixed: `answer_contains` -3.0
  [-6.5, 0.0] on `local`, EM +5.0 [+1.0, +9.5] on `mix`. `max_rounds: 1` keeps
  most of the relationships for about a third of the gleaning cost ([Cost
  levers](../guides/ingest.md#cost-levers)).
- **Limits.** One repeat, in sample, no record; paragraphs of about 110
  tokens, where the GraphRAG paper motivates gleaning with chunks of 600 to
  2,400.

### Ingestion effort

`aws.bedrock.ingestion_effort: null` inherits `default_effort` (`high`). `low`
cut the ingestion cost by 19% on 109 documents, with 11% fewer entities and
20% fewer relationships. The answers to 30 questions were n.s., but 30
questions cannot show a small loss, so it stays a cost lever ([Cost
levers](../guides/ingest.md#cost-levers)).

### Reset cost after incremental runs

A reset re-clusters the whole graph and reuses the stored descriptions and
reports whose input is unchanged, so it asks the model mostly for communities
that came out differently: after 23 incremental runs 17-20 model calls,
against 197 for the first build (a scripted model; calls, not tokens). When to
reset: [rebuild signals](../guides/incremental.md#rebuild-signals).

### Ingestion memory and run time

The runbook's [capacity sizing](../operations.md#capacity-sizing) scales these
figures. Memory follows the extracted entities and relationships more than the
text units:

| Build (embedded stores, fake models unless said) | Memory per text unit | Raw items per unit |
|---|---|---|
| 5,000 to 60,000 short units (200 characters) | 42 KiB | 2-3 entities |
| 33,165 paragraphs, 256-dimension embeddings | 136 KiB | about 4 |
| 1,895 paragraphs (550 characters) | 190 KiB | about 9.7 |
| 3,149 dense units | 470 KiB | about 77 |
| `raptor` only on AWS, 50,000 paragraphs, Haiku 5.5 | 21 KiB | — |

Add about 0.2 GiB, 11 KiB of stage cache a unit and about 8 ms a unit of work
outside the model calls. Chunks of the default size (1,200 tokens, about 4,800
characters) are longer than any of these. A real model extracted about 27
items a unit from the same paragraphs, and the memory of such a build has not
been measured: the runbook's figure is an estimate between these builds.

### Token estimate

Bedrock's CountTokens does not count Claude Opus 4.7 and later, so their
context budgets use a local estimate. A budget takes the larger of two: the
characters at each script's rate times `token_estimate_multiplier` (1.3), and
the text's length at its language's rate (`LanguageProfile.chars_per_token`),
10% over.

- **Why two.** The first alone let German and Vietnamese contexts overfill the
  window by up to 75%. With both, the twelve languages measured are counted at
  1.10 to 1.26 times their Claude tokens.
- **Scripts without a language profile** take the rate that covers Claude,
  Titan and Cohere at once, so a context in Armenian or Georgian is budgeted
  up to 2.6 times too high: smaller than it could be, never over the window.
- **Limits.** French, Italian and Portuguese were not measured and keep the
  first estimate; mixed-script sections were not measured.

The rates by language, script and symbol are in [Evidence runs: Token
estimate](./evidence-runs.md#token-estimate).

## Evaluation

### The evaluation judge

On Bedrock the LLM judges of `run-eval` default to Opus 5.5, a model other
than the default answer model. A Sonnet 5.5 judge gave the other model's
answers a directness win rate 0.27 [0.16, 0.38] lower than a GPT-5.5 judge
did. Opus 5.5 costs twice Sonnet 5.5 a token, and only the judges call it
([Model selection notes](../reference/models.md#model-selection-notes)).

The differential judge favours one answer slot (by 0.24 on comprehensiveness
when a configuration was judged against itself), so `run-eval` judges each
pair in both slot orders and averages.

### Judge effort

`evaluation.judge_effort: low`. `high` returned the same span for 84-86% of
1,600 answers (two `low` passes: 93-95%), with EM 1.0 to 1.75 lower, n.s. For
the pairwise judge it raised position consistency from 0.82 to 0.86, but 10 of
100 pairs failed at the output limit, for about 1.7 times the cost.

## Operational limits

### Query deadlines and model timeouts

`search.model_timeout_seconds` is 90 s and `search.query_timeout_seconds` 180
s.

- **Why.** In 5,846 evaluation queries on AWS the p99 took 47 s and the
  slowest 61 s. One answer request can be most of that, so 90 s for one
  request is about 1.5 times the slowest query, and 180 s leaves room for a
  second attempt after one stall. A third would start after the deadline.
- **`drift` is the exception**: 147 s at p95 with the concise answer, 168 s
  with the comprehensive one. Give a deployment that routes `drift`, serves it
  under load or gives it the comprehensive style 300 s ([Query deadlines and
  model timeouts](../operations.md#query-deadlines-and-model-timeouts)).

### Graph page size

`graph.visualization.interactive.max_nodes` (600) and `max_edges` (3000) bound
the graph that `run-visualization`'s interactive page and the console's Graph
page draw. 600 nodes take 1.7 s to lay out on a sparse graph and 2.1-2.9 s on
a dense one. The edges decide the page: a dense graph's 27,863 made 8.1 MB and
blocked the browser for 4.3-5.1 s, 3,000 of them 1.06 MB and 0.9-1.6 s. 3000
is 5 edges a node, so a sparse graph keeps all of its edges, and every node
keeps its strongest edge before any gets a second.

### Ontology and RDF parse cost

An `owl` [schema source](../guides/ontology.md#load-cost) and an `rdf` [seed
graph](../guides/seed-graphs.md#configure) are parsed into memory before
anything is mapped:

- **Ontology.** About 3 s and 85 MB per MB of Turtle: about 5 GB at the
  default `options.max_bytes` (64 MiB).
- **RDF seed.** 25 (N-Triples) to 150 (dense Turtle) times the file size,
  before `max_nodes` is checked: up to about 5 GB at the `rdf` default
  `max_bytes` (32 MiB).

They depend on the machine, the rdflib version and the file. Measure yours
with the [ontology preview](../guides/ontology.md#preview) or the [seed
preview](../guides/seed-graphs.md#preview) before you size a task.

### On-disk vector recall

[On-disk vector storage](../operations.md#on-disk-vector-storage) trades
recall for data-node memory. On 50,000 synthetic vectors recall@10 was 1.0
unquantized (61 MB), 0.95 with faiss 8x (17 MB), 0.93 with lucene 4x and 0.78
with faiss 32x (12 MB), the default of `on_disk`. Measure recall on your own
corpus before you choose a level.

### Usage records against the bill

A `run-eval` USD estimate prices the calls the usage records count ([Comparing
strategies](../guides/evaluate.md#comparing-strategies)): requests the client
resent, failed calls and the warm-up queries are not in it. Bedrock counted
13% more Sonnet 5.5 invocations than recorded calls, with tokens within 4.6%
(input) and 0.9% (output). To reconcile the counters with CloudWatch:
[Alarms](../operations.md#alarms) (model usage metrics).

## Settings no run compared

The configuration reference lists every numeric default that no run compared
([Defaults no run
compared](../reference/configuration.md#defaults-no-run-compared)). Measure
`search.local_search.type_quota` first on a corpus of short chunks: it decides
what the context holds there. These depart from upstream with no run behind
the departure ([what is known of
them](./evidence-runs.md#departures-from-upstream-with-no-run)):

- `graph.community_detection.max_cluster_size` 20 (MS GraphRAG: 10), which
  saves reports: 10 makes 4,147 instead of 2,447 on 1,895 paragraphs;
- `graph.community_detection.report_generation.max_report_context_tokens` 4000
  (MS GraphRAG: 8000), which saves almost nothing: about $0.44 there;
- `search.drift_search.k_followups` 10 and `n_depth` 2 (MS GraphRAG: 20 and
  3): at most 27 model calls a query instead of 67;
- `search.global_search.max_reports_per_level` 100, in effect 99: `global`
  maps the reports most similar to the query where MS GraphRAG maps the whole
  cut. Every `global` result on this page ran with the cap.

## Limits of the evidence

- **One corpus, one model family.** The answers were measured on MuSiQue, once
  also on 300 Korean, Japanese and Chinese questions ([A ppr
  base](#a-ppr-base)), and with Claude models only. A default that was n.s.
  here may matter on your corpus.
- **In sample.** The defaults chosen by a significant difference report their
  gain on the questions they were chosen on; only `text_unit_ranking: ppr` was
  measured again on others. The best of several arms also carries the noise
  that favoured it, so expect smaller gains. To choose without this bias, tune
  on one half of a benchmark and report on the other ([Tune and test
  halves](../guides/benchmarks.md#tune-and-test-halves)).
- **No records.** The saved answers of the runs before 2026-11-22 are not kept,
  so their numbers are the only evidence of the defaults they decided.
- **The model knows the corpus.** Without any context the answer model names
  the gold answer for up to 44% of the MuSiQue questions, so absolute scores
  overstate what retrieval adds. Read the paired differences.
- **LLM judges** favour longer answers, their own model's answers and one
  answer slot. Read a win rate with its position consistency.
- **Noise.** Below about 1.5 points of `answer_contains`, 3 of EM or token F1,
  or 2.5 s of latency, two runs of one configuration differ as much ([Noise
  floor and baselines](./evidence-runs.md#noise-floor-and-baselines)).
- **Embedded stores.** Latencies are from the SQLite stores, except the
  deadlines and the `ppr` run on AWS.
- **Older prompts.** Most runs predate today's citation and report prompts and
  the fenced span prompt ([What the runs did
  differently](./evidence-runs.md#what-the-runs-did-differently)).
- **Costs** use [dated list prices](./evidence-runs.md#list-prices-used) and
  are upper bounds where the prompt cache hit.

To run one of these comparisons on your corpus: [Reproducing a
measurement](./evidence-runs.md#reproducing-a-measurement).
