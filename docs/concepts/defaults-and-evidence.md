# Defaults and evidence

Several defaults were set, or kept, from real-model measurements rather than
by analogy with the papers. This page is the one place that holds those
numbers: how they were measured, what each one showed, what it cost, and how
to run the same comparison on your own corpus. The pages that explain a
setting (the [guides](../index.md#page-map), [Operator Runbook](../operations.md),
[Design Doc](../design.md)) link here for the evidence.

**Intervals.** Every interval below is a paired bootstrap interval over
questions, of one of two kinds:

- **95%**: the interval of that one difference, not adjusted for the other
  differences the run read. Every interval of the runs before 2026-11-07
  is of this kind, and so is an unlabelled one.
- **adjusted**: the simultaneous interval over its family of tests, as
  `run-eval` reports it since 2026-11-07 (confidence 1 - 0.05 / m for a
  family of m tests, so wider;
  [evaluation output](../reference/evaluation-output.md)). The sections on
  the runs of 2026-11-07 and later label each interval.

**Significance.** A difference is significant when its Holm-adjusted p
value (*Holm p*) is below 0.05, over the family of tests the section
names. A run before 2026-11-07 that names no Holm correction predates the
adjustment: there a difference is significant when its 95% interval
excludes zero, which is weaker evidence
([Limits of the evidence](#limits-of-the-evidence)). "n.s."
means not significant. A difference that is not significant kept the
existing default.

**Which metric decides.** Since 2026-12-16 a default is decided on
`answer_contains` and the retrieval metrics, with exact match and token F1
on extracted spans kept for comparison with papers
(the [evaluation guide](../guides/evaluate.md)). A row measured before
that may rest on exact match or token F1 alone; such a row says so.

## How the measurements were run

One real-model evaluation in November 2026 (package at commit `f04ee50d`)
measured most of the defaults below:

- **Models and stores.** Amazon Bedrock in us-west-2: Claude Sonnet 5.5 for
  the default tier (extraction, reports, answers), Claude Haiku 5.5 for the
  fast tier, Titan Text Embeddings V2 and Cohere Rerank 3.5. The graph and
  vector stores were the embedded SQLite stores
  ([local stores with Bedrock models](../guides/local-mode.md#local-stores-with-bedrock-models)),
  so latencies include no network hop to Neptune or
  OpenSearch.
- **Index.** `prepare-benchmark musique --limit 200 --seed 0`: 200 MuSiQue
  questions over 3,318 paragraphs (about 280,000 words), ingested once with
  the defaults and shared by every arm. Building it took 16,069 model calls
  (51.4M input and 26.9M output tokens), $371.64 at the list prices below,
  in about 2.5 hours.
- **Question sets.** The 200 MuSiQue questions for `local`, `mix` and
  `hybrid` (EM, token F1, `answer_contains`, retrieval MRR); a 50-question
  sensemaking set (5 personas x 5 tasks x 2, written by Opus 5.5 from the
  level-0 community report summaries) for `global` and `drift`; and a
  109-document slice with 30 questions (their supporting paragraphs plus one
  distractor each). The 70 answerable questions of the 1,895-paragraph index
  used below are all among these 200: a measurement on it repeats the
  questions the defaults were chosen on.
- **Repeats and judges.** Every arm answered twice and each query was
  averaged over the repeats before pairing. Pairwise verdicts
  (comprehensiveness, diversity, empowerment, directness) count only when
  both answer orders agree, judged by Opus 5.5, Sonnet 5.5 and GPT-5.5;
  the pairwise judge read each arm's first repeat only. The repeats and the
  arms of a comparison reused one query extraction per question
  (`search.query_extraction_cache_size`), so they differ in the answer call
  and what follows the extraction, and the spread between repeats
  understates the run-to-run noise.
- **Answer scoring.** EM and token F1 scored a short answer span the fast
  model extracted from each answer (`evaluation.answer_span: extracted`)
  with SQuAD's official normalization
  (`evaluation.answer_normalization: official_squad`), not the package
  defaults (`first_line`, `default`), so the numbers sit closer to the
  papers'. `answer_contains` read the whole answer then, support included
  (it reads the first line now; the `answer_contains` numbers on this page
  are not comparable with a run of now). The
  [answer reader](../reference/evaluation-output.md#what-counts-as-a-match)
  of 0.5.0 moves none of them: it scores each of the 13,587 kept MuSiQue
  answers as 0.4.0 did, read whole or by the first line.
- **Latency.** The arms of a comparison ran one after the other, all the
  repeats of one arm before the next, so a latency difference between arms
  also measures what changed on the host and the endpoints in between.
  Three runs of one configuration on one index differed by 0.5 to 2.3 s a
  query on average, every difference "significant" by the paired interval.
  So a latency difference between arms below about 2.5 s is not evidence,
  and a larger one is an estimate; only the PPR ranking's retrieval time
  ([Local PPR ranking](#local-ppr-ranking)) was paired one query at a time.
  The runs of 2026-11-07 answered every comparison interleaved in one
  `run-eval`; there an empty arm moved the mean latency by -0.10 and
  +0.14 s, but its 95% intervals reached +0.67 s, and separate invocations
  differed by about 1 s
  ([Noise floor and baselines](#noise-floor-and-baselines)).
- **Cost.** Each run's library-metered tokens times the list prices. The
  meter of that version counted prompt-cache reads and writes as input
  tokens, so every cost below is an upper bound when the cache hit.
- **Records.** A measurement whose runs were kept can be published as one
  release asset of the repository, `<name>.tar.gz`: its saved runs and
  comparison with a `record.json` index (each file's SHA-256, the package
  version and commit the runs record, the dataset's content hash), packed by
  `uv run python scripts/pack_evidence_record.py RUN_DIR --name <name>`
  (refused unless the dataset is a public benchmark the package prepares:
  a record holds the answers and the contexts they read) and uploaded by
  the maintainer. To rebuild its comparison, download the asset, run
  `tar -xzf <name>.tar.gz` and `run-eval --from-results <name>
  --output-directory rebuilt` (no config: the record's prices price it).
  A run from an installed wheel records no commit (`git_sha` null), so the
  section names the commit it ran at.

## List prices used

On-demand list prices on 2026-11-04 (AWS Price List API, us-west-2, global
cross-Region inference profile, standard tier), per million tokens unless
noted. They were the prices at the time of measurement; check current
pricing before you reuse a dollar figure.

| Model | Input | Output | Cache write | Cache read |
|---|---|---|---|---|
| Claude Sonnet 5.5 | $2.00 | $10.00 | $2.50 | $0.10 |
| Claude Haiku 5.5 | $0.10 | $0.50 | $0.125 | $0.01 |
| Claude Opus 5.5 | $4.00 | $20.00 | $5.00 | $0.20 |
| GPT-5.5 (judge only; in-Region model card price, used as an upper bound) | $5.50 | $33.00 | — | — |
| Titan Text Embeddings V2 | $0.02 | — | — | — |
| Cohere Rerank 3.5 | $2.00 per 1,000 search units | — | — | — |

An in-Region inference profile lists Sonnet 5.5 about 10% higher. To price
your own runs, give `run-eval` your prices (`models.prices`,
[Evaluation: Comparing strategies](../guides/evaluate.md#comparing-strategies)): the package
ships no price table, because one would go stale.

## Measured defaults at a glance

| Setting | Default | Measured |
|---|---|---|
| `search.answer_prompt_style` | `{global: comprehensive}` | Comprehensive global answers beat concise ones on comprehensiveness, diversity and empowerment at 0.95-0.99 with all three judges, +$0.016 per query, and at 0.89-0.95 with a judge that compares only what each answer adds; they lose directness (0.29 [0.19, 0.39] with that judge). DRIFT stays concise for its latency ([Answer style](#answer-style)) |
| `search.global_search.evidence_tokens` | 4000 | -41% cost per global query against no cap, no consistent quality difference, sources kept ([Global evidence cap](#global-evidence-cap)) |
| `models.roles.evaluation` | Opus 5.5 on Bedrock | Against a GPT-5.5 judge, a Sonnet 5.5 judge shifted directness by -0.27 [-0.38, -0.16] when it judged its own answers ([The evaluation judge](#the-evaluation-judge)) |
| `processing.gleaning.max_rounds` | 3 | Within one ingestion, round 1 adds +6.0 points of bridge relationships and rounds 2-3 +2.0; decomposition answers found as graph entities +1.3 points [+0.4, +2.3] over extraction alone, +0.4 [0.0, +1.0] from rounds 2-3. Gleaning is 47% of the ingestion cost. Answers with round 1 alone against 3 rounds were mixed: `local` `answer_contains` -3.0 [-6.5, 0.0], `mix` EM +5.0 [+1.0, +9.5] ([Gleaning rounds](#gleaning-rounds)) |
| `search.lightrag_search.kg_chunk_pick_method` | `weight` | `vector` n.s. on `mix` and `hybrid`; its +1.5 s latency is within the run-to-run variation ([LightRAG chunk picking and MMR diversity](#lightrag-chunk-picking-and-mmr-diversity)) |
| `search.fusion.diversity_lambda` | 0.5 | 0.7 and 1.0 n.s. on `mix` ([LightRAG chunk picking and MMR diversity](#lightrag-chunk-picking-and-mmr-diversity)) |
| `search.abstention.mode` | `off` | `mark` against `off` on 100 answerable and 100 unanswerable multi-hop questions: EM -12 points [-20, -5] on `local`, -10 [-18, -3] on `mix`, for decline recall +8 [+3, +13] over the declines the model already writes in prose. Machine-readable declines, so opt-in ([Declines and abstention](#declines-and-abstention)) |
| `search.abstention.on_insufficient` | `hedge` | `abstain` with `iterative`: decline precision -9.0 points, token F1 -13.8 [-21.7, -6.0]; the controller flagged 45% of the answerable questions insufficient ([Declines and abstention](#declines-and-abstention)) |
| `search.local_search.report_selection` | `similarity` | `membership` (MS GraphRAG local's membership, over leaf communities rather than upstream's `community_level` cut) scored EM -4.0 and token F1 -4.1 points, both significant (exact match and token F1 only: measured before `answer_contains` decided, and no `answer_contains` or retrieval number of that run is kept) ([Local report selection](#local-report-selection)) |
| `search.local_search.text_unit_ranking` | `ppr` | Against `support` on 200 MuSiQue questions, two repeats: recall@5 +6.1 [+2.9, +9.4] and supporting paragraphs in the context +12 to +13 points; answers no worse (`answer_contains` +3.5 [+0.5, +6.75], borderline after a multiplicity correction; EM and token F1 n.s.); +0.10 s retrieval a query. On 103 questions not used for the choice: `answer_contains` +12.1 [+5.3, +18.9] ([Local PPR ranking](#local-ppr-ranking)) |
| `search.local_search.entity_frequency_threshold` | 20 | Without the cut, recall@5 -1.75 points [-3.12, -0.50] and supporting paragraphs in the context -2.42 [-3.96, -1.04], both significant; +3.08 s per answer, run separately (see *Latency* in [How the measurements were run](#how-the-measurements-were-run)) ([Retrieval switches](#retrieval-switches)) |
| `search.auto_routable_strategies` | `local`, `mix`, `global`, `iterative` | `iterative` over `mix` against `mix` on multi-hop questions: `answer_contains` +12.5 points [+7.5, +18.0], token F1 +5.2 [+0.2, +10.1], last hop in the context +21.5; p95 11.1 s to 27.4 s. It cost +$0.0099 a query over `mix` (+18%) in the baselines of 2026-11-07, not the +$0.002 of that first run. These runs, and the `auto` routing run, used `iterative` over `mix`, the base before 2026-12-16; over the `ppr` base, the default since, `iterative` costs about $0.021 a query against $0.069 over `mix` ([A ppr base](#a-ppr-base)). `decompose` was no better than the loop, so it stays off ([Iterative follow-up rounds](#iterative-follow-up-rounds)) |
| `indexing.methodologies` | `[graphrag, lightrag]` (no `raptor`); `tree` is not in `search.auto_routable_strategies` (adding it loads with a WARNING citing this) | `tree` against `naive` on 100 MuSiQue questions, one repeat, on a namespace that also held the graph (so `tree` fused its graph signal too): `answer_contains` +8.0 points [+3.0, +14.0], EM +9.0 [+2.0, +16.0], token F1 +7.5 [+1.1, +14.1], recall@5 -0.6 n.s., +1.2 s and +$0.0060 a query; `mix` and `local` scored +19 and +18 points of `answer_contains` over `naive` on the same questions. A `[raptor]`-only namespace was not measured. One repeat on one corpus, so opt-in. On sensemaking questions, with the comprehensive answer, `mix`, which needs no community reports (`[lightrag]`; regenerating that index's community reports alone cost about a quarter of its build), answered at least as well as `global` ([RAPTOR summary tree](#raptor-summary-tree), [Sensemaking strategies](#sensemaking-strategies)) |
| `aws.bedrock.ingestion_effort` | `null` (`default_effort`, `high`) | `low` on a 109-document slice: ingestion cost -19%, answers n.s. on 30 questions ([Ingestion effort](#ingestion-effort)) |
| `search.model_timeout_seconds`, `search.query_timeout_seconds` | 90 s, 180 s | From the query times of the package's real-AWS evaluation runs ([Query deadlines and model timeouts](#query-deadlines-and-model-timeouts)) |
| `search.citations.enabled`, `search.citations.strategies` | `true`; `{global: false, drift: false}` | Against off on 200 MuSiQue questions, two repeats, interleaved: `local` and `mix` answers n.s. (`answer_contains` -0.75 [-2.5, +0.75] adjusted, and 0.0), citation precision 0.75 and 0.82, recall 0.88 and 0.85. On 50 sensemaking questions the answers without citations won comprehensiveness 0.617 [0.540, 0.695] 95% (`global`, Holm p 0.037) and 0.642 [0.573, 0.708] 95% (`drift`, Holm p 0.002) with the differential judge, averaged over both answer orders, and `global` 0.742 (Holm p 0.002) with `run-eval`'s split on 2026-11-08; a "cite where possible" instruction for them won no comprehensiveness back and cost `global` directness ([Citations](#citations)) |
| `search.iterative_search.max_rounds` | 2 | 3 against 2: `answer_contains` +1.5 [-0.5, +3.75] adjusted, n.s., +2.7 s and +$0.0024 a query; 44% of questions still stop at the cap ([Iterative settings](#iterative-settings)) |
| `search.iterative_search.base` | `ppr` | Against `mix` on 70 answerable MuSiQue questions, two repeats, `run-eval` on the shipped code: `answer_contains` +7.9 [+2.1, +15.0], Holm p 0.024, on the questions it was chosen on; no loss on 300 others (-1.0 [-4.0, +2.0]); exact match and token F1 n.s.; -70% cost a query (Holm p 0.0025). The prototype run that set the default gave `answer_contains` +4.3 [-1.4, +10.0] n.s. ([A ppr base](#a-ppr-base)) |
| `search.token_manager.max_context_tokens` | 30000 | 12000 against 30000: `mix` -40% cost a query, `answer_contains` -2.25 [-5.75, +0.75] adjusted, n.s., citation precision -3.4 [-6.0, -1.1] adjusted; `local` -13% cost, n.s. ([Iterative settings](#iterative-settings)) |
| `aws.bedrock.default_effort` | `high` | `medium` against `high`: about 2 s faster and -4% cost a query, `answer_contains` n.s., token F1 -3.6 and -4.4 (their 95% intervals exclude zero; Holm p 0.50 and 0.41, n.s.) ([Iterative settings](#iterative-settings)) |
| `search.hybrid.lexical_weight`, `vector_weight` | 0.5, 0.5 | With the default reranker 0.3 and 0.7 moved no strategy's recall@5 by more than 2.7 points; without one, a lexical weight of 0.1-0.3 raised `naive` +4 to +5 and `ppr` +7 to +8 recall@5 and lowered `local` -3.1 ([Hybrid weights](#hybrid-weights)) |
| `models.embedding.model_id` | `amazon.titan-embed-text-v2:0` | Retrieval only, no reranker, text units indexed in their own language: hybrid search put the right one first for 0.954 of the questions in English and 0.859 (Thai) to 0.949 (Korean) in ten other languages, against 0.962 and 0.924 to 0.967 with Cohere Embed v4. In Thai it ranked worse than keywords alone, -4.0 points [-6.4, -1.7]. Behind the default reranker the two models came out level (Thai) ([Embedding model by language](#embedding-model-by-language)) |
| `providers.rerank.kind` | `bedrock` | Off against on: recall@5 -7.9 (`local`), -25.4 (`mix`), -9.7 (`ppr`), all significant; answers n.s. (`mix` `answer_contains` -2.75 [-6.5, +0.5] adjusted); saves about $0.002 and 0.5 s a query ([Reranking](#reranking)) |
| `evaluation.judge_effort` | `low` | `high` against `low` on the same answers: spans identical in 84-86% (93-95% between two `low` runs), EM -1.0 to -1.75 n.s.; pairwise position consistency 0.82 to 0.86, but 10 of 100 overlap splits failed at their output limit ([Judge effort](#judge-effort)) |

## Answer style

On the 50 sensemaking questions, comprehensive `global` answers against
concise ones:

- **Win rates** on comprehensiveness, diversity and empowerment: 0.98 (Opus
  5.5 judge), 0.99 (Sonnet 5.5) and 0.95-0.99 (GPT-5.5). Directness: 0.02,
  0.00 and 0.39. Position consistency (both orders agreed): 0.97, 0.98 and
  0.84.
- **Cost and length.** +$0.0164 per query; answers grew from about 3.2k to
  7.6k characters.

`drift` with the comprehensive answer won the same way (comprehensiveness
1.00, diversity 0.88-0.95, empowerment 0.98, directness 0.03-0.04; position
consistency 0.92-0.96) for +$0.0169 per query. Its latency is why it stays
concise: see [Query deadlines and model timeouts](#query-deadlines-and-model-timeouts).

Pairwise LLM judges favour the longer answer, so a run on 2026-11-06
re-judged the same saved answers (no answer call) with a judge built to
discount length, an experiment that is not in the package: Haiku 5.5
split each pair into the points both answers make and the points unique to
each, and Opus 5.5 judged the unique points alone, in both orders.

| Strategy | Judged | Orders agreed | Comprehensiveness | Diversity | Empowerment | Directness |
|---|---|---|---|---|---|---|
| `global` | 49 of 50 (one split failed) | 81% | 0.95 [0.89, 0.99] | 0.91 [0.85, 0.97] | 0.89 [0.83, 0.94] | 0.29 [0.19, 0.39] |
| `drift` | 50 | 79% | 0.94 [0.89, 0.98] | 0.87 [0.81, 0.93] | 0.80 [0.70, 0.89] | 0.41 [0.30, 0.52], n.s. |

The comprehensive answers still won the three coverage criteria, so their
lead is not length alone. Their directness cost is smaller than the
standard Opus 5.5 judge's 0.02 (`global`) and 0.04 (`drift`) suggest: 0.29
for `global`, and not significant for `drift`. This is one judge model on
one question set.
`search.answer_prompt_style: {global: concise}` keeps the short answers
([Answer style](./retrieval.md#answer-style)).

## Global evidence cap

`search.global_search.evidence_tokens` caps the report text a global answer
reads beside its ranked key points. On the 50 sensemaking questions:

| Cap | Cost per global query | Quality against no cap | Sources |
|---|---|---|---|
| `null` (no cap) | $0.1016 | — | kept |
| `4000` (default) | $0.0597 (-41%) | No criterion consistently different. Position consistency 0.43-0.57: the judges could not tell the answers apart. Only Opus 5.5's empowerment, 0.41 [0.33, 0.48], left 0.5, and Sonnet 5.5 ([0.34, 0.50]) and GPT-5.5 ([0.37, 0.55]) did not replicate it | kept |
| `0` (key points only) | $0.0514 (-49%) | All criteria n.s. (position consistency 0.44-0.64) | none |

No quality difference was detected, but the run could only see a large
one: on 50 questions a win-rate interval spans about 0.08 either side of
its estimate, so a smaller effect would go unseen, and the questions were written from the level-0 report
summaries, the text the cap truncates. 4000 keeps the sources the
`retrieval` evaluator and the user read.

## Global reduce budget

`search.global_search.max_map_reduce_tokens` caps the ranked key points
of `global`'s map phase that its answer reads. A run in December 2026
(package at commit `87529835`) instrumented the packing on the 50
sensemaking questions of the MuSiQue index of the [Hybrid
weights](#hybrid-weights) run, map calls only: the ranked points totalled
909 to 9,249 tokens (median 4,392.5). The 8,000 budget dropped the
lowest-scored 4 to 18 points of 6 of the 50 queries (at most about 1,300
tokens); MS GraphRAG's 12,000 (`data_max_tokens`) keeps every point of all
50, at no extra answer input in 88% of the queries and at most 1,300
tokens in the rest (about $0.0003 a query on average with Claude Sonnet).
So the default is upstream's 12,000 (maintainer decision, 2026-12-16). The
answers with the dropped points were not compared.

## Text no community report covers

A community report needs a community, and a community at least
`graph.community_detection.min_community_size` connected entities (3 by
default). So a text unit is in no report when its entities are linked to
too few others, when it states no entity, or when its community's report
failed. `global` does not see it; `mix` and `local` search it as any other.
Counted on indexes built with the default settings:

| Documents | Extraction model | Text units in no report |
|---|---|---|
| 1,895 one-paragraph MuSiQue documents | Claude Sonnet 5.5 | 0 of 1,895 |
| 450 Wikipedia documents in Korean, Japanese, Chinese and English | Claude Sonnet 5.5 | 0 of 452 |
| 23 papers, reports and Wikipedia articles in several formats | Claude Sonnet 5.5 | 0 of 136 |
| 24 public passages, the first two sentences of each | Claude Sonnet 5.5 | 0 of 24 |
| The same 24 passages, the first sentence of each | Claude Sonnet 5.5 | 3 of 24 |
| 24 one-line helpdesk tickets (synthetic) | Claude Sonnet 5.5 | 1 of 24 |
| MuSiQue paragraphs, two builds | A 3B local model | 25 of 103 and 6 of 24 (15 of the 31 state no entity, the report of 7 failed) |

The length of the documents decides, not their number: 300 random draws of
1, 2, 3, ... and up to 300 documents from each of the first three indexes
left out 0.3% of their text units on average at most.

The count is reported, and no share of it changes a route: 24% of the draws
of 300 multilingual documents left out some text unit, so with a threshold
one more note would send `auto` elsewhere. `auto` leaves `global` out only
where there is no report at all.

`run-describe` prints the count of your own namespace
([Inspect and export](../guides/inspect.md#what-a-description-holds)).

## The evaluation judge

Opus 5.5 and Sonnet 5.5 answered the same 50 global questions from the same
retrieval (concise answers), and Opus 5.5, Sonnet 5.5 and GPT-5.5 judged
the pairs:

- **Opus-answer win rates** (comprehensiveness / diversity / empowerment /
  directness): GPT-5.5 judge 0.74 / 0.64 / 0.67 / 0.76, Opus 5.5 judge
  0.73 / 0.55 / 0.68 / 0.65, Sonnet 5.5 judge 0.71 / 0.59 / 0.62 / 0.49.
- **Self-preference.** The Sonnet 5.5 judge's directness win rate for the
  Opus answers was 0.27 [0.16, 0.38] lower than the GPT-5.5 judge's, and
  0.16 [0.06, 0.26] lower than the Opus 5.5 judge's; the other criteria
  were n.s. The Opus 5.5 judge also differed from GPT-5.5 on diversity
  (-0.09 [-0.16, -0.03]) and directness (-0.11 [-0.21, -0.02]).
- **Agreement.** On the same pairs the judges agreed on 0.68-0.98 of the
  verdicts, and opposite decided verdicts were rare (0-10 of 74-194).

So the unset judge on Bedrock is Opus 5.5, a model other than the default
answer model. At the list prices above it costs twice Sonnet 5.5 per token,
and only `run-eval`'s LLM judges call it
([Model selection notes](../reference/models.md#model-selection-notes)).

**Answer slots.** The differential judge (`evaluation.pairwise_mode:
differential`) splits a pair into the points both answers make and the
points unique to each. Until 2026-11-08 it split each pair once, with the
baseline as Answer 1, and the split favoured Answer 2. A run on 2026-11-08
(package at commit `d6fc92ce`) judged one configuration against itself on
the 50 sensemaking questions, two repeats: the candidate won
comprehensiveness 0.645 as Answer 2 and 0.48 as Answer 1 (the baseline
0.52); averaged over both slots 0.562 [0.490, 0.635] 95%, n.s. That slot effect (as
Answer 2 minus as Answer 1) was +0.165 on comprehensiveness, and +0.125 to
+0.215 in the citation comparisons below, larger than the slot effects in
the comparisons between strategies there (-0.12 to +0.07). So the comparisons from
2026-11-08 on average both slot orders, as `run-eval` does
([Evaluation](../guides/evaluate.md); results in
[Sensemaking strategies](#sensemaking-strategies) and [Citations](#citations)).
They used the earlier overlap prompt, which kept a shared statement in
Answer 1's wording. A later run on 2026-11-08 (package at commit `0d41461b`)
measured `run-eval`'s split, which keeps the shorter wording, with the same
A/A comparison (`simple` against itself, 50 sensemaking questions, two
repeats, both orders): comprehensiveness 0.545 [0.475, 0.615] 95%, n.s.,
and diversity, empowerment and directness 0.49-0.52, n.s.; the slot effect
on comprehensiveness was +0.240 (0.665 with the baseline as Answer 1, 0.425
as Answer 2). So averaging both orders stays necessary with it.

## Gleaning rounds

Each item stores the time it was written, so one ingestion of the shared
index (3 rounds) separates what extraction and each gleaning round added:

- **Graph recall.** The 522 decomposition answers of the 200 questions
  (bridge and final answers) found as graph entities, by exact entity name:
  83.5% after extraction, 84.5%, 84.7% and 84.9% after rounds 1-3. Gleaning
  adds +1.3 points [+0.4, +2.3], rounds 2-3 +0.4 [0.0, +1.0] (these
  intervals resample the 522 answers as if independent; they come from 200
  questions, so the intervals are somewhat too narrow); every gain is
  a last-hop answer (68.5% to 72.0%), none a bridge answer. A looser name
  match raises every level by about 4 points and leaves the deltas unchanged.
- **Relationships.** On the supporting paragraphs, gleaning adds 3,761
  relationships to extraction's 4,922 (+76%) and corrects 19,936. A bridge
  (the entity linking one hop's paragraph to the next) has an edge in the
  next paragraph for 183 of 298 bridges after extraction, 201 after round 1
  (+6.0 points) and 207 after round 3 (+2.0 from rounds 2-3). Like the
  graph recall above, these counts come from the first index, before its
  138 units without an extraction were repaired
  ([Limits of the evidence](#limits-of-the-evidence)).
- **Ingestion cost.** Gleaning is $173.6 of the $371.64 build (47%);
  rounds 2-3 are about $111 of it, by call count.

The 109-document slice ingested once with `max_rounds: 3` and once with `1`
cannot measure rounds: its two extractions differ before any gleaning (65
against 59 of 82 answers found), because the runs lost different units to
failed extractions and named some entities differently ("Rio Linda,
Sacramento, CA" as one entity). Of the 7 answers only the 3-round run found,
at most one came from gleaning.

**Answers.** A run on 2026-11-06 measured the answers on the repaired
index ([Limits of the evidence](#limits-of-the-evidence)) against a copy
with round 1 alone: everything rounds 2-3 wrote removed by its write time
(52 entities and 1,291 relationships that rounds 2-3 corrected kept their
corrected form, as no earlier version was stored), the communities and
reports unchanged. On the 200 MuSiQue questions, one repeat, round 1 alone
against 3 rounds:

| Strategy | Answers | Query cost |
|---|---|---|
| `local` | `answer_contains` -3.0 points [-6.5, 0.0] (2 wins, 8 losses), borderline; EM -2.0 and token F1 -2.2, n.s. | -$0.0006 a query |
| `mix` | EM +5.0 [+1.0, +9.5] (14 wins, 4 losses); `answer_contains` 0.0 and token F1 +2.1, n.s. | -$0.0032 a query (-6%) |
| `hybrid` | n.s. on every metric | -$0.0032 a query |

So the answers do not favour either setting: `local` lost on one metric at
the edge of significance and `mix` gained on another. 3 rounds stays the
default; a second repeat of `local` would settle its difference. MuSiQue
paragraphs are about 110 tokens; the GraphRAG paper motivates gleaning
with 600-2,400-token chunks, which this index does not test.
`max_rounds: 1` keeps most of the relationship gain at about a third of
the gleaning cost ([Cost levers](../guides/ingest.md#cost-levers)).

## Ingestion effort

`aws.bedrock.ingestion_effort` sets the reasoning effort of the default
tier's ingestion calls without changing the queries'. A run on 2026-11-06
ingested the 109-document slice twice with that day's code, `low` against
`high` (the `default_effort` that `null` inherits), and answered its 30
questions from each, one repeat:

- **Ingestion.** $15.11 to $12.31 at the list prices (-19%), output tokens
  -24%, 419 s to 384 s. The graph had 11% fewer entities and 20% fewer
  relationships, but more of the questions' 82 decomposition answers were
  graph entities by exact name with `low` (64 against 61; 79 each by a
  looser match). No text unit was left without an extraction in either
  run.
- **Answers.** n.s. on `local` and `mix` (30 questions: `answer_contains`
  +3.3 [-6.7, +13.3] and 0.0 [-10.0, +10.0], `low` against `high`).
- **Queries.** Over the smaller graph: -$0.003 and -$0.004 a query, both
  significant; -2.7 s and -1.6 s (`local`, `mix`), from arms run one after
  the other (see *Latency* in [How the measurements were run](#how-the-measurements-were-run)).

So `low` is a cost lever of about a fifth of the ingestion. Thirty
questions cannot show a small quality loss, so the default is unchanged
([Cost levers](../guides/ingest.md#cost-levers)).

## LightRAG chunk picking and MMR diversity

On the 200 MuSiQue questions:

| Change | `mix` | `hybrid` | Latency and cost |
|---|---|---|---|
| `kg_chunk_pick_method: vector` (upstream LightRAG's default) instead of `weight` | `answer_contains` -1.5 points [-4.5, +1.25], EM and F1 n.s. | `answer_contains` -1.25 [-4.5, +2.0], MRR +1.5 [-0.01, +3.2], n.s. | +1.5 s per query, within the run-to-run variation (see *Latency* in [How the measurements were run](#how-the-measurements-were-run)); cost unchanged |
| `diversity_lambda: 0.7` instead of 0.5 | n.s. on every metric | — | +0.57 s |
| `diversity_lambda: 1.0` instead of 0.5 | `answer_contains` -2.25 [-5.25, +0.5] n.s.; MRR +0.9 [+0.05, +2.15], significant but small | — | -$0.0009 per query |

No change was significantly better on the answers, so both defaults stayed
([Search strategies](./retrieval.md#search-strategies--when-to-use-which)).
These runs took each hit's chunks in chunk-id order. `weight` now orders
them as upstream LightRAG does, those more matched hits cite first, then by
chunk id; no run has compared the two orders, on `mix` or `hybrid`.

## Retrieval switches

A later run (2026-11-05) on the same index, models and 200 MuSiQue
questions, two repeats each, compared five retrieval switches against the
defaults. "Supporting paragraphs" is the share of each question's MuSiQue
supporting paragraphs among the text chunks of the answer context, and
latencies are the answer call's alone. Each arm ran on its own, so a
latency below about 2.5 s is within the run-to-run variation (see
*Latency* in [How the measurements were run](#how-the-measurements-were-run)).

| Change | Answers | Retrieval | Latency and cost |
|---|---|---|---|
| `local`: no `entity_frequency_threshold` cut instead of 20 | `answer_contains` -1.5 points [-3.0, 0.0], borderline; EM and F1 n.s. | recall@5 -1.75 [-3.12, -0.50] and supporting paragraphs -2.42 [-3.96, -1.04], both significant | +3.08 s (significant), +370 input tokens |
| LightRAG: no per-side cut of the knowledge-graph chunks before the rerank | n.s. on `mix` and `hybrid` | `hybrid` supporting paragraphs +1.87 [+0.12, +3.71], significant; `mix` n.s. | `hybrid` +0.82 s (significant), +195 input tokens |
| LightRAG: chunks picked from upstream's merged, token-truncated entity and relationship lists | n.s. on `mix` and `hybrid` | n.s. | +0.48 s `hybrid`, +0.32 s `mix` (both significant) |
| Relationships embedded as upstream LightRAG does (source, target and description) instead of the description (`hybrid`, one repeat) | n.s. | n.s. | +0.24 s; a re-embedding of every relationship |
| `search.token_manager.type_budgets.relationship` 0.27 instead of 0.13 | Not measurable: the shares never bound on MuSiQue, so both arms read the same context | — | — |

None was better on the answers, so every default stayed: the frequency cut
for its retrieval, the others because they gained nothing on the answers
(and the re-embedding would cost a pass over every relationship). The context shares need a corpus whose contexts fill their budget to
be measured.

## Local report selection

`search.local_search.report_selection: membership` reads the reports of
the leaf (level-0) communities the traversed entities belong to;
`similarity` (the default) reads the reports most similar to the query
entities. MS GraphRAG local search reads each entity's community at its
`community_level` cut (default 2) instead, so the measurement covers the
leaf variant, not upstream's selection. A later run on the same 200 questions, two repeats
each, measured membership against similarity: exact match -4.0 points
[-7.75, -0.25], token F1 -4.1 [-7.7, -0.6], both significant, for about 0.5%
fewer tokens. Similarity stays the default
([Design §6.1](../design/retrieval-graphrag-lightrag.md#61-graphrag-methodology-adapterssearch_strategies)).

## Local PPR ranking

`search.local_search.text_unit_ranking` orders the text units of `local`'s
expanded entities before the text quota cuts them (DRIFT's follow-ups keep
`support`, `search.drift_search.text_unit_ranking`: these runs measured
`local` alone). `ppr`, the default, ranks them by HippoRAG 2's Personalized PageRank
over the expanded entities, their relationships and the passages they cite,
seeded by local's entities, the question's passage hits and the endpoints of
its relationship hits ([Design §6.4](../design/retrieval-hipporag-raptor.md#64-hipporag-2-personalized-pagerank-ppr-local-ranking));
`support`, the earlier default, by how many expanded entities cite a unit.
A retrieval-only screen first chose the seeding: on the same 200 MuSiQue
questions, one repeat, real models, the ranking as configured by default
against `support` put more supporting passages in the context (+11.0
points [+8.4, +13.8]) and raised recall@5 after the rerank by 4.1 [+1.0,
+7.1]. Fusing the same passage hits into `support`'s order without the
PageRank gained +6.4, so the PageRank adds 4.7 [+2.5, +6.8] beyond the
passage hits; seeding from the entities alone gained only +3.9. The
screen's retrieval took about 0.4 s more a query on the embedded stores
(the PageRank itself about 50 ms); the answer runs below measured the
shipped ranking at +0.10 s.

Two runs on 2026-11-06 (package at commits `e4cd96e5` and `85d7e6ec`)
measured `ppr` against `support` on the same index, models and 200 MuSiQue
questions, one repeat each, the rerank on, both arms reading the same query
extractions:

| Measure | `ppr` against `support` |
|---|---|
| Answers (both runs, averaged per question) | `answer_contains` +3.5 points [+0.5, +6.75] (13 wins, 7 losses); EM +2.25 and token F1 +2.5, both n.s. |
| Retrieval | recall@5 +6.1 [+2.9, +9.4]; supporting paragraphs in the context +13.1 and +12.3 [+9.4, +15.5], last hop in the context +16.5 and +15.5 [+10.0, +21.0] (first and second run) |
| Where it gains | The 95 questions whose `support` context lacked a supporting paragraph: token F1 +12.7 and `answer_contains` +8.4 points, both significant. The 105 whose context held them all: token F1 -4.0 [-8.5, +0.6], n.s. (first run) |
| Latency | Retrieval +0.10 s [+0.05, +0.18] a query, paired one query at a time on the embedded stores (rerank off); the answer's latency n.s. |
| Cost | No model call more, one query embedding more. The runs' -$0.0023 a query is not the ranking's: the `ppr` arm read the query extractions the `support` arm had saved, one model call a query fewer |

`ppr` became the default for its retrieval gain (recall@5 +6.1, supporting
paragraphs in the context +12 to +13 points in each run), with answers no worse.
The answer gain is weak evidence on its own: the `answer_contains` interval
over the two repeats averaged excludes zero (permutation p = 0.048), but
neither repeat alone does (p = 0.12 each), the sign test over its 13 wins
and 7 losses gives p = 0.26, and a Holm correction over the three answer
metrics leaves it at 0.15. Three runs of the `support` configuration
differed from each other by up to 2.5 points of `answer_contains`.
`support` keeps the earlier order:

```yaml
search:
  local_search:
    text_unit_ranking: support
```

Limits. The gain is small and comes from the questions whose `support`
context missed a paragraph; MuSiQue is English multi-hop text, and DRIFT's
follow-ups, which use the same ranking, were not measured. Under 40
concurrent queries in one `run-eval` process the retrieval step took 1.1 to
1.7 s more instead of 0.10 s: the extra searches' Python work waited behind
the other queries' for the interpreter lock, and numpy started a BLAS
thread per core for every kNN product. This release cut that shared work
(*Changed* in the CHANGELOG): on the same index with the model calls faked,
40 concurrent queries on a host loaded by other work, the mean retrieval
time of `support` fell from 19-20 s to 9-10 s and of `ppr` from 23-25 s to
11 s, but `ppr` still adds 1.6 to 2.2 s there, the Python work of its two
extra searches queued behind the other queries'. A deployment serving many
concurrent queries from one process should measure its own latency. Without the
relationship vector index (`indexing.opensearch.build_relationship_vector_index:
false`) the PageRank is seeded by the entities and passages alone, which was
not measured.

## The ppr strategy

The `ppr` strategy answers from HippoRAG 2's PageRank alone: no query
extraction, one model call (the answer). The first run above (2026-11-06,
`e4cd96e5`) measured it on the same 200 questions, one repeat, against
`local` and against a `mix` run on the same index. Its `local` baseline
ranked text units by `support`, the default then: the same day `local`
gained the PPR ranking (`text_unit_ranking: ppr`, [Local PPR
ranking](#local-ppr-ranking)), worth +12 to +13 points of supporting
paragraphs to it, so the `local` row below is not today's `local`:

| Against | Answers | Retrieval | Latency and cost |
|---|---|---|---|
| `local` with `text_unit_ranking: support` | `answer_contains` -2.0 [-7.5, +3.5], token F1 -2.1 [-7.0, +3.4], EM -3.5: all n.s. | supporting paragraphs in the context +10.3 [+6.6, +14.1], recall@5 +4.4 [+0.7, +8.2] | p50 10.8 s to 5.1 s; $0.0391 to $0.0164 a query (2.4x cheaper) |
| `mix` | `answer_contains` -2.0 [-7.5, +3.0], token F1 -2.9 [-7.1, +1.4]: n.s.; 4-hop questions token F1 -15.7 [-28.5, -5.2] (a subgroup, exploratory: not corrected for the subgroups read) | supporting paragraphs +5.9 [+3.2, +8.6] | p50 6.8 s to 5.1 s; $0.0553 to $0.0164 (3.4x cheaper) |

**Against today's `local`.** Two interleaved `run-eval` invocations on
2026-12-04 (package at `651bd67e`, the default models, embedded stores)
compared `ppr` with `local` at its default PPR ranking on a smaller MuSiQue
index: 1,895 paragraphs, its 70 answerable questions (both halves), all
among the 200 the settings of `local` were chosen on, two repeats and then
four, pooled to six per question
(`run-eval --from-results --pool-runs`; each repeat answered afresh):

| Measure | `ppr` against `local` (n = 70, 6 repeats) |
|---|---|
| Answers | `answer_contains` -6.7 [-13.1, -0.5], Holm p 0.054 (primary: its interval excludes zero, the sign-flip test does not reach 0.05); EM -3.1 [-12.6, +5.7] adjusted and token F1 -3.2 [-12.5, +5.6] adjusted, n.s. The four-repeat run alone: -6.8 [-13.6, -0.4], Holm p 0.075 |
| Retrieval | none significantly lower after the Holm correction: supporting paragraphs in the context -5.3 [-9.3, -1.5] 95%, Holm p 0.09 placed in the secondary family (unadjusted sign-flip p 0.010: a scratch-script measure, not a `run-eval` one); recall@5 -3.0 [-7.4, 0.0] adjusted, Holm p 0.19. Citations: citation recall -5.8 [-11.5, -0.8] adjusted, Holm p 0.025 (0.028 with the supporting paragraphs in the family), an answer-side measure: its answers cite fewer reference files. The secondary family and its adjusted intervals are the 9 tests `run-eval --from-results --pool-runs` makes of these records today: since 2026-12-16 (package at commit `8dc5f4b5`) it tests the diagnostics in no family, while the runs' own record of 2026-12-04 counted `attributable_fraction` in it (10 tests: recall@5 0.21, citation recall 0.028, or 0.030 and supporting paragraphs 0.10 with them, EM [-12.9, +6.0], token F1 [-12.9, +6.1]) |
| Latency and cost (the four-repeat run: no query extraction was cached) | mean 4.4 s against 5.9 s, p50 4.2 s against 5.4 s; $0.0159 against $0.0329 a query (2.1x cheaper) |

The 2026-11-07 baselines on the 200 questions ([Noise floor and
baselines](#noise-floor-and-baselines)), measured against the PPR-ranked
`local`, point the same way, without a paired interval of the
pair: `answer_contains` 0.745 against 0.808, recall@5 0.722 against 0.741.

**On a larger sample, on AWS.** One `run-eval` invocation on 2026-12-06 (package
at `f8a0868e0`) answered the test half of a larger MuSiQue sample
(`prepare-benchmark musique --limit 400 --unanswerable 100`: 7,523
paragraphs; 205 answerable and 54 unanswerable test questions; 102 of the
205 are among the 200, 103 are new) on the
project's CDK dev stack (Neptune and OpenSearch Service, us-west-2, the
Bedrock guardrail on), the default models, the rerank on, two repeats,
the strategies interleaved (`run-eval --split test --search-strategy
ppr,local --repeats 2 --arm support=<text_unit_ranking: support>`,
2,072 answers). One condition differs from the defaults: the index was
built with `processing.gleaning.enabled: false` (the build's cost cap), so
both strategies read a graph with no gleaning round. Means over the 205
answerable questions, each question's two repeats averaged, paired
bootstrap intervals (95%) as the run's comparison record holds them (2,000
resamples by question); the record compares each arm with its own
baseline, so the column against `local` with `support` is recomputed from
the same per-question results (2,000 resamples, outside `run-eval`):

| Measure | `ppr` against `local` | `ppr` against `local` with `text_unit_ranking: support` |
|---|---|---|
| `answer_contains` | -2.7 [-7.3, +1.7], Holm p 0.32 (0.585 against 0.612) | +7.3 [+1.7, +12.9] (against 0.512) |
| EM | -1.2 [-5.6, +3.2] | +3.4 [-2.2, +8.3] |
| recall@5 | -1.1 [-3.6, +1.3] (0.694 against 0.706) | +8.4 [+4.2, +12.5] (against 0.611) |
| Latency and cost | p50 3.2 s against 6.4 s, one query at a time (32 tune-half questions); $0.015 against $0.032 an answer | |

`local` with `support` lost 10.0 points of `answer_contains` to today's
`local` [-14.6, -5.6] (Holm p 0.001); a copy of
`ppr` with `support` (which `ppr` does not read) moved it by +1.0 [-0.7,
+2.9], the run's noise. The test questions share MuSiQue sub-questions
(85 of the 205 are in groups of linked questions); resampling those groups
instead of the questions moves each interval bound by at most 0.3 points
([Benchmarks: Tune and test halves](../guides/benchmarks.md#tune-and-test-halves)).
On the 103 new questions alone, `local` against `support`: `answer_contains`
+12.1 [+5.3, +18.9], recall@5 +8.2 [+2.8, +13.5]; `ppr` against `local`:
-3.4 [-10.2, +3.4] and -2.0 [-5.2, +1.0].
At three times the smaller index's questions, the answers and the
retrieval of `ppr` and today's `local` differ by no more than about 7
points either way and every interval spans zero; `ppr`'s gain is against
the earlier `support` ranking only.

So `ppr` is the cheap, fast option: about half the cost of `local` and
half its median latency (one model call fewer), with answers and retrieval
no different from `local`'s within about 7 points at n = 205 (gleaning
off; the 70-question run above read about 7 points lower, short of
significance); weaker on the longest chains than `mix`. `auto` does not route
to it by default: select it explicitly, or add it to
`search.auto_routable_strategies`, which loads with a WARNING citing these
numbers. A variant closer to HippoRAG 2's
release (rerank off, passage-seed weight 0) scored EM +5.5 and token F1
+5.9 against the default `ppr` with `answer_contains` and the supporting
paragraphs unchanged and MRR -9.2, which reads as answer phrasing rather
than retrieval. It changed two settings at once, so it cannot say which one
moved the scores; it needs a repeat, one setting at a time, before any
default changes.

**The passage hits as a fusion bucket.** The 20 passage hits seed the
PageRank and are then fused with its order a second time
(`ppr_seed_text_units`); HippoRAG 2 ranks by the PageRank alone. Measured on
2026-12-29 (package at `11b89c159`, retrieval only, Titan vectors, the texts
an answer reads by file, 95% paired bootstrap), the PageRank's order alone
against both buckets:

| Questions | Reranker | first text | first 5 | all 20 |
|---|---|---|---|---|
| 70 multi-hop, among the 200 the defaults were chosen on | off | +0.5 [-2.9, +3.8] | +14.6 [+8.3, +21.0] | +2.1 [+0.4, +4.6] |
| 30 other multi-hop | off | -2.8 [-8.9, +3.1] | +4.2 [-2.5, +11.1] | +2.5 [-1.7, +6.7] |
| 686 single-hop (86 English; 600 Korean, Japanese and Chinese, searched as written) | off | -15.9 [-18.7, -13.3] | -0.4 [-1.0, 0.0] | 0.0 |
| the 70 multi-hop | on | | | +3.9 [+1.7, +6.5] |
| the 30 other multi-hop | on | 0.0 | -0.8 [-2.5, 0.0] | +5.6 [+1.9, +10.0] |
| the 686 single-hop | on | 0.0 | 0.0 | 0.0 |

(The row of the 70 with the reranker replays the order of kept runs, which
fixes its last column only.) So the bucket costs multi-hop questions
supporting passages and holds the first place of single-hop ones when nothing
reranks them. It stays, as each form tried loses somewhere. Putting the best passage
hit before the PageRank's order kept the first place (+5.4 [+3.4, +7.4] against
both buckets on the 686) and lost 3 of the 686 from the first 5, more than the
rule set before the run allowed. No answer was measured. On a multi-hop corpus
without a reranker, `search.fusion.fusion_weights: {ppr_seed_text_units: 0}`
gives the PageRank's order; with one it changes nothing, as the reranker
orders the same candidates.

**Fact search.** `search.ppr_search.fact_search_type` (`vector`, HippoRAG 2's
dense query-to-fact similarity) searches the facts that seed the PageRank
by kNN alone. Retrieval only on the shipped code (2026-12-17, `ppr`, the 70
answerable questions of the MuSiQue index of 1,895 paragraphs, recall@5 by
file), against `vector`: `hybrid` -0.7 [-2.9, +1.0], `lexical` +0.1 [-2.3,
+2.3], `vector` again 0.0 [0.0, 0.0]. The single-signal fact search costs
nothing measurable here; the passages that seed the walk beside the facts
are searched hybrid, as every strategy's. The rerank hides a difference: in
the PageRank's own order, before the fusion, `hybrid` is worse, -6.9 [-11.8,
-2.6].

**Limits of the walk.** HippoRAG 2 has none of these. On the same questions,
with no model call, the recall@5 of that order (0.745) moved by at most 2.0
points, never significantly, with `passage_seed_top_k` 10 or 50, `max_hops`
1 or 3, `max_neighbourhood_entities` or `max_edges_per_vertex` 1,000, or
without `entity_frequency_threshold`.

## Iterative follow-up rounds

`iterative` (§6.3 of the [Design Doc](../design/retrieval-graphrag-lightrag.md#63-iterative-bridge-follow-up-iterative_searchpy-opt-in))
reruns its base strategy for the bridge entities a fast-model controller
says the answer still depends on. A run on 2026-11-06 (package at commit
`d0615b8f`) measured it on the same 200 MuSiQue questions, embedded stores
and default models (the controller on the fast tier), one repeat, every arm
paired with its base on the same questions. "Last hop in the context" is the share of questions whose
last-hop supporting paragraph reached the answer context.

| Arm against its base | Answers | Retrieval | Latency and cost |
|---|---|---|---|
| `iterative` over `mix` (then the default base, controller loop) against `mix` | `answer_contains` +12.5 points [+7.5, +18.0] (27 wins, 2 losses), token F1 +5.2 [+0.2, +10.1], EM +4.0 [-0.5, +8.5] n.s. | recall@5 +13.9 points, supporting paragraphs in the context +13.3, last hop in the context +21.5 (43 wins, 0 losses) | p50 6.8 s to 16.1 s, p95 11.1 s to 27.4 s; $0.0553 to $0.0571 a query (+$0.002) |
| `iterative` over `local` against `local` | `answer_contains` +10.0 [+5.5, +15.0], token F1 +5.7 [+0.4, +10.7], EM +7.5 [+2.0, +13.5] | recall@5 +14.0, last hop in the context +23.0 | p95 13.5 s to 32.1 s; $0.0392 to $0.0400 a query |
| A KAG-style decomposition (removed) over `mix` against the controller loop | token F1 -0.6 n.s., `answer_contains` -2.5 n.s. | recall@5 +2.7 n.s. | +$0.0009 a query, latency the same |

The gain comes from the questions whose base context lacked a supporting
paragraph (89 of 200: token F1 +13.6, `answer_contains` +29.2); where the
base context already held every one, the follow-up did not hurt (token F1
-1.5, n.s.). The controller stopped after round 0 on 57 questions, after
one follow-up round on 48 and after two on 95, at 2.19 controller calls a
question; the answers were no longer.

That run's +$0.002 a query is not today's cost: in the
[baselines of 2026-11-07](#noise-floor-and-baselines) `iterative` over
`mix` cost $0.0653 a query against `mix`'s $0.0554, +$0.0099 (+18%), and
read 82.7k input tokens against 25.2k. Plan with the later figure.

So `auto` may route to `iterative` (`search.auto_routable_strategies`),
whose router entry keeps it to questions that chain facts through an
entity they do not name, but no strategy defaults to it: it adds about 10 s to
the median query. The decomposition arm cost more for no gain over the
loop, so it was removed.

This run did not measure whether the router leaves single-hop and
sensemaking questions to the other strategies (the second run below did).
In 62 of its 238 controller rounds over `mix` the verdict named no new
bridge entity and mix reran without keywords; such a round now runs only
its text searches (Design §6.3), which this run predates.

A second run on 2026-11-06 (package at commit `85d7e6ec`, with that fix)
repeated the comparison and measured the routing:

- **`iterative` over `mix` against `mix`**, one repeat: `answer_contains`
  +13.0 points [+8.0, +18.0] (28 wins, 2 losses), token F1 +3.7 [-1.5, +9.1]
  and EM +2.5, both n.s.; recall@5 +14.4, last hop in the context +21.5 (43
  wins, 0 losses). p50 8.0 s to 15.3 s, p95 12.6 s to 26.3 s; +$0.0016 a
  query. No round reran `mix` without keywords; the controller stopped after round
  0 on 61 questions, after one follow-up round on 44 and after two on 95.
- **`auto` on the 200 MuSiQue questions** (two routing passes, `iterative`
  over `mix`, the base then): 191 and 193
  routed to `iterative`, the rest to `local`. Each question answered by the
  strategy it was routed to, against `mix`: `answer_contains` +12.0 [+7.0,
  +17.0]. The router added
  1.35 s at the median and $0.0005 a query; the entity extraction it starts
  alongside is not read on a route to `iterative` over `mix`, about $0.003
  a query.
- **Misroutes.** Of 150 routing decisions on the page's 50 sensemaking
  questions (the set written from the 3,318-paragraph index's level-0
  reports; Claude Haiku 5.5, the router prompt of that commit, three
  passes) none went to `iterative` (45 to 48 of 50 to `global`, the rest
  to `mix`). On 100 single-hop questions (the first sub-question of
  100 of the MuSiQue questions, one supporting paragraph each) 2 and 4 of
  100 went to `iterative`, all answered correctly, and `auto` matched `mix`:
  `answer_contains` 0.99 against 0.99.

That set and its routing records are no longer kept, so the 45 to 48 cannot
be re-derived. A second sensemaking set routes otherwise: 50 questions
written the same way (5 personas x 5 tasks x 2, by Opus 5.5) from the
level-0 reports of the MuSiQue index of 1,895 paragraphs, routed on
2026-12-18 by the router call alone (Claude Haiku 5.5, the default
candidates, the router prompt of commit `aeeb1a3c`, three passes of each
`iterative` entry below), went 14 to 16 of 50 to `global`, 33 to 35 to `mix`
and the rest to `local`. With the router prompt of the 2026-11-06 run (commit
`85d7e6ec`; its output section and question template were rewritten since)
18 or 19 of them went to `global`, so the question set, not the prompt
template, made most of the difference. Its questions are thematic but name
many items, which the guide entry of `mix` ("questions that mix a concept
with a few named items") also describes, while `global`'s names themes and
overviews only. A wider `global` entry took these questions over and was
taken back, because `mix` answers them better
([below](#a-wider-global-entry-tried-and-taken-back)). So `iterative` stays
routable, and the share of sensemaking questions `auto` sends to `global`
depends on the question set: route a sample of your own questions with
`run-eval --search-strategy auto` before relying on it, and ask overview
questions with `--search-strategy global` when they must read the community
reports. Both 2026-11 runs routed with the router answering the strategy
name alone, as it does. A JSON answer (`{"strategy": ...}`, the same candidates
and guide entries; the router still reads one) was measured on 2026-11-08
(Claude Haiku 5.5, the router call alone, two passes): it agreed with the
name answer on 194 and 195 of the 200 MuSiQue routes and 46 and 47 of the 50
sensemaking ones (the name answer agreed with itself on 197 and 50), every
answer was readable either way, but it wrote 2.9 times the output tokens
(59.9k against 20.7k over 500 calls) and took 1.59 s at the median against
1.12 s, so the router answers the name; its `max_tokens`
(`search.output_ceilings.strategy_selection`) is 1,024, plus the thinking
budget on a reasoning model (a local model that may reason, which takes no
thinking budget, keeps `providers.llm.max_output_tokens`).

These runs read `iterative`'s entry as "a local or mix search". The entry
now names the configured base and that base's own method line (`ppr` by
default). The router call alone was re-run on 2026-12-18 (Claude Haiku 5.5,
the default candidates, three passes of each entry, interleaved): on the
100 MuSiQue questions of the M index 97, 97 and 97 went to `iterative` with
the old entry and 95, 97 and 95 with the new one, the rest to `local`, about
as far apart as two passes of one entry (the same pass agreed on 96 to 98
questions; two passes of one entry on 96 to 100). On 59 single-hop
questions (the first sub-question of those with an answerable one) 0, 1
and 1 went to `iterative` before and none after; on the 50 sensemaking
questions of the same index none went to `iterative` either way (14 to 16
to `global` and 33 to 35 to `mix` with either entry, above). The majority route changed
on 9 of the 209 questions, 4 of them with a gold answer, and those 4 scored
the same `answer_contains` (3 of 4) under the route of either entry. So the
entry describes the default base without moving the routing.

Multi-hop questions of other data sets reach `iterative` less often: 0.75
[0.66, 0.82] of 100 HotpotQA bridge questions and 0.84 [0.79, 0.89] of 100
2WikiMultihopQA compositional ones, nearly all the others going to `local`
(2026-12-29, the shipped entry, the router call alone, three passes).

To keep `auto` off it, list the strategies without
`iterative`:

```yaml
search:
  auto_routable_strategies: [local, mix, global]
```

### A wider global entry, tried and taken back

`global`'s router entry claims "Trend analysis, domain overviews,
comprehensive theme exploration". On 2026-12-20 it was widened to claim
themes, patterns, trends and comparisons that run through many documents,
also when the question lists several of the items it surveys as examples.
The routes moved as intended, but the `global` answers they led to lose to
`mix`'s in the same answer style and cite no document. So the entry was
taken back on 2026-12-28, before a release. The routes alone do not show
that: before you widen it again, compare the answers of the questions it
moves, with both strategies in the same style.

**The routes.** The router call alone, run on 2026-12-20 on the M index's
sets above (Claude Haiku 5.5, the default candidates and `ppr` base, the
router prompt of commit `96034f6e`, three passes of each entry, interleaved
per question; 0 errors, every answer read):

| Set | `global`, narrow entry | `global`, wider entry | Other routes, wider entry |
|---|---|---|---|
| 50 sensemaking | 14, 12, 16 of 50 | 44, 42, 44 of 50 | the rest `mix` |
| 100 multi-hop | 0, 0, 0 | 0, 0, 0 | `iterative` 96, 95, 95 (narrow 94, 94, 97), the rest `local` |
| 59 single-hop | 0, 0, 0 | 0, 0, 0 | `local` 56, 54, 56 (narrow 54, 52, 55), `mix` 2 to 4 (narrow 4 to 7), `iterative` 1, 1, 0 |

A wording that also said "not for a single fact or a chain of facts about a
named entity" moved multi-hop questions from `iterative` to `local` (91, 89,
92 against 95, 94, 97 in the same run). Of 88 thematic questions that a
model wrote from the source text of four corpora, not from the community
reports, 40 went to `global` with the narrow entry and 79 with the wider one
(means of three passes); the routes of 88 look-up questions of the same
corpora did not change significantly.

**The answers.** 78 questions changed their majority route to `global`. 68
of them, 67 of which `mix` had answered, were answered both ways on
2026-12-28 (one repeat, the default models): 39 on the MuSiQue index of
1,895 paragraphs, 9 on public documents in several formats, 13 on Korean,
Japanese, Chinese and English Wikipedia articles, 7 on long English
Wikipedia articles. Win rate of `global` on which answer is better overall
(0.5 is a tie; both orders, citation markers removed, 95% intervals over
the questions):

| Judge | against `mix` in the same comprehensive style | against `mix` as shipped (concise) |
|---|---|---|
| Opus 5.5, told that length is no merit | 0.12 [0.05, 0.19] | 0.27 [0.18, 0.36] |
| GPT-6.2 Sol, told the same | 0.16 [0.09, 0.25] | 0.27 [0.18, 0.37] |
| GPT-6.2 Sol, the GraphRAG paper's criteria | 0.18 [0.10, 0.28] | 0.34 [0.24, 0.45] |
| Grok 4.7, the paper's criteria | 0.24 [0.15, 0.33] | 0.52 [0.40, 0.62] |
| Grok 4.7, told that length is no merit | not run | 0.37 [0.27, 0.47] |
| DeepSeek V3.2, the paper's criteria | 0.38 [0.30, 0.46] | 0.75 [0.66, 0.84] |
| DeepSeek V3.2, told that length is no merit | not run | 0.61 [0.52, 0.71] |

- **In the same style all four judges prefer `mix`**, at about the same
  length (`global` 1.1 times as long). By corpus the one tie is DeepSeek
  V3.2's on MuSiQue, 0.55 [0.46, 0.64]; on the other three corpora Opus 5.5
  and GPT-6.2 Sol preferred `mix` in every verdict.
- **Against the concise default the judge decides.** `global` answers in the
  comprehensive style, 2.2 times as long, and the judges differ in what that
  is worth to them. The first support for the wider entry was such a
  comparison: on 16 of these questions (2026-12-19, the differential judge)
  concise `mix` won against `global` only 0.09 on comprehensiveness and 0.08
  on diversity. That is the style: concise `global` wins 0.05 and 0.09
  against its own comprehensive answer ([Answer style](#answer-style)).
- **Without any judge:** all 68 `mix` answers cite their documents and no
  `global` answer does ([Citations](#citations)); the median answer took
  21.5 s with `global` and 9.9 s with `mix`, for $0.050 and $0.069 a query.
- **The narrow entry already tells the two kinds of question apart.** On 33
  thematic questions that go to `global` under either entry its answer and
  concise `mix`'s are level (0.50 [0.35, 0.65], GPT-6.2 Sol).
- **Repairs of `global` did not turn it** (GPT-6.2 Sol). With the map points
  left out that only say what one batch of reports lacks it won 0.24 [0.13,
  0.35] against concise `mix` (49 questions). With every report mapped as
  well, instead of 99 at most, it won 0.46 [0.33, 0.60], and 0.33 [0.21,
  0.45] against `mix` in the same style (42 questions); on the MuSiQue index
  that took 66 s at the median and $0.33 a question.

For fuller answers to thematic questions give `mix` the comprehensive style
(`search.answer_prompt_style: {mix: comprehensive}`): over the concise `mix`
it was preferred 0.68 [0.59, 0.78] of the time (GPT-6.2 Sol, the same 68
questions), with its citations, for $0.010 and 7.8 s more a query. It is not
the default: it loses directness (0.06 [0.02, 0.11]), and it holds for every
question `mix` answers, narrow ones too, which this run did not compare.

Limits: LLM judges, and one repeat (a second run of `global` on 49 of the
questions won 0.20 [0.11, 0.31] against concise `mix`, GPT-6.2 Sol). More
than half of the questions are from one corpus, and four corpora are too few
to speak for corpora in general. 29 of the 68 questions were written from
the report summaries that `global` reads, which favours it: it won 0.47 on
those against 0.12 on the other 39 (Opus 5.5 and GPT-6.2 Sol, against
concise `mix`).

### A ppr base

`search.iterative_search.base: ppr` (the default since 2026-12-16; `mix` before) runs
HippoRAG 2's PageRank as round 0 and reruns it in each follow-up round with
the controller's bridge entities added to its entity seeds. A run in
December 2026 (a prototype of this base at commit `87529835`) measured it on
the MuSiQue index of 1,895 paragraphs built with all four methodologies,
on its 70 answerable questions (32 tune, 38 test), two independent repeats
pooled per question, Claude Sonnet 5.5 answers and Cohere Rerank 3.5,
bootstrap 95% intervals of a scratch script (no Holm family):

| Metric | `iterative` over `mix` | `iterative` over `ppr` | Difference [95%] |
|---|---|---|---|
| `answer_contains` | 0.786 | 0.829 | +4.3 [-1.4, +10.0] (tune +0.0, test +7.9) |
| Exact match | 0.457 | 0.536 | +7.9 [+2.1, +15.0] (descriptive) |
| Token F1 | 0.599 | 0.635 | +3.7 [-2.0, +9.5] (descriptive) |
| Cost a query | $0.0694 | $0.0210 | -70% |
| Input tokens a query | 87-89k | 19-20k | -67k |
| Latency p50 | 18.8-19.2 s | 16.3-19.6 s | -2.7 to +1.5 s, run to run |

The noise floor: a repeat against itself moved `answer_contains` -2.9
[-11.4, +5.7] over `mix` and +0.0 [-7.1, +7.1] over `ppr`. Against plain
`ppr` the loop added +11.4 [+2.1, +21.4] `answer_contains` for $0.005 a
query. Without the bridge entities in the follow-up seeds (one repeat),
`answer_contains` moved -4.3 [-12.9, +4.3], n.s.; the seeds stay, as the
loop's contract is to follow its bridge entities. So a `ppr` base answered
at least as well as a `mix` one at 30% of its cost on this index; it needs a
namespace that holds `hipporag` (a query on one that does not is refused
before any model call; `hipporag` requires exactly the artifacts `lightrag`
does, so a namespace that serves `iterative` over `mix` serves it over
`ppr` too). On these numbers `ppr` became the default base (maintainer
decision, 2026-12-16), on the pooled 70 questions (the tune half alone gave
`answer_contains` +0.0 [-4.7, +4.7]).

`run-eval`'s own paired comparison over the four records of that run
(`--from-results --pool-runs`, twice, identical) reads them as: `answer_contains`
+4.3 [-1.4, +10.7], Holm p 0.232; exact match +7.9 [+1.4, +14.3], Holm p
0.241; token F1 +3.7, Holm p 0.924: no difference is significant by this
page's rule. A repeat on the shipped code (2026-12-17, the same 70
questions, two repeats interleaved, `iterative` with its default `ppr` base
against `iterative` with `base: mix`, `run-eval`'s paired comparison):

| Metric | over `mix` | over `ppr` | Difference [95%], Holm p |
|---|---|---|---|
| `answer_contains` (primary) | 0.743 | 0.821 | +7.9 [+2.1, +15.0], 0.024 (tune +7.8 [+1.6, +15.6], test +7.9 [-1.3, +17.1]) |
| Exact match | 0.500 | 0.536 | +3.6 [-3.6, +10.7], 1 |
| Token F1 | 0.601 | 0.655 | +5.4 [-1.7, +12.3], 1 |
| Cost a query | $0.0694 | $0.0212 | -70%, 0.0025 |
| Latency p50 | 18.7 s | 15.4 s | -2.3 s mean, 0.0025 |

The shipped base answered as the prototype did (0.821 against its 0.829).
A run between the two (2026-12-16) gave `answer_contains` +4.3 [-1.4,
+10.0], and the three pooled +5.5 [+1.4, +10.0]. The default rests on 30% of
the cost with no loss found; the `answer_contains` gain is measured only on
the questions it was chosen on. Exact match and token F1 are descriptive
here, as everywhere on this page since 2026-12-16. On 300 ko/ja/zh questions (150 in the index's own
languages, 150 English questions on them; one repeat) the same pair moved
`answer_contains` -1.0 [-4.0, +2.0], Holm p 0.65, at -59% cost: no
regression found (the run detects 4.3 points).

## RAPTOR summary tree

`tree` searches the text units and every level of a summary tree (§6.5 of
the [Design Doc](../design/retrieval-hipporag-raptor.md#65-raptor-summary-tree-raptor-tree-opt-in)).
A run on 2026-11-07 (package at commit `1c80d7da`) built the tree on a copy
of the repaired index with `run-ingestion --enabled-stages summary_tree`
and `models.roles.summary_tree: fast`: 603 summaries in 4 levels over the
3,318 text units, 603 Haiku 5.5 calls (1.08M input and 0.23M output
tokens), $0.22 at the list prices, in 116 s. Every summary ends a
sentence; 421 of them (70%) were longer than `max_summary_tokens` and cut
at a sentence end, which is why later packages ask for less (§6.5).

The copy held the default `[graphrag, lightrag]` index beside the tree, so
`tree` ran with its graph signal (`search.tree_search.graph_signal: auto`
fuses the summaries and passages citing the entities the raw query finds
where the namespace holds the entities index). The numbers below measure
that configuration, not a `[raptor]`-only namespace, whose `tree` has no
graph signal. On 100 of the 200 MuSiQue questions, one repeat, paired on
the same questions:

| Arm against `naive` | Answers | Retrieval | Latency and cost |
|---|---|---|---|
| `tree` | `answer_contains` +8.0 points [+3.0, +14.0] (0.62 to 0.70), EM +9.0 [+2.0, +16.0], token F1 +7.5 [+1.1, +14.1]: each significant on its own (95% intervals, not adjusted for the several metrics read) | recall@5 -0.6 [-3.2, +2.0], n.s.; MRR -1.9 [-4.0, -0.3]: the passages come first, and the 5.2 summaries a context gains follow them | +1.2 s [+0.9, +1.4] (4.1 s to 5.3 s); +$0.0060 a query ($0.0182 to $0.0243), the summaries' 2,922 input tokens |
| `mix` | `answer_contains` +19.0 [+11.0, +27.0], EM +15.0 [+8.0, +23.0] | recall@5 +2.5, n.s. | +4.3 s; +$0.0407 a query |
| `local` | `answer_contains` +18.0 [+7.0, +29.0], EM +10.0 [+1.0, +19.0] | recall@5 +2.0, n.s. | +5.0 s; +$0.0266 a query |

The `mix` and `local` rows are from the run of 2026-11-06 (package at
`1d11766b`) on the same questions and index. That run measured an earlier
tree (summaries cut mid-sentence, summary nodes ranked above the passages):
`tree` against `naive` was `answer_contains` +4.0 [-1.0, +10.0], n.s.,
with recall@5 -8.7 [-13.6, -3.8] and +5.5 s. The RAPTOR changes of
2026-11-06 (summaries kept to whole sentences, the passages ranked before the
summaries' lineage) came between the two runs; with them the gain is
significant and the retrieval loss is gone.

So on multi-hop questions over short paragraphs the tree is cheap to build
and adds about 8 points of `answer_contains` over `naive` for $0.006 and
1.2 s a query, still well below the graph strategies. It stays opt-in and
`auto` does not route to `tree` by default (adding it to
`search.auto_routable_strategies` loads with a WARNING citing this): this
is one repeat on one corpus, and the graph strategies win there by more
than twice as much. Not measured: a
`[raptor]`-only namespace (no graph signal), `graph_signal: off`, long
documents, `scope: document` and `algorithm: gmm`; sensemaking questions
are in [Sensemaking strategies](#sensemaking-strategies).

## Sensemaking strategies

A run on 2026-11-08 (package at commit `d6fc92ce`) answered the 50
sensemaking questions with every strategy against `global`, two repeats,
on the index of the [Citations](#citations) run with a summary tree built
beside it ($0.20). Every strategy used the comprehensive answer
(`search.answer_prompt_style`), citations kept their defaults (off for
`global` and `drift`, on for the others), and the differential pairwise
judge (`judge_effort: low`) averaged both answer slots
([The evaluation judge](#the-evaluation-judge)). Win rates against
`global`, with the Holm p over the 28 tests (seven comparisons, four
criteria) where it is below 0.05; each estimate's 95% interval spans about
0.1 either side:

| Strategy | Comprehensiveness | Diversity | Empowerment | Directness | Cost a query | p50 / p95 |
|---|---|---|---|---|---|---|
| `drift` | 0.655, n.s. (Holm p 0.078) | 0.472 | 0.746 (Holm p 0.001) | 0.829 (0.001) | $0.132 | 53 / 63 s |
| `tree` | 0.627 | 0.569 | 0.706 (0.002) | 0.746 (0.001) | $0.049 | 20 / 27 s |
| `mix` | 0.576 | 0.569 | 0.674 (0.029) | 0.757 (0.001) | $0.095 | 27 / 35 s |
| `local` | 0.542 | 0.568 | 0.675 (0.029) | 0.710 (0.002) | $0.066 | 25 / 33 s |
| `naive` | 0.445 | 0.473 | 0.625 | 0.652 (0.0495) | $0.038 | 18 / 25 s |
| `global` (the reference) | — | — | — | — | $0.071 | 29 / 40 s |

`drift` against `local` won comprehensiveness 0.792 (Holm p 0.001),
empowerment 0.657 (0.030) and directness 0.636 (0.030), with diversity
0.482, n.s.

- **No strategy beat `global` on comprehensiveness or diversity**, and
  `drift`, `tree`, `mix` and `local` won empowerment and directness.
- **`drift` answered best**, ahead of `local` on three criteria, at about
  twice `global`'s cost and median latency.
- **`mix` matched `global` without community reports.** A `[lightrag]`
  namespace builds no communities or reports
  ([methodology profiles](./overview.md#methodology-profiles)); on this
  index regenerating the community reports alone cost $95.6 (2026-11-08,
  [Citations](#citations)), against $371.64 for the whole build.
- **`simple`** is not in the table. On this corpus and 200 MuSiQue
  questions it lost to `naive` (`answer_contains` 0.528 against 0.605,
  2026-11-08): one search over every index kept `top_k` ×
  `retrieval_multiplier` hits in all, about two or three per index, before
  fusion and the reranker saw them. That is fixed (each index keeps that
  many, the union is fused and reranked, and the summary tree is read); the
  fixed strategy has not been measured
  ([decision 0001](../decisions/0001-simple-strategy-kept.md)).

No default changed. Limits: one corpus of short Wikipedia paragraphs, one
judge (Opus 5.5), and questions written from the level-0 report summaries
that `global` reads. The challengers cited and `global` and `drift` did
not, which costs comprehensiveness ([Citations](#citations)); and the
defaults answer concisely with every strategy but `global`.

## Query deadlines and model timeouts

**Why 90 s and 180 s.** In the package's real-AWS evaluation runs (5,846
queries) the p99 query took 47 s and the slowest 61 s, in all. A
non-streamed Converse answer at `default_effort: high` can spend most of
that in one read, so `search.model_timeout_seconds` is 90 s: about 1.5x the
slowest whole query and 1.9x the p99, for one request. The deadline,
`search.query_timeout_seconds` 180 s, is `model_max_attempts x
model_timeout_seconds`, so a call that stalls once can still be answered by
its second attempt; it is about 3x the slowest query and 3.8x the p99. Two
attempts, not more: a third would start only after the deadline.

**DRIFT near the deadline.** Those runs did not include DRIFT. On the
3,318-document MuSiQue index (50 sensemaking questions, two repeats, one
`run-eval` at a time), DRIFT with the concise answer took 147 s at p95;
with the comprehensive answer 168 s at p95 and 178 s at most, 2 s inside
the 180 s deadline. A second evaluation running at the same time pushed 20
of 50 comprehensive DRIFT answers past it. So DRIFT keeps the concise
answer by default, and the runbook's advice for routing DRIFT, serving it
under load or giving it the comprehensive answer is a 300 s deadline
([Query deadlines and model timeouts](../operations.md#query-deadlines-and-model-timeouts)).

## Declines and abstention

`search.abstention.mode: mark` asks the answer model to start a declined
answer with `[NO_ANSWER]`, so a decline is machine-readable;
`on_insufficient: abstain` declines whenever the strategy flagged its own
context insufficient, which `iterative` does
([Querying: declined answers](../guides/query.md#declined-answers)). A run
on 2026-11-06 (package at commit `d0615b8f`, embedded stores, default
models, one repeat) measured both on a dedicated index:

- **Benchmark.** `prepare-benchmark musique --unanswerable 100 --hops
  2=20,3=40,4=40 --seed 0`: 100 answerable questions (20 two-hop, 40
  three-hop, 40 four-hop) and 100 MuSiQue-Full unanswerable ones over 3,312
  paragraphs. Of 188 unanswerable candidates examined, 82 (44%) were left
  out because the text of the removed supporting paragraph was still in the
  pooled corpus, and 6 because their answerable twin was sampled. The
  filter left the unanswerable half 85 two-hop, 13 three-hop and 2
  four-hop, so the two halves differ in hop count.
- **Index.** One ingestion with the defaults, no failed text unit: $361.53
  at billed prompt-cache prices ($427.76 counting cache reads and writes as
  input). The whole experiment cost about $427 billed ($496 upper bound).
- **Declines in the model's own words.** With `mode: off` only the
  empty-context reply is detected, so `off`'s detected decline recall is 0.
  To compare like with like, an English pattern over each answer's first
  line ("the context does not...", "I cannot...", in the analysis script,
  not the package) estimated the declines the model writes in prose.
  "Coverage" is the share of answerable questions not declined.

| Arm against its base | Answers on the answerable half | Declines | Cost and latency |
|---|---|---|---|
| `mark` against `off`, `local` | EM -12 points [-20, -5], token F1 -7.7 [-14.8, -1.1], coverage -34 [-43, -25]; token F1 over the answered ones +18.0 [+10.3, +26.4] | recall 0.90, precision 0.73; recall +8 [+3, +13] over `off`'s own-word estimate (0.83) | -$0.0011 a query, -0.6 s |
| `mark` against `off`, `mix` | EM -10 [-18, -3], token F1 -11.3 [-18.9, -4.2], coverage -33 [-42, -24]; token F1 over the answered ones +10.2 [+1.2, +19.3] | recall 0.90, precision 0.73; +3 [-2, +8] n.s. over `off`'s own-word estimate (0.87) | -$0.0014 a query |
| `iterative` over `mix` (`mark`), `on_insufficient: abstain` against `hedge` | EM -12 [-20, -4], token F1 -13.8 [-21.7, -6.0], coverage -18 [-26, -10] | recall +6 [+1, +12], precision -9.0 [-14.0, -4.3] | -$0.0007 a query, -0.9 s |

Why `mark` costs answers: Sonnet 5.5 already declines in prose with `mode:
off` (an estimated 83-87% of the unanswerable questions), so the marker
adds little recall. What it changes is the hedged answer that gives the
right entity and says what the context does not cover: under `mark` the
model starts such an answer with the token, and it counts as a decline. On
`local`, `mark` declined 34 answerable questions; 9 of them had been exact
matches under `off`. Token F1 over
the answered questions rises by up to 18 points because the declined ones
are the hard ones, so it is a selection effect, not a better answer. So
`mark` stays opt-in: turn it on when a caller needs to tell a decline from
an answer without reading it, and accept the lower coverage.

Why `hedge` stays the default: the `iterative` controller still found the
context insufficient when it stopped on 92-93 of the 100 unanswerable
questions, but also on 45-46 of the 100 answerable ones, so `abstain`
declined many questions the fused context did answer (coverage 0.55).
`hedge` answers them with a caveat instead.

The same run confirmed `iterative` on a second index: `iterative` over
`mix` (`mark`, `hedge`) against `mix` (`mark`) scored EM +11 [+5, +18] and
token F1 +9.2 [+2.5, +16.6], for +$0.0047 a query and +8.4 s
([Iterative follow-up rounds](#iterative-follow-up-rounds)).

Not settled by this run: one repeat; English questions only (the own-word
pattern is English, the marker is not); and noisy unanswerable labels: in
about 19 of the 100 unanswerable questions the answer named the removed
twin's answer, inferred from other paragraphs, so part of those
"unanswerable" questions are answerable from the corpus and decline
precision and recall carry that noise. The different hop mix of the two
halves also lets a model separate them by question shape.

## Reset cost after incremental runs

An incremental run clusters only its delta and appends its communities, so
a [rebuild signal](../guides/incremental.md#rebuild-signals) eventually
recommends `indexing.reset: true`. A reset re-clusters the whole graph and
reuses the stored description summaries and community reports whose input
is unchanged, so it asks the model mostly for the communities it clusters
differently. An offline harness, which runs ingestion on the embedded local
backend with a scripted model and counts the model calls, measured it:
after 23 incremental runs, a reset made 17-20 model calls, against 197 for
the first build. These are call counts, not tokens or dollars: they show
how much a reset reuses, not what it costs with your models and corpus.

## Ingestion memory and run time

The runbook's [capacity sizing](../operations.md#capacity-sizing) scales
these figures. A full local build of 5,000 to 60,000 short text units
(about 200 characters, two or three entities each) with fake models,
64-dimension embeddings and the embedded stores measured:

- **Memory.** About 42 KiB of resident memory per text unit on top of about
  0.2 GiB, growing linearly with the units of the run.
- **Stage cache.** About 11 KiB per text unit.
- **Time outside the model calls.** About 8 ms per text unit for parsing,
  resolution, community detection and indexing.

Real units are longer (`fallback_chunk_size` 1,200 tokens, about 4,800 English characters) and name more
entities and relationships, so the runbook plans for several times the
memory per unit (the builds below). That is an estimate, not a
measurement. The time excludes
model latency and network writes to Neptune and OpenSearch.

Memory follows the extracted items more than the units. A dense full build
(2026-11-19, package at `834db5996`; 2,000 English, Korean and Japanese
documents in 3,149 units; fake models whose extraction returned about 77
raw entities and relationships per unit, 64-dimension embeddings; the
embedded stores; an Intel Xeon Platinum 8259CL host, the process's resident
memory sampled every 5 s) grew from 0.19 GiB to a peak of 1.59 GiB: about
470 KiB per unit, or about 6 KiB per raw item, the extraction stage alone
about 1 GiB of it. For comparison, `qwen2.5:3b-instruct` on Ollama (CPU,
the same host and package) built 449 entities and 449 relationships from
103 MuSiQue paragraphs, one gleaning round included: about 9 per unit
after resolution. A build between the two densities (2026-12, the 1,895
MuSiQue paragraphs of about 550 characters; fake models whose extraction
returned about 9.7 raw entities and relationships per unit; the embedded
stores; peak resident memory by `/usr/bin/time -v`) peaked at 551 MiB with
the default methodologies and 564-587 MiB with all four (7 builds): about
190 KiB per unit after the 0.2 GiB, or about 19-20 KiB per raw item.
Neither figure above predicts it: the per-unit points interpolate to about
83 KiB a unit there (2.3 times low), and 6 KiB a raw item to about 310 MiB
(1.8 times low). So the cost of a raw item is not one number either
(6-20 KiB across these builds). A build of 33,165 such paragraphs with about
4 raw items per unit and 256-dimension embeddings peaked at 4.5 GiB, 136 KiB
per unit: three times the 42 KiB of the short units. And a real model is denser still: the real
build of the same paragraphs extracted about 27 raw items per unit, gleaning
included. The runbook's per-unit figure is an estimate bracketing these
builds until a real-model build's task memory measures it.

A `raptor`-only run on AWS (2026-11-07, package at `1c80d7da`, 2 vCPU and
8 GiB) over 50,000 MuSiQue paragraphs (about 500 characters each; 33,165
distinct) took 1,474 s: indexing 562 s (Titan embeddings), the summary tree
811 s (9,294 Haiku 5.5 summary calls, 16.0M input and 3.27M output tokens,
about $3.2). Its task memory peaked at 1,361 MiB (Container Insights,
1-minute samples), about 21 KiB a unit end to end.

## On-disk vector recall

[On-disk vector storage](../operations.md#on-disk-vector-storage) trades
recall for data-node memory. On a synthetic 50,000-vector set (256
dimensions, OpenSearch 2.19.3,
`tests/integration/test_opensearch_vector_storage.py`):

| Engine and level | recall@10 | faiss native memory |
|---|---|---|
| Unquantized (faiss) | 1.0 | 61 MB |
| faiss 8x | 0.95 | 17 MB |
| lucene 4x | 0.93 | — |
| faiss 32x (`on_disk`'s default) | 0.78 | 12 MB |

A synthetic set is not a corpus's embeddings, so measure
recall on your own corpus before choosing a level.

## Lexical fuzziness

`search.hybrid.lexical_fuzziness` (OpenSearch only) trades near-miss names
for typos. On synthetic name lookups (180 made-up organizations, 30 of them
one edit from another, as "Acme" and "Acne"; 60 exact and 40 one-typo
queries per split; lexical search, OpenSearch 2.19.7,
`tests/integration/test_lexical_fuzziness.py`), dev / held-out:

| Setting | Exact name: hit@1 | Exact name: other names in top 10 | One typo: hit@1 |
|---|---|---|---|
| `AUTO` (default) | 0.98 / 0.97 | 0.42 / 0.48 | 0.98 / 0.98 |
| `AUTO:4,7` | 0.98 / 0.97 | 0.37 / 0.45 | 0.90 / 0.95 |
| `0` (exact) | 1.0 / 1.0 | 0 / 0 | 0 / 0 |

No setting is better on both kinds of query: which one wins depends on how
often a corpus's queries misspell a name, which a synthetic set cannot say,
so the default stays `AUTO`. A hybrid search's vector side also finds some
typos. Set `0` where names are typed exactly (codes, identifiers) and
near-miss names must not match.

## Graph page size

`graph.visualization.interactive.max_nodes` (600) and `max_edges` (3000)
bound the graph `run-visualization`'s interactive page and the console's
Graph page draw. Measured on one core of a shared host (networkx spring
layout; the console's page as `/api/graphs/data` sends it), on synthetic
graphs: a scale-free one (Barabási-Albert, 2,000 nodes, 2 links per new
node, density 0.002), a uniform random one (724 nodes, 27,712 links,
density 0.106) and the structural benchmark's large seed graph (730
nodes, 30,237 links, density 0.114; `prepare-benchmark structural --size
large`):

| Graph, 600 nodes drawn | Links drawn | Layout | Page |
|---|---|---|---|
| Scale-free | 1,154 (all) | 1.7 s | 0.59 MB |
| Uniform random, no link cap | 20,282 | 2.1 s | 5.9 MB |
| Uniform random, `max_edges` 3000 | 3,000 | 2.1 s | 1.05 MB |
| Structural, no link cap | 27,863 | 2.9 s | 8.1 MB |
| Structural, `max_edges` 3000 | 3,000 | 2.4 s | 1.06 MB |

The 1.4 s the `max_nodes` default was chosen on was a scale-free graph;
600 nodes of a dense one take 2.1-2.9 s here (the scale-free one 1.7 s on
the same host), so the cap holds on dense graphs at about twice the time,
and the layout's cost stays in the nodes (300 nodes: 0.4-0.6 s; 1000, all
of the dense graphs: 2.7-3.8 s). The links are what a dense graph adds:
in the browser (Chromium, the console's Graph page on the structural graph,
3 loads each), the uncapped page blocked the main thread 4.3-5.1 s in
total (longest task 0.8-1.3 s) and the capped one 0.9-1.6 s (longest
0.6-1.0 s), at 5.7 MB and 0.78 MB sent. 3000 is 5 links per drawn node: a
sparse graph keeps all of them (the scale-free one above, 1.9 per node),
and every node keeps its own strongest link before any node a second
(local-degree sparsification, Lindner et al. 2015, weight first). Ranking
the links adds 0.45 s on the structural graph, once per file and cap (the
console caches the page).

## Ontology and RDF parse cost

An `owl` [schema source](../guides/ontology.md#load-cost) and an `rdf`
[seed graph](../guides/seed-graphs.md#configure) parse their files into
memory with the `ontology` extra's parser (rdflib) before anything is
mapped, so parsing sets the time and memory of a load:

- **Ontology.** A 14 MB Turtle file of 110,000 classes and 500 properties
  took about 45 s and 1.2 GB peak memory (parse 30 s, reading the classes
  and properties 10 s, mapping 5 s), that is about 3 s and 85 MB per MB of
  Turtle; a 20,000-deep `subClassOf` chain maps in under a second. At the
  default `options.max_bytes` (64 MiB) that would be about 5 GB.
- **RDF seed.** The parsed graph takes from about 25 (N-Triples) up to
  about 150 (dense Turtle) times the file size in memory, before
  `max_nodes` is checked: up to about 5 GB at the `rdf` default
  `max_bytes` of 32 MiB.

These are per-process load figures, not a benchmark: they depend on the
machine, the rdflib version and how densely the file is written. Measure
your own file with the
[ontology preview](../guides/ontology.md#preview) or the
[seed preview](../guides/seed-graphs.md#preview) before you size a task.

## Usage records against the bill

A `run-eval` USD estimate prices the calls the usage records count
([Evaluation: Comparing strategies](../guides/evaluate.md#comparing-strategies)):
botocore's resent requests, failed calls and the warm-up queries are not in
it. In the package's November 2026 benchmark runs Bedrock counted 13% more
Sonnet 5.5 invocations than recorded calls while the tokens agreed within
4.6% (input, cache included) and 0.9% (output), which points to resent and
failed requests that spent few tokens; Haiku 5.5 agreed within 0.2%. Those
runs predate the `request_retries` and `failed_calls` counters, so the split
between the two was not measured. Reconciling the counters with CloudWatch:
[Operator Runbook: Alarms](../operations.md#alarms) (model usage metrics).

## Noise floor and baselines

A run on 2026-11-07 (package at commit `b0ba0231`) measured the noise floor
and the baselines on the repaired index, the 200 MuSiQue questions and the
default models, every comparison interleaved in one `run-eval`
(`--run-order interleaved`), two repeats each, Holm-adjusted as `run-eval`
at that commit reported (conservative: each arm's family also held the
in-run `local` against `mix` test, which today's per-arm families leave
out, so today's adjusted intervals are a little narrower: `mix` at 12000
context tokens -5.25 to +0.5 instead of -5.75 to +0.75). EM and token F1 scored the extracted span with SQuAD's official
normalization, as above.

**Noise floor.** An empty `--arm` against the base, which reads the base's
query extractions: `local` `answer_contains` -1.25 points [-3.0, 0.0] 95%,
EM +0.5 and token F1 +0.9; `mix` -0.25, -0.25 and +0.5, all n.s.; latency
+0.14 s (`local`) and -0.10 s (`mix`), n.s., with 95% intervals up to
+0.67 s. Separate `run-eval` invocations of one configuration (one
invocation's base against two later ones, pooled), each extracting its own
query entities and keywords, differed by up to 1.5
points of `answer_contains`, 3.25 of EM and 2.4 of token F1 (n.s.), and by
0.6 to 1.0 s a query (significant: separate invocations measure what
changed between them). So a difference below about 1.5 points of
`answer_contains` or 3 points of EM or token F1 is within the noise on this
index.

**Baselines.** On the same questions:

| Strategy | `answer_contains` | EM | Token F1 | recall@5 | Cost a query | p50 / p95 |
|---|---|---|---|---|---|---|
| Closed book (answer model alone) | 0.443 | 0.235 | 0.333 | — | $0.0068 | 4.9 / 10.4 s |
| `naive` | 0.598 | 0.338 | 0.402 | 0.681 | $0.0143 | 3.9 / 6.6 s |
| `ppr` | 0.745 | 0.445 | 0.531 | 0.722 | $0.0158 | 4.0 / 7.2 s |
| `mix` | 0.760 | 0.460 | 0.551 | 0.700 | $0.0554 | 5.8 / 10.1 s |
| `local` | 0.808 | 0.495 | 0.576 | 0.741 | $0.0370 | 6.1 / 10.3 s |
| `iterative` | 0.878 | 0.518 | 0.600 | 0.847 | $0.0653 | 14.4 / 24.0 s |

Against `naive`, `answer_contains` rose +21.0 points [+13.6, +29.1]
adjusted (`local`), +16.25 [+9.4, +23.75] adjusted (`mix`), +14.75 [+8.5,
+21.5] adjusted (`ppr`) and +28.0 [+20.1, +36.25] adjusted (`iterative`),
each significant (Holm p 0.002), and so did EM and token F1. `iterative`
read 82.7k input tokens a query against `mix`'s 25.2k, +$0.0099 a query
(+18%). The closed-book answers already contain the gold answer for 44% of
the questions by `answer_contains`, which credits an answer that names the
gold one anywhere, so 44% is an upper bound on what the model answers from
memory: it knows much of this Wikipedia text, so the absolute scores
overstate what retrieval adds, and the paired differences between
strategies are the evidence.

## Citations

`search.citations` numbers the answer context and asks for `[n]` markers
([Citations](../guides/query.md#citations)). Its defaults are on for every
strategy but `global` and `drift`, from two runs.

**`local` and `mix`.** The run of 2026-11-07 above answered with citations
off as an `--arm`:

| Strategy | Answers, off against on | Cost and latency |
|---|---|---|
| `local` (200 MuSiQue questions) | `answer_contains` -0.75 [-2.5, +0.75] adjusted, EM +2.0, token F1 +2.2: n.s. | +39 output tokens, +$0.0015 a query; latency n.s. |
| `mix` | 0.0, 0.0 and -0.1: n.s. | +24 output tokens, -$0.0003 a query |

With citations on, citation precision (file-weighted) was 0.75 (`local`)
and 0.82 (`mix`), passage precision 0.83 and 0.85, citation recall 0.88 and
0.85. So citations stay on there: they cost nothing measurable and make
answers attributable.

**`global` and `drift`.** In that run their key points and intermediate
answers reached the context without a number, and the answers without
citations won comprehensiveness (0.75 and 0.79). A run on 2026-11-08
(package at commit `876c938b`) measured them again after key points and
intermediate answers became citable, each naming the documents of the
reports it was written from (its findings' records). It regenerated the
3,877 community reports of the index with their findings, on the same
communities (about $96), and answered the 50 sensemaking questions twice
with citations on and off, judged by the differential pairwise judge
(`evaluation.pairwise_mode: differential`, `judge_effort: low`, both orders,
every repeat). A rerun of that judge on 2026-11-08 averaged both answer
slots ([The evaluation judge](#the-evaluation-judge)). Win rates of the
answers without citations, with 95% intervals and Holm p over the 8 tests
(four criteria, two strategies):

| Strategy | Comprehensiveness | Empowerment | Diversity, directness | Orders agreed (each slot order) | Unique statements (estimated tokens), on / off |
|---|---|---|---|---|---|
| `global` | 0.617 [0.540, 0.695] 95%, Holm p 0.037 | 0.560, n.s. | 0.547 and 0.520, n.s. | 85% and 81% | 1,588 / 1,704 |
| `drift` | 0.642 [0.573, 0.708] 95%, Holm p 0.002 | 0.598 [0.531, 0.665] 95%, Holm p 0.058, n.s. | 0.490 and 0.578, n.s. | 78% and 76% | 796 / 819 |

Judged with the baseline in one slot only, the same answers had given
0.68 (`global`) and 0.75 (`drift`) on comprehensiveness and 0.705 on
`drift` empowerment, the latter significant. The cited answers were less
comprehensive in both readings, although their key points could now be
cited, so the default stands. A later run on 2026-11-08 (package at commit
`0d41461b`) judged `global` again with `run-eval`'s split (the shorter
wording of a shared statement, both orders): the answers without citations
won comprehensiveness 0.742 (the cited ones 0.258 [0.188, 0.330] 95%, Holm
p 0.002); diversity, empowerment and directness n.s.; 1,747 estimated
answer tokens without citations against 1,528 with them.

On 100 MuSiQue questions, two repeats, where `global` declines most
questions, its citations attributed little: it declined 113 of 199 answers
and cited a file in 86 (citation precision 0.087, recall 0.023), and a
cited key point named about 8.7 files (`lineage_units` caps it at 10): a
point credits every report it came from, often a whole map batch. That
lineage width also caps the file-weighted precision (a point of 9 files
scores one ninth per reference file it names), so the figure
says as much about the width as about the attribution; `global`'s
citations on sensemaking questions are not measured yet. `drift` scored citation
precision 0.571 and recall 0.903. Naming the reports' findings rather than
their communities' members changed neither significantly (`drift`
precision 0.571 against 0.576, `global` 0.087 against 0.071).

**The "cite where possible" instruction.** Those cited `global` and `drift`
answers carried an extra instruction: cite where possible and keep a
relevant point that has no marker. It departs from MS GraphRAG's global
reduce prompt ("Do not include information where the supporting evidence
for it is not provided"). It was compared with the same configuration
without it (four runs, ABBA order, pooled). A re-judge of those saved
answers on 2026-11-12 (package at commit `ac77f33d`; no answer call, $10.55
of judge calls) used the symmetric differential judge: both split slots,
both answer orders, Opus 5.5 judging and Haiku 5.5 splitting at
`judge_effort: low`, Holm p over the 8 tests. The answers without the
instruction won comprehensiveness 0.438 [0.360, 0.518] 95% (`global`, Holm
p 0.88) and 0.425 [0.320, 0.530] 95% (`drift`, Holm p 0.99): both lean a
little toward the instruction, n.s. Without it `global` answers were more
direct, 0.637 [0.568, 0.700] 95%, Holm p 0.008, with a slot effect of
-0.005, so not a slot artifact; diversity and empowerment were n.s. for
both. `drift` was judged on its first repeat only (50 pairs, to stay in the
judge budget), so its intervals are wider; it was n.s. on every criterion,
and its comprehensiveness slot effect was +0.230. The first reading of
these pairs (2026-11-08, package at commit `876c938b`) had judged each pair
in one split slot, the answers without the instruction always as Answer 2,
the slot the split favours (comprehensiveness 0.48 and 0.49, `global`
directness 0.665); the re-judge supersedes it. `global` citation precision
on MuSiQue was 0.1225 against 0.1222. The instruction bought no
significant comprehensiveness and cost `global` directness, so it was
removed.

So `global` and `drift` answer without citations by default
(`search.citations.strategies: {global: false, drift: false}`), with the
reduce prompts they had before citations; set
`strategies: {global: true, drift: true}` where attribution matters more
than coverage, which gives them the plain citation instruction of the other
strategies. `auto` follows the strategy it routes to and `iterative` its
base. One judge on one question set, and about one `global` answer in five
of those runs lost a map batch to a reply the parser could not read (12 to
21 of 100). A JSON repair and one retry fixed that since: in a run on
2026-11-08, none of 500 `global` answers (300 sensemaking, 200 MuSiQue)
lost a batch, and the repair read 17 of 1,286 map outputs in one
instrumented pass.

## Iterative settings

The run of 2026-11-07, `iterative` over `mix` and the answer settings, each
against the default:

| Change | Answers | Cost and latency |
|---|---|---|
| `iterative_search.max_rounds: 3` instead of 2 (`iterative`) | `answer_contains` +1.5 [-0.5, +3.75] adjusted, EM +3.0, token F1 +2.7: n.s. | +$0.0024 a query (+4%), +2.7 s [+1.9, +3.5] adjusted; p95 33.3 to 38.1 s |
| `token_manager.max_context_tokens: 12000` instead of 30000, `local` | `answer_contains` -0.25, EM -0.75, token F1 -1.4: n.s. | -$0.0046 a query (-13%); input 16.2k to 13.8k tokens |
| the same, `mix` | `answer_contains` -2.25 [-5.75, +0.75] adjusted, EM -0.75, token F1 -1.55: n.s.; citation precision -3.4 [-6.0, -1.1] adjusted, Holm p 0.007 | -$0.0222 a query (-40%); input 25.3k to 14.1k tokens |
| `aws.bedrock.default_effort: medium` instead of `high`, `local` | `answer_contains` -0.5 [-3.75, +2.75] adjusted, n.s.; token F1 -3.6 [-6.9, -0.25] 95%, Holm p 0.50, n.s. | -151 output tokens, -$0.0015 a query, -2.2 s |
| the same, `mix` | `answer_contains` -1.0 n.s.; token F1 -4.4 [-8.2, -0.6] 95%, Holm p 0.41, n.s. | -155 output tokens, -$0.0017 a query, -1.8 s |

At that commit an arm read the base's query extractions whatever its
effort, so the effort rows ran as separate invocations (base, medium,
medium, base; one repeat each, pooled), each extracting its own; their
latency carries the 0.6-1.0 s between invocations noted above. (An arm now
shares the base's extractions only when its overlay leaves the extraction
settings alone, the default tier's effort included, so an effort arm
extracts its own.) In the `max_rounds` comparison, with 2 rounds 207 of
the 400 answers (52%) stopped at `max_rounds` and 170 as `sufficient`;
with 3, 177 (44%) and 197. So more rounds
buy little because the controller rarely judges the context sufficient,
not because the rounds run out. Every default stays. 12000 is a cost lever
for `mix` with a possible small loss, and `medium` a latency lever with a
possible small token-F1 cost.

## Hybrid weights

`search.hybrid.lexical_weight` and `vector_weight` (0.5 each) weigh the two
sides of every hybrid search. A run in December 2026 (package at commit
`87529835`) measured them retrieval only (`chain.asearch`, `top_k` 10) on
the 70 answerable questions of the MuSiQue index of 1,895 paragraphs built
with all four methodologies (32 tune, 38 test), recall@5 by file with
passages first, each arm against the 0.5 split (the lexical weight shown;
the two sum to 1), bootstrap 95% intervals:

| Strategy | Rerank on: 0.3 | Rerank on: 0.7 | A/A (0.5 again) | Rerank off: 0.1 | Rerank off: 0.2 | Rerank off: 0.3 | Rerank off: 0.7 |
|---|---|---|---|---|---|---|---|
| `naive` | +1.7 [0.0, +3.8] | -1.2 [-3.5, +0.6] | 0.0 | +5.1 [+0.2, +10.1] | +4.2 | +4.3 [+0.7, +8.1] | -6.8 [-10.8, -3.3] |
| `ppr` | +1.0 [-1.4, +3.3] | 0.0 | +0.5 | +7.7 [+3.0, +12.6] | +7.5 | +7.0 [+3.3, +11.2] | -5.7 [-9.3, -2.7] |
| `local` | -2.7 [-6.5, +0.8] | -1.5 | -0.5 | | | -3.1 [-6.2, -0.5] | |
| `mix` | +1.2 [-3.0, +5.6] | +0.4 | +0.5 | | | +1.5 [-3.9, +7.3] | |
| `tree` | +0.5 | -2.5 [-5.4, -0.4] | 0.0 | | | | |

With the default reranker the weights do not matter: every difference is
within 2.7 points and only `tree` at 0.7 leaves zero out. Without one the
fused order decides, and one pair is wrong in both directions: text-unit
search gains from a larger vector share (on the tune half alone the best
lexical weight is 0.1 for both `naive`, +3.9, and `ppr`, +7.3; on the test
half those give +6.1 [-0.7, +13.4] and +8.1 [+1.5, +15.4]), while `local`,
whose entity lookups are name searches, loses at 0.3 on both halves (-3.9
and -2.4). That fused order is the ranking with
`providers.rerank.kind: none`, the order kept when a rerank call fails,
and the order of every intermediate search that is never reranked (`ppr`'s
seeds, `local`'s entity lookups, `iterative`'s follow-up text searches). So
the defaults stay 0.5 each; a per-index weight (text units leaning to the
vector side) is the measured option, not built. It was measured on these
English questions only: on single-passage questions in seven languages the
same step, 0.3, put the right text unit first less often, by 1.5 points in
English to 9.1 in Thai
([Embedding model by language](#embedding-model-by-language)).

What these numbers measure: `chain.asearch` returns the search output cut
to `top_k` (10), each score group keeping its share, not the context the
answer reads. For `naive`, `ppr` and `tree` it is the start of the text units
the answer reads (10, 8 and 5-9 of 20, 20 and 20-27), so their recall@5 is
the same; for `mix` the cut output held 1.0 text unit, 3.2 entities and 5.8
relationships a query (70 questions, two runs), where its answer read about
20 text units and some 250 graph records. So the reranker (text only) had
one passage to move in `mix`'s row: on the shipped code, `mix`'s recall@5
on `asearch` with the rerank off was +1.9 [-3.0, +6.7] against on, where
the answer-side [Reranking](#reranking) run, which reads the answer's
sources, gives -25.4 points. The `mix` row says nothing about what `mix`
answers from, nor the conclusion "the weights do not matter with a
reranker" for it; measuring it needs the answer's sources (`run-eval
--evaluators retrieval`) or `top_k` at the context's size.

## Embedding model by language

The default embedding model, Titan Text Embeddings V2, is
[optimized for English](https://docs.aws.amazon.com/bedrock/latest/userguide/titan-embedding-models.html).
What that means for a corpus indexed in its own language
(`processing.translation.enabled: false`, the language declared) was
measured retrieval only, without a reranker, with the package's indexer and
retriever at their defaults on OpenSearch 2.19.7 (package at commit
`421684c7`): the 240 passages of XQuAD, one text unit each, and its 1,190
questions a language; for Korean and Japanese, 240 passages of KorQuAD 1.0
and of JSQuAD with their 1,437 and 955 questions. Each model ran at its
default dimension (1,024 and 1,536). The share of questions whose passage
came first:

| Language | Keywords alone | Titan V2, vectors alone | Titan V2, hybrid (default) | Cohere Embed v4, vectors alone | Cohere Embed v4, hybrid |
|---|---|---|---|---|---|
| English | 0.903 | 0.902 | 0.954 | 0.967 | 0.962 |
| Thai | 0.899 | 0.669 | 0.859 | 0.900 | 0.950 |
| Greek | 0.880 | 0.677 | 0.866 | 0.898 | 0.937 |
| Vietnamese | 0.897 | 0.775 | 0.908 | 0.925 | 0.953 |
| Hindi | 0.896 | 0.787 | 0.901 | 0.914 | 0.945 |
| Arabic | 0.869 | 0.803 | 0.901 | 0.926 | 0.938 |
| Turkish | 0.879 | 0.824 | 0.911 | 0.908 | 0.924 |
| Korean | 0.950 | 0.827 | 0.949 | 0.903 | 0.967 |
| Chinese | 0.928 | 0.831 | 0.944 | 0.944 | 0.965 |
| Russian | 0.908 | 0.836 | 0.937 | 0.934 | 0.954 |
| Japanese | 0.934 | 0.866 | 0.942 | 0.938 | 0.953 |
| Romanian | 0.918 | 0.837 | 0.934 | — | — |
| German | 0.876 | 0.857 | 0.931 | — | — |
| Spanish | 0.894 | 0.876 | 0.931 | — | — |

- **Against keywords alone**, Titan's hybrid search gains 5.1 points in
  English [+3.4, +6.8], 5.5 in German and 1.6 to 3.7 in Spanish, Arabic,
  Turkish, Russian and Romanian. In Greek, Hindi and Vietnamese the
  difference is n.s., and in Thai it loses 4.0 [-6.4, -1.7] (95% intervals
  over passages; none was computed for Korean, Chinese and Japanese). What
  it loses is the order: the passage is among the first five as often as
  with keywords alone (Thai 0.982 against 0.976, Greek 0.979 against 0.982).
- **In a larger index**, 3,240 passages of the language (3,000 more from
  MIRACL), first place for keywords, Titan's hybrid and Cohere's: Thai
  0.845, 0.786 and 0.903; Hindi 0.851, 0.864 and 0.917; Arabic 0.794, 0.848
  and 0.894. Cohere's hybrid had the passage among the first five for 1.8 to
  3.1 points more of the questions than Titan's (each 95% interval excludes
  zero).
- **Behind the default reranker** the two models came out level: on 200 of
  the Thai questions on that index both put the passage first for 0.960. It
  was missing from the 20 candidates for 2 questions with Titan, for none
  with Cohere.
- **The weights.** On the 240 passages with Titan,
  `search.hybrid.lexical_weight: 0.7` with `vector_weight: 0.3`, against 0.5
  each, changed first place by +5.0 points in Thai, +3.1 in Greek, +1.6 in
  Hindi and Vietnamese, +0.8 in Arabic, -0.3 in Russian and -1.1 in English.
  The weight was chosen on the questions it is reported on, so expect less
  on others.

XQuAD's questions were written with the passage in view and share its words,
which favours the keyword side: questions in other words lean on the
vectors more. Only text units were measured; the entity, relationship and
report searches use the same model. A corpus translated into English is
searched in English.

## Dynamic community selection

`search.global_search.use_dynamic_selection` (off) rates reports for the
query before mapping, as MS GraphRAG's dynamic selection does. A run in
December 2026 (package at commit `87529835`) answered the 50 sensemaking
questions with `global` and with dynamic selection on the MuSiQue index of
the [Hybrid weights](#hybrid-weights) run, one repeat, the default models
and the differential pairwise judge (Opus 5.5, both orders):

| | `global` (fixed cut) | `global`, dynamic selection |
|---|---|---|
| Model calls a query | 11.9 | 268.6 (about 260 report ratings at depth 0) |
| Input tokens a query | 131k | 520k (+298%) |
| Cost a query | $0.0631 | $0.1044 (+65%) |
| Latency (mean) | 78 s | 160 s; 24 of 50 failed at `search.query_timeout_seconds` (180) |
| Win rate of dynamic selection, the 26 answered | — | comprehensiveness 0.32 [0.20, 0.44], diversity 0.30, empowerment 0.19, directness 0.24 (Holm p <= 0.007); the two orders agreed on 82% |

MS GraphRAG reports a lower cost for dynamic selection because rating is
cheaper than mapping a large cut. Here the fixed cut is already capped at
99 reports (`max_reports_per_level`), while depth 0 holds about 260 reports
to rate, so dynamic selection rated 2.6 times the reports the fixed cut
mapped. Nothing bounds the number of ratings, so it stays off; raise
`search.query_timeout_seconds` with it.

## Synonymy edges

HippoRAG 2 links similar phrases with synonymy edges (kNN over the phrase
embeddings, score at least a threshold, at most 100 per node). A run in
December 2026 built them over the stored name embeddings of the 19,668
entities of the MuSiQue index of the [Hybrid weights](#hybrid-weights) run,
following upstream's rule (with `\w` in place of its `[A-Za-z0-9]` name
filter, which skips every CJK name): thresholds 0.95, 0.90, 0.85 and 0.80
gave 96, 293, 583 and 1,030 pairs (1.0-9.1% of the entities). Weighted by
similarity in the PageRank (2 to 24 synonym edges a query at 0.80), they
left `ppr` recall@5 at +0.0 at every threshold (0.85: -0.5 [-1.4, 0.0]) and
`local` at -0.7 to 0.0 (70 questions, intervals within 4 points). A hand
check of the pairs found 13 of 14 right at 0.95-1.0, 8 of 14 at 0.90-0.95
and 11 of 14 at 0.85-0.90; the false joins are numbers and ranges ("300,000
elevators" with "610,000 elevators", "$19 million" with "$19 billion"), and
on a multilingual index almost every cross-script pair at 0.8 or more joined
years and dates of two languages. So the edges are not built.

## Reranking

The run of 2026-11-07, the rerank off (`providers.rerank.kind: none`)
against on:

| Strategy | Answers | Retrieval | Cost and latency |
|---|---|---|---|
| `local` | `answer_contains` -0.75 [-3.25, +1.5] adjusted, EM -1.5, token F1 -0.8: n.s. | recall@5 -7.9 [-14.1, -1.8] adjusted, MRR -10.8 | -$0.0020 a query, -0.53 s |
| `mix` | `answer_contains` -2.75 [-6.5, +0.5] adjusted, n.s.; EM and token F1 n.s. | recall@5 -25.4 [-32.2, -18.8] adjusted, MRR -8.3 | -$0.0028 a query, -0.58 s |
| `ppr` | `answer_contains` -1.5, token F1 -4.2, both n.s. after a Holm correction | recall@5 -9.7, MRR -5.6 | -$0.0023 a query (-15%), -0.28 s |

Every retrieval loss is significant after a Holm correction and every
answer estimate is negative, for about $0.002 and half a second a query.
The rerank stays on.

## Judge effort

`evaluation.judge_effort` sets the effort of the span extraction and the
pairwise judge. The run of 2026-11-07 re-scored the same saved answers
(`run-eval --from-results ... --rescore`, no answer call):

- **Span extraction.** `high` against `low` on 1,600 answers: the spans
  were identical in 84-86% (two `low` passes: 93-95%), and EM fell by 1.0
  to 1.75 points in each of four runs (sign-flip p 0.06 to 0.57, none
  significant; one bootstrap 95% interval, `local`'s second pair, excluded
  zero: -1.75 [-3.5, -0.25]), token F1 by 1.1 to 1.8.
  It cost $0.18 against $0.10.
- **Pairwise judge** (differential, that run's `global` and `drift`
  citation pairs): position consistency rose from 0.82 to 0.86 (`global`)
  and 0.78 to 0.85 (`drift`), and the verdicts grew stronger in the same
  direction (comprehensiveness 0.82 for both). But 10 of the 100 `global`
  pairs failed, against 2 at `low`: the fast model's overlap split ran out
  of output tokens while it reasoned. About 1.7x the judge cost.

So `low` stays the default: a higher effort does not extract better spans,
and the pairwise judge at `high` needs a larger output limit for the
overlap split.

## Token estimate

Bedrock's CountTokens does not count Claude Opus 4.7 and later (Opus
4.8/5/5.5/5.6, Sonnet 5/5.5/5.6, Haiku 5.5), so their context budgets use
the local estimate: each character at its script's rate, calibrated to two
BPE vocabularies (cl100k and o200k), times their `token_estimate_multiplier`
(1.3). On 2026-11-08 (v23) the input tokens Claude Sonnet and Haiku 5.5
reported (alike) for each language-matrix text repeated twelve times (an
English and a Spanish one of the same delivery beside them; a one-token
baseline taken off) were set against the estimate:

| Language | en | es | de | vi | ar | he | th | hi | ru | ko | ja | zh |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Characters per Claude token | 3.25 | 2.84 | 2.05 | 1.75 | 1.75 | 1.54 | 1.09 | 1.35 | 2.45 | 1.00 | 1.03 | 0.95 |
| Script estimate / Claude tokens | 0.81 | 0.71 | 0.51 | 0.44 | 0.79 | 0.90 | 0.72 | 0.80 | 0.96 | 0.76 | 0.97 | 0.88 |
| Times 1.3 | 1.05 | 0.92 | 0.67 | 0.57 | 1.03 | 1.17 | 0.93 | 1.04 | 1.25 | 0.99 | 1.26 | 1.15 |

Sonnet and Opus 5.6 count as Sonnet 5.5 does: an English, a Korean and a
Japanese text came to 749, 1,121 and 857 input tokens on each of the three
(2026-12-28).

Latin-script languages differ most: a BPE vocabulary counts German and
Vietnamese text in about half the tokens Claude's tokenizer does, so a
budget of the scaled estimate overfilled the window by up to 75% there. So
each language's rate is in the registry (`LanguageProfile.chars_per_token`
for the tokenizer `claude-opus-4.7`), and a budget for those models counts
the larger of the scaled estimate and the text's length at its language's
rate, 10% over: every language above is then counted at 1.10 to 1.26 times
its Claude tokens. The rate counts the letters of the language's script (Han,
Hangul and Kana together for Korean, Japanese and Chinese); other letters and
digits in the text (the Latin names, ids and numbers of a Korean row) count
at the English rate, and spaces and punctuation at each side's share of the
letters, so a text in two scripts costs about what its parts do. Digits
count at the English rate in a single-language text too, so a Korean,
Japanese or Chinese text with figures is budgeted a little under its
language's rate alone (a Korean paragraph with two figures: 58 tokens, 63
at that rate). The sentences above were single-language: mixed-script
sections were not measured. French, Italian and Portuguese were not measured and keep
the scaled estimate (Spanish, the nearest, was at 0.92). Chunking keeps the
script estimate (stored chunks, and chunk sizes in the BPE tokens MS GraphRAG
sizes them in). Titan Text Embeddings v2 counted differently again (script
estimate / its tokens: en 1.30, es 0.92, de 0.82, vi 0.58, hi 0.56, he 0.63);
its truncation at 8,192 tokens keeps the script estimate, which chunk sizes
stay far under.

The language matrix has no sentence in the other scripts the table lists,
and those were counted at the Latin rate, a quarter token a character,
which Claude and Titan put 2.6 to 8.4 times under their counts of real
text: default-sized chunks (1,200 to 2,000 estimated tokens) went over
Titan's 8,192-token input and were refused, with no truncation first. On
2026-12-06 three tokenizers counted Wikipedia text in each of these scripts
(the "Moon" and "Sun" articles, first 12,000 characters each, cut into
2,000-character windows): Claude Haiku 5.5 (Converse `inputTokens`, the
message template's tokens taken off), Titan Text Embeddings v2
(`inputTextTokenCount`) and Cohere Embed v4 (the input token count Bedrock
returns). Each script's rate is the fewest twelfths of a token per
character of the script that put every window's estimate at or over all
three counts, the window's other characters (spaces, digits, punctuation,
Latin names) at their own rates; `tests/fixtures/script_token_rates.py`
records every window's counts and a unit test checks the rates against
them. Tokens per character below are over all of a window's characters:

| Script (language) | Windows | Claude | Titan | Cohere | Rate, twelfths of a token per character |
|---|---|---|---|---|---|
| Armenian (hy) | 10 | 0.66 | 1.73 | 0.96 | 29 |
| Bengali (bn) | 12 | 0.90 | 1.23 | 1.07 | 19 |
| Ethiopic (am) | 3 | 1.25 | 2.26 | 1.24 | 36 |
| Georgian (ka) | 12 | 0.71 | 1.79 | 0.99 | 27 |
| Gujarati (gu) | 7 | 0.94 | 1.63 | 1.46 | 25 |
| Gurmukhi (pa) | 6 | 1.86 | 1.47 | 1.37 | 33 |
| Kannada (kn) | 12 | 1.73 | 1.71 | 1.37 | 26 |
| Khmer (km) | 11 | 1.09 | 1.59 | 1.20 | 21 |
| Lao (lo) | 2 | 1.34 | 1.97 | 1.22 | 27 |
| Malayalam (ml) | 12 | 1.13 | 1.58 | 1.31 | 23 |
| Myanmar (my) | 12 | 1.06 | 1.87 | 1.46 | 26 |
| Odia (or) | 8 | 1.41 | 2.13 | 1.72 | 37 |
| Sinhala (si) | 12 | 0.97 | 1.75 | 1.42 | 27 |
| Syriac (arc) | 1 | 1.92 | 1.66 | 0.99 | 31 |
| Tamil (ta) | 10 | 0.82 | 1.31 | 1.07 | 19 |
| Telugu (te) | 5 | 0.89 | 1.67 | 1.44 | 25 |
| Thaana (dv) | 2 | 1.03 | 1.85 | 1.73 | 26 |
| Tibetan (bo) | 2 | 1.27 | 1.87 | 1.28 | 26 |

Titan counts most for all but Gurmukhi, Kannada and Syriac, where Claude
does, so a rate over-counts Claude by up to 2.6 times (Armenian, Georgian):
a context budget for these scripts is smaller than it could be, never over
the window. Lao, Tibetan, Thaana and Syriac had little text (one or two
windows). A script no tokenizer was measured on (the Tai scripts) and a
letter or mark of no script of the table count at Odia's rate, the
costliest measured, not at the Latin one.

Symbols of no script above Latin-1 (Unicode category S: emoji and their
skin-tone modifiers, math operators, arrows, shapes, box drawing) were
counted at the Latin rate too, a tenth to a quarter of what the three
tokenizers counted. On 2026-12-17 they counted 2,000-character windows of
symbol-dense text the same way (`SYMBOL_WINDOWS` in
`tests/fixtures/script_token_rates.py`, only windows whose symbols are at
least half their characters, so the other characters' error is not read as
the symbols'), and symbols now cost 39 twelfths of a token each, the fewest
that put every window at or over all three counts. Estimate / count after
(before), with three mixed windows measured beside them and not used for
the rate:

| Window | Symbols | Claude | Titan | Cohere |
|---|---|---|---|---|
| Emoji, 3 a word | 1,500 | 1.12 (0.11) | 1.26 (0.13) | 2.13 (0.21) |
| Emoji ZWJ sequences, flags, skin tones | 1,077 | 1.00 (0.22) | 1.18 (0.26) | 1.69 (0.38) |
| Math operators, no spaces | 1,800 | 1.55 (0.13) | 1.64 (0.14) | 2.95 (0.25) |
| Shapes and box drawing | 1,192 | 1.29 (0.24) | 2.26 (0.42) | 2.49 (0.46) |
| English chat with emoji (mixed) | 90 | 0.84 (0.56) | 1.27 (0.84) | 1.27 (0.84) |
| Korean chat with emoji (mixed) | 138 | 0.80 (0.62) | 0.92 (0.71) | 1.14 (0.88) |
| Math notation with Greek and ASCII (mixed) | 580 | 0.77 (0.21) | 1.37 (0.37) | 1.38 (0.38) |

In the mixed windows the rest of the text is what Claude counts over the
estimate (its tokenizer splits short words, ASCII operators and Greek
letters finer), which the budget's 1.3 multiplier and per-language rate
cover for the models without CountTokens. The Latin-1 Supplement's symbols
(°, ±, ×, ©) go with Latin text and keep the base rate. The rate changes no
stored key: the cache keys' token-rate baseline moved with it, so a corpus
without such symbols keeps every grounded extraction, tree summary and
local vector, and one with them keeps those built before.

## Fixed values in code

A number that changes what is retrieved, extracted or answered is a
configuration field with an evidence tag, or one of the fixed values
listed below as unmeasured. Every number bound to a name in the package is
listed with its reason in `tests/fixtures/numeric_constants.py`, which a
unit test keeps complete: the module-level constants and the upper-case
class attributes. None of these is configurable. The upper-case class
attributes are listed below with their reasons, and so is every unmeasured
constant (a unit test checks that each unmeasured one is named here).

**Shape results; no run compared values.** These are candidates for the
experiment plan. They stay fixed because a setting already covers what a
user tunes, or because they act only in a narrow path. Module-level
constants, by where they act:

- Retrieval: the lexical search keeps at most `_MAX_LEXICAL_QUERY_TERMS`
  (150) terms of a query, and makes a query fuzzy only up to
  `_MAX_FUZZY_QUERY_TERMS` (10) terms, each expanded into at most
  `_FUZZY_MAX_EXPANSIONS` (10) (`opensearch_retriever.py`; the vector side
  embeds the whole query). The `structured` strategy's supporting passages
  (`structured_search.py`) are ranked among `supporting_chunks` x
  `_CITED_POOL_FACTOR` (2) cited and x `_SEARCHED_POOL_FACTOR` (10)
  searched ones (no graph-shaped question set to measure them on). A cut context text breaks at a space only within its last
  `_TRUNCATION_BACKOFF_RATIO` (0.2) (`token_manager.py`), and a follow-up
  rewrite reads each earlier answer's first `HISTORY_ANSWER_CHARS` (1000)
  characters (`memory_manager.py`).
- Answers: a streamed answer holds back at most `MARKER_LOOKAHEAD` (64)
  characters while the decline marker is ruled in or out
  (`abstention.py`), and a strategy label before a name holds at most
  `_LABEL_WORDS` (2) words (`model_output.py`).
- Ingestion: a description summary call reads at most `MAX_INPUT_TOKENS`
  (12,000), never under `_MIN_INPUT_TOKENS` (1,000)
  (`description_summarizer.py`); deduplication compares MinHashes of
  `DEDUP_MINHASH_PERMUTATIONS` (128) permutations over character
  `DEDUP_N_GRAMS` (3)-grams (`loader.py`); a one-line section of at most
  `_NOTHING_MARKER_TOKENS` (3) tokens reads as "nothing here"
  (`llm/langchain.py`); and an entity's plural form needs a stem of
  `_MIN_PLURAL_STEM` (3) letters (`entity_grounding.py`).
- Language detection (`domain/languages/`): the corpus sample is the first
  `SAMPLE_CHARS` (2,000) characters of the first `SAMPLE_DOCUMENTS` (20)
  documents, a sample of fewer than `_MIN_TOKENS` (10) tokens decides
  nothing, a corpus with under `_MINORITY` (0.2) of its text in the
  configured language's script is warned of, and a script decides the
  language over `_MAJORITY` (0.5) of it; the check names a language only when
  its words are `_FUNCTION_WORDS` (0.1) of the sample's; a `_SCRIPT_SHARE` (0.1) of Hangul or
  Kana makes a text Korean or Japanese, and a text of at least
  `_SHOUTED_WORDS` (3) capitalised words is read as shouted.
- `run-prompt-tuning` (`tuner.py`): evidence spans of about
  `_MAX_EVIDENCE_CHARS` (200) characters, at most `_MAX_EVIDENCE_SPAN_CHARS`
  (400; a sentence whose names lie further apart gives none); a schema draft lists at most `MAX_DRAFT_RELATIONSHIP_TYPES` (12)
  relationship types, and a pattern the examples state at least
  `MIN_PATTERN_SUPPORT` (2) times. Its output is a file you review.
- Evaluation only: an assertion's label needs over `PASS_THRESHOLD` (0.5)
  of its trials (`assertion_evaluator.py`), a closed-book score of
  `CLOSED_BOOK_KNOWN_SHARE` (0.5) marks a question the model knows
  (`comparison.py`), and AutoQ reduces claims in batches of `CLAIM_BATCH`
  (40) (`autoq.py`).

Class attributes:

- `BedrockLanguageModelFactory.DEFAULT_TOP_K` (50): Bedrock's `top_k`,
  sent only to an in-region model id (not an inference profile) that takes
  sampling parameters. At the default temperature 0 the model always picks
  its most likely token, so this value does not change the answer.
- `BedrockLanguageModelFactory.DEFAULT_THINKING_BUDGET_TOKENS` (2048): the
  reasoning budget of a Claude model before 4.6 (which takes
  `budget_tokens`, not an effort) when a call reasons without an effort,
  as the deprecated `RAGInput.enable_thinking` does. It equals the `low`
  effort's budget, and `RAGInput.effort` sets the budget per query.
- `TokenManager.CONTEXT_BUFFER_TOKENS` (512): held back from the context
  budget for the answer prompt's own text. `max_context_tokens` and
  `context_window_headroom_ratio` size that budget.
- `RagasEvaluator.BUFFER_TOKENS` (128): the margin kept when the RAGAS
  judge's contexts are cut to its token budget. It affects evaluation
  only.
- `PromptTuner.MAX_SAMPLE_CHARS` (8000), `MAX_EXAMPLES` (3) and
  `EXAMPLE_CHUNK_CHARS` (1200): how much of the corpus `run-prompt-tuning`
  profiles, and the count and size of the worked examples it writes. Its
  output is a `custom_prompts` file that you review and edit.

**Taken from the original library, derived or a guard:**

- `BedrockLanguageModelFactory.DEFAULT_TEMPERATURE` (0): MS GraphRAG's
  answer temperatures (`reduce_temperature` and
  `local_search_temperature` in its defaults) are 0 as well.
- The `structured` strategy's entity-link pool (`structured_search.py`):
  `link_candidates` x `_LINK_POOL_FACTOR` (3) hits, at least
  `_LINK_POOL_MIN` (10). Measured in December 2026 with 300 stored entity
  names of the MuSiQue index of the [Hybrid weights](#hybrid-weights) run
  searched as mentions (150 that a longer stored name contains, 150 at
  random): the exact name was the first hit in 78% and 85%, within 3 hits
  in 97% and 97%, and within the 10 the pool reads in 100% and 99.3% (one
  random name needed 20).
- `linking.SEED_RATIO_VECTOR_WEIGHT` (0.5): the equal hybrid
  weights that `search.local_search.seed_score_ratio` is read at.
- `BedrockRerankModelFactory.DEFAULT_TOP_K` (100): the default of
  `search.reranking.top_k`, which the one caller passes.
- `TokenManager.MIN_DERIVED_CONTEXT_TOKENS` (1024): the lowest context
  budget derived from a model whose output reservation fills its window.
  Without it the budget would be zero or less, and every section would be
  excluded.
- `LanguageModelInfo.BETA_1M_CONTEXT_WINDOW_SIZE` (1,000,000): the
  context window that `aws.bedrock.enable_1m_context` opts a model into.

**Operational or presentation only.** These do not change what is
retrieved or answered:

- Timeouts and connection pools: `BaseBedrockModelFactory.BOTO_READ_TIMEOUT`
  (330 s), `BOTO_CONNECT_TIMEOUT` (10 s), `BOTO_MIN_POOL_CONNECTIONS` (10),
  `BOTO_MAX_POOL_CONNECTIONS` (200), and `BedrockGuardrail.BOTO_CONNECT_TIMEOUT`
  (10 s) and `BOTO_READ_TIMEOUT` (30 s). Their code comments give the
  reasons.
- Batching, caches and memory: `OpenSearchClient.BULK_CHUNK_SIZE` (100),
  `TokenManager.COUNT_CONCURRENCY` (8),
  `OpenSearchRetriever.QUERY_EMBEDDING_CACHE_SIZE` (256),
  `OpenSearchRetriever._WINDOW_CUTS_REMEMBERED` (1024),
  `UsageCallbackHandler.MAX_UNSETTLED` (4096), `CacheManager.CHUNK_ITEMS`
  (1000) and `CacheManager.MAX_FILE_BYTES` (50 MiB).
- What a log line, an error or a chart shows:
  `S3CacheManager._MAX_REPORTED_FAILURES` (5),
  `NeptuneIndexer._PROGRESS_LOG_EVERY` (2000), and the interactive
  renderer's node sizes, edge widths and opacities, and layout extent
  (`InteractiveRenderer.NODE_SIZE_BASE` through `LAYOUT_EXTENT`).

## Reproducing a measurement

The same tooling runs any of these comparisons on your corpus or on
MuSiQue ([Benchmarks](../guides/benchmarks.md)):

```bash
# The benchmark corpus and dataset (downloaded at run time, never committed).
prepare-benchmark musique --output-directory bench/musique --limit 200 --seed 0
run-ingestion --source-directory bench/musique/corpus --config-path musique.yaml

# Two settings on the same index: run each config, then compare the saved runs.
run-eval --data-path bench/musique/eval_data.json --namespace musique \
  --search-strategy mix --repeats 2 --output-directory runs/base --config-path musique.yaml
run-eval --data-path bench/musique/eval_data.json --namespace musique \
  --search-strategy mix --repeats 2 --output-directory runs/vector --config-path vector.yaml \
  --baseline-results runs/base

# Pairwise LLM judge across strategies, on your own question set, as the
# sensemaking comparisons ran it (both split slots, every repeat).
run-eval --data-path my_questions.json --namespace musique --search-strategy global,drift \
  --repeats 2 --pairwise-judge --pairwise-mode differential --pairwise-repeats all \
  --config-path musique.yaml
```

The MuSiQue runs scored EM and token F1 on the extracted span with SQuAD's
official normalization (`evaluation.answer_span: extracted`,
`answer_normalization: official_squad`; the config is in
[Benchmarks](../guides/benchmarks.md)).

`--baseline-results` pairs each strategy with the earlier run of the same
strategy, `--from-results` rebuilds or re-judges a comparison from saved
answers without a model call, and `--fail-if` turns a delta into a CI gate
([Rebuilding, re-judging and gating a comparison](../guides/evaluate.md#rebuilding-re-judging-and-gating-a-comparison)).
Run at least two repeats, and read a difference as this page does
(*Significance* at the top): significant when its Holm-adjusted p over the
comparison's family of tests, as `run-eval` reports it, is below 0.05, not
when an unadjusted 95% interval excludes zero.

## Limits of the evidence

- **One corpus, one model family.** Every answer measurement ran on a
  single corpus, MuSiQue (English, multi-hop Wikipedia text, or a slice
  of it); the answers came from Claude models on Bedrock. A
  default that was n.s. here may matter on your corpus: measure it there.
- **In-sample selection.** The defaults chosen by a significant difference
  (`text_unit_ranking: ppr`, `entity_frequency_threshold: 20`, `iterative`
  in `auto`, reranking on, `similarity` over `membership`, among others)
  were chosen on the 200 MuSiQue questions and their gains are reported on
  the same questions; only `text_unit_ranking: ppr` was re-measured on
  questions held out from that choice (103, [The ppr
  strategy](#the-ppr-strategy)). Choosing the best of several arms also picks
  the noise that favoured it, so the other gains are likely smaller on new
  questions, and a default that won narrowly may not win at all. To choose your own without
  this bias, choose on one half of a prepared benchmark and report on the
  other ([Benchmarks: Tune and test halves](../guides/benchmarks.md#tune-and-test-halves)).
- **LLM judges.** Pairwise judges favour longer answers and, as measured
  above, their own model's answers and, judged in one slot order, the
  second answer. Read win rates with the position
  consistency, and prefer a judge that is not the answer model.
- **Embedded stores.** Latencies were measured on the SQLite stores, not on
  Neptune and OpenSearch, except the 90 s and 180 s timeouts, which come
  from real-AWS runs.
- **A partial graph in the first runs.** In the index the first runs
  measured (package at `f04ee50d`: answer style, the global evidence cap,
  the judge, gleaning's graph recall, LightRAG chunk picking and MMR, the
  retrieval switches and local report selection), 138 of 3,318 text units
  (4.2%) had no extraction (a model output the parser could not read).
  Every arm read the same graph, so those comparisons are paired, but
  their absolute scores are lower than a complete graph would give. A
  later run extracted those 138 units into a copy (0 units left without
  one, $13.93), and the gleaning answers, the PPR ranking, the `ppr`
  strategy, `iterative` and the summary tree were measured on that
  repaired copy.
- **Costs are upper bounds** when the prompt cache hit, and they use the
  dated list prices above.
- **Earlier answer prompts and run order.** The runs before 2026-11-07
  predate three changes to what a run with today's defaults does. Answers
  of every strategy but `global` and `drift` now cite their context with
  `[n]` markers (`search.citations`, since 2026-11-07): the measurements before
  2026-11-07 were written without them, from a context without numbered
  sections. The comparison in [Citations](#citations) found no difference
  on `local` and `mix` answers; `global` and `drift` answer without
  citations by default, as those measurements did. Community reports now follow an evidence-only prompt with data
  references, and split communities stay parents of their pieces (both since
  2026-11-07):
  the `global` and `drift` measurements read reports of the earlier prompt
  and hierarchy. And `run-eval` now answers a comparison interleaved
  (since 2026-11-07): these arms ran one after another (see *Latency* above), so a
  latency delta here carries the drift between them, which an interleaved
  run spreads over every arm.
- **The fenced answer-span prompt.** The answer-span prompt
  (`AnswerSpanExtractionPrompt`) has wrapped the answer in `<answer>` tags,
  with a line saying their content is data and not instructions, since
  2026-11-20 (a prompt-injection fence, which stays). The runs on this page
  predate it, and the span a model extracts moves with the prompt: the
  same saved answers, re-scored with a 3B local span model
  (`qwen2.5:3b-instruct`, 15 MuSiQue questions a split), read 0.08 EM lower
  with the fence (tune half 0.267 against 0.347, test half 0.133 against
  0.187). The shift was measured on that model only; compare EM and token
  F1 across the change only with it in mind, or score both sides with one
  prompt. `answer_contains` reads no span and does not move with it.
- **Unadjusted intervals.** The intervals of the runs before 2026-11-07
  are per metric, 95% each, with no correction for the several metrics and
  arms one run reads (the Holm adjustment `run-eval` reports came on
  2026-11-07): a single
  "significant" metric among many is weaker evidence than its interval
  alone suggests. Where a section says a Holm correction, it applied one
  by hand.
- **Settings no run compared.** The configuration reference lists every
  numeric default no run compared
  ([Defaults no run compared](../reference/configuration.md#defaults-no-run-compared)),
  from the evidence tag each one carries. Of them, `search.local_search.type_quota` (only its
  entity and relationship floors follow MS GraphRAG),
  `search.local_search.entity_candidates_per_focus`,
  `search.hybrid.normalization_window` and
  `search.iterative_search.max_bridge_entities` keep the values they were
  written with. The type quota decides what a short-chunk corpus's context
  holds (its type budgets never bound on MuSiQue), so it is the first to
  measure there. These depart from upstream with no run behind the
  departure:
  - `graph.community_detection.max_cluster_size` 20 and
    `max_report_context_tokens` 4000, against MS GraphRAG's 10 and 8000
    ([Design §4.3](../design/ingestion.md#43-communities-stages-10-11)). The
    size is kept for the report cost: on the index of 1,895 paragraphs 10
    makes 4,147 reports instead of 2,447. The budget is not: 8000 adds 9% to
    their input tokens there, about $0.44;
  - `search.drift_search.k_followups` 10 and `n_depth` 2, against MS
    GraphRAG's 20 and 3 (at most 27 model calls a query, against upstream's
    67);
  - `search.global_search.max_reports_per_level` 100, capped at
    `indexing.opensearch.max_query_size` - 1 (99 by default): `global` maps
    at most that many reports of a cut (or, under dynamic selection, of a
    step), the most similar to the query when the cut and every shallower
    one hold more, where MS GraphRAG maps every report of the
    `community_level` cut, batched by tokens. On the MuSiQue-200 evidence
    store, measured while the depth counted from the coarser root (before
    it counted from the first Leiden pass, as upstream's level), the root cut held 145
    reports and the depth-2 cut 201, so no shallower cut fit and every logged
    `global` query (202 of 202) mapped the 99 of the 201 most similar to it;
    every `global` result on this page ran with the default cap, not the
    whole cut. The root cut is the coarsest cut the step-down now reaches
    too, so it still would not fit; the depth-2 cut now holds other reports
    and is not re-measured (the store is a real-model build). No run has
    compared the cap with the whole cut.
