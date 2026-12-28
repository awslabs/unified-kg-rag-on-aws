# Evaluation (`run-eval`)

> 🇰🇷 한국어판: [evaluate.ko.md](./evaluate.ko.md)

`run-eval --data-path <dataset.json>` answers every question of a dataset and
scores the answers and their sources. Three evaluators need no LLM and cost
nothing (the default); two use an LLM judge. Several strategies (or `--repeats`) turn the run
into a paired comparison.

Every flag with its default: [CLI Reference](../reference/cli.md#run-eval).
What the result files hold, field by field, and how each evaluator scores:
[Evaluation output](../reference/evaluation-output.md). A public benchmark
as a corpus and a dataset: [Benchmarks](./benchmarks.md).

## Evaluators

`evaluation.enabled_evaluators` selects them (`run-eval --evaluators
a,b` for one run); the three LLM-free ones are on by default and skip a
query that lacks their dataset fields. The judges are opt-in: `ragas` makes
several judge calls per answer for its five metrics, `context_precision` one
per retrieved context (up to `evaluation.ragas_max_contexts`, 20), and needs
the `eval` extra; `assertion` needs assertions in the dataset. To add `ragas`:
`run-eval --evaluators answer_match,retrieval,graph_aware,ragas`, or list it
in `enabled_evaluators`. The `langchain` evaluator was removed (its
`correctness` repeated `ragas`' `answer_correctness`); a config that still
lists it, or sets `evaluation.langchain_metrics`, loads with a warning and
without it.

| Evaluator | LLM | Needs in the dataset | Main metrics |
|---|---|---|---|
| `answer_match` | no | `answer` (+ `answer_aliases`) | `answer_contains` (headline), `exact_match`, `token_f1` |
| `retrieval` | no | `reference_sources` | `hit_at_k`, `recall_at_k`, `ndcg_at_k`, `mrr` (k = `evaluation.retrieval_k`, default 5; a list adds `hit_at_<k>` and the like per further k) |
| `graph_aware` | no | `expected_entities` / `expected_relationships` | entity and relationship coverage (recall), in the answer and in the retrieved sources |
| `ragas` | judge | `answer` | `answer_correctness`, `answer_relevancy`, `context_precision`, `context_recall`, `faithfulness` |
| `assertion` | judge | `assertions` | `assertion_recall`, `assertion_contradiction_rate`, `negative_assertion_violation_rate` (opt-in) |

`answer_contains` reads the answer's first line, the one-sentence answer
the answer prompt asks for, not the support after it, which quotes the
context. The same rule reads every answer style; how it finds the first
line (lead-ins, headings, citation markers):
[Evaluation output: answer_match](../reference/evaluation-output.md#answer_match).

`assertion` is opt-in too (add it to `enabled_evaluators`): it checks each
answer against the item's assertions, `evaluation.assertion_trials` (default
3) judge calls per answer, and needs no extra; see
[Assertions, length control and a closed-book bound](#assertions-length-control-and-a-closed-book-bound).
The `ragas` judge needs the `eval` extra (`uv sync --inexact --extra eval`, [Install](../getting-started/aws.md#install));
without it `run-eval` stops before the first query with exit `2`, naming the
extra, even with `processing.ignore_errors: true`. The default, judge-free
run needs no extra. Any other enabled evaluator that cannot be built (no Bedrock
access for the judge, say) or rejects its configuration stops the run; with
`processing.ignore_errors: true` it is dropped and listed in
`run_manifest.dropped_evaluators`. Scoring starts after every answer is
generated, so an evaluator error never discards the run: the metric is
recorded as failed for that query (as is a judge reply without a usable
score, never 0), and `--max-failure-rate` decides the exit code.

How each one scores (the `ragas` context caps, `graph_aware` answer and
retrieved coverage, `retrieval` attribution and file matching,
`answer_match` phrase matching, the scored answer span and the
normalization): [Evaluation output: Evaluator details](../reference/evaluation-output.md#evaluator-details).
`retrieval`'s citation metrics (`citation_precision`, `citation_recall`)
judge a citation by its file: one that names a reference file counts whether
or not the passage cited supports the claim it is attached to, so they
measure relevance, not support.

## Eval data format

A JSON array of objects. Only `question` is required; `expected_entities` /
`expected_relationships` are needed only by `graph_aware`.

```json
[
  {
    "id": "q1",
    "question": "What are the main themes discussed in the documents?",
    "answer": "The main themes include AI, machine learning, and data processing.",
    "category": "general",
    "difficulty": "easy",
    "reference_sources": ["doc1.pdf", "doc2.txt"],
    "expected_entities": ["AI", "machine learning", "data processing"],
    "expected_relationships": [
      { "source": "AI", "target": "machine learning" },
      "machine learning -> data processing"
    ],
    "metadata": { "search_strategy": "global", "answer_aliases": ["AI and ML"] },
    "assertions": [
      "The documents discuss machine learning.",
      { "text": "The documents describe quantum hardware.", "kind": "negative" }
    ]
  },
  {
    "id": "q2",
    "question": "How do entities X and Y relate to each other?"
  }
]
```

- `assertions` (for the `assertion` evaluator): statements a good answer
  supports (a string, or `{"text", "kind": "positive"}`) or must not state
  (`"kind": "negative"`, a known hallucination, say), each with an optional
  `source` for a reviewer. Write them in the language the answers are in.
- Write `answer` and `metadata.answer_aliases` in the language the answer is
  in, which is the question's (the answer prompt answers in it), not the
  documents': `answer_match` reads the gold as a phrase in the answer, so the
  correct `The crisis was in 1997.` scores 0 against `1997년`. For a
  question asked in another language than the corpus, give the gold in the
  question's language or list each language's form as an alias
  (`"answer_aliases": ["Yun Chi-ho", "윤치호"]`); a `number` item
  (`metadata.answer_type`) is read as a number in any language. `run-eval`
  logs one WARNING naming the items whose golds are in another language
  than their question and none in its language (a Latin gold is left out:
  an answer in any script quotes a Latin name as written).
- Per-item `metadata` (e.g. `search_strategy`) overrides the CLI defaults for
  that question. `id` may also be given as `query_id`.
- `metadata.answer_type` says how `answer_match` reads a structured gold:
  `number` matches when the answer's first line writes the gold anywhere
  (digits, number words, Korean and Han numerals before a counter: `세
  곳`, `三社`, `两万亿元` (2×10¹²: 亿 after 万 multiplies it), a Chinese decimal that ends its number before 万 or 億, in an answer in any language as every Han
  numeral: `一点五万元`, `十点五万元`, not `一点一万二千元`, which is 12,000, and the financial forms in a well-formed sum only:
  `壹拾万元`, `金壱萬円`, `叁佰圆整`, not `大陆人` or `大陆元首`; 兆 is 10¹² where it can close an amount, before a
  counter, a numeral, kana, punctuation or the end (`3兆円`, `新台币3兆元`, `3兆美元`, `1兆2000億円`), and before
  another Han or Latin letter the prefix mega, so the number is the digits before it (`5兆瓦` is 5, `2.4兆赫` 2.4),
  except in a Japanese answer, where 兆 is never mega (`3兆回` is 3×10¹²); with no number before it, 兆 is a letter of
  a word and leads no number (`预兆三个` and `前兆三件` are 3); Korean 조 (10¹²) and 경 (10¹⁶) multiply as 억 does
  before a space, a unit or a particle (`3조 원`, `1.5조원`, `3조에`) and before another Hangul letter start a word, so
  the number is the digits before it (`3조각` and `3경기` are 3), and the article `제3조` is no number; a number written
  in digits ends in them or its multiplier, so the first letter of the next word is no digit of it (`3만 이상` is
  30,000, `8万兩` 80,000); list
  enumerators, citation markers and ordinals are no numbers), a gold of 0 when it states there is none and writes no number
  the question does not (which number is the count is the LLM judges' to
  read), `set` needs every one of
  `metadata.answer_items` (a list of strings) in the answer in any layout,
  and with `metadata.answer_candidates` (the names the answer picks from)
  no other candidate in the part that answers (the extracted span, or the
  first line and the list right after it, so a later `Delta is fourth` is
  no pick); `metadata.decline_is_correct:
  true` scores a decline as the right answer (a question about something
  the data does not hold). `prepare-benchmark structural` writes them
  ([Evaluation output: answer_match](../reference/evaluation-output.md#answer_match)).
  Known limits of the Han numerals: a 兆 ending the line is 10¹² (`带宽为100兆`, 100 Mbps, reads 10¹⁴) and one
  before a word that is no unit the prefix (`3兆的预算` reads 3) in an answer that is not Japanese; 亿亿 is not read (`一亿二千万亿元` reads
  220,000,000); 조 before a particle is 10¹² where it counts groups too (`2조로 나눴다` reads 2×10¹²); a space joins two amounts (`5万 3亿元` reads 5.0003×10¹², `2만 억원` 2×10¹²); and a run of financial
  forms with a decimal point is no sum, so a bare 万 left after it reads 10,000 (`壹点伍万元`).
  Digits glued to Thai, Lao or Khmer text, to an Arabic or Indic word after them or to a Hebrew, Arabic or Amharic
  proclitic before them are numbers too (`มีพนักงาน42คน`, `1964లో`, `ב-1990`), and a minus glued to a word of Chinese, Japanese or Thai is the number's sign (`增长率为-3.2%`,
  `気温は-5°C`), in a name too: the gold 19 does not match `新冠-19`. Korean writes a space before a sign, so a dash
  glued to Hangul is a hyphen (`코로나-19` states 19), and a sign after a space or at the start is kept (`-3억 원`).
  A dash between two numbers that write the same unit is a range (`2020年-2021年`, `3억-5억 원`), and so is one before a
  larger unit of the same measure (`2020年1月1日-2022年12月31日`, `6个月-1年`). So is one after a number's `%`, `°` or
  currency sign (`5%-10%`), and a tilde is always one (`3~5명` states 3 and 5). A punctuation mark separates two words
  or numbers with or without a space (`iOS、Android`, `42，2024年`), but one written inside a word does not: `US/Canada`
  is one word, so list it whole or as an alias.
- Mark a question the corpus cannot answer with
  `"metadata": {"answerable": false}`: no evaluator grades it; it counts only
  in `abstention_statistics`
  ([Run summary](../reference/evaluation-output.md#run-summary),
  [Unanswerable questions and declines](#unanswerable-questions-and-declines)).
- The file is validated before any query runs. A file that cannot be read,
  an empty or non-array dataset, a missing `question`, a duplicate id, a field
  of the wrong type (a non-list `expected_entities`, an `answer_aliases` that
  is not a string or a list of strings) or `metadata` the RAG chain rejects
  (an unknown `search_strategy`, or `filters` it refuses: a malformed value
  such as an empty list, or a key the item's strategy refuses, checked under
  every compared strategy in a comparison) stops the run with
  `Error: invalid evaluation dataset:`, the item index and id, and exit code 2.

## Unanswerable questions and declines

A RAG system that answers every question also answers the ones its corpus
cannot. To measure declining, mix questions marked `"answerable": false`
into the dataset (`prepare-benchmark musique --unanswerable N` builds such a
set, filtered so the corpus does not answer them:
[Benchmarks](./benchmarks.md#unanswerable-questions)) and run with
`search.abstention.mode: mark`, so the model's declines are detected
([Querying: declined answers](./query.md#declined-answers)). Then:

- A decline on an answerable question is a wrong answer: `answer_match`
  scores it 0 (no span extraction call) and records `abstained` in its report.
- An unanswerable question is graded only by whether the answer declined.
- `abstention_statistics` reports the decline `precision` (declines that were
  on unanswerable questions), `recall` (unanswerable questions declined) and
  `f1`, the `answerable` and `unanswerable` rates, and per `answer_match`
  metric `coverage` (answerable questions answered), `accuracy` (all
  answerable questions, declines as 0), `selective_accuracy` (the answered
  ones) and `overall_accuracy` (a correct answer or a correct decline, over
  both kinds). Read coverage and accuracy together: declining more raises
  selective accuracy and lowers coverage. Its counts are `completed`
  (answers that did not fail) = `abstained` + `answered` (not declined),
  and `failed`. A failed answer is no decline: it lowers recall, and on an
  answerable question it scores 0 in accuracy, so failing cannot pass for
  declining.
- A comparison (`--search-strategy a,b`, `--baseline-results`) pairs the
  declines too: `abstention/recall` (per unanswerable query, declined or
  not) and `abstention/precision` (declines on unanswerable questions over
  all declines, its interval from resampling the queries) sit with the
  metrics in `deltas_vs_baseline`, so
  `--fail-if abstention/recall:ci_high<0` gates a supported drop.
- Each saved result keeps `abstained`, `abstention_reason`,
  `context_sufficient`, `insufficiency_reason` and the strategy's run
  records (`strategy_records`: `iterative`'s rounds, stop reason and
  verdicts, `structured`'s plan and status), so a run can be analysed from its
  files ([Result files](../reference/evaluation-output.md#result-files)).
- With `mode: off` only the empty-context reply counts as a decline, so recall
  is a lower bound. `mark` changes the answer prompt: compare a `mark` run
  with an `off` run as two arms (run `off`, then `mark` with
  `--baseline-results` pointing at the `off` run's files).

## Examples

```bash
run-eval --data-path my_eval_data.json --config-path config.yaml

run-eval --data-path my_eval_data.json \
  --search-strategy global --search-type vector --config-path config.yaml

run-eval --data-path s3://my-bucket/eval/my_eval_data.json \
  --output-directory s3://my-bucket/eval/results/ --config-path config.yaml
```

Either path can be an `s3://` URI, so `run-eval` also runs as a one-off task on
the CDK stack ([After deploy](../../iac/README.md#5-evaluate-from-inside-the-vpc)).
Results are uploaded at the end with the `aws.s3.encryption` settings; a
failed upload exits non-zero and keeps the local files (path printed). S3 is
reached with the config's `aws.profile_name` / `aws.region_name`; the shell's
`AWS_PROFILE` / `AWS_REGION` fill them only when the config leaves them unset.
The principal needs `s3:GetObject` on the dataset and `s3:PutObject` on the
prefix.

Each `run-eval` writes into a subdirectory of its own of the outputs
directory, `run_<timestamp>_<id>` (`evaluation.run_subdirectories`), and each
run in it `evaluation_{results,reports,summary}_<strategy>_<timestamp>.json`
(without `<strategy>` when the queries used several; find the latest run by
modification time, `ls -t`, since names of different strategies do not sort by
time). The summary holds the per-metric
statistics, scored/failed/skipped counts, abstentions, rerank and guardrail
counts and a run manifest that records what was measured, so two runs can be
compared: [Evaluation output](../reference/evaluation-output.md). The
console prints the same summary; the failure budget
(`--max-failure-rate`) applies to every run. It counts the answers that
went out degraded as well as those that failed: queries whose rerank call
failed (a throttled rerank model keeps the fused order; counted over the
queries reranking was attempted on) and answers whose retrieval absorbed a
step failure (`degraded_queries`, per step in `degraded_step_counts`; under
`processing.ignore_errors` a failed query translation or entity or keyword
extraction, auto's router and the follow-up rewrite too), so at the default 1.0 a run whose
every rerank call failed exits 1, and `--max-failure-rate 0.05` fails one
where more than 5% did. A comparison names each run's rerank failures and
degraded answers with their rates, and warns louder (`NOT COMPARABLE AS
IS`) when those rates differ between the compared runs beyond chance (the
lowest against the highest, two-sided Fisher's exact p below 0.05), since
its deltas then measure the failures too; a difference within chance (1/40
against 0/40, say) gets a note with its p-value instead. Reranking that is off or could not be built
(`disabled`, `unavailable`) is no failed call.

## Comparing strategies

`run-eval --search-strategy local,mix,global --repeats 3` answers and scores
the same queries with each strategy, `--repeats` times each (the listed
strategy overrides a per-item `search_strategy`; list them in one flag, as a
second `--search-strategy` is a usage error), saves every run's files and
adds `evaluation_comparison_<timestamp>.json`, with a `.csv` (one row per
strategy, measure and query) and a `.md` (the tables, gates and warnings, for
a pull request or a CI job summary).

How to read it:

- **Paired deltas.** `deltas_vs_baseline.<s>.<metric>` pairs each strategy
  against the first one listed, over the queries both scored: `mean_delta`,
  a 95% paired bootstrap interval (`ci_low`/`ci_high`) and
  `wins`/`ties`/`losses`, each query averaged over its repeats first.
  Questions linked by a shared sub-question (`metadata.question_group`,
  written by `prepare-benchmark musique`) are resampled as groups, since
  they are not independent ([Benchmarks: Tune and test halves](benchmarks.md#tune-and-test-halves)). A
  failed answer scores 0 where the other side scored, so failing cannot
  help a strategy. The tables print each delta's `pairs` and `unpaired`
  queries: a judge that could not score a query leaves it unpaired, and
  different counts per strategy are warned about.
- **When a difference counts.** Declare one metric in advance, the primary
  metric (`--primary-metric`, `evaluation.primary_metric`; default
  `answer_match/answer_contains` when answers are scored): its delta is
  adjusted only over the compared strategies. Every other metric is a
  secondary one, Holm-adjusted over all of them (and the cost measures over
  theirs): `adjusted_p_value` below 0.05 is a difference that survives the
  many deltas read, and the tables print it as `Holm p` (each family reads
  enough Monte Carlo resamples for its size, at least 20 x tests / 0.05,
  so a comparison of many strategies and arms can still reject;
  `evaluation.resamples` sets the base, 2,000); read `ci_low` /
  `ci_high` (unadjusted) or `adjusted_ci_low` / `adjusted_ci_high`
  (simultaneous over the family) for its size. Ten metrics read unadjusted
  show a difference on noise in 30-40% of comparisons of one
  configuration with itself. A comparison says what it could detect: each
  delta's `mde` (and `adjusted_mde` over its family) is the smallest
  difference the run finds with 80% power, and with repeats its `variance`
  splits between questions and repeats; one line under the table states it
  for the primary metric ("this run detects differences of about 0.106 or
  more ...; twice the repeats would detect about 0.100 and twice the
  questions about 0.075", on 70 MuSiQue questions at 2 repeats). When every
  pair tied there is no spread to estimate it from: the `mde` is null and
  the line says so. A difference under the `mde` that is not significant is
  not shown to be absent: more questions narrow it more than more repeats.
  Run the same configuration twice to see your noise floor.

  Which metrics decide "is strategy X better here" (the rest are
  descriptive, and still Holm-adjusted as secondary):

  | Dataset carries | Decide on |
  |---|---|
  | Gold answers | `answer_match/answer_contains` (the primary metric: free of the span model's noise), `retrieval/recall_at_k`, `retrieval/citation_recall`, and the cost (`usage/cost_usd`, latency) |
  | Assertions only | `assertion/assertion_recall` and the pairwise judge |
  | Unanswerable items | `abstention/recall` |

  Exact match and token F1 on extracted spans are for comparison with
  papers, not decisions (they carry the span model's noise); `graph_aware`
  applies only with expected entities. The diagnostics `answer_length` and
  `attributable_fraction` describe the answers and are tested in no family.

  `deltas_by_category` splits the deltas by dataset `category`;
  its intervals are not corrected for the many categories and metrics read,
  so treat a lone excluded 0 among many as exploratory. With
  `--closed-book`, `deltas_by_closed_book` splits them the same way into the
  questions the answer model gets right without retrieval in at least half
  of the arm's repeats (`known`, on the primary metric; on a graded metric
  such as token F1, a mean of at least 0.5; a failed answer counts 0) and
  the rest (`unknown`): the unknown ones show what retrieval adds, where a
  pooled delta can hide it. Exploratory and unadjusted too.
- **Pairwise judge.** `--pairwise-judge` adds the GraphRAG / LightRAG
  head-to-head LLM judge (comprehensiveness, diversity, empowerment,
  directness), each pair judged in both orders; read `candidate_win_rate`
  next to `position_consistency` and the win rates per answer-length bucket
  (`length`): LLM judges prefer the longer answer, so a win rate that rises
  with the length ratio is length, not quality. Each criterion has a
  sign-flip `p_value` against a 0.5 win rate, and the criteria of every
  compared strategy form one Holm family (`pairwise`), so read
  `adjusted_p_value` (`Holm p` in the report) for whether a win counts.
  `--pairwise-mode differential` judges only what differs between the
  answers (below). It judges the first repeat's answers; `--pairwise-repeats
  all` judges every repeat (its calls times `--repeats`), averaging each
  query's repeats before the queries.
- **Cost and latency.** `cost.strategies.<s>` and `cost.deltas_vs_baseline`
  give the answers' calls, tokens and latency per query, paired like the
  metrics; a failed answer counts with what it spent before failing. Per
  strategy also `embedding_calls_per_query` and
  `embedding_input_tokens_per_query`, and with `observability.enabled`
  `stage_latency_seconds`: per span name (`kg_rag.retrieve`, `chat <model>`,
  ...) the answers that opened it and their seconds in it, mean, p50 and
  p95 (the run summary has the same block). Overlapping spans each count,
  so the stages can add up to more than the latency.
- **Run order.** The runs are answered interleaved by default
  (`--run-order interleaved`, `evaluation.run_order`): each query by every
  strategy and repeat before the next query, their order reversed on every
  other query, so a service that slows down over the run, or caches the
  first runs warmed, do not show up as latency deltas
  ([measured](../concepts/defaults-and-evidence.md#how-the-measurements-were-run)). `--run-order sequential` answers one run after another, keeps
  the finished runs when stopped part-way, and warns that its latency
  deltas measure time too; so does a comparison of runs from separate
  invocations (`--from-results`, `--baseline-results`).
- **Repeats.** Each repeat extracts the query's entities and keywords again
  (`--repeat-extractions resample`, `evaluation.repeat_extractions`), so
  `repeat_stdev` includes the extraction's noise; it costs that fast-model
  call once per query and repeat. The strategies and arms of one repeat
  share the extraction, so their deltas compare retrieval on the same
  keywords: those that ask together share the call in flight (the first
  pays, the others count a cache hit; under ABBA the payer alternates).
  `reuse` extracts once for every repeat.

Every field, the failure and fill rules, the warnings and what the cost
counts: [Evaluation output: Comparison](../reference/evaluation-output.md#comparison).

No model prices ship with the package. For a USD estimate, fill in the
current [Amazon Bedrock prices](https://aws.amazon.com/bedrock/pricing/) of
your region, per million tokens, keyed by the model id the usage records
name (`usage.by_model`; an inference profile id such as `global.<model>` when
the factory resolved one; a bare id, or one profile's entry, prices every
profile of the model). Price each profile you run: Amazon Bedrock bills a
geographic profile (`us.`, `eu.`, `jp.`) about 10% above `global.`, so a
`global.` price alone under-prices a run on a geographic profile. The same `models.prices` prices the console's answers
and dashboard, and an ingestion run's estimate and budget
([Ingest: Run budget](./ingest.md#run-budget-and-cost-estimate)). Answers that used a model without a price get no
estimate, and the comparison warns. `input_tokens` includes the prompt-cache
reads and writes; give their rates (`cache_read_per_million_tokens`,
`cache_write_per_million_tokens`) and they are priced apart, otherwise at
the input rate (an upper bound for reads, which cost a twentieth to a tenth
of input on Claude, and a lower bound for writes, at 1.25 x input on Claude
and on GPT-5.6 and later, which write every prompt of 1,024 tokens or more).
A write to the 1-hour cache (`aws.bedrock.query_prompt_cache_ttl:
1h`; usage `cache_write_1h_input_tokens`, part of the writes) is billed at
its own rate, `cache_write_1h_per_million_tokens` (2 x the input price on
Claude, against 1.25 x for a 5-minute write); without it, at the write
rate, a lower bound. The rerank model is priced too, per thousand search units (usage
`rerank_search_units`: one per rerank request of up to 100 documents, where
Amazon Bedrock bills a document of more than 500 tokens, the query included,
as several: a default 1,200-token chunk (~4,800 English characters) is about
three; the tokens are the script-aware estimate, so the count can differ from
the bill by a unit; set 0 for a local cross-encoder):

```yaml
models:
  prices:
    "global.<answer-model-id>":
      input_per_million_tokens: 0.0
      output_per_million_tokens: 0.0
      cache_read_per_million_tokens: 0.0
      cache_write_per_million_tokens: 0.0
    "global.<fast-model-id>": {input_per_million_tokens: 0.0, output_per_million_tokens: 0.0}
    "<rerank-model-id>": {per_thousand_rerank_search_units: 0.0}
    "<embedding-model-id>": {embedding_per_million_tokens: 0.0}
```

Embedding requests are counted apart from the model calls
(`embedding_calls`, and `embedding_input_tokens`: Titan's own count, else
the script-aware estimate, `embedding_estimated_calls`) and priced when the
embedding model's entry sets `embedding_per_million_tokens`; without one
they are left out of the USD and the comparison names the model, so a price
list written before keeps pricing the rest.

The estimate covers the calls the usage records: botocore's resent requests
(`request_retries`), failed calls (`failed_calls`) and the warm-up queries
are not priced, so CloudWatch's invocation count and the bill can run a
little higher (measured:
[Usage records against the bill](../concepts/defaults-and-evidence.md#usage-records-against-the-bill)).

## Configuration arms

`--arm NAME=overlay.yaml` compares configurations, not only strategies: the
arm answers the same dataset with the run's configuration under the
overlay, a YAML mapping merged over it, as a chain of its own, with every
`--search-strategy`, interleaved with the base runs. Repeat the flag for
more arms; `,namespace=NAME` queries another index namespace with the arm
(one ingested with other settings, say). The same corpus and settings under
another namespace are another build, not a copy (its summary tree and some
descriptions differ: [Scopes and namespaces](../concepts/scopes-and-namespaces.md#source-scope)),
so the A/A noise floor is an arm on the same namespace.

```bash
# Rerank off against on, and an A/A copy for the noise floor.
printf 'providers:\n  rerank:\n    kind: none\n' > norerank.yaml
: > aa.yaml
run-eval --data-path eval.json --search-strategy local,mix --repeats 2 \
  --arm norerank=norerank.yaml --arm aa=aa.yaml --config-path config.yaml
```

- Its runs are labelled `<strategy>@NAME` (`local@norerank`) in the files
  and the comparison, and each is compared with the same strategy's base
  run, so its deltas measure the overlay; the base strategies compare with
  the first as usual. The arms' deltas are Holm-adjusted in families of
  their own (`arm_primary`, `arm_secondary`, `arm_cost`, `arm_pairwise`),
  apart from the strategies' against the first: the two answer different
  questions.
- The overlay is validated like a config file (an unknown key stops the
  run, exit 2, unless `--allow-unknown-keys`), and the relative paths it
  sets (SQLite stores, seed graphs, a schema file) resolve against its own
  directory; the ones it leaves are the run's, so an arm reads the run's
  stores. Its `evaluation` section and
  `models.roles.evaluation` / `answer_span` are ignored with a warning,
  since every arm is scored as the base runs are: an unset LLM judge is
  chosen over the answer models of the base runs and of every arm (one
  that wrote none of them when there is one) and pinned before the arms
  are built, and the answer-span extractor is the run's.
- A comparison whose runs were scored with different LLM judges, judge
  efforts or ragas embedding models (an arm that changes
  `models.embedding`, `--baseline-results` or `--from-results` runs of
  other invocations) warns that its judged deltas measure the judges too.
- The run manifest records each arm run's `arm` (name, overlay path and
  sha256, namespace; a run saved before this release names it `suffix`) and `compared_runs`, so `--from-results` rebuilds the
  same pairs. A comparison whose runs differ in whether their answers cite
  (`search.citations`, resolved for each run's strategy, which the manifest
  records as `citations.strategies`) warns that the answer prompt differs
  too: `global` and `drift` do not cite by default, so they warn against
  the other strategies unless the map sets them alike.
- Likewise, a comparison whose runs answered with different answer prompts
  (`search.answer_prompt_style`, resolved for each run's strategy, which the
  manifest records as `answer_prompt_style`) warns that its deltas measure
  the prompt as well as the strategies: a comprehensive answer is a
  multi-paragraph markdown answer, a concise one a direct sentence.
  `global` is comprehensive by default, so it warns against the other
  strategies unless the map sets them alike. A run saved before the style
  was recorded is unknown, named in one warning. The scores are unchanged.
  Both warnings read an `auto` run, whose routes may differ, by its whole
  map: two `auto` runs warn unless their maps are equal, and the warning
  names each map (`per strategy (global comprehensive, else concise)`).
- An arm retrieves on the base runs' query extractions (the translation,
  entities and keywords, one call each per question) when its overlay
  leaves them alone; one
  that changes the extraction's model, the default tier's effort,
  `search.output_ceilings.query_extraction`,
  `models.default_max_output_tokens`, the LLM provider (kind, `base_url`,
  temperature, output cap, context window), the Bedrock region or sets
  `search.query_extraction_cache_size: 0` extracts on its own.
- An arm whose configuration, once merged, equals the run's (cache sizes
  aside: `search.query_extraction_cache_size` and
  `search.token_manager.token_count_cache_size`) on the run's own index is
  an A/A arm: an empty overlay (`aa.yaml` above), one holding only the
  ignored `evaluation` section, or one setting the run's own values. Its
  deltas are the noise floor of each metric for this dataset and repeat
  count. `,aa=true` (or `aa=false`) declares it either way. The manifest
  records it (`arm.aa`), the comparison lists it under `arm_roles` (`aa`)
  and the report, the terminal and the console mark it "(noise floor)"; it is left out of every Holm
  family and of the `--fail-if` gates, as the closed-book arm is, so it
  does not widen the other tests' adjustment or fail the run. It shares
  the base runs' extractions, so that floor leaves out the extraction's
  noise; an A/A overlay of `search: {query_extraction_cache_size: 0}`
  extracts on its own and includes it, at one extra extraction call per
  question and repeat.
- Hybrid against one of its sides: an arm whose overlay sets
  `search: {search_type: lexical}` (or `vector`) answers with that search
  where the base runs fuse both, in one paired, interleaved run; a
  `--search-type` given to `run-eval` sets every run's and every arm's.
- Each arm costs what a strategy costs (its answers and warm-up), times
  the strategies listed.

## Choosing settings on one half, reporting on the other

Settings chosen on a dataset and reported on the same dataset look better
than they are: picking the best of several runs also picks the noise that
favoured it. `prepare-benchmark` labels every row with a half,
`metadata.split` `tune` or `test` (the parity of the SHA-256 of its
question id), and `--split` answers one half, so you choose on `tune` and
report on `test`:

```bash
run-eval --data-path bench/musique/eval_data.json --split tune \
  --search-strategy local --arm norerank=norerank.yaml --config-path config.yaml
run-eval --data-path bench/musique/eval_data.json --split test \
  --search-strategy local --arm norerank=norerank.yaml --config-path config.yaml
```

The manifest records the half (`dataset.split`) and how the dataset was
drawn (`dataset.prepared`, from `prepared.json`), and runs of different
halves are warned about as different datasets. Your own dataset needs
`metadata.split` on every row; the recipe and its limits:
[Benchmarks: Tune and test halves](./benchmarks.md#tune-and-test-halves).

## Assertions, length control and a closed-book bound

Open-ended (global) questions have no gold answer, and a pairwise judge
prefers the longer answer. Three opt-in tools measure around both; none
changes a default until a measured experiment decides
([Design: §9.3](../design/evaluation.md#93-length-controlled-judging-assertions-and-the-closed-book-arm)).

1. Generate questions and assertions from your own corpus, in the style of
   Microsoft BenchmarkQED (its code is MIT; none of its data is used):

   ```bash
   prepare-benchmark assertions --source-directory corpus/ \
     --output-directory bench/assertions --questions-per-class 10 \
     --config-path config.yaml
   ```

   It writes `eval_data.json` with questions in five classes (`category`:
   `data_local`, `data_global`, `data_linked`, `activity_local`,
   `activity_global`), assertions for the three data classes,
   `text_units.jsonl` (the text every assertion cites, with file and
   offsets: review the assertions against it before you trust the set) and
   `generation_report.json` (seed, models, drops, usage). It calls the
   evaluation model (`models.roles.evaluation`) three to four times per data
   question plus once per cluster and per activity question, and embeds at
   most `--max-units` text units; it prints the calls and tokens it spent
   (and a USD estimate with `models.prices`). The questions and
   assertions are in `--language` (default
   `processing.translation.source_language`). The same seed and the same
   model replies give the same files. A failed call drops its item (counted
   in the report); a run that generates no question writes nothing and
   exits 1 naming the drops, and a model server it cannot reach stops it
   at once. It ends with the `run-eval` line that scores what it wrote
   (`Score: run-eval ... --evaluators ...,assertion`, and
   `--pairwise-judge` over two strategies when activity questions carry
   nothing else to score); a `run-eval` whose evaluators leave items
   unscored says so in one WARNING (`Unscored answers: 12 of 20 items
   carry assertions and the assertion evaluator is off ...`).
2. Score the answers on the assertions and judge them without length bias:

   ```bash
   run-eval --data-path bench/assertions/eval_data.json \
     --search-strategy global,mix --pairwise-judge --pairwise-mode differential \
     --closed-book --config-path config.yaml
   ```

   - Items with assertions and no gold answer can only be judged: when
     the evaluators are left at their defaults (no `--evaluators`, no
     `evaluation.enabled_evaluators`), the run adds the `assertion`
     evaluator for them and says so in a WARNING; set the evaluators to
     choose them yourself.
   - `assertion_recall` is the share of an item's positive assertions the
     answer supports (an assertion counts when more than half of its trials
     say so), `assertion_contradiction_rate` the share it contradicts and
     `negative_assertion_violation_rate` the share of negative assertions it
     states. A judge failure leaves the metric failed, never 0. Gate on it
     like any metric: `--fail-if "assertion/assertion_recall:ci_high<-0.02"`.
   - `--pairwise-mode differential` asks the fast tier
     (`models.roles.pairwise_overlap`) for the statements both answers make
     and those only one makes, then judges the unique ones only. The split
     reads the answers in a slot order and a split model favours one slot
     (an A/A pair won 0.645 with the candidate always second, 0.52
     swapped), so each pair is split both ways, each split judged in both
     orders, and the win rate averages the two; `slots` reports the win rate
     per slot and their difference (`slot_effect`, the "Split slot effect"
     table), which should sit near 0. Two fast calls and four judge calls
     per pair. That call's output limit is
     `models.default_max_output_tokens` above the thinking budget of the
     effort it runs at (`evaluation.judge_effort`, else the fast tier's), so
     a higher effort leaves the copied statements as much room.
   - `--closed-book` adds the `closed_book` arm: the answer model answers
     every question with no retrieval. A strategy that does not beat it
     measures what the model already knows. The comparison marks it "(no
     retrieval)" and gates skip it; its retrieval and context metrics score
     an empty source list.

## Rebuilding, re-judging and gating a comparison

`run-eval --from-results <dir|files>` rebuilds the comparison from the files
earlier runs saved (`evaluation_results_*` with the `evaluation_reports_*`
and `evaluation_summary_*` next to them; `evaluation.save_detailed_results:
true`, the default; a directory is read with its run subdirectories) without
answering a query or opening a store. The runs
are grouped by strategy and compared in the order the oldest run listed them
(`--search-strategy` picks and orders them instead), so a comparison that was
stopped part-way is finished by running only the missing strategies into the
same directory, with the same `--repeats`, and rebuilding: its deltas are
those of an uninterrupted run. That needs `--run-order sequential`, which
saves each run as it finishes: an interleaved comparison finishes all its
runs together, so one stopped part-way saved none. A strategy whose runs were all lost runs again
with `--repeats N`; one with some repeats saved runs only the missing ones
(`--repeats` of the difference, rebuilt with `--pool-runs`, below), or
delete its partial files and run all N.

```bash
# Stopped during naive (run with --run-order sequential --repeats 3): run it
# alone into the same directory with the same --repeats, then rebuild from
# both run subdirectories.
run-eval --data-path eval.json --search-strategy naive --repeats 3 --output-directory out/
run-eval --from-results out/ --output-directory out/

# Re-judge the saved answers with another judge model (no answer call).
run-eval --from-results out/ --pairwise-judge --judge-model <judge-model-id>

# Re-score the saved answers with this version's evaluators (and a
# regenerated dataset's golds), saved as new runs in --output-directory.
run-eval --from-results out/ --rescore new_eval.json --output-directory rescored/

# CI: compare this run with an earlier one and fail on a supported regression.
run-eval --data-path eval.json --search-strategy local \
  --baseline-results ci/previous/ --output-directory ci/current/ \
  --fail-if "answer_match/token_f1:ci_high<-0.02" \
  --fail-if "usage/total_tokens:mean_delta>500"
```

- **A kept record.** A record rebuilds without the config it ran with:
  with no `models.prices`, the comparison prices with those the saved
  comparison (`evaluation_comparison_*.json` beside the runs) recorded in
  `cost.prices` (other `models.prices` price it, with a warning that its
  USD moves), and its files may be kept gzip-compressed
  (`evaluation_results_*.json.gz`, any of the three; a run kept in both
  forms is read once). The 2026-12-04 record, its results gzipped,
  rebuilds its comparison with every one of its 1,941 numbers equal.
  `scripts/pack_evidence_record.py` packs such a record as one
  `<name>.tar.gz` (the runs, the comparison and a `record.json` index;
  public benchmarks only), the form the published evidence records take
  ([Defaults and evidence](../concepts/defaults-and-evidence.md#how-the-measurements-were-run)).
- **Pooling.** The saved runs of one strategy are its repeats only when
  one `run-eval` answered them with the same settings. Runs of one strategy
  from several invocations (several `run_id`s; for runs saved before it was
  recorded, more runs than their `--repeats`) or with other settings (query
  flags, configuration hash, code, index or answer model) are refused
  (exit 2): point at one run subdirectory or list the result files, or give
  `--pool-runs` to pool them anyway (a warning names what they mix).
- **Re-judging.** `--pairwise-judge` with `--from-results` judges the saved
  answers again; `--judge-model` sets the judge model for the run.
- **Re-scoring.** `--rescore` scores the saved answers again with this
  run's evaluators (`--evaluators`, `evaluation.answer_span`, the citation
  metrics, the judges, which are called again) instead of comparing the
  scores they hold, against the golds saved with each answer, or with
  `--rescore DATASET` that dataset's (by query id, the same questions).
  The re-scored runs are saved in this run's directory; their manifest
  keeps what answered them and records the re-score (`rescored`). Under
  `answer_span: extracted`, a run whose spans were extracted with this
  run's span model, effort and span prompt (`answer_scoring`) is scored on
  its saved spans, with no span call: the span model's spans vary between
  calls (re-extracting 560 answers with the same settings moved 19 exact
  match and 42 token F1 values and turned a token F1 delta significant), so
  exact match and token F1 on extracted spans carry that noise and
  `answer_contains` does not. Another span setting extracts them again,
  with a WARNING.
- **Exporting to Amazon Bedrock Evaluations.** `--export bedrock-rag`
  with `--from-results` also writes each saved (or re-scored) run as the
  JSON Lines dataset of a retrieve-and-generate RAG evaluation job that
  brings its own inference responses
  (`bedrock_rag_<strategy>_<stamp>.jsonl`; the JSON result lists them in
  `files.exports`): per answered question the question, the gold answer
  when there is one, the answer, the answer model and the passages it
  read, named by their source ids, under the knowledge base identifier
  `unified-kg-rag:<strategy>`. A failed or empty answer is left out. One
  job evaluates one file; the export calls no model and no AWS API.
- **A baseline run.** `--baseline-results` compares each strategy with the
  same strategy of an earlier run (`baseline:<strategy>`). Run it with the
  same `--repeats`; each run is saved in a run subdirectory of its own, and
  a baseline directory holding several invocations of one strategy is
  refused like `--from-results` (`--pool-runs`).
- **Scoring must match.** Runs whose exact match and token F1 read the
  answer differently (`evaluation.answer_span`, `answer_normalization`) are
  refused (exit 2) before any answer is generated; runs of different
  datasets are warned about and pair on their shared query ids.
- **Gates.** `--fail-if <measure>:<stat><op><value>` (repeatable) exits 1
  when a compared strategy's paired delta meets the condition;
  `ci_high<-0.02` fails only on a regression the query sample supports. A
  strategy with no delta of the measure fails too, and so does a delta over
  fewer than 10 paired queries (one pair gives a zero-width interval; under
  about 30 the bootstrap interval is too narrow, excluding 0 on noise in up
  to 8-12% of runs instead of 5%), or a
  metric the judge failed to score on different numbers of the two sides'
  answers (`strategies.<s>.failed_metrics`; those queries are unpaired). It
  needs two strategies or `--baseline-results`.
- **How many gates.** Each gate on each compared strategy is its own test:
  a `ci_high<0` gate breaches on noise alone in about 2.5% of runs, so with
  k compared strategies and m such gates a clean change fails up to
  k × m × 2.5% of the time (3 strategies × 4 gates: up to 30%). Gate a few
  measures chosen in advance, with a margin (`ci_high<-0.02`, not `<0`), or
  gate on the adjusted statistics, which account for the strategies and
  metrics compared: `--fail-if "answer_match/token_f1:adjusted_ci_high<-0.02"`
  (also `adjusted_ci_low`, `p_value`, `adjusted_p_value`).

The full rules (what each warning compares, when a cost gate fails):
[Evaluation output: Rebuilding and gating rules](../reference/evaluation-output.md#rebuilding-and-gating-rules).

## Golden metrics (the CI regression gate)

A change to a default, a fusion rule or the graph build can lower retrieval
quality and still pass every unit test. The `golden-metrics` CI job catches
that without a model or AWS: it ingests the repository's synthetic corpora
on the embedded SQLite stores with deterministic fake models and runs
`run-eval` with every strategy and every `--search-type` (`hybrid`,
`lexical` and `vector`), scored by the LLM-free evaluators only
(`retrieval`, `answer_match`, `graph_aware`). Each score, and each answer's
fingerprint, must equal the committed baseline,
`tests/fixtures/golden_metrics.json`.

- **Data.** The `structural` benchmark (`prepare-benchmark structural
  --size small --seed 0`, generated at run time, 42 questions), a deep
  variant of it and the English, Korean, Japanese and Chinese bridge
  questions of `tests/fixtures/bridge_corpus.py` (one each; only the
  passage citing both facts' people answers it). The deep case is the
  `medium` world (128 text units, 88 entities) with communities split over
  5 members, so the community hierarchy has depths -1 to 2 and the RAPTOR
  tree two levels with more leaves than a tree search reads. It runs the
  first question of each template and split (24) under `hybrid`. The
  incremental case builds the same world with gleaning on (2 rounds; on
  the first vendor's text units round 1 adds a product and round 2 fails,
  so they keep their ungleaned extraction), takes `min_cut_depth` off the
  stored reports (as 0.3.0 wrote them), then runs one incremental ingestion
  that adds 12 vendor documents (four clusters, two coarser communities),
  edits two documents and deletes one, and answers the same 24 questions
  under `hybrid`: the delta merge, the removal's strip and report refresh,
  and global search on reports of two releases.
- **Models.** `FakeOllama` answering with the console demo's responder:
  extraction finds the corpus' names, the answer is the context sentences
  that share the most words with the question. The steps of a strategy's
  own path answer from the question too: LightRAG's high-level keywords are
  the question's words besides the names it gives, a report's relevance
  rating counts the question's words it has, the iterative controller asks
  for the next entity its best context sentences name until it searched
  it, and DRIFT's primer and actions each follow up one such entity. No
  answer is chosen with the expected one in view. Embeddings hash words and
  Hangul, Kana and Han bigrams. The reranker is off, so the ranking scored
  is the retrieval's own.
- **Fingerprints.** The retrieval metrics are near 1.0 for most strategies,
  so a mean can stay put while the ranking or the context changes. Each
  answer is therefore also pinned: a digest of the ranked sources and one
  of the context read and the answer written. A failure names the
  question and which of the two moved.
- **Settings off by default.** The deep case runs `global` twice more: with
  `search.global_search.use_dynamic_selection` on, and with
  `max_reports_per_level` 4, which makes the cut step down to the coarser
  level above depth 0. The incremental case runs that capped `global` too,
  which must stop at depth 0 there.
- **Splits.** The gate compares the structural benchmark's `test` half and
  the whole of the unsplit bridge set. The `tune` half's differences are
  printed and never fail the job: it is for development (see
  [Choosing settings on one half](#choosing-settings-on-one-half-reporting-on-the-other)).
- **Exact equality.** The run is deterministic: the same scores came out
  under different `PYTHONHASHSEED` values, on 1, 2 and 8 cores, and with
  OpenBLAS forced to its AVX2 kernels. The source scope is fixed, so
  document ids, and the order of tied scores, do not depend on the
  temporary directory. Any difference is a change in the pipeline, so no
  tolerance applies.
- **What it does not measure.** Answer quality: the fake answers are
  extractive. A change of prompt shows up only in a real-model run. Nor
  what no answer reads: the rebuild reasons, and the notes a killed run
  leaves for its resume (the crash and kill tests,
  `tests/integration/test_ingestion_crash.py`, pin those).

Run it locally (about four minutes on one core; `-n` spreads its 22 tests,
one per case, search type and split):

```bash
GOLDEN_METRICS=1 uv run pytest tests/integration/test_golden_metrics.py -n 4
```

When the change is intended, regenerate the baseline and commit it with the
change. The script prints every score that moved, and the baseline's diff
shows them in the pull request:

```bash
uv run python scripts/gen_golden_metrics.py
```

Regenerate it only when you mean the change; never regenerate to make a
failing job pass without reading the diff.
