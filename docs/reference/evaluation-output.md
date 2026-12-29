# Evaluation output

What `run-eval` writes: the result files and their names, the summary of a
run and its run manifest, the per-query reports, every field of a
comparison, the rules a rebuilt or gated comparison follows, and how each
evaluator scores. Running an evaluation, the dataset format and reading a
comparison: [Evaluation](../guides/evaluate.md). Every flag:
[CLI Reference](./cli.md#run-eval).

## Result files

Each `run-eval` invocation writes into a subdirectory of its own of the
outputs directory (`--output-directory`, else `evaluation.outputs_directory`),
named `run_<YYYYMMDD_HHMMSS>_<8 hex characters>`, the run manifest's
`run_id` (`evaluation.run_subdirectories: false` writes into the directory
itself, as before). Results are written as `evaluation_{results,reports,summary}_<strategy>_<timestamp>.json`
when every query asked for, or used, one strategy (an `auto` run is
`..._auto_...`), and as `evaluation_{results,reports,summary}_<timestamp>.json`
otherwise; the results and reports only with `evaluation.save_detailed_results`
(default on). `<timestamp>` is `YYYYMMDD_HHMMSS_<8 hex characters>` (runs
started in the same second do not collide). The names sort by time only
within one strategy: find the latest run by modification time (`ls -t`) or by
the timestamp part, not by building a name.
A comparison adds `evaluation_comparison_<timestamp>.json`, `.csv` and `.md`
([Comparison](#comparison)).

Each row of `evaluation_results_*` is one answer: the question, answer,
ground truth, retrieved contexts and source provenance, `response_time`,
`usage` (model calls and tokens, and apart from them the rerank requests
and the embedding requests: `embedding_calls`, `embedding_input_tokens`,
as Titan reports them or else estimated, `embedding_estimated_calls`),
`stage_seconds` (with tracing on, the seconds per span name),
`error` / `error_message`, `rerank_status`, `degraded_error`,
`degraded_steps`, `guardrail_blocked`,
`category`, the query's `metadata`, and the chain's decline and
sufficiency fields:

- `abstained`: the chain declined (the fixed no-context reply, a
  `[NO_ANSWER]` decline or the insufficient-context policy).
- `abstention_reason`: why: `no_context` (`no_reports` for `global` on a
  namespace without community reports, `no_relevant_report` when it read
  them and kept no key point, `query_limit` when the query's
  limits left out the steps that would have found a context), `marker` or
  `insufficient_context`; `null` for an answer.
- `context_sufficient`: `false` when the strategy flagged its own context
  insufficient (`iterative` does), `null` when the strategy did not judge it.
- `insufficiency_reason`: the strategy's reason for that flag (for
  `iterative`, its stop reason); `null` otherwise.
- `strategy_records`: the run records the answer's strategy kept, by key
  (each strategy's registered `RunRecord`; `{}` for a strategy that keeps
  none): `iterative` (`base`, `rounds`, `stop_reason`, `degraded`,
  `llm_calls`, `usage`, `searched`, `verdicts`, `added_results`,
  `round_0_rerank`;
  [Querying](../guides/query.md#follow-up-rounds-for-multi-hop-questions))
  and `structured` (`status`, `reason`, `fallback_strategy`, `plan`,
  `plan_description`, `operation`, `row_count`, `truncated`, `exact`,
  `linked`, `repairs`, `backend`, `elapsed_ms`, `usage`;
  [Structured graph queries](../guides/structured-queries.md#when-no-plan-answers)).
- `citations`: every numbered section of the answer's context, in marker
  order (`null` with citations off for the strategy): `marker` (the `[n]`
  the answer may cite), `cited` (whether it does), `section_type`,
  `source_id`, `title`, `file_names` (the files it stands for, as
  `cited_source_ids` counts them) and `context_index`, the index in
  `retrieved_contexts` (and `retrieved_source_ids`, `retrieved_source_types`)
  of the reported source it is, `null` when the sources do not list it.
  `retrieved_contexts` is in retrieval order, not marker order: map an
  answer's `[n]` to its context through `context_index`.

Results saved before these fields read back with them `null` (`{}` for
`strategy_records`).

## Run summary

The summary holds per-metric statistics (`metric_statistics`) and
scored/failed/skipped counts (`metric_outcomes`), plus:

- `grouped_statistics`: the same split by `search_strategy` (the strategy
  actually used, which varies under `auto`), `category`, `difficulty` and
  `source_type` (the retrieval metrics per source section type).
- `abstention_statistics`: how often the chain declined (`abstained`: its
  fixed no-context reply, "I could not find relevant information…" or its
version in the question's language, read from `metadata.abstained`, never
from the text, and under
  `search.abstention.mode: mark` an answer starting with `[NO_ANSWER]` or one
  declined by the insufficient-context policy): `completed` (results whose
  answer generation did not fail, declines included) = `abstained`
  (declined) + `answered` (not declined), `failed` (answer generation
  failed: no decline), `abstention_rate`
  (`abstained / (completed + failed)`), and the same per strategy actually used
  (`per_strategy`). "Answered" means not declined everywhere, as in
  `answer_match` `coverage`. With `answerable: false` items:
  `unanswerable` and `answerable` blocks of the same shape, `precision`
  (declines on unanswerable items / all declines; `null` without any),
  `recall` (unanswerable items declined, over all of them: a failed answer
  is no decline) and `f1`. With `answer_match`:
  `answer_match` {metric: `coverage`, `accuracy`, `selective_accuracy`,
  `overall_accuracy`} over the answerable items (a decline or a failed
  answer scores 0;
  `overall_accuracy`, present with unanswerable items, counts a decline on
  one as correct). With `mode: off` a model declining in its own words is not
  detected, so `recall` is a lower bound. Each result carries `abstained`
  and `abstention_reason` ([Result files](#result-files)); an
  `answer_match` report of a decline carries `abstained: true` and 0 on
  every metric
  ([Unanswerable questions and declines](../guides/evaluate.md#unanswerable-questions-and-declines)).
- `answer_span_statistics`: the `answer_span` exact match and token F1
  read, the reports `scored`, the extracted spans that fell back to the
  first line (`fallbacks`) and those the span model gave as none (`empty`,
  `NO_ANSWER`: exact match and token F1 0; the report carries
  `answer_span_empty`).
- `rerank_status_counts`: queries per [rerank status](../guides/query.md#rerank-status); each
  result carries `rerank_status` (`null` when answer generation failed
  first). The `failed` ones count against `--max-failure-rate` over
  `applied` + `failed`.
- `degraded_error_counts`: answers whose retrieval absorbed a step failure
  (a global map batch, a DRIFT follow-up, an iterative round, a step
  `processing.ignore_errors` skipped: the query translation and the query
  entity and keyword extractions among them), per error type; each result carries
  `degraded_error`.
- `degraded_step_counts`: the same answers per degraded step (the chain's
  `metadata.degraded`: `retrieval`, `global_map`, `drift_action`,
  `translation`, `routing`, `structured_query`, ...; an answer counted once per step); each
  result carries `degraded_steps`. `degraded_queries` counts the answers
  with any, an unreadable model answer (`iterative_controller`) included:
  they count against `--max-failure-rate` over every query.
- `guardrail_blocked_counts`: blocked queries per `input` / `output` (a
  blocked item is scored on the blocked message; a blocked answer drops its
  sources, so its retrieval metrics and the RAGAS context metrics
  (`context_precision`, `context_recall`, `faithfulness`) are skipped as
  `guardrail_blocked`. A query blocked on input retrieved nothing, so it is a
  retrieval miss and scores 0 on context precision and recall, while
  `faithfulness` is skipped, as for any answer without context:
  `no_contexts`); each result carries `guardrail_blocked`.
- `structured_statistics`: over the answers with a `structured` run record,
  their count (`queries`), per `status` and `fallback_reasons`, and the
  `valid_plan_rate` (plans that reached the graph store), `repair_rate`,
  and of the answered ones the `truncated_rate` and `exact_rate`; `{}`
  without such answers. A strategy comparison reports it per arm.
- `iterative_statistics`: over the answers with an `iterative` run record,
  their count (`queries`), the follow-up `rounds` per answer (a histogram,
  and `mean_rounds`), the `stop_reasons`, `max_rounds_rate` (the share the
  round cap ended, not the controller) and the `degraded` runs; `{}`
  without such answers. A comparison reports it per arm.
- `benchmarks`: the questions per benchmark label of a
  [prepared benchmark](../guides/benchmarks.md) dataset (also
  `dataset.benchmarks` in the run manifest).
- `stage_latency_seconds`: with `observability.enabled`, per span name
  (`kg_rag.retrieve`, `kg_rag.fusion`, `chat <model>`, ...) the `answers`
  that opened it and the seconds per answer they spent in it, `mean`,
  `p50` and `p95` (each result's `stage_seconds`; spans that overlap, such
  as concurrent model calls, each count, so the stages can add up to more
  than `response_time`); `{}` with tracing off.
- `run_manifest` ([below](#run-manifest)).

The console prints the same summary.

## Run manifest

`run_manifest` records what was measured, so two runs can be compared:

- the CLI arguments (URLs without credentials), versions, `git_sha` /
  `git_dirty`, the dataset (path, hashes, query count, `dense_script`:
  whether a question, gold answer or alias holds Han, Hangul or Kana
  text; `splits`, the questions per `metadata.split` half; `split`, the
  half `run-eval --split` kept; and `prepared`, the `prepared.json` next
  to the dataset file: how [prepare-benchmark](../guides/benchmarks.md)
  drew it, recorded only when it describes that file, by name and
  `content_sha256`, not another file beside it or one edited since), a UTC timestamp, `dropped_evaluators` and `usage_schema` (`4`:
  the usage records count the embedding requests and their input tokens,
  and the rerank requests and their search units as Bedrock bills them;
  `3` counted no embedding request, `2` one rerank unit per 100 documents,
  too few for long ones; a run saved without it counted none);
- from `run-eval`: `run_id`, the invocation that answered the run (one per
  `run-eval`, shared by its strategies and repeats), with several runs
  `run_order` (`interleaved` or `sequential`, `evaluation.run_order`),
  with `--repeats` `repeat_extractions` (`resample` or `reuse`), and
  `repeat` (1-based; the interleaved runs share a start time, so a
  rebuilt comparison pairs repeat r with repeat r by it); with `--arm`,
  the run's `arm` (`name`, `overlay` path, `overlay_sha256`, `suffix`: the arm's namespace) and
  `compared_runs`, the run labels in comparison order; after
  `--rescore`, `rescored` (when, from which file, by which code and with
  which dataset; the rest of the manifest is the answering run's, with the
  scoring entries replaced);
- the model ids and `judge_is_answer_model` (a judge that is the answer
  model inflates judge scores; the default Bedrock judge, Opus 5.5, is not
  the default answer model, and falls back to another when the answer
  model is Opus 5.5; a configured `models.roles.evaluation` that is the
  answer model, `default` say, is kept and warned about). The `--pairwise-judge` of a
  comparison counts as a judge, and `pairwise_judge` records its settings
  (`overall`, `mode`, and in the differential mode the `overlap_model`); so
  does the `assertion` evaluator, and `assertion_scoring` records its
  `trials`. `models.judge_effort` is the judges' reasoning effort
  (`evaluation.judge_effort`, else the judge model's tier effort);
- `answer_scoring`: the `answer_span` and `answer_normalization` exact
  match and token F1 used and the token-F1 tokenization they imply
  (`token_f1_tokens`: `script_aware_v2` or `whitespace`) (with
  `answer_match`), what `answer_contains` reads (`answer_contains_reads`:
  `first_line_v3`, the [first line](#answer_match); `first_line_v2`, an
  earlier first line that read an emphasized sentence as a lead-in joined
  with the line after it; `first_line`, one that also stopped at a lead-in
  line and ran on into a support line opening with a citation marker; a run saved before it was
  recorded read the whole answer, `full`), with an `extracted` span its `span_model`,
  `span_effort` and `span_prompt` (the digest of the span prompt asked,
  a `custom_prompts` override included), and `models.answer_span` the
  extracting model; runs scored differently are not comparable on those
  metrics (a run saved before the span model was recorded is warned
  about, not refused; one saved before the span prompt was recorded is
  compared on the rest), and `--rescore` reuses the saved spans of a run
  with the same three;
- `citations`: `enabled` (`search.citations.enabled`: the answer prompt
  asked for markers) and `scoring` (`file_weighted`, how the citation
  metrics weigh a citation's files); a comparison warns when its runs
  differ in either;
- `answer_prompt_style`: per strategy (`auto` aside: an `auto` run reads
  the style of its routes), the answer prompt its answers were written
  with (`concise` or `comprehensive`, `search.answer_prompt_style`
  resolved); a comparison warns when its runs differ (two `auto` runs
  unless their whole maps are equal), and names in one
  warning the runs saved before it was recorded (their style unknown). It
  changes no score, and a `--rescore` keeps the answering run's;
- `retrieval_config_sha256`, a hash of every configuration setting that
  can change an answer or a score (model ids and ingestion settings
  included; regions, endpoints, credentials, paths, timeouts and other
  operational knobs left out), so the same evaluation hashes the same in
  every environment, and `answer_settings`, the `{setting: value}` map it
  hashes, so a refused pooling names the settings that differ. The
  `run-eval` query flags (`--namespace`, `--top-k`, `--search-type`,
  `--retrieval-multiplier`) are not configuration: they are in the CLI
  arguments, not in the hash (`search.search_type`, the search type of a
  run without `--search-type`, is);
- `index`: per queried suffix, the ingestion run that last wrote its vector
  indices (`pipeline_id`, `mode`, `built_at`, `documents`, the extraction
  settings, for an incremental run the `full_build` it was applied on,
  and the `communities` counters, see
  [Community growth](../guides/incremental.md#community-growth-across-runs)); best-effort, `null` without
  index metadata.

`EvaluationManager.evaluate_dataset` builds it for library callers too
(pass `dataset_path=` / `cli_args=`).

## Per-query reports

Per-query reports list each evaluator's `metrics` (no overall score: an
average of unrelated metrics means nothing) and record, per reported source in
rank order, `retrieved_source_ids` (the files it is attributed to, `[]` when
unattributable), `retrieved_source_types`, `retrieved_entities` and
`retrieved_relationships`, and per citation the answer uses
`cited_source_ids` (its files; `null` with citations off).

## Comparison

`run-eval --search-strategy local,mix,global --repeats 3` (several
strategies, or `--repeats`) saves every run's files and adds
`evaluation_comparison_<timestamp>.json`
([Comparing strategies](../guides/evaluate.md#comparing-strategies)):

- `strategies.<s>.metrics.<evaluator>/<metric>`: the mean over queries of the
  per-query mean over repeats, and `repeat_stdev` (run-to-run noise);
  `routed_strategies` shows how `auto` routed. The chain extracts each
  question's entities and keywords once per repeat
  (`search.query_extraction_cache_size`, 1024 questions, keyed by the
  repeat under `evaluation.repeat_extractions: resample`, the default), so
  the strategies that read them (`mix` and `hybrid` the keywords, `local`
  the entities) search with the same ones within a repeat, and
  `repeat_stdev` includes the extraction's run-to-run noise as well as the
  retrieval's and the answer's. With `repeat_extractions: reuse` every
  repeat reuses the first one's extractions, and `repeat_stdev` leaves the
  extraction's noise out.
- `deltas_vs_baseline.<s>.<metric>`: paired against the first strategy (an
  `--arm` run `<s>@NAME` against `<s>`; `baselines` names each one's) over
  the queries both scored: `mean_delta`, a 95% paired bootstrap interval
  (`ci_low`/`ci_high`; 2,000 resamples, seed 0), `wins`/`ties`/`losses`, the
  per-query deltas, `unpaired` and `p_value` (a two-sided sign-flip
  randomization test of the mean delta: exact over every sign pattern up to
  10 non-zero deltas, else 2,000 random patterns, seed 0; zero deltas carry
  no sign), `standard_error` of the mean delta and `mde`, the smallest
  difference the run detects with 80% power at the interval's level
  (`(z(0.975) + z(0.8)) x standard_error`; null when that error is 0, as
  when every pair tied, or there is one pair), and with repeats `variance`:
  the shares of the per-query mean delta's variance between `questions`
  and between `repeats` (doubling the questions halves the whole, doubling
  the repeats only its repeat share). When the results' rows carry `metadata.question_group` and a
  group holds two of the queries (`prepare-benchmark musique`: questions
  sharing a sub-question), the interval resamples the groups instead of the
  queries (each resample's mean over its queries, so each query weighs the
  same), the sign-flip test flips each group's sum, the delta records
  `groups` (the groups among its pairs), and `bootstrap.question_groups`
  maps each query to its group; the adjusted intervals and p-values
  resample the same groups. `abstention/precision` and the pairwise
  judge's intervals resample queries. `multiplicity` sorts the deltas into families, each
  Holm-adjusted over its tests: `primary` (`primary_metric`:
  `evaluation.primary_metric` / `--primary-metric`, default
  `answer_match/answer_contains` when scored; its tests are the compared
  strategies), `secondary` (every other metric with per-query deltas but
  the diagnostics `answer_length` and `attributable_fraction`, which
  describe the answers and are in no family),
  `cost` (`cost.deltas_vs_baseline`) and `pairwise` (each pairwise-judge
  criterion of `pairwise_vs_baseline`, its per-query scores tested against
  a 0.5 win rate; its adjusted interval is of the win rate). The `--arm`
  runs, each against its own strategy's base run, have families of their
  own, the same four prefixed `arm_` (`arm_primary`, ...), apart from the
  strategies against the first. Each family reads at least
  20 x tests / alpha resamples (`multiplicity.families.<f>.resamples`;
  `evaluation.resamples`, 2,000, is the base): a `p_value` under alpha is
  drawn again from that many sign patterns (`p_value_resamples`), since
  the Monte Carlo p-value is never below 1 / (1 + resamples) and Holm
  multiplies the smallest by the family's size, and the simultaneous
  interval's tails hold enough resampled means; closed-book and A/A arms
  (`arm_roles`) are in none (`unadjusted`). Each member delta has `family`, `adjusted_p_value` and
  `adjusted_ci_low` / `adjusted_ci_high`, the bootstrap interval at
  confidence 1 - 0.05 / m for a family of m tests (simultaneous over it, so
  a little wider than Holm's decision: a delta can have `adjusted_p_value`
  under 0.05 with an adjusted interval touching 0), and `adjusted_mde` at
  the family's 0.05 / m. `abstention/precision`
  (a ratio), `deltas_by_category` and `deltas_by_closed_book` have no
  adjusted values. A query whose answer generation failed
  scores 0 on every metric the other run scored (`answer_length` and the
  lower-is-better `assertion_contradiction_rate` and
  `negative_assertion_violation_rate`, where 0 is the best score, excepted:
  there it is unpaired) that its own strategy scores on some query, so failing cannot help a
  strategy, and a metric it never produces (`global` reports no entities,
  so no `retrieved_entity_coverage`) is not invented as a loss; a strategy
  that scored nothing is filled on every metric. A score the evaluator
  tried and could not compute (a failed or NaN judge call) is not filled:
  `strategies.<s>.failed_metrics` counts them per metric over every repeat,
  the query is `unpaired` for that metric, a warning names a metric whose
  counts differ between strategies, and the Markdown and console tables
  print each delta's pairs and unpaired queries. The rule reads the data, so
  a metric that only the failed query could score (one item with
  `expected_relationships`, say) is not filled either
  (`failed_answers` / `failed_queries`;
  `guardrail_blocked_counts` counts blocks, `rerank_status_counts` and
  `degraded_answers` (of `answers`) the degraded ones; `warnings` names
  strategies that failed, or had blocked, different numbers, each run with
  rerank failures or degraded answers and its rate (louder, `NOT
  COMPARABLE AS IS`, when the rates differ), runs whose exact match and
  token F1 read different `answer_span`s, and, with `answer_span:
  extracted`, each strategy whose extracted spans fell back to the first
  line or were empty (`answer_span_fallbacks`: `scored`, `fallbacks`,
  `empty`) and fallback or empty-span rates that differ beyond chance:
  the lowest against the highest, two-sided Fisher's exact p below 0.05,
  as for degraded answers). A
  difference is
  supported when its interval excludes 0; a 10-point difference on binary
  metrics is detected in 15% of runs with 50 queries and 59% with 200, so
  compare on a few hundred queries.
- `abstention/recall` and `abstention/precision` (in `strategies.<s>.metrics`
  and `deltas_vs_baseline.<s>`, with `metadata.answerable: false` items):
  recall is per unanswerable query whether its answer declined (1) or not
  (0; a failed answer is no decline), paired like a metric, also per
  category and per query in the CSV. Precision (declines on unanswerable
  queries over all declines) is a ratio, not a per-query mean: its
  `mean_delta` is the difference of the two precisions and its interval
  recomputes both on each resample of the queries; `pairs` counts the
  queries either side declined, `queries` (in `metrics`) those the strategy
  declined, and it is absent when a side declined nothing. Both are
  `--fail-if` measures (`abstention/recall:ci_high<0`).
- `deltas_by_category.<s>.<category>.<metric>`: the same deltas over each
  dataset `category` (MuSiQue's hop count, say). Each interval is per
  category and not corrected for the number of categories and metrics read,
  so treat a lone excluded 0 among many as exploratory.
- `deltas_by_closed_book.<s>.<known|unknown>.<metric>` (with a closed-book
  arm): the same deltas over the questions whose closed-book score on the
  primary metric averages at least 0.5 over the arm's repeats (`known`: on
  a 0/1 metric, right in at least half of them) and the rest it scored or
  failed (`unknown`; a failed answer counts 0); the run's own `closed_book`
  arm, else an earlier run's. The closed-book arms themselves are not split
  (that would select on their own scores). Exploratory and unadjusted like
  `deltas_by_category`.
- `arm_roles` (with `--closed-book` or an A/A `--arm`): each compared run
  that is no candidate, by role. `closed_book`: answered by the answer
  model alone, without retrieval (`closed_book`; an earlier run's
  `baseline:closed_book`); it compares like a strategy (its results carry
  `metadata.retrieval: "none"` and no source, so its retrieval and context
  metrics score an empty list; read its answer metrics) and is judged by
  `--pairwise-judge`. `aa`: an arm run whose manifest records `arm.aa:
  true` (on the run's own index, a merged configuration equal to the run's
  but for cache sizes, or `,aa=true`); its deltas are the noise floor.
  Neither is a finding: they stay out of every Holm family, `--fail-if`
  skips them, and the Markdown report, the terminal table and the console
  mark them "(no retrieval)" / "(noise floor)" and the console marks none
  of their deltas better or worse.
- `pairwise_vs_baseline.<s>` (with `--pairwise-judge`): the GraphRAG /
  LightRAG head-to-head LLM judge on comprehensiveness, diversity,
  empowerment and directness (plus LightRAG's `overall` with
  `evaluation.pairwise_overall: true`), using `models.roles.evaluation`
  (prompt: `custom_prompts.pairwise_comparison_*`) on the first repeat's
  answers, or with `evaluation.pairwise_repeats: all` (`--pairwise-repeats
  all`) on every repeat, repeat r against repeat r (`repeats` counts them;
  the judge's calls times the repeats): each query's repeats are averaged
  before the queries, the interval resamples queries (a cluster bootstrap),
  the counts are over every pair, `per_query` lists each query's outcomes
  per repeat, and `length.per_query` is keyed `<query_id>#<repeat>`. Each pair is judged in both orders and a criterion counts as a
  win only when both agree; `position_consistency` (overall and per
  criterion) is the share of judged pairs whose two orders agreed, and a
  value under 0.5 is warned about: such a judge decides by position, and its
  ties say nothing about the answers. `candidate_win_rate` scores each
  decided pair 1, a tie 0.5 and a loss 0, with a bootstrap interval
  (`ci_low`/`ci_high`) over those per-query scores (`per_query` under each
  criterion) and a sign-flip `p_value` of those scores against 0.5
  (unadjusted; `adjusted_p_value` is its Holm value in the `pairwise`
  family); all are `null` when the judge decided no pair. A pair where one answer failed is not judged: the
  other side wins (`candidate_errors`, `baseline_errors`; both failed:
  `both_errors`). `answerable: false` items are not judged
  (`unanswerable_skipped`). `failed` counts pairs the judge could not decide
  (a failed call, or a verdict other than `1`, `2` or `tie`), and
  `--max-failure-rate` applies to them. A judge that is the answer model is
  warned about. `mode` is `standard` or `differential`
  (`evaluation.pairwise_mode`, `--pairwise-mode`).
  - `length` (both modes; judged pairs only): each pair's
    `baseline_tokens` / `candidate_tokens` (the script-aware estimate, about
    one token per Hangul, kana or Han character, so not whitespace words),
    `ratio` (candidate over baseline), `relative_difference` ((candidate -
    baseline) over the longer, -1 to 1) and `bucket` under `per_query`;
    `buckets.<ratio>` (`<=0.67x`, `0.67-0.91x`, `0.91-1.1x`, `1.1-1.5x`,
    `>=1.5x`: symmetric in the log ratio, so a candidate 1.5 times as long
    and one 1/1.5 times as long sit in mirror buckets) with the pairs and,
    per criterion, the wins, ties and
    `candidate_win_rate` in that bucket; `score_correlation.<criterion>`,
    the Pearson correlation of `relative_difference` with the pair's score
    (null under 3 pairs or without variation). A win rate rising with the
    ratio, or a strong positive correlation, is the judge's length
    preference.
  - Differential mode: per pair, the `models.roles.pairwise_overlap` model
    (fast tier; prompt `custom_prompts.pairwise_overlap_*`) lists the
    statements both answers make (`shared`) and those only the `baseline`
    or the `candidate` makes, copied in the answers' language; the judge
    (prompt `custom_prompts.pairwise_differential_*`) decides each
    criterion on the unique statements, both orders, with the shared ones as
    common ground. The split runs in both slot orders, the baseline as
    Answer 1 (`baseline_first`) and the candidate as Answer 1
    (`candidate_first`), each judged in both orders: a pair's score per
    criterion is the mean of the two slots' scores, and its outcome (in
    `per_query` and the counts) the side that mean favours.
    `differential.per_query.<pair>.<slot>` holds each split and its
    `outcome`; `slots.criteria.<criterion>` the candidate's win rate per
    slot (`baseline_first_win_rate`, `candidate_first_win_rate`) and
    `slot_effect`, the first minus the second: the split model's preference
    for the second slot, near 0 for an unbiased one. `length.per_query`
    adds `shared_tokens`, `baseline_unique_tokens` and
    `candidate_unique_tokens` (means over the two splits). A split with no
    unique statement is a tie for every criterion without a judge call; a
    pair with none in either split counts in `identical_pairs` (in `judged`,
    not in `position_consistency`). A failed or malformed split (a missing
    key, a value that is not a list of strings) fails the pair.
- `cost.strategies.<s>`: the answers' model use per query, as `mean` /
  `p50` / `p95` over every answer of every repeat: `llm_calls_per_query`,
  `input_tokens_per_query`, `output_tokens_per_query`,
  `total_tokens_per_query`, `latency_seconds`, the `totals` and
  `cache_hits`, and with `models.prices` set `usd_per_query` and
  `usd_total`; also, described but not paired or tested,
  `embedding_calls_per_query`, `embedding_input_tokens_per_query` and
  `stage_latency_seconds` (as in the summary, over every answer of every
  repeat; `{}` with tracing off). The USD includes the embedding requests
  of a model whose price sets `embedding_per_million_tokens`; those of one
  without are left out, with a warning naming it. `cost.deltas_vs_baseline.<s>` pairs them against the
  baseline like the metrics (`usage/llm_calls`, `usage/input_tokens`,
  `usage/output_tokens`, `usage/total_tokens`, `usage/cost_usd`,
  `latency/response_time_seconds`, each query's mean over its repeats, with
  the bootstrap interval). No `usage/cost_usd` delta pairs a strategy whose
  usage records count what `usage_schema` 4 counts (the rerank search units
  as billed, the embedding requests) with one saved before they did (a
  lower `usage_schema` in its manifest, or none; a warning says so): the
  older side's estimate prices them too low or not at all. A failed or timed-out answer counts with what it
  spent before failing: each answer runs in its own usage scope and timer,
  so its result keeps the calls and tokens of its attempts and the time from
  its first attempt's start to its last one's end (`failed_answers` counts
  them; a warning says so). A strategy is then not cheaper or faster for
  failing, though a fast failure does cost less: read the cost next to
  `failed_answers` and the failure warning. Saved answers without a usage
  record or a latency are counted in `answers_without_usage` /
  `answers_without_latency` and warned about,
  and a `--fail-if` on a `usage/*` or `latency/*` measure fails for them.
  The arms of one repeat (and, with `repeat_extractions: reuse`, the
  repeats) share the chain's query extraction cache, so one that reuses an
  extraction pays no call for it (counted in `cache_hits`): its cost depends
  on what ran before it, and a strategy whose repeat count or cache hits per
  answer differ from its baseline's is warned about. To compare cold-cache cost, set `search.query_extraction_cache_size:
  0`; the quality deltas do not depend on it. Before each strategy's first
  run, `run-eval` answers one synthetic query with it, untimed, unscored and
  not counted, so the first strategy's latency does not include opening the
  store connections and the models' first calls; it costs one extra query
  (its model calls) per strategy and run, which is in neither the run's
  usage nor its USD estimate (Bedrock bills it all the same).
- Run order. With `evaluation.run_order: interleaved` (the default,
  `--run-order`) every query is answered by every run of the comparison
  before the next query starts, the runs' order reversed on every other
  query (ABBA) and the other way round on every other repeat (an even
  `--repeats` balances an odd-sized dataset's every query), in one batch
  under `processing.max_concurrency`; each run is then scored and saved.
  The runs of one repeat that ask a question's extraction together share
  the call in flight: the first pays for it, the others count a cache
  hit. Answered one run after another
  (`sequential`), every later run answers later, and a service whose
  latency drifts over the run, or caches warmed by the earlier runs, show
  up as latency deltas
  ([measured](../concepts/defaults-and-evidence.md#how-the-measurements-were-run)). A comparison whose runs were not answered
  interleaved in one `run-eval` (a `sequential` run, `--from-results` of
  several invocations, any `--baseline-results`, runs saved before
  `run_order` was recorded) warns that its latency, and possibly usage,
  deltas measure time too. An interleaved comparison that is stopped
  writes no run (all of them finish together); `sequential` keeps the
  finished runs, so a long comparison you may resume by its missing
  strategies runs `--run-order sequential`.
- `baselines` (with `--baseline-results`): each strategy's baseline
  ([below](#rebuilding-and-gating-rules)).
- `gates` (with `--fail-if`): the `conditions` given and the `breaches`
  among them; the JSON output lists the breaches in `gate_failures`.
- `run_manifest` of the first run; with `--pairwise-judge`,
  `pairwise_judge_model` and the judge's `pairwise_usage`.

The comparison is also written as `evaluation_comparison_<timestamp>.csv`
(one row per non-baseline strategy, measure and query: `baseline`,
`baseline_value`, `value`, `delta`, `category`) and `.md` (the metric and
cost tables, the pairwise judge's win rates with the per-length-bucket
table, the gates and the warnings, for a pull request or a CI job summary;
the `arm_roles` runs are marked "(no retrieval)" / "(noise floor)").

## Rebuilding and gating rules

The full rules of `--from-results`, `--baseline-results` and `--fail-if`
([Rebuilding, re-judging and gating a comparison](../guides/evaluate.md#rebuilding-re-judging-and-gating-a-comparison)):

- A directory is read with its run subdirectories (one level). The saved
  runs of one strategy are pooled as its repeats only when they are one
  invocation's: runs of several `run_id`s (or one with and one without; or,
  saved before `run_id` was recorded, more runs than their
  `cli_args.repeats`), or runs that differ in a query flag (`namespace`,
  `top_k`, `retrieval_multiplier`, and the search type each searched with:
  `--search-type`, else `search.search_type`),
  `retrieval_config_sha256` (the message names the `answer_settings` that
  differ, when both manifests record them), `git_sha`, the `index` build
  or the answer model are refused (exit 2) by `--from-results` and
  `--baseline-results` unless `--pool-runs` is given, which pools them
  with a warning naming what differs. Runs of different `run-eval --split`
  halves are warned about as different datasets. The rebuild also warns when the strategies ran different numbers
  of repeats, and when a run has no `evaluation_summary_*` file (its
  manifest, so none of these checks, nor the answer-scoring and
  self-preference ones, can read it).
- `--pairwise-judge` with `--from-results` judges the saved answers again
  (`--judge-model` sets `models.roles.evaluation` for the run, here and in a
  normal run; without `--pairwise-judge` and an LLM-judge evaluator it
  judges nothing, which is warned about); the self-preference warning
  compares that judge with the saved runs' answer model.
- `--baseline-results` makes an earlier run the baseline: each of its
  strategies is labelled `baseline:<strategy>`, and each strategy of this
  run, or of `--from-results`, is compared with the baseline of the same
  strategy (`deltas_vs_baseline.<s>` and `cost.deltas_vs_baseline.<s>`
  against `baseline:<s>`; `baselines` maps each strategy to its baseline).
  A strategy the earlier run did not run is compared with its first
  strategy, with a warning. Run the baseline with the same `--repeats` as
  the runs compared with it: their means average that many runs, and with
  `repeat_extractions: reuse` repeats reuse the query extraction cache, so
  different counts shift the usage deltas (warned about). A baseline is a
  separate run, so the latency deltas against it are warned about (run
  order above). With `evaluation.run_subdirectories: false`, an
  `--output-directory` that is the `--baseline-results` directory is warned
  about, since the next run that reads it as its baseline would hold two
  invocations (refused without `--pool-runs`).
- Runs whose exact
  match and token F1 read the answer differently (`answer_scoring` in the
  run manifest: `evaluation.answer_span`, `answer_normalization`,
  `token_f1_tokens`; a run saved before `token_f1_tokens` was recorded
  tokenized by whitespace, and one that records `script_aware` dropped any
  one to three Hangul syllables as a particle), or whose `answer_contains`
  did (`answer_contains_reads`; a run saved before it was recorded read the
  whole answer, support included), are
  refused (exit 2), checked once the dataset is read and before any answer
  is generated. The tokenizations differ only on Han, Hangul and Kana text,
  so `token_f1_tokens` alone is not compared when the dataset holds none
  (this run's dataset, or the manifests' `dataset.dense_script`); runs of
  different datasets are warned about (only their shared query ids pair).
  The refusal names the metrics the settings that differ score; `run-eval
  --from-results <its results> --rescore`, under the other run's settings,
  scores one side's saved answers again with no new answer (an `extracted`
  span calls only the answer-span model), after which they compare.
- `--fail-if <measure>:<stat><op><value>` (repeatable) exits 1 when a
  compared strategy's paired delta meets the condition: `<measure>` is a key
  of `deltas_vs_baseline` (`<evaluator>/<metric>`) or of
  `cost.deltas_vs_baseline`, `<stat>` is `mean_delta`, `ci_low`, `ci_high`,
  `p_value`, `adjusted_p_value`, `adjusted_ci_low` or `adjusted_ci_high`
  (a delta without the statistic, such as `abstention/precision` for the
  adjusted ones, fails the gate).
  `ci_high<-0.02` fails only when the whole interval is below -0.02, a
  regression the query sample supports. A strategy with no delta of the
  measure fails the gate too, and so does a cost measure (`usage/*`,
  `latency/*`) that some answers of the strategy or of its baseline have no
  value of, or when the strategy and its baseline failed different numbers
  of answers (each counts with what it spent before failing, so the delta
  compares the failures too). A metric gate also fails when the metric
  could not be scored on different numbers of the two sides' answers
  (`strategies.<s>.failed_metrics`): those queries are unpaired, so a judge
  that fails exactly where a strategy would lose would hide the loss. Any
  gate fails on a delta over fewer than 10 paired queries
  (`gates.MIN_GATE_PAIRS`; one pair gives a zero-width interval, five wins
  of five an interval that excludes 0 at a sign-test p of 0.06). Above the
  floor the percentile interval is still too narrow on few pairs: on
  simulated null deltas a 95% interval excluded 0 in 8% of comparisons at 10
  pairs (12% for heavy-tailed deltas) and about 5% from 20-30 pairs, so
  read a gate on under ~30 pairs as weaker than its confidence. Each gate
  on each strategy is its own test, so k strategies and m gates multiply
  the chance of a breach on noise ([Gates](../guides/evaluate.md#rebuilding-re-judging-and-gating-a-comparison)).
  The result is in `comparison.gates` and the
  JSON `gate_failures`. It needs a comparison: two strategies, or
  `--baseline-results`.

## Evaluator details

How each evaluator scores. Which evaluators exist, what they need in the
dataset and how a failure is handled:
[Evaluation: Evaluators](../guides/evaluate.md#evaluators).

`answer_match`, `graph_aware`, `ragas` and `assertion` read an answer
without its `[n]` citation markers where the answer prompt asked for them
(`search.citations` for the strategy it ran), and the pairwise judge always
does, so a citations on/off comparison does not score the markers.

### `ragas` contexts

- `context_precision` makes one judge call per context, so it scores at most
  `evaluation.ragas_max_contexts` (default 20; `null` = no cap) top-ranked
  sources (`context_precision@N`); without the cap, strategies that report
  100+ sources hit `ragas_timeout`.
- `faithfulness` and `context_recall` see every source within
  `max_context_tokens`. By default (`evaluation.max_context_tokens: null`)
  that is the answer model's budget (`search.token_manager.max_context_tokens`),
  so the answer is graded against the context it was given; a smaller value
  logs a warning.
- Each report records what the judge saw (`judge_contexts`,
  `judge_context_tokens`, ...); none of this changes what the answer model
  saw.
- ragas usage telemetry is off (`RAGAS_DO_NOT_TRACK=true` by default); set
  `RAGAS_DO_NOT_TRACK=false` in the environment to opt back in.

### `graph_aware`

The share of the expected graph artifacts that appear in the generated answer
(coverage = recall), with the phrase matcher of `answer_contains`. A
relationship given as `{"source": "A", "target": "B"}` or `"A -> B"` counts
when the answer mentions both endpoints; any other string must appear as a
phrase. Expected entities with the same entity key (below) are one
expectation, met when the answer mentions any of their spellings, so a
duplicate does not count twice (`expected_entity_count` counts them once).
Precision and F1 are not emitted: the entities of a free-text answer
cannot be enumerated reliably.

Answer-text coverage rises with answer length, so compare strategies on
`retrieved_entity_coverage` / `retrieved_relationship_coverage` (the same
expectations matched against the entities and relationship endpoints of the
sources the answer model was given) and read `answer_length` next to the
answer coverage. Retrieved coverage compares entity keys, not phrases: an
expected entity, or a relationship endpoint, is covered by a retrieved
entity of the same key (case, spacing next to CJK letters, quotes and a
legal form such as `Corp.` ignored, as entity resolution links them:
`ACME Corp.` covers `Acme`), not by a longer name containing it (`Seoul
National University` does not cover `Seoul`). Retrieved coverage is skipped, not 0, when the context had
no source of that type (`global` by design), so check the metric's `pairs` /
`unpaired` in a comparison and `metric_outcomes`' skipped count in one run.

### `retrieval`

Did the sources the answer model saw include the gold documents?

- **Attribution.** Text-unit sources name their file; entity, relationship,
  claim, community-report and summary-tree sources are attributed to the
  files of the text units they cite, the file holding most of them first.
- **k counts files, not sources**: the sources are flattened into one list of
  distinct files in rank order, so a community report attributed to many
  files cannot inflate hit@k.
- **Passages first.** The files of the text units come first, in their rank
  order, then the files of the attributed sources, in theirs. One
  high-ranked summary or report stands for every file of its lineage, and
  at its own rank it filled the top `k` with them and pushed out the
  passages ranked after it (on a MuSiQue sample, `tree` recall@5 0.59 where
  its `text` row was 0.68; with passages first both are 0.68, and `local`
  moves by -0.003 to -0.008). A strategy that reports only attributed
  sources (`global`) ranks them as before.
- **Metrics and cutoffs.** `hit_at_k` (a reference among the top `k`
  files), `recall_at_k` (the share of references there), `ndcg_at_k` and
  `mrr` (the reciprocal rank of the first file naming a reference, at any
  rank). `ndcg_at_k` is binary-relevance nDCG with the log2 discount
  (Järvelin and Kekäläinen 2002; `trec_eval`'s `ndcg_cut`): a file at rank
  `i` gains `1 / log2(i + 1)` when it names a reference no higher-ranked
  file named, over the gain of the references ranked first, so it is 1.0
  exactly when the top files are the references and, unlike recall, rises
  as they move up. `k` is the first of `evaluation.retrieval_k` (default
  `[5]`); each further cutoff adds `hit_at_<k>`, `recall_at_<k>` and
  `ndcg_at_<k>` (`hit_at_10`, say), so one run reports several without
  `--rescore`.
- **Per source type.** `by_source_type` (aggregated in
  `grouped_statistics.source_type`) has the same metrics per section type; its
  `text` row, the text units the answer model read verbatim, is the fairest
  cross-strategy comparison. `attributable_fraction` (attributable / reported
  sources) shows how much of the context the metrics cover.
- **Matching.** NFKC-normalized and case-insensitive on the file name, a
  reference's directories ignored: `docs/Terms.pdf`, `terms.pdf` and `terms`
  match the source `Terms.pdf`, `terms.docx` does not, and a version suffix
  is no extension (`notes.v1` does not match `notes.v2`). A title such as
  `AC/DC` is compared whole.
- **Skips.** Skipped when a query has no `reference_sources` or none of its
  sources is attributable; a query that retrieved no sources scores 0.
- **Citations.** `citation_precision` (over the cited citations naming a
  file, the mean share of each one's files that are references) and
  `citation_recall` (per reference, the largest `1 / n` weight of a cited
  citation of `n` files naming it, averaged over the references) score
  what the answer *cites* (`RAGOutput.citations` its `[n]` markers use; a
  graph citation stands for the files of its resolved lineage, so a hub
  entity citing ten files, one a reference, counts a tenth, not 1), kept
  per result as `cited_source_ids` and `cited_section_types`.
  `citation_precision_passages` is the share of cited passages (`text`
  sections, one file each) whose file is a reference. Skipped without `reference_sources`
  (`no_reference_sources`), with `search.citations.enabled: false`
  (`citations_disabled`) or for results saved before citations
  (`no_citation_data`); precision is also skipped for an answer that cites
  no file (`no_citations`), where recall is 0, and passage precision for
  one that cites no passage (`no_cited_passages`).

### `assertion`

Checks each answer against the item's `assertions` (`[{text, kind:
positive|negative, source?}]`, or bare strings, which are positive).

- **Calls.** Per answer, `evaluation.assertion_trials` (default 3) calls to
  `models.roles.evaluation` (prompt `custom_prompts.assertion_judgement_*`),
  each labelling every assertion `supported`, `contradicted` or `absent`
  from the answer alone. Each trial shows the assertions in a shuffled order
  seeded by the query id, one no earlier trial of the query used while any
  is left (`n` assertions have `n!` orders). A deterministic judge
  (temperature 0) labels an order the same way each time, so an item with
  fewer orders than trials (one assertion, or two with three trials)
  repeats a call; `distinct_orders` in the report counts the orders used.
  The judge calls of every query and trial share
  `processing.max_concurrency`. The labels are fixed tokens in a JSON
  reply, so the parse does not depend on the language.
- **Scores.** An assertion takes a label when more than half of the
  successful trials gave it (BenchmarkQED's pass rule). Per query:
  `assertion_recall` = positive assertions supported / positive assertions;
  `assertion_contradiction_rate` = positive ones contradicted / positive
  ones; `negative_assertion_violation_rate` = negative ones supported /
  negative ones. The summary's means are over queries. Each report records
  `assertion_labels` (per assertion, the share of trials per label),
  `trials`, `distinct_orders` and `failed_trials`.
- **Failures and skips.** A trial whose call fails, or whose reply misses an
  assertion, labels one twice or uses another label, fails; the scores read
  the others. A query with no successful trial records its metrics in
  `failed_metrics` (counted against `--max-failure-rate`), never as 0. A
  query without assertions skips all three metrics (`no_assertions`), one
  without negative or positive ones the metrics of that kind.

### Generated assertion sets

`prepare-benchmark assertions --source-directory <dir> --output-directory
<out>` writes three files (and refuses an `<out>` that holds any of them):

- `eval_data.json`: the run-eval dataset. `query_id` is
  `autoq-<class>-<n>`, `category` the class (`data_local`, `data_global`,
  `data_linked`, `activity_local`, `activity_global`). Data questions carry
  `assertions` (positive, `source`: the text-unit ids they rest on) and
  `reference_sources` (the files of those units, for `retrieval`);
  `metadata` holds `benchmark: autoq`, `question_class`, `topic`,
  `entities`, `clusters`, `source_text_units`, `assertion_importance` and,
  for activity questions, the `persona` and `task`.
- `text_units.jsonl`: one line per cited unit: `id` (`<file>#<n>`), `file`
  (relative to the corpus directory), `start` / `end` character offsets and
  `text`.
- `generation_report.json`: `seed`, `settings`, `language`, the
  `models` used, corpus counts, `questions` per class, the number of
  `assertions`, `dropped` (per reason: failed calls, candidates without
  claims or assertions, assertions that failed validation, duplicates) and
  `usage` per step (`questions`, `claims`, `assertions`, `validation`,
  `activity_context`).

### `answer_match`

Scores against `answer` and the optional `answer_aliases` (a string or a
list, top level or under `metadata`, which wins), taking the maximum.

- **The first line** of an answer, which `answer_contains`, the
  `first_line` span and a number gold read, is its first line with a
  letter or digit that is no Markdown heading (blank lines, a thematic
  break `---` and a code fence are skipped), read with the next such line
  while it is a lead-in: a line wholly in emphasis (`**Parent company**`,
  `**Answer**`) whose emphasis ends in no sentence stop (`**Yes.**` and a
  bold answer sentence are the answer, read alone) or one ending in a colon (`Answer:`, `Based on
  the data:`), joined by a space (`**Answer** Depot.`). With citations on,
  the markers are stripped first and the line breaks kept, so a support
  line that opens with `[2]` is not read. The rule is the same for every
  `search.answer_prompt_style`; a `comprehensive` answer's first line is
  its first paragraph. A bold-only answer line is read with the line after
  it, and a first paragraph that names the gold beside a wrong answer
  still matches.
- **`answer_contains`** is the headline: 1.0 when the gold answer or an alias
  appears in the answer's first line (the one-sentence answer the answer
  prompt asks for) as a whole-word phrase. Long RAG answers
  rarely equal a short gold span, so it tracks correctness far better than
  exact match. A bare gold number also matches when written with an
  attached unit symbol (`5` matches `5km`, `130` matches `130TW`), but not
  with a magnitude or an ordinal (`5k`, `5bn`, `3rd`). Unit symbols are
  case-sensitive, as the SI writes them: `5m` is metres, `5M` five million,
  `4G` no unit, and a sum of money's letters are its magnitude (`$5m`); the
  litre, which the SI writes `l` or `L`, matches either (`5 L` matches `5 l`,
  `250 mL` `250 ml`). A
  unit symbol matches glued to its number or spaced from it, either way round
  (`8,848.86m` matches `8,848.86 m`, `5 kg` matches `5kg`, also before a Korean
  particle: `8,848.86 m이다`, or Japanese, Chinese or Thai text, which may
  touch the number too: `重さは42 kgです` states `42 kg`, whatever word comes
  later in that text: `重量为5kg的产品由AWS提供` states `5kg`), as `%` and the
  Korean units do, and in its case on both sides (`5 m` and `5m` do not match
  `5M`).
  The symbols read are the SI
  ones (prefixed, with an exponent: `km2`) and their compounds with `/`
  (`120 km/h` matches `120km/h` and `120km/h로`; `10 m/s` does not match
  `10 ms`, nor `5 m` `5 m/s`) or the dot of a product (`5 N·m` matches
  `5N·m` and `5 Nm`; `5 N` does not match `5 N·m`, nor `450 L`
  `450 L·mol−1`), each a gold of its own too (`km/h` matches `120 km/h`);
  the hour and
  the second are read only in a compound (`4th`, `1990s`), and other units
  (`ft`, `mph`) not at all. The support after that line is not read: it quotes the
  context, which names the gold beside a wrong answer (11 of 72 hits on a
  3B local model's answers came from it). A yes/no gold is read the same
  way. A possessive is read as its word (`Depot` matches `Depot's`;
  `Depots` is another word); `graph_aware` matches the same way.
- **Korean and CJK.** Korean particles are tolerated after a word (`AWS`
  matches `AWS는`, `서울 시장` `서울 시장으로부터`); a bare number may carry a
  Korean unit (`2024` matches `2024년에`) but not a magnitude numeral (`3`
  does not match `3억`; after a percent sign `만` is the particle "only", so
  `7%` matches `7%만이`); spacing
  next to CJK letters is ignored (`3억 원` = `3억원`); a single-word CJK gold
  is matched as a substring, but not inside a longer number or Latin word
  (`2년` does not match `12년`). In Chinese and Japanese, which put no space
  around a Latin word or a number, any gold is also matched as such a
  substring (`AWS` matches `AWSは`, `2024` matches `2024年`, `14 mm`
  `14mm×12mmの板`; `AI` does not match `airport附近` nor `2` `12年`), a phrase
  with a unit symbol in its case (`600 °C 以上` matches `600 °C 以上では`,
  `5 m` not `長さは5Mです`); next
  to Hangul the Korean rules above decide. A Han multiplier (`万`, `億`, `十`)
  continues a number it touches (`3` does not match `3億円`, nor `5000円`
  `3万5000円`). A Han numeral continues neither a Latin word (`AWS` and `三年`
  match `使用AWS三年`), nor, unless a multiplier, a number in decimal digits
  (`2001年` matches `中國大陸2001年`), nor any number across a punctuation mark
  (`1957年` matches `达到84万，1957年超过100万`).
- **Thai, Lao, Myanmar and Khmer** write no spaces between words either, so
  they take the CJK substring path (`กรุงเทพ` matches
  `อยู่ที่กรุงเทพ`, `Acme` matches `บริษัทAcmeตั้งอยู่`). **Hebrew, Arabic
  and Amharic** write their prefixed particles onto the next word: a run of
  up to three of them (`LanguageProfile.proclitics`: Hebrew `ב ה ו כ ל מ ש`,
  Arabic `و ف ب ل ك ال`; Amharic `በ ለ ከ የ`) is tolerated before a gold word, as Korean
  particles are after one (`ירושלים` matches `בירושלים`, `بيروت` matches
  `وبيروت`, `القاهرة` matches `بالقاهرة`; the contracted `للقاهرة` is not
  read), and is no part of a number, in the gold either (`16 GB` matches
  `כ-16 GB`, and `ב-1990` `בשנת 1990`). **Turkish** sets an ending off from a
  name or a number with an apostrophe, and the word before it matches (`1817`
  matches `1817'de`, `Henry Cole` `Henry Cole'dur`), whatever ending the gold
  carries (`1992'deki` matches `1992'de`), except where the ending makes
  another value (`1990` does not match `1990'lar`, nor `8` `8'inci`, as neither
  matches `1990s` or `8th`). Exact match and token F1 keep the ending, as they
  keep a possessive.
- **A word glued to a number or a Latin word.** The languages of the Arabic,
  Indic, Georgian and Ethiopic scripts write an ending, a counter or a unit
  straight onto a number or a foreign name, so a letter of those scripts
  starts a word there: `1964` matches `1964లో`, `25` `২৫টি`, `2011` `2011م`
  and `UK` `UKలోని`. A letter of Latin, Greek, Cyrillic or Hebrew belongs to
  the number it touches, as a label's or an ordinal's does (`3` does not
  match `3D` or `3rd`, `34` `34Б`, nor `5` `5א`), unless it is a unit symbol,
  and a number that ends a word to its name (`20` does not match `టి20`). The
  Hindi ordinal is another value too, in either spelling (`12वां` matches
  `12 वां`, and `12` neither).
- **Marks between words.** A punctuation mark ends the word it touches,
  with or without a space after it: a bracket or a quotation mark
  (`AI(인공지능)` states `AI`), the marks Chinese and Japanese write no space
  after (`CEO是Tim Cook，2011年上任` states `Tim Cook`, `iOS、Android` both
  names), and any other (`|CEO|Tim Cook|`, `Answer:42`, `Acme;Beta`). The
  marks written inside a word are deleted instead, as exact match deletes
  every mark: apostrophes and the prime, `.` (two or more end a word), `/`,
  `&`, `@`, `#`, `_`, `*`, `\` and `^`, so `TCP/IP`, `US/Canada` and `example.com` are one
  word each, and neither `US` nor `Canada` matches the second. So are `:` and
  `·` between two digits, which write one value (neither `12` nor `45`
  matches `12:45`, nor `5` `5·18`), and the dot of a product of units after a
  number (`5 N·m`, not `5G·AI`). The marks typed for the middle dot are read
  as it (`•`, `∙`, `⋅`, `․`, the Korean `ㆍ`: `LGㆍSK` states `SK`), and the dot
  of Japanese text between two digits both ways (`6・7階` states `7階`, and
  `5・18` matches `5·18`). A comma before exactly three digits
  groups them, a full-width or an Arabic one too (`35，120` is 35120 and
  `100，200` 100200); a full-width one before any other number separates two
  (`42，2024年` states 42 and 2024). A space groups them too: a thin, a
  no-break or a narrow no-break one always, and a plain one is read both ways,
  so `12 500 €` matches `12,500 €` and `12500 €`, and `500` still matches
  `12 500` typed with a plain space. India's grouping, the last three digits
  and then twos, is one number too (`5,00,000` matches `500,000`).
- **Currency signs.** A sign belongs to the number it stands before or
  after, a space between them or not, so `1,250`, `€1,250`, `1,250 €` and
  `1,250,– €` match each other. A sum matches the bare number (`$5`
  `5 dollars`), but not a sum in another currency (`£5`) nor a measure
  (`5 km`). A sign after a letter starts a number (`$500` matches `US$500`,
  and `US$500` does not match `$500`). The dollar signs around a LaTeX
  formula are none (`$5$ km`). Exact match and token F1 delete `$` only, as
  SQuAD's script does.
- **Dashes and tildes.** A dash before a digit is a minus sign after a
  space, an opening bracket or a separator (`-5`, `(−5)`), and glued to
  text written without spaces by the rule below. Any other dash separates
  two words or numbers, and so does a tilde (`~`, `〜`, `～`), which is
  never a sign: `3~5명` states 3 and 5 and equals `3-5명`. A combining
  mark is part of the letter before it, so a word that ends in a vowel sign
  is one too: `राज्य-संचालित` is two words, and `धारा-370` holds 370, no
  sign, as `Section-370` does. A number ends
  with the sign or mark written on it (`%`, `°`, `'`, `"`, a currency
  sign, an ordinal's dot), so `10%` matches `5%-10%`, `$10` `$5-$10`,
  `15 °C` `10 °C–15 °C`, `103°48'` `105°45'-103°48'` and `29. Oktober`
  `27.–29. Oktober`. Next to a lone letter a dash is deleted instead
  (`Type-A` is `TypeA`, not `Type-B`), unless the letter is a unit that
  both numbers write (`5 m-10 m`). A letter is lone beside text of a
  script that touches it too, so `B-29` matches `美国的B-29轰炸机` and `Type-A`
  `Type-A입니다`, and `29`, a part of the name, neither that nor
  `the B-29 bomber`.
- **A number glued to text written without spaces.** Chinese, Japanese,
  Thai, Lao, Myanmar and Khmer write no space between words, so a number
  glued to the word before it is a word of its own, with its sign: a minus
  glued to a letter of Han, Kana, Thai, Lao, Myanmar or Khmer is the
  number's sign, as one after a space is (`-3.2%` matches `增长率为-3.2%`
  and `3.2%` does not; `-5 °C` matches `気温は-5°Cです` and `5 °C` does
  not). Korean writes a space between words and before a minus sign, so a
  dash glued to a Hangul letter is a hyphen, as one after a Latin letter
  is (`코로나-19` matches `코로나19` and `19`; `기온은-5°C이다` reads 5,
  and `기온은 -5°C이다` -5). A sum of money glued to any of these is one
  token, its letters its magnitude (`$5m` matches `費用は$5mです` and
  `비용은$5m입니다`, not `費用は$5m/sです`). A dash between a number's unit
  and a number that writes the same unit, past their magnitude numerals, is
  a range's, as one between two digits is (`2021年` matches `2020年-2021年`,
  `5억 원` matches `3억-5억 원`), and so is one before a larger unit of the
  same measure (`LanguageProfile.measure_units`: time, angle, length, area,
  mass, volume): `2022年12月31日` matches `2020年1月1日-2022年12月31日`,
  `2公里` `500米-2公里` and `1 ปี` `6 เดือน-1 ปี`; a date's unit may carry a
  word there (`1548年頃-1636年`). Before a smaller unit, or one of another
  measure, it is the sign of a value (`-5分` matches `3月-5分`), so a range
  whose unit shrinks (`3天-12小时`) reads its end as negative. A Chinese or
  Japanese name that writes a sign's dash before its number writes that
  number's sign too, so it matches only as written: neither `19` nor
  `新冠19` matches `新冠-19`, nor `新冠-19` `新冠19`.
- **Structured golds.** An item's `metadata.answer_type` changes how
  `answer_contains` reads it: `number` reads the answer's first line
  (its extracted span, with `extracted`) and scores 1.0 on
  this rule only:
  - A gold other than 0 matches when that line writes it as a number,
    anywhere: digits (glued to text written without spaces too,
    `มีพนักงาน42คน`, to a word of most other scripts after them, `1964లో`,
    or after a Hebrew, Arabic or Amharic proclitic, glued or
    hyphenated: `ב-1990`, `و5`; `−5`, a Unicode minus or en-dash, is -5,
    and so is a minus glued to Chinese, Japanese or Thai text, `气温为-5°C`,
    not one glued to Hangul, a hyphen, `코로나-19`; an
    em-dash is no minus: `3 vendors —2` writes 2), number words of the
    answer's language (English's for a language without them; a form of
    one that is also the article counts alone, with no word after it:
    `Hay uno.`, `Il y en a un.`, `Nur einer.`, `Há um.`, not `Hay un
    proveedor`), a Korean native numeral before a counter (`세 곳`, `열두
    개사`) or alone (`하나입니다`, `셋이에요`; not `하나은행`), or a Han or
    Sino-Korean numeral with its
    multipliers (`三社`, `十二台`, `一万二千台`, `만 이천 대`; digits a
    multiplier scales: `1만 2천`, `3万`, with their sign: `-3억 원` is
    -3×10⁸ and does not match the gold `3억 원`, and `3억-5억 원` is a
    range; digits right after a multiplier are the number's last places:
    `3万5000円` is 35,000 and does not match 5,000; `两`/`兩` is 2, and a space may
    stand before a Han counter: `三 社`). `Three: Acme, Beta and Gamma`,
    `Between 3 and 5`, `No, 3` and `Of the five vendors, 3 signed` all
    match the gold 3.
  - A gold of 0 matches when the line states there is none and writes no
    number the question does not. The statements of none are `0`, a word
    for none (`none`, `no`, `aucun`, `kein`, `ни одного`, `ni uno`, `nem
    um`), `not one`, `not a single` (`not a single one`), a language's phrase of absence (`not ... any`, `no hay`, `il
    n'y a pas de`, `Поставщиков нет`; Spanish and Portuguese `no` alone
    states no 0), and `없습니다`, `한 곳도`, `一社も`, `一家也`, `没有` and
    `いません`/`ありません` (not `問題ありません` or `ではありません`). So
    `No hay proveedores en el lote 7` asked `¿Cuántos proveedores hay en el
    lote 7?` is 0, but `No hay más de tres` and `Acme has 5 plants but no
    suppliers` are no 0: a number of its own may be the count.
  - Not a number: one inside a word (`Zortal13`, `3rd`, `COVID-19`,
    `שנת-1990`), a list enumerator
    (`1. Acme`), a citation marker (`[2]`) and an ordinal (`두 번째`,
    `三つ目`, `第三`, `12वां`, `twenty-first`). A year is a number like any other.
  - A gold that states no number or several (`1990-1995`, `2 or 3`, `3 (as
    of 2024)`) is matched as a phrase: `Acme has 3 suppliers as of 2024`
    does not match `3 (as of 2024)`.
  - Known limits: which number is the count is not read, so a line that
    also writes the gold as a condition, a comparison or another quantity
    matches (`3 suppliers have more than 4 plants` matches 4; `It has 5
    vendors, not 3` matches 3), and a gold of 0 is missed beside any number
    of its own (`No supplier joined in 2023` asked about last year). An
    answer that declines in its own words is read like any other (`There
    is no information on lot 7` asked about lot 7 matches 0); one the
    pipeline marks `abstained` scores 0. These nuances are the LLM judges'
    (`ragas`) in the same run. A dot groups no thousands
    (German `3.000` reads as 3), and a gold's digits before a scale word
    are read without it (the gold `2 million` is 2, so `2 billion` matches
    it). Digits grouped in threes by a space, as SI and ISO 80000-1 write
    them, are one number: with a thin, no-break or narrow no-break space
    only that (French typography's narrow no-break space reads as a
    comma does), with a plain space also each group (`3 500` states 3500,
    3 and 500, since a plain space separates two numbers too; the gold
    `3 500` is 3500). So are digits in India's grouping (`5,00,000`). A Han
    numeral without a counter after it is no number (`答案是二十一。` states none;
    `共有二十一家。` states 21). A dash glued after a letter of a script
    that writes no space between words is a minus sign in a name too
    (`新冠-19` states -19, so the gold 19 does not match it), one glued
    after a Hangul letter a hyphen even where a sign was meant
    (`기온은-5°C이다` states 5), and a range that writes its unit on its
    first number only reads the second as negative (`2020年-2021` states
    2020 and -2021).

  `set` scores 1.0 when every one of `metadata.answer_items` appears in the
  answer, in any order or layout (a numbered list too); with
  `metadata.answer_candidates` (the names the answer picks from,
  `prepare-benchmark structural` writes every vendor) the candidates the
  part that answers names must be exactly those items, so an answer
  listing every vendor scores 0. That part is the extracted span (with
  `extracted`, when it did not fall back), else the answer's first line
  and the list items right after it (blank lines
  between them skipped, bullets and enumerators such as `1.`, `1、` and
  `・` dropped): a later `Delta is fourth` names no candidate.
  With `metadata.decline_is_correct` (a question about something the data
  does not hold) a decline scores 1 on every `answer_match` metric. A
  Korean counter (`곳`, `군데`, `가지`, `개사`) keeps a number's value like a
  unit (`3` matches `3곳입니다`).
- **Yes/no golds** (each language's `LanguageProfile.polarity_words`:
  `yes`/`no`/`nope`, Spanish `sí`/`no`, French `oui`/`non`, German
  `ja`/`nein`, Italian `sì`/`no`, Portuguese `sim`/`não`, Russian `да`/`нет`,
  Vietnamese `có`/`vâng`/`không`, Hindi `हाँ`/`नहीं`, Hebrew `כן`/`לא`, Arabic
  `نعم`/`بلى`/`لا`/`كلا`, Korean `예`/`네`/`아니요`/`아니오`/`아닙니다`,
  Chinese `是`/`对`/`否`/`不是`/`没有`, Japanese `はい`/`いいえ`; Thai has none,
  as its unspaced text sets no yes/no word apart) are scored by the polarity
  of the first yes/no word that answers the question, as in HotpotQA. A word
  with a second meaning (`ambiguous_polarity_words`: `no`, `non`, `não`,
  `sim`, `ja`, `нет`, `có`, `không`, `नहीं`, `לא`, `لا`, `네`, `예`) answers
  only when punctuation or the line end follows it (`there is no clause`,
  `não há dúvida`, `нет долгов`, `네 가지`, `(예: …)` and `No. 5` are not
  answers, so `네, 맞습니다` answers yes but `네 맞습니다` does not).
- **`exact_match` and `token_f1`** score the part of the answer
  `evaluation.answer_span` names. SQuAD, HotpotQA and MuSiQue score a short
  predicted answer (a span such as `Depot`) against the gold answer, while
  the answer prompt writes a one-sentence answer and then its support, so
  the whole answer would score its length as much as its correctness:
  - `first_line` (default, free): the answer's
    [first line](#answer_match), the one-sentence answer (`Depot stores widgets for
    Vendor.` scores token F1 1/3 against `Depot`; EM still under-counts).
  - `extracted`: the `models.roles.answer_span` model (fast tier; prompt
    `custom_prompts.answer_span_extraction_*`) copies the short span out of
    the answer, one call per distinct question and answer, reused across
    repeats and strategies. A failed call, an empty reply or a span that is
    not in the answer is scored on the first line instead and counted in
    `answer_span_statistics.fallbacks`; a call that fails for a reason no
    answer causes (the model out of reach, no access or valid credentials,
    a model the provider refuses, capacity refused after the retries, a
    timeout) fails exact match and token F1 for the item (`failed_metrics`,
    under `--max-failure-rate`) and leaves `answer_contains` scored. A span the model gives as none
    (`NO_ANSWER`) scores exact match and token F1 0 and is counted in
    `answer_span_statistics.empty` (`answer_contains` reads the first line
    then). A yes/no span (`no` for `The clause
    does not apply.`) need not be written in the answer, but it is the span
    only when the gold answer (or an alias) is a yes/no word; for any other
    gold it falls back the same way. This is the setting for numbers
    close to the papers'.
  - `full`: the whole answer.

  Each report records `answer_span` and the `scored_span`. The normalization
  is SQuAD v1.1's after the fold entity names key by (`match_fold`: the invisible format characters dropped,
  `Micro\u00adsoft` is `Microsoft`, and with them the zero-width joiners, which only shape letters; NFKC; the
  decimal digits of every script read as ASCII, `১৮১৫` and `۱۸۱۵` are `1815`, and so are the percent sign, the
  separators and the comma of an Arabic number, `٩٦٫٤٪` is `96.4%` and `1،200` `1,200`, as the number rule reads
  them; Arabic short vowels and Hebrew points dropped; casefold, `Straße` is `STRASSE` and `İZMİR` is `İzmir`
  (the dotted capital `İ` reads as `i`, the dotless `ı` as itself)),
  a dash or a tilde that is no minus sign read as a space, other
  punctuation and English articles removed (the `A` of `A+` and `A$5` is
  none), whitespace collapsed (a plain space that may group digits is read
  both ways, and the higher score counts: `3 500` equals `3500`); for an
  answer in German, Spanish, French, Italian or Portuguese that
  language's articles too, every French and
  Italian elided word split off first (`d'Avignon` is `d avignon`), and in
  those languages and Russian its written numbers read as numbers
  (`vingt-quatre`, `treinta y dos`, `vierundzwanzig`, `Zwei Millionen`,
  `три тысячи`; two side by side, `deux trois`, are none) and its words
  for none as 0 (`aucun`, `kein`, `ningún`, `ни одного`), in place of the
  English ones, an ordinal's tens no number (`vingt-troisième`); the
  answer's language is the question's, recorded as
  `answer_language`), keeping punctuation that changes meaning
  (`-5`, `1.5`, `C++`); `evaluation.answer_normalization: official_squad` is
  the official script (MuSiQue's evaluation uses it too) and `hotpotqa` adds
  HotpotQA's rule that a `yes`/`no`/`noanswer` span or gold earns token F1
  only when the two are equal. Under `default` token F1 tokenizes by script
  (`token_f1_tokens: script_aware_v2` in each report): a Han, Hangul or Kana
  letter is a token of its own, as the CMRC 2018 and KorQuAD 1.0 scripts
  score Chinese and Korean by character (they split Latin words and
  numbers too; these stay whole), and so is a Thai, Lao, Myanmar or Khmer
  letter or vowel sign; Hebrew, Arabic and Amharic proclitics on a gold word
  (`בירושלים` for `ירושלים`) cost nothing; a run of Korean particles or copula
  endings from their closed class attached to a gold word (`서울은`,
  `서울에서는`, `서울입니다` for `서울`) is dropped first, which KorQuAD
  does not do: so `東京都です` scores 0.75 against `東京都` and
  `서울대학교` 0.57 against `서울` (other Hangul after a gold word is
  another word). `answer_contains` keeps the wider rule (such a run, or any
  one to three Hangul syllables, after a gold word). Under `official_squad` and `hotpotqa` tokens are
  whitespace words, as in those scripts (`whitespace`), so for Chinese and
  Japanese token F1 degrades to exact match there. Exact match compares
  whole strings, so a Korean particle or a CJK copula still makes it
  under-count.
