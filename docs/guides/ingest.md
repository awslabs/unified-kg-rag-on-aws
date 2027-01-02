# Ingestion

> 🇰🇷 한국어판: [ingest.ko.md](./ingest.ko.md)

Ingestion turns a directory of documents into a knowledge graph in the graph
and vector stores. `run-ingestion --source-directory <dir>` runs the 13 stages ([Design §4](../design/ingestion.md#4-ingestion-pipeline) shows them),
checkpoints each one, and resumes after the last valid stage when re-run with
the same `--pipeline-id`. With the doc-status registry on it is incremental
([Incremental indexing](./incremental.md)).

Every flag with its default: [CLI Reference](../reference/cli.md#run-ingestion).
Which indexes a run writes, and which documents it may delete, follow from its
namespace and source scope ([Scopes and namespaces](../concepts/scopes-and-namespaces.md)).
A Korean or mixed-language corpus: [Multilingual corpora](./multilingual.md).

<a id="pipeline-stages"></a>

## The 13 pipeline stages

In run order; `--enabled-stages` / `--resume-from-stage` take the **names**
(case-insensitive):

1. **`document_parsing`**: text per format (`.pdf`, `.txt`, `.csv`, `.json`,
   `.md`, `.html`; `.docx` with the `docx` extra), see
   [source formats](../troubleshooting.md#which-source-formats-are-read).
   With the doc-status registry on, only the files whose bytes or parser
   changed since they were indexed are parsed.
2. **`document_loading`**: the run's corpus (MinHash dedup, incremental
   filter); without `document_parsing`, pre-parsed `Document` `.json` files,
   each an object with `document_id`, `file_name`, `file_path` (all required)
   and the text as `page_content`.
3. **`text_chunking`**: text units (`processing.chunking`).
4. **`translation`** (optional): to `target_language`; a no-op when source
   equals target and there are no extra targets.
5. **`graph_extraction`**: entities and relationships per chunk (LLM).
6. **`gleaning`** (optional): refinement passes (`processing.gleaning`).
7. **`graph_resolution`**: merges duplicate entities and relationships (name
   variants; similar names with `processing.fuzzy_entity_resolution`).
8. **`claim_extraction`** (optional, off by default): factual claims.
9. **`claim_resolution`** (optional): dedupes the claims.
10. **`graph_analysis`**: builds the graph, logs its size, density and connected components.
11. **`community_detection`**: Leiden clustering and LLM community reports
    (only when `indexing.methodologies` selects `graphrag`).
12. **`indexing`**: writes to OpenSearch and Neptune (and the registry when
    enabled).
13. **`summary_tree`** (only when `indexing.methodologies` selects
    `raptor`): RAPTOR's summary tree over the stored text units, which the
    `tree` strategy searches ([below](#a-raptor-summary-tree-opt-in)).

A run includes the stages its [methodology profile](#methodology-profiles)
needs. An explicit `--enabled-stages` list wins: a listed stage runs and an
unlisted one does not, and a WARNING names each selected methodology that an
unlisted stage leaves out of the index. A listed stage that no selected
methodology needs (`community_detection` without `graphrag`, `summary_tree`
without `raptor`) stops the run before any model call (exit 2): the message
names the methodology to add to `indexing.methodologies` (`--methodologies`).

## Examples

```bash
# Full build
run-ingestion --source-directory ./documents --config-path config.yaml

# Keep the stage cache in S3 so a fresh task can resume
run-ingestion --source-directory ./documents --config-path config.yaml \
  --s3-sync --s3-bucket-name your-bucket

# Resume an interrupted run from a stage
run-ingestion --source-directory ./documents --config-path config.yaml \
  --pipeline-id <id> --resume-from-stage graph_extraction

# Run only specific stages
run-ingestion --source-directory ./documents --config-path config.yaml \
  --enabled-stages DOCUMENT_PARSING,TEXT_CHUNKING,GRAPH_EXTRACTION

# Write the namespace tenant-a with LightRAG only, rebuilt from the whole
# corpus once (query it with run-rag --namespace tenant-a)
run-ingestion --source-directory ./documents --config-path config.yaml \
  --namespace tenant-a --methodologies lightrag --reset
```

`--namespace`, `--methodologies` and `--reset` set
`processing.document_parsing.namespace`, `indexing.methodologies` and
`indexing.reset` for that run only; the banner prints the run's
**Index Namespace** as `run-rag` does.

## Resume vs. force-rebuild

Without `--force-rebuild`, completed stages are cached and skipped on a
re-run:

- `--pipeline-id <id>` resumes that run at the first failed or incomplete
  stage (within `--enabled-stages`); a stage switched on since (gleaning,
  claims) counts as incomplete. Without `--pipeline-id` a run gets a new id.
- If the corpus or config changed, the CLI lists the completed stages whose
  output is no longer cached and asks before recomputing them (`--yes`
  without a terminal).
- With incremental indexing, a resume whose extraction settings changed since
  its delta was computed restarts at `document_loading`, so the delta follows
  the new settings.
- `--force-rebuild` recomputes every stage and rewrites the cache; it also
  asks the model for every pre-chunk's boundaries, description summary and
  community report again and embeds every text again (see
  [S3 sync](#s3-sync)).

## S3 sync

`--s3-sync` keeps the stage cache in `s3://<bucket>/<prefix>/...`, uploaded
after every stage, so a fresh task resumes there. On SIGTERM (ECS
`StopTask`, a Step Functions timeout) the run uploads the running stage's
checkpoint and exits 143. A failed upload between stages is retried by the
next one; a failed initial download or final upload fails the run with
`CacheSyncError`. Expiry and the other caches:
[Caches and prefixes](../operations.md#caches-and-prefixes).

Across runs, the doc-status registry (`providers.doc_status.enabled`) keeps
unchanged documents from being embedded again: an incremental run embeds
only what its delta changes. Within what a run writes, unchanged text keeps
its stored vector, and unchanged chunk boundaries, translations, description
summaries and community reports keep their stored model answers, so a changed document or
a reset of an unchanged corpus pays only for what changed
([Design §4.4](../design/ingestion.md#44-pipeline-infrastructure),
[§5.2](../design/incremental.md#52-full-rebuild-indexingreset)).

## LLM response cache

`cache.llm_responses` (on by default). Every ingestion model response is
kept under `llm-cache/` in the run's cache directory (synced with it), so a
re-run with the same pipeline id repays only the calls a stopped or crashed
stage had not made. The key is the rendered prompt plus the model id, max
tokens, temperature and reasoning (on Ollama also the context window,
`num_ctx`).

- Only earlier runs' responses are served, each at most once per run; a
  response cut off at the output-token limit is not kept. Above temperature 0
  a re-run replays the earlier sample. The responses of a call that failed
  every attempt (one that never parsed), or whose graph or claims record
  failed to build, are dropped, so a re-run asks the model again for those
  units only; the late answer of a call abandoned on its timeout is not kept
  either.
- `--force-rebuild` serves nothing; query and evaluation calls are never
  cached.
- The cache grows by a few KB per model call and is read into memory at
  start; it is written in segments of `cache.llm_responses.flush_every`
  responses, so a killed task loses at most one segment. A stop also ends
  the retries of the model calls still running.

## Run budget and cost estimate

`run-ingestion --estimate` prices a corpus before a run: it parses it,
drops the near-duplicates `processing.deduplicate` would, and chunks it (no
model call, no store, nothing written) and prints, per stage,
the model calls, input and output tokens and USD a full build would cost,
priced by `models.prices` ([Evaluation: Comparing strategies](./evaluate.md#comparing-strategies)
shows the price entries; `--output-format json` prints the estimate as JSON):

```bash
run-ingestion --source-directory ./source --config-path config.yaml --estimate
```

- Counted from the text units: the intelligent chunker's boundary calls,
  the translation, the graph extraction, the gleaning rounds (all
  `max_rounds`: an upper bound, since a round re-sends only the units the
  last one added to; each reads its unit's extraction, counted at the
  extraction's estimated output) and the claims (at most one per unit). Each call is its
  prompt's templates plus the text it reads, by the token estimate the usage
  records count a call's start at. A fake-model run of a test corpus checks
  it: the calls of each stage within 15% of those the run made, and the
  input tokens of the extraction and the claims within 15% of what the same
  estimator counts in the prompts the run sent. That checks the prompts the
  estimate assembles, not a model's tokenizer: the tokens Bedrock reports
  can differ. Translated into another language, the extraction, gleaning
  and claims read the translation, whose length is known only once it is
  written: they are counted at the source text and marked `about`. So are
  the per-unit stages of an intelligent chunking that asks for boundary
  answers: its units are cut here as without the answers.
- Output tokens are estimated per stage, at a number of tokens per call
  plus a number per token of the text the call reads, measured on real
  builds with the default models (2026-12-04; Sonnet 5.5 for the extraction
  and gleaning, Haiku 5.5 for the chunking; `STAGE_OUTPUT_RATES` in
  `unified_kg_rag/domain/ingestion/estimate.py`):

  | Stage | Per call | Per text token | Held-out builds: estimate against the real output |
  |---|---|---|---|
  | `graph_extraction` | 1,600 | 7.1 | -7% to +21% |
  | `gleaning` (all `max_rounds`) | 1,300 | 2.9 | -4% to +24% |
  | `text_chunking` | 0 | 0.36 | -43% to +359% |
  | `claim_extraction` | 1,600 | 7.1 | not measured (the extraction's rate) |
  | `translation` | 0 | 1.0 | not measured (a translation restates its text) |

  The rates were fitted on two English builds (1,895 MuSiQue paragraphs of
  about 130 text tokens a unit, 10 Wikipedia lead sections of about 680;
  the chunking on the leads and the KorQuAD/JSQuAD/CMRC build, as the
  paragraphs ask for no boundary answer) and checked on ten held-out builds: MuSiQue, an injection overlay,
  KorQuAD/JSQuAD/CMRC, Korean, Japanese and Chinese Wikipedia leads (two
  builds each of the Korean, Japanese and Chinese leads) and a second build
  of the English leads. Each band is the range of those builds, one build
  of each corpus, not the spread of repeated builds of one: a later
  incremental build of the 10 English leads (2026-12, one build) wrote 13%
  more gleaning output than the estimate (-13%, outside the band) and its
  extraction within it (-3%), while the gleaning USD estimate stayed above
  the build. The chunking band also covers the builds recorded since
  (`tests/fixtures/estimate_builds.py`): -43% and -39% on 500 and 150
  KorQuAD contexts, +51% on 24 files of mixed formats, and +15% to +359% on
  one or two long articles, whose chunking makes one or two calls. Its row
  was 0.1% to 2% of those estimates' USD.
  What a call writes grows with the text it reads, not with its
  prompt: an extraction writes about 2,500 tokens for a paragraph and
  6,500 for a lead section. Another model writes another amount (its
  output ratio, below). In USD (MuSiQue M and S-smoke, KorQuAD/JSQuAD/CMRC, the Korean leads) the
  extraction came within +3% to +10% of the builds, and gleaning above them
  by 38% to 46%: its row prices every round and no prompt-cache
  discount, where a run re-sends only the units the last round added to
  and reads the cached prompt at a twentieth of the input price.
- The community reports (the `community_detection` stage, with the
  summaries of their members' descriptions) depend on the graph the
  extraction finds, so they are estimated, `about`, from the output the
  extraction row is estimated to write (its `graph_extraction` row, which
  counts both a unit's records and its text: a MuSiQue paragraph of 130
  tokens names about as many entities as a lead section of 680), at rates
  fitted on the four large real builds of the 2026-12 campaign
  (`GRAPH_DEPENDENT_RATES` in `unified_kg_rag/domain/ingestion/estimate.py`;
  the builds in `tests/fixtures/estimate_builds.py`); input is priced at
  the full input rate, as every row:

  | Stage | Calls per extraction output token | Input per extraction output token | Output per extraction output token | Builds: calls estimated against made |
  |---|---|---|---|---|
  | `community_detection` | 0.000545 | 2.26 | 0.96 | -13% to +6% (each large build left out of the fit: -17% to +12%); small builds -44% to +63%; later held-out builds -11% to +32% |

  The large builds: MuSiQue M (1,895 paragraphs) and the Korean, Japanese
  and Chinese Wikipedia leads (453 units) on Sonnet 5.5, and two
  MuSiQue L slices (600 and 250 paragraphs) on Haiku 5.5 for every role;
  the output rate is the Sonnet builds' only (Haiku 5.5's is its output
  ratio, below). Per text-unit token, the rate before (0.0044 a token,
  fitted on one 15,743-token build) put their calls 40% to 64% low. Five
  small held-out builds (6 and 16 units of two English Wikipedia articles,
  three extraction models) came within -44% to +63%: a small graph's
  community count varies with the model that extracts it. Three later
  held-out builds on Haiku 5.5 for every role (505 and 152 KorQuAD
  contexts, 561 one-sentence MuSiQue units) came within -11% to +32%.
- Every output rate above is the default models' (`output_rate_model`
  names the model each row's rate was measured on). A row on another
  model is at that model's output ratio to it where one was measured
  (`OUTPUT_RATIOS` in `unified_kg_rag/domain/ingestion/estimate.py`, under
  any inference-profile prefix; each row's `output_ratio`, and a note
  under the table names them); a row on a model without one keeps the
  rate's amount, which that model does not write, and a warning under the
  table names its rows, as another names the rows no build measured (the
  claims, the translation). A ratio is the real output of the two MuSiQue L slices
  built on Haiku 5.5 for every role (about 120 text tokens a unit) over
  their estimate at the rates; the calls and input tokens stay the
  rates'. Each row below is the estimate at the ratio against the output
  of a build (`tests/fixtures/estimate_builds.py`):

  | Haiku 5.5 (`anthropic.claude-haiku-5-5`) | `graph_extraction` | `gleaning` | `community_detection` |
  |---|---|---|---|
  | Output ratio | 1.79 | 1.83 | 2.42 |
  | MuSiQue L, 600 and 250 units (fitted) | -1% to +2% | -3% to +7% | -4% to +2% |
  | KorQuAD, 505 and 152 units of about 400 text tokens | -15% to -14% | -20% to -19% | -13% to -5% |
  | Two English Wikipedia articles, 16 and 6 units of about 1,000 to 1,100 | +1% to +4% | +51% to +112% | +44% to +62% |
  | MuSiQue L first sentences, 561 units of about 40 | +74% | +108% | +44% |

  The ratio holds on units like those it was fitted on. On the KorQuAD
  contexts the extraction and gleaning came 14% to 20% low, and on the
  one-sentence units Haiku wrote about the rates' own amount; the gleaning
  of the small builds and of the one-sentence units also stopped early
  (50% to 69% of the rounds the row counts, against 89% to 99% on MuSiQue
  L and KorQuAD), which the row's `at most` bound allows.
- What the whole run estimate is worth, on those twelve builds, against
  the run's USD: the Sonnet 5.5 builds +10% to +25%, the Haiku 4.5 builds
  (no ratio measured) -0.4% and +4%, and the Haiku 5.5 builds -8% to +13%
  on 150 or more units of a paragraph or longer (MuSiQue L, KorQuAD; 32%
  to 45% low at the rates alone), +43% and +65% on the two small builds
  and +95% on the one-sentence units. Two errors pull it apart. Every row
  prices input at the full input rate, while 47% to 57% of a large build's
  real input was prompt-cache reads, billed at a tenth or less (on the
  Sonnet builds the estimate is 18% and 25% high for it). And what a model
  writes varies with the corpus more than one ratio follows (above). Read
  the estimate as a band of about -10% to +25% on a corpus like those, up
  to twice the run's USD on a small corpus or very short units, and set
  `processing.max_run_usd` with room over it.
- Named, not estimated: the other stages whose calls depend on the
  extracted graph (the description summaries of the resolution and the
  summary tree).

`processing.max_run_model_calls` and `processing.max_run_usd` (off by
default) cap what one run may spend. The model call that would pass one is
not sent: the run stops, once the calls already sent have answered (`RunBudgetExhausted`;
`run-ingestion` exits `1` with the pipeline id, `error_class`
`limit_exceeded` and the calls the run paid for, the stopped stage's
included (`token_usage`, and `cost_usd` when `models.prices` prices them,
as a completed run's JSON result has),
in its JSON status and its stop line, and the console's Ingest page offers
to resume it; the stopped stage's calls are published as its
`llm_calls_<stage>` metrics too), its
finished stages checkpointed and its responses in the
[LLM response cache](#llm-response-cache). A re-run with the same pipeline id
(the stop's message names it; from Python, `pipeline.pipeline_id`, the id
an `insert_documents` call without a `pipeline_id` was given)
resumes at the stage it stopped in and pays only for the calls not yet
answered; each run gets the budget anew, and a cached response is no call
(nor holds the budget while it is looked up).
`max_run_usd` prices the calls so far at the tokens they reported and those
in flight at their estimated input, and the stop waits for the calls in
flight, so a run can end past it by their output. `run-ingestion` refuses
a `max_run_usd` run whose stages call a model without a price before any
stage runs: it exits `2` (`error_class` `configuration`) naming the model
and its roles. A pipeline run from Python, or a call the check did not
foresee, stops at that model's first call instead, naming it. Embedding
requests count in neither.

## Large and heterogeneous corpora

- **Large:** raise `processing.max_concurrency` as far as the Bedrock quota
  allows; keep `indexing.neptune.index_concurrency` at `1` unless you measured
  a gain (concurrent write batches conflict on shared vertices and retry);
  the doc-status registry
  (`providers.doc_status.enabled`) makes later runs pay only for changed
  documents. On Neptune, `indexing.neptune.vertex_ids: custom` looks vertices
  up by vertex id rather than by the `id` property. Switching an existing
  graph needs one full build ([Custom Neptune vertex ids](../operations.md#custom-neptune-vertex-ids)).
  Graph expansion takes a hub's neighbours in id order
  (`search.graph_expansion.deterministic_order: true`, the default), so a rebuild
  returns the same results, at the cost of reading every neighbour of each
  expanded hub (on Gremlin Server, 6.8 to 23.2 ms per query for
  2,500-neighbour hubs; unmeasured on Neptune). If hub-heavy queries are
  too slow, `false` takes the first neighbours Neptune returns instead.
- **Community reports:** a report's prompt packs the community's
  relationships edge by edge, each with its two entities (and their claims
  with claim extraction on), into
  `graph.community_detection.report_generation.max_report_context_tokens`
  (4000). MS GraphRAG uses 8000 with `max_cluster_size` 10: if reports of
  large communities cover too few relationships, raise the budget (more input
  tokens per report call) or lower `max_cluster_size` (more, smaller
  communities and report calls).
- **Files read:** every file under the source directory with a supported
  suffix, except hidden files, files under a hidden or `__pycache__`
  directory, and files that resolve outside the directory (a symlink leading
  elsewhere; a WARNING names them). A file or folder that cannot be read, or
  whose name is not UTF-8, stops a full build; an incremental run keeps its
  documents
  ([Keep the corpus in place](./incremental.md#keep-the-corpus-in-place)).
  A text format (`.txt`, `.md`, `.csv`, `.json`, `.html`) is read
  as UTF-8, else in the encoding its HTML or XML head declares, else in the
  detected one: for a text in the Latin, Greek or Cyrillic script, the code
  page in which its words are written in the alphabet of one language. A file
  whose encoding is not detected (a binary file with a text suffix) fails to
  parse and counts as failed. If detection picks a neighbouring encoding (it
  can for a file of a few words, or in an old DOS or Mac page), set
  `processing.document_parsing.encoding`: the next run parses again the files
  that are not UTF-8 (a UTF-8 file keeps its record). A `.csv` file is split
  at the separator its rows use: the comma, `;`, a tab or `|`, or the one
  that a first line such as `sep=;` names.
- **Multilingual:** see [Multilingual corpora](./multilingual.md).
- **Heterogeneous domains:** tune `entity_types` to the union of the domains,
  or give each its own [namespace](../concepts/scopes-and-namespaces.md#namespace).

## Methodology profiles

`indexing.methodologies` (default `[graphrag, lightrag]`) selects what a run
builds ([profiles](../concepts/overview.md#methodology-profiles)):

```yaml
indexing:
  methodologies: [lightrag]   # mix, hybrid, naive, ppr, iterative: no communities, no reports
```

- **What it skips.** Without `graphrag` no run does the Leiden pass or a
  report call; everything else (extraction, gleaning, summaries, the
  relationship vectors) is what LightRAG reads. A config from before this
  setting with `graph.community_detection.enabled: false` builds the same
  profile; one with `indexing.opensearch.build_relationship_vector_index:
  false` builds `graphrag` alone. An unknown name fails the load naming the
  valid ones, and so does a selection those switches leave nothing of.
- **Without reports.** `graph.community_detection.report_generation.enabled:
  false` keeps the Leiden pass and skips the report calls: the namespace
  holds `graphrag` for `local`, while `global` and `drift`, which answer
  from the reports, are refused naming the switch (a WARNING at load says
  so) and `auto` leaves them out. Turning the switch off for a namespace
  that holds reports, or claim extraction off for one that holds claims,
  stops maintaining them like removing a methodology (below): refused while
  the namespace holds another source scope's documents. Turning claim
  extraction on for a namespace without claims rebuilds it once, as adding
  a methodology does (the stored claim records are reused, so only the
  units without one are asked).
- **What the namespace holds.** Each run records it in the build record
  (`artifacts`, `methodologies`, the `document_filter_keys` its documents
  carry, and with the registry the `source_scopes` whose documents it
  holds). A query whose strategy reads a methodology
  the namespace does not hold is refused before any model call
  (`MethodologyNotIndexedError`; `run-rag` and `run-eval` exit 2), naming what it holds
  and how to add it: a re-run over the corpus of its one source scope, or,
  for a namespace of several, a namespace of its own or a reset.
- **Adding one later**, say `graphrag` after a `[lightrag]` build, builds
  only what it adds. With the doc-status registry the next run finds the
  namespace without communities and rebuilds it once (`indexing.reset`, a
  WARNING says so), reusing the stored chunk boundaries, extractions,
  description summaries and vectors: its new model calls are the community
  reports. A namespace that also holds another source scope's documents is
  refused instead (exit 2): the rebuild from one corpus would delete them.
  The rebuild deletes the stored documents the corpus lacks, so it asks
  before deleting more than `indexing.max_deletion_share` of them
  ([Incremental indexing: Mass deletions](./incremental.md#mass-deletions)).
  Without the registry every run is a full build and reuses the
  same; a re-run of the same `--pipeline-id` runs only `community_detection`
  and `indexing` from its stage cache.
- **Removing one** stops the runs from maintaining its artifacts: the next
  run of the namespace, one with an unchanged corpus too, records them gone
  and its strategies are refused from then on. The methodologies are the
  namespace's, so while it also holds another source scope's documents a
  run with fewer is refused before any model call (`ConfigurationError`,
  exit 2, nothing written), naming the scopes: it would stop maintaining
  the methodology for their documents too, and adding it back needs the
  rebuild a run of one corpus is refused (not for `raptor`: its tree is
  built again from every stored text unit on the next run that selects it,
  so the refusal says no rebuild is needed). Run with the namespace's
  methodologies, give the corpus a namespace of its own
  (`processing.document_parsing.namespace`), or rebuild from one corpus
  with `indexing.reset: true`, deleting the others. `insert_documents` and
  `delete_documents` are refused alike.
  Nothing is deleted. To delete them, run once with `indexing.reset: true`
  and the remaining methodologies (the extraction records stay, so adding
  the methodology back later extracts nothing again): the rebuild replaces the community-reports
  index with an empty one, drops the graph's community vertices and, without
  `raptor`, deletes the summary tree's indices (those of a build killed
  before it swapped in too). Without the registry every run is a full build,
  so the next run deletes them.

## A RAPTOR summary tree (opt-in)

`raptor` (not a default) builds a summary tree after indexing: the stored
text units are clustered by their vectors, each cluster is summarized
(`models.roles.summary_tree`, the default tier), the summaries are
clustered and summarized again, up to `indexing.summary_tree.max_levels`
(5), and the tree is written into its own index for the `tree` strategy
([Retrieval](../concepts/retrieval.md#search-strategies--when-to-use-which)).
Opt-in: on multi-hop questions it answered better than `naive` but well
below the graph strategies, in one repeat on one corpus ([evidence](../concepts/defaults-and-evidence.md#raptor-summary-tree)).

```yaml
indexing:
  methodologies: [raptor]                     # text units and the tree only
  # methodologies: [graphrag, lightrag, raptor]  # the tree beside the graph
  summary_tree:
    algorithm: kmeans          # or gmm (RAPTOR's Gaussian mixture; slow over a few thousand text units)
    partition_by: [category]   # optional: one tree per filter value
```

- **What `raptor` alone runs.** Parsing, loading, chunking, translation
  (when on), indexing and the tree: no graph extraction, gleaning,
  resolution, claims or communities, so a `raptor`-only namespace pays
  for the summaries alone: about one call per five or six text units, so
  the cost per corpus token grows as the chunks shrink and with the
  reasoning effort. On the MuSiQue benchmark index the tree on the fast
  tier (`models.roles.summary_tree: fast`) cost well under a dollar, against
  hundreds for its graph ingestion
  ([evidence](../concepts/defaults-and-evidence.md#raptor-summary-tree); the
  default tier's estimate: [Design §6.5](../design/retrieval-hipporag-raptor.md#65-raptor-summary-tree-raptor-tree-opt-in)).
  `tree`, `naive` and `simple` serve it; `auto` falls back to `tree`. It
  writes no graph store, so it needs no Neptune endpoint. A graph the
  namespace held before is left as it is by an incremental run; a full
  build (`indexing.reset: true`, or any run without the registry) deletes
  it, as it empties the vector indices of what it no longer builds, when a
  graph endpoint is configured. Without one the graph stays: run that reset
  once with the endpoint set to delete it.
- **`gmm` and size.** The time its clustering takes grows about with the
  square of the text units: on one CPU and 1,024-dimension vectors 3 s for
  1,000, 23 s for 3,000 and 3.6 minutes for 10,000, where `kmeans` took 4 s.
  An incremental run that changes one document takes it again.
- **Adding `raptor` later** builds only the tree, on the next run (an
  unchanged corpus included) or with `run-ingestion --enabled-stages
  summary_tree`, from the stored text units: no re-extraction and no
  rebuild of the namespace. The stage reads only the stores, so the
  `--enabled-stages summary_tree` run works under the pipeline id that
  built the namespace even when an upgrade changed the earlier stages'
  cache keys, and it runs no earlier stage. Either way `raptor` must be in
  `indexing.methodologies` of that run (`run-ingestion --methodologies
  graphrag,lightrag,raptor --enabled-stages summary_tree`): an
  `--enabled-stages summary_tree` run without it is refused before it starts.
- **Incremental runs** rebuild the tree from the stored text units and swap
  it in. A cluster whose children are unchanged takes its stored summary (no
  model call); the clustering starts from a sample of the node ids that a
  small delta barely moves, so most clusters survive one. A removed
  document's summaries, and every summary above them, are deleted with its
  text units, before the tree is built again, so no summary of removed text
  is served even when the run stops in between. `refresh: on_reset` keeps
  the tree until a reset (removals still delete their summaries), unless
  some of its summaries failed: that tree is built again on the next run.
- **Filters.** A summary keeps a document filter key only when all its
  documents share the value, so under a filter it is kept only when all its
  documents pass; `partition_by` keeps whole trees pure on those keys.
- **Languages.** Summaries are written in the index language (the target
  language when translation runs, the source language otherwise), and their
  text is analyzed with that language's analyzer.
- **Limits.** A tree holds at most `max_leaves_in_memory` (100,000) text
  units, and so do the trees read at once (a corpus split into several
  trees is read a batch of them at a time; the summaries of every tree,
  fewer than their text units, are held until the stage writes them all):
  their texts and vectors are clustered in memory, about 50 KiB of
  task memory per text unit at the peak (1,024 dimensions), so the default
  takes about 5 GiB of the task's 8 ([Capacity
  sizing](../operations.md#capacity-sizing)). Split larger corpora with
  `partition_by` or `scope: document` (one tree per document, RAPTOR's own
  setting; documents of fewer than three text units get none), or raise the
  limit with `fargate_memory`.

## Cost levers

LLM calls dominate cost: extraction (one or more calls per chunk), gleaning
(up to `max_rounds` per chunk), community reports, claims (one call per text
unit, off by default) and one answer per query. Levers: a
[methodology profile](#methodology-profiles) without `graphrag` (no
community reports), Haiku-class models for
the mechanical roles (the default for chunking, translation, map-reduce and
summarization), fewer gleaning rounds, a lower ingestion effort, claims
off, the caches and incremental indexing.

Gleaning is the largest of these levers (its share of a measured
ingestion: [evidence](../concepts/defaults-and-evidence.md#gleaning-rounds)).
`processing.gleaning.max_rounds` is 3; round 1 adds most of gleaning's
relationships and rounds 2-3 little more, and the answers measured with
round 1 alone favoured neither setting. Set `max_rounds: 1` (MS GraphRAG's
default) to keep most of that gain at about a third of the gleaning cost.

`aws.bedrock.ingestion_effort: low` lowers the reasoning effort of the
default tier's ingestion calls alone (queries keep `default_effort`): on a
measured slice it cut about a fifth of the ingestion cost with no
measurable difference in the answers
([evidence](../concepts/defaults-and-evidence.md#ingestion-effort)).
