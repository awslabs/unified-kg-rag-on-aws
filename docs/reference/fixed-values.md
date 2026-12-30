# Fixed values

A number that changes what is retrieved, extracted or answered is a
configuration field with an evidence tag, or a fixed value. Every number
bound to a name in the package is
listed with its reason in `tests/fixtures/numeric_constants.py`, which a
unit test keeps complete: the module-level constants and the upper-case
class attributes. None of these is configurable. The upper-case class
attributes are listed below with their reasons, and so is every unmeasured
constant (a unit test checks that each unmeasured one is named here). A
number a function holds without a name, such as the neutral importance 0.5
of an entity whose own is unknown, is in neither list.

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
  searched ones (no graph-shaped question set to measure them on), and its
  planner is shown at most 50 entity types, 50 relationship types, 100
  patterns and 30 properties (the defaults of `schema_text`,
  `graph_query.py`) before `search.structured.max_schema_tokens` cuts. A cut context text breaks at a space only within its last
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
  `DEDUP_N_GRAMS` (3)-grams (`loader.py`); and a one-line section of at most
  `_NOTHING_MARKER_TOKENS` (3) tokens reads as "nothing here"
  (`llm/langchain.py`).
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
  `budget_tokens`, not an effort) when a call reasons without an effort. It
  equals the `low` effort's budget, and `RAGInput.effort` sets the budget per
  query.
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
  names of the MuSiQue index of the [Hybrid weights](../concepts/evidence-runs.md#hybrid-weights) run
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
