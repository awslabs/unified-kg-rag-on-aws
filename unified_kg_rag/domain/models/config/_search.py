# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""The ``search`` section that groups the strategy and fusion settings."""

import functools
import logging
import math
from typing import Annotated

from pydantic import (
    AfterValidator,
    BeforeValidator,
    Field,
    model_validator,
)

from unified_kg_rag.domain.models.evidence import ESSENTIAL, evidence

from ..retrieval import (
    QueryLimits,
    SearchStrategy,
    SearchType,
)
from ._common import ConfigSection
from ._fusion import (
    DEFAULT_ANSWER_PROMPT_STYLES,
    AbstentionConfig,
    AnswerPromptStyle,
    CitationConfig,
    FusionConfig,
    HybridConfig,
    QueryOutputCeilingsConfig,
    RerankingConfig,
    TokenManagerConfig,
    _over_default_styles,
    _reject_auto_strategy,
    _reject_auto_style,
)
from ._graph_expansion import GraphExpansionConfig
from ._strategies import (
    DriftSearchConfig,
    GlobalSearchConfig,
    IterativeSearchConfig,
    LightRAGSearchConfig,
    LocalSearchConfig,
    PPRSearchConfig,
    StructuredSearchConfig,
    TreeSearchConfig,
)

# One stdlib logger for every module of the config package, named as the
# package (one module before the split): a filter on it sees them all.
_logger = logging.getLogger("unified_kg_rag.domain.models.config")


class SearchConfig(ConfigSection):
    auto_routable_strategies: Annotated[
        list[SearchStrategy], AfterValidator(_reject_auto_strategy)
    ] = Field(
        default_factory=lambda: [
            SearchStrategy.LOCAL,
            SearchStrategy.MIX,
            SearchStrategy.GLOBAL,
            SearchStrategy.ITERATIVE,
        ],
        min_length=1,
        description=(
            "Strategies the auto router may pick; its prompt describes exactly"
            " these, in this order (under filters, only those applying every "
            "filter key; none applying them refuses the filters). simple is left "
            "out by default because the "
            "graph strategies cover its direct lookups with graph context, and"
            " drift because it costs up to 27 LLM calls a query (local: 2), a "
            "price one misrouted question should not pay; add it to route to "
            "it. iterative, for questions that chain facts through an entity "
            "they do not name, adds latency to the queries it is routed to "
            "(docs/concepts/defaults-and-evidence.md#iterative-follow-up-rounds); "
            "leave it out to keep auto off it. Only the strategies "
            "the queried index namespace serves are offered (on a "
            "LightRAG-only namespace none of local, global and drift), and "
            "when nothing is left local, else mix, else the first strategy "
            "of a held methodology is used (tree on a raptor-only "
            "namespace); with one strategy left no router call is "
            "made. auto itself is rejected; ppr and tree load with a "
            "WARNING citing the measurement they were left out of the "
            "default on (docs/concepts/defaults-and-evidence.md), as the "
            "router was not measured choosing them. Every strategy stays selectable "
            "explicitly, and one reading what the namespace does not hold is "
            "refused."
        ),
        json_schema_extra=ESSENTIAL,
    )
    search_type: SearchType = Field(
        default=SearchType.HYBRID,
        description=(
            "How each index is searched when the query does not say "
            "(RAGInput.search_type None; run-rag and run-eval without "
            "--search-type): hybrid fuses a lexical (BM25) and a vector "
            "(embedding kNN) search, lexical and vector run one of them "
            "alone. Set it in a run-eval --arm overlay to compare hybrid "
            "with one side in one paired run. The console and the MCP "
            "server send their own (hybrid unless the caller picks one)."
        ),
    )
    hybrid: HybridConfig = Field(
        default_factory=HybridConfig, description="Hybrid search configuration"
    )
    fusion: FusionConfig = Field(
        default_factory=FusionConfig, description="Search result fusion configuration"
    )
    reranking: RerankingConfig = Field(
        default_factory=RerankingConfig, description="Reranking configuration"
    )
    global_search: GlobalSearchConfig = Field(
        default_factory=GlobalSearchConfig, description="Global search configuration"
    )
    local_search: LocalSearchConfig = Field(
        default_factory=LocalSearchConfig, description="Local search configuration"
    )
    drift_search: DriftSearchConfig = Field(
        default_factory=DriftSearchConfig, description="Drift search configuration"
    )
    lightrag_search: LightRAGSearchConfig = Field(
        default_factory=LightRAGSearchConfig,
        description="LightRAG dual-level keyword search configuration",
    )
    iterative_search: IterativeSearchConfig = Field(
        default_factory=IterativeSearchConfig,
        description="Iterative bridge follow-up search configuration (opt-in)",
    )
    ppr_search: PPRSearchConfig = Field(
        default_factory=PPRSearchConfig,
        description="HippoRAG 2 Personalized PageRank search configuration",
    )
    tree_search: TreeSearchConfig = Field(
        default_factory=TreeSearchConfig,
        description="RAPTOR summary-tree search configuration (opt-in)",
    )
    structured: StructuredSearchConfig = Field(
        default_factory=StructuredSearchConfig,
        description="Structured graph query (structured strategy) configuration (opt-in)",
    )
    graph_expansion: GraphExpansionConfig = Field(
        default_factory=GraphExpansionConfig,
        description="Graph expansion around the seed entities (every strategy "
        "that walks the graph, on every graph store)",
    )
    token_manager: TokenManagerConfig = Field(
        default_factory=TokenManagerConfig, description="Token management configuration"
    )
    max_concurrency: int = Field(
        default=10,
        ge=1,
        description=(
            "LLM calls and store requests one query keeps in flight at each "
            "level: the global map calls, the dynamic-selection ratings, the "
            "DRIFT primer calls and follow-up local searches; and within a "
            "search, its fetch-by-id batches (ids past the live index's "
            "id_batch_size), the global report browse's scope batches and a "
            "search's filter batches (lists past max_terms_count), and a "
            "filtered graph walk's per-vertex edge requests (each asks both "
            "endpoint sides, so up to twice that many); and the output "
            "guardrail's per-result checks of the model-written results, when "
            "the one check of them all intervenes. Each bound is its "
            "own and they nest: each DRIFT follow-up search, and each batch "
            "the retriever splits again, has one, so up to the square of "
            "this many requests. Per query, so concurrent queries (run-eval "
            "keeps processing.max_concurrency of them in flight) multiply it; "
            "lower it if a query's calls are throttled."
        ),
        json_schema_extra=evidence("operational"),
    )
    store_timeout_seconds: float = Field(
        default=30.0,
        gt=0,
        description=(
            "Seconds a query waits for one OpenSearch or Neptune request (and "
            "for opening a Neptune connection); a Neptune traversal, including"
            " its wait for a pooled connection, gets twice that. A store that "
            "does not answer fails the query instead of answering from no "
            "context. Ingestion keeps its own, longer limits."
        ),
        json_schema_extra=evidence("operational"),
    )
    query_timeout_seconds: float | None = Field(
        default=180.0,
        gt=0,
        description=(
            "Seconds one query (invoke, search or a stream) may take in all, "
            "from its admission (the read of the namespace's build record) "
            "to the saved answer; past it the query "
            "fails with QueryTimeoutError and its model and store calls in "
            "flight are cancelled (a Bedrock call already sent from a worker "
            "thread runs on through its own attempts, model_max_attempts x "
            "model_timeout_seconds at most, but the framework's transient "
            "retries start no new call past the deadline). A streamed answer "
            "must also deliver its first chunk within model_timeout_seconds "
            "of its model call. Under processing.ignore_errors the query "
            "returns the error answer instead, a deadline that passes during "
            "its admission too. null disables both deadlines."
        ),
        json_schema_extra=evidence(
            "operational", "#query-deadlines-and-model-timeouts"
        ),
    )
    query_max_model_calls: int | None = Field(
        default=None,
        ge=1,
        description=(
            "Model calls one query may make in all: the router, the query "
            "processing calls, the strategy's own and the answer. A call past "
            "it is refused before it is sent. global's rating and map calls, "
            "DRIFT's primer and follow-ups and iterative's rounds start only "
            "the calls that fit beside the answer, the rest recorded in "
            "metadata.degraded (reason query_limit); auto routes only to "
            "the strategies whose fewest calls fit and starts no speculative "
            "extraction, and fails with UsageLimitExceededError (error class "
            "limit_exceeded) before the router call when none fits; a query naming "
            "a strategy whose answer call does not fit abstains (reason "
            "query_limit). A retry of a call that failed transiently (a "
            "stream cut before its answer text) is that one call here, so it "
            "reuses the room its failed attempt held: one query can send up "
            "to its backend's query retry attempts (retry.model.max_attempts "
            "on Bedrock, retry.model_server.max_attempts on Ollama and "
            "OpenAI-compatible servers) times this many model calls, and the "
            "usage (like an ingestion run's processing.max_run_* budgets) "
            "counts every one of those attempts. Each attempt's client may "
            "also resend it (Bedrock's up to search.model_max_attempts "
            "requests; an OpenAI-compatible client's up to "
            "retry.model_server.max_attempts, before the response starts). "
            "RAGInput.limits.max_model_calls lowers it "
            "for one query. null (default): no cap."
        ),
    )
    query_max_input_tokens: int | None = Field(
        default=None,
        ge=1,
        description=(
            "Input tokens one query's model calls may read in all, each "
            "call counted at its start at the local estimate of its prompt "
            "(then at what the model reports). Enforced as "
            "query_max_model_calls (auto starts no speculative extraction "
            "under it either; a retried call counts once, at its latest "
            "attempt, so the calls sent can read up to the backend's query "
            "retry attempts times it, as for query_max_model_calls, before "
            "the clients' own resends; the usage counts those attempts). "
            "The fan-out and the optional calls keep for "
            "the answer its prompt, the question and the least context "
            "(a search, which makes no answer, keeps nothing), and for a "
            "named drift query its action's too; the answer's context is "
            "cut to what is left after that prompt and the question, less "
            "search.token_manager.context_window_headroom_ratio of it, and "
            "never past it at the meter's estimate. "
            "RAGInput.limits.max_input_tokens lowers it for one query. null "
            "(default): no cap."
        ),
    )
    model_timeout_seconds: float = Field(
        default=90.0,
        gt=0,
        description=(
            "Read timeout of the model clients a query calls (answer and "
            "query-time LLM calls, query embeddings, Bedrock rerank): how long"
            " one request may wait for the server's next bytes, which for a "
            "non-streamed call is its whole generation. Ingestion and "
            "evaluation-judge calls keep the 330 s Bedrock read timeout. On "
            "an OpenAI-compatible or Ollama server it caps "
            "providers.llm.timeout_seconds and providers.embedding."
            "timeout_seconds for query calls."
        ),
        json_schema_extra=evidence(
            "operational", "#query-deadlines-and-model-timeouts"
        ),
    )
    model_max_attempts: int = Field(
        default=2,
        ge=1,
        description=(
            "Attempts, including the first, that botocore makes for one "
            "query-time Bedrock request (read timeouts, throttling, 5xx); "
            "ingestion clients make retry.model.client_max_attempts. With model_timeout_seconds it bounds a"
            " stalled call to about model_max_attempts x "
            "model_timeout_seconds. Throttling and model errors past it are "
            "retried with backoff within the retry section's budget "
            "(retry.model.max_total_seconds)."
        ),
        json_schema_extra=evidence(
            "operational", "#query-deadlines-and-model-timeouts"
        ),
    )
    auto_speculative_extraction: bool = Field(
        default=True,
        description=(
            "For an auto query, start the query entity and keyword "
            "extractions that the routable strategies read, and the query "
            "translation, at the same time as the router call instead of "
            "after it: auto then costs the latency of the strategy it routes "
            "to plus nothing. The router prompt and its decision are "
            "unchanged. An extraction the chosen strategy does not read keeps "
            "running in the background: the query does not wait for it, its "
            "call is in the query's usage from its start (estimated_calls "
            "until it answers), its result fills the "
            "query_extraction_cache_size cache, and it is cancelled at "
            "query_timeout_seconds or when the chain closes. With the default "
            "routable strategies that is one extraction call on the default "
            "tier (models.roles.entity_extraction) per auto query (two when "
            "it routes to global), paid whatever the route. false runs them after the router, only for the strategy "
            "it picked."
        ),
    )
    query_extraction_cache_size: int = Field(
        default=1024,
        ge=0,
        description=(
            "Query translations and entity and keyword extractions a chain "
            "keeps in memory, "
            "keyed by the question, the target language, the model, the "
            "prompt text (a custom_prompts override is a new key) and the "
            "index namespace (no namespace reads by a cache hit what another "
            "was asked; a run-eval run's arms share across namespaces), least "
            "recently used dropped first. A repeated question (run-eval "
            "--repeats, the arms of a strategy comparison, a retry) reuses "
            "the extraction instead of calling the model again, so every "
            "arm searches with the same translation, entities and keywords. "
            "A failed extraction is not kept. 0 disables it."
        ),
        json_schema_extra=evidence("operational"),
    )
    answer_prompt_style: Annotated[
        dict[SearchStrategy, AnswerPromptStyle],
        BeforeValidator(_over_default_styles),
        AfterValidator(_reject_auto_style),
    ] = Field(
        default_factory=lambda: dict(DEFAULT_ANSWER_PROMPT_STYLES),
        description=(
            "Answer prompt per strategy: concise (a one-sentence direct "
            "answer and brief support, custom_prompts.answer_generation_*) "
            "or comprehensive (a multi-paragraph markdown answer that "
            "explains every key point, modelled on MS GraphRAG's global "
            "reduce prompt, custom_prompts.comprehensive_answer_*). The map "
            "is merged over the default {global: comprehensive}; every other "
            "strategy is concise unless named. On sensemaking questions, "
            "comprehensive global answers won comprehensiveness, diversity and "
            "empowerment against concise ones, also with a judge that compares "
            "only what each answer adds, at a higher cost per query, and "
            "lost directness (docs/concepts/defaults-and-evidence.md"
            "#answer-style). drift stays concise: comprehensive drift won the "
            "same way, but its p95 latency came close to the 180 s "
            "query_timeout_seconds, so raise that with {drift: "
            "comprehensive}. {global: concise} restores the earlier default. "
            "An auto query uses the style of the strategy it routes to. "
            "iterative uses its own entry (concise unless named), not that "
            "of its base (iterative_search.base), unlike "
            "citations.strategies."
        ),
    )
    output_ceilings: QueryOutputCeilingsConfig = Field(
        default_factory=QueryOutputCeilingsConfig,
        description="max_tokens of the short-answer query calls",
    )
    abstention: AbstentionConfig = Field(
        default_factory=AbstentionConfig,
        description="How an answer declines a question its context does not answer",
    )
    citations: CitationConfig = Field(
        default_factory=CitationConfig,
        description="Numbered answer contexts and the answer's citations",
    )

    def answer_prompt_style_for(
        self, strategy: SearchStrategy | None
    ) -> AnswerPromptStyle:
        """The answer prompt of ``strategy`` (the one a query ran: ``auto``'s
        route): its ``answer_prompt_style`` entry, else concise (also for no
        strategy). ``iterative`` reads its own entry, not its base's (which
        ``CitationConfig.enabled_for`` falls back to)."""
        if strategy is None:
            return "concise"
        return self.answer_prompt_style.get(strategy, "concise")

    def query_model_timeout(self, configured: float) -> float:
        """A query-time model-server request timeout: ``configured`` (the
        provider's own), capped at ``model_timeout_seconds``."""
        return min(configured, self.model_timeout_seconds)

    def query_limits(self) -> QueryLimits:
        """What every query may spend: ``query_timeout_seconds``,
        ``query_max_model_calls`` and ``query_max_input_tokens``."""
        return QueryLimits(
            deadline_seconds=self.query_timeout_seconds,
            max_model_calls=self.query_max_model_calls,
            max_input_tokens=self.query_max_input_tokens,
        )

    @model_validator(mode="after")
    def _check_seed_floor(self) -> "SearchConfig":
        if self.local_search.seed_score_ratio > 0 and math.isclose(
            self.hybrid.lexical_weight, 0.0
        ):
            _warn_seed_floor_inert(self.local_search.seed_score_ratio)
        return self


@functools.cache
def _warn_seed_floor_inert(ratio: float) -> None:
    """Warn once that ``seed_score_ratio`` cannot filter a hybrid search
    without its lexical side: every lookup's top kNN hit fuses to 1."""
    _logger.warning(
        "search.local_search.seed_score_ratio %s has no effect on a hybrid "
        "search with search.hybrid.lexical_weight 0: every query entity's top "
        "hit scores 1, so any of them seeds graph expansion",
        ratio,
    )
