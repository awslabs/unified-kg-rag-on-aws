# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
from datetime import datetime
from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator, model_validator

from .namespace import migrate_namespace_field
from .retrieval import RerankStatus, SearchStrategy, SearchType
from .usage import LLMUsage


class EvaluationMetricType(str, Enum):
    ANSWER_CORRECTNESS = "answer_correctness"
    ANSWER_RELEVANCY = "answer_relevancy"
    CONTEXT_PRECISION = "context_precision"
    CONTEXT_RECALL = "context_recall"
    # The removed langchain evaluator's (kept for its saved reports).
    CORRECTNESS = "correctness"
    FAITHFULNESS = "faithfulness"
    PARTIAL_CORRECTNESS = "partial_correctness"
    # Graph-aware retrieval metrics (use EvaluationGroundTruth.expected_*).
    # Coverage = fraction of expected graph artifacts surfaced in the answer
    # (i.e. recall). We deliberately do NOT emit precision/F1: precision would
    # require enumerating the answer's own entities/relationships, which we
    # cannot do from free text without a separate extractor — emitting it as a
    # copy of recall (the previous behaviour) overstated the signal.
    ENTITY_COVERAGE = "entity_coverage"
    RELATIONSHIP_COVERAGE = "relationship_coverage"
    # The same coverage over the entity/relationship sources the answer model
    # was given (not the answer text), so it does not grow with answer length.
    RETRIEVED_ENTITY_COVERAGE = "retrieved_entity_coverage"
    RETRIEVED_RELATIONSHIP_COVERAGE = "retrieved_relationship_coverage"
    # Answer length in characters, reported next to the coverage metrics:
    # answer-text coverage rises with wordiness.
    ANSWER_LENGTH = "answer_length"
    # Deterministic retrieval metrics against EvaluationGroundTruth.
    # reference_sources, over the rank-ordered files of the reported sources
    # (k = EvaluationConfig.retrieval_k files).
    HIT_AT_K = "hit_at_k"
    RECALL_AT_K = "recall_at_k"
    # Binary-relevance nDCG@k over the same ranked files (a file is relevant
    # when it names a reference no higher-ranked file named; log2 discount).
    NDCG_AT_K = "ndcg_at_k"
    MRR = "mrr"
    # Share of reported sources attributable to a file (the rank metrics above
    # see only those).
    ATTRIBUTABLE_FRACTION = "attributable_fraction"
    # What the answer cites (RAGOutput.citations it uses) against
    # reference_sources: cited citations naming a reference file / cited
    # citations naming a file, and references a cited citation names.
    CITATION_PRECISION = "citation_precision"
    CITATION_RECALL = "citation_recall"
    # citation_precision over the cited passages (text sections) only: one
    # file each, so no lineage weighting is involved.
    CITATION_PRECISION_PASSAGES = "citation_precision_passages"
    # Deterministic SQuAD-style answer metrics (max over answer + aliases).
    EXACT_MATCH = "exact_match"
    TOKEN_F1 = "token_f1"
    # 1.0 if the normalized answer contains the gold answer or an alias.
    ANSWER_CONTAINS = "answer_contains"
    # Assertion scoring (EvaluationGroundTruth.assertions, LLM-judged): the
    # share of positive assertions the answer supports, the share of them it
    # contradicts, and the share of negative assertions it states. The two
    # rates are lower-is-better.
    ASSERTION_RECALL = "assertion_recall"
    ASSERTION_CONTRADICTION_RATE = "assertion_contradiction_rate"
    NEGATIVE_ASSERTION_VIOLATION_RATE = "negative_assertion_violation_rate"


# The metrics the ragas evaluator scores (evaluation.ragas_metrics): a list
# naming any other metric fails the load instead of the evaluator.
RagasMetricType = Literal[
    EvaluationMetricType.ANSWER_CORRECTNESS,
    EvaluationMetricType.ANSWER_RELEVANCY,
    EvaluationMetricType.CONTEXT_PRECISION,
    EvaluationMetricType.CONTEXT_RECALL,
    EvaluationMetricType.FAITHFULNESS,
]


class EvaluatorType(str, Enum):
    # Removed (config.REMOVED_EVALUATORS: enabled_evaluators drops it with a
    # warning); kept so saved runs that hold its reports still load.
    LANGCHAIN = "langchain"
    RAGAS = "ragas"
    GRAPH_AWARE = "graph_aware"
    RETRIEVAL = "retrieval"
    ANSWER_MATCH = "answer_match"
    ASSERTION = "assertion"


# The evaluators that call the LLM judge (models.roles.evaluation).
JUDGE_EVALUATORS = frozenset({EvaluatorType.RAGAS, EvaluatorType.ASSERTION})


class EvaluationQuery(BaseModel):
    query_id: str = Field(description="Unique identifier for the evaluation query.")
    question: str = Field(description="The question text to be evaluated.")
    category: str | None = Field(
        default=None, description="Optional category classification for the query."
    )
    difficulty: str | None = Field(
        default=None, description="Optional difficulty level indicator for the query."
    )
    metadata: dict[str, Any] = Field(
        default_factory=dict,
        description="Additional metadata and custom attributes for the query.",
    )

    @field_validator("metadata")
    @classmethod
    def _deprecated_suffix(cls, metadata: dict[str, Any]) -> dict[str, Any]:
        # A query setting under the namespace's old name (RAGInput.suffix).
        migrated: dict[str, Any] = migrate_namespace_field(metadata, "suffix")
        return migrated


class EvaluationAssertion(BaseModel):
    """One statement the ``assertion`` evaluator checks an answer against."""

    text: str = Field(
        min_length=1,
        description=(
            "The statement, in the language the answers are written in: a fact "
            "a good answer supports (positive) or a claim it must not make "
            "(negative)."
        ),
    )
    kind: Literal["positive", "negative"] = Field(
        default="positive",
        description=(
            "'positive': a good answer supports it (assertion_recall). "
            "'negative': a good answer does not state it, e.g. a known "
            "hallucination (negative_assertion_violation_rate)."
        ),
    )
    source: str | list[str] | None = Field(
        default=None,
        description=(
            "Where the statement comes from, for a reviewer: a file name, or "
            "the text-unit ids prepare-benchmark assertions cites. Not read by "
            "the judge."
        ),
    )

    @field_validator("text")
    @classmethod
    def _non_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("assertion text must not be blank")
        return value.strip()


class EvaluationGroundTruth(BaseModel):
    query_id: str = Field(description="Unique identifier of the associated query.")
    ground_truth: str = Field(description="The expected correct answer text.")
    reference_sources: list[str] = Field(
        default_factory=list,
        description="List of authoritative source references for the ground truth.",
    )
    expected_entities: list[str] = Field(
        default_factory=list,
        description="List of entities that should be present in the answer.",
    )
    expected_relationships: list[str | dict[str, str]] = Field(
        default_factory=list,
        description=(
            "Relationships that should be identified in the answer: a "
            '{"source": A, "target": B} pair or an "A -> B" string (counted when '
            "both endpoints are mentioned), or any other string (counted when the "
            "phrase appears verbatim)."
        ),
    )
    assertions: list[EvaluationAssertion] = Field(
        default_factory=list,
        description=(
            "Statements the assertion evaluator checks the answer against "
            "(positive: supported; negative: not stated)."
        ),
    )
    metadata: dict[str, Any] = Field(
        default_factory=dict,
        description="Additional metadata and custom attributes for the ground truth.",
    )

    @field_validator("expected_relationships")
    @classmethod
    def _require_pair_endpoints(
        cls, value: list[str | dict[str, str]]
    ) -> list[str | dict[str, str]]:
        for item in value:
            if isinstance(item, dict) and not (
                str(item.get("source", "")).strip()
                and str(item.get("target", "")).strip()
            ):
                raise ValueError(
                    "relationship objects need non-empty 'source' and 'target'"
                )
        return value


class EvaluationCitation(BaseModel):
    """One numbered section of an evaluated answer's context
    (``RAGOutput.citations``), as the saved result records it: what the
    answer's ``[marker]`` stands for and which reported source it is."""

    marker: int = Field(description="The section's number in the context, [n].")
    cited: bool = Field(
        default=False, description="Whether the answer cites this marker."
    )
    section_type: str = Field(
        default="",
        description=(
            "Section type (text, entity, relationship, claim, community, "
            "summary, query_result, general)."
        ),
    )
    source_id: str | None = Field(
        default=None, description="The id of the retrieved item."
    )
    title: str | None = Field(
        default=None,
        description=(
            "What the section is: its file name (a passage), entity name, "
            "'source -> target' (a relationship) or report title."
        ),
    )
    file_names: list[str] = Field(
        default_factory=list,
        description=(
            "The files the section stands for, its main document first (as "
            "cited_source_ids counts them)."
        ),
    )
    context_index: int | None = Field(
        default=None,
        description=(
            "The index, in retrieved_contexts (and retrieved_source_ids, "
            "retrieved_source_types), of the reported source this section "
            "is; None when no reported source is (a section the sources "
            "do not list)."
        ),
    )


class EvaluationResult(BaseModel):
    query_id: str = Field(description="Unique identifier of the evaluated query.")
    question: str = Field(description="The original question that was evaluated.")
    generated_answer: str = Field(description="The answer generated by the system.")
    ground_truth: str = Field(description="The expected correct answer for comparison.")
    retrieved_contexts: list[str] = Field(
        default_factory=list,
        description="List of context passages retrieved during answer generation.",
    )
    retrieved_source_ids: list[list[str]] = Field(
        default_factory=list,
        description=(
            "Provenance of the reported sources, in rank order: for each source, "
            "the file names it is attributed to — named directly (text units) or "
            "via its text_unit_ids lineage (entities, relationships, community "
            "reports); empty when unattributable."
        ),
    )
    retrieved_source_types: list[str] = Field(
        default_factory=list,
        description=(
            "Section type of each reported source, parallel to "
            "retrieved_source_ids (text, entity, relationship, community, claim, "
            "general; empty when unknown)."
        ),
    )
    cited_source_ids: list[list[str]] | None = Field(
        default=None,
        description=(
            "Per citation the answer uses (RAGOutput.citations with cited "
            "true), the file names it stands for; None when the answer "
            "carried no citations (search.citations off)."
        ),
    )
    cited_section_types: list[str] | None = Field(
        default=None,
        description=(
            "Section type of each citation of cited_source_ids (text for a "
            "passage, entity, relationship, community...); None for a "
            "result saved before it was recorded."
        ),
    )
    citations: list[EvaluationCitation] | None = Field(
        default=None,
        description=(
            "Every numbered section of the answer's context, in marker "
            "order: the [n] the answer may cite, whether it does, and the "
            "reported source it is (context_index), so a reader maps each "
            "marker of generated_answer to its context. None when the "
            "answer carried no citations (search.citations off) and for a "
            "result saved before it was recorded."
        ),
    )
    retrieved_entities: list[str] = Field(
        default_factory=list,
        description="Names of the entity sources the answer model was given.",
    )
    retrieved_relationships: list[dict[str, str]] = Field(
        default_factory=list,
        description=(
            "Relationship sources the answer model was given, as "
            '{"source": A, "target": B, "description": text} records.'
        ),
    )
    response_time: float | None = Field(
        default=None,
        description=(
            "Time taken to generate the answer in seconds: the chain's "
            "processing time, or for an answer that failed or was retried the "
            "time from its first attempt's start to its last one's end."
        ),
    )
    stage_seconds: dict[str, float] | None = Field(
        default=None,
        description=(
            "Per span name (kg_rag.retrieve, kg_rag.fusion, chat <model>, "
            "...), the seconds the answer's spans took, over its attempts; "
            "overlapping spans (concurrent calls) each count. None when "
            "tracing was off (observability.enabled false) or for a result "
            "saved before it was recorded."
        ),
    )
    search_strategy: str | None = Field(
        default=None,
        description="Search strategy used for this evaluation, one of "
        + ", ".join(s.value for s in SearchStrategy),
    )
    search_type: str | None = Field(
        default=None,
        description="Search type used for this evaluation, one of "
        + ", ".join(t.value for t in SearchType),
    )
    top_k: int | None = Field(
        default=None, description="Number of top results retrieved for this evaluation."
    )
    retrieval_multiplier: int | None = Field(
        default=None, description="Retrieval multiplier used for this evaluation."
    )
    metadata: dict[str, Any] = Field(
        default_factory=dict,
        description="Additional metadata and system-specific information.",
    )
    error: bool = Field(
        default=False,
        description=(
            "True when answer generation failed (e.g. the RAG chain returned its "
            "error fallback under ignore_errors). Errored results are counted as "
            "failed and are not scored by any evaluator."
        ),
    )
    error_message: str | None = Field(
        default=None, description="Reason answer generation failed, if known."
    )
    abstained: bool = Field(
        default=False,
        description=(
            "True when the RAG chain declined to answer (metadata.abstained): "
            "its fixed no-context reply, or under search.abstention an answer "
            "starting with the [NO_ANSWER] token or declined by the "
            "insufficient-context policy (metadata.abstention_reason). A wrong "
            "answer on answerable items (answer_match scores it 0); correct on "
            "metadata.answerable=false ones."
        ),
    )
    abstention_reason: str | None = Field(
        default=None,
        description=(
            "Why the chain declined (metadata.abstention_reason): no_context, "
            "no_reports, no_relevant_report, query_limit, marker, "
            "insufficient_context or content_filtered (the model provider's "
            "content filter stopped the answer). None for an answer, and for "
            "a result saved without it."
        ),
    )
    context_sufficient: bool | None = Field(
        default=None,
        description=(
            "False when the strategy flagged its own context insufficient "
            "(SearchResult.metadata.context_sufficient; iterative sets it); "
            "None when the strategy did not judge it."
        ),
    )
    insufficiency_reason: str | None = Field(
        default=None,
        description=(
            "The strategy's reason for an insufficient context "
            "(metadata.insufficiency_reason; for iterative its stop reason)."
        ),
    )
    strategy_records: dict[str, dict[str, Any]] = Field(
        default_factory=dict,
        description=(
            "The run records the answer's strategy kept in its metadata, by "
            "key (each strategy's registered RunRecord): 'iterative' (base, "
            "mode, rounds, stop_reason, degraded, llm_calls, usage, searched, "
            "verdicts, steps, added_results, round_0_rerank) and "
            "'structured' (status: answered, fallback, failed; reason, "
            "fallback_strategy, plan, plan_description, operation, "
            "row_count, truncated, exact, linked, repairs, backend, "
            "elapsed_ms, usage). Empty for a strategy that keeps none."
        ),
    )
    rerank_status: RerankStatus | None = Field(
        default=None,
        description=(
            "What reranking did for this query (the chain's metadata.rerank "
            "status): applied, disabled, unavailable, skipped or failed. None "
            "when answer generation failed before retrieval reported it."
        ),
    )
    degraded_error: str | None = Field(
        default=None,
        description=(
            "The type name of a retrieval step failure the strategy absorbed "
            "to answer anyway (the chain's metadata.degraded_error: a global "
            "map batch, a DRIFT follow-up, an iterative round, a step "
            "processing.ignore_errors skipped, such as the query translation "
            "or a query entity or keyword extraction). None when every step "
            "succeeded."
        ),
    )
    degraded_steps: list[str] = Field(
        default_factory=list,
        description=(
            "The steps the answer went out without, in the order they failed "
            "(the chain's metadata.degraded: retrieval, global_map, "
            "drift_action, translation, routing, ...), one per failure; "
            "empty when every step succeeded."
        ),
    )
    guardrail_blocked: Literal["input", "output"] | None = Field(
        default=None,
        description=(
            "Which text the guardrail blocked: 'input' (the query; nothing was "
            "retrieved) or 'output' (the answer, replaced by the blocked "
            "message). None when it blocked nothing. A blocked item is scored "
            "on the blocked message."
        ),
    )
    category: str | None = Field(
        default=None,
        description=(
            "The query's dataset category (EvaluationQuery.category), so a "
            "comparison rebuilt from saved results (run-eval --from-results) "
            "has its deltas_by_category."
        ),
    )
    usage: LLMUsage | None = Field(
        default=None,
        description=(
            "The model calls and tokens of answering this query (the chain's "
            "metadata.usage), with those of attempts that raised before it; "
            "for a failed answer, what its attempts spent before failing. "
            "None for results saved before usage accounting."
        ),
    )


# The rank metrics scored at a cutoff (EvaluationConfig.retrieval_k): their
# names end in "_at_k", which a further cutoff replaces with "_at_<k>".
AT_K_METRICS = (
    EvaluationMetricType.HIT_AT_K,
    EvaluationMetricType.RECALL_AT_K,
    EvaluationMetricType.NDCG_AT_K,
)


def metric_name(metric_type: EvaluationMetricType, k: int | None = None) -> str:
    """The name a metric is reported under: its type's value, or for a rank
    metric scored at a further cutoff ``k``, ``hit_at_10`` and the like."""
    if k is None:
        return metric_type.value
    if metric_type not in AT_K_METRICS:
        raise ValueError(f"{metric_type.value} has no cutoff")
    return metric_type.value.removesuffix("_at_k") + f"_at_{k}"


class EvaluationMetric(BaseModel):
    metric_type: EvaluationMetricType = Field(
        description="The type of evaluation metric."
    )
    k: int | None = Field(
        default=None,
        ge=1,
        description=(
            "The cutoff of a rank metric scored at a further "
            "evaluation.retrieval_k (named hit_at_<k>, recall_at_<k>, "
            "ndcg_at_<k>); None for every other metric and for the first "
            "cutoff, whose names end in _at_k."
        ),
    )
    value: float = Field(description="The numerical value of the metric score.")
    explanation: str | None = Field(
        default=None,
        description="Optional explanation or reasoning for the metric score.",
    )
    metadata: dict[str, Any] = Field(
        default_factory=dict,
        description="Additional metadata specific to this metric calculation.",
    )

    @model_validator(mode="after")
    def _cutoff_of_a_rank_metric(self) -> "EvaluationMetric":
        if self.k is not None and self.metric_type not in AT_K_METRICS:
            raise ValueError(f"{self.metric_type.value} has no cutoff k")
        return self

    @property
    def name(self) -> str:
        """The name the metric is reported under (:func:`metric_name`)."""
        return metric_name(self.metric_type, self.k)


class EvaluationReport(BaseModel):
    query_id: str = Field(description="Unique identifier of the evaluated query.")
    evaluator_type: EvaluatorType = Field(
        description="The evaluator that generated this report."
    )
    metrics: list[EvaluationMetric] = Field(
        description="List of calculated evaluation metrics for this query."
    )
    evaluation_time: datetime = Field(
        default_factory=datetime.now,
        description="Timestamp when the evaluation was performed.",
    )
    metadata: dict[str, Any] = Field(
        default_factory=dict,
        description="Additional metadata about the evaluation process.",
    )


class EvaluationSummary(BaseModel):
    total_queries: int = Field(
        description="Total number of queries in the evaluation dataset."
    )
    successful_evaluations: int = Field(
        description="Number of queries successfully evaluated."
    )
    failed_evaluations: int = Field(
        description="Number of queries that failed during evaluation."
    )
    average_response_time: float | None = Field(
        default=None,
        description="Average response time across all successful evaluations in seconds.",
    )
    stage_latency_seconds: dict[str, dict[str, float]] = Field(
        default_factory=dict,
        description=(
            "Per span name, the seconds per answer of the answers that "
            "opened that span (EvaluationResult.stage_seconds): answers, "
            "mean, p50, p95. Empty when tracing was off."
        ),
    )
    metric_statistics: dict[str, dict[str, float]] = Field(
        default_factory=dict,
        description="Statistical summary for each metric type (mean, median, std, min, max, count).",
    )
    evaluation_start_time: datetime = Field(
        description="Timestamp when the evaluation run started."
    )
    evaluation_end_time: datetime = Field(
        description="Timestamp when the evaluation run completed."
    )
    configuration: dict[str, Any] = Field(
        default_factory=dict,
        description="The evaluation configuration settings used for this run.",
    )
    metric_outcomes: dict[str, dict[str, dict[str, int]]] = Field(
        default_factory=dict,
        description=(
            "Per-evaluator, per-metric outcome counts: "
            "{evaluator: {metric: {'scored', 'failed', 'skipped'}}}. 'scored' "
            "values feed metric_statistics; 'failed' (the evaluator errored or "
            "returned an uncomputable value) and 'skipped' (not applicable, e.g. "
            "empty reference answer or failed answer generation) are excluded "
            "from the means."
        ),
    )
    grouped_statistics: dict[str, dict[str, dict[str, dict[str, float]]]] = Field(
        default_factory=dict,
        description=(
            "metric_statistics split by query attribute: {dimension: {value: "
            "{metric: stats}}} for 'search_strategy' (the strategy actually used, "
            "which varies per query under auto), 'category' and 'difficulty'. A "
            "dimension appears only when at least one scored query has a value."
        ),
    )
    abstention_statistics: dict[str, Any] = Field(
        default_factory=dict,
        description=(
            "Abstentions (EvaluationResult.abstained): 'completed' (answer "
            "generation did not fail) = 'abstained' (declined) + 'answered' "
            "(not declined), 'failed' (answer generation failed: not a "
            "decline), 'abstention_rate' (abstained / (completed + failed)), "
            "the same per actual "
            "search strategy ('per_strategy'). With items marked "
            "metadata.answerable=false: 'unanswerable' and 'answerable' blocks "
            "of the same shape, and 'precision' (abstentions on unanswerable "
            "items / all abstentions; null without any), 'recall' "
            "(unanswerable items abstained on, over all of them, failed ones "
            "included) and 'f1'. With answer_match: "
            "'answer_match' {metric: {'coverage', 'accuracy', "
            "'selective_accuracy', 'overall_accuracy'}} over the answerable "
            "items (a decline or a failed answer scores 0; overall counts a "
            "decline on an unanswerable item as correct). Without "
            "search.abstention.mode: "
            "mark only the no-context reply counts, so recall is a lower bound."
        ),
    )
    answer_span_statistics: dict[str, Any] = Field(
        default_factory=dict,
        description=(
            "The answer span the answer_match exact_match and token_f1 scored "
            "(evaluation.answer_span): 'answer_span', 'scored' (reports with "
            "those scores), 'fallbacks' (extracted spans that failed and "
            "were scored on the first line instead) and 'empty' (extracted "
            "spans the span model gave as none, NO_ANSWER: exact_match and "
            "token_f1 0). Empty without answer_match."
        ),
    )
    usage: dict[str, LLMUsage] = Field(
        default_factory=dict,
        description=(
            "The run's model calls and tokens: 'answer_generation' (the "
            "answers, the sum of the results' usage) and 'scoring' (the LLM "
            "evaluators and the answer-span model)."
        ),
    )
    rerank_status_counts: dict[str, int] = Field(
        default_factory=dict,
        description=(
            "Queries per rerank status (EvaluationResult.rerank_status), e.g. "
            "{'applied': 48, 'failed': 2}; queries without a status are not "
            "counted."
        ),
    )
    degraded_error_counts: dict[str, int] = Field(
        default_factory=dict,
        description=(
            "Answers whose retrieval absorbed a step failure, per error type "
            "(EvaluationResult.degraded_error), e.g. {'ThrottlingException': "
            "3}; empty when none was degraded."
        ),
    )
    degraded_step_counts: dict[str, int] = Field(
        default_factory=dict,
        description=(
            "Answers that went out without a failed step, per step "
            "(EvaluationResult.degraded_steps), e.g. {'retrieval': 2, "
            "'global_map': 1}; empty when none was degraded."
        ),
    )
    degraded_queries: int = Field(
        default=0,
        description=(
            "Answers that went out degraded: a degraded step or a "
            "degraded_error (what --max-failure-rate counts)."
        ),
    )
    guardrail_blocked_counts: dict[str, int] = Field(
        default_factory=dict,
        description=(
            "Queries the guardrail blocked, per blocked text "
            "(EvaluationResult.guardrail_blocked), e.g. {'input': 2, "
            "'output': 1}; empty when it blocked none."
        ),
    )
    structured_statistics: dict[str, Any] = Field(
        default_factory=dict,
        description=(
            "Over the answers the structured strategy gave (an "
            "EvaluationResult.strategy_records['structured'] record): their count ('queries'), "
            "per status, per fallback reason, and the rates of a valid plan "
            "(one that reached the graph store), a repair call, a truncated "
            "answer and an exact one; empty when no answer had a record."
        ),
    )
    iterative_statistics: dict[str, Any] = Field(
        default_factory=dict,
        description=(
            "Over the answers the iterative strategy gave (an "
            "EvaluationResult.strategy_records['iterative'] record): their count ('queries'), "
            "the follow-up rounds per answer ('rounds' histogram, "
            "'mean_rounds'), the stop reasons, the share stopped at "
            "search.iterative_search.max_rounds ('max_rounds_rate') and the "
            "degraded runs; empty when no answer had a record."
        ),
    )
    benchmarks: dict[str, int] = Field(
        default_factory=dict,
        description=(
            "Queries per benchmark label (EvaluationQuery.metadata.benchmark, "
            "as prepare-benchmark writes it), e.g. {'musique': 100}; empty "
            "when no query carries one. A 'musique-full-answerable' run is "
            "not comparable to a 'musique' (MuSiQue-Ans) one."
        ),
    )
    run_manifest: dict[str, Any] = Field(
        default_factory=dict,
        description=(
            "What produced this run, for comparing runs: CLI arguments, model ids "
            "(answer generation, evaluation judge/embedding), package version, "
            "git commit (when run from a checkout), sha256 of the full resolved "
            "config, ragas/langchain versions, dataset path + file sha256 and a "
            "hash of the parsed dataset, and creation timestamp (UTC)."
        ),
    )
