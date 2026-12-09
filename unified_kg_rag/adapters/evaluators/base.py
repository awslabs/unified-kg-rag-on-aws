# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
import asyncio
import logging
from collections.abc import Collection, Coroutine
from datetime import datetime
from typing import Any

from tqdm import tqdm

from unified_kg_rag.adapters.llm.chain_factory import (
    FixingJsonOutputParser,
    create_json_output_parser,
)
from unified_kg_rag.adapters.retrieval.strategy_registry import citations_enabled
from unified_kg_rag.domain.models import (
    Config,
    EvaluationMetricType,
    EvaluationQuery,
    EvaluationReport,
    EvaluationResult,
    EvaluatorType,
    ModelPurpose,
    ModelRole,
)
from unified_kg_rag.domain.retrieval.citations import strip_markers
from unified_kg_rag.shared import get_logger
from unified_kg_rag.shared.exceptions import result_error_text
from unified_kg_rag.shared.logging import log_failure

# Also imported from here by the judges.
from unified_kg_rag.shared.utils.concurrency import cancel_on_exit

logger = get_logger(__name__)

# Report-metadata keys recording metrics that produced no score. A metric listed
# here is NOT in ``EvaluationReport.metrics``, so it never enters a mean:
#   failed  -> the evaluator tried and errored / returned an uncomputable value
#   skipped -> the metric was not applicable (e.g. no reference answer)
# Values map ``EvaluationMetricType.value`` -> human-readable reason.
FAILED_METRICS_KEY = "failed_metrics"
SKIPPED_METRICS_KEY = "skipped_metrics"
SKIP_REASON_EMPTY_REFERENCE = "empty_reference"
# The guardrail blocked the answer and withdrew its sources: retrieval cannot
# be judged from what is left.
SKIP_REASON_GUARDRAIL_BLOCKED = "guardrail_blocked"
# The answer had no context (the chain abstained): nothing to be faithful to.
SKIP_REASON_NO_CONTEXTS = "no_contexts"


def judge_model_kwargs(config: Config) -> dict[str, Any]:
    """Per-call ``get_model`` overrides for an LLM judge.

    Applies ``evaluation.judge_effort`` (when set) so evaluation calls can run
    at a lower reasoning effort than the RAG pipeline's
    ``aws.bedrock.default_effort``.
    """
    effort = config.evaluation.judge_effort
    return {"effort": effort} if effort else {}


def judge_answers(
    factory: Any,
    config: Config,
    answer_keys: Collection[str],
    *,
    min_output_tokens: int = 0,
) -> FixingJsonOutputParser:
    """The JSON reader of an LLM judge's answers: every model family's JSON
    (``parse_model_object``), then one repair by ``models.roles.fixing``
    (with the judge prompt's output floor, ``min_output_tokens``); what
    still fails raises ``OutputParserException``, which the judge counts as
    a failed item."""
    return create_json_output_parser(
        factory,
        config.model_id(ModelRole.FIXING),
        answer_keys=tuple(answer_keys),
        model_purpose=ModelPurpose.EVALUATION,
        min_output_tokens=min_output_tokens,
    )


def judge_effort(config: Config, model_id: str) -> str:
    """The reasoning effort an LLM judge call on ``model_id`` runs at:
    ``evaluation.judge_effort``, else the effort of the model's tier
    (``aws.bedrock.default_effort`` / ``fast_effort``), as recorded in the
    run manifest. Models without adaptive thinking ignore it."""
    return str(
        config.evaluation.judge_effort
        or config.aws.bedrock.tier_effort(config.model_tier(model_id))
    )


class BaseGraphRAGEvaluator:
    """Evaluator base: batch scoring, failure reports and search metadata.

    A subclass implements :meth:`aevaluate_single`, or the sync
    :meth:`evaluate_single` that the default :meth:`aevaluate_single` runs
    (for deterministic, CPU-only evaluators). A subclass that implements
    neither fails at class definition.
    """

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        base = BaseGraphRAGEvaluator
        if (
            cls.evaluate_single is base.evaluate_single
            and cls.aevaluate_single is base.aevaluate_single
        ):
            raise TypeError(
                f"{cls.__name__} must implement evaluate_single or aevaluate_single"
            )

    def __init__(
        self,
        config: Config,
        evaluator_type: EvaluatorType,
        show_progress: bool = True,
        **kwargs: Any,
    ) -> None:
        self.config = config
        self.evaluator_type = evaluator_type
        self.show_progress = show_progress
        self._initialize_evaluator(**kwargs)

    def _initialize_evaluator(self, **kwargs: Any) -> None:
        """Set up models or settings; default: nothing to set up."""
        return None

    def evaluate_single(
        self,
        query: EvaluationQuery,
        result: EvaluationResult,
        ground_truth: str,
        **kwargs: Any,
    ) -> EvaluationReport:
        raise NotImplementedError(
            f"{type(self).__name__} does not implement evaluate_single"
        )

    async def aevaluate_single(
        self,
        query: EvaluationQuery,
        result: EvaluationResult,
        ground_truth: str,
        **kwargs: Any,
    ) -> EvaluationReport:
        return self.evaluate_single(query, result, ground_truth, **kwargs)

    async def aevaluate_batch(
        self,
        queries: list[EvaluationQuery],
        results: list[EvaluationResult],
        ground_truths: list[str],
        **kwargs: Any,
    ) -> list[EvaluationReport]:
        semaphore = asyncio.Semaphore(self.config.processing.max_concurrency)

        async def _run_with_semaphore(
            coro: Coroutine[Any, Any, Any], index: int
        ) -> tuple[int, EvaluationReport | None, Exception | None]:
            async with semaphore:
                try:
                    result = await coro
                    return index, result, None
                except Exception as e:  # noqa: BLE001 - the caller reports it
                    return index, None, e

        tasks = []
        for i, (query, result, ground_truth) in enumerate(
            zip(queries, results, ground_truths, strict=True)
        ):
            coro = self.aevaluate_single(query, result, ground_truth, **kwargs)
            task = asyncio.create_task(_run_with_semaphore(coro, i))
            tasks.append(task)

        final_reports: list[EvaluationReport | None] = [None] * len(queries)
        progress_bar = tqdm(
            asyncio.as_completed(tasks),
            total=len(tasks),
            desc=f"Async Evaluating with '{self.evaluator_type.value}'",
            disable=None if self.show_progress else True,
        )

        async with cancel_on_exit(tasks):
            for future in progress_bar:
                original_index, report, error = await future
                query_id = queries[original_index].query_id

                if error:
                    # Scoring runs after every answer is generated, so an
                    # error here is recorded as failed metrics (and counted
                    # against --max-failure-rate) instead of discarding the
                    # run.
                    log_failure(
                        logger,
                        logging.ERROR,
                        "Failed to evaluate query '%s': %s",
                        query_id,
                        error=error,
                        traceback=True,
                    )
                    final_reports[original_index] = self._create_empty_report(
                        query_id,
                        reason=f"Evaluation failed: {result_error_text(error)}",
                    )
                else:
                    final_reports[original_index] = report

        return [report for report in final_reports if report is not None]

    def _create_empty_report(
        self,
        query_id: str,
        reason: str = "evaluation failed",
    ) -> EvaluationReport:
        """A report whose metrics (all of ``metric_names()``) failed."""
        return EvaluationReport(
            query_id=query_id,
            evaluator_type=self.evaluator_type,
            metrics=[],
            evaluation_time=datetime.now(),
            metadata={
                "evaluation_failed": True,
                FAILED_METRICS_KEY: dict.fromkeys(self.metric_names(), reason),
            },
        )

    def metric_types(self) -> list[EvaluationMetricType]:
        """Metrics this evaluator attempts per query.

        Used to attribute whole-report failures and skipped queries to
        individual metrics in ``EvaluationSummary.metric_outcomes``. Subclasses
        override; the default (no metrics) only loses that attribution.
        """
        return []

    def metric_names(self) -> list[str]:
        """The names of the metrics this evaluator attempts per query
        (those of ``metric_types()``, and of an evaluator that scores one
        type under several names, every name)."""
        return [m.value for m in self.metric_types()]

    def validate_config(self) -> bool:
        return True

    def answer_words(self, result: EvaluationResult) -> str:
        """The answer an evaluator scores: without its citation markers
        ([1]) when the answer prompt asked for them (``search.citations``,
        for the strategy the answer ran), so a citations on/off comparison
        does not score the markers."""
        answer = result.generated_answer or ""
        if citations_enabled(self.config, result.search_strategy):
            return strip_markers(answer)
        return answer

    @staticmethod
    def _extract_search_metadata(result: EvaluationResult) -> dict[str, Any]:
        metadata: dict[str, Any] = {}

        if result.search_strategy:
            metadata["search_strategy"] = result.search_strategy
        if result.search_type:
            metadata["search_type"] = result.search_type
        if result.top_k:
            metadata["top_k"] = str(result.top_k)
        if result.retrieval_multiplier:
            metadata["retrieval_multiplier"] = str(result.retrieval_multiplier)
        if result.response_time:
            metadata["response_time"] = str(result.response_time)

        if result.retrieved_contexts:
            num_contexts = len(result.retrieved_contexts)
            metadata["num_contexts"] = int(num_contexts)
            if num_contexts > 0:
                avg_length = (
                    sum(len(ctx) for ctx in result.retrieved_contexts) / num_contexts
                )
                metadata["avg_context_length"] = float(avg_length)

        return metadata
