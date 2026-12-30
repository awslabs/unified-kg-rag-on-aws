# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
import contextlib
import hashlib
import importlib.util
import json
import logging
import shutil
import statistics
import subprocess
import time
import uuid
from collections import Counter, defaultdict
from collections.abc import Callable, Collection, Iterable, Sequence
from datetime import UTC, datetime
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any, Literal

from langchain_core.runnables import Runnable
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from unified_kg_rag import __version__
from unified_kg_rag.adapters.evaluators.base import (
    FAILED_METRICS_KEY,
    SKIPPED_METRICS_KEY,
    BaseGraphRAGEvaluator,
    judge_effort,
)
from unified_kg_rag.adapters.llm.langchain import BATCH_ITEM_FAILED, BatchProcessor
from unified_kg_rag.adapters.providers import Providers
from unified_kg_rag.adapters.retrieval.strategy_registry import run_records
from unified_kg_rag.application.bootstrap import (
    build_providers,
    resolve_extraction_schema,
)
from unified_kg_rag.application.retrieval.citations import citations_enabled
from unified_kg_rag.application.retrieval.rag_chain import (
    REMOVED_INPUT_FIELDS,
    GraphRAGChain,
    RAGInput,
    RAGOutput,
    extraction_cache_scope,
)
from unified_kg_rag.domain.ingestion.cache_keys import (
    answer_settings,
    answer_settings_fingerprint,
    index_language,
)
from unified_kg_rag.domain.models import (
    Config,
    EvaluationGroundTruth,
    EvaluationQuery,
    EvaluationReport,
    EvaluationResult,
    EvaluationSummary,
    EvaluatorType,
    LLMUsage,
    ModelRole,
    SearchStrategy,
    SectionType,
    model_id_value,
)
from unified_kg_rag.domain.models.config import REMOVED_EVALUATORS, RetryPolicy
from unified_kg_rag.domain.models.evaluation import JUDGE_EVALUATORS
from unified_kg_rag.domain.retrieval import source_fields
from unified_kg_rag.domain.retrieval.abstention import (
    ABSTENTION_REASON_KEY,
    CONTEXT_SUFFICIENT_KEY,
    INSUFFICIENCY_REASON_KEY,
)
from unified_kg_rag.domain.retrieval.degradation import DegradationReport
from unified_kg_rag.domain.retrieval.filters import translated_text_field
from unified_kg_rag.domain.retrieval.lineage import merge as merge_lineages
from unified_kg_rag.domain.retrieval.store_names import resolve_namespace
from unified_kg_rag.shared import (
    ConfigurationError,
    EvaluationException,
    get_logger,
    observability,
)
from unified_kg_rag.shared.exceptions import (
    ERROR_CLASS_KEY,
    IndexNotFoundError,
    InvalidArgumentError,
    InvalidFilterError,
    error_class_of,
    named_failure_text,
    result_error_text,
    shown_error_text,
)
from unified_kg_rag.shared.extras import extra_hint
from unified_kg_rag.shared.logging import log_error, log_failure
from unified_kg_rag.shared.usage import (
    UsageMeter,
    current_meter,
    merge_usage,
    metering,
    usage_scope,
)
from unified_kg_rag.shared.utils import safe_url
from unified_kg_rag.shared.utils.files import USER_TEXT_ENCODING, atomic_write_text

from .answer_match_evaluator import (
    ANSWER_CANDIDATES_KEY,
    ANSWER_ITEMS_KEY,
    ANSWER_TYPE_KEY,
    ANSWER_TYPES,
    DECLINE_IS_CORRECT_KEY,
    SPAN_EMPTY_KEY,
    SPAN_FALLBACK_KEY,
    AnswerMatchEvaluator,
    answer_aliases,
    answer_scoring,
)
from .assertion_evaluator import ASSERTIONS_KEY, AssertionEvaluator, assertions_of
from .benchmarks import content_sha256, read_prepared
from .citation_scoring import (
    CITATION_SCORING,
    citation_records,
    cited_section_types,
    cited_source_ids,
)
from .comparison import USAGE_SCHEMA, stage_latency
from .graph_aware_evaluator import GraphAwareEvaluator
from .iterative_statistics import iterative_statistics
from .retrieval_evaluator import BY_SOURCE_TYPE_KEY, RetrievalEvaluator
from .source_resolver import SourceFileResolver, TextUnitFileResolver
from .structured_statistics import structured_statistics
from .text_matching import tokenized_by_script

logger = get_logger(__name__)

# The installed ``unified_kg_rag`` package directory (for the run manifest).
_PACKAGE_DIR = Path(__file__).resolve().parents[1]

# Per reported source, in rank order: (file names it names directly,
# text-unit ids whose files it derives from).
SourceProvenance = list[tuple[list[str], list[str]]]

# Raises ``InvalidFilterError`` for filter keys a strategy refuses
# (``GraphRAGChain.check_filter_keys``).
FilterKeyCheck = Callable[[dict[str, Any] | None, SearchStrategy], None]

EVAL_EXTRA_HINT = (
    f"install {extra_hint('eval')}, or leave the evaluator out of "
    "evaluation.enabled_evaluators"
)

# The LLM-judge evaluators -> the modules of the eval extra each needs.
_EVAL_EXTRA_MODULES: dict[EvaluatorType, tuple[str, ...]] = {
    EvaluatorType.RAGAS: ("ragas", "datasets", "pandas"),
}


def _require_eval_extra(evaluator_type: EvaluatorType) -> None:
    """Raise ``ConfigurationError`` naming the eval extra when a module the
    ``evaluator_type`` judge needs is not installed."""
    missing = [
        module
        for module in _EVAL_EXTRA_MODULES.get(evaluator_type, ())
        if importlib.util.find_spec(module) is None
    ]
    if missing:
        raise ConfigurationError(
            f"The '{evaluator_type.value}' evaluator needs "
            f"{', '.join(repr(module) for module in missing)}, which "
            f"{'is' if len(missing) == 1 else 'are'} not installed: "
            f"{EVAL_EXTRA_HINT}"
        )


# The warm-up query (EvaluationManager.warm_up): no dataset question, and the
# query settings of the run it warms up.
_WARM_UP_QUESTION = "What does the indexed collection cover?"


def _rag_input_fields(metadata: dict[str, Any]) -> dict[str, Any]:
    """The keys of an item's metadata the chain takes (``RAGInput``'s
    fields) or took (which ``RAGInput`` refuses, naming the field to set);
    the rest (``answer_aliases``, ``answerable``, ...) is the evaluation's
    own, and ``RAGInput`` refuses an unknown key."""
    names = {*RAGInput.model_fields, *REMOVED_INPUT_FIELDS}
    return {k: v for k, v in metadata.items() if k in names}


_WARM_UP_KEYS = (
    "namespace",
    "search_strategy",
    "search_type",
    "top_k",
    "retrieval_multiplier",
    "effort",
)


def _mapping(value: Any) -> dict[str, Any] | None:
    """``value`` when it is a mapping (a chain's metadata), else None."""
    return value if isinstance(value, dict) else None


class _AnswerSpend:
    """What answering one query spent over its attempts: the usage of those
    that raised, and its first attempt's start and last attempt's end."""

    __slots__ = ("end", "failed_usage", "stage_seconds", "start")

    def __init__(self) -> None:
        self.start = time.monotonic()
        self.end: float | None = None
        self.failed_usage: list[dict[str, Any]] = []
        # Per span name, the seconds its attempts' spans took (tracing on).
        self.stage_seconds: dict[str, float] = {}

    def add_stages(self, seconds: dict[str, float]) -> None:
        for name, value in seconds.items():
            self.stage_seconds[name] = self.stage_seconds.get(name, 0.0) + value


def _stage_seconds(record: _AnswerSpend | None) -> dict[str, float] | None:
    """The answer's seconds per span name; ``None`` while tracing is off."""
    if record is None or not observability.is_enabled():
        return None
    return dict(sorted(record.stage_seconds.items()))


def _elapsed(record: _AnswerSpend | None) -> float | None:
    if record is None or record.end is None:
        return None
    return record.end - record.start


def _response_time(
    processing_time: float | None, record: _AnswerSpend | None
) -> float | None:
    """The answer's latency: the chain's ``processing_time`` of an answer it
    returned at the first attempt, else the time over every attempt (an
    answer that raised, or was retried, backoff included)."""
    if processing_time is not None and not (record and record.failed_usage):
        return float(processing_time)
    return _elapsed(record)


def _answer_usage(chain_usage: Any, record: _AnswerSpend | None) -> LLMUsage | None:
    """The answer's usage: the chain's for the attempt that returned, plus
    that of the attempts that raised before it (``None`` with neither)."""
    if isinstance(chain_usage, LLMUsage):
        chain_usage = chain_usage.model_dump()
    snapshots = [
        *(record.failed_usage if record else []),
        *([chain_usage] if chain_usage else []),
    ]
    if not snapshots:
        return None
    return LLMUsage.model_validate(
        snapshots[0] if len(snapshots) == 1 else merge_usage(snapshots)
    )


class AnswerArm(BaseModel):
    """One run of a comparison to answer with ``answer_interleaved``.

    ``manager`` (an ``EvaluationManager``) answers ``queries`` through its
    chain; every call of the run carries ``attributes`` on its spans
    (``observability.bind_attributes``) and, with ``extraction_scope``,
    reads and fills the query extraction cache in that scope only
    (``extraction_cache_scope``; ``None``: the chain's shared entries).
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    manager: Any
    queries: list[EvaluationQuery]
    attributes: dict[str, Any] = Field(default_factory=dict)
    extraction_scope: str | None = None


class EvaluationManager:
    """Answer an evaluation dataset with a RAG chain and score the answers.

    ``load_data`` reads and validates a dataset; ``evaluate_dataset`` answers
    every query through ``rag_chain``, runs the evaluators that
    ``evaluation.enabled_evaluators`` names and returns the per-query
    results, the per-evaluator reports and a summary with the run manifest.
    The evaluators share one ``Providers`` bundle: ``providers`` if given,
    else the chain's. A new evaluator type is an in-tree change: an
    ``EvaluatorType`` member and a branch in ``_resolve_evaluator_class``
    (docs/design.md#15-extension-guide).
    """

    @staticmethod
    def _resolve_evaluator_class(
        evaluator_type: EvaluatorType,
    ) -> Callable[..., BaseGraphRAGEvaluator] | None:
        """The evaluator class for ``evaluator_type``.

        The ragas evaluator is imported here, on use: ragas takes seconds
        to import, and every CLI imports this module (``application.cli``
        exports ``EvaluationRunner``). It needs the ``eval`` extra.

        Raises:
            ConfigurationError: The evaluator's part of the ``eval`` extra is
                not installed (not dropped under ``processing.ignore_errors``:
                a missing package is a setting to fix), or the type is a
                removed one (``REMOVED_EVALUATORS``; ``enabled_evaluators``
                drops it on load, so only a config built around validation
                gets here).
        """
        if evaluator_type.value in REMOVED_EVALUATORS:
            raise ConfigurationError(
                f"The '{evaluator_type.value}' evaluator is removed: "
                f"{REMOVED_EVALUATORS[evaluator_type.value]}"
            )
        _require_eval_extra(evaluator_type)
        if evaluator_type is EvaluatorType.RAGAS:
            from unified_kg_rag.adapters.evaluators.ragas_evaluator import (
                RagasEvaluator,
            )

            return RagasEvaluator
        if evaluator_type is EvaluatorType.GRAPH_AWARE:
            return GraphAwareEvaluator
        if evaluator_type is EvaluatorType.RETRIEVAL:
            return RetrievalEvaluator
        if evaluator_type is EvaluatorType.ANSWER_MATCH:
            return AnswerMatchEvaluator
        if evaluator_type is EvaluatorType.ASSERTION:
            return AssertionEvaluator
        # Defensive: a future EvaluatorType with no mapping resolves to None and
        # is skipped by the caller.
        return None

    def __init__(
        self,
        config: Config,
        rag_chain: Runnable[Any, Any] | None = None,
        source_resolver: SourceFileResolver | None = None,
        *,
        providers: Providers | None = None,
    ) -> None:
        # The run manifest hashes the loaded schema, not where it was read.
        config = resolve_extraction_schema(config, providers=providers)
        self.config = config
        if rag_chain is None:
            raise EvaluationException("RAG chain not provided for evaluation.")
        self.rag_chain = rag_chain
        # One provider bundle for every evaluator: the injected one, else the
        # chain's (so judges share its session and any injected factory), else
        # a default Bedrock bundle.
        chain_providers = getattr(rag_chain, "providers", None)
        if not isinstance(chain_providers, Providers):
            chain_providers = None
        self.providers = providers or chain_providers or build_providers(config)
        self.source_resolver = source_resolver or self._default_source_resolver(
            config, rag_chain
        )
        self.evaluators: dict[EvaluatorType, BaseGraphRAGEvaluator] = {}
        self._initialize_evaluators()
        # One call per query: the RAG chain already retries transient
        # Bedrock/store errors itself (and botocore under it), so retrying here
        # would only re-run deterministic failures (invalid filter, validation)
        # with minutes of backoff.
        self.batch_processor = BatchProcessor(
            retry=RetryPolicy(max_attempts=1),
            max_concurrency=config.processing.max_concurrency,
        )

    @staticmethod
    def _default_source_resolver(
        config: Config, rag_chain: Runnable[Any, Any]
    ) -> SourceFileResolver | None:
        """Resolve graph-source lineage through the chain's own document store.

        Reuses the retriever the chain binds to the DOCUMENT role (including an
        injected ``retriever_builders`` backend), so attribution reads the same
        indices the answers were retrieved from. Other runnables get no
        resolver: only sources that name a file directly are attributable.
        """
        if not isinstance(rag_chain, GraphRAGChain):
            return None
        return TextUnitFileResolver(config, rag_chain.document_retriever)

    def _initialize_evaluators(self) -> None:
        """Build every enabled evaluator; fail fast unless ignore_errors.

        An evaluator that cannot be built (e.g. no Bedrock access for the
        judge) or rejects its configuration aborts the run with an
        ``EvaluationException`` — silently dropping it would publish a summary
        without metrics the user asked for. With ``processing.ignore_errors``
        it is dropped instead and recorded in ``dropped_evaluators`` (and the
        run manifest).
        """
        self.dropped_evaluators: dict[str, str] = {}
        for evaluator_type in self.config.evaluation.enabled_evaluators:
            evaluator_class = self._resolve_evaluator_class(evaluator_type)
            if not evaluator_class:
                logger.warning("Unknown evaluator type: '%s'", evaluator_type)
                self.dropped_evaluators[str(evaluator_type)] = "unknown evaluator type"
                continue

            cause: Exception | None = None
            try:
                evaluator = evaluator_class(
                    config=self.config, providers=self.providers
                )
                reason = (
                    None if evaluator.validate_config() else "invalid configuration"
                )
            except Exception as e:  # noqa: BLE001 - raised below unless ignore_errors
                evaluator, reason, cause = (
                    None,
                    f"initialization failed: {result_error_text(e)}",
                    e,
                )
            if evaluator is not None and reason is None:
                self.evaluators[evaluator_type] = evaluator
                continue
            message = f"'{evaluator_type.value}' evaluator {reason}"
            if not self.config.processing.ignore_errors:
                # Chained, so the traceback shows where the evaluator failed.
                raise EvaluationException(
                    f"{message} (set processing.ignore_errors to drop it and "
                    "continue)"
                ) from cause
            logger.error("Dropping %s", message)
            self.dropped_evaluators[evaluator_type.value] = str(reason)

        if not self.evaluators:
            logger.warning("No evaluators were successfully initialized")
        else:
            logger.info("Initialized %s evaluators", len(self.evaluators))

    @staticmethod
    def load_data(
        eval_data_path: str | Path,
        base_metadata: dict[str, Any] | None = None,
        *,
        check_filter_keys: FilterKeyCheck | None = None,
        run_strategies: Sequence[SearchStrategy | str] | None = None,
        split: str | None = None,
    ) -> tuple[list[EvaluationQuery], list[EvaluationGroundTruth]]:
        """Load and validate an evaluation dataset (a JSON array of objects).

        Fails fast with an ``EvaluationException`` naming the item index and
        query id on any malformed item — a missing/blank ``question``, a
        duplicate id, a field of the wrong type, or ``metadata`` the RAG chain
        would reject (e.g. an unknown ``search_strategy`` or a malformed
        filter value such as an empty list) — instead of
        skipping it or failing per query mid-run. An empty dataset is an error.

        With ``check_filter_keys`` (the chain's
        :meth:`GraphRAGChain.check_filter_keys`), an item's filter keys are
        checked too, under each of ``run_strategies`` (the strategies a
        comparison runs every item with) or else the item's own strategy.

        With ``split`` (``tune`` or ``test``), only the items whose
        ``metadata.split`` names it are kept (``prepare-benchmark`` labels
        every row, ``benchmarks.split_of``); every item is still validated,
        and a dataset with an unlabelled item, or none in the split, is an
        error.
        """
        if not eval_data_path:
            raise ConfigurationError("Evaluation data path is required.")

        try:
            with open(eval_data_path, encoding=USER_TEXT_ENCODING) as f:
                data = json.load(f)
        except FileNotFoundError:
            logger.error("Evaluation data file not found: '%s'", eval_data_path)
            raise
        except json.JSONDecodeError as e:
            log_error(
                logger,
                logging.ERROR,
                "Error decoding JSON from '%s': %s",
                eval_data_path,
                error=e,
            )
            raise

        if not isinstance(data, list):
            raise EvaluationException(
                f"Evaluation data '{eval_data_path}' must be a JSON array of "
                f"objects, got {type(data).__name__}."
            )
        if not data:
            raise EvaluationException(
                f"Evaluation data '{eval_data_path}' contains no queries."
            )

        cleaned_base_metadata = {
            k: v for k, v in (base_metadata or {}).items() if v is not None
        }
        queries: list[EvaluationQuery] = []
        ground_truths: list[EvaluationGroundTruth] = []
        seen_ids: set[str] = set()

        for i, item in enumerate(data):
            query, gt = EvaluationManager._parse_item(
                i, item, cleaned_base_metadata, check_filter_keys, run_strategies
            )
            if query.query_id in seen_ids:
                raise EvaluationException(
                    f"Invalid evaluation item at index {i}: duplicate query_id "
                    f"'{query.query_id}'."
                )
            seen_ids.add(query.query_id)
            queries.append(query)
            if gt is not None:
                ground_truths.append(gt)
        if split is not None:
            queries, ground_truths = EvaluationManager._in_split(
                eval_data_path, queries, ground_truths, split
            )

        logger.info(
            "Loaded %s queries and %s ground truths from '%s'.",
            len(queries),
            len(ground_truths),
            eval_data_path,
        )
        return queries, ground_truths

    @staticmethod
    def _in_split(
        eval_data_path: str | Path,
        queries: list[EvaluationQuery],
        ground_truths: list[EvaluationGroundTruth],
        split: str,
    ) -> tuple[list[EvaluationQuery], list[EvaluationGroundTruth]]:
        """The queries (and their ground truths) of ``split``."""
        unlabelled = [q.query_id for q in queries if "split" not in q.metadata]
        if unlabelled:
            raise EvaluationException(
                f"Evaluation data '{eval_data_path}' has {len(unlabelled)} "
                f"item(s) without metadata.split (first: '{unlabelled[0]}'): "
                "split filtering needs every item labelled tune or test, as "
                "prepare-benchmark writes them."
            )
        kept = [q for q in queries if q.metadata.get("split") == split]
        if not kept:
            raise EvaluationException(
                f"Evaluation data '{eval_data_path}' has no item with "
                f"metadata.split '{split}'."
            )
        ids = {q.query_id for q in kept}
        logger.info(
            "Kept the %s of %s queries in split '%s'.", len(kept), len(queries), split
        )
        return kept, [gt for gt in ground_truths if gt.query_id in ids]

    @staticmethod
    def _parse_item(
        index: int,
        item: Any,
        base_metadata: dict[str, Any],
        check_filter_keys: FilterKeyCheck | None = None,
        run_strategies: Sequence[SearchStrategy | str] | None = None,
    ) -> tuple[EvaluationQuery, EvaluationGroundTruth | None]:
        """Validate one dataset item; raise with its index and query id."""
        if not isinstance(item, dict):
            raise EvaluationException(
                f"Invalid evaluation item at index {index}: expected an object, "
                f"got {type(item).__name__}."
            )
        query_id = str(item.get("query_id", item.get("id", f"q_{index}")))
        where = f"Invalid evaluation item at index {index} (query_id '{query_id}')"

        question = item.get("question")
        if not isinstance(question, str) or not question.strip():
            raise EvaluationException(
                f"{where}: 'question' must be a non-empty string."
            )
        item_metadata = item.get("metadata", {})
        if not isinstance(item_metadata, dict):
            raise EvaluationException(f"{where}: 'metadata' must be an object.")
        if not isinstance(item_metadata.get("answerable", True), bool):
            raise EvaluationException(
                f"{where}: 'metadata.answerable' must be true or false."
            )
        if not isinstance(item_metadata.get(DECLINE_IS_CORRECT_KEY, False), bool):
            raise EvaluationException(
                f"{where}: 'metadata.{DECLINE_IS_CORRECT_KEY}' must be true or false."
            )
        answer_type = item_metadata.get(ANSWER_TYPE_KEY)
        if answer_type is not None and answer_type not in ANSWER_TYPES:
            raise EvaluationException(
                f"{where}: 'metadata.{ANSWER_TYPE_KEY}' must be one of "
                f"{', '.join(sorted(ANSWER_TYPES))}."
            )
        items = item_metadata.get(ANSWER_ITEMS_KEY)
        if answer_type == "set" and not (
            isinstance(items, list)
            and items
            and all(isinstance(i, str) and i.strip() for i in items)
        ):
            raise EvaluationException(
                f"{where}: 'metadata.{ANSWER_ITEMS_KEY}' must be a non-empty list "
                "of strings with answer_type 'set'."
            )
        candidates = item_metadata.get(ANSWER_CANDIDATES_KEY)
        if candidates is not None and not (
            answer_type == "set"
            and isinstance(candidates, list)
            and all(isinstance(c, str) and c.strip() for c in candidates)
        ):
            raise EvaluationException(
                f"{where}: 'metadata.{ANSWER_CANDIDATES_KEY}' must be a list of "
                "strings, with answer_type 'set'."
            )

        final_metadata = {**base_metadata, **item_metadata}
        # Aliases sit next to ``answer`` as naturally as under ``metadata``.
        if "answer_aliases" in item:
            final_metadata.setdefault("answer_aliases", item["answer_aliases"])
        aliases = final_metadata.get("answer_aliases")
        if aliases is not None and not (
            isinstance(aliases, str)
            or (isinstance(aliases, list) and all(isinstance(a, str) for a in aliases))
        ):
            raise EvaluationException(
                f"{where}: 'answer_aliases' must be a string or a list of strings."
            )
        try:
            assertions = assertions_of({ASSERTIONS_KEY: item.get("assertions")})
        except EvaluationException as e:
            raise EvaluationException.caused_by(f"{where}: 'assertions'", e) from e
        rag_fields = _rag_input_fields(final_metadata)
        try:
            # Validate what the RAG chain will receive now, not per query later.
            rag_input = RAGInput.model_validate({**rag_fields, "query": question})
            # The chain refuses these per query (an empty list included).
            GraphRAGChain.check_filter_values(rag_input.filters)
            if check_filter_keys is not None and rag_input.filters:
                # ... and these by key, under each strategy the item runs with.
                for strategy in run_strategies or (rag_input.search_strategy,):
                    check_filter_keys(rag_input.filters, SearchStrategy(strategy))
            query = EvaluationQuery(
                query_id=query_id,
                question=question,
                category=item.get("category"),
                difficulty=item.get("difficulty"),
                metadata=final_metadata,
            )
            # Build a ground truth when ANY ground-truth signal is present —
            # not only a textual answer — so graph-aware evaluation works on
            # datasets that supply only expected_entities/relationships.
            answer = item.get("answer")
            expected_entities = item.get("expected_entities") or []
            expected_relationships = item.get("expected_relationships") or []
            reference_sources = item.get("reference_sources") or []
            gt = None
            if (
                answer is not None
                or expected_entities
                or expected_relationships
                or reference_sources
                or assertions
            ):
                gt = EvaluationGroundTruth(
                    query_id=query_id,
                    ground_truth=str(answer) if answer is not None else "",
                    reference_sources=reference_sources,
                    expected_entities=expected_entities,
                    expected_relationships=expected_relationships,
                    assertions=assertions,
                )
        except (ValidationError, InvalidFilterError) as e:
            raise EvaluationException.caused_by(f"{where}", e) from e
        return query, gt

    @staticmethod
    def unscored_items_notice(
        queries: list[EvaluationQuery],
        ground_truths: list[EvaluationGroundTruth],
        enabled: Collection[EvaluatorType | str],
        *,
        pairwise_judge: bool = False,
    ) -> str | None:
        """What the run will not score of a dataset, in one notice: the
        items whose ``assertions`` only the ``assertion`` evaluator reads
        when it is off, and the items with no gold answer, reference
        sources, expected graph or assertions, which only the pairwise
        judge scores (when it is off); ``None`` when every item is scored."""
        names = {getattr(e, "value", e) for e in enabled}
        truth = {gt.query_id: gt for gt in ground_truths}
        with_assertions = sum(bool(gt.assertions) for gt in ground_truths)
        bare = sum(
            1
            for q in queries
            if (gt := truth.get(q.query_id)) is None
            or not (
                gt.ground_truth
                or gt.reference_sources
                or gt.expected_entities
                or gt.expected_relationships
                or gt.assertions
            )
        )
        parts = []
        if with_assertions and EvaluatorType.ASSERTION.value not in names:
            parts.append(
                f"{with_assertions} of {len(queries)} items carry assertions and "
                "the assertion evaluator is off (add it to --evaluators)"
            )
        if bare and not pairwise_judge:
            parts.append(
                f"{bare} of {len(queries)} items have no gold answer, reference "
                "sources, expected entities or assertions: only --pairwise-judge "
                "(over two --search-strategy) scores them"
            )
        if not parts:
            return None
        return "Unscored answers: " + "; ".join(parts) + "."

    async def evaluate_dataset(
        self,
        queries: list[EvaluationQuery],
        ground_truths: list[EvaluationGroundTruth],
        show_progress: bool = True,
        *,
        dataset_path: str | Path | None = None,
        cli_args: dict[str, Any] | None = None,
    ) -> tuple[list[EvaluationResult], list[EvaluationReport], EvaluationSummary]:
        """Answer, score and summarize a dataset; the summary carries the manifest.

        ``dataset_path`` (the file the queries were loaded from) and
        ``cli_args`` are recorded in ``summary.run_manifest`` when given.
        """
        start_time = datetime.now()
        logger.info("Starting evaluation for %s queries", len(queries))

        try:
            with usage_scope() as answering:
                results = await self._generate_answers(queries, show_progress)
            reports, summary = await self._score(
                queries,
                results,
                ground_truths,
                start_time=start_time,
                answer_usage=LLMUsage.model_validate(answering.snapshot()),
                dataset_path=dataset_path,
                cli_args=cli_args,
            )
            return results, reports, summary
        except Exception as e:
            log_error(logger, logging.ERROR, "Dataset evaluation failed: %s", error=e)
            raise EvaluationException.caused_by("Dataset evaluation failed", e) from e

    async def score_answers(
        self,
        queries: list[EvaluationQuery],
        results: list[EvaluationResult],
        ground_truths: list[EvaluationGroundTruth],
        *,
        start_time: datetime,
        answer_usage: LLMUsage,
        dataset_path: str | Path | None = None,
        cli_args: dict[str, Any] | None = None,
    ) -> tuple[list[EvaluationReport], EvaluationSummary]:
        """Score answers ``answer_interleaved`` generated, as
        ``evaluate_dataset`` scores its own: the reports and the summary
        (``answer_usage``, what answering them spent, in its usage)."""
        try:
            return await self._score(
                queries,
                results,
                ground_truths,
                start_time=start_time,
                answer_usage=answer_usage,
                dataset_path=dataset_path,
                cli_args=cli_args,
            )
        except Exception as e:
            log_error(logger, logging.ERROR, "Dataset evaluation failed: %s", error=e)
            raise EvaluationException.caused_by("Dataset evaluation failed", e) from e

    async def _score(
        self,
        queries: list[EvaluationQuery],
        results: list[EvaluationResult],
        ground_truths: list[EvaluationGroundTruth],
        *,
        start_time: datetime,
        answer_usage: LLMUsage,
        dataset_path: str | Path | None,
        cli_args: dict[str, Any] | None,
    ) -> tuple[list[EvaluationReport], EvaluationSummary]:
        with usage_scope() as scoring:
            reports = await self._evaluate_results(queries, results, ground_truths)
        end_time = datetime.now()
        summary = self._generate_summary(
            queries, results, reports, start_time, end_time
        )
        summary.usage = {
            "answer_generation": answer_usage,
            "scoring": LLMUsage.model_validate(scoring.snapshot()),
        }
        summary.run_manifest = self.build_run_manifest(
            dataset_path,
            cli_args,
            queries=queries,
            ground_truths=ground_truths,
            index_builds=await self._read_index_builds(queries),
        )
        logger.info(
            "Evaluation completed: %s/%s queries processed",
            summary.successful_evaluations,
            summary.total_queries,
        )
        return reports, summary

    @staticmethod
    async def answer_interleaved(
        arms: Sequence[AnswerArm], *, show_progress: bool = True
    ) -> list[tuple[list[EvaluationResult], LLMUsage]]:
        """Answer the runs of a comparison interleaved, query by query.

        Answered one run after another, a slow hour of the service, a warm
        connection pool or a cache filled by the earlier runs lands on the
        later ones, and their latency and cost deltas measure that time as
        well as the strategy (an A/A pair of one configuration differed by
        up to 6 s). Here every query is answered by every run before the
        next query starts, the runs' order alternating (ABBA: forward on
        even queries, reversed on odd ones, and the other way round for
        every other repeat, ``attributes["eval.repeat"]``, so an even number
        of repeats balances each query), in one batch under the first
        run's ``processing.max_concurrency``: each query's answers start
        close together and no run is systematically first. The queries of
        every arm pair by position (one dataset). Returns per arm its
        results and the usage its answers spent.
        """
        if not arms:
            return []
        manager: EvaluationManager = arms[0].manager
        return await manager._answer_arms(arms, show_progress)

    def check_efforts(self, efforts: Iterable[str | None]) -> None:
        """Refuse the run when its answer model cannot apply one of
        ``efforts`` (the chain's ``check_effort``, no model call; a chain
        without one checks none).

        Raises:
            InvalidArgumentError: Naming the effort and the model.
        """
        if check := getattr(self.rag_chain, "check_effort", None):
            for effort in dict.fromkeys(e for e in efforts if e is not None):
                check(effort)

    async def warm_up(
        self, query: EvaluationQuery, efforts: Iterable[str | None] = ()
    ) -> None:
        """Answer one synthetic query the way ``query`` is answered (its
        strategy, suffix, top_k, search type), outside any timing, score and
        usage scope, so the next timed answer does not pay for opening the
        store connections and the models' first calls. Its question is no
        dataset question, so it fills no extraction cache entry they read;
        it uses no conversation memory. A failure is logged, not raised,
        but one every query would meet too: a ``ConfigurationError`` (a
        ``MethodologyNotIndexedError``, an embedding dimension the index
        does not hold), an ``IndexNotFoundError`` (nothing ingested under
        the suffix) or an ``InvalidArgumentError`` of the run's settings
        (an ``effort`` the answer model does not take), so the run stops
        before answering the dataset. The other ``efforts`` the run's queries
        ask for (their items' ``metadata.effort``) are checked first, with
        the chain's ``check_effort`` (no model call): an item whose effort
        the answer model refuses stops the run too, as ``--effort`` does."""
        self.check_efforts(efforts)
        inputs = {
            key: query.metadata[key] for key in _WARM_UP_KEYS if key in query.metadata
        }
        try:
            await self.rag_chain.ainvoke(
                {**inputs, "query": _WARM_UP_QUESTION, "use_memory": False}
            )
        except (ConfigurationError, IndexNotFoundError, InvalidArgumentError):
            # The namespace or the settings serve no query of this run: fail
            # fast.
            raise
        except Exception as e:  # noqa: BLE001 - a warm-up is best-effort
            log_error(
                logger,
                logging.WARNING,
                "The warm-up query failed, so the first timed answers may "
                "include the warm-up time: %s",
                error=e,
            )

    async def _generate_answers(
        self, queries: list[EvaluationQuery], show_progress: bool
    ) -> list[EvaluationResult]:
        ((results, _),) = await self._answer_arms(
            [AnswerArm(manager=self, queries=queries)], show_progress
        )
        return results

    async def _answer_arms(
        self, arms: Sequence[AnswerArm], show_progress: bool
    ) -> list[tuple[list[EvaluationResult], LLMUsage]]:
        """``answer_interleaved`` on this manager's batch processor."""
        count = len(arms[0].queries)
        if any(len(arm.queries) != count for arm in arms):
            raise EvaluationException(
                "the interleaved runs must answer the same number of queries"
            )
        # (arm, query index) in answer order: every arm per query, the arms
        # of each repeat (``eval.repeat``) forward on even queries and
        # reversed on odd ones, and the other way round on every other
        # repeat. ABBA over pairs of queries left an odd-sized dataset one
        # query unbalanced; reversed per repeat too, an even number of
        # repeats balances every query.
        repeats: dict[Any, list[int]] = {}
        for a, arm in enumerate(arms):
            repeats.setdefault(arm.attributes.get("eval.repeat", 1), []).append(a)
        order = [
            (a, j)
            for j in range(count)
            for g, members in enumerate(repeats.values())
            for a in (members if (j + g) % 2 == 0 else reversed(members))
        ]
        # Per answer (keyed by its input, which every attempt receives), the
        # usage of the attempts that raised and the time from its first
        # attempt's start to its last one's end: a failed or timed-out answer
        # keeps what it spent, so a strategy that fails is not cheaper.
        spent: dict[int, _AnswerSpend] = {}
        inputs: list[dict[str, Any]] = []
        arm_of: dict[int, int] = {}
        query_ids: dict[int, str] = {}
        parent = current_meter()
        meters = [UsageMeter(parent=parent) for _ in arms]

        def prepare_inputs(items: list[tuple[int, int]]) -> list[dict[str, Any]]:
            # The question wins over a ``query`` metadata key, as in load_data.
            for a, j in items:
                query = arms[a].queries[j]
                single_input = {
                    **_rag_input_fields(query.metadata),
                    "query": query.question,
                }
                arm_of[id(single_input)] = a
                query_ids[id(single_input)] = query.query_id
                inputs.append(single_input)
            return inputs

        async def answer_one(single_input: dict[str, Any]) -> Any:
            arm = arms[arm_of[id(single_input)]]
            record = spent.setdefault(id(single_input), _AnswerSpend())
            with (
                metering(meters[arm_of[id(single_input)]]),
                observability.bind_attributes(**arm.attributes),
                (
                    extraction_cache_scope(arm.extraction_scope)
                    if arm.extraction_scope is not None
                    else contextlib.nullcontext()
                ),
                usage_scope() as meter,
                observability.span_timings() as stages,
            ):
                try:
                    return await arm.manager.rag_chain.ainvoke(single_input)
                except BaseException:
                    record.failed_usage.append(meter.snapshot())
                    raise
                finally:
                    record.end = time.monotonic()
                    record.add_stages(stages)

        # The error an answer failed every attempt with, by its input's
        # index; each answer's log lines carry its dataset query_id.
        errors: dict[int, BaseException] = {}
        raw_results = await self.batch_processor.aexecute_with_fallback(
            items_to_process=order,
            prepare_inputs_func=prepare_inputs,
            sequential_func=answer_one,
            task_name="Answer Generation",
            show_progress=show_progress,
            errors=errors,
            item_ids=lambda single_input: {"query_id": query_ids[id(single_input)]},
        )
        raw_by_arm: list[list[Any]] = [[None] * count for _ in arms]
        records_by_arm: list[list[_AnswerSpend | None]] = [[None] * count for _ in arms]
        errors_by_arm: list[dict[int, BaseException]] = [{} for _ in arms]
        for index, ((a, j), raw) in enumerate(zip(order, raw_results, strict=True)):
            raw_by_arm[a][j] = raw
            if index in errors:
                errors_by_arm[a][j] = errors[index]
            if index < len(inputs):
                records_by_arm[a][j] = spent.get(id(inputs[index]))
        answered = []
        for a, arm in enumerate(arms):
            results = await arm.manager._build_results(
                arm.queries, raw_by_arm[a], records_by_arm[a], errors_by_arm[a]
            )
            answered.append((results, LLMUsage.model_validate(meters[a].snapshot())))
        return answered

    async def _build_results(
        self,
        queries: list[EvaluationQuery],
        raw_results: list[Any],
        records: list[_AnswerSpend | None],
        errors: dict[int, BaseException] | None = None,
    ) -> list[EvaluationResult]:
        """One ``EvaluationResult`` per query from the chain's raw results,
        sources attributed to files; ``errors``: the error each answer that
        failed every attempt failed with, by its query's index."""
        results = []
        provenance: list[SourceProvenance] = []
        for index, (query, raw_result, record) in enumerate(
            zip(queries, raw_results, records, strict=True)
        ):
            provenance.append(self._extract_source_provenance(raw_result))
            try:
                rag_metadata = self._extract_from_result(raw_result, "metadata", {})
                error_message = self._detect_generation_error(
                    raw_result, rag_metadata, (errors or {}).get(index)
                )
                answer = self._extract_from_result(raw_result, "answer", "")
                results.append(
                    EvaluationResult(
                        query_id=query.query_id,
                        question=query.question,
                        generated_answer=answer,
                        ground_truth="",
                        retrieved_contexts=self._extract_from_result(
                            raw_result, "sources", []
                        ),
                        **self._extract_source_details(raw_result),
                        cited_source_ids=cited_source_ids(raw_result),
                        cited_section_types=cited_section_types(raw_result),
                        citations=citation_records(raw_result),
                        search_strategy=rag_metadata.get("search_strategy"),
                        response_time=_response_time(
                            rag_metadata.get("processing_time"), record
                        ),
                        # The query's, else the one the chain's config
                        # searched with.
                        search_type=query.metadata.get("search_type")
                        or self.config.search.search_type.value,
                        top_k=query.metadata.get("top_k"),
                        retrieval_multiplier=query.metadata.get("retrieval_multiplier"),
                        metadata=query.metadata,
                        error=error_message is not None,
                        error_message=error_message,
                        abstained=error_message is None
                        and self._is_abstention(answer, rag_metadata),
                        **self._decline_details(rag_metadata),
                        rerank_status=(rag_metadata.get("rerank") or {}).get("status"),
                        degraded_error=self._degraded_error(rag_metadata),
                        degraded_steps=self._degraded_steps(rag_metadata),
                        guardrail_blocked=self._guardrail_block(rag_metadata),
                        category=query.category,
                        usage=_answer_usage(rag_metadata.get("usage"), record),
                        stage_seconds=_stage_seconds(record),
                    )
                )
            except Exception as e:  # noqa: BLE001 - isolate one query's failure
                # The error may quote the answer: a digest at ERROR, the
                # traceback at DEBUG.
                log_failure(
                    logger,
                    logging.ERROR,
                    "Failed to process result for query '%s': %s",
                    query.query_id,
                    error=e,
                    traceback=True,
                )
                failure = result_error_text(e)
                results.append(
                    EvaluationResult(
                        query_id=query.query_id,
                        question=query.question,
                        generated_answer="",
                        ground_truth="",
                        metadata={"error": failure},
                        error=True,
                        error_message=failure,
                        response_time=_elapsed(record),
                        usage=_answer_usage(None, record),
                        stage_seconds=_stage_seconds(record),
                    )
                )
        await self._attribute_sources(queries, results, provenance)
        return results

    async def _attribute_sources(
        self,
        queries: list[EvaluationQuery],
        results: list[EvaluationResult],
        provenance: list[SourceProvenance],
    ) -> None:
        """Set ``retrieved_source_ids``: per source, the file names it maps to.

        A source that names no file directly (entity, relationship, community
        report) is attributed to the files of the text units in its lineage,
        resolved in one batched lookup per index suffix, ordered by how many of
        those text units each file holds. A source that still
        maps to no file stays ``[]`` (unattributable).
        """
        resolved: dict[str | None, dict[str, str]] = {}
        if self.source_resolver is not None:
            pending: dict[str | None, set[str]] = defaultdict(set)
            for query, sources in zip(queries, provenance, strict=True):
                for files, unit_ids in sources:
                    if not files:
                        pending[query.metadata.get("namespace")].update(unit_ids)
            for suffix, wanted in pending.items():
                if not wanted:
                    continue
                try:
                    resolved[suffix] = await self.source_resolver.aresolve(
                        sorted(wanted), suffix
                    )
                except Exception as e:  # noqa: BLE001 - attribution is best-effort
                    log_error(
                        logger,
                        logging.WARNING,
                        "Could not resolve %s text-unit ids to files (suffix "
                        "'%s'); those sources stay unattributable: %s",
                        len(wanted),
                        suffix,
                        error=e,
                    )
        for query, result, sources in zip(queries, results, provenance, strict=True):
            mapping = resolved.get(query.metadata.get("namespace"), {})
            result.retrieved_source_ids = [
                files or self._files_by_support(unit_ids, mapping)
                for files, unit_ids in sources
            ]

    @staticmethod
    def _files_by_support(unit_ids: list[str], mapping: dict[str, str]) -> list[str]:
        """Files of a source's lineage, the most-supported first (then by name).

        The retrieval evaluator ranks files, so a community report spends its
        top-k slots on the files most of its text units come from.
        """
        support = Counter(mapping[u] for u in unit_ids if u in mapping)
        return sorted(support, key=lambda name: (-support[name], name))

    @staticmethod
    def _degraded_error(rag_metadata: Any) -> str | None:
        """The type name of a step failure the strategy absorbed, if any."""
        return DegradationReport.of(_mapping(rag_metadata)).degraded_error

    @staticmethod
    def _degraded_steps(rag_metadata: Any) -> list[str]:
        """The steps of the chain's degradation ledger (``degraded``)."""
        report = DegradationReport.of(_mapping(rag_metadata))
        return [entry.step for entry in report.degraded if entry.step]

    @staticmethod
    def _guardrail_block(rag_metadata: Any) -> Literal["input", "output"] | None:
        """Which text the guardrail blocked (the query or the answer), if any."""
        metadata = _mapping(rag_metadata) or {}
        if not metadata.get("blocked"):
            return None
        # A blocked question ran nothing whose output could be screened.
        sources = {record.get("source") for record in metadata.get("guardrail") or []}
        return "output" if "output" in sources else "input"

    @staticmethod
    def _is_abstention(answer: Any, rag_metadata: Any) -> bool:
        """True for a declined answer: the chain's ``abstained`` flag (the
        no-context reply, a ``[NO_ANSWER]`` decline, the insufficient-context
        policy). The reply's text is not read: it is in the query's
        language, and an answer that happens to read the same is no
        decline."""
        return isinstance(rag_metadata, dict) and bool(rag_metadata.get("abstained"))

    @staticmethod
    def _decline_details(rag_metadata: Any) -> dict[str, Any]:
        """The chain's per-answer decline and sufficiency fields, kept in the
        saved results: why it declined, whether the strategy judged its
        context insufficient (and why), and the strategy's run records
        (``RunRecord``)."""
        if not isinstance(rag_metadata, dict):
            return {}
        sufficient = rag_metadata.get(CONTEXT_SUFFICIENT_KEY)
        reason = rag_metadata.get(INSUFFICIENCY_REASON_KEY)
        return {
            "abstention_reason": rag_metadata.get(ABSTENTION_REASON_KEY),
            "context_sufficient": sufficient if isinstance(sufficient, bool) else None,
            "insufficiency_reason": None if reason is None else str(reason),
            "strategy_records": {
                spec.key: dict(record)
                for spec in run_records()
                if isinstance(record := rag_metadata.get(spec.key), dict)
            },
        }

    @staticmethod
    def _is_unanswerable(query_or_result: EvaluationQuery | EvaluationResult) -> bool:
        return query_or_result.metadata.get("answerable") is False

    @staticmethod
    def _detect_generation_error(
        raw_result: Any, rag_metadata: Any, error: BaseException | None = None
    ) -> str | None:
        """Return why answer generation failed, or None if it succeeded.

        Two failure shapes reach here without raising: the RAG chain's
        ignore_errors fallback (answer=DEFAULT_ERROR_MESSAGE, metadata
        ``{"error": True}``) and ``BATCH_ITEM_FAILED`` (or ``None``) for an
        item that failed every attempt (``error``, its last error). Neither
        is a real answer, so neither may be scored. Either is named by its
        class and type, and its text unless an unexpected failure's
        (``named_failure_text``).
        """
        if raw_result is None or raw_result is BATCH_ITEM_FAILED:
            if error is None:
                return "answer generation returned no result"
            return result_error_text(error)
        if not (isinstance(rag_metadata, dict) and rag_metadata.get("error")):
            return None
        detail = None
        if isinstance(raw_result, RAGOutput) and raw_result.search_results:
            detail = raw_result.search_results.metadata.get("error")
        if not detail:
            return "RAG chain returned an error response"
        error_class = error_class_of(rag_metadata.get(ERROR_CLASS_KEY))
        return named_failure_text(
            error_class,
            str(rag_metadata.get("error_type") or "error"),
            shown_error_text(error_class, str(detail), audience="operator"),
        )

    @staticmethod
    def _raw_sources(raw_result: Any) -> list[Any]:
        if isinstance(raw_result, RAGOutput):
            sources: Any = raw_result.sources
        elif isinstance(raw_result, dict):
            sources = raw_result.get("sources")
        else:
            return []
        return sources if isinstance(sources, list) else []

    @classmethod
    def _extract_source_details(cls, raw_result: Any) -> dict[str, Any]:
        """Per-source section types and the graph elements the model was given.

        Fills ``retrieved_source_types`` (parallel to the sources),
        ``retrieved_entities`` (entity names) and ``retrieved_relationships``
        (endpoint names and description) of an ``EvaluationResult``.
        """
        types: list[str] = []
        entities: list[str] = []
        relationships: list[dict[str, str]] = []
        for source in cls._raw_sources(raw_result):
            metadata = source.get("metadata") if isinstance(source, dict) else None
            if not isinstance(metadata, dict):
                types.append("")
                continue
            section_type = str(metadata.get("section_type") or "")
            types.append(section_type)
            # The entities a source is about, read as every surface reads
            # them (source_fields.entity_refs).
            refs = source_fields.entity_refs(section_type, metadata, None)
            if section_type == SectionType.ENTITY.value:
                if name := (refs[0].name or "").strip():
                    entities.append(name)
            elif section_type == SectionType.RELATIONSHIP.value:
                source, target = (ref.name or "" for ref in refs)
                relationships.append(
                    {
                        "source": source,
                        "target": target,
                        "description": str(metadata.get("description") or ""),
                    }
                )
        return {
            "retrieved_source_types": types,
            "retrieved_entities": entities,
            "retrieved_relationships": relationships,
        }

    @classmethod
    def _extract_source_provenance(cls, raw_result: Any) -> SourceProvenance:
        """Per reported source, in rank order: file names and text-unit lineage.

        File names come from the chunk attributes the indexer stores
        (``file_name`` / ``file_path``, top-level or under ``attributes``).
        Lineage is the source's ``text_unit_ids`` (entities, relationships,
        community reports) or, for a text unit without a file name, its own id.
        Document ids are not used: they are content hashes no dataset names.
        """
        provenance: SourceProvenance = []
        for source in cls._raw_sources(raw_result):
            files: list[str] = []
            unit_ids: list[str] = []
            if isinstance(source, dict):
                metadata = source.get("metadata")
                payloads = [source]
                if isinstance(metadata, dict):
                    payloads.append(metadata)
                for payload in payloads:
                    if name := source_fields.file_name(payload):
                        files.append(name)
                    unit_ids.extend(source_fields.id_list(payload.get("text_unit_ids")))
                if (
                    isinstance(metadata, dict)
                    and metadata.get("section_type") == SectionType.TEXT.value
                ):
                    own_id = metadata.get("chunk_id") or metadata.get("source_id")
                    if own_id:
                        unit_ids.append(str(own_id))
            provenance.append((list(dict.fromkeys(files)), merge_lineages([unit_ids])))
        return provenance

    def create_lean_context_strings(
        self, sources_list: list[dict[str, Any]]
    ) -> list[str]:
        lean_contexts = []
        # The translation a hit's text field holds in the index language
        # (the retriever renders the same one).
        translated_key = translated_text_field(index_language(self.config))
        desired_fields = [
            "description",
            "full_content",
            # `content` is RetrievalResult's text field — the vector retriever populates
            # it and nothing else, so without it those results fell through to
            # _create_minimal_info and were stored as id+score with no text.
            "content",
            "name",
            "summary",
            translated_key,
        ]

        for item in sources_list:
            # ``content`` is the exact (possibly budget-truncated) text the
            # answer model saw; it already embeds the section's name/summary/
            # description, so re-adding those metadata fields would duplicate
            # them — and for a truncated section would credit text the model
            # never read. Fall back to field extraction only when it is empty.
            content = item.get("content")
            if isinstance(content, str) and content.strip():
                lean_contexts.append(content)
                continue
            if self._is_truncated(item):
                lean_contexts.append(self._create_minimal_info(item))
                continue
            payloads_to_search = self._get_payloads_to_search(item)
            lean_item = self._extract_fields(payloads_to_search, desired_fields)

            if lean_item:
                lean_contexts.append(str(lean_item))
            else:
                lean_contexts.append(self._create_minimal_info(item))

        return lean_contexts

    @staticmethod
    def _is_truncated(item: dict[str, Any]) -> bool:
        metadata = item.get("metadata")
        return isinstance(metadata, dict) and bool(metadata.get("truncated"))

    @staticmethod
    def _get_payloads_to_search(item: dict[str, Any]) -> list[dict[str, Any]]:
        payloads = []

        if isinstance(item.get("metadata", {}).get("attributes"), dict):
            payloads.append(item["metadata"]["attributes"])

        if isinstance(item.get("metadata"), dict):
            payloads.append(item["metadata"])

        payloads.append(item)
        return payloads

    @staticmethod
    def _extract_fields(
        payloads: list[dict[str, Any]],
        desired_fields: list[str],
    ) -> dict[str, Any]:
        lean_item = {}

        for field in desired_fields:
            if field in lean_item:
                continue

            for payload in payloads:
                if field in payload and payload[field]:
                    lean_item[field] = payload[field]
                    break

        return lean_item

    @staticmethod
    def _create_minimal_info(item: dict[str, Any]) -> str:
        minimal_info = {"source": item.get("source"), "score": item.get("score")}
        return str({k: v for k, v in minimal_info.items() if v is not None})

    def _extract_from_result(
        self, raw_result: Any, key: str, default: Any = None
    ) -> Any:
        if raw_result is BATCH_ITEM_FAILED:
            return default
        if isinstance(raw_result, RAGOutput):
            if key == "sources" and hasattr(raw_result, key):
                sources_list = getattr(raw_result, key, [])
                return self.create_lean_context_strings(sources_list)
            return getattr(raw_result, key, default)

        if isinstance(raw_result, dict):
            value = raw_result.get(key, default)
            if key == "sources" and isinstance(value, list):
                return self.create_lean_context_strings(value)
            return value

        return default if key != "answer" else str(raw_result)

    async def _evaluate_results(
        self,
        queries: list[EvaluationQuery],
        results: list[EvaluationResult],
        ground_truths: list[EvaluationGroundTruth],
    ) -> list[EvaluationReport]:
        all_reports: list[EvaluationReport] = []
        ground_truth_map = {gt.query_id: gt.ground_truth for gt in ground_truths}
        gt_obj_map = {gt.query_id: gt for gt in ground_truths}

        for result in results:
            result.ground_truth = ground_truth_map.get(result.query_id, "")
            # Thread graph-aware expectations onto the result so the
            # GraphAwareEvaluator can score entity/relationship coverage without
            # changing the evaluator signature.
            if gt := gt_obj_map.get(result.query_id):
                # Copy so a downstream in-place mutation of result.metadata does
                # not corrupt the shared ground-truth lists.
                result.metadata["expected_entities"] = list(gt.expected_entities)
                result.metadata["expected_relationships"] = [
                    dict(rel) if isinstance(rel, dict) else rel
                    for rel in gt.expected_relationships
                ]
                result.metadata["reference_sources"] = list(gt.reference_sources)
                if gt.assertions:
                    result.metadata[ASSERTIONS_KEY] = [
                        a.model_dump(mode="json") for a in gt.assertions
                    ]

        # A failed answer generation (RAG error fallback text or an empty
        # sentinel) is not an answer: scoring it would let LLM judges grade the
        # apology text. Exclude it from every evaluator; the summary counts it
        # as failed and its metrics as skipped.
        # An item marked metadata.answerable=false has no answer to grade; it is
        # scored only on whether the chain abstained (abstention_statistics).
        scorable = [
            (query, res)
            for query, res in zip(queries, results, strict=True)
            if not res.error and not self._is_unanswerable(query)
        ]
        errored = sum(1 for res in results if res.error)
        if errored:
            logger.warning(
                "Excluding %s/%s queries from scoring: answer generation failed",
                errored,
                len(results),
            )
        scorable_queries = [query for query, _ in scorable]
        scorable_results = [res for _, res in scorable]
        gt_list = [res.ground_truth for res in scorable_results]

        # Graph-aware coverage emits nothing when the dataset carries no
        # expected_entities/relationships. Say so once (metric_outcomes also
        # counts the skips); info, not warning, since it is enabled by default.
        if EvaluatorType.GRAPH_AWARE in self.evaluators and not any(
            gt.expected_entities or gt.expected_relationships for gt in ground_truths
        ):
            logger.info(
                "graph_aware evaluator is enabled but no dataset row supplies "
                "expected_entities/expected_relationships — no coverage metric "
                "will be reported. Add them to the evaluation dataset to measure "
                "entity/relationship recall."
            )

        if not scorable_results:
            return all_reports

        for evaluator_type, evaluator in self.evaluators.items():
            try:
                # The judge model calls nest under this span instead of each
                # starting a root trace of its own.
                with observability.span(
                    "kg_rag.evaluate",
                    evaluator=evaluator_type.value,
                    items=len(scorable_results),
                ):
                    reports = await evaluator.aevaluate_batch(
                        scorable_queries, scorable_results, gt_list
                    )
                all_reports.extend(reports)
            except Exception as e:  # noqa: BLE001 - recorded per query below
                # The error may quote a judge's reply: a digest at ERROR, the
                # traceback at DEBUG.
                log_failure(
                    logger,
                    logging.ERROR,
                    "Failed to run '%s' evaluation: %s",
                    evaluator_type.value,
                    error=e,
                    traceback=True,
                )
                # Every answer is already generated: record the crash per query
                # (as the per-query path in BaseGraphRAGEvaluator does) so the results
                # are still saved and the summary counts the metrics as failed;
                # --max-failure-rate then decides the exit code.
                all_reports.extend(
                    evaluator._create_empty_report(
                        query.query_id,
                        reason=f"Evaluator crashed: {result_error_text(e)}",
                    )
                    for query in scorable_queries
                )

        return all_reports

    def _generate_summary(
        self,
        queries: list[EvaluationQuery],
        results: list[EvaluationResult],
        reports: list[EvaluationReport],
        start_time: datetime,
        end_time: datetime,
    ) -> EvaluationSummary:
        successful_evaluations = sum(
            1 for r in results if r.generated_answer and not r.error
        )
        response_times = [
            r.response_time for r in results if r.response_time and not r.error
        ]
        avg_response_time = (
            sum(response_times) / len(response_times) if response_times else 0.0
        )

        return EvaluationSummary(
            total_queries=len(queries),
            successful_evaluations=successful_evaluations,
            failed_evaluations=len(queries) - successful_evaluations,
            average_response_time=avg_response_time,
            stage_latency_seconds=stage_latency(results),
            metric_statistics=self._calculate_metric_statistics(reports),
            metric_outcomes=self._calculate_metric_outcomes(results, reports),
            abstention_statistics=self._calculate_abstention_statistics(
                results, reports
            ),
            answer_span_statistics=self._calculate_answer_span_statistics(reports),
            rerank_status_counts=dict(
                sorted(
                    Counter(
                        r.rerank_status.value for r in results if r.rerank_status
                    ).items()
                )
            ),
            degraded_error_counts=dict(
                sorted(
                    Counter(
                        r.degraded_error for r in results if r.degraded_error
                    ).items()
                )
            ),
            degraded_step_counts=dict(
                sorted(
                    Counter(
                        step for r in results for step in set(r.degraded_steps)
                    ).items()
                )
            ),
            degraded_queries=sum(
                1 for r in results if r.degraded_error or r.degraded_steps
            ),
            guardrail_blocked_counts=dict(
                sorted(
                    Counter(
                        r.guardrail_blocked for r in results if r.guardrail_blocked
                    ).items()
                )
            ),
            structured_statistics=structured_statistics(results),
            iterative_statistics=iterative_statistics(results),
            grouped_statistics=self._calculate_grouped_statistics(
                queries, results, reports
            ),
            benchmarks=self.labels_of(queries, "benchmark"),
            evaluation_start_time=start_time,
            evaluation_end_time=end_time,
            configuration=self.config.evaluation.model_dump(),
        )

    @staticmethod
    def holds_dense_script(
        queries: list[EvaluationQuery], ground_truths: list[EvaluationGroundTruth]
    ) -> bool:
        """Whether a question, a gold answer or an answer alias holds text
        the token-F1 tokenizations of saved runs read differently
        (``text_matching.tokenized_by_script``: Han, Hangul, Kana, Thai and
        the other scripts written without spaces, Hebrew and Arabic)."""
        texts: list[str] = [q.question for q in queries]
        texts += [gt.ground_truth for gt in ground_truths]
        for q in queries:
            texts += answer_aliases(q.metadata)
        return any(isinstance(t, str) and tokenized_by_script(t) for t in texts)

    @staticmethod
    def labels_of(queries: list[EvaluationQuery], key: str) -> dict[str, int]:
        """Queries per ``metadata.<key>`` label (``benchmark``: the benchmark
        a row was prepared from; ``split``: its half). Rows without one:
        none."""
        return dict(
            sorted(
                Counter(
                    str(q.metadata[key]) for q in queries if q.metadata.get(key)
                ).items()
            )
        )

    @classmethod
    def _calculate_grouped_statistics(
        cls,
        queries: list[EvaluationQuery],
        results: list[EvaluationResult],
        reports: list[EvaluationReport],
    ) -> dict[str, dict[str, dict[str, dict[str, float]]]]:
        """Metric statistics per actual strategy, category and difficulty,
        plus the retrieval metrics per source section type.

        A pooled mean hides that ``auto`` answers queries with different
        strategies, and mixes easy and hard questions; grouping makes runs and
        strategies comparable.
        """
        attributes: dict[str, dict[str, str | None]] = {
            q.query_id: {"category": q.category, "difficulty": q.difficulty}
            for q in queries
        }
        for r in results:
            attributes.setdefault(r.query_id, {})["search_strategy"] = r.search_strategy

        grouped: dict[str, dict[str, dict[str, dict[str, float]]]] = {}
        for dimension in ("search_strategy", "category", "difficulty"):
            buckets: dict[str, list[EvaluationReport]] = defaultdict(list)
            for report in reports:
                value = attributes.get(report.query_id, {}).get(dimension)
                if value:
                    buckets[str(value)].append(report)
            stats = {
                value: cls._calculate_metric_statistics(bucket)
                for value, bucket in sorted(buckets.items())
            }
            if any(stats.values()):
                grouped[dimension] = stats
        # Retrieval metrics per section type, from each retrieval report's
        # by-source-type scores (one query contributes to several types).
        by_type: dict[str, dict[str, list[float]]] = defaultdict(
            lambda: defaultdict(list)
        )
        for report in reports:
            for source_type, scores in (
                report.metadata.get(BY_SOURCE_TYPE_KEY) or {}
            ).items():
                for metric, value in scores.items():
                    by_type[source_type][metric].append(value)
        if by_type:
            grouped["source_type"] = {
                source_type: {
                    metric: cls._value_statistics(values)
                    for metric, values in sorted(metrics.items())
                }
                for source_type, metrics in sorted(by_type.items())
            }
        return grouped

    _LIBRARIES = (
        "ragas",
        "langchain",
        "langchain-core",
        "langchain-aws",
        "langchain-community",
    )

    @staticmethod
    def _manifest_arg(name: str, value: Any) -> Any:
        if isinstance(value, Path):
            return str(value)
        # ``--model-base-url`` may carry a key in its userinfo or query.
        if name.endswith("_url") and isinstance(value, str):
            return safe_url(value)
        return value

    def build_run_manifest(
        self,
        eval_data_path: str | Path | None = None,
        cli_args: dict[str, Any] | None = None,
        *,
        queries: list[EvaluationQuery] | None = None,
        ground_truths: list[EvaluationGroundTruth] | None = None,
        index_builds: dict[str, dict[str, Any] | None] | None = None,
    ) -> dict[str, Any]:
        """Record what produced a run so two summaries can be compared.

        ``index_builds`` (per queried suffix, the build record its index
        holds; see ``_read_index_builds``) is recorded as ``index``.
        """
        enabled = set(self.evaluators) or set(self.config.evaluation.enabled_evaluators)
        args = cli_args or {}
        # run-eval judges pairs only when it compares two or more strategies,
        # or a strategy with --baseline-results.
        pairwise_judge = bool(args.get("pairwise_judge")) and (
            len(args.get("search_strategy") or ()) > 1
            or bool(args.get("baseline_results"))
        )
        uses_judge = pairwise_judge or bool(enabled & JUDGE_EVALUATORS)
        evaluation = self.config.evaluation
        answer_model = self.config.model_id(ModelRole.ANSWER_GENERATION)
        judge_model = self.config.model_id(ModelRole.EVALUATION)
        dataset: dict[str, Any] = {}
        if queries is not None:
            dataset["num_queries"] = len(queries)
            # The benchmark the rows were prepared from (prepare-benchmark's
            # metadata.benchmark), so a summary says which one it scored.
            dataset["benchmarks"] = self.labels_of(queries, "benchmark")
            # The halves the queries come from (metadata.split, run-eval
            # --split): runs of other halves share no question.
            dataset["splits"] = self.labels_of(queries, "split")
            # Token F1's tokenizations differ only on the text of some
            # scripts (Han, Hangul, Kana, Thai, Hebrew, Arabic, ...): without
            # any, runs scored with either compare.
            dataset["dense_script"] = self.holds_dense_script(
                queries, ground_truths or []
            )
        if split := args.get("split"):
            # The half run-eval --split kept.
            dataset["split"] = split
        if eval_data_path is not None:
            path = Path(eval_data_path)
            content = path.read_bytes()
            dataset["path"] = str(path)
            dataset["sha256"] = hashlib.sha256(content).hexdigest()
            # The file's parsed JSON, so files differing only in formatting
            # compare equal, and the metadata the CLI adds to every query
            # (strategy, suffix, top_k) does not count as the dataset's.
            data = json.loads(content)
            dataset["content_sha256"] = content_sha256(data)
            # How prepare-benchmark drew it (seed, sizes, split, sources),
            # when its prepared.json describes this file.
            if (prepared := read_prepared(path, data)) is not None:
                dataset["prepared"] = prepared
        elif queries is not None:
            # A library caller that read no file: its queries as given.
            dataset["content_sha256"] = content_sha256(
                {
                    "queries": [q.model_dump(mode="json") for q in queries],
                    "ground_truths": [
                        gt.model_dump(mode="json") for gt in ground_truths or []
                    ],
                }
            )
        git_sha, git_dirty = self._git_state()
        settings = answer_settings(self.config)
        return {
            "created_at": datetime.now(UTC).isoformat(),
            "package_version": __version__,
            "git_sha": git_sha,
            "git_dirty": git_dirty,
            # Every setting that can change an answer or a score, without
            # the environment (cache_keys.answer_settings).
            "retrieval_config_sha256": answer_settings_fingerprint(self.config),
            # The settings the hash is of, so a refused pooling or a
            # comparison names the ones that differ.
            "answer_settings": settings,
            "index": dict(index_builds or {}),
            "library_versions": {
                name: self._package_version(name) for name in self._LIBRARIES
            },
            "dataset": dataset,
            "cli_args": {
                k: self._manifest_arg(k, v) for k, v in (cli_args or {}).items()
            },
            "models": {
                "answer_generation": answer_model,
                "evaluation_judge": judge_model if uses_judge else None,
                # LLM judges favour their own outputs (self-preference): a
                # judge that is the answer model inflates its scores.
                "judge_is_answer_model": (
                    model_id_value(judge_model) == model_id_value(answer_model)
                    if uses_judge
                    else None
                ),
                "evaluation_embedding": (
                    model_id_value(self.config.embedding_model_id)
                    if EvaluatorType.RAGAS in enabled
                    else None
                ),
                "answer_span": (
                    model_id_value(self.config.model_id(ModelRole.ANSWER_SPAN))
                    if EvaluatorType.ANSWER_MATCH in enabled
                    and evaluation.answer_span == "extracted"
                    else None
                ),
                # The judges' reasoning effort (evaluation.judge_effort, else
                # the judge model's tier): a judge at another effort scores
                # differently.
                "judge_effort": (
                    judge_effort(self.config, judge_model) if uses_judge else None
                ),
            },
            # How exact match and token F1 read an answer: two runs scored
            # differently are not comparable on them.
            "answer_scoring": (
                answer_scoring(self.config)
                if EvaluatorType.ANSWER_MATCH in enabled
                else None
            ),
            # Whether the answers cite (the answer prompt asks for markers):
            # the switch and, per strategy, what it resolves to (auto's
            # routes and iterative's base included), and how the citation
            # metrics weigh a citation's files: arms that differ compare
            # those too, and a re-score reads each strategy's answers as
            # they were written.
            "citations": {
                "enabled": self.config.search.citations.enabled,
                "strategies": {
                    s.value: citations_enabled(self.config, s)
                    for s in SearchStrategy
                    if s is not SearchStrategy.AUTO
                },
                "scoring": CITATION_SCORING,
            },
            # The answer prompt each strategy's answers were written with
            # (search.answer_prompt_style, resolved; auto's routes and
            # iterative included): a concise and a comprehensive answer
            # differ in length and shape, so a comparison of the two
            # measures the prompt as well.
            "answer_prompt_style": {
                s.value: self.config.search.answer_prompt_style_for(s)
                for s in SearchStrategy
                if s is not SearchStrategy.AUTO
            },
            # What the usage records count (USAGE_SCHEMA: 2 meters the
            # rerank requests), so a comparison prices like with like.
            "usage_schema": USAGE_SCHEMA,
            "pairwise_judge": (
                {
                    "overall": evaluation.pairwise_overall,
                    "mode": evaluation.pairwise_mode,
                    "overlap_model": (
                        model_id_value(self.config.model_id(ModelRole.PAIRWISE_OVERLAP))
                        if evaluation.pairwise_mode == "differential"
                        else None
                    ),
                }
                if pairwise_judge
                else None
            ),
            "assertion_scoring": (
                {"trials": evaluation.assertion_trials}
                if EvaluatorType.ASSERTION in enabled
                else None
            ),
            "enabled_evaluators": sorted(e.value for e in enabled),
            "dropped_evaluators": dict(self.dropped_evaluators),
        }

    async def _read_index_builds(
        self, queries: list[EvaluationQuery]
    ) -> dict[str, dict[str, Any] | None]:
        """Per queried suffix, the build record of its text-unit index.

        Read through the chain's DOCUMENT retriever (the indices the answers
        came from); ``None`` for a suffix whose index records no build (built
        before ingestion recorded one, or a backend without index metadata)
        or cannot be read. Empty for a chain that is not a ``GraphRAGChain``.
        """
        if not isinstance(self.rag_chain, GraphRAGChain):
            return {}
        suffixes = sorted(
            {
                resolve_namespace(self.config, q.metadata.get("namespace"))
                for q in queries
            }
        )
        builds: dict[str, dict[str, Any] | None] = {}
        for suffix in suffixes:
            try:
                builds[suffix] = await self.rag_chain.aread_build_record(suffix)
            except Exception as e:  # noqa: BLE001 - the manifest entry is optional
                log_error(
                    logger,
                    logging.WARNING,
                    "Could not read the build record of suffix '%s': %s",
                    suffix,
                    error=e,
                )
                builds[suffix] = None
        return builds

    @staticmethod
    def _package_version(name: str) -> str | None:
        try:
            return version(name)
        except PackageNotFoundError:
            return None

    @staticmethod
    def _git_state() -> tuple[str | None, bool | None]:
        """``(HEAD sha, dirty)`` of the checkout this package runs from.

        Only a repository that tracks this package's own files counts: an
        install inside some other repository (e.g. a host project's ``.venv``)
        reports ``(None, None)`` rather than that repository's HEAD. ``dirty``
        is True when tracked files differ from HEAD.
        """
        git = shutil.which("git")
        if git is None:
            return None, None

        def _git(*args: str) -> str:
            return subprocess.run(  # nosec B603 - fixed argv, no shell
                [git, *args],
                cwd=_PACKAGE_DIR,
                capture_output=True,
                text=True,
                timeout=5,
                check=True,
            ).stdout.strip()

        try:
            _git("ls-files", "--error-unmatch", "__init__.py")
            sha = _git("rev-parse", "HEAD")
            dirty = bool(_git("status", "--porcelain", "--untracked-files=no"))
        except (OSError, subprocess.SubprocessError):
            return None, None
        return sha or None, dirty

    def _calculate_metric_outcomes(
        self,
        results: list[EvaluationResult],
        reports: list[EvaluationReport],
    ) -> dict[str, dict[str, dict[str, int]]]:
        """Count scored / failed / skipped per evaluator and metric.

        Only ``scored`` values enter ``metric_statistics``; this makes the
        excluded ones visible so a mean over 3 of 50 queries is not mistaken
        for a mean over 50. Queries whose answer generation failed, and items
        marked ``metadata.answerable=false``, are counted as ``skipped`` for
        every metric of every enabled evaluator.
        """
        outcomes: dict[str, dict[str, dict[str, int]]] = {}

        def _bump(evaluator: str, metric: str, kind: str, n: int = 1) -> None:
            counts = outcomes.setdefault(evaluator, {}).setdefault(
                metric, {"scored": 0, "failed": 0, "skipped": 0}
            )
            counts[kind] += n

        unscored = sum(1 for r in results if r.error or self._is_unanswerable(r))
        for evaluator_type, evaluator in self.evaluators.items():
            for name in evaluator.metric_names():
                _bump(evaluator_type.value, name, "skipped", unscored)

        for report in reports:
            evaluator_name = report.evaluator_type.value
            for metric in report.metrics:
                _bump(evaluator_name, metric.name, "scored")
            for kind, key in (
                ("failed", FAILED_METRICS_KEY),
                ("skipped", SKIPPED_METRICS_KEY),
            ):
                for metric_name in report.metadata.get(key) or {}:
                    _bump(evaluator_name, metric_name, kind)
        return outcomes

    def _calculate_answer_span_statistics(
        self, reports: list[EvaluationReport]
    ) -> dict[str, Any]:
        if EvaluatorType.ANSWER_MATCH not in self.evaluators:
            return {}
        scored = [
            r
            for r in reports
            if r.evaluator_type is EvaluatorType.ANSWER_MATCH and r.metrics
        ]
        return {
            "answer_span": self.config.evaluation.answer_span,
            "scored": len(scored),
            "fallbacks": sum(SPAN_FALLBACK_KEY in r.metadata for r in scored),
            "empty": sum(SPAN_EMPTY_KEY in r.metadata for r in scored),
        }

    @classmethod
    def _calculate_abstention_statistics(
        cls,
        results: list[EvaluationResult],
        reports: list[EvaluationReport] | None = None,
    ) -> dict[str, Any]:
        """Abstentions, and how well they track answerability.

        A failed answer (answer generation failed) is no decline: it counts
        as not declined and, with ``answer_match``, as a wrong answer, so a
        strategy cannot look better by failing where it would decline or
        answer wrongly.

        Always: the overall and per-strategy counts, ``completed`` =
        ``abstained`` (declined) + ``answered`` (not declined), ``failed``
        and ``abstention_rate`` (``abstained`` over ``completed`` +
        ``failed``). With items marked ``metadata.answerable=false``: the
        ``unanswerable`` and ``answerable`` blocks and the decline
        ``precision`` (abstentions that were on unanswerable items),
        ``recall`` (unanswerable items declined, over all of them) and
        ``f1``. With ``answer_match`` reports: per metric, ``coverage``
        (answerable items not declined), ``accuracy`` (over every scored
        answerable item, a decline or a failed answer scoring 0),
        ``selective_accuracy`` (over the ones not declined) and, with
        unanswerable items, ``overall_accuracy`` (a correct answer or a
        correct decline, over both).
        """
        if not results:
            return {}

        def _rate(group: list[EvaluationResult]) -> dict[str, Any]:
            failed = sum(1 for r in group if r.error)
            abstained = sum(1 for r in group if r.abstained and not r.error)
            completed = len(group) - failed
            return {
                "completed": completed,
                "abstained": abstained,
                "answered": completed - abstained,
                "failed": failed,
                "abstention_rate": abstained / len(group),
            }

        by_strategy: dict[str, list[EvaluationResult]] = defaultdict(list)
        for r in results:
            if r.search_strategy:
                by_strategy[r.search_strategy].append(r)
        stats: dict[str, Any] = {
            **_rate(results),
            "per_strategy": {k: _rate(v) for k, v in sorted(by_strategy.items())},
        }
        # Abstentions are the fixed no-context reply and, under
        # search.abstention.mode: mark, answers starting with the decline
        # token; a model that declines in its own words without the token is
        # not detected, so with mode off recall is a lower bound.
        unanswerable = [r for r in results if cls._is_unanswerable(r)]
        answerable = [r for r in results if not cls._is_unanswerable(r)]
        if unanswerable:
            stats["unanswerable"] = _rate(unanswerable)
            if answerable:
                stats["answerable"] = _rate(answerable)
            declined = stats["abstained"]
            correct = stats["unanswerable"]["abstained"]
            precision = correct / declined if declined else None
            recall = correct / len(unanswerable)
            stats["precision"] = precision
            stats["recall"] = recall
            stats["f1"] = (
                2 * precision * recall / (precision + recall)
                if precision and recall
                else 0.0
            )
        if answer_match := cls._selective_answer_match(
            answerable, unanswerable, reports or []
        ):
            stats["answer_match"] = answer_match
        return stats

    @staticmethod
    def _selective_answer_match(
        answerable: list[EvaluationResult],
        unanswerable: list[EvaluationResult],
        reports: list[EvaluationReport],
    ) -> dict[str, dict[str, float | None]]:
        """Coverage and accuracy of each answer_match metric together, so
        declining (or failing) more cannot look like answering better. A
        failed answerable item with a reference answer scores 0 (it has no
        report)."""
        scores: dict[str, dict[str, float]] = defaultdict(dict)
        for report in reports:
            if report.evaluator_type is not EvaluatorType.ANSWER_MATCH:
                continue
            for metric in report.metrics:
                scores[metric.name][report.query_id] = metric.value
        if not scores:
            return {}
        abstained = {r.query_id for r in answerable if r.abstained and not r.error}
        failed = {
            r.query_id
            for r in answerable
            if r.error and AnswerMatchEvaluator._references(r.ground_truth, r.metadata)
        }
        declined_unanswerable = sum(
            1 for r in unanswerable if r.abstained and not r.error
        )
        block: dict[str, dict[str, float | None]] = {}
        for name, values in sorted(scores.items()):
            scored = [
                q
                for q in (r.query_id for r in answerable)
                if q in values or q in failed
            ]
            if not scored:
                continue
            kept = [q for q in scored if q not in abstained]
            total = sum(values.get(q, 0.0) for q in scored)
            entry: dict[str, float | None] = {
                "coverage": len(kept) / len(scored),
                "accuracy": total / len(scored),
                "selective_accuracy": (
                    sum(values.get(q, 0.0) for q in kept) / len(kept) if kept else None
                ),
            }
            if unanswerable:
                entry["overall_accuracy"] = (total + declined_unanswerable) / (
                    len(scored) + len(unanswerable)
                )
            block[name] = entry
        return block

    @staticmethod
    def _calculate_metric_statistics(
        reports: list[EvaluationReport],
    ) -> dict[str, dict[str, float]]:
        metric_values: dict[str, list[float]] = defaultdict(list)
        for report in reports:
            for metric in report.metrics:
                metric_values[metric.name].append(metric.value)

        statistics_dict: dict[str, dict[str, float]] = {}
        for name, values in metric_values.items():
            if not values:
                continue
            statistics_dict[name] = EvaluationManager._value_statistics(values)
        return statistics_dict

    @staticmethod
    def _value_statistics(values: list[float]) -> dict[str, float]:
        return {
            "mean": statistics.mean(values),
            "median": statistics.median(values),
            "stdev": statistics.stdev(values) if len(values) > 1 else 0.0,
            "min": min(values),
            "max": max(values),
            "count": len(values),
        }

    def save_results(
        self,
        results: list[EvaluationResult],
        reports: list[EvaluationReport],
        summary: EvaluationSummary,
        outputs_dir: str | Path,
        *,
        label: str | None = None,
    ) -> Path:
        """Write the run's results, reports and summary files; returns the
        results file's path (written with ``evaluation.save_detailed_results``).
        ``label`` names the files instead of the run's strategy (a
        ``run-eval --arm`` run, ``<strategy>@<arm>``)."""
        if isinstance(outputs_dir, str):
            outputs_dir = Path(outputs_dir)
        outputs_dir.mkdir(parents=True, exist_ok=True)
        # A random suffix keeps runs started in the same second (parallel
        # strategies, CI matrices) from overwriting each other's files.
        timestamp = f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:8]}"
        # Name files after the strategy when every query asked for (else
        # used) the same one, so runs of different strategies are
        # distinguishable on disk; an ``auto`` run stays ``auto_*`` whatever
        # it routed to.
        strategies = {
            str(getattr(strategy, "value", strategy))
            for r in results
            if (strategy := r.metadata.get("search_strategy") or r.search_strategy)
        }
        if label is not None:
            stem = f"{label}_{timestamp}"
        else:
            stem = (
                f"{strategies.pop()}_{timestamp}" if len(strategies) == 1 else timestamp
            )

        if self.config.evaluation.save_detailed_results:
            self._save_json(
                outputs_dir / f"evaluation_results_{stem}.json",
                [r.model_dump() for r in results],
            )
            self._save_json(
                outputs_dir / f"evaluation_reports_{stem}.json",
                [r.model_dump() for r in reports],
            )

        self._save_json(
            outputs_dir / f"evaluation_summary_{stem}.json", summary.model_dump()
        )
        logger.info("Evaluation results saved to '%s'", outputs_dir)
        return outputs_dir / f"evaluation_results_{stem}.json"

    @staticmethod
    def _save_json(path: Path, data: Any) -> None:
        # Atomic: a run stopped mid-write leaves no truncated result file
        # for --from-results to refuse.
        atomic_write_text(
            path, json.dumps(data, ensure_ascii=False, indent=2, default=str)
        )
