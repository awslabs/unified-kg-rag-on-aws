# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""The one record of a query's end, however it ended.

``GraphRAGChain`` hands every query's end to a :class:`QueryRecorder`: its
metrics (an answer's only), the outcome every surface reports (stamped on
the result or on the error raised) and its audit record (``query_audit``).
A :class:`QueryRun` holds what the record needs as the query goes (its id,
start, trace ids, usage meter and build record), so each way a query ends
is one call: :meth:`QueryRun.failed`, :meth:`QueryRun.stopped` or
:meth:`QueryRun.answered`.
"""

from __future__ import annotations

import contextlib
import logging
import time
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from unified_kg_rag.application.retrieval import query_audit
from unified_kg_rag.domain.models import QueryLimits, RerankStatus, SearchStrategy
from unified_kg_rag.domain.models.audit import OUTCOME_KEY
from unified_kg_rag.domain.pricing import snapshot_cost_usd
from unified_kg_rag.domain.retrieval.abstention import (
    ABSTENTION_REASON_KEY,
    REASON_QUERY_LIMIT,
)
from unified_kg_rag.domain.retrieval.degradation import DegradationReport
from unified_kg_rag.domain.retrieval.store_names import resolve_namespace
from unified_kg_rag.shared import get_logger, observability
from unified_kg_rag.shared.exceptions import (
    ERROR_CLASS_KEY,
    ErrorClass,
    classify,
    error_class_of,
    tag_query_failure,
    tag_query_outcome,
)
from unified_kg_rag.shared.genai import GEN_AI_CONVERSATION_ID
from unified_kg_rag.shared.logging import log_failure
from unified_kg_rag.shared.metrics import (
    QUERY_ABSTAINED_METRIC,
    QUERY_COST_METRIC,
    QUERY_DEGRADED_METRIC,
    QUERY_FAILED_METRIC,
    QUERY_INPUT_TOKENS_METRIC,
    QUERY_LATENCY_METRIC,
    QUERY_LIMITED_METRIC,
    QUERY_METRICS_NAMESPACE,
    QUERY_OUTPUT_TOKENS_METRIC,
    QUERY_THROTTLED_METRIC,
)
from unified_kg_rag.shared.usage import UsageMeter

if TYPE_CHECKING:
    from unified_kg_rag.adapters.providers import Providers
    from unified_kg_rag.application.retrieval.rag_chain import (
        RAGInput,
        RAGOutput,
        SearchOutput,
    )
    from unified_kg_rag.domain.models import Config

logger = get_logger(__name__)

# The metadata key of auto's routing record: which strategy it chose and why.
ROUTING_KEY = "routing"


def unspent() -> dict[str, Any]:
    """The usage snapshot of a query that sent no model call (refused or
    ended before it ran): every count 0, so its USD is 0.0, as a query that
    ran and called nothing records, not ``null`` (a model without a price)."""
    return UsageMeter().snapshot()


def query_limits(config: Config, rag_input: RAGInput) -> QueryLimits:
    """What ``rag_input`` may spend: the config's limits
    (``SearchConfig.query_limits``), lowered by its own."""
    return config.search.query_limits().lowered_by(rag_input.limits)


def strategy_dimension(value: Any, default: str = "auto") -> str:
    """The ``Strategy`` value of a query's metrics: ``value``'s
    ``SearchStrategy`` (``default`` when it names none), or ``invalid`` for
    a value that is no strategy (a refused input's), so a caller's string
    never opens a new billed series."""
    if value is None or value == "":
        return default
    try:
        return SearchStrategy(getattr(value, "value", value)).value
    except (TypeError, ValueError):
        return "invalid"


def query_limited(metadata: Mapping[str, Any], error_class: object) -> bool:
    """Whether the query's limits (``spend_settings``) cut it short, as
    its span's ``kg_rag.query_limited`` and its ``query_limited`` metric
    say: a call they refused (error class ``limit_exceeded``), an
    abstention for them, a step they left out or cut (abstention or
    degraded reason ``query_limit``), or the strategies auto did not
    route to for them (``routing.over_limits``)."""
    routing = metadata.get(ROUTING_KEY)
    return (
        error_class == ErrorClass.LIMIT_EXCEEDED
        or metadata.get(ABSTENTION_REASON_KEY) == REASON_QUERY_LIMIT
        or (isinstance(routing, Mapping) and bool(routing.get("over_limits")))
        or any(
            entry.reason.startswith(REASON_QUERY_LIMIT)
            for entry in DegradationReport.of(metadata).degraded
        )
    )


def query_degraded(metadata: Mapping[str, Any]) -> bool:
    """Whether the query was answered without a step, as its span's
    ``kg_rag.degraded``, its audit record's ``degraded`` and its
    ``query_degraded`` metric say: a step its degradation report names, or
    the reranker, whose call failed (its own report, ``metadata["rerank"]``:
    the answer read the fused order). A reranker that is off or could not be
    built (the local preset's, on an install without its extra) made no call
    and is no failed step."""
    rerank = metadata.get("rerank")
    return bool(DegradationReport.of(metadata).degraded) or (
        isinstance(rerank, Mapping) and rerank.get("status") == RerankStatus.FAILED
    )


def outcome_attributes(output: RAGOutput | SearchOutput) -> dict[str, Any]:
    """The query span's attributes of how ``output`` ended."""
    # Lazy: rag_chain imports this module.
    from unified_kg_rag.application.retrieval.rag_chain import RAGOutput

    metadata = output.metadata
    attributes: dict[str, Any] = {
        "kg_rag.error": bool(metadata.get("error")),
        "kg_rag.abstained": bool(metadata.get("abstained")),
        "kg_rag.blocked": bool(metadata.get("blocked")),
        # A partial answer and an absorbed error's class, for trace lists
        # to filter on (the strategy span names the step).
        "kg_rag.degraded": query_degraded(metadata),
        "kg_rag.error_class": metadata.get(ERROR_CLASS_KEY),
        # Cut short by its limits (the query_limited metric).
        "kg_rag.query_limited": query_limited(metadata, metadata.get(ERROR_CLASS_KEY)),
    }
    if (cost := metadata.get("cost_usd")) is not None:
        attributes["kg_rag.cost_usd"] = cost
    if isinstance(output, RAGOutput):
        attributes["kg_rag.strategy"] = output.search_results.search_strategy
        attributes["kg_rag.sources"] = len(output.sources)
        # The ids of the sections the answer cites (bounded, as the
        # audit record's).
        evidence = query_audit.evidence_of(output)
        if evidence is not None:
            attributes["kg_rag.cited_source_ids"] = evidence.cited_source_ids
    return attributes


@dataclass(frozen=True)
class _QueryFacts:
    """What a query's end says of it (``QueryRecorder._facts``)."""

    fields: Mapping[str, Any]
    metadata: Mapping[str, Any]
    error_class: ErrorClass | None
    # The strategy that ran (a SearchStrategy value); None for a blocked
    # query, a failure, or one that stopped before its route.
    ran: str | None
    namespace: str | None


class QueryRecorder:
    """Records each query's end through one path: its metrics (through the
    providers' metrics sink), its outcome and its audit record."""

    def __init__(self, config: Config, providers: Providers) -> None:
        self.config = config
        self.providers = providers

    def start(
        self, query: RAGInput | dict[str, Any], *, search: bool, query_id: str
    ) -> QueryRun:
        """The record of a query that starts now."""
        return QueryRun(self, query, search=search, query_id=query_id)

    def spend_settings(self, query: RAGInput | dict[str, Any]) -> dict[str, Any]:
        """What a query was let spend, as its span's attributes and its
        metrics record's properties name it: its answer's ``effort`` and
        its model-call and input-token limits in force (``query_limits``:
        the config's, lowered by its own), each when set (its deadline
        names itself when it passes: ``error_class`` timeout); of an input
        the admission refused, its ``effort`` alone."""
        # Lazy: rag_chain imports this module.
        from unified_kg_rag.application.retrieval.rag_chain import RAGInput

        if not isinstance(query, RAGInput):
            effort = query.get("effort") if isinstance(query, dict) else None
            return {"effort": effort} if isinstance(effort, str) else {}
        settings: dict[str, Any] = (
            {} if query.effort is None else {"effort": query.effort}
        )
        limits = query_limits(self.config, query)
        for name in ("max_model_calls", "max_input_tokens"):
            value = getattr(limits, name)
            if value is not None:
                settings[f"limits.{name}"] = value
        return settings

    def span_attributes(
        self, rag_input: RAGInput, search: bool, query_id: str
    ) -> dict[str, Any]:
        """Query-span attributes: the query's id (its log lines', metrics'
        and audit record's) and the request's settings. The query text is
        recorded once screened, never before."""
        return {
            "kg_rag.query_id": query_id,
            GEN_AI_CONVERSATION_ID: rag_input.conversation_id,
            "kg_rag.mode": "search" if search else "rag",
            "kg_rag.requested_strategy": rag_input.search_strategy,
            "kg_rag.top_k": rag_input.top_k,
            "kg_rag.use_memory": rag_input.use_memory,
            **{
                f"kg_rag.{key}": value
                for key, value in self.spend_settings(rag_input).items()
            },
        }

    def record(
        self,
        started: float,
        query: RAGInput | dict[str, Any],
        *,
        search: bool,
        query_id: str,
        trace_ids: tuple[str, str] | None = None,
        result: RAGOutput | SearchOutput | None = None,
        error: BaseException | None = None,
        usage: Mapping[str, Any] | None = None,
        ran: Any = None,
        stopped: bool = False,
        build: Mapping[str, Any] | None = None,
    ) -> None:
        """The one record of a query's end, however it ended: its metrics
        (``record_metrics``; an answer's only) and its audit record
        (``query_audit``; an answer's and a search's). ``query``: the
        admitted input, or the one the admission refused; ``ran``: the
        strategy that ran when no ``result`` names it (a stream stopped
        early: ``stopped``); ``trace_ids``: the query span's, else the
        active span's; ``build``: the build record its admission read."""
        facts = self._facts(query, result=result, error=error, ran=ran)
        if not search:
            self.record_metrics(started, query, facts, usage=usage)
        # The one outcome every surface reports, its audit record's too:
        # stamped on the result (metadata["outcome"]) or the error raised.
        outcome = query_audit.outcome_of(
            facts.error_class,
            raised=error is not None,
            stopped=stopped,
            blocked=bool(facts.metadata.get("blocked")),
            abstained=bool(facts.metadata.get("abstained")),
        )
        if result is not None:
            result.metadata[OUTCOME_KEY] = outcome.value
        if error is not None:
            tag_query_outcome(error, outcome.value)
        if not query_audit.audit_enabled():
            return
        try:
            ids = trace_ids or observability.current_trace_ids()
            query_audit.emit(
                query_audit.query_record(
                    self.config,
                    query_id=query_id,
                    trace_id=ids[0] if ids else None,
                    started=started,
                    mode="search" if search else "rag",
                    fields=facts.fields,
                    namespace=facts.namespace,
                    strategy=facts.ran,
                    outcome=outcome,
                    error_class=facts.error_class,
                    degraded=query_degraded(facts.metadata),
                    query_limited=query_limited(facts.metadata, facts.error_class),
                    build=build,
                    output=result,
                    usage=usage,
                )
            )
        except Exception as e:  # noqa: BLE001 - the record never fails a query
            log_failure(
                logger, logging.WARNING, "Query audit record failed: %s", error=e
            )

    def _facts(
        self,
        query: RAGInput | dict[str, Any],
        *,
        result: RAGOutput | SearchOutput | None,
        error: BaseException | None,
        ran: Any,
    ) -> _QueryFacts:
        """What a query's metrics and audit record say of it: its input's
        fields, its output's metadata, its failure's class, the strategy
        that ran (none for a blocked query or a failure) and its namespace,
        resolved as the admission resolves it (a refused input's too)."""
        metadata: Mapping[str, Any] = {}
        if result is not None:
            metadata = result.metadata
            # A blocked query ran no strategy (its output's is "blocked").
            ran = (
                None
                if metadata.get("blocked")
                else result.search_results.search_strategy
            )
        error_class: ErrorClass | None = None
        if error is not None:
            error_class = classify(error)
        elif metadata.get("error"):
            error_class = error_class_of(metadata.get(ERROR_CLASS_KEY))
        # Any input, a refused one too: never an error here in its place.
        fields = query if isinstance(query, dict) else getattr(query, "__dict__", {})
        namespace = fields.get("namespace")
        with contextlib.suppress(Exception):
            namespace = resolve_namespace(self.config, namespace)
        strategy = None
        if ran is not None and error_class is None:
            strategy = strategy_dimension(ran, "") or None
        return _QueryFacts(
            fields=fields,
            metadata=metadata,
            error_class=error_class,
            ran=strategy,
            namespace=None if namespace is None else str(namespace),
        )

    def record_metrics(
        self,
        started: float,
        query: RAGInput | dict[str, Any],
        facts: _QueryFacts,
        *,
        usage: Mapping[str, Any] | None = None,
    ) -> None:
        """Publish an answered query's latency and outcome through the
        providers' metrics sink (``Providers.metrics_sink``: ``--metrics-sink
        cloudwatch``, or a host's), per strategy that ran (the requested one
        when none did): ``query_failed`` (raised, its admission included, or
        the error answer of ``processing.ignore_errors``; not a caller's
        error, ``ErrorClass.is_caller_error``, whose class the
        ``error_class`` property names as any failure's), ``query_degraded``
        (answered without a step: ``query_degraded()``) and
        ``query_abstained``, 0 or 1 each, and
        ``query_throttled_requests`` (the requests Bedrock throttled, when
        the usage is known). Answers only, so a retrieval-only search does
        not lower the answer latency. The ``Strategy`` dimension is a
        ``SearchStrategy`` value, or ``invalid`` for a refused input that
        names none (one series, not one per string)."""
        metadata, error_class = facts.metadata, facts.error_class
        strategy = facts.ran or strategy_dimension(facts.fields.get("search_strategy"))
        namespace = facts.namespace
        metrics = {
            QUERY_LATENCY_METRIC: (time.monotonic() - started) * 1000,
            QUERY_FAILED_METRIC: float(
                error_class is not None and not error_class.is_caller_error
            ),
            QUERY_DEGRADED_METRIC: float(query_degraded(metadata)),
            QUERY_ABSTAINED_METRIC: float(bool(metadata.get("abstained"))),
            QUERY_LIMITED_METRIC: float(query_limited(metadata, error_class)),
        }
        if usage is not None:
            metrics[QUERY_THROTTLED_METRIC] = float(
                usage.get("throttled_requests") or 0
            )
            # What it spent, a failed or stopped query's up to its end too:
            # an answer's USD as its metadata states it, else priced here.
            metrics[QUERY_INPUT_TOKENS_METRIC] = float(usage.get("input_tokens") or 0)
            metrics[QUERY_OUTPUT_TOKENS_METRIC] = float(usage.get("output_tokens") or 0)
            cost = (
                metadata["cost_usd"]
                if "cost_usd" in metadata
                else snapshot_cost_usd(usage, self.config.models.prices)[0]
            )
            if cost is not None:
                metrics[QUERY_COST_METRIC] = cost
        # Log properties, not dimensions (QUERY_METRICS_DIMENSION_KEYS): the
        # namespace by the key the ingestion records use.
        properties = {"Strategy": strategy}
        if namespace:
            properties["namespace"] = str(namespace)
        if error_class is not None:
            properties["error_class"] = error_class.value
        # What it was let spend, to attribute cost and limit hits by.
        properties.update(
            {key: str(value) for key, value in self.spend_settings(query).items()}
        )
        try:
            self.providers.metrics_sink.emit(
                QUERY_METRICS_NAMESPACE, metrics, properties
            )
        except Exception as e:  # noqa: BLE001 - metrics never fail a query
            log_failure(
                logger, logging.WARNING, "Query metrics emission failed: %s", error=e
            )


@dataclass
class QueryRun:
    """One query's record as it runs: what its end's record needs, filled in
    as the query learns it, and one call per way it ends."""

    recorder: QueryRecorder
    # The admitted input once admitted, else what the caller passed.
    query: RAGInput | dict[str, Any]
    search: bool
    query_id: str
    started: float = field(default_factory=time.monotonic)
    trace_ids: tuple[str, str] | None = None
    meter: UsageMeter | None = None
    build: Mapping[str, Any] | None = None

    def usage(self) -> dict[str, Any] | None:
        """Its usage so far (``None`` before its usage scope opened)."""
        return self.meter.snapshot() if self.meter is not None else None

    def _record(self, **kwargs: Any) -> None:
        self.recorder.record(
            self.started,
            self.query,
            search=self.search,
            query_id=self.query_id,
            trace_ids=self.trace_ids,
            build=self.build,
            **kwargs,
        )

    def failed(
        self, error: BaseException, *, usage: Mapping[str, Any] | None = None
    ) -> None:
        """It raised ``error`` (tagged with its query and trace ids);
        ``usage``: what it spent, when not its meter's."""
        tag_query_failure(
            error, self.query_id, self.trace_ids[0] if self.trace_ids else None
        )
        self._record(error=error, usage=self.usage() if usage is None else usage)

    def stopped(self, ran: Any, *, usage: Mapping[str, Any] | None = None) -> None:
        """Its reader stopped, or its caller cancelled it before its
        deadline (ADR 0007: no failure); ``ran``: the strategy it ran."""
        self._record(
            usage=self.usage() if usage is None else usage, ran=ran, stopped=True
        )

    def answered(self, result: RAGOutput | SearchOutput) -> None:
        """It returned ``result`` (an answer, a decline, a block or the
        error answer of ``processing.ignore_errors``)."""
        self._record(result=result, usage=result.metadata.get("usage"))
