# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""The Ask page's server side: one ``GraphRAGChain`` per loaded config, a
question answered as a stream of events, and its record for the dashboard.

Events (``kind`` plus fields): ``start`` (the query id, the trace id when
tracing is on), ``chunk`` (answer text as the answer model streams it, the
``AnswerChunk`` events of ``GraphRAGChain.aquery_events``, with the
citation markers it completes, read by ``CitationMarkerScanner`` so a marker
split across chunks counts once it closes; none for a strategy whose
citations are off),
then ``result`` (the answer, its citations and ``cites``, whether its
strategy cites at all (``search.citations``), its sources with their
provenance and context markers, then the model-written sections it may cite,
the steps it was given without (``degraded``: a partial answer), how
``auto`` routed, rerank status, usage, cost and latency) or ``error``.
``result`` and ``error`` carry the ``query_id`` and ``trace_id`` too; an
error's text, a raised or an absorbed one's, is shown by the console's one
rule (``shown_error_text``, the ``operator`` audience), a masked failure
named by its type as the CLIs name it (``operator_error_text``).

A follow-up carries the conversation itself (``RAGInput.history``): the
page keeps its turns, so a chain rebuilt after a settings save or an
ingestion, or a config without conversation memory, still continues it.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import os
import time
from collections.abc import AsyncIterator, Callable
from typing import Any, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    field_validator,
    model_validator,
)
from structlog.contextvars import bound_contextvars

from unified_kg_rag.adapters.retrieval.strategy_registry import (
    strategy_methodology,
    wrapper_bases,
)
from unified_kg_rag.application.cli.console.store import ConsoleStore
from unified_kg_rag.application.cli.trusted_identity import caller_user_id
from unified_kg_rag.application.presentation.answer_view import (
    AnswerView,
    QueryOutcome,
    SourceView,
)
from unified_kg_rag.application.retrieval.citations import citations_enabled
from unified_kg_rag.application.retrieval.query_audit import outcome_of
from unified_kg_rag.application.retrieval.rag_chain import (
    AnswerChunk,
    ConversationTurn,
    GraphRAGChain,
    QueryResult,
    QueryRouted,
    RAGInput,
    RAGOutput,
    new_query_id,
    stopped_strategy,
)
from unified_kg_rag.domain.ingestion.methodologies import namespace_holdings
from unified_kg_rag.domain.ingestion.rebuild_due import rebuild_reasons
from unified_kg_rag.domain.models import (
    Config,
    SearchStrategy,
    SearchType,
    SectionType,
    validate_safe_name,
)
from unified_kg_rag.domain.models.audit import OUTCOME_KEY
from unified_kg_rag.domain.models.namespace import migrate_namespace_field
from unified_kg_rag.domain.models.retrieval import MAX_SERVED_TOP_K
from unified_kg_rag.domain.pricing import snapshot_cost_usd
from unified_kg_rag.domain.prompts.retrieval import routing_guide
from unified_kg_rag.domain.retrieval.citations import CitationMarkerScanner
from unified_kg_rag.domain.retrieval.filters import filter_pairs
from unified_kg_rag.domain.retrieval.store_names import resolve_namespace
from unified_kg_rag.shared import get_logger, observability
from unified_kg_rag.shared.exceptions import (
    INTERNAL_ERROR_MESSAGE,
    ErrorClass,
    IndexNotFoundError,
    MethodologyNotIndexedError,
    classify,
    error_class_of,
    operator_error_text,
    query_failure_ids,
    query_outcome,
    shown_error_text,
    shows_error_text,
)
from unified_kg_rag.shared.logging import log_error, log_failure
from unified_kg_rag.shared.query_stop import (
    QueryStop,
    query_stop_scope,
    stop_as_reader,
    wait_ended,
)
from unified_kg_rag.shared.usage import usage_scope

logger = get_logger(__name__)

# Builds the chain the Ask page answers with (a test injects a fake).
ChainFactory = Callable[[Config], GraphRAGChain]

EXCERPT_CHARACTERS = 600
# A graph query result is its table: shown whole up to this.
TABLE_CHARACTERS = 6000
MAX_QUESTION_CHARACTERS = 4000
# The Ask page's filter box, one key: value pair per line: room for a few
# hundred pairs (a filter is a key and a short value).
MAX_FILTER_TEXT_CHARACTERS = 20000
# A follow-up's history as the page sends it; the chain bounds it further
# (memory.max_messages_per_conversation, memory.max_history_tokens).
MAX_HISTORY_TURNS = 100
MAX_TURN_CHARACTERS = 100_000
# How long a console that stops waits for the questions cut short (by their
# readers, or by its stop) to end and be recorded: twice what a record may
# wait for another console's write (store._LOCK_TIMEOUT_SECONDS).
STOPPED_QUESTIONS_SECONDS = 10.0


class AskTurn(BaseModel):
    """One earlier message of the page's conversation."""

    model_config = ConfigDict(extra="forbid")

    role: Literal["user", "assistant"]
    content: str = Field(max_length=MAX_TURN_CHARACTERS)


class AskRequest(BaseModel):
    """One question from the Ask page (an unknown key is refused)."""

    model_config = ConfigDict(extra="forbid")

    query: str = Field(min_length=1, max_length=MAX_QUESTION_CHARACTERS)
    search_strategy: SearchStrategy = SearchStrategy.AUTO
    # None: the config's search.search_type, as RAGInput reads it.
    search_type: SearchType | None = None
    top_k: int = Field(default=10, ge=1, le=MAX_SERVED_TOP_K)
    history: list[AskTurn] | None = Field(default=None, max_length=MAX_HISTORY_TURNS)
    filters: dict[str, Any] | None = None
    # The page's filter box as typed: one ``key: value`` per line, read as
    # ``run-rag --filters`` reads its pairs (:meth:`query_filters`).
    filter_text: str | None = Field(default=None, max_length=MAX_FILTER_TEXT_CHARACTERS)
    namespace: str | None = Field(default=None, max_length=128)

    @model_validator(mode="before")
    @classmethod
    def _deprecated_suffix(cls, data: Any) -> Any:
        return migrate_namespace_field(data, "suffix")

    @field_validator("namespace")
    @classmethod
    def _safe_namespace(cls, value: str | None) -> str | None:
        # A namespace names store indexes and cache paths.
        return None if value is None else validate_safe_name(value, "namespace")

    @model_validator(mode="after")
    def _one_filter_form(self) -> AskRequest:
        if self.filters is not None and self.filter_text is not None:
            raise ValueError("give filter_text or filters, not both")
        return self

    def query_filters(self) -> dict[str, Any] | None:
        """The question's filters: ``filters``, else the ``filter_text``
        lines (blank ones skipped) as ``key:value`` pairs, each value a
        string the query types by its field (``filter_pairs``, the parser of
        ``run-rag --filters``); ``None`` without any.

        Raises:
            InvalidFilterError: A line is not ``key: value``, or a key is
                given twice.
        """
        if self.filter_text is None:
            return self.filters
        lines = [line for line in self.filter_text.splitlines() if line.strip()]
        return filter_pairs(lines) or None


def trace_url(trace_id: str | None, template: str | None, config: Config) -> str | None:
    """Where the query's trace opens: ``template`` with ``{trace_id}``, else
    Langfuse's trace page when the Langfuse backend is on."""
    if not trace_id:
        return None
    if template:
        return template.replace("{trace_id}", trace_id)
    if (
        config.observability.enabled
        and config.observability.backend.value == "langfuse"
    ):
        host = os.environ.get("LANGFUSE_HOST") or os.environ.get("LANGFUSE_BASE_URL")
        if host:
            return f"{host.rstrip('/')}/trace/{trace_id}"
    return None


def source_view(view: SourceView) -> dict[str, Any]:
    """One source as the Ask page shows it (its :class:`SourceView` with
    the excerpt cut and the graph ids it links to)."""
    metadata = view.metadata
    shown: dict[str, Any] = {
        "rank": view.rank,
        "kind": view.kind,
        "id": view.id,
        "score": view.score,
        "excerpt": view.text[
            : (
                TABLE_CHARACTERS
                if view.kind == SectionType.QUERY_RESULT
                else EXCERPT_CHARACTERS
            )
        ],
        "truncated": view.truncated,
        "document_ids": view.document_ids,
        "file_name": view.file_name,
        "chunk_id": view.chunk_id,
        "text_unit_ids": view.text_unit_ids,
        "source_kinds": view.source_kinds,
        "iri": view.iri,
        "provenance": view.provenance,
        "title": view.title or view.id,
        "marker": view.marker,
        # Model-written (a key point, an intermediate answer), and the files
        # its citation names.
        "synthesized": view.synthesized,
        "documents": view.documents,
        # Whether its text units are passages that state it (its trail
        # lists them: ``link_sources``).
        "stated_by_passages": SectionType.of(view.kind).stated_by_passages,
    }
    if view.kind == SectionType.ENTITY:
        shown.update(entity_type=view.type, node_ids=[view.id])
    elif view.kind == SectionType.RELATIONSHIP:
        shown.update(
            relation=view.type,
            node_ids=[e.id for e in view.entities],
            edge_id=view.id,
        )
    elif view.kind == SectionType.QUERY_RESULT:
        # The structured strategy's graph query: what it computed, how many
        # rows, whether the table is whole, and the entities it returned.
        rows = metadata.get("row_count")
        shown.update(
            operation=metadata.get("operation"),
            row_count=rows if isinstance(rows, int) else None,
            exact=metadata.get("exact") is not False,
            backend=metadata.get("backend"),
            node_ids=[e.id for e in view.entities],
        )
    elif view.kind == SectionType.COMMUNITY:
        shown.update(community_id=metadata.get("community_id"))
    return shown


def link_sources(sources: list[dict[str, Any]]) -> None:
    """Join the graph sources to the passages of the same answer: each
    source its passages state (``SectionType.stated_by_passages``: an
    entity, relationship, claim or graph query result) lists the ranks of
    the text sources it cites (``supported_by``) and how many cited
    passages the answer did not read (``unread_passages``)."""
    by_unit = {
        s["id"]: s["rank"] for s in sources if s["kind"] == SectionType.TEXT and s["id"]
    }
    for source in sources:
        units = source.get("text_unit_ids") or []
        if SectionType.of(source["kind"]).stated_by_passages and units:
            source["supported_by"] = [by_unit[u] for u in units if u in by_unit]
            source["unread_passages"] = sum(1 for u in units if u not in by_unit)


class AskService:
    """The chain of the current config and the questions asked through it."""

    def __init__(
        self,
        load_config: Callable[[], Config],
        store: ConsoleStore,
        *,
        trace_url_template: str | None = None,
        chain_factory: ChainFactory | None = None,
    ) -> None:
        self.load_config = load_config
        self.store = store
        self.trace_url_template = trace_url_template
        self._chain_factory = chain_factory or (
            lambda config: GraphRAGChain(config=config)
        )
        self._chain: GraphRAGChain | None = None
        self._config: Config | None = None
        self._lock = asyncio.Lock()
        # Moved on by each reset: a chain whose build began before one was
        # built from the config the reset replaced, and is not kept.
        self._generation = 0
        # Chains a reset replaced, closed once their questions finish, and
        # the questions each chain is answering (by id()).
        self._retired: list[GraphRAGChain] = []
        self._in_flight: dict[int, int] = {}
        self._closing: set[asyncio.Task[None]] = set()
        # The tasks of the questions not recorded yet: one whose reader left
        # outlives its stream until it is.
        self._asking: set[asyncio.Task[None]] = set()

    async def chain(self) -> tuple[GraphRAGChain, Config]:
        async with self._lock:
            while self._chain is None:
                generation = self._generation
                config = self.load_config()
                # Built off the loop: it builds the model and store clients.
                built = await asyncio.to_thread(self._chain_factory, config)
                if generation != self._generation:
                    # Reset while it was built: from a replaced config.
                    self._retired.append(built)
                    self._close_idle()
                    continue
                self._chain, self._config = built, config
            assert self._config is not None
            return self._chain, self._config

    async def tracing_off(self) -> None:
        """Take down the tracer a chain installed: a chain of a config with
        tracing off leaves it as it is. A build from the replaced config ends
        first, or it would install the tracer again; the last export waits
        for the collector, so it runs off the loop."""
        async with self._lock:
            pass
        await asyncio.to_thread(observability.uninstall)

    def reset(self) -> None:
        """Build the chain again at the next question (the config was
        saved, or an ingestion changed the index); the replaced chain is
        closed once the questions it is answering finish."""
        self._generation += 1
        if self._chain is not None:
            self._retired.append(self._chain)
            self._close_idle()
        self._chain = None
        self._config = None

    @contextlib.asynccontextmanager
    async def _using(self) -> AsyncIterator[tuple[GraphRAGChain, Config]]:
        """The current chain, counted as in use until the block ends."""
        chain, config = await self.chain()
        key = id(chain)
        self._in_flight[key] = self._in_flight.get(key, 0) + 1
        try:
            yield chain, config
        finally:
            self._in_flight[key] -= 1
            if not self._in_flight[key]:
                del self._in_flight[key]
            self._close_idle()

    def _close_idle(self) -> None:
        """Close the retired chains no question uses any more."""
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return  # closed by close()
        for chain in [c for c in self._retired if id(c) not in self._in_flight]:
            self._retired.remove(chain)
            task = loop.create_task(self._aclose(chain))
            self._closing.add(task)
            task.add_done_callback(self._closing.discard)

    @staticmethod
    async def _aclose(chain: GraphRAGChain) -> None:
        try:
            await chain.aclose()
        except Exception as e:  # noqa: BLE001 - a close must not fail anything
            log_failure(
                logger, logging.WARNING, "Closing a replaced chain failed: %s", error=e
            )

    async def close(self) -> None:
        """Close the chains, once the questions still ending are recorded
        (``STOPPED_QUESTIONS_SECONDS`` at most): the caller closes the store
        after it."""
        if self._asking:
            await asyncio.wait(self._asking, timeout=STOPPED_QUESTIONS_SECONDS)
        chains = [*self._retired, *([self._chain] if self._chain else [])]
        self._retired.clear()
        self._chain = None
        for chain in chains:
            await self._aclose(chain)
        if self._closing:
            await asyncio.gather(*self._closing, return_exceptions=True)

    async def strategies(self, suffix: str | None = None) -> list[dict[str, Any]]:
        """Every strategy, its methodology, whether ``auto`` routes to it,
        whether the namespace holds what it reads and the router's entry for
        it (``routing_guide``)."""
        async with self._using() as (chain, config):
            return await self._strategies(chain, config, suffix)

    async def _strategies(
        self, chain: GraphRAGChain, config: Config, suffix: str | None
    ) -> list[dict[str, Any]]:
        routable = {s.value for s in config.search.auto_routable_strategies}
        bases = wrapper_bases(config)
        views = []
        logged = False
        for strategy in SearchStrategy:
            available, reason = True, None
            try:
                await chain.acheck_methodology(strategy, suffix)
            except Exception as e:  # noqa: BLE001 - shown, not fatal
                # A store error's text by the console's one rule, an
                # unexpected one's never (it may quote a provider's): it
                # is logged, once per request, for the page's "see the log".
                available = False
                reason = operator_error_text(e)
                if not logged and classify(e) is ErrorClass.FAILURE:
                    logged = True
                    log_failure(
                        logger,
                        logging.ERROR,
                        "Console strategy check failed: %s",
                        error=e,
                        traceback=True,
                    )
            methodology = None
            if strategy is not SearchStrategy.AUTO:
                with contextlib.suppress(Exception):
                    found = strategy_methodology(strategy, config)
                    methodology = found.value if found else None
            views.append(
                {
                    "name": strategy.value,
                    "methodology": methodology,
                    "routable": strategy.value in routable,
                    "available": available,
                    "reason": reason,
                    "router_guide": (
                        None
                        if strategy is SearchStrategy.AUTO
                        else routing_guide(strategy, bases=bases)
                    ),
                }
            )
        return views

    async def held_methodologies(
        self, suffix: str | None = None, *, building: Config | None = None
    ) -> dict[str, Any]:
        """What the index namespace of ``suffix`` holds
        (``namespace_holdings``, the chain's rule), read fresh from the build
        record ingestion wrote on it (``GraphRAGChain.aread_build_record``):
        ``recorded`` false when it has none that names its artifacts (never
        built, or built before methodology profiles), and ``held`` then the
        methodologies the config builds, which queries are served by;
        ``indexed`` whether anything was ingested under it at all (a
        question on it fails with ``index_not_found`` otherwise); and why it
        is due for a rebuild under ``building`` (``rebuild``:
        ``rebuild_due.rebuild_reasons``; the config of the methodologies an
        ingestion would build, default the loaded config). A store error
        raises."""
        async with self._using() as (chain, config):
            record = await chain.aread_build_record(suffix)
            namespace = resolve_namespace(config, suffix)
            root_depth_reports = (
                await chain.document_retriever().aholds_root_depth_reports(namespace)
            )
            indexed = True
            try:
                # The check every question makes first.
                await chain.acheck_methodology(SearchStrategy.AUTO, suffix)
            except IndexNotFoundError:
                indexed = False
            except MethodologyNotIndexedError:
                pass  # indexed, without what auto routes to
        holdings = namespace_holdings(record, config)
        return {
            "namespace": namespace,
            "recorded": holdings.source == "build_record",
            "held": [m.value for m in holdings.methodologies],
            "indexed": indexed,
            "rebuild": [
                reason.model_dump(mode="json")
                for reason in rebuild_reasons(
                    record,
                    building or config,
                    root_depth_reports=root_depth_reports,
                )
            ],
        }

    async def ask(self, request: AskRequest) -> AsyncIterator[dict[str, Any]]:
        """Answer ``request`` as events (see the module docstring); the
        question is recorded whatever the outcome."""
        query_id = new_query_id()
        queue: asyncio.Queue[dict[str, Any] | None] = asyncio.Queue()
        started = time.perf_counter()
        record: dict[str, Any] = {
            "id": query_id,
            "created": time.time(),
            "question": request.query,
            "requested_strategy": request.search_strategy.value,
            "suffix": request.namespace,
            # The trusted identity header's (--trusted-identity-header).
            "user_id": caller_user_id(),
            "outcome": "failed",
        }

        # The usage the question spends, whatever its outcome: the chain's
        # query scope counts into it too, so a question cancelled (its page
        # disconnected) or failed records the model calls it made.
        spent: dict[str, Any] = {}
        # The strategy the question was routed to, once it was.
        route: dict[str, SearchStrategy] = {}

        # Set when the page stops reading (Stop, or the page closed) before
        # the question is cancelled: its reader's stop, so its spans, the
        # console's root span included, end with no error status.
        stop = QueryStop()

        async def run() -> None:
            try:
                async with self._using() as (chain, config):
                    spent["config"] = config
                    # The namespace asked, resolved as the chain resolves it.
                    record["suffix"] = resolve_namespace(config, request.namespace)
                    with usage_scope() as meter:
                        spent["meter"] = meter
                        output, trace_id = await self._invoke(
                            chain, config, request, query_id, queue, route
                        )
                record["trace_id"] = trace_id
                result = self._result(
                    output, config, time.perf_counter() - started, request.namespace
                )
                # The ids the page shows to find the answer's log lines
                # and trace.
                result["query_id"] = query_id
                result["trace_id"] = trace_id
                result["trace_url"] = trace_url(
                    record.get("trace_id"), self.trace_url_template, config
                )
                record.update(
                    strategy=result["strategy"],
                    latency_seconds=result["latency_seconds"],
                    # The chain's one outcome, its audit record's.
                    outcome=output.metadata.get(OUTCOME_KEY),
                    abstained=result["abstained"],
                    # Why it declined: a query limit's (query_limit) is the
                    # caller's budget, not the corpus, and the dashboard
                    # counts it apart from the decline rate.
                    abstention_reason=result.get("abstention_reason"),
                    rerank_status=(result.get("rerank") or {}).get("status"),
                    # The steps a partial answer was given without because
                    # they failed, by name (the dashboard counts them).
                    failed_steps=list(
                        dict.fromkeys(
                            d.step
                            for d in QueryOutcome.of_output(output).failed_steps()
                        )
                    ),
                    usage=result.get("usage"),
                    cost_usd=result.get("cost_usd"),
                    error=result.get("error_message"),
                )
                queue.put_nowait({"kind": "result", **result})
            except asyncio.CancelledError:
                # Its reader left (the page closed, or Stop): a stopped
                # query, named by the strategy its audit record names.
                ran = stopped_strategy(request.search_strategy, route.get("strategy"))
                record.update(
                    outcome="stopped",
                    strategy=None if ran is None else ran.value,
                    latency_seconds=time.perf_counter() - started,
                )
                raise
            except Exception as e:  # noqa: BLE001 - reported to the page
                error_class = classify(e)
                kind = _error_kind(e)
                # An unexpected error's text (a provider's) stays in the
                # server log, under the ids the page shows. Logged as MCP
                # logs a tool's error: all but a refusal and the deadline,
                # which the page says in full (log_error: an outage with
                # its text, an unexpected failure by its type and place).
                # Named by its type as the CLIs print it: the same
                # operator reads both (a masked failure's text is generic).
                message = operator_error_text(e)
                if not shows_error_text(error_class, "caller"):
                    log_error(
                        logger,
                        logging.ERROR,
                        "Console question %s failed: %s",
                        query_id,
                        error=e,
                    )
                ids = {**query_failure_ids(e), "query_id": query_id}
                record.update(
                    # The chain's (its audit record's); one it never ran
                    # (the console's own config) by the same rule.
                    outcome=query_outcome(e)
                    or outcome_of(error_class, raised=True).value,
                    error=message,
                    latency_seconds=time.perf_counter() - started,
                    trace_id=ids.get("trace_id") or record.get("trace_id"),
                )
                queue.put_nowait(
                    {
                        "kind": "error",
                        "error_kind": kind,
                        "error_class": kind,
                        "retryable": error_class.retryable,
                        "message": message,
                        # The ids of its log lines and trace.
                        **ids,
                    }
                )
            finally:
                if "usage" not in record and "meter" in spent:
                    usage, cost, _ = _priced_usage(
                        spent["meter"].snapshot(), spent["config"]
                    )
                    record.update(usage=usage, cost_usd=cost)
                try:
                    with contextlib.suppress(Exception):
                        await _record(self.store, record)
                finally:
                    queue.put_nowait(None)

        async def read() -> None:
            with query_stop_scope(stop):
                await run()

        task = asyncio.create_task(read(), name=f"ask-{query_id}")
        self._asking.add(task)
        task.add_done_callback(self._asking.discard)
        try:
            while (event := await queue.get()) is not None:
                yield event
        finally:
            if not task.done():
                # Its reader left (unless a signal stops the server).
                stop_as_reader(stop)
                task.cancel()
                # Cancelled once: a client that leaves cancels this stream at
                # every await (Starlette's anyio scope), and a repeat passed
                # on would cut the question short of its record.
                await wait_ended(task)

    async def _invoke(
        self,
        chain: GraphRAGChain,
        config: Config,
        request: AskRequest,
        query_id: str,
        queue: asyncio.Queue[dict[str, Any] | None],
        route: dict[str, SearchStrategy],
    ) -> tuple[RAGOutput, str | None]:
        """Answer ``request`` under the console's trace span, the start event
        and the answer's chunks put on ``queue``, the strategy it is routed
        to in ``route``; the output and trace id."""
        with (
            observability.span(
                "kg_rag.console.ask",
                {
                    "kg_rag.search_strategy": request.search_strategy.value,
                    "kg_rag.query_id": query_id,
                    "kg_rag.namespace": resolve_namespace(config, request.namespace),
                },
            ),
            # The chain's log lines and its result's metadata carry the id
            # the page and the history show (it reuses a bound one).
            bound_contextvars(query_id=query_id),
        ):
            ids = observability.current_trace_ids()
            trace_id = ids[0] if ids else None
            queue.put_nowait(
                {
                    "kind": "start",
                    "query_id": query_id,
                    "trace_id": trace_id,
                    "trace_url": trace_url(trace_id, self.trace_url_template, config),
                }
            )
            scanner = CitationMarkerScanner()
            # An auto query's route is known only with its result.
            scans = citations_enabled(config, request.search_strategy)
            output: RAGOutput | None = None
            async for event in chain.aquery_events(
                # An argument the query cannot take (a blank question) is an
                # invalid_argument, as on the other surfaces.
                RAGInput.checked(
                    query=request.query,
                    search_strategy=request.search_strategy,
                    search_type=request.search_type,
                    top_k=request.top_k,
                    history=(
                        None
                        if request.history is None
                        else [
                            ConversationTurn(role=t.role, content=t.content)
                            for t in request.history
                        ]
                    ),
                    filters=request.query_filters(),
                    namespace=request.namespace,
                    # The trusted identity header's (--trusted-identity-header).
                    user_id=caller_user_id(),
                )
            ):
                if isinstance(event, AnswerChunk):
                    queue.put_nowait(
                        {
                            "kind": "chunk",
                            "text": event.text,
                            "markers": scanner.feed(event.text) if scans else [],
                        }
                    )
                elif isinstance(event, QueryRouted):
                    route["strategy"] = event.strategy
                elif isinstance(event, QueryResult):
                    output = event.output
            if scans and (tail := scanner.finish()):
                queue.put_nowait({"kind": "chunk", "text": "", "markers": tail})
        assert output is not None  # the events end with the result
        return output, trace_id

    @staticmethod
    def _result(
        output: RAGOutput, config: Config, latency: float, suffix: str | None = None
    ) -> dict[str, Any]:
        view = AnswerView.from_output(output)
        sources = [source_view(s) for s in view.sources]
        link_sources(sources)
        # The model-written sections the answer may cite (global search's
        # key points, DRIFT's intermediate answers), after the sources.
        written = {
            w.marker: len(sources) + i
            for i, w in enumerate(view.written, 1)
            if w.marker is not None
        }
        sources.extend(
            source_view(w.model_copy(update={"rank": len(sources) + i}))
            for i, w in enumerate(view.written, 1)
        )
        # Each citation's [n] links to the source or written section it was
        # shown as.
        citations = [
            {
                **c.model_dump(mode="json"),
                "source_rank": view.citation_ranks.get(c.marker)
                or written.get(c.marker),
            }
            for c in view.citations
        ]
        usage_data, cost, unpriced = _priced_usage(view.usage, config)
        return {
            "answer": view.answer,
            "citations": citations,
            # Whether the answer's strategy cites (search.citations): the
            # page shows a [n] of an answer that does not as plain text.
            "cites": citations_enabled(config, view.strategy),
            "unknown_citation_markers": view.unknown_citation_markers,
            "strategy": view.strategy,
            "routing": view.routing,
            "abstained": view.abstained,
            "abstention_reason": view.abstention_reason,
            "blocked": view.blocked,
            "guardrail": view.guardrail or None,
            "error": view.error,
            # The class of a failure the chain absorbed (ignore_errors), as
            # an error event names a raised one (_error_kind).
            "error_kind": view.error_class,
            # By the rule of a raised one's (an absorbed provider error's
            # text stays in the server log).
            "error_message": (
                _absorbed_error_text(view) if view.error_message else view.error_message
            ),
            # What the answer was given without: a partial answer.
            **view.outcome_fields(),
            "rerank": view.rerank,
            "usage": usage_data,
            "cost_usd": cost,
            "unpriced_models": unpriced,
            "prices_configured": bool(config.models.prices),
            "latency_seconds": latency,
            "processing_seconds": view.processing_seconds,
            "total_results": view.total_results,
            "context_sections_included": view.context_sections_included,
            "context_sections_excluded": view.context_sections_excluded,
            "processed_query": view.processed_query.model_dump(mode="json"),
            "sources": sources,
            "namespace": resolve_namespace(config, suffix),
        }


async def _record(store: ConsoleStore, record: dict[str, Any]) -> None:
    """Write a question's history row in a worker thread: the store's lock
    may be held by a dashboard read, which the event loop (every other
    answer's stream) must not wait for. A reader leaving mid-write (the
    task cancelled) does not stop the write, nor does a second
    cancellation (the loop's end): the question ends once it is
    recorded."""
    write = asyncio.ensure_future(asyncio.to_thread(store.record_query, record))
    try:
        await asyncio.shield(write)
    except asyncio.CancelledError:
        await wait_ended(write)
        raise


def _priced_usage(
    usage: Any, config: Config
) -> tuple[dict[str, Any] | None, float | None, list[str]]:
    """A question's usage (``None`` when it is none a meter wrote), its USD
    cost by ``models.prices`` and the models it could not price, as the
    chain prices a query (``snapshot_cost_usd``)."""
    if not isinstance(usage, dict):
        return None, None, []
    usd, unpriced = snapshot_cost_usd(usage, config.models.prices)
    return usage, usd, unpriced


# What an Ask stopped by the server's shutdown before its result says, as the
# MCP server's 503 says it of a call (mcp_server._answer_shutdown).
SHUTDOWN_MESSAGE = (
    "The server is shutting down: the question was stopped before it "
    "answered; ask again once it is back"
)


def shutdown_event() -> dict[str, Any]:
    """The error event an Ask's stream ends with when the server's shutdown
    cancels it (``error_kind`` ``shutdown``: no error of the question's)."""
    return {"kind": "error", "error_kind": "shutdown", "message": SHUTDOWN_MESSAGE}


def _absorbed_error_text(view: AnswerView) -> str:
    """The text of the failure the chain absorbed (``ignore_errors``) by
    the rule of a raised one's (``operator_error_text``): a masked failure
    named by its type, as ``run-rag`` names it."""
    text = shown_error_text(
        error_class_of(view.error_class), view.error_message, audience="operator"
    )
    if text == INTERNAL_ERROR_MESSAGE and view.error_type:
        return f"{view.error_type}: {text}"
    return text


def _error_kind(error: Exception) -> str:
    """The page's error kind of ``error``: its ``ErrorClass`` value."""
    return classify(error).value
