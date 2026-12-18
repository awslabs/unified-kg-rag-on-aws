# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
import asyncio
import functools
import json
import logging
import math
import time
from abc import ABC, abstractmethod
from collections import Counter
from collections.abc import (
    Awaitable,
    Callable,
    Collection,
    Iterable,
    Iterator,
    Mapping,
    Sequence,
)
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any, ClassVar, Protocol, final

from langchain_core.callbacks import (
    AsyncCallbackManagerForRetrieverRun,
    CallbackManagerForRetrieverRun,
)
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from langchain_core.runnables import RunnableConfig
from pydantic import BaseModel

from unified_kg_rag.adapters.llm.chain_factory import (
    FixingJsonOutputParser,
    create_json_output_parser,
)
from unified_kg_rag.adapters.llm.token_estimate import estimate_token_count
from unified_kg_rag.adapters.providers import Providers
from unified_kg_rag.adapters.retrieval.hybrid_scorer import HybridScorer, RerankTrace
from unified_kg_rag.adapters.retrieval.strategy_registry import (
    citations_enabled,
    holds_query_result,
)
from unified_kg_rag.adapters.retrieval.token_manager import (
    TokenManager,
)
from unified_kg_rag.adapters.storage.filter_schema import IndexLimits
from unified_kg_rag.adapters.store_errors import is_fatal_retrieval_error
from unified_kg_rag.domain.ingestion.cache_keys import index_language
from unified_kg_rag.domain.ingestion.report_references import (
    DATASET_ENTITIES,
    DATASET_RELATIONSHIPS,
    FINDINGS_DOCUMENTS_FIELD,
    FINDINGS_TEXT_UNITS_FIELD,
    report_cited_records,
)
from unified_kg_rag.domain.ingestion.seed_graph import SOURCE_KINDS_FIELD
from unified_kg_rag.domain.models import (
    Config,
    GraphEdge,
    IndexArtifact,
    Methodology,
    ModelRole,
    RetrievalResult,
    RetrieverRole,
    SearchQuery,
    SearchResult,
    SearchStrategy,
    SearchType,
    SectionType,
)
from unified_kg_rag.domain.models.config import language_name
from unified_kg_rag.domain.prompts import (
    AnswerGenerationPrompt,
    BasePrompt,
    ComprehensiveAnswerPrompt,
)
from unified_kg_rag.domain.prompts.retrieval import answer_instructions
from unified_kg_rag.domain.retrieval import source_fields
from unified_kg_rag.domain.retrieval.degradation import (
    DegradationLedger,
    DegradationStep,
)
from unified_kg_rag.domain.retrieval.filters import (
    FilterFields,
    document_filters,
    kinds_rule,
)
from unified_kg_rag.domain.retrieval.index_prefixes import (
    configured_index_prefixes,
    held_artifacts_of,
    readable_artifacts,
)
from unified_kg_rag.domain.retrieval.kind_shares import RERANKED
from unified_kg_rag.domain.retrieval.lineage import merge as merge_lineages
from unified_kg_rag.domain.retrieval.ppr import cap_edges_per_vertex
from unified_kg_rag.domain.retrieval.store_names import graph_label, store_name
from unified_kg_rag.shared import get_logger, observability, usage
from unified_kg_rag.shared.exceptions import InvalidFilterError, UsageLimitExceededError
from unified_kg_rag.shared.genai import (
    GEN_AI_OPERATION_NAME,
    GEN_AI_OPERATION_RETRIEVAL,
    GEN_AI_RETRIEVAL_DOCUMENTS,
    GEN_AI_RETRIEVAL_TOP_K,
)
from unified_kg_rag.shared.logging import log_error, log_failure, warn_once
from unified_kg_rag.shared.query_stop import blank_in_shared_calls
from unified_kg_rag.shared.utils.common import compute_hash, safe_float_parse
from unified_kg_rag.shared.utils.concurrency import (
    gather_bounded,
    gather_or_cancel,
    single_flight,
)
from unified_kg_rag.shared.utils.event_loop import to_cpu_thread

logger = get_logger(__name__)


class _PartialEdges(Exception):
    """An incident-edge ask a request of which failed: its edges are its
    caller's alone (``_incident_relationships``)."""

    def __init__(self, edges: list[RetrievalResult], full: tuple[str, ...]) -> None:
        super().__init__("an incident-edge request failed")
        self.edges = edges
        self.full = full


def _always(_: Any) -> bool:
    return True


# What the filtered walk reads of an edge: its endpoints and their names, the
# order (rank, weight) and, under two or more filter keys, its text units.
_WALK_EDGE_FIELDS = (
    "id",
    "source_id",
    "target_id",
    "source_name",
    "target_name",
    "rank",
    "weight",
    "text_unit_ids",
)

# The relationships index's endpoint fields: source OR target takes a request
# each (``_build_filter_clauses`` ANDs every filter).
_ENDPOINTS = ("source_id", "target_id")
_OTHER_END = {"source_id": "target_id", "target_id": "source_id"}

# The query memo's entries (``query_scope``): the incident-edge pages and the
# filter check's outcomes.
_MEMO_INCIDENT = "incident"
_MEMO_PASSING = "passing"
# The query's translated question and the text it was translated from
# (``note_query_translation``).
_MEMO_TRANSLATION = "translation"
# The store reads the query answered without (``failed_store_reads``).
_MEMO_FAILED_READS = "failed_store_reads"

# What one query has learned about its stores (``query_scope``).
_QUERY_SCOPE: ContextVar[dict[str, Any] | None] = ContextVar(
    "kg_rag_query_scope", default=None
)
# The degraded steps of the query, or the search, in progress
# (``degradation_scope``).
_LEDGER: ContextVar[DegradationLedger | None] = ContextVar(
    "kg_rag_degradation_ledger", default=None
)
# A call several queries share fills no one query's memo or ledger.
blank_in_shared_calls(_QUERY_SCOPE, _LEDGER)


@contextmanager
def query_scope() -> Iterator[dict[str, Any]]:
    """The per-query scope: a store-lookup memo and a degradation ledger
    (``degradation_scope``) for the sub-searches of one query.

    ``GraphRAGChain`` opens one per query; a retriever may keep what it
    learned there (``OpenSearchRetriever``'s attribute probes) and must not
    keep it past the query, so an ingestion or reset in the same process is
    seen by the next one. The memo is shared by every task the query spawns;
    a scope opened within one keeps its memo.
    """
    memo = _QUERY_SCOPE.get()
    if memo is None:
        memo = {}
    token = _QUERY_SCOPE.set(memo)
    try:
        with degradation_scope():
            yield memo
    finally:
        _QUERY_SCOPE.reset(token)


def current_query_scope() -> dict[str, Any] | None:
    """The memo of the query in progress (``query_scope``), if any."""
    return _QUERY_SCOPE.get()


def note_query_translation(translated: str, source: str) -> None:
    """Record in the query's memo (``query_scope``) that its question is
    searched as ``translated``, the translation of ``source`` (the question
    as asked, or its standalone rewrite), for ``untranslated_query``.
    Nothing is recorded outside a query or when the two texts are equal."""
    memo = _QUERY_SCOPE.get()
    if memo is not None and translated != source:
        memo[_MEMO_TRANSLATION] = (translated, source)


def untranslated_query(text: str) -> str | None:
    """The text the query in progress translated into ``text``
    (``note_query_translation``), or None when ``text`` is not its
    question's translation (or nothing was translated).

    A lexical search of the translated question also searches the text it
    was translated from: BM25 matches terms, so a question translated into
    the index language finds nothing in documents kept in the language it
    was asked in (a Korean question, translated to English, over Korean
    documents), while the embedding of either text still matches across
    languages."""
    memo = _QUERY_SCOPE.get()
    noted = memo.get(_MEMO_TRANSLATION) if memo is not None else None
    if noted is None or noted[0] != text:
        return None
    return str(noted[1])


@contextmanager
def degradation_scope() -> Iterator[DegradationLedger]:
    """A degradation ledger for what runs within: its entries, also passed
    on to the ledger of the scope it opened in (the query's)."""
    ledger = DegradationLedger(parent=_LEDGER.get())
    token = _LEDGER.set(ledger)
    try:
        yield ledger
    finally:
        _LEDGER.reset(token)


def current_ledger() -> DegradationLedger | None:
    """The ledger of the query or search in progress, if any."""
    return _LEDGER.get()


def record_degradation(
    step: str,
    reason: str,
    error: BaseException | str | None = None,
    *,
    unresolved: bool = False,
) -> None:
    """Record a failed step the query answers without in the current
    ledger (``DegradationLedger.record``; ``unresolved``: a lineage read
    the answer does not cite with, ``record_unresolved``). Nothing to record
    into outside a query or a strategy search."""
    ledger = _LEDGER.get()
    if ledger is None:
        return
    if unresolved:
        ledger.record_unresolved(step, reason, error)
    else:
        ledger.record(step, reason, error)
        if step == DegradationStep.RETRIEVAL and isinstance(error, BaseException):
            memo = _QUERY_SCOPE.get()
            if memo is not None:
                memo.setdefault(_MEMO_FAILED_READS, []).append((reason, error))


def absorb_or_raise(
    error: BaseException,
    step: str,
    reason: str,
    *,
    absorb: bool,
    log: Any,
    message: str,
    args: tuple[Any, ...] = (),
    level: int = logging.WARNING,
    traceback: bool = False,
) -> None:
    """Answer without the failed ``step``, or raise ``error``: the one rule
    of every query step that may be left out. A fatal error
    (``is_fatal_retrieval_error``: no model access, an unusable store, a
    model server that cannot be reached) always raises, as does any error
    when ``absorb`` is off (the chain's steps pass
    ``processing.ignore_errors``); any other is logged on ``log``
    (``log_failure``: ``message`` % ``args``, its last ``%s`` the error's
    digest) and recorded as ``step``'s degradation with ``reason``."""
    if not absorb or is_fatal_retrieval_error(error):
        raise error
    log_failure(log, level, message, *args, error=error, traceback=traceback)
    record_degradation(step, reason, error)


def failed_store_reads() -> list[tuple[str, BaseException]]:
    """The store reads of the query in progress that failed and that it
    answers without (a ``retrieval`` degraded step recorded with its
    error), each ``(label, error)`` in the order they failed: a query that
    found no context after one of them cannot say the corpus holds none."""
    memo = _QUERY_SCOPE.get()
    return list(memo.get(_MEMO_FAILED_READS, ())) if memo is not None else []


# The step a store read is made for, whether as a lineage read the answer
# does not cite with, and the caller's list of its failed requests
# (``_safe_aretrieve``'s ``step``, ``unresolved`` and ``failures``): a
# retriever that absorbs a failed request records it under the step its
# caller reads for, and in that list (``record_absorbed_failure``).
_READ_FOR: ContextVar[tuple[str, bool, list[Exception] | None]] = ContextVar(
    "kg_rag_read_for", default=(DegradationStep.RETRIEVAL, False, None)
)
# A call several queries share records into no one query's ledger.
blank_in_shared_calls(_READ_FOR)


@contextmanager
def reading_for(
    step: str,
    *,
    unresolved: bool = False,
    failures: list[Exception] | None = None,
) -> Iterator[None]:
    """Store reads within are made for ``step`` (``unresolved``: a lineage
    read the answer does not cite with); ``failures`` collects the errors
    of the requests a retriever absorbs within."""
    token = _READ_FOR.set((step, unresolved, failures))
    try:
        yield
    finally:
        _READ_FOR.reset(token)


def record_absorbed_failure(reason: str, error: BaseException) -> None:
    """Record a store request a retriever failed and answered with nothing
    (it logged ``error``): a degraded step of the query, under the step its
    caller reads for (``reading_for``; a strategy's search by default), so
    a store failing every search reads as a degraded answer, not as a
    corpus without context. The caller's ``failures`` collects it too: an
    empty answer of a read whose request failed is no answer that the
    stores hold nothing."""
    step, unresolved, failures = _READ_FOR.get()
    record_degradation(step, reason, error, unresolved=unresolved)
    if failures is not None and isinstance(error, Exception):
        failures.append(error)


def _reporting_degradation(asearch: Any) -> Any:
    """``asearch`` run in its own ``degradation_scope``, its entries set on
    the result's metadata (``DegradationLedger.metadata``)."""

    @functools.wraps(asearch)
    async def run(
        self: Any, query: SearchQuery, config: RunnableConfig | None = None
    ) -> SearchResult:
        with degradation_scope() as ledger:
            result: SearchResult = await asearch(self, query, config)
        result.metadata.update(ledger.metadata())
        return result

    run.__reports_degradation__ = True  # type: ignore[attr-defined]
    return run


def _ranked_attributes(results: list[RetrievalResult]) -> dict[str, Any]:
    """The first ``MAX_RECORDED_IDS`` results' ids in rank order and their
    scores, two parallel span attributes (ids and floats: no text)."""
    kept = [r for r in results if r.source][: observability.MAX_RECORDED_IDS]
    return {
        "kg_rag.source_ids": [str(r.source) for r in kept],
        "kg_rag.scores": [float(r.score) for r in kept],
    }


def _retrieved_documents(results: list[RetrievalResult]) -> str:
    """``gen_ai.retrieval.documents``: the ids and scores of
    ``_ranked_attributes`` as the convention's JSON list (no text)."""
    ranked = _ranked_attributes(results)
    return json.dumps(
        [
            {"id": doc_id, "score": score}
            for doc_id, score in zip(
                ranked["kg_rag.source_ids"], ranked["kg_rag.scores"], strict=True
            )
        ]
    )


def _retrieval_attributes(results: list[RetrievalResult]) -> dict[str, Any]:
    by_type: dict[str, int] = {}
    for result in results:
        key = str(result.retriever_type or "unknown")
        by_type[key] = by_type.get(key, 0) + 1
    attributes: dict[str, Any] = {
        "kg_rag.hits": len(results),
        **_ranked_attributes(results),
    }
    for result_type, count in by_type.items():
        attributes[f"kg_rag.hits.{result_type}"] = count
    return attributes


def rank_expanded(
    results: Iterable[RetrievalResult], seeds: set[str], limit: int | None = None
) -> list[RetrievalResult]:
    """Graph-expansion ``results`` best first: by score, then by id, so equal
    scores do not come out in the order a store happened to return them.
    With ``limit``, the seeds plus the ``limit`` best other entities: the
    expansion over-fetches (``traversal_fetch_multiplier``) so the cut
    follows relevance, not traversal order. Seeds are never cut and do not
    use up the ``limit``: they are what the query matched, and local search
    passes ``top_k`` of them without an entity focus. The one cut both the
    graph walk (``GraphExpansionRetriever``) and the filtered walk make."""
    ranked = sorted(results, key=lambda r: (-(r.score or 0.0), str(r.source)))
    if limit is None:
        return ranked
    kept: list[RetrievalResult] = []
    others = 0
    for result in ranked:
        if str(result.source) not in seeds:
            if others >= limit:
                continue
            others += 1
        kept.append(result)
    return kept


def seed_share(query: SearchQuery, fetch_multiplier: int, seeds: int) -> int:
    """How many entities each of ``seeds`` seeds reaches at most: the
    expansion's budget (``top_k * retrieval_multiplier *
    traversal_fetch_multiplier``) split evenly, rounded up, so every seed
    gets one and the seeds together still reach the budget for the slots
    ``rank_expanded`` keeps. The one split of the graph walks and the
    filtered walk."""
    return math.ceil(
        query.top_k * query.retrieval_multiplier * fetch_multiplier / seeds
    )


def seed_shares(
    query: SearchQuery, fetch_multiplier: int, seeds: Sequence[Any]
) -> dict[str, int]:
    """How many entities each of ``seeds`` reaches at most: the expansion's
    budget (``seed_share``'s) split in proportion to ``query.seed_weights``
    (local search's seed scores), rounded up so every seed gets one; split
    evenly when a seed has no positive weight. The one split of the graph
    walks and the filtered walk."""
    ids = [str(seed) for seed in dict.fromkeys(seeds)]
    if not ids:
        return {}
    weights = query.seed_weights or {}
    if not all((weights.get(seed) or 0.0) > 0.0 for seed in ids):
        share = seed_share(query, fetch_multiplier, len(ids))
        return dict.fromkeys(ids, share)
    budget = query.top_k * query.retrieval_multiplier * fetch_multiplier
    total = sum(weights[seed] for seed in ids)
    return {seed: max(1, math.ceil(budget * weights[seed] / total)) for seed in ids}


def graph_relevance(path_length: int, importance: float) -> float:
    """A graph-expansion entity's relevance in (0, 1]: a vertex ``n`` hops
    from the seeds (path length ``L = n + 1``) scores in the band
    ``(1 / (L + 1), 1 / L]``, its ``importance`` (0-1) placing it inside
    the band, so every nearer vertex outranks every farther one. The one
    owner of the formula (``GraphExpansionRetriever`` and the filtered
    expansion)."""
    length = path_length or 1
    importance = min(max(importance, 0.0), 1.0)
    near, far = 1.0 / length, 1.0 / (length + 1)
    # (1 + importance) / 2 keeps the band's lower edge open, so the most
    # important node one hop farther out never ties the least important one.
    return far + (near - far) * (1.0 + importance) / 2.0


def entity_content(node: dict[str, Any], path_names: list[str]) -> str:
    """A graph-expansion entity's content: its name, type, description and,
    when reached from a seed, the ``Path:`` of entity names (seed first). The
    one place the format is written (``GraphExpansionRetriever`` and the
    filtered expansion's redrawn paths)."""
    parts = [f"Entity: {node.get('name', 'Unknown')}"]
    kind = node.get("type")
    if kind and isinstance(kind, str):
        parts.append(f"Type: {kind}")
    parts.append(f"Description: {node.get('description', 'N/A')}")
    if names := [name for name in path_names if name]:
        parts.append(f"Path: {' -> '.join(names)}")
    return "\n".join(parts)


def _units_by_support(results: Sequence[RetrievalResult]) -> list[str]:
    return merge_lineages(
        (
            source_fields.listed(result.metadata or {}, "text_unit_ids")
            for result in results
        ),
        order="support",
        scores=[float(result.score or 0.0) for result in results],
    )


async def units_by_support(results: Sequence[RetrievalResult]) -> list[str]:
    """The text units ``results`` cite (``text_unit_ids``), by support
    (``domain.retrieval.lineage``: the units most of them cite first, then
    the best-scored citing result's, then first seen). A lineage a graph
    store returns as its JSON text is read as the list it encodes.

    On a worker thread: a hub entity cites thousands of units, and merging
    tens of hubs took hundreds of milliseconds, which stalled every
    concurrent query on the event loop (local and structured search; the
    LightRAG chunk pick and PPR's ranking run off the loop the same way)."""
    return await to_cpu_thread(_units_by_support, list(results))


def evidence_lineage(
    results: Iterable[RetrievalResult],
    reports: Mapping[str, dict[str, list[str]]] | None = None,
) -> dict[str, list[str]]:
    """The text units and documents ``results`` rest on, each once in
    order: a passage's own unit, a graph item's or report's
    ``text_unit_ids``, and their ``document_ids``. The lineage of a
    synthesized result (global search's key point, DRIFT's intermediate
    answer) is that of the evidence it was written from, so the answer can
    cite it as MS GraphRAG's reduce cites ``[Data: Reports (...)]``.
    ``reports`` (``BaseSearchStrategy._findings_lineages``) gives a
    community report, by its ``source``, the lineage of the records its
    findings cite in place of its community's membership, as does a report
    that carries it (``findings_lineage``)."""
    units: list[list[str]] = []
    documents: list[list[str]] = []
    for result in results:
        metadata = result.metadata or {}
        cited = (
            (reports or {}).get(str(result.source)) or findings_lineage(result)
            if result.retriever_type == SectionType.COMMUNITY.value
            else None
        )
        if cited is not None:
            units.append(list(cited["text_unit_ids"]))
            documents.append(list(cited["document_ids"]))
            continue
        if result.retriever_type == SectionType.TEXT.value:
            own = result.chunk_id or metadata.get("id") or result.source
            units.append(source_fields.id_list(own))
        else:
            units.append(source_fields.listed(metadata, "text_unit_ids"))
        documents.append(source_fields.document_ids(metadata))
    return {
        "text_unit_ids": merge_lineages(units),
        "document_ids": merge_lineages(documents),
    }


def findings_lineage(result: RetrievalResult) -> dict[str, list[str]] | None:
    """The lineage of the records a report's findings cite, as a strategy
    set it on the report (``BaseSearchStrategy._with_findings_lineages``),
    or ``None``."""
    metadata = result.metadata or {}
    units = source_fields.listed(metadata, FINDINGS_TEXT_UNITS_FIELD)
    if not units:
        return None
    return {
        "text_unit_ids": units,
        "document_ids": source_fields.listed(metadata, FINDINGS_DOCUMENTS_FIELD),
    }


def _graph_edge(hit: RetrievalResult) -> GraphEdge | None:
    """A relationships-index hit as a ``GraphEdge`` (``None`` without both
    endpoints)."""
    metadata = hit.metadata or {}
    source, target = metadata.get("source_id"), metadata.get("target_id")
    if not source or not target:
        return None
    kinds = metadata.get(SOURCE_KINDS_FIELD)
    return GraphEdge(
        id=str(metadata.get("id") or hit.source or f"{source}->{target}"),
        source_id=str(source),
        target_id=str(target),
        weight=safe_float_parse(metadata.get("weight")) or 1.0,
        source_kinds=[str(k) for k in kinds] if isinstance(kinds, list) else None,
    )


class BaseGraphRAGRetriever(BaseRetriever, ABC):
    """A store-backed retriever the search strategies call by role.

    Subclasses implement :meth:`aretrieve` (one search, within the index's
    :meth:`aindex_limits`, honouring ``SearchQuery.exclude``) and may declare
    the filter keys they apply (:meth:`filter_fields`). It is also a
    LangChain ``BaseRetriever``, so ``invoke``/``ainvoke`` work. Bind one to
    a ``RetrieverRole`` through ``Providers(retriever_builders=...)`` or
    ``GraphRAGChain(retriever_builders=...)``.
    """

    # Whether ``aneighbourhood_edges`` reads every incident edge of each
    # vertex to find those within the set (a Gremlin ``bothE()``), so a hub
    # costs its degree: the strategies then read the edges from the
    # relationships index when it is built (``_neighbourhood_edges``).
    scans_incident_edges: ClassVar[bool] = False

    def __init__(self, config: Config, **kwargs: Any) -> None:
        BaseRetriever.__init__(self, **kwargs)
        self._config = config

    # The LangChain retriever interface (``invoke``/``ainvoke``) over
    # :meth:`aretrieve`; the strategies call ``aretrieve`` directly.
    def _get_relevant_documents(
        self,
        query: str,
        *,
        run_manager: CallbackManagerForRetrieverRun,
    ) -> list[Document]:
        """Sync ``invoke``: runs :meth:`aretrieve` on a new event loop, so it
        cannot be called from inside a running one (use ``ainvoke`` there)."""
        return self._to_documents(
            asyncio.run(self.aretrieve(self._langchain_query(query)))
        )

    async def _aget_relevant_documents(
        self,
        query: str,
        *,
        run_manager: AsyncCallbackManagerForRetrieverRun,
    ) -> list[Document]:
        """``ainvoke``: awaits :meth:`aretrieve` on the caller's event loop."""
        return self._to_documents(await self.aretrieve(self._langchain_query(query)))

    def _langchain_query(self, query: str) -> SearchQuery:
        """The search a LangChain ``invoke`` of ``query`` runs: of the
        config's ``search.search_type``, as a query that names none."""
        return SearchQuery(query=query, search_type=self._config.search.search_type)

    @staticmethod
    def _to_documents(results: list[RetrievalResult]) -> list[Document]:
        return [
            Document(
                page_content=result.content,
                metadata={
                    "score": result.score,
                    "source": result.source,
                    "retriever_type": result.retriever_type,
                    **(result.metadata or {}),
                },
            )
            for result in results
        ]

    @abstractmethod
    async def aretrieve(self, query: SearchQuery) -> list[RetrievalResult]:
        """The hits of one search: at most ``top_k * retrieval_multiplier``
        and no more than the index's ``aindex_limits`` allow, leaving out
        what ``query.exclude`` matches. Past those limits a backend may cut
        or refuse a request: the strategies size theirs by
        :meth:`aindex_limits` (``BaseSearchStrategy._fetch_by_ids`` asks a
        fetch by id in batches), so a backend need not batch one itself."""

    def filter_fields(self) -> FilterFields | None:
        """Filter keys some index or label this retriever searches can match.

        Used to reject caller filters no target store can apply. ``None`` (the
        default, for backends without a declared schema) accepts every key.
        """
        return None

    def filter_fields_for(self, prefixes: Collection[str]) -> FilterFields | None:
        """:meth:`filter_fields` of the indexes ``prefixes`` names only (the
        ones a strategy applies the caller's filters to). By default every
        index's: a backend without per-index schemas, or one ``prefixes``
        do not name (a graph store)."""
        return self.filter_fields()

    async def aindex_limits(self, prefix: str, suffix: str | None) -> IndexLimits:
        """The limits in force on ``prefix``'s index for ``suffix``: the hits
        one search returns and the values one ``terms`` clause takes. By
        default the configured ``index_settings``'."""
        return IndexLimits.of(self._config.indexing.opensearch.index_settings)

    async def ahas_index(self, prefix: str, suffix: str | None) -> bool | None:
        """Whether ``prefix``'s index exists for ``suffix``; ``None`` (the
        default) when the backend cannot tell."""
        return None

    async def arequire_namespace(self, suffix: str | None) -> None:
        """Raise ``IndexNotFoundError`` when nothing was ingested under
        ``suffix`` (its text-units index does not exist), checked before a
        query's first model call. By default nothing: a backend that cannot
        tell meets the missing index at search."""
        return None

    async def aread_build_record(self, suffix: str | None) -> dict[str, Any] | None:
        """The build record ingestion wrote on ``suffix``'s index
        (``BuildRecordStore.record_build``), read by ``run-eval`` into its run
        manifest. ``None`` (the default, for a backend without index
        metadata) when there is none or it cannot be read."""
        return None

    async def aholds_root_depth_reports(self, suffix: str | None) -> bool | None:
        """Whether ``suffix``'s community-report index holds a report written
        without ``min_cut_depth`` (by a release before 0.4.0, which counted
        its depth from the coarsest root): global search then steps no cut
        below depth 0 (``GlobalSearchStrategy._has_coarser_cut``), and the
        ``community_depths`` rebuild reason reads it too. ``False`` without
        such an index; ``None`` (the default) when the backend cannot
        tell."""
        return None

    async def aneighbourhood_edges(
        self, vertex_ids: list[str], query: SearchQuery, *, per_vertex: int
    ) -> list[GraphEdge] | None:
        """The stored relationships between two of ``vertex_ids`` (entity
        ids), each vertex contributing its first ``per_vertex`` such edges
        by relationship id, under ``query``'s suffix and filters, sorted by
        ``(source_id, target_id, id)`` (``ppr.cap_edges_per_vertex``). The
        Personalized PageRank of ``ppr`` and ``local``'s PPR ranking read
        them. ``None`` (the default, for a backend without a graph) when
        the backend cannot tell: the strategy reads the relationships index
        instead."""
        return None

    def _get_name(self, base: str, suffix: str | None) -> str:
        return store_name(base, suffix, self._config.indexing.additional_suffix)

    def _get_label(self, prefix: str, suffix: str | None) -> str:
        """Graph vertex label for ``prefix`` under ``suffix``."""
        return graph_label(prefix, suffix, self._config.indexing.additional_suffix)


SCOPED_FILTER_KEYS = frozenset({"id", "source_id", "target_id"})
"""The keys strategies scope their sub-searches by (a fetch by id, a walk
step's incident edges): a caller value on one is intersected with the scope
(``scope_filters``), and a range there is refused (``GraphRAGChain``)."""


def scope_filters(
    filters: dict[str, Any] | None, **scope: Any
) -> dict[str, Any] | None:
    """``filters`` with the ``scope`` a strategy adds to a sub-search (e.g.
    ``id=[...]`` for a fetch by id).

    A key both set keeps the scope's values the caller's also allows, in the
    scope's order (an empty list matches nothing), so the scope narrows a
    caller filter and never replaces it. A range on either side of such a
    key cannot be intersected as a list and is refused
    (``InvalidFilterError``; the chain refuses a caller range on
    ``SCOPED_FILTER_KEYS`` before the search). Returns a new dict, or
    ``None`` when there is nothing to apply.
    """
    merged = {**(filters or {})}
    for key, value in scope.items():
        if key not in merged:
            merged[key] = value
            continue
        given = merged[key]
        if isinstance(given, dict) or isinstance(value, dict):
            raise InvalidFilterError(
                f"Filter '{key}' is a range, but the search scopes '{key}' by "
                "value; give a value or a list of values."
            )
        allowed = set(given) if isinstance(given, list) else {given}
        values = value if isinstance(value, list) else [value]
        merged[key] = [v for v in values if v in allowed]
    return merged or None


class _IdBatchLimits(Protocol):
    @property
    def id_batch_size(self) -> int: ...


class IdFetchReader(Protocol):
    """What a fetch by id reads of a retriever (``fetch_by_ids``)."""

    async def aretrieve(self, query: SearchQuery) -> list[RetrievalResult]: ...

    async def aindex_limits(
        self, prefix: str, suffix: str | None
    ) -> _IdBatchLimits: ...


async def fetch_by_ids(
    retriever: IdFetchReader,
    query: SearchQuery,
    ids: Iterable[str],
    *,
    max_concurrency: int,
    key: str = "id",
    retrieve: Callable[[SearchQuery], Awaitable[list[RetrievalResult]]] | None = None,
) -> list[tuple[list[str], list[RetrievalResult]]]:
    """``query`` (no text) asked for ``ids`` (each once, in order; ``key``
    a field each hit holds one value of) in batches one search returns in
    full: at most ``IndexLimits.id_batch_size`` ids of every index it reads
    (``aindex_limits``), each batch's ``filters[key]`` scoped to it
    (``scope_filters``: the query's own ``key`` values narrow it) with a
    ``top_k`` of its ids, at most ``max_concurrency`` at once, through
    ``retrieve`` (``retriever.aretrieve`` by default). Asked at once, ids
    past the window came back as the window's worth in the store's order,
    not the best-ranked ones. Each batch with its hits, in order: the one
    batched read of the strategies (``BaseSearchStrategy._fetch_by_ids``)
    and the text-unit fetch (``application.retrieval.text_units``)."""
    wanted = list(dict.fromkeys(ids))
    if not wanted:
        return []
    prefixes = source_fields.id_list(query.index_prefixes)
    limits = [await retriever.aindex_limits(p, query.suffix) for p in prefixes]
    size = max(1, min((lim.id_batch_size for lim in limits), default=len(wanted)))
    batches = [wanted[i : i + size] for i in range(0, len(wanted), size)]
    read = retrieve or retriever.aretrieve
    parts = await gather_bounded(
        max_concurrency,
        (
            read(
                query.model_copy(
                    update={
                        "filters": scope_filters(query.filters, **{key: batch}),
                        "top_k": len(batch),
                        "retrieval_multiplier": 1,
                    }
                )
            )
            for batch in batches
        ),
    )
    return list(zip(batches, parts, strict=True))


def answer_prompt_class(
    config: Config, strategy: SearchStrategy | None
) -> type[BasePrompt]:
    """The answer prompt of ``strategy`` (``search.answer_prompt_style``):
    the concise default, or the comprehensive one."""
    return (
        ComprehensiveAnswerPrompt
        if config.search.answer_prompt_style_for(strategy) == "comprehensive"
        else AnswerGenerationPrompt
    )


def answer_prompt_tokens(config: Config, strategy: SearchStrategy | None = None) -> int:
    """What the answer call reads besides its context and question, at the
    local estimate the usage meter counts a call's start at: its prompt's
    templates (``strategy``'s style; without one the larger of the two) and
    the most of the instructions the chain may append to it for
    ``strategy`` (``answer_instructions``: the citations' when its answers
    cite, ``citations_enabled``; the graph query result's for a strategy
    whose context holds one, ``BaseSearchStrategy.holds_query_result``;
    the abstention marker's under ``search.abstention.mode: mark``; the
    hedge or decline of a context flagged insufficient); without a
    strategy all that any may get. What an input-token limit keeps for the
    answer beside its context (``search.query_max_input_tokens``)."""
    classes = (
        [answer_prompt_class(config, strategy)]
        if strategy is not None
        else [AnswerGenerationPrompt, ComprehensiveAnswerPrompt]
    )
    templates = 0
    for prompt in classes:
        resolved = prompt.resolve(custom_prompts=config.custom_prompts)
        templates = max(
            templates,
            estimate_token_count(
                resolved.system_prompt_template + resolved.human_prompt_template
            ),
        )
    abstention = config.search.abstention
    instructions = max(
        estimate_token_count(
            answer_instructions(
                cites=strategy is None or citations_enabled(config, strategy),
                query_result=holds_query_result(strategy, config),
                mark=abstention.mode == "mark",
                insufficient=insufficient,
                decline_insufficient=abstention.on_insufficient == "abstain",
            )
        )
        for insufficient in (False, True)
    )
    return templates + instructions


def answer_call_tokens(
    config: Config,
    strategy: SearchStrategy | None,
    question: str,
    context_tokens: int | None = None,
) -> int:
    """The input of the answer call of ``question`` reading
    ``context_tokens`` of context (``None``: the least,
    ``search.token_manager.min_truncated_section_tokens``), at the local
    estimate the usage meter counts a call's start at: its prompt and
    instructions (``answer_prompt_tokens`` of ``strategy``), the question
    and the context. The one estimate of the answer's call: what an
    input-token limit keeps for it (the query's reserve, auto's router
    check, a strategy's plan of its own calls) and what it leaves its
    context."""
    if context_tokens is None:
        context_tokens = config.search.token_manager.min_truncated_section_tokens
    return (
        answer_prompt_tokens(config, strategy)
        + estimate_token_count(question)
        + context_tokens
    )


def prompt_call_tokens(
    config: Config, prompt_class: type[BasePrompt], question: str, item: int = 0
) -> int:
    """A planned call of ``prompt_class`` on ``question`` at the local
    estimate the usage meter counts a call's start at: its prompt's
    templates, the question (every strategy prompt carries it) and ``item``
    tokens of the rest it is filled with."""
    resolved = prompt_class.resolve(custom_prompts=config.custom_prompts)
    return (
        estimate_token_count(
            resolved.system_prompt_template + resolved.human_prompt_template
        )
        + estimate_token_count(question)
        + item
    )


# SearchQuery.metadata: whether an answer is generated from the search
# (False for GraphRAGChain.asearch); under the query's limits a strategy
# keeps room for the answer only then (``answered``).
ANSWERED_KEY = "answered"


def answered(query: SearchQuery) -> bool:
    """Whether an answer is generated from ``query``'s search
    (``ANSWERED_KEY``; a query without it is)."""
    return query.metadata.get(ANSWERED_KEY, True) is not False


class StrategyRun:
    """One search's result envelope (``BaseSearchStrategy._start_run``): its
    start on the monotonic clock, its rerank trace, and its
    ``SearchResult``, labelled with the strategy's ``SearchStrategy`` value
    as the chain reports it. The one place a strategy's result is built."""

    def __init__(
        self, query: SearchQuery, label: SearchStrategy, rerank: RerankTrace
    ) -> None:
        self.query = query
        self.label = label
        self.rerank = rerank
        self._started = time.monotonic()

    def elapsed(self) -> float:
        """Seconds since the search started."""
        return time.monotonic() - self._started

    def result(
        self,
        results: list[RetrievalResult],
        metadata: dict[str, Any] | None = None,
    ) -> SearchResult:
        """The search's result: ``results``, their count, the label, the
        time it took and ``metadata`` (which reports ``rerank``'s summary
        where the strategy reranked)."""
        return SearchResult(
            query=self.query,
            results=results,
            total_results=len(results),
            search_strategy=self.label.value,
            processing_time=self.elapsed(),
            metadata=metadata if metadata is not None else {},
        )


class BaseSearchStrategy(ABC):
    """A search algorithm over role-keyed retrievers.

    ``GraphRAGChain`` builds one instance per strategy and event loop and
    reuses it for every query, including concurrent ones. Subclasses must
    therefore keep per-query state local to ``asearch`` (and what it calls)
    and treat instance attributes as read-only after ``__init__``.
    """

    # The methodology whose index artifacts the strategy reads
    # (docs/design.md#46-methodology-profiles): a query on a namespace that
    # does not hold it fails before any model call, and auto routes only to
    # strategies of held methodologies. Every registered strategy sets it
    # but one that wraps another, which reads the wrapped one's
    # (``strategy_registry.strategy_methodology``).
    methodology: Methodology | None = None
    # Section types that take the context budget other types leave unused
    # before the rest share it (``TokenManager.optimize_context``).
    spare_context_budget_first: ClassVar[tuple[SectionType, ...]] = ()
    # Whether its answer context may open with a graph query result, which
    # the answer gets an instruction for (``answer_prompt_tokens``).
    holds_query_result: ClassVar[bool] = False
    # The section types its search reranks against the query (none: it
    # reranks nothing of its own). A strategy that reruns another (DRIFT's
    # local follow-ups, iterative's rounds) clears the rerun's and reranks
    # their union once, reading the base's to know which types.
    rerank_types: frozenset[str] = frozenset()

    @classmethod
    def fewest_model_calls(cls, config: Config) -> int:
        """The model calls of its own one search makes at least when it does
        its work (its query extractions and the answer apart): ``auto``
        under a call limit (``search.query_max_model_calls``) routes only to
        strategies whose fewest calls fit (the chain adds the query
        extractions the strategy reads, ``query_inputs``, and the
        translation). 0 for a search that retrieves only."""
        return 0

    @classmethod
    def answering_calls(cls, config: Config, question: str) -> list[int]:
        """The model calls of its own a search of ``question`` cannot answer
        without (DRIFT's one action: without it nothing is found), each by
        its least input (``prompt_call_tokens``, with the least context): a
        query that names the strategy keeps them, beside the answer's, from
        its optional calls (a translation or extraction, the follow-up
        rewrite) under a call limit (``search.query_max_model_calls``) and
        their input under an input-token limit
        (``search.query_max_input_tokens``). None (``[]``) for a search that
        answers from what it retrieves when its model calls are cut."""
        return []

    def __init_subclass__(cls, **kwargs: Any) -> None:
        # Every strategy's search reports what it answered without
        # (``metadata["degraded"]``, ``degraded_error``) from one ledger,
        # whichever of its steps (a store read, a model call) failed.
        super().__init_subclass__(**kwargs)
        own = cls.__dict__.get("asearch")
        if (
            own is not None
            and not getattr(own, "__isabstractmethod__", False)
            and not getattr(own, "__reports_degradation__", False)
        ):
            cls.asearch = _reporting_degradation(own)  # type: ignore[method-assign]

    def __init__(
        self,
        config: Config,
        retrievers: dict[str, BaseGraphRAGRetriever],
        *,
        providers: Providers | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self.config = config
        # Retrievers are keyed by RetrieverRole value ("graph" / "document"),
        # not by concrete backend, so strategies stay backend-agnostic.
        self.retrievers = retrievers
        # Session and model providers come from the orchestrator's shared
        # bundle (GraphRAGChain passes its own), so an injected provider reaches
        # the strategy's LLM chains, scorer and token counter alike. Without
        # one, a default bundle is built from ``config``.
        self.providers = Providers.resolve(config, providers)
        self.hybrid_scorer = HybridScorer(self.config, providers=self.providers)
        self.token_manager = TokenManager(self.config, providers=self.providers)

    def _calls_within_limits(
        self,
        prompt_class: type[BasePrompt],
        query: SearchQuery,
        inputs: Sequence[str | int | Callable[[], str]],
        *,
        reserve_calls: int = 1,
        reserve_tokens: int = 0,
        answer_context: int | None = None,
    ) -> int:
        """How many of the leading calls of ``prompt_class`` on ``query``,
        one per input (the text it fills the prompt with besides the
        question, a callable returning it, read only under a limit, or its
        estimated tokens), the query's limits
        (``search.query_max_model_calls``, ``search.query_max_input_tokens``)
        leave room for, after ``reserve_calls`` calls and ``reserve_tokens``
        kept for what must follow: other planned calls and, when the query
        is answered (``answered``), the answer's call reading
        ``answer_context`` (``_answer_reserve``), one of ``reserve_calls``.
        Each call is estimated as ``_call_tokens``. All of them without a
        limit."""
        left = usage.remaining()
        if left.unlimited:
            return len(inputs)
        return usage.calls_that_fit(
            [
                self._call_tokens(
                    prompt_class,
                    query,
                    (
                        item
                        if isinstance(item, int)
                        else estimate_token_count(item() if callable(item) else item)
                    ),
                )
                for item in inputs
            ],
            reserve_calls=max(0, reserve_calls - (0 if answered(query) else 1)),
            reserve_tokens=reserve_tokens
            + (self._answer_reserve(query, answer_context) if reserve_calls else 0),
        )

    def _answer_reserve(self, query: SearchQuery, context: int | None = None) -> int:
        """What an input-token limit keeps for the answer to ``query``'s
        search reading ``context`` tokens (``answer_call_tokens``, by
        default the least context; the strategy it is registered as): 0
        for a search that is not answered (``answered``)."""
        if not answered(query):
            return 0
        # Lazy: the registry imports this module.
        from unified_kg_rag.adapters.retrieval.strategy_registry import (
            registered_as,
        )

        return answer_call_tokens(
            self.config, registered_as(type(self)), query.query, context
        )

    def _call_tokens(
        self, prompt_class: type[BasePrompt], query: SearchQuery, item: int = 0
    ) -> int:
        """A planned call of ``prompt_class`` on ``query``
        (``prompt_call_tokens``)."""
        return prompt_call_tokens(self.config, prompt_class, query.query, item)

    @property
    def _min_context_tokens(self) -> int:
        """The least context a call is started for under an input-token
        limit: a section cut below it is dropped anyway
        (``search.token_manager.min_truncated_section_tokens``)."""
        return self.config.search.token_manager.min_truncated_section_tokens

    def _least_call_tokens(
        self, prompt_class: type[BasePrompt], query: SearchQuery
    ) -> int:
        """The input of the smallest useful call of ``prompt_class`` on
        ``query``: its prompt, the question and the least context
        (``_min_context_tokens``)."""
        return self._call_tokens(prompt_class, query, self._min_context_tokens)

    def _context_share(
        self,
        calls: int,
        prompt_class: type[BasePrompt],
        query: SearchQuery,
        *,
        ceiling: int,
        reserve_tokens: int = 0,
        answer_context: int | None = None,
        call_tokens: int = 0,
    ) -> int:
        """The context each of ``calls`` calls of ``prompt_class`` on
        ``query`` may read: ``ceiling``, or under the query's input-token
        limit (``search.query_max_input_tokens``) an even share of what it
        leaves after ``reserve_tokens``, the answer's call
        (``_answer_reserve`` of ``answer_context``) and each call's own
        input besides its context (``_call_tokens`` of ``call_tokens``), at
        least ``_min_context_tokens``. The calls' contexts are cut to it,
        as the answer's is to what is left."""
        left = usage.remaining().input_tokens
        if left is None or calls <= 0:
            return ceiling
        room = left - reserve_tokens - self._answer_reserve(query, answer_context)
        share = room // calls - self._call_tokens(prompt_class, query, call_tokens)
        return max(self._min_context_tokens, min(ceiling, share))

    @staticmethod
    def _record_limit_stop(step: str, started: int, planned: int) -> None:
        """Record that ``step`` started ``started`` of its ``planned`` calls,
        the rest left out for the query's limits (reason ``query_limit``)."""
        logger.warning(
            "%s: the query's limits leave room for %s of %s model calls",
            step,
            started,
            planned,
        )
        record_degradation(
            step,
            f"query_limit: {planned - started} of {planned} calls not started",
            UsageLimitExceededError.__name__,
        )

    @classmethod
    def _stopped_by_limits(cls, step: str, error: BaseException) -> bool:
        """Whether ``error`` is the query's limits refusing a call of
        ``step`` (``UsageLimitExceededError``: it was not sent), then
        recorded as the step's limit stop (``_record_limit_stop``): a call
        planned to fit whose built prompt does not (the meter estimates the
        whole prompt, a plan its pieces) is left out as one that did not
        fit, not failed."""
        if not isinstance(error, UsageLimitExceededError):
            return False
        cls._record_limit_stop(step, 0, 1)
        return True

    @final
    def json_answers(
        self,
        *,
        answer_keys: tuple[str, ...] = (),
        schema: type[BaseModel] | None = None,
    ) -> FixingJsonOutputParser:
        """The reader of one of the strategy's JSON prompts' answers
        (``create_json_output_parser``: every model family's JSON, then one
        repair by ``models.roles.fixing``), built once per strategy and
        spec. What it still cannot read raises ``OutputParserException``,
        which the strategy records as a degraded step."""
        readers: dict[Any, FixingJsonOutputParser] = self.__dict__.setdefault(
            "_json_answers", {}
        )
        key = (answer_keys, schema)
        if (reader := readers.get(key)) is None:
            reader = readers[key] = create_json_output_parser(
                self.providers.llm_factory,
                self.config.model_id(ModelRole.FIXING),
                answer_keys=answer_keys,
                schema=schema,
            )
        return reader

    def query_language(self, query: SearchQuery) -> str:
        """The language (its name, ``"Korean"``) the strategy's own prompts
        write in (follow-up queries, intermediate answers, map points): the
        query's ``query_language``, which the chain sets to the index
        language whatever answer language was requested
        (``query_processing.query_language``), else the index language
        (``index_language``), so its searches match the indexed text."""
        language = query.metadata.get("query_language")
        if isinstance(language, str) and language:
            return language
        return language_name(index_language(self.config))

    def filtered_index_prefixes(self, strategy: SearchStrategy) -> list[str] | None:
        """The document indexes ``strategy``'s searches apply the caller's
        filters to, which a filter key must be declared on
        (``GraphRAGChain`` checks it): a key on an index the strategy never
        reads is dropped there, and the query ran unfiltered. ``None`` (the
        default): every index of the document retriever."""
        return None

    def reserved_filter_keys(self, strategy: SearchStrategy) -> frozenset[str]:
        """The filter keys ``strategy`` scopes its searches by with values a
        caller value cannot be intersected with (a range, a browse from the
        roots, or a list on a multi-valued field such as ``community_ids``,
        where a unit in a caller's community and a scope's one passes both
        filters but the intersection of the two lists may be empty), which
        ``GraphRAGChain`` therefore refuses. None by default:
        the id keys a strategy scopes (``SCOPED_FILTER_KEYS``) are
        intersected with the caller's values instead (``scope_filters``)."""
        return frozenset()

    def filter_delegates(
        self, strategy: SearchStrategy, artifacts: Collection[IndexArtifact] | None
    ) -> tuple[SearchStrategy, ...]:
        """The strategies that may run ``strategy``'s query in its place on
        a namespace holding ``artifacts`` (``None``: unknown), whose filter
        keys ``GraphRAGChain`` checks too, so a filter one of them would drop
        is refused. None by default; ``structured`` names its fallback."""
        return ()

    def filtered_retrievers(
        self, strategy: SearchStrategy
    ) -> list[BaseGraphRAGRetriever]:
        """The retrievers ``strategy``'s searches apply the caller's filters
        to (``GraphRAGChain`` checks the keys against them). By default every
        one the strategy holds."""
        return list(self.retrievers.values())

    def _built_prefixes(self, *prefixes: str) -> list[str]:
        """The ``prefixes`` the configured pipeline builds."""
        return [p for p in configured_index_prefixes(self.config) if p in prefixes]

    async def _claims_index_exists(self, suffix: str | None) -> bool:
        """Whether the namespace's claims index exists (or the store cannot
        tell). A namespace whose claim extraction found no claim holds none:
        a search of it would WARN of a missing index on every query (local's
        claims section, simple's sweep). Asked until the index is found,
        then remembered per suffix."""
        found: set[str | None] = self.__dict__.setdefault("_claims_indexes", set())
        if suffix in found or self.document_retriever is None:
            return True
        prefix = self.config.indexing.opensearch.claims_index_prefix
        exists = await self.document_retriever.ahas_index(prefix, suffix)
        if exists is False:
            logger.debug("No claims index for suffix '%s': no claims to read", suffix)
            return False
        if exists:
            found.add(suffix)
        return True

    def _summary_unfiltered_keys(self, query: SearchQuery) -> list[str]:
        """The caller's filter keys the text units declare and the summary
        tree's index does not (``community_ids``, ``source_kinds``): the
        retriever would drop them there and return summaries the filter
        keeps out of the text units, so a strategy reading both (``tree``,
        ``simple``) leaves the summaries out instead (fail-closed). A key
        the text units do not declare either (an entity's ``type``) leaves
        both unfiltered alike, so it skips no summary."""
        retriever = self.document_retriever
        if not query.filters or retriever is None:
            return []
        o = self.config.indexing.opensearch
        summaries = retriever.filter_fields_for([o.summary_nodes_index_prefix])
        units = retriever.filter_fields_for([o.text_units_index_prefix])
        if summaries is None or units is None:
            return []
        return sorted(
            key
            for key in query.filters
            if units.declares(key) and not summaries.declares(key)
        )

    def _reads_artifact(self, query: SearchQuery, artifact: IndexArtifact) -> bool:
        """Whether ``query``'s searches read the optional index ``artifact``
        (claims, the relationship vectors, the reports): a run of the config
        builds it and the queried namespace holds it
        (``readable_artifacts``, from the held artifacts the chain sets)."""
        return artifact in readable_artifacts(
            self.config, held_artifacts_of(query.metadata)
        )

    @property
    def graph_retriever(self) -> BaseGraphRAGRetriever | None:
        """The retriever bound to the GRAPH role (graph traversal/expansion)."""
        return self.retrievers.get(RetrieverRole.GRAPH.value)

    @property
    def document_retriever(self) -> BaseGraphRAGRetriever | None:
        """The retriever bound to the DOCUMENT role (vector/lexical lookup)."""
        return self.retrievers.get(RetrieverRole.DOCUMENT.value)

    async def _safe_aretrieve(
        self,
        retriever: BaseGraphRAGRetriever,
        query: SearchQuery,
        label: str,
        failures: list[Exception] | None = None,
        *,
        step: str = DegradationStep.RETRIEVAL,
        unresolved: bool = False,
    ) -> list[RetrievalResult]:
        """Run one sub-retrieval, re-raising fatal errors and degrading the rest.

        The single place a strategy decides whether a retrieval failure is
        surfaced or absorbed: fatal errors (an unreachable, hung or overloaded
        store, denied or invalid requests, a model call that cannot succeed:
        see `is_fatal_retrieval_error`) propagate so a broken deployment is not
        reported as "no results"; anything else (one request the store failed)
        is logged under ``label`` and degrades to an empty list so one failing
        section does not sink the whole search. An absorbed failure is
        recorded as ``step`` in the query's degradation ledger
        (``record_degradation``; ``unresolved``: as a lineage read the answer
        does not cite with); ``failures`` also collects it, and the requests
        the retriever failed and answered with nothing (a store's HTTP 500 on
        one index), for a caller that must not keep a degraded result.
        """
        # The one kg_rag.retrieve span that is a retrieval in the GenAI
        # convention's sense (the filter check and the edge read are not).
        with observability.span(
            "kg_rag.retrieve",
            {
                GEN_AI_OPERATION_NAME: GEN_AI_OPERATION_RETRIEVAL,
                GEN_AI_RETRIEVAL_TOP_K: query.top_k,
            },
            retriever=type(retriever).__name__,
            label=label,
            search_type=query.search_type,
            top_k=query.top_k,
        ) as span:
            try:
                with reading_for(step, unresolved=unresolved, failures=failures):
                    results = await retriever.aretrieve(query)
            except Exception as e:
                if is_fatal_retrieval_error(e):
                    raise
                log_error(
                    logger,
                    logging.ERROR,
                    "%s: %s failed (degrading to empty results): %s",
                    type(self).__name__,
                    label,
                    error=e,
                )
                span.record_exception(e)
                span.set_attributes({"kg_rag.degraded": True, "kg_rag.hits": 0})
                record_degradation(step, label, e, unresolved=unresolved)
                if failures is not None:
                    failures.append(e)
                return []
            # Hit counts and source ids only: never the retrieved text.
            if observability.is_enabled():
                span.set_attributes(_retrieval_attributes(results))
                if observability.content_policy().capture_content:
                    span.set_attribute(
                        GEN_AI_RETRIEVAL_DOCUMENTS, _retrieved_documents(results)
                    )
            return results

    async def _fetch_by_ids(
        self,
        retriever: BaseGraphRAGRetriever,
        query: SearchQuery,
        label: str,
        *,
        key: str = "id",
        failures: list[Exception] | None = None,
        step: str = DegradationStep.RETRIEVAL,
        unresolved: bool = False,
    ) -> list[RetrievalResult]:
        """``query``, a fetch by id (no text, ``filters[key]`` listing the
        ids; ``key`` a field each hit holds one value of, ``id`` by default),
        through ``_safe_aretrieve`` in the batches of ``fetch_by_ids``, at
        most ``search.max_concurrency`` at once. The hits come back batch
        after batch, each id once (a repeated id would be asked, and
        returned, by two batches).
        ``failures`` collects the errors of the batches that failed; each is
        recorded as ``step`` (``_safe_aretrieve``)."""
        parts = await fetch_by_ids(
            retriever,
            query,
            (query.filters or {}).get(key) or (),
            max_concurrency=self.config.search.max_concurrency,
            key=key,
            retrieve=lambda batch: self._safe_aretrieve(
                retriever,
                batch,
                label,
                failures,
                step=step,
                unresolved=unresolved,
            ),
        )
        return [hit for _, hits in parts for hit in hits]

    async def _findings_lineages(
        self,
        query: SearchQuery,
        results: Iterable[RetrievalResult],
        *,
        failures: list[Exception] | None = None,
    ) -> dict[str, dict[str, list[str]]]:
        """The lineage of each community report among ``results`` (by its
        ``source``) from its findings: the text units and documents of the
        entities and relationships they cite (``report_cited_records``,
        finding by finding), read by id in one fetch per index. A report
        that carries its lineage already (``findings_lineage``) is not read
        again. A report has none (and ``evidence_lineage`` keeps its
        community's membership) when it was stored without findings, they
        cite nothing, or none of the records they cite is stored any more (a
        removed record is skipped: its id may outlive it in a kept report).

        The records are read in the query's namespace (index prefix and
        suffix) without the caller's filters: they say what the report rests
        on, and the citation reads its units under the filters
        (``citations.aresolve_documents``), so a unit they exclude is never
        named. Read under the filters, a cited record of another document
        was missing, and the report fell back to its membership: the
        caller's documents, which its findings may not cite. ``failures``
        collects the errors of the reads that failed (those reports keep
        their membership); each is recorded as ``findings_lineage``, apart
        from the degraded steps (``citations_unresolved``) when the query's
        answers do not cite (``search.citations``): only its reported
        sources rest on the lineage then.

        A relationship is read from the relationships index, so only where
        the namespace holds it: in a namespace without it (GraphRAG alone,
        ``indexing.methodologies``) a report's lineage is that of the
        entities its findings cite. The graph store holds the edges, but no
        read by edge id."""
        lineages: dict[str, dict[str, list[str]]] = {}
        cited: dict[str, list[tuple[str, str]]] = {}
        for r in results:
            if r.retriever_type != SectionType.COMMUNITY.value or r.source is None:
                continue
            if (held := findings_lineage(r)) is not None:
                lineages[str(r.source)] = held
            elif records := report_cited_records(r.metadata or {}):
                cited[str(r.source)] = records
        cited = {k: v for k, v in cited.items() if k not in lineages}
        retriever = self.document_retriever
        if not cited or retriever is None:
            return lineages
        opensearch = self.config.indexing.opensearch
        prefixes = {DATASET_ENTITIES: opensearch.entities_index_prefix}
        if self._reads_artifact(query, IndexArtifact.RELATIONSHIP_VECTORS):
            prefixes[DATASET_RELATIONSHIPS] = opensearch.relationships_index_prefix
        wanted: dict[str, list[str]] = {dataset: [] for dataset in prefixes}
        for records in cited.values():
            for dataset, record_id in records:
                if dataset in wanted:
                    wanted[dataset].append(record_id)
        datasets = [d for d, ids in wanted.items() if ids]
        unresolved = not citations_enabled(
            self.config, query.metadata.get("search_strategy")
        )
        fetched = await gather_or_cancel(
            self._fetch_by_ids(
                retriever,
                SearchQuery(
                    query="",
                    search_type=SearchType.LEXICAL,
                    top_k=len(wanted[dataset]),
                    retrieval_multiplier=1,
                    index_prefixes=[prefixes[dataset]],
                    suffix=query.suffix,
                    filters={"id": list(dict.fromkeys(wanted[dataset]))},
                    source_fields=["id", "text_unit_ids", "document_ids"],
                ),
                "Report findings records",
                failures=failures,
                step=DegradationStep.FINDINGS_LINEAGE,
                unresolved=unresolved,
            )
            for dataset in datasets
        )
        stored: dict[tuple[str, str], dict[str, Any]] = {}
        for dataset, hits in zip(datasets, fetched, strict=True):
            for found in hits:
                metadata = found.metadata or {}
                found_id = metadata.get("id") or found.source
                if found_id is not None:
                    stored[(dataset, str(found_id))] = metadata
        for report, records in cited.items():
            items = [stored.get(record) or {} for record in records]
            units = merge_lineages(
                source_fields.listed(item, "text_unit_ids") for item in items
            )
            if units:
                lineages[report] = {
                    "text_unit_ids": units,
                    "document_ids": merge_lineages(
                        source_fields.listed(item, "document_ids") for item in items
                    ),
                }
        return lineages

    @staticmethod
    def _with_findings_lineages(
        results: list[RetrievalResult], lineages: Mapping[str, dict[str, list[str]]]
    ) -> list[RetrievalResult]:
        """``results`` with each community report ``lineages`` has a lineage
        for (``_findings_lineages``) carrying it (``findings_text_unit_ids``,
        ``findings_document_ids``): its citation names those units, as a key
        point written from it does, while its ``text_unit_ids`` stay its
        community's membership."""
        out: list[RetrievalResult] = []
        for result in results:
            lineage = (
                lineages.get(str(result.source))
                if result.retriever_type == SectionType.COMMUNITY.value
                else None
            )
            if lineage is None or findings_lineage(result) is not None:
                out.append(result)
                continue
            out.append(
                result.model_copy(
                    update={
                        "metadata": {
                            **(result.metadata or {}),
                            FINDINGS_TEXT_UNITS_FIELD: lineage["text_unit_ids"],
                            FINDINGS_DOCUMENTS_FIELD: lineage["document_ids"],
                        }
                    }
                )
            )
        return out

    async def _cite_report_findings(
        self,
        query: SearchQuery,
        results: list[RetrievalResult],
        *,
        failures: list[Exception] | None = None,
    ) -> list[RetrievalResult]:
        """``results`` with each community report's findings lineage read
        (``_findings_lineages``) and set (``_with_findings_lineages``)."""
        if not any(r.retriever_type == SectionType.COMMUNITY.value for r in results):
            return results
        lineages = await self._findings_lineages(query, results, failures=failures)
        return self._with_findings_lineages(results, lineages) if lineages else results

    async def _ids_passing(
        self,
        query: SearchQuery,
        prefix: str,
        ids: Iterable[str],
        filters: dict[str, Any],
        *,
        enough: int | None = None,
        checked: set[str] | None = None,
    ) -> set[str]:
        """The ``ids`` of ``prefix``'s index that pass ``filters``.

        Ids only come back, in batches one request can hold
        (``IndexLimits.id_batch_size``) of the ids not known yet. With ``enough`` the ids
        are counted in the order given and the check stops once ``enough`` of
        them passed: every id ranked above the ``enough``-th passing one is
        known, so a caller cutting the ranked ids to the passing ones keeps
        the right ones (an outcome memoized lower down cannot stand in for
        an unchecked id above it). Within a query (``query_scope``) each id's
        outcome is asked once (DRIFT's follow-ups check the same units).
        ``checked`` collects the ids whose outcome is known. A failed request
        ends the check with what passed so far (the caller treats the rest as
        failing: fail-closed) and marks the span degraded.
        """
        retriever = self.document_retriever
        ordered = list(dict.fromkeys(ids))
        passed: set[str] = set()
        if retriever is None or not ordered:
            return passed
        memo = current_query_scope()
        key = f"{_MEMO_PASSING}\n" + json.dumps(
            [prefix, query.suffix, filters], sort_keys=True, default=str
        )
        known: dict[str, bool] = memo.setdefault(key, {}) if memo is not None else {}
        batch = (await retriever.aindex_limits(prefix, query.suffix)).id_batch_size

        def note(outcomes: dict[str, bool]) -> None:
            if checked is not None:
                checked.update(outcomes)

        async def check(chunk: list[str]) -> bool:
            request = SearchQuery(
                query="",
                search_type=SearchType.LEXICAL,
                top_k=len(chunk),
                retrieval_multiplier=1,
                index_prefixes=[prefix],
                suffix=query.suffix,
                filters={**filters, "id": chunk},
                source_fields=[],
            )
            try:
                found = {str(h.source) for h in await retriever.aretrieve(request)}
            except Exception as e:
                if is_fatal_retrieval_error(e):
                    raise
                log_error(
                    logger,
                    logging.WARNING,
                    "%s: the attribute filter check on '%s' failed; what it "
                    "could not check counts as failing: %s",
                    type(self).__name__,
                    prefix,
                    error=e,
                )
                span.record_exception(e)
                span.set_attributes({"kg_rag.degraded": True})
                record_degradation(
                    DegradationStep.RETRIEVAL, f"Attribute filter check ({prefix})", e
                )
                return False
            outcomes = {i: i in found for i in chunk}
            known.update(outcomes)
            note(outcomes)
            return True

        with observability.span(
            "kg_rag.retrieve",
            retriever=type(retriever).__name__,
            label="Attribute filter check",
            index=prefix,
        ) as span:
            # ``scan`` gathers the next unknown ids; ``position`` counts the
            # outcomes in rank order up to the last id asked (each id is
            # visited once by each: no rescan of the rest per batch).
            position = scan = 0
            while position < len(ordered):
                unknown: list[str] = []
                last = len(ordered) - 1
                while scan < len(ordered) and len(unknown) < batch:
                    if ordered[scan] not in known:
                        unknown.append(ordered[scan])
                        last = scan
                    scan += 1
                if unknown and not await check(unknown):
                    break
                if not unknown:
                    last = len(ordered) - 1
                # Count in rank order up to the last id known now.
                while position <= last:
                    vertex = ordered[position]
                    position += 1
                    note({vertex: known[vertex]})
                    if known[vertex]:
                        passed.add(vertex)
                        if enough is not None and len(passed) >= enough:
                            return passed
        return passed

    def _text_unit_filters(self, filters: dict[str, Any] | None) -> dict[str, Any]:
        """The keys of ``filters`` that narrow the text units (every key the
        text-units index declares but ``id``, which ``_ids_allowed`` applies):
        document filters, ``n_tokens`` ranges and the like. Declared by the
        document retriever, which may be another backend's; one without a
        schema declares every key."""
        keys = {k: v for k, v in (filters or {}).items() if k != "id"}
        documents = self.document_retriever
        if not keys or documents is None:
            return keys
        declared = documents.filter_fields_for(
            [self.config.indexing.opensearch.text_units_index_prefix]
        )
        return {
            k: v for k, v in keys.items() if declared is None or declared.declares(k)
        }

    @staticmethod
    def _ids_allowed(filters: dict[str, Any] | None, ids: list[str]) -> list[str]:
        """``ids`` (in order) a caller ``id`` filter allows, as the fetch by
        id intersects them (``scope_filters``); all of them without one."""
        if not filters or "id" not in filters:
            return ids
        allowed: list[str] = (scope_filters({"id": filters["id"]}, id=ids) or {})["id"]
        return allowed

    async def _passing_ranked_units(
        self, query: SearchQuery, ranked: list[str], quota: int
    ) -> list[str]:
        """The first ``quota`` of ``ranked`` text unit ids that pass the
        caller's filters, in rank order.

        Cutting the ranked ids to the quota before a filtered fetch left the
        slots of failing ids empty; fetching every ranked unit's content to
        cut afterwards cost a hub's whole lineage. Under a filter on text
        units, an ids-only check walks the ranked ids until ``quota`` pass,
        and only those are fetched with their content.
        """
        # Not in the quota: ids the fetch removes.
        ranked = self._ids_allowed(query.filters, ranked)
        filters = self._text_unit_filters(query.filters)
        if not filters:
            return ranked[:quota]
        passed = await self._ids_passing(
            query,
            self.config.indexing.opensearch.text_units_index_prefix,
            ranked,
            filters,
            enough=quota,
        )
        return [unit for unit in ranked if unit in passed][:quota]

    def _graph_unapplied_filters(self, query: SearchQuery) -> dict[str, Any]:
        """The caller filters a graph walk cannot apply to the entities it
        reaches but the entities index can: the document filters (vertices
        hold none, ``document_filters``) and the entity keys the graph does
        not store (``name.keyword``, ``attributes.<path>``), which the graph
        drops (``_scope_filters_to_label``). Without schemas to compare (a
        custom backend's ``filter_fields`` is ``None``), the document
        filters only."""
        unapplied = document_filters(query.filters)
        graph, documents = self.graph_retriever, self.document_retriever
        if not query.filters or graph is None or documents is None:
            return unapplied
        if (graph_fields := graph.filter_fields()) is None:
            return unapplied
        entity_fields = documents.filter_fields_for(
            [self.config.indexing.opensearch.entities_index_prefix]
        )
        if entity_fields is None:
            return unapplied
        for key, value in query.filters.items():
            if entity_fields.declares(key) and not graph_fields.declares(key):
                unapplied[key] = value
        return unapplied

    async def _vouch_by_entities_index(
        self,
        query: SearchQuery,
        results: list[RetrievalResult],
        seeds: set[str],
        filters: dict[str, Any],
        *,
        seeds_pass: bool = False,
    ) -> list[RetrievalResult]:
        """Graph-expansion ``results`` without the vertices that do not pass
        ``filters`` (``_graph_unapplied_filters``) on the entities index.

        Graph vertices hold no document attribute (``document_filters``), so
        a graph store cannot apply one, nor an entity key it does not store.
        The entities index does: an entity document carries the filters of
        every document it comes from, so it passes when one of them does,
        and each vertex other than the ``seeds`` is checked there by id
        (``_ids_passing``). Those document values are unioned per key,
        though, so under two or more document keys an entity of two
        documents that each pass one key would pass while none passes both:
        its survivors are then also checked by their text units, each of
        which belongs to one document. Seeds, relationships and reports
        match each document key independently (see
        docs/concepts/scopes-and-namespaces.md). The seeds are checked for
        the entity keys: a seed need not have been found under them
        (LightRAG seeds the walk with the endpoints of the relationships it
        found, which hold no entity key), unless ``seeds_pass`` says they
        were.
        """
        o = self.config.indexing.opensearch
        others = [r for r in results if r.source not in seeds]
        passed = await self._ids_passing(
            query, o.entities_index_prefix, (str(r.source) for r in others), filters
        )
        if len(documents := document_filters(filters)) > 1:
            passed = await self._one_text_unit_passes(
                query,
                {
                    str(r.source): source_fields.listed(
                        r.metadata or {}, "text_unit_ids"
                    )
                    for r in others
                    if str(r.source) in passed
                },
                documents,
            )
        own = {k: v for k, v in filters.items() if k not in documents}
        if own and not seeds_pass:
            passed |= await self._ids_passing(
                query,
                o.entities_index_prefix,
                (str(r.source) for r in results if r.source in seeds),
                own,
            )
            kept = [r for r in results if str(r.source) in passed]
        else:
            kept = [r for r in results if r.source in seeds or str(r.source) in passed]
        if len(kept) < len(results):
            logger.debug(
                "Filters the graph cannot apply dropped %s of %s expanded entities",
                len(results) - len(kept),
                len(results),
            )
        return kept

    async def _one_text_unit_passes(
        self, query: SearchQuery, units: dict[str, list[str]], filters: dict[str, Any]
    ) -> set[str]:
        """The keys of ``units`` (an item's text unit ids) with a text unit
        that passes ``filters``.

        An entity or edge document unions its documents' values per key, so
        under two or more keys it can pass while no document passes them all;
        a text unit is one document's. All their units are checked at once.
        """
        if not units:
            return set()
        passed = await self._ids_passing(
            query,
            self.config.indexing.opensearch.text_units_index_prefix,
            (u for ids in units.values() for u in ids),
            filters,
        )
        return {key for key, ids in units.items() if passed.intersection(ids)}

    def _start_run(self, query: SearchQuery, label: SearchStrategy) -> StrategyRun:
        """The envelope of one ``asearch`` of ``query`` (``StrategyRun``):
        started now, with a new rerank trace."""
        return StrategyRun(query, label, self._new_rerank_trace())

    def _new_rerank_trace(self) -> RerankTrace:
        """The per-query rerank record ``asearch`` passes to ``_fuse_and_rerank``
        and reports as ``SearchResult.metadata["rerank"]``."""
        return self.hybrid_scorer.new_trace()

    async def _fuse_and_rerank(
        self,
        results_dict: dict[str, list[RetrievalResult]],
        *,
        rerank_trace: RerankTrace,
        **kwargs: Any,
    ) -> list[RetrievalResult]:
        """``HybridScorer.fuse_and_rerank_results`` off the event-loop thread.

        Reranking is a blocking model call (a Bedrock round trip by default),
        so running it inline would stall every other query on the loop. The
        rerank outcome is recorded on ``rerank_trace``, the calling query's own
        and required: a throwaway default would report the query as skipped
        while its rerank failed.
        """
        tracing = observability.is_enabled()
        with observability.span(
            "kg_rag.fusion",
            self._fusion_span_attributes(results_dict) if tracing else None,
        ) as span:
            # to_thread copies the context, so the rerank span nests here.
            results: list[RetrievalResult] = await asyncio.to_thread(
                self.hybrid_scorer.fuse_and_rerank_results,
                results_dict,
                rerank_trace=rerank_trace,
                **kwargs,
            )
            if tracing:
                span.set_attributes(
                    {
                        "kg_rag.results_out": len(results),
                        "kg_rag.rerank_status": rerank_trace.stages[-1].status.value,
                        "kg_rag.reranked": sum(
                            bool((r.metadata or {}).get(RERANKED)) for r in results
                        ),
                        # The fused (and reranked) order and its scores.
                        **_ranked_attributes(results),
                    }
                )
            return results

    def _fusion_span_attributes(
        self, results_dict: dict[str, list[RetrievalResult]]
    ) -> dict[str, Any]:
        return {
            "kg_rag.streams": sorted(results_dict),
            "kg_rag.results_in": sum(len(v) for v in results_dict.values()),
            "kg_rag.rerank_enabled": self.hybrid_scorer.rerank_model is not None,
        }

    def _per_type_quota(self, top_k: int) -> dict[str, int]:
        """Reserved fusion slots per section type for ``top_k``
        (``search.local_search.type_quota``).

        Shared by local search, DRIFT (whose iterations are local searches,
        as in MS GraphRAG), ppr and iterative, so one flat top_k cut cannot
        let a single section type crowd out the others.
        """
        return self.config.search.local_search.type_quota.slots(top_k)

    async def _expand_via_graph(
        self,
        query: SearchQuery,
        seed_entity_ids: list[str],
        *,
        seeds_pass: bool = False,
        seed_weights: dict[str, float] | None = None,
    ) -> list[RetrievalResult]:
        """Expand seed entities through the graph (GraphRAG local and LightRAG).

        Re-queries the GRAPH retriever pinned to the seed entity ids (an ``id``
        filter merged into the caller's filters). Under a document filter the
        graph cannot tell which edges a passing document states, so the walk
        runs over the relationships index instead
        (``_expand_over_passing_relationships``); without that index the
        graph walk stands, its entities checked against the entities index,
        as they are under an entity key the graph does not store
        (``name.keyword``, ``attributes.<path>``). ``seeds_pass``: the seeds
        were found under ``query.filters`` on the entities index (local's),
        so they are not checked again. ``seed_weights``: each seed's share of
        the walk's budget, in proportion (``seed_shares``); an even split
        without.
        """
        graph = self.graph_retriever
        if graph is None or not seed_entity_ids:
            return []
        if seed_weights is not None:
            query = query.model_copy(update={"seed_weights": seed_weights})
        seeds = {str(s) for s in seed_entity_ids}
        filtered = bool(document_filters(query.filters))
        if (
            filtered
            and self.document_retriever is not None
            and self._reads_artifact(query, IndexArtifact.RELATIONSHIP_VECTORS)
        ):
            walked = await self._expand_over_passing_relationships(
                query, list(dict.fromkeys(str(s) for s in seed_entity_ids))
            )
            if walked is not None:
                return walked
        search_query = query.model_copy(deep=True)
        search_query.filters = (search_query.filters or {}).copy()
        # The graph reads ``id`` as the seeds to walk from: a caller's ``id``
        # (whose entities the seeds already are) applies to what it reached.
        caller_ids = search_query.filters.pop("id", None)
        search_query.filters["id"] = seed_entity_ids
        expanded = await self._safe_aretrieve(graph, search_query, "graph expansion")
        if caller_ids is not None:
            passing = scope_filters({"id": caller_ids}, id=[r.source for r in expanded])
            kept = set((passing or {})["id"])
            expanded = [r for r in expanded if r.source in kept]
        if unapplied := self._graph_unapplied_filters(query):
            expanded = await self._vouch_by_entities_index(
                query, expanded, seeds, unapplied, seeds_pass=seeds_pass
            )
        return expanded

    async def _expand_over_passing_relationships(
        self, query: SearchQuery, seeds: list[str]
    ) -> list[RetrievalResult] | None:
        """Graph expansion under a document filter: a breadth-first walk from
        the seeds over the relationships the filter passes.

        The graph walk crossed every edge, and its per-vertex neighbour cap
        and cut ran before any check, so on a hub it spent its budget on
        what only excluded documents state (a 1,522-degree hub kept 0-4
        entities where an index of the passing documents alone keeps 10).
        Each hop instead asks the relationships index for the passing edges
        incident to the frontier (``_incident_relationships``: best first by
        rank, weight and id); under two or more keys an edge also needs one
        passing document, by its text units. The walk keeps the graph walk's
        bounds: ``max_hops``, ``max_results_per_hop`` new neighbours per
        vertex a hop and ``top_k * retrieval_multiplier *
        traversal_fetch_multiplier`` vertices split across the seeds: each
        seed reaches at most its share (rounded up, so the shares and no
        global cap bound the total), so a hub seed cannot use up the others'.
        A hop asks only the vertices whose seed is still short of its share.
        Edges back to a vertex already reached are left out by the store
        (``exclude`` on the other endpoint), so they cannot fill a page. A
        page that comes back full holds the busiest vertices' best edges
        only: the vertices still open are then asked together once more at
        the full end, and if that page is full too, each on its own, in
        waves of ``search.max_concurrency``, for what its wave may still
        take (two requests a hop; one more when a page is full; one per
        vertex still open when the next is full too). The reached
        entities are read from the entities index under the caller's
        filters (a vertex filter such as ``type`` keeps only its entities,
        the walk goes through the others; so does a caller ``id``, and the
        edges are asked without the caller's ``id``/``source_id``/
        ``target_id``, as the graph walk crosses them; the walk stops once
        it has reached every id a caller ``id`` lists), scored by distance
        and importance as the graph walk does (``degree`` reads as
        ``rank``: the index holds no degree), and cut to ``top_k * retrieval_multiplier``; ``Path:``
        follows the walk.

        ``None`` when the relationships index is missing at query time: the
        caller falls back to the graph walk. ``query.max_hops`` overrides
        ``max_hops``.
        """
        retriever = self.document_retriever
        assert retriever is not None  # the caller walks the graph without one
        o = self.config.indexing.opensearch
        expansion = self.config.search.graph_expansion
        filters = document_filters(query.filters)
        limit = query.top_k * query.retrieval_multiplier
        shares = seed_shares(query, expansion.traversal_fetch_multiplier, seeds)
        # Text units only decide an edge under two or more keys.
        fields = [
            f for f in _WALK_EDGE_FIELDS if len(filters) > 1 or f != "text_unit_ids"
        ]
        # The edges walked through: not under the caller's id keys, which
        # the graph walk applies to what it reached only (the entity read
        # below keeps them).
        through = query.model_copy(
            update={
                "filters": {
                    k: v
                    for k, v in (query.filters or {}).items()
                    if k not in SCOPED_FILTER_KEYS
                }
            }
        )
        parent: dict[str, str | None] = dict.fromkeys(seeds)
        # A caller id list: the entity read below keeps only those ids, and
        # a vertex's path is fixed once reached, so once every listed id is
        # reached the rest of the walk cannot change the result.
        caller_ids = (query.filters or {}).get("id")
        wanted = (
            {str(v) for v in caller_ids}
            if isinstance(caller_ids, list)
            else {str(caller_ids)} if isinstance(caller_ids, str | int) else None
        )

        def all_wanted_reached() -> bool:
            return wanted is not None and wanted.issubset(parent)

        root = {seed: seed for seed in seeds}
        taken = dict.fromkeys(seeds, 0)
        names: dict[str, str] = {}
        frontier = list(seeds)
        per_vertex: dict[str, int] = {}  # new neighbours per vertex this hop

        def needed(vertex: str) -> int:
            """How many more neighbours ``vertex`` may take this hop."""
            return min(
                expansion.max_results_per_hop - per_vertex.get(vertex, 0),
                shares[root[vertex]] - taken[root[vertex]],
            )

        def open_(vertex: str) -> bool:
            return needed(vertex) > 0

        def still_open(vertices: list[str]) -> list[str]:
            """The ``vertices`` still open; none once every wanted id is
            reached (the rest of the walk cannot change the result)."""
            if all_wanted_reached():
                return []
            return [vertex for vertex in vertices if open_(vertex)]

        def take(edges: list[RetrievalResult], asked: set[str]) -> None:
            """Walk ``edges`` from the ``asked`` vertices."""
            for edge in edges:
                metadata = edge.metadata or {}
                ends = (
                    (str(metadata.get("source_id")), metadata.get("source_name")),
                    (str(metadata.get("target_id")), metadata.get("target_name")),
                )
                for (vertex, _), (other, _) in (ends, ends[::-1]):
                    if vertex not in asked or other in parent or not open_(vertex):
                        continue
                    parent[other], root[other] = vertex, root[vertex]
                    taken[root[vertex]] += 1
                    per_vertex[vertex] = per_vertex.get(vertex, 0) + 1
                    reached.append(other)
                for vertex, name in ends:
                    if name:
                        names.setdefault(vertex, str(name))

        async def passing(
            vertices: list[str],
            size: int | None = None,
            ends: tuple[str, ...] = _ENDPOINTS,
        ) -> tuple[list[RetrievalResult], tuple[str, ...], Counter[tuple[str, str]]]:
            """The passing edges incident to ``vertices`` at the ``ends``
            named, the ends whose page came back full and how many edges of
            each (end, vertex) the check under two or more keys dropped
            (they come back on the vertex's next page)."""
            # An edge back to a vertex already reached adds nothing: left out
            # by the store, so such edges cannot fill a page.
            edges, full = await self._incident_relationships(
                through, vertices, fields, size, ends, away_from=list(parent)
            )
            dropped: Counter[tuple[str, str]] = Counter()
            if len(filters) > 1 and edges:
                kept = await self._edges_one_document_passes(query, edges, filters)
                ids = {self._relationship_identity(e) for e in kept}
                dropped.update(
                    (end, str((e.metadata or {}).get(end)))
                    for e in edges
                    if self._relationship_identity(e) not in ids
                    for end in ends
                )
                edges = kept
            return edges, full, dropped

        for hop in range(query.max_hops or expansion.max_hops):
            per_vertex.clear()
            # Only the vertices whose seed is still short of its share.
            frontier = [vertex for vertex in frontier if open_(vertex)]
            # Hop 0 always asks: an empty first page checks for the index.
            if not frontier or (hop and all_wanted_reached()):
                break
            reached: list[str] = []
            edges, full, dropped = await passing(frontier)
            if hop == 0 and not edges:
                exists = await retriever.ahas_index(
                    o.relationships_index_prefix, query.suffix
                )
                if exists is False:
                    logger.warning(
                        "%s: no relationships index for suffix '%s'; graph "
                        "expansion under document filters walks the graph",
                        type(self).__name__,
                        query.suffix,
                    )
                    return None
            take(edges, set(frontier))
            open_vertices = still_open(frontier)
            if full and open_vertices:
                # A full page held the busiest vertices' best edges only. The
                # vertices still open are asked again together at the full
                # ends: with the reached vertices left out, that page holds
                # new edges only.
                edges, full, more = await passing(open_vertices, None, full)
                dropped |= more  # the same edges come back: the larger count
                take(edges, set(open_vertices))
                open_vertices = still_open(open_vertices)
            if full and open_vertices:
                # Full again: each vertex still open is asked on its own, in
                # waves of search.max_concurrency. Asked at once, the requests
                # share their neighbours and the first to take one keeps it,
                # so each asks for what its wave may still take, plus its
                # edges the check dropped (they come back). A wave leaves out
                # what the waves before it reached, so it asks for less than
                # all the open seeds' room (which a request on its own got).
                step = self.config.search.max_concurrency
                for start in range(0, len(open_vertices), step):
                    wave = still_open(open_vertices[start : start + step])
                    if not wave:
                        continue
                    room = sum(needed(v) for v in wave)
                    pages = await gather_or_cancel(
                        passing(
                            [v],
                            # At most a page (_incident_relationships).
                            max(dropped[e, v] for e in full) + room,
                            full,
                        )
                        for v in wave
                    )
                    for vertex, (edges, _, _) in zip(wave, pages, strict=True):
                        take(edges, {vertex})
            frontier = reached
        # The seeds first, then by distance: the order the walk reached them.
        reached_ids = list(parent)
        entities = await self._fetch_by_ids(
            retriever,
            SearchQuery(
                query="",
                search_type=SearchType.LEXICAL,
                top_k=len(reached_ids),
                retrieval_multiplier=1,
                index_prefixes=[o.entities_index_prefix],
                suffix=query.suffix,
                filters=self._scoped_filters(query, id=reached_ids),
            ),
            "Filtered graph expansion entities",
        )
        seed_set = set(seeds)
        if len(filters) > 1:
            # The read applied each key on its own (an entity unions its
            # documents' values, as an edge does): one document must pass all.
            vouched = await self._one_text_unit_passes(
                query,
                {
                    str(e.source): source_fields.listed(
                        e.metadata or {}, "text_unit_ids"
                    )
                    for e in entities
                    if str(e.source) not in seed_set
                },
                filters,
            )
            entities = [e for e in entities if str(e.source) in seed_set | vouched]
        with_importance = expansion.entity_importance_source != "none"

        def importance(result: RetrievalResult) -> float | None:
            return (
                safe_float_parse((result.metadata or {}).get("rank"))
                if with_importance
                else None
            )

        top = max((importance(r) or 0.0 for r in entities), default=0.0)
        results: list[RetrievalResult] = []
        for entity in entities:
            vertex = str(entity.source)
            if vertex not in parent:
                continue
            chain: list[str] = []
            current: str | None = vertex
            while current is not None:
                chain.append(current)
                current = parent[current]
            metadata = entity.metadata or {}
            path = [
                (
                    str(metadata.get("name") or names.get(v, v))
                    if v == vertex
                    else names.get(v, v)
                )
                for v in reversed(chain)
            ]
            raw = importance(entity)
            results.append(
                entity.model_copy(
                    update={
                        "content": entity_content(metadata, path),
                        "score": graph_relevance(
                            len(chain),
                            raw / top if raw is not None and top > 0 else 0.5,
                        ),
                        "retriever_type": SectionType.ENTITY,
                    }
                )
            )
        return rank_expanded(results, seed_set, limit)

    async def _neighbourhood_edges(
        self, query: SearchQuery, vertex_ids: Iterable[str], per_vertex: int
    ) -> list[GraphEdge]:
        """The relationships between two of ``vertex_ids`` (entity ids), each
        vertex contributing at most its first ``per_vertex`` by id
        (``BaseGraphRAGRetriever.aneighbourhood_edges``), for a PPR over a
        neighbourhood the expansion reached (docs/design.md §6.4).

        Under a document filter the graph cannot tell which edges a passing
        document states, so they are read from the relationships index, as
        the filtered walk reads them (``_indexed_neighbourhood_edges``); so
        they are too from a graph that scans every incident edge of a vertex
        (``scans_incident_edges``: Neptune, where a hub of 20k edges took
        0.4 s), where both endpoints in one terms query cost the index no
        such scan; otherwise from the graph, and from the index when the
        graph retriever cannot tell (``None``). The caller's ``id``/
        ``source_id``/``target_id`` filters are not applied to the edges
        (they applied to the vertices already). A failure that is not fatal
        degrades to no edges (logged); a fatal one raises.
        """
        ids = list(dict.fromkeys(str(v) for v in vertex_ids if v))
        if len(ids) < 2 or per_vertex < 1:
            return []
        through = query.model_copy(
            update={
                "filters": {
                    k: v
                    for k, v in (query.filters or {}).items()
                    if k not in SCOPED_FILTER_KEYS
                }
                or None
            }
        )
        indexed = self.document_retriever is not None and self._reads_artifact(
            query, IndexArtifact.RELATIONSHIP_VECTORS
        )
        graph = self.graph_retriever
        if indexed and (
            document_filters(query.filters)
            or bool(getattr(graph, "scans_incident_edges", False))
        ):
            edges = await self._indexed_neighbourhood_edges(through, ids, per_vertex)
            if edges is not None:
                return edges
        if graph is not None:
            with observability.span(
                "kg_rag.retrieve",
                retriever=type(graph).__name__,
                label="Neighbourhood edges",
            ) as span:
                try:
                    found = await graph.aneighbourhood_edges(
                        ids, through, per_vertex=per_vertex
                    )
                except Exception as e:
                    if is_fatal_retrieval_error(e):
                        raise
                    log_error(
                        logger,
                        logging.ERROR,
                        "%s: neighbourhood edges failed (degrading to none): %s",
                        type(self).__name__,
                        error=e,
                    )
                    span.record_exception(e)
                    span.set_attributes({"kg_rag.degraded": True})
                    record_degradation(
                        DegradationStep.RETRIEVAL, "Neighbourhood edges", e
                    )
                    return []
                if found is not None:
                    span.set_attributes({"kg_rag.hits": len(found)})
                    return found
        if indexed:
            return (
                await self._indexed_neighbourhood_edges(through, ids, per_vertex) or []
            )
        return []

    async def _indexed_neighbourhood_edges(
        self, query: SearchQuery, ids: list[str], per_vertex: int
    ) -> list[GraphEdge] | None:
        """``_neighbourhood_edges`` from the relationships index, under the
        caller's filters: the edges between two of ``ids`` (their source in
        ``ids``, asked in batches of ``max_terms_count``, the target pinned
        to the set when the set fits one terms clause; past it the targets
        are kept in the set here), then each vertex's first ``per_vertex``
        by id (``cap_edges_per_vertex``), as the graph gives them; under two
        or more document keys an edge also needs one passing document (its
        text units). ``None`` when the index is missing at query time.

        Every edge within the set is read, in pages of the index's
        ``max_result_window`` (``SearchQuery.page_through``), up to two
        pages of ``_incident_fetch_limit`` per vertex (past that, a vertex
        keeps the best-ranked of its edges; logged at DEBUG): one request
        for most sets, where pages of ``max_query_size`` asked again in
        halves took one per crowded vertex."""
        retriever = self.document_retriever
        assert retriever is not None  # the caller checks
        prefix = self.config.indexing.opensearch.relationships_index_prefix
        documents = document_filters(query.filters)
        fields = [
            f
            for f in (*_WALK_EDGE_FIELDS, SOURCE_KINDS_FIELD)
            if len(documents) > 1 or f != "text_unit_ids"
        ]
        limits = await retriever.aindex_limits(prefix, query.suffix)
        within = (
            query.model_copy(
                update={"filters": scope_filters(query.filters, target_id=ids)}
            )
            if len(ids) <= limits.max_terms_count
            else query
        )
        bound = 2 * self._incident_fetch_limit() * len(ids)
        edges, full = await self._incident_relationships(
            within,
            ids,
            fields,
            size=bound,
            ends=("source_id",),
            warn_full=False,
            page_through=True,
        )
        if full:
            logger.debug(
                "Neighbourhood edges: %s entities have more than %s edges within "
                "the set; their lowest-ranked edges are left out",
                len(ids),
                bound,
            )
        if len(documents) > 1 and edges:
            edges = await self._edges_one_document_passes(query, edges, documents)
        if not edges and (await retriever.ahas_index(prefix, query.suffix)) is False:
            return None
        return cap_edges_per_vertex(
            (edge for hit in edges if (edge := _graph_edge(hit)) is not None),
            ids,
            per_vertex,
        )

    async def _edges_one_document_passes(
        self, query: SearchQuery, edges: list[RetrievalResult], filters: dict[str, Any]
    ) -> list[RetrievalResult]:
        """Of the ``edges`` the relationships index passed, those one document
        passes under every key: the index unions each key's values over an
        edge's documents, so under two or more keys an edge of a
        ``{category: x, grp: a}`` and a ``{category: y, grp: b}`` document
        passes ``category:x grp:b``. Checked by the edges' text units (one
        document each), as the entity check is."""
        vouched = await self._one_text_unit_passes(
            query,
            {
                self._relationship_identity(e): source_fields.listed(
                    e.metadata or {}, "text_unit_ids"
                )
                for e in edges
            },
            filters,
        )
        return [e for e in edges if self._relationship_identity(e) in vouched]

    def _incident_fetch_limit(self) -> int:
        """How many incident edges to request per endpoint side.

        Upstream's entity->incident-edge expansion has NO count limit — it fetches
        every edge touching the entity hits and lets the per-type TOKEN budget
        (DEFAULT_MAX_RELATION_TOKENS = 8000) do the trimming. An OpenSearch query
        cannot be unbounded, so ask for the largest page the retriever will
        actually grant (`opensearch.max_query_size`) rather than a larger constant
        the retriever would silently clamp. Applied per endpoint side, so up to
        ~2x that many edges reach the dedup, which keeps the token budget rather
        than a count the binding constraint, as upstream.
        """
        return self.config.indexing.opensearch.max_query_size

    @staticmethod
    def _relationship_identity(result: RetrievalResult) -> str:
        """The stored relationship's id (its content when it has none)."""
        metadata = result.metadata or {}
        return str(metadata.get("id") or result.source or result.content)

    async def _fetch_incident_relationships(
        self,
        query: SearchQuery,
        entity_ids: list[str],
        known_relationships: list[RetrievalResult] | None = None,
        bridge_first: bool = False,
    ) -> list[RetrievalResult]:
        """Every relationship incident to ``entity_ids``, deduped and ordered
        (``_incident_relationships``) without those the caller already holds
        (``known_relationships``, by relationship id), so an edge is not paid
        for twice. With ``bridge_first`` the edges whose BOTH endpoints are in
        ``entity_ids`` — the bridges that connect two retrieved entities,
        i.e. the hops of a multi-hop chain — come before edges that leave the
        set, and of those, the edges whose outside endpoint links more of
        the set come first (MS GraphRAG local's ``_filter_relationships``:
        its out-of-network "links" count, then the rank).
        """
        edges, _ = await self._incident_relationships(query, entity_ids)
        known = {self._relationship_identity(r) for r in known_relationships or []}
        edges = [e for e in edges if self._relationship_identity(e) not in known]
        if bridge_first:
            in_set = set(entity_ids)

            def ends(edge: RetrievalResult) -> tuple[str, str]:
                metadata = edge.metadata or {}
                return str(metadata.get("source_id")), str(metadata.get("target_id"))

            # An outside entity's links: the entities of the set it shares an
            # edge with (upstream counts the distinct other endpoints of its
            # out-of-network edges, which are those).
            links: dict[str, set[str]] = {}
            for edge in edges:
                source, target = ends(edge)
                if (source in in_set) != (target in in_set):
                    inside, outside = (
                        (source, target) if source in in_set else (target, source)
                    )
                    links.setdefault(outside, set()).add(inside)

            def order(edge: RetrievalResult) -> tuple[bool, int]:
                source, target = ends(edge)
                if source in in_set and target in in_set:
                    return False, 0
                outside = target if source in in_set else source
                return True, -len(links.get(outside, ()))

            # Stable: each group keeps the (rank, weight, id) order.
            edges.sort(key=order)
        return edges

    async def _incident_relationships(
        self,
        query: SearchQuery,
        entity_ids: list[str],
        source_fields: list[str] | None = None,
        size: int | None = None,
        ends: tuple[str, ...] = _ENDPOINTS,
        away_from: list[str] | None = None,
        warn_full: bool = True,
        page_through: bool = False,
    ) -> tuple[list[RetrievalResult], tuple[str, ...]]:
        """The relationships incident to ``entity_ids`` (only
        ``source_fields`` of each when given) at the ``ends`` named, at most
        ``size`` per end (``_incident_fetch_limit`` by default; never past
        the index's live ``max_result_window``), without those
        whose other endpoint is in ``away_from``, and the ends whose page came
        back full (the edges past it were dropped; a WARNING once a process
        says so unless ``warn_full`` is off, for a caller that asks again).
        With ``page_through`` a page is ``size`` edges, read in pages of the
        index's ``max_result_window`` (``SearchQuery.page_through``).

        The relationships index stores its endpoints as `source_id`/`target_id`
        keywords: both ends are one request (``SearchQuery.any_of``) of the
        two ends' pages together, but with ``away_from``, whose exclusion
        differs by end (one request per end). Edges are deduped by
        relationship id and ordered by `(rank, weight)` descending, as
        upstream LightRAG's `_find_most_related_edges_from_entities` does,
        then by id, so equal edges do not follow the order of the two
        requests. Within a query (``query_scope``) the same edges are asked
        once (DRIFT's follow-ups expand the same seeds); a concurrent caller
        waits for the request in flight (:func:`single_flight`). A failed
        request is not kept, nor shared: each waiter asks again.
        """
        retriever = self.document_retriever
        if not retriever or not entity_ids:
            return [], ()
        prefix = self.config.indexing.opensearch.relationships_index_prefix
        step = (await retriever.aindex_limits(prefix, query.suffix)).max_terms_count
        # One terms clause per list: past max_terms_count the store refuses
        # the query, so the vertices are asked in batches, each with its own
        # page. The exclusion only saves page room: past max_terms_count it
        # keeps the vertices reached last (it is in reach order), so edges
        # back to the others can take a page.
        batches = [entity_ids[i : i + step] for i in range(0, len(entity_ids), step)]
        away = list(away_from or ())[-step:]
        memo = current_query_scope()
        # What the requests send: the batches' and the kept exclusion's
        # values (the order matters only past max_terms_count, by what it
        # puts in which batch or keeps). Hashed: the vertices left out alone
        # run to megabytes a walk.
        key = f"{_MEMO_INCIDENT}\n" + compute_hash(
            json.dumps(
                [
                    query.suffix,
                    query.filters,
                    sorted(sorted(set(batch)) for batch in batches),
                    source_fields,
                    size,
                    ends,
                    sorted(set(away)),
                    page_through,
                ],
                sort_keys=True,
                default=str,
            ),
            length=64,
        )
        ask = functools.partial(
            self._ask_incident,
            query,
            batches,
            source_fields,
            size,
            ends,
            away,
            warn_full,
            page_through,
        )
        if memo is None:
            edges, full, _ = await ask()
            return edges, full

        async def whole() -> tuple[list[RetrievalResult], tuple[str, ...]]:
            edges, full, failed = await ask()
            if failed:
                raise _PartialEdges(edges, full)
            return edges, full

        # The query's other sub-searches share the ask in flight and its
        # later repeats; one a request of which failed is the caller's own
        # (each waiter asks again).
        try:
            edges, full = await single_flight(
                memo, key, whole, share_failure=False, keep=_always
            )
        except _PartialEdges as partial:
            edges, full = partial.edges, partial.full
        return list(edges), full

    async def _ask_incident(
        self,
        query: SearchQuery,
        batches: list[list[str]],
        source_fields: list[str] | None,
        size: int | None = None,
        ends: tuple[str, ...] = _ENDPOINTS,
        away_from: list[str] | None = None,
        warn_full: bool = True,
        page_through: bool = False,
    ) -> tuple[list[RetrievalResult], tuple[str, ...], bool]:
        """``_incident_relationships``' requests (one per batch of vertices,
        and per end with ``away_from``, at most ``search.max_concurrency``
        at once): the edges, the ends whose page came back full and whether
        a request failed."""
        retriever = self.document_retriever
        assert retriever is not None
        prefix = self.config.indexing.opensearch.relationships_index_prefix
        limits = await retriever.aindex_limits(prefix, query.suffix)
        # A page is judged full against the hits a search returns: the live
        # window may be below max_query_size.
        cap = min(self._incident_fetch_limit(), limits.max_result_window)
        page = (size or cap) if page_through else min(size or cap, cap)
        failures: list[Exception] = []
        # Every end in one request: an edge passes at either end. An
        # exclusion of the other end differs by end, so it takes one each.
        sides: tuple[tuple[str, ...], ...] = (
            (ends,) if len(ends) > 1 and not away_from else tuple((e,) for e in ends)
        )

        async def by_batch(
            side: tuple[str, ...], vertices: list[str]
        ) -> list[RetrievalResult]:
            only = side[0] if len(side) == 1 else None
            return await self._safe_aretrieve(
                retriever,
                SearchQuery(
                    query="",
                    search_type=SearchType.LEXICAL,
                    top_k=page * len(side),
                    index_prefixes=[prefix],
                    suffix=query.suffix,
                    filters=(
                        self._scoped_filters(query, **{only: vertices})
                        if only is not None
                        else self._scoped_filters(query)
                    ),
                    any_of=(
                        None if only is not None else [{end: vertices} for end in side]
                    ),
                    exclude=(
                        {_OTHER_END[only]: away_from}
                        if away_from and only is not None
                        else None
                    ),
                    source_fields=source_fields,
                    # Both ends' pages in one: past max_query_size, which
                    # sizes one end's.
                    page_through=page_through or only is None,
                ),
                f"Incident relationship retrieval ({'/'.join(side)})",
                failures,
            )

        pages = await gather_bounded(
            self.config.search.max_concurrency,
            (by_batch(side, batch) for side in sides for batch in batches),
        )
        by_side = [
            pages[i : i + len(batches)] for i in range(0, len(pages), len(batches))
        ]
        # A store that rejected the window was asked again with the live one
        # and returned that many hits: a page that size is full too.
        window = (await retriever.aindex_limits(prefix, query.suffix)).max_result_window
        if not page_through:
            cap, page = min(cap, window), min(page, window)
        # A text-less search is ordered by (rank, weight) server-side (the
        # retriever's importance sort), so a full page holds the best edges.
        # Still, the count cap bound and edges were dropped — upstream drops
        # none. Say so rather than let a silent truncation read as "all
        # edges".
        full = tuple(
            end
            for side, found in zip(sides, by_side, strict=True)
            if any(len(hits) >= page * len(side) for hits in found)
            for end in side
        )
        if full and page >= cap and warn_full and not page_through:  # not sized
            # A hub entity hits it on every query that matches it: a WARNING
            # once a process, DEBUG after.
            warn_once(
                logger,
                "incident_edge_page_cap",
                "Incident-edge fetch hit the %s-hit page cap; the lowest-ranked "
                "edges are dropped (upstream truncates by tokens only; repeats "
                "are logged at DEBUG)",
                page,
                then_debug=True,
            )

        # Dedup by relationship id, so an edge reachable from both of its
        # endpoints is carried once. Upstream dedups by the undirected endpoint
        # pair (`tuple(sorted(e))`) because its graph holds one edge per pair;
        # ours keeps typed, directed edges, and a pair key dropped every edge
        # between two entities but the first ("supplies" and "invoices" alike).
        deduped = list(
            {
                self._relationship_identity(r): r
                for found in by_side
                for hits in found
                for r in hits
            }.values()
        )

        def order(r: RetrievalResult) -> tuple[float, float, str]:
            metadata = r.metadata or {}
            return (
                -(safe_float_parse(metadata.get("rank")) or 0.0),
                -(safe_float_parse(metadata.get("weight")) or 0.0),
                self._relationship_identity(r),
            )

        # Upstream orders these by (rank, weight) descending — degree first, so the
        # hub edges that carry a multi-hop chain outrank incidental leaf edges.
        deduped.sort(key=order)
        return deduped, full, bool(failures)

    @staticmethod
    def _restore_rank(
        results: list[RetrievalResult], ranked_ids: list[str]
    ) -> list[RetrievalResult]:
        """``results`` of a fetch by id, in ``ranked_ids`` order.

        A fetch by id (``query=""``, LEXICAL, pure id filter) comes back in
        index order with no meaningful relevance score (typically 0.0), which
        would throw away the order the ids were selected in (graph support in
        local search, weighted polling in LightRAG). Re-impose it, and project
        it into ``score`` as a normalized descending value so the shared fusion
        and per-type-quota path (which sorts by score) preserves it instead of
        tie-breaking arbitrarily.
        """
        if not results or not ranked_ids:
            return results
        rank_of = {unit_id: i for i, unit_id in enumerate(ranked_ids)}
        fallback = len(ranked_ids)
        ordered = sorted(results, key=lambda r: rank_of.get(str(r.source), fallback))
        total = len(ordered)
        rescored: list[RetrievalResult] = []
        for position, result in enumerate(ordered):
            scored = result.model_copy()
            scored.score = (total - position) / total
            rescored.append(scored)
        return rescored

    @abstractmethod
    async def asearch(
        self, query: SearchQuery, config: RunnableConfig | None = None
    ) -> SearchResult:
        """Run the strategy for ``query``.

        ``config`` is the caller's LangChain ``RunnableConfig`` (callbacks,
        tags, metadata). Pass it to every LLM call the strategy makes, so the
        caller's callbacks see those calls nested under its run, rather than
        relying on implicit contextvar propagation, which LangChain documents
        only for async code.
        """

    @staticmethod
    def _get_ids(results: list[RetrievalResult], key: str) -> list[str]:
        """The distinct ``key`` ids of ``results``, in rank order (first seen).

        Not a ``set``: its order of str ids changes with ``PYTHONHASHSEED``,
        so every caller would have to sort to stay reproducible.
        """
        ids: dict[str, None] = {}
        for result in results:
            # OpenSearch hits carry the canonical id in `source` and only echo
            # metadata[key] when the indexed _source happens to include that
            # field; fall back to `source` so graph expansion still gets seeds
            # (matching local/drift candidate-entity resolution).
            value = result.metadata.get(key)
            if not value and key == "id" and result.source:
                value = result.source
            ids.update(dict.fromkeys(source_fields.id_list(value)))
        return list(ids)

    @staticmethod
    def _source_kinds_skip_reports(query: SearchQuery) -> bool:
        """Whether ``query`` filters ``source_kinds`` to fewer than every
        kind, which a community report cannot honour.

        A report carries no ``source_kinds``: it summarizes a community of
        entities, seed-only ones included, so under ``source_kinds:
        document`` it would bring seed-only facts into the answer (and
        under ``seed_graph`` document-only ones). The reports index does not
        declare the key, so the retriever would drop it there instead of
        filtering: local and DRIFT read no report then (``global``, which
        reads nothing else, refuses the key).
        """
        rule = kinds_rule(query.filters)
        return rule is not None and rule.narrows

    @staticmethod
    def _scoped_filters(query: SearchQuery, **scope: Any) -> dict[str, Any] | None:
        """Caller filters (``query.filters``) merged with sub-query scope filters.

        Strategies that build a fresh ``SearchQuery`` for a sub-retrieval must
        carry the caller's attribute filters through, or ``--filters`` is
        silently dropped on that path. Returns a new dict (never the
        caller's) or ``None`` when there is nothing to apply; see
        ``scope_filters``. Indexes have different fields, so the retrievers
        drop each caller key from the sub-queries whose index (or vertex
        label) lacks that field.
        """
        return scope_filters(query.filters, **scope)
