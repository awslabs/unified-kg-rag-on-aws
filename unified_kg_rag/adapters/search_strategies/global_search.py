# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""MS GraphRAG global search over a cut of the community hierarchy.

The reports of one cut (``community_depth``, see
``domain.ingestion.community_hierarchy``), or of a root-down dynamic
selection, are all mapped into scored key points in token-sized batches;
the ranked points, packed into a token budget, are the answer context.
"""

import asyncio
import functools
import json
import logging
import math
import re
import unicodedata
from typing import Any

from langchain_core.exceptions import ContextOverflowError, OutputParserException
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import Runnable, RunnableConfig
from pydantic import BaseModel

from unified_kg_rag.adapters.llm.chain_factory import setup_chain
from unified_kg_rag.adapters.llm.reachability import named_model_error
from unified_kg_rag.adapters.llm.retry import transient_error_predicate
from unified_kg_rag.adapters.retrieval.base import (
    BaseGraphRAGRetriever,
    BaseSearchStrategy,
    absorb_or_raise,
    evidence_lineage,
    record_degradation,
)
from unified_kg_rag.adapters.retrieval.hybrid_scorer import RerankTrace
from unified_kg_rag.adapters.retrieval.strategy_registry import register_strategy
from unified_kg_rag.adapters.store_errors import (
    is_bad_request,
    is_fatal_retrieval_error,
)
from unified_kg_rag.domain.ingestion.community_hierarchy import (
    CUT_FIELDS,
    coarser_cut_filter,
    cut_filter,
)
from unified_kg_rag.domain.ingestion.report_references import REPORT_OUTDATED_FIELD
from unified_kg_rag.domain.models import (
    Config,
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
from unified_kg_rag.domain.models.methodology import REPORT_READER_ARTIFACTS
from unified_kg_rag.domain.prompts import CommunityRelevancePrompt, GlobalMapPrompt
from unified_kg_rag.domain.prompts.retrieval import RELEVANCE_RATING_MAX
from unified_kg_rag.domain.retrieval.abstention import (
    NO_CONTEXT_REASON_KEY,
    REASON_NO_RELEVANT_REPORT,
    REASON_NO_REPORTS,
)
from unified_kg_rag.domain.retrieval.degradation import DegradationStep
from unified_kg_rag.domain.retrieval.filters import document_filters
from unified_kg_rag.domain.retrieval.index_prefixes import UNCOVERED_TEXT_UNITS_KEY
from unified_kg_rag.shared import (
    ConfigurationError,
    LanguageModelError,
    ModelOutputError,
    get_logger,
    observability,
)
from unified_kg_rag.shared.exceptions import (
    GraphRAGException,
    ModelError,
    filter_stop_of,
    has_own_text,
)
from unified_kg_rag.shared.logging import log_failure, warn_once
from unified_kg_rag.shared.utils import (
    parse_llm_flag,
    parse_llm_score,
    parse_model_object,
    safe_float_parse,
    text_digest,
)
from unified_kg_rag.shared.utils.concurrency import gather_bounded

logger = get_logger(__name__)


def _inherits_root_depth_default(retriever: BaseGraphRAGRetriever) -> bool:
    """Whether ``retriever`` leaves ``aholds_root_depth_reports`` at the base
    class's "cannot tell" default rather than answering for its store."""
    method = getattr(retriever, "aholds_root_depth_reports", None)
    return (
        getattr(method, "__func__", method)
        is BaseGraphRAGRetriever.aholds_root_depth_reports
    )


# The source id of each ranked key point (``_KEY_POINTS_SOURCE_<rank>``).
_KEY_POINTS_SOURCE = "synthesized_key_points"


class _MapPoint:
    """A scored key point produced by the global-search map step.

    Lightweight value object (not a Pydantic model) so the map/filter/rank/pack
    plumbing stays internal to this adapter. ``batch`` is the index of the map
    batch that produced it (-1 when unknown); ``report_ids`` are the ids of
    the reports the map model says the point comes from (MS GraphRAG's
    ``[Data: Reports (ids)]``), as it wrote them; ``missing`` is its word that
    the point only says something is missing from the batch.
    """

    __slots__ = ("batch", "description", "missing", "report_ids", "score")

    def __init__(
        self,
        description: str,
        score: int,
        batch: int = -1,
        report_ids: list[str] | None = None,
        missing: bool = False,
    ) -> None:
        self.description = description
        self.score = score
        self.batch = batch
        self.report_ids = report_ids or []
        self.missing = missing


class _RelevanceRating(BaseModel):
    """The community rating's answer (``CommunityRelevancePrompt``): MS
    GraphRAG's ``{"reason": ..., "rating": 0-5}``; the reason is not read."""

    rating: float


# One key point as the map prompt asks for it, read without a JSON parser:
# its description runs to the ``", "score"`` that follows it, so a quote the
# model left unescaped inside it does not end it.
_MAP_POINT = re.compile(
    r'"description"\s*:\s*"(?P<description>.*?)"\s*,\s*"score"\s*:\s*'
    r'"?(?P<score>-?\d+(?:\.\d+)?)"?'
    r'(?:\s*,\s*"missing"\s*:\s*"?(?P<missing>\w+)"?)?'
    r'(?:\s*,\s*"report_ids"\s*:\s*\[(?P<ids>[^\]]*)\])?',
    re.DOTALL,
)
_REPORT_ID = re.compile(r"[^\s,\"']+")
# A number in a report id the map answer gives (``_credited``).
_ORDINAL = re.compile(r"\d+")


class _MapAnswer(BaseModel):
    """The map prompt's answer: its key points (each checked when read)."""

    points: list[Any]


def _json_string(body: str) -> str:
    """A JSON string's ``body`` decoded, or as written when it does not
    decode."""
    try:
        decoded = json.loads(f'"{body}"', strict=False)
    except ValueError:
        return body.replace('\\"', '"')
    return decoded if isinstance(decoded, str) else body


def _salvaged_map_payload(raw: str) -> dict[str, Any] | None:
    """The key points of map JSON broken by a quote left unescaped inside a
    description, read one by one (``_MAP_POINT``), as MS GraphRAG's
    ``json_repair`` recovers them; ``None`` when no point can be read."""
    points = [
        {
            "description": _json_string(m.group("description")),
            "score": m.group("score"),
            "missing": m.group("missing"),
            "report_ids": _REPORT_ID.findall(m.group("ids") or ""),
        }
        for m in _MAP_POINT.finditer(raw or "")
    ]
    return {"points": points} if points else None


def _unparsed_shape(raw: str) -> str:
    """What a map output that is not map JSON looks like, for the log: its
    length and the parser's complaint, never its text."""
    text = (raw or "").strip()
    if not text:
        return "empty"
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end <= start:
        return f"{len(text)} characters, no JSON object"
    try:
        parsed = json.loads(text[start : end + 1])
    except ValueError as e:
        return f"{len(text)} characters, {type(e).__name__}: {e}"
    return f"{len(text)} characters, a {type(parsed).__name__} without 'points'"


@register_strategy(
    SearchStrategy.GLOBAL,
    required_roles=(RetrieverRole.DOCUMENT,),
    required_artifacts=REPORT_READER_ARTIFACTS,
)
class GlobalSearchStrategy(BaseSearchStrategy):
    methodology = Methodology.GRAPHRAG

    @classmethod
    def fewest_model_calls(cls, config: Config) -> int:
        # One map call, after one rating call of dynamic selection.
        settings = config.search.global_search
        return int(settings.enable_map_reduce) + int(settings.use_dynamic_selection)

    def __init__(
        self,
        config: Config,
        retrievers: dict[str, BaseGraphRAGRetriever],
        **kwargs: Any,
    ) -> None:
        super().__init__(config, retrievers, **kwargs)
        self.global_search_config = config.search.global_search
        self.ignore_errors = config.processing.ignore_errors
        self.max_concurrency = config.search.max_concurrency

        factory = self.providers.llm_factory

        str_output_parser = StrOutputParser()
        # Built only for dynamic community selection, which rates reports.
        if self.global_search_config.use_dynamic_selection:
            self.community_relevance_scorer: Runnable[Any, Any] = setup_chain(
                factory=factory,
                model_id=self.config.model_id(ModelRole.COMMUNITY_RELEVANCE),
                prompt_class=CommunityRelevancePrompt,
                parser=str_output_parser,
                custom_prompts=config.custom_prompts,
                output_ceiling=config.search.output_ceilings.community_relevance,
            )
        # MAP step: rate community-report key points (0-100) for the query. Cheap
        # model by default since rating is cheap. StrOutputParser + a robust JSON
        # parse below keeps map output handling fault-tolerant.
        self.map_rater: Runnable[Any, Any] = setup_chain(
            factory=factory,
            model_id=self.config.model_id(ModelRole.GLOBAL_MAP),
            prompt_class=GlobalMapPrompt,
            parser=str_output_parser,
            custom_prompts=config.custom_prompts,
        )

    def filtered_index_prefixes(self, strategy: SearchStrategy) -> list[str]:
        # The reports, and with text_unit_slots their communities' text units.
        o = self.config.indexing.opensearch
        return [o.community_reports_index_prefix] + (
            [o.text_units_index_prefix]
            if self.global_search_config.text_unit_slots
            else []
        )

    def reserved_filter_keys(self, strategy: SearchStrategy) -> frozenset[str]:
        # The report selection's scope (the cut, or the dynamic browse's
        # depths and children) and the text units' communities.
        c = self.global_search_config
        keys = {"depth", "community_id"} if c.use_dynamic_selection else set(CUT_FIELDS)
        if c.text_unit_slots:
            keys.add("community_ids")
        return frozenset(keys)

    async def asearch(
        self, query: SearchQuery, config: RunnableConfig | None = None
    ) -> SearchResult:
        envelope = self._start_run(query, SearchStrategy.GLOBAL)
        rerank = envelope.rerank
        logger.info(
            "Global search started - query: %s ('%s')",
            text_digest(query.query),
            query.search_type.value,
        )
        # Per-query counts reported in the search metadata.
        stats: dict[str, Any] = {
            "global_community_depth": self.global_search_config.community_depth,
            "global_dynamic_selection": (
                self.global_search_config.use_dynamic_selection
            ),
            "global_level_capped": False,
        }
        if uncovered := query.metadata.get(UNCOVERED_TEXT_UNITS_KEY):
            # What the reports leave out of the namespace, so out of the answer.
            stats[UNCOVERED_TEXT_UNITS_KEY] = uncovered
        if self.global_search_config.use_dynamic_selection:
            reports = await self._select_dynamically(query, stats, config=config)
        else:
            reports = await self._cut_reports(query, stats)
        stats["global_selected_report_count"] = len(reports)
        if not reports:
            if not stats.get(
                "global_rated_report_count"
            ) and not await self._require_report_hierarchy(query):
                # Nothing to select from: a corpus too small for communities,
                # or one ingested without reports.
                stats[NO_CONTEXT_REASON_KEY] = REASON_NO_REPORTS
            logger.warning("No results found for query: %s", text_digest(query.query))

        results = reports
        no_relevant_points = False
        if reports and self.global_search_config.enable_map_reduce:
            results = await self._apply_map_reduce(
                reports, query, config=config, stats=stats
            )
            # Only a map phase that kept no key point empties a non-empty
            # input: the reports were read, so it is no failed retrieval.
            no_relevant_points = not results
            if no_relevant_points:
                stats[NO_CONTEXT_REASON_KEY] = REASON_NO_RELEVANT_REPORT

        if results and not self._was_map_reduce_applied(results):
            # The reports as they are (no map, or the map left them unrated):
            # each cites what its findings cite (the key points' reports
            # carry it from the map-reduce already).
            results = await self._cite_report_findings(query, results)

        if results and self.global_search_config.text_unit_slots:
            results = results + await self._text_units(results, query, rerank)

        processing_time = envelope.elapsed()
        logger.info(
            "Search completed - retrieved: %s results (%.3fs)",
            len(results),
            processing_time,
        )
        return envelope.result(
            results,
            {
                **stats,
                "map_reduce_applied": self._was_map_reduce_applied(results),
                "map_reduce_no_relevant_points": no_relevant_points,
                "rerank": rerank.summary(),
            },
        )

    # ------------------------------------------------------------------ #
    # Report selection
    # ------------------------------------------------------------------ #

    async def _report_cap(self, suffix: str | None) -> int:
        """Reports one cut or selection step contributes at most.

        A store request returns at most ``max_query_size`` hits, and no more
        than the reports index's live ``max_result_window``; the cut probe
        asks for one more than the cap (``_browse_reports``), so the cap is
        at most the smaller of the two less one: at a cap of the page size a
        cut of exactly the cap could not be told apart from a larger one.
        """
        page = self.config.indexing.opensearch.max_query_size
        if (retriever := self.document_retriever) is not None:
            limits = await retriever.aindex_limits(
                self.config.indexing.opensearch.community_reports_index_prefix, suffix
            )
            page = min(page, limits.max_result_window)
        return max(1, min(self.global_search_config.max_reports_per_level, page - 1))

    async def _scope_terms(self, scope: dict[str, Any], suffix: str | None) -> int:
        """The values one ``terms`` clause of the reports index takes, or 0
        when every list of ``scope`` fits in one."""
        retriever = self.document_retriever
        assert retriever is not None
        prefix = self.config.indexing.opensearch.community_reports_index_prefix
        terms = (await retriever.aindex_limits(prefix, suffix)).max_terms_count
        fits = all(not isinstance(v, list) or len(v) <= terms for v in scope.values())
        return 0 if fits else terms

    async def _browse_reports(
        self, query: SearchQuery, scope: dict[str, Any], label: str
    ) -> tuple[list[RetrievalResult], bool]:
        """Up to the cap of the reports matching ``scope`` (and the caller's
        filters), most important (``rank``, then id) first, and whether that
        is all.

        One more report than the cap is asked for, so a set of exactly the
        cap is complete (``_report_cap`` leaves room for it in one request).
        A scope list past ``max_terms_count`` (the children of many relevant
        reports) is asked in batches of that many, each for the probe, at
        most ``search.max_concurrency`` at once, and merged before the cut.
        """
        retriever = self.document_retriever
        if retriever is None:
            return [], True
        cap = await self._report_cap(query.suffix)
        probe = cap + 1
        scopes = [scope]
        if terms := await self._scope_terms(scope, query.suffix):
            key = next(
                k for k, v in scope.items() if isinstance(v, list) and len(v) > terms
            )
            values = scope[key]
            scopes = [
                {**scope, key: values[i : i + terms]}
                for i in range(0, len(values), terms)
            ]
        parts = await gather_bounded(
            self.config.search.max_concurrency,
            (
                self._safe_aretrieve(
                    retriever,
                    SearchQuery(
                        query="",
                        search_type=SearchType.LEXICAL,
                        top_k=probe,
                        index_prefixes=[
                            self.config.indexing.opensearch.community_reports_index_prefix
                        ],
                        suffix=query.suffix,
                        filters=self._scoped_filters(query, **part),
                    ),
                    label,
                )
                for part in scopes
            ),
        )
        reports = [report for part in parts for report in part]
        reports.sort(
            key=lambda r: (
                -(safe_float_parse((r.metadata or {}).get("rank")) or 0.0),
                str((r.metadata or {}).get("id") or r.source),
            )
        )
        return reports[:cap], len(reports) < probe

    async def _most_similar_reports(
        self,
        query: SearchQuery,
        scope: dict[str, Any],
        label: str,
        stats: dict[str, Any],
    ) -> list[RetrievalResult]:
        """The cap of the reports matching ``scope`` most similar to the query:
        the part of a set larger than the cap a query can afford. That is the
        only use of similarity in global search."""
        retriever = self.document_retriever
        if retriever is None:
            return []
        cap = await self._report_cap(query.suffix)
        if terms := await self._scope_terms(scope, query.suffix):
            # A query with text is one search, and a terms clause takes at
            # most max_terms_count values: the browse's reports (by rank) are
            # mapped instead.
            stats["global_level_capped"] = True
            logger.warning(
                "%s: more than %s community reports, of more communities than "
                "a similarity search can scope (the reports index's "
                "max_terms_count, %s); mapping the %s with the highest rank.",
                label,
                cap,
                terms,
                cap,
            )
            return []
        similar = query.model_copy(
            update={
                "top_k": cap,
                "retrieval_multiplier": 1,
                "index_prefixes": [
                    self.config.indexing.opensearch.community_reports_index_prefix
                ],
                "filters": self._scoped_filters(query, **scope),
            }
        )
        ranked = await self._safe_aretrieve(
            retriever, similar, f"{label} (most similar)"
        )
        stats["global_level_capped"] = True
        logger.warning(
            "%s: more than %s community reports; mapping the %s most similar "
            "to the query (search.global_search.max_reports_per_level, at most "
            "indexing.opensearch.max_query_size - 1 and the reports index's "
            "max_result_window - 1).",
            label,
            cap,
            cap,
        )
        return ranked

    async def _fetch_reports(
        self,
        query: SearchQuery,
        scope: dict[str, Any],
        label: str,
        stats: dict[str, Any],
    ) -> list[RetrievalResult]:
        """Every report matching ``scope``, or the cap of them most similar
        to the query when there are more."""
        reports, complete = await self._browse_reports(query, scope, label)
        if complete:
            return reports
        return await self._most_similar_reports(query, scope, label, stats) or reports

    async def _cut_reports(
        self, query: SearchQuery, stats: dict[str, Any]
    ) -> list[RetrievalResult]:
        """The reports of the ``community_depth`` cut (MS GraphRAG's fixed
        ``community_level``): every community at that depth plus the leaves
        above it.

        A cut with more reports than the cap gives way to the deepest
        shallower cut that fits, which still covers every entity, in fewer,
        broader reports: past depth 0 (the first Leiden pass) into the
        coarser levels built above it, at negative depths, as long as the
        stores hold one (``_has_coarser_cut``). Only when even the coarsest
        cut does not fit are the reports of the configured cut most similar
        to the query mapped, and
        at once under a filter on a report key (``community_id``, ``level``,
        ``rating``; a key the reports index declares, not a document filter
        or a text-unit key such as ``n_tokens``): a shallower cut's reports
        pass it or not on their own, not by covering the configured cut's
        (document filters pass a report through any member's documents, so
        they still do).

        A ``community_depth`` no hierarchy built with the configured
        ``graph.community_detection.max_levels`` reaches (``max_levels`` or
        more: "a large value = the leaves") steps down from the deepest
        depth the stores hold (``_deepest_stored_depth``), whose cut holds
        the same leaves, not through every empty depth one browse each.
        """
        depth = self.global_search_config.community_depth
        label = "Community report cut"
        # A key only the text units declare (text_unit_slots) leaves the
        # reports alone. Declared by the document retriever; one without a
        # schema declares every key.
        filters = query.filters or {}
        report_keys = set(filters) - set(document_filters(filters))
        declared = (
            documents.filter_fields_for(
                [self.config.indexing.opensearch.community_reports_index_prefix]
            )
            if report_keys and (documents := self.document_retriever) is not None
            else None
        )
        step_down = not any(
            declared is None or declared.declares(key) for key in report_keys
        )
        with observability.span("kg_rag.global.select", depth=depth) as span:
            first, complete = await self._browse_reports(
                query, cut_filter(depth), label
            )
            reports, used = first, depth
            if not complete and step_down and depth >= self._hierarchy_levels:
                used = await self._deepest_stored_depth(query, depth)
            while (
                not complete
                and step_down
                and (used > 0 or await self._has_coarser_cut(query, used - 1))
            ):
                used -= 1
                reports, complete = await self._browse_reports(
                    query, cut_filter(used), label
                )
            if not complete:
                used = depth
                reports = (
                    await self._most_similar_reports(
                        query, cut_filter(depth), label, stats
                    )
                    or first
                )
            elif used < depth:
                logger.warning(
                    "The cut at depth %s has more than %s community reports; "
                    "mapping the cut at depth %s (%s reports), which covers the "
                    "same entities in broader reports "
                    "(search.global_search.max_reports_per_level)",
                    depth,
                    await self._report_cap(query.suffix),
                    used,
                    len(reports),
                )
            stats["global_cut_depth"] = used
            span.set_attributes({"kg_rag.reports": len(reports), "kg_rag.cut": used})
        logger.info("Global search cut at depth %s: %s reports", used, len(reports))
        return reports

    @property
    def _hierarchy_levels(self) -> int:
        """The most levels a hierarchy built with the configured
        ``max_levels`` holds: its depths are below it (a store built with
        a larger one may hold deeper ones, which the bisection reads)."""
        return self.config.graph.community_detection.max_levels

    async def _deepest_stored_depth(self, query: SearchQuery, depth: int) -> int:
        """The deepest report depth, at most ``depth``, the stores hold (0
        when they hold none from 1 down): every cut from it to ``depth``
        selects the same reports, its leaves (``cut_filter``). Bisected
        over "a report at this depth or deeper" probes, one report each:
        ``ceil(log2(depth + 1))`` requests where the step-down walked one
        browse per depth (2000 of them for ``community_depth`` 2000). A
        probe that failed tells nothing: ``depth``, the walk as before."""
        low, high = 0, depth
        while low < high:
            middle = (low + high + 1) // 2
            held = await self._holds_depth(query, middle)
            if held is None:
                return depth
            if held:
                low = middle
            else:
                high = middle - 1
        return low

    async def _holds_depth(self, query: SearchQuery, depth: int) -> bool | None:
        """Whether the stores hold a report at ``depth`` or deeper, whatever
        the caller's filters (they narrow a cut, not the hierarchy); ``None``
        when the probe failed."""
        retriever = self.document_retriever
        if retriever is None:
            return False
        probe = SearchQuery(
            query="",
            search_type=SearchType.LEXICAL,
            top_k=1,
            retrieval_multiplier=1,
            index_prefixes=[
                self.config.indexing.opensearch.community_reports_index_prefix
            ],
            suffix=query.suffix,
            filters={"depth": {"gte": depth}},
        )
        failures: list[Exception] = []
        found = await self._safe_aretrieve(
            retriever, probe, "Deepest community cut", failures
        )
        if failures:
            return None
        # Read off the hit, as _has_coarser_cut does.
        return any(
            (d := safe_float_parse((r.metadata or {}).get("depth"))) is not None
            and d >= depth
            for r in found
        )

    async def _has_coarser_cut(self, query: SearchQuery, depth: int) -> bool:
        """Whether the stores hold a report at ``depth`` or above that a
        cut there selects (``coarser_cut_filter``): a coarser level above
        the first pass. Whatever the caller's filters, which narrow the
        cut, not the hierarchy.

        False while the namespace holds a report written without
        ``min_cut_depth`` (``aholds_root_depth_reports``, by a release
        before 0.4.0), or the store cannot tell: a later incremental run
        writes its delta's reports with the field beside the old ones, which
        a negative cut's filter on it would drop, so the coarser cut would
        cover the delta alone. Read off the reports, not the build record,
        which a search-only principal may not read and a rewritten one does
        not date. A retriever that leaves the method at its default (``None``)
        is warned of once: global search stays at depth 0 on that store."""
        retriever = self.document_retriever
        if retriever is None:
            return False
        held = await retriever.aholds_root_depth_reports(query.suffix)
        if held is None and _inherits_root_depth_default(retriever):
            name = type(retriever).__name__
            warn_once(
                logger,
                ("root_depth_reports_default", name),
                "%s leaves aholds_root_depth_reports at its default (cannot "
                "tell): global search steps no cut below depth 0 on that "
                "store, so a cut over the report cap maps its most similar "
                "reports; override it to step down to a coarser cut",
                name,
            )
        if held is not False:
            return False
        probe = SearchQuery(
            query="",
            search_type=SearchType.LEXICAL,
            top_k=1,
            retrieval_multiplier=1,
            index_prefixes=[
                self.config.indexing.opensearch.community_reports_index_prefix
            ],
            suffix=query.suffix,
            filters=coarser_cut_filter(depth),
        )
        found = await self._safe_aretrieve(retriever, probe, "Coarser community cut")
        # Read off the hit, not trusted to the filter: a step past a level
        # no report holds would never end.
        return any(
            (d := safe_float_parse((r.metadata or {}).get("depth"))) is not None
            and d <= depth
            for r in found
        )

    async def _select_dynamically(
        self,
        query: SearchQuery,
        stats: dict[str, Any],
        *,
        config: RunnableConfig | None = None,
    ) -> list[RetrievalResult]:
        """MS GraphRAG dynamic community selection, root down.

        Rates the reports at depth 0 (the first Leiden pass, MS GraphRAG's
        level-0 starting communities); the children of each relevant report are
        rated next, down to the leaves, and a relevant child drops its
        parent. A depth with no relevant report and nothing queued rates the
        whole next depth, down to ``community_depth`` (MS GraphRAG's
        ``max_level``, which bounds only that fallback). Under the query's
        limits a depth rates only the reports that fit beside the answer
        (and the least map call when a map can follow, ``_maps``); the
        others are kept unrated, as a report whose rating failed, and the
        descent stops there. Returns the relevant reports, most relevant
        first.
        """
        max_depth = self.global_search_config.community_depth
        threshold = self.global_search_config.relevance_threshold
        semaphore = asyncio.Semaphore(self.max_concurrency)
        relevant: dict[str, tuple[float, int, RetrievalResult]] = {}

        def keep(
            report: RetrievalResult, score: float, order: int, children: list[str]
        ) -> None:
            # A relevant report drops its parent; its children are rated next.
            metadata = report.metadata or {}
            relevant[self._community_id(report)] = (score, order, report)
            children.extend(metadata.get("child_community_ids") or [])
            if parent := metadata.get("parent_community_id"):
                relevant.pop(str(parent), None)

        rated = 0
        unrated = 0
        depth = 0
        with observability.span(
            "kg_rag.global.select", depth=max_depth, dynamic=True
        ) as span:
            queue = await self._fetch_reports(
                query, {"depth": 0}, "First-pass community reports", stats
            )
            while queue:
                # Under the query's limits: the ratings that fit beside the
                # answer and, when a map can follow, the least map call.
                maps = self._maps(len(relevant) + len(queue))
                fit = self._calls_within_limits(
                    CommunityRelevancePrompt,
                    query,
                    [r.content for r in queue],
                    reserve_calls=1 + int(maps),
                    reserve_tokens=(
                        self._least_call_tokens(GlobalMapPrompt, query) if maps else 0
                    ),
                )
                limited = fit < len(queue)
                cut: list[RetrievalResult] = []
                if limited:
                    self._record_limit_stop(
                        DegradationStep.COMMUNITY_RATING, fit, len(queue)
                    )
                    queue, cut = queue[:fit], queue[fit:]
                scores = await asyncio.gather(
                    *(
                        self._rate_report(r, query, semaphore, config=config)
                        for r in queue
                    ),
                    return_exceptions=True,
                )
                children: list[str] = []
                # As in the map phase: one failed rating (a throttled call)
                # keeps its report, a step none of whose ratings succeeded is
                # the model not answering.
                failures = [o for o in scores if isinstance(o, BaseException)]
                for failure in failures:
                    if not isinstance(failure, Exception) or is_fatal_retrieval_error(
                        failure
                    ):
                        raise failure
                if failures and len(failures) == len(scores) and not self.ignore_errors:
                    raise failures[0]
                for report, outcome in zip(queue, scores, strict=True):
                    rated += 1
                    score = threshold  # MS GraphRAG keeps a report it could not rate
                    if isinstance(outcome, Exception):
                        log_failure(
                            logger,
                            logging.WARNING,
                            "Community rating failed: %s",
                            error=outcome,
                        )
                        record_degradation(
                            DegradationStep.COMMUNITY_RATING,
                            "community rating failed",
                            outcome,
                        )
                        unrated += 1
                    elif outcome is None:
                        logger.warning(
                            "Community rating held no rating; report %s kept "
                            "unrated",
                            report.source,
                        )
                        record_degradation(
                            DegradationStep.COMMUNITY_RATING,
                            "community rating not a rating",
                            LanguageModelError.__name__,
                        )
                        unrated += 1
                    elif not isinstance(outcome, BaseException):
                        score = outcome
                    if score < threshold:
                        continue
                    keep(report, score, rated, children)
                # As a failed rating: a report the limits left unrated is
                # kept, after those rated.
                for report in cut:
                    unrated += 1
                    keep(report, threshold, rated + 1, children)
                depth += 1
                if limited:
                    # A cut level ends the descent: its unrated reports'
                    # children would be rated without them.
                    queue = []
                elif children:
                    queue = await self._fetch_reports(
                        query,
                        {"community_id": list(dict.fromkeys(children))},
                        "Child community reports",
                        stats,
                    )
                elif not relevant and depth <= max_depth:
                    queue = await self._fetch_reports(
                        query, {"depth": depth}, "Community reports", stats
                    )
                else:
                    queue = []
            span.set_attributes(
                {"kg_rag.rated_reports": rated, "kg_rag.reports": len(relevant)}
            )
        stats["global_rated_report_count"] = rated
        stats["global_unrated_report_count"] = unrated
        logger.info(
            "Dynamic community selection rated %s reports, kept %s",
            rated,
            len(relevant),
        )
        ranked = sorted(relevant.values(), key=lambda e: (-e[0], e[1]))
        # Copies: the score is the rating, not the store's retrieval score.
        return [report.model_copy(update={"score": s}) for s, _, report in ranked]

    async def _rate_report(
        self,
        report: RetrievalResult,
        query: SearchQuery,
        semaphore: asyncio.Semaphore,
        *,
        config: RunnableConfig | None = None,
    ) -> float | None:
        """The report's relevance to the query on a 0-1 scale (the 0-5 rating
        divided by ``RELEVANCE_RATING_MAX``), ``None`` when the answer holds
        no rating even after one repair.

        The answer is MS GraphRAG's ``{"reason": ..., "rating": 0-5}``
        (``CommunityRelevancePrompt``), read as every JSON answer is; a
        rating outside the scale is clamped to it and a non-finite one is no
        rating (NaN passes every threshold)."""
        async with semaphore:
            llm_output = await self.community_relevance_scorer.ainvoke(
                {"community_summary": report.content, "query": query.query}, config
            )
        try:
            answer = await self.json_answers(schema=_RelevanceRating).aparse(
                str(llm_output)
            )
        except OutputParserException:
            return None
        rating = float(answer.rating)
        if not math.isfinite(rating):
            return None
        return min(max(rating, 0.0), RELEVANCE_RATING_MAX) / RELEVANCE_RATING_MAX

    @staticmethod
    def _community_id(report: RetrievalResult) -> str:
        return str((report.metadata or {}).get("community_id") or report.source)

    async def _require_report_hierarchy(self, query: SearchQuery) -> bool:
        """Whether the namespace holds a community report (``True`` when it
        cannot tell: the probe's read failed, the retriever's absorbed
        request included); raise when the stored reports predate the
        hierarchy fields. Only a probe the store answered says ``no_reports``:
        one that failed leaves the query a ``no_context`` that failed reads
        fail: a failed store read tells nothing of what the corpus holds.

        Such reports match no cut, so global search would answer from nothing
        on every query rather than on this one.

        Raises:
            ConfigurationError: A report exists but carries no ``depth``.
        """
        retriever = self.document_retriever
        if retriever is None:
            return True
        probe = SearchQuery(
            query="",
            search_type=SearchType.LEXICAL,
            top_k=1,
            index_prefixes=[
                self.config.indexing.opensearch.community_reports_index_prefix
            ],
            suffix=query.suffix,
        )
        failures: list[Exception] = []
        found = await self._safe_aretrieve(
            retriever, probe, "Community report probe", failures
        )
        if found and (found[0].metadata or {}).get("depth") is None:
            raise ConfigurationError(
                "The community reports were indexed without their place in the "
                "community hierarchy, which global search selects them by. "
                "Re-run ingestion with indexing.reset: true to re-index them."
            )
        return bool(found or failures)

    async def _text_units(
        self,
        results: list[RetrievalResult],
        query: SearchQuery,
        rerank: RerankTrace,
    ) -> list[RetrievalResult]:
        """``text_unit_slots`` text units of the reports' communities, reranked.

        The query has text, so it is one search: its ``community_ids`` are
        those of the best-ranked reports one ``terms`` clause of the text
        units index takes."""
        community_ids = list(
            dict.fromkeys(
                self._community_id(r)
                for r in results
                if r.retriever_type == SectionType.COMMUNITY.value
            )
        )
        if not community_ids or self.document_retriever is None:
            return []
        prefix = self.config.indexing.opensearch.text_units_index_prefix
        limits = await self.document_retriever.aindex_limits(prefix, query.suffix)
        slots = self.global_search_config.text_unit_slots
        search_query = query.model_copy(
            update={
                "top_k": slots,
                "retrieval_multiplier": 1,
                "index_prefixes": [prefix],
                "filters": self._scoped_filters(
                    query, community_ids=community_ids[: limits.max_terms_count]
                ),
            }
        )
        chunks = await self._safe_aretrieve(
            self.document_retriever, search_query, "Community text units"
        )
        if not chunks:
            return []
        return await self._fuse_and_rerank(
            {"text_units": chunks},
            rerank_trace=rerank,
            top_k=slots,
            query=query.query,
        )

    # ------------------------------------------------------------------ #
    # Map-reduce
    # ------------------------------------------------------------------ #

    def _maps(self, reports: int) -> bool:
        """Whether the map phase runs over ``reports`` selected reports:
        map-reduce on (``enable_map_reduce``) and at least
        ``map_reduce_min_results`` of them."""
        settings = self.global_search_config
        return settings.enable_map_reduce and reports >= settings.map_reduce_min_results

    async def _apply_map_reduce(
        self,
        results: list[RetrievalResult],
        query: SearchQuery,
        *,
        config: RunnableConfig | None = None,
        stats: dict[str, Any] | None = None,
    ) -> list[RetrievalResult]:
        """MS GraphRAG global-search map-reduce over every selected report.

        MAP — rate the key points of each token-sized batch of reports (0-100).
        FILTER+RANK — drop low-scored points and those that only say
        something is missing, sort by score descending.
        PACK — take ranked points up to ``max_map_reduce_tokens``.
        REDUCE — hand the ranked, packed points to the answer model, one
        citable context section each (``_reduce_from_points``).

        The result is the key points followed by the reports the
        packed points cite (``_evidence``), best point first: the evidence the
        points came from, for the answer budget left over and the reported
        sources (whole reports up to ``evidence_tokens`` when it is set). Below
        ``map_reduce_min_results`` reports the results pass through unchanged.
        If the map phase yields no usable scored points (e.g. every map call
        failed to parse), the reports pass through as they are, so global
        search never hard-fails.

        If the map phase DID rate the reports but kept no key point
        (``_filter_and_rank_points``), the reports were judged irrelevant to
        the query: this returns no results (MS GraphRAG answers with its no-data
        response here), so the chain's empty-context guard answers "cannot
        answer" instead of synthesizing from reports the map step rejected.
        That verdict needs every batch to have been rated: when some batches
        failed (throttling, timeout) or returned unparseable output, their
        reports were never judged, so it returns just those unrated reports
        instead.

        Each failure ``ignore_errors`` absorbed is recorded in the query's
        degradation ledger; the map counts go to ``stats``.
        """
        reports = [
            r for r in results if r.retriever_type == SectionType.COMMUNITY.value
        ]
        if not self._maps(len(reports)):
            return results
        stats = {} if stats is None else stats

        # Counting can be one CountTokens request per report: off the loop.
        batches, report_tokens = await asyncio.to_thread(self._map_batches, reports)
        # Under the query's limits: the leading (most relevant) batches that
        # fit beside the answer; the others are not mapped.
        fit = self._calls_within_limits(
            GlobalMapPrompt,
            query,
            # Formatted only under a limit.
            [functools.partial(self._format_reports, batch) for batch in batches],
        )
        if fit < len(batches):
            self._record_limit_stop(DegradationStep.GLOBAL_MAP, fit, len(batches))
            if not fit:
                return results
            batches = batches[:fit]
            reports = [r for batch in batches for r in batch]
        stats["global_mapped_report_count"] = len(reports)
        stats["global_map_call_count"] = len(batches)
        stats["global_map_report_tokens"] = report_tokens
        # nosemgrep: python.lang.security.audit.logging.logger-credential-leak.python-logger-credential-disclosure - LLM token counts, not credentials
        logger.info(
            "Global map: %s reports (%s report tokens) in %s map calls",
            len(reports),
            report_tokens,
            len(batches),
        )
        try:
            with observability.span(
                "kg_rag.global.map",
                reports=len(reports),
                map_calls=len(batches),
                report_tokens=report_tokens,
            ):
                map_points, unrated = await self._run_map_phase(
                    batches, query, config=config
                )
        except Exception as e:  # noqa: BLE001 - absorb_or_raise raises a fatal one
            # A fatal error (no model access) fails the query even under
            # ignore_errors, as DRIFT's; so does the model client's one that
            # every map call failed on (``_map_failed``).
            absorb_or_raise(
                e,
                DegradationStep.GLOBAL_MAP,
                "map phase failed",
                absorb=self.ignore_errors
                and not is_fatal_retrieval_error(e.__cause__ or e),
                log=logger,
                message="Map phase failed: %s",
                level=logging.ERROR,
            )
            map_points, unrated = [], list(reports)

        ranked_points = self._filter_and_rank_points(map_points)
        if not ranked_points:
            if unrated:
                logger.warning(
                    "No relevant map key point among the rated reports, but %s/%s "
                    "reports were never rated (failed or unparseable map calls); "
                    "degrading to the unrated reports as they are.",
                    len(unrated),
                    len(reports),
                )
                return unrated
            logger.warning(
                "None of the %s map key points kept (threshold %s; %s only say "
                "something is missing); no relevant community data for the query, "
                "returning no context.",
                len(map_points),
                self.global_search_config.map_relevance_threshold,
                sum(p.missing for p in map_points),
            )
            return []

        # Counting can be one CountTokens request per point: off the loop.
        packed_points = await asyncio.to_thread(
            self._pack_points_within_budget, ranked_points
        )
        evidence = self._evidence(packed_points, batches)
        # Read before the evidence cap: a point names its reports' sources
        # even when the cap leaves the reports out of the context.
        lineages = await self._findings_lineages(query, evidence)
        if self.global_search_config.evidence_tokens is not None:
            evidence = await asyncio.to_thread(self._cap_evidence, evidence)
            stats["global_evidence_reports"] = len(evidence)
        return self._reduce_from_points(packed_points, evidence, batches, lineages)

    def _map_batches(
        self, reports: list[RetrievalResult]
    ) -> tuple[list[list[RetrievalResult]], int]:
        """``reports`` packed in order into batches of ``map_context_tokens``.

        A report that alone exceeds the budget gets a batch of its own (MS
        GraphRAG's ``build_community_context``). Returns the batches and the
        reports' token count.
        """
        budget = self.global_search_config.map_context_tokens
        costs = self.token_manager.count_tokens_many(
            [self._format_reports([r]) for r in reports]
        )
        batches: list[list[RetrievalResult]] = []
        used = 0
        for report, cost in zip(reports, costs, strict=True):
            if not batches or used + cost > budget:
                batches.append([])
                used = 0
            batches[-1].append(report)
            used += cost
        return batches, sum(costs)

    @classmethod
    def _credited(
        cls, point: _MapPoint, batches: list[list[RetrievalResult]]
    ) -> list[int]:
        """The ordinals in its batch of the reports ``point`` credits: those
        of its batch it cites by id (their ordinal in the batch,
        ``_format_reports``, read as the numbers an id holds after NFKC:
        "Report 2", "#2", "02", "２" and "2, 3" name ordinals), or its whole
        batch when it cites none of them (no ids, or ids the batch does not
        hold)."""
        if not 0 <= point.batch < len(batches):
            return []
        batch = batches[point.batch]
        cited = {
            str(int(number))
            for rid in point.report_ids
            for number in _ORDINAL.findall(unicodedata.normalize("NFKC", rid))
        }
        return [
            i for i in range(len(batch)) if cls._report_ordinal(i) in cited
        ] or list(range(len(batch)))

    @classmethod
    def _evidence(
        cls, points: list[_MapPoint], batches: list[list[RetrievalResult]]
    ) -> list[RetrievalResult]:
        """The reports the packed points came from (``_credited``), best
        point first. Each report scores its best crediting point (0-1).
        Crediting every report of a batch made a point drawn from one report
        put up to a dozen unrelated ones in the answer context and sources.
        """
        best: dict[tuple[int, int], int] = {}
        for point in points:
            for i in cls._credited(point, batches):
                key = (point.batch, i)
                best[key] = max(best.get(key, 0), point.score)
        return [
            batches[b][i].model_copy(update={"score": best[(b, i)] / 100.0})
            for b, i in sorted(best, key=lambda key: (-best[key], key))
        ]

    def _cap_evidence(self, evidence: list[RetrievalResult]) -> list[RetrievalResult]:
        """The leading ``evidence`` reports whose text fits in
        ``evidence_tokens``, whole reports in order (best point first)."""
        budget = self.global_search_config.evidence_tokens or 0
        if budget <= 0 or not evidence:
            return []
        costs = self.token_manager.count_tokens_many([r.content for r in evidence])
        kept: list[RetrievalResult] = []
        used = 0
        for report, cost in zip(evidence, costs, strict=True):
            if used + cost > budget:
                break
            kept.append(report)
            used += cost
        # nosemgrep: python.lang.security.audit.logging.logger-credential-leak.python-logger-credential-disclosure - LLM token counts, not credentials
        logger.debug(
            "Kept %s/%s cited reports (%s tokens) within evidence_tokens %s",
            len(kept),
            len(evidence),
            used,
            budget,
        )
        return kept

    async def _run_map_phase(
        self,
        report_batches: list[list[RetrievalResult]],
        query: SearchQuery,
        *,
        config: RunnableConfig | None = None,
    ) -> tuple[list[_MapPoint], list[RetrievalResult]]:
        """Fan one map call per batch of reports and parse the scored points.

        At most ``search.max_concurrency`` calls run at once, each awaited on
        the event loop, so a query deadline or a closed chain cancels the
        calls in flight and starts none of those still queued (as DRIFT's).
        Returns the scored points (each tagged with its batch) and the reports
        of every batch that was NOT rated (the call failed, or its output was
        not parseable map JSON), so the caller can tell "rated irrelevant"
        apart from "never rated". An unrated batch is recorded in the
        degradation ledger; when every map call failed (other than on a prompt
        longer than the model's context) and ``ignore_errors`` is off, the
        first error is raised (as DRIFT does when a step fails entirely;
        ``_map_failed``), not answered from the unjudged reports.
        """
        # A model the caller cannot access must fail the query, not degrade it
        # to "unrated" and an answer from the raw reports.
        fatal_errors: list[Exception] = []
        # A 400 leaves its batch unrated (a vLLM/llama.cpp overflow), but one
        # every batch got is the model refusing the request (an unsupported
        # parameter, an unknown model id): with a fast map model the answer
        # call, on another model, would not fail on it.
        bad_requests: list[Exception] = []
        errors: list[Exception] = []

        async def rate(batch: list[RetrievalResult]) -> list[_MapPoint] | None:
            # The map chain already retries transient model errors as a query
            # chain. An output that is not map JSON, even repaired
            # (``_parse_map_payload``), goes to the output fixer once: on a
            # real model about 1% of batches came back so, each leaving its
            # reports unrated (one global answer in five lost a batch).
            try:
                raw = str(
                    await self.map_rater.ainvoke(
                        {
                            "query": query.query,
                            "reports": self._format_reports(batch),
                            "target_language": self.query_language(query),
                        },
                        config,
                    )
                )
            except Exception as e:  # noqa: BLE001 - classified below
                errors.append(e)
                if is_bad_request(e):
                    bad_requests.append(e)
                elif is_fatal_retrieval_error(e):
                    fatal_errors.append(e)
                return None
            if (points := self._parse_map_payload(raw)) is not None:
                return points
            logger.warning(
                "Global map output for %s reports is not map JSON (%s)%s",
                len(batch),
                _unparsed_shape(raw),
                "; asking the output fixer" if raw.strip() else "",
            )
            if not raw.strip():
                return None
            try:
                fixed = await self.json_answers(schema=_MapAnswer).aparse(raw)
                return self._map_points(fixed)
            except OutputParserException:
                return None

        rated = await gather_bounded(
            self.max_concurrency, (rate(batch) for batch in report_batches)
        )
        if fatal_errors:
            raise fatal_errors[0]

        points: list[_MapPoint] = []
        unrated: list[RetrievalResult] = []
        for i, (batch, batch_points) in enumerate(
            zip(report_batches, rated, strict=True)
        ):
            if batch_points is None:
                unrated.extend(batch)
                continue
            for point in batch_points:
                point.batch = i
            points.extend(batch_points)
        report_count = sum(len(batch) for batch in report_batches)
        if bad_requests and len(unrated) == report_count:
            raise self._map_failed(bad_requests[0], len(rated), report_count)
        # A prompt too long for the model is that batch's own problem (it is
        # answered from its unrated reports); any other failure of every map
        # call is the model not answering.
        refusals = [e for e in errors if not isinstance(e, ContextOverflowError)]
        if len(errors) == len(report_batches) and refusals and not self.ignore_errors:
            # The content filter stopping every batch it was shown is the
            # reports refused: the query declines (ContextContentFilteredError).
            raise self._map_failed(filter_stop_of(refusals), len(rated), report_count)
        if unrated:
            logger.warning(
                "Global map phase left %s/%s reports unrated (failed or "
                "unparseable map calls)",
                len(unrated),
                report_count,
            )
            record_degradation(
                DegradationStep.GLOBAL_MAP,
                f"{len(unrated)}/{report_count} reports unrated",
                errors[0] if errors else LanguageModelError.__name__,
            )
        return points, unrated

    def _map_failed(
        self, error: BaseException, calls: int, reports: int
    ) -> BaseException:
        """``error``, the first of a map phase whose every call failed, named
        as the chain names a model error (``named_model_error``) with the
        step and its counts in the text a surface shows: a failed step of
        the query, not an unexpected error of an unnamed one. An error that
        is not a model's (a query limit, the deadline) says itself what
        stopped the query and stays as it is."""
        named = named_model_error(
            error,
            self.config,
            is_transient=transient_error_predicate(self.providers.llm_factory),
        )
        if isinstance(named, GraphRAGException) and not isinstance(named, ModelError):
            return named
        kind = type(named) if isinstance(named, ModelError) else LanguageModelError
        failed = kind.caused_by(
            f"Global search's map step failed: none of its model calls ({calls}, "
            f"over {reports} community reports) gave a usable answer",
            named if has_own_text(named) else error,
        )
        failed.__cause__ = error
        return failed

    @staticmethod
    def _report_ordinal(index: int) -> str:
        """The id of a batch's ``index``-th report in the map prompt."""
        return str(index + 1)

    @classmethod
    def _format_reports(cls, reports: list[RetrievalResult]) -> str:
        """``reports`` for the map prompt, each headed by its ordinal in the
        batch: short ids a model copies back reliably, where a community
        UUID cost tokens per report and came back garbled."""
        return "\n\n".join(
            f"--- Report (id: {cls._report_ordinal(i)}) ---\n{report.content}"
            for i, report in enumerate(reports)
        )

    @classmethod
    def _parse_map_payload(cls, raw: str) -> list[_MapPoint] | None:
        """Parse a map JSON payload into scored key points.

        Reads it as every JSON answer is read (``parse_model_object``:
        prose and fences around it, trailing commas, invalid escapes, raw
        line breaks, a bare list of points), then reads the points one by
        one when a quote left unescaped inside a description breaks the
        JSON (``_salvaged_map_payload``). ``None`` when ``raw`` is not map
        JSON, an object with a ``points`` list (the batch counts as
        unrated); an empty list means the batch WAS rated and yielded no
        key points. (An object without ``points``, such as the last point
        of a bare list, read as rated, lost the batch's points without a
        trace.)
        """
        payload: dict[str, Any] | None
        try:
            payload = parse_model_object(raw, _MapAnswer).model_dump()
        except ModelOutputError:
            payload = _salvaged_map_payload(raw)
        return cls._map_points(payload)

    @staticmethod
    def _map_points(payload: Any) -> list[_MapPoint] | None:
        """The scored key points of a map answer (``_MapAnswer`` or its
        dict), ``None`` when it holds no ``points`` list."""
        if isinstance(payload, BaseModel):
            payload = payload.model_dump()
        if not isinstance(payload, dict) or not isinstance(payload.get("points"), list):
            return None

        points: list[_MapPoint] = []
        for item in payload["points"]:
            if not isinstance(item, dict):
                continue
            description = str(item.get("description", "")).strip()
            if not description:
                continue
            # A non-finite score is 0: below the relevance threshold, so the
            # point is dropped instead of int() aborting the query.
            score_int = parse_llm_score(item.get("score", 0))
            raw_ids = item.get("report_ids")
            report_ids = (
                [str(rid).strip() for rid in raw_ids]
                if isinstance(raw_ids, list)
                else []
            )
            points.append(
                _MapPoint(
                    description=description,
                    score=score_int,
                    report_ids=report_ids,
                    missing=parse_llm_flag(item.get("missing")) is True,
                )
            )
        return points

    def _filter_and_rank_points(self, points: list[_MapPoint]) -> list[_MapPoint]:
        """The points that score above ``map_relevance_threshold``, best
        first, but for those that only say something is missing: a map call
        reads one batch, so the answer model would report that batch's
        silence as the corpus's."""
        threshold = self.global_search_config.map_relevance_threshold
        kept = [p for p in points if p.score > threshold and not p.missing]
        kept.sort(key=lambda p: p.score, reverse=True)
        return kept

    def _pack_points_within_budget(self, points: list[_MapPoint]) -> list[_MapPoint]:
        budget = self.global_search_config.max_map_reduce_tokens
        packed: list[_MapPoint] = []
        used = 0
        # Exact counts, taken concurrently rather than one request per point.
        costs = self.token_manager.count_tokens_many([p.description for p in points])
        for point, cost in zip(points, costs, strict=True):
            if packed and used + cost > budget:
                break
            packed.append(point)
            used += cost
        logger.debug(
            "Packed %s/%s ranked key points into the %s-token reduce budget",
            len(packed),
            len(points),
            budget,
        )
        return packed

    def _reduce_from_points(
        self,
        points: list[_MapPoint],
        results: list[RetrievalResult],
        batches: list[list[RetrievalResult]] | None = None,
        lineages: dict[str, dict[str, list[str]]] | None = None,
    ) -> list[RetrievalResult]:
        """The ranked ``points``, one context section each, before
        ``results``.

        The answer model reads the points directly: it already synthesizes
        from its context, so a separate reduce call would only add a call and
        a second rewrite that can drop or contradict facts. Each point is a
        section of its own with the lineage of the reports it credits
        (``_credited``): the text units and documents of the records their
        findings cite (``lineages``, ``_findings_lineages``), or of a
        report's community where its findings cite none. The answer cites
        it ``[n]`` as MS GraphRAG's reduce cites ``[Data: Reports (...)]``,
        and the citation names the reports' documents even when the
        evidence budget left the reports themselves out of the context. A
        report among ``results`` carries the same lineage
        (``_with_findings_lineages``), so its own citation agrees with the
        points'.
        """
        batches = batches or []
        out: list[RetrievalResult] = []
        for rank, point in enumerate(points, start=1):
            credited = [batches[point.batch][i] for i in self._credited(point, batches)]
            lineage = evidence_lineage(credited, lineages)
            cites = bool(lineage["text_unit_ids"] or lineage["document_ids"])
            out.append(
                RetrievalResult(
                    content=(
                        "Key point from the community reports (relevance "
                        f"{point.score}/100): {point.description}"
                    ),
                    score=point.score / 100.0,
                    source=f"{_KEY_POINTS_SOURCE}_{rank}",
                    retriever_type=SectionType.GENERAL,
                    metadata={
                        # Map-LLM output, not retrieved evidence: in the
                        # answer context (citable by its reports' lineage),
                        # screened by the output guardrail, never reported as
                        # a source.
                        "synthesized": True,
                        "citable": cites,
                        "key_point_rank": rank,
                        "ranked_key_points": len(points),
                        "source_results_count": len(results),
                        "report_ids": [
                            str(r.source) for r in credited if r.source is not None
                        ],
                        # Drawn from a report a removal left outdated.
                        **(
                            {REPORT_OUTDATED_FIELD: True}
                            if any(
                                (r.metadata or {}).get(REPORT_OUTDATED_FIELD)
                                for r in credited
                            )
                            else {}
                        ),
                        **lineage,
                    },
                )
            )
        return out + self._with_findings_lineages(results, lineages or {})

    def _was_map_reduce_applied(self, final_results: list[RetrievalResult]) -> bool:
        if not self.global_search_config.enable_map_reduce:
            return False
        return any("synthesized" in (r.source or "") for r in final_results)
