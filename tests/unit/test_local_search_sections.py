# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Unit tests for local search's community-report + relationship sections.

MS GraphRAG local search builds context from entities + the community reports
those entities belong to + in-network relationships + text units. These tests
assert that local search now enriches its entity/text-unit core with a
community-report section (always, on the GraphRAG path) and a relationship
section (gated on the relationship vector index being built). Fake retrievers
stand in for OpenSearch / Neptune and the shared HybridScorer is stubbed to
flatten results, so Bedrock is never touched.
"""

from __future__ import annotations

import asyncio
import gc

import pytest

import unified_kg_rag.adapters.search_strategies  # noqa: F401
from tests.fixtures.fakes.retrievers import FakeRetriever
from tests.fixtures.held_timeouts import HANG_GUARD
from unified_kg_rag.adapters.retrieval.strategy_registry import get_strategy_spec
from unified_kg_rag.domain.models import (
    Config,
    RetrievalResult,
    RetrieverRole,
    SearchQuery,
    SearchStrategy,
    SectionType,
)
from unified_kg_rag.domain.models.config import removed_keys
from unified_kg_rag.shared.exceptions import IndexNotFoundError

pytestmark = pytest.mark.unit


def _make_strategy(config: Config):
    spec = get_strategy_spec(SearchStrategy.LOCAL)
    os_r, neptune_r = FakeRetriever("document"), FakeRetriever("graph")
    strategy = spec.strategy_class(
        config=config,
        retrievers={
            RetrieverRole.DOCUMENT.value: os_r,
            RetrieverRole.GRAPH.value: neptune_r,
        },
    )
    strategy.hybrid_scorer.fuse_and_rerank_results = (  # type: ignore[method-assign]
        lambda results_dict, top_k, retrieval_multiplier=1, query=None, **_kw: [
            r for results in results_dict.values() for r in results
        ]
    )
    return strategy, os_r, neptune_r


def _query(**kw) -> SearchQuery:
    return SearchQuery(query="who founded acme", entity_focus=["Acme"], **kw)


def _doc_index_prefixes(os_r: FakeRetriever) -> list[str]:
    return [q.index_prefixes[0] for q in os_r.calls if q.index_prefixes]


async def test_community_reports_section_queried(config: Config) -> None:
    strategy, os_r, _ = _make_strategy(config)

    await strategy.asearch(_query())

    reports_prefix = config.indexing.opensearch.community_reports_index_prefix
    assert reports_prefix in _doc_index_prefixes(os_r)
    # The report query uses the entity focus, mirroring entity retrieval.
    report_calls = [q for q in os_r.calls if q.index_prefixes == [reports_prefix]]
    assert report_calls and report_calls[0].query == "Acme"


async def test_a_focus_naming_nothing_searches_by_the_query(config: Config) -> None:
    # ARCH E9: the entity prompt's placeholder for a query that names no
    # entity ("none") seeded the graph walk and was the text of the report,
    # relationship and claim sections. It names no stored entity (the fake
    # entity hit is "entities-1", no name) and no word of the query.
    config.processing.claim_extraction.enabled = True
    config.indexing.opensearch.build_relationship_vector_index = True
    strategy, os_r, _ = _make_strategy(config)
    os_cfg = config.indexing.opensearch

    await strategy.asearch(
        SearchQuery(query="what is the main topic", entity_focus=["none"])
    )

    searched = {q.index_prefixes[0]: [] for q in os_r.calls if q.index_prefixes}
    for q in os_r.calls:
        if q.index_prefixes:
            searched[q.index_prefixes[0]].append(q.query)
    # The focus was looked up once, then every section read the query.
    assert searched[os_cfg.entities_index_prefix] == [
        "none",
        "what is the main topic",
    ]
    for prefix in (
        os_cfg.community_reports_index_prefix,
        os_cfg.relationships_index_prefix,
        os_cfg.claims_index_prefix,
    ):
        assert searched[prefix][0] == "what is the main topic", prefix
    assert [q.query for q in os_r.calls].count("none") == 1


async def test_a_grounded_focus_is_looked_up_once(config: Config) -> None:
    # "Acme" is a word of the query: the focus stays, and the entity chain
    # reuses its lookup instead of searching the name again.
    strategy, os_r, _ = _make_strategy(config)

    await strategy.asearch(_query())

    entities = config.indexing.opensearch.entities_index_prefix
    assert [q.query for q in os_r.calls if q.index_prefixes == [entities]] == ["Acme"]


@pytest.mark.parametrize("kinds", ["document", "seed_graph", ["DOCUMENT"]])
async def test_a_source_kinds_filter_reads_no_community_report(
    config: Config, kinds: object
) -> None:
    # A report carries no source_kinds (the reports index drops the key) and
    # summarizes seed-only members too: under source_kinds: document it
    # brought seed-only facts into the answer.
    strategy, os_r, _ = _make_strategy(config)

    await strategy.asearch(_query(filters={"source_kinds": kinds}))

    reports_prefix = config.indexing.opensearch.community_reports_index_prefix
    assert reports_prefix not in _doc_index_prefixes(os_r)
    assert _doc_index_prefixes(os_r)  # the other sections still run


async def test_a_source_kinds_filter_naming_every_kind_keeps_the_reports(
    config: Config,
) -> None:
    strategy, os_r, _ = _make_strategy(config)

    await strategy.asearch(_query(filters={"source_kinds": ["document", "seed_graph"]}))

    reports_prefix = config.indexing.opensearch.community_reports_index_prefix
    assert reports_prefix in _doc_index_prefixes(os_r)


async def test_relationships_section_queried_when_vector_index_built(
    config: Config,
) -> None:
    config.indexing.opensearch.build_relationship_vector_index = True
    strategy, os_r, _ = _make_strategy(config)

    await strategy.asearch(_query())

    rel_prefix = config.indexing.opensearch.relationships_index_prefix
    assert rel_prefix in _doc_index_prefixes(os_r)


async def test_no_relationship_query_when_vector_index_disabled(
    config: Config,
) -> None:
    # GraphRAG-only deployment: relationship VECTOR index absent -> never queried.
    config.indexing.opensearch.build_relationship_vector_index = False
    strategy, os_r, _ = _make_strategy(config)

    await strategy.asearch(_query())

    rel_prefix = config.indexing.opensearch.relationships_index_prefix
    assert rel_prefix not in _doc_index_prefixes(os_r)


async def test_sections_fall_back_to_query_text_without_entity_focus(
    config: Config,
) -> None:
    config.indexing.opensearch.build_relationship_vector_index = True
    strategy, os_r, _ = _make_strategy(config)

    await strategy.asearch(SearchQuery(query="raw text", entity_focus=[]))

    reports_prefix = config.indexing.opensearch.community_reports_index_prefix
    rel_prefix = config.indexing.opensearch.relationships_index_prefix
    report_calls = [q for q in os_r.calls if q.index_prefixes == [reports_prefix]]
    rel_calls = [q for q in os_r.calls if q.index_prefixes == [rel_prefix]]
    assert report_calls and report_calls[0].query == "raw text"
    assert rel_calls and rel_calls[0].query == "raw text"


def test_per_type_quota_is_a_multiple_of_top_k_with_a_floor(config: Config) -> None:
    # MS local's proportional context assembly as per-type multiples of top_k:
    # 2x chunks, 1x entities and relationships, 0.5x reports and claims.
    strategy, _, _ = _make_strategy(config)

    assert strategy._per_type_quota(top_k=40) == {
        "text": 80,
        "entity": 40,
        "relationship": 40,
        "community": 20,
        "claim": 20,
    }


def test_per_type_quota_is_search_local_search_type_quota(config: Config) -> None:
    quota = config.search.local_search.type_quota
    quota.text_multiplier, quota.text_floor = 4.0, 30
    quota.claim_multiplier = 0.0
    strategy, _, _ = _make_strategy(config)

    assert strategy._per_type_quota(top_k=10) == {
        "text": 40,
        "entity": 10,
        "relationship": 10,
        "community": 5,
        "claim": 2,
    }
    assert strategy._per_type_quota(top_k=5)["text"] == 30
    # A config file sets it as before its removal, no longer a removed key.
    data = {"search": {"local_search": {"type_quota": {"text_floor": 4}}}}
    assert removed_keys(data) == []
    assert (
        Config.model_validate(data).search.local_search.type_quota.slots(1)["text"] == 4
    )


def test_per_type_quota_floors_hold_at_a_tiny_top_k(config: Config) -> None:
    # At top_k=1 the multiples alone would reserve 0-2 slots, which starves the
    # KG sections the multi-hop bridge items live in; the floors are what keep each
    # section represented.
    strategy, _, _ = _make_strategy(config)

    assert strategy._per_type_quota(top_k=1) == {
        "text": 20,
        "entity": 10,
        "relationship": 10,
        "community": 2,
        "claim": 2,
    }


class LineageRetriever(FakeRetriever):
    """FakeRetriever whose hits cite one text unit, so the chunk fetch runs."""

    async def aretrieve(self, query: SearchQuery) -> list[RetrievalResult]:
        results = await super().aretrieve(query)
        for result in results:
            result.metadata["text_unit_ids"] = ["chunk-1"]
        return results


def _make_lineage_strategy(config: Config):
    strategy, _, _ = _make_strategy(config)
    os_r, neptune_r = LineageRetriever("document"), LineageRetriever("graph")
    strategy.retrievers = {
        RetrieverRole.DOCUMENT.value: os_r,
        RetrieverRole.GRAPH.value: neptune_r,
    }
    return strategy, os_r, neptune_r


async def test_caller_filters_reach_every_sub_query(config: Config) -> None:
    # Each section builds a fresh SearchQuery; before the fix none carried
    # query.filters, so `--filters` was silently dropped on the local path.
    config.processing.claim_extraction.enabled = True
    config.indexing.opensearch.build_relationship_vector_index = True
    strategy, os_r, neptune_r = _make_lineage_strategy(config)
    filters = {"doc_type": "contract"}
    query = _query(filters=dict(filters))

    await strategy.asearch(query)

    os_cfg = config.indexing.opensearch
    assert set(_doc_index_prefixes(os_r)) == {
        os_cfg.entities_index_prefix,
        os_cfg.text_units_index_prefix,
        os_cfg.community_reports_index_prefix,
        os_cfg.relationships_index_prefix,
        os_cfg.claims_index_prefix,
    }
    for call in [*os_r.calls, *neptune_r.calls]:
        assert call.filters is not None
        assert call.filters["doc_type"] == "contract"
    # The chunk fetch-by-id (no query text, unlike the PageRank's passage
    # search) keeps its id scope alongside the caller filters.
    chunk_calls = [
        q
        for q in os_r.calls
        if q.index_prefixes == [os_cfg.text_units_index_prefix] and not q.query
    ]
    # (The PageRank ranks the passage hit beside the entity's unit.)
    assert chunk_calls and chunk_calls[0].filters == {
        "doc_type": "contract",
        "id": [f"{os_cfg.text_units_index_prefix}-1", "chunk-1"],
    }
    assert query.filters == filters  # caller's dict not mutated


async def test_unfiltered_query_sends_no_filters(config: Config) -> None:
    strategy, os_r, _ = _make_lineage_strategy(config)

    await strategy.asearch(_query())

    os_cfg = config.indexing.opensearch
    for call in os_r.calls:
        if call.index_prefixes == [os_cfg.text_units_index_prefix] and not call.query:
            # The PageRank's passage hit came with its text: not fetched.
            assert call.filters == {"id": ["chunk-1"]}
        elif call.filters and set(call.filters) == {"id"}:
            # A fetch by id (the PageRank's endpoint entities): ids only.
            assert call.index_prefixes == [os_cfg.entities_index_prefix]
        elif call.filters and {"source_id", "target_id"} & set(call.filters):
            # Bridge-edge fetch: scoped to the expanded entities only.
            assert len(call.filters) == 1
        else:
            assert call.filters is None


async def test_no_entity_focus_falls_back_to_raw_query(config: Config) -> None:
    # With no extracted entities the candidate lookup used to return [] and local
    # search produced no entities and no chunks; it now maps the raw query onto
    # the entities index like the other sections already do.
    strategy, os_r, neptune_r = _make_lineage_strategy(config)
    query = SearchQuery(query="who founded acme", entity_focus=[], top_k=7)

    result = await strategy.asearch(query)

    os_cfg = config.indexing.opensearch
    entity_calls = [
        q for q in os_r.calls if q.index_prefixes == [os_cfg.entities_index_prefix]
    ]
    assert len(entity_calls) == 1
    assert entity_calls[0].query == "who founded acme"
    assert entity_calls[0].top_k == 7
    assert len(neptune_r.calls) == 1  # graph expansion is seeded
    # The linked chunk and the PageRank's passage hit.
    assert result.metadata["text_unit_count"] == 2


class GatedRetriever(LineageRetriever):
    """Holds the graph expansion until every independent section has started.

    If the community-report / relationship / claim lookups still waited for the
    entity chain, the expansion would never be released and the search would
    time out.
    """

    def __init__(self, tag: str, started: dict[str, int], release, progress) -> None:
        super().__init__(tag)
        self.started = started
        self.release = release
        self.progress = progress

    async def aretrieve(self, query: SearchQuery) -> list[RetrievalResult]:
        prefix = query.index_prefixes[0] if query.index_prefixes else self.tag
        async with self.progress:
            self.started[prefix] = self.started.get(prefix, 0) + 1
            self.progress.notify_all()
        if self.tag == "graph":
            await self.release.wait()
        return await super().aretrieve(query)


async def test_independent_sections_run_concurrently_with_entity_chain(
    config: Config,
) -> None:
    import asyncio

    config.processing.claim_extraction.enabled = True
    config.indexing.opensearch.build_relationship_vector_index = True
    os_cfg = config.indexing.opensearch
    side_prefixes = {
        os_cfg.community_reports_index_prefix,
        os_cfg.relationships_index_prefix,
        os_cfg.claims_index_prefix,
    }
    started: dict[str, int] = {}
    release = asyncio.Event()
    progress = asyncio.Condition()
    strategy, _, _ = _make_strategy(config)
    os_r = GatedRetriever("document", started, release, progress)
    neptune_r = GatedRetriever("graph", started, release, progress)
    strategy.retrievers = {
        RetrieverRole.DOCUMENT.value: os_r,
        RetrieverRole.GRAPH.value: neptune_r,
    }

    async def _release_when_sides_started() -> None:
        async with progress:
            await progress.wait_for(lambda: side_prefixes <= set(started))
        release.set()

    result, _ = await asyncio.wait_for(
        asyncio.gather(strategy.asearch(_query()), _release_when_sides_started()),
        timeout=5,
    )

    sources = {r.source for r in result.results}
    assert {f"{p}-1" for p in side_prefixes} <= sources
    assert result.metadata["text_unit_count"] == 2


class _GraphWithLineage(FakeRetriever):
    """Graph expansion: one generic entity and one specific entity."""

    def __init__(self, generic_units: int, specific_units: int) -> None:
        super().__init__("graph")
        self.lineage = {"generic": generic_units, "specific": specific_units}

    async def aretrieve(self, query: SearchQuery) -> list[RetrievalResult]:
        self.calls.append(query)
        return [
            RetrievalResult(
                content=name,
                score=1.0,
                source=name,
                retriever_type="entity",
                metadata={
                    "id": name,
                    "text_unit_ids": [f"{name}-t{i}" for i in range(count)],
                },
            )
            for name, count in self.lineage.items()
        ]


async def test_generic_entities_are_dropped_from_the_context(config: Config) -> None:
    # search.local_search.entity_frequency_threshold: an entity in more text
    # units is too generic. It was kept out of the text-unit fan-out but still
    # reached the context; it is now dropped from both.
    config.search.local_search.entity_frequency_threshold = 3
    # The support ranking's fetch: the units of the entities kept.
    config.search.local_search.text_unit_ranking = "support"
    strategy, os_r, _ = _make_strategy(config)
    strategy.retrievers[RetrieverRole.GRAPH.value] = _GraphWithLineage(5, 2)

    result = await strategy.asearch(_query())

    entities = [r.source for r in result.results if r.retriever_type == "entity"]
    assert entities == ["specific"]
    (fetch,) = [q for q in os_r.calls if q.filters and "id" in q.filters]
    assert fetch.filters is not None
    assert fetch.filters["id"] == ["specific-t0", "specific-t1"]


class _GraphWithSeedHub(FakeRetriever):
    """Graph expansion: a generic seed, a generic neighbour and a specific one."""

    def __init__(self, units: dict[str, int]) -> None:
        super().__init__("graph")
        self.units = units

    async def aretrieve(self, query: SearchQuery) -> list[RetrievalResult]:
        self.calls.append(query)
        return [
            RetrievalResult(
                content=name,
                score=1.0,
                source=name,
                retriever_type="entity",
                metadata={
                    "id": name,
                    "text_unit_ids": [f"{name}-t{i}" for i in range(count)],
                },
            )
            for name, count in self.units.items()
        ]


@pytest.mark.parametrize(
    ("units", "expected"),
    [
        # A seed above the threshold stays; an expanded hub above it goes.
        ({"SEED": 5, "hub": 5, "specific": 2}, ["SEED", "specific"]),
        # Only generic entities: the seed still keeps the context non-empty.
        ({"SEED": 9, "hub": 9}, ["SEED"]),
    ],
)
async def test_frequency_filter_keeps_the_seeds(
    config: Config, units: dict[str, int], expected: list[str]
) -> None:
    config.search.local_search.entity_frequency_threshold = 3
    # The support ranking's fetch: the units of the entities kept.
    config.search.local_search.text_unit_ranking = "support"
    strategy, os_r, _ = _make_strategy(config)
    seed_id = f"{config.indexing.opensearch.entities_index_prefix}-1"
    units = {seed_id if k == "SEED" else k: v for k, v in units.items()}
    expected = [seed_id if k == "SEED" else k for k in expected]
    strategy.retrievers[RetrieverRole.GRAPH.value] = _GraphWithSeedHub(units)

    result = await strategy.asearch(_query())

    entities = [r.source for r in result.results if r.retriever_type == "entity"]
    assert entities == expected
    (fetch,) = [q for q in os_r.calls if q.filters and "id" in q.filters]
    assert fetch.filters is not None
    assert {tid.rsplit("-t", 1)[0] for tid in fetch.filters["id"]} == set(expected)


async def test_text_unit_fetch_is_capped_at_the_text_quota(config: Config) -> None:
    # Fusion keeps at most the text quota of the linked units, so fetching
    # more only paid for hits that were thrown away.
    config.search.local_search.entity_frequency_threshold = 1000
    strategy, os_r, _ = _make_strategy(config)
    strategy.retrievers[RetrieverRole.GRAPH.value] = _GraphWithLineage(0, 500)
    query = _query(top_k=5)

    await strategy.asearch(query)

    quota = strategy._per_type_quota(query.top_k)["text"]
    (fetch,) = [q for q in os_r.calls if q.filters and "id" in q.filters]
    assert fetch.filters is not None
    # The quota's units, but the PageRank's passage hit, which came with
    # its text.
    assert len(fetch.filters["id"]) == quota - 1 < 500


async def test_failed_side_section_is_retrieved_when_the_entity_chain_fails(
    config: Config,
) -> None:
    # The side sections run while the entity chain does. When both fail (a
    # missing index fails every section), the side sections' error must be
    # consumed with the chain's, not logged later as "exception was never
    # retrieved".
    strategy, _, _ = _make_strategy(config)

    async def missing_index(*_args: object) -> list[RetrievalResult]:
        raise IndexNotFoundError("no index")

    async def chain_fails_later(*_args: object) -> object:
        await asyncio.sleep(0.01)
        raise IndexNotFoundError("no index")

    strategy._retrieve_community_reports = missing_index  # type: ignore[method-assign]
    strategy._retrieve_entity_chain = chain_fails_later  # type: ignore[method-assign]
    unretrieved: list[dict[str, object]] = []
    loop = asyncio.get_running_loop()
    previous = loop.get_exception_handler()
    loop.set_exception_handler(lambda _loop, context: unretrieved.append(context))
    try:
        raised = False
        try:
            await strategy.asearch(_query())
        except IndexNotFoundError:
            raised = True
        assert raised
        await asyncio.sleep(0)
        gc.collect()
    finally:
        loop.set_exception_handler(previous)
    assert unretrieved == []


async def test_a_failed_section_cancels_the_entity_chain(config: Config) -> None:
    # A side section's fatal error (a denied store) left the entity chain
    # and its store requests running until the chain finished.
    from unified_kg_rag.shared.exceptions import StoreAccessDeniedError

    strategy, _, _ = _make_strategy(config)
    cancelled: list[str] = []

    async def denied(*_args: object) -> list[RetrievalResult]:
        raise StoreAccessDeniedError("denied")

    async def slow_chain(*_args: object) -> object:
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            cancelled.append("chain")
            raise
        return {}, {}

    strategy._retrieve_claims = denied  # type: ignore[method-assign]
    strategy._retrieve_entity_chain = slow_chain  # type: ignore[method-assign]
    with pytest.raises(StoreAccessDeniedError):
        await asyncio.wait_for(strategy.asearch(_query()), HANG_GUARD)
    assert cancelled == ["chain"]


class _FindingsDocuments(FakeRetriever):
    """A report whose finding cites entity ``e-f``, and that entity's stored
    record, which a ``document_ids`` filter excludes."""

    def __init__(self, config: Config) -> None:
        super().__init__("document")
        self.o = config.indexing.opensearch

    async def aretrieve(self, query: SearchQuery) -> list[RetrievalResult]:
        if query.index_prefixes == [self.o.community_reports_index_prefix]:
            self.calls.append(query)
            return [
                RetrievalResult(
                    content="공급사 보고서",
                    score=1.0,
                    source="r-1",
                    retriever_type="community",
                    metadata={
                        "id": "r-1",
                        "text_unit_ids": ["m-1"],
                        "findings": [
                            {
                                "summary": "s",
                                "entity_ids": ["e-f"],
                                "relationship_ids": [],
                            }
                        ],
                    },
                )
            ]
        filters = query.filters or {}
        if query.index_prefixes == [self.o.entities_index_prefix] and filters.get(
            "id"
        ) == ["e-f"]:
            self.calls.append(query)
            if filters.get("document_ids"):
                return []
            return [
                RetrievalResult(
                    content="",
                    score=1.0,
                    source="e-f",
                    retriever_type=SectionType.TEXT,
                    metadata={
                        "id": "e-f",
                        "text_unit_ids": ["tu-f"],
                        "document_ids": ["doc-f"],
                    },
                )
            ]
        return await super().aretrieve(query)


@pytest.mark.parametrize("filters", [None, {"document_ids": ["doc-0"]}])
async def test_a_local_report_cites_what_its_findings_cite(
    config: Config, filters: dict[str, list[str]] | None
) -> None:
    # Regression (rv6 backlog): global's key points cited their reports'
    # findings while local's report sections cited the community membership,
    # so the two named different documents for one report. The cited
    # records are read in the namespace alone (the citation applies the
    # filters to their units).
    strategy, _, _ = _make_strategy(config)
    documents = _FindingsDocuments(config)
    strategy.retrievers[RetrieverRole.DOCUMENT.value] = documents

    result = await strategy.asearch(_query(suffix="ns", filters=filters))

    (report,) = [r for r in result.results if r.retriever_type == "community"]
    assert report.metadata["findings_text_unit_ids"] == ["tu-f"]
    assert report.metadata["findings_document_ids"] == ["doc-f"]
    assert report.metadata["text_unit_ids"] == ["m-1"]
    read = [
        q
        for q in documents.calls
        if q.index_prefixes == [config.indexing.opensearch.entities_index_prefix]
        and (q.filters or {}).get("id") == ["e-f"]
    ]
    assert [(q.filters, q.suffix) for q in read] == [({"id": ["e-f"]}, "ns")]
