# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""AWS-free tests of global search's report selection (MS GraphRAG parity).

Global search maps over every report of one cut of the community hierarchy
(``community_depth``), or over a root-down dynamic selection, instead of the
``top_k`` reports most similar to the query. A fake document retriever holds
an indexed hierarchy and applies the filters the strategy sends, so the tests
see which reports reach the map step. The map-reduce pipeline itself is
covered in ``test_global_search_map_reduce.py``.
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import Collection
from types import SimpleNamespace
from typing import Any

import networkx as nx
import pytest
from botocore.exceptions import ClientError

from tests.fixtures.fakes.chat_models import ScriptedLLMFactory
from tests.fixtures.fakes.retrievers import opensearch_fields_for
from unified_kg_rag.adapters.retrieval.base import BaseGraphRAGRetriever
from unified_kg_rag.adapters.retrieval.hybrid_scorer import HybridScorer
from unified_kg_rag.adapters.search_strategies import (
    global_search as global_search_module,
)
from unified_kg_rag.adapters.search_strategies.global_search import GlobalSearchStrategy
from unified_kg_rag.adapters.storage.filter_schema import (
    IndexLimits,
)
from unified_kg_rag.domain.ingestion.community_clustering import (
    build_hierarchy,
    hierarchical_communities,
)
from unified_kg_rag.domain.ingestion.community_hierarchy import (
    LEAF_CUT_DEPTH,
    attach_report_hierarchy,
    max_cut_depth,
)
from unified_kg_rag.domain.models import (
    Community,
    CommunityReport,
    Config,
    RetrievalResult,
    SearchQuery,
)
from unified_kg_rag.domain.models.config import CommunityDetectionConfig
from unified_kg_rag.domain.retrieval.abstention import (
    NO_CONTEXT_REASON_KEY,
    REASON_NO_RELEVANT_REPORT,
    REASON_NO_REPORTS,
)
from unified_kg_rag.domain.retrieval.filters import (
    FilterFields,
)
from unified_kg_rag.shared import ConfigurationError, InvalidFilterError
from unified_kg_rag.shared import logging as shared_logging

pytestmark = pytest.mark.unit

#            R0                       R1
#          /    \                     |
#        A        B (leaf)            C
#      /   \                        /   \
#    A1     A2                    C1     C2
HIERARCHY: dict[str, tuple[str, list[str]]] = {
    "R0": ("", ["A", "B"]),
    "R1": ("", ["C"]),
    "A": ("R0", ["A1", "A2"]),
    "B": ("R0", []),
    "C": ("R1", ["C1", "C2"]),
    "A1": ("A", []),
    "A2": ("A", []),
    "C1": ("C", []),
    "C2": ("C", []),
}
REPORTS_PREFIX = Config().indexing.opensearch.community_reports_index_prefix
TEXT_PREFIX = Config().indexing.opensearch.text_units_index_prefix


def _documents(*, with_hierarchy: bool = True) -> list[dict[str, Any]]:
    communities = [
        Community(id=cid, name=cid, level="0", parent=parent, children=children)
        for cid, (parent, children) in HIERARCHY.items()
    ]
    reports = [
        CommunityReport(id=f"r-{cid}", name=cid, community_id=cid, rank=i)
        for i, cid in enumerate(HIERARCHY)
    ]
    if with_hierarchy:
        attach_report_hierarchy(reports, communities)
    return [_report_document(r) for r in reports]


def _report_document(r: CommunityReport) -> dict[str, Any]:
    """The fields of an indexed report the cut and the selection read."""
    return {
        "community_id": r.community_id,
        "rank": r.rank,
        "depth": r.depth,
        "min_cut_depth": r.min_cut_depth,
        "max_cut_depth": max_cut_depth(r),
        "parent_community_id": r.parent_community_id,
        "child_community_ids": r.child_community_ids,
    }


def _matches(value: Any, condition: Any) -> bool:
    if isinstance(condition, dict):
        if value is None:
            return False
        return all(
            {"lte": value <= b, "gte": value >= b, "lt": value < b, "gt": value > b}[op]
            for op, b in condition.items()
        )
    if isinstance(condition, list):
        return value in condition
    return value == condition


class _ReportStore:
    """A document retriever over the indexed hierarchy that applies filters.

    A text-less query is a browse ordered by rank; a query with text ranks
    by the query word appearing in the report's community id (similarity).
    """

    def __init__(
        self,
        documents: list[dict[str, Any]],
        window: int = 10000,
        record: dict[str, Any] | None = None,
    ) -> None:
        self.documents = documents
        self.window = window  # the hits one search returns (max_result_window)
        self.record = record  # the namespace's build record
        self.calls: list[SearchQuery] = []
        self.root_depth_reads = 0
        self.root_depth_unknown = False  # the store cannot tell

    async def aread_build_record(self, suffix: str | None) -> dict[str, Any] | None:
        return self.record

    async def aholds_root_depth_reports(self, suffix: str | None) -> bool | None:
        self.root_depth_reads += 1
        if self.root_depth_unknown:
            return None
        return any(d.get("min_cut_depth") is None for d in self.documents)

    async def aindex_limits(self, prefix: str, suffix: str | None) -> IndexLimits:
        return IndexLimits(max_result_window=self.window)

    def filter_fields_for(self, prefixes: Collection[str]) -> FilterFields:
        return opensearch_fields_for(Config(), prefixes)

    async def aretrieve(self, query: SearchQuery) -> list[RetrievalResult]:
        self.calls.append(query)
        if query.index_prefixes != [REPORTS_PREFIX]:
            return [
                RetrievalResult(
                    content="chunk", score=0.5, source="t0", retriever_type="text"
                )
            ]
        filters = query.filters or {}
        hits = [
            d
            for d in self.documents
            if all(_matches(d.get(k), v) for k, v in filters.items())
        ]
        if query.query:
            hits.sort(key=lambda d: d["community_id"] not in query.query)
        else:
            hits.sort(key=lambda d: -d["rank"])
        return [
            RetrievalResult(
                content=f"report {d['community_id']}",
                score=0.5,
                source=f"r-{d['community_id']}",
                retriever_type="community",
                metadata=dict(d),
            )
            for d in hits[: min(query.top_k * query.retrieval_multiplier, self.window)]
        ]


class _MapChain:
    """Map chain recording which reports each call rated."""

    def __init__(self) -> None:
        self.reports: list[str] = []
        self.configs: list[Any] = []

    def invoke(self, single_input: dict, config: Any = None) -> str:
        self.configs.append(config)
        self.reports.append(single_input["reports"])
        return json.dumps({"points": [{"description": "a point", "score": 50}]})

    async def ainvoke(self, single_input: dict, config: Any = None) -> str:
        return self.invoke(single_input, config)


class _Rater:
    """Rates a report 4 of 5 when its community is in ``relevant``, else 0
    (MS GraphRAG's JSON rating)."""

    def __init__(self, relevant: set[str], fail: Exception | None = None) -> None:
        self.relevant = relevant
        self.fail = fail
        self.rated: list[str] = []
        self.configs: list[Any] = []

    async def ainvoke(self, inputs: dict, config: Any = None) -> str:
        community = inputs["community_summary"].removeprefix("report ")
        self.rated.append(community)
        self.configs.append(config)
        if self.fail is not None:
            raise self.fail
        rating = 4 if community in self.relevant else 0
        return json.dumps({"reason": "r", "rating": rating})


class _Tokens:
    def count_tokens_many(self, texts: list[str]) -> list[int]:
        return [10] * len(texts)


def _strategy(
    store: _ReportStore | None = None, **settings: Any
) -> GlobalSearchStrategy:
    config = Config()
    config.providers.rerank.kind = "none"
    config.processing.ignore_errors = settings.pop("ignore_errors", False)
    gs = config.search.global_search
    # Map even a cut of one or two reports.
    gs.map_reduce_min_results = 1
    # Unvalidated: a test may map with a budget below the setting's floor.
    gs = gs.model_copy(update=settings)
    config.search.global_search = gs
    strat = GlobalSearchStrategy.__new__(GlobalSearchStrategy)
    strat.config = config
    strat.global_search_config = gs
    strat.ignore_errors = config.processing.ignore_errors
    strat.max_concurrency = 4
    strat.retrievers = {"document": store or _ReportStore(_documents())}
    strat.hybrid_scorer = HybridScorer(config)
    strat.token_manager = _Tokens()  # type: ignore[assignment]
    strat.map_rater = _MapChain()
    # The output fixer's model: it cannot repair what it is shown.
    strat.providers = SimpleNamespace(  # type: ignore[assignment]
        llm_factory=ScriptedLLMFactory(lambda _system, _human: "still no JSON")
    )
    return strat


def _mapped(strat: GlobalSearchStrategy) -> set[str]:
    text = "\n".join(strat.map_rater.reports)  # type: ignore[attr-defined]
    return {cid for cid in HIERARCHY if f"report {cid}\n" in text + "\n"}


# --------------------------------------------------------------------------- #
# Fixed cut (default)
# --------------------------------------------------------------------------- #


def test_defaults_follow_ms_graphrag() -> None:
    config = Config()
    gs = config.search.global_search
    assert gs.community_depth == 2  # MS GraphRAG's community_level default
    assert gs.use_dynamic_selection is False
    assert gs.map_context_tokens == 12000  # data_max_tokens
    assert gs.text_unit_slots == 0
    strategy = GlobalSearchStrategy(config=config, retrievers={})
    assert not hasattr(strategy, "community_relevance_scorer")


@pytest.mark.parametrize(
    ("depth", "cut"),
    [(0, {"R0", "R1"}), (1, {"A", "B", "C"}), (2, {"A1", "A2", "B", "C1", "C2"})],
)
async def test_every_report_of_the_cut_is_mapped(depth: int, cut: set[str]) -> None:
    # Regression: the map step saw the query.top_k reports most similar to
    # the query, whatever the corpus, rather than a level of the hierarchy.
    strat = _strategy(community_depth=depth, map_context_tokens=20)
    result = await strat.asearch(SearchQuery(query="themes", top_k=1))

    assert _mapped(strat) == cut
    assert result.metadata["global_mapped_report_count"] == len(cut)
    # Two reports of 10 tokens per 20-token map call.
    assert result.metadata["global_map_call_count"] == (len(cut) + 1) // 2
    assert result.metadata["global_level_capped"] is False
    assert {
        r.metadata["community_id"]
        for r in result.results
        if not r.metadata.get("synthesized")
    } == cut


async def test_the_cut_is_a_browse_without_query_text() -> None:
    store = _ReportStore(_documents())
    strat = _strategy(store)
    await strat.asearch(SearchQuery(query="themes", filters={"attr_x": "y"}))
    browse = store.calls[0]
    assert browse.query == ""
    assert browse.index_prefixes == [REPORTS_PREFIX]
    # The caller's filters narrow the cut.
    assert browse.filters == {
        "attr_x": "y",
        "depth": {"lte": 2},
        "max_cut_depth": {"gte": 2},
    }


async def test_a_cut_over_the_cap_gives_way_to_the_deepest_cut_that_fits() -> None:
    # Regression: a depth-2 cut of 5 reports over a cap of 3 mapped the 3
    # most similar, leaving entities of the other two out; the depth-1 cut
    # covers them all in 3 broader reports.
    store = _ReportStore(_documents())
    strat = _strategy(store, max_reports_per_level=3)
    result = await strat.asearch(SearchQuery(query="C1 C2 themes"))

    assert _mapped(strat) == {"A", "B", "C"}
    assert result.metadata["global_level_capped"] is False
    assert result.metadata["global_cut_depth"] == 1
    assert [c.filters["depth"] for c in store.calls] == [{"lte": 2}, {"lte": 1}]
    assert all(not c.query for c in store.calls)


async def test_a_depth_past_the_hierarchy_steps_down_from_the_deepest_one() -> None:
    # community_depth 2000 ("a large value = the leaves") over a cap
    # walked 1,998 empty depths, one browse each (25.9 s on a 450-document
    # store), before the depth-1 cut that fits. The walk starts at the
    # deepest stored depth (2), found in ceil(log2(2001)) = 11 probes.
    store = _ReportStore(_documents())
    strat = _strategy(store, max_reports_per_level=3, community_depth=2000)
    result = await strat.asearch(SearchQuery(query="C1 C2 themes"))

    assert _mapped(strat) == {"A", "B", "C"}
    assert result.metadata["global_cut_depth"] == 1
    browses = [c.filters for c in store.calls if "max_cut_depth" in c.filters]
    assert [f["depth"] for f in browses] == [{"lte": 2000}, {"lte": 1}]
    probes = [c.filters for c in store.calls if c.top_k == 1]
    assert len(probes) == 11
    assert all(set(f) == {"depth"} for f in probes)


async def test_a_depth_the_hierarchy_can_reach_walks_without_probes() -> None:
    # Under graph.community_detection.max_levels (5) the walk is as before:
    # no probe at the default depth 2.
    store = _ReportStore(_documents())
    strat = _strategy(store, max_reports_per_level=3, community_depth=4)
    result = await strat.asearch(SearchQuery(query="C1 C2 themes"))
    assert result.metadata["global_cut_depth"] == 1
    assert [c.filters["depth"] for c in store.calls] == [
        {"lte": d} for d in (4, 3, 2, 1)
    ]


async def test_a_failed_depth_probe_walks_every_depth() -> None:
    # A probe that failed tells nothing: the walk does not skip a depth
    # that may hold the cut that fits.
    class _FailingProbes(_ReportStore):
        async def aretrieve(self, query: SearchQuery) -> list[RetrievalResult]:
            if query.top_k == 1 and set(query.filters or {}) == {"depth"}:
                self.calls.append(query)
                raise RuntimeError("probe failed")
            return await super().aretrieve(query)

    store = _FailingProbes(_documents())
    strat = _strategy(
        store, max_reports_per_level=3, community_depth=6, ignore_errors=True
    )
    result = await strat.asearch(SearchQuery(query="C1 C2 themes"))
    assert result.metadata["global_cut_depth"] == 1
    browses = [c.filters for c in store.calls if "max_cut_depth" in c.filters]
    assert [f["depth"] for f in browses] == [{"lte": d} for d in range(6, 0, -1)]


@pytest.mark.timeout(300)
async def test_a_large_corpus_cut_over_the_cap_steps_to_a_coarser_level() -> None:
    # Regression (#828): on a 6,000-entity graph the depth-0 cut (the first
    # Leiden pass) holds 132 reports, over the cap of 99; the step-down
    # stopped at depth 0 and mapped the 99 depth-2 reports most similar to
    # the query. The coarser levels above the first pass (negative depths)
    # cover every entity in fewer reports, the entities whose first-pass
    # community has no coarser parent included.
    graph = nx.relabel_nodes(
        nx.planted_partition_graph(150, 40, 0.3, 0.6 / 6000 * 2, seed=1),
        lambda n: f"e{n:05d}",
    )
    for u, v in graph.edges():
        graph[u][v]["weight"] = 1.0
    detection = CommunityDetectionConfig()  # the defaults
    hierarchy = build_hierarchy(graph, detection)
    built, _ = hierarchical_communities(
        hierarchy.partitions, (), hierarchy.first_pass_levels
    )
    communities = [
        Community(
            id=c.community_id,
            name=c.label,
            level=str(c.level),
            parent=c.parent_id or "",
            children=c.children_ids,
            depth=c.depth,
        )
        for c in built.values()
    ]
    reports = [
        CommunityReport(
            id=f"r-{c.id}", name=c.id, community_id=c.id, rank=float(len(c.id))
        )
        for c in communities
    ]
    attach_report_hierarchy(reports, communities)
    store = _ReportStore([_report_document(r) for r in reports])
    strat = _strategy(store)
    cap = await strat._report_cap(None)
    first_pass = [r for r in reports if r.depth == 0]
    assert len(first_pass) > cap  # the depth-0 cut no longer fits

    result = await strat.asearch(SearchQuery(query="supply chain themes"))

    assert result.metadata["global_level_capped"] is False
    assert result.metadata["global_cut_depth"] < 0
    mapped = [
        r.metadata["community_id"]
        for r in result.results
        if not r.metadata.get("synthesized")
    ]
    assert 0 < len(mapped) <= cap
    # The cut covers every entity once.
    members = [built[c].nodes for c in mapped]
    assert sum(map(len, members)) == graph.number_of_nodes()
    assert set().union(*members) == set(graph.nodes)


# Two coarser levels above the first pass (Community.depth), as in
# test_community_hierarchy: K groups J and the first-pass root I; Z has no
# coarser parent.
COARSER: dict[str, tuple[int, str, list[str]]] = {
    "K": (-2, "", ["J", "I"]),
    "J": (-1, "K", ["G", "H"]),
    "G": (0, "J", []),
    "H": (0, "J", []),
    "I": (0, "K", ["I1", "I2"]),
    "I1": (1, "I", []),
    "I2": (1, "I", []),
    "Z": (0, "", []),
}


def _coarser_documents(*, with_min_cut_depth: bool = True) -> list[dict[str, Any]]:
    communities = [
        Community(
            id=cid, name=cid, level="0", parent=parent, children=children, depth=depth
        )
        for cid, (depth, parent, children) in COARSER.items()
    ]
    reports = [
        CommunityReport(id=f"r-{cid}", name=cid, community_id=cid, rank=i)
        for i, cid in enumerate(COARSER)
    ]
    attach_report_hierarchy(reports, communities)
    # Every report passes the tests' document filter.
    documents = [{**_report_document(r), "attr_x": "y"} for r in reports]
    if not with_min_cut_depth:
        # Written before the field: the cuts at 0 or deeper still select.
        for document in documents:
            del document["min_cut_depth"]
    return documents


def _coarser_probes(store: _ReportStore) -> list[dict[str, Any]]:
    """The filters of the probes for a coarser level."""
    return [
        c.filters
        for c in store.calls
        if c.filters and "max_cut_depth" not in c.filters and "depth" in c.filters
    ]


def _coarser_mapped(strat: GlobalSearchStrategy) -> set[str]:
    text = "\n".join(strat.map_rater.reports) + "\n"  # type: ignore[attr-defined]
    return {cid for cid in COARSER if f"report {cid}\n" in text}


@pytest.mark.parametrize(
    ("cap", "mapped", "used"),
    [(4, {"G", "H", "I", "Z"}, 0), (3, {"J", "I", "Z"}, -1), (2, {"K", "Z"}, -2)],
)
async def test_the_step_down_continues_into_the_coarser_levels(
    cap: int, mapped: set[str], used: int
) -> None:
    # RV1-A1: the step-down stopped at depth 0 (the first Leiden pass).
    store = _ReportStore(_coarser_documents())
    strat = _strategy(store, max_reports_per_level=cap)
    result = await strat.asearch(SearchQuery(query="themes", filters={"attr_x": "y"}))

    assert _coarser_mapped(strat) == mapped
    assert result.metadata["global_level_capped"] is False
    assert result.metadata["global_cut_depth"] == used
    # The probe for a coarser level reads the hierarchy, not the caller's
    # filters, which narrow each cut it browses.
    assert _coarser_probes(store) == [
        {"depth": {"lte": d}, "min_cut_depth": {"lte": d}}
        for d in range(-1, used - 1, -1)
    ]
    browses = [c for c in store.calls if "max_cut_depth" in (c.filters or {})]
    assert browses and all(c.filters["attr_x"] == "y" for c in browses)


async def test_the_step_down_stops_at_the_coarsest_level() -> None:
    store = _ReportStore(_coarser_documents())
    strat = _strategy(store, max_reports_per_level=1)
    result = await strat.asearch(SearchQuery(query="I1 themes"))

    assert result.metadata["global_level_capped"] is True
    assert result.metadata["global_cut_depth"] == 2
    assert _coarser_mapped(strat) == {"I1"}
    # Down to -2, the coarsest level, and one probe past it.
    assert _coarser_probes(store)[-1] == {
        "depth": {"lte": -3},
        "min_cut_depth": {"lte": -3},
    }


async def test_the_step_down_logs_the_cut_it_maps(
    caplog: pytest.LogCaptureFixture,
) -> None:
    strat = _strategy(_ReportStore(_coarser_documents()), max_reports_per_level=3)
    with caplog.at_level("WARNING"):
        await strat.asearch(SearchQuery(query="themes", filters={"attr_x": "y"}))

    assert "mapping the cut at depth -1 (3 reports)" in caplog.text
    assert "depth--" not in caplog.text


class _FilterIgnoringStore(_ReportStore):
    """A store that ignores the coarser-cut probe's filter: it answers the
    probe with the highest-ranked report, whatever its depth."""

    async def aretrieve(self, query: SearchQuery) -> list[RetrievalResult]:
        if query.filters and "min_cut_depth" in query.filters:
            if "max_cut_depth" not in query.filters:
                self.calls.append(query)
                hits = await super().aretrieve(query.model_copy(update={"filters": {}}))
                return hits[:1]
        return await super().aretrieve(query)


async def test_the_probe_reads_the_depth_off_its_hit() -> None:
    # A probe answered by a report below the step (here the highest-ranked
    # one, at depth 0) finds no coarser level: the step-down would not end.
    store = _FilterIgnoringStore(_coarser_documents())
    assert {d["community_id"]: d["depth"] for d in store.documents}["Z"] == 0
    strat = _strategy(store, max_reports_per_level=3)
    result = await strat.asearch(SearchQuery(query="themes"))

    assert result.metadata["global_cut_depth"] == 2
    assert result.metadata["global_level_capped"] is True
    assert len(_coarser_probes(store)) == 1


# A namespace's build record: its last full build by ``release``, as
# IndexBuildRecord.full_build keeps it for an incremental record.
def _incremental_record(release: str) -> dict[str, Any]:
    return {"mode": "incremental", "full_build": {"package_version": release}}


def _mixed_documents() -> list[dict[str, Any]]:
    """A 0.3.0 full build's reports (four leaf roots at depth 0, written
    without ``min_cut_depth``) beside the reports an incremental run of this
    release wrote for its delta (COARSER, with the field)."""
    old = [
        {
            "community_id": f"O{i}",
            "rank": 100 + i,
            "depth": 0,
            "max_cut_depth": LEAF_CUT_DEPTH,
            "parent_community_id": "",
            "child_community_ids": [],
            "attr_x": "y",
        }
        for i in range(4)
    ]
    return old + _coarser_documents()


@pytest.mark.parametrize(
    "record",
    [
        _incremental_record("0.3.0"),
        {"mode": "full", "package_version": "0.3.0"},
        # The 0.3.0 record was lost and a no-op run
        # rewrote it, dated by the release that rewrote it.
        {"mode": "full", "package_version": "0.4.0.dev0"},
        {"mode": "full", "package_version": None},
        # The record cannot be read (a principal without the
        # mapping grant): read as none.
        None,
    ],
    ids=["incremental-0.3.0", "full-0.3.0", "rewritten", "unknown", "unreadable"],
)
async def test_a_store_holding_reports_without_the_cut_bounds_stops_at_depth_0(
    record: dict[str, Any] | None,
) -> None:
    # The probe found the delta's coarser level, whose cut (J, I, Z)
    # held none of the old reports, and that was mapped, uncapped.
    # The gate read the build record, which a rewrite dates wrong and a
    # search-only principal cannot read; it reads the reports now.
    store = _ReportStore(_mixed_documents(), record=record)
    strat = _strategy(store, max_reports_per_level=4)
    result = await strat.asearch(SearchQuery(query="themes", filters={"attr_x": "y"}))

    assert result.metadata["global_cut_depth"] == 2
    assert result.metadata["global_level_capped"] is True
    # Stopped before any probe for a coarser level.
    assert _coarser_probes(store) == []
    assert store.root_depth_reads == 1


@pytest.mark.parametrize(
    "record", [_incremental_record("0.4.0"), _incremental_record("0.3.0"), None]
)
async def test_a_store_whose_reports_hold_the_cut_bounds_steps_past_depth_0(
    record: dict[str, Any] | None,
) -> None:
    # Whatever the record says: the reports tell.
    store = _ReportStore(_coarser_documents(), record=record)
    strat = _strategy(store, max_reports_per_level=3)
    result = await strat.asearch(SearchQuery(query="themes", filters={"attr_x": "y"}))

    assert result.metadata["global_cut_depth"] == -1
    assert result.metadata["global_level_capped"] is False
    assert _coarser_mapped(strat) == {"J", "I", "Z"}


async def test_the_old_report_gate_reads_the_querys_namespace() -> None:
    # The gate asked the store about the default namespace, which
    # holds no reports (False): a tenant holding a 0.3.0 report stepped
    # below depth 0 and its delta's coarser cut covered the delta alone.
    class _Tenant(_ReportStore):
        async def aholds_root_depth_reports(self, suffix: str | None) -> bool | None:
            if suffix != "tenant-a":
                return False  # no reports index there
            return await super().aholds_root_depth_reports(suffix)

    store = _Tenant(_mixed_documents())
    strat = _strategy(store, max_reports_per_level=4)
    result = await strat.asearch(
        SearchQuery(query="themes", filters={"attr_x": "y"}, suffix="tenant-a")
    )

    assert result.metadata["global_cut_depth"] == 2
    assert result.metadata["global_level_capped"] is True
    assert _coarser_probes(store) == []


async def test_a_store_that_cannot_tell_its_reports_stops_at_depth_0() -> None:
    store = _ReportStore(_coarser_documents(), record=_incremental_record("0.4.0"))
    store.root_depth_unknown = True
    strat = _strategy(store, max_reports_per_level=3)
    result = await strat.asearch(SearchQuery(query="themes", filters={"attr_x": "y"}))

    assert result.metadata["global_cut_depth"] == 2
    assert result.metadata["global_level_capped"] is True
    assert _coarser_probes(store) == []


class _DefaultDepthStore(_ReportStore):
    """A custom document retriever that leaves the old-report gate at the
    base class's "cannot tell" default."""

    aholds_root_depth_reports = BaseGraphRAGRetriever.aholds_root_depth_reports


async def test_a_retriever_left_at_the_gates_default_is_warned_of_once(
    caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The default answers None, so the cut stays at depth 0 above the
    # cap; the extender is told why, once, by the retriever's class.
    monkeypatch.setattr(shared_logging, "_warned_once", set())
    store = _DefaultDepthStore(
        _coarser_documents(), record=_incremental_record("0.4.0")
    )
    strat = _strategy(store, max_reports_per_level=3)
    with caplog.at_level("WARNING", logger=global_search_module.__name__):
        for _ in range(2):
            result = await strat.asearch(SearchQuery(query="themes"))

    assert result.metadata["global_cut_depth"] == 2
    assert _coarser_probes(store) == []
    warned = [r.getMessage() for r in caplog.records if "depth 0" in r.getMessage()]
    assert len(warned) == 1
    assert "_DefaultDepthStore leaves aholds_root_depth_reports" in warned[0]


class _OtherDefaultDepthStore(_DefaultDepthStore):
    """A second custom retriever class left at the gate's default."""


async def test_each_retriever_class_left_at_the_gates_default_is_warned_of(
    caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The warning is once per class, so a second class is told too
    # (a key without the class name warned of the first one only).
    monkeypatch.setattr(shared_logging, "_warned_once", set())
    with caplog.at_level("WARNING", logger=global_search_module.__name__):
        for cls in (_DefaultDepthStore, _OtherDefaultDepthStore, _DefaultDepthStore):
            store = cls(_coarser_documents(), record=_incremental_record("0.4.0"))
            strat = _strategy(store, max_reports_per_level=3)
            await strat.asearch(SearchQuery(query="themes"))

    warned = [r.getMessage() for r in caplog.records if "depth 0" in r.getMessage()]
    assert [m.split()[0] for m in warned] == [
        "_DefaultDepthStore",
        "_OtherDefaultDepthStore",
    ]


async def test_a_retriever_that_answers_none_itself_is_not_warned_of_here(
    caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Its own None (OpenSearch's failed probe) logs its own WARNING.
    monkeypatch.setattr(shared_logging, "_warned_once", set())
    store = _ReportStore(_coarser_documents(), record=_incremental_record("0.4.0"))
    store.root_depth_unknown = True
    strat = _strategy(store, max_reports_per_level=3)
    with caplog.at_level("WARNING", logger=global_search_module.__name__):
        await strat.asearch(SearchQuery(query="themes"))

    assert not [r for r in caplog.records if "depth 0" in r.getMessage()]


async def test_reports_written_without_the_shallowest_cut_stop_at_depth_0() -> None:
    # Their negative cuts would select only the reports at that depth, not
    # the communities beside them (Z): the most similar are mapped instead.
    store = _ReportStore(_coarser_documents(with_min_cut_depth=False))
    strat = _strategy(store, max_reports_per_level=3)
    result = await strat.asearch(SearchQuery(query="I1 G themes"))

    assert result.metadata["global_level_capped"] is True
    assert result.metadata["global_cut_depth"] == 2
    # The reports tell before any probe for a coarser level.
    assert _coarser_probes(store) == []


async def test_a_cut_no_depth_fits_maps_the_most_similar_reports() -> None:
    store = _ReportStore(_documents())
    strat = _strategy(store, max_reports_per_level=1)
    result = await strat.asearch(SearchQuery(query="C1 themes"))

    assert _mapped(strat) == {"C1"}
    assert result.metadata["global_level_capped"] is True
    assert result.metadata["global_cut_depth"] == 2
    similar = store.calls[-1]
    assert similar.query == "C1 themes"
    assert similar.top_k == 1
    assert similar.filters == store.calls[0].filters


@pytest.mark.parametrize("kept", [True, False])
async def test_a_failed_knn_half_maps_the_reports_the_lexical_half_found(
    kept: bool,
) -> None:
    # A kNN-only fault (a k-NN circuit breaker) on the most-similar report
    # search: the retriever ranks the lexical half's hits alone and records
    # the kNN half as the query's failed read. Global answers from the
    # reports it read; when the map kept no point of them the query failed
    # with "Retrieval found no context", which read as an empty corpus
    # slice rather than as the failed half.
    from unified_kg_rag.adapters.retrieval.base import (
        failed_store_reads,
        query_scope,
        record_absorbed_failure,
    )
    from unified_kg_rag.application.retrieval.rag_chain import (
        GraphRAGChain,
        _raise_if_reads_failed,
    )
    from unified_kg_rag.shared.exceptions import RetrievalFailedError

    class _KnnHalfFailing(_ReportStore):
        async def aretrieve(self, query: SearchQuery) -> list[RetrievalResult]:
            if query.query:  # the most-similar search, a hybrid one
                record_absorbed_failure(
                    "kNN search on reports", RuntimeError("circuit breaker")
                )
            return await super().aretrieve(query)

    strat = _strategy(
        _KnnHalfFailing(_documents()),
        max_reports_per_level=1,
        # The map's every point scores 50: kept or not.
        map_relevance_threshold=0 if kept else 100,
    )
    with query_scope():
        result = await strat.asearch(SearchQuery(query="C1 themes"))
        assert _mapped(strat) == {"C1"}
        assert [label for label, _ in failed_store_reads()] == ["kNN search on reports"]
        assert [d["reason"] for d in result.metadata["degraded"]] == [
            "kNN search on reports"
        ]
        if kept:
            assert result.results
            assert result.metadata["map_reduce_applied"] is True
            return
        assert result.results == []
        assert result.metadata["map_reduce_no_relevant_points"] is True
        # The reason the chain computes, not a fixed one: the strategy's own
        # ("the map kept nothing") must not hide the failed half.
        reason = GraphRAGChain._no_context_reason({"search_results": result})
        with pytest.raises(RetrievalFailedError) as raised:
            _raise_if_reads_failed(reason)
    assert str(raised.value).startswith(
        "A store read the query needed failed (kNN search on reports: RuntimeError)"
    )
    assert "found no context" not in str(raised.value)


async def test_a_report_key_filter_over_the_cap_maps_the_most_similar() -> None:
    # Regression: the cut stepped down to depth 1, where the leaves the
    # filter names are only B, and mapped B alone as the complete cut.
    store = _ReportStore(_documents())
    strat = _strategy(store, max_reports_per_level=3)
    leaves = ["A1", "A2", "B", "C1", "C2"]
    result = await strat.asearch(
        SearchQuery(query="C1 C2 themes", filters={"community_id": leaves})
    )

    mapped = _mapped(strat)
    assert {"C1", "C2"} <= mapped <= set(leaves)
    assert len(mapped) == 3
    assert result.metadata["global_level_capped"] is True
    assert result.metadata["global_cut_depth"] == 2
    assert [c.filters["depth"] for c in store.calls if not c.query] == [{"lte": 2}]


async def test_a_document_filter_over_the_cap_still_steps_down() -> None:
    store = _ReportStore([{**d, "attr_x": "y"} for d in _documents()])
    strat = _strategy(store, max_reports_per_level=3)
    result = await strat.asearch(SearchQuery(query="themes", filters={"attr_x": "y"}))

    assert _mapped(strat) == {"A", "B", "C"}
    assert result.metadata["global_cut_depth"] == 1


@pytest.mark.parametrize("key", ["n_tokens", "text"])
async def test_a_text_unit_filter_over_the_cap_still_steps_down(key: str) -> None:
    # Regression: every key but a document filter was taken for a report
    # key, so a filter only the text units declare (text_unit_slots) mapped
    # the 3 most similar reports of the depth-2 cut instead of the depth-1
    # cut, which covers every entity.
    class _Dropping(_ReportStore):
        async def aretrieve(self, query: SearchQuery) -> list[RetrievalResult]:
            # As the retriever does: the reports index lacks the key.
            filters = {k: v for k, v in (query.filters or {}).items() if k != key}
            return await super().aretrieve(
                query.model_copy(update={"filters": filters})
            )

    store = _Dropping(_documents())
    strat = _strategy(store, max_reports_per_level=3, text_unit_slots=2)
    value: Any = {"gte": 1} if key == "n_tokens" else "partners"
    result = await strat.asearch(SearchQuery(query="themes", filters={key: value}))

    assert _mapped(strat) == {"A", "B", "C"}
    assert result.metadata["global_cut_depth"] == 1
    assert result.metadata["global_level_capped"] is False


async def test_the_report_keys_are_the_document_retrievers() -> None:
    # Regression: the step-down read the OpenSearch reports schema whatever
    # the document retriever was: a backend declaring a report key of its
    # own mapped a shallower cut its filter does not pass, one without a
    # schema (every key) likewise.
    class _Declaring(_ReportStore):
        def __init__(self, declared: FilterFields | None) -> None:
            super().__init__(_documents())
            self.declared = declared

        def filter_fields_for(self, prefixes: Collection[str]) -> FilterFields | None:
            return self.declared

        async def aretrieve(self, query: SearchQuery) -> list[RetrievalResult]:
            filters = {k: v for k, v in (query.filters or {}).items() if k != "tier"}
            return await super().aretrieve(
                query.model_copy(update={"filters": filters})
            )

    for declared in (FilterFields(frozenset({"tier"})), None):
        strat = _strategy(_Declaring(declared), max_reports_per_level=3)
        result = await strat.asearch(
            SearchQuery(query="themes", filters={"tier": "gold"})
        )
        assert result.metadata["global_level_capped"] is True, declared
    strat = _strategy(_Declaring(FilterFields(frozenset())), max_reports_per_level=3)
    result = await strat.asearch(SearchQuery(query="themes", filters={"tier": "gold"}))
    assert result.metadata["global_cut_depth"] == 1


async def test_a_live_window_below_the_cap_bounds_it() -> None:
    # Regression: the cap followed max_query_size only. Under a reports
    # index created with max_result_window 4, the probe for 100 got 4 of the
    # depth-2 cut's 5 reports, read as the whole cut: one report was left
    # out with no global_level_capped and no fallback.
    store = _ReportStore(_documents(), window=4)
    strat = _strategy(store)
    result = await strat.asearch(SearchQuery(query="themes"))

    assert store.calls[0].top_k == 4
    assert result.metadata["global_cut_depth"] == 1
    assert _mapped(strat) == {"A", "B", "C"}


async def test_the_cap_follows_the_reports_index_of_the_querys_suffix() -> None:
    # The cap reads the live window of the community-reports index under the
    # query's suffix, not another index's or the unsuffixed one's.
    class _Scoped(_ReportStore):
        async def aindex_limits(self, prefix: str, suffix: str | None) -> IndexLimits:
            small = prefix == REPORTS_PREFIX and suffix == "v2"
            return IndexLimits(max_result_window=4 if small else 10000)

    store = _Scoped(_documents())
    strat = _strategy(store)
    result = await strat.asearch(SearchQuery(query="themes", suffix="v2"))

    assert store.calls[0].top_k == 4
    assert result.metadata["global_cut_depth"] == 1


async def test_a_cut_of_exactly_the_cap_is_complete() -> None:
    # Regression: a cut of exactly max_reports_per_level reports was taken
    # for a truncated one and re-fetched by similarity.
    store = _ReportStore(_documents())
    strat = _strategy(store, max_reports_per_level=5)
    result = await strat.asearch(SearchQuery(query="themes"))
    assert result.metadata["global_level_capped"] is False
    assert result.metadata["global_cut_depth"] == 2
    assert _mapped(strat) == {"A1", "A2", "B", "C1", "C2"}
    assert store.calls[0].top_k == 6


def test_the_fan_out_uses_the_search_concurrency() -> None:
    # The map calls and the dynamic selection's ratings are query-time work:
    # processing.max_concurrency is the ingestion knob.
    config = Config()
    config.search.max_concurrency = 3
    config.processing.max_concurrency = 40
    strat = GlobalSearchStrategy(config, {})
    assert strat.max_concurrency == 3


async def test_the_cap_leaves_the_probe_room_in_the_store_page() -> None:
    strat = _strategy(max_reports_per_level=500)
    strat.config.indexing.opensearch.max_query_size = 100
    assert await strat._report_cap(None) == 99


async def test_a_cut_of_exactly_the_cap_is_complete_at_the_defaults() -> None:
    # Regression: at the defaults (max_reports_per_level == max_query_size ==
    # 100) the probe could ask for no more than the cap, so a cut of exactly
    # the cap counted as truncated.
    strat = _strategy()

    cap = await strat._report_cap(None)

    class _Page:
        async def aindex_limits(self, prefix: str, suffix: str | None) -> IndexLimits:
            return IndexLimits()

        async def aretrieve(self, query: SearchQuery) -> list[RetrievalResult]:
            # Exactly the cap exists; a store page holds max_query_size hits.
            size = min(query.top_k, strat.config.indexing.opensearch.max_query_size)
            return [
                RetrievalResult(
                    content=str(i), score=1.0, source=str(i), retriever_type="community"
                )
                for i in range(min(size, cap))
            ]

    strat.retrievers = {"document": _Page()}  # type: ignore[dict-item]
    reports, complete = await strat._browse_reports(SearchQuery(query="q"), {}, "cut")
    assert complete and len(reports) == cap


async def test_reports_indexed_without_the_hierarchy_fail_loudly() -> None:
    strat = _strategy(_ReportStore(_documents(with_hierarchy=False)))
    with pytest.raises(ConfigurationError, match="indexing.reset"):
        await strat.asearch(SearchQuery(query="themes"))


async def test_no_reports_at_all_is_an_empty_result() -> None:
    result = await _strategy(_ReportStore([])).asearch(SearchQuery(query="themes"))
    assert result.results == []
    assert result.metadata["global_selected_report_count"] == 0


async def test_no_reports_is_said_only_when_the_store_answered_the_probe() -> None:
    # Regression: a store failing every report search (an HTTP 500 the
    # retriever logs and answers with no hits) read as a namespace without
    # reports, so the query declined "no_reports" (exit 0, "ingest with
    # GraphRAG") instead of failing as a failed read.
    from unified_kg_rag.adapters.retrieval.base import (
        failed_store_reads,
        query_scope,
        record_absorbed_failure,
    )

    class _FailingStore(_ReportStore):
        async def aretrieve(self, query: SearchQuery) -> list[RetrievalResult]:
            self.calls.append(query)
            record_absorbed_failure("search on reports", RuntimeError("HTTP 500"))
            return []

    with query_scope():
        result = await _strategy(_FailingStore(_documents())).asearch(
            SearchQuery(query="themes")
        )
        assert failed_store_reads()
    assert result.results == []
    assert NO_CONTEXT_REASON_KEY not in result.metadata
    answered = await _strategy(_ReportStore([])).asearch(SearchQuery(query="themes"))
    assert answered.metadata[NO_CONTEXT_REASON_KEY] == REASON_NO_REPORTS


class _KnnFailing(_ReportStore):
    """A store whose every search answers with its lexical half only."""

    async def aretrieve(self, query: SearchQuery) -> list[RetrievalResult]:
        from unified_kg_rag.adapters.retrieval.base import record_absorbed_failure

        record_absorbed_failure("kNN search on reports", RuntimeError("breaker"))
        return await super().aretrieve(query)


def _global_answer(store: _ReportStore, **asked: Any) -> Any:
    """The chain's answer (awaitable) to a ``global`` question over ``store``
    whose map calls, one per report, only say that something is missing."""
    from unified_kg_rag.adapters.observability.usage_callback import (
        UsageCallbackHandler,
    )
    from unified_kg_rag.application.retrieval.rag_chain import GraphRAGChain, RAGInput
    from unified_kg_rag.domain.models import RetrieverRole, SearchStrategy

    config = Config()
    config.providers.rerank.kind = "none"
    config.processing.ignore_errors = False
    # Unvalidated, as _strategy's: a map budget below the setting's floor.
    config.search.global_search = config.search.global_search.model_copy(
        update={"map_reduce_min_results": 1, "map_context_tokens": 1}
    )
    missing = {
        "description": "No owner of the depot is named",
        "score": 90,
        "missing": True,
        "report_ids": ["1"],
    }

    class _Metered(ScriptedLLMFactory):
        def get_model(self, model_id: Any, **kwargs: Any) -> Any:
            model = super().get_model(model_id, **kwargs)
            model.callbacks = [UsageCallbackHandler("fake", role="query")]
            return model

    chain = GraphRAGChain(
        config=config,
        model_factory=_Metered(lambda _s, _h: json.dumps({"points": [missing]})),
        retriever_builders={RetrieverRole.DOCUMENT: lambda: store},
    )
    return chain.ainvoke(
        RAGInput(
            query="Who owns the depot?",
            search_strategy=SearchStrategy.GLOBAL,
            **asked,
        )
    )


@pytest.mark.parametrize(
    ("documents", "asked", "mapped", "reason"),
    [
        (_documents(), {}, 5, REASON_NO_RELEVANT_REPORT),
        # One map call fits beside the answer: four reports were not read.
        (_documents(), {"limits": {"max_model_calls": 2}}, 1, "query_limit"),
        ([], {}, None, REASON_NO_REPORTS),
    ],
    ids=["read-all", "limited", "no-reports"],
)
async def test_a_global_decline_says_whether_the_reports_were_read(
    documents: list[dict[str, Any]],
    asked: dict[str, Any],
    mapped: int | None,
    reason: str,
) -> None:
    # A map that read every report and kept no point declined "retrieval found
    # no context for this question, so no model was asked to answer it".
    out = await _global_answer(_ReportStore(documents), **asked)
    assert out.search_results.metadata.get("global_mapped_report_count") == mapped
    assert out.metadata["abstained"] is True
    assert out.metadata["abstention_reason"] == reason
    assert out.sources == []


async def test_a_global_map_that_kept_nothing_does_not_hide_a_failed_read() -> None:
    from unified_kg_rag.shared.exceptions import RetrievalFailedError

    with pytest.raises(RetrievalFailedError, match="kNN search on reports"):
        await _global_answer(_KnnFailing(_documents()))


async def test_without_map_reduce_the_cut_is_the_context() -> None:
    strat = _strategy(enable_map_reduce=False, community_depth=1)
    result = await strat.asearch(SearchQuery(query="themes"))
    assert {r.metadata["community_id"] for r in result.results} == {"A", "B", "C"}
    assert strat.map_rater.reports == []  # type: ignore[attr-defined]


async def test_text_units_are_off_by_default_and_opt_in() -> None:
    store = _ReportStore(_documents())
    await _strategy(store).asearch(SearchQuery(query="themes"))
    assert all(q.index_prefixes == [REPORTS_PREFIX] for q in store.calls)

    store = _ReportStore(_documents())
    result = await _strategy(store, text_unit_slots=3).asearch(
        SearchQuery(query="themes")
    )
    (chunk_query,) = [q for q in store.calls if q.index_prefixes == [TEXT_PREFIX]]
    assert chunk_query.top_k == 3
    assert set(chunk_query.filters["community_ids"]) == {"A1", "A2", "B", "C1", "C2"}
    assert result.results[-1].retriever_type == "text"


# --------------------------------------------------------------------------- #
# Dynamic community selection
# --------------------------------------------------------------------------- #


async def test_dynamic_selection_descends_from_the_roots() -> None:
    # R0 relevant -> A, B rated; A relevant (drops R0) -> A1, A2 rated; A1
    # relevant (drops A). R1 is irrelevant, so its subtree is never rated.
    strat = _strategy(use_dynamic_selection=True)
    rater = _Rater({"R0", "A", "A1"})
    strat.community_relevance_scorer = rater
    result = await strat.asearch(SearchQuery(query="themes"))

    assert sorted(rater.rated) == ["A", "A1", "A2", "B", "R0", "R1"]
    assert _mapped(strat) == {"A1"}
    assert result.metadata["global_rated_report_count"] == 6


async def test_dynamic_selection_follows_relevant_children_past_community_depth() -> (
    None
):
    # Regression: the walk stopped at community_depth, so a relevant A kept
    # its relevant child A1 from being rated. MS GraphRAG follows relevant
    # children to the leaves; its max_level bounds only the fallback.
    strat = _strategy(use_dynamic_selection=True, community_depth=1)
    strat.community_relevance_scorer = _Rater({"R0", "A", "A1"})
    await strat.asearch(SearchQuery(query="themes"))
    assert _mapped(strat) == {"A1"}


class _TermsStore(_ReportStore):
    """A report store whose terms clause takes ``terms`` values: a search
    with a longer list is refused, as OpenSearch refuses it."""

    def __init__(self, documents: list[dict[str, Any]], terms: int) -> None:
        super().__init__(documents)
        self.terms = terms

    async def aindex_limits(self, prefix: str, suffix: str | None) -> IndexLimits:
        return IndexLimits(max_terms_count=self.terms)

    async def aretrieve(self, query: SearchQuery) -> list[RetrievalResult]:
        for key, values in (query.filters or {}).items():
            if isinstance(values, list) and len(values) > self.terms:
                raise InvalidFilterError(f"{key} lists {len(values)} values")
        return await super().aretrieve(query)


async def test_children_past_max_terms_count_are_browsed_by_rank() -> None:
    # Regression: past max_terms_count the child browse came back batch
    # after batch and was cut in that order (A, B kept over the better
    # ranked C), and the similarity search over the children failed the
    # query (InvalidFilterError): a terms clause takes max_terms_count
    # values. The browse goes in batches and is merged by rank.
    store = _TermsStore(_documents(), terms=1)
    strat = _strategy(store, use_dynamic_selection=True, max_reports_per_level=2)
    rater = _Rater({"R0", "R1"})
    strat.community_relevance_scorer = rater
    result = await strat.asearch(SearchQuery(query="themes"))

    # A (rank 2), B (3), C (4): the two best ranked children are rated.
    assert sorted(rater.rated) == ["B", "C", "R0", "R1"]
    assert result.metadata["global_level_capped"] is True


class _ReportTermsStore(_TermsStore):
    """A ``_TermsStore`` whose reports index alone takes ``terms`` values
    (the other indexes the default) and that counts the searches in flight."""

    def __init__(self, documents: list[dict[str, Any]], terms: int) -> None:
        super().__init__(documents, terms)
        self.in_flight = self.peak = 0

    async def aindex_limits(self, prefix: str, suffix: str | None) -> IndexLimits:
        return IndexLimits(
            max_terms_count=self.terms if prefix == REPORTS_PREFIX else 65536
        )

    async def aretrieve(self, query: SearchQuery) -> list[RetrievalResult]:
        self.in_flight += 1
        self.peak = max(self.peak, self.in_flight)
        try:
            await asyncio.sleep(0.005)
            return await super().aretrieve(query)
        finally:
            self.in_flight -= 1


async def test_a_long_browse_scope_is_split_by_the_reports_terms_limit() -> None:
    # The batches follow the reports index's max_terms_count, at most
    # search.max_concurrency at once, and reports of one rank are merged in
    # id order, whatever order the batches came back in.
    documents = [{**d, "rank": 1} for d in _documents()]
    store = _ReportTermsStore(documents, terms=1)
    strat = _strategy(store, max_reports_per_level=50)
    strat.config.search.max_concurrency = 2
    scope = {"community_id": ["C2", "C1", "C", "B", "A2", "A1"]}

    reports, complete = await strat._browse_reports(
        SearchQuery(query="q"), scope, "children"
    )

    assert complete
    assert [r.source for r in reports] == [
        "r-A1",
        "r-A2",
        "r-B",
        "r-C",
        "r-C1",
        "r-C2",
    ]
    assert [len(q.filters["community_id"]) for q in store.calls] == [1] * 6
    assert store.peak == 2


async def test_community_text_units_name_what_one_terms_clause_takes() -> None:
    # Regression: the text-unit search named the community of every
    # selected report, so a text units index whose max_terms_count is below
    # that refused the query (InvalidFilterError). The best-ranked reports'
    # communities are kept.
    class _TextTerms(_ReportStore):
        async def aindex_limits(self, prefix: str, suffix: str | None) -> IndexLimits:
            return IndexLimits(max_terms_count=2 if prefix == TEXT_PREFIX else 65536)

    store = _TextTerms(_documents())
    strat = _strategy(store, text_unit_slots=3)
    reports = [
        RetrievalResult(
            content="r",
            score=1.0,
            source=f"r-{cid}",
            retriever_type="community",
            metadata={"community_id": cid},
        )
        for cid in ["C1", "A1", "C1", "B"]
    ]
    await strat._text_units(
        reports, SearchQuery(query="themes"), strat.hybrid_scorer.new_trace()
    )
    (chunk_query,) = store.calls
    assert chunk_query.filters["community_ids"] == ["C1", "A1"]


async def test_community_depth_bounds_the_whole_depth_fallback() -> None:
    # Nothing relevant at depths 0 and 1: depth 2 is rated only when
    # community_depth reaches it.
    strat = _strategy(use_dynamic_selection=True, community_depth=1)
    rater = _Rater({"C1"})
    strat.community_relevance_scorer = rater
    await strat.asearch(SearchQuery(query="themes"))
    assert sorted(rater.rated) == ["A", "B", "C", "R0", "R1"]

    strat = _strategy(use_dynamic_selection=True, community_depth=2)
    strat.community_relevance_scorer = _Rater({"C1"})
    await strat.asearch(SearchQuery(query="themes"))
    assert _mapped(strat) == {"C1"}


async def test_dynamic_selection_rates_the_next_depth_when_none_is_relevant() -> None:
    strat = _strategy(use_dynamic_selection=True)
    rater = _Rater({"C"})
    strat.community_relevance_scorer = rater
    await strat.asearch(SearchQuery(query="themes"))
    # No root is relevant: all of depth 1 is rated, then C's children.
    assert sorted(rater.rated) == ["A", "B", "C", "C1", "C2", "R0", "R1"]
    assert _mapped(strat) == {"C"}


async def test_dynamic_selection_with_nothing_relevant_maps_nothing() -> None:
    strat = _strategy(use_dynamic_selection=True)
    strat.community_relevance_scorer = _Rater(set())
    result = await strat.asearch(SearchQuery(query="themes"))
    assert result.results == []
    assert strat.map_rater.reports == []  # type: ignore[attr-defined]


async def test_a_failed_rating_keeps_the_report_under_ignore_errors() -> None:
    strat = _strategy(use_dynamic_selection=True, ignore_errors=True)
    strat.community_relevance_scorer = _Rater(set(), fail=TimeoutError("slow"))
    result = await strat.asearch(SearchQuery(query="themes"))
    # Every rating failed, so every report counts as relevant: the leaves.
    assert _mapped(strat) == {"A1", "A2", "B", "C1", "C2"}
    assert result.metadata["degraded_error"] == "TimeoutError"


async def test_a_rating_without_a_number_keeps_the_report_and_is_recorded() -> None:
    class _Unrated(_Rater):
        async def ainvoke(self, inputs: dict, config: Any = None) -> str:
            await super().ainvoke(inputs, config)
            return "nan"

    strat = _strategy(use_dynamic_selection=True)
    strat.community_relevance_scorer = _Unrated(set())
    result = await strat.asearch(SearchQuery(query="themes"))
    # Kept unrated, as a failed rating is: down to the leaves.
    assert _mapped(strat) == {"A1", "A2", "B", "C1", "C2"}
    assert result.metadata["degraded_error"] == "LanguageModelError"
    assert result.metadata["global_unrated_report_count"] == 9


async def test_every_rating_of_a_step_failing_raises_without_ignore_errors() -> None:
    strat = _strategy(use_dynamic_selection=True)
    strat.community_relevance_scorer = _Rater(set(), fail=TimeoutError("slow"))
    with pytest.raises(TimeoutError):
        await strat.asearch(SearchQuery(query="themes"))


async def test_one_throttled_rating_keeps_its_report_without_ignore_errors() -> None:
    # Regression: one throttled rating failed the whole query, while one
    # failed map batch only leaves its reports unrated.
    class _ThrottledOnR1(_Rater):
        async def ainvoke(self, inputs: dict, config: Any = None) -> str:
            if inputs["community_summary"] == "report R1":
                self.rated.append("R1")
                raise TimeoutError("throttled")
            return await super().ainvoke(inputs, config)

    strat = _strategy(use_dynamic_selection=True)
    strat.community_relevance_scorer = _ThrottledOnR1({"R0", "A", "A1"})
    result = await strat.asearch(SearchQuery(query="themes"))
    # R1 is kept unrated (MS GraphRAG keeps a report it could not rate).
    assert "A1" in _mapped(strat)
    assert result.metadata["degraded_error"] == "TimeoutError"


async def test_a_fatal_rating_error_raises_even_under_ignore_errors() -> None:
    denied = ClientError(
        {"Error": {"Code": "AccessDeniedException", "Message": "no"}}, "Converse"
    )
    strat = _strategy(use_dynamic_selection=True, ignore_errors=True)
    strat.community_relevance_scorer = _Rater(set(), fail=denied)
    with pytest.raises(ClientError):
        await strat.asearch(SearchQuery(query="themes"))


async def test_the_callers_config_reaches_rating_and_map_calls() -> None:
    strat = _strategy(use_dynamic_selection=True)
    rater = _Rater({"R0", "R1"})
    strat.community_relevance_scorer = rater
    caller_config = {"tags": ["caller"]}
    await strat.asearch(SearchQuery(query="themes"), config=caller_config)
    assert rater.configs and set(map(id, rater.configs)) == {id(caller_config)}
    assert strat.map_rater.configs == [caller_config]  # type: ignore[attr-defined]


# --------------------------------------------------------------------------- #
# _parse_map_payload robustness to non-finite LLM scores
# --------------------------------------------------------------------------- #


def test_parse_map_payload_handles_infinity_and_nan() -> None:
    # The JSON reader (json.loads) accepts Infinity/-Infinity/NaN, and "1e999"
    # overflows float() to inf; int(inf)/int(nan) would crash the whole query.
    raw_bad = (
        '{"points": [{"description": "inf", "score": Infinity}, '
        '{"description": "nan", "score": NaN}, {"description": "ok", "score": 7}]}'
    )
    scores = {
        p.description: p.score
        for p in GlobalSearchStrategy._parse_map_payload(raw_bad) or []
    }
    assert scores == {"inf": 0, "nan": 0, "ok": 7}


def test_parse_map_payload_overflow_string_score() -> None:
    raw = '{"points": [{"description": "big", "score": "1e999"}]}'
    pts = GlobalSearchStrategy._parse_map_payload(raw) or []
    assert pts[0].score == 0  # 1e999 -> inf -> coerced to 0


def test_was_map_reduce_applied_detects_synthesized_source() -> None:
    strat = _strategy()
    summary = RetrievalResult(
        content="s",
        score=1.0,
        source="synthesized_key_points",
        retriever_type="general",
    )
    assert strat._was_map_reduce_applied([summary]) is True
    strat.global_search_config.enable_map_reduce = False
    assert strat._was_map_reduce_applied([summary]) is False
