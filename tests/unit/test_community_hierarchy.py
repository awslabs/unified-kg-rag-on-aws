# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""A community report's place in the hierarchy, and the cuts global search maps.

The hierarchy is built bottom-up, so a report's depth from the root is derived
from the parent links; a cut at depth ``D`` is every community at ``D`` plus the
leaves above it (MS GraphRAG's ``read_indexer_reports`` roll-up). The cut is
one range filter on two indexed fields, checked here on the embedded engine.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from unified_kg_rag.adapters.local.search_engine import SQLiteSearchEngine
from unified_kg_rag.adapters.storage.opensearch_indexer import OpenSearchIndexer
from unified_kg_rag.application.storage.indexing_manager import IndexingManager
from unified_kg_rag.application.storage.pending_writes import PendingWrites
from unified_kg_rag.domain.ingestion.community_hierarchy import (
    LEAF_CUT_DEPTH,
    ROOT_CUT_DEPTH,
    attach_report_hierarchy,
    community_depths,
    cut_filter,
)
from unified_kg_rag.domain.models import Community, CommunityReport, Config

pytestmark = pytest.mark.unit

# Built bottom-up: level 0 is the finest. C2 has one child (C2x) a level
# further down, A and B are carried up to different levels, B is a leaf.
#            R0 (L3)                 R1 (L3)
#          /        \                  |
#      A (L2)      B (L0)            C (L2)
#     /     \                       /     \
#  A1 (L0) A2 (L0)              C1 (L0)  C2 (L1)
#                                           |
#                                        C2x (L0)
HIERARCHY: dict[str, tuple[int, str, list[str]]] = {
    "R0": (3, "", ["A", "B"]),
    "R1": (3, "", ["C"]),
    "A": (2, "R0", ["A1", "A2"]),
    "B": (0, "R0", []),
    "C": (2, "R1", ["C1", "C2"]),
    "A1": (0, "A", []),
    "A2": (0, "A", []),
    "C1": (0, "C", []),
    "C2": (1, "C", ["C2x"]),
    "C2x": (0, "C2", []),
}


def _communities() -> list[Community]:
    return [
        Community(
            id=cid,
            name=cid,
            level=str(level),
            parent=parent,
            children=children,
        )
        for cid, (level, parent, children) in HIERARCHY.items()
    ]


def _reports() -> list[CommunityReport]:
    return [
        CommunityReport(id=f"r-{cid}", name=cid, community_id=cid, full_content=cid)
        for cid in HIERARCHY
    ]


def test_depth_counts_from_the_root_not_the_level() -> None:
    assert community_depths(_communities()) == {
        "R0": 0,
        "R1": 0,
        "A": 1,
        "B": 1,
        "C": 1,
        "A1": 2,
        "A2": 2,
        "C1": 2,
        "C2": 2,
        "C2x": 3,
    }


def test_a_missing_parent_makes_a_root() -> None:
    orphan = Community(id="x", name="x", level="0", parent="gone", children=[])
    assert community_depths([orphan]) == {"x": 0}


def test_reports_carry_level_depth_parent_and_children() -> None:
    reports = {r.community_id: r for r in _reports()}
    attach_report_hierarchy(list(reports.values()), _communities())
    a, b = reports["A"], reports["B"]
    assert (a.level, a.depth, a.parent_community_id) == (2, 1, "R0")
    assert a.child_community_ids == ["A1", "A2"]
    assert (b.level, b.depth, b.child_community_ids) == (0, 1, [])
    assert reports["R0"].parent_community_id is None


def test_the_indexing_manager_attaches_the_hierarchy_on_write() -> None:
    # At write time, so reports restored from a stage cache get it too.
    reports = _reports()
    manager = IndexingManager.__new__(IndexingManager)
    manager.config = Config()
    manager.vector_indexer = _Recorder()
    manager.graph_indexer = _Recorder()
    manager._log_completion_summary = lambda *_: None  # type: ignore[method-assign]
    manager._rank_only = set()
    manager._pending_writes = PendingWrites(manager)
    manager.index_delta(communities=_communities(), community_reports=reports)
    assert {r.community_id: r.depth for r in reports}["C2x"] == 3


class _Recorder:
    def __getattr__(self, name: str):
        return lambda *args, **kwargs: None


def _indexed_cut(
    tmp_path: Path, depth: int, communities: list[Community] | None = None
) -> set[str]:
    communities = communities or _communities()
    reports = [
        CommunityReport(id=f"r-{c.id}", name=c.id, community_id=c.id, full_content=c.id)
        for c in communities
    ]
    attach_report_hierarchy(reports, communities)
    config = Config()
    indexer = OpenSearchIndexer.__new__(OpenSearchIndexer)
    indexer.config = config
    indexer.opensearch_config = config.indexing.opensearch
    indexer.analyzer = "standard"
    indexer._embedding_dimension = 2
    engine = SQLiteSearchEngine(tmp_path / "vector.sqlite3")
    engine.create_index("reports", indexer._get_community_reports_mapping())
    engine.bulk_index(
        "reports",
        [indexer._prepare_community_report_doc(r, ([1.0, 0.0],) * 3) for r in reports],
    )
    clauses = [{"range": {k: v}} for k, v in cut_filter(depth).items()]
    hits = engine.search(
        index="reports",
        body={"size": 100, "query": {"bool": {"filter": clauses}}},
    )["hits"]["hits"]
    return {hit["_source"]["community_id"] for hit in hits}


@pytest.mark.parametrize(
    ("depth", "cut"),
    [
        (0, {"R0", "R1"}),
        (1, {"A", "B", "C"}),
        # B is a leaf above depth 2: it stands for its part of the corpus.
        (2, {"A1", "A2", "B", "C1", "C2"}),
        (3, {"A1", "A2", "B", "C1", "C2x"}),
        (LEAF_CUT_DEPTH, {"A1", "A2", "B", "C1", "C2x"}),
    ],
)
def test_a_cut_covers_every_entity_once(tmp_path: Path, depth: int, cut) -> None:
    assert _indexed_cut(tmp_path, depth) == cut


# As the hierarchy builds them (Community.depth): two coarser levels above
# the first pass. K groups J and the first-pass root I, carried up past J's
# level; Z, an isolated component, has no coarser parent.
#                K (-2)
#              /       \
#         J (-1)        \
#        /     \         \
#   G (0)     H (0)     I (0)        Z (0)
#                      /    \
#                  I1 (1)  I2 (1)
COARSER: dict[str, tuple[int, int, str, list[str]]] = {
    "K": (4, -2, "", ["J", "I"]),
    "J": (3, -1, "K", ["G", "H"]),
    "G": (0, 0, "J", []),
    "H": (0, 0, "J", []),
    "I": (1, 0, "K", ["I1", "I2"]),
    "I1": (0, 1, "I", []),
    "I2": (0, 1, "I", []),
    "Z": (0, 0, "", []),
}


def _coarser() -> list[Community]:
    return [
        Community(
            id=cid,
            name=cid,
            level=str(level),
            parent=parent,
            children=children,
            depth=depth,
        )
        for cid, (level, depth, parent, children) in COARSER.items()
    ]


@pytest.mark.parametrize(
    ("depth", "cut"),
    [
        # RV1-A1: a coarser cut holds the communities no coarser level
        # groups beside it (Z), and those carried up past it (I at -1).
        (-3, {"K", "Z"}),
        (-2, {"K", "Z"}),
        (-1, {"J", "I", "Z"}),
        (0, {"G", "H", "I", "Z"}),
        (1, {"G", "H", "I1", "I2", "Z"}),
    ],
)
def test_a_coarser_cut_covers_every_entity_once(
    tmp_path: Path, depth: int, cut: set[str]
) -> None:
    assert _indexed_cut(tmp_path, depth, _coarser()) == cut


def test_a_report_records_the_shallowest_cut_it_belongs_to() -> None:
    reports = {
        c.id: CommunityReport(id=c.id, name=c.id, community_id=c.id) for c in _coarser()
    }
    attach_report_hierarchy(list(reports.values()), _coarser())
    assert {cid: r.min_cut_depth for cid, r in reports.items()} == {
        "K": ROOT_CUT_DEPTH,
        "J": -1,
        "G": 0,
        "H": 0,
        "I": -1,
        "I1": 1,
        "I2": 1,
        "Z": ROOT_CUT_DEPTH,
    }


def test_a_report_whose_community_is_absent_is_left_as_it_is() -> None:
    # fr-final B7-5c: a stored report of a community the run does not hold
    # keeps its hierarchy fields; the others get theirs.
    stray = CommunityReport(
        id="r-gone", name="gone", community_id="gone", full_content="x", depth=4
    )
    reports = [stray, *_reports()]

    attach_report_hierarchy(reports, _communities())

    assert (stray.level, stray.depth, stray.parent_community_id) == (None, 4, None)
    assert stray.child_community_ids == []
    assert reports[1].depth == 0


def test_lineage_replaces_only_a_reports_filters_attribute() -> None:
    # The other attributes (the index suffix, the extraction-record key a
    # report's cached record is found by) are kept, by the lineage and by
    # the stored one a report written again keeps.
    from unified_kg_rag.domain.ingestion.community_hierarchy import (
        attach_report_lineage,
        keep_stored_lineage,
    )
    from unified_kg_rag.domain.models import Constants, TextUnit

    filters = Constants.FILTERS.value
    kept = {"index": "alpha", "record_key": "k-1"}
    report = CommunityReport(
        id="r", name="r", community_id="c", attributes={**kept, filters: {"a": "old"}}
    )
    unit = TextUnit(
        id="u", text="t", document_ids=["d"], attributes={filters: {"a": "new"}}
    )

    attach_report_lineage([report], {"c": ["u"]}, [unit])

    assert report.attributes == {**kept, filters: {"a": "new"}}

    stored = CommunityReport(
        id="r", name="r", community_id="c", attributes={filters: {"a": "stored"}}
    )
    keep_stored_lineage(report, stored)

    assert report.attributes == {**kept, filters: {"a": "stored"}}
