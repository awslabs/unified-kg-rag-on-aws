# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""A delta community with a stored community's members keeps the tree a tree.

Community ids are content ids (level and members). An incremental run whose
delta clustering made a community of a stored one's members wrote it under
the stored id with the delta's parent and children, while the stored parent
still listed it: the child's parent named one community and two named it
as their child, and the old parent's refreshed report read the moved
child's members as its own (SYNTHETIC communities).
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from unified_kg_rag.application.ingestion.pipeline_stages import (
    CommunityDetectionStage,
)
from unified_kg_rag.domain.ingestion.community_hierarchy import (
    community_report_id,
    placed_apart_from_stored,
    renamed_communities,
)
from unified_kg_rag.domain.models import Community, Config

pytestmark = pytest.mark.unit


def _community(
    community_id: str, level: int, parent: str = "", children: tuple[str, ...] = ()
) -> Community:
    return Community(
        id=community_id,
        short_id=f"L{level}_C{community_id[:8]}",
        name=f"Level {level} Community {community_id[:8]}",
        level=str(level),
        parent=parent,
        children=list(children),
        entity_ids=[f"{community_id}-e"],
    )


def _tree(communities: list[Community]) -> list[str]:
    """The defects of ``communities`` as a tree: a child whose parent does
    not list it, a parent listing a child that names another parent."""
    by_id = {c.id: c for c in communities}
    defects = []
    for c in communities:
        if c.parent and c.id not in by_id[c.parent].children:
            defects.append(f"{c.id} not a child of its parent {c.parent}")
        for child in c.children:
            if by_id[child].parent != c.id:
                defects.append(
                    f"{c.id} lists {child}, whose parent is {by_id[child].parent}"
                )
    return defects


# The stored tree: P with children X and Y.
_STORED = [
    _community("P", 1, children=("X", "Y")),
    _community("X", 0, parent="P"),
    _community("Y", 0, parent="P"),
]


@pytest.mark.parametrize(
    "delta",
    [
        # The delta clusters X's members alone: a root.
        [_community("X", 0)],
        # Under a new delta parent D, beside Z.
        [
            _community("D", 1, children=("X", "Z")),
            _community("X", 0, parent="D"),
            _community("Z", 0, parent="D"),
        ],
    ],
    ids=["root", "re-parented"],
)
def test_a_delta_twin_placed_elsewhere_is_written_under_its_own_id(
    delta: list[Community],
) -> None:
    stored = {c.id: c for c in _STORED}
    renamed = placed_apart_from_stored(delta, stored)

    assert set(renamed) == {"X"}
    written = renamed_communities(delta, renamed)
    new_x = renamed["X"]
    assert new_x not in stored
    # The upsert of the delta's communities over the stored ones.
    merged = {**stored, **{c.id: c for c in written}}
    assert _tree(list(merged.values())) == []
    assert merged["X"] == stored["X"]
    # Its label and name follow the id (the report's title starts with it).
    (moved,) = [c for c in written if c.id == new_x]
    assert moved.short_id == f"L0_C{new_x[:8]}"
    assert moved.name == f"Level 0 Community {new_x[:8]}"
    assert community_report_id(new_x) != community_report_id("X")


def test_a_delta_community_in_its_stored_place_keeps_its_id() -> None:
    stored = {c.id: c for c in _STORED}
    delta = [
        _community(c.id, int(c.level), c.parent, tuple(c.children)) for c in _STORED
    ]
    assert placed_apart_from_stored(delta, stored) == {}
    assert renamed_communities(delta, {}) is delta


def test_a_rename_moves_the_parent_whose_children_it_changes() -> None:
    # The delta's P has the stored P's members and children X and Y, but its
    # X is the stored X's members under other children: X moves, so P's
    # children differ from the stored P's, and P moves too.
    stored = {
        **{c.id: c for c in _STORED},
        "X": _community("X", 1, parent="P", children=("A", "B")),
    }
    delta = [
        _community("P", 2, children=("X", "Y")),
        _community("X", 1, parent="P", children=("C",)),
        _community("Y", 0, parent="P"),
        _community("C", 0, parent="X"),
    ]
    renamed = placed_apart_from_stored(delta, stored)
    assert set(renamed) == {"X", "P", "Y"}
    written = renamed_communities(delta, renamed)
    assert _tree(written) == []


def test_a_new_id_stored_elsewhere_is_changed_again() -> None:
    stored = {c.id: c for c in _STORED}
    delta = [_community("X", 0)]
    first = placed_apart_from_stored(delta, stored)["X"]
    stored[first] = _community(first, 0, parent="Q")
    second = placed_apart_from_stored(delta, stored)["X"]
    assert second not in (first, "X")


class _Graph:
    def __init__(self, communities: list[Community]) -> None:
        self.by_id = {c.id: c for c in communities}
        self.reads: list[list[str]] = []

    def read_communities(self, ids, suffix=None):  # noqa: ANN001, ANN201
        self.reads.append(list(ids))
        return [self.by_id[i] for i in ids if i in self.by_id]

    def close(self) -> None:
        pass


def _stage(graph: _Graph, *, reset: bool = False) -> CommunityDetectionStage:
    stage = CommunityDetectionStage.__new__(CommunityDetectionStage)
    stage.config = Config()
    stage.config.indexing.reset = reset
    stage.providers = SimpleNamespace(build_graph_indexer=lambda: graph)  # type: ignore[assignment]
    return stage


def test_an_incremental_run_reads_the_stored_twins_and_renames_them() -> None:
    graph = _Graph(_STORED)
    context = SimpleNamespace(incremental_delta=object())
    delta = [_community("X", 0), _community("N", 0)]

    written = _stage(graph)._apart_from_stored(context, delta)  # type: ignore[arg-type]

    ids = {c.id for c in written}
    assert "N" in ids and "X" not in ids
    # One read of the delta's ids, one of the new id.
    assert graph.reads[0] == ["N", "X"] and len(graph.reads) == 2


@pytest.mark.parametrize("incremental", [False, True])
def test_a_full_build_or_reset_keeps_the_content_ids(incremental: bool) -> None:
    graph = _Graph(_STORED)
    context = SimpleNamespace(incremental_delta=object() if incremental else None)
    delta = [_community("X", 0)]
    stage = _stage(graph, reset=incremental)
    assert stage._apart_from_stored(context, delta) is delta  # type: ignore[arg-type]
    assert graph.reads == []
