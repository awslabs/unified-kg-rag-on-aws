# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Which rejected writes a commit notes, and how a note meets the next delta.

``failed_writes`` decides what a note covers: a result naming an id no
written item has is not covered (what failed is not known), so its owners
are recorded FAILED instead of trusting a note that misses the item.
``PendingWrites.join`` folds the noted items into the next commit's delta:
a noted edge the delta states again takes the delta's endpoints, a noted
claim the delta states again keeps the noted statement, and a community or
report the delta makes again replaces the noted one.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest

from tests.fixtures.fakes.doc_status import FakeDocStatusStore
from tests.fixtures.fakes.stores import FakeGraphStore, FakeVectorStore
from unified_kg_rag.application.ingestion.incremental import IncrementalIndexer
from unified_kg_rag.application.storage.indexing_manager import IndexingManager
from unified_kg_rag.application.storage.pending_writes import (
    NotedWrites,
    PendingWrites,
    _dump,
    failed_writes,
)
from unified_kg_rag.application.storage.stored_items import PENDING_WRITES
from unified_kg_rag.domain.models import (
    Claim,
    Community,
    CommunityReport,
    Config,
    Constants,
    DocumentLineage,
    Entity,
    Relationship,
    TextUnit,
)
from unified_kg_rag.ports.indexer import IndexingStats

pytestmark = pytest.mark.unit


def _rejected(*ids: str, total: int = 2) -> IndexingStats:
    stats = IndexingStats(total_items=total)
    stats.add_error("write rejected", len(ids), ids=list(ids))
    return stats


_VENDOR = Entity(id="ent-vendor", name="Vendor", text_unit_ids=["u1"])
_BUYER = Entity(id="ent-buyer", name="Buyer", text_unit_ids=["u2"])


def test_a_failed_id_no_written_item_has_leaves_its_result_uncovered() -> None:
    # One of the two failed ids is a written entity's, the other none's:
    # the note would miss an item, so the result is not covered at all.
    assert (
        failed_writes(
            {"vector_entities": _rejected(_VENDOR.id, "ent-unknown")}, [_VENDOR, _BUYER]
        )
        == {}
    )


def test_the_failed_ids_of_written_items_are_covered() -> None:
    covered = failed_writes(
        {
            "vector_entities": _rejected(_VENDOR.id),
            # Not a noted kind: a text unit's failure is its document's.
            "vector_text_units": _rejected("u1"),
        },
        [_VENDOR, _BUYER],
    )
    assert covered == {"vector_entities": [_VENDOR]}


def test_a_failure_naming_no_id_covers_every_written_item_of_its_kind() -> None:
    stats = IndexingStats(total_items=2)
    stats.add_error("store down", 2)
    assert failed_writes({"graph_entities": stats}, [_VENDOR, _BUYER]) == {
        "graph_entities": [_VENDOR, _BUYER]
    }


def _pending() -> PendingWrites:
    # join() reads the graph only for an endpoint neither the delta nor the
    # note holds; every endpoint below is held.
    return PendingWrites(SimpleNamespace(_stripped_ids={}))  # type: ignore[arg-type]


def _edge(rel_id: str, source: Entity, target: Entity, unit: str) -> Relationship:
    return Relationship(
        id=rel_id,
        source_id=source.id,
        target_id=target.id,
        source_name=source.name,
        target_name=target.name,
        type="RELATED_TO",
        description=f"{source.name} -> {target.name} in {unit}",
        text_unit_ids=[unit],
    )


@pytest.mark.parametrize(
    "names", [("Acme", "Acme Inc"), ("(주)한빛", "주식회사 한빛")], ids=["en", "ko"]
)
def test_a_noted_edge_the_delta_states_again_takes_the_deltas_endpoints(
    names: tuple[str, str],
) -> None:
    # The note names the subject by a spelling the delta no longer resolves
    # to; every noted edge at that endpoint follows the delta's resolution.
    old_name, new_name = names
    old = Entity(id="ent-old", name=old_name, text_unit_ids=["u1"])
    new = Entity(id="ent-new", name=new_name, text_unit_ids=["u1", "u3"])
    noted_edge = _edge("rel-1", old, _BUYER, "u1")
    other_edge = _edge("rel-2", old, _VENDOR, "u1")
    restated = _edge("rel-1", new, _BUYER, "u3")

    _, rels, *_ = _pending().join(
        NotedWrites(relationships=[noted_edge, other_edge]),
        [new, _BUYER, _VENDOR],
        [restated],
        None,
        None,
        None,
    )

    assert rels is not None
    by_id = {r.id: r for r in rels}
    assert {(r.source_id, r.source_name) for r in rels} == {(new.id, new_name)}
    assert by_id["rel-1"].text_unit_ids == ["u1", "u3"]
    assert by_id["rel-2"].target_id == _VENDOR.id


def test_a_noted_claim_the_delta_states_again_keeps_the_noted_statement() -> None:
    def claim(unit: str, status: str) -> Claim:
        return Claim(
            id="claim-1",
            subject_id=_VENDOR.id,
            subject_name=_VENDOR.name,
            object_id=_BUYER.id,
            object_name=_BUYER.name,
            type="RATES",
            status=status,
            # One id, one statement (part of the id).
            description="Vendor rates Buyer",
            source_text=f"Vendor rated Buyer ({unit})",
            text_unit_ids=[unit],
        )

    _, _, claims, _, _ = _pending().join(
        NotedWrites(claims=[claim("u1", "TRUE")]),
        None,
        None,
        [claim("u2", "FALSE")],
        None,
        None,
    )

    assert claims is not None
    (joined,) = claims
    assert joined.text_unit_ids == ["u1", "u2"]
    assert joined.description == "Vendor rates Buyer"
    assert joined.source_text == "Vendor rated Buyer (u1)\nVendor rated Buyer (u2)"
    assert joined.status == "disputed"


def test_a_community_and_report_the_delta_makes_again_replace_the_noted_ones() -> None:
    def community(name: str, units: list[str]) -> Community:
        return Community(
            id="com-1",
            name=name,
            level="0",
            parent="-1",
            children=[],
            text_unit_ids=units,
        )

    def report(title: str) -> CommunityReport:
        return CommunityReport(
            id="rep-1", name=title, community_id="com-1", summary=title
        )

    kept = Community(
        id="com-2",
        name="kept",
        level="0",
        parent="-1",
        children=[],
        text_unit_ids=["u9"],
    )

    *_, communities, reports = _pending().join(
        NotedWrites(
            communities=[community("noted", ["u1"]), kept],
            community_reports=[report("noted")],
        ),
        None,
        None,
        None,
        [community("remade", ["u2"])],
        [report("remade")],
    )

    assert communities is not None and reports is not None
    assert [(c.id, c.name, c.text_unit_ids) for c in communities] == [
        ("com-1", "remade", ["u2"]),
        ("com-2", "kept", ["u9"]),
    ]
    assert [r.summary for r in reports] == ["remade"]


def _in(suffix: str, item: Any) -> Any:
    return item.model_copy(update={"attributes": {Constants.INDEX.value: suffix}})


def test_a_raised_write_over_the_rate_keeps_each_namespaces_read_note() -> None:
    # Two namespaces' notes are read and joined to one commit; its edge
    # write raises in alpha while beta's names its own new edge: one merged
    # result, a failure naming no item, over the rate (nothing recorded).
    # Each note keeps the noted items of the raised kind as read; beta's
    # noted entity, written, and the run's own edge (citing the run's unit
    # ub2: derived again by the next run) are not noted; an edge the commit
    # rewrote for a document outside the run (citing uo alone) is.
    config = Config()
    vector = FakeVectorStore(opensearch_config=config.indexing.opensearch)
    manager = IndexingManager(
        config=config, vector_indexer=vector, graph_indexer=FakeGraphStore(config)
    )
    vendor, buyer = _VENDOR, _BUYER
    noted = {
        "alpha": [_in("alpha", _edge("r-a", vendor, buyer, "ua"))],
        "beta": [
            _in("beta", _edge("r-b", buyer, vendor, "ub")),
            _in("beta", Entity(id="e-b", name="Depot", text_unit_ids=["ub"])),
        ],
    }
    vector.upsert_text_units(
        [
            _in(suffix, TextUnit(id=unit, text="t", document_ids=["d"]))
            for suffix, unit in (("alpha", "ua"), ("beta", "ub"), ("beta", "ub2"))
        ]
    )
    for suffix, items in noted.items():
        manager._write_note(
            PENDING_WRITES,
            suffix,
            {
                kind: [_dump(i) for i in items if isinstance(i, model)]
                for kind, model in (
                    ("relationships", Relationship),
                    ("entities", Entity),
                )
            },
        )
    read = manager.read_pending_writes(["alpha", "beta"])
    assert {r.id for r in read.relationships} == {"r-a", "r-b"}
    own = _in("beta", _edge("r-own", vendor, buyer, "ub2"))
    edges = IndexingStats(total_items=3)
    edges.add_error("timed out", 1)
    edges.add_error("write rejected", 1, ids=[own.id])
    outside = _in("alpha", _edge("r-out", buyer, vendor, "uo"))
    written = [*read.relationships, *read.entities, own, outside]

    manager.note_pending_writes(
        {"graph_relationships": edges, "vector_entities": IndexingStats()},
        written,
        recorded=False,
        run_units=["ub2"],
    )

    def stored(suffix: str) -> dict[str, list[str]]:
        note = vector.read_extraction_records([PENDING_WRITES], suffix=suffix)
        return {
            kind: sorted(i["id"] for i in items)
            for kind, items in note.get(PENDING_WRITES, {}).items()
            if items
        }

    assert stored("alpha") == {"relationships": ["r-a", "r-out"]}
    assert stored("beta") == {"relationships": ["r-b"]}


def test_a_raised_commit_notes_no_item_citing_a_unit_of_its_documents() -> None:
    # The commit's edge write raises over the rate (nothing recorded). Its
    # documents' units come from the lineages it records: the edge citing
    # one (derived again when the next run indexes the document) is not
    # noted, the edge it rewrote for a document outside the run is.
    manager, stored = _with_note([], [])
    own = _in("alpha", _edge("r-own", _VENDOR, _BUYER, "ua"))
    outside = _in("alpha", _edge("r-out", _BUYER, _VENDOR, "uo"))
    indexer = IncrementalIndexer(FakeDocStatusStore(), manager)

    recorded = indexer.record(
        [DocumentLineage(doc_id="doc-a", text_unit_ids=["ua"])],
        {"doc-a": "hash-a"},
        {"graph_relationships": _raised(2)},
        written=[own, outside],
    )

    assert recorded is False
    assert [r["id"] for r in stored()["relationships"]] == ["r-out"]


def _with_note(items: list[Any], units: list[str]) -> tuple[IndexingManager, Any]:
    """A manager whose alpha note holds ``items``, the vector store holding
    the text ``units``; and a reader of the stored note."""
    config = Config()
    vector = FakeVectorStore(opensearch_config=config.indexing.opensearch)
    manager = IndexingManager(
        config=config, vector_indexer=vector, graph_indexer=FakeGraphStore(config)
    )
    vector.upsert_text_units(
        [
            _in("alpha", TextUnit(id=unit, text="t", document_ids=["d"]))
            for unit in units
        ]
    )
    manager._write_note(
        PENDING_WRITES,
        "alpha",
        {
            kind: [_dump(i) for i in items if isinstance(i, model)]
            for kind, model in (
                ("relationships", Relationship),
                ("entities", Entity),
                ("communities", Community),
                ("community_reports", CommunityReport),
            )
        },
    )

    def stored() -> dict[str, list[dict[str, Any]]]:
        note = vector.read_extraction_records([PENDING_WRITES], suffix="alpha")
        return {k: v for k, v in note.get(PENDING_WRITES, {}).items() if v}

    return manager, stored


def _raised(total: int = 1) -> IndexingStats:
    stats = IndexingStats(total_items=total)
    stats.add_error("timed out", total)
    return stats


def test_a_note_step_forgets_the_note_it_read() -> None:
    # The commit wrote the noted edge and deleted its note. A later note
    # step with a raised edge write (no note read since) notes nothing: the
    # edge as read is written, and noted again it would come back.
    edge = _in("alpha", _edge("r-a", _VENDOR, _BUYER, "ua"))
    manager, stored = _with_note([edge], ["ua"])
    read = manager.read_pending_writes(["alpha"])
    manager.note_pending_writes({}, read.relationships, run_units=[])
    assert stored() == {}

    manager.note_pending_writes(
        {"graph_relationships": _raised()}, [], recorded=False, run_units=[]
    )

    assert stored() == {}


def test_a_new_run_forgets_the_note_an_earlier_one_read() -> None:
    # A run read the note (its edge cut to the unit the delta does not
    # write again) and failed before its note step. The next run, reading
    # no note, has an edge write raise: the stored note stays as it is,
    # not replaced by the earlier run's cut copy.
    edge = _in("alpha", _edge("r-a", _VENDOR, _BUYER, "ua"))
    edge = edge.model_copy(update={"text_unit_ids": ["ua", "ux"]})
    manager, stored = _with_note([edge], ["ua", "ux"])
    read = manager.read_pending_writes(
        ["alpha"], [_in("alpha", TextUnit(id="ux", text="t", document_ids=["d"]))]
    )
    assert [r.text_unit_ids for r in read.relationships] == [["ua"]]
    manager.reset_run_state()

    manager.note_pending_writes(
        {"graph_relationships": _raised()}, [], recorded=False, run_units=[]
    )

    assert [r["text_unit_ids"] for r in stored()["relationships"]] == [["ua", "ux"]]


def test_a_rejected_item_of_a_raised_kind_is_noted_as_written() -> None:
    # Over the rate, the vector store rejects the noted entity by id and the
    # graph's entity write raises. The note holds the entity as the commit
    # wrote it (merged with the delta), as a rejection alone notes it, not
    # as read.
    entity = _in("alpha", Entity(id="e-a", name="Depot", text_unit_ids=["ua"]))
    entity = entity.model_copy(update={"description": "as read"})
    manager, stored = _with_note([entity], ["ua"])
    read = manager.read_pending_writes(["alpha"])
    written = [e.model_copy(update={"description": "as merged"}) for e in read.entities]

    manager.note_pending_writes(
        {"vector_entities": _rejected("e-a", total=1), "graph_entities": _raised()},
        written,
        recorded=False,
        run_units=[],
    )

    assert [e["description"] for e in stored()["entities"]] == ["as merged"]


def test_a_noted_item_of_a_raised_kind_stays_as_read() -> None:
    # The commit wrote the noted edge (citing no unit of the run) merged
    # with what it derived, and the edge write raised: the note keeps the
    # edge as read, like every item of the notes it read.
    edge = _in("alpha", _edge("r-a", _VENDOR, _BUYER, "ua"))
    manager, stored = _with_note([edge], ["ua"])
    read = manager.read_pending_writes(["alpha"])
    written = [
        r.model_copy(update={"description": "as merged"}) for r in read.relationships
    ]

    manager.note_pending_writes(
        {"graph_relationships": _raised()}, written, recorded=False, run_units=["ub"]
    )

    assert [r["description"] for r in stored()["relationships"]] == [edge.description]


def test_a_removal_holds_the_noted_communities_the_next_commit_writes() -> None:
    # R16V-1: a removal before the commit keeps the communities the note
    # holds, as a vertex or as a report's, on the entities it strips: the
    # commit writes them. Not one citing only the removed units (the commit
    # drops it), nor any once the commit read the note (stored by then).
    def community(cid: str, units: list[str]) -> Community:
        return _in(
            "alpha",
            Community(
                id=cid,
                name=cid,
                level="0",
                parent="-1",
                children=[],
                text_unit_ids=units,
            ),
        )

    report = _in(
        "alpha",
        CommunityReport(
            id="rep-3",
            name="r",
            community_id="com-3",
            summary="s",
            text_unit_ids=["ua"],
        ),
    )
    manager, _ = _with_note(
        [community("com-1", ["ua", "ub"]), community("com-2", ["ub"]), report],
        ["ua", "ub"],
    )
    pending = manager._pending_writes

    assert pending.community_ids("alpha", ["ub"]) == {"com-1", "com-3"}
    assert pending.community_ids("beta", ["ub"]) == set()
    manager.read_pending_writes(["alpha"])
    assert pending.community_ids("alpha", ["ub"]) == set()
