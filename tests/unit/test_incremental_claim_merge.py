# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""The same claim in two documents, built incrementally (AWS-free).

A claim's id derives from its subject, object, type, dates and statement,
not from its document, so a second document stating it yields the stored claim's id. The
incremental commit must merge the two as the full build's ``ClaimResolver``
does, and removing one document must strip its text units from the claim.
"""

from __future__ import annotations

import pytest

from tests.fixtures.fakes.doc_status import FakeDocStatusStore
from tests.fixtures.fakes.stores import FakeGraphStore, FakeVectorStore
from unified_kg_rag.application.ingestion.incremental import (
    IncrementalIndexer,
    _remap_references,
    build_document_lineage,
)
from unified_kg_rag.application.storage.indexing_manager import IndexingManager
from unified_kg_rag.application.storage.stored_items import (
    write_claims_new_ids_first,
)
from unified_kg_rag.domain.ingestion.claim_resolver import (
    ClaimResolver,
    resolved_claim_id,
)
from unified_kg_rag.domain.ingestion.delta_detector import (
    detect_delta,
    document_doc_id,
)
from unified_kg_rag.domain.ingestion.derivation import Derived
from unified_kg_rag.domain.ingestion.merge import (
    merge_claims,
    remove_claim_text_units,
)
from unified_kg_rag.domain.models import (
    Claim,
    CommunityFinding,
    CommunityReport,
    Config,
    Document,
    Entity,
    TextUnit,
)
from unified_kg_rag.ports.indexer import IndexingStats

pytestmark = pytest.mark.unit

_CLAIM_ID = "claim-vendor-supplies-buyer"


def _doc(path: str) -> Document:
    return Document(
        page_content=f"content {path}",
        document_id=path,
        file_name=path,
        file_path=path,
    )


def _claim(path: str, suffix: str = "default") -> Claim:
    return Claim(
        id=_CLAIM_ID,
        subject_id="e-vendor",
        subject_name="Vendor",
        object_id="e-buyer",
        object_name="Buyer",
        type="SUPPLY",
        status="TRUE",
        # One statement in every document (part of the claim's id).
        description="Vendor supplies Buyer.",
        source_text=f"source {path}",
        text_unit_ids=[f"tu-{path}"],
        attributes={"index": suffix},
    )


def _extract(paths: list[str], suffix: str = "default"):
    attributes = {"index": suffix}
    units = [
        TextUnit(
            id=f"tu-{p}",
            text=f"Vendor supplies Buyer ({p})",
            document_ids=[p],
            attributes=attributes,
        )
        for p in paths
    ]
    entities = [
        Entity(
            id=f"e-{n.lower()}",
            name=n,
            text_unit_ids=[u.id for u in units],
            attributes=attributes,
        )
        for n in ("Vendor", "Buyer")
    ]
    return units, entities, [_claim(p, suffix) for p in paths]


def _run(store, manager, corpus: list[str], suffix: str = "default") -> None:
    # A fresh indexer per run, as each ingestion run builds one.
    inc = IncrementalIndexer(store, manager, suffix=suffix)
    docs = [_doc(p) for p in corpus]
    delta, fingerprints = detect_delta(docs, store)
    inc.write_ahead(delta, [])
    assert inc.remove_changed_and_deleted(delta)
    todo = [d for d in docs if document_doc_id(d) in set(delta.to_process)]
    if not todo:
        return
    units, entities, claims = _extract([d.file_path for d in todo], suffix)
    lineages = build_document_lineage(todo, units, suffix=suffix)
    inc.write_ahead(delta, lineages)
    inc.commit(
        lineages=lineages,
        fingerprints=fingerprints,
        text_units=units,
        entities=entities,
        relationships=[],
        claims=claims,
    )


@pytest.fixture
def stores():
    config = Config()
    vector = FakeVectorStore(opensearch_config=config.indexing.opensearch)
    manager = IndexingManager(
        config=config, vector_indexer=vector, graph_indexer=FakeGraphStore()
    )
    return FakeDocStatusStore(), manager, vector


def test_adding_a_document_merges_its_claim_into_the_stored_one(stores) -> None:
    store, manager, vector = stores
    _run(store, manager, ["a.txt"])
    _run(store, manager, ["a.txt", "b.txt"])

    (stored,) = vector.data["claims"].values()
    _, entities, claims = _extract(["a.txt", "b.txt"])
    (full,), _ = ClaimResolver(
        Config(), use_process_pool=False, show_progress=False
    ).resolve(claims, entities)
    assert stored.text_unit_ids == full.text_unit_ids == ["tu-a.txt", "tu-b.txt"]
    assert stored.description == full.description
    assert stored.source_text == full.source_text


@pytest.mark.parametrize("suffix", ["default", "acme"])
def test_deleting_a_document_strips_its_text_units_from_a_shared_claim(
    stores, suffix: str
) -> None:
    # Under a non-default suffix (document_parsing.namespace) the claim
    # read back must be written back to that suffix's index, not the
    # default one.
    store, manager, vector = stores
    _run(store, manager, ["a.txt"], suffix)
    _run(store, manager, ["a.txt", "b.txt"], suffix)
    _run(store, manager, ["a.txt"], suffix)

    (stored,) = vector.data["claims"].values()
    assert stored.text_unit_ids == ["tu-a.txt"]
    assert stored.attributes == {"index": suffix}


def test_a_half_written_document_decides_nothing_about_the_claims_of_others(
    stores, mocker
) -> None:
    # An interrupted run left the text unit "half" of a document no run
    # finished. The claims it alone states are left as stored; one another
    # document states too is derived from that one's unit; and a claim that
    # now takes the id of one it alone states is the one stored, with the
    # unit of the document that is whole.
    _, manager, _ = stores
    claims = [
        _claim("a.txt").model_copy(update={"id": id_, "text_unit_ids": units})
        for id_, units in {
            "moved": ["a"],
            "shared": ["half", "a"],
            "its-own": ["half"],
            "taken": ["half"],
        }.items()
    ]

    def derive(_suffix, _entities, _edges, given, *_args, **_kwargs) -> Derived:
        return Derived(
            claims=[
                c.model_copy(update={"id": "taken"}) if c.id == "moved" else c
                for c in given
            ],
            id_remap={"moved": "taken"},
        )

    derived = mocker.patch.object(manager, "derive", side_effect=derive)
    manager.expect_delta([], [], unfinished_units={"half"})

    stored = manager._merge._derive_claims("default", claims)

    assert {c.id: c.text_unit_ids for c in stored} == {
        "taken": ["a"],
        "shared": ["a"],
        "its-own": ["half"],
    }
    assert len(stored) == 3
    # Nothing but such claims: nothing to derive.
    assert manager._merge._derive_claims("default", claims[2:]) == claims[2:]
    assert derived.call_count == 1
    # The next run that finishes the document derives them all.
    manager.reset_run_state()
    manager._merge._derive_claims("default", claims[1:])
    assert derived.call_args.args[3] == claims[1:]


def test_merge_claims_is_idempotent_and_disputes_disagreeing_statuses() -> None:
    # A stored status used to stay whatever the delta stated.
    stored = _claim("a.txt").model_copy(update={"status": "FALSE"})
    delta = _claim("b.txt")

    (once,) = merge_claims([stored], [delta])
    (twice,) = merge_claims([once], [delta])

    assert once == twice
    assert once.status == "disputed"
    assert once.description == "Vendor supplies Buyer."
    assert once.source_text == "source a.txt\nsource b.txt"
    # A delta claim with nothing stored is returned as it is.
    assert merge_claims([], [delta]) == [delta]


def test_remove_claim_text_units_returns_only_the_claims_it_changed() -> None:
    shared = _claim("a.txt").model_copy(update={"text_unit_ids": ["tu-a", "tu-b"]})
    other = _claim("c.txt").model_copy(update={"id": "other"})

    (stripped,) = remove_claim_text_units([shared, other], ["tu-b"])

    assert stripped.id == _CLAIM_ID
    assert stripped.text_unit_ids == ["tu-a"]
    assert shared.text_unit_ids == ["tu-a", "tu-b"]


@pytest.mark.parametrize(
    ("stored_statuses", "delta_status"),
    [
        (("TRUE",), "FALSE"),
        (("SUSPECTED",), "TRUE"),
        (("TRUE", "TRUE"), "FALSE"),
        (("UNKNOWN",), "TRUE"),
        (("TRUE", "UNKNOWN"), "TRUE"),
        (("TRUE", "FALSE"), "TRUE"),
        ((None,), "UNKNOWN"),
    ],
)
def test_merge_claims_status_matches_the_resolver(
    stored_statuses: tuple[str | None, ...], delta_status: str
) -> None:
    # The stored claim keeps no per-status counts: the status a stored
    # claim's statements merged into, merged with a delta's, must be what the
    # full build's resolver gives all the statements (it disagreed with a
    # majority vote: a stored TRUE of two statements stayed TRUE after a
    # FALSE, where the full build's tie read FALSE).
    resolver = ClaimResolver(Config(), use_process_pool=False, show_progress=False)
    statements = [
        _claim(f"s{n}.txt").model_copy(update={"status": status})
        for n, status in enumerate(stored_statuses)
    ]
    stored = resolver._merge_claims(statements)
    delta = _claim("b.txt").model_copy(update={"status": delta_status})

    (merged,) = merge_claims([stored], [delta])

    expected = resolver._merge_claims([*statements, delta]).status
    assert (merged.status or "") == expected


def test_merge_claims_unions_document_filters() -> None:
    stored = _claim("a.txt").model_copy(
        update={"attributes": {"index": "default", "filters": {"tenant": "a"}}}
    )
    delta = _claim("b.txt").model_copy(
        update={"attributes": {"index": "default", "filters": {"tenant": "b"}}}
    )

    (merged,) = merge_claims([stored], [delta])

    assert merged.attributes == {"index": "default", "filters": {"tenant": ["a", "b"]}}


def test_remapped_claims_are_rekeyed_and_merged() -> None:
    # Two delta claims whose subjects ("Acme" and "Acme Inc", separate
    # entities in this run) both merged into the stored entity e-acme: they
    # become the one claim the full build would have, under its id.
    def delta(subject_id: str, unit: str) -> Claim:
        claim = _claim(unit).model_copy(update={"subject_id": subject_id})
        claim_id = resolved_claim_id(claim)
        return claim.model_copy(update={"id": claim_id, "short_id": claim_id[:8]})

    first, second = delta("e-acme-2", "a.txt"), delta("e-acme-3", "b.txt")
    remap = {"default": {"e-acme-2": "e-acme", "e-acme-3": "e-acme"}}

    _, (claim,), _ = _remap_references(None, [first, second], remap)

    expected = resolved_claim_id(
        _claim("x").model_copy(update={"subject_id": "e-acme"})
    )
    assert claim.id == expected
    assert claim.subject_id == "e-acme"
    assert claim.text_unit_ids == ["tu-a.txt", "tu-b.txt"]


def test_remapped_report_findings_cite_the_ids_the_merge_kept() -> None:
    # A delta report's findings cite the run's entities; one that merged
    # into a stored entity under another id is written only under that id.
    report = CommunityReport(
        id="cr-1",
        name="Acme",
        community_id="c-1",
        findings=[
            CommunityFinding(
                summary="Acme supplies Buyer",
                entity_ids=["e-acme-2", "e-buyer", "e-acme-3"],
                relationship_ids=["r-2", "r-3"],
            )
        ],
    )
    other = report.model_copy(
        update={"id": "cr-2", "attributes": {"index": "tenant-b"}}
    )
    remap = {"default": {"e-acme-2": "e-acme", "e-acme-3": "e-acme", "r-2": "r-1"}}

    _, _, (remapped, untouched) = _remap_references(None, None, remap, [report, other])

    assert remapped.findings[0].entity_ids == ["e-acme", "e-buyer"]
    assert remapped.findings[0].relationship_ids == ["r-1", "r-3"]
    assert remapped.findings[0].summary == "Acme supplies Buyer"
    # Another suffix's remap only applies to its own items.
    assert untouched.findings == report.findings
    assert report.findings[0].entity_ids[0] == "e-acme-2"  # not mutated


def _claim_of(claim_id: str) -> Claim:
    return _claim("/c/a.txt").model_copy(update={"id": claim_id})


@pytest.mark.parametrize("rejected", [False, True])
def test_a_claim_overwriting_a_stored_one_waits_for_the_claims_under_new_ids(
    mocker, rejected: bool
) -> None:
    # A stored claim overwritten with another statement holds its own lines
    # until the claim they moved to (under a new id) is written: a rejected
    # write of that one holds the overwrite back, counted failed by id. The
    # overwrites keeping every unit and line of their stored copy (restated
    # claims) lose nothing, and are written: held back too, they counted
    # failed, and one rejected new claim failed the whole commit.
    vector = FakeVectorStore()
    put = vector.upsert_claims

    def upsert(claims: list[Claim]) -> IndexingStats:
        if rejected and any(c.id == "new" for c in claims):
            stats = IndexingStats(total_items=len(claims))
            stats.add_error("rejected", len(claims), [c.id for c in claims])
            return stats
        return put(claims)

    writes = mocker.patch.object(vector, "upsert_claims", side_effect=upsert)
    in_place = mocker.spy(vector, "update_claim_lineage")
    restated = _claim_of("restated").model_copy(
        update={
            "description": "Vendor supplies Buyer.\nAnd per /c/b.txt.",
            "text_unit_ids": ["tu-/c/a.txt", "tu-/c/b.txt"],
        }
    )
    claims = [
        _claim_of("stored"),
        _claim_of("new"),
        _claim_of("same"),
        restated,
        _claim_of("split"),
        _claim_of("quoted"),
    ]
    # The stored copy of "stored" holds a unit, and those of "split" and
    # "quoted" a line of its one unit, that moved to "new".
    stored_copy = _claim_of("stored").model_copy(
        update={"text_unit_ids": ["tu-/c/a.txt", "tu-/c/n.txt"]}
    )
    split_copy = _claim_of("split").model_copy(
        update={"description": "Vendor supplies Buyer.\nAnd Xeno."}
    )

    stats = write_claims_new_ids_first(
        vector,
        claims,
        stored={
            "stored": stored_copy,
            "same": _claim_of("same"),
            "restated": _claim_of("restated"),
            "split": split_copy,
            "quoted": _claim_of("quoted").model_copy(
                update={"source_text": "source /c/a.txt\nXeno"}
            ),
        },
        lineage_only={"same"},
    )

    written = [[c.id for c in call.args[0]] for call in writes.call_args_list]
    assert stats.total_items == 6
    assert [c.id for c in in_place.call_args.args[0]] == ["same"]
    if rejected:
        assert written == [["new"], ["restated"]]
        assert sorted(stats.failed_ids) == ["new", "quoted", "split", "stored"]
    else:
        assert written == [["new"], ["stored", "restated", "split", "quoted"]]
        assert stats.failed_items == 0
