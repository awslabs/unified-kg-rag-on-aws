# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""End-to-end incremental indexing over fake stores + fake registry (AWS-free).

Drives IncrementalIndexer (the production orchestrator) against the real
IndexingManager wired to in-memory fake graph/vector stores and the fake
doc-status registry, proving the add -> change -> delete cycle reaches the
stores: deltas upsert, deletions propagate, and shared artifacts survive.
"""

from __future__ import annotations

import pytest

from tests.fixtures.doc_status_records import all_records
from tests.fixtures.fakes.doc_status import FakeDocStatusStore
from tests.fixtures.fakes.embeddings import HashingEmbeddingFactory
from tests.fixtures.fakes.stores import FakeGraphStore, FakeVectorStore
from unified_kg_rag.adapters.providers import Providers
from unified_kg_rag.application.ingestion.incremental import (
    IncrementalIndexer,
    build_document_lineage,
)
from unified_kg_rag.application.storage.indexing_manager import IndexingManager
from unified_kg_rag.domain.ingestion.delta_detector import compute_doc_id, detect_delta
from unified_kg_rag.domain.models import (
    Config,
    Document,
    DocumentLineage,
    Entity,
    Relationship,
    TextUnit,
)
from unified_kg_rag.shared import DataProcessingError

pytestmark = pytest.mark.integration


@pytest.fixture
def harness():
    config = Config()
    graph = FakeGraphStore()
    vector = FakeVectorStore(opensearch_config=config.indexing.opensearch)
    manager = IndexingManager(config=config, vector_indexer=vector, graph_indexer=graph)
    store = FakeDocStatusStore()
    inc = IncrementalIndexer(store, manager)
    return inc, store, graph, vector


def _doc(path: str, text: str) -> Document:
    return Document(
        page_content=text,
        document_id=path,  # use path as the per-run id for deterministic lineage
        file_name=path.rsplit("/", 1)[-1],
        file_path=path,
    )


def _artifacts_for(doc: Document, entity_ids: list[str]):
    tu = TextUnit(
        id=f"tu-{doc.document_id}", text="...", document_ids=[doc.document_id]
    )
    entities = [Entity(id=e, name=e, text_unit_ids=[tu.id]) for e in entity_ids]
    return [tu], entities


def _commit(inc, docs, all_text_units, all_entities, all_relationships=None):
    delta, fingerprints = detect_delta(docs, inc.doc_status)
    lineages = build_document_lineage(documents=docs, text_units=all_text_units)
    inc.commit(
        lineages=lineages,
        fingerprints=fingerprints,
        text_units=all_text_units,
        entities=all_entities,
        relationships=all_relationships or [],
    )
    return delta


def test_add_then_delete_cycle_reaches_stores(harness) -> None:
    inc, store, graph, vector = harness

    a, b = _doc("/a.txt", "Alice at Acme"), _doc("/b.txt", "Bob at Beta")
    tu_a, ent_a = _artifacts_for(a, ["e-alice"])
    tu_b, ent_b = _artifacts_for(b, ["e-bob"])

    # Initial run: both docs.
    _commit(inc, [a, b], tu_a + tu_b, ent_a + ent_b)
    assert vector.ids("entities") == {"e-alice", "e-bob"}
    assert graph.ids("entities") == {"e-alice", "e-bob"}
    assert {r.doc_id for r in all_records(store)} == {
        compute_doc_id("/a.txt"),
        compute_doc_id("/b.txt"),
    }

    # Second run: /b.txt deleted from the corpus -> its artifacts pruned.
    delta = detect_delta([a], inc.doc_status)[0]
    assert delta.deleted == [compute_doc_id("/b.txt")]
    inc.remove_changed_and_deleted(delta)
    inc.commit([], {})

    assert "e-bob" not in vector.ids("entities")
    assert "e-bob" not in graph.ids("entities")
    assert "e-alice" in vector.ids("entities")  # survivor untouched
    assert {r.doc_id for r in all_records(store)} == {compute_doc_id("/a.txt")}


def test_shared_entity_survives_deletion(harness) -> None:
    inc, store, graph, vector = harness

    a, b = _doc("/a.txt", "x"), _doc("/b.txt", "y")
    tu_a = TextUnit(id="tu-a", text="...", document_ids=[a.document_id])
    tu_b = TextUnit(id="tu-b", text="...", document_ids=[b.document_id])
    # Both documents reference the SAME shared entity (different text units).
    shared = Entity(id="e-shared", name="Shared", text_unit_ids=["tu-a", "tu-b"])

    _commit(inc, [a, b], [tu_a, tu_b], [shared])
    assert vector.ids("entities") == {"e-shared"}

    # Delete /b.txt: e-shared is still referenced by /a.txt -> must NOT be removed.
    delta = detect_delta([a], inc.doc_status)[0]
    inc.remove_changed_and_deleted(delta)
    assert "e-shared" in vector.ids("entities")
    assert "e-shared" in graph.ids("entities")


def _shared_vendor_corpus(inc):
    """doc a and doc b both mention Vendor and its edge to Buyer."""
    a, b = _doc("/a.txt", "x"), _doc("/b.txt", "y")
    tu_a = TextUnit(id="tu-a", text="...", document_ids=[a.document_id])
    tu_b = TextUnit(id="tu-b", text="...", document_ids=[b.document_id])
    vendor = Entity(
        id="e-vendor",
        name="Vendor",
        description="Vendor supplies parts.",
        text_unit_ids=["tu-a", "tu-b"],
    )
    buyer = Entity(id="e-buyer", name="Buyer", text_unit_ids=["tu-a", "tu-b"])
    supplies = Relationship(
        id="r-supplies",
        source_id="e-vendor",
        target_id="e-buyer",
        type="SUPPLIES",
        weight=2.0,
        text_unit_ids=["tu-a", "tu-b"],
    )
    _commit(inc, [a, b], [tu_a, tu_b], [vendor, buyer], [supplies])
    return a, b


def test_deleting_a_doc_strips_its_text_units_from_shared_artifacts(harness) -> None:
    inc, _, graph, vector = harness
    a, _ = _shared_vendor_corpus(inc)

    inc.remove_changed_and_deleted(detect_delta([a], inc.doc_status)[0])

    (vendor,) = graph.read_entities(["e-vendor"])
    assert vendor.text_unit_ids == ["tu-a"]
    # The description cannot be re-derived without an LLM call and is kept.
    assert vendor.description == "Vendor supplies parts."
    (edge,) = graph.read_relationships(["r-supplies"])
    assert edge.text_unit_ids == ["tu-a"]
    # tu-b's share of the 2.0 is gone.
    assert edge.weight == 1.0
    assert vector.data["entities"]["e-vendor"].text_unit_ids == ["tu-a"]
    assert vector.data["relationships"]["r-supplies"].text_unit_ids == ["tu-a"]
    assert vector.data["relationships"]["r-supplies"].weight == 1.0


def test_changed_doc_replaces_its_text_units_on_shared_artifacts(harness) -> None:
    inc, _, graph, vector = harness
    a, _ = _shared_vendor_corpus(inc)
    edited = _doc("/b.txt", "y, edited")
    tu_b2 = TextUnit(id="tu-b2", text="...", document_ids=[edited.document_id])

    delta = detect_delta([a, edited], inc.doc_status)[0]
    assert inc.remove_changed_and_deleted(delta)
    _commit(
        inc,
        [edited],
        [tu_b2],
        [Entity(id="e-vendor", name="Vendor", text_unit_ids=["tu-b2"])],
    )

    (vendor,) = graph.read_entities(["e-vendor"])
    assert vendor.text_unit_ids == ["tu-a", "tu-b2"]
    assert vector.data["entities"]["e-vendor"].text_unit_ids == ["tu-a", "tu-b2"]


def test_exclusive_deletion_is_scoped_per_suffix(harness) -> None:
    # "Vendor" has the same id in both tenants. Deleting tenant-a's only
    # document must remove tenant-a's Vendor even though tenant-b's document
    # still references the same id, and must leave tenant-b's Vendor alone.
    inc, store, graph, vector = harness
    for suffix in ("tenant-a", "tenant-b"):
        inc.commit(
            lineages=[
                DocumentLineage(
                    doc_id=f"doc-{suffix}",
                    suffix=suffix,
                    text_unit_ids=[f"tu-{suffix}"],
                )
            ],
            fingerprints={f"doc-{suffix}": "h"},
            entities=[
                Entity(
                    id="e-vendor",
                    name="Vendor",
                    text_unit_ids=[f"tu-{suffix}"],
                    attributes={"index": suffix},
                )
            ],
        )

    assert inc.remove_obsolete_artifacts(["doc-tenant-a"])
    inc.doc_status.delete("doc-tenant-a")

    assert graph.read_entities(["e-vendor"], suffix="tenant-a") == []
    (kept,) = graph.read_entities(["e-vendor"], suffix="tenant-b")
    assert kept.text_unit_ids == ["tu-tenant-b"]
    assert {suffix for _, suffix in vector.delete_calls} == {"tenant-a"}
    assert [r.doc_id for r in all_records(store)] == ["doc-tenant-b"]


def test_an_entity_another_namespace_cites_is_stripped_not_deleted(harness) -> None:
    # Two namespaces (additional suffixes) can write one item suffix: the
    # removal finds what cites the removed text units in the stores, so an
    # entity a document of the other namespace also states is kept.
    inc, store, graph, vector = harness
    for doc_id, unit in (("default-x#x", "tu-x"), ("default-y#y", "tu-y")):
        inc.commit(
            lineages=[DocumentLineage(doc_id=doc_id, text_unit_ids=[unit])],
            fingerprints={doc_id: "h"},
            text_units=[TextUnit(id=unit, text="...", document_ids=[doc_id])],
            entities=[Entity(id="e-vendor", name="Vendor", text_unit_ids=[unit])],
        )

    assert inc.remove_obsolete_artifacts(["default-x#x"])

    (vendor,) = graph.read_entities(["e-vendor"])
    assert vendor.text_unit_ids == ["tu-y"]
    assert vector.ids("text_units") == {"tu-y"}


def test_a_direct_api_record_retains_for_a_scoped_run_of_its_namespace(
    mocker,
) -> None:
    """Direct API without a scope, then a scoped run in the same stores.

    With ``indexing.additional_suffix`` set, the indexers write under
    ``default-x`` while a scope-less direct-API run keys its records by the
    bare suffix (``compute_doc_id(path, "default")``). A later scoped run in
    ``default-x`` that adds and deletes a document sharing an entity must
    not delete it.
    """
    config = Config()
    config.indexing.additional_suffix = "x"
    graph = FakeGraphStore()
    vector = FakeVectorStore(opensearch_config=config.indexing.opensearch)
    manager = IndexingManager(config=config, vector_indexer=vector, graph_indexer=graph)
    store = FakeDocStatusStore()

    direct = IncrementalIndexer(store, manager)
    a = _doc("a.txt", "Vendor ships.")
    tu_a, _ = _artifacts_for(a, [])
    shared = Entity(id="e-shared", name="Shared", text_unit_ids=[tu_a[0].id])
    _commit(direct, [a], tu_a, [shared])
    (record,) = all_records(store)
    assert record.scope is None
    assert record.doc_id == compute_doc_id("a.txt", "default")

    scoped = IncrementalIndexer(store, manager, scope="default-x|/corpus")
    c = _doc("c.txt", "Vendor bills.")
    c.metadata["registry_namespace"] = "default-x"
    c.metadata["registry_source"] = "/corpus"
    tu_c, _ = _artifacts_for(c, [])
    shared_c = Entity(id="e-shared", name="Shared", text_unit_ids=[tu_c[0].id])
    _commit(scoped, [c], tu_c, [shared_c])
    delta, _ = detect_delta([], scoped.doc_status, scoped.scope)
    assert delta.deleted == [compute_doc_id("c.txt", "default-x", "/corpus")]
    assert scoped.remove_changed_and_deleted(delta)

    assert "e-shared" in graph.ids("entities")
    assert "e-shared" in vector.ids("entities")


def test_a_graph_that_lost_the_registrys_documents_fails_fast(harness) -> None:
    # An in-memory Gremlin Server restarted: the registry still lists the
    # document, so the diff calls it unchanged, but the graph is empty.
    inc, store, graph, _ = harness
    a = _doc("/a.txt", "x")
    tus, ents = _artifacts_for(a, ["e-vendor"])
    _commit(inc, [a], tus, ents)
    delta, _ = detect_delta([a, _doc("/b.txt", "y")], store)

    inc.check_graph_holds_registry(delta)

    graph.clear(["default"])
    with pytest.raises(DataProcessingError, match="indexing.reset"):
        inc.check_graph_holds_registry(delta)


def test_a_graph_lost_while_the_run_writes_stops_the_commit(harness) -> None:
    # An in-memory Gremlin Server restarted after the run's check: the run
    # writes its delta into the empty graph, and the commit must not record
    # the unchanged document as indexed over it.
    inc, store, graph, vector = harness
    a, b = _doc("/a.txt", "x"), _doc("/b.txt", "y")
    tu_a, ent_a = _artifacts_for(a, ["e-a"])
    tu_b, ent_b = _artifacts_for(b, ["e-b"])
    _commit(inc, [a, b], tu_a + tu_b, ent_a + ent_b)
    before = {r.doc_id: r for r in all_records(store)}
    c = _doc("/c.txt", "z")
    tu_c, ent_c = _artifacts_for(c, ["e-c"])
    delta, _ = detect_delta([a, b, c], store)
    inc.check_graph_holds_registry(delta)

    graph.clear(["default"])
    with pytest.raises(DataProcessingError, match="lost while this run wrote"):
        _commit(inc, [a, b, c], tu_c, ent_c)
    assert {r.doc_id: r for r in all_records(store)} == before
    assert graph.ids("entities") == {"e-c"}
    # The next run stops before it writes: the vector store still holds
    # the entities the graph lost.
    with pytest.raises(DataProcessingError, match="graph store does not hold"):
        inc.check_graph_holds_registry(detect_delta([a, b, c], store)[0])
    assert vector.ids("entities") >= {"e-a", "e-b"}


def _hub_and_one(inc):
    # a.txt and c.txt name a hub (one entity citing both), b.txt its own.
    a, b, c = _doc("/a.txt", "x"), _doc("/b.txt", "y"), _doc("/c.txt", "z")
    tu_a, _ = _artifacts_for(a, [])
    tu_b, ent_b = _artifacts_for(b, ["e-b"])
    tu_c, _ = _artifacts_for(c, [])
    hub = Entity(id="e-hub", name="Hub", text_unit_ids=[tu_a[0].id, tu_c[0].id])
    _commit(inc, [a, b, c], tu_a + tu_b + tu_c, [hub, *ent_b])
    return [a, b, c], ent_b


def test_a_graph_that_lost_one_documents_entities_fails_fast(harness) -> None:
    # An in-memory Gremlin Server restarted while a run wrote: the run wrote
    # back a hub entity citing some of the unchanged documents, but b.txt's
    # entity is gone from the graph while the vector store holds it. Probed
    # per suffix, the hub hid the loss and the next run committed over it.
    inc, store, graph, vector = harness
    docs, _ = _hub_and_one(inc)
    delta, _ = detect_delta([*docs, _doc("/d.txt", "w")], store)
    inc.check_graph_holds_registry(delta)

    graph.delete_by_id(["e-b"])
    assert graph.ids("entities") == {"e-hub"}
    with pytest.raises(DataProcessingError, match="graph store does not hold"):
        inc.check_graph_holds_registry(delta)
    assert "e-b" in vector.ids("entities")


def _hub_citing_all(inc):
    # Every document names the hub, and b.txt one entity of its own.
    docs, ent_b = _hub_and_one(inc)
    units = [f"tu-{d.document_id}" for d in docs]
    hub = Entity(id="e-hub", name="Hub", text_unit_ids=units)
    inc.indexing_manager.graph_indexer.upsert_entities([hub])
    inc.indexing_manager.vector_indexer.upsert_entities([hub])
    return docs, ent_b


def test_a_hub_citing_every_document_does_not_hide_a_lost_entity(harness) -> None:
    # The hub cites a unit of every probed document, so each one is cited,
    # but b.txt's own entity is gone from the graph while the vector store
    # holds it: compared by id, the probe refuses.
    inc, store, graph, vector = harness
    docs, _ = _hub_citing_all(inc)
    delta, _ = detect_delta([*docs, _doc("/d.txt", "w")], store)
    inc.check_graph_holds_registry(delta)

    graph.delete_by_id(["e-b"])
    with pytest.raises(DataProcessingError, match="1 of the entities probed"):
        inc.check_graph_holds_registry(delta)
    assert "e-b" in vector.ids("entities")


def test_a_hub_written_back_does_not_hide_a_loss_from_the_commit(harness) -> None:
    # Lost after the run's check (a restart mid-run): the run writes the hub
    # back citing every document, and its check before the commit, by id,
    # still finds b.txt's entity gone.
    inc, store, graph, _ = harness
    docs, _ = _hub_citing_all(inc)
    before = {r.doc_id: r for r in all_records(store)}
    d = _doc("/d.txt", "w")
    tu_d, _ = _artifacts_for(d, [])
    units = [f"tu-{doc.document_id}" for doc in (*docs, d)]
    hub = Entity(id="e-hub", name="Hub", text_unit_ids=units)
    delta, _ = detect_delta([*docs, d], store)
    inc.check_graph_holds_registry(delta)

    graph.clear(["default"])
    with pytest.raises(DataProcessingError, match="lost while this run wrote"):
        _commit(inc, [*docs, d], tu_d, [hub])
    assert {r.doc_id: r for r in all_records(store)} == before
    assert graph.ids("entities") == {"e-hub"}


def test_an_entity_the_run_deletes_from_both_stores_is_not_lost(harness) -> None:
    # The run itself may delete a held entity (a re-key retires its old id):
    # gone from the vector store too, it is not a loss of the graph.
    inc, store, graph, vector = harness
    docs, _ = _hub_citing_all(inc)
    d = _doc("/d.txt", "w")
    tu_d, _ = _artifacts_for(d, [])
    delta, _ = detect_delta([*docs, d], store)
    inc.check_graph_holds_registry(delta)

    graph.delete_by_id(["e-b"])
    vector.delete_by_id(
        ["e-b"],
        inc.indexing_manager.config.indexing.opensearch.entities_index_prefix,
        "default",
    )
    _commit(inc, [*docs, d], tu_d, [])
    assert compute_doc_id("/d.txt") in {r.doc_id for r in all_records(store)}


def test_the_graph_probe_excuses_entities_a_commit_note_names(harness) -> None:
    # An interrupted commit re-keyed b.txt's entity: the note names it, the
    # vector store still holds it, the graph does not. The next commit
    # finishes it; only the noted ids are excused.
    inc, store, graph, vector = harness
    docs, _ = _hub_citing_all(inc)
    graph.delete_by_id(["e-b"])
    vector.write_extraction_records(
        {"pending-commit": {"entity_ids": [], "retired_ids": ["e-b"]}},
        suffix="default",
    )
    delta, _ = detect_delta([*docs, _doc("/d.txt", "w")], store)

    inc.check_graph_holds_registry(delta)

    graph.delete_by_id(["e-hub"])
    with pytest.raises(DataProcessingError, match="graph store does not hold"):
        inc.check_graph_holds_registry(delta)


@pytest.mark.parametrize("parts", [False, True])
def test_the_graph_probe_excuses_entities_a_pending_writes_note_holds(
    harness, monkeypatch: pytest.MonkeyPatch, parts: bool
) -> None:
    # The graph store failed b.txt's entity write and the commit noted it for
    # the next one (pending_writes): the vector store holds it, the graph
    # does not, and the stores lost nothing. Split or whole, the note excuses
    # the entities it holds, and only those.
    from unified_kg_rag.application.storage import pending_writes

    inc, store, graph, _ = harness
    docs, ent_b = _hub_and_one(inc)
    graph.delete_by_id(["e-b"])
    if parts:
        monkeypatch.setattr(pending_writes, "_PART_BYTES", 1)
    other = Entity(id="e-other", name="Other", text_unit_ids=["tu-other"])
    noted = [e.model_dump(mode="json") for e in (other, *ent_b)]
    notes = pending_writes.PendingWrites(inc.indexing_manager)
    notes._write("default", {"entities": noted})
    note = inc.indexing_manager.vector_indexer.read_extraction_records(
        [pending_writes.PENDING_WRITES]
    )[pending_writes.PENDING_WRITES]
    assert bool(note.get("parts")) is parts
    delta, _ = detect_delta([*docs, _doc("/d.txt", "w")], store)

    inc.check_graph_holds_registry(delta)

    graph.delete_by_id(["e-hub"])
    with pytest.raises(DataProcessingError, match="graph store does not hold"):
        inc.check_graph_holds_registry(delta)


def test_a_commit_after_the_check_keeps_the_graph_it_found(harness) -> None:
    # The run's own writes and removals never drop an unchanged document's
    # text units: the commit goes through, and the check before it reads
    # only the documents the first one found.
    inc, store, graph, _ = harness
    a, b = _doc("/a.txt", "x"), _doc("/b.txt", "y")
    tu_a, ent_a = _artifacts_for(a, ["e-shared"])
    tu_b, ent_b = _artifacts_for(b, ["e-b"])
    _commit(inc, [a, b], tu_a + tu_b, ent_a + ent_b)
    c = _doc("/c.txt", "z")
    tu_c, _ = _artifacts_for(c, [])
    shared = Entity(id="e-shared", name="e-shared", text_unit_ids=[tu_c[0].id])
    delta, _ = detect_delta([a, b, c], store)
    inc.check_graph_holds_registry(delta)
    _commit(inc, [a, b, c], tu_c, [shared])
    assert {r.doc_id for r in all_records(store)} == {
        compute_doc_id(p) for p in ("/a.txt", "/b.txt", "/c.txt")
    }
    assert graph.ids("entities") == {"e-shared", "e-b"}


def test_a_vector_store_that_lost_the_registrys_documents_fails_fast(
    harness,
) -> None:
    # The vector database was deleted (or providers.vector.sqlite_path
    # changed) while the graph and the registry stayed: the run would index
    # only the delta into a fresh vector store, with no error.
    inc, store, _, vector = harness
    a = _doc("/a.txt", "x")
    tus, ents = _artifacts_for(a, ["e-vendor"])
    _commit(inc, [a], tus, ents)
    delta, _ = detect_delta([a, _doc("/b.txt", "y")], store)

    inc.check_graph_holds_registry(delta)

    vector.clear(["default"])
    with pytest.raises(DataProcessingError, match="vector store.*indexing.reset"):
        inc.check_graph_holds_registry(delta)


def test_the_vector_probe_is_skipped_by_a_store_that_cannot_tell(
    harness, monkeypatch: pytest.MonkeyPatch
) -> None:
    inc, store, _, vector = harness
    a = _doc("/a.txt", "x")
    tus, ents = _artifacts_for(a, ["e-vendor"])
    _commit(inc, [a], tus, ents)
    vector.clear(["default"])
    # The port default: a backend that cannot read text units back.
    monkeypatch.setattr(vector, "read_text_unit_ids", lambda ids, suffix=None: None)

    inc.check_graph_holds_registry(detect_delta([a], store)[0])


def test_embedded_stores_moved_vector_file_fails_fast(tmp_path) -> None:
    def manager(vector_file: str) -> IndexingManager:
        config = Config()
        config.providers.graph.kind = "sqlite"
        config.providers.graph.sqlite_path = str(tmp_path / "graph.sqlite3")
        config.providers.vector.kind = "sqlite"
        config.providers.vector.sqlite_path = str(tmp_path / vector_file)
        providers = Providers(config, embedding_factory=HashingEmbeddingFactory())
        return IndexingManager(
            config=config,
            vector_indexer=providers.build_vector_indexer(),
            graph_indexer=providers.build_graph_indexer(),
        )

    store = FakeDocStatusStore()
    first = manager("vector.sqlite3")
    a = _doc("/a.txt", "x")
    tus, ents = _artifacts_for(a, ["e-vendor"])
    _commit(IncrementalIndexer(store, first), [a], tus, ents)
    first.close()
    delta, _ = detect_delta([a, _doc("/b.txt", "y")], store)

    same = manager("vector.sqlite3")
    IncrementalIndexer(store, same).check_graph_holds_registry(delta)
    same.close()
    moved = manager("elsewhere.sqlite3")
    with pytest.raises(DataProcessingError, match="vector store"):
        IncrementalIndexer(store, moved).check_graph_holds_registry(delta)
    moved.close()


def test_the_graph_probe_reads_past_documents_without_entities(
    harness, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Entity-less documents (cover pages) first in the corpus: the probe must
    # still reach a document with entities and see that the graph lost it.
    monkeypatch.setattr(
        "unified_kg_rag.application.ingestion.incremental._PROBE_DOCUMENTS", 2
    )
    inc, store, graph, _ = harness
    blanks = [_doc(f"/blank{i}.txt", f"cover {i}") for i in range(5)]
    parties = _doc("/parties.txt", "Vendor meets Buyer.")
    _commit(inc, blanks, [], [])
    tus, ents = _artifacts_for(parties, ["e-vendor"])
    _commit(inc, [parties], tus, ents)
    delta, _ = detect_delta([*blanks, parties, _doc("/new.txt", "y")], store)
    first = [*delta.unchanged, *delta.changed][:2]
    assert not any(r.text_unit_ids for r in store.get_many(first).values())

    inc.check_graph_holds_registry(delta)

    graph.clear(["default"])
    with pytest.raises(DataProcessingError, match="indexing.reset"):
        inc.check_graph_holds_registry(delta)


def test_the_graph_probe_reads_every_record_until_it_finds_entities(
    harness, mocker
) -> None:
    # More entity-less documents than any fixed scan bound would read: the
    # only document with entities comes after 1001 of them.
    inc, store, graph, _ = harness
    blanks = [_doc(f"/blank{i:04d}.txt", f"cover {i}") for i in range(1001)]
    parties = _doc("/parties.txt", "Vendor meets Buyer.")
    _commit(inc, blanks, [], [])
    tus, ents = _artifacts_for(parties, ["e-vendor"])
    _commit(inc, [parties], tus, ents)
    delta, _ = detect_delta([*blanks, parties, _doc("/new.txt", "y")], store)
    stored = [*delta.unchanged, *delta.changed]
    records = store.get_many(stored)
    assert [d for d in stored if records[d].text_unit_ids] == stored[1001:]

    inc.check_graph_holds_registry(delta)

    graph.clear(["default"])
    reads = mocker.spy(store, "get_many")
    with pytest.raises(DataProcessingError, match="indexing.reset"):
        inc.check_graph_holds_registry(delta)
    # Still read in batches, not in one request for the whole registry.
    assert max(len(call.args[0]) for call in reads.call_args_list) <= 20


def test_the_graph_probe_skips_a_registry_without_indexed_documents(harness) -> None:
    inc, store, _, _ = harness
    inc.check_graph_holds_registry(detect_delta([_doc("/a.txt", "x")], store)[0])


def test_the_vector_probe_reads_the_records_suffix(harness) -> None:
    # A run under parsing.index_value: the text units live under its suffix,
    # so probing the default suffix would call every such run's store lost.
    inc, store, _, vector = harness
    a = _doc("/a.txt", "x")
    tu = TextUnit(
        id="tu-a",
        text="...",
        document_ids=[a.document_id],
        attributes={"index": "tenant-a"},
    )
    vendor = Entity(
        id="e-vendor",
        name="Vendor",
        text_unit_ids=["tu-a"],
        attributes={"index": "tenant-a"},
    )
    _, fingerprints = detect_delta([a], store)
    inc.commit(
        lineages=build_document_lineage(
            documents=[a], text_units=[tu], suffix="tenant-a"
        ),
        fingerprints=fingerprints,
        text_units=[tu],
        entities=[vendor],
    )
    assert vector.read_text_unit_ids(["tu-a"]) == []
    delta, _ = detect_delta([a, _doc("/b.txt", "y")], store)

    inc.check_graph_holds_registry(delta)

    vector.clear(["tenant-a"])
    with pytest.raises(DataProcessingError, match="vector store"):
        inc.check_graph_holds_registry(delta)


def test_the_vector_probe_covers_documents_without_entities(harness) -> None:
    # An entity-less corpus (every extraction came back empty): the graph has
    # nothing to probe, but the records still list text units the vector
    # store must hold.
    inc, store, _, vector = harness
    a = _doc("/a.txt", "x")
    tus, _ = _artifacts_for(a, [])
    _commit(inc, [a], tus, [])
    delta, _ = detect_delta([a, _doc("/b.txt", "y")], store)

    inc.check_graph_holds_registry(delta)

    vector.clear(["default"])
    with pytest.raises(DataProcessingError, match="vector store"):
        inc.check_graph_holds_registry(delta)


def test_the_graph_probe_accepts_documents_that_state_no_entity(harness) -> None:
    # Cover pages: their text units are stored, but nothing cites them in
    # either store, so an empty graph answer is not a lost graph.
    inc, store, _, _ = harness
    a = _doc("/a.txt", "x")
    tus, _ = _artifacts_for(a, [])
    _commit(inc, [a], tus, [])

    inc.check_graph_holds_registry(detect_delta([a, _doc("/b.txt", "y")], store)[0])
