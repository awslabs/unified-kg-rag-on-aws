# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""A graph store that loses its contents while an incremental run writes
(an in-memory Gremlin Server restarted mid-run) fails the run before its
registry commit, and the next run stops before it writes (embedded stores,
AWS-free).

The run's check that the stores hold the registry's documents passes; the
graph is then emptied, as a restart would, and the run writes its delta into
the empty graph. Committing would record every document indexed over a graph
holding only the delta, and every later run would call them unchanged.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from tests.integration import test_embedded_e2e as e2e
from tests.integration import test_kill_at_write_points as kill
from unified_kg_rag.application.ingestion.incremental import IncrementalIndexer
from unified_kg_rag.domain.models import PipelineStageStatus

pytestmark = [pytest.mark.integration, pytest.mark.usefixtures("no_aws")]

no_aws = e2e.no_aws

# The kill test's first build and incremental run (an edit, a deletion, an
# addition), with one more unchanged document that shares no entity with
# them: the vector store keeps its entities whatever the run writes.
_KEPT = {"e.txt": "한빛물류 and 山田商事 trade goods 4."}
_FIRST = {**kill._FIRST, **_KEPT}
_SECOND = {**kill._SECOND, **_KEPT}


def _ingest(namespace: kill._Namespace, pipeline_id: str) -> Any:
    source = namespace.tmp / "corpus"
    return e2e._ingest(
        namespace.config, namespace.providers, source, namespace.tmp / pipeline_id
    )


@pytest.mark.timeout(600)
def test_a_graph_emptied_during_the_run_fails_before_the_commit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    namespace = kill._Namespace(tmp_path)
    namespace.run(_FIRST, "first")
    registry = e2e._registry(namespace.providers)
    entities = e2e._entity_names(namespace.providers)
    assert entities

    checked = IncrementalIndexer.check_graph_holds_registry

    def restarted(self: IncrementalIndexer, delta: Any) -> None:
        checked(self, delta)
        self.indexing_manager.graph_indexer.clear([self.suffix])

    monkeypatch.setattr(IncrementalIndexer, "check_graph_holds_registry", restarted)
    source = tmp_path / "corpus"
    for path in source.iterdir():
        path.unlink()
    for name, text in _SECOND.items():
        (source / name).write_text(text)
    context = _ingest(namespace, "under-test")
    assert context.status is PipelineStageStatus.FAILED
    assert "lost while this run wrote" in e2e._errors(context)
    # Nothing committed: the edited and the added document stay PENDING
    # (the write-ahead), the unchanged ones as they were.
    after = e2e._registry(namespace.providers)
    assert (after["c.txt"], after["e.txt"]) == (registry["c.txt"], registry["e.txt"])
    assert {after["a.txt"].value, after["d.txt"].value} == {"pending"}

    # The graph holds only the delta: the next run stops before it writes.
    monkeypatch.setattr(IncrementalIndexer, "check_graph_holds_registry", checked)
    context = _ingest(namespace, "next")
    assert context.status is PipelineStageStatus.FAILED
    assert "graph store does not hold" in e2e._errors(context)
    assert "indexing.reset" in e2e._errors(context)


def _write(namespace: kill._Namespace, corpus: dict[str, str]) -> None:
    source = namespace.tmp / "corpus"
    source.mkdir(parents=True, exist_ok=True)
    for path in source.iterdir():
        path.unlink()
    for name, text in corpus.items():
        (source / name).write_text(text)


# Every document but e.txt names a hub (Acme Inc), and the run adds one more
# that names it: the merged hub the run writes back cites them all again.
_HUB = {
    "a.txt": "Acme Inc and Depot trade cash 2.",
    "b.txt": "Acme Inc and Carrier trade goods 1.",
    "c.txt": "Acme Inc and Buyer trade parts 3.",
    "e.txt": "한빛물류 and Carrier trade goods 4.",
}
_HUB_ADDED = {**_HUB, "d.txt": "Acme Inc and Initech Corp trade goods 2."}


@pytest.mark.timeout(600)
def test_a_graph_emptied_before_a_hub_is_written_back_stops_the_next_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Restarted after the merge read the stored items, before the run wrote
    # them: the run writes the hub back citing a.txt-c.txt, so the graph cites
    # some of every suffix's probed units, but e.txt's entities are gone.
    # The run fails before its commit; the next run must stop too, not
    # commit over the remnant (every later run read it as unchanged).
    from unified_kg_rag.adapters.storage.sqlite_graph_indexer import (
        SQLiteGraphIndexer,
    )

    namespace = kill._Namespace(tmp_path)
    namespace.run(_HUB, "first")
    upsert = SQLiteGraphIndexer.upsert_entities
    armed = [True]

    def restarted(self: SQLiteGraphIndexer, *args: Any, **kwargs: Any) -> Any:
        if armed:
            armed.clear()
            self.clear(["default"])
        return upsert(self, *args, **kwargs)

    monkeypatch.setattr(SQLiteGraphIndexer, "upsert_entities", restarted)
    _write(namespace, _HUB_ADDED)
    context = _ingest(namespace, "under-test")
    assert not armed
    assert context.status is PipelineStageStatus.FAILED
    assert "lost while this run wrote" in e2e._errors(context)

    monkeypatch.setattr(SQLiteGraphIndexer, "upsert_entities", upsert)
    assert "한빛물류" not in e2e._entity_names(namespace.providers)
    context = _ingest(namespace, "next")
    assert context.status is PipelineStageStatus.FAILED
    assert "graph store does not hold" in e2e._errors(context)
    assert "indexing.reset" in e2e._errors(context)
    assert e2e._registry(namespace.providers)["d.txt"].value == "pending"


@pytest.mark.timeout(600)
def test_a_deferred_graph_write_does_not_stop_the_next_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The graph store fails the writes of e.txt's two entities (an outage,
    # under the user's indexing.max_failure_rate): e.txt is indexed and its
    # entities noted for the next commit (pending_writes), held by the vector
    # store and not by the graph. The stores lost nothing: the next run
    # completes and writes them.
    from unified_kg_rag.adapters.storage.sqlite_graph_indexer import (
        SQLiteGraphIndexer,
    )

    namespace = kill._Namespace(tmp_path)
    namespace.config.indexing.max_failure_rate = 0.9
    first = {
        "a.txt": "Acme Inc and Depot trade cash 2.",
        "b.txt": "Acme Inc and Carrier trade goods 1.",
    }
    namespace.run(first, "first")
    upsert = SQLiteGraphIndexer.upsert_entities
    refused = {"山田商事", "Buyer"}

    def failing(self: SQLiteGraphIndexer, entities: Any, *args: Any, **kw: Any) -> Any:
        failed = [e.id for e in entities if e.name in refused]
        kept = [e for e in entities if e.name not in refused]
        stats = upsert(self, kept, *args, **kw)
        stats.total_items = len(entities)
        if failed:
            stats.add_error("write failed (outage)", len(failed), ids=failed)
        return stats

    added = {
        **first,
        "e.txt": "山田商事 and Buyer trade parts 3.",
        "f.txt": "Initech Corp and Carrier trade goods 4.",
    }
    monkeypatch.setattr(SQLiteGraphIndexer, "upsert_entities", failing)
    _write(namespace, added)
    context = _ingest(namespace, "second")
    assert context.status is PipelineStageStatus.COMPLETED, e2e._errors(context)
    assert e2e._registry(namespace.providers)["e.txt"].value == "processed"
    assert not refused & e2e._entity_names(namespace.providers)

    monkeypatch.setattr(SQLiteGraphIndexer, "upsert_entities", upsert)
    _write(namespace, {**added, "a.txt": "Acme Inc and Depot trade cash 5."})
    context = _ingest(namespace, "third")
    assert context.status is PipelineStageStatus.COMPLETED, e2e._errors(context)
    assert refused <= e2e._entity_names(namespace.providers)


# Every document names the hub, so the hub the run writes back cites a unit of
# every probed document: only the ids the graph holds tell the loss apart.
_ALL_HUB = {name: text for name, text in _HUB.items() if name != "e.txt"}
_ALL_HUB_DELTAS = {
    "deleted": {name: text for name, text in _ALL_HUB.items() if name != "c.txt"},
    "changed": {**_ALL_HUB, "c.txt": "Acme Inc and Buyer trade parts 9."},
    "hub-only": {**_ALL_HUB, "d.txt": "Acme Inc trade goods 2."},
}


@pytest.mark.timeout(600)
@pytest.mark.parametrize("delta", sorted(_ALL_HUB_DELTAS))
def test_a_hub_citing_every_document_does_not_hide_a_graph_emptied_mid_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, delta: str
) -> None:
    # Restarted after the run read the stored items, before its first entity
    # write. The run writes the hub (Acme Inc) back citing a unit of every
    # probed document, whether it deletes, edits or adds one; the other
    # entities stay in the vector store only. Both the run's own check before
    # its commit and the next run's probe compare by entity id.
    from unified_kg_rag.adapters.storage.sqlite_graph_indexer import (
        SQLiteGraphIndexer,
    )

    namespace = kill._Namespace(tmp_path)
    namespace.run(_ALL_HUB, "first")
    registry = e2e._registry(namespace.providers)
    upsert = SQLiteGraphIndexer.upsert_entities
    armed = [True]

    def restarted(self: SQLiteGraphIndexer, *args: Any, **kwargs: Any) -> Any:
        if armed:
            armed.clear()
            self.clear(["default"])
        return upsert(self, *args, **kwargs)

    monkeypatch.setattr(SQLiteGraphIndexer, "upsert_entities", restarted)
    _write(namespace, _ALL_HUB_DELTAS[delta])
    context = _ingest(namespace, "under-test")
    assert not armed
    assert context.status is PipelineStageStatus.FAILED
    assert "lost while this run wrote" in e2e._errors(context)
    after = e2e._registry(namespace.providers)
    assert (after["a.txt"], after["b.txt"]) == (registry["a.txt"], registry["b.txt"])

    monkeypatch.setattr(SQLiteGraphIndexer, "upsert_entities", upsert)
    assert e2e._entity_names(namespace.providers) <= {"Acme Inc", "Buyer"}
    context = _ingest(namespace, "next")
    assert context.status is PipelineStageStatus.FAILED
    assert "graph store does not hold" in e2e._errors(context)
    assert "indexing.reset" in e2e._errors(context)


@pytest.mark.timeout(600)
def test_an_entity_the_graph_holds_citing_other_units_is_no_loss(
    tmp_path: Path,
) -> None:
    # The graph holds a probed entity under its id, but its vertex cites none
    # of the text units its vector copy cites (written with another lineage):
    # the probe finds it by id and the run completes. Read by the units alone
    # it would count as lost, and every incremental run would stop.
    from tests.fixtures.doc_status_records import all_records

    namespace = kill._Namespace(tmp_path)
    first = {
        "a.txt": "Acme Inc and Depot trade cash 2.",
        "b.txt": "Carrier and Buyer trade goods 1.",
    }
    namespace.run(first, "first")
    (a_record,) = [
        r
        for r in all_records(namespace.providers.build_doc_status())
        if r.file_path == "a.txt"
    ]
    graph = namespace.providers.build_graph_indexer()
    try:
        ids = {name: entity_id for entity_id, name in graph.read_entity_names()}
        (depot,) = graph.read_entities([ids["Depot"]])
        graph.upsert_entities(
            [depot.model_copy(update={"text_unit_ids": ["unit-of-another-lineage"]})]
        )
        citing = graph.find_ids_citing(list(a_record.text_unit_ids)) or {}
        assert ids["Depot"] not in citing and ids["Acme Inc"] in citing
    finally:
        graph.close()

    _write(namespace, {**first, "d.txt": "Initech Corp and Carrier trade goods 2."})
    context = _ingest(namespace, "second")
    assert context.status is PipelineStageStatus.COMPLETED, e2e._errors(context)
    assert e2e._registry(namespace.providers)["d.txt"].value == "processed"


class _Killed(BaseException):
    """The run died (no handler of the run catches it)."""


@pytest.mark.timeout(600)
def test_a_run_killed_before_its_community_writes_is_recovered(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Why the probes compare entities, not the communities they name: a run
    # writes the entities (naming their new communities) before the
    # community vertices, so one killed between the two leaves entities
    # naming communities the graph does not hold yet. Read as a loss, that
    # would refuse the run that recovers it.
    from unified_kg_rag.adapters.storage.sqlite_graph_indexer import (
        SQLiteGraphIndexer,
    )

    def dangling() -> set[str]:
        graph = namespace.providers.build_graph_indexer()
        try:
            ids = [entity_id for entity_id, _ in graph.read_entity_names()]
            named = {c for e in graph.read_entities(ids) for c in e.community_ids or []}
            return named - {c.id for c in graph.read_communities(sorted(named))}
        finally:
            graph.close()

    namespace = kill._Namespace(tmp_path)
    namespace.run(kill._FIRST, "first")
    assert not dangling()
    upsert = SQLiteGraphIndexer.upsert_communities
    armed = [True]

    def killed(self: SQLiteGraphIndexer, *args: Any, **kwargs: Any) -> Any:
        if armed:
            armed.clear()
            raise _Killed
        return upsert(self, *args, **kwargs)

    monkeypatch.setattr(SQLiteGraphIndexer, "upsert_communities", killed)
    with pytest.raises(_Killed):
        namespace.run(kill._SECOND, "under-test")
    assert dangling()

    monkeypatch.setattr(SQLiteGraphIndexer, "upsert_communities", upsert)
    namespace.run(kill._SECOND, "under-test")
    assert not dangling()
