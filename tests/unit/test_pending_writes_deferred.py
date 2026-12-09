# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""A commit's deferred refusals are noted beside its own failed writes.

``PendingWrites.defer`` takes out of a commit's results the noted items it
only wrote again and the store refused again, so the failure-rate gates rate
the commit's own writes. ``note`` puts them back: every failed item write is
noted until it is written or given up, the commit's own ones included, and
counted in ``pending_writes``. The deferral is the run's: a pipeline object
used for another run (the console's jobs, a library caller) carries none of
it. A lost namespace lease stops the run where the store calls that log and
go on catch everything else.
"""

from __future__ import annotations

from typing import Any

import pytest

from tests.fixtures.fakes.doc_status import FakeDocStatusStore
from tests.fixtures.fakes.stores import FakeGraphStore, FakeVectorStore
from unified_kg_rag.application.ingestion.incremental import IncrementalIndexer
from unified_kg_rag.application.storage.indexing_manager import IndexingManager
from unified_kg_rag.application.storage.pending_writes import _dump
from unified_kg_rag.application.storage.stored_items import PENDING_WRITES
from unified_kg_rag.domain.models import Config, Constants, Entity, TextUnit
from unified_kg_rag.ports.indexer import IndexingStats
from unified_kg_rag.shared import NamespaceLeaseError

pytestmark = pytest.mark.unit

_SUFFIX = "alpha"


def _in(item: Any) -> Any:
    return item.model_copy(update={"attributes": {Constants.INDEX.value: _SUFFIX}})


# Noted by an earlier run, refused once; the delta does not state it.
_NOTED = _in(Entity(id="e-noted", name="Depot", text_unit_ids=["u-noted"]))
# This run's own entity, whose write fails for an outage (not a refusal).
_FRESH = _in(Entity(id="e-fresh", name="Vendor", text_unit_ids=["u-fresh"]))


def _manager() -> tuple[IndexingManager, FakeVectorStore]:
    """A manager whose note holds ``_NOTED`` with one refusal counted."""
    config = Config()
    vector = FakeVectorStore(opensearch_config=config.indexing.opensearch)
    manager = IndexingManager(
        config=config, vector_indexer=vector, graph_indexer=FakeGraphStore(config)
    )
    vector.upsert_text_units(
        [
            _in(TextUnit(id=unit, text="t", document_ids=["d"]))
            for unit in ("u-noted", "u-fresh")
        ]
    )
    manager._write_note(
        PENDING_WRITES,
        _SUFFIX,
        {
            "entities": [_dump(_NOTED)],
            "refusals": [{"kind": "entities", "id": _NOTED.id, "count": 1}],
        },
    )
    return manager, vector


def _stored(vector: FakeVectorStore) -> dict[str, Any]:
    note = vector.read_extraction_records([PENDING_WRITES], suffix=_SUFFIX)
    return note.get(PENDING_WRITES) or {}


def _commit(manager: IndexingManager) -> tuple[dict[str, IndexingStats], list[Any]]:
    """Read and join the note with a delta of ``_FRESH``; the entity write
    then refuses the noted entity again and fails ``_FRESH`` for an outage.
    The results are deferred as ``index_delta`` defers them."""
    noted = manager.read_pending_writes([_SUFFIX])
    entities, *_ = manager.join_pending_writes(noted, [_FRESH], None, None, None, None)
    assert entities is not None
    stats = IndexingStats(total_items=2)
    stats.add_error("refused", 1, ids=[_NOTED.id])
    stats.rejected_ids.append(_NOTED.id)
    stats.add_error("timed out", 1, ids=[_FRESH.id])
    results = {"vector_entities": stats}
    manager._pending_writes.defer(results)
    # The gates see only the run's own failed write.
    assert stats.failed_ids == [_FRESH.id]
    return results, entities


def test_a_deferred_refusal_is_noted_beside_the_runs_own_failed_write() -> None:
    manager, vector = _manager()
    results, written = _commit(manager)

    covered = manager.note_pending_writes(results, written, run_units=["u-fresh"])

    note = _stored(vector)
    assert covered == {"vector_entities"}
    assert sorted(e["id"] for e in note["entities"]) == [_FRESH.id, _NOTED.id]
    # The noted one's refusal counts once more; the outage counts for none.
    assert note["refusals"] == [{"kind": "entities", "id": _NOTED.id, "count": 2}]
    assert manager.pending_writes == 2
    assert manager.writes_given_up == 0


def test_a_note_step_forgets_the_runs_deferral() -> None:
    manager, vector = _manager()
    results, written = _commit(manager)
    manager.note_pending_writes(results, written, run_units=["u-fresh"])
    assert manager._pending_writes.deferred() == {}

    # A later commit of the same object writes both entities: its note
    # step notes nothing, the earlier commit's deferred refusal included,
    # and leaves the note it did not read as it is.
    before = _stored(vector)
    manager.note_pending_writes({}, written, run_units=[])

    assert _stored(vector) == before
    assert manager.pending_writes == 2


def test_a_new_run_carries_no_deferral_or_joined_note_of_an_earlier_one() -> None:
    # A run joined the note and deferred the refusal, then failed before its
    # note step. The next run on the same manager starts from nothing.
    manager, _ = _manager()
    _commit(manager)
    pending = manager._pending_writes
    assert pending.joined(_SUFFIX)
    assert pending.deferred()

    manager.reset_run_state()

    assert not pending.joined(_SUFFIX)
    assert pending.deferred() == {}
    assert manager.note_pending_writes({}, [], run_units=[]) == set()
    assert manager.pending_writes == 0


def _lose_lease(*_: Any, **__: Any) -> Any:
    raise NamespaceLeaseError("lost the namespace lease")


def test_a_lost_lease_while_noting_stops_the_run() -> None:
    # Any other error writing the note is logged and the documents retried.
    manager, _ = _manager()
    results, written = _commit(manager)
    manager._pending_writes._write = _lose_lease  # type: ignore[method-assign]

    with pytest.raises(NamespaceLeaseError):
        manager.note_pending_writes(results, written, run_units=["u-fresh"])


def _refresh(*_: Any) -> Any:
    raise AssertionError("no report is refreshed past a lost lease")


@pytest.mark.parametrize(
    ("target", "call"),
    [
        (
            "read_stripped_summaries",
            lambda inc: inc._read_stripped_notes([_SUFFIX]),
        ),
        ("merge_outdated_note", lambda inc: inc._merge_outdated_notes()),
        (
            "read_build_record",
            lambda inc: inc._refresh_reports(_refresh, {}, {}),
        ),
    ],
)
def test_a_lost_lease_reading_a_note_or_the_build_record_stops_the_run(
    monkeypatch: pytest.MonkeyPatch, target: str, call: Any
) -> None:
    # Each read logs any other error and goes on (the note is kept for a
    # later run); a lost lease escapes instead of reaching a later write.
    manager, vector = _manager()
    owner = vector if target == "read_build_record" else manager
    monkeypatch.setattr(owner, target, _lose_lease)
    indexer = IncrementalIndexer(FakeDocStatusStore(), manager, suffix=_SUFFIX)

    with pytest.raises(NamespaceLeaseError):
        call(indexer)
