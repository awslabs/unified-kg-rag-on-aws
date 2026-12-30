# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""A run that lost its write lease stops writing (AWS-free).

The lease trusts itself only from when a renewal was sent, keeps a third of
its term in reserve, and is the fence every write path checks: the indexing
phases, the rebuild's sweep, a Neptune batch or drop and an OpenSearch bulk
request.
"""

from __future__ import annotations

import concurrent.futures
import contextvars
import multiprocessing
import os
import signal
import threading
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import pytest
from opensearchpy import RequestsHttpConnection
from opensearchpy.exceptions import ConnectionError as OpenSearchConnectionError

import unified_kg_rag.adapters.aws.opensearch as opensearch_mod
import unified_kg_rag.application.ingestion.namespace_lease as lease_mod
from tests.fixtures.bare_objects import bare_pipeline
from tests.fixtures.fakes.doc_status import FakeDocStatusStore
from tests.fixtures.fakes.stores import FakeGraphStore, FakeVectorStore
from tests.fixtures.held_timeouts import HANG_GUARD
from tests.fixtures.pool_tasks import slow_match, slow_minhash
from unified_kg_rag.adapters.aws.opensearch import OpenSearchClient
from unified_kg_rag.application.ingestion import pipeline_metrics
from unified_kg_rag.application.ingestion.incremental import (
    IncrementalIndexer,
    clear_registry_namespace,
)
from unified_kg_rag.application.ingestion.namespace_lease import NamespaceLease
from unified_kg_rag.application.ingestion.pipeline import DataIngestionPipeline
from unified_kg_rag.application.storage.indexing_manager import IndexingManager
from unified_kg_rag.domain.models import (
    Config,
    DocStatusRecord,
    Entity,
    PipelineStageStatus,
    TextUnit,
)
from unified_kg_rag.shared import NamespaceLeaseError, PipelineInterrupted
from unified_kg_rag.shared.write_fence import (
    check_write_fence,
    install_write_fence,
    remove_write_fence,
)

pytestmark = pytest.mark.unit


class _SlowStore(FakeDocStatusStore):
    """Lease renewals that follow ``plan``: a number takes the lease when
    sent (as DynamoDB does) and answers that many seconds later (or once
    ``answer`` is set); ``None`` sets ``hanging``, hangs until
    ``unreachable`` is set and then fails, taking nothing."""

    def __init__(self) -> None:
        super().__init__()
        self.plan: list[float | None] = []
        self.hanging = threading.Event()
        self.unreachable = threading.Event()
        self.answer = threading.Event()

    def try_acquire_lease(self, namespace: str, owner: str, seconds: float) -> bool:
        if not self.plan:
            return super().try_acquire_lease(namespace, owner, seconds)
        delay = self.plan[0]
        if delay is None:
            self.hanging.set()
            self.unreachable.wait(30)
            raise RuntimeError("registry unreachable")
        held = super().try_acquire_lease(namespace, owner, seconds)
        self.plan.pop(0)
        self.answer.wait(delay)
        return held


def test_the_run_stops_writing_while_it_still_holds_the_lease(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Old behaviour: the renewal time was taken when a slow renewal answered,
    # and check_write_fence passed until a full term after that, so it still passed
    # once the store had expired the lease and another run could take it.
    # The lease and the store read a clock the test moves; the heartbeat beats
    # every 10 ms of the wall clock.
    now = [1_000.0]
    monkeypatch.setattr(lease_mod, "time", SimpleNamespace(time=lambda: now[0]))
    monkeypatch.setattr(lease_mod, "_RENEWALS_PER_TERM", 6000)
    store = _SlowStore()
    store.clock = lambda: now[0]
    with NamespaceLease(store, "ns", 60) as lease:
        # The next renewal answers 25 s after it was sent (before the run's
        # own check would trip on the previous one); the registry is then gone.
        store.plan = [HANG_GUARD, None]
        while store.plan != [None]:
            time.sleep(0.01)
        expiry = store.leases["ns"][1]
        now[0] += 25
        store.answer.set()
        assert store.hanging.wait(HANG_GUARD)
        while now[0] < expiry + 60:
            try:
                check_write_fence()
            except NamespaceLeaseError:
                break
            now[0] += 1
        # Stopped while the store still holds the lease: no other run can
        # have taken it.
        assert now[0] < expiry
        assert not FakeDocStatusStore.try_acquire_lease(store, "ns", "intruder", 60)
        lease._stop.set()
        store.unreachable.set()


def test_ending_a_run_does_not_wait_for_a_hung_renewal(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Old behaviour: the run waited for the renewal in flight, as long as the
    # registry client retried it.
    monkeypatch.setattr(lease_mod, "_HEARTBEAT_JOIN_SECONDS", 0.1, raising=False)
    store = _SlowStore()
    lease = NamespaceLease(store, "ns", 0.6)
    with lease:
        store.plan = [30.0]
        while store.plan:
            time.sleep(0.01)  # the slow renewal was sent
        started = time.time()
    assert time.time() - started < 10
    # The renewal in flight took the lease again; once it answers, the
    # heartbeat releases it.
    store.answer.set()
    assert lease._thread is not None
    lease._thread.join(5)
    assert store.lease_holder("ns") is None


class _Fence:
    def __init__(self, allowed: int) -> None:
        self.allowed = allowed
        self.checks = 0

    def check(self) -> None:
        self.checks += 1
        if self.checks > self.allowed:
            raise NamespaceLeaseError("lost")


def _fenced(fence: _Fence):  # type: ignore[no-untyped-def]
    return install_write_fence(fence)


def test_a_lost_lease_stops_a_rebuild_before_its_sweep() -> None:
    # Old behaviour: the sweep ran without a check and dropped what the new
    # holder had written meanwhile.
    config = Config()
    graph = FakeGraphStore()
    vector = FakeVectorStore(opensearch_config=config.indexing.opensearch)
    manager = IndexingManager(config=config, vector_indexer=vector, graph_indexer=graph)
    manager.index_all_data(
        entities=[Entity(id="e-old", name="Old", type="ORG", text_unit_ids=["u0"])],
        text_units=[TextUnit(id="u0", text="old")],
    )
    sweeps: list[bool] = []
    end_rebuild = graph.end_rebuild

    def record(suffixes: Any, sweep: bool = True) -> None:
        sweeps.append(sweep)
        end_rebuild(suffixes, sweep=sweep)

    graph.end_rebuild = record  # type: ignore[method-assign]
    # Before phase 1 and phase 2 pass; before the sweep the lease is lost.
    token = _fenced(_Fence(allowed=2))
    try:
        with pytest.raises(NamespaceLeaseError):
            manager.index_all_data(
                entities=[
                    Entity(id="e-new", name="New", type="ORG", text_unit_ids=["u1"])
                ],
                text_units=[TextUnit(id="u1", text="new")],
            )
    finally:
        remove_write_fence(token)
    assert sweeps == [False]
    assert "e-old" in graph.ids("entities")


@pytest.mark.parametrize(("path", "allowed"), [("removal", 0), ("reset", 1)])
def test_a_lost_lease_deletes_no_registry_record(path: str, allowed: int) -> None:
    # The records are the new holder's by then: the run deletes those of the
    # documents it removed after its last store write, a reset (once its first
    # check passed) those it did not record.
    store = FakeDocStatusStore()
    store.put(DocStatusRecord(doc_id="ns#d1", content_hash="h1"))
    indexer = IncrementalIndexer(store, MagicMock())
    indexer._removed = (["ns#d1"], [], set())
    token = _fenced(_Fence(allowed=allowed))
    try:
        with pytest.raises(NamespaceLeaseError):
            if path == "removal":
                indexer._settle_removed()
            else:
                clear_registry_namespace(lambda: store, "ns")
    finally:
        remove_write_fence(token)
    assert store.get("ns#d1") is not None


def test_a_lost_lease_stops_the_next_neptune_batch(mocker) -> None:
    mocker.patch("unified_kg_rag.adapters.storage.neptune_indexer.NeptuneClient")
    from unified_kg_rag.adapters.storage.neptune_indexer import NeptuneIndexer

    indexer = NeptuneIndexer(config=Config())
    sent = mocker.patch("unified_kg_rag.adapters.storage.neptune_indexer.run_traversal")
    token = _fenced(_Fence(allowed=0))
    try:
        with pytest.raises(NamespaceLeaseError):
            indexer._execute_batch_traversal(
                [1, 2, 3], lambda g, batch: MagicMock(), "Indexing entities"
            )
    finally:
        remove_write_fence(token)
    sent.assert_not_called()


@pytest.mark.parametrize("phase", ["rebuild", "retain"])
def test_the_embedded_engine_swaps_no_alias_after_a_lost_lease(
    tmp_path: Path, phase: str
) -> None:
    # The indexer's own check before the swap, and the embedded engine's
    # check of every write transaction, keep a run that lost its lease from
    # swapping in its index.
    from tests.fixtures.fakes.embeddings import HashingEmbeddingFactory
    from unified_kg_rag.adapters.local.search_engine import SQLiteSearchEngine
    from unified_kg_rag.adapters.storage.opensearch_indexer import OpenSearchIndexer

    engine = SQLiteSearchEngine(tmp_path / "vectors.sqlite3")
    indexer = OpenSearchIndexer(
        Config(),
        embedding_factory=HashingEmbeddingFactory(dimensions=8),
        opensearch_client=engine,
    )
    indexer.index_text_units(
        [TextUnit(id="old", text="old text")], suffixes=["default"]
    )
    indexer.write_extraction_records({"k1": {"a": 1}}, suffix="default")
    prefix = (
        indexer.opensearch_config.text_units_index_prefix
        if phase == "rebuild"
        else indexer.opensearch_config.extraction_records_index_prefix
    )
    alias = indexer._get_name(prefix, "default")
    live = engine.get_indices_by_alias(alias)

    token = _fenced(_Fence(allowed=0))
    try:
        with pytest.raises(NamespaceLeaseError):
            if phase == "rebuild":
                indexer.index_text_units(
                    [TextUnit(id="new", text="new text")], suffixes=["default"]
                )
            else:
                indexer.retain_extraction_records([], suffix="default")
    finally:
        remove_write_fence(token)
    assert engine.get_indices_by_alias(alias) == live


@pytest.mark.parametrize("cleanup", ["reap", "drop"])
def test_a_lost_lease_is_not_swallowed_by_the_index_cleanup(
    mocker, cleanup: str
) -> None:
    # Both cleanups are best-effort, but a lost lease must stop the run there
    # rather than be logged as a failed delete.
    from unified_kg_rag.adapters.storage.opensearch_indexer import OpenSearchIndexer

    indexer = object.__new__(OpenSearchIndexer)
    indexer.opensearch_client = MagicMock()
    indexer.opensearch_client.get_aliases_by_index.return_value = {
        "a-20260101000000000": {}
    }
    indexer.opensearch_client.get_indices_by_alias.return_value = []
    indexer.opensearch_client.delete_indices.side_effect = NamespaceLeaseError("lost")
    with pytest.raises(NamespaceLeaseError):
        if cleanup == "reap":
            indexer._reap_stale_indices("a", "a-20260102000000000")
        else:
            indexer._drop_unswapped_index("a", "a-20260102000000000")


def _opensearch_client(mocker) -> OpenSearchClient:  # type: ignore[no-untyped-def]
    config = Config()
    config.aws.opensearch.endpoint = "localhost"
    config.aws.opensearch.port = 1
    config.aws.opensearch.use_iam = False
    config.aws.opensearch.use_ssl = False
    config.aws.opensearch.allow_anonymous = True
    mocker.patch.object(opensearch_mod.OpenSearch, "ping", return_value=True)
    mocker.patch.object(opensearch_mod.OpenSearch, "info", return_value={})
    return OpenSearchClient(config)


def test_a_lost_lease_stops_the_opensearch_transport_retries(mocker) -> None:
    # Old behaviour: the fence was checked once per bulk request, and the
    # transport then made up to 6 attempts of 180 s each without checking.
    client = _opensearch_client(mocker)
    sent: list[str] = []

    def unreachable(self, method, url, *args, **kwargs):  # type: ignore[no-untyped-def]
        sent.append(method)
        raise OpenSearchConnectionError("N/A", "unreachable", Exception())

    mocker.patch.object(RequestsHttpConnection, "perform_request", unreachable)
    token = _fenced(_Fence(allowed=2))
    try:
        with pytest.raises(NamespaceLeaseError):
            client.bulk_index("idx", [{"id": str(i)} for i in range(5)])
        # Reads do not check it.
        with pytest.raises(Exception, match="unreachable"):
            client.get_indices_by_alias("alias")
    finally:
        remove_write_fence(token)
    assert sent[:2] == ["POST", "POST"]
    assert sent.count("POST") == 2


def test_a_lost_lease_stops_a_full_build_before_its_alias_swap(tmp_path: Path) -> None:
    # Old behaviour: the indexer recorded the lost lease as failed items,
    # swapped the alias onto the partial index and deleted the complete one.
    from tests.fixtures.fakes.embeddings import HashingEmbeddingFactory
    from unified_kg_rag.adapters.local.search_engine import SQLiteSearchEngine
    from unified_kg_rag.adapters.storage.opensearch_indexer import OpenSearchIndexer
    from unified_kg_rag.shared.write_fence import check_write_fence

    class _FencedEngine(SQLiteSearchEngine):
        def bulk_index(self, *args: Any, **kwargs: Any) -> Any:
            check_write_fence()  # as the OpenSearch client's requests do
            return super().bulk_index(*args, **kwargs)

    engine = _FencedEngine(tmp_path / "vectors.sqlite3")
    indexer = OpenSearchIndexer(
        Config(),
        embedding_factory=HashingEmbeddingFactory(dimensions=8),
        opensearch_client=engine,
    )
    count = indexer._write_slice_size * 2
    indexer.index_text_units(
        [TextUnit(id=f"old{i}", text=f"old text {i}") for i in range(count)],
        suffixes=["default"],
    )
    alias = indexer._get_name(
        indexer.opensearch_config.text_units_index_prefix, "default"
    )
    live = engine.get_indices_by_alias(alias)
    indexer.write_extraction_records({"k1": {"a": 1}}, suffix="default")
    records = indexer._get_name(
        indexer.opensearch_config.extraction_records_index_prefix, "default"
    )
    live_records = engine.get_indices_by_alias(records)

    token = _fenced(_Fence(allowed=1))  # lost after the first slice
    try:
        with pytest.raises(NamespaceLeaseError):
            indexer.index_text_units(
                [TextUnit(id=f"new{i}", text=f"new text {i}") for i in range(count)],
                suffixes=["default"],
            )
    finally:
        remove_write_fence(token)
    token = _fenced(_Fence(allowed=0))
    try:
        with pytest.raises(NamespaceLeaseError):
            indexer.retain_extraction_records(["k1"], suffix="default")
        with pytest.raises(NamespaceLeaseError):
            indexer.upsert_text_units([TextUnit(id="u", text="text")])
        with pytest.raises(NamespaceLeaseError):
            indexer.write_extraction_records({"k2": {"a": 2}}, suffix="default")
    finally:
        remove_write_fence(token)

    assert engine.get_indices_by_alias(alias) == live
    hits = engine.search(index=alias, body={"query": {"match_all": {}}, "size": 1})
    assert hits["hits"]["total"]["value"] == count
    assert engine.get_indices_by_alias(records) == live_records


def test_a_lost_lease_stops_the_neptune_retries(mocker) -> None:
    # Old behaviour: the fence was checked once before a write, which was
    # then retried (retry.graph_store.max_attempts, up to 180 s each) without a check,
    # and a batch's failure fell back to writing its items one by one.
    mocker.patch("unified_kg_rag.adapters.storage.neptune_indexer.NeptuneClient")
    from unified_kg_rag.adapters.storage import neptune_indexer as neptune_mod

    config = Config()
    config.retry.graph_store.base_delay_seconds = 0
    indexer = neptune_mod.NeptuneIndexer(config=config)
    sent: list[int] = []

    def timed_out(*args: Any, **kwargs: Any) -> Any:
        sent.append(1)
        raise TimeoutError("Neptune did not answer")

    mocker.patch.object(neptune_mod, "run_traversal", side_effect=timed_out)
    # The first attempt's check passes; the lease is lost before the retry.
    token = _fenced(_Fence(allowed=1))
    try:
        with pytest.raises(NamespaceLeaseError):
            indexer._execute_batch_traversal(
                [1, 2, 3], lambda g, batch: MagicMock(), "Indexing entities"
            )
    finally:
        remove_write_fence(token)
    assert len(sent) == 1


def _stopping_pipeline() -> DataIngestionPipeline:
    pipe = bare_pipeline()
    pipe._stop_signal = None
    pipe._checkpointing = False
    return pipe


def test_a_stop_ends_the_indexing_phase_at_the_next_write() -> None:
    # Old behaviour: the main thread's PipelineInterrupted waited in the
    # pool's exit for every task of the phase to finish (> the task's 120 s
    # stop timeout on a real phase), and the tasks kept writing.
    from unified_kg_rag.application.ingestion.pipeline import _StopFence
    from unified_kg_rag.application.storage.indexing_manager import IndexingTask
    from unified_kg_rag.ports import IndexingStats
    from unified_kg_rag.shared.write_fence import check_write_fence

    config = Config()
    manager = IndexingManager(
        config=config,
        vector_indexer=FakeVectorStore(opensearch_config=config.indexing.opensearch),
        graph_indexer=FakeGraphStore(),
    )
    written: list[int] = []
    # The stop arrives while each of the three tasks sends its first request,
    # which the store answers once the phase has ended.
    main_thread = threading.main_thread().ident
    assert main_thread is not None
    sending = threading.Barrier(
        3, action=lambda: signal.pthread_kill(main_thread, signal.SIGALRM)
    )
    phase_ended = threading.Event()
    task_ended = threading.Semaphore(0)

    def write(items: list[int]) -> IndexingStats:
        try:
            for item in items:
                check_write_fence()  # each store request checks the fence
                if item == 0:
                    sending.wait(HANG_GUARD)
                    phase_ended.wait(HANG_GUARD)
                written.append(item)
        finally:
            task_ended.release()
        return IndexingStats(total_items=len(items), successful_items=len(items))

    pipe = _stopping_pipeline()
    previous = signal.signal(
        signal.SIGALRM, lambda signum, _: pipe.request_stop(signal.SIGTERM)
    )
    token = install_write_fence(_StopFence(pipe))
    tasks = [IndexingTask(write, [list(range(20))], f"t{i}") for i in range(3)]
    try:
        with pytest.raises(PipelineInterrupted):
            manager._run_indexing_phase(tasks)
        assert written == []  # it waited for no task
    finally:
        phase_ended.set()
        signal.signal(signal.SIGALRM, previous)
        remove_write_fence(token)
    for _ in tasks:
        assert task_ended.acquire(timeout=HANG_GUARD)
    # Each task finished the request it was sending and sent no other.
    assert written == [0, 0, 0]


def test_the_stop_fence_lets_the_main_thread_unwind() -> None:
    from unified_kg_rag.application.ingestion.pipeline import _StopFence

    pipe = _stopping_pipeline()
    pipe._stop_signal = signal.SIGTERM
    fence = _StopFence(pipe)
    fence.check()  # the main thread closes the attempts, uploads the checkpoint
    errors: list[BaseException] = []

    def worker() -> None:
        try:
            fence.check()
        except BaseException as e:  # noqa: BLE001 - collected
            errors.append(e)

    thread = threading.Thread(target=worker)
    thread.start()
    thread.join()
    assert [type(e) for e in errors] == [PipelineInterrupted]


def test_a_budget_stop_ends_another_thread_with_the_budget_s_error() -> None:
    # A call refused at the run's budget stops every thread at its next
    # write fence with a RunBudgetExhausted of that budget (the CLI's
    # limit_exceeded, a resume), each thread raising its own.
    from unified_kg_rag.application.ingestion.pipeline import _StopFence
    from unified_kg_rag.shared.exceptions import RunBudgetExhausted

    pipe = _stopping_pipeline()
    fence = _StopFence(pipe)
    refused = pipe._stop_for_budget(
        "the run reached processing.max_run_model_calls 3",
        "processing.max_run_model_calls",
        3,
    )
    fence.check()  # the run's own thread unwinds
    errors: list[BaseException] = []

    def worker() -> None:
        try:
            fence.check()
        except BaseException as e:  # noqa: BLE001 - collected
            errors.append(e)

    threads = [threading.Thread(target=worker) for _ in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert [type(e) for e in errors] == [RunBudgetExhausted] * 2
    first, second = errors
    assert first is not second and refused not in errors
    for error in errors:
        assert isinstance(error, RunBudgetExhausted)
        assert (error.limit, error.value) == ("processing.max_run_model_calls", 3)
        assert str(error) == str(refused)


def test_a_stopped_run_uploads_its_checkpoint_before_releasing_the_lease(
    tmp_path: Path, mocker
) -> None:
    # Old behaviour: the lease was released first, so the next run could
    # start from the checkpoint the stopping run had not uploaded yet.
    store = FakeDocStatusStore()
    pipe = bare_pipeline()
    pipe.config = Config()
    pipe._doc_status = store
    pipe.source_directory = tmp_path
    pipe.pipeline_config = SimpleNamespace(
        s3_sync_enabled=True,
        pipeline_id=None,
        resume_from_stage=None,
        force_rebuild=False,
    )
    pipe.cache_manager = mocker.MagicMock()
    pipe.cache_manager.get_pipeline_cache_dir.return_value = tmp_path
    pipe.s3_cache_manager = mocker.MagicMock()
    pipe.state_manager = mocker.MagicMock()
    pipe.state_manager.pipeline_exists.return_value = False
    pipe._prepare_new_run = mocker.MagicMock(
        return_value=(SimpleNamespace(incremental_delta=None), None)
    )
    for name in (
        "_set_corpus_fingerprint",
        "_rebuild_for_added_artifacts",
        "_validate_retired_scopes",
        "_rebuild_for_added_artifacts",
    ):
        mocker.patch.object(pipe, name)
    mocker.patch.object(pipe, "_use_source_directory")
    held_during_upload: list[bool] = []
    pipe.s3_cache_manager.sync_pipeline_to_s3.side_effect = (
        lambda *_: held_during_upload.append(bool(store.leases))
    )

    def execute(context, start):  # type: ignore[no-untyped-def]
        pipe.request_stop(signal.SIGTERM)

    mocker.patch.object(pipe, "_execute_pipeline", side_effect=execute)
    with pytest.raises(PipelineInterrupted):
        pipe.run(tmp_path, pipeline_id="pid")
    assert held_during_upload == [True]
    # A stop gives the lease up as expired (its requests may be in flight),
    # so the next run waits for them; it is no longer held.
    ((owner, expires_at),) = store.leases.values()
    assert expires_at <= time.time()


def test_a_lost_lease_stops_the_deletion_of_retired_ids() -> None:
    # The re-keyed items' old ids, merged-away edges and folded delta ids are
    # deleted after the commit's writes: a run that lost its lease meanwhile
    # must not delete what the new holder wrote under them.
    config = Config()
    graph = FakeGraphStore()
    vector = FakeVectorStore(opensearch_config=config.indexing.opensearch)
    manager = IndexingManager(config=config, vector_indexer=vector, graph_indexer=graph)
    graph.upsert_entities([Entity(id="e-old", name="Old")])
    manager._merge._retire("default", {"e-old": "e-new"})
    token = _fenced(_Fence(allowed=0))
    try:
        with pytest.raises(NamespaceLeaseError):
            manager.delete_retired_ids()
    finally:
        remove_write_fence(token)
    assert graph.ids("entities") == {"e-old"}


@pytest.mark.usefixtures("skip_vertex_id_check")
def test_a_lost_lease_stops_the_next_neptune_edge_write(mocker) -> None:
    # The relationship writes (endpoint check, drop, per-edge add) and the
    # drop by id do not go through the batch path.
    from unified_kg_rag.domain.models import Relationship

    mocker.patch("unified_kg_rag.adapters.storage.neptune_indexer.NeptuneClient")
    from unified_kg_rag.adapters.storage.neptune_indexer import NeptuneIndexer

    indexer = NeptuneIndexer(config=Config())
    sent = mocker.patch("unified_kg_rag.adapters.storage.neptune_indexer.run_traversal")
    token = _fenced(_Fence(allowed=0))
    try:
        with pytest.raises(NamespaceLeaseError):
            indexer.upsert_relationships(
                [Relationship(id="r", source_id="a", target_id="b")]
            )
        with pytest.raises(NamespaceLeaseError):
            indexer.delete_by_id(["a"], suffix="default")
    finally:
        remove_write_fence(token)
    sent.assert_not_called()


@pytest.mark.parametrize("s3", [False, True])
def test_a_lost_lease_stops_the_run_at_the_next_stage(mocker, s3: bool) -> None:
    # Old behaviour: a run that lost its lease in a stage that does not
    # write (extraction) only noticed at the next store write: it started
    # the next stage and uploaded its checkpoint in between.
    pipe = _stopping_pipeline()
    pipe.stages = [SimpleNamespace(name="chunking"), SimpleNamespace(name="indexing")]
    pipe.s3_cache_manager = mocker.MagicMock() if s3 else None
    pipe.cache_manager = mocker.MagicMock()
    pipe.llm_response_cache = None
    executed: list[str] = []
    mocker.patch.object(
        pipe,
        "_execute_stage",
        side_effect=lambda stage, context: executed.append(stage.name)
        or SimpleNamespace(status=None),
    )
    mocker.patch.object(pipeline_metrics, "emit_stage_metrics")
    mocker.patch.object(pipe, "_check_index_creation")
    mocker.patch.object(pipe, "_should_stop_pipeline", return_value=False)
    mocker.patch.object(pipe, "_start_index", return_value=0)
    upload = mocker.patch.object(
        pipe, "_sync_cache_with_s3", wraps=pipe._sync_cache_with_s3
    )
    context = SimpleNamespace(stage_results=[], pipeline_id="pid")
    token = _fenced(_Fence(allowed=1))  # lost while the first stage runs
    try:
        with pytest.raises(NamespaceLeaseError):
            pipe._execute_pipeline_stages(context, None)  # type: ignore[arg-type]
    finally:
        remove_write_fence(token)
    assert executed == ["chunking"]
    if s3:
        pipe.s3_cache_manager.sync_pipeline_to_s3.assert_not_called()
    assert upload.call_count == int(s3)


def test_a_run_that_lost_its_lease_uploads_no_checkpoint_on_stop(mocker) -> None:
    pipe = _stopping_pipeline()
    pipe._checkpoint_id = "pid"
    upload = mocker.patch.object(pipe, "_upload_checkpoint")
    token = _fenced(_Fence(allowed=0))
    try:
        pipe._checkpoint_on_stop()
    finally:
        remove_write_fence(token)
    upload.assert_not_called()


def test_a_lease_under_three_times_the_longest_request_warns(
    caplog: pytest.LogCaptureFixture,
) -> None:
    pipe = _stopping_pipeline()
    pipe.config = Config()
    pipe._doc_status = FakeDocStatusStore()
    with caplog.at_level("WARNING"):
        pipe._namespace_lease()
    assert "lease_seconds" not in caplog.text  # the default is long enough
    pipe.config.indexing.lease_seconds = 300
    with caplog.at_level("WARNING"):
        pipe._namespace_lease()
    assert "under three times the longest store write request" in caplog.text


def test_a_released_lease_fails_the_writes_of_orphaned_workers() -> None:
    # Old behaviour: the fence of the released lease kept passing in the
    # worker threads a failed block left running (their context still holds
    # it), for up to two thirds of a term after another run took the lease.
    from unified_kg_rag.shared.write_fence import check_write_fence

    store = FakeDocStatusStore()
    with NamespaceLease(store, "ns", 60):
        worker_context = contextvars.copy_context()
    assert FakeDocStatusStore.try_acquire_lease(store, "ns", "next-run", 60)
    with pytest.raises(NamespaceLeaseError, match="released"):
        worker_context.run(check_write_fence)


def _leased_pipeline(
    tmp_path: Path, mocker, store: FakeDocStatusStore
) -> DataIngestionPipeline:
    """A pipeline whose ``run`` takes ``store``'s lease and calls a mocked
    ``_execute_pipeline`` (patch it), with no S3 and no incremental delta."""
    pipe = bare_pipeline()
    pipe.config = Config()
    pipe._doc_status = store
    pipe.source_directory = tmp_path
    pipe.pipeline_config = SimpleNamespace(
        s3_sync_enabled=False,
        pipeline_id=None,
        resume_from_stage=None,
        force_rebuild=False,
    )
    pipe.llm_response_cache = None
    pipe.state_manager = mocker.MagicMock()
    pipe.state_manager.pipeline_exists.return_value = False
    pipe._prepare_new_run = mocker.MagicMock(
        return_value=(
            SimpleNamespace(
                incremental_delta=None,
                status=PipelineStageStatus.COMPLETED,
                pipeline_id="pid",
                stage_results=[],
            ),
            None,
        )
    )
    for name in (
        "_set_corpus_fingerprint",
        "_rebuild_for_added_artifacts",
        "_validate_retired_scopes",
        "_use_source_directory",
    ):
        mocker.patch.object(pipe, name)
    return pipe


def test_ctrl_c_stops_the_workers_writes_before_the_lease_is_released(
    tmp_path: Path, mocker
) -> None:
    # Old behaviour: a KeyboardInterrupt did not set the stop fence, so the
    # worker a phase left running kept writing until (and, before the
    # lease's release marked it lost, after) the lease was released.
    from unified_kg_rag.shared.utils.concurrency import ContextThreadPoolExecutor
    from unified_kg_rag.shared.write_fence import check_write_fence

    store = FakeDocStatusStore()
    pipe = _leased_pipeline(tmp_path, mocker, store)
    stopped = threading.Event()
    writes_after_stop: list[int] = []

    def worker() -> None:
        for _ in range(150):
            check_write_fence()
            if stopped.is_set():
                writes_after_stop.append(1)
            time.sleep(0.02)

    worker_future: list[Any] = []

    def execute(context, start):  # type: ignore[no-untyped-def]
        with ContextThreadPoolExecutor(max_workers=1) as pool:
            worker_future.append(pool.submit(worker))
            time.sleep(0.1)
            raise KeyboardInterrupt

    mocker.patch.object(pipe, "_execute_pipeline", side_effect=execute)
    # The run unwinds (closes its attempts, uploads its checkpoint) while
    # the worker still runs: the stop fence alone must end its writes.
    mocker.patch.object(
        pipe,
        "_checkpoint_on_stop",
        side_effect=lambda: concurrent.futures.wait(worker_future, timeout=2),
    )
    release = store.release_lease

    def released(namespace: str, owner: str) -> None:
        stopped.set()
        release(namespace, owner)

    mocker.patch.object(store, "release_lease", side_effect=released)
    with pytest.raises(KeyboardInterrupt):
        pipe.run(tmp_path, pipeline_id="pid")
    error = worker_future[0].exception(timeout=5)
    assert type(error) is PipelineInterrupted
    assert writes_after_stop == []


def test_the_stop_fence_exempts_the_thread_that_runs_the_pipeline() -> None:
    # Old behaviour: it exempted the main thread, so a pipeline run from
    # another thread failed its own unwinding writes (closing the attempts)
    # while the main thread's writes passed.
    from unified_kg_rag.application.ingestion.pipeline import _StopFence

    pipe = _stopping_pipeline()
    pipe._stop_signal = signal.SIGTERM
    outcome: list[Any] = []

    def run() -> None:  # a pipeline run in a worker thread
        fence = _StopFence(pipe)
        fence.check()  # its own unwinding writes pass
        outcome.append(fence)

    thread = threading.Thread(target=run)
    thread.start()
    thread.join()
    assert len(outcome) == 1
    with pytest.raises(PipelineInterrupted):
        outcome[0].check()  # any other thread's, the main thread's included


def test_a_stop_does_not_wait_for_the_model_calls_in_flight() -> None:
    # Old behaviour: the batch's finally waited for the running calls, so a
    # SIGTERM waited for the slowest model call in flight (up to the call
    # timeout, past the task's stop timeout).
    from unified_kg_rag.adapters.llm.langchain import BatchProcessor

    answer = threading.Event()

    def call(_: dict[str, Any]) -> str:
        answer.wait(30)
        return "ok"

    def stop(signum: int, _: Any) -> None:
        raise PipelineInterrupted(signum)

    previous = signal.signal(signal.SIGALRM, stop)
    started = time.time()
    try:
        signal.setitimer(signal.ITIMER_REAL, 0.3)
        with pytest.raises(PipelineInterrupted):
            BatchProcessor(max_concurrency=2).execute_with_fallback(
                list(range(4)),
                lambda xs: [{"x": x} for x in xs],
                call,
                "extraction",
                show_progress=False,
            )
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)
        answer.set()
    assert time.time() - started < 10


class _RecordingProcessPool(ProcessPoolExecutor):
    """A real process pool that records the futures it hands out, and keeps
    no reference to itself: the code under test holds its pool in a local,
    which is collected once the block raised.

    Its workers start from a fork server, not by forking the test process:
    that process runs threads (the watcher below, pytest-xdist's), and a
    child forked while one of them held a lock can hang on it forever."""

    futures: list[concurrent.futures.Future[Any]] = []

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        kwargs.setdefault("mp_context", multiprocessing.get_context("forkserver"))
        super().__init__(*args, **kwargs)

    def submit(self, fn: Any, /, *args: Any, **kwargs: Any) -> Any:
        future = super().submit(fn, *args, **kwargs)
        self.futures.append(future)
        return future


def _stopped_once_running(block: Any, total: int) -> None:
    """Run ``block`` and stop it (SIGTERM's ``PipelineInterrupted``) once its
    pool has all ``total`` tasks and finished one: on a loaded host the pool's
    processes may take longer to start than any fixed delay."""

    def stop(signum: int, _: Any) -> None:
        raise PipelineInterrupted(signum)

    def running() -> bool:
        futures = _RecordingProcessPool.futures
        return len(futures) >= total and any(f.done() for f in futures)

    ended = threading.Event()

    def watch() -> None:
        deadline = time.time() + 60
        while not ended.is_set() and time.time() < deadline:
            if running():
                os.kill(os.getpid(), signal.SIGALRM)
                return
            time.sleep(0.01)

    _RecordingProcessPool.futures = []
    previous = signal.signal(signal.SIGALRM, stop)
    watcher = threading.Thread(target=watch, daemon=True)
    try:
        watcher.start()
        with pytest.raises(PipelineInterrupted):
            block()
    finally:
        ended.set()
        watcher.join()
        signal.signal(signal.SIGALRM, previous)


def _recording_pool(
    max_workers: int | None, *, preload: Any = (), **kwargs: Any
) -> _RecordingProcessPool:
    """``process_pool`` with a :class:`_RecordingProcessPool` (its own fork
    server context, so ``preload`` is not needed)."""
    return _RecordingProcessPool(max_workers=max_workers, **kwargs)


def _assert_queued_tasks_cancelled(workers: int) -> None:
    import gc

    futures, _RecordingProcessPool.futures = _RecordingProcessPool.futures, []
    gc.collect()  # the pool is gone; its manager thread reads it weakly
    ran = sum(f.done() and not f.cancelled() for f in futures)
    # Only the running tasks and the few the pool already handed to its
    # workers' queue are not cancellable (the old code cancelled none: it
    # relied on the manager thread reading the collected pool's flag).
    expected = len(futures) - ran - 2 * workers - 1
    # Polled until then, not timed: the cancellation runs in the pool's
    # manager thread.
    deadline = time.time() + 30
    while time.time() < deadline and sum(f.cancelled() for f in futures) < expected:
        time.sleep(0.05)
    assert sum(f.cancelled() for f in futures) >= max(expected, 1)
    # The running ones end on their own; none is left pending.
    concurrent.futures.wait(futures, timeout=60)
    assert all(f.done() for f in futures)


def test_a_stop_cancels_the_queued_tasks_of_the_resolver_process_pool(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Old behaviour: the pool's own with-block exit (shutdown(wait=True))
    # reset the cancellation, so none of the queued names was cancelled and
    # they all ran before the interpreter could exit.
    from unified_kg_rag.domain.ingestion import graph_resolver

    monkeypatch.setattr(graph_resolver, "find_all_matches_for_entity_task", slow_match)
    monkeypatch.setattr(graph_resolver, "process_pool", _recording_pool)
    resolver = graph_resolver.EntityResolver(Config(), 2, True)

    def resolve() -> None:
        # The matcher goes to each worker pickled; the stand-in task ignores it.
        for _ in resolver._match_in_pool(None, [f"n{i}" for i in range(40)]):  # type: ignore[arg-type]
            pass

    _stopped_once_running(resolve, total=40)
    _assert_queued_tasks_cancelled(workers=2)


def test_a_stop_cancels_the_queued_tasks_of_the_dedup_process_pool(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from unified_kg_rag.adapters.ingestion import loader as loader_mod
    from unified_kg_rag.domain.models import Document

    monkeypatch.setattr(loader_mod, "compute_minhash", slow_minhash)
    monkeypatch.setattr(loader_mod, "process_pool", _recording_pool)
    loader = loader_mod.DirectoryLoader(tmp_path)
    loader.max_workers = 2
    docs = [
        Document(
            page_content=f"text {i}",
            document_id=f"d{i}",
            file_name=f"d{i}.txt",
            file_path=str(tmp_path / f"d{i}.txt"),
        )
        for i in range(40)
    ]

    _stopped_once_running(lambda: loader._compute_minhashes(docs), total=40)
    _assert_queued_tasks_cancelled(workers=2)


def test_a_lost_lease_stops_delete_indices_at_once(mocker) -> None:
    # Old behaviour: each batch's NamespaceLeaseError was collected, the
    # later batches were still sent, and an AWSServiceError raised at the end.
    client = object.__new__(OpenSearchClient)
    client._closed, client._bound_loop = False, None
    batch = mocker.patch.object(
        client, "_delete_index_batch", side_effect=NamespaceLeaseError("lost")
    )
    with pytest.raises(NamespaceLeaseError):
        client.delete_indices([f"idx-{i}" for i in range(50)])
    assert batch.call_count == 1


@pytest.mark.parametrize("phase", ["retain", "collect"])
def test_a_lost_lease_is_not_swallowed_by_the_record_cleanup(
    mocker, phase: str
) -> None:
    # Old behaviour: the best-effort cleanup of extraction records logged the
    # lost lease as a warning and the run went on to its next write.
    config = Config()
    vector = FakeVectorStore(opensearch_config=config.indexing.opensearch)
    manager = IndexingManager(
        config=config, vector_indexer=vector, graph_indexer=FakeGraphStore()
    )
    lost = NamespaceLeaseError("lost")
    if phase == "retain":
        mocker.patch.object(vector, "retain_extraction_records", side_effect=lost)
        call = lambda: manager._retain_extraction_records(  # noqa: E731
            "default", [], [], ()
        )
    else:
        manager._removed_record_keys["default"] = {"k"}
        mocker.patch.object(vector, "find_documents", side_effect=lost)
        call = manager.collect_extraction_records
    with pytest.raises(NamespaceLeaseError):
        call()


def test_the_lease_warning_uses_the_stores_request_timeouts(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    from unified_kg_rag.shared import write_fence

    monkeypatch.setattr(write_fence, "INGESTION_REQUEST_TIMEOUT_SECONDS", 300.0)
    pipe = _stopping_pipeline()
    pipe.config = Config()
    pipe._doc_status = FakeDocStatusStore()
    with caplog.at_level("WARNING"):
        pipe._namespace_lease()  # 600 s < 3 x 300 s
    assert "longest store write request (300s)" in caplog.text


def test_a_worker_checks_both_the_stop_and_the_lease_fence(
    tmp_path: Path, mocker
) -> None:
    # A run stacks its stop fence and its lease fence; a worker thread must
    # be stopped by either, the lease (innermost) first.
    from unified_kg_rag.shared import write_fence
    from unified_kg_rag.shared.utils.concurrency import ContextThreadPoolExecutor
    from unified_kg_rag.shared.write_fence import check_write_fence

    store = FakeDocStatusStore()
    pipe = _leased_pipeline(tmp_path, mocker, store)
    seen: list[Any] = []

    def check() -> Any:
        try:
            check_write_fence()
        except (NamespaceLeaseError, PipelineInterrupted) as e:
            return type(e)
        return None

    def execute(context, start):  # type: ignore[no-untyped-def]
        lease = write_fence._FENCES.get()[-1]
        assert isinstance(lease, NamespaceLease)
        with ContextThreadPoolExecutor(max_workers=1) as pool:
            seen.append(pool.submit(check).result())
            pipe._stop_signal = signal.SIGTERM
            seen.append(pool.submit(check).result())
            pipe._stop_signal = None
            lease._lose("taken in the test")
            seen.append(pool.submit(check).result())
            pipe._stop_signal = signal.SIGTERM
            seen.append(pool.submit(check).result())
            pipe._stop_signal = None

    mocker.patch.object(pipe, "_execute_pipeline", side_effect=execute)
    pipe.run(tmp_path, pipeline_id="pid")
    assert seen == [
        None,
        PipelineInterrupted,
        NamespaceLeaseError,
        NamespaceLeaseError,
    ]


def test_a_stopped_pool_block_does_not_wait_for_its_running_tasks() -> None:
    from unified_kg_rag.shared.utils.concurrency import ContextThreadPoolExecutor

    release = threading.Event()
    started = threading.Event()

    def task() -> None:
        started.set()
        release.wait(10)

    try:
        with pytest.raises(PipelineInterrupted):
            with ContextThreadPoolExecutor(max_workers=1) as pool:
                future = pool.submit(task)
                started.wait(5)
                raise PipelineInterrupted(signal.SIGTERM)
        assert not future.done()  # waited for, it would have ended
    finally:
        release.set()


def test_a_failed_pool_block_waits_for_its_running_tasks() -> None:
    # Old behaviour: an error did not wait either, so in library use a write
    # a running task had already sent could land after the error reached
    # the caller, and after the writes of the caller's next run.
    from unified_kg_rag.shared.utils.concurrency import ContextThreadPoolExecutor

    started = threading.Event()
    landed: list[float] = []

    def task() -> None:
        started.set()
        time.sleep(0.5)
        landed.append(time.time())

    with pytest.raises(RuntimeError):
        with ContextThreadPoolExecutor(max_workers=1) as pool:
            pool.submit(task)
            queued = pool.submit(task)
            started.wait(5)
            raise RuntimeError("phase failed")
    returned = time.time()
    assert len(landed) == 1 and landed[0] <= returned
    assert queued.cancelled()


def test_a_stopped_runs_checkpoint_upload_does_not_wait_for_the_takeover(
    mocker, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A stop during the takeover wait still uploads the finished stages'
    # checkpoint: a checkpoint is no store write, and the wait would end in
    # the stop's own interrupt, losing it.
    monkeypatch.setattr(lease_mod, "longest_write_request_seconds", lambda: 30.0)
    store = FakeDocStatusStore()
    store.leases["ns"] = ("dead-run", time.time() - 1)
    pipe = _stopping_pipeline()
    pipe._checkpoint_id = "pid"
    pipe.s3_cache_manager = mocker.MagicMock()
    pipe.cache_manager = mocker.MagicMock()
    pipe.llm_response_cache = None
    with NamespaceLease(store, "ns", 60) as lease:
        assert lease.writes_from > time.time() + 20
        started = time.time()
        pipe._checkpoint_on_stop()
    assert time.time() - started < 10  # the takeover wait is ~35 s
    pipe.s3_cache_manager.sync_pipeline_to_s3.assert_called_once()


def test_a_stage_start_does_not_wait_for_the_takeover(
    mocker, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A stage start checks that the lease is held, not the takeover wait:
    # the stages before the first write (parsing) run during the wait.
    monkeypatch.setattr(lease_mod, "longest_write_request_seconds", lambda: 30.0)
    store = FakeDocStatusStore()
    store.leases["ns"] = ("dead-run", time.time() - 1)
    pipe = _stopping_pipeline()
    pipe.stages = [SimpleNamespace(name="loading"), SimpleNamespace(name="parsing")]
    pipe.s3_cache_manager = None
    pipe.cache_manager = mocker.MagicMock()
    pipe.llm_response_cache = None
    executed: list[str] = []
    mocker.patch.object(
        pipe,
        "_execute_stage",
        side_effect=lambda stage, context: executed.append(stage.name)
        or SimpleNamespace(status=None),
    )
    mocker.patch.object(pipeline_metrics, "emit_stage_metrics")
    mocker.patch.object(pipe, "_check_index_creation")
    mocker.patch.object(pipe, "_should_stop_pipeline", return_value=False)
    mocker.patch.object(pipe, "_start_index", return_value=0)
    context = SimpleNamespace(stage_results=[], pipeline_id="pid")
    with NamespaceLease(store, "ns", 60) as lease:
        assert lease.writes_from > time.time() + 20
        started = time.time()
        pipe._execute_pipeline_stages(context, None)  # type: ignore[arg-type]
        assert time.time() - started < 10  # the takeover wait is ~35 s
    assert executed == ["loading", "parsing"]


def _stopped_in_process_run() -> contextvars.Context:
    """The context of a worker thread a stopped run left behind, the run's
    stores all in-process (so the stop released the lease)."""
    store = FakeDocStatusStore()
    with pytest.raises(KeyboardInterrupt):
        with NamespaceLease(store, "ns", 60, in_process_stores=True):
            worker_context = contextvars.copy_context()
            raise KeyboardInterrupt
    assert store.lease_holder("ns") is None
    return worker_context


def test_an_orphaned_worker_writes_nothing_to_the_embedded_graph(
    tmp_path: Path,
) -> None:
    # Old behaviour: the SQLite graph store checked no fence, so the pool
    # workers a stop left running kept writing for the seconds the process
    # took to exit, after the stop released the lease to the next run.
    from unified_kg_rag.adapters.storage.sqlite_graph_indexer import (
        SQLiteGraphIndexer,
    )

    indexer = SQLiteGraphIndexer(Config(), tmp_path / "graph.sqlite3")
    worker_context = _stopped_in_process_run()
    with pytest.raises(NamespaceLeaseError, match="released"):
        worker_context.run(indexer.upsert_entities, [Entity(id="e1", name="E1")])
    assert indexer.read_entities(["e1"]) == []


@pytest.mark.parametrize("write", ["bulk_index", "bulk_update", "bulk_delete"])
def test_an_orphaned_worker_writes_nothing_to_the_embedded_engine(
    tmp_path: Path, write: str
) -> None:
    # Old behaviour: the embedded search engine's writes checked no fence.
    from unified_kg_rag.adapters.local.search_engine import SQLiteSearchEngine

    engine = SQLiteSearchEngine(tmp_path / "vectors.sqlite3")
    engine.create_index("docs-1", {"mappings": {"properties": {}}})
    engine.bulk_index("docs-1", [{"id": "d1", "text": "old"}])
    actions: dict[str, list[Any]] = {
        "bulk_index": [{"id": "d2", "text": "new"}],
        "bulk_update": [{"id": "d1", "text": "new"}],
        "bulk_delete": ["d1"],
    }
    worker_context = _stopped_in_process_run()
    with pytest.raises(NamespaceLeaseError, match="released"):
        worker_context.run(getattr(engine, write), "docs-1", actions[write])
    hits = engine.search(index="docs-1", body={"query": {"match_all": {}}})
    assert [h["_source"]["text"] for h in hits["hits"]["hits"]] == ["old"]


class _ReportingLock:
    """A lock that says when a thread starts waiting for it."""

    def __init__(self) -> None:
        self.lock = threading.RLock()
        self.waiting = threading.Event()

    def __enter__(self) -> None:
        if threading.current_thread() is not threading.main_thread():
            self.waiting.set()
        self.lock.acquire()

    def __exit__(self, *exc: object) -> None:
        self.lock.release()


@pytest.mark.parametrize("store_kind", ["graph", "engine"])
def test_an_embedded_write_waiting_for_the_lock_rechecks_the_fence(
    tmp_path: Path, store_kind: str
) -> None:
    # A write that passed the fence and then waited for the database lock
    # while the run gave its lease up must not write once it gets the lock:
    # the fence is checked again once the lock is held.
    from unified_kg_rag.adapters.local.search_engine import SQLiteSearchEngine
    from unified_kg_rag.adapters.storage.sqlite_graph_indexer import (
        SQLiteGraphIndexer,
    )

    lock = _ReportingLock()
    graph = SQLiteGraphIndexer(Config(), tmp_path / "graph.sqlite3")
    engine = SQLiteSearchEngine(tmp_path / "vectors.sqlite3")
    engine.create_index("docs-1", {"mappings": {"properties": {}}})
    if store_kind == "graph":
        graph.store._lock = lock  # type: ignore[assignment]
    else:
        engine._lock = lock  # type: ignore[assignment]

    def write_one() -> None:
        if store_kind == "graph":
            graph.upsert_entities([Entity(id="e1", name="E1")])
        else:
            engine.bulk_index("docs-1", [{"id": "d1", "text": "t"}])

    def written() -> bool:
        if store_kind == "graph":
            return graph.read_entities(["e1"]) != []
        hits = engine.search(index="docs-1", body={"query": {"match_all": {}}})
        return bool(hits["hits"]["hits"])

    store = FakeDocStatusStore()
    errors: list[BaseException] = []

    def write() -> None:
        try:
            write_one()
        except BaseException as e:  # noqa: BLE001 - asserted below
            errors.append(e)

    with lock:
        with NamespaceLease(store, "ns", 60, in_process_stores=True):
            worker = threading.Thread(
                target=contextvars.copy_context().run, args=(write,)
            )
            worker.start()
            assert lock.waiting.wait(5)
    worker.join(5)
    assert [type(e) for e in errors] == [NamespaceLeaseError]
    assert not written()


@pytest.mark.parametrize("store_kind", ["graph", "engine"])
def test_a_fenced_embedded_write_fails_without_waiting_for_the_lock(
    tmp_path: Path, store_kind: str
) -> None:
    # The fence is checked before the database lock too: an orphaned worker
    # fails at once instead of queueing behind the next run's writes.
    from unified_kg_rag.adapters.local.search_engine import SQLiteSearchEngine
    from unified_kg_rag.adapters.storage.sqlite_graph_indexer import (
        SQLiteGraphIndexer,
    )

    lock = _ReportingLock()
    graph = SQLiteGraphIndexer(Config(), tmp_path / "graph.sqlite3")
    engine = SQLiteSearchEngine(tmp_path / "vectors.sqlite3")
    engine.create_index("docs-1", {"mappings": {"properties": {}}})
    if store_kind == "graph":
        graph.store._lock = lock  # type: ignore[assignment]
    else:
        engine._lock = lock  # type: ignore[assignment]

    def write_one() -> None:
        if store_kind == "graph":
            graph.upsert_entities([Entity(id="e1", name="E1")])
        else:
            engine.bulk_index("docs-1", [{"id": "d1", "text": "t"}])

    worker_context = _stopped_in_process_run()
    errors: list[BaseException] = []

    def write() -> None:
        try:
            worker_context.run(write_one)
        except BaseException as e:  # noqa: BLE001 - asserted below
            errors.append(e)

    with lock:
        worker = threading.Thread(target=write)
        worker.start()
        worker.join(5)
        waited = lock.waiting.is_set()
    worker.join(5)
    assert not waited
    assert [type(e) for e in errors] == [NamespaceLeaseError]
