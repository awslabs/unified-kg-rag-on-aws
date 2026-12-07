# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""A graph store that stops answering fails a write in bounded time.

A batch whose write failed falls back to writing its items one by one, each
with the full retries. Under an outage (no connection opens, or nothing
answers) every item then waited as long as the batch: 68 items x 4 attempts
x ~2.5 min each, about 10 h for one batch, while the run renewed its lease.
A batch that failed as unreachable now fails its items at once, and the
write's later batches send nothing while the store stays so.
"""

from __future__ import annotations

import socket
import threading
import time
from collections.abc import Iterator

import pytest

from unified_kg_rag.adapters.storage import neptune_indexer as module
from unified_kg_rag.adapters.storage.neptune_indexer import NeptuneIndexer
from unified_kg_rag.domain.models import Config, Entity
from unified_kg_rag.shared.exceptions import StoreTimeoutError

pytestmark = pytest.mark.unit

_MOD = "unified_kg_rag.adapters.storage.neptune_indexer"


@pytest.fixture
def silent_endpoint() -> Iterator[tuple[int, list[socket.socket]]]:
    """A TCP endpoint that accepts connections and never answers: a Gremlin
    server that hangs. Yields its port and the connections it accepted."""
    server = socket.create_server(("127.0.0.1", 0))
    server.settimeout(0.1)
    accepted: list[socket.socket] = []
    stop = threading.Event()

    def accept() -> None:
        while not stop.is_set():
            try:
                connection, _ = server.accept()
            except TimeoutError:
                continue
            except OSError:
                return
            accepted.append(connection)

    thread = threading.Thread(target=accept, daemon=True)
    thread.start()
    try:
        yield server.getsockname()[1], accepted
    finally:
        stop.set()
        thread.join(timeout=5)
        server.close()
        for connection in accepted:
            connection.close()


def _entities(count: int) -> list[Entity]:
    return [
        Entity(id=f"e{i}", name=f"Entity {i}", type="organization", description="d")
        for i in range(count)
    ]


def _indexer(port: int, concurrency: int) -> NeptuneIndexer:
    config = Config(
        aws={
            "neptune": {
                "endpoint": "127.0.0.1",
                "port": port,
                "use_ssl": False,
                "use_iam": False,
            }
        },
        indexing={"neptune": {"batch_size": 2, "index_concurrency": concurrency}},
        retry={"graph_store": {"max_attempts": 2, "base_delay_seconds": 0.0}},
    )
    return NeptuneIndexer(config=config)


@pytest.mark.timeout(60)
@pytest.mark.parametrize("concurrency", [1, 3])
def test_a_store_that_never_answers_fails_the_write_without_item_retries(
    silent_endpoint, mocker, concurrency: int
) -> None:
    port, accepted = silent_endpoint
    mocker.patch.object(module, "INGESTION_REQUEST_TIMEOUT_SECONDS", 0.3)
    indexer = _indexer(port, concurrency)
    mocker.patch.object(indexer, "_check_vertex_ids")
    try:
        started = time.monotonic()
        stats = indexer.upsert_entities(_entities(6))
        elapsed = time.monotonic() - started
    finally:
        indexer.close()

    # Every item failed, named, with the store's unreachable error.
    assert (stats.total_items, stats.failed_items, stats.successful_items) == (6, 6, 0)
    assert sorted(stats.failed_ids) == [f"e{i}" for i in range(6)]
    assert any("store_unreachable" in error for error in stats.errors), stats.errors
    # Only the batches in flight made their 2 attempts: no item was written
    # alone (2 more attempts each), no later batch was sent. Before, the 3
    # batches and their 6 items made 3 x 2 + 6 x 2 = 18 requests.
    assert len(accepted) <= 2 * concurrency
    assert elapsed < 2 * concurrency * 0.3 + 5


def test_an_item_error_still_falls_back_to_writing_items_one_by_one(mocker) -> None:
    # A batch the store answered with an error (not unreachable) keeps the
    # per-item fallback: one bad item does not fail its batch's others.
    mocker.patch(_MOD + ".NeptuneClient")
    indexer = NeptuneIndexer(config=Config(indexing={"neptune": {"batch_size": 3}}))
    mocker.patch.object(indexer, "_check_vertex_ids")
    mocker.patch(_MOD + "._sleep", return_value=None)
    indexer.config.retry.graph_store.max_attempts = 1
    sent: list[int] = []

    def run(client, build, *, results=False):  # noqa: ANN001, ANN202
        traversal = build(module._DETACHED_SOURCE)
        written = sum(
            1 for name, *_ in traversal.bytecode.step_instructions if name == "V"
        )
        sent.append(written)
        if written > 1:
            raise ValueError("a bad item")
        return []

    mocker.patch(_MOD + ".run_traversal", side_effect=run)
    stats = indexer.upsert_entities(_entities(3))
    assert stats.successful_items == 3
    assert sent == [3, 1, 1, 1]


def test_an_outage_during_the_fallback_fails_the_items_left_at_once(mocker) -> None:
    mocker.patch(_MOD + ".NeptuneClient")
    indexer = NeptuneIndexer(config=Config(indexing={"neptune": {"batch_size": 4}}))
    mocker.patch.object(indexer, "_check_vertex_ids")
    mocker.patch(_MOD + "._sleep", return_value=None)
    indexer.config.retry.graph_store.max_attempts = 1
    sent: list[int] = []

    def run(client, build, *, results=False):  # noqa: ANN001, ANN202
        traversal = build(module._DETACHED_SOURCE)
        written = sum(
            1 for name, *_ in traversal.bytecode.step_instructions if name == "V"
        )
        sent.append(written)
        if written > 1:
            raise ValueError("a bad item")
        if len(sent) > 2:
            raise StoreTimeoutError("Neptune did not answer")
        return []

    mocker.patch(_MOD + ".run_traversal", side_effect=run)
    stats = indexer.upsert_entities(_entities(4))
    # The first item was written alone; the second met the outage, and the
    # last two were not sent.
    assert sent == [4, 1, 1]
    assert (stats.successful_items, stats.failed_items) == (1, 3)
    assert sorted(stats.failed_ids) == ["e1", "e2", "e3"]
