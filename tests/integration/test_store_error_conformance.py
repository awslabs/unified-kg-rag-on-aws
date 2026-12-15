# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""The store error matrix: what each store failure raises, per backend.

One table per backend family states, for every failure a store can meet
without host privileges, what a read (a query's) and a write (an
ingestion's) raise: the type, the class every surface reports it as
(``classify``: the CLIs' exit code, the MCP error, the audit record),
whether a query fails on it (``is_fatal_retrieval_error``) and what its
message names (the store's path or endpoint, the setting to change). It was
built by hand once; three cells disagreed (a denied OpenSearch connection
read as unreachable, the embedded engine's lock wait as an OpenSearch
timeout, a read of a missing graph store created one).

- Embedded (``providers.*.kind: sqlite``): a store file that is absent,
  corrupt, or locked by another writer.
- Clients (OpenSearch, Gremlin), AWS-free, against local stubs: a refused
  port, a listener that never answers, and (OpenSearch) a 403 for every
  request, as fine-grained access control answers an unmapped role.
- Every harness backend with retrievers (``tests/fixtures/store_backends``:
  sqlite, the containers with ``LOCAL_STORES=1``, AWS, a ``UKR_TEST_BACKEND``
  one): a namespace that was never ingested.
"""

from __future__ import annotations

import asyncio
import logging
import socket
import sqlite3
import threading
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest

from tests.fixtures.fakes.embeddings import HashingEmbeddingFactory
from tests.fixtures.store_backends import (
    RETRIEVERS,
    StoreHarness,
    backends,
    local_store_config,
    open_harness,
)
from unified_kg_rag.adapters.aws import opensearch
from unified_kg_rag.adapters.local.search_engine import engine as engine_module
from unified_kg_rag.adapters.providers import Providers
from unified_kg_rag.adapters.store_errors import is_fatal_retrieval_error
from unified_kg_rag.domain.models import (
    Config,
    Entity,
    RetrieverRole,
    SearchQuery,
    SearchType,
    TextUnit,
)
from unified_kg_rag.shared.exceptions import (
    ConfigurationError,
    ErrorClass,
    IndexNotFoundError,
    StoreAccessDeniedError,
    StoreConfigurationError,
    StoreConnectionError,
    StoreTimeoutError,
    classify,
)

pytestmark = pytest.mark.integration

# A store's request timeout in these tests (search.store_timeout_seconds).
_TIMEOUT = 0.2


@dataclass(frozen=True)
class Cell:
    """What one operation raises under one condition (``error`` None: it
    returns nothing and raises nothing). ``names``: what the message names,
    with ``{vector}``/``{graph}`` the store files and ``{port}`` the stub's."""

    error: type[Exception] | None
    error_class: ErrorClass | None = None
    names: tuple[str, ...] = ()


_NOTHING = Cell(None)

# --- the embedded stores -----------------------------------------------------

EMBEDDED: dict[str, dict[str, Cell]] = {
    # Nothing was ingested at the configured paths.
    "absent": {
        "vector_read": Cell(
            IndexNotFoundError, ErrorClass.INDEX_NOT_FOUND, ("--namespace",)
        ),
        "graph_read": _NOTHING,
    },
    "corrupt": {
        "vector_read": Cell(
            StoreConfigurationError,
            ErrorClass.CONFIGURATION,
            ("{vector}", "providers.vector.sqlite_path"),
        ),
        "graph_read": Cell(
            StoreConfigurationError,
            ErrorClass.CONFIGURATION,
            ("{graph}", "providers.graph.sqlite_path"),
        ),
    },
    # Another process holds an exclusive lock on both files.
    "locked": {
        "vector_read": Cell(
            StoreTimeoutError,
            ErrorClass.STORE_UNREACHABLE,
            ("Embedded search engine", "{vector}", "search.store_timeout_seconds"),
        ),
        "graph_read": Cell(
            StoreTimeoutError, ErrorClass.STORE_UNREACHABLE, ("Graph store", "{graph}")
        ),
    },
}

# --- the OpenSearch and Gremlin clients --------------------------------------

CLIENTS: dict[str, dict[str, Cell]] = {
    "refused": {
        "vector_read": Cell(
            StoreConnectionError, ErrorClass.STORE_UNREACHABLE, ("localhost:{port}",)
        ),
        "graph_read": Cell(
            StoreConnectionError,
            ErrorClass.STORE_UNREACHABLE,
            ("Neptune is not reachable", "localhost:{port}"),
        ),
        "vector_write": Cell(
            StoreConnectionError,
            ErrorClass.STORE_UNREACHABLE,
            ("Failed to connect to OpenSearch at localhost:{port}",),
        ),
        "graph_write": Cell(
            StoreConnectionError,
            ErrorClass.STORE_UNREACHABLE,
            ("Neptune is not reachable", "localhost:{port}"),
        ),
    },
    # Accepts the connection, never answers.
    "silent": {
        "vector_read": Cell(
            StoreTimeoutError,
            ErrorClass.STORE_UNREACHABLE,
            ("OpenSearch did not answer", "search.store_timeout_seconds"),
        ),
        "graph_read": Cell(
            StoreTimeoutError,
            ErrorClass.STORE_UNREACHABLE,
            ("Neptune did not answer", "search.store_timeout_seconds"),
        ),
        "vector_write": Cell(
            StoreTimeoutError,
            ErrorClass.STORE_UNREACHABLE,
            ("Failed to connect to OpenSearch at localhost:{port}",),
        ),
    },
    # OpenSearch answers 403 to every request.
    "denied": {
        "vector_read": Cell(
            ConfigurationError,
            ErrorClass.CONFIGURATION,
            ("OpenSearch denied the search", "indices:data/read/search"),
        ),
        "vector_write": Cell(
            StoreAccessDeniedError,
            ErrorClass.CONFIGURATION,
            (
                "Failed to connect to OpenSearch at localhost:{port}",
                "indices:data/read/search",
            ),
        ),
    },
}


# --- the operations ------------------------------------------------------------


async def _vector_read(providers: Providers, suffix: str | None = None) -> list[Any]:
    retriever = providers.build_retriever(RetrieverRole.DOCUMENT)
    try:
        return await retriever.aretrieve(
            SearchQuery(query="Vendor", search_type=SearchType.LEXICAL, suffix=suffix)
        )
    finally:
        await retriever.aclose()


async def _graph_read(providers: Providers, suffix: str | None = None) -> list[Any]:
    retriever = providers.build_retriever(RetrieverRole.GRAPH)
    try:
        return await retriever.aretrieve(
            SearchQuery(
                query="", suffix=suffix, filters={"id": ["a"]}, max_hops=1, top_k=10
            )
        )
    finally:
        await retriever.aclose()


def _vector_write(providers: Providers) -> Any:
    indexer = providers.build_vector_indexer()
    try:
        # Opening the indexing client checks the connection.
        return indexer.opensearch_client.client
    finally:
        indexer.close()


def _graph_write(providers: Providers) -> Any:
    indexer = providers.build_graph_indexer()
    try:
        return indexer.upsert_entities([Entity(id="a", name="A")])
    finally:
        indexer.close()


_OPERATIONS: dict[str, Callable[[Providers], Any]] = {
    "vector_read": lambda p: asyncio.run(_vector_read(p)),
    "graph_read": lambda p: asyncio.run(_graph_read(p)),
    "vector_write": _vector_write,
    "graph_write": _graph_write,
}


def _check(cell: Cell, run: Callable[[], Any], **names: Any) -> None:
    if cell.error is None:
        assert run() == []
        return
    with pytest.raises(cell.error) as raised:
        run()
    error = raised.value
    # The named type itself: a subclass would change what a caller catches.
    assert type(error) is cell.error, type(error)
    assert classify(error) is cell.error_class
    assert is_fatal_retrieval_error(error)
    message = str(error)
    for fragment in cell.names:
        assert fragment.format(**names) in message, (fragment, message)


def _cells(table: dict[str, dict[str, Cell]]) -> list[Any]:
    return [
        pytest.param(condition, operation, cell, id=f"{condition}-{operation}")
        for condition, row in table.items()
        for operation, cell in row.items()
    ]


# --- embedded ------------------------------------------------------------------


def _embedded_config(root: Path) -> Config:
    config = Config()
    config.providers.graph.kind = "sqlite"
    config.providers.vector.kind = "sqlite"
    config.providers.graph.sqlite_path = str(root / "g" / "graph.sqlite3")
    config.providers.vector.sqlite_path = str(root / "v" / "vector.sqlite3")
    config.search.store_timeout_seconds = _TIMEOUT
    return config


def _ingest_something(providers: Providers) -> None:
    graph = providers.build_graph_indexer()
    graph.initialize()
    assert graph.upsert_entities([Entity(id="a", name="A")]).failed_items == 0
    graph.close()
    vector = providers.build_vector_indexer()
    unit = TextUnit(id="t1", text="Vendor supplies widgets", n_tokens=3)
    assert vector.index_text_units([unit]).failed_items == 0
    vector.close()


@pytest.fixture
def embedded(request: pytest.FixtureRequest, tmp_path: Path) -> Iterator[Providers]:
    """Embedded stores under the condition the test is parametrized with."""
    condition = request.node.callspec.params["condition"]
    root = tmp_path / "stores"
    providers = Providers(
        _embedded_config(root), embedding_factory=HashingEmbeddingFactory()
    )
    files = [root / "v" / "vector.sqlite3", root / "g" / "graph.sqlite3"]
    holders: list[sqlite3.Connection] = []
    if condition != "absent":
        _ingest_something(providers)
    if condition == "corrupt":
        for path in files:
            for sidecar in path.parent.glob(f"{path.name}-*"):
                sidecar.unlink()
            path.write_bytes(b"this is not a database" * 100)
    if condition == "locked":
        for path in files:
            holder = sqlite3.connect(path, isolation_level=None)
            holder.execute("PRAGMA locking_mode=EXCLUSIVE")
            holder.execute("BEGIN EXCLUSIVE")
            holders.append(holder)
    # A loaded index is cached per process: the read must reach the file.
    engine_module._INDEX_CACHE.clear()
    try:
        yield providers
    finally:
        for holder in holders:
            holder.close()
        engine_module._INDEX_CACHE.clear()


@pytest.mark.timeout(60)
@pytest.mark.parametrize(("condition", "operation", "cell"), _cells(EMBEDDED))
def test_embedded_store_errors(
    embedded: Providers,
    condition: str,
    operation: str,
    cell: Cell,
    caplog: pytest.LogCaptureFixture,
) -> None:
    config = embedded.config
    vector, graph = (
        config.providers.vector.sqlite_path,
        config.providers.graph.sqlite_path,
    )
    with caplog.at_level(logging.WARNING):
        _check(
            cell,
            lambda: _OPERATIONS[operation](embedded),
            vector=vector,
            graph=graph,
        )
    if condition == "absent":
        # A read creates no store where nothing was ingested, and says
        # where it looked.
        path = vector if operation == "vector_read" else graph
        assert not Path(path).parent.exists()
        assert any(str(Path(path).resolve()) in r.getMessage() for r in caplog.records)


# --- clients ---------------------------------------------------------------------


class _Denying(BaseHTTPRequestHandler):
    def _deny(self) -> None:
        body = (
            b'{"error":{"root_cause":[{"type":"security_exception",'
            b'"reason":"no permissions"}],"type":"security_exception",'
            b'"reason":"no permissions"},"status":403}'
        )
        try:
            self.send_response(403)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            if self.command != "HEAD":
                self.wfile.write(body)
        except OSError:  # the client hung up first
            pass

    do_GET = do_HEAD = do_POST = do_PUT = do_DELETE = _deny

    def log_message(self, *_: object) -> None:
        pass


def _closed_port() -> int:
    probe = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    probe.bind(("127.0.0.1", 0))
    port = probe.getsockname()[1]
    probe.close()  # nothing listens there now
    return port


@pytest.fixture
def client(
    request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch
) -> Iterator[tuple[Providers, int]]:
    """The OpenSearch and Gremlin clients of the local stores' config,
    pointed at a stub of the condition the test is parametrized with."""
    condition = request.node.callspec.params["condition"]
    # The indexing client's connection check: six attempts of this.
    monkeypatch.setattr(opensearch, "_PING_TIMEOUT_SECONDS", _TIMEOUT)
    server: Any = None
    if condition == "refused":
        port = _closed_port()
    elif condition == "silent":
        server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        server.bind(("127.0.0.1", 0))
        server.listen(16)
        port = server.getsockname()[1]
    else:
        server = ThreadingHTTPServer(("127.0.0.1", 0), _Denying)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        port = server.server_address[1]
    config = local_store_config()
    config.aws.opensearch.port = config.aws.neptune.port = port
    config.search.store_timeout_seconds = _TIMEOUT
    config.retry.query_store.max_attempts = 1
    try:
        yield Providers(config, embedding_factory=HashingEmbeddingFactory()), port
    finally:
        if isinstance(server, ThreadingHTTPServer):
            server.shutdown()
            server.server_close()
        elif server is not None:
            server.close()


@pytest.mark.timeout(60)
@pytest.mark.parametrize(("condition", "operation", "cell"), _cells(CLIENTS))
def test_client_store_errors(
    client: tuple[Providers, int], condition: str, operation: str, cell: Cell
) -> None:
    providers, port = client
    _check(cell, lambda: _OPERATIONS[operation](providers), port=port)


def test_a_denied_write_is_reported_as_the_denied_read_is() -> None:
    # The denied connection check of a write read as unreachable
    # (store_unreachable) while the query path named the grant
    # (configuration): one class for one cause.
    denied = CLIENTS["denied"]
    assert denied["vector_write"].error_class is denied["vector_read"].error_class


# --- every harness backend ---------------------------------------------------------


@pytest.fixture(params=backends(RETRIEVERS))
def harness(request: pytest.FixtureRequest, tmp_path: Path) -> Iterator[StoreHarness]:
    yield from open_harness(request.param, tmp_path)


def test_a_namespace_never_ingested(harness: StoreHarness) -> None:
    # The vector store refuses the query before any model call; the graph
    # store reads nothing (the vector side gates).
    suffix = harness.suffix("never")
    providers = Providers(harness.config, embedding_factory=harness.embedding_factory)
    with pytest.raises(IndexNotFoundError) as raised:
        asyncio.run(_vector_read(providers, suffix))
    assert classify(raised.value) is ErrorClass.INDEX_NOT_FOUND
    assert is_fatal_retrieval_error(raised.value)
    assert asyncio.run(_graph_read(providers, suffix)) == []
