# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""A Neptune write that returns no rows ends its request in ``count()``.

``Traversal.iterate()`` ends a request in ``none()`` on gremlinpython 3.7 and
in ``discard()`` on 3.8, and the servers of each TinkerPop line refuse the
other line's step: with the locked 3.7 client, Neptune engine 1.5 (TinkerPop
3.8) refused such writes. ``run_traversal`` ends them in ``count()``, a step
of each line. A stub connection plays each of four servers behind a real
``NeptuneClient``: it refuses a request with the status and the message text
that the server gave (for Neptune, its ``code`` and ``detailedMessage``; see
``_REFUSALS``). One test reads the bytes that the real driver writes to its
transport. No socket opens.
"""

from __future__ import annotations

import ast
from collections import Counter
from collections.abc import Callable
from typing import Any

import pytest
from gremlin_python.driver.protocol import GremlinServerError
from gremlin_python.driver.remote_connection import RemoteConnection, RemoteTraversal
from gremlin_python.driver.transport import AbstractBaseTransport
from gremlin_python.process.traversal import Traverser

from tests.fixtures.source_guards import SourceGuard, matches, method_calls, nodes
from unified_kg_rag.adapters.aws import neptune as neptune_mod
from unified_kg_rag.adapters.aws.neptune import NeptuneClient, run_traversal
from unified_kg_rag.adapters.storage import neptune_indexer
from unified_kg_rag.adapters.storage.neptune_indexer import NeptuneIndexer
from unified_kg_rag.domain.models import Community, Config, Entity

pytestmark = [pytest.mark.unit, pytest.mark.usefixtures("skip_vertex_id_check")]

# What each server answered a request that held the other line's iterate()
# step (none() or discard()): the step, the status and the message. Neptune
# 1.4.8.0 reports TinkerPop 3.7.1, and 1.5.0.1 reports 3.8.1. The 3.8
# servers refused a none() with no argument, the form that iterate() sends.
# With the locked 3.7 client, only the two 3.8 servers can refuse a request:
# that client does not send discard(), and this file does not import on 3.8
# (the indexer does not). The entries of the two 3.7 servers hold what was
# measured, for the day the client moves to 3.8. Neptune 1.4.8.0 gave the
# text below to a drop and to a read that ends in discard(); a vertex add
# and a property write got 599 "Could not locate method:
# NeptuneGraphTraversal.discard()".
_REFUSALS = {
    "neptune-1.4.8.0": (
        "discard",
        499,
        '{"code":"InvalidParameterException","detailedMessage":"Unable to find '
        'Traversal steps for the graph operator: discard"}',
    ),
    "neptune-1.5.0.1": (
        "none",
        599,
        '{"code":"InternalFailureException","detailedMessage":"Could not locate '
        'exact method given the supplied arguments: NeptuneGraphTraversal.none()"}',
    ),
    "gremlin-server-3.7.8": (
        "discard",
        599,
        "Could not locate method: DefaultGraphTraversal.discard()",
    ),
    "gremlin-server-3.8.3": (
        "none",
        599,
        "Could not locate exact method given the supplied arguments: "
        "DefaultGraphTraversal.none()",
    ),
}
_SERVERS = sorted(_REFUSALS)
_ITERATE_STEPS = ("none", "discard")


class _Server(RemoteConnection):
    """The server ``name`` (a key of ``_REFUSALS``): records each request's
    steps, fails it with the next of ``fail`` while any is left, refuses the
    other TinkerPop line's step, and answers ``rows`` (one number to a request
    that ends in ``count``)."""

    def __init__(
        self,
        name: str,
        *,
        fail: list[Exception] | None = None,
        rows: list[Any] | None = None,
    ) -> None:
        super().__init__("ws://gremlin.example.invalid:8182/gremlin", "g")
        self.name = name
        self.fail = list(fail or [])
        self.rows = list(rows or [])
        self.requests: list[list[list[Any]]] = []

    def submit(self, bytecode: Any) -> RemoteTraversal:
        steps = [list(step) for step in bytecode.step_instructions]
        self.requests.append(steps)
        if self.fail:
            raise self.fail.pop(0)
        refused, status, message = _REFUSALS[self.name]
        if [refused] in steps:
            raise GremlinServerError(
                {"code": status, "message": message, "attributes": {}}
            )
        if steps[-1] == ["count"]:
            return RemoteTraversal(iter([Traverser(1)]))
        if steps[-1][0] in _ITERATE_STEPS:
            return RemoteTraversal(iter([]))
        return RemoteTraversal(iter([Traverser(row) for row in self.rows]))

    def is_closed(self) -> bool:
        return False

    def close(self) -> None:
        pass


def _config() -> Config:
    config = Config()
    config.aws.neptune.endpoint = "neptune.example.invalid"
    config.aws.neptune.use_iam = False
    config.retry.graph_store.max_attempts = 2
    return config


def _connect_to(monkeypatch: pytest.MonkeyPatch, server: _Server) -> None:
    monkeypatch.setattr(NeptuneClient, "_create_connection", lambda self: server)
    monkeypatch.setattr(neptune_indexer, "_sleep", lambda _seconds: None)


def _write(g: Any) -> Any:
    return g.V("v1").property("name", "Vendor")


@pytest.mark.parametrize("name", _SERVERS)
def test_a_write_ends_in_count_which_every_server_accepts(
    monkeypatch: pytest.MonkeyPatch, name: str
) -> None:
    # Regression: a write ended in iterate()'s none(), and Neptune engine 1.5
    # refused it.
    server = _Server(name)
    _connect_to(monkeypatch, server)

    assert run_traversal(NeptuneClient(_config()), _write) == []
    assert server.requests == [[["V", "v1"], ["property", "name", "Vendor"], ["count"]]]


def test_a_read_is_sent_as_built(monkeypatch: pytest.MonkeyPatch) -> None:
    # Only a request without ``results`` gets count() at its end. A request
    # with ``results`` is sent as built, even one that ends in its own
    # count(), like the drops of _drop_in_batches.
    server = _Server("neptune-1.5.0.1", rows=["Vendor"])
    _connect_to(monkeypatch, server)
    client = NeptuneClient(_config())

    rows = run_traversal(client, lambda g: g.V("v1").values("name"), results=True)
    counted = run_traversal(
        client, lambda g: g.V().hasLabel("L").limit(2).count(), results=True
    )

    assert (rows, counted) == (["Vendor"], [1])
    assert server.requests == [
        [["V", "v1"], ["values", "name"]],
        [["V"], ["hasLabel", "L"], ["limit", 2], ["count"]],
    ]


def test_a_builder_that_returns_the_source_leaves_the_source_as_it_was(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The entity and community builders start from the source itself
    # (``t: Any = g``). If one returns it, a step added to its bytecode
    # would start each later request of the shared client. Here the write
    # fails on the source, which has no count(), before any step is added.
    server = _Server("neptune-1.4.8.0")
    _connect_to(monkeypatch, server)
    client = NeptuneClient(_config())

    with pytest.raises(AttributeError):
        run_traversal(client, lambda g: g)
    run_traversal(client, _write)

    assert client.g.bytecode.step_instructions == []
    assert server.requests == [[["V", "v1"], ["property", "name", "Vendor"], ["count"]]]


class _Wire(AbstractBaseTransport):
    """A websocket that keeps the bytes the driver writes and answers each
    request with no content (status 204): only the request is read here."""

    def __init__(self, written: list[bytes]) -> None:
        self.written = written
        self.answers: list[bytes] = []

    def connect(self, url: str, headers: Any = None) -> None:
        pass

    def write(self, message: Any) -> None:
        self.written.append(bytes(message))
        request_id = bytes(message)[34:50]
        self.answers.append(
            b"\x81\x00"  # version; a request id follows
            + request_id
            + (204).to_bytes(4, "big")  # status
            + b"\x01"  # no status message
            + bytes(8)  # no status attributes, no result meta
            + b"\xfe\x01"  # no result
        )

    def read(self) -> bytes:
        return self.answers.pop(0)

    def close(self) -> None:
        pass

    @property
    def closed(self) -> bool:
        return False


def test_a_write_request_on_the_wire_ends_in_count(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The GraphBinary request the real driver sends for g.V("v1").drop(),
    # after the connection's probe (g.V().limit(1)): its last step is count.
    # The 16 bytes after the header are the random request id.
    written: list[bytes] = []
    monkeypatch.setattr(
        neptune_mod, "_NeptuneTransport", lambda timeout, sign: _Wire(written)
    )

    with NeptuneClient(_config()) as client:
        assert run_traversal(client, lambda g: g.V("v1").drop()) == []

    _probe, write = written
    assert write[:34] == b"\x20application/vnd.graphbinary-v1.0\x81"
    assert write[50:] == bytes.fromhex(
        "00000008 6279746563 6f6465"  # op "bytecode"
        "00000009 7472617665 7273616c"  # processor "traversal"
        "00000002"  # two arguments
        "03 00 00000007 6772656d6c696e"  # "gremlin":
        "15 00 00000003"  # a bytecode of three steps
        "00000001 56 00000001 03 00 00000002 7631"  # V("v1")
        "00000004 64726f70 00000000"  # drop()
        "00000005 636f756e74 00000000"  # count()
        "00000000"  # no source instruction
        "03 00 00000007 616c6961736573"  # "aliases":
        "0a 00 00000001 03 00 00000001 67 03 00 00000001 67"  # {"g": "g"}
    )


# --- every write of the indexer ----------------------------------------------


def _entities(indexer: NeptuneIndexer) -> bool:
    stats = indexer.upsert_entities(
        [Entity(id="e1", name="Vendor", type="ORG", description="d")]
    )
    return stats.failed_items == 0


def _entities_one_by_one(indexer: NeptuneIndexer) -> bool:
    # The batch's request fails (the server's ``fail``), so each item is
    # written alone (_execute_single_batch's fallback).
    indexer.config.retry.graph_store.max_attempts = 1
    stats = indexer.upsert_entities(
        [
            Entity(id="e1", name="Vendor", type="ORG", description="d"),
            Entity(id="e2", name="Buyer", type="ORG", description="d"),
        ]
    )
    return stats.failed_items == 0


def _communities(indexer: NeptuneIndexer) -> bool:
    community = Community(
        id="c1", name="Cluster", level="0", parent="", children=[], entity_ids=["e1"]
    )
    return indexer.upsert_communities([community]).failed_items == 0


def _schema_annotations(indexer: NeptuneIndexer) -> bool:
    stats = indexer.write_schema_annotations(
        "entities", {"e1": (True, "https://example.org/Org")}, "default"
    )
    return stats.failed_items == 0


def _deletes(indexer: NeptuneIndexer) -> bool:
    return indexer.delete_by_id(["e1"], suffix="default").failed_items == 0


def _stale_set_values(indexer: NeptuneIndexer) -> bool:
    # The stored values are read (the server's ``rows``), and the stale ones
    # are dropped.
    indexer._drop_stale_set_values(lambda g: g.V("v1"), "text_unit_ids", {"t1"})
    return True


def _vertex_id_switch(indexer: NeptuneIndexer) -> bool:
    indexer._write_vertex_id_switch("Entity-default", "custom")
    indexer._drop_vertex_id_switch("Entity-default")
    return True


# Each write of the indexer that returns no rows: what runs it, the server's
# settings, the number of requests it sends (reads first, the writes last),
# and the methods that hold its _execute_with_retries calls.
_WRITES: dict[
    str,
    tuple[Callable[[NeptuneIndexer], bool], dict[str, Any], int, tuple[str, ...]],
] = {
    "entity vertices": (_entities, {}, 1, ("_execute_single_batch",)),
    "entity vertices one by one": (
        _entities_one_by_one,
        {"fail": [RuntimeError("ConcurrentModificationException")]},
        3,
        ("_execute_single_batch",),
    ),
    "community vertices": (_communities, {}, 1, ("_execute_single_batch",)),
    "schema annotations": (_schema_annotations, {}, 1, ("write_schema_annotations",)),
    "deletes by id": (_deletes, {}, 2, ("delete_by_id",)),
    "stale set values": (
        _stale_set_values,
        {"rows": ["t0", "t1"]},
        2,
        ("_drop_stale_set_values",),
    ),
    "vertex-id switch": (
        _vertex_id_switch,
        {},
        2,
        ("_write_vertex_id_switch", "_drop_vertex_id_switch"),
    ),
}
# The requests of a write that are reads (sent first, with results).
_READS_FIRST = {"stale set values": 1}
# The calls that send a write without results, per method: the batch write
# and its per-item fallback, and the two drops of delete_by_id.
_WRITE_SITES = Counter(
    {
        "_write_vertex_id_switch": 1,
        "_drop_vertex_id_switch": 1,
        "write_schema_annotations": 1,
        "delete_by_id": 2,
        "_drop_stale_set_values": 1,
        "_execute_single_batch": 2,
    }
)


@pytest.mark.parametrize("name", _SERVERS)
@pytest.mark.parametrize("write", sorted(_WRITES))
def test_every_write_of_the_indexer_is_accepted_by_each_server(
    monkeypatch: pytest.MonkeyPatch, write: str, name: str
) -> None:
    run, settings, requests, _ = _WRITES[write]
    server = _Server(name, **settings)
    _connect_to(monkeypatch, server)

    assert run(NeptuneIndexer(config=_config()))
    assert len(server.requests) == requests
    assert not [s for r in server.requests for s in r if s[0] in _ITERATE_STEPS]
    writes = server.requests[_READS_FIRST.get(write, 0) :]
    assert writes and all(request[-1] == ["count"] for request in writes)


def _sends_without_results(node: ast.AST) -> bool:
    """A call of ``_execute_with_retries`` or ``run_traversal`` with no
    ``results`` or ``results=False``: a write that returns no rows."""
    if not isinstance(node, ast.Call):
        return False
    callee = node.func
    name = callee.attr if isinstance(callee, ast.Attribute) else ast.unparse(callee)
    if name not in ("_execute_with_retries", "run_traversal"):
        return False
    results = next((k.value for k in node.keywords if k.arg == "results"), None)
    return results is None or (
        isinstance(results, ast.Constant) and results.value is False
    )


def test_the_writes_above_are_every_write_without_results() -> None:
    # A new write site with no ``results`` or with ``results=False`` fails
    # here until ``_WRITE_SITES`` counts it. A site that passes ``results``
    # as a variable is not seen.
    found = SourceGuard("writes", "-", (), nodes(_sends_without_results)).hits()

    assert Counter(hit.scope.rsplit(".", 1)[-1] for hit in found) == _WRITE_SITES
    assert {m for *_, methods in _WRITES.values() for m in methods} == set(_WRITE_SITES)


def test_no_module_ends_a_traversal_in_iterate() -> None:
    # iterate() appends none() on 3.7 and discard() on 3.8, and the servers of
    # the other line refuse it; run_traversal ends a write that returns no
    # rows in count() instead.
    finder = method_calls("iterate")
    assert matches(finder, "def f(t):\n    t.iterate()\n") == ["t.iterate"]

    assert [str(hit) for hit in SourceGuard("iterate", "-", (), finder).hits()] == []
