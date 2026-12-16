# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Opening the OpenSearch indexing client against a cluster that never
answers (AWS-free: a local socket that accepts connections and stays silent).

The connection check sent its HEAD with the indexing client's 180 s timeout
and 5 retries, so the store preflight blocked for 18 minutes before it
reported the store unreachable.
"""

from __future__ import annotations

import socket
import threading
import time
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from unified_kg_rag.adapters.aws import opensearch
from unified_kg_rag.domain.models import Config
from unified_kg_rag.shared import StoreConnectionError
from unified_kg_rag.shared.exceptions import (
    ErrorClass,
    StoreAccessDeniedError,
    StoreTimeoutError,
    classify,
)

pytestmark = pytest.mark.unit


@pytest.fixture
def silent_port() -> Iterator[int]:
    """A port whose listener completes the TCP handshake (the kernel's
    backlog) and never reads or answers."""
    server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    server.bind(("127.0.0.1", 0))
    server.listen(16)
    try:
        yield server.getsockname()[1]
    finally:
        server.close()


@pytest.mark.timeout(30)
def test_a_silent_cluster_fails_the_connection_check_quickly(
    monkeypatch: pytest.MonkeyPatch, silent_port: int
) -> None:
    monkeypatch.setattr(opensearch, "_PING_TIMEOUT_SECONDS", 0.2, raising=False)
    config = Config()
    store = config.aws.opensearch
    store.endpoint, store.port = "127.0.0.1", silent_port
    store.use_ssl, store.use_iam, store.allow_anonymous = False, False, True
    started = time.monotonic()
    with pytest.raises(StoreTimeoutError, match="Failed to connect") as raised:
        opensearch.OpenSearchClient(config).client
    assert f"127.0.0.1:{silent_port}" in str(raised.value)
    assert classify(raised.value) is ErrorClass.STORE_UNREACHABLE
    # Six attempts of 0.2 s, not of the 180 s an indexing request may take.
    assert time.monotonic() - started < 10


@pytest.mark.timeout(30)
def test_a_cluster_answering_the_ping_only_fails_the_check_quickly(
    monkeypatch: pytest.MonkeyPatch, silent_port: int
) -> None:
    # The cluster-info request after the ping waited the indexing timeout too.
    monkeypatch.setattr(opensearch, "_PING_TIMEOUT_SECONDS", 0.2, raising=False)
    monkeypatch.setattr(opensearch.OpenSearch, "ping", lambda *_, **__: True)
    config = Config()
    store = config.aws.opensearch
    store.endpoint, store.port = "127.0.0.1", silent_port
    store.use_ssl, store.use_iam, store.allow_anonymous = False, False, True
    started = time.monotonic()
    with pytest.raises(StoreConnectionError, match="Failed to connect"):
        opensearch.OpenSearchClient(config).client
    assert time.monotonic() - started < 10


def _local_config(port: int) -> Config:
    config = Config()
    store = config.aws.opensearch
    store.endpoint, store.port = "127.0.0.1", port
    store.use_ssl, store.use_iam, store.allow_anonymous = False, False, True
    return config


class _Denying(BaseHTTPRequestHandler):
    """A cluster that refuses every request as fine-grained access control
    does an unmapped role."""

    def _deny(self) -> None:
        body = (
            b'{"error":{"root_cause":[{"type":"security_exception","reason":'
            b'"no permissions for [cluster:monitor/main]"}],'
            b'"type":"security_exception","reason":"no permissions"},"status":403}'
        )
        self.send_response(403)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    do_GET = do_HEAD = do_POST = do_PUT = _deny

    def log_message(self, *_: object) -> None:
        pass


@pytest.fixture
def denying_port() -> Iterator[int]:
    server = ThreadingHTTPServer(("127.0.0.1", 0), _Denying)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield server.server_address[1]
    finally:
        server.shutdown()
        server.server_close()


@pytest.mark.timeout(30)
def test_a_denied_credential_is_reported_as_denied_not_unreachable(
    denying_port: int,
) -> None:
    # The ping answered False for a 403 as for a refused port, and the
    # check raised the bare "Failed to connect to OpenSearch." for both
    # (error class store_unreachable) while the query path named the grant.
    with pytest.raises(StoreAccessDeniedError) as raised:
        opensearch.OpenSearchClient(_local_config(denying_port)).client
    message = str(raised.value)
    assert f"127.0.0.1:{denying_port}" in message
    assert "status=403" in message
    assert "indices:data/read/search" in message  # the denied hint
    assert classify(raised.value) is ErrorClass.CONFIGURATION


@pytest.mark.timeout(30)
def test_a_refused_port_names_the_endpoint() -> None:
    probe = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    probe.bind(("127.0.0.1", 0))
    port = probe.getsockname()[1]
    probe.close()  # nothing listens there now
    with pytest.raises(StoreConnectionError) as raised:
        opensearch.OpenSearchClient(_local_config(port)).client
    assert not isinstance(raised.value, StoreTimeoutError)
    assert str(raised.value).startswith(
        f"Failed to connect to OpenSearch at 127.0.0.1:{port}"
    )
    assert classify(raised.value) is ErrorClass.STORE_UNREACHABLE
