# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""The console compresses what it reads out, never the Ask stream.

The Graph page's payload (4.2 MB for a 19,668-entity namespace) crossed the
documented SSH forward uncompressed (imp A10-8)."""

from __future__ import annotations

import gzip
import json
from typing import Any

import pytest

from tests.fixtures.console_demo import requires_console
from tests.integration.test_console_app import HEADERS
from tests.integration.test_console_app import client as client  # noqa: F401
from tests.integration.test_console_app import models as models  # noqa: F401
from tests.integration.test_console_app import workspace as workspace  # noqa: F401
from unified_kg_rag.application.cli.console.server import GZIP_MINIMUM_BYTES

pytestmark = [pytest.mark.integration, pytest.mark.slow, requires_console]


def test_a_large_read_is_gzipped_for_a_client_that_accepts_it(client: Any) -> None:
    accepting = client.get("/api/config/schema", headers={"Accept-Encoding": "gzip"})
    assert accepting.status_code == 200
    assert accepting.headers.get("content-encoding") == "gzip"
    plain = client.get("/api/config/schema", headers={"Accept-Encoding": "identity"})
    assert "content-encoding" not in plain.headers
    assert len(plain.content) >= GZIP_MINIMUM_BYTES
    # httpx decodes the body: the same document either way.
    assert accepting.json() == plain.json()
    assert len(gzip.compress(plain.content, 6)) < len(plain.content) / 2


def test_a_small_read_is_sent_as_is(client: Any) -> None:
    status = client.get("/api/status", headers={"Accept-Encoding": "gzip"})
    assert len(status.content) < GZIP_MINIMUM_BYTES
    assert "content-encoding" not in status.headers


def test_the_ask_stream_is_never_compressed(client: Any) -> None:
    response = client.post(
        "/api/ask",
        json={"query": "Who carries the lidar units to Kestrel Depot?"},
        headers={**HEADERS, "Accept-Encoding": "gzip"},
    )
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    assert "content-encoding" not in response.headers
    events = [
        json.loads(line[6:])
        for line in response.text.splitlines()
        if line.startswith("data: ")
    ]
    assert events[0]["kind"] == "start" and events[-1]["kind"] == "result"
