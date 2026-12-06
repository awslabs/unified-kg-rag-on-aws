# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""A cancelled caller of an unstreamed query stops its Bedrock answer call.

``GraphRAGChain.ainvoke`` (the MCP ``kg_answer`` tool, ``run-rag``, a
library caller under ``asyncio.timeout``) reads the answer as a whole.
langchain-aws runs an unstreamed Converse call on a worker thread that a
cancellation does not reach, and the query's stop closes only event streams,
so the call ran to its end, generating and billed, after the caller left
(av1 L5-3; ADR-0007 says the stop closes the query's model responses). The
loopback server (``tests.fixtures.stream_models``) takes ``whole_seconds``
to generate an unstreamed answer, and streams one chunk by chunk: the
caller is cancelled mid-generation, and the server must see the connection
closed at once and no further request.
"""

from __future__ import annotations

import asyncio
import time
from collections.abc import Iterator

import pytest

from tests.fixtures import stream_models
from tests.integration.test_query_events_disconnect import _wire_chain
from tests.unit.test_rag_chain_streaming import _input

pytestmark = [pytest.mark.integration]

# Seconds the answer generates: far past every wait here, so a response
# still being written after the cancel is one nobody closed.
GENERATION = 30.0
# Seconds after the cancel within which the server sees the close.
CLOSED_WITHIN = 1.0


@pytest.fixture
def wire() -> Iterator[tuple[int, stream_models.StreamModels]]:
    server, models = stream_models.serve()
    models.knobs.whole_seconds = GENERATION
    models.knobs.chunks = int(GENERATION / models.knobs.chunk_delay)
    try:
        yield server.server_address[1], models
    finally:
        models.knobs.unstall.set()
        server.shutdown()


def _generating(models: stream_models.StreamModels, timeout: float) -> bool:
    """Whether the server started writing an answer within ``timeout`` s
    (polled off the event loop, which runs the query)."""
    end = time.monotonic() + timeout
    while not models.writing and time.monotonic() < end:
        time.sleep(0.02)
    return bool(models.writing)


async def test_a_cancelled_unstreamed_answer_closes_its_bedrock_call(
    wire: tuple[int, stream_models.StreamModels], monkeypatch: pytest.MonkeyPatch
) -> None:
    port, models = wire
    chain = _wire_chain("bedrock", port, monkeypatch, model_timeout=GENERATION * 2)
    task = asyncio.ensure_future(chain.ainvoke(_input()))
    assert await asyncio.to_thread(_generating, models, GENERATION)
    sent = models.received
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    cancelled = time.monotonic()
    # The server sees the answer's connection closed at once ...
    assert await asyncio.to_thread(models.settled, CLOSED_WITHIN) == 0
    assert time.monotonic() - cancelled < CLOSED_WITHIN + 0.5
    assert (models.left, models.completed) == (1, 0)
    # ... and no request after it (a resend of the answer, say).
    await asyncio.sleep(0.5)
    assert models.received == sent
