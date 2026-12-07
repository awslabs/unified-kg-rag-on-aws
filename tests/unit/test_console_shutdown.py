# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""A server shutdown that cuts a console Ask ends its stream with an error
event, and starts no model retry while the server drains (av1 L5-4).

Uvicorn cancels the requests still running at the end of its graceful
shutdown (``task.cancel()`` on each request's task); the tests cancel the
ASGI call the same way, with the process marked stopping as the signal
handler marks it.
"""

from __future__ import annotations

import asyncio
import json
import time
from collections.abc import Iterator
from typing import Any

import pytest

from unified_kg_rag.adapters.llm.retry import next_transient_retry_delay
from unified_kg_rag.application.cli.console import server
from unified_kg_rag.application.cli.console.ask import SHUTDOWN_MESSAGE
from unified_kg_rag.domain.models.config import RetryPolicy
from unified_kg_rag.shared.query_stop import mark_process_stopping

pytestmark = pytest.mark.unit

_EVENT_STREAM = [(b"content-type", b"text/event-stream; charset=utf-8")]


@pytest.fixture
def stopping() -> Iterator[None]:
    mark_process_stopping()
    try:
        yield
    finally:
        mark_process_stopping(False)


async def _served(
    headers: list[tuple[bytes, bytes]], *, stopping: bool
) -> list[dict[str, Any]]:
    """The messages sent for a request whose app started a response with
    ``headers``, sent one event, then hung until uvicorn's cancel."""
    reached = asyncio.Event()

    async def app(scope: Any, receive: Any, send: Any) -> None:
        await send({"type": "http.response.start", "status": 200, "headers": headers})
        await send(
            {
                "type": "http.response.body",
                "body": b'data: {"kind": "start"}\n\n',
                "more_body": True,
            }
        )
        reached.set()
        await asyncio.sleep(60)

    async def receive() -> dict[str, Any]:
        await asyncio.sleep(60)
        return {"type": "http.disconnect"}

    sent: list[dict[str, Any]] = []

    async def send(message: dict[str, Any]) -> None:
        sent.append(message)

    served = asyncio.create_task(
        server._AnswerShutdown(app)({"type": "http"}, receive, send)
    )
    await asyncio.wait_for(reached.wait(), 5)
    mark_process_stopping(stopping)
    try:
        served.cancel()
        with pytest.raises(asyncio.CancelledError):
            await served
    finally:
        mark_process_stopping(False)
    return sent


async def test_a_shutdown_ends_an_ask_stream_with_its_error_event() -> None:
    sent = await _served(_EVENT_STREAM, stopping=True)
    last = sent[-1]
    assert last["type"] == "http.response.body" and last["more_body"] is False
    body = last["body"].decode()
    assert body.startswith("data: ") and body.endswith("\n\n")
    event = json.loads(body[len("data: ") :])
    assert event == {
        "kind": "error",
        "error_kind": "shutdown",
        "message": SHUTDOWN_MESSAGE,
    }


@pytest.mark.parametrize(
    ("headers", "stopping"),
    [
        # A cancel that is no shutdown (a host's, a disconnect's) adds nothing.
        (_EVENT_STREAM, False),
        # Nor does a shutdown of a response that is no event stream.
        ([(b"content-type", b"application/json")], True),
    ],
)
async def test_only_a_shutdown_of_an_event_stream_is_answered(
    headers: list[tuple[bytes, bytes]], stopping: bool
) -> None:
    sent = await _served(headers, stopping=stopping)
    assert len(sent) == 2
    assert sent[-1]["more_body"] is True


def test_the_console_app_answers_a_shutdown_at_its_outermost_layer(tmp_path) -> None:
    app = server.create_app(
        server.ConsoleOptions(workspace=tmp_path, cache_directory=tmp_path / "cache")
    )
    assert app.user_middleware[0].cls is server._AnswerShutdown


@pytest.mark.usefixtures("stopping")
def test_no_transient_retry_starts_while_the_process_stops() -> None:
    # The hung answer call's timeout during the drain sent a new request
    # 29 s after the stop signal, cut at the drain's end.
    delay = next_transient_retry_delay(
        TimeoutError("read timed out"),
        is_transient=lambda _exc: True,
        operation="AnswerGenerationPrompt",
        attempt=1,
        started_at=time.monotonic(),
        policy=RetryPolicy(),
    )
    assert delay is None


def test_a_transient_error_is_retried_otherwise() -> None:
    delay = next_transient_retry_delay(
        TimeoutError("read timed out"),
        is_transient=lambda _exc: True,
        operation="AnswerGenerationPrompt",
        attempt=1,
        started_at=time.monotonic(),
        policy=RetryPolicy(),
    )
    assert delay is not None
