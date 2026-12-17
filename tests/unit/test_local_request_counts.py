# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""A local model server's requests are counted as Bedrock's are: each one
sent (``sent_requests``, a resend the client makes itself included) and
those it throttled with HTTP 429 (``throttled_requests``), under the
model's role and id (lp1 L6-4: an Ollama or OpenAI-compatible server's 429s
left ``throttled_requests`` at 0)."""

from __future__ import annotations

import httpx
import pytest

from unified_kg_rag.adapters.local.models import (
    ollama_async_client_kwargs,
    openai_http_async_client,
    openai_http_client,
    sync_event_hooks,
)
from unified_kg_rag.shared import usage

pytestmark = pytest.mark.unit

_URL = "http://127.0.0.1:1/v1/chat/completions"


def _server() -> httpx.MockTransport:
    """Throttles every other request (the first, the third, ...)."""
    sent = [0]

    def answer(request: httpx.Request) -> httpx.Response:
        sent[0] += 1
        return httpx.Response(429 if sent[0] % 2 else 200)

    return httpx.MockTransport(answer)


def _counts(meter: usage.UsageMeter) -> tuple[int, int, dict]:
    snapshot = meter.snapshot()
    by_role = snapshot["by_role"]["query"]
    return (
        snapshot["sent_requests"],
        snapshot["throttled_requests"],
        {k: by_role[k] for k in ("sent_requests", "throttled_requests")},
    )


def test_the_sync_clients_count_each_request_and_each_throttle() -> None:
    with usage.usage_scope() as meter:
        with openai_http_client(5.0, _server(), role="query", model="m") as client:
            for _ in range(3):
                client.post(_URL)
        with httpx.Client(
            transport=_server(), event_hooks=sync_event_hooks("query", "m")
        ) as ollama:
            ollama.post(_URL)
    assert _counts(meter) == (
        4,
        3,
        {"sent_requests": 4, "throttled_requests": 3},
    )


async def test_the_async_clients_count_each_request_and_each_throttle() -> None:
    with usage.usage_scope() as meter:
        async with openai_http_async_client(
            5.0, _server(), role="query", model="m"
        ) as client:
            for _ in range(3):
                await client.post(_URL)
        async with httpx.AsyncClient(
            transport=_server(),
            **{
                k: v
                for k, v in ollama_async_client_kwargs(
                    5.0, role="query", model="m"
                ).items()
                if k != "verify"
            },
        ) as ollama:
            await ollama.post(_URL)
            await ollama.post(_URL)
    assert _counts(meter) == (
        5,
        3,
        {"sent_requests": 5, "throttled_requests": 3},
    )
