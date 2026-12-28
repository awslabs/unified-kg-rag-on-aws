# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""A question the console stops is in its records, served by a real server.

An in-process client reads the whole answer, so it stops nothing: here
readers over loopback HTTP leave while their question runs, and the server
stops with questions in flight. The dashboard's figures and cost read the
row each question must leave (``console.sqlite3``).
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import pytest

from tests.fixtures.console_demo import requires_console
from tests.fixtures.served import ServedPorts
from unified_kg_rag.application.cli.console.store import ConsoleStore
from unified_kg_rag.application.retrieval.rag_chain import AnswerChunk
from unified_kg_rag.shared.usage import record_llm_call, usage_scope

pytestmark = [pytest.mark.integration, requires_console]

TOKEN = "test-token-0123456789abcdef"
HEADERS = {"X-Console-Token": TOKEN, "X-Console-Request": "1"}
# Questions stopped in one run: before the fix the row of every one stopped at
# its first event was lost, and of about one in three stopped later.
STOPPED = 12


class _Unanswered:
    """A chain whose answer model has written one chunk and is waited for."""

    async def aquery_events(self, *_: Any, **__: Any) -> AsyncIterator[Any]:
        with usage_scope():
            record_llm_call("answer", "m", input_tokens=900, output_tokens=100)
            yield AnswerChunk(text="Vendor")
            await asyncio.Event().wait()

    async def aclose(self) -> None:
        return None


@asynccontextmanager
async def _console(
    root: Path, monkeypatch: pytest.MonkeyPatch, *, graceful_seconds: int = 5
) -> AsyncIterator[tuple[str, Callable[[], Awaitable[None]]]]:
    """The console over ``root`` on a port of its own: its address and what
    stops the server, as a signal does, and waits for its end."""
    import uvicorn

    from unified_kg_rag.application.cli.console.server import ConsoleOptions, create_app

    app = create_app(
        ConsoleOptions(
            workspace=root,
            cache_directory=root / "cache",
            web_directory=None,
            sample_questions=[],
            token=TOKEN,
        ),
        chain_factory=lambda _config: _Unanswered(),  # type: ignore[arg-type,return-value]
    )
    served = ServedPorts(monkeypatch)
    server = uvicorn.Server(
        uvicorn.Config(
            app,
            host="127.0.0.1",
            port=0,
            log_config=None,
            lifespan="on",
            timeout_graceful_shutdown=graceful_seconds,
        )
    )
    serving = served.serve(server.serve())

    async def stop() -> None:
        server.should_exit = True
        await asyncio.wait_for(asyncio.shield(serving), 60)

    try:
        yield f"http://127.0.0.1:{await served.port(serving)}", stop
    finally:
        await stop()


async def _read(url: str, until: str | None, reached: asyncio.Event) -> None:
    """Ask a question and leave (the connection closed) at its first event
    of kind ``until``; with ``None``, read on until the server ends it."""
    import httpx

    async with (
        httpx.AsyncClient(headers=HEADERS, timeout=60) as client,
        client.stream(
            "POST",
            f"{url}/api/ask",
            json={"query": "Who carries the units?", "search_strategy": "mix"},
        ) as response,
    ):
        assert response.status_code == 200
        async for line in response.aiter_lines():
            if '"kind": "chunk"' in line:
                reached.set()
            if until is not None and f'"kind": "{until}"' in line:
                return


def _recorded(root: Path) -> list[dict[str, Any]]:
    """The questions in the closed console's file."""
    (path,) = (root / "cache").rglob("console.sqlite3")
    store = ConsoleStore(path)
    try:
        return store.queries()
    finally:
        store.close()


def _assert_each_is_recorded_with_its_cost(rows: list[dict[str, Any]]) -> None:
    assert [row["outcome"] for row in rows] == ["stopped"] * STOPPED
    # A question stopped at its first event may not have called a model yet.
    assert {(row["usage"] or {}).get("input_tokens", 900) for row in rows} == {900}


@pytest.mark.parametrize("until", ["start", "chunk"])
async def test_every_question_its_reader_leaves_is_recorded(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, until: str
) -> None:
    # Regression: the history had no row for a question stopped at once (Stop
    # pressed as it starts), and none for some stopped mid-answer, so the
    # dashboard counted neither them nor their cost.
    async with _console(tmp_path, monkeypatch) as (url, _):
        for _ in range(STOPPED):
            await _read(url, until, asyncio.Event())
    _assert_each_is_recorded_with_its_cost(_recorded(tmp_path))


async def test_a_question_cut_by_the_server_stop_is_recorded(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Regression: uvicorn cancels what still runs at the end of its graceful
    # shutdown and closes the app at once; its store was closed before the
    # questions had written their rows.
    async with _console(tmp_path, monkeypatch, graceful_seconds=1) as (url, stop):
        reached = [asyncio.Event() for _ in range(STOPPED)]
        readers = [asyncio.create_task(_read(url, None, seen)) for seen in reached]
        await asyncio.wait_for(asyncio.gather(*(seen.wait() for seen in reached)), 60)
        await stop()
        await asyncio.gather(*readers, return_exceptions=True)
    _assert_each_is_recorded_with_its_cost(_recorded(tmp_path))
