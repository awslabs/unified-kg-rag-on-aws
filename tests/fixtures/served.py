# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""In-process uvicorn servers on a port they bind themselves.

A port picked free beforehand and bound by uvicorn later can be taken in
between, by another worker's port-0 bind or any outgoing connection on the
host. uvicorn then calls ``sys.exit(3)`` inside the serving task, and that
``SystemExit`` escapes the test through the event loop and leaves pytest's
state torn, failing the tests after it on the same worker (r12base-1). The
servers here are given port 0 and the test asks the port they bound, and a
server that exits before it listens fails its own test with an
``AssertionError``.

The subprocess servers do the same through a port file
(``tests/unit/test_observability.py``, ``_HTTP_SERVER``).
"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable
from typing import Any, TypeVar

import pytest

T = TypeVar("T")
# How long a server may take to listen: the start of the slowest app here
# (the console's lifespan) on a loaded runner, with a wide margin.
LISTEN_SECONDS = 30.0


class ServedPorts:
    """The ports the uvicorn servers started in one test bound.

    Patches ``uvicorn.Server.startup`` (for the test, through
    ``monkeypatch``) to record the port each server bound once it started,
    so a server the test builds itself and one a function under test builds
    (``run_mcp_server.serve_http``) are read the same way."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        import uvicorn

        self.ports: list[int] = []
        real_startup = uvicorn.Server.startup

        async def startup(server: Any, sockets: Any = None) -> None:
            await real_startup(server, sockets)
            if server.started:
                self.ports.extend(
                    {s.getsockname()[1] for srv in server.servers for s in srv.sockets}
                )

        monkeypatch.setattr(uvicorn.Server, "startup", startup)

    def serve(self, serving: Awaitable[T]) -> asyncio.Task[T]:
        """A task running ``serving`` (a server's ``serve()``) in which an
        exit (uvicorn's ``SystemExit`` when it cannot bind or start) is an
        ``AssertionError``: a failure of this test, not of the worker."""

        async def run() -> T:
            try:
                return await serving
            except SystemExit as exc:
                raise AssertionError(
                    f"the server exited before it served: SystemExit({exc.code!r})"
                ) from exc

        return asyncio.ensure_future(run())

    async def port(self, serving: asyncio.Task[Any]) -> int:
        """The port of the one server ``serving`` runs, once it listens; an
        ``AssertionError`` when it ends first (its ending, retrieved) or does
        not listen within :data:`LISTEN_SECONDS`."""
        loop = asyncio.get_running_loop()
        end = loop.time() + LISTEN_SECONDS
        while not self.ports:
            if serving.done():
                exc = serving.exception() if not serving.cancelled() else None
                raise AssertionError(f"the server ended before it listened: {exc!r}")
            if loop.time() > end:
                raise AssertionError(f"the server did not listen in {LISTEN_SECONDS} s")
            await asyncio.sleep(0.02)
        (port,) = self.ports
        return port
