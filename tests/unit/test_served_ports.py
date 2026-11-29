# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""``tests/fixtures/served.py``: an in-process server reports the port it
bound, and one that cannot bind fails its own test, not the worker."""

from __future__ import annotations

import asyncio
import socket

import pytest

from tests.fixtures.served import ServedPorts

pytestmark = pytest.mark.unit


async def _app(scope: dict, receive: object, send: object) -> None:
    return None


def _config(port: int) -> object:
    uvicorn = pytest.importorskip("uvicorn")
    return uvicorn.Config(
        _app, host="127.0.0.1", port=port, log_config=None, lifespan="off"
    )


def test_a_server_on_port_0_reports_the_port_it_bound(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    uvicorn = pytest.importorskip("uvicorn")
    served = ServedPorts(monkeypatch)

    async def run() -> int:
        server = uvicorn.Server(_config(0))
        serving = served.serve(server.serve())
        try:
            port = await served.port(serving)
            # The port is the server's: it accepts there.
            _, writer = await asyncio.open_connection("127.0.0.1", port)
            writer.close()
            await writer.wait_closed()
            return port
        finally:
            server.should_exit = True
            await serving

    assert asyncio.run(run()) > 0


def test_a_server_that_cannot_bind_fails_with_an_assertion_not_an_exit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # r12base-1: uvicorn's sys.exit(3) on a taken port escaped the test as
    # SystemExit and failed the tests after it on the worker.
    uvicorn = pytest.importorskip("uvicorn")
    served = ServedPorts(monkeypatch)
    with socket.socket() as taken:
        taken.bind(("127.0.0.1", 0))
        taken.listen(1)
        server = uvicorn.Server(_config(taken.getsockname()[1]))

        async def run() -> None:
            serving = served.serve(server.serve())
            try:
                await served.port(serving)
            finally:
                with pytest.raises(AssertionError, match=r"SystemExit\(3\)"):
                    await serving

        with pytest.raises(AssertionError, match="ended before it listened"):
            asyncio.run(run())
    assert served.ports == []
