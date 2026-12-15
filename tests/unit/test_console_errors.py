# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""The console API's error contract: every error of the package answers
with the class every surface names it by (``error_class``) and the HTTP
status of that class, a request the console refuses is ``invalid_argument``
and an unreachable store a 503 ``store_unreachable``, not a bare 500."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import pytest
import yaml

from tests.fixtures.console_demo import requires_console
from unified_kg_rag.shared.exceptions import (
    INTERNAL_ERROR_MESSAGE,
    ConfigurationError,
    ErrorClass,
    IndexNotFoundError,
    InvalidArgumentError,
    InvalidFilterError,
    MethodologyNotIndexedError,
    ModelUnreachableError,
    PipelineExecutionError,
    QueryTimeoutError,
    StoreConfigurationError,
    StoreConnectionError,
)

pytestmark = [pytest.mark.unit, requires_console]

HEADERS = {"X-Console-Request": "1"}
REPOSITORY = Path(__file__).resolve().parents[2]


def _client(tmp_path: Path, config_path: Path | None = None) -> Any:
    from fastapi.testclient import TestClient

    from unified_kg_rag.application.cli.console.server import ConsoleOptions, create_app

    options = ConsoleOptions(
        workspace=tmp_path,
        cache_directory=tmp_path / "cache",
        config_path=config_path,
    )
    return TestClient(
        create_app(options),
        base_url="http://127.0.0.1",
        raise_server_exceptions=False,
    )


@pytest.mark.parametrize(
    ("error", "status", "code", "error_class"),
    [
        (InvalidFilterError("Filter 'x' has no value"), 400, "invalid_filter", None),
        (InvalidArgumentError("choose a strategy"), 400, "invalid", "invalid_argument"),
        (MethodologyNotIndexedError("holds graphrag only"), 404, "not_indexed", None),
        (IndexNotFoundError("No indices found"), 404, "index_not_found", None),
        (ConfigurationError("no region"), 400, "configuration", None),
        (StoreConfigurationError("mapping refused"), 400, "configuration", None),
        (QueryTimeoutError("past", timeout_seconds=1.0), 504, "timeout", None),
        (StoreConnectionError("no route"), 503, "store_unreachable", None),
        (ModelUnreachableError("refused"), 503, "model_unreachable", None),
        (PipelineExecutionError("broke"), 500, "failure", None),
        (RuntimeError("unexpected"), 500, "failure", None),
    ],
    ids=lambda value: type(value).__name__ if isinstance(value, Exception) else None,
)
def test_an_error_answers_with_its_class_and_the_class_s_status(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    error: Exception,
    status: int,
    code: str,
    error_class: str | None,
) -> None:
    # Regression (rv25): only the console's own refusals, ConfigurationError
    # and DataProcessingError had a handler: a StoreConnectionError was a
    # plain-text 500, and a plain ConfigurationError "invalid_argument".
    client = _client(tmp_path)

    async def raises(*_: Any, **__: Any) -> Any:
        raise error

    monkeypatch.setattr(client.app.state.console.ask, "held_methodologies", raises)
    response = client.get("/api/namespace/methodologies")
    assert response.status_code == status, response.text
    body = response.json()
    assert body["code"] == code
    assert body["error_class"] == (error_class or code)
    # An unexpected error's own text (a provider's, an endpoint, ARNs) stays
    # in the server log, as MCP keeps it.
    # Named by its type, as the CLIs name it (imp A2-9).
    shown = (
        f"{type(error).__name__}: {INTERNAL_ERROR_MESSAGE}"
        if code == "failure"
        else str(error)
    )
    assert body["error"] == shown


@pytest.mark.parametrize("error_type", [PipelineExecutionError, RuntimeError])
def test_an_unexpected_error_is_logged_by_its_class_never_its_text(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    error_type: type[Exception],
) -> None:
    """The page shows an unexpected error masked, so the server log is the
    one place that says what failed: its class at ERROR, its text not."""
    import logging

    client = _client(tmp_path)
    text = "arn:aws:iam::111111111111:role/SECRET-ROLE-MARKER"

    async def raises(*_: Any, **__: Any) -> Any:
        raise error_type(text)

    monkeypatch.setattr(client.app.state.console.ask, "held_methodologies", raises)
    with caplog.at_level(logging.INFO):
        response = client.get("/api/namespace/methodologies")
    assert response.status_code == 500
    errors = [r for r in caplog.records if r.levelno >= logging.ERROR]
    assert any(error_type.__name__ in r.getMessage() for r in errors), [
        r.getMessage() for r in caplog.records
    ]
    assert all("SECRET-ROLE-MARKER" not in r.getMessage() for r in caplog.records)


def test_every_error_class_has_a_status() -> None:
    from unified_kg_rag.application.cli.console.server import HTTP_STATUS

    assert set(HTTP_STATUS) == set(ErrorClass)


def test_the_console_s_own_refusals_are_invalid_arguments(tmp_path: Path) -> None:
    # A request value the console refuses is the caller's to change, as
    # every surface names it: not "configuration".
    client = _client(tmp_path)
    for refused in (
        client.get("/api/strategies", params={"namespace": "../x"}),
        client.post(
            "/api/jobs/evaluate",
            json={"dataset": "workspace:none.json", "strategies": []},
            headers=HEADERS,
        ),
        client.get("/api/graphs/data", params={"ref": "nowhere:x"}),
    ):
        assert 400 <= refused.status_code < 500, refused.text
        assert refused.json()["error_class"] == "invalid_argument", refused.text


@pytest.mark.integration
def test_an_unreachable_store_is_a_503_store_unreachable(tmp_path: Path) -> None:
    # The architecture probe: the stores on a closed port answered a
    # plain-text "Internal Server Error".
    data = yaml.safe_load((REPOSITORY / "docker" / "config.local.yaml").read_text())
    data["providers"]["doc_status"] = {"enabled": False}
    data["aws"] = {"opensearch": {"port": 1}, "neptune": {"port": 1}}
    config = tmp_path / "down.yaml"
    config.write_text(yaml.safe_dump(data))
    response = _client(tmp_path, config).get("/api/namespace/methodologies")
    assert response.status_code == 503, response.text
    assert response.json()["error_class"] == "store_unreachable"


def test_the_ask_request_s_top_k_bound_is_the_served_one(tmp_path: Path) -> None:
    # One bound for the served surfaces (rv25: the console's 100 was a
    # literal of its own), and the page reads it from the status.
    from pydantic import ValidationError

    from unified_kg_rag.application.cli.console.ask import AskRequest
    from unified_kg_rag.domain.models.config import McpServerConfig
    from unified_kg_rag.domain.models.retrieval import MAX_SERVED_TOP_K

    assert AskRequest(query="q", top_k=MAX_SERVED_TOP_K).top_k == MAX_SERVED_TOP_K
    for refused in (
        lambda: AskRequest(query="q", top_k=MAX_SERVED_TOP_K + 1),
        lambda: McpServerConfig(max_top_k=MAX_SERVED_TOP_K + 1),
    ):
        with pytest.raises(ValidationError):
            refused()
    assert _client(tmp_path).get("/api/status").json()["max_top_k"] == MAX_SERVED_TOP_K


_UVICORN_SCRIPT = """
import http.client, logging, socket, sys, threading, time
from pathlib import Path

import uvicorn

from unified_kg_rag.application.cli.console.server import ConsoleOptions, create_app

logging.basicConfig(level=logging.INFO, stream=sys.stderr)
root = Path(sys.argv[1])
app = create_app(
    ConsoleOptions(workspace=root, cache_directory=root / "cache", config_path=None)
)


async def boom() -> None:
    raise RuntimeError("ValidationException: prompt tail MARKER 가젯 arn:aws:x")


app.add_api_route("/api/boom", boom)
app.router.routes.insert(0, app.router.routes.pop())
sock = socket.socket()
sock.bind(("127.0.0.1", 0))
server = uvicorn.Server(
    uvicorn.Config(app, log_level="info", access_log=False, lifespan="on")
)
thread = threading.Thread(target=server.run, kwargs={"sockets": [sock]})
thread.start()
while not server.started:
    time.sleep(0.05)
connection = http.client.HTTPConnection("127.0.0.1", sock.getsockname()[1])
connection.request("GET", "/api/boom", headers={"Host": "127.0.0.1"})
response = connection.getresponse()
print(response.status, response.read().decode())
server.should_exit = True
thread.join()
"""


@pytest.mark.timeout(60)
def test_an_unhandled_error_is_logged_once_without_its_text_under_uvicorn(
    tmp_path: Path,
) -> None:
    # Regression (rv28): Starlette re-raises after an Exception handler, so
    # uvicorn logged the raw text and traceback at ERROR, past log_failure.
    import subprocess
    import sys

    done = subprocess.run(  # noqa: S603 - this interpreter, a fixed script
        [sys.executable, "-c", _UVICORN_SCRIPT, str(tmp_path)],
        capture_output=True,
        text=True,
        timeout=50,
        check=False,
    )
    assert done.returncode == 0, done.stderr
    status, _, body = done.stdout.strip().partition(" ")
    assert status == "500"
    assert "MARKER" not in body and INTERNAL_ERROR_MESSAGE in body
    assert "MARKER" not in done.stderr and "arn:aws" not in done.stderr
    # Locatable at INFO: the type, a digest and the raising frame.
    assert "Console request failed: RuntimeError (len=" in done.stderr
    assert "test_console_errors" not in done.stderr
    assert "<string>:" in done.stderr
    assert done.stderr.count("Console request failed") == 1
    assert "Traceback" not in done.stderr


async def test_an_error_after_the_response_started_is_logged_once_and_not_answered(
    caplog: pytest.LogCaptureFixture,
) -> None:
    # The catch-all's other branch: an error raised mid-stream (an SSE
    # answer) cannot be answered with a 500, the response has started: it
    # is logged once, masked, and the client gets the truncated response.
    from unified_kg_rag.application.cli.console.server import _ContainUnexpected

    sent: list[dict[str, Any]] = []

    async def streaming(_scope: Any, _receive: Any, send: Any) -> None:
        await send({"type": "http.response.start", "status": 200, "headers": []})
        await send(
            {"type": "http.response.body", "body": b"data: 1\n\n", "more_body": True}
        )
        raise RuntimeError("MARKER provider reply mid-stream")

    async def send(message: dict[str, Any]) -> None:
        sent.append(message)

    async def receive() -> dict[str, Any]:
        return {"type": "http.request"}

    with caplog.at_level(logging.INFO):
        await _ContainUnexpected(streaming)({"type": "http"}, receive, send)
    assert [m["type"] for m in sent] == ["http.response.start", "http.response.body"]
    failed = [r.getMessage() for r in caplog.records if r.levelno >= logging.ERROR]
    assert len(failed) == 1 and failed[0].startswith(
        "Console request failed: RuntimeError"
    )
    assert all(
        "MARKER" not in r.getMessage()
        for r in caplog.records
        if r.levelno >= logging.INFO
    )


def test_a_job_s_record_carries_its_usd_for_the_job_card(tmp_path: Path) -> None:
    """The Ingest job card showed no USD, the Dashboard priced only
    evaluations (rv42): jobs/{id} prices an ingestion as the dashboard does."""
    from unified_kg_rag.application.cli.console.store import ConsoleStore

    config = tmp_path / "config.yaml"
    config.write_text(
        "models:\n  prices:\n    m:\n      input_per_million_tokens: 3\n"
        "      output_per_million_tokens: 15\n"
    )
    counts = {"llm_calls": 2, "input_tokens": 2000, "output_tokens": 200}
    store = ConsoleStore(tmp_path / "cache" / "console" / "console.sqlite3")
    store.save_job(
        {
            "id": "j1",
            "kind": "ingest",
            "namespace": "default",
            "created": 1.0,
            "started": 1.0,
            "ended": 2.0,
            "status": "succeeded",
            "result": {"token_usage": {**counts, "by_model": {"m": counts}}},
        }
    )
    store.close()
    job = _client(tmp_path, config).get("/api/jobs/j1", headers=HEADERS)
    assert job.status_code == 200, job.text
    assert job.json()["cost_usd"] == pytest.approx((2000 * 3 + 200 * 15) / 1e6)


@requires_console
def test_the_unused_methodologies_route_is_gone(tmp_path: Path) -> None:
    # Decision D14: GET /api/methodologies had no client call (Settings reads
    # config/schema, the namespace view namespace/methodologies).
    client = _client(tmp_path)
    assert client.get("/api/methodologies").status_code == 404
    routes = {getattr(r, "path", None) for r in client.app.routes}
    assert "/api/methodologies" not in routes
    assert "/api/namespace/methodologies" in routes
