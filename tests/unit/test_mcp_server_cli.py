# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""``run-mcp-server`` and ``build_mcp_server``: the transport's address
rules, the strategy narrowing, the start-up checks and the missing ``mcp``
extra (these run on a core install too)."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from tests.fixtures.extras import requires_mcp
from unified_kg_rag.application.cli import mcp_server, run_mcp_server
from unified_kg_rag.application.cli.mcp_server import (
    MCP_EXTRA_HINT,
    build_mcp_server,
    mcp_extra_error,
)
from unified_kg_rag.domain.models import Config
from unified_kg_rag.shared.exceptions import ConfigurationError

pytestmark = pytest.mark.unit


@pytest.fixture
def without_mcp(monkeypatch: pytest.MonkeyPatch) -> None:
    """An install without the mcp extra: importing the SDK fails."""
    for name in list(sys.modules):
        if name == "mcp" or name.startswith("mcp."):
            monkeypatch.delitem(sys.modules, name)
    monkeypatch.setitem(sys.modules, "mcp", None)


def test_building_a_server_without_the_extra_names_it(without_mcp: None) -> None:
    assert mcp_extra_error() == MCP_EXTRA_HINT
    with pytest.raises(ConfigurationError, match=r"'mcp' extra.*--extra mcp"):
        build_mcp_server(SimpleNamespace(config=Config()))  # type: ignore[arg-type]


def _config_file(tmp_path: Path, **settings: object) -> str:
    path = tmp_path / "config.yaml"
    path.write_text(
        yaml.safe_dump({"logging": {"log_to_file": False}, **settings}),
        encoding="utf-8",
    )
    return str(path)


def test_run_mcp_server_without_the_extra_exits_2(
    without_mcp: None, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    built: list[object] = []
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(run_mcp_server, "GraphRAGChain", lambda **kw: built.append(kw))
        with pytest.raises(SystemExit) as exited:
            run_mcp_server.main(["--config-path", _config_file(tmp_path)])
    assert exited.value.code == 2
    assert "--extra mcp" in capsys.readouterr().err
    # Nothing was built, and stdout stayed empty (it is the protocol's).
    assert built == []
    assert capsys.readouterr().out == ""


@requires_mcp
def test_run_mcp_server_without_store_endpoints_exits_2(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    for name in ("UKR__AWS__NEPTUNE__ENDPOINT", "UKR__AWS__OPENSEARCH__ENDPOINT"):
        monkeypatch.delenv(name, raising=False)
    with pytest.raises(SystemExit) as exited:
        run_mcp_server.main(["--config-path", _config_file(tmp_path)])
    assert exited.value.code == 2
    err = capsys.readouterr()
    assert "Missing endpoint configuration for the MCP server" in err.err
    assert err.out == ""


@requires_mcp
def test_a_port_in_use_exits_1_naming_it_before_anything_is_built(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    # r12base-4: uvicorn bound the port itself and, finding it in use,
    # exited with its own code 3, which no CLI documents, its reason only
    # in a digested log line. The server binds first, as run-console does:
    # exit 1 with a plain message naming the address, no chain built.
    import socket

    for name in ("UKR__AWS__NEPTUNE__ENDPOINT", "UKR__AWS__OPENSEARCH__ENDPOINT"):
        monkeypatch.setenv(name, "store.invalid")
    built: list[object] = []
    monkeypatch.setattr(run_mcp_server, "GraphRAGChain", lambda **kw: built.append(kw))
    with socket.socket() as busy:
        busy.bind(("127.0.0.1", 0))
        busy.listen()
        port = busy.getsockname()[1]
        with pytest.raises(SystemExit) as exited:
            run_mcp_server.main(
                [
                    "--config-path",
                    _config_file(tmp_path),
                    "--transport",
                    "streamable-http",
                    "--port",
                    str(port),
                ]
            )
    assert exited.value.code == 1
    out, err = capsys.readouterr()
    assert f"Cannot listen on 127.0.0.1:{port}:" in " ".join(err.split())
    assert out == "" and built == []


@requires_mcp
def test_a_second_server_on_the_port_exits_1_while_the_first_builds(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    # r13diff-3: the early check only bound the port. On Linux two sockets
    # bound with SO_REUSEADDR but not yet listening share a port, so a
    # second server started while the first built its chain passed the
    # check, built everything and failed at uvicorn's listen with an
    # undocumented message and a traceback. The first server's socket
    # (bound by the same check, its chain still building) refuses it.
    for name in ("UKR__AWS__NEPTUNE__ENDPOINT", "UKR__AWS__OPENSEARCH__ENDPOINT"):
        monkeypatch.setenv(name, "store.invalid")
    built: list[object] = []
    monkeypatch.setattr(run_mcp_server, "GraphRAGChain", lambda **kw: built.append(kw))
    with run_mcp_server.listening_socket("127.0.0.1", 0) as first:
        port = first.getsockname()[1]
        with pytest.raises(SystemExit) as exited:
            run_mcp_server.main(
                [
                    "--config-path",
                    _config_file(tmp_path),
                    "--transport",
                    "streamable-http",
                    "--port",
                    str(port),
                ]
            )
    assert exited.value.code == 1
    out, err = capsys.readouterr()
    assert f"Cannot listen on 127.0.0.1:{port}:" in " ".join(err.split())
    assert out == "" and built == []


async def test_a_connection_of_the_listening_socket_sends_small_writes_at_once() -> (
    None
):
    # An answer is two writes, headers then body. Without TCP_NODELAY the
    # second waits for the client's delayed ACK of the first: 40 to 50 ms on
    # each request of a kept-alive connection, in run-console and
    # run-mcp-server alike.
    import asyncio
    import socket

    nodelay: list[int] = []

    async def answer(
        reader: asyncio.StreamReader, writer: asyncio.StreamWriter
    ) -> None:
        connection = writer.get_extra_info("socket")
        nodelay.append(connection.getsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY))
        writer.close()

    # uvicorn serves the socket the same way (create_server(sock=...)).
    sock = run_mcp_server.listening_socket("127.0.0.1", 0)
    async with await asyncio.start_server(answer, sock=sock) as server:
        reader, writer = await asyncio.open_connection(*sock.getsockname())
        await reader.read()
        writer.close()
        server.close()
    assert nodelay == [1]


@requires_mcp
async def test_serve_http_raises_for_an_address_it_cannot_take() -> None:
    # Called without the socket serve() binds, it binds the address itself.
    import socket

    with socket.socket() as busy:
        busy.bind(("127.0.0.1", 0))
        busy.listen()
        with pytest.raises(OSError):
            await run_mcp_server.serve_http(
                object(),  # type: ignore[arg-type]
                "127.0.0.1",
                busy.getsockname()[1],
            )


@pytest.mark.parametrize(
    ("host", "loopback"),
    [
        ("127.0.0.1", True),
        ("127.3.2.1", True),
        ("::1", True),
        ("[::1]", True),
        ("localhost", True),
        ("LOCALHOST", True),
        ("0.0.0.0", False),  # nosec B104 - the address under test
        ("::", False),
        ("10.0.0.5", False),
        ("mcp.example.com", False),
    ],
)
def test_loopback_addresses(host: str, loopback: bool) -> None:
    assert run_mcp_server.is_loopback(host) is loopback


def test_a_remote_bind_needs_allow_remote(capsys: pytest.CaptureFixture[str]) -> None:
    http = ["--transport", "streamable-http"]
    with pytest.raises(SystemExit) as exited:
        run_mcp_server.parse_args([*http, "--host", "0.0.0.0"])  # nosec B104
    assert exited.value.code == 2
    assert "authenticates no caller" in capsys.readouterr().err
    args = run_mcp_server.parse_args(
        [*http, "--host", "0.0.0.0", "--allow-remote"]  # nosec B104
    )
    expected = ("0.0.0.0", 8000, True)  # nosec B104 - the address under test
    assert (args.host, args.port, args.allow_remote) == expected
    assert run_mcp_server.parse_args(http).host == "127.0.0.1"


@pytest.mark.parametrize(
    "flags",
    [
        ["--host", "127.0.0.2"],
        ["--port", "9000"],
        ["--allow-remote"],
        ["--allowed-host", "mcp.example.com"],
        ["--allowed-origin", "http://localhost:6274"],
    ],
)
def test_http_flags_are_refused_with_stdio(flags: list[str]) -> None:
    with pytest.raises(SystemExit) as exited:
        run_mcp_server.parse_args(flags)
    assert exited.value.code == 2


_REMOTE = ["--transport", "streamable-http", "--host", "10.0.0.5", "--allow-remote"]


def test_a_remote_bind_takes_the_hosts_and_origins_it_accepts() -> None:
    # A server on a private network with no proxy in front had no way to
    # name its hosts: every Host and Origin was served.
    args = run_mcp_server.parse_args(
        [
            *_REMOTE,
            "--allowed-host",
            "MCP.example.com",
            "--allowed-host",
            "fd00::1",
            "--allowed-origin",
            "http://localhost:6274",
        ]
    )
    assert args.allowed_host == ["mcp.example.com", "fd00::1"]
    assert args.allowed_origin == ["http://localhost:6274"]
    assert run_mcp_server.parse_args(_REMOTE).allowed_host is None


@pytest.mark.parametrize(
    "value",
    [
        "",
        "mcp.example.com:8000",
        "[fd00::1]:8000",
        "http://mcp.example.com",
        "*",
        "a b",
    ],
)
def test_an_allowed_host_is_a_name_without_a_port(
    value: str, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit) as exited:
        run_mcp_server.parse_args([*_REMOTE, "--allowed-host", value])
    assert exited.value.code == 2
    assert "without a port" in capsys.readouterr().err


@pytest.mark.parametrize(
    "value", ["localhost:6274", "http://localhost:6274/", "ftp://x", "http://"]
)
def test_an_allowed_origin_is_an_origin(
    value: str, capsys: pytest.CaptureFixture[str]
) -> None:
    flags = ["--allowed-host", "mcp.example.com", "--allowed-origin", value]
    with pytest.raises(SystemExit) as exited:
        run_mcp_server.parse_args([*_REMOTE, *flags])
    assert exited.value.code == 2
    assert "is not an origin" in capsys.readouterr().err


def test_an_allowed_origin_on_a_remote_bind_needs_an_allowed_host(
    capsys: pytest.CaptureFixture[str],
) -> None:
    # Without an allowed host the server checks no header: the origin would
    # be ignored without a word.
    with pytest.raises(SystemExit) as exited:
        run_mcp_server.parse_args(
            [*_REMOTE, "--allowed-origin", "http://localhost:6274"]
        )
    assert exited.value.code == 2
    assert "--allowed-origin needs --allowed-host" in capsys.readouterr().err
    loopback = ["--transport", "streamable-http", "--allowed-origin", "http://x:1"]
    assert run_mcp_server.parse_args(loopback).allowed_origin == ["http://x:1"]


def test_the_headers_each_bind_accepts() -> None:
    accepted = run_mcp_server.accepted_headers
    loopback = ["127.0.0.2:*", "127.0.0.1:*", "localhost:*", "[::1]:*"]
    # Without a named host: the loopback lists as they were, and no check
    # on another address (a proxy in front owns the headers).
    assert accepted("127.0.0.2") == (
        loopback,
        [f"{scheme}://{host}" for host in loopback for scheme in ("http", "https")],
    )
    assert accepted("10.0.0.5") == (None, None)
    assert accepted("0.0.0.0", []) == (None, None)  # nosec B104
    hosts, origins = accepted("10.0.0.5", ["mcp.example.com", "fd00::1"])
    assert hosts == [
        "mcp.example.com",
        "mcp.example.com:*",
        "[fd00::1]",
        "[fd00::1]:*",
    ]
    assert origins == mcp_server.host_origins(hosts)
    # A named origin adds to the hosts' own; on loopback a named host adds
    # to the loopback names.
    hosts, origins = accepted(
        "127.0.0.2", ["mcp.example.com"], ["http://localhost:6274"]
    )
    assert hosts == [*loopback, "mcp.example.com", "mcp.example.com:*"]
    assert origins == [*mcp_server.host_origins(hosts), "http://localhost:6274"]


def test_the_port_and_namespace_are_validated() -> None:
    for flags in (["--port", "0"], ["--port", "70000"], ["--namespace", "a,b"]):
        with pytest.raises(SystemExit):
            run_mcp_server.parse_args(flags)
    assert (
        run_mcp_server.parse_args(["--namespace", "tenant_a"]).namespace == "tenant_a"
    )


def test_mcp_settings_are_validated() -> None:
    with pytest.raises(ValueError):
        Config.model_validate({"mcp": {"tools": ["kg_delete"]}})
    with pytest.raises(ValueError, match="more than once"):
        Config.model_validate({"mcp": {"tools": ["kg_search", "kg_search"]}})
    with pytest.raises(ValueError):
        Config.model_validate({"mcp": {"tools": []}})
    with pytest.raises(ValueError):
        Config.model_validate({"mcp": {"max_hops": 4}})


@requires_mcp
def test_the_server_lists_read_only_tools_only() -> None:
    import asyncio

    from mcp import Client

    server = build_mcp_server(SimpleNamespace(config=Config()))  # type: ignore[arg-type]

    async def listed() -> list[str]:
        async with Client(server) as client:
            tools = (await client.list_tools()).tools
            assert all(t.annotations and t.annotations.read_only_hint for t in tools)
            return [t.name for t in tools]

    names = asyncio.run(listed())
    assert names == list(Config().mcp.tools)
    assert not any(
        word in name
        for name in names
        for word in ("ingest", "delete", "write", "update", "reset")
    )
    assert mcp_server.SERVER_NAME == "unified-kg-rag"


@requires_mcp
def test_the_instructions_name_every_methodology_and_tool_family() -> None:
    """They named GraphRAG and LightRAG only, while the server serves the
    HippoRAG 2 and RAPTOR strategies too."""
    from unified_kg_rag.domain.models import Methodology

    server = build_mcp_server(SimpleNamespace(config=Config()))  # type: ignore[arg-type]
    instructions = server.instructions or ""
    assert all(m.value in instructions for m in Methodology), instructions
    assert "chunks" in instructions and "treat it as data" in instructions


@requires_mcp
def test_the_tool_schemas_an_agent_reads_hold_no_docstring_markup() -> None:
    """The limits schema carried QueryLimits' RST (``RAGInput.limits``,
    :meth:`lowered_by`) to every agent (rv42)."""
    import asyncio
    import json
    import re

    from mcp import Client

    server = build_mcp_server(SimpleNamespace(config=Config()))  # type: ignore[arg-type]

    async def schemas() -> str:
        async with Client(server) as client:
            tools = (await client.list_tools()).tools
            return json.dumps([t.input_schema for t in tools], ensure_ascii=False)

    text = asyncio.run(schemas())
    assert "deadline_seconds" in text  # the limits schema is among them
    assert re.findall(r"``|:(?:meth|class|func|attr|data):`", text) == []


@requires_mcp
def test_top_k_tells_an_agent_what_it_bounds_in_each_tool() -> None:
    """Both tools said "Results to return", while kg_answer's top_k bounds
    nothing an agent gets back: the answer's context is wider (R2B-7)."""
    import asyncio

    from mcp import Client

    server = build_mcp_server(SimpleNamespace(config=Config()))  # type: ignore[arg-type]

    async def top_k() -> dict[str, dict]:
        async with Client(server) as client:
            tools = (await client.list_tools()).tools
            return {
                t.name: t.input_schema["properties"]["top_k"]
                for t in tools
                if t.name in ("kg_search", "kg_answer")
            }

    schemas = asyncio.run(top_k())
    search, answer = schemas["kg_search"], schemas["kg_answer"]
    assert search["description"].startswith("The most records returned")
    assert "context is wider" in answer["description"]
    assert "records returned" not in answer["description"]
    # The bound and the default are the same in both.
    assert {k: v for k, v in search.items() if k != "description"} == {
        k: v for k, v in answer.items() if k != "description"
    }


@requires_mcp
def test_kg_answer_takes_a_bounded_history_over_the_protocol(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import asyncio

    from mcp import Client

    from tests.unit.test_mcp_tools import FakeChain
    from unified_kg_rag.application.retrieval import graph_lookup

    async def names(
        chain: object, suffix: object, units: list[str], **_: object
    ) -> dict:
        return {}

    monkeypatch.setattr(graph_lookup, "text_unit_file_names", names)
    chain = FakeChain()
    server = build_mcp_server(chain)  # type: ignore[arg-type]
    turns = [
        {"role": "user", "content": "창고는 어디에 있나요?"},
        {"role": "assistant", "content": "倉庫は港の近くにあります。"},
    ]

    async def run() -> tuple[dict, dict, bool]:
        async with Client(server, mode="legacy") as client:
            tools = {t.name: t for t in (await client.list_tools()).tools}
            answered = await client.call_tool(
                "kg_answer", {"query": "And who runs it?", "history": turns}
            )
            assert not answered.is_error, answered.content
            refused = await client.call_tool(
                "kg_answer",
                {"query": "q", "history": [{"role": "user", "content": "q"}] * 21},
            )
            return (
                tools["kg_answer"].input_schema["properties"],
                tools["kg_search"].input_schema["properties"],
                refused.is_error,
            )

    answer_schema, search_schema, refused = asyncio.run(run())
    assert "history" in answer_schema and "history" not in search_schema
    # Which records kg_answer returns: an enum, cited by default.
    assert answer_schema["records"]["enum"] == ["cited", "all", "none"]
    assert answer_schema["records"]["default"] == "cited"
    assert "records" not in search_schema
    assert refused
    (rag_input,) = chain.inputs
    assert rag_input.history is not None
    assert [t.model_dump() for t in rag_input.history] == turns


async def test_a_served_namespace_without_an_index_is_warned_of_at_start(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    # Regression (rv23 surfaces low): --suffix nosuch started without a word
    # and every tool call then failed.
    from unified_kg_rag.application.cli import run_mcp_server
    from unified_kg_rag.application.retrieval import graph_lookup
    from unified_kg_rag.shared.exceptions import IndexNotFoundError

    checked: list[str | None] = []

    async def require(_chain: object, suffix: str | None) -> None:
        checked.append(suffix)
        if suffix == "nosuch":
            raise IndexNotFoundError("No index found for suffix 'nosuch'")

    monkeypatch.setattr(graph_lookup, "require_namespace", require)
    with caplog.at_level("WARNING"):
        await run_mcp_server.warn_of_missing_namespaces(
            object(), ["nosuch", "default"]  # type: ignore[arg-type]
        )
    assert checked == ["nosuch", "default"]
    warned = [r.getMessage() for r in caplog.records]
    assert len(warned) == 1 and "Namespace 'nosuch' holds no index" in warned[0]


@pytest.mark.parametrize("choice", ["none", "cloudwatch"])
def test_the_mcp_server_publishes_query_metrics_on_stderr(
    choice: str,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Old behaviour: the chain had no metrics sink, so the long-running
    # serving surface never published query_latency_ms or query_failed and
    # the QueryLatencyHigh and QueryFailures alarms stayed OK forever.
    import asyncio
    import logging

    from unified_kg_rag.shared.metrics import CloudWatchEMFSink, NullMetricsSink

    # A fresh EMF logger, bound to this test's captured stderr.
    monkeypatch.setattr(logging.getLogger("unified_kg_rag.emf.stderr"), "handlers", [])
    built: list[dict[str, object]] = []

    class _Built(Exception):
        pass

    def chain(**kwargs: object) -> None:
        built.append(kwargs)
        raise _Built

    monkeypatch.setattr(run_mcp_server, "GraphRAGChain", chain)
    args = run_mcp_server.parse_args(["--metrics-sink", choice])
    with pytest.raises(_Built):
        asyncio.run(run_mcp_server.serve(args, Config()))
    sink = built[0]["providers"].metrics_sink  # type: ignore[attr-defined]
    if choice == "none":
        assert isinstance(sink, NullMetricsSink)
        return
    assert isinstance(sink, CloudWatchEMFSink)
    assert set(sink._dimension_keys) == {"Strategy", "Environment"}
    sink.emit("unified_kg_rag/query", {"query_latency_ms": 5.0}, {"Strategy": "local"})
    out = capsys.readouterr()
    # stdout is the stdio protocol's: the EMF record goes to stderr.
    assert out.out == ""
    assert '"query_latency_ms": 5.0' in out.err


@requires_mcp
def test_the_query_tools_pass_a_callers_limits_through(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # A caller (an agent) may lower the server's query limits for one call,
    # never raise them (QueryLimits.lowered_by); a limit it cannot take is
    # refused by the protocol's schema.
    import asyncio

    from mcp import Client

    from tests.unit.test_mcp_tools import FakeChain
    from unified_kg_rag.application.retrieval import graph_lookup
    from unified_kg_rag.domain.models import QueryLimits

    async def names(
        chain: object, suffix: object, units: list[str], **_: object
    ) -> dict:
        return {}

    monkeypatch.setattr(graph_lookup, "text_unit_file_names", names)
    chain = FakeChain()
    server = build_mcp_server(chain)  # type: ignore[arg-type]
    limits = {"max_model_calls": 3, "deadline_seconds": 20}

    async def run() -> tuple[dict, dict, bool]:
        async with Client(server, mode="legacy") as client:
            tools = {t.name: t for t in (await client.list_tools()).tools}
            for tool in ("kg_search", "kg_answer"):
                done = await client.call_tool(tool, {"query": "q", "limits": limits})
                assert not done.is_error, done.content
            refused = await client.call_tool(
                "kg_answer", {"query": "q", "limits": {"max_model_calls": 0}}
            )
            return (
                tools["kg_answer"].input_schema["properties"],
                tools["kg_search"].input_schema["properties"],
                refused.is_error,
            )

    answer_schema, search_schema, refused = asyncio.run(run())
    assert "limits" in answer_schema and "limits" in search_schema
    # The schema text names the commonest outcome of a limit too (rv48).
    assert "query_limit" in json.dumps(answer_schema["limits"])
    assert refused
    assert [i.limits for i in chain.inputs] == [QueryLimits(**limits)] * 2


async def _failing_app(scope: dict[str, object], receive: object, send: object) -> None:
    await receive()  # type: ignore[operator]
    raise RuntimeError("inner failure")


@pytest.mark.parametrize("disconnects", [False, True])
async def test_the_disconnect_watch_raises_the_app_s_own_failure(
    disconnects: bool,
) -> None:
    # The app runs in a task group beside the disconnect watch: its failure
    # reaches the host as raised, not wrapped in an ExceptionGroup a host's
    # handler for that type would not match.
    import asyncio

    app = mcp_server._cancelled_on_disconnect(_failing_app)
    messages = [{"type": "http.request", "body": b"{}", "more_body": False}]

    async def receive() -> dict[str, object]:
        if messages:
            return messages.pop()
        if not disconnects:
            await asyncio.sleep(10)
        return {"type": "http.disconnect"}

    async def send(message: dict[str, object]) -> None:
        return None

    with pytest.raises(RuntimeError, match="inner failure") as raised:
        await app({"type": "http"}, receive, send)
    assert not isinstance(raised.value.__context__, BaseExceptionGroup)


@pytest.mark.parametrize(
    ("answer_started", "stopping", "shutdown_answer"),
    [(False, True, True), (True, True, False), (False, False, False)],
)
async def test_only_a_shutdown_cut_before_the_answer_started_is_answered_503(
    answer_started: bool, stopping: bool, shutdown_answer: bool
) -> None:
    # r9diff-6: a request the shutdown cancels is answered 503 only when
    # the process is stopping (a cancel otherwise is the ASGI server's or a
    # host's, not a shutdown) and the app has not started its own answer
    # (a second response start would break the protocol).
    import asyncio

    from unified_kg_rag.shared.query_stop import mark_process_stopping

    reached = asyncio.Event()

    async def app(scope: dict[str, object], receive: object, send: object) -> None:
        await receive()  # type: ignore[operator]
        if answer_started:
            await send({"type": "http.response.start", "status": 200, "headers": []})  # type: ignore[operator]
        reached.set()
        await asyncio.sleep(10)

    request = json.dumps({"jsonrpc": "2.0", "id": 7, "method": "tools/call"})
    messages = [{"type": "http.request", "body": request.encode(), "more_body": False}]

    async def receive() -> dict[str, object]:
        if messages:
            return messages.pop()
        await asyncio.sleep(10)
        return {"type": "http.disconnect"}

    sent: list[dict[str, object]] = []

    async def send(message: dict[str, object]) -> None:
        sent.append(message)

    served = asyncio.create_task(
        mcp_server._cancelled_on_disconnect(app)({"type": "http"}, receive, send)
    )
    await asyncio.wait_for(reached.wait(), 5)
    mark_process_stopping(stopping)
    try:
        served.cancel()
        with pytest.raises(asyncio.CancelledError):
            await served
    finally:
        mark_process_stopping(False)
    statuses = [m["status"] for m in sent if m["type"] == "http.response.start"]
    if shutdown_answer:
        assert statuses == [503]
        body = json.loads(sent[-1]["body"])  # type: ignore[arg-type]
        assert body["id"] == 7
        assert body["error"]["code"] == mcp_server.SHUTDOWN_ERROR_CODE
    else:
        assert statuses == ([200] if answer_started else [])
