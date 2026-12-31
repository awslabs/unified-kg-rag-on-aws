# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""``run-console``: loopback by default, a remote address only when asked,
the console extra checked first, the address printed once it is bound."""

from __future__ import annotations

import json
import signal
import socket
import sys
from pathlib import Path
from typing import Any

import pytest

from tests.fixtures.console_demo import requires_console
from unified_kg_rag.application.cli import run_console
from unified_kg_rag.application.cli.conventions import (
    SERVER_GRACEFUL_SHUTDOWN_SECONDS,
    host_without_port,
)

pytestmark = pytest.mark.unit

# The wildcard address, refused without --allow-remote (never bound here).
ALL_INTERFACES = ".".join(["0"] * 4)


@pytest.mark.parametrize(
    ("host", "loopback"),
    [
        ("127.0.0.1", True),
        ("localhost", True),
        ("::1", True),
        ("[::1]", True),
        ("127.0.0.2", True),
        (ALL_INTERFACES, False),
        ("192.168.1.5", False),
        ("example.org", False),
    ],
)
def test_loopback_addresses(host: str, loopback: bool) -> None:
    assert run_console.is_loopback(host) is loopback


@pytest.mark.parametrize(
    ("header", "host"),
    [
        ("127.0.0.1:8501", "127.0.0.1"),
        ("127.0.0.2", "127.0.0.2"),
        ("[::1]:8501", "[::1]"),
        ("[::1]", "[::1]"),
        ("LOCALHOST:8501", "localhost"),
        ("::1", "::1"),
    ],
)
def test_the_host_header_loses_only_its_port(header: str, host: str) -> None:
    assert host_without_port(header) == host


def test_the_default_host_is_loopback() -> None:
    args = run_console._build_parser().parse_args([])
    assert args.host == "127.0.0.1" and not args.allow_remote and args.port == 8501


def test_another_address_needs_allow_remote(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    # Checked after the extra (a core install names the extra first).
    monkeypatch.setattr(run_console, "missing_extra", lambda: [])
    with pytest.raises(SystemExit) as exc:
        run_console.main(["--host", ALL_INTERFACES])
    assert exc.value.code == 2
    assert "--allow-remote" in capsys.readouterr().err


def test_a_missing_extra_is_named(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(run_console, "missing_extra", lambda: ["fastapi"])
    with pytest.raises(SystemExit) as exc:
        run_console.main(["--output-format", "json"])
    assert exc.value.code == 2
    status = json.loads(capsys.readouterr().out)
    assert (
        status["exit_code"] == 2
        and "uv sync --inexact --extra console" in status["error"]
    )
    assert (status["status"], status["error_type"]) == ("failed", "UsageError")


def test_a_missing_workspace_is_a_usage_error(tmp_path: Path) -> None:
    with pytest.raises(SystemExit) as exc:
        run_console.main(["--source-directory", str(tmp_path / "nope")])
    assert exc.value.code == 2


def test_a_chosen_token_must_be_long_enough(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(run_console.TOKEN_ENV, "short")
    with pytest.raises(SystemExit) as exc:
        run_console.access_token()
    assert exc.value.code == 2
    monkeypatch.setenv(run_console.TOKEN_ENV, "x" * 20)
    assert run_console.access_token() == "x" * 20
    monkeypatch.delenv(run_console.TOKEN_ENV)
    assert run_console.access_token() != run_console.access_token()


def test_the_web_directory_follows_the_environment(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv(run_console.WEB_DIRECTORY_ENV, str(tmp_path))
    assert run_console.web_directory() == tmp_path.resolve()
    monkeypatch.delenv(run_console.WEB_DIRECTORY_ENV)
    # A source checkout (this one): its console/web/dist, built or not.
    assert run_console.web_directory().parts[-3:] == ("console", "web", "dist")
    # An installed package (no client sources beside it): the copy a release
    # wheel carries inside the package.
    monkeypatch.setattr(
        run_console, "_checkout_web", lambda: tmp_path / "site-packages" / "web"
    )
    assert run_console.web_directory() == run_console.PACKAGED_WEB
    assert run_console.PACKAGED_WEB.relative_to(
        Path(run_console.__file__).resolve().parent
    ) == Path("console", "web")


def test_the_unbuilt_client_hint_says_where_a_build_comes_from(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # From an installed wheel the hint said to build the client
    # inside site-packages, which holds no sources, and did not name
    # UKR_CONSOLE_WEB_DIRECTORY; the page served in its place did.
    env = run_console.WEB_DIRECTORY_ENV
    monkeypatch.delenv(env, raising=False)
    # A source checkout (this one): build it there, or point the variable.
    checkout = run_console.web_build_hint(run_console.web_directory())
    assert "cd console/web && npm ci && npm run build" in checkout
    assert env in checkout
    # An installed wheel: no client sources beside the package.
    installed = tmp_path / "site-packages" / "console" / "web"
    monkeypatch.setattr(run_console, "_checkout_web", lambda: installed)
    monkeypatch.setattr(run_console, "PACKAGED_WEB", tmp_path / "packaged")
    wheel = run_console.web_build_hint(run_console.web_directory())
    assert "installed package carries none" in wheel
    assert f"set {env} to its console/web/dist" in wheel
    assert "site-packages" not in wheel
    # The variable set, to a directory without a build.
    monkeypatch.setenv(env, str(tmp_path / "dist"))
    pointed = run_console.web_build_hint(run_console.web_directory())
    assert f"{env} points at {(tmp_path / 'dist').resolve()}" in pointed


@requires_console
def test_an_installed_console_without_a_client_prints_the_wheel_hint(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    import uvicorn

    monkeypatch.delenv(run_console.WEB_DIRECTORY_ENV, raising=False)
    installed = tmp_path / "site-packages" / "console" / "web"
    monkeypatch.setattr(run_console, "_checkout_web", lambda: installed)
    monkeypatch.setattr(run_console, "PACKAGED_WEB", tmp_path / "packaged")
    monkeypatch.setattr(uvicorn.Server, "run", lambda self, sockets: sockets[0].close())
    code = run_console.main(
        [
            "--source-directory",
            str(tmp_path),
            "--cache-directory",
            str(tmp_path / "cache"),
            "--port",
            "0",
        ]
    )
    assert code == 0
    out = " ".join(capsys.readouterr().out.split())
    assert "installed package carries none" in out
    assert run_console.WEB_DIRECTORY_ENV in out


@requires_console
def test_an_installed_console_serves_the_client_its_wheel_carries(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    import uvicorn

    from unified_kg_rag.application.cli.console import server

    monkeypatch.delenv(run_console.WEB_DIRECTORY_ENV, raising=False)
    installed = tmp_path / "site-packages" / "console" / "web"
    monkeypatch.setattr(run_console, "_checkout_web", lambda: installed)
    packaged = tmp_path / "packaged"
    packaged.mkdir()
    (packaged / "index.html").write_text("<!doctype html>", encoding="utf-8")
    monkeypatch.setattr(run_console, "PACKAGED_WEB", packaged)
    served: list[Path | None] = []
    create_app = server.create_app

    def recording(options: server.ConsoleOptions, **kwargs: Any) -> object:
        served.append(options.web_directory)
        return create_app(options, **kwargs)

    monkeypatch.setattr(server, "create_app", recording)
    monkeypatch.setattr(uvicorn.Server, "run", lambda self, sockets: sockets[0].close())
    code = run_console.main(
        [
            "--source-directory",
            str(tmp_path),
            "--cache-directory",
            str(tmp_path / "cache"),
            "--port",
            "0",
        ]
    )
    assert code == 0
    assert served == [packaged]
    out = " ".join(capsys.readouterr().out.split())
    assert "not built" not in out


@requires_console
def test_it_binds_then_prints_where_it_serves(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    import uvicorn

    served: dict[str, Any] = {}

    def run(self: Any, sockets: list[socket.socket]) -> None:
        served["address"] = sockets[0].getsockname()
        served["app"] = self.config.app
        served["log_config"] = self.config.log_config
        served["grace"] = self.config.timeout_graceful_shutdown
        sockets[0].close()

    monkeypatch.setattr(uvicorn.Server, "run", run)
    (tmp_path / "sample-questions.json").write_text('["Who ships?"]')
    code = run_console.main(
        [
            "--source-directory",
            str(tmp_path),
            "--cache-directory",
            str(tmp_path / "cache"),
            "--port",
            "0",
            "--output-format",
            "json",
        ]
    )
    assert code == 0
    status = json.loads(capsys.readouterr().out)
    host, port = served["address"]
    assert host == "127.0.0.1"
    assert status["url"].startswith(f"http://127.0.0.1:{port}/?token=")
    token = status["url"].split("token=", 1)[1]
    assert len(token) >= 24 and served["app"].state.console.options.token == token
    assert status["status"] == "serving"
    options = served["app"].state.console.options
    assert options.loopback and options.sample_questions == ["Who ships?"]
    assert (tmp_path / "cache" / "console" / "console.sqlite3").exists()
    # Uvicorn's records go through the logging setup's handlers and their
    # filter, not a log config of its own that prints a library's text.
    assert served["log_config"] is None
    # A stop lets the requests in flight run for the servers' one limit
    # (run-mcp-server's too), then cuts them: 60 s, inside the stack's
    # 120 s StopTimeout.
    assert served["grace"] == SERVER_GRACEFUL_SHUTDOWN_SECONDS == 60


@requires_console
@pytest.mark.parametrize(
    ("signum", "code"), [(signal.SIGINT, 130), (signal.SIGTERM, 143)]
)
def test_a_signal_s_stop_exits_with_its_code(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    signum: int,
    code: int,
) -> None:
    # Uvicorn raises the signal that stopped it again once
    # it served, and that exits 130 or 143, but a SIGINT the process
    # inherited ignored (a background launch) raised nothing: the console
    # exited 0. It exits as a signal's stop does either way.
    import uvicorn

    from unified_kg_rag.shared.query_stop import mark_process_stopping

    def run(self: Any, sockets: list[socket.socket]) -> None:
        sockets[0].close()
        self.handle_exit(signum, None)  # taken, then raised into SIG_IGN

    monkeypatch.setattr(uvicorn.Server, "run", run)
    try:
        exit_code = run_console.main(
            [
                "--source-directory",
                str(tmp_path),
                "--cache-directory",
                str(tmp_path / "cache"),
                "--port",
                "0",
                "--output-format",
                "json",
            ]
        )
    finally:
        mark_process_stopping(False)
    assert exit_code == code
    assert json.loads(capsys.readouterr().out)["status"] == "serving"


@requires_console
def test_a_port_in_use_fails(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    busy = socket.socket()
    busy.bind(("127.0.0.1", 0))
    busy.listen()
    try:
        code = run_console.main(
            [
                "--source-directory",
                str(tmp_path),
                "--cache-directory",
                str(tmp_path / "c"),
                "--port",
                str(busy.getsockname()[1]),
            ]
        )
    finally:
        busy.close()
    assert code == 1
    # On stderr, as run-mcp-server prints it and the exit-code reference
    # says (text mode printed it on stdout).
    out, err = capsys.readouterr()
    assert "Cannot listen" in err and "Cannot listen" not in out


@requires_console
def test_a_port_in_use_fails_with_the_json_failure_schema(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    busy = socket.socket()
    busy.bind(("127.0.0.1", 0))
    busy.listen()
    port = busy.getsockname()[1]
    try:
        code = run_console.main(
            [
                "--source-directory",
                str(tmp_path),
                "--cache-directory",
                str(tmp_path / "c"),
                "--port",
                str(port),
                "--output-format",
                "json",
            ]
        )
    finally:
        busy.close()
    out, err = capsys.readouterr()
    assert code == 1
    status = json.loads(out)
    assert status["status"] == "failed" and status["exit_code"] == 1
    assert status["error_type"] == "OSError"
    # The status names the address and the reason, not "a store or model
    # error".
    assert status["error"].startswith(f"Cannot listen on 127.0.0.1:{port}: ")
    assert "store or model" not in status["error"]
    assert "Cannot listen" in err


@requires_console
def test_a_config_that_does_not_load_still_starts(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    import uvicorn

    monkeypatch.setattr(uvicorn.Server, "run", lambda self, sockets: sockets[0].close())
    config = tmp_path / "config.yaml"
    config.write_text("search:\n  no_such_key: 1\n")
    code = run_console.main(
        [
            "--config-path",
            str(config),
            "--source-directory",
            str(tmp_path),
            "--cache-directory",
            str(tmp_path / "c"),
            "--port",
            "0",
        ]
    )
    assert code == 0
    out = capsys.readouterr().out
    assert "does not load" in out and "Console" in out


@requires_console
@pytest.mark.parametrize(
    ("flags", "ignored"), [(["--backend", "local"], False), ([], True)]
)
def test_a_base_url_the_flags_select_is_not_called_ignored(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
    flags: list[str],
    ignored: bool,
) -> None:
    # Under --backend local run-console (and its pages' load)
    # judged the config before the flags (the default aws backend) and
    # warned that providers.*.base_url "is ignored", then answered through
    # it. Judged after the flags, as load_cli_config judges every CLI's.
    import uvicorn

    loaded: list[Any] = []

    def run(self: Any, sockets: list[socket.socket]) -> None:
        loaded.append(self.config.app.state.console.load_config())
        sockets[0].close()

    monkeypatch.setattr(uvicorn.Server, "run", run)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("UKR__PROVIDERS__LLM__BASE_URL", "http://127.0.0.1:11533")
    config = tmp_path / "config.yaml"
    config.write_text(
        "logging:\n  log_to_file: false\n"
        "providers:\n  embedding:\n    base_url: http://127.0.0.1:11533\n",
        encoding="utf-8",
    )
    with caplog.at_level("WARNING"):
        code = run_console.main(
            [
                "--config-path",
                str(config),
                "--source-directory",
                str(tmp_path),
                "--port",
                "0",
                "--output-format",
                "json",
                *flags,
            ]
        )
    assert code == 0
    (pages,) = loaded
    assert (pages.backend.value == "local") is not ignored
    warned = {r.getMessage() for r in caplog.records if "is ignored" in r.getMessage()}
    expected = {
        f"Config key 'providers.{p}.base_url' is ignored: its provider is not "
        "the one selected (see providers.*.kind)"
        for p in ("llm", "embedding")
    }
    assert warned == (expected if ignored else set())


@requires_console
@pytest.mark.parametrize(
    ("flags", "ignored"), [(("--backend", "local"), False), ((), True)]
)
def test_the_settings_page_judges_a_base_url_with_the_flags_applied(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
    flags: tuple[str, ...],
    ignored: bool,
) -> None:
    # The Settings page's view, preview and save loaded the file
    # without the console's provider flags (under the default aws backend)
    # and logged, on each, that the providers.*.base_url the console
    # answers through under --backend local "is ignored". Its validation
    # judges the settings nothing reads with the flags applied, and the
    # page logs none of them: it lists its own warnings. The console logs
    # those of the config it runs with when it loads it (at the start and
    # once a save reloads it), with the flags applied.
    from fastapi.testclient import TestClient

    from unified_kg_rag.application.cli.console.server import (
        ConsoleOptions,
        create_app,
    )

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("UKR__PROVIDERS__LLM__BASE_URL", "http://127.0.0.1:11533")
    config = tmp_path / "config.yaml"
    text = (
        "logging:\n  log_to_file: false\n"
        "providers:\n  embedding:\n    base_url: http://127.0.0.1:11533\n"
    )
    config.write_text(text, encoding="utf-8")
    options = ConsoleOptions(
        workspace=tmp_path,
        cache_directory=tmp_path / "cache",
        config_path=config,
        web_directory=tmp_path / "dist",
        provider_flags=flags,
    )
    keys = [f"providers.{p}.base_url" for p in ("llm", "embedding")]
    page = {f"'{k}' is ignored: its provider is not the one selected" for k in keys}
    logged = {
        f"Config key '{k}' is ignored: its provider is not the one selected "
        "(see providers.*.kind)"
        for k in keys
    }
    headers = {"X-Console-Request": "1"}

    def ignored_lines() -> list[str]:
        lines = [r.getMessage() for r in caplog.records]
        caplog.clear()
        return [line for line in lines if "is ignored" in line]

    with TestClient(create_app(options), base_url="http://127.0.0.1") as client:
        caplog.clear()
        with caplog.at_level("WARNING"):
            view = client.get("/api/config").json()
            preview = client.post(
                "/api/config/preview", json={"text": text}, headers=headers
            ).json()
            assert ignored_lines() == []
            saved = client.post(
                "/api/config/save",
                json={"text": text, "base_sha": view["sha"]},
                headers=headers,
            )
            reloaded = ignored_lines()
    assert view["load_error"] is None
    assert saved.status_code == 200, saved.text
    for result in (preview, saved.json()):
        assert result["valid"]
        assert page & set(result["warnings"]) == (page if ignored else set())
    # The console's reload of its own config after the save, once.
    assert sorted(reloaded) == (sorted(logged) if ignored else [])


@requires_console
def test_the_settings_page_takes_the_unknown_keys_the_console_was_told_to_allow(
    tmp_path: Path,
) -> None:
    """``run-console --allow-unknown-keys`` answers questions from a file the
    Settings page called an error, and refused to save, naming that flag."""
    from fastapi.testclient import TestClient

    from unified_kg_rag.application.cli.console.server import (
        ConsoleOptions,
        create_app,
    )

    path = tmp_path / "config.yaml"
    path.write_text("search:\n  top_kk: 3\n", encoding="utf-8")
    edited = path.read_text() + "retry:\n  max_attempt: 2\n"
    headers = {"X-Console-Request": "1"}
    for allowed in (False, True):
        options = ConsoleOptions(
            workspace=tmp_path,
            cache_directory=tmp_path / "cache",
            config_path=path,
            allow_unknown_keys=allowed,
        )
        with TestClient(create_app(options), base_url="http://127.0.0.1") as client:
            view = client.get("/api/config").json()
            preview = client.post(
                "/api/config/preview", json={"text": edited}, headers=headers
            ).json()
            renamed = client.post(
                "/api/config/preview",
                json={"text": edited.replace("max_attempt:", "max_attempts:")},
                headers=headers,
            ).json()
            saved = client.post(
                "/api/config/save",
                json={"text": edited, "base_sha": view["sha"]},
                headers=headers,
            )
            jobs = client.app.state.console.jobs  # type: ignore[attr-defined]
        # A job loads the same file.
        assert ("--allow-unknown-keys" in jobs._config_args()) is allowed
        assert (view["load_error"] is None) is allowed, view["load_error"]
        assert (view["effective"] is not None) is allowed
        assert preview["valid"] is allowed, preview["errors"]
        assert (saved.status_code == 200) is allowed, saved.text
        # A renamed key loads in no run, so not here either.
        assert not renamed["valid"]
        assert "set retry.model.max_attempts" in renamed["errors"][0]
    assert path.read_text() == edited
    # Each is named as the loader's WARNING names it: a new one may be a typo.
    assert preview["warnings"] == [
        "Unknown config key 'search.top_kk' is ignored",
        "Unknown config key 'retry.max_attempt' is ignored",
    ]


def test_the_console_server_loads_no_store_or_model_backend() -> None:
    """The server and its services import the application and evaluation
    layers and the public extension registries only: no vendor binding, no
    store adapter (they come through the chain and the CLIs)."""
    import ast

    package = Path(run_console.__file__).parent / "console"
    allowed_adapters = {
        "unified_kg_rag.adapters.retrieval.strategy_registry",
        "unified_kg_rag.adapters.ingestion.parser",
        # The SQLite plumbing the console's own records share with the
        # embedded stores (connection, transactions, typed errors): no store
        # of the index and no backend.
        "unified_kg_rag.adapters.local.sqlite_util",
    }
    for path in [*package.glob("*.py"), Path(run_console.__file__)]:
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module:
                names = [node.module]
            elif isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            else:
                continue
            for name in names:
                if name.startswith("unified_kg_rag.adapters"):
                    assert name in allowed_adapters, f"{path.name} imports {name}"


def test_the_cli_loads_no_web_package_before_it_checks_the_extra() -> None:
    import subprocess

    code = (
        "import sys, unified_kg_rag.application.cli.run_console; "
        "sys.exit('fastapi' in sys.modules or 'uvicorn' in sys.modules)"
    )
    assert subprocess.run([sys.executable, "-c", code], check=False).returncode == 0


def test_the_console_questions_publish_query_metrics_when_asked(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    # Old behaviour: the console's chain had no metrics sink, so its
    # questions never reached the CDK stack's query alarms.
    from unified_kg_rag.application.retrieval import rag_chain
    from unified_kg_rag.domain.models import Config
    from unified_kg_rag.shared.metrics import CloudWatchEMFSink

    assert run_console._chain_factory("none") is None
    built: list[dict[str, Any]] = []
    monkeypatch.setattr(rag_chain, "GraphRAGChain", lambda **kw: built.append(kw))
    factory = run_console._chain_factory("cloudwatch")
    assert factory is not None
    factory(Config())
    sink = built[0]["providers"].metrics_sink
    assert isinstance(sink, CloudWatchEMFSink)
    assert set(sink._dimension_keys) == {"Strategy", "Environment"}
    # In either output format stdout carries the console's output: EMF on
    # stderr, with the logs.
    assert sink._emf_logger.name.endswith(".stderr")


@requires_console
def test_the_provider_flags_and_namespace_reach_the_pages_and_the_jobs(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # run-console took none of the provider flags, so the local flow
    # without a config (--backend local) could not open the console.
    import uvicorn
    from fastapi.testclient import TestClient

    served: dict[str, Any] = {}

    def run(self: Any, sockets: list[socket.socket]) -> None:
        served["app"] = self.config.app
        sockets[0].close()

    monkeypatch.setattr(uvicorn.Server, "run", run)
    monkeypatch.chdir(tmp_path)
    flags = ["--backend", "local", "--llm-model", "qwen3:4b", "--namespace", "tenant-b"]
    code = run_console.main(
        [
            "--source-directory",
            str(tmp_path),
            "--port",
            "0",
            "--output-format",
            "json",
            *flags,
        ]
    )
    assert code == 0
    console = served["app"].state.console
    assert console.options.namespace == "tenant-b"
    # The pages read the config the flags make, as run-rag reads its own.
    config = console.load_config()
    assert config.backend.value == "local" and config.models.default == "qwen3:4b"
    token = console.options.token
    with TestClient(served["app"], base_url="http://127.0.0.1") as client:
        status = client.get("/api/status", headers={"X-Console-Token": token}).json()
    assert status["backend"]["graph"] == "sqlite" and status["namespace"] == "tenant-b"
    # Every job's CLI takes the same flags.
    assert console.jobs._config_args() == [
        "--backend",
        "local",
        "--llm-model",
        "qwen3:4b",
    ]


def test_run_console_takes_the_flags_the_other_clis_take() -> None:
    from unified_kg_rag.application.cli import run_rag_chain

    def flags(parser: Any) -> set[str]:
        return {o for action in parser._actions for o in action.option_strings}

    rag = flags(run_rag_chain.CommandLineInterface._setup_arguments())
    console = flags(run_console._build_parser())
    provider = {
        f
        for f in rag
        if f
        in {
            "--backend",
            "--llm-provider",
            "--llm-model",
            "--embedding-provider",
            "--embedding-model",
            "--embedding-dimension",
            "--rerank-provider",
            "--model-base-url",
        }
    }
    assert len(provider) == 8 and provider <= console
    assert "--namespace" in console
