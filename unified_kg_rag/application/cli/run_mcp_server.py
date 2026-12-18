# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""``run-mcp-server``: serve one index namespace to agents as read-only MCP
tools (docs/guides/mcp.md).

stdio by default: stdout carries only the protocol's messages, so the logs
and everything else go to stderr, and the command has no
``--output-format``. ``--transport streamable-http`` serves stateless
streamable HTTP on ``127.0.0.1:8000`` (``/mcp``); another address needs
``--allow-remote``, as the server authenticates no one, and there the
``Host`` and ``Origin`` headers are checked only once ``--allowed-host``
names the hosts clients use: without it a proxy in front owns them. Exit
codes: 0 once the client closes stdio (or the HTTP server stops), 2 for a
usage or configuration error (the ``mcp`` extra missing among them), 1 for
a failure, 143 on SIGTERM and 130 on Ctrl-C.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import io
import logging
import os
import re
import socket
import sys
from collections.abc import Iterator
from typing import IO, Any, cast

from unified_kg_rag.application.bootstrap import build_providers
from unified_kg_rag.application.cli.config_args import (
    add_config_arguments,
    exit_on_config_error,
    load_cli_config,
)
from unified_kg_rag.application.cli.conventions import (
    EXIT_FAILURE,
    EXIT_INTERRUPTED,
    EXIT_USAGE,
    SERVER_GRACEFUL_SHUTDOWN_SECONDS,
    ArgumentParser,
    add_log_level_and_version_arguments,
    cannot_listen,
    exits_on_sigterm,
    failed,
    host_without_port,
    is_loopback,
    listening_socket,
    served_exit_code,
    signal_stopped_server,
    stoppable,
    usage_error,
)
from unified_kg_rag.application.cli.display import console
from unified_kg_rag.application.cli.help_text import doc_epilog
from unified_kg_rag.application.cli.mcp_server import (
    build_mcp_app,
    build_mcp_server,
    host_origins,
    loopback_hosts,
    mcp_extra_error,
    named_hosts,
)
from unified_kg_rag.application.cli.mcp_tools import KnowledgeGraphTools
from unified_kg_rag.application.cli.metrics_args import (
    QUERY_METRICS_HELP,
    add_metrics_sink_argument,
    build_metrics_sink,
)
from unified_kg_rag.application.cli.preflight import (
    missing_endpoints_error,
    missing_extras_error,
)
from unified_kg_rag.application.cli.provider_args import (
    add_provider_arguments,
)
from unified_kg_rag.application.cli.query_args import add_namespace_argument
from unified_kg_rag.application.cli.trusted_identity import header_name_argument
from unified_kg_rag.application.config import load_cli_dotenv
from unified_kg_rag.application.retrieval import graph_lookup
from unified_kg_rag.application.retrieval.rag_chain import GraphRAGChain
from unified_kg_rag.domain.models import (
    Config,
    RetrieverRole,
)
from unified_kg_rag.shared import (
    ConfigurationError,
    IndexNotFoundError,
    get_logger,
    setup_logging,
)
from unified_kg_rag.shared.exceptions import error_text
from unified_kg_rag.shared.logging import log_error
from unified_kg_rag.shared.metrics import QUERY_METRICS_NAMESPACE
from unified_kg_rag.shared.utils import event_loop

logger = get_logger(__name__)

TRANSPORTS = ("stdio", "streamable-http")
DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8000


def _port(value: str) -> int:
    port = int(value)
    if not 1 <= port <= 65535:
        raise argparse.ArgumentTypeError(f"must be between 1 and 65535, got {port}")
    return port


def _allowed_host(value: str) -> str:
    """An ``--allowed-host``: a host name or address without a port."""
    host = value.strip().lower()
    if (
        not host
        or any(c in host for c in "/@,?#* \t")
        or host_without_port(host) != host
    ):
        raise argparse.ArgumentTypeError(
            f"{value!r} is not a host name or address without a port (an "
            "allowed host is accepted on any port)"
        )
    return host


# An Origin header's value: scheme, host and optional port, no path.
_ORIGIN = re.compile(r"https?://[^/\s?#@,]+")


def _allowed_origin(value: str) -> str:
    """An ``--allowed-origin``: ``http`` or ``https``, a host, an optional
    port (``:*`` for any), no path."""
    origin = value.strip().lower()
    if not _ORIGIN.fullmatch(origin):
        raise argparse.ArgumentTypeError(
            f"{value!r} is not an origin: http:// or https://, a host and an "
            "optional port, no path (for example http://localhost:6274)"
        )
    return origin


def build_parser() -> argparse.ArgumentParser:
    parser = ArgumentParser(
        prog="run-mcp-server",
        allow_abbrev=False,
        description=(
            "Serve one index namespace to agents as read-only MCP (Model "
            "Context Protocol) tools: kg_search, kg_answer, kg_get_entity, "
            "kg_neighbors, kg_get_chunks and kg_describe_schema. Needs the mcp extra"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=doc_epilog(
            "guides/mcp.md",
            "run-mcp-server --config-path config.yaml --namespace default",
        ),
    )
    add_namespace_argument(
        parser,
        "Namespace to serve (default: the config's "
        "processing.document_parsing.namespace, else 'default'); a tool "
        "call may name another only if mcp.allowed_namespaces lists it. "
        "--suffix is its deprecated alias",
    )
    parser.add_argument(
        "--transport",
        choices=TRANSPORTS,
        default="stdio",
        help="stdio (default): the agent starts this command and talks over "
        "its stdin and stdout. streamable-http: a stateless HTTP endpoint at "
        "http://HOST:PORT/mcp",
    )
    parser.add_argument(
        "--host",
        default=DEFAULT_HOST,
        help=f"Address the HTTP transport binds (default {DEFAULT_HOST}, this "
        "machine only); a non-loopback address needs --allow-remote",
    )
    parser.add_argument(
        "--port",
        type=_port,
        default=DEFAULT_PORT,
        help=f"Port of the HTTP transport (default {DEFAULT_PORT})",
    )
    parser.add_argument(
        "--allow-remote",
        action="store_true",
        help="Let the HTTP transport bind a non-loopback address. The server "
        "authenticates no caller: put it behind a proxy or gateway that "
        "authenticates every request, and keep the port unreachable otherwise. "
        "There it checks the Host and Origin headers only with --allowed-host, "
        "which a deployment with no proxy in front needs",
    )
    parser.add_argument(
        "--allowed-host",
        action="append",
        metavar="HOST",
        type=_allowed_host,
        help="A host name or address, without a port, that clients reach the "
        "HTTP transport by (repeatable), accepted on any port: a request with "
        "another Host gets 421, and one whose Origin names none of them (or of "
        "--allowed-origin) 403. On a loopback address it adds to the loopback "
        "names. On another address, without it, neither header is checked: "
        "the proxy in front owns them",
    )
    parser.add_argument(
        "--allowed-origin",
        action="append",
        metavar="ORIGIN",
        type=_allowed_origin,
        help="An Origin accepted besides the allowed hosts' own (repeatable; "
        "for example http://localhost:6274); a request without an Origin is "
        "served. On a non-loopback address it needs --allowed-host",
    )
    parser.add_argument(
        "--trusted-identity-header",
        metavar="NAME",
        type=header_name_argument,
        help="Take each HTTP request's caller from this header, set by the "
        "authenticating proxy (for example x-amzn-oidc-identity behind an "
        "Application Load Balancer), as its queries' user_id; a request "
        "without exactly one UTF-8 value with no comma is refused (401), but "
        "GET /ping and a POST /mcp of one JSON-RPC ping, which read nothing, "
        "are served without a valid one. Off by default. Only behind a proxy that replaces (removes or "
        "overwrites, never appends to) any copy the client sends: otherwise "
        "a client names any user",
    )
    add_metrics_sink_argument(
        parser,
        "Where to send query metrics: 'none' (default) or 'cloudwatch' "
        "(CloudWatch EMF to stderr, with the logs, as stdout is the protocol's: "
        f"{QUERY_METRICS_HELP} of each kg_answer call under "
        f"{QUERY_METRICS_NAMESPACE}, "
        "with an Environment dimension when UKR_METRICS_ENVIRONMENT is set and "
        "the Strategy that ran), which the CDK stack's query alarms read",
    )
    add_log_level_and_version_arguments(parser)
    add_config_arguments(parser)
    add_provider_arguments(parser)
    return parser


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.transport == "stdio" and (
        args.host != DEFAULT_HOST
        or args.port != DEFAULT_PORT
        or args.allow_remote
        or args.trusted_identity_header
        or args.allowed_host
        or args.allowed_origin
    ):
        parser.error(
            "--host, --port, --allow-remote, --trusted-identity-header, "
            "--allowed-host and --allowed-origin apply to --transport "
            "streamable-http"
        )
    if not is_loopback(args.host) and not args.allow_remote:
        parser.error(
            f"--host {args.host} is not a loopback address: the server "
            "authenticates no caller, so binding it needs --allow-remote (and "
            "an authenticating proxy in front)"
        )
    if args.allowed_origin and not args.allowed_host and not is_loopback(args.host):
        parser.error(
            "--allowed-origin needs --allowed-host on a non-loopback --host: "
            "without an allowed host the server checks neither the Host nor "
            "the Origin header"
        )
    return args


def accepted_headers(
    host: str,
    allowed_hosts: list[str] | None = None,
    allowed_origins: list[str] | None = None,
) -> tuple[list[str] | None, list[str] | None]:
    """``build_mcp_app``'s ``allowed_hosts`` and ``allowed_origins`` for a
    server bound to ``host``, given ``--allowed-host`` and
    ``--allowed-origin``: the loopback names on a loopback address and the
    named hosts, each on any port, and the ``Origin`` values naming those
    and the named origins. ``(None, None)``, no check, on another address
    with no named host: the proxy in front owns the headers."""
    hosts = named_hosts(allowed_hosts or [])
    if is_loopback(host):
        hosts = list(dict.fromkeys([*loopback_hosts(host), *hosts]))
    if not hosts:
        return None, None
    return hosts, list(dict.fromkeys([*host_origins(hosts), *(allowed_origins or [])]))


async def serve_http(
    tools: KnowledgeGraphTools,
    host: str,
    port: int,
    trusted_identity_header: str | None = None,
    *,
    sock: socket.socket | None = None,
    allowed_hosts: list[str] | None = None,
    allowed_origins: list[str] | None = None,
) -> int:
    """Serve ``tools`` over stateless streamable HTTP on ``host:port``
    (``trusted_identity_header``: ``build_mcp_app``'s; ``allowed_hosts``
    and ``allowed_origins``: ``--allowed-host`` and ``--allowed-origin``,
    :func:`accepted_headers`); the exit code
    (``served_exit_code``: ``128 + signum`` once a signal stopped it, a
    ``SIGINT`` inherited ignored too, which uvicorn does not raise again).
    ``sock``: that address, already bound (:func:`listening_socket`, as
    :func:`serve` binds it before it builds the chain); without it this binds
    it, an address it cannot take raising ``OSError``.

    Stateless: the tools keep no session state (an AgentCore Runtime MCP
    server is stateless too). On a loopback address the ``Host`` and
    ``Origin`` headers must name it or another loopback name (DNS
    rebinding: a web page cannot reach the server through a name it
    controls), whatever loopback address it is. A host of
    ``allowed_hosts`` is accepted too. On another address the headers must
    name one of ``allowed_hosts``, and with none they are not checked: a
    proxy in front owns them. uvicorn's logs,
    access lines included, go to the logging setup (stderr), whose filter
    digests the text of a library's line (uvicorn's own "running on"
    line's address too): the address is logged here, readable.
    """
    import uvicorn

    if sock is None:
        sock = listening_socket(host, port)
    hosts, origins = accepted_headers(host, allowed_hosts, allowed_origins)
    app = build_mcp_app(
        tools,
        allowed_hosts=hosts,
        allowed_origins=origins,
        trusted_identity_header=trusted_identity_header,
    )
    shown_host = f"[{host}]" if ":" in host else host
    logger.info(
        "Serving MCP over streamable HTTP on http://%s:%s/mcp",
        shown_host,
        sock.getsockname()[1],
    )
    config = uvicorn.Config(
        app,
        host=host,
        port=port,
        log_config=None,
        # A call still running then is cut: its query ends ERROR, recorded
        # stopped, before the platform's kill.
        timeout_graceful_shutdown=SERVER_GRACEFUL_SHUTDOWN_SECONDS,
    )
    server = signal_stopped_server(config)
    await server.serve(sockets=[sock])
    return served_exit_code(server)


class _StdinLines:
    """The lines of ``stream`` for the SDK's stdio transport, each read in a
    worker thread that a cancel abandons.

    The SDK's own stdin reader waits for its read to return before a
    cancel ends it: a server a signal stopped while its host kept stdin
    open ran on, its calls already ended, until the stop's watchdog ended
    it (100 s), its spans not exported. The read left behind blocks
    until the process exits."""

    def __init__(self, stream: IO[str]) -> None:
        self._stream = stream

    def __aiter__(self) -> _StdinLines:
        return self

    async def __anext__(self) -> str:
        import anyio

        line = await anyio.to_thread.run_sync(
            self._stream.readline, abandon_on_cancel=True
        )
        if not line:
            raise StopAsyncIteration
        return line


class _UnownedText(io.TextIOWrapper):
    """A text layer that leaves its buffer open when it closes."""

    def close(self) -> None:
        with contextlib.suppress(ValueError):
            self.detach()


@contextlib.contextmanager
def _claimed_stdin() -> Iterator[IO[str]]:
    """stdin's text for the stdio transport. As the SDK's claim of a stdin
    it reads itself, the wire moves to a descriptor of its own and fd 0
    to the null device while the server runs (a handler or child process
    reading stdin reads its end, not the protocol); where it cannot move,
    ``sys.stdin``'s buffer is read in place."""
    buffer: IO[bytes] = sys.stdin.buffer
    wire: int | None = None
    try:
        import fcntl  # POSIX only, as the SDK's claim

        if buffer.fileno() == 0:
            wire = fcntl.fcntl(0, fcntl.F_DUPFD_CLOEXEC, 3)
            null = os.open(os.devnull, os.O_RDONLY)
            try:
                os.dup2(null, 0)
            finally:
                os.close(null)
            # Never closed: an abandoned read may still block on it.
            buffer = os.fdopen(wire, "rb", closefd=False)
    except (ImportError, OSError, ValueError, AttributeError):
        if wire is not None:
            os.close(wire)
            wire = None
    try:
        yield _UnownedText(buffer, encoding="utf-8", errors="replace")
    finally:
        if wire is not None:
            os.dup2(wire, 0)


async def serve_stdio(tools: KnowledgeGraphTools) -> None:
    """Serve ``tools`` over stdio until the client closes stdin, or until
    the process is stopped: a stop (a signal) ends the server at once, with
    its host's stdin still open (:class:`_StdinLines`)."""
    from mcp.server.stdio import stdio_server

    server = build_mcp_server(tools)
    # The SDK's MCPServer.run_stdio_async, reading stdin here.
    lowlevel = server._lowlevel_server
    with _claimed_stdin() as stdin:
        # An AsyncFile to the SDK, which only iterates its lines.
        lines = cast(Any, _StdinLines(stdin))
        async with stdio_server(stdin=lines) as (read, write):
            await lowlevel.run(read, write, lowlevel.create_initialization_options())


async def warn_of_missing_namespaces(
    chain: GraphRAGChain, namespaces: list[str]
) -> None:
    """WARN of each served namespace nothing was ingested under (a mistyped
    ``--namespace``): the server starts, as one may be ingested while it runs,
    but every tool call on it fails until then."""
    for namespace in namespaces:
        try:
            await graph_lookup.require_namespace(chain, namespace)
        except IndexNotFoundError as e:
            log_error(
                logger,
                logging.WARNING,
                "Namespace '%s' holds no index, so every tool call on it fails "
                "until it is ingested: %s",
                namespace,
                error=e,
            )
        except Exception as e:  # noqa: BLE001 - a call meets it again
            # A store down with its text, an unexpected failure by its type
            # and where it happened (log_error).
            log_error(
                logger,
                logging.WARNING,
                "Could not check namespace '%s': %s",
                namespace,
                error=e,
            )


async def serve(args: argparse.Namespace, config: Config) -> int:
    """Build the chain and the server, and serve until the transport ends.
    Over HTTP the address is bound first: one it cannot take (a port in
    use) exits 1 with ``Cannot listen on host:port``, before any store or
    model call, as ``run-console`` does."""
    sock = None
    if args.transport != "stdio":
        try:
            sock = listening_socket(args.host, args.port)
        except OSError as e:
            return cannot_listen(args.host, args.port, e)
    loop = asyncio.get_running_loop()
    executor = event_loop.configure_event_loop(loop, config.processing.io_workers)
    # The query metrics go to stderr: stdout is the stdio protocol's.
    sink = build_metrics_sink(args.metrics_sink, query=True)
    chain = GraphRAGChain(
        config=config,
        providers=build_providers(config, metrics_sink=sink),
        allowed_strategies=config.mcp.strategies,
    )
    try:
        tools = KnowledgeGraphTools(chain, namespace=args.namespace)
        await warn_of_missing_namespaces(chain, tools.namespaces)
        logger.info(
            "Serving namespace '%s' read-only over %s (tools: %s)",
            tools.namespace,
            args.transport,
            ", ".join(config.mcp.tools),
        )
        if args.transport == "stdio":
            await serve_stdio(tools)
            return 0
        return await serve_http(
            tools,
            args.host,
            args.port,
            args.trusted_identity_header,
            sock=sock,
            allowed_hosts=args.allowed_host,
            allowed_origins=args.allowed_origin,
        )
    finally:
        try:
            await chain.aclose()
        finally:
            # Also when a forced stop's cancel lands in aclose(): asyncio.run
            # would otherwise join a model call still running in a thread.
            event_loop.abandon_default_executor(loop, executor)


async def async_main(args: argparse.Namespace) -> int:
    try:
        with exit_on_config_error():
            config = load_cli_config(args)
        # stdout is the protocol's: everything else goes to stderr.
        console.stderr = True
        level = {"level": args.log_level} if args.log_level else None
        setup_logging(config, level, stream=sys.stderr)
        error = (
            mcp_extra_error()
            or missing_extras_error(config, seeds=False)
            or missing_endpoints_error(
                config, {RetrieverRole.GRAPH, RetrieverRole.DOCUMENT}, "the MCP server"
            )
        )
        if error:
            usage_error(error)
        return await serve(args, config)
    except SystemExit as e:
        return e.code if isinstance(e.code, int) else EXIT_FAILURE
    except KeyboardInterrupt:
        return EXIT_INTERRUPTED
    except ConfigurationError as e:
        log_error(logger, logging.ERROR, "Configuration error: %s", error=e)
        print(f"run-mcp-server: error: {error_text(e)}", file=sys.stderr)
        return failed(EXIT_USAGE, e)
    except Exception as e:  # noqa: BLE001 - logged, exit code
        # The one rule of every surface (log_error): an unexpected failure's
        # type and where it happened (text and traceback at DEBUG).
        log_error(logger, logging.ERROR, "The MCP server failed: %s", error=e)
        return failed(EXIT_FAILURE, e)


@exits_on_sigterm
def main(argv: list[str] | None = None) -> Any:
    load_cli_dotenv()
    # stdout is the protocol's from the first byte: the console too.
    console.stderr = True
    args = parse_args(argv)
    try:
        code = asyncio.run(stoppable(async_main(args)))
    except KeyboardInterrupt:
        code = EXIT_INTERRUPTED
    sys.exit(code)


if __name__ == "__main__":
    main()
