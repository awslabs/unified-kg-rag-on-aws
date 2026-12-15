# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""``run-console``: the local web console (docs/guides/console.md).

Serves the console's API and its built web client on 127.0.0.1, behind a
per-launch access token the printed address carries. Another
address needs ``--allow-remote``, and then an authenticating reverse proxy
in front: the console has no login of its own. Needs the ``console`` extra.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import secrets
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

from unified_kg_rag import __version__
from unified_kg_rag.application.cli.config_args import (
    add_config_arguments,
    load_cli_config,
)
from unified_kg_rag.application.cli.conventions import (
    SERVER_GRACEFUL_SHUTDOWN_SECONDS,
    ArgumentParser,
    add_output_format_argument,
    cannot_listen,
    exits_on_sigterm,
    is_loopback,
    json_output,
    listening_socket,
    print_json,
    served_exit_code,
    setup_cli_logging,
    signal_stopped_server,
    usage_error,
)
from unified_kg_rag.application.cli.display import console, markup_safe
from unified_kg_rag.application.cli.help_text import doc_epilog
from unified_kg_rag.application.cli.metrics_args import (
    QUERY_METRICS_HELP,
    add_metrics_sink_argument,
    build_metrics_sink,
)
from unified_kg_rag.application.cli.provider_args import (
    add_provider_arguments,
    provider_flags,
)
from unified_kg_rag.application.cli.query_args import add_namespace_argument
from unified_kg_rag.application.cli.trusted_identity import header_name_argument
from unified_kg_rag.application.config import load_cli_dotenv
from unified_kg_rag.domain.models import Config
from unified_kg_rag.shared import ConfigurationError, get_logger
from unified_kg_rag.shared.extras import extra_hint
from unified_kg_rag.shared.metrics import QUERY_METRICS_NAMESPACE

logger = get_logger(__name__)

DEFAULT_PORT = 8501
# The packages of the console extra (pyproject [project.optional-dependencies]).
# The console extra's modules, by the package that installs each.
EXTRA_PACKAGES = {
    "fastapi": "fastapi",
    "uvicorn": "uvicorn",
    "multipart": "python-multipart",
}
# The built client: the environment variable, else the source checkout's,
# else the copy a release wheel carries (PACKAGED_WEB).
WEB_DIRECTORY_ENV = "UKR_CONSOLE_WEB_DIRECTORY"
# Where a release wheel carries the built client: the release build stages
# console/web/dist here (.github/scripts/stage_console_web.py) and the
# [tool.hatch.build] artifacts setting packages it.
PACKAGED_WEB = Path(__file__).resolve().parent / "console" / "web"
# The access token, when a launcher chooses it (the demo); else a new random
# one each start.
TOKEN_ENV = "UKR_CONSOLE_TOKEN"
MIN_TOKEN_LENGTH = 16


def access_token() -> str:
    """This launch's access token: ``UKR_CONSOLE_TOKEN`` (16 characters or
    more), else a random one.

    Raises:
        SystemExit: The variable is set but too short (a usage error).
    """
    chosen = os.environ.get(TOKEN_ENV)
    if chosen is None:
        return secrets.token_urlsafe(24)
    if len(chosen) < MIN_TOKEN_LENGTH:
        usage_error(f"{TOKEN_ENV} must be at least {MIN_TOKEN_LENGTH} characters")
    return chosen


SAMPLE_QUESTIONS_FILE = "sample-questions.json"


def _port(value: str) -> int:
    port = int(value)
    if not 0 <= port <= 65535:
        raise argparse.ArgumentTypeError("must be between 0 and 65535")
    return port


def _build_parser() -> argparse.ArgumentParser:
    parser = ArgumentParser(
        prog="run-console",
        allow_abbrev=False,
        description="Local web console: ask, ingest, evaluate, explore the "
        "graph, see usage and cost, edit the configuration",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=doc_epilog(
            "guides/console.md#start-the-console",
            "run-console --config-path config.yaml --source-directory .",
        ),
    )
    parser.add_argument(
        "--source-directory",
        type=str,
        default=None,
        help="Workspace the console reads corpora and datasets from, and "
        "writes uploads to (its uploads/ folder); the page reads and writes "
        "nothing outside it, the cache directory and the evaluation outputs, "
        "and Settings saves a config path elsewhere only once confirmed "
        "(default: the working directory)",
    )
    parser.add_argument(
        "--cache-directory",
        type=str,
        default=None,
        help="Directory of the ingestion jobs' pipeline caches and of the "
        "console's own records (console/: questions asked, jobs, their logs) "
        "(default: cache)",
    )
    parser.add_argument(
        "--host",
        default="127.0.0.1",
        help="Address to bind (default 127.0.0.1). Any other needs "
        "--allow-remote; the console has no login, so put an authenticating "
        "reverse proxy in front of it",
    )
    parser.add_argument(
        "--port",
        type=_port,
        default=DEFAULT_PORT,
        help=f"Port to bind (default {DEFAULT_PORT}; 0 picks a free one)",
    )
    parser.add_argument(
        "--allow-remote",
        action="store_true",
        help="Allow a --host other than a loopback address. Anyone who can "
        "reach the port can then query, ingest and edit the configuration",
    )
    parser.add_argument(
        "--trace-url",
        metavar="TEMPLATE",
        help="Link each answer to its trace: a URL with {trace_id}, e.g. "
        "http://localhost:16686/trace/{trace_id} for Jaeger (default with "
        "observability.backend langfuse: LANGFUSE_HOST/trace/{trace_id})",
    )
    parser.add_argument(
        "--trusted-identity-header",
        metavar="NAME",
        type=header_name_argument,
        help="Take each request's caller from this header, set by the "
        "authenticating proxy (for example x-amzn-oidc-identity behind an "
        "Application Load Balancer), as its questions' user_id; a request "
        "without exactly one UTF-8 value with no comma is refused (401). Off "
        "by default. Only behind a proxy that replaces (removes or "
        "overwrites, never appends to) any copy the client sends: otherwise "
        "a client names any user",
    )
    add_metrics_sink_argument(
        parser,
        "Where to send the questions' query metrics: 'none' (default) or "
        "'cloudwatch' (CloudWatch EMF to stderr, with the logs: "
        f"{QUERY_METRICS_HELP} under {QUERY_METRICS_NAMESPACE}, with an "
        "Environment dimension when "
        "UKR_METRICS_ENVIRONMENT is set and the Strategy that ran)",
    )
    add_namespace_argument(
        parser,
        "Namespace the pages and jobs start with (default: the config's "
        "processing.document_parsing.namespace, else 'default'); the header's "
        "picker switches Ask, Evaluate and Graph to another. --suffix is its "
        "deprecated alias",
    )
    add_provider_arguments(parser)
    add_config_arguments(parser)
    add_output_format_argument(parser)
    return parser


def missing_extra() -> list[str]:
    """The console extra's packages that are not installed."""
    return [
        package
        for module, package in EXTRA_PACKAGES.items()
        if importlib.util.find_spec(module) is None
    ]


def _checkout_web() -> Path:
    """``console/web`` beside this package: the client's sources in a source
    checkout, absent in an installed wheel (``site-packages/console/web``)."""
    return Path(__file__).resolve().parents[3] / "console" / "web"


def web_directory() -> Path:
    """Where the built client is: ``UKR_CONSOLE_WEB_DIRECTORY``, else
    ``console/web/dist`` of the source checkout this package runs from, else
    (an installed package) the copy the wheel carries, :data:`PACKAGED_WEB`."""
    if configured := os.environ.get(WEB_DIRECTORY_ENV):
        return Path(configured).resolve()
    checkout = _checkout_web()
    if (checkout / "package.json").is_file():
        return checkout / "dist"
    return PACKAGED_WEB


def web_build_hint(web: Path) -> str:
    """What to do when ``web`` (:func:`web_directory`) holds no build, as the
    page served in its place says: build it in the source checkout, or point
    ``UKR_CONSOLE_WEB_DIRECTORY`` at a built copy. An installed wheel
    carries neither the client nor its sources, so the build command alone
    would send the reader into ``site-packages``."""
    if os.environ.get(WEB_DIRECTORY_ENV):
        return (
            f"The web client is not built: {WEB_DIRECTORY_ENV} points at {web}, "
            "which holds none; point it at a built console/web/dist (cd "
            "console/web && npm ci && npm run build, in a source checkout)"
        )
    if (_checkout_web() / "package.json").is_file():
        return (
            f"The web client is not built ({web}): cd console/web && npm ci && "
            f"npm run build, or set {WEB_DIRECTORY_ENV} to a built copy"
        )
    return (
        "The web client is not built: this installed package carries none (a "
        "release wheel does; one built from source without the client does "
        "not). Build it in a source checkout (cd console/web && npm ci && npm "
        f"run build) and set {WEB_DIRECTORY_ENV} to its console/web/dist"
    )


def _sample_questions(workspace: Path) -> list[str]:
    path = workspace / SAMPLE_QUESTIONS_FILE
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    return [str(q) for q in data[:8]] if isinstance(data, list) else []


def _chain_factory(metrics_sink: str) -> Callable[[Config], Any] | None:
    """The questions' chain builder publishing their query metrics to the
    ``--metrics-sink`` sink (None, without one: the console's default)."""
    if metrics_sink == "none":
        return None
    from unified_kg_rag.application.bootstrap import build_providers
    from unified_kg_rag.application.retrieval.rag_chain import GraphRAGChain

    sink = build_metrics_sink(metrics_sink, query=True)
    return lambda config: GraphRAGChain(
        config=config, providers=build_providers(config, metrics_sink=sink)
    )


@exits_on_sigterm
def main(argv: list[str] | None = None) -> int:
    load_cli_dotenv()
    args = _build_parser().parse_args(argv)
    as_json = json_output(args)
    if missing := missing_extra():
        usage_error(
            f"run-console needs {extra_hint('console')}; missing: "
            f"{', '.join(missing)}"
        )
    if not is_loopback(args.host) and not args.allow_remote:
        usage_error(
            f"--host {args.host} is not a loopback address: pass --allow-remote "
            "as well, and put an authenticating reverse proxy in front (the "
            "console has no login)"
        )
    workspace = Path(args.source_directory or ".").resolve()
    if not workspace.is_dir():
        usage_error(f"--source-directory: '{workspace}' is not a directory")
    cache = Path(args.cache_directory or "cache").resolve()
    cache.mkdir(parents=True, exist_ok=True)
    config_path = Path(args.config_path).resolve() if args.config_path else None
    try:
        # As every CLI loads it: the settings nothing reads are judged once
        # the provider flags are applied (a base_url under --backend local
        # is read, not ignored).
        config = load_cli_config(args)
        setup_cli_logging(config, args)
    except (ConfigurationError, FileNotFoundError) as e:
        setup_cli_logging(Config(), args)
        # The console still starts: its Settings page shows the error.
        console.print(
            f"[yellow]The configuration does not load: {markup_safe(e)}[/yellow]"
        )

    from unified_kg_rag.application.cli.console.server import (
        ConsoleOptions,
        create_app,
    )

    token = access_token()
    web = web_directory()
    options = ConsoleOptions(
        workspace=workspace,
        cache_directory=cache,
        config_path=config_path,
        allow_unknown_keys=args.allow_unknown_keys,
        loopback=is_loopback(args.host),
        web_directory=web,
        trace_url_template=args.trace_url,
        sample_questions=_sample_questions(workspace),
        provider_flags=tuple(provider_flags(args)),
        namespace=args.namespace,
        token=token,
        trusted_identity_header=args.trusted_identity_header,
    )
    try:
        sock = listening_socket(args.host, args.port)
    except OSError as e:
        return cannot_listen(args.host, args.port, e)
    port = sock.getsockname()[1]
    host = f"[{args.host.strip('[]')}]" if ":" in args.host else args.host
    # The token rides in the address once; the page then keeps it in an
    # HttpOnly cookie.
    url = f"http://{'127.0.0.1' if host in ('0.0.0.0', '[::]') else host}:{port}/?token={token}"  # nosec B104 - display only
    built = (web / "index.html").is_file()
    status: dict[str, Any] = {
        "status": "serving",
        "url": url,
        "web_built": built,
        "version": __version__,
    }
    if as_json:
        print_json(status, final=False)
        sys.stdout.flush()
    else:
        console.print(
            f"[bold]Console[/bold] on [cyan]{url}[/cyan]  (Ctrl-C to stop)",
            soft_wrap=True,
        )
        if not built:
            console.print(f"[yellow]{markup_safe(web_build_hint(web))}[/yellow]")
        if not options.loopback:
            console.print(
                "[yellow]Listening beyond loopback: anyone who reaches this port can use the console.[/yellow]"
            )

    import uvicorn

    server = signal_stopped_server(
        uvicorn.Config(
            create_app(
                options,
                chain_factory=_chain_factory(args.metrics_sink),
            ),
            # Uvicorn's own records: --log-level when given, through the
            # logging setup's handlers and their filter (no log config of
            # its own, whose handlers would print a library's text as is).
            log_config=None,
            log_level=(args.log_level or "WARNING").lower(),
            access_log=False,
            lifespan="on",
            timeout_graceful_shutdown=SERVER_GRACEFUL_SHUTDOWN_SECONDS,
        )
    )
    server.run(sockets=[sock])
    # Reached when no signal stopped it, or a Ctrl-C the process inherited
    # ignored did (uvicorn takes it, and raises it again into SIG_IGN).
    return served_exit_code(server)


if __name__ == "__main__":
    sys.exit(main())
