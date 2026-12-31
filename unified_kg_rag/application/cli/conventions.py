# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Conventions every CLI follows: exit codes and machine-readable output.

Exit codes:

- ``0``: success.
- ``1`` (:data:`EXIT_FAILURE`): the run failed (a failed stage, also one
  that met a configuration error, a failed query or upload, a breached
  evaluation failure budget, nothing rendered).
- ``2`` (:data:`EXIT_USAGE`): the command line or the configuration is
  wrong (argparse errors, an invalid flag combination, a missing input, an
  invalid configuration file, an unset store endpoint: nothing was run), or
  the run refused it before its first model call (a ``ConfigurationError``
  outside a stage: the store refused to create an index with the run's
  settings, or an incremental run's live indices were built for others).
- ``128 + signal``: stopped by a signal, ``130`` for Ctrl-C (SIGINT) and
  ``143`` for SIGTERM (ECS ``StopTask``, a Step Functions timeout).

``--output-format json`` prints one JSON document with the run's result to
stdout and sends everything else (banner, progress, logs) to stderr, so the
output pipes into ``jq``. Every result document has the run's ``status``
and ``exit_code`` (``completed`` and ``0`` for a success, see
:func:`print_json`). A run stopped by a signal before it printed one
prints ``{"status": "interrupted", "exit_code": 143, "error_type":
"Interrupted"}`` (or 130) instead, and one that fails before it printed one
``{"status": "failed", "exit_code": 1, "error_type": ...}`` (or 2) with the
``error`` it failed with (an argparse error included, see
:class:`ArgumentParser`), and ``run-ingestion`` the ``pipeline_id`` once
resolved. A result document that shows a failure (a failed ``run-rag``
query, a ``run-ingestion`` run a stage failed) carries the same keys
(:func:`failure_fields`).
"""

from __future__ import annotations

import argparse
import asyncio
import atexit
import contextlib
import functools
import ipaddress
import json
import logging
import multiprocessing
import os
import signal
import socket
import sys
import threading
import time
from collections.abc import Awaitable, Callable, Coroutine, Iterator
from pathlib import Path
from types import FrameType
from typing import Any, NoReturn, ParamSpec, TypeVar

from unified_kg_rag import __version__
from unified_kg_rag.application.cli.display import console, markup_safe
from unified_kg_rag.application.cli.launch import wants_json
from unified_kg_rag.shared import observability, setup_logging
from unified_kg_rag.shared.exceptions import (
    ErrorClass,
    classify,
    error_text,
    operator_error_text,
    query_failure_ids,
    query_outcome,
)
from unified_kg_rag.shared.query_stop import await_as_reader, mark_process_stopping

_P = ParamSpec("_P")
_R = TypeVar("_R")

EXIT_FAILURE = 1
EXIT_USAGE = 2
EXIT_INTERRUPTED = 128 + signal.SIGINT  # 130, Ctrl-C
EXIT_TERMINATED = 128 + signal.SIGTERM  # 143

# The exit code of a query failure of each ErrorClass (run-rag, run-eval;
# docs/reference/exit-codes-and-json.md): a request or a setting to change
# (a filter key, an argument, a methodology or a suffix the namespace does
# not hold, a setting) exits 2, the rest 1: ErrorClass.exit_code, a view of
# the one class table (shared.exceptions).
EXIT_CODES: dict[ErrorClass, int] = {c: c.exit_code for c in ErrorClass}

# Whether this process prints JSON, and whether it printed its document.
_json = {"enabled": False, "printed": False}
# Whether a stopped CLI ends its process at once (see _exit_stopped); the
# test suite turns it off to see the SystemExit.
_exit_at_once = {"enabled": True}
# How long a stopped CLI waits for its terminated worker processes to end.
_CHILD_EXIT_SECONDS = 1.0
# How long a CLI stopped by a signal in its event loop may take to unwind
# (its finally blocks, run-eval's upload of the finished runs) before it is
# ended anyway: a cap on any hang on the way out, inside the 120 s StopTimeout
# the stack gives the app container (ECS's default is 30 s). A second signal
# ends it at once.
_STOP_GRACE_SECONDS = 100.0
# How long a server (run-console, run-mcp-server over HTTP) a signal stopped
# lets its requests in flight run before it cancels them (uvicorn's
# timeout_graceful_shutdown): a cancelled one's query ends ERROR, recorded
# stopped, its spans exported as the process ends. Inside a 120 s
# StopTimeout (the most ECS allows) it leaves the rest for that flush;
# a query longer than it (search.query_timeout_seconds is 180 s by default)
# is cut. A second Ctrl-C cancels them at once.
SERVER_GRACEFUL_SHUTDOWN_SECONDS = 60
# The task a stop cancels (see stoppable), the signal that stopped the
# run once one did, whether the loop's thread waits in a blocking call
# (see interruptible), and the turn a Ctrl-C cancels instead of the task,
# with whether one did (see interruptible_turn).
_stop: dict[str, Any] = {
    "task": None,
    "signum": None,
    "interruptible": False,
    "line_printed": False,
    "turn": None,
    "turn_interrupted": False,
}
# Set when a stop starts the grace period of the watchdog thread, and when
# a second signal ends it.
_stop_started = threading.Event()
_stop_now = threading.Event()
# Held while the one JSON document is printed: the watchdog may print the
# status from its own thread. Reentrant, as a signal handler may print the
# status on the main thread in the middle of print_json.
_print_lock = threading.RLock()


# The error_type of a failure without an exception: a usage error (an
# argparse error, a refused flag) or a run that failed.
USAGE_ERROR = "UsageError"
RUN_FAILED = "RunFailed"
INTERRUPTED = "Interrupted"


def usage_error(
    message: str | BaseException,
    error_type: str | None = None,
    *,
    error_class: ErrorClass | None = None,
    **fields: Any,
) -> NoReturn:
    """Report a usage or configuration error as argparse does and exit 2.

    ``message`` is the text, or the exception the run refused, which then
    names the ``error_type`` (its class) and the ``error_class``
    (:func:`error_class_for`) of the JSON status unless they are given; a
    text is a :data:`USAGE_ERROR` of class ``invalid_argument`` by
    default. ``fields`` (a query's ids) are added to the status."""
    text = (
        shown_text(message, EXIT_USAGE)
        if isinstance(message, BaseException)
        else message
    )
    print(f"{Path(sys.argv[0]).name}: error: {text}", file=sys.stderr)
    print_status(
        EXIT_USAGE, message, error_type=error_type, error_class=error_class, **fields
    )
    raise SystemExit(EXIT_USAGE)


def error_type_of(exit_code: int, error: BaseException | str | None) -> str:
    """The ``error_type`` of a failure: the exception's class name, else
    :data:`USAGE_ERROR` for exit 2 and :data:`RUN_FAILED` otherwise."""
    if isinstance(error, BaseException) and not isinstance(error, SystemExit):
        return type(error).__name__
    return USAGE_ERROR if exit_code == EXIT_USAGE else RUN_FAILED


def error_class_for(exit_code: int, error: BaseException | str | None) -> ErrorClass:
    """The ``error_class`` of a failure: the exception's (:func:`classify`),
    else ``invalid_argument`` for exit 2 (a usage error) and ``failure``. An
    exception of no other class that a CLI refused as a usage error (an
    invalid input file) is ``invalid_argument`` too: the class agrees with
    the exit code (:data:`EXIT_CODES`)."""
    error_class = ErrorClass.FAILURE
    if isinstance(error, BaseException) and not isinstance(error, SystemExit):
        error_class = classify(error)
    if error_class is ErrorClass.FAILURE and exit_code == EXIT_USAGE:
        return ErrorClass.INVALID_ARGUMENT
    return error_class


def shown_text(error: BaseException, exit_code: int = EXIT_FAILURE) -> str:
    """The text a CLI shows of ``error`` it exits ``exit_code`` with (its
    output and its JSON status' ``error``), by the one rule of every surface
    (``shown_error_text``, the operator's): an unexpected failure's text,
    which may quote a prompt, a model's reply, a document or an ARN, is
    masked (it is logged at DEBUG, its type and where it happened at ERROR);
    any other class's (:func:`error_class_for`: an input file refused with
    exit 2 is ``invalid_argument``), and a message that is the package's own
    (``has_own_text``), is shown. The CLIs are the operator's own, but their
    output is not private: on AWS it lands in the same log group as the
    records, and the console shows it on its pages."""
    if error_class_for(exit_code, error) is not ErrorClass.FAILURE:
        return error_text(error)
    return operator_error_text(error)


def failure_fields(
    exit_code: int,
    error: BaseException | str | None,
    error_type: str | None = None,
    *,
    error_class: ErrorClass | None = None,
) -> dict[str, Any]:
    """The keys every JSON failure document has: ``status`` ``failed``, the
    ``exit_code``, the ``error`` message (when there is one), its
    ``error_class`` (:class:`ErrorClass`, the stable key a caller branches
    on: :func:`error_class_for` unless given), whether it is ``retryable``
    (``ErrorClass.retryable``) and ``error_type`` (the
    exception's class name, informational: :func:`error_type_of` unless
    given), and the ``query_id`` and ``trace_id`` of the query it failed,
    when it carries them (``query_failure_ids``). A CLI whose result
    document shows a failure merges them into it. An exception's message is
    the text the CLI shows of it (:func:`shown_text`); a string is the CLI's
    own message."""
    fields: dict[str, Any] = {"status": "failed", "exit_code": exit_code}
    # A stop's BaseException too (an ingestion run stopped at its budget,
    # RunBudgetExhausted), not the SystemExit a CLI exits with.
    if (
        isinstance(error, str | BaseException)
        and not isinstance(error, SystemExit)
        and str(error)
    ):
        fields["error"] = (
            error if isinstance(error, str) else shown_text(error, exit_code)
        )
    resolved = error_class or error_class_for(exit_code, error)
    fields["error_class"] = resolved.value
    # Whether the same request can succeed later unchanged (a deadline, an
    # unreachable store or model server, a model out of capacity).
    fields["retryable"] = resolved.retryable
    fields["error_type"] = error_type or error_type_of(exit_code, error)
    fields.update(query_failure_ids(error))
    # How the query it failed ended, as its audit record says (a query's
    # failure only: the chain stamps it).
    if outcome := query_outcome(error):
        fields["outcome"] = outcome
    return fields


def status_error_class(document: Any) -> str | None:
    """The ``error_class`` a CLI's JSON status document names
    (:func:`failure_fields`), if it is one that names one."""
    value = document.get("error_class") if isinstance(document, dict) else None
    return value if isinstance(value, str) else None


def failed(exit_code: int, error: BaseException | str) -> int:
    """``exit_code``, for a ``main`` that returns it after logging ``error``:
    the JSON status names the error (:func:`print_status`)."""
    print_status(exit_code, error)
    return exit_code


class ArgumentParser(argparse.ArgumentParser):
    """``argparse.ArgumentParser`` whose errors (an unknown flag, a missing
    or invalid value) exit through :func:`usage_error`, so the JSON status
    names them."""

    def error(self, message: str) -> NoReturn:
        self.print_usage(sys.stderr)
        usage_error(message)


def failure_rate(value: str) -> float:
    """A ``--max-failure-rate`` value: a fraction from 0.0 to 1.0."""
    rate = float(value)
    if not 0.0 <= rate <= 1.0:
        raise argparse.ArgumentTypeError("must be between 0.0 and 1.0")
    return rate


def _same_file(a: Path, b: Path) -> bool:
    if a.exists() and b.exists():
        return a.samefile(b)
    return a.resolve() == b.resolve()


def _loaded_schema_file(config: Any) -> Path | None:
    """The local file the config's extraction schema source names (a plain
    path or a ``file://`` URL), or None for none, S3 or another scheme."""
    from unified_kg_rag.adapters.source_files.locations import resolve_source_path
    from unified_kg_rag.shared.exceptions import ConfigurationError

    source = config.processing.graph_extraction.schema_source.path
    if not source:
        return None
    try:
        resolved = resolve_source_path(source, refusal="")
    except ConfigurationError:
        return None
    return resolved if isinstance(resolved, Path) else None


def refuse_overwrites(
    outputs: list[tuple[str, Path | None]],
    *,
    force: bool,
    config_path: str | None,
    config: Any,
    remedy: str = "write the output to another file",
) -> None:
    """Exit 2 (:func:`usage_error`) before a CLI writes anything when one of
    its ``outputs`` (``(flag, path)``, a None path is not written) would
    replace an input of the run, the ``--config-path`` file or the schema
    file the config loads (always), names an existing file without
    ``--force``, or when two outputs name one file (``remedy`` ends the
    message of a refused input)."""
    written = [(flag, path) for flag, path in outputs if path is not None]
    inputs = [
        (Path(config_path) if config_path else None, "the --config-path file"),
        (
            _loaded_schema_file(config),
            "the schema file the config loads "
            "(processing.graph_extraction.schema_source)",
        ),
    ]
    for flag, path in written:
        for source, name in inputs:
            if source is not None and _same_file(path, source):
                usage_error(f"{flag} '{path}' is {name}; {remedy}")
    for i, (flag, path) in enumerate(written):
        for other, other_path in written[i + 1 :]:
            if _same_file(path, other_path):
                usage_error(f"{flag} and {other} name one file: '{path}'")
    for flag, path in written:
        if path.exists() and not force:
            usage_error(
                f"{flag} '{path}' exists; pass --force to replace it, or name "
                "another file"
            )


def is_loopback(host: str) -> bool:
    """Whether ``host`` names a loopback address (``127.0.0.0/8``, ``::1``,
    ``localhost``): reachable from this machine only."""
    if host.lower() == "localhost":
        return True
    try:
        return ipaddress.ip_address(host.strip("[]")).is_loopback
    except ValueError:
        return False


def host_without_port(header: str) -> str:
    """The host of an HTTP ``Host`` header, without its port: ``[::1]:8501``
    and ``[::1]`` give ``[::1]``, ``127.0.0.2:8501`` gives ``127.0.0.2``."""
    header = header.strip().lower()
    if header.startswith("["):
        end = header.find("]")
        return header[: end + 1] if end != -1 else header
    return header.rsplit(":", 1)[0] if header.count(":") == 1 else header


def add_removed_flag(parser: argparse.ArgumentParser, flag: str, reason: str) -> None:
    """Make ``flag``, removed from this release, a usage error (exit 2) that
    says why and what replaces it, instead of argparse's "unrecognized
    arguments"; it is left out of ``--help``. With or without a value."""

    class _Removed(argparse.Action):
        def __call__(self, parser: Any, *_: Any) -> None:
            parser.error(f"{flag} was removed: {reason}")

    parser.add_argument(
        flag,
        nargs="?",
        action=_Removed,
        default=argparse.SUPPRESS,
        help=argparse.SUPPRESS,
    )


def exits_on_sigterm(main: Callable[_P, _R]) -> Callable[_P, _R]:
    """Decorate a CLI ``main``: SIGTERM exits it with ``128 + SIGTERM`` (143),
    running ``finally`` blocks on the way out, and Ctrl-C (SIGINT) with 130.

    In a container without an init process the CLI is PID 1 (the entrypoint
    execs it), and the kernel does not deliver a signal to PID 1 that it has
    no handler for, so without one a stopped task ran on until it was
    killed. Off the main thread, where Python cannot install a handler,
    ``main`` runs unchanged. With JSON output, a run stopped, or failed,
    before it printed its document prints a status document, so a consumer
    parsing stdout gets JSON either way. A run stopped by a signal then ends
    its process at once (:func:`_exit_stopped`), without waiting for the
    threads it abandoned.

    While an event loop runs the coroutine a CLI wrapped in :func:`stoppable`
    (outside an :func:`interruptible` call), either signal cancels that task
    instead of raising into the loop, where the ``SystemExit`` or
    ``KeyboardInterrupt`` could land in the loop's own code instead of the
    task (which, under the nest_asyncio patch the CLIs once applied, left
    ``run()`` waiting forever); its ``finally`` blocks run and
    ``main`` then exits ``128 + signal``. Elsewhere SIGTERM raises
    ``SystemExit`` and SIGINT ``KeyboardInterrupt``, as Python's own handler
    does (a SIGINT the parent ignores stays ignored). A watchdog thread ends
    a process stopped so (a SIGTERM, or a Ctrl-C in the loop) still running
    :data:`_STOP_GRACE_SECONDS` later, or at a second signal (with the status
    document, if none was printed), so no such stop can hang. A handler a
    CLI installs over these (``run-ingestion``'s checkpointed SIGTERM) and a
    Ctrl-C the CLI handles outside the loop are not watched.

    When ``main`` ends, the process ends with its exit code at once
    (:func:`_exit_finished`): the interpreter's shutdown resets the signal
    handlers, so a stop during it ended the process with -15 or -2 after the
    result. Until then a stop during the teardown ends it with
    ``128 + signal``. With the stop-at-once switch off (the test suite),
    ``main`` returns or raises and the previous handlers are restored.
    """

    def _stop_signal(signum: int, frame: object) -> None:
        if _json["printed"]:
            # The result is out: end now. Raised into an event loop as its
            # coroutine returns, the SystemExit could leave the loop's run()
            # waiting on a task it cancelled.
            _stopped_in_teardown(signum, frame)
            raise SystemExit(128 + signum)
        if _stop["signum"] is not None:
            # Already stopping: a second signal ends the process now.
            _stop_now.set()
            return
        task = _stop["task"]
        in_loop = (
            task is not None
            and task.get_loop().is_running()
            and not _stop["interruptible"]
        )
        if not in_loop and signum == signal.SIGINT:
            # Ctrl-C outside the loop (an interactive prompt, the CLI's
            # synchronous code): what the CLI handles.
            raise KeyboardInterrupt
        turn = _stop["turn"]
        if (
            in_loop
            and signum == signal.SIGINT
            and turn is not None
            and not turn.done()
            and not _stop["turn_interrupted"]
        ):
            # A Ctrl-C during an interactive turn ends the turn; a second
            # one while it unwinds stops the CLI below.
            _stop["turn_interrupted"] = True
            turn.get_loop().call_soon_threadsafe(turn.cancel)
            return
        _stop["signum"] = signum
        # Before the cancel: the queries it cancels end with their error
        # status, not as a reader's stop (shared.query_stop).
        mark_process_stopping()
        if _exit_at_once["enabled"]:
            _stop_started.set()
        if not in_loop:
            raise SystemExit(128 + signum)
        # Cancel the main task on the loop; the wrapper exits 128 + signum
        # once main returns or raises.
        assert task is not None
        if not task.done():
            task.get_loop().call_soon_threadsafe(task.cancel)

    @functools.wraps(main)
    def wrapper(*args: _P.args, **kwargs: _P.kwargs) -> _R:
        if threading.current_thread() is not threading.main_thread():
            return main(*args, **kwargs)
        argv = next((a for a in args if isinstance(a, list)), sys.argv[1:])
        # Set from the command line before it is parsed, so an argparse
        # error or a config that fails to load still prints a JSON status.
        _json.update(enabled=wants_json(argv), printed=False)
        _stop.update(
            task=None,
            signum=None,
            interruptible=False,
            line_printed=False,
            turn=None,
            turn_interrupted=False,
        )
        mark_process_stopping(False)
        _start_stop_watchdog()
        if _json["enabled"]:
            console.stderr = True
        previous = {
            signum: signal.getsignal(signum)
            for signum in (signal.SIGTERM, signal.SIGINT)
            if signum == signal.SIGTERM
            or signal.getsignal(signum) is not signal.SIG_IGN
        }
        for signum in previous:
            signal.signal(signum, _stop_signal)
        code: int | str | None = 0
        exited: SystemExit | None = None
        try:
            try:
                result = main(*args, **kwargs)
            finally:
                if _stop["signum"] is not None:
                    # A stop the event loop took as a cancellation (main
                    # raised CancelledError) or one that came as main's
                    # coroutine ended. The JSON status says so; in text mode,
                    # this line (the CLI's own KeyboardInterrupt messages
                    # are for a Ctrl-C outside the loop, which sets no stop).
                    _print_stop_line(_stop["signum"])
                    raise SystemExit(128 + _stop["signum"])
            if isinstance(result, int) and result:  # mains that return the code
                print_status(result)
            code = result if isinstance(result, int) else 0
        except KeyboardInterrupt:
            print_status(EXIT_INTERRUPTED)
            _exit_stopped(EXIT_INTERRUPTED)
            raise
        except SystemExit as e:
            if isinstance(e.code, int) and e.code:
                # The error the CLI exited for, if it exited handling one.
                print_status(e.code, e.__context__)
                if e.code > 128:
                    _exit_stopped(e.code)
            if not _exit_at_once["enabled"]:
                raise
            code, exited = e.code, e  # a stop's code ended the process above
        finally:
            for signum, handler in previous.items():
                signal.signal(
                    signum,
                    _stopped_in_teardown if _exit_at_once["enabled"] else handler,
                )
            if not _exit_at_once["enabled"]:
                # main returned: the process goes on (the test suite).
                mark_process_stopping(False)
                _stop["signum"] = None
        _exit_finished(code)
        if exited is not None:
            raise exited
        return result

    return wrapper


def listening_socket(host: str, port: int) -> socket.socket:
    """A socket bound to ``host:port`` (an IPv6 address bracketed or not)
    and listening, for a served CLI's uvicorn server
    (``server.run(sockets=[...])``, which listens on it again with its own
    backlog).

    The CLI takes it before it serves, so an address it cannot take (a port
    in use) is this ``OSError``, which ``run-console`` and ``run-mcp-server``
    report as ``Cannot listen on host:port`` and exit 1 (``EXIT_FAILURE``);
    uvicorn binding it itself would ``sys.exit(3)``, a code no CLI
    documents. It listens at once, not only once it serves: with
    ``SO_REUSEADDR``, Linux lets two sockets that are bound but not
    listening share a port, so a second server started meanwhile would
    pass this check and fail later, at uvicorn's listen. A client that
    connects before the server serves waits in the backlog. Not inherited
    by child processes (the console's jobs). It names its protocol, as
    uvicorn's own socket does: asyncio sets ``TCP_NODELAY`` only on a
    connection whose socket does, and without it a small answer on a
    kept-alive connection waits for the client's delayed ACK (40 ms or
    more on Linux)."""
    family = socket.AF_INET6 if ":" in host else socket.AF_INET
    sock = socket.socket(family, socket.SOCK_STREAM, socket.IPPROTO_TCP)
    try:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind((host.strip("[]"), port))
        sock.listen()
    except OSError:
        sock.close()
        raise
    sock.set_inheritable(False)
    return sock


def cannot_listen(host: str, port: int, error: OSError) -> int:
    """Report that a served CLI cannot listen on ``host:port`` (``error``,
    from :func:`listening_socket`); its exit code, ``EXIT_FAILURE``.

    The line goes to stderr in every output mode (a text-mode ``run-console``
    prints its other lines on stdout), and the JSON status's ``error`` names
    the address and the reason, not a masked store or model failure."""
    message = f"Cannot listen on {host}:{port}: {error}"
    previous, console.stderr = console.stderr, True
    try:
        console.print(f"[red]{markup_safe(message)}[/red]")
    finally:
        console.stderr = previous
    print_status(
        EXIT_FAILURE,
        message,
        error_type=error_type_of(EXIT_FAILURE, error),
        error_class=error_class_for(EXIT_FAILURE, error),
    )
    return EXIT_FAILURE


def signal_stopped_server(config: Any) -> Any:
    """A ``uvicorn.Server`` serving ``config`` (a ``uvicorn.Config``) whose
    signal marks the process stopping (``shared.query_stop``), as
    :func:`exits_on_sigterm`'s does: uvicorn takes ``SIGINT`` and
    ``SIGTERM`` while it serves. Its shutdown lets the requests in flight
    finish (their queries answer); one it then cancels (past its graceful
    shutdown's timeout, or at a second ``Ctrl-C``) is the server stopping,
    and its query ends with its error status, not as a reader that left.

    A second ``Ctrl-C`` cancels the requests in flight, as uvicorn's own
    graceful-shutdown timeout does: uvicorn's force exit only ends its own
    waits, and then (CPython 3.12+) waits for every connection to close,
    so the requests would run to their end.

    ``stopped_by`` names the first signal it took. uvicorn raises the
    signals it took again once it has served; this server raises the first
    alone, so the process stops as that signal's stop would: a second one
    raised again would read, to :func:`exits_on_sigterm`, as a second stop
    and end the process at once, before the cancelled requests' queries
    wrote their audit records and the tracing backend flushed their spans.
    A ``SIGINT`` the process inherited ignored (a background launch) raises
    nothing, and the caller exits with ``128 + stopped_by`` itself
    (:func:`served_exit_code`)."""
    import uvicorn

    class _Server(uvicorn.Server):
        # The first signal that stopped it (None: not stopped by one).
        stopped_by: int | None = None

        def handle_exit(self, sig: int, frame: FrameType | None) -> None:
            mark_process_stopping()
            if self.stopped_by is None:
                self.stopped_by = sig
            forced = self.force_exit
            super().handle_exit(sig, frame)
            if not self.force_exit or forced:
                return
            try:
                # The serving loop (its thread takes the signal).
                loop = asyncio.get_running_loop()
            except RuntimeError:
                return  # not serving: no request to cancel
            # A signal handler: the cancels run on the loop.
            loop.call_soon_threadsafe(self._cancel_requests)

        def _cancel_requests(self) -> None:
            for task in list(self.server_state.tasks):
                task.cancel(msg="Task cancelled, the server was forced to stop")

        @contextlib.contextmanager
        def capture_signals(self) -> Iterator[None]:
            with super().capture_signals():
                if (signum := _stop["signum"]) is not None:
                    # A stop that came before (see stoppable).
                    self.handle_exit(signum, None)
                try:
                    yield
                finally:
                    # Before uvicorn raises them again: the first alone.
                    del self._captured_signals[1:]

    return _Server(config)


def served_exit_code(server: Any) -> int:
    """The exit code of a CLI whose :func:`signal_stopped_server` ``server``
    has served: ``128 + signum`` of the signal that stopped it (``130`` for
    Ctrl-C, ``143`` for SIGTERM, as the CLIs exit at a stop), else ``0``."""
    stopped_by = getattr(server, "stopped_by", None)
    return 0 if stopped_by is None else 128 + int(stopped_by)


async def stoppable(main: Awaitable[_R]) -> _R:
    """Await ``main`` as the task a SIGTERM or Ctrl-C cancels: a CLI wraps
    the coroutine it runs (``asyncio.run(stoppable(...))``) under
    :func:`exits_on_sigterm`.

    While it runs, a stop signal wakes the loop (:func:`_signals_wake_loop`),
    so an idle loop takes it wherever the kernel delivered it. A stop that
    came before and did not end the CLI (Python drops an exception raised in
    a weakref callback or a ``__del__``, as the imports run them) cancels it
    here."""
    _stop["task"] = task = asyncio.current_task()
    if task is not None and _stop["signum"] is not None:
        task.cancel()
    with _signals_wake_loop():
        return await main


@contextlib.contextmanager
def _signals_wake_loop() -> Iterator[None]:
    """Make a signal wake the running loop while the block runs.

    CPython runs a signal's Python handler (:func:`exits_on_sigterm`'s) on
    the main thread, the next time it runs Python code. A signal the kernel
    delivers to another thread (a ``kill`` targets the process, so any of
    its threads may take it), or one that lands just before the loop blocks
    in its selector, leaves an idle loop (a stdio server waiting on a
    silent client) blocked with the handler pending: the stop never ran.
    The signal's C handler also writes to the wakeup descriptor
    (``signal.set_wakeup_fd``), from whichever thread took it; one the loop
    watches wakes it, and the handler then runs as it would have on the
    main thread. Where the process already has a wakeup descriptor (a loop
    with ``add_signal_handler`` handlers), or off the main thread, it
    changes nothing."""
    if threading.current_thread() is not threading.main_thread():
        yield
        return
    loop = asyncio.get_running_loop()
    receive, send = socket.socketpair()
    try:
        receive.setblocking(False)
        send.setblocking(False)
        previous = signal.set_wakeup_fd(send.fileno(), warn_on_full_buffer=False)
        if previous != -1:
            signal.set_wakeup_fd(previous)  # a wakeup someone else reads
            yield
            return
        try:
            loop.add_reader(receive.fileno(), _drain, receive)
        except NotImplementedError:  # a loop without readers (Windows)
            signal.set_wakeup_fd(-1)
            yield
            return
        try:
            yield
        finally:
            loop.remove_reader(receive.fileno())
            current = signal.set_wakeup_fd(-1)
            if current != send.fileno():
                # Replaced while it ran (add_signal_handler): keep theirs.
                signal.set_wakeup_fd(current)
    finally:
        receive.close()
        send.close()


def _drain(receive: socket.socket) -> None:
    """Read the signal numbers the wakeup wrote (the handler, run once the
    loop woke, is what acts on them)."""
    with contextlib.suppress(OSError):
        while receive.recv(4096):
            pass


class TurnInterrupted(Exception):
    """A Ctrl-C ended an interactive turn (see :func:`interruptible_turn`)."""


async def interruptible_turn(turn: Coroutine[Any, Any, _R]) -> _R:
    """Await ``turn`` (an interactive CLI's answer) as a task of its own,
    which a Ctrl-C cancels instead of the task :func:`stoppable` runs: the
    session goes on. Raises :class:`TurnInterrupted` once the cancelled
    turn has ended. A second Ctrl-C while it ends, and a SIGTERM, stop the
    CLI as they do outside a turn (the stop cancels the turn too).

    The turn's query runs with this caller its reader
    (``shared.query_stop.await_as_reader``): a Ctrl-C on one question is
    its reader stopping, as the console's Stop (its spans end with no error
    status, marked stopped), while a stop of the CLI is the process
    stopping (they keep their error status)."""
    task = asyncio.ensure_future(await_as_reader(turn))
    _stop.update(turn=task, turn_interrupted=False)
    try:
        return await task
    except asyncio.CancelledError:
        current = asyncio.current_task()
        if (
            _stop["turn_interrupted"]
            and task.cancelled()
            and (current is None or not current.cancelling())
        ):
            raise TurnInterrupted from None
        raise
    finally:
        _stop.update(turn=None, turn_interrupted=False)


@contextlib.contextmanager
def interruptible() -> Iterator[None]:
    """Mark a blocking call a coroutine makes on the loop's thread (an
    interactive prompt): a SIGTERM during it raises ``SystemExit`` there and
    a Ctrl-C ``KeyboardInterrupt``, as outside a loop, since it cannot land
    in the loop's code and a cancel would wait for the call to return."""
    _stop["interruptible"] = True
    try:
        yield
    finally:
        _stop["interruptible"] = False


def _print_stop_line(signum: int) -> None:
    """In text mode, print the line saying which signal stopped the run,
    once: main's exit and the watchdog may both get to it."""
    with _print_lock:
        if _json["enabled"] or _stop["line_printed"]:
            return
        _stop["line_printed"] = True
        console.print(f"\n[yellow]Stopped by {signal.Signals(signum).name}.[/yellow]")


def _stop_watchdog() -> None:
    """End the process a grace period after a stop, if it is still running,
    or at once at a second signal.

    Started before any stop (starting a thread in a signal handler could
    wait forever on a lock the interrupted code holds) and waits for it.
    """
    _stop_started.wait()
    _stop_now.wait(_STOP_GRACE_SECONDS)
    if not _exit_at_once["enabled"]:  # the test suite
        return
    signum = _stop["signum"] or signal.SIGTERM
    exit_code = 128 + signum
    # Not waiting long on a main thread stuck writing to stdout.
    if _print_lock.acquire(timeout=1.0):
        try:
            print_status(exit_code)
            _print_stop_line(signum)  # unless main's own exit printed it
        except Exception:  # noqa: BLE001  # nosec B110 - ending anyway
            pass
        finally:
            _print_lock.release()
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.flush()
        except Exception:  # noqa: BLE001  # nosec B110 - ending anyway
            pass
    os._exit(exit_code)


def _start_stop_watchdog() -> None:
    """Start the watchdog thread (once per process) and disarm it."""
    _stop_started.clear()
    _stop_now.clear()
    if not _exit_at_once["enabled"] or any(
        t.name == "stop-watchdog" for t in threading.enumerate()
    ):
        return
    threading.Thread(target=_stop_watchdog, name="stop-watchdog", daemon=True).start()


def _exit_finished(code: int | str | None) -> None:
    """End the process of a CLI whose ``main`` finished, with ``code``.

    What the interpreter's exit would do first is done here: the tracing
    backend is shut down (its spans flushed) and the exit handlers run
    (``logging.shutdown`` among them); the threads left are not joined, as
    the work is done. The interpreter's shutdown then resets the signal
    handlers, so a SIGTERM during it ended the process with -15 after the
    result (most stops in the half second after it): ending now keeps the
    exit code. A no-op with the stop-at-once switch off.
    """
    if not _exit_at_once["enabled"]:
        return
    if isinstance(code, str):  # sys.exit("message"), as the interpreter does
        print(code, file=sys.stderr)
        code = EXIT_FAILURE
    observability.uninstall()
    atexit._run_exitfuncs()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(code or 0)


def _stopped_in_teardown(signum: int, _frame: object) -> None:
    """End a CLI whose ``main`` has returned, stopped while it tears down."""
    print_status(128 + signum)
    _exit_stopped(128 + signum)


LOG_LEVELS = ("DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL")


def add_output_format_argument(parser: argparse.ArgumentParser) -> None:
    """Add the flags every CLI has: ``--output-format``, ``--log-level``
    and ``--version``."""
    parser.add_argument(
        "--output-format",
        default="text",
        choices=["text", "json"],
        help="'text' (default) for people; 'json' prints one JSON result to "
        "stdout (for a run that failed or was stopped before it, a status with "
        "the exit code and the error) and everything else to stderr",
    )
    add_log_level_and_version_arguments(
        parser,
        logs="With --output-format text the logs are plain lines unless "
        "logging.log_format is set",
    )


def add_log_level_and_version_arguments(
    parser: argparse.ArgumentParser,
    *,
    logs: str = "The logs go to stderr in logging.log_format (default: "
    "structured, JSON records)",
) -> None:
    """Add ``--log-level`` and ``--version`` (a CLI whose stdout is a
    protocol, run-mcp-server, takes these without ``--output-format``);
    ``logs`` ends the help with the format the CLI's logs take."""
    parser.add_argument(
        "--log-level",
        type=str.upper,
        choices=LOG_LEVELS,
        help="Log level of this run (default: logging.level, INFO; DEBUG logs "
        f"hold user and corpus text). {logs}",
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"%(prog)s {__version__}",
        help="Print the version and exit",
    )


def setup_cli_logging(config: Any, args: argparse.Namespace) -> None:
    """``setup_logging`` for a CLI run: ``--log-level`` over
    ``logging.level``; the logs go to stderr in either output format, so
    stdout carries only the run's output (``> answer.txt`` keeps the
    answer alone), and in text mode, unless ``logging.log_format`` is set
    (a deployment sets ``structured``), they are plain lines, not JSON
    records."""
    overrides: dict[str, Any] = {}
    if level := getattr(args, "log_level", None):
        overrides["level"] = level
    as_json = getattr(args, "output_format", "text") == "json"
    if not as_json and "log_format" not in config.logging.model_fields_set:
        overrides["log_format"] = "plain"
    setup_logging(config, overrides or None, stream=sys.stderr)


def json_output(args: argparse.Namespace) -> bool:
    """Whether the run prints JSON; the console writes to stderr if so."""
    as_json = getattr(args, "output_format", "text") == "json"
    console.stderr = as_json
    fit_console()
    _json["enabled"] = as_json
    return as_json


def fit_console() -> None:
    """Have the shared console wrap no line at its width when it writes to
    no terminal (a file, a pipe), where it assumes 80 columns: each line
    reaches the file whole, so a printed path or command can be copied.
    Called again once a run moves the console to stderr."""
    console.soft_wrap = not console.is_terminal


def plain_result(args: argparse.Namespace) -> bool:
    """Whether a text-mode run prints its result alone on a stdout that is
    no terminal (``run-rag --query ... > answer.txt``, ``run-ingestion ... >
    summary.txt``): then the console (the banner, settings, progress,
    warnings and errors) writes to stderr, as in JSON mode, and the result
    is printed under :class:`result_on_stdout`."""
    plain = getattr(args, "output_format", "text") == "text" and not (
        sys.stdout.isatty()
    )
    if plain:
        console.stderr = True
        fit_console()
    return plain


class result_on_stdout(contextlib.ContextDecorator):  # noqa: N801 - a context
    """Print the run's result (its summary tables, what it wrote) on stdout
    while the console writes the rest to stderr (:func:`plain_result`: a
    text-mode run whose stdout is no terminal), so ``run-ingestion ... >
    summary.txt`` keeps the summary alone. A context manager or a decorator;
    no change when the console already writes to stdout, and none in JSON
    mode, whose result is the JSON document."""

    def __enter__(self) -> None:
        self._moved = console.stderr and not _json["enabled"]
        if self._moved:
            console.stderr = False
            fit_console()

    def __exit__(self, *_exc: object) -> None:
        if self._moved:
            console.stderr = True
            fit_console()


# The ``status`` of a JSON document whose run succeeded and that names
# none of its own (a run-ingestion result keeps its run's).
COMPLETED = "completed"


def print_json(result: Any, *, final: bool = True) -> None:
    """Print ``result`` as the run's one JSON document on stdout, with the
    package ``version`` that wrote it (a key every document has).

    Every ``final`` document also has the run's ``status`` and
    ``exit_code``: a document without them is a success's, ``completed``
    and ``0`` (a failure's has them from :func:`failure_fields`). A
    document printed while the process runs on (``final=False``:
    run-console's ``serving``) has no exit code."""
    if isinstance(result, dict):
        result = {"version": __version__, **result}
        if final:
            result.setdefault("status", COMPLETED)
            result.setdefault("exit_code", 0)
    with _print_lock:
        _json["printed"] = True
        print(json.dumps(result, indent=2, ensure_ascii=False, default=str))


def print_status(
    exit_code: int,
    error: BaseException | str | None = None,
    *,
    error_type: str | None = None,
    error_class: ErrorClass | None = None,
    **fields: Any,
) -> None:
    """Print the status document of a run that exits ``exit_code`` without
    having printed its result (once, and only with JSON output): a failed
    one names its ``error`` and ``error_type`` (:func:`failure_fields`), a
    stopped one has ``error_type`` ``Interrupted``; ``fields``
    (``pipeline_id``) are added."""
    with _print_lock:
        if not _json["enabled"] or _json["printed"]:
            return
        if exit_code in (EXIT_INTERRUPTED, EXIT_TERMINATED):
            status: dict[str, Any] = interrupted_fields(exit_code)
        else:
            status = failure_fields(
                exit_code, error, error_type, error_class=error_class
            )
        print_json({**status, **fields})


def interrupted_fields(exit_code: int) -> dict[str, Any]:
    """The keys of a stopped run's JSON status."""
    return {"status": "interrupted", "exit_code": exit_code, "error_type": INTERRUPTED}


def _exit_stopped(exit_code: int) -> None:
    """End the process of a run stopped by a signal now, with ``exit_code``.

    A stop does not wait for the work in flight: the model calls and pool
    tasks it abandoned run on in threads the interpreter would join at exit,
    keeping the stopped process alive (past ECS's stop timeout, so it was
    killed) for as long as they take. The ``finally`` blocks of the run have
    run by now; the logs, the tracing backend and stdout are flushed, then
    the process exits without joining those threads. The worker processes of
    an abandoned process pool are terminated first: a container stops them
    with the task, but a local ``kill`` would leave them running on.
    """
    if not _exit_at_once["enabled"]:
        return
    # A pool worker inherits the CLI's SIGTERM handler, and the pool's task
    # wrapper catches the SystemExit it raises: kill what SIGTERM left.
    children = multiprocessing.active_children()
    for child in children:
        child.terminate()
    deadline = time.monotonic() + _CHILD_EXIT_SECONDS
    for child in children:
        child.join(max(0.0, deadline - time.monotonic()))
        if child.is_alive():
            child.kill()
    observability.uninstall()
    logging.shutdown()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(exit_code)
