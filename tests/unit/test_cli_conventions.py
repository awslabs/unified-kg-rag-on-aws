# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Every CLI follows one convention for file flags, output format and exit
codes (``application/cli/conventions.py``)."""

from __future__ import annotations

import argparse
import asyncio
import inspect
import json
import os
import re
import signal
import sys
import weakref
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest

from unified_kg_rag import __version__
from unified_kg_rag.application.cli import (
    conventions,
    prepare_benchmark,
    run_console,
    run_describe,
    run_evaluation,
    run_ingestion_pipeline,
    run_mcp_server,
    run_prompt_tuning,
    run_rag_chain,
    run_visualization,
)
from unified_kg_rag.application.cli.conventions import (
    EXIT_FAILURE,
    exits_on_sigterm,
    failure_fields,
    interruptible,
    json_output,
    print_json,
    signal_stopped_server,
    stoppable,
)
from unified_kg_rag.application.cli.display import console
from unified_kg_rag.domain.models import (
    Config,
    DocumentDelta,
    PipelineConfig,
    PipelineContext,
    PipelineMetrics,
    PipelineStageResult,
    PipelineStageStatus,
)
from unified_kg_rag.shared import ConfigurationError, StoreConnectionError
from unified_kg_rag.shared.exceptions import INTERNAL_ERROR_MESSAGE, classify
from unified_kg_rag.shared.metrics import NullMetricsSink

pytestmark = pytest.mark.unit


def _document(text: str) -> Any:
    """The JSON document a CLI printed, without the ``version`` every one
    starts with (checked here)."""
    document = json.loads(text)
    assert isinstance(document, dict)
    assert next(iter(document)) == "version" and document.pop("version") == (
        __version__
    )
    return document


# The status keys print_json adds to a success's document.
_COMPLETED = {"status": "completed", "exit_code": 0}


def test_every_final_json_document_has_its_status_and_exit_code(capsys) -> None:
    """run-rag said ``success``, run-ingestion ``status`` and a successful
    run-eval neither; only failure documents had ``exit_code``."""
    json_output(argparse.Namespace(output_format="json"))
    try:
        print_json({"runs": []})
        assert _document(capsys.readouterr().out) == {"runs": [], **_COMPLETED}
        # A failure's keep theirs; a run-ingestion result its run's status.
        print_json({**failure_fields(1, "boom")})
        assert _document(capsys.readouterr().out)["exit_code"] == 1
        print_json({"status": "running", "exit_code": 0})
        assert _document(capsys.readouterr().out)["status"] == "running"
        # A server's document while it serves has no exit code.
        print_json({"status": "serving"}, final=False)
        assert _document(capsys.readouterr().out) == {"status": "serving"}
    finally:
        json_output(argparse.Namespace(output_format="text"))


@pytest.fixture(autouse=True)
def _ctrl_c_raises():
    """Python's own SIGINT handler, whatever the suite inherited: under
    ``nohup`` (or ``cmd &`` in a script) SIGINT starts ignored, and the CLIs
    keep an inherited ignore (tested on its own)."""
    previous = signal.signal(signal.SIGINT, signal.default_int_handler)
    yield
    signal.signal(signal.SIGINT, previous)


def _without_blas_threads(monkeypatch: pytest.MonkeyPatch) -> None:
    """Unset OPENBLAS_NUM_THREADS for one test, and restore it afterwards
    even when the launcher under test sets it: ``delenv`` of an absent
    variable records nothing to undo, so the launcher's "1" outlived the
    test."""
    monkeypatch.setenv("OPENBLAS_NUM_THREADS", "")
    monkeypatch.delenv("OPENBLAS_NUM_THREADS")


@pytest.fixture(autouse=True)
def _blas_threads_unset(monkeypatch: pytest.MonkeyPatch) -> None:
    # The query launchers set it; none of this module's tests may leave it.
    _without_blas_threads(monkeypatch)


PARSERS: dict[str, Callable[[], argparse.ArgumentParser]] = {
    "run-ingestion": run_ingestion_pipeline.CommandLineInterface._setup_arguments,
    "run-rag": run_rag_chain.CommandLineInterface._setup_arguments,
    "run-eval": run_evaluation.CommandLineInterface._setup_arguments,
    "run-visualization": run_visualization._build_parser,
    "run-describe": run_describe._build_parser,
    "run-prompt-tuning": run_prompt_tuning._build_parser,
    "prepare-benchmark": prepare_benchmark._parser,
    "run-console": run_console._build_parser,
}
# run-mcp-server has no --output-format: its stdout is the MCP stream
# (test_the_mcp_server_offers_no_json_output); the other rules hold.
ALL_PARSERS = {**PARSERS, "run-mcp-server": run_mcp_server.build_parser}

# The file and directory flags any CLI may have: an input corpus directory,
# an input data file (and prepare-benchmark's second one, the MuSiQue full
# file of the unanswerable questions), where the command writes, and the
# config file.
FILE_FLAGS = {
    "--source-directory",
    "--data-path",
    "--unanswerable-data-path",
    "--output-directory",
    "--output-path",
    "--cache-directory",
    "--config-path",
}


def _commands(parser: argparse.ArgumentParser) -> list[argparse.ArgumentParser]:
    """``parser``, or each of its subcommands' (prepare-benchmark's), which
    hold the flags."""
    subcommands = [
        sub
        for action in parser._actions
        if isinstance(action, argparse._SubParsersAction)
        for sub in action.choices.values()
    ]
    return subcommands or [parser]


def _options(parser: argparse.ArgumentParser) -> list[str]:
    return [
        o
        for command in {
            id(parser): parser,
            **{id(c): c for c in _commands(parser)},
        }.values()
        for action in command._actions
        for o in action.option_strings
    ]


@pytest.mark.parametrize("cli", ALL_PARSERS)
def test_file_flags_follow_one_naming_scheme(cli: str) -> None:
    options = _options(ALL_PARSERS[cli]())
    file_like = [o for o in options if re.search(r"-(dir|directory|path)$", o)]
    assert set(file_like) <= FILE_FLAGS, f"{cli}: {sorted(set(file_like) - FILE_FLAGS)}"
    for legacy in ("--output", "--source", "--output-dir", "--target-directory"):
        assert legacy not in options, f"{cli} still has {legacy}"


@pytest.mark.parametrize("cli", PARSERS)
def test_every_cli_offers_json_output(cli: str) -> None:
    for parser in _commands(PARSERS[cli]()):
        action = next(
            a for a in parser._actions if "--output-format" in a.option_strings
        )
        assert (action.default, list(action.choices or [])) == (
            "text",
            ["text", "json"],
        )


@pytest.mark.parametrize("cli", ALL_PARSERS)
def test_a_flag_s_help_names_only_flags_its_cli_has(cli: str) -> None:
    # run-mcp-server's --log-level help said "With --output-format
    # text ...", a flag that command does not have.
    for command in _commands(ALL_PARSERS[cli]()):
        own = {option for a in command._actions for option in a.option_strings}
        named = {
            (tuple(a.option_strings), flag)
            for a in command._actions
            for flag in re.findall(r"(?<![\w-])--[a-z][a-z0-9-]*", a.help or "")
        }
        assert {(o, f) for o, f in named if f not in own} == set(), command.prog


@pytest.mark.parametrize("cli", ALL_PARSERS)
def test_every_cli_has_version_and_log_level(cli: str, capsys) -> None:
    from unified_kg_rag import __version__

    parser = ALL_PARSERS[cli]()
    with pytest.raises(SystemExit) as exited:
        parser.parse_args(["--version"])
    assert exited.value.code == 0
    assert capsys.readouterr().out.strip().endswith(__version__)
    for command in _commands(parser):
        action = next(a for a in command._actions if "--log-level" in a.option_strings)
        assert action.default is None
        assert list(action.choices or []) == [
            "DEBUG",
            "INFO",
            "WARNING",
            "ERROR",
            "CRITICAL",
        ]
    # Case-insensitive, as logging.level is.
    assert action.type("debug") == "DEBUG"


@pytest.mark.parametrize(
    ("flags", "config", "level", "log_format"),
    [
        ([], {}, "INFO", "plain"),
        (["--log-level", "warning"], {}, "WARNING", "plain"),
        # A deployment that sets the format keeps it; JSON output keeps JSON
        # records (on stderr).
        ([], {"logging": {"log_format": "structured"}}, "INFO", "structured"),
        (["--output-format", "json"], {}, "INFO", "structured"),
        (["--log-level", "ERROR"], {"logging": {"level": "DEBUG"}}, "ERROR", "plain"),
    ],
)
def test_cli_logging_follows_the_flags(
    mocker, flags: list[str], config: dict, level: str, log_format: str
) -> None:
    from unified_kg_rag.application.cli import conventions

    setup = mocker.patch.object(conventions, "setup_logging")
    args = PARSERS["run-visualization"]().parse_args(["--data-path", "g.json", *flags])
    conventions.setup_cli_logging(Config(**config), args)
    (loaded, overrides), kwargs = setup.call_args
    effective = {
        "level": loaded.logging.level,
        "log_format": loaded.logging.log_format,
        **(overrides or {}),
    }
    assert (effective["level"], effective["log_format"]) == (level, log_format)
    # The logs go to stderr in either output format: stdout is the output's.
    assert kwargs["stream"] is sys.stderr


@pytest.mark.parametrize("cli", ALL_PARSERS)
def test_flag_abbreviations_are_rejected(cli: str) -> None:
    # A prefix such as --output-dir must not silently match a longer flag.
    parser = ALL_PARSERS[cli]()
    assert parser.allow_abbrev is False
    assert all(command.allow_abbrev is False for command in _commands(parser))


@pytest.mark.parametrize(
    "argv",
    [
        ["structural", "--limit", "3"],
        ["structural", "--language", "ko"],
        ["musique", "--clusters", "5"],
        ["musique", "--size", "large"],
        ["assertions", "--hops", "2"],
    ],
)
def test_prepare_benchmark_refuses_another_benchmarks_flags(
    argv: list[str], tmp_path: Path, capsys
) -> None:
    # Regression (rv24): structural --clusters 5 --limit 3 --language ko
    # --unanswerable 3 --hops 2 ran, ignoring all five, exit 0.
    with pytest.raises(SystemExit) as exited:
        prepare_benchmark.main(
            [
                *argv,
                "--output-directory",
                str(tmp_path / "out"),
                "--output-format",
                "json",
            ]
        )
    assert exited.value.code == 2
    status = _document(capsys.readouterr().out)
    assert "unrecognized arguments" in status["error"]
    assert not (tmp_path / "out").exists()


def test_prepare_benchmark_names_a_flag_given_before_the_benchmark(
    tmp_path: Path, capsys
) -> None:
    # Regression (rv25): "--output-format json structural ..." exited 2 with
    # "argument benchmark: invalid choice: 'json'".
    with pytest.raises(SystemExit) as exited:
        prepare_benchmark.main(
            ["--output-format", "json", "structural", "--output-directory", "d"]
        )
    assert exited.value.code == 2
    err = capsys.readouterr().err
    assert "--output-format: each benchmark takes its flags after its name" in err
    assert "invalid choice" not in err
    assert not (tmp_path / "d").exists()


def test_prepare_benchmark_names_every_benchmark() -> None:
    parser = prepare_benchmark._parser()
    (subcommands,) = (
        action
        for action in parser._actions
        if isinstance(action, argparse._SubParsersAction)
    )
    assert tuple(subcommands.choices) == prepare_benchmark.BENCHMARKS


def test_the_mcp_server_offers_no_json_output() -> None:
    # Over stdio its stdout carries the protocol's messages only.
    assert "--output-format" not in _options(run_mcp_server.build_parser())


def test_sigterm_exits_143_through_finally_blocks() -> None:
    previous = signal.getsignal(signal.SIGTERM)
    cleaned = []

    @exits_on_sigterm
    def main() -> int:
        try:
            os.kill(os.getpid(), signal.SIGTERM)
            pytest.fail("the SIGTERM handler did not run")
        finally:
            cleaned.append(True)

    with pytest.raises(SystemExit) as exc:
        main()
    assert exc.value.code == 143
    assert cleaned == [True]
    # The handler is the CLI's only while it runs.
    assert signal.getsignal(signal.SIGTERM) is previous


def test_a_sigterm_cancels_the_running_main_task_instead_of_raising() -> None:
    # Raised into the event loop, the SystemExit could land in the loop's
    # own code and leave nest_asyncio's run() waiting forever (2 of 150
    # stops mid-run). The stop now cancels the task at its next await.
    import asyncio

    from unified_kg_rag.application.cli.conventions import stoppable

    events: list[str] = []

    async def run() -> int:
        try:
            os.kill(os.getpid(), signal.SIGTERM)
            events.append("went on to the next await")
            await asyncio.sleep(5)
            events.append("not cancelled")
        except asyncio.CancelledError:
            events.append("cancelled")
            raise
        finally:
            await asyncio.sleep(0)  # an async aclose() still runs
            events.append("closed")
        return 0

    @exits_on_sigterm
    def main() -> int:
        return asyncio.run(stoppable(run()))

    previous = signal.getsignal(signal.SIGTERM)
    with pytest.raises(SystemExit) as exc:
        main()
    assert exc.value.code == 143
    assert events == ["went on to the next await", "cancelled", "closed"]
    assert signal.getsignal(signal.SIGTERM) is previous


def test_a_ctrl_c_cancels_the_running_main_task_and_exits_130() -> None:
    # Python's own SIGINT handler raises KeyboardInterrupt into the loop,
    # as SIGTERM's SystemExit did: after the JSON 8 of 80 run-rag and 12 of
    # 120 run-eval Ctrl-Cs hung. The CLI's handler cancels the task too.
    import asyncio

    from unified_kg_rag.application.cli.conventions import stoppable

    events: list[str] = []

    async def run() -> int:
        try:
            os.kill(os.getpid(), signal.SIGINT)
            events.append("went on to the next await")
            await asyncio.sleep(5)
        except asyncio.CancelledError:
            events.append("cancelled")
            raise
        finally:
            events.append("closed")
        return 0

    @exits_on_sigterm
    def main() -> int:
        return asyncio.run(stoppable(run()))

    previous = signal.getsignal(signal.SIGINT)
    with pytest.raises(SystemExit) as exc:
        main()
    assert exc.value.code == 130
    assert events == ["went on to the next await", "cancelled", "closed"]
    assert signal.getsignal(signal.SIGINT) is previous


def test_a_cli_keeps_an_inherited_ignored_ctrl_c() -> None:
    # Started under nohup (or `cmd &` in a script), SIGINT is ignored: main
    # runs with it ignored, and it is ignored again after main.
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    seen: list[object] = []

    @exits_on_sigterm
    def main() -> int:
        seen.append(signal.getsignal(signal.SIGINT))
        os.kill(os.getpid(), signal.SIGINT)  # ignored
        return 0

    assert main() == 0
    assert seen == [signal.SIG_IGN]
    assert signal.getsignal(signal.SIGINT) is signal.SIG_IGN


def test_a_ctrl_c_outside_the_loop_is_the_clis_keyboardinterrupt() -> None:
    import asyncio

    from unified_kg_rag.application.cli.conventions import (
        interruptible,
        stoppable,
    )

    async def run() -> str:
        try:
            with interruptible():  # an interactive prompt
                os.kill(os.getpid(), signal.SIGINT)
        except KeyboardInterrupt:
            return "conversation ended"
        return "not raised"

    @exits_on_sigterm
    def main() -> str:
        return asyncio.run(stoppable(run()))

    assert main() == "conversation ended"


def test_a_ctrl_c_during_a_turn_ends_the_turn_and_the_session_goes_on() -> None:
    # rv53 low: a Ctrl-C while run-rag -i answered cancelled the main task
    # and ended the session (exit 130). It now cancels the turn only.
    import asyncio

    from unified_kg_rag.application.cli.conventions import (
        TurnInterrupted,
        interruptible_turn,
        stoppable,
    )

    events: list[str] = []

    async def answer() -> str:
        try:
            os.kill(os.getpid(), signal.SIGINT)
            await asyncio.sleep(5)
        except asyncio.CancelledError:
            events.append("turn cancelled")
            raise
        return "answered"

    async def run() -> int:
        try:
            await interruptible_turn(answer())
        except TurnInterrupted:
            events.append("back at the prompt")
        # The next turn answers, and a stop outside a turn ends the run.
        events.append(await interruptible_turn(asyncio.sleep(0, "answered")))
        os.kill(os.getpid(), signal.SIGINT)
        await asyncio.sleep(5)
        return 0

    @exits_on_sigterm
    def main() -> int:
        return asyncio.run(stoppable(run()))

    with pytest.raises(SystemExit) as exc:
        main()
    assert exc.value.code == 130
    assert events == ["turn cancelled", "back at the prompt", "answered"]


def test_a_second_ctrl_c_while_a_turn_ends_stops_the_cli() -> None:
    # The turn cancelled at the first Ctrl-C takes its time to unwind; a
    # second one stops the CLI as a Ctrl-C outside a turn does.
    import asyncio

    from unified_kg_rag.application.cli.conventions import (
        interruptible_turn,
        stoppable,
    )

    events: list[str] = []

    async def answer() -> None:
        try:
            os.kill(os.getpid(), signal.SIGINT)
            await asyncio.sleep(5)
        except asyncio.CancelledError:
            events.append("turn cancelled")
            os.kill(os.getpid(), signal.SIGINT)
            await asyncio.sleep(5)  # a slow unwind the second stop cuts
            raise

    async def run() -> int:
        try:
            await interruptible_turn(answer())
        except asyncio.CancelledError:
            events.append("main cancelled")
            raise
        return 0

    @exits_on_sigterm
    def main() -> int:
        return asyncio.run(stoppable(run()))

    with pytest.raises(SystemExit) as exc:
        main()
    assert exc.value.code == 130
    assert events == ["turn cancelled", "main cancelled"]


def test_a_sigterm_during_a_turn_stops_the_cli() -> None:
    import asyncio

    from unified_kg_rag.application.cli.conventions import (
        interruptible_turn,
        stoppable,
    )

    async def answer() -> None:
        os.kill(os.getpid(), signal.SIGTERM)
        await asyncio.sleep(5)

    @exits_on_sigterm
    def main() -> int:
        asyncio.run(stoppable(interruptible_turn(answer())))
        return 0

    with pytest.raises(SystemExit) as exc:
        main()
    assert exc.value.code == 143


def test_a_finished_cli_ends_its_process_with_its_exit_code_at_once() -> None:
    # The interpreter's shutdown resets the signal handlers, so a SIGTERM
    # in it ended a finished run with -15 (85 of 160 run-rag stops after
    # the JSON). The process now ends once main and the exit handlers ran,
    # without waiting through the shutdown (a thread left running here).
    import time

    started = time.time()
    result = _run_cli_script("""
        atexit.register(lambda: print("exit handlers ran", flush=True))

        @exits_on_sigterm
        def main():
            threading.Thread(target=time.sleep, args=(30,)).start()
            return 0

        sys.exit(main())
        """)
    assert result.returncode == 0, result.stderr
    assert time.time() - started < 20
    assert "exit handlers ran" in result.stdout


def test_a_sigterm_at_an_interruptible_prompt_raises_at_once() -> None:
    # An interactive session waits in a blocking prompt on the loop's
    # thread, so a cancel would wait for the next line (until the watchdog
    # ended it, 10 s later).
    import asyncio

    from unified_kg_rag.application.cli.conventions import (
        interruptible,
        stoppable,
    )

    events: list[str] = []

    async def run() -> int:
        try:
            with interruptible():
                os.kill(os.getpid(), signal.SIGTERM)
                events.append("not raised")
        finally:
            events.append("closed")
        return 0

    @exits_on_sigterm
    def main() -> int:
        return asyncio.run(stoppable(run()))

    with pytest.raises(SystemExit) as exc:
        main()
    assert exc.value.code == 143
    assert events == ["closed"]


def test_a_stopped_cli_that_does_not_unwind_is_ended_after_the_grace_period() -> None:
    # A run that swallowed the stop ran on until it was killed.
    import time

    started = time.time()
    result = _run_cli_script("""
        import argparse, asyncio
        from unified_kg_rag.application.cli import conventions
        from unified_kg_rag.application.cli.conventions import json_output, stoppable

        conventions._STOP_GRACE_SECONDS = 0.5

        async def run():
            os.kill(os.getpid(), signal.SIGTERM)
            while True:
                try:
                    await asyncio.sleep(0.01)
                except BaseException:
                    pass

        @exits_on_sigterm
        def main():
            json_output(argparse.Namespace(output_format="json"))
            asyncio.run(stoppable(run()))

        main()
        """)
    assert result.returncode == 143, result.stderr
    assert time.time() - started < 20
    assert _document(result.stdout) == {
        "status": "interrupted",
        "exit_code": 143,
        "error_type": "Interrupted",
    }


def test_a_text_mode_cli_ended_after_the_grace_period_says_it_was_stopped() -> None:
    # Regression: ended by the watchdog, a text-mode run exited 143 without
    # the "Stopped by" line its own exit prints.
    result = _run_cli_script("""
        import asyncio
        from unified_kg_rag.application.cli import conventions
        from unified_kg_rag.application.cli.conventions import stoppable

        conventions._STOP_GRACE_SECONDS = 0.5

        async def run():
            os.kill(os.getpid(), signal.SIGTERM)
            while True:
                try:
                    await asyncio.sleep(0.01)
                except BaseException:
                    pass

        @exits_on_sigterm
        def main():
            asyncio.run(stoppable(run()))

        main()
        """)
    assert result.returncode == 143, result.stderr
    assert "Stopped by SIGTERM." in result.stdout + result.stderr


def test_a_stop_whose_teardown_outlasts_the_grace_says_so_once() -> None:
    # main's exit printed the line, then the watchdog ended the slow
    # teardown (a tracing flush) and printed it again.
    result = _run_cli_script("""
        import asyncio
        from unified_kg_rag.application.cli import conventions
        from unified_kg_rag.application.cli.conventions import stoppable

        conventions._STOP_GRACE_SECONDS = 0.5

        class Backend:
            def shutdown(self):
                time.sleep(5)

        observability.install(Backend())

        async def run():
            os.kill(os.getpid(), signal.SIGTERM)
            await asyncio.sleep(30)

        @exits_on_sigterm
        def main():
            asyncio.run(stoppable(run()))

        main()
        """)
    assert result.returncode == 143, result.stderr
    assert result.stdout.count("Stopped by SIGTERM.") == 1, result.stdout


def test_the_stop_grace_leaves_cleanup_time_inside_the_stop_timeout() -> None:
    # 10 s cut run-eval's upload of the finished runs, which the 120 s
    # StopTimeout of the app container (iac compute stack) leaves time for.
    from unified_kg_rag.application.cli import conventions

    assert 60 <= conventions._STOP_GRACE_SECONDS < 120


def test_a_second_signal_ends_a_stopping_cli_at_once() -> None:
    # Ignored, it left the process to the full grace period.
    import time

    started = time.time()
    result = _run_cli_script("""
        import argparse, asyncio
        from unified_kg_rag.application.cli import conventions
        from unified_kg_rag.application.cli.conventions import json_output, stoppable

        conventions._STOP_GRACE_SECONDS = 40.0

        async def run():
            os.kill(os.getpid(), signal.SIGTERM)
            try:
                await asyncio.sleep(30)
            finally:
                threading.Timer(0.2, os.kill, (os.getpid(), signal.SIGINT)).start()
                time.sleep(30)  # a cleanup that hangs

        @exits_on_sigterm
        def main():
            json_output(argparse.Namespace(output_format="json"))
            asyncio.run(stoppable(run()))

        main()
        """)
    assert result.returncode == 143, result.stderr
    assert time.time() - started < 20
    assert _document(result.stdout) == {
        "status": "interrupted",
        "exit_code": 143,
        "error_type": "Interrupted",
    }


@pytest.mark.parametrize("signum", [signal.SIGINT, signal.SIGTERM])
def test_a_text_mode_stop_in_the_loop_says_so_once(signum: int) -> None:
    # The cancelled task exited 130 or 143 without a word.
    result = _run_cli_script(f"""
        import asyncio
        from unified_kg_rag.application.cli.conventions import stoppable

        signal.signal(signal.SIGINT, signal.default_int_handler)

        async def run():
            os.kill(os.getpid(), {int(signum)})
            await asyncio.sleep(30)

        @exits_on_sigterm
        def main():
            try:
                asyncio.run(stoppable(run()))
            except KeyboardInterrupt:
                print("interrupted by user")

        main()
        """)
    name = signal.Signals(signum).name
    assert result.returncode == 128 + signum, result.stderr
    assert result.stdout.count("Stopped by") == 1, result.stdout
    assert f"Stopped by {name}." in result.stdout
    assert "interrupted by user" not in result.stdout


def test_a_sigterm_after_the_result_is_printed_ends_the_process_at_once(
    capsys, monkeypatch
) -> None:
    # Raised into run-rag's event loop as its coroutine returned, the
    # SystemExit could leave nest_asyncio's run() waiting forever (5 of 23
    # stops right after the JSON hung until SIGKILL).
    from unified_kg_rag.application.cli import conventions

    monkeypatch.setattr(console, "stderr", console.stderr)
    monkeypatch.setitem(conventions._exit_at_once, "enabled", True)
    monkeypatch.setattr(conventions, "_exit_finished", lambda _code: None)
    events: list[object] = []
    monkeypatch.setattr(conventions, "_exit_stopped", events.append)

    @exits_on_sigterm
    def main() -> int:
        json_output(argparse.Namespace(output_format="json"))
        print_json({"ok": True})
        try:
            os.kill(os.getpid(), signal.SIGTERM)
        finally:
            events.append("unwound")
        return 0

    previous = signal.getsignal(signal.SIGTERM)
    try:
        with pytest.raises(SystemExit):
            main()
    finally:
        signal.signal(signal.SIGTERM, previous)
    # Ended from the handler, not after unwinding through the loop.
    assert events[:2] == [143, "unwound"]
    assert _document(capsys.readouterr().out) == {"ok": True, **_COMPLETED}


def test_a_sigterm_after_main_returned_ends_the_process_with_143(
    capsys, monkeypatch
) -> None:
    # The default handler was restored as main returned, so a SIGTERM
    # while the process tore down (thread joins, exit handlers) ended it
    # with -15 after the success document.
    from unified_kg_rag.application.cli import conventions

    monkeypatch.setattr(console, "stderr", console.stderr)
    monkeypatch.setitem(conventions._exit_at_once, "enabled", True)
    monkeypatch.setattr(conventions, "_exit_finished", lambda _code: None)
    ended: list[int] = []
    monkeypatch.setattr(conventions, "_exit_stopped", ended.append)
    previous = signal.getsignal(signal.SIGTERM)

    @exits_on_sigterm
    def main() -> int:
        json_output(argparse.Namespace(output_format="json"))
        print_json({"ok": True})
        return 0

    try:
        assert main() == 0
        handler = signal.getsignal(signal.SIGTERM)
        assert callable(handler) and handler is not previous
        handler(signal.SIGTERM, None)
    finally:
        signal.signal(signal.SIGTERM, previous)
    assert ended == [143]
    # One document: the result, not a status after it.
    assert _document(capsys.readouterr().out) == {"ok": True, **_COMPLETED}


@pytest.mark.slow
def test_importing_the_clis_leaves_asyncio_unpatched() -> None:
    # run-rag and run-eval applied nest_asyncio at import, which patched the
    # event-loop class for the whole process: asyncio.run reused one loop,
    # abandoned async generators outlived it, and a stop raised into the
    # loop's own code could leave run() waiting forever. A fresh interpreter,
    # so no other test's imports are in the way.
    import subprocess

    script = (
        "import asyncio\n"
        "from unified_kg_rag.application.cli import run_evaluation, run_rag_chain\n"
        "from unified_kg_rag.application.cli import run_prompt_tuning\n"
        "assert not hasattr(asyncio, '_nest_patched')\n"
        "assert not hasattr(asyncio.BaseEventLoop, '_nest_patched')\n"
        "async def nested():\n"
        "    coro = asyncio.sleep(0)\n"
        "    try:\n"
        "        asyncio.run(coro)\n"
        "    except RuntimeError:\n"
        "        coro.close()\n"
        "        return 'refused'\n"
        "    return 'nested'\n"
        "print(asyncio.run(nested()))\n"
    )
    done = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert done.returncode == 0, done.stderr
    assert done.stdout.strip() == "refused"


@pytest.mark.parametrize("output_format", ["json", "text"])
def test_a_sigterm_while_a_cli_loads_exits_143(
    tmp_path: Path, output_format: str
) -> None:
    # A SIGTERM during a CLI's imports (seconds) ended it with -15 and no
    # JSON: the console-script entry point installs a handler before them
    # (the real one, its import of the CLI stood in for).
    import subprocess

    script = (
        "import os, signal, sys\n"
        "from unified_kg_rag.application.cli import launch\n"
        "assert 'langchain_core' not in sys.modules and 'rich' not in sys.modules\n"
        "def loading(name):\n"
        "    os.kill(os.getpid(), signal.SIGTERM)\n"
        "    signal.pause()\n"
        "launch.importlib.import_module = loading\n"
        "launch.run_rag()\n"
    )
    done = subprocess.run(
        [sys.executable, "-c", script, "--output-format", output_format],
        capture_output=True,
        text=True,
        timeout=60,
        cwd=tmp_path,
    )
    assert done.returncode == 143, done.stderr
    if output_format == "json":
        assert _document(done.stdout) == {
            "status": "interrupted",
            "exit_code": 143,
            "error_type": "Interrupted",
        }
    else:
        assert done.stdout == ""


def test_a_ctrl_c_while_a_cli_loads_exits_130() -> None:
    # Only SIGTERM was handled: a Ctrl-C during the imports printed a
    # traceback and, with --output-format json, no JSON.
    import subprocess

    script = (
        "import os, signal\n"
        "from unified_kg_rag.application.cli import launch\n"
        "def loading(name):\n"
        "    os.kill(os.getpid(), signal.SIGINT)\n"
        "    signal.pause()\n"
        "launch.importlib.import_module = loading\n"
        "launch.run_rag()\n"
    )
    done = subprocess.run(
        [sys.executable, "-c", script, "--output-format", "json"],
        capture_output=True,
        text=True,
        timeout=60,
        # SIGINT handled, whatever the suite inherited (nohup ignores it).
        preexec_fn=lambda: signal.signal(signal.SIGINT, signal.SIG_DFL),
    )
    assert done.returncode == 130, done.stderr
    assert _document(done.stdout) == {
        "status": "interrupted",
        "exit_code": 130,
        "error_type": "Interrupted",
    }


def test_a_ctrl_c_ignored_by_the_parent_stays_ignored_while_a_cli_loads() -> None:
    # Started with SIGINT ignored (`cmd &` in a non-interactive shell,
    # nohup), a CLI exited 130 on a SIGINT during its imports.
    import subprocess

    script = (
        "import os, signal, types\n"
        "from unified_kg_rag.application.cli import launch\n"
        "def loading(name):\n"
        "    os.kill(os.getpid(), signal.SIGINT)\n"
        "    return types.SimpleNamespace(main=lambda: print("
        "signal.getsignal(signal.SIGINT) is signal.SIG_IGN))\n"
        "launch.importlib.import_module = loading\n"
        "launch.run_rag()\n"
    )
    done = subprocess.run(
        [sys.executable, "-c", script, "--output-format", "json"],
        capture_output=True,
        text=True,
        timeout=60,
        preexec_fn=lambda: signal.signal(signal.SIGINT, signal.SIG_IGN),
    )
    assert done.returncode == 0, done.stderr
    assert done.stdout == "True\n"


def test_a_cli_main_gets_the_ctrl_c_handler_back(monkeypatch) -> None:
    # Once loaded, Ctrl-C raises KeyboardInterrupt in main as before.
    from types import SimpleNamespace

    from unified_kg_rag.application.cli import launch

    cli = SimpleNamespace(main=lambda: signal.getsignal(signal.SIGINT))
    monkeypatch.setattr(launch.importlib, "import_module", lambda _name: cli)
    previous = signal.getsignal(signal.SIGTERM)
    interrupt = signal.signal(signal.SIGINT, signal.default_int_handler)
    try:
        # The handler main starts with is the one the process had, not
        # merely another than the launcher's.
        assert launch.run_rag() is signal.default_int_handler
    finally:
        signal.signal(signal.SIGTERM, previous)
        signal.signal(signal.SIGINT, interrupt)


def test_a_launchers_blas_default_does_not_outlive_the_test() -> None:
    from unified_kg_rag.application.cli import launch

    before = os.environ.get("OPENBLAS_NUM_THREADS")
    with pytest.MonkeyPatch.context() as monkeypatch:
        _without_blas_threads(monkeypatch)
        launch.one_blas_thread()
        assert os.environ["OPENBLAS_NUM_THREADS"] == "1"
    assert os.environ.get("OPENBLAS_NUM_THREADS") == before


@pytest.mark.parametrize(
    ("entry", "module"),
    [
        ("run_ingestion", "run_ingestion_pipeline"),
        ("run_rag", "run_rag_chain"),
        ("run_eval", "run_evaluation"),
        ("run_visualization", "run_visualization"),
        ("run_describe", "run_describe"),
        ("run_prompt_tuning", "run_prompt_tuning"),
        ("prepare_benchmark", "prepare_benchmark"),
        ("run_mcp_server", "run_mcp_server"),
        ("run_console", "run_console"),
    ],
)
def test_each_launcher_entry_runs_its_own_cli(
    monkeypatch: pytest.MonkeyPatch, entry: str, module: str
) -> None:
    from types import SimpleNamespace

    from unified_kg_rag.application.cli import launch

    loaded: list[str] = []

    def load(name: str) -> SimpleNamespace:
        loaded.append(name)
        return SimpleNamespace(main=lambda: "ran")

    monkeypatch.setattr(launch.importlib, "import_module", load)
    previous = signal.getsignal(signal.SIGTERM), signal.getsignal(signal.SIGINT)
    try:
        assert getattr(launch, entry)() == "ran"
    finally:
        signal.signal(signal.SIGTERM, previous[0])
        signal.signal(signal.SIGINT, previous[1])
    assert loaded == [f"unified_kg_rag.application.cli.{module}"]


@pytest.mark.parametrize(
    ("entry", "one_thread"),
    [
        ("run_eval", True),
        ("run_rag", True),
        ("run_mcp_server", True),
        ("run_console", True),
        ("run_ingestion", False),
    ],
)
def test_query_launchers_default_blas_to_one_thread_before_any_import(
    monkeypatch: pytest.MonkeyPatch, entry: str, one_thread: bool
) -> None:
    # Concurrent queries each started a BLAS thread per core for the
    # embedded store's kNN products; numpy reads the count when it loads.
    from types import SimpleNamespace

    from unified_kg_rag.application.cli import launch

    seen: list[str | None] = []

    def load(name: str) -> SimpleNamespace:
        seen.append(os.environ.get("OPENBLAS_NUM_THREADS"))
        return SimpleNamespace(main=lambda: "ran")

    monkeypatch.setattr(launch.importlib, "import_module", load)
    previous = signal.getsignal(signal.SIGTERM), signal.getsignal(signal.SIGINT)
    try:
        getattr(launch, entry)()
        # A value in the environment is kept.
        monkeypatch.setenv("OPENBLAS_NUM_THREADS", "4")
        getattr(launch, entry)()
    finally:
        signal.signal(signal.SIGTERM, previous[0])
        signal.signal(signal.SIGINT, previous[1])
    assert seen == (["1", "4"] if one_thread else [None, "4"])


def test_every_console_script_starts_through_the_launcher() -> None:
    import tomllib

    pyproject = Path(__file__).resolve().parents[2] / "pyproject.toml"
    scripts = tomllib.loads(pyproject.read_text())["project"]["scripts"]
    from unified_kg_rag.application.cli import launch

    for name, target in scripts.items():
        module, _, function = target.partition(":")
        assert module == "unified_kg_rag.application.cli.launch", name
        assert callable(getattr(launch, function)), name


@pytest.mark.parametrize(
    ("stop", "code"),
    [(lambda: os.kill(os.getpid(), signal.SIGTERM), 143), (KeyboardInterrupt, 130)],
)
def test_json_output_prints_a_status_when_stopped(
    capsys, monkeypatch, stop, code
) -> None:
    # Before, a stopped JSON run printed nothing a consumer could parse.
    monkeypatch.setattr(console, "stderr", console.stderr)

    @exits_on_sigterm
    def main() -> None:
        json_output(argparse.Namespace(output_format="json"))
        if isinstance(stop, type):
            raise stop
        stop()

    with pytest.raises((SystemExit, KeyboardInterrupt)):
        main()
    assert _document(capsys.readouterr().out) == {
        "status": "interrupted",
        "exit_code": code,
        "error_type": "Interrupted",
    }


def test_a_printed_json_result_is_not_followed_by_a_status(capsys, monkeypatch) -> None:
    monkeypatch.setattr(console, "stderr", console.stderr)

    @exits_on_sigterm
    def main() -> None:
        json_output(argparse.Namespace(output_format="json"))
        print_json({"done": True})
        raise SystemExit(143)

    with pytest.raises(SystemExit):
        main()
    assert _document(capsys.readouterr().out) == {"done": True, **_COMPLETED}


@pytest.mark.parametrize(
    "main",
    [
        run_ingestion_pipeline.main,
        run_rag_chain.main,
        run_evaluation.main,
        run_visualization.main,
        run_describe.main,
        run_prompt_tuning.main,
        prepare_benchmark.main,
        run_mcp_server.main,
        run_console.main,
    ],
)
def test_every_cli_main_handles_sigterm(main: Callable[..., object]) -> None:
    assert getattr(main, "__wrapped__", None) is not None


def test_ingestion_sends_its_emf_to_stderr_with_json_output(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Old behaviour: refused, as both wrote to stdout; the EMF now goes to
    # stderr, where the logs of a JSON run go.
    from unified_kg_rag.shared.metrics import CloudWatchEMFSink

    monkeypatch.setattr(
        sys,
        "argv",
        ["run-ingestion", "--output-format", "json", "--metrics-sink", "cloudwatch"],
    )
    args = run_ingestion_pipeline.CommandLineInterface().parse_args()
    runner = run_ingestion_pipeline.IngestionPipelineRunner.__new__(
        run_ingestion_pipeline.IngestionPipelineRunner
    )
    runner.args, runner.json_output = args, True
    sink = runner._build_metrics_sink()
    assert isinstance(sink, CloudWatchEMFSink)
    assert sink._emf_logger.name == "unified_kg_rag.emf.stderr"


def test_ingestion_json_result_lists_each_stage(
    config: Config, mocker, tmp_path: Path
) -> None:
    mocker.patch.object(run_ingestion_pipeline, "load_cli_config", return_value=config)
    src = tmp_path / "src"
    src.mkdir()
    args = run_ingestion_pipeline.CommandLineInterface._setup_arguments().parse_args(
        ["--source-directory", str(src), "--output-format", "json"]
    )
    runner = run_ingestion_pipeline.IngestionPipelineRunner(args)
    runner.pipeline = mocker.MagicMock(executed_stages=frozenset({"text_chunking"}))
    context = PipelineContext(
        pipeline_id="run-1",
        config=PipelineConfig(),
        status=PipelineStageStatus.FAILED,
        start_time=datetime.now(),
        source_directory=src,
        stage_results=[
            PipelineStageResult(
                stage_name="text_chunking",
                status=PipelineStageStatus.FAILED,
                start_time=datetime.now(),
                error_message="boom",
            )
        ],
    )
    result = json.loads(json.dumps(runner._json_result(context)))
    assert result["pipeline_id"] == "run-1"
    assert result["status"] == "failed"
    # Named like the status of a run that fails before it prints.
    assert result["error"] == (
        "Pipeline failed at stage(s): text_chunking. First error "
        "(text_chunking): boom"
    )
    assert result["exit_code"] == 1
    assert result["failed_documents"] == 0
    assert result["stages"] == [
        {
            "stage_name": "text_chunking",
            "status": "failed",
            "duration_seconds": None,
            "input_count": 0,
            "output_count": 0,
            "error_message": "boom",
            "error_class": None,
            "executed": True,
        }
    ]


def test_ingestion_json_result_names_the_failed_stages_error_class(
    config: Config, mocker, tmp_path: Path
) -> None:
    # Regression (rv24): error_type was always PipelineExecutionError and the
    # cause's class was lost (a model server down read as a failure).
    from unified_kg_rag.shared.exceptions import ErrorClass

    mocker.patch.object(run_ingestion_pipeline, "load_cli_config", return_value=config)
    src = tmp_path / "src"
    src.mkdir()
    args = run_ingestion_pipeline.CommandLineInterface._setup_arguments().parse_args(
        ["--source-directory", str(src), "--output-format", "json"]
    )
    runner = run_ingestion_pipeline.IngestionPipelineRunner(args)
    runner.pipeline = mocker.MagicMock(executed_stages=frozenset({"graph_extraction"}))
    context = PipelineContext(
        pipeline_id="run-2",
        config=PipelineConfig(),
        status=PipelineStageStatus.FAILED,
        start_time=datetime.now(),
        source_directory=src,
        stage_results=[
            PipelineStageResult(
                stage_name="graph_extraction",
                status=PipelineStageStatus.FAILED,
                start_time=datetime.now(),
                error_message="A model server could not be reached",
                error_class=ErrorClass.MODEL_UNREACHABLE,
                error_type="ModelUnreachableError",
            )
        ],
    )
    result = json.loads(json.dumps(runner._json_result(context)))
    assert (result["error_class"], result["error_type"]) == (
        "model_unreachable",
        "ModelUnreachableError",
    )
    assert result["stages"][0]["error_class"] == "model_unreachable"


def test_ingestion_json_result_reports_the_runs_token_usage(
    config: Config, mocker, tmp_path: Path
) -> None:
    mocker.patch.object(run_ingestion_pipeline, "load_cli_config", return_value=config)
    src = tmp_path / "src"
    src.mkdir()
    args = run_ingestion_pipeline.CommandLineInterface._setup_arguments().parse_args(
        ["--source-directory", str(src), "--output-format", "json"]
    )
    runner = run_ingestion_pipeline.IngestionPipelineRunner(args)
    # graph_extraction ran in this run; text_chunking was restored.
    runner.pipeline = mocker.MagicMock(executed_stages=frozenset({"graph_extraction"}))

    def _stage(name: str, calls: int) -> PipelineStageResult:
        counts = {"llm_calls": calls, "input_tokens": 50 * calls}
        return PipelineStageResult(
            stage_name=name,
            status=PipelineStageStatus.COMPLETED,
            start_time=datetime.now(),
            metrics={
                "llm_usage": {
                    **counts,
                    "output_tokens": 0,
                    "cache_hits": 0,
                    "by_role": {"ingestion": counts},
                    "by_model": {"model-a": counts},
                }
            },
        )

    context = PipelineContext(
        pipeline_id="run-1",
        config=PipelineConfig(),
        status=PipelineStageStatus.COMPLETED,
        start_time=datetime.now(),
        source_directory=src,
        stage_results=[_stage("text_chunking", 9), _stage("graph_extraction", 2)],
    )
    usage = json.loads(json.dumps(runner._json_result(context)))["token_usage"]
    assert (usage["llm_calls"], usage["input_tokens"]) == (2, 100)
    assert usage["by_model"] == {
        "model-a": {
            "llm_calls": 2,
            "input_tokens": 100,
            "output_tokens": 0,
            "cache_hits": 0,
            "estimated_calls": 0,
            "cache_read_input_tokens": 0,
            "cache_write_input_tokens": 0,
            "cache_write_1h_input_tokens": 0,
            "request_retries": 0,
            "sent_requests": 0,
            "throttled_requests": 0,
            "failed_calls": 0,
            "rerank_calls": 0,
            "rerank_search_units": 0,
            "embedding_calls": 0,
            "embedding_input_tokens": 0,
            "embedding_estimated_calls": 0,
        }
    }
    assert list(usage["stages"]) == ["graph_extraction"]


async def test_ingestion_json_result_counts_the_failed_documents() -> None:
    # The result named no failed document: a run that recorded some FAILED
    # read as a clean success. It counts the records written FAILED, not the
    # documents a stage failed on (a model outage records them PENDING).
    from unified_kg_rag.domain.models import Document, TextUnit

    documents = [
        Document(page_content=t, document_id=t, file_name=t, file_path=t)
        for t in ("a", "b", "c")
    ]
    units = [
        TextUnit(id=f"u{i}", text="x", document_ids=[doc])
        for i, doc in enumerate(["a", "a", "b", "c"])
    ]
    context = PipelineContext(
        pipeline_id="run-1",
        config=PipelineConfig(),
        status=PipelineStageStatus.COMPLETED,
        start_time=datetime.now(),
        documents=documents,
        text_units=units,
        source_directory=Path("src"),
        failed_text_unit_ids={"graph_extraction": ["u0", "u1"], "gleaning": ["u3"]},
    )
    context.record_failed_documents(["doc-a"])
    runner = run_ingestion_pipeline.IngestionPipelineRunner.__new__(
        run_ingestion_pipeline.IngestionPipelineRunner
    )
    runner.pipeline = MagicMock(executed_stages=frozenset())
    runner.config = Config()
    runner.args = argparse.Namespace(max_failure_rate=None)
    assert runner._json_result(context)["failed_documents"] == 1
    # Each recording adds to the run's; a document recorded twice counts once.
    context.record_failed_documents(["doc-c"])
    assert runner._json_result(context)["failed_documents"] == 2
    context.record_failed_documents(["doc-a"])
    assert context.recorded_failed_doc_ids == ["doc-a", "doc-c"]
    # Indexed without some claims: not failed, counted apart.
    assert runner._json_result(context)["documents_without_claims"] == 0
    context.record_claims_missing_documents(["doc-b", "doc-b"])
    result = runner._json_result(context)
    assert (result["documents_without_claims"], result["failed_documents"]) == (1, 2)
    # No indexing stage ran: nothing to say of the build record.
    assert result["build_record"] is None
    assert result["rebuild_due"] == {}
    # The indexing stage's reasons a reset applies, by suffix, as it
    # recorded them: what the console's job card offers --reset on.
    due = {"default": [{"kind": "communities", "remedy": "reset"}]}
    context.stage_results = [
        PipelineStageResult(
            stage_name="indexing",
            status=PipelineStageStatus.COMPLETED,
            start_time=datetime.now(),
            metrics={"build_record": "written", "rebuild_due": due},
        )
    ]
    result = runner._json_result(context)
    assert (result["build_record"], result["rebuild_due"]) == ("written", due)
    context.stage_results = []
    # A file of a type no loader reads (a .docx without its extra) is no
    # excluded document: counted apart, it read as nothing skipped.
    assert result["files_skipped"] == 0
    context.skipped_source_files = ["src/report.docx"]
    result = runner._json_result(context)
    assert (result["files_skipped"], result["documents_excluded"]) == (1, 0)
    assert result["delta"] is None  # a full build
    context.incremental_delta = DocumentDelta(new=["a"], deleted=["b", "c"])
    assert runner._json_result(context)["delta"] == {
        "new": 1,
        "changed": 0,
        "retried": 0,
        "unchanged": 0,
        "deleted": 2,
        # No document_loading among the stages it ran: a resumed delta.
        "reused": True,
    }


def _ingestion_runner(max_failure_rate: float | None) -> Any:
    runner = run_ingestion_pipeline.IngestionPipelineRunner.__new__(
        run_ingestion_pipeline.IngestionPipelineRunner
    )
    runner.pipeline = MagicMock(executed_stages=frozenset())
    runner.config = Config()
    runner.args = argparse.Namespace(max_failure_rate=max_failure_rate)
    return runner


def _ingested(**fields: Any) -> PipelineContext:
    from unified_kg_rag.domain.models import Document, TextUnit

    documents = [
        Document(page_content=t, document_id=t, file_name=t, file_path=t)
        for t in ("a", "b", "c", "d")
    ]
    return PipelineContext(
        pipeline_id="run-1",
        config=PipelineConfig(),
        status=PipelineStageStatus.COMPLETED,
        start_time=datetime.now(),
        documents=documents,
        text_units=[
            TextUnit(id=f"u{doc}", text="x", document_ids=[doc]) for doc in "abcd"
        ],
        source_directory=Path("src"),
        **fields,
    )


def test_ingestion_json_result_counts_failed_files_and_the_delta() -> None:
    # Regression (rv24 quality 5): two empty files and a broken PDF exited
    # 0 with every counter 0, and an incremental run did not say what it
    # found new, changed, unchanged or deleted.
    from unified_kg_rag.domain.models import DocumentDelta

    context = _ingested(failed_source_files=["src/empty.txt", "src/broken.pdf"])
    result = _ingestion_runner(None)._json_result(context)
    assert (result["files_failed"], result["delta"]) == (2, None)
    assert "error" not in result
    # rv24 ux 8: what the console flags a run that extracted nothing by.
    assert (result["documents_processed"], result["entities_extracted"]) == (4, 0)
    context.global_metrics = PipelineMetrics.model_construct(total_entities_extracted=7)
    result = _ingestion_runner(None)._json_result(context)
    assert result["entities_extracted"] == 7
    context.incremental_delta = DocumentDelta(
        new=["n1", "n2"],
        changed=["c1", "c2"],
        unchanged=["k1", "k2", "k3"],
        deleted=["x"],
        # A retried document a later rule took out of changed is not counted.
        retried=["c2", "k3"],
    )
    assert _ingestion_runner(None)._json_result(context)["delta"] == {
        "new": 2,
        "changed": 2,
        "retried": 1,
        "unchanged": 3,
        "deleted": 1,
        "reused": True,
    }


def test_ingestion_max_failure_rate_fails_a_run_over_it() -> None:
    from unified_kg_rag.domain.ingestion.delta_detector import document_doc_id
    from unified_kg_rag.domain.models import DocumentDelta

    # 1 file that failed to load, document a recorded FAILED and document
    # b with a failed text unit (a full build records none FAILED): 3 of 5.
    context = _ingested(
        failed_source_files=["src/broken.pdf"],
        failed_text_unit_ids={"graph_extraction": ["ub"]},
    )
    context.record_failed_documents([document_doc_id(context.documents[0])])
    assert run_ingestion_pipeline._document_failures(context) == (3, 5)
    assert _ingestion_runner(None)._failure_budget_breach(context) is None
    assert _ingestion_runner(0.6)._failure_budget_breach(context) is None
    breach = _ingestion_runner(0.5)._failure_budget_breach(context)
    assert breach is not None and "3 of 5 documents failed (60%)" in breach
    result = _ingestion_runner(0.5)._json_result(context)
    assert (result["error"], result["exit_code"]) == (breach, EXIT_FAILURE)
    # The keys of every failure document, its stable class included.
    assert (result["error_class"], result["error_type"]) == (
        "failure",
        "PipelineExecutionError",
    )
    # rv25 quality low: a breach exits 1, so its status is failed too,
    # though every stage completed (the stage results say so).
    assert result["status"] == "failed"
    assert _ingestion_runner(0.6)._json_result(context)["status"] == "completed"
    # rv25 algo-index 1: the unchanged documents the diff skipped are of the
    # corpus too. Without them a file that keeps failing was the whole
    # denominator of a rerun, which breached at any rate.
    rerun = _ingested(failed_source_files=["src/broken.pdf"])
    rerun.documents, rerun.text_units = [], []
    rerun.incremental_delta = DocumentDelta(
        unchanged=["k1", "k2", "k3", "broken"], failed=["broken"]
    )
    assert run_ingestion_pipeline._document_failures(rerun) == (1, 4)
    assert _ingestion_runner(0.25)._failure_budget_breach(rerun) is None
    # Every document failed: a breach at any value; none failed: none.
    context.documents = context.documents[:2]
    context.text_units = context.text_units[:2]
    assert _ingestion_runner(1.0)._failure_budget_breach(context) is not None
    clean = _ingested()
    assert _ingestion_runner(0.0)._failure_budget_breach(clean) is None


async def test_eval_json_output_is_the_only_stdout(
    mocker, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    config = Config()
    config.evaluation.enabled_evaluators = []
    mocker.patch.object(run_evaluation, "display_ascii_art")
    data = tmp_path / "eval.json"
    data.write_text(json.dumps([{"question": "Who ships?", "answer": "Vendor"}]))

    class _Chain:
        async def ainvoke(self, inputs, config=None):
            meta = {"search_strategy": "local", "processing_time": 0.1}
            return {"answer": "Vendor", "sources": [], "metadata": meta}

    args = run_evaluation.CommandLineInterface._setup_arguments().parse_args(
        [
            "--data-path",
            str(data),
            "--output-directory",
            str(tmp_path / "out"),
            "--output-format",
            "json",
        ]
    )
    runner = run_evaluation.EvaluationRunner(args, _Chain(), config)  # type: ignore[arg-type]
    assert await runner.run() == 0
    result = _document(capsys.readouterr().out)
    # The run's own subdirectory of the outputs directory.
    assert result["output_directory"] == str(tmp_path / "out" / runner.run_id)
    assert result["failure_budget_breaches"] == []
    assert [
        (r["strategy"], r["repeat"], r["total_queries"]) for r in result["runs"]
    ] == [("auto", 1, 1)]
    # Each run reports its guardrail blocks (none here).
    assert result["runs"][0]["guardrail_blocked_counts"] == {}


def test_visualization_json_output_names_the_written_files(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    data = tmp_path / "empty.json"
    data.write_text(json.dumps({"nodes": [], "edges": []}), encoding="utf-8")
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run-visualization",
            "--data-path",
            str(data),
            "--output-directory",
            str(tmp_path / "out"),
            "--renderers",
            "static",
            "--output-format",
            "json",
        ],
    )
    monkeypatch.setattr(run_visualization, "load_cli_config", lambda _args: Config())
    assert run_visualization.main() == 1  # an empty graph renders nothing
    result = _document(capsys.readouterr().out)
    # The result shows the failure with the keys of every failure document.
    assert "No visualization files were rendered" in result.pop("error")
    assert result == {
        "data_path": str(data),
        "output_directory": str(tmp_path / "out"),
        "files": [],
        "failed_renderers": {},
        "skipped_renderers": {},
        "status": "failed",
        "exit_code": 1,
        "error_class": "failure",
        "retryable": False,
        "error_type": "RunFailed",
    }


def test_visualization_text_output_names_the_written_files_on_stdout(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # Text mode printed nothing on stdout; the result was an INFO log
    # line on stderr alone, gone at --log-level WARNING.
    data = tmp_path / "graph.json"
    data.write_text(json.dumps({"nodes": [], "edges": []}), encoding="utf-8")
    out = tmp_path / "out"
    written = [out / "graph.html", out / "graph.png"]
    monkeypatch.setattr(
        sys,
        "argv",
        ["run-visualization", "--data-path", str(data), "--output-directory", str(out)]
        + ["--log-level", "WARNING"],
    )
    monkeypatch.setattr(run_visualization, "load_cli_config", lambda _args: Config())
    monkeypatch.setattr(
        run_visualization, "run_visualization", lambda *_args, **_kwargs: written
    )
    assert run_visualization.main() == 0
    assert capsys.readouterr().out.splitlines() == [
        f"Visualization complete: 2 files in '{out}'",
        f"  {written[0]}",
        f"  {written[1]}",
    ]


def test_a_missing_input_file_is_a_usage_error(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(
        sys, "argv", ["run-visualization", "--data-path", str(tmp_path / "nope.json")]
    )
    monkeypatch.setattr(run_visualization, "load_cli_config", lambda _args: Config())
    with pytest.raises(SystemExit) as exc:
        run_visualization.main()
    assert exc.value.code == 2


@pytest.mark.parametrize("content", ["{bad", "[]", '{"nodes": [{}]}'])
def test_an_invalid_visualization_data_file_is_a_usage_error(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, content: str
) -> None:
    # Before, it exited 1, while run-eval exits 2 on an invalid dataset.
    data = tmp_path / "bad.json"
    data.write_text(content)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run-visualization",
            "--data-path",
            str(data),
            "--output-directory",
            str(tmp_path / "out"),
        ],
    )
    monkeypatch.setattr(run_visualization, "load_cli_config", lambda _args: Config())
    assert run_visualization.main() == 2


def _raise_config_error(*_args: object, **_kwargs: object) -> None:
    raise ConfigurationError("index built with the registry off")


def test_a_configuration_error_while_running_exits_2_in_every_cli(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # run-eval exited 2 on a ConfigurationError met while running, the other
    # CLIs 1: one exit code for one kind of error.
    monkeypatch.setattr(run_visualization, "load_cli_config", lambda _args: Config())
    monkeypatch.setattr(run_prompt_tuning, "load_cli_config", lambda _args: Config())
    data = tmp_path / "graph.json"
    data.write_text("{}")
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    (corpus / "a.txt").write_text("Vendor ships parts to Buyer.")
    monkeypatch.setattr(run_visualization, "run_visualization", _raise_config_error)
    monkeypatch.setattr(run_prompt_tuning, "PromptTuner", _raise_config_error)
    monkeypatch.setattr(run_rag_chain.RAGChainRunner, "__init__", _raise_config_error)
    monkeypatch.setattr(
        run_ingestion_pipeline.IngestionPipelineRunner, "__init__", _raise_config_error
    )
    cases = [
        (run_visualization.main, ["run-visualization", "--data-path", str(data)]),
        (
            run_prompt_tuning.main,
            [
                "run-prompt-tuning",
                "--source-directory",
                str(corpus),
                "--output-path",
                str(tmp_path / "tuned.yaml"),
            ],
        ),
        (run_rag_chain.main, ["run-rag", "--query", "Who ships parts?"]),
        (run_ingestion_pipeline.main, ["run-ingestion"]),
    ]
    for main, argv in cases:
        monkeypatch.setattr(sys, "argv", argv)
        try:
            code = main()  # run-visualization and run-prompt-tuning return it
        except SystemExit as exc:
            code = exc.code
        assert code == 2, argv[0]


def test_an_unreachable_store_exits_1_in_run_ingestion(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    # The pipeline raises it unwrapped now (the facade exports it): still a
    # failed run, exit 1, not an unexpected crash.
    from unified_kg_rag.shared import StoreConnectionError

    def unreachable(*_args: object, **_kwargs: object) -> None:
        raise StoreConnectionError("Failed to connect to OpenSearch.")

    monkeypatch.setattr(
        run_ingestion_pipeline.IngestionPipelineRunner, "__init__", unreachable
    )
    monkeypatch.setattr(sys, "argv", ["run-ingestion"])
    with pytest.raises(SystemExit) as exited:
        run_ingestion_pipeline.main()
    assert exited.value.code == 1
    out = capsys.readouterr().out
    assert "Failed to connect to OpenSearch" in out
    assert "unexpected" not in out


def _raise_interrupt(*_args: object, **_kwargs: object) -> None:
    raise KeyboardInterrupt


def test_ctrl_c_exits_130_with_a_json_status_in_every_cli(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    # Before, run-prompt-tuning and run-visualization returned 130 without
    # the JSON status, and run-rag died with a KeyboardInterrupt traceback.
    monkeypatch.setattr(console, "stderr", console.stderr)
    monkeypatch.setattr(run_visualization, "load_cli_config", lambda _args: Config())
    monkeypatch.setattr(run_prompt_tuning, "load_cli_config", lambda _args: Config())
    data = tmp_path / "graph.json"
    data.write_text("{}")
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    (corpus / "a.txt").write_text("Vendor ships parts to Buyer.")
    monkeypatch.setattr(run_visualization, "run_visualization", _raise_interrupt)
    monkeypatch.setattr(run_prompt_tuning, "PromptTuner", _raise_interrupt)

    def _interrupted_run(coro: object) -> None:
        # The runner has started (and chosen JSON) when the loop, waiting on
        # I/O, gets the Ctrl-C. Close the coroutine stoppable() wraps too: it
        # never runs, so it would warn that it was never awaited.
        inner = coro.cr_frame.f_locals.get("main")  # type: ignore[attr-defined]
        if inspect.iscoroutine(inner):
            inner.close()
        coro.close()  # type: ignore[attr-defined]
        json_output(argparse.Namespace(output_format="json"))
        raise KeyboardInterrupt

    monkeypatch.setattr(run_rag_chain.asyncio, "run", _interrupted_run)
    json_flags = ["--output-format", "json"]
    cases = [
        (
            run_visualization.main,
            ["run-visualization", "--data-path", str(data), *json_flags],
        ),
        (
            run_prompt_tuning.main,
            ["run-prompt-tuning", "--source-directory", str(corpus), *json_flags],
        ),
        (run_rag_chain.main, ["run-rag", "--query", "Who ships?", *json_flags]),
    ]
    for main, argv in cases:
        monkeypatch.setattr(sys, "argv", argv)
        with pytest.raises(SystemExit) as exc:
            main()
        assert exc.value.code == 130, argv[0]
        assert _document(capsys.readouterr().out) == {
            "status": "interrupted",
            "exit_code": 130,
            "error_type": "Interrupted",
        }, argv[0]


@pytest.mark.parametrize("waits", [False, True], ids=["no_wait", "next_run_waits"])
@pytest.mark.parametrize("signum", [signal.SIGINT, signal.SIGTERM])
def test_interrupted_ingestion_json_names_the_pipeline_id(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    signum: int,
    waits: bool,
) -> None:
    # Before, the status gave no id to rerun with --pipeline-id, nor (only
    # the console message did) when the next run may write.
    import time
    from datetime import datetime
    from types import SimpleNamespace

    from unified_kg_rag.shared import PipelineInterrupted

    monkeypatch.setattr(console, "stderr", console.stderr)
    monkeypatch.setattr(
        run_ingestion_pipeline, "load_cli_config", lambda _args: Config()
    )

    until = float(int(time.time()) + 185) if waits else 0.0

    def _run(self: run_ingestion_pipeline.IngestionPipelineRunner) -> None:
        self.pipeline = SimpleNamespace(  # type: ignore[assignment]
            pipeline_id="run-7", next_run_writes_from=until
        )
        if signum == signal.SIGINT:
            raise KeyboardInterrupt
        raise PipelineInterrupted(signum)

    monkeypatch.setattr(run_ingestion_pipeline.IngestionPipelineRunner, "run", _run)
    src = tmp_path / "src"
    src.mkdir()
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run-ingestion",
            "--source-directory",
            str(src),
            "--cache-directory",
            str(tmp_path / "cache"),
            "--output-format",
            "json",
        ],
    )
    with pytest.raises(SystemExit) as exc:
        run_ingestion_pipeline.main()
    assert exc.value.code == 128 + signum
    expected = {
        "status": "interrupted",
        "exit_code": 128 + signum,
        "error_type": "Interrupted",
        "pipeline_id": "run-7",
    }
    if waits:
        expected["next_run_writes_from"] = datetime.fromtimestamp(
            until, tz=UTC
        ).isoformat()
    assert _document(capsys.readouterr().out) == expected


def test_ingestion_stopped_after_its_result_prints_one_document(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    # A SIGTERM between the result and the end of pipeline.close() printed
    # an interrupted status after it, and told the user to resume a run
    # that had finished. The runner's own run() prints the result and
    # notes it (reported); only the pipeline is stood in for, its close()
    # stopped by the signal.
    from unified_kg_rag.shared import PipelineInterrupted

    monkeypatch.setattr(console, "stderr", console.stderr)
    monkeypatch.setattr(
        run_ingestion_pipeline, "load_cli_config", lambda _args: Config()
    )
    src = tmp_path / "src"
    src.mkdir()

    class _Pipeline:
        pipeline_id = "run-7"
        next_run_writes_from = 0.0
        executed_stages: frozenset[str] = frozenset()

        def __init__(self, **_kwargs: Any) -> None:
            pass

        def request_stop(self, signum: int) -> None:
            pass

        def close(self) -> None:
            raise PipelineInterrupted(signal.SIGTERM)

    runner_class = run_ingestion_pipeline.IngestionPipelineRunner
    monkeypatch.setattr(run_ingestion_pipeline, "DataIngestionPipeline", _Pipeline)
    monkeypatch.setattr(runner_class, "_require_indexing_endpoints", lambda *_: None)
    monkeypatch.setattr(runner_class, "_handle_metadata_operations", lambda _s: False)
    monkeypatch.setattr(runner_class, "_validate_pipeline_integrity", lambda _s: True)
    monkeypatch.setattr(
        runner_class,
        "_execute_pipeline",
        lambda _s: PipelineContext(
            pipeline_id="run-7",
            config=PipelineConfig(),
            status=PipelineStageStatus.COMPLETED,
            start_time=datetime.now(),
            source_directory=src,
        ),
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run-ingestion",
            "--source-directory",
            str(src),
            "--cache-directory",
            str(tmp_path / "cache"),
            "--output-format",
            "json",
        ],
    )
    with pytest.raises(SystemExit) as exc:
        run_ingestion_pipeline.main()
    assert exc.value.code == 143
    out, err = capsys.readouterr()
    result = _document(out)
    assert (result["pipeline_id"], result["status"]) == ("run-7", "completed")
    assert "--pipeline-id" not in err
    assert "after it finished" in err


@pytest.mark.parametrize("inherited", [signal.default_int_handler, signal.SIG_IGN])
def test_ingestion_stops_on_ctrl_c_as_on_sigterm(inherited: Any) -> None:
    # A Ctrl-C raised KeyboardInterrupt wherever the run was: during the
    # metadata save it failed the save (exit 1) instead of waiting for it,
    # as request_stop does. A SIGINT the parent ignores stays ignored.
    stops: list[int] = []

    class _Pipeline:
        def request_stop(self, signum: int) -> None:
            stops.append(signum)

    runner_class = run_ingestion_pipeline.IngestionPipelineRunner
    previous = {
        signum: signal.getsignal(signum) for signum in (signal.SIGTERM, signal.SIGINT)
    }
    signal.signal(signal.SIGINT, inherited)
    try:
        replaced = runner_class._stop_on_signals(_Pipeline())  # type: ignore[arg-type]
        os.kill(os.getpid(), signal.SIGTERM)
        os.kill(os.getpid(), signal.SIGINT)
    finally:
        for signum, handler in previous.items():
            signal.signal(signum, handler)
    if inherited is signal.SIG_IGN:
        assert set(replaced) == {signal.SIGTERM}
        assert stops == [signal.SIGTERM]
    else:
        assert set(replaced) == {signal.SIGTERM, signal.SIGINT}
        assert stops == [signal.SIGTERM, signal.SIGINT]


@pytest.mark.parametrize("value", ["0", "-3"])
def test_prompt_tuning_rejects_a_non_positive_max_docs(value: str) -> None:
    # Before, --max-docs 0 was accepted and then sampled nothing.
    with pytest.raises(SystemExit) as exc:
        run_prompt_tuning._build_parser().parse_args(
            ["--source-directory", ".", "--max-docs", value]
        )
    assert exc.value.code == 2


def _raise_runtime_error(*_args: object, **_kwargs: object) -> None:
    raise RuntimeError("renderer crashed")


def test_a_failed_json_run_prints_a_failed_status(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    # Before, run-visualization and run-prompt-tuning exited 1 with nothing
    # on stdout in JSON mode, then without the error.
    monkeypatch.setattr(console, "stderr", console.stderr)
    monkeypatch.setattr(run_visualization, "load_cli_config", lambda _args: Config())
    monkeypatch.setattr(run_prompt_tuning, "load_cli_config", lambda _args: Config())
    monkeypatch.setattr(run_visualization, "run_visualization", _raise_runtime_error)
    data = tmp_path / "graph.json"
    data.write_text("{}")
    empty = tmp_path / "empty"
    empty.mkdir()  # no documents: prompt tuning fails
    json_flags = ["--output-format", "json"]
    cases = [
        (
            run_visualization.main,
            ["run-visualization", "--data-path", str(data), *json_flags],
            # An unexpected failure's text masked (conventions.shown_text).
            INTERNAL_ERROR_MESSAGE,
            "RuntimeError",
        ),
        (
            run_prompt_tuning.main,
            ["run-prompt-tuning", "--source-directory", str(empty), *json_flags],
            "No text documents found",
            "RunFailed",
        ),
    ]
    for main, argv, error, kind in cases:
        monkeypatch.setattr(sys, "argv", argv)
        assert main() == 1, argv[0]
        status = _document(capsys.readouterr().out)
        assert error in status.pop("error"), argv[0]
        assert status == {
            "status": "failed",
            "exit_code": 1,
            # The exception it failed with, else a run that failed.
            "error_class": "failure",
            "retryable": False,
            "error_type": kind,
        }, argv[0]


def _json_status(main: Callable[[], object], argv: list[str], capsys: Any) -> Any:
    """The exit code of ``main`` run with ``argv`` and its JSON status."""
    sys.argv = argv
    try:
        code = main()  # run-visualization and run-prompt-tuning return it
    except SystemExit as exc:
        code = exc.code
    return code, _document(capsys.readouterr().out)


@pytest.mark.parametrize(
    ("cli", "error", "code"),
    [
        ("run-rag", ConfigurationError("index built with the registry off"), 2),
        ("run-rag", RuntimeError("store unreachable"), 1),
        ("run-visualization", ConfigurationError("unknown renderer option"), 2),
        ("run-prompt-tuning", ConfigurationError("no tuning model set"), 2),
        ("run-prompt-tuning", RuntimeError("model unreachable"), 1),
    ],
)
def test_a_json_run_failing_while_running_names_the_error(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    cli: str,
    error: Exception,
    code: int,
) -> None:
    def fail(*_args: object, **_kwargs: object) -> None:
        raise error

    monkeypatch.setattr(console, "stderr", console.stderr)
    monkeypatch.setattr(sys, "argv", sys.argv)
    monkeypatch.setattr(run_visualization, "load_cli_config", lambda _args: Config())
    monkeypatch.setattr(run_prompt_tuning, "load_cli_config", lambda _args: Config())
    monkeypatch.setattr(run_rag_chain.RAGChainRunner, "__init__", fail)
    monkeypatch.setattr(run_visualization, "run_visualization", fail)
    monkeypatch.setattr(run_prompt_tuning, "PromptTuner", fail)
    data = tmp_path / "graph.json"
    data.write_text("{}")
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    (corpus / "a.txt").write_text("Vendor ships parts to Buyer.")
    main, argv = {
        "run-rag": (run_rag_chain.main, ["--query", "Who ships?"]),
        "run-visualization": (run_visualization.main, ["--data-path", str(data)]),
        "run-prompt-tuning": (
            run_prompt_tuning.main,
            ["--source-directory", str(corpus)],
        ),
    }[cli]
    got = _json_status(main, [cli, *argv, "--output-format", "json"], capsys)
    assert got == (
        code,
        {
            "status": "failed",
            "exit_code": code,
            # An unexpected failure's text masked (conventions.shown_text).
            "error": conventions.shown_text(error, code),
            "error_class": classify(error).value,
            "retryable": classify(error).retryable,
            "error_type": type(error).__name__,
        },
    )


@pytest.mark.slow
def test_run_rag_refusing_its_configuration_at_startup_exits_2_naming_it(
    tmp_path: Path,
) -> None:
    # The chain is built after the command line is checked: a
    # ConfigurationError it raised (observability on without the otel extra,
    # here) exited 1 with error_type RunFailed and no error, unlike
    # run-ingestion and run-eval. A fresh interpreter, the extra hidden.
    import subprocess

    script = (
        "import sys\n"
        "sys.modules['opentelemetry'] = None\n"
        "from unified_kg_rag.application.cli import launch\n"
        "launch.run_rag()\n"
    )
    env = {
        **{k: v for k, v in os.environ.items() if not k.startswith("UKR__")},
        "UKR__OBSERVABILITY__ENABLED": "true",
        "UKR__LOGGING__LOG_TO_FILE": "false",
    }
    argv = ["--query", "Who ships parts?", "--backend", "local"]
    done = subprocess.run(
        [sys.executable, "-c", script, *argv, "--output-format", "json"],
        capture_output=True,
        text=True,
        timeout=120,
        cwd=tmp_path,
        env=env,
    )
    assert done.returncode == 2, done.stderr
    status = _document(done.stdout)
    assert "OpenTelemetry is not installed" in status.pop("error")
    assert status == {
        "status": "failed",
        "exit_code": 2,
        "error_class": "configuration",
        "retryable": False,
        "error_type": "ConfigurationError",
    }
    assert "Traceback" not in done.stderr


@pytest.mark.parametrize(
    ("error", "code"),
    [
        (ConfigurationError("aws.bedrock.guardrail: check_output is off"), 2),
        (StoreConnectionError("Failed to connect to OpenSearch."), 1),
        (RuntimeError("chain crashed"), 1),
    ],
)
def test_run_rag_classifies_an_error_building_its_chain(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    error: Exception,
    code: int,
) -> None:
    # Every error building the chain exited 1 without naming itself: the
    # ErrorClass map the query path uses decides the exit code now.
    def fail(*_args: object, **_kwargs: object) -> None:
        raise error

    monkeypatch.setattr(console, "stderr", True)
    monkeypatch.setattr(sys, "argv", sys.argv)
    monkeypatch.setattr(run_rag_chain, "_load_chain", lambda: None)
    # Not loaded with _load_chain off: the providers the chain gets.
    monkeypatch.setattr(
        run_rag_chain, "build_providers", lambda *_a, **_k: None, raising=False
    )
    monkeypatch.setattr(run_rag_chain, "GraphRAGChain", fail, raising=False)
    monkeypatch.setitem(conventions._json, "enabled", True)
    monkeypatch.setitem(conventions._json, "printed", False)
    runner = run_rag_chain.RAGChainRunner.__new__(run_rag_chain.RAGChainRunner)
    runner.config = Config()
    runner.metrics_sink = NullMetricsSink()
    with pytest.raises(SystemExit) as exited:
        asyncio.run(runner._initialize_chain())
    assert exited.value.code == code
    status = _document(capsys.readouterr().out)
    assert status == {
        "status": "failed",
        "exit_code": code,
        "error": conventions.shown_text(error, code),
        "error_class": classify(error).value,
        "retryable": classify(error).retryable,
        "error_type": type(error).__name__,
    }


@pytest.mark.parametrize("cli", ["run-rag", "run-visualization", "run-prompt-tuning"])
def test_a_json_run_with_an_unknown_flag_names_it(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], cli: str
) -> None:
    # The CLIs' ArgumentParser exits through usage_error: a plain argparse
    # error printed a status without the error.
    monkeypatch.setattr(console, "stderr", console.stderr)
    monkeypatch.setattr(sys, "argv", sys.argv)
    main, argv = {
        "run-rag": (run_rag_chain.main, ["--query", "Who ships?"]),
        "run-visualization": (run_visualization.main, ["--data-path", "g.json"]),
        "run-prompt-tuning": (run_prompt_tuning.main, ["--source-directory", "c"]),
    }[cli]
    code, status = _json_status(
        main, [cli, *argv, "--bogus", "--output-format", "json"], capsys
    )
    assert code == 2
    assert status.pop("error") == "unrecognized arguments: --bogus"
    assert status == {
        "status": "failed",
        "exit_code": 2,
        "error_class": "invalid_argument",
        "retryable": False,
        "error_type": "UsageError",
    }


def test_an_invalid_visualization_data_file_names_the_error_in_json(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(console, "stderr", console.stderr)
    monkeypatch.setattr(sys, "argv", sys.argv)
    monkeypatch.setattr(run_visualization, "load_cli_config", lambda _args: Config())
    data = tmp_path / "bad.json"
    data.write_text("[]")
    argv = ["--data-path", str(data), "--output-directory", str(tmp_path / "out")]
    code, status = _json_status(
        run_visualization.main,
        ["run-visualization", *argv, "--output-format", "json"],
        capsys,
    )
    assert code == 2
    assert status.pop("error")
    assert status == {
        "status": "failed",
        "exit_code": 2,
        "error_class": "invalid_argument",
        "retryable": False,
        "error_type": "InvalidVisualizationDataError",
    }


def test_prepare_benchmark_ctrl_c_exits_130_without_a_traceback(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    # Before, a Ctrl-C escaped as a KeyboardInterrupt traceback.
    monkeypatch.setattr(console, "stderr", console.stderr)
    source = tmp_path / "dev.jsonl"
    source.write_text("")
    monkeypatch.setattr(prepare_benchmark.musique, "prepare", _raise_interrupt)
    with pytest.raises(SystemExit) as exc:
        prepare_benchmark.main(
            [
                "musique",
                "--output-directory",
                str(tmp_path / "out"),
                "--data-path",
                str(source),
                "--output-format",
                "json",
            ]
        )
    assert exc.value.code == 130
    assert _document(capsys.readouterr().out)["status"] == "interrupted"


def test_prepare_benchmark_structural_ctrl_c_exits_130(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    # The generated benchmark's large size runs for minutes.
    monkeypatch.setattr(console, "stderr", console.stderr)
    monkeypatch.setattr(prepare_benchmark.structural, "prepare", _raise_interrupt)
    with pytest.raises(SystemExit) as exc:
        prepare_benchmark.main(
            [
                "structural",
                "--output-directory",
                str(tmp_path / "out"),
                "--output-format",
                "json",
            ]
        )
    assert exc.value.code == 130
    assert _document(capsys.readouterr().out)["status"] == "interrupted"


@pytest.mark.parametrize(
    "line",
    [
        "[1, 2]",
        '{"id": "x"}',
        '{"id": "x", "question": "q", "answer": "a"}',
        # Wrong types (before, they reached the dataset as is).
        '{"id": "x", "question": 7, "answer": "a", "paragraphs": []}',
        '{"id": "x", "question": "q", "answer": "a", "paragraphs": [],'
        ' "answer_aliases": "a"}',
        '{"id": "x", "question": "q", "answer": "a", "paragraphs": [],'
        ' "answer_aliases": [1]}',
        # Before, these reached eval_data.json or were silently accepted.
        '{"id": "x", "question": "  ", "answer": "a", "paragraphs": []}',
        '{"id": "x", "question": "q", "answer": "a", "paragraphs": [],'
        ' "answerable": "false"}',
        '{"id": "x", "question": "q", "answer": "a",'
        ' "paragraphs": [{"title": "T", "paragraph_text": 3}]}',
        '{"id": "x", "question": "q", "answer": "a", "paragraphs": []}\n'
        '{"id": "x", "question": "q2", "answer": "b", "paragraphs": []}',
    ],
)
def test_a_malformed_musique_item_is_a_usage_error(tmp_path: Path, line: str) -> None:
    # Before, it crashed with a KeyError or AttributeError (exit 1).
    source = tmp_path / "dev.jsonl"
    source.write_text(line + "\n")
    with pytest.raises(SystemExit) as exc:
        prepare_benchmark.main(
            [
                "musique",
                "--output-directory",
                str(tmp_path / "out"),
                "--data-path",
                str(source),
            ]
        )
    assert exc.value.code == 2


@pytest.mark.parametrize(
    ("argv", "error"),
    [
        # An argparse error.
        (
            ["run-rag", "--output-format", "json", "--top-k", "0", "--query", "q"],
            "--top-k",
        ),
        # An unknown flag, and a parser.error call: no exception to name (the
        # status had no error).
        (
            ["run-ingestion", "--output-format", "json", "--no-such-flag"],
            "--no-such-flag",
        ),
        (["run-rag", "--output-format", "json"], "--query"),
        # A config file that fails to load, before json_output ran.
        (
            [
                "run-rag",
                "--output-format=json",
                "--query",
                "q",
                "--config-path",
                "nope.yaml",
            ],
            "nope.yaml",
        ),
        (
            ["run-eval", "--output-format", "json", "--config-path", "nope.yaml"],
            "nope.yaml",
        ),
        (
            ["run-ingestion", "--output-format", "json", "--config-path", "nope.yaml"],
            "nope.yaml",
        ),
    ],
)
def test_an_early_usage_error_still_prints_a_json_status(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    argv: list[str],
    error: str,
) -> None:
    # Before, stdout was empty: the error came before json_output(args).
    monkeypatch.setattr(console, "stderr", console.stderr)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", argv)
    main = {
        "run-rag": run_rag_chain.main,
        "run-eval": run_evaluation.main,
        "run-ingestion": run_ingestion_pipeline.main,
    }[argv[0]]
    with pytest.raises(SystemExit) as exc:
        main()
    assert exc.value.code == 2
    status = _document(capsys.readouterr().out)
    # The error it exited for is named (it was not).
    assert error in status.pop("error")
    assert status == {
        "status": "failed",
        "exit_code": 2,
        "error_class": "invalid_argument",
        "retryable": False,
        "error_type": "UsageError",
    }


@pytest.mark.parametrize(
    ("error", "code"),
    [
        ("refused", 2),
        ("stage", 1),
        ("unexpected", 1),
    ],
)
def test_a_failed_ingestion_status_names_the_error_and_pipeline_id(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    error: str,
    code: int,
) -> None:
    # A run the store refused before any model call printed only
    # {"status": "failed", "exit_code": 2}: no reason and no run to resume.
    # A failed stage and an unexpected error name them too.
    from unified_kg_rag.shared.exceptions import (
        PipelineExecutionError,
        StoreRequestRejectedError,
        with_own_text,
    )

    raised = {
        "refused": StoreRequestRejectedError("unknown setting [index.refresh_intervl]"),
        # As the runner raises it: of the stages' recorded errors.
        "stage": with_own_text(PipelineExecutionError("stage 'indexing' failed")),
        "unexpected": RuntimeError("boom"),
    }[error]
    monkeypatch.setattr(console, "stderr", console.stderr)
    monkeypatch.chdir(tmp_path)
    (tmp_path / "src").mkdir()
    monkeypatch.setattr(
        sys,
        "argv",
        ["run-ingestion", "--output-format", "json", "--source-directory", "src"],
    )

    def failed(self) -> None:
        self.pipeline = MagicMock(pipeline_id="run-7")
        raise raised

    monkeypatch.setattr(run_ingestion_pipeline.IngestionPipelineRunner, "run", failed)
    with pytest.raises(SystemExit) as exc:
        run_ingestion_pipeline.main()
    assert exc.value.code == code
    assert _document(capsys.readouterr().out) == {
        "status": "failed",
        "exit_code": code,
        "error": conventions.shown_text(raised, code),
        "error_class": classify(raised).value,
        "retryable": classify(raised).retryable,
        "error_type": type(raised).__name__,
        "pipeline_id": "run-7",
    }


def test_a_stopped_cli_exits_without_joining_the_threads_it_abandoned() -> None:
    # Old behaviour: the SystemExit(143) left the interpreter joining the
    # threads of the work the stop abandoned (a model call in flight), so a
    # stopped task lived on for as long as that call took.
    import subprocess
    import textwrap
    import time

    script = textwrap.dedent("""
        import json, os, signal, threading, time
        from unified_kg_rag.application.cli.conventions import (
            exits_on_sigterm, json_output, print_json,
        )
        import argparse

        @exits_on_sigterm
        def main():
            json_output(argparse.Namespace(output_format="json"))
            threading.Thread(target=time.sleep, args=(30,)).start()
            os.kill(os.getpid(), signal.SIGTERM)
            time.sleep(5)

        main()
    """)
    started = time.time()
    result = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, timeout=60
    )
    assert result.returncode == 143
    assert time.time() - started < 20
    assert _document(result.stdout) == {
        "status": "interrupted",
        "exit_code": 143,
        "error_type": "Interrupted",
    }


@pytest.mark.parametrize("code", [1, 2])
def test_a_json_run_that_exits_with_an_error_prints_a_failed_status(
    capsys, monkeypatch, code: int
) -> None:
    monkeypatch.setattr(console, "stderr", console.stderr)

    @exits_on_sigterm
    def main() -> None:
        json_output(argparse.Namespace(output_format="json"))
        raise SystemExit(code)

    with pytest.raises(SystemExit):
        main()
    assert _document(capsys.readouterr().out) == {
        "status": "failed",
        "exit_code": code,
        "error_class": "invalid_argument" if code == 2 else "failure",
        "retryable": False,
        "error_type": "UsageError" if code == 2 else "RunFailed",
    }


def test_a_stopped_cli_leaves_no_pool_worker_running(tmp_path: Path) -> None:
    # Old behaviour: os._exit left the abandoned process pool's workers
    # running on (a local kill; a container stops them with the task).
    import subprocess
    import textwrap
    import time

    pids = tmp_path / "workers"
    script = textwrap.dedent(f"""
        import os, signal, threading, time
        from concurrent.futures import ProcessPoolExecutor
        from unified_kg_rag.application.cli.conventions import exits_on_sigterm
        from unified_kg_rag.shared.utils.concurrency import shut_down_after

        @exits_on_sigterm
        def main():
            with shut_down_after(ProcessPoolExecutor(max_workers=2)) as ex:
                futures = [ex.submit(time.sleep, 30) for _ in range(4)]
                time.sleep(1)
                with open({str(pids)!r}, "w") as f:
                    f.write(" ".join(str(p) for p in ex._processes))
                os.kill(os.getpid(), signal.SIGTERM)
                futures[0].result()

        main()
    """)
    workers: list[int] = []
    try:
        # No pipes: a worker left running would hold them open.
        result = subprocess.run(
            [sys.executable, "-c", script],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=60,
        )
        workers = [int(pid) for pid in pids.read_text().split()]
        assert result.returncode == 143
        assert len(workers) == 2
        time.sleep(0.5)
        for pid in workers:
            with pytest.raises(ProcessLookupError):
                os.kill(pid, 0)
    finally:
        for pid in workers:  # never leave one running, whatever failed
            try:
                os.kill(pid, signal.SIGKILL)
            except ProcessLookupError:
                pass


def test_an_explicit_argv_decides_json_output(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    # main(argv) is read for --output-format json, not sys.argv, and the
    # console moves to stderr before main runs, so an early error is JSON.
    monkeypatch.setattr(console, "stderr", False)
    monkeypatch.setattr(sys, "argv", ["run-rag"])
    seen: list[bool] = []

    @exits_on_sigterm
    def main(argv: list[str]) -> int:
        seen.append(console.stderr)
        raise SystemExit(2)

    with pytest.raises(SystemExit):
        main(["--output-format", "json"])
    assert seen == [True]
    assert _document(capsys.readouterr().out) == {
        "status": "failed",
        "exit_code": 2,
        "error_class": "invalid_argument",
        "retryable": False,
        "error_type": "UsageError",
    }


def _run_cli_script(body: str) -> Any:
    import subprocess
    import textwrap

    script = textwrap.dedent("""
        import atexit, logging, logging.handlers, os, signal, sys, threading, time
        from unified_kg_rag.application.cli.conventions import exits_on_sigterm
        from unified_kg_rag.shared import observability
        """) + textwrap.dedent(body)
    return subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, timeout=60
    )


def test_ctrl_c_ends_the_process_at_once_after_flushing() -> None:
    # The KeyboardInterrupt path exits at once too (130), and the tracing
    # backend and buffered log handlers are flushed before it does.
    import time

    started = time.time()
    result = _run_cli_script("""
        class Backend:
            def shutdown(self):
                print("tracing flushed", flush=True)

        observability.install(Backend())
        target = logging.StreamHandler(sys.stdout)
        logging.getLogger("t").addHandler(
            logging.handlers.MemoryHandler(100, flushLevel=100, target=target)
        )

        @exits_on_sigterm
        def main():
            logging.getLogger("t").warning("buffered log line")
            threading.Thread(target=time.sleep, args=(30,)).start()
            raise KeyboardInterrupt

        main()
        """)
    assert result.returncode == 130
    assert time.time() - started < 20
    assert "tracing flushed" in result.stdout
    assert "buffered log line" in result.stdout


def test_a_failed_cli_exits_normally() -> None:
    # Only a signal's exit code (above 128) ends the process at once: an
    # ordinary failure (exit 1) still runs the interpreter's exit handlers.
    result = _run_cli_script("""
        atexit.register(lambda: print("exit handlers ran", flush=True))

        @exits_on_sigterm
        def main():
            raise SystemExit(1)

        main()
        """)
    assert result.returncode == 1
    assert "exit handlers ran" in result.stdout


def test_a_stopped_ingestion_says_when_the_next_run_may_write() -> None:
    import time
    from types import SimpleNamespace

    from unified_kg_rag.application.cli.run_ingestion_pipeline import _next_run_wait

    waiting = SimpleNamespace(
        pipeline=SimpleNamespace(next_run_writes_from=time.time() + 185)
    )
    assert "waits until" in _next_run_wait(waiting)  # type: ignore[arg-type]
    done = SimpleNamespace(pipeline=SimpleNamespace(next_run_writes_from=0.0))
    assert _next_run_wait(done) == ""  # type: ignore[arg-type]
    assert _next_run_wait(None) == ""


def test_a_finished_cli_writes_its_json_document_to_a_pipe() -> None:
    # The process ends with os._exit: stdout, a block-buffered pipe here,
    # must be flushed first or the result is lost.
    result = _run_cli_script("""
        import argparse
        from unified_kg_rag.application.cli.conventions import json_output, print_json

        @exits_on_sigterm
        def main():
            json_output(argparse.Namespace(output_format="json"))
            print_json({"status": "completed"})
            return 0

        sys.exit(main())
        """)
    assert result.returncode == 0, result.stderr
    assert _document(result.stdout) == _COMPLETED


def test_a_finished_cli_shuts_its_tracing_backend_down() -> None:
    result = _run_cli_script("""
        class Backend:
            def shutdown(self):
                print("tracing flushed", flush=True)

        observability.install(Backend())

        @exits_on_sigterm
        def main():
            return 0

        sys.exit(main())
        """)
    assert result.returncode == 0, result.stderr
    assert "tracing flushed" in result.stdout


def test_a_ctrl_c_stop_the_watchdog_ends_exits_130() -> None:
    result = _run_cli_script("""
        import argparse, asyncio
        from unified_kg_rag.application.cli import conventions
        from unified_kg_rag.application.cli.conventions import json_output, stoppable

        conventions._STOP_GRACE_SECONDS = 0.5
        signal.signal(signal.SIGINT, signal.default_int_handler)

        async def run():
            os.kill(os.getpid(), signal.SIGINT)
            try:
                await asyncio.sleep(30)
            finally:
                time.sleep(30)  # a cleanup that hangs

        @exits_on_sigterm
        def main():
            json_output(argparse.Namespace(output_format="json"))
            asyncio.run(stoppable(run()))

        main()
        """)
    assert result.returncode == 130, result.stderr
    assert _document(result.stdout) == {
        "status": "interrupted",
        "exit_code": 130,
        "error_type": "Interrupted",
    }


class TestStopsInTheLoop:
    """A stop cancels the CLI's task from the signal handler."""

    def test_a_stop_while_the_loop_waits_on_io_cancels_at_once(self) -> None:
        # The signal lands while the loop blocks in select() with nothing
        # ready: a cancel scheduled without waking the loop
        # (call_soon_threadsafe) waited out the sleep.
        import asyncio
        import threading
        import time

        async def run() -> int:
            # From here main()'s handler is installed: a stop before it, on
            # a paused runner, ended the test process.
            threading.Timer(0.3, os.kill, (os.getpid(), signal.SIGTERM)).start()
            await asyncio.sleep(60)
            return 0

        @exits_on_sigterm
        def main() -> int:
            return asyncio.run(stoppable(run()))

        started = time.monotonic()
        with pytest.raises(SystemExit) as exc:
            main()
        assert exc.value.code == 143
        # Under load a prompt cancel took 3.65 s; waiting out the sleep, 60 s.
        assert time.monotonic() - started < 30

    def test_a_second_stop_does_not_cancel_the_cleanup(self) -> None:
        # In the process, a second Ctrl-C leaves the task's finally awaits
        # (an aclose) alone; outside the test suite it ends the process.
        import asyncio

        events: list[str] = []

        async def run() -> int:
            try:
                os.kill(os.getpid(), signal.SIGINT)
                await asyncio.sleep(5)
            finally:
                os.kill(os.getpid(), signal.SIGINT)
                try:
                    await asyncio.sleep(0.2)
                    events.append("closed")
                except asyncio.CancelledError:
                    events.append("cleanup cancelled")
                    raise
            return 0

        @exits_on_sigterm
        def main() -> int:
            return asyncio.run(stoppable(run()))

        with pytest.raises(SystemExit) as exc:
            main()
        assert exc.value.code == 130
        assert events == ["closed"]

    def test_after_an_interruptible_prompt_a_stop_cancels_again(self) -> None:
        import asyncio

        events: list[str] = []

        async def run() -> int:
            with interruptible():
                pass  # the prompt returned
            try:
                os.kill(os.getpid(), signal.SIGTERM)
                events.append("next await")
                await asyncio.sleep(5)
            except asyncio.CancelledError:
                events.append("cancelled")
                raise
            return 0

        @exits_on_sigterm
        def main() -> int:
            return asyncio.run(stoppable(run()))

        with pytest.raises(SystemExit) as exc:
            main()
        assert exc.value.code == 143
        assert events == ["next await", "cancelled"]


def _stopped_work(events: list[str]):  # noqa: ANN202
    """A CLI's work: SIGTERM arrives while it awaits. Run as the stoppable
    task, it is cancelled there (its ``finally`` blocks run); otherwise the
    stop raises into the loop's own code and the work never hears of it."""

    async def work(*_args: object, **_kwargs: object) -> int:
        try:
            os.kill(os.getpid(), signal.SIGTERM)
            await asyncio.sleep(5)
            events.append("slept")
        except asyncio.CancelledError:
            events.append("cancelled")
            raise
        return 0

    return work


@pytest.mark.parametrize("cli", ["run-rag", "run-eval", "run-prompt-tuning"])
def test_a_stop_cancels_each_query_clis_work_and_closes_its_chain(
    cli: str, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    events: list[str] = []
    work = _stopped_work(events)
    if cli == "run-rag":
        monkeypatch.setattr(run_rag_chain, "async_main", work)
        main, argv = run_rag_chain.main, ["run-rag", "--query", "Who ships?"]
    elif cli == "run-eval":

        class Chain:
            def __init__(self, _config: Config) -> None:
                pass

            async def aclose(self) -> None:
                events.append("chain closed")

        class Runner:
            def __init__(self, *_args: object) -> None:
                pass

            run = staticmethod(work)

        monkeypatch.setattr(run_evaluation, "_load_evaluation", lambda: None)
        monkeypatch.setattr(run_evaluation, "load_cli_config", lambda _a: Config())
        monkeypatch.setattr(run_evaluation, "missing_endpoints_error", lambda *_a: None)
        monkeypatch.setattr(run_evaluation, "GraphRAGChain", Chain, raising=False)
        monkeypatch.setattr(run_evaluation, "EvaluationRunner", Runner)
        data = tmp_path / "eval.json"
        data.write_text("[]")
        main, argv = run_evaluation.main, ["run-eval", "--data-path", str(data)]
    else:

        class Tuner:
            def __init__(self, _config: Config) -> None:
                pass

            tune = staticmethod(work)

        corpus = tmp_path / "corpus"
        corpus.mkdir()
        (corpus / "a.txt").write_text("Vendor ships parts to Buyer.")
        monkeypatch.setattr(run_prompt_tuning, "load_cli_config", lambda _a: Config())
        monkeypatch.setattr(run_prompt_tuning, "PromptTuner", Tuner)
        main = run_prompt_tuning.main
        argv = ["run-prompt-tuning", "--source-directory", str(corpus)]
        argv += ["--output-path", str(tmp_path / "tuned.yaml")]
    monkeypatch.setattr(sys, "argv", argv)

    with pytest.raises(SystemExit) as exc:
        main()

    assert exc.value.code == 143
    closed = ["chain closed"] if cli == "run-eval" else []
    assert events == ["cancelled", *closed]


def test_a_stop_at_the_interactive_prompt_ends_the_session_at_once(mocker) -> None:
    # The prompt blocks the loop's thread: a cancel would wait for a line,
    # so the stop raises there.
    import time

    from tests.unit.test_cli_ux import _interactive_runner

    events: list[str] = []
    runner, _ = _interactive_runner(mocker, [])

    def prompt(*_args: object) -> str:
        os.kill(os.getpid(), signal.SIGTERM)
        time.sleep(2)
        events.append("a line read")
        return "quit"

    mocker.patch.object(run_rag_chain.console, "input", side_effect=prompt)

    @exits_on_sigterm
    def main() -> None:
        asyncio.run(stoppable(runner._interactive_mode()))

    with pytest.raises(SystemExit) as exc:
        main()
    assert exc.value.code == 143
    assert events == []


# --- one failure schema --------------------------------------------------


async def test_a_failed_run_rag_query_has_the_failure_keys(mocker) -> None:
    # A failed query printed {"success": false, "error": ...}, a run that
    # failed before it {"status": "failed", "exit_code": ...}: one schema
    # now, with the error's type; success stays for existing consumers.
    from unified_kg_rag.application.retrieval.rag_chain import RAGInput
    from unified_kg_rag.shared import QueryTimeoutError

    runner = object.__new__(run_rag_chain.RAGChainRunner)
    runner.args = run_rag_chain.CommandLineInterface._setup_arguments().parse_args(
        ["-q", "hi"]
    )
    runner.metrics_sink = MagicMock()
    runner.rag_chain = MagicMock()
    runner.rag_chain.ainvoke = mocker.AsyncMock(
        side_effect=QueryTimeoutError(
            "search.query_timeout_seconds (90 s) passed", timeout_seconds=90
        )
    )
    result = await runner._run_query(RAGInput(query="hi", conversation_id="c-1"))
    assert result == {
        "success": False,
        "status": "failed",
        "exit_code": 1,
        "error": "search.query_timeout_seconds (90 s) passed",
        "error_class": "timeout",
        "retryable": True,
        "error_type": "QueryTimeoutError",
        "conversation_id": "c-1",
    }

    # processing.ignore_errors: the degraded answer names the error's type.
    degraded = MagicMock()
    degraded.model_dump.return_value = {
        "answer": "sorry",
        "metadata": {
            "error": True,
            "error_type": "StoreConnectionError",
            "error_class": "store_unreachable",
        },
        "search_results": {"metadata": {"error": "Neptune down"}},
    }
    runner.rag_chain.ainvoke = mocker.AsyncMock(return_value=degraded)
    result = await runner._run_query(RAGInput(query="hi"))
    assert result["success"] is False
    assert (result["status"], result["exit_code"]) == ("failed", 1)
    assert (result["error"], result["error_type"]) == (
        "Neptune down",
        "StoreConnectionError",
    )


async def test_a_failed_run_rag_query_shows_an_unexpected_failure_masked_once(
    mocker, capsys: pytest.CaptureFixture[str]
) -> None:
    # Regression (rv29): the text of an unexpected failure (a provider's
    # reply quoting the prompt) was printed and put in the JSON "error",
    # and the text output printed it twice ("Error executing query:" and
    # "Error:").
    from unified_kg_rag.application.retrieval.rag_chain import RAGInput
    from unified_kg_rag.shared.exceptions import INTERNAL_ERROR_MESSAGE

    runner = object.__new__(run_rag_chain.RAGChainRunner)
    runner.args = run_rag_chain.CommandLineInterface._setup_arguments().parse_args(
        ["-q", "hi"]
    )
    runner.metrics_sink = MagicMock()
    runner.rag_chain = MagicMock()
    runner.rag_chain.ainvoke = mocker.AsyncMock(
        side_effect=RuntimeError("Quokkasecret provider reply")
    )
    raised = await runner._run_query(RAGInput(query="hi"))
    degraded = MagicMock()
    degraded.model_dump.return_value = {
        "answer": "sorry",
        "metadata": {"error": True, "error_type": "RuntimeError"},
        "search_results": {"metadata": {"error": "Quokkasecret provider reply"}},
    }
    runner.rag_chain.ainvoke = mocker.AsyncMock(return_value=degraded)
    absorbed = await runner._run_query(RAGInput(query="hi"))
    for result in (raised, absorbed):
        # Named by its type before the generic message.
        assert result["error"] == f"RuntimeError: {INTERNAL_ERROR_MESSAGE}"
        assert result["error_class"] == "failure"
        run_rag_chain.RAGChainRunner._print_result(result)
    printed = capsys.readouterr()
    assert "Quokkasecret" not in printed.out + printed.err
    assert printed.out.count("\nError: ") == 2  # once per query
    assert "Error executing query" not in printed.out


def test_a_failing_run_eval_result_has_the_failure_keys() -> None:
    failure = run_evaluation.EvaluationRunner._failure
    assert failure(0, [], [], None) == {}
    assert failure(1, ["local: 3 of 10 queries failed"], ["f1 < 0.5"], None) == {
        "status": "failed",
        "exit_code": 1,
        "error": "local: 3 of 10 queries failed; f1 < 0.5",
        "error_class": "failure",
        "retryable": False,
        "error_type": "FailureBudgetExceeded",
    }
    assert failure(1, [], ["f1 < 0.5"], None)["error_type"] == "RegressionGateFailed"
    assert failure(1, [], [], OSError("upload refused"))["error_type"] == "OSError"


def test_a_refused_config_names_its_error_type(capsys, monkeypatch) -> None:
    from unified_kg_rag.application.cli import conventions
    from unified_kg_rag.application.cli.config_args import exit_on_config_error

    monkeypatch.setattr(conventions, "_json", {"enabled": True, "printed": False})
    with pytest.raises(SystemExit) as exited, exit_on_config_error():
        raise ConfigurationError("models.default is required")
    assert exited.value.code == 2
    status = _document(capsys.readouterr().out)
    assert status == {
        "status": "failed",
        "exit_code": 2,
        "error": "models.default is required",
        "error_class": "configuration",
        "retryable": False,
        "error_type": "ConfigurationError",
    }


def test_ingestion_json_result_counts_quarantined_and_deferred_documents() -> None:
    # rv26: a poison document quarantined, and those a dying run deferred,
    # were in no JSON count; the quarantined one fails --max-failure-rate.
    from unified_kg_rag.application.cli.run_ingestion_pipeline import (
        _document_failures,
    )
    from unified_kg_rag.domain.models import DocumentDelta

    context = _ingested()
    context.incremental_delta = DocumentDelta(
        new=["n1"], quarantined=["q1"], deferred=["d1", "d2"]
    )
    result = _ingestion_runner(None)._json_result(context)
    assert (result["documents_quarantined"], result["documents_deferred"]) == (1, 2)
    failed, total = _document_failures(context)
    assert (failed, total) == (1, len(context.documents) + 1)


def test_ingestion_stopped_at_its_budget_exits_1_naming_the_id(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    # A run stopped at processing.max_run_* is no signal's stop (not 130):
    # it exits 1 with its error, the pipeline id to resume with in the
    # status.
    from types import SimpleNamespace

    from unified_kg_rag.domain.pricing import ModelPrice
    from unified_kg_rag.shared.exceptions import RunBudgetExhausted

    monkeypatch.setattr(console, "stderr", console.stderr)
    config = Config()
    config.models.prices = {
        "model-a": ModelPrice(
            input_per_million_tokens=2.0, output_per_million_tokens=10.0
        )
    }
    monkeypatch.setattr(run_ingestion_pipeline, "load_cli_config", lambda _args: config)
    counts = {"llm_calls": 5, "input_tokens": 1_000_000, "output_tokens": 100_000}
    # What the stopped run's stages paid for (the stopped stage's included).
    usage = {**counts, "by_model": {"model-a": counts}, "stages": {}}

    def _run(self: run_ingestion_pipeline.IngestionPipelineRunner) -> None:
        self.pipeline = SimpleNamespace(  # type: ignore[assignment]
            pipeline_id="run-8", next_run_writes_from=0.0, token_usage=usage
        )
        raise RunBudgetExhausted(
            "the run reached processing.max_run_model_calls 5",
            limit="processing.max_run_model_calls",
            value=5,
        )

    monkeypatch.setattr(run_ingestion_pipeline.IngestionPipelineRunner, "run", _run)
    src = tmp_path / "src"
    src.mkdir()
    argv = ["run-ingestion", "--source-directory", str(src), "--output-format", "json"]
    monkeypatch.setattr(sys, "argv", [*argv, "--cache-directory", str(tmp_path / "c")])
    with pytest.raises(SystemExit) as exc:
        run_ingestion_pipeline.main()
    assert exc.value.code == 1
    status = json.loads(capsys.readouterr().out)
    assert status["error_type"] == "RunBudgetExhausted"
    # One class on every surface: the limit the run reached.
    assert status["error_class"] == "limit_exceeded"
    assert status["pipeline_id"] == "run-8"
    assert "max_run_model_calls" in status["error"]
    # Regression (rv33 obs 1): the calls a stopped run paid for, and their
    # price, were in no output.
    assert status["token_usage"] == usage
    assert status["cost_usd"] == pytest.approx(3.0)


def test_a_budget_in_usd_with_an_unpriced_model_is_refused_before_any_stage(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """processing.max_run_usd with a model models.prices does not price
    stopped the run at its first model call, after parsing and chunking, as
    a budget stop (exit 1, "raise the budget"), when the fix is a price
    (rv42): refused first, a configuration error (exit 2) naming it."""
    from unified_kg_rag.domain.models import ModelRole
    from unified_kg_rag.domain.pricing import ModelPrice

    monkeypatch.setattr(console, "stderr", console.stderr)
    # The JSON status run-ingestion --output-format json turns on.
    monkeypatch.setitem(conventions._json, "enabled", True)
    monkeypatch.setitem(conventions._json, "printed", False)
    config = Config()
    config.processing.max_run_usd = 5.0
    priced = str(config.model_id(ModelRole.GRAPH_EXTRACTION))
    unpriced = str(config.model_id(ModelRole.DESCRIPTION_SUMMARY))
    assert priced != unpriced
    config.models.prices = {
        priced: ModelPrice(input_per_million_tokens=3, output_per_million_tokens=15)
    }
    src = tmp_path / "src"
    src.mkdir()
    args = run_ingestion_pipeline.CommandLineInterface._setup_arguments().parse_args(
        ["--source-directory", str(src), "--output-format", "json"]
    )
    monkeypatch.setattr(run_ingestion_pipeline, "load_cli_config", lambda _args: config)
    runner = run_ingestion_pipeline.IngestionPipelineRunner(args)
    pipeline_config = runner._create_pipeline_config()
    with pytest.raises(SystemExit) as exc:
        runner._require_budget_prices(pipeline_config)
    assert exc.value.code == 2
    status = json.loads(capsys.readouterr().out)
    assert status["error_class"] == "configuration"
    assert f"models.prices entry for {unpriced} (" in status["error"]
    assert priced not in status["error"]
    # Priced, or with no USD budget, it runs.
    config.models.prices[unpriced] = ModelPrice(
        input_per_million_tokens=1, output_per_million_tokens=5
    )
    runner._require_budget_prices(pipeline_config)
    config.models.prices = {}
    config.processing.max_run_usd = None
    runner._require_budget_prices(pipeline_config)


def test_run_ingestion_estimate_prints_the_estimate_and_runs_nothing(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(console, "stderr", console.stderr)
    config = Config()
    config.processing.chunking.chunker_type = "simple"  # type: ignore[assignment]
    monkeypatch.setattr(run_ingestion_pipeline, "load_cli_config", lambda _args: config)
    monkeypatch.setattr(
        run_ingestion_pipeline.IngestionPipelineRunner,
        "_execute_pipeline",
        lambda self: pytest.fail("ran the pipeline"),
    )
    src = tmp_path / "src"
    src.mkdir()
    (src / "contract.txt").write_text("Vendor supplies widgets to Buyer. " * 20)
    cache = tmp_path / "cache"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run-ingestion",
            "--source-directory",
            str(src),
            "--cache-directory",
            str(cache),
            "--estimate",
            "--output-format",
            "json",
        ],
    )
    run_ingestion_pipeline.main()
    estimate = json.loads(capsys.readouterr().out)
    assert estimate["documents"] == 1 and estimate["text_units"] >= 1
    assert [s["stage"] for s in estimate["stages"]] == [
        "graph_extraction",
        "gleaning",
        "community_detection",
    ]
    assert estimate["stages"][-1]["bound"] == "about"
    assert estimate["usd"] is None and estimate["unpriced_models"]
    assert set(estimate["not_estimated"]) == {"graph_resolution"}
    # An estimate writes nothing.
    assert not cache.exists()


@pytest.mark.parametrize("files", [[], ["scan.tiff"]])
def test_run_ingestion_estimate_without_a_file_to_read_names_the_directory(
    files: list[str],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(run_ingestion_pipeline, "load_cli_config", lambda _: Config())
    src = tmp_path / "src"
    src.mkdir()
    for name in files:
        (src / name).touch()
    args = ["--source-directory", str(src), "--cache-directory", str(tmp_path / "c")]
    monkeypatch.setattr(
        sys,
        "argv",
        ["run-ingestion", *args, "--estimate", "--output-format", "json"],
    )
    with pytest.raises(SystemExit) as stopped:
        run_ingestion_pipeline.main()
    assert stopped.value.code == 1
    assert json.loads(capsys.readouterr().out)["error"].startswith(
        f"No source file below '{src}' could be read"
    )


def test_run_ingestion_estimate_reads_enabled_stages_and_notes_only_its_stages(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    # Regression: --estimate priced every configured
    # stage whatever --enabled-stages ran, and its gleaning footnote showed
    # with gleaning off.
    monkeypatch.setattr(console, "stderr", console.stderr)
    config = Config()
    config.processing.chunking.chunker_type = "simple"  # type: ignore[assignment]
    monkeypatch.setattr(run_ingestion_pipeline, "load_cli_config", lambda _args: config)
    src = tmp_path / "src"
    src.mkdir()
    (src / "contract.txt").write_text("Vendor supplies widgets to Buyer. " * 20)
    base = ["run-ingestion", "--source-directory", str(src), "--estimate"]
    stages = "DOCUMENT_PARSING,DOCUMENT_LOADING,TEXT_CHUNKING,GRAPH_EXTRACTION"
    monkeypatch.setattr(
        sys,
        "argv",
        [*base, "--enabled-stages", stages, "--output-format", "json"],
    )
    run_ingestion_pipeline.main()
    estimate = json.loads(capsys.readouterr().out)
    assert [s["stage"] for s in estimate["stages"]] == ["graph_extraction"]
    monkeypatch.setattr(sys, "argv", [*base, "--enabled-stages", stages])
    run_ingestion_pipeline.main()
    printed = capsys.readouterr()
    assert "gleaning" not in (printed.out + printed.err).lower()


def test_run_ingestion_estimate_table_keeps_model_ids_whole_at_80_columns(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    # Regression (rv48 surfaces L1): at 80 columns (a pipe, a CI log) the
    # Stage and Model cells were cut short, so the Sonnet and the Haiku rows
    # both read "global.anthro…".
    import io

    from rich.console import Console

    out = io.StringIO()
    monkeypatch.setattr(run_ingestion_pipeline, "console", Console(file=out, width=80))
    config = Config()
    config.processing.chunking.chunker_type = "simple"  # type: ignore[assignment]
    monkeypatch.setattr(run_ingestion_pipeline, "load_cli_config", lambda _args: config)
    src = tmp_path / "src"
    src.mkdir()
    (src / "contract.txt").write_text("Vendor supplies widgets to Buyer. " * 20)
    monkeypatch.setattr(
        sys, "argv", ["run-ingestion", "--source-directory", str(src), "--estimate"]
    )
    run_ingestion_pipeline.main()
    printed = out.getvalue()
    assert "graph_extract" in printed
    assert "\u2026" not in printed


@pytest.mark.parametrize(
    ("model", "note"),
    [
        ("anthropic.claude-sonnet-5-5", None),
        ("global.anthropic.claude-haiku-5-5", "ratio"),
        ("anthropic.claude-haiku-4-5-20251001-v1:0", "warning"),
    ],
)
def test_run_ingestion_estimate_names_rows_on_another_model_than_their_rate(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, model: str, note: str | None
) -> None:
    # The output rates are Sonnet 5.5's; a Haiku build was estimated 43% low
    # with nothing on screen saying so. A model with a measured output ratio
    # is estimated at it, which a note names; one without is warned of.
    import io

    from rich.console import Console

    out = io.StringIO()
    monkeypatch.setattr(run_ingestion_pipeline, "console", Console(file=out, width=200))
    config = Config()
    config.processing.chunking.chunker_type = "simple"  # type: ignore[assignment]
    config.models.default = model
    monkeypatch.setattr(run_ingestion_pipeline, "load_cli_config", lambda _args: config)
    src = tmp_path / "src"
    src.mkdir()
    (src / "contract.txt").write_text("Vendor supplies widgets to Buyer. " * 20)
    monkeypatch.setattr(
        sys, "argv", ["run-ingestion", "--source-directory", str(src), "--estimate"]
    )
    run_ingestion_pipeline.main()
    printed = " ".join(out.getvalue().split())
    noted = "rates measured on anthropic.claude-sonnet-5-5" in printed
    scaled = (
        f"times the output ratio measured for {model} (graph_extraction 1.79x, "
        "gleaning 1.83x, community_detection 2.42x)" in printed
    )
    warned = f"no output ratio was measured for {model}" in printed
    assert (noted, scaled, warned) == (
        note is not None,
        note == "ratio",
        note == "warning",
    ), printed


@pytest.mark.parametrize("translated", [False, True])
def test_run_ingestion_estimate_names_the_rows_no_build_measured(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, translated: bool
) -> None:
    # The first note says the output rates are measured; the claims' and a
    # translation's are not, and nothing on screen said so.
    import io

    from rich.console import Console

    out = io.StringIO()
    monkeypatch.setattr(run_ingestion_pipeline, "console", Console(file=out, width=200))
    config = Config()
    config.processing.chunking.chunker_type = "simple"  # type: ignore[assignment]
    monkeypatch.setattr(run_ingestion_pipeline, "load_cli_config", lambda _args: config)
    src = tmp_path / "src"
    src.mkdir()
    (src / "contract.txt").write_text("Vendor supplies widgets to Buyer. " * 20)
    monkeypatch.setattr(
        sys, "argv", ["run-ingestion", "--source-directory", str(src), "--estimate"]
    )
    run_ingestion_pipeline.main()
    assert "not measured on a build" not in out.getvalue()
    config.processing.claim_extraction.enabled = True
    if translated:
        config.processing.translation.enabled = True
        config.processing.translation.target_language = "ko"  # type: ignore[assignment]
    run_ingestion_pipeline.main()
    rows = "translation, claim_extraction" if translated else "claim_extraction"
    printed = " ".join(out.getvalue().split())
    assert f"Output rates assumed, not measured on a build: {rows}." in printed, printed
    # Nor does the line on models without a ratio name them.
    assert "are at the rates measured on" not in printed, printed


def test_a_budget_stop_prints_the_pipeline_id_to_resume_with(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    # Regression: the text said "re-run with the same
    # pipeline id" without naming it (a generated one, without
    # --pipeline-id).
    from types import SimpleNamespace

    from unified_kg_rag.shared.exceptions import RunBudgetExhausted

    monkeypatch.setattr(console, "stderr", console.stderr)
    monkeypatch.setattr(
        run_ingestion_pipeline, "load_cli_config", lambda _args: Config()
    )

    def _run(self: run_ingestion_pipeline.IngestionPipelineRunner) -> None:
        self.pipeline = SimpleNamespace(  # type: ignore[assignment]
            pipeline_id="run-generated-8",
            next_run_writes_from=0.0,
            token_usage={"llm_calls": 5, "input_tokens": 900, "output_tokens": 40},
        )
        raise RunBudgetExhausted(
            "the run reached processing.max_run_model_calls 5",
            limit="processing.max_run_model_calls",
            value=5,
        )

    monkeypatch.setattr(run_ingestion_pipeline.IngestionPipelineRunner, "run", _run)
    src = tmp_path / "src"
    src.mkdir()
    monkeypatch.setattr(sys, "argv", ["run-ingestion", "--source-directory", str(src)])
    with pytest.raises(SystemExit):
        run_ingestion_pipeline.main()
    printed = capsys.readouterr()
    text = " ".join((printed.out + printed.err).split())
    assert "--pipeline-id run-generated-8" in text
    assert "It made 5 model calls (900 input / 40 output tokens)." in text


def test_a_runs_json_prices_its_usage_only_when_every_model_has_a_price() -> None:
    # cost_usd of a budget stop's status (rv33 obs 1).
    from unified_kg_rag.domain.pricing import ModelPrice

    counts = {"llm_calls": 1, "input_tokens": 1_000_000, "output_tokens": 0}
    usage = {**counts, "by_model": {"model-a": counts, "model-b": counts}}
    config = Config()
    assert run_ingestion_pipeline._usage_fields(config, usage) == {"token_usage": usage}
    price = ModelPrice(input_per_million_tokens=2.0, output_per_million_tokens=10.0)
    config.models.prices = {"model-a": price}
    assert "cost_usd" not in run_ingestion_pipeline._usage_fields(config, usage)
    config.models.prices["model-b"] = price
    fields = run_ingestion_pipeline._usage_fields(config, usage)
    assert fields["cost_usd"] == pytest.approx(4.0)


def test_every_query_surface_s_metrics_help_names_every_query_metric() -> None:
    """The --metrics-sink help of run-rag, run-mcp-server and run-console
    left query_limited out (rv42). docs/reference/cli.md is the parsers' help
    (test_cli_reference checks it is current)."""
    from unified_kg_rag.shared import metrics

    names = [
        getattr(metrics, n)
        for n in dir(metrics)
        if n.startswith("QUERY_") and n.endswith("_METRIC")
    ]
    reference = (Path(__file__).parents[2] / "docs/reference/cli.md").read_text()
    rows = [
        line
        for line in reference.splitlines()
        if line.startswith("| `--metrics-sink`") and "unified_kg_rag/query" in line
    ]
    assert len(rows) == 3
    for row in rows:
        assert [n for n in names if n not in row] == [], row


def test_a_run_starts_with_the_process_stop_mark_cleared() -> None:
    # A run starts unmarked even when a mark was left set before it
    # (a server's signal stop outside any CLI run, an earlier run's mark not
    # cleared): a reader that stops inside it is then a reader's stop (the
    # query ends UNSET and stopped), not the process stopping (ERROR).
    from unified_kg_rag.shared.query_stop import (
        QueryStop,
        StopCause,
        mark_process_stopping,
        process_stopping,
        stop_as_reader,
    )

    stop = QueryStop()

    @exits_on_sigterm
    def main() -> int:
        stop_as_reader(stop)
        return 0

    mark_process_stopping()
    try:
        assert main() == 0
    finally:
        mark_process_stopping(False)
    assert stop.is_set() and stop.cause is StopCause.READER
    assert not process_stopping()


def _sigterm_in_a_weakref_callback() -> None:
    """A SIGTERM whose handler runs where Python drops what it raises, as in
    the callbacks of the import locks."""

    class Lock:
        pass

    lock = Lock()
    reference = weakref.ref(lock, lambda _: os.kill(os.getpid(), signal.SIGTERM))
    del lock
    assert reference() is None


@pytest.mark.filterwarnings("ignore::pytest.PytestUnraisableExceptionWarning")
def test_a_stop_python_dropped_ends_the_run_at_its_loop() -> None:
    # Regression: the SystemExit was "ignored in" the callback and the CLI
    # ran on, for the 100 s of the watchdog.
    finished = []

    async def run() -> int:
        await asyncio.sleep(5)
        finished.append(True)
        return 0

    @exits_on_sigterm
    def main() -> int:
        _sigterm_in_a_weakref_callback()
        return asyncio.run(stoppable(run()))

    with pytest.raises(SystemExit) as exc:
        main()
    assert exc.value.code == 143
    assert finished == []


@pytest.mark.filterwarnings("ignore::pytest.PytestUnraisableExceptionWarning")
def test_a_stop_python_dropped_ends_the_server_it_starts() -> None:
    uvicorn = pytest.importorskip("uvicorn")
    stopping = []

    async def app(scope: Any, receive: Any, send: Any) -> None:
        pytest.fail("nothing asks it")

    @exits_on_sigterm
    def main() -> int:
        _sigterm_in_a_weakref_callback()
        server = signal_stopped_server(uvicorn.Config(app, port=0, lifespan="off"))
        with server.capture_signals():
            stopping.append(server.should_exit)
        pytest.fail("the server did not raise the signal again")

    with pytest.raises(SystemExit) as exc:
        main()
    assert exc.value.code == 143
    assert stopping == [True]


async def test_stoppable_makes_a_signal_wake_its_loop_and_restores_the_wakeup(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # While stoppable runs, the signal's wakeup descriptor is one
    # the loop reads (so an idle loop wakes, whichever thread took the
    # signal); before and after, the process's own is left as it was.
    import socket
    import threading

    from unified_kg_rag.application.cli import conventions

    assert threading.current_thread() is threading.main_thread()
    monkeypatch.setitem(conventions._stop, "task", None)
    loop = asyncio.get_running_loop()
    seen: dict[str, int] = {}

    async def main() -> int:
        seen["inside"] = _wakeup_fd()
        # The loop reads it: a byte written there is drained.
        os.write(seen["inside"], b"\x0f")
        await asyncio.sleep(0.05)
        return 7

    assert signal.set_wakeup_fd(-1) == -1
    assert await conventions.stoppable(main()) == 7
    assert seen["inside"] != -1
    assert signal.set_wakeup_fd(-1) == -1
    assert not loop.remove_reader(seen["inside"])

    # A wakeup the process already had (a loop's add_signal_handler) stays.
    theirs, other = socket.socketpair()
    theirs.setblocking(False)
    try:
        signal.set_wakeup_fd(theirs.fileno())
        try:

            async def keeps() -> int:
                return _wakeup_fd()

            assert await conventions.stoppable(keeps()) == theirs.fileno()
            assert signal.set_wakeup_fd(-1) == theirs.fileno()

            # One installed while it ran is kept, not reset.
            async def replaces() -> int:
                signal.set_wakeup_fd(theirs.fileno())
                return 0

            await conventions.stoppable(replaces())
            assert signal.set_wakeup_fd(-1) == theirs.fileno()
        finally:
            signal.set_wakeup_fd(-1)

        # A loop with no readers (Windows' proactor): nothing changes.
        def no_readers(*args: object) -> None:
            raise NotImplementedError

        monkeypatch.setattr(loop, "add_reader", no_readers)

        async def plain() -> int:
            return _wakeup_fd()

        assert await conventions.stoppable(plain()) == -1
        assert signal.set_wakeup_fd(-1) == -1

        # Off the main thread (no wakeup to set there): it just runs.
        async def seven() -> int:
            await asyncio.sleep(0)
            return 7

        result: list[int] = []
        thread = threading.Thread(
            target=lambda: result.append(asyncio.run(conventions.stoppable(seven())))
        )
        thread.start()
        thread.join()
        assert result == [7]
    finally:
        theirs.close()
        other.close()


def _wakeup_fd() -> int:
    """The process's signal wakeup descriptor (-1: none), left as it is."""
    fd = signal.set_wakeup_fd(-1)
    signal.set_wakeup_fd(fd)
    return fd


@pytest.mark.parametrize("cli", ["run-rag", "run-mcp-server"])
def test_a_stop_landing_in_the_chain_s_close_still_abandons_the_executor(
    monkeypatch: pytest.MonkeyPatch, cli: str
) -> None:
    # The CLIs close the chain, then abandon the loop's default
    # executor so asyncio.run does not join a model call still running in
    # one of its threads. A stop's cancel landing in that close (the HTTP
    # MCP server's second signal does) skipped the abandon, and the
    # process waited for the call.
    from unified_kg_rag.shared.utils import event_loop

    abandoned: list[Any] = []
    monkeypatch.setattr(
        event_loop,
        "abandon_default_executor",
        lambda loop, executor: abandoned.append(executor),
    )
    closing = asyncio.Event()

    class Chain:
        async def aclose(self) -> None:
            closing.set()
            await asyncio.sleep(30)

    chain = Chain()
    if cli == "run-rag":
        runner = run_rag_chain.RAGChainRunner.__new__(run_rag_chain.RAGChainRunner)
        runner.config = Config()
        runner.args = argparse.Namespace(interactive=True, search_strategy="simple")
        monkeypatch.setattr(
            run_rag_chain, "missing_extras_error", lambda *_a, **_k: None
        )
        monkeypatch.setattr(
            run_rag_chain, "missing_endpoints_error", lambda *_a, **_k: None
        )
        monkeypatch.setattr(run_rag_chain, "display_ascii_art", lambda **_k: None)
        runner._display_run_info = lambda: None  # type: ignore[method-assign]

        async def initialize() -> None:
            runner.rag_chain = chain  # type: ignore[assignment]

        async def session() -> None:
            return None

        runner._initialize_chain = initialize  # type: ignore[method-assign]
        runner._interactive_mode = session  # type: ignore[method-assign]
        main = runner.run
    else:
        pytest.importorskip("mcp")
        from unified_kg_rag.application.cli import run_mcp_server

        class Tools:
            namespace = "default"
            namespaces = ["default"]

        async def served(*_a: Any) -> int:
            return 0

        async def no_check(*_a: Any) -> None:
            return None

        monkeypatch.setattr(
            run_mcp_server, "build_metrics_sink", lambda *_a, **_k: None
        )
        monkeypatch.setattr(run_mcp_server, "build_providers", lambda *_a, **_k: None)
        monkeypatch.setattr(run_mcp_server, "GraphRAGChain", lambda **_k: chain)
        monkeypatch.setattr(
            run_mcp_server, "KnowledgeGraphTools", lambda *_a, **_k: Tools()
        )
        monkeypatch.setattr(run_mcp_server, "warn_of_missing_namespaces", no_check)
        monkeypatch.setattr(run_mcp_server, "serve_http", served)
        args = argparse.Namespace(
            metrics_sink=None,
            namespace=None,
            transport="streamable-http",
            host="127.0.0.1",
            port=0,
            trusted_identity_header=None,
            allowed_host=None,
            allowed_origin=None,
        )

        async def main() -> None:
            await run_mcp_server.serve(args, Config())

    async def run() -> None:
        task = asyncio.create_task(main())
        await asyncio.wait_for(closing.wait(), 10)
        task.cancel()  # the stop, during aclose()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(run())
    assert len(abandoned) == 1


async def test_an_answer_document_always_names_whether_it_declined(mocker) -> None:
    # metadata.abstained and abstention_reason were absent on an
    # answer (the MCP result always has them), so a script read
    # `.metadata.abstained // false` here and `.abstained` there.
    from unified_kg_rag.application.retrieval.rag_chain import (
        ProcessedQuery,
        RAGInput,
        RAGOutput,
    )
    from unified_kg_rag.domain.models import SearchQuery, SearchResult

    def output(**metadata: Any) -> RAGOutput:
        return RAGOutput(
            answer="Vendor ships parts.",
            sources=[],
            search_results=SearchResult(
                query=SearchQuery(query="q"),
                results=[],
                total_results=0,
                search_strategy="local",
                processing_time=0.0,
            ),
            conversation_id=None,
            processed_query=ProcessedQuery(original_query="q", final_query="q"),
            metadata={"search_strategy": "local", "outcome": "answered", **metadata},
        )

    runner = object.__new__(run_rag_chain.RAGChainRunner)
    runner.args = run_rag_chain.CommandLineInterface._setup_arguments().parse_args(
        ["-q", "hi"]
    )
    runner.metrics_sink = MagicMock()
    runner.rag_chain = MagicMock()
    runner.rag_chain.ainvoke = mocker.AsyncMock(return_value=output())
    answered = await runner._run_query(RAGInput(query="hi"))
    assert answered["success"] is True
    assert answered["metadata"]["abstained"] is False
    assert answered["metadata"]["abstention_reason"] is None
    assert answered["metadata"]["outcome"] == "answered"
    runner.rag_chain.ainvoke = mocker.AsyncMock(
        return_value=output(abstained=True, abstention_reason="no_context")
    )
    declined = await runner._run_query(RAGInput(query="hi"))
    assert declined["metadata"]["abstained"] is True
    assert declined["metadata"]["abstention_reason"] == "no_context"
