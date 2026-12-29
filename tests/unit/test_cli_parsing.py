# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Unit tests for the CLI argument parsing + input validation (AWS-free).

Covers only the parser construction, flag defaults/choices, and the local
validation paths (``_validate_args``, data-path existence, output-format,
stage-name validation) of the five ``run-*`` entry points. The AWS-driven
``run()`` bodies (chain/pipeline/Bedrock) are deliberately NOT exercised here;
those are integration-level. Where a ``main()`` path is asserted, the chain /
pipeline / tuner construction is patched so nothing touches AWS.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import re
import sys
from datetime import datetime
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock
from urllib.parse import unquote

import pytest

from tests.fixtures.docs_check import check_docs
from tests.fixtures.run_rag import patch_chain
from unified_kg_rag.application.cli import (
    conventions,
    prepare_benchmark,
    run_console,
    run_evaluation,
    run_ingestion_pipeline,
    run_prompt_tuning,
    run_rag_chain,
    run_visualization,
)
from unified_kg_rag.domain.models import (
    EvaluationSummary,
    EvaluatorType,
    SearchStrategy,
    SearchType,
)
from unified_kg_rag.evaluation.evaluation_manager import _WARM_UP_QUESTION
from unified_kg_rag.shared.exceptions import INTERNAL_ERROR_MESSAGE

pytestmark = pytest.mark.unit


# --- run_rag_chain: parser ----------------------------------------------


def _rag_parser() -> argparse.ArgumentParser:
    return run_rag_chain.CommandLineInterface._setup_arguments()


def test_rag_parser_defaults() -> None:
    args = _rag_parser().parse_args(["--query", "hello"])
    assert args.query == "hello"
    assert args.interactive is False
    assert args.mode == "rag"
    assert args.search_strategy == "auto"
    # Unset: the config's search.search_type (hybrid by default).
    assert args.search_type is None
    assert args.top_k == 10
    assert args.retrieval_multiplier == 1
    assert args.output_format == "text"
    assert not hasattr(args, "use_memory")
    assert args.disable_query_processing is False


def test_rag_parser_short_flags_and_overrides() -> None:
    args = _rag_parser().parse_args(
        ["-q", "q", "-v", "--top-k", "5", "--output-format", "json"]
    )
    assert args.query == "q"
    assert args.verbose is True
    assert args.top_k == 5
    assert args.output_format == "json"


@pytest.mark.parametrize("strategy", [s.value for s in SearchStrategy])
def test_rag_parser_accepts_every_search_strategy(strategy: str) -> None:
    args = _rag_parser().parse_args(["-q", "q", "--search-strategy", strategy])
    assert args.search_strategy == strategy


@pytest.mark.parametrize("stype", [s.value for s in SearchType])
def test_rag_parser_accepts_every_search_type(stype: str) -> None:
    args = _rag_parser().parse_args(["-q", "q", "--search-type", stype])
    assert args.search_type == stype


def test_rag_parser_rejects_unknown_search_strategy() -> None:
    with pytest.raises(SystemExit):
        _rag_parser().parse_args(["-q", "q", "--search-strategy", "bogus"])


def test_rag_parser_rejects_unknown_output_format() -> None:
    with pytest.raises(SystemExit):
        _rag_parser().parse_args(["-q", "q", "--output-format", "xml"])


def test_rag_parser_filters_nargs() -> None:
    args = _rag_parser().parse_args(["-q", "q", "--filters", "a:1", "b:2"])
    assert args.filters == ["a:1", "b:2"]


def test_rag_filter_pairs_are_read_as_the_console_reads_them() -> None:
    # One pair parser (domain filter_pairs): the space after the colon is no
    # part of the value (" 007" matched nothing), and the value stays a string.
    assert run_rag_chain.RAGChainRunner._parse_filters(
        ["attr_code: 007", "in_schema: false"]
    ) == {"attr_code": "007", "in_schema": False}


def test_rag_a_filter_key_repeated_with_spaces_is_a_usage_error(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(
        sys, "argv", ["run-rag", "--query", "q", "--filters", "k:a", "k :b"]
    )
    with pytest.raises(SystemExit) as exit_info:
        run_rag_chain.CommandLineInterface().parse_args()
    assert exit_info.value.code == 2
    assert "--filters gives k more than once" in capsys.readouterr().err


def test_rag_parser_a_repeated_filters_adds_its_pairs() -> None:
    # The later --filters silently replaced the earlier one.
    args = _rag_parser().parse_args(
        ["-q", "q", "--filters", "a:1", "--filters", "b:2", "c:3"]
    )
    assert args.filters == ["a:1", "b:2", "c:3"]


def test_rag_a_filter_key_repeated_across_filters_flags_is_a_usage_error(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(
        sys, "argv", ["run-rag", "--query", "q", "--filters", "k:a", "--filters", "k:b"]
    )
    with pytest.raises(SystemExit) as exit_info:
        run_rag_chain.CommandLineInterface().parse_args()
    assert exit_info.value.code == 2
    assert "--filters gives k more than once" in capsys.readouterr().err


def test_rag_filters_json_gives_lists_and_ranges(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Regression (rv24): the CLI took scalar key:value pairs only, while the
    # library, MCP and the console take lists and gte/lte ranges.
    given = '{"start_date": {"gte": "2022-07-01"}, "category": ["a", "b"]}'
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run-rag",
            "--query",
            "q",
            "--filters",
            "in_schema:false",
            "--filters-json",
            given,
        ],
    )
    args = run_rag_chain.CommandLineInterface().parse_args()
    assert run_rag_chain.RAGChainRunner._parse_filters(
        args.filters, args.filters_json
    ) == {
        "in_schema": False,
        "start_date": {"gte": "2022-07-01"},
        "category": ["a", "b"],
    }


@pytest.mark.parametrize(
    ("given", "says"),
    [
        ("{not json", "invalid JSON"),
        ("[1, 2]", "non-empty JSON object"),
        ("{}", "non-empty JSON object"),
        ('{"category": null}', "no value"),
        ('{"k": "x"}', "k more than once"),
    ],
)
def test_rag_filters_json_is_checked_before_any_query(
    given: str,
    says: str,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(
        sys,
        "argv",
        ["run-rag", "--query", "q", "--filters", "k:a", "--filters-json", given],
    )
    with pytest.raises(SystemExit) as exit_info:
        run_rag_chain.CommandLineInterface().parse_args()
    assert exit_info.value.code == 2
    assert says in capsys.readouterr().err


@pytest.mark.parametrize(
    ("flags", "flag"),
    [
        (["--filters-json", '{"type": null}'], "--filters-json"),
        (["--filters-json", '{"type": []}'], "--filters-json"),
        (["--filters", "in_schema:maybe"], "--filters"),
    ],
)
def test_a_malformed_filter_is_an_invalid_filter_naming_its_flag(
    flags: list[str],
    flag: str,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    # Regression (rv25): the CLI named a null value invalid_argument (MCP
    # did too, the console and the library invalid_filter), and a refused
    # --filters-json value "--filters: ...".
    monkeypatch.setattr(
        sys,
        "argv",
        ["run-rag", "--query", "q", *flags, "--output-format", "json"],
    )
    with pytest.raises(SystemExit) as exit_info:
        run_rag_chain.main()
    assert exit_info.value.code == 2
    status = json.loads(capsys.readouterr().out)
    assert status["error_class"] == "invalid_filter"
    assert status["error_type"] == "InvalidFilterError"
    assert status["error"].startswith(f"{flag}: ")


# --- run_rag_chain: RAGChainRunner validation ----------------------------


@pytest.mark.parametrize(
    ("argv", "code"),
    [(["--help"], 0), (["--top-k", "x"], 2), ([], 2)],
    ids=["help", "bad-arg", "no-query-or-interactive"],
)
def test_rag_main_parses_args_before_the_event_loop(
    mocker, monkeypatch: pytest.MonkeyPatch, argv: list[str], code: int
) -> None:
    # argparse's SystemExit raised inside asyncio.run (under nest_asyncio)
    # printed "Task exception was never retrieved ... SystemExit" tracebacks.
    monkeypatch.setattr(sys, "argv", ["run-rag", *argv])
    loop_run = mocker.patch.object(run_rag_chain.asyncio, "run")
    with pytest.raises(SystemExit) as exc:
        run_rag_chain.main()
    assert exc.value.code == code
    loop_run.assert_not_called()


async def test_rag_async_main_turns_system_exit_into_a_return_code(
    mocker,
) -> None:
    # A SystemExit escaping the task is what asyncio reports as "never
    # retrieved"; the coroutine returns the code instead.
    runner = mocker.MagicMock()
    runner.run = mocker.AsyncMock(side_effect=SystemExit(1))
    mocker.patch.object(run_rag_chain, "RAGChainRunner", return_value=runner)
    args = _rag_parser().parse_args(["-q", "hi"])
    assert await run_rag_chain.async_main(args) == 1


@pytest.mark.parametrize("cli", ["run-rag", "run-eval"])
def test_effort_sets_the_answer_s_reasoning_effort(
    cli: str, capsys: pytest.CaptureFixture[str]
) -> None:
    build, required = (
        (_rag_parser, ["-q", "hi"])
        if cli == "run-rag"
        else (_eval_parser, ["--data-path", "e.json"])
    )
    assert build().parse_args(required).effort is None
    assert build().parse_args([*required, "--effort", "high"]).effort == "high"
    with pytest.raises(SystemExit) as stopped:
        build().parse_args([*required, "--effort", "extreme"])
    assert stopped.value.code == 2
    assert "invalid choice: 'extreme'" in capsys.readouterr().err


def test_run_rag_asks_with_the_effort_flag(config, mocker) -> None:
    mocker.patch.object(run_rag_chain, "load_cli_config", return_value=config)
    args = _rag_parser().parse_args(["-q", "hi", "--effort", "low"])
    runner = run_rag_chain.RAGChainRunner(args)
    rag_input = runner._rag_input(
        "hi", conversation_id=None, use_memory=False, filters=None
    )
    assert rag_input.effort == "low"


async def test_run_eval_answers_every_query_at_the_effort_flag(
    config, mocker, tmp_path
) -> None:
    import json

    config.evaluation.enabled_evaluators = [EvaluatorType.ANSWER_MATCH]
    mocker.patch.object(run_evaluation, "display_ascii_art")
    data = tmp_path / "eval.json"
    data.write_text(
        json.dumps(
            [
                {"question": "Who ships?", "answer": "Vendor"},
                # An item's own effort wins.
                {
                    "question": "Who buys?",
                    "answer": "Vendor",
                    "metadata": {"effort": "max"},
                },
            ]
        )
    )
    chain = _StrategyChain()
    args = _eval_parser().parse_args(
        [
            "--data-path",
            str(data),
            "--output-directory",
            str(tmp_path / "out"),
            "--search-strategy",
            "local",
            "--effort",
            "medium",
        ]
    )
    assert await run_evaluation.EvaluationRunner(args, chain, config).run() == 0
    answered = dict(zip(chain.questions, chain.efforts, strict=True))
    assert answered["Who ships?"] == "medium"
    assert answered["Who buys?"] == "max"


def test_rag_runner_accepts_query(config, mocker) -> None:
    mocker.patch.object(run_rag_chain, "load_cli_config", return_value=config)
    args = _rag_parser().parse_args(["-q", "hi"])
    runner = run_rag_chain.RAGChainRunner(args)  # no SystemExit
    assert runner.args.query == "hi"


@pytest.mark.parametrize(
    ("cli", "flag", "says"),
    [
        ("run-rag", "--enable-thinking", "--effort {low,medium,high,xhigh,max}"),
        ("run-eval", "--enable-thinking", "--effort {low,medium,high,xhigh,max}"),
        ("run-rag", "--use-memory", "--interactive"),
        ("run-eval", "--verbose", "--log-level DEBUG"),
        ("run-eval", "-v", "--log-level DEBUG"),
    ],
)
def test_a_removed_flag_is_a_usage_error_saying_why(
    cli: str, flag: str, says: str, capsys: pytest.CaptureFixture[str]
) -> None:
    build, required = (
        (_rag_parser, ["-q", "hi"])
        if cli == "run-rag"
        else (_eval_parser, ["--data-path", "e.json"])
    )
    with pytest.raises(SystemExit) as stopped:
        build().parse_args([*required, flag])
    assert stopped.value.code == 2
    err = capsys.readouterr().err
    assert f"{flag} was removed" in err and says in err
    assert not re.search(rf"(?<![\w-]){flag}(?![\w-])", build().format_help())


def test_rag_runner_json_mode_routes_decorations_and_logs_to_stderr(
    config, mocker
) -> None:
    # stdout must carry only the JSON document so it can be piped to jq.
    mocker.patch.object(run_rag_chain, "load_cli_config", return_value=config)
    setup = mocker.patch.object(conventions, "setup_logging")
    mocker.patch.object(run_rag_chain.console, "stderr", False)
    args = _rag_parser().parse_args(["-q", "hi", "--output-format", "json"])

    run_rag_chain.RAGChainRunner(args)

    assert run_rag_chain.console.stderr is True
    assert setup.call_args.kwargs["stream"] is sys.stderr


def test_rag_runner_accepts_interactive(config, mocker) -> None:
    mocker.patch.object(run_rag_chain, "load_cli_config", return_value=config)
    args = _rag_parser().parse_args(["--interactive"])
    runner = run_rag_chain.RAGChainRunner(args)
    assert runner.args.interactive is True


@pytest.fixture
def store_config(config):
    """Default config with store endpoints, so run() passes the preflight."""
    config.aws.neptune.endpoint = "neptune.local"
    config.aws.opensearch.endpoint = "opensearch.local"
    return config


async def test_rag_runner_leaves_the_target_language_to_the_chain(
    store_config, mocker
) -> None:
    # An explicit target_language disables the chain's same-language skip, so
    # every CLI query paid a translation call even for a single-language corpus.
    mocker.patch.object(run_rag_chain, "load_cli_config", return_value=store_config)
    mocker.patch.object(run_rag_chain, "display_ascii_art")
    chain = mocker.AsyncMock()
    patch_chain(mocker, return_value=chain)
    runner = run_rag_chain.RAGChainRunner(_rag_parser().parse_args(["-q", "hi"]))
    run_query = mocker.patch.object(
        runner, "_run_query", return_value={"success": True}
    )
    mocker.patch.object(runner, "_print_result")

    await runner.run()

    (rag_input,) = run_query.call_args.args
    assert rag_input.target_language is None


@pytest.mark.parametrize(
    ("flags", "index_value", "expected"),
    [
        ([], "corpus-a", "corpus-a"),
        (["--namespace", "other"], "corpus-a", "other"),
        ([], None, "default"),
    ],
    ids=["config-index-value", "flag-wins", "neither"],
)
async def test_rag_runner_queries_the_configs_index_value(
    store_config, mocker, flags: list[str], index_value: str | None, expected
) -> None:
    # Regression: run-rag ignored processing.document_parsing.namespace and
    # queried 'default' (no indices found) unless --suffix repeated it.
    config = store_config.model_copy(deep=True)
    config.processing.document_parsing.namespace = index_value
    mocker.patch.object(run_rag_chain, "load_cli_config", return_value=config)
    mocker.patch.object(run_rag_chain, "display_ascii_art")
    patch_chain(mocker, return_value=mocker.AsyncMock())
    runner = run_rag_chain.RAGChainRunner(
        _rag_parser().parse_args(["-q", "hi", *flags])
    )
    run_query = mocker.patch.object(
        runner, "_run_query", return_value={"success": True}
    )
    mocker.patch.object(runner, "_print_result")

    await runner.run()

    (rag_input,) = run_query.call_args.args
    assert rag_input.namespace == expected


@pytest.mark.parametrize(
    ("flags", "index_value", "shown"),
    [
        ([], "corpus-a", "[orange3]corpus-a-v2[/orange3]"),
        (["--suffix", "other"], "corpus-a", "[orange3]other-v2[/orange3]"),
        ([], None, "[gray]default-v2[/gray]"),
    ],
    ids=["config-index-value", "flag", "neither"],
)
def test_rag_runner_suffix_line_names_the_additional_suffix(
    store_config, mocker, flags: list[str], index_value: str | None, shown: str
) -> None:
    # The line shows what the store names end in: the additional suffix was
    # left out whenever a suffix was given or configured.
    config = store_config.model_copy(deep=True)
    config.processing.document_parsing.namespace = index_value
    config.indexing.additional_suffix = "v2"
    mocker.patch.object(run_rag_chain, "load_cli_config", return_value=config)
    runner = run_rag_chain.RAGChainRunner(
        _rag_parser().parse_args(["-q", "hi", *flags])
    )
    assert runner._get_suffix_display() == f"[dim]Index Namespace:[/dim] {shown}"


@pytest.mark.parametrize(
    "flags",
    [["--conversation-id", "s1"]],
    ids=["conversation-id"],
)
async def test_rag_runner_warns_that_a_single_query_has_no_memory(
    store_config, mocker, flags: list[str]
) -> None:
    # Memory lives in the process: a single --query never sees an earlier
    # run's turns, whatever --conversation-id says.
    mocker.patch.object(run_rag_chain, "load_cli_config", return_value=store_config)
    mocker.patch.object(run_rag_chain, "display_ascii_art")
    patch_chain(mocker, return_value=mocker.AsyncMock())
    warning = mocker.patch.object(run_rag_chain.logger, "warning")
    runner = run_rag_chain.RAGChainRunner(
        _rag_parser().parse_args(["-q", "hi", *flags])
    )
    mocker.patch.object(runner, "_run_query", return_value={"success": True})
    mocker.patch.object(runner, "_print_result")

    await runner.run()

    assert any(
        "no effect on a single --query" in str(call.args[0])
        for call in warning.call_args_list
    )


def test_rag_cli_rejects_search_mode_with_interactive(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Interactive mode always generates; --mode search was silently ignored.
    monkeypatch.setattr(sys, "argv", ["run-rag", "--interactive", "--mode", "search"])
    with pytest.raises(SystemExit) as exc:
        run_rag_chain.CommandLineInterface().parse_args()
    assert exc.value.code == 2


@pytest.mark.parametrize(
    "argv", [["-q", "What?", "-i"], ["--interactive", "--query", "What?"]]
)
def test_rag_cli_rejects_a_query_with_interactive(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    argv: list[str],
) -> None:
    # The chat started and never answered the --query
    # (exit 0 at stdin's end, or a wait on an open one).
    monkeypatch.setattr(sys, "argv", ["run-rag", *argv])
    with pytest.raises(SystemExit) as exc:
        run_rag_chain.CommandLineInterface().parse_args()
    assert exc.value.code == 2
    assert "give --query or --interactive, not both" in capsys.readouterr().err


def test_rag_cli_rejects_json_output_with_interactive(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Before, the chat printed nothing on stdout, JSON included.
    monkeypatch.setattr(
        sys, "argv", ["run-rag", "--interactive", "--output-format", "json"]
    )
    with pytest.raises(SystemExit) as exc:
        run_rag_chain.CommandLineInterface().parse_args()
    assert exc.value.code == 2


async def test_rag_runner_error_fallback_is_not_success(config, mocker) -> None:
    # Under ignore_errors the chain returns DEFAULT_ERROR_MESSAGE with
    # metadata.error instead of raising; the CLI must not call that success.
    from unified_kg_rag.application.retrieval.rag_chain import (
        DEFAULT_ERROR_MESSAGE,
        ProcessedQuery,
        RAGOutput,
    )
    from unified_kg_rag.domain.models import SearchQuery, SearchResult

    mocker.patch.object(run_rag_chain, "load_cli_config", return_value=config)
    runner = run_rag_chain.RAGChainRunner(_rag_parser().parse_args(["-q", "hi"]))
    runner.rag_chain = mocker.AsyncMock()
    runner.rag_chain.ainvoke.return_value = RAGOutput(
        answer=DEFAULT_ERROR_MESSAGE,
        sources=[],
        search_results=SearchResult(
            query=SearchQuery(query="hi"),
            results=[],
            total_results=0,
            search_strategy="error",
            processing_time=0.0,
            metadata={"error": "Neptune down"},
        ),
        conversation_id=None,
        processed_query=ProcessedQuery(original_query="hi", final_query="hi"),
        metadata={
            "error": True,
            "query_id": "q-7",
            "trace_id": "t-7",
            "error_type": "StoreConnectionError",
            "error_class": "store_unreachable",
        },
    )
    result = await runner._run_query(run_rag_chain.RAGInput(query="hi"))
    assert result["success"] is False
    assert result["error"] == "Neptune down"
    # The failure document names the ids at its top, as a raised one does.
    assert (result["query_id"], result["trace_id"]) == ("q-7", "t-7")


class _RecordingSink:
    def __init__(self) -> None:
        self.records: list[tuple[str, dict[str, float], dict[str, str] | None]] = []

    def emit(
        self,
        namespace: str,
        metrics: dict[str, float],
        dimensions: dict[str, str] | None = None,
    ) -> None:
        self.records.append((namespace, metrics, dimensions))


async def test_rag_runner_hands_its_metrics_sink_to_the_chain(config, mocker) -> None:
    # The chain emits the query metrics (latency and outcome, for every
    # surface); run-rag only chooses the sink (--metrics-sink).
    mocker.patch.object(run_rag_chain, "load_cli_config", return_value=config)
    runner = run_rag_chain.RAGChainRunner(_rag_parser().parse_args(["-q", "hi"]))
    sink = runner.metrics_sink = _RecordingSink()
    chain = mocker.patch.object(run_rag_chain, "GraphRAGChain")
    built = mocker.patch.object(run_rag_chain, "build_providers")
    await runner._initialize_chain()
    built.assert_called_once_with(config, metrics_sink=sink)
    assert chain.call_args.kwargs["providers"] is built.return_value


def test_rag_runner_builds_the_cloudwatch_sink_of_the_task(
    config, mocker, monkeypatch: pytest.MonkeyPatch
) -> None:
    from unified_kg_rag.shared.metrics import CloudWatchEMFSink, NullMetricsSink

    mocker.patch.object(run_rag_chain, "load_cli_config", return_value=config)
    monkeypatch.setenv("UKR_METRICS_ENVIRONMENT", "prod")
    default = run_rag_chain.RAGChainRunner(_rag_parser().parse_args(["-q", "hi"]))
    assert isinstance(default.metrics_sink, NullMetricsSink)
    runner = run_rag_chain.RAGChainRunner(
        _rag_parser().parse_args(["-q", "hi", "--metrics-sink", "cloudwatch"])
    )
    sink = runner.metrics_sink
    assert isinstance(sink, CloudWatchEMFSink)
    assert sink._environment == "prod"
    assert set(sink._dimension_keys) == {"Strategy", "Environment"}


def test_rag_cli_sends_its_emf_to_stderr_with_json_output(
    config, mocker, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Old behaviour: --output-format json with --metrics-sink cloudwatch was
    # refused (both wrote to stdout), so a JSON-reading host could not
    # publish query metrics; the EMF now goes to stderr, as the MCP server's.
    from unified_kg_rag.shared.metrics import CloudWatchEMFSink

    monkeypatch.setattr(
        sys,
        "argv",
        ["run-rag", "-q", "hi", "--output-format", "json"]
        + ["--metrics-sink", "cloudwatch"],
    )
    args = run_rag_chain.CommandLineInterface().parse_args()
    mocker.patch.object(run_rag_chain, "load_cli_config", return_value=config)
    sink = run_rag_chain.RAGChainRunner(args).metrics_sink
    assert isinstance(sink, CloudWatchEMFSink)
    assert sink._emf_logger.name == "unified_kg_rag.emf.stderr"
    text = run_rag_chain.RAGChainRunner(
        _rag_parser().parse_args(["-q", "hi", "--metrics-sink", "cloudwatch"])
    ).metrics_sink
    # In text mode too: stdout holds the answer alone.
    assert text._emf_logger.name == "unified_kg_rag.emf.stderr"


async def test_rag_runner_exits_non_zero_on_error_fallback(
    store_config, mocker
) -> None:
    mocker.patch.object(run_rag_chain, "load_cli_config", return_value=store_config)
    mocker.patch.object(run_rag_chain, "display_ascii_art")
    patch_chain(mocker, return_value=mocker.AsyncMock())
    runner = run_rag_chain.RAGChainRunner(_rag_parser().parse_args(["-q", "hi"]))
    runner.rag_chain = None
    mocker.patch.object(
        runner,
        "_run_query",
        return_value={"success": False, "error": "x", "metadata": {"error": True}},
    )
    print_result = mocker.patch.object(runner, "_print_result")
    with pytest.raises(SystemExit) as exc:
        await runner.run()
    assert exc.value.code == 1
    print_result.assert_called_once()  # exited on the result, not earlier


async def test_a_piped_run_rag_prints_the_answer_alone_unwrapped(
    store_config, mocker, capsys: pytest.CaptureFixture[str]
) -> None:
    # `run-rag -q ... > answer.txt` held the banner, the settings
    # panel, the progress lines and a citations panel, and Rich hard-wrapped
    # the answer at 80 columns. On a stdout that is no terminal the answer
    # and its citations are plain, whole lines; the rest is on stderr.
    from tests.fixtures.run_rag import answer_document
    from unified_kg_rag.domain.models import Citation

    answer = "Vendor ships 120 units to Buyer each quarter, " * 4 + "[1]"
    document = answer_document(
        answer,
        citations=[
            Citation(
                marker=1,
                cited=True,
                section_type="text",
                source_id="s-1",
                file_path="legal/a-long-folder-name/warranty-terms.html",
            )
        ],
        sources=[{"source": "s-1", "file_name": "warranty-terms.html"}],
    )
    mocker.patch.object(run_rag_chain, "load_cli_config", return_value=store_config)
    patch_chain(mocker, return_value=mocker.AsyncMock())
    mocker.patch.object(sys.stdout, "isatty", return_value=False)
    runner = run_rag_chain.RAGChainRunner(_rag_parser().parse_args(["-q", "hi"]))
    mocker.patch.object(runner, "_run_query", return_value=document)
    await runner.run()
    out, err = capsys.readouterr()
    assert out.splitlines()[:4] == [
        answer,
        "",
        "Citations (1):",
        "  [1] legal/a-long-folder-name/warranty-terms.html",
    ]
    assert "Sources (1)" in out
    for decoration in ("RAG Configuration", "Initializing", "Built by", "╭"):
        assert decoration not in out
        assert decoration in err


def test_a_piped_console_does_not_wrap_a_printed_command(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # prepare-benchmark's printed commands broke mid-path at 80
    # columns when piped, so they could not be copied.
    from unified_kg_rag.application.cli import prepare_benchmark

    out_dir = tmp_path / ("a-rather-long-directory-name-" * 3) / "structural"
    prepare_benchmark.main(["structural", "--output-directory", str(out_dir)])
    lines = capsys.readouterr().out.splitlines()
    (ingest,) = [line for line in lines if line.startswith("Ingest:")]
    assert ingest == (
        f"Ingest: run-ingestion --config-path {out_dir}/structural-config.yaml "
        f"--source-directory {out_dir}/corpus"
    )


def test_a_piped_console_crops_no_panel_or_table(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Soft wrap kept plain lines whole on a pipe, but a panel or a
    table was still drawn at 80 columns and cropped what did not fit
    (run-ingestion's source and cache directories lost their ends)."""
    from rich.panel import Panel
    from rich.table import Table

    from unified_kg_rag.application.cli.conventions import fit_console
    from unified_kg_rag.application.cli.display import console

    fit_console()
    path = "/data/" + "a-rather-long-directory-name/" * 6 + "end"
    console.print(Panel(f"[dim]Source Directory:[/dim] '{path}'", expand=False))
    table = Table(expand=True)
    table.add_column("Path")
    table.add_row(path)
    console.print(table)
    console.rule("done")
    lines = capsys.readouterr().out.splitlines()
    assert sum(f"Source Directory: '{path}'" in line for line in lines) == 1
    assert sum(path in line for line in lines) == 2
    # A rule, which has no width of its own, stays at the console's.
    (rule,) = [line for line in lines if "done" in line]
    assert len(rule) == console.width


# --- run_rag_chain: _parse_filters --------------------------------------


def test_rag_parse_filters_key_value() -> None:
    out = run_rag_chain.RAGChainRunner._parse_filters(["entity_type:person", "x:y"])
    assert out == {"entity_type": "person", "x": "y"}


def test_rag_parse_filters_handles_none() -> None:
    assert run_rag_chain.RAGChainRunner._parse_filters(None) == {}


@pytest.mark.parametrize("pair", ["noColon", "key=value", ":value", " :value", "key:"])
def test_rag_a_malformed_filter_is_a_usage_error(
    pair: str, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    # A pair without a key and ':' was skipped with a warning: the query ran
    # without the filter, over everything it was meant to exclude.
    monkeypatch.setattr(
        sys, "argv", ["run-rag", "--query", "q", "--filters", "k:v", pair]
    )
    with pytest.raises(SystemExit) as exit_info:
        run_rag_chain.CommandLineInterface().parse_args()
    assert exit_info.value.code == 2
    assert f"invalid filter '{pair}'" in capsys.readouterr().err


def test_rag_a_filter_key_given_twice_is_a_usage_error(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    # The later pair silently replaced the earlier one.
    monkeypatch.setattr(
        sys, "argv", ["run-rag", "--query", "q", "--filters", "k:a", "j:b", "k:c"]
    )
    with pytest.raises(SystemExit) as exit_info:
        run_rag_chain.CommandLineInterface().parse_args()
    assert exit_info.value.code == 2
    assert "--filters gives k more than once" in capsys.readouterr().err


async def test_rag_an_unknown_filter_key_is_a_usage_error(config, mocker) -> None:
    # A key no index declares failed the query with exit 1, as a store
    # failure would; the command line is wrong (exit 2). In interactive
    # mode the session goes on.
    from unified_kg_rag.shared import InvalidFilterError

    mocker.patch.object(run_rag_chain, "load_cli_config", return_value=config)
    runner = run_rag_chain.RAGChainRunner(
        _rag_parser().parse_args(["-q", "hi", "--filters", "colour:red"])
    )
    runner.rag_chain = mocker.AsyncMock()
    runner.rag_chain.ainvoke.side_effect = InvalidFilterError("Unknown filter key")
    with pytest.raises(SystemExit) as exit_info:
        await runner._run_query(run_rag_chain.RAGInput(query="hi"))
    assert exit_info.value.code == 2

    runner.args.interactive = True
    result = await runner._run_query(run_rag_chain.RAGInput(query="hi"))
    assert result["success"] is False


async def test_rag_a_strategy_the_namespace_cannot_serve_is_a_usage_error(
    config, mocker
) -> None:
    # A --search-strategy whose methodology the index namespace does not hold
    # is the command line to fix (exit 2), refused before any model call; an
    # interactive session is refused before its first question.
    from unified_kg_rag.shared import MethodologyNotIndexedError

    mocker.patch.object(run_rag_chain, "load_cli_config", return_value=config)
    runner = run_rag_chain.RAGChainRunner(
        _rag_parser().parse_args(["-q", "hi", "--search-strategy", "global"])
    )
    runner.rag_chain = mocker.AsyncMock()
    refused = MethodologyNotIndexedError("reads the graphrag methodology")
    runner.rag_chain.ainvoke.side_effect = refused
    with pytest.raises(SystemExit) as exit_info:
        await runner._run_query(run_rag_chain.RAGInput(query="hi"))
    assert exit_info.value.code == 2

    runner = run_rag_chain.RAGChainRunner(
        _rag_parser().parse_args(["--interactive", "--search-strategy", "global"])
    )
    runner.rag_chain = mocker.Mock(
        acheck_methodology=mocker.AsyncMock(side_effect=refused)
    )
    asked = mocker.patch.object(run_rag_chain.console, "input", return_value="quit")
    with pytest.raises(SystemExit) as exit_info:
        await runner._interactive_mode()
    assert exit_info.value.code == 2
    asked.assert_not_called()
    runner.rag_chain.acheck_methodology.assert_awaited_once_with(
        run_rag_chain.SearchStrategy.GLOBAL, "default"
    )


async def test_rag_a_query_time_configuration_error_is_a_usage_error(
    config, mocker
) -> None:
    # An embedding dimension the index does not hold surfaces at query time
    # as a ConfigurationError: the configuration to fix (exit 2), not 1.
    from unified_kg_rag.shared import ConfigurationError

    mocker.patch.object(run_rag_chain, "load_cli_config", return_value=config)
    runner = run_rag_chain.RAGChainRunner(_rag_parser().parse_args(["-q", "hi"]))
    runner.rag_chain = mocker.AsyncMock()
    runner.rag_chain.ainvoke.side_effect = ConfigurationError("dimension 64 != 32")
    with pytest.raises(SystemExit) as exit_info:
        await runner._run_query(run_rag_chain.RAGInput(query="hi"))
    assert exit_info.value.code == 2


def test_rag_parse_filters_types_boolean_and_numeric_fields() -> None:
    # Every value was a string: in_schema:false matched nothing on the
    # graph stores, where the Python API's False matched.
    out = run_rag_chain.RAGChainRunner._parse_filters(
        ["in_schema:false", "rank:2", "confidence:0.5", "type:1"]
    )
    assert out == {"in_schema": False, "rank": 2, "confidence": 0.5, "type": "1"}
    assert type(out["rank"]) is int and type(out["in_schema"]) is bool


@pytest.mark.parametrize(
    ("pair", "message"),
    [
        ("in_schema:maybe", "Filter 'in_schema' is a boolean field"),
        ("rank:high", "Filter 'rank' is a number field"),
    ],
)
def test_rag_a_filter_value_its_type_cannot_take_is_a_usage_error(
    pair: str,
    message: str,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(sys, "argv", ["run-rag", "--query", "q", "--filters", pair])
    with pytest.raises(SystemExit) as exit_info:
        run_rag_chain.CommandLineInterface().parse_args()
    assert exit_info.value.code == 2
    assert message in capsys.readouterr().err


def test_rag_interactive_set_filter_types_the_value(mocker) -> None:
    state: dict = {"filters": {}}
    runner = object.__new__(run_rag_chain.RAGChainRunner)
    runner.rag_chain = None
    printed = mocker.patch.object(run_rag_chain.console, "print")
    runner._handle_set_filter(state, ["in_schema:FALSE"])
    runner._handle_set_filter(state, ["rank:3"])
    runner._handle_set_filter(state, ["in_schema:maybe"])
    assert state["filters"] == {"in_schema": False, "rank": 3}
    assert "Filter not set: Filter 'in_schema' is a boolean field" in str(
        printed.call_args_list[-1].args[0]
    )


def test_rag_interactive_set_filter_keeps_a_value_with_spaces() -> None:
    # The command line is split on whitespace: the value was cut at its
    # first space ("title:Annual report" filtered on "Annual").
    state: dict = {"filters": {}}
    runner = object.__new__(run_rag_chain.RAGChainRunner)
    runner.rag_chain = None
    runner._handle_set_filter(state, ["title:Annual", "report"])
    assert state["filters"] == {"title": "Annual report"}


async def test_rag_interactive_set_filter_keeps_the_values_whitespace(
    config, mocker
) -> None:
    # The line was split on whitespace and joined with one space, so
    # "title:Annual  report" filtered on "Annual report".
    mocker.patch.object(run_rag_chain, "load_cli_config", return_value=config)
    runner = run_rag_chain.RAGChainRunner(_rag_parser().parse_args(["--interactive"]))
    seen: dict = {}

    def keep(state, args):
        seen.update(state["filters"])

    mocker.patch.object(
        run_rag_chain.console,
        "input",
        side_effect=["set-filter title:Annual  report", "show-config", "quit"],
    )
    runner.interactive_commands["show-config"] = keep
    await runner._interactive_mode()
    assert seen == {"title": "Annual  report"}


async def test_rag_interactive_set_filter_rejects_a_key_no_index_declares(
    config, mocker
) -> None:
    # The key was kept, and every later question failed on it until
    # clear-filters.
    from unified_kg_rag.shared import InvalidFilterError

    mocker.patch.object(run_rag_chain, "load_cli_config", return_value=config)
    runner = run_rag_chain.RAGChainRunner(
        _rag_parser().parse_args(["--interactive", "--search-strategy", "local"])
    )
    checked: list[tuple[dict, object]] = []

    def check_filter_keys(filters, strategy):
        checked.append((filters, strategy))
        if "colour" in filters:
            raise InvalidFilterError("Unknown filter key(s): colour.")

    runner.rag_chain = mocker.Mock(
        check_filter_keys=check_filter_keys, acheck_methodology=mocker.AsyncMock()
    )
    seen: dict = {}
    runner.interactive_commands["show-config"] = lambda state, args: seen.update(
        state["filters"]
    )
    printed = mocker.patch.object(run_rag_chain.console, "print")
    mocker.patch.object(
        run_rag_chain.console,
        "input",
        side_effect=[
            "set-filter colour:red",
            "set-filter attr_region:north",
            "show-config",
            "quit",
        ],
    )
    await runner._interactive_mode()
    assert seen == {"attr_region": "north"}
    assert checked[0] == ({"colour": "red"}, run_rag_chain.SearchStrategy.LOCAL)
    assert any(
        "Filter not set: Unknown filter key(s): colour." in str(call.args[0])
        for call in printed.call_args_list
    )


async def test_rag_interactive_rejects_initial_filters_no_index_declares(
    config, mocker
) -> None:
    # --filters with --interactive was not checked: every question of the
    # session failed on the key. It exits 2 before the first question, as
    # set-filter refuses the key.
    from unified_kg_rag.shared import InvalidFilterError

    mocker.patch.object(run_rag_chain, "load_cli_config", return_value=config)
    runner = run_rag_chain.RAGChainRunner(
        _rag_parser().parse_args(
            ["--interactive", "--search-strategy", "local", "--filters", "colour:red"]
        )
    )

    def check_filter_keys(filters, strategy):
        assert (filters, strategy) == (
            {"colour": "red"},
            run_rag_chain.SearchStrategy.LOCAL,
        )
        raise InvalidFilterError("Unknown filter key(s): colour.")

    runner.rag_chain = mocker.Mock(
        check_filter_keys=check_filter_keys, acheck_methodology=mocker.AsyncMock()
    )
    asked = mocker.patch.object(run_rag_chain.console, "input", return_value="quit")
    with pytest.raises(SystemExit) as info:
        await runner._interactive_mode()
    assert info.value.code == 2
    asked.assert_not_called()


async def test_rag_interactive_a_line_starting_with_a_command_is_a_question(
    config, mocker
) -> None:
    # "help me find ..." printed the help instead of asking it; a command
    # that takes no argument is a command only as the whole line.
    mocker.patch.object(run_rag_chain, "load_cli_config", return_value=config)
    runner = run_rag_chain.RAGChainRunner(_rag_parser().parse_args(["--interactive"]))
    asked: list[str] = []

    async def ask(rag_input):
        asked.append(rag_input.query)
        return {"success": True, "answer": "a"}

    runner._run_query = ask  # type: ignore[method-assign]
    runner._print_result = lambda *_a, **_k: None  # type: ignore[method-assign]
    helped = mocker.Mock()
    runner.interactive_commands["help"] = helped
    mocker.patch.object(
        run_rag_chain.console,
        "input",
        side_effect=["help me find the vendor", "new contract terms?", "help", "quit"],
    )
    await runner._interactive_mode()
    assert asked == ["help me find the vendor", "new contract terms?"]
    helped.assert_called_once()


def test_rag_parse_filters_value_with_colon_splits_once() -> None:
    out = run_rag_chain.RAGChainRunner._parse_filters(["url:http://x:8080"])
    assert out == {"url": "http://x:8080"}


# --- run_evaluation: parser ----------------------------------------------


def _eval_parser() -> argparse.ArgumentParser:
    return run_evaluation.CommandLineInterface._setup_arguments()


def test_eval_parser_requires_data_path() -> None:
    with pytest.raises(SystemExit):
        _eval_parser().parse_args([])


def test_eval_parser_defaults() -> None:
    args = _eval_parser().parse_args(["--data-path", "data.json"])
    assert args.data_path == Path("data.json")
    assert args.search_strategy == ["auto"]
    assert args.repeats == 1 and args.pairwise_judge is False
    # Unset: the config's search.search_type (hybrid by default).
    assert args.search_type is None
    assert args.top_k == 10
    assert args.output_directory is None


def test_eval_evaluators_flag_picks_the_run_evaluators(config, capsys) -> None:
    args = _eval_parser().parse_args(
        ["--data-path", "d", "--evaluators", "answer_match, ragas"]
    )
    assert args.evaluators == [EvaluatorType.ANSWER_MATCH, EvaluatorType.RAGAS]
    assert run_evaluation.with_evaluators(
        config, args.evaluators
    ).evaluation.enabled_evaluators == [EvaluatorType.ANSWER_MATCH, EvaluatorType.RAGAS]
    # Not given: the config's list.
    default = _eval_parser().parse_args(["--data-path", "d"])
    assert default.evaluators is None
    assert run_evaluation.with_evaluators(config, None) is config
    for value, message in [
        ("langchain", "langchain evaluator is removed"),
        ("answer_match,nope", "invalid evaluator nope"),
        ("retrieval,retrieval", "listed twice"),
        ("retrieval,", "invalid evaluator"),
    ]:
        with pytest.raises(SystemExit):
            _eval_parser().parse_args(["--data-path", "d", "--evaluators", value])
        assert message in capsys.readouterr().err


@pytest.mark.parametrize(
    ("flag", "config_value", "expected"),
    [
        (None, None, "answer_match/answer_contains"),
        (None, "answer_match/token_f1", "answer_match/token_f1"),
        (
            "answer_match/exact_match",
            "answer_match/token_f1",
            "answer_match/exact_match",
        ),
    ],
)
async def test_eval_runner_declares_the_primary_metric(
    config, mocker, tmp_path, flag, config_value, expected
) -> None:
    import json

    config.evaluation.enabled_evaluators = [EvaluatorType.ANSWER_MATCH]
    config.evaluation.primary_metric = config_value
    mocker.patch.object(run_evaluation, "display_ascii_art")
    data = tmp_path / "eval.json"
    data.write_text(json.dumps([{"question": "Who ships?", "answer": "Vendor"}]))
    out = tmp_path / "out"
    args = _eval_parser().parse_args(
        [
            "--data-path",
            str(data),
            "--output-directory",
            str(out),
            "--search-strategy",
            "local,mix",
            *(["--primary-metric", flag] if flag else []),
        ]
    )
    assert (
        await run_evaluation.EvaluationRunner(args, _StrategyChain(), config).run() == 0
    )
    (path,) = out.rglob("evaluation_comparison_*.json")
    comparison = json.loads(path.read_text())
    assert comparison["multiplicity"]["primary_metric"] == expected
    assert comparison["deltas_vs_baseline"]["mix"][expected]["family"] == "primary"


def test_eval_primary_metric_must_name_an_evaluator_metric(capsys) -> None:
    with pytest.raises(SystemExit):
        _eval_parser().parse_args(["--data-path", "d", "--primary-metric", "token_f1"])
    assert "is not <evaluator>/<metric>" in capsys.readouterr().err


async def test_eval_runner_scores_with_the_evaluators_flag(
    config, mocker, tmp_path
) -> None:
    import json

    config.evaluation.enabled_evaluators = [EvaluatorType.ANSWER_MATCH]
    mocker.patch.object(run_evaluation, "display_ascii_art")
    data = tmp_path / "eval.json"
    data.write_text(
        json.dumps(
            [
                {
                    "question": "Who ships?",
                    "answer": "Vendor",
                    "reference_sources": ["a.txt"],
                }
            ]
        )
    )
    out = tmp_path / "out"
    args = _eval_parser().parse_args(
        [
            "--data-path",
            str(data),
            "--output-directory",
            str(out),
            "--search-strategy",
            "local",
            "--evaluators",
            "retrieval",
        ]
    )
    runner = run_evaluation.EvaluationRunner(args, _StrategyChain(), config)
    assert await runner.run() == 0
    (summary,) = out.rglob("evaluation_summary_*.json")
    manifest = json.loads(summary.read_text())["run_manifest"]
    assert manifest["enabled_evaluators"] == ["retrieval"]


@pytest.mark.parametrize(
    ("flags", "repeats"), [([], "first"), (["--pairwise-repeats", "all"], "all")]
)
def test_eval_runner_records_the_pairwise_repeats(
    config, tmp_path, flags: list[str], repeats: str
) -> None:
    # Regression: --pairwise-repeats was read only at judge time, so the
    # manifest's answer_settings (and its fingerprint) said "first" for a
    # comparison that judged every repeat.
    from unified_kg_rag.domain.ingestion.cache_keys import answer_settings

    data = tmp_path / "eval.json"
    data.write_text(json.dumps([{"question": "Who ships?", "answer": "Vendor"}]))
    args = _eval_parser().parse_args(["--data-path", str(data), *flags])
    runner = run_evaluation.EvaluationRunner(args, object(), config)
    assert runner.config.evaluation.pairwise_repeats == repeats
    assert answer_settings(runner.config).get(
        "evaluation.pairwise_repeats", "first"
    ) == (repeats)


@pytest.mark.parametrize("flag", ["--top-k", "--retrieval-multiplier"])
@pytest.mark.parametrize("parser", [_rag_parser, _eval_parser])
def test_query_width_flags_must_be_positive(parser, flag: str) -> None:
    # Both CLIs share the query flags; a zero width fails at parse time
    # instead of deep in the chain.
    required = ["--query", "q"] if parser is _rag_parser else ["--data-path", "d"]
    with pytest.raises(SystemExit):
        parser().parse_args([*required, flag, "0"])
    assert (
        getattr(parser().parse_args([*required, flag, "3"]), flag[2:].replace("-", "_"))
        == 3
    )


def test_eval_parser_rejects_bad_strategy() -> None:
    with pytest.raises(SystemExit):
        _eval_parser().parse_args(
            ["--data-path", "d.json", "--search-strategy", "nope"]
        )


def test_eval_runner_missing_file_is_an_invalid_dataset(
    config, mocker, tmp_path
) -> None:
    missing = tmp_path / "does-not-exist.json"
    args = _eval_parser().parse_args(["--data-path", str(missing)])
    with pytest.raises(run_evaluation.InvalidDatasetError, match="not found"):
        run_evaluation.EvaluationRunner(args, object(), config)


def test_run_eval_missing_dataset_exits_2(config, mocker, tmp_path, capsys) -> None:
    # A missing dataset is the same input error as an invalid one.
    load = mocker.patch.object(run_evaluation, "load_cli_config", return_value=config)
    mocker.patch.object(run_evaluation, "missing_endpoints_error", return_value=None)
    mocker.patch.object(run_evaluation, "GraphRAGChain", return_value=AsyncMock())
    missing = tmp_path / "does-not-exist.json"
    mocker.patch.object(sys, "argv", ["run-eval", "--data-path", str(missing)])
    with pytest.raises(SystemExit) as exc:
        run_evaluation.main()
    assert exc.value.code == 2
    out, err = capsys.readouterr()
    # On a stdout that is no terminal (capsys) the error is stderr's.
    assert "invalid evaluation dataset" in err and "unexpected" not in err
    assert "invalid evaluation dataset" not in out
    # The runner reuses main's config instead of loading it again.
    load.assert_called_once()


def test_eval_runner_existing_file_ok(config, mocker, tmp_path) -> None:
    data = tmp_path / "eval.json"
    data.write_text("[]", encoding="utf-8")
    args = _eval_parser().parse_args(["--data-path", str(data)])
    runner = run_evaluation.EvaluationRunner(args, object(), config)  # no exit
    assert runner.args.data_path == data


@pytest.mark.parametrize(
    ("flags", "expected"),
    [
        ([], "corpus-a"),
        (["--namespace", "other"], "other"),
        (["--suffix", "other"], "other"),
    ],
    ids=["config-namespace", "flag-wins", "deprecated-flag-wins"],
)
async def test_eval_runner_queries_the_configs_namespace(
    config, mocker, tmp_path, flags: list[str], expected: str
) -> None:
    # Regression: run-eval ignored processing.document_parsing.namespace
    # and every query failed with "No indices found for suffix default".
    config = config.model_copy(deep=True)
    config.processing.document_parsing.namespace = "corpus-a"
    # An LLM-free evaluator: the default judges need the eval extra.
    config.evaluation.enabled_evaluators = [EvaluatorType.RETRIEVAL]
    data = tmp_path / "eval.json"
    data.write_text("[]", encoding="utf-8")
    args = _eval_parser().parse_args(["--data-path", str(data), *flags])
    runner = run_evaluation.EvaluationRunner(args, AsyncMock(), config)
    load = mocker.patch.object(
        run_evaluation.EvaluationManager,
        "load_data",
        side_effect=run_evaluation.InvalidDatasetError("stop"),
    )

    with pytest.raises(run_evaluation.InvalidDatasetError):
        await runner._answer_and_score(None, tmp_path, tmp_path, None)

    assert load.call_args.kwargs["base_metadata"]["namespace"] == expected


def test_eval_parser_max_failure_rate_default_and_range() -> None:
    assert _eval_parser().parse_args(["--data-path", "d"]).max_failure_rate == 1.0
    args = _eval_parser().parse_args(["--data-path", "d", "--max-failure-rate", "0.2"])
    assert args.max_failure_rate == 0.2
    with pytest.raises(SystemExit):
        _eval_parser().parse_args(["--data-path", "d", "--max-failure-rate", "2"])


@pytest.mark.parametrize(
    ("total", "failed", "budget", "expected"),
    [
        (10, 10, 1.0, True),  # all failed always fails the run
        (10, 9, 1.0, False),
        (10, 3, 0.2, True),
        (10, 2, 0.2, False),
        (10, 0, 0.0, False),
    ],
)
def test_eval_exceeds_failure_budget(total, failed, budget, expected) -> None:
    summary = EvaluationSummary(
        total_queries=total,
        successful_evaluations=total - failed,
        failed_evaluations=failed,
        evaluation_start_time=datetime(2026, 1, 1),
        evaluation_end_time=datetime(2026, 1, 1),
    )
    assert bool(run_evaluation.failure_budget_breaches(summary, budget)) is expected


@pytest.mark.parametrize(
    ("outcomes", "budget", "expected"),
    [
        # A metric that failed on every attempted query fails the run even
        # though every answer was generated.
        ({"langchain": {"correctness": {"scored": 0, "failed": 3}}}, 1.0, True),
        ({"langchain": {"correctness": {"scored": 2, "failed": 1}}}, 1.0, False),
        ({"langchain": {"correctness": {"scored": 2, "failed": 1}}}, 0.2, True),
        ({"ragas": {"faithfulness": {"scored": 9, "failed": 1}}}, 0.2, False),
        # Skipped (not applicable) is not a failure.
        (
            {"graph_aware": {"entity_coverage": {"scored": 0, "skipped": 3}}},
            0.0,
            False,
        ),
    ],
)
def test_eval_metric_failures_count_against_budget(outcomes, budget, expected) -> None:
    summary = EvaluationSummary(
        total_queries=3,
        successful_evaluations=3,
        failed_evaluations=0,
        metric_outcomes=outcomes,
        evaluation_start_time=datetime(2026, 1, 1),
        evaluation_end_time=datetime(2026, 1, 1),
    )
    assert bool(run_evaluation.failure_budget_breaches(summary, budget)) is expected


def test_eval_summary_names_the_benchmark(capsys) -> None:
    # A musique-full-answerable run is not comparable to a MuSiQue-Ans one:
    # the printed summary says which was scored.
    summary = EvaluationSummary(
        total_queries=2,
        successful_evaluations=2,
        failed_evaluations=0,
        benchmarks={"musique-full-answerable": 2},
        evaluation_start_time=datetime(2026, 1, 1),
        evaluation_end_time=datetime(2026, 1, 1),
    )
    run_evaluation.EvaluationRunner._print_summary(summary, 1.0)
    assert "Benchmark: musique-full-answerable (2)" in capsys.readouterr().out


def test_eval_comparison_names_the_benchmark(capsys) -> None:
    # A multi-strategy run prints the comparison table, not each summary:
    # before, it did not say which benchmark the strategies were scored on.
    stats = {"mean": 0.5}
    comparison = {
        "baseline": "local",
        "strategies": {
            name: {"metrics": {"answer_match/f1": stats}, "routed_strategies": {}}
            for name in ("local", "mix")
        },
        "deltas_vs_baseline": {"mix": {}},
        "run_manifest": {"dataset": {"benchmarks": {"musique-full-answerable": 2}}},
    }
    # The evaluation names it reads are bound when a runner is built (or
    # main runs); alone, this test builds none.
    run_evaluation._load_evaluation()
    run_evaluation.EvaluationRunner._print_comparison(comparison, 1.0)
    assert "Benchmark: musique-full-answerable (2)" in capsys.readouterr().out


class _DictChain:
    def __init__(self, error: bool) -> None:
        self.error = error

    async def ainvoke(self, inputs, config=None):
        meta = {"search_strategy": "local", "processing_time": 0.1}
        if self.error:
            meta["error"] = True
        return {"answer": "Vendor", "sources": [], "metadata": meta}

    async def abatch(self, inputs, config=None):
        return [await self.ainvoke(i) for i in inputs]


@pytest.mark.parametrize(("error", "code"), [(False, 0), (True, 1)])
async def test_eval_runner_exit_code_and_manifest(
    config, mocker, tmp_path, error, code
) -> None:
    import json

    config.evaluation.enabled_evaluators = []
    mocker.patch.object(run_evaluation, "display_ascii_art")
    data = tmp_path / "eval.json"
    data.write_text(json.dumps([{"question": "Who ships?", "answer": "Vendor"}]))
    out = tmp_path / "out"
    args = _eval_parser().parse_args(
        ["--data-path", str(data), "--output-directory", str(out)]
    )
    runner = run_evaluation.EvaluationRunner(args, _DictChain(error), config)
    assert await runner.run() == code
    summary_file = next(out.rglob("evaluation_summary_*.json"))
    manifest = json.loads(summary_file.read_text())["run_manifest"]
    assert manifest["cli_args"]["data_path"] == str(data)
    assert len(manifest["dataset"]["sha256"]) == 64


@pytest.mark.parametrize(
    ("strategies", "checked"),
    [("mix", ["local"]), ("local,mix", ["local", "mix"])],
    ids=["item-strategy", "comparison"],
)
async def test_eval_runner_checks_filter_keys_when_loading(
    config, mocker, tmp_path, strategies: str, checked: list[str]
) -> None:
    # The keys are checked under the strategy each run asks the item with:
    # its own (it overrides --search-strategy), or every compared one.
    import json

    from unified_kg_rag.shared import InvalidFilterError

    seen: list[str] = []

    class _Checked(_DictChain):
        def check_filter_keys(self, filters, strategy) -> None:
            seen.append(strategy.value)
            if "bogus" in filters:
                raise InvalidFilterError("Unknown filter key(s): bogus")

    config.evaluation.enabled_evaluators = []
    mocker.patch.object(run_evaluation, "display_ascii_art")
    item = {"question": "Who ships?", "answer": "Vendor"}
    data = tmp_path / "eval.json"
    data.write_text(
        json.dumps(
            [{**item, "metadata": {"search_strategy": "local", "filters": {"g": "a"}}}]
        )
    )
    args = _eval_parser().parse_args(
        ["--data-path", str(data), "--output-directory", str(tmp_path / "out")]
        + ["--search-strategy", strategies]
    )
    assert (
        await run_evaluation.EvaluationRunner(args, _Checked(False), config).run() == 0
    )
    assert seen == checked
    data.write_text(json.dumps([{**item, "metadata": {"filters": {"bogus": "x"}}}]))
    runner = run_evaluation.EvaluationRunner(args, _Checked(False), config)
    with pytest.raises(run_evaluation.InvalidDatasetError, match="bogus"):
        await runner.run()


@pytest.mark.parametrize(
    ("strategies", "item_strategy"),
    [("local,global", None), ("auto", "global")],
    ids=["comparison", "item-strategy"],
)
async def test_eval_runner_refuses_an_unheld_strategy_before_any_answer(
    config, mocker, tmp_path, strategies: str, item_strategy: str | None
) -> None:
    """Regression: a strategy the namespace does not serve failed every
    query (a warm-up failure logged, then each answer), and the run
    exited 1 on its failure budget instead of 2 like run-rag."""
    import json

    from unified_kg_rag.shared import ConfigurationError, MethodologyNotIndexedError

    answered: list[str] = []

    class _Unheld(_DictChain):
        async def acheck_methodology(self, strategy, suffix=None):
            if strategy.value == "global":
                raise MethodologyNotIndexedError(
                    "Search strategy 'global' reads the community_reports"
                )
            return ()

        async def ainvoke(self, inputs, config=None):
            answered.append(inputs["query"])
            return await super().ainvoke(inputs, config)

    config.evaluation.enabled_evaluators = []
    mocker.patch.object(run_evaluation, "display_ascii_art")
    item = {"question": "Who ships?", "answer": "Vendor"}
    if item_strategy:
        item["metadata"] = {"search_strategy": item_strategy}
    data = tmp_path / "eval.json"
    data.write_text(json.dumps([item]))
    args = _eval_parser().parse_args(
        ["--data-path", str(data), "--output-directory", str(tmp_path / "out")]
        + ["--search-strategy", strategies]
    )
    runner = run_evaluation.EvaluationRunner(args, _Unheld(False), config)
    with pytest.raises(MethodologyNotIndexedError, match="global") as raised:
        await runner.run()
    assert answered == []
    # main() exits 2 on a ConfigurationError, as run-rag does.
    assert isinstance(raised.value, ConfigurationError)


async def test_eval_failure_budget_message_explains_a_total_failure(
    config, mocker, tmp_path, capsys
) -> None:
    import json

    config.evaluation.enabled_evaluators = []
    mocker.patch.object(run_evaluation, "display_ascii_art")
    data = tmp_path / "eval.json"
    data.write_text(json.dumps([{"question": "Who ships?", "answer": "Vendor"}]))
    args = _eval_parser().parse_args(
        ["--data-path", str(data), "--output-directory", str(tmp_path / "out")]
    )
    runner = run_evaluation.EvaluationRunner(args, _DictChain(True), config)
    assert await runner.run() == 1
    # The breach is an error: stderr's on a stdout that is no terminal.
    out = " ".join(capsys.readouterr().err.split())
    # Not "allowed failure rate: 1.0" next to 1/1 failed.
    assert "allowed failure rate" not in out
    assert "breaches at any value" in out


def test_eval_parser_takes_a_strategy_list() -> None:
    args = _eval_parser().parse_args(
        ["--data-path", "d", "--search-strategy", "local, mix,global"]
    )
    assert args.search_strategy == ["local", "mix", "global"]
    # An empty entry ("local,") was dropped, so a comparison ran one strategy.
    for bad in ("local,nope", "local,local", ",", "local,", "local,,mix", ""):
        with pytest.raises(SystemExit):
            _eval_parser().parse_args(["--data-path", "d", "--search-strategy", bad])
    assert _eval_parser().parse_args(["--data-path", "d"]).search_strategy == ["auto"]


def test_eval_search_strategy_given_twice_is_a_usage_error(capsys) -> None:
    # The second flag replaced the first silently: a comparison of local and
    # mix ran mix alone.
    with pytest.raises(SystemExit) as exc:
        _eval_parser().parse_args(
            [
                "--data-path",
                "d",
                "--search-strategy",
                "local",
                "--search-strategy",
                "mix",
            ]
        )
    assert exc.value.code == 2
    assert "--search-strategy given more than once" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        _eval_parser().parse_args(["--data-path", "d", "--repeats", "0"])


class _StrategyChain:
    """Answers by strategy: local is right, mix wrong; auto routes to local."""

    def __init__(self) -> None:
        self.strategies: list[str] = []
        self.questions: list[str] = []
        self.efforts: list[str | None] = []

    async def ainvoke(self, inputs, config=None):
        requested = inputs.get("search_strategy", "auto")
        self.strategies.append(requested)
        self.questions.append(inputs["query"])
        self.efforts.append(inputs.get("effort"))
        used = "local" if requested == "auto" else requested
        answer = "Vendor" if used == "local" else "Buyer"
        meta = {"search_strategy": used, "processing_time": 0.1}
        return {"answer": answer, "sources": [], "metadata": meta}


@pytest.mark.parametrize("order", ["interleaved", "sequential"])
async def test_eval_runner_compares_strategies_pairwise(
    config, mocker, tmp_path, order: str
) -> None:
    import json

    config.evaluation.enabled_evaluators = [EvaluatorType.ANSWER_MATCH]
    mocker.patch.object(run_evaluation, "display_ascii_art")
    data = tmp_path / "eval.json"
    data.write_text(
        json.dumps(
            [
                # A per-item strategy does not override the compared ones.
                {
                    "question": f"Who ships {i}?",
                    "answer": "Vendor",
                    "metadata": {"search_strategy": "global"},
                }
                for i in range(4)
            ]
        )
    )
    out = tmp_path / "out"
    args = _eval_parser().parse_args(
        [
            "--data-path",
            str(data),
            "--output-directory",
            str(out),
            "--search-strategy",
            "local,mix,auto",
            "--repeats",
            "2",
            "--run-order",
            order,
        ]
    )
    chain = _StrategyChain()
    runner = run_evaluation.EvaluationRunner(args, chain, config)
    assert await runner.run() == 0
    # One untimed warm-up query per strategy, then 4 queries x 2 repeats.
    assert chain.questions.count(_WARM_UP_QUESTION) == 3
    assert chain.questions[0] == _WARM_UP_QUESTION
    if order == "sequential":
        assert chain.strategies == ["local"] * 9 + ["mix"] * 9 + ["auto"] * 9
    else:
        # The warm-ups first, then each query by every run: each repeat's
        # runs in order, reversed on every other query (ABBA) and on every
        # other repeat.
        strategies = ["local", "mix", "auto"]
        runs = strategies * 2
        assert chain.strategies == strategies + [
            s
            for j in range(4)
            for g in range(2)
            for s in (strategies if (j + g) % 2 == 0 else strategies[::-1])
        ]
        questions = chain.questions[3:]
        assert questions == [q for q in sorted(set(questions)) for _ in runs]
    assert len(list(out.rglob("evaluation_summary_*.json"))) == 6
    comparison = json.loads(next(out.rglob("evaluation_comparison_*.json")).read_text())
    assert comparison["baseline"] == "local"
    em = "answer_match/exact_match"
    mix = comparison["deltas_vs_baseline"]["mix"][em]
    assert (mix["pairs"], mix["mean_delta"], mix["ci_low"], mix["ci_high"]) == (
        4,
        -1.0,
        -1.0,
        -1.0,
    )
    assert (mix["wins"], mix["ties"], mix["losses"]) == (0, 0, 4)
    assert comparison["deltas_vs_baseline"]["auto"][em]["mean_delta"] == 0.0
    auto = comparison["strategies"]["auto"]
    assert auto["routed_strategies"] == {"local": 8}
    assert auto["repeats"] == 2 and auto["metrics"][em]["repeat_stdev"] == 0.0
    assert comparison["run_manifest"]["cli_args"]["search_strategy"] == [
        "local",
        "mix",
        "auto",
    ]


async def test_eval_runner_runs_the_pairwise_judge(config, mocker, tmp_path) -> None:
    import json

    config.evaluation.enabled_evaluators = []
    mocker.patch.object(run_evaluation, "display_ascii_art")
    judge = mocker.patch.object(run_evaluation, "PairwiseJudge")
    judged = {
        "judged": 1,
        "failed": 0,
        "candidate_errors": 0,
        "baseline_errors": 0,
        "criteria": {},
    }
    judge.return_value.acompare = mocker.AsyncMock(return_value=judged)
    data = tmp_path / "eval.json"
    data.write_text(json.dumps([{"question": "Who ships?", "answer": "Vendor"}]))
    out = tmp_path / "out"
    args = _eval_parser().parse_args(
        [
            "--data-path",
            str(data),
            "--output-directory",
            str(out),
            "--search-strategy",
            "local,mix",
            "--pairwise-judge",
        ]
    )
    assert (
        await run_evaluation.EvaluationRunner(args, _StrategyChain(), config).run() == 0
    )
    baseline, candidate = judge.return_value.acompare.await_args.args
    assert [r.generated_answer for r in baseline] == ["Vendor"]
    assert [r.generated_answer for r in candidate] == ["Buyer"]
    comparison = json.loads(next(out.rglob("evaluation_comparison_*.json")).read_text())
    assert comparison["pairwise_vs_baseline"] == {"mix": judged}


@pytest.mark.parametrize("repeats", ["first", "all"])
async def test_eval_runner_judges_the_repeats_asked_for(
    config, mocker, tmp_path, repeats: str
) -> None:
    import json

    config.evaluation.enabled_evaluators = []
    mocker.patch.object(run_evaluation, "display_ascii_art")
    judge = mocker.patch.object(run_evaluation, "PairwiseJudge")
    judged = {
        "judged": 2,
        "failed": 0,
        "candidate_errors": 0,
        "baseline_errors": 0,
        "criteria": {},
    }
    judge.return_value.acompare = mocker.AsyncMock(return_value=judged)
    judge.return_value.acompare_repeats = mocker.AsyncMock(return_value=judged)
    data = tmp_path / "eval.json"
    data.write_text(json.dumps([{"question": "Who ships?", "answer": "Vendor"}]))
    args = _eval_parser().parse_args(
        [
            "--data-path",
            str(data),
            "--output-directory",
            str(tmp_path / "out"),
            "--search-strategy",
            "local,mix",
            "--repeats",
            "3",
            "--pairwise-judge",
            "--pairwise-repeats",
            repeats,
        ]
    )
    assert (
        await run_evaluation.EvaluationRunner(args, _StrategyChain(), config).run() == 0
    )
    if repeats == "first":
        judge.return_value.acompare_repeats.assert_not_awaited()
        baseline, candidate = judge.return_value.acompare.await_args.args
        assert [r.generated_answer for r in candidate] == ["Buyer"]
        return
    judge.return_value.acompare.assert_not_awaited()
    baselines, candidates = judge.return_value.acompare_repeats.await_args.args
    assert [[r.generated_answer for r in run] for run in baselines] == [["Vendor"]] * 3
    assert [[r.generated_answer for r in run] for run in candidates] == [["Buyer"]] * 3


def test_eval_runner_logs_the_judge_it_falls_back_to(config, caplog, tmp_path) -> None:
    import logging

    config.evaluation.enabled_evaluators = [EvaluatorType.RAGAS]
    config.models.roles.answer_generation = "anthropic.claude-opus-5-5"
    data = tmp_path / "eval.json"
    data.write_text('[{"question": "Who ships?", "answer": "Vendor"}]')
    args = _eval_parser().parse_args(["--data-path", str(data)])
    with caplog.at_level(logging.INFO):
        run_evaluation.EvaluationRunner(args, object(), config)
    (line,) = [r.getMessage() for r in caplog.records if "LLM judge" in r.getMessage()]
    assert line.startswith(f"LLM judge: {config.tier_model_id('default')} (")
    assert "is the answer model" in line


async def test_eval_runner_json_reports_judge_reliability_and_categories(
    config, mocker, tmp_path, capsys
) -> None:
    import json

    config.evaluation.enabled_evaluators = [EvaluatorType.ANSWER_MATCH]
    # The judge of earlier versions: the answer model's tier.
    config.models.roles.evaluation = "default"
    mocker.patch.object(run_evaluation, "display_ascii_art")
    judge = mocker.patch.object(run_evaluation, "PairwiseJudge")
    judged = {
        "judged": 2,
        "failed": 0,
        "candidate_errors": 0,
        "baseline_errors": 0,
        "position_consistency": 0.0,
        "criteria": {"directness": {"candidate_win_rate": 0.5}},
    }
    judge.return_value.acompare = mocker.AsyncMock(return_value=judged)
    data = tmp_path / "eval.json"
    data.write_text(
        json.dumps(
            [
                {"question": "Who ships?", "answer": "Vendor", "category": "1hop"},
                {"question": "Who buys?", "answer": "Vendor", "category": "2hop"},
            ]
        )
    )
    args = _eval_parser().parse_args(
        [
            "--data-path",
            str(data),
            "--output-directory",
            str(tmp_path / "out"),
            "--search-strategy",
            "local,mix",
            "--pairwise-judge",
            "--output-format",
            "json",
        ]
    )
    assert (
        await run_evaluation.EvaluationRunner(args, _StrategyChain(), config).run() == 0
    )
    out = capsys.readouterr().out
    payload = json.loads(out[out.index("{") :])
    run = payload["runs"][0]
    assert run["abstention_statistics"]["abstained"] == 0
    assert run["answer_span_statistics"] == {
        "answer_span": "first_line",
        "scored": 2,
        "fallbacks": 0,
        "empty": 0,
    }
    comparison = payload["comparison"]
    assert set(comparison["deltas_by_category"]["mix"]) == {"1hop", "2hop"}
    warnings = " ".join(comparison["warnings"])
    # This judge is the answer model, and it decides by position.
    assert "pairwise judge is the answer model" in warnings
    assert "agreed on 0% of the verdicts" in warnings
    assert comparison["run_manifest"]["models"]["judge_is_answer_model"] is True


# --- run_ingestion_pipeline: parser --------------------------------------


def _ing_parser() -> argparse.ArgumentParser:
    return run_ingestion_pipeline.CommandLineInterface._setup_arguments()


def test_ingestion_parser_defaults() -> None:
    args = _ing_parser().parse_args([])
    assert args.s3_prefix == "pipeline-runs"
    assert args.metrics_sink == "none"
    assert args.force_rebuild is False
    assert args.s3_sync is False


def test_ingestion_parser_enabled_stages_splits_csv() -> None:
    args = _ing_parser().parse_args(
        ["--enabled-stages", "DOCUMENT_PARSING, TEXT_CHUNKING"]
    )
    assert args.enabled_stages == ["DOCUMENT_PARSING", "TEXT_CHUNKING"]


def test_ingestion_parser_rejects_bad_metrics_sink() -> None:
    with pytest.raises(SystemExit):
        _ing_parser().parse_args(["--metrics-sink", "datadog"])


def test_ingestion_runner_requires_source_directory(config, mocker) -> None:
    mocker.patch.object(run_ingestion_pipeline, "load_cli_config", return_value=config)
    args = _ing_parser().parse_args([])  # no source dir, no metadata op
    args.source_directory = None  # ensure env var fallback didn't set it
    with pytest.raises(SystemExit) as exc:
        run_ingestion_pipeline.IngestionPipelineRunner(args)
    assert exc.value.code == 2  # a usage error


def test_ingestion_runner_missing_source_dir_exits(config, mocker, tmp_path) -> None:
    mocker.patch.object(run_ingestion_pipeline, "load_cli_config", return_value=config)
    missing = tmp_path / "nope"
    args = _ing_parser().parse_args(["--source-directory", str(missing)])
    with pytest.raises(SystemExit) as exc:
        run_ingestion_pipeline.IngestionPipelineRunner(args)
    assert exc.value.code == 2  # a usage error


@pytest.mark.parametrize("from_config", [False, True])
def test_ingestion_runner_rejects_the_source_as_target(
    config, mocker, tmp_path, capsys, from_config: bool
) -> None:
    # A clear usage error before the pipeline is built, not a traceback from
    # the parsing stage's constructor.
    mocker.patch.object(run_ingestion_pipeline, "load_cli_config", return_value=config)
    src = tmp_path / "src"
    src.mkdir()
    argv = ["--source-directory", str(src)]
    if from_config:
        config.processing.document_parsing.target_directory = str(src / ".")
    else:
        argv += ["--output-directory", str(src)]
    args = _ing_parser().parse_args(argv)
    with pytest.raises(SystemExit) as exc:
        run_ingestion_pipeline.IngestionPipelineRunner(args)
    assert exc.value.code == 2  # a usage error
    raw = re.sub(r"\x1b\[[0-9;]*m", "", capsys.readouterr().err)
    out = " ".join(raw.split())  # undo rich styling and wrapping
    assert "must not be the source directory" in out
    assert "Traceback" not in out


def test_ingestion_runner_s3_sync_needs_bucket(config, mocker, tmp_path) -> None:
    mocker.patch.object(run_ingestion_pipeline, "load_cli_config", return_value=config)
    src = tmp_path / "src"
    src.mkdir()
    args = _ing_parser().parse_args(["--source-directory", str(src), "--s3-sync"])
    with pytest.raises(SystemExit) as exc:
        run_ingestion_pipeline.IngestionPipelineRunner(args)
    assert exc.value.code == 2  # a usage error


def test_ingestion_s3_sync_takes_the_configured_bucket(
    config, mocker, tmp_path
) -> None:
    # The CDK task injects aws.s3.bucket_name (UKR__AWS__S3__BUCKET_NAME) and
    # had to pass the same bucket again as --s3-bucket-name.
    config.aws.s3.bucket_name = "cache-bucket"
    mocker.patch.object(run_ingestion_pipeline, "load_cli_config", return_value=config)
    src = tmp_path / "src"
    src.mkdir()
    args = _ing_parser().parse_args(["--source-directory", str(src), "--s3-sync"])
    runner = run_ingestion_pipeline.IngestionPipelineRunner(args)
    assert runner._create_pipeline_config().s3_bucket_name == "cache-bucket"
    args.s3_bucket_name = "flag-bucket"  # the flag wins
    assert runner._create_pipeline_config().s3_bucket_name == "flag-bucket"


def test_ingestion_runner_resume_needs_pipeline_id(config, mocker, tmp_path) -> None:
    mocker.patch.object(run_ingestion_pipeline, "load_cli_config", return_value=config)
    src = tmp_path / "src"
    src.mkdir()
    args = _ing_parser().parse_args(
        ["--source-directory", str(src), "--resume-from-stage", "TEXT_CHUNKING"]
    )
    with pytest.raises(SystemExit) as exc:
        run_ingestion_pipeline.IngestionPipelineRunner(args)
    assert exc.value.code == 2  # a usage error


def test_ingestion_runner_metadata_op_needs_pipeline_id(config, mocker) -> None:
    mocker.patch.object(run_ingestion_pipeline, "load_cli_config", return_value=config)
    args = _ing_parser().parse_args(["--verify-metadata"])
    with pytest.raises(SystemExit) as exc:
        run_ingestion_pipeline.IngestionPipelineRunner(args)
    assert exc.value.code == 2  # a usage error


def test_ingestion_runner_valid_source_sets_cache_dir(config, mocker, tmp_path) -> None:
    mocker.patch.object(run_ingestion_pipeline, "load_cli_config", return_value=config)
    src = tmp_path / "src"
    src.mkdir()
    cache = tmp_path / "mycache"
    args = _ing_parser().parse_args(
        ["--source-directory", str(src), "--cache-directory", str(cache)]
    )
    runner = run_ingestion_pipeline.IngestionPipelineRunner(args)
    assert runner.args.source_directory == src
    assert runner.args.cache_directory == cache
    assert cache.is_dir()  # created by _validate_args


def test_ingestion_retire_source_scope_is_repeatable_and_merged_into_config(
    config, mocker, tmp_path
) -> None:
    config.indexing.retire_source_scopes = ["s3://bucket/old/"]
    mocker.patch.object(run_ingestion_pipeline, "load_cli_config", return_value=config)
    src = tmp_path / "src"
    src.mkdir()
    assert _ing_parser().parse_args([]).retire_source_scope == []
    args = _ing_parser().parse_args(
        [
            "--source-directory",
            str(src),
            "--retire-source-scope",
            "/corpora/old",
            "--retire-source-scope",
            "s3://bucket/old/",
        ]
    )
    runner = run_ingestion_pipeline.IngestionPipelineRunner(args)
    assert runner.config.indexing.retire_source_scopes == [
        "s3://bucket/old/",
        "/corpora/old",
    ]


def test_ingestion_retire_source_scope_is_kept_as_given(
    config, mocker, tmp_path, monkeypatch
) -> None:
    # The run tries each value's readings (incremental.retired_scope_readings),
    # so the CLI must not expand them: a bare value expanded into both
    # readings retired both.
    mocker.patch.object(run_ingestion_pipeline, "load_cli_config", return_value=config)
    real = tmp_path / "real"
    (real / "old").mkdir(parents=True)
    (tmp_path / "link").symlink_to(real)
    src = tmp_path / "src"
    src.mkdir()
    monkeypatch.chdir(tmp_path)
    args = _ing_parser().parse_args(
        [
            "--source-directory",
            str(src),
            "--retire-source-scope",
            str(tmp_path / "link" / "old"),
            "--retire-source-scope",
            "./real/old/../old",
            "--retire-source-scope",
            "contracts",
        ]
    )
    runner = run_ingestion_pipeline.IngestionPipelineRunner(args)
    # Kept as given: the run resolves the readings of each value (see
    # incremental.retired_scope_readings).
    assert runner.config.indexing.retire_source_scopes == [
        str(tmp_path / "link" / "old"),
        "./real/old/../old",
        "contracts",
    ]


@pytest.mark.parametrize("blank", ["", " "])
def test_ingestion_a_blank_retire_source_scope_is_a_usage_error(
    config, mocker, tmp_path, capsys, blank: str
) -> None:
    # The value reached the config's assignment validation, whose
    # ValidationError ended the run with a traceback and exit 1.
    with pytest.raises(SystemExit) as exc:
        _ing_parser().parse_args(["--retire-source-scope", blank])
    assert exc.value.code == 2
    assert "must not be blank" in capsys.readouterr().err

    mocker.patch.object(run_ingestion_pipeline, "load_cli_config", return_value=config)
    src = tmp_path / "src"
    src.mkdir()
    args = _ing_parser().parse_args(["--source-directory", str(src)])
    args.retire_source_scope = [blank]  # past the argument type
    with pytest.raises(SystemExit) as exc:
        run_ingestion_pipeline.IngestionPipelineRunner(args)
    assert exc.value.code == 2
    assert "--retire-source-scope" in capsys.readouterr().err


def test_ingestion_create_pipeline_config_rejects_invalid_stage(
    config, mocker, tmp_path
) -> None:
    mocker.patch.object(run_ingestion_pipeline, "load_cli_config", return_value=config)
    src = tmp_path / "src"
    src.mkdir()
    args = _ing_parser().parse_args(
        ["--source-directory", str(src), "--enabled-stages", "NOT_A_REAL_STAGE"]
    )
    runner = run_ingestion_pipeline.IngestionPipelineRunner(args)
    with pytest.raises(SystemExit) as exc:
        runner._create_pipeline_config()
    assert exc.value.code == 2  # a usage error


def test_ingestion_create_pipeline_config_enables_subset(
    config, mocker, tmp_path
) -> None:
    from unified_kg_rag.domain.models import PipelineStageType

    mocker.patch.object(run_ingestion_pipeline, "load_cli_config", return_value=config)
    src = tmp_path / "src"
    src.mkdir()
    # Use a real stage name from the enum.
    stage = next(iter(PipelineStageType)).name
    args = _ing_parser().parse_args(
        ["--source-directory", str(src), "--enabled-stages", stage]
    )
    runner = run_ingestion_pipeline.IngestionPipelineRunner(args)
    pc = runner._create_pipeline_config()
    enabled = {s for s, on in pc.stages_enabled.items() if on}
    assert PipelineStageType[stage] in enabled
    # Only the requested stage is on.
    assert len(enabled) == 1


def test_ingestion_create_pipeline_config_defaults_all_stages(
    config, mocker, tmp_path
) -> None:
    from unified_kg_rag.domain.models import PipelineStageType

    mocker.patch.object(run_ingestion_pipeline, "load_cli_config", return_value=config)
    src = tmp_path / "src"
    src.mkdir()
    args = _ing_parser().parse_args(["--source-directory", str(src)])
    runner = run_ingestion_pipeline.IngestionPipelineRunner(args)
    pc = runner._create_pipeline_config()
    assert all(pc.stages_enabled.values())
    assert set(pc.stages_enabled.keys()) == set(PipelineStageType)


def test_ingestion_build_metrics_sink(tmp_path, monkeypatch) -> None:
    from unified_kg_rag.application.cli.metrics_args import build_metrics_sink
    from unified_kg_rag.shared import CloudWatchEMFSink, NullMetricsSink

    src = tmp_path / "src"
    src.mkdir()
    monkeypatch.setenv("UKR_METRICS_ENVIRONMENT", "dev")
    args_none = _ing_parser().parse_args(["--source-directory", str(src)])
    assert isinstance(
        build_metrics_sink(args_none.metrics_sink, query=False), NullMetricsSink
    )
    args_cw = _ing_parser().parse_args(
        ["--source-directory", str(src), "--metrics-sink", "cloudwatch"]
    )
    sink = build_metrics_sink(args_cw.metrics_sink, query=False)
    assert isinstance(sink, CloudWatchEMFSink)
    # Pipeline metrics: the Environment aggregate only, no Strategy series.
    assert (sink._environment, sink._dimension_keys) == ("dev", ())


# --- run_prompt_tuning: parser + corpus sample ----------------------------


def test_prompt_tuning_parser_requires_source_dir() -> None:
    with pytest.raises(SystemExit):
        run_prompt_tuning._build_parser().parse_args([])


def test_prompt_tuning_parser_defaults() -> None:
    # Canonical flag is --source-directory (matches run-ingestion).
    args = run_prompt_tuning._build_parser().parse_args(["--source-directory", "docs"])
    assert args.source_directory == Path("docs")
    assert args.output_path == Path("tuned_prompts.yaml")
    assert args.max_docs == 20
    assert args.config_path is None


def test_prompt_tuning_parser_has_no_legacy_aliases() -> None:
    # One naming scheme across the CLIs: --source-dir and --output are gone.
    parser = run_prompt_tuning._build_parser()
    for legacy in (["--source-dir", "docs"], ["--output", "x.yaml"]):
        with pytest.raises(SystemExit) as exc:
            parser.parse_args(["--source-directory", "docs", *legacy])
        assert exc.value.code == 2


def _minimal_pdf(text: str) -> bytes:
    stream = f"BT /F1 12 Tf 72 720 Td ({text}) Tj ET".encode()
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
        b"/Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R >>",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
        b"<< /Length %d >>\nstream\n" % len(stream) + stream + b"\nendstream",
    ]
    out = bytearray(b"%PDF-1.4\n")
    offsets = []
    for number, body in enumerate(objects, 1):
        offsets.append(len(out))
        out += b"%d 0 obj\n" % number + body + b"\nendobj\n"
    xref = len(out)
    out += b"xref\n0 %d\n0000000000 65535 f \n" % (len(objects) + 1)
    out += b"".join(b"%010d 00000 n \n" % offset for offset in offsets)
    out += b"trailer\n<< /Size %d /Root 1 0 R >>\n" % (len(objects) + 1)
    out += b"startxref\n%d\n%%%%EOF\n" % xref
    return bytes(out)


def test_prompt_tuning_samples_the_corpus_as_ingestion_reads_it(
    config, mocker, tmp_path
) -> None:
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    (corpus / "a.txt").write_bytes("한빛상사는 부품을 공급한다.".encode("cp949"))
    (corpus / "b.md").write_bytes("\ufeffbeta".encode())
    (corpus / "broken.pdf").write_text("not a pdf", encoding="utf-8")
    (corpus / "c.pdf").write_bytes(_minimal_pdf("Vendor ships to Buyer"))
    (corpus / "d.txt").write_text("past the limit", encoding="utf-8")
    (corpus / "skip.bin").write_text("ignored", encoding="utf-8")
    sampled: list[str] = []

    class _Tuner:
        def __init__(self, config) -> None: ...

        async def tune(self, texts, **_: object) -> None:
            sampled.extend(texts)
            raise KeyboardInterrupt

    mocker.patch.object(run_prompt_tuning, "load_cli_config", return_value=config)
    mocker.patch.object(run_prompt_tuning, "PromptTuner", _Tuner)
    argv = ["run-prompt-tuning", "--source-directory", str(corpus), "--max-docs", "3"]
    mocker.patch("sys.argv", argv)
    with pytest.raises((KeyboardInterrupt, SystemExit)):
        run_prompt_tuning.main()
    assert sampled[:2] == ["한빛상사는 부품을 공급한다.", "beta"]
    assert len(sampled) == 3 and "Vendor ships to Buyer" in sampled[2]


def test_prompt_tuning_main_no_texts_returns_1(config, mocker, tmp_path) -> None:
    mocker.patch.object(run_prompt_tuning, "load_cli_config", return_value=config)
    empty = tmp_path / "empty"
    empty.mkdir()
    mocker.patch("sys.argv", ["run-prompt-tuning", "--source-directory", str(empty)])
    # No text files -> early return 1, tuner/AWS never constructed.
    assert run_prompt_tuning.main() == 1


# --- run_visualization: parser + helpers ---------------------------------


def test_visualization_parser_finds_the_newest_export_without_a_data_path() -> None:
    args = run_visualization._build_parser().parse_args([])
    assert args.data_path is None and args.namespace is None
    assert args.cache_directory == Path("cache")
    assert (
        run_visualization._build_parser().parse_args(["--namespace", "t-1"]).namespace
        == "t-1"
    )
    with pytest.raises(SystemExit):
        run_visualization._build_parser().parse_args(["--namespace", "../x"])


def test_visualization_without_a_data_path_reads_the_namespace_s_stores(
    config, mocker, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    # rv24 perf 2: an incremental run exports nothing, so the newest export
    # may show an earlier build; the data is built from the stores instead.
    from unified_kg_rag.shared import StoreConnectionError

    args = run_visualization._build_parser().parse_args(
        [
            "--suffix",
            "t-1",
            "--output-directory",
            str(tmp_path / "out"),
            "--cache-directory",
            str(tmp_path / "cache"),
        ]
    )
    mocker.patch("unified_kg_rag.application.bootstrap.build_providers")
    built = tmp_path / "out" / "visualization_data.json"
    current = mocker.patch.object(
        run_visualization,
        "current_visualization_data",
        return_value=(built, {"nodes": 3, "edges": 2, "communities": 1}),
    )
    assert run_visualization._namespace_data(config, args) == built
    suffix, directories, target = current.call_args.args[1:]
    assert (suffix, target) == ("t-1", built)
    assert tmp_path / "cache" in directories
    # Nothing stored under it: a usage error, as no export was.
    current.return_value = (built, {"nodes": 0, "edges": 0, "communities": 0})
    with pytest.raises(SystemExit) as stopped:
        run_visualization._namespace_data(config, args)
    assert stopped.value.code == 2
    # The stores unreachable: the newest export, with a warning.
    current.side_effect = StoreConnectionError("down")
    with pytest.raises(StoreConnectionError):
        run_visualization._namespace_data(config, args)
    old = tmp_path / "cache" / "p1" / "visualization" / "visualization_data.json"
    old.parent.mkdir(parents=True)
    old.write_text('{"namespace": "t-1", "built_at": null, "nodes": []}')
    with caplog.at_level("WARNING"):
        assert run_visualization._namespace_data(config, args) == old
    assert "may be older than they are" in caplog.text


def test_visualization_parser_defaults() -> None:
    args = run_visualization._build_parser().parse_args(["--data-path", "g.json"])
    assert args.data_path == Path("g.json")
    # None: visualization_outputs/<namespace> (main resolves it).
    assert args.output_directory is None
    # None: every registered renderer, leaving out one whose extra is missing
    # (a named list needs every extra it names).
    assert args.renderers is None


def test_visualization_parser_multiple_renderers() -> None:
    args = run_visualization._build_parser().parse_args(
        ["--data-path", "g.json", "--renderers", "interactive", "static"]
    )
    assert args.renderers == ["interactive", "static"]


def test_visualization_renderers_are_checked_after_the_plugins_load(
    capsys: pytest.CaptureFixture[str],
) -> None:
    # Regression (rv25): argparse choices, built before load_cli_config
    # loaded the plugins, refused a plugin's renderer and any other case
    # ("Static") the registry takes.
    from unified_kg_rag.adapters.renderers import (
        BaseRenderer,
        RenderContext,
        register_renderer,
    )
    from unified_kg_rag.adapters.renderers.base import _RENDERERS

    args = run_visualization._build_parser().parse_args(
        ["--data-path", "g.json", "--renderers", "Plugged_Probe", "bogus"]
    )
    assert args.renderers == ["Plugged_Probe", "bogus"]

    @register_renderer("plugged_probe")
    class _Plugged(BaseRenderer):
        def render(self, context: RenderContext, output_dir: Path) -> list[Path]:
            return []

    try:
        assert run_visualization._requested_renderers(
            ["Static", "plugged_probe", "static", "PLUGGED_PROBE"]
        ) == ["static", "plugged_probe"]
        with pytest.raises(SystemExit) as excinfo:
            run_visualization._requested_renderers(["interactive", "bogus"])
    finally:
        _RENDERERS.entries.pop("plugged_probe", None)
    assert excinfo.value.code == 2
    err = capsys.readouterr().err
    assert "--renderers: No renderer registered for 'bogus'" in err
    assert "static" in err


def test_visualization_hierarchy_entries_from_dict() -> None:
    data = {"communities": {"hierarchy": [{"community_id": "c1"}]}}
    assert run_visualization._hierarchy_entries(data) == [{"community_id": "c1"}]


def test_visualization_hierarchy_entries_from_list() -> None:
    data = {"communities": [{"community_id": "c2"}]}
    assert run_visualization._hierarchy_entries(data) == [{"community_id": "c2"}]


def test_visualization_hierarchy_entries_empty() -> None:
    assert run_visualization._hierarchy_entries({}) == []


def test_visualization_to_communities_infers_size_from_nodes() -> None:
    entries = [{"community_id": "c1", "level": 0, "nodes": ["a", "b", "c"]}]
    comms = run_visualization._to_communities(entries)
    assert len(comms) == 1
    assert comms[0].id == "c1"
    assert comms[0].size == 3


def test_visualization_to_hierarchical_communities() -> None:
    entries = [
        {
            "community_id": "c1",
            "level": 1,
            "nodes": ["a", "b"],
            "parent": "root",
            "children": ["c2"],
        }
    ]
    hcs = run_visualization._to_hierarchical_communities(entries)
    assert len(hcs) == 1
    assert hcs[0].community_id == "c1"
    assert hcs[0].level == 1
    assert hcs[0].nodes == {"a", "b"}
    assert hcs[0].parent_id == "root"
    assert hcs[0].children_ids == ["c2"]


def test_visualization_load_render_context_roundtrip(tmp_path) -> None:
    import json

    data = {
        "nodes": [{"id": "n1", "attributes": {"label": "x"}}, {"id": "n2"}],
        "edges": [{"source": "n1", "target": "n2", "attributes": {"w": 1}}],
        "communities": {"hierarchy": []},
        "centrality": {"n1": {"node_id": "n1", "degree": 0.5}},
        "layout": {"n1": [0.0, 0.0]},
    }
    path = tmp_path / "viz.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    ctx = run_visualization.load_render_context(path)
    assert ctx.graph.number_of_nodes() == 2
    assert ctx.graph.number_of_edges() == 1
    assert "n1" in ctx.centrality
    assert ctx.layout == {"n1": [0.0, 0.0]}


# --- run_rag_chain: RAGChainRunner._run_query execution path (AWS-free) ------


async def test_rag_run_query_success_wraps_result(config, mocker) -> None:
    from unittest.mock import AsyncMock

    from unified_kg_rag.application.cli.run_rag_chain import RAGInput

    mocker.patch.object(run_rag_chain, "load_cli_config", return_value=config)
    args = _rag_parser().parse_args(["-q", "hi"])
    runner = run_rag_chain.RAGChainRunner(args)
    # Stub the chain so no AWS is touched.
    runner.rag_chain = mocker.MagicMock()
    result = mocker.MagicMock()
    result.model_dump.return_value = {"answer": "A", "sources": []}
    runner.rag_chain.ainvoke = AsyncMock(return_value=result)

    out = await runner._run_query(RAGInput(query="hi"))
    assert out["success"] is True
    assert out["answer"] == "A"


async def test_rag_search_mode_runs_retrieval_only(config, mocker) -> None:
    from unittest.mock import AsyncMock

    from unified_kg_rag.application.cli.run_rag_chain import RAGInput

    mocker.patch.object(run_rag_chain, "load_cli_config", return_value=config)
    args = _rag_parser().parse_args(["-q", "hi", "--mode", "search"])
    runner = run_rag_chain.RAGChainRunner(args)
    runner.rag_chain = mocker.MagicMock()
    result = mocker.MagicMock()
    result.model_dump.return_value = {"search_results": {"results": []}}
    runner.rag_chain.asearch = AsyncMock(return_value=result)
    runner.rag_chain.ainvoke = AsyncMock()

    out = await runner._run_query(RAGInput(query="hi"))
    assert out["success"] is True
    assert out["search_results"] == {"results": []}
    runner.rag_chain.ainvoke.assert_not_awaited()


async def test_rag_run_query_error_is_captured(config, mocker) -> None:
    from unittest.mock import AsyncMock

    from unified_kg_rag.application.cli.run_rag_chain import RAGInput

    mocker.patch.object(run_rag_chain, "load_cli_config", return_value=config)
    args = _rag_parser().parse_args(["-q", "hi"])
    runner = run_rag_chain.RAGChainRunner(args)
    runner.rag_chain = mocker.MagicMock()
    runner.rag_chain.ainvoke = AsyncMock(side_effect=RuntimeError("boom"))

    out = await runner._run_query(RAGInput(query="hi", conversation_id="c1"))
    assert out["success"] is False
    # An unexpected failure's text masked (conventions.shown_text).
    assert out["error"] == f"RuntimeError: {INTERNAL_ERROR_MESSAGE}"
    assert out["conversation_id"] == "c1"  # preserved for the caller


async def test_rag_run_query_raises_without_chain(config, mocker) -> None:
    from unified_kg_rag.application.cli.run_rag_chain import RAGInput

    mocker.patch.object(run_rag_chain, "load_cli_config", return_value=config)
    args = _rag_parser().parse_args(["-q", "hi"])
    runner = run_rag_chain.RAGChainRunner(args)
    runner.rag_chain = None
    with pytest.raises(RuntimeError, match="not initialized"):
        await runner._run_query(RAGInput(query="hi"))


# --- run_ingestion_pipeline: metadata operations exit codes ---------------


def _metadata_runner(config, mocker, *flags: str):
    mocker.patch.object(run_ingestion_pipeline, "load_cli_config", return_value=config)
    mocker.patch.object(run_ingestion_pipeline.Confirm, "ask", return_value=True)
    mocker.patch.object(run_ingestion_pipeline.sys.stdin, "isatty", return_value=True)
    args = _ing_parser().parse_args([*flags, "--pipeline-id", "pid"])
    runner = run_ingestion_pipeline.IngestionPipelineRunner(args)
    runner.pipeline = mocker.MagicMock()
    return runner


def test_verify_metadata_unknown_pipeline_reports_not_found(config, mocker) -> None:
    from unified_kg_rag.shared import PipelineExecutionError

    runner = _metadata_runner(config, mocker, "--verify-metadata")
    runner.pipeline.state_manager.pipeline_exists.return_value = False
    with pytest.raises(PipelineExecutionError, match="not found"):
        runner._handle_metadata_operations()
    runner.pipeline.verify_pipeline_metadata.assert_not_called()


@pytest.mark.parametrize("name", ["GRAPH_EXTRACTION", "Graph_Extraction", " gleaning"])
def test_resume_from_stage_is_case_insensitive(name) -> None:
    args = _ing_parser().parse_args(["--resume-from-stage", name])
    assert args.resume_from_stage == name.strip().lower()


def test_resume_from_stage_rejects_an_unknown_stage(capsys) -> None:
    with pytest.raises(SystemExit) as exc:
        _ing_parser().parse_args(["--resume-from-stage", "grpah_extraction"])
    assert exc.value.code == 2
    err = capsys.readouterr().err
    assert "grpah_extraction" in err and "graph_extraction" in err


def test_missing_config_path_is_a_usage_error(tmp_path, capsys) -> None:
    with pytest.raises(SystemExit) as exc:
        _ing_parser().parse_args(["--config-path", str(tmp_path / "nope.yaml")])
    assert exc.value.code == 2
    assert "configuration file not found" in capsys.readouterr().err


def test_force_rebuild_still_writes_the_stage_cache(config, mocker, tmp_path) -> None:
    mocker.patch.object(run_ingestion_pipeline, "load_cli_config", return_value=config)
    src = tmp_path / "src"
    src.mkdir()
    args = _ing_parser().parse_args(["--source-directory", str(src), "--force-rebuild"])
    pipeline_config = run_ingestion_pipeline.IngestionPipelineRunner(
        args
    )._create_pipeline_config()
    assert pipeline_config.force_rebuild is True
    assert pipeline_config.cache_enabled is True


def test_verify_metadata_valid_is_handled(config, mocker) -> None:
    runner = _metadata_runner(config, mocker, "--verify-metadata")
    runner.pipeline.verify_pipeline_metadata.return_value = True
    assert runner._handle_metadata_operations() is True


def test_repair_metadata_is_gone(capsys) -> None:
    # It loaded the metadata it was meant to repair, so on a corrupt file it
    # failed exactly like --verify-metadata and never repaired anything.
    with pytest.raises(SystemExit) as exc:
        _ing_parser().parse_args(["--repair-metadata", "--pipeline-id", "pid"])
    assert exc.value.code == 2
    assert "--repair-metadata" in capsys.readouterr().err


def test_verify_metadata_corrupt_fails(config, mocker) -> None:
    from unified_kg_rag.shared import PipelineExecutionError

    runner = _metadata_runner(config, mocker, "--verify-metadata")
    runner.pipeline.verify_pipeline_metadata.return_value = False
    with pytest.raises(PipelineExecutionError, match="corrupted"):
        runner._handle_metadata_operations()


@pytest.mark.parametrize("fails", [False, True])
def test_eval_main_closes_the_chain(config, mocker, fails) -> None:
    """run-eval must release the chain's retriever sockets on every exit path,
    or the process ends with "Unclosed client session / connector" warnings."""
    chain = MagicMock()
    chain.aclose = AsyncMock()
    mocker.patch.object(run_evaluation, "GraphRAGChain", return_value=chain)
    mocker.patch.object(run_evaluation, "load_cli_config", return_value=config)
    mocker.patch.object(conventions, "setup_logging")
    # The endpoint preflight runs before the chain is built; this test is
    # about closing the chain, so let the preflight pass.
    mocker.patch.object(run_evaluation, "missing_endpoints_error", return_value=None)
    runner = MagicMock()
    runner.run = AsyncMock(side_effect=RuntimeError("boom") if fails else None)
    runner.run.return_value = 0
    mocker.patch.object(run_evaluation, "EvaluationRunner", return_value=runner)
    mocker.patch.object(sys, "argv", ["run-eval", "--data-path", "d.json"])

    with pytest.raises(SystemExit) if fails else contextlib.nullcontext():
        run_evaluation.main()

    chain.aclose.assert_awaited_once()


# --- help epilogs ---------------------------------------------------------


_DOCS_URL = "https://github.com/awslabs/unified-kg-rag-on-aws/blob/main/"


@pytest.mark.parametrize(
    ("parser", "command"),
    [
        (_ing_parser, "run-ingestion"),
        (_rag_parser, "run-rag"),
        (_eval_parser, "run-eval"),
        (run_visualization._build_parser, "run-visualization"),
        (run_prompt_tuning._build_parser, "run-prompt-tuning"),
        (prepare_benchmark._parser, "prepare-benchmark"),
        (run_console._build_parser, "run-console"),
    ],
)
def test_help_epilog_shows_an_example_and_a_live_doc_section(parser, command) -> None:
    help_text = parser().format_help()
    assert f"example:\n  {command} " in help_text
    url = help_text.split("documentation:\n  ", 1)[1].split()[0]
    assert url.startswith(f"{_DOCS_URL}docs/"), url
    path, _, fragment = url.removeprefix(_DOCS_URL).partition("#")
    page = Path(__file__).resolve().parents[2] / path
    assert page.is_file(), f"{command}: no {path}"
    assert fragment, f"{command}: {url} names no section"
    assert unquote(fragment) in check_docs().fragments(page), f"{command}: {url}"


@pytest.mark.parametrize("namespace", ["Bad", "a/b", "a,b", "x*", ""])
def test_an_invalid_namespace_is_a_usage_error(namespace: str) -> None:
    # Before, it was accepted and every query failed (exit 1).
    eval_parser = run_evaluation.CommandLineInterface._setup_arguments()
    for parser, args in (
        (_rag_parser(), ["--query", "q"]),
        (eval_parser, ["--data-path", "eval.json"]),
    ):
        assert parser.parse_args([*args, "--namespace", "ok"]).namespace == "ok"
        with pytest.raises(SystemExit) as exc:
            parser.parse_args([*args, "--namespace", namespace])
        assert exc.value.code == 2


def test_a_valid_namespace_is_kept() -> None:
    assert (
        _rag_parser().parse_args(["--query", "q", "--namespace", "tenant-a"]).namespace
        == "tenant-a"
    )


@pytest.mark.slow
@pytest.mark.parametrize(
    "module", ["run_evaluation", "prepare_benchmark", "run_rag_chain", "run_describe"]
)
def test_help_loads_no_chain_or_evaluation_manager(module: str) -> None:
    # --help took ~3 s for run-eval and prepare-benchmark: the module
    # imported the RAG chain, every search strategy and the evaluation
    # manager before parsing anything.
    import subprocess
    import sys

    code = (
        "import sys\n"
        f"from unified_kg_rag.application.cli import {module} as cli\n"
        "heavy = [m for m in sys.modules if m.endswith(('.rag_chain', "
        "'.evaluation_manager', '.autoq')) or '.search_strategies' in m]\n"
        "print(heavy)\n"
    )
    out = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    ).stdout
    assert out.strip() == "[]", out
