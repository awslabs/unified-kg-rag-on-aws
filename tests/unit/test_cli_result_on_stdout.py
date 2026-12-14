# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Every text-mode CLI keeps stdout for its result off a terminal.

Only run-rag did: ``run-ingestion ... > out.txt`` wrote the banner, the
settings panel, "Initializing pipeline...", the tables and an error line to
stdout (imp A10-11, maintainer decision D5). The chatter now goes to stderr
there, as in JSON mode, and the result alone to stdout."""

from __future__ import annotations

import argparse
import sys
from datetime import datetime
from pathlib import Path

import pytest

from tests.unit.test_cli_parsing import _eval_parser, _ing_parser
from unified_kg_rag.application.cli import (
    prepare_benchmark,
    run_evaluation,
    run_ingestion_pipeline,
)
from unified_kg_rag.application.cli.conventions import (
    json_output,
    plain_result,
    result_on_stdout,
)
from unified_kg_rag.application.cli.display import console

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("terminal", [True, False])
def test_the_result_goes_to_stdout_and_the_rest_off_a_terminal_to_stderr(
    terminal: bool, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(sys.stdout, "isatty", lambda: terminal)
    args = argparse.Namespace(output_format="text")
    json_output(args)
    plain_result(args)
    console.print("banner")
    with result_on_stdout():
        console.print("result")
    console.print("progress")
    out, err = capsys.readouterr()
    if terminal:
        assert out.split() == ["banner", "result", "progress"] and not err
    else:
        assert out.split() == ["result"]
        assert err.split() == ["banner", "progress"]


def test_json_mode_keeps_stdout_for_the_document(
    capsys: pytest.CaptureFixture[str],
) -> None:
    json_output(argparse.Namespace(output_format="json"))
    with result_on_stdout():
        console.print("a table")
    out, err = capsys.readouterr()
    assert not out and "a table" in err


def test_a_piped_run_ingestion_prints_its_result_alone(
    config, mocker, capsys: pytest.CaptureFixture[str]
) -> None:
    mocker.patch.object(run_ingestion_pipeline, "load_cli_config", return_value=config)
    mocker.patch.object(sys.stdout, "isatty", return_value=False)
    args = _ing_parser().parse_args(["--verify-metadata", "--pipeline-id", "pid"])
    runner = run_ingestion_pipeline.IngestionPipelineRunner(args)
    runner.pipeline = mocker.MagicMock()
    assert runner._handle_metadata_operations()
    out, err = capsys.readouterr()
    assert out.strip() == "✓ Metadata file is valid"
    assert "Verifying metadata" in err


def test_a_piped_run_eval_prints_its_summary_on_stdout(
    config, mocker, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from unified_kg_rag.domain.models import EvaluationSummary

    mocker.patch.object(sys.stdout, "isatty", return_value=False)
    data = tmp_path / "d.json"
    data.write_text("[]")
    args = _eval_parser().parse_args(["--data-path", str(data)])
    runner = run_evaluation.EvaluationRunner(args, None, config)
    console.print("Initializing Evaluation")
    runner._print_summary(
        EvaluationSummary(
            total_queries=2,
            successful_evaluations=2,
            failed_evaluations=0,
            evaluation_start_time=datetime(2026, 1, 1),
            evaluation_end_time=datetime(2026, 1, 1),
        ),
        1.0,
    )
    out, err = capsys.readouterr()
    assert "Evaluation Summary" in out and "Initializing" not in out
    assert "Initializing Evaluation" in err


def test_a_piped_prepare_benchmark_error_goes_to_stderr(
    tmp_path: Path, mocker, capsys: pytest.CaptureFixture[str]
) -> None:
    mocker.patch.object(sys.stdout, "isatty", return_value=False)
    mocker.patch.object(
        prepare_benchmark.structural, "prepare", side_effect=OSError("disk full")
    )
    with pytest.raises(SystemExit):
        prepare_benchmark.main(
            ["structural", "--output-directory", str(tmp_path / "s")]
        )
    out, err = capsys.readouterr()
    assert not out and "disk full" in err
