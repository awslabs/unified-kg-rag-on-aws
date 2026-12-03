# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""run-ingestion's help and next-step texts match what the run does: the
parsed export is named by its corpus path, and a stage whose model calls
passed their call timeout gets the settings that set it."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

import pytest

from unified_kg_rag.application.cli import run_ingestion_pipeline
from unified_kg_rag.domain.models import (
    PipelineConfig,
    PipelineContext,
    PipelineStageResult,
    PipelineStageStatus,
)

pytestmark = pytest.mark.unit


def _failed(message: str) -> PipelineContext:
    return PipelineContext(
        pipeline_id="run-3",
        config=PipelineConfig(),
        status=PipelineStageStatus.FAILED,
        start_time=datetime.now(),
        source_directory=Path("src"),
        stage_results=[
            PipelineStageResult(
                stage_name="graph_extraction",
                status=PipelineStageStatus.FAILED,
                start_time=datetime.now(),
                error_message=message,
            )
        ],
    )


def test_a_timed_out_stage_s_next_step_names_the_timeout_settings() -> None:
    runner = run_ingestion_pipeline.IngestionPipelineRunner
    step = runner._next_step(
        _failed(
            "Stage 'graph_extraction' failed: 3 of its 3 failed model calls "
            "ended in TimeoutError after their retries: they timed out at the "
            "300s call timeout (a model server slower than the calls sent to "
            "it at once) ..."
        )
    )
    assert step.startswith("The model calls timed out: raise ")
    assert "providers.llm.timeout_seconds" in step
    assert "processing.max_concurrency" in step
    assert "--pipeline-id run-3" in step
    # Any other failure keeps the generic step.
    other = runner._next_step(_failed("boom"))
    assert other.startswith("Fix the cause, then rerun with --pipeline-id run-3")


def test_the_output_directory_help_names_the_export_by_its_path() -> None:
    parser = run_ingestion_pipeline.CommandLineInterface._setup_arguments()
    (action,) = [a for a in parser._actions if "--output-directory" in a.option_strings]
    assert "<path>.json" in action.help and "a/notes.txt.json" in action.help
    assert "<stem>" not in action.help
