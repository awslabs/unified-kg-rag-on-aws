# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""A completed ``run-ingestion --output-format json`` result prices its model
calls (``cost_usd``) at ``models.prices``, as a query's metadata and a
budget stop's status do (e2e-l1-5: a completed run with every model priced
had no ``cost_usd``; only the budget stop set it)."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any

import pytest

from unified_kg_rag.application.cli import run_ingestion_pipeline
from unified_kg_rag.application.ingestion.pipeline_metrics import LLM_USAGE_METRIC
from unified_kg_rag.domain.models import (
    Config,
    PipelineConfig,
    PipelineContext,
    PipelineStageResult,
    PipelineStageStatus,
)
from unified_kg_rag.domain.pricing import ModelPrice

pytestmark = pytest.mark.unit

_LLM = "model-a"
_EMBEDDER = "embedder-a"


def _usage() -> dict[str, Any]:
    llm = {"llm_calls": 4, "input_tokens": 1_000_000, "output_tokens": 100_000}
    embedding = {"embedding_calls": 2, "embedding_input_tokens": 500_000}
    return {
        **llm,
        **embedding,
        "by_model": {_LLM: llm, _EMBEDDER: embedding},
    }


def _result(config: Config, mocker, tmp_path: Path) -> dict[str, Any]:
    mocker.patch.object(run_ingestion_pipeline, "load_cli_config", return_value=config)
    src = tmp_path / f"src-{len(list(tmp_path.iterdir()))}"
    src.mkdir()
    args = run_ingestion_pipeline.CommandLineInterface._setup_arguments().parse_args(
        ["--source-directory", str(src), "--output-format", "json"]
    )
    runner = run_ingestion_pipeline.IngestionPipelineRunner(args)
    runner.pipeline = mocker.MagicMock(
        executed_stages=frozenset({"graph_extraction", "indexing"})
    )
    context = PipelineContext(
        pipeline_id="run-1",
        config=PipelineConfig(),
        status=PipelineStageStatus.COMPLETED,
        start_time=datetime.now(),
        source_directory=src,
        stage_results=[
            PipelineStageResult(
                stage_name="graph_extraction",
                status=PipelineStageStatus.COMPLETED,
                start_time=datetime.now(),
                metrics={LLM_USAGE_METRIC: _usage()},
            ),
            # A stage restored from the cache spent nothing in this run.
            PipelineStageResult(
                stage_name="text_chunking",
                status=PipelineStageStatus.COMPLETED,
                start_time=datetime.now(),
                metrics={LLM_USAGE_METRIC: _usage()},
            ),
        ],
    )
    return json.loads(json.dumps(runner._json_result(context)))


def test_a_completed_run_prices_its_calls(mocker, tmp_path: Path) -> None:
    config = Config()
    config.models.prices = {
        _LLM: ModelPrice(input_per_million_tokens=2.0, output_per_million_tokens=10.0),
        _EMBEDDER: ModelPrice(embedding_per_million_tokens=0.02),
    }
    result = _result(config, mocker, tmp_path)
    assert result["status"] == "completed"
    # 1M input x $2 + 100k output x $10 + 500k embedding tokens x $0.02, of
    # the executed stage only.
    assert result["cost_usd"] == pytest.approx(2.0 + 1.0 + 0.01)
    assert "unpriced_models" not in result
    assert result["token_usage"]["llm_calls"] == 4


def test_a_run_with_an_unpriced_model_names_it_instead(mocker, tmp_path: Path) -> None:
    config = Config()
    config.models.prices = {_EMBEDDER: ModelPrice(embedding_per_million_tokens=0.02)}
    result = _result(config, mocker, tmp_path)
    assert "cost_usd" not in result
    assert result["unpriced_models"] == [_LLM]
    # An embedding model without a price is left out of the cost, named.
    config.models.prices = {
        _LLM: ModelPrice(input_per_million_tokens=2.0, output_per_million_tokens=10.0)
    }
    result = _result(config, mocker, tmp_path)
    assert result["cost_usd"] == pytest.approx(3.0)
    assert result["unpriced_models"] == [_EMBEDDER]


def test_a_run_without_prices_reports_no_cost(mocker, tmp_path: Path) -> None:
    result = _result(Config(), mocker, tmp_path)
    assert "cost_usd" not in result and "unpriced_models" not in result
    assert result["token_usage"]["input_tokens"] == 1_000_000
