# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""``run-eval --export bedrock-rag`` (imp A8-14): saved answers as the dataset
of an Amazon Bedrock retrieve-and-generate evaluation job that brings its
own inference responses, checked against the documented record format."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from tests.unit.test_offline_comparison import _T0, _cli, _save
from unified_kg_rag.domain.models import (
    EvaluationMetric,
    EvaluationMetricType,
    EvaluationReport,
    EvaluationResult,
    EvaluatorType,
)
from unified_kg_rag.evaluation.bedrock_export import bedrock_rag_records

pytestmark = pytest.mark.unit

# The retrieve-and-generate BYOI record of the Amazon Bedrock user guide
# ("Use custom metrics ..." and the retrieve-and-generate prompt dataset
# page): key -> (required, type or nested shape). "?" keys are optional.
_TEXT = {"content": [{"text": str}]}
_SCHEMA: dict[str, Any] = {
    "conversationTurns": [
        {
            "prompt": _TEXT,
            "referenceResponses?": [_TEXT],
            "referenceContexts?": [_TEXT],
            "output?": {
                "text": str,
                "modelIdentifier?": str,
                "knowledgeBaseIdentifier": str,
                "retrievedPassages": {
                    "retrievalResults": [
                        {
                            "name?": str,
                            "content": {"text": str},
                            "metadata?": {"*": str},
                        }
                    ]
                },
            },
        }
    ]
}


def _check(value: Any, shape: Any, where: str = "$") -> None:
    if isinstance(shape, type):
        assert isinstance(value, shape), where
    elif isinstance(shape, list):
        assert isinstance(value, list), where
        for i, item in enumerate(value):
            _check(item, shape[0], f"{where}[{i}]")
    else:
        assert isinstance(value, dict), where
        if "*" in shape:
            for key, item in value.items():
                assert isinstance(key, str), where
                _check(item, shape["*"], f"{where}.{key}")
            return
        allowed = {k.rstrip("?"): k for k in shape}
        assert set(value) <= set(allowed), (where, set(value) - set(allowed))
        for key, spec in allowed.items():
            if key in value:
                _check(value[key], shape[spec], f"{where}.{key}")
            else:
                assert spec.endswith("?"), f"{where}.{key} missing"


def _results() -> list[EvaluationResult]:
    return [
        EvaluationResult(
            query_id="q1",
            question="Who ships widgets?",
            generated_answer="Depot ships widgets [1].",
            ground_truth="Depot",
            search_strategy="local",
            retrieved_contexts=["Depot ships widgets for Vendor.", "Vendor buys."],
            retrieved_source_ids=[["unit-1", "unit-2"], ["unit-3"]],
            retrieved_source_types=["text", "entity"],
        ),
        EvaluationResult(
            query_id="q2",
            question="Who buys?",
            generated_answer="Vendor.",
            ground_truth="",
            search_strategy="local",
            retrieved_contexts=["Vendor buys."],
        ),
        EvaluationResult(
            query_id="q3",
            question="Who failed?",
            generated_answer="",
            ground_truth="x",
            error=True,
        ),
    ]


def test_each_answer_is_a_documented_record() -> None:
    records, skipped = bedrock_rag_records(
        _results(), strategy="local", model="anthropic.claude-sonnet-5-5"
    )
    assert skipped == 1 and len(records) == 2
    for record in records:
        _check(record, _SCHEMA)
        json.dumps(record)  # one JSON line
    [turn] = records[0]["conversationTurns"]
    assert turn["prompt"] == {"content": [{"text": "Who ships widgets?"}]}
    assert turn["referenceResponses"] == [{"content": [{"text": "Depot"}]}]
    output = turn["output"]
    assert output["knowledgeBaseIdentifier"] == "unified-kg-rag:local"
    assert output["modelIdentifier"] == "anthropic.claude-sonnet-5-5"
    passages = output["retrievedPassages"]["retrievalResults"]
    assert passages[0] == {
        "name": "unit-1,unit-2",
        "content": {"text": "Depot ships widgets for Vendor."},
        "metadata": {"source_type": "text"},
    }
    # No gold: no reference; no provenance: a name by rank, no metadata.
    [second] = records[1]["conversationTurns"]
    assert "referenceResponses" not in second
    assert second["output"]["retrievedPassages"]["retrievalResults"] == [
        {"name": "context 0", "content": {"text": "Vendor buys."}}
    ]


def test_run_eval_exports_each_saved_run(tmp_path: Path) -> None:
    saved = tmp_path / "runs"
    results = _results()
    reports = [
        EvaluationReport(
            query_id=r.query_id,
            evaluator_type=EvaluatorType.ANSWER_MATCH,
            metrics=[
                EvaluationMetric(
                    metric_type=EvaluationMetricType.ANSWER_CONTAINS, value=1.0
                )
            ],
        )
        for r in results
    ]
    _save(
        saved,
        "local",
        (reports, results),
        stamp="20260101_090000_aaaaaaaa",
        order=["local"],
        started=_T0,
        manifest={"run_id": "r1", "repeat": 1},
    )
    target = tmp_path / "out"
    code, out = _cli(
        [
            "--from-results",
            str(saved),
            "--export",
            "bedrock-rag",
            "--output-directory",
            str(target),
        ]
    )
    assert code == 0
    [name] = out["files"]["exports"]
    lines = (
        (Path(out["output_directory"]) / name).read_text(encoding="utf-8").splitlines()
    )
    assert len(lines) == 2
    for line in lines:
        _check(json.loads(line), _SCHEMA)
    assert (
        json.loads(lines[0])["conversationTurns"][0]["output"]["modelIdentifier"]
        == "m-a"
    )
