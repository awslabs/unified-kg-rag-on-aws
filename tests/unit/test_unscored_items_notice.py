# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""A dataset whose items the run cannot score says so (imp A8-7 steps 1-2).

A walkthrough on ``prepare-benchmark assertions`` output scored no answer
and said nothing: answer_match and graph_aware skipped every item, the 56
assertions were ignored (``assertion`` is opt-in), and 8 activity questions
carried nothing to score. Scoring them took two more run-eval invocations."""

from __future__ import annotations

from pathlib import Path

import pytest

from unified_kg_rag.application.cli.assertion_benchmark import score_command
from unified_kg_rag.domain.models import (
    EvaluationGroundTruth,
    EvaluationQuery,
    EvaluatorType,
)
from unified_kg_rag.evaluation.assertion_evaluator import assertions_of
from unified_kg_rag.evaluation.evaluation_manager import EvaluationManager

pytestmark = pytest.mark.unit

_DEFAULTS = [
    EvaluatorType.ANSWER_MATCH,
    EvaluatorType.RETRIEVAL,
    EvaluatorType.GRAPH_AWARE,
]


def _items() -> tuple[list[EvaluationQuery], list[EvaluationGroundTruth]]:
    queries = [EvaluationQuery(query_id=f"q{i}", question=f"Q{i}?") for i in range(5)]
    assertions = assertions_of({"assertions": ["Vendor ships widgets."]})
    truths = [
        EvaluationGroundTruth(query_id="q0", ground_truth="", assertions=assertions),
        EvaluationGroundTruth(query_id="q1", ground_truth="", assertions=assertions),
        EvaluationGroundTruth(query_id="q2", ground_truth="Depot"),
        # q3 has no ground truth at all; q4 an empty one.
        EvaluationGroundTruth(query_id="q4", ground_truth=""),
    ]
    return queries, truths


def test_the_notice_names_the_skipped_answer_scoring() -> None:
    queries, truths = _items()
    notice = EvaluationManager.unscored_items_notice(queries, truths, _DEFAULTS)
    assert notice == (
        "Unscored answers: 2 of 5 items carry assertions and the assertion "
        "evaluator is off (add it to --evaluators); 2 of 5 items have no gold "
        "answer, reference sources, expected entities or assertions: only "
        "--pairwise-judge (over two --search-strategy) scores them."
    )
    # Each part goes once the run scores it.
    notice = EvaluationManager.unscored_items_notice(
        queries, truths, [*_DEFAULTS, EvaluatorType.ASSERTION], pairwise_judge=True
    )
    assert notice is None


def test_prepare_benchmark_prints_the_run_eval_line_that_scores_it() -> None:
    rows = [
        {"question": "Q0?", "assertions": ["a"], "reference_sources": ["x.txt"]},
        {"question": "Q1?"},  # an activity question: nothing to score
    ]
    command = score_command(
        Path("bench"), rows, ["answer_match", "retrieval"], "config.yaml"
    )
    assert command == (
        "run-eval --config-path config.yaml --data-path bench/eval_data.json "
        "--evaluators answer_match,retrieval,assertion "
        "--search-strategy local,mix --pairwise-judge"
    )
    assert score_command(Path("b"), rows[:1], ["assertion"]) == (
        "run-eval --data-path b/eval_data.json --evaluators assertion"
    )
