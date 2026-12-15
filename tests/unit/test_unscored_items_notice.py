# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""A dataset whose items the run cannot score says so (imp A8-7 steps 1-2).

A walkthrough on ``prepare-benchmark assertions`` output scored no answer
and said nothing: answer_match and graph_aware skipped every item, the 56
assertions were ignored (``assertion`` is opt-in), and 8 activity questions
carried nothing to score. Scoring them took two more run-eval invocations."""

from __future__ import annotations

from pathlib import Path
from typing import Any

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


def _runner(
    argv: list[str], config: Any, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> Any:
    from unified_kg_rag.application.cli import run_evaluation

    dataset = tmp_path / "eval.json"
    dataset.write_text("[]", encoding="utf-8")

    built: list[Any] = []

    class _Manager:
        def __init__(self, config: Any, rag_chain: Any = None) -> None:
            built.append(config)

    monkeypatch.setattr(run_evaluation, "EvaluationManager", _Manager)
    args = run_evaluation.CommandLineInterface().parser.parse_args(
        ["--data-path", str(dataset), *argv]
    )
    runner = run_evaluation.EvaluationRunner(args, None, config)
    runner._built = built
    return runner


@pytest.mark.parametrize(
    ("argv", "config_evaluators", "selected"),
    [
        ([], None, True),  # the defaults: assertion added
        (["--evaluators", "answer_match,retrieval"], None, False),  # chosen
        ([], ["answer_match"], False),  # chosen in the config
    ],
)
def test_a_judge_only_dataset_selects_the_assertion_judge(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    argv: list[str],
    config_evaluators: list[str] | None,
    selected: bool,
) -> None:
    # E7 (imp A8-7 step 3): items that carry assertions and no gold answer
    # can only be judged; with the evaluators left at their defaults the run
    # adds the assertion judge (the walkthrough: 4 commands -> 3).
    from unified_kg_rag.domain.models import Config

    config = (
        Config.model_validate({"evaluation": {"enabled_evaluators": config_evaluators}})
        if config_evaluators
        else Config()
    )
    runner = _runner(argv, config, monkeypatch, tmp_path)
    _, truths = _items()
    runner._select_judges(truths)
    enabled = runner.config.evaluation.enabled_evaluators
    assert (EvaluatorType.ASSERTION in enabled) is selected
    assert bool(runner._built) is selected
    if selected:
        assert enabled[:-1] == Config().evaluation.enabled_evaluators


def test_a_dataset_with_gold_answers_keeps_the_defaults(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from unified_kg_rag.domain.models import Config

    runner = _runner([], Config(), monkeypatch, tmp_path)
    assertions = assertions_of({"assertions": ["Vendor ships widgets."]})
    runner._select_judges(
        [
            EvaluationGroundTruth(
                query_id="q", ground_truth="Depot", assertions=assertions
            )
        ]
    )
    assert EvaluatorType.ASSERTION not in runner.config.evaluation.enabled_evaluators
