# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""What a comparison could detect: the minimum detectable difference of each
delta and the split of its variance between questions and repeats.
"Not significant" at n = 12 read as "no difference" while only about
25 points were detectable."""

from __future__ import annotations

import math
from datetime import datetime

import numpy as np
import pytest

from unified_kg_rag.domain.models import (
    EvaluationMetric,
    EvaluationMetricType,
    EvaluationReport,
    EvaluationResult,
    EvaluatorType,
)
from unified_kg_rag.evaluation.comparison import (
    MDE_POWER,
    adjust_for_multiplicity,
    minimum_detectable_difference,
    paired_comparison,
    paired_p_values,
    standard_error,
    variance_split,
)
from unified_kg_rag.evaluation.report import comparison_markdown, detection_lines

pytestmark = pytest.mark.unit

PRIMARY = "answer_match/answer_contains"


def _run(scores: dict[str, float], strategy: str):
    reports = [
        EvaluationReport(
            query_id=q,
            evaluator_type=EvaluatorType.ANSWER_MATCH,
            metrics=[
                EvaluationMetric(
                    metric_type=EvaluationMetricType.ANSWER_CONTAINS, value=v
                )
            ],
            evaluation_time=datetime(2026, 1, 1),
        )
        for q, v in scores.items()
    ]
    results = [
        EvaluationResult(
            query_id=q,
            question="?",
            generated_answer="a",
            ground_truth="g",
            search_strategy=strategy,
        )
        for q in scores
    ]
    return reports, results


def test_the_mde_is_the_power_analysis_formula() -> None:
    # (z(0.975) + z(0.8)) = 1.95996 + 0.84162 = 2.80158.
    assert minimum_detectable_difference(0.1, 0.05) == pytest.approx(0.280158, 1e-5)
    assert minimum_detectable_difference(None, 0.05) is None
    assert MDE_POWER == 0.8
    deltas = {f"q{i}": float(v) for i, v in enumerate([1, -1, 0, 1, 0, 1])}
    expected = np.std(list(deltas.values()), ddof=1) / math.sqrt(6)
    assert standard_error(deltas) == pytest.approx(expected)
    # Groups: the cluster-robust error of the mean over the groups' totals.
    groups = {"q0": "a", "q1": "a", "q2": "b", "q3": "b", "q4": "c", "q5": "c"}
    totals = np.array([0.0, 1.0, 1.0])
    mean = sum(deltas.values()) / 6
    residuals = totals - 2 * mean
    cr1 = math.sqrt(3 / 2 * float(residuals @ residuals)) / 6
    assert standard_error(deltas, groups) == pytest.approx(cr1)
    assert standard_error({"q0": 1.0}) is None


@pytest.mark.parametrize("score", [0.0, 1.0])
def test_a_run_whose_pairs_do_not_vary_says_so(score: float) -> None:
    # Regression: two questions that both tied read "this run detects
    # differences of about 0.000 or more (80% power)".
    local, mix = (
        _run(dict.fromkeys(("q0", "q1"), value), name)
        for value, name in ((0.0, "local"), (score, "mix"))
    )
    comparison = adjust_for_multiplicity(
        paired_comparison({"local": [local], "mix": [mix]}, resamples=200, seed=1)
    )
    delta = comparison["deltas_vs_baseline"]["mix"][PRIMARY]
    assert (delta["mde"], delta["adjusted_mde"]) == (None, None)
    line = (
        f"`mix` vs `local` on `{PRIMARY}`: the deltas do not vary, so this run "
        "cannot say what difference it would detect."
    )
    assert detection_lines(comparison) == [line]
    assert line in comparison_markdown(comparison)


def test_the_variance_split_reads_the_repeats() -> None:
    rng = np.random.default_rng(3)
    n, repeats = 400, 4
    question = rng.normal(0, 1.0, n)  # between questions
    noise = 2.0  # between repeats, per side
    base = [
        {f"q{i}": float(rng.normal(0, noise)) for i in range(n)} for _ in range(repeats)
    ]
    other = [
        {f"q{i}": float(question[i] + rng.normal(0, noise)) for i in range(n)}
        for _ in range(repeats)
    ]
    split = variance_split(base, other)
    assert split is not None
    # Repeat part of a mean delta: 2 * 4 / 4 = 2; questions 1: share 2/3.
    assert split["repeats"] == pytest.approx(2 / 3, abs=0.06)
    assert split["questions"] == pytest.approx(1 - split["repeats"])
    # One repeat a side: nothing to split.
    assert variance_split(base[:1], other[:1]) is None


def test_the_predicted_power_is_the_observed_one() -> None:
    # Calibration: a true difference of the MDE is detected (sign-flip
    # p < 0.05) in about 80% of runs.
    rng = np.random.default_rng(11)
    n, sd, runs = 100, 0.3, 240
    se = sd / math.sqrt(n)
    effect = minimum_detectable_difference(se, 0.05)
    samples = [
        {f"q{i}": float(v) for i, v in enumerate(rng.normal(effect, sd, n))}
        for _ in range(runs)
    ]
    p_values = paired_p_values(samples, {}, resamples=2000, seed=5)
    power = sum(p < 0.05 for p in p_values) / runs
    assert power == pytest.approx(0.8, abs=0.08)


def test_each_delta_says_what_the_run_could_detect() -> None:
    rng = np.random.default_rng(7)
    queries = [f"q{i}" for i in range(30)]
    base = [
        _run({q: float(rng.random() < 0.5) for q in queries}, "local") for _ in range(3)
    ]
    other = [
        _run({q: float(rng.random() < 0.6) for q in queries}, "mix") for _ in range(3)
    ]
    comparison = adjust_for_multiplicity(
        paired_comparison({"local": base, "mix": other}, resamples=500, seed=1)
    )
    delta = comparison["deltas_vs_baseline"]["mix"][PRIMARY]
    assert delta["mde"] == pytest.approx(
        minimum_detectable_difference(delta["standard_error"], 0.05)
    )
    assert delta["standard_error"] == pytest.approx(standard_error(delta["per_query"]))
    # One strategy: the primary family has one test, alpha / 1.
    assert delta["adjusted_mde"] == pytest.approx(delta["mde"])
    assert set(delta["variance"]) == {"questions", "repeats"}
    [line] = detection_lines(comparison)
    assert line.startswith(f"`mix` vs `local` on `{PRIMARY}`: this run detects")
    assert "twice the questions" in line
    assert line in comparison_markdown(comparison)
