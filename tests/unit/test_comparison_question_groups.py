# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Linked questions in a paired comparison: groups resampled, not queries.

``prepare-benchmark musique`` labels each row with its group of questions
that share a sub-question (``metadata.question_group``); their deltas are
not independent, so the comparison's intervals resample the groups and its
sign-flip test flips each group's sum. Deterministic (seeded), LLM-free,
synthetic data.
"""

from __future__ import annotations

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
from unified_kg_rag.evaluation.benchmarks import QUESTION_GROUP_KEY
from unified_kg_rag.evaluation.comparison import (
    adjust_for_multiplicity,
    bootstrap_ci,
    paired_comparison,
    paired_p_values,
    question_groups,
    sign_flip_p_value,
)

pytestmark = pytest.mark.unit

_METRIC = "answer_match/answer_contains"


def _run(scores: list[float], strategy: str, groups: list[str] | None):
    reports = [
        EvaluationReport(
            query_id=f"q{q:03d}",
            evaluator_type=EvaluatorType.ANSWER_MATCH,
            metrics=[
                EvaluationMetric(
                    metric_type=EvaluationMetricType.ANSWER_CONTAINS, value=score
                )
            ],
            evaluation_time=datetime(2026, 1, 1),
        )
        for q, score in enumerate(scores)
    ]
    results = [
        EvaluationResult(
            query_id=f"q{q:03d}",
            question="?",
            generated_answer="a",
            ground_truth="",
            search_strategy=strategy,
            metadata={QUESTION_GROUP_KEY: groups[q]} if groups else {},
        )
        for q in range(len(scores))
    ]
    return reports, results


# 10 groups of 5 linked questions; within a group every delta is the same.
_GROUPS = [f"g{q // 5}" for q in range(50)]
_GROUP_DELTAS = [1.0, 1.0, 0.0, 1.0, -1.0, 1.0, 0.0, 1.0, 1.0, 0.0]
_BASE = [0.0 if _GROUP_DELTAS[q // 5] >= 0 else 1.0 for q in range(50)]
_OTHER = [b + _GROUP_DELTAS[q // 5] for q, b in enumerate(_BASE)]


def _compare(groups: list[str] | None) -> dict:
    return paired_comparison(
        {
            "base": [_run(_BASE, "base", groups)],
            "other": [_run(_OTHER, "other", groups)],
        },
        resamples=2000,
    )


def test_no_group_of_two_resamples_the_queries() -> None:
    singletons = [f"g{q}" for q in range(50)]
    assert question_groups({"a": [_run(_BASE, "a", singletons)]}) == {}
    comparison = _compare(singletons)
    assert "question_groups" not in comparison["bootstrap"]
    assert comparison == _compare(None)


def test_linked_questions_resample_and_flip_as_groups() -> None:
    comparison = _compare(_GROUPS)
    delta = comparison["deltas_vs_baseline"]["other"][_METRIC]
    assert delta["groups"] == 10
    assert delta["mean_delta"] == pytest.approx(np.mean(_GROUP_DELTAS))
    # Groups of equal size with equal deltas inside: the groups' bootstrap
    # is the bootstrap of the 10 group deltas, and their sign flip the
    # sign flip of the group sums (5 x the group delta).
    assert (delta["ci_low"], delta["ci_high"]) == bootstrap_ci(
        _GROUP_DELTAS, resamples=2000, confidence=0.95, seed=0
    )
    assert delta["p_value"] == sign_flip_p_value(
        [5 * d for d in _GROUP_DELTAS], resamples=2000, seed=0
    )
    # Fifty independent queries would claim a narrower interval.
    flat = _compare(None)["deltas_vs_baseline"]["other"][_METRIC]
    assert flat["ci_high"] - flat["ci_low"] < delta["ci_high"] - delta["ci_low"]
    assert comparison["bootstrap"]["question_groups"]["q007"] == "g1"


def test_the_family_intervals_resample_the_groups_too() -> None:
    adjusted = adjust_for_multiplicity(_compare(_GROUPS))
    delta = adjusted["deltas_vs_baseline"]["other"][_METRIC]
    flat = adjust_for_multiplicity(_compare(None))["deltas_vs_baseline"]["other"][
        _METRIC
    ]
    assert (delta["adjusted_ci_low"], delta["adjusted_ci_high"]) != (
        flat["adjusted_ci_low"],
        flat["adjusted_ci_high"],
    )
    assert delta["adjusted_ci_high"] - delta["adjusted_ci_low"] > (
        flat["adjusted_ci_high"] - flat["adjusted_ci_low"]
    )


def test_the_group_sign_flip_holds_its_level_on_linked_nulls() -> None:
    # 20 groups of 5 questions answered alike: under no difference the
    # query-level test rejects far more often than 5%, the group one not.
    rng = np.random.default_rng(7)
    groups = {f"q{q}": f"g{q // 5}" for q in range(100)}
    flat = grouped = 0
    for _ in range(200):
        per_group = rng.normal(size=20)
        deltas = {q: float(per_group[int(g[1:])]) for q, g in groups.items()}
        (p_query,) = paired_p_values([deltas], {}, resamples=500, seed=0)
        (p_group,) = paired_p_values([deltas], groups, resamples=500, seed=0)
        flat += p_query < 0.05
        grouped += p_group < 0.05
    assert flat / 200 > 0.2
    assert grouped / 200 < 0.1
