# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Paired comparison of evaluation runs over the same queries.

``run-eval --search-strategy a,b,c --repeats N`` answers and scores one
dataset once per strategy and repeat. Comparing their pooled means would
mix two sources of noise — which queries a strategy happened to do well on,
and run-to-run variance of the answer model — so the comparison is paired:
every metric is averaged per query over the repeats, the first strategy is
the baseline, and each other strategy is scored by its per-query deltas
against it. The mean delta comes with a paired bootstrap confidence
interval (queries resampled with replacement, a fixed seed, percentile
interval; with rows that carry ``metadata.question_group``, questions linked
by a shared sub-question, the groups resampled instead, ``question_groups``)
and win/tie/loss counts; a CI that excludes 0 is a difference the
query sample supports. Deterministic and LLM-free.

A query whose answer generation failed has no reports, and dropping it
would let a strategy that crashes on the queries it would lose look as good
as one that answers them. So a failed answer scores 0 on every metric
another run scored that query on (``answer_length``, a diagnostic rather than
a score, and the lower-is-better assertion rates, on which 0 is the best
score, excepted) and that its own strategy scores on some query: a metric
the strategy never produces (``global`` reports no entities, so no
``retrieved_entity_coverage``) is not one it lost, and filling it would invent
a delta. A strategy that scored nothing at all is filled on every metric.
Each strategy reports its failed answers; ``warnings`` names the strategies
whose failure counts differ. Likewise each strategy reports its
guardrail-blocked answers (by blocked text), and different counts are warned
about too, as are runs whose exact match and token F1 read different answer
spans (``evaluation.answer_span``), and extracted spans that fell back to
the first line or that the span model gave as none
(``answer_span_fallbacks``).

With unanswerable items (``metadata.answerable: false``) the declines are
paired too: ``abstention/recall`` is per unanswerable query whether its
answer declined (a failed answer did not), a per-query mean like a metric;
``abstention/precision`` (declines on unanswerable queries over all
declines) is a ratio, so its delta's interval recomputes both precisions on
each resample of the queries (``_precision_delta``). Both are ``--fail-if``
measures.

Given each query's category, ``deltas_by_category`` repeats the deltas per
category. Its intervals are per category and uncorrected for the number of
categories and metrics compared: read them as exploratory. With a
closed-book arm, ``deltas_by_closed_book`` does the same for the questions
the answer model answers without retrieval (``known``) and those it does
not (``unknown``, ``closed_book_strata``), as exploratory: where retrieval
adds what the model does not know.

``auto`` is reported with the distribution of the strategies it routed to,
since its scores are a mix of theirs.

``baseline_comparison`` compares each strategy with a baseline of its own
(``run-eval --baseline-results``: ``baseline:<s>`` against ``s``), one
paired comparison per pair, merged into one result of the same shape;
``baselines`` names each compared strategy's baseline.

``cost`` (``cost_comparison``) puts the answers' model use next to the
scores: per strategy the calls, tokens and latency per query (mean, p50,
p95 over every answer, a failed one with what it spent before it failed)
and, against the baseline, their paired per-query deltas with the same
bootstrap interval; with ``models.prices`` a USD estimate. The comparison is a function of the saved results and reports
alone, so ``run-eval --from-results`` rebuilds it without a model call.

Each delta also says what the run could detect: ``mde``, the minimum
detectable difference at 80% power and the interval's two-sided level
(``(z(1 - alpha / 2) + z(0.8)) * standard_error``, the cluster standard
error with groups; ``adjusted_mde`` at the family's ``alpha / m``; ``None``
when the deltas do not vary), and, with repeats, ``variance``: the shares
of the per-query delta's variance between questions and between repeats, so
"not significant" reads with the size a difference needed and whether more
questions or more repeats would narrow it.
"""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from collections.abc import Collection, Mapping, Sequence
from statistics import NormalDist
from typing import Any

import numpy as np

from unified_kg_rag.adapters.evaluators.base import FAILED_METRICS_KEY
from unified_kg_rag.domain.models import (
    EvaluationMetricType,
    EvaluationReport,
    EvaluationResult,
    EvaluatorType,
    RerankStatus,
)
from unified_kg_rag.domain.pricing import (
    ModelPrice,
    unpriced_embedding_models,
    usage_cost_usd,
)
from unified_kg_rag.shared import get_logger

from .answer_match_evaluator import ANSWER_SPAN_KEY, SPAN_EMPTY_KEY, SPAN_FALLBACK_KEY
from .benchmarks import QUESTION_GROUP_KEY
from .iterative_statistics import iterative_statistics
from .structured_statistics import structured_statistics

logger = get_logger(__name__)

# One run: the reports and results of one strategy and repeat.
Run = tuple[list[EvaluationReport], list[EvaluationResult]]

# Not a score: a failed answer gets no value for it (an answer that failed
# reported no source, so it has no share of attributable ones either).
_DIAGNOSTICS = frozenset(
    {
        EvaluationMetricType.ANSWER_LENGTH.value,
        EvaluationMetricType.ATTRIBUTABLE_FRACTION.value,
    }
)


# Lower-is-better rates: a failed answer filled with 0 on them would score a
# crash as perfect, so it stays unpaired there instead.
_UNFILLED = _DIAGNOSTICS | {
    EvaluationMetricType.ASSERTION_CONTRADICTION_RATE.value,
    EvaluationMetricType.NEGATIVE_ASSERTION_VIOLATION_RATE.value,
}


def _strategy_failed_scores(
    runs: Mapping[str, Sequence[Run]], scored: Mapping[str, set[str]]
) -> dict[str, dict[str, set[str]]]:
    """Per strategy, the metrics a failed answer counts 0 on, per query.

    Those of ``scored`` the strategy itself scored at least once; all of
    them when it scored none (every answer failed).
    """
    failed: dict[str, dict[str, set[str]]] = {}
    for strategy, strategy_runs in runs.items():
        produced = set().union(*_scored_metrics({strategy: strategy_runs}).values())
        failed[strategy] = (
            {q: keys & produced for q, keys in scored.items()}
            if produced
            else dict(scored)
        )
    return failed


def _scored_metrics(runs: Mapping[str, Sequence[Run]]) -> dict[str, set[str]]:
    """Per query, the scores any run of any strategy reported for it."""
    scored: dict[str, set[str]] = defaultdict(set)
    for strategy_runs in runs.values():
        for reports, _ in strategy_runs:
            for report in reports:
                for metric in report.metrics:
                    if metric.metric_type.value not in _UNFILLED:
                        scored[report.query_id].add(
                            f"{report.evaluator_type.value}/{metric.name}"
                        )
    return scored


# The decline measures of a dataset with unanswerable items
# (``metadata.answerable: false``): per query, whether the answer declined.
ABSTENTION_RECALL = "abstention/recall"
ABSTENTION_PRECISION = "abstention/precision"


def _unanswerable(result: EvaluationResult) -> bool:
    return result.metadata.get("answerable") is False


def _declined(result: EvaluationResult) -> bool:
    return bool(result.abstained) and not result.error


def per_query_means(
    runs: Sequence[Run], failed_scores: Mapping[str, set[str]] | None = None
) -> dict[str, dict[str, float]]:
    """``{"evaluator/metric": {query_id: mean over the runs that scored it}}``.

    A query whose answer failed in a run counts 0 in that run for each metric
    ``failed_scores`` lists for it. An unanswerable query also has
    ``abstention/recall``: 1 when its answer declined, else 0 (a failed
    answer is no decline).
    """
    values: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for reports, results in runs:
        for report in reports:
            for metric in report.metrics:
                key = f"{report.evaluator_type.value}/{metric.name}"
                values[key][report.query_id].append(metric.value)
        for result in results:
            if result.error:
                for key in (failed_scores or {}).get(result.query_id, ()):
                    values[key][result.query_id].append(0.0)
            if _unanswerable(result):
                # Declined (1) or not (0); a failed answer is no decline.
                values[ABSTENTION_RECALL][result.query_id].append(
                    float(_declined(result))
                )
    return {
        key: {qid: float(np.mean(v)) for qid, v in by_query.items()}
        for key, by_query in sorted(values.items())
    }


# Resampled values drawn at once by ``bootstrap_ci`` before it draws them in
# chunks of rows (bounds its memory at the family-scaled resample counts).
_BOOTSTRAP_CHUNK_VALUES = 4_000_000
# Resampled means ``bootstrap_cis`` holds at once (8 bytes each). A family
# of m tests resamples about 400 m times each, so holding every test's
# means grows with m squared; past this the tests of one size are taken a
# group at a time, each group drawing the same indices from the seed again.
_BOOTSTRAP_HELD_MEANS = 25_000_000


def bootstrap_ci(
    deltas: Sequence[float], *, resamples: int, confidence: float, seed: int
) -> tuple[float, float]:
    """Percentile CI of the mean of ``deltas`` (queries resampled)."""
    return bootstrap_cis(
        [deltas], resamples=resamples, confidence=confidence, seed=seed
    )[0]


def bootstrap_cis(
    samples: Sequence[Sequence[float]],
    *,
    resamples: int,
    confidence: float,
    seed: int,
) -> list[tuple[float, float]]:
    """``bootstrap_ci`` of each of ``samples``, the same intervals faster:
    samples of one size draw the same resampled indices from the seed, so
    each chunk of them is drawn once for all of that size (drawing them is
    most of the cost), or once per group of them when holding all their
    resampled means would pass ``_BOOTSTRAP_HELD_MEANS``."""
    out: list[tuple[float, float] | None] = [None] * len(samples)
    by_size: dict[int, list[int]] = defaultdict(list)
    arrays = [np.asarray(sample, dtype=float) for sample in samples]
    for index, data in enumerate(arrays):
        if data.size == 1:
            out[index] = (float(data[0]), float(data[0]))
        else:
            by_size[data.size].append(index)
    tail = (1.0 - confidence) / 2 * 100
    group_size = max(1, _BOOTSTRAP_HELD_MEANS // max(1, resamples))
    for size, same_size in by_size.items():
        rows = max(1, _BOOTSTRAP_CHUNK_VALUES // size)
        for first in range(0, len(same_size), group_size):
            members = same_size[first : first + group_size]
            rng = np.random.default_rng(seed)
            means: dict[int, list[np.ndarray]] = {i: [] for i in members}
            for start in range(0, resamples, rows):
                drawn = rng.integers(0, size, size=(min(rows, resamples - start), size))
                for i in members:
                    means[i].append(arrays[i][drawn].mean(axis=1))
            for i in members:
                low, high = np.percentile(
                    np.concatenate(means.pop(i)), [tail, 100 - tail]
                )
                out[i] = (float(low), float(high))
    return [interval for interval in out if interval is not None]


def question_groups(runs: Mapping[str, Sequence[Run]]) -> dict[str, str]:
    """Per query, its group of linked questions (the results'
    ``metadata.question_group``, ``prepare-benchmark musique``: questions
    sharing a sub-question); empty when no group holds two of the queries,
    so the queries are resampled as independent."""
    groups: dict[str, str] = {}
    for strategy_runs in runs.values():
        for _, results in strategy_runs:
            for result in results:
                group = (result.metadata or {}).get(QUESTION_GROUP_KEY)
                if isinstance(group, str) and group:
                    groups.setdefault(result.query_id, group)
    return groups if any(n > 1 for n in Counter(groups.values()).values()) else {}


def _group_totals(
    per_query: Mapping[str, float], groups: Mapping[str, str]
) -> tuple[np.ndarray, np.ndarray]:
    """``per_query``'s sum and query count per group (a query no group
    names is a group of its own), in group order."""
    sums: dict[str, float] = defaultdict(float)
    sizes: Counter[str] = Counter()
    for query, value in per_query.items():
        group = groups.get(query, query)
        sums[group] += value
        sizes[group] += 1
    keys = sorted(sums)
    return (
        np.asarray([sums[k] for k in keys], dtype=float),
        np.asarray([sizes[k] for k in keys], dtype=float),
    )


def group_bootstrap_cis(
    samples: Sequence[tuple[np.ndarray, np.ndarray]],
    *,
    resamples: int,
    confidence: float,
    seed: int,
) -> list[tuple[float, float]]:
    """``bootstrap_cis`` with groups of queries resampled instead of
    queries (a cluster bootstrap): each sample is its groups' sums and
    query counts (``_group_totals``), and each resample's mean is the sum
    of the drawn groups' sums over their query count, so every query still
    weighs the same. Samples with as many groups draw the same indices."""
    out: list[tuple[float, float] | None] = [None] * len(samples)
    by_size: dict[int, list[int]] = defaultdict(list)
    for index, (sums, sizes) in enumerate(samples):
        if sums.size == 1:
            mean = float(sums[0] / sizes[0])
            out[index] = (mean, mean)
        else:
            by_size[sums.size].append(index)
    tail = (1.0 - confidence) / 2 * 100
    for size, members in by_size.items():
        rows = max(1, _BOOTSTRAP_CHUNK_VALUES // size)
        rng = np.random.default_rng(seed)
        means: dict[int, list[np.ndarray]] = {i: [] for i in members}
        for start in range(0, resamples, rows):
            drawn = rng.integers(0, size, size=(min(rows, resamples - start), size))
            for i in members:
                sums, sizes = samples[i]
                means[i].append(sums[drawn].sum(axis=1) / sizes[drawn].sum(axis=1))
        for i in members:
            low, high = np.percentile(np.concatenate(means.pop(i)), [tail, 100 - tail])
            out[i] = (float(low), float(high))
    return [interval for interval in out if interval is not None]


def paired_intervals(
    per_queries: Sequence[Mapping[str, float]],
    groups: Mapping[str, str],
    *,
    resamples: int,
    confidence: float,
    seed: int,
) -> list[tuple[float, float]]:
    """The percentile interval of the mean of each per-query sample: the
    queries resampled, or with ``groups`` (``question_groups``) the groups."""
    if not groups:
        return bootstrap_cis(
            [list(p.values()) for p in per_queries],
            resamples=resamples,
            confidence=confidence,
            seed=seed,
        )
    return group_bootstrap_cis(
        [_group_totals(p, groups) for p in per_queries],
        resamples=resamples,
        confidence=confidence,
        seed=seed,
    )


def paired_p_values(
    per_queries: Sequence[Mapping[str, float]],
    groups: Mapping[str, str],
    *,
    resamples: int,
    seed: int,
) -> list[float]:
    """The sign-flip p-value of each per-query sample (centred on its
    null): each query's sign flipped, or with ``groups`` each group's sum,
    as linked questions are not exchangeable one by one."""
    return sign_flip_p_values(
        [
            _group_totals(p, groups)[0].tolist() if groups else list(p.values())
            for p in per_queries
        ],
        resamples=resamples,
        seed=seed,
    )


# Resamples per test a family of m tests at level alpha needs: at least
# this many times m / alpha. The Monte Carlo sign-flip p-value is never below
# 1 / (1 + resamples), and Holm multiplies the smallest by m, so with 2,000
# resamples a family of 100 tests could not reject at 0.05 however large the
# difference; at 20 m / alpha the floor times m is alpha / 20. The family's
# Bonferroni interval reads the alpha / (2 m) tails, which then hold at least
# ten resampled means each instead of a fraction of one.
FAMILY_RESAMPLES_FACTOR = 20


def family_resamples(resamples: int, tests: int, alpha: float) -> int:
    """The resamples a family of ``tests`` tests at ``alpha`` reads its
    p-values and intervals from: ``resamples``, or
    ``FAMILY_RESAMPLES_FACTOR * tests / alpha`` when that is more."""
    if tests <= 0 or alpha <= 0:
        return resamples
    return max(resamples, math.ceil(FAMILY_RESAMPLES_FACTOR * tests / alpha))


# Rows of sign patterns drawn at a time by ``sign_flip_p_value`` (bounds its
# memory on large datasets).
_SIGN_FLIP_CHUNK = 256


def sign_flip_p_value(deltas: Sequence[float], *, resamples: int, seed: int) -> float:
    """Two-sided p-value of the mean of paired ``deltas`` under "no
    difference": a sign-flip randomization test.

    Under the null each query's delta is as likely negative as positive, so
    the observed sum of the non-zero deltas is compared with the sums under
    random signs: exactly over every sign pattern when there are at most
    ``log2(resamples)`` of them, else over ``resamples`` random patterns
    (``(1 + hits) / (1 + resamples)``, never 0). Ties (zero deltas) carry no
    sign. Unlike the percentile bootstrap it holds its level on few pairs
    (five wins of five: p = 0.0625, the exact sign test).
    """
    return sign_flip_p_values([deltas], resamples=resamples, seed=seed)[0]


def sign_flip_p_values(
    samples: Sequence[Sequence[float]], *, resamples: int, seed: int
) -> list[float]:
    """``sign_flip_p_value`` of each of ``samples``, the same p-values
    faster: samples with as many non-zero deltas draw the same sign
    patterns from the seed, so each chunk of them is drawn once for all of
    them (drawing them is most of the cost)."""
    out: list[float] = [1.0] * len(samples)
    by_size: dict[int, list[int]] = defaultdict(list)
    nonzeros: list[np.ndarray] = []
    observed: list[float] = []
    tolerances: list[float] = []
    for index, sample in enumerate(samples):
        data = np.asarray(sample, dtype=float)
        nonzero = data[data != 0]
        nonzeros.append(nonzero)
        observed.append(abs(float(nonzero.sum())))
        # Float sums of the same values in another order differ in the
        # last bits.
        tolerances.append(1e-9 * max(1.0, float(np.abs(nonzero).sum())))
        if nonzero.size == 0:
            continue
        if 2**nonzero.size <= resamples:
            patterns = (
                (np.arange(2**nonzero.size)[:, None] >> np.arange(nonzero.size)) & 1
            ) * 2.0 - 1.0
            sums = np.abs(patterns @ nonzero)
            out[index] = float(
                np.count_nonzero(sums >= observed[index] - tolerances[index])
                / sums.size
            )
        else:
            by_size[nonzero.size].append(index)
    for size, members in by_size.items():
        rng = np.random.default_rng(seed)
        hits = dict.fromkeys(members, 0)
        for start in range(0, resamples, _SIGN_FLIP_CHUNK):
            rows = min(_SIGN_FLIP_CHUNK, resamples - start)
            signs = rng.choice((-1.0, 1.0), size=(rows, size))
            for i in members:
                hits[i] += int(
                    np.count_nonzero(
                        np.abs(signs @ nonzeros[i]) >= observed[i] - tolerances[i]
                    )
                )
        for i in members:
            out[i] = (1 + hits[i]) / (1 + resamples)
    return out


def holm_adjusted(p_values: Sequence[float]) -> list[float]:
    """Holm's step-down adjusted p-values, in the order given: the i-th
    smallest is ``max over j <= i of (m - j + 1) * p_(j)``, capped at 1.
    Rejecting where the adjusted value is below alpha keeps the chance of
    any false rejection in the family at alpha or less."""
    m = len(p_values)
    adjusted = [0.0] * m
    running = 0.0
    for rank, index in enumerate(sorted(range(m), key=lambda i: p_values[i])):
        running = max(running, min(1.0, (m - rank) * p_values[index]))
        adjusted[index] = running
    return adjusted


# The power a minimum detectable difference (``mde``) is stated at: the
# conventional 80% of the power analysis literature (Cohen 1988).
MDE_POWER = 0.8


def standard_error(
    per_query: Mapping[str, float], groups: Mapping[str, str] | None = None
) -> float | None:
    """The standard error of ``per_query``'s mean: the sample standard
    deviation over the root of the queries, or with ``groups``
    (``question_groups``) the cluster-robust one over the groups' totals
    (CR1); ``None`` under two queries (or two groups)."""
    values = np.asarray(list(per_query.values()), dtype=float)
    n = len(values)
    if n < 2:
        return None
    if not groups:
        return float(np.std(values, ddof=1) / math.sqrt(n))
    sums, sizes = _group_totals(per_query, groups)
    clusters = len(sums)
    if clusters < 2:
        return None
    residuals = sums - sizes * float(values.mean())
    return float(
        math.sqrt(clusters / (clusters - 1) * float(residuals @ residuals)) / n
    )


def minimum_detectable_difference(
    standard_error: float | None, alpha: float, power: float = MDE_POWER
) -> float | None:
    """The smallest true difference a two-sided test at ``alpha`` detects
    with ``power`` given ``standard_error``: ``(z(1 - alpha/2) + z(power))
    * se``; ``None`` without a standard error, or with one of 0: pairs that
    all tied say nothing of what the run would detect."""
    if not standard_error:
        return None
    normal = NormalDist()
    return (normal.inv_cdf(1 - alpha / 2) + normal.inv_cdf(power)) * standard_error


def variance_split(
    base: Sequence[Mapping[str, float]], other: Sequence[Mapping[str, float]]
) -> dict[str, float] | None:
    """The shares of the variance of the per-query mean delta that lie
    between questions and between repeats, from each side's per-repeat
    per-query scores (``base``, ``other``: one mapping per repeat): the
    repeat variance is the mean over the queries of both sides' variance
    across their repeats, over the repeats; ``None`` without two repeats on
    each side or without spread."""
    paired = [
        q
        for q in set().union(*base, *other)
        if sum(q in r for r in base) >= 2 and sum(q in r for r in other) >= 2
    ]
    if len(paired) < 2:
        return None
    within, deltas, repeats = [], [], []
    for q in paired:
        a = [r[q] for r in base if q in r]
        b = [r[q] for r in other if q in r]
        within.append(float(np.var(a, ddof=1) / len(a) + np.var(b, ddof=1) / len(b)))
        deltas.append(float(np.mean(b) - np.mean(a)))
        repeats.append(min(len(a), len(b)))
    total = float(np.var(deltas, ddof=1))
    if total <= 0:
        return None
    share = min(1.0, float(np.mean(within)) / total)
    return {"questions": 1.0 - share, "repeats": share}


def _delta_stats(
    base: Mapping[str, float],
    other: Mapping[str, float],
    *,
    resamples: int,
    confidence: float,
    seed: int,
    groups: Mapping[str, str] | None = None,
) -> dict[str, Any] | None:
    """Paired delta of ``other`` against ``base`` over the queries both
    scored; ``None`` when they share none. With ``groups``
    (``question_groups``) the interval and the p-value resample and flip
    the groups of linked questions, ``groups`` counting them."""
    paired = sorted(set(base) & set(other))
    if not paired:
        return None
    diff = [other[q] - base[q] for q in paired]
    by_query = dict(zip(paired, diff, strict=True))
    grouped = groups or {}
    ((low, high),) = paired_intervals(
        [by_query], grouped, resamples=resamples, confidence=confidence, seed=seed
    )
    (p_value,) = paired_p_values([by_query], grouped, resamples=resamples, seed=seed)
    extra = {"groups": len({grouped.get(q, q) for q in paired})} if grouped else {}
    se = standard_error(by_query, grouped)
    return {
        "pairs": len(paired),
        # Scored by one side only: a metric skipped there (no expectation,
        # no source of that type, a metric the strategy never produces).
        "unpaired": len(set(base) ^ set(other)),
        "mean_delta": float(np.mean(diff)),
        "ci_low": low,
        "ci_high": high,
        # Unadjusted; adjust_for_multiplicity adds the family's Holm value.
        "p_value": p_value,
        **extra,
        "standard_error": se,
        # What this run detects with 80% power at the interval's level.
        "mde": minimum_detectable_difference(se, 1.0 - confidence),
        "wins": sum(d > 0 for d in diff),
        "ties": sum(d == 0 for d in diff),
        "losses": sum(d < 0 for d in diff),
        "per_query": by_query,
    }


def _decline_shares(
    strategy_runs: Sequence[Run],
) -> tuple[dict[str, float], set[str]]:
    """Per query, the share of the runs whose answer declined (a failed one
    did not), and the unanswerable queries."""
    declined: dict[str, list[float]] = defaultdict(list)
    unanswerable: set[str] = set()
    for _, results in strategy_runs:
        for result in results:
            declined[result.query_id].append(float(_declined(result)))
            if _unanswerable(result):
                unanswerable.add(result.query_id)
    return {q: float(np.mean(v)) for q, v in declined.items()}, unanswerable


def _precision(shares: Mapping[str, float], unanswerable: set[str]) -> float | None:
    """Declines on unanswerable queries over all declines (``None``: none)."""
    total = sum(shares.values())
    if not total:
        return None
    return sum(v for q, v in shares.items() if q in unanswerable) / total


def _precision_delta(
    base: tuple[dict[str, float], set[str]],
    other: tuple[dict[str, float], set[str]],
    *,
    resamples: int,
    confidence: float,
    seed: int,
    groups: Mapping[str, str] | None = None,
) -> dict[str, Any] | None:
    """Paired delta of the decline precision over the queries both answered.

    Precision is a ratio over the declines, not a mean over queries, so the
    interval resamples the queries, or their ``groups``, and recomputes both
    sides' precision on each resample; a resample where one side declined
    nothing is left out. ``pairs`` counts the queries either side declined:
    the ones the ratio rests on. ``None`` when either side declined none.
    """
    paired = sorted(set(base[0]) & set(other[0]))
    unanswerable = base[1] | other[1]
    one = np.asarray([base[0][q] for q in paired], dtype=float)
    two = np.asarray([other[0][q] for q in paired], dtype=float)
    hit = np.asarray([q in unanswerable for q in paired], dtype=float)
    if not paired or not one.sum() or not two.sum():
        return None
    point = float((two * hit).sum() / two.sum() - (one * hit).sum() / one.sum())
    rng = np.random.default_rng(seed)
    names, member = np.unique(
        [(groups or {}).get(q, q) for q in paired], return_inverse=True
    )
    index = rng.integers(0, names.size, size=(resamples, names.size))
    one_total, two_total, one_hit, two_hit = (
        np.bincount(member, weights=declines)[index].sum(axis=1)
        for declines in (one, two, one * hit, two * hit)
    )
    valid = (one_total > 0) & (two_total > 0)
    diffs = two_hit[valid] / two_total[valid] - one_hit[valid] / one_total[valid]
    tail = (1.0 - confidence) / 2 * 100
    low, high = np.percentile(diffs, [tail, 100 - tail]) if diffs.size else (point,) * 2
    return {
        "pairs": int(((one > 0) | (two > 0)).sum()),
        "unpaired": len(set(base[0]) ^ set(other[0])),
        "mean_delta": point,
        "ci_low": float(low),
        "ci_high": float(high),
    }


def paired_comparison(
    runs: Mapping[str, Sequence[Run]],
    *,
    resamples: int,
    confidence: float = 0.95,
    seed: int = 0,
    categories: Mapping[str, str] | None = None,
    prices: Mapping[str, ModelPrice] | None = None,
    unmetered_usage: Collection[str] = (),
    closed_book: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Compare strategies run over the same queries (the first is the baseline).

    ``runs`` maps each strategy, in the order given, to its repeats;
    ``categories`` (query id to category) adds ``deltas_by_category``, and
    ``closed_book`` (query id to ``known``/``unknown``,
    ``closed_book_strata``) ``deltas_by_closed_book``;
    ``prices`` (model id to price) adds a USD estimate to ``cost``, with no
    USD delta between a strategy of ``unmetered_usage`` (whose usage
    records count less than ``USAGE_SCHEMA`` does: no rerank request as
    billed, no embedding request) and one whose records count them.
    """
    comparison = _paired_comparison(
        runs,
        resamples=resamples,
        confidence=confidence,
        seed=seed,
        categories=categories,
        prices=prices,
        unmetered_usage=unmetered_usage,
        closed_book=closed_book,
        groups=question_groups(runs),
    )
    for warning in comparison["warnings"]:
        logger.warning("%s", warning)
    return comparison


def baseline_comparison(
    baselines: Mapping[str, Sequence[Run]],
    runs: Mapping[str, Sequence[Run]],
    pairs: Mapping[str, str],
    *,
    resamples: int,
    confidence: float = 0.95,
    seed: int = 0,
    categories: Mapping[str, str] | None = None,
    prices: Mapping[str, ModelPrice] | None = None,
    unmetered_usage: Collection[str] = (),
    closed_book: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Compare each strategy of ``runs`` with its own baseline.

    ``pairs`` maps each strategy to the label of its baseline in
    ``baselines``. Each pair is one ``paired_comparison``; the result has
    its shape, with every pair's baseline and strategy in ``strategies``,
    each strategy's deltas against its baseline, and ``baselines``
    (strategy to baseline label). ``baseline`` is the first pair's.
    """
    groups = question_groups({**baselines, **runs})
    parts = {
        strategy: _paired_comparison(
            {pairs[strategy]: baselines[pairs[strategy]], strategy: strategy_runs},
            resamples=resamples,
            confidence=confidence,
            seed=seed,
            categories=categories,
            prices=prices,
            unmetered_usage=unmetered_usage,
            closed_book=closed_book,
            groups=groups,
        )
        for strategy, strategy_runs in runs.items()
    }
    first = next(iter(parts.values()))
    summary: dict[str, Any] = {}
    cost_strategies: dict[str, Any] = {}
    for strategy, part in parts.items():
        for name in (pairs[strategy], strategy):
            summary.setdefault(name, part["strategies"][name])
            cost_strategies.setdefault(name, part["cost"]["strategies"][name])
    comparison: dict[str, Any] = {
        "baseline": first["baseline"],
        "baselines": dict(pairs),
        "strategies": summary,
        "deltas_vs_baseline": {
            s: part["deltas_vs_baseline"][s] for s, part in parts.items()
        },
        "cost": {
            "strategies": cost_strategies,
            "deltas_vs_baseline": {
                s: part["cost"]["deltas_vs_baseline"][s] for s, part in parts.items()
            },
            "prices": first["cost"]["prices"],
        },
        "warnings": list(
            dict.fromkeys(w for part in parts.values() for w in part["warnings"])
        ),
        "bootstrap": first["bootstrap"],
    }
    for name, given in (
        ("deltas_by_category", categories),
        ("deltas_by_closed_book", closed_book),
    ):
        if given:
            comparison[name] = {s: part[name][s] for s, part in parts.items()}
    for warning in comparison["warnings"]:
        logger.warning("%s", warning)
    return comparison


def _paired_comparison(
    runs: Mapping[str, Sequence[Run]],
    *,
    resamples: int,
    confidence: float,
    seed: int,
    categories: Mapping[str, str] | None,
    prices: Mapping[str, ModelPrice] | None,
    unmetered_usage: Collection[str] = (),
    closed_book: Mapping[str, str] | None = None,
    groups: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """``paired_comparison`` without logging its warnings; ``groups``
    (``question_groups``) resampled for the intervals and p-values."""
    strategies = list(runs)
    baseline = strategies[0]
    failed_scores = _strategy_failed_scores(runs, _scored_metrics(runs))
    means = {s: per_query_means(runs[s], failed_scores[s]) for s in strategies}
    declines = {s: _decline_shares(runs[s]) for s in strategies}
    summary: dict[str, Any] = {}
    for strategy in strategies:
        run_means = [
            per_query_means([run], failed_scores[strategy]) for run in runs[strategy]
        ]
        metrics: dict[str, Any] = {}
        for key, by_query in means[strategy].items():
            per_repeat = [
                float(np.mean(list(m[key].values()))) for m in run_means if key in m
            ]
            metrics[key] = {
                "mean": float(np.mean(list(by_query.values()))),
                "queries": len(by_query),
                # Spread of the run means: the answer model's run-to-run noise.
                "repeat_stdev": (
                    float(np.std(per_repeat, ddof=1)) if len(per_repeat) > 1 else None
                ),
            }
        routed = Counter(
            result.search_strategy
            for _, results in runs[strategy]
            for result in results
            if result.search_strategy
        )
        failed = sorted(
            {
                result.query_id
                for _, results in runs[strategy]
                for result in results
                if result.error
            }
        )
        summary[strategy] = {
            "repeats": len(runs[strategy]),
            "routed_strategies": dict(sorted(routed.items())),
            # Answers whose generation failed (over every repeat), each
            # scored 0, and the queries they belong to.
            "failed_answers": sum(
                result.error for _, results in runs[strategy] for result in results
            ),
            "failed_queries": failed,
            # The structured strategy's run records (over every repeat).
            "structured_statistics": structured_statistics(
                result for _, results in runs[strategy] for result in results
            ),
            # The iterative strategy's run records (over every repeat).
            "iterative_statistics": iterative_statistics(
                result for _, results in runs[strategy] for result in results
            ),
            # What reranking did (over every repeat): a failed rerank kept
            # the fused order, so its answer read unreranked evidence.
            "rerank_status_counts": dict(
                sorted(
                    Counter(
                        result.rerank_status.value
                        for _, results in runs[strategy]
                        for result in results
                        if result.rerank_status
                    ).items()
                )
            ),
            # Answers whose retrieval absorbed a step failure (over every
            # repeat), and the answers.
            "degraded_answers": sum(
                bool(result.degraded_error)
                for _, results in runs[strategy]
                for result in results
            ),
            "answers": sum(len(results) for _, results in runs[strategy]),
            # Answers the guardrail blocked (over every repeat), by blocked text.
            "guardrail_blocked_counts": dict(
                sorted(
                    Counter(
                        result.guardrail_blocked
                        for _, results in runs[strategy]
                        for result in results
                        if result.guardrail_blocked
                    ).items()
                )
            ),
            "metrics": metrics,
            # Scores an evaluator tried and could not compute (a judge call
            # that failed or returned NaN), over every repeat: such a query
            # is unpaired for that metric, not scored.
            "failed_metrics": _failed_metric_counts(runs[strategy]),
        }
        if declines[strategy][1]:
            per_repeat_precision = [
                p
                for p in (_precision(*_decline_shares([run])) for run in runs[strategy])
                if p is not None
            ]
            precision = _precision(*declines[strategy])
            if precision is not None:
                metrics[ABSTENTION_PRECISION] = {
                    "mean": precision,
                    # The queries the ratio rests on: those declined.
                    "queries": sum(v > 0 for v in declines[strategy][0].values()),
                    "repeat_stdev": (
                        float(np.std(per_repeat_precision, ddof=1))
                        if len(per_repeat_precision) > 1
                        else None
                    ),
                }
        fallbacks = _span_fallbacks(runs[strategy])
        if fallbacks is not None:
            # Extracted spans that fell back to the answer's first line, and
            # those the span model gave as none.
            summary[strategy]["answer_span_fallbacks"] = fallbacks

    stats: dict[str, Any] = {
        "resamples": resamples,
        "confidence": confidence,
        "seed": seed,
    }
    deltas: dict[str, Any] = {}
    repeat_means = {
        s: [per_query_means([run], failed_scores[s]) for run in runs[s]]
        for s in strategies
    }
    for strategy in strategies[1:]:
        by_metric: dict[str, Any] = {}
        for key, base in means[baseline].items():
            delta = _delta_stats(
                base, means[strategy].get(key, {}), **stats, groups=groups
            )
            if delta is not None:
                split = variance_split(
                    [m.get(key, {}) for m in repeat_means[baseline]],
                    [m.get(key, {}) for m in repeat_means[strategy]],
                )
                if split is not None:
                    delta["variance"] = split
                by_metric[key] = delta
        if declines[baseline][1] or declines[strategy][1]:
            precision_delta = _precision_delta(
                declines[baseline], declines[strategy], groups=groups, **stats
            )
            if precision_delta is not None:
                by_metric[ABSTENTION_PRECISION] = precision_delta
        deltas[strategy] = by_metric
    cost = cost_comparison(
        runs, prices=prices, unmetered_usage=unmetered_usage, groups=groups, **stats
    )
    warnings = [
        *_failure_warnings(summary),
        *_degraded_warnings(summary),
        *_span_warnings(runs),
        *_span_fallback_warnings(summary),
        *cost.pop("warnings"),
    ]
    comparison: dict[str, Any] = {
        "baseline": baseline,
        "baselines": dict.fromkeys(strategies[1:], baseline),
        "strategies": summary,
        "deltas_vs_baseline": deltas,
        "cost": cost,
        "warnings": warnings,
        # With groups of linked questions, the groups resampled
        # (adjust_for_multiplicity reads them here).
        "bootstrap": {
            **stats,
            **({"question_groups": dict(sorted(groups.items()))} if groups else {}),
        },
    }
    if categories:
        comparison["deltas_by_category"] = _category_deltas(
            means, baseline, categories, stats, groups
        )
    if closed_book:
        comparison["deltas_by_closed_book"] = _category_deltas(
            means, baseline, closed_book, stats, groups
        )
    return comparison


# A query whose closed-book score (on the comparison's primary metric),
# averaged over the arm's repeats, is at least this is one the answer model
# knows: on a 0/1 metric (exact match, answer_contains) a right answer in at
# least half the repeats; on a graded one (token F1) a mean of at least 0.5.
CLOSED_BOOK_KNOWN_SHARE = 0.5


def closed_book_strata(runs: Sequence[Run], metric: str) -> dict[str, str]:
    """Per query the closed-book arm scored on ``metric`` or failed to
    answer, ``known`` when its mean over the arm's repeats (a failed answer
    counting 0, as in the comparison) is at least
    ``CLOSED_BOOK_KNOWN_SHARE``, else ``unknown``: the answer model's prior
    knowledge of the question, for ``deltas_by_closed_book``. Empty when the
    arm neither scored nor failed a query."""
    failed = {
        result.query_id: {metric}
        for _, results in runs
        for result in results
        if result.error
    }
    means = per_query_means(runs, failed).get(metric) or {}
    return {
        q: "known" if v >= CLOSED_BOOK_KNOWN_SHARE else "unknown"
        for q, v in sorted(means.items())
    }


def _category_deltas(
    means: Mapping[str, dict[str, dict[str, float]]],
    baseline: str,
    categories: Mapping[str, str],
    stats: Mapping[str, Any],
    groups: Mapping[str, str] | None = None,
) -> dict[str, dict[str, dict[str, Any]]]:
    """``{strategy: {category: {metric: delta}}}`` over each category's queries."""
    by_category: dict[str, dict[str, dict[str, Any]]] = {}
    for strategy, strategy_means in list(means.items())[1:]:
        per_category: dict[str, dict[str, Any]] = {}
        for category in sorted(set(categories.values())):
            in_category = {q for q, c in categories.items() if c == category}
            by_metric: dict[str, Any] = {}
            for key, base in means[baseline].items():
                delta = _delta_stats(
                    {q: v for q, v in base.items() if q in in_category},
                    {
                        q: v
                        for q, v in strategy_means.get(key, {}).items()
                        if q in in_category
                    },
                    **stats,
                    groups=groups,
                )
                if delta is not None:
                    by_metric[key] = delta
            if by_metric:
                per_category[category] = by_metric
        by_category[strategy] = per_category
    return by_category


def _span_warnings(runs: Mapping[str, Sequence[Run]]) -> list[str]:
    """A warning when the runs' exact match and token F1 read different
    answer spans (the ``answer_span`` their answer_match reports record)."""
    spans: dict[str, set[str]] = defaultdict(set)
    for strategy, strategy_runs in runs.items():
        for reports, _ in strategy_runs:
            for report in reports:
                span = report.metadata.get(ANSWER_SPAN_KEY)
                if span and report.evaluator_type is EvaluatorType.ANSWER_MATCH:
                    spans[str(span)].add(strategy)
    if len(spans) < 2:
        return []
    listed = "; ".join(
        f"{span}: {', '.join(sorted(s))}" for span, s in sorted(spans.items())
    )
    return [
        f"The runs scored exact_match and token_f1 on different answer spans "
        f"({listed}); those deltas compare the spans, not the strategies."
    ]


def _span_fallbacks(strategy_runs: Sequence[Run]) -> dict[str, int] | None:
    """The answer_match reports scored on an extracted span, those of them
    that fell back to the first line and those whose span the span model
    gave as none (``empty``: exact match and token F1 0); ``None`` without
    extracted spans."""
    scored = [
        report
        for reports, _ in strategy_runs
        for report in reports
        if report.evaluator_type is EvaluatorType.ANSWER_MATCH
        and report.metrics
        and report.metadata.get(ANSWER_SPAN_KEY) == "extracted"
    ]
    if not scored:
        return None
    return {
        "scored": len(scored),
        "fallbacks": sum(SPAN_FALLBACK_KEY in r.metadata for r in scored),
        "empty": sum(SPAN_EMPTY_KEY in r.metadata for r in scored),
    }


def _span_fallback_warnings(summary: Mapping[str, Any]) -> list[str]:
    """Warnings on extracted spans that fell back to the first line or that
    the span model gave as none: per strategy that had any, and when the
    strategies' rates differ beyond chance (the lowest against the highest,
    Fisher's exact p below ``RATE_DIFFERENCE_ALPHA``, as for degraded
    answers): 8/140 against 9/140 is one rate, which the per-strategy
    warnings already name."""
    rates = {
        s: stats["answer_span_fallbacks"]
        for s, stats in summary.items()
        if "answer_span_fallbacks" in stats
    }
    warnings = [
        f"{s}: {f['fallbacks']}/{f['scored']} extracted answer spans fell back "
        "to the answer's first line (the span model failed or gave no span "
        "found in the answer), so exact_match and token_f1 read the first "
        "line there."
        for s, f in rates.items()
        if f["fallbacks"]
    ]
    warnings += [
        f"{s}: {f['empty']}/{f['scored']} extracted answer spans were empty "
        "(the span model found no answer in the answer), so exact_match and "
        "token_f1 scored 0 there whatever the answer says."
        for s, f in rates.items()
        if f.get("empty")
    ]
    for key, what in (("fallbacks", "fallback"), ("empty", "empty-span")):
        compared = _rates_compared(
            {s: (f.get(key, 0), f["scored"]) for s, f in rates.items()}
        )
        if compared is not None and compared[1] < RATE_DIFFERENCE_ALPHA:
            listed, p = compared
            warnings.append(
                f"The strategies' extracted-span {what} rates differ beyond "
                f"chance ({listed}; lowest against highest, Fisher's exact "
                f"{_p_text(p)}): their exact_match and token_f1 deltas compare "
                f"the {what} spans as well as the strategies."
            )
    return warnings


def _rates_compared(rates: Mapping[str, tuple[int, int]]) -> tuple[str, float] | None:
    """When the runs' rates (``{run: (count, total)}``) are not all one and
    not all 0: each listed ("local 2/40 (5%)") and the two-sided Fisher's
    exact p of the lowest against the highest; else ``None``."""
    shares = {s: f / n for s, (f, n) in rates.items()}
    if not any(shares.values()) or len(set(shares.values())) < 2:
        return None
    listed = ", ".join(
        f"{s} {rates[s][0]}/{rates[s][1]} ({share:.0%})" for s, share in shares.items()
    )
    lowest = rates[min(shares, key=shares.__getitem__)]
    highest = rates[max(shares, key=shares.__getitem__)]
    return listed, fisher_exact_p_value(*lowest, *highest)


def _p_text(p: float) -> str:
    return "p < 0.001" if p < 0.001 else f"p = {p:.3f}"


def _failed_metric_counts(strategy_runs: Sequence[Run]) -> dict[str, int]:
    """``{"evaluator/metric": reports that list it as failed}`` over the runs."""
    counts: Counter[str] = Counter()
    for reports, _ in strategy_runs:
        for report in reports:
            for metric in report.metadata.get(FAILED_METRICS_KEY) or {}:
                counts[f"{report.evaluator_type.value}/{metric}"] += 1
    return dict(sorted(counts.items()))


def failed_metric_counts_differ(
    summary: Mapping[str, Any], strategies: Sequence[str], key: str
) -> dict[str, int]:
    """Per strategy, the failed scores of metric ``key``, when they differ
    between ``strategies``; else empty."""
    failed = {
        s: int(((summary.get(s) or {}).get("failed_metrics") or {}).get(key, 0))
        for s in dict.fromkeys(strategies)
    }
    return failed if len(set(failed.values())) > 1 else {}


# Two runs' failure rates differ beyond chance below this Fisher's exact p.
RATE_DIFFERENCE_ALPHA = 0.05


def fisher_exact_p_value(
    failed_a: int, total_a: int, failed_b: int, total_b: int
) -> float:
    """Two-sided Fisher's exact p-value that ``failed_a / total_a`` and
    ``failed_b / total_b`` are one rate: the hypergeometric probability of
    every split of the failures no more likely than the observed one (as
    ``scipy.stats.fisher_exact`` sums it)."""
    failures, total = failed_a + failed_b, total_a + total_b

    def log_pmf(x: int) -> float:
        return (
            _log_comb(failures, x)
            + _log_comb(total - failures, total_a - x)
            - _log_comb(total, total_a)
        )

    observed = log_pmf(failed_a)
    low, high = max(0, failures - total_b), min(failures, total_a)
    # The relative tolerance scipy uses, so ties count.
    p = sum(
        math.exp(lp)
        for lp in (log_pmf(x) for x in range(low, high + 1))
        if lp <= observed + 1e-7
    )
    return min(1.0, p)


def _log_comb(n: int, k: int) -> float:
    return math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1)


def _degraded_warnings(summary: Mapping[str, Any]) -> list[str]:
    """Warnings on answers that went out degraded: per run, the queries
    whose rerank call failed (the fused order kept) and the answers whose
    retrieval absorbed a step failure, with their rates; and when those
    rates differ between the compared runs, a louder one if the lowest and
    highest differ beyond chance (Fisher's exact p below
    ``RATE_DIFFERENCE_ALPHA``), whose deltas then measure the failures too,
    else a note."""
    reranks: dict[str, tuple[int, int]] = {}
    degraded: dict[str, tuple[int, int]] = {}
    for s, stats in summary.items():
        counts = stats.get("rerank_status_counts") or {}
        failed = int(counts.get(RerankStatus.FAILED.value, 0))
        attempted = failed + int(counts.get(RerankStatus.APPLIED.value, 0))
        if attempted:
            reranks[s] = (failed, attempted)
        if stats.get("answers"):
            degraded[s] = (int(stats.get("degraded_answers") or 0), stats["answers"])
    warnings = [
        f"{s}: reranking failed on {f}/{n} queries ({f / n:.0%}); their answers "
        "read the fused order, unreranked (rerank_status_counts.failed)."
        for s, (f, n) in reranks.items()
        if f
    ] + [
        f"{s}: {d}/{n} answers ({d / n:.0%}) were degraded by a retrieval step "
        "failure the strategy absorbed (degraded_error)."
        for s, (d, n) in degraded.items()
        if d
    ]
    for what, rates in (
        ("rerank failure", reranks),
        ("degraded-answer", degraded),
    ):
        compared = _rates_compared(rates)
        if compared is not None:
            listed, p = compared
            test = _p_text(p)
            if p < RATE_DIFFERENCE_ALPHA:
                warnings.append(
                    f"NOT COMPARABLE AS IS: the compared runs' {what} rates "
                    f"differ ({listed}; lowest against highest, Fisher's "
                    f"exact {test}), so their deltas measure those failures "
                    "as well as the strategies or arms. Re-run the affected "
                    "runs (fewer concurrent runs, a larger retry budget), or "
                    "bound them with --max-failure-rate."
                )
            else:
                warnings.append(
                    f"The compared runs' {what} rates differ within chance "
                    f"({listed}; lowest against highest, Fisher's exact "
                    f"{test}); their deltas may still carry some of those "
                    "failures."
                )
    return warnings


def _failure_warnings(summary: Mapping[str, Any]) -> list[str]:
    """Warnings when the strategies failed, or had blocked, different numbers
    of answers, or failed to score a metric different numbers of times."""
    warnings = []
    failed = {s: stats["failed_answers"] for s, stats in summary.items()}
    if len(set(failed.values())) > 1:
        counts = ", ".join(f"{s} {n}" for s, n in failed.items())
        warnings.append(
            f"Strategies failed different numbers of answers ({counts}); each "
            "failed answer scores 0, so the comparison reflects those failures."
        )
    keys = sorted({k for stats in summary.values() for k in stats["failed_metrics"]})
    for key in keys:
        if differ := failed_metric_counts_differ(summary, list(summary), key):
            counts = ", ".join(f"{s} {n}" for s, n in differ.items())
            warnings.append(
                f"{key} could not be scored on different numbers of answers "
                f"({counts}); those queries are left out of its delta "
                "(unpaired), so a judge that fails where a strategy would "
                "lose hides the loss."
            )
    blocked = {s: stats["guardrail_blocked_counts"] for s, stats in summary.items()}
    if len({tuple(c.items()) for c in blocked.values()}) > 1:
        counts = ", ".join(f"{s} {sum(c.values())}" for s, c in blocked.items())
        warnings.append(
            f"The guardrail blocked different numbers of answers ({counts}); "
            "the answer metrics score a blocked answer on its blocked "
            "message, and an answer blocked on output has no retrieval or "
            "context score (unpaired), so the comparison reflects those "
            "blocks."
        )
    return warnings


# The per-answer cost measures, keyed as in cost.deltas_vs_baseline (and
# run-eval --fail-if): the usage counters and the answer latency.
_USAGE_MEASURES: dict[str, str] = {
    "usage/llm_calls": "llm_calls",
    "usage/input_tokens": "input_tokens",
    "usage/output_tokens": "output_tokens",
    "usage/total_tokens": "total_tokens",
}
LATENCY_MEASURE = "latency/response_time_seconds"
USD_MEASURE = "usage/cost_usd"
# What a run's usage records count (the run manifest's ``usage_schema``):
# 1, the model calls and tokens (a run saved before it was recorded); 2, the
# rerank requests too (``rerank_calls``, ``rerank_search_units``), which a
# USD estimate prices; 3, the search units counted as Bedrock bills them
# (a document over a chunk's token limit counts as several), where 2 counted
# one per 100 documents and undercounted long ones; 4, the embedding
# requests and their input tokens (embedding_calls, embedding_input_tokens),
# which a USD estimate prices when the embedding model has a price.
USAGE_SCHEMA = 4


def _distribution(values: Sequence[float]) -> dict[str, float] | None:
    if not values:
        return None
    data = np.asarray(values, dtype=float)
    return {
        "mean": float(data.mean()),
        "p50": float(np.percentile(data, 50)),
        "p95": float(np.percentile(data, 95)),
    }


def stage_latency(results: Sequence[EvaluationResult]) -> dict[str, dict[str, float]]:
    """Per span name, the distribution of the seconds an answer spent in
    it (``EvaluationResult.stage_seconds``), over the answers that opened
    one: ``answers``, ``mean``, ``p50``, ``p95``. Failed answers count, with
    what they spent; empty when no answer was traced."""
    seconds: dict[str, list[float]] = defaultdict(list)
    for result in results:
        for name, value in (result.stage_seconds or {}).items():
            seconds[name].append(value)
    return {
        name: {"answers": float(len(values)), **(_distribution(values) or {})}
        for name, values in sorted(seconds.items())
    }


def _answer_measures(
    result: EvaluationResult, prices: Mapping[str, ModelPrice] | None
) -> tuple[dict[str, float], set[str]]:
    """One answer's cost measures (those it has) and its unpriced models."""
    measures: dict[str, float] = {}
    unpriced: set[str] = set()
    if result.usage is not None:
        for key, name in _USAGE_MEASURES.items():
            measures[key] = float(getattr(result.usage, name))
        if prices:
            usd, unpriced = usage_cost_usd(result.usage, prices)
            if usd is not None:
                measures[USD_MEASURE] = usd
    if result.response_time is not None:
        measures[LATENCY_MEASURE] = float(result.response_time)
    return measures, unpriced


# A difference in cache hits per answer above this is warned about.
_CACHE_HIT_TOLERANCE = 0.05


def cost_comparison(
    runs: Mapping[str, Sequence[Run]],
    *,
    prices: Mapping[str, ModelPrice] | None = None,
    unmetered_usage: Collection[str] = (),
    resamples: int,
    confidence: float = 0.95,
    seed: int = 0,
    groups: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """The comparison's ``cost`` block: per strategy, the answers' model calls,
    tokens, latency (and USD, with ``prices``) per query as mean / p50 / p95
    over every answer of every repeat, and against the first strategy the
    paired per-query deltas (each query's mean over its repeats) with a
    bootstrap interval, as for the metrics. Also ``warnings`` (popped by
    ``paired_comparison``): strategies without usage records next to some
    with them or with some answers unmeasured, failed answers in the
    measures, repeat counts or cache hits per answer that differ from the
    baseline's, unpriced models, and strategies whose usage records do not
    meter what ``USAGE_SCHEMA`` does (``unmetered_usage``: rerank requests
    as billed, embedding requests) next to some that do: the USD delta
    between two such is left out, since one side's estimate prices less.
    Per strategy also the embedding requests and tokens per query
    (described, not tested), and a warning naming the embedding models
    without an embedding price (their requests are left out of the USD).

    A failed answer counts with the usage and time it spent before it failed
    (``failed_answers``; ``EvaluationManager`` records both per answer). An
    answer without a usage record or a latency (results saved before usage
    accounting, or before failed answers kept theirs) has none of those
    measures: ``answers_without_usage`` / ``answers_without_latency``, and a
    ``--fail-if`` on such a measure fails (``gates``).
    """
    stats: dict[str, Any] = {
        "resamples": resamples,
        "confidence": confidence,
        "seed": seed,
    }
    strategies: dict[str, Any] = {}
    per_query: dict[str, dict[str, dict[str, float]]] = {}
    unpriced: set[str] = set()
    unpriced_embedding: set[str] = set()
    without_usage: list[str] = []
    for strategy, strategy_runs in runs.items():
        observed: dict[str, list[float]] = defaultdict(list)
        # Described per strategy, not tested: (calls, input tokens) per answer.
        embedding: list[tuple[int, int]] = []
        by_query: dict[str, dict[str, list[float]]] = defaultdict(
            lambda: defaultdict(list)
        )
        cache_hits = answers = failed = 0
        strategy_unpriced: set[str] = set()
        for _, results in strategy_runs:
            for result in results:
                answers += 1
                failed += result.error
                measures, missing = _answer_measures(result, prices)
                strategy_unpriced |= missing
                if result.usage is not None:
                    cache_hits += result.usage.cache_hits
                    embedding.append(
                        (
                            result.usage.embedding_calls,
                            result.usage.embedding_input_tokens,
                        )
                    )
                    if prices:
                        unpriced_embedding |= unpriced_embedding_models(
                            result.usage, prices
                        )
                for key, value in measures.items():
                    observed[key].append(value)
                    by_query[key][result.query_id].append(value)
        unpriced |= strategy_unpriced
        with_usage = len(observed.get("usage/llm_calls", []))
        with_latency = len(observed.get(LATENCY_MEASURE, []))
        if not with_usage:
            without_usage.append(strategy)
        per_query[strategy] = {
            key: {q: float(np.mean(v)) for q, v in values.items()}
            for key, values in by_query.items()
        }
        totals = {
            name: int(np.sum(observed.get(key, [])))
            for key, name in _USAGE_MEASURES.items()
        }
        strategies[strategy] = {
            "answers": answers,
            "answers_with_usage": with_usage,
            "answers_without_usage": answers - with_usage,
            "answers_without_latency": answers - with_latency,
            # Counted in every measure with what they spent before failing.
            "failed_answers": failed,
            "repeats": len(strategy_runs),
            "cache_hits": cache_hits,
            "llm_calls_per_query": _distribution(observed.get("usage/llm_calls", [])),
            "input_tokens_per_query": _distribution(
                observed.get("usage/input_tokens", [])
            ),
            "output_tokens_per_query": _distribution(
                observed.get("usage/output_tokens", [])
            ),
            "total_tokens_per_query": _distribution(
                observed.get("usage/total_tokens", [])
            ),
            "latency_seconds": _distribution(observed.get(LATENCY_MEASURE, [])),
            # Per span (with observability on): where the latency goes.
            "stage_latency_seconds": stage_latency(
                [result for _, results in strategy_runs for result in results]
            ),
            "embedding_calls_per_query": _distribution([c for c, _ in embedding]),
            "embedding_input_tokens_per_query": _distribution(
                [t for _, t in embedding]
            ),
            # Over the answers every model of which has a price; the total
            # only when every answer's models have one.
            "usd_per_query": _distribution(observed.get(USD_MEASURE, [])),
            "usd_total": (
                float(np.sum(observed.get(USD_MEASURE, [])))
                if prices and not strategy_unpriced
                else None
            ),
            "totals": totals,
        }
    names = list(runs)
    unmetered = [s for s in names if s in unmetered_usage]
    deltas: dict[str, Any] = {}
    for strategy in names[1:]:
        by_measure: dict[str, Any] = {}
        # The rerank requests priced on one side only.
        mixed = (strategy in unmetered) != (names[0] in unmetered)
        for key, base in per_query[names[0]].items():
            if mixed and key == USD_MEASURE:
                continue
            delta = _delta_stats(
                base, per_query[strategy].get(key, {}), **stats, groups=groups
            )
            if delta is not None:
                by_measure[key] = delta
        deltas[strategy] = by_measure
    warnings = []
    if prices and unmetered and len(unmetered) < len(names):
        warnings.append(
            f"The usage records of {', '.join(unmetered)} do not count rerank "
            "search units as billed or embedding requests (saved before "
            f"usage_schema {USAGE_SCHEMA}): their USD estimate leaves them out "
            "or undercounts them, and "
            "no USD delta is given against a strategy whose records count "
            "them. Run them again to compare USD."
        )
    # Some strategies with usage and some without: their usage is not
    # paired (none with it at all is no warning, only no usage measures).
    if without_usage and len(without_usage) < len(names):
        warnings.append(
            f"No usage records in the results of {', '.join(without_usage)} "
            "(saved before usage accounting, or every answer failed): their "
            "usage is not compared."
        )
    warnings.extend(_measure_warnings(strategies))
    warnings.extend(_cache_warnings(strategies, names))
    if unpriced_embedding:
        warnings.append(
            "models.prices sets no embedding_per_million_tokens for "
            f"{', '.join(sorted(unpriced_embedding))}: the USD estimates leave "
            "its embedding requests out."
        )
    if unpriced:
        warnings.append(
            "models.prices has no price for "
            f"{', '.join(sorted(unpriced))}: the answers that used them have "
            "no USD estimate."
        )
    return {
        "strategies": strategies,
        "deltas_vs_baseline": deltas,
        "prices": (
            {model: price.model_dump() for model, price in sorted(prices.items())}
            if prices
            else None
        ),
        "warnings": warnings,
    }


def _measure_warnings(strategies: Mapping[str, Any]) -> list[str]:
    """Warnings on the answers a strategy's cost measures leave out, or
    count although they failed."""
    warnings = []
    for strategy, stats in strategies.items():
        # Some answers measured and some not (none at all is no measure of
        # that kind, and with usage the warning above).
        missing = [
            f"{stats[key]} without {what}"
            for key, what in (
                ("answers_without_usage", "a usage record"),
                ("answers_without_latency", "a latency"),
            )
            if 0 < stats[key] < stats["answers"]
        ]
        if missing:
            warnings.append(
                f"{strategy}: {' and '.join(missing)} of {stats['answers']} "
                "answers (results saved before failed answers kept their "
                "usage and time): its cost measures leave them out, and a "
                "--fail-if on usage/* or latency/* fails."
            )
    failed = {s: stats["failed_answers"] for s, stats in strategies.items()}
    if any(failed.values()):
        counts = ", ".join(
            f"{s} {n}/{strategies[s]['answers']}" for s, n in failed.items()
        )
        warnings.append(
            f"Failed answers count in the cost measures with the calls, "
            f"tokens and time they spent before failing ({counts}): a fast "
            "failure lowers a strategy's cost, a timeout raises its latency."
        )
    return warnings


def _cache_warnings(strategies: Mapping[str, Any], names: Sequence[str]) -> list[str]:
    """Warnings when a strategy ran a different number of repeats than the
    baseline, or hit the query extraction cache at another rate per answer:
    a later repeat that reuses the earlier ones' extractions
    (``evaluation.repeat_extractions: reuse``), or a run that shares the
    cache with another, makes the usage deltas measure the cache as well as
    the strategy."""
    if len(names) < 2:
        return []
    baseline = strategies[names[0]]
    warnings = []
    repeats = {s: strategies[s]["repeats"] for s in names}
    if len(set(repeats.values())) > 1:
        listed = ", ".join(f"{s} {n}" for s, n in repeats.items())
        warnings.append(
            f"The compared strategies ran different numbers of repeats "
            f"({listed}): their means average different numbers of runs, and "
            "a later repeat may reuse the query extractions of the earlier "
            "ones (cache_hits, with --repeat-extractions reuse), so the usage "
            "deltas reflect the repeat counts too. Compare runs made with the "
            "same --repeats."
        )

    def rate(stats: Mapping[str, Any]) -> float:
        return stats["cache_hits"] / stats["answers"] if stats["answers"] else 0.0

    differing = [
        s
        for s in names[1:]
        if abs(rate(strategies[s]) - rate(baseline)) > _CACHE_HIT_TOLERANCE
    ]
    if differing:
        listed = ", ".join(
            f"{s} {rate(strategies[s]):.2f}" for s in [names[0], *differing]
        )
        warnings.append(
            f"Cache hits per answer differ ({listed}): a cache hit spends no "
            "call or token, so the usage deltas reflect the query extraction "
            "cache (repeats, earlier runs in the process, or a strategy that "
            "extracts nothing) as well as the strategy. For cold-cache cost, "
            "set search.query_extraction_cache_size: 0."
        )
    return warnings


# The metric a comparison tests unadjusted when answers are scored and no
# other is declared (evaluation.primary_metric, run-eval --primary-metric):
# the answer_match headline, free and judge-free.
DEFAULT_PRIMARY_METRIC = "answer_match/answer_contains"


# The Holm families of a comparison, by kind of test (``FAMILY_KINDS``),
# and the prefix of the families of ``run-eval --arm`` comparisons.
FAMILY_KINDS = ("primary", "secondary", "cost", "pairwise")
ARM_FAMILY_PREFIX = "arm_"


def adjust_for_multiplicity(
    comparison: dict[str, Any],
    *,
    primary_metric: str | None = None,
    exclude: Collection[str] = (),
    arms: Collection[str] = (),
) -> dict[str, Any]:
    """Add Holm-adjusted p-values and intervals to ``comparison``'s deltas.

    A comparison reads many deltas, and each 95% interval excludes 0 on
    noise alone in 5% of runs: over ten metrics a clean change shows a
    "supported" difference in 30-40% of runs. So the deltas fall into
    families, each adjusted over its tests (every compared run but
    ``exclude``, the closed-book and A/A arms, times its measures):

    - ``primary``: ``primary_metric`` (default ``DEFAULT_PRIMARY_METRIC``
      when a strategy scored it), the one metric declared in advance, so
      adjusted only over the compared strategies (with one, unadjusted);
    - ``secondary``: every other metric of ``deltas_vs_baseline`` with
      per-query deltas (``abstention/precision``, a ratio, has none), but
      the diagnostics (``answer_length``, ``attributable_fraction``), which
      describe the answers and are tested in no family;
    - ``cost``: the measures of ``cost.deltas_vs_baseline``;
    - ``pairwise``: the pairwise judge's criteria
      (``pairwise_vs_baseline.<s>.criteria.<c>``), each a test of its win
      rate against 0.5 (the per-query scores minus 0.5).

    The runs of ``arms`` (``run-eval --arm`` runs, each against its own
    strategy's base run) answer another question than the strategies
    compared with the first, so their tests form families of their own,
    the same four named ``arm_primary`` and so on.

    Each test gets ``family``, ``adjusted_p_value`` (Holm over the family,
    from the sign-flip ``p_value``) and ``adjusted_ci_low`` /
    ``adjusted_ci_high``: the paired bootstrap interval (of the win rate
    for a pairwise criterion) at confidence ``1 - alpha / m`` (Bonferroni
    over the family's ``m`` tests, so simultaneous for the family and a
    little wider than Holm's decision needs: read ``adjusted_p_value`` for
    whether a difference counts, the interval for its size). Both read
    ``family_resamples`` resamples (at least ``FAMILY_RESAMPLES_FACTOR * m /
    alpha``): a p-value under alpha is drawn again from that many sign
    patterns (``p_value_resamples``), so the Monte Carlo floor ``1 / (1 +
    resamples)`` times ``m`` stays far below alpha, and the interval's
    ``alpha / (2 m)`` tails hold enough resampled means.
    ``deltas_by_category`` and ``deltas_by_closed_book`` stay unadjusted
    (exploratory). Returns ``comparison``, with a ``multiplicity`` block
    (each family's ``tests``, ``interval_confidence`` and ``resamples``).
    """
    stats = comparison.get("bootstrap") or {}
    resamples = int(stats.get("resamples", 2000))
    confidence = float(stats.get("confidence", 0.95))
    seed = int(stats.get("seed", 0))
    groups = stats.get("question_groups") or {}
    alpha = 1.0 - confidence
    deltas = comparison.get("deltas_vs_baseline") or {}
    cost = (comparison.get("cost") or {}).get("deltas_vs_baseline") or {}
    pairwise = comparison.get("pairwise_vs_baseline") or {}
    compared = [s for s in dict.fromkeys([*deltas, *pairwise]) if s not in exclude]
    primary: str | None = primary_metric or DEFAULT_PRIMARY_METRIC
    if not any(primary in (deltas.get(s) or {}) for s in compared):
        if primary_metric is not None and any(s in deltas for s in compared):
            warning = (
                f"The primary metric '{primary}' has no paired delta in this "
                "comparison: every metric is tested as secondary (Holm over "
                "all of them)."
            )
            logger.warning("%s", warning)
            comparison.setdefault("warnings", []).append(warning)
        primary = None
    # Per family, its tests: the statistic and the value of its null.
    families: dict[str, list[tuple[dict[str, Any], float]]] = {
        f"{prefix}{kind}": []
        for prefix in ("", ARM_FAMILY_PREFIX)
        for kind in FAMILY_KINDS
    }
    for strategy in compared:
        prefix = ARM_FAMILY_PREFIX if strategy in arms else ""
        for key, delta in (deltas.get(strategy) or {}).items():
            # A diagnostic (an answer's length, its share of attributable
            # sources) describes the answers, it decides nothing: no test.
            if key.rsplit("/", 1)[-1] in _DIAGNOSTICS:
                continue
            if "p_value" in delta and "per_query" in delta:
                kind = "primary" if key == primary else "secondary"
                families[prefix + kind].append((delta, 0.0))
        for delta in (cost.get(strategy) or {}).values():
            if "p_value" in delta and "per_query" in delta:
                families[prefix + "cost"].append((delta, 0.0))
        for criterion in (
            (pairwise.get(strategy) or {}).get("criteria") or {}
        ).values():
            if criterion.get("p_value") is not None and criterion.get("per_query"):
                families[prefix + "pairwise"].append((criterion, 0.5))
    summary: dict[str, Any] = {}
    for name, members in families.items():
        if not members:
            continue
        level = 1.0 - alpha / len(members)
        scaled = family_resamples(resamples, len(members), alpha)
        # Only a p-value under alpha can reject once adjusted (Holm's never
        # falls below the raw one): those are read again from enough sign
        # patterns that the Monte Carlo floor is no bound.
        reread = [
            (d, null)
            for d, null in members
            if scaled > resamples and float(d["p_value"]) < alpha
        ]
        p_values = paired_p_values(
            [{q: v - null for q, v in d["per_query"].items()} for d, null in reread],
            groups,
            resamples=scaled,
            seed=seed,
        )
        for (delta, _), p_value in zip(reread, p_values, strict=True):
            delta["p_value"] = p_value
            delta["p_value_resamples"] = scaled
        adjusted = holm_adjusted([float(d["p_value"]) for d, _ in members])
        intervals = paired_intervals(
            [d["per_query"] for d, _ in members],
            groups,
            resamples=scaled,
            confidence=level,
            seed=seed,
        )
        for (delta, _), value, (low, high) in zip(
            members, adjusted, intervals, strict=True
        ):
            delta.update(
                family=name,
                adjusted_p_value=value,
                adjusted_ci_low=low,
                adjusted_ci_high=high,
            )
            if "standard_error" in delta:
                delta["adjusted_mde"] = minimum_detectable_difference(
                    delta["standard_error"], alpha / len(members)
                )
        summary[name] = {
            "tests": len(members),
            "interval_confidence": level,
            "resamples": scaled,
        }
    comparison["multiplicity"] = {
        "method": "holm",
        "p_value": "sign_flip",
        "alpha": alpha,
        "primary_metric": primary,
        "families": summary,
        "unadjusted": sorted(set(deltas) - set(compared)),
    }
    return comparison


def per_query_rows(
    runs: Mapping[str, Sequence[Run]],
    categories: Mapping[str, str] | None = None,
    prices: Mapping[str, ModelPrice] | None = None,
) -> list[dict[str, Any]]:
    """The per-query values behind the comparison, one row per non-baseline
    strategy, measure and query: the baseline's and the strategy's value
    (each the mean over its repeats, a failed answer filled as in
    ``paired_comparison``) and their delta (``None`` when one side has no
    value). Measures are the metrics and the cost measures."""
    strategies = list(runs)
    failed_scores = _strategy_failed_scores(runs, _scored_metrics(runs))
    values: dict[str, dict[str, dict[str, float]]] = {}
    for strategy in strategies:
        values[strategy] = per_query_means(runs[strategy], failed_scores[strategy])
        by_query: dict[str, dict[str, list[float]]] = defaultdict(
            lambda: defaultdict(list)
        )
        for _, results in runs[strategy]:
            for result in results:
                measures, _ = _answer_measures(result, prices)
                for key, value in measures.items():
                    by_query[key][result.query_id].append(value)
        for key, per_query in by_query.items():
            values[strategy][key] = {q: float(np.mean(v)) for q, v in per_query.items()}
    baseline = strategies[0]
    rows: list[dict[str, Any]] = []
    for strategy in strategies[1:]:
        for key in sorted(set(values[baseline]) | set(values[strategy])):
            base = values[baseline].get(key, {})
            other = values[strategy].get(key, {})
            for query_id in sorted(set(base) | set(other)):
                b, o = base.get(query_id), other.get(query_id)
                rows.append(
                    {
                        "strategy": strategy,
                        "baseline": baseline,
                        "measure": key,
                        "query_id": query_id,
                        "category": (categories or {}).get(query_id),
                        "baseline_value": b,
                        "value": o,
                        "delta": o - b if o is not None and b is not None else None,
                    }
                )
    return rows
