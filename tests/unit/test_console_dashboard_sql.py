# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""The dashboard aggregates in SQL: each view read up to
100,000 history rows under the store's lock and summed them in Python,
while an Ask wrote its history row on the event loop behind that lock, so
every streaming answer stalled for the view. Its figures are those the
row-by-row summary computed (``tests/fixtures/console_dashboard_reference``)
on synthetic histories, and a view leaves a concurrent Ask's loop running."""

from __future__ import annotations

import asyncio
import json
import math
import os
import random
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from tests.fixtures import console_dashboard_reference as reference
from unified_kg_rag.application.cli.console import ask, dashboard
from unified_kg_rag.application.cli.console.store import ConsoleStore
from unified_kg_rag.domain.models import Config
from unified_kg_rag.domain.models.usage import LLMUsage, LLMUsageCounts
from unified_kg_rag.domain.pricing import usage_cost_usd

pytestmark = pytest.mark.unit

_DAY = 86400.0
_START = 1_700_000_000.0
_COUNTERS = tuple(LLMUsageCounts.model_fields)
_PRICED = Config.model_validate(
    {
        "models": {
            "prices": {
                "answer-model": {
                    "input_per_million_tokens": 3,
                    "output_per_million_tokens": 15,
                },
                "embed-model": {"embedding_per_million_tokens": 0.02},
            }
        }
    }
)


def _counts(rng: random.Random) -> dict[str, Any]:
    counts: dict[str, Any] = {}
    for name in _COUNTERS:
        pick = rng.random()
        if pick < 0.2:
            continue  # absent
        counts[name] = None if pick < 0.3 else rng.randint(0, 5000)
    return counts


def _usage(rng: random.Random) -> dict[str, Any] | None:
    if rng.random() < 0.2:
        return None
    usage: dict[str, Any] = {}
    if rng.random() < 0.9:
        usage["input_tokens"] = rng.randint(0, 9000)
    if rng.random() < 0.8:
        usage["output_tokens"] = rng.choice([None, rng.randint(0, 900)])
    models = ["answer-model", "embed-model", "unpriced-model", "모델-ko"]
    roles = ["answer", "embedding", "rerank"]
    if rng.random() < 0.85:
        usage["by_model"] = {
            m: _counts(rng) for m in rng.sample(models, rng.randint(0, 3))
        }
    if rng.random() < 0.85:
        usage["by_role"] = {
            r: _counts(rng) for r in rng.sample(roles, rng.randint(0, 3))
        }
    return usage


def _history(seed: int, rows: int) -> list[dict[str, Any]]:
    """Questions of every outcome, strategy and usage shape over ten days
    (each at its own time, so the newest-first order has no ties)."""
    rng = random.Random(seed)
    created = rng.sample(range(int(10 * _DAY)), rows)
    history = []
    for number, offset in enumerate(created):
        outcome = rng.choice(
            [
                "answered",
                "answered",
                "abstained",
                "refused",
                "stopped",
                "cancelled",
                "failed",
                "error",
                "blocked",
            ]
        )
        abstained = outcome == "abstained" or rng.random() < 0.05
        history.append(
            {
                "id": f"q{number}",
                "created": _START + offset + rng.random(),
                "question": "Who ships the units?",
                "requested_strategy": rng.choice(["auto", "local", "mix", ""]),
                "strategy": rng.choice(["local", "mix", "ppr", "tree", "", None]),
                "outcome": outcome,
                "abstained": abstained,
                "abstention_reason": (
                    rng.choice(["query_limit", "no_relevant_context", None])
                    if abstained
                    else None
                ),
                "latency_seconds": rng.choice(
                    [None, round(rng.uniform(0.05, 30.0), 3), 1.0]
                ),
                "cost_usd": rng.choice([None, round(rng.uniform(0, 0.05), 6)]),
                # The steps a partial answer was given without (any outcome
                # may carry some: only an answer or a decline counts them).
                "failed_steps": rng.choice(
                    [[], [], [], ["retrieval"], ["global_map", "retrieval"]]
                ),
                "rerank_status": rng.choice(
                    [None, "applied", "applied", "skipped", "unavailable", "failed"]
                ),
                "usage": _usage(rng),
            }
        )
    return history


def _same(actual: Any, expected: Any, where: str = "") -> None:
    if isinstance(expected, dict):
        assert isinstance(actual, dict), where
        assert sorted(actual) == sorted(expected), where
        for key in expected:
            _same(actual[key], expected[key], f"{where}.{key}")
    elif isinstance(expected, list):
        assert isinstance(actual, list) and len(actual) == len(expected), where
        for i, (a, e) in enumerate(zip(actual, expected, strict=True)):
            _same(a, e, f"{where}[{i}]")
    elif isinstance(expected, float) and not isinstance(expected, bool):
        assert isinstance(actual, int | float), where
        assert math.isclose(actual, expected, rel_tol=1e-9, abs_tol=1e-12), where
    else:
        assert actual == expected, where


def _store(path: Path, rows: list[dict[str, Any]]) -> ConsoleStore:
    store = ConsoleStore(path)
    for row in rows:
        store.record_query(row)
    return store


@pytest.fixture(params=["UTC", "Asia/Kolkata", "America/New_York"])
def local_time(
    request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch
) -> Iterator[None]:
    """The days are local (SQLite's ``localtime``, Python's
    ``fromtimestamp``): a zone off UTC by a half hour, one with DST."""
    monkeypatch.setenv("TZ", request.param)
    time.tzset()
    yield
    monkeypatch.undo()
    time.tzset()


@pytest.mark.parametrize("seed", range(6))
@pytest.mark.parametrize("config", [Config(), _PRICED], ids=["unpriced", "priced"])
@pytest.mark.usefixtures("local_time")
def test_the_sql_figures_are_the_row_by_row_ones(
    tmp_path: Path, seed: int, config: Config
) -> None:
    store = _store(tmp_path / "console.sqlite3", _history(seed, 300))
    try:
        for since in (0.0, _START + 4 * _DAY):
            expected = reference.summarize(
                store.queries(since=since, limit=dashboard.ROW_LIMIT),
                [],
                config,
                now=_START,
            )
            actual = dashboard.summarize(store, [], config, since=since, now=_START)
            _same(actual, expected)
    finally:
        store.close()


def test_a_view_reads_the_newest_rows_up_to_its_bound(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(dashboard, "ROW_LIMIT", 40)
    store = _store(tmp_path / "console.sqlite3", _history(7, 120))
    try:
        expected = reference.summarize(store.queries(limit=40), [], _PRICED, now=_START)
        actual = dashboard.summarize(store, [], _PRICED, now=_START)
        assert actual["totals"]["queries"] == 40
        _same(actual, expected)
    finally:
        store.close()


def test_strategies_asked_as_often_are_listed_last_asked_first(tmp_path: Path) -> None:
    rows = [
        {
            "id": "a",
            "created": _START,
            "question": "q",
            "requested_strategy": "local",
            "strategy": "local",
            "outcome": "answered",
        },
        {
            "id": "b",
            "created": _START + 1,
            "question": "q",
            "requested_strategy": "tree",
            "strategy": "tree",
            "outcome": "answered",
        },
    ]
    store = _store(tmp_path / "console.sqlite3", rows)
    try:
        expected = reference.summarize(store.queries(), [], Config(), now=_START)
        actual = dashboard.summarize(store, [], Config(), now=_START)
        assert [s["strategy"] for s in actual["strategies"]] == ["tree", "local"]
        _same(actual, expected)
    finally:
        store.close()


def test_the_models_costs_add_up_to_the_questions(tmp_path: Path) -> None:
    """Prompt-cache reads and writes at their own rates and a reranker's
    search units: each model's row costs what its share of the question did."""
    config = Config.model_validate(
        {
            "models": {
                "prices": {
                    "answer-model": {
                        "input_per_million_tokens": 3,
                        "output_per_million_tokens": 15,
                        "cache_read_per_million_tokens": 0.3,
                        "cache_write_per_million_tokens": 3.75,
                        "cache_write_1h_per_million_tokens": 6,
                    },
                    "rerank-model": {"per_thousand_rerank_search_units": 2},
                }
            }
        }
    )
    usage = LLMUsage(
        by_model={
            "answer-model": LLMUsageCounts(
                llm_calls=2,
                input_tokens=10_000,
                output_tokens=200,
                cache_read_input_tokens=6_000,
                cache_write_input_tokens=3_000,
                cache_write_1h_input_tokens=1_000,
            ),
            "rerank-model": LLMUsageCounts(rerank_calls=1, rerank_search_units=4),
        }
    )
    cost, _ = usage_cost_usd(usage, config.models.prices)
    row = {
        "id": "a",
        "created": _START,
        "question": "q",
        "requested_strategy": "local",
        "strategy": "local",
        "outcome": "answered",
        "cost_usd": cost,
        "usage": usage.model_dump(),
    }
    store = _store(tmp_path / "console.sqlite3", [row])
    try:
        view = dashboard.summarize(store, [], config, now=_START)
    finally:
        store.close()
    costs = {model["model"]: model["cost_usd"] for model in view["models"]}
    assert costs["rerank-model"] == pytest.approx(0.008)
    assert sum(costs.values()) == pytest.approx(view["totals"]["cost_usd"])


def test_an_empty_history_has_no_figures(tmp_path: Path) -> None:
    store = ConsoleStore(tmp_path / "console.sqlite3")
    try:
        _same(
            dashboard.summarize(store, [], _PRICED, now=_START),
            reference.summarize([], [], _PRICED, now=_START),
        )
    finally:
        store.close()


_ROWS = 50_000


@pytest.mark.timeout(120)
def test_a_dashboard_view_leaves_a_concurrent_ask_s_loop_running(
    tmp_path: Path,
) -> None:
    """With 50,000 questions, a history write made while a view reads
    finishes before the view does, and the event loop keeps ticking while
    the view runs (the write waited on the loop for the view's lock,
    up to 1,316 ms at 100,000 rows). Judged by order, not wall time, so a
    loaded runner cannot fail it; the millisecond bounds are the perf test
    below."""
    store = ConsoleStore(tmp_path / "console.sqlite3")
    usage = json.dumps(
        {
            "input_tokens": 5000,
            "output_tokens": 300,
            "by_model": {"answer-model": {"llm_calls": 1, "input_tokens": 5000}},
            "by_role": {"answer": {"llm_calls": 1, "input_tokens": 5000}},
        }
    )
    with store._lock:
        store._db.execute("BEGIN")
        store._db.executemany(
            "INSERT INTO queries (id, created, question, requested_strategy, "
            "strategy, outcome, latency_seconds, cost_usd, usage) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            [
                (
                    f"q{i}",
                    _START + i,
                    "q" * 60,
                    "auto",
                    "local",
                    "answered",
                    1.0 + i % 7,
                    0.01,
                    usage,
                )
                for i in range(_ROWS)
            ],
        )
        store._db.execute("COMMIT")

    async def main() -> tuple[float, float, bool, int]:
        lags: list[float] = []
        stop = asyncio.Event()

        async def ticker() -> None:
            while not stop.is_set():
                started = time.perf_counter()
                await asyncio.sleep(0.01)
                lags.append(time.perf_counter() - started - 0.01)

        ticking = asyncio.create_task(ticker())
        await asyncio.sleep(0.1)
        # The view, as /api/dashboard runs it (a worker thread).
        reading = asyncio.Event()
        loop = asyncio.get_running_loop()
        original = store.reading

        def reading_view(operation: str) -> Any:
            loop.call_soon_threadsafe(reading.set)
            return original(operation)

        store.reading = reading_view  # type: ignore[method-assign]
        view = asyncio.create_task(
            asyncio.to_thread(dashboard.summarize, store, [], _PRICED, now=_START)
        )
        await reading.wait()
        await asyncio.sleep(0.005)
        started = time.perf_counter()
        await ask._record(
            store,
            {
                "id": "new",
                "question": "q",
                "requested_strategy": "auto",
                "outcome": "answered",
            },
        )
        waited = time.perf_counter() - started
        # The write did not wait for the view (its own read connection).
        written_first = not view.done()
        ticks_before = len(lags)
        await view
        ticks_during = len(lags) - ticks_before
        stop.set()
        await ticking
        return max(lags), waited, written_first, ticks_during

    try:
        lag, waited, written_first, ticks = asyncio.run(main())
        assert written_first, "the history write waited for the view"
        # The loop kept running while the view read in its worker thread.
        assert ticks >= 3, f"the loop ticked {ticks} times during the view"
        if os.environ.get("DASHBOARD_TIMING"):  # the perf test's bounds
            assert lag < 0.1, f"the loop was {lag * 1000:.0f} ms late"
            assert waited < 0.1, f"the write waited {waited * 1000:.0f} ms"
        # Written (now: the newest row).
        assert store.queries(limit=1)[0]["id"] == "new"
    finally:
        store.close()


@pytest.mark.perf
def test_a_dashboard_view_s_concurrent_write_and_loop_lag_stay_under_100_ms(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The same run with millisecond bounds: the loop's ticks under 100 ms
    late and the write under 100 ms (weekly perf job; too noisy for shared
    runners)."""
    monkeypatch.setenv("DASHBOARD_TIMING", "1")
    test_a_dashboard_view_leaves_a_concurrent_ask_s_loop_running(tmp_path)


@pytest.mark.timeout(60)
def test_a_history_write_waits_for_another_writer_off_the_loop(
    tmp_path: Path,
) -> None:
    """Another console holding the file's write lock: the question's
    history row waits for it in a worker thread, not on the event loop. The
    loop itself frees the lock after 20 ticks: a write waiting on it would
    keep it from ticking, and give up."""
    import sqlite3

    path = tmp_path / "console.sqlite3"
    store = ConsoleStore(path)
    other = sqlite3.connect(path, isolation_level=None, check_same_thread=False)
    other.execute("BEGIN IMMEDIATE")

    async def main() -> None:
        async def ticker() -> None:
            for _ in range(20):
                await asyncio.sleep(0.01)
            other.execute("COMMIT")

        ticking = asyncio.create_task(ticker())
        await ask._record(
            store,
            {
                "id": "new",
                "question": "q",
                "requested_strategy": "auto",
                "outcome": "answered",
            },
        )
        await ticking

    try:
        asyncio.run(main())
        assert store.queries(limit=1)[0]["id"] == "new"
    finally:
        other.close()
        store.close()
