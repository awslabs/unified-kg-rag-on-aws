# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""The dashboard: usage, cost and latency of the questions asked through
the console and of the jobs it ran, per strategy, model and role.

Costs are priced with ``models.prices`` (``domain.pricing``); a model
without a price leaves the cost out (``unpriced_models``) rather than
counting it as free.
"""

from __future__ import annotations

import sqlite3
import time
from collections.abc import Iterable, Mapping, Sequence
from typing import TYPE_CHECKING, Any, Literal

from unified_kg_rag.application.cli.conventions import status_error_class
from unified_kg_rag.domain.models import Config, RerankStatus
from unified_kg_rag.domain.models.audit import AuditOutcome
from unified_kg_rag.domain.models.usage import LLMUsage, LLMUsageCounts
from unified_kg_rag.domain.pricing import price_of, usage_cost_usd
from unified_kg_rag.domain.retrieval.abstention import REASON_QUERY_LIMIT

if TYPE_CHECKING:
    from unified_kg_rag.application.cli.console.store import ConsoleStore

# The usage counters a role's and a model's rows sum: every one, since a cost
# reads the prompt-cache tokens and the rerank search units too.
_COUNTERS = tuple(LLMUsageCounts.model_fields)
# The counters of a request a price applies to: a model with one and no
# price is named unpriced.
_PRICED_REQUESTS = ("llm_calls", "rerank_calls", "embedding_calls")


def _add(target: dict[str, float], counts: Mapping[str, Any]) -> None:
    for name in _COUNTERS:
        target[name] = target.get(name, 0) + int(counts.get(name) or 0)


# Questions whose reader left before the answer (the page closed, or Stop):
# ``stopped``, as their audit records say; ``cancelled`` in the rows written
# before the console used that word.
_STOPPED = (AuditOutcome.STOPPED.value, "cancelled")
# Questions that were not served: stopped before an answer, or refused as
# asked (a namespace without an index, a filter to change). Neither has a
# latency to report or could have declined.
_UNSERVED = (*_STOPPED, AuditOutcome.REFUSED.value)
# Questions served that ended in no answer: raised (``failed``) or returned
# an error (``error``). Neither could decline.
_FAILED = (AuditOutcome.FAILED.value, AuditOutcome.ERROR.value)
# Questions that neither answered nor declined: not served, failed, or
# stopped by the guardrail (the question's text or its answer's). The
# decline rate and the partial answers are of the others.
_UNDECIDED = (*_UNSERVED, *_FAILED, AuditOutcome.BLOCKED.value)

# The newest questions a view reads (the window's, newest first): the bound
# the dashboard read before it aggregated in SQL.
ROW_LIMIT = 100_000
# The latency quantiles the views report.
_QUANTILES = (0.5, 0.95)


def _listed(name: str, values: Sequence[str]) -> tuple[str, dict[str, str]]:
    """An SQL ``IN`` list of named parameters for ``values``, and the
    parameters."""
    params = {f"{name}{i}": value for i, value in enumerate(values)}
    return "(" + ", ".join(f":{key}" for key in params) + ")", params


_STOPPED_IN, _STOPPED_PARAMS = _listed("stopped", _STOPPED)
_UNSERVED_IN, _UNSERVED_PARAMS = _listed("unserved", _UNSERVED)
_FAILED_IN, _FAILED_PARAMS = _listed("failed", _FAILED)
_UNDECIDED_IN, _UNDECIDED_PARAMS = _listed("undecided", _UNDECIDED)


def _counter(column: str, name: str) -> str:
    # Each counter an integer, 0 when absent or null (as int(x or 0)).
    return f"CAST(COALESCE(json_extract({column}, '$.{name}'), 0) AS INTEGER)"


# Each question of the window with what the figures read of it: its
# strategy, day (local time), whether it was served, stopped, failed,
# blocked, declined (at a query limit) or answered after a step failed
# (a partial answer: its ``failed_steps``, or the reranker, whose own status
# says so), its latency (served only), cost and tokens.
# Written once per view into a temporary table (of the connection, rolled
# back with the view's read snapshot) that every figure's statement reads:
# a common table expression is evaluated again by each statement, its JSON
# decoded each time.
_CLASSIFY = f"""
CREATE TEMP TABLE dashboard_q AS
WITH recent AS (
    SELECT * FROM queries WHERE created >= :since
    ORDER BY created DESC LIMIT :limit
), q AS (
    SELECT
        COALESCE(NULLIF(strategy, ''), NULLIF(requested_strategy, ''), 'unknown')
            AS strategy,
        created,
        date(created, 'unixepoch', 'localtime') AS day,
        outcome,
        outcome = 'refused' AS refused,
        outcome = 'blocked' AS blocked,
        outcome IN {_STOPPED_IN} AS stopped,
        outcome IN {_FAILED_IN} AS failed,
        outcome NOT IN {_UNSERVED_IN} AS served,
        outcome NOT IN {_UNDECIDED_IN} AS decided,
        abstained != 0 AS abstained,
        abstained != 0 AND COALESCE(abstention_reason = :limit_reason, 0) AS limited,
        COALESCE(
            json_array_length(CASE WHEN json_valid(failed_steps) THEN failed_steps END),
            0
        ) > 0 OR COALESCE(rerank_status = :rerank_failed, 0) AS partial,
        CASE WHEN outcome NOT IN {_UNSERVED_IN} THEN latency_seconds END AS latency,
        cost_usd,
        {_counter("usage", "input_tokens")} + {_counter("usage", "output_tokens")}
            AS tokens,
        usage
    FROM recent
)
SELECT * FROM q
"""  # nosec B608 - fixed clauses, values bound


def _params(since: float) -> dict[str, Any]:
    return {
        "since": since,
        "limit": ROW_LIMIT,
        "limit_reason": REASON_QUERY_LIMIT,
        "rerank_failed": RerankStatus.FAILED.value,
        **_STOPPED_PARAMS,
        **_UNSERVED_PARAMS,
        **_FAILED_PARAMS,
        **_UNDECIDED_PARAMS,
    }


def _quantiles(
    db: sqlite3.Connection, key: Literal["0", "strategy", "day"]
) -> dict[Any, dict[float, float]]:
    """Each ``key`` group's latency quantiles, interpolated linearly between
    the closest ranks as numpy's default ``quantile`` does; SQLite sorts
    the latencies and returns only the ranks the quantiles read."""
    ranks = " OR ".join(
        f"rank = CAST((n - 1) * {q!r} AS INTEGER) "
        f"OR rank = CAST((n - 1) * {q!r} AS INTEGER) + 1"
        for q in _QUANTILES
    )
    # nosemgrep: python.sqlalchemy.security.sqlalchemy-execute-raw-query.sqlalchemy-execute-raw-query, python.lang.security.audit.formatted-sql-query.formatted-sql-query - the column and quantiles are module constants, values bound
    rows = db.execute(f"""
        WITH ranked AS (
            SELECT {key} AS key, latency,
                ROW_NUMBER() OVER (PARTITION BY {key} ORDER BY latency) - 1 AS rank,
                COUNT(*) OVER (PARTITION BY {key}) AS n
            FROM dashboard_q AS q WHERE latency IS NOT NULL
        )
        SELECT key, rank, n, latency FROM ranked WHERE {ranks}
        """).fetchall()  # nosec B608 - fixed clauses, values bound
    ranked: dict[Any, dict[int, float]] = {}
    sizes: dict[Any, int] = {}
    for group, rank, n, latency in rows:
        ranked.setdefault(group, {})[rank] = latency
        sizes[group] = n
    result: dict[Any, dict[float, float]] = {}
    for group, values in ranked.items():
        last = sizes[group] - 1
        result[group] = {}
        for q in _QUANTILES:
            rank = last * q
            low = int(rank)
            high = min(low + 1, last)
            result[group][q] = values[low] + (values[high] - values[low]) * (rank - low)
    return result


def _usage_rows(
    db: sqlite3.Connection, part: Literal["by_model", "by_role"]
) -> list[tuple[str, dict[str, int]]]:
    """The usage counters summed per key of ``usage.<part>`` (``by_model``,
    ``by_role``), by key."""
    sums = ", ".join(
        f"SUM({_counter('part.value', name)}) AS {name}" for name in _COUNTERS
    )
    # nosemgrep: python.sqlalchemy.security.sqlalchemy-execute-raw-query.sqlalchemy-execute-raw-query, python.lang.security.audit.formatted-sql-query.formatted-sql-query - the JSON path and counters are module constants, values bound
    rows = db.execute(f"""
        SELECT part.key, {sums}
        FROM dashboard_q AS q, json_each(q.usage, '$.{part}') AS part
        WHERE q.usage IS NOT NULL
        GROUP BY part.key ORDER BY part.key
        """).fetchall()  # nosec B608 - fixed clauses, values bound
    return [(row[0], dict(zip(_COUNTERS, row[1:], strict=True))) for row in rows]


def _model_cost(model: str, counts: Mapping[str, Any], config: Config) -> float | None:
    if price_of(config.models.prices, model) is None:
        return None
    usage = LLMUsage(by_model={model: LLMUsageCounts.model_validate(dict(counts))})
    usd, _ = usage_cost_usd(usage, config.models.prices)
    return usd


def summarize(
    store: ConsoleStore,
    jobs: Iterable[dict[str, Any]],
    config: Config,
    *,
    since: float = 0.0,
    now: float | None = None,
) -> dict[str, Any]:
    """The dashboard's figures over the questions ``store`` recorded at or
    after ``since`` (the newest :data:`ROW_LIMIT`) and over ``jobs``,
    aggregated in SQL in one read snapshot: the view reads a few rows per
    strategy, day, model and role, not every question."""
    now = now or time.time()
    with store.reading("summarize the questions") as db:
        db.execute("DROP TABLE IF EXISTS temp.dashboard_q")
        # nosemgrep: python.sqlalchemy.security.sqlalchemy-execute-raw-query.sqlalchemy-execute-raw-query - a module constant, values bound
        db.execute(_CLASSIFY, _params(since))
        totals = db.execute("""
            SELECT
                COUNT(*),
                TOTAL(outcome = 'answered'),
                TOTAL(abstained AND decided AND NOT limited),
                TOTAL(limited AND decided),
                TOTAL(decided AND NOT limited),
                TOTAL(failed),
                TOTAL(blocked),
                TOTAL(refused),
                TOTAL(stopped),
                TOTAL(partial AND decided),
                AVG(latency),
                TOTAL(cost_usd),
                COUNT(cost_usd)
            FROM dashboard_q AS q
            """).fetchone()
        # A question refused as asked ran no strategy: it is counted in the
        # totals (``refused``), not as one of a strategy's questions. The
        # most asked first; of as many, the one asked last first (the order
        # the rows were read in, newest first).
        strategy_rows = db.execute("""
            SELECT
                strategy,
                COUNT(*),
                TOTAL(stopped),
                TOTAL(abstained AND decided AND NOT limited),
                TOTAL(limited AND decided),
                TOTAL(failed),
                TOTAL(blocked),
                TOTAL(partial AND decided),
                TOTAL(cost_usd),
                COUNT(cost_usd),
                TOTAL(served),
                TOTAL(CASE WHEN served THEN tokens ELSE 0 END),
                TOTAL(CASE WHEN served THEN cost_usd END),
                COUNT(CASE WHEN served THEN cost_usd END)
            FROM dashboard_q AS q WHERE NOT refused
            GROUP BY strategy
            ORDER BY COUNT(*) DESC, MAX(created) DESC, strategy
            """).fetchall()
        day_rows = db.execute("""
            SELECT day, COUNT(*), TOTAL(cost_usd) FROM dashboard_q GROUP BY day ORDER BY day
            """).fetchall()
        overall = _quantiles(db, "0").get(0, {})
        by_strategy = _quantiles(db, "strategy")
        by_day = _quantiles(db, "day")
        models = _usage_rows(db, "by_model")
        roles = _usage_rows(db, "by_role")
    (
        count,
        answered,
        abstained,
        limited,
        decided,
        errors,
        blocked,
        refused,
        cancelled,
        partial,
        latency_mean,
        total_cost,
        priced_queries,
    ) = totals
    strategies = [
        {
            "strategy": name,
            "queries": queries,
            "cancelled": int(stopped),
            "abstained": int(declined),
            "limited": int(at_limit),
            "errors": int(failed),
            "blocked": int(stopped_by_guard),
            "partial": int(given_partial),
            "latency_p50": by_strategy.get(name, {}).get(0.5),
            "latency_p95": by_strategy.get(name, {}).get(0.95),
            # None when none was served (each was cancelled): no per-question
            # figure, as for the cost.
            "tokens_per_query": served_tokens / served if served else None,
            "cost_usd": cost if priced else None,
            "cost_per_query": served_cost / served_priced if served_priced else None,
        }
        for (
            name,
            queries,
            stopped,
            declined,
            at_limit,
            failed,
            stopped_by_guard,
            given_partial,
            cost,
            priced,
            served,
            served_tokens,
            served_cost,
            served_priced,
        ) in strategy_rows
    ]
    jobs = list(jobs)
    called = {
        model
        for model, counts in models
        if any(counts[name] for name in _PRICED_REQUESTS)
    }
    # An ingestion's result names the models it had no price for.
    for job in jobs:
        called.update((job.get("result") or {}).get("unpriced_models") or ())
    unpriced = sorted(
        model for model in called if price_of(config.models.prices, model) is None
    )
    timeline = [
        {
            "day": day,
            "queries": queries,
            "cost_usd": cost,
            "latency_p50": by_day.get(day, {}).get(0.5),
        }
        for day, queries, cost in day_rows
    ]
    return {
        "totals": {
            "queries": count,
            "answered": int(answered),
            # The declines of the corpus, as each strategy's row counts them:
            # those at a query limit are counted apart (``limited``).
            "abstained": int(abstained),
            # Of the questions that answered or declined: neither refused,
            # cancelled, blocked nor failed, nor declined at a query limit.
            "decline_rate": abstained / decided if decided else None,
            "limited": int(limited),
            "errors": int(errors),
            # Questions the guardrail stopped, or whose answer it did.
            "blocked": int(blocked),
            # Questions refused as asked (a namespace without an index, a
            # filter to change): the caller's to fix, not errors, and left
            # out of the latencies and the decline rate.
            "refused": int(refused),
            # Questions whose reader left before the answer (the page
            # closed or stopped it): their spend counts in the cost and the
            # model rows, not in the latencies or the per-question figures.
            "cancelled": int(cancelled),
            # Questions answered (or declined) after a step failed, each a
            # partial answer (a store search, a model call of the
            # strategy, the reranker): counted in answered (or abstained)
            # too, so a persistent fault of one step shows here, not in
            # errors.
            "partial": int(partial),
            "latency_p50": overall.get(0.5),
            "latency_p95": overall.get(0.95),
            "latency_mean": latency_mean,
            "cost_usd": total_cost if priced_queries else None,
            "priced_queries": priced_queries,
        },
        "strategies": strategies,
        "models": [
            {"model": model, **counts, "cost_usd": _model_cost(model, counts, config)}
            for model, counts in models
        ],
        "roles": [{"role": role, **counts} for role, counts in roles],
        "timeline": timeline,
        "jobs": [_job_row(job, config, now) for job in jobs],
        "unpriced_models": unpriced,
        "prices_configured": bool(config.models.prices),
    }


def _job_row(job: Mapping[str, Any], config: Config, now: float) -> dict[str, Any]:
    usage = _job_usage(job)
    duration = (
        (job.get("ended") or now) - job["started"] if job.get("started") else None
    )
    return {
        "id": job["id"],
        "kind": job["kind"],
        "status": job["status"],
        # A failed run's error class (an ingestion's budget stop,
        # limit_exceeded, is no failure the page marks red).
        "error_class": status_error_class(job.get("result")),
        "created": job["created"],
        "duration_seconds": duration,
        "llm_calls": usage.get("llm_calls"),
        "tokens": (
            (usage.get("input_tokens") or 0) + (usage.get("output_tokens") or 0)
            if usage
            else None
        ),
        "cost_usd": job_cost(job, config),
    }


def _job_usage(job: Mapping[str, Any]) -> dict[str, Any]:
    result = job.get("result") or {}
    if job.get("kind") == "ingest":
        return dict(result.get("token_usage") or {})
    total: dict[str, float] = {}
    for run in result.get("runs") or []:
        usage = run.get("usage") or {}
        # Per phase (answer_generation, scoring), each with the counters.
        phases = [usage] if "llm_calls" in usage else list(usage.values())
        for phase in phases:
            if isinstance(phase, dict):
                _add(total, phase)
    return total


def job_cost(job: Mapping[str, Any], config: Config) -> float | None:
    """A job's USD, when priced: the one its run recorded (``cost_usd``, at
    the prices then), else an ingestion's from its model usage at
    ``models.prices`` (a run stopped at its budget included), an
    evaluation's from its comparison's cost block."""
    result = job.get("result") or {}
    if isinstance(result.get("cost_usd"), int | float):
        return float(result["cost_usd"])
    if job.get("kind") == "ingest":
        by_model = (result.get("token_usage") or {}).get("by_model") or {}
        if not by_model:
            return None
        usd, _ = usage_cost_usd(
            LLMUsage.model_validate({"by_model": by_model}), config.models.prices
        )
        return usd
    comparison = result.get("comparison") or {}
    strategies = (comparison.get("cost") or {}).get("strategies") or {}
    totals = [
        s.get("usd_total")
        for s in strategies.values()
        if s.get("usd_total") is not None
    ]
    return float(sum(totals)) if totals else None
