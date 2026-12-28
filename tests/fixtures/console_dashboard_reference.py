# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""The console dashboard's figures computed row by row in Python over the
store's rows, as ``dashboard.summarize`` computed them before it aggregated
in SQL: the reference its SQL figures are checked against on synthetic
histories (``tests/unit/test_console_dashboard_sql.py``)."""

from __future__ import annotations

import statistics
import time
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from datetime import datetime
from typing import Any

import numpy as np

from unified_kg_rag.application.cli.console.dashboard import _job_usage, job_cost
from unified_kg_rag.application.cli.conventions import status_error_class
from unified_kg_rag.domain.models import Config
from unified_kg_rag.domain.models.usage import LLMUsage, LLMUsageCounts
from unified_kg_rag.domain.pricing import price_of, usage_cost_usd
from unified_kg_rag.domain.retrieval.abstention import REASON_QUERY_LIMIT


def quantile(values: Sequence[float], q: float) -> float | None:
    """numpy's default (linear) ``q`` quantile of ``values``, or None for
    none: the definition the dashboard's SQL quantiles keep to."""
    return float(np.quantile(values, q)) if values else None


# The usage counters a role's and a model's rows sum (LLMUsageCounts): a
# role's or a model's requests of each kind, so the embedding model's row
# and cost read its own.
_COUNTERS = (
    "llm_calls",
    "input_tokens",
    "output_tokens",
    "cache_hits",
    "failed_calls",
    "rerank_calls",
    "embedding_calls",
    "embedding_input_tokens",
)
# The counters of a request a price applies to: a model with one and no
# price is named unpriced.
_PRICED_REQUESTS = ("llm_calls", "rerank_calls", "embedding_calls")


def _add(target: dict[str, float], counts: Mapping[str, Any]) -> None:
    for name in _COUNTERS:
        target[name] = target.get(name, 0) + int(counts.get(name) or 0)


# Questions whose reader left before the answer (the page closed, or Stop):
# ``stopped``, as their audit records say; ``cancelled`` in the rows written
# before the console used that word.
_STOPPED = ("stopped", "cancelled")
# Questions that were not served: stopped before an answer, or refused as
# asked (a namespace without an index, a filter to change). Neither has a
# latency to report or could have declined.
_UNSERVED = (*_STOPPED, "refused")


# Questions served that ended in no answer: raised (``failed``) or returned
# an error (``error``). Neither could decline.
_FAILED = ("failed", "error")


def _served(query: Mapping[str, Any]) -> bool:
    return query.get("outcome") not in _UNSERVED


def _could_decline(query: Mapping[str, Any]) -> bool:
    """Whether the question was served and ended in an answer or a decline
    (not blocked by the guardrail): the decline rate's denominator."""
    return _served(query) and query.get("outcome") not in (*_FAILED, "blocked")


def _limited(query: Mapping[str, Any]) -> bool:
    """Whether the question declined at a query limit (``limits.*``): the
    caller's budget left no room to answer, which says nothing of the corpus
    the decline rate reads."""
    return (
        bool(query.get("abstained"))
        and _could_decline(query)
        and query.get("abstention_reason") == REASON_QUERY_LIMIT
    )


def _declined(query: Mapping[str, Any]) -> bool:
    """Whether the question declined for want of an answer in the corpus."""
    return (
        bool(query.get("abstained")) and _could_decline(query) and not _limited(query)
    )


def _partial(query: Mapping[str, Any]) -> bool:
    """Whether the question was answered (or declined) without a step that
    failed: a partial answer, its ``failed_steps`` named, or the reranker's
    own status."""
    failed = bool(query.get("failed_steps")) or query.get("rerank_status") == "failed"
    return failed and _could_decline(query)


def _latency(query: Mapping[str, Any]) -> float | None:
    """A served question's latency (``None`` for one not served)."""
    latency = query.get("latency_seconds")
    return latency if latency is not None and _served(query) else None


def _model_cost(model: str, counts: Mapping[str, Any], config: Config) -> float | None:
    if price_of(config.models.prices, model) is None:
        return None
    usage = LLMUsage(by_model={model: LLMUsageCounts.model_validate(dict(counts))})
    usd, _ = usage_cost_usd(usage, config.models.prices)
    return usd


def summarize(
    queries: list[dict[str, Any]],
    jobs: Iterable[dict[str, Any]],
    config: Config,
    *,
    now: float | None = None,
) -> dict[str, Any]:
    """The dashboard's figures over ``queries`` (store rows) and ``jobs``."""
    now = now or time.time()
    latencies = [t for t in map(_latency, queries) if t is not None]
    by_strategy: dict[str, dict[str, Any]] = defaultdict(
        lambda: {
            "queries": 0,
            "cancelled": 0,
            "abstained": 0,
            "limited": 0,
            "errors": 0,
            "blocked": 0,
            "partial": 0,
            "latencies": [],
            "cost_usd": 0.0,
            "priced": 0,
            # The questions served: the per-question figures' tokens, cost
            # and count (a cancelled question's spend counts in the totals).
            "served": 0,
            "served_tokens": 0,
            "served_cost_usd": 0.0,
            "served_priced": 0,
        }
    )
    by_model: dict[str, dict[str, float]] = defaultdict(dict)
    by_role: dict[str, dict[str, float]] = defaultdict(dict)
    days: dict[str, dict[str, Any]] = defaultdict(
        lambda: {"queries": 0, "cost_usd": 0.0, "latencies": []}
    )
    unpriced: set[str] = set()
    total_cost = 0.0
    priced_queries = 0
    for query in queries:
        strategy = query.get("strategy") or query.get("requested_strategy") or "unknown"
        latency = _latency(query)
        usage = query.get("usage") or {}
        # A question refused as asked ran no strategy: it is counted in the
        # totals (``refused``), not as one of a strategy's questions.
        if query.get("outcome") != "refused":
            row = by_strategy[strategy]
            row["queries"] += 1
            # A decline at a query limit apart, as in the totals.
            row["limited"] += int(_limited(query))
            row["abstained"] += int(_declined(query))
            row["errors"] += int(query.get("outcome") in _FAILED)
            row["blocked"] += int(query.get("outcome") == "blocked")
            row["partial"] += int(_partial(query))
            row["cancelled"] += int(query.get("outcome") in _STOPPED)
            if latency is not None:
                row["latencies"].append(latency)
            cost = query.get("cost_usd")
            if cost is not None:
                row["cost_usd"] += cost
                row["priced"] += 1
            if _served(query):
                row["served"] += 1
                row["served_tokens"] += int(usage.get("input_tokens") or 0) + int(
                    usage.get("output_tokens") or 0
                )
                if cost is not None:
                    row["served_cost_usd"] += cost
                    row["served_priced"] += 1
        if query.get("cost_usd") is not None:
            total_cost += query["cost_usd"]
            priced_queries += 1
        for model, counts in (usage.get("by_model") or {}).items():
            _add(by_model[model], counts)
            if (
                any(counts.get(name) for name in _PRICED_REQUESTS)
                and price_of(config.models.prices, model) is None
            ):
                unpriced.add(model)
        for role, counts in (usage.get("by_role") or {}).items():
            _add(by_role[role], counts)
        day = datetime.fromtimestamp(query["created"]).strftime("%Y-%m-%d")
        days[day]["queries"] += 1
        days[day]["cost_usd"] += query.get("cost_usd") or 0.0
        if latency is not None:
            days[day]["latencies"].append(latency)

    strategies = [
        {
            "strategy": name,
            "queries": row["queries"],
            "cancelled": row["cancelled"],
            "abstained": row["abstained"],
            "limited": row["limited"],
            "errors": row["errors"],
            "blocked": row["blocked"],
            "partial": row["partial"],
            "latency_p50": quantile(row["latencies"], 0.5),
            "latency_p95": quantile(row["latencies"], 0.95),
            # None when none was served (each was cancelled): no per-question
            # figure, as for the cost.
            "tokens_per_query": (
                row["served_tokens"] / row["served"] if row["served"] else None
            ),
            "cost_usd": row["cost_usd"] if row["priced"] else None,
            "cost_per_query": (
                row["served_cost_usd"] / row["served_priced"]
                if row["served_priced"]
                else None
            ),
        }
        for name, row in sorted(by_strategy.items(), key=lambda kv: -kv[1]["queries"])
    ]
    models = [
        {"model": model, **counts, "cost_usd": _model_cost(model, counts, config)}
        for model, counts in sorted(by_model.items())
    ]
    roles = [{"role": role, **counts} for role, counts in sorted(by_role.items())]
    timeline = [
        {
            "day": day,
            "queries": row["queries"],
            "cost_usd": row["cost_usd"],
            "latency_p50": quantile(row["latencies"], 0.5),
        }
        for day, row in sorted(days.items())
    ]
    job_rows = []
    for job in jobs:
        usage = _job_usage(job)
        duration = (
            (job.get("ended") or now) - job["started"] if job.get("started") else None
        )
        job_rows.append(
            {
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
        )
    limited = sum(map(_limited, queries))
    decided = sum(map(_could_decline, queries)) - limited
    # The declines of the corpus, as each strategy's row counts them: those
    # at a query limit are counted apart (``limited``).
    abstained = sum(map(_declined, queries))
    return {
        "totals": {
            "queries": len(queries),
            "answered": sum(q["outcome"] == "answered" for q in queries),
            "abstained": abstained,
            # Of the questions that answered or declined: neither refused,
            # cancelled, blocked nor failed, nor declined at a query limit.
            "decline_rate": abstained / decided if decided else None,
            "limited": limited,
            "errors": sum(q["outcome"] in _FAILED for q in queries),
            # Stopped by the guardrail, the question or its answer.
            "blocked": sum(q["outcome"] == "blocked" for q in queries),
            # Questions refused as asked (a namespace without an index, a
            # filter to change): the caller's to fix, not errors, and left
            # out of the latencies and the decline rate.
            "refused": sum(q["outcome"] == "refused" for q in queries),
            # Questions whose reader left before the answer (the page
            # closed or stopped it): their spend counts in the cost and the
            # model rows, not in the latencies or the per-question figures.
            "cancelled": sum(q["outcome"] in _STOPPED for q in queries),
            # Answered (or declined) after a step failed.
            "partial": sum(map(_partial, queries)),
            "latency_p50": quantile(latencies, 0.5),
            "latency_p95": quantile(latencies, 0.95),
            "latency_mean": statistics.fmean(latencies) if latencies else None,
            "cost_usd": total_cost if priced_queries else None,
            "priced_queries": priced_queries,
        },
        "strategies": strategies,
        "models": models,
        "roles": roles,
        "timeline": timeline,
        "jobs": job_rows,
        "unpriced_models": sorted(unpriced),
        "prices_configured": bool(config.models.prices),
    }


def summarize_rows(
    rows: list[dict[str, Any]],
    jobs: Iterable[dict[str, Any]],
    config: Config,
    *,
    now: float | None = None,
) -> dict[str, Any]:
    """``dashboard.summarize`` over ``rows`` recorded in a private store
    (an id, a question and a requested strategy filled in where a row names
    none)."""
    import tempfile
    from pathlib import Path

    from unified_kg_rag.application.cli.console import dashboard
    from unified_kg_rag.application.cli.console.store import ConsoleStore

    with tempfile.TemporaryDirectory() as directory:
        store = ConsoleStore(Path(directory) / "console.sqlite3")
        try:
            for number, row in enumerate(rows):
                store.record_query(
                    {
                        "id": f"row-{number}",
                        "question": "q",
                        **row,
                        "requested_strategy": row.get("requested_strategy") or "",
                    }
                )
            return dashboard.summarize(store, jobs, config, now=now)
        finally:
            store.close()
