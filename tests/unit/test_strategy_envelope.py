# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""One result envelope for every search strategy (imp A1-6).

Each strategy wrote its own ``SearchResult``: timing, count and a label
literal of its own ("simple_search", "ppr_search", "lightrag_naive") that the
chain then overwrote with the strategy's value. ``StrategyRun`` builds it
once, labelled with the ``SearchStrategy`` value the chain reports.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

from unified_kg_rag.adapters.retrieval.base import StrategyRun
from unified_kg_rag.domain.models import RetrievalResult, SearchQuery, SearchStrategy

pytestmark = pytest.mark.unit

_STRATEGIES = (
    Path(__file__).resolve().parents[2] / "unified_kg_rag/adapters/search_strategies"
)


def test_no_strategy_builds_its_own_result() -> None:
    builders = [
        f"{path.name}:{node.lineno}"
        for path in sorted(_STRATEGIES.glob("*.py"))
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8")))
        if isinstance(node, ast.Call)
        and getattr(node.func, "id", None) == "SearchResult"
    ]
    assert builders == []


@pytest.mark.parametrize(
    "strategy", [s for s in SearchStrategy if s is not SearchStrategy.AUTO]
)
def test_the_result_carries_the_strategy_s_value(strategy: SearchStrategy) -> None:
    query = SearchQuery(query="Who ships parts?")
    trace = object()  # the strategy's rerank trace, carried as is
    run = StrategyRun(query, strategy, trace)  # type: ignore[arg-type]
    hits = [
        RetrievalResult(
            content="Vendor ships parts.", score=1.0, source="u1", retriever_type="text"
        )
    ]

    result = run.result(hits, {"sources": {"u1": 1}})

    assert result.search_strategy == strategy.value
    assert result.query is query and result.results == hits
    assert result.total_results == 1 and result.processing_time >= 0.0
    assert result.metadata == {"sources": {"u1": 1}}
    assert run.result([]).metadata == {} and run.rerank is trace
