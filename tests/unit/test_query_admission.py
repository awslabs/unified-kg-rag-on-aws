# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""What a query is checked for before its first model call.

- An empty or blank question was routed, extracted from and searched for:
  ``RAGInput`` strips the query and refuses an empty one.
- A query on a namespace nothing was ingested under paid for its keyword
  extraction (and auto's router) before ``IndexNotFoundError``: the chain
  checks the namespace's text-units index first, once per namespace.
- Global search on a namespace without community reports declined with the
  generic ``no_context``: its abstention reason is ``no_reports``.
"""

from __future__ import annotations

import itertools
from typing import Any

import pytest
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage
from pydantic import ValidationError

import unified_kg_rag.adapters.search_strategies  # noqa: F401 - registers them
from tests.fixtures.fakes.chat_models import fake_model_info
from tests.fixtures.fakes.retrievers import FakeRetriever
from unified_kg_rag.adapters.search_strategies.global_search import (
    GlobalSearchStrategy,
)
from unified_kg_rag.application.retrieval.rag_chain import GraphRAGChain, RAGInput
from unified_kg_rag.domain.models import (
    Config,
    RetrievalResult,
    RetrieverRole,
    SearchQuery,
    SearchStrategy,
)
from unified_kg_rag.domain.models.config import PipelineConfig
from unified_kg_rag.shared import IndexNotFoundError
from unified_kg_rag.shared.exceptions import InvalidArgumentError

pytestmark = pytest.mark.unit


@pytest.mark.parametrize(
    "query",
    # Regression (rv9 query L8): zero-width space, joiner, BOM and a
    # direction mark alone passed str.strip.
    ["", "   ", "\n\t", "　", "\u200b", " \u200d\ufeff ", "\u200f"],
)
def test_an_empty_query_is_refused(query: str) -> None:
    with pytest.raises(ValidationError, match="The query is empty"):
        RAGInput(query=query)


def test_a_query_is_stripped() -> None:
    assert RAGInput(query="  공급사는 누구인가?\n").query == "공급사는 누구인가?"
    assert RAGInput(query="\ufeff공급사는?\u200b").query == "공급사는?"
    # Inside the text a joiner stays (an emoji sequence).
    assert RAGInput(query="a\u200db").query == "a\u200db"


def test_an_unknown_key_is_refused_not_ignored() -> None:
    # Regression (rv24): {"strategy": "tree"} (MCP's name for the field)
    # ran auto, and PipelineConfig(force_rebuld=True) left force_rebuild off.
    with pytest.raises(ValidationError, match="strategy"):
        RAGInput(query="q", strategy="tree")  # type: ignore[call-arg]
    with pytest.raises(InvalidArgumentError, match="bogus_key"):
        RAGInput.checked(query="q", bogus_key=1)
    with pytest.raises(ValidationError, match="force_rebuld"):
        PipelineConfig(force_rebuld=True)  # type: ignore[call-arg]


async def test_a_dict_input_with_an_unknown_key_fails_before_any_model_call() -> None:
    factory = _Factory()
    chain = _chain(_Retriever({"default"}), factory, Config())
    try:
        with pytest.raises(InvalidArgumentError, match="strategy"):
            await chain.ainvoke({"query": "Who supplies Buyer?", "strategy": "tree"})
    finally:
        await chain.aclose()
    assert factory.models == 0


class _Factory:
    """A model factory that counts the models asked for."""

    def __init__(self) -> None:
        self.models = 0

    def get_model(self, model_id: Any, **kwargs: Any) -> Any:
        self.models += 1
        return GenericFakeChatModel(messages=itertools.repeat(AIMessage("local")))

    def get_model_info(self, model_id: Any) -> Any:
        return fake_model_info(model_id)


class _Retriever(FakeRetriever):
    """A document retriever over namespaces ``ingested``."""

    def __init__(self, ingested: set[str]) -> None:
        super().__init__("text")
        self.ingested = ingested
        self.checks: list[str | None] = []

    async def arequire_namespace(self, suffix: str | None) -> None:
        self.checks.append(suffix)
        if suffix not in self.ingested:
            raise IndexNotFoundError(f"No indices found for namespace '{suffix}'")


def _chain(retriever: _Retriever, factory: _Factory, config: Config) -> GraphRAGChain:
    return GraphRAGChain(
        config=config,
        model_factory=factory,
        retriever_builders={
            RetrieverRole.DOCUMENT: lambda: retriever,
            RetrieverRole.GRAPH: lambda: retriever,
        },
    )


@pytest.mark.parametrize("strategy", [SearchStrategy.AUTO, SearchStrategy.MIX])
async def test_a_namespace_without_an_index_fails_before_any_model_call(
    strategy: SearchStrategy,
) -> None:
    factory = _Factory()
    retriever = _Retriever({"tenant-a"})
    config = Config()
    config.processing.document_parsing.namespace = "tenant-a"
    chain = _chain(retriever, factory, config)
    try:
        with pytest.raises(IndexNotFoundError, match="tenant-b"):
            await chain.ainvoke(
                RAGInput(
                    query="Who supplies Buyer?",
                    namespace="tenant-b",
                    search_strategy=strategy,
                )
            )
        assert factory.models == 0
        # Found once, it is not checked again (the config's index_value).
        for _ in range(2):
            await chain.asearch(
                RAGInput(
                    query="Who supplies Buyer?", search_strategy=SearchStrategy.NAIVE
                )
            )
    finally:
        await chain.aclose()
    assert retriever.checks == ["tenant-b", "tenant-a"]


async def test_a_missing_namespace_is_not_described_as_holding_the_configs() -> None:
    # Regression (rv24): tree on a suffix nothing was ingested under was
    # refused as "'nosuch' does not hold raptor (it holds graphrag, ...)",
    # the config's methodologies, steering to an ingestion into the typo.
    factory = _Factory()
    chain = _chain(_Retriever({"tenant-a"}), factory, Config())
    try:
        with pytest.raises(IndexNotFoundError, match="nosuch"):
            await chain.acheck_methodology(SearchStrategy.TREE, "nosuch")
        with pytest.raises(IndexNotFoundError, match="nosuch"):
            await chain.ainvoke(
                RAGInput(query="q", namespace="nosuch", search_strategy="tree")
            )
    finally:
        await chain.aclose()
    assert factory.models == 0


async def test_under_ignore_errors_a_missing_namespace_is_the_error_answer() -> None:
    factory = _Factory()
    config = Config()
    config.processing.ignore_errors = True
    chain = _chain(_Retriever(set()), factory, config)
    try:
        out = await chain.ainvoke(
            RAGInput(query="q", search_strategy=SearchStrategy.MIX)
        )
    finally:
        await chain.aclose()
    assert out.metadata["error"] is True
    assert out.metadata["error_class"] == "index_not_found"
    assert factory.models == 0


class _NoReports:
    """A document retriever whose namespace holds no community report."""

    async def aindex_limits(self, prefix: str, suffix: str | None) -> Any:
        from unified_kg_rag.adapters.storage.filter_schema import IndexLimits

        return IndexLimits()

    async def aretrieve(self, query: SearchQuery) -> list[RetrievalResult]:
        return []


async def test_global_search_on_a_namespace_without_reports_says_so() -> None:
    # Regression (rv7 algo-ret L8): the decline read as an ordinary
    # no_context one; the namespace holds no community report to select.
    config = Config()
    config.providers.rerank.kind = "none"
    strategy = GlobalSearchStrategy(
        config=config, retrievers={RetrieverRole.DOCUMENT.value: _NoReports()}
    )
    result = await strategy.asearch(SearchQuery(query="What are the main themes?"))
    assert result.results == []
    assert result.metadata["no_context_reason"] == "no_reports"
    # The chain declines with it.
    state = {"search_results": result}
    assert GraphRAGChain._no_context_reason(state) == "no_reports"
    result.metadata.pop("no_context_reason")
    assert GraphRAGChain._no_context_reason(state) == "no_context"


async def test_a_chain_closes_at_the_end_of_its_with_block() -> None:
    # The guide says "always close()/aclose()"; the chain had no context
    # manager to do it.
    chain = _chain(_Retriever({"default"}), _Factory(), Config())
    release = chain.aclose
    closed: list[str] = []
    chain.aclose = lambda: _record(closed, "aclose")  # type: ignore[method-assign]
    chain.close = lambda: closed.append("close")  # type: ignore[method-assign]
    try:
        async with chain as entered:
            assert entered is chain
        with chain as entered:
            assert entered is chain
    finally:
        await release()
    assert closed == ["aclose", "close"]


async def _record(closed: list[str], name: str) -> None:
    closed.append(name)


@pytest.mark.parametrize("search", [False, True])
@pytest.mark.parametrize("strategy", [SearchStrategy.MIX, SearchStrategy.LOCAL])
async def test_a_question_over_the_answer_budget_fails_before_any_model_call(
    strategy: SearchStrategy, search: bool
) -> None:
    # A document pasted as a question (lp1 L6-3): mix's keyword extraction
    # and local's entity extraction sent the whole question, then the
    # context step had no room left and the query abstained (no_context).
    factory = _Factory()
    chain = _chain(_Retriever({"default"}), factory, Config())
    ceiling = chain.token_manager.context_ceiling_at(None)
    question = "Vendor ships widgets to Buyer. " * ceiling
    query = RAGInput(query=question, search_strategy=strategy)
    try:
        with pytest.raises(InvalidArgumentError, match="question alone is"):
            if search:
                await chain.asearch(query)
            else:
                await chain.ainvoke(query)
        # One that fits is admitted (it fails later, on the fake stores).
        assert chain.token_manager.count_tokens("Who supplies Buyer?") < ceiling
    finally:
        await chain.aclose()
    assert factory.models == 0


async def test_the_refusal_names_max_context_tokens_when_it_binds() -> None:
    # lp2 L6-5: at the defaults (max_context_tokens 30,000) the message
    # named the answer model's window, which does not bind on a large
    # window, and not the setting that lets the question through.
    factory = _Factory()
    chain = _chain(_Retriever({"default"}), factory, Config())
    ceiling = chain.token_manager.context_ceiling_at(None)
    assert chain.token_manager.context_ceiling_setting(None) == 30_000
    question = "Vendor ships widgets to Buyer. " * ceiling
    try:
        with pytest.raises(InvalidArgumentError) as raised:
            await chain.ainvoke(RAGInput(query=question))
    finally:
        await chain.aclose()
    text = str(raised.value)
    assert f"context budget is {ceiling} (search.token_manager." in text
    assert "max_context_tokens = 30000, less the prompt's 512-token" in text
    assert "Raise search.token_manager.max_context_tokens" in text
    assert "window less its output" not in text


async def test_the_refusal_names_the_window_when_no_setting_binds() -> None:
    factory = _Factory()
    config = Config()
    config.search.token_manager.max_context_tokens = None
    chain = _chain(_Retriever({"default"}), factory, config)
    ceiling = chain.token_manager.context_ceiling_at(None)
    assert chain.token_manager.context_ceiling_setting(None) is None
    question = "Vendor ships widgets to Buyer. " * ceiling
    try:
        with pytest.raises(InvalidArgumentError, match="window less its output"):
            await chain.ainvoke(RAGInput(query=question))
    finally:
        await chain.aclose()


@pytest.mark.parametrize("strategy", [SearchStrategy.MIX, SearchStrategy.LOCAL])
async def test_a_question_over_the_querys_own_budget_fails_before_any_model_call(
    strategy: SearchStrategy,
) -> None:
    # lp2 L6-5: with RAGInput(max_tokens=2000) a 3,600-token question (under
    # the ceiling) still sent mix's keyword extraction and local's entity
    # extraction, then abstained no_context for want of budget.
    factory = _Factory()
    chain = _chain(_Retriever({"default"}), factory, Config())
    question = "Vendor ships widgets to Buyer. " * 600
    tokens = chain.token_manager.count_tokens(question)
    assert 2_000 < tokens < chain.token_manager.context_ceiling_at(None)
    try:
        with pytest.raises(InvalidArgumentError) as raised:
            await chain.ainvoke(
                RAGInput(query=question, search_strategy=strategy, max_tokens=2_000)
            )
        assert "the query's context budget is 2000 (RAGInput.max_tokens)" in str(
            raised.value
        )
        assert factory.models == 0
        # A search builds no context: its max_tokens does not refuse it.
        try:
            await chain.asearch(
                RAGInput(query=question, search_strategy=strategy, max_tokens=2_000)
            )
        except InvalidArgumentError as e:
            pytest.fail(f"a search was refused: {e}")
        except Exception:  # noqa: BLE001, S110 - the fake stores fail it later
            pass
    finally:
        await chain.aclose()


async def test_the_admission_counts_a_question_off_the_event_loop() -> None:
    # lp2 L6-6: the admission counted each question inline; with an answer
    # model whose counts are CountTokens round trips, every new question
    # stalled every query in flight for one round trip, one after another.
    import asyncio
    import time

    config = Config()
    config.providers.rerank.kind = "none"
    chain = _chain(_Retriever({"default"}), _Factory(), config)
    inner = chain.token_manager._token_counter
    round_trip = 0.3

    class _RoundTrips:
        counts_via_api = True

        def count_tokens(self, text: str) -> int:
            time.sleep(round_trip)
            return int(inner.count_tokens(text))

    chain.token_manager._token_counter = _RoundTrips()  # type: ignore[assignment]
    gaps: list[float] = []
    done = asyncio.Event()

    async def beat() -> None:
        last = time.monotonic()
        while not done.is_set():
            await asyncio.sleep(0.005)
            now = time.monotonic()
            gaps.append(now - last)
            last = now

    beating = asyncio.create_task(beat())
    try:
        await asyncio.gather(
            *(
                chain.asearch(
                    RAGInput(
                        query=f"Who ships order {i}?",
                        search_strategy=SearchStrategy.NAIVE,
                    )
                )
                for i in range(4)
            ),
            return_exceptions=True,
        )
    finally:
        done.set()
        await beating
        await chain.aclose()
    # Inline, the four counts stalled the loop for their sum (1.2 s).
    assert max(gaps) < round_trip, max(gaps)
