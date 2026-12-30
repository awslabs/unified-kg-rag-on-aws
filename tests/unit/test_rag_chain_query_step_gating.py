# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Per-strategy gating of the query-side LLM calls in GraphRAGChain (AWS-free).

Entity extraction is only paid for strategies that read ``entity_focus``
(local) and dual-keyword extraction only for the LightRAG modes that
read high/low keywords (mix, hybrid). The decision is made on the RESOLVED
strategy, so AUTO routing to local still extracts entities.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from typing import Any

import pytest
from langchain_core.callbacks import BaseCallbackHandler

import unified_kg_rag.adapters.search_strategies  # noqa: F401 (registers strategies)
from tests.fixtures.fakes.chat_models import ScriptedLLMFactory
from unified_kg_rag.adapters.retrieval.base import degradation_scope
from unified_kg_rag.application.retrieval.rag_chain import (
    GraphRAGChain,
    ProcessedQuery,
    RAGInput,
    StrategySelectionPrompt,
)
from unified_kg_rag.domain.models import (
    Config,
    SearchQuery,
    SearchResult,
    SearchStrategy,
)
from unified_kg_rag.domain.prompts import (
    EntityExtractionPrompt,
    KeywordsExtractionPrompt,
    TranslationPrompt,
)

pytestmark = pytest.mark.unit

_KEYWORDS_JSON = (
    '{"high_level_keywords": ["supply terms"], "low_level_keywords": ["Vendor"]}'
)


class _CountingChain:
    def __init__(self, prompt_class: type, result: Any, log: list) -> None:
        self._prompt_class = prompt_class
        self._result = result
        self._log = log
        self.configs: list = []

    async def ainvoke(self, inputs: dict[str, Any], config=None) -> Any:
        self._log.append((self._prompt_class, inputs))
        self.configs.append(config)
        return self._result


class _FakeFactory:
    """Counts LLM invocations per prompt class and returns canned outputs."""

    def __init__(self, *, route: str = "local", translation: str = "") -> None:
        self.calls: list[tuple[type, dict[str, Any]]] = []
        self.chains: list[_CountingChain] = []
        self.outputs: dict[type, Any] = {
            EntityExtractionPrompt: "Vendor, Buyer",
            KeywordsExtractionPrompt: _KEYWORDS_JSON,
            StrategySelectionPrompt: route,
            # TranslationPrompt answers JSON.
            TranslationPrompt: json.dumps({"translation": translation}),
        }

    def get_chain(self, prompt_class: type, parser: Any, **kwargs: Any) -> Any:
        chain = _CountingChain(
            prompt_class, self.outputs.get(prompt_class, ""), self.calls
        )
        self.chains.append(chain)
        return chain

    @property
    def counts(self) -> Counter:
        return Counter(cls for cls, _ in self.calls)


@pytest.fixture
def same_language_config(config: Config) -> Config:
    config.processing.translation.source_language = (
        config.processing.translation.target_language
    )
    return config


def _chain_with(config: Config, factory: _FakeFactory) -> GraphRAGChain:
    chain = GraphRAGChain(config=config)
    # The output fixer's model: it cannot repair what it is shown.
    chain.factory = ScriptedLLMFactory(lambda _system, _human: "not JSON")
    chain._get_chain_for_prompt = factory.get_chain  # type: ignore[assignment]
    return chain


async def _run_query_side(
    chain: GraphRAGChain, strategy: SearchStrategy
) -> ProcessedQuery:
    # Same order as the real chain: resolve (incl. AUTO routing), then process.
    state = await chain._resolve_strategy(
        {"query": "What does the Vendor owe the Buyer?", "search_strategy": strategy}
    )
    return await chain._process_query_step(state)


@pytest.mark.parametrize(
    "strategy",
    [
        SearchStrategy.SIMPLE,
        SearchStrategy.GLOBAL,
        SearchStrategy.DRIFT,
        SearchStrategy.MIX,
        SearchStrategy.HYBRID,
        SearchStrategy.NAIVE,
    ],
)
async def test_no_entity_extraction_when_strategy_ignores_entity_focus(
    same_language_config: Config, strategy: SearchStrategy
) -> None:
    factory = _FakeFactory()
    processed = await _run_query_side(
        _chain_with(same_language_config, factory), strategy
    )
    assert factory.counts[EntityExtractionPrompt] == 0
    assert processed.entities == []


async def test_entity_extraction_kept_for_entity_focus_consumers(
    same_language_config: Config,
) -> None:
    # Local seeds its graph expansion from entity_focus.
    factory = _FakeFactory()
    processed = await _run_query_side(
        _chain_with(same_language_config, factory), SearchStrategy.LOCAL
    )
    assert factory.counts[EntityExtractionPrompt] == 1
    assert factory.counts[KeywordsExtractionPrompt] == 0
    assert processed.entities == ["Vendor", "Buyer"]


async def test_naive_makes_no_query_side_llm_call(
    same_language_config: Config,
) -> None:
    factory = _FakeFactory()
    processed = await _run_query_side(
        _chain_with(same_language_config, factory), SearchStrategy.NAIVE
    )
    assert factory.calls == []
    assert processed.hl_keywords == []
    assert processed.ll_keywords == []


@pytest.mark.parametrize("strategy", [SearchStrategy.MIX, SearchStrategy.HYBRID])
async def test_mix_hybrid_still_extract_keywords(
    same_language_config: Config, strategy: SearchStrategy
) -> None:
    factory = _FakeFactory()
    processed = await _run_query_side(
        _chain_with(same_language_config, factory), strategy
    )
    assert factory.counts[KeywordsExtractionPrompt] == 1
    assert processed.hl_keywords == ["supply terms"]
    assert processed.ll_keywords == ["Vendor"]


async def test_keywords_run_alongside_translation(config: Config) -> None:
    # The keyword prompt writes target-language keywords itself, so it does
    # not wait for the translation: both read the user's question.
    config.processing.translation.source_language = "ja"
    config.processing.translation.target_language = "en"
    factory = _FakeFactory(translation="What does the Vendor owe the Buyer?")
    chain = _chain_with(config, factory)
    processed = await chain._process_query_step(
        {"query": "ベンダーは何を負うか", "resolved_strategy": SearchStrategy.HYBRID}
    )
    keyword_inputs = [i for cls, i in factory.calls if cls is KeywordsExtractionPrompt]
    assert keyword_inputs == [
        {"query": "ベンダーは何を負うか", "target_language": "English"}
    ]
    assert processed.final_query == "What does the Vendor owe the Buyer?"
    assert processed.ll_keywords == ["Vendor"]


@pytest.mark.parametrize(
    ("requested", "expected"),
    [(None, "English"), ("ko", "Korean"), ("JA", "Japanese"), ("Klingon", "Klingon")],
)
async def test_prompts_get_language_names_not_codes(
    same_language_config: Config, requested: str | None, expected: str
) -> None:
    # A LanguageCode formats as "LanguageCode.EN" in a prompt template.
    factory = _FakeFactory(translation="translated")
    chain = _chain_with(same_language_config, factory)
    await chain._process_query_step(
        {
            # An English question (one of undecided language is not translated).
            "query": "What does the vendor owe?",
            "target_language": requested,
            "resolved_strategy": SearchStrategy.LOCAL,
        }
    )
    languages = {cls: inputs["target_language"] for cls, inputs in factory.calls}
    # The translation goes into the requested language; the entities are
    # extracted in the index language (English here) whatever it is.
    assert languages.get(TranslationPrompt, expected) == expected
    assert (TranslationPrompt in languages) is (requested is not None)
    assert languages[EntityExtractionPrompt] == "English"


async def test_an_unreadable_keyword_answer_degrades_without_ignore_errors(
    same_language_config: Config,
) -> None:
    # An answer still unreadable after the repair is a recorded degradation
    # (rv8 retrieval M3), as upstream LightRAG searches without keywords.
    factory = _FakeFactory()
    factory.outputs[KeywordsExtractionPrompt] = "not json"
    chain = _chain_with(same_language_config, factory)
    chain.ignore_errors = False
    with degradation_scope() as ledger:
        processed = await chain._process_query_step(
            {"query": "q", "resolved_strategy": SearchStrategy.MIX}
        )
    assert processed.hl_keywords == processed.ll_keywords == []
    assert [e.step for e in ledger.entries] == ["keyword_extraction"]


async def test_auto_routed_to_local_extracts_entities(
    same_language_config: Config,
) -> None:
    factory = _FakeFactory(route="local")
    processed = await _run_query_side(
        _chain_with(same_language_config, factory), SearchStrategy.AUTO
    )
    assert factory.counts[StrategySelectionPrompt] == 1
    assert factory.counts[EntityExtractionPrompt] == 1
    assert processed.entities == ["Vendor", "Buyer"]


async def test_auto_router_is_told_the_routable_strategies(
    same_language_config: Config,
) -> None:
    factory = _FakeFactory(route="mix")
    await _run_query_side(
        _chain_with(same_language_config, factory), SearchStrategy.AUTO
    )
    route_inputs = [i for cls, i in factory.calls if cls is StrategySelectionPrompt]
    assert route_inputs and route_inputs[0]["strategies"] == (
        "local, mix, global, iterative"
    )
    # The guide describes exactly the routable set, in its order.
    guide = route_inputs[0]["strategy_descriptions"]
    headings = re.findall(r"^\d+\. (\w+) SEARCH$", guide, re.MULTILINE)
    assert headings == ["LOCAL", "MIX", "GLOBAL", "ITERATIVE"]
    assert "SIMPLE" not in guide
    # iterative's entry names its default base, ppr, which is not routable.
    assert "Method: A ppr search (the relationships and passages" in guide
    # Routed to mix -> the LightRAG keyword extraction runs.
    assert factory.counts[KeywordsExtractionPrompt] == 1


async def test_auto_routed_to_global_skips_entities(
    same_language_config: Config,
) -> None:
    factory = _FakeFactory(route="global")
    processed = await _run_query_side(
        _chain_with(same_language_config, factory), SearchStrategy.AUTO
    )
    assert factory.counts[StrategySelectionPrompt] == 1
    assert factory.counts[EntityExtractionPrompt] == 0
    assert processed.entities == []


async def test_entity_focus_order_is_deterministic(config: Config) -> None:
    chain = GraphRAGChain(config=config)
    captured: dict[str, Any] = {}

    class _Strategy:
        async def asearch(self, query: Any, config=None) -> SearchResult:
            captured["query"] = query
            return SearchResult(
                query=query,
                results=[],
                total_results=0,
                search_strategy="fake",
                processing_time=0.0,
            )

    chain._get_strategy_instance = lambda _s: _Strategy()  # type: ignore[assignment]
    await chain._search_step(
        {
            "resolved_strategy": SearchStrategy.LOCAL,
            "top_k": 10,
            "retrieval_multiplier": 1,
            "held_artifacts": frozenset(),
            "processed_query": ProcessedQuery(
                original_query="q",
                final_query="q",
                entities=["Vendor", "Buyer", "Warehouse", "Vendor"],
            ),
        }
    )
    assert captured["query"].entity_focus == ["Vendor", "Buyer", "Warehouse"]


async def test_no_entity_focus_for_strategies_that_do_not_read_it(
    config: Config,
) -> None:
    # Extracted entities reach only a strategy that declares the input.
    chain = GraphRAGChain(config=config)
    captured: dict[str, Any] = {}

    class _Strategy:
        async def asearch(self, query: Any, config=None) -> SearchResult:
            captured["query"] = query
            return SearchResult(
                query=query,
                results=[],
                total_results=0,
                search_strategy="fake",
                processing_time=0.0,
            )

    chain._get_strategy_instance = lambda _s: _Strategy()  # type: ignore[assignment]
    await chain._search_step(
        {
            "resolved_strategy": SearchStrategy.DRIFT,
            "top_k": 10,
            "retrieval_multiplier": 1,
            "held_artifacts": frozenset(),
            "processed_query": ProcessedQuery(
                original_query="q", final_query="q", entities=["Carrier"]
            ),
        }
    )
    assert captured["query"].entity_focus == []


async def test_callers_callbacks_reach_the_query_llms_and_the_strategy(
    config: Config,
) -> None:
    # Passed explicitly, not left to implicit contextvar propagation, so the
    # nested calls are traced under the caller's run on every Python version.
    handler = BaseCallbackHandler()
    factory = _FakeFactory(route="mix", translation="translated")
    chain = GraphRAGChain(config=config)
    # No store here: the namespace counts as found (_arequire_namespace).
    chain._present_namespaces.add("default")
    chain._get_chain_for_prompt = factory.get_chain  # type: ignore[assignment]
    strategy_configs: list[Any] = []

    class _Strategy:
        retrievers: dict[str, Any] = {}

        async def asearch(self, query: SearchQuery, config=None) -> SearchResult:
            strategy_configs.append(config)
            return SearchResult(
                query=query,
                results=[],
                total_results=0,
                search_strategy="mix",
                processing_time=0.0,
            )

    chain._get_strategy_instance = lambda _s: _Strategy()  # type: ignore[assignment]

    await chain.ainvoke(
        RAGInput(
            query="What does the Vendor owe?",
            search_strategy="auto",
            # A language the query is not written in: the translation runs.
            target_language="Korean",
        ),
        {"callbacks": [handler]},
    )

    llm_configs = [c for ch in factory.chains for c in ch.configs]
    # The entity extraction is auto's speculative one (search.
    # auto_speculative_extraction), started alongside the router for local.
    assert {cls for cls, _ in factory.calls} == {
        StrategySelectionPrompt,
        TranslationPrompt,
        KeywordsExtractionPrompt,
        EntityExtractionPrompt,
    }
    for received in [*llm_configs, *strategy_configs]:
        manager = received["callbacks"]
        assert handler in manager.handlers
        assert manager.parent_run_id is not None  # nested under the chain run
