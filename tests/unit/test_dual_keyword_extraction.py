# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Unit tests for LightRAG dual-keyword JSON parsing and mode detection (M3)."""

from __future__ import annotations

import pytest

from tests.fixtures.fakes.chat_models import ScriptedLLMFactory
from unified_kg_rag.adapters.retrieval.strategy_registry import (
    QueryInput,
    get_strategy_spec,
)
from unified_kg_rag.adapters.search_strategies.lightrag_search import (
    LightRAGSearchStrategy,
)
from unified_kg_rag.application.retrieval import query_processing
from unified_kg_rag.application.retrieval.rag_chain import (
    GraphRAGChain,
    ProcessedQuery,
)
from unified_kg_rag.domain.models import (
    Config,
    IndexArtifact,
    SearchQuery,
    SearchResult,
    SearchStrategy,
    SearchType,
)
from unified_kg_rag.shared import LanguageModelError

pytestmark = pytest.mark.unit


class _StubChain:
    """Stands in for a setup_chain Runnable, returning a canned LLM output."""

    def __init__(self, output: str) -> None:
        self._output = output

    async def ainvoke(self, _inputs: dict, config=None) -> str:
        return self._output


class TestRegisteredQueryInputs:
    """Query-side extractions are declared on the strategy registration."""

    @pytest.mark.parametrize(
        ("strategy", "expected"),
        [
            (SearchStrategy.LOCAL, {QueryInput.ENTITIES}),
            (SearchStrategy.DRIFT, set()),
            (SearchStrategy.MIX, {QueryInput.DUAL_KEYWORDS}),
            (SearchStrategy.HYBRID, {QueryInput.DUAL_KEYWORDS}),
            (SearchStrategy.NAIVE, set()),
            (SearchStrategy.GLOBAL, set()),
            (SearchStrategy.SIMPLE, set()),
        ],
    )
    def test_query_inputs(
        self, strategy: SearchStrategy, expected: set[QueryInput]
    ) -> None:
        assert get_strategy_spec(strategy).query_inputs == expected
        state = {"resolved_strategy": strategy}
        assert query_processing.needs_query_entities(state, Config()) is (
            QueryInput.ENTITIES in expected
        )
        assert query_processing.needs_dual_keywords(state, Config()) is (
            QueryInput.DUAL_KEYWORDS in expected
        )

    def test_unresolved_strategy_extracts_entities_only(self) -> None:
        assert query_processing.needs_query_entities({}, Config()) is True
        assert query_processing.needs_dual_keywords({}, Config()) is False


@pytest.fixture
def chain(config: Config) -> GraphRAGChain:
    chain = GraphRAGChain(config=config)
    # The output fixer's model: it cannot repair what it is shown.
    chain.factory = ScriptedLLMFactory(lambda _system, _human: "still not JSON")
    return chain


class TestExtractDualKeywords:
    async def test_maps_and_coerces(
        self, chain: GraphRAGChain, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(
            chain,
            "_get_chain_for_prompt",
            lambda *a, **k: _StubChain(
                '{"high_level_keywords": ["theme", ""], "low_level_keywords": ["Alice"]}'
            ),
        )
        hl, ll = await query_processing.extract_dual_keywords(chain, "q", "English")
        assert hl == ["theme"]  # falsy "" filtered out
        assert ll == ["Alice"]

    async def test_a_self_corrected_answer_reads_the_final_keywords(
        self, chain: GraphRAGChain, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Before, strict parsing failed the whole mix/hybrid query with
        # "Extra data": the two objects were parsed as one.
        from tests.fixtures.self_corrected_outputs import (
            FINAL_KEYWORDS,
            KEYWORDS_SELF_CORRECTED,
        )

        chain.ignore_errors = False
        monkeypatch.setattr(
            chain,
            "_get_chain_for_prompt",
            lambda *a, **k: _StubChain(KEYWORDS_SELF_CORRECTED),
        )
        hl, ll = await query_processing.extract_dual_keywords(chain, "q", "English")
        assert (hl, ll) == (
            FINAL_KEYWORDS["high_level_keywords"],
            FINAL_KEYWORDS["low_level_keywords"],
        )

    @pytest.mark.parametrize(
        "suffix",
        [
            '\nAn object of this shape: {"format": "json"}',
            '\n\n{"high_level_keywords": [',
        ],
        ids=["example-after", "cut-off-correction"],
    )
    async def test_an_example_or_cut_off_object_is_not_the_answer(
        self, chain: GraphRAGChain, monkeypatch: pytest.MonkeyPatch, suffix: str
    ) -> None:
        # An example after the answer does not replace it; a correction cut
        # off fails the extraction rather than reading the superseded one.
        chain.ignore_errors = False
        answer = '{"high_level_keywords": ["theme"], "low_level_keywords": ["Alice"]}'
        monkeypatch.setattr(
            chain,
            "_get_chain_for_prompt",
            lambda *a, **k: _StubChain(answer + suffix),
        )
        if "format" in suffix:
            assert await query_processing.extract_dual_keywords(
                chain, "q", "English"
            ) == (
                ["theme"],
                ["Alice"],
            )
        else:
            keywords = await query_processing.extract_dual_keywords(
                chain, "q", "English"
            )
            assert isinstance(keywords, query_processing.AbsorbedKeywordFailure)
            assert keywords == ([], [])

    async def test_ignore_errors_returns_empty(
        self, chain: GraphRAGChain, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        chain.ignore_errors = True
        monkeypatch.setattr(
            chain,
            "_get_chain_for_prompt",
            lambda *a, **k: _StubChain("not json"),
        )
        assert await query_processing.extract_dual_keywords(chain, "q", "English") == (
            [],
            [],
        )

    async def test_an_unreadable_answer_degrades_when_not_ignoring(
        self, chain: GraphRAGChain, monkeypatch: pytest.MonkeyPatch, mocker
    ) -> None:
        # Regression (rv8 retrieval M3): an answer unreadable after the one
        # repair failed the whole mix/hybrid/iterative query; upstream
        # LightRAG (_parse_keywords_payload) returns empty lists and goes
        # on. It is a recorded degradation, under ignore_errors=False too.
        chain.ignore_errors = False
        monkeypatch.setattr(
            chain,
            "_get_chain_for_prompt",
            lambda *a, **k: _StubChain("not json"),
        )
        logger = mocker.patch.object(query_processing, "logger")
        keywords = await query_processing.extract_dual_keywords(chain, "q", "English")
        assert isinstance(keywords, query_processing.AbsorbedKeywordFailure)
        assert keywords == ([], []) and keywords.error_type == "OutputParserException"
        assert "unreadable" in keywords.reason
        # The warning names the model role that answered, and claims no
        # raw-query search (rv9 query M2: the strategy's gate decides it).
        args = logger.warning.call_args.args
        assert "entity_extraction" in args and "without keywords" in args[0]
        assert "raw query" not in args[0]

    @pytest.mark.parametrize(
        "raw",
        [
            '{"high_level_keywords": "theme", "low_level_keywords": ["Alice"]}',
            '{"high_level_keywords": null, "low_level_keywords": ["Alice"]}',
            '{"high_level_keywords": [1, {"k": 2}], "low_level_keywords": []}',
            '["theme", "Alice"]',
            "{}",
        ],
    )
    async def test_wrong_shape_degrades_when_not_ignoring(
        self, chain: GraphRAGChain, monkeypatch: pytest.MonkeyPatch, raw: str
    ) -> None:
        chain.ignore_errors = False
        monkeypatch.setattr(
            chain, "_get_chain_for_prompt", lambda *a, **k: _StubChain(raw)
        )
        keywords = await query_processing.extract_dual_keywords(chain, "q", "English")
        assert isinstance(keywords, query_processing.AbsorbedKeywordFailure)
        assert keywords.error_type in {"LanguageModelError", "OutputParserException"}

    async def test_wrong_shape_degrades_to_empty_when_ignoring(
        self, chain: GraphRAGChain, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # A bare string must never be split into single-character keywords.
        chain.ignore_errors = True
        monkeypatch.setattr(
            chain,
            "_get_chain_for_prompt",
            lambda *a, **k: _StubChain(
                '{"high_level_keywords": "theme", "low_level_keywords": ["Alice"]}'
            ),
        )
        assert await query_processing.extract_dual_keywords(chain, "q", "English") == (
            [],
            [],
        )

    async def test_numeric_keywords_are_kept_as_text(
        self, chain: GraphRAGChain, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # A year or a quantity is a legitimate keyword; the model emits it as a
        # JSON number, which must not fail the query.
        chain.ignore_errors = False
        monkeypatch.setattr(
            chain,
            "_get_chain_for_prompt",
            lambda *a, **k: _StubChain(
                '{"high_level_keywords": [2024, "Acme"], '
                '"low_level_keywords": [3.5, "Vendor"]}'
            ),
        )
        assert await query_processing.extract_dual_keywords(chain, "q", "English") == (
            ["2024", "Acme"],
            ["3.5", "Vendor"],
        )

    @pytest.mark.parametrize("item", ["null", "true", '["x"]', '{"k": 1}'])
    async def test_non_scalar_keyword_degrades(
        self, chain: GraphRAGChain, monkeypatch: pytest.MonkeyPatch, item: str
    ) -> None:
        chain.ignore_errors = False
        monkeypatch.setattr(
            chain,
            "_get_chain_for_prompt",
            lambda *a, **k: _StubChain(
                f'{{"high_level_keywords": ["Acme", {item}], "low_level_keywords": []}}'
            ),
        )
        keywords = await query_processing.extract_dual_keywords(chain, "q", "English")
        assert isinstance(keywords, query_processing.AbsorbedKeywordFailure)

    async def test_missing_level_is_empty(
        self, chain: GraphRAGChain, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        chain.ignore_errors = False
        monkeypatch.setattr(
            chain,
            "_get_chain_for_prompt",
            lambda *a, **k: _StubChain('{"low_level_keywords": ["Alice"]}'),
        )
        assert await query_processing.extract_dual_keywords(chain, "q", "English") == (
            [],
            ["Alice"],
        )

    async def test_ignored_failure_keeps_model_output_out_of_warnings(
        self, chain: GraphRAGChain, monkeypatch: pytest.MonkeyPatch, mocker
    ) -> None:
        # A parse error can quote the model's answer; that stays at DEBUG.
        class _Failing:
            async def ainvoke(self, _inputs: dict, config=None) -> str:
                raise LanguageModelError("bad payload: Vendor owes Buyer 42")

        chain.ignore_errors = True
        monkeypatch.setattr(chain, "_get_chain_for_prompt", lambda *a, **k: _Failing())
        logger = mocker.patch.object(query_processing, "logger")
        assert await query_processing.extract_dual_keywords(chain, "q", "English") == (
            [],
            [],
        )
        logger.warning.assert_called_once_with(
            "Dual-keyword extraction failed: %s", "LanguageModelError"
        )
        assert any(
            "Vendor owes Buyer" in str(call.args[1:])
            for call in logger.debug.call_args_list
        )


class TestSearchStepThreading:
    async def test_lightrag_mode_threaded_into_search_query(
        self, chain: GraphRAGChain, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        captured: dict = {}

        class _Strategy:
            async def asearch(self, query: SearchQuery, config=None):
                captured["query"] = query
                return SearchResult(
                    query=query,
                    results=[],
                    total_results=0,
                    search_strategy="fake",
                    processing_time=0.0,
                )

        monkeypatch.setattr(chain, "_get_strategy_instance", lambda _s: _Strategy())
        state = {
            "resolved_strategy": SearchStrategy.HYBRID,
            "top_k": 10,
            "retrieval_multiplier": 1,
            "held_artifacts": {IndexArtifact.ENTITIES},
            "processed_query": ProcessedQuery(
                original_query="q",
                final_query="q",
                hl_keywords=["t"],
                ll_keywords=["e"],
            ),
            "search_type": SearchType.HYBRID,
        }
        await chain._search_step(state)
        sq = captured["query"]
        assert sq.metadata["search_strategy"] == "hybrid"
        assert sq.hl_keywords == ["t"] and sq.ll_keywords == ["e"]

    async def test_graphrag_mode_threaded_into_search_query(
        self, chain: GraphRAGChain, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        captured: dict = {}

        class _Strategy:
            async def asearch(self, query: SearchQuery, config=None):
                captured["query"] = query
                return SearchResult(
                    query=query,
                    results=[],
                    total_results=0,
                    search_strategy="fake",
                    processing_time=0.0,
                )

        monkeypatch.setattr(chain, "_get_strategy_instance", lambda _s: _Strategy())
        state = {
            "resolved_strategy": SearchStrategy.LOCAL,
            "top_k": 10,
            "retrieval_multiplier": 1,
            "held_artifacts": {IndexArtifact.ENTITIES},
            "processed_query": ProcessedQuery(original_query="q", final_query="q"),
        }
        await chain._search_step(state)
        # The mode, and the language a strategy writes its own searches in
        # (the index's: translation is off by default).
        # and what the namespace holds.
        assert captured["query"].metadata == {
            "held_artifacts": ["entities"],
            "search_strategy": "local",
            "query_language": "English",
        }


class TestLightragModeFromQuery:
    @pytest.mark.parametrize(
        ("metadata", "expected"),
        [
            ({"search_strategy": "naive"}, "naive"),
            ({"lightrag_mode": "hybrid"}, "mix"),  # the removed alias is ignored
            ({}, "mix"),
        ],
    )
    def test_mode(self, metadata: dict, expected: str) -> None:
        strategy = LightRAGSearchStrategy.__new__(LightRAGSearchStrategy)
        query = SearchQuery(query="q", metadata=metadata)
        assert strategy._mode(query) == expected
