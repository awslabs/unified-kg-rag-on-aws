# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Unit tests for GraphRAGChain parsing + state-graph node helpers (AWS-free).

Covers the ``RAGInput``/``RAGOutput``/``ProcessedQuery`` model boundaries,
``_prepare_invoke`` conversation-id handling, the LightRAG mode predicate, and
the synchronous output-formatting nodes. Does NOT duplicate the strategy/
retriever dispatch in ``test_rag_chain_dispatch`` or the router parsing already
asserted elsewhere.
"""

from __future__ import annotations

import pytest
from langchain_core.exceptions import OutputParserException
from langchain_core.runnables import RunnableLambda
from pydantic import ValidationError

import unified_kg_rag.adapters.search_strategies  # noqa: F401  (registers strategies)
from tests.fixtures.fakes.chat_models import ScriptedLLMFactory
from unified_kg_rag.adapters.retrieval.base import (
    current_ledger,
    degradation_scope,
    record_degradation,
)
from unified_kg_rag.adapters.retrieval.token_manager import EMPTY_CONTEXT_PLACEHOLDER
from unified_kg_rag.application.retrieval import query_processing
from unified_kg_rag.application.retrieval.rag_chain import (
    GraphRAGChain,
    ProcessedQuery,
    RAGInput,
    RAGOutput,
    SearchOutput,
)
from unified_kg_rag.domain.models import (
    Config,
    RetrievalResult,
    SearchQuery,
    SearchResult,
    SearchStrategy,
    SectionType,
)
from unified_kg_rag.domain.retrieval.degradation import DegradationStep

pytestmark = pytest.mark.unit


# --- query translation: a JSON answer or the sentinel -------------------


def _fixing(chain: GraphRAGChain, fixed: str = "still not JSON") -> GraphRAGChain:
    """``chain`` with an output fixer that answers ``fixed``."""
    chain.factory = ScriptedLLMFactory(lambda _system, _human: fixed)
    return chain


@pytest.mark.parametrize(
    ("answer", "expected"),
    [
        ('{"translation": "Tell me about Oda Nobunaga"}', "Tell me about Oda Nobunaga"),
        # Other families' JSON.
        (
            "{'translation': 'The relationship between X and Y'}",
            "The relationship between X and Y",
        ),
        # The sentinel, written alone or in the object: no refusal phrase list.
        ("[CANNOT_TRANSLATE]", None),
        ('{"translation": "[CANNOT_TRANSLATE]"}', None),
        ('{"translation": "  "}', None),
    ],
)
async def test_a_translation_is_its_json_or_none(
    config: Config, answer: str, expected: str | None
) -> None:
    chain = _fixing(GraphRAGChain(config=config))
    chain._get_chain_for_prompt = lambda *a, **k: _FakeRewriter(answer)  # type: ignore[assignment]
    assert (
        await query_processing.translate_query(chain, "오다 노부나가", "English", None)
        == expected
    )


@pytest.mark.parametrize(
    "prose",
    [
        "I notice the text you provided is already in English.",
        "죄송하지만 번역할 수 없습니다.",
        "Je ne peux pas traduire cette demande.",
    ],
)
async def test_a_translation_answered_in_prose_is_repaired_or_degraded(
    config: Config, prose: str
) -> None:
    # The fixer is told a refusal is the sentinel.
    chain = _fixing(
        GraphRAGChain(config=config), '{"translation": "[CANNOT_TRANSLATE]"}'
    )
    chain._get_chain_for_prompt = lambda *a, **k: _FakeRewriter(prose)  # type: ignore[assignment]
    assert await query_processing.translate_query(chain, "q", "English", None) is None
    # A fixer that cannot repair it raises; process_query marks it degraded.
    chain = _fixing(GraphRAGChain(config=config))
    chain._get_chain_for_prompt = lambda *a, **k: _FakeRewriter(prose)  # type: ignore[assignment]
    with pytest.raises(OutputParserException):
        await query_processing.translate_query(chain, "q", "English", None)


# --- RAGInput / ProcessedQuery / RAGOutput boundaries --------------------


def test_rag_input_defaults() -> None:
    ri = RAGInput(query="hello")
    assert ri.search_strategy == SearchStrategy.AUTO
    assert ri.top_k == 10
    assert ri.use_memory is False
    assert ri.enable_query_processing is True
    assert ri.conversation_id is None


@pytest.mark.parametrize(
    "field", [{"top_k": 0}, {"retrieval_multiplier": 0}, {"max_tokens": -5}]
)
@pytest.mark.parametrize("model", [RAGInput, SearchQuery])
def test_query_sizes_must_be_positive(model, field: dict) -> None:
    # 0 results, a 0x depth or a negative budget are not a query.
    with pytest.raises(ValidationError):
        model(query="q", **field)


def test_rag_input_composes_decomposed_hangul() -> None:
    # Indexed text is NFC; an NFD query ("보증", conjoining jamo) must match it.
    nfd = "\u1107\u1169\u110c\u1173\u11bc"
    assert RAGInput(query=nfd).query == "보증"
    assert RAGInput(query="ＡＢＣ").query == "ＡＢＣ"  # NFC, not NFKC


def test_processed_query_defaults_empty_keyword_lists() -> None:
    pq = ProcessedQuery(original_query="q", final_query="q")
    assert pq.entities == []
    assert pq.hl_keywords == []
    assert pq.ll_keywords == []
    assert pq.translated_query is None


# --- _prepare_invoke -----------------------------------------------------


def test_prepare_invoke_assigns_conversation_id_when_memory_on() -> None:
    ri = RAGInput(query="q", use_memory=True)
    rag_input, input_dict = GraphRAGChain._prepare_invoke(ri)
    assert rag_input.conversation_id is not None
    assert input_dict["conversation_id"] == rag_input.conversation_id
    assert "start_time" in input_dict


def test_prepare_invoke_keeps_existing_conversation_id() -> None:
    ri = RAGInput(query="q", use_memory=True, conversation_id="conv-1")
    rag_input, _ = GraphRAGChain._prepare_invoke(ri)
    assert rag_input.conversation_id == "conv-1"


def test_prepare_invoke_no_conversation_id_without_memory() -> None:
    ri = RAGInput(query="q", use_memory=False)
    rag_input, _ = GraphRAGChain._prepare_invoke(ri)
    assert rag_input.conversation_id is None


def test_prepare_invoke_accepts_dict_input() -> None:
    rag_input, input_dict = GraphRAGChain._prepare_invoke({"query": "from-dict"})
    assert isinstance(rag_input, RAGInput)
    assert rag_input.query == "from-dict"
    assert input_dict["query"] == "from-dict"


# --- _format_output_step / _format_search_output_step --------------------


def _search_result() -> SearchResult:
    return SearchResult(
        query=SearchQuery(query="q"),
        results=[
            RetrievalResult(
                content="c1",
                score=0.9,
                source="doc-1",
                retriever_type=SectionType.TEXT,
                metadata={"k": "v"},
            )
        ],
        total_results=1,
        search_strategy="pending",
        processing_time=0.0,
        metadata={"extra": 1},
    )


def test_format_output_step_builds_rag_output() -> None:
    state = {
        "search_results": _search_result(),
        "resolved_strategy": SearchStrategy.LOCAL,
        "start_time": 0.0,
        "answer": "the answer",
        "conversation_id": "conv-9",
        "processed_query": ProcessedQuery(original_query="q", final_query="q"),
    }
    out = GraphRAGChain._format_output_step(state)
    assert isinstance(out, RAGOutput)
    assert out.answer == "the answer"
    assert out.conversation_id == "conv-9"
    # search_strategy is stamped from the resolved strategy.
    assert out.search_results.search_strategy == SearchStrategy.LOCAL.value
    assert out.metadata["search_strategy"] == SearchStrategy.LOCAL.value
    assert out.metadata["total_results"] == 1
    # carried-over metadata from the SearchResult is merged in.
    assert out.metadata["extra"] == 1
    # sources project content/source/score/metadata. `content` is required: a vector
    # result carries its text there and nowhere else, so dropping it left the
    # highest-scoring sources with no text for RAGAS / recall scoring to match on.
    assert out.sources[0]["source"] == "doc-1"
    assert out.sources[0]["content"] == "c1"
    # The budget-truncation flag lives in metadata; the four keys stay.
    assert set(out.sources[0].keys()) == {"content", "source", "score", "metadata"}
    assert out.sources[0]["metadata"]["truncated"] is False
    # retriever_type / chunk_id stay out — the projection is still explicit, not a
    # full model_dump.
    assert "retriever_type" not in out.sources[0]


def test_format_output_step_excludes_synthesized_results_from_sources() -> None:
    # The global map-reduce summary stays in the search results (and thus the
    # answer context) but is LLM output, so it must not be reported as a source.
    sr = _search_result()
    sr.results.insert(
        0,
        RetrievalResult(
            content="summary of the reports",
            score=1.0,
            source="synthesized_summary",
            retriever_type="general",
            metadata={"synthesized": True},
        ),
    )
    state = {
        "search_results": sr,
        "resolved_strategy": SearchStrategy.GLOBAL,
        "start_time": 0.0,
        "answer": "the answer",
        "processed_query": ProcessedQuery(original_query="q", final_query="q"),
    }
    out = GraphRAGChain._format_output_step(state)
    assert [s["source"] for s in out.sources] == ["doc-1"]
    assert len(out.search_results.results) == 2


def test_format_search_output_step_returns_a_search_output() -> None:
    state = {
        "search_results": _search_result(),
        "resolved_strategy": SearchStrategy.GLOBAL,
        "top_k": 10,
        "retrieval_multiplier": 1,
        "start_time": 0.0,
        "processed_query": ProcessedQuery(original_query="q", final_query="q"),
    }
    out = GraphRAGChain._format_search_output_step(state)
    assert isinstance(out, SearchOutput)
    assert out.search_results.search_strategy == SearchStrategy.GLOBAL.value
    assert out.metadata["total_results"] == 1
    assert out.processed_query.original_query == "q"


def test_a_cut_search_output_carries_its_groups_counts_before_the_cut() -> None:
    # R4B-4: a later cut of the returned results (the MCP response cap)
    # apportions on these, so it equals the search's own cut to its size.
    # R5B-4: they rode in the output's metadata, so run-rag --mode search
    # printed them (its panel, and twice in its JSON) with no contract;
    # they are an internal carrier, never serialized.
    sr = _search_result()
    sr.results = [
        RetrievalResult(
            content=f"c{i}",
            score=1.0 - 0.01 * i,
            source=f"doc-{i}",
            retriever_type=SectionType.TEXT if i < 6 else SectionType.ENTITY,
            metadata={"reranked": True} if i < 6 else {},
        )
        for i in range(9)
    ]
    state = {
        "search_results": sr,
        "resolved_strategy": SearchStrategy.LOCAL,
        "retrieval_multiplier": 1,
        "start_time": 0.0,
        "top_k": 4,
        "processed_query": ProcessedQuery(original_query="q", final_query="q"),
    }
    out = GraphRAGChain._format_search_output_step(state)
    assert len(out.search_results.results) == 4
    counts = out.search_results._cut_group_counts
    assert counts == {"reranked": 6, "entity": 3}
    assert list(counts) == ["reranked", "entity"]
    dumped = out.model_dump_json()
    assert "cut_group_counts" not in dumped
    assert "cut_group_counts" not in out.metadata

    # Uncut, the results' own counts are the strategy's: none named.
    uncut = GraphRAGChain._format_search_output_step(
        {**state, "search_results": _search_result(), "top_k": 10}
    )
    assert uncut.search_results._cut_group_counts is None


# --- query processing off: the simple path --------------------------------


async def test_query_processing_off_passes_the_query_through(
    config: Config, monkeypatch
) -> None:
    chain = GraphRAGChain(config=config)

    def _no_llm(*a, **k):
        raise AssertionError("query processing off makes no LLM call")

    chain._get_chain_for_prompt = _no_llm  # type: ignore[assignment]
    # enable_query_processing=False -> the no-LLM simple path runs.
    state = await chain._route_and_process_step(
        {
            "query": "raw query",
            "enable_query_processing": False,
            "search_strategy": SearchStrategy.LOCAL,
        }
    )
    result = state["processed_query"]
    assert isinstance(result, ProcessedQuery)
    assert result.original_query == "raw query"
    assert result.final_query == "raw query"
    assert result.entities == []


# --- context building and the follow-up rewrite ----------------------------


def _ctx_state(history: str) -> dict:
    return {
        "query": "what about its price?",
        "processed_query": ProcessedQuery(original_query="q", final_query="q"),
        "search_results": _search_result(),
        "history": history,
    }


def test_context_building_returns_the_budgeted_context(config: Config) -> None:
    chain = GraphRAGChain(config=config)

    def _no_llm(*a, **k):
        raise AssertionError("context building makes no LLM call")

    chain._get_chain_for_prompt = _no_llm  # type: ignore[assignment]
    # History no longer reaches context building: it shaped the question.
    out = chain._context_building_step(_ctx_state("earlier turn"))
    assert out and out != EMPTY_CONTEXT_PLACEHOLDER


def test_context_building_empty_retrieval_answers_no_data(config: Config) -> None:
    chain = GraphRAGChain(config=config)
    state = _ctx_state("earlier turn about the Vendor")
    state["search_results"] = SearchResult(
        query=SearchQuery(query="q"),
        results=[],
        total_results=0,
        search_strategy="local",
        processing_time=0.0,
    )
    context = chain._context_building_step(state)
    assert context == EMPTY_CONTEXT_PLACEHOLDER

    answer = chain._answer_generation_step({"context": context}).invoke({})
    assert answer.startswith("I could not find relevant information")


class _FakeRewriter:
    def __init__(
        self, output: str = '{"question": "What is the price of the Widget?"}'
    ) -> None:
        self.output = output
        self.inputs: list[dict] = []

    async def ainvoke(self, inputs, config=None):
        self.inputs.append(inputs)
        return self.output


async def test_rewrite_skips_the_llm_without_history(config: Config) -> None:
    chain = GraphRAGChain(config=config)

    def _no_llm(*a, **k):
        raise AssertionError("no rewrite without history")

    chain._get_chain_for_prompt = _no_llm  # type: ignore[assignment]
    assert await chain._rewrite_query_step(_ctx_state("")) is None


async def test_rewrite_resolves_a_follow_up_from_history(config: Config) -> None:
    chain = GraphRAGChain(config=config)
    rewriter = _FakeRewriter('{"question": " What is the price of the Widget? \\n"}')
    chain._get_chain_for_prompt = lambda *a, **k: rewriter  # type: ignore[assignment]

    out = await chain._rewrite_query_step(_ctx_state("Human: Tell me about the Widget"))

    assert out == "What is the price of the Widget?"
    assert rewriter.inputs == [
        {
            "query": "what about its price?",
            "conversation_history": "Human: Tell me about the Widget",
        }
    ]


@pytest.mark.parametrize(
    ("output", "expected"),
    [
        ("   ", None),
        ('{"question": ""}', None),
        # The sentinel in any language's answer: no apology list.
        ("[CANNOT_REWRITE]", None),
        ('{"question": "[CANNOT_REWRITE]"}', None),
        # Prose the fixer cannot repair keeps the query.
        ("I'm sorry, but I can't rewrite that.", None),
        ("죄송하지만 어떤 계약을 말씀하시는 건가요?", None),
        # A question about a refusal is a question.
        (
            '{"question": "Why did the Vendor say it cannot ship?"}',
            "Why did the Vendor say it cannot ship?",
        ),
        (
            "{'question': '공급사의 지급 조건은 무엇인가요?'}",
            "공급사의 지급 조건은 무엇인가요?",
        ),
    ],
)
async def test_unusable_rewrite_keeps_the_query(
    config: Config, output: str, expected: str | None
) -> None:
    chain = _fixing(GraphRAGChain(config=config))
    chain._get_chain_for_prompt = lambda *a, **k: _FakeRewriter(output)  # type: ignore[assignment]

    assert await chain._rewrite_query_step(_ctx_state("earlier turn")) == expected


async def test_rewrite_failure_degrades_under_ignore_errors(config: Config) -> None:
    chain = GraphRAGChain(config=config)

    def _boom(*a, **k):
        raise RuntimeError("rewriter down")

    chain._get_chain_for_prompt = _boom  # type: ignore[assignment]
    with pytest.raises(RuntimeError):
        await chain._rewrite_query_step(_ctx_state("earlier turn"))
    chain.ignore_errors = True
    assert await chain._rewrite_query_step(_ctx_state("earlier turn")) is None


async def test_follow_up_is_searched_and_answered_as_the_standalone_question(
    config: Config, mocker
) -> None:
    chain = GraphRAGChain(config=config)
    # No store here: the namespace counts as found (_arequire_namespace).
    chain._present_namespaces.add("default")
    rewriter = _FakeRewriter()
    answers: list[dict] = []

    def _answer(inputs: dict) -> str:
        answers.append(inputs)
        return "It costs 10."

    def _chain_for(prompt_class, *a, **k):
        if prompt_class.__name__ == "QueryRewritePrompt":
            return rewriter
        return RunnableLambda(_answer)

    chain._get_chain_for_prompt = _chain_for  # type: ignore[assignment]
    mocker.patch.object(
        chain.memory_manager,
        "load_history",
        mocker.AsyncMock(return_value="Human: Tell me about the Widget"),
    )
    mocker.patch.object(chain.memory_manager, "add_turn", mocker.AsyncMock())
    searched: list[str] = []

    async def _search(state, config=None):
        searched.append(state["processed_query"].final_query)
        return _search_result()

    mocker.patch.object(chain, "_search_step", _search)
    chain.chain = chain._build_chain()

    output = await chain.ainvoke(
        {
            "query": "what about its price?",
            "search_strategy": "simple",
            "use_memory": True,
            "conversation_id": "c-1",
            "enable_query_processing": False,
        }
    )

    assert searched == ["What is the price of the Widget?"]
    assert answers[0]["query"] == "What is the price of the Widget?"
    assert output.processed_query.original_query == "what about its price?"
    assert output.processed_query.standalone_query == (
        "What is the price of the Widget?"
    )


# --- _load_memory_step ---------------------------------------------------


async def test_load_memory_step_skips_without_memory(config: Config) -> None:
    chain = GraphRAGChain(config=config)
    state = {"use_memory": False}
    out = await chain._load_memory_step(state)
    assert out["history"] == ""


async def test_load_memory_step_skips_without_conversation_id(config: Config) -> None:
    chain = GraphRAGChain(config=config)
    state = {"use_memory": True, "conversation_id": None}
    out = await chain._load_memory_step(state)
    assert out["history"] == ""


# --- _resolve_strategy ---------------------------------------------------


async def test_resolve_strategy_passthrough_for_explicit_strategy(
    config: Config,
) -> None:
    chain = GraphRAGChain(config=config)
    state = {"search_strategy": SearchStrategy.GLOBAL, "query": "q"}
    out = await chain._resolve_strategy(state)
    # Non-AUTO strategy resolves to itself without invoking the router LLM.
    assert out["resolved_strategy"] == SearchStrategy.GLOBAL


async def test_resolve_strategy_auto_falls_back_to_local_on_error(
    config: Config, mocker
) -> None:
    chain = GraphRAGChain(config=config)
    chain.ignore_errors = True
    # Make the router construction/invocation blow up -> graceful LOCAL fallback.
    mocker.patch.object(
        chain, "_get_chain_for_prompt", side_effect=RuntimeError("no bedrock")
    )
    state = {"search_strategy": SearchStrategy.AUTO, "query": "q"}
    out = await chain._resolve_strategy(state)
    assert out["resolved_strategy"] == SearchStrategy.LOCAL


async def test_resolve_strategy_auto_raises_on_router_error_by_default(
    config: Config, mocker
) -> None:
    # processing.ignore_errors defaults to False: a failed router must surface,
    # not silently answer with the fallback strategy.
    chain = GraphRAGChain(config=config)
    assert chain.ignore_errors is False
    mocker.patch.object(
        chain, "_get_chain_for_prompt", side_effect=RuntimeError("no bedrock")
    )
    state = {"search_strategy": SearchStrategy.AUTO, "query": "q"}
    with pytest.raises(RuntimeError, match="no bedrock"):
        await chain._resolve_strategy(state)


def test_a_degraded_query_processing_step_marks_the_output() -> None:
    state = {
        "search_results": _search_result(),
        "resolved_strategy": SearchStrategy.LOCAL,
        "start_time": 0.0,
        "answer": "the answer",
        "processed_query": ProcessedQuery(original_query="q", final_query="q"),
    }
    # The query's ledger is the one channel (rv8: ProcessedQuery had its own
    # degraded_error besides it).
    with degradation_scope():
        record_degradation(
            DegradationStep.QUERY_PROCESSING, "searched as is", RuntimeError("x")
        )
        out = GraphRAGChain._format_output_step(state)
    assert out.metadata["degraded_error"] == "RuntimeError"
    assert [d["step"] for d in out.metadata["degraded"]] == ["query_processing"]
    assert "degraded_error" not in ProcessedQuery.model_fields
    # A strategy's own absorbed failure is the one reported.
    sr = _search_result()
    sr.metadata["degraded_error"] = "ThrottlingException"
    out = GraphRAGChain._format_output_step({**state, "search_results": sr})
    assert out.metadata["degraded_error"] == "ThrottlingException"
    assert "degraded_error" not in GraphRAGChain._format_output_step(state).metadata


async def test_the_composed_runnable_opens_a_ledger_its_steps_record_into() -> None:
    # A caller driving GraphRAGChain.chain without ainvoke has no query
    # scope: the composed runnable opens the ledger its last step reads.
    from langchain_core.runnables import RunnableLambda

    from unified_kg_rag.application.retrieval.rag_chain import _Ledgered

    def degrade(state: dict) -> dict:
        record_degradation(DegradationStep.TRANSLATION, "untranslated", "Boom")
        return state

    def report(state: dict) -> dict:
        ledger = current_ledger()
        return {**state, "reported": ledger.metadata() if ledger else None}

    runnable = _Ledgered(RunnableLambda(degrade) | RunnableLambda(report))
    out = await runnable.ainvoke({})
    assert out["reported"]["degraded_error"] == "Boom"
    # Within a query it records into the query's ledger.
    with degradation_scope() as query:
        await runnable.ainvoke({})
    assert [e.step for e in query.entries] == ["translation"]
    assert current_ledger() is None
