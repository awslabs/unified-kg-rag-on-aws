# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""The MCP tools end to end on the embedded stores: no container, no AWS.

One ``backend: local`` ingest (the fake Ollama server, English, Korean and
Japanese documents) serves every test: each tool over the real chain and
the SQLite stores, the protocol through the SDK's in-memory client, and
``run-mcp-server`` as a stdio child process. Every boto3 client and Bedrock
factory is patched to fail while the index is built.
"""

from __future__ import annotations

import json
import os
import sys
import unicodedata
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import boto3
import pytest
import yaml

from tests.fixtures.extras import requires_mcp
from tests.fixtures.fakes.model_servers import FakeOllama
from tests.fixtures.served import ServedPorts
from tests.integration import test_ingestion_stages as stages
from tests.integration.test_embedded_e2e import (
    DIM,
    FakeCrossEncoder,
    _config,
    _errors,
    _ingest,
    _providers,
)
from unified_kg_rag.adapters.aws import bedrock as bedrock_module
from unified_kg_rag.adapters.aws import token_counter as token_counter_module
from unified_kg_rag.adapters.providers import Providers
from unified_kg_rag.application.cli import mcp_tools
from unified_kg_rag.application.cli.mcp_tools import KnowledgeGraphTools, describe_error
from unified_kg_rag.application.retrieval import methodology_check
from unified_kg_rag.application.retrieval.rag_chain import GraphRAGChain
from unified_kg_rag.domain.models import (
    Config,
    IndexArtifact,
    PipelineStageStatus,
    SearchStrategy,
)
from unified_kg_rag.domain.models.config import McpServerConfig
from unified_kg_rag.shared.exceptions import (
    ErrorClass,
    GraphRAGException,
    MethodologyNotIndexedError,
    masked_error_text,
)

pytestmark = pytest.mark.integration

NAMES = ("Vendor", "Buyer", "Depot", "한빛물류", "東京倉庫")
ANSWER = "Depot stores widgets for Vendor."
DOCUMENTS = {
    "contract.txt": "Vendor supplies widgets to Buyer.",
    "logistics.txt": "Depot stores widgets for Vendor.",
    "korea.txt": "한빛물류 moves widgets for Depot.",
    "japan.txt": "東京倉庫 keeps spare widgets for 한빛물류.",
}


def _respond(system: str, human: str) -> str:
    if "knowledge graph extraction expert" in system:
        return stages._extraction(stages._source_text(human), NAMES)
    if "search strategy selector" in system:
        return '{"strategy": "local"}'
    if "specialized entity extraction expert" in system:
        return "Depot, Vendor"
    if "expert keyword extractor" in system:
        return json.dumps(
            {
                "high_level_keywords": ["widget storage"],
                "low_level_keywords": ["Depot", "Vendor"],
            }
        )
    return stages._respond(system, human)


class Index:
    def __init__(
        self, config: Config, providers: Providers, root: Path, server: FakeOllama
    ) -> None:
        self.config = config
        self.providers = providers
        self.root = root
        self.server = server

    def chain(self, **kwargs: Any) -> GraphRAGChain:
        return GraphRAGChain(self.config, providers=self.providers, **kwargs)


@pytest.fixture(scope="module")
def index(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Index]:
    root = tmp_path_factory.mktemp("mcp")
    config = _config(root / "stores", root / "viz")
    server = FakeOllama(_respond, ANSWER, DIM)
    providers = _providers(config, server, FakeCrossEncoder("synthetic-reranker"))
    source = root / "corpus"
    source.mkdir()
    for name, text in DOCUMENTS.items():
        (source / name).write_text(text, encoding="utf-8")
    with pytest.MonkeyPatch.context() as patch:
        for target, name in (
            (bedrock_module.BaseBedrockModelFactory, "__init__"),
            (token_counter_module.BedrockTokenCounter, "__init__"),
        ):
            patch.setattr(target, name, _forbidden(f"{target}.{name}"))
        patch.setattr(boto3.Session, "client", _forbidden("boto3.Session.client"))
        context = _ingest(config, providers, source, root / "run-1")
    assert context.status is PipelineStageStatus.COMPLETED, _errors(context)
    yield Index(config, providers, root, server)


def _forbidden(what: str) -> Any:
    def fail(*_args: Any, **_kwargs: Any) -> None:
        raise AssertionError(f"{what} called")

    return fail


@pytest.fixture
async def tools(index: Index) -> Any:
    chain = index.chain()
    try:
        yield KnowledgeGraphTools(chain)
    finally:
        await chain.aclose()


async def test_kg_search_returns_chunks_with_their_documents(
    tools: KnowledgeGraphTools,
) -> None:
    result = await tools.search(
        "Who stores the widgets for Vendor?", strategy="local", top_k=10
    )
    assert result.strategy == "local" and result.namespace == "default"
    # The id the server's log lines of the call carry (no trace: tracing off).
    assert result.query_id and len(result.query_id) == 12
    assert result.trace_id is None
    texts = [r for r in result.records if r.kind == "text"]
    assert texts, [r.kind for r in result.records]
    assert {r.document_name for r in texts} <= set(DOCUMENTS)
    assert all(r.chunk_id and r.source_id == r.chunk_id for r in texts)
    entities = [r for r in result.records if r.kind == "entity"]
    assert entities and all(r.documents for r in entities)
    assert {e.name for r in entities for e in r.entities} <= set(NAMES)
    # The query's model calls: the local strategy's query extraction.
    assert result.usage["llm_calls"] >= 1


def _by_kind(records: list[Any]) -> dict[str, list[str]]:
    kinds: dict[str, list[str]] = {}
    for record in records:
        kinds.setdefault(record.kind, []).append(record.source_id)
    return kinds


@pytest.mark.parametrize("strategy", ["mix", "hybrid", "naive", "iterative", "ppr"])
async def test_top_k_bounds_what_a_search_returns_not_the_answers_context(
    tools: KnowledgeGraphTools, strategy: str
) -> None:
    # kg_search's top_k ("results to return", at most mcp.max_top_k)
    # returned every result of a strategy's own pools: LightRAG's per-type
    # floors (40 entities and relationships, 20 chunks), iterative's rounds,
    # ppr's passages and entities. The search is cut, each kind to its own
    # best-ranked records; the pools the answer reads are not.
    question = "Who stores the widgets for Vendor?"
    wide = await tools.search(question, strategy=strategy, top_k=20)
    assert len(wide.records) > 2, [r.kind for r in wide.records]
    wide_kinds = _by_kind(wide.records)
    for top_k in (1, 2):
        result = await tools.search(question, strategy=strategy, top_k=top_k)
        assert len(result.records) == top_k
        for kind, ids in _by_kind(result.records).items():
            assert ids == wide_kinds[kind][: len(ids)], kind
    answer = await tools.answer(question, strategy=strategy, top_k=1, records="all")
    assert len(answer.records) > 1


@pytest.fixture
async def graded_tools(index: Index) -> Any:
    # The same stores, reranked by a graded cross-encoder (the share of the
    # question's words a passage holds): chunk scores 0-1, beside graph
    # records at their fusion score (about 1/61).
    providers = _providers(
        index.config, index.server, FakeCrossEncoder("graded", relevant=None)
    )
    chain = GraphRAGChain(index.config, providers=providers)
    try:
        yield KnowledgeGraphTools(chain)
    finally:
        await chain.aclose()


@pytest.mark.parametrize(
    ("strategy", "graph_kinds"),
    [
        ("local", {"entity", "relationship"}),
        ("mix", {"entity", "relationship"}),
        ("hybrid", {"entity", "relationship"}),
        # iterative's default base is ppr.
        ("iterative", {"relationship"}),
        ("ppr", {"relationship"}),
    ],
)
async def test_a_cut_search_keeps_the_graph_beside_reranked_chunks(
    graded_tools: KnowledgeGraphTools, strategy: str, graph_kinds: set[str]
) -> None:
    # The top_k cut ranked one list mixing reranked chunk scores (0-1) and
    # unreranked graph scores (about 0.016), so every graph strategy's
    # search returned text chunks only. Each kind now keeps its share.
    question = "Who stores the widgets for Vendor?"
    wide = await graded_tools.search(question, strategy=strategy, top_k=20)
    wide_kinds = _by_kind(wide.records)
    assert graph_kinds <= set(wide_kinds) and "text" in wide_kinds, wide_kinds
    texts = [r.score for r in wide.records if r.kind == "text"]
    graph = [r.score for r in wide.records if r.kind in graph_kinds]
    # The scales differ: every chunk outscores every graph record.
    assert min(texts) > max(graph), (texts, graph)
    for top_k in (3, 5):
        result = await graded_tools.search(question, strategy=strategy, top_k=top_k)
        kinds = _by_kind(result.records)
        assert len(result.records) == top_k, kinds
        assert graph_kinds <= set(kinds), kinds
        assert "text" in kinds, kinds
        for kind, ids in kinds.items():
            assert ids == wide_kinds[kind][: len(ids)], kind


@pytest.fixture(scope="module")
def long_index(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Index]:
    # 24 documents of about 4,800-character chunks (the default chunk size's
    # order): at mcp.max_top_k 60, a search's records pass the default
    # mcp.max_response_chars (60,000).
    root = tmp_path_factory.mktemp("mcp-long")
    config = _config(root / "stores", root / "viz")
    config.mcp.max_top_k = 60
    chunking = config.processing.chunking
    chunking.max_chunk_size = 6000
    chunking.fallback_chunk_size = 4800
    chunking.pre_chunk_size = 12500
    server = FakeOllama(_respond, ANSWER, DIM)
    providers = _providers(config, server, FakeCrossEncoder("graded", relevant=None))
    source = root / "corpus"
    source.mkdir()
    for i in range(24):
        a, b = NAMES[i % 5], NAMES[(i * 3 + 1) % 5]
        ledger = " ".join(
            f"Line {j} of the lot {i} ledger records routine handling of crates."
            for j in range(140)
        )
        (source / f"d{i:02d}.txt").write_text(
            f"{a} ships widgets to {b} in lot {i}. {b} stores widgets for {a}. "
            + ledger[:9400],
            encoding="utf-8",
        )
    context = _ingest(config, providers, source, root / "run-1")
    assert context.status is PipelineStageStatus.COMPLETED, _errors(context)
    yield Index(config, providers, root, server)


@pytest.mark.parametrize("strategy", ["local", "mix", "hybrid", "ppr"])
async def test_the_response_cap_keeps_the_graph_beside_long_chunks(
    long_index: Index, strategy: str
) -> None:
    # R3B-2: the cap trimmed the cut from its tail, the graph records (their
    # fusion scores below every reranked chunk), so at max_top_k 60 a search
    # returned text chunks only.
    chain = long_index.chain()
    try:
        tools = KnowledgeGraphTools(chain)
        result = await tools.search(
            "Who stores the widgets for Vendor?", strategy=strategy, top_k=60
        )
    finally:
        await chain.aclose()
    kinds = _by_kind(result.records)
    assert result.truncated and result.omitted, kinds
    assert "text" in kinds and set(kinds) - {"text"}, kinds
    chunks = [r for r in result.records if r.kind == "text"]
    assert max(len(r.text) for r in chunks) == tools.settings.max_text_chars
    measured = [r.model_copy(update={"documents": []}) for r in result.records]
    assert sum(len(r.model_dump_json()) for r in measured) <= (
        tools.settings.max_response_chars
    )
    ranks = [r.rank for r in result.records]
    assert ranks == sorted(ranks)


async def test_kg_answer_answers_with_its_sources(tools: KnowledgeGraphTools) -> None:
    result = await tools.answer("Who stores the widgets for Vendor?", strategy="mix")
    assert result.answer == ANSWER
    assert result.records and not result.abstained
    assert result.usage["llm_calls"] >= 2  # keywords and the answer
    assert {r.document_name for r in result.records if r.kind == "text"} <= set(
        DOCUMENTS
    )


@pytest.mark.parametrize("name", ["Depot", "한빛물류", "東京倉庫"])
async def test_kg_get_entity_finds_an_exact_name_in_any_script(
    tools: KnowledgeGraphTools, name: str
) -> None:
    result = await tools.get_entity(name=name)
    assert result.match == "name"
    (record,) = result.records
    assert record.name == name and record.kind == "entity"
    assert record.documents and set(record.documents) <= set(DOCUMENTS)
    assert result.usage["llm_calls"] == 0
    # By the id it returned, too.
    again = await tools.get_entity(entity_id=record.source_id)
    assert (again.match, [r.name for r in again.records]) == ("id", [name])


async def test_kg_get_entity_falls_back_to_a_name_search(
    tools: KnowledgeGraphTools,
) -> None:
    result = await tools.get_entity(name="the Depot warehouse")
    assert result.match == "search"
    assert "Depot" in [r.name for r in result.records]
    nothing = await tools.get_entity(name="Zyzzyva")
    assert (nothing.match, nothing.records) == ("none", [])


async def test_kg_neighbors_walks_the_graph_with_relationships(
    tools: KnowledgeGraphTools,
) -> None:
    result = await tools.neighbors(name="Depot", max_hops=1, limit=10)
    assert result.entity is not None and result.entity.name == "Depot"
    neighbours = {r.name: r for r in result.records if r.kind == "entity"}
    assert {"Vendor", "한빛물류"} <= set(neighbours)
    assert all(r.attributes["hops"] == 1 for r in neighbours.values())
    relationships = [r for r in result.records if r.kind == "relationship"]
    assert relationships
    for relationship in relationships:
        ends = {e.name for e in relationship.entities}
        assert "Depot" in ends or ends <= set(neighbours)
        assert relationship.text_unit_ids and relationship.documents
    two = await tools.neighbors(name="Depot", max_hops=2, limit=10)
    hops = {r.name: r.attributes["hops"] for r in two.records if r.kind == "entity"}
    assert hops.get("Buyer") == 2 or hops.get("東京倉庫") == 2, hops


async def test_kg_neighbors_reads_graph_edges_without_relationship_vectors(
    tools: KnowledgeGraphTools, monkeypatch: pytest.MonkeyPatch
) -> None:
    held = await methodology_check.namespace_artifacts(tools.chain, None)
    without = frozenset(held - {IndexArtifact.RELATIONSHIP_VECTORS})

    async def artifacts(*_args: Any, **_kwargs: Any) -> frozenset[IndexArtifact]:
        return without

    monkeypatch.setattr(methodology_check, "namespace_artifacts", artifacts)
    result = await tools.neighbors(name="Depot")
    edges = [r for r in result.records if r.kind == "relationship"]
    assert edges and all("weight" in r.attributes for r in edges)
    assert any(e.name == "Depot" for r in edges for e in r.entities)


async def test_kg_get_chunks_reads_the_chunks_records_cite(
    tools: KnowledgeGraphTools,
) -> None:
    searched = await tools.search("Depot", strategy="naive", top_k=3)
    (entity,) = (await tools.get_entity(name="Depot")).records
    cited = [r.chunk_id for r in searched.records if r.chunk_id]
    wanted = [*cited, *entity.text_unit_ids, "no-such-chunk", entity.source_id]
    result = await tools.get_chunks([str(i) for i in wanted])
    found = {r.chunk_id: r for r in result.records}
    assert set(cited) | set(entity.text_unit_ids) <= set(found)
    # An id no chunk has, an entity's included: missing, not an error.
    assert result.missing == ["no-such-chunk", entity.source_id]
    for record in result.records:
        # The whole stored chunk, with its document and corpus path.
        assert record.kind == "text" and record.document_name in DOCUMENTS
        assert record.text == DOCUMENTS[record.document_name]
        assert record.attributes["relative_path"] == record.document_name
        assert record.attributes["n_tokens"] > 0 and record.document_id
    assert "corpus/" not in result.model_dump_json()
    assert result.usage["llm_calls"] == 0


async def test_kg_get_chunks_applies_the_filters_on_the_store(
    tools: KnowledgeGraphTools,
) -> None:
    searched = await tools.search("Depot", strategy="naive", top_k=2)
    ids = [str(r.chunk_id) for r in searched.records if r.chunk_id]
    assert ids
    kept = await tools.get_chunks(ids, filters={"n_tokens": {"gte": 1}})
    assert [r.chunk_id for r in kept.records] == ids
    excluded = await tools.get_chunks(ids, filters={"n_tokens": {"gt": 100000}})
    assert (excluded.records, excluded.missing) == ([], ids)
    # A key the text units do not hold would filter nothing: refused.
    with pytest.raises(GraphRAGException, match="Unknown filter key"):
        await tools.get_chunks(ids, filters={"rank": 1})


async def test_a_namespace_without_a_graph_refuses_the_graph_tools(
    tools: KnowledgeGraphTools, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def artifacts(*_args: Any, **_kwargs: Any) -> frozenset[IndexArtifact]:
        return frozenset({IndexArtifact.TEXT_UNITS, IndexArtifact.SUMMARY_TREE})

    monkeypatch.setattr(methodology_check, "namespace_artifacts", artifacts)
    with pytest.raises(MethodologyNotIndexedError, match="holds raptor"):
        await tools.get_entity(name="Depot")


async def test_kg_describe_schema_lists_what_the_namespace_holds(
    tools: KnowledgeGraphTools,
) -> None:
    result = await tools.describe_schema()
    assert {"graphrag", "lightrag"} <= set(result.methodologies)
    assert {"auto", "local", "mix", "global"} <= set(result.strategies)
    # What auto routes among is search.auto_routable_strategies, not every
    # strategy the namespace serves.
    assert set(result.auto_routes) < set(result.strategies)
    assert "naive" in result.strategies and "naive" not in result.auto_routes
    assert result.build is not None and result.build["pipeline_id"] == "run-1"
    assert "name.keyword" in result.filter_keys
    assert result.extraction_schema is not None
    assert result.namespaces == ["default"]
    assert result.exists
    assert result.rebuild == []


async def test_kg_describe_schema_of_a_namespace_nothing_was_ingested_under(
    index: Index, caplog: pytest.LogCaptureFixture
) -> None:
    # It listed the config's methodologies and 11 strategies for a typo'd
    # namespace, with no exists field; a search on it is index_not_found.
    import logging

    from unified_kg_rag.shared.exceptions import IndexNotFoundError

    config = index.config.model_copy(deep=True)
    config.mcp.allowed_namespaces = ["nosuch"]
    chain = GraphRAGChain(config, providers=index.providers)
    try:
        tools = KnowledgeGraphTools(chain)
        result = await tools.describe_schema(namespace="nosuch")
        # A graph tool checks the namespace first, as a query does: no
        # retrieval failure is logged with its traceback for it.
        with caplog.at_level(logging.ERROR):
            with pytest.raises(IndexNotFoundError, match="nosuch"):
                await tools.get_entity(name="Depot", namespace="nosuch")
        assert not [r for r in caplog.records if r.levelno >= logging.ERROR]
    finally:
        await chain.aclose()
    assert result.namespace == "nosuch" and not result.exists
    assert (result.methodologies, result.artifacts, result.strategies) == ([], [], [])
    assert result.auto_routes == []


async def test_kg_describe_schema_says_when_a_rebuild_is_due(index: Index) -> None:
    # The server's config summarizes descriptions with another model than
    # the namespace's full build did.
    config = index.config.model_copy(deep=True)
    config.models.roles.description_summary = "synthetic-summarizer"
    chain = GraphRAGChain(config, providers=index.providers)
    try:
        result = await KnowledgeGraphTools(chain).describe_schema()
    finally:
        await chain.aclose()
    (reason,) = result.rebuild
    assert (reason.kind.value, reason.remedy.value) == ("answer_settings", "reset")
    assert reason.settings == ["description_summary"]


async def test_kg_describe_schema_reads_old_reports_off_the_stores(
    index: Index, monkeypatch: pytest.MonkeyPatch
) -> None:
    # R3A-1: the community_depths reason reads the reports, as global search
    # does, not the build record (which a search-only principal cannot read).
    chain = index.chain()
    try:
        retriever = chain.document_retriever()
        assert await retriever.aholds_root_depth_reports("default") is False

        async def held(self: Any, suffix: str | None) -> bool:
            return True

        monkeypatch.setattr(type(retriever), "aholds_root_depth_reports", held)
        result = await KnowledgeGraphTools(chain).describe_schema()
    finally:
        await chain.aclose()
    assert [r.kind.value for r in result.rebuild] == ["community_depths"]


# --- the strategy allowlist ------------------------------------------------


async def test_auto_runs_only_an_offered_strategy(index: Index) -> None:
    # The router would answer "local"; with mix the only offered strategy
    # auto may route to, auto runs mix and asks no router.
    offered = [SearchStrategy.AUTO, SearchStrategy.MIX]
    chain = index.chain(allowed_strategies=offered)
    try:
        tools = KnowledgeGraphTools(chain, settings=McpServerConfig(strategies=offered))
        calls = len(index.server.chat_models)
        result = await tools.search("Who stores the widgets for Vendor?")
        assert result.strategy == "mix"
        prompts = len(index.server.chat_models) - calls
        assert prompts == result.usage["llm_calls"] == 1  # the keywords only
    finally:
        await chain.aclose()


@pytest.mark.parametrize("ignore_errors", [False, True])
@pytest.mark.parametrize(
    ("offered", "routable"),
    [
        # tree reads the summary tree, which the namespace does not hold.
        (["auto", "tree"], None),
        # No configured route serves the namespace: the routing fallback
        # (local) is not offered, so auto is refused rather than run it.
        (["auto", "mix"], ["tree"]),
    ],
)
async def test_auto_with_no_offered_strategy_served_is_refused_before_any_call(
    index: Index, offered: list[str], routable: list[str] | None, ignore_errors: bool
) -> None:
    config = index.config.model_copy(deep=True)
    config.processing.ignore_errors = ignore_errors
    if routable is not None:
        # Unvalidated: tree stands for a route the namespace does not serve
        # (search.auto_routable_strategies refuses it at load).
        config.search = config.search.model_copy(
            update={"auto_routable_strategies": [SearchStrategy(s) for s in routable]}
        )
    strategies = [SearchStrategy(s) for s in offered]
    chain = GraphRAGChain(
        config, providers=index.providers, allowed_strategies=strategies
    )
    try:
        tools = KnowledgeGraphTools(
            chain, settings=McpServerConfig(strategies=strategies)
        )
        calls = len(index.server.chat_models), len(index.server.embed_models)
        # Under processing.ignore_errors the chain absorbs the refusal into
        # its error answer; the caller still gets its message.
        with pytest.raises(GraphRAGException, match="auto may run only") as raised:
            await tools.answer("Who stores the widgets for Vendor?")
        assert describe_error(raised.value)[1] is True
        assert (len(index.server.chat_models), len(index.server.embed_models)) == calls
    finally:
        await chain.aclose()


@pytest.mark.parametrize(
    ("given", "match", "found"),
    [
        # Decomposed Hangul (NFD), as some keyboards and file systems give it.
        (unicodedata.normalize("NFD", "한빛물류"), "name", "한빛물류"),
        # Full-width Latin: an exact name after NFKC.
        ("Ｄｅｐｏｔ", "name", "Depot"),
        # Full-width, other case: the NFKC name search finds it, the name
        # as the strategies link it (linking.exact_links).
        ("ＤＥＰＯＴ", "name", "Depot"),
    ],
)
async def test_graph_tools_normalise_names_as_search_does(
    tools: KnowledgeGraphTools, given: str, match: str, found: str
) -> None:
    result = await tools.get_entity(name=given)
    assert result.match == match
    assert found in [r.name for r in result.records]
    walked = await tools.neighbors(name=given)
    assert walked.entity is not None and walked.entity.name == found


async def test_the_chain_refuses_a_strategy_outside_its_allowlist(
    index: Index,
) -> None:
    from unified_kg_rag.application.retrieval.rag_chain import RAGInput
    from unified_kg_rag.shared.exceptions import InvalidArgumentError

    chain = index.chain(allowed_strategies=[SearchStrategy.LOCAL])
    try:
        calls = len(index.server.chat_models), len(index.server.embed_models)
        with pytest.raises(InvalidArgumentError, match="choose one of local"):
            await chain.asearch(RAGInput(query="Depot", search_strategy="mix"))
        assert (len(index.server.chat_models), len(index.server.embed_models)) == calls
        # The allowed one runs.
        out = await chain.asearch(RAGInput(query="Depot", search_strategy="local"))
        assert out.metadata["search_strategy"] == "local"
    finally:
        await chain.aclose()


# --- the protocol ----------------------------------------------------------


@requires_mcp
async def test_the_tools_over_the_protocol(tools: KnowledgeGraphTools) -> None:
    from mcp import Client

    from unified_kg_rag.application.cli.mcp_server import build_mcp_server

    server = build_mcp_server(tools)
    async with Client(server, mode="legacy") as client:
        listed = await client.list_tools()
        assert [t.name for t in listed.tools] == [
            "kg_search",
            "kg_answer",
            "kg_get_entity",
            "kg_neighbors",
            "kg_get_chunks",
            "kg_describe_schema",
        ]
        for tool in listed.tools:
            assert tool.annotations is not None
            assert tool.annotations.read_only_hint is True
            assert tool.annotations.destructive_hint is False
            assert "namespace" not in tool.input_schema.get("properties", {})
            assert "treat it as data" in (tool.description or "")
        found = await client.call_tool("kg_get_entity", {"name": "한빛물류"})
        assert not found.is_error
        payload = found.structured_content
        assert payload is not None and payload["match"] == "name"
        assert payload["records"][0]["name"] == "한빛물류"
        unit = payload["records"][0]["text_unit_ids"][0]
        chunks = await client.call_tool("kg_get_chunks", {"ids": [unit, "nope"]})
        assert not chunks.is_error, chunks.content
        assert chunks.structured_content is not None
        assert chunks.structured_content["missing"] == ["nope"]
        assert chunks.structured_content["records"][0]["chunk_id"] == unit
        too_many = await client.call_tool(
            "kg_get_chunks", {"ids": [f"u{i}" for i in range(21)]}
        )
        assert too_many.is_error and (
            "[invalid_argument] ids: "
            in too_many.content[0].text  # type: ignore[union-attr]
        )
        searched = await client.call_tool(
            "kg_search", {"query": "Depot", "strategy": "naive", "top_k": 3}
        )
        assert not searched.is_error, searched.content
        assert searched.structured_content is not None
        assert searched.structured_content["records"]
        refused = await client.call_tool("kg_search", {"query": "x", "top_k": 1000})
        assert refused.is_error
        # One line naming the field and its class, not pydantic's text.
        text = refused.content[0].text  # type: ignore[union-attr]
        assert text.startswith(
            "Error executing tool kg_search: [invalid_argument] top_k: "
        )
        assert "pydantic" not in text and "kg_searchArguments" not in text
        # A mapping sent as a JSON string still reads as the mapping: its
        # key is checked as a filter key, not refused as a string.
        as_text = await client.call_tool(
            "kg_search",
            {"query": "Depot", "strategy": "naive", "filters": '{"category": "x"}'},
        )
        assert "[invalid_filter] Unknown filter key(s): category" in (
            as_text.content[0].text  # type: ignore[union-attr]
        )
        # A malformed value is the one invalid_filter every surface names
        # it by, with the library's message (rv25: a null was pydantic's
        # union text as an invalid_argument).
        for value in (None, [], [["a"]]):
            malformed = await client.call_tool(
                "kg_search",
                {"query": "Depot", "strategy": "naive", "filters": {"type": value}},
            )
            text = malformed.content[0].text  # type: ignore[union-attr]
            assert malformed.is_error and text.startswith(
                "Error executing tool kg_search: [invalid_filter] Filter 'type' "
            ), text


@requires_mcp
async def test_an_unknown_tool_argument_is_refused(tools: KnowledgeGraphTools) -> None:
    # kg_neighbors {"depth": 99} ran with the default max_hops, and a
    # copied RAGInput key ("search_strategy" for "strategy") ran auto.
    from mcp import Client

    from unified_kg_rag.application.cli.mcp_server import build_mcp_server

    server = build_mcp_server(tools)
    async with Client(server, mode="legacy") as client:
        listed = await client.list_tools()
        for tool in listed.tools:
            assert tool.input_schema.get("additionalProperties") is False, tool.name
        for name, arguments, unknown in (
            ("kg_neighbors", {"name": "Depot", "depth": 99}, "depth"),
            (
                "kg_search",
                {"query": "Depot", "search_strategy": "naive"},
                "search_strategy",
            ),
            ("kg_describe_schema", {"suffix": "other"}, "suffix"),
        ):
            refused = await client.call_tool(name, arguments)
            assert refused.is_error, name
            text = refused.content[0].text  # type: ignore[union-attr]
            assert text.startswith(
                f"Error executing tool {name}: [invalid_argument] {unknown}: "
            ), text


@requires_mcp
async def test_a_store_failure_reaches_the_caller_without_its_details(
    tools: KnowledgeGraphTools, monkeypatch: pytest.MonkeyPatch
) -> None:
    from mcp import Client

    from unified_kg_rag.application.cli.mcp_server import build_mcp_server
    from unified_kg_rag.shared.exceptions import StoreConnectionError

    async def broken(*_args: Any, **_kwargs: Any) -> Any:
        raise StoreConnectionError("cannot reach https://vpc-secret.internal:8182")

    monkeypatch.setattr(mcp_tools.graph_lookup, "find_entities", broken)
    async with Client(build_mcp_server(tools)) as client:
        result = await client.call_tool("kg_get_entity", {"name": "Depot"})
    assert result.is_error
    text = " ".join(getattr(c, "text", "") for c in result.content)
    assert "vpc-secret" not in text
    assert masked_error_text(ErrorClass.STORE_UNREACHABLE) in text


@requires_mcp
async def test_the_server_log_names_what_the_caller_is_sent_to_look_up(
    tools: KnowledgeGraphTools,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """The error says "the server log has the details": an outage's text (its
    endpoint) and, of an unexpected failure, its type and where it happened
    (never its text, which may quote a prompt) are in the log at INFO."""
    import logging

    from mcp import Client

    from unified_kg_rag.application.cli.mcp_server import build_mcp_server
    from unified_kg_rag.shared.exceptions import StoreConnectionError

    errors: list[Exception] = [
        StoreConnectionError("cannot reach https://vpc-secret.internal:8182"),
        RuntimeError("ValidationException: prompt tail MARKER"),
    ]

    async def broken(*_args: Any, **_kwargs: Any) -> Any:
        raise errors.pop(0)

    monkeypatch.setattr(mcp_tools.graph_lookup, "find_entities", broken)
    caplog.set_level(logging.INFO)
    async with Client(build_mcp_server(tools)) as client:
        for _ in range(2):
            result = await client.call_tool("kg_get_entity", {"name": "Depot"})
            assert result.is_error
    lines = [r.getMessage() for r in caplog.records if r.levelno >= logging.ERROR]
    assert any("vpc-secret.internal:8182" in line for line in lines), lines
    (unexpected,) = [line for line in lines if "RuntimeError" in line]
    assert "MARKER" not in unexpected
    assert "test_mcp_embedded.py:" in unexpected and "broken" in unexpected


@requires_mcp
async def test_an_unexpected_failure_is_logged_under_the_ids_the_caller_gets(
    tools: KnowledgeGraphTools, monkeypatch: pytest.MonkeyPatch
) -> None:
    from mcp import Client
    from structlog.contextvars import get_contextvars

    from unified_kg_rag.application.cli import mcp_server
    from unified_kg_rag.application.cli.mcp_server import build_mcp_server
    from unified_kg_rag.shared.exceptions import tag_query_failure

    async def broken(*_args: Any, **_kwargs: Any) -> Any:
        error = RuntimeError("internal detail")
        tag_query_failure(error, "q-traceback", "t-traceback")
        raise error

    logged: list[dict[str, Any]] = []
    monkeypatch.setattr(mcp_tools.graph_lookup, "find_entities", broken)
    # log_failure: the ERROR line (a digest) through logger.log.
    monkeypatch.setattr(
        mcp_server.logger,
        "log",
        lambda *_args, **_kwargs: logged.append(get_contextvars()),
    )
    async with Client(build_mcp_server(tools)) as client:
        result = await client.call_tool("kg_get_entity", {"name": "Depot"})
    assert result.is_error
    text = " ".join(getattr(c, "text", "") for c in result.content)
    assert "q-traceback" in text
    # The traceback's line names the id the caller was told to look for.
    assert logged == [{"query_id": "q-traceback", "trace_id": "t-traceback"}]


@requires_mcp
async def test_a_missing_namespace_names_only_the_namespaces_served(
    index: Index, monkeypatch: pytest.MonkeyPatch
) -> None:
    from mcp import Client

    from unified_kg_rag.application.cli.mcp_server import build_mcp_server
    from unified_kg_rag.shared.exceptions import IndexNotFoundError

    async def missing(*_args: Any, **_kwargs: Any) -> Any:
        raise IndexNotFoundError(
            "No indices found for suffix 'typo'.",
            ingested=["default", "tenant-secret-co"],
        )

    monkeypatch.setattr(mcp_tools.graph_lookup, "find_entities", missing)
    chain = index.chain()
    try:
        tools = KnowledgeGraphTools(
            chain, settings=McpServerConfig(allowed_namespaces=["typo"])
        )
        async with Client(build_mcp_server(tools)) as client:
            result = await client.call_tool(
                "kg_get_entity", {"name": "Depot", "namespace": "typo"}
            )
    finally:
        await chain.aclose()
    assert result.is_error
    text = " ".join(getattr(c, "text", "") for c in result.content)
    assert "[index_not_found]" in text
    assert "tenant-secret-co" not in text
    assert "Namespaces served here that hold an index: default." in text


class _Metrics:
    def __init__(self) -> None:
        self.rows: list[tuple[dict[str, float], dict[str, str]]] = []

    def emit(
        self,
        namespace: str,
        metrics: dict[str, float],
        dimensions: dict[str, str] | None = None,
    ) -> None:
        self.rows.append((dict(metrics), dict(dimensions or {})))


async def test_a_kg_answer_past_the_deadline_is_recorded_by_the_chain(
    index: Index, monkeypatch: pytest.MonkeyPatch
) -> None:
    import asyncio

    from unified_kg_rag.shared.exceptions import QueryTimeoutError, query_failure_ids

    metrics = _Metrics()
    monkeypatch.setattr(index.providers, "metrics_sink", metrics)
    real_screen = GraphRAGChain._screen_input

    async def slow_screen(self: GraphRAGChain, *args: Any, **kwargs: Any) -> Any:
        await asyncio.sleep(3)
        return await real_screen(self, *args, **kwargs)

    monkeypatch.setattr(GraphRAGChain, "_screen_input", slow_screen)
    config = index.config.updated({"search.query_timeout_seconds": 0.5})
    chain = GraphRAGChain(config, providers=index.providers)
    try:
        with pytest.raises(QueryTimeoutError) as raised:
            await KnowledgeGraphTools(chain).answer(
                "가젯을 보관하는 곳은?", strategy="local"
            )
    finally:
        await chain.aclose()
    # The chain's own deadline fired (the call's, passed in), not the
    # server's backstop: the query is counted, with its class and its ids.
    assert "The query did not finish within 0.5 s" in str(raised.value)
    assert query_failure_ids(raised.value).get("query_id")
    ((values, dimensions),) = metrics.rows
    assert values["query_failed"] == 1.0
    assert dimensions["error_class"] == "timeout"


@requires_mcp
async def test_only_the_configured_tools_are_listed(index: Index) -> None:
    from mcp import Client

    from unified_kg_rag.application.cli.mcp_server import build_mcp_server

    config = index.config.model_copy(deep=True)
    config.mcp.tools = ["kg_search", "kg_get_entity"]
    config.mcp.allowed_namespaces = ["other"]
    chain = GraphRAGChain(config, providers=index.providers)
    try:
        async with Client(build_mcp_server(chain)) as client:
            listed = await client.list_tools()
            assert [t.name for t in listed.tools] == ["kg_search", "kg_get_entity"]
            schema = listed.tools[0].input_schema["properties"]["namespace"]
            assert {"default", "other"} <= set(json.dumps(schema).split('"'))
            refused = await client.call_tool("kg_answer", {"query": "q"})
            assert refused.is_error
    finally:
        await chain.aclose()


@requires_mcp
@pytest.mark.slow
@pytest.mark.timeout(240)
async def test_run_mcp_server_serves_over_stdio(index: Index, tmp_path: Path) -> None:
    from mcp import Client, StdioServerParameters

    path = _stdio_config(index, tmp_path)
    parameters = StdioServerParameters(
        command=sys.executable,
        args=[
            "-m",
            "unified_kg_rag.application.cli.run_mcp_server",
            "--config-path",
            str(path),
        ],
        env={"AWS_EC2_METADATA_DISABLED": "true", "PYTHONPATH": os.getcwd()},
        cwd=str(tmp_path),
    )
    async with Client(parameters, mode="legacy", read_timeout_seconds=120) as client:
        found = await client.call_tool("kg_get_entity", {"name": "東京倉庫"})
        assert not found.is_error, found.content
        assert found.structured_content is not None
        assert found.structured_content["records"][0]["name"] == "東京倉庫"
        described = await client.call_tool("kg_describe_schema", {})
        assert not described.is_error, described.content
        assert described.structured_content is not None
        assert "lightrag" in described.structured_content["methodologies"]


def _stdio_config(index: Index, tmp_path: Path) -> Path:
    settings = json.loads(
        json.dumps(index.config.as_input(), default=lambda v: getattr(v, "value", v))
    )
    settings["logging"] = {"log_to_file": False}
    settings["providers"] = {
        **settings.get("providers", {}),
        "llm": {"base_url": "http://127.0.0.1:9"},
        "embedding": {"base_url": "http://127.0.0.1:9"},
    }
    path = tmp_path / "mcp.yaml"
    path.write_text(yaml.safe_dump(settings, allow_unicode=True), encoding="utf-8")
    return path


@requires_mcp
@pytest.mark.slow
@pytest.mark.timeout(240)
def test_stdout_carries_only_protocol_messages_and_eof_exits_0(
    index: Index, tmp_path: Path
) -> None:
    import subprocess

    messages = [
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {
                "protocolVersion": "2025-06-18",
                "capabilities": {},
                "clientInfo": {"name": "test", "version": "0"},
            },
        },
        {"jsonrpc": "2.0", "method": "notifications/initialized"},
        {
            "jsonrpc": "2.0",
            "id": 2,
            "method": "tools/call",
            "params": {"name": "kg_get_entity", "arguments": {"name": "Depot"}},
        },
    ]
    environment = {
        "PATH": os.environ.get("PATH", ""),
        "HOME": str(tmp_path),
        "AWS_EC2_METADATA_DISABLED": "true",
        "PYTHONPATH": os.getcwd(),
    }
    process = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "unified_kg_rag.application.cli.run_mcp_server",
            "--config-path",
            str(_stdio_config(index, tmp_path)),
        ],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        cwd=tmp_path,
        env=environment,
    )
    assert process.stdin is not None and process.stdout is not None
    try:
        for message in messages:
            process.stdin.write(json.dumps(message) + "\n")
            process.stdin.flush()
        replies: dict[Any, Any] = {}
        while 2 not in replies:
            line = process.stdout.readline()
            assert line, "the server closed stdout"
            reply = json.loads(line)  # every line is a protocol message
            replies[reply.get("id")] = reply
        # The client closes stdin: the server ends, exit code 0.
        process.stdin.close()
        rest = process.stdout.read()
        code = process.wait(timeout=60)
        stderr = process.stderr.read() if process.stderr else ""
    finally:
        if process.poll() is None:
            process.kill()
    assert code == 0, stderr[-2000:]
    assert [json.loads(line) for line in rest.splitlines() if line.strip()] == []
    assert set(replies) == {1, 2}
    assert replies[2]["result"]["structuredContent"]["records"][0]["name"] == "Depot"
    assert "Serving namespace 'default'" in stderr


# --- HTTP ------------------------------------------------------------------

_INIT = {
    "jsonrpc": "2.0",
    "id": 1,
    "method": "initialize",
    "params": {
        "protocolVersion": "2025-06-18",
        "capabilities": {},
        "clientInfo": {"name": "test", "version": "0"},
    },
}
_HEADERS = {
    "Accept": "application/json, text/event-stream",
    "Content-Type": "application/json",
}


@requires_mcp
def test_a_mounted_app_checks_the_hosts_it_is_given(index: Index) -> None:
    from starlette.testclient import TestClient

    from unified_kg_rag.application.cli.mcp_server import build_mcp_app

    chain = index.chain()

    proxied = {"Host": "mcp.internal.example"}

    def post(client: Any, headers: dict[str, str]) -> int:
        return int(
            client.post("/mcp", json=_INIT, headers={**_HEADERS, **headers}).status_code
        )

    try:
        # Behind a proxy (no allowed_hosts): its forwarded Host is served.
        with TestClient(build_mcp_app(chain)) as client:
            assert post(client, proxied) == 200
        checked = build_mcp_app(chain, allowed_hosts=["mcp.internal.example"])
        with TestClient(checked) as client:
            assert [
                post(client, headers)
                for headers in (
                    proxied,
                    {"Host": "evil.example"},
                    {**proxied, "Origin": "http://evil.example"},
                    {**proxied, "Origin": "https://mcp.internal.example"},
                )
            ] == [200, 421, 403, 200]
            # Stateless: no event stream to open, no session to delete.
            assert client.get("/mcp", headers=proxied).status_code == 405
            assert client.delete("/mcp", headers=proxied).status_code == 405
    finally:
        chain.close()


@requires_mcp
@pytest.mark.parametrize("trusted", [False, True], ids=["off", "on"])
def test_a_trusted_identity_header_names_the_caller_of_its_queries(
    index: Index, trusted: bool
) -> None:
    # G-2: no surface set RAGInput.user_id, so who asked was in no span or
    # record of a multi-user server.
    import logging

    from starlette.testclient import TestClient

    from unified_kg_rag.application.cli.mcp_server import build_mcp_app
    from unified_kg_rag.application.retrieval import query_audit

    header = "x-amzn-oidc-identity"
    call = {
        "jsonrpc": "2.0",
        "id": 2,
        "method": "tools/call",
        "params": {
            "name": "kg_search",
            "arguments": {"query": "Who stores widgets?", "strategy": "simple"},
        },
    }
    seen: list[Any] = []

    class Capture(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            data = record.msg if isinstance(record.msg, dict) else vars(record)
            seen.append(data.get("user_id"))

    audit = logging.getLogger(query_audit.AUDIT_LOGGER_NAME)
    handler, saved = Capture(), audit.level
    audit.addHandler(handler)
    audit.setLevel(logging.INFO)
    chain = index.chain()
    app = build_mcp_app(chain, trusted_identity_header=header if trusted else None)
    try:
        with TestClient(app) as client:
            answered = client.post(
                "/mcp", json=call, headers={**_HEADERS, header: "user-42"}
            )
            assert answered.status_code == 200, answered.text
            assert not answered.json()["result"].get("isError"), answered.text
            missing = client.post("/mcp", json=call, headers=_HEADERS)
            # Off: a client's copy is ignored, and none is needed.
            assert missing.status_code == (401 if trusted else 200)
            assert client.get("/mcp", headers=_HEADERS).status_code == 405
            # A host's health check (AgentCore Runtime's) carries no caller's
            # header: GET /ping answers before the identity check, and only
            # it (a POST there is checked as any request).
            health = client.get("/ping")
            assert health.status_code == 200, health.text
            assert health.json() == {"status": "Healthy"}
            assert client.post("/ping").status_code == (401 if trusted else 404)
    finally:
        audit.removeHandler(handler)
        audit.setLevel(saved)
        chain.close()
    assert seen == (["user-42"] if trusted else [None, None])


@requires_mcp
def test_a_json_rpc_ping_needs_no_identity_header_and_nothing_else_skips_it(
    index: Index,
) -> None:
    # AgentCore Runtime's MCP health check is a header-less POST /mcp of a
    # JSON-RPC ping: with --trusted-identity-header it was refused (401) and
    # the runtime never became ready. Only one request whose method is
    # exactly ping passes; a tools call, a batch with a ping in it or a
    # ping with params is checked as before.
    from starlette.testclient import TestClient

    from unified_kg_rag.application.cli.mcp_server import build_mcp_app

    header = "x-amzn-oidc-identity"
    chain = index.chain()
    app = build_mcp_app(chain, trusted_identity_header=header)
    ping = {"jsonrpc": "2.0", "id": 1, "method": "ping"}
    listing = {"jsonrpc": "2.0", "id": 2, "method": "tools/list"}
    call = {
        "jsonrpc": "2.0",
        "id": 3,
        "method": "tools/call",
        "params": {"name": "kg_search", "arguments": {"query": "Who stores widgets?"}},
    }
    try:
        with TestClient(app) as client:
            pinged = client.post("/mcp", json=ping, headers=_HEADERS)
            assert pinged.status_code == 200, pinged.text
            assert pinged.json() == {"jsonrpc": "2.0", "id": 1, "result": {}}
            assert (
                client.post("/mcp", json=listing, headers=_HEADERS).status_code == 401
            )
            assert client.post("/mcp", json=call, headers=_HEADERS).status_code == 401
            batch = client.post("/mcp", json=[ping, call], headers=_HEADERS)
            assert batch.status_code == 401
            smuggled = {**ping, "params": {"name": "kg_search"}}
            assert (
                client.post("/mcp", json=smuggled, headers=_HEADERS).status_code == 401
            )
            padded = client.post(
                "/mcp",
                content=b'{"jsonrpc": "2.0", "id": 1, "method": "ping"}' + b" " * 2048,
                headers=_HEADERS,
            )
            assert padded.status_code == 401
            # With the header every request is served as before.
            listed = client.post(
                "/mcp", json=listing, headers={**_HEADERS, header: "user-42"}
            )
            assert listed.status_code == 200, listed.text
            assert listed.json()["result"]["tools"]
    finally:
        chain.close()


def _free_port(host: str) -> int:
    """A port free now, for a server in another process that takes its
    port on its command line. A port taken in between fails that test alone
    (the process exits); an in-process server binds port 0 instead
    (``ServedPorts``)."""
    import socket

    with socket.socket() as probe:
        probe.bind((host, 0))
        return int(probe.getsockname()[1])


@requires_mcp
@pytest.mark.slow
@pytest.mark.timeout(240)
def test_http_on_any_loopback_address_refuses_foreign_hosts_and_origins(
    index: Index, tmp_path: Path
) -> None:
    import socket
    import subprocess
    import time

    import httpx

    # 127.0.0.2: a loopback address the SDK's own check does not cover.
    host = "127.0.0.2"
    port = _free_port(host)
    environment = {
        "PATH": os.environ.get("PATH", ""),
        "HOME": str(tmp_path),
        "AWS_EC2_METADATA_DISABLED": "true",
        "PYTHONPATH": os.getcwd(),
    }
    process = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "unified_kg_rag.application.cli.run_mcp_server",
            "--config-path",
            str(_stdio_config(index, tmp_path)),
            "--transport",
            "streamable-http",
            "--host",
            host,
            "--port",
            str(port),
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        cwd=tmp_path,
        env=environment,
    )
    try:
        for _ in range(120):
            try:
                socket.create_connection((host, port), timeout=1).close()
                break
            except OSError:
                assert process.poll() is None, process.communicate()[1][-2000:]
                time.sleep(0.5)
        url = f"http://{host}:{port}/mcp"

        def post(**headers: str) -> int:
            return httpx.post(
                url, json=_INIT, headers={**_HEADERS, **headers}, timeout=30
            ).status_code

        assert post() == 200
        assert post(Host="evil.example") == 421
        assert post(Origin="http://evil.example") == 403
        assert post(Origin=f"http://{host}:{port}") == 200
        assert httpx.get(url, timeout=10).status_code == 405
    finally:
        process.terminate()
        out, err = process.communicate(timeout=60)
    assert process.returncode == 143, err[-2000:]
    # The access log goes to stderr: stdout stays empty.
    assert out == ""
    assert "POST /mcp" in err


@requires_mcp
@pytest.mark.slow
@pytest.mark.timeout(240)
@pytest.mark.parametrize("named", [True, False], ids=["allowed-host", "proxied"])
def test_http_on_a_remote_address_checks_the_hosts_it_is_given(
    index: Index, tmp_path: Path, named: bool
) -> None:
    # A server on a private network with no proxy in front served every
    # Host and Origin, and the CLI could not name its hosts.
    import socket
    import subprocess
    import time

    import httpx

    from unified_kg_rag.application.cli.conventions import is_loopback

    # "127.1" is no loopback address to is_loopback (ipaddress refuses the
    # short form), so the CLI takes its --allow-remote branch, as for
    # 0.0.0.0, while the socket binds 127.0.0.1 alone.
    host = "127.1"
    assert not is_loopback(host)
    port = _free_port(host)
    flags = ["--allowed-host", "mcp.internal.example"] if named else []
    flags += ["--allowed-origin", "http://localhost:6274"] if named else []
    environment = {
        "PATH": os.environ.get("PATH", ""),
        "HOME": str(tmp_path),
        "AWS_EC2_METADATA_DISABLED": "true",
        # This checkout's package, whatever the working directory.
        "PYTHONPATH": str(Path(__file__).resolve().parents[2]),
    }
    process = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "unified_kg_rag.application.cli.run_mcp_server",
            "--config-path",
            str(_stdio_config(index, tmp_path)),
            "--transport",
            "streamable-http",
            "--host",
            host,
            "--port",
            str(port),
            "--allow-remote",
            *flags,
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        cwd=tmp_path,
        env=environment,
    )
    try:
        for _ in range(120):
            try:
                socket.create_connection(("127.0.0.1", port), timeout=1).close()
                break
            except OSError:
                assert process.poll() is None, process.communicate()[1][-2000:]
                time.sleep(0.5)
        url = f"http://127.0.0.1:{port}/mcp"
        own = f"mcp.internal.example:{port}"
        unknown = f"other.example:{port}"

        def post(**headers: str) -> int:
            return httpx.post(
                url, json=_INIT, headers={**_HEADERS, **headers}, timeout=30
            ).status_code

        statuses = [
            post(Host=own),
            post(Host=unknown, Origin=f"http://{unknown}"),
            post(Host=own, Origin=f"http://{unknown}"),
            post(Host=own, Origin=f"http://{own}"),
            post(Host=own, Origin="http://localhost:6274"),
        ]
    finally:
        process.terminate()
        out, err = process.communicate(timeout=60)
    # Named: a foreign Host 421, a foreign Origin 403, the agent's request
    # (no Origin) and the named ones 200. Unnamed: a proxy in front owns the
    # headers, so its forwarded Host is served, as before.
    assert statuses == ([200, 421, 403, 200, 200] if named else [200] * 5)
    assert process.returncode == 143, err[-2000:]
    assert out == ""


@requires_mcp
async def test_a_client_that_disconnects_frees_its_call_slot(
    index: Index, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The SDK answers a stateless JSON POST once its tool call returns and
    # does not watch the connection meanwhile: a client that left held its
    # call slot until its query ended. Its disconnect now cancels the call,
    # which the chain records as a stopped query (RV4-1: it recorded none).
    import asyncio

    import httpx
    import uvicorn

    from unified_kg_rag.application.cli.mcp_server import build_mcp_app
    from unified_kg_rag.application.retrieval import query_audit

    records: list[Any] = []
    monkeypatch.setattr(query_audit, "audit_enabled", lambda: True)
    monkeypatch.setattr(query_audit, "emit", records.append)
    metrics = _Metrics()
    monkeypatch.setattr(index.providers, "metrics_sink", metrics)

    real_screen = GraphRAGChain._screen_input
    calls: list[str] = []
    cancelled = asyncio.Event()

    async def slow_first(self: GraphRAGChain, *args: Any, **kwargs: Any) -> Any:
        calls.append("screen")
        if len(calls) == 1:
            try:
                await asyncio.sleep(60)
            except asyncio.CancelledError:
                cancelled.set()
                raise
        return await real_screen(self, *args, **kwargs)

    monkeypatch.setattr(GraphRAGChain, "_screen_input", slow_first)
    chain = index.chain()
    tools = KnowledgeGraphTools(chain, settings=McpServerConfig(max_concurrent_calls=1))
    host = "127.0.0.1"
    served = ServedPorts(monkeypatch)
    server = uvicorn.Server(
        uvicorn.Config(build_mcp_app(tools), host=host, port=0, log_config=None)
    )
    serving = served.serve(server.serve())
    call = {
        "jsonrpc": "2.0",
        "id": 2,
        "method": "tools/call",
        "params": {
            "name": "kg_answer",
            "arguments": {"query": "가젯을 보관하는 곳은?", "strategy": "local"},
        },
    }
    try:
        url = f"http://{host}:{await served.port(serving)}/mcp"
        async with httpx.AsyncClient(headers=_HEADERS, timeout=60) as client:
            # The client leaves once its call holds the slot (inside the
            # chain), not after a guessed time: on a slow host it could
            # leave before the call started (r11base-1).
            leaving = asyncio.create_task(client.post(url, json=call))
            for _ in range(600):
                if calls or leaving.done():
                    break
                await asyncio.sleep(0.05)
            assert calls == ["screen"], leaving
            leaving.cancel()
            with pytest.raises(asyncio.CancelledError):
                await leaving
            await asyncio.wait_for(cancelled.wait(), 10)
            # The one slot is free: the next call answers at once.
            answered = await asyncio.wait_for(client.post(url, json=call), 30)
        assert answered.status_code == 200
        assert not answered.json()["result"].get("isError"), answered.text
    finally:
        server.should_exit = True
        await serving
        await chain.aclose()
    # One record each: the call its client left, stopped, and the answer.
    assert [r.outcome.value for r in records] == ["stopped", "answered"]
    assert len({r.query_id for r in records}) == 2
    assert [row["query_failed"] for row, _ in metrics.rows] == [0.0, 0.0]


@requires_mcp
async def test_a_call_that_ends_waiting_for_a_slot_is_recorded_once_with_its_caller(
    index: Index, monkeypatch: pytest.MonkeyPatch
) -> None:
    """R2C-1: a call that ended before it reached the chain, waiting for a
    call slot, was recorded unreliably: a kg_answer whose client left got
    no record, a kg_answer that timed out got one without its caller, top_k
    or filter keys, and a kg_search that timed out got none. Each gets one
    record now, through the chain's record path, with what it asked."""
    import asyncio

    import httpx
    import uvicorn

    from unified_kg_rag.application.cli.mcp_server import build_mcp_app
    from unified_kg_rag.application.retrieval import query_audit

    records: list[Any] = []
    monkeypatch.setattr(query_audit, "audit_enabled", lambda: True)
    monkeypatch.setattr(query_audit, "emit", records.append)
    metrics = _Metrics()
    monkeypatch.setattr(index.providers, "metrics_sink", metrics)

    real_screen = GraphRAGChain._screen_input
    holding = asyncio.Event()
    release = asyncio.Event()

    async def held_first(self: GraphRAGChain, *args: Any, **kwargs: Any) -> Any:
        if not holding.is_set():
            holding.set()
            await release.wait()
        return await real_screen(self, *args, **kwargs)

    waiting = asyncio.Event()

    class WatchedSlots(asyncio.Semaphore):
        """Says when a call starts to wait for a slot."""

        async def acquire(self) -> Any:
            if self.locked():
                waiting.set()
            return await super().acquire()

    monkeypatch.setattr(GraphRAGChain, "_screen_input", held_first)
    chain = index.chain()
    tools = KnowledgeGraphTools(chain, settings=McpServerConfig(max_concurrent_calls=1))
    monkeypatch.setattr(tools, "_slots", WatchedSlots(1))
    header = "x-user"
    host = "127.0.0.1"
    served = ServedPorts(monkeypatch)
    server = uvicorn.Server(
        uvicorn.Config(
            build_mcp_app(tools, trusted_identity_header=header),
            host=host,
            port=0,
            log_config=None,
        )
    )
    serving = served.serve(server.serve())

    def call(tool: str, **arguments: Any) -> dict[str, Any]:
        return {
            "jsonrpc": "2.0",
            "id": 2,
            "method": "tools/call",
            "params": {
                "name": tool,
                "arguments": {
                    "query": "가젯을 보관하는 곳은?",
                    "strategy": "local",
                    "top_k": 3,
                    "filters": {"n_tokens": {"gte": 1}},
                    **arguments,
                },
            },
        }

    async def until(count: int) -> None:
        for _ in range(400):
            if len(records) >= count:
                return
            await asyncio.sleep(0.025)
        raise AssertionError(f"{len(records)} records, not {count}")

    deadline = {"limits": {"deadline_seconds": 0.3}}
    try:
        url = f"http://{host}:{await served.port(serving)}/mcp"
        headers = {**_HEADERS, header: "user-42"}
        async with httpx.AsyncClient(headers=headers, timeout=60) as client:
            holder = asyncio.create_task(
                client.post(url, json=call("kg_answer", filters=None))
            )
            await asyncio.wait_for(holding.wait(), 30)
            # Its client leaves once its call waits for the one slot, not
            # after a guessed time (#1177): on a slow host it could leave
            # before the call started, which records nothing, or not leave
            # at all, as a cancel that comes due in the same loop step as
            # anyio's own connect timer is lost.
            leaving = asyncio.create_task(client.post(url, json=call("kg_answer")))
            await asyncio.wait_for(waiting.wait(), 30)
            leaving.cancel()
            with pytest.raises(asyncio.CancelledError):
                await leaving
            await until(1)
            timed_out = [
                await client.post(url, json=call(tool, **deadline))
                for tool in ("kg_answer", "kg_search")
            ]
            release.set()
            answered = await asyncio.wait_for(holder, 30)
    finally:
        release.set()
        server.should_exit = True
        await serving
        await chain.aclose()
    for response in timed_out:
        assert response.json()["result"]["isError"], response.text
        assert "[timeout]" in response.text
    assert not answered.json()["result"].get("isError"), answered.text
    left, answer_timeout, search_timeout, held = records
    assert [r.outcome.value for r in records] == [
        "stopped",
        "failed",
        "failed",
        "answered",
    ]
    assert [r.mode for r in records] == ["rag", "rag", "search", "rag"]
    # One record each: no query recorded twice.
    assert len({r.query_id for r in records}) == 4
    for record in (left, answer_timeout, search_timeout):
        assert record.user_id == "user-42"
        assert record.top_k == 3 and record.filter_keys == ["n_tokens"]
        assert record.requested_strategy == "local"
        assert record.namespace == "default" and record.question is not None
        # Final review D-8: no model call, so 0.0 as a query that ran and
        # called nothing records (null is a model without a price).
        assert record.usage is not None and record.usage.llm_calls == 0
        assert (record.cost_usd, record.unpriced_models) == (0.0, [])
    assert left.strategy == "local" and left.error_class is None
    assert answer_timeout.error_class == search_timeout.error_class == "timeout"
    # The answers' metrics: the stopped one no failure, the timeout one.
    assert [row["query_failed"] for row, _ in metrics.rows] == [0.0, 1.0, 0.0]
    assert [dims["Strategy"] for _, dims in metrics.rows] == ["local"] * 3


@requires_mcp
async def test_a_kg_answer_cut_at_the_backstop_is_recorded_once(
    index: Index, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Work that does not watch the deadline ends at the server's backstop:
    # the chain records the cancelled query as timed out, and the server
    # does not record it again.
    import asyncio

    from unified_kg_rag.application.retrieval import query_audit
    from unified_kg_rag.shared.exceptions import QueryTimeoutError

    records: list[Any] = []
    monkeypatch.setattr(query_audit, "audit_enabled", lambda: True)
    monkeypatch.setattr(query_audit, "emit", records.append)
    metrics = _Metrics()
    monkeypatch.setattr(index.providers, "metrics_sink", metrics)
    monkeypatch.setattr(mcp_tools, "_BACKSTOP_GRACE_SECONDS", 0.2)
    real_admit = GraphRAGChain._admit_query

    async def unwatched(self: GraphRAGChain, *args: Any, **kwargs: Any) -> Any:
        await asyncio.sleep(30)
        return await real_admit(self, *args, **kwargs)

    monkeypatch.setattr(GraphRAGChain, "_admit_query", unwatched)
    config = index.config.updated({"search.query_timeout_seconds": 0.3})
    chain = GraphRAGChain(config, providers=index.providers)
    try:
        with pytest.raises(QueryTimeoutError):
            await KnowledgeGraphTools(chain).answer(
                "가젯을 보관하는 곳은?", strategy="local"
            )
    finally:
        await chain.aclose()
    ((record,),) = [records]
    assert (record.outcome.value, record.error_class) == ("failed", "timeout")
    ((values, dimensions),) = metrics.rows
    assert values["query_failed"] == 1.0 and dimensions["error_class"] == "timeout"


@requires_mcp
async def test_a_caller_that_asks_for_progress_is_sent_the_steps(
    tools: KnowledgeGraphTools,
) -> None:
    # kg_answer sent nothing until its result, so a client could
    # not tell a slow call from a hung one, nor learn the query id early.
    from mcp import Client

    from unified_kg_rag.application.cli.mcp_server import build_mcp_server

    arguments = {"query": "Who ships parts to Depot?", "strategy": "local"}
    steps: list[str] = []

    async def collect(
        progress: float, total: float | None, message: str | None
    ) -> None:
        steps.append(str(message))

    async def broken(progress: float, total: float | None, message: str | None) -> None:
        raise RuntimeError("the client's callback failed")

    server = build_mcp_server(tools)
    async with Client(server, mode="legacy") as client:
        plain = await client.call_tool("kg_answer", arguments)
        reported = await client.call_tool(
            "kg_answer", arguments, progress_callback=collect
        )
        failing = await client.call_tool(
            "kg_answer", arguments, progress_callback=broken
        )
        searched = await client.call_tool(
            "kg_search", arguments, progress_callback=collect
        )
    for result in (plain, reported, failing, searched):
        assert not result.is_error, result.content
    # The same answer with and without progress, a failing callback too.
    assert plain.structured_content is not None
    for result in (reported, failing):
        assert result.structured_content is not None
        assert result.structured_content["answer"] == plain.structured_content["answer"]
    kinds = [step.split()[0] for step in steps]
    assert kinds[:3] == ["start", "routed", "sources"], steps
    assert steps[0] == f"start {reported.structured_content['query_id']}"
    assert steps[1] == "routed local"
    # kg_search: the strategy it ran.
    assert steps[-1] == "routed local"


async def test_a_call_without_a_progress_reader_reads_ainvoke(
    tools: KnowledgeGraphTools,
) -> None:
    # Without a caller that asked (no progressToken) the answer is read as
    # before: the events path is never taken.
    from unified_kg_rag.application.cli import mcp_tools

    def refuse(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("events read without a progress reader")

    tools.chain.aquery_events = refuse  # type: ignore[method-assign]
    result = await tools.answer("Who ships parts to Depot?", strategy="local")
    assert result.answer
    with mcp_tools.reporting_progress(None):
        assert (
            await tools.answer("Who ships parts to Depot?", strategy="local")
        ).answer


@requires_mcp
async def test_a_search_whose_store_reads_all_failed_fails_on_every_surface(
    index: Index, monkeypatch: pytest.MonkeyPatch
) -> None:
    # With every store search failing (a locked SQLite file), an
    # answer failed (RetrievalFailedError, exit 1, is_error) while a search
    # (Python asearch, run-rag --mode search, kg_search) succeeded with 0
    # results and exit 0, the outage read as an empty corpus slice.
    from mcp import Client

    from unified_kg_rag.application.cli.mcp_server import build_mcp_server
    from unified_kg_rag.application.retrieval.rag_chain import RAGInput
    from unified_kg_rag.shared.exceptions import RetrievalFailedError

    _lock_the_search_engine(monkeypatch)
    question = "Who stores widgets?"
    chain = index.chain()
    try:
        # global too: its report probe failed, which read as a namespace
        # without reports (``no_reports``, exit 0, "ingest with GraphRAG").
        for strategy in (
            SearchStrategy.NAIVE,
            SearchStrategy.MIX,
            SearchStrategy.GLOBAL,
        ):
            for call in (chain.asearch, chain.ainvoke):
                with pytest.raises(RetrievalFailedError, match="OperationalError"):
                    await call(RAGInput(query=question, search_strategy=strategy))
        tools = KnowledgeGraphTools(chain)
        async with Client(build_mcp_server(tools), mode="legacy") as client:
            for tool, arguments in (
                ("kg_search", {"strategy": "naive"}),
                ("kg_answer", {"strategy": "naive"}),
                # One call leaves out mix's keyword extraction: the outage
                # read as a decline at the limit.
                ("kg_answer", {"strategy": "mix", "limits": {"max_model_calls": 1}}),
            ):
                out = await client.call_tool(tool, {"query": question, **arguments})
                assert out.is_error, (tool, out.structured_content)
                text = out.content[0].text  # type: ignore[union-attr]
                assert f"Error executing tool {tool}: [failure]" in text, text
                # Named as a failed store read, not as an unexpected error.
                assert "A store read this query needed failed" in text, text
    finally:
        await chain.aclose()


def _lock_the_search_engine(
    monkeypatch: pytest.MonkeyPatch, only: str | None = None
) -> None:
    """Every search of the embedded engine fails, as on a locked file
    (``only``: the ``knn`` or the ``lexical`` searches alone)."""
    import sqlite3

    from unified_kg_rag.adapters.local.search_engine.engine import (
        SQLiteSearchEngine,
    )

    search = SQLiteSearchEngine.search

    def locked(self: Any, **kwargs: Any) -> dict[str, Any]:
        knn = "knn" in json.dumps(kwargs.get("body") or {})
        if only is None or knn == (only == "knn"):
            raise sqlite3.OperationalError("database is locked")
        return search(self, **kwargs)

    monkeypatch.setattr(SQLiteSearchEngine, "search", locked)


@pytest.mark.parametrize("only", ["knn", "lexical"])
async def test_a_query_whose_one_search_type_failed_answers_from_the_other(
    index: Index, monkeypatch: pytest.MonkeyPatch, only: str
) -> None:
    # One failed half of a hybrid search dropped the half that
    # answered, so a kNN-only (or BM25-only) fault failed every hybrid query
    # (RetrievalFailedError) instead of degrading it.
    from unified_kg_rag.application.retrieval.rag_chain import RAGInput

    _lock_the_search_engine(monkeypatch, only)
    question = "Who stores widgets?"
    chain = index.chain()
    try:
        for strategy in (
            SearchStrategy.NAIVE,
            SearchStrategy.MIX,
            SearchStrategy.LOCAL,
        ):
            found = await chain.asearch(
                RAGInput(query=question, search_strategy=strategy)
            )
            assert found.search_results.results, strategy
            assert found.metadata["degraded"], strategy
            answered = await chain.ainvoke(
                RAGInput(query=question, search_strategy=strategy)
            )
            assert answered.metadata.get("abstention_reason") is None, strategy
            assert answered.metadata["degraded"], strategy
    finally:
        await chain.aclose()


def test_run_rag_fails_a_search_whose_store_reads_all_failed(
    index: Index,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    # On run-rag, --mode search exited 0 with 0 results where
    # --mode rag exited 1.
    from unified_kg_rag.application.cli import run_rag_chain

    _lock_the_search_engine(monkeypatch)
    question = "Who stores widgets?"
    config = index.config.model_copy(deep=True)
    config.processing.ignore_errors = False
    monkeypatch.setattr(run_rag_chain, "load_cli_config", lambda _args: config)
    monkeypatch.setattr(
        run_rag_chain,
        "build_providers",
        lambda _config, **_kwargs: index.providers,
        raising=False,
    )
    for mode in ("search", "rag"):
        monkeypatch.setattr(
            sys,
            "argv",
            [
                "run-rag",
                "--query",
                question,
                "--search-strategy",
                "naive",
                "--mode",
                mode,
                "--output-format",
                "json",
            ],
        )
        with pytest.raises(SystemExit) as exited:
            run_rag_chain.main()
        assert exited.value.code == 1, mode
        document = json.loads(capsys.readouterr().out)
        assert document["exit_code"] == 1 and not document["success"], document
        assert document["error_class"] == "failure", document
        assert document["error_type"] == "RetrievalFailedError", document
