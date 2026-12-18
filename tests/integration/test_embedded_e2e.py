# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""``backend: local`` end to end on the embedded stores: no container, no AWS.

The preset's SQLite graph, vector and registry stores (files in ``tmp_path``)
serve a full ingest, an incremental run that adds, changes and deletes a
document, a refused run whose graph lost the registry's documents, every
search strategy, the evaluators and ``run-visualization``. The models are the
real Ollama adapters against a fake server (``FakeOllama``) and the reranker
a fake cross-encoder; every boto3 client, Bedrock factory and DynamoDB store
constructor is patched to fail, so the run proves local mode needs neither
AWS nor a running service.
"""

from __future__ import annotations

import asyncio
import json
import logging
import sys
import unicodedata
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import boto3
import httpx
import pytest
import yaml

from tests.fixtures.doc_status_records import all_records
from tests.fixtures.extras import VIZ_INSTALLED
from tests.fixtures.fakes.model_servers import FakeOllama
from tests.fixtures.fakes.rerank import FakeCrossEncoder
from tests.fixtures.store_backends import (
    RETRIEVERS,
    StoreHarness,
    backends,
    open_harness,
    point_at_harness_stores,
)
from tests.fixtures.text_units import stored_text_units
from tests.integration import test_ingestion_stages as stages
from unified_kg_rag.adapters.aws import bedrock as bedrock_module
from unified_kg_rag.adapters.aws import token_counter as token_counter_module
from unified_kg_rag.adapters.doc_status import dynamodb as dynamodb_module
from unified_kg_rag.adapters.doc_status.sqlite import SQLiteDocStatusStore
from unified_kg_rag.adapters.local.embeddings import OllamaEmbeddingFactory
from unified_kg_rag.adapters.local.models import OllamaLanguageModelFactory
from unified_kg_rag.adapters.local.rerank import CrossEncoderRerankFactory
from unified_kg_rag.adapters.local.search_engine import SQLiteSearchEngine
from unified_kg_rag.adapters.providers import Providers
from unified_kg_rag.adapters.storage.sqlite_graph_indexer import SQLiteGraphIndexer
from unified_kg_rag.application.bootstrap import build_providers
from unified_kg_rag.application.cli import run_visualization
from unified_kg_rag.application.ingestion import pipeline_stages as ps
from unified_kg_rag.application.ingestion.pipeline import DataIngestionPipeline
from unified_kg_rag.application.retrieval import graph_lookup
from unified_kg_rag.application.retrieval.rag_chain import (
    GraphRAGChain,
    RAGInput,
    RAGOutput,
)
from unified_kg_rag.domain.ingestion.report_references import (
    report_cited_ids,
    report_cited_records,
)
from unified_kg_rag.domain.models import (
    Config,
    DocStatus,
    EvaluationGroundTruth,
    EvaluationQuery,
    EvaluatorType,
    Methodology,
    PipelineConfig,
    PipelineContext,
    PipelineStageStatus,
    PipelineStageType,
    SearchStrategy,
    SearchType,
)
from unified_kg_rag.domain.models.config import (
    ChunkingStrategy,
    ChunkLengthUnit,
    LanguageCode,
)
from unified_kg_rag.domain.retrieval.degradation import DegradationStep
from unified_kg_rag.evaluation import EvaluationManager
from unified_kg_rag.shared.exceptions import (
    ConfigurationError,
    EmbeddingModelError,
    InvalidFilterError,
    ModelUnreachableError,
    StoreRequestRejectedError,
    query_failure_ids,
)

pytestmark = pytest.mark.integration

DIM = 32
NAMES = ("Vendor", "Buyer", "Depot", "Carrier")
ANSWER = "Depot stores gadgets for Vendor."


def _respond(system: str, human: str) -> str:
    """The fake model's answers: ingestion as in the stage tests, plus the
    query-time and judge prompts. Anything else (the answer generation and
    the reduce steps) raises, so ``FakeOllama`` answers ``ANSWER``."""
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
    if "KEY POINTS from the reports" in system:
        return json.dumps({"points": [{"description": ANSWER, "score": 90}]})
    if "DRIFT search primer" in system:
        return json.dumps(
            {
                "intermediate_answer": ANSWER,
                "score": 0.5,
                "follow_up_queries": ["What does Depot store for Vendor?"],
            }
        )
    if "You control the retrieval" in system:
        return json.dumps({"sufficient": True, "known_facts": [ANSWER]})
    if "You translate a question into a query plan" in system:
        # The structured strategy's planner: the entity the question names.
        return json.dumps(
            {
                "nodes": [{"var": "x", "mention": "Depot"}],
                "returns": {"kind": "rows"},
                "entities": ["Depot"],
            }
        )
    if "deciding whether the provided information is useful" in system:
        return json.dumps({"reason": "It names Depot.", "rating": 4})
    if "search convergence analyst" in system:
        return "0.9"
    return stages._respond(system, human)


@pytest.fixture
def no_aws(mocker) -> None:
    def forbid(target: Any, name: str) -> None:
        mocker.patch.object(
            target, name, side_effect=AssertionError(f"{target}.{name} called")
        )

    forbid(bedrock_module.BaseBedrockModelFactory, "__init__")
    forbid(token_counter_module.BedrockTokenCounter, "__init__")
    forbid(dynamodb_module.DynamoDBDocStatusStore, "__init__")
    forbid(boto3.Session, "client")


def _config(stores: Path, viz: Path) -> Config:
    # Only the models and the files are set; the stores are the preset's.
    config = Config(
        backend="local",
        models={
            "default": "synthetic-llm",
            "fast": "synthetic-fast",
            "embedding": {"model_id": "synthetic-embed", "dimension": DIM},
            "rerank": "synthetic-reranker",
        },
        providers={
            "graph": {"sqlite_path": str(stores / "graph.sqlite3")},
            "vector": {"sqlite_path": str(stores / "vector.sqlite3")},
            "doc_status": {
                "enabled": True,
                "sqlite_path": str(stores / "doc-status.sqlite3"),
            },
        },
    )
    chunking = config.processing.chunking
    chunking.chunker_type = ChunkingStrategy.SIMPLE
    # The sizes below count characters.
    chunking.length_unit = ChunkLengthUnit.CHARS
    chunking.fallback_chunk_size = 60
    chunking.chunk_overlap = 0
    chunking.min_chunk_size = 1
    config.processing.translation.enabled = False
    config.processing.gleaning.enabled = False
    config.processing.claim_extraction.enabled = False
    config.retry.ingestion_item.max_attempts = 1
    config.graph.visualization.outputs_directory = str(viz)
    return config


def _providers(config: Config, server: FakeOllama, encoder: FakeCrossEncoder):
    transport = httpx.MockTransport(server)
    return build_providers(
        config,
        llm_factory=OllamaLanguageModelFactory(config, transport=transport),
        embedding_factory=OllamaEmbeddingFactory(config, transport=transport),
        rerank_factory=CrossEncoderRerankFactory(
            config, loader=lambda *_, **__: encoder
        ),
    )


def _ingest(
    config: Config,
    providers: Providers,
    source: Path,
    cache: Path,
    confirm: Callable[[str], bool] | None = None,
) -> PipelineContext:
    pipeline = DataIngestionPipeline(
        config,
        PipelineConfig(
            stages_enabled=dict.fromkeys(PipelineStageType, True),
            local_directory=cache,
        ),
        source_directory=source,
        providers=providers,
        confirm=confirm,
    )
    for stage in pipeline.stages:
        if isinstance(stage, ps.GraphResolutionStage):
            stage.resolver.entity_resolver.use_process_pool = False
            stage.resolver.relationship_resolver.use_process_pool = False
    try:
        return pipeline.run(source, pipeline_id=cache.name)
    finally:
        pipeline.close()


def _errors(context: PipelineContext) -> str:
    return " ".join(r.error_message or "" for r in context.stage_results)


def _entity_names(providers: Providers) -> set[str]:
    graph = providers.build_graph_indexer()
    try:
        assert isinstance(graph, SQLiteGraphIndexer)
        return {name for _, name in graph.read_entity_names()}
    finally:
        graph.close()


def _stored(config: Config, providers: Providers, prefix: str) -> list[dict]:
    """Every document of the ``prefix`` index in the SQLite vector store."""
    vectors = providers.build_vector_indexer()
    try:
        client = vectors.opensearch_client
        assert isinstance(client, SQLiteSearchEngine)
        alias = vectors._get_name(prefix, None)
        return client.search(
            index=alias, body={"size": 100, "query": {"match_all": {}}}
        )["hits"]["hits"]
    finally:
        vectors.close()


def _stored_texts(config: Config, providers: Providers) -> set[str]:
    prefix = config.indexing.opensearch.text_units_index_prefix
    return {
        hit["_source"]["text"].strip() for hit in _stored(config, providers, prefix)
    }


def _stored_ids(config: Config, providers: Providers) -> set[str]:
    os_config = config.indexing.opensearch
    prefixes = (
        os_config.text_units_index_prefix,
        os_config.entities_index_prefix,
        os_config.relationships_index_prefix,
        os_config.community_reports_index_prefix,
    )
    return {
        hit["_id"] for prefix in prefixes for hit in _stored(config, providers, prefix)
    }


def _registry(providers: Providers) -> dict[str, DocStatus]:
    registry = providers.build_doc_status()
    assert isinstance(registry, SQLiteDocStatusStore)
    return {r.file_path: r.status for r in all_records(registry)}


def _ask(chain: GraphRAGChain, strategy: SearchStrategy) -> RAGOutput:
    out = chain.invoke(
        RAGInput(
            query="Who stores the gadgets for Vendor?",
            search_strategy=strategy,
        )
    )
    assert isinstance(out, RAGOutput), strategy
    return out


def _ask_every_strategy(
    chain: GraphRAGChain, server: FakeOllama, stored_ids: set[str]
) -> None:
    """Ask every search strategy: each answers from the stores, cites only
    ``stored_ids`` and reports the model usage the server served."""
    for strategy in SearchStrategy:
        answers_before = server.answers
        calls_before = len(server.chat_models)
        tokens_before = (server.input_tokens, server.output_tokens)
        out = _ask(chain, strategy)
        assert out.answer == ANSWER, strategy
        # The query's usage is exactly what the model server served.
        usage = out.metadata["usage"]
        assert usage["llm_calls"] == len(server.chat_models) - calls_before
        assert (usage["input_tokens"], usage["output_tokens"]) == (
            server.input_tokens - tokens_before[0],
            server.output_tokens - tokens_before[1],
        ), strategy
        # Rerank and embedding requests count under their own roles, and
        # are no calls.
        assert set(usage["by_role"]) - {"rerank", "embedding"} == {"query"}, strategy
        for role in ("rerank", "embedding"):
            assert usage["by_role"].get(role, {}).get("llm_calls", 0) == 0
        assert server.answers > answers_before, strategy
        assert out.search_results.results, strategy
        # Cited: the sources are stored artifacts (and the structured
        # strategy's query result, computed from them).
        cited = {
            source["source"]
            for source in out.sources
            if source["metadata"].get("section_type") != "query_result"
        }
        assert cited and cited <= stored_ids, strategy
        if strategy is SearchStrategy.STRUCTURED:
            assert out.metadata["structured"]["status"] == "answered"
            assert out.metadata["structured"]["linked"]["x"]
            # The query result is numbered like any evidence section, and
            # its citation names the documents its rows rest on.
            (table,) = [c for c in out.citations if c.section_type == "query_result"]
            assert table.documents, table
            assert table.text_unit_ids, table
            assert set(table.text_unit_ids) <= stored_ids
        # AUTO is routed by the model's answer ("local").
        expected = "local" if strategy is SearchStrategy.AUTO else strategy.value
        assert out.metadata["search_strategy"] == expected


def _render(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    data: Path,
    *renderers: str,
    output: str = "rendered",
) -> int:
    """Run ``run-visualization`` on ``data`` (with ``--renderers`` when
    ``renderers`` are given) into ``output``; its exit code."""
    config_path = tmp_path / "viz.yaml"
    config_path.write_text(
        yaml.safe_dump({"logging": {"log_to_file": False}}), encoding="utf-8"
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run-visualization",
            "--data-path",
            str(data),
            "--output-directory",
            str(tmp_path / output),
            "--config-path",
            str(config_path),
            *(["--renderers", *renderers] if renderers else []),
        ],
    )
    return int(run_visualization.main())


def test_local_mode_runs_end_to_end_on_the_embedded_stores(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    no_aws,
) -> None:
    stores, viz = tmp_path / "stores", tmp_path / "viz-data"
    config = _config(stores, viz)
    # Every strategy is asked: raptor's tree too.
    config.indexing.methodologies = [*config.indexing.methodologies, Methodology.RAPTOR]
    assert (config.providers.graph.kind, config.providers.vector.kind) == (
        "sqlite",
        "sqlite",
    )
    server = FakeOllama(_respond, ANSWER, DIM)
    encoder = FakeCrossEncoder("synthetic-reranker")
    providers = _providers(config, server, encoder)
    source = tmp_path / "corpus"
    source.mkdir()
    (source / "contract.txt").write_text("Vendor supplies widgets to Buyer.")
    (source / "logistics.txt").write_text("Depot stores widgets for Vendor.")

    # Full ingest: every artifact lands in the SQLite files.
    context = _ingest(config, providers, source, tmp_path / "run-1")
    assert context.status is PipelineStageStatus.COMPLETED, _errors(context)
    assert _entity_names(providers) == {"Vendor", "Buyer", "Depot"}
    assert _stored_texts(config, providers) == {
        "Vendor supplies widgets to Buyer.",
        "Depot stores widgets for Vendor.",
    }
    assert _registry(providers) == {
        "contract.txt": DocStatus.PROCESSED,
        "logistics.txt": DocStatus.PROCESSED,
    }
    assert {p.name for p in stores.iterdir()} >= {
        "graph.sqlite3",
        "vector.sqlite3",
        "doc-status.sqlite3",
    }

    # Incremental: one document added, one changed, one deleted.
    (source / "freight.txt").write_text("Carrier moves gadgets for Depot.")
    (source / "logistics.txt").write_text(ANSWER)
    (source / "contract.txt").unlink()
    context = _ingest(config, providers, source, tmp_path / "run-2")
    assert context.status is PipelineStageStatus.COMPLETED, _errors(context)
    incremental_run = context.pipeline_id
    delta = context.incremental_delta
    assert delta is not None
    assert (len(delta.new), len(delta.changed), len(delta.deleted)) == (1, 1, 1)
    # Buyer appeared only in the deleted document; Vendor is still referenced.
    assert _entity_names(providers) == {"Vendor", "Depot", "Carrier"}
    texts = {ANSWER, "Carrier moves gadgets for Depot."}
    assert _stored_texts(config, providers) == texts
    registry = {
        "logistics.txt": DocStatus.PROCESSED,
        "freight.txt": DocStatus.PROCESSED,
    }
    assert _registry(providers) == registry

    # A graph that lost the registry's documents (another graph file here)
    # is refused before any store write: the vector store and the indexed
    # documents' records stay as they were, and the new document has only
    # the record of the attempt the run opened (removed once it is gone).
    (source / "extra.txt").write_text("Vendor ships gadgets.")
    lost = config.model_copy(deep=True)
    lost.providers.graph.sqlite_path = str(tmp_path / "empty-graph.sqlite3")
    lost_providers = _providers(lost, server, encoder)
    context = _ingest(lost, lost_providers, source, tmp_path / "run-3")
    assert context.status is PipelineStageStatus.FAILED
    assert "graph store does not hold" in _errors(context)
    assert _entity_names(lost_providers) == set()
    assert _stored_texts(config, providers) == texts
    assert _registry(providers) == {**registry, "extra.txt": DocStatus.PENDING}
    (source / "extra.txt").unlink()

    # Every strategy answers from the stores and cites what it used.
    stored_ids = _stored_ids(config, providers)
    chain = GraphRAGChain(config, providers=providers)
    try:
        _ask_every_strategy(chain, server, stored_ids)
        assert encoder.calls >= 1
        assert set(server.embed_models) == {"synthetic-embed"}

        # A query that names no search type searches with the config's; one
        # that names it, with its own.
        assert _ask(chain, SearchStrategy.NAIVE).search_results.query.search_type is (
            SearchType.HYBRID
        )
        config.search.search_type = SearchType.LEXICAL
        assert _ask(chain, SearchStrategy.NAIVE).search_results.query.search_type is (
            SearchType.LEXICAL
        )
        named = chain.invoke(
            RAGInput(
                query="Who stores the gadgets for Vendor?",
                search_strategy=SearchStrategy.NAIVE,
                search_type=SearchType.VECTOR,
            )
        )
        assert named.search_results.query.search_type is SearchType.VECTOR
        config.search.search_type = SearchType.HYBRID

        # A new question's embedding requests count in its usage, one per
        # request the server served.
        requests_before = len(server.embed_models)
        fresh = chain.invoke(
            RAGInput(
                query="Which depot keeps the widgets?",
                search_strategy=SearchStrategy.NAIVE,
            )
        )
        embedding = fresh.metadata["usage"]["by_role"]["embedding"]
        assert (
            embedding["embedding_calls"] == len(server.embed_models) - requests_before
        )
        assert embedding["embedding_calls"] >= 1
        assert embedding["embedding_input_tokens"] >= 1
        assert embedding["embedding_estimated_calls"] == embedding["embedding_calls"]

        # The default evaluators, with sources resolved to file names
        # through the SQLite vector store.
        config.evaluation.enabled_evaluators = [
            EvaluatorType.RETRIEVAL,
            EvaluatorType.ANSWER_MATCH,
            EvaluatorType.GRAPH_AWARE,
        ]
        config.evaluation.outputs_directory = str(tmp_path / "eval")
        manager = EvaluationManager(config, rag_chain=chain)
        queries = [
            EvaluationQuery(
                query_id="q1",
                question="Who stores the gadgets for Vendor?",
                metadata={"search_strategy": "local"},
            )
        ]
        truths = [
            EvaluationGroundTruth(
                query_id="q1",
                ground_truth=ANSWER,
                reference_sources=["logistics.txt"],
                expected_entities=["Depot", "Vendor"],
            )
        ]
        calls_before = len(server.chat_models)
        results, _, summary = asyncio.run(
            manager.evaluate_dataset(queries, truths, show_progress=False)
        )
    finally:
        chain.close()

    # Per-query usage on the result; the run's answers and judge calls apart.
    assert results[0].usage is not None and results[0].usage.llm_calls >= 1
    answering, scoring = summary.usage["answer_generation"], summary.usage["scoring"]
    assert answering == results[0].usage
    assert answering.llm_calls + scoring.llm_calls == (
        len(server.chat_models) - calls_before
    )

    # The manifest names the index the run was scored against: the last
    # successful ingestion (the refused run 3 wrote nothing).
    build = summary.run_manifest["index"]["default"]
    assert (build["pipeline_id"], build["mode"], build["documents"]) == (
        incremental_run,
        "incremental",
        2,
    )
    stats = summary.metric_statistics
    assert stats["hit_at_k"]["mean"] == 1.0
    assert stats["exact_match"]["mean"] == 1.0
    assert stats["entity_coverage"]["mean"] == 1.0
    cited = {name for rank in results[0].retrieved_source_ids for name in rank}
    assert cited == {"logistics.txt", "freight.txt"}

    # run-visualization renders the exported graph. Without the viz extra
    # the default renderers leave out interactive with a WARNING and write
    # the static charts; naming interactive still exits 2 naming the extra.
    data = viz / "visualization_data.json"
    assert data.is_file()
    with caplog.at_level("WARNING"):
        assert _render(tmp_path, monkeypatch, data) == 0
    rendered = sorted(p.name for p in (tmp_path / "rendered").iterdir())
    assert "degree_distribution.html" in rendered
    if VIZ_INSTALLED:
        assert "interactive_graph.html" in rendered
    else:
        assert "interactive_graph.html" not in rendered
        assert "Skipping the 'interactive' renderer" in caplog.text
        assert "--extra viz" in caplog.text
        code = _render(tmp_path, monkeypatch, data, "interactive", output="explicit")
        assert code == 2


@pytest.fixture(params=backends(RETRIEVERS))
def store_harness(
    request: pytest.FixtureRequest, tmp_path: Path
) -> Iterator[StoreHarness]:
    yield from open_harness(request.param, tmp_path / "harness")


def test_ingest_update_and_every_strategy_on_each_store_backend(
    tmp_path: Path, no_aws, store_harness: StoreHarness
) -> None:
    # The embedded run above, on each store backend with retrievers: the
    # SQLite files and (LOCAL_STORES=1) Gremlin Server and OpenSearch. A
    # full ingest, an incremental run that adds, changes and deletes a
    # document, then every strategy over what it left.
    harness = store_harness
    config = _config(tmp_path / "stores", tmp_path / "viz-data")
    config.indexing.methodologies = [*config.indexing.methodologies, Methodology.RAPTOR]
    point_at_harness_stores(config, harness)
    server = FakeOllama(_respond, ANSWER, DIM)
    encoder = FakeCrossEncoder("synthetic-reranker")
    providers = _providers(config, server, encoder)
    source = tmp_path / "corpus"
    source.mkdir()
    (source / "contract.txt").write_text("Vendor supplies widgets to Buyer.")
    (source / "logistics.txt").write_text("Depot stores widgets for Vendor.")

    def entity_names() -> set[str]:
        graph = providers.build_graph_indexer()
        try:
            return {name for _, name in graph.read_entity_names()}
        finally:
            graph.close()

    def texts() -> set[str]:
        vectors = providers.build_vector_indexer()
        try:
            rows = stored_text_units(vectors, None, fields=["text"])
        finally:
            vectors.close()
        return {row["text"].strip() for row in rows}

    context = _ingest(config, providers, source, tmp_path / "run-1")
    assert context.status is PipelineStageStatus.COMPLETED, _errors(context)
    assert entity_names() == {"Vendor", "Buyer", "Depot"}
    assert texts() == {
        "Vendor supplies widgets to Buyer.",
        "Depot stores widgets for Vendor.",
    }

    (source / "freight.txt").write_text("Carrier moves gadgets for Depot.")
    (source / "logistics.txt").write_text(ANSWER)
    (source / "contract.txt").unlink()
    context = _ingest(config, providers, source, tmp_path / "run-2")
    assert context.status is PipelineStageStatus.COMPLETED, _errors(context)
    delta = context.incremental_delta
    assert delta is not None
    assert (len(delta.new), len(delta.changed), len(delta.deleted)) == (1, 1, 1)
    assert entity_names() == {"Vendor", "Depot", "Carrier"}
    assert texts() == {ANSWER, "Carrier moves gadgets for Depot."}
    assert _registry(providers) == {
        "logistics.txt": DocStatus.PROCESSED,
        "freight.txt": DocStatus.PROCESSED,
    }
    # The run wrote to the harness's stores: they hold its entities, and
    # the stored ids the answers may cite.
    assert len(harness.stored_ids("graph.entities")) == 3
    stored_ids = set().union(
        *(
            harness.stored_ids(kind)
            for kind in ("text_units", "entities", "relationships", "community_reports")
        )
    )

    chain = GraphRAGChain(config, providers=providers)
    try:
        _ask_every_strategy(chain, server, stored_ids)
    finally:
        chain.close()
    assert encoder.calls >= 1


def _refusing(monkeypatch: pytest.MonkeyPatch, refused: Any) -> None:
    """Have the embedded engine refuse an index whose body ``refused``
    matches, as OpenSearch refuses a setting, vector method or analyzer it
    does not know (the embedded engine ignores all but max_result_window)."""
    create = SQLiteSearchEngine.create_index

    def strict(self, index, body, *, exist_ok=True):
        if reason := refused(body):
            raise StoreRequestRejectedError(reason, reason="illegal_argument_exception")
        return create(self, index, body, exist_ok=exist_ok)

    monkeypatch.setattr(SQLiteSearchEngine, "create_index", strict)


def _fields(body: dict[str, Any]) -> list[dict[str, Any]]:
    return list(body.get("mappings", {}).get("properties", {}).values())


def _settings_typo(config: Config) -> None:
    config.indexing.opensearch.index_settings = {"refresh_intervl": "1s"}


def _refused_settings(body: dict[str, Any]) -> str | None:
    if "refresh_intervl" in body["settings"]:
        return "unknown setting [index.refresh_intervl]"
    return None


# A value the config takes that the cluster refuses: lucene has no linf
# space (its HNSW ceilings, m above 512 and the like, the config refuses).
_LUCENE_UNSUPPORTED_SPACE = "linf"


def _vector_method(config: Config) -> None:
    config.indexing.opensearch.vector_search = {
        **config.indexing.opensearch.vector_search,
        "space_type": _LUCENE_UNSUPPORTED_SPACE,
    }


def _refused_method(body: dict[str, Any]) -> str | None:
    for field in _fields(body):
        if (
            field.get("type") == "knn_vector"
            and field["method"].get("space_type") == _LUCENE_UNSUPPORTED_SPACE
        ):
            return (
                f"Validation Failed: 1: [lucene] does not support space type "
                f"[{_LUCENE_UNSUPPORTED_SPACE}];"
            )
    return None


def _missing_analyzer(config: Config) -> None:
    config.indexing.opensearch.language_analyzers = {"en": "no_such_analyzer"}


def _refused_analyzer(body: dict[str, Any]) -> str | None:
    if any(field.get("analyzer") == "no_such_analyzer" for field in _fields(body)):
        return "analyzer [no_such_analyzer] has not been configured in mappings"
    return None


@pytest.mark.parametrize(
    ("change", "refused", "named"),
    [
        (_settings_typo, _refused_settings, "refresh_intervl"),
        # The probe index had no fields, so these passed it.
        (_vector_method, _refused_method, _LUCENE_UNSUPPORTED_SPACE),
        (_missing_analyzer, _refused_analyzer, "no_such_analyzer"),
    ],
    ids=["index-setting", "vector-method", "analyzer"],
)
def test_a_reset_with_a_refused_index_fails_before_any_model_call(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, no_aws, change, refused, named
) -> None:
    # Only a missing extraction-records index was created before extraction,
    # so a reset (or an incremental run) over a built namespace extracted and
    # summarized the corpus again before the indexing stage's first index
    # creation was refused.
    config = _config(tmp_path / "stores", tmp_path / "viz-data")
    server = FakeOllama(_respond, ANSWER, DIM)
    encoder = FakeCrossEncoder("synthetic-reranker")
    source = tmp_path / "corpus"
    source.mkdir()
    (source / "contract.txt").write_text("Vendor supplies widgets to Buyer.")
    context = _ingest(
        config, _providers(config, server, encoder), source, tmp_path / "run-1"
    )
    assert context.status is PipelineStageStatus.COMPLETED, _errors(context)

    _refusing(monkeypatch, refused)
    # A new document: extracting it would be a model call.
    (source / "logistics.txt").write_text("Depot stores widgets for Vendor.")
    typo = config.model_copy(deep=True)
    typo.indexing.reset = True
    change(typo)
    calls = len(server.chat_models), len(server.embed_models)
    with pytest.raises(StoreRequestRejectedError, match=named):
        _ingest(typo, _providers(typo, server, encoder), source, tmp_path / "run-2")

    assert (len(server.chat_models), len(server.embed_models)) == calls


def test_an_incremental_run_with_nothing_to_extract_is_not_checked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, no_aws
) -> None:
    # A deletion-only or unchanged delta creates no index: its deletions go
    # to the live ones, so a setting the engine would refuse does not stop it.
    config = _config(tmp_path / "stores", tmp_path / "viz-data")
    server = FakeOllama(_respond, ANSWER, DIM)
    encoder = FakeCrossEncoder("synthetic-reranker")
    source = tmp_path / "corpus"
    source.mkdir()
    (source / "contract.txt").write_text("Vendor supplies widgets to Buyer.")
    (source / "logistics.txt").write_text("Depot stores widgets for Vendor.")
    context = _ingest(
        config, _providers(config, server, encoder), source, tmp_path / "run-1"
    )
    assert context.status is PipelineStageStatus.COMPLETED, _errors(context)

    _refusing(monkeypatch, _refused_settings)
    (source / "logistics.txt").unlink()
    typo = config.model_copy(deep=True)
    _settings_typo(typo)
    context = _ingest(
        typo, _providers(typo, server, encoder), source, tmp_path / "run-2"
    )
    assert context.status is PipelineStageStatus.COMPLETED, _errors(context)


def test_a_refused_index_setting_fails_before_translation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, no_aws
) -> None:
    # The settings were checked when graph_extraction prepared its records
    # store, after translation had translated every text unit (a run the
    # user then reran without --pipeline-id paid for them again). The run
    # now checks them before its first stage that may call a model.
    config = _config(tmp_path / "stores", tmp_path / "viz-data")
    config.processing.translation.enabled = True
    config.processing.translation.source_language = LanguageCode.KO
    config.processing.translation.target_language = LanguageCode.EN
    _settings_typo(config)
    server = FakeOllama(_respond, ANSWER, DIM)
    encoder = FakeCrossEncoder("synthetic-reranker")
    source = tmp_path / "corpus"
    source.mkdir()
    (source / "contract.txt").write_text("Vendor supplies widgets to Buyer.")
    _refusing(monkeypatch, _refused_settings)

    with pytest.raises(StoreRequestRejectedError, match="refresh_intervl"):
        _ingest(config, _providers(config, server, encoder), source, tmp_path / "run")

    assert server.chat_models == []
    assert server.embed_models == []


def _translate_to_korean(config: Config) -> None:
    config.processing.translation.enabled = True
    config.processing.translation.source_language = LanguageCode.EN
    config.processing.translation.target_language = LanguageCode.KO


def _other_embedding_dimension(config: Config) -> None:
    config.models.embedding.dimension = DIM * 2


@pytest.mark.parametrize(
    ("change", "named"),
    [
        (_translate_to_korean, "other language settings"),
        (_other_embedding_dimension, "holds embeddings of"),
    ],
    ids=["translation", "embedding"],
)
def test_an_incremental_run_over_other_live_indices_fails_before_any_model_call(
    tmp_path: Path, no_aws, change, named: str
) -> None:
    # The live indices' settings were compared with the run's in the
    # indexing stage only: an incremental run with another translation,
    # analyzer or embedding setting re-translated and re-extracted the whole
    # corpus first. The reset the error recommends then pays for it once.
    config = _config(tmp_path / "stores", tmp_path / "viz-data")
    server = FakeOllama(_respond, ANSWER, DIM)
    encoder = FakeCrossEncoder("synthetic-reranker")
    source = tmp_path / "corpus"
    source.mkdir()
    (source / "contract.txt").write_text("Vendor supplies widgets to Buyer.")
    context = _ingest(
        config, _providers(config, server, encoder), source, tmp_path / "run-1"
    )
    assert context.status is PipelineStageStatus.COMPLETED, _errors(context)

    (source / "logistics.txt").write_text("Depot stores widgets for Vendor.")
    changed = config.model_copy(deep=True)
    change(changed)
    if changed.models.embedding.dimension != DIM:
        server = FakeOllama(_respond, ANSWER, changed.models.embedding.dimension)
    calls = len(server.chat_models), len(server.embed_models)
    with pytest.raises(ConfigurationError, match=named):
        _ingest(
            changed, _providers(changed, server, encoder), source, tmp_path / "run-2"
        )
    assert (len(server.chat_models), len(server.embed_models)) == calls

    changed.indexing.reset = True
    context = _ingest(
        changed, _providers(changed, server, encoder), source, tmp_path / "run-3"
    )
    assert context.status is PipelineStageStatus.COMPLETED, _errors(context)


def test_an_incremental_run_at_the_shard_cap_writes_into_its_live_indices(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, no_aws
) -> None:
    # The run always created a probe index, so a cluster with no room for
    # another index refused an incremental run that creates none.
    config = _config(tmp_path / "stores", tmp_path / "viz-data")
    server = FakeOllama(_respond, ANSWER, DIM)
    encoder = FakeCrossEncoder("synthetic-reranker")
    source = tmp_path / "corpus"
    source.mkdir()
    (source / "contract.txt").write_text("Vendor supplies widgets to Buyer.")
    built = config.model_copy(deep=True)
    built.indexing.reset = True  # a full build: every index exists
    context = _ingest(
        built, _providers(built, server, encoder), source, tmp_path / "run-1"
    )
    assert context.status is PipelineStageStatus.COMPLETED, _errors(context)

    _refusing(
        monkeypatch,
        lambda _: "validation_exception: this action would add [1] total shards, "
        "but this cluster currently has [9]/[9] maximum shards open;",
    )
    (source / "logistics.txt").write_text("Depot stores widgets for Vendor.")
    context = _ingest(
        config, _providers(config, server, encoder), source, tmp_path / "run-2"
    )
    assert context.status is PipelineStageStatus.COMPLETED, _errors(context)

    calls = len(server.chat_models)
    with pytest.raises(StoreRequestRejectedError, match="max_shards_per_node"):
        _ingest(built, _providers(built, server, encoder), source, tmp_path / "run-3")
    assert len(server.chat_models) == calls


def test_a_global_answers_report_sources_name_the_records_their_findings_cite(
    tmp_path: Path, no_aws
) -> None:
    # The findings' [Data: ...] references were resolved to record ids at
    # indexing and then dropped: a report source could not say which
    # entities and relationships its findings rest on.
    config = _config(tmp_path / "stores", tmp_path / "viz-data")

    def respond(system: str, human: str) -> str:
        if "community analysis" in system:
            return stages._REPORT.replace(
                "Vendor works with Buyer and Depot.",
                "Vendor works with Buyer and Depot "
                "[Data: Entities (1, 2); Relationships (1, +more)].",
            )
        return _respond(system, human)

    server = FakeOllama(respond, ANSWER, DIM)
    providers = _providers(config, server, FakeCrossEncoder("synthetic-reranker"))
    source = tmp_path / "corpus"
    source.mkdir()
    (source / "contract.txt").write_text("Vendor supplies widgets to Buyer.")
    (source / "logistics.txt").write_text("Depot stores widgets for Vendor.")
    context = _ingest(config, providers, source, tmp_path / "run-1")
    assert context.status is PipelineStageStatus.COMPLETED, _errors(context)

    os_config = config.indexing.opensearch
    stored = {
        prefix: {hit["_id"] for hit in _stored(config, providers, prefix)}
        for prefix in (
            os_config.entities_index_prefix,
            os_config.relationships_index_prefix,
        )
    }
    # Map even the one report, so the answer reads its key point.
    config.search.global_search.map_reduce_min_results = 1
    chain = GraphRAGChain(config, providers=providers)
    try:
        out = _ask(chain, SearchStrategy.GLOBAL)
    finally:
        chain.close()
    reports = [
        source["metadata"]
        for source in out.sources
        if source["metadata"].get("section_type") == "community"
    ]
    assert reports, out.sources
    for metadata in reports:
        entity_ids, relationship_ids = report_cited_ids(metadata)
        assert len(entity_ids) == 2 and len(relationship_ids) == 1, metadata
        assert set(entity_ids) <= stored[os_config.entities_index_prefix]
        assert set(relationship_ids) <= stored[os_config.relationships_index_prefix]
        # The references left the searched text; the source keeps each
        # finding's ids, not its text again.
        assert "[Data:" not in metadata["full_content"]
        assert all(
            set(finding) <= {"entity_ids", "relationship_ids"}
            for finding in metadata["findings"]
        )
    # Each key point cites the text units of the records its reports'
    # findings cite (read from the stores), not the reports' communities.
    units = {
        hit["_id"]: hit["_source"]["text_unit_ids"]
        for prefix in stored
        for hit in _stored(config, providers, prefix)
    }
    points = [
        r.metadata for r in out.search_results.results if r.metadata.get("synthesized")
    ]
    assert points, out.search_results.results
    for point in points:
        cited = {
            unit
            for metadata in reports
            if str(metadata.get("id")) in point["report_ids"]
            for record in report_cited_records(metadata)
            for unit in units.get(record[1], [])
        }
        assert cited and set(point["text_unit_ids"]) == cited, point


def test_a_key_point_names_only_the_documents_its_findings_cite(
    tmp_path: Path, no_aws
) -> None:
    # rv5 M1: a key point named every document of its report's community
    # (membership). Its finding cites one relationship, stated by one of
    # three documents (one in Korean, one in Japanese): the point names it.
    config = _config(tmp_path / "stores", tmp_path / "viz-data")
    config.search.global_search.map_reduce_min_results = 1

    def respond(system: str, human: str) -> str:
        if "community analysis" in system:
            return stages._REPORT.replace(
                "Vendor works with Buyer and Depot.",
                "Vendor works with Buyer and Depot [Data: Relationships (1)].",
            )
        return _respond(system, human)

    server = FakeOllama(respond, ANSWER, DIM)
    providers = _providers(config, server, FakeCrossEncoder("synthetic-reranker"))
    source = tmp_path / "corpus"
    source.mkdir()
    (source / "contract.ko.txt").write_text("Vendor supplies widgets to Buyer. 공급사.")
    (source / "logistics.txt").write_text("Depot stores widgets for Vendor.")
    (source / "freight.ja.txt").write_text("Carrier moves gadgets for Depot. 運送業者.")
    context = _ingest(config, providers, source, tmp_path / "run-1")
    assert context.status is PipelineStageStatus.COMPLETED, _errors(context)

    os_config = config.indexing.opensearch
    relationships = {
        hit["_id"]: hit["_source"]["text_unit_ids"]
        for hit in _stored(config, providers, os_config.relationships_index_prefix)
    }
    chain = GraphRAGChain(config, providers=providers)
    try:
        out = _ask(chain, SearchStrategy.GLOBAL)
    finally:
        chain.close()
    reports = {
        str(r.source): r.metadata
        for r in out.search_results.results
        if r.retriever_type == "community"
    }
    points = [
        r.metadata for r in out.search_results.results if r.metadata.get("synthesized")
    ]
    assert points and reports
    for point in points:
        credited = [reports[i] for i in point["report_ids"] if i in reports]
        membership = {u for m in credited for u in m["text_unit_ids"]}
        (cited,) = {r for m in credited for _, r in report_cited_records(m)}
        assert point["text_unit_ids"] == relationships[cited]
        assert set(point["text_unit_ids"]) < membership


def test_a_query_without_a_suffix_reads_the_configs_index_value(
    tmp_path: Path, no_aws
) -> None:
    # Ingestion wrote the namespace of processing.document_parsing.namespace;
    # a query without a suffix (the console's Ask page sends none) read
    # 'default' and failed with IndexNotFoundError after a successful ingest.
    config = _config(tmp_path / "stores", tmp_path / "viz-data")
    config.processing.document_parsing.namespace = "tenant"
    server = FakeOllama(_respond, ANSWER, DIM)
    providers = _providers(config, server, FakeCrossEncoder("synthetic-reranker"))
    source = tmp_path / "corpus"
    source.mkdir()
    (source / "logistics.txt").write_text("Depot stores gadgets for Vendor.")
    context = _ingest(config, providers, source, tmp_path / "run-1")
    assert context.status is PipelineStageStatus.COMPLETED, _errors(context)

    chain = GraphRAGChain(config, providers=providers)
    try:
        record = asyncio.run(chain.aread_build_record(None))
        out = _ask(chain, SearchStrategy.LOCAL)
    finally:
        chain.close()
    assert record is not None
    assert out.answer == ANSWER and out.sources, out.metadata
    assert not out.metadata.get("error"), out.metadata


def _down(request: httpx.Request) -> httpx.Response:
    """A model server that is not running."""
    raise httpx.ConnectError("All connection attempts failed", request=request)


def _down_providers(config: Config) -> Providers:
    """The providers of ``_providers`` with every model call refused."""
    transport = httpx.MockTransport(_down)
    return build_providers(
        config,
        llm_factory=OllamaLanguageModelFactory(config, transport=transport),
        embedding_factory=OllamaEmbeddingFactory(config, transport=transport),
        rerank_factory=CrossEncoderRerankFactory(
            config, loader=lambda *_, **__: FakeCrossEncoder("synthetic-reranker")
        ),
    )


def test_an_unreachable_model_server_fails_ingestion_before_any_extraction(
    tmp_path: Path, no_aws
) -> None:
    # Regression (rv7 features M1): the embedding probe swallowed the
    # transport error, the stages retried for minutes, and the run ended
    # with "processed 2 inputs but produced 0 outputs".
    config = _config(tmp_path / "stores", tmp_path / "viz-data")
    providers = _down_providers(config)
    source = tmp_path / "corpus"
    source.mkdir()
    (source / "logistics.txt").write_text("Depot stores gadgets for Vendor.")
    with pytest.raises(ModelUnreachableError) as raised:
        _ingest(config, providers, source, tmp_path / "run-1")
    message = str(raised.value)
    assert (
        "providers.llm and providers.embedding (ollama at http://localhost:11434)"
        in message
    )
    assert "ollama serve" in message and "synthetic-embed" in message
    # Before any extraction: no stage ran.
    assert not (tmp_path / "stores" / "graph.sqlite3").exists()


def test_an_unreachable_model_server_names_itself_at_query_time(
    tmp_path: Path, no_aws
) -> None:
    config = _config(tmp_path / "stores", tmp_path / "viz-data")
    server = FakeOllama(_respond, ANSWER, DIM)
    providers = _providers(config, server, FakeCrossEncoder("synthetic-reranker"))
    source = tmp_path / "corpus"
    source.mkdir()
    (source / "logistics.txt").write_text("Depot stores gadgets for Vendor.")
    context = _ingest(config, providers, source, tmp_path / "run-1")
    assert context.status is PipelineStageStatus.COMPLETED, _errors(context)

    down = _down_providers(config)
    chain = GraphRAGChain(config, providers=down)
    try:
        with pytest.raises(ModelUnreachableError, match="ollama serve"):
            _ask(chain, SearchStrategy.LOCAL)
    finally:
        chain.close()
    config.processing.ignore_errors = True
    chain = GraphRAGChain(config, providers=down)
    try:
        out = _ask(chain, SearchStrategy.LOCAL)
    finally:
        chain.close()
    assert out.metadata["error"] is True
    assert out.metadata["error_type"] == "ModelUnreachableError"
    assert out.metadata["error_class"] == "model_unreachable"


def test_concurrent_same_text_queries_each_name_their_own_failure(
    tmp_path: Path, no_aws
) -> None:
    # Two queries of one text share the query embedding in flight; with the
    # embedder down each must raise its own error, tagged with its own ids,
    # not the other query's.
    config = _config(tmp_path / "stores", tmp_path / "viz-data")
    server = FakeOllama(_respond, ANSWER, DIM)
    providers = _providers(config, server, FakeCrossEncoder("synthetic-reranker"))
    source = tmp_path / "corpus"
    source.mkdir()
    (source / "logistics.txt").write_text("Depot stores gadgets for Vendor.")
    context = _ingest(config, providers, source, tmp_path / "run-1")
    assert context.status is PipelineStageStatus.COMPLETED, _errors(context)

    def down(_texts: list[str]) -> list[list[float]]:
        raise RuntimeError("embedder down")

    server.embedder.embed_documents = down  # type: ignore[method-assign]
    chain = GraphRAGChain(config, providers=providers)

    async def pairs() -> list[list[BaseException]]:
        found = []
        try:
            for strategy in (SearchStrategy.SIMPLE, SearchStrategy.NAIVE):
                query = RAGInput(
                    query="가젯을 보관하는 곳은 어디?", search_strategy=strategy
                )
                outcomes = await asyncio.gather(
                    chain.ainvoke(query), chain.ainvoke(query), return_exceptions=True
                )
                assert all(isinstance(o, BaseException) for o in outcomes), outcomes
                found.append([o for o in outcomes if isinstance(o, BaseException)])
        finally:
            await chain.aclose()
        return found

    for first, second in asyncio.run(pairs()):
        assert first is not second
        assert isinstance(first, EmbeddingModelError)
        assert isinstance(second, EmbeddingModelError)
        ids = [query_failure_ids(e).get("query_id") for e in (first, second)]
        assert all(ids) and ids[0] != ids[1]


# A corpus in folders: each document's path filters (file, folder) scope a
# question to a file or a folder at any depth. One folder is named in
# decomposed Hangul (NFD, as macOS gives it), files hold a ':' (one after a
# single letter, as a Windows drive is written), and one folder is named
# like a drive (``x:``): the corpus walk found it under the root, so it is
# a folder, not a Windows path.
_NFD_FOLDER = unicodedata.normalize("NFD", "서류")
_FOLDERED = {
    "contracts/2024/acme.txt": "Vendor supplies widgets to Buyer.",
    "contracts/globex.txt": "Buyer pays Vendor for gadgets.",
    "logistics/depot.txt": "Depot stores widgets for Vendor.",
    f"{_NFD_FOLDER}/ledger.txt": "Clerk stores widgets for Vendor.",
    "logistics/notes 10:30.txt": "Porter stores widgets for Vendor.",
    "a:b.txt": "Courier stores widgets for Vendor.",
    "x:/y.txt": "Keeper stores widgets for Vendor.",
    "notes.txt": "Carrier moves gadgets for Depot.",
}


def _cited_paths(out: RAGOutput) -> set[str]:
    """The documents an answer's text units come from, by their stamped
    path (the ``file`` path filter)."""
    return {
        path
        for result in out.search_results.results
        if result.retriever_type == "text"
        and (
            path := (
                (result.metadata.get("attributes") or {}).get("filters") or {}
            ).get("file")
        )
    }


def test_path_filters_scope_a_question_to_a_file_or_folder_on_each_store_backend(
    tmp_path: Path,
    no_aws,
    store_harness: StoreHarness,
    caplog: pytest.LogCaptureFixture,
) -> None:
    # A directory corpus carried no document filter, so a question could be
    # scoped to a file or folder only from Python (InputDocument.filters).
    # Ingestion stamps each document's path filters; every store applies them.
    config = _config(tmp_path / "stores", tmp_path / "viz-data")
    point_at_harness_stores(config, store_harness)
    server = FakeOllama(_respond, ANSWER, DIM)
    providers = _providers(config, server, FakeCrossEncoder("synthetic-reranker"))
    source = tmp_path / "corpus"
    for relative, text in _FOLDERED.items():
        (source / relative).parent.mkdir(parents=True, exist_ok=True)
        (source / relative).write_text(text)
    with caplog.at_level(logging.WARNING):
        context = _ingest(config, providers, source, tmp_path / "run-1")
    assert context.status is PipelineStageStatus.COMPLETED, _errors(context)
    # Every file the walk found is stamped, the one in a folder named like a
    # drive too: it was refused as a Windows path, so a filter on its folder
    # was silently empty and a WARNING said its path was not relative to
    # the corpus root (R3B-6).
    assert not [r for r in caplog.records if "carry no path filters" in r.message]

    vectors = providers.build_vector_indexer()
    try:
        rows = stored_text_units(vectors, None, fields=["attributes"])
        record = vectors.read_build_record(None) or {}
    finally:
        vectors.close()
    assert record["document_filter_keys"] == ["file", "folder"]
    stamped = {
        row["attributes"]["filters"]["file"]: row["attributes"]["filters"].get("folder")
        for row in rows
        if "filters" in (row["attributes"] or {})
    }
    assert len(rows) == len(stamped)
    # Stamped NFC, whatever form the file system gave.
    assert stamped == {
        "contracts/2024/acme.txt": ["contracts", "contracts/2024"],
        "contracts/globex.txt": ["contracts"],
        "logistics/depot.txt": ["logistics"],
        "서류/ledger.txt": ["서류"],
        "logistics/notes 10:30.txt": ["logistics"],
        "a:b.txt": None,
        "x:/y.txt": ["x:"],
        "notes.txt": None,
    }

    scopes = {
        "attr_folder:contracts": (
            {"attr_folder": "contracts"},
            {"contracts/2024/acme.txt", "contracts/globex.txt"},
        ),
        "attr_folder:contracts/2024": (
            {"attr_folder": "contracts/2024"},
            {"contracts/2024/acme.txt"},
        ),
        "attr_file": (
            {"attr_file": "logistics/depot.txt"},
            {"logistics/depot.txt"},
        ),
        "attr_folder NFC over an NFD name": (
            {"attr_folder": "서류"},
            {"서류/ledger.txt"},
        ),
        "attr_folder NFD": (
            {"attr_folder": _NFD_FOLDER},
            {"서류/ledger.txt"},
        ),
        "attr_file with ':'": (
            {"attr_file": "logistics/notes 10:30.txt"},
            {"logistics/notes 10:30.txt"},
        ),
        "attr_file after a single letter and ':'": (
            {"attr_file": "a:b.txt"},
            {"a:b.txt"},
        ),
        "attr_folder named like a drive": ({"attr_folder": "x:"}, {"x:/y.txt"}),
        "attr_file in a folder named like a drive": (
            {"attr_file": "x:/y.txt"},
            {"x:/y.txt"},
        ),
    }
    chain = GraphRAGChain(config, providers=providers)
    try:
        for strategy in (
            SearchStrategy.NAIVE,
            SearchStrategy.MIX,
            SearchStrategy.LOCAL,
        ):
            for name, (filters, allowed) in scopes.items():
                out = chain.invoke(
                    RAGInput(
                        query="Who stores the widgets for Vendor?",
                        search_strategy=strategy,
                        filters=filters,
                    )
                )
                assert isinstance(out, RAGOutput)
                assert not out.metadata.get("error"), (strategy, name, out.metadata)
                cited = _cited_paths(out)
                assert cited and cited <= allowed, (strategy, name, cited)
        _assert_drive_named_folder_is_cited_with_its_path(chain, config)
    finally:
        chain.close()


def _assert_drive_named_folder_is_cited_with_its_path(
    chain: GraphRAGChain, config: Config
) -> None:
    """R4A-6 / R4B-5: a document in a folder named like a drive (``x:``)
    was scoped by its path filters but cited with no path (the read side
    refused ``x:/y.txt`` as a Windows path), so it read as a root file of
    the same name: in ``run-rag``'s citations, the console's and
    ``kg_get_chunks``'s ``relative_path``."""
    from unified_kg_rag.application.cli.console.ask import AskService
    from unified_kg_rag.application.cli.mcp_tools import KnowledgeGraphTools
    from unified_kg_rag.application.cli.run_rag_chain import _citation_line

    out = chain.invoke(
        RAGInput(
            query="Who stores the widgets for Vendor?",
            search_strategy=SearchStrategy.NAIVE,
            filters={"attr_folder": "x:"},
        )
    )
    assert isinstance(out, RAGOutput)
    (citation,) = [c for c in out.citations if c.file_name == "y.txt"]
    assert citation.file_path == "x:/y.txt"
    assert _citation_line(citation).split()[1] == "x:/y.txt"
    shown = AskService._result(out, config, 0.0)["citations"]
    assert [c["file_path"] for c in shown if c["file_name"] == "y.txt"] == ["x:/y.txt"]
    unit_ids = [
        str(r.source)
        for r in out.search_results.results
        if r.retriever_type == "text"
        and ((r.metadata.get("attributes") or {}).get("filters") or {}).get("file")
        == "x:/y.txt"
    ]
    assert unit_ids
    chunks = asyncio.run(KnowledgeGraphTools(chain).get_chunks(unit_ids))
    assert {r.attributes.get("relative_path") for r in chunks.records} == {"x:/y.txt"}


def test_a_path_filter_on_a_namespace_built_without_them_is_refused(
    tmp_path: Path, no_aws, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A namespace an earlier version built holds documents without the path
    # filters: a file or folder filter would match nothing (or, after an
    # incremental run, only the documents indexed since), silently.
    config = _config(tmp_path / "stores", tmp_path / "viz-data")
    server = FakeOllama(_respond, ANSWER, DIM)
    providers = _providers(config, server, FakeCrossEncoder("synthetic-reranker"))
    source = tmp_path / "corpus"
    (source / "logistics").mkdir(parents=True)
    (source / "logistics" / "depot.txt").write_text(ANSWER)
    context = _ingest(config, providers, source, tmp_path / "run-1")
    assert context.status is PipelineStageStatus.COMPLETED, _errors(context)

    chain = GraphRAGChain(config, providers=providers)
    try:
        record = asyncio.run(chain.aread_build_record(None))
        assert record is not None
        assert record["document_filter_keys"] == ["file", "folder"]
        earlier = {k: v for k, v in record.items() if k != "document_filter_keys"}

        async def read_earlier(suffix: str | None) -> dict[str, Any]:
            return earlier

        monkeypatch.setattr(chain, "aread_build_record", read_earlier)
        chain._held_artifacts.clear()
        calls = len(server.chat_models)
        for key in ("attr_folder", "attributes.filters.file"):
            with pytest.raises(InvalidFilterError, match="indexing.reset: true"):
                chain.invoke(
                    RAGInput(
                        query="Who stores the gadgets?",
                        search_strategy=SearchStrategy.NAIVE,
                        filters={key: "logistics"},
                    )
                )
        # Refused before any model call; another document key still runs.
        assert len(server.chat_models) == calls
        # kg_get_chunks' lookup refuses it alike (it answered from the
        # stamped chunks alone, listing the others as missing).
        vectors = providers.build_vector_indexer()
        try:
            units = stored_text_units(vectors, None, fields=["id"])
        finally:
            vectors.close()
        assert units
        with pytest.raises(InvalidFilterError, match="indexing.reset: true"):
            asyncio.run(
                graph_lookup.text_units(
                    chain,
                    None,
                    [row["id"] for row in units],
                    filters={"attr_folder": "logistics"},
                )
            )
        out = chain.invoke(
            RAGInput(
                query="Who stores the gadgets?",
                search_strategy=SearchStrategy.NAIVE,
                filters={"attr_region": "emea"},
            )
        )
        assert isinstance(out, RAGOutput)
    finally:
        chain.close()


def test_a_graph_store_holding_nothing_degrades_the_graph_reading_strategies(
    tmp_path: Path, no_aws, caplog: pytest.LogCaptureFixture
) -> None:
    # The graph store pointed at an empty file while the vector store held
    # the namespace: every graph-reading strategy answered from the entity
    # index alone, with degraded=None and only a per-query "graph expansion
    # returned no entities" warning.
    config = _config(tmp_path / "stores", tmp_path / "viz-data")
    server = FakeOllama(_respond, ANSWER, DIM)
    encoder = FakeCrossEncoder("synthetic-reranker")
    source = tmp_path / "corpus"
    source.mkdir()
    (source / "logistics.txt").write_text("Depot stores gadgets for Vendor.")
    context = _ingest(
        config, _providers(config, server, encoder), source, tmp_path / "r"
    )
    assert context.status is PipelineStageStatus.COMPLETED, _errors(context)

    elsewhere = config.model_copy(deep=True)
    elsewhere.providers.graph.sqlite_path = str(tmp_path / "other" / "graph.sqlite3")
    chain = GraphRAGChain(elsewhere, providers=_providers(elsewhere, server, encoder))
    try:
        with caplog.at_level(logging.WARNING):
            outs = {s: _ask(chain, s) for s in GRAPH_READERS + GRAPH_FREE}
    finally:
        chain.close()
    for strategy in GRAPH_READERS:
        (entry,) = [
            d
            for d in outs[strategy].metadata.get("degraded") or []
            if d["step"] == DegradationStep.GRAPH_STORE_EMPTY
        ]
        assert entry["error_class"] == "configuration", strategy
        assert outs[strategy].answer == ANSWER, strategy
    for strategy in GRAPH_FREE:
        assert not [
            d
            for d in outs[strategy].metadata.get("degraded") or []
            if d["step"] == DegradationStep.GRAPH_STORE_EMPTY
        ], strategy
    # One warning for the namespace (its check is kept), naming both stores.
    (warning,) = [r for r in caplog.records if "holds nothing for" in r.getMessage()]
    assert str((tmp_path / "other" / "graph.sqlite3").resolve()) in warning.getMessage()
    assert (
        str((tmp_path / "stores" / "vector.sqlite3").resolve()) in warning.getMessage()
    )


GRAPH_READERS = [SearchStrategy.LOCAL, SearchStrategy.MIX, SearchStrategy.DRIFT]
GRAPH_FREE = [SearchStrategy.NAIVE, SearchStrategy.GLOBAL]
