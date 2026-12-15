# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""The ``Providers`` bundle and its reach through the query path (AWS-free).

An injected provider must reach every component the chain builds — strategies
(including the global/DRIFT LLM chains), the hybrid scorer, both token
managers and conversation memory — without any Bedrock factory being
constructed. Defaults must be built lazily and at most once.
"""

from __future__ import annotations

import asyncio
from typing import Any
from unittest.mock import MagicMock

import pytest
from langchain_core.language_models.fake_chat_models import FakeListChatModel

import unified_kg_rag.adapters.search_strategies  # noqa: F401  (registers strategies)
from tests.fixtures.fakes.chat_models import fake_model_info
from tests.fixtures.fakes.tokens import WordTokenCounter
from unified_kg_rag.adapters.aws import bedrock as bedrock_module
from unified_kg_rag.adapters.providers import Providers
from unified_kg_rag.adapters.retrieval.memory_manager import (
    ConversationKey,
    MemoryManager,
)
from unified_kg_rag.application.retrieval.rag_chain import GraphRAGChain
from unified_kg_rag.domain.models import Config, ModelRole, SearchStrategy
from unified_kg_rag.shared.exceptions import InvalidArgumentError

pytestmark = pytest.mark.unit


class FakeLLMFactory:
    """Structural LLMFactoryPort returning an offline chat model."""

    def __init__(self) -> None:
        self.model_ids: list[str] = []

    def get_model(self, model_id: Any, **kwargs: Any) -> Any:
        self.model_ids.append(str(model_id))
        return FakeListChatModel(responses=["ok"])

    def get_model_info(self, model_id: Any) -> Any:
        return fake_model_info(model_id)


class FakeRerankFactory:
    def __init__(self) -> None:
        self.calls = 0

    def get_model(self, model_id: Any, **kwargs: Any) -> Any:
        self.calls += 1
        return MagicMock(top_n=kwargs.get("top_k"))

    def get_model_info(self, model_id: Any) -> Any:
        return None


@pytest.fixture
def no_bedrock(mocker) -> dict[str, MagicMock]:
    """Fail loudly if any default Bedrock factory/counter is constructed."""

    def _forbid(name: str) -> MagicMock:
        return mocker.patch.object(
            bedrock_module,
            name,
            side_effect=AssertionError(f"{name} must not be constructed"),
        )

    return {
        name: _forbid(name)
        for name in (
            "BedrockLanguageModelFactory",
            "BedrockEmbeddingModelFactory",
            "BedrockRerankModelFactory",
            "BedrockTokenCounter",
        )
    }


def _fake_providers(config: Config) -> Providers:
    return Providers(
        config,
        boto_session=MagicMock(),
        llm_factory=FakeLLMFactory(),
        embedding_factory=MagicMock(),
        rerank_factory=FakeRerankFactory(),
        token_counter_factory=lambda *_, **__: WordTokenCounter(),
    )


# --- the bundle itself ------------------------------------------------------


def test_defaults_are_lazy_and_built_once(mocker) -> None:
    llm_cls = mocker.patch.object(bedrock_module, "BedrockLanguageModelFactory")
    rerank_cls = mocker.patch.object(bedrock_module, "BedrockRerankModelFactory")
    providers = Providers(Config(), boto_session=MagicMock())

    llm_cls.assert_not_called()
    assert providers.llm_factory is providers.llm_factory
    llm_cls.assert_called_once()
    rerank_cls.assert_not_called()  # never touched, never built


def test_default_session_comes_from_the_profile_and_region(mocker) -> None:
    session_cls = mocker.patch.object(bedrock_module.boto3, "Session")
    config = Config()
    config.aws.region_name = "ap-northeast-2"
    providers = Providers(config)
    assert providers.boto_session is providers.boto_session
    session_cls.assert_called_once_with(
        profile_name=config.aws.profile_name, region_name="ap-northeast-2"
    )


def test_injected_providers_are_returned_verbatim(no_bedrock) -> None:
    config = Config()
    llm, embedding, rerank = FakeLLMFactory(), MagicMock(), FakeRerankFactory()
    providers = Providers(
        config,
        boto_session=MagicMock(),
        llm_factory=llm,
        embedding_factory=embedding,
        rerank_factory=rerank,
    )
    assert providers.llm_factory is llm
    assert providers.embedding_factory is embedding
    assert providers.rerank_factory is rerank


def test_default_token_counters_share_one_client(mocker) -> None:
    counter_cls = mocker.patch.object(bedrock_module, "BedrockTokenCounter")
    session = MagicMock()
    providers = Providers(Config(), boto_session=session)

    providers.token_counter("model-a")
    providers.token_counter("model-b")
    providers.token_counter("model-c", api_supported=False)

    session.client.assert_called_once()
    clients = [c.kwargs["client"] for c in counter_cls.call_args_list]
    assert clients[0] is clients[1] is session.client.return_value
    assert clients[2] is None


def test_count_tokens_client_pool_is_sized_like_the_model_clients() -> None:
    # count_tokens_many sends up to 8 counts at once per query; botocore's
    # default pool of 10 would discard and re-open connections under load.
    config = Config()
    session = MagicMock()
    Providers(config, boto_session=session).token_counter("model-a")

    boto_config = session.client.call_args.kwargs["config"]
    processing = config.processing
    expected = max(processing.max_concurrency, processing.io_workers)
    assert boto_config.max_pool_connections == expected


def test_count_tokens_client_times_out_like_the_query_model_client() -> None:
    # A count sits on a query's critical path: botocore's defaults (60 s, 4
    # requests) held a query on a stalled CountTokens call.
    config = Config()
    config.search.model_timeout_seconds = 7.0
    config.search.model_max_attempts = 3
    session = MagicMock()
    Providers(config, boto_session=session).token_counter("model-a")

    boto_config = session.client.call_args.kwargs["config"]
    assert boto_config.read_timeout == 7.0
    assert boto_config.retries["total_max_attempts"] == 3
    assert boto_config.connect_timeout == 10


def test_count_tokens_client_sends_no_count_once_the_query_stopped(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # A query counts on worker threads it leaves at its deadline (its
    # schema, its context sections): no count is sent once it stopped, as no
    # model request is (shared.query_stop). Regression: the counts of a local
    # query's context went on after its deadline.
    import boto3
    from botocore.httpsession import URLLib3Session

    from unified_kg_rag.shared.query_stop import QueryStop, StopCause, query_stop_scope

    sent: list[str] = []

    def send(self: URLLib3Session, request: Any) -> Any:
        sent.append(request.url)
        raise RuntimeError("no network in unit tests")

    monkeypatch.setattr(URLLib3Session, "send", send)
    providers = Providers(Config(), boto_session=boto3.Session(region_name="us-east-1"))
    counter = providers.token_counter("anthropic.claude-sonnet-4-6")
    stop = QueryStop()
    with query_stop_scope(stop):
        stop.set(StopCause.DEADLINE)
        with pytest.raises(asyncio.CancelledError):
            counter.count_tokens("Vendor ships parts to Buyer.")
    assert sent == []
    # Outside a stopped query the count is sent (the fake send refuses it,
    # so the count is the estimate).
    assert counter.count_tokens("Vendor ships parts to Buyer.") > 0
    assert len(sent) == 1


def test_resolve_prefers_the_given_bundle() -> None:
    config = Config()
    bundle = Providers(config, boto_session=MagicMock())
    assert Providers.resolve(config, bundle) is bundle
    assert Providers.resolve(config).config is config


# --- reach through the query path -------------------------------------------


@pytest.mark.parametrize("strategy", [SearchStrategy.GLOBAL, SearchStrategy.DRIFT])
def test_injected_llm_factory_reaches_global_and_drift(
    strategy: SearchStrategy, no_bedrock
) -> None:
    config = Config()
    providers = _fake_providers(config)
    chain = GraphRAGChain(config=config, providers=providers)
    chain._get_retriever = lambda role: MagicMock()  # type: ignore[method-assign]

    instance = chain._get_strategy_instance(strategy)

    assert instance.providers is providers
    llm = providers.llm_factory
    assert isinstance(llm, FakeLLMFactory)
    # The strategy's own LLM chains were built from the injected factory.
    expected = (
        config.model_id(ModelRole.GLOBAL_MAP)
        if strategy is SearchStrategy.GLOBAL
        else config.model_id(ModelRole.DRIFT_ACTION)
    )
    assert str(expected) in llm.model_ids
    # Scorer and token counter came from the bundle too.
    assert instance.hybrid_scorer.rerank_factory is providers.rerank_factory
    assert isinstance(instance.token_manager._token_counter, WordTokenCounter)
    assert isinstance(chain.token_manager._token_counter, WordTokenCounter)


def test_model_factory_shorthand_reaches_strategies(no_bedrock) -> None:
    # The pre-existing seam: GraphRAGChain(model_factory=...) alone.
    no_bedrock["BedrockTokenCounter"].side_effect = None
    config = Config()
    config.providers.rerank.kind = "none"
    fake = FakeLLMFactory()
    chain = GraphRAGChain(config=config, model_factory=fake)
    chain._get_retriever = lambda role: MagicMock()  # type: ignore[method-assign]

    instance = chain._get_strategy_instance(SearchStrategy.GLOBAL)

    assert chain.factory is fake
    assert instance.providers.llm_factory is fake
    assert fake.model_ids  # global's map/reduce chains


def test_default_chains_keep_separate_histories(no_bedrock) -> None:
    # Memory is the chain's own: a second chain in the process (another
    # tenant's, say) cannot read the first's conversations.
    config = Config()
    first = GraphRAGChain(config=config, providers=_fake_providers(config))
    second = GraphRAGChain(config=config, providers=_fake_providers(config))
    key = ConversationKey("default", None, "conv-1")

    async def scenario() -> str:
        await first.memory_manager.add_turn(key, "about Vendor", "an answer")
        return await second.memory_manager.load_history(key)

    assert second.memory_manager is not first.memory_manager
    assert asyncio.run(scenario()) == ""


def test_an_injected_memory_manager_is_shared_by_its_chains(no_bedrock) -> None:
    # A chain built per request keeps history across requests through one
    # manager passed to each.
    config = Config()
    shared = MemoryManager(config)
    first = GraphRAGChain(
        config=config, providers=_fake_providers(config), memory_manager=shared
    )
    second = GraphRAGChain(
        config=config, providers=_fake_providers(config), memory_manager=shared
    )
    key = ConversationKey("default", None, "conv-1")

    async def scenario() -> str:
        await first.memory_manager.add_turn(key, "about Vendor", "an answer")
        return await second.memory_manager.load_history(key)

    assert asyncio.run(scenario()) == "Human: about Vendor\nAI: an answer"


def test_providers_and_model_factory_are_exclusive() -> None:
    config = Config()
    with pytest.raises(InvalidArgumentError, match="either to GraphRAGChain"):
        GraphRAGChain(
            config=config,
            providers=_fake_providers(config),
            model_factory=FakeLLMFactory(),
        )


def test_providers_and_a_pipeline_component_are_exclusive(tmp_path) -> None:
    from unified_kg_rag.application.ingestion.pipeline import DataIngestionPipeline
    from unified_kg_rag.domain.models import PipelineConfig

    config = Config()
    with pytest.raises(InvalidArgumentError, match="not both"):
        DataIngestionPipeline(
            config,
            PipelineConfig(local_directory=tmp_path),
            providers=_fake_providers(config),
            doc_status=MagicMock(),
        )


def test_strategy_without_providers_still_constructs(mocker) -> None:
    # Backward compatibility: direct construction builds a default bundle.
    from unified_kg_rag.adapters.search_strategies import LocalSearchStrategy

    mocker.patch.object(bedrock_module, "BedrockTokenCounter")
    config = Config()
    strategy = LocalSearchStrategy(config=config, retrievers={})
    assert isinstance(strategy.providers, Providers)
    assert strategy.providers.config is config


def test_default_token_counter_takes_the_models_estimate_multiplier(mocker) -> None:
    from unified_kg_rag.domain.models import LanguageModelId

    counter_cls = mocker.patch.object(bedrock_module, "BedrockTokenCounter")
    config = Config(
        aws={
            "bedrock": {
                "model_overrides": {
                    "vendor.synthetic-model": {
                        "context_window_size": 8000,
                        "max_output_tokens": 1000,
                        "token_estimate_multiplier": 1.5,
                    }
                }
            }
        }
    )
    providers = Providers(config, boto_session=MagicMock())

    providers.token_counter(LanguageModelId.CLAUDE_V5_5_SONNET.value)
    providers.token_counter(LanguageModelId.CLAUDE_V4_5_HAIKU.value)
    providers.token_counter("vendor.synthetic-model")

    multipliers = [c.kwargs["estimate_multiplier"] for c in counter_cls.call_args_list]
    assert multipliers == [1.3, 1.0, 1.5]
