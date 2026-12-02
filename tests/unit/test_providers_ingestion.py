# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""An injected provider bundle reaches ingestion and evaluation (AWS-free).

The ingestion adapters (chunker, translator, graph/claim extraction, gleaning,
description summarization, community reports) and the indexer each built
their own Bedrock factory. The pipeline now builds one ``Providers`` bundle (or
takes one) and passes it to every stage, so with an injected bundle no
Bedrock factory is constructed at all.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest
from langchain_core.language_models.fake_chat_models import FakeListChatModel

from tests.fixtures.extras import requires_eval
from tests.fixtures.fakes.chat_models import fake_model_info
from tests.fixtures.fakes.doc_status import FakeDocStatusStore
from unified_kg_rag.adapters.aws import bedrock as bedrock_module
from unified_kg_rag.adapters.llm.response_cache import CachingLLMFactory
from unified_kg_rag.adapters.providers import Providers
from unified_kg_rag.application.ingestion.pipeline import DataIngestionPipeline
from unified_kg_rag.domain.models import Config, PipelineStageType
from unified_kg_rag.domain.models.config import PipelineConfig

pytestmark = pytest.mark.unit


class _FakeEmbeddingFactory:
    """Structural EmbeddingFactoryPort with a fixed 8-dimension model."""

    def get_model(self, model_id: Any, **kwargs: Any) -> Any:
        return MagicMock()

    def get_model_info(self, model_id: Any) -> Any:
        return MagicMock(dimensions=8)


class _FakeLLMFactory:
    def get_model(self, model_id: Any, **kwargs: Any) -> Any:
        return FakeListChatModel(responses=["ok"])

    def get_model_info(self, model_id: Any) -> Any:
        return fake_model_info(model_id)


@pytest.fixture
def no_bedrock(mocker) -> None:
    for name in (
        "BedrockLanguageModelFactory",
        "BedrockEmbeddingModelFactory",
        "BedrockRerankModelFactory",
    ):
        mocker.patch.object(
            bedrock_module,
            name,
            side_effect=AssertionError(f"{name} must not be constructed"),
        )


def test_injected_providers_reach_every_ingestion_stage(
    tmp_path: Path, no_bedrock
) -> None:
    config = Config()
    config.processing.gleaning.enabled = True
    config.processing.claim_extraction.enabled = True
    config.providers.doc_status.enabled = False
    llm = _FakeLLMFactory()
    embedding = _FakeEmbeddingFactory()
    providers = Providers(
        config, boto_session=MagicMock(), llm_factory=llm, embedding_factory=embedding
    )

    pipeline = DataIngestionPipeline(
        config=config,
        pipeline_config=PipelineConfig(local_directory=str(tmp_path)),
        source_directory=tmp_path,
        providers=providers,
    )
    stages = {pipeline.name_to_type_map[s.name]: s for s in pipeline.stages}

    assert pipeline.providers is providers
    for stage_type, stage in stages.items():
        assert stage.providers is providers, stage_type

    # The injected factory, with the run's response cache added.
    cached = providers.llm_factory
    assert isinstance(cached, CachingLLMFactory)
    assert cached.factory is llm
    llm = cached
    T = PipelineStageType
    assert stages[T.TEXT_CHUNKING].chunker.factory is llm
    assert stages[T.GRAPH_EXTRACTION].extractor.factory is llm
    assert stages[T.GLEANING].gleaner.factory is llm
    assert stages[T.CLAIM_EXTRACTION].extractor.factory is llm
    assert stages[T.GRAPH_RESOLUTION].description_summarizer.factory is llm
    assert stages[T.COMMUNITY_DETECTION].detector.factory is llm
    indexing = stages[T.INDEXING].indexing_manager
    assert indexing.vector_indexer.embedding_factory is embedding
    assert indexing.description_summarizer.factory is llm


def test_translator_uses_the_bundle(no_bedrock) -> None:
    from unified_kg_rag.adapters.ingestion.translator import TextUnitTranslator

    config = Config()
    llm, embedding = _FakeLLMFactory(), MagicMock()
    providers = Providers(
        config, boto_session=MagicMock(), llm_factory=llm, embedding_factory=embedding
    )

    translator = TextUnitTranslator(config, providers=providers)

    assert translator.factory is llm


def test_pipeline_without_providers_builds_one_default_bundle(
    tmp_path: Path, mocker
) -> None:
    llm_cls = mocker.patch.object(
        bedrock_module, "BedrockLanguageModelFactory", return_value=_FakeLLMFactory()
    )
    mocker.patch.object(
        bedrock_module,
        "BedrockEmbeddingModelFactory",
        return_value=_FakeEmbeddingFactory(),
    )
    config = Config()
    config.providers.doc_status.enabled = False

    pipeline = DataIngestionPipeline(
        config=config,
        pipeline_config=PipelineConfig(local_directory=str(tmp_path)),
        source_directory=tmp_path,
        providers=Providers(config, boto_session=MagicMock()),
    )

    # Every LLM-using stage shares one default factory: built exactly once.
    llm_cls.assert_called_once()
    assert all(stage.providers is pipeline.providers for stage in pipeline.stages)


def test_pipeline_takes_the_metrics_sink_by_keyword(tmp_path: Path, mocker) -> None:
    # A session passed fifth, where boto_session was, bound to metrics_sink
    # and failed only at the first metric the run emitted.
    mocker.patch.object(
        bedrock_module, "BedrockLanguageModelFactory", return_value=_FakeLLMFactory()
    )
    mocker.patch.object(
        bedrock_module,
        "BedrockEmbeddingModelFactory",
        return_value=_FakeEmbeddingFactory(),
    )
    with pytest.raises(TypeError, match="positional"):
        DataIngestionPipeline(  # type: ignore[misc]
            Config(),
            PipelineConfig(local_directory=str(tmp_path)),
            tmp_path / "source",
            tmp_path / "parsed",
            MagicMock(),
        )


@requires_eval
def test_evaluation_manager_hands_the_chain_bundle_to_evaluators(
    no_bedrock, mocker
) -> None:
    import unified_kg_rag.evaluation  # noqa: F401  (resolves package import cycle)
    from unified_kg_rag.domain.models import EvaluatorType
    from unified_kg_rag.evaluation.evaluation_manager import EvaluationManager

    config = Config()
    config.evaluation.enabled_evaluators = [
        EvaluatorType.RAGAS,
        EvaluatorType.GRAPH_AWARE,
    ]
    llm, embedding = _FakeLLMFactory(), _FakeEmbeddingFactory()
    providers = Providers(
        config,
        boto_session=MagicMock(),
        llm_factory=llm,
        embedding_factory=embedding,
        token_counter_factory=lambda *_, **__: MagicMock(),
    )
    chain = MagicMock(providers=providers)

    manager = EvaluationManager(config, rag_chain=chain)

    assert manager.providers is providers
    assert set(manager.evaluators) == set(config.evaluation.enabled_evaluators)
    assert manager.evaluators[EvaluatorType.RAGAS].providers is providers


@pytest.mark.parametrize(
    ("vector", "refresh", "warned"),
    [
        ("opensearch", False, True),
        ("opensearch", True, False),
        ("sqlite", False, False),
    ],
)
def test_an_incremental_pipeline_warns_of_unrefreshed_opensearch_writes(
    tmp_path: Path,
    no_bedrock,
    caplog: pytest.LogCaptureFixture,
    vector: str,
    refresh: bool,
    warned: bool,
) -> None:
    # R16V-2: a removal finds what earlier runs stored by search, which an
    # OpenSearch write reaches only once its index refreshed.
    config = Config()
    config.providers.vector.kind = vector
    config.indexing.opensearch.refresh_after_batch = refresh
    providers = Providers(
        config,
        boto_session=MagicMock(),
        llm_factory=_FakeLLMFactory(),
        embedding_factory=_FakeEmbeddingFactory(),
        doc_status=FakeDocStatusStore(),
    )

    with caplog.at_level("WARNING"):
        DataIngestionPipeline(
            config=config,
            pipeline_config=PipelineConfig(local_directory=str(tmp_path)),
            source_directory=tmp_path,
            providers=providers,
        )

    logged = [
        r for r in caplog.records if "refresh_after_batch: false" in r.getMessage()
    ]
    assert bool(logged) is warned
