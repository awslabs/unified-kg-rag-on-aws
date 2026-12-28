# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""A provider's refusal of the model or the credentials is a configuration
error naming the setting to change (AWS-free).

No valid AWS credentials, a missing profile, a model id Bedrock refuses, no
model access, a local model not pulled: every call of the run meets it. They
were classified ``failure``, whose text every surface masks, so ``run-rag``
exited 1 with "The call failed with an unexpected error", and
``run-ingestion``'s embedding probe logged a missing model at DEBUG and paid
for the extraction before failing. The package's own
text names the model, the region or server and the remedy; the provider's
message is never part of it.
"""

from __future__ import annotations

from typing import Any
from unittest.mock import MagicMock

import pytest
from botocore.exceptions import (
    ClientError,
    CredentialRetrievalError,
    NoCredentialsError,
    SSOTokenLoadError,
    UnauthorizedSSOTokenError,
)
from langchain_core.embeddings import Embeddings
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.output_parsers import StrOutputParser

from unified_kg_rag.adapters.aws.bedrock import (
    BedrockCrossRegionModelHelper,
    BedrockEmbeddingsWrapper,
    BedrockLanguageModelFactory,
    bedrock_configuration_error,
)
from unified_kg_rag.adapters.aws.session import config_boto_session
from unified_kg_rag.adapters.llm.chain_factory import setup_chain
from unified_kg_rag.adapters.local.embeddings import OllamaEmbeddingFactory
from unified_kg_rag.adapters.local.models import (
    OllamaLanguageModelFactory,
    local_configuration_error,
)
from unified_kg_rag.domain.models import Config, ModelPurpose
from unified_kg_rag.domain.prompts import StrategySelectionPrompt
from unified_kg_rag.shared.exceptions import (
    ConfigurationError,
    ErrorClass,
    ModelConfigurationError,
    classify,
    shown_error_text,
)

pytestmark = pytest.mark.unit

# A provider message the package must never repeat.
_PROVIDER_TEXT = "synthetic provider text 7f3a"


def _client_error(code: str, message: str = _PROVIDER_TEXT) -> ClientError:
    return ClientError(
        {
            "Error": {"Code": code, "Message": message},
            "ResponseMetadata": {"HTTPStatusCode": 400},
        },
        "Converse",
    )


class _StatusError(Exception):
    """A local server's HTTP error, as Ollama's ``ResponseError`` and the
    OpenAI client's ``APIStatusError`` carry it (``status_code``)."""

    def __init__(self, status_code: int) -> None:
        super().__init__(_PROVIDER_TEXT)
        self.status_code = status_code


# --- Bedrock ------------------------------------------------------------------


@pytest.mark.parametrize(
    ("exc", "named"),
    [
        (NoCredentialsError(), "No valid AWS credentials"),
        (_client_error("ExpiredTokenException"), "No valid AWS credentials"),
        # No cached SSO token (never logged in, `aws sso logout`),
        # a refused one, a failing credential_process.
        (SSOTokenLoadError(error_msg=_PROVIDER_TEXT), "aws sso login"),
        (UnauthorizedSSOTokenError(), "aws sso login"),
        (
            CredentialRetrievalError(
                provider="custom-process", error_msg=_PROVIDER_TEXT
            ),
            "credential_process",
        ),
        (_client_error("AccessDeniedException"), "bedrock:InvokeModel"),
        # The first call of a model subscribes the account to it.
        (_client_error("AccessDeniedException"), "aws-marketplace:Subscribe"),
        (_client_error("ResourceNotFoundException"), "offered in region"),
        (
            _client_error(
                "ValidationException", "The provided model identifier is invalid."
            ),
            "a typo is refused only here",
        ),
        (
            _client_error(
                "ValidationException",
                "Invocation of model ID x with on-demand throughput isn't "
                "supported. Retry your request with the ID or ARN of an "
                "inference profile that contains this model.",
            ),
            "inference profile",
        ),
    ],
)
def test_a_refused_model_or_credential_is_a_configuration_error(
    exc: BaseException, named: str
) -> None:
    error = bedrock_configuration_error(
        exc, model_id="anthropic.claude-sonet-5-5", region="us-west-2"
    )
    assert isinstance(error, ModelConfigurationError)
    assert classify(error) is ErrorClass.CONFIGURATION
    text = str(error)
    assert named in text
    assert "us-west-2" in text
    assert _PROVIDER_TEXT not in text and "model identifier" not in text
    if not text.startswith("No valid AWS credentials"):
        assert "'anthropic.claude-sonet-5-5'" in text
    # Shown to the operator in full: the package's own text.
    assert shown_error_text(error, audience="operator") == text


@pytest.mark.parametrize(
    ("code", "message"),
    [
        (
            "ResourceNotFoundException",
            "Access denied. This Model is marked by provider as Legacy and you "
            "have not been actively using the model in the last 30 days. Please "
            "upgrade to an active model on Amazon Bedrock",
        ),
        ("ValidationException", "This model version has reached the end of its life."),
    ],
)
def test_a_legacy_model_s_refusal_names_its_lifecycle(code: str, message: str) -> None:
    # Bedrock refuses a Legacy model to an account that has not
    # called it in 30 days with ResourceNotFoundException; the remedy said to
    # check the id and the region, both of which were right.
    error = bedrock_configuration_error(
        _client_error(code, message),
        model_id="anthropic.claude-sonnet-4-5-20250929-v1:0",
        region="us-west-2",
    )
    assert isinstance(error, ModelConfigurationError)
    text = str(error)
    assert "Legacy" in text and "choose an active model" in text
    assert "offered in region" not in text and "a typo" not in text
    assert "actively using" not in text and "reached the end" not in text


@pytest.mark.parametrize(
    "message",
    [
        # What Converse answers for Opus 5.6 in a region without a mode.
        "The model returned the following errors: data retention mode 'default' "
        "is not available for this model",
        "This model is not available under data retention mode 'default'.",
    ],
)
def test_a_data_retention_refusal_names_the_mode_and_its_command(
    message: str,
) -> None:
    # Claude Opus 5.6 answers only an account in the aws_review mode; Bedrock
    # refuses any other with a ValidationException, which read as a failed
    # request (exit 1, no remedy).
    error = bedrock_configuration_error(
        _client_error("ValidationException", message),
        model_id="global.anthropic.claude-opus-5-6",
        region="eu-west-1",
    )
    assert isinstance(error, ModelConfigurationError)
    text = str(error)
    assert "'global.anthropic.claude-opus-5-6'" in text
    assert "aws_review" in text and "may review them" in text
    assert "put-account-data-retention --mode <mode> --region eu-west-1" in text
    assert "not available" not in text and "'default'" not in text


@pytest.mark.parametrize(
    "exc",
    [
        # The item's own request (too long), not the model.
        _client_error("ValidationException", "Input is too long for this model"),
        _client_error("ThrottlingException"),
        _client_error("ModelErrorException"),
        ValueError("not a provider error"),
    ],
)
def test_any_other_bedrock_error_is_left_as_is(exc: BaseException) -> None:
    assert bedrock_configuration_error(exc, model_id="m", region="us-west-2") is None


class _RefusingRuntime:
    def __init__(self, error: BaseException) -> None:
        self.error = error
        self.calls = 0

    def invoke_model(self, **_: Any) -> dict[str, Any]:
        self.calls += 1
        raise self.error


def test_an_embedding_the_provider_refuses_names_the_model() -> None:
    # "EmbeddingModelError from EmbeddingModelError from
    # NoCredentialsError: The call failed with an unexpected error".
    client = _RefusingRuntime(NoCredentialsError())
    wrapper = BedrockEmbeddingsWrapper(
        client=client, model_id="amazon.titan-embed-text-v2:0", region_name="eu-west-1"
    )
    with pytest.raises(ModelConfigurationError, match="eu-west-1") as raised:
        wrapper.embed_query("synthetic text")
    assert isinstance(raised.value.__cause__, NoCredentialsError)
    assert client.calls == 1
    # Any other error is the provider's, unchanged.
    other = _client_error("ValidationException", "Input is too long")
    with pytest.raises(ClientError):
        BedrockEmbeddingsWrapper(
            client=_RefusingRuntime(other), model_id="amazon.titan-embed-text-v2:0"
        ).embed_query("synthetic text")


# Credentials that cannot be had, beyond none at all: these were once
# masked as "The call failed with an unexpected error" (exit 1).
_UNOBTAINABLE_CREDENTIALS: list[BaseException] = [
    NoCredentialsError(),
    SSOTokenLoadError(error_msg=_PROVIDER_TEXT),
    UnauthorizedSSOTokenError(),
    CredentialRetrievalError(provider="custom-process", error_msg=_PROVIDER_TEXT),
]


@pytest.mark.parametrize("exc", _UNOBTAINABLE_CREDENTIALS)
def test_an_embedding_without_credentials_names_the_remedy(
    exc: BaseException,
) -> None:
    wrapper = BedrockEmbeddingsWrapper(
        client=_RefusingRuntime(exc),
        model_id="amazon.titan-embed-text-v2:0",
        region_name="eu-west-1",
    )
    with pytest.raises(ModelConfigurationError, match="aws sso login") as raised:
        wrapper.embed_query("synthetic text")
    assert raised.value.__cause__ is exc
    assert classify(raised.value) is ErrorClass.CONFIGURATION
    assert _PROVIDER_TEXT not in str(raised.value)


@pytest.mark.parametrize("exc", _UNOBTAINABLE_CREDENTIALS)
def test_resolving_a_model_without_credentials_is_a_configuration_error(
    exc: BaseException,
) -> None:
    class _Session:
        def client(self, *_: Any, **__: Any) -> Any:
            class _Bedrock:
                def list_inference_profiles(self, **_: Any) -> Any:
                    raise exc

            return _Bedrock()

    BedrockCrossRegionModelHelper._profiles_by_region.clear()
    with pytest.raises(ModelConfigurationError, match="No valid AWS credentials"):
        BedrockCrossRegionModelHelper.get_cross_region_model_id(
            _Session(), "anthropic.claude-haiku-5-5", "us-east-1"
        )
    BedrockCrossRegionModelHelper._profiles_by_region.clear()


def test_a_client_whose_credentials_fail_at_once_is_a_configuration_error() -> None:
    # A credential_process resolves when the client is built, so
    # run-rag failed there, before any call, with the masked text.
    exc = CredentialRetrievalError(provider="custom-process", error_msg="x")
    session = MagicMock()
    session.client.side_effect = exc
    factory = BedrockLanguageModelFactory(Config(), boto_session=session)
    with pytest.raises(ModelConfigurationError, match="credential_process") as raised:
        factory._client_for(ModelPurpose.QUERY)
    assert raised.value.__cause__ is exc
    # Any other error building it is left as is.
    session.client.side_effect = ValueError("not a credential error")
    with pytest.raises(ValueError):
        factory._client_for(ModelPurpose.INGESTION)


def test_a_missing_aws_profile_names_it(monkeypatch) -> None:
    # AWS_PROFILE=nosuchprofile exited 1 with "ProfileNotFound:
    # The call failed with an unexpected error".
    monkeypatch.setenv("AWS_CONFIG_FILE", "/dev/null")
    monkeypatch.setenv("AWS_SHARED_CREDENTIALS_FILE", "/dev/null")
    monkeypatch.setenv("AWS_PROFILE", "nosuchprofile")
    with pytest.raises(ConfigurationError, match="'nosuchprofile'") as raised:
        config_boto_session(Config())
    assert classify(raised.value) is ErrorClass.CONFIGURATION
    assert "AWS_PROFILE" in shown_error_text(raised.value, audience="operator")


class _RefusingChatModel(BaseChatModel):
    calls: int = 0

    @property
    def _llm_type(self) -> str:
        return "refusing"

    def _generate(self, *args: Any, **kwargs: Any) -> Any:
        type(self).calls += 1
        raise _client_error(
            "ValidationException", "The provided model identifier is invalid."
        )


class _BedrockFactory(BedrockLanguageModelFactory):
    """The Bedrock factory's hooks and policies, its model a fake."""

    def get_model(self, model_id: Any, **kwargs: Any) -> Any:
        return _RefusingChatModel()


@pytest.mark.parametrize("purpose", [ModelPurpose.QUERY, ModelPurpose.INGESTION])
async def test_a_model_id_bedrock_refuses_fails_the_chain_naming_it(
    purpose: ModelPurpose,
) -> None:
    # A misspelled id was warned of at load, then the query
    # failed as "ValidationException, HTTP 400: The call failed with an
    # unexpected error".
    config = Config()
    config.aws.bedrock.region_name = "us-west-2"
    factory = _BedrockFactory(config, boto_session=MagicMock())
    chain = setup_chain(
        factory=factory,
        model_id="anthropic.claude-sonet-5-5",
        prompt_class=StrategySelectionPrompt,
        parser=StrOutputParser(),
        model_purpose=purpose,
    )
    _RefusingChatModel.calls = 0
    inputs = {"query": "q", "strategies": "local", "strategy_descriptions": "-"}
    for call in (chain.invoke, lambda i: list(chain.stream(i))):
        with pytest.raises(
            ModelConfigurationError, match="'anthropic.claude-sonet-5-5'"
        ):
            call(inputs)
    with pytest.raises(ModelConfigurationError):
        await chain.ainvoke(inputs)
    with pytest.raises(ModelConfigurationError):
        _ = [chunk async for chunk in chain.astream(inputs)]
    # Not transient: one call each, no retry.
    assert _RefusingChatModel.calls == 4


# --- local servers ------------------------------------------------------------


@pytest.mark.parametrize(
    ("kind", "status", "named"),
    [
        ("ollama", 404, "`ollama pull bge-m4`"),
        ("openai_compatible", 404, "ends in /v1"),
        ("openai_compatible", 401, "providers.embedding.api_key"),
    ],
)
def test_a_local_server_s_refusal_names_the_model_and_remedy(
    kind: str, status: int, named: str
) -> None:
    error = local_configuration_error(
        _StatusError(status),
        kind=kind,
        setting="providers.embedding",
        base_url="http://localhost:11434",
        model_id="bge-m4",
    )
    assert isinstance(error, ModelConfigurationError)
    assert named in str(error) and "'bge-m4'" in str(error)
    assert "http://localhost:11434" in str(error)
    assert _PROVIDER_TEXT not in str(error)


@pytest.mark.parametrize("status", [400, 408, 429, 500, 503])
def test_a_local_server_s_other_errors_are_left_as_is(status: int) -> None:
    assert (
        local_configuration_error(
            _StatusError(status),
            kind="ollama",
            setting="providers.llm",
            base_url=None,
            model_id="m",
        )
        is None
    )


class _NotPulled(Embeddings):
    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        raise _StatusError(404)

    def embed_query(self, text: str) -> list[float]:
        raise _StatusError(404)


class _NotPulledFactory(OllamaEmbeddingFactory):
    def _build(self, model_id: str, purpose: ModelPurpose) -> Embeddings:
        return _NotPulled()


def _local_config() -> Config:
    return Config(
        backend="local",
        providers={
            "llm": {"kind": "ollama", "base_url": "http://localhost:11434"},
            "embedding": {"kind": "ollama", "base_url": "http://localhost:11434"},
        },
        models={
            "default": "qwen2.5:3b",
            "embedding": {"model_id": "bge-m4", "dimension": 1024},
        },
    )


def test_a_local_embedding_model_not_pulled_names_the_pull() -> None:
    factory = _NotPulledFactory(_local_config())
    with pytest.raises(ModelConfigurationError, match="`ollama pull bge-m4`"):
        factory.get_model("bge-m4", dimensions=1024).embed_query("x")
    llm_factory = OllamaLanguageModelFactory(_local_config())
    named = llm_factory.configuration_error(_StatusError(404), "qwen2.5:3b")
    assert named is not None and "`ollama pull qwen2.5:3b`" in str(named)


# --- ingestion's embedding probe ---------------------------------------------


class _RawRefusingFactory:
    """A factory whose model raises the server's error as is; only its hook
    names it (a custom backend's)."""

    def __init__(self) -> None:
        self.calls = 0

    def get_model(self, model_id: Any, **kwargs: Any) -> Any:
        factory = self

        class _Model:
            def embed_query(self, text: str) -> list[float]:
                factory.calls += 1
                raise _StatusError(404)

        return _Model()

    def get_model_info(self, model_id: Any) -> Any:
        return type("Info", (), {"dimensions": None})()

    def configuration_error(
        self, exc: BaseException, model_id: str | None = None
    ) -> ModelConfigurationError | None:
        return local_configuration_error(
            exc,
            kind="ollama",
            setting="providers.embedding",
            base_url="http://localhost:11434",
            model_id=model_id,
        )


def _probing_pipeline(factory: Any) -> Any:
    from unified_kg_rag.application.ingestion.pipeline import DataIngestionPipeline

    pipeline = object.__new__(DataIngestionPipeline)
    pipeline.config = _local_config()
    pipeline.providers = MagicMock(embedding_factory=factory)
    return pipeline


def _context() -> Any:
    from datetime import datetime
    from pathlib import Path

    from unified_kg_rag.domain.models import (
        PipelineConfig,
        PipelineContext,
        PipelineStageStatus,
    )

    return PipelineContext(
        pipeline_id="run-1",
        config=PipelineConfig(),
        status=PipelineStageStatus.RUNNING,
        start_time=datetime.now(),
        source_directory=Path("src"),
    )


@pytest.mark.parametrize(
    "factory", [_RawRefusingFactory(), _NotPulledFactory(_local_config())]
)
def test_the_embedding_probe_stops_the_run_on_a_missing_model(factory: Any) -> None:
    # The probe logged the 404 at DEBUG, the extraction ran and was
    # paid for, and the run failed at the indexing stage (exit 1).
    with pytest.raises(ModelConfigurationError, match="`ollama pull bge-m4`"):
        _probing_pipeline(factory)._check_embedding_dimension(_context())


def test_the_embedding_probe_still_leaves_a_transient_error_to_the_stage() -> None:
    class _Busy(_RawRefusingFactory):
        def get_model(self, model_id: Any, **kwargs: Any) -> Any:
            class _Model:
                def embed_query(self, text: str) -> list[float]:
                    raise _StatusError(503)

            return _Model()

    _probing_pipeline(_Busy())._check_embedding_dimension(_context())


def test_the_error_reads_as_a_model_error_too() -> None:
    from unified_kg_rag.shared.exceptions import ModelError

    error = ModelConfigurationError("x")
    assert isinstance(error, ModelError) and isinstance(error, ConfigurationError)


async def test_a_query_embedding_s_configuration_error_is_not_wrapped() -> None:
    # It became "EmbeddingModelError: Query embedding failed: ...", an
    # unexpected failure whose text every surface masks.
    from types import SimpleNamespace

    from unified_kg_rag.adapters.retrievers.opensearch_retriever import (
        OpenSearchRetriever,
    )
    from unified_kg_rag.shared import EmbeddingModelError

    named = ModelConfigurationError("No valid AWS credentials for Amazon Bedrock")

    class _Model:
        def __init__(self, error: Exception) -> None:
            self.error = error

        async def aembed_query(self, text: str) -> list[float]:
            raise self.error

    retriever = SimpleNamespace(_embedding_model=_Model(named))
    with pytest.raises(ModelConfigurationError) as raised:
        await OpenSearchRetriever._store_embedding(retriever, "q")  # type: ignore[arg-type]
    assert raised.value is named
    retriever = SimpleNamespace(_embedding_model=_Model(_StatusError(503)))
    with pytest.raises(EmbeddingModelError):
        await OpenSearchRetriever._store_embedding(retriever, "q")  # type: ignore[arg-type]
