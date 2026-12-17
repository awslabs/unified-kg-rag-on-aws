# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Embedding factories for OpenAI-compatible servers and Ollama.

Both conform to ``EmbeddingFactoryPort``. The vector dimension is not
discoverable without a request, so it comes from
``models.embedding.dimension`` (``get_model_info``), which fixes the
OpenSearch ``knn_vector`` mappings. Inputs are truncated to
``providers.embedding.max_input_tokens`` by the script-aware estimate (a
server rejects or silently cuts an over-long input), and each embed call is a
GenAI ``embeddings`` span when tracing is enabled, as on Bedrock, and is
counted in the usage scopes with its estimated input tokens
(``record_embedding_request``; the servers' counts do not reach the clients).
"""

from __future__ import annotations

import importlib
from collections.abc import Awaitable, Callable
from typing import Any, ClassVar, TypeVar

from langchain_core.embeddings import Embeddings

from unified_kg_rag.adapters.llm.retry import (
    acall_with_transient_retry,
    call_with_transient_retry,
    looks_transient,
    rejects_request,
)
from unified_kg_rag.adapters.llm.token_estimate import truncate_to_estimate
from unified_kg_rag.adapters.local.models import (
    api_key_value,
    import_optional,
    local_configuration_error,
    local_transient_retry,
    ollama_async_client_kwargs,
    ollama_client_kwargs,
    openai_http_async_client,
    per_loop_async_client,
    request_timeout,
    sync_event_hooks,
    tls_context,
)
from unified_kg_rag.adapters.observability.usage_callback import (
    record_embedding_request,
)
from unified_kg_rag.domain.models import Config, ModelPurpose, model_id_value
from unified_kg_rag.domain.models.config import RetryPolicy
from unified_kg_rag.domain.models.provider_config import EmbeddingProviderConfig
from unified_kg_rag.ports.model_factory import EmbeddingModelInfo
from unified_kg_rag.shared import EmbeddingModelError, get_logger
from unified_kg_rag.shared.exceptions import ModelConfigurationError
from unified_kg_rag.shared.genai import embedding_span

logger = get_logger(__name__)

T = TypeVar("T")


class TracedEmbeddings(Embeddings):
    """Wraps a LangChain ``Embeddings`` with input truncation and a span.

    With a ``retry`` policy each embed call is retried on transient errors
    (:func:`looks_transient`); the factories pass one only for a client that
    does not retry on its own (Ollama). ``name_error`` turns an error every
    call would meet (a model the server does not hold) into the
    configuration error naming it.
    """

    def __init__(
        self,
        inner: Embeddings,
        *,
        model_id: str,
        provider_name: str,
        max_input_tokens: int,
        retry: RetryPolicy | None = None,
        name_error: (
            Callable[[BaseException], ModelConfigurationError | None] | None
        ) = None,
    ) -> None:
        self.inner = inner
        self.model_id = model_id
        self.provider_name = provider_name
        self.max_input_tokens = max_input_tokens
        self.retry = retry
        self.name_error = name_error

    def _named(self, error: Exception) -> ModelConfigurationError | None:
        return self.name_error(error) if self.name_error is not None else None

    def _call(self, func: Callable[[], T]) -> T:
        try:
            if self.retry is None:
                return func()
            return call_with_transient_retry(
                func,
                is_transient=looks_transient,
                operation=f"embed:{self.model_id}",
                policy=self.retry,
            )
        except Exception as e:
            named = self._named(e)
            if named is None:
                raise
            raise named from e

    async def _acall(self, func: Callable[[], Awaitable[T]]) -> T:
        try:
            if self.retry is None:
                return await func()
            return await acall_with_transient_retry(
                func,
                is_transient=looks_transient,
                operation=f"embed:{self.model_id}",
                policy=self.retry,
            )
        except Exception as e:
            named = self._named(e)
            if named is None:
                raise
            raise named from e

    def _prepare(self, texts: list[str]) -> list[str]:
        return [truncate_to_estimate(text, self.max_input_tokens) for text in texts]

    def _span(self, texts: list[str]) -> Any:
        return embedding_span(
            self.provider_name,
            self.model_id,
            texts=len(texts),
            characters=sum(len(t) for t in texts),
        )

    def _counted(self, prepared: list[str], vectors: T) -> T:
        # The servers' token counts do not reach the LangChain clients.
        record_embedding_request(self.model_id, prepared)
        return vectors

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        prepared = self._prepare(texts)
        with self._span(prepared):
            return self._counted(
                prepared, self._call(lambda: self.inner.embed_documents(prepared))
            )

    def embed_query(self, text: str) -> list[float]:
        prepared = self._prepare([text])
        with self._span(prepared):
            return self._counted(
                prepared, self._call(lambda: self.inner.embed_query(prepared[0]))
            )

    async def aembed_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        prepared = self._prepare(texts)
        with self._span(prepared):
            return self._counted(
                prepared,
                await self._acall(lambda: self.inner.aembed_documents(prepared)),
            )

    async def aembed_query(self, text: str) -> list[float]:
        prepared = self._prepare([text])
        with self._span(prepared):
            return self._counted(
                prepared,
                await self._acall(lambda: self.inner.aembed_query(prepared[0])),
            )


class _LocalEmbeddingFactory:
    provider_name: ClassVar[str]
    kind: ClassVar[str]
    # Whether the factory retries transient errors itself; False when the
    # provider's client already does (OpenAI), so the attempts do not multiply.
    retries_transient_errors: ClassVar[bool] = False
    # Whether an embed call's error is the text's own (an input over the
    # model's context): counted against its document.
    is_item_error = staticmethod(rejects_request)

    def __init__(self, config: Config, *, transport: Any = None) -> None:
        """Args:
        config: Framework config; ``providers.embedding`` configures the server.
        transport: Optional ``httpx`` transport for the clients (tests).
        """
        self.config = config
        self.settings: EmbeddingProviderConfig = config.providers.embedding
        self.transport = transport

    def configuration_error(
        self, exc: BaseException, model_id: str | None = None
    ) -> ModelConfigurationError | None:
        """``exc`` as the configuration error it is (a model the server does
        not hold, a refused key), naming ``model_id`` and the server
        (:func:`~unified_kg_rag.adapters.local.models.local_configuration_error`);
        else ``None``."""
        return local_configuration_error(
            exc,
            kind=self.kind,
            setting="providers.embedding",
            base_url=self.settings.base_url,
            model_id=model_id,
        )

    def get_model_info(self, model_id: Any) -> EmbeddingModelInfo:
        tokens = self.settings.max_input_tokens
        return EmbeddingModelInfo(
            dimensions=self.config.embedding_dimension,
            max_sequence_tokens=tokens,
            max_sequence_length=tokens * 4,
        )

    def get_model(self, model_id: Any, **kwargs: Any) -> TracedEmbeddings:
        name = model_id_value(model_id)
        dimensions = kwargs.get("dimensions")
        configured = self.config.embedding_dimension
        if dimensions is not None and dimensions != configured:
            raise EmbeddingModelError(
                f"Dimension {dimensions} requested for '{name}', but "
                f"models.embedding.dimension is {configured}"
            )
        purpose = ModelPurpose(kwargs.get("model_purpose", ModelPurpose.QUERY))
        inner = self._build(name, purpose)
        logger.debug("Created %s embedding model '%s'", self.kind, name)
        return TracedEmbeddings(
            inner,
            model_id=name,
            provider_name=self.provider_name,
            max_input_tokens=self.settings.max_input_tokens,
            retry=(
                local_transient_retry(self.config)
                if self.retries_transient_errors
                else None
            ),
            name_error=lambda error: self.configuration_error(error, name),
        )

    def _build(self, model_id: str, purpose: ModelPurpose) -> Embeddings:
        raise NotImplementedError


# The usage role an embedding model's requests count under, as Bedrock's
# (``shared.usage``: its embedding calls are recorded under it too).
_ROLE = "embedding"


class OpenAICompatibleEmbeddingFactory(_LocalEmbeddingFactory):
    """Embeddings from an OpenAI-compatible ``/v1/embeddings`` endpoint.

    Transient errors are retried by the OpenAI client
    (``retry.model_server.max_attempts``).
    """

    provider_name = "openai"
    kind = "openai_compatible"

    def _build(self, model_id: str, purpose: ModelPurpose) -> Embeddings:
        module = import_optional("langchain_openai", self.kind)
        timeout = request_timeout(self.config, self.settings.timeout_seconds, purpose)
        extra: dict[str, Any] = {
            # One async client per event loop (see openai_http_async_client).
            "http_async_client": openai_http_async_client(
                timeout, self.transport, role=_ROLE, model=model_id
            )
        }
        if self.transport is not None:
            httpx = importlib.import_module("httpx")
            extra["http_client"] = httpx.Client(
                transport=self.transport,
                timeout=timeout,
                event_hooks=sync_event_hooks(_ROLE, model_id),
            )
        else:
            # The OpenAI client's own sync client, on the shared TLS context
            # (it builds one per model otherwise).
            openai = importlib.import_module("openai")
            extra["http_client"] = openai.DefaultHttpxClient(
                timeout=timeout,
                verify=tls_context(),
                event_hooks=sync_event_hooks(_ROLE, model_id),
            )
        embeddings: Embeddings = module.OpenAIEmbeddings(
            model=model_id,
            base_url=self.settings.base_url,
            api_key=api_key_value(self.settings),
            timeout=timeout,
            # The OpenAI client counts retries after the first attempt.
            max_retries=self.config.retry.model_server.max_attempts - 1,
            # Send text, not tiktoken ids: only OpenAI's own servers accept
            # pre-tokenized input, and the estimate already truncated it.
            check_embedding_ctx_length=False,
            **extra,
        )
        return embeddings


class OllamaEmbeddingFactory(_LocalEmbeddingFactory):
    """Embeddings from an Ollama server (``/api/embed``).

    The Ollama client never retries, so each embed call is retried here on
    transient errors (``retry.model_server.max_attempts`` attempts).
    """

    provider_name = "ollama"
    kind = "ollama"
    retries_transient_errors = True

    def _build(self, model_id: str, purpose: ModelPurpose) -> Embeddings:
        module = import_optional("langchain_ollama", self.kind)
        timeout = request_timeout(self.config, self.settings.timeout_seconds, purpose)
        client_kwargs = ollama_client_kwargs(timeout)
        async_timeout = timeout if purpose is ModelPurpose.QUERY else None
        if self.transport is not None:
            client_kwargs["transport"] = self.transport

        def build() -> Embeddings:
            built: Embeddings = module.OllamaEmbeddings(
                model=model_id,
                base_url=self.settings.base_url,
                client_kwargs=client_kwargs,
                sync_client_kwargs={"event_hooks": sync_event_hooks(_ROLE, model_id)},
                async_client_kwargs=ollama_async_client_kwargs(
                    async_timeout, role=_ROLE, model=model_id
                ),
            )
            return built

        # One async client per event loop (see PerLoopAsyncClient).
        embeddings: Embeddings = per_loop_async_client(build(), build)
        return embeddings
