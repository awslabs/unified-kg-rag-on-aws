# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
import asyncio
import contextlib
import contextvars
import functools
import logging
import re
import socket
import threading
from abc import ABC, abstractmethod
from collections.abc import Callable, Iterator, Sequence
from contextlib import AbstractContextManager
from typing import Any, ClassVar, Generic, Literal, TypeVar

import boto3
from aws_assume_role_lib.aws_assume_role_lib import assume_role
from botocore.config import Config as BotoConfig
from botocore.eventstream import EventStream
from botocore.exceptions import (
    BotoCoreError,
    ClientError,
    CredentialRetrievalError,
    NoCredentialsError,
    PartialCredentialsError,
    ProfileNotFound,
    SSOError,
    TokenRetrievalError,
)
from langchain_aws import BedrockEmbeddings, ChatBedrock, ChatBedrockConverse
from langchain_aws.document_compressors.rerank import BedrockRerank
from langchain_core.callbacks import BaseCallbackHandler, BaseCallbackManager
from langchain_core.documents import Document
from pydantic import Field, PrivateAttr

from unified_kg_rag.adapters.aws.bedrock_models import (
    base_model_id,
    curated_models_like,
    embedding_dimension_parameter,
    get_embedding_model_info,
    get_language_model_info,
    get_rerank_model_info,
    nearest_invocation_ids,
    profile_target_model_id,
    requires_embedding_profile,
)
from unified_kg_rag.adapters.aws.bedrock_retry import (
    bedrock_error_code,
    is_bedrock_item_error,
    is_transient_bedrock_error,
)
from unified_kg_rag.adapters.aws.bedrock_throttles import count_requests
from unified_kg_rag.adapters.aws.session import config_boto_session
from unified_kg_rag.adapters.aws.token_counter import BedrockTokenCounter
from unified_kg_rag.adapters.llm.chain_factory import PromptCacheMarker
from unified_kg_rag.adapters.llm.langchain import with_callback
from unified_kg_rag.adapters.llm.reachability import is_unreachable_error
from unified_kg_rag.adapters.llm.retry import call_with_transient_retry
from unified_kg_rag.adapters.observability.usage_callback import (
    UsageCallbackHandler,
    record_embedding_request,
)
from unified_kg_rag.domain.models import (
    Config,
    EmbeddingModelId,
    ModelPurpose,
    RerankModelId,
    model_id_value,
)
from unified_kg_rag.domain.models.config import (
    EFFORT_LEVELS,
    EFFORT_THINKING_TOKENS,
    ModelTier,
    RetryPolicy,
)
from unified_kg_rag.ports.model_factory import (
    EmbeddingModelInfo,
    LanguageModelInfo,
    RerankModelInfo,
    ceiled_output_tokens,
    effective_max_output_tokens,
    reasoning_output_tokens,
)
from unified_kg_rag.shared import (
    AWSServiceError,
    EmbeddingModelError,
    LanguageModelError,
    RerankModelError,
    get_logger,
    observability,
)
from unified_kg_rag.shared.exceptions import (
    ModelConfigurationError,
    ModelUnreachableError,
    with_own_text,
)
from unified_kg_rag.shared.genai import (
    GEN_AI_PROVIDER_NAME,
    GEN_AI_REQUEST_MODEL,
    PROVIDER_AWS_BEDROCK,
    embedding_span,
)
from unified_kg_rag.shared.logging import log_error
from unified_kg_rag.shared.model_responses import (
    raise_if_scope_ended,
    track_response,
)
from unified_kg_rag.shared.query_stop import query_stopped, raise_if_stopped
from unified_kg_rag.shared.utils import error_name

logger = get_logger(__name__)


DEFAULT_ROLE_SESSION_NAME: str = "unified-kg-rag-on-aws-role-session"


ModelIdT = TypeVar("ModelIdT")
ModelInfoT = TypeVar("ModelInfoT")
WrapperT = TypeVar("WrapperT")


# The truncation buffer is at most 1/8 of a model's token limit.
_MAX_BUFFER_DIVISOR = 8


class BaseBedrockWrapper:
    _token_counter: BedrockTokenCounter | None = PrivateAttr(default=None)

    def __init__(
        self, token_counter: BedrockTokenCounter | None = None, **kwargs: Any
    ) -> None:
        super().__init__(**kwargs)
        self._token_counter = token_counter

    @property
    def _buffer_tokens(self) -> int:
        # Concrete subclasses (embeddings/rerank wrappers) declare buffer_tokens
        # as a pydantic Field; read it generically so the shared truncation
        # logic stays here without shadowing the subclass field.
        return int(getattr(self, "buffer_tokens", 0))

    def _truncate_text(
        self, text: str, max_chars: int | None, max_tokens: int | None, text_type: str
    ) -> str:
        if not max_chars and not max_tokens:
            return text

        final_text = text

        if max_tokens and self._token_counter is not None:
            # The buffer absorbs the token estimate's error. It is capped at a
            # fraction of the limit: Cohere Embed v3's 512-token window minus
            # the embeddings' 512-token default left no room, and every text
            # was sent as "". The cap leaves every larger window's buffer as is.
            buffer = min(self._buffer_tokens, max_tokens // _MAX_BUFFER_DIVISOR)
            effective_tokens = max_tokens - buffer
            truncated, token_count = self._token_counter.truncate_to_token_limit(
                text, effective_tokens
            )
            if len(truncated) < len(text):
                final_text = truncated
                original_count = self._token_counter.count_tokens(text)
                # nosemgrep: python.lang.security.audit.logging.logger-credential-leak.python-logger-credential-disclosure - LLM token counts, not credentials
                logger.warning(
                    "%s token count (%s) exceeds maximum (%s). Truncating.",
                    text_type.capitalize(),
                    original_count,
                    max_tokens,
                )

        if max_chars and len(text) > max_chars:
            char_truncated = text[:max_chars]
            if len(char_truncated) < len(final_text):
                final_text = char_truncated
                logger.warning(
                    "%s character count (%s) exceeds maximum (%s). Truncating.",
                    text_type.capitalize(),
                    len(text),
                    max_chars,
                )

        return final_text


class BaseBedrockModelFactory(Generic[ModelIdT, ModelInfoT, WrapperT], ABC):
    # Per-request socket read timeout. A single LLM/embedding response completes
    # in well under this; the cap exists so a stalled Converse call (no bytes
    # from the server) fails fast and is retried, instead of blocking a worker
    # for many minutes. Kept generous enough for long generations (community
    # reports, extended thinking) but short enough that a hung socket doesn't
    # freeze a whole ProcessPool-parallel stage (e.g. claim extraction).
    # A non-streaming call sends no bytes until the whole answer is ready, so
    # this also caps generation time. It is an ingestion item's call timeout
    # too (request_timeout_seconds, BatchProcessor): that wall-clock limit
    # starts before the request is sent, so it fires first, and the call it
    # abandons sends no resend (stop_at_query_stop) while its request ends
    # here moments later. 330 s: the 300 s call timeout of earlier versions
    # plus the margin it had kept below this one.
    BOTO_READ_TIMEOUT: ClassVar[int] = 330
    # TCP connect timeout. Without this, a client whose endpoint is unreachable
    # (e.g. a private/no-NAT VPC missing the relevant Bedrock interface endpoint,
    # such as bedrock-agent-runtime for the Rerank API) blocks at the socket
    # level effectively forever. A bounded connect timeout turns that hang into a
    # prompt, retryable error — which callers that degrade gracefully (e.g. the
    # hybrid scorer's rerank fallback to RRF-only) can actually catch.
    BOTO_CONNECT_TIMEOUT: ClassVar[int] = 10
    # "adaptive" adds client-side rate limiting on top of retries, which is
    # materially better for throttling-heavy Bedrock workloads than "standard".
    BOTO_RETRY_MODE: ClassVar[Literal["legacy", "standard", "adaptive"]] = "adaptive"
    # urllib3 connection-pool bounds. botocore defaults to 10 connections per
    # client, but an ingestion stage keeps up to processing.max_concurrency
    # Bedrock calls in flight through one client, and the query path up to
    # processing.io_workers; a smaller pool discards and re-opens connections
    # ("Connection pool is full"), paying a TLS handshake per call. The cap
    # keeps an extreme concurrency setting from opening an unbounded number of
    # sockets.
    BOTO_MIN_POOL_CONNECTIONS: ClassVar[int] = 10
    BOTO_MAX_POOL_CONNECTIONS: ClassVar[int] = 200

    @classmethod
    def max_pool_connections(cls, config: Config) -> int:
        """urllib3 pool size for a Bedrock client under ``config``'s concurrency."""
        processing = config.processing
        wanted = max(processing.max_concurrency, processing.io_workers)
        return max(
            cls.BOTO_MIN_POOL_CONNECTIONS, min(wanted, cls.BOTO_MAX_POOL_CONNECTIONS)
        )

    def _boto_config(
        self, read_timeout: float | None = None, total_max_attempts: int | None = None
    ) -> BotoConfig:
        # botocore accepts a plain retries dict at runtime; its stub uses a
        # private _RetryDict that a local dict does not nominally satisfy.
        # total_max_attempts counts the first request too: a query client's
        # search.model_max_attempts, else retry.model.client_max_attempts
        # (unset: botocore's default).
        if total_max_attempts is None:
            total_max_attempts = self.config.retry.model.client_max_attempts
        retries: dict[str, Any] = {"mode": self.BOTO_RETRY_MODE}
        if total_max_attempts is not None:
            retries["total_max_attempts"] = total_max_attempts
        if read_timeout is not None:
            return BotoConfig(
                connect_timeout=self.BOTO_CONNECT_TIMEOUT,
                read_timeout=read_timeout,
                retries=retries,  # type: ignore[arg-type]
                max_pool_connections=self.max_pool_connections(self.config),
            )
        return BotoConfig(
            connect_timeout=self.BOTO_CONNECT_TIMEOUT,
            retries=retries,  # type: ignore[arg-type]
            max_pool_connections=self.max_pool_connections(self.config),
        )

    def __init__(
        self,
        config: Config,
        boto_session: boto3.Session | None = None,
        region_name: str | None = None,
    ) -> None:
        self.config = config
        self.boto_session = boto_session or config_boto_session(config)
        self.boto_session = get_assumed_role_boto_session(
            self.boto_session, assumed_role_arn=config.aws.bedrock.assumed_role_arn
        )
        self.region_name = region_name or config.aws.bedrock_region
        # One client per purpose of the calls (_client_for), built on first
        # use: a query process never builds the ingestion one.
        self._purpose_clients: dict[ModelPurpose, Any] = {}
        self._purpose_clients_lock = threading.Lock()
        logger.debug(
            "Initialized %s for region: '%s'", self.__class__.__name__, self.region_name
        )

    def _new_client(self, boto_config: BotoConfig, purpose: ModelPurpose) -> Any:
        # Service name is resolved dynamically per subclass, so it is a plain
        # str and does not match types-boto3's literal-overloaded client().
        try:
            client = self.boto_session.client(
                self._get_boto_service_name(),  # type: ignore[call-overload]
                region_name=self.region_name,
                config=boto_config,
            )
        except BotoCoreError as e:
            # Credentials a provider resolves at once (a credential_process)
            # fail here, before any call: named as every call's would be.
            if not _is_credential_error(e):
                raise
            named = self.configuration_error(e)
            assert named is not None  # a credential error always is
            raise named from e
        self._instrument_client(client, purpose)
        return client

    def _usage_role(self, purpose: ModelPurpose) -> str:
        """The usage role (``shared.usage``) a runtime client of
        ``purpose``'s calls counts its requests under: the purpose here."""
        return purpose.value

    def _instrument_client(self, client: Any, purpose: ModelPurpose) -> None:
        """Count every request a new runtime client of ``purpose``'s calls
        sends, and those throttled (``sent_requests``,
        ``throttled_requests``), which botocore retries inside a call; stop
        its requests at a stopped reader (``stop_at_query_stop``); and close
        each event stream it opens when its answer stream ends
        (``track_event_streams``)."""
        service = self._get_boto_service_name()
        count_requests(client, service, self._usage_role(purpose))
        stop_at_query_stop(client, service)
        track_event_streams(client, service)

    def _client_for(self, purpose: ModelPurpose) -> Any:
        """The runtime client for a call made for ``purpose``, one per
        purpose, built on first use.

        Query calls get the query's read timeout and attempts
        (``search.model_timeout_seconds``, ``search.model_max_attempts``): on
        the ingestion client's 330 s and 6 requests, one stalled call held a
        query for 33 minutes. Evaluation calls get a client of their own with
        the ingestion settings, so what a client counts (its requests and the
        throttled ones) is its purpose's.
        """
        with self._purpose_clients_lock:
            client = self._purpose_clients.get(purpose)
            if client is None:
                boto_config = self._boto_config(
                    read_timeout=self.request_timeout_seconds(purpose),
                    total_max_attempts=(
                        self.config.search.model_max_attempts
                        if purpose is ModelPurpose.QUERY
                        else None
                    ),
                )
                client = self._purpose_clients[purpose] = self._new_client(
                    boto_config, purpose
                )
            return client

    def request_timeout_seconds(self, purpose: ModelPurpose) -> float:
        """The read timeout of the runtime client of ``purpose``'s calls:
        ``search.model_timeout_seconds`` for query calls, else
        :attr:`BOTO_READ_TIMEOUT`. An ingestion item's call timeout too
        (``adapters.llm.retry.call_timeout_for``)."""
        if purpose is ModelPurpose.QUERY:
            return self.config.search.model_timeout_seconds
        return self.BOTO_READ_TIMEOUT

    @abstractmethod
    def _get_boto_service_name(self) -> str:
        raise NotImplementedError

    def configuration_error(
        self, exc: BaseException, model_id: str | None = None
    ) -> ModelConfigurationError | None:
        """``exc`` as the configuration error it is (no valid credentials, a
        model id Bedrock refuses, no model access), naming ``model_id`` and
        the factory's region; else ``None``
        (:func:`bedrock_configuration_error`)."""
        # A subclass that skips __init__ (a test double) still has config.
        region = getattr(self, "region_name", None) or self.config.aws.bedrock_region
        return bedrock_configuration_error(exc, model_id=model_id, region=region)

    @abstractmethod
    def get_model(self, model_id: ModelIdT, **kwargs: Any) -> WrapperT:
        raise NotImplementedError

    @abstractmethod
    def get_model_info(self, model_id: ModelIdT) -> ModelInfoT | None:
        raise NotImplementedError


# Error codes for credentials that are missing, expired or invalid. Unlike a
# missing ListInferenceProfiles grant, these fail every later Bedrock call, so
# resolution must not hide them behind the bare-model-id fallback.
_CREDENTIAL_ERROR_CODES = frozenset(
    {
        "ExpiredToken",
        "ExpiredTokenException",
        "InvalidClientTokenId",
        "UnrecognizedClientException",
    }
)


def _is_credential_error(exc: BaseException) -> bool:
    """Whether ``exc`` says the credentials cannot be had: none, a missing
    profile, an SSO token that is expired (``TokenRetrievalError``), absent
    or refused (``SSOError``: never logged in, after ``aws sso logout``), or
    a failing ``credential_process`` (``CredentialRetrievalError``), or a
    service code of :data:`_CREDENTIAL_ERROR_CODES`."""
    if isinstance(
        exc,
        NoCredentialsError
        | PartialCredentialsError
        | ProfileNotFound
        | TokenRetrievalError
        | SSOError
        | CredentialRetrievalError,
    ):
        return True
    return (
        isinstance(exc, ClientError)
        and exc.response.get("Error", {}).get("Code") in _CREDENTIAL_ERROR_CODES
    )


# A ValidationException of the model id itself, not of the request: an id
# Bedrock does not know, one it serves only through an inference profile, a
# model past its end of life. Its message is matched, never shown.
_MODEL_ID_VALIDATION = re.compile(
    r"model identifier is invalid|on-demand throughput|inference profile",
    re.IGNORECASE,
)
# A refusal of a model past its active life, as a ValidationException ("has
# reached the end of its life") or a ResourceNotFoundException ("This Model is
# marked by provider as Legacy and you have not been actively using the model
# in the last 30 days"). Its message is matched, never shown.
_MODEL_LIFECYCLE = re.compile(r"end of (its )?life|legacy", re.IGNORECASE)
# A refusal of a model the account's data retention mode does not allow, as a
# ValidationException ("data retention mode 'default' is not available for this
# model", also of a region that never set one). Its message is matched, never
# shown.
_MODEL_DATA_RETENTION = re.compile(r"data retention mode", re.IGNORECASE)


def bedrock_configuration_error(
    exc: BaseException, *, model_id: str | None, region: str
) -> ModelConfigurationError | None:
    """``exc``, a Bedrock call's error, as the :class:`ModelConfigurationError`
    naming its model, region and remedy when it is one of the model or the
    credentials (every call would meet it), else ``None``: no valid
    credentials, ``AccessDeniedException`` (no model access, or the role may
    not invoke it), ``ResourceNotFoundException``, a ``ValidationException``
    of the model id (:data:`_MODEL_ID_VALIDATION`) or of the account's data
    retention mode (:data:`_MODEL_DATA_RETENTION`) and either of a model past
    its active life (:data:`_MODEL_LIFECYCLE`). The provider's message is
    never part of it (``error_name`` is)."""
    model = f"model '{model_id}'" if model_id else "the model"
    if _is_credential_error(exc):
        return ModelConfigurationError(
            f"No valid AWS credentials for Amazon Bedrock in region '{region}' "
            f"({error_name(exc)}): set AWS_PROFILE or aws.profile_name to a "
            "profile that exists, run `aws sso login` for an SSO profile, fix "
            "the profile's credential_process, or run with an instance or "
            "task role."
        )
    if not isinstance(exc, ClientError):
        return None
    code = bedrock_error_code(exc.response.get("Error"))
    message = str(exc.response.get("Error", {}).get("Message", ""))
    if code == "ValidationException" and _MODEL_DATA_RETENTION.search(message):
        remedy = (
            "the account's data retention mode there does not allow it (Claude "
            "Opus 5.6 and the Fable models need aws_review, under which AWS "
            "keeps inputs and outputs and may review them): set the mode it "
            "needs with `aws bedrock put-account-data-retention --mode <mode> "
            f"--region {region}`, or choose another model (models.*, "
            "--llm-model)"
        )
    elif code in {
        "ResourceNotFoundException",
        "ValidationException",
    } and _MODEL_LIFECYCLE.search(message):
        remedy = (
            "the provider marked the model Legacy or past its end of life, and "
            "Bedrock refuses a Legacy model to an account that has not called "
            "it in the last 30 days: choose an active model (models.*, "
            "--llm-model)"
        )
    elif code == "AccessDeniedException":
        remedy = (
            "allow the role bedrock:InvokeModel on it and on its inference "
            "profile; the account's first call of a model also subscribes the "
            "account to it, which takes a role with aws-marketplace:Subscribe "
            "and aws-marketplace:ViewSubscriptions (in GovCloud, enable it on "
            "the Model access page of the Amazon Bedrock console)"
        )
    elif code == "ResourceNotFoundException":
        remedy = (
            f"check the model id (models.*, --llm-model) and that the model is "
            f"offered in region '{region}' (aws.bedrock.region_name)"
        )
    elif code == "ValidationException" and _MODEL_ID_VALIDATION.search(message):
        remedy = (
            f"check the model id (models.*, --llm-model; a typo is refused "
            f"only here), name an inference profile for a model that needs "
            f"one (aws.bedrock.model_overrides), and check that the model is "
            f"offered in region '{region}'"
        )
    else:
        return None
    return ModelConfigurationError(
        f"Amazon Bedrock refused {model} in region '{region}' "
        f"({error_name(exc)}): {remedy}."
    )


class _OpenEventStream:
    """An event stream's HTTP response (urllib3's), closed for its query
    (``shared.model_responses``) from any thread. It is read on a worker
    thread, and closing a response waits for a read in progress, so its
    socket is shut down for reading first: a read blocked on it returns at
    once. Released to the pool (read to its end), it is left alone.

    The reading thread releases the connection as the stream ends
    (``release_conn``: back in the pool, then no longer the response's), so
    a close at that moment could shut down and close a connection another
    request had already taken. The response's release and the close run
    under one lock: the close touches the connection only while it is
    still this response's."""

    def __init__(self, raw: Any) -> None:
        self._raw = raw
        self._lock = threading.RLock()
        release = getattr(raw, "release_conn", None)
        if callable(release):

            def release_conn() -> None:
                with self._lock:
                    release()

            raw.release_conn = release_conn

    @property
    def is_closed(self) -> bool:
        raw = self._raw
        return bool(getattr(raw, "closed", False)) or raw.connection is None

    def close(self) -> None:
        with self._lock:
            sock = getattr(self._raw.connection, "sock", None)
            if sock is not None:
                with contextlib.suppress(OSError):
                    sock.shutdown(socket.SHUT_RD)
            self._raw.close()

    async def aclose(self) -> None:
        # Not on the event loop: the close waits for a read in progress.
        await asyncio.to_thread(self.close)


def _track_event_streams(
    http_response: Any = None, parsed: Any = None, **_: Any
) -> None:
    if isinstance(parsed, dict) and any(
        isinstance(value, EventStream) for value in parsed.values()
    ):
        raw = getattr(http_response, "raw", None)
        if raw is not None and hasattr(raw, "connection"):
            track_response(_OpenEventStream(raw))


def track_event_streams(client: Any, service: str) -> None:
    """Close each event stream (``ConverseStream``'s, ``InvokeModelWith
    ResponseStream``'s) a call of ``client`` opens when the stream of the
    query it is opened for ends (``shared.model_responses``): it is read on
    a worker thread, which reads on, holding the connection, after the
    query is cancelled."""
    client.meta.events.register(f"after-call.{service}", _track_event_streams)


class BedrockCrossRegionModelHelper:
    # Cache the system-defined inference-profile id set per region. Resolving a
    # model id used to call list_inference_profiles on EVERY get_model() (twice
    # when enable_global_profile) — once per model creation across the whole
    # pipeline. The set is process-stable, so fetch it once per region.
    _profiles_by_region: ClassVar[dict[str, set[str]]] = {}
    # The models a region serves itself (on-demand throughput), once asked
    # (None: the role may not): only without the global profile, where no
    # profile of the country is listed. Bedrock adds regions to a model over
    # time, so no table here holds them.
    _on_demand_by_region: ClassVar[dict[str, set[str] | None]] = {}
    # The connection error of a region whose control plane could not be
    # reached while resolving (a region Bedrock is not offered in, no
    # network path): a model that needs a profile is then unreachable,
    # not a missing grant.
    _unreachable_by_region: ClassVar[dict[str, BaseException]] = {}

    @staticmethod
    def get_cross_region_model_id(
        boto_session: boto3.Session,
        model_id: str,
        region_name: str,
        assumed_role_arn: str | None = None,
        enable_global_profile: bool = False,
    ) -> str:
        model_id = str(model_id)
        if base_model_id(model_id) != model_id or model_id.startswith("arn:"):
            # Already an inference-profile id (e.g. 'us.anthropic.…') or an
            # ARN (inference profile or provisioned model): invoked as given.
            return model_id
        try:
            boto_session = get_assumed_role_boto_session(
                boto_session, assumed_role_arn=assumed_role_arn
            )
            bedrock_client = boto_session.client("bedrock", region_name=region_name)

            # First: an error of the credentials or the endpoint shows here.
            BedrockCrossRegionModelHelper._get_available_profiles(
                bedrock_client, region_name
            )
            for profile_id in BedrockCrossRegionModelHelper._profile_candidates(
                model_id, region_name, enable_global_profile
            ):
                available = (
                    BedrockCrossRegionModelHelper._is_served_in_region
                    if profile_id == model_id
                    else BedrockCrossRegionModelHelper._is_cross_region_model_available
                )
                if available(bedrock_client, profile_id, region_name):
                    logger.debug("Invoking the model by '%s'", profile_id)
                    return profile_id
            logger.debug(
                "Cross-region models not available, using standard model: '%s'",
                model_id,
            )
            return model_id
        except Exception as e:  # noqa: BLE001 - uses the base model id
            cause = e.__cause__ if isinstance(e, AWSServiceError) else e
            if cause is not None and is_unreachable_error(cause):
                BedrockCrossRegionModelHelper._unreachable_by_region[region_name] = (
                    cause
                )
            if cause is not None and _is_credential_error(cause):
                named = bedrock_configuration_error(
                    cause, model_id=model_id, region=region_name
                )
                assert named is not None  # a credential error always is
                raise named from cause
            log_error(
                logger,
                logging.WARNING,
                "Failed to resolve cross-region model for '%s': %s. Falling back to standard model.",
                model_id,
                error=e,
            )
            return model_id

    @classmethod
    def unresolved_profile_error(
        cls,
        model_id: str,
        region_name: str,
        error_class: type[LanguageModelError] | type[EmbeddingModelError],
        problem: str,
        enable_global_profile: bool = True,
    ) -> Exception:
        """The error of ``model_id``, which needs a cross-region inference
        profile none resolved for in ``region_name``: ``problem`` and what to
        change as ``error_class``, or a ``ModelUnreachableError`` naming the
        region when its control plane could not be reached."""
        unreachable = cls._unreachable_by_region.get(region_name)
        if unreachable is None:
            remedy = cls._unresolved_profile_remedy(model_id, region_name)
            if not enable_global_profile:
                remedy += cls._in_region_remedy(model_id, region_name)
            return with_own_text(error_class(f"{problem} {remedy}"))
        error = ModelUnreachableError(
            f"Amazon Bedrock in region '{region_name}' could not be reached "
            f"({type(unreachable).__name__}) to resolve the inference profile "
            f"of model '{model_id}'. Check aws.bedrock.region_name (a region Bedrock "
            "is offered in) and the network path to Bedrock (a VPC endpoint for "
            "bedrock as well as bedrock-runtime, a proxy)."
        )
        error.__cause__ = unreachable
        return error

    @classmethod
    def _unresolved_profile_remedy(cls, model_id: str, region_name: str) -> str:
        """What to change when no profile resolved for ``model_id`` in
        ``region_name``, by what its profile list holds."""
        profiles = cls._profiles_by_region.get(region_name)
        if profiles is None:
            return (
                "The profiles there could not be listed: grant "
                "bedrock:ListInferenceProfiles, or configure the id of a profile "
                "as the model (models.*)."
            )
        listed = sorted(p for p in profiles if p.endswith(f".{model_id}"))
        if not listed:
            return (
                "Bedrock lists none for it there: choose another region "
                "(aws.bedrock.region_name) or another model (models.*)."
            )
        return (
            f"Bedrock lists {', '.join(listed)} there: configure the one to use "
            "as the model (models.*), or turn aws.bedrock.enable_global_profile "
            "on for a global one."
        )

    @classmethod
    def _in_region_remedy(cls, model_id: str, region_name: str) -> str:
        """The provider's models ``region_name`` serves itself, which need no
        profile, or that they could not be listed."""
        on_demand = cls._on_demand_by_region.get(region_name)
        if on_demand is None:
            return (
                " The models the region serves itself could not be listed: grant "
                "bedrock:ListFoundationModels."
            )
        served = sorted(on_demand & curated_models_like(model_id))
        if not served:
            return ""
        return f" The region itself serves {', '.join(served)}."

    @staticmethod
    def _profile_candidates(
        model_id: str, region_name: str, enable_global_profile: bool
    ) -> list[str]:
        """The ids to invoke ``model_id`` by in ``region_name``: the first
        that is available there. ``model_id`` itself, processed in the
        region, is one only without the global profile, which asks for the
        nearest."""
        nearest = nearest_invocation_ids(model_id, region_name)
        if not enable_global_profile:
            return nearest
        return [f"global.{model_id}", *(p for p in nearest if p != model_id)]

    @classmethod
    def _get_available_profiles(cls, bedrock_client: Any, region_name: str) -> set[str]:
        """System-defined inference-profile ids for a region, fetched once.

        Cached per region on the class so resolving many models in one process
        does not re-issue list_inference_profiles each time.
        """
        cached = cls._profiles_by_region.get(region_name)
        if cached is not None:
            return cached
        try:
            response = bedrock_client.list_inference_profiles(
                maxResults=1000, typeEquals="SYSTEM_DEFINED"
            )
            profiles = {
                profile["inferenceProfileId"]
                for profile in response.get("inferenceProfileSummaries", [])
            }
            cls._unreachable_by_region.pop(region_name, None)
        except Exception as e:
            raise AWSServiceError.caused_by(
                "Failed to check cross-region model availability", e
            ) from e
        cls._profiles_by_region[region_name] = profiles
        return profiles

    @classmethod
    def _is_cross_region_model_available(
        cls, bedrock_client: Any, cross_region_id: str, region_name: str
    ) -> bool:
        return cross_region_id in cls._get_available_profiles(
            bedrock_client, region_name
        )

    @classmethod
    def _is_served_in_region(
        cls, bedrock_client: Any, model_id: str, region_name: str
    ) -> bool:
        """Whether ``region_name`` serves ``model_id`` itself. One request a
        region; one that fails (a role without the grant) is taken as not."""
        if region_name not in cls._on_demand_by_region:
            try:
                listed = bedrock_client.list_foundation_models(
                    byInferenceType="ON_DEMAND"
                )["modelSummaries"]
            except Exception as e:  # noqa: BLE001 - the profiles remain
                log_error(
                    logger,
                    logging.WARNING,
                    "Failed to list the models region '%s' serves itself "
                    "(bedrock:ListFoundationModels): %s. Looking for a "
                    "cross-region inference profile only.",
                    region_name,
                    error=e,
                )
                if isinstance(e, ClientError) and (
                    bedrock_error_code(e.response.get("Error"))
                    == "AccessDeniedException"
                ):
                    # As every later one is; another error may pass.
                    cls._on_demand_by_region[region_name] = None
                return False
            cls._on_demand_by_region[region_name] = {m["modelId"] for m in listed}
        return cls.serves_in_region(model_id, region_name)

    @classmethod
    def serves_in_region(cls, model_id: str, region_name: str) -> bool:
        """Whether ``region_name`` is known to serve ``model_id`` itself."""
        return model_id in (cls._on_demand_by_region.get(region_name) or ())

    @classmethod
    def keeps_model_id(
        cls, model_id: str, region_name: str, enable_global_profile: bool = False
    ) -> bool:
        """Whether :meth:`get_cross_region_model_id` returns ``model_id``
        itself for good: the region serves it, or its profile list was read
        and holds none to invoke it by. The lists are read once per
        process."""
        if not enable_global_profile and cls.serves_in_region(model_id, region_name):
            return True
        profiles = cls._profiles_by_region.get(region_name)
        if profiles is None:
            return False
        return profiles.isdisjoint(
            cls._profile_candidates(model_id, region_name, enable_global_profile)
        )


def _raise_if_unread(**_: Any) -> None:
    """``before-send``: no request once the reader stopped, nor once the
    answer stream it is for ended (a late worker thread's)."""
    raise_if_stopped()
    raise_if_scope_ended()


# Where a needs-retry keeps the retry-quota cost botocore's retry handler
# took for an earlier attempt of the call, while the handler decides on
# this one (_RetryQuotaRefund).
_EARLIER_RETRY_COST = "kg_rag_earlier_retry_quota_capacity"


class _RetryQuotaRefund:
    """Gives back the retry quota botocore's retry handler took for a resend
    the reader's stop prevents.

    In ``standard`` and ``adaptive`` mode the handler (on
    ``needs-retry.<service>``) takes a resend's cost from the client's retry
    quota before it computes the delay (5 units for a throttle, 14
    otherwise, of 500): a stop that then ends the call unresent would leave
    the cost spent, so a client whose readers stop during throttling would
    run out of retries for every other caller. The cost of the attempt the
    handler retries is in the call's request context
    (``retry_quota_capacity``, the amount botocore itself releases when a
    retried call succeeds); :meth:`before` sets an earlier attempt's aside,
    so what is there after the handler is this attempt's, and :meth:`after`
    puts it back when the handler took none, as botocore's accounting
    expects."""

    def __init__(self, client: Any, service: str) -> None:
        self._quota = _retry_quota(client, service)

    def before(self, request_dict: Any = None, **_: Any) -> None:
        context = _request_context(request_dict)
        if context is not None and "retry_quota_capacity" in context:
            context[_EARLIER_RETRY_COST] = context.pop("retry_quota_capacity")

    def after(self, context: dict[str, Any] | None, *, refund: bool) -> None:
        if context is None:
            return
        earlier = context.pop(_EARLIER_RETRY_COST, None)
        taken = context.get("retry_quota_capacity")
        if taken is None:
            if earlier is not None:
                context["retry_quota_capacity"] = earlier
            return
        if refund and self._quota is not None:
            self._quota.release(taken)


def _request_context(request_dict: Any) -> dict[str, Any] | None:
    context = request_dict.get("context") if isinstance(request_dict, dict) else None
    return context if isinstance(context, dict) else None


def _retry_quota(client: Any, service: str) -> Any:
    """The ``botocore.retries.quota.RetryQuota`` the retry handler of
    ``client`` takes resend costs from; ``None`` in ``legacy`` mode, which
    keeps none (or a botocore that registers its handler otherwise)."""
    emitter = getattr(client.meta.events, "_emitter", None)
    registered = getattr(emitter, "_unique_id_handlers", {}).get(
        f"retry-config-{service}"
    )
    handler = registered.get("handler") if isinstance(registered, dict) else None
    checker = getattr(getattr(handler, "__self__", None), "_retry_quota", None)
    quota = getattr(checker, "_quota", None)
    return quota if callable(getattr(quota, "release", None)) else None


def _stop_failed_attempt(
    refund: _RetryQuotaRefund,
    response: Any = None,
    caught_exception: Any = None,
    request_dict: Any = None,
    **_: Any,
) -> None:
    """``needs-retry``: no resend of a failed attempt once the reader
    stopped, the retry quota botocore took for it given back. It fires
    after a successful attempt too, whose response (an open event stream)
    the caller reads and closes: that one is left alone, as raising there
    would leave it open."""
    http_response = response[0] if isinstance(response, tuple) else None
    failed = caught_exception is not None or (
        getattr(http_response, "status_code", 200) >= 300
    )
    stopped = failed and query_stopped()
    refund.after(_request_context(request_dict), refund=stopped)
    if stopped:
        raise asyncio.CancelledError


def stop_at_query_stop(client: Any, service: str) -> None:
    """Make the requests botocore sends and resends inside one call of
    ``client`` stop points of a query whose reader stopped
    (``shared.query_stop``), as the application's retry backoffs are:
    no request is sent after the stop, before or after the client-side rate
    limiter's wait (``adaptive`` mode), and no resend follows a failed
    attempt (whose retry-quota cost is given back: ``_RetryQuotaRefund``).
    The stop raises ``asyncio.CancelledError`` in the calling
    thread, where no response is held (a successful attempt's open stream
    is left to its caller); outside such a query the handlers do
    nothing. A request a worker thread would send after the answer stream
    it is for ended (``shared.model_responses``) is refused the same way:
    nobody reads it."""
    events = client.meta.events
    refund = _RetryQuotaRefund(client, service)
    # A more specific event's handlers run before a less specific one's:
    # first of all, before botocore's retry handler, an earlier attempt's
    # quota cost is set aside, so the one it takes for this attempt is
    # known. Last of all, on the bare "needs-retry": the failed attempt that
    # ends at the stop was sent, so the attempt counter (count_requests) and
    # the adaptive rate limiter (on the bare event too) see it first;
    # botocore waits for a resend only after every handler returned.
    events.register_first(
        f"needs-retry.{service}",
        refund.before,
        unique_id=f"kg-rag-retry-quota-before.{service}",
    )
    events.register_last(
        "needs-retry",
        functools.partial(_stop_failed_attempt, refund),
        unique_id="kg-rag-stop-needs-retry",
    )
    # Before the limiter's wait and after it (the limiter's handler is on
    # the bare "before-send"): no limiter token is taken after the stop,
    # and nothing is sent after a stop during the wait.
    events.register_first(
        f"before-send.{service}",
        _raise_if_unread,
        unique_id=f"kg-rag-stop-before-send.{service}",
    )
    events.register_last(
        "before-send", _raise_if_unread, unique_id="kg-rag-stop-before-send"
    )


class BedrockEmbeddingsWrapper(BaseBedrockWrapper, BedrockEmbeddings):
    buffer_tokens: int = Field(default=512, ge=0)
    max_sequence_length: int | None = Field(default=None)
    max_sequence_tokens: int | None = Field(default=None)
    # Application-level retry for transient Bedrock model errors (e.g. HTTP 424
    # ModelErrorException) that botocore's retry modes do not cover. Applied
    # per InvokeModel call, so every sync/async embed path benefits and a
    # failure mid-batch does not restart the already-embedded texts. The
    # factory sets it from the retry section (retry.model).
    transient_retry: RetryPolicy = Field(default_factory=RetryPolicy)

    def _invoke_model(self, input_body: dict[str, Any] | None = None) -> dict[str, Any]:
        # Single choke point for every embedding request in langchain-aws
        # (embed_documents, embed_query, Cohere batch, and the async variants,
        # which run embed_query in an executor).
        body = input_body or {}
        try:
            response = call_with_transient_retry(
                lambda: super(BedrockEmbeddingsWrapper, self)._invoke_model(
                    input_body=body
                ),
                is_transient=is_transient_bedrock_error,
                operation=f"embed:{self.model_id}",
                policy=self.transient_retry,
            )
        except Exception as e:
            # No credentials, a refused model id, no access: every embed call
            # would meet it, so it is named as the setting to change.
            # The factory hands the wrapper its client, whose region it is.
            region = getattr(getattr(self.client, "meta", None), "region_name", None)
            named = bedrock_configuration_error(
                e, model_id=self.model_id, region=str(region or self.region_name)
            )
            if named is None:
                raise
            raise named from e
        # Titan reports its input tokens; Cohere's are estimated.
        texts = body["texts"] if "texts" in body else [body.get("inputText") or ""]
        record_embedding_request(
            self.model_id,
            [str(t) for t in texts],
            response.get("inputTextTokenCount") if isinstance(response, dict) else None,
        )
        return response

    def _embedding_span(
        self, texts: int, characters: int
    ) -> AbstractContextManager[Any]:
        """One GenAI ``embeddings`` span per embed call (no text content).

        The async batch path fans out to one ``embed_query`` per text; the
        nested calls stay inside the batch's span instead of adding their own.
        """
        if _IN_EMBEDDING_SPAN.get() or not observability.is_enabled():
            return contextlib.nullcontext()
        return _embedding_span_scope(
            embedding_span(
                PROVIDER_AWS_BEDROCK,
                self.model_id,
                texts=texts,
                characters=characters,
            )
        )

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            logger.warning("No texts provided for embedding")
            return []
        truncated_texts = [
            self._truncate_text(
                text, self.max_sequence_length, self.max_sequence_tokens, "document"
            )
            for text in texts
        ]
        with self._embedding_span(len(texts), sum(len(t) for t in truncated_texts)):
            return super().embed_documents(truncated_texts)

    async def aembed_documents(self, texts: list[str]) -> list[list[float]]:
        with self._embedding_span(len(texts), sum(len(t) for t in texts)):
            return await super().aembed_documents(texts)

    def embed_query(self, text: str) -> list[float]:
        truncated_text = self._truncate_text(
            text, self.max_sequence_length, self.max_sequence_tokens, "query"
        )
        with self._embedding_span(1, len(truncated_text)):
            return super().embed_query(truncated_text)


# Set while an embeddings span is open, so nested embed calls add none.
_IN_EMBEDDING_SPAN: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "_IN_EMBEDDING_SPAN", default=False
)


@contextlib.contextmanager
def _embedding_span_scope(
    span_context: AbstractContextManager[Any],
) -> Iterator[Any]:
    token = _IN_EMBEDDING_SPAN.set(True)
    try:
        with span_context as span:
            yield span
    finally:
        _IN_EMBEDDING_SPAN.reset(token)


class BedrockEmbeddingModelFactory(
    BaseBedrockModelFactory[
        EmbeddingModelId | str, EmbeddingModelInfo, BedrockEmbeddingsWrapper
    ]
):
    def _get_boto_service_name(self) -> str:
        return "bedrock-runtime"

    def _usage_role(self, purpose: ModelPurpose) -> str:
        return "embedding"

    # Whether an embed call's error is the text's own (a ValidationException
    # such as "Too many input tokens"): counted against its document.
    is_item_error = staticmethod(is_bedrock_item_error)

    @staticmethod
    def _catalog_id(model_id: EmbeddingModelId | str) -> EmbeddingModelId | None:
        """The catalog member behind a model id, profile id or profile ARN."""
        try:
            return EmbeddingModelId(profile_target_model_id(model_id_value(model_id)))
        except ValueError:
            return None

    def get_model_info(
        self, model_id: EmbeddingModelId | str
    ) -> EmbeddingModelInfo | None:
        return get_embedding_model_info(model_id_value(model_id))

    def _resolve_invocation_id(self, catalog_id: EmbeddingModelId, given: str) -> str:
        """The id to invoke: ``given`` when it is already a profile id or ARN
        or the model has on-demand throughput in this region, else the
        cross-region profile the chat path would pick, failing fast when none
        resolved."""
        region = self.region_name or ""
        if given != catalog_id.value or not requires_embedding_profile(
            catalog_id, region
        ):
            # On-demand where it exists: a profile would move the calls to
            # the profile's quota, routing and IAM resources.
            return given
        resolved = BedrockCrossRegionModelHelper.get_cross_region_model_id(
            self.boto_session,
            given,
            region,
            assumed_role_arn=self.config.aws.bedrock.assumed_role_arn,
            enable_global_profile=self.config.aws.bedrock.enable_global_profile,
        )
        if (
            resolved == catalog_id.value
            and not BedrockCrossRegionModelHelper.serves_in_region(resolved, region)
        ):
            raise BedrockCrossRegionModelHelper.unresolved_profile_error(
                catalog_id.value,
                region,
                EmbeddingModelError,
                f"Embedding model '{catalog_id.value}' has no on-demand "
                f"throughput in region '{region}' and no cross-region inference "
                f"profile resolved for it.",
                self.config.aws.bedrock.enable_global_profile,
            )
        return resolved

    def get_model(
        self, model_id: EmbeddingModelId | str, **kwargs: Any
    ) -> BedrockEmbeddingsWrapper:
        given = model_id_value(model_id)
        catalog_id = self._catalog_id(model_id)
        model_info = None if catalog_id is None else self.get_model_info(catalog_id)
        if catalog_id is None or not model_info:
            raise EmbeddingModelError(f"Unsupported embedding model ID: '{given}'")
        model_id = catalog_id

        model_kwargs = {}
        dimensions = kwargs.pop("dimensions", None)
        purpose = ModelPurpose(kwargs.pop("model_purpose", ModelPurpose.QUERY))

        if dimensions:
            supported_dims = model_info.dimensions
            is_supported = False
            if isinstance(supported_dims, list):
                is_supported = dimensions in supported_dims
            elif isinstance(supported_dims, int):
                is_supported = dimensions == supported_dims

            if not is_supported:
                raise EmbeddingModelError(
                    f"Dimension {dimensions} is not supported by model '{model_id.value}'. "
                    f"Supported dimensions: {supported_dims}"
                )
            # Under the provider's own key; a model with one dimension
            # takes none.
            if parameter := embedding_dimension_parameter(model_id):
                model_kwargs[parameter] = dimensions

        # CountTokens takes a Converse-shaped input, which embedding models do
        # not accept: without a client the counter uses the script-aware
        # estimate instead of paying a failing round trip per text.
        token_counter = BedrockTokenCounter(model_id=model_id.value, client=None)
        invocation_id = self._resolve_invocation_id(model_id, given)
        model = BedrockEmbeddingsWrapper(
            client=self._client_for(purpose),
            model_id=invocation_id,
            # The request body is the provider's (cohere/amazon); name it from
            # the catalog id, since a profile ARN does not carry it.
            provider=model_id.value.split(".", 1)[0],
            model_kwargs=model_kwargs,
            max_sequence_length=model_info.max_sequence_length,
            max_sequence_tokens=model_info.max_sequence_tokens,
            transient_retry=self.config.retry.model,
            # Accepted by BaseBedrockWrapper.__init__; pydantic's generated
            # __init__ signature hides it from mypy.
            token_counter=token_counter,  # type: ignore[call-arg]
            **kwargs,
        )
        logger.debug("Created embedding model: '%s'", invocation_id)
        return model


class BedrockLanguageModelFactory(
    BaseBedrockModelFactory[str, LanguageModelInfo, ChatBedrock | ChatBedrockConverse]
):
    DEFAULT_TEMPERATURE: ClassVar[float] = 0.0
    DEFAULT_TOP_K: ClassVar[int] = 50
    DEFAULT_THINKING_BUDGET_TOKENS: ClassVar[int] = 2048

    def __init__(
        self,
        config: Config,
        boto_session: boto3.Session | None = None,
        region_name: str | None = None,
    ) -> None:
        super().__init__(config, boto_session, region_name)
        # The id each model id is invoked by, once known (resolved_model_id):
        # the factory's session, region and profile settings do not change.
        self._invocation_ids: dict[str, str] = {}

    def _get_boto_service_name(self) -> str:
        return "bedrock-runtime"

    # Whether an error is worth a retry: the ingestion batch retries and the
    # query-chain retry of ``setup_chain``.
    is_transient_error = staticmethod(is_transient_bedrock_error)
    # Whether an ingestion item's error counts against its document.
    is_item_error = staticmethod(is_bedrock_item_error)

    @property
    def transient_retry(self) -> RetryPolicy:
        """The retry policy ``setup_chain`` applies to query chains."""
        return self.config.retry.model

    @property
    def query_prompt_cache_ttl(self) -> str:
        """The cache-checkpoint TTL ``setup_chain`` asks for on query chains."""
        return self.config.aws.bedrock.query_prompt_cache_ttl

    @staticmethod
    def prompt_cache_marker(llm: Any) -> PromptCacheMarker:
        """The prompt-cache marker ``setup_chain`` puts on a system prompt of
        ``llm``: Converse (``ChatBedrockConverse``, every inference profile)
        takes a native ``cachePoint`` block, the InvokeModel body
        (``ChatBedrock``) an Anthropic ``cache_control`` key."""
        return (
            "cache_point" if isinstance(llm, ChatBedrockConverse) else "cache_control"
        )

    def get_model_info(self, model_id: str) -> LanguageModelInfo:
        """Capability record for any model id (see get_language_model_info)."""
        return get_language_model_info(
            model_id, self.config.aws.bedrock.model_overrides
        )

    def resolved_model_id(self, model_id: str) -> str:
        """The id :meth:`get_model` invokes ``model_id`` by, and records its
        usage under: its cross-region inference profile when one resolves.

        Known ids are not resolved again: the id the last model built for
        ``model_id`` took, else a profile resolved before, or ``model_id``
        itself once the region serves it or lists no profile for it. A
        query extraction cache hit records its usage under this id on the
        event loop, and with ``aws.bedrock.assumed_role_arn`` a resolution
        calls ``sts:GetCallerIdentity``. A failed resolution here, which also
        returns ``model_id``, is not kept."""
        model_id = str(model_id)
        known = self._invocation_ids.get(model_id)
        if known is not None:
            return known
        resolved = self._cross_region_model_id(model_id)
        if resolved != model_id or BedrockCrossRegionModelHelper.keeps_model_id(
            model_id,
            self.region_name or "",
            self.config.aws.bedrock.enable_global_profile,
        ):
            self._invocation_ids[model_id] = resolved
        return resolved

    def _cross_region_model_id(self, model_id: str) -> str:
        """``model_id``'s cross-region inference profile when one resolves,
        else ``model_id`` (``BedrockCrossRegionModelHelper``)."""
        return BedrockCrossRegionModelHelper.get_cross_region_model_id(
            self.boto_session,
            model_id,
            self.region_name or "",
            assumed_role_arn=self.config.aws.bedrock.assumed_role_arn,
            enable_global_profile=self.config.aws.bedrock.enable_global_profile,
        )

    def get_model(
        self,
        model_id: str,
        **kwargs: Any,
    ) -> ChatBedrock | ChatBedrockConverse:
        model_id = str(model_id)
        model_info = self.get_model_info(model_id)
        # Resolved for each model built, not read from the kept ids: a kept
        # id can be the bare id of a failed resolution.
        resolved_model_id = self._cross_region_model_id(model_id)
        is_cross_region = base_model_id(resolved_model_id) != resolved_model_id
        if (
            model_info.requires_inference_profile
            and not is_cross_region
            and not BedrockCrossRegionModelHelper.serves_in_region(
                model_id, self.region_name or ""
            )
        ):
            # Claude 4.6+ has no ON_DEMAND throughput in most regions, where the
            # bare model id is not invocable. Resolution silently falls
            # back to it, which would surface later as an opaque Bedrock error —
            # fail here with the actual remedy instead.
            raise BedrockCrossRegionModelHelper.unresolved_profile_error(
                model_id,
                self.region_name or "",
                LanguageModelError,
                f"Model '{model_id}' is only available through a "
                f"cross-region inference profile, but none resolved in region "
                f"'{self.region_name}'.",
                self.config.aws.bedrock.enable_global_profile,
            )
        # ChatBedrock speaks the Anthropic InvokeModel body; every other provider
        # (and every inference profile) goes through the provider-neutral
        # Converse API, so an on-demand non-Anthropic model is never sent an
        # Anthropic-shaped body. A Claude model most regions serve by profile
        # is sent the same request where the region serves it itself.
        use_converse = (
            is_cross_region
            or model_info.requires_inference_profile
            or model_info.provider != "anthropic"
        )
        # The tier picks the configured reasoning effort (fast vs default); a
        # caller may pass model_tier explicitly.
        kwargs.setdefault("model_tier", self.config.model_tier(model_id))
        model_config = self._build_model_config(
            model_info, resolved_model_id, use_converse, **kwargs
        )
        purpose = ModelPurpose(kwargs.get("model_purpose", ModelPurpose.QUERY))
        self._apply_tracing(model_config, resolved_model_id, purpose)
        # Always on: the usage accounting (shared.usage) needs no tracing.
        # First: a call past a usage limit is refused before the tracing
        # handler starts its span.
        model_config["callbacks"] = with_callback(
            model_config.get("callbacks"),
            UsageCallbackHandler(resolved_model_id, role=purpose.value),
            first=True,
        )
        if purpose is ModelPurpose.QUERY:
            # A query's calls stream (ConverseStream, InvokeModelWithResponse
            # Stream) under ainvoke too, the chunks gathered into one
            # response: the query's stop can close an event stream
            # (track_event_streams), never an unstreamed call, which runs to
            # its end on a worker thread, generating and billed, after a
            # cancelled caller left (ADR-0007). Same tokens and price.
            model_config["streaming"] = True
        model_class = ChatBedrockConverse if use_converse else ChatBedrock
        model = model_class(**model_config)
        # The id this model's calls are recorded under: a cache hit's too.
        self._invocation_ids[model_id] = resolved_model_id
        logger.debug(
            "Created language model: '%s' with class %s",
            resolved_model_id,
            model_class.__name__,
        )
        return model

    def _build_model_config(
        self,
        model_info: LanguageModelInfo,
        resolved_model_id: str,
        is_cross_region: bool,
        **kwargs: Any,
    ) -> dict[str, Any]:
        enable_thinking = kwargs.get("enable_thinking", False)
        thinking_tokens = self._thinking_tokens(model_info, **kwargs)
        # An explicit max_tokens is clamped as requested; otherwise the default
        # cap applies, raised to the prompt's own output floor: an ingestion
        # prompt's floor is its answer, plus the reasoning of a request that
        # reasons (none for a model that does not: Bedrock reserves input +
        # max_tokens against the tokens-per-minute quota).
        floor = kwargs.get("min_output_tokens", 0)
        if floor and kwargs.get("model_purpose") == ModelPurpose.INGESTION:
            floor += thinking_tokens
        final_max_tokens = self._validate_max_tokens(
            kwargs.get("max_tokens")
            or effective_max_output_tokens(
                model_info, self.config.models.default_max_output_tokens, floor
            ),
            model_info,
        )
        # A short-answer query prompt caps it (search.output_ceilings), with
        # room left for the request's reasoning.
        if not kwargs.get("max_tokens") and (ceiling := kwargs.get("output_ceiling")):
            final_max_tokens = ceiled_output_tokens(
                final_max_tokens, int(ceiling), thinking_tokens
            )
        manual_budget = (
            model_info.provider == "anthropic" and not model_info.uses_adaptive_thinking
        )
        if (
            not kwargs.get("max_tokens")
            and thinking_tokens
            and (kwargs.get("effort") or manual_budget)
        ):
            # Reasoning counts toward max_tokens on every family: a query's
            # effort (and an older Claude's manual budget, which Bedrock
            # refuses unless it is below max_tokens) raises the default cap
            # to leave the answer its floor above it, never past the
            # model's maximum. A tier's effort keeps the configured cap.
            final_max_tokens = reasoning_output_tokens(
                final_max_tokens, thinking_tokens, model_info
            )
        config = self._build_base_config(
            resolved_model_id, is_cross_region, model_info, **kwargs
        )
        token_params: dict[str, Any] = {"max_tokens": final_max_tokens}
        if model_info.supports_sampling_params:
            temperature = kwargs.get("temperature", self.DEFAULT_TEMPERATURE)
            # Thinking models sample at a fixed temperature of 1.0.
            final_temperature = (
                1.0
                if self._should_enable_thinking(enable_thinking, model_info)
                else temperature
            )
            if final_temperature != temperature:
                logger.debug("Adjusting temperature to 1.0 for thinking mode")
            token_params["temperature"] = final_temperature
        else:
            # Claude 4.7+ removed temperature/top_p/top_k; sending any of them
            # returns a 400. Behaviour is steered by prompting and 'effort'.
            logger.debug(
                "Omitting sampling parameters for '%s' (unsupported by model)",
                resolved_model_id,
            )
        if is_cross_region:
            config.update(token_params)
        else:
            config["model_kwargs"].update(token_params)
        if model_info.native_1m_context_window:
            # 1M is the default window on Claude 5 — the beta opt-in header
            # that older models need is unnecessary (and misleading) here.
            logger.debug(
                "Model '%s' has a native 1M context window; skipping beta header",
                resolved_model_id,
            )
        elif (
            self.config.aws.bedrock.enable_1m_context
            and model_info.supports_1m_context_window
            and model_info.provider == "anthropic"
        ):
            if is_cross_region:
                config.setdefault("additional_model_request_fields", {}).update(
                    {"anthropic_beta": ["context-1m-2025-08-07"]}
                )
            else:
                config["model_kwargs"].setdefault(
                    "additionalModelRequestFields", {}
                ).update({"anthropic_beta": ["context-1m-2025-08-07"]})
            logger.debug("Applied 1M context window support")
        self._apply_model_features(config, model_info, is_cross_region, **kwargs)
        return config

    def _build_base_config(
        self,
        resolved_model_id: str,
        is_cross_region: bool,
        model_info: LanguageModelInfo,
        **kwargs: Any,
    ) -> dict[str, Any]:
        config = {
            "model_id": resolved_model_id,
            "region_name": self.region_name,
            "client": self._client_for(
                ModelPurpose(kwargs.get("model_purpose", ModelPurpose.QUERY))
            ),
            "callbacks": kwargs.get("callbacks"),
        }
        if (
            self.boto_session.profile_name
            and self.boto_session.profile_name != "default"
        ):
            config["credentials_profile_name"] = self.boto_session.profile_name
        # No stop sequence: both Converse and the InvokeModel Messages body are
        # turn-structured, so the legacy "\n\nHuman:" text-completion marker
        # only cut off answers whose text contains it (chat transcripts).
        if is_cross_region and model_info.supports_streaming is not None:
            config["disable_streaming"] = not model_info.supports_streaming
        if not is_cross_region:
            # top_k is a sampling parameter; Claude 4.7+ rejects it.
            config["model_kwargs"] = (
                {"top_k": kwargs.get("top_k", self.DEFAULT_TOP_K)}
                if model_info.supports_sampling_params
                else {}
            )
        return config

    def _apply_model_features(
        self,
        config: dict[str, Any],
        model_info: LanguageModelInfo,
        is_cross_region: bool,
        **kwargs: Any,
    ) -> None:
        enable_think = kwargs.get("enable_thinking", False)
        if self._should_enable_thinking(enable_think, model_info):
            think_config = self._build_thinking_config(model_info, **kwargs)
            if is_cross_region:
                config.setdefault("additional_model_request_fields", {}).update(
                    think_config
                )
            else:
                config.setdefault("model_kwargs", {}).update(think_config)

    @staticmethod
    def _apply_tracing(
        config: dict[str, Any], resolved_model_id: str, purpose: ModelPurpose
    ) -> None:
        """Attach the GenAI tracing handler when observability is enabled.

        Every model the factory builds gets it, so each LLM call is a span with
        its token usage. With tracing off nothing is attached (or imported).
        """
        if not observability.is_enabled():
            return
        from unified_kg_rag.adapters.observability.langchain_callback import (
            GenAITracingCallbackHandler,
        )

        # The InvokeModel path carries the request parameters in model_kwargs,
        # Converse at the top level (see _build_model_config).
        params = config.get("model_kwargs", config)
        config["callbacks"] = with_callback(
            config.get("callbacks"),
            GenAITracingCallbackHandler(
                resolved_model_id,
                purpose=purpose.value,
                max_tokens=params.get("max_tokens"),
                temperature=params.get("temperature"),
            ),
        )

    def _build_thinking_config(
        self, model_info: LanguageModelInfo, **kwargs: Any
    ) -> dict[str, Any]:
        """Assemble the provider-specific reasoning request fields for a model.

        - OpenAI GPT: ``{"reasoning": {"effort": ...}}`` in
          ``additionalModelRequestFields``. Bedrock forwards it to the model
          unchanged; the flat Chat Completions ``reasoning_effort`` is rejected
          there as an unknown parameter.
        - Anthropic adaptive (Claude 4.6+): ``{"type": "adaptive"}`` plus
          ``effort`` in its own ``output_config`` object — nesting it inside
          ``thinking`` raises a ``ValidationException``. Adaptive-only models
          (Claude 4.7+) reject the manual ``budget_tokens`` shape with a 400.
        - Older Anthropic: ``{"type": "enabled", "budget_tokens": N}``.
        """
        if model_info.provider == "openai":
            effort = self._resolve_effort(model_info, **kwargs)
            logger.debug("Applied OpenAI reasoning (reasoning.effort='%s')", effort)
            return {"reasoning": {"effort": effort}}
        if not model_info.uses_adaptive_thinking:
            budget = self._thinking_budget(model_info, **kwargs)
            logger.debug("Applied extended thinking (budget_tokens=%d)", budget)
            return {"thinking": {"type": "enabled", "budget_tokens": budget}}
        effort = self._resolve_effort(model_info, **kwargs)
        logger.debug("Applied adaptive thinking (effort='%s')", effort)
        return {
            "thinking": {"type": "adaptive"},
            "output_config": {"effort": effort},
        }

    def _thinking_tokens(self, model_info: LanguageModelInfo, **kwargs: Any) -> int:
        """The reasoning budget of a request, for sizing an output ceiling:
        the manual ``budget_tokens``, or the effort level's
        ``EFFORT_THINKING_TOKENS`` (adaptive thinking, OpenAI reasoning); 0
        when the request does not reason."""
        if not self._should_enable_thinking(
            kwargs.get("enable_thinking", False), model_info
        ):
            return 0
        if model_info.provider == "openai" or model_info.uses_adaptive_thinking:
            return EFFORT_THINKING_TOKENS[self._resolve_effort(model_info, **kwargs)]
        return self._thinking_budget(model_info, **kwargs)

    def _thinking_budget(self, model_info: LanguageModelInfo, **kwargs: Any) -> int:
        """The manual ``budget_tokens`` of an older Claude model, which
        takes no effort: ``thinking_budget_tokens`` when given, else the
        per-call ``effort``'s ``EFFORT_THINKING_TOKENS`` (a query's
        ``RAGInput.effort``), else ``DEFAULT_THINKING_BUDGET_TOKENS``."""
        if (budget := kwargs.get("thinking_budget_tokens")) is not None:
            return int(budget)
        if kwargs.get("effort"):
            return EFFORT_THINKING_TOKENS[self._resolve_effort(model_info, **kwargs)]
        return self.DEFAULT_THINKING_BUDGET_TOKENS

    def _resolve_effort(self, model_info: LanguageModelInfo, **kwargs: Any) -> str:
        """Pick the effort level and validate it.

        A per-call ``effort`` wins; otherwise the configured effort of the
        call's ``model_tier`` (set by ``get_model`` from the model id, default
        tier when absent). Fails fast with the documented levels rather than
        letting Bedrock answer with a 400 on the first request.
        """
        effort = kwargs.get("effort")
        source = "the per-call effort"
        if not effort:
            tier: ModelTier = (
                "fast" if kwargs.get("model_tier") == "fast" else "default"
            )
            purpose = ModelPurpose(kwargs.get("model_purpose", ModelPurpose.QUERY))
            effort = self.config.aws.bedrock.tier_effort(tier, purpose)
            source = f"aws.bedrock.{tier}_effort"
        if effort not in EFFORT_LEVELS:
            raise with_own_text(
                LanguageModelError(
                    f"Invalid effort level '{effort}' ({source}). "
                    f"Valid levels: {sorted(EFFORT_LEVELS)}"
                )
            )
        allowed = model_info.supported_efforts
        if allowed is not None and effort not in allowed:
            raise with_own_text(
                LanguageModelError(
                    f"Effort level '{effort}' ({source}) is not supported by this "
                    f"model. Supported levels: {sorted(allowed)}"
                )
            )
        return str(effort)

    @staticmethod
    def _validate_max_tokens(max_tokens: int, model_info: LanguageModelInfo) -> int:
        if max_tokens > model_info.max_output_tokens:
            logger.warning(
                "Requested max_tokens (%d) exceeds model's maximum (%d). Adjusting.",
                max_tokens,
                model_info.max_output_tokens,
            )
            return model_info.max_output_tokens
        return max_tokens

    @staticmethod
    def _should_enable_thinking(enable: bool, model_info: LanguageModelInfo) -> bool:
        if not model_info.supports_thinking:
            return False
        # Adaptive-only Claude models think by default (and Sonnet and Opus 5.5
        # and 5.6 reject {'type': 'disabled'} outright) and GPT models always
        # reason, so their requests carry the reasoning config regardless of
        # the caller's flag — that block is also what carries the configured
        # effort level, which would otherwise be silently dropped.
        return enable or model_info.always_reasons


class BedrockRerankWrapper(BaseBedrockWrapper, BedrockRerank):
    buffer_tokens: int = Field(default=64, ge=0)
    max_documents: int = Field(default=1000, ge=1)
    max_query_length: int | None = Field(default=None)
    max_query_tokens: int | None = Field(default=None)
    max_document_length: int | None = Field(default=None)
    max_document_tokens: int | None = Field(default=None)

    def compress_documents(
        self,
        documents: Sequence[Document],
        query: str,
        callbacks: list[BaseCallbackHandler] | BaseCallbackManager | None = None,
    ) -> list[Document]:
        if len(documents) > self.max_documents:
            logger.warning(
                "Document count (%s) exceeds limit (%s). Using first %s documents.",
                len(documents),
                self.max_documents,
                self.max_documents,
            )
            documents = documents[: self.max_documents]

        if self.top_n is not None and len(documents) < self.top_n:
            # Clamp on a copy: this model is shared by concurrent queries, so
            # mutating its top_n (even temporarily) would race.
            logger.info(
                "Adjusted top_n from %s to %s to match document count",
                self.top_n,
                len(documents),
            )
            clamped = self.model_copy(update={"top_n": len(documents)})
            return clamped.compress_documents(documents, query, callbacks=callbacks)

        truncated_query = self._truncate_text(
            query, self.max_query_length, self.max_query_tokens, "query"
        )

        for doc in documents:
            doc.page_content = self._truncate_text(
                doc.page_content,
                self.max_document_length,
                self.max_document_tokens,
                "document",
            )

        # Status and counts only (no query or document text): "ok", "empty"
        # (the caller then keeps the pre-rerank order) or "error".
        with observability.span(
            "kg_rag.rerank",
            {
                GEN_AI_PROVIDER_NAME: PROVIDER_AWS_BEDROCK,
                GEN_AI_REQUEST_MODEL: self.model_arn.rsplit("/", 1)[-1],
            },
            kind="client",
            documents_in=len(documents),
            top_n=self.top_n,
        ) as span:
            try:
                result = list(
                    super().compress_documents(
                        documents, truncated_query, callbacks=callbacks
                    )
                )
            except Exception as e:
                span.set_attribute("kg_rag.rerank.status", "error")
                raise RerankModelError.caused_by("Reranking failed", e) from e
            span.set_attributes(
                {
                    "kg_rag.rerank.status": "ok" if result else "empty",
                    "kg_rag.documents_out": len(result),
                }
            )
            return result


class BedrockRerankModelFactory(
    BaseBedrockModelFactory[str, RerankModelInfo, BedrockRerankWrapper]
):
    DEFAULT_TOP_K: ClassVar[int] = 100

    def _get_boto_service_name(self) -> str:
        return "bedrock-agent-runtime"

    def _usage_role(self, purpose: ModelPurpose) -> str:
        return "rerank"

    def get_model_info(self, model_id: str) -> RerankModelInfo | None:
        return get_rerank_model_info(model_id)

    def get_model(
        self, model_id: RerankModelId | str, **kwargs: Any
    ) -> BedrockRerankWrapper:
        if isinstance(model_id, str):
            try:
                model_id = RerankModelId(model_id)
            except ValueError as e:
                raise RerankModelError(
                    f"Unsupported rerank model ID: '{model_id}'"
                ) from e

        model_info = self.get_model_info(model_id)
        if not model_info:
            raise RerankModelError(f"Unsupported rerank model ID: '{model_id.value}'")

        top_k = kwargs.pop("top_k", self.DEFAULT_TOP_K)
        if top_k > model_info.max_documents:
            logger.warning(
                "Requested 'top_k' (%s) exceeds model's maximum (%s). Adjusting.",
                top_k,
                model_info.max_documents,
            )
            top_k = model_info.max_documents

        model_arn = (
            f"arn:aws:bedrock:{self.region_name}::foundation-model/{model_id.value}"
        )

        # Rerank models do not accept CountTokens' Converse input either, so
        # the counter gets no client and uses the script-aware estimate.
        token_counter = BedrockTokenCounter(model_id=model_id.value, client=None)
        model = BedrockRerankWrapper(
            model_arn=model_arn,
            top_n=top_k,
            max_query_length=model_info.max_query_length,
            max_query_tokens=model_info.max_query_tokens,
            max_document_length=model_info.max_document_length,
            max_document_tokens=model_info.max_document_tokens,
            region_name=self.region_name,
            credentials_profile_name=self.boto_session.profile_name,
            # Rerank runs at query time only.
            client=self._client_for(ModelPurpose.QUERY),
            # Accepted by BaseBedrockWrapper.__init__; pydantic's generated
            # __init__ signature hides it from mypy.
            token_counter=token_counter,  # type: ignore[call-arg]
            **kwargs,
        )
        logger.debug("Created rerank model: '%s'", model_id.value)
        return model


def _is_session_of_role(session_arn: str, role_arn: str) -> bool:
    """Whether ``session_arn`` (an STS ``assumed-role`` ARN,
    ``arn:<partition>:sts::<account>:assumed-role/<name>/<session>``) is a
    session of the IAM role ``role_arn``
    (``arn:<partition>:iam::<account>:role/<path/><name>``): the same
    partition, account and role name. A session ARN does not carry the
    role's path, so the name is the role ARN's last segment. The name alone
    matched a same-named role of another account, whose session then made
    the calls the configured role should have."""
    session = session_arn.split(":", 5)
    role = role_arn.split(":", 5)
    if len(session) != 6 or len(role) != 6:
        return False
    session_kind, _, session_rest = session[5].partition("/")
    role_kind, _, role_path = role[5].partition("/")
    if session_kind != "assumed-role" or role_kind != "role":
        return False
    return (
        session[1] == role[1]
        and session[4] == role[4]
        and session_rest.split("/", 1)[0] == role_path.rsplit("/", 1)[-1]
    )


def get_assumed_role_boto_session(
    boto_session: boto3.Session, assumed_role_arn: str | None = None
) -> boto3.Session:
    if assumed_role_arn is None:
        return boto_session

    try:
        credentials = boto_session.get_credentials()
        if credentials and hasattr(credentials, "method"):
            if credentials.method == "assume-role":
                sts_client = boto_session.client("sts")
                try:
                    caller_identity = sts_client.get_caller_identity()
                    current_arn = caller_identity.get("Arn", "")
                    if _is_session_of_role(current_arn, assumed_role_arn):
                        logger.debug(
                            "Already using assumed role '%s', skipping duplicate assume",
                            assumed_role_arn,
                        )
                        return boto_session
                except (BotoCoreError, ClientError) as e:
                    logger.debug("Could not verify current role identity: %s", e)
    except (BotoCoreError, ClientError) as e:
        logger.debug("Could not check assumed role status: %s", e)

    logger.info(
        "Using aws-assume-role-lib to assume role: '%s' with session name: '%s'",
        assumed_role_arn,
        DEFAULT_ROLE_SESSION_NAME,
    )
    return assume_role(
        boto_session,
        assumed_role_arn,
        RoleSessionName=DEFAULT_ROLE_SESSION_NAME,
        DurationSeconds=3600,
    )


def bedrock_token_counter_factory(
    config: Config, boto_session: Callable[[], boto3.Session]
) -> Callable[..., BedrockTokenCounter]:
    """The Bedrock token-counter factory of one provider bundle.

    Its counters share one ``bedrock-runtime`` client, created on the first
    counter that may call the API (``boto_session`` is read then), and scale
    their local estimate by the model's ``token_estimate_multiplier``.
    """
    lock = threading.Lock()
    client: Any = None

    def runtime_client() -> Any:
        nonlocal client
        with lock:
            if client is None:
                session = get_assumed_role_boto_session(
                    boto_session(),
                    assumed_role_arn=config.aws.bedrock.assumed_role_arn,
                )
                search = config.search
                client = session.client(
                    "bedrock-runtime",
                    region_name=config.aws.bedrock_region,
                    # The query model client's timeouts and attempts
                    # (search.model_timeout_seconds, model_max_attempts): a
                    # count sits on a query's critical path, and botocore's
                    # 60 s x 4 requests held a query on a stalled one. A
                    # failed count degrades to the local estimate, so the
                    # ingestion counters lose nothing by them. Sized like the
                    # model clients: every query's count_tokens_many sends
                    # several counts at once.
                    config=BotoConfig(
                        connect_timeout=BaseBedrockModelFactory.BOTO_CONNECT_TIMEOUT,
                        read_timeout=search.model_timeout_seconds,
                        retries={
                            "total_max_attempts": search.model_max_attempts,
                            "mode": BaseBedrockModelFactory.BOTO_RETRY_MODE,
                        },
                        max_pool_connections=(
                            BaseBedrockModelFactory.max_pool_connections(config)
                        ),
                    ),
                )
                # A query can leave a count running in a worker thread: like
                # the model clients, this client sends no request once the
                # query stopped (its reader's stop, its deadline).
                stop_at_query_stop(client, "bedrock-runtime")
            return client

    def build(
        model_id: str, *, cache_maxsize: int = 1024, api_supported: bool = True
    ) -> BedrockTokenCounter:
        info = get_language_model_info(model_id, config.aws.bedrock.model_overrides)
        return BedrockTokenCounter(
            model_id=model_id,
            client=runtime_client() if api_supported else None,
            cache_maxsize=cache_maxsize,
            api_supported=api_supported,
            estimate_multiplier=info.token_estimate_multiplier,
            tokenizer=info.tokenizer,
        )

    return build
