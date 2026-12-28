# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""A model server that cannot be reached: told apart, named and found early.

A model client that cannot connect raises its transport's error (httpx's
``ConnectError``, the OpenAI client's ``APIConnectionError``, the Ollama
client's ``ConnectionError``, botocore's ``EndpointConnectionError``). Read
as any other failure it was retried for minutes and reported as "produced 0
outputs" or a traceback. :func:`model_unreachable_error` turns it into a
:class:`ModelUnreachableError` naming the provider kind and ``base_url`` of
the configured model servers (a bedrock one by its region's endpoint), with
how to start one (``ollama serve``, the models to pull) or reach it: at
ingestion's embedding probe, before any extraction, and for a query.

A server that answers but refuses the model or the credentials every call
sends (no valid AWS credentials, a model id it does not know, a model not
pulled) is named the same way, as the configuration error it is: the model
factory's ``configuration_error(exc, model_id)`` hook tells it
(:func:`model_configuration_error`).
"""

from __future__ import annotations

import socket
from urllib.parse import urlsplit

from unified_kg_rag.adapters.llm.retry import TransientErrorPredicate, looks_transient
from unified_kg_rag.domain.models import Config, ModelRole, model_id_value
from unified_kg_rag.domain.models.provider_config import BEDROCK, OLLAMA
from unified_kg_rag.shared.exceptions import (
    AWSServiceError,
    ConfigurationError,
    GraphRAGException,
    LanguageModelError,
    ModelCapacityError,
    ModelUnreachableError,
    QueryTimeoutError,
    causes,
    class_names,
)
from unified_kg_rag.shared.utils import safe_url
from unified_kg_rag.shared.utils.common import (
    error_code,
    error_name,
    http_status,
    reported_status,
)

# Errors of a connection that was never made, by class name so this module
# imports no client: httpx's ConnectError and ConnectTimeout, the OpenAI
# client's APIConnectionError (not its APITimeoutError subclass: a server
# that accepted the request and did not answer is reachable, unless the
# timeout it was raised from is httpx's ConnectTimeout), urllib3's
# NewConnectionError and botocore's EndpointConnectionError. A bare
# ConnectionError is not one of them: the Ollama client's "Failed to
# connect" is raised during httpx's ConnectError (its context, which
# :func:`causes` reaches), while langchain-aws raises one for a stream that
# ended without its last event, from a server that was reached.
_CONNECT_ERROR_NAMES = frozenset(
    {
        "ConnectError",
        "ConnectTimeout",
        "APIConnectionError",
        "NewConnectionError",
        "EndpointConnectionError",
    }
)
_REACHED_NAMES = frozenset({"APITimeoutError"})
# A request whose server sent nothing in time, by class name: httpx's
# ReadTimeout, the OpenAI client's APITimeoutError, botocore's and urllib3's
# ReadTimeoutError (a Bedrock call's, or its stream's).
_READ_TIMEOUT_NAMES = frozenset({"ReadTimeout", "ReadTimeoutError", "APITimeoutError"})
# A request that waited past its timeout for a free connection of its
# client's pool (httpx's PoolTimeout, as is or inside APITimeoutError): it
# was never sent.
_POOL_TIMEOUT_NAME = "PoolTimeout"
# botocore's error of a service that answered (a Bedrock ClientError, an
# event stream's EventStreamError): raised as botocore raised it.
_SERVICE_ERROR_NAME = "ClientError"
# Ollama's default endpoint, which its client uses without a base_url.
_OLLAMA_DEFAULT = "http://localhost:11434"


def is_unreachable_error(exc: BaseException) -> bool:
    """Whether ``exc`` (or an error it was raised from, as an
    ``EmbeddingModelError`` wraps the client's) is a connection to a model
    server that could not be made: refused, no route, a name that does not
    resolve, no connection in time. Never a store's (``AWSServiceError``:
    ``StoreConnectionError``, which the store clients raise for theirs), nor
    a query limit's that passed meanwhile (``QueryTimeoutError``: a first
    chunk's window is the client's connect timeout too)."""
    chain = list(causes(exc))
    for at, error in enumerate(chain):
        if isinstance(error, ModelUnreachableError):
            return True
        if isinstance(error, AWSServiceError | QueryTimeoutError):
            return False
        names = class_names(error)
        if names & _REACHED_NAMES:
            # The OpenAI client raises one timeout class for both: its
            # connect timeout is a server that could not be reached.
            return any(
                "ConnectTimeout" in class_names(cause) for cause in chain[at + 1 :]
            )
        if names & _CONNECT_ERROR_NAMES or isinstance(
            error, ConnectionRefusedError | socket.gaierror
        ):
            return True
    return False


def bedrock_runtime_url(region: str) -> str:
    """The Bedrock runtime endpoint of ``region``: what a bedrock model
    server is reached at (its ``base_url`` is ignored)."""
    return f"https://bedrock-runtime.{region}.amazonaws.com"


def _servers(config: Config) -> list[tuple[str, str, str | None]]:
    """``(settings, kind, url)`` of the language and embedding model
    servers, one entry for the two when they are the same: a bedrock one
    at its region's runtime endpoint (a ``base_url`` left by the local
    preset is not where it is reached)."""
    found: dict[tuple[str, str | None], list[str]] = {}
    for setting, provider in (
        ("providers.llm", config.providers.llm),
        ("providers.embedding", config.providers.embedding),
    ):
        if provider.kind == BEDROCK:
            url: str | None = bedrock_runtime_url(config.aws.bedrock_region)
        else:
            url = provider.base_url or (
                _OLLAMA_DEFAULT if provider.kind == OLLAMA else None
            )
        found.setdefault((provider.kind, url), []).append(setting)
    return [(" and ".join(names), kind, url) for (kind, url), names in found.items()]


def _failed_endpoint(exc: BaseException) -> tuple[str, int | None] | None:
    """The host and port the failed connection of ``exc`` was made to, when
    its transport says (httpx's and the OpenAI client's request, botocore's
    ``endpoint_url``); ``None`` when none does (the Ollama client's own)."""
    for error in causes(exc):
        url: object = None
        try:
            url = getattr(getattr(error, "request", None), "url", None)
        except RuntimeError:  # httpx: a request error raised without one
            url = None
        url = url or (getattr(error, "kwargs", None) or {}).get("endpoint_url")
        if url:
            return _endpoint(str(url))
    return None


def _url_of(endpoint: tuple[str, int | None]) -> str:
    host, port = endpoint
    return f"https://{host}" if port in (None, 443) else f"https://{host}:{port}"


def _endpoint(url: str) -> tuple[str, int | None]:
    parts = urlsplit(url)
    default = {"http": 80, "https": 443}.get(parts.scheme)
    return (parts.hostname or "").lower(), parts.port or default


def _hint(config: Config, servers: list[tuple[str, str, str | None]]) -> str:
    if any(kind == OLLAMA for _, kind, _ in servers):
        # The models of the servers named: every role's but the evaluation
        # judge's for the language model server, the embedder for its own.
        settings = " and ".join(
            setting for setting, kind, _ in servers if kind == OLLAMA
        )
        roles = (
            [r for r in ModelRole if r is not ModelRole.EVALUATION]
            if "providers.llm" in settings
            else []
        )
        embedding = (
            [model_id_value(config.embedding_model_id)]
            if "providers.embedding" in settings
            else []
        )
        models = ", ".join(
            dict.fromkeys([*(config.model_id(r) for r in roles), *embedding])
        )
        return (
            "Start it (ollama serve) and pull the models "
            f"(ollama pull, for each of: {models}), or set its base_url."
        )
    if all(kind == BEDROCK for _, kind, _ in servers):
        return (
            "Check aws.bedrock.region_name (a region Bedrock is offered in) and the "
            "network path to Bedrock (a VPC endpoint, a proxy)."
        )
    return "Start the server, or set its base_url."


def model_unreachable_error(
    exc: BaseException, config: Config
) -> ModelUnreachableError:
    """``exc``, a model server that could not be reached
    (:func:`is_unreachable_error`), as a :class:`ModelUnreachableError` that
    names the configured server it failed to reach (every one when its
    transport does not say which) and how to start it."""
    if isinstance(exc, ModelUnreachableError):
        return exc
    servers = _servers(config)
    if (failed := _failed_endpoint(exc)) is not None:
        servers = (
            [
                server
                for server in servers
                if server[2] is not None and _endpoint(server[2]) == failed
            ]
            or [
                # Another Bedrock endpoint (the control plane resolving a
                # profile, an AWS_ENDPOINT_URL override): the one that failed.
                (setting, kind, _url_of(failed))
                for setting, kind, _ in servers
                if kind == BEDROCK
            ]
            or servers
        )
    # A base_url may carry a key in its userinfo or query: never named.
    named = ", ".join(
        f"{setting} ({kind}{f' at {safe_url(url)}' if url else ''})"
        for setting, kind, url in servers
    )
    return ModelUnreachableError(
        f"A model server could not be reached ({type(exc).__name__}): {named}. "
        f"{_hint(config, servers)}"
    )


# What a provider answers when it is out of capacity, after the client's
# retries: the statuses (429 throttled, 503 unavailable, 529 Anthropic's
# overloaded) and Bedrock's error codes (a stream's in its lower-case form).
_CAPACITY_STATUSES = frozenset({429, 503, 529})
_CAPACITY_CODES = frozenset(
    {
        "ThrottlingException",
        "throttlingException",
        "ServiceQuotaExceededException",
        "serviceQuotaExceededException",
        "ServiceUnavailableException",
        "serviceUnavailableException",
        "ModelNotReadyException",
    }
)


def named_model_error(
    exc: BaseException,
    config: Config,
    *,
    is_transient: TransientErrorPredicate = looks_transient,
) -> BaseException:
    """``exc`` as the package names a failed model call: a model server that
    cannot be reached as the :class:`ModelUnreachableError` naming it
    (:func:`model_unreachable_error`), a model client's own error that
    reached the caller after its retries (one with an HTTP status, a
    transport error: Ollama's ``ResponseError``, httpx's
    ``RemoteProtocolError`` or ``ReadTimeout``, or one the model factory
    retries as transient, ``is_transient``, but for botocore's
    ``ClientError`` of a service that answered: urllib3's ``ProtocolError``
    or botocore's ``ChecksumMismatch`` of a Bedrock stream) as a
    :class:`LanguageModelError`; any other (the package's own, a store's,
    botocore's ``ClientError``) as is. A timeout's names the setting that bounds it, as the package's
    own text: a surface then says the model timed out (or that its call
    waited for a free connection), not that the call failed unexpectedly."""
    if is_unreachable_error(exc):
        return model_unreachable_error(exc, config)
    if isinstance(exc, GraphRAGException):
        return exc
    pool = any(_POOL_TIMEOUT_NAME in class_names(cause) for cause in causes(exc))
    if pool or class_names(exc) & _READ_TIMEOUT_NAMES:
        timeout = (
            f"(search.model_timeout_seconds, "
            f"{config.search.model_timeout_seconds:g} s; a local server's "
            f"providers.llm.timeout_seconds when lower)"
        )
        timed_out = LanguageModelError(
            f"A language model call timed out ({type(exc).__name__}): "
            + (
                "it waited for a free connection of its client's pool past "
                f"its timeout {timeout}, so its request was never sent: more "
                "calls were in flight than the pool holds."
                if pool
                else "the model server sent nothing within a query's read "
                f"timeout {timeout}."
            )
        )
        timed_out.own_text = True
        timed_out.__cause__ = exc
        return timed_out
    if reported_status(exc) in _CAPACITY_STATUSES or error_code(exc) in _CAPACITY_CODES:
        capacity = ModelCapacityError(
            "A language model call was refused for capacity after its retries "
            f"({error_name(exc)}): the provider throttled it, its quota is "
            "spent or the model was unavailable. Retry later, lower "
            "processing.max_concurrency / search.max_concurrency, or raise "
            "the model's quota."
        )
        capacity.__cause__ = exc
        return capacity
    if (
        http_status(exc) is not None
        or looks_transient(exc)
        or (is_transient(exc) and _SERVICE_ERROR_NAME not in class_names(exc))
    ):
        named = LanguageModelError(
            f"A language model call failed ({type(exc).__name__}): {exc}"
        )
        # Raised from the client's error: ``error_name`` names its status.
        named.__cause__ = exc
        return named
    return exc


def model_configuration_error(
    factory: object, exc: BaseException, model_id: str | None
) -> ConfigurationError | None:
    """``exc``, or an error it was raised from, as the configuration error
    the model ``factory`` names it (its optional ``configuration_error(exc,
    model_id)`` hook: no valid credentials, a model the provider refuses or
    does not hold), naming ``model_id``; else ``None`` (a factory without the
    hook names none)."""
    hook = getattr(factory, "configuration_error", None)
    if hook is None:
        return None
    for cause in causes(exc):
        if isinstance(cause, ConfigurationError):
            return None
        named: ConfigurationError | None = hook(cause, model_id)
        if named is not None:
            return named
    return None
