# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""The Neptune error predicates the read path decides by (AWS-free).

``NeptuneRetriever`` retries a read only on ``is_transient_neptune_error``,
never on an evaluation timeout (``is_evaluation_timeout``, which also names
a structured query's ``timed_out``), and replaces a connection that
``is_connection_lost``; the indexer splits a request that
``is_request_too_large``. Each case is a constructed exception of the kind
gremlinpython and aiohttp raise, alone and as the cause of another error
(``causes``). av1 L11-1: inverting these branches passed every Neptune and
Gremlin test.
"""

from __future__ import annotations

from typing import Any
from unittest.mock import MagicMock

import aiohttp
import pytest
from gremlin_python.driver.protocol import GremlinServerError

from unified_kg_rag.adapters.aws.neptune import (
    _CLOSED_CONNECTION_MESSAGES,
    is_connection_lost,
    is_evaluation_timeout,
    is_permanent_neptune_error,
    is_request_too_large,
    is_transient_neptune_error,
)

pytestmark = pytest.mark.unit


def _gremlin(
    code: int, message: str = "", attributes: dict[str, Any] | None = None
) -> GremlinServerError:
    return GremlinServerError(
        {"code": code, "message": message, "attributes": attributes or {}}
    )


def _http(status: int) -> aiohttp.ClientResponseError:
    """The websocket handshake's HTTP answer, as aiohttp raises it."""
    return aiohttp.ClientResponseError(MagicMock(), (), status=status)


def _id(value: Any) -> str:
    """A test id the same in every xdist worker (an aiohttp error's repr
    names its mock request's address)."""
    if isinstance(value, GremlinServerError):
        return f"gremlin-{value.status_code}-{value.status_message[:40]}"
    if isinstance(value, aiohttp.ClientResponseError):
        return f"http-{value.status}"
    if isinstance(value, BaseException):
        return f"{type(value).__name__}-{value}"
    return str(value)


def _caused(exc: BaseException) -> RuntimeError:
    """``exc`` as the cause of another error (a wrapper's)."""
    try:
        raise RuntimeError("wrapped") from exc
    except RuntimeError as wrapper:
        return wrapper


_NEPTUNE_BODY = '{{"code":"{code}","requestId":"r","detailedMessage":"x"}}'

TRANSIENT = [
    _gremlin(429),
    _gremlin(596),
    _gremlin(500, _NEPTUNE_BODY.format(code="ThrottlingException")),
    _gremlin(500, _NEPTUNE_BODY.format(code="ConcurrentModificationException")),
    _gremlin(500, _NEPTUNE_BODY.format(code="MemoryLimitExceededException")),
    _gremlin(500, _NEPTUNE_BODY.format(code="TooManyRequestsException")),
    _http(429),
    _http(500),
    _http(503),
]
NOT_TRANSIENT = [
    # A traversal error, an error naming no code, the time limit.
    _gremlin(597, "The provided traverser does not map to a value"),
    _gremlin(500),
    _gremlin(598, _NEPTUNE_BODY.format(code="TimeLimitExceededException")),
    _gremlin(500, _NEPTUNE_BODY.format(code="MalformedQueryException")),
    _http(404),
    _http(403),
    # A lost connection or a timeout makes the store unusable instead.
    TimeoutError("timed out"),
    ConnectionError("reset"),
    ValueError("bad argument"),
]


@pytest.mark.parametrize("exc", TRANSIENT, ids=_id)
def test_a_read_retries_what_another_try_may_pass(exc: BaseException) -> None:
    assert is_transient_neptune_error(exc)
    assert is_transient_neptune_error(_caused(exc))


@pytest.mark.parametrize("exc", NOT_TRANSIENT, ids=_id)
def test_a_read_does_not_retry_what_fails_the_same_way(exc: BaseException) -> None:
    assert not is_transient_neptune_error(exc)
    assert not is_transient_neptune_error(_caused(exc))


@pytest.mark.parametrize(
    "exc",
    [
        _gremlin(598),
        _gremlin(598, "evaluation exceeded the configured timeout"),
        # Neptune names the code with another status.
        _gremlin(500, _NEPTUNE_BODY.format(code="TimeLimitExceededException")),
    ],
    ids=_id,
)
def test_the_server_s_time_limit_is_an_evaluation_timeout(exc: BaseException) -> None:
    assert is_evaluation_timeout(exc)
    assert is_evaluation_timeout(_caused(exc))


@pytest.mark.parametrize(
    "exc",
    [
        _gremlin(500),
        _gremlin(597),
        _gremlin(596, _NEPTUNE_BODY.format(code="ThrottlingException")),
        TimeoutError("the client's own timeout"),
        _http(504),
    ],
    ids=_id,
)
def test_other_errors_are_no_evaluation_timeout(exc: BaseException) -> None:
    assert not is_evaluation_timeout(exc)
    assert not is_evaluation_timeout(_caused(exc))


@pytest.mark.parametrize(
    "exc",
    [
        _gremlin(500, _NEPTUNE_BODY.format(code="QueryTooLargeException")),
        _gremlin(500, "", {"stackTrace": "java.lang.StackOverflowError\n\tat ..."}),
        _gremlin(500, "", {"exceptions": ["java.lang.StackOverflowError"]}),
        _gremlin(500, "", {"exceptions": ("java.lang.StackOverflowError",)}),
    ],
    ids=_id,
)
def test_a_request_too_large_is_told_by_its_code_or_stack_overflow(
    exc: BaseException,
) -> None:
    assert is_request_too_large(exc)
    assert is_permanent_neptune_error(exc)


@pytest.mark.parametrize(
    "exc",
    [
        _gremlin(500),
        _gremlin(500, "", {"exceptions": ["java.lang.IllegalStateException"]}),
        _gremlin(500, "", {"exceptions": "java.lang.StackOverflowError"}),
        ValueError("QueryTooLargeException"),
    ],
    ids=_id,
)
def test_other_errors_are_not_too_large(exc: BaseException) -> None:
    assert not is_request_too_large(exc)


@pytest.mark.parametrize("message", _CLOSED_CONNECTION_MESSAGES)
def test_each_closed_connection_message_is_a_lost_connection(message: str) -> None:
    assert is_connection_lost(RuntimeError(message))
    assert is_connection_lost(_caused(RuntimeError(message)))


@pytest.mark.parametrize(
    ("exc", "lost"),
    [
        (ConnectionResetError("reset"), True),
        (aiohttp.ClientConnectionError("refused"), True),
        # A server too slow to answer may answer the next request.
        (aiohttp.ServerTimeoutError("slow"), False),
        (TimeoutError("timed out"), False),
        (RuntimeError("Connection was closed"), False),
        (_gremlin(500), False),
    ],
    ids=_id,
)
def test_a_lost_connection_is_told_from_a_timeout(
    exc: BaseException, lost: bool
) -> None:
    assert is_connection_lost(exc) is lost
    assert is_connection_lost(_caused(exc)) is lost


@pytest.mark.parametrize(
    ("exc", "permanent"),
    [
        (_gremlin(500, _NEPTUNE_BODY.format(code="MalformedQueryException")), True),
        (_gremlin(500, _NEPTUNE_BODY.format(code="AccessDeniedException")), True),
        (_gremlin(500, _NEPTUNE_BODY.format(code="ThrottlingException")), False),
        (_gremlin(500), False),
        (ValueError("bad"), True),
        (TypeError("bad"), True),
        (ConnectionError("reset"), False),
    ],
    ids=_id,
)
def test_a_write_gives_up_only_on_a_permanent_error(
    exc: BaseException, permanent: bool
) -> None:
    assert is_permanent_neptune_error(exc) is permanent
