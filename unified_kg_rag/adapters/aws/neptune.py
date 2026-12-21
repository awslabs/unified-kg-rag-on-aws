# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
import copy
import logging
import threading
from collections.abc import Callable
from concurrent.futures import Future
from functools import cached_property
from typing import TYPE_CHECKING, Any

import aiohttp
from gremlin_python.driver.aiohttp.transport import AiohttpTransport
from gremlin_python.driver.driver_remote_connection import DriverRemoteConnection
from gremlin_python.driver.protocol import GremlinServerError
from gremlin_python.process.anonymous_traversal import traversal
from gremlin_python.process.graph_traversal import GraphTraversalSource, __
from gremlin_python.process.traversal import Traversal

from unified_kg_rag.domain.models import Config
from unified_kg_rag.shared import (
    AWSServiceError,
    GraphRAGException,
    StoreConnectionError,
    get_logger,
)
from unified_kg_rag.shared.exceptions import (
    StoreAccessDeniedError,
    StoreConfigurationError,
    StoreTimeoutError,
    causes,
)
from unified_kg_rag.shared.logging import log_error

if TYPE_CHECKING:
    import boto3

logger = get_logger(__name__)

# Neptune engine error codes for requests that fail the same way on every try
# (Neptune user guide, "Graph Engine Error Messages and Codes"). Retrying
# them only multiplies the failure, so they fail fast; any other error keeps
# being retried. A connection the server closed is replaced first
# (``run_traversal``), so the retry reaches the server again.
PERMANENT_NEPTUNE_ERROR_CODES: frozenset[str] = frozenset(
    {
        "AccessDeniedException",
        "BadRequestException",
        "InvalidNumericDataException",
        "InvalidParameterException",
        "MalformedQueryException",
        "MethodNotAllowedException",
        "MissingParameterException",
        # The same request is as large on a retry; a smaller one is needed.
        "QueryTooLargeException",
        "ReadOnlyViolationException",
        "UnsupportedOperationException",
    }
)


def is_permanent_neptune_error(exc: BaseException) -> bool:
    """Return True if a Gremlin request failed in a way a retry cannot fix.

    Neptune reports engine errors as a ``GremlinServerError`` whose status
    message carries the JSON error body, ``"code"`` included; the code names
    are distinct identifiers, so matching them in the message is matching the
    code. Client-side argument errors (``ValueError``/``TypeError``) are
    permanent too, as is a ``ConfigurationError`` (a denied connection).
    """
    if isinstance(exc, GremlinServerError):
        message = str(exc.status_message)
        return is_request_too_large(exc) or any(
            code in message for code in PERMANENT_NEPTUNE_ERROR_CODES
        )
    return isinstance(exc, ValueError | TypeError)


# What a Gremlin Server answers a traversal too long for its stack: status
# 500 with no message, the Java error opening the stack trace attribute.
_STACK_OVERFLOW = "java.lang.StackOverflowError"


def is_request_too_large(exc: BaseException) -> bool:
    """Whether a Gremlin request failed for its size, so that the same
    request fails on every try and a smaller one may pass: Neptune's
    ``QueryTooLargeException``, or a Gremlin Server's stack overflow (a
    traversal of some thousands of chained steps overflows a 1 MiB thread
    stack, the JVM's default; ``indexing.neptune.batch_max_steps``)."""
    if not isinstance(exc, GremlinServerError):
        return False
    if "QueryTooLargeException" in str(exc.status_message):
        return True
    attributes = getattr(exc, "status_attributes", None) or {}
    exceptions = attributes.get("exceptions") or ()
    return str(attributes.get("stackTrace") or "").startswith(_STACK_OVERFLOW) or (
        isinstance(exceptions, list | tuple) and _STACK_OVERFLOW in exceptions
    )


# Neptune engine error codes a later try of the same read may pass (the
# same guide's "Ok to Retry? Yes" codes a read can meet): the store was busy,
# not the request wrong. The guide's other "Yes" codes are a write's
# (ConstraintViolationException), a client's (CancelledByUserException) or a
# query's own fail() step (FailureByQueryException); its "Maybe",
# TimeLimitExceededException, stops a traversal that takes as long again
# (``is_evaluation_timeout``). InternalFailureException is "No".
TRANSIENT_NEPTUNE_ERROR_CODES: frozenset[str] = frozenset(
    {
        "ConcurrentModificationException",
        "MemoryLimitExceededException",
        "QueryLimitExceededException",
        "ThrottlingException",
        # HTTP 429; on the websocket it may come with another status.
        "TooManyRequestsException",
    }
)
# Gremlin Server's (and so a local backend's) statuses for the same: 429
# TOO_MANY_REQUESTS and 596 SERVER_ERROR_TEMPORARY.
_TRANSIENT_GREMLIN_STATUSES = frozenset({429, 596})


def is_transient_neptune_error(exc: BaseException) -> bool:
    """Whether a failed Gremlin request may pass on another try: an approved
    list, as OpenSearch query reads retry only theirs (``_aws.py``
    ``query_store``). A Neptune code of ``TRANSIENT_NEPTUNE_ERROR_CODES``, a
    Gremlin Server status of ``_TRANSIENT_GREMLIN_STATUSES``, or an HTTP 429
    or 5xx answer to the websocket handshake. Anything else (a traversal
    error such as Gremlin Server's 597 "does not map to a value", an
    unknown processor, an error naming no code) fails the same way on every
    try. A lost connection or a timeout is not one either: it makes the store
    unusable (``is_connection_lost``, ``is_timeout``).

    The query path's rule (``NeptuneRetriever``). The indexer's writes keep
    the wider one, every error but ``PERMANENT_NEPTUNE_ERROR_CODES``
    (``is_permanent_neptune_error``), on purpose: a write that gives up
    loses its items until the next run re-extracts or re-writes them, and it
    must outlast a failover (a lost connection, an unclassified 5xx),
    whereas a read that gives up only answers one query without those rows,
    within a query deadline that a deterministic error's retries would
    spend."""
    for current in causes(exc):
        if isinstance(current, GremlinServerError):
            message = str(current.status_message)
            return getattr(
                current, "status_code", None
            ) in _TRANSIENT_GREMLIN_STATUSES or any(
                code in message for code in TRANSIENT_NEPTUNE_ERROR_CODES
            )
        if isinstance(current, aiohttp.ClientResponseError):
            return current.status == 429 or current.status >= 500
    return False


# What gremlinpython raises on a websocket that is gone (the server closed it,
# or restarted, or failed over): the pooled connection is never reopened.
# "Client is closed": a request on a connection ``reset`` already closed.
_CLOSED_CONNECTION_MESSAGES = (
    "Connection was already closed.",
    "Connection was closed by server.",
    "Client is closed",
)


def is_connection_lost(exc: BaseException) -> bool:
    """Whether ``exc`` (or a cause) means the Gremlin connection is unusable.

    The websocket could not be opened (refused, DNS, TLS: aiohttp's
    ``ClientConnectorError``), was reset, or was closed by the server. Every
    later request on that connection fails the same way until it is replaced.
    A timeout is not one (see ``is_timeout``).
    """
    if is_timeout(exc):
        # aiohttp's ServerTimeoutError is a ClientConnectionError too, but a
        # server too slow to answer may answer the next request.
        return False
    for current in causes(exc):
        if isinstance(current, ConnectionError | aiohttp.ClientConnectionError):
            return True
        if isinstance(current, Exception) and str(current) in (
            _CLOSED_CONNECTION_MESSAGES
        ):
            return True
    return False


# What TinkerGraph answers when its vertex id manager (Long by default)
# cannot convert a custom string vertex id: every lookup and write by one.
_ID_MANAGER_REFUSAL = "Expected an id that is convertible to"

# The setting a query's Neptune requests are bounded by.
QUERY_TIMEOUT_SETTING = "search.store_timeout_seconds"


def is_timeout(exc: BaseException) -> bool:
    """Whether ``exc`` (or a cause) is a request that got no answer in time."""
    return any(isinstance(current, TimeoutError) for current in causes(exc))


# The status Gremlin Server answers a traversal that ran past its
# evaluationTimeout with, and the code Neptune names in its message.
_EVALUATION_TIMEOUT_STATUS = 598
_EVALUATION_TIMEOUT_CODES = ("TimeLimitExceededException",)


def is_evaluation_timeout(exc: BaseException) -> bool:
    """Whether ``exc`` (or a cause) is the server stopping a traversal at
    its time limit (``evaluationTimeout`` or ``neptune_query_timeout``): the
    server answered, so the connection is fine."""
    for current in causes(exc):
        if isinstance(current, GremlinServerError) and (
            getattr(current, "status_code", None) == _EVALUATION_TIMEOUT_STATUS
            or any(
                code in str(current.status_message)
                for code in _EVALUATION_TIMEOUT_CODES
            )
        ):
            return True
    return False


def neptune_request_error(
    exc: Exception,
    timeout_seconds: float | None,
    url: str | None = None,
    timeout_setting: str | None = QUERY_TIMEOUT_SETTING,
) -> Exception:
    """The error a failed Gremlin request raises: typed when Neptune is unusable.

    A lost or unopenable connection becomes a ``StoreConnectionError``, a
    request without an answer within ``timeout_seconds`` a
    ``StoreTimeoutError`` and an IAM denial a ``StoreAccessDeniedError``; this
    package's own errors and any other failure (a query Neptune failed) are
    returned unchanged. ``timeout_setting`` names the setting the timeout
    comes from, for the message.
    """
    if isinstance(exc, GraphRAGException):
        return exc
    if isinstance(exc, GremlinServerError) and "AccessDeniedException" in str(
        exc.status_message
    ):
        return StoreAccessDeniedError(
            f"Neptune denied the request: {exc}. Check that the caller's IAM "
            "policy allows the neptune-db actions the query needs (such as "
            "neptune-db:ReadDataViaQuery)."
        )
    if isinstance(exc, GremlinServerError) and _ID_MANAGER_REFUSAL in str(
        exc.status_message
    ):
        return StoreConfigurationError(
            "The graph store refused a string vertex id "
            "(indexing.neptune.vertex_ids: custom): a Gremlin Server's "
            "TinkerGraph takes them only with "
            "gremlin.tinkergraph.vertexIdManager=ANY, which "
            "docker/compose.local.yaml sets. Set it, or vertex_ids: property. "
            f"Server error: {str(exc.status_message).splitlines()[0]}"
        )
    if is_timeout(exc):
        within = f" within {timeout_seconds} s" if timeout_seconds else ""
        setting = f" ({timeout_setting})" if timeout_setting else ""
        return StoreTimeoutError(f"Neptune did not answer{within}{setting}")
    if is_connection_lost(exc):
        at = f" at '{url}'" if url else ""
        return StoreConnectionError(
            f"Neptune is not reachable{at} (Gremlin connection failed or lost): {exc}"
        )
    return exc


def run_traversal(
    client: "NeptuneClient",
    build: Callable[[GraphTraversalSource], Traversal],
    *,
    results: bool = False,
) -> list[Any]:
    """Run the traversal ``build`` makes from ``client.g``; with ``results``, return them.

    The traversal is built per call, from the current source, so a caller that
    retries reaches the server over a new connection: when Neptune is
    unusable (a connection the server closed on a restart or failover, or a
    request without an answer) the connection is dropped (``reset``) and the
    error raised as a ``StoreConnectionError``. gremlinpython never reopens a
    pooled websocket the server closed, so reusing it failed every retry.
    Without ``results`` the traversal is sent with ``count()`` as its last
    step (one number comes back, and the code ignores it) and ``[]`` is
    returned.
    """
    g = client.g
    try:
        traversal = build(g)
        if results:
            return list(traversal.toList())
        # count(), not iterate(): iterate() ends the request in none() on
        # gremlinpython 3.7 and in discard() on 3.8. Neptune engine 1.5
        # refuses none(), and engine 1.4 refuses discard(). The server runs
        # the write for every traverser before count() returns one number,
        # which the code does not read. The line calls the step method and
        # not traversal.bytecode.add_step(): the source has a bytecode but no
        # count(), so if build returns the source itself, the call raises
        # and adds no step to the shared source.
        traversal.count().toList()
        return []
    except Exception as e:
        error = neptune_request_error(
            e, client.timeout_seconds, timeout_setting=client.timeout_setting
        )
        if isinstance(error, StoreConnectionError):
            client.reset(g)
        if error is e:
            raise
        raise error from e


class _NeptuneTransport(AiohttpTransport):
    """gremlinpython's websocket transport, bounded in time and signed per socket.

    gremlinpython opens each pooled websocket on its first request, in an
    aiohttp session with its 5-minute default timeout and with the headers of
    the moment the ``DriverRemoteConnection`` was built. A SigV4 signature is
    valid for five minutes, so a pooled socket first used later was refused;
    here every handshake is signed anew (``sign``). ``timeout`` bounds the
    handshake and each read and write (``None``: unbounded, gremlinpython's
    default), so an unresponsive server fails the request instead of blocking
    its thread forever.
    """

    def __init__(
        self,
        timeout: float | None,
        sign: Callable[[str], dict[str, str]] | None,
        **kwargs: Any,
    ) -> None:
        super().__init__(read_timeout=timeout, write_timeout=timeout, **kwargs)
        self._timeout = timeout
        self._sign = sign

    def connect(self, url: str, headers: dict[str, str] | None = None) -> None:
        if self._sign is not None:
            headers = {**(headers or {}), **self._sign(url)}
        session_timeout = (
            aiohttp.ClientTimeout(sock_connect=self._timeout, sock_read=self._timeout)
            if self._timeout is not None
            else None
        )

        async def _connect() -> None:
            self._client_session = (
                aiohttp.ClientSession(timeout=session_timeout)
                if session_timeout is not None
                else aiohttp.ClientSession()
            )
            try:
                self._websocket = await self._client_session.ws_connect(
                    url, **self._aiohttp_kwargs, headers=headers
                )
            except aiohttp.ClientResponseError as err:
                if err.status in (401, 403):
                    # Not chained: the response repr carries the signed headers.
                    raise StoreAccessDeniedError(
                        f"Neptune refused the connection (HTTP {err.status}). "
                        "Check that the caller's IAM policy allows "
                        "neptune-db:connect on the cluster and that "
                        "aws.region_name is the cluster's region (IAM auth "
                        "signs for it)."
                    ) from None
                raise

        try:
            self._loop.run_until_complete(_connect())
        except BaseException:
            # gremlinpython closes only a transport that connected; release
            # this one's session and loop now rather than in __del__ (which
            # fails on a thread running a loop).
            self.close()
            raise


class _ClosedPooledConnection:
    """Stand-in a closed client's pool hands out: every request on it fails.

    gremlinpython's ``Client.close`` takes the idle connections out of the
    pool and leaves it empty, while a request already past its ``is_closed``
    check waits in ``pool.get()`` with no timeout, holding its thread for
    good. Putting this in the pool wakes each such request in turn: it fails
    as a lost connection and puts the stand-in back for the next one.
    """

    def __init__(self, pool: Any) -> None:
        self._pool = pool

    def write(self, request_message: Any) -> Any:
        self._pool.put_nowait(self)
        raise RuntimeError(_CLOSED_CONNECTION_MESSAGES[0])


def _fail_late_submits(executor: Any) -> None:
    """Make ``executor``'s ``submit`` after shutdown fail its future, not raise.

    gremlinpython's ``Client.close`` shuts its executor down while a
    request's write may be in flight; the write's callback then submits the
    read, which raised there (and was only logged), so the request was never
    answered and its thread waited forever. A failed future fails the request
    instead, as a lost connection.
    """
    submit = executor.submit

    def _submit(fn: Callable[..., Any], /, *args: Any, **kwargs: Any) -> Future[Any]:
        try:
            future: Future[Any] = submit(fn, *args, **kwargs)
            return future
        except RuntimeError:
            failed: Future[Any] = Future()
            failed.set_exception(RuntimeError(_CLOSED_CONNECTION_MESSAGES[2]))
            return failed

    executor.submit = _submit


def _close_connection(connection: DriverRemoteConnection) -> None:
    """Close ``connection``; fail its requests in flight or waiting on its pool."""
    executor = getattr(getattr(connection, "_client", None), "_executor", None)
    if executor is not None:
        _fail_late_submits(executor)
    try:
        connection.close()
    finally:
        pool = getattr(getattr(connection, "_client", None), "_pool", None)
        if pool is not None:
            pool.put_nowait(_ClosedPooledConnection(pool))


# --- vertex ids (indexing.neptune.vertex_ids) --------------------------------
#
# In "custom" mode a vertex's id (T.id) is "<label>:<item id>". The label is
# part of it because T.id is unique across the whole graph while one entity
# id is stored under several labels (one per suffix: tenant or version). A
# label holds letters, digits, '-' and '_' only (graph_label), so the first
# ':' splits the two. Neptune takes string ids only; the item ids are the
# pipeline's stable hashes. Every vertex keeps its "id" property in both
# modes, so the projections and filters on it are unchanged.

CUSTOM_VERTEX_IDS = "custom"
PROPERTY_VERTEX_IDS = "property"

# The vertex a full build switching a label's vertex ids writes first (its
# "id" property names the label) and drops once its sweep is done: until
# then the label holds vertices of both modes.
VERTEX_ID_SWITCH_LABEL = "VertexIdSwitch"
VERTEX_ID_MODE_PROPERTY = "vertex_ids"


def vertex_id(label: str, item_id: str) -> str:
    """The custom vertex id of item ``item_id`` under ``label``."""
    return f"{label}:{item_id}"


def vertex_ids(label: str, item_ids: list[str]) -> list[str]:
    """:func:`vertex_id` of each of ``item_ids``."""
    return [vertex_id(label, item_id) for item_id in item_ids]


def sample_vertex_query(label: str) -> Callable[[GraphTraversalSource], Traversal]:
    """One vertex of ``label``: its vertex id and its ``id`` property."""

    def build(g: GraphTraversalSource) -> Traversal:
        return (
            g.V()
            .hasLabel(label)
            .limit(1)
            .project("vertex_id", "id")
            .by(__.id_())
            .by(__.values("id").fold())
        )

    return build


def vertex_id_switch_query(label: str) -> Callable[[GraphTraversalSource], Traversal]:
    """The mode a full build left unfinished was switching ``label`` to."""

    def build(g: GraphTraversalSource) -> Traversal:
        return (
            g.V()
            .hasLabel(VERTEX_ID_SWITCH_LABEL)
            .has("id", label)
            .values(VERTEX_ID_MODE_PROPERTY)
        )

    return build


def stored_vertex_id_mode(label: str, rows: list[Any]) -> str | None:
    """The mode of the vertex :func:`sample_vertex_query` read (``None``: the
    label holds none)."""
    if not rows or not isinstance(rows[0], dict):
        return None
    ids = rows[0].get("id") or []
    if ids and str(rows[0].get("vertex_id")) == vertex_id(label, str(ids[0])):
        return CUSTOM_VERTEX_IDS
    return PROPERTY_VERTEX_IDS


def vertex_id_mode_error(label: str, stored: str, configured: str) -> str:
    """Why ``label``, built with ``stored`` vertex ids, is refused."""
    return (
        f"The Neptune label '{label}' was built with "
        f"indexing.neptune.vertex_ids: {stored}, but this run uses "
        f"'{configured}'. A graph holds one kind of vertex id: run one full "
        "build with vertex_ids: "
        f"{configured} (indexing.reset: true when incremental indexing is on) "
        f"to rewrite it, or set vertex_ids back to '{stored}'."
    )


def vertex_id_switch_error(label: str, target: str) -> str:
    """Why ``label``, left half switched by a full build, is refused."""
    return (
        f"The Neptune label '{label}' holds vertices of both "
        "indexing.neptune.vertex_ids modes: a full build switching it to "
        f"'{target}' did not finish. Run one full build again "
        "(indexing.reset: true when incremental indexing is on) to finish "
        "rewriting it."
    )


def neptune_pool_size(config: Config) -> int:
    """Connections in a NeptuneClient's pool: the most requests in flight."""
    return max(config.aws.neptune.pool_size, config.indexing.neptune.index_concurrency)


class NeptuneClient:
    def __init__(
        self,
        config: Config,
        boto_session: "boto3.Session | None" = None,
        *,
        timeout_seconds: float | None = None,
        timeout_setting: str | None = QUERY_TIMEOUT_SETTING,
    ):
        """``timeout_seconds`` bounds opening a connection and each request's
        read and write; ``None`` leaves them unbounded. ``timeout_setting``
        names where it comes from in a timeout's message (``None``: no
        setting)."""
        self.config = config
        self.neptune_config = config.aws.neptune
        if boto_session is not None:
            self.boto_session = boto_session
        self.timeout_seconds = timeout_seconds
        self.timeout_setting = timeout_setting
        self._connection: DriverRemoteConnection | None = None
        self._g: GraphTraversalSource | None = None
        self._lock = threading.RLock()  # Reentrant lock for thread safety
        # Connection attempts finished, and how the last one failed: callers
        # that waited on the lock during a failed attempt share its failure
        # instead of each opening (and timing out) one in turn.
        self._attempts = 0
        self._attempt_error: Exception | None = None
        logger.debug("Neptune client initialized")

    @cached_property
    def boto_session(self) -> "boto3.Session":
        """The session IAM auth signs with (a default one unless given).

        Created on first use, so a client of a store without IAM auth (a
        local Gremlin Server or OpenSearch) never resolves an AWS profile,
        nor imports the AWS SDK.
        """
        from unified_kg_rag.adapters.aws.session import config_boto_session

        return config_boto_session(self.config)

    @property
    def g(self) -> GraphTraversalSource:
        attempts = self._attempts
        with self._lock:
            connection = self._connected(attempts)
            if self._g is None:
                self._g = traversal().withRemote(connection)
            return self._g

    def _connected(self, attempts_seen: int) -> DriverRemoteConnection:
        """The open connection, opened now if needed (call holding the lock).

        ``attempts_seen`` is the attempt count the caller read before waiting
        for the lock. If an attempt failed meanwhile, its error is raised
        rather than starting another: concurrent queries of an unreachable
        Neptune wait for one attempt, not one each in turn.
        """
        if self._connection is not None and not self._connection.is_closed():
            return self._connection
        error = self._attempt_error
        if self._attempts != attempts_seen and error is not None:
            # A copy per waiter (same type and message): re-raising the shared
            # error appended every waiter's frames to its traceback and kept
            # them alive with it.
            raise copy.copy(error) from error
        logger.debug("Establishing new Neptune connection")
        try:
            self._connection, self._g = self._create_connection(), None
            self._attempt_error = None
        except Exception as e:
            self._attempt_error = e
            raise
        finally:
            self._attempts += 1
        return self._connection

    def _create_connection(self) -> DriverRemoteConnection:
        """Open a connection and probe it with one request.

        Raises:
            StoreConfigurationError: No endpoint or credentials, or Neptune
                refused the connection (``StoreAccessDeniedError``, HTTP
                401/403).
            StoreConnectionError: Neptune could not be reached
                (``StoreTimeoutError``: it did not answer in time).
            AWSServiceError: The probe failed otherwise (a throttled or failed
                request), which the next use may not.
        """
        if not self.neptune_config.endpoint:
            raise StoreConfigurationError("Neptune endpoint is not configured")

        scheme = "wss" if self.neptune_config.use_ssl else "ws"
        connection_url = (
            f"{scheme}://{self.neptune_config.endpoint}:"
            f"{self.neptune_config.port}/gremlin"
        )
        sign = self._get_auth_headers if self.neptune_config.use_iam else None
        timeout = self.timeout_seconds

        remote_connection: DriverRemoteConnection | None = None
        try:
            # pool_size bounds concurrent in-flight requests over the websocket.
            # Never below indexing.neptune.index_concurrency, so concurrent
            # write batches are multiplexed rather than serialized; max_workers
            # tracks it so result-handling threads are not the bottleneck.
            pool_size = neptune_pool_size(self.config)
            remote_connection = DriverRemoteConnection(
                url=connection_url,
                traversal_source="g",
                pool_size=pool_size,
                max_workers=pool_size,
                transport_factory=lambda: _NeptuneTransport(timeout, sign),
            )
            g = traversal().withRemote(remote_connection)
            g.V().limit(1).toList()
            logger.info(
                "Successfully connected to Neptune at '%s'",
                self.neptune_config.endpoint,
            )
            return remote_connection
        except Exception as e:
            # The probe failed after the websocket and its thread pool opened;
            # nothing else holds the connection, so release it here.
            if remote_connection is not None:
                try:
                    remote_connection.close()
                except Exception as close_error:  # noqa: BLE001 - keep the cause
                    logger.debug("Error closing failed connection: %s", close_error)
            log_error(
                logger, logging.ERROR, "Neptune connection probe failed: %s", error=e
            )
            error = neptune_request_error(
                e, timeout, connection_url, self.timeout_setting
            )
            if error is not e:
                raise error from e
            if isinstance(e, GraphRAGException):
                raise
            raise AWSServiceError.caused_by("Neptune connection probe failed", e) from e

    def _get_auth_headers(self, url: str) -> dict[str, str]:
        logger.debug("Using IAM authentication for Neptune connection")
        credentials = self.boto_session.get_credentials()
        if not credentials:
            raise StoreConfigurationError(
                "Unable to get AWS credentials for IAM authentication"
            )

        from botocore.auth import SigV4Auth
        from botocore.awsrequest import AWSRequest

        try:
            request = AWSRequest(method="GET", url=url, data=None)
            SigV4Auth(
                credentials.get_frozen_credentials(),
                "neptune-db",
                self.config.aws.region_name,
            ).add_auth(request)
            return dict(request.headers.items())
        except Exception as e:
            raise AWSServiceError("Failed to create SigV4 signature for Neptune") from e

    def reset(self, g: GraphTraversalSource | None = None) -> None:
        """Drop the connection, so the next use opens (and signs) a new one.

        gremlinpython never reopens a pooled websocket the server closed (a
        restart or failover): every later request on it fails. With ``g``,
        only while ``g`` is still the current traversal source, so concurrent
        failures on one connection drop it once and never its successor.
        """
        with self._lock:
            if self._connection is None or (g is not None and g is not self._g):
                return
            stale, self._connection, self._g = self._connection, None, None
        try:
            _close_connection(stale)
        except Exception as e:  # noqa: BLE001 - the connection is gone anyway
            logger.debug("Error closing a lost Neptune connection: %s", e)
        logger.info("Dropped the Neptune connection; the next query reconnects")

    def close(self) -> None:
        with self._lock:
            if self._connection and not self._connection.is_closed():
                try:
                    _close_connection(self._connection)
                    self._connection = None
                    self._g = None
                    logger.info("Closed Neptune connection")
                except Exception as e:  # noqa: BLE001 - teardown must never raise
                    log_error(
                        logger,
                        logging.ERROR,
                        "Error closing Neptune connection: %s",
                        error=e,
                    )

    def __enter__(self) -> "NeptuneClient":
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: Any,
    ) -> None:
        self.close()
