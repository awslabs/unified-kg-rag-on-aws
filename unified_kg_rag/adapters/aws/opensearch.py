# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
import asyncio
import json
import logging
import re
import time
from collections.abc import Awaitable, Callable
from functools import cached_property, wraps
from typing import TYPE_CHECKING, Any

from opensearchpy import (
    AsyncHttpConnection,
    AsyncOpenSearch,
    AWSV4SignerAsyncAuth,
    AWSV4SignerAuth,
    OpenSearch,
    RequestsHttpConnection,
)
from opensearchpy.exceptions import ConnectionError as OpenSearchConnectionError
from opensearchpy.exceptions import (
    ConnectionTimeout,
    NotFoundError,
    RequestError,
    TransportError,
)
from opensearchpy.helpers import streaming_bulk

from unified_kg_rag.adapters.llm.retry import acall_with_transient_retry, retry_wait
from unified_kg_rag.domain.models import Config
from unified_kg_rag.shared import (
    AWSServiceError,
    GraphRAGException,
    NamespaceLeaseError,
    StoreConnectionError,
    get_logger,
)
from unified_kg_rag.shared.exceptions import (
    StoreAccessDeniedError,
    StoreConfigurationError,
    StoreRequestRejectedError,
    StoreTimeoutError,
)
from unified_kg_rag.shared.logging import log_error
from unified_kg_rag.shared.utils.common import error_name, first_names
from unified_kg_rag.shared.write_fence import (
    INDEXING_REQUEST_TIMEOUT_SECONDS,
    check_write_fence,
)

if TYPE_CHECKING:
    import boto3

logger = get_logger(__name__)

# Module-level indirection so tests can stub the bulk-item backoff wait.
_sleep = time.sleep

# The statuses worth another attempt: the cluster rejected the request under
# load (429, e.g. a full write queue) or a node was briefly unavailable. Both
# clients retry a whole request answered so (retry_on_status), the query
# client between backed-off attempts (_aquery); a bulk request with rejected
# items still returns 200, so its items answered so are resent on their own.
RETRYABLE_STATUSES = frozenset({429, 502, 503, 504})


# Per-attempt timeout of the connection check (ping, then cluster info) that
# opens the sync client (the store preflight's first requests): a cluster that accepts connections
# but never answers failed it after 6 x INDEXING_REQUEST_TIMEOUT_SECONDS
# (18 minutes), now after about a minute.
_PING_TIMEOUT_SECONDS = 10.0
# aiohttp connection limit of the async (query) client. opensearch-py's default
# of 10 queues every request past the tenth, and the wait counts against
# search.store_timeout_seconds: a query sends up to three searches at once
# (the attribute-filter probe, lexical and kNN), run-eval keeps
# processing.max_concurrency queries in flight and the query path runs on
# processing.io_workers threads. The bounds mirror the Bedrock client's pool.
_QUERY_SEARCHES_PER_QUERY = 3
_QUERY_POOL_MIN = 10
_QUERY_POOL_MAX = 200

# Bounds for one delete-index request. The names are joined into the URL
# path, and OpenSearch's default max request line is 4 KB; staying well under
# it leaves room for the host, URL encoding and query string.
_DELETE_BATCH_MAX_NAMES = 20
_DELETE_BATCH_MAX_CHARS = 3000
# How many undeleted names a delete_indices error message lists.
_DELETE_REPORT_NAMES = 10


def _index_name_batches(index_names: list[str]) -> list[list[str]]:
    """Split ``index_names`` into batches within the delete-request bounds.

    A batch holds at most ``_DELETE_BATCH_MAX_NAMES`` names whose comma-joined
    length is at most ``_DELETE_BATCH_MAX_CHARS``; a single name longer than
    that still gets a batch of its own.
    """
    batches: list[list[str]] = []
    batch: list[str] = []
    length = 0
    for name in index_names:
        added = len(name) + (1 if batch else 0)
        if batch and (
            len(batch) >= _DELETE_BATCH_MAX_NAMES
            or length + added > _DELETE_BATCH_MAX_CHARS
        ):
            batches.append(batch)
            batch, length, added = [], 0, len(name)
        batch.append(name)
        length += added
    if batch:
        batches.append(batch)
    return batches


class _FencedConnection(RequestsHttpConnection):
    """The indexing client's connection: every request attempt that may write
    (any but a GET or HEAD), the transport's retries included, checks the
    run's write fence first, so a run that lost its lease stops between
    attempts instead of after the transport's last one."""

    def perform_request(self, method: str, url: str, *args: Any, **kwargs: Any) -> Any:
        if method not in ("GET", "HEAD"):
            check_write_fence()
        return super().perform_request(method, url, *args, **kwargs)


def _bulk_item_status(result: dict[str, Any]) -> int | None:
    item: Any = next(iter(result.values()), {})
    status = item.get("status") if isinstance(item, dict) else None
    return status if isinstance(status, int) else None


INDEX_NOT_FOUND_TYPE = "index_not_found_exception"
# A query over the cluster's clause limit, which OpenSearch answers with a 500
# rather than a 400; the same query fails the same way every time.
_CLAUSE_LIMIT_TYPES = frozenset({"too_many_nested_clauses", "too_many_clauses"})
# A write the cluster blocks, which OpenSearch may answer 403 as it answers a
# denial (an index creation past the flood-stage watermark does; a block
# answered 429 is the overload below): a disk past the watermark makes its
# indices read-only, or an operator set a write block. It is the store's
# state, not the caller's credentials or the config.
_BLOCK_TYPES = frozenset({"cluster_block_exception", "index_create_block_exception"})
_BLOCKED_HINT = (
    "the store blocks writes: a disk past its flood-stage watermark (free "
    "disk space; OpenSearch lifts the block) or a write block an operator "
    "set (index.blocks.write, cluster.blocks.read_only); re-run once it is "
    "lifted"
)
# What a 401/403 means and what to check (docs/troubleshooting.md, Stores):
# a call before the search (the index-existence, alias, mapping and settings
# reads) is denied as the search is.
_DENIED_HINT = (
    "OpenSearch denied the request: grant the role the actions it needs on "
    "the namespace's indices (fine-grained access control: "
    "indices:admin/get, indices:admin/aliases/get, "
    "indices:admin/mappings/get, indices:monitor/settings/get and "
    "indices:data/read/search to query) and let the domain's access policy "
    "allow it, or check its credentials"
)
# How OpenSearch rejects a mapping naming an analyzer the cluster lacks.
_MISSING_ANALYZER = re.compile(r"analyzer \[([^\]]+)\] has not been configured")


def _error_types(payload: Any) -> set[str]:
    """Collect ``error.type`` and ``error.root_cause[].type`` from an error body."""
    if isinstance(payload, bytes | bytearray):
        payload = payload.decode("utf-8", errors="replace")
    if isinstance(payload, str):
        try:
            payload = json.loads(payload)
        except ValueError:
            # Already the extracted type name (the sync client's ``exc.error``).
            return {payload}
    if not isinstance(payload, dict):
        return set()
    error = payload.get("error", payload)
    if isinstance(error, str):
        return {error}
    if not isinstance(error, dict):
        return set()
    types = {error["type"]} if isinstance(error.get("type"), str) else set()
    for cause in error.get("root_cause") or []:
        if isinstance(cause, dict) and isinstance(cause.get("type"), str):
            types.add(cause["type"])
    return types


def is_index_not_found(exc: BaseException) -> bool:
    """True when ``exc`` is OpenSearch's 404 ``index_not_found_exception``.

    The connection classes shape the exception differently. The sync
    ``RequestsHttpConnection``/``Urllib3HttpConnection`` pass the response
    content type, so ``exc.error`` is the extracted type name and ``exc.info``
    the parsed body. ``AsyncHttpConnection`` passes none, so ``exc.error`` is
    the raw JSON text and ``exc.info`` is ``None``. Both shapes match.
    """
    if not isinstance(exc, NotFoundError) or exc.status_code != 404:
        return False
    payloads = exc.args[1:3]
    return any(INDEX_NOT_FOUND_TYPE in _error_types(p) for p in payloads if p)


def error_reason(exc: TransportError) -> str:
    """The server's ``reason`` for an HTTP error, else the client's message.

    The async connection leaves the raw JSON body in ``exc.error`` and
    ``exc.info`` empty, so the reason is read from whichever holds a body.
    """
    for payload in (exc.info, exc.error):
        if isinstance(payload, str):
            try:
                payload = json.loads(payload)
            except ValueError:
                continue
        if not isinstance(payload, dict):
            continue
        error = payload.get("error", payload)
        if not isinstance(error, dict):
            continue
        causes = [c for c in error.get("root_cause") or [] if isinstance(c, dict)]
        for part in [*causes, error]:
            if part.get("reason"):
                return f"{part.get('type', 'error')}: {part['reason']}"
    return str(exc.error)


def _missing_analyzer_error(
    index: str, analyzer: str, exc: TransportError
) -> StoreRequestRejectedError:
    """The error for a mapping whose text analyzer the cluster does not have.

    A language analyzer such as ``nori`` comes from a plugin, which Amazon
    OpenSearch Service installs only once its optional package is associated.
    """
    reason = error_reason(exc)
    msg = (
        f"Cannot create the OpenSearch index '{index}': the cluster has no "
        f"analyzer '{analyzer}', which its mapping uses (the analysis plugin "
        "that provides it is not installed). Map the language to an analyzer "
        "the cluster has in indexing.opensearch.language_analyzers (e.g. "
        "ko: cjk_script_split, which the indexer defines from components "
        "built into OpenSearch; the CDK deployment sets it with "
        "-c opensearch_korean_analyzer), or install the plugin (for nori: "
        "analysis-nori, an optional plugin package to associate with an "
        "Amazon OpenSearch Service domain)."
    )
    logger.error("%s (%s)", msg, reason)
    return StoreRequestRejectedError(msg, reason=reason)


def _wrap_transport_error(
    exc: TransportError,
    context: str,
    log_level: int = logging.ERROR,
    *,
    quotes_items: bool = False,
) -> AWSServiceError:
    """The typed error the client raises for ``exc`` (to be chained ``from exc``).

    The transport has already retried what a retry may fix (a timeout and
    ``RETRYABLE_STATUSES``), so: a cluster that cannot be reached
    (refused, DNS, TLS) or still answers 429/502/503/504 is a
    ``StoreConnectionError``, one that did not answer a ``StoreTimeoutError``,
    a 401/403 a ``StoreAccessDeniedError`` and a 400 (or a 500 for a query
    over the clause limit) a ``StoreRequestRejectedError`` (both carry the
    server's reason). Any other status (a 500 for one query) stays a plain
    ``AWSServiceError``.

    Logged at ``log_level`` with the status and the server's reason: the
    async calls serve the retriever only, which logs the errors it keeps and
    discards the rest (a search cancelled once its index's attribute probe
    found nothing), so they log at DEBUG. The traceback is logged at DEBUG
    only, as every error's (``log_failure``): of the client library's frames
    alone, it buried the message the caller adds (an index creation that
    OpenSearch 2.13 refuses for vector_mode, say).

    ``quotes_items``: the request carried items (a bulk call), whose reason
    may quote one, so the error is named by its type and status
    (``error_name``) and the reason logged at DEBUG, as each bulk round's
    warning does; the typed error still carries it as ``reason``.
    """
    reason = error_reason(exc)
    if quotes_items:
        msg = f"{context}: {error_name(exc)}"
        logger.debug("%s: %s", context, reason)
    else:
        msg = f"{context}: status={exc.status_code}, error={reason}"
    error = _typed_transport_error(exc, msg, reason)
    logger.log(log_level, "%s", msg)
    logger.debug("Traceback of the failed request", exc_info=exc)
    return error


def _typed_transport_error(
    exc: TransportError, msg: str, reason: str
) -> AWSServiceError:
    """The typed error of ``_wrap_transport_error``, unlogged."""
    if isinstance(exc, ConnectionTimeout):
        return StoreTimeoutError(msg)
    if isinstance(exc, OpenSearchConnectionError):
        return StoreConnectionError(msg)
    status = exc.status_code
    if status in (401, 403):
        if _error_types(exc.info or exc.error) & _BLOCK_TYPES:
            return StoreConnectionError(f"{msg} ({_BLOCKED_HINT})")
        return StoreAccessDeniedError(f"{msg} ({_DENIED_HINT})", reason=reason)
    if status == 400 or (
        status == 500 and _error_types(exc.info or exc.error) & _CLAUSE_LIMIT_TYPES
    ):
        return StoreRequestRejectedError(msg, reason=reason)
    if status in RETRYABLE_STATUSES:
        return StoreConnectionError(f"{msg} (still failing after the client's retries)")
    return AWSServiceError(msg)


def _handle_opensearch_errors(
    func: Callable[..., Any], *, quotes_items: bool = False
) -> Callable[..., Any]:
    @wraps(func)
    def wrapper(client_instance: "OpenSearchClient", *args: Any, **kwargs: Any) -> Any:
        try:
            return func(client_instance, *args, **kwargs)
        except NotFoundError as e:
            logger.debug("Resource not found during '%s': %s", func.__name__, e)
            raise
        except TransportError as e:
            raise _wrap_transport_error(
                e, f"Transport error in '{func.__name__}'", quotes_items=quotes_items
            ) from e
        except GraphRAGException:
            raise
        except Exception as e:
            log_error(
                logger,
                logging.ERROR,
                "Unexpected error in '%s': %s",
                func.__name__,
                error=e,
            )
            raise AWSServiceError.caused_by(
                f"Unexpected error in '{func.__name__}'", e
            ) from e

    return wrapper


def _handle_bulk_errors(func: Callable[..., Any]) -> Callable[..., Any]:
    """``_handle_opensearch_errors`` for a bulk call: its failed request is
    named by type and status, never by a reason that may quote an item."""
    return _handle_opensearch_errors(func, quotes_items=True)


def _handle_async_opensearch_errors(func: Callable[..., Any]) -> Callable[..., Any]:
    @wraps(func)
    async def async_wrapper(
        client_instance: "OpenSearchClient", *args: Any, **kwargs: Any
    ) -> Any:
        try:
            return await func(client_instance, *args, **kwargs)
        except NotFoundError as e:
            logger.debug("Resource not found during async '%s': %s", func.__name__, e)
            raise
        except TransportError as e:
            index = kwargs.get("index", args[0] if args else None)
            raise _wrap_transport_error(
                e,
                f"Async transport error in '{func.__name__}' on '{index}'",
                logging.DEBUG,
            ) from e
        except GraphRAGException:
            raise
        except Exception as e:
            log_error(
                logger,
                logging.ERROR,
                "Unexpected async error in '%s': %s",
                func.__name__,
                error=e,
            )
            raise AWSServiceError.caused_by(
                f"Unexpected async error in '{func.__name__}'", e
            ) from e

    return async_wrapper


def _running_loop() -> asyncio.AbstractEventLoop | None:
    try:
        return asyncio.get_running_loop()
    except RuntimeError:
        return None


def _finish_without_loop(awaitable: Any) -> None:
    """Run an awaitable whose event loop is gone, as far as it can go.

    aiohttp's ``TCPConnector.close()`` is a coroutine: un-awaited it closes
    nothing (and warns "never awaited"). Once the connector's loop is closed
    its close steps complete without suspending, so stepping the coroutine
    directly finishes it: the connector reads closed, but it closed none of
    its connections (aiohttp returns early on a closed loop), which
    :func:`_close_sockets_of_closed_loop` does. If it does suspend, nothing
    could resume it, so it is closed instead. A Future/Task belongs to a
    loop and is left alone.
    """
    if isinstance(awaitable, asyncio.Future) or not hasattr(awaitable, "__await__"):
        return
    iterator = awaitable.__await__()
    try:
        iterator.send(None)
    except StopIteration:
        return
    close = getattr(iterator, "close", None)
    if close is not None:
        close()


def _socket_transport(transport: Any) -> Any:
    """The transport that owns the socket under ``transport`` (an SSL
    transport's is the one its SSL protocol writes to); ``None`` when there
    is none to close (another event loop implementation's)."""
    for _ in range(4):
        if transport is None or hasattr(transport, "_call_connection_lost"):
            return transport
        transport = getattr(
            getattr(transport, "_ssl_protocol", None), "_transport", None
        )
    return None


def _close_sockets_of_closed_loop(connector: Any) -> None:
    """Close the sockets of ``connector``'s connections, its event loop
    closed: aiohttp's close returns early on a closed loop and a
    transport's ``close()`` cannot schedule its teardown there, so each
    socket stayed open until garbage collection collected its transport.
    Called before the connector's close, which forgets its connections.
    Runs here the teardown the loop would have run
    (``_call_connection_lost``), which closes the socket and detaches the
    protocol. Best-effort: a pool or transport of another shape is left
    to GC (never raises)."""
    for proto in _pooled_protocols(connector):
        try:
            transport = _socket_transport(getattr(proto, "transport", None))
            if transport is None or getattr(transport, "_sock", None) is None:
                continue
            # A later close() of the transport then does nothing.
            transport._closing = True
            transport._call_connection_lost(None)
        except Exception as e:  # noqa: BLE001 - its socket is closed regardless
            logger.debug("Closing a connection of a closed loop: %s", e)


def _pooled_protocols(connector: Any) -> list[Any]:
    """The protocols of ``connector``'s idle (``_conns``: per key, pairs of
    protocol and release time) and acquired connections; of a pool of
    another shape, those that can be read."""
    protocols: list[Any] = []
    try:
        held = list(getattr(connector, "_conns", {}).values())
    except Exception as e:  # noqa: BLE001 - another shape: left to GC
        logger.debug("Reading the idle connections of a closed loop: %s", e)
        held = []
    for entries in held:
        try:
            protocols += [proto for proto, _ in entries]
        except Exception as e:  # noqa: BLE001 - another shape: left to GC
            logger.debug("Reading the idle connections of a closed loop: %s", e)
    try:
        protocols += list(getattr(connector, "_acquired", ()))
    except Exception as e:  # noqa: BLE001 - another shape: left to GC
        logger.debug("Reading the connections in use of a closed loop: %s", e)
    return protocols


def _close_connections(async_client: AsyncOpenSearch) -> None:
    """Close the aiohttp connectors of ``async_client``'s pooled
    connections, synchronously (best-effort, never raises): each connector
    closes its transports at once, and its session then reads closed.
    Called on the thread of the loop that owns them, or after that loop is
    closed: then each connection's socket is closed here
    (:func:`_close_sockets_of_closed_loop`), as the loop can no longer run
    the connector's close."""
    try:
        transport = getattr(async_client, "transport", None)
        pool = getattr(transport, "connection_pool", None)
        connections = list(getattr(pool, "connections", []) or [])
    except Exception as e:  # noqa: BLE001 - teardown must never raise
        logger.debug("Could not close the async client's connections: %s", e)
        return
    for connection in connections:
        # Each connector is closed, whatever the one before it or its
        # sockets' release raised: its session then reads closed.
        try:
            session = getattr(connection, "session", None)
            connector = getattr(session, "connector", None)
            if connector is None:
                continue
            loop = getattr(connector, "_loop", None)
            if loop is not None and loop.is_closed():
                # First: the connector's close forgets its connections.
                try:
                    _close_sockets_of_closed_loop(connector)
                except Exception as e:  # noqa: BLE001 - the close below runs
                    logger.debug("Closing the sockets of a closed loop: %s", e)
            _finish_without_loop(connector.close())
        except Exception as e:  # noqa: BLE001 - teardown must never raise
            logger.debug("Could not close the async client's connection: %s", e)


def _retryable_query_error(exc: BaseException) -> bool:
    """Whether another attempt of a query request may succeed."""
    return isinstance(exc, TransportError) and (
        isinstance(exc, OpenSearchConnectionError)
        or exc.status_code in RETRYABLE_STATUSES
    )


class OpenSearchClient:
    BULK_CHUNK_SIZE = 100

    def __init__(self, config: Config, boto_session: "boto3.Session | None" = None):
        self.config = config
        self.opensearch_config = config.aws.opensearch
        if boto_session is not None:
            self.boto_session = boto_session
        self._client: OpenSearch | None = None
        self._async_client: AsyncOpenSearch | None = None
        self._bound_loop_id: int | None = None
        # The loop object itself: keeps its id from being reused while bound,
        # and lets a rotated client be closed (awaited) on its own loop.
        self._bound_loop: asyncio.AbstractEventLoop | None = None
        # Set by close()/aclose(): no async client is built after it (one
        # built by a query racing the close would never be closed). Async
        # only: the sync ``client`` is still rebuilt on use after a close
        # (close() drops it; a later use opens a fresh pool, which the
        # owner's next close() releases).
        self._closed = False
        # The cluster's plugins, once read (has_plugin).
        self._plugins: frozenset[str] | None = None

    @property
    def store_identity(self) -> tuple[str, str | None]:
        """Names the domain: two clients of one endpoint are one store (the
        indexers' run cache of lookups, ``shared.store_lookups``)."""
        return ("opensearch", self.opensearch_config.endpoint)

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
    def client(self) -> OpenSearch:
        if self._client is None:
            self._client = self._create_client()
        return self._client

    @property
    def async_client(self) -> AsyncOpenSearch:
        if self._closed:
            raise StoreConnectionError("The OpenSearch client is closed.")
        current_loop_id = self._get_current_loop_id()

        if self._async_client is None or (
            current_loop_id is not None and self._bound_loop_id != current_loop_id
        ):
            if self._async_client is not None:
                logger.debug(
                    "Event loop changed (old=%s, new=%s), recreating async client",
                    self._bound_loop_id,
                    current_loop_id,
                )
                # The previous AsyncOpenSearch is bound to a now-defunct event
                # loop; abandon it without awaiting (we are in a sync property
                # and cannot await its aclose() here) so the replacement does
                # not silently leak the old aiohttp session/connection pool.
                # Best effort: close the underlying connector(s) synchronously.
                self._discard_async_client(self._async_client, self._bound_loop)
            self._async_client = self._create_async_client()
            self._bound_loop_id = current_loop_id
            self._bound_loop = _running_loop()

        return self._async_client

    @staticmethod
    def _discard_async_client(
        async_client: AsyncOpenSearch,
        bound_loop: asyncio.AbstractEventLoop | None = None,
    ) -> None:
        """Best-effort close of an async client from sync code. Never raises.

        Used when the bound event loop has rotated, or from ``close()``. The
        client's aiohttp connectors are closed synchronously
        (``_close_connections``), which closes every pooled connection at
        once, on the thread of the loop that owns them: here when this is
        that thread or the loop is gone (closed: its sockets are closed
        here, ``_close_sockets_of_closed_loop``), else posted to it as a
        callback, which runs when the loop next runs. An awaited ``close()`` scheduled
        as a task instead never ran when the loop ended first: a sync close
        called from a coroutine (``GraphRAGChain.close()`` inside
        ``asyncio.run``) blocks that loop's thread while it runs, and
        ``asyncio.run`` cancels the task before its first step, leaving the
        session and every keep-alive socket open.
        """
        try:
            if (
                bound_loop is not None
                and bound_loop.is_running()
                and not bound_loop.is_closed()
                and bound_loop is not _running_loop()
            ):
                bound_loop.call_soon_threadsafe(_close_connections, async_client)
                return
            _close_connections(async_client)
        except Exception as e:  # noqa: BLE001 - teardown must never raise
            logger.debug("Could not eagerly close rotated async client: %s", e)

    def _get_current_loop_id(self) -> int | None:
        try:
            return id(asyncio.get_running_loop())
        except RuntimeError:
            return None

    def close(self) -> None:
        """Close the sync HTTP client and best-effort the async one.

        Mirrors :class:`NeptuneClient.close`: idempotent and never raises. The
        async client's transport exposes a coroutine ``close()``; from sync code
        we can only eagerly close its connector (see ``aclose`` for the awaited
        path). Releases the requests connection pool so a process that finishes
        a query/ingest does not leak sockets.
        """
        self._closed = True
        if self._client is not None:
            try:
                self._client.close()
            except Exception as e:  # noqa: BLE001 - teardown must never raise
                logger.debug("Error closing sync OpenSearch client: %s", e)
            self._client = None
        if self._async_client is not None:
            self._discard_async_client(self._async_client, self._bound_loop)
            self._async_client = None
            self._bound_loop_id = None
            self._bound_loop = None

    async def aclose(self) -> None:
        """Async teardown: await the AsyncOpenSearch transport close.

        This is the correct path when running inside an event loop — it awaits
        ``AsyncOpenSearch.close()`` so the aiohttp session is closed cleanly
        (avoiding the "Unclosed client session" warning) rather than only
        dropping the connector. The sync client is closed too. Never raises.
        """
        self._closed = True
        if self._async_client is not None:
            bound = self._bound_loop
            if bound is not None and bound.is_closed():
                # Its loop is closed (an earlier asyncio.run): awaiting its
                # close here closes no connection of it.
                _close_connections(self._async_client)
            else:
                try:
                    await self._async_client.close()
                except Exception as e:  # noqa: BLE001 - teardown must never raise
                    logger.debug("Error closing async OpenSearch client: %s", e)
            self._async_client = None
            self._bound_loop_id = None
            self._bound_loop = None
        if self._client is not None:
            try:
                self._client.close()
            except Exception as e:  # noqa: BLE001 - teardown must never raise
                logger.debug("Error closing sync OpenSearch client: %s", e)
            self._client = None

    def __enter__(self) -> "OpenSearchClient":
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: Any,
    ) -> None:
        self.close()

    async def __aenter__(self) -> "OpenSearchClient":
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: Any,
    ) -> None:
        await self.aclose()

    def _create_client(self) -> OpenSearch:
        params = self._get_base_connection_params(async_mode=False)
        params["connection_class"] = _FencedConnection
        where = f"{self.opensearch_config.endpoint}:{self.opensearch_config.port}"
        # The cluster-info request is the connection check, translated as
        # every other request is: a ping answered False for a refused port
        # and a denied credential alike, so an IAM or SigV4 mistake read
        # as "Failed to connect" with no endpoint.
        try:
            client = OpenSearch(**params)
            info = client.info(request_timeout=_PING_TIMEOUT_SECONDS)
        except TransportError as e:
            raise _wrap_transport_error(
                e, f"Failed to connect to OpenSearch at {where}"
            ) from e
        except Exception as e:
            log_error(
                logger, logging.ERROR, "Failed to create OpenSearch client: %s", error=e
            )
            raise StoreConnectionError(
                f"Failed to connect to OpenSearch at {where}: {error_name(e)}"
            ) from e
        logger.info(
            "Connected to OpenSearch cluster: %s", info.get("cluster_name", "unknown")
        )
        return client

    def _create_async_client(self) -> AsyncOpenSearch:
        params = self._get_base_connection_params(async_mode=True)
        # AsyncHttpConnection (NOT AIOHttpConnection): the latter unconditionally
        # treats http_auth as a basic-auth credential and calls .encode() on it,
        # so an AWSV4SignerAsyncAuth still breaks. AsyncHttpConnection invokes a
        # callable http_auth as a per-request SigV4 signer instead.
        params["connection_class"] = AsyncHttpConnection
        return AsyncOpenSearch(**params)

    def _get_base_connection_params(self, async_mode: bool) -> dict[str, Any]:
        if not self.opensearch_config.endpoint:
            raise StoreConfigurationError("OpenSearch endpoint is not configured.")

        search = self.config.search
        return {
            "hosts": [
                {
                    "host": self.opensearch_config.endpoint,
                    "port": self.opensearch_config.port,
                }
            ],
            "http_auth": self._get_auth(async_mode=async_mode),
            "use_ssl": self.opensearch_config.use_ssl,
            "verify_certs": self.opensearch_config.verify_certs,
            "timeout": (
                search.store_timeout_seconds
                if async_mode
                else INDEXING_REQUEST_TIMEOUT_SECONDS
            ),
            # Both clients retry timeouts and 429s: with opensearch-py's
            # defaults (retry_on_timeout=False, retry_on_status=(502, 503,
            # 504)) a 429 (throttling) would surface as a TransportError. The
            # sync (indexing) client, whose per-request timeout is
            # INDEXING_REQUEST_TIMEOUT_SECONDS, makes
            # retry.bulk_item.client_max_attempts requests back to back; the
            # async (query) client's attempts are made by _aquery under
            # retry.query_store, with a backoff between them (its own
            # retries held a hung cluster's query for 6 x 180 s).
            **self._client_retries(async_mode),
            "retry_on_timeout": True,
            "retry_on_status": RETRYABLE_STATUSES,
            **({"pool_maxsize": self._query_pool_size()} if async_mode else {}),
        }

    def _client_retries(self, async_mode: bool) -> dict[str, int]:
        """opensearch-py's ``max_retries``: none on the query client, the
        requests after the first of ``retry.bulk_item.client_max_attempts``
        on the indexing client (unset: the library's default)."""
        if async_mode:
            return {"max_retries": 0}
        attempts = self.config.retry.bulk_item.client_max_attempts
        return {} if attempts is None else {"max_retries": attempts - 1}

    def _query_pool_size(self) -> int:
        """The async client's connection limit under the configured concurrency."""
        processing = self.config.processing
        wanted = max(
            processing.io_workers,
            _QUERY_SEARCHES_PER_QUERY * processing.max_concurrency,
        )
        return max(_QUERY_POOL_MIN, min(wanted, _QUERY_POOL_MAX))

    def _get_auth(
        self, async_mode: bool
    ) -> AWSV4SignerAuth | AWSV4SignerAsyncAuth | tuple[str, str] | None:
        if self.opensearch_config.use_iam:
            creds = self.boto_session.get_credentials()
            if not creds:
                raise StoreConfigurationError(
                    "Cannot get AWS credentials for OpenSearch IAM."
                )
            # opensearch-py's own SigV4 signers must be used, NOT
            # requests_aws4auth.AWS4Auth: the sync RequestsHttpConnection tolerates
            # AWS4Auth, but AIOHttpConnection treats http_auth as a basic-auth
            # credential and calls .encode() on it -> "'AWS4Auth' object has no
            # attribute 'encode'", silently returning zero search hits. The async
            # connection needs AWSV4SignerAsyncAuth; the sync one AWSV4SignerAuth.
            signer = AWSV4SignerAsyncAuth if async_mode else AWSV4SignerAuth
            # 'es': a managed domain (the config refuses anything else).
            return signer(
                creds,
                self.config.aws.region_name,
                self.opensearch_config.sigv4_service_name,
            )

        if self.opensearch_config.username and self.opensearch_config.password:
            return (
                self.opensearch_config.username,
                self.opensearch_config.password.get_secret_value(),
            )

        if self.opensearch_config.allow_anonymous:
            logger.debug("Connecting to OpenSearch without authentication")
            return None

        raise StoreConfigurationError(
            "No OpenSearch auth method configured (IAM, basic or allow_anonymous)."
        )

    @_handle_bulk_errors
    def bulk_index(
        self, index: str, documents: list[dict[str, Any]], refresh: bool = True
    ) -> dict[str, Any]:
        if not documents:
            return {"errors": False, "items": []}

        actions: list[dict[str, Any]] = []
        for doc in documents:
            action = {"_op_type": "index", "_index": index, "_source": doc}
            if (doc_id := doc.get("id")) is not None:
                action["_id"] = str(doc_id)
            actions.append(action)

        # Rejected documents are collected into `errors` and reported rather
        # than aborting the batch mid-stream (matches bulk_delete).
        success_count, errors = self._bulk_with_item_retries(
            actions, lambda ok, _result: ok
        )

        if errors:
            logger.warning(
                "Bulk index completed with %s errors in '%s'", len(errors), index
            )
        else:
            logger.debug(
                "Successfully indexed %s documents to '%s'", success_count, index
            )

        if refresh and success_count > 0:
            self.client.indices.refresh(index=index)

        return {"errors": bool(errors), "items": errors}

    @_handle_bulk_errors
    def bulk_delete(
        self, index: str, ids: list[str], refresh: bool = True
    ) -> dict[str, Any]:
        """Delete documents by id from ``index`` (used by incremental removals).

        Missing ids are ignored. Returns the same ``{errors, items}`` shape as
        :meth:`bulk_index`.
        """
        if not ids:
            return {"errors": False, "items": []}

        actions = [
            {"_op_type": "delete", "_index": index, "_id": str(doc_id)}
            for doc_id in ids
        ]

        def deleted(ok: bool, result: dict[str, Any]) -> bool:
            # A delete of a missing doc reports not_found; treat as ok.
            return ok or result.get("delete", {}).get("result") == "not_found"

        success_count, errors = self._bulk_with_item_retries(actions, deleted)

        if refresh and success_count > 0:
            self.client.indices.refresh(index=index)

        return {"errors": bool(errors), "items": errors}

    @_handle_bulk_errors
    def bulk_update(
        self, index: str, documents: list[dict[str, Any]], refresh: bool = True
    ) -> dict[str, Any]:
        """Set the given fields of documents by ``id``, keeping the others.

        A missing document is skipped (it has nothing to update). Returns the
        same ``{errors, items}`` shape as :meth:`bulk_index`.
        """
        if not documents:
            return {"errors": False, "items": []}

        actions = [
            {
                "_op_type": "update",
                "_index": index,
                "_id": str(doc["id"]),
                "doc": {key: value for key, value in doc.items() if key != "id"},
            }
            for doc in documents
        ]

        def updated(ok: bool, result: dict[str, Any]) -> bool:
            return ok or _bulk_item_status(result) == 404

        success_count, errors = self._bulk_with_item_retries(actions, updated)

        if refresh and success_count > 0:
            self.client.indices.refresh(index=index)

        return {"errors": bool(errors), "items": errors}

    def _bulk_with_item_retries(
        self,
        actions: list[dict[str, Any]],
        succeeded: Callable[[bool, dict[str, Any]], bool],
    ) -> tuple[int, list[dict[str, Any]]]:
        """Send ``actions`` in bulk, resending items rejected with a retryable status.

        ``streaming_bulk`` (``raise_on_error=False``) yields one result per
        action, in order, so each failed result maps back to its action. Items
        that failed with a status in :data:`RETRYABLE_STATUSES` are
        resent with backoff, in up to ``retry.bulk_item.max_attempts``
        rounds in all (``retry.bulk_item``); other
        failures are final. A whole bulk request the cluster still answers with
        such a status after the client's own retries (which do not back off)
        makes its items and the ones after it pending in the same way; when the
        last round fails so, its error is raised. Returns the success count and
        the failed results (each ``{op_type: {"_id", "status", "error", ...}}``).

        Raises:
            TransportError: A bulk request failed (typed by the callers'
                ``_handle_opensearch_errors``).
        """
        success_count = 0
        failures: list[dict[str, Any]] = []
        retry_results: list[dict[str, Any]] = []
        pending = actions
        policy = self.config.retry.bulk_item
        started_at = time.monotonic()
        retries = 0
        while True:
            retry_actions: list[dict[str, Any]] = []
            retry_results = []
            results = streaming_bulk(
                client=self.client,
                actions=pending,
                chunk_size=self.BULK_CHUNK_SIZE,
                raise_on_error=False,
            )
            answered = 0
            try:
                for action, (ok, result) in zip(pending, results, strict=True):
                    answered += 1
                    if succeeded(ok, result):
                        success_count += 1
                    elif _bulk_item_status(result) in RETRYABLE_STATUSES:
                        retry_actions.append(action)
                        retry_results.append(result)
                    else:
                        failures.append(result)
            except TransportError as e:
                delay = retry_wait(policy, retries + 1, started_at)
                if e.status_code not in RETRYABLE_STATUSES or delay is None:
                    raise
                # The failed request's items and the unsent ones after it.
                # Resending an index, delete or partial update by id is safe.
                # Named by its type and status: a reason may quote a
                # rejected item.
                logger.warning("Bulk request failed: %s", error_name(e))
                logger.debug("Bulk request failed: %s", error_reason(e))
                retry_actions.extend(pending[answered:])
            else:
                if not retry_actions:
                    return success_count, failures
                delay = retry_wait(policy, retries + 1, started_at)
                if delay is None:
                    break
            retries += 1
            logger.warning(
                "Resending %s bulk item(s) rejected with a retryable status "
                "(retry %s/%s) in %.1fs",
                len(retry_actions),
                retries,
                policy.max_attempts - 1,
                delay,
            )
            _sleep(delay)
            pending = retry_actions
        logger.warning(
            "%s bulk item(s) still rejected after %s retries",
            len(retry_results),
            retries,
        )
        return success_count, failures + retry_results

    @_handle_opensearch_errors
    def create_index(
        self, index: str, body: dict[str, Any], *, exist_ok: bool = True
    ) -> None:
        """Create ``index``; an existing one is kept, or raises unless ``exist_ok``.

        A full rebuild passes ``exist_ok=False``: writing its replacement into
        an index that already exists (the live one) would mix the builds.
        """
        if self.client.indices.exists(index=index):
            if exist_ok:
                return
            # As the local engine raises it; passed through, not logged as
            # an unexpected error.
            raise AWSServiceError(f"Index '{index}' already exists")
        try:
            self.client.indices.create(index=index, body=body)
        except RequestError as e:
            # The transport resends a create whose response was lost (a reset
            # connection, a 504 while the shards were allocated); the index
            # did not exist above, so the create that made it was this one.
            if "resource_already_exists_exception" not in _error_types(
                e.info or e.error
            ):
                if missing := _MISSING_ANALYZER.search(error_reason(e)):
                    raise _missing_analyzer_error(index, missing.group(1), e) from e
                raise
        logger.info("Created index: '%s'", index)

    @_handle_opensearch_errors
    def delete_alias(
        self, index_names: str | list[str], alias_names: str | list[str]
    ) -> None:
        final_aliases = (
            ",".join(alias_names) if isinstance(alias_names, list) else alias_names
        )
        final_indices = (
            ",".join(index_names) if isinstance(index_names, list) else index_names
        )

        logger.info(
            "Deleting alias(es) '%s' from index(es) '%s'", final_aliases, final_indices
        )
        self.client.indices.delete_alias(index=final_indices, name=final_aliases)

    def delete_indices(self, index_names: list[str]) -> None:
        """Delete ``index_names`` (names or patterns) in bounded batches.

        The names travel in the request path, and OpenSearch rejects a request
        line over 4 KB, so one call naming every index fails outright once
        enough have accumulated. Each batch is deleted on its own and a failed
        batch does not stop the rest; ``AWSServiceError`` is raised at the end
        naming the indices that were not deleted. A lost write lease
        (``NamespaceLeaseError``) stops it at once.
        """
        not_deleted: list[str] = []
        first_error: Exception | None = None
        for batch in _index_name_batches(index_names):
            try:
                self._delete_index_batch(batch)
            except NamespaceLeaseError:
                raise
            except Exception as e:  # noqa: BLE001 - reported once for the whole delete
                not_deleted.extend(batch)
                first_error = first_error or e
        if first_error is not None:
            raise AWSServiceError.caused_by(
                f"Failed to delete {len(not_deleted)} of {len(index_names)} "
                f"index name(s): {first_names(not_deleted, _DELETE_REPORT_NAMES)}"
                "; first error",
                first_error,
            ) from first_error

    @_handle_opensearch_errors
    def _delete_index_batch(self, index_names: list[str]) -> None:
        indices_str = ",".join(index_names)
        # A missing name is already deleted: a delete the transport resent
        # after its response was lost would otherwise fail with a 404.
        self.client.indices.delete(index=indices_str, ignore_unavailable=True)
        logger.info("Deleted indices: %s", indices_str)

    @_handle_opensearch_errors
    def has_plugin(self, plugin: str) -> bool:
        """Whether every node of the cluster has ``plugin`` (``_cat/plugins``,
        read once per client). A cluster that does not answer is taken to
        have it: Amazon OpenSearch Service, which includes ``analysis-icu``
        on every domain, may deny the call, and a missing analyzer still
        fails the index creation with its own error."""
        if self._plugins is None:
            try:
                rows = self.client.cat.plugins(format="json")
            except Exception as e:  # noqa: BLE001 - see the docstring
                logger.debug("Reading the cluster's plugins failed: %s", e)
                return True
            self._plugins = frozenset(
                str(row.get("component")) for row in rows or [] if isinstance(row, dict)
            )
        return plugin in self._plugins

    def get_index_mappings(self, index_name: str) -> dict[str, Any]:
        """The ``mappings`` of ``index_name`` (its fields and ``_meta``)."""
        response = self.client.indices.get_mapping(index=index_name)
        return dict((response.get(index_name) or {}).get("mappings") or {})

    @_handle_opensearch_errors
    def get_index_settings(self, index: str) -> dict[str, dict[str, Any]]:
        """The settings (flat names, ``index.<name>``) of each index ``index``
        (a name or alias) names; a setting left at its default is absent."""
        response = self.client.indices.get_settings(index=index, flat_settings=True)
        return {
            name: dict((body or {}).get("settings") or {})
            for name, body in dict(response).items()
        }

    @_handle_opensearch_errors
    def put_index_meta(self, index_name: str, meta: dict[str, Any]) -> None:
        """Replace the mapping ``_meta`` of ``index_name`` (fields unchanged)."""
        self.client.indices.put_mapping(index=index_name, body={"_meta": meta})

    @_handle_opensearch_errors
    def put_index_mapping(self, index_name: str, body: dict[str, Any]) -> None:
        """Update the mapping of ``index_name`` with ``body``: additive (new
        fields, root parameters such as ``date_detection``); a mapped field's
        type cannot change (HTTP 400)."""
        self.client.indices.put_mapping(index=index_name, body=body)

    @_handle_opensearch_errors
    def get_index_name_by_alias(self, alias_name: str) -> str | None:
        indices = self.get_indices_by_alias(alias_name)
        return indices[0] if indices else None

    @_handle_opensearch_errors
    def get_indices_by_alias(self, alias_name: str) -> list[str]:
        try:
            return list(self.client.indices.get_alias(name=alias_name).keys())
        except NotFoundError:
            return []

    @_handle_opensearch_errors
    def get_aliases_by_index(self, index_pattern: str) -> dict[str, list[str]]:
        """Map every index whose *name* matches ``index_pattern`` to its aliases.

        Unlike ``get_indices_by_alias`` (which matches alias names), this
        matches index names, so it also returns indices that no alias points
        at any more — the stale ones a blue/green swap leaves behind.
        """
        try:
            response = self.client.indices.get_alias(
                index=index_pattern, expand_wildcards="open,closed"
            )
        except NotFoundError:
            return {}
        return {
            name: sorted((body or {}).get("aliases") or {})
            for name, body in response.items()
        }

    @_handle_opensearch_errors
    def search(self, **kwargs: Any) -> dict[str, Any]:
        # OpenSearch answers from the shards that are left by default.
        result = self.client.search(allow_partial_search_results=False, **kwargs)
        return dict(result)

    async def _aquery(self, request: Callable[[], Awaitable[Any]]) -> Any:
        """``request()`` under the ``retry.query_store`` profile.

        A timeout, a connection failure and a 429/502/503/504 are retried
        after an exponential backoff (``acall_with_transient_retry``;
        opensearch-py retries back to back, so a 429 burst of a few
        milliseconds used up every attempt); the last attempt's error, or any
        other, propagates. No retry starts past the deadline of the query the
        call is made for (``retry_deadline``, which ``GraphRAGChain`` sets).
        """
        return await acall_with_transient_retry(
            request,
            is_transient=_retryable_query_error,
            operation="OpenSearch query",
            policy=self.config.retry.query_store,
        )

    @_handle_async_opensearch_errors
    async def aindex_exists(self, index: str) -> bool:
        """Whether an index or alias named ``index`` exists."""
        return bool(
            await self._aquery(lambda: self.async_client.indices.exists(index=index))
        )

    @_handle_async_opensearch_errors
    async def aget_mappings(self, index: str) -> dict[str, dict[str, Any]]:
        """The ``mappings`` of each index ``index`` (a name or alias) names."""
        response = await self._aquery(
            lambda: self.async_client.indices.get_mapping(index=index)
        )
        return {
            name: dict((body or {}).get("mappings") or {})
            for name, body in dict(response).items()
        }

    @_handle_async_opensearch_errors
    async def aget_index_settings(self, index: str) -> dict[str, dict[str, Any]]:
        """Async :meth:`get_index_settings`."""
        response = await self._aquery(
            lambda: self.async_client.indices.get_settings(
                index=index, flat_settings=True
            )
        )
        return {
            name: dict((body or {}).get("settings") or {})
            for name, body in dict(response).items()
        }

    @_handle_async_opensearch_errors
    async def asearch(self, **kwargs: Any) -> dict[str, Any]:
        result = await self._aquery(
            lambda: self.async_client.search(
                allow_partial_search_results=False, **kwargs
            )
        )
        return dict(result)

    @_handle_opensearch_errors
    def update_alias(
        self,
        alias_name: str,
        new_index_name: str,
        remove_pattern: str | None = None,
    ) -> None:
        actions = []

        if remove_pattern:
            actions.append(
                {
                    "remove": {
                        "index": remove_pattern,
                        "alias": alias_name,
                        "must_exist": False,
                    }
                }
            )

        actions.append({"add": {"index": new_index_name, "alias": alias_name}})

        body = {"actions": actions}
        self.client.indices.update_aliases(body=body)
        logger.info("Updated alias '%s' to point to '%s'", alias_name, new_index_name)
