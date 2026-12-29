# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Bounded exponential-backoff retry of transient backend errors.

The caller says which errors are transient (``is_transient``): the language
model factory's ``is_transient_error`` (``transient_error_predicate``), so
validation, access-denied and other client errors fail fast. The bounds come
from the caller's profile of the ``retry`` section (a ``RetryPolicy``), and
every caller draws its waits with :func:`backoff_delay`.
"""

from __future__ import annotations

import contextlib
import contextvars
import dataclasses
import logging
import random
import re
import threading
import time
from collections import Counter
from collections.abc import Awaitable, Callable, Hashable, Iterator, Mapping, Sequence
from typing import TYPE_CHECKING, Any, TypeVar

from langchain_core.exceptions import OutputParserException

from unified_kg_rag.domain.models.config import ModelPurpose, RetryPolicy
from unified_kg_rag.domain.models.text_unit import TextUnit
from unified_kg_rag.shared import get_logger
from unified_kg_rag.shared.exceptions import (
    LLMContentFilteredError,
    LLMOutputTruncatedError,
    UsageLimitExceededError,
    class_names,
)
from unified_kg_rag.shared.logging import log_failure
from unified_kg_rag.shared.query_stop import (
    abackoff_wait,
    backoff_wait,
    process_stopping,
    raise_if_stopped,
    share_with_waiters,
)
from unified_kg_rag.shared.utils.common import (
    error_code,
    error_name,
    http_status,
    reported_status,
)

if TYPE_CHECKING:
    from unified_kg_rag.adapters.llm.langchain import BatchProcessor

logger = get_logger(__name__)

# Module-level indirection so tests can stub the backoff wait for this module
# only, without catching unrelated threads that call time.sleep.
_sleep = time.sleep
# Backoff jitter is not a security context, but drawing it from the OS
# (CWE-338 scanners flag the seedable module PRNG) costs nothing at retry
# rates and keeps it independent of any random.seed() the caller makes.
_jitter_rng = random.SystemRandom()

T = TypeVar("T")


@dataclasses.dataclass
class _RetryDeadline:
    """The time.monotonic() past which no retry starts (None: no deadline),
    and what sets it, as the give-up warning names it. A window's
    (``retry_deadline(window=True)``) is in force only while ``open``; after
    it, its enclosing deadline is (``outer``)."""

    at: float | None
    name: str
    outer: _RetryDeadline | None = None
    open: bool = True


# The deadline of the query a call is made for (GraphRAGChain sets it). A
# context variable, so it reaches the worker threads LangChain and
# asyncio.to_thread run the blocking model calls on; None outside a query.
_RETRY_DEADLINE: contextvars.ContextVar[_RetryDeadline | None] = contextvars.ContextVar(
    "kg_rag_retry_deadline", default=None
)


@contextlib.contextmanager
def retry_deadline(
    deadline: float | None,
    name: str = "the query deadline",
    *,
    window: bool = False,
) -> Iterator[None]:
    """No transient retry starts past ``deadline`` (``time.monotonic()``)
    in this context: a call abandoned by a timed-out query does not keep
    re-sending its request from a worker thread, which still holds the
    deadline after the block. ``name`` says what set it (a retry given up
    for it names it).

    A ``window`` (a stream's first-chunk window) bounds only the block: once
    it ends, the enclosing deadline applies again, in a context copied while
    it ran as well (LangChain drives a stream in a copy of the context its
    first chunk was asked for in), so a retry after the window is not
    refused for it."""
    record = _RetryDeadline(
        deadline, name, outer=_RETRY_DEADLINE.get() if window else None
    )
    token = _RETRY_DEADLINE.set(record)
    try:
        yield
    finally:
        record.open = not window
        _RETRY_DEADLINE.reset(token)


def _deadline_in_force() -> _RetryDeadline | None:
    record = _RETRY_DEADLINE.get()
    while record is not None and not record.open:
        record = record.outer
    return record


def current_deadline() -> float | None:
    """The ``time.monotonic()`` deadline of the query in progress
    (``retry_deadline``), or ``None`` outside one or without a deadline:
    a strategy with optional rounds (``iterative``) starts none it cannot
    finish."""
    record = _deadline_in_force()
    return None if record is None else record.at


class _WaitersDeadline:
    """The retry deadline of a call several queries share
    (``shared.query_stop.SharedContext``): the latest deadline of the
    waiters still holding it (none when one of them has none), so a query
    with a short deadline does not give up a call a query with a longer one
    still waits for; a waiter whose reader stopped no longer holds it. The
    call is bounded by its retry policy's own budget either way."""

    def __init__(self) -> None:
        self._record = _RetryDeadline(None, "the query deadline")
        self._held: dict[object, tuple[float | None, str]] = {}

    def bind(self) -> None:
        _RETRY_DEADLINE.set(self._record)

    def join(self) -> object:
        seat = object()
        record = _deadline_in_force()
        self._held[seat] = (None, "") if record is None else (record.at, record.name)
        self._update()
        return seat

    def leave(self, seat: Hashable, *, stopped: bool) -> None:
        if stopped:
            self._held.pop(seat, None)
            self._update()

    def _update(self) -> None:
        if not self._held:
            return
        held = self._held.values()
        if any(at is None for at, _ in held):
            self._record.at = None
            return
        self._record.at, self._record.name = max(held, key=lambda h: h[0] or 0.0)


share_with_waiters(_WaitersDeadline)


TransientErrorPredicate = Callable[[BaseException], bool]
ItemErrorPredicate = Callable[[BaseException], bool]

# HTTP statuses that resolve on their own: request timeout, rate limit, 5xx.
_TRANSIENT_HTTP_STATUSES = frozenset({408, 429})


def transient_http_status(status: int) -> bool:
    """Whether an HTTP ``status`` resolves on its own (408, 429, 5xx): the
    one rule of the local model servers' retries (``looks_transient``) and
    of the errors every call repeats (``store_errors``: any other 4xx)."""
    return status in _TRANSIENT_HTTP_STATUSES or 500 <= status < 600


# Failures without a status of the clients the local providers use, matched
# by class name so this module imports none of them: httpx's TransportError
# (connect/read/write/pool timeouts, refused or dropped connections), the
# OpenAI client's APIConnectionError (and its APITimeoutError subclass), and
# LangChain's ModelAPIError: a server failure, which langchain-openai also reads
# from an error event inside a stream, answered with HTTP 200.
_TRANSIENT_ERROR_NAMES = frozenset(
    {"TransportError", "APIConnectionError", "ModelAPIError"}
)


def looks_transient(exc: BaseException) -> bool:
    """Whether ``exc`` looks like a failure a new attempt can get past.

    Network errors and timeouts (the built-in ones, httpx's and the OpenAI
    client's), a server failure reported inside a stream (LangChain's
    ``ModelAPIError``), and HTTP 408/429/5xx responses — read from ``status_code``
    (``openai.APIStatusError``, ``ollama.ResponseError``) or
    ``response.status_code`` (``httpx.HTTPStatusError``). Any other error,
    including a 4xx such as an unknown model, fails fast.
    """
    if isinstance(exc, ConnectionError | TimeoutError):
        return True
    status = http_status(exc)
    if status is not None:
        return transient_http_status(status)
    return bool(class_names(exc) & _TRANSIENT_ERROR_NAMES)


# HTTP statuses of a request the server rejects for what it carries.
_ITEM_HTTP_STATUSES = frozenset({400, 413, 422})
# Rejections of the request's settings, not its text, by an OpenAI-compatible
# server or Ollama: they fail every item alike. A context-length rejection
# counts the requested completion (``max_tokens``) with the prompt ("you
# requested N tokens"), not the prompt alone ("your messages resulted in").
_CONFIGURATION_MESSAGE = re.compile(
    r"invalid model|model\W.{0,80}not (found|exist)|model_not_found|not supported"
    r"|unsupported|does not support|not permitted|unknown (parameter|field|argument)"
    r"|unrecognized|extra (inputs|fields)|extraneous key|cannot both"
    r"|max_(completion_)?tokens.{0,3} is too large|max_tokens\W{0,3}\d+ ?>"
    r"|context length is \d+ tokens\W+however, you requested|api.?key|quota",
    re.IGNORECASE,
)


def rejects_request(exc: BaseException) -> bool:
    """Whether the server rejected the request for what it carries: HTTP
    400/413/422 (``status_code`` or ``response.status_code``). The local
    embedding factories' ``is_item_error``: an embedding request carries
    only its texts, so a rejection of the model or a setting fails every
    text alike, which the indexer tells apart with a known-good text
    (``OpenSearchIndexer._batch_embed``)."""
    return http_status(exc) in _ITEM_HTTP_STATUSES


def looks_like_item_error(exc: BaseException) -> bool:
    """Whether the server rejected the item's own request
    (:func:`rejects_request`) other than a rejection of the model or its
    settings (an unknown model, an unsupported parameter, a completion
    budget over the context), which fails every item alike. The local
    language-model factories' ``is_item_error``, and the classifier of a
    factory without one. The OpenAI client's error may name the reason in
    its ``body`` alone (an error code, a body without a ``message``)."""
    said = f"{exc} {getattr(exc, 'body', None) or ''}"
    return rejects_request(exc) and not _CONFIGURATION_MESSAGE.search(said)


def item_error_predicate(factory: object) -> ItemErrorPredicate:
    """Whether a batch item's last error was the item's own failure, which
    ``indexing.max_document_failures`` counts against its document.

    Positive only: a response that does not parse (``OutputParserException``)
    or was cut off or filtered (``LLMOutputTruncatedError``, and its
    ``LLMContentFilteredError``), or an error the factory's
    ``is_item_error`` names (a request the model rejects for its content),
    else :func:`looks_like_item_error`, so a custom backend's HTTP 400/413/422
    counts without naming its error types. Any other error (throttling, 5xx,
    timeouts, connections, credentials, quotas, a bug) says nothing about the
    item and counts for none.
    """
    hook: ItemErrorPredicate | None = getattr(factory, "is_item_error", None)
    named = hook if hook is not None else looks_like_item_error

    def is_item_error(exc: BaseException) -> bool:
        if isinstance(exc, OutputParserException | LLMOutputTruncatedError):
            return True
        return isinstance(exc, Exception) and named(exc)

    return is_item_error


def _cause(exc: BaseException) -> tuple[str, str, int | None]:
    """What tells one cause of a failed item from another: output that does
    not parse or was cut off is one kind, a response the provider's content
    filter stopped another, any other error its type, error code and HTTP
    status. Not the message: a server's message can carry each request's
    own figures (an OpenAI-compatible context-length rejection names the
    request's token counts)."""
    if isinstance(exc, LLMContentFilteredError):
        return "content_filtered", "", None
    if isinstance(exc, OutputParserException | LLMOutputTruncatedError):
        return "output", "", None
    return type(exc).__name__, error_code(exc), reported_status(exc)


class FailureLedger:
    """The errors one ingestion stage's model calls finally failed with
    (after their retries), and whether a known-good request failed alike.

    A stage that failed because its items did (a critical stage that
    produced nothing) said only "check the stage configuration", although
    its batch knew why. The stage opens one (:func:`failure_ledger`), the
    batch processor records each item's last error (from its worker threads
    too: the ledger is in the context they copy) and
    :func:`item_failed_indices` marks a known-good request that failed; the
    stage then fails with the dominant cause (:meth:`dominant`).

    It keeps a count per cause and the first error of each, not every
    error: an outage across a large stage would otherwise hold a traceback
    per item.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._counts: Counter[tuple[str, str, int | None]] = Counter()
        self._first: dict[tuple[str, str, int | None], BaseException] = {}
        self.model_failed = False

    def record(self, error: BaseException) -> None:
        cause = _cause(error)
        with self._lock:
            self._counts[cause] += 1
            self._first.setdefault(cause, error)

    @property
    def failures(self) -> int:
        """The failed calls recorded."""
        with self._lock:
            return sum(self._counts.values())

    def dominant(self) -> BaseException | None:
        """The first error of the most frequent cause (:func:`_cause`; the
        first recorded of equally frequent ones), or ``None`` when no call
        failed."""
        found = self.dominant_count()
        return found[0] if found is not None else None

    def dominant_count(self) -> tuple[BaseException, int] | None:
        """:meth:`dominant` and how many calls failed of its cause."""
        with self._lock:
            if not self._counts:
                return None
            # most_common keeps the first-recorded order among ties.
            cause, count = self._counts.most_common(1)[0]
            return self._first[cause], count


def describe_cause(error: BaseException) -> str:
    """Log-safe name of an error's cause (:func:`_cause`): output that does
    not parse or was cut off, a response the content filter stopped, else
    :func:`error_name` (its type, error code and HTTP status: ``ClientError
    ThrottlingException, HTTP 429``), never its message, which may quote the
    request's text."""
    if _cause(error)[0] == "content_filtered":
        return "responses the provider's content filter stopped"
    if _cause(error)[0] == "output":
        return "output that does not parse or was cut off"
    return error_name(error)


_LEDGER: contextvars.ContextVar[FailureLedger | None] = contextvars.ContextVar(
    "unified_kg_rag_failure_ledger", default=None
)


@contextlib.contextmanager
def failure_ledger() -> Iterator[FailureLedger]:
    """Record the failed model calls made inside the block (a stage's)."""
    ledger = FailureLedger()
    token = _LEDGER.set(ledger)
    try:
        yield ledger
    finally:
        _LEDGER.reset(token)


def record_failure(error: BaseException) -> None:
    """Record a call's final error in the open ledger (none: a no-op)."""
    if (ledger := _LEDGER.get()) is not None:
        ledger.record(error)


# The text of the known-good request (``known_good_unit``): short, neutral,
# and naming two entities and a relationship, so every extraction prompt
# has something to answer.
_KNOWN_GOOD_TEXT = "Vendor Corp and Buyer Ltd signed a supply agreement in 2020."


def known_good_unit() -> TextUnit:
    """The text unit of the known-good request :func:`item_failed_indices`
    sends when every item failed alike."""
    return TextUnit.model_validate(
        {"id": "known-good-request", "text": _KNOWN_GOOD_TEXT, "document_ids": []}
    )


def item_failed_indices(
    errors: Mapping[int, BaseException],
    units: Sequence[TextUnit],
    is_item_error: ItemErrorPredicate,
    task: str,
    batch_processor: BatchProcessor,
    prepare_inputs: Callable[[list[Any]], list[dict[str, Any]]],
    invoke: Callable[[dict[str, Any]], Any],
    *,
    counted: bool = True,
    known_good: Any = None,
) -> list[int]:
    """The indices, of the batch of ``units``, whose ``errors`` count
    against their document (``is_item_error``).

    When every item failed and its item errors are of one cause
    (:func:`_cause`: alike in type, error code and HTTP status, or all output
    that does not parse or was cut off; an error that is not an item's own,
    a throttled or timed-out call, says nothing of the others and is left
    out), that is either one cause, the model or a setting
    (a server-side output cap, say), or each document's own. Output errors
    on the units of more than one document count, without a known-good
    request: one is short, so it cannot tell a server-side output cap from
    output of each document's own, and a batch that always fails must not
    stop every run with its deletions. Each run they fail counts once
    toward ``indexing.max_document_failures``, as an error of their own
    does. Otherwise one known-good request
    (:func:`known_good_unit`, made by ``prepare_inputs`` and ``invoke``
    through ``batch_processor``, as the items were) decides: failed too,
    none is counted; answered, the errors are counted. For output errors
    the answer must also parse; for a rejection, being answered is enough.
    ``counted=False`` (claims, which are optional) only words the warnings
    so: their documents are indexed without them, counted for none.
    ``known_good`` is the item of that request when the items are not text
    units (a community report's input; ``units`` then carry each item's
    documents), else :func:`known_good_unit`.

    The request is neither served from nor stored in the run's LLM response
    cache (``uncached_responses``): a response an earlier run cached for it
    would pass for a model that now rejects the setting, and the cache's
    segments stay what the documents' requests made them.
    """
    own = {idx: error for idx, error in sorted(errors.items()) if is_item_error(error)}
    outcome = (
        "counted against their documents"
        if counted
        else "their documents are indexed without them, counted for none"
    )
    first = next(iter(own.values()), None)
    if (
        first is not None
        and len(errors) == len(units)
        and len({_cause(error) for error in own.values()}) == 1
    ):
        documents = {d for idx in own for d in units[idx].document_ids or []}
        if _cause(first)[0] == "output" and len(documents) > 1:
            log_failure(
                logger,
                logging.WARNING,
                "%s: the output of every item of %d documents failed alike, "
                "possibly under a model or server output cap: taken for an "
                "error of each document's own, %s (%s)",
                task,
                len(documents),
                outcome,
                error=first,
            )
            return list(own)
        # Imported here: the cache module imports the chain factory, which
        # imports this one.
        from unified_kg_rag.adapters.llm.response_cache import uncached_responses

        with uncached_responses():
            passed = batch_processor.answered(
                known_good if known_good is not None else known_good_unit(),
                prepare_inputs,
                invoke,
                f"{task} (known-good request)",
                parsed=_cause(first)[0] == "output",
            )
        if not passed:
            log_failure(
                logger,
                logging.WARNING,
                "%s: every item and a known-good request failed alike: taken "
                "for a model or configuration failure, counted against no "
                "document (%s)",
                task,
                error=first,
            )
            if (ledger := _LEDGER.get()) is not None:
                ledger.model_failed = True
            return []
        log_failure(
            logger,
            logging.WARNING,
            "%s: every item failed alike but a known-good request was "
            "answered: %s (%s)",
            task,
            outcome,
            error=first,
        )
    return list(own)


def transient_error_predicate(factory: object) -> TransientErrorPredicate:
    """The transient-error classifier of a language-model ``factory``.

    The factory's ``is_transient_error`` when it defines one (the Bedrock
    factory classifies botocore errors, the local ones call
    :func:`looks_transient`), else :func:`looks_transient`, so a custom
    backend's network failures are retried without naming its error types.
    """
    predicate: TransientErrorPredicate | None = getattr(
        factory, "is_transient_error", None
    )
    return predicate if predicate is not None else looks_transient


# The call timeout of an ingestion item whose factory names no request
# timeout (``call_timeout_for``): the one every factory had before it was
# derived from the factory's client.
DEFAULT_CALL_TIMEOUT_SECONDS = 300.0


def call_timeout_for(
    factory: object, purpose: ModelPurpose = ModelPurpose.INGESTION
) -> float:
    """The wall-clock timeout of one batch item's call (``BatchProcessor.
    call_timeout_seconds``) to a language-model ``factory``'s models built
    for ``purpose``: the factory's ``request_timeout_seconds(purpose)``, its
    client's own timeout of one request (the Bedrock factory's read timeout,
    a local one's ``providers.llm.timeout_seconds``), else
    :data:`DEFAULT_CALL_TIMEOUT_SECONDS`.

    One limit for both: a lower call timeout abandoned calls a slow local
    server was still generating (the client kept waiting, the server kept
    working) and sent them again beside it. Equal, the call timeout fires
    first (it starts before the request is sent) and the request in flight
    ends at the client's timeout moments later; its client sends no resend
    for an abandoned call (``BatchProcessor._run_with_timeout``)."""
    hook: Callable[[ModelPurpose], float] | None = getattr(
        factory, "request_timeout_seconds", None
    )
    return float(hook(purpose)) if hook is not None else DEFAULT_CALL_TIMEOUT_SECONDS


def never_retried(exc: BaseException) -> bool:
    """Whether ``exc`` is one no caller retries, whatever its predicate says:
    a call the usage limits refused (``UsageLimitExceededError``, an
    ``OptionalCallSkipped`` too), which a new attempt is refused again."""
    return isinstance(exc, UsageLimitExceededError)


def backoff_delay(retry: int, policy: RetryPolicy) -> float:
    """The wait before retry ``retry`` (1-based) under ``policy``: the one
    backoff of every retrying caller.

    The ceiling doubles per retry (:meth:`RetryPolicy.ceiling`); the wait is
    drawn from ``[ceiling/2, ceiling]`` (``equal`` jitter), ``[0, ceiling]``
    (``full``) or is the ceiling (``none``), so retries from concurrent
    workers spread out while still backing off.
    """
    ceiling = policy.ceiling(retry)
    if policy.jitter == "none":
        return ceiling
    floor = ceiling / 2 if policy.jitter == "equal" else 0.0
    return floor + _jitter_rng.uniform(0, ceiling - floor)


def past_budget(policy: RetryPolicy, started_at: float, delay: float) -> bool:
    """Whether a wait of ``delay`` now would cross ``policy``'s wall-clock
    budget (``max_total_seconds``) of a call started at ``started_at``
    (``time.monotonic``)."""
    budget = policy.max_total_seconds
    return budget is not None and time.monotonic() - started_at + delay > budget


def retry_wait(
    policy: RetryPolicy, retry: int, started_at: float, *, delay: float | None = None
) -> float | None:
    """The wait before retry ``retry`` (1-based) of a call started at
    ``started_at`` (``time.monotonic``) under ``policy``, or None when no
    retry is left: its attempts are spent, or the wait would cross its
    budget. ``delay`` is the wait when it is not the backoff (a batch item
    whose output did not parse is asked again at once). The one schedule of
    every retry loop of its own (the batch items, the indexers, the bulk
    resends, the registry batches)."""
    if retry >= policy.max_attempts:
        return None
    if delay is None:
        delay = backoff_delay(retry, policy)
    return None if past_budget(policy, started_at, delay) else delay


def next_transient_retry_delay(
    exc: BaseException,
    *,
    is_transient: TransientErrorPredicate,
    operation: str,
    attempt: int,
    started_at: float,
    policy: RetryPolicy,
) -> float | None:
    """Return the backoff before the next attempt, or None to give up on ``exc``."""
    if never_retried(exc) or not is_transient(exc) or attempt >= policy.max_attempts:
        return None
    if process_stopping():
        # A signal stops the process (a server drains its requests): a new
        # attempt would be cut by the stop, a model call nobody reads.
        logger.warning(
            "Giving up on '%s' after %s attempts (the process is stopping): %s",
            operation,
            attempt,
            error_name(exc),
        )
        return None
    delay = backoff_delay(attempt, policy)
    deadline = _deadline_in_force()
    # Read once: a shared call's deadline (_WaitersDeadline) changes on the
    # event loop while a worker thread's retry reads it.
    at, name = (None, "") if deadline is None else (deadline.at, deadline.name)
    if at is not None and time.monotonic() + delay >= at:
        logger.warning(
            "Giving up on '%s' after %s attempts (%s is reached): %s",
            operation,
            attempt,
            name,
            error_name(exc),
        )
        return None
    if past_budget(policy, started_at, delay):
        logger.warning(
            "Giving up on '%s' after %s attempts (%.1fs retry budget exhausted): %s",
            operation,
            attempt,
            policy.max_total_seconds,
            error_name(exc),
        )
        return None
    logger.warning(
        "Transient error on '%s' (attempt %s/%s): %s. Retrying in %.1fs",
        operation,
        attempt,
        policy.max_attempts,
        error_name(exc),
        delay,
    )
    return delay


# What decides a retry: the error of attempt ``attempt`` (1-based) of a call
# started at ``started_at`` (``time.monotonic``) -> the wait before the next
# attempt, or None to give up and raise the error.
NextDelay = Callable[[Exception, int, float], float | None]


def call_with_retry(
    func: Callable[[], T],
    *,
    next_delay: NextDelay,
    wait: Callable[[float], object] | None = None,
) -> T:
    """Call ``func`` until it returns or ``next_delay`` gives up: the one
    retry loop (the transient retries, the batch items).

    An error ``next_delay`` gives up on is raised unchanged; a stop (a
    ``BaseException`` that is not an ``Exception``) is never retried. No
    attempt starts after the query stopped (``shared.query_stop``), and
    ``wait`` (default :func:`~unified_kg_rag.shared.query_stop.backoff_wait`,
    which ends at the stop with ``asyncio.CancelledError``) waits between
    attempts.
    """
    started_at = time.monotonic()
    attempt = 1
    while True:
        raise_if_stopped()
        try:
            return func()
        except Exception as exc:
            delay = next_delay(exc, attempt, started_at)
            if delay is None:
                raise
            if wait is None:
                backoff_wait(delay, _sleep)
            else:
                wait(delay)
            attempt += 1


async def acall_with_retry(
    func: Callable[[], Awaitable[T]], *, next_delay: NextDelay
) -> T:
    """Async twin of :func:`call_with_retry` (backs off without blocking,
    :func:`~unified_kg_rag.shared.query_stop.abackoff_wait`)."""
    started_at = time.monotonic()
    attempt = 1
    while True:
        raise_if_stopped()
        try:
            return await func()
        except Exception as exc:
            delay = next_delay(exc, attempt, started_at)
            if delay is None:
                raise
            await abackoff_wait(delay)
            attempt += 1


def _transient_delay(
    is_transient: TransientErrorPredicate, operation: str, policy: RetryPolicy
) -> NextDelay:
    def next_delay(exc: Exception, attempt: int, started_at: float) -> float | None:
        return next_transient_retry_delay(
            exc,
            is_transient=is_transient,
            operation=operation,
            attempt=attempt,
            started_at=started_at,
            policy=policy,
        )

    return next_delay


def call_with_transient_retry(
    func: Callable[[], T],
    *,
    is_transient: TransientErrorPredicate,
    operation: str,
    policy: RetryPolicy,
) -> T:
    """Call ``func``, retrying transient errors with bounded backoff.

    Non-transient errors propagate immediately. When attempts or the wall-clock
    budget are exhausted, the last transient error is re-raised unchanged so
    callers' existing error handling keeps working.

    The backoff is a stop point of a stopped query (its reader's stop or
    its deadline, ``shared.query_stop``): no attempt starts after the stop, and a wait
    under way ends at it, raising ``asyncio.CancelledError``.
    """
    return call_with_retry(
        func, next_delay=_transient_delay(is_transient, operation, policy)
    )


async def acall_with_transient_retry(
    func: Callable[[], Awaitable[T]],
    *,
    is_transient: TransientErrorPredicate,
    operation: str,
    policy: RetryPolicy,
) -> T:
    """Async twin of :func:`call_with_transient_retry` (backs off without blocking)."""
    return await acall_with_retry(
        func, next_delay=_transient_delay(is_transient, operation, policy)
    )
