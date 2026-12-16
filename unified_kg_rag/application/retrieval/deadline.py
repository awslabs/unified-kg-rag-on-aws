# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""A query's deadline (``search.query_timeout_seconds``, lowered by a
caller's: :func:`caller_deadline`) and the scope that enforces it on the
query's tasks (:class:`_QueryDeadline`, :class:`_DeadlineScope`)."""

import asyncio
import contextlib
import contextvars
import functools
import time
from collections.abc import (
    Iterator,
)
from contextlib import AbstractContextManager, contextmanager, nullcontext
from typing import (
    Any,
)

from unified_kg_rag.adapters.llm.retry import (
    retry_deadline,
)
from unified_kg_rag.shared import (
    QueryTimeoutError,
    get_logger,
    usage,
)
from unified_kg_rag.shared.query_stop import (
    QueryStop,
    StopCause,
    blank_in_shared_calls,
    window_stop_scope,
)

logger = get_logger(__name__)


# An absolute deadline (``time.monotonic()``) a caller set for the queries it
# runs, the setting it came from and its configured seconds, if stated
# (``caller_deadline``): a query's own deadline is never later.
_CALLER_DEADLINE: contextvars.ContextVar[tuple[float, str, float | None] | None] = (
    contextvars.ContextVar("kg_rag_caller_deadline", default=None)
)
blank_in_shared_calls(_CALLER_DEADLINE)


@contextlib.contextmanager
def caller_deadline(
    at: float | None,
    setting: str = "the caller's deadline",
    seconds: float | None = None,
) -> Iterator[None]:
    """Queries started in this context end by ``at`` (``time.monotonic()``),
    if it comes before their own ``search.query_timeout_seconds``; a query
    timed out by it names ``setting`` (the caller's setting it came from)
    and ``seconds``, the deadline that setting configures (without it, the
    time the query had left of it when it started).

    A surface that bounds a whole call (the MCP server: the wait for a call
    slot and the query under one deadline) passes its deadline here, so the
    chain's own timeout fires first and the query is recorded as a timed-out
    one (metrics, ids, the span's ``error_class``) instead of being cancelled
    from outside unrecorded.
    """
    token = _CALLER_DEADLINE.set(None if at is None else (at, setting, seconds))
    try:
        yield
    finally:
        _CALLER_DEADLINE.reset(token)


def deadline_text(seconds: float) -> str:
    """``seconds`` as a timeout message states it: to the hundredth, one
    under 5 ms to its first digit (``0.001``, not ``0``)."""
    return f"{round(seconds, 2) or float(f'{seconds:.1g}'):g}"


class _QueryDeadline:
    """The deadline of one query (``search.query_timeout_seconds``), fixed
    when the query starts; ``None`` seconds is no deadline. A caller's
    earlier deadline (:func:`caller_deadline`) wins.

    ``async with`` it bounds the awaits inside to the time left: past it the
    query's stop is set and its task cancelled (and, through
    ``gather_or_cancel``, the calls it fans out), as at its reader's stop
    (:class:`_DeadlineScope`), and :class:`QueryTimeoutError` is raised. No
    transient retry starts past it either, on worker threads too
    (``retry_deadline``). Inside it a streamed answer bounds the wait for its
    first chunk (:func:`_first_chunk_window`).
    """

    def __init__(self, seconds: float | None) -> None:
        self.seconds = seconds
        self.setting = "search.query_timeout_seconds"
        # The deadline a timeout states: the setting's seconds.
        self.stated = seconds
        now = self.started = time.monotonic()
        self.at = None if seconds is None else now + seconds
        caller = _CALLER_DEADLINE.get()
        if caller is not None and (self.at is None or caller[0] < self.at):
            # The query's budget is the time its caller left it (after a
            # wait for a call slot), not the setting; a timeout states the
            # caller's configured deadline when it gave one, else that time.
            self.at, self.setting, stated = caller
            self.seconds = max(0.0, self.at - now)
            self.stated = self.seconds if stated is None else stated
        self._scope: _DeadlineScope | None = None

    def time_left(self) -> float | None:
        """Seconds left until the deadline (``None``: no deadline)."""
        return None if self.at is None else max(0.0, self.at - time.monotonic())

    def passed(self) -> bool:
        """Whether the deadline has passed (never without one)."""
        return self.at is not None and time.monotonic() >= self.at

    def lower_to(self, seconds: float | None, setting: str) -> None:
        """End the query ``seconds`` after it started, if that comes before
        its deadline (a query's own ``limits.deadline_seconds``, known once
        it is admitted); ``setting`` then names the limit when it passes."""
        if seconds is None:
            return
        at = self.started + seconds
        if self.at is None or at < self.at:
            self.at, self.seconds, self.setting = at, seconds, setting
            self.stated = seconds

    def scope(self) -> "_DeadlineScope":
        """A scope bounded by the deadline."""
        return _DeadlineScope(self)

    async def __aenter__(self) -> None:
        self._scope = self.scope()
        await self._scope.__aenter__()

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: Any,
    ) -> None:
        scope, self._scope = self._scope, None
        if scope is not None:
            await scope.__aexit__(exc_type, exc, tb)


class _DeadlineScope:
    """One ``async with`` window of a :class:`_QueryDeadline`.

    Its deadline ends the query as its reader's stop does, through the
    query's stop (``shared.query_stop``): when it passes, the window's stop
    is set (``StopCause.DEADLINE``), then its task is cancelled, in the same
    turn. The cancellation ends the awaits in flight; the stop reaches the
    rest: the query's worker threads (their retries and the model clients'
    requests), the calls it shares (it leaves them, as it leaves them at its
    reader's stop), and a cancellation a layer under it loses (anyio's
    ``connect_tcp``, 3.11's ``asyncio.wait_for``: ``shared.query_stop.wait_ended``), which its
    next stop point (a model request, an answer chunk, an event, a retry
    wait) raises again, so the query cannot outlive its deadline past that
    stop point. Either way it ends with :class:`QueryTimeoutError`.
    """

    def __init__(self, deadline: _QueryDeadline) -> None:
        self._deadline = deadline
        self._timeout: asyncio.Timeout | None = None
        self._retry_scope: AbstractContextManager[None] | None = None
        self._stop_scope: AbstractContextManager[QueryStop] | None = None
        self._stop: QueryStop | None = None
        # Sets the stop when the timer fires (_arm_stop).
        self._stop_handle: asyncio.Handle | None = None
        self._window: contextvars.Token[_DeadlineScope | None] | None = None
        # The first-chunk limit in force (first_chunk_within), else None.
        self._first_chunk_seconds: float | None = None

    async def __aenter__(self) -> None:
        self._window = _DEADLINE_SCOPE.set(self)
        at = self._deadline.at
        if at is None:
            return
        self._retry_scope = retry_deadline(at)
        self._retry_scope.__enter__()
        self._stop_scope = window_stop_scope()
        self._stop = self._stop_scope.__enter__()
        self._timeout = asyncio.timeout(max(0.0, at - time.monotonic()))
        await self._timeout.__aenter__()
        self._arm_stop()

    def _reschedule(self, when: float) -> None:
        """Move the timer to loop time ``when``, the stop with it: the scope
        moves its timer only through here."""
        assert self._timeout is not None
        self._timeout.reschedule(when)
        self._arm_stop()

    def _arm_stop(self) -> None:
        """Set the stop when the timer fires: at the timer's time, scheduled
        right after it (a time already past with ``call_soon``, as the
        timer's ``reschedule`` does), so both run in the same turn, before
        the task sees the cancellation."""
        assert self._timeout is not None and self._stop is not None
        if self._stop_handle is not None:
            self._stop_handle.cancel()
        when = self._timeout.when()
        assert when is not None
        loop = asyncio.get_running_loop()
        stop = functools.partial(self._stop.set, StopCause.DEADLINE)
        self._stop_handle = (
            loop.call_soon(stop) if when <= loop.time() else loop.call_at(when, stop)
        )

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: Any,
    ) -> None:
        timeout, self._timeout = self._timeout, None
        retry_scope, self._retry_scope = self._retry_scope, None
        stop_scope, self._stop_scope = self._stop_scope, None
        stop_handle, self._stop_handle = self._stop_handle, None
        window, self._window = self._window, None
        if stop_handle is not None and not (timeout and timeout.expired()):
            stop_handle.cancel()
        if window is not None:
            _DEADLINE_SCOPE.reset(window)
        if stop_scope is not None:
            stop_scope.__exit__(None, None, None)
        if retry_scope is not None:
            retry_scope.__exit__(None, None, None)
        if timeout is None:
            return
        try:
            await timeout.__aexit__(exc_type, exc, tb)
        except TimeoutError as e:
            if not timeout.expired():
                raise
            raise self._expired() from e
        if isinstance(exc, Exception) and timeout.expired():
            # The cancellation came back as another error (a layer that
            # turned it into its own): still the deadline's doing.
            raise self._expired() from exc

    @contextmanager
    def first_chunk_within(self, seconds: float) -> Iterator[None]:
        """Bound the block (a stream's wait for its first chunk) to
        ``seconds`` too: the deadline moves up while it runs, when that is
        earlier, and back after it. No transient retry starts in it that
        could not end by then either (``retry_deadline``): the model's error
        is raised, not a first-chunk timeout after a backoff."""
        timeout, at = self._timeout, self._deadline.at
        now = time.monotonic()
        if timeout is None or at is None or now + seconds >= at:
            yield
            return
        loop = asyncio.get_running_loop()
        self._reschedule(loop.time() + seconds)
        self._first_chunk_seconds = seconds
        try:
            with retry_deadline(
                now + seconds,
                "the answer stream's first-chunk window "
                "(search.model_timeout_seconds)",
                window=True,
            ):
                yield
        finally:
            if not timeout.expired():
                self._first_chunk_seconds = None
                self._reschedule(loop.time() + max(0.0, at - time.monotonic()))

    def _expired(self) -> QueryTimeoutError:
        if self._first_chunk_seconds is not None:
            limit: float | None = self._first_chunk_seconds
            stated = limit
            setting = "search.model_timeout_seconds"
            what = "The answer stream sent no first chunk"
        else:
            limit = self._deadline.seconds
            stated = self._deadline.stated
            setting = self._deadline.setting
            what = "The query did not finish"
        assert limit is not None
        message = (
            f"{what} within {deadline_text(limit if stated is None else stated)} s"
        )
        throttled = _throttled_requests()
        logger.warning(
            "%s (%s); cancelled its calls in flight%s",
            message,
            setting,
            _throttled_note(throttled),
        )
        return QueryTimeoutError(
            f"{message} ({setting}); its calls in flight were cancelled"
            f"{_throttled_note(throttled)}",
            timeout_seconds=limit,
        )


def _throttled_requests() -> int:
    """The requests the provider throttled so far in the query's usage
    scope (``throttled_requests``), 0 outside one."""
    meter = usage.current_meter()
    if meter is None:
        return 0
    return int(meter.snapshot().get("throttled_requests") or 0)


def _throttled_note(throttled: int) -> str:
    """What a passed deadline adds when the provider throttled the query's
    requests: the backoff of those retries spent the time, so the cause is
    the model's capacity (as ``resource_exhausted`` names it once the
    retries end first), not a slow store or model."""
    if not throttled:
        return ""
    return (
        f", after {throttled} throttled model request"
        f"{'' if throttled == 1 else 's'} (retry later, lower "
        "search.max_concurrency, or raise the model's quota)"
    )


# The deadline scope of the query running in this context (None outside
# one).
_DEADLINE_SCOPE: contextvars.ContextVar[_DeadlineScope | None] = contextvars.ContextVar(
    "kg_rag_deadline_scope", default=None
)
blank_in_shared_calls(_DEADLINE_SCOPE)


def _first_chunk_window(seconds: float | None) -> AbstractContextManager[None]:
    """The first-chunk bound of a stream (``_DeadlineScope.
    first_chunk_within``) under the query's deadline; none without one."""
    scope = _DEADLINE_SCOPE.get()
    if scope is None or seconds is None:
        return nullcontext()
    return scope.first_chunk_within(seconds)
