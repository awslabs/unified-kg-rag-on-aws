# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""The sync bridge: GraphRAGChain's synchronous entry points run their
coroutines on one long-lived event loop per chain (:class:`_LoopRunner`,
on a daemon thread), with interrupt and close handling (:class:`_LoopCall`)
and a sync view of an async iterator (:func:`_iterate_async_generator`)."""

import asyncio
import concurrent.futures
import threading
from collections.abc import (
    AsyncIterator,
    Awaitable,
    Callable,
    Coroutine,
    Iterator,
)
from typing import (
    Any,
    Generic,
    TypeVar,
)

from unified_kg_rag.shared import (
    StoreConnectionError,
    get_logger,
)
from unified_kg_rag.shared.utils import (
    configure_event_loop,
)

logger = get_logger(__name__)


_T = TypeVar("_T")


# Upper bound on waiting for retrievers to close on another thread's loop.
TEARDOWN_TIMEOUT_SECONDS = 30.0


class _LoopStoppedError(StoreConnectionError):
    """A sync call was in flight when its chain's loop was stopped."""


class _LoopRunner:
    """One event loop on a daemon thread, started on first use.

    Backs the chain's synchronous entry points: each call submits its
    coroutine to this loop and blocks for the result, so every sync call
    shares one loop (and the clients bound to it) and none needs a loop of
    its own in the calling thread.
    """

    def __init__(self, io_workers: int | None = None) -> None:
        self._io_workers = io_workers
        self._loop: asyncio.AbstractEventLoop | None = None
        self._thread: threading.Thread | None = None
        self._lock = threading.Lock()
        # Calls in flight, and those stop() cancelled (so run() can tell a
        # close from a cancellation inside the call).
        self._pending: set[concurrent.futures.Future[Any]] = set()
        self._stopped: set[concurrent.futures.Future[Any]] = set()

    def _ensure_loop_locked(self) -> asyncio.AbstractEventLoop:
        """The running loop, started first if needed (caller holds the lock)."""
        if self._loop is None:
            loop = asyncio.new_event_loop()
            if self._io_workers is not None:
                configure_event_loop(loop, self._io_workers)
            thread = threading.Thread(
                target=_run_loop, args=(loop,), name="graphrag-chain-loop", daemon=True
            )
            thread.start()
            self._loop, self._thread = loop, thread
        return self._loop

    def run(
        self,
        awaitable: Awaitable[_T],
        on_interrupt: Callable[[], Coroutine[Any, Any, None]] | None = None,
    ) -> _T:
        """Run ``awaitable`` on the loop and block for its result.

        When the wait is interrupted (``Ctrl-C``), whenever that lands (the
        call queued, running or just ended), the interrupt is raised at once
        and the call is cancelled on the loop (see :class:`_LoopCall`).
        ``on_interrupt``, when given, is then run on the loop (not waited
        for) once the call has ended or was closed unrun: the cleanup a call
        cancelled before it started, or one whose result was dropped, cannot
        run itself.

        Raises:
            StoreConnectionError: :meth:`stop` closed the loop while the call
                was in flight (the chain was closed under it).
        """
        # One lock hold from finding (or starting) the loop to registering the
        # call: stop() cannot land in between, so a call is never submitted
        # to a loop that has been stopped (where it would never finish).
        with self._lock:
            try:
                loop = self._ensure_loop_locked()
                if threading.current_thread() is self._thread:
                    raise RuntimeError(
                        "A synchronous GraphRAGChain method was called from the "
                        "chain's own event loop; await the async variant instead."
                    )
            except BaseException:
                # Refused, or no loop to run it on: closed unrun, not reported
                # "never awaited" (the caller's ainvoke()/asearch() coroutine
                # or a stream step).
                _close_unrun(awaitable)
                raise
            # Built only now: its coroutine, left unsubmitted by a raise
            # above, would be reported "never awaited".
            call = _LoopCall(awaitable, on_interrupt)
            future = asyncio.run_coroutine_threadsafe(call.run(), loop)
            self._pending.add(future)
        try:
            return future.result()
        except concurrent.futures.CancelledError:
            if future in self._stopped:
                raise _LoopStoppedError(
                    "GraphRAGChain was closed while this call was in flight"
                ) from None
            raise
        except BaseException as e:
            if not _outcome_of(future, e):
                # Interrupted (Ctrl-C) while it waits or as it returns: the
                # interrupt is raised at once, the call cancelled on the loop
                # (not left running there) and cleaned up there. Not only
                # while the call is pending: a result it already produced is
                # dropped all the same. The cleanup is submitted even if a
                # second interrupt lands in the cancel.
                try:
                    future.cancel()
                finally:
                    self._submit(call.after_interrupt())
            raise
        finally:
            with self._lock:
                self._pending.discard(future)
                self._stopped.discard(future)

    def _submit(self, coroutine: Coroutine[Any, Any, None]) -> None:
        """Run ``coroutine`` on the loop without waiting for it; closed
        unrun when the loop has stopped (its tasks were cancelled then)."""
        with self._lock:
            loop = self._loop
            if loop is not None:
                asyncio.run_coroutine_threadsafe(coroutine, loop)
                return
        coroutine.close()

    def stop(self) -> None:
        """Stop and close the loop (idempotent; restarted on next use).

        Calls still in flight are cancelled first: their callers raise
        :class:`StoreConnectionError` instead of waiting forever on a loop
        that no longer runs.
        """
        with self._lock:
            loop, thread = self._loop, self._thread
            self._loop = self._thread = None
            pending, self._pending = self._pending, set()
            self._stopped |= pending
        if loop is None or thread is None:
            return
        # Wakes the waiting callers and cancels their tasks on the loop.
        for future in pending:
            future.cancel()
        if thread is threading.current_thread():
            # Stopping from inside the loop: _run_loop cancels the remaining
            # tasks and closes the loop once run_forever returns.
            loop.call_soon_threadsafe(loop.stop)
            return
        try:
            asyncio.run_coroutine_threadsafe(_cancel_other_tasks(), loop).result(
                timeout=TEARDOWN_TIMEOUT_SECONDS
            )
        except Exception as e:  # noqa: BLE001 - teardown must never raise
            logger.debug("Error cancelling the chain loop's tasks: %s", e)
        loop.call_soon_threadsafe(loop.stop)
        thread.join(timeout=TEARDOWN_TIMEOUT_SECONDS)


def _run_loop(loop: asyncio.AbstractEventLoop) -> None:
    """The loop thread: run ``loop`` until stopped, then end what is left on
    it and close it, as ``asyncio.run`` does. A stop from inside the loop
    returns before the tasks it cancelled have unwound; closing with them
    pending would destroy them mid-flight."""
    try:
        loop.run_forever()
    finally:
        try:
            loop.run_until_complete(_cancel_other_tasks())
            loop.run_until_complete(loop.shutdown_asyncgens())
        except Exception as e:  # noqa: BLE001 - teardown must never raise
            logger.debug("Error ending the chain loop's tasks: %s", e)
        finally:
            loop.close()


async def _cancel_other_tasks() -> None:
    """Cancel every other task on the running loop and wait for them to end."""
    current = asyncio.current_task()
    tasks = [task for task in asyncio.all_tasks() if task is not current]
    for task in tasks:
        # Not twice: a second cancel would interrupt a task's own cleanup.
        if not task.cancelling():
            task.cancel()
    if tasks:
        await asyncio.wait(tasks, timeout=TEARDOWN_TIMEOUT_SECONDS)


def _outcome_of(future: concurrent.futures.Future[Any], error: BaseException) -> bool:
    """Whether ``error`` is the call's own outcome (it raised it on the
    loop), not an interrupt of the caller's wait."""
    return (
        future.done()
        and not future.cancelled()
        and future.exception(timeout=0) is error
    )


def _close_unrun(awaitable: Awaitable[Any]) -> None:
    """Close ``awaitable`` that will never run (a coroutine or a stream step;
    a no-op for one without ``close``, such as a future)."""
    close = getattr(awaitable, "close", None)
    if close is not None:
        close()


class _LoopCall(Generic[_T]):
    """One awaitable run on a :class:`_LoopRunner` loop by a sync caller, and
    its cleanup should that caller be interrupted.

    A call cancelled once it started unwinds on its own (the cancellation is
    raised inside it). A call cancelled before the loop picks it up never
    runs on Python 3.13, whose asyncio then cancels its task before the
    first step (3.11 and 3.12 cancel it after, inside the call): its
    awaitable is left unawaited (a "never awaited" warning), and what it
    would have ended (a stream suspended at its last item, still running its
    query) is left running until the loop stops. :meth:`after_interrupt`
    handles both cases and an interrupt that lands once the call has ended.
    """

    def __init__(
        self,
        awaitable: Awaitable[_T],
        then: Callable[[], Coroutine[Any, Any, None]] | None = None,
    ) -> None:
        self._awaitable = awaitable
        self._then = then
        self._task: asyncio.Task[Any] | None = None
        self._run = self._call()

    def run(self) -> Coroutine[Any, Any, _T]:
        """The call, to run once on the loop."""
        return self._run

    async def _call(self) -> _T:
        self._task = asyncio.current_task()
        return await self._awaitable

    async def after_interrupt(self) -> None:
        """After an interrupt, on the loop: close the call unrun if it never
        started, else cancel it if it still runs and wait for it to end; then
        run ``then``. Each part is a no-op once done, so running it again is
        harmless."""
        # Submitted after the call, so the loop has taken the call by now
        # (asyncio runs the first steps of the two in that order): it
        # started (and runs, is unwinding or ended) or never will.
        if self._task is None:
            # Closed unrun, not "never awaited".
            self._run.close()
            _close_unrun(self._awaitable)
        else:
            # Cancelled by the caller already, unless an interrupt stopped
            # it first; not twice (that would interrupt its own cleanup).
            if not self._task.done() and not self._task.cancelling():
                self._task.cancel()
            await asyncio.wait([self._task])
        if self._then is None:
            return
        try:
            await self._then()
        except Exception as e:  # noqa: BLE001 - nobody waits for this cleanup
            logger.debug("Error cleaning up an interrupted call: %s", e)


async def _aclose_iterator(agen: AsyncIterator[Any]) -> None:
    """Close ``agen`` (a no-op once it ended, or without ``aclose``)."""
    aclose = getattr(agen, "aclose", None)
    if aclose is not None:
        await aclose()


def _iterate_async_generator(
    agen: AsyncIterator[_T], runner: _LoopRunner | None = None
) -> Iterator[_T]:
    """Consume an async iterator from sync code, one item at a time.

    Each step runs on ``runner``'s loop (a private one when omitted), so it
    never collides with an event loop already running in the caller's thread.
    Closing the returned iterator early (``break``) closes the async iterator
    on that loop.
    """
    owned = runner is None
    loop_runner = runner if runner is not None else _LoopRunner()

    def close() -> Coroutine[Any, Any, None]:
        return _aclose_iterator(agen)

    stopped = False
    try:
        while True:
            try:
                item = loop_runner.run(agen.__anext__(), on_interrupt=close)
            except StopAsyncIteration:
                return
            except BaseException:
                # The step ended the iterator: it raised from inside it, or
                # it was cancelled (the chain closed, an interrupt), which
                # ends the iterator as the step unwinds; an interrupt also
                # closes it on the loop once the step has ended, as the step
                # may have been cancelled before it started, or have ended
                # with an item now dropped. An aclose here would only
                # restart a stopped loop, or find the step still running.
                stopped = True
                raise
            yield item
    finally:
        try:
            if not stopped:
                # An interrupted close is closed again on the loop (the
                # first may have been cancelled before it started).
                loop_runner.run(close(), on_interrupt=close)
        finally:
            if owned:
                loop_runner.stop()
