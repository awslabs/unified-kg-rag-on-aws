# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Closing a chain's cached retrievers: on their own event loop while it
runs, else by their blocking closes on daemon threads
(:class:`_BackgroundCloses`), and for a chain dropped unclosed, from its
garbage-collection finalizer through one worker (:func:`_release_collected`)."""

import asyncio
import queue
import threading
import time
from collections.abc import (
    Collection,
)
from typing import (
    Any,
)

from unified_kg_rag.adapters.retrieval.base import (
    BaseGraphRAGRetriever,
    BaseSearchStrategy,
)
from unified_kg_rag.application.retrieval import sync_bridge
from unified_kg_rag.application.retrieval.sync_bridge import _LoopRunner
from unified_kg_rag.shared import (
    get_logger,
)

logger = get_logger(__name__)


def _close_retrievers(retrievers: list[BaseGraphRAGRetriever]) -> None:
    """Call each retriever's synchronous ``close`` (best-effort, never raises)."""
    for retriever in retrievers:
        close = getattr(retriever, "close", None)
        if close is None:
            continue
        try:
            close()
        except Exception as e:  # noqa: BLE001 - teardown must never raise
            logger.debug("Error closing retriever %r: %s", retriever, e)


class _BackgroundCloses:
    """One chain's retriever closes running on daemon threads.

    Per chain rather than process-wide, so closing (or collecting) one chain
    waits only for its own closes, never for another chain's slow ones.
    """

    def __init__(self) -> None:
        self._workers: set[threading.Thread] = set()
        self._lock = threading.Lock()

    def start(self, retrievers: list[BaseGraphRAGRetriever]) -> threading.Thread:
        """Start the synchronous closes of ``retrievers`` on a daemon thread."""

        def run() -> None:
            try:
                _close_retrievers(retrievers)
            finally:
                with self._lock:
                    self._workers.discard(threading.current_thread())

        worker = threading.Thread(
            target=run, name="kg-rag-retriever-close", daemon=True
        )
        # Registered and started under one lock hold, so join() never sees a
        # worker that is not yet started (joining one raises RuntimeError).
        with self._lock:
            self._workers.add(worker)
            try:
                worker.start()
            except BaseException:
                self._workers.discard(worker)
                raise
        return worker

    def join(self, timeout: float = sync_bridge.TEARDOWN_TIMEOUT_SECONDS) -> None:
        """Wait, up to ``timeout`` in all, for these closes to finish."""
        deadline = time.monotonic() + timeout
        with self._lock:
            workers = list(self._workers)
        for worker in workers:
            if worker is threading.current_thread():
                continue
            worker.join(timeout=max(0.0, deadline - time.monotonic()))


async def _aclose_retrievers(retrievers: list[BaseGraphRAGRetriever]) -> None:
    for retriever in retrievers:
        aclose = getattr(retriever, "aclose", None)
        if aclose is None:
            continue
        try:
            await aclose()
        except Exception as e:  # noqa: BLE001 - teardown must never raise
            logger.debug("Error closing retriever %r: %s", retriever, e)


# How often a wait for a close submitted to another thread's loop checks that
# the loop still runs: asyncio has no callback for a loop that stops, so a
# loop that ends before it runs the close is noticed within this interval.
_LOOP_ALIVE_CHECK_SECONDS = 0.05


def _aclose_on_their_loop(
    retrievers: list[BaseGraphRAGRetriever],
    loop: asyncio.AbstractEventLoop,
    *,
    wait: bool,
) -> bool:
    """Close ``retrievers`` with their awaited ``aclose`` on ``loop``, which
    runs on another thread (best-effort, never raises).

    False when ``loop`` ended (stopped, or its task was cancelled) before it
    started the close: the caller closes them synchronously instead. A loop
    that ends with the close still queued never runs it and never resolves
    its future, so waiting for the future alone left the retrievers open and
    blocked the waiter (the release worker of every dropped chain) for the
    whole teardown timeout. Exactly one of the loop and the caller closes
    them. True otherwise: closed, or (``wait=False``) submitted, or still
    closing there after ``sync_bridge.TEARDOWN_TIMEOUT_SECONDS``.
    """
    claim = threading.Lock()

    async def close_there() -> None:
        if claim.acquire(blocking=False):
            await _aclose_retrievers(retrievers)

    coro = close_there()
    try:
        future = asyncio.run_coroutine_threadsafe(coro, loop)
    except RuntimeError:  # closed since the caller checked
        coro.close()
        return False
    if not wait:
        return True
    deadline = time.monotonic() + sync_bridge.TEARDOWN_TIMEOUT_SECONDS
    while True:
        try:
            future.result(timeout=_LOOP_ALIVE_CHECK_SECONDS)
            return True
        except TimeoutError:
            if loop.is_running():
                if time.monotonic() < deadline:
                    continue
                logger.debug("Retrievers still closing on their loop")
                return True
        except Exception as e:  # noqa: BLE001 - teardown must never raise
            logger.debug("Error closing retrievers on their loop: %s", e)
        break
    if not claim.acquire(blocking=False):
        return True  # started there: it ends there, or with its loop
    if loop.is_closed():
        coro.close()  # dropped with the loop's queue: never awaited
    else:
        future.cancel()  # a stopped loop run again skips it
    return False


def _take_cached(
    retriever_cache: dict[Any, BaseGraphRAGRetriever],
    strategy_cache: dict[Any, BaseSearchStrategy],
    lock: threading.RLock,
    loops: Collection[asyncio.AbstractEventLoop | None] | None = None,
) -> dict[asyncio.AbstractEventLoop | None, list[BaseGraphRAGRetriever]]:
    """Remove cached entries (of ``loops``, or all) grouped by their loop."""
    taken: dict[asyncio.AbstractEventLoop | None, list[BaseGraphRAGRetriever]] = {}
    with lock:
        for key in list(retriever_cache):
            if loops is None or key[1] in loops:
                taken.setdefault(key[1], []).append(retriever_cache.pop(key))
        # Strategies hold the retrievers, so they go with them.
        for skey in list(strategy_cache):
            if loops is None or skey[1] in loops:
                del strategy_cache[skey]
    return taken


def _release_retrievers(
    retrievers: list[BaseGraphRAGRetriever],
    loop: asyncio.AbstractEventLoop | None,
    *,
    wait: bool,
    background: _BackgroundCloses | None = None,
) -> None:
    """Close retrievers from sync code (best-effort, never raises).

    Retrievers bound to a loop that is still running on another thread are
    closed there with their awaited ``aclose``; otherwise (no loop, the
    loop is gone, or it ends before it runs that close) their synchronous
    ``close`` releases what it can. Called with a loop running in this
    thread, the synchronous closes run on a worker thread: a client's
    blocking close may drive its own event loop
    (gremlinpython's transport calls ``run_until_complete``), which raises
    inside a running loop and would leave the connection open.

    ``wait=False`` (eviction on the query path) returns without waiting
    for the closes: they run on a daemon thread, so a slow close does not
    stall the query; chain close waits for them. ``background`` tracks
    those closes (the owning chain's tracker; a private one if omitted).
    """
    if not retrievers:
        return
    try:
        current = asyncio.get_running_loop()
    except RuntimeError:
        current = None
    if (
        loop is not None
        and loop is not current
        and loop.is_running()
        and not loop.is_closed()
        and _aclose_on_their_loop(retrievers, loop, wait=wait)
    ):
        return
    # No loop, the loop is gone, or it ended before it ran their close.
    if current is None and wait:
        _close_retrievers(retrievers)
        return
    worker = (background or _BackgroundCloses()).start(retrievers)
    if wait:
        worker.join(timeout=sync_bridge.TEARDOWN_TIMEOUT_SECONDS)


def _release_cached_resources(
    retriever_cache: dict[Any, BaseGraphRAGRetriever],
    strategy_cache: dict[Any, BaseSearchStrategy],
    lock: threading.RLock,
    runner: _LoopRunner | None,
    background: _BackgroundCloses | None = None,
) -> None:
    """Close every cached retriever, then stop the sync-API loop (never raises).

    Takes the chain's state rather than the chain, so it also serves as the
    chain's GC finalizer.
    """
    try:
        for loop, retrievers in _take_cached(
            retriever_cache, strategy_cache, lock
        ).items():
            _release_retrievers(retrievers, loop, wait=True, background=background)
        if background is not None:
            background.join()
    except Exception as e:  # noqa: BLE001 - teardown must never raise
        logger.debug("Error releasing the chain's retrievers: %s", e)
    finally:
        # Whatever happened above, in-flight calls are cancelled and the loop
        # stopped (stop() itself never raises).
        if runner is not None:
            runner.stop()


class _CollectedReleases:
    """The releases of dropped chains (:func:`_release_collected`), run one
    after another by a daemon worker thread.

    The collector runs a finalizer in whatever thread allocates when it
    triggers, under whatever that thread holds: another chain's loop inside
    ``ThreadPoolExecutor.submit`` (the executors' global lock), or, on
    Python 3.11 and 3.12, threading's own lock of the threads to join at
    shutdown, which every non-daemon thread's start and join takes. So the
    finalizer neither waits for a release nor starts a thread (a thread's
    start waits for it to run, which takes that lock): it puts the release
    on a ``queue.SimpleQueue``, which a finalizer may call, and the worker,
    started when a chain is built (never under the collector), takes it."""

    def __init__(self) -> None:
        self._queue: queue.SimpleQueue[tuple[Any, ...]] = queue.SimpleQueue()
        self._lock = threading.Lock()
        self._worker: threading.Thread | None = None

    def start(self) -> None:
        """Start the worker, unless it runs (once per process: a forked
        child starts its own)."""
        with self._lock:
            if self._worker is None or not self._worker.is_alive():
                self._worker = threading.Thread(
                    target=self._run, name="kg-rag-chain-release", daemon=True
                )
                self._worker.start()

    def put(self, resources: tuple[Any, ...]) -> None:
        self._queue.put(resources)

    def _run(self) -> None:
        while True:
            # Never raises.
            _release_cached_resources(*self._queue.get())


_COLLECTED_RELEASES = _CollectedReleases()


def _release_collected(*resources: Any) -> None:
    """A dropped chain's GC finalizer: :func:`_release_cached_resources` of
    ``resources`` by the release worker (:class:`_CollectedReleases`),
    never waited for here. At interpreter exit (the finalizer's ``atexit``
    call, once the main thread has finished) the worker, a daemon, may not
    run again: the release runs here, outside any collection."""
    if not threading.main_thread().is_alive():
        _release_cached_resources(*resources)
        return
    _COLLECTED_RELEASES.put(resources)
