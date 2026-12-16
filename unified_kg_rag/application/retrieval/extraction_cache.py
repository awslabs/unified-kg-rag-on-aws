# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""The query extraction cache (:class:`_ExtractionCache`), the calls in
flight that a second asker waits for (:class:`_InFlight`), and the
speculative extractions a query started and did not read, cancelled at the
chain's close (:class:`_BackgroundExtractions`)."""

import asyncio
import functools
import logging
import threading
from collections import OrderedDict
from collections.abc import (
    Iterator,
    MutableMapping,
)
from typing import (
    Any,
)

from unified_kg_rag.application.retrieval.query_processing import (
    _EXTRACTION_SCOPE,
)
from unified_kg_rag.shared import (
    get_logger,
)
from unified_kg_rag.shared.logging import log_failure
from unified_kg_rag.shared.query_work import detach

logger = get_logger(__name__)


class _InFlight(MutableMapping[tuple[str, ...], "asyncio.Future[Any]"]):
    """The query extractions in flight (thread-safe), keyed within the
    current ``extraction_cache_scope``: the ``memo`` of
    :func:`~unified_kg_rag.shared.utils.concurrency.single_flight`. A call
    in flight on another event loop is none of this loop's."""

    def __init__(self, lock: threading.Lock) -> None:
        self._futures: dict[tuple[str, ...], asyncio.Future[Any]] = {}
        self._lock = lock

    def __getitem__(self, key: tuple[str, ...]) -> asyncio.Future[Any]:
        with self._lock:
            found = self._futures[(_EXTRACTION_SCOPE.get(), *key)]
        if found.get_loop() is not asyncio.get_running_loop():
            raise KeyError(key)
        return found

    def __setitem__(self, key: tuple[str, ...], future: asyncio.Future[Any]) -> None:
        with self._lock:
            self._futures[(_EXTRACTION_SCOPE.get(), *key)] = future

    def __delitem__(self, key: tuple[str, ...]) -> None:
        with self._lock:
            del self._futures[(_EXTRACTION_SCOPE.get(), *key)]

    def __iter__(self) -> Iterator[tuple[str, ...]]:
        with self._lock:
            return iter(list(self._futures))

    def __len__(self) -> int:
        return len(self._futures)


class _ExtractionCache:
    """A bounded, thread-safe LRU of query extractions (immutable values),
    keyed within the current ``extraction_cache_scope``; a size of 0 keeps
    nothing.

    It also tracks the extractions in flight (``inflight``; ``None`` with a
    size of 0), so two queries of one scope that miss together, the
    interleaved arms of a run-eval repeat, make one call: the first pays
    for it, the others wait for its value and count a cache hit."""

    def __init__(self, size: int) -> None:
        self._size = size
        self._entries: OrderedDict[tuple[str, ...], Any] = OrderedDict()
        self._lock = threading.Lock()
        self.inflight = _InFlight(self._lock) if size > 0 else None

    def get(self, key: tuple[str, ...]) -> Any:
        key = (_EXTRACTION_SCOPE.get(), *key)
        with self._lock:
            value = self._entries.get(key)
            if value is not None:
                self._entries.move_to_end(key)
            return value

    def put(self, key: tuple[str, ...], value: Any) -> None:
        if self._size <= 0:
            return
        key = (_EXTRACTION_SCOPE.get(), *key)
        with self._lock:
            self._entries[key] = value
            self._entries.move_to_end(key)
            while len(self._entries) > self._size:
                self._entries.popitem(last=False)


class _BackgroundExtractions:
    """The speculative extractions queries left running (thread-safe).

    A query does not wait for an extraction its route did not read: it
    keeps running, uncancelled, so its answer still fills the extraction
    cache, and its call counts in the query's usage from its start. Each is
    cancelled at its query's deadline (``search.query_timeout_seconds``), or
    by :meth:`cancel` / :meth:`acancel` when the chain closes, so none
    outlives either. Each was started detachable (``shared.query_work``):
    its model responses are its own, not closed as its query ends, and once
    kept it is detached from its query's reader, whose stop no longer ends
    it.
    """

    def __init__(self) -> None:
        self._tasks: set[asyncio.Future[Any]] = set()
        self._lock = threading.Lock()

    def keep(self, tasks: list[asyncio.Future[Any]], within: float | None) -> None:
        """Keep ``tasks`` (on the running loop) until they end, cancelling
        them after ``within`` seconds (``None``: no limit)."""
        for task in tasks:
            detach(task)
        running = [task for task in tasks if not task.done()]
        for task in tasks:
            if task.done():
                _retrieve(task)
        if not running:
            return
        loop = asyncio.get_running_loop()
        for task in running:
            timer: asyncio.TimerHandle | None = None
            if within is not None and within <= 0:
                task.cancel()
            elif within is not None:
                timer = loop.call_later(within, task.cancel)
            with self._lock:
                self._tasks.add(task)
            task.add_done_callback(functools.partial(self._ended, timer=timer))

    def _ended(
        self, task: asyncio.Future[Any], *, timer: asyncio.TimerHandle | None
    ) -> None:
        if timer is not None:
            timer.cancel()
        with self._lock:
            self._tasks.discard(task)
        _retrieve(task)

    def _take(self) -> list[asyncio.Future[Any]]:
        with self._lock:
            tasks, self._tasks = list(self._tasks), set()
        return tasks

    def cancel(self) -> None:
        """Cancel every kept task, on its own loop (from any thread)."""
        for task in self._take():
            loop = task.get_loop()
            if loop.is_closed():
                continue
            try:
                running = asyncio.get_running_loop()
            except RuntimeError:
                running = None
            if running is loop:
                task.cancel()
            else:
                try:
                    loop.call_soon_threadsafe(task.cancel)
                except RuntimeError:  # closed in between
                    pass

    async def acancel(self) -> None:
        """:meth:`cancel`, then wait for the kept tasks of the running loop."""
        loop = asyncio.get_running_loop()
        own = [task for task in self._snapshot() if task.get_loop() is loop]
        self.cancel()
        if own:
            await asyncio.gather(*own, return_exceptions=True)

    def _snapshot(self) -> list[asyncio.Future[Any]]:
        with self._lock:
            return list(self._tasks)


def _retrieve(task: asyncio.Future[Any]) -> None:
    """Read how ``task`` ended, so a failure is not logged as unretrieved,
    and log the failure: nobody else reads it (its caller is gone;
    ``shared.usage`` counted its call)."""
    if task.cancelled():
        return
    error = task.exception()
    if error is not None:
        log_failure(
            logger,
            logging.WARNING,
            "A speculative extraction left running past its query failed: %s",
            error=error,
        )
