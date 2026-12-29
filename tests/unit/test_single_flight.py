# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""``single_flight``: the one in-flight cache the query path's shared calls
use (query embeddings, index limits, index probes, incident edges, keyword
extractions), under both failure policies."""

from __future__ import annotations

import asyncio
import contextlib
from typing import Any

import pytest

from tests.fixtures.held_timeouts import HANG_GUARD
from unified_kg_rag.shared.query_stop import (
    QueryStop,
    abackoff_wait,
    query_stop_scope,
)
from unified_kg_rag.shared.utils.concurrency import single_flight

pytestmark = pytest.mark.unit


class _Call:
    """A call that waits for ``release`` and then returns or raises."""

    def __init__(self, result: Any = "value", error: Exception | None = None):
        self.result = result
        self.error = error
        self.calls = 0
        self.release = asyncio.Event()

    async def __call__(self) -> Any:
        self.calls += 1
        await self.release.wait()
        if self.error is not None:
            raise self.error
        return self.result


@pytest.mark.parametrize("share_failure", [True, False])
async def test_concurrent_callers_share_one_call(share_failure: bool) -> None:
    memo: dict[str, Any] = {}
    call = _Call()
    callers = [
        asyncio.ensure_future(
            single_flight(memo, "k", call, share_failure=share_failure)
        )
        for _ in range(3)
    ]
    await asyncio.sleep(0)
    call.release.set()
    assert await asyncio.gather(*callers) == ["value"] * 3
    assert call.calls == 1
    # Not kept: the next caller calls again.
    assert memo == {}
    assert await single_flight(memo, "k", call, share_failure=share_failure)
    assert call.calls == 2


@pytest.mark.parametrize("share_failure", [True, False])
async def test_a_result_is_kept_while_keep_says_so(share_failure: bool) -> None:
    memo: dict[str, Any] = {}
    call = _Call(result=["hit"])
    call.release.set()
    keep = bool
    for _ in range(2):
        found = await single_flight(
            memo, "k", call, share_failure=share_failure, keep=keep
        )
        assert found == ["hit"]
    assert call.calls == 1
    empty = _Call(result=[])
    empty.release.set()
    for _ in range(2):
        await single_flight(memo, "e", empty, share_failure=share_failure, keep=keep)
    assert empty.calls == 2 and "e" not in memo


async def test_a_shared_failure_reaches_each_waiter_as_its_own_copy() -> None:
    memo: dict[str, Any] = {}
    error = ValueError("store down")
    call = _Call(error=error)
    callers = [
        asyncio.ensure_future(single_flight(memo, "k", call, share_failure=True))
        for _ in range(2)
    ]
    await asyncio.sleep(0)
    call.release.set()
    raised = await asyncio.gather(*callers, return_exceptions=True)
    assert call.calls == 1 and memo == {}
    assert all(isinstance(e, ValueError) and e.__cause__ is error for e in raised)
    assert raised[0] is not raised[1]


async def test_a_shared_call_outlives_its_cancelled_first_caller() -> None:
    memo: dict[str, Any] = {}
    call = _Call()
    first = asyncio.ensure_future(single_flight(memo, "k", call, share_failure=True))
    waiter = asyncio.ensure_future(single_flight(memo, "k", call, share_failure=True))
    await asyncio.sleep(0)
    first.cancel()
    await asyncio.sleep(0)
    call.release.set()
    assert await waiter == "value"
    assert first.cancelled() and call.calls == 1


@pytest.mark.parametrize("cancel", [False, True])
async def test_without_sharing_failures_each_waiter_calls_itself(
    cancel: bool,
) -> None:
    memo: dict[str, Any] = {}
    failing = _Call(error=ValueError("transient"))
    owner = asyncio.ensure_future(
        single_flight(memo, "k", failing, share_failure=False)
    )
    await asyncio.sleep(0)
    retry = _Call(result="own")
    retry.release.set()

    async def waiter_call() -> Any:
        # The waiter's own call, made once the owner's failed.
        return await retry()

    waiter = asyncio.ensure_future(
        single_flight(memo, "k", waiter_call, share_failure=False)
    )
    await asyncio.sleep(0)
    if cancel:
        owner.cancel()
    else:
        failing.release.set()
    with pytest.raises(asyncio.CancelledError if cancel else ValueError):
        await owner
    assert await waiter == "own"
    assert retry.calls == 1 and memo == {}


async def test_a_waiters_cancellation_cancels_no_other_caller() -> None:
    memo: dict[str, Any] = {}
    call = _Call()
    owner = asyncio.ensure_future(single_flight(memo, "k", call, share_failure=False))
    waiter = asyncio.ensure_future(single_flight(memo, "k", call, share_failure=False))
    await asyncio.sleep(0)
    waiter.cancel()
    await asyncio.sleep(0)
    call.release.set()
    assert await owner == "value"
    assert waiter.cancelled()


def _broken_keep(_: Any) -> bool:
    raise RuntimeError("keep failed")


async def test_a_raising_keep_resolves_the_waiters_and_drops_the_key() -> None:
    memo: dict[str, Any] = {}
    call = _Call()
    owner = asyncio.ensure_future(
        single_flight(memo, "k", call, share_failure=False, keep=_broken_keep)
    )
    waiter = asyncio.ensure_future(
        single_flight(memo, "k", call, share_failure=False, keep=_broken_keep)
    )
    await asyncio.sleep(0)
    call.release.set()
    with pytest.raises(RuntimeError, match="keep failed"):
        await owner
    # The waiter is not left hanging on the owner's unresolved future.
    assert await asyncio.wait_for(waiter, HANG_GUARD) == "value"
    assert memo == {}


async def test_a_raising_keep_does_not_leave_a_shared_call_in_the_memo() -> None:
    memo: dict[str, Any] = {}
    call = _Call()
    call.release.set()
    await single_flight(memo, "k", call, share_failure=True, keep=_broken_keep)
    await asyncio.sleep(0)
    assert memo == {}


async def test_a_failed_shared_call_is_settled_without_asking_keep() -> None:
    """The settle callback reads a failed call's error, not its result: the
    result would raise inside the callback (an unhandled error the loop
    reports), and ``keep`` must not see a failed call."""
    memo: dict[str, Any] = {}
    call = _Call(error=RuntimeError("store down"))
    call.release.set()
    loop = asyncio.get_running_loop()
    reported: list[dict[str, Any]] = []
    previous = loop.get_exception_handler()
    loop.set_exception_handler(lambda _loop, context: reported.append(context))
    asked: list[Any] = []

    def keep(result: Any) -> bool:
        asked.append(result)
        return True

    try:
        with pytest.raises(RuntimeError, match="store down"):
            await single_flight(memo, "k", call, share_failure=True, keep=keep)
        await asyncio.sleep(0)
    finally:
        loop.set_exception_handler(previous)
    assert memo == {}
    assert asked == [] and reported == []


def test_an_extraction_in_flight_on_another_loop_is_none_of_this_loops() -> None:
    """The query extractions in flight are shared by thread; a future of
    another event loop cannot be awaited here, so it reads as absent."""
    import threading

    from unified_kg_rag.application.retrieval.extraction_cache import _InFlight

    inflight = _InFlight(threading.Lock())
    first, second = asyncio.new_event_loop(), asyncio.new_event_loop()
    try:

        async def hold() -> None:
            inflight["k"] = asyncio.get_running_loop().create_future()

        async def look() -> bool:
            return "k" in inflight

        first.run_until_complete(hold())
        assert first.run_until_complete(look()) is True
        assert second.run_until_complete(look()) is False
        with pytest.raises(KeyError):
            second.run_until_complete(_get(inflight))
    finally:
        first.close()
        second.close()


async def _get(inflight: Any) -> Any:
    return inflight["k"]


class _Throttled:
    """A call whose first ``refusals`` attempts (across calls) are refused,
    each followed by a retry's backoff of ``backoff`` seconds (a stop point
    of the reader bound where it runs)."""

    def __init__(self, refusals: int = 1, backoff: float = 0.2) -> None:
        self.refusals = refusals
        self.backoff = backoff
        self.attempts = 0
        self.refused = asyncio.Event()

    async def __call__(self) -> str:
        while True:
            self.attempts += 1
            if self.attempts > self.refusals:
                return "value"
            self.refused.set()
            await abackoff_wait(self.backoff)


async def _read(stop: QueryStop | None, memo: dict[str, Any], call: Any, **kw: Any):
    with query_stop_scope(stop) if stop is not None else contextlib.nullcontext():
        return await single_flight(memo, "k", call, **kw)


# A hang backstop (seconds), far past anything a passing run waits.
_BACKSTOP = 60.0


@pytest.mark.parametrize("second_stop", [True, False], ids=["stoppable", "no-stop"])
async def test_a_stopped_reader_does_not_stop_a_shared_call_others_await(
    second_stop: bool,
) -> None:
    """The first caller's reader stops during the shared call's backoff: it
    leaves the call at once, and the call goes on for the other waiter (a
    streamed query's, or one with no stop bound), who gets its result."""
    memo: dict[str, Any] = {}
    call = _Throttled()
    first = QueryStop()
    a = asyncio.ensure_future(_read(first, memo, call, share_failure=True))
    await asyncio.sleep(0)
    other = QueryStop() if second_stop else None
    b = asyncio.ensure_future(_read(other, memo, call, share_failure=True))
    await call.refused.wait()
    first.set()
    with pytest.raises(asyncio.CancelledError):
        async with asyncio.timeout(_BACKSTOP):
            await a
    assert "k" in memo  # the call runs on, still shared
    async with asyncio.timeout(_BACKSTOP):
        assert await b == "value"
    assert call.attempts == 2


async def test_a_shared_call_stops_once_every_waiters_reader_stopped() -> None:
    """With every waiter's reader stopped the shared call ends at its next
    stop point (its hour-long backoff), and a later caller starts its own."""
    memo: dict[str, Any] = {}
    call = _Throttled(backoff=3600.0)
    stops = [QueryStop(), QueryStop()]
    readers = [
        asyncio.ensure_future(_read(stop, memo, call, share_failure=True))
        for stop in stops
    ]
    await call.refused.wait()
    shared = memo["k"]
    stops[0].set()
    await asyncio.sleep(0.05)
    assert not shared.done() and memo["k"] is shared  # still the other's
    stops[1].set()
    async with asyncio.timeout(_BACKSTOP):
        outcomes = await asyncio.gather(*readers, return_exceptions=True)
        await asyncio.wait({shared})
    assert all(isinstance(o, asyncio.CancelledError) for o in outcomes)
    assert shared.cancelled()
    assert "k" not in memo or memo["k"] is not shared
    async with asyncio.timeout(_BACKSTOP):
        assert await _read(None, memo, call, share_failure=True) == "value"
    assert call.attempts == 2


class _GatedThenStopPoint:
    """A call that waits for ``release`` (not a stop point), then passes
    one (a zero backoff) and returns; counts its calls."""

    def __init__(self) -> None:
        self.calls = 0
        self.release = asyncio.Event()

    async def __call__(self) -> str:
        self.calls += 1
        await self.release.wait()
        await abackoff_wait(0)
        return f"value {self.calls}"


async def test_a_caller_after_every_reader_stopped_starts_its_own_call() -> None:
    """Every waiter's reader stops while the call is between stop points:
    it runs on to its next one, but a caller arriving meanwhile, whose
    reader never stopped, is not handed the stopped call (it would end in
    ``CancelledError``): it starts its own and gets its result."""
    memo: dict[str, Any] = {}
    call = _GatedThenStopPoint()
    stops = [QueryStop(), QueryStop()]
    readers = [
        asyncio.ensure_future(_read(stop, memo, call, share_failure=True))
        for stop in stops
    ]
    await asyncio.sleep(0)
    stopped = memo["k"]
    for stop in stops:
        stop.set()
    async with asyncio.timeout(_BACKSTOP):
        outcomes = await asyncio.gather(*readers, return_exceptions=True)
    assert all(isinstance(o, asyncio.CancelledError) for o in outcomes)
    assert not stopped.done()  # not at a stop point yet
    later = asyncio.ensure_future(_read(None, memo, call, share_failure=True))
    await asyncio.sleep(0)
    call.release.set()
    async with asyncio.timeout(_BACKSTOP):
        assert await later == "value 2"
        await asyncio.wait({stopped})
    assert stopped.cancelled() and call.calls == 2


async def test_a_waiter_cancelled_otherwise_keeps_a_shared_call_running() -> None:
    """Waiter A is cancelled from outside (a host's cancel, a timeout of
    its own), waiter B's reader stops: A's cancellation is no reader's
    stop, so the call is not stopped for it (a cancelled caller never ends
    a shared call), and it finishes; a waiter joining before it ends gets
    its result."""
    memo: dict[str, Any] = {}
    call = _Throttled()
    b_stop = QueryStop()
    a = asyncio.ensure_future(_read(QueryStop(), memo, call, share_failure=True))
    b = asyncio.ensure_future(_read(b_stop, memo, call, share_failure=True))
    await call.refused.wait()
    shared = memo["k"]
    a.cancel()
    b_stop.set()
    async with asyncio.timeout(_BACKSTOP):
        outcomes = await asyncio.gather(a, b, return_exceptions=True)
    assert all(isinstance(o, asyncio.CancelledError) for o in outcomes)
    assert memo.get("k") is shared and not shared.done()
    async with asyncio.timeout(_BACKSTOP):
        assert await _read(QueryStop(), memo, call, share_failure=True) == "value"
    assert shared.result() == "value" and call.attempts == 2


async def test_a_stopped_first_callers_own_call_stops_and_a_waiter_calls_itself() -> (
    None
):
    """``share_failure=False``: the call is the first caller's own, its
    reader's stop included; its waiter then calls for itself."""
    memo: dict[str, Any] = {}
    call = _Throttled(backoff=3600.0)
    first = QueryStop()
    a = asyncio.ensure_future(_read(first, memo, call, share_failure=False))
    await asyncio.sleep(0)
    b = asyncio.ensure_future(_read(None, memo, call, share_failure=False))
    await call.refused.wait()
    first.set()
    async with asyncio.timeout(_BACKSTOP):
        with pytest.raises(asyncio.CancelledError):
            await a
        assert await b == "value"
    assert call.attempts == 2


async def test_a_shared_call_takes_its_deadline_and_meter_from_its_waiters() -> None:
    """No single waiter's per-query state bounds or counts a shared call:
    its retry deadline is the latest of the waiters still holding it (none
    once one has none), and its usage counts in the meter of the earliest
    waiter still waiting."""
    from unified_kg_rag.adapters.llm.retry import current_deadline, retry_deadline
    from unified_kg_rag.shared import usage

    memo: dict[str, Any] = {}
    seen: list[float | None] = []
    step, stepped = asyncio.Event(), asyncio.Event()

    async def call() -> str:
        while True:
            await step.wait()
            step.clear()
            seen.append(current_deadline())
            usage.record_request("embedding", "embedder")
            stepped.set()
            if len(seen) == 4:
                return "value"

    async def waiter(at: float | None, stop: QueryStop) -> Any:
        with usage.usage_scope() as meter, retry_deadline(at):
            meters.append(meter)
            return await _read(stop, memo, call, share_failure=True)

    async def advance() -> None:
        stepped.clear()
        step.set()
        await stepped.wait()

    meters: list[usage.UsageMeter] = []
    stops = [QueryStop(), QueryStop(), QueryStop()]
    a = asyncio.ensure_future(waiter(1000.0, stops[0]))
    b = asyncio.ensure_future(waiter(2000.0, stops[1]))
    await asyncio.sleep(0)
    await advance()  # A and B: B's later deadline; A's meter
    stops[1].set()
    with pytest.raises(asyncio.CancelledError):
        await b
    await advance()  # B's reader stopped: A's deadline
    c = asyncio.ensure_future(waiter(None, stops[2]))
    await asyncio.sleep(0)
    await advance()  # C has no deadline: none
    a.cancel()
    with pytest.raises(asyncio.CancelledError):
        await a
    await advance()  # A cancelled (still holding the deadline); C's meter
    async with asyncio.timeout(_BACKSTOP):
        assert await c == "value"
    assert seen == [2000.0, 1000.0, None, None]
    assert [m.total.sent_requests for m in meters] == [3, 0, 1]


async def test_a_waiter_cancelled_otherwise_keeps_its_later_deadline() -> None:
    """A waiter cancelled for another reason than its reader's stop still
    holds the shared call's deadline (its query may ask again): A's later
    deadline stays in force over B's shorter one."""
    from unified_kg_rag.adapters.llm.retry import current_deadline, retry_deadline

    memo: dict[str, Any] = {}
    seen: list[float | None] = []
    step, stepped = asyncio.Event(), asyncio.Event()

    async def call() -> str:
        for _ in range(2):
            await step.wait()
            step.clear()
            seen.append(current_deadline())
            stepped.set()
        return "value"

    async def waiter(at: float, stop: QueryStop) -> Any:
        with retry_deadline(at):
            return await _read(stop, memo, call, share_failure=True)

    async def advance() -> None:
        stepped.clear()
        step.set()
        await stepped.wait()

    a = asyncio.ensure_future(waiter(2000.0, QueryStop()))
    b = asyncio.ensure_future(waiter(1000.0, QueryStop()))
    await asyncio.sleep(0)
    await advance()
    a.cancel()
    with pytest.raises(asyncio.CancelledError):
        await a
    await advance()
    async with asyncio.timeout(_BACKSTOP):
        assert await b == "value"
    assert seen == [2000.0, 2000.0]


async def test_a_shared_model_call_settles_in_the_meter_that_counted_it() -> None:
    """A model call a shared call starts counts in its owner's meter then
    (the earliest waiter's), and settles there although that waiter left
    before it answered: no estimate is left there, and the next owner's
    meter is not charged for it."""
    from unified_kg_rag.shared import usage

    memo: dict[str, Any] = {}
    started, go = asyncio.Event(), asyncio.Event()

    async def call() -> str:
        model_call = usage.start_llm_call(
            "embedding", "embedder", estimated_input_tokens=100
        )
        started.set()
        await go.wait()
        model_call.finish(input_tokens=7, output_tokens=0)
        return "value"

    meters: list[usage.UsageMeter] = []

    async def waiter(stop: QueryStop) -> Any:
        with usage.usage_scope() as meter:
            meters.append(meter)
            return await _read(stop, memo, call, share_failure=True)

    first, second = QueryStop(), QueryStop()
    a = asyncio.ensure_future(waiter(first))
    await started.wait()
    b = asyncio.ensure_future(waiter(second))
    await asyncio.sleep(0)
    first.set()
    with pytest.raises(asyncio.CancelledError):
        async with asyncio.timeout(_BACKSTOP):
            await a
    go.set()
    async with asyncio.timeout(_BACKSTOP):
        assert await b == "value"
    owner, other = (meter.total for meter in meters)
    assert (owner.llm_calls, owner.input_tokens, owner.estimated_calls) == (1, 7, 0)
    assert (other.llm_calls, other.input_tokens, other.estimated_calls) == (0, 0, 0)


async def test_a_shared_call_inherits_no_per_query_state_of_its_first_caller() -> None:
    """The call is no one query's: it runs with none of its first caller's
    per-query state (its events' reader, its open model responses, its
    memo, ledgers and deadline scope), only its stop and the state taken
    from all its waiters."""
    from unified_kg_rag.application.retrieval import rag_chain
    from unified_kg_rag.shared import model_responses
    from unified_kg_rag.shared.query_stop import _BLANKED, reader_stopped

    memo: dict[str, Any] = {}
    release = asyncio.Event()
    inside: dict[str, Any] = {}

    async def call() -> str:
        inside["blanked"] = {v.name: v.get() for v in _BLANKED}
        inside["defaults"] = dict(_BLANKED)
        await release.wait()
        inside["stopped"] = reader_stopped()
        inside["responses"] = model_responses._OPEN_RESPONSES.get()
        inside["events"] = rag_chain._QUERY_EVENTS.get()
        return "value"

    channel = rag_chain._EventChannel()
    first = channel.reader_stop

    async def waiter_a() -> Any:
        token = rag_chain._QUERY_EVENTS.set(channel)
        try:
            async with model_responses.closing_responses():
                return await _read(first, memo, call, share_failure=True)
        finally:
            rag_chain._QUERY_EVENTS.reset(token)

    a = asyncio.ensure_future(waiter_a())
    await asyncio.sleep(0)
    b = asyncio.ensure_future(_read(QueryStop(), memo, call, share_failure=True))
    await asyncio.sleep(0)
    channel.stop()
    with pytest.raises(asyncio.CancelledError):
        async with asyncio.timeout(_BACKSTOP):
            await a
    release.set()
    async with asyncio.timeout(_BACKSTOP):
        assert await b == "value"
    assert _BLANKED
    assert inside["blanked"] == {v.name: d for v, d in inside["defaults"].items()}
    # After A's reader stopped and its scope ended: not stopped, and none
    # of A's.
    assert inside["stopped"] is False
    assert inside["responses"] is None
    assert inside["events"] is None
