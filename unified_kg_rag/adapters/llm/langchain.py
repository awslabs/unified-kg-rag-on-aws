# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
import asyncio
import bisect
import concurrent.futures
import functools
import inspect
import logging
import math
import re
import threading
import time
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Mapping
from contextvars import ContextVar
from typing import TYPE_CHECKING, Any, Final, Generic, NamedTuple, TypeVar

from langchain_core.callbacks import BaseCallbackHandler, BaseCallbackManager
from langchain_core.exceptions import OutputParserException
from langchain_core.output_parsers import BaseOutputParser, XMLOutputParser
from lxml import etree
from pydantic import BaseModel, ConfigDict, Field
from structlog.contextvars import bound_contextvars
from tqdm import tqdm

from unified_kg_rag.adapters.llm.retry import (
    DEFAULT_CALL_TIMEOUT_SECONDS,
    acall_with_retry,
    call_timeout_for,
    call_with_retry,
    never_retried,
    record_failure,
    retry_wait,
    transient_error_predicate,
)
from unified_kg_rag.adapters.llm.token_estimate import estimate_token_count
from unified_kg_rag.domain.models.config import RETRY_PROFILES, RetryPolicy
from unified_kg_rag.shared import get_logger, observability
from unified_kg_rag.shared.exceptions import (
    LLMOutputTruncatedError,
    ModelCallStillRunningError,
)
from unified_kg_rag.shared.logging import log_failure
from unified_kg_rag.shared.query_stop import (
    QueryStop,
    StopCause,
    blank_in_shared_calls,
    window_stop_scope,
)
from unified_kg_rag.shared.utils.common import text_digest
from unified_kg_rag.shared.utils.concurrency import (
    ContextThreadPoolExecutor,
    gather_or_cancel,
)
from unified_kg_rag.shared.utils.model_output import parse_model_object

if TYPE_CHECKING:
    from unified_kg_rag.domain.models import Config

logger = get_logger(__name__)


class _BatchItemFailed:
    """Type of :data:`BATCH_ITEM_FAILED`; there is only one instance."""

    __slots__ = ()

    def __repr__(self) -> str:
        return "BATCH_ITEM_FAILED"


BATCH_ITEM_FAILED: Final = _BatchItemFailed()
"""Result placeholder for an item that failed every attempt.

``BatchProcessor`` keeps its results 1:1 with the inputs, so a failed item is
returned in place as this marker. Test it with ``result is BATCH_ITEM_FAILED``;
an empty result (``{}``, ``""``) is a real LLM output, not a failure.
"""


class _BatchAbandoned(Exception):
    """An item's next attempt, not made: its batch was abandoned."""


class _ItemResponses:
    """The discards registered by the calls of the batch item being
    processed, and how many of them its failed attempts registered (those
    before the attempt in flight)."""

    def __init__(self) -> None:
        self.discards: list[Callable[[], None]] = []
        self.of_failed_attempts = 0

    def attempt_starts(self) -> None:
        self.of_failed_attempts = len(self.discards)

    def discard(self, *, failed_attempts_only: bool = False) -> None:
        end = self.of_failed_attempts if failed_attempts_only else None
        for discard in self.discards[:end]:
            discard()


_ITEM_DISCARDS: ContextVar[_ItemResponses | None] = ContextVar(
    "batch_item_discards", default=None
)


def discard_if_item_fails(discard: Callable[[], None]) -> None:
    """Call ``discard`` if the item ``BatchProcessor.execute_with_fallback``
    is processing fails every attempt (the LLM response cache drops the
    responses that item got, so a later run asks the model again instead of
    replaying them), or if a stop (a budget's, a signal's) ends it after the
    attempt that registered it failed (a resumed run would replay a response
    that did not parse, spending an attempt on it). Outside an item, or when
    the item succeeds, it is not called; nor at a stop for the attempt in
    flight, whose answer a resumed run takes."""
    responses = _ITEM_DISCARDS.get()
    if responses is not None:
        responses.discards.append(discard)


class _Attempt:
    """One timed call of a batch item; ``abandoned`` once it timed out, when
    its stop (the deadline window its thread binds) is set too."""

    __slots__ = ("_lock", "_stop", "abandoned")

    def __init__(self) -> None:
        self.abandoned = False
        self._stop: QueryStop | None = None
        self._lock = threading.Lock()

    def bind(self, stop: QueryStop) -> None:
        """The call's thread bound ``stop``: set at once if the call was
        abandoned before it ran."""
        with self._lock:
            self._stop = stop
            abandoned = self.abandoned
        if abandoned:
            stop.set(StopCause.DEADLINE)

    def abandon(self) -> None:
        """The call timed out: nobody reads what it sends from now on."""
        with self._lock:
            self.abandoned = True
            stop = self._stop
        if stop is not None:
            stop.set(StopCause.DEADLINE)


class _ItemCalls:
    """The call of a batch item abandoned at its call timeout, if any: the
    item's next attempt waits for it to end first (an item is never in
    flight twice). ``batch_stopped`` is done once the batch is abandoned."""

    __slots__ = ("abandoned", "batch_stopped")

    def __init__(
        self, batch_stopped: concurrent.futures.Future[None] | None = None
    ) -> None:
        self.abandoned: concurrent.futures.Future[Any] | None = None
        self.batch_stopped = batch_stopped

    def wait_for_abandoned(self, timeout_seconds: float, label: str) -> None:
        """Wait until the abandoned call ended, up to ``timeout_seconds``
        (none: until it ends) or the batch's stop; raise
        ``ModelCallStillRunningError`` if it still runs, and the output
        truncation it ended with if it did (:meth:`own_outcome`)."""
        running = self.abandoned
        if running is None:
            return
        if running.done():
            self._ended(running)
            return
        waits: list[concurrent.futures.Future[Any]] = [running]
        if self.batch_stopped is not None:
            waits.append(self.batch_stopped)
        concurrent.futures.wait(
            waits,
            timeout=timeout_seconds if timeout_seconds > 0 else None,
            return_when=concurrent.futures.FIRST_COMPLETED,
        )
        if self.batch_stopped is not None and self.batch_stopped.done():
            raise _BatchAbandoned
        if not running.done():
            raise ModelCallStillRunningError(
                f"'{label}' was not called again: its call abandoned at the "
                f"{timeout_seconds:g}s call timeout was still running "
                f"{timeout_seconds:g}s later"
            )
        self._ended(running)

    def _ended(self, running: concurrent.futures.Future[Any]) -> None:
        self.abandoned = None
        if (own := self.own_outcome(running)) is not None:
            raise own

    @staticmethod
    def own_outcome(
        call: concurrent.futures.Future[Any] | None,
    ) -> LLMOutputTruncatedError | None:
        """The output truncation an abandoned ``call`` ended with, if it
        ended so: the item's own error (the same input reaches the same
        output-token limit again, so it is not retried), which a runaway
        generation on a slow server shows only after the call timeout."""
        if call is None or not call.done() or call.cancelled():
            return None
        error = call.exception()
        return error if isinstance(error, LLMOutputTruncatedError) else None


# The timed call (``BatchProcessor._run_with_timeout``) running in this thread.
_ATTEMPT: ContextVar[_Attempt | None] = ContextVar("batch_attempt", default=None)


def in_abandoned_attempt() -> bool:
    """Whether this runs in a batch item's call that timed out: its item was
    retried or failed meanwhile, so what the call gets is no longer the
    item's (the LLM response cache neither serves nor stores it)."""
    attempt = _ATTEMPT.get()
    return attempt is not None and attempt.abandoned


def _batch_outcome(items: list[Any], results: list[Any]) -> dict[str, Any]:
    """Span attributes for a batch: item and failure counts."""
    return {
        "kg_rag.items": len(items),
        "kg_rag.results": len(results),
        "kg_rag.failed": sum(1 for r in results if r is BATCH_ITEM_FAILED),
    }


class ProgressLogger:
    """Log ``done/total``, rate and ETA at INFO every ~10% or 60s.

    tqdm is disabled without a TTY (e.g. Fargate/CloudWatch, where its
    carriage-return redraws become junk lines), so this is the progress signal
    an operator sees in the logs.
    """

    def __init__(
        self,
        task_name: str,
        total: int,
        step_fraction: float = 0.1,
        interval_seconds: float = 60.0,
    ) -> None:
        self.task_name = task_name
        self.total = total
        self.step = max(1, math.ceil(total * step_fraction))
        self.interval_seconds = interval_seconds
        self.done = 0
        self._next_mark = self.step
        self._start = self._last = time.monotonic()

    def update(self, n: int = 1) -> None:
        self.done += n
        now = time.monotonic()
        if self.done < self._next_mark and now - self._last < self.interval_seconds:
            return
        self._last = now
        self._next_mark = (self.done // self.step + 1) * self.step
        elapsed = now - self._start
        rate = self.done / elapsed if elapsed > 0 else 0.0
        eta = (self.total - self.done) / rate if rate > 0 else 0.0
        logger.info(
            "Progress '%s': %s/%s items (%.0f%%), %.2f items/s, ETA %.0fs",
            self.task_name,
            self.done,
            self.total,
            100.0 * self.done / self.total if self.total else 100.0,
            rate,
            eta,
        )


class BatchProcessor(BaseModel):
    # A removed setting (batch_size, chunk_concurrency, max_retries) raises
    # instead of being silently ignored.
    model_config = ConfigDict(extra="forbid")

    max_concurrency: int = Field(
        default=5,
        ge=1,
        description="Items in flight at once: the next item starts as soon as "
        "one finishes, so this is both the peak and the steady concurrency",
    )
    retry: RetryPolicy = Field(
        default_factory=lambda: RetryPolicy(**RETRY_PROFILES["ingestion_item"]),
        description="Calls per item, including the first, and the backoff "
        "between them (the retry.ingestion_item profile by default). Only "
        "retryable errors are retried: an item whose error is not retryable is "
        "not called again",
    )
    call_timeout_seconds: float = Field(
        default=DEFAULT_CALL_TIMEOUT_SECONDS,
        ge=0,
        description="Wall-clock timeout for one item's LLM call. A client's "
        "read timeout only measures the gap between bytes, so a server that "
        "dribbles keep-alive data can hang a call indefinitely; this hard "
        "ceiling abandons such a call and retries that item alone, once the "
        "abandoned call ended (an item is never in flight twice). "
        "from_config takes it from the language-model factory's request "
        "timeout of ingestion calls (call_timeout_for). 0 disables.",
    )
    is_transient_error: Callable[[BaseException], bool] | None = Field(
        default=None,
        description="Classifies backend errors worth retrying (the ingestion "
        "stages pass the LLM factory's, adapters.llm.retry."
        "transient_error_predicate); other errors "
        "fail fast. Output-parse failures and call timeouts are always retried. "
        "None retries every error, for callers that span several backends.",
    )

    @classmethod
    def from_config(
        cls, config: "Config", factory: object | None = None, **settings: Any
    ) -> "BatchProcessor":
        """A processor sized by ``processing.max_concurrency`` and retried
        under ``retry.ingestion_item`` (the ingestion stages), for the calls
        of the language-model ``factory`` when given: its transient errors
        are retried (``transient_error_predicate``) and its request timeout
        of ingestion calls is the call timeout (:func:`call_timeout_for`)."""
        if factory is not None:
            settings.setdefault(
                "is_transient_error", transient_error_predicate(factory)
            )
            settings.setdefault("call_timeout_seconds", call_timeout_for(factory))
        return cls(
            max_concurrency=config.processing.max_concurrency,
            retry=config.retry.ingestion_item,
            **settings,
        )

    @staticmethod
    def _run_with_timeout(
        func: Callable[[], Any],
        timeout_seconds: float,
        label: str,
        calls: _ItemCalls | None = None,
    ) -> Any:
        """Run ``func`` under a wall-clock timeout.

        A hung model call (no completion despite an open socket) would
        otherwise block its worker indefinitely; this bounds it so the item
        can be retried. ``timeout_seconds <= 0`` runs ``func`` directly with
        no timeout.

        Python cannot kill a thread, so a timed-out call is abandoned, not
        cancelled. From then on nobody reads it: its stop (the deadline
        window it runs in, ``shared.query_stop.window_stop_scope``) is set,
        so the model
        clients send no further request for it (a resend of their own
        included), and the request in flight ends at the client's own
        timeout, which ``call_timeout_for`` makes the call timeout. An item
        is never in flight twice: with ``calls``, the item's next attempt
        first waits for its abandoned call to end (up to one more
        ``timeout_seconds``) and fails with ``ModelCallStillRunningError``
        if it has not, instead of resending the item beside it.
        """
        if calls is not None:
            calls.wait_for_abandoned(timeout_seconds, label)
        if timeout_seconds <= 0:
            return func()
        # NOT a `with` block: ThreadPoolExecutor.__exit__ calls
        # shutdown(wait=True), which JOINS the worker thread — so on timeout it
        # would block until the hung call actually returns, defeating the
        # whole point of the timeout. Instead abandon the doomed thread with
        # shutdown(wait=False, cancel_futures=True) so control returns to the
        # caller immediately for the item's retry.
        attempt = _Attempt()

        def run() -> Any:
            _ATTEMPT.set(attempt)  # in the worker's copy of the context
            # The call's timeout is a deadline window of it: once it passed,
            # every stop point under it (the model clients' before each
            # request, a resend included) ends the call.
            with window_stop_scope() as stop:
                attempt.bind(stop)
                return func()

        pool = ContextThreadPoolExecutor(max_workers=1)
        future = pool.submit(run)
        try:
            result = future.result(timeout=timeout_seconds)
        except concurrent.futures.TimeoutError as exc:
            pool.shutdown(wait=False, cancel_futures=True)
            if future.done():
                # ``func`` raised a TimeoutError of its own (the builtin is
                # concurrent.futures.TimeoutError): not ours.
                raise
            attempt.abandon()
            if calls is not None:
                calls.abandoned = future
            logger.warning(
                "'%s' exceeded the %ss call timeout; the abandoned call sends "
                "no further request and is retried once it ended",
                label,
                f"{timeout_seconds:g}",
            )
            raise TimeoutError(
                f"'{label}' exceeded the {timeout_seconds:g}s call timeout"
            ) from exc
        except BaseException:
            pool.shutdown(wait=False, cancel_futures=True)
            raise
        else:
            pool.shutdown(wait=False)
            return result

    def execute_with_fallback(
        self,
        items_to_process: list[Any],
        prepare_inputs_func: Callable[[list[Any]], list[dict[str, Any]]],
        sequential_func: Callable[[dict[str, Any]], Any],
        task_name: str,
        show_progress: bool = True,
        errors: dict[int, BaseException] | None = None,
        discards: dict[int, Callable[[], None]] | None = None,
        on_result: Callable[[int, Any], None] | None = None,
    ) -> list[Any]:
        """Call ``sequential_func`` once per item and retry failures.

        One pool keeps up to ``max_concurrency`` items in flight, starting the
        next item as soon as a slot frees up, so a slow item holds only its
        own slot. Each item is its own call under its own
        ``call_timeout_seconds``; an item whose call fails with a retryable
        error is retried alone, in its slot, under the processor's ``retry``
        (the ``retry.ingestion_item`` profile by default). Results are 1:1
        with the prepared inputs; an item that failed every attempt is
        :data:`BATCH_ITEM_FAILED`, and its last error is put in ``errors``
        (when given) under its index (classified by
        ``adapters.llm.retry.item_error_predicate``), and the responses its
        calls registered are discarded (:func:`discard_if_item_fails`). An
        item that succeeded gets, in ``discards`` (when given) under its
        index, the call that discards them: for a caller that rejects the
        result afterwards (a record it cannot build), so a re-run asks the
        model again instead of replaying it. ``on_result`` (when given) is
        called on the calling thread with the index and result of each item
        that succeeded, as it completes: the caller's own work on a result
        overlaps the calls still in flight instead of following the last.
        """
        with observability.span(
            "kg_rag.batch", task=task_name, items=len(items_to_process)
        ) as span:
            results = self._execute_with_fallback(
                items_to_process,
                prepare_inputs_func,
                sequential_func,
                task_name,
                show_progress,
                errors,
                discards,
                on_result,
            )
            span.set_attributes(_batch_outcome(items_to_process, results))
            return results

    def answered(
        self,
        item: Any,
        prepare_inputs_func: Callable[[list[Any]], list[dict[str, Any]]],
        sequential_func: Callable[[dict[str, Any]], Any],
        task_name: str,
        *,
        parsed: bool = False,
    ) -> bool:
        """Whether the model answered ``item``'s call, made as one of a batch
        (same timeout and retries): a response that does not parse or was
        cut off is an answer too, unless ``parsed``."""
        errors: dict[int, BaseException] = {}
        results = self.execute_with_fallback(
            [item], prepare_inputs_func, sequential_func, task_name, False, errors
        )
        return bool(results) and (
            results[0] is not BATCH_ITEM_FAILED
            or (
                not parsed
                and isinstance(
                    errors.get(0), OutputParserException | LLMOutputTruncatedError
                )
            )
        )

    def _execute_with_fallback(
        self,
        items_to_process: list[Any],
        prepare_inputs_func: Callable[[list[Any]], list[dict[str, Any]]],
        sequential_func: Callable[[dict[str, Any]], Any],
        task_name: str,
        show_progress: bool,
        errors: dict[int, BaseException] | None = None,
        item_discards: dict[int, Callable[[], None]] | None = None,
        on_result: Callable[[int, Any], None] | None = None,
    ) -> list[Any]:
        inputs = self._prepare(items_to_process, prepare_inputs_func, task_name)
        if not inputs:
            return []

        # Set when the calling thread abandons the batch (a stop, Ctrl-C):
        # the items still running make no further attempt, and a backoff
        # wait ends at once, so the pool shuts down after the calls in flight.
        abandoned = threading.Event()
        # Done at the same moment: ends an item's wait for its abandoned call.
        batch_stopped: concurrent.futures.Future[None] = concurrent.futures.Future()

        # Bound every item call by the wall-clock ceiling so a hung item
        # aborts and is retried instead of blocking.
        def timed_sequential_func(
            single_input: dict[str, Any], calls: _ItemCalls
        ) -> Any:
            responses = _ITEM_DISCARDS.get()
            if responses is not None:
                responses.attempt_starts()
            if abandoned.is_set():
                raise _BatchAbandoned
            return self._run_with_timeout(
                lambda: sequential_func(single_input),
                self.call_timeout_seconds,
                f"{task_name} item",
                calls,
            )

        retrying_sequential_func = self._create_retry_decorator(task_name, abandoned)(
            timed_sequential_func
        )

        # The calls of the items that failed while their abandoned call
        # still ran (ModelCallStillRunningError), by index: how it ended is
        # read once the batch is done (_settle_still_running).
        still_running: dict[int, tuple[_ItemCalls, BaseException]] = {}

        def process_one(idx: int, single_input: dict[str, Any]) -> Any:
            responses = _ItemResponses()
            token = _ITEM_DISCARDS.set(responses)
            calls = _ItemCalls(batch_stopped)
            try:
                result = retrying_sequential_func(single_input, calls)
                if item_discards is not None:
                    item_discards[idx] = responses.discard
                return result
            except _BatchAbandoned:
                responses.discard(failed_attempts_only=True)
                return BATCH_ITEM_FAILED
            except Exception as error:  # noqa: BLE001 - isolate one item's failure
                responses.discard()
                if errors is not None:
                    errors[idx] = error
                if isinstance(error, ModelCallStillRunningError):
                    still_running[idx] = (calls, error)
                else:
                    # The stage's ledger: what it failed with, if it fails.
                    record_failure(error)
                return self._failed(task_name, error)
            except BaseException:
                # A stop: what the failed attempts got is no answer.
                responses.discard(failed_attempts_only=True)
                raise
            finally:
                _ITEM_DISCARDS.reset(token)

        results: list[Any] = [BATCH_ITEM_FAILED] * len(inputs)
        progress = ProgressLogger(task_name, len(inputs))
        # The block cancels the queued items of a batch that is being
        # abandoned. On a stop (Ctrl-C, SIGTERM) it does not wait for the
        # running calls (a stop must not wait for a model call in flight); on
        # an error it waits for them (see ContextThreadPoolExecutor).
        with ContextThreadPoolExecutor(
            max_workers=min(self.max_concurrency, len(inputs))
        ) as executor:
            try:
                futures = {
                    executor.submit(process_one, idx, single_input): idx
                    for idx, single_input in enumerate(inputs)
                }
                for future in tqdm(
                    concurrent.futures.as_completed(futures),
                    total=len(futures),
                    desc=f"Processing: {task_name}",
                    disable=None if show_progress else True,
                ):
                    idx = futures[future]
                    results[idx] = future.result()
                    if on_result is not None and results[idx] is not BATCH_ITEM_FAILED:
                        on_result(idx, results[idx])
                    progress.update()
            except BaseException:
                # Nor start another attempt of the running ones.
                abandoned.set()
                batch_stopped.set_result(None)
                raise
        self._settle_still_running(task_name, still_running, errors)
        return self._completed(task_name, results)

    @staticmethod
    def _settle_still_running(
        task_name: str,
        still_running: dict[int, tuple[_ItemCalls, BaseException]],
        errors: dict[int, BaseException] | None,
    ) -> None:
        """Record the final error of each item that failed while its
        abandoned call still ran: the output truncation the call ended with
        since (the item's own error, ``_ItemCalls.own_outcome``), else the
        ``ModelCallStillRunningError`` it failed with."""
        settled = 0
        for idx, (calls, error) in sorted(still_running.items()):
            own = _ItemCalls.own_outcome(calls.abandoned)
            final = own if own is not None else error
            if own is not None:
                settled += 1
                if errors is not None:
                    errors[idx] = own
            record_failure(final)
        if settled:
            logger.warning(
                "%d items of '%s' failed while their call abandoned at the call "
                "timeout still ran, which then ended with its output cut off "
                "(the model's output-token limit): counted as an error of "
                "their own",
                settled,
                task_name,
            )

    def _prepare(
        self,
        items_to_process: list[Any],
        prepare_inputs_func: Callable[[list[Any]], list[dict[str, Any]]],
        task_name: str,
    ) -> list[dict[str, Any]]:
        if not items_to_process:
            return []
        inputs = prepare_inputs_func(items_to_process)
        if not inputs:
            logger.warning("No valid inputs prepared for '%s', skipping", task_name)
            return []
        logger.info(
            "Starting processing for '%s': %s items, up to %s at a time",
            task_name,
            len(inputs),
            self.max_concurrency,
        )
        return inputs

    def _failed(self, task_name: str, error: BaseException) -> Any:
        # The error's digest: a provider's message may quote the item's text
        # (the error itself at DEBUG).
        log_failure(
            logger,
            logging.ERROR,
            (
                "Item failed every attempt in '%s': %s"
                if self._is_retryable(error)
                else "Item failed in '%s' with a non-retryable error: %s"
            ),
            task_name,
            error=error,
        )
        return BATCH_ITEM_FAILED

    @staticmethod
    def _completed(task_name: str, results: list[Any]) -> list[Any]:
        logger.info(
            "Completed '%s': %s results, %s failed",
            task_name,
            len(results),
            sum(1 for result in results if result is BATCH_ITEM_FAILED),
        )
        return results

    def _is_retryable(self, exc: BaseException) -> bool:
        # A cancelled call (or Ctrl-C) is a stop, not a failure: retrying it
        # started the work again after the caller had given up.
        if not isinstance(exc, Exception) or isinstance(exc, _BatchAbandoned):
            return False
        # The same input hits the same output-token limit again, and a call
        # the usage limits refused is refused again.
        if isinstance(
            exc, LLMOutputTruncatedError | ModelCallStillRunningError
        ) or never_retried(exc):
            return False
        # A malformed LLM response or a hung call can succeed on a new attempt.
        if isinstance(exc, OutputParserException | TimeoutError):
            return True
        return self.is_transient_error is None or self.is_transient_error(exc)

    def _create_retry_decorator(
        self, operation_name: str, abandoned: threading.Event | None = None
    ) -> Callable[..., Any]:
        # The one retry loop (call_with_retry) under the one schedule of a
        # loop of its own (retry_wait: the attempts, the shared backoff, full
        # jitter by default here, and the budget), which spreads concurrent
        # retries, so a throttled Bedrock endpoint is not hammered in
        # lock-step. Only retryable errors are retried, so a permanent
        # failure (access denied, validation, missing model) fails fast. Once
        # ``abandoned`` is set no retry is made and a backoff wait ends. The
        # last attempt's error is raised unchanged.
        retry_policy = self.retry

        def next_wait(
            error: Exception, attempt: int, started_at: float
        ) -> float | None:
            if not self._is_retryable(error) or (
                abandoned is not None and abandoned.is_set()
            ):
                return None
            # No wait after output that did not parse (the model's answer,
            # which a new call may fix at once), else the backoff, which
            # waits out a throttled quota or a stalled model.
            delay = retry_wait(
                retry_policy,
                attempt,
                started_at,
                delay=0.0 if isinstance(error, OutputParserException) else None,
            )
            if delay is not None:
                logger.warning(
                    "Retrying '%s' (attempt %s failed). Waiting %.1fs",
                    operation_name,
                    attempt,
                    delay,
                )
            return delay

        # The waits go to the batch's abandon event: a wait ends once the
        # batch is abandoned.
        wait = abandoned.wait if abandoned is not None else None

        def decorator(func: Callable[..., Any]) -> Callable[..., Any]:
            if inspect.iscoroutinefunction(func):

                @functools.wraps(func)
                async def acall(*args: Any, **kwargs: Any) -> Any:
                    return await acall_with_retry(
                        functools.partial(func, *args, **kwargs), next_delay=next_wait
                    )

                return acall

            @functools.wraps(func)
            def call(*args: Any, **kwargs: Any) -> Any:
                return call_with_retry(
                    functools.partial(func, *args, **kwargs),
                    next_delay=next_wait,
                    wait=wait,
                )

            return call

        return decorator

    async def aexecute_with_fallback(
        self,
        items_to_process: list[Any],
        prepare_inputs_func: Callable[[list[Any]], list[dict[str, Any]]],
        sequential_func: Callable[..., Any],
        task_name: str,
        show_progress: bool = True,
        errors: dict[int, BaseException] | None = None,
        item_ids: Callable[[dict[str, Any]], Mapping[str, str]] | None = None,
    ) -> list[Any]:
        """The async :meth:`execute_with_fallback`, on the event loop.

        Each item is one awaited ``sequential_func`` call (``Runnable.ainvoke``),
        up to ``max_concurrency`` in flight; an item whose call fails with a
        retryable error is retried alone, under the processor's ``retry``
        (the ``retry.ingestion_item`` profile by default). An item that
        failed every attempt is :data:`BATCH_ITEM_FAILED`, its last
        error in ``errors`` (when given) under its index. ``item_ids`` names
        the ids of an item's input (a dataset's ``query_id``) that its log
        lines, its failure's included, carry.
        """
        with observability.span(
            "kg_rag.batch", task=task_name, items=len(items_to_process)
        ) as span:
            results = await self._aexecute_with_fallback(
                items_to_process,
                prepare_inputs_func,
                sequential_func,
                task_name,
                show_progress,
                errors,
                item_ids,
            )
            span.set_attributes(_batch_outcome(items_to_process, results))
            return results

    async def _aexecute_with_fallback(
        self,
        items_to_process: list[Any],
        prepare_inputs_func: Callable[[list[Any]], list[dict[str, Any]]],
        sequential_func: Callable[..., Any],
        task_name: str,
        show_progress: bool,
        errors: dict[int, BaseException] | None = None,
        item_ids: Callable[[dict[str, Any]], Mapping[str, str]] | None = None,
    ) -> list[Any]:
        inputs = self._prepare(items_to_process, prepare_inputs_func, task_name)
        if not inputs:
            return []

        retrying_sequential_func = self._create_retry_decorator(task_name)(
            sequential_func
        )
        semaphore = asyncio.Semaphore(self.max_concurrency)
        progress = ProgressLogger(task_name, len(inputs))

        with tqdm(
            total=len(inputs),
            desc=f"Processing: {task_name}",
            disable=None if show_progress else True,
        ) as bar:

            async def process_one(idx: int, single_input: dict[str, Any]) -> Any:
                ids = item_ids(single_input) if item_ids is not None else {}
                async with semaphore:
                    with bound_contextvars(**ids):
                        try:
                            result = await retrying_sequential_func(single_input)
                        except Exception as error:  # noqa: BLE001 - isolate one item
                            if errors is not None:
                                errors[idx] = error
                            result = self._failed(task_name, error)
                progress.update()
                bar.update()
                return result

            # The item tasks are awaited by a plain gather, not tqdm's (whose
            # own wrapper tasks, out of reach of the cancel, were left holding
            # an unretrieved exception when an item ended on a non-Exception):
            # gather retrieves every item's ending, and the rest are cancelled
            # and waited for.
            results: list[Any] = await gather_or_cancel(
                process_one(idx, single_input)
                for idx, single_input in enumerate(inputs)
            )
        return self._completed(task_name, results)


_FORMAT_INSTRUCTIONS = (
    "Return the completion as well-formed XML made of {sections}. Keep every "
    "element and all of its text, add nothing that is not in the completion, "
    "and open and close every tag. A section with nothing in it is the empty "
    "element (<{example}></{example}>), never text saying so. Return only the "
    "XML."
)
# Synthetic root the response is wrapped in before lxml recovery.
_RESPONSE_ROOT = b"llm_response"
# Only valid at the very start of a document, so not inside the wrapper.
_XML_DECLARATION = re.compile(r"<\?xml[^>]*\?>")
# `&` not starting one of the XML predefined or numeric character references.
_BARE_AMPERSAND = re.compile(r"&(?!(?:amp|lt|gt|quot|apos|#[0-9]+|#x[0-9a-fA-F]+);)")
# `<` not followed by what can start a tag, end tag, comment or declaration.
_TEXT_LESS_THAN = re.compile(r"<(?![A-Za-z_/!?])")
_TAG = re.compile(r"<(/?)([A-Za-z_][\w.\-:]*)([^<>]*)>")
# A tag as the last-resort fallbacks read one: possessive, and no `<` or `>`
# inside, so each scan is linear (a lazy `.*?>` backtracked cubically on
# many unclosed opening tags).
_FALLBACK_TAG = re.compile(r"<(/?)([a-zA-Z0-9_]++)([^<>]*+)>")


class _Element(NamedTuple):
    """A closed element the fallbacks found: its name, and where its opening
    tag starts, its content starts and ends, and its end tag ends."""

    tag: str
    start: int
    content_start: int
    content_end: int
    end: int


class _ElementScan:
    """The tags of one text, read once, for the regex-free fallbacks.

    :meth:`elements` is what ``re.findall(r"<(name)>(.*?)</\\1>")`` finds in
    a span of the text, in O(log n) per tag it reads. A span is read again
    for each element the fallbacks descend into, and every tag is read in
    only one span (the one it is directly inside), so a whole parse stays
    O(n log n) however deep the elements nest."""

    def __init__(self, text: str, *, attributes: bool = False) -> None:
        self.text = text
        self._openings: list[re.Match[str]] = []
        self._closings: defaultdict[str, list[int]] = defaultdict(list)
        for match in _FALLBACK_TAG.finditer(text):
            if match.group(1):
                if not match.group(3):
                    self._closings[match.group(2)].append(match.start())
            elif attributes or not match.group(3):
                self._openings.append(match)
        self._opening_starts = [match.start() for match in self._openings]

    def elements(self, start: int = 0, end: int | None = None) -> list[_Element]:
        """The elements ``<name>...</name>`` in ``text[start:end]``, left to
        right and not overlapping, each ending at the first ``</name>`` after
        its opening tag. An opening tag with no end tag after it in the span
        is skipped (``attributes`` also takes an opening tag with text after
        its name, ``<entity id="1">``)."""
        end = len(self.text) if end is None else end
        found: list[_Element] = []
        at = bisect.bisect_left(self._opening_starts, start)
        while at < len(self._openings) and self._opening_starts[at] < end:
            match = self._openings[at]
            name = match.group(2)
            ends = self._closings.get(name, [])
            close = bisect.bisect_left(ends, match.end())
            if close == len(ends) or ends[close] + len(name) + 3 > end:
                at += 1
                continue
            element_end = ends[close] + len(name) + 3
            found.append(
                _Element(name, match.start(), match.end(), ends[close], element_end)
            )
            at = bisect.bisect_left(self._opening_starts, element_end, lo=at + 1)
        return found

    def strip(self, start: int, end: int) -> tuple[int, int]:
        """The span ``text[start:end]`` without its surrounding whitespace."""
        # Index by index, not a slice: the fallbacks strip every element.
        text = self.text
        while start < end and text[start].isspace():
            start += 1
        while end > start and text[end - 1].isspace():
            end -= 1
        return start, end


_Frame = TypeVar("_Frame")


class _OpenElements(Generic[_Frame]):
    """The elements open at one point of a tag scan, innermost last, each
    with a name and a frame of the caller's state.

    The innermost open element of a name is found in O(1) (each name keeps
    where its open elements sit), and closing elements costs one step per
    element closed, so one scan over n tags takes O(n) however deep the
    elements nest. A list searched by name took O(depth) per tag, O(n^2) on
    a few thousand nested tags."""

    def __init__(self) -> None:
        self.names: list[str] = []
        self.frames: list[_Frame] = []
        self._at: defaultdict[str, list[int]] = defaultdict(list)

    def __len__(self) -> int:
        return len(self.names)

    def push(self, name: str, frame: _Frame) -> None:
        self._at[name].append(len(self.names))
        self.names.append(name)
        self.frames.append(frame)

    def innermost(self, name: str) -> int | None:
        """Where the innermost open element named ``name`` sits, if any."""
        at = self._at.get(name)
        return at[-1] if at else None

    def positions(self, name: str) -> list[int]:
        """Where the open elements named ``name`` sit, outermost first."""
        return self._at.get(name, [])

    def close_through(self, index: int) -> None:
        """Close the element at ``index`` and every element inside it."""
        while len(self.names) > index:
            self._at[self.names.pop()].pop()
            self.frames.pop()


def _holds_text_only(value: Any) -> bool:
    """Whether a parsed section is text without any element."""
    return isinstance(value, str) and _TAG.search(value) is None


# The most tokens (estimate_token_count) of a one-line text a section that
# lists elements may hold and still read as "nothing here" without a repair.
_NOTHING_MARKER_TOKENS = 3


def _says_nothing(text: str) -> bool:
    """Whether a list section's text is a short "nothing here" marker: one
    line of at most ``_NOTHING_MARKER_TOKENS`` estimated tokens ("None.",
    "없음", "なし", "Keine", "-"). Counted, not matched against a word list,
    so it reads the same in every language and script; a longer text may
    be the list written as prose and goes to the output fixer."""
    text = text.strip()
    return "\n" not in text and estimate_token_count(text) <= _NOTHING_MARKER_TOKENS


# Set by the output fixer around its last reading of a repaired answer whose
# list section still holds text only: the section is then read as empty and
# recorded (``SECTIONS_READ_EMPTY_KEY``) instead of failing the item.
READ_TEXT_SECTIONS_AS_EMPTY: ContextVar[bool] = ContextVar(
    "kg_rag_read_text_as_empty", default=False
)
# A call several batch items share is none of its first caller's item.
blank_in_shared_calls(_ITEM_DISCARDS, _ATTEMPT, READ_TEXT_SECTIONS_AS_EMPTY)
# The parse-result key listing the sections read as empty that way, for the
# extraction stats (``sections_read_empty_from_text``).
SECTIONS_READ_EMPTY_KEY = "#sections_read_empty_from_text"


class TextOnlySectionError(OutputParserException):
    """A section that lists elements holds text that is not a short "nothing
    here" marker: maybe the list written as prose, which the output fixer
    repairs once (``XMLOutputFixingParser``)."""


def _escape_markup(tag: str) -> str:
    """Return a tag as XML text (its ``<`` escaped)."""
    return tag.replace("<", "&lt;")


class _Section(NamedTuple):
    """One top-level occurrence of an expected section in a response."""

    tag: str
    start: int
    end: int
    closed: bool


def _content_elements(text: str, expected: set[str]) -> set[int]:
    """Where each element of ``text`` that is not an expected section but
    holds one as content starts: it is closed and has a closed child that is
    not an expected section either (a ``<finding>`` with its ``<summary>`` and
    ``<explanation>``). An expected tag inside one is not top-level. An
    element holding expected sections only (an ``<output>`` wrapper) or never
    closed (prose naming a tag) hides nothing."""
    open_elements: _OpenElements[list[Any]] = _OpenElements()  # [start, has content]
    containers: set[int] = set()
    for match in _TAG.finditer(text):
        is_close, name, rest = match.group(1), match.group(2), match.group(3)
        if not is_close:
            if not rest.rstrip().endswith("/"):
                open_elements.push(name, [match.start(), False])
            continue
        index = open_elements.innermost(name)
        if index is None:
            continue
        element_start, has_content = open_elements.frames[index]
        open_elements.close_through(index)
        if name not in expected:
            if has_content:
                containers.add(element_start)
            if open_elements:
                open_elements.frames[-1][1] = True
    return containers


# Per side of a long model answer in a DEBUG excerpt (output_excerpt).
_EXCERPT_CHARS = 2000


def output_excerpt(text: str) -> str:
    """``text`` for a DEBUG log of output that failed a check: whole up to
    twice ``_EXCERPT_CHARS``, else its start and end (where a correction or
    a cut shows). Model output can echo corpus text, so it is logged at
    DEBUG only."""
    if len(text) <= 2 * _EXCERPT_CHARS:
        return text
    return f"{text[:_EXCERPT_CHARS]}\n[...]\n{text[-_EXCERPT_CHARS:]}"


class RobustXMLOutputParser(XMLOutputParser):
    """Parse LLM XML into nested dicts, recovering from malformed output.

    Every path yields the same shape: an element's children keyed by tag, a
    repeated tag as a list, a leaf as its text. ``XMLOutputParser.parse`` is
    deliberately not used: it returns lists of one-key dicts
    (``{"claims": [{"claim": [{"subject": ...}, ...]}]}``) that the
    extractors cannot read, so a well-formed single-root response would parse
    into a different shape than a recovered one.

    ``container_tags`` are the expected sections that hold child elements
    (``<entities>`` holds ``<entity>`` elements; a ``<summary>`` holds
    text): one of them holding a short text only reads as empty, a longer
    text goes to the output fixer (``TextOnlySectionError``).
    """

    container_tags: frozenset[str] = frozenset()

    def get_format_instructions(self) -> str:
        """Instructions for the output fixer, naming the expected sections.

        ``XMLOutputParser``'s own text describes ``tags`` as one nesting path
        and prints "None" without them, which misleads a repair of a
        multi-section answer such as ``<entities>`` + ``<relationships>``.
        """
        tags = ", ".join(f"<{tag}>" for tag in self.tags or [])
        example = min(self.container_tags, default=None) or (self.tags or ["x"])[0]
        return _FORMAT_INSTRUCTIONS.format(
            sections=f"the top-level elements {tags}" if tags else "XML elements",
            example=example,
        )

    def parse(self, text: str) -> dict[str, Any]:
        """``text`` parsed (see the class docstring), in the expected shape.

        With expected sections (``tags``), one element wrapping them (an
        ``<output>`` around ``<entities>`` and ``<relationships>``) is
        unwrapped. A section of ``container_tags`` holding text without any
        element reads as empty when the text is a short "nothing here"
        marker (``_says_nothing``: a model says it in the language it
        writes, so it is counted, not matched against a word list); a longer
        text raises ``TextOnlySectionError``, for the output fixer, since it
        may be the list written as prose. Subclasses check the rest of the shape
        (``_check_shape``) and raise ``OutputParserException`` for output
        that parses but is not what the prompt asked for, as for output
        that does not parse, so the output fixer repairs it.
        """
        if not text.strip():
            # Nothing to recover (e.g. a thinking-only answer); the output
            # fixer skips it too, since it could only invent the structure.
            raise OutputParserException("The model returned no output", llm_output=text)
        answer = text
        text = self.final_answer(text)
        result = self._parse_elements(text)
        if self.tags and isinstance(result, dict):
            result = self._unwrapped(result)
            self._read_text_sections(result, answer)
        self._check_shape(result, text)
        return result

    def _read_text_sections(self, result: dict[str, Any], answer: str) -> None:
        """Empty each list section of ``result`` holding text only: at once
        for a "nothing here" marker; for other text only on the output
        fixer's last reading (``READ_TEXT_SECTIONS_AS_EMPTY``), recorded under
        ``SECTIONS_READ_EMPTY_KEY`` and logged with the section's name and
        length (never its text); else raise ``TextOnlySectionError``."""
        read_empty: list[str] = []
        for tag in sorted(self.container_tags & result.keys()):
            value = result[tag]
            if not _holds_text_only(value):
                continue
            if _says_nothing(value):
                logger.debug("XML section <%s> says it holds nothing: empty", tag)
            elif READ_TEXT_SECTIONS_AS_EMPTY.get():
                logger.warning(
                    "XML section <%s> still holds %s characters of text and no "
                    "element after the output fixer: read as empty",
                    tag,
                    len(value),
                )
                read_empty.append(tag)
            else:
                raise TextOnlySectionError(
                    f"the <{tag}> section holds {len(value)} characters of text "
                    "and no element",
                    llm_output=answer,
                )
            result[tag] = {}
        if read_empty:
            result[SECTIONS_READ_EMPTY_KEY] = read_empty

    def _check_shape(self, result: dict[str, Any], text: str) -> None:
        """Raise ``OutputParserException`` when ``result`` (parsed from
        ``text``) is not the shape the prompt asks for. Every shape passes
        here; parsers of one prompt's answer override it."""

    def _unwrapped(self, result: dict[str, Any]) -> dict[str, Any]:
        """``result`` without the one element wrapping the expected
        sections: when no expected section is at the top level and exactly
        one top-level element holds some, its children."""
        expected = set(self.tags or ())
        if not expected or expected & result.keys():
            return result
        wrappers = [
            value
            for value in result.values()
            if isinstance(value, dict) and expected & value.keys()
        ]
        if len(wrappers) != 1:
            return result
        logger.debug("XML output wraps its sections in one element: unwrapped")
        return wrappers[0]

    def _parse_elements(self, text: str) -> dict[str, Any]:
        """``text`` parsed by the first recovery method that succeeds: lxml
        recovery, then the regex fallbacks. Raise ``OutputParserException``
        when none does."""
        original_sections = self._detect_xml_sections(text)
        if unclosed := sorted(
            tag
            for tag in original_sections & set(self.tags or ())
            if not re.search(rf"</{re.escape(tag)}\s*>|<{re.escape(tag)}\s*/>", text)
        ):
            # A response cut off with no stop reason (a server-side output
            # cap reported as a normal stop) parses into the part before the
            # cut; TruncationGuard catches only a reported cut.
            logger.warning(
                "XML output ends with %s unclosed: the response may have been "
                "cut off; what parsed before the cut is kept",
                ", ".join(f"<{tag}>" for tag in unclosed),
            )

        try:
            result = self._unwrapped(
                self._parse_top_level_elements(
                    self._clean_xml_for_lxml(text, self.tags or ())
                )
            )
            if self._sections_preserved(original_sections, result):
                return result
            raise ValueError("Missing sections in lxml result")
        except Exception as e:  # noqa: BLE001 - the next parse fallback runs
            logger.debug(
                "LXML recovery parsing failed: %s: %s. Trying XML fallback...",
                type(e).__name__,
                e,
            )

        try:
            fallback_result = self._extract_xml_fallback(text)
            if fallback_result:
                return fallback_result
        except Exception as e:  # noqa: BLE001 - the next parse fallback runs
            logger.debug(
                "XML fallback extraction failed: %s: %s. Trying tags fallback...",
                type(e).__name__,
                e,
            )

        try:
            fallback_result = self._extract_tags_fallback(text)
            if fallback_result:
                return fallback_result
        except Exception as e:  # noqa: BLE001 - reported below
            logger.debug(
                "Tags fallback extraction failed: %s: %s. All methods exhausted.",
                type(e).__name__,
                e,
            )

        # Model output can echo corpus or query text: only its size reaches
        # ERROR and the exception message; the text itself is DEBUG-only (and
        # carried on ``llm_output`` for OutputFixingParser).
        logger.error(
            "All XML parsing attempts failed for content: %s", text_digest(text)
        )
        logger.debug("Unparseable XML content: '%s'", text[:200])
        # OutputParserException (a ValueError) is what OutputFixingParser
        # catches to run its repair LLM; a bare ValueError bypassed it.
        raise OutputParserException(
            "Failed to parse XML after multiple attempts "
            f"(content {text_digest(text)})",
            llm_output=text,
        )

    def final_answer(self, text: str) -> str:
        """``text`` with each expected section (``tags``) written more than
        once reduced to its last complete occurrence.

        A model can correct itself: a whole answer, a line such as
        "Correction: ... the corrected, final output:", then the answer
        again. Parsed as one response, every section of it is a list of two,
        which no extractor reads. The answer the model ends on is the one it
        means, so each repeated section keeps its last occurrence that is
        closed, or its last one when none is. A section written once is kept
        as it is, as is a response that repeats none (returned unchanged): a
        single answer cut off is still parsed, and flagged, as before. Only
        sections opened at the start of a line count (or written in full
        again after prose on the line of a closed one: a correction), so
        prose naming a tag ("the <relationships> above") does not, and only
        top-level ones, so a ``<summary>`` inside ``<findings>`` is not a
        second ``<summary>``.
        """
        sections = self._top_level_sections(text)
        counts = Counter(section.tag for section in sections)
        repeated = ", ".join(
            f"<{tag}>" for tag, count in sorted(counts.items()) if count > 1
        )
        if not repeated:
            return text
        kept: dict[str, _Section] = {}
        for section in sections:
            earlier = kept.get(section.tag)
            if section.closed or earlier is None or not earlier.closed:
                kept[section.tag] = section
        last = {section.tag: section for section in sections}
        if cut := sorted(
            tag for tag, section in kept.items() if section is not last[tag]
        ):
            logger.warning(
                "XML output repeats %s and its last %s is unclosed (cut off?): "
                "the last complete one is parsed",
                repeated,
                ", ".join(f"<{tag}>" for tag in cut),
            )
        else:
            logger.info(
                "XML output repeats %s (the model corrected its answer): the "
                "last complete one is parsed",
                repeated,
            )
        return "\n".join(
            text[section.start : section.end]
            for section in sorted(kept.values(), key=lambda s: s.start)
        )

    def sections_closed(self, text: str) -> bool:
        """Whether every expected section (``tags``) ``text`` opens has a
        closed top-level occurrence: the answer parsed is complete, not cut
        off (as by a server-side output cap reported as a normal stop)."""
        sections = self._top_level_sections(text)
        closed = {section.tag for section in sections if section.closed}
        return bool(sections) and all(section.tag in closed for section in sections)

    def _top_level_sections(self, text: str) -> list[_Section]:
        """:meth:`_sections_of` the expected sections (``tags``) in ``text``.

        Computed once per response: a parse reads them three times (the
        final answer, the shape check and whether the sections closed)."""
        return list(self._sections_of(tuple(self.tags or ()), text))

    # The responses of the parses in flight (an ingestion stage parses up to
    # processing.max_concurrency at once), a few hundred KB.
    @staticmethod
    @functools.lru_cache(maxsize=64)
    def _sections_of(tags: tuple[str, ...], text: str) -> tuple[_Section, ...]:
        """The top-level occurrences of the expected sections (``tags``) in
        ``text``, in order: where each starts and ends, and whether it was
        closed. An end tag closes the innermost open section of its name and
        any opened inside it; an opening tag of the open top-level section's
        name starts a new occurrence (the open one was cut short), as
        sections never nest in one of their own name.

        A section starts at the start of a line or right after a closed one
        (whitespace between them only, as a one-line answer writes them), or
        mid-line when it repeats a closed one in full (a correction after
        prose: ``_repeats_closed_section``). An
        expected tag inside another element (``<summary>`` in a ``<finding>``
        written without its ``<findings>``) is not top-level; an element that
        holds expected sections only (an ``<output>`` wrapper) does not hide
        them."""
        expected = set(tags)
        if not expected:
            return ()
        containers = _content_elements(text, expected)
        sections: list[_Section] = []
        stack: _OpenElements[None] = _OpenElements()
        outer: _OpenElements[None] = _OpenElements()  # containers outside sections
        closed: set[str] = set()  # the sections closed at the top level so far
        last_end_tags: dict[str, int] = {}
        start = 0
        after_section = -1  # where the last closed top-level section ended
        previous_end = 0  # where the tag before this one ended
        # Each tag reads only the text since the tag before it, and the end
        # tags of a name are found once: one pass is O(n) (slicing back to
        # the line start or the last section was O(n^2) on a long line).
        for match in _TAG.finditer(text):
            gap_start, previous_end = previous_end, match.end()
            is_close, name, rest = match.group(1), match.group(2), match.group(3)
            if name not in expected:
                if stack:
                    continue
                if is_close:
                    if (index := outer.innermost(name)) is not None:
                        outer.close_through(index)
                elif match.start() in containers:
                    outer.push(name, None)
                continue
            if outer:
                continue
            if is_close:
                if (index := stack.innermost(name)) is not None:
                    stack.close_through(index)
                    if not stack:
                        sections.append(_Section(name, start, match.end(), True))
                        closed.add(name)
                        after_section = match.end()
                continue
            self_closing = rest.rstrip().endswith("/")
            gap = text[gap_start : match.start()]
            # Only whitespace before the tag on its line: every tag is text
            # that is not whitespace, so a line start since the tag before.
            line = gap.rfind("\n")
            starts_line = (
                not gap[line + 1 :].strip()
                if line >= 0
                else gap_start == 0 and not gap.strip()
            )
            if stack and not (name == stack.names[0] and starts_line):
                if not self_closing:
                    stack.push(name, None)
                continue
            if not stack and not (
                starts_line
                or (gap_start == after_section and not gap.strip())
                or RobustXMLOutputParser._repeats_closed_section(
                    text, match, closed, last_end_tags
                )
            ):
                continue
            if stack:
                sections.append(_Section(stack.names[0], start, match.start(), False))
                stack = _OpenElements()
            if self_closing:
                sections.append(_Section(name, match.start(), match.end(), True))
                closed.add(name)
                after_section = match.end()
            else:
                stack, start = _OpenElements(), match.start()
                stack.push(name, None)
        if stack:
            sections.append(_Section(stack.names[0], start, len(text), False))
        return tuple(sections)

    @staticmethod
    def _repeats_closed_section(
        text: str,
        match: re.Match[str],
        closed: set[str],
        last_end_tags: dict[str, int],
    ) -> bool:
        """Whether a mid-line opening tag starts a section again: one already
        closed at the top level (``closed``), written in full again
        (self-closing, or an end tag of its name follows), as a model
        correcting itself after prose on the same line ("... Sorry,
        correction: <entities>") does. Prose naming a section ("the
        <entities> above") writes no end tag. ``last_end_tags`` caches where
        the last end tag of each name starts (-1: none), so the text is
        searched once per name, not once per tag."""
        name = match.group(2)
        if name not in closed:
            return False
        if name not in last_end_tags:
            last_end_tags[name] = max(
                (
                    end_tag.start()
                    for end_tag in re.finditer(rf"</{re.escape(name)}\s*>", text)
                ),
                default=-1,
            )
        return (
            match.group(3).rstrip().endswith("/") or last_end_tags[name] >= match.end()
        )

    def _detect_xml_sections(self, text: str) -> set[str]:
        """The sections of ``text`` a parse result must keep to be accepted.

        With expected top-level ``tags``, only those count, closed or not: a
        nested element (``<relationship>`` inside ``<relationships>``) is not
        a section, and an expected last section the model left unclosed is
        still one. Without ``tags``, every closed element counts.
        """
        if self.tags:
            return {
                tag for tag in self.tags if re.search(rf"<{re.escape(tag)}[\s/>]", text)
            }
        return {element.tag for element in _ElementScan(text).elements()}

    @staticmethod
    def _sections_preserved(
        original_sections: set[str], parsed_result: dict[str, Any]
    ) -> bool:
        if not original_sections:
            return True

        parsed_sections = (
            set(parsed_result.keys()) if isinstance(parsed_result, dict) else set()
        )
        missing_sections = original_sections - parsed_sections

        if missing_sections:
            return False
        return True

    @staticmethod
    def _extract_xml_fallback(text: str) -> dict[str, Any] | None:
        result = {}

        try:
            scan = _ElementScan(text)
            for section in scan.elements():
                section_result = RobustXMLOutputParser._section_of(
                    scan, section.content_start, section.content_end
                )
                # An empty section is an empty answer (e.g. a chunk with no
                # relationships), kept as {} like the lxml path does, so a
                # response of only empty sections still parses.
                result[section.tag] = {} if section_result is None else section_result

            return result if result else None

        except Exception:  # noqa: BLE001 - the next parse fallback runs
            return None

    @staticmethod
    def _parse_xml_section(
        content: str,
    ) -> dict[str, Any] | list[dict[str, Any]] | None:
        return RobustXMLOutputParser._section_of(_ElementScan(content), 0, len(content))

    @staticmethod
    def _section_of(
        scan: _ElementScan, start: int, end: int
    ) -> dict[str, Any] | list[dict[str, Any]] | None:
        start, end = scan.strip(start, end)
        if start == end:
            return None

        child_matches = scan.elements(start, end)

        if not child_matches:
            return {"#text": scan.text[start:end]}

        children_by_tag = defaultdict(list)
        for child in child_matches:
            parsed_child = RobustXMLOutputParser._element_of(
                scan, child.content_start, child.content_end
            )
            children_by_tag[child.tag].append(parsed_child)

        result = {}
        for tag, children in children_by_tag.items():
            result[tag] = children[0] if len(children) == 1 else children

        if len(children_by_tag) == 1:
            child_tag = list(children_by_tag.keys())[0]
            children = children_by_tag[child_tag]
            if len(children) > 1:
                return {child_tag: children}

        return result

    @staticmethod
    def _parse_xml_element(content: str) -> dict[str, Any] | str:
        return RobustXMLOutputParser._element_of(_ElementScan(content), 0, len(content))

    @staticmethod
    def _element_of(scan: _ElementScan, start: int, end: int) -> dict[str, Any] | str:
        start, end = scan.strip(start, end)
        if start == end:
            return ""

        nested_matches = scan.elements(start, end)

        if not nested_matches:
            return scan.text[start:end]

        result: dict[str, Any] = {}
        for nested in nested_matches:
            nested_tag = nested.tag
            parsed_nested = RobustXMLOutputParser._element_of(
                scan, nested.content_start, nested.content_end
            )

            if nested_tag in result:
                if not isinstance(result[nested_tag], list):
                    result[nested_tag] = [result[nested_tag]]
                result[nested_tag].append(parsed_nested)
            else:
                result[nested_tag] = parsed_nested

        # The text around the elements (one pass, not a replace per element).
        bounds = [start, *(at for n in nested_matches for at in (n.start, n.end)), end]
        text_content = "".join(
            scan.text[bounds[i] : bounds[i + 1]] for i in range(0, len(bounds), 2)
        ).strip()

        if text_content and result:
            result["#text"] = text_content
        elif text_content and not result:
            return text_content

        return result

    @staticmethod
    def _clean_xml_for_lxml(text: str, known_tags: Iterable[str] = ()) -> bytes:
        """Strip control characters and the XML declaration, escape text markup.

        A bare ``&`` (not starting an XML entity) and a ``<`` that cannot start
        a tag are text in LLM output ("AT&T", "budget < 5M"); lxml recovery
        would drop them and the word after them. ``known_tags`` are element
        names the caller expects, which are never escaped as text.
        """
        text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", "", text)
        text = _XML_DECLARATION.sub("", text)
        text = _BARE_AMPERSAND.sub("&amp;", text)
        text = _TEXT_LESS_THAN.sub("&lt;", text)
        text = RobustXMLOutputParser._drop_unmatched_closing_tags(text, known_tags)
        return text.strip().encode("utf-8")

    @staticmethod
    def _structural_tag_names(text: str) -> set[str]:
        """Names of the opening tags that sit in element structure, not in text.

        A tag is structural when only whitespace separates it from the
        previous end tag or structural opening tag (or the start of the
        text): ``<entity>\\n<name>`` is markup, ``Optional<User>`` and
        ``uses <br> tag`` are not. The names found this way are the response's
        element vocabulary.
        """
        names: set[str] = set()
        prev_end = 0
        prev_structural = True
        for match in _TAG.finditer(text):
            is_close, name = match.group(1), match.group(2)
            gap_is_blank = not text[prev_end : match.start()].strip()
            if is_close:
                prev_structural = True
            else:
                prev_structural = gap_is_blank and prev_structural
                if prev_structural:
                    names.add(name)
            prev_end = match.end()
        return names

    @staticmethod
    def _drop_unmatched_closing_tags(text: str, known_tags: Iterable[str] = ()) -> str:
        """Make the element nesting well formed before lxml recovery.

        Models sometimes emit an end tag whose name matches nothing open: a
        stray ``</entity_placeholder>`` inside a ``<relationship>``, or a
        misnamed close such as ``<strength>7</strong>`` or ``</entity>`` for
        ``</relationship>``. lxml recovery neither drops such a tag nor closes
        the elements it skips, so every later sibling ends up nested inside
        the open element and is lost. Field text can also hold tag-like
        sequences (``Optional<User>``, ``<br>``) that are not markup. Here:

        - an end tag naming an open element closes the elements above it
          explicitly, as XML nesting implies;
        - an unmatched end tag repeating the element just closed (nothing
          opened since) is dropped as a duplicate close;
        - any other unmatched end tag closes the innermost open element only
          when that element is a leaf field (no child elements) and the
          field's own end tag does not follow it (the misnamed close
          ``<strength>7</strong>``); in a record (an element with children)
          or with nothing open it is dropped, so a stray tag between two
          fields does not end the record early;
        - an opening tag naming an open record (an element with children)
          closes that record first: records never nest in one with their own
          name, so ``</entity>`` written for ``</relationship>`` followed by
          the next ``<relationship>`` still yields two records;
        - inside a field that already has text, an opening tag that is
          neither in ``known_tags`` nor in the response's structural
          vocabulary (see ``_structural_tag_names``) is text, escaped along
          with its matching end tag, so ``Optional<User>``, ``<br>`` and
          ``<T>`` stay in the field verbatim.

        Any other ``<`` left in text is escaped too.
        """
        vocabulary = RobustXMLOutputParser._structural_tag_names(text) | set(known_tags)
        # Per open element: [has_child, has_text, escaped tag names (counts)].
        stack: _OpenElements[list[Any]] = _OpenElements()
        last_closed = ""
        out: list[str] = []
        pos = 0
        matches = list(_TAG.finditer(text))

        def close_through(index: int) -> str:
            nonlocal last_closed
            closes = [f"</{name}>" for name in reversed(stack.names[index:])]
            last_closed = stack.names[index]
            stack.close_through(index)
            if stack:
                stack.frames[-1][0] = True
            return "".join(closes)

        def next_tag_closes_innermost(i: int) -> bool:
            if i + 1 >= len(matches):
                return False
            following = matches[i + 1]
            return bool(following.group(1)) and following.group(2) == stack.names[-1]

        for i, match in enumerate(matches):
            is_close, name, rest = match.group(1), match.group(2), match.group(3)
            tag = match.group(0)
            segment = text[pos : match.start()]
            segment = re.sub(r"<(?![!?])", "&lt;", segment)
            if stack and segment.strip():
                stack.frames[-1][1] = True
            top = stack.frames[-1] if stack else None
            if is_close:
                if top is not None and top[2][name]:
                    top[2][name] -= 1
                    tag = _escape_markup(tag)
                elif (index := stack.innermost(name)) is not None:
                    tag = close_through(index)
                elif top is None or name == last_closed or top[0]:
                    tag = ""
                elif next_tag_closes_innermost(i):
                    tag = ""
                else:
                    tag = close_through(len(stack) - 1)
            elif top is not None and top[1] and not top[0] and name not in vocabulary:
                if not rest.rstrip().endswith("/"):
                    top[2][name] += 1
                tag = _escape_markup(tag)
            else:
                prefix = ""
                # Every open element but the innermost has a child (the one
                # opened in it), so this looks at two elements at most.
                for index in reversed(stack.positions(name)):
                    if stack.frames[index][0]:
                        prefix = close_through(index)
                        break
                if stack:
                    stack.frames[-1][0] = True
                last_closed = ""
                if not rest.rstrip().endswith("/"):
                    stack.push(name, [False, False, Counter()])
                tag = prefix + tag
            out.append(segment)
            out.append(tag)
            pos = match.end()
        out.append(re.sub(r"<(?![!?])", "&lt;", text[pos:]))
        return "".join(out)

    @classmethod
    def _parse_top_level_elements(cls, xml_bytes: bytes) -> dict[str, Any]:
        """Parse every top-level element of the response, keyed by tag.

        The response is wrapped in one synthetic root, so a multi-section
        answer (``<entities>`` then ``<relationships>``) and a run of repeated
        siblings (``<line_number>`` without its ``<chunk_boundaries>``) parse
        like a single-root one instead of keeping only the first element.
        Prose around the elements is ignored.
        """
        wrapped = b"<%s>%s</%s>" % (_RESPONSE_ROOT, xml_bytes, _RESPONSE_ROOT)
        elements = cls._try_lxml_recover_parse(wrapped)[_RESPONSE_ROOT.decode()]
        if isinstance(elements, dict):
            elements.pop("#text", None)
        if not elements or not isinstance(elements, dict):
            raise ValueError("No XML element in the response")
        return elements

    @staticmethod
    def _try_lxml_recover_parse(xml_bytes: bytes) -> dict[str, Any]:
        # Model output is untrusted: a DOCTYPE in it must not read a file or
        # URL (XXE) or expand entities. lxml >= 5 already skips external
        # entities by default; pinned here so no default change re-enables it.
        parser = etree.XMLParser(
            recover=True, encoding="utf-8", resolve_entities=False, no_network=True
        )
        tree = etree.fromstring(xml_bytes, parser=parser)

        if tree is None:
            raise ValueError("lxml parser recovered a null tree")

        def _convert_etree_to_dict(element: etree._Element) -> dict[str, Any]:
            result: dict[str, Any] = {}
            children = list(element)

            if children:
                child_dict = defaultdict(list)
                for child in children:
                    child_result = _convert_etree_to_dict(child)
                    for key, value in child_result.items():
                        child_dict[key].append(value)

                processed_children = {
                    key: val[0] if len(val) == 1 else val
                    for key, val in child_dict.items()
                }
                result[element.tag] = processed_children
            else:
                result[element.tag] = {}

            if element.attrib:
                if not isinstance(result[element.tag], dict):
                    result[element.tag] = {"#text": result[element.tag]}
                if isinstance(result[element.tag], dict):
                    result[element.tag].update(
                        {f"@{k}": v for k, v in element.attrib.items()}
                    )

            if element.text and element.text.strip():
                text = element.text.strip()
                if not result[element.tag]:
                    result[element.tag] = text
                elif isinstance(result[element.tag], dict):
                    if "#text" not in result[element.tag]:
                        result[element.tag]["#text"] = text

            if not result[element.tag]:
                result[element.tag] = {}

            return result

        return _convert_etree_to_dict(tree)

    @staticmethod
    def _extract_tags_fallback(text: str) -> dict[str, Any] | None:
        matches = _ElementScan(text, attributes=True).elements()

        if not matches:
            return None

        content_map = defaultdict(list)
        for element in matches:
            stripped_content = text[element.content_start : element.content_end].strip()
            if stripped_content:
                content_map[element.tag].append(stripped_content)

        if not content_map:
            return None

        result = {
            key: val[0] if len(val) == 1 else val for key, val in content_map.items()
        }

        return result


_JSON_FORMAT_INSTRUCTIONS = (
    "Return the completion as one JSON object{keys}. Keep every value it "
    "states, add nothing it does not state, and use double quotes. Return "
    "only the JSON."
)


class LLMJsonOutputParser(BaseOutputParser[Any]):
    """Parse a JSON object answer with :func:`parse_model_object`: the one
    reading of model JSON every prompt shares.

    LangChain's ``JsonOutputParser`` reads the first object of a response
    that holds several, so a model that corrects itself ("Correction: ...
    final output:" and the object again) was read by its superseded answer,
    and refuses what other model families write (a trailing comma, a Python
    dict, comments). With ``answer_keys``, the last object holding any of
    them is read; with ``schema`` (a Pydantic model) the answer is that
    model. Raises ``OutputParserException`` when nothing parses, which an
    output fixer (``create_json_output_parser``) repairs; ``instructions``
    is added to what the fixer is told (e.g. a prompt's sentinel).
    """

    answer_keys: tuple[str, ...] = ()
    schema_model: type[BaseModel] | None = None
    instructions: str = ""

    def parse(self, text: str) -> Any:
        if not text.strip():
            raise OutputParserException("The model returned no output", llm_output=text)
        try:
            return parse_model_object(text, self.schema_model, self.answer_keys)
        except ValueError as e:
            raise OutputParserException(
                f"The answer is not a JSON object (content {text_digest(text)}): {e}",
                llm_output=text,
            ) from e

    def get_format_instructions(self) -> str:
        keys = (
            " with the keys " + ", ".join(f'"{k}"' for k in self.answer_keys)
            if self.answer_keys
            else ""
        )
        text = _JSON_FORMAT_INSTRUCTIONS.format(keys=keys)
        return f"{text} {self.instructions}" if self.instructions else text

    @property
    def _type(self) -> str:
        return "llm_json"


# NOTE: the Bedrock-coupled chain builders (`setup_chain`,
# `create_robust_xml_output_parser`) moved to
# `unified_kg_rag.adapters.llm.chain_factory` so this kernel module stays free of
# any adapter dependency (hexagonal dependency rule). Import them from there.


def with_callback(
    callbacks: Any, handler: BaseCallbackHandler, *, first: bool = False
) -> Any:
    """``callbacks`` (None, a handler list or a manager) plus ``handler``,
    after the others or, ``first``, before them (a handler that may refuse
    the call, so that no other one sees it start).

    Never mutates the caller's value: a manager is caller-owned and may be
    shared by other models, which must not pick up this model's handler.
    """
    if callbacks is None:
        return [handler]
    if isinstance(callbacks, BaseCallbackManager):
        manager = callbacks.copy()
        if first:
            # copy() copied the lists: the caller's manager keeps its own.
            manager.handlers = [handler, *manager.handlers]
        else:
            manager.add_handler(handler, inherit=False)
        return manager
    return [handler, *callbacks] if first else [*callbacks, handler]
