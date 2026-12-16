# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""A LangChain callback handler that counts each chat model call's usage,
and the embedding adapters' request counter (:func:`record_embedding_request`).

Attached by the model factories to every chat model, tracing on or off: each
call is counted in the open ``shared.usage`` scopes (see that module) when it
starts, at an estimate of its prompt's tokens, and settled when it ends with
the tokens the response reports (parsed as the tracing handler parses them,
``response_token_usage``: prompt-cache reads and writes apart too) and the
requests botocore resent inside it (``request_retries``). A response the
LLM response cache served counts as a cache hit instead, a call that failed
before its response started as ``failed_calls`` only; a call still running
or cancelled in flight, one that failed once its response had started (a
streamed chunk arrived: the model read the prompt, so a retried stream's
attempts count in the usage; a query's limits count a retried call once,
``shared.usage.RetriedCall``), or one whose response
reports no token usage (a model or server that returns none), keeps its estimate
(``estimated_calls``; the output tokens of such a response are estimated
from its text, a cancelled stream's from the chunks that arrived before the
cancel). LangChain
reports no end or error for a call whose task was cancelled, so such a call
is settled when its task ends. Outside a scope a call costs one
context-variable read.

A call past a scope's limits (``shared.usage.UsageLimits``: a query's
``search.query_max_*``, an ingestion run's ``processing.max_run_*``) is
refused at its start: the handler raises the refusal (``raise_error``), so
LangChain sends no request. Nothing else it does raises: an error of its
own accounting is logged, as LangChain logs a handler's error, and the
call goes on.
"""

from __future__ import annotations

import asyncio
import functools
import logging
import threading
from collections import OrderedDict
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from functools import partial
from typing import Any, ClassVar, ParamSpec
from uuid import UUID

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.messages import BaseMessage
from langchain_core.outputs import LLMResult

from unified_kg_rag.adapters.llm.token_estimate import estimate_token_count
from unified_kg_rag.adapters.observability.langchain_callback import (
    error_retry_attempts,
    response_retry_attempts,
    response_token_usage,
)
from unified_kg_rag.shared import get_logger, usage
from unified_kg_rag.shared.logging import log_failure, warn_once

logger = get_logger(__name__)


def record_embedding_request(
    model_id: str, texts: Sequence[str], reported_tokens: Any = None
) -> None:
    """Count one embedding request that returned in the open usage scopes
    (``shared.usage.record_embedding_call``): its input tokens as the
    provider reported them (an int), else estimated from ``texts``. The
    embedding adapters of every provider call it once per request."""
    if usage.current_meter() is None:
        return
    reported = isinstance(reported_tokens, int) and not isinstance(
        reported_tokens, bool
    )
    usage.record_embedding_call(
        model_id,
        input_tokens=(
            int(reported_tokens)
            if reported
            else sum(estimate_token_count(t) for t in texts)
        ),
        estimated=not reported,
    )


# The local token estimate's drift from what a model reports: past this
# many calls, a reported-to-estimated input ratio this far from 1 (either
# way) logs one WARNING per model.
ESTIMATE_DRIFT_MIN_CALLS = 20
ESTIMATE_DRIFT_RATIO = 2.0


def _served_from_cache(response: LLMResult) -> bool:
    return any(
        (generation.generation_info or {}).get(usage.CACHED_RESPONSE_KEY)
        for generations in response.generations
        for generation in generations
    )


def _estimated_output_tokens(response: LLMResult) -> int:
    """The tokens of the response's text, estimated as a prompt's are."""
    return sum(
        estimate_token_count(generation.text)
        for generations in response.generations
        for generation in generations
    )


_P = ParamSpec("_P")


def _logged(hook: Callable[_P, None]) -> Callable[_P, None]:
    """``hook`` with its errors logged, never raised: the handler raises
    only a limit's refusal (``raise_error`` would raise any)."""

    @functools.wraps(hook)
    def run(*args: _P.args, **kwargs: _P.kwargs) -> None:
        try:
            hook(*args, **kwargs)
        except Exception as e:  # noqa: BLE001 - accounting never fails a call
            log_failure(
                logger,
                logging.WARNING,
                "Error in UsageCallbackHandler.%s callback: %s",
                hook.__name__,
                error=e,
            )

    return run


def _current_task() -> asyncio.Future[Any] | None:
    """The task running here, if any."""
    try:
        return asyncio.current_task()
    except RuntimeError:  # no running loop in this thread
        return None


@dataclass
class _Tracked:
    """A call started and not yet settled, and the text of the chunks that
    arrived (its response started once one did)."""

    call: usage.LLMCall
    streamed: bool = False
    chunks: list[str] = field(default_factory=list)

    def finish_streamed(self, request_retries: int = 0) -> None:
        """Settle a call whose response started and returned no usage
        (failed or cancelled mid-stream): at its start estimate, with the
        output it streamed estimated from the chunks that arrived."""
        self.call.finish_estimated(
            output_tokens=estimate_token_count("".join(self.chunks)),
            request_retries=request_retries,
        )


def _chunk_text(token: Any, chunk: Any) -> str:
    """The text a streamed chunk carries: its generation's ``text`` (content
    blocks read as text), else the token when it is a string."""
    text = getattr(chunk, "text", None)
    if isinstance(text, str):
        return text
    return token if isinstance(token, str) else ""


class UsageCallbackHandler(BaseCallbackHandler):
    """Record each finished call of one model (``model_id``, built for
    ``role``) in the caller's usage scopes."""

    # In the caller's context, where its usage scope is open.
    run_inline = True
    # What a model factory's caller checks for: the model's calls are
    # counted (adapters.llm.chain_factory warns of a model without one).
    counts_usage = True
    # A call past a scope's limits must not be sent: LangChain raises what a
    # handler raises only with this set. Every hook but the refusal logs its
    # own errors (_logged).
    raise_error = True

    # Calls kept unsettled per handler: a call whose task never ends, or
    # one started outside a task, may never settle, so past this the oldest
    # are let go (they stay counted as estimated).
    MAX_UNSETTLED: ClassVar[int] = 4096

    def __init__(self, model_id: str, *, role: str, probes_cache: bool = False) -> None:
        self.model_id = model_id
        self.role = role
        # A response cache looks this model's calls up before sending them
        # (shared.usage.cache_probed): a hit takes no limit's room.
        self.probes_cache = probes_cache
        # The calls started and not yet settled, by run id, oldest first:
        # what the handler holds is bounded by MAX_UNSETTLED.
        self._calls: OrderedDict[UUID, _Tracked] = OrderedDict()
        # The task each call started in, and the callback that lets the call
        # go when that task ends (removed when the call settles).
        self._tasks: dict[UUID, tuple[asyncio.Future[Any], Callable[..., None]]] = {}
        self._lock = threading.Lock()
        # The calls with reported usage and their estimated and reported
        # input tokens, for the estimate drift check.
        self._drift_calls = 0
        self._drift_estimated = 0
        self._drift_reported = 0

    def _check_estimate(self, estimated: int, reported: int) -> None:
        """Compare the input tokens the model reports with the local
        estimate of its prompts, over the handler's calls so far; WARN once
        per model when they differ by :data:`ESTIMATE_DRIFT_RATIO` or more
        after :data:`ESTIMATE_DRIFT_MIN_CALLS` calls."""
        if estimated <= 0 or reported <= 0:
            return
        with self._lock:
            self._drift_calls += 1
            self._drift_estimated += estimated
            self._drift_reported += reported
            calls = self._drift_calls
            ratio = self._drift_reported / self._drift_estimated
        if calls < ESTIMATE_DRIFT_MIN_CALLS:
            return
        if 1 / ESTIMATE_DRIFT_RATIO < ratio < ESTIMATE_DRIFT_RATIO:
            return
        effect = (
            "may overflow its context or input limit"
            if ratio > 1
            else "leave part of its context unused"
        )
        warn_once(
            logger,
            f"estimate-drift:{self.model_id}",
            "Model '%s' reported %.2f times the input tokens the local token "
            "estimate counted for its prompts (%d calls). The budgets of a model "
            "without a token-count API (context packing, truncation) are taken "
            "from that estimate and %s. A model served outside Bedrock can count "
            "with a tokenizer instead (providers.llm.tokenizer: tiktoken)",
            self.model_id,
            ratio,
            calls,
            effect,
        )

    def probing_response_cache(self) -> UsageCallbackHandler:
        """This handler for a copy of its model that a response cache
        serves (``CachingLLMFactory``): its calls are counted once the cache
        missed."""
        return UsageCallbackHandler(self.model_id, role=self.role, probes_cache=True)

    def _start(self, run_id: UUID, texts: list[str]) -> None:
        if usage.current_meter() is None:
            return
        try:
            estimate = sum(map(estimate_token_count, texts))
        except Exception as e:  # noqa: BLE001 - accounting never fails a call
            log_failure(
                logger,
                logging.WARNING,
                "Error estimating a model call's input tokens: %s",
                error=e,
            )
            estimate = 0
        # Raises a limit's refusal: the call is not sent.
        call = usage.start_llm_call(
            self.role,
            self.model_id,
            estimated_input_tokens=estimate,
            probes_cache=self.probes_cache,
        )
        self._track(run_id, call)

    @_logged
    def _track(self, run_id: UUID, call: usage.LLMCall) -> None:
        task = _current_task()
        with self._lock:
            self._calls[run_id] = _Tracked(call)
            while len(self._calls) > self.MAX_UNSETTLED:
                gone, _ = self._calls.popitem(last=False)
                self._tasks.pop(gone, None)
            if task is not None:
                # A cancelled task's call gets no end or error from LangChain
                # (its gather is cancelled): let it go if its task is.
                ended = partial(self._ended, run_id)
                self._tasks[run_id] = (task, ended)
        if task is not None:
            task.add_done_callback(ended)

    @_logged
    def _ended(self, run_id: UUID, task: asyncio.Future[Any]) -> None:
        """Settle the call of a cancelled ``task`` (it gets no end).
        One whose task finished keeps waiting for its end: LangChain starts
        a streamed call in a short-lived task and ends it in the task that
        read the stream (letting it go counted that end as a second call)."""
        with self._lock:
            self._tasks.pop(run_id, None)
            tracked = self._calls.pop(run_id, None) if task.cancelled() else None
        # One whose response never started keeps its start estimate.
        if tracked is not None and tracked.streamed:
            tracked.finish_streamed()

    def _take(self, run_id: UUID) -> usage.LLMCall | None:
        tracked = self._take_tracked(run_id)
        return None if tracked is None else tracked.call

    def _take_tracked(self, run_id: UUID) -> _Tracked | None:
        """The call of ``run_id``, let go, with what it streamed."""
        with self._lock:
            tracked = self._calls.pop(run_id, None)
            started = self._tasks.pop(run_id, None)
        if started is not None:
            task, ended = started
            current = _current_task()
            # A task's callbacks are its own loop's to change; elsewhere the
            # callback stays and finds nothing to let go.
            if current is not None and current.get_loop() is task.get_loop():
                task.remove_done_callback(ended)
        return tracked

    def _record(self, run_id: UUID, response: LLMResult) -> None:
        call = self._take(run_id)
        if call is None and usage.current_meter() is None:
            return
        if _served_from_cache(response):
            if call is None:
                usage.record_cache_hit(self.role, self.model_id)
            else:
                call.served_from_cache()
            return
        tokens = response_token_usage(response)
        retries = response_retry_attempts(response)
        if tokens is None:
            # No usage reported: settled at 0 tokens the call would read as
            # free, so it keeps its start estimate, its output is estimated
            # from the response text as the input was from the prompt, and
            # it counts as estimated.
            output_tokens = _estimated_output_tokens(response)
            if call is None:
                usage.record_llm_call(
                    self.role,
                    self.model_id,
                    input_tokens=0,
                    output_tokens=output_tokens,
                    request_retries=retries,
                    estimated=True,
                )
            else:
                call.finish_estimated(
                    output_tokens=output_tokens, request_retries=retries
                )
            return
        if call is not None:
            self._check_estimate(call.estimated_input_tokens, tokens.input_tokens)
        counts: dict[str, Any] = {
            "input_tokens": tokens.input_tokens,
            "output_tokens": tokens.output_tokens,
            "cache_read_input_tokens": tokens.cache_read,
            "cache_write_input_tokens": tokens.cache_creation,
            "cache_write_1h_input_tokens": tokens.cache_creation_1h,
            "request_retries": retries,
        }
        if call is None:
            usage.record_llm_call(self.role, self.model_id, **counts)
        else:
            call.finish(**counts)

    def on_chat_model_start(
        self,
        serialized: dict[str, Any],
        messages: list[list[BaseMessage]],
        *,
        run_id: UUID,
        **kwargs: Any,
    ) -> None:
        self._start(
            run_id,
            [m.text for message_list in messages for m in message_list],
        )

    def on_llm_start(
        self,
        serialized: dict[str, Any],
        prompts: list[str],
        *,
        run_id: UUID,
        **kwargs: Any,
    ) -> None:
        self._start(run_id, list(prompts))

    @_logged
    def on_llm_new_token(self, token: Any, *, run_id: UUID, **kwargs: Any) -> None:
        # A token of a call the handler does not hold (made outside a
        # scope, or settled) leaves nothing behind.
        with self._lock:
            tracked = self._calls.get(run_id)
            if tracked is not None:
                tracked.streamed = True
                tracked.chunks.append(_chunk_text(token, kwargs.get("chunk")))

    @_logged
    def on_llm_end(self, response: LLMResult, *, run_id: UUID, **kwargs: Any) -> None:
        self._record(run_id, response)

    @_logged
    def on_llm_error(
        self, error: BaseException, *, run_id: UUID, **kwargs: Any
    ) -> None:
        # A stream the consumer stopped reading (GeneratorExit) was a call
        # all the same; a cancelled one keeps its estimate (the request was
        # sent), with the output it streamed before the cancel estimated; a
        # failed call returned no usage: one whose response had
        # started keeps its estimate (the model read its prompt, as a
        # cancelled call's), with the output it streamed estimated, and one
        # whose response never started is a failed call (an invoke of a
        # client that does not stream inside it, as Ollama's does).
        response = kwargs.get("response")
        if isinstance(error, GeneratorExit) and isinstance(response, LLMResult):
            self._record(run_id, response)
            return
        tracked = self._take_tracked(run_id)
        if tracked is None:
            return
        if isinstance(error, asyncio.CancelledError):
            if tracked.streamed:
                tracked.finish_streamed()
            return
        retries = error_retry_attempts(error)
        if tracked.streamed:
            tracked.finish_streamed(request_retries=retries)
        else:
            tracked.call.fail(request_retries=retries)
