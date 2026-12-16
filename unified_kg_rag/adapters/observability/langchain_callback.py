# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""A LangChain callback handler that traces each chat model call.

One client span per model call, named and attributed per the OpenTelemetry
GenAI semantic conventions: ``gen_ai.operation.name``, ``gen_ai.provider.name``,
``gen_ai.request.model``, the request's ``max_tokens`` and ``temperature`` (as
the factory set them), ``gen_ai.usage.*`` token counts (cache reads and writes
when the provider reports them), finish reasons and ``error.type`` on a
failed call. Cost is not recorded: the package has no model price table to
derive it from.

A ``session_id`` / ``user_id`` / ``namespace`` in the run's metadata
(``config={"metadata": ...}``) becomes ``session.id`` / ``user.id`` /
``kg_rag.namespace``, so a streamed answer, whose model call can outlive the
caller's ``bind_identity`` block, still groups with its session and tenant.

A cancelled ``ainvoke`` / ``agenerate`` gets no callback from LangChain
(``astream`` reports it through ``on_llm_error``): its span is ended as an
error (``CancelledError``) when the task that started the call is cancelled
with the span still open, or ends with it open and no token streamed in that
task: a call cut off by ``asyncio.wait_for`` / ``asyncio.timeout``, whose task
carries on (the span then ends with that task). A streamed call ends later, in
whichever task consumes the stream.

Prompt and completion text (``gen_ai.input.messages`` /
``gen_ai.output.messages``) is recorded only when
``observability.capture_content`` is on, after ``redact_patterns``.

The handler goes through the ``shared.observability`` port, never
OpenTelemetry itself, so it costs one check per callback when tracing is off.
"""

from __future__ import annotations

import asyncio
import json
import threading
from collections.abc import Mapping, Sequence
from typing import Any, NamedTuple
from uuid import UUID

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.messages import BaseMessage
from langchain_core.outputs import ChatGeneration, LLMResult

from unified_kg_rag.shared import observability
from unified_kg_rag.shared.genai import (
    ERROR_TYPE,
    GEN_AI_INPUT_MESSAGES,
    GEN_AI_OPERATION_NAME,
    GEN_AI_OUTPUT_MESSAGES,
    GEN_AI_PROVIDER_NAME,
    GEN_AI_REQUEST_MAX_TOKENS,
    GEN_AI_REQUEST_MODEL,
    GEN_AI_REQUEST_TEMPERATURE,
    GEN_AI_RESPONSE_FINISH_REASONS,
    GEN_AI_RESPONSE_MODEL,
    GEN_AI_USAGE_CACHE_CREATION_INPUT_TOKENS,
    GEN_AI_USAGE_CACHE_READ_INPUT_TOKENS,
    GEN_AI_USAGE_INPUT_TOKENS,
    GEN_AI_USAGE_OUTPUT_TOKENS,
    GEN_AI_USAGE_REASONING_OUTPUT_TOKENS,
    PROVIDER_AWS_BEDROCK,
    STOPPED,
)
from unified_kg_rag.shared.observability import (
    SESSION_ID,
    USER_ID,
    ContentPolicy,
    SpanHandle,
)
from unified_kg_rag.shared.query_stop import reader_stopped

MODEL_PURPOSE = "kg_rag.model.purpose"
# The index namespace a run's metadata names (a streamed answer's call,
# which outlives its query span's bind_attributes).
NAMESPACE = "kg_rag.namespace"


_ROLES = {"human": "user", "ai": "assistant", "system": "system", "tool": "tool"}


def _content_text(content: Any) -> str:
    """The text of a message's content (a string or a list of blocks)."""
    if isinstance(content, str):
        return content
    if isinstance(content, Sequence):
        parts = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, Mapping) and block.get("type") == "text":
                parts.append(str(block.get("text", "")))
        return "".join(parts)
    return ""


def _input_messages(messages: Sequence[BaseMessage], policy: ContentPolicy) -> str:
    return json.dumps(
        [
            {
                "role": _ROLES.get(message.type, message.type),
                "parts": [
                    {
                        "type": "text",
                        "content": policy.redact(_content_text(message.content)),
                    }
                ],
            }
            for message in messages
        ],
        ensure_ascii=False,
    )


# Where providers report why generation stopped: Bedrock Converse,
# Anthropic InvokeModel, OpenAI-compatible servers, Ollama.
_FINISH_REASON_KEYS = ("stopReason", "stop_reason", "finish_reason", "done_reason")


def _finish_reason(metadata: Mapping[str, Any]) -> str | None:
    for key in _FINISH_REASON_KEYS:
        if reason := metadata.get(key):
            return str(reason)
    return None


class GenAITracingCallbackHandler(BaseCallbackHandler):
    """Trace chat model calls as GenAI spans (see the module docstring).

    ``max_tokens`` / ``temperature`` are the request parameters the factory
    built the model with (LangChain's ``invocation_params`` do not carry them
    for every provider).
    """

    # Run in the caller's thread and context even on async calls, so the model
    # span is a child of the span that made the call.
    run_inline = True

    def __init__(
        self,
        model_id: str,
        *,
        provider_name: str = PROVIDER_AWS_BEDROCK,
        purpose: str | None = None,
        max_tokens: int | None = None,
        temperature: float | None = None,
    ) -> None:
        self.model_id = model_id
        self.provider_name = provider_name
        self.purpose = purpose
        self.max_tokens = max_tokens
        self.temperature = temperature
        self._spans: dict[UUID, SpanHandle] = {}
        # The task an async call runs in and the done-callback that ends its
        # span if no end callback came (a cancelled or timed-out call gets
        # none), and the calls that streamed a token (they end in the task
        # that consumes the stream).
        self._watches: dict[UUID, tuple[asyncio.Task[Any], Any]] = {}
        self._streamed: set[UUID] = set()
        self._lock = threading.Lock()

    def on_chat_model_start(
        self,
        serialized: dict[str, Any],
        messages: list[list[BaseMessage]],
        *,
        run_id: UUID,
        **kwargs: Any,
    ) -> None:
        if not observability.is_enabled():
            return
        metadata = kwargs.get("metadata") or {}
        attributes: dict[str, Any] = {
            GEN_AI_OPERATION_NAME: "chat",
            GEN_AI_PROVIDER_NAME: self.provider_name,
            GEN_AI_REQUEST_MODEL: self.model_id,
            GEN_AI_REQUEST_MAX_TOKENS: self.max_tokens,
            GEN_AI_REQUEST_TEMPERATURE: self.temperature,
            MODEL_PURPOSE: self.purpose,
            SESSION_ID: metadata.get("session_id"),
            USER_ID: metadata.get("user_id"),
            NAMESPACE: metadata.get("namespace"),
        }
        policy = observability.content_policy()
        if policy.capture_content and messages:
            attributes[GEN_AI_INPUT_MESSAGES] = _input_messages(messages[0], policy)
        span = observability.start_span(
            f"chat {self.model_id}",
            # A None id must not mask one bound by bind_identity.
            {key: value for key, value in attributes.items() if value is not None},
            kind="client",
        )
        try:
            task = asyncio.current_task()
        except RuntimeError:  # a sync call, on no event loop
            task = None
        with self._lock:
            self._spans[run_id] = span
            if task is not None:

                def _abandoned(done: asyncio.Task[Any], run_id: UUID = run_id) -> None:
                    self._end_abandoned(run_id, done)

                task.add_done_callback(_abandoned)
                self._watches[run_id] = (task, _abandoned)

    def _pop(self, run_id: UUID) -> SpanHandle | None:
        with self._lock:
            span = self._spans.pop(run_id, None)
            watch = self._watches.pop(run_id, None)
            self._streamed.discard(run_id)
        if watch is not None:
            task, callback = watch
            task.remove_done_callback(callback)
        return span

    def on_llm_new_token(self, token: Any, *, run_id: UUID, **kwargs: Any) -> None:
        # Only a token in the task that started the call marks a stream: an
        # ``ainvoke`` runs its generation in a child task, so a model that
        # streams inside ``_agenerate`` (ChatOllama) is still a plain call.
        watch = self._watches.get(run_id)
        try:
            task = asyncio.current_task()
        except RuntimeError:  # a sync stream, on no event loop
            return
        if watch is not None and watch[0] is task and run_id not in self._streamed:
            with self._lock:
                self._streamed.add(run_id)

    def _end_abandoned(self, run_id: UUID, task: asyncio.Task[Any]) -> None:
        """End the span of a call whose task ended before its end callback:
        cancelled, or (no token streamed) cut off by a timeout inside a task
        that then finished normally. A streamed call's task finishing leaves
        the span open: it ends later, in the task that consumes the stream."""
        with self._lock:
            self._watches.pop(run_id, None)
            streamed = run_id in self._streamed
            ends = task.cancelled() or not streamed
            span = self._spans.pop(run_id, None) if ends else None
            if ends:
                self._streamed.discard(run_id)
        if span is None:
            return
        _end_failed(span, "CancelledError")

    def on_llm_end(self, response: LLMResult, *, run_id: UUID, **kwargs: Any) -> None:
        span = self._pop(run_id)
        if span is None:
            return
        span.set_attributes(self._response_attributes(response))
        span.end()

    def on_llm_error(
        self, error: BaseException, *, run_id: UUID, **kwargs: Any
    ) -> None:
        span = self._pop(run_id)
        if span is None:
            return
        if isinstance(error, GeneratorExit):
            # The consumer stopped reading a stream (``break``, ``aclose``):
            # an early end, not a failed call.
            response = kwargs.get("response")
            if isinstance(response, LLMResult):
                span.set_attributes(self._response_attributes(response))
            span.end()
            return
        _end_failed(span, type(error).__name__, error)

    def _response_attributes(self, response: LLMResult) -> dict[str, Any]:
        finish_reasons: list[str] = []
        response_model: str | None = None
        outputs: list[dict[str, Any]] = []
        policy = observability.content_policy()

        for generations in response.generations:
            for generation in generations:
                if not isinstance(generation, ChatGeneration):
                    continue
                metadata = generation.message.response_metadata or {}
                reason = _finish_reason(metadata)
                if reason:
                    finish_reasons.append(reason)
                response_model = response_model or (
                    metadata.get("model_id") or metadata.get("model_name")
                )
                if policy.capture_content:
                    output: dict[str, Any] = {
                        "role": "assistant",
                        "parts": [
                            {
                                "type": "text",
                                "content": policy.redact(generation.text),
                            }
                        ],
                    }
                    if reason:
                        output["finish_reason"] = reason
                    outputs.append(output)

        attributes: dict[str, Any] = {
            GEN_AI_RESPONSE_MODEL: response_model,
            GEN_AI_RESPONSE_FINISH_REASONS: finish_reasons or None,
        }
        usage = response_token_usage(response)
        if usage is not None:
            attributes[GEN_AI_USAGE_INPUT_TOKENS] = usage.input_tokens
            attributes[GEN_AI_USAGE_OUTPUT_TOKENS] = usage.output_tokens
            if usage.cache_read:
                attributes[GEN_AI_USAGE_CACHE_READ_INPUT_TOKENS] = usage.cache_read
            if usage.cache_creation:
                attributes[GEN_AI_USAGE_CACHE_CREATION_INPUT_TOKENS] = (
                    usage.cache_creation
                )
            if usage.reasoning:
                attributes[GEN_AI_USAGE_REASONING_OUTPUT_TOKENS] = usage.reasoning
        if outputs:
            attributes[GEN_AI_OUTPUT_MESSAGES] = json.dumps(outputs, ensure_ascii=False)
        return attributes


class TokenUsage(NamedTuple):
    """The token counts a model response reports."""

    input_tokens: int
    output_tokens: int
    cache_read: int = 0
    cache_creation: int = 0
    reasoning: int = 0
    # Of cache_creation, the writes to the 1-hour cache (billed at its rate).
    cache_creation_1h: int = 0


def _cache_write_tokens(input_details: Mapping[str, Any]) -> int:
    """The prompt-cache write tokens of a usage's ``input_token_details``.

    ``cache_creation`` is the total, except that langchain-aws's Converse
    parser zeroes it when Bedrock reports a per-TTL ``cacheDetails``
    breakdown and reports the writes as ``ephemeral_5m_input_tokens`` /
    ``ephemeral_1h_input_tokens`` instead (langchain-anthropic reports both,
    the breakdown being part of the total)."""
    total = int(input_details.get("cache_creation") or 0)
    if total:
        return total
    return int(input_details.get("ephemeral_5m_input_tokens") or 0) + int(
        input_details.get("ephemeral_1h_input_tokens") or 0
    )


def _retry_attempts(metadata: Any) -> int:
    """botocore's ``ResponseMetadata.RetryAttempts`` in ``metadata`` (a
    response's metadata or a ``ClientError.response``), else 0."""
    if not isinstance(metadata, Mapping):
        return 0
    attempts = (metadata.get("ResponseMetadata") or {}).get("RetryAttempts")
    return attempts if isinstance(attempts, int) and attempts > 0 else 0


def response_retry_attempts(response: LLMResult) -> int:
    """The requests the SDK resent before ``response`` came back (botocore's
    retries inside one call), summed over its generations; 0 when the
    provider does not report them."""
    return sum(
        _retry_attempts(getattr(generation.message, "response_metadata", None))
        for generations in response.generations
        for generation in generations
        if isinstance(generation, ChatGeneration)
    )


def error_retry_attempts(error: BaseException) -> int:
    """The requests botocore resent before giving up with ``error`` (a
    ``ClientError`` carries its response metadata), else 0."""
    return _retry_attempts(getattr(error, "response", None))


def response_token_usage(response: LLMResult) -> TokenUsage | None:
    """The token usage ``response`` reports, summed over its generations;
    ``None`` when it reports none.

    Read from each message's ``usage_metadata`` (every chat model), else
    from ``llm_output["usage"]`` (ChatBedrock's InvokeModel totals).
    """
    input_tokens = output_tokens = cache_read = cache_creation = reasoning = 0
    cache_creation_1h = 0
    has_usage = False
    for generations in response.generations:
        for generation in generations:
            if not isinstance(generation, ChatGeneration):
                continue
            usage = getattr(generation.message, "usage_metadata", None)
            if usage:
                has_usage = True
                input_tokens += int(usage.get("input_tokens") or 0)
                output_tokens += int(usage.get("output_tokens") or 0)
                input_details = usage.get("input_token_details") or {}
                cache_read += int(input_details.get("cache_read") or 0)
                cache_creation += _cache_write_tokens(input_details)
                cache_creation_1h += int(
                    input_details.get("ephemeral_1h_input_tokens") or 0
                )
                output_details = usage.get("output_token_details") or {}
                reasoning += int(output_details.get("reasoning") or 0)
    if has_usage:
        return TokenUsage(
            input_tokens,
            output_tokens,
            cache_read,
            cache_creation,
            reasoning,
            cache_creation_1h,
        )
    usage = (response.llm_output or {}).get("usage") or {}
    if not usage:
        return None
    return TokenUsage(
        int(usage.get("prompt_tokens") or usage.get("input_tokens") or 0),
        int(usage.get("completion_tokens") or usage.get("output_tokens") or 0),
    )


def _end_failed(
    span: SpanHandle, error_type: str, error: BaseException | None = None
) -> None:
    """End a model call's span that ended in ``error`` (of ``error_type``):
    an error, unless its query's reader stopped (a client that left, the
    console's Stop or a closed page), whose call ends marked stopped, with
    no error status, as the query's records count it."""
    if reader_stopped():
        span.set_attribute(STOPPED, True)
    else:
        if error is not None:
            span.record_exception(error)
        span.set_attribute(ERROR_TYPE, error_type)
        span.set_error(error_type)
    span.end()
