# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""LangChain chain assembly for any ``LLMFactoryPort`` (adapters layer).

These build ``prompt | llm | parser`` chains from a language-model factory,
so they live in the adapters layer rather than the shared kernel — keeping
``shared/`` free of any adapter dependency. The backend-agnostic
``RobustXMLOutputParser`` stays in ``adapters.llm.langchain``.
"""

from __future__ import annotations

import contextvars
import dataclasses
import logging
import threading
import time
from collections.abc import (
    AsyncGenerator,
    AsyncIterator,
    Collection,
    Generator,
    Iterator,
)
from contextlib import AbstractContextManager, aclosing
from typing import TYPE_CHECKING, Any, Literal, cast

from langchain_core.exceptions import OutputParserException
from langchain_core.messages import BaseMessage
from langchain_core.output_parsers import BaseOutputParser, StrOutputParser
from langchain_core.prompts import (
    ChatPromptTemplate,
    HumanMessagePromptTemplate,
    SystemMessagePromptTemplate,
)
from langchain_core.runnables import Runnable, RunnableConfig
from pydantic import BaseModel, PrivateAttr

from unified_kg_rag.adapters.llm.langchain import (
    READ_TEXT_SECTIONS_AS_EMPTY,
    LLMJsonOutputParser,
    RobustXMLOutputParser,
    TextOnlySectionError,
)
from unified_kg_rag.adapters.llm.reachability import (
    is_unreachable_error,
    model_configuration_error,
)
from unified_kg_rag.adapters.llm.retry import (
    TransientErrorPredicate,
    acall_with_transient_retry,
    call_with_transient_retry,
    next_transient_retry_delay,
    transient_error_predicate,
)
from unified_kg_rag.adapters.llm.token_estimate import estimate_token_count
from unified_kg_rag.domain.models import ModelPurpose, model_id_value
from unified_kg_rag.domain.prompts import BasePrompt, OutputRepairPrompt, ResolvedPrompt
from unified_kg_rag.domain.prompts.delimiters import (
    delimiter_tags,
    neutralise_delimiters,
)
from unified_kg_rag.ports.model_factory import LLMFactoryPort
from unified_kg_rag.shared import (
    ConfigurationError,
    GraphRAGException,
    LLMContentFilteredError,
    LLMOutputTruncatedError,
    ModelOutputCutOffError,
    get_logger,
    usage,
)
from unified_kg_rag.shared.exceptions import OptionalCallSkipped
from unified_kg_rag.shared.logging import log_error, log_failure, warn_once
from unified_kg_rag.shared.query_stop import (
    abackoff_wait,
    backoff_wait,
    blank_in_shared_calls,
    raise_if_stopped,
)
from unified_kg_rag.shared.utils.model_output import (
    leading_reasoning_end,
    may_open_reasoning,
    opens_reasoning,
    strip_leading_reasoning,
)

if TYPE_CHECKING:
    from unified_kg_rag.domain.models.config import (
        CustomPromptConfig,
        RetryPolicy,
    )

logger = get_logger(__name__)


PromptCacheMarker = Literal["cache_control", "cache_point"]

# Converse-native cache checkpoint. langchain-aws passes it through to the
# request's system blocks; it drops an Anthropic cache_control key instead.
_CACHE_POINT_BLOCK: dict[str, Any] = {"cachePoint": {"type": "default"}}


def _prompt_cache_marker(
    factory: Any, llm: Any, model_info: Any, resolved: ResolvedPrompt
) -> PromptCacheMarker | None:
    """Which cache marker the system prompt gets, or None for no caching.

    The factory names the marker its model takes (its optional
    ``prompt_cache_marker(llm)`` hook: the Bedrock factory's Converse
    ``cachePoint`` block or InvokeModel ``cache_control`` key); a factory
    without the hook gets none. A system prompt shorter than the model's
    minimum checkpoint size would be accepted but not cached, so it gets none.
    """
    if not (model_info and model_info.supports_prompt_caching):
        return None
    minimum = getattr(model_info, "min_cache_tokens", 0)
    if estimate_token_count(resolved.system_prompt_template) < minimum:
        return None
    marker_of = getattr(factory, "prompt_cache_marker", None)
    return None if marker_of is None else cast(PromptCacheMarker, marker_of(llm))


# The TTL a cache checkpoint gets when none is asked for: Bedrock's default,
# sent as no ``ttl`` key at all.
_DEFAULT_CACHE_TTL = "5m"


def _prompt_cache_ttl(
    factory: Any,
    model_info: Any,
    cache_marker: PromptCacheMarker | None,
    model_purpose: ModelPurpose,
) -> str | None:
    """The extended TTL for this chain's checkpoint, or None for the default.

    Only query chains opt in (``query_prompt_cache_ttl`` on the factory):
    ingestion reuses each prompt within seconds, so the 2x write price of a
    1-hour entry would buy nothing. The TTL rides on the Converse
    ``cachePoint`` only: langchain-aws rewrites an InvokeModel
    ``cache_control`` to ``{"type": "ephemeral"}``, dropping any ``ttl``.
    """
    if model_purpose is not ModelPurpose.QUERY or cache_marker != "cache_point":
        return None
    ttl = getattr(factory, "query_prompt_cache_ttl", None)
    if not ttl or ttl == _DEFAULT_CACHE_TTL:
        return None
    if not getattr(model_info, "supports_1h_cache_ttl", False):
        return None
    return str(ttl)


def _build_chat_prompt(
    resolved: ResolvedPrompt,
    cache_marker: PromptCacheMarker | None,
    cache_ttl: str | None = None,
) -> ChatPromptTemplate:
    """Assemble a LangChain ChatPromptTemplate from a backend-agnostic prompt.

    Lives in the adapter layer: turning the domain's ResolvedPrompt into
    LangChain message templates is a backend concern. ``cache_marker`` marks
    the end of the system prompt as a prompt-cache checkpoint, with
    ``cache_ttl`` as its lifetime when set (else the 5-minute default).
    """
    system_template: str | list[str | dict[str, Any]]
    # Templated content blocks (not a literal SystemMessage) so system-side
    # placeholders such as {entity_types} are substituted and escaped braces
    # render exactly as in the non-cache path; LangChain keeps extra block keys
    # and non-text blocks, so the cache markers survive formatting.
    if cache_marker == "cache_control":
        system_template = [
            {
                "type": "text",
                "text": resolved.system_prompt_template,
                "cache_control": {"type": "ephemeral"},
            }
        ]
    elif cache_marker == "cache_point":
        cache_point = {**_CACHE_POINT_BLOCK["cachePoint"]}
        if cache_ttl is not None:
            cache_point["ttl"] = cache_ttl
        system_template = [
            {"type": "text", "text": resolved.system_prompt_template},
            {"cachePoint": cache_point},
        ]
    else:
        system_template = resolved.system_prompt_template
    messages = [
        SystemMessagePromptTemplate.from_template(system_template),
        HumanMessagePromptTemplate.from_template(resolved.human_prompt_template),
    ]
    tags = delimiter_tags(
        resolved.system_prompt_template, resolved.human_prompt_template
    )
    if not tags:
        return ChatPromptTemplate.from_messages(messages)
    prompt = DelimitedChatPromptTemplate.from_messages(messages)
    return prompt.model_copy(update={"delimiter_tags": tags})


def _serialize_once(*runnables: Any) -> None:
    """Compute each runnable's cached serialized form now, in this thread.

    LangChain prompts and chat models compute it at their first call and keep
    it in the instance (``_serialized``, a ``functools.cached_property``,
    unlocked since Python 3.12). Computing it iterates the instance's
    ``__dict__``, so when a batch's worker threads make their first calls on
    one shared chain together, one thread's cache write fails another's call
    with "dictionary changed size during iteration".
    """
    for runnable in runnables:
        getattr(runnable, "_serialized", None)


class DelimitedChatPromptTemplate(ChatPromptTemplate):
    """Chat prompt that escapes its delimiter tags in every string input.

    Corpus text, retrieved context and reports are bound inside tag pairs the
    prompt calls data (``<context>{context}</context>``); a value containing
    ``</context>`` would close the block and turn the text after it into
    instructions. ``delimiter_tags`` are read from the resolved templates
    (``delimiter_tags()``), so a custom prompt's own delimiters are covered.
    """

    delimiter_tags: frozenset[str] = frozenset()

    def _neutralised(self, kwargs: dict[str, Any]) -> dict[str, Any]:
        """``kwargs`` with the delimiter tags escaped in every value the
        templates format as text: a string, and a list, tuple, set or dict,
        which ``str.format`` renders as its ``str()`` (strings and all), so it
        is escaped as that text. Numbers, booleans and ``None`` hold no tag."""
        return {
            key: (
                neutralise_delimiters(value, self.delimiter_tags)
                if isinstance(value, str)
                else (
                    neutralise_delimiters(str(value), self.delimiter_tags)
                    if isinstance(value, list | tuple | set | frozenset | dict)
                    else value
                )
            )
            for key, value in kwargs.items()
        }

    def format_messages(self, **kwargs: Any) -> list[BaseMessage]:
        return super().format_messages(**self._neutralised(kwargs))

    async def aformat_messages(self, **kwargs: Any) -> list[BaseMessage]:
        return await super().aformat_messages(**self._neutralised(kwargs))


# How each provider's LangChain integration reports why a response stopped
# where it is no answer: response-metadata key -> the values that mean so.
# langchain-aws: Converse ``stopReason`` / InvokeModel ``stop_reason``;
# langchain-openai (any OpenAI-compatible server) ``finish_reason``;
# langchain-ollama ``done_reason``. Cut at the output-token limit (or the
# context window, which generation filled):
_TRUNCATION_MARKERS: dict[str, frozenset[str]] = {
    "stopReason": frozenset({"max_tokens", "model_context_window_exceeded"}),
    "stop_reason": frozenset({"max_tokens", "model_context_window_exceeded"}),
    "finish_reason": frozenset({"length"}),
    "done_reason": frozenset({"length"}),
}
# Stopped by the provider's content filter or guardrail, or refused by the
# model (Converse ``content_filtered`` / ``guardrail_intervened``, Anthropic
# ``refusal``, OpenAI-compatible ``content_filter``; Ollama has none):
_FILTER_MARKERS: dict[str, frozenset[str]] = {
    "stopReason": frozenset({"content_filtered", "guardrail_intervened"}),
    "stop_reason": frozenset({"refusal"}),
    "finish_reason": frozenset({"content_filter"}),
}
# The stop values that mean the response ended as an answer: Converse and
# Anthropic ``end_turn`` / ``stop_sequence`` / ``tool_use``, OpenAI-compatible
# ``stop`` / ``tool_calls`` / ``function_call``, Ollama ``stop``, and
# ``eos_token`` (text-generation-inference's OpenAI-compatible route). Any
# other value under a stop key (vLLM's ``abort`` for a request it dropped
# mid-generation, a server's ``error``, Converse's ``malformed_model_output``)
# is no answer, whatever text came before it. One set for every key: an
# integration may report one protocol's value under another key
# (langchain-aws also sets ``finish_reason`` to Converse's ``end_turn``).
_ANSWER_STOP_VALUES = frozenset(
    {
        "end_turn",
        "stop_sequence",
        "tool_use",
        "stop",
        "tool_calls",
        "function_call",
        "eos_token",
    }
)
_STOP_KEYS = ("stopReason", "stop_reason", "finish_reason", "done_reason")


# The response-metadata key each integration sets from its protocol's final
# message, which every complete response ends with: Ollama's ``done`` line
# (langchain-ollama ``done``), an OpenAI-compatible response's
# ``finish_reason`` (a stream's last choice chunk), Converse's ``stopReason``
# (``messageStop``); by the model's ``_llm_type``. A response without it
# ended before that message (a server or proxy that closed the stream
# cleanly mid-generation): it is cut, though nothing reports a cut. Other
# integrations (InvokeModel's ``stop_reason`` defaults to empty, a custom
# backend's model) are not checked.
_COMPLETION_KEYS: dict[str, str] = {
    "chat-ollama": "done",
    "openai-chat": "finish_reason",
    "amazon_bedrock_converse_chat": "stopReason",
}


def completion_key(llm: Any) -> str | None:
    """The metadata key a complete response of ``llm`` carries
    (``_COMPLETION_KEYS``; a bound model is read through its ``bound``
    runnable), or None for a model whose responses are not checked."""
    while isinstance(bound := getattr(llm, "bound", None), Runnable):
        llm = bound
    llm_type = getattr(llm, "_llm_type", None)
    return _COMPLETION_KEYS.get(llm_type) if isinstance(llm_type, str) else None


def _has_completion(message: Any, key: str) -> bool:
    metadata = getattr(message, "response_metadata", None) or {}
    return metadata.get(key) not in (None, False, "")


# Set by a caller that consumes a stream as a whole (GraphRAGChain.ainvoke
# streaming its answer to a callback): a stream that stopped short (cut or
# filtered) then fails as an unstreamed response does, after its last chunk,
# instead of being logged.
STRICT_STREAM_TRUNCATION: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "kg_rag_strict_stream_truncation", default=False
)
blank_in_shared_calls(STRICT_STREAM_TRUNCATION)


def _marked_reason(message: Any, markers: dict[str, frozenset[str]]) -> str | None:
    """``key=value`` of the metadata of ``message`` that ``markers`` name,
    else None."""
    metadata = getattr(message, "response_metadata", None) or {}
    for key, values in markers.items():
        value = metadata.get(key)
        if isinstance(value, str) and value in values:
            return f"{key}={value}"
    return None


def _truncation_reason(message: Any) -> str | None:
    """``key=value`` of the metadata marking ``message`` as cut, else None."""
    return _marked_reason(message, _TRUNCATION_MARKERS)


def _unknown_stop(message: Any) -> str | None:
    """``key=value`` of a stop value of ``message`` that is not one of the
    answer values (``_ANSWER_STOP_VALUES``), else None."""
    metadata = getattr(message, "response_metadata", None) or {}
    for key in _STOP_KEYS:
        value = metadata.get(key)
        if isinstance(value, str) and value and value not in _ANSWER_STOP_VALUES:
            return f"{key}={value}"
    return None


# Why a response stopped short of an answer: the provider's content filter,
# the output-token limit, an end before the protocol's final message, or a
# stop value that is no answer (``other``).
_StopKind = Literal["filtered", "limit", "unended", "other"]


def _stop_reason(message: Any) -> tuple[_StopKind, str] | None:
    """Why ``message`` stopped short of an answer, as ``(kind, key=value)``,
    from its reported stop reason; None for a response that ended as an
    answer (or reports no reason)."""
    if reason := _marked_reason(message, _FILTER_MARKERS):
        return "filtered", reason
    if reason := _truncation_reason(message):
        return "limit", reason
    if reason := _unknown_stop(message):
        return "other", reason
    return None


_STOP_TEXT: dict[_StopKind, tuple[str, str]] = {
    # kind -> (the warning's words, the error's words)
    "filtered": (
        "was stopped by the provider's content filter",
        "was stopped by the provider's content filter",
    ),
    "limit": (
        "stopped at the output token limit",
        "was cut at the output token limit",
    ),
    "unended": (
        "ended before the provider's final message (the server or a proxy "
        "closed the response mid-generation)",
        "was cut off: it ended before the provider's final message",
    ),
    "other": (
        "stopped for a reason that is not an answer",
        "stopped for a reason that is not an answer",
    ),
}


# What a call cut at the output-token limit changes: the output ceiling a
# request asks for, and the cap of a non-Bedrock model's.
_OUTPUT_LIMIT_REMEDY = (
    ": raise models.default_max_output_tokens (and "
    "providers.llm.max_output_tokens, its cap for a non-Bedrock model)"
)


def _remedy(kind: _StopKind, reason: str) -> str:
    """The setting to change for a response that stopped so: the output
    ceiling for one cut at the output-token limit (not one that filled the
    context window, which a larger ceiling does not fix), else none."""
    if kind == "limit" and not reason.endswith("model_context_window_exceeded"):
        return _OUTPUT_LIMIT_REMEDY
    return ""


class StopReasonGuard(Runnable[Any, Any]):
    """Fail a model response that stopped short of an answer.

    A response cut at ``max_tokens`` still parses: the XML parser recovers the
    sections before the cut (entities without relationships, half a report),
    so the item would count as a success with data missing; one a content
    filter stopped holds what came before the filter, often nothing, which
    the answer reported as a successful empty answer. Sits between the model
    and the parser and raises :class:`LLMOutputTruncatedError` (cut) or
    :class:`LLMContentFilteredError` (filtered) instead, which callers count
    as a failed item, and the answer as an abstention; neither is
    transient, so a retry does not re-pay a generation that would stop the
    same way. A stop value that is not one of the answer values
    (``_ANSWER_STOP_VALUES``: vLLM's ``abort``, a server's ``error``,
    Converse's ``malformed_model_output``) fails as cut too, naming the raw
    value: the text before it is no complete answer.

    A response of a model whose protocol always ends with a stop marker
    (``completion_key``: Ollama's ``done`` line, an OpenAI-compatible
    ``finish_reason``, Converse's ``messageStop``) that carries none ended
    before its final message, so it is cut as well, though nothing reports
    a cut: a server or proxy that closes the stream cleanly mid-generation.

    Streaming passes every chunk through: the stop reason arrives with the
    last chunk, after the output reached the caller, so it is logged only;
    under ``STRICT_STREAM_TRUNCATION`` it then raises, as unstreamed.
    """

    def __init__(
        self,
        prompt_name: str,
        model_id: str,
        purpose: ModelPurpose,
        completion_key: str | None = None,
    ) -> None:
        self.prompt_name = prompt_name
        self.model_id = model_id
        self.purpose = purpose
        self.completion_key = completion_key

    def _warn(self, kind: _StopKind, reason: str) -> None:
        # nosemgrep: python.lang.security.audit.logging.logger-credential-leak.python-logger-credential-disclosure - LLM token counts, not credentials
        logger.warning(
            "'%s' response (%s, model '%s') %s (%s)",
            self.prompt_name,
            self.purpose.value,
            self.model_id,
            _STOP_TEXT[kind][0],
            reason,
        )

    def _ends(self, message: Any) -> bool:
        """Whether ``message`` carries the final message's marker (always,
        for a model whose responses are not checked)."""
        return self.completion_key is None or _has_completion(
            message, self.completion_key
        )

    def _unended(self) -> tuple[_StopKind, str]:
        return "unended", f"no {self.completion_key}"

    def _check(self, message: Any) -> Any:
        if stop := _stop_reason(message) or (
            None if self._ends(message) else self._unended()
        ):
            self._raise(*stop)
        return message

    def _raise(self, kind: _StopKind, reason: str) -> None:
        self._warn(kind, reason)
        error = (
            LLMContentFilteredError if kind == "filtered" else LLMOutputTruncatedError
        )
        raise error(
            f"'{self.prompt_name}' response from model '{self.model_id}' "
            f"{_STOP_TEXT[kind][1]} ({reason}){_remedy(kind, reason)}"
        )

    def invoke(
        self, input: Any, config: RunnableConfig | None = None, **kwargs: Any
    ) -> Any:
        return self._check(input)

    async def ainvoke(
        self, input: Any, config: RunnableConfig | None = None, **kwargs: Any
    ) -> Any:
        return self._check(input)

    def transform(
        self,
        input: Iterator[Any],
        config: RunnableConfig | None = None,
        **kwargs: Any,
    ) -> Iterator[Any]:
        stop = None
        ended = False
        for chunk in input:
            stop = stop or _stop_reason(chunk)
            ended = ended or self._ends(chunk)
            yield chunk
        self._stream_end(stop, ended)

    async def atransform(
        self,
        input: AsyncIterator[Any],
        config: RunnableConfig | None = None,
        **kwargs: Any,
    ) -> AsyncIterator[Any]:
        stop = None
        ended = False
        async for chunk in input:
            stop = stop or _stop_reason(chunk)
            ended = ended or self._ends(chunk)
            yield chunk
        self._stream_end(stop, ended)

    def _stream_end(self, stop: tuple[_StopKind, str] | None, ended: bool) -> None:
        """After a stream's last chunk: its reported stop, else (a stream
        without a chunk too) the missing final message."""
        if stop := stop or (None if ended else self._unended()):
            if STRICT_STREAM_TRUNCATION.get():
                self._raise(*stop)
            self._warn(*stop)


def _content_text(message: Any) -> str | None:
    """A model message's (or a plain string's) text content, else None (a
    list of content blocks: Bedrock's reasoning arrives as typed blocks)."""
    if isinstance(message, str):
        return message
    content = getattr(message, "content", None)
    return content if isinstance(content, str) else None


def _carries_output(chunk: Any) -> bool:
    """Whether a streamed chunk carries output: text (whitespace too: it
    reached the caller, and a retry would repeat it), or content that is not
    text (a structured parser's value). An empty chunk (a reasoning model's
    reasoning, emptied by ``ReasoningStripper`` or sent apart from the
    content, or a server's empty first chunk) carries none."""
    text = _content_text(chunk)
    return text is None or bool(text)


def _with_content(message: Any, text: str) -> Any:
    if isinstance(message, str):
        return text
    return message.model_copy(update={"content": text})


class ReasoningStripper(Runnable[Any, Any]):
    """Drop the reasoning block a model answer starts with, before any parser.

    A reasoning model whose server leaves its reasoning in the answer (an
    Ollama or vLLM server without a reasoning parser, a distilled R1 or
    Qwen3) writes ``<think>...</think>`` (or ``<thinking>``, ``<reasoning>``)
    before it: every answer then started with it, extraction descriptions
    stored and embedded it, the router read a strategy it named, and the
    abstention token was no longer the answer's start. One normaliser in
    ``setup_chain`` (and the output fixers' models) removes it for every
    parser (:func:`~unified_kg_rag.shared.utils.strip_leading_reasoning`).

    A stream holds its first chunks only until it can tell whether they
    open a block, and a block's chunks pass on emptied (their metadata, the
    stop reason with the last one, kept). A message whose answer is empty
    while its server returned reasoning separately
    (``additional_kwargs["reasoning_content"]``) is logged: the output limit
    went to reasoning.
    """

    def __init__(self, prompt_name: str = "") -> None:
        self.prompt_name = prompt_name

    def _strip(self, message: Any) -> Any:
        text = _content_text(message)
        if text is None:
            return message
        stripped = strip_leading_reasoning(text)
        if not stripped.strip() and getattr(message, "additional_kwargs", {}).get(
            "reasoning_content"
        ):
            logger.warning(
                "'%s' response holds reasoning and no answer: raise the output "
                "token limit or lower the reasoning effort",
                self.prompt_name,
            )
        if stripped == text:
            return message
        logger.debug("'%s' response: dropped its leading reasoning", self.prompt_name)
        return _with_content(message, stripped)

    def invoke(
        self, input: Any, config: RunnableConfig | None = None, **kwargs: Any
    ) -> Any:
        return self._strip(input)

    async def ainvoke(
        self, input: Any, config: RunnableConfig | None = None, **kwargs: Any
    ) -> Any:
        return self._strip(input)

    def transform(
        self,
        input: Iterator[Any],
        config: RunnableConfig | None = None,
        **kwargs: Any,
    ) -> Iterator[Any]:
        stream = _ReasoningStream(self.prompt_name)
        for chunk in input:
            yield from stream.feed(chunk)
        yield from stream.flush()

    async def atransform(
        self,
        input: AsyncIterator[Any],
        config: RunnableConfig | None = None,
        **kwargs: Any,
    ) -> AsyncIterator[Any]:
        stream = _ReasoningStream(self.prompt_name)
        async for chunk in input:
            for out in stream.feed(chunk):
                yield out
        for out in stream.flush():
            yield out


class _ReasoningStream:
    """``ReasoningStripper`` over a stream: held chunks until the start
    tells, then the block's chunks emptied, then the answer as it comes.

    A chunk without text before any text (a server streaming the reasoning
    separately, Ollama's native thinking) passes on, and the block's chunks
    pass on emptied as they come, not at its end: downstream sees the model
    streaming, so a stream's first-chunk window measures the model's first
    byte, not the length of its reasoning."""

    def __init__(self, prompt_name: str) -> None:
        self.prompt_name = prompt_name
        self.mode: Literal["start", "reasoning", "after", "answer"] = "start"
        self.held: list[Any] = []
        self.text = ""

    def feed(self, chunk: Any) -> list[Any]:
        text = _content_text(chunk)
        if self.mode == "answer" or (text is None and self.mode == "start"):
            self.mode = "answer"
            return [*self._release(), chunk]
        text = text or ""
        if self.mode == "after":
            if not text.strip():
                return [_with_content(chunk, "")]
            self.mode = "answer"
            return [_with_content(chunk, text.lstrip())]
        if self.mode == "start" and not text and not self.held:
            return [chunk]
        self.held.append(chunk)
        self.text += text
        if self.mode == "start":
            if not opens_reasoning(self.text):
                if may_open_reasoning(self.text):
                    return []
                self.mode = "answer"
                return self._release()
            self.mode = "reasoning"
        end = leading_reasoning_end(self.text)
        if end is None:
            held, self.held = self.held, []
            return [_with_content(c, "") for c in held]
        rest = self.text[end:]
        emptied = [_with_content(c, "") for c in self.held[:-1]]
        last = _with_content(self.held[-1], rest)
        self.held, self.text = [], ""
        self.mode = "answer" if rest.strip() else "after"
        logger.debug("'%s' stream: dropped its leading reasoning", self.prompt_name)
        return [*emptied, last]

    def _release(self) -> list[Any]:
        held, self.held, self.text = self.held, [], ""
        return held

    def flush(self) -> list[Any]:
        # A block never closed (the output ran out while reasoning) has
        # passed on emptied already.
        return self._release()


class TransientRetryRunnable(Runnable[Any, Any]):
    """Retry a chain on transient errors (predicate-based ``with_retry``).

    LangChain's ``Runnable.with_retry`` only matches exception *types*, but a
    transient Bedrock fault is a ``botocore.exceptions.ClientError`` whose
    error code decides retryability (424 ``ModelErrorException`` yes,
    ``ValidationException`` no), so the factory supplies the predicate
    (``is_transient_error``) and :mod:`~unified_kg_rag.adapters.llm.retry`
    applies the same policy as the embedding path. Non-transient errors and
    exhausted retries re-raise the original exception unchanged.

    ``batch``/``abatch`` use the base-class per-input ``invoke``/``ainvoke``, so
    each input is retried independently. Streaming retries only while no
    chunk carrying output (``_carries_output``) has been emitted: a
    reasoning model's emptied reasoning chunks, or an empty first chunk, do
    not stop it, since a retry after them repeats nothing the caller saw.
    Once output reached the caller a failure propagates.

    ``retries_calls=False`` (a model client that retries a whole call
    itself, the OpenAI one) leaves ``invoke``/``ainvoke`` to that client and
    retries only streams, whose failure after the response started no
    client retries.

    The attempts are those of one call (``shared.usage.RetriedCall``): a
    query's limits count it once, so a retry reuses the room its failed
    attempt held; the usage counts each attempt.

    Each backoff is a stop point of a stopped query (its reader's stop or
    its deadline, ``shared.query_stop``): no attempt starts after the stop and a wait
    under way ends at it, raising ``asyncio.CancelledError`` between two
    attempts, where no response is held. A client that retries a call
    itself (the OpenAI one, ``retries_calls=False``) keeps its own waits.
    """

    def __init__(
        self,
        bound: Runnable[Any, Any],
        *,
        operation: str,
        retry: RetryPolicy,
        is_transient: TransientErrorPredicate,
        retries_calls: bool = True,
    ) -> None:
        self.bound = bound
        self.operation = operation
        self.retry = retry
        self.is_transient = is_transient
        self.retries_calls = retries_calls

    @property
    def InputType(self) -> Any:  # noqa: N802 - LangChain API name
        return self.bound.InputType

    @property
    def OutputType(self) -> Any:  # noqa: N802 - LangChain API name
        return self.bound.OutputType

    def _delay(
        self, exc: BaseException, attempt: int, started_at: float
    ) -> float | None:
        return next_transient_retry_delay(
            exc,
            is_transient=self.is_transient,
            operation=self.operation,
            attempt=attempt,
            started_at=started_at,
            policy=self.retry,
        )

    def invoke(
        self, input: Any, config: RunnableConfig | None = None, **kwargs: Any
    ) -> Any:
        if not self.retries_calls:
            return self.bound.invoke(input, config, **kwargs)
        retried = usage.RetriedCall()

        def attempt() -> Any:
            with retried.attempt():
                return self.bound.invoke(input, config, **kwargs)

        return call_with_transient_retry(
            attempt,
            is_transient=self.is_transient,
            operation=self.operation,
            policy=self.retry,
        )

    async def ainvoke(
        self, input: Any, config: RunnableConfig | None = None, **kwargs: Any
    ) -> Any:
        if not self.retries_calls:
            return await self.bound.ainvoke(input, config, **kwargs)
        retried = usage.RetriedCall()

        async def attempt() -> Any:
            with retried.attempt():
                return await self.bound.ainvoke(input, config, **kwargs)

        return await acall_with_transient_retry(
            attempt,
            is_transient=self.is_transient,
            operation=self.operation,
            policy=self.retry,
        )

    # Streaming keeps its own loop: a retry is allowed only before the first
    # chunk, which the call-level helpers cannot observe. Each chunk is read
    # in its attempt (the model call starts on the first read), and the
    # attempt is left before the chunk is yielded to the caller. A caller
    # that stops reading closes the model's stream at once, so its call
    # settles then: astream closes its reader explicitly, as an async
    # generator is closed only on a later turn of the loop; stream's is
    # closed as the for loop's frame unwinds.
    def stream(
        self, input: Any, config: RunnableConfig | None = None, **kwargs: Any
    ) -> Iterator[Any]:
        started_at = time.monotonic()
        attempt = 1
        retried = usage.RetriedCall()
        while True:
            raise_if_stopped()
            emitted = False
            try:
                for chunk in _in_attempt(
                    self.bound.stream(input, config, **kwargs), retried.attempt()
                ):
                    emitted = emitted or _carries_output(chunk)
                    yield chunk
                return
            except Exception as exc:
                delay = None if emitted else self._delay(exc, attempt, started_at)
                if delay is None:
                    raise
                backoff_wait(delay)
                attempt += 1

    async def astream(
        self, input: Any, config: RunnableConfig | None = None, **kwargs: Any
    ) -> AsyncIterator[Any]:
        started_at = time.monotonic()
        attempt = 1
        retried = usage.RetriedCall()
        # No stop check here: on the event loop a stopped query is cancelled
        # (its reader's stop, its deadline), and the backoff below ends at
        # the stop.
        while True:
            emitted = False
            try:
                async with aclosing(
                    _ain_attempt(
                        self.bound.astream(input, config, **kwargs), retried.attempt()
                    )
                ) as chunks:
                    async for chunk in chunks:
                        emitted = emitted or _carries_output(chunk)
                        yield chunk
                return
            except Exception as exc:
                delay = None if emitted else self._delay(exc, attempt, started_at)
                if delay is None:
                    raise
                await abackoff_wait(delay)
                attempt += 1


def _in_attempt(
    chunks: Iterator[Any], attempt: AbstractContextManager[Any]
) -> Generator[Any, None, None]:
    """``chunks``, each read in ``attempt`` (``shared.usage``)."""
    try:
        while True:
            with attempt:
                try:
                    chunk = next(chunks)
                except StopIteration:
                    return
            yield chunk
    finally:
        close = getattr(chunks, "close", None)
        if close is not None:
            close()


async def _ain_attempt(
    chunks: AsyncIterator[Any], attempt: AbstractContextManager[Any]
) -> AsyncGenerator[Any, None]:
    """``chunks``, each read in ``attempt`` (``shared.usage``)."""
    try:
        while True:
            with attempt:
                try:
                    chunk = await anext(chunks)
                except StopAsyncIteration:
                    return
            yield chunk
    finally:
        aclose = getattr(chunks, "aclose", None)
        if aclose is not None:
            await aclose()


class ConfigurationErrorNamer(Runnable[Any, Any]):
    """Raise a chain's model error that every call would meet (no valid
    credentials, a model id the provider refuses, a model the server does
    not hold) as the configuration error the model factory names
    (:func:`~unified_kg_rag.adapters.llm.reachability.model_configuration_error`),
    naming the chain's model: a query then fails as a configuration error
    (``run-rag`` exits 2) whose text says what to change, not as an
    unexpected failure whose provider text every surface masks. Any other
    error passes unchanged. Inside a query chain's transient retry, which
    retries none of these, as it retried none of the provider's errors
    they name."""

    def __init__(self, bound: Runnable[Any, Any], factory: object, model_id: str):
        self.bound = bound
        self.factory = factory
        self.model_id = model_id

    @property
    def InputType(self) -> Any:  # noqa: N802 - LangChain API name
        return self.bound.InputType

    @property
    def OutputType(self) -> Any:  # noqa: N802 - LangChain API name
        return self.bound.OutputType

    def __getattr__(self, name: str) -> Any:
        # Transparent: what a caller reads of the chain (its steps, its
        # first prompt) is the wrapped chain's.
        if name == "bound":
            raise AttributeError(name)
        return getattr(self.bound, name)

    def _named(self, error: Exception) -> ConfigurationError | None:
        return model_configuration_error(self.factory, error, self.model_id)

    def invoke(
        self, input: Any, config: RunnableConfig | None = None, **kwargs: Any
    ) -> Any:
        try:
            return self.bound.invoke(input, config, **kwargs)
        except Exception as e:
            if (named := self._named(e)) is None:
                raise
            raise named from e

    async def ainvoke(
        self, input: Any, config: RunnableConfig | None = None, **kwargs: Any
    ) -> Any:
        try:
            return await self.bound.ainvoke(input, config, **kwargs)
        except Exception as e:
            if (named := self._named(e)) is None:
                raise
            raise named from e

    # A stream's error is named only before its first chunk: the model's
    # configuration fails a call when it starts; an error event after the
    # response began is the stream's.
    def stream(
        self, input: Any, config: RunnableConfig | None = None, **kwargs: Any
    ) -> Iterator[Any]:
        started = False
        chunks = self.bound.stream(input, config, **kwargs)
        try:
            for chunk in chunks:
                started = True
                yield chunk
        except Exception as e:
            if started or (named := self._named(e)) is None:
                raise
            raise named from e
        finally:
            # A caller that stops reading closes the model's stream now.
            close = getattr(chunks, "close", None)
            if close is not None:
                close()

    async def astream(
        self, input: Any, config: RunnableConfig | None = None, **kwargs: Any
    ) -> AsyncIterator[Any]:
        started = False
        try:
            stream = cast(
                AsyncGenerator[Any, None], self.bound.astream(input, config, **kwargs)
            )
            async with aclosing(stream) as chunks:
                async for chunk in chunks:
                    started = True
                    yield chunk
        except Exception as e:
            if started or (named := self._named(e)) is None:
                raise
            raise named from e


def _named_configuration_errors(
    chain: Runnable[Any, Any], factory: object, model_id: str
) -> Runnable[Any, Any]:
    """``chain`` in a :class:`ConfigurationErrorNamer` when ``factory`` names
    configuration errors (its ``configuration_error`` hook), else as is."""
    if getattr(factory, "configuration_error", None) is None:
        return chain
    return ConfigurationErrorNamer(chain, factory, model_id)


def _reachable_and(is_transient: TransientErrorPredicate) -> TransientErrorPredicate:
    """``is_transient`` but for a model server that could not be reached
    (``is_unreachable_error``): a query fails at once naming it
    (``ModelUnreachableError``), not after the retries' backoff, since every
    later call of the query meets the same server."""
    return lambda exc: is_transient(exc) and not is_unreachable_error(exc)


def with_transient_retry(
    runnable: Runnable[Any, Any],
    *,
    operation: str,
    retry: RetryPolicy | None,
    is_transient: TransientErrorPredicate | None = None,
    retries_calls: bool = True,
) -> Runnable[Any, Any]:
    """Wrap ``runnable`` in :class:`TransientRetryRunnable` unless retry is off."""
    if retry is None or retry.max_attempts <= 1 or is_transient is None:
        return runnable
    return TransientRetryRunnable(
        runnable,
        operation=operation,
        retry=retry,
        is_transient=is_transient,
        retries_calls=retries_calls,
    )


class XMLOutputFixingParser(BaseOutputParser[Any]):
    """``parser`` with one repair (the XML parsers' and the JSON parser's
    output fixer): an answer it cannot read goes once to ``repair`` (the
    fixing model behind ``OutputRepairPrompt``, :meth:`with_repair`) with
    the parser's format instructions and the parse error, and the repaired
    answer is read; a repair that still does not parse fails the item. A
    list section the repair still answers with text only
    (``TextOnlySectionError``) is read as empty and recorded instead.

    An empty or whitespace-only completion (e.g. a thinking-only response)
    carries nothing to repair, so a fixer could only invent the structure;
    it fails with the parser's own ``OutputParserException`` instead, which
    the batch retry treats as retryable.
    """

    parser: Any
    repair: Any

    @classmethod
    def with_repair(
        cls, parser: BaseOutputParser[Any], llm: Runnable[Any, Any]
    ) -> XMLOutputFixingParser:
        """``parser`` repaired by ``llm`` (its answer read as text)."""
        prompt = _build_chat_prompt(OutputRepairPrompt.resolve(), None)
        return cls(parser=parser, repair=prompt | llm | StrOutputParser())

    def _repair_inputs(self, completion: str, error: Exception) -> dict[str, str]:
        try:
            expected = str(self.parser.get_format_instructions())
        except (NotImplementedError, AttributeError):
            expected = "the format the task asked for"
        return {
            "format_instructions": expected,
            "answer": completion,
            "problem": f"{type(error).__name__}: {error}",
        }

    def parse(self, completion: str) -> Any:
        if not completion.strip():
            return self.parser.parse(completion)
        try:
            return self.parser.parse(completion)
        except OutputParserException as error:
            repaired = self.repair.invoke(self._repair_inputs(completion, error))
        try:
            return self.parser.parse(repaired)
        except TextOnlySectionError as e:
            return self._read_text_as_empty(e)

    async def aparse(self, completion: str) -> Any:
        if not completion.strip():
            return await self.parser.aparse(completion)
        try:
            return await self.parser.aparse(completion)
        except OutputParserException as error:
            repaired = await self.repair.ainvoke(self._repair_inputs(completion, error))
        try:
            return await self.parser.aparse(repaired)
        except TextOnlySectionError as e:
            return self._read_text_as_empty(e)

    def get_format_instructions(self) -> str:
        return str(self.parser.get_format_instructions())

    @property
    def _type(self) -> str:
        return "xml_output_fixing"

    def _read_text_as_empty(self, error: TextOnlySectionError) -> Any:
        """The fixer's answer (``error.llm_output``) whose list section still
        holds text only, read with that section empty and recorded: the
        model and its repair both said, in prose, that it lists nothing."""
        token = READ_TEXT_SECTIONS_AS_EMPTY.set(True)
        try:
            return self.parser.parse(str(error.llm_output or ""))
        finally:
            READ_TEXT_SECTIONS_AS_EMPTY.reset(token)


def _checked_model(
    llm: Any, prompt_name: str, model_id: str, model_purpose: ModelPurpose
) -> Runnable[Any, Any]:
    """``llm`` followed by what every answer passes before a parser reads
    it: the stop-reason check (``StopReasonGuard``, with the protocol's
    ``completion_key``) and the stripping of a leading reasoning block
    (``ReasoningStripper``). The one model step of a chain (``setup_chain``)
    and of an output fixer's repair call (``_with_fixer``)."""
    guard = StopReasonGuard(prompt_name, model_id, model_purpose, completion_key(llm))
    checked: Runnable[Any, Any] = llm | guard | ReasoningStripper(prompt_name)
    return checked


def usage_model_id(factory: object, model_id: str) -> str:
    """The id ``factory`` records ``model_id``'s usage under (``shared.usage``):
    the Bedrock factory's resolved inference profile, else ``model_id``. A
    cache hit recorded by it counts under the same model as the calls."""
    resolve = getattr(factory, "resolved_model_id", None)
    return str(resolve(model_id)) if resolve is not None else model_id


def create_robust_xml_output_parser(
    factory: LLMFactoryPort,
    enable_output_fixing: bool,
    output_fixing_model_id: str,
    *,
    output_tags: list[str],
    model_purpose: ModelPurpose = ModelPurpose.QUERY,
    min_output_tokens: int = 0,
    parser_class: type[RobustXMLOutputParser] = RobustXMLOutputParser,
    container_tags: Collection[str] = (),
) -> BaseOutputParser[Any]:
    """Build the XML parser (a ``parser_class``), optionally wrapped in an
    LLM output fixer.

    ``output_tags`` are the top-level elements the prompt asks for; the fixer
    is told them, so it repairs toward the prompt's structure. ``model_purpose``
    is forwarded to the fixing LLM so it gets the same per-path policy (the
    response cache, the ingestion effort) as the chain it repairs, and ``min_output_tokens`` (the
    repaired prompt's output floor) so a long output can be re-emitted in full.
    ``container_tags`` adds to the parser class's sections that list
    elements (``RobustXMLOutputParser.container_tags``).
    """
    base_parser = parser_class(tags=output_tags)
    if container_tags:
        base_parser.container_tags = base_parser.container_tags | frozenset(
            container_tags
        )
    if not enable_output_fixing:
        return base_parser

    try:
        fixing_llm = factory.get_model(
            model_id=output_fixing_model_id,
            model_purpose=model_purpose,
            min_output_tokens=min_output_tokens,
        )
        logger.info(
            "Created OutputFixingParser with model: '%s'", output_fixing_model_id
        )
        return _with_fixer(
            base_parser,
            fixing_llm,
            output_fixing_model_id,
            model_purpose,
        )
    except GraphRAGException:
        # Its class says what failed (setup_chain).
        raise
    except Exception as e:
        log_error(
            logger,
            logging.ERROR,
            "Failed to create OutputFixingParser with model %s: %s",
            output_fixing_model_id,
            error=e,
        )
        raise GraphRAGException.caused_by(
            "Failed to create OutputFixingParser", e
        ) from e


def _with_fixer(
    parser: BaseOutputParser[Any],
    fixing_llm: Any,
    model_id: str,
    model_purpose: ModelPurpose,
) -> BaseOutputParser[Any]:
    """``parser`` wrapped in one repair call to ``fixing_llm``, whose answer
    passes the checks every chain's does (``_checked_model``): a repair cut
    at the output limit, or stopped by the content filter, fails as the
    answer it repairs would, instead of parsing what came before the stop."""
    fixer = XMLOutputFixingParser.with_repair(
        parser,
        _checked_model(fixing_llm, "OutputFixingParser", model_id, model_purpose),
    )
    _serialize_once(*getattr(fixer.repair, "steps", ()))
    return fixer


class FixingJsonOutputParser(LLMJsonOutputParser):
    """``LLMJsonOutputParser`` that asks a fixing model once when nothing
    parses: the one failure policy of a JSON answer.

    Read the answer whatever the model family's habits
    (``parse_model_object``), else ask the fixer once (its answer stripped
    of reasoning too), else raise ``OutputParserException``, which the
    caller records as a degraded step (``metadata.degraded_error``) or a
    failed item. The fixing model is built on the first failure only, so a
    chain whose answers parse never builds it. A blank answer has nothing
    to repair and raises at once, as does one cut off inside its last
    object.
    """

    _factory: Any = PrivateAttr(default=None)
    _fixing_model_id: str | None = PrivateAttr(default=None)
    _model_purpose: ModelPurpose = PrivateAttr(default=ModelPurpose.QUERY)
    _min_output_tokens: int = PrivateAttr(default=0)
    _fixer: BaseOutputParser[Any] | None = PrivateAttr(default=None)
    _fixer_lock: threading.Lock = PrivateAttr(default_factory=threading.Lock)

    def _fixing_parser(self) -> BaseOutputParser[Any]:
        with self._fixer_lock:
            if self._fixer is None:
                try:
                    llm = self._factory.get_model(
                        model_id=self._fixing_model_id,
                        model_purpose=self._model_purpose,
                        min_output_tokens=self._min_output_tokens,
                    )
                    plain = LLMJsonOutputParser(
                        answer_keys=self.answer_keys,
                        schema_model=self.schema_model,
                        instructions=self.instructions,
                    )
                    self._fixer = _with_fixer(
                        plain,
                        llm,
                        str(self._fixing_model_id),
                        self._model_purpose,
                    )
                except GraphRAGException:
                    # Its class says what failed (setup_chain).
                    raise
                except Exception as e:
                    raise GraphRAGException.caused_by(
                        "Failed to create OutputFixingParser", e
                    ) from e
            return self._fixer

    def _repairable(self, text: str, error: OutputParserException) -> bool:
        """Whether a fixer may repair ``text``: not blank, not cut off (a
        fixer could only invent the rest), and a fixing model is set."""
        return (
            bool(text.strip())
            and not isinstance(error.__cause__, ModelOutputCutOffError)
            and self._fixing_model_id is not None
        )

    def parse(self, text: str) -> Any:
        try:
            return super().parse(text)
        except OutputParserException as e:
            if not self._repairable(text, e):
                raise
            logger.info("JSON answer did not parse: asking the output fixer once")
            # Optional: a repair never takes the call a query keeps for its
            # answer; then the answer fails to parse as an unrepaired one.
            try:
                with usage.optional_calls():
                    return self._fixing_parser().parse(text)
            except Exception as failure:
                if not self._unrepaired(failure):
                    raise
                raise e from (
                    None if isinstance(failure, OptionalCallSkipped) else failure
                )

    async def aparse(self, text: str) -> Any:
        try:
            return super().parse(text)
        except OutputParserException as e:
            if not self._repairable(text, e):
                raise
            logger.info("JSON answer did not parse: asking the output fixer once")
            try:
                with usage.optional_calls():
                    return await self._fixing_parser().aparse(text)
            except Exception as failure:
                if not self._unrepaired(failure):
                    raise
                raise e from (
                    None if isinstance(failure, OptionalCallSkipped) else failure
                )

    def _unrepaired(self, failure: Exception) -> bool:
        """Whether the repair's ``failure`` leaves the answer unrepaired
        rather than failing it: a repair the limits skipped
        (``OptionalCallSkipped``), or one that failed as the chain's
        transient retry would retry (``transient_error_predicate``, a
        server that could be reached), which would re-run the model call
        that answered, paid again, or a repair that stopped short of an
        answer (``StopReasonGuard``: cut at its output limit, stopped by the
        content filter), which repaired nothing. Any other failure (an
        unreachable server, denied access) fails the answer, as the model's
        own would."""
        if isinstance(
            failure,
            OptionalCallSkipped | LLMOutputTruncatedError | LLMContentFilteredError,
        ):
            return True
        is_transient = _reachable_and(transient_error_predicate(self._factory))
        if not is_transient(failure):
            return False
        log_failure(
            logger,
            logging.WARNING,
            "The output fixer failed; the answer stays unrepaired: %s",
            error=failure,
        )
        return True


def create_json_output_parser(
    factory: LLMFactoryPort,
    output_fixing_model_id: str | None,
    *,
    answer_keys: tuple[str, ...] = (),
    schema: type[BaseModel] | None = None,
    instructions: str = "",
    model_purpose: ModelPurpose = ModelPurpose.QUERY,
    min_output_tokens: int = 0,
) -> FixingJsonOutputParser:
    """The JSON answer parser every JSON prompt uses
    (:class:`FixingJsonOutputParser`), repairing through
    ``output_fixing_model_id`` (``models.roles.fixing``; None: no repair).

    Put it in the chain, or call its ``aparse`` on a chain's raw text.
    ``answer_keys`` and ``schema`` pick and check the answer
    (``parse_model_object``); ``instructions`` tells the fixer what the
    prompt allows besides the object (a sentinel), so it does not dress a
    refusal up as an answer. ``min_output_tokens`` is the repaired prompt's
    output floor, as ``create_robust_xml_output_parser``'s.
    """
    parser = FixingJsonOutputParser(
        answer_keys=answer_keys, schema_model=schema, instructions=instructions
    )
    parser._factory = factory
    parser._fixing_model_id = output_fixing_model_id
    parser._model_purpose = model_purpose
    parser._min_output_tokens = min_output_tokens
    return parser


def _warn_if_unmetered(factory: Any, llm: Any) -> None:
    """Warn once per factory class whose model carries no usage callback
    (``UsageCallbackHandler``, which ``counts_usage``; the package's model
    factories attach it): its calls count in no usage record, query limit
    or run budget."""
    callbacks = getattr(llm, "callbacks", None)
    handlers = (
        callbacks
        if isinstance(callbacks, list)
        else getattr(callbacks, "handlers", None) or []
    )
    if any(getattr(h, "counts_usage", False) for h in handlers):
        return
    name = type(getattr(factory, "factory", factory)).__name__
    warn_once(
        logger,
        ("unmetered", name),
        "Models built by %s carry no UsageCallbackHandler: their calls count "
        "in no usage record, query limit (search.query_max_*) or run budget "
        "(processing.max_run_*); attach one (with_callback) in get_model",
        name,
    )


def setup_chain(
    factory: LLMFactoryPort,
    model_id: str,
    prompt_class: type[BasePrompt],
    parser: BaseOutputParser[Any],
    custom_prompts: CustomPromptConfig | None = None,
    model_purpose: ModelPurpose = ModelPurpose.QUERY,
    min_output_tokens: int | None = None,
    system_suffix: str = "",
    **kwargs: Any,
) -> Runnable[Any, Any]:
    """Build ``prompt | llm | parser`` with the policies of ``model_purpose``.

    ``QUERY`` (the default) gets, when the factory classifies transient
    errors and has a chain retry policy (``is_transient_error`` and
    ``transient_retry``, the Bedrock and local factories), a transient-error
    retry around the whole chain (a model server that could not be reached is
    not retried: the query fails naming it). Ingestion and evaluation call sites pass
    their purpose explicitly: they get no chain-level retry, because ``BatchProcessor`` already retries them and a
    second layer would multiply the attempts. A factory whose client retries
    a whole call itself (the OpenAI-compatible one) names the errors it did
    not retry, a stream's after its response started
    (``is_stream_transient_error``): only streams are retried, on those. A
    factory without a ``transient_retry`` policy leaves query retries to its
    client. ``min_output_tokens`` overrides the prompt's static
    floor with one derived from the config (``BasePrompt.output_floor``).
    ``system_suffix`` is appended to the resolved system template (built-in
    or custom), e.g. the answer prompts' ``search.abstention`` instructions;
    it is template text, so literal braces must be doubled.
    """
    try:
        llm = factory.get_model(
            model_id=model_id,
            model_purpose=model_purpose,
            min_output_tokens=(
                prompt_class.min_output_tokens
                if min_output_tokens is None
                else min_output_tokens
            ),
            **kwargs,
        )
        _warn_if_unmetered(factory, llm)
        model_info = factory.get_model_info(model_id)
        resolved = prompt_class.resolve(custom_prompts=custom_prompts)
        if system_suffix:
            resolved = dataclasses.replace(
                resolved,
                system_prompt_template=resolved.system_prompt_template + system_suffix,
            )
        cache_marker = _prompt_cache_marker(factory, llm, model_info, resolved)
        prompt = _build_chat_prompt(
            resolved,
            cache_marker,
            _prompt_cache_ttl(factory, model_info, cache_marker, model_purpose),
        )
        _serialize_once(prompt, llm)
        # Named after the prompt, so a trace shows "AnswerGenerationPrompt"
        # instead of an anonymous "RunnableSequence".
        chain: Runnable[Any, Any] = (
            prompt
            | _checked_model(llm, prompt_class.__name__, model_id, model_purpose)
            | parser
        ).with_config(run_name=prompt_class.__name__)
        logger.debug("Successfully created LLM chain with model: '%s'", model_id)
        chain = _named_configuration_errors(chain, factory, model_id_value(model_id))
        is_transient = getattr(factory, "is_transient_error", None)
        if model_purpose is not ModelPurpose.QUERY or is_transient is None:
            return chain
        streamed_only = getattr(factory, "is_stream_transient_error", None)
        return with_transient_retry(
            chain,
            operation=prompt_class.__name__,
            retry=getattr(factory, "transient_retry", None),
            is_transient=_reachable_and(streamed_only or is_transient),
            retries_calls=streamed_only is None,
        )
    except GraphRAGException:
        # Its class says what failed, and so whether a retry can succeed: a
        # setting to change (no valid credentials met while the model's id
        # was resolved, say), a model server that could not be reached.
        raise
    except Exception as e:
        log_error(
            logger,
            logging.ERROR,
            "Failed to setup LLM chain with model '%s': %s",
            model_id,
            error=e,
        )
        raise GraphRAGException.caused_by(
            f"Failed to setup LLM chain with model '{model_id}'", e
        ) from e
