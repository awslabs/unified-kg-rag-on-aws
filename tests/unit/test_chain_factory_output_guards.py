# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Model-output guards in ``setup_chain`` and the output fixer (AWS-free).

A response that stopped at its output-token limit is cut mid-answer; parsing
it would silently keep whatever came before the cut (e.g. entities without
the ``<relationships>`` section). The chain fails such a response before the
parser runs. The fake model reports the stop reason the way each integration
does: ``response_metadata["stopReason"]`` (Converse) or ``["stop_reason"]``
(InvokeModel) ``== "max_tokens"``, ``["finish_reason"]`` (OpenAI-compatible)
or ``["done_reason"]`` (Ollama) ``== "length"``.

The output fixer repairs a malformed answer; it must know the expected
top-level tags and must not be asked to repair an empty answer.
"""

from __future__ import annotations

import logging
from collections.abc import Iterator
from typing import Any

import pytest
from langchain_core.exceptions import OutputParserException
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, AIMessageChunk, BaseMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.outputs import ChatGeneration, ChatGenerationChunk, ChatResult

from tests.fixtures.fakes.chat_models import ScriptedLLMFactory
from unified_kg_rag.adapters.llm.chain_factory import (
    ConfigurationErrorNamer,
    TransientRetryRunnable,
    completion_key,
    create_json_output_parser,
    create_robust_xml_output_parser,
    setup_chain,
)
from unified_kg_rag.adapters.llm.langchain import (
    BATCH_ITEM_FAILED,
    BatchProcessor,
    RobustXMLOutputParser,
)
from unified_kg_rag.adapters.llm.retry import describe_cause, item_error_predicate
from unified_kg_rag.domain.models import ModelPurpose
from unified_kg_rag.domain.models.config import RetryPolicy
from unified_kg_rag.domain.prompts import GraphExtractionPrompt
from unified_kg_rag.shared.exceptions import (
    LLMContentFilteredError,
    LLMOutputTruncatedError,
)

pytestmark = pytest.mark.unit

_PARTIAL = (
    "<entities>\n<entity><name>Vendor</name><type>ORG</type></entity>\n"
    "</entities>\n<relationships>\n<relationship><source>Vendor"
)
_COMPLETE = (
    "<entities>\n<entity><name>Vendor</name><type>ORG</type></entity>\n"
    "</entities>\n<relationships>\n</relationships>"
)


class _StopReasonModel(BaseChatModel):
    text: str
    metadata: dict[str, Any]

    @property
    def _llm_type(self) -> str:
        return "stop-reason"

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        reply = AIMessage(content=self.text, response_metadata=dict(self.metadata))
        return ChatResult(generations=[ChatGeneration(message=reply)])

    def _stream(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> Iterator[ChatGenerationChunk]:
        for word in self.text.split(" "):
            yield ChatGenerationChunk(message=AIMessageChunk(content=word + " "))
        yield ChatGenerationChunk(
            message=AIMessageChunk(content="", response_metadata=dict(self.metadata))
        )


class _Factory:
    def __init__(self, text: str, metadata: dict[str, Any]) -> None:
        self.text = text
        self.metadata = metadata

    def get_model(self, model_id: Any, **kwargs: Any) -> _StopReasonModel:
        return _StopReasonModel(text=self.text, metadata=self.metadata)

    def get_model_info(self, model_id: Any) -> None:
        return None


class _RecordingParser(RobustXMLOutputParser):
    calls: int = 0

    def parse(self, text: str) -> dict[str, Any]:
        type(self).calls += 1
        return super().parse(text)


_INPUT = {
    "input_text": "Vendor ships parts to Buyer.",
    "max_entities_per_chunk": 10,
    "max_relationships_per_chunk": 10,
    "entity_types": "ORG",
    "relationship_types": "WORKS_FOR",
    "target_language": "en",
}


def _chain(text: str, metadata: dict[str, Any], parser: Any = None) -> Any:
    return setup_chain(
        factory=_Factory(text, metadata),
        model_id="fake-model",
        prompt_class=GraphExtractionPrompt,
        parser=parser or RobustXMLOutputParser(),
        model_purpose=ModelPurpose.INGESTION,
    )


@pytest.mark.parametrize(
    "metadata",
    [
        {"stopReason": "max_tokens"},
        {"stop_reason": "max_tokens"},
        {"finish_reason": "length"},
        {"done_reason": "length"},
        # Generation filled the context window: cut the same way.
        {"stopReason": "model_context_window_exceeded"},
        {"stop_reason": "model_context_window_exceeded"},
    ],
)
def test_truncated_response_fails_before_parsing(metadata, caplog) -> None:
    _RecordingParser.calls = 0
    chain = _chain(_PARTIAL, metadata, parser=_RecordingParser())
    with caplog.at_level(logging.WARNING), pytest.raises(LLMOutputTruncatedError):
        chain.invoke(_INPUT)
    assert _RecordingParser.calls == 0
    assert "GraphExtractionPrompt" in caplog.text
    ((key, value),) = metadata.items()
    assert f"{key}={value}" in caplog.text


async def test_truncated_response_fails_async() -> None:
    chain = _chain(_PARTIAL, {"stopReason": "max_tokens"})
    with pytest.raises(LLMOutputTruncatedError):
        await chain.ainvoke(_INPUT)


@pytest.mark.parametrize(
    "metadata",
    [
        {"stopReason": "end_turn"},
        {"stop_reason": "end_turn"},
        {"finish_reason": "stop"},
        {"done_reason": "stop"},
        {},
    ],
)
def test_complete_response_parses(metadata) -> None:
    out = _chain(_COMPLETE, metadata).invoke(_INPUT)
    assert out == {
        "entities": {"entity": {"name": "Vendor", "type": "ORG"}},
        "relationships": {},
    }


# Every documented value of the four stop keys, and how the guard reads it:
# Converse ``stopReason``, Anthropic InvokeModel ``stop_reason``,
# OpenAI-compatible ``finish_reason`` (vLLM adds ``abort``), Ollama
# ``done_reason``.
_STOP_TABLE = [
    ("stopReason", "end_turn", None),
    ("stopReason", "tool_use", None),
    ("stopReason", "stop_sequence", None),
    ("stopReason", "max_tokens", LLMOutputTruncatedError),
    ("stopReason", "model_context_window_exceeded", LLMOutputTruncatedError),
    ("stopReason", "guardrail_intervened", LLMContentFilteredError),
    ("stopReason", "content_filtered", LLMContentFilteredError),
    ("stopReason", "malformed_model_output", "other"),
    ("stopReason", "malformed_tool_use", "other"),
    ("stop_reason", "end_turn", None),
    ("stop_reason", "stop_sequence", None),
    ("stop_reason", "tool_use", None),
    ("stop_reason", "max_tokens", LLMOutputTruncatedError),
    ("stop_reason", "model_context_window_exceeded", LLMOutputTruncatedError),
    ("stop_reason", "refusal", LLMContentFilteredError),
    ("stop_reason", "pause_turn", "other"),
    ("finish_reason", "stop", None),
    ("finish_reason", "tool_calls", None),
    ("finish_reason", "function_call", None),
    ("finish_reason", "eos_token", None),
    # langchain-aws reports Converse's value under this key as well.
    ("finish_reason", "end_turn", None),
    ("finish_reason", "length", LLMOutputTruncatedError),
    ("finish_reason", "content_filter", LLMContentFilteredError),
    ("finish_reason", "abort", "other"),
    ("finish_reason", "error", "other"),
    ("done_reason", "stop", None),
    ("done_reason", "length", LLMOutputTruncatedError),
    ("done_reason", "load", "other"),
    ("done_reason", "unload", "other"),
]


@pytest.mark.parametrize(("key", "value", "expected"), _STOP_TABLE)
def test_every_documented_stop_value_is_an_answer_or_a_named_non_answer(
    key, value, expected, caplog
) -> None:
    # imp A2-1: a stop value outside the known non-answer values (vLLM's
    # abort, Converse's malformed_model_output) was read as an answer.
    chain = _chain(_COMPLETE, {key: value})
    if expected is None:
        assert chain.invoke(_INPUT)["entities"]
        return
    error = LLMOutputTruncatedError if expected == "other" else expected
    with caplog.at_level(logging.WARNING), pytest.raises(error) as raised:
        chain.invoke(_INPUT)
    assert f"{key}={value}" in str(raised.value)
    if expected == "other":
        assert type(raised.value) is LLMOutputTruncatedError
        assert "not an answer" in str(raised.value)
        assert "not an answer" in caplog.text


@pytest.mark.parametrize(
    ("metadata", "remedy"),
    [
        ({"stopReason": "max_tokens"}, True),
        ({"finish_reason": "length"}, True),
        ({"done_reason": "length"}, True),
        # A larger output ceiling does not fix a full context window.
        ({"stopReason": "model_context_window_exceeded"}, False),
        ({"finish_reason": "abort"}, False),
    ],
)
def test_a_cut_response_names_the_setting_that_raises_its_limit(
    metadata, remedy
) -> None:
    # imp A2-3: the cut was reported as an unexpected error; the fix (raise
    # the output limit) appeared nowhere.
    from unified_kg_rag.shared.exceptions import operator_error_text, shown_error_text

    with pytest.raises(LLMOutputTruncatedError) as raised:
        _chain(_COMPLETE, metadata).invoke(_INPUT)
    text = operator_error_text(raised.value)
    ((key, value),) = metadata.items()
    assert "'GraphExtractionPrompt' response from model 'fake-model'" in text
    assert f"({key}={value})" in text
    assert ("models.default_max_output_tokens" in text) is remedy
    assert ("providers.llm.max_output_tokens" in text) is remedy
    # The caller (an MCP agent) still reads the class's masked text.
    assert "unexpected error" in shown_error_text(raised.value, audience="caller")


async def test_an_unknown_stop_value_fails_async() -> None:
    with pytest.raises(LLMOutputTruncatedError, match="finish_reason=abort"):
        await _chain(_COMPLETE, {"finish_reason": "abort"}).ainvoke(_INPUT)


def test_an_unknown_stop_value_on_a_stream_raises_under_strict_streaming() -> None:
    from unified_kg_rag.adapters.llm.chain_factory import STRICT_STREAM_TRUNCATION

    chain = setup_chain(
        factory=_Factory("Vendor ships", {"finish_reason": "abort"}),
        model_id="fake-model",
        prompt_class=GraphExtractionPrompt,
        parser=StrOutputParser(),
        model_purpose=ModelPurpose.QUERY,
    )
    token = STRICT_STREAM_TRUNCATION.set(True)
    try:
        with pytest.raises(LLMOutputTruncatedError, match="finish_reason=abort"):
            list(chain.stream(_INPUT))
    finally:
        STRICT_STREAM_TRUNCATION.reset(token)


@pytest.mark.parametrize(
    "metadata",
    [
        # Converse: a content filter, or a guardrail, stopped the response.
        {"stopReason": "content_filtered"},
        {"stopReason": "guardrail_intervened"},
        # Anthropic InvokeModel: the model refused.
        {"stop_reason": "refusal"},
        # OpenAI-compatible: the server's content filter.
        {"finish_reason": "content_filter"},
    ],
)
def test_filtered_response_fails_before_parsing_and_names_the_filter(
    metadata, caplog
) -> None:
    # e2e-l3-1: Bedrock's content_filtered answer ('' text) passed as an
    # ordinary answer; only the truncation stop reasons were read.
    _RecordingParser.calls = 0
    chain = _chain("", metadata, parser=_RecordingParser())
    with (
        caplog.at_level(logging.WARNING),
        pytest.raises(LLMContentFilteredError, match="content filter"),
    ):
        chain.invoke(_INPUT)
    assert _RecordingParser.calls == 0
    ((key, value),) = metadata.items()
    assert f"{key}={value}" in caplog.text
    assert "content filter" in caplog.text


def test_a_filtered_stream_raises_under_strict_streaming() -> None:
    from unified_kg_rag.adapters.llm.chain_factory import STRICT_STREAM_TRUNCATION

    chain = setup_chain(
        factory=_Factory("Vendor ships", {"stopReason": "content_filtered"}),
        model_id="fake-model",
        prompt_class=GraphExtractionPrompt,
        parser=StrOutputParser(),
        model_purpose=ModelPurpose.QUERY,
    )
    token = STRICT_STREAM_TRUNCATION.set(True)
    try:
        with pytest.raises(LLMContentFilteredError):
            list(chain.stream(_INPUT))
    finally:
        STRICT_STREAM_TRUNCATION.reset(token)


def test_a_filtered_item_is_its_own_failure_called_once() -> None:
    # Counted against its document (an item error), not retried (the same
    # input meets the same filter), and named as filtered, not "unparseable".
    _CountingModel.calls = 0
    chain = setup_chain(
        factory=_CountingFactory("", {"stopReason": "content_filtered"}),
        model_id="fake-model",
        prompt_class=GraphExtractionPrompt,
        parser=RobustXMLOutputParser(),
        model_purpose=ModelPurpose.INGESTION,
    )
    errors: dict[int, BaseException] = {}
    results = BatchProcessor(
        retry=RetryPolicy(base_delay_seconds=1.0, max_delay_seconds=0),
    ).execute_with_fallback(
        [_INPUT],
        lambda items: list(items),
        chain.invoke,
        "extraction",
        False,
        errors,
    )
    assert results == [BATCH_ITEM_FAILED]
    assert _CountingModel.calls == 1
    error = errors[0]
    assert isinstance(error, LLMContentFilteredError)
    assert item_error_predicate(object())(error)
    assert describe_cause(error) == "responses the provider's content filter stopped"
    assert describe_cause(LLMOutputTruncatedError("cut")) == (
        "output that does not parse or was cut off"
    )


class _ConverseTypedModel(_StopReasonModel):
    """Reports the ``_llm_type`` of langchain-aws's Converse model, whose
    responses always end with ``messageStop`` (``stopReason``)."""

    @property
    def _llm_type(self) -> str:
        return "amazon_bedrock_converse_chat"


class _ConverseFactory(_Factory):
    def get_model(self, model_id: Any, **kwargs: Any) -> Any:
        # Bound, as a model with bound call options is: read through.
        return _ConverseTypedModel(text=self.text, metadata=self.metadata).bind(
            stop=["</never>"]
        )


def test_completion_key_reads_a_bound_model_and_skips_unknown_ones() -> None:
    assert completion_key(_ConverseFactory("", {}).get_model("m")) == "stopReason"
    assert completion_key(_StopReasonModel(text="", metadata={})) is None
    # Only a runnable's ``bound`` is followed: a stand-in whose every
    # attribute exists (a mock factory's model, as the fixer now reads too)
    # is no endless chain.
    from unittest.mock import MagicMock

    assert completion_key(MagicMock()) is None


@pytest.mark.parametrize(
    ("metadata", "fails"), [({}, True), ({"stopReason": "end_turn"}, False)]
)
def test_a_response_without_its_protocols_final_marker_is_cut(metadata, fails) -> None:
    chain = setup_chain(
        factory=_ConverseFactory(_COMPLETE, metadata),
        model_id="fake-model",
        prompt_class=GraphExtractionPrompt,
        parser=RobustXMLOutputParser(),
        model_purpose=ModelPurpose.INGESTION,
    )
    if fails:
        with pytest.raises(LLMOutputTruncatedError, match=r"\(no stopReason\)"):
            chain.invoke(_INPUT)
    else:
        assert chain.invoke(_INPUT)["entities"]


def test_truncated_item_is_a_batch_failure() -> None:
    chain = _chain(_PARTIAL, {"stopReason": "max_tokens"})
    results = BatchProcessor(retry=RetryPolicy(max_attempts=1)).execute_with_fallback(
        items_to_process=[_INPUT],
        prepare_inputs_func=lambda items: list(items),
        sequential_func=chain.invoke,
        task_name="extraction",
        show_progress=False,
    )
    assert results == [BATCH_ITEM_FAILED]


class _CountingModel(_StopReasonModel):
    calls: int = 0

    def _generate(self, *args: Any, **kwargs: Any) -> ChatResult:
        type(self).calls += 1
        return super()._generate(*args, **kwargs)


class _CountingFactory(_Factory):
    def get_model(self, model_id: Any, **kwargs: Any) -> _CountingModel:
        return _CountingModel(text=self.text, metadata=self.metadata)


def _counting_chain() -> Any:
    _CountingModel.calls = 0
    return setup_chain(
        factory=_CountingFactory(_PARTIAL, {"stopReason": "max_tokens"}),
        model_id="fake-model",
        prompt_class=GraphExtractionPrompt,
        parser=RobustXMLOutputParser(),
        model_purpose=ModelPurpose.INGESTION,
    )


def test_truncated_item_is_called_once() -> None:
    # The same input hits the same output limit, so the retry pass skips it
    # even though every other error is retried (is_transient_error=None).
    chain = _counting_chain()
    good = {**_INPUT, "input_text": "Buyer pays Vendor."}
    calls: list[str] = []

    def call(single: dict[str, Any]) -> Any:
        calls.append(single["input_text"])
        if single is good:
            return "ok"
        return chain.invoke(single)

    results = BatchProcessor(
        retry=RetryPolicy(base_delay_seconds=1.0, max_delay_seconds=0),
    ).execute_with_fallback(
        items_to_process=[_INPUT, good],
        prepare_inputs_func=lambda items: list(items),
        sequential_func=call,
        task_name="extraction",
        show_progress=False,
    )
    assert results == [BATCH_ITEM_FAILED, "ok"]
    assert _CountingModel.calls == 1
    assert len(calls) == 2


async def test_truncated_item_is_called_once_async() -> None:
    chain = _counting_chain()
    results = await BatchProcessor(
        retry=RetryPolicy(base_delay_seconds=1.0, max_delay_seconds=0),
    ).aexecute_with_fallback(
        items_to_process=[_INPUT],
        prepare_inputs_func=lambda items: list(items),
        sequential_func=chain.ainvoke,
        task_name="extraction",
        show_progress=False,
    )
    assert results == [BATCH_ITEM_FAILED]
    assert _CountingModel.calls == 1


def test_streaming_passes_chunks_through_and_warns(caplog) -> None:
    # Streamed output has already reached the caller when the stop reason
    # arrives, so it is logged instead of raised.
    chain = setup_chain(
        factory=_Factory("Vendor ships parts", {"stopReason": "max_tokens"}),
        model_id="fake-model",
        prompt_class=GraphExtractionPrompt,
        parser=StrOutputParser(),
        model_purpose=ModelPurpose.INGESTION,
    )
    with caplog.at_level(logging.WARNING):
        chunks = list(chain.stream(_INPUT))
    assert len(chunks) > 1
    assert "".join(chunks) == "Vendor ships parts "
    assert "max_tokens" in caplog.text


# --------------------------------------------------------------------------- #
# Output-fixing fallback
# --------------------------------------------------------------------------- #
class _RecordingFixer:
    """Fixing-LLM factory that records every repair prompt it is sent."""

    def __init__(self, reply: str) -> None:
        self.prompts: list[str] = []
        self.reply = reply

    def respond(self, system: str, human: str) -> str:
        self.prompts.append(human)
        return self.reply


def _fixing_parser(fixer: _RecordingFixer, tags: list[str]) -> Any:
    return create_robust_xml_output_parser(
        factory=ScriptedLLMFactory(fixer.respond),
        enable_output_fixing=True,
        output_fixing_model_id="fake-fixer",
        output_tags=tags,
    )


@pytest.mark.parametrize("completion", ["", "  \n\t"])
def test_blank_output_is_not_sent_to_the_fixer(completion) -> None:
    # A blank answer (e.g. thinking only) has nothing to repair: the fixer
    # could only invent the structure, so the parse fails instead.
    fixer = _RecordingFixer(_COMPLETE)
    parser = _fixing_parser(fixer, ["entities", "relationships"])
    with pytest.raises(OutputParserException):
        parser.parse(completion)
    assert fixer.prompts == []


async def test_blank_output_is_not_sent_to_the_fixer_async() -> None:
    fixer = _RecordingFixer(_COMPLETE)
    parser = _fixing_parser(fixer, ["entities", "relationships"])
    with pytest.raises(OutputParserException):
        await parser.aparse(" ")
    assert fixer.prompts == []


def test_fixer_is_told_the_expected_top_level_tags() -> None:
    fixer = _RecordingFixer("<claims><claim><subject>Vendor</subject></claim></claims>")
    parser = _fixing_parser(fixer, ["claims"])
    out = parser.parse("Vendor supplies Buyer, but no XML here")
    assert out == {"claims": {"claim": {"subject": "Vendor"}}}
    (prompt,) = fixer.prompts
    assert "<claims>" in prompt
    assert "None" not in prompt


def test_format_instructions_list_each_top_level_tag() -> None:
    instructions = RobustXMLOutputParser(
        tags=["entities", "relationships"]
    ).get_format_instructions()
    assert "<entities>" in instructions
    assert "<relationships>" in instructions


# --------------------------------------------------------------------------- #
# The fixer's repair call passes the same stop-reason checks
# --------------------------------------------------------------------------- #
class _OllamaTypedModel(_StopReasonModel):
    """Reports the ``_llm_type`` of langchain-ollama's model, whose
    responses always end with a ``done`` line."""

    @property
    def _llm_type(self) -> str:
        return "chat-ollama"


class _RepairFactory(_Factory):
    """A fixing model of ``model_class`` answering ``text`` with
    ``metadata``; records the ``get_model`` keyword arguments."""

    def __init__(
        self, model_class: type[_StopReasonModel], text: str, metadata: dict[str, Any]
    ) -> None:
        super().__init__(text, metadata)
        self.model_class = model_class
        self.requests: list[dict[str, Any]] = []

    def get_model(self, model_id: Any, **kwargs: Any) -> Any:
        self.requests.append(kwargs)
        return self.model_class(text=self.text, metadata=self.metadata)


# A repair that stopped short of an answer: cut at the output limit
# (Converse), or ended without the protocol's final ``done`` line (Ollama).
_STOPPED_REPAIRS = [
    pytest.param(
        _ConverseTypedModel, {"stopReason": "max_tokens"}, id="converse-limit"
    ),
    pytest.param(_OllamaTypedModel, {}, id="ollama-no-done"),
]
# Complete as far as its text goes: only the stop reason says it was cut.
_CUT_XML_REPAIR = "<entities><entity><name>Vendor</name></entity></entities>"


@pytest.mark.parametrize(("model_class", "metadata"), _STOPPED_REPAIRS)
def test_a_stopped_xml_repair_fails_as_cut(model_class, metadata, caplog) -> None:
    factory = _RepairFactory(model_class, _CUT_XML_REPAIR, metadata)
    parser = create_robust_xml_output_parser(
        factory,
        True,
        "fake-fixer",
        output_tags=["entities", "relationships"],
        model_purpose=ModelPurpose.INGESTION,
    )
    with caplog.at_level(logging.WARNING), pytest.raises(LLMOutputTruncatedError):
        parser.parse("Vendor supplies Buyer, but no XML here")
    assert "'OutputFixingParser' response (ingestion, model 'fake-fixer')" in (
        caplog.text
    )


@pytest.mark.parametrize(("model_class", "metadata"), _STOPPED_REPAIRS)
async def test_a_stopped_xml_repair_fails_as_cut_async(model_class, metadata) -> None:
    factory = _RepairFactory(model_class, _CUT_XML_REPAIR, metadata)
    parser = create_robust_xml_output_parser(
        factory, True, "fake-fixer", output_tags=["entities", "relationships"]
    )
    with pytest.raises(LLMOutputTruncatedError):
        await parser.aparse("Vendor supplies Buyer, but no XML here")


@pytest.mark.parametrize(
    ("model_class", "metadata"),
    [
        (_ConverseTypedModel, {"stopReason": "end_turn"}),
        (_OllamaTypedModel, {"done": True, "done_reason": "stop"}),
    ],
)
def test_a_complete_xml_repair_still_parses(model_class, metadata) -> None:
    parser = create_robust_xml_output_parser(
        _RepairFactory(model_class, _COMPLETE, metadata),
        True,
        "fake-fixer",
        output_tags=["entities", "relationships"],
    )
    assert parser.parse("Vendor supplies Buyer, but no XML here")["entities"]


def test_an_extraction_item_whose_repair_was_cut_is_a_failed_item() -> None:
    # The first answer is complete but malformed; its repair is cut: the
    # item fails (``units_failed``) instead of keeping what came before
    # the cut.
    parser = create_robust_xml_output_parser(
        _RepairFactory(
            _ConverseTypedModel, _CUT_XML_REPAIR, {"stopReason": "max_tokens"}
        ),
        True,
        "fake-fixer",
        output_tags=["entities", "relationships"],
        model_purpose=ModelPurpose.INGESTION,
    )
    chain = _chain(
        "I could not format this as XML.", {"stopReason": "end_turn"}, parser
    )
    results = BatchProcessor(retry=RetryPolicy(max_attempts=1)).execute_with_fallback(
        items_to_process=[_INPUT],
        prepare_inputs_func=lambda items: list(items),
        sequential_func=chain.invoke,
        task_name="extraction",
        show_progress=False,
    )
    assert results == [BATCH_ITEM_FAILED]


@pytest.mark.parametrize(("model_class", "metadata"), _STOPPED_REPAIRS)
async def test_a_stopped_json_repair_leaves_the_answer_unrepaired(
    model_class, metadata
) -> None:
    # The JSON reader's callers record an unreadable answer as a degraded
    # step (``OutputParserException``); a repair that stopped short
    # repaired nothing, so the answer stays unrepaired, with the stop as
    # its cause, instead of reading the cut repair as the answer.
    factory = _RepairFactory(model_class, '{"verdict": "yes"}', metadata)
    parser = create_json_output_parser(
        factory, "fake-fixer", answer_keys=("verdict",), min_output_tokens=900
    )
    with pytest.raises(OutputParserException) as raised:
        parser.parse("verdict: yes")
    assert isinstance(raised.value.__cause__, LLMOutputTruncatedError)
    with pytest.raises(OutputParserException) as raised:
        await parser.aparse("verdict: yes")
    assert isinstance(raised.value.__cause__, LLMOutputTruncatedError)
    # The fixing model gets the repaired prompt's output floor.
    assert {r.get("min_output_tokens") for r in factory.requests} == {900}


def test_a_complete_json_repair_still_parses() -> None:
    factory = _RepairFactory(
        _ConverseTypedModel, '{"verdict": "yes"}', {"stopReason": "end_turn"}
    )
    parser = create_json_output_parser(factory, "fake-fixer", answer_keys=("verdict",))
    assert parser.parse("verdict: yes") == {"verdict": "yes"}


# --------------------------------------------------------------------------- #
# The guard over a synchronous stream, through a query chain's wrappers
# --------------------------------------------------------------------------- #
class _WrappedQueryFactory(_ConverseFactory):
    """A Converse-typed model whose query chains get the transient retry
    (``is_transient_error`` + ``transient_retry``) and the configuration
    error namer (``configuration_error``): ``chain.stream`` reaches the
    guard's synchronous ``transform`` through ``TransientRetryRunnable``
    and ``ConfigurationErrorNamer``."""

    transient_retry = RetryPolicy(max_attempts=2)

    def is_transient_error(self, exc: BaseException) -> bool:
        return False

    def configuration_error(self, exc: BaseException, model_id: Any) -> None:
        return None


def _wrapped_stream_chain(metadata: dict[str, Any]) -> Any:
    chain = setup_chain(
        factory=_WrappedQueryFactory("Vendor ships parts", metadata),
        model_id="fake-model",
        prompt_class=GraphExtractionPrompt,
        parser=StrOutputParser(),
        model_purpose=ModelPurpose.QUERY,
    )
    assert isinstance(chain, TransientRetryRunnable)
    assert isinstance(chain.bound, ConfigurationErrorNamer)
    return chain


@pytest.mark.parametrize(
    ("metadata", "reason"),
    [({}, r"\(no stopReason\)"), ({"stopReason": "max_tokens"}, "max_tokens")],
    ids=["unended", "limit"],
)
def test_a_stopped_sync_stream_raises_under_strict_streaming(metadata, reason) -> None:
    # A stream without its protocol's final message is cut as one that
    # reports the limit: after its last chunk, under strict streaming.
    from unified_kg_rag.adapters.llm.chain_factory import STRICT_STREAM_TRUNCATION

    chunks: list[str] = []
    token = STRICT_STREAM_TRUNCATION.set(True)
    try:
        with pytest.raises(LLMOutputTruncatedError, match=reason):
            for chunk in _wrapped_stream_chain(metadata).stream(_INPUT):
                chunks.append(chunk)
    finally:
        STRICT_STREAM_TRUNCATION.reset(token)
    assert "".join(chunks) == "Vendor ships parts "


def test_a_stopped_sync_stream_warns_otherwise(caplog) -> None:
    with caplog.at_level(logging.WARNING):
        chunks = list(_wrapped_stream_chain({}).stream(_INPUT))
    assert "".join(chunks) == "Vendor ships parts "
    assert "mid-generation) (no stopReason)" in caplog.text


def test_a_complete_sync_stream_passes_under_strict_streaming(caplog) -> None:
    from unified_kg_rag.adapters.llm.chain_factory import STRICT_STREAM_TRUNCATION

    token = STRICT_STREAM_TRUNCATION.set(True)
    try:
        with caplog.at_level(logging.WARNING):
            chunks = list(
                _wrapped_stream_chain({"stopReason": "end_turn"}).stream(_INPUT)
            )
    finally:
        STRICT_STREAM_TRUNCATION.reset(token)
    assert "".join(chunks) == "Vendor ships parts "
    assert "'GraphExtractionPrompt' response" not in caplog.text
