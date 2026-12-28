# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Prompt-cache markers on the rendered Bedrock request (AWS-free).

Checks what langchain-aws actually sends, not just the LangChain message: the
Converse path (every inference profile) drops an Anthropic ``cache_control``
key, so it must carry a native ``cachePoint`` system block, while the
InvokeModel path keeps ``cache_control``. The chains are built by the real
factory with the real chat-model classes and a stub boto client.
"""

from __future__ import annotations

from typing import Any

import pytest
from langchain_aws.chat_models.bedrock import _format_anthropic_messages
from langchain_aws.chat_models.bedrock_converse import _messages_to_bedrock
from langchain_core.output_parsers import StrOutputParser

from tests.fixtures.fakes.boto import FakeBotoSession
from unified_kg_rag.adapters.aws.bedrock import (
    BedrockCrossRegionModelHelper,
    BedrockLanguageModelFactory,
)
from unified_kg_rag.adapters.llm.chain_factory import setup_chain
from unified_kg_rag.adapters.llm.token_estimate import estimate_token_count
from unified_kg_rag.domain.models import Config, LanguageModelId, ModelPurpose
from unified_kg_rag.domain.prompts import BasePrompt
from unified_kg_rag.domain.prompts.data_processing import (
    DescriptionSummarizationPrompt,
)
from unified_kg_rag.domain.prompts.graph_extraction import GraphRefinementPrompt

pytestmark = pytest.mark.unit

_CACHE_POINT = {"cachePoint": {"type": "default"}}


def _messages(
    mocker: Any,
    model_id: str,
    resolved_id: str,
    prompt_cls: type[BasePrompt],
    config: Config | None = None,
) -> tuple[Any, list[Any]]:
    mocker.patch.object(
        BedrockCrossRegionModelHelper,
        "get_cross_region_model_id",
        return_value=resolved_id,
    )
    factory = BedrockLanguageModelFactory(
        config or Config(), boto_session=FakeBotoSession()  # type: ignore[arg-type]
    )
    # INGESTION: no query retry wrapper, so the chain is the bare sequence.
    chain = setup_chain(
        factory,
        model_id,
        prompt_cls,
        StrOutputParser(),
        model_purpose=ModelPurpose.INGESTION,
    )
    prompt, llm = chain.first, chain.middle[0]  # type: ignore[attr-defined]
    values = dict.fromkeys(prompt.input_variables, "synthetic")
    return llm, prompt.format_messages(**values)


def test_long_system_prompt_is_in_range_for_the_tests() -> None:
    long_tokens = estimate_token_count(GraphRefinementPrompt.system_prompt_template)
    short_tokens = estimate_token_count(
        DescriptionSummarizationPrompt.system_prompt_template
    )
    assert short_tokens < 512 < 1024 < long_tokens < 4096


def test_converse_request_carries_a_cache_point(mocker: Any) -> None:
    model = LanguageModelId.CLAUDE_V5_5_SONNET
    llm, messages = _messages(
        mocker, model, f"global.{model.value}", GraphRefinementPrompt
    )
    assert type(llm).__name__ == "ChatBedrockConverse"
    _, system = _messages_to_bedrock(messages)
    assert system[-1] == _CACHE_POINT
    assert len(system) == 2 and "text" in system[0]


def test_invoke_model_request_carries_cache_control(mocker: Any) -> None:
    model = LanguageModelId.CLAUDE_V4_1_OPUS
    llm, messages = _messages(mocker, model, model.value, GraphRefinementPrompt)
    assert type(llm).__name__ == "ChatBedrock"
    system, _ = _format_anthropic_messages(messages)
    assert isinstance(system, list)
    assert system[0]["cache_control"] == {"type": "ephemeral"}


def test_short_system_prompt_gets_no_marker(mocker: Any) -> None:
    model = LanguageModelId.CLAUDE_V5_5_SONNET
    _, messages = _messages(
        mocker, model, f"global.{model.value}", DescriptionSummarizationPrompt
    )
    _, system = _messages_to_bedrock(messages)
    assert _CACHE_POINT not in system


def test_model_minimum_gates_the_marker(mocker: Any) -> None:
    # Haiku 4.5 needs 4096 tokens per checkpoint; the long prompt is below it.
    model = LanguageModelId.CLAUDE_V4_5_HAIKU
    _, messages = _messages(
        mocker, model, f"global.{model.value}", GraphRefinementPrompt
    )
    _, system = _messages_to_bedrock(messages)
    assert _CACHE_POINT not in system


def test_gpt_request_has_no_cache_marker(mocker: Any) -> None:
    model = LanguageModelId.GPT_V6_SOL
    _, messages = _messages(
        mocker, model, f"global.{model.value}", GraphRefinementPrompt
    )
    _, system = _messages_to_bedrock(messages)
    assert system == [{"text": system[0]["text"]}]


def test_an_override_turns_the_cache_point_on_for_gpt(mocker: Any) -> None:
    # AWS documents Converse as supporting no cache marker for GPT, so the
    # records ask for none; the service takes one all the same, and a
    # deployment can choose to send it.
    model = LanguageModelId.GPT_V6_2_SOL
    config = Config(
        aws={
            "bedrock": {
                "model_overrides": {model.value: {"supports_prompt_caching": True}}
            }
        }
    )
    for prompt_cls, marked in (
        (GraphRefinementPrompt, True),
        (DescriptionSummarizationPrompt, False),  # below 1,024 tokens
    ):
        _, messages = _messages(
            mocker, model, f"global.{model.value}", prompt_cls, config
        )
        _, system = _messages_to_bedrock(messages)
        assert (system[-1] == _CACHE_POINT) is marked, prompt_cls.__name__


# --- query_prompt_cache_ttl --------------------------------------------------


def _query_system(
    mocker: Any,
    model_id: str,
    resolved_id: str,
    *,
    ttl: str,
    purpose: ModelPurpose = ModelPurpose.QUERY,
) -> Any:
    mocker.patch.object(
        BedrockCrossRegionModelHelper,
        "get_cross_region_model_id",
        return_value=resolved_id,
    )
    config = Config()
    config.aws.bedrock.query_prompt_cache_ttl = ttl  # type: ignore[assignment]
    factory = BedrockLanguageModelFactory(
        config, boto_session=FakeBotoSession()  # type: ignore[arg-type]
    )
    chain = setup_chain(
        factory,
        model_id,
        GraphRefinementPrompt,
        StrOutputParser(),
        model_purpose=purpose,
    )
    # A QUERY chain is wrapped in the transient retry; unwrap it.
    inner = getattr(chain, "bound", chain)
    prompt, llm = inner.first, inner.middle[0]
    messages = prompt.format_messages(**dict.fromkeys(prompt.input_variables, "x"))
    if type(llm).__name__ == "ChatBedrockConverse":
        return _messages_to_bedrock(messages)[1]
    return _format_anthropic_messages(messages)[0]


def test_query_chain_gets_a_one_hour_cache_point_when_enabled(mocker: Any) -> None:
    model = LanguageModelId.CLAUDE_V5_5_SONNET
    system = _query_system(mocker, model, f"global.{model.value}", ttl="1h")
    assert system[-1] == {"cachePoint": {"type": "default", "ttl": "1h"}}


def test_query_chain_keeps_the_default_ttl_by_default(mocker: Any) -> None:
    model = LanguageModelId.CLAUDE_V5_5_SONNET
    system = _query_system(mocker, model, f"global.{model.value}", ttl="5m")
    assert system[-1] == _CACHE_POINT


def test_ingestion_chain_never_gets_the_one_hour_ttl(mocker: Any) -> None:
    model = LanguageModelId.CLAUDE_V5_5_SONNET
    system = _query_system(
        mocker,
        model,
        f"global.{model.value}",
        ttl="1h",
        purpose=ModelPurpose.INGESTION,
    )
    assert system[-1] == _CACHE_POINT


def test_model_without_one_hour_ttl_keeps_the_default(mocker: Any) -> None:
    # Claude Opus 4.1 lists only the 5-minute TTL.
    model = LanguageModelId.CLAUDE_V4_1_OPUS
    system = _query_system(mocker, model, f"us.{model.value}", ttl="1h")
    assert system[-1] == _CACHE_POINT


def test_invoke_model_path_sends_no_ttl(mocker: Any) -> None:
    # langchain-aws rewrites an InvokeModel cache_control to ephemeral, so
    # the TTL is not offered there; the request stays the 5-minute one.
    model = LanguageModelId.CLAUDE_V4_1_OPUS
    system = _query_system(mocker, model, model.value, ttl="1h")
    assert system[0]["cache_control"] == {"type": "ephemeral"}
