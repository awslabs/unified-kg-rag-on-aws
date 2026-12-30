# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Unit tests for provider-aware Bedrock request shaping (AWS-free).

Covers the Claude 4.6-5.5 and OpenAI GPT capability records and the provider
routing built on them: GPT goes through Converse with ``reasoning.effort`` and
no Anthropic-only fields, Anthropic adaptive thinking carries ``effort`` in
``output_config``, explicit prompt-cache markers follow
``supports_prompt_caching``, and CountTokens is skipped for models that do not
support it. No boto client is invoked; factories use a stub session.
"""

from __future__ import annotations

from typing import Any

import pytest
from botocore.exceptions import ClientError
from langchain_aws import ChatBedrockConverse
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langchain_core.messages import SystemMessage
from langchain_core.output_parsers import StrOutputParser

from tests.fixtures.fakes.boto import FakeBotoSession
from unified_kg_rag.adapters.aws import bedrock as bedrock_mod
from unified_kg_rag.adapters.aws.bedrock import (
    BedrockCrossRegionModelHelper,
    BedrockLanguageModelFactory,
)
from unified_kg_rag.adapters.aws.bedrock_models import get_language_model_info
from unified_kg_rag.adapters.aws.token_counter import BedrockTokenCounter
from unified_kg_rag.adapters.llm.chain_factory import setup_chain
from unified_kg_rag.domain.models import (
    Config,
    LanguageModelId,
    ModelPurpose,
    ModelRole,
)
from unified_kg_rag.domain.prompts.graph_extraction import GraphRefinementPrompt
from unified_kg_rag.shared import LanguageModelError
from unified_kg_rag.shared.exceptions import own_text

pytestmark = pytest.mark.unit

GPT_MODELS = [m for m in LanguageModelId if m.value.startswith("openai.")]
NEW_CLAUDE_MODELS = [
    LanguageModelId.CLAUDE_V5_6_SONNET,
    LanguageModelId.CLAUDE_V5_6_OPUS,
    LanguageModelId.CLAUDE_V5_5_SONNET,
    LanguageModelId.CLAUDE_V5_5_OPUS,
    LanguageModelId.CLAUDE_V5_5_HAIKU,
    LanguageModelId.CLAUDE_V4_8_OPUS,
    LanguageModelId.CLAUDE_V4_7_OPUS,
    LanguageModelId.CLAUDE_V4_6_OPUS,
    LanguageModelId.CLAUDE_V4_6_SONNET,
]


def _factory(config: Config | None = None) -> BedrockLanguageModelFactory:
    return BedrockLanguageModelFactory(
        config or Config(), boto_session=FakeBotoSession()  # type: ignore[arg-type]
    )


def _info(model_id: LanguageModelId) -> Any:
    info = get_language_model_info(model_id)
    assert info is not None, model_id
    return info


# --- capability table ------------------------------------------------------


def test_gpt_catalog_is_proprietary_only() -> None:
    expected = {
        "openai.gpt-5.4",
        "openai.gpt-5.5",
        "openai.gpt-5.6-luna",
        "openai.gpt-5.6-sol",
        "openai.gpt-5.6-terra",
        "openai.gpt-6-astra",
        "openai.gpt-6-luna",
        "openai.gpt-6-sol",
        "openai.gpt-6.1-sol",
        "openai.gpt-6.1-terra",
        "openai.gpt-6.2-astra",
        "openai.gpt-6.2-sol",
        "openai.gpt-6.3-astra",
    }
    assert {m.value for m in GPT_MODELS} == expected
    assert not any("gpt-oss" in m.value for m in LanguageModelId)


def test_provider_matches_model_id_prefix() -> None:
    for model_id in LanguageModelId:
        info = _info(model_id)
        assert model_id.value.startswith(f"{info.provider}."), model_id


@pytest.mark.parametrize("model_id", GPT_MODELS)
def test_gpt_capabilities(model_id: LanguageModelId) -> None:
    info = _info(model_id)
    assert info.provider == "openai"
    assert info.requires_inference_profile is True
    assert info.supports_prompt_caching is False
    assert info.supports_count_tokens is False
    assert info.supports_sampling_params is False
    assert info.always_reasons is True
    assert info.uses_adaptive_thinking is False
    assert info.context_window_size >= 1000000
    assert info.max_output_tokens >= 128000
    # Live Converse accepts these levels (GPT-6.3 Astra's are OpenAI's list:
    # bedrock_models.py); GPT-5.5 and GPT-5.4 refuse 'max' ("The provided
    # request is not valid").
    if model_id in (LanguageModelId.GPT_V5_5, LanguageModelId.GPT_V5_4):
        assert info.supported_efforts == {"low", "medium", "high", "xhigh"}
    else:
        assert info.supported_efforts == {"low", "medium", "high", "xhigh", "max"}


@pytest.mark.parametrize("model_id", NEW_CLAUDE_MODELS)
def test_new_claude_capabilities(model_id: LanguageModelId) -> None:
    info = _info(model_id)
    assert info.provider == "anthropic"
    assert info.requires_inference_profile is True
    assert info.supports_prompt_caching is True
    assert info.uses_adaptive_thinking is True
    assert info.native_1m_context_window is True
    assert info.context_window_size == 1000000


def test_claude_5_lists_every_effort_level() -> None:
    # Live Converse takes low..max on Sonnet 5 and Opus 5, as on every
    # sibling row; without the list the factory could not refuse a level.
    for model_id in (LanguageModelId.CLAUDE_V5_SONNET, LanguageModelId.CLAUDE_V5_OPUS):
        assert _info(model_id).supported_efforts == {
            "low",
            "medium",
            "high",
            "xhigh",
            "max",
        }


def test_claude_4_6_keeps_opt_in_thinking_and_sampling() -> None:
    for model_id in (
        LanguageModelId.CLAUDE_V4_6_OPUS,
        LanguageModelId.CLAUDE_V4_6_SONNET,
    ):
        info = _info(model_id)
        assert info.adaptive_thinking_only is False
        assert info.always_reasons is False
        assert info.supports_sampling_params is True
        # Bedrock rejects 'xhigh' on Claude 4.6 (both Opus and Sonnet).
        assert info.supported_efforts == {"low", "medium", "high", "max"}
    assert _info(LanguageModelId.CLAUDE_V4_6_SONNET).max_output_tokens == 64000


def test_the_gpt_6_1_terra_and_later_records_follow_their_model_cards() -> None:
    # The output limits are the ones Converse names when a request is over
    # them ("exceeds the model limit of 130000"). OpenAI's page gives GPT-6.3
    # Astra 128,000.
    for model_id, output_tokens in (
        (LanguageModelId.GPT_V6_3_ASTRA, 130000),
        (LanguageModelId.GPT_V6_2_ASTRA, 128000),
        (LanguageModelId.GPT_V6_2_SOL, 128000),
        (LanguageModelId.GPT_V6_1_TERRA, 128000),
    ):
        info = _info(model_id)
        assert info.context_window_size == 1050000, model_id
        assert info.max_output_tokens == output_tokens, model_id


def test_fable_models_are_not_offered() -> None:
    # Fable 5 / 5.1 / 5.2 reject accounts on the default data-retention mode.
    assert not any("fable" in m.value for m in LanguageModelId)


# --- inference-profile resolution ----------------------------------------


class _FakeBedrockClient:
    """The control plane of a region: the profiles it lists and the models it
    serves itself (``None``: the role may not list them)."""

    def __init__(self, profiles: set[str], on_demand: set[str] | None = None) -> None:
        self._profiles = profiles
        self._on_demand = on_demand
        self.model_lists = 0

    def list_inference_profiles(self, **kwargs: Any) -> dict[str, Any]:
        return {
            "inferenceProfileSummaries": [
                {"inferenceProfileId": p} for p in sorted(self._profiles)
            ]
        }

    def list_foundation_models(self, *, byInferenceType: str) -> dict[str, Any]:
        assert byInferenceType == "ON_DEMAND"
        self.model_lists += 1
        if self._on_demand is None:
            raise ClientError(
                {"Error": {"Code": "AccessDeniedException"}}, "ListFoundationModels"
            )
        return {
            "modelSummaries": [
                {"modelId": m, "inferenceTypesSupported": ["ON_DEMAND"]}
                for m in sorted(self._on_demand)
            ]
        }


class _ProfileSession(FakeBotoSession):
    def __init__(self, profiles: set[str], on_demand: set[str] | None = None) -> None:
        super().__init__()
        self._client = _FakeBedrockClient(profiles, on_demand)

    def client(self, service_name: str, **kwargs: Any) -> Any:
        if service_name == "bedrock":
            return self._client
        return super().client(service_name, **kwargs)


@pytest.fixture(autouse=True)
def _clear_profile_cache() -> Any:
    BedrockCrossRegionModelHelper._profiles_by_region.clear()
    yield
    BedrockCrossRegionModelHelper._profiles_by_region.clear()


def test_gpt_ids_build_us_and_global_profiles() -> None:
    candidates = BedrockCrossRegionModelHelper._profile_candidates
    assert candidates(LanguageModelId.GPT_V6_1_SOL, "us-west-2", True) == [
        "global.openai.gpt-6.1-sol",
        "us.openai.gpt-6.1-sol",
    ]


@pytest.mark.parametrize("enable_global", [True, False])
def test_gpt_id_resolves_to_available_profile(enable_global: bool) -> None:
    model_id = LanguageModelId.GPT_V6_SOL
    session = _ProfileSession({f"global.{model_id.value}", f"us.{model_id.value}"})
    resolved = BedrockCrossRegionModelHelper.get_cross_region_model_id(
        session,  # type: ignore[arg-type]
        model_id,
        "us-west-2",
        enable_global_profile=enable_global,
    )
    prefix = "global" if enable_global else "us"
    assert resolved == f"{prefix}.{model_id.value}"


# What Bedrock lists for one model in a region (December 2026): a country's
# profile stands beside `apac.` in the list, never for the same model.
@pytest.mark.parametrize(
    ("region", "listed", "resolved"),
    [
        ("ap-northeast-1", ["global", "jp"], "jp"),
        ("ap-southeast-2", ["global", "au"], "au"),
        ("ap-south-1", ["global", "in"], "in"),
        ("ap-southeast-1", ["apac", "global"], "apac"),
        ("ca-central-1", ["ca", "global", "us"], "ca"),
        ("us-gov-west-1", ["us-gov"], "us-gov"),
        ("eu-west-1", ["eu", "global"], "eu"),
    ],
)
def test_without_the_global_profile_a_region_s_own_resolves(
    region: str, listed: list[str], resolved: str
) -> None:
    # Regression: every ap-* region asked for `apac.` and GovCloud for `us.`,
    # so Tokyo, Sydney and Mumbai found no profile of the default models.
    model_id = LanguageModelId.CLAUDE_V5_5_HAIKU
    session = _ProfileSession({f"{prefix}.{model_id.value}" for prefix in listed})
    config = Config()
    config.aws.bedrock.enable_global_profile = False
    factory = BedrockLanguageModelFactory(
        config, boto_session=session, region_name=region  # type: ignore[arg-type]
    )
    assert factory.resolved_model_id(model_id) == f"{resolved}.{model_id.value}"


@pytest.mark.parametrize(
    ("listed", "remedy"),
    [
        # Another geography's takes the requests abroad: named, not chosen.
        (["us", "global"], "lists global.{0}, us.{0} there: configure the one to use"),
        ([], "lists none for it there: choose another region"),
        (None, "could not be listed: grant bedrock:ListInferenceProfiles"),
    ],
    ids=["another-geography", "none", "not-listed"],
)
def test_an_unresolved_profile_names_what_the_region_lists(
    listed: list[str] | None, remedy: str
) -> None:
    model_id = LanguageModelId.CLAUDE_V5_6_SONNET.value
    session = _ProfileSession({f"{prefix}.{model_id}" for prefix in listed or []})
    if listed is None:
        session._client = None  # type: ignore[assignment]
    config = Config()
    config.aws.bedrock.enable_global_profile = False
    factory = BedrockLanguageModelFactory(
        config, boto_session=session, region_name="ca-central-1"  # type: ignore[arg-type]
    )
    with pytest.raises(LanguageModelError) as raised:
        factory.get_model(model_id)
    assert remedy.format(model_id) in (own_text(raised.value) or "")


_OPUS_5 = LanguageModelId.CLAUDE_V5_OPUS.value
_SONNET_5_5 = LanguageModelId.CLAUDE_V5_5_SONNET.value


def _near_factory(
    region: str, session: _ProfileSession, *, enable_global: bool = False
) -> BedrockLanguageModelFactory:
    config = Config()
    config.aws.bedrock.enable_global_profile = enable_global
    return BedrockLanguageModelFactory(
        config, boto_session=session, region_name=region  # type: ignore[arg-type]
    )


@pytest.mark.parametrize(
    ("region", "listed", "resolved"),
    [
        # Seoul lists the global profile alone.
        ("ap-northeast-2", ["global"], ""),
        # London's requests would leave the country by the profile of Europe.
        ("eu-west-2", ["eu", "global"], ""),
        # A country's profile keeps them there, over more than one region.
        ("ap-northeast-1", ["jp", "global"], "jp."),
    ],
)
def test_a_model_the_region_serves_is_invoked_there(
    region: str, listed: list[str], resolved: str
) -> None:
    session = _ProfileSession({f"{p}.{_OPUS_5}" for p in listed}, {_OPUS_5})
    factory = _near_factory(region, session)
    model = factory.get_model(_OPUS_5)
    assert model.model_id == f"{resolved}{_OPUS_5}"
    # The request shape is the one its profiles take.
    assert isinstance(model, ChatBedrockConverse)
    # The model list is read once, and not where a nearer profile is listed.
    factory.get_model(_OPUS_5)
    assert factory.resolved_model_id(_OPUS_5) == model.model_id
    assert session._client.model_lists == (0 if resolved else 1)
    # With the global profile on, nothing asks for it.
    global_on = _near_factory(region, session, enable_global=True)
    assert global_on.get_model(_OPUS_5).model_id == f"global.{_OPUS_5}"


def test_the_id_of_a_model_the_region_serves_is_kept(mocker) -> None:
    session = _ProfileSession({f"eu.{_OPUS_5}"}, {_OPUS_5})
    factory = _near_factory("eu-west-2", session)
    resolve = mocker.spy(factory, "_cross_region_model_id")
    assert [factory.resolved_model_id(_OPUS_5) for _ in range(3)] == [_OPUS_5] * 3
    assert resolve.call_count == 1


def test_without_the_grant_the_profile_of_the_geography_is_used(caplog) -> None:
    session = _ProfileSession({f"eu.{_OPUS_5}"}, None)
    factory = _near_factory("eu-west-2", session)
    for _ in range(3):
        assert factory.get_model(_OPUS_5).model_id == f"eu.{_OPUS_5}"
    # Refused once, it is not asked again.
    assert session._client.model_lists == 1
    assert "bedrock:ListFoundationModels" in caplog.text


@pytest.mark.parametrize(
    ("on_demand", "named"),
    [
        (
            {_OPUS_5, "anthropic.claude-uncurated-v1:0", "amazon.nova-pro-v1:0"},
            f"The region itself serves {_OPUS_5}.",
        ),
        (None, "grant bedrock:ListFoundationModels."),
    ],
    ids=["another-model", "not-listed"],
)
def test_the_error_names_what_the_region_serves(
    on_demand: set[str] | None, named: str
) -> None:
    session = _ProfileSession({f"global.{_SONNET_5_5}"}, on_demand)
    with pytest.raises(LanguageModelError) as raised:
        _near_factory("ap-northeast-2", session).get_model(_SONNET_5_5)
    message = own_text(raised.value) or ""
    assert f"lists global.{_SONNET_5_5} there" in message
    assert message.endswith(named)


def test_gpt_get_model_uses_converse(mocker) -> None:
    factory = _factory()
    mocker.patch.object(
        bedrock_mod.BedrockCrossRegionModelHelper,
        "get_cross_region_model_id",
        return_value="global.openai.gpt-6-sol",
    )
    captured: dict[str, Any] = {}

    class _FakeConverse:
        def __new__(cls, **kwargs: Any) -> Any:
            captured.update(kwargs)
            return "converse"

    class _FakeInvoke:
        def __new__(cls, **kwargs: Any) -> Any:
            raise AssertionError("GPT must not use the InvokeModel client")

    mocker.patch.object(bedrock_mod, "ChatBedrockConverse", _FakeConverse)
    mocker.patch.object(bedrock_mod, "ChatBedrock", _FakeInvoke)
    assert factory.get_model(LanguageModelId.GPT_V6_SOL) == "converse"
    assert captured["model_id"] == "global.openai.gpt-6-sol"


def test_gpt_get_model_fails_fast_without_profile(mocker) -> None:
    factory = _factory()
    mocker.patch.object(
        bedrock_mod.BedrockCrossRegionModelHelper,
        "get_cross_region_model_id",
        return_value=LanguageModelId.GPT_V6_SOL.value,
    )
    with pytest.raises(LanguageModelError, match="cross-region inference profile"):
        factory.get_model(LanguageModelId.GPT_V6_SOL)


# --- request shaping --------------------------------------------------------


_ANTHROPIC_ONLY_FIELDS = ("thinking", "output_config", "anthropic_beta")


@pytest.mark.parametrize("model_id", GPT_MODELS)
def test_gpt_request_has_reasoning_effort_object_and_no_anthropic_fields(
    model_id: LanguageModelId,
) -> None:
    config = Config()
    config.aws.bedrock.enable_1m_context = True
    config.aws.bedrock.default_effort = "medium"
    factory = _factory(config)
    cfg = factory._build_model_config(_info(model_id), f"us.{model_id.value}", True)
    fields = cfg["additional_model_request_fields"]
    assert fields == {"reasoning": {"effort": "medium"}}
    for key in _ANTHROPIC_ONLY_FIELDS:
        assert key not in fields
    assert "stop_sequences" not in cfg
    assert "temperature" not in cfg
    assert "top_k" not in cfg


def test_gpt_reasoning_effort_per_call_override() -> None:
    factory = _factory()
    info = _info(LanguageModelId.GPT_V6_LUNA)
    assert factory._build_thinking_config(info, effort="low") == {
        "reasoning": {"effort": "low"}
    }


def test_claude_request_sends_no_stop_sequence() -> None:
    # Converse and the InvokeModel Messages body are turn-structured: the
    # legacy "\n\nHuman:" text-completion marker only cut off answers whose
    # text contains it (chat transcripts, quoted dialogue).
    factory = _factory()
    info = _info(LanguageModelId.CLAUDE_V5_5_SONNET)
    converse = factory._build_model_config(info, "us.anthropic.claude-sonnet-5-5", True)
    assert "stop_sequences" not in converse
    model = LanguageModelId.CLAUDE_V4_1_OPUS
    invoke = factory._build_model_config(_info(model), model.value, False)
    assert "stop_sequences" not in invoke
    assert "stop_sequences" not in invoke["model_kwargs"]


def test_claude_5_5_and_5_6_get_adaptive_thinking_by_default() -> None:
    # Neither can turn thinking off. 5.6 thinks at medium when a request names
    # no effort (Sonnet 5.5: high), so the tier's effort has to be in it.
    factory = _factory()
    for model_id in (
        LanguageModelId.CLAUDE_V5_6_SONNET,
        LanguageModelId.CLAUDE_V5_6_OPUS,
        LanguageModelId.CLAUDE_V5_5_SONNET,
        LanguageModelId.CLAUDE_V5_5_OPUS,
    ):
        cfg = factory._build_model_config(_info(model_id), f"us.{model_id.value}", True)
        fields = cfg["additional_model_request_fields"]
        assert fields["thinking"] == {"type": "adaptive"}
        assert fields["output_config"] == {"effort": "high"}
        assert "reasoning" not in fields
        assert "anthropic_beta" not in fields
        assert "temperature" not in cfg


def test_claude_4_6_thinking_is_opt_in_and_adaptive() -> None:
    factory = _factory()
    info = _info(LanguageModelId.CLAUDE_V4_6_SONNET)
    off = factory._build_model_config(info, "us.anthropic.claude-sonnet-4-6", True)
    assert "additional_model_request_fields" not in off
    assert off["temperature"] == factory.DEFAULT_TEMPERATURE

    on = factory._build_model_config(
        info, "us.anthropic.claude-sonnet-4-6", True, enable_thinking=True
    )
    fields = on["additional_model_request_fields"]
    assert fields["thinking"] == {"type": "adaptive"}
    assert "budget_tokens" not in fields["thinking"]
    assert fields["output_config"] == {"effort": "high"}
    assert on["temperature"] == 1.0


def test_undocumented_effort_level_fails_fast() -> None:
    factory = _factory()
    for model_id in (
        LanguageModelId.CLAUDE_V4_6_SONNET,
        LanguageModelId.CLAUDE_V4_6_OPUS,
    ):
        with pytest.raises(LanguageModelError, match="not supported by this model"):
            factory._build_thinking_config(_info(model_id), effort="xhigh")
    # GPT-5.5 refuses 'max' on Converse; GPT-5.6 takes it.
    with pytest.raises(LanguageModelError, match="not supported by this") as raised:
        factory._build_thinking_config(_info(LanguageModelId.GPT_V5_5), effort="max")
    # An operator reads which effort and the ones it takes.
    assert own_text(raised.value) == str(raised.value)
    out = factory._build_thinking_config(
        _info(LanguageModelId.GPT_V5_6_SOL), effort="max"
    )
    assert out == {"reasoning": {"effort": "max"}}


@pytest.mark.parametrize("purpose", list(ModelPurpose))
def test_no_model_call_gets_the_guardrail_attached(purpose: ModelPurpose) -> None:
    # The removed apply_to: all attached the guardrail to ingestion and
    # evaluation calls; the guardrail now screens the query and answer only.
    config = Config.model_validate(
        {"aws": {"bedrock": {"guardrail": {"identifier": "gid-1", "apply_to": "all"}}}}
    )
    factory = _factory(config)
    for cross_region in (True, False):
        cfg = factory._build_model_config(
            _info(LanguageModelId.GPT_V6_SOL),
            "us.openai.gpt-6-sol",
            cross_region,
            model_purpose=purpose,
        )
        assert "guardrail_config" not in cfg and "guardrails" not in cfg


# --- prompt caching -------------------------------------------------------


class _StubFactory:
    def get_model(self, model_id: LanguageModelId, **kwargs: Any) -> Any:
        return FakeListChatModel(responses=["ok"])

    def get_model_info(self, model_id: LanguageModelId) -> Any:
        return get_language_model_info(model_id)

    # The Bedrock factory's marker choice (Converse or InvokeModel).
    prompt_cache_marker = staticmethod(BedrockLanguageModelFactory.prompt_cache_marker)


def _system_message(model_id: LanguageModelId) -> Any:
    chain = setup_chain(
        _StubFactory(),  # type: ignore[arg-type]
        model_id,
        GraphRefinementPrompt,
        StrOutputParser(),
    )
    prompt = chain.first  # type: ignore[attr-defined]
    values = dict.fromkeys(prompt.input_variables, "x")
    return prompt.format_messages(**values)[0]


def _has_cache_marker(message: SystemMessage) -> bool:
    content = message.content
    return isinstance(content, list) and any(
        isinstance(block, dict) and block.get("cache_control") == {"type": "ephemeral"}
        for block in content
    )


def test_prompt_cache_marker_only_for_caching_models() -> None:
    for model_id in (
        LanguageModelId.CLAUDE_V5_6_SONNET,
        LanguageModelId.CLAUDE_V5_6_OPUS,
        LanguageModelId.CLAUDE_V5_5_SONNET,
    ):
        cached = _system_message(model_id)
        assert isinstance(cached, SystemMessage), model_id
        assert _has_cache_marker(cached), model_id

    for model_id in GPT_MODELS:
        plain = _system_message(model_id)
        assert isinstance(plain, SystemMessage), model_id
        assert not _has_cache_marker(plain), model_id


# --- token counting -------------------------------------------------------


class _ExplodingClient:
    def count_tokens(self, **kwargs: Any) -> Any:
        raise AssertionError("CountTokens must not be called")


def test_token_counter_skips_api_when_unsupported() -> None:
    counter = BedrockTokenCounter(
        model_id=LanguageModelId.GPT_V6_SOL.value,
        client=_ExplodingClient(),
        api_supported=False,
    )
    assert counter.count_tokens("one two three four") >= 4
    truncated, count = counter.truncate_to_token_limit("word " * 200, 50)
    assert count <= 50 and len(truncated) < len("word " * 200)


def test_token_counter_truncation_never_exceeds_the_limit() -> None:
    """The ratio search returned text over the limit for 16 of 300
    mixed-script texts, by up to 202 tokens; the cut is the
    longest prefix that fits."""
    import random

    counter = BedrockTokenCounter(
        model_id=LanguageModelId.GPT_V6_SOL.value,
        client=_ExplodingClient(),
        api_supported=False,
    )
    rng = random.Random(1)
    pieces = ["a b c d ", "中文字", "한국어 ", "x" * 50 + " ", "กข"]
    for _ in range(300):
        text = "".join(
            rng.choice(pieces) * rng.randint(1, 1000) for _ in range(rng.randint(1, 6))
        )
        limit = rng.randint(5, max(6, counter.count_tokens(text) - 1))
        truncated, count = counter.truncate_to_token_limit(text, limit)
        assert count == counter.count_tokens(truncated) <= limit
        assert text.startswith(truncated)
        if len(truncated) < len(text):
            assert counter.count_tokens(text[: len(truncated) + 1]) > limit


def test_token_manager_disables_count_tokens_for_gpt(mocker) -> None:
    from unified_kg_rag.adapters.aws import bedrock as bedrock_module
    from unified_kg_rag.adapters.retrieval import token_manager as tm_module

    counter_cls = mocker.patch.object(bedrock_module, "BedrockTokenCounter")
    config = Config()
    config.models.roles.answer_generation = LanguageModelId.GPT_V6_1_SOL
    tm_module.TokenManager(config)
    assert counter_cls.call_args.kwargs["api_supported"] is False
    # No CountTokens client is built for a model that cannot use it.
    assert counter_cls.call_args.kwargs["client"] is None


# --- defaults ---------------------------------------------------------------


def test_defaults_use_sonnet_5_5_and_keep_haiku() -> None:
    config = Config()
    values = {config.model_id(role) for role in ModelRole}
    assert values == {
        LanguageModelId.CLAUDE_V5_5_SONNET,
        LanguageModelId.CLAUDE_V5_5_HAIKU,
        LanguageModelId.CLAUDE_V5_5_OPUS,
    }
    for role in (ModelRole.ANSWER_GENERATION, ModelRole.FIXING):
        assert config.model_id(role) == LanguageModelId.CLAUDE_V5_5_SONNET, role
    # The judge is not the answer model: a judge favours its own answers.
    assert config.model_id(ModelRole.EVALUATION) == LanguageModelId.CLAUDE_V5_5_OPUS
