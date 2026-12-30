# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Unit tests for Bedrock capability resolution (AWS-free).

Covers the model-info lookup tables, dimension validation, max-token clamping,
thinking/perf-optimization predicates, guardrail-config assembly, cross-region
model-id construction, and the assumed-role session helper. No boto client is
ever invoked against AWS: factories are built with a fake boto session whose
``client()`` returns a stub, and the assumed-role helper is exercised with the
no-op (``assumed_role_arn=None``) and patched-``assume_role`` paths.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest
from botocore.exceptions import ClientError, NoCredentialsError

from tests.fixtures.fakes.boto import FakeBotoSession
from unified_kg_rag.adapters.aws import bedrock as bedrock_mod
from unified_kg_rag.adapters.aws import bedrock_models as bedrock_models_mod
from unified_kg_rag.adapters.aws.bedrock import (
    BedrockCrossRegionModelHelper,
    BedrockEmbeddingModelFactory,
    BedrockLanguageModelFactory,
    BedrockRerankModelFactory,
    get_assumed_role_boto_session,
)
from unified_kg_rag.domain.models import (
    Config,
    EmbeddingModelId,
    LanguageModelId,
    ModelPurpose,
    ModelRole,
    RerankModelId,
)
from unified_kg_rag.ports.model_factory import LanguageModelInfo
from unified_kg_rag.shared import (
    EmbeddingModelError,
    LanguageModelError,
    ModelConfigurationError,
)
from unified_kg_rag.shared.exceptions import own_text

pytestmark = pytest.mark.unit


# --- fake boto session ----------------------------------------------------


def _lang_factory(config: Config | None = None) -> BedrockLanguageModelFactory:
    cfg = config or Config()
    return BedrockLanguageModelFactory(cfg, boto_session=FakeBotoSession())


def _embed_factory(config: Config | None = None) -> BedrockEmbeddingModelFactory:
    cfg = config or Config()
    return BedrockEmbeddingModelFactory(cfg, boto_session=FakeBotoSession())


# --- get_model_info / model-info tables ----------------------------------


def test_language_get_model_info_known_model() -> None:
    factory = _lang_factory()
    info = factory.get_model_info(LanguageModelId.CLAUDE_V4_5_SONNET)
    assert info is not None
    assert info.context_window_size == 200000
    assert info.supports_thinking is True
    assert info.supports_1m_context_window is True
    assert info.supports_prompt_caching is True


def test_language_haiku_4_5_no_thinking() -> None:
    factory = _lang_factory()
    info = factory.get_model_info(LanguageModelId.CLAUDE_V4_5_HAIKU)
    assert info is not None
    assert info.supports_thinking is False
    assert info.supports_prompt_caching is True
    assert info.max_output_tokens == 64000


@pytest.mark.parametrize(
    ("model_id", "family_default"),
    [
        ("anthropic.claude-3-haiku-20240307-v1:0", "_CLAUDE_LEGACY_DEFAULT"),
        ("anthropic.claude-3-sonnet-20240229-v1:0", "_CLAUDE_LEGACY_DEFAULT"),
        ("anthropic.claude-3-opus-20240229-v1:0", "_CLAUDE_LEGACY_DEFAULT"),
        ("anthropic.claude-3-5-haiku-20241022-v1:0", "_CLAUDE_LEGACY_DEFAULT"),
        ("anthropic.claude-3-5-sonnet-20240620-v1:0", "_CLAUDE_LEGACY_DEFAULT"),
        ("anthropic.claude-3-5-sonnet-20241022-v2:0", "_CLAUDE_LEGACY_DEFAULT"),
        (
            "anthropic.claude-3-7-sonnet-20250219-v1:0",
            "_CLAUDE_BUDGET_THINKING_DEFAULT",
        ),
        ("anthropic.claude-sonnet-4-20250514-v1:0", "_CLAUDE_BUDGET_THINKING_DEFAULT"),
        ("anthropic.claude-opus-4-20250514-v1:0", "_CLAUDE_BUDGET_THINKING_DEFAULT"),
    ],
)
def test_a_retired_model_id_gets_its_family_default(
    model_id: str, family_default: str
) -> None:
    # Bedrock no longer serves these (ResourceNotFoundException from
    # GetFoundationModel in six regions), so the catalog holds no row and no
    # LanguageModelId member for them; a config naming one still resolves.
    assert model_id not in {m.value for m in LanguageModelId}
    info = _lang_factory().get_model_info(model_id)
    assert info is getattr(bedrock_models_mod, family_default)


def test_embedding_get_model_info_dimensions() -> None:
    factory = _embed_factory()
    titan_v1 = factory.get_model_info(EmbeddingModelId.TITAN_EMBED_V1)
    titan_v2 = factory.get_model_info(EmbeddingModelId.TITAN_EMBED_V2)
    assert titan_v1 is not None and titan_v1.dimensions == 1536
    assert titan_v2 is not None and titan_v2.dimensions == [256, 512, 1024]


def test_every_language_model_enum_has_info() -> None:
    # Regression: CLAUDE_V3_SONNET / CLAUDE_V3_OPUS were selectable enum members
    # with no _LANGUAGE_MODEL_INFO entry, so get_model_info returned None and
    # get_model raised. Every advertised model id must resolve to capabilities.
    factory = _lang_factory()
    for model_id in LanguageModelId:
        assert factory.get_model_info(model_id) is not None, model_id


def test_get_model_info_resolves_for_every_known_embedding_model() -> None:
    factory = _embed_factory()
    for model_id in EmbeddingModelId:
        assert factory.get_model_info(model_id) is not None


# --- embedding dimension resolution --------------------------------------


def test_embedding_get_model_unsupported_dimension_raises(mocker) -> None:
    factory = _embed_factory()
    # Patch token counter + wrapper so we only exercise dimension validation.
    mocker.patch.object(bedrock_mod, "BedrockTokenCounter", return_value=object())
    with pytest.raises(EmbeddingModelError, match="Dimension 999 is not supported"):
        factory.get_model(EmbeddingModelId.TITAN_EMBED_V2, dimensions=999)


def test_embedding_get_model_single_value_dimension_mismatch_raises(mocker) -> None:
    factory = _embed_factory()
    mocker.patch.object(bedrock_mod, "BedrockTokenCounter", return_value=object())
    # Titan V1 supports a single int (1536); requesting 256 must fail.
    with pytest.raises(EmbeddingModelError, match="not supported"):
        factory.get_model(EmbeddingModelId.TITAN_EMBED_V1, dimensions=256)


# --- _validate_max_tokens -------------------------------------------------


def test_validate_max_tokens_clamps_to_model_max() -> None:
    info = LanguageModelInfo(context_window_size=200000, max_output_tokens=8192)
    assert BedrockLanguageModelFactory._validate_max_tokens(100000, info) == 8192


def test_validate_max_tokens_keeps_in_range_value() -> None:
    info = LanguageModelInfo(context_window_size=200000, max_output_tokens=8192)
    assert BedrockLanguageModelFactory._validate_max_tokens(2000, info) == 2000


# --- thinking / performance predicates ------------------------------------


def test_should_enable_thinking() -> None:
    thinks = LanguageModelInfo(
        context_window_size=1, max_output_tokens=1, supports_thinking=True
    )
    no_think = LanguageModelInfo(context_window_size=1, max_output_tokens=1)
    assert BedrockLanguageModelFactory._should_enable_thinking(True, thinks) is True
    assert BedrockLanguageModelFactory._should_enable_thinking(False, thinks) is False
    assert BedrockLanguageModelFactory._should_enable_thinking(True, no_think) is False


def test_should_enable_thinking_for_adaptive_only_model() -> None:
    # Adaptive-thinking models think by default (Sonnet 5 / Fable 5 reject
    # {'type': 'disabled'} outright), and the adaptive block is what carries
    # the effort level — so it must be emitted even without an opt-in.
    adaptive = LanguageModelInfo(
        context_window_size=1,
        max_output_tokens=1,
        supports_thinking=True,
        adaptive_thinking_only=True,
    )
    assert BedrockLanguageModelFactory._should_enable_thinking(False, adaptive) is True


# --- Claude 5 request shaping ---------------------------------------------


def test_claude_v5_models_declare_adaptive_only_and_no_sampling() -> None:
    factory = _lang_factory()
    for model_id in (
        LanguageModelId.CLAUDE_V5_6_SONNET,
        LanguageModelId.CLAUDE_V5_6_OPUS,
        LanguageModelId.CLAUDE_V5_SONNET,
        LanguageModelId.CLAUDE_V5_OPUS,
    ):
        info = factory.get_model_info(model_id)
        assert info is not None, model_id
        assert info.adaptive_thinking_only is True, model_id
        assert info.supports_sampling_params is False, model_id
        assert info.native_1m_context_window is True, model_id
        assert info.context_window_size == 1000000, model_id
        assert info.max_output_tokens == 128000, model_id


def test_claude_5_6_records_follow_its_model_cards() -> None:
    # The other fields of the 5.6 cards: every effort level, a 512-token cache
    # minimum (the family default assumes 1,024), no CountTokens and no
    # on-demand throughput.
    for model_id in (
        LanguageModelId.CLAUDE_V5_6_SONNET,
        LanguageModelId.CLAUDE_V5_6_OPUS,
    ):
        info = _lang_factory().get_model_info(model_id)
        assert info is not None, model_id
        assert info.supported_efforts == {"low", "medium", "high", "xhigh", "max"}
        assert info.min_cache_tokens == 512, model_id
        assert info.supports_count_tokens is False, model_id
        assert info.requires_inference_profile is True, model_id


def test_thinking_config_adaptive_puts_effort_outside_thinking() -> None:
    # Nesting 'effort' inside 'thinking' is a ValidationException on Bedrock;
    # it belongs in a sibling 'output_config' object.
    factory = _lang_factory()
    info = factory.get_model_info(LanguageModelId.CLAUDE_V5_SONNET)
    assert info is not None
    out = factory._build_thinking_config(info)
    assert out["thinking"] == {"type": "adaptive"}
    assert out["output_config"] == {"effort": "high"}
    assert "budget_tokens" not in out["thinking"]
    assert "effort" not in out["thinking"]


def test_thinking_config_legacy_model_keeps_budget_tokens() -> None:
    factory = _lang_factory()
    info = factory.get_model_info(LanguageModelId.CLAUDE_V4_5_SONNET)
    assert info is not None
    out = factory._build_thinking_config(info, thinking_budget_tokens=4096)
    assert out == {"thinking": {"type": "enabled", "budget_tokens": 4096}}
    assert "output_config" not in out


def test_thinking_config_effort_from_config_and_override() -> None:
    config = Config()
    config.aws.bedrock.default_effort = "low"
    factory = _lang_factory(config)
    info = factory.get_model_info(LanguageModelId.CLAUDE_V5_OPUS)
    assert info is not None
    assert factory._build_thinking_config(info)["output_config"] == {"effort": "low"}
    # A per-call override wins over the config default.
    assert factory._build_thinking_config(info, effort="max")["output_config"] == {
        "effort": "max"
    }


def test_thinking_config_rejects_invalid_effort() -> None:
    factory = _lang_factory()
    info = factory.get_model_info(LanguageModelId.CLAUDE_V5_SONNET)
    assert info is not None
    with pytest.raises(LanguageModelError, match="Invalid effort level") as raised:
        factory._build_thinking_config(info, effort="ludicrous")
    # Shown to the operator in full, as every error of a model's settings.
    assert own_text(raised.value) == str(raised.value)


def test_base_config_omits_top_k_for_claude_v5() -> None:
    factory = _lang_factory()
    v5 = factory.get_model_info(LanguageModelId.CLAUDE_V5_SONNET)
    legacy = factory.get_model_info(LanguageModelId.CLAUDE_V4_5_SONNET)
    assert v5 is not None and legacy is not None
    v5_cfg = factory._build_base_config("m", False, v5)
    assert "top_k" not in v5_cfg["model_kwargs"]
    legacy_cfg = factory._build_base_config("m", False, legacy)
    assert legacy_cfg["model_kwargs"]["top_k"] == factory.DEFAULT_TOP_K


def test_model_config_omits_temperature_for_claude_v5() -> None:
    factory = _lang_factory()
    info = factory.get_model_info(LanguageModelId.CLAUDE_V5_SONNET)
    assert info is not None
    cfg = factory._build_model_config(info, "apac.anthropic.claude-sonnet-5", True)
    assert "temperature" not in cfg
    assert "top_k" not in cfg
    # Adaptive thinking is emitted even without enable_thinking (always-on).
    fields = cfg["additional_model_request_fields"]
    assert fields["thinking"] == {"type": "adaptive"}
    assert fields["output_config"] == {"effort": "high"}


def _config_with_1m(enabled: bool) -> Config:
    config = Config()
    config.aws.bedrock.enable_1m_context = enabled
    return config


def test_model_config_skips_1m_beta_header_for_claude_v5() -> None:
    # 1M is the default window on Claude 5; the beta opt-in header older
    # models need must not be sent even when the opt-in is on.
    factory = _lang_factory(_config_with_1m(True))
    info = factory.get_model_info(LanguageModelId.CLAUDE_V5_SONNET)
    assert info is not None
    cfg = factory._build_model_config(info, "apac.anthropic.claude-sonnet-5", True)
    assert "anthropic_beta" not in cfg.get("additional_model_request_fields", {})


def test_model_config_1m_beta_header_follows_config_flag() -> None:
    # The 1M opt-in is a config flag: previously it was a kwarg no caller ever
    # passed, so the header could never be sent at all.
    legacy_id = "apac.anthropic.claude-sonnet-4-5-20250929-v1:0"
    on = _lang_factory(_config_with_1m(True))
    info = on.get_model_info(LanguageModelId.CLAUDE_V4_5_SONNET)
    assert info is not None
    cfg = on._build_model_config(info, legacy_id, True)
    assert cfg["additional_model_request_fields"]["anthropic_beta"] == [
        "context-1m-2025-08-07"
    ]

    off = _lang_factory(_config_with_1m(False))
    cfg_off = off._build_model_config(info, legacy_id, True)
    assert "anthropic_beta" not in cfg_off.get("additional_model_request_fields", {})


def test_effective_context_window_tracks_1m_opt_in() -> None:
    factory = _lang_factory()
    beta = factory.get_model_info(LanguageModelId.CLAUDE_V4_5_SONNET)
    native = factory.get_model_info(LanguageModelId.CLAUDE_V5_SONNET)
    plain = factory.get_model_info(LanguageModelId.CLAUDE_V4_5_HAIKU)
    assert beta is not None and native is not None and plain is not None
    # Beta-gated: baseline until the opt-in is on.
    assert beta.effective_context_window(False) == 200000
    assert beta.effective_context_window(True) == 1000000
    # Native 1M is already the declared window.
    assert native.effective_context_window(False) == 1000000
    # No 1M support: the flag must not inflate the window.
    assert plain.effective_context_window(True) == 200000


def test_model_config_keeps_temperature_for_legacy_model() -> None:
    factory = _lang_factory()
    info = factory.get_model_info(LanguageModelId.CLAUDE_V4_5_SONNET)
    assert info is not None
    cfg = factory._build_model_config(
        info, "apac.anthropic.claude-sonnet-4-5-20250929-v1:0", True
    )
    assert cfg["temperature"] == factory.DEFAULT_TEMPERATURE


def test_profile_candidates_handle_suffixless_v5_id() -> None:
    # Claude 5 ids carry no date/revision suffix; prefixing must still work.
    out = BedrockCrossRegionModelHelper._profile_candidates(
        LanguageModelId.CLAUDE_V5_SONNET, "ap-northeast-2", False
    )
    assert out == ["anthropic.claude-sonnet-5", "apac.anthropic.claude-sonnet-5"]


def test_get_model_raises_when_profile_only_model_has_no_profile(mocker) -> None:
    # Claude 5 is INFERENCE_PROFILE-only: the bare id is not invocable. When
    # resolution falls back to it, fail with the remedy rather than letting an
    # opaque Bedrock error surface on the first call.
    factory = _lang_factory()
    mocker.patch.object(
        bedrock_mod.BedrockCrossRegionModelHelper,
        "get_cross_region_model_id",
        return_value=LanguageModelId.CLAUDE_V5_SONNET.value,
    )
    with pytest.raises(LanguageModelError, match="inference profile") as raised:
        factory.get_model(LanguageModelId.CLAUDE_V5_SONNET)
    # An operator reads the remedy: a failure's text is masked otherwise.
    assert own_text(raised.value) == str(raised.value)


def test_get_model_allows_on_demand_model_without_profile(mocker) -> None:
    # Legacy ON_DEMAND models must still work when no profile resolves.
    factory = _lang_factory()
    mocker.patch.object(
        bedrock_mod.BedrockCrossRegionModelHelper,
        "get_cross_region_model_id",
        return_value=LanguageModelId.CLAUDE_V4_1_OPUS.value,
    )
    sentinel = object()

    class _FakeChatBedrock:  # needs __name__ for the debug log
        def __new__(cls, **kwargs: Any) -> Any:
            return sentinel

    mocker.patch.object(bedrock_mod, "ChatBedrock", _FakeChatBedrock)
    assert factory.get_model(LanguageModelId.CLAUDE_V4_1_OPUS) is sentinel


class _Resolutions:
    """``get_cross_region_model_id``: ``answers`` in turn (the last one
    repeats), counting its calls."""

    def __init__(self, *answers: str) -> None:
        self.answers = list(answers)
        self.calls = 0

    def __call__(self, *_: Any, **__: Any) -> str:
        self.calls += 1
        return self.answers.pop(0) if len(self.answers) > 1 else self.answers[0]


def _resolving(monkeypatch: pytest.MonkeyPatch, *answers: str) -> _Resolutions:
    resolutions = _Resolutions(*answers)
    monkeypatch.setattr(
        BedrockCrossRegionModelHelper,
        "get_cross_region_model_id",
        staticmethod(resolutions),
    )
    return resolutions


_ON_DEMAND = LanguageModelId.CLAUDE_V4_1_OPUS.value


@pytest.mark.parametrize(
    "resolved", [f"global.{_ON_DEMAND}", _ON_DEMAND], ids=["profile", "bare-id"]
)
def test_the_id_a_model_was_built_with_is_not_resolved_again(
    monkeypatch: pytest.MonkeyPatch, recorded_chat: list, resolved: str
) -> None:
    # Regression: each query extraction cache hit resolved its model's id
    # again (usage_model_id); with aws.bedrock.assumed_role_arn that was an
    # sts:GetCallerIdentity call on the event loop. A bare id is kept too
    # (no profile for an on-demand model, or ListInferenceProfiles denied).
    resolutions = _resolving(monkeypatch, resolved)
    factory = _lang_factory()
    factory.get_model(_ON_DEMAND)
    assert [factory.resolved_model_id(_ON_DEMAND) for _ in range(3)] == [resolved] * 3
    assert resolutions.calls == 1
    # Another model id is resolved on its own.
    factory.resolved_model_id(LanguageModelId.CLAUDE_V4_5_SONNET)
    assert resolutions.calls == 2


def test_a_resolved_profile_is_kept_by_its_factory(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # A run-eval arm reads the extractions of the arm it shares them with:
    # its own factory built no model for the hit's model id. The profile is
    # one of the region's list, as a resolved one is.
    profile = f"global.{_ON_DEMAND}"
    resolutions = _resolving(monkeypatch, profile)
    factory = _lang_factory()
    assert [factory.resolved_model_id(_ON_DEMAND) for _ in range(3)] == [profile] * 3
    assert resolutions.calls == 1
    # A factory of another configuration (region, profile settings) resolves
    # its own.
    other = _lang_factory(Config(aws={"bedrock": {"region_name": "us-west-2"}}))
    assert other.resolved_model_id(_ON_DEMAND) == profile
    assert resolutions.calls == 2


def test_an_id_the_profile_list_has_no_profile_for_is_kept(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # As in the test above, the arm's factory built no model for the hit's
    # id: an id with no profile in the region's list (read once per
    # process) was resolved again on each hit.
    model_id = "vendor.model-without-a-profile-v1:0"
    resolutions = _resolving(monkeypatch, model_id)
    factory = _lang_factory()
    assert [factory.resolved_model_id(model_id) for _ in range(3)] == [model_id] * 3
    assert resolutions.calls == 1
    # With the region's list unread (its read failed), the id is resolved
    # again.
    monkeypatch.setattr(BedrockCrossRegionModelHelper, "_profiles_by_region", {})
    other = _lang_factory()
    other.resolved_model_id(model_id)
    other.resolved_model_id(model_id)
    assert resolutions.calls == 3


def test_a_failed_resolution_is_not_kept(
    monkeypatch: pytest.MonkeyPatch, recorded_chat: list
) -> None:
    # A failed resolution returns the bare id, which a later one can turn
    # into a profile: it is resolved again, and each model built resolves
    # afresh.
    resolutions = _resolving(monkeypatch, _ON_DEMAND, _ON_DEMAND, f"us.{_ON_DEMAND}")
    factory = _lang_factory()
    assert factory.resolved_model_id(_ON_DEMAND) == _ON_DEMAND
    factory.get_model(_ON_DEMAND)
    factory.get_model(_ON_DEMAND)
    assert resolutions.calls == 3
    assert recorded_chat[-1][1]["model_id"] == f"us.{_ON_DEMAND}"
    assert factory.resolved_model_id(_ON_DEMAND) == f"us.{_ON_DEMAND}"


@pytest.mark.parametrize(
    "model_id",
    [
        LanguageModelId.CLAUDE_V5_6_SONNET,
        LanguageModelId.CLAUDE_V5_6_OPUS,
        LanguageModelId.CLAUDE_V5_5_HAIKU,
        LanguageModelId.CLAUDE_V5_5_SONNET,
        LanguageModelId.CLAUDE_V4_5_HAIKU,
        LanguageModelId.GPT_V6_3_ASTRA,
        LanguageModelId.GPT_V6_2_ASTRA,
        LanguageModelId.GPT_V6_2_SOL,
        LanguageModelId.GPT_V6_1_TERRA,
    ],
)
def test_converse_models_stream(mocker, caplog, model_id: LanguageModelId) -> None:
    # langchain-aws only streams model ids on its allowlist; Claude Haiku 5.5
    # is not on it (1.8.0), so it fell back to non-streaming Converse and
    # logged a warning on every model construction. The capability record
    # says whether the model streams.
    factory = _lang_factory()
    mocker.patch.object(
        bedrock_mod.BedrockCrossRegionModelHelper,
        "get_cross_region_model_id",
        return_value=f"global.{model_id.value}",
    )
    with caplog.at_level("WARNING"):
        model = factory.get_model(model_id)
    assert model.disable_streaming is False
    assert "Streaming disabled" not in caplog.text


# --- the profiles a model may be invoked by --------------------------------


@pytest.mark.parametrize(
    ("region", "country", "wide"),
    [
        ("us-east-1", ["us"], []),
        ("us-gov-west-1", ["us-gov", "us"], []),
        ("ca-central-1", ["ca"], []),
        ("eu-central-2", [], ["eu"]),
        ("ap-northeast-1", ["jp"], ["apac"]),
        ("ap-northeast-3", ["jp"], ["apac"]),
        ("ap-northeast-2", [], ["apac"]),
        ("ap-southeast-2", ["au"], ["apac"]),
        ("ap-southeast-4", ["au"], ["apac"]),
        ("ap-southeast-6", ["au"], ["apac"]),
        ("ap-southeast-1", [], ["apac"]),
        ("ap-south-1", ["in"], ["apac"]),
        ("ap-south-2", ["in"], ["apac"]),
        ("sa-east-1", [], []),
    ],
)
def test_the_ids_of_a_model_are_the_nearest_first(
    region: str, country: list[str], wide: list[str]
) -> None:
    # The country's profile, the region itself, the geography's; the global
    # one first when enabled, and then no other but profiles.
    model_id = LanguageModelId.CLAUDE_V4_5_SONNET.value
    candidates = BedrockCrossRegionModelHelper._profile_candidates
    near, far = ([f"{p}.{model_id}" for p in names] for names in (country, wide))
    assert candidates(model_id, region, False) == [*near, model_id, *far]
    assert candidates(model_id, region, True) == [f"global.{model_id}", *near, *far]


def test_is_cross_region_model_available_true() -> None:
    BedrockCrossRegionModelHelper._profiles_by_region.clear()

    class _Client:
        def list_inference_profiles(self, **kwargs: Any) -> dict:
            return {"inferenceProfileSummaries": [{"inferenceProfileId": "us.model-x"}]}

    assert (
        BedrockCrossRegionModelHelper._is_cross_region_model_available(
            _Client(), "us.model-x", "us-east-1"
        )
        is True
    )


def test_is_cross_region_model_available_false() -> None:
    BedrockCrossRegionModelHelper._profiles_by_region.clear()

    class _Client:
        def list_inference_profiles(self, **kwargs: Any) -> dict:
            return {"inferenceProfileSummaries": []}

    assert (
        BedrockCrossRegionModelHelper._is_cross_region_model_available(
            _Client(), "us.model-x", "us-east-1"
        )
        is False
    )


def test_inference_profiles_fetched_once_per_region() -> None:
    # The list_inference_profiles call must be cached per region so resolving
    # many models does not re-issue it.
    BedrockCrossRegionModelHelper._profiles_by_region.clear()
    calls = {"n": 0}

    class _Client:
        def list_inference_profiles(self, **kwargs: Any) -> dict:
            calls["n"] += 1
            return {"inferenceProfileSummaries": [{"inferenceProfileId": "us.a"}]}

    c = _Client()
    for _ in range(5):
        BedrockCrossRegionModelHelper._is_cross_region_model_available(
            c, "us.a", "us-east-1"
        )
    assert calls["n"] == 1  # fetched once, then cached


def test_get_cross_region_model_id_falls_back_on_error(mocker) -> None:
    # If the bedrock client blows up, the helper logs and returns the plain id.
    session = FakeBotoSession()
    mocker.patch.object(
        bedrock_mod,
        "get_assumed_role_boto_session",
        side_effect=RuntimeError("no sts"),
    )
    out = BedrockCrossRegionModelHelper.get_cross_region_model_id(
        session, LanguageModelId.CLAUDE_V4_5_SONNET, "us-east-1"
    )
    assert out == LanguageModelId.CLAUDE_V4_5_SONNET.value


class _RaisingBedrockSession(FakeBotoSession):
    """Session whose bedrock client fails list_inference_profiles with ``exc``."""

    def __init__(self, exc: Exception) -> None:
        super().__init__()
        self._exc = exc

    def client(self, service_name: str, **kwargs: Any) -> Any:
        exc = self._exc

        class _Client:
            def list_inference_profiles(self, **_: Any) -> Any:
                raise exc

        return _Client()


def _client_error(code: str) -> ClientError:
    return ClientError({"Error": {"Code": code, "Message": code}}, "ListProfiles")


@pytest.mark.parametrize(
    "exc",
    [
        pytest.param(NoCredentialsError(), id="no-credentials"),
        pytest.param(_client_error("ExpiredTokenException"), id="expired-token"),
        pytest.param(_client_error("UnrecognizedClientException"), id="bad-token"),
    ],
)
def test_get_cross_region_model_id_surfaces_credential_errors(
    exc: Exception,
) -> None:
    # A credential problem fails every later Bedrock call too; falling back to
    # the bare id surfaced it as a misleading "enable the global inference
    # profile" error for profile-only models.
    BedrockCrossRegionModelHelper._profiles_by_region.clear()
    # A configuration error (run-rag exits 2), naming the remedy.
    with pytest.raises(ModelConfigurationError, match="AWS credentials"):
        BedrockCrossRegionModelHelper.get_cross_region_model_id(
            _RaisingBedrockSession(exc),
            LanguageModelId.CLAUDE_V4_5_SONNET,
            "us-east-1",
        )


def test_an_unreachable_control_plane_is_named_as_such(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Regression (v23 B7): a region Bedrock is not offered in failed
    # ListInferenceProfiles with EndpointConnectionError, and a profile-only
    # model was refused with advice to grant the call or enable profiles.
    from botocore.exceptions import EndpointConnectionError

    from unified_kg_rag.shared.exceptions import ModelUnreachableError

    monkeypatch.setattr(BedrockCrossRegionModelHelper, "_profiles_by_region", {})
    monkeypatch.setattr(BedrockCrossRegionModelHelper, "_unreachable_by_region", {})
    down = EndpointConnectionError(
        endpoint_url="https://bedrock.us-west-9.amazonaws.com/"
    )
    out = BedrockCrossRegionModelHelper.get_cross_region_model_id(
        _RaisingBedrockSession(down), LanguageModelId.CLAUDE_V5_SONNET, "us-west-9"
    )
    # An on-demand model still gets its bare id, as before.
    assert out == LanguageModelId.CLAUDE_V5_SONNET.value
    error = BedrockCrossRegionModelHelper.unresolved_profile_error(
        out, "us-west-9", LanguageModelError, "grant bedrock:ListInferenceProfiles"
    )
    assert isinstance(error, ModelUnreachableError)
    assert "region 'us-west-9' could not be reached" in str(error)
    assert "aws.bedrock.region_name" in str(error)
    assert "ListInferenceProfiles" not in str(error)
    # Another region, or one that answered: the remedy as before.
    other = BedrockCrossRegionModelHelper.unresolved_profile_error(
        out, "us-east-1", LanguageModelError, "grant bedrock:ListInferenceProfiles"
    )
    assert type(other) is LanguageModelError


def test_get_cross_region_model_id_falls_back_on_access_denied() -> None:
    # A missing bedrock:ListInferenceProfiles grant is not fatal: an on-demand
    # model still works with its bare id.
    BedrockCrossRegionModelHelper._profiles_by_region.clear()
    out = BedrockCrossRegionModelHelper.get_cross_region_model_id(
        _RaisingBedrockSession(_client_error("AccessDeniedException")),
        LanguageModelId.CLAUDE_V4_5_SONNET,
        "us-east-1",
    )
    assert out == LanguageModelId.CLAUDE_V4_5_SONNET.value


# --- get_assumed_role_boto_session ----------------------------------------


def test_assumed_role_session_returns_input_when_arn_none() -> None:
    session = FakeBotoSession()
    assert get_assumed_role_boto_session(session, assumed_role_arn=None) is session


def test_assumed_role_session_calls_assume_role(mocker) -> None:
    session = FakeBotoSession()
    new_session = object()
    spy = mocker.patch.object(bedrock_mod, "assume_role", return_value=new_session)
    out = get_assumed_role_boto_session(
        session, assumed_role_arn="arn:aws:iam::123:role/Target"
    )
    assert out is new_session
    spy.assert_called_once()
    # Default session name + 1h duration wired through.
    _, kwargs = spy.call_args
    assert kwargs["RoleSessionName"] == bedrock_mod.DEFAULT_ROLE_SESSION_NAME
    assert kwargs["DurationSeconds"] == 3600


class _AssumedRoleSession(FakeBotoSession):
    """A session already running as an assumed role (``caller_arn``)."""

    def __init__(self, caller_arn: str) -> None:
        super().__init__()
        self.caller_arn = caller_arn

    def get_credentials(self) -> Any:
        return SimpleNamespace(method="assume-role")

    def client(self, service_name: str, **kwargs: Any) -> Any:
        self.clients_requested.append(service_name)
        return SimpleNamespace(get_caller_identity=lambda: {"Arn": self.caller_arn})


@pytest.mark.parametrize(
    ("caller_arn", "role_arn", "assumes"),
    [
        # The configured role already: kept (the role's path is not in a
        # session ARN).
        (
            "arn:aws:sts::111111111111:assumed-role/Reader/s",
            "arn:aws:iam::111111111111:role/Reader",
            False,
        ),
        (
            "arn:aws:sts::111111111111:assumed-role/Reader/s",
            "arn:aws:iam::111111111111:role/team/Reader",
            False,
        ),
        # A same-named role of another account: assumed (the name alone
        # kept the caller's session).
        (
            "arn:aws:sts::111111111111:assumed-role/Reader/s",
            "arn:aws:iam::222222222222:role/Reader",
            True,
        ),
        (
            "arn:aws:sts::111111111111:assumed-role/Reader/s",
            "arn:aws-cn:iam::111111111111:role/Reader",
            True,
        ),
        (
            "arn:aws:sts::111111111111:assumed-role/Writer/s",
            "arn:aws:iam::111111111111:role/Reader",
            True,
        ),
        (
            "arn:aws:iam::111111111111:user/Reader",
            "arn:aws:iam::111111111111:role/Reader",
            True,
        ),
        ("", "arn:aws:iam::111111111111:role/Reader", True),
    ],
)
def test_assumed_role_session_kept_only_for_the_same_role(
    mocker, caller_arn: str, role_arn: str, assumes: bool
) -> None:
    session = _AssumedRoleSession(caller_arn)
    assumed = object()
    spy = mocker.patch.object(bedrock_mod, "assume_role", return_value=assumed)
    out = get_assumed_role_boto_session(session, assumed_role_arn=role_arn)
    assert (out is assumed) is assumes
    assert spy.call_count == int(assumes)


# --- CountTokens capability ------------------------------------------------


def test_embedding_counter_skips_count_tokens_api(mocker) -> None:
    spy = mocker.patch.object(bedrock_mod, "BedrockTokenCounter")
    _embed_factory().get_model(EmbeddingModelId.TITAN_EMBED_V2)
    assert spy.call_args.kwargs["client"] is None


def test_rerank_factory_opens_no_runtime_client_for_counting(mocker) -> None:
    session = FakeBotoSession()
    factory = BedrockRerankModelFactory(Config(), boto_session=session)
    spy = mocker.patch.object(bedrock_mod, "BedrockTokenCounter")
    mocker.patch.object(bedrock_mod, "BedrockRerankWrapper")
    factory.get_model(RerankModelId.COHERE_RERANK_V3_5)
    assert "bedrock-runtime" not in session.clients_requested
    assert spy.call_args.kwargs["client"] is None


# --- get_model: kwargs reaching the LangChain chat class ------------------


class _RecordingChat:
    """Stand-in for ChatBedrock/ChatBedrockConverse recording its kwargs."""

    calls: list[tuple[str, dict[str, Any]]] = []

    def __init__(self, **kwargs: Any) -> None:
        type(self).calls.append((type(self).__name__, kwargs))


class _FakeConverse(_RecordingChat):
    pass


class _FakeChatBedrock(_RecordingChat):
    pass


@pytest.fixture
def recorded_chat(monkeypatch) -> list[tuple[str, dict[str, Any]]]:
    calls: list[tuple[str, dict[str, Any]]] = []
    monkeypatch.setattr(_RecordingChat, "calls", calls)
    monkeypatch.setattr(bedrock_mod, "ChatBedrockConverse", _FakeConverse)
    monkeypatch.setattr(bedrock_mod, "ChatBedrock", _FakeChatBedrock)
    return calls


def _resolve_to(monkeypatch, resolved: str) -> None:
    monkeypatch.setattr(
        bedrock_mod.BedrockCrossRegionModelHelper,
        "get_cross_region_model_id",
        staticmethod(lambda *_a, **_k: resolved),
    )


_SAMPLING_KEYS = ("temperature", "top_p", "top_k")


def test_get_model_omits_sampling_params_for_unsupported_model(
    monkeypatch, recorded_chat
) -> None:
    # Claude 5 rejects sampling params: even an explicit caller override must
    # not reach ChatBedrockConverse, or langchain-aws warns on every call.
    _resolve_to(monkeypatch, "apac.anthropic.claude-sonnet-5")
    factory = _lang_factory()
    factory.get_model(LanguageModelId.CLAUDE_V5_SONNET, temperature=0.3, top_k=5)

    name, kwargs = recorded_chat[-1]
    assert name == "_FakeConverse"
    for key in _SAMPLING_KEYS:
        assert key not in kwargs
        assert key not in kwargs.get("model_kwargs", {})


def test_get_model_keeps_sampling_params_for_supporting_model_converse(
    monkeypatch, recorded_chat
) -> None:
    _resolve_to(monkeypatch, "apac.anthropic.claude-sonnet-4-5-20250929-v1:0")
    factory = _lang_factory()
    factory.get_model(LanguageModelId.CLAUDE_V4_5_SONNET, temperature=0.3)

    name, kwargs = recorded_chat[-1]
    assert name == "_FakeConverse"
    assert kwargs["temperature"] == 0.3


def test_get_model_keeps_sampling_params_for_supporting_model_invoke(
    monkeypatch, recorded_chat
) -> None:
    # Bare model id (no inference profile) -> ChatBedrock with model_kwargs.
    _resolve_to(monkeypatch, LanguageModelId.CLAUDE_V4_1_OPUS.value)
    factory = _lang_factory()
    factory.get_model(LanguageModelId.CLAUDE_V4_1_OPUS, temperature=0.2, top_k=7)

    name, kwargs = recorded_chat[-1]
    assert name == "_FakeChatBedrock"
    assert kwargs["model_kwargs"]["temperature"] == 0.2
    assert kwargs["model_kwargs"]["top_k"] == 7


# --- per-tier reasoning effort ---------------------------------------------

# A fast tier that reasons, so its effort is observable (the shipped fast
# model, Haiku 4.5, sends no reasoning block at all).
_THINKING_FAST = LanguageModelId.CLAUDE_V4_8_OPUS.value


def _tiered_config(**bedrock: Any) -> Config:
    return Config.model_validate(
        {"models": {"fast": _THINKING_FAST}, "aws": {"bedrock": bedrock}}
    )


def _sent_effort(calls: list[tuple[str, dict[str, Any]]]) -> str:
    _, kwargs = calls[-1]
    return kwargs["additional_model_request_fields"]["output_config"]["effort"]


def test_fast_tier_role_gets_fast_effort(monkeypatch, recorded_chat) -> None:
    _resolve_to(monkeypatch, f"global.{_THINKING_FAST}")
    config = _tiered_config(fast_effort="medium")
    # Routing is a fast-tier role: its model follows models.fast.
    model_id = config.model_id(ModelRole.STRATEGY_SELECTION)
    assert model_id == _THINKING_FAST
    _lang_factory(config).get_model(model_id)
    assert _sent_effort(recorded_chat) == "medium"


def test_default_tier_role_gets_default_effort(monkeypatch, recorded_chat) -> None:
    _resolve_to(monkeypatch, f"global.{LanguageModelId.CLAUDE_V5_5_SONNET.value}")
    config = _tiered_config(default_effort="xhigh", fast_effort="low")
    model_id = config.model_id(ModelRole.ANSWER_GENERATION)
    assert model_id == config.tier_model_id("default")
    _lang_factory(config).get_model(model_id)
    assert _sent_effort(recorded_chat) == "xhigh"


def test_shipped_tier_efforts_keep_default_quality() -> None:
    config = Config()
    bedrock = config.aws.bedrock
    assert bedrock.tier_effort("default") == "high"
    assert bedrock.tier_effort("fast") == "low"
    # The shipped fast model thinks adaptively and accepts the fast effort, so
    # fast_effort really sets its reasoning depth.
    fast_info = _lang_factory().get_model_info(config.tier_model_id("fast"))
    assert fast_info.uses_adaptive_thinking
    assert bedrock.tier_effort("fast") in fast_info.supported_efforts


def test_same_model_on_both_tiers_uses_default_effort() -> None:
    config = Config.model_validate(
        {"models": {"default": _THINKING_FAST, "fast": _THINKING_FAST}}
    )
    assert config.model_tier(_THINKING_FAST) == "default"


def test_unsupported_tier_effort_fails_fast(monkeypatch, recorded_chat) -> None:
    # Claude 4.6 rejects 'xhigh'; the error names the config key at fault.
    sonnet_46 = LanguageModelId.CLAUDE_V4_6_SONNET.value
    _resolve_to(monkeypatch, f"global.{sonnet_46}")
    config = Config.model_validate(
        {"models": {"fast": sonnet_46}, "aws": {"bedrock": {"fast_effort": "xhigh"}}}
    )
    with pytest.raises(
        LanguageModelError, match=r"aws\.bedrock\.fast_effort.*not supported"
    ):
        _lang_factory(config).get_model(sonnet_46, enable_thinking=True)


@pytest.mark.parametrize(
    "model_id", [LanguageModelId.GPT_V5_5, LanguageModelId.GPT_V5_4]
)
def test_gpt_5_5_and_5_4_refuse_effort_max_locally(
    monkeypatch, recorded_chat, model_id
) -> None:
    # Bedrock answers effort 'max' on these two with an opaque "The provided
    # request is not valid"; the factory refuses it first and names the levels.
    _resolve_to(monkeypatch, f"global.{model_id.value}")
    with pytest.raises(
        LanguageModelError,
        match=r"'max'.*not supported.*\['high', 'low', 'medium', 'xhigh'\]",
    ):
        _lang_factory().get_model(model_id.value, effort="max")
    assert recorded_chat == []
    # xhigh still goes out.
    _lang_factory().get_model(model_id.value, effort="xhigh")
    _, kwargs = recorded_chat[-1]
    assert kwargs["additional_model_request_fields"]["reasoning"] == {"effort": "xhigh"}


def test_per_call_effort_overrides_tier(monkeypatch, recorded_chat) -> None:
    # The evaluation judge passes judge_effort per call; the tier must not win.
    _resolve_to(monkeypatch, f"global.{LanguageModelId.CLAUDE_V5_5_SONNET.value}")
    config = _tiered_config(default_effort="max")
    _lang_factory(config).get_model(
        config.model_id(ModelRole.EVALUATION), effort=config.evaluation.judge_effort
    )
    assert _sent_effort(recorded_chat) == "low"


def test_explicit_model_tier_kwarg_wins(monkeypatch, recorded_chat) -> None:
    _resolve_to(monkeypatch, f"global.{LanguageModelId.CLAUDE_V5_5_SONNET.value}")
    config = _tiered_config(default_effort="high", fast_effort="medium")
    _lang_factory(config).get_model(config.tier_model_id("default"), model_tier="fast")
    assert _sent_effort(recorded_chat) == "medium"


def test_ingestion_effort_defaults_to_the_default_tier_effort() -> None:
    bedrock = Config().aws.bedrock
    assert bedrock.ingestion_effort is None
    assert bedrock.tier_effort("default", ModelPurpose.INGESTION) == "high"


def test_ingestion_effort_applies_to_default_tier_ingestion_calls(
    monkeypatch, recorded_chat
) -> None:
    _resolve_to(monkeypatch, f"global.{LanguageModelId.CLAUDE_V5_5_SONNET.value}")
    config = _tiered_config(default_effort="high", ingestion_effort="medium")
    factory = _lang_factory(config)
    extraction_model = config.model_id(ModelRole.GRAPH_EXTRACTION)
    factory.get_model(extraction_model, model_purpose=ModelPurpose.INGESTION)
    assert _sent_effort(recorded_chat) == "medium"
    # Query-time calls on the same tier keep default_effort.
    factory.get_model(config.model_id(ModelRole.ANSWER_GENERATION))
    assert _sent_effort(recorded_chat) == "high"


def test_ingestion_effort_leaves_fast_tier_ingestion_calls_alone(
    monkeypatch, recorded_chat
) -> None:
    _resolve_to(monkeypatch, f"global.{_THINKING_FAST}")
    config = _tiered_config(fast_effort="low", ingestion_effort="medium")
    summary_model = config.model_id(ModelRole.DESCRIPTION_SUMMARY)
    assert summary_model == _THINKING_FAST
    _lang_factory(config).get_model(summary_model, model_purpose=ModelPurpose.INGESTION)
    assert _sent_effort(recorded_chat) == "low"


def test_one_hour_cache_ttl_capability_follows_the_caching_guide() -> None:
    # Claude 4.5+ list "5 minutes, 1 hour"; older Claude lists 5 minutes only.
    factory = _lang_factory()
    for model_id in (
        LanguageModelId.CLAUDE_V5_6_SONNET,
        LanguageModelId.CLAUDE_V5_6_OPUS,
        LanguageModelId.CLAUDE_V5_5_SONNET,
        LanguageModelId.CLAUDE_V5_5_HAIKU,
        LanguageModelId.CLAUDE_V4_5_HAIKU,
        "anthropic.claude-opus-9-9",  # family default (4.7+)
    ):
        assert factory.get_model_info(model_id).supports_1h_cache_ttl, model_id
    for model_id in (
        LanguageModelId.CLAUDE_V4_1_OPUS,
        "anthropic.claude-sonnet-4-20250514-v1:0",  # family default (3.7-4.5)
        LanguageModelId.GPT_V6_SOL,
    ):
        assert not factory.get_model_info(model_id).supports_1h_cache_ttl, model_id


@pytest.mark.parametrize(
    ("resolved", "model_id"),
    [
        # Converse (an inference profile) and InvokeModel (on-demand Claude).
        (f"global.{LanguageModelId.CLAUDE_V5_5_HAIKU.value}", None),
        (LanguageModelId.CLAUDE_V4_1_OPUS.value, LanguageModelId.CLAUDE_V4_1_OPUS),
    ],
)
def test_query_models_stream_so_a_stopped_query_can_close_their_calls(
    monkeypatch, recorded_chat, resolved, model_id
) -> None:
    # An unstreamed query call ran to its end on a worker thread
    # after its caller was cancelled; only an event stream can be closed.
    _resolve_to(monkeypatch, resolved)
    factory = _lang_factory()
    model = model_id or LanguageModelId.CLAUDE_V5_5_HAIKU
    factory.get_model(model)
    assert recorded_chat[-1][1]["streaming"] is True
    for purpose in (ModelPurpose.INGESTION, ModelPurpose.EVALUATION):
        factory.get_model(model, model_purpose=purpose)
        assert "streaming" not in recorded_chat[-1][1]
