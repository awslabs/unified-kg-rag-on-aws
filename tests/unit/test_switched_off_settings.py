# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""One "switched off" rule (``domain.models.config._effect``): a setting
under a block switched off (``enabled: false``) keys no stage cache
(``cache_keys``) and, when the input sets it, is named by the load warning
(``Config.ineffective_settings``)."""

from __future__ import annotations

import pytest

from unified_kg_rag.domain.ingestion import cache_keys
from unified_kg_rag.domain.models import Config
from unified_kg_rag.domain.models.config import (
    DERIVED_SWITCHES,
    PROVIDER_GATES,
    READ_WHEN_DISABLED,
    leaves,
    provider_unread,
    switched_off,
)

pytestmark = pytest.mark.unit

_OFF = {
    "processing": {
        "gleaning": {"enabled": False},
        "claim_extraction": {"enabled": False},
        "graph_extraction": {"entity_grounding": {"enabled": False}},
        "translation": {"enabled": False},
    },
    "observability": {"enabled": False},
}

# Under each switch, the settings it leaves without effect (a sample of
# each block's, and the ones read whatever the switch).
_UNDER = {
    "processing.gleaning": {"processing.gleaning.max_rounds"},
    "processing.claim_extraction": {
        "processing.claim_extraction.max_entities_per_prompt"
    },
    "processing.graph_extraction.entity_grounding": {
        "processing.graph_extraction.entity_grounding.action",
        "processing.graph_extraction.entity_grounding.min_span_tokens",
    },
    "observability": {"observability.sample_rate", "observability.backend"},
}


def test_the_rule_lists_each_blocks_settings_but_its_switch() -> None:
    off = switched_off(Config(**_OFF))
    for block, settings in _UNDER.items():
        assert settings <= off, block
        assert f"{block}.enabled" not in off
    # Read whatever the switch says, or the switch itself.
    assert not off & (READ_WHEN_DISABLED | DERIVED_SWITCHES)
    # Nothing is switched off in a block that is on.
    assert not any(p.startswith("processing.gleaning.") for p in switched_off(Config()))


def test_the_cache_keys_apply_the_same_rule() -> None:
    config = Config(**_OFF)
    off = switched_off(config)
    for path, _, disabled in leaves(config):
        if path in off:
            assert not cache_keys._in_effect(config, path, disabled), path


def test_a_setting_given_under_a_block_switched_off_is_named() -> None:
    config = Config(
        processing={"gleaning": {"enabled": False, "max_rounds": 1}},
        observability={"enabled": False, "sample_rate": 0.5},
    )
    (message,) = config.ineffective_settings()
    assert "switched off with enabled: false" in message
    assert message.endswith(
        "no effect: observability.sample_rate, processing.gleaning.max_rounds"
    )


def test_a_default_or_a_preset_value_is_not_named() -> None:
    # Set at its default: nothing changes, nothing to tell.
    at_default = Config(processing={"gleaning": {"enabled": False, "max_rounds": 3}})
    assert at_default.processing.gleaning.max_rounds == 3
    assert at_default.ineffective_settings() == []
    # The local preset fills settings in: only what the input sets is named.
    assert Config(backend="local").ineffective_settings() == []


def test_a_setting_another_message_names_is_named_once() -> None:
    # The guardrail is switched by its identifier: contextual grounding
    # without one has its own message.
    config = Config(
        aws={"bedrock": {"guardrail": {"contextual_grounding": {"enabled": True}}}}
    )
    (message,) = config.ineffective_settings()
    assert "without aws.bedrock.guardrail.identifier" in message


# A config per provider choice and a value for every gated setting.
_PROVIDERS = {
    "local-llm": {"backend": "local"},
    "bedrock": {},
    "no-rerank": {"providers": {"rerank": {"kind": "none"}}},
}


@pytest.mark.parametrize("name", sorted(_PROVIDERS))
def test_one_gate_table_decides_the_keys_and_the_provider_warning(name: str) -> None:
    config = Config(**_PROVIDERS[name])
    unread = provider_unread(config)
    assert unread, name
    for path, _, disabled in leaves(config):
        if path in unread:
            assert not cache_keys._in_effect(config, path, disabled), path
    for gate in PROVIDER_GATES:
        assert gate.unread(config) is all(p in unread for p in gate.paths())


@pytest.mark.parametrize(
    ("data", "named"),
    [
        # Bedrock-only knobs under a local language model.
        (
            {
                "backend": "local",
                "aws": {
                    "bedrock": {
                        "enable_global_profile": True,
                        "query_prompt_cache_ttl": "1h",
                        "default_effort": "low",
                    }
                },
            },
            [
                "aws.bedrock.default_effort",
                "aws.bedrock.query_prompt_cache_ttl",
                "aws.bedrock.enable_global_profile",
            ],
        ),
        # A reranker model with no reranker.
        (
            {
                "providers": {"rerank": {"kind": "none"}},
                "models": {"rerank": "amazon.rerank-v1:0"},
            },
            ["models.rerank"],
        ),
    ],
)
def test_a_provider_setting_no_provider_reads_is_named(
    data: dict[str, object], named: list[str]
) -> None:
    assert Config(**data).inactive_provider_settings() == named


def test_a_setting_the_setting_that_selects_it_rules_out_is_named() -> None:
    config = Config(
        processing={"deduplicate": False, "deduplicate_similarity_threshold": 0.5}
    )
    (message,) = config.ineffective_settings()
    assert message.endswith("no effect: processing.deduplicate_similarity_threshold")
    assert "processing.deduplicate_similarity_threshold" in switched_off(config)
    assert not cache_keys._in_effect(
        config, "processing.deduplicate_similarity_threshold", False
    )


_BEDROCK = {"providers": {"llm": {"kind": "bedrock"}, "embedding": {"kind": "bedrock"}}}


@pytest.mark.parametrize(
    ("before", "after", "rekeys"),
    [
        # default_effort reaches no ingestion call once ingestion_effort is set.
        (
            {"ingestion_effort": "low"},
            {"ingestion_effort": "low", "default_effort": "low"},
            False,
        ),
        ({}, {"default_effort": "low"}, True),
        ({}, {"ingestion_effort": "low"}, True),
        # Some ingestion role runs on the fast tier by default.
        ({}, {"fast_effort": "high"}, True),
    ],
)
def test_an_effort_knob_keys_ingestion_iff_it_sets_an_ingestion_call(
    before: dict[str, str], after: dict[str, str], rekeys: bool
) -> None:
    first = Config(**_BEDROCK, aws={"bedrock": before})
    second = Config(**_BEDROCK, aws={"bedrock": after})
    for key in (
        cache_keys.extraction_fingerprint,
        cache_keys.community_report_fingerprint,
    ):
        assert (key(first) != key(second)) is rekeys, key.__name__


def test_fast_effort_keys_nothing_when_no_ingestion_role_runs_on_the_fast_tier() -> (
    None
):
    roles = {role.value: "default" for role in cache_keys._INGESTION_ROLES}
    first = Config(**_BEDROCK, models={"roles": roles})
    second = Config(
        **_BEDROCK, models={"roles": roles}, aws={"bedrock": {"fast_effort": "high"}}
    )
    assert cache_keys.extraction_fingerprint(
        first
    ) == cache_keys.extraction_fingerprint(second)
