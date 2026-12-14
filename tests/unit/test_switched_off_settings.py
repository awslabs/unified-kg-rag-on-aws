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
    READ_WHEN_DISABLED,
    leaves,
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
