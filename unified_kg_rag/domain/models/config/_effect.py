# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Which settings a block switched off (``enabled: false``) leaves without
effect: one rule for the stage-cache keys (``cache_keys``: such a setting
keys nothing) and the load warning (``Config.ineffective_settings``: one a
user set is named)."""

from collections.abc import Iterator
from typing import Any

from pydantic import BaseModel

__all__ = ["DERIVED_SWITCHES", "READ_WHEN_DISABLED", "leaves", "switched_off"]

# Fields of a switchable block that other components read whatever its
# ``enabled`` flag says. With translation off, the prompts and the graph
# indexes' analyzers follow ``source_language`` (``index_language``) and the
# indexer maps its translated-text fields from the target languages;
# with reports off, community objects still list at most
# ``max_entities_per_report`` entity names.
READ_WHEN_DISABLED = frozenset(
    {
        "processing.translation.source_language",
        "processing.translation.target_language",
        "processing.translation.additional_target_languages",
        "graph.community_detection.report_generation.max_entities_per_report",
    }
)

# Fields that switch their block on or off where its ``enabled`` is a
# property derived from them: a guardrail is on once it names an identifier.
DERIVED_SWITCHES = frozenset({"aws.bedrock.guardrail.identifier"})


def leaves(model: BaseModel, prefix: str = "") -> Iterator[tuple[str, Any, bool]]:
    """``(path, value, disabled)`` of every non-section field under ``model``.

    ``disabled``: the field lies in a block switched off with
    ``enabled: false`` (the switch itself excluded).
    """
    off = getattr(model, "enabled", None) is False
    for name in type(model).model_fields:
        value = getattr(model, name)
        path = f"{prefix}{name}"
        if isinstance(value, BaseModel):
            for leaf, leaf_value, disabled in leaves(value, f"{path}."):
                yield leaf, leaf_value, disabled or off
        else:
            yield path, value, off and name != "enabled"


def switched_off(model: BaseModel) -> frozenset[str]:
    """The settings under ``model`` a switched-off block leaves without
    effect: every field :func:`leaves` marks disabled but those read
    whatever the switch (:data:`READ_WHEN_DISABLED`) and those that are the
    switch (:data:`DERIVED_SWITCHES`)."""
    return frozenset(
        path
        for path, _, disabled in leaves(model)
        if disabled and path not in READ_WHEN_DISABLED | DERIVED_SWITCHES
    )
