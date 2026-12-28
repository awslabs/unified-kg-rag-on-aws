# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Which settings the rest of the configuration leaves without effect:
one rule for the stage-cache keys (``cache_keys``: such a setting keys
nothing) and the load warnings (``Config.ineffective_settings``,
``Config.inactive_provider_settings``: one a user set is named).

- A block switched off (``enabled: false``) leaves its settings without
  effect (:func:`switched_off`), and so does a condition of
  :data:`IN_EFFECT_WHEN` (a role's model while its stage is off, a
  threshold its method does not read).
- A provider choice leaves another provider's settings unread
  (:data:`PROVIDER_GATES`), one row per group of knobs: the Bedrock model
  knobs under a local language model, the endpoint settings of a local
  provider under Bedrock, the cross-encoder settings under another
  reranker.
"""

import functools
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from typing import Any

from pydantic import BaseModel

from ..provider_config import (
    BEDROCK,
    CROSS_ENCODER,
    NO_RERANK,
    EmbeddingProviderConfig,
    LLMProviderConfig,
)
from ._common import ChunkingStrategy, ResolutionMethod

__all__ = [
    "DERIVED_SWITCHES",
    "IN_EFFECT_WHEN",
    "PROVIDER_GATES",
    "READ_WHEN_DISABLED",
    "ProviderGate",
    "block_on",
    "leaves",
    "provider_unread",
    "ruled_out",
    "switched_off",
]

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


def block_on(config: Any, path: str) -> bool:
    """Whether the block at ``path`` and every block above it are on."""
    node: Any = config
    for name in path.split("."):
        node = getattr(node, name)
        if getattr(node, "enabled", None) is False:
            return False
    return True


def _intelligent_chunking(config: Any) -> bool:
    return bool(config.processing.chunking.chunker_type is ChunkingStrategy.INTELLIGENT)


# Path prefix -> whether the settings under it are in effect, beside their
# block's switch. Their switch fields (``kind``, ``enabled``) count either
# way.
IN_EFFECT_WHEN: dict[str, Callable[[Any], bool]] = {
    "processing.deduplicate_similarity_threshold": lambda c: c.processing.deduplicate,
    # Read by minhash resolution only, and the same as unset at
    # similarity_threshold's value.
    "processing.minhash_similarity_threshold": lambda c: (
        c.processing.resolution_method is ResolutionMethod.MINHASH
        and c.processing.minhash_similarity_threshold
        != c.processing.similarity_threshold
    ),
    # A role's model counts while the stage it serves runs.
    **{
        f"models.roles.{role}": functools.partial(block_on, path=block)
        for role, block in {
            "translation": "processing.translation",
            "description_summary": (
                "processing.graph_extraction.description_summarization"
            ),
            "gleaning": "processing.gleaning",
            "claim_extraction": "processing.claim_extraction",
            "community_report": "graph.community_detection.report_generation",
        }.items()
    },
    "models.roles.chunking": _intelligent_chunking,
    **{
        f"custom_prompts.{name}_{part}": functools.partial(block_on, path=block)
        for name, block in {
            "description_summarization": (
                "processing.graph_extraction.description_summarization"
            ),
            "graph_refinement": "processing.gleaning",
            "claim_extraction": "processing.claim_extraction",
            "community_report": "graph.community_detection.report_generation",
            "text_translation": "processing.translation",
        }.items()
        for part in ("system", "human")
    },
    **{
        f"custom_prompts.text_chunking_{part}": _intelligent_chunking
        for part in ("system", "human")
    },
}

# The fields that switch a block or pick a provider: in effect either way.
_SWITCHES = frozenset({"enabled", "kind"})


@dataclass(frozen=True)
class ProviderGate:
    """Settings of ``section`` (``names``) that no provider reads while
    ``unread`` holds for the configuration."""

    section: str
    names: frozenset[str]
    unread: Callable[[Any], bool]

    def paths(self) -> list[str]:
        return [f"{self.section}.{name}" for name in sorted(self.names)]


def _bedrock_kinds(config: Any) -> set[str]:
    providers = config.providers
    return {
        kind
        for kind in (
            providers.llm.kind,
            providers.embedding.kind,
            providers.rerank.kind,
        )
        if kind == BEDROCK
    }


# One row per group of provider settings, read by the stage-cache keys and
# the load warning alike. The Bedrock model knobs are read by Bedrock
# language models only (the guardrail screens with any: not gated), the
# inference-profile switch by every Bedrock model.
PROVIDER_GATES: tuple[ProviderGate, ...] = (
    ProviderGate(
        "providers.llm",
        frozenset(LLMProviderConfig.model_fields) - {"kind"},
        lambda c: c.providers.llm.kind == BEDROCK,
    ),
    ProviderGate(
        "aws.bedrock",
        frozenset(
            {
                "default_effort",
                "fast_effort",
                "ingestion_effort",
                "enable_1m_context",
                "model_overrides",
                "query_prompt_cache_ttl",
            }
        ),
        lambda c: c.providers.llm.kind != BEDROCK,
    ),
    ProviderGate(
        "aws.bedrock",
        frozenset({"enable_global_profile"}),
        lambda c: not _bedrock_kinds(c),
    ),
    ProviderGate(
        "providers.embedding",
        frozenset(EmbeddingProviderConfig.model_fields) - {"kind"},
        lambda c: c.providers.embedding.kind == BEDROCK,
    ),
    ProviderGate(
        "providers.rerank",
        frozenset({"device", "max_length", "batch_size", "revision"}),
        lambda c: c.providers.rerank.kind != CROSS_ENCODER,
    ),
    ProviderGate(
        "models",
        frozenset({"rerank"}),
        lambda c: c.providers.rerank.kind == NO_RERANK,
    ),
)


def provider_unread(config: Any) -> frozenset[str]:
    """The settings :data:`PROVIDER_GATES` says no provider of ``config``
    reads (every one, set or not)."""
    return frozenset(
        path for gate in PROVIDER_GATES if gate.unread(config) for path in gate.paths()
    )


def ruled_out(config: Any, path: str) -> bool:
    """Whether a condition of :data:`IN_EFFECT_WHEN` on ``path`` or a
    section above it leaves it without effect (a switch never is)."""
    if path.rsplit(".", 1)[-1] in _SWITCHES:
        return False
    parts = path.split(".")
    return not all(
        IN_EFFECT_WHEN.get(".".join(parts[:end]), lambda _c: True)(config)
        for end in range(1, len(parts) + 1)
    )


def switched_off(model: BaseModel) -> frozenset[str]:
    """The settings under ``model`` (a ``Config``) its other settings leave
    without effect: every field :func:`leaves` marks disabled but those
    read whatever the switch (:data:`READ_WHEN_DISABLED`) and those that
    are the switch (:data:`DERIVED_SWITCHES`), and every field a condition
    of :data:`IN_EFFECT_WHEN` rules out. Not the provider settings
    (:func:`provider_unread`), named by their own warning."""
    return frozenset(
        path
        for path, _, disabled in leaves(model)
        if (disabled and path not in READ_WHEN_DISABLED | DERIVED_SWITCHES)
        or ruled_out(model, path)
    )
