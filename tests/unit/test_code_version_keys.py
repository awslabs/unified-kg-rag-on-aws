# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Code that shapes stored output keys what it shaped, beside the settings.

The local token estimate's rate tables set an entity-grounding span's
length, the summary tree's length hint and where a local embedding model's
input is cut: a change to them re-keys the grounded extraction records, the
tree summaries and such a model's vectors, and keys written under the
tables as they are stay what they were. A built-in prompt a full build
extracted with is recorded, and a release that edits it raises a rebuild
reason (no setting changed, so no document is re-extracted for it).
"""

from __future__ import annotations

import dataclasses
from pathlib import Path

import pytest

from tests.unit.test_embedding_reuse import _indexer
from unified_kg_rag.domain.ingestion import cache_keys
from unified_kg_rag.domain.ingestion.cache_keys import (
    builtin_extraction_prompts,
    token_rates_input,
    tree_summary_fingerprint,
    unit_record_fingerprint,
)
from unified_kg_rag.domain.ingestion.rebuild_due import (
    RebuildReasonKind,
    RebuildRemedy,
    rebuild_reasons,
)
from unified_kg_rag.domain.models import Config
from unified_kg_rag.domain.prompts import GraphExtractionPrompt

pytestmark = pytest.mark.unit


def _grounded(enabled: bool) -> Config:
    config = Config()
    config.processing.graph_extraction.entity_grounding.enabled = enabled
    return config


def _keys(tmp_path: Path, name: str) -> dict[str, str]:
    local, _ = _indexer(tmp_path / f"{name}-local.sqlite3")
    bedrock, _ = _indexer(
        tmp_path / f"{name}-bedrock.sqlite3",
        Config(
            models={
                "embedding": {
                    "model_id": "amazon.titan-embed-text-v2:0",
                    "dimension": 8,
                }
            }
        ),
    )
    return {
        "grounded": unit_record_fingerprint(_grounded(True), gleaned=False),
        "ungrounded": unit_record_fingerprint(_grounded(False), gleaned=False),
        "tree": tree_summary_fingerprint(Config()),
        "local_vector": local._embedding_digest("text"),
        "bedrock_vector": bedrock._embedding_digest("text"),
    }


def test_the_tables_as_they_are_leave_every_key_as_it_was() -> None:
    # Keys written before the tables were keyed stay (no re-extraction on
    # upgrade). A change to a rate fails this test, and the release decides
    # (its changelog records it): move _TOKEN_RATES_BASELINE to the new
    # tables, which keeps every stored key, or keep it, which re-keys what
    # the tables shape, and assert the new digest here instead. Never move
    # it only to silence this test.
    assert token_rates_input() == {}


def test_a_changed_rate_re_keys_what_the_tables_shape(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    before = _keys(tmp_path, "before")
    first, *rest = cache_keys.SCRIPTS
    changed = dataclasses.replace(first, chars_per_token=first.chars_per_token / 2)
    monkeypatch.setattr(cache_keys, "SCRIPTS", (changed, *rest))
    assert set(token_rates_input()) == {"token_rates"}
    after = _keys(tmp_path, "after")
    assert {name for name in before if before[name] != after[name]} == {
        "grounded",
        "tree",
        "local_vector",
    }


def _record(config: Config, **prompts: str) -> dict[str, object]:
    return {
        "mode": "full",
        "extraction_prompts": {**builtin_extraction_prompts(config), **prompts},
    }


def test_a_built_in_prompt_edited_since_the_full_build_is_due_for_a_reset() -> None:
    config = Config()
    recorded = builtin_extraction_prompts(config)
    assert "GraphExtractionPrompt" in recorded
    assert rebuild_reasons(_record(config), config) == []

    stale = _record(config, GraphExtractionPrompt="0123456789abcdef")
    (reason,) = rebuild_reasons(stale, config)
    assert reason.kind is RebuildReasonKind.EXTRACTION_SETTINGS
    assert reason.remedy is RebuildRemedy.RESET
    assert reason.settings == ["GraphExtractionPrompt"]

    # An override replaces the template: its own edits are settings.
    overridden = config.model_copy(deep=True)
    overridden.custom_prompts.graph_extraction_system = (
        GraphExtractionPrompt.system_prompt_template + " Be brief."
    )
    assert "GraphExtractionPrompt" not in builtin_extraction_prompts(overridden)
    assert rebuild_reasons(stale, overridden) == []
    # A record of an earlier version knows none.
    assert rebuild_reasons({"mode": "full"}, config) == []
