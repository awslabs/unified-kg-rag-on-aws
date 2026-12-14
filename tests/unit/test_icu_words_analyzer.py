# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Lao, Khmer and Myanmar text is segmented into words in new indexes.

``standard`` kept a whole run of these scripts (written without spaces
between words) as one token, so a lexical query for a word inside it found
nothing: on FLORES-200 dev a query word's documents were found at 0.04-0.14
recall, 0.33-0.50 with OpenSearch's ``icu_tokenizer`` (imp A6-6, maintainer
decision D6). New indexes map those languages to the indexer's
``icu_words``; an index built before keeps ``standard``, and a cluster
without the ``analysis-icu`` plugin keeps it too.
"""

from __future__ import annotations

import logging
from types import SimpleNamespace
from typing import Any

import pytest

from unified_kg_rag.adapters.aws.opensearch import OpenSearchClient
from unified_kg_rag.adapters.local.search_engine.analyzers import get_analyzer
from unified_kg_rag.adapters.storage.opensearch_analysis import (
    CUSTOM_ANALYZERS,
    ICU_WORDS,
)
from unified_kg_rag.adapters.storage.opensearch_indexer import OpenSearchIndexer
from unified_kg_rag.domain.models import Config
from unified_kg_rag.domain.models.config import DEFAULT_LANGUAGE_ANALYZERS

pytestmark = pytest.mark.unit

# "The vendor delivers the units to the warehouse." and one word of it.
KHMER = "អ្នកផ្គត់ផ្គង់ដឹកជញ្ជូនគ្រឿងទៅឃ្លាំង។"
KHMER_WORD = "ឃ្លាំង"


class _Cluster:
    def __init__(self, plugins: set[str]) -> None:
        self.plugins = plugins

    def has_plugin(self, plugin: str) -> bool:
        return plugin in self.plugins


def _indexer(config: Config, plugins: set[str]) -> OpenSearchIndexer:
    inst = OpenSearchIndexer.__new__(OpenSearchIndexer)
    inst.config = config
    inst.opensearch_config = config.indexing.opensearch
    inst.opensearch_client = _Cluster(plugins)  # type: ignore[assignment]
    inst._embedding_dimension = 8
    inst._index_limits = {}
    config.processing.translation.source_language = "km"  # type: ignore[assignment]
    config.processing.translation.enabled = False
    inst.language = "km"
    inst.analyzer = inst._analyzer_for("km")
    return inst


def test_lao_khmer_and_myanmar_default_to_icu_word_segmentation() -> None:
    assert {code: DEFAULT_LANGUAGE_ANALYZERS[code] for code in ("lo", "km", "my")} == {
        "lo": ICU_WORDS,
        "km": ICU_WORDS,
        "my": ICU_WORDS,
    }
    # Thai keeps OpenSearch's own analyzer.
    assert DEFAULT_LANGUAGE_ANALYZERS["th"] == "thai"


def test_a_new_index_on_a_cluster_with_the_plugin_defines_it(config: Config) -> None:
    indexer = _indexer(config, {"analysis-icu"})
    mapping = indexer._get_text_units_mapping()
    assert mapping["mappings"]["properties"]["text"]["analyzer"] == ICU_WORDS
    analysis = mapping["settings"]["analysis"]["analyzer"]
    assert analysis[ICU_WORDS] == CUSTOM_ANALYZERS[ICU_WORDS]["analyzer"][ICU_WORDS]
    assert analysis[ICU_WORDS]["tokenizer"] == "icu_tokenizer"


def test_a_cluster_without_the_plugin_keeps_the_default_analyzer(
    config: Config, caplog: pytest.LogCaptureFixture
) -> None:
    with caplog.at_level(logging.WARNING):
        indexer = _indexer(config, set())
    mapping = indexer._get_text_units_mapping()
    assert mapping["mappings"]["properties"]["text"]["analyzer"] == "standard"
    assert "analysis" not in mapping["settings"]
    assert "analysis-icu" in caplog.text


def test_an_index_built_before_keeps_its_analyzer(config: Config) -> None:
    # Its fields cannot change: the default alone is no reason to reset.
    indexer = _indexer(config, {"analysis-icu"})
    expected = indexer._get_text_units_mapping()["mappings"]["properties"]
    live = {
        name: (
            {**field, "analyzer": "standard"}
            if field.get("analyzer") == ICU_WORDS
            else field
        )
        for name, field in expected.items()
    }
    kept: list[str] = []
    assert indexer._text_field_mismatches(expected, live, kept) == []
    assert kept and all("keeps 'standard'" in line for line in kept)
    # A language set to another analyzer than its default still stops.
    config.indexing.opensearch.language_analyzers = {"km": "thai"}
    other = _indexer(config, {"analysis-icu"})
    expected = other._get_text_units_mapping()["mappings"]["properties"]
    assert other._text_field_mismatches(expected, live, [])


def test_the_embedded_engine_finds_a_word_inside_a_run() -> None:
    icu = get_analyzer(ICU_WORDS)
    standard = get_analyzer("standard")
    assert not set(standard(KHMER_WORD)) <= set(standard(KHMER))
    assert set(icu(KHMER_WORD)) <= set(icu(KHMER))


def test_the_client_reads_the_cluster_s_plugins_once() -> None:
    client = OpenSearchClient.__new__(OpenSearchClient)
    client._plugins = None
    calls: list[Any] = []

    def plugins(**kwargs: Any) -> list[dict[str, str]]:
        calls.append(kwargs)
        return [{"name": "n1", "component": "analysis-icu"}]

    client._client = SimpleNamespace(cat=SimpleNamespace(plugins=plugins))  # type: ignore[assignment]
    assert client.has_plugin("analysis-icu")
    assert not client.has_plugin("analysis-nori")
    assert len(calls) == 1

    def denied(**_kwargs: Any) -> list[dict[str, str]]:
        raise RuntimeError("403")

    other = OpenSearchClient.__new__(OpenSearchClient)
    other._plugins = None
    other._client = SimpleNamespace(cat=SimpleNamespace(plugins=denied))  # type: ignore[assignment]
    # A cluster that does not answer is taken to have it.
    assert other.has_plugin("analysis-icu")
