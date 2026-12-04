# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""A configured seed graph that imports no node says so at WARNING
(``application.bootstrap.load_seed_graphs``).

An ``rdf`` seed from a Wikidata export (instance-of as ``wdt:P31``, no
``rdf:type``) once imported nothing with a green run and only an INFO line
of counts. The WARNING names what the source skipped and the likely cause.
"""

from __future__ import annotations

import logging
from pathlib import Path

import pytest

from tests.fixtures.extras import requires_ontology
from unified_kg_rag.application.bootstrap import load_seed_graphs
from unified_kg_rag.domain.models import Config

pytestmark = pytest.mark.unit

_BOOTSTRAP = "unified_kg_rag.application.bootstrap"

# Synthetic items typed the Wikidata way: instance-of under wdt:P31 only.
_WIKIDATA_STYLE = """\
@prefix wd: <http://www.wikidata.org/entity/> .
@prefix wdt: <http://www.wikidata.org/prop/direct/> .
@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .

wd:Q900001 wdt:P31 wd:Q5 ; rdfs:label "Jane Roe"@en ; wdt:P108 wd:Q900002 .
wd:Q900002 wdt:P31 wd:Q43229 ; rdfs:label "Acme Supplies"@en .
"""

_TYPED = """\
@prefix ex: <https://example.org/procure#> .
@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .

ex:jane a ex:Person ; rdfs:label "Jane Roe"@en .
"""


def _config(path: Path, kind: str) -> Config:
    return Config.model_validate(
        {
            "processing": {
                "seed_graphs": [{"name": "synthetic", "kind": kind, "path": str(path)}]
            }
        }
    )


def _warnings(config: Config, caplog: pytest.LogCaptureFixture) -> list[str]:
    caplog.clear()
    with caplog.at_level(logging.INFO, logger=_BOOTSTRAP):
        load_seed_graphs(config)
    return [
        record.getMessage()
        for record in caplog.records
        if record.name == _BOOTSTRAP and record.levelno == logging.WARNING
    ]


@requires_ontology
def test_rdf_seed_typed_under_another_predicate_warns(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    path = tmp_path / "wikidata.ttl"
    path.write_text(_WIKIDATA_STYLE, encoding="utf-8")
    (warning,) = _warnings(_config(path, "rdf"), caplog)
    assert warning.startswith(f"Seed graph 'synthetic' (rdf '{path}') imports no node")
    assert "0 nodes read, subjects_not_instances 2" in warning
    assert "Wikidata's wdt:P31" in warning and "rewrite it to rdf:type" in warning
    assert "docs/reference/seed-graph-formats.md" in warning


@requires_ontology
def test_rdf_seed_with_a_node_does_not_warn(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    path = tmp_path / "typed.ttl"
    path.write_text(_TYPED, encoding="utf-8")
    assert _warnings(_config(path, "rdf"), caplog) == []


def test_empty_jsonl_seed_warns_without_an_rdf_cause(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    path = tmp_path / "empty.jsonl"
    path.write_text("", encoding="utf-8")
    (warning,) = _warnings(_config(path, "jsonl"), caplog)
    assert "imports no node: 0 nodes read, so the run indexes nothing" in warning
    assert "Check what the source states." in warning
    assert "rdf:type" not in warning


def test_empty_seed_logs_no_blank_count_line(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    path = tmp_path / "empty.jsonl"
    path.write_text("", encoding="utf-8")
    caplog.clear()
    with caplog.at_level(logging.INFO):
        load_seed_graphs(_config(path, "jsonl"))
    # The conversion's count line had nothing to list: "Seed graph 'x': ".
    assert not [
        r for r in caplog.records if r.getMessage().rstrip().endswith("'synthetic':")
    ]
