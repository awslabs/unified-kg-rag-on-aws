# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""``export_graph(format="nquads")`` read back as a ``kind: rdf`` seed graph,
on the embedded stores (the harness of ``test_seed_graph_embedded``).

The export names each statement's documents as its named graphs, so the
provenance survives in a form RDF tools query; loading the file into an
empty namespace as a seed graph gives the same entities and relationships,
by id and type (imp A10-3)."""

from __future__ import annotations

from pathlib import Path

import pytest

from tests.fixtures.extras import requires_ontology
from tests.integration import test_seed_graph_embedded as seeded
from tests.integration.test_embedded_e2e import no_aws  # noqa: F401 - fixture
from unified_kg_rag.application.storage.inspection import export_graph
from unified_kg_rag.domain.models.config import SeedGraphConfig

pytestmark = [
    pytest.mark.integration,
    pytest.mark.usefixtures("no_aws"),
    requires_ontology,
]


def _graph(harness: seeded._Harness) -> tuple[dict[str, str], dict[str, str]]:
    """The namespace's entities and relationships: id -> type."""
    opensearch = harness.config.indexing.opensearch
    entities = {
        hit["id"]: hit["type"].upper()
        for hit in harness.hits(opensearch.entities_index_prefix)
    }
    relationships = {
        hit["id"]: hit["type"].upper()
        for hit in harness.hits(opensearch.relationships_index_prefix)
    }
    return entities, relationships


def test_an_nquads_export_reads_back_as_the_same_graph(tmp_path: Path) -> None:
    built = seeded._Harness(tmp_path / "built")
    built.with_seed(False)
    built.ok()
    entities, relationships = _graph(built)
    assert entities and relationships
    target = tmp_path / "graph.nq"
    exported = export_graph(
        built.config, target, format="nquads", providers=built.providers
    )
    assert exported.counts["entity"] == len(entities)
    lines = target.read_text(encoding="utf-8").splitlines()
    # Every statement names a document of the corpus as its graph.
    quads = [
        line for line in lines if "rdf-schema#label" not in line or "entity:" in line
    ]
    assert all(line.endswith(" .") for line in lines)
    assert any(
        "<urn:ukr:" in line and ":document:contract.txt>" in line for line in quads
    )

    read = seeded._Harness(tmp_path / "read", corpus={"empty.txt": "Nothing here."})
    read.config.processing.seed_graphs = [
        SeedGraphConfig(name="export", kind="rdf", path=str(target), shards=1)
    ]
    read.ok()
    seeded_entities, seeded_relationships = _graph(read)
    assert seeded_entities == entities
    assert seeded_relationships == relationships
    # From the seed alone: the one document states no entity.
    assert all(
        hit.get("source_kinds") == ["seed_graph"] for hit in read.entities().values()
    )
