# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""The N-Quads export writer: a statement in the named graph of each of its
documents, stored IRIs kept, minted ones parseable."""

from __future__ import annotations

import io

import pytest

from tests.fixtures.extras import requires_ontology
from unified_kg_rag.application.storage.inspection import _NQuads
from unified_kg_rag.domain.retrieval.section_types import SectionType

pytestmark = pytest.mark.unit

DOCS = ["a.txt", "dir/b.txt", "c d.txt"]
ENTITIES = [
    # id, name, type, description, iri, documents
    ("e1", "Vendor", "ORGANIZATION", "Sells widgets.", None, DOCS),
    ("e2", 'Buyer "B"', "ORGANIZATION", "", "https://example.org/buyer", DOCS[:1]),
    ("e3", "Depot", "LOCATION", "Line one\nline two", None, []),
]
RELATIONSHIPS = [
    ("r1", "e1", "e2", "SUPPLIES", DOCS[:2]),
    ("r2", "e2", "e3", "USES", []),
]


def _export() -> tuple[str, int]:
    out = io.StringIO()
    writer = _NQuads(out, "tenant a")
    statements = 0
    for entity_id, name, type_, description, iri, documents in ENTITIES:
        item = {
            "id": entity_id,
            "name": name,
            "type": type_,
            "description": description,
        }
        if iri:
            item["iri"] = iri
        writer.item(SectionType.ENTITY, item, documents)
        statements += (3 if description else 2) * max(1, len(documents))
    for rel_id, source, target, type_, documents in RELATIONSHIPS:
        writer.item(
            SectionType.RELATIONSHIP,
            {"id": rel_id, "source_id": source, "target_id": target, "type": type_},
            documents,
        )
        statements += max(1, len(documents))
    return out.getvalue(), statements


def test_each_statement_is_written_once_per_document() -> None:
    text, statements = _export()
    lines = text.splitlines()
    labels = [line for line in lines if ":document:" in line.split(" ")[0]]
    # One label per document in the default graph, then the statements.
    assert len(labels) == len(DOCS)
    assert len(lines) - len(labels) == statements
    assert all(line.endswith(" .") for line in lines)


def test_stored_iris_are_kept_and_relationships_use_them() -> None:
    text, _ = _export()
    assert (
        "<https://example.org/buyer> <http://www.w3.org/2000/01/rdf-schema#label>"
        in text
    )
    assert (
        "<urn:ukr:tenant%20a:entity:e1> <urn:ukr:tenant%20a:relation:SUPPLIES> "
        "<https://example.org/buyer>"
    ) in text


def test_a_stored_value_without_a_scheme_gets_a_minted_iri() -> None:
    out = io.StringIO()
    writer = _NQuads(out, "a")
    entity = {"id": "e1", "type": "ORGANIZATION", "iri": "acme-001", "type_iri": "Org"}
    edge = {"source_id": "e1", "target_id": "e2", "type": "USES", "predicate_iri": "p"}
    writer.item(SectionType.ENTITY, entity, [])
    writer.item(SectionType.RELATIONSHIP, edge, [])

    rdf_type = "http://www.w3.org/1999/02/22-rdf-syntax-ns#type"
    assert out.getvalue().splitlines() == [
        f"<urn:ukr:a:entity:e1> <{rdf_type}> <urn:ukr:a:type:ORGANIZATION> .",
        "<urn:ukr:a:entity:e1> <urn:ukr:a:relation:USES> <urn:ukr:a:entity:e2> .",
    ]


@requires_ontology
def test_the_export_parses_as_n_quads_with_a_graph_per_document() -> None:
    import rdflib

    text, _ = _export()
    dataset = rdflib.Dataset()
    dataset.parse(data=text, format="nquads")
    graphs = {
        str(context.identifier)
        for context in dataset.graphs()
        if str(context.identifier).startswith("urn:ukr:")
    }
    assert graphs == {
        "urn:ukr:tenant%20a:document:a.txt",
        "urn:ukr:tenant%20a:document:dir%2Fb.txt",
        "urn:ukr:tenant%20a:document:c%20d.txt",
    }
    names = {str(o) for _, p, o, _ in dataset.quads() if str(p).endswith("#label")}
    comments = {str(o) for _, p, o, _ in dataset.quads() if str(p).endswith("#comment")}
    # Quotes and line breaks survive the escaping.
    assert {"Vendor", 'Buyer "B"', "Depot"} <= names
    assert "Line one\nline two" in comments
