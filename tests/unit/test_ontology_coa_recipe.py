# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""The ontology guide's recipe for a versioned ontology an ontology tool
exports (the AWS Context Ontology Accelerator's shape), run as written on a
synthetic file of that shape: ``urn:`` IRIs, classes with labels and
comments, object properties labelled in upper snake case with domains and
ranges, a datatype property and a property without a domain."""

from __future__ import annotations

from pathlib import Path

import pytest

from tests.fixtures.extras import requires_ontology
from unified_kg_rag.application.bootstrap import resolve_extraction_schema
from unified_kg_rag.domain.models import Config
from unified_kg_rag.shared.exceptions import SchemaSourceError

pytestmark = pytest.mark.unit

_HEAD = """\
@prefix owl:  <http://www.w3.org/2002/07/owl#> .
@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .
@prefix xsd:  <http://www.w3.org/2001/XMLSchema#> .
"""

_VERSION = _HEAD + """
<urn:example:class:Vendor> a owl:Class ;
    rdfs:label "Vendor" ; rdfs:comment "A business that sells goods." .
<urn:example:class:Buyer> a owl:Class ;
    rdfs:label "Buyer" ; rdfs:comment "A business that buys goods." .
<urn:example:class:Contract> a owl:Class ; rdfs:label "Contract" .

<urn:example:class:Vendor/ObjectProperty/supplies> a owl:ObjectProperty ;
    rdfs:label "SUPPLIES" ;
    rdfs:domain <urn:example:class:Vendor> ;
    rdfs:range <urn:example:class:Buyer> .
<urn:example:class:Buyer/ObjectProperty/signs> a owl:ObjectProperty ;
    rdfs:label "SIGNS" ;
    rdfs:domain <urn:example:class:Buyer> ;
    rdfs:range <urn:example:class:Contract> .
# No domain or range: a relationship type, no pattern.
<urn:example:class:Vendor/ObjectProperty/related_to> a owl:ObjectProperty ;
    rdfs:label "RELATED_TO" .
# A datatype property: no relationship type.
<urn:example:class:Contract/DatatypeProperty/amount> a owl:DatatypeProperty ;
    rdfs:label "amount" ;
    rdfs:domain <urn:example:class:Contract> ;
    rdfs:range xsd:decimal .
"""


def _config(path: Path, mode: str = "align", **options: object) -> Config:
    """The recipe's configuration."""
    return Config.model_validate(
        {
            "processing": {
                "graph_extraction": {
                    "schema_source": {
                        "kind": "owl",
                        "path": str(path),
                        "options": options,
                    },
                    "schema_mode": mode,
                }
            }
        }
    )


@requires_ontology
@pytest.mark.parametrize("mode", ["align", "strict"])
def test_an_exported_version_maps_as_written(tmp_path: Path, mode: str) -> None:
    path = tmp_path / "ontology" / "v3.ttl"
    path.parent.mkdir()
    path.write_text(_VERSION, encoding="utf-8")
    extraction = resolve_extraction_schema(_config(path, mode)).processing
    schema = extraction.graph_extraction.extraction_schema()
    assert extraction.graph_extraction.schema_mode == mode
    assert sorted(t.label for t in schema.entity_types) == [
        "BUYER",
        "CONTRACT",
        "VENDOR",
    ]
    vendor = schema.entity_type("VENDOR")
    assert vendor is not None and vendor.iri == "urn:example:class:Vendor"
    assert sorted(t.label for t in schema.relationship_types) == [
        "RELATED_TO",
        "SIGNS",
        "SUPPLIES",
    ]
    assert sorted(str(p) for p in schema.relationship_patterns) == [
        "BUYER -SIGNS-> CONTRACT",
        "VENDOR -SUPPLIES-> BUYER",
    ]


@requires_ontology
def test_a_version_over_the_cap_is_refused_then_narrowed(tmp_path: Path) -> None:
    # 70 classes under two roots: over max_entity_types (64).
    classes = "".join(
        f"<urn:example:class:{root}{i}> a owl:Class ; "
        f"rdfs:subClassOf <urn:example:class:{root}> .\n"
        for root in ("Party", "Asset")
        for i in range(35)
    )
    roots = "".join(
        f"<urn:example:class:{root}> a owl:Class .\n" for root in ("Party", "Asset")
    )
    path = tmp_path / "large.ttl"
    path.write_text(_HEAD + roots + classes, encoding="utf-8")
    with pytest.raises(SchemaSourceError, match="max_entity_types"):
        resolve_extraction_schema(_config(path))
    # One root and its subclasses, or the top levels only.
    narrowed = resolve_extraction_schema(
        _config(path, classes=["urn:example:class:Party"])
    ).processing.graph_extraction.extraction_schema()
    assert len(narrowed.entity_types) == 36
    top = resolve_extraction_schema(
        _config(path, max_depth=0)
    ).processing.graph_extraction.extraction_schema()
    assert sorted(t.label for t in top.entity_types) == ["ASSET", "PARTY"]
