# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""The GraphML export stays well-formed XML whatever text the graph holds, and
links a community to its parent."""

from __future__ import annotations

import io
import xml.etree.ElementTree as ET

import pytest

from unified_kg_rag.application.storage.inspection import _GraphML
from unified_kg_rag.domain.models import SectionType

pytestmark = pytest.mark.unit

_NS = {"g": "http://graphml.graphdrawing.org/xmlns"}


def _export(*items: tuple[SectionType, dict]) -> ET.Element:
    out = io.StringIO()
    writer = _GraphML(out)
    writer.start()
    for kind, item in items:
        writer.item(kind, item, ["contracts/a.txt"])
    writer.end()
    return ET.fromstring(
        out.getvalue().encode()
    )  # nosec B314 - the export just written


def test_control_characters_xml_forbids_are_replaced() -> None:
    # A form feed (pdftotext's page break) in a name, NUL and an escape in a
    # description, a vertical tab in an id: XML 1.0 allows none of them.
    root = _export(
        (
            SectionType.ENTITY,
            {
                "id": "e\x0b1",
                "name": "Vendor\x0cBuyer",
                "type": "ORGANIZATION",
                "description": "page one\x00\x1b page two\ttab\nline <&>",
            },
        ),
        (
            SectionType.RELATIONSHIP,
            {
                "id": "r1",
                "source_id": "e\x0b1",
                "target_id": "e2",
                "type": "SUPPLIES",
                "description": "ships\x0c",
            },
        ),
    )
    node = root.find("g:graph/g:node", _NS)
    assert node is not None and node.get("id") == "e�1"
    values = {d.get("key"): d.text for d in node.findall("g:data", _NS)}
    assert values["n_name"] == "Vendor�Buyer"
    # Tab, line feed and markup characters are kept (escaped).
    assert values["n_description"] == "page one�� page two\ttab\nline <&>"
    edge = root.find("g:graph/g:edge", _NS)
    assert edge is not None and edge.get("source") == "e�1"
    assert {d.get("key"): d.text for d in edge.findall("g:data", _NS)}[
        "e_description"
    ] == "ships�"


def test_plain_text_is_written_as_given() -> None:
    root = _export(
        (SectionType.ENTITY, {"id": "e1", "name": "창고 Depot", "type": "LOCATION"})
    )
    node = root.find("g:graph/g:node", _NS)
    assert node is not None
    names = [d.text for d in node.findall("g:data", _NS) if d.get("key") == "n_name"]
    assert names == ["창고 Depot"]


def test_a_community_links_to_its_parent_by_one_parent_of_edge() -> None:
    # docs/guides/inspect.md: a community links to its parent by a parent_of
    # edge; a root (no parent, or an empty one) has none.
    root = _export(
        (
            SectionType.COMMUNITY,
            {"id": "r0", "community_id": "c0", "level": 0, "name": "Root"},
        ),
        (
            SectionType.COMMUNITY,
            {
                "id": "r1",
                "community_id": "c1",
                "level": 1,
                "name": "Child",
                "parent_community_id": "c0",
            },
        ),
        (
            SectionType.COMMUNITY,
            {
                "id": "r2",
                "community_id": "c2",
                "level": 0,
                "name": "Other root",
                "parent_community_id": "",
            },
        ),
    )
    nodes = [n.get("id") for n in root.findall("g:graph/g:node", _NS)]
    assert nodes == ["community:c0", "community:c1", "community:c2"]
    edges = [
        (
            e.get("source"),
            e.get("target"),
            {d.get("key"): d.text for d in e.findall("g:data", _NS)},
        )
        for e in root.findall("g:graph/g:edge", _NS)
    ]
    assert edges == [("community:c0", "community:c1", {"e_type": "parent_of"})]
