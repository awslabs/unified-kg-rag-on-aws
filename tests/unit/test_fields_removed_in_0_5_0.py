# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Fields 0.4.0's models had and nothing read: a record that holds one (a
stage cache, a graph vertex, a visualization export) still loads."""

from __future__ import annotations

from typing import Any

import pytest
from pydantic import BaseModel

from unified_kg_rag.adapters.storage.neptune_codec import community_from_vertex
from unified_kg_rag.domain.models import Community, CommunityReport, DocumentDelta

pytestmark = pytest.mark.unit


@pytest.mark.parametrize(
    ("model", "record", "gone"),
    [
        (
            Community,
            {"id": "c", "name": "C", "level": "0", "parent": "", "children": []},
            {"period": "2024"},
        ),
        (
            CommunityReport,
            {"id": "r", "name": "R", "community_id": "c", "summary": "Vendor."},
            {"period": None},
        ),
        (DocumentDelta, {"unchanged": ["a"]}, {"unchanged_suffixes": ["default"]}),
    ],
)
def test_a_record_that_holds_a_removed_field_loads_without_it(
    model: type[BaseModel], record: dict[str, Any], gone: dict[str, Any]
) -> None:
    full = {**model.model_validate(record).model_dump(mode="json"), **gone}
    loaded = model.model_validate(full)
    assert loaded == model.model_validate(record)
    assert not set(gone) & set(loaded.model_dump())


def test_a_community_vertex_with_a_period_is_read_without_it() -> None:
    vertex = {"id": ["c"], "name": ["C"], "level": ["0"], "period": ["2024"]}
    community = community_from_vertex(vertex)
    assert community is not None and community.id == "c"
    assert not hasattr(community, "period")
