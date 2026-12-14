# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""``run-describe --entity`` on an embedded index: the records the MCP
server's ``kg_get_entity`` and ``kg_neighbors`` return, from the CLI.

Before it, a CLI or library user who wanted "what does the index say about
X" had to run an MCP server (imp A10-5)."""

from __future__ import annotations

import sys

import pytest

from tests.integration.test_mcp_embedded import Index
from tests.integration.test_mcp_embedded import index as index  # noqa: F401
from unified_kg_rag.application.cli import run_describe
from unified_kg_rag.application.cli.mcp_tools import KnowledgeGraphTools

pytestmark = pytest.mark.integration


async def test_max_hops_prints_what_kg_neighbors_returns(index: Index) -> None:
    chain = index.chain()
    try:
        tools = KnowledgeGraphTools(chain)
        expected = await tools.neighbors(name="Depot", max_hops=1)
        found = await run_describe.lookup_entity(chain, "Depot", max_hops=1)
        assert found.model_dump(mode="json") == expected.model_dump(mode="json")
        assert found.match == "name" and found.records
        # By its id, the same walk from the same entity.
        assert expected.entity is not None and expected.entity.source_id
        by_id = await run_describe.lookup_entity(
            chain, expected.entity.source_id, max_hops=1
        )
        assert by_id.match == "id"
        assert by_id.model_dump(exclude={"match"}) == found.model_dump(
            exclude={"match"}
        )
    finally:
        await chain.aclose()


async def test_without_max_hops_prints_what_kg_get_entity_returns(
    index: Index,
) -> None:
    chain = index.chain()
    try:
        tools = KnowledgeGraphTools(chain)
        expected = await tools.get_entity(name="Vendor", limit=3)
        found = await run_describe.lookup_entity(chain, "Vendor", limit=3)
        assert found.model_dump(mode="json") == expected.model_dump(mode="json")
        missing = await run_describe.lookup_entity(chain, "Nobody Holdings")
        assert missing.match in {"search", "none"}
    finally:
        await chain.aclose()


@pytest.mark.parametrize(
    "argv",
    [
        ["--max-hops", "1"],
        ["--limit", "3"],
        ["--entity", "Depot", "--output-path", "graph.jsonl"],
        ["--entity", "Depot", "--documents", "failed"],
    ],
)
def test_lookup_flags_go_with_entity_alone(
    argv: list[str], monkeypatch: pytest.MonkeyPatch, tmp_path: object
) -> None:
    monkeypatch.chdir(tmp_path)  # type: ignore[arg-type]
    monkeypatch.setattr(sys, "argv", ["run-describe", *argv])
    with pytest.raises(SystemExit) as stopped:
        run_describe.main()
    assert stopped.value.code == 2
