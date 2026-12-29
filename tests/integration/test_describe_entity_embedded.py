# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""``run-describe --entity`` on an embedded index: the records the MCP
server's ``kg_get_entity`` and ``kg_neighbors`` return, from the CLI.

Before it, a CLI or library user who wanted "what does the index say about
X" had to run an MCP server."""

from __future__ import annotations

import json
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


def test_the_command_loads_the_chain_only_to_look_an_entity_up(
    index: Index, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    # As in a process of its own: neither name is bound before --entity asks.
    for name in ("GraphRAGChain", "KnowledgeGraphTools"):
        monkeypatch.delitem(vars(run_describe), name, raising=False)
    monkeypatch.setattr(run_describe, "load_cli_config", lambda _args: index.config)
    monkeypatch.setattr(
        run_describe, "build_providers", lambda _config: index.providers
    )
    command = ["run-describe", "--output-format", "json"]
    monkeypatch.setattr(sys, "argv", command)
    assert run_describe.main() == 0
    assert json.loads(capsys.readouterr().out)["exists"] is True
    assert "GraphRAGChain" not in vars(run_describe)
    monkeypatch.setattr(sys, "argv", [*command, "--entity", "Depot"])
    assert run_describe.main() == 0
    found = json.loads(capsys.readouterr().out)
    assert found["match"] == "name"
    assert [record["name"] for record in found["records"]] == ["Depot"]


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
