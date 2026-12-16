# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""The ``SummaryTreeStore`` contract on every vector backend
that keeps one (docs/design.md#65-raptor-summary-tree-raptor-tree-opt-in): the embedded SQLite engine, the
OpenSearch container (``LOCAL_STORES=1``) and a custom backend that
``UKR_TEST_BACKEND`` names, skipped when its store leaves the port at its
default; the fake keeps none and says so. The alias swap, the failure
injections and the analyzer mapping are OpenSearch-protocol internals
(``INDEX_ADMIN``), the retrieval cases need the backend's retrievers
(``RETRIEVERS``).

Leaf paging is complete, ordered and leaves the seed graphs' units out; a
tree is written whole and swapped in at once, with its record; a failed
write keeps the old tree; summaries citing removed text go with every node
above them; stored summary vectors are reused; the build record gains the
summary tree.
"""

from __future__ import annotations

from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

from tests.fixtures.store_backends import (
    BACKENDS,
    INDEX_ADMIN,
    RETRIEVERS,
    StoreHarness,
    backends,
    open_harness,
)
from unified_kg_rag.domain.ingestion.cache_keys import extraction_settings
from unified_kg_rag.domain.ingestion.seed_graph import seed_unit_id
from unified_kg_rag.domain.models import (
    IndexArtifact,
    IndexBuildRecord,
    Methodology,
    SummaryNode,
    TextUnit,
)
from unified_kg_rag.ports.indexer import BuildRecordStore, SummaryTreeStore
from unified_kg_rag.shared.exceptions import NamespaceLeaseError

pytestmark = pytest.mark.integration


@pytest.fixture(params=[p for p in BACKENDS if p.values[0] != "fake"])
def harness(request: pytest.FixtureRequest, tmp_path: Path) -> Iterator[StoreHarness]:
    for harness in open_harness(request.param, tmp_path):
        harness.needs_port(SummaryTreeStore)
        yield harness


def _units(n: int, suffix: str | None = None) -> list[TextUnit]:
    attributes = {"file_name": "doc.txt", "filters": {"category": "logistics"}}
    if suffix:
        attributes["index"] = suffix
    return [
        TextUnit(
            id=f"u{i:03d}",
            text=f"Depot {i} stores widgets for Vendor",
            n_tokens=7,
            attributes=dict(attributes),
        )
        for i in range(n)
    ]


def _node(
    node_id: str, level: int, children: list[str], units: list[str], **kw: Any
) -> SummaryNode:
    return SummaryNode(
        id=node_id,
        level=level,
        text=kw.pop("text", f"Summary {node_id} of the depots"),
        child_ids=children,
        text_unit_ids=units,
        n_leaves=len(units),
        n_tokens=5,
        language="English",
        input_key=f"key-{node_id}",
        attributes={"filters": {"category": "logistics"}},
        **kw,
    )


def _tree(harness: StoreHarness, nodes: list[SummaryNode], suffix: str | None = None):
    # The writes every tree test makes; a test needs the reads it asserts.
    harness.needs("embed_summary_texts", "write_summary_tree")
    indexer = harness.vector_indexer
    vectors = indexer.embed_summary_texts([n.text for n in nodes], suffix)
    assert vectors is not None and all(v is not None for v in vectors)
    record = {"pipeline_id": "run-1", "leaf_digest": "d", "fingerprint": "f"}
    stats = indexer.write_summary_tree(
        nodes, {n.id: v for n, v in zip(nodes, vectors, strict=True)}, suffix, record
    )
    assert stats.failed_items == 0, stats.errors
    return stats


def test_text_units_are_paged_in_id_order_without_seed_units(
    harness: StoreHarness,
) -> None:
    harness.needs("scan_text_unit_pages")
    indexer = harness.vector_indexer
    seed = TextUnit(id=seed_unit_id("seed-doc", 1), text="seed statement")
    stats = indexer.index_text_units([*_units(25), seed])
    assert stats.failed_items == 0, stats.errors

    pages = indexer.scan_text_unit_pages(
        None, fields=["text", "text_embedding", "attributes"], page_size=7
    )
    assert pages is not None
    listed = list(pages)
    rows = [row for page in listed for row in page]

    assert all(len(page) <= 7 for page in listed)
    assert [r["id"] for r in rows] == [f"u{i:03d}" for i in range(25)]
    assert all(
        len(r["text_embedding"]) == harness.embedding_factory.dimensions for r in rows
    )
    assert rows[0]["attributes"]["filters"] == {"category": "logistics"}
    # Another suffix has none.
    empty = indexer.scan_text_unit_pages(harness.suffix("empty"), fields=["text"])
    assert empty is not None and list(empty) == []


def test_text_units_are_read_by_id_with_float32_vectors(
    harness: StoreHarness,
) -> None:
    import numpy as np

    harness.needs("read_text_unit_fields")
    indexer = harness.vector_indexer
    stats = indexer.index_text_units(_units(5))
    assert stats.failed_items == 0, stats.errors

    rows = indexer.read_text_unit_fields(
        ["u003", "u001", "missing"],
        None,
        fields=["text", "text_embedding", "n_tokens", "attributes"],
    )

    assert rows is not None
    by_id = {r["id"]: r for r in rows}
    assert set(by_id) == {"u001", "u003"}
    vector = by_id["u001"]["text_embedding"]
    assert isinstance(vector, np.ndarray) and vector.dtype == np.float32
    assert vector.size == harness.embedding_factory.dimensions
    assert by_id["u003"]["text"] == "Depot 3 stores widgets for Vendor"
    assert by_id["u003"]["attributes"]["filters"] == {"category": "logistics"}
    assert (
        indexer.read_text_unit_fields(
            ["u001"], harness.suffix("empty"), fields=["text"]
        )
        == []
    )


def test_a_tree_is_written_whole_with_its_record_and_swapped_in(
    harness: StoreHarness,
) -> None:
    harness.needs("read_summary_tree_record", "read_summary_nodes")
    indexer = harness.vector_indexer
    indexer.index_text_units(_units(4))
    first = [_node("n1", 1, ["u000", "u001"], ["u000", "u001"])]
    _tree(harness, first)
    assert indexer.read_summary_tree_record(None)["pipeline_id"] == "run-1"
    assert [n["id"] for n in indexer.read_summary_nodes(None, fields=["level"])] == [
        "n1"
    ]

    second = [
        _node("n2", 1, ["u000", "u001"], ["u000", "u001"]),
        _node("n3", 1, ["u002", "u003"], ["u002", "u003"]),
        _node("n4", 2, ["n2", "n3"], ["u000", "u001", "u002", "u003"]),
    ]
    _tree(harness, second)

    nodes = indexer.read_summary_nodes(
        None, fields=["level", "child_ids", "text_unit_ids", "attributes"]
    )
    assert [n["id"] for n in nodes] == ["n2", "n3", "n4"]
    assert nodes[2]["child_ids"] == ["n2", "n3"]
    assert nodes[0]["attributes"]["filters"] == {"category": "logistics"}
    if INDEX_ADMIN not in harness.capabilities:
        return
    # One index behind the alias: the old tree's was deleted.
    client = indexer.opensearch_client
    alias = indexer._get_name(
        indexer.opensearch_config.summary_nodes_index_prefix, None
    )
    assert len(client.get_aliases_by_index(f"{alias}-*")) == 1


@pytest.mark.parametrize("harness", backends(INDEX_ADMIN), indirect=True)
def test_a_failed_write_keeps_the_old_tree(
    harness: StoreHarness, monkeypatch: pytest.MonkeyPatch
) -> None:
    indexer = harness.vector_indexer
    _tree(harness, [_node("n1", 1, ["u000", "u001"], ["u000", "u001"])])

    def refuse(index_name: str, documents: list[dict[str, Any]], refresh: bool = True):
        raise RuntimeError("bulk refused")

    monkeypatch.setattr(indexer.opensearch_client, "bulk_index", refuse)
    vectors = {"n9": [0.1] * harness.embedding_factory.dimensions}
    stats = indexer.write_summary_tree(
        [_node("n9", 1, ["u000", "u002"], ["u000", "u002"])], vectors, None, {}
    )
    monkeypatch.undo()

    assert stats.failed_items == 1
    assert [n["id"] for n in indexer.read_summary_nodes(None, fields=[])] == ["n1"]
    client = indexer.opensearch_client
    alias = indexer._get_name(
        indexer.opensearch_config.summary_nodes_index_prefix, None
    )
    assert len(client.get_aliases_by_index(f"{alias}-*")) == 1


def _index_count(harness: StoreHarness) -> int:
    indexer = harness.vector_indexer
    alias = indexer._get_name(
        indexer.opensearch_config.summary_nodes_index_prefix, None
    )
    return len(indexer.opensearch_client.get_aliases_by_index(f"{alias}-*"))


@pytest.mark.parametrize("harness", backends(INDEX_ADMIN), indirect=True)
@pytest.mark.parametrize("error", [RuntimeError, NamespaceLeaseError])
def test_a_failed_alias_swap_keeps_the_old_tree(
    harness: StoreHarness, monkeypatch: pytest.MonkeyPatch, error: type[Exception]
) -> None:
    # Every node written, then the swap fails: the nodes are failed items
    # and the unswapped index is dropped. A lost lease is raised instead:
    # the run must stop writing.
    indexer = harness.vector_indexer
    _tree(harness, [_node("n1", 1, ["u000", "u001"], ["u000", "u001"])])

    def refuse(*_: Any, **__: Any) -> None:
        raise error("alias swap refused")

    monkeypatch.setattr(indexer, "_update_alias", refuse)
    nodes = [
        _node("n8", 1, ["u000", "u002"], ["u000", "u002"]),
        _node("n9", 1, ["u001", "u003"], ["u001", "u003"]),
    ]
    vectors = {n.id: [0.1] * harness.embedding_factory.dimensions for n in nodes}
    if error is NamespaceLeaseError:
        with pytest.raises(NamespaceLeaseError):
            indexer.write_summary_tree(nodes, vectors, None, {})
        monkeypatch.undo()
        return
    stats = indexer.write_summary_tree(nodes, vectors, None, {})
    monkeypatch.undo()

    assert (stats.failed_items, sorted(stats.failed_ids)) == (2, ["n8", "n9"])
    # Named by its type (the store's text is DEBUG's).
    assert error.__name__ in " ".join(stats.errors)
    assert "alias swap refused" not in " ".join(stats.errors)
    assert [n["id"] for n in indexer.read_summary_nodes(None, fields=[])] == ["n1"]
    assert _index_count(harness) == 1


class _Killed(BaseException):
    """A crash nothing catches (the process was killed)."""


def _alias_indices(harness: StoreHarness, prefix: str, suffix: str | None) -> set[str]:
    indexer = harness.vector_indexer
    alias = indexer._get_name(prefix, suffix)
    # The alias's own indices (``<alias>-*`` matches those of a namespace
    # named "<suffix>-2" too).
    return {
        name
        for name in indexer.opensearch_client.get_aliases_by_index(f"{alias}-*")
        if indexer._index_timestamp(alias, name)
    }


@pytest.mark.parametrize("harness", backends(INDEX_ADMIN), indirect=True)
def test_an_index_a_killed_swap_left_goes_before_the_next_writes(
    harness: StoreHarness, monkeypatch: pytest.MonkeyPatch
) -> None:
    # r13e2e-2: a run killed between the summary tree's alias swap and the
    # cleanup left the previous tree's index; the resumed run found the tree
    # current and wrote none, so the index stayed until the tree was written
    # again. The check every incremental run makes before its writes
    # deletes it, and only the namespace's own (another one's, and the
    # namespace "<suffix>-2" that shares its alias as a prefix, keep theirs).
    indexer = harness.vector_indexer
    prefix = indexer.opensearch_config.summary_nodes_index_prefix
    suffixes = [harness.suffix("tree"), harness.suffix("tree") + "-2"]
    harness.register(suffixes[1])
    reap = type(indexer)._reap_stale_indices

    def killed(*_: Any, **__: Any) -> None:
        raise _Killed("killed before the cleanup")

    for suffix in suffixes:
        indexer.index_text_units(_units(4, suffix))
        _tree(harness, [_node("n1", 1, ["u000"], ["u000"])], suffix)
        monkeypatch.setattr(type(indexer), "_reap_stale_indices", killed)
        with pytest.raises(_Killed):
            _tree(harness, [_node("n2", 1, ["u001"], ["u001"])], suffix)
        monkeypatch.setattr(type(indexer), "_reap_stale_indices", reap)
        # The new tree serves; the old index is left.
        assert [n["id"] for n in indexer.read_summary_nodes(suffix, fields=[])] == [
            "n2"
        ]
        assert len(_alias_indices(harness, prefix, suffix)) == 2

    tree, sibling = suffixes
    live = indexer.opensearch_client.get_index_name_by_alias(
        indexer._get_name(prefix, tree)
    )
    indexer.check_index_settings(tree)
    assert _alias_indices(harness, prefix, tree) == {live}
    assert [n["id"] for n in indexer.read_summary_nodes(tree, fields=[])] == ["n2"]
    assert len(_alias_indices(harness, prefix, sibling)) == 2
    indexer.check_index_settings(sibling)
    assert len(_alias_indices(harness, prefix, sibling)) == 1


def _left_indices(harness: StoreHarness, suffix: str) -> dict[str, str]:
    """A tree of ``suffix`` and, around its live index, the indices other
    runs can leave under its alias (by role: name), the live index included.

    ``older-aliased`` still carries the alias (an add without the removal,
    which ``_update_alias`` without ``remove_pattern`` makes); the others do
    not. Names of both widths: a 14-digit name of the live index's second
    sorts before it, one of the next second after it."""
    indexer = harness.vector_indexer
    client = indexer.opensearch_client
    alias = indexer._get_name(
        indexer.opensearch_config.summary_nodes_index_prefix, suffix
    )
    indexer.index_text_units(_units(2, suffix))
    _tree(harness, [_node("n1", 1, ["u000"], ["u000"])], suffix)
    live = client.get_index_name_by_alias(alias)
    assert live is not None
    ts = indexer._index_timestamp(alias, live)
    assert ts is not None and len(ts) == 17
    names = {
        "live": live,
        "older-aliased": f"{alias}-{int(ts) - 2000:017d}",
        "older": f"{alias}-{int(ts) - 1000:017d}",
        "older-14": f"{alias}-{ts[:14]}",
        "newer": f"{alias}-{int(ts) + 1000:017d}",
        "newer-14": f"{alias}-{int(ts[:14]) + 1:014d}",
    }
    for role, name in names.items():
        if role != "live":
            client.create_index(name, {}, exist_ok=False)
    client.update_alias(alias, names["older-aliased"])
    indexer._forget_aliases()
    assert set(
        _alias_indices(
            harness, indexer.opensearch_config.summary_nodes_index_prefix, suffix
        )
    ) == set(names.values())
    return names


@pytest.mark.parametrize("harness", backends(INDEX_ADMIN), indirect=True)
def test_the_left_index_reaper_deletes_only_older_unaliased_indices(
    harness: StoreHarness,
) -> None:
    # r14diff-3: of the indices under a namespace's alias, the check before
    # an incremental run's writes deletes only those older than the live
    # index that no longer carry the alias. An older one still aliased
    # (the alias on two indices) is live data; a newer unaliased one may be
    # a build in progress. Both are kept, at either name width.
    prefix = harness.vector_indexer.opensearch_config.summary_nodes_index_prefix
    suffix = harness.suffix("reap")
    names = _left_indices(harness, suffix)
    harness.vector_indexer.check_index_settings(suffix)
    kept = {"live", "older-aliased", "newer", "newer-14"}
    assert _alias_indices(harness, prefix, suffix) == {names[r] for r in kept}


@pytest.mark.parametrize("harness", backends(INDEX_ADMIN), indirect=True)
def test_the_left_index_reaper_deletes_nothing_once_the_lease_is_lost(
    harness: StoreHarness, monkeypatch: pytest.MonkeyPatch
) -> None:
    # r14diff-3: the reaper checks the run's write lease before it deletes:
    # a run that lost it leaves every index in place and stops, without
    # sending the delete (the packaged clients would refuse it too, as they
    # check the lease before each write request; a custom one may not).
    from unified_kg_rag.shared.write_fence import (
        install_write_fence,
        remove_write_fence,
    )

    class _Lost:
        def check(self) -> None:
            raise NamespaceLeaseError("lease lost")

        def check_held(self) -> None:
            self.check()

    prefix = harness.vector_indexer.opensearch_config.summary_nodes_index_prefix
    suffix = harness.suffix("reap")
    names = _left_indices(harness, suffix)
    indexer = harness.vector_indexer
    delete = type(indexer)._delete_indices
    sent: list[list[str]] = []

    def deleting(self: Any, index_names: list[str]) -> None:
        sent.append(index_names)
        delete(self, index_names)

    monkeypatch.setattr(type(indexer), "_delete_indices", deleting)
    token = install_write_fence(_Lost())
    try:
        with pytest.raises(NamespaceLeaseError, match="lease lost"):
            indexer.check_index_settings(suffix)
    finally:
        remove_write_fence(token)
    assert not sent
    assert _alias_indices(harness, prefix, suffix) == set(names.values())


def _citing(indexer: Any) -> Any:
    return indexer.delete_summary_nodes_citing(["u000"], "default")


def _outside(indexer: Any) -> Any:
    return indexer.delete_summary_nodes_outside(["u002"], "default")


def _whole(indexer: Any) -> Any:
    return indexer.delete_summary_tree("default")


@pytest.mark.parametrize("harness", backends(INDEX_ADMIN), indirect=True)
@pytest.mark.parametrize(
    ("delete", "read", "named"),
    [
        (_citing, "find_documents", "Deleting stale summary nodes failed"),
        (_outside, "_scan", "Deleting stale summary nodes failed"),
        (_whole, "get_aliases_by_index", "Deleting the summary tree failed"),
    ],
    ids=["citing", "outside", "whole-tree"],
)
@pytest.mark.parametrize("error", [RuntimeError, NamespaceLeaseError])
def test_a_failed_summary_deletion_read_deletes_nothing(
    harness: StoreHarness,
    monkeypatch: pytest.MonkeyPatch,
    delete: Any,
    read: str,
    named: str,
    error: type[Exception],
) -> None:
    # The read that finds what to delete fails: one failed item (the caller
    # keeps its registry rows and retries), the tree as it was; a lost lease
    # is raised.
    indexer = harness.vector_indexer
    _tree(
        harness,
        [
            _node("n1", 1, ["u000", "u001"], ["u000", "u001"]),
            _node("n2", 2, ["n1"], ["u000", "u001"]),
        ],
    )
    target = indexer.opensearch_client if read == "get_aliases_by_index" else indexer
    original = getattr(target, read)

    def fail(*args: Any, **kwargs: Any) -> Any:
        raise error("search timed out")

    monkeypatch.setattr(target, read, fail)
    if error is NamespaceLeaseError:
        with pytest.raises(NamespaceLeaseError):
            delete(indexer)
        monkeypatch.undo()  # the teardown reads the aliases too
        return
    stats = delete(indexer)
    monkeypatch.setattr(target, read, original)

    assert (stats.total_items, stats.failed_items) == (1, 1)
    assert named in " ".join(stats.errors)
    left = {n["id"] for n in indexer.read_summary_nodes(None, fields=[])}
    assert left == {"n1", "n2"}
    assert _index_count(harness) == 1
    # Read again, the deletion goes through.
    assert delete(indexer).failed_items == 0
    assert indexer.read_summary_nodes(None, fields=[]) == []


def test_removed_text_takes_its_summaries_and_every_node_above(
    harness: StoreHarness,
) -> None:
    harness.needs(
        "delete_summary_nodes_citing", "read_summary_nodes", "read_summary_tree_record"
    )
    indexer = harness.vector_indexer
    tenant = harness.suffix("other")
    nodes = [
        _node("n1", 1, ["u000", "u001"], ["u000", "u001"]),
        _node("n2", 1, ["u002", "u003"], ["u002", "u003"]),
        _node("n3", 1, ["u004", "u005"], ["u004", "u005"]),
        _node("n4", 2, ["n1", "n2"], ["u000", "u001", "u002", "u003"]),
        # A capped lineage: found through its child n4.
        _node("n5", 3, ["n4", "n3"], ["u000"], lineage_complete=False),
    ]
    _tree(harness, nodes)
    _tree(harness, [_node("n1", 1, ["u000", "u001"], ["u000", "u001"])], tenant)

    assert not (indexer.read_summary_tree_record(None) or {}).get("pruned")
    # Nothing cites a unit no node holds: the tree is whole.
    assert indexer.delete_summary_nodes_citing(["zzz"], "default").failed_items == 0
    assert not (indexer.read_summary_tree_record(None) or {}).get("pruned")

    stats = indexer.delete_summary_nodes_citing(["u003"], "default")

    assert stats.failed_items == 0, stats.errors
    left = {n["id"] for n in indexer.read_summary_nodes(None, fields=[])}
    assert left == {"n1", "n3"}
    # The record says so (rv25): the same text units written back do not
    # make the tree current.
    record = indexer.read_summary_tree_record(None)
    assert record is not None and record["pruned"] is True
    assert record["leaf_digest"] == "d"
    # Another suffix's tree is untouched.
    assert [n["id"] for n in indexer.read_summary_nodes(tenant, fields=[])] == ["n1"]
    assert not (indexer.read_summary_tree_record(tenant) or {}).get("pruned")


def test_a_full_build_drops_the_summaries_of_text_it_did_not_write(
    harness: StoreHarness,
) -> None:
    harness.needs(
        "delete_summary_nodes_outside", "read_summary_nodes", "read_summary_tree_record"
    )
    indexer = harness.vector_indexer
    _tree(
        harness,
        [
            _node("n1", 1, ["u000", "u001"], ["u000", "u001"]),
            _node("n2", 1, ["u002", "u003"], ["u002", "u003"]),
            _node("n3", 2, ["n1", "n2"], ["u000", "u001", "u002", "u003"]),
        ],
    )

    stats = indexer.delete_summary_nodes_outside(["u000", "u001", "u002"], "default")

    assert stats.failed_items == 0, stats.errors
    assert [n["id"] for n in indexer.read_summary_nodes(None, fields=[])] == ["n1"]
    assert (indexer.read_summary_tree_record(None) or {}).get("pruned") is True


@pytest.mark.parametrize("harness", backends(INDEX_ADMIN), indirect=True)
def test_stored_summary_vectors_are_reused(harness: StoreHarness) -> None:
    indexer = harness.vector_indexer
    _tree(harness, [_node("n1", 1, ["u000", "u001"], ["u000", "u001"], text="kept")])
    calls: list[list[str]] = []
    original = indexer._batch_embed

    def counted(texts: list[str], *args: Any, **kwargs: Any):
        calls.append(list(texts))
        return original(texts, *args, **kwargs)

    indexer._batch_embed = counted
    vectors = indexer.embed_summary_texts(["kept", "new summary"], None)

    assert calls == [["new summary"]]
    assert vectors is not None and all(v is not None for v in vectors)


def test_the_build_record_gains_the_summary_tree(harness: StoreHarness) -> None:
    harness.needs("record_build", "add_build_artifacts", "read_build_record")
    indexer = harness.vector_indexer
    indexer.index_text_units(_units(2), suffixes=["default"])
    record = IndexBuildRecord(
        pipeline_id="run-1",
        mode="full",
        built_at=datetime(2026, 1, 1, tzinfo=UTC),
        documents=1,
        extraction_fingerprint="fp",
        extraction_settings=extraction_settings(harness.config),
    ).with_artifacts([IndexArtifact.TEXT_UNITS])
    indexer.record_build(record, "default")

    assert indexer.add_build_artifacts([IndexArtifact.SUMMARY_TREE], "default")
    stored = indexer.read_build_record("default")
    assert stored["artifacts"] == ["text_units", "summary_tree"]
    assert stored["methodologies"] == [Methodology.RAPTOR.value]
    # Already named: nothing to change.
    assert not indexer.add_build_artifacts([IndexArtifact.SUMMARY_TREE], "default")


def test_a_backend_without_a_tree_says_so() -> None:
    # The port's defaults, as a custom backend inherits them.
    bare: Any = object()
    tree, record = SummaryTreeStore, BuildRecordStore
    assert tree.scan_text_unit_pages(bare, None, fields=["text"]) is None
    assert tree.read_text_unit_fields(bare, ["u"], None, fields=[]) is None
    assert tree.read_summary_nodes(bare, None, fields=[]) is None
    assert tree.embed_summary_texts(bare, ["x"], None) is None
    assert tree.write_summary_tree(bare, [], {}, None, {}).failed_items == 1
    assert tree.delete_summary_nodes_citing(bare, ["u"], "s").total_items == 0
    assert not record.add_build_artifacts(bare, [], None)


def _manager(harness: StoreHarness) -> Any:
    from unified_kg_rag.application.storage.indexing_manager import IndexingManager

    return IndexingManager(
        harness.config,
        vector_indexer=harness.vector_indexer,
        graph_indexer=harness.graph_indexer,
    )


def test_a_removal_deletes_the_summaries_of_removed_text(
    harness: StoreHarness,
) -> None:
    harness.needs("delete_summary_nodes_citing", "read_summary_nodes")
    manager = _manager(harness)
    manager.index_all_data(text_units=_units(4))
    _tree(
        harness,
        [
            _node("n1", 1, ["u000", "u001"], ["u000", "u001"]),
            _node("n2", 1, ["u002", "u003"], ["u002", "u003"]),
            _node("n3", 2, ["n1", "n2"], ["u000", "u001", "u002", "u003"]),
        ],
    )

    results = manager.remove_text_units("default", ["u000"])

    assert not any(s.failed_items for s in results.values()), results
    assert results["vector_summary_nodes_default"].successful_items == 2
    left = harness.vector_indexer.read_summary_nodes(None, fields=[])
    assert [n["id"] for n in left] == ["n2"]


def test_a_full_build_sweeps_the_summaries_of_text_it_no_longer_holds(
    harness: StoreHarness,
) -> None:
    harness.needs("delete_summary_nodes_outside", "read_summary_nodes")
    from unified_kg_rag.domain.models import Methodology

    harness.config.indexing.methodologies = [Methodology.RAPTOR]
    manager = _manager(harness)
    manager.index_all_data(text_units=_units(4))
    _tree(
        harness,
        [
            _node("n1", 1, ["u000", "u001"], ["u000", "u001"]),
            _node("n2", 1, ["u002", "u003"], ["u002", "u003"]),
        ],
    )

    results = manager.index_all_data(text_units=_units(3))

    assert results["vector_summary_nodes_default"].successful_items == 1
    left = harness.vector_indexer.read_summary_nodes(None, fields=[])
    assert [n["id"] for n in left] == ["n1"]
    # Without a tree the build reports nothing about one.
    other = harness.suffix("plain")
    assert "vector_summary_nodes_" + other not in manager.index_all_data(
        text_units=_units(2, other)
    )


def test_a_full_build_without_raptor_deletes_the_tree(harness: StoreHarness) -> None:
    harness.needs(
        "delete_summary_tree", "read_summary_nodes", "read_summary_tree_record"
    )
    from unified_kg_rag.domain.models import Methodology

    harness.config.indexing.methodologies = [Methodology.RAPTOR]
    _manager(harness).index_all_data(text_units=_units(4))
    _tree(harness, [_node("n1", 1, ["u000", "u001"], ["u000", "u001"])])
    assert harness.vector_indexer.read_summary_tree_record(None) is not None

    harness.config.indexing.methodologies = [Methodology.LIGHTRAG]
    results = _manager(harness).index_all_data(text_units=_units(4))

    assert results["vector_summary_nodes_default"].successful_items == 1
    assert harness.vector_indexer.read_summary_nodes(None, fields=[]) == []
    assert harness.vector_indexer.read_summary_tree_record(None) is None


@pytest.mark.parametrize("harness", backends(RETRIEVERS), indirect=True)
def test_the_tree_strategy_holds_the_collapsed_trees_top_five(
    harness: StoreHarness,
) -> None:
    # RAPTOR's collapsed tree (cosine over every node, top_k 10) is a special
    # case of tree's hybrid search: with vector search alone, no rerank, no
    # graph signal and no expansion, tree's top 10 holds the reference's
    # top 5 (docs/design.md#65-raptor-summary-tree-raptor-tree-opt-in).
    import asyncio
    from unittest.mock import MagicMock

    from tests.fixtures.collapsed_tree import collapsed_tree_reference
    from tests.fixtures.fakes.chat_models import ScriptedLLMFactory
    from tests.fixtures.fakes.tokens import WordTokenCounter
    from unified_kg_rag.adapters.providers import Providers
    from unified_kg_rag.adapters.search_strategies.tree_search import (
        TreeSearchStrategy,
    )
    from unified_kg_rag.domain.models import Methodology, SearchQuery, SearchType

    topics = ["widgets", "gadgets", "steel", "money", "containers", "fire"]
    units = [
        TextUnit(
            id=f"u{i:03d}",
            text=f"Depot {i} stores {topics[i % 6]} for Vendor {i % 4}",
            n_tokens=7,
            attributes={"file_name": f"doc{i}.txt"},
        )
        for i in range(24)
    ]
    indexer = harness.vector_indexer
    assert indexer.index_text_units(units).failed_items == 0
    nodes = [
        _node(
            f"n{t}",
            1,
            [u.id for u in units if topics[int(u.id[1:]) % 6] == topic],
            [u.id for u in units if topics[int(u.id[1:]) % 6] == topic],
            text=f"Depots store {topic} for the vendors",
        )
        for t, topic in enumerate(topics)
    ]
    _tree(harness, nodes)
    config = harness.config.model_copy(deep=True)
    config.indexing.methodologies = [Methodology.RAPTOR]
    config.providers.rerank.kind = "none"
    config.search.tree_search.expand_children = 0
    config.search.tree_search.graph_signal = "off"
    question = "Which depot stores steel for the vendors?"

    providers = Providers(
        config,
        boto_session=MagicMock(),
        llm_factory=ScriptedLLMFactory(lambda system, human: ""),
        embedding_factory=harness.embedding_factory,
        token_counter_factory=lambda *_, **__: WordTokenCounter(),
    )

    async def search() -> list[str]:
        retriever = harness.vector_retriever()
        try:
            strategy = TreeSearchStrategy(
                config, {"document": retriever}, providers=providers
            )
            result = await strategy.asearch(
                SearchQuery(query=question, search_type=SearchType.VECTOR, top_k=10)
            )
            return [str(r.source) for r in result.results][:10]
        finally:
            await retriever.aclose()

    ours = asyncio.run(search())
    model = harness.embedding_factory.get_model("m")
    query = model.embed_query(question)
    candidates = [(u.id, model.embed_query(u.text), u.n_tokens or 0) for u in units] + [
        (n.id, model.embed_query(n.text), n.n_tokens) for n in nodes
    ]
    reference = collapsed_tree_reference(query, candidates, top_k=10)
    assert set(reference[:5]) <= set(ours), (reference, ours)


@pytest.mark.parametrize("harness", backends(INDEX_ADMIN), indirect=True)
@pytest.mark.parametrize(
    ("language", "analyzer", "text", "query"),
    [
        ("ko", "nori", "창고는 벤더를 위해 위젯을 보관한다", "창고"),
        ("ja", "cjk", "倉庫はベンダーのためにウィジェットを保管する", "倉庫"),
    ],
)
def test_a_summary_is_analyzed_in_the_index_language(
    harness: StoreHarness, language: str, analyzer: str, text: str, query: str
) -> None:
    from unified_kg_rag.domain.models import RetrieverRole, SearchQuery, SearchType
    from unified_kg_rag.domain.models.config import LanguageCode

    def untranslated(config: Any) -> None:
        config.processing.translation.enabled = False
        config.processing.translation.source_language = LanguageCode(language)
        config.processing.translation.target_language = LanguageCode(language)

    local = harness.derive(untranslated)
    indexer = local.vector_indexer
    mapping = indexer._get_summary_nodes_mapping()["mappings"]["properties"]
    # The configured analyzer: the default map's (``analyzer``), or what a
    # deployment maps instead (the CDK stack maps ko to cjk, without nori).
    opensearch = local.config.indexing.opensearch
    configured = opensearch.language_analyzers.get(
        language, opensearch.default_analyzer
    )
    assert mapping["text"]["analyzer"] == configured
    if harness.kind != "aws":
        assert configured == analyzer
    _tree(local, [_node("n1", 1, ["u000", "u001"], ["u000", "u001"], text=text)])

    (hits,) = local.retrieve(
        RetrieverRole.DOCUMENT,
        SearchQuery(
            query=query,
            search_type=SearchType.LEXICAL,
            index_prefixes=[
                local.config.indexing.opensearch.summary_nodes_index_prefix
            ],
        ),
    )
    assert [h.source for h in hits] == ["n1"]
    assert hits[0].retriever_type == "summary"


@pytest.mark.parametrize("harness", backends(RETRIEVERS), indirect=True)
def test_expanded_passages_keep_the_callers_filters(harness: StoreHarness) -> None:
    # The summary passes the caller's filter; of its passages only those
    # that pass it too are brought, even where others match the query
    # better.
    import asyncio
    from unittest.mock import MagicMock

    from tests.fixtures.fakes.chat_models import ScriptedLLMFactory
    from tests.fixtures.fakes.tokens import WordTokenCounter
    from unified_kg_rag.adapters.providers import Providers
    from unified_kg_rag.adapters.search_strategies.tree_search import (
        TreeSearchStrategy,
    )
    from unified_kg_rag.domain.models import Methodology, SearchQuery

    units = [
        TextUnit(
            id=f"u{i:03d}",
            text=(
                "Depot stores widgets for Vendor every week"
                if i % 2
                else f"Ledger entry {i}"
            ),
            n_tokens=50 if i % 2 else 5,
        )
        for i in range(12)
    ]
    indexer = harness.vector_indexer
    assert indexer.index_text_units(units).failed_items == 0
    ids = [u.id for u in units]
    _tree(harness, [_node("n1", 1, ids, ids, text="Depot stores widgets")])
    config = harness.config.model_copy(deep=True)
    config.indexing.methodologies = [Methodology.RAPTOR]
    config.providers.rerank.kind = "none"
    config.search.tree_search.graph_signal = "off"
    config.search.tree_search.text_top_k = 1
    config.search.tree_search.expand_children = 3

    providers = Providers(
        config,
        boto_session=MagicMock(),
        llm_factory=ScriptedLLMFactory(lambda system, human: ""),
        embedding_factory=harness.embedding_factory,
        token_counter_factory=lambda *_, **__: WordTokenCounter(),
    )

    async def search() -> Any:
        retriever = harness.vector_retriever()
        try:
            strategy = TreeSearchStrategy(
                config, {"document": retriever}, providers=providers
            )
            return await strategy.asearch(
                SearchQuery(
                    query="Which depot stores widgets for Vendor?",
                    filters={"n_tokens": {"lte": 10}},
                )
            )
        finally:
            await retriever.aclose()

    result = asyncio.run(search())
    expanded = [r for r in result.results if (r.metadata or {}).get("expanded_from")]
    assert expanded
    assert all(r.metadata["n_tokens"] == 5 for r in expanded)


@pytest.mark.parametrize("harness", backends(RETRIEVERS), indirect=True)
def test_a_cut_lineage_is_read_from_the_descendants(harness: StoreHarness) -> None:
    # A node over more text units than max_lineage_text_units stores only
    # the first ones (lineage_complete false); its passages are found
    # through its children, down to the nodes whose lineage is whole.
    import asyncio
    from unittest.mock import MagicMock

    from tests.fixtures.fakes.chat_models import ScriptedLLMFactory
    from tests.fixtures.fakes.tokens import WordTokenCounter
    from unified_kg_rag.adapters.providers import Providers
    from unified_kg_rag.adapters.search_strategies.tree_search import (
        TreeSearchStrategy,
    )
    from unified_kg_rag.domain.models import Methodology, SearchQuery

    units = [
        TextUnit(
            id=f"u{i:03d}",
            text=(
                "Depot stores widgets for Vendor every week"
                if i >= 10
                else f"Ledger entry {i}"
            ),
            n_tokens=7 if i >= 10 else 3,
        )
        for i in range(12)
    ]
    indexer = harness.vector_indexer
    assert indexer.index_text_units(units).failed_items == 0
    ids = [u.id for u in units]
    _tree(
        harness,
        [
            _node("na", 1, ids[:6], ids[:6], text="Ledger entries"),
            # Cut: the stored lineage holds none of the widget passages.
            _node(
                "nb",
                1,
                ids[6:],
                ids[6:8],
                text="Ledger totals",
                lineage_complete=False,
            ),
            _node(
                "top",
                2,
                ["na", "nb"],
                ids[:2],
                text="Depot stores widgets for Vendor",
                lineage_complete=False,
            ),
        ],
    )
    config = harness.config.model_copy(deep=True)
    config.indexing.methodologies = [Methodology.RAPTOR]
    config.providers.rerank.kind = "none"
    config.search.tree_search.graph_signal = "off"
    config.search.tree_search.text_top_k = 1
    config.search.tree_search.summary_top_k = 1
    config.search.tree_search.expand_children = 3
    providers = Providers(
        config,
        boto_session=MagicMock(),
        llm_factory=ScriptedLLMFactory(lambda system, human: ""),
        embedding_factory=harness.embedding_factory,
        token_counter_factory=lambda *_, **__: WordTokenCounter(),
    )

    async def search() -> Any:
        retriever = harness.vector_retriever()
        try:
            strategy = TreeSearchStrategy(
                config, {"document": retriever}, providers=providers
            )
            return await strategy.asearch(
                SearchQuery(query="Which depot stores widgets for Vendor?")
            )
        finally:
            await retriever.aclose()

    result = asyncio.run(search())
    expanded = {
        str(r.source): r.metadata["expanded_from"]
        for r in result.results
        if (r.metadata or {}).get("expanded_from")
    }
    # The one summary found is the top; only its cut child's children lead
    # to the widget passage the text search did not return.
    assert [r.source for r in result.results if r.retriever_type == "summary"] == [
        "top"
    ]
    assert expanded.keys() & {"u010", "u011"}, result.results


def test_a_leaf_past_a_nodes_cut_lineage_takes_the_node(harness: StoreHarness) -> None:
    harness.needs(
        "delete_summary_nodes_citing",
        "delete_summary_nodes_outside",
        "read_summary_nodes",
    )
    # A unit placed directly under a higher node (a singleton cluster, or a
    # member of a cluster whose summary failed) can fall past that node's
    # lineage cut: listed in its child_ids, not in its text_unit_ids. Looked
    # up by text_unit_ids only, the node survived the unit's removal and
    # still paraphrased it. The real build, as the reviewer's probe: 201
    # leaves in pairs and the last alone, then one cluster, capped at 100.
    import numpy as np

    from unified_kg_rag.domain.ingestion.summary_tree import (
        Leaf,
        Realized,
        TreeSettings,
        build_tree,
    )

    def partition(vectors: Any, split: Any, keys: list[str]) -> list[list[int]]:
        n = len(keys)
        if all(k.startswith("u") for k in keys):
            pairs = [[i, i + 1] for i in range(0, n - 1, 2)]
            return pairs + ([[n - 1]] if n % 2 else [])
        return [list(range(n))]

    rng = np.random.default_rng(0)
    units = _units(201)
    leaves = [
        Leaf(id=u.id, text=u.text, vector=rng.normal(size=8), n_tokens=5) for u in units
    ]

    def realize(clusters: list[Any]) -> list[Realized]:
        return [
            Realized(
                text="Summary " + "/".join(c.child_ids[:2]),
                vector=rng.normal(size=8),
                n_tokens=3,
                input_key=str(i),
            )
            for i, c in enumerate(clusters)
        ]

    settings = TreeSettings(
        max_lineage_text_units=100, max_cluster_tokens=10**6, min_level_shrink=0.0
    )
    nodes = build_tree(
        leaves,
        settings=settings,
        realize=realize,
        language="English",
        partition=partition,
    ).nodes
    (top,) = [n for n in nodes if n.level == 2]
    assert "u200" in top.child_ids and "u200" not in top.text_unit_ids
    indexer = harness.vector_indexer

    for delete in (
        lambda: indexer.delete_summary_nodes_citing(["u200"], "default"),
        lambda: indexer.delete_summary_nodes_outside(
            [u.id for u in units[:200]], "default"
        ),
    ):
        _tree(harness, nodes)
        assert delete().failed_items == 0
        left = indexer.read_summary_nodes(None, fields=["child_ids"]) or []
        assert [n["id"] for n in left if "u200" in n.get("child_ids", [])] == []
        assert top.id not in {n["id"] for n in left}
        # The pairs' summaries, which hold no removed text, stay.
        assert len(left) == len(nodes) - 1
