# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""After an incremental run no item of a store holds text the corpus lost,
on the store backends with retrievers (``backend: local``: the embedded
stores, and with ``LOCAL_STORES=1`` Gremlin Server and OpenSearch; no AWS).

The community report answers are the records this is about: no text unit
names them, and each quotes the members its input held, so one whose report
was deleted, written again or replaced by a delta's keeps removed text.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pytest

from tests.fixtures.store_backends import (
    RETRIEVERS,
    StoreHarness,
    backends,
    open_harness,
)
from tests.integration import test_embedded_e2e as e2e
from tests.integration import test_outdated_reports as reports
from tests.integration.test_embedded_e2e import no_aws  # noqa: F401
from unified_kg_rag.adapters.storage.opensearch_indexer import OpenSearchIndexer
from unified_kg_rag.application.storage.indexing_manager import IndexingManager
from unified_kg_rag.application.storage.removal import TextUnitRemoval
from unified_kg_rag.domain.ingestion.cache_keys import community_report_fingerprint
from unified_kg_rag.domain.models import Config, PipelineStageStatus
from unified_kg_rag.ports.indexer import IndexingStats

pytestmark = [pytest.mark.integration, pytest.mark.usefixtures("no_aws")]

_A, _B, _C = reports._GROUPS["A"], reports._GROUPS["B"], reports._GROUPS["C"]
# Acacia is in a.txt only, in a community b.txt states too; d.txt's
# community is stated by no other document.
_FILES = {
    "a.txt": reports._triangle("A") + f"{_A[0]} works with {_B[0]}. ",
    "b.txt": f"{_A[0]} works with {_A[1]}. " + reports._triangle("B"),
    "c.txt": reports._triangle("C") + f"{_C[0]} works with {_B[1]}. ",
    "d.txt": reports._triangle("D"),
}


@pytest.fixture(params=backends(RETRIEVERS))
def store_harness(
    request: pytest.FixtureRequest, tmp_path: Path
) -> Iterator[StoreHarness]:
    yield from open_harness(request.param, tmp_path / "harness")


def _holders(config: Config, providers: Any, word: str) -> set[str]:
    """Where the stores hold ``word``: the vector store's index prefixes
    (the extraction store's and the summary tree's included) and the
    graph's kinds."""
    vectors = providers.build_vector_indexer()
    graph = providers.build_graph_indexer()
    found: dict[str, Any] = {}
    try:
        settings = config.indexing.opensearch
        for name in type(settings).model_fields:
            if not name.endswith("_index_prefix"):
                continue
            alias = vectors._get_name(getattr(settings, name), "default")
            if vectors.opensearch_client.get_index_name_by_alias(alias):
                body = {"size": 1000, "query": {"match_all": {}}}
                found[name] = vectors.opensearch_client.search(index=alias, body=body)
        ids = sorted(i for i, _ in graph.read_entity_names(suffix="default"))
        found["entities"] = graph.read_entities(ids, suffix="default")
        found["edges"] = graph.read_relationships(
            graph.find_incident_relationship_ids(ids, suffix="default"), "default"
        )
        units = sorted(reports._unit_ids(config, providers))
        communities = graph.find_ids_citing(units, suffix="default", communities=True)
        found["communities"] = graph.read_communities(
            sorted(communities or ()), suffix="default"
        )
    finally:
        vectors.close()
        graph.close()
    assert "extraction_records_index_prefix" in found
    return {name for name, items in found.items() if word in str(items)}


def _answers(config: Config, providers: Any) -> tuple[set[str], set[str]]:
    """The stored report answers' keys, and those the stored reports name."""
    vectors = providers.build_vector_indexer()
    try:
        prefix = f"{community_report_fingerprint(config)}:"
        stored = vectors.extraction_record_keys([prefix], "default")
    finally:
        vectors.close()
    named = {
        report["attributes"].get("report_record")
        for report in reports._reports(config, providers).values()
    }
    return stored, {key for key in named if key and key.startswith(prefix)}


class _Killed(BaseException):
    """The process died: not an ``Exception``, which the stages catch."""


def _run(config: Config, providers: Any, source: Path, run: Path) -> None:
    context = e2e._ingest(config, providers, source, run)
    assert context.status is PipelineStageStatus.COMPLETED, e2e._errors(context)


@pytest.mark.timeout(600)
def test_no_store_holds_text_the_corpus_lost(
    tmp_path: Path, store_harness: StoreHarness
) -> None:
    # Regression: the answers of the reports a removal deleted or flagged,
    # kept by a full build or a refresh, stayed in the extraction store until
    # the next full build: text of a deleted document with them.
    config, providers, source = reports._forest(tmp_path, store_harness, dict(_FILES))
    assert _holders(config, providers, "Acacia") >= {
        "extraction_records_index_prefix",
        "community_reports_index_prefix",
        "communities",
    }

    def step(number: int, change: Callable[[], Any], *gone: str) -> None:
        change()
        _run(config, providers, source, tmp_path / f"step{number}")
        held = {word: _holders(config, providers, word) for word in gone}
        assert held == dict.fromkeys(gone, set()), f"step {number}"
        stored, named = _answers(config, providers)
        assert stored == named, f"step {number}"
        assert named, f"step {number}"

    def edit() -> None:
        text = _FILES["c.txt"].replace("Chestnut", "Cherry")
        (source / "c.txt").write_text(text, encoding="utf-8")

    step(1, edit, "Chestnut")
    step(2, lambda: (source / "b.txt").rename(source / "moved.txt"))
    # A rename states the same text: the reports over it are still held.
    assert "extraction_records_index_prefix" in _holders(config, providers, "Baobab")
    step(3, (source / "a.txt").unlink, "Acacia")
    step(4, (source / "d.txt").unlink, "Acacia", "Damson", "Deodar")


@pytest.mark.timeout(600)
def test_an_answer_a_delta_replaced_goes_with_the_text(
    tmp_path: Path, store_harness: StoreHarness
) -> None:
    # A delta that states a stored community again writes its report over the
    # stored one, which named the full build's answer: no report names it when
    # the text goes.
    config, providers, source = reports._forest(tmp_path, store_harness, dict(_FILES))
    (source / "e.txt").write_text(_FILES["d.txt"], encoding="utf-8")
    _run(config, providers, source, tmp_path / "restated")
    stored, named = _answers(config, providers)
    assert stored > named

    (source / "d.txt").unlink()
    (source / "e.txt").unlink()
    _run(config, providers, source, tmp_path / "deleted")

    assert _holders(config, providers, "Damson") == set()
    stored, named = _answers(config, providers)
    assert stored == named


@pytest.mark.timeout(600)
def test_an_answer_goes_once_its_report_is_written_again(
    tmp_path: Path, store_harness: StoreHarness, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The refresh fails: the flagged report still states the removed text and
    # names its answer. The run that writes it again removes nothing itself.
    config, providers, source = reports._forest(tmp_path, store_harness, dict(_FILES))
    answer = reports._PairModel.__call__

    def failing(self: Any, system: str, human: str) -> str:
        if "community analysis" in system:
            return "no report"
        return answer(self, system, human)

    (source / "a.txt").unlink()
    with monkeypatch.context() as patched:
        patched.setattr(reports._PairModel, "__call__", failing)
        _run(config, providers, source, tmp_path / "failed")
    assert _holders(config, providers, "Acacia") == {
        "extraction_records_index_prefix",
        "community_reports_index_prefix",
    }

    _run(config, providers, source, tmp_path / "refreshed")
    assert _holders(config, providers, "Acacia") == set()


@pytest.mark.timeout(600)
def test_an_answer_of_earlier_report_settings_goes_too(
    tmp_path: Path, store_harness: StoreHarness
) -> None:
    # The run's settings key other answers than the one the report names.
    config, providers, source = reports._forest(tmp_path, store_harness, dict(_FILES))
    before = community_report_fingerprint(config)
    config.models.roles.community_report = "synthetic-llm-2"
    assert community_report_fingerprint(config) != before

    (source / "a.txt").unlink()
    _run(config, providers, source, tmp_path / "deleted")

    assert _holders(config, providers, "Acacia") == set()


@pytest.mark.timeout(600)
@pytest.mark.parametrize("new_settings", [False, True])
@pytest.mark.parametrize("stopped", ["killed twice", "refused"])
def test_a_stopped_removal_s_successor_deletes_the_answers(
    tmp_path: Path,
    store_harness: StoreHarness,
    monkeypatch: pytest.MonkeyPatch,
    stopped: str,
    new_settings: bool,
) -> None:
    # Killed as its deletes begin and, taken over, once its removal is done
    # and its writes begin; or the text-unit index refuses its deletes. The
    # first attempt may have taken the removed units out of the reports'
    # lineage: under other report settings only its note names the answers.
    config, providers, source = reports._forest(tmp_path, store_harness, dict(_FILES))
    if new_settings:
        config.models.roles.community_report = "synthetic-llm-2"
    for name in ("a.txt", "d.txt"):
        (source / name).unlink()

    def killed(*_: Any, **__: Any) -> None:
        raise _Killed

    if stopped == "refused":
        delete = OpenSearchIndexer.delete_by_id
        text_units = config.indexing.opensearch.text_units_index_prefix

        def refused(self: Any, ids: list[str], prefix: str, suffix: str) -> Any:
            if prefix != text_units:
                return delete(self, ids, prefix, suffix)
            stats = IndexingStats(total_items=len(ids))
            stats.add_error("index write blocked", len(ids))
            return stats

        with monkeypatch.context() as patched:
            patched.setattr(OpenSearchIndexer, "delete_by_id", refused)
            first = e2e._ingest(config, providers, source, tmp_path / "refused")
        assert first.status is PipelineStageStatus.FAILED
    else:
        for target, method in (
            (TextUnitRemoval, "delete_documents"),
            (IndexingManager, "index_delta"),
        ):
            with monkeypatch.context() as patched:
                patched.setattr(target, method, killed)
                with pytest.raises(_Killed):
                    e2e._ingest(config, providers, source, tmp_path / method)
    assert "extraction_records_index_prefix" in _holders(config, providers, "Acacia")

    _run(config, providers, source, tmp_path / "finished")

    for word in ("Acacia", "Damson"):
        assert _holders(config, providers, word) == set()
    stored, named = _answers(config, providers)
    assert stored == named
