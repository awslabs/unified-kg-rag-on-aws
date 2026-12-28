# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""A pipeline id run again when the summary tree is its last stage
(``raptor``): after it finished, and after it died in that stage.

The tree is built from what the stores hold, so a resume that only builds it
completes the run only while they hold what the run indexed. Every case ends
in the state of a fresh build of the last run's corpus.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest

from tests.integration import test_embedded_e2e as e2e
from tests.integration import test_raptor_e2e as rt
from tests.integration.test_embedded_e2e import no_aws  # noqa: F401 - fixture
from tests.integration.test_ingestion_stages import _UNREADABLE
from tests.integration.test_name_variant_convergence import _Died, _dying
from unified_kg_rag.adapters.providers import Providers
from unified_kg_rag.adapters.storage.opensearch_indexer import OpenSearchIndexer
from unified_kg_rag.application.ingestion.pipeline import DataIngestionPipeline
from unified_kg_rag.application.ingestion.summary_tree_stage import SummaryTreeStage
from unified_kg_rag.domain.models import (
    Config,
    Constants,
    DocStatus,
    Methodology,
    PipelineConfig,
    PipelineContext,
    PipelineStageStatus,
    PipelineStageType,
)

pytestmark = [pytest.mark.integration, pytest.mark.usefixtures("no_aws")]

WITH_TREE = [Methodology.LIGHTRAG, Methodology.RAPTOR]
# The corpus of the run under test, and the one another run indexes after it:
# a document edited, one removed and one added.
ONE = rt.TOPICS[:6]
TWO = [("Depot", "rents gadgets to Carrier"), *rt.TOPICS[1:5], rt.TOPICS[6]]


def _corpus(root: Path, topics: list[tuple[str, str]]) -> Path:
    source = rt.corpus(root, topics)
    names = {f"{name.lower()}.txt" for name, _ in topics}
    for path in source.iterdir():
        if path.name not in names:
            path.unlink()
    return source


def _run(
    config: Config,
    providers: Providers,
    tmp: Path,
    topics: list[tuple[str, str]],
    pipeline_id: str,
    stages: set[PipelineStageType] | None = None,
) -> PipelineContext:
    source = _corpus(tmp, topics)
    return rt.ingest(config, providers, source, tmp / pipeline_id, stages)


def _pipeline(config: Config, providers: Providers, cache: Path):
    return DataIngestionPipeline(
        config,
        PipelineConfig(
            stages_enabled=dict.fromkeys(PipelineStageType, True),
            local_directory=cache,
        ),
        providers=providers,
    )


def _completed(context: PipelineContext) -> PipelineContext:
    assert context.status is PipelineStageStatus.COMPLETED, e2e._errors(context)
    return context


def _texts(config: Config, providers: Providers) -> list[str]:
    prefix = config.indexing.opensearch.text_units_index_prefix
    return sorted(h["_source"]["text"] for h in e2e._stored(config, providers, prefix))


def _state(config: Config, providers: Providers) -> Any:
    entities = config.indexing.opensearch.entities_index_prefix
    return (
        _texts(config, providers),
        sorted(hit["_id"] for hit in e2e._stored(config, providers, entities)),
        sorted(e2e._entity_names(providers)),
        rt.shape(rt.tree_nodes(providers)),
        (
            e2e._registry(providers)
            if providers.doc_status_enabled
            else "without the registry"
        ),
    )


def _fresh(tmp: Path, methodologies: list[Methodology], registry: bool) -> Any:
    """The state of a fresh build of ``ONE``."""
    config, providers, _, _ = rt.setup(tmp / "fresh", methodologies, registry=registry)
    _completed(_run(config, providers, tmp / "fresh", ONE, "build"))
    return _state(config, providers)


def _resumed_elsewhere(caplog: pytest.LogCaptureFixture) -> list[str]:
    """The warnings of a resume that starts at an earlier stage."""
    return [message for message in caplog.messages if "resuming from" in message]


def _dies_in_the_tree(call: Callable[[], Any]) -> None:
    died = _dying("_execute_core", 1, False, owner=SummaryTreeStage)
    with patch.object(SummaryTreeStage, "_execute_core", died):
        with pytest.raises(_Died):
            call()


@pytest.mark.parametrize("registry", [True, False], ids=["registry", "no-registry"])
@pytest.mark.parametrize(
    ("methodologies", "first", "between", "second"),
    [
        pytest.param(WITH_TREE, "finished", "other", "finished", id="tree-other"),
        pytest.param(WITH_TREE, "died", "other", "finished", id="tree-died-other"),
        pytest.param(WITH_TREE, "finished", "mine", "finished", id="tree-mine"),
        pytest.param(WITH_TREE, "finished", "mine", "died", id="tree-mine-died"),
        pytest.param(WITH_TREE[:1], "finished", "other", "finished", id="other"),
        pytest.param(WITH_TREE[:1], "finished", "mine", "finished", id="mine"),
    ],
)
def test_a_pipeline_id_run_again_restores_its_corpus(
    tmp_path: Path,
    methodologies: list[Methodology],
    first: str,
    between: str,
    second: str,
    registry: bool,
) -> None:
    # Regression: with the summary tree on, the last run built the tree alone
    # over what the run between them indexed (another id's, or an earlier one
    # of its own id) and reported its own corpus completed.
    config, providers, _, _ = rt.setup(tmp_path, methodologies, registry=registry)
    for how, topics, pipeline_id in ((first, ONE, "mine"), (second, TWO, between)):
        if how == "died":
            _dies_in_the_tree(
                lambda topics=topics, pipeline_id=pipeline_id: _run(
                    config, providers, tmp_path, topics, pipeline_id
                )
            )
        else:
            _completed(_run(config, providers, tmp_path, topics, pipeline_id))
    fresh = _fresh(tmp_path, methodologies, registry)
    assert _texts(config, providers) != fresh[0]

    _completed(_run(config, providers, tmp_path, ONE, "mine"))

    assert _state(config, providers) == fresh


@pytest.mark.parametrize("registry", [True, False], ids=["registry", "no-registry"])
@pytest.mark.parametrize(
    "methodologies", [WITH_TREE, WITH_TREE[:1]], ids=["tree", "no-tree"]
)
def test_a_finished_run_again_writes_what_a_store_lost(
    tmp_path: Path, methodologies: list[Methodology], registry: bool
) -> None:
    # Its documents are indexed again whatever its last stage is: nothing the
    # run reads tells that the graph store was emptied (replaced, say).
    config, providers, _, _ = rt.setup(tmp_path, methodologies, registry=registry)
    _completed(_run(config, providers, tmp_path, ONE, "mine"))
    built = _state(config, providers)
    graph = providers.build_graph_indexer()
    try:
        graph.clear([Constants.DEFAULT_SUFFIX.value])
    finally:
        graph.close()
    assert not e2e._entity_names(providers)

    _completed(_run(config, providers, tmp_path, ONE, "mine"))

    assert _state(config, providers) == built


def _embedded(server: Any, monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """The texts embedded from now on."""
    texts: list[str] = []
    embed = server.embedder.embed_documents

    def recorded(given: list[str]) -> list[list[float]]:
        texts.extend(given)
        return embed(given)

    monkeypatch.setattr(server.embedder, "embed_documents", recorded)
    return texts


@pytest.mark.parametrize("registry", [True, False], ids=["registry", "no-registry"])
def test_a_run_that_died_in_the_tree_builds_only_the_tree(
    tmp_path: Path,
    registry: bool,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    config, providers, server, _ = rt.setup(tmp_path, WITH_TREE, registry=registry)
    _dies_in_the_tree(lambda: _run(config, providers, tmp_path, ONE, "mine"))
    embedded = _embedded(server, monkeypatch)
    caplog.clear()

    _completed(_run(config, providers, tmp_path, ONE, "mine"))

    # What it indexed is not written, nor embedded, again.
    assert any(text.startswith("Summary: ") for text in embedded)
    assert not set(embedded) & set(_texts(config, providers))
    assert not _resumed_elsewhere(caplog)
    assert _state(config, providers) == _fresh(tmp_path, WITH_TREE, registry)


def test_another_scopes_run_does_not_make_a_run_index_again(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    # The registry tells that it changed no document of this run's corpus.
    config, providers, server, _ = rt.setup(tmp_path, WITH_TREE)
    _dies_in_the_tree(lambda: _run(config, providers, tmp_path, ONE, "mine"))
    parsing = config.processing.document_parsing
    scope, parsing.source_scope = parsing.source_scope, "annex"
    annex = [("Harbor", "ships steel for Carrier")]
    _completed(_run(config, providers, tmp_path / "annex", annex, "other"))
    parsing.source_scope = scope
    assert rt.record(providers)["pipeline_id"] == "other"
    held = _state(config, providers)
    embedded = _embedded(server, monkeypatch)
    caplog.clear()

    _completed(_run(config, providers, tmp_path, ONE, "mine"))

    assert not set(embedded) & set(_texts(config, providers))
    assert not _resumed_elsewhere(caplog)
    assert _state(config, providers) == held


def test_a_run_with_nothing_to_index_that_died_in_the_tree_builds_only_the_tree(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    # It wrote no build record: the namespace's is the earlier run's.
    config, providers, _, _ = rt.setup(tmp_path, WITH_TREE[:1])
    _completed(_run(config, providers, tmp_path, ONE, "first"))
    config.indexing.methodologies = WITH_TREE
    _dies_in_the_tree(lambda: _run(config, providers, tmp_path, ONE, "adds-the-tree"))
    caplog.clear()
    _completed(_run(config, providers, tmp_path, ONE, "adds-the-tree"))
    assert not _resumed_elsewhere(caplog)
    assert _state(config, providers) == _fresh(tmp_path, WITH_TREE, True)


def test_an_indexing_phase_that_died_in_the_tree_builds_only_the_tree(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    # An earlier phase failed on a document. The indexing phase recorded it
    # FAILED: that is no failed write, and indexing again would be refused
    # (only the phase that failed on it can retry it).
    config, providers, _, calls = rt.setup(tmp_path, WITH_TREE)
    last = {PipelineStageType.INDEXING, PipelineStageType.SUMMARY_TREE}
    topics = [*ONE, ("Kiosk", _UNREADABLE)]
    _completed(
        _run(config, providers, tmp_path, topics, "mine", set(PipelineStageType) - last)
    )
    _dies_in_the_tree(lambda: _run(config, providers, tmp_path, topics, "mine", last))
    assert e2e._registry(providers)["kiosk.txt"] is DocStatus.FAILED
    before = Counter(calls.kinds)
    caplog.clear()

    _completed(_run(config, providers, tmp_path, topics, "mine", last))

    assert set(calls.since(before)) == {"summary"}
    assert not _resumed_elsewhere(caplog)
    assert rt.tree_nodes(providers)


def test_a_phase_of_the_tree_alone_builds_it_over_what_the_stores_hold(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    # `--enabled-stages summary_tree`, again after it died: it indexes
    # nothing, so what another run changed since is no reason to refuse it.
    config, providers, _, _ = rt.setup(tmp_path, WITH_TREE)
    tree = {PipelineStageType.SUMMARY_TREE}
    _completed(
        _run(config, providers, tmp_path, ONE, "mine", set(PipelineStageType) - tree)
    )
    _dies_in_the_tree(lambda: _run(config, providers, tmp_path, ONE, "mine", tree))
    _completed(_run(config, providers, tmp_path, TWO, "other"))
    held = _state(config, providers)
    caplog.clear()

    _completed(_run(config, providers, tmp_path, ONE, "mine", tree))

    assert not _resumed_elsewhere(caplog)
    assert _state(config, providers) == held


def test_an_explicit_resume_at_the_tree_is_kept(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    # `--resume-from-stage summary_tree` asks for the tree over what the
    # stores hold, whichever run indexed it.
    config, providers, _, _ = rt.setup(tmp_path, WITH_TREE)
    _completed(_run(config, providers, tmp_path, ONE, "mine"))
    _completed(_run(config, providers, tmp_path, TWO, "other"))
    held = _state(config, providers)
    source = _corpus(tmp_path, ONE)
    caplog.clear()
    pipeline = _pipeline(config, providers, tmp_path / "mine")
    try:
        context = pipeline.run(
            source, pipeline_id="mine", resume_from_stage="summary_tree"
        )
    finally:
        pipeline.close()
    _completed(context)
    assert not _resumed_elsewhere(caplog)
    assert _state(config, providers) == held


def test_a_run_that_died_in_the_tree_indexes_again_over_a_run_that_died(
    tmp_path: Path,
) -> None:
    # The other run died before it recorded a build: only the registry (its
    # PENDING records) tells that it changed the stores.
    config, providers, _, _ = rt.setup(tmp_path, WITH_TREE)
    _dies_in_the_tree(lambda: _run(config, providers, tmp_path, ONE, "mine"))
    died = _dying("upsert_text_units", 1, True, owner=OpenSearchIndexer)
    with patch.object(OpenSearchIndexer, "upsert_text_units", died):
        with pytest.raises(_Died):
            _run(config, providers, tmp_path, TWO, "other")
    assert rt.record(providers)["pipeline_id"] == "mine"

    _completed(_run(config, providers, tmp_path, ONE, "mine"))

    assert _state(config, providers) == _fresh(tmp_path, WITH_TREE, True)


def _refusing(method: str, refused: Callable[[Any], bool]) -> Callable[..., Any]:
    """``OpenSearchIndexer.<method>`` that fails to write some of its items."""
    write = getattr(OpenSearchIndexer, method)

    def refusing(self: OpenSearchIndexer, items: Any, *args: Any, **kwargs: Any) -> Any:
        ids = [item.id for item in items if refused(item)]
        kept = [item for item in items if item.id not in ids]
        stats = write(self, kept, *args, **kwargs)
        stats.total_items += len(ids)
        stats.add_error("store down", count=len(ids), ids=ids)
        return stats

    return refusing


@pytest.mark.parametrize("last", ["finished", "died in the tree"])
@pytest.mark.parametrize(
    ("method", "refused", "status"),
    [
        pytest.param(
            "upsert_text_units",
            lambda unit: unit.text.startswith("Depot"),
            DocStatus.FAILED,
            id="text-unit",
        ),
        # Noted for the next run that indexes: its documents stay PROCESSED.
        pytest.param(
            "upsert_entities",
            lambda entity: entity.name == "Vendor",
            DocStatus.PROCESSED,
            id="entity",
        ),
    ],
)
def test_failed_writes_are_retried_under_their_pipeline_id(
    tmp_path: Path,
    method: str,
    refused: Callable[[Any], bool],
    status: DocStatus,
    last: str,
) -> None:
    # The operations runbook's answer to failed writes: fix the store and run
    # again. Under the same pipeline id, with the summary tree on, that built
    # the tree alone and reported the run completed without the missing item.
    config, providers, _, _ = rt.setup(tmp_path, WITH_TREE)
    config.indexing.max_failure_rate = 1.0
    with patch.object(OpenSearchIndexer, method, _refusing(method, refused)):
        if last == "finished":
            _completed(_run(config, providers, tmp_path, ONE, "mine"))
        else:
            _dies_in_the_tree(lambda: _run(config, providers, tmp_path, ONE, "mine"))
    assert e2e._registry(providers)["depot.txt"] is status
    fresh = _fresh(tmp_path, WITH_TREE, True)
    assert _state(config, providers) != fresh

    _completed(_run(config, providers, tmp_path, ONE, "mine"))

    assert _state(config, providers) == fresh


def test_a_deletion_that_died_in_the_tree_deletes_what_is_held_again(
    tmp_path: Path,
) -> None:
    # The document was given again, and that run died before it recorded a
    # build: the registry's record of it is the only trace.
    config, providers, _, _ = rt.setup(tmp_path, WITH_TREE)
    documents = {
        f"{name.lower()}.txt": f"{name} {fact}.\n\n{name} has an office in the north."
        for name, fact in rt.TOPICS[:7]
    }
    given = [{"id": name, "text": text} for name, text in documents.items()]
    pipeline = _pipeline(config, providers, tmp_path / "cache")
    try:
        _completed(pipeline.insert_documents(given))
        _dies_in_the_tree(
            lambda: pipeline.delete_documents(["port.txt"], pipeline_id="mine")
        )
        assert "port.txt" not in e2e._registry(providers)
        died = _dying("upsert_text_units", 1, True, owner=OpenSearchIndexer)
        with patch.object(OpenSearchIndexer, "upsert_text_units", died):
            with pytest.raises(_Died):
                pipeline.insert_documents(given[-1:], pipeline_id="other")
        assert e2e._registry(providers)["port.txt"] is DocStatus.PENDING

        _completed(pipeline.delete_documents(["port.txt"], pipeline_id="mine"))

        assert "port.txt" not in e2e._registry(providers)
        assert not any("Port" in text for text in _texts(config, providers))
        assert not any("Port" in node["text"] for node in rt.tree_nodes(providers))
    finally:
        pipeline.close()
