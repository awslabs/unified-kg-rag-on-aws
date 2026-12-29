# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""What of a corpus no community report covers, across whole runs on the
embedded stores: the build record counts it, ``auto`` routes by it and no
run rebuilds the namespace over it.

Notes of one sentence about things no other note mentions: their entities
come in pairs, under ``min_community_size``, so they get no community, and
global search answers as if they did not exist.
"""

from __future__ import annotations

import logging
from pathlib import Path

import pytest

from tests.fixtures.fakes.model_servers import FakeOllama
from tests.fixtures.fakes.rerank import FakeCrossEncoder
from tests.integration import test_embedded_e2e as e2e
from tests.integration import test_ingestion_stages as stages
from tests.integration.test_embedded_e2e import no_aws  # noqa: F401 - fixture
from unified_kg_rag.application.cli.run_ingestion_pipeline import _report_coverage
from unified_kg_rag.application.cli.run_rag_chain import _outcome_lines
from unified_kg_rag.application.presentation.answer_view import AnswerView
from unified_kg_rag.application.retrieval.rag_chain import (
    GraphRAGChain,
    RAGInput,
    RAGOutput,
)
from unified_kg_rag.application.storage.inspection import (
    NamespaceDescription,
    describe_namespace,
)
from unified_kg_rag.domain.ingestion.methodologies import missing_artifacts
from unified_kg_rag.domain.models import SearchStrategy
from unified_kg_rag.shared.exceptions import MethodologyNotIndexedError

pytestmark = [pytest.mark.integration, pytest.mark.usefixtures("no_aws")]

NAMES = ("Alder", "Birch", "Cedar", "Dogwood", "Elm", "Fir", "Ginkgo", "Hazel")
PAIRS = [("Alder", "Birch"), ("Cedar", "Dogwood"), ("Elm", "Fir")]


class _Notes:
    """A folder of notes ingested, asked and described. ``extracted`` holds
    the notes the last run asked the model to extract; the model writes no
    readable report on a community with an entity in ``unreported``."""

    def __init__(self, tmp_path: Path, *, registry: bool = True) -> None:
        self.tmp_path = tmp_path
        self.config = e2e._config(tmp_path / "stores", tmp_path / "viz")
        self.config.providers.doc_status.enabled = registry
        self.extracted: list[str] = []
        self.unreported: set[str] = set()
        self.providers = e2e._providers(
            self.config,
            FakeOllama(self._respond, e2e.ANSWER, e2e.DIM),
            FakeCrossEncoder("synthetic-reranker"),
        )
        self.source = tmp_path / "corpus"
        self.source.mkdir()
        self.runs = 0

    def _respond(self, system: str, human: str) -> str:
        if "knowledge graph extraction expert" in system:
            text = stages._source_text(human)
            self.extracted.append(text.strip())
            return stages._extraction(text, NAMES)
        if "search strategy selector" in system:
            return '{"strategy": "global"}'
        if "community analysis" in system and any(n in human for n in self.unreported):
            return "no report"
        return e2e._respond(system, human)

    def write(self, *names: str) -> Path:
        """A note naming ``names``, each linked to the next."""
        path = self.source / f"{'-'.join(names)}.txt"
        path.write_text(f"{' sells to '.join(names)}.")
        return path

    def ingest(self) -> NamespaceDescription:
        self.runs += 1
        self.extracted.clear()
        context = e2e._ingest(
            self.config, self.providers, self.source, self.tmp_path / f"run-{self.runs}"
        )
        described = self.describe()
        # The run's summary says what its record does.
        assert _report_coverage(context) == {"default": described.report_coverage}
        return described

    def describe(self) -> NamespaceDescription:
        return describe_namespace(self.config, providers=self.providers)

    def ask(self, strategy: SearchStrategy, **filters: object) -> RAGOutput:
        chain = GraphRAGChain(config=self.config, providers=self.providers)
        try:
            return chain.invoke(
                RAGInput(
                    query="What do the notes cover?",
                    search_strategy=strategy,
                    filters=filters or None,
                )
            )
        finally:
            chain.close()


def _covered(description: NamespaceDescription) -> tuple[int, int, int]:
    """Reports, and the text units and documents none of them covers."""
    coverage = description.report_coverage
    assert coverage is not None
    return coverage.reports, coverage.uncovered_text_units, coverage.uncovered_documents


def test_auto_leaves_global_out_while_no_note_is_in_a_report(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    notes = _Notes(tmp_path)
    for pair in PAIRS:
        notes.write(*pair)
    first = notes.ingest()
    assert _covered(first) == (0, 3, 3)
    assert first.auto_routes == ["local", "mix", "iterative"]
    # Not refused where it is asked for: the runs maintain the reports.
    assert "global" in first.strategies and "community_reports" in first.artifacts

    out = notes.ask(SearchStrategy.AUTO)
    assert out.metadata["routing"]["candidates"] == first.auto_routes
    assert out.search_results.search_strategy == "local"  # the router named global
    assert out.sources
    # Where only global is allowed beside auto, the refusal does not send the
    # reader to ingest the methodology the namespace holds.
    chain = GraphRAGChain(
        notes.config,
        providers=notes.providers,
        allowed_strategies=[SearchStrategy.AUTO, SearchStrategy.GLOBAL],
    )
    try:
        with pytest.raises(MethodologyNotIndexedError) as refused:
            chain.invoke(RAGInput(query="What do the notes cover?"))
    finally:
        chain.close()
    assert "it could route to local, mix, iterative" in str(refused.value)
    assert "methodology" not in str(refused.value)
    # Under a filter only the reports declare too.
    for filters in ({}, {"level": 0}):
        asked = notes.ask(SearchStrategy.GLOBAL, **filters)
        assert asked.metadata["abstention_reason"] == "no_reports"

    # A record without the reports would have every later run rebuild the
    # namespace, and extract each note again.
    caplog.set_level(logging.WARNING)
    for i, pair in enumerate((("Ginkgo", "Hazel"), ("Alder", "Ginkgo")), 4):
        path = notes.write(*pair)
        later = notes.ingest()
        assert notes.extracted == [path.read_text()]
        assert later.build is not None and later.build["mode"] == "incremental"
        assert not missing_artifacts(later.build, notes.config) and not later.rebuild
        if i == 4:
            assert _covered(later) == (0, 4, 4)
            assert later.auto_routes == first.auto_routes
    assert not [r for r in caplog.records if "rebuild" in r.getMessage()]
    # The last note links two pairs: a group large enough for a report. A
    # later run clusters its own notes alone, so the report is on that note;
    # a full build writes one on the three.
    assert _covered(later) == (1, 4, 4)
    assert "global" in later.auto_routes
    notes.config.indexing.reset = True
    rebuilt = notes.ingest()
    assert rebuilt.build is not None and rebuilt.build["mode"] == "full"
    assert _covered(rebuilt) == (1, 2, 2)


def test_a_removal_that_takes_the_last_report_takes_global_out(tmp_path: Path) -> None:
    notes = _Notes(tmp_path)
    linked = notes.write("Alder", "Birch", "Cedar")
    notes.write("Elm", "Fir")
    assert _covered(notes.ingest()) == (1, 1, 1)
    assert "global" in notes.describe().auto_routes
    linked.unlink()
    after = notes.ingest()
    assert after.build is not None and after.build["mode"] == "incremental"
    assert _covered(after) == (0, 1, 1)
    assert after.auto_routes == ["local", "mix", "iterative"]


def test_a_note_whose_report_failed_counts_until_a_run_writes_it(
    tmp_path: Path,
) -> None:
    # Its text unit names its community in the store, as a reported one does.
    notes = _Notes(tmp_path)
    notes.write("Alder", "Birch", "Cedar")
    notes.write("Dogwood", "Elm", "Fir")
    notes.unreported = {"Dogwood"}
    assert _covered(notes.ingest()) == (1, 1, 1)
    # A later run asks for the report again, and fails again.
    notes.write("Ginkgo", "Hazel")
    assert _covered(notes.ingest()) == (1, 2, 2)
    # A run that gives the note up (max_document_failures) still counts it.
    notes.config.indexing.max_document_failures = 1
    notes.write("Rowan")
    assert _covered(notes.ingest()) == (1, 3, 3)
    notes.config.indexing.max_document_failures = 3
    notes.unreported.clear()
    assert _covered(notes.ingest()) == (2, 2, 2)


@pytest.mark.parametrize("registry", [False, True])
def test_the_notes_outside_the_only_report_are_told(
    tmp_path: Path, registry: bool
) -> None:
    notes = _Notes(tmp_path, registry=registry)
    notes.write("Alder", "Birch", "Cedar")
    for pair in (("Dogwood", "Elm"), ("Fir", "Ginkgo"), ("Hazel",)):
        notes.write(*pair)
    described = notes.ingest()
    assert _covered(described) == (1, 3, 3)
    assert described.report_coverage is not None
    assert "3 text unit(s) of 3 document(s)" in described.report_coverage.detail
    # The count reads which communities the text units name. The text units
    # the reports cite say the same.
    vectors = notes.providers.build_vector_indexer()
    try:
        units, reports = (
            [item for page in vectors.scan_items(kind, None) for item in page]
            for kind in ("text_units", "community_reports")
        )
    finally:
        vectors.close()
    cited = {unit_id for report in reports for unit_id in report["text_unit_ids"]}
    assert len({unit["id"] for unit in units} - cited) == 3
    # A share takes global out of no route: one more note would move it.
    assert "global" in described.auto_routes

    out = notes.ask(SearchStrategy.GLOBAL)
    assert out.search_results.metadata["uncovered_text_units"] == 3
    (line,) = _outcome_lines(AnswerView.from_output(out))
    assert "do not cover 3 text unit(s) of the namespace" in line
    for strategy in (SearchStrategy.LOCAL, SearchStrategy.MIX):
        view = AnswerView.from_output(notes.ask(strategy))
        assert not view.uncovered_text_units and not _outcome_lines(view)
