# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""What of a namespace's text its community reports cover: counted by the
indexing stage for the build record, read by ``auto``'s routes and told by
every surface.

Global search answers from the reports. The text units none of them covers (a
note whose entities share nothing with another one's) were missing from its
answers without a word, and ``auto`` routed to it where the build had written
no report at all."""

from __future__ import annotations

import argparse
import logging
from collections.abc import Collection
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from tests.fixtures.fakes.stores import FakeGraphStore, FakeVectorStore
from unified_kg_rag.application.cli import run_ingestion_pipeline
from unified_kg_rag.application.ingestion import pipeline_stages as ps
from unified_kg_rag.application.retrieval.methodology_check import (
    summarize_namespace,
)
from unified_kg_rag.application.storage.indexing_manager import IndexingManager
from unified_kg_rag.domain.ingestion.methodologies import (
    artifacts_to_build,
    missing_artifacts,
    namespace_holdings,
)
from unified_kg_rag.domain.models import (
    CommunityReport,
    Config,
    DocumentDelta,
    IndexArtifact,
    IndexBuildRecord,
    PipelineConfig,
    PipelineContext,
    PipelineStageResult,
    PipelineStageStatus,
    PipelineStageType,
    ReportCoverage,
    TextUnit,
)

pytestmark = pytest.mark.unit

_REPORTS = IndexArtifact.COMMUNITY_REPORTS


def _coverage(reports: int, units: int = 0, documents: int = 0) -> ReportCoverage:
    return ReportCoverage(
        reports=reports, uncovered_text_units=units, uncovered_documents=documents
    )


def _record(
    coverage: ReportCoverage | None = None,
    artifacts: Collection[IndexArtifact] | None = None,
) -> IndexBuildRecord:
    return IndexBuildRecord(
        pipeline_id="run-1",
        mode="full",
        built_at=datetime(2026, 1, 1),
        documents=1,
        extraction_fingerprint="f",
        report_coverage=coverage,
    ).with_artifacts(artifacts_to_build(Config()) if artifacts is None else artifacts)


# --- what the build record says ---------------------------------------------


@pytest.mark.parametrize(
    ("coverage", "said"),
    [
        (_coverage(0, 3, 3), "none (no group of connected entities reaches"),
        (_coverage(2), "2, covering every text unit"),
        (_coverage(2, 3, 1), "2, none of which covers 3 text unit(s) of 1 document(s)"),
    ],
)
def test_the_coverage_in_words(coverage: ReportCoverage, said: str) -> None:
    assert coverage.detail.startswith(said)
    assert ("auto leaves out" in coverage.detail) == (not coverage.reports)


def test_an_incremental_record_never_keeps_the_stored_counts() -> None:
    # They are of the namespace as it was: a commit that could not count
    # says nothing rather than what an earlier run counted.
    stored = _record(_coverage(4, 1, 1))
    commit = _record().model_copy(update={"mode": "incremental"})
    merged = commit.over(stored.model_dump(mode="json"))
    assert merged.mode == "incremental" and merged.report_coverage is None
    assert merged.full_build is not None
    assert merged.full_build.report_coverage is None
    counted = commit.model_copy(update={"report_coverage": _coverage(5)})
    merged = counted.over(stored.model_dump(mode="json"))
    assert merged.report_coverage == _coverage(5)


# --- what auto routes among ---------------------------------------------------


def _summary(record: dict[str, Any] | None) -> dict[str, Any]:
    config = Config()
    return summarize_namespace(namespace_holdings(record, config), config)


def test_auto_leaves_the_readers_of_reports_out_where_there_is_none() -> None:
    record = _record(_coverage(0, 3, 3)).model_dump(mode="json")
    holdings = namespace_holdings(record, Config())
    assert holdings.report_coverage == _coverage(0, 3, 3)
    assert holdings.artifacts - holdings.routable_artifacts == {_REPORTS}
    assert _summary(record)["auto_routes"] == ["local", "mix", "iterative"]
    # Told to auto alone: the strategy is served where it is asked for, and
    # no run takes the reports for missing (it would rebuild the namespace,
    # which writes none either, so each later run would again).
    assert {"global", "drift"} <= set(_summary(record)["strategies"])
    assert not missing_artifacts(record, Config())


@pytest.mark.parametrize(
    "record",
    [
        _record(_coverage(1, 900, 300)).model_dump(mode="json"),
        _record().model_dump(mode="json"),
        {**_record().model_dump(mode="json"), "report_coverage": {"reports": "many"}},
        None,
    ],
    ids=["one-report", "an-earlier-record", "unreadable", "no-record"],
)
def test_auto_routes_as_before_unless_the_record_counts_no_report(
    record: dict[str, Any] | None,
) -> None:
    # No share of uncovered text takes the strategy out: one more note
    # would change the route of a question.
    holdings = namespace_holdings(record, Config())
    assert holdings.routable_artifacts == holdings.artifacts
    assert "global" in _summary(record)["auto_routes"]


def test_a_namespace_whose_runs_keep_no_reports_says_nothing_of_them() -> None:
    # A run without the GraphRAG methodology stops naming the reports in the
    # record it leaves; the counts of the run before are of no use then.
    artifacts = artifacts_to_build(Config()) - {_REPORTS}
    record = _record(_coverage(0, 3, 3), artifacts).model_dump(mode="json")
    holdings = namespace_holdings(record, Config())
    assert holdings.report_coverage is None
    assert holdings.routable_artifacts == holdings.artifacts == artifacts


# --- what the indexing stage counts -------------------------------------------


def _unit(
    name: str, document: str, *communities: str, suffix: str = "default"
) -> TextUnit:
    return TextUnit(
        id=name,
        text=name,
        document_ids=[document],
        community_ids=list(communities) or None,
        attributes={"index": suffix, "filters": {"file": document}},
    )


def _report(community: str, *units: str, suffix: str = "default") -> CommunityReport:
    return CommunityReport(
        id=f"r-{community}",
        name=community,
        community_id=community,
        summary="s",
        full_content="c",
        text_unit_ids=list(units),
        attributes={"index": suffix},
    )


def _ran(*stages: PipelineStageType) -> PipelineContext:
    """A run that completed ``stages``."""
    return PipelineContext(
        pipeline_id="run-1",
        config=PipelineConfig(),
        status=PipelineStageStatus.COMPLETED,
        start_time=datetime.now(),
        source_directory=Path("src"),
        stage_results=[
            PipelineStageResult(
                stage_name=stage.value,
                status=PipelineStageStatus.COMPLETED,
                start_time=datetime.now(),
            )
            for stage in stages
        ],
    )


def _recorded_by_suffix(
    vectors: Any,
    units: list[TextUnit],
    reports: list[CommunityReport],
    *,
    delta: DocumentDelta | None = None,
    communities: bool = True,
) -> dict[str, ReportCoverage | None]:
    """What the records of a run that wrote ``units`` and ``reports`` say."""
    stage = ps.IndexingStage.__new__(ps.IndexingStage)
    stage.config = Config()
    stage.indexing_manager = IndexingManager(
        stage.config, vector_indexer=vectors, graph_indexer=FakeGraphStore()
    )
    ran = [PipelineStageType.GRAPH_RESOLUTION]
    if communities:
        ran.append(PipelineStageType.COMMUNITY_DETECTION)
    context = _ran(*ran)
    context.incremental_delta = delta
    records = stage._record_build(context, units, community_reports=reports)
    assert records is not None
    return {suffix: record.report_coverage for suffix, record in records.items()}


def _recorded(*args: Any, **kwargs: Any) -> ReportCoverage | None:
    """The same of a run that writes the default suffix alone."""
    (coverage,) = _recorded_by_suffix(*args, **kwargs).values()
    return coverage


@pytest.mark.parametrize("delta", [None, DocumentDelta(changed=["d3"])])
def test_the_record_counts_the_whole_suffix(delta: DocumentDelta | None) -> None:
    # An incremental run's too: what its own notes and reports say is of them
    # alone.
    vectors = FakeVectorStore()
    run = _unit("u1", "d3", "c2")
    stored = [_unit("s1", "d1", "c1"), _unit("s2", "d2"), _unit("s3", "d2", "failed")]
    vectors.index_text_units([*stored, run])
    reports = [_report("c2", "u1")]
    vectors.index_community_reports([_report("c1", "s1"), *reports])
    assert _recorded(vectors, [run], reports, delta=delta) == _coverage(2, 2, 1)
    # Not where the runs keep no reports.
    assert _recorded(vectors, [run], [], delta=delta, communities=False) is None


def test_each_suffix_of_a_run_is_counted_by_itself() -> None:
    vectors = FakeVectorStore()
    units = [
        _unit("u1", "d1", "c1"),
        _unit("u2", "d2", "c2", suffix="tenant"),
        _unit("u3", "d3", suffix="tenant"),
    ]
    reports = [_report("c1", "u1"), _report("c2", "u2", suffix="tenant")]
    vectors.index_text_units(units)
    vectors.index_community_reports(reports)
    assert _recorded_by_suffix(vectors, units, reports) == {
        "default": _coverage(1),
        "tenant": _coverage(1, 1, 1),
    }


def test_a_search_that_does_not_show_the_runs_reports_cannot_tell() -> None:
    # Taken at its word (refresh_after_batch: false), the record would count
    # no report, and auto leave global search out until the next commit.
    unit, report = _unit("u1", "d1", "c1"), _report("c1", "u1")
    vectors = FakeVectorStore()
    vectors.index_text_units([unit])
    assert _recorded(vectors, [unit], [report]) is None
    vectors.index_community_reports([report])
    assert _recorded(vectors, [unit], [report]) == _coverage(1)


def _raises(suffix: str | None = None) -> Any:
    raise RuntimeError("store unreachable")


@pytest.mark.parametrize("read", [lambda suffix: None, _raises], ids=["no", "fails"])
def test_a_store_that_does_not_tell_leaves_the_counts_unknown(
    read: Any, caplog: pytest.LogCaptureFixture
) -> None:
    vectors = FakeVectorStore()
    vectors.read_report_coverage = read  # type: ignore[method-assign]
    with caplog.at_level(logging.WARNING):
        assert _recorded(vectors, [_unit("u1", "d1")], []) is None
    said = "Could not count the text units of 'default'" in caplog.text
    assert said == (read is _raises)


# --- what a user is told ------------------------------------------------------


def _runner() -> Any:
    runner = run_ingestion_pipeline.IngestionPipelineRunner.__new__(
        run_ingestion_pipeline.IngestionPipelineRunner
    )
    runner.pipeline = SimpleNamespace(executed_stages=frozenset())
    runner.config = Config()
    runner.args = argparse.Namespace(max_failure_rate=None)
    return runner


def test_the_ingestion_result_holds_the_counts_by_suffix() -> None:
    context = _ran(PipelineStageType.INDEXING)
    context.stage_results[0].metrics = {
        "report_coverage": {
            "default": _coverage(2, 3, 1).model_dump(),
            "tenant": _coverage(1).model_dump(),
        }
    }
    assert _runner()._json_result(context)["report_coverage"] == {
        "default": {
            "reports": 2,
            "uncovered_text_units": 3,
            "uncovered_documents": 1,
        },
        "tenant": {"reports": 1, "uncovered_text_units": 0, "uncovered_documents": 0},
    }
    context.stage_results = []
    assert _runner()._json_result(context)["report_coverage"] == {}
