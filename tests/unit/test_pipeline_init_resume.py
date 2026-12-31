# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Unit tests for DataIngestionPipeline orchestration helpers (AWS-free).

Complements ``test_pipeline_resume`` (which covers
``resume.prepare_context_for_resume`` canonical ordering) by exercising the OTHER
helpers: stage enable/disable from config, pipeline-id resolution/generation,
completed-stage skipping in ``_execute_pipeline_stages``, ``get_stage_metric``,
and ``pipeline_metrics.create_pipeline_metrics`` field population. Heavy stage classes are
replaced with lightweight stubs so no adapters/boto sessions are built.
"""

from __future__ import annotations

import inspect
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from pydantic import ValidationError

from tests.fixtures.bare_objects import bare_pipeline
from tests.fixtures.unlistable_folders import unlistable
from unified_kg_rag.adapters.providers import Providers
from unified_kg_rag.application.ingestion import pipeline_metrics
from unified_kg_rag.application.ingestion.pipeline import DataIngestionPipeline
from unified_kg_rag.application.ingestion.pipeline_metrics import (
    create_pipeline_metrics,
    emit_metrics,
)
from unified_kg_rag.domain.models import (
    Config,
    Methodology,
    PipelineConfig,
    PipelineStageResult,
    PipelineStageStatus,
    PipelineStageType,
    validate_path_segment,
)
from unified_kg_rag.shared import ConfigurationError

pytestmark = pytest.mark.unit


class _StubStage:
    """A no-adapter stand-in for a pipeline stage class.

    Records the kwargs it was constructed with so enable/disable + injection
    behaviour can be asserted. ``name`` mirrors the real stages (the stage-type
    value).
    """

    instances: list[_StubStage] = []

    def __init__(self, **kwargs) -> None:
        self.kwargs = kwargs
        self.stage_type = kwargs.get("_stage_type")
        _StubStage.instances.append(self)

    @property
    def name(self) -> str:
        return self.stage_type.value


def _stub_stage_classes() -> dict:
    """STAGE_CLASSES mapping where every value is a _StubStage factory.

    Each factory closes over its stage type so the constructed stub knows its
    own name without the orchestrator passing it.
    """

    def make(st: PipelineStageType):
        def factory(**kwargs):
            return _StubStage(_stage_type=st, **kwargs)

        return factory

    return {st: make(st) for st in PipelineStageType}


def _pipeline_for_init(config: Config) -> DataIngestionPipeline:
    """A DataIngestionPipeline with __init__ bypassed and the bits
    ``_initialize_stages`` reads set up against stub stage classes."""
    pipe = bare_pipeline()
    pipe.config = config
    pipe.pipeline_config = SimpleNamespace(
        stages_enabled=dict.fromkeys(PipelineStageType, True),
        local_directory="/tmp/cache",
        force_rebuild=False,
    )
    pipe.source_directory = Path("/tmp/src")
    pipe.target_directory = Path("/tmp/out")
    pipe.providers = Providers(config, MagicMock())
    pipe.STAGE_CLASSES = _stub_stage_classes()
    return pipe


# --- _initialize_stages: enable/disable ----------------------------------


def test_initialize_stages_all_enabled_by_default() -> None:
    _StubStage.instances = []
    cfg = Config()
    # gleaning enabled by default, claim_extraction disabled by default.
    pipe = _pipeline_for_init(cfg)
    stages, name_to_type = pipe._initialize_stages()

    names = {s.name for s in stages}
    # Claim extraction defaults to OFF -> excluded.
    assert "claim_extraction" not in names
    assert "claim_resolution" not in names
    # Gleaning defaults ON -> included.
    assert "gleaning" in names
    assert name_to_type["gleaning"] == PipelineStageType.GLEANING


def test_initialize_stages_claim_extraction_enabled_includes_claim_stages() -> None:
    _StubStage.instances = []
    cfg = Config()
    cfg.processing.claim_extraction.enabled = True
    pipe = _pipeline_for_init(cfg)
    stages, _ = pipe._initialize_stages()
    names = {s.name for s in stages}
    assert "claim_extraction" in names
    assert "claim_resolution" in names


def test_initialize_stages_gleaning_disabled_excludes_gleaning() -> None:
    _StubStage.instances = []
    cfg = Config()
    cfg.processing.gleaning.enabled = False
    pipe = _pipeline_for_init(cfg)
    stages, _ = pipe._initialize_stages()
    names = {s.name for s in stages}
    assert "gleaning" not in names


def test_initialize_stages_community_detection_on_by_default() -> None:
    _StubStage.instances = []
    cfg = Config()
    pipe = _pipeline_for_init(cfg)
    stages, _ = pipe._initialize_stages()
    names = {s.name for s in stages}
    # Community detection is on by default (GraphRAG global/drift need it).
    assert "community_detection" in names


def test_initialize_stages_community_detection_disabled_excludes_it() -> None:
    _StubStage.instances = []
    cfg = Config()
    # LightRAG-only ingestion: skip the Leiden pass + community-report LLM calls.
    cfg.graph.community_detection.enabled = False
    pipe = _pipeline_for_init(cfg)
    stages, _ = pipe._initialize_stages()
    names = {s.name for s in stages}
    assert "community_detection" not in names
    # The rest of the graph pipeline (entities/relationships) still runs.
    assert "graph_extraction" in names
    assert "indexing" in names


def test_initialize_stages_respects_pipeline_config_stages_enabled() -> None:
    _StubStage.instances = []
    cfg = Config()
    pipe = _pipeline_for_init(cfg)
    # Disable text_chunking via the pipeline-config toggle.
    pipe.pipeline_config.stages_enabled[PipelineStageType.TEXT_CHUNKING] = False
    stages, _ = pipe._initialize_stages()
    names = {s.name for s in stages}
    assert "text_chunking" not in names


def test_initialize_stages_injects_directories_and_config() -> None:
    _StubStage.instances = []
    cfg = Config()
    pipe = _pipeline_for_init(cfg)
    stages, _ = pipe._initialize_stages()
    by_name = {s.name: s for s in stages}

    # DOCUMENT_PARSING gets source + target directory; DOCUMENT_LOADING gets source.
    parsing = by_name["document_parsing"]
    assert parsing.kwargs["source_directory"] == pipe.source_directory
    assert parsing.kwargs["target_directory"] == pipe.target_directory
    # The cache dir is passed so the default parsed-output dir is pipeline-owned.
    assert parsing.kwargs["cache_directory"] == Path("/tmp/cache")
    loading = by_name["document_loading"]
    assert loading.kwargs["source_directory"] == pipe.source_directory
    # The extraction stages reuse stored records unless forced to rebuild.
    assert by_name["graph_extraction"].kwargs["reuse_stored"] is True
    pipe.pipeline_config.force_rebuild = True
    forced = {s.name: s for s in pipe._initialize_stages()[0]}
    assert forced["graph_extraction"].kwargs["reuse_stored"] is False
    # Every stage receives the config.
    assert all(s.kwargs["config"] is cfg for s in stages)


def test_initialize_stages_doc_status_not_injected_when_dynamodb_disabled() -> None:
    _StubStage.instances = []
    cfg = Config()
    # Incremental indexing off by default: the registry stages get none.
    pipe = _pipeline_for_init(cfg)
    stages, _ = pipe._initialize_stages()
    by_name = {s.name: s for s in stages}
    assert by_name["indexing"].kwargs["doc_status"] is None
    assert by_name["document_loading"].kwargs["doc_status"] is None


def test_initialize_stages_threads_the_bundle_and_its_registry() -> None:
    _StubStage.instances = []
    pipe = _pipeline_for_init(Config())  # DynamoDB disabled
    store = object()
    pipe.providers = Providers(pipe.config, MagicMock(), doc_status=store)
    stages, _ = pipe._initialize_stages()
    by_name = {s.name: s for s in stages}
    # An injected registry turns incremental indexing on.
    assert by_name["document_loading"].kwargs["doc_status"] is store
    assert by_name["indexing"].kwargs["doc_status"] is store
    assert all(s.kwargs["providers"] is pipe.providers for s in stages)


def test_pipeline_rejects_components_given_twice(tmp_path) -> None:
    config = Config()
    with pytest.raises(ValueError, match="not both"):
        DataIngestionPipeline(
            config,
            PipelineConfig(local_directory=tmp_path),
            providers=Providers(config, MagicMock()),
            doc_status=object(),  # type: ignore[arg-type]
        )


def test_pipeline_refuses_settings_that_do_not_go_together(tmp_path) -> None:
    # An assignment skips the checks across the chunk sizes: the run paid for
    # the extraction and failed at indexing.
    config = Config()
    config.processing.chunking.min_chunk_size = 100
    with pytest.raises(ValidationError, match="chunk_overlap must be less"):
        DataIngestionPipeline(config, PipelineConfig(), source_directory=tmp_path)


# --- _resolve_pipeline_id / _generate_pipeline_id ------------------------


def test_resolve_pipeline_id_prefers_explicit_argument() -> None:
    pipe = bare_pipeline()
    pipe.pipeline_config = SimpleNamespace(pipeline_id="config-id")
    resolved = DataIngestionPipeline._resolve_pipeline_id(
        pipe, Path("/tmp/src"), "explicit-id"
    )
    assert resolved == "explicit-id"


def test_resolve_pipeline_id_falls_back_to_config() -> None:
    pipe = bare_pipeline()
    pipe.pipeline_config = SimpleNamespace(pipeline_id="config-id")
    resolved = DataIngestionPipeline._resolve_pipeline_id(pipe, Path("/tmp/src"), None)
    assert resolved == "config-id"


def test_resolve_pipeline_id_generates_when_none(tmp_path) -> None:
    pipe = bare_pipeline()
    pipe.pipeline_config = SimpleNamespace(pipeline_id=None)
    resolved = DataIngestionPipeline._resolve_pipeline_id(pipe, tmp_path, None)
    assert resolved.startswith("pipeline-")


def test_generate_pipeline_id_deterministic_hash_for_same_subdirs(tmp_path) -> None:
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    id1 = DataIngestionPipeline._generate_pipeline_id(tmp_path)
    id2 = DataIngestionPipeline._generate_pipeline_id(tmp_path)
    # Hash component (between "pipeline-" and the trailing timestamp) is stable.
    hash1 = id1.split("-")[1]
    hash2 = id2.split("-")[1]
    assert hash1 == hash2
    assert id1.startswith("pipeline-")


def test_a_folder_that_cannot_be_listed_is_no_error_of_the_generated_id(
    tmp_path, monkeypatch
) -> None:
    # The run reports it, naming the folder. (Python 3.11's Path.rglob raises
    # every error but a missing permission.)
    (tmp_path / "team" / "x").mkdir(parents=True)
    with unlistable(monkeypatch, tmp_path / "team"):
        partial = DataIngestionPipeline._generate_pipeline_id(tmp_path)
    whole = DataIngestionPipeline._generate_pipeline_id(tmp_path)
    assert partial.split("-")[1] != whole.split("-")[1]


def test_generate_pipeline_id_none_source() -> None:
    pid = DataIngestionPipeline._generate_pipeline_id(None)
    assert pid.startswith("pipeline-")
    # No directory hash component (only "pipeline-<timestamp>").
    assert len(pid.split("-")) == 2


def test_generate_pipeline_id_distinct_for_different_dirs(tmp_path) -> None:
    d1 = tmp_path / "one"
    d2 = tmp_path / "two"
    (d1 / "sub1").mkdir(parents=True)
    (d2 / "sub2").mkdir(parents=True)
    h1 = DataIngestionPipeline._generate_pipeline_id(d1).split("-")[1]
    h2 = DataIngestionPipeline._generate_pipeline_id(d2).split("-")[1]
    assert h1 != h2


# --- _execute_pipeline_stages: completed-stage skipping ------------------


def test_execute_pipeline_stages_skips_completed_and_runs_rest(mocker) -> None:
    pipe = bare_pipeline()
    stage_a = SimpleNamespace(name="a")
    stage_b = SimpleNamespace(name="b")
    stage_c = SimpleNamespace(name="c")
    pipe.stages = [stage_a, stage_b, stage_c]

    executed: list[str] = []

    def fake_execute_stage(stage, context):
        executed.append(stage.name)
        return PipelineStageResult(
            stage_name=stage.name,
            status=PipelineStageStatus.COMPLETED,
            start_time=datetime(2026, 1, 1),
        )

    mocker.patch.object(pipe, "_execute_stage", side_effect=fake_execute_stage)
    mocker.patch.object(pipe, "_should_stop_pipeline", return_value=False)

    ctx = _ctx_with_results(
        [
            PipelineStageResult(
                stage_name="b",
                status=PipelineStageStatus.COMPLETED,
                start_time=datetime(2026, 1, 1),
            )
        ]
    )

    DataIngestionPipeline._execute_pipeline_stages(pipe, ctx, start_stage_name=None)

    # "b" was already completed -> skipped; "a" and "c" run.
    assert executed == ["a", "c"]


def test_execute_pipeline_stages_starts_from_named_stage(mocker) -> None:
    pipe = bare_pipeline()
    pipe.stages = [SimpleNamespace(name=n) for n in ("a", "b", "c")]
    executed: list[str] = []
    mocker.patch.object(
        pipe,
        "_execute_stage",
        side_effect=lambda stage, ctx: (
            executed.append(stage.name)
            or PipelineStageResult(
                stage_name=stage.name,
                status=PipelineStageStatus.COMPLETED,
                start_time=datetime(2026, 1, 1),
            )
        ),
    )
    mocker.patch.object(pipe, "_should_stop_pipeline", return_value=False)
    ctx = _ctx_with_results([])

    DataIngestionPipeline._execute_pipeline_stages(pipe, ctx, start_stage_name="b")
    assert executed == ["b", "c"]


def test_execute_pipeline_stages_unknown_start_runs_all(mocker) -> None:
    pipe = bare_pipeline()
    pipe.stages = [SimpleNamespace(name=n) for n in ("a", "b")]
    executed: list[str] = []
    mocker.patch.object(
        pipe,
        "_execute_stage",
        side_effect=lambda stage, ctx: (
            executed.append(stage.name)
            or PipelineStageResult(
                stage_name=stage.name,
                status=PipelineStageStatus.COMPLETED,
                start_time=datetime(2026, 1, 1),
            )
        ),
    )
    mocker.patch.object(pipe, "_should_stop_pipeline", return_value=False)
    ctx = _ctx_with_results([])

    DataIngestionPipeline._execute_pipeline_stages(
        pipe, ctx, start_stage_name="nonexistent"
    )
    assert executed == ["a", "b"]


def test_execute_pipeline_stages_stops_on_failure(mocker) -> None:
    pipe = bare_pipeline()
    pipe.stages = [SimpleNamespace(name=n) for n in ("a", "b", "c")]
    executed: list[str] = []
    mocker.patch.object(
        pipe,
        "_execute_stage",
        side_effect=lambda stage, ctx: (
            executed.append(stage.name)
            or PipelineStageResult(
                stage_name=stage.name,
                status=PipelineStageStatus.FAILED,
                start_time=datetime(2026, 1, 1),
            )
        ),
    )
    # Stop after the first failure.
    mocker.patch.object(pipe, "_should_stop_pipeline", return_value=True)
    ctx = _ctx_with_results([])

    DataIngestionPipeline._execute_pipeline_stages(pipe, ctx, start_stage_name=None)
    assert executed == ["a"]


# --- get_stage_metric -----------------------------------------------------


def test_get_stage_metric_returns_matching_prefix_value() -> None:
    ctx = _ctx_with_results(
        [
            _result("graph_resolution", metrics={"entity_merge_rate": 0.25}),
            _result("indexing", metrics={"total_indexed": 10}),
        ]
    )
    val = pipeline_metrics.get_stage_metric(
        ctx, "graph_resolution", "entity_merge_rate"
    )
    assert val == 0.25


def test_get_stage_metric_defaults_zero_when_absent() -> None:
    ctx = _ctx_with_results([_result("indexing", metrics={})])
    # Missing metric key -> 0.0.
    assert pipeline_metrics.get_stage_metric(ctx, "indexing", "nope") == 0.0
    # No matching stage prefix -> 0.0.
    assert pipeline_metrics.get_stage_metric(ctx, "missing", "x") == 0.0


def test_get_stage_metric_matches_by_prefix_case_insensitive() -> None:
    ctx = _ctx_with_results([_result("Indexing", metrics={"total_failed": 3.0})])
    assert pipeline_metrics.get_stage_metric(ctx, "indexing", "total_failed") == 3.0


# --- calculate_stage_performance ------------------------------------------


def test_calculate_stage_performance_durations_and_throughput() -> None:
    ctx = _ctx_with_results(
        [
            _result("a", duration=2.0, output=10),
            _result("b", duration=0.0, output=5),  # zero duration -> skipped
            _result("c", duration=4.0, output=0),  # zero output -> no throughput
        ]
    )
    durations, throughput = pipeline_metrics.calculate_stage_performance(ctx)
    assert durations == {"a": 2.0, "c": 4.0}
    assert throughput == {"a": 5.0}


# --- create_pipeline_metrics --------------------------------------------


def test_create_pipeline_metrics_populates_counts_and_stage_metrics(
    tmp_path,
) -> None:
    from unified_kg_rag.application.ingestion.cache_manager import CacheManager
    from unified_kg_rag.domain.models import (
        Config,
        Entity,
        Relationship,
        TextUnit,
        TextUnitExtraction,
    )

    pipe = bare_pipeline()
    # A real cache manager: three hits and a miss in this run.
    pipe.cache_manager = CacheManager(Config(), tmp_path)
    pipe.cache_manager.save_stage_result(["x" * 1024 * 1024], "k", "s", "pid")
    for _ in range(3):
        assert pipe.cache_manager.load_stage_result("k", "pid") is not None
    assert pipe.cache_manager.load_stage_result("missing", "pid") is None

    ctx = _ctx_with_results(
        [
            _result("graph_resolution", metrics={"entity_merge_rate": 0.5}),
            _result(
                "indexing",
                duration=2.0,
                output=4,
                metrics={
                    "total_indexed": 4,
                    "total_failed": 1,
                    "relationships_indexed": 2,
                },
            ),
        ]
    )
    ctx.duration_seconds = 12.5
    ctx.text_units = [TextUnit(id="t1", text="a")]
    ctx.unit_extractions = [
        TextUnitExtraction(
            text_unit_id="t1",
            entities=[Entity(id="e1", name="A"), Entity(id="e2", name="B")],
            relationships=[Relationship(id="r1", source_id="e1", target_id="e2")],
        )
    ]

    metrics = create_pipeline_metrics(pipe, ctx)

    assert metrics.pipeline_id == ctx.pipeline_id
    assert metrics.total_duration_seconds == 12.5
    assert metrics.total_text_units_created == 1
    assert metrics.total_entities_extracted == 2
    assert metrics.total_relationships_extracted == 1
    assert metrics.entity_resolution_merge_rate == 0.5
    assert metrics.total_items_indexed == 4
    assert metrics.total_items_index_failed == 1
    assert metrics.relationships_indexed == 2
    assert metrics.cache_hit_rate == 0.75
    assert metrics.cache_size_mb == pytest.approx(1.0, abs=0.01)
    # Stage durations flow through from calculate_stage_performance.
    assert metrics.stage_durations.get("indexing") == 2.0


def test_create_pipeline_metrics_surfaces_extraction_failures() -> None:
    # A run whose chunks partly failed extraction still COMPLETES; the failure
    # counts must reach PipelineMetrics (-> EMF -> ExtractionFailures alarm).
    from unified_kg_rag.domain.models.cache import CacheStats

    pipe = bare_pipeline()
    pipe.cache_manager = SimpleNamespace(get_cache_stats=lambda pid: CacheStats())
    ctx = _ctx_with_results(
        [
            _result("graph_extraction", metrics={"failed_units": 3}),
            _result("gleaning", metrics={"failed_units": 2}),
            _result(
                "claim_extraction",
                metrics={"failed_units": 1, "unrecognised_claim_statuses": 4},
            ),
        ]
    )
    ctx.duration_seconds = 1.0

    metrics = create_pipeline_metrics(pipe, ctx)

    assert metrics.total_extraction_failures == 3
    assert metrics.total_gleaning_failures == 2
    assert metrics.total_claim_extraction_failures == 1
    assert metrics.total_unrecognised_claim_statuses == 4


def test_create_pipeline_metrics_surfaces_unstored_records_and_underived_items() -> (
    None
):
    # Old behaviour: both were stage metrics only, absent from the EMF metrics.
    from unified_kg_rag.domain.models.cache import CacheStats

    pipe = bare_pipeline()
    pipe.cache_manager = SimpleNamespace(get_cache_stats=lambda pid: CacheStats())
    ctx = _ctx_with_results(
        [
            _result("graph_resolution", metrics={"records_not_stored": 2}),
            _result("claim_extraction", metrics={"records_not_stored": 1}),
            _result("indexing", metrics={"underived_items": 4}),
        ]
    )
    ctx.duration_seconds = 1.0

    metrics = create_pipeline_metrics(pipe, ctx)

    assert metrics.total_records_not_stored == 3
    assert metrics.underived_items == 4


def test_a_partial_summary_tree_reaches_the_emf_metrics() -> None:
    # Old behaviour: failed summaries and the text units an on_reset tree
    # leaves uncovered were stage metrics only, so a partial tree showed on
    # no dashboard.
    from unified_kg_rag.domain.models.cache import CacheStats

    pipe = bare_pipeline()
    pipe.config = Config()
    pipe.cache_manager = SimpleNamespace(get_cache_stats=lambda pid: CacheStats())
    ctx = _ctx_with_results(
        [
            _result("indexing", metrics={"total_indexed": 3}),
            _result(
                "summary_tree",
                metrics={"summaries_failed": 2, "tree_uncovered_leaves": 7},
            ),
        ]
    )
    ctx.duration_seconds = 1.0
    metrics = create_pipeline_metrics(pipe, ctx)
    assert metrics.total_tree_summaries_failed == 2
    assert metrics.total_tree_uncovered_leaves == 7

    emitted: dict[str | None, dict] = {}

    class Sink:
        def emit(self, namespace, metrics, dimensions=None) -> None:
            emitted[stage] = dict(metrics)

    pipe.metrics_sink = Sink()
    pipe.stages = [SimpleNamespace(name=n) for n in ("indexing", "summary_tree")]
    for stage in ("indexing", "summary_tree", None):
        emit_metrics(pipe, metrics, "pid", stage)
    # Emitted once, as the summary_tree stage finishes.
    tree = ("total_tree_summaries_failed", "total_tree_uncovered_leaves")
    assert {name: emitted["summary_tree"][name] for name in tree} == {
        "total_tree_summaries_failed": 2,
        "total_tree_uncovered_leaves": 7,
    }
    assert not set(tree) & (set(emitted["indexing"]) | set(emitted[None]))


def test_create_pipeline_metrics_surfaces_corpus_coverage() -> None:
    # Old behaviour: none of these reached the EMF metrics, so a run that
    # skipped, failed or deleted documents looked like a clean one.
    from unified_kg_rag.domain.models import DocumentDelta
    from unified_kg_rag.domain.models.cache import CacheStats

    pipe = bare_pipeline()
    pipe.cache_manager = SimpleNamespace(get_cache_stats=lambda pid: CacheStats())
    ctx = _ctx_with_results(
        [
            _result(
                "document_parsing", metrics={"files_failed": 1, "files_skipped": 3}
            ),
            _result("document_loading", metrics={"documents_excluded": 4}),
            _result("indexing", metrics={"documents_deleted": 5}),
        ]
    )
    ctx.duration_seconds = 1.0
    ctx.incremental_delta = DocumentDelta(deleted=["x"])
    # As the JSON result counts them, not by the stages' results: a parse
    # restored from the cache left none of its own.
    ctx.failed_source_files = ["x.pdf", "y.txt", "z.txt"]
    ctx.recorded_failed_doc_ids = ["a", "b"]
    ctx.retrying_doc_ids = ["a"]
    ctx.claims_missing_doc_ids = ["c", "d", "e"]

    metrics = create_pipeline_metrics(pipe, ctx)

    assert metrics.total_files_failed == 3
    assert metrics.total_files_skipped == 3
    assert metrics.total_documents_excluded == 4
    # What the indexing stage removed, not what the delta planned.
    assert metrics.total_documents_deleted == 5
    assert metrics.total_documents_failed == 2
    assert metrics.total_documents_retrying == 1
    assert metrics.total_documents_without_claims == 3


def test_coverage_metrics_are_emitted_once_by_the_stage_that_completes_them() -> None:
    from unified_kg_rag.domain.models import PipelineMetrics

    class Sink:
        def __init__(self) -> None:
            self.records: list[tuple[str | None, dict]] = []

        def emit(self, namespace, metrics, dimensions=None) -> None:
            self.records.append((self.stage, dict(metrics)))

    pipe = bare_pipeline()
    pipe.config = Config()
    pipe.metrics_sink = sink = Sink()
    pipe.stages = [
        SimpleNamespace(name=stage.value)
        for stage in (
            PipelineStageType.DOCUMENT_PARSING,
            PipelineStageType.DOCUMENT_LOADING,
            PipelineStageType.INDEXING,
        )
    ]
    metrics = PipelineMetrics(
        pipeline_id="pid",
        total_duration_seconds=1.0,
        total_documents_processed=0,
        total_text_units_created=0,
        total_translated_units=0,
        total_entities_extracted=0,
        total_relationships_extracted=0,
        total_claims_extracted=0,
        total_communities_detected=0,
        total_community_reports_generated=0,
        total_files_failed=1,
        total_files_skipped=2,
        total_documents_excluded=3,
        total_documents_deleted=4,
        total_documents_failed=5,
        total_documents_retrying=6,
        total_documents_without_claims=7,
    )
    for stage in ("document_parsing", "document_loading", "indexing", None):
        sink.stage = stage
        emit_metrics(pipe, metrics, "pid", stage)

    emitted = {
        name: stage
        for stage, record in sink.records
        for name in record
        if name
        in {
            "total_files_failed",
            "total_files_skipped",
            "total_documents_excluded",
            "total_documents_deleted",
            "total_documents_failed",
            "total_documents_retrying",
            "total_documents_without_claims",
        }
    }
    assert emitted == {
        "total_files_skipped": "document_parsing",
        "total_files_failed": "document_loading",
        "total_documents_excluded": "document_loading",
        "total_documents_deleted": "indexing",
        # Recorded by the indexing commit or a stage that stopped the run.
        "total_documents_failed": None,
        "total_documents_retrying": None,
        "total_documents_without_claims": None,
    }
    values = {k: v for _, record in sink.records for k, v in record.items()}
    assert [values[name] for name in sorted(emitted)] == [4, 3, 5, 6, 7, 1, 2]


# --- helpers -------------------------------------------------------------


def _result(
    name: str,
    status: str = "completed",
    duration: float | None = None,
    output: int = 0,
    metrics: dict | None = None,
) -> PipelineStageResult:
    return PipelineStageResult(
        stage_name=name,
        status=PipelineStageStatus(status),
        start_time=datetime(2026, 1, 1),
        duration_seconds=duration,
        output_count=output,
        metrics=metrics or {},
    )


def _ctx_with_results(results: list[PipelineStageResult]):
    from unified_kg_rag.domain.models import PipelineContext

    ctx = PipelineContext(
        pipeline_id="pid",
        config={},
        status=PipelineStageStatus.RUNNING,
        start_time=datetime(2026, 1, 1),
        source_directory="/tmp/src",
    )
    ctx.stage_results = results
    return ctx


# --------------------------------------------------------------------------- #
# Stage __init__ signature contract (regression: real-AWS E2E caught a stage
# whose __init__ did not accept a kwarg the pipeline passed). The stub-based
# tests above can't catch this, so bind the kwargs the pipeline really passes
# to the REAL stage classes' signatures.
# --------------------------------------------------------------------------- #
def _binding_stub(stage_type: PipelineStageType, cls: type):
    """A stub factory that first binds its kwargs to ``cls``'s signature."""

    def factory(**kwargs):
        inspect.signature(cls).bind(**kwargs)
        return _StubStage(_stage_type=stage_type, **kwargs)

    return factory


def test_real_stage_init_signatures_accept_injected_kwargs() -> None:
    cfg = Config()
    cfg.processing.claim_extraction.enabled = True
    # raptor too: every stage is built.
    cfg.indexing.methodologies = [*cfg.indexing.methodologies, Methodology.RAPTOR]
    pipe = _pipeline_for_init(cfg)
    real = DataIngestionPipeline.STAGE_CLASSES
    pipe.STAGE_CLASSES = {st: _binding_stub(st, cls) for st, cls in real.items()}
    stages, _ = pipe._initialize_stages()
    assert len(stages) == len(real)


def test_generated_pipeline_ids_differ_within_one_second(tmp_path) -> None:
    ids = {DataIngestionPipeline._generate_pipeline_id(tmp_path) for _ in range(20)}
    assert len(ids) == 20
    for pid in ids:
        validate_path_segment(pid, "pipeline_id")


@pytest.mark.parametrize(
    ("name", "expected"),
    [("GRAPH_EXTRACTION", "graph_extraction"), (" Indexing ", "indexing")],
)
def test_normalize_stage_name(name, expected) -> None:
    assert DataIngestionPipeline.normalize_stage_name(name) == expected


def test_normalize_stage_name_rejects_an_unknown_stage() -> None:
    with pytest.raises(ConfigurationError, match="graph_extraction"):
        DataIngestionPipeline.normalize_stage_name("grpah_extraction")


@pytest.mark.parametrize(
    ("start", "expected"),
    [
        (None, 0),
        ("graph_resolution", 1),
        # Not enabled here: the first enabled stage after it.
        ("gleaning", 1),
        ("claim_extraction", 2),
        # Past every enabled stage: nothing to run.
        ("indexing", 3),
    ],
)
def test_start_index_maps_a_disabled_start_stage(start, expected) -> None:
    pipe = bare_pipeline()
    pipe.stages = [
        SimpleNamespace(name=name)
        for name in ("graph_extraction", "graph_resolution", "graph_analysis")
    ]
    assert pipe._start_index(start) == expected


def test_a_stage_failure_is_logged_at_error_once(caplog) -> None:
    # The stage logs its error; stopping the pipeline logged it again at
    # ERROR ("Stopping pipeline due to failure in stage ...: <message>").
    pipeline = bare_pipeline()
    pipeline.pipeline_config = SimpleNamespace(continue_on_error=False)
    result = PipelineStageResult(
        stage_name="graph_extraction",
        status=PipelineStageStatus.FAILED,
        start_time=datetime.now(),
        end_time=datetime.now(),
        error_message="boom",
    )
    with caplog.at_level("INFO"):
        assert pipeline._should_stop_pipeline(result)
    assert not [r for r in caplog.records if r.levelname == "ERROR"]
    assert "graph_extraction" in caplog.text
