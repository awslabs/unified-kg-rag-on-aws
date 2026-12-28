# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""AWS-free unit tests for PipelineStateManager / PipelineResumeManager.

Complements ``test_pipeline_resume`` (which focuses on the phased-execution
resume-strategy + cross-phase save accumulation) by covering the load/save
round-trip, serialization-field exclusion, context reconstruction, the
verify/repair surface, auto-resume strategy, and the cache-backed
context-restoration / integrity-validation paths. A stub cache manager + tmp
filesystem stand in for the real S3/local cache; no AWS or network is touched.
"""

from __future__ import annotations

import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Any
from unittest.mock import ANY

import pytest

from unified_kg_rag.application.ingestion.cache_manager import CacheManager
from unified_kg_rag.application.ingestion.pipeline_manager import (
    STAGE_OUTPUTS,
    PipelineResumeManager,
    PipelineStateManager,
)
from unified_kg_rag.domain.ingestion.cache_keys import (
    loading_key,
    loading_settings_key,
    stage_cache_key,
)
from unified_kg_rag.domain.models import (
    Config,
    Document,
    DocumentDelta,
    Entity,
    PipelineContext,
    PipelineStageResult,
    PipelineStageStatus,
    PipelineStageType,
    TextUnitExtraction,
)
from unified_kg_rag.shared.exceptions import (
    PipelineResumeError,
)

pytestmark = pytest.mark.unit


# --- stubs / helpers -----------------------------------------------------


class _StubCacheManager:
    """Cache manager exposing the small surface the managers consume.

    ``get_pipeline_cache_dir`` is enough for the state manager; the resume
    manager additionally calls ``load_stage_result`` and ``cache_exists`` /
    ``cache_exists``, which we back with an in-memory dict keyed by cache_key.
    """

    def __init__(self, root: Path) -> None:
        self._root = root
        # cache_key -> data (list of model instances or raw)
        self.store: dict[str, Any] = {}

    def get_pipeline_cache_dir(self, pipeline_id: str) -> Path:
        path = self._root / pipeline_id
        path.mkdir(parents=True, exist_ok=True)
        return path

    def load_stage_result(
        self, cache_key: str, pipeline_id: str, data_type: Any = None
    ) -> Any:
        return self.store.get(cache_key)

    def cache_exists(self, cache_key: str, pipeline_id: str) -> bool:
        return cache_key in self.store


def _key(context_attr: str, stage_name: str) -> str:
    """The cache key the save path writes for a default-config run.

    Stage-result keys carry a fingerprint of the config that produced them, so a
    changed prompt/model reads as a miss instead of a stale hit.
    """
    return stage_cache_key(Config(), PipelineStageType(stage_name), context_attr)


def _store_outputs(cache: _StubCacheManager, *stage_names: str) -> None:
    """Hold every output of the stages in ``cache``, each empty."""
    for stage_name in stage_names:
        for attr in STAGE_OUTPUTS[PipelineStageType(stage_name)]:
            cache.store[_key(attr, stage_name)] = []


def _stage_result(name: str, status: str = "completed") -> PipelineStageResult:
    return PipelineStageResult(
        stage_name=name,
        status=PipelineStageStatus(status),
        start_time=datetime(2026, 1, 1),
    )


def _context(
    pipeline_id: str, results: list[PipelineStageResult] | None = None
) -> PipelineContext:
    ctx = PipelineContext(
        pipeline_id=pipeline_id,
        config={},
        status=PipelineStageStatus.RUNNING,
        start_time=datetime(2026, 1, 1),
        source_directory=Path("/tmp/src"),
    )
    ctx.stage_results = results or []
    return ctx


# --- pipeline_exists / load round-trip -----------------------------------


def test_pipeline_exists_false_when_no_metadata(tmp_path) -> None:
    state = PipelineStateManager(_StubCacheManager(tmp_path))
    assert state.pipeline_exists("never-saved") is False


def test_pipeline_exists_true_after_save(tmp_path) -> None:
    state = PipelineStateManager(_StubCacheManager(tmp_path))
    state.save_pipeline_metadata(_context("pid", [_stage_result("indexing")]))
    assert state.pipeline_exists("pid") is True


@pytest.mark.parametrize(
    ("content", "named"),
    [
        ("", "is empty"),
        ('{"pipeline_id": "pid", "status": ', "invalid JSON"),
        ("[1, 2]", "does not contain a JSON object"),
        ('{"pipeline_id": "pid"}', "missing one of required fields"),
    ],
    ids=["empty", "truncated", "not-an-object", "missing-fields"],
)
def test_an_unreadable_metadata_file_is_a_state_error_naming_it(
    tmp_path, content: str, named: str
) -> None:
    # A file cut short by a full disk, or edited by hand: loading it fails
    # with what is wrong and where, never with the JSON parser's own error.
    from unified_kg_rag.shared.exceptions import PipelineStateError

    state = PipelineStateManager(_StubCacheManager(tmp_path))
    path = tmp_path / "pid" / state.PIPELINE_METADATA_FILE
    path.parent.mkdir(parents=True)
    path.write_text(content, encoding="utf-8")

    # An empty file is no run to resume (a new run starts).
    assert state.pipeline_exists("pid") is (content != "")
    with pytest.raises(PipelineStateError, match=named) as raised:
        state.load_pipeline_metadata("pid")
    assert str(path) in str(raised.value)
    assert state.verify_pipeline_metadata("pid") is False


def test_a_forgotten_stage_is_gone_and_the_rest_of_the_record_stays(tmp_path) -> None:
    # What a run of document changes drops of a corpus run under its id: the
    # parsing, which later saves would merge back from the file.
    state = PipelineStateManager(_StubCacheManager(tmp_path))
    names = ["document_parsing", "document_loading", "text_chunking"]
    context = _context("pid", [_stage_result(name) for name in names])
    context.incremental_scope = "scope-a"
    state.save_pipeline_metadata(context)
    before = state.load_pipeline_metadata("pid")

    state.forget_stage("pid", "document_parsing")

    after = state.load_pipeline_metadata("pid")
    assert [r["stage_name"] for r in after["stage_results"]] == names[1:]
    assert {**after, "stage_results": None} == {**before, "stage_results": None}
    later = _context("pid", [_stage_result("document_loading")])
    state.save_pipeline_metadata(later)
    assert [r.stage_name for r in later.stage_results] == names[1:]


@pytest.mark.parametrize(
    "content",
    [
        None,
        "",
        "[1, 2]",
        '{"pipeline_id": "pid", "status": ',
        '{"pipeline_id": "p", "status": "failed", "start_time": 1, "stage_results": 3}',
        '{"pipeline_id": "p", "status": "failed", "start_time": 1, "stage_results": [3]}',
    ],
    ids=["none", "empty", "not-an-object", "truncated", "no-list", "no-results"],
)
def test_forgetting_a_stage_leaves_a_record_it_cannot_read(
    tmp_path, content: str | None
) -> None:
    # The run reports it where it loads or saves its record.
    state = PipelineStateManager(_StubCacheManager(tmp_path))
    path = tmp_path / "pid" / state.PIPELINE_METADATA_FILE
    path.parent.mkdir(parents=True)
    if content is not None:
        path.write_text(content, encoding="utf-8")

    state.forget_stage("pid", "document_parsing")

    assert (path.read_text(encoding="utf-8") if path.exists() else None) == content


def test_save_excludes_heavy_data_fields(tmp_path) -> None:
    # Heavy graph payloads must never be serialized into the metadata file.
    state = PipelineStateManager(_StubCacheManager(tmp_path))
    ctx = _context("pid", [_stage_result("graph_extraction")])
    ctx.unit_extractions = [
        TextUnitExtraction(
            text_unit_id="t1",
            entities=[Entity(id="e1", name="A"), Entity(id="e2", name="B")],
        )
    ]
    state.save_pipeline_metadata(ctx)

    raw = state.load_pipeline_metadata("pid")
    for excluded in PipelineStateManager.EXCLUDED_DATA_FIELDS:
        assert excluded not in raw


def test_member_summaries_are_not_kept_in_the_metadata(tmp_path) -> None:
    # Community detection's summaries of stored members are for this run's
    # indexing only: not in the metadata file, and not restored from it (a
    # resumed indexing summarizes again).
    state = PipelineStateManager(_StubCacheManager(tmp_path))
    ctx = _context("pid", [_stage_result("community_detection")])
    ctx.member_summaries = [Entity(id="e1", name="A", description="A summary.")]
    state.save_pipeline_metadata(ctx)

    raw = state.load_pipeline_metadata("pid")
    assert "member_summaries" not in raw
    raw["member_summaries"] = [{"id": "e1", "name": "A"}]
    assert state.create_context_from_metadata(raw).member_summaries == []


def test_every_cached_stage_output_is_excluded_from_metadata() -> None:
    # A stage output is already persisted in the stage cache; writing it into
    # pipeline_metadata.json too re-serializes (and re-syncs) it on every save.
    cached = {attr for outputs in STAGE_OUTPUTS.values() for attr in outputs}
    assert cached <= PipelineStateManager.EXCLUDED_DATA_FIELDS


def test_unit_extractions_skip_metadata_but_restore_from_stage_cache(
    tmp_path,
) -> None:
    records = [
        TextUnitExtraction(text_unit_id=f"t{i}", rejected={f"k{i}": "ungrounded"})
        for i in range(3)
    ]
    cache = _StubCacheManager(tmp_path)
    state = PipelineStateManager(cache)
    ctx = _context("pid", [_stage_result("graph_extraction", "completed")])
    ctx.unit_extractions = records
    state.save_pipeline_metadata(ctx)

    raw_text = (
        cache.get_pipeline_cache_dir("pid") / "pipeline_metadata.json"
    ).read_text(encoding="utf-8")
    assert "unit_extractions" not in json.loads(raw_text)
    assert "ungrounded" not in raw_text

    cache.store[_key("unit_extractions", "graph_extraction")] = records

    restored = PipelineResumeManager(state).restore_pipeline_context(
        "pid", ["graph_extraction"]
    )
    assert restored.unit_extractions == records


@pytest.mark.parametrize("stage", ["document_parsing", "document_loading"])
def test_the_files_a_corpus_stage_did_not_read_restore_with_its_output(
    tmp_path, stage: str
) -> None:
    # The metadata is the last run's, of another state of the corpus: the
    # files that failed in the restored one are those cached with it.
    cache = CacheManager(Config(), tmp_path)
    state = PipelineStateManager(cache)
    ctx = _context("pid", [_stage_result(stage, "completed")])
    ctx.failed_source_files = ["corpus/of-the-last-run.txt"]
    ctx.skipped_source_files = ["corpus/of-the-last-run.docx"]
    state.save_pipeline_metadata(ctx)
    outputs = {
        "documents": [
            Document(
                document_id="a",
                file_name="a.txt",
                file_path="corpus/a.txt",
                page_content="Vendor",
            )
        ],
        "failed_source_files": ["corpus/한글.txt", "corpus/caf\udce9.txt"],
        "skipped_source_files": ["corpus/b.docx"],
    }
    for attr, data in outputs.items():
        # Before the last of them is there, the stage has to run again.
        resume = PipelineResumeManager(state)
        assert resume.determine_resume_strategy("pid") == (stage, [])
        cache.save_stage_result(data, _key(attr, stage), stage, "pid")

    resume = PipelineResumeManager(state)
    _, completed = resume.determine_resume_strategy("pid")
    restored = resume.restore_pipeline_context("pid", completed)

    assert completed == [stage]
    assert [d.page_content for d in restored.documents] == ["Vendor"]
    assert restored.failed_source_files == outputs["failed_source_files"]
    assert restored.skipped_source_files == outputs["skipped_source_files"]


def test_create_context_from_metadata_drops_excluded_and_forces_running(
    tmp_path,
) -> None:
    state = PipelineStateManager(_StubCacheManager(tmp_path))
    metadata = {
        "pipeline_id": "pid",
        "start_time": "2026-01-01T00:00:00",
        "status": "completed",
        "config": {},
        "source_directory": "/tmp/src",
        # Heavy field that must be filtered out before model_validate.
        "unit_extractions": [{"text_unit_id": "t1"}],
        "stage_results": [
            {
                "stage_name": "indexing",
                "status": "completed",
                "start_time": "2026-01-01T00:00:00",
            }
        ],
    }
    ctx = state.create_context_from_metadata(metadata)
    assert ctx.pipeline_id == "pid"
    # Forced to RUNNING regardless of persisted status.
    assert ctx.status == PipelineStageStatus.RUNNING
    # Excluded data not hydrated onto the context.
    assert not ctx.unit_extractions


# --- verify / repair ------------------------------------------------------


def test_verify_pipeline_metadata_roundtrip(tmp_path) -> None:
    state = PipelineStateManager(_StubCacheManager(tmp_path))
    assert state.verify_pipeline_metadata("missing") is False
    state.save_pipeline_metadata(_context("pid", [_stage_result("indexing")]))
    assert state.verify_pipeline_metadata("pid") is True


# --- update_stage_result --------------------------------------------------


def test_update_stage_result_appends_new_stage(tmp_path) -> None:
    state = PipelineStateManager(_StubCacheManager(tmp_path))
    ctx = _context("pid", [_stage_result("document_loading")])
    state.update_stage_result(ctx, _stage_result("text_chunking"))
    names = [r.stage_name for r in ctx.stage_results]
    assert "text_chunking" in names
    # Persisted too.
    reloaded = state.load_pipeline_metadata("pid")
    assert any(r["stage_name"] == "text_chunking" for r in reloaded["stage_results"])


def test_update_stage_result_replaces_existing_stage(tmp_path) -> None:
    state = PipelineStateManager(_StubCacheManager(tmp_path))
    ctx = _context("pid", [_stage_result("gleaning", "failed")])
    state.update_stage_result(ctx, _stage_result("gleaning", "completed"))
    gleaning = [r for r in ctx.stage_results if r.stage_name == "gleaning"]
    assert len(gleaning) == 1
    assert gleaning[0].status == PipelineStageStatus.COMPLETED


# --- _update_context_status branches -------------------------------------


def test_update_context_status_pending_when_no_results() -> None:
    ctx = _context("pid", [])
    PipelineStateManager._update_context_status(ctx)
    assert ctx.status == PipelineStageStatus.PENDING


def test_update_context_status_failed_takes_priority() -> None:
    ctx = _context(
        "pid", [_stage_result("a", "completed"), _stage_result("b", "failed")]
    )
    PipelineStateManager._update_context_status(ctx)
    assert ctx.status == PipelineStageStatus.FAILED


def test_update_context_status_running_when_mixed_incomplete() -> None:
    ctx = _context(
        "pid", [_stage_result("a", "completed"), _stage_result("b", "pending")]
    )
    PipelineStateManager._update_context_status(ctx)
    assert ctx.status == PipelineStageStatus.RUNNING


# --- PipelineResumeManager.determine_resume_strategy (auto) --------------


def test_determine_resume_strategy_auto_resumes_at_first_incomplete(
    tmp_path,
) -> None:
    cache = _StubCacheManager(tmp_path)
    state = PipelineStateManager(cache)
    ctx = _context(
        "pid",
        [
            _stage_result("document_loading", "completed"),
            _stage_result("text_chunking", "failed"),
        ],
    )
    state.save_pipeline_metadata(ctx)
    # A completed stage only counts if the cache still holds its output.
    _store_outputs(cache, "document_loading")
    resume = PipelineResumeManager(state)

    start, completed = resume.determine_resume_strategy("pid")
    assert start == "text_chunking"
    assert completed == ["document_loading"]


def test_determine_resume_strategy_rewinds_to_first_unbacked_stage(
    tmp_path,
) -> None:
    # text_chunking is recorded completed but its output is not in the cache
    # under the current inputs, so the resume starts there, not at the first
    # non-completed stage, and drops it from the stages to restore.
    cache = _StubCacheManager(tmp_path)
    state = PipelineStateManager(cache)
    ctx = _context(
        "pid",
        [
            _stage_result("document_loading", "completed"),
            _stage_result("text_chunking", "completed"),
            _stage_result("graph_extraction", "failed"),
        ],
    )
    state.save_pipeline_metadata(ctx)
    _store_outputs(cache, "document_loading")
    resume = PipelineResumeManager(state)

    start, completed = resume.determine_resume_strategy("pid")
    assert start == "text_chunking"
    assert completed == ["document_loading"]


def test_reset_run_resumes_from_loading_not_from_the_cached_delta(
    tmp_path,
) -> None:
    # An incremental run under this pipeline id cached only its delta
    # documents and the artifacts extracted from them. A reset run with the
    # same id must reload the whole corpus: resuming at indexing would clear
    # the stores and rebuild them from the delta alone.
    cache = _StubCacheManager(tmp_path)
    state = PipelineStateManager(cache)
    ctx = _context(
        "pid",
        [
            _stage_result("document_loading", "completed"),
            _stage_result("text_chunking", "completed"),
            _stage_result("indexing", "completed"),
        ],
    )
    state.save_pipeline_metadata(ctx)
    _store_outputs(cache, "document_loading")
    cache.store[_key("text_units", "text_chunking")] = []
    reset = Config()
    reset.indexing.reset = True

    start, completed = PipelineResumeManager(state, reset).determine_resume_strategy(
        "pid"
    )
    assert start == "document_loading"
    assert completed == []


def test_determine_resume_strategy_explicit_stage(tmp_path) -> None:
    cache = _StubCacheManager(tmp_path)
    state = PipelineStateManager(cache)
    ctx = _context(
        "pid",
        [
            _stage_result("document_parsing", "completed"),
            _stage_result("document_loading", "completed"),
        ],
    )
    state.save_pipeline_metadata(ctx)
    _store_outputs(cache, "document_parsing", "document_loading")
    resume = PipelineResumeManager(state)

    start, completed = resume.determine_resume_strategy(
        "pid", explicit_stage="graph_extraction"
    )
    assert start == "graph_extraction"
    assert completed == ["document_parsing", "document_loading"]


def test_determine_resume_strategy_explicit_stage_fails_on_unbacked_prerequisite(
    tmp_path,
) -> None:
    # An explicit resume cannot move its own start point (a phased run may not
    # have the upstream stage in its window), so a prerequisite the cache no
    # longer backs is an error that names the stage to resume from.
    cache = _StubCacheManager(tmp_path)
    state = PipelineStateManager(cache)
    ctx = _context(
        "pid",
        [
            _stage_result("document_parsing", "completed"),
            _stage_result("document_loading", "completed"),
        ],
    )
    state.save_pipeline_metadata(ctx)
    _store_outputs(cache, "document_parsing")
    resume = PipelineResumeManager(state)

    with pytest.raises(PipelineResumeError, match="document_loading"):
        resume.determine_resume_strategy("pid", explicit_stage="graph_extraction")


def test_determine_resume_strategy_wraps_load_error(tmp_path) -> None:
    state = PipelineStateManager(_StubCacheManager(tmp_path))
    resume = PipelineResumeManager(state)
    with pytest.raises(PipelineResumeError):
        resume.determine_resume_strategy("does-not-exist")


def test_handle_auto_resume_all_completed_resumes_at_last() -> None:
    results = [
        {"stage_name": "document_loading", "status": "completed"},
        {"stage_name": "indexing", "status": "completed"},
    ]
    start, completed = PipelineResumeManager._handle_auto_resume(results)
    assert start == "indexing"
    assert completed == ["document_loading", "indexing"]


def test_handle_auto_resume_of_a_finished_run_indexes_before_its_tree() -> None:
    # The tree is built from the stores, which another run may have written
    # since: a resume at summary_tree would build it over that run's documents
    # and report this one completed.
    results = [
        {"stage_name": "document_loading", "status": "completed"},
        {"stage_name": "indexing", "status": "completed"},
        {"stage_name": "summary_tree", "status": "completed"},
    ]
    start, completed = PipelineResumeManager._handle_auto_resume(results)
    assert start == "indexing"
    assert completed == ["document_loading", "indexing", "summary_tree"]


def test_handle_auto_resume_empty_defaults_to_document_loading() -> None:
    start, completed = PipelineResumeManager._handle_auto_resume([])
    assert start == "document_loading"
    assert completed == []


# --- restore_pipeline_context + cache loading ----------------------------


def test_restore_pipeline_context_loads_cached_stage_data(tmp_path) -> None:
    cache = _StubCacheManager(tmp_path)
    state = PipelineStateManager(cache)
    ctx = _context(
        "pid",
        [
            _stage_result("graph_extraction", "completed"),
        ],
    )
    state.save_pipeline_metadata(ctx)

    # Seed the cache with what graph_extraction would have produced, under the
    # input-fingerprinted key the save path writes.
    cache.store[_key("unit_extractions", "graph_extraction")] = [
        TextUnitExtraction(text_unit_id="t1", entities=[Entity(id="e1", name="A")])
    ]

    resume = PipelineResumeManager(state)
    restored = resume.restore_pipeline_context("pid", ["graph_extraction"])
    assert [e.id for r in restored.unit_extractions for e in r.entities] == ["e1"]


def test_restore_pipeline_context_tolerates_unknown_stage(tmp_path) -> None:
    # A stage name with no STAGE_CACHE_MAPPING entry / not a PipelineStageType
    # is treated as "nothing to load" and does not break restoration.
    state = PipelineStateManager(_StubCacheManager(tmp_path))
    state.save_pipeline_metadata(_context("pid", [_stage_result("document_parsing")]))
    resume = PipelineResumeManager(state)
    restored = resume.restore_pipeline_context(
        "pid", ["document_parsing", "totally_made_up_stage"]
    )
    assert restored.pipeline_id == "pid"


def test_restore_pipeline_context_wraps_failure() -> None:
    class _Boom:
        def get_pipeline_cache_dir(self, pipeline_id: str):  # noqa: ANN001
            raise RuntimeError("disk gone")

    state = PipelineStateManager(_Boom())
    resume = PipelineResumeManager(state)
    with pytest.raises(PipelineResumeError):
        resume.restore_pipeline_context("pid", ["graph_extraction"])


def test_load_stage_cache_data_returns_false_when_cache_empty(tmp_path) -> None:
    # Mapped stage but no cached payload -> reports nothing loaded.
    cache = _StubCacheManager(tmp_path)
    state = PipelineStateManager(cache)
    resume = PipelineResumeManager(state)
    ctx = _context("pid")
    loaded = resume._load_stage_cache_data("pid", "graph_extraction", ctx)
    assert loaded is False


# --- validate_pipeline_integrity -----------------------------------------


def test_validate_integrity_passes_when_all_cache_present(tmp_path) -> None:
    cache = _StubCacheManager(tmp_path)
    state = PipelineStateManager(cache)
    state.save_pipeline_metadata(
        _context("pid", [_stage_result("graph_extraction", "completed")])
    )
    # graph_extraction maps to the context attr "unit_extractions".
    cache.store[_key("unit_extractions", "graph_extraction")] = [
        TextUnitExtraction(text_unit_id="t1")
    ]
    resume = PipelineResumeManager(state)

    ok, errors = resume.validate_pipeline_integrity("pid")
    assert ok is True
    assert errors == []


def test_validate_integrity_reports_missing_cache(tmp_path) -> None:
    cache = _StubCacheManager(tmp_path)
    state = PipelineStateManager(cache)
    state.save_pipeline_metadata(
        _context("pid", [_stage_result("graph_extraction", "completed")])
    )
    # No cache seeded -> the key is missing.
    resume = PipelineResumeManager(state)

    ok, errors = resume.validate_pipeline_integrity("pid")
    assert ok is False
    assert any("unit_extractions" in e for e in errors)


def test_validate_integrity_returns_error_when_metadata_unloadable(
    tmp_path,
) -> None:
    state = PipelineStateManager(_StubCacheManager(tmp_path))
    resume = PipelineResumeManager(state)
    ok, errors = resume.validate_pipeline_integrity("missing")
    assert ok is False
    assert len(errors) == 1


def test_validate_integrity_skips_non_completed_and_unmapped(tmp_path) -> None:
    cache = _StubCacheManager(tmp_path)
    state = PipelineStateManager(cache)
    state.save_pipeline_metadata(
        _context(
            "pid",
            [
                # Failed stage -> not checked.
                _stage_result("graph_extraction", "failed"),
                # Completed but no cache mapping -> nothing to check.
                _stage_result("indexing", "completed"),
            ],
        )
    )
    resume = PipelineResumeManager(state)
    ok, errors = resume.validate_pipeline_integrity("pid")
    assert ok is True
    assert errors == []


# --- save/restore mapping parity --------------------------------------------


def test_save_and_restore_mappings_cover_the_same_outputs() -> None:
    from unified_kg_rag.application.ingestion.pipeline import DataIngestionPipeline

    saved = {
        stage: set(outputs)
        for stage, outputs in DataIngestionPipeline.STAGE_OUTPUT_MAPPING.items()
    }
    restored = {
        stage: set(outputs)
        for stage, outputs in PipelineResumeManager.STAGE_CACHE_MAPPING.items()
    }
    assert saved == restored


def test_resume_after_gleaning_restores_gleaned_relationships(tmp_path) -> None:
    # Gleaning adds relationships to extraction's records; a resume must
    # restore the gleaned records rather than fall back to extraction's
    # (which would drop the gleaned edges).
    from unified_kg_rag.application.ingestion.pipeline import DataIngestionPipeline
    from unified_kg_rag.domain.models import Relationship

    first = Relationship(id="r1", source_id="e1", target_id="e2")
    extracted = TextUnitExtraction(
        text_unit_id="t1", relationships=[first], rejected={"x": "ungrounded"}
    )
    gleaned = extracted.model_copy(
        update={
            "relationships": [
                first,
                Relationship(id="r2", source_id="e2", target_id="e3"),
            ],
            "gleaned": True,
        }
    )
    produced = {
        PipelineStageType.GRAPH_EXTRACTION: {"unit_extractions": [extracted]},
        PipelineStageType.GLEANING: {"unit_extractions": [gleaned]},
    }

    cache = _StubCacheManager(tmp_path)
    state = PipelineStateManager(cache)
    state.save_pipeline_metadata(
        _context(
            "pid",
            [
                _stage_result("graph_extraction", "completed"),
                _stage_result("gleaning", "completed"),
            ],
        )
    )
    # Write exactly what the pipeline's save path writes for each stage.
    for stage_type, outputs in produced.items():
        for attr in DataIngestionPipeline.STAGE_OUTPUT_MAPPING[stage_type]:
            cache.store[_key(attr, stage_type.value)] = outputs[attr]

    context = PipelineResumeManager(state).restore_pipeline_context(
        "pid", ["graph_extraction", "gleaning"]
    )
    (record,) = context.unit_extractions
    assert [r.id for r in record.relationships] == ["r1", "r2"]
    assert record.rejected == {"x": "ungrounded"}


# --- retrying failed runs and phased resumes ------------------------------


def test_handle_auto_resume_all_completed_resumes_at_the_next_stage() -> None:
    # A phased run: the previous phase completed through translation, so the
    # next phase resumes at graph_extraction, not at translation again.
    results = [
        {"stage_name": "document_parsing", "status": "completed"},
        {"stage_name": "translation", "status": "completed"},
    ]
    start, completed = PipelineResumeManager._handle_auto_resume(results)
    assert start == "graph_extraction"
    assert completed == ["document_parsing", "translation"]


def test_merge_drops_a_failed_result_of_an_earlier_attempt(tmp_path) -> None:
    # A failed (or unfinished) persisted result is not final: merging it into
    # a later attempt would fail every phase of the retry.
    state = PipelineStateManager(_StubCacheManager(tmp_path))
    state.save_pipeline_metadata(
        _context(
            "pid",
            [
                _stage_result("document_parsing"),
                _stage_result("graph_extraction", "failed"),
                _stage_result("graph_analysis"),
            ],
        )
    )
    retry = _context("pid", [])
    state.save_pipeline_metadata(retry)
    assert [r.stage_name for r in retry.stage_results] == ["document_parsing"]
    assert retry.status == PipelineStageStatus.COMPLETED


def test_merge_drops_results_downstream_of_a_rerun_stage(tmp_path) -> None:
    state = PipelineStateManager(_StubCacheManager(tmp_path))
    state.save_pipeline_metadata(
        _context(
            "pid",
            [
                _stage_result("document_parsing"),
                _stage_result("graph_extraction"),
                _stage_result("graph_analysis"),
            ],
        )
    )
    state.mark_rerun("graph_extraction")
    rerun = _context("pid", [_stage_result("graph_extraction", "running")])
    state.save_pipeline_metadata(rerun)
    assert [r.stage_name for r in rerun.stage_results] == [
        "document_parsing",
        "graph_extraction",
    ]


def test_validate_integrity_names_changed_loading_inputs(tmp_path) -> None:
    # A resume after a reset toggle (a document_loading input): the stages
    # from document_loading on are cached under other keys and run again,
    # which is said once instead of a missing-cache line per output.
    cache = _StubCacheManager(tmp_path)
    state = PipelineStateManager(cache)
    context = _context(
        "pid",
        [
            _stage_result("document_loading", "completed"),
            _stage_result("graph_extraction", "completed"),
        ],
    )
    context.incremental_delta = DocumentDelta(new=["d1"])
    context.incremental_loading_key = "documents-of-another-attempt"
    state.save_pipeline_metadata(context)
    resume = PipelineResumeManager(state)

    ok, errors = resume.validate_pipeline_integrity("pid")

    assert ok is False
    assert len(errors) == 1
    assert "document_loading settings changed" in errors[0]


def _saved_loading(tmp_path, corpus: str | None, settings_key: bool = True):
    """A pipeline whose delta was computed over ``corpus``, plus the manager
    of a later run (with the unchanged config) over another corpus."""
    state = PipelineStateManager(_StubCacheManager(tmp_path))
    resume = PipelineResumeManager(state)
    resume.corpus_fingerprint = "corpus-b"
    context = _context(
        "pid",
        [
            _stage_result("document_parsing", "completed"),
            _stage_result("document_loading", "completed"),
        ],
    )
    context.incremental_delta = DocumentDelta(new=["d1"])
    loading = PipelineStageType.DOCUMENT_LOADING
    context.incremental_loading_key = stage_cache_key(
        resume.config, loading, "documents", corpus
    )
    if settings_key:
        context.incremental_loading_settings_key = stage_cache_key(
            resume.config, loading, "documents"
        )
    state.save_pipeline_metadata(context)
    return resume


def test_validate_integrity_expects_a_changed_corpus_of_an_incremental_run(
    tmp_path,
) -> None:
    # Only the documents differ from those the delta was computed over: every
    # cache key names the corpus, none is missing by tampering, and the run
    # recomputes them under the delta: nothing to ask.
    resume = _saved_loading(tmp_path, "corpus-a")
    assert resume.validate_pipeline_integrity("pid") == (True, [])
    resume.determine_resume_strategy("pid")
    assert resume._rewind_level == logging.INFO


def test_validate_integrity_asks_when_a_setting_changed_with_the_corpus(
    tmp_path,
) -> None:
    resume = _saved_loading(tmp_path, "corpus-a")
    resume.config.indexing.max_document_attempts += 1
    ok, errors = resume.validate_pipeline_integrity("pid")
    assert ok is False and "document_loading settings changed" in errors[0]
    resume.determine_resume_strategy("pid")
    assert resume._rewind_level == logging.WARNING


def test_validate_integrity_asks_for_metadata_without_the_settings_key(
    tmp_path,
) -> None:
    # A run saved before the settings key existed cannot say what changed.
    resume = _saved_loading(tmp_path, "corpus-a", settings_key=False)
    ok, errors = resume.validate_pipeline_integrity("pid")
    assert ok is False and "document_loading settings changed" in errors[0]


def test_validate_integrity_still_checks_the_cache_of_an_unchanged_corpus(
    tmp_path,
) -> None:
    resume = _saved_loading(tmp_path, "corpus-b")
    ok, errors = resume.validate_pipeline_integrity("pid")
    assert ok is False and all("Missing cache" in e for e in errors)


def _saved_by(tmp_path, corpus: str, *, reset: bool, registry: bool = True):
    """A pipeline whose last run loaded ``corpus`` (with ``indexing.reset``
    as ``reset``), keyed as the pipeline records it, plus the manager of a
    plain later run over corpus-b."""
    state = PipelineStateManager(_StubCacheManager(tmp_path))
    resume = PipelineResumeManager(state)
    resume.corpus_fingerprint = "corpus-b"
    context = _context(
        "pid",
        [
            _stage_result("document_parsing", "completed"),
            _stage_result("document_loading", "completed"),
        ],
    )
    if registry:
        context.incremental_delta = DocumentDelta(new=["d1"])
    recorded = resume.config.model_copy(deep=True)
    recorded.indexing.reset = reset
    context.incremental_loading_key = loading_key(recorded, corpus)
    context.incremental_loading_settings_key = loading_settings_key(recorded)
    state.save_pipeline_metadata(context)
    return resume


@pytest.mark.parametrize("registry", [True, False])
@pytest.mark.parametrize("corpus", ["corpus-a", "corpus-b"])
def test_validate_integrity_expects_the_run_after_a_reset(
    tmp_path, corpus: str, registry: bool
) -> None:
    # The reset run's keys carry indexing.reset, the plain run's do not:
    # its stages run again by design, which is no question, except a
    # changed corpus without the registry (no delta decides).
    resume = _saved_by(tmp_path, corpus, reset=True, registry=registry)
    asks = corpus == "corpus-a" and not registry
    ok, errors = resume.validate_pipeline_integrity("pid")
    assert ok is not asks
    assert resume.integrity_reason == ("corpus" if asks else None)
    if not asks:
        assert errors == []
        resume.determine_resume_strategy("pid")
        assert resume._rewind_level == logging.INFO


def test_validate_integrity_names_a_changed_setting_after_a_reset(tmp_path) -> None:
    resume = _saved_by(tmp_path, "corpus-a", reset=True)
    resume.config.indexing.max_document_attempts += 1
    ok, errors = resume.validate_pipeline_integrity("pid")
    assert ok is False and "document_loading settings changed" in errors[0]
    assert resume.integrity_reason == "settings"


def test_validate_integrity_names_a_missing_cache(tmp_path) -> None:
    resume = _saved_by(tmp_path, "corpus-b", reset=False)
    ok, errors = resume.validate_pipeline_integrity("pid")
    assert ok is False and all("Missing cache" in e for e in errors)
    assert resume.integrity_reason == "cache"
    assert resume.validate_pipeline_integrity("missing") == (False, [ANY])
    assert resume.integrity_reason == "cache"
