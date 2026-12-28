# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""A pipeline id run again on the embedded stores (``backend: local``).

A finished pipeline id run again resumes: it restores its delta and its
stages' cached outputs. Three ways that went wrong:

- Another pipeline id wrote a document of the delta since (left it PENDING
  or FAILED under other settings, or removed and retried it): the restored
  delta still read as applying, and the rerun indexed the document over
  that run's artifacts. The registry records which pipeline id wrote each
  record (``DocStatusRecord.written_by``), and a record of the delta another
  pipeline id wrote makes the resume compute the delta again.
- A stage recorded failed text units: the restored output recorded their
  documents FAILED once more without extracting them again, so each rerun
  counted one more failure until the documents were excluded for good. The
  resume starts at the earliest such stage instead.
- The corpus went back to an earlier state, a file of it failing to parse
  again: the parse of that state came from the cache and the failed files from
  the last run, which had none, so the file read as removed and an incremental
  run deleted what it gave before.
"""

from __future__ import annotations

import shutil
from collections.abc import Callable
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest
from botocore.exceptions import NoCredentialsError

from tests.fixtures.doc_status_records import all_records
from tests.fixtures.fakes.model_servers import FakeOllama, ModelRejects
from tests.integration import test_embedded_e2e as e2e
from tests.integration.test_ingestion_stages import _source_text
from tests.integration.test_name_variant_convergence import _Died, _dying, _respond
from unified_kg_rag.adapters.storage.sqlite_graph_indexer import SQLiteGraphIndexer
from unified_kg_rag.application.ingestion.pipeline import DataIngestionPipeline
from unified_kg_rag.domain.models import (
    Config,
    PipelineConfig,
    PipelineStageStatus,
    PipelineStageType,
)
from unified_kg_rag.domain.models.config import ChunkingStrategy, ChunkLengthUnit
from unified_kg_rag.shared import PipelineExecutionError

pytestmark = pytest.mark.integration

_EXTRACTION = "extraction expert"


def _setup(
    tmp: Path,
    fails: Callable[[str], bool],
    error: Callable[[], Exception] = ModelRejects,
) -> tuple[Config, Any, dict[str, bool]]:
    """Embedded config + providers whose extraction fails on the units
    ``fails`` matches while ``failing["on"]`` (with ``error()``, by default
    a request the model rejects for its content: the unit's own failure)."""
    config = e2e._config(tmp / "stores", tmp / "viz")
    config.processing.claim_extraction.enabled = True
    config.processing.document_parsing.source_scope = "rerun-corpus"
    failing = {"on": False}

    def respond(system: str, human: str) -> str:
        if failing["on"] and _EXTRACTION in system and fails(_source_text(human)):
            raise error()
        return _respond(system, human)

    providers = e2e._providers(
        config, FakeOllama(respond, "x", e2e.DIM), e2e.FakeCrossEncoder("r")
    )
    return config, providers, failing


def _write_corpus(source: Path, files: dict[str, str]) -> None:
    if source.exists():
        shutil.rmtree(source)
    source.mkdir(parents=True)
    for name, text in files.items():
        (source / name).write_text(text)


# --- another pipeline id wrote a document of the delta -----------------------

_D6 = "Acme Inc and Buyer and Depot trade goods 1."


def _relationship_descriptions(
    tmp: Path, text: str, steps: list[tuple[bool, str, str]]
) -> list[str]:
    """Run (gleaning on, pipeline id, how: "" / "kill" / "fail") steps over
    one document; the stored relationship descriptions."""
    config, providers, failing = _setup(
        tmp, lambda unit: "today" in unit and "Acme" not in unit
    )
    config.processing.gleaning.max_rounds = 1
    source = tmp / "corpus"
    _write_corpus(source, {"d6.txt": text})
    for gleaning, pipeline_id, how in steps:
        config.processing.gleaning.enabled = gleaning
        failing["on"] = how == "fail"
        if how == "kill":
            dying = _dying("upsert_relationships", 1, True, SQLiteGraphIndexer)
            with (
                patch.object(SQLiteGraphIndexer, "upsert_relationships", dying),
                pytest.raises(_Died),
            ):
                e2e._ingest(config, providers, source, tmp / pipeline_id)
        else:
            e2e._ingest(config, providers, source, tmp / pipeline_id)
    failing["on"] = False
    stored = e2e._stored(
        config, providers, config.indexing.opensearch.relationships_index_prefix
    )
    return sorted(r["_source"].get("description", "") for r in stored)


@pytest.mark.parametrize("how", ["kill", "fail"])
def test_a_rerun_pipeline_id_recomputes_a_delta_another_id_left_half_written(
    tmp_path: Path, how: str
) -> None:
    # P1 indexes d6; C (gleaning on) leaves it PENDING (killed while writing)
    # or FAILED (a unit failed); P1 run again must not index its old delta
    # over C's gleaned edge.
    text = _D6 + " Nobody trades cash 2 today." if how == "fail" else _D6
    full = _relationship_descriptions(tmp_path / "full", text, [(False, "F", "")])
    rerun = _relationship_descriptions(
        tmp_path / "inc",
        text,
        [(False, "P1", ""), (True, "C", how), (False, "P1", "")],
    )
    assert rerun == full


_D1 = "Acme LLC trade goods 2. Acme Inc and Acme LLC and Buyer trade cash 2."
_D5 = (
    "Acme LLC and Acme and Acme Inc trade goods 3. "
    "Acme and Depot and Buyer trade parts 2."
)


def _entities(tmp: Path, steps: list[tuple[dict[str, str], str, str]]) -> list[tuple]:
    """Run (corpus, pipeline id, how: "" / "fail" / "die") steps; the
    stored entities."""
    config, providers, failing = _setup(tmp, lambda unit: "Acme Inc" in unit)
    source = tmp / "corpus"
    run_stage = DataIngestionPipeline._run_stage

    def dying(self: Any, stage: Any, context: Any) -> Any:
        if stage.name == "graph_extraction":
            raise _Died
        return run_stage(self, stage, context)

    for corpus, pipeline_id, how in steps:
        _write_corpus(source, corpus)
        failing["on"] = how == "fail"
        if how == "die":
            with (
                patch.object(DataIngestionPipeline, "_run_stage", dying),
                pytest.raises(_Died),
            ):
                e2e._ingest(config, providers, source, tmp / pipeline_id)
        else:
            e2e._ingest(config, providers, source, tmp / pipeline_id)
        failing["on"] = False
    graph = providers.build_graph_indexer()
    try:
        ids = [entity_id for entity_id, _ in graph.read_entity_names()]
        return sorted(
            (e.id, e.name, e.type, e.description) for e in graph.read_entities(ids)
        )
    finally:
        graph.close()


@pytest.mark.parametrize("how", ["fail", "die"])
def test_a_rerun_pipeline_id_recomputes_a_delta_another_id_removed_and_retried(
    tmp_path: Path, how: str
) -> None:
    # P1 deletes d1 (re-keying the shared entity), P2 attempts d1 again
    # without committing it; P0 run again must not index d1 from outputs
    # resolved against its first run's store.
    both = {"d1.txt": _D1, "d5.txt": _D5}
    full = _entities(tmp_path / "full", [(both, "F", "")])
    rerun = _entities(
        tmp_path / "inc",
        [
            (both, "P0", ""),
            ({"d5.txt": _D5}, "P1", ""),
            (both, "P2", how),
            (both, "P0", ""),
        ],
    )
    assert rerun == full


# --- a stage recorded failed text units --------------------------------------

_FAILING = "Acme LLC and Acme Corp trade goods 3. Acme Inc and Acme Corp trade cash 3."


def _failing_document_states(
    tmp: Path,
    steps: list[tuple[str, bool]],
    *,
    gleaning: bool,
    reset: bool = False,
    max_failures: int = 3,
    error: Callable[[], Exception] = ModelRejects,
) -> list[tuple[str, int]]:
    """Run (pipeline id, extraction failing) steps; d5's (status, failure
    count) after each."""
    config, providers, failing = _setup(tmp, lambda unit: "Acme Corp" in unit, error)
    config.indexing.reset = reset
    config.indexing.max_document_failures = max_failures
    chunking = config.processing.chunking
    chunking.chunker_type = ChunkingStrategy.SIMPLE
    # The sizes below count characters.
    chunking.length_unit = ChunkLengthUnit.CHARS
    chunking.fallback_chunk_size, chunking.chunk_overlap = 60, 0
    chunking.min_chunk_size = 1
    config.processing.gleaning.enabled = gleaning
    config.processing.gleaning.max_rounds = 1
    source = tmp / "corpus"
    _write_corpus(
        source,
        {
            "d5.txt": _FAILING,
            "d4.txt": "Acme LLC trade cash 3. Buyer and Acme Inc trade goods 2.",
        },
    )
    seen = []
    for pipeline_id, fail in steps:
        failing["on"] = fail
        e2e._ingest(config, providers, source, tmp / pipeline_id)
        registry = providers.build_doc_status()
        (record,) = [r for r in all_records(registry) if r.file_path == "d5.txt"]
        if not seen:
            # The first run wrote every record and names itself on them.
            assert {r.written_by for r in all_records(registry)} == {pipeline_id}
        seen.append((record.status.value, record.failure_count))
    return seen


@pytest.mark.parametrize("gleaning", [False, True])
@pytest.mark.parametrize("reruns", [0, 2])
def test_a_rerun_pipeline_id_retries_its_failed_units(
    tmp_path: Path, reruns: int, gleaning: bool
) -> None:
    # P1 fails on a unit of d5; P1 run again (the model is back) retries
    # it instead of recording d5 FAILED again, so a later run finds it
    # processed rather than excluded after max_document_failures.
    steps = [("P1", True), *[("P1", False)] * reruns, ("F", False)]
    seen = _failing_document_states(tmp_path, steps, gleaning=gleaning)
    assert seen[-1] == ("processed", 0), seen
    assert all(count <= 1 for _, count in seen), seen


def test_a_rerun_reset_pipeline_id_retries_its_failed_units(tmp_path: Path) -> None:
    # A reset's resume skips the delta check: the failed-stage rewind still
    # applies.
    seen = _failing_document_states(
        tmp_path, [("P1", True), ("P1", False)], gleaning=False, reset=True
    )
    assert seen == [("failed", 1), ("processed", 0)], seen


def test_a_rerun_pipeline_id_stops_retrying_at_max_document_failures(
    tmp_path: Path,
) -> None:
    # Each rerun rewound to the failed stage and counted one more failure,
    # past indexing.max_document_failures (2): the limit a fresh pipeline
    # id applies. The rerun now diffs again and skips d5.
    seen = _failing_document_states(
        tmp_path, [("P1", True)] * 4, gleaning=False, max_failures=2
    )
    assert seen == [("failed", 1), ("failed", 2), ("failed", 2), ("failed", 2)], seen


@pytest.mark.parametrize(
    "error",
    [
        lambda: ConnectionError("connection reset"),
        lambda: RuntimeError("model down"),
        NoCredentialsError,
    ],
    ids=["connection", "runtime", "credentials"],
)
def test_a_unit_failing_for_no_error_of_its_own_counts_no_failure(
    tmp_path: Path, error: Callable[[], Exception]
) -> None:
    # Another document of the run succeeds, so the run reaches the indexing
    # stage, which counted d5's failure whatever its error: an outage over
    # max_document_failures same-pid reruns excluded d5 for good.
    seen = _failing_document_states(
        tmp_path,
        [("P1", True)] * 3 + [("P1", False)],
        gleaning=False,
        max_failures=2,
        error=error,
    )
    assert seen == [("failed", 0)] * 3 + [("processed", 0)], seen


def test_a_rerun_pipeline_id_does_not_record_a_stage_it_no_longer_runs(
    tmp_path: Path,
) -> None:
    # P1 fails gleaning d5; P1 run again with gleaning off re-extracted d5
    # but still recorded it FAILED for the restored gleaning failure. The
    # model rejects d5's requests only: a known-good request it answers
    # makes the rejection d5's own (rejecting every request is a setting).
    config = e2e._config(tmp_path / "stores", tmp_path / "viz")
    config.processing.document_parsing.source_scope = "rerun-corpus"
    config.processing.gleaning.max_rounds = 1

    def respond(system: str, human: str) -> str:
        if (
            config.processing.gleaning.enabled
            and "refinement specialist" in system
            and "Acme Corp" in human
        ):
            raise ModelRejects()
        return _respond(system, human)

    providers = e2e._providers(
        config, FakeOllama(respond, "x", e2e.DIM), e2e.FakeCrossEncoder("r")
    )
    source = tmp_path / "corpus"
    _write_corpus(source, {"d5.txt": _FAILING})
    states = []
    infos: list[str] = []
    for gleaning in (True, False):
        config.processing.gleaning.enabled = gleaning
        e2e._ingest(config, providers, source, tmp_path / "P1")
        (record,) = all_records(providers.build_doc_status())
        states.append((record.status.value, record.failure_count))
        infos.append(record.error_info or "")
    # Gleaning alone failed: indexed, recorded FAILED once, uncounted.
    assert states == [("failed", 0), ("processed", 0)], states
    assert infos[0].startswith("indexed with the ungleaned extraction"), infos


def test_an_explicit_resume_point_is_kept_past_a_failed_stage(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    # The failed-stage rewind overrode --resume-from-stage; the other
    # rewinds of an auto resume keep it. It is kept, with a warning.
    config, providers, failing = _setup(tmp_path, lambda unit: "Acme Corp" in unit)
    source = tmp_path / "corpus"
    _write_corpus(source, {"d5.txt": _FAILING, "d4.txt": "Buyer and Acme LLC trade."})
    failing["on"] = True
    e2e._ingest(config, providers, source, tmp_path / "P1")
    failing["on"] = False
    pipeline = DataIngestionPipeline(
        config,
        PipelineConfig(
            stages_enabled=dict.fromkeys(PipelineStageType, True),
            local_directory=tmp_path / "P1",
        ),
        source_directory=source,
        providers=providers,
    )
    try:
        with caplog.at_level("WARNING"):
            pipeline.run(source, pipeline_id="P1", resume_from_stage="indexing")
    finally:
        pipeline.close()
    (record,) = [
        r for r in all_records(providers.build_doc_status()) if r.file_path == "d5.txt"
    ]
    assert (record.status.value, record.failure_count) == ("failed", 2)
    assert "resuming from 'indexing' as asked" in caplog.text


def test_an_indexing_only_rerun_does_not_count_a_disabled_stage_again(
    tmp_path: Path,
) -> None:
    # Indexing alone run again on the restored output of a stage that failed
    # on d5 recorded d5 FAILED once more each time, without retrying it,
    # until indexing.max_document_failures excluded it. It is refused.
    config, providers, failing = _setup(tmp_path, lambda unit: "Acme Corp" in unit)
    source = tmp_path / "corpus"
    _write_corpus(source, {"d5.txt": _FAILING, "d4.txt": "Buyer and Acme LLC trade."})
    failing["on"] = True
    e2e._ingest(config, providers, source, tmp_path / "P1")
    failing["on"] = False
    pipeline = DataIngestionPipeline(
        config,
        PipelineConfig(
            stages_enabled={
                stage: stage is PipelineStageType.INDEXING
                for stage in PipelineStageType
            },
            local_directory=tmp_path / "P1",
        ),
        source_directory=source,
        providers=providers,
    )
    try:
        with pytest.raises(PipelineExecutionError, match="graph_extraction") as raised:
            pipeline.run(source, pipeline_id="P1")
    finally:
        pipeline.close()
    # Said once ("Failed to run pipeline: Pipeline resume failed: ..." before).
    assert str(raised.value).startswith("Pipeline resume failed: "), raised.value
    (record,) = [
        r for r in all_records(providers.build_doc_status()) if r.file_path == "d5.txt"
    ]
    assert (record.status.value, record.failure_count) == ("failed", 1)


def test_an_explicit_indexing_only_rerun_warns_and_counts_again(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    # --resume-from-stage indexing on a finished pipeline id, indexing alone
    # enabled: the explicit point is kept, and the indexing stage records d5
    # FAILED once more without retrying it. That count came with no word
    # (the refusal looked for indexing in the stages restored before it).
    config, providers, failing = _setup(tmp_path, lambda unit: "Acme Corp" in unit)
    source = tmp_path / "corpus"
    _write_corpus(source, {"d5.txt": _FAILING, "d4.txt": "Buyer and Acme LLC trade."})
    failing["on"] = True
    e2e._ingest(config, providers, source, tmp_path / "P1")
    failing["on"] = False
    pipeline = DataIngestionPipeline(
        config,
        PipelineConfig(
            stages_enabled={
                stage: stage is PipelineStageType.INDEXING
                for stage in PipelineStageType
            },
            local_directory=tmp_path / "P1",
        ),
        source_directory=source,
        providers=providers,
    )
    try:
        with caplog.at_level("WARNING"):
            pipeline.run(source, pipeline_id="P1", resume_from_stage="indexing")
    finally:
        pipeline.close()
    assert (
        "'graph_extraction' failed on 2 text units and is not enabled in this run"
        in caplog.text
    )
    (record,) = [
        r for r in all_records(providers.build_doc_status()) if r.file_path == "d5.txt"
    ]
    assert (record.status.value, record.failure_count) == ("failed", 2)


# --- the corpus went back to an earlier state --------------------------------


@pytest.mark.parametrize("registry", [True, False], ids=["registry", "full-build"])
def test_a_cached_parse_is_restored_with_the_files_it_failed_on(
    tmp_path: Path, registry: bool
) -> None:
    config, providers, _ = _setup(tmp_path, lambda _unit: False)
    config.providers.doc_status.enabled = registry
    good = {
        "a.txt": "Acme Inc and Depot trade goods 1.",
        "b.txt": "Carrier and Buyer trade parts 2.",
        "c.txt": "Acme Inc and Buyer trade cash 3.",
    }
    # An empty file fails to parse.
    broken = {**good, "b.txt": ""}
    source = tmp_path / "corpus"

    def run(files: dict[str, str]) -> Any:
        _write_corpus(source, files)
        context = e2e._ingest(config, providers, source, tmp_path / "nightly")
        assert context.status is PipelineStageStatus.COMPLETED, e2e._errors(context)
        assert context.global_metrics.total_files_failed == len(
            context.failed_source_files
        )
        return context

    def held() -> set[str | None]:
        return {r.file_path for r in all_records(providers.build_doc_status())}

    failed = [str(source / "b.txt")]
    assert run(good).failed_source_files == []
    assert run(broken).failed_source_files == failed
    later = {**good, "later.txt": "Initech and Depot trade cash 4."}
    assert run(later).failed_source_files == []

    again = run(broken)

    assert again.failed_source_files == failed
    if registry:
        # What the file gave before is kept; the file that is gone is deleted.
        assert held() == set(good)
        assert len(again.incremental_delta.deleted) == 1
        assert {"Carrier", "Buyer"} <= e2e._entity_names(providers)
        assert "Initech" not in e2e._entity_names(providers)
    # And the state without a failed file names none.
    fixed = run(good)
    assert fixed.failed_source_files == []
    if registry:
        assert fixed.incremental_delta.is_empty
        assert held() == set(good)
