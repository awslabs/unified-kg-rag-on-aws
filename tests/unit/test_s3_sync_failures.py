# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""S3 cache sync failures must fail the run, not degrade silently (AWS-free).

A re-run in a fresh task (or the next ``--enabled-stages`` window) resumes from
the stage checkpoints in S3. A swallowed upload/download error used to exit 0
and make the NEXT run fail with a misleading "missing stage" error.
"""

from __future__ import annotations

import logging
import signal
import time
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import boto3
import pytest
from boto3.exceptions import S3UploadFailedError
from moto import mock_aws

from tests.fixtures.bare_objects import bare_pipeline
from unified_kg_rag.adapters.aws.s3_cache import S3CacheManager
from unified_kg_rag.application.ingestion import pipeline_metrics
from unified_kg_rag.application.ingestion.pipeline import DataIngestionPipeline
from unified_kg_rag.domain.models import Config
from unified_kg_rag.domain.models.pipeline import PipelineContext, PipelineStageStatus
from unified_kg_rag.shared import AWSServiceError, CacheSyncError
from unified_kg_rag.shared.exceptions import (
    PipelineExecutionError,
    PipelineInterrupted,
)

pytestmark = pytest.mark.unit

_BUCKET = "test-cache-bucket"
_REGION = "us-east-1"


@pytest.fixture
def s3_setup():
    with mock_aws():
        session = boto3.Session(region_name=_REGION)
        session.client("s3").create_bucket(Bucket=_BUCKET)
        config = Config()
        config.aws.region_name = _REGION
        yield config, session


def _manager(config, session, bucket: str = _BUCKET) -> S3CacheManager:
    return S3CacheManager(
        config, boto_session=session, bucket_name=bucket, prefix="pipeline-runs"
    )


def _write_cache(root: Path, names: list[str]) -> None:
    for name in names:
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("{}", encoding="utf-8")


def test_cache_sync_error_is_an_aws_service_error() -> None:
    assert issubclass(CacheSyncError, AWSServiceError)


# --- upload ------------------------------------------------------------------


def test_partial_upload_raises_after_attempting_every_file(
    s3_setup, tmp_path, mocker
) -> None:
    config, session = s3_setup
    mgr = _manager(config, session)
    _write_cache(tmp_path, ["stageA/a.json", "stageA/b.json", "stageB/c.json"])
    real_upload = mgr._upload_file_to_s3
    attempted: list[str] = []

    def flaky(local_path: Path, s3_key: str) -> bool:
        attempted.append(s3_key)
        return False if s3_key.endswith("b.json") else real_upload(local_path, s3_key)

    mocker.patch.object(mgr, "_upload_file_to_s3", side_effect=flaky)
    with pytest.raises(CacheSyncError, match=r"upload .* 1/3 files.*stageA/b\.json"):
        mgr.sync_pipeline_to_s3("pid", tmp_path)
    assert len(attempted) == 3  # the failure did not short-circuit the rest


def test_upload_to_missing_bucket_raises(s3_setup, tmp_path) -> None:
    config, session = s3_setup
    _write_cache(tmp_path, ["stageA/a.json"])
    mgr = _manager(config, session, bucket="absent-bucket")
    # head_bucket fails inside the per-file upload, so it surfaces as a
    # per-file failure; either way the sync must raise.
    with pytest.raises(CacheSyncError, match=r"1/1 files in bucket 'absent-bucket'"):
        mgr.sync_pipeline_to_s3("pid", tmp_path)


def test_upload_failed_error_counts_as_file_failure(s3_setup, tmp_path, mocker) -> None:
    # boto3's managed upload_file raises S3UploadFailedError, not ClientError.
    config, session = s3_setup
    mgr = _manager(config, session)
    client = mocker.MagicMock()
    client.upload_file.side_effect = S3UploadFailedError("AccessDenied")
    mocker.patch.object(mgr, "_s3_client", client)
    f = tmp_path / "x.json"
    f.write_text("{}", encoding="utf-8")
    assert mgr._upload_file_to_s3(f, "k/x.json") is False


def test_connection_error_counts_as_file_failure(s3_setup, tmp_path, mocker) -> None:
    # An endpoint the upload's retries cannot reach raises a BotoCoreError,
    # which must surface as CacheSyncError like any other per-file failure.
    from botocore.exceptions import EndpointConnectionError

    mgr = _manager(*s3_setup)
    client = mocker.MagicMock()
    client.upload_file.side_effect = EndpointConnectionError(endpoint_url="https://s3")
    mgr._s3_client = client
    f = tmp_path / "llm-cache" / "x.json"
    f.parent.mkdir()
    f.write_text("{}")
    with pytest.raises(CacheSyncError):
        mgr.upload_file("p", tmp_path, f)


def test_failure_message_truncates_long_key_lists(s3_setup, tmp_path, mocker) -> None:
    config, session = s3_setup
    mgr = _manager(config, session)
    _write_cache(tmp_path, [f"stage/{i}.json" for i in range(8)])
    mocker.patch.object(mgr, "_upload_file_to_s3", return_value=False)
    with pytest.raises(CacheSyncError, match=r"8/8 files.* and 3 more"):
        mgr.sync_pipeline_to_s3("pid", tmp_path)


# --- download ----------------------------------------------------------------


def test_partial_download_raises(s3_setup, tmp_path, mocker) -> None:
    config, session = s3_setup
    mgr = _manager(config, session)
    src = tmp_path / "src"
    _write_cache(src, ["stageA/a.json", "stageB/b.json"])
    mgr.sync_pipeline_to_s3("pid", src)

    real_download = mgr._download_cache_file
    mocker.patch.object(
        mgr,
        "_download_cache_file",
        side_effect=lambda key, path: (
            False if key.endswith("b.json") else real_download(key, path)
        ),
    )
    with pytest.raises(CacheSyncError, match=r"download .* 1/2 files.*stageB/b\.json"):
        mgr.sync_pipeline_from_s3("pid", tmp_path / "dest")


def test_download_listing_failure_raises(s3_setup, tmp_path) -> None:
    config, session = s3_setup
    mgr = _manager(config, session, bucket="absent-bucket")
    with pytest.raises(CacheSyncError, match="from 's3://absent-bucket/"):
        mgr.sync_pipeline_from_s3("pid", tmp_path / "dest")


def test_download_with_no_remote_cache_is_not_an_error(s3_setup, tmp_path) -> None:
    # First phase of a fresh run: nothing in S3 yet is the expected state.
    config, session = s3_setup
    _manager(config, session).sync_pipeline_from_s3("fresh", tmp_path)
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("marker", ["cache/pid/", "cache/pid/stageA/"])
def test_download_skips_folder_marker_keys(s3_setup, tmp_path, marker) -> None:
    # Console-created "folders" are zero-byte keys ending in '/'; they are not
    # cache files and must not fail (or be counted by) the sync.
    config, session = s3_setup
    mgr = _manager(config, session)
    src = tmp_path / "src"
    _write_cache(src, ["stageA/a.json"])
    mgr.sync_pipeline_to_s3("pid", src)
    session.client("s3").put_object(Bucket=_BUCKET, Key=marker, Body=b"")

    dest = tmp_path / "dest"
    mgr.sync_pipeline_from_s3("pid", dest)
    assert [p.relative_to(dest).as_posix() for p in dest.rglob("*.json")] == [
        "stageA/a.json"
    ]
    assert (dest / "stageA" / "a.json").read_text(encoding="utf-8") == "{}"


def test_download_with_only_folder_marker_is_empty(s3_setup, tmp_path) -> None:
    config, session = s3_setup
    session.client("s3").put_object(Bucket=_BUCKET, Key="cache/pid/", Body=b"")
    _manager(config, session).sync_pipeline_from_s3("pid", tmp_path)
    assert list(tmp_path.iterdir()) == []


# --- pipeline wiring ---------------------------------------------------------


def _pipeline_with_failing_sync(tmp_path: Path, mocker) -> DataIngestionPipeline:
    pipe = bare_pipeline()
    pipe.config = Config()
    pipe.source_directory = tmp_path
    pipe.pipeline_config = SimpleNamespace(
        s3_sync_enabled=True, pipeline_id=None, resume_from_stage=None
    )
    pipe.cache_manager = mocker.MagicMock()
    pipe.cache_manager.get_pipeline_cache_dir.return_value = tmp_path
    pipe.s3_cache_manager = mocker.MagicMock()
    error = CacheSyncError("S3 cache upload failed for 1/1 files")
    pipe.s3_cache_manager.sync_pipeline_to_s3.side_effect = error
    pipe.s3_cache_manager.sync_pipeline_from_s3.side_effect = error
    return pipe


@pytest.mark.parametrize("direction", ["upload", "download"])
def test_pipeline_sync_propagates_without_success_log(
    tmp_path, mocker, caplog, direction
) -> None:
    pipe = _pipeline_with_failing_sync(tmp_path, mocker)
    with caplog.at_level(logging.INFO), pytest.raises(CacheSyncError):
        pipe._sync_cache_with_s3("pid", direction)
    assert "completed successfully" not in caplog.text


def test_pipeline_run_fails_when_download_sync_fails(tmp_path, mocker) -> None:
    pipe = _pipeline_with_failing_sync(tmp_path, mocker)
    with pytest.raises(PipelineExecutionError) as exc:
        pipe.run(tmp_path, pipeline_id="pid")
    assert isinstance(exc.value.__cause__, CacheSyncError)


def test_cli_exits_non_zero_on_sync_failure(mocker) -> None:
    from unified_kg_rag.application.cli import run_ingestion_pipeline as cli

    runner = mocker.MagicMock()
    runner.run.side_effect = PipelineExecutionError("Failed to run pipeline: sync")
    mocker.patch.object(cli, "CommandLineInterface")
    mocker.patch.object(cli, "IngestionPipelineRunner", return_value=runner)
    with pytest.raises(SystemExit) as exc:
        cli.main()
    assert exc.value.code == 1


def test_upload_failure_after_stages_logs_summary_then_raises(
    tmp_path, mocker, caplog
) -> None:
    pipe = _pipeline_with_failing_sync(tmp_path, mocker)
    pipe.state_manager = mocker.MagicMock()
    mocker.patch.object(pipeline_metrics, "create_pipeline_metrics")
    mocker.patch.object(pipeline_metrics, "emit_metrics")
    context = PipelineContext(
        pipeline_id="pid",
        config={},
        status=PipelineStageStatus.RUNNING,
        start_time=datetime(2026, 1, 1),
        source_directory=tmp_path,
    )

    with caplog.at_level(logging.INFO), pytest.raises(CacheSyncError):
        pipe._finalize_pipeline_execution(context, time.time())

    text = caplog.text
    assert "S3 cache upload failed after the pipeline stages finished" in text
    assert "PIPELINE SUMMARY" in text
    assert "Pipeline ID: pid" in text
    # Pipeline metadata was persisted locally before the upload was attempted.
    pipe.state_manager.save_pipeline_metadata.assert_called_once_with(context)


def test_a_failed_checkpoint_upload_between_stages_does_not_stop_the_run(
    tmp_path, mocker, caplog
) -> None:
    # The next upload retries the files; only the final upload fails the run.
    pipe = _pipeline_with_failing_sync(tmp_path, mocker)
    with caplog.at_level(logging.WARNING):
        pipe._upload_checkpoint("pid")
    assert "the next upload retries it" in caplog.text


def test_a_stop_during_a_checkpoint_write_waits_for_it(tmp_path, mocker) -> None:
    pipe = _pipeline_with_failing_sync(tmp_path, mocker)
    written: list[str] = []

    with pytest.raises(PipelineInterrupted) as exc:
        with pipe._checkpoint_write():
            pipe.request_stop(signal.SIGTERM)  # deferred: no raise here
            written.append("stage outputs")
    assert written == ["stage outputs"]
    assert exc.value.signum == signal.SIGTERM
    assert pipe._checkpointing is False


def test_a_stop_while_the_final_metadata_is_saved_waits_for_it(
    tmp_path, mocker
) -> None:
    # Regression: the stop raised inside the metadata's JSON serialization,
    # which pydantic wraps, so the run failed with PipelineStateError (exit
    # 1, 3 of 150 stops right after the run) instead of stopping (143).
    pipe = _pipeline_with_failing_sync(tmp_path, mocker)
    pipe.pipeline_config.s3_sync_enabled = False
    pipe.state_manager = mocker.MagicMock()
    mocker.patch.object(pipeline_metrics, "create_pipeline_metrics")
    mocker.patch.object(pipeline_metrics, "emit_metrics")
    saved: list[str] = []

    def save(context):  # type: ignore[no-untyped-def]
        pipe.request_stop(signal.SIGTERM)  # deferred: no raise here
        saved.append(context.pipeline_id)

    pipe.state_manager.save_pipeline_metadata.side_effect = save
    context = PipelineContext(
        pipeline_id="pid",
        config={},
        status=PipelineStageStatus.RUNNING,
        start_time=datetime(2026, 1, 1),
        source_directory=tmp_path,
    )
    with pytest.raises(PipelineInterrupted):
        pipe._finalize_pipeline_execution(context, time.time())
    assert saved == ["pid"]


def _stage_context(tmp_path: Path) -> PipelineContext:
    return PipelineContext(
        pipeline_id="pid",
        config={},
        status=PipelineStageStatus.RUNNING,
        start_time=datetime(2026, 1, 1),
        source_directory=tmp_path,
    )


def test_a_stop_while_the_stage_start_is_saved_waits_for_it(tmp_path, mocker) -> None:
    # Regression: the RUNNING result was saved outside _checkpoint_write, so
    # a stop raised inside its JSON serialization was wrapped by pydantic:
    # swallowed as a warning (the stage ran on) or a PipelineStateError
    # (exit 1, "Critical error saving pipeline metadata").
    pipe = _pipeline_with_failing_sync(tmp_path, mocker)
    pipe.state_manager = mocker.MagicMock()
    saved: list[str] = []

    def save(context, result):  # type: ignore[no-untyped-def]
        pipe.request_stop(signal.SIGTERM)  # deferred: no raise here
        saved.append(result.status.value)

    pipe.state_manager.update_stage_result.side_effect = save
    stage = mocker.MagicMock()
    stage.name = "graph_extraction"
    with pytest.raises(PipelineInterrupted):
        pipe._run_stage(stage, _stage_context(tmp_path))
    assert saved == [PipelineStageStatus.RUNNING.value]
    stage.execute.assert_not_called()
    assert pipe._checkpointing is False


def test_a_stop_while_a_failed_stage_is_saved_waits_for_it(tmp_path, mocker) -> None:
    pipe = _pipeline_with_failing_sync(tmp_path, mocker)
    pipe.state_manager = mocker.MagicMock()
    saved: list[str] = []

    def save(context, result):  # type: ignore[no-untyped-def]
        if result.status is PipelineStageStatus.FAILED:
            pipe.request_stop(signal.SIGTERM)  # deferred: no raise here
        saved.append(result.status.value)

    pipe.state_manager.update_stage_result.side_effect = save
    stage = mocker.MagicMock()
    stage.name = "graph_extraction"
    stage.execute.side_effect = RuntimeError("boom")
    with pytest.raises(PipelineInterrupted):
        pipe._run_stage(stage, _stage_context(tmp_path))
    assert saved == [
        PipelineStageStatus.RUNNING.value,
        PipelineStageStatus.FAILED.value,
    ]


def test_a_stop_while_a_crashed_stage_s_units_are_saved_waits_for_it(
    tmp_path, mocker
) -> None:
    from unified_kg_rag.application.ingestion.pipeline import DataIngestionPipeline
    from unified_kg_rag.domain.models import PipelineStageType

    pipe = _pipeline_with_failing_sync(tmp_path, mocker)
    pipe.state_manager = mocker.MagicMock()
    pipe.name_to_type_map = {"graph_extraction": PipelineStageType.GRAPH_EXTRACTION}
    saved: list[str] = []

    def save(context):  # type: ignore[no-untyped-def]
        pipe.request_stop(signal.SIGTERM)  # deferred: no raise here
        saved.append(context.pipeline_id)

    pipe.state_manager.save_pipeline_metadata.side_effect = save
    stage = mocker.MagicMock()
    stage.name = "graph_extraction"
    assert PipelineStageType.GRAPH_EXTRACTION in DataIngestionPipeline.ARTIFACT_STAGES
    with pytest.raises(PipelineInterrupted):
        pipe._mark_units_failed(stage, _stage_context(tmp_path))
    assert saved == ["pid"]
    assert pipe._checkpointing is False


def test_a_stop_while_a_refused_stage_is_saved_waits_for_it(tmp_path, mocker) -> None:
    pipe = _pipeline_with_failing_sync(tmp_path, mocker)
    pipe.state_manager = mocker.MagicMock()
    pipe._executed_stages = frozenset()
    mocker.patch.object(pipe, "_failed_corpus_stage", return_value="translation")
    saved: list[str] = []

    def save(context, result):  # type: ignore[no-untyped-def]
        pipe.request_stop(signal.SIGTERM)  # deferred: no raise here
        saved.append(result.status.value)

    pipe.state_manager.update_stage_result.side_effect = save
    stage = mocker.MagicMock()
    stage.name = "indexing"
    with pytest.raises(PipelineInterrupted):
        pipe._execute_stage(stage, _stage_context(tmp_path))
    assert saved == [PipelineStageStatus.FAILED.value]
    stage.execute.assert_not_called()


def test_a_refused_stage_names_the_pipeline_id_to_resume_with(tmp_path, mocker) -> None:
    pipe = _pipeline_with_failing_sync(tmp_path, mocker)
    pipe.state_manager = mocker.MagicMock()
    pipe._executed_stages = frozenset()
    pipe.pipeline_id = "pid-7"
    mocker.patch.object(pipe, "_failed_corpus_stage", return_value="translation")
    stage = mocker.MagicMock()
    stage.name = "indexing"
    result = pipe._execute_stage(stage, _stage_context(tmp_path))
    assert result.status is PipelineStageStatus.FAILED
    assert "resume with the same pipeline id ('pid-7')" in (result.error_message or "")


def test_checkpoint_writes_nest(tmp_path, mocker) -> None:
    # An inner write must not end the outer one's deferral, nor raise a stop
    # requested inside it before the outer write is done.
    pipe = _pipeline_with_failing_sync(tmp_path, mocker)
    written: list[str] = []
    with pytest.raises(PipelineInterrupted):
        with pipe._checkpoint_write():
            with pipe._checkpoint_write():
                pipe.request_stop(signal.SIGTERM)  # deferred
                written.append("inner")
            written.append("outer")
            pipe.request_stop(signal.SIGTERM)  # still deferred
            written.append("outer, after")
    assert written == ["inner", "outer", "outer, after"]
    assert pipe._checkpointing is False


def test_a_stop_wrapped_by_a_failed_save_still_stops_the_run(tmp_path, mocker) -> None:
    # Backstop: a stop that surfaced wrapped in another error (pydantic wraps
    # what a signal handler raises inside serialization) ends the run as a
    # stop (exit 143), its checkpoint uploaded, not as a crash (exit 1).
    from unified_kg_rag.shared.exceptions import PipelineStateError

    pipe = _pipeline_with_failing_sync(tmp_path, mocker)
    pipe.state_manager = mocker.MagicMock()
    pipe.state_manager.pipeline_exists.return_value = False
    pipe._prepare_new_run = mocker.MagicMock(return_value=(mocker.MagicMock(), None))
    pipe.s3_cache_manager.sync_pipeline_from_s3.side_effect = None
    mocker.patch.object(pipe, "_set_corpus_fingerprint")
    mocker.patch.object(pipe, "_validate_retired_scopes")
    mocker.patch.object(pipe, "_use_source_directory")
    pipe.pipeline_config.force_rebuild = False

    def execute(context, start):  # type: ignore[no-untyped-def]
        pipe._stop_signal = signal.SIGTERM  # the handler ran, its raise wrapped
        raise PipelineStateError("Critical error saving pipeline metadata")

    mocker.patch.object(pipe, "_execute_pipeline", side_effect=execute)
    with pytest.raises(PipelineInterrupted) as exc:
        pipe.run(tmp_path, pipeline_id="pid")
    assert exc.value.signum == signal.SIGTERM
    assert isinstance(exc.value.__cause__, PipelineStateError)
    pipe.s3_cache_manager.sync_pipeline_to_s3.assert_called_once_with("pid", tmp_path)


def test_a_wrapped_stop_uploads_its_checkpoint_before_the_lease_is_released(
    tmp_path, mocker
) -> None:
    # The backstop ran in _run, after the lease was given up: another run
    # could take the namespace and download the checkpoint before this one
    # uploaded it.
    from contextlib import contextmanager

    from unified_kg_rag.shared.exceptions import PipelineStateError

    pipe = _pipeline_with_failing_sync(tmp_path, mocker)
    pipe.state_manager = mocker.MagicMock()
    pipe.state_manager.pipeline_exists.return_value = False
    pipe._prepare_new_run = mocker.MagicMock(return_value=(mocker.MagicMock(), None))
    pipe.s3_cache_manager.sync_pipeline_from_s3.side_effect = None
    mocker.patch.object(pipe, "_set_corpus_fingerprint")
    mocker.patch.object(pipe, "_validate_retired_scopes")
    mocker.patch.object(pipe, "_use_source_directory")
    pipe.pipeline_config.force_rebuild = False
    events: list[str] = []

    @contextmanager
    def lease():  # type: ignore[no-untyped-def]
        events.append("lease taken")
        try:
            yield None
        finally:
            events.append("lease released")

    mocker.patch.object(pipe, "_namespace_lease", side_effect=lease)
    pipe.s3_cache_manager.sync_pipeline_to_s3.side_effect = lambda *args: events.append(
        "checkpoint uploaded"
    )

    def execute(context, start):  # type: ignore[no-untyped-def]
        pipe._stop_signal = signal.SIGTERM  # the handler ran, its raise wrapped
        raise PipelineStateError("Critical error saving pipeline metadata")

    mocker.patch.object(pipe, "_execute_pipeline", side_effect=execute)
    with pytest.raises(PipelineInterrupted) as exc:
        pipe.run(tmp_path, pipeline_id="pid")
    assert isinstance(exc.value.__cause__, PipelineStateError)
    assert events == ["lease taken", "checkpoint uploaded", "lease released"]
    assert pipe._checkpointing is False


def test_a_stop_request_does_no_io(tmp_path, mocker) -> None:
    # The signal handler runs wherever the main thread was, possibly inside
    # ThreadPoolExecutor.submit holding its global lock, which an S3 upload
    # (s3transfer submits to a pool) would wait on forever.
    pipe = _pipeline_with_failing_sync(tmp_path, mocker)
    pipe._checkpoint_id = "pid"
    with pytest.raises(PipelineInterrupted):
        pipe.request_stop(signal.SIGTERM)
    pipe.s3_cache_manager.sync_pipeline_to_s3.assert_not_called()
    # A stop is not a stage failure that ``except Exception`` would record.
    assert not issubclass(PipelineInterrupted, Exception)


def test_a_stopped_run_uploads_its_checkpoint_as_it_unwinds(tmp_path, mocker) -> None:
    # A failed upload does not keep the run from stopping.
    pipe = _pipeline_with_failing_sync(tmp_path, mocker)
    pipe.state_manager = mocker.MagicMock()
    pipe.state_manager.pipeline_exists.return_value = False
    pipe._prepare_new_run = mocker.MagicMock(return_value=(mocker.MagicMock(), None))
    pipe.s3_cache_manager.sync_pipeline_from_s3.side_effect = None
    mocker.patch.object(pipe, "_set_corpus_fingerprint")
    mocker.patch.object(pipe, "_validate_retired_scopes")
    mocker.patch.object(pipe, "_use_source_directory")
    pipe.pipeline_config.force_rebuild = False

    def execute(context, start):  # type: ignore[no-untyped-def]
        pipe.request_stop(signal.SIGTERM)

    mocker.patch.object(pipe, "_execute_pipeline", side_effect=execute)
    with pytest.raises(PipelineInterrupted):
        pipe.run(tmp_path, pipeline_id="pid")
    pipe.s3_cache_manager.sync_pipeline_to_s3.assert_called_once_with("pid", tmp_path)


def test_cli_exits_128_plus_the_signal_on_a_stop(mocker) -> None:
    from unified_kg_rag.application.cli import run_ingestion_pipeline as cli

    runner = mocker.MagicMock()
    runner.run.side_effect = PipelineInterrupted(signal.SIGTERM)
    runner.pipeline.next_run_writes_from = 0.0  # the next run need not wait
    mocker.patch.object(cli, "CommandLineInterface")
    mocker.patch.object(cli, "IngestionPipelineRunner", return_value=runner)
    with pytest.raises(SystemExit) as exc:
        cli.main()
    assert exc.value.code == 143


def test_a_second_stop_while_a_wrapped_stop_closes_attempts_waits_for_it(
    tmp_path, mocker
) -> None:
    # A second SIGTERM landing while the wrapped stop closes the processing
    # attempts is deferred (``_checkpointing``): it must not raise out of the
    # close and skip the checkpoint upload under the lease.
    from contextlib import contextmanager

    from unified_kg_rag.shared.exceptions import PipelineStateError

    pipe = _pipeline_with_failing_sync(tmp_path, mocker)
    pipe.state_manager = mocker.MagicMock()
    pipe.state_manager.pipeline_exists.return_value = False
    pipe._prepare_new_run = mocker.MagicMock(return_value=(mocker.MagicMock(), None))
    pipe.s3_cache_manager.sync_pipeline_from_s3.side_effect = None
    mocker.patch.object(pipe, "_set_corpus_fingerprint")
    mocker.patch.object(pipe, "_validate_retired_scopes")
    mocker.patch.object(pipe, "_use_source_directory")
    pipe.pipeline_config.force_rebuild = False
    events: list[str] = []

    @contextmanager
    def lease():  # type: ignore[no-untyped-def]
        events.append("lease taken")
        try:
            yield None
        finally:
            events.append("lease released")

    mocker.patch.object(pipe, "_namespace_lease", side_effect=lease)
    pipe.s3_cache_manager.sync_pipeline_to_s3.side_effect = lambda *args: events.append(
        "checkpoint uploaded"
    )

    def execute(context, start):  # type: ignore[no-untyped-def]
        pipe._stop_signal = signal.SIGTERM  # the handler ran, its raise wrapped
        raise PipelineStateError("Critical error saving pipeline metadata")

    def close(context, lease_):  # type: ignore[no-untyped-def]
        if pipe._stop_signal is not None:
            pipe.request_stop(signal.SIGTERM)  # the second stop, mid-close
        events.append("attempts closed")

    mocker.patch.object(pipe, "_execute_pipeline", side_effect=execute)
    mocker.patch.object(pipe, "_close_attempts", side_effect=close)
    with pytest.raises(PipelineInterrupted):
        pipe.run(tmp_path, pipeline_id="pid")
    assert events == [
        "lease taken",
        "attempts closed",
        "checkpoint uploaded",
        "lease released",
    ]
