# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""``run-eval`` with ``s3://`` dataset and outputs paths (moto-mocked S3).

Covers the S3 transfer helpers (URI validation, download, directory upload
with SSE) and the ``EvaluationRunner`` flow: an ``s3://`` dataset is
downloaded, an ``s3://`` outputs directory is uploaded, and a failed upload
exits non-zero while keeping the local results.
"""

from __future__ import annotations

import asyncio
import inspect
import json
from pathlib import Path

import boto3
import pytest
from moto import mock_aws

from unified_kg_rag.adapters.aws import s3_transfer
from unified_kg_rag.adapters.aws.s3_transfer import (
    download_s3_object,
    is_s3_uri,
    parse_s3_uri,
    upload_directory_to_s3,
)
from unified_kg_rag.application.cli import run_evaluation
from unified_kg_rag.domain.models import Config
from unified_kg_rag.domain.models.config import S3EncryptionType
from unified_kg_rag.shared import AWSServiceError, ConfigurationError

pytestmark = pytest.mark.unit

REGION = "us-east-1"
BUCKET = "eval-bucket"
DATASET = [{"question": "Who ships the goods?", "answer": "Vendor"}]


@pytest.fixture
def s3(monkeypatch):
    monkeypatch.setenv("AWS_DEFAULT_REGION", REGION)
    with mock_aws():
        client = boto3.client("s3", region_name=REGION)
        client.create_bucket(Bucket=BUCKET)
        yield client


@pytest.fixture
def eval_config(mocker) -> Config:
    config = Config()
    config.aws.region_name = REGION
    config.evaluation.enabled_evaluators = []
    mocker.patch.object(run_evaluation, "load_cli_config", return_value=config)
    mocker.patch.object(run_evaluation, "display_ascii_art")
    return config


class _Chain:
    async def ainvoke(self, inputs, config=None):
        meta = {"search_strategy": "local", "processing_time": 0.1}
        return {"answer": "Vendor", "sources": [], "metadata": meta}

    async def abatch(self, inputs, config=None):
        return [await self.ainvoke(i) for i in inputs]


def _args(*argv: str):
    parser = run_evaluation.CommandLineInterface._setup_arguments()
    return parser.parse_args(list(argv))


def _keys(s3, prefix: str = "") -> list[str]:
    resp = s3.list_objects_v2(Bucket=BUCKET, Prefix=prefix)
    return sorted(obj["Key"] for obj in resp.get("Contents", []))


# --- URI parsing ----------------------------------------------------------


def test_is_s3_uri() -> None:
    assert is_s3_uri("s3://b/k")
    assert not is_s3_uri("data/eval.json")
    assert not is_s3_uri(Path("s3://b/k"))
    assert not is_s3_uri(None)
    # The scheme is case-insensitive, as for the schema and seed sources.
    assert is_s3_uri("S3://b/k")
    assert parse_s3_uri("S3://my-bucket/k.json", require_key=True) == (
        "my-bucket",
        "k.json",
    )


def test_parse_s3_uri_object_and_prefix() -> None:
    assert parse_s3_uri("s3://my-bucket/eval/data.json", require_key=True) == (
        "my-bucket",
        "eval/data.json",
    )
    assert parse_s3_uri("s3://my-bucket/eval/out/", require_key=False) == (
        "my-bucket",
        "eval/out",
    )
    assert parse_s3_uri("s3://my-bucket", require_key=False) == ("my-bucket", "")


@pytest.mark.parametrize(
    ("uri", "require_key"),
    [
        ("s3://", True),
        ("s3:///key.json", True),
        ("s3://Bad_Bucket/key.json", True),
        ("s3://my-bucket", True),
        ("s3://my-bucket/", True),
        ("s3://my-bucket/eval/", True),
        ("s3://ab/out/", False),
        ("https://my-bucket/key.json", True),
    ],
)
def test_parse_s3_uri_rejects_malformed(uri: str, require_key: bool) -> None:
    with pytest.raises(ConfigurationError):
        parse_s3_uri(uri, require_key=require_key)


# --- transfer helpers -----------------------------------------------------


def test_download_s3_object(s3, tmp_path: Path) -> None:
    s3.put_object(Bucket=BUCKET, Key="eval/data.json", Body=b"[]")
    local = download_s3_object(
        s3, f"s3://{BUCKET}/eval/data.json", tmp_path / "x" / "d.json"
    )
    assert local.read_bytes() == b"[]"


def test_download_missing_object_raises(s3, tmp_path: Path) -> None:
    with pytest.raises(AWSServiceError, match="eval/missing.json"):
        download_s3_object(s3, f"s3://{BUCKET}/eval/missing.json", tmp_path / "d")


def test_upload_directory_applies_sse(s3, tmp_path: Path) -> None:
    config = Config()
    config.aws.s3.encryption.encryption_type = S3EncryptionType.AES256
    (tmp_path / "sub").mkdir()
    (tmp_path / "a.json").write_text("{}")
    (tmp_path / "sub" / "b.json").write_text("{}")
    uploaded = upload_directory_to_s3(s3, tmp_path, f"s3://{BUCKET}/out/", config)
    assert uploaded == [f"s3://{BUCKET}/out/a.json", f"s3://{BUCKET}/out/sub/b.json"]
    head = s3.head_object(Bucket=BUCKET, Key="out/a.json")
    assert head["ServerSideEncryption"] == "AES256"


def test_upload_to_missing_bucket_raises(s3, tmp_path: Path) -> None:
    (tmp_path / "a.json").write_text("{}")
    with pytest.raises(AWSServiceError, match="1/1"):
        upload_directory_to_s3(s3, tmp_path, "s3://no-such-bucket/out", Config())


# --- EvaluationRunner -----------------------------------------------------


async def test_runner_downloads_dataset_and_uploads_outputs(s3, eval_config) -> None:
    uri = f"s3://{BUCKET}/eval/data.json"
    s3.put_object(Bucket=BUCKET, Key="eval/data.json", Body=json.dumps(DATASET))
    args = _args("--data-path", uri, "--output-directory", f"s3://{BUCKET}/out/")
    assert args.data_path == uri  # not collapsed to a Path

    runner = run_evaluation.EvaluationRunner(args, _Chain(), eval_config)
    assert await runner.run() == 0

    # Under the run's own subdirectory of the prefix.
    keys = _keys(s3, "out/")
    summary_key = next(
        k for k in keys if k.startswith(f"out/{runner.run_id}/evaluation_summary_")
    )
    body = s3.get_object(Bucket=BUCKET, Key=summary_key)["Body"].read()
    saved = json.loads(body)
    # The effective outputs directory, not evaluation.outputs_directory.
    assert (
        saved["configuration"]["outputs_directory"]
        == f"s3://{BUCKET}/out/{runner.run_id}/"
    )
    manifest = saved["run_manifest"]
    assert manifest["dataset"]["path"] == uri
    assert manifest["cli_args"]["data_path"] == uri
    assert manifest["dataset"]["num_queries"] == 1


async def test_runner_s3_dataset_with_local_outputs(
    s3, eval_config, tmp_path: Path
) -> None:
    s3.put_object(Bucket=BUCKET, Key="data.json", Body=json.dumps(DATASET))
    out = tmp_path / "out"
    args = _args(
        "--data-path",
        f"s3://{BUCKET}/data.json",
        "--output-directory",
        str(out),
    )
    assert await run_evaluation.EvaluationRunner(args, _Chain(), eval_config).run() == 0
    assert list(out.rglob("evaluation_summary_*.json"))
    assert _keys(s3) == ["data.json"]  # nothing uploaded


async def test_runner_upload_failure_exits_non_zero_and_keeps_results(
    s3, eval_config, mocker, tmp_path: Path
) -> None:
    data = tmp_path / "eval.json"
    data.write_text(json.dumps(DATASET))
    work_dir = tmp_path / "work"
    work_dir.mkdir()
    mocker.patch.object(run_evaluation.tempfile, "mkdtemp", return_value=str(work_dir))
    args = _args(
        "--data-path", str(data), "--output-directory", "s3://no-such-bucket/out"
    )
    assert await run_evaluation.EvaluationRunner(args, _Chain(), eval_config).run() == 1
    assert list((work_dir / "outputs").rglob("evaluation_summary_*.json"))


async def test_a_failed_upload_s_json_status_masks_the_store_s_reply(
    s3, eval_config, mocker, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from unified_kg_rag.shared.exceptions import INTERNAL_ERROR_MESSAGE

    data = tmp_path / "eval.json"
    data.write_text(json.dumps(DATASET))
    work_dir = tmp_path / "work"
    work_dir.mkdir()
    mocker.patch.object(run_evaluation.tempfile, "mkdtemp", return_value=str(work_dir))
    mocker.patch.object(
        run_evaluation,
        "upload_directory_to_s3",
        side_effect=AWSServiceError("upload refused: Quokkasecret role/Zebrapassword"),
    )
    args = _args(
        "--data-path",
        str(data),
        "--output-directory",
        f"s3://{BUCKET}/out",
        "--output-format",
        "json",
    )
    assert await run_evaluation.EvaluationRunner(args, _Chain(), eval_config).run() == 1
    out = capsys.readouterr().out
    status = json.loads(out)
    assert status["upload_error"] == f"AWSServiceError: {INTERNAL_ERROR_MESSAGE}"
    assert "Quokkasecret" not in out and "Zebrapassword" not in out


async def test_runner_cleans_up_work_dir_on_success(
    s3, eval_config, mocker, tmp_path: Path
) -> None:
    s3.put_object(Bucket=BUCKET, Key="data.json", Body=json.dumps(DATASET))
    work_dir = tmp_path / "work"
    work_dir.mkdir()
    mocker.patch.object(run_evaluation.tempfile, "mkdtemp", return_value=str(work_dir))
    args = _args(
        "--data-path",
        f"s3://{BUCKET}/data.json",
        "--output-directory",
        f"s3://{BUCKET}/out",
    )
    assert await run_evaluation.EvaluationRunner(args, _Chain(), eval_config).run() == 0
    assert not work_dir.exists()


async def test_runner_missing_s3_dataset_raises(s3, eval_config) -> None:
    args = _args("--data-path", f"s3://{BUCKET}/missing.json")
    with pytest.raises(AWSServiceError, match="missing.json"):
        await run_evaluation.EvaluationRunner(args, _Chain(), eval_config).run()


@pytest.mark.parametrize(
    "argv",
    [
        ["--data-path", "s3://my-bucket/"],
        ["--data-path", "s3://Bad_Bucket/d.json"],
        ["--data-path", "s3://my-bucket/d.json", "--output-directory", "s3://"],
    ],
)
def test_runner_rejects_malformed_uris_before_running(eval_config, argv) -> None:
    with pytest.raises(SystemExit) as exc:
        run_evaluation.EvaluationRunner(_args(*argv), _Chain(), eval_config)
    assert exc.value.code == 2  # a usage error


async def test_runner_local_paths_never_create_an_s3_client(
    eval_config, mocker, tmp_path: Path
) -> None:
    data = tmp_path / "eval.json"
    data.write_text(json.dumps(DATASET))
    client = mocker.patch.object(run_evaluation, "s3_client_for")
    args = _args("--data-path", str(data), "--output-directory", str(tmp_path))
    assert args.data_path == data  # local paths still parse to a Path
    assert await run_evaluation.EvaluationRunner(args, _Chain(), eval_config).run() == 0
    client.assert_not_called()
    assert await asyncio.to_thread(
        lambda: list(tmp_path.rglob("evaluation_summary_*.json"))
    )


def test_main_reports_s3_errors_and_exits_1(eval_config, mocker, monkeypatch) -> None:
    import sys

    monkeypatch.setattr(
        sys, "argv", ["run-eval", "--data-path", "s3://my-bucket/d.json"]
    )
    mocker.patch.object(run_evaluation, "missing_endpoints_error", return_value=None)
    mocker.patch.object(run_evaluation, "GraphRAGChain")

    def _fail(coro, **_kwargs):
        # Never started: close it, and the coroutine stoppable() wraps, so
        # neither is left un-awaited.
        inner = coro.cr_frame.f_locals.get("main")
        if inspect.iscoroutine(inner):
            inner.close()
        coro.close()
        raise AWSServiceError("Failed to download 's3://my-bucket/d.json'")

    mocker.patch.object(run_evaluation.event_loop, "run", side_effect=_fail)
    with pytest.raises(SystemExit) as exc:
        run_evaluation.main()
    assert exc.value.code == 1


@pytest.mark.parametrize(
    ("error", "shown"),
    [
        # A store's reply (it may quote an ARN, a document): masked.
        (
            AWSServiceError("Neptune read_entities failed: Quokkasecret role/X"),
            "AWSServiceError: The call failed with an unexpected error",
        ),
        # The package's context (the operation, the URI) is kept.
        (
            AWSServiceError.caused_by(
                "Failed to download 's3://my-bucket/d.json'",
                RuntimeError("Quokkasecret arn:aws:iam::000000000000:role/X"),
            ),
            "Failed to download 's3://my-bucket/d.json': RuntimeError",
        ),
    ],
)
def test_main_prints_a_store_error_without_the_store_s_reply(
    eval_config, mocker, monkeypatch, capsys, error, shown
) -> None:
    # Regression (rv30 ux U1): the AWSServiceError branch printed the raw
    # text, which the console keeps as the job's log tail.
    import sys

    monkeypatch.setattr(
        sys, "argv", ["run-eval", "--data-path", "s3://my-bucket/d.json"]
    )
    mocker.patch.object(run_evaluation, "missing_endpoints_error", return_value=None)
    mocker.patch.object(run_evaluation, "GraphRAGChain")

    def _fail(coro, **_kwargs):
        inner = coro.cr_frame.f_locals.get("main")
        if inspect.iscoroutine(inner):
            inner.close()
        coro.close()
        raise error

    mocker.patch.object(run_evaluation.event_loop, "run", side_effect=_fail)
    with pytest.raises(SystemExit) as exc:
        run_evaluation.main()
    assert exc.value.code == 1
    out = " ".join(capsys.readouterr().out.split())
    assert shown in out
    assert "Quokkasecret" not in out and "000000000000" not in out


def test_s3_client_uses_configured_region() -> None:
    config = Config()
    config.aws.region_name = "eu-west-1"
    assert s3_transfer.s3_client_for(config).meta.region_name == "eu-west-1"


@pytest.mark.parametrize(
    ("content", "message"),
    [
        ("not json", "is not valid JSON"),
        ("[]", "contains no queries"),
        ('[{"id": "a", "question": "x", "answer_aliases": 5}]', "answer_aliases"),
        # Not UTF-8: refused naming the file, not "a store or model error".
        (b'[{"id": "a", "question": "\xff"}]', "is not UTF-8 text"),
    ],
)
def test_main_reports_an_invalid_dataset_and_exits_2(
    eval_config, mocker, monkeypatch, capsys, tmp_path, content, message
) -> None:
    # An input error, like a usage error: a clear message, no traceback.
    import sys

    dataset = tmp_path / "eval.json"
    dataset.write_bytes(content if isinstance(content, bytes) else content.encode())
    monkeypatch.setattr(sys, "argv", ["run-eval", "--data-path", str(dataset)])
    mocker.patch.object(run_evaluation, "missing_endpoints_error", return_value=None)
    chain = mocker.MagicMock()
    chain.aclose = mocker.AsyncMock()
    mocker.patch.object(run_evaluation, "GraphRAGChain", return_value=chain)
    with pytest.raises(SystemExit) as exc:
        run_evaluation.main()
    assert exc.value.code == 2
    # The console line wraps at the terminal's width (a long path breaks it
    # between words); the log line names the error by type and digest only.
    # Off a terminal (capsys) the error is stderr's, stdout the result's (D5).
    captured = capsys.readouterr()
    assert "invalid evaluation dataset" not in captured.out
    out = " ".join(captured.err.split())
    assert "invalid evaluation dataset" in out
    assert message in out
    assert "unexpected error" not in out
    assert "Traceback" not in out


def _stop_on_second_run(mocker, stop: BaseException) -> None:
    """The second strategy's run is stopped (as the SIGTERM handler does)."""
    real = run_evaluation.EvaluationManager.evaluate_dataset
    calls = []

    async def _evaluate(self, *args, **kwargs):
        calls.append(1)
        if len(calls) == 2:
            raise stop
        return await real(self, *args, **kwargs)

    mocker.patch.object(run_evaluation.EvaluationManager, "evaluate_dataset", _evaluate)


@pytest.mark.parametrize(
    "stop",
    [SystemExit(143), asyncio.CancelledError()],
    ids=["outside-the-loop", "cancelled-on-the-loop"],
)
async def test_a_stopped_run_uploads_the_finished_runs(
    s3, eval_config, mocker, tmp_path: Path, stop: BaseException
) -> None:
    # Before, SIGTERM removed the local copy of the finished runs unuploaded.
    # A SIGTERM while the loop runs reaches the run as a cancellation.
    data = tmp_path / "eval.json"
    data.write_text(json.dumps(DATASET))
    work_dir = tmp_path / "work"
    work_dir.mkdir()
    mocker.patch.object(run_evaluation.tempfile, "mkdtemp", return_value=str(work_dir))
    _stop_on_second_run(mocker, stop)
    args = _args(
        "--data-path",
        str(data),
        "--search-strategy",
        "local,mix",
        # Run by run: the first run is finished when the second is stopped.
        "--run-order",
        "sequential",
        "--output-directory",
        f"s3://{BUCKET}/out/",
    )
    with pytest.raises(type(stop)):
        await run_evaluation.EvaluationRunner(args, _Chain(), eval_config).run()
    assert any(
        k.startswith("out/run_") and "/evaluation_summary_" in k
        for k in _keys(s3, "out/")
    )
    assert not work_dir.exists()


async def test_a_stopped_run_keeps_what_it_cannot_upload(
    s3, eval_config, mocker, tmp_path: Path
) -> None:
    data = tmp_path / "eval.json"
    data.write_text(json.dumps(DATASET))
    work_dir = tmp_path / "work"
    work_dir.mkdir()
    mocker.patch.object(run_evaluation.tempfile, "mkdtemp", return_value=str(work_dir))
    _stop_on_second_run(mocker, KeyboardInterrupt())
    args = _args(
        "--data-path",
        str(data),
        "--search-strategy",
        "local,mix",
        "--run-order",
        "sequential",
        "--output-directory",
        "s3://no-such-bucket/out",
    )
    warning = mocker.spy(run_evaluation.logger, "warning")
    with pytest.raises(KeyboardInterrupt):
        await run_evaluation.EvaluationRunner(args, _Chain(), eval_config).run()
    assert list((work_dir / "outputs").rglob("evaluation_summary_*.json"))
    # Named before the upload, which the stop watchdog may cut short.
    assert any(work_dir / "outputs" in call.args for call in warning.call_args_list)
