# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""A bad configuration file is a usage error in every CLI.

A value of the wrong type, invalid YAML or a missing ``--config-path`` file
prints one error line and exits 2, as argparse does for a bad option, instead
of "An unexpected error occurred" with a traceback.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from unified_kg_rag.application.cli import (
    run_evaluation,
    run_ingestion_pipeline,
    run_prompt_tuning,
    run_rag_chain,
    run_visualization,
)
from unified_kg_rag.application.config import ConfigLoader
from unified_kg_rag.shared.exceptions import ConfigurationError

pytestmark = pytest.mark.unit

_CLIS: dict[str, tuple[Callable[[], object], list[str]]] = {
    "run-ingestion": (run_ingestion_pipeline.main, ["--source-directory", "."]),
    "run-rag": (run_rag_chain.main, ["--query", "q"]),
    "run-eval": (run_evaluation.main, ["--data-path", "eval.json"]),
    "run-prompt-tuning": (run_prompt_tuning.main, ["--source-directory", "."]),
    "run-visualization": (run_visualization.main, ["--data-path", "graph.json"]),
}

_BAD_FILES = {
    "wrong type": "retry:\n  max_attempts: abc\n",
    "invalid yaml": "processing: [1\n",
    "not a mapping": "- a\n- b\n",
}


def _run(
    cli: str, config_path: Path, monkeypatch: pytest.MonkeyPatch
) -> int | str | None:
    main, args = _CLIS[cli]
    monkeypatch.setattr("sys.argv", [cli, *args, "--config-path", str(config_path)])
    with pytest.raises(SystemExit) as exc:
        main()
    return exc.value.code


@pytest.mark.parametrize("content", list(_BAD_FILES.values()), ids=list(_BAD_FILES))
@pytest.mark.parametrize("cli", list(_CLIS))
def test_invalid_config_file_is_one_line_and_exit_2(
    cli: str,
    content: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    config_path = tmp_path / "config.yaml"
    config_path.write_text(content, encoding="utf-8")

    assert _run(cli, config_path, monkeypatch) == 2

    captured = capsys.readouterr()
    lines = [line for line in captured.err.splitlines() if line.strip()]
    assert len(lines) == 1, captured.err
    assert lines[0].startswith(f"{cli}: error: ")
    assert "Traceback" not in captured.err + captured.out
    assert "unexpected error" not in captured.err + captured.out


@pytest.mark.parametrize("cli", list(_CLIS))
def test_missing_config_file_is_a_usage_error(
    cli: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert _run(cli, tmp_path / "nope.yaml", monkeypatch) == 2
    assert "configuration file not found" in capsys.readouterr().err


def test_validation_error_names_the_key_but_not_the_value(tmp_path: Path) -> None:
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        "retry:\n  model:\n    max_attempts: s3cr3t-value\n", encoding="utf-8"
    )
    with pytest.raises(ConfigurationError) as exc:
        ConfigLoader(config_path).load_config()
    message = str(exc.value)
    assert message.startswith("Configuration validation error: ")
    assert "retry.model.max_attempts" in message
    assert "s3cr3t-value" not in message
    assert "\n" not in message


def _assert_one_line_usage_error(cli: str, captured: pytest.CaptureResult[str]) -> str:
    lines = [line for line in captured.err.splitlines() if line.strip()]
    assert len(lines) == 1, captured.err
    assert lines[0].startswith(f"{cli}: error: ")
    assert "Traceback" not in captured.err + captured.out
    return lines[0]


@pytest.mark.parametrize("cli", list(_CLIS))
def test_non_utf8_config_file_is_a_usage_error(
    cli: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    config_path = tmp_path / "config.yaml"
    config_path.write_bytes(b"logging:\n  level: \xff\xfe\n")

    assert _run(cli, config_path, monkeypatch) == 2

    line = _assert_one_line_usage_error(cli, capsys.readouterr())
    assert "not valid UTF-8" in line


@pytest.mark.parametrize("cli", list(_CLIS))
def test_unreadable_config_file_is_a_usage_error(
    cli: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    config_path = tmp_path / "config.yaml"
    config_path.write_text("backend: local\n", encoding="utf-8")
    real_open = open

    def deny(file, *args, **kwargs):
        if Path(file) == config_path:
            raise PermissionError(13, "Permission denied", str(file))
        return real_open(file, *args, **kwargs)

    monkeypatch.setattr("builtins.open", deny)

    assert _run(cli, config_path, monkeypatch) == 2

    line = _assert_one_line_usage_error(cli, capsys.readouterr())
    assert "Cannot read configuration file" in line and "Permission denied" in line


_BAD_ENVIRONMENT = {
    "UKR__LOGGING__LEVEL": "garbage",
    "UKR__INDEXING__OPENSEARCH__INDEX_SETTINGS__NUMBER_OF_REPLICAS": "abc",
    "UKR__LOGGING__LOG_FORMAT": "xml",
}


@pytest.mark.parametrize("variable", list(_BAD_ENVIRONMENT))
@pytest.mark.parametrize("cli", list(_CLIS))
def test_invalid_environment_override_names_the_variable(
    cli: str,
    variable: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    config_path = tmp_path / "config.yaml"
    config_path.write_text("backend: local\n", encoding="utf-8")
    monkeypatch.setenv(variable, _BAD_ENVIRONMENT[variable])

    assert _run(cli, config_path, monkeypatch) == 2

    line = _assert_one_line_usage_error(cli, capsys.readouterr())
    assert f"environment variable {variable}" in line
    assert str(config_path) not in line
    assert _BAD_ENVIRONMENT[variable] not in line


def test_log_level_from_the_environment_is_case_insensitive(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("UKR__LOGGING__LEVEL", "debug")
    assert ConfigLoader().load_config().logging.level == "DEBUG"


def test_invalid_environment_override_is_not_cached(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # A shared loader that failed once must not hand out the half-applied
    # config on the next call.
    monkeypatch.setenv("UKR__LOGGING__LEVEL", "s3cr3t-value")
    loader = ConfigLoader()
    for _ in range(2):
        with pytest.raises(ConfigurationError) as exc:
            loader.load_config()
        assert "UKR__LOGGING__LEVEL" in str(exc.value)
        assert "s3cr3t-value" not in str(exc.value)


# Valid under ``backend: local`` alone: Bedrock serves no such model.
_LOCAL_MODELS = (
    "models:\n"
    "  embedding: {model_id: nomic-embed-text, dimension: 768}\n"
    "  rerank: BAAI/bge-reranker-v2-m3\n"
)


@pytest.mark.parametrize("layer", ["flag", "variable"])
@pytest.mark.parametrize("cli", list(_CLIS))
def test_a_file_valid_under_another_layer_loads(
    cli: str,
    layer: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    config_path = tmp_path / "config.yaml"
    config_path.write_text(_LOCAL_MODELS, encoding="utf-8")
    main, args = _CLIS[cli]
    if layer == "flag":
        args = [*args, "--backend", "local"]
    else:
        monkeypatch.setenv("UKR__BACKEND", "local")
    argv = [cli, *args, "--config-path", str(config_path), "--show-config"]
    monkeypatch.setattr("sys.argv", argv)
    with pytest.raises(SystemExit) as stopped:
        main()
    assert stopped.value.code == 0, capsys.readouterr().err
    assert "nomic-embed-text" in capsys.readouterr().out


@pytest.mark.parametrize(
    ("file", "variables", "flags", "expected"),
    [
        # The file alone brings it, whatever the other layers set.
        (
            "retry: {model: {max_attempts: 0}}\n",
            {"UKR__BACKEND": "local"},
            {},
            ("retry.model.max_attempts", "(in '"),
        ),
        # A file that needs the flag beside it is not what is wrong.
        (
            _LOCAL_MODELS,
            {"UKR__LOGGING__LEVEL": "DEBUG"},
            {"backend": "local", "models.embedding.dimension": -1},
            ("Invalid provider settings: ", "models.embedding.dimension"),
        ),
        (
            _LOCAL_MODELS,
            {"UKR__BACKEND": "local", "UKR__PROVIDERS__EMBEDDING__KIND": "bedrock"},
            {},
            ("nomic-embed-text", "UKR__PROVIDERS__EMBEDDING__KIND"),
        ),
    ],
    ids=["file", "flag", "variable"],
)
def test_an_error_names_the_layer_that_brings_it(
    file: str,
    variables: dict[str, str],
    flags: dict[str, Any],
    expected: tuple[str, str],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config_path = tmp_path / "config.yaml"
    config_path.write_text(file, encoding="utf-8")
    for name, value in variables.items():
        monkeypatch.setenv(name, value)
    with pytest.raises(ConfigurationError) as raised:
        ConfigLoader(config_path, flags=flags).load_config()
    message = str(raised.value)
    assert all(part in message for part in expected), message
