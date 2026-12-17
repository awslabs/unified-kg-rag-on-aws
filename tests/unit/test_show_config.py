# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""``--show-config [--origin]``: the effective configuration, and where each
value comes from, in one command (instead of reading the file, the
environment, the preset table and the reference)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import pytest
import yaml

from unified_kg_rag.application.cli.config_args import (
    add_config_arguments,
    load_cli_config,
)
from unified_kg_rag.application.cli.provider_args import add_provider_arguments

pytestmark = pytest.mark.unit


def _show(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    file: dict[str, Any] | None,
    *argv: str,
) -> str:
    parser = argparse.ArgumentParser()
    add_config_arguments(parser)
    add_provider_arguments(parser)
    parser.add_argument("--output-format", default="text")
    if file is not None:
        path = tmp_path / "config.yaml"
        path.write_text(yaml.safe_dump(file))
        argv = ("--config-path", str(path), *argv)
    args = parser.parse_args(["--show-config", *argv])
    with pytest.raises(SystemExit) as stopped:
        load_cli_config(args)
    assert stopped.value.code == 0
    return capsys.readouterr().out


def _origins(out: str) -> dict[str, str]:
    return {row["key"]: row["origin"] for row in json.loads(out)["settings"]}


_BEDROCK_LOCAL = {
    "backend": "local",
    "providers": {
        "llm": {"kind": "bedrock"},
        "embedding": {"kind": "bedrock"},
        "rerank": {"kind": "bedrock"},
    },
}


@pytest.mark.parametrize(
    ("file", "argv", "env", "expected"),
    [
        # The local quickstart: one flag, the preset fills the rest.
        (
            None,
            ["--backend", "local"],
            {},
            {
                "backend": "flag",
                "providers.llm.kind": "preset backend=local",
                "models.default": "preset backend=local",
                "providers.graph.kind": "preset backend=local",
            },
        ),
        # Bedrock models with local stores (local-mode.md).
        (
            _BEDROCK_LOCAL,
            [],
            {},
            {
                "backend": "file",
                "providers.llm.kind": "file",
                "providers.vector.kind": "preset backend=local",
            },
        ),
        # Full AWS, self-managed: two endpoints in the file, the region from
        # the environment.
        (
            {
                "aws": {
                    "neptune": {"endpoint": "graph.example"},
                    "opensearch": {"endpoint": "search.example"},
                }
            },
            [],
            {"UKR__AWS__REGION_NAME": "eu-west-1"},
            {
                "aws.neptune.endpoint": "file",
                "aws.opensearch.endpoint": "file",
                "aws.region_name": "env UKR__AWS__REGION_NAME",
            },
        ),
        # A multilingual corpus.
        (
            {"processing": {"translation": {"source_language": "ko"}}},
            [],
            {},
            {"processing.translation.source_language": "file"},
        ),
        # An evaluation run on the defaults: nothing set.
        (None, [], {}, {}),
    ],
    ids=["quickstart", "bedrock-local-stores", "aws", "multilingual", "defaults"],
)
def test_each_setting_names_the_layer_that_set_it(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    file: dict[str, Any] | None,
    argv: list[str],
    env: dict[str, str],
    expected: dict[str, str],
) -> None:
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    out = _show(tmp_path, capsys, file, "--origin", *argv, "--output-format", "json")
    origins = {
        key: origin.split(" ", 1)[0] if origin.startswith("file") else origin
        for key, origin in _origins(out).items()
    }
    for key, origin in expected.items():
        assert origins.get(key) == origin, (key, origins.get(key))
    if not file and not argv and not env:
        assert origins == {}


def test_the_effective_config_masks_secrets(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    key = "sk-secret"  # pragma: allowlist secret
    file = {
        "backend": "local",
        "providers": {"llm": {"kind": "openai_compatible", "api_key": key}},
        "models": {"default": "m"},
    }
    text = _show(tmp_path, capsys, file)
    assert "sk-secret" not in text
    shown = yaml.safe_load(text)
    assert shown["providers"]["llm"]["kind"] == "openai_compatible"
    assert shown["processing"]["max_concurrency"] == 20
    origin = _show(tmp_path, capsys, file, "--origin")
    assert "sk-secret" not in origin
    assert 'providers.llm.api_key = "********"' in origin


def test_a_command_that_starts_others_does_not_pass_show_config_on() -> None:
    from unified_kg_rag.application.cli.provider_args import (
        parse_provider_flags,
        provider_flags,
    )

    args = parse_provider_flags(["--backend", "local", "--show-config", "--origin"])
    assert provider_flags(args) == ["--backend", "local"]


@pytest.mark.parametrize("origin", [False, True])
def test_the_json_document_has_the_version_status_and_exit_code(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], origin: bool
) -> None:
    from unified_kg_rag import __version__

    argv = ["--origin"] if origin else []
    document = json.loads(
        _show(tmp_path, capsys, None, *argv, "--output-format", "json")
    )
    assert list(document)[0] == "version"
    assert document["version"] == __version__
    assert document["status"] == "completed" and document["exit_code"] == 0
    assert ("settings" if origin else "config") in document
