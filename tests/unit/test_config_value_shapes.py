# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""A wrong-shaped config value is a configuration error, and a ``UKR__``
variable's ``null`` is the file's.

Two validators read a value's shape before the schema did: the local
preset's ``(data.get("aws") or {}).get(...)`` on ``aws: us-east-1``
(``AttributeError``) and ``retrieval_k``'s duplicate check on a nested list
(``TypeError``), so every CLI exited 1 "unexpected error (a store or model
error)" where an invalid config exits 2. And ``UKR__MODELS__FAST=null`` set
``models.fast`` to the string "null".
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
import yaml

from unified_kg_rag.application.cli import run_describe
from unified_kg_rag.application.config import get_config
from unified_kg_rag.shared.exceptions import ConfigurationError

pytestmark = pytest.mark.unit

_SHAPES = [
    {"backend": "local", "aws": "us-east-1"},
    {"backend": "local", "aws": ["us-east-1"]},
    {"evaluation": {"retrieval_k": [[1]]}},
    {"evaluation": {"retrieval_k": [{"a": 1}]}},
]


def _write(tmp_path: Path, data: dict) -> Path:
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(data))
    return path


@pytest.mark.parametrize("data", _SHAPES, ids=json.dumps)
def test_a_wrong_shape_is_a_configuration_error(tmp_path: Path, data: dict) -> None:
    with pytest.raises(ConfigurationError):
        get_config(_write(tmp_path, data))


def test_a_cutoff_listed_twice_is_still_refused(tmp_path: Path) -> None:
    with pytest.raises(ConfigurationError, match="twice"):
        get_config(_write(tmp_path, {"evaluation": {"retrieval_k": [5, 5]}}))


@pytest.mark.parametrize("data", _SHAPES[::2], ids=json.dumps)
def test_the_cli_exits_2_on_a_wrong_shape(
    tmp_path: Path,
    data: dict,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    path = _write(tmp_path, data)
    monkeypatch.setattr(
        sys,
        "argv",
        ["run-describe", "--config-path", str(path), "--output-format", "json"],
    )
    with pytest.raises(SystemExit) as raised:
        run_describe.main()
    assert raised.value.code == 2
    assert "configuration" in capsys.readouterr().out


def test_an_env_null_clears_a_nullable_key_the_file_sets(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = _write(
        tmp_path,
        {
            "models": {"fast": "anthropic.claude-haiku-5-5", "embedding": {}},
            "aws": {"bedrock": {"guardrail": {"identifier": "gr-1"}}},
        },
    )
    monkeypatch.setenv("UKR__MODELS__FAST", "null")
    monkeypatch.setenv("UKR__MODELS__EMBEDDING__DIMENSION", "null")
    monkeypatch.setenv("UKR__AWS__BEDROCK__GUARDRAIL__IDENTIFIER", " null ")
    config = get_config(path)
    assert config.models.fast is None
    assert config.models.embedding.dimension is None
    assert config.aws.bedrock.guardrail.identifier is None


def test_an_env_null_on_a_key_that_takes_no_none_stays_text(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # source_directory is a str, never None: "null" is a directory name.
    monkeypatch.setenv("UKR__PROCESSING__DOCUMENT_PARSING__SOURCE_DIRECTORY", "null")
    monkeypatch.setenv("UKR__PROCESSING__DOCUMENT_PARSING__NAMESPACE", "null")
    config = get_config(_write(tmp_path, {}))
    assert config.processing.document_parsing.source_directory == "null"
    assert config.processing.document_parsing.namespace is None


def _float_leaves(model: object, path: tuple[str, ...] = ()) -> list[tuple[str, ...]]:
    from pydantic import BaseModel

    found: list[tuple[str, ...]] = []
    for name in type(model).model_fields:  # type: ignore[attr-defined]
        value = getattr(model, name)
        if isinstance(value, BaseModel):
            found += _float_leaves(value, (*path, name))
        elif isinstance(value, float):
            found.append((*path, name))
    return found


@pytest.mark.parametrize("text", [".inf", "-.inf", ".nan"])
@pytest.mark.parametrize(
    "key",
    [
        # Each loaded and then failed every query as an unexpected error.
        "search.local_search.type_quota.text_multiplier",
        "search.token_manager.type_budgets.text",
        "search.ppr_search.passage_node_weight",
        # Read as "no limit" by luck: null is the documented no-limit.
        "processing.max_run_usd",
    ],
)
def test_a_number_setting_refuses_infinity_and_nan(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, key: str, text: str
) -> None:
    *sections, leaf = key.split(".")
    path = tmp_path / "config.yaml"
    path.write_text(
        "".join(f"{'  ' * depth}{name}:\n" for depth, name in enumerate(sections))
        + f"{'  ' * len(sections)}{leaf}: {text}\n"
    )
    with pytest.raises(ConfigurationError, match=f"{key}: Input should be a finite"):
        get_config(path)
    variable = "UKR__" + "__".join(part.upper() for part in key.split("."))
    monkeypatch.setenv(variable, text.lstrip(".").replace("-.", "-"))
    with pytest.raises(ConfigurationError, match=variable):
        get_config(None)


def test_no_float_setting_takes_infinity() -> None:
    from pydantic import ValidationError

    from unified_kg_rag.domain.models import Config

    leaves = _float_leaves(Config())
    assert len(leaves) > 40
    for path in leaves:
        data: dict = {}
        cursor = data
        for name in path[:-1]:
            cursor = cursor.setdefault(name, {})
        cursor[path[-1]] = float("inf")
        with pytest.raises(ValidationError, match="finite number"):
            Config.model_validate(data)
