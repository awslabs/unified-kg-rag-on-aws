# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Unknown config keys fail the load instead of being silently dropped.

A misspelled key leaves its setting at the default: a guardrail identifier
under ``aws.bedrock.guardrail.identifer`` left every query unscreened, with
only a warning to show for it. ``allow_unknown_keys`` (``--allow-unknown-keys``)
turns the error back into a warning per key.
"""

from __future__ import annotations

import logging
import re
from pathlib import Path

import pytest
import yaml

from tests.fixtures.config_template import uncommented_template
from unified_kg_rag.application.config import ConfigLoader, env_var
from unified_kg_rag.domain.models import Config
from unified_kg_rag.domain.models.config import unknown_keys
from unified_kg_rag.shared import ConfigurationError

pytestmark = pytest.mark.unit

_TEMPLATE = Path(__file__).resolve().parents[2] / "config-template.yaml"


def _unknown(caplog: pytest.LogCaptureFixture) -> list[str]:
    return [r.getMessage() for r in caplog.records if "Unknown config key" in r.message]


_TYPOS = {
    "search": {"rerankng": {"enabled": True}},
    "logging": {"level": "INFO", "colour": True},
    "not_a_section": 1,
    "aws": {"bedrock": {"guardrail": {"identifer": "gr-1"}}},
}


def test_typo_in_nested_section_fails_the_load(tmp_path: Path) -> None:
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(_TYPOS))
    with pytest.raises(ConfigurationError) as raised:
        ConfigLoader(path).load_config()
    message = str(raised.value)
    for key in (
        "aws.bedrock.guardrail.identifer",
        "logging.colour",
        "not_a_section",
        "search.rerankng",
    ):
        assert f"'{key}'" in message
    assert "--allow-unknown-keys" in message


def test_allow_unknown_keys_warns_and_loads(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(_TYPOS))
    with caplog.at_level(logging.WARNING):
        config = ConfigLoader(path, allow_unknown_keys=True).load_config()
    assert len(_unknown(caplog)) == 4
    assert config.aws.bedrock.guardrail.identifier is None


def test_an_unknown_environment_variable_fails_the_load(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("UKR__AWS__NEPTUNE__ENDPOIN", "graph.example")
    with pytest.raises(ConfigurationError, match="UKR__AWS__NEPTUNE__ENDPOIN"):
        ConfigLoader(None).load_config()
    assert ConfigLoader(None, allow_unknown_keys=True).load_config()


def test_free_form_dict_fields_are_not_walked() -> None:
    data = {"logging": {"library_levels": {"some.library": "ERROR"}}}
    assert unknown_keys(data, Config) == []


def test_a_misspelled_renderer_setting_is_an_unknown_key() -> None:
    # The renderer settings were free-form dicts: a typo such as max_node
    # left the cap at its default without a word.
    data = {"graph": {"visualization": {"interactive": {"max_node": 50}}}}
    assert unknown_keys(data, Config) == ["graph.visualization.interactive.max_node"]


@pytest.mark.parametrize("view", ["as_shipped", "uncommented"])
def test_config_template_has_no_unknown_keys(view: str) -> None:
    # The uncommented view also covers the keys the template shows commented
    # out (tests.fixtures.config_template).
    data = (
        yaml.safe_load(_TEMPLATE.read_text())
        if view == "as_shipped"
        else uncommented_template()
    )
    assert unknown_keys(data, Config) == []


@pytest.mark.parametrize("text", ["", "# only a comment\n"])
def test_empty_config_file_loads_defaults(tmp_path: Path, text: str) -> None:
    path = tmp_path / "config.yaml"
    path.write_text(text)
    assert ConfigLoader(path).load_config() == Config()


def test_non_mapping_config_file_is_a_clear_error(tmp_path: Path) -> None:
    path = tmp_path / "config.yaml"
    path.write_text("- a\n- b\n")
    with pytest.raises(ValueError, match="must be a YAML mapping"):
        ConfigLoader(path).load_config()


# The settings gone before 0.3.0, which 0.3.0 and 0.4.0 ignored with a WARNING.
_GONE_BEFORE_0_3_0 = (
    (Path(__file__).parents[1] / "fixtures" / "config_keys_gone_before_0_3_0.txt")
    .read_text(encoding="utf-8")
    .split()
)


@pytest.mark.parametrize("key", _GONE_BEFORE_0_3_0)
def test_a_key_gone_before_0_3_0_is_an_unknown_key(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
    monkeypatch: pytest.MonkeyPatch,
    key: str,
) -> None:
    *parents, last = key.split(".")
    data: dict[str, object] = {last: {"enabled": False}}
    for parent in reversed(parents):
        data = {parent: data}
    # Named by the first part of it no section defines (graph.analysis).
    (unknown,) = unknown_keys(data, Config)
    assert key == unknown or key.startswith(f"{unknown}.")
    with pytest.raises(ValueError, match=re.escape(f"unknown config keys: {unknown}")):
        Config.model_validate(data)
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(data))
    with pytest.raises(ConfigurationError, match=re.escape(f"'{unknown}'")):
        ConfigLoader(path).load_config()
    with caplog.at_level(logging.WARNING):
        config = ConfigLoader(path, allow_unknown_keys=True).load_config()
    assert config == Config()
    assert f"'{unknown}'" in "".join(_unknown(caplog))
    for variable in (env_var(key), env_var(f"{key}.enabled")):
        with monkeypatch.context() as environment:
            environment.setenv(variable, "false")
            with pytest.raises(ConfigurationError, match=variable):
                ConfigLoader().load_config()


def test_the_model_refuses_unknown_keys_without_the_loader() -> None:
    # Config is public: a library caller validating a mapping got the
    # default for a misspelled key.
    from pydantic import ValidationError

    data = {"search": {"local_search": {"entity_frequency_treshold": 5}}, "serch": {}}
    with pytest.raises(ValidationError) as raised:
        Config.model_validate(data)
    message = str(raised.value)
    assert "search.local_search.entity_frequency_treshold" in message
    assert "serch" in message


@pytest.mark.parametrize(
    ("text", "named"),
    [
        ("on: 1\n", "'True'"),  # YAML 1.1
        ("search:\n  1: x\n", "'search.1'"),
        ("search.max_concurrency: 7\n", "'search.max_concurrency'"),
    ],
)
def test_a_key_that_is_no_name_is_an_unknown_key(
    text: str, named: str, tmp_path: Path
) -> None:
    # ``on:`` ended in a TypeError, and the flag dropped none of them.
    path = tmp_path / "config.yaml"
    path.write_text(text)
    with pytest.raises(ConfigurationError, match=f"Unknown config keys: {named}"):
        ConfigLoader(path).load_config()
    assert ConfigLoader(path, allow_unknown_keys=True).load_config() == Config()


def test_a_key_with_dots_does_not_take_the_setting_it_spells_with_it(
    tmp_path: Path,
) -> None:
    path = tmp_path / "config.yaml"
    path.write_text("search.max_concurrency: 7\nsearch:\n  max_concurrency: 5\n")
    config = ConfigLoader(path, allow_unknown_keys=True).load_config()
    assert config.search.max_concurrency == 5
