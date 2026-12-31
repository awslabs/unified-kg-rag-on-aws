# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""A name a release removed is refused, and the refusal names what to use.

A configuration key (``RENAMED_KEYS``) set by a file, a ``UKR__`` variable
or the constructor, a query's field (``REMOVED_INPUT_FIELDS``) set directly
or by a dataset item's ``metadata``: none is dropped in silence, where a run
would write another namespace or answer without the effort it asked for.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
import yaml
from pydantic import ValidationError

import unified_kg_rag
from unified_kg_rag.application.cli.arm_args import arm_config
from unified_kg_rag.application.config import ConfigLoader, env_var, environment_keys
from unified_kg_rag.application.retrieval.rag_chain import (
    REMOVED_INPUT_FIELDS,
    RAGInput,
)
from unified_kg_rag.domain.models import Config
from unified_kg_rag.domain.models.config import (
    RENAMED_KEYS,
    unknown_keys,
)
from unified_kg_rag.evaluation.evaluation_manager import EvaluationManager
from unified_kg_rag.shared.exceptions import (
    ConfigurationError,
    EvaluationException,
    InvalidArgumentError,
)

pytestmark = pytest.mark.unit

_FIXTURES = Path(__file__).parents[1] / "fixtures"
KEYS_0_4_0 = _FIXTURES / "config_keys_0_4_0.txt"
# Those 0.4.0 ignored with a WARNING: gone before the first release.
IGNORED_BY_0_4_0 = _FIXTURES / "config_keys_gone_before_0_3_0.txt"
_PRICE = {"m": {"input_per_million_tokens": 1.0, "output_per_million_tokens": 2.0}}
_VALUES: dict[str, Any] = {
    "evaluation.prices": _PRICE,
    "processing.document_parsing.index_value": "tenant-a",
}


def _nested(path: str, value: Any) -> dict[str, Any]:
    data: Any = value
    for part in reversed(path.split(".")):
        data = {part: data}
    return data


def _at(config: Config, path: str) -> Any:
    node: Any = config
    for part in path.split("."):
        node = getattr(node, part)
    return node


@pytest.mark.parametrize("old", RENAMED_KEYS)
def test_a_renamed_key_is_refused_naming_each_replacement(
    old: str, tmp_path: Path
) -> None:
    targets, value = RENAMED_KEYS[old], _VALUES.get(old, 3)
    says = f"(renamed: set {' and '.join(targets)})"
    with pytest.raises(ValidationError) as refused:
        Config(**_nested(old, value))
    assert f"{old} {says}" in str(refused.value)
    config_file = tmp_path / "config.yaml"
    config_file.write_text(yaml.safe_dump(_nested(old, value)))
    with pytest.raises(ConfigurationError) as unloaded:
        ConfigLoader(config_file).load_config()
    assert f"'{old}' (in '{config_file}') {says}" in str(unloaded.value)
    # Also when unknown keys may be ignored, and a refusal the flag does not
    # lift does not name it. An --arm overlay is refused alike.
    for load in (
        lambda: ConfigLoader(config_file, allow_unknown_keys=True).load_config(),
        lambda: arm_config(
            Config(), {"name": "a", "overlay": config_file}, allow_unknown_keys=True
        ),
    ):
        with pytest.raises(ConfigurationError) as refused_too:
            load()
        assert says in str(refused_too.value)
        assert "allow-unknown-keys" not in str(refused_too.value)
    # What the refusal says to do loads, in every place it names.
    for target in targets:
        config_file.write_text(yaml.safe_dump(_nested(target, value)))
        loaded = _at(ConfigLoader(config_file).load_config(), target)
        assert loaded == _at(Config(**_nested(target, value)), target)
        assert loaded != _at(Config(), target) or value == 3


@pytest.mark.parametrize("old", RENAMED_KEYS)
def test_a_renamed_variable_is_refused_naming_the_variables_to_set(
    old: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(env_var(old), "3")
    says = " and ".join(env_var(target) for target in RENAMED_KEYS[old])
    for allow in (False, True):
        with pytest.raises(ConfigurationError) as refused:
            ConfigLoader(allow_unknown_keys=allow).load_config()
        assert f"environment variable {env_var(old)} (renamed: set {says})" in str(
            refused.value
        )
    assert environment_keys({}).keys() & RENAMED_KEYS.keys() == set()


def test_a_variable_under_a_renamed_mapping_names_the_same_entry_of_the_new_one(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("UKR__EVALUATION__PRICES__SERVED", "{}")
    with pytest.raises(ConfigurationError, match="set UKR__MODELS__PRICES__SERVED"):
        ConfigLoader().load_config()


def test_every_key_of_0_4_0_loads_but_the_renamed_and_the_ignored_ones() -> None:
    # A 0.4.0 configuration that names only current keys loads as it did.
    keys = KEYS_0_4_0.read_text(encoding="utf-8").split()
    leaves = [k for k in keys if not any(o.startswith(f"{k}.") for o in keys)]
    unknown = {k for k in leaves if unknown_keys(_nested(k, None), Config)}
    ignored = IGNORED_BY_0_4_0.read_text(encoding="utf-8").split()
    assert unknown == {*RENAMED_KEYS, *ignored}


@pytest.mark.parametrize(("old", "new"), REMOVED_INPUT_FIELDS.items())
def test_a_removed_query_field_is_refused_naming_the_field_to_set(
    old: str, new: str, tmp_path: Path
) -> None:
    says = f"'{old}' was removed: set '{new}'"
    assert new in RAGInput.model_fields
    with pytest.raises(ValidationError, match=says):
        RAGInput(query="q", **{old: "x"})
    with pytest.raises(InvalidArgumentError, match=says):
        RAGInput.checked(query="q", **{old: "x"})
    # A dataset item sets a query field by its metadata: read as a label of
    # its own, the item would answer in another namespace, or at no effort.
    data = tmp_path / "eval.json"
    item = {"query_id": "one", "question": "q", "metadata": {old: "x"}}
    data.write_text(json.dumps([item]))
    with pytest.raises(EvaluationException, match=says) as refused:
        EvaluationManager.load_data(data)
    assert "one" in str(refused.value)


def test_a_removed_export_is_gone() -> None:
    with pytest.raises(AttributeError, match="TransientRetryConfig"):
        _ = unified_kg_rag.TransientRetryConfig
