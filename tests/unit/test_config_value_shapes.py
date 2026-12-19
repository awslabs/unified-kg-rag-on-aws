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


def _map_number_entries(
    model: object, path: tuple[str, ...] = ()
) -> list[tuple[str, ...]]:
    """The number entries of the free-form maps (``dict`` fields) in
    ``model``'s sections, by their config path."""
    from pydantic import BaseModel

    found: list[tuple[str, ...]] = []
    for name in type(model).model_fields:  # type: ignore[attr-defined]
        value = getattr(model, name)
        if isinstance(value, BaseModel):
            found += _map_number_entries(value, (*path, name))
        elif isinstance(value, dict):
            found += [
                (*path, name, str(key))
                for key, item in value.items()
                if isinstance(item, int | float) and not isinstance(item, bool)
            ]
    return found


def _write_nested(path: Path, key: tuple[str, ...], text: str) -> None:
    *sections, leaf = key
    path.write_text(
        "".join(f"{'  ' * depth}{name}:\n" for depth, name in enumerate(sections))
        + f"{'  ' * len(sections)}{leaf}: {text}\n"
    )


@pytest.mark.parametrize("text", [".inf", "-.inf", ".nan"])
def test_a_number_entry_of_a_free_form_map_refuses_infinity_and_nan(
    tmp_path: Path, text: str
) -> None:
    # The vector_search and index_settings maps took
    # .inf and .nan from a file; ef_search: .inf then failed every lucene
    # query with an OverflowError naming no setting.
    from unified_kg_rag.domain.models import Config

    entries = _map_number_entries(Config())
    assert ("indexing", "opensearch", "vector_search", "ef_search") in entries
    assert ("indexing", "opensearch", "index_settings", "number_of_shards") in entries
    path = tmp_path / "config.yaml"
    for key in entries:
        _write_nested(path, key, text)
        with pytest.raises(ConfigurationError, match=f"{'.'.join(key)} must be"):
            get_config(path)


@pytest.mark.parametrize(
    ("key", "text", "refused"),
    [
        ("vector_search.ef_search", "abc", True),
        ("vector_search.ef_search", "0", True),
        ("vector_search.ef_search", "-5", True),
        ("vector_search.ef_search", "2.5", True),
        ("vector_search.ef_search", "'200'", False),
        ("vector_search.ef_search", "1", True),
        ("vector_search.ef_search", "2", False),
        ("vector_search.ef_construction", "0", True),
        ("vector_search.m", "true", True),
        ("vector_search.m", "16", False),
        ("index_settings.number_of_shards", "0", True),
        ("index_settings.number_of_shards", "2", False),
        ("index_settings.number_of_replicas", "-1", True),
        ("index_settings.number_of_replicas", "0", False),
        ("index_settings.index.number_of_replicas", "x", True),
        ("index_settings.refresh_interval", "'30s'", False),
    ],
)
def test_the_whole_number_settings_of_the_opensearch_maps(
    tmp_path: Path, key: str, text: str, refused: bool
) -> None:
    path = tmp_path / "config.yaml"
    full = ("indexing", "opensearch", *key.split("."))
    _write_nested(path, full, text)
    if refused:
        with pytest.raises(ConfigurationError, match=f"{'.'.join(full)} must be"):
            get_config(path)
    else:
        get_config(path)


def test_a_non_finite_number_nested_in_a_map_entry_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "config.yaml"
    path.write_text(
        "indexing:\n  opensearch:\n    index_settings:\n"
        "      analysis:\n        weights: [1.0, .nan]\n"
    )
    with pytest.raises(
        ConfigurationError, match="index_settings.analysis.weights must be a finite"
    ):
        get_config(path)


@pytest.mark.parametrize(
    ("key", "most"),
    [("ef_search", 10_000), ("ef_construction", 3_200), ("m", 512)],
)
@pytest.mark.parametrize("engine", ["lucene", "faiss"])
def test_the_lucene_engine_s_hnsw_ceilings_are_refused_at_load(
    tmp_path: Path, key: str, most: int, engine: str
) -> None:
    # ef_search above OpenSearch's kNN k limit loaded, and every
    # lucene query then failed with advice about filters; ef_construction
    # and m above Lucene's limits failed the first document write. faiss
    # takes them (checked against OpenSearch 2.19.7).
    path = tmp_path / "config.yaml"
    for value, refused in ((most, False), (most + 1, engine == "lucene")):
        path.write_text(
            "indexing:\n  opensearch:\n    vector_search:\n"
            f"      engine: {engine}\n      {key}: {value}\n",
            encoding="utf-8",
        )
        if refused:
            with pytest.raises(
                ConfigurationError,
                match=rf"indexing\.opensearch\.vector_search\.{key} must be at "
                rf"most {most} with the lucene engine",
            ):
                get_config(path)
        else:
            get_config(path)


@pytest.mark.parametrize("engine", ["Lucene", "LUCENE", " lucene "])
@pytest.mark.parametrize(
    ("key", "value"), [("ef_search", 20_000), ("ef_construction", 5_000), ("m", 1_000)]
)
def test_the_lucene_ceilings_hold_for_the_engine_name_in_any_case(
    tmp_path: Path, engine: str, key: str, value: int
) -> None:
    # OpenSearch builds a lucene index for "Lucene" (it stores the name
    # lowercase), but the ceilings compared the name lowercase: these
    # values loaded and failed every query or the first document write.
    path = tmp_path / "config.yaml"
    path.write_text(
        "indexing:\n  opensearch:\n    vector_search:\n"
        f"      engine: '{engine}'\n      {key}: {value}\n",
        encoding="utf-8",
    )
    with pytest.raises(
        ConfigurationError,
        match=rf"vector_search\.{key} must be at most \d+ with the lucene engine",
    ):
        get_config(path)


@pytest.mark.parametrize("engine", ["Faiss", "NMSLIB", " lucene "])
def test_the_engine_name_is_stored_lowercase(tmp_path: Path, engine: str) -> None:
    # Every reader (the engine rules, the retriever's kNN k, the mapping
    # sent to OpenSearch) sees one spelling.
    path = tmp_path / "config.yaml"
    path.write_text(
        f"indexing:\n  opensearch:\n    vector_search:\n      engine: '{engine}'\n",
        encoding="utf-8",
    )
    opensearch = get_config(path).indexing.opensearch
    assert opensearch.vector_search_value("engine") == engine.strip().lower()
