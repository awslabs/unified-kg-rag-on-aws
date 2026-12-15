# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Environment overrides injected by the CDK compute stack (AWS-free)."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from unified_kg_rag.application.config import ConfigLoader
from unified_kg_rag.domain.models import Config
from unified_kg_rag.domain.models.config import (
    DEFAULT_LANGUAGE_ANALYZERS,
    ObservabilityBackend,
)
from unified_kg_rag.shared.exceptions import ConfigurationError

pytestmark = pytest.mark.unit


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for var in (
        "UKR__AWS__DYNAMODB__TABLE_NAME",
        "UKR__AWS__DYNAMODB__CREATE_TABLE_IF_MISSING",
        "UKR__PROCESSING__DOCUMENT_PARSING__SOURCE_SCOPE",
        "UKR__OBSERVABILITY__ENABLED",
        "UKR__OBSERVABILITY__BACKEND",
    ):
        monkeypatch.delenv(var, raising=False)


def test_source_scope_from_env(monkeypatch: pytest.MonkeyPatch) -> None:
    # The container entrypoint exports the S3 URI the corpus was synced from.
    monkeypatch.setenv(
        "UKR__PROCESSING__DOCUMENT_PARSING__SOURCE_SCOPE", "s3://example-bucket/corpus/"
    )
    cfg = ConfigLoader().load_config()
    assert cfg.processing.document_parsing.source_scope == "s3://example-bucket/corpus/"


def test_doc_status_table_from_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("UKR__AWS__DYNAMODB__TABLE_NAME", "example-doc-status")
    cfg = ConfigLoader().load_config()
    assert cfg.aws.dynamodb.table_name == "example-doc-status"


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        *((word, True) for word in ("true", "TRUE", "True", "1", "yes", "On", " on ")),
        *((word, False) for word in ("false", "FALSE", "False", "0", "no", "Off")),
    ],
)
def test_doc_status_create_table_from_env_boolean_words(
    monkeypatch: pytest.MonkeyPatch, raw: str, expected: bool
) -> None:
    monkeypatch.setenv("UKR__AWS__DYNAMODB__CREATE_TABLE_IF_MISSING", raw)
    cfg = ConfigLoader().load_config()
    assert cfg.aws.dynamodb.create_table_if_missing is expected


@pytest.mark.parametrize("raw", ["ture", "", "enabled", "2"])
def test_a_misspelled_boolean_names_the_variable(
    monkeypatch: pytest.MonkeyPatch, raw: str
) -> None:
    # Read as false, a typo would silently turn a setting off.
    name = "UKR__AWS__DYNAMODB__CREATE_TABLE_IF_MISSING"
    monkeypatch.setenv(name, raw)
    with pytest.raises(ConfigurationError, match=name):
        ConfigLoader().load_config()


def test_env_overrides_yaml_table_name(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # The IaC-injected name must win over a stale name left in config.yaml, and
    # must not toggle incremental indexing on by itself.
    config_file = tmp_path / "config.yaml"
    config_file.write_text(
        yaml.safe_dump({"aws": {"dynamodb": {"table_name": "stale-table"}}}),
        encoding="utf-8",
    )
    monkeypatch.setenv("UKR__AWS__DYNAMODB__TABLE_NAME", "example-doc-status")
    monkeypatch.setenv("UKR__AWS__DYNAMODB__CREATE_TABLE_IF_MISSING", "false")
    cfg = ConfigLoader(config_file).load_config()
    assert cfg.aws.dynamodb.table_name == "example-doc-status"
    assert cfg.aws.dynamodb.create_table_if_missing is False
    assert cfg.providers.doc_status.enabled is False


def test_opensearch_replicas_from_env(monkeypatch: pytest.MonkeyPatch) -> None:
    # The compute stack sets one replica on a multi-node domain.
    monkeypatch.setenv(
        "UKR__INDEXING__OPENSEARCH__INDEX_SETTINGS__NUMBER_OF_REPLICAS", "1"
    )
    settings = ConfigLoader().load_config().indexing.opensearch.index_settings
    assert settings["number_of_replicas"] == 1
    assert settings["number_of_shards"] == 1


def test_an_env_index_setting_replaces_its_other_spelling(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    # Regression: a file writing index.number_of_replicas under the compute
    # stack's UKR__...__NUMBER_OF_REPLICAS was refused on every deployed run
    # as one setting spelled twice.
    path = tmp_path / "config.yaml"
    path.write_text(
        "indexing:\n  opensearch:\n    index_settings:\n"
        "      index.number_of_replicas: 0\n      number_of_shards: 1\n"
    )
    monkeypatch.setenv(
        "UKR__INDEXING__OPENSEARCH__INDEX_SETTINGS__NUMBER_OF_REPLICAS", "1"
    )
    settings = ConfigLoader(path).load_config().indexing.opensearch.index_settings
    assert settings == {"number_of_replicas": 1, "number_of_shards": 1}


@pytest.mark.parametrize(
    ("name", "value", "key", "expected"),
    [
        (
            "UKR__INDEXING__OPENSEARCH__LANGUAGE_ANALYZERS",
            '{"ko": "cjk"}',
            "language_analyzers",
            {"ko": "cjk"},
        ),
        (
            "UKR__INDEXING__OPENSEARCH__INDEX_SETTINGS",
            '{"number_of_shards": 2}',
            "index_settings",
            {"number_of_shards": 2},
        ),
    ],
)
def test_a_whole_map_variable_replaces_the_files_map(
    monkeypatch: pytest.MonkeyPatch, tmp_path, name, value, key, expected
) -> None:
    # Only index_settings was replaced: every other map merged into the
    # file's, so the keys a whole-map variable left out came back.
    path = tmp_path / "config.yaml"
    path.write_text(
        "indexing:\n  opensearch:\n"
        "    language_analyzers: {en: english, ja: kuromoji}\n"
        "    index_settings: {number_of_shards: 1, refresh_interval: 5s}\n"
    )
    monkeypatch.setenv(name, value)
    opensearch = ConfigLoader(path).load_config().indexing.opensearch
    assert getattr(opensearch, key) == expected


def test_a_nested_index_variable_names_the_bare_one(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # A file may nest index settings under index:, a variable cannot: it was
    # reported as an unknown variable with no hint.
    name = "UKR__INDEXING__OPENSEARCH__INDEX_SETTINGS__INDEX__NUMBER_OF_SHARDS"
    monkeypatch.setenv(name, "2")
    with pytest.raises(ConfigurationError) as raised:
        ConfigLoader().load_config()
    assert name in str(raised.value)
    assert "UKR__INDEXING__OPENSEARCH__INDEX_SETTINGS__NUMBER_OF_SHARDS" in (
        str(raised.value).replace(name, "")
    )


def test_an_error_the_environment_causes_names_the_variable(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    # Regression: it was reported as in the config file, which is valid.
    path = tmp_path / "config.yaml"
    path.write_text("indexing:\n  opensearch:\n    max_query_size: 10\n")
    name = "UKR__INDEXING__OPENSEARCH__INDEX_SETTINGS__KNN"
    monkeypatch.setenv(name, "false")
    with pytest.raises(ConfigurationError) as raised:
        ConfigLoader(path).load_config()
    message = str(raised.value)
    assert f"environment variable {name}" in message
    assert str(path) not in message


def test_korean_analyzer_from_env(monkeypatch: pytest.MonkeyPatch) -> None:
    # The compute stack maps Korean to an analyzer Amazon OpenSearch Service
    # has without the optional Nori plugin; the other languages are kept.
    monkeypatch.setenv("UKR__INDEXING__OPENSEARCH__LANGUAGE_ANALYZERS__KO", "cjk")
    analyzers = ConfigLoader().load_config().indexing.opensearch.language_analyzers
    assert analyzers == {**DEFAULT_LANGUAGE_ANALYZERS, "ko": "cjk"}


def test_korean_analyzer_default_without_env() -> None:
    analyzers = ConfigLoader().load_config().indexing.opensearch.language_analyzers
    assert analyzers["ko"] == "nori"


def test_guardrail_version_from_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("UKR__AWS__BEDROCK__GUARDRAIL__VERSION", "3")
    cfg = ConfigLoader().load_config()
    assert cfg.aws.bedrock.guardrail.version == "3"


def test_observability_from_env(monkeypatch: pytest.MonkeyPatch) -> None:
    # The compute stack turns tracing on for the ADOT collector sidecar; the
    # backend must be the enum member (its .value is logged), not a string.
    monkeypatch.setenv("UKR__OBSERVABILITY__ENABLED", "true")
    monkeypatch.setenv("UKR__OBSERVABILITY__BACKEND", "otlp")
    observability = ConfigLoader().load_config().observability
    assert observability.enabled is True
    assert observability.backend is ObservabilityBackend.OTLP
    assert observability.capture_content is False


def test_invalid_observability_backend_from_env(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("UKR__OBSERVABILITY__BACKEND", "cloudwatch")
    with pytest.raises(ConfigurationError, match="UKR__OBSERVABILITY__BACKEND"):
        ConfigLoader().load_config()


def test_unset_env_keeps_defaults() -> None:
    cfg = ConfigLoader().load_config()
    assert cfg.aws.dynamodb.table_name == "unified-kg-rag-on-aws-doc-status-v2"
    assert cfg.aws.dynamodb.create_table_if_missing is True


def test_docker_image_config_takes_endpoints_from_env(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # docker/config.yaml is baked into the image and stays endpoint-free: every
    # deployment-specific value comes from the compute stack's env vars.
    image_config = Path(__file__).resolve().parents[2] / "docker" / "config.yaml"
    env = {
        "AWS_REGION": "us-east-1",
        "UKR__AWS__BEDROCK__REGION_NAME": "us-east-1",
        "UKR__AWS__NEPTUNE__ENDPOINT": "neptune.example.internal",
        "UKR__AWS__OPENSEARCH__ENDPOINT": "opensearch.example.internal",
        "UKR__AWS__S3__BUCKET_NAME": "example-cache-bucket",
        "UKR__AWS__DYNAMODB__TABLE_NAME": "example-doc-status",
        "UKR__AWS__DYNAMODB__CREATE_TABLE_IF_MISSING": "false",
    }
    for var, value in env.items():
        monkeypatch.setenv(var, value)
    cfg = ConfigLoader(image_config).load_config()
    assert cfg.aws.region_name == "us-east-1"
    assert cfg.aws.bedrock.region_name == "us-east-1"
    assert cfg.aws.neptune.endpoint == "neptune.example.internal"
    assert cfg.aws.opensearch.endpoint == "opensearch.example.internal"
    assert cfg.aws.opensearch.use_iam is True
    assert cfg.aws.s3.bucket_name == "example-cache-bucket"
    assert cfg.aws.dynamodb.table_name == "example-doc-status"
    assert cfg.aws.dynamodb.create_table_if_missing is False


def test_bedrock_region_inherits_aws_region(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("UKR__AWS__BEDROCK__REGION_NAME", raising=False)
    monkeypatch.setenv("AWS_REGION", "eu-central-1")
    path = tmp_path / "config.yaml"
    path.write_text("aws:\n  region_name: us-east-1\n", encoding="utf-8")
    cfg = ConfigLoader(path).load_config()
    # The file's region wins over AWS_REGION, and Bedrock follows it.
    assert cfg.aws.bedrock.region_name is None
    assert cfg.aws.bedrock_region == "us-east-1"
    assert ConfigLoader(None).load_config().aws.bedrock_region == "eu-central-1"


def test_explicit_bedrock_region_wins(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("UKR__AWS__BEDROCK__REGION_NAME", raising=False)
    monkeypatch.setenv("AWS_REGION", "eu-central-1")
    path = tmp_path / "config.yaml"
    path.write_text(
        "aws:\n  region_name: us-east-1\n  bedrock:\n    region_name: us-west-2\n",
        encoding="utf-8",
    )
    assert ConfigLoader(path).load_config().aws.bedrock_region == "us-west-2"


def _null_default_collections(
    model: type = None, prefix: str = ""  # type: ignore[assignment]
) -> list[str]:
    """The leaves of the config typed as a list or mapping that may be
    null and default to it: their variable's value has no current value to
    take its type from."""
    from typing import get_args, get_origin

    from pydantic import BaseModel

    from unified_kg_rag.domain.models import Config

    model = model or Config
    found: list[str] = []
    for name, field in model.model_fields.items():
        args = get_args(field.annotation)
        nested = [a for a in args if isinstance(a, type) and issubclass(a, BaseModel)]
        if isinstance(field.annotation, type) and issubclass(
            field.annotation, BaseModel
        ):
            found += _null_default_collections(field.annotation, f"{prefix}{name}.")
        elif nested:
            continue
        elif (
            field.default is None
            and type(None) in args
            and any(get_origin(a) in (list, dict) for a in args)
        ):
            found.append(f"{prefix}{name}")
    return found


# A valid value of each such leaf, as JSON.
_NULL_DEFAULT_COLLECTION_VALUES = {
    "mcp.strategies": ('["local"]', ["local"]),
    "processing.translation.additional_target_languages": ('["ko"]', ["ko"]),
}


def test_every_null_default_list_has_a_sample_value() -> None:
    assert sorted(_null_default_collections()) == sorted(
        _NULL_DEFAULT_COLLECTION_VALUES
    )


@pytest.mark.parametrize("path", sorted(_NULL_DEFAULT_COLLECTION_VALUES))
def test_a_list_that_defaults_to_null_takes_json_from_its_variable(
    monkeypatch: pytest.MonkeyPatch, path: str
) -> None:
    # The variable's value is parsed by the field's type, not by the
    # current value (None, which says nothing).
    raw, expected = _NULL_DEFAULT_COLLECTION_VALUES[path]
    monkeypatch.setenv("UKR__" + path.replace(".", "__").upper(), raw)
    cfg = ConfigLoader().load_config()
    value = cfg
    for key in path.split("."):
        value = getattr(value, key)
    assert [getattr(v, "value", v) for v in value] == expected


def test_get_config_without_a_path_is_a_new_config_each_call(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from unified_kg_rag.application.config import get_config

    first = get_config()
    first.search.reranking.top_k = 3
    # A variable set after the first call is read, and the first caller's
    # change is not the next caller's.
    monkeypatch.setenv("UKR__SEARCH__RERANKING__TOP_K", "7")
    second = get_config()
    assert second is not first
    assert second.search.reranking.top_k == 7
    monkeypatch.delenv("UKR__SEARCH__RERANKING__TOP_K")
    assert get_config().search.reranking.top_k == Config().search.reranking.top_k
