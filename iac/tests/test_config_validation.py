# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Context values are validated with errors that name the key (no synth)."""

from __future__ import annotations

from typing import Any

import aws_cdk as cdk
import pytest

from iac.config import DeploymentConfig


def _config(context: dict[str, Any]) -> DeploymentConfig:
    return DeploymentConfig.from_context(cdk.App(context=context))


def test_bedrock_model_arns_accepts_a_comma_separated_cli_string() -> None:
    # `-c bedrock_model_arns=a,b` arrives as one string.
    arns = (
        "arn:aws:bedrock:us-west-2::foundation-model/model-a, "
        "arn:aws:bedrock:us-west-2::foundation-model/model-b"
    )
    config = _config({"bedrock_model_arns": arns})
    assert config.bedrock_model_arns == [
        "arn:aws:bedrock:us-west-2::foundation-model/model-a",
        "arn:aws:bedrock:us-west-2::foundation-model/model-b",
    ]
    listed = _config({"bedrock_model_arns": ["arn:aws:bedrock:::x"]})
    assert listed.bedrock_model_arns == ["arn:aws:bedrock:::x"]
    assert _config({}).bedrock_model_arns is None


def test_bedrock_model_arns_rejects_a_value_that_is_not_an_arn() -> None:
    with pytest.raises(ValueError, match="bedrock_model_arns: not an ARN: model-a"):
        _config({"bedrock_model_arns": "model-a"})


@pytest.mark.parametrize("key", ["use_cmk", "deletion_protection", "removal_destroy"])
def test_a_misspelled_boolean_is_rejected_not_read_as_false(key: str) -> None:
    with pytest.raises(ValueError, match=f"{key} must be a boolean"):
        _config({key: "ture"})


@pytest.mark.parametrize(
    ("value", "expected"),
    [("true", True), ("Yes", True), ("1", True), ("off", False), (False, False)],
)
def test_booleans_accept_the_usual_spellings(value: Any, expected: bool) -> None:
    assert _config({"use_cmk": value}).use_cmk is expected


@pytest.mark.parametrize(
    ("key", "value", "message"),
    [
        ("sfn_timeout_hours", "0", "sfn_timeout_hours must be at least 1"),
        ("backup_retention_days", "0", "backup_retention_days must be at least 1"),
        ("backup_retention_days", "36", "backup_retention_days must be at most 35"),
        ("opensearch_count", "0", "opensearch_count must be at least 1"),
        ("neptune_instances", "0", "neptune_instances must be at least 1"),
        ("max_azs", "1", "max_azs must be at least 2"),
        ("opensearch_volume_gib", "abc", "opensearch_volume_gib must be an integer"),
        ("log_retention_days", "45", "log_retention_days must be a CloudWatch Logs"),
        ("monthly_budget_usd", "0", "monthly_budget_usd must be at least 1"),
        ("monthly_budget_usd", "ten", "monthly_budget_usd must be an integer"),
    ],
)
def test_out_of_range_numbers_are_rejected(key: str, value: str, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        _config({key: value})


@pytest.mark.parametrize(
    ("cpu", "memory", "message"),
    [
        ("1000", "2048", "fargate_cpu must be one of"),
        ("2048", "2048", "fargate_memory 2048 is not valid with fargate_cpu 2048"),
        ("512", "8192", "fargate_memory 8192 is not valid with fargate_cpu 512"),
    ],
)
def test_invalid_fargate_sizes_are_rejected(
    cpu: str, memory: str, message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        _config({"fargate_cpu": cpu, "fargate_memory": memory})


def test_valid_fargate_sizes_pass() -> None:
    config = _config({"fargate_cpu": "4096", "fargate_memory": "16384"})
    assert (config.fargate_cpu, config.fargate_memory) == (4096, 16384)
    assert (_config({}).fargate_cpu, _config({}).fargate_memory) == (2048, 8192)


@pytest.mark.parametrize("value", ["", "nori,cjk", "../x", "-nori"])
def test_korean_analyzer_must_be_an_analyzer_name(value: str) -> None:
    with pytest.raises(ValueError, match="opensearch_korean_analyzer"):
        _config({"opensearch_korean_analyzer": value})


@pytest.mark.parametrize(
    ("context", "analyzer"),
    [
        ({}, "cjk_script_split"),
        ({"opensearch_nori_package": "true"}, "nori"),
        (
            {"opensearch_nori_package": "true", "opensearch_korean_analyzer": "cjk"},
            "cjk",
        ),
        ({"opensearch_korean_analyzer": "nori"}, "nori"),
    ],
    ids=["default", "package", "package-staged", "associated-by-hand"],
)
def test_korean_analyzer_defaults_to_nori_with_the_package(
    context: dict[str, Any], analyzer: str
) -> None:
    assert _config(context).opensearch_korean_analyzer == analyzer


@pytest.mark.parametrize(
    ("value", "expected"),
    [("1-16", (1.0, 16.0)), ("2.5-32", (2.5, 32.0)), ([1, 128], (1.0, 128.0))],
)
def test_neptune_serverless_ncu_parses_a_range(value: Any, expected: Any) -> None:
    assert _config({"neptune_serverless_ncu": value}).neptune_serverless_ncu == expected
    assert _config({}).neptune_serverless_ncu is None


@pytest.mark.parametrize(
    ("value", "message"),
    [
        ("16", "MIN-MAX"),
        ("a-b", "MIN-MAX"),
        ("0.5-4", "1-128 NCU in steps of 0.5"),
        ("1-200", "1-128 NCU in steps of 0.5"),
        ("1.3-4", "1-128 NCU in steps of 0.5"),
        ("8-2", "MIN \\(8\\) is above MAX \\(2\\)"),
    ],
)
def test_neptune_serverless_ncu_rejects_bad_ranges(value: str, message: str) -> None:
    with pytest.raises(ValueError, match=f"neptune_serverless_ncu.*{message}"):
        _config({"neptune_serverless_ncu": value})


def test_neptune_serverless_ncu_excludes_an_instance_class() -> None:
    with pytest.raises(ValueError, match="exclusive"):
        _config({"neptune_serverless_ncu": "1-8", "neptune_instance": "db.r6g.xlarge"})


def test_a_misspelled_context_key_fails_naming_the_closest_setting() -> None:
    with pytest.raises(
        ValueError, match=r"neptune_instnace \(did you mean neptune_instance\?\)"
    ):
        _config({"neptune_instnace": "db.r6g.xlarge"})
    with pytest.raises(ValueError, match="guardrail-identifier"):
        _config({"guardrail-identifier": "gr-1"})


def test_cdk_keys_and_notes_are_not_settings() -> None:
    _config(
        {
            "@aws-cdk/core:checkSecretUsage": True,
            "aws:cdk:enable-path-metadata": True,
            "availability-zones:account=111111111111:region=us-west-2": ["a"],
            "acknowledged-issue-numbers": [1],
            "_doc": "a note",
            "env_name": "dev",
        }
    )


def test_maintenance_windows_default_to_a_weekly_and_a_daily_utc_slot() -> None:
    config = _config({})
    assert config.neptune_maintenance_window == "sun:20:00-sun:21:00"
    assert config.neptune_backup_window == "18:00-19:00"
    assert config.opensearch_off_peak_start is None
    assert _config({"opensearch_off_peak_start": "2:30"}).opensearch_off_peak_start == (
        2,
        30,
    )


@pytest.mark.parametrize(
    ("context", "message"),
    [
        ({"neptune_maintenance_window": "sunday 20:00"}, "ddd:hh24:mi-ddd:hh24:mi"),
        ({"neptune_backup_window": "18-19"}, "hh24:mi-hh24:mi"),
        (
            {"neptune_maintenance_window": "sun:20:00-sun:20:10"},
            "neptune_maintenance_window must be at least 30 minutes",
        ),
        (
            {"neptune_backup_window": "18:00-18:29"},
            "neptune_backup_window must be at least 30 minutes",
        ),
        # Overlap on the maintenance day, and across midnight.
        ({"neptune_backup_window": "20:30-21:30"}, "overlaps"),
        (
            {
                "neptune_maintenance_window": "sat:23:30-sun:00:30",
                "neptune_backup_window": "00:00-01:00",
            },
            "overlaps",
        ),
        ({"opensearch_off_peak_start": "25:00"}, "opensearch_off_peak_start"),
    ],
)
def test_bad_maintenance_windows_fail_at_synth(
    context: dict[str, Any], message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        _config(context)


def test_observability_secret_needs_a_complete_arn_and_variable_names() -> None:
    arn = "arn:aws:secretsmanager:us-west-2:111111111111:secret:obs/langfuse-AbC123"
    config = _config({"observability_secret_arn": arn})
    assert config.observability_secret_keys == (
        "LANGFUSE_PUBLIC_KEY",
        "LANGFUSE_SECRET_KEY",
    )
    keys = _config(
        {"observability_secret_arn": arn, "observability_secret_keys": "A_1, B"}
    ).observability_secret_keys
    assert keys == ("A_1", "B")
    # A partial ARN (no 6-character suffix) cannot be granted exactly.
    with pytest.raises(ValueError, match="complete ARN"):
        _config({"observability_secret_arn": arn[:-7]})
    with pytest.raises(ValueError, match="must name environment variables"):
        _config({"observability_secret_arn": arn, "observability_secret_keys": "A-B"})
    with pytest.raises(ValueError, match="only applies with observability_secret_arn"):
        _config({"observability_secret_keys": "A"})


_SECRET = "arn:aws:secretsmanager:{}:111111111111:secret:obs/headers-AbC123"


@pytest.mark.parametrize(
    ("context", "fails"),
    [
        ({"observability_secret_arn": _SECRET.format("us-west-2")}, False),
        ({"observability_secret_arn": _SECRET.format("us-east-1")}, True),
        (
            {
                "observability_secret_arn": _SECRET.format("us-east-1"),
                "network_mode": "public",
            },
            False,
        ),
    ],
    ids=["private-same-region", "private-cross-region", "public-cross-region"],
)
def test_a_private_deployment_needs_the_secret_in_its_region(
    context: dict[str, Any], fails: bool
) -> None:
    # Private mode's Secrets Manager endpoint is in the deploy region only.
    config = _config(context)
    if not fails:
        config.check_deploy_region("us-west-2")
        return
    with pytest.raises(ValueError, match="observability_secret_arn is in 'us-east-1'"):
        config.check_deploy_region("us-west-2")


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (None, None),
        ("lightrag", ("lightrag",)),
        (" LightRAG , raptor,lightrag ", ("lightrag", "raptor")),
        (["graphrag", "hipporag"], ("graphrag", "hipporag")),
    ],
    ids=["unset", "one", "cli-string-deduplicated", "json-list"],
)
def test_methodologies_parse_a_list_or_a_cli_string(
    value: Any, expected: tuple[str, ...] | None
) -> None:
    context = {} if value is None else {"methodologies": value}
    assert _config(context).methodologies == expected


@pytest.mark.parametrize(
    ("value", "message"),
    [
        ("lightrag,graph_rag", "unknown methodology 'graph_rag'; valid: graphrag"),
        (" , ", "no methodology given"),
        (3, "must be a list of methodologies"),
    ],
)
def test_methodologies_fail_at_synth_naming_the_valid_ones(
    value: Any, message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        _config({"methodologies": value})


def test_methodology_names_are_the_packages() -> None:
    # The IaC environment does not install the package: read the enum's
    # values from its source, so a methodology added there is accepted here.
    import ast
    from pathlib import Path

    from iac.config import METHODOLOGIES

    source = (
        Path(__file__).resolve().parents[2]
        / "unified_kg_rag"
        / "domain"
        / "models"
        / "methodology.py"
    )
    tree = ast.parse(source.read_text(encoding="utf-8"))
    (enum,) = (
        node
        for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name == "Methodology"
    )
    values = tuple(
        node.value.value
        for node in enum.body
        if isinstance(node, ast.Assign) and isinstance(node.value, ast.Constant)
    )
    assert values and values == METHODOLOGIES


def test_env_name_too_long_for_a_physical_name_fails_at_synth() -> None:
    # 16 characters fit the guardrail name in the longest region, 17 do not.
    _config({"env_name": "x" * 16}).check_physical_names(None)
    with pytest.raises(ValueError, match=r"guardrail name \(51 characters"):
        _config({"env_name": "x" * 17}).check_physical_names(None)
    # A known, shorter region leaves room: us-east-1 fits 21.
    _config({"env_name": "x" * 21}).check_physical_names("us-east-1")
    with pytest.raises(ValueError, match="cache bucket name") as raised:
        _config({"env_name": "x" * 26}).check_physical_names("us-east-1")
    assert "cache_bucket_name" in str(raised.value)
    # A reused bucket and no guardrail make no such name.
    _config(
        {
            "env_name": "x" * 40,
            "cache_bucket_name": "my-cache",
            "create_guardrail": "false",
        }
    ).check_physical_names("us-east-1")
    # The guardrail lives in bedrock_region.
    with pytest.raises(ValueError, match="guardrail name"):
        _config({"env_name": "x" * 21}).check_physical_names(
            "us-east-1", "ap-southeast-2"
        )
