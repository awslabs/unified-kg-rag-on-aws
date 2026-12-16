# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Stack-owned log groups for CDK's Lambda functions and for Container
Insights (offline synth): ``cdk destroy`` leaves no log group behind."""

from __future__ import annotations

import json

import aws_cdk as cdk
import pytest
from aws_cdk.assertions import Template

from iac.config import DeploymentConfig
from iac.stacks.compute_stack import ComputeStack
from iac.stacks.lambda_log_groups import own_lambda_log_groups
from iac.stacks.networking_stack import NetworkingStack
from iac.stacks.security_stack import SecurityStack
from iac.stacks.storage_stack import StorageStack

_ENV = cdk.Environment(account="111111111111", region="us-west-2")


def _stacks(
    context: dict[str, str],
) -> tuple[cdk.App, DeploymentConfig, list[cdk.Stack]]:
    app = cdk.App(context=context)
    config = DeploymentConfig.from_context(app)
    key = SecurityStack(app, "Sec", config=config, env=_ENV).kms_key
    networking = NetworkingStack(app, "Net", config=config, kms_key=key, env=_ENV)
    storage = StorageStack(
        app, "Store", config=config, networking=networking, kms_key=key, env=_ENV
    )
    compute = ComputeStack(
        app,
        "Compute",
        config=config,
        networking=networking,
        storage=storage,
        kms_key=key,
        env=_ENV,
    )
    own_lambda_log_groups(
        app,
        retention_days=config.log_retention_days,
        removal_policy=(
            cdk.RemovalPolicy.DESTROY
            if config.removal_destroy
            else cdk.RemovalPolicy.RETAIN
        ),
        kms_key=key,
    )
    return app, config, [networking, storage, compute]


@pytest.mark.parametrize(
    ("context", "policy"),
    [
        ({}, "Delete"),
        ({"use_cmk": "true", "env_name": "prod"}, "Retain"),
    ],
    ids=["dev", "prod-cmk"],
)
def test_every_function_and_the_cluster_log_to_groups_the_stack_owns(
    context: dict[str, str], policy: str
) -> None:
    _, config, stacks = _stacks(context)
    functions = 0
    for stack in stacks:
        resources = Template.from_stack(stack).to_json()["Resources"]
        for resource in resources.values():
            if resource["Type"] != "AWS::Lambda::Function":
                continue
            functions += 1
            group = resources[
                resource["Properties"]["LoggingConfig"]["LogGroup"]["Ref"]
            ]
            assert group["Properties"]["RetentionInDays"] == config.log_retention_days
            # A generated name: an upgraded stack does not clash with the
            # /aws/lambda/<function> group Lambda created before.
            assert "LogGroupName" not in group["Properties"]
            assert group["DeletionPolicy"] == policy
            assert ("KmsKeyId" in group["Properties"]) is config.use_cmk
            # The role may not create the group again once a teardown deleted
            # it (a late log delivery of the delete handler did so): a deny in
            # a policy inline in the role, so it lasts as long as the role.
            group_id = resource["Properties"]["LoggingConfig"]["LogGroup"]["Ref"]
            role = resources[resource["Properties"]["Role"]["Fn::GetAtt"][0]]
            denies = [
                statement
                for policy in role["Properties"]["Policies"]
                for statement in policy["PolicyDocument"]["Statement"]
                if statement["Effect"] == "Deny"
            ]
            assert len(denies) == 1
            assert denies[0]["Action"] == "logs:CreateLogGroup"
            assert {"Fn::GetAtt": [group_id, "Arn"]} in denies[0]["Resource"]
            assert json.dumps({"Ref": group_id}) in json.dumps(denies[0]["Resource"])
    # The VPC default-SG restriction, the S3 auto-delete (dev only) and the
    # AwsCustomResource singleton.
    assert functions == (3 if policy == "Delete" else 2)


def test_the_container_insights_group_has_the_cmk_and_the_retention() -> None:
    _, config, stacks = _stacks({"use_cmk": "true"})
    template = Template.from_stack(stacks[2])
    groups = template.find_resources(
        "AWS::Logs::LogGroup",
        {
            "Properties": {
                "LogGroupName": "/aws/ecs/containerinsights/graphrag-cluster/performance"
            }
        },
    )
    assert len(groups) == 1
    # Created before the cluster, so Container Insights finds it.
    (cluster,) = template.find_resources("AWS::ECS::Cluster").values()
    assert set(groups) <= set(cluster["DependsOn"])
    template.has_resource(
        "AWS::Logs::LogGroup",
        {
            "Properties": {
                "LogGroupName": "/aws/ecs/containerinsights/graphrag-cluster/performance",
                "RetentionInDays": config.log_retention_days,
                "KmsKeyId": {"Fn::ImportValue": cdk.assertions.Match.any_value()},
            },
            "DeletionPolicy": "Delete",
        },
    )


def test_a_second_call_adds_no_group() -> None:
    app, config, _ = _stacks({})
    again = own_lambda_log_groups(
        app,
        retention_days=config.log_retention_days,
        removal_policy=cdk.RemovalPolicy.DESTROY,
        kms_key=None,
    )
    assert again == 0


def test_the_deny_keeps_the_roles_own_inline_statements() -> None:
    _, _, stacks = _stacks({})
    resources = Template.from_stack(stacks[0]).to_json()["Resources"]
    (role,) = (
        resource
        for logical_id, resource in resources.items()
        if resource["Type"] == "AWS::IAM::Role"
        and logical_id.startswith("CustomVpcRestrictDefaultSG")
    )
    effects = [
        statement["Effect"]
        for policy in role["Properties"]["Policies"]
        for statement in policy["PolicyDocument"]["Statement"]
    ]
    # The handler's ec2 grants stay beside the deny.
    assert effects.count("Allow") >= 1 and effects.count("Deny") == 1


def test_a_function_of_an_unknown_kind_fails_the_synth() -> None:
    app = cdk.App()
    stack = cdk.Stack(app, "S", env=_ENV)
    cdk.CfnResource(
        stack,
        "Fn",
        type="AWS::Lambda::Function",
        properties={"Role": "arn:aws:iam::111111111111:role/r"},
    )
    with pytest.raises(TypeError, match="logs:CreateLogGroup"):
        own_lambda_log_groups(
            app,
            retention_days=30,
            removal_policy=cdk.RemovalPolicy.DESTROY,
            kms_key=None,
        )
