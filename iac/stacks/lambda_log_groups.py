# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""A stack-owned log group for every Lambda function in the app.

Besides the handlers of the OpenSearch Nori package custom resource (with
``opensearch_nori_package``), which name a group of their own, CDK adds three
Lambda functions as custom-resource handlers (the VPC default security group
restriction, the S3 auto-delete, the AwsCustomResource singleton). With no
logging config each logs to the ``/aws/lambda/<function name>`` group Lambda
creates on its first invocation: kept forever, not encrypted with the
``use_cmk`` key, and left behind by ``cdk destroy``. CDK's
``@aws-cdk/aws-lambda:useCdkManagedLogGroup`` flag covers only the singleton
(the other two are L1 ``CfnResource``s), so this points each function's
``LoggingConfig`` at a group the stack owns instead.

The group is referenced, so CloudFormation creates it before the function and
deletes it after the function, which runs after the custom resource's delete
handler: the delete-time invocation still logs to it. Lambda delivers a
function's logs asynchronously, though, and a delivery that comes after the
group is gone makes the function's role create it again (``CreateLogGroup``
from the managed basic execution policy), with no retention, key or tags and
outside every stack: a deployed ``cdk destroy`` left one so. Every function's
role is therefore denied ``logs:CreateLogGroup`` on its stack-owned group (the
Nori handlers' too), in a policy inline in the role, which lives as long as
the role does; such a late delivery is dropped.
"""

from __future__ import annotations

from aws_cdk import (
    ArnFormat,
    CfnResource,
    CustomResourceProviderBase,
    RemovalPolicy,
    Stack,
)
from aws_cdk import aws_iam as iam
from aws_cdk import aws_kms as kms
from aws_cdk import aws_lambda as lambda_
from aws_cdk import aws_logs as logs
from constructs import Construct

from iac.stacks.log_retention import set_retention


def own_lambda_log_groups(
    scope: Construct,
    *,
    retention_days: int,
    removal_policy: RemovalPolicy,
    kms_key: kms.IKey | None,
) -> int:
    """Give every ``AWS::Lambda::Function`` under ``scope`` that names no log
    group of its own a log group beside it, with ``retention_days``,
    ``removal_policy`` and ``kms_key``, and deny every function's role
    ``logs:CreateLogGroup`` on the stack-owned group it logs to (this one or
    the one it names). Call it once the stacks are built. Returns the number
    of groups added."""
    added = 0
    for function in scope.node.find_all():
        if not (
            isinstance(function, CfnResource)
            and function.cfn_resource_type == "AWS::Lambda::Function"
        ):
            continue
        parent = function.node.scope
        if parent is None or parent.node.try_find_child(_DENIED) is not None:
            continue  # the root, or a function this went over already
        if isinstance(function, lambda_.CfnFunction) and function.logging_config:
            named = _named_group(function)
            if named is not None:
                _deny_recreating(parent, named)
            continue
        group = logs.LogGroup(
            parent,
            f"{function.node.id}Logs",
            encryption_key=kms_key,
            removal_policy=removal_policy,
        )
        set_retention(group, retention_days)
        function.add_property_override(
            "LoggingConfig", {"LogGroup": group.log_group_name}
        )
        _deny_recreating(parent, group)
        added += 1
    return added


_DENIED = "NoLogGroupAfterTeardown"


def _named_group(function: lambda_.CfnFunction) -> logs.LogGroup | None:
    """The log group of ``function``'s stack that its logging config names,
    or None for a group outside the stack (or no group)."""
    stack = Stack.of(function)
    ref = (stack.resolve(function.logging_config) or {}).get("logGroup")
    if not (isinstance(ref, dict) and "Ref" in ref):
        return None
    for node in stack.node.find_all():
        if (
            isinstance(node, logs.CfnLogGroup)
            and stack.get_logical_id(node) == ref["Ref"]
            and isinstance(node.node.scope, logs.LogGroup)
        ):
            return node.node.scope
    return None


def _deny_recreating(function_scope: Construct, group: logs.LogGroup) -> None:
    """Deny the role of the function ``function_scope`` holds
    ``logs:CreateLogGroup`` on ``group``, inline in the role. A function of
    another kind fails the synth, so none is left without the deny."""
    Construct(function_scope, _DENIED)  # marks the function as done
    stack = Stack.of(group)
    statement = iam.PolicyStatement(
        sid=_DENIED,
        effect=iam.Effect.DENY,
        actions=["logs:CreateLogGroup"],
        # The action's resource is the group's ARN without the ":*" the
        # LogGroup's Arn attribute ends in; both are listed.
        resources=[
            stack.format_arn(
                service="logs",
                resource="log-group",
                resource_name=group.log_group_name,
                arn_format=ArnFormat.COLON_RESOURCE_NAME,
            ),
            group.log_group_arn,
        ],
    )
    if isinstance(function_scope, CustomResourceProviderBase):
        # An L1 AWS::IAM::Role: the statement joins its inline policy.
        function_scope.add_to_role_policy(stack.resolve(statement.to_json()))
        return
    if isinstance(function_scope, lambda_.Function) and isinstance(
        function_scope.role, iam.Role
    ):
        # Not add_to_principal_policy: that is a separate AWS::IAM::Policy,
        # which CloudFormation may delete before the role and the group.
        role = function_scope.role.node.default_child
        assert isinstance(role, iam.CfnRole)
        policies = stack.resolve(role.policies) or []
        role.add_property_override(
            "Policies",
            [
                *policies,
                {
                    "PolicyName": _DENIED,
                    "PolicyDocument": iam.PolicyDocument(
                        statements=[statement]
                    ).to_json(),
                },
            ],
        )
        return
    raise TypeError(
        f"{function_scope.node.path}: no role to deny logs:CreateLogGroup on its "
        "log group (a Lambda function of a kind lambda_log_groups does not know)"
    )
