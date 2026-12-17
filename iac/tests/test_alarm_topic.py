# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Alarm-topic encryption assertions (offline synth, no lookups).

CloudWatch alarms and the Step Functions failure notifications both publish to
the KMS-encrypted alarm topic. Delivery only works when the topic key lets
cloudwatch.amazonaws.com use it and the state machine role holds the key.
"""

from __future__ import annotations

import json
from typing import Any

import aws_cdk as cdk
import pytest
from aws_cdk.assertions import Match, Template

from iac.config import DeploymentConfig
from iac.stacks.compute_stack import ComputeStack
from iac.stacks.networking_stack import NetworkingStack
from iac.stacks.orchestration_stack import OrchestrationStack
from iac.stacks.security_stack import SecurityStack
from iac.stacks.storage_stack import StorageStack

_ENV = cdk.Environment(account="111111111111", region="us-west-2")


def _orchestration_template(context: dict[str, Any]) -> Template:
    app = cdk.App(context=context)
    config = DeploymentConfig.from_context(app)
    security = SecurityStack(app, "Sec", config=config, env=_ENV)
    networking = NetworkingStack(app, "Net", config=config, env=_ENV)
    storage = StorageStack(
        app,
        "Store",
        config=config,
        networking=networking,
        kms_key=security.kms_key,
        env=_ENV,
    )
    compute = ComputeStack(
        app,
        "Compute",
        config=config,
        networking=networking,
        storage=storage,
        kms_key=security.kms_key,
        env=_ENV,
    )
    orchestration = OrchestrationStack(
        app,
        "Orch",
        config=config,
        networking=networking,
        compute=compute,
        cache_bucket_name=storage.cache_bucket.bucket_name,
        env=_ENV,
    )
    return Template.from_stack(orchestration)


@pytest.fixture(
    scope="module", params=[{}, {"use_cmk": "true"}], ids=["default", "cmk"]
)
def template(request: pytest.FixtureRequest) -> Template:
    return _orchestration_template(request.param)


def _topic_key_id(template: Template) -> str:
    (topic,) = template.find_resources("AWS::SNS::Topic").values()
    key_ref = topic["Properties"]["KmsMasterKeyId"]
    # A customer-managed key in this stack, never the AWS-managed alias/aws/sns.
    assert isinstance(key_ref, dict) and "Fn::GetAtt" in key_ref, key_ref
    return str(key_ref["Fn::GetAtt"][0])


def test_topic_uses_a_customer_managed_key(template: Template) -> None:
    key = template.find_resources("AWS::KMS::Key")[_topic_key_id(template)]
    assert key["Properties"]["EnableKeyRotation"] is True


def test_topic_key_policy_allows_cloudwatch(template: Template) -> None:
    key = template.find_resources("AWS::KMS::Key")[_topic_key_id(template)]
    statements = key["Properties"]["KeyPolicy"]["Statement"]
    cloudwatch = [
        s
        for s in statements
        if s.get("Principal", {}).get("Service") == "cloudwatch.amazonaws.com"
    ]
    assert len(cloudwatch) == 1
    assert set(cloudwatch[0]["Action"]) == {"kms:Decrypt", "kms:GenerateDataKey*"}


def _topic_policy_statements(template: Template) -> list[dict[str, Any]]:
    (policy,) = template.find_resources("AWS::SNS::TopicPolicy").values()
    return list(policy["Properties"]["PolicyDocument"]["Statement"])


def test_topic_policy_allows_cloudwatch_alarms_to_publish(template: Template) -> None:
    # A topic policy replaces the default one: without this Allow, every
    # CloudWatch alarm action fails "not authorized to perform: SNS:Publish".
    allow = [
        s
        for s in _topic_policy_statements(template)
        if s["Effect"] == "Allow"
        and s.get("Principal", {}).get("Service") == "cloudwatch.amazonaws.com"
    ]
    assert len(allow) == 1, _topic_policy_statements(template)
    (statement,) = allow
    assert statement["Action"] == "sns:Publish"
    assert statement["Resource"] == {"Ref": _topic_logical_id(template)}
    assert statement["Condition"] == {
        "StringEquals": {"aws:SourceAccount": "111111111111"}
    }


def test_topic_policy_keeps_the_tls_deny(template: Template) -> None:
    deny = [s for s in _topic_policy_statements(template) if s["Effect"] == "Deny"]
    assert len(deny) == 1
    assert deny[0]["Principal"] == {"AWS": "*"}
    assert deny[0]["Action"] == "sns:Publish"
    assert deny[0]["Condition"] == {"Bool": {"aws:SecureTransport": "false"}}
    # No other statement: the Step Functions role publishes through its
    # identity policy, and an Allow for "*" would open the topic.
    assert len(_topic_policy_statements(template)) == 2


def _topic_logical_id(template: Template) -> str:
    (logical_id,) = template.find_resources("AWS::SNS::Topic")
    return str(logical_id)


def test_state_machine_role_can_publish_to_the_topic(template: Template) -> None:
    template.has_resource_properties(
        "AWS::IAM::Policy",
        {
            "PolicyDocument": {
                "Statement": Match.array_with(
                    [
                        Match.object_like(
                            {
                                "Action": "sns:Publish",
                                "Effect": "Allow",
                                "Resource": {"Ref": _topic_logical_id(template)},
                            }
                        )
                    ]
                )
            }
        },
    )


def test_state_machine_role_can_use_topic_key(template: Template) -> None:
    key_id = _topic_key_id(template)
    template.has_resource_properties(
        "AWS::IAM::Policy",
        {
            "PolicyDocument": {
                "Statement": Match.array_with(
                    [
                        Match.object_like(
                            {
                                "Action": ["kms:Decrypt", "kms:GenerateDataKey*"],
                                "Resource": {"Fn::GetAtt": [key_id, "Arn"]},
                            }
                        )
                    ]
                )
            }
        },
    )


def _definition(template: Template) -> dict[str, Any]:
    (machine,) = template.find_resources("AWS::StepFunctions::StateMachine").values()
    parts = machine["Properties"]["DefinitionString"]["Fn::Join"][1]
    # Tokens (ARNs) are joined into string values; the rest is plain JSON.
    text = "".join(p if isinstance(p, str) else "TOKEN" for p in parts)
    return dict(json.loads(text))


def test_the_task_retries_only_task_start_errors(template: Template) -> None:
    states = _definition(template)["States"]
    state = states["Ingest"]
    (retry,) = state["Retry"]
    assert retry["ErrorEquals"] == ["ECS.AmazonECSException", "AmazonECS.Unknown"]
    (catch,) = state["Catch"]
    assert catch == {
        "ErrorEquals": ["States.ALL"],
        "ResultPath": "$.error",
        "Next": "NotifyFailure",
    }
    # A throttled or transient publish is retried; otherwise the run would
    # fail without its notification.
    (publish_retry,) = states["NotifyFailure"]["Retry"]
    assert publish_retry["ErrorEquals"] == ["States.TaskFailed"]
    assert publish_retry["MaxAttempts"] >= 2
    message = states["NotifyFailure"]["Parameters"]["Message"]
    assert message["execution_id.$"] == "$$.Execution.Id"
    # The whole error object: a States.TaskFailed or States.Timeout error may
    # carry no Cause, and a "$.error.Cause" path would fail the publish.
    assert message["error.$"] == "States.JsonToString($.error)"
    assert not [v for v in message.values() if "$.error." in str(v)]


def test_state_machine_timeout_is_configurable() -> None:
    template = _orchestration_template({"sfn_timeout_hours": 12})
    assert _definition(template)["TimeoutSeconds"] == 12 * 3600


def test_one_task_runs_every_stage_and_resumes(template: Template) -> None:
    # No --enabled-stages window and no --resume-from-stage: the task runs
    # every stage, and a re-run execution skips the ones a previous attempt
    # checkpointed to S3 (an explicit start would redo them).
    states = _definition(template)["States"]
    assert [name for name, s in states.items() if s["Type"] == "Task"] == [
        "Ingest",
        "NotifyFailure",
    ]
    assert states["Ingest"]["Next"] == "PipelineComplete"
    (override,) = states["Ingest"]["Parameters"]["Overrides"]["ContainerOverrides"]
    command = override["Command"]
    assert command[0] == "run-ingestion"
    assert "--enabled-stages" not in command
    assert "--resume-from-stage" not in command
    assert "--s3-sync" in command


def test_the_task_runs_the_revision_deployed_with_it(template: Template) -> None:
    # The family name alone runs its latest ACTIVE revision, which a
    # registration outside this deployment can change.
    (machine,) = template.find_resources("AWS::StepFunctions::StateMachine").values()
    parts = machine["Properties"]["DefinitionString"]["Fn::Join"][1]
    at = next(
        i
        for i, p in enumerate(parts)
        if isinstance(p, str) and '"TaskDefinition":"' in p
    )
    family = parts[at].rsplit('"TaskDefinition":"', 1)[1]
    assert family.endswith(":")
    revision = parts[at + 1]
    assert revision["Fn::Select"][0] == 6
    assert revision["Fn::Select"][1]["Fn::Split"][0] == ":"


def _topic_logical_id(template: Template) -> str:
    (topic_id,) = template.find_resources("AWS::SNS::Topic")
    return str(topic_id)


def test_no_budget_unless_a_monthly_limit_is_set(template: Template) -> None:
    # Opt-in: without monthly_budget_usd nothing of the budget is synthesized,
    # not even the Budgets statements in the topic and key policies.
    template.resource_count_is("AWS::Budgets::Budget", 0)
    assert "budgets.amazonaws.com" not in json.dumps(template.to_json())


@pytest.mark.parametrize("cmk", [False, True], ids=["default", "cmk"])
def test_a_monthly_budget_notifies_the_alarm_topic(cmk: bool) -> None:
    context = {"monthly_budget_usd": "40"}
    if cmk:
        context["use_cmk"] = "true"
    template = _orchestration_template(context)
    budgets = template.find_resources("AWS::Budgets::Budget")
    assert len(budgets) == 1
    ((budget_id, budget),) = budgets.items()
    data = budget["Properties"]["Budget"]
    assert data["BudgetLimit"] == {"Amount": 40, "Unit": "USD"}
    assert (data["BudgetType"], data["TimeUnit"]) == ("COST", "MONTHLY")
    assert data["BudgetName"] == "graphrag-monthly-cost"
    # The env tag the app puts on every resource (a user cost-allocation tag).
    assert data["CostFilters"] == {"TagKeyValue": ["user:env$dev"]}
    topic_ref = {"Ref": _topic_logical_id(template)}
    notifications = budget["Properties"]["NotificationsWithSubscribers"]
    assert [
        (n["Notification"]["NotificationType"], n["Notification"]["Threshold"])
        for n in notifications
    ] == [("ACTUAL", 85), ("ACTUAL", 100), ("FORECASTED", 100)]
    for n in notifications:
        assert n["Notification"]["ThresholdType"] == "PERCENTAGE"
        assert n["Subscribers"] == [{"SubscriptionType": "SNS", "Address": topic_ref}]

    # Budgets publishes as its service principal: the topic policy lets it
    # (for this account's budgets only), the policy exists before the budget,
    # and the topic's own key lets it encrypt.
    (policy_id,) = template.find_resources("AWS::SNS::TopicPolicy")
    assert policy_id in budget["DependsOn"], budget_id
    template.has_resource_properties(
        "AWS::SNS::TopicPolicy",
        {
            "PolicyDocument": {
                "Statement": Match.array_with(
                    [
                        Match.object_like(
                            {
                                "Sid": "AllowBudgetsToPublish",
                                "Effect": "Allow",
                                "Principal": {"Service": "budgets.amazonaws.com"},
                                "Action": "sns:Publish",
                                "Resource": topic_ref,
                                "Condition": {
                                    "StringEquals": {
                                        "aws:SourceAccount": "111111111111"
                                    },
                                    "ArnLike": {
                                        "aws:SourceArn": Match.any_value(),
                                    },
                                },
                            }
                        )
                    ]
                )
            }
        },
    )
    key = template.find_resources("AWS::KMS::Key")[_topic_key_id(template)]
    (statement,) = [
        s
        for s in key["Properties"]["KeyPolicy"]["Statement"]
        if s.get("Sid") == "AllowBudgetsToPublish"
    ]
    assert statement["Principal"] == {"Service": "budgets.amazonaws.com"}
    assert set(statement["Action"]) == {"kms:Decrypt", "kms:GenerateDataKey*"}
    assert statement["Condition"] == {
        "StringEquals": {"aws:SourceAccount": "111111111111"}
    }
