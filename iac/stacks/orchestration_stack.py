# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Orchestration: a Step Functions state machine that runs the ingestion
pipeline as one resumable Fargate task.

The task runs ``run-ingestion`` over every stage with ``--s3-sync``: each stage's
output is uploaded to S3 as the stage finishes, and on SIGTERM (the execution
timed out or was stopped) the task uploads what it has and exits. Re-running
an execution with the same ``pipeline_id`` therefore resumes at the stage that
was running, and that stage's answered model calls come from the LLM response
cache.

The task is retried only when ECS fails to start it (a container that exits
non-zero is a pipeline failure, and rerunning it repeats the same work); its
error is caught and published, with the execution id, to an SNS topic. With
``ingestion_fargate_spot`` the task runs on Fargate Spot, and a task that Spot
interrupted (SIGTERM, then the checkpointed stop) is the one exception: it is
run again with the same input, up to ``spot_interruption_retries`` times,
after ``spot_retry_wait_seconds``, and the new task resumes from the S3
checkpoint like any re-run with the same ``pipeline_id``. The state machine input carries only ``source_directory`` (an s3:// URI the
container entrypoint syncs locally) and ``pipeline_id``. There is no
full-vs-incremental switch: a run is incremental when
``providers.doc_status.enabled`` is set in the baked-in config.

The ingestion task definition lives in this stack, with the state machine
that runs its revision, while its role, the cluster, the image repository
and the log group stay in the compute stack. A task definition in the
compute stack would reach the state machine as a CloudFormation export of
its ARN, and a deploy that replaces it (a new image tag, guardrail version,
size or analyzer) would then fail: an export another stack imports cannot
change. Here the revision is a reference within one template, so a
``cdk deploy --all`` that changes the task definition also points the state
machine at the new revision.
"""

from __future__ import annotations

from aws_cdk import CfnOutput, Duration, Fn, RemovalPolicy, Stack, Token
from aws_cdk import aws_budgets as budgets
from aws_cdk import aws_ecs as ecs
from aws_cdk import aws_iam as iam
from aws_cdk import aws_kms as kms
from aws_cdk import aws_logs as logs
from aws_cdk import aws_sns as sns
from aws_cdk import aws_sns_subscriptions as subscriptions
from aws_cdk import aws_stepfunctions as sfn
from aws_cdk import aws_stepfunctions_tasks as tasks
from constructs import Construct

from iac.config import DeploymentConfig
from iac.stacks.compute_stack import ComputeStack
from iac.stacks.log_queries import RUN_ERRORS, query_name
from iac.stacks.log_retention import set_retention
from iac.stacks.networking_stack import NetworkingStack

# The alerts of the Billing console's monthly cost budget template: actual
# spend past 85% and 100% of the limit, and a forecast past 100%.
BUDGET_NOTIFICATIONS = (("ACTUAL", 85), ("ACTUAL", 100), ("FORECASTED", 100))


class OrchestrationStack(Stack):
    def __init__(
        self,
        scope: Construct,
        construct_id: str,
        config: DeploymentConfig,
        networking: NetworkingStack,
        compute: ComputeStack,
        cache_bucket_name: str,
        kms_key: kms.IKey | None = None,
        **kwargs,
    ) -> None:
        super().__init__(scope, construct_id, **kwargs)
        self.config = config
        self.networking = networking
        self.compute = compute
        self.cache_bucket_name = cache_bucket_name

        # The alarm topic always gets its OWN customer-managed key. CloudWatch
        # alarms can only publish to an encrypted topic whose key policy lets
        # cloudwatch.amazonaws.com use the key; the AWS-managed alias/aws/sns key
        # policy cannot be edited and the shared data CMK only trusts the account
        # root, so either one silently drops every alarm notification. See
        # "Enable compatibility between event sources from AWS services and
        # encrypted topics" in the SNS developer guide.
        self.topic_key = kms.Key(
            self,
            "AlarmTopicKey",
            description="unified-kg-rag-on-aws alarm topic key (CloudWatch alarms "
            "+ Step Functions publish)",
            enable_key_rotation=True,
            removal_policy=(
                RemovalPolicy.DESTROY
                if config.removal_destroy
                else RemovalPolicy.RETAIN
            ),
        )
        self.topic_key.add_to_resource_policy(
            iam.PolicyStatement(
                sid="AllowCloudWatchAlarmsToPublish",
                principals=[iam.ServicePrincipal("cloudwatch.amazonaws.com")],
                actions=["kms:Decrypt", "kms:GenerateDataKey*"],
                resources=["*"],
                conditions={"StringEquals": {"aws:SourceAccount": self.account}},
            )
        )
        self.alarm_topic = sns.Topic(
            self,
            "PipelineAlarms",
            topic_name=f"{config.prefix}-pipeline-alarms",
            master_key=self.topic_key,
        )
        # The first add_to_resource_policy creates an AWS::SNS::TopicPolicy
        # that REPLACES the topic's default policy, so a policy holding only
        # the TLS Deny leaves CloudWatch alarms (a service principal) without
        # an Allow and every alarm action fails with "not authorized to
        # perform: SNS:Publish". The Step Functions role is an IAM principal
        # of this account: its identity policy (SnsPublish grants it) is
        # enough, and the topic policy needs no statement for it.
        self.alarm_topic.add_to_resource_policy(
            iam.PolicyStatement(
                sid="AllowCloudWatchAlarmsToPublish",
                principals=[iam.ServicePrincipal("cloudwatch.amazonaws.com")],
                actions=["sns:Publish"],
                resources=[self.alarm_topic.topic_arn],
                conditions={"StringEquals": {"aws:SourceAccount": self.account}},
            )
        )
        # Require TLS for all publishers (defense in depth).
        self.alarm_topic.add_to_resource_policy(
            iam.PolicyStatement(
                effect=iam.Effect.DENY,
                principals=[iam.AnyPrincipal()],
                actions=["sns:Publish"],
                resources=[self.alarm_topic.topic_arn],
                conditions={"Bool": {"aws:SecureTransport": "false"}},
            )
        )
        if config.monthly_budget_usd is not None:
            self._add_monthly_budget(config.monthly_budget_usd)
        if config.alarm_email:
            self.alarm_topic.add_subscription(
                subscriptions.EmailSubscription(config.alarm_email)
            )

        # Execution logging for audit/debug (operational excellence).
        self.log_group = logs.LogGroup(
            self,
            "PipelineLogs",
            log_group_name=f"/{config.prefix}/pipeline",
            # The shared CMK when use_cmk (Step Functions log delivery needs
            # only the logs service principal in the key policy).
            encryption_key=kms_key,
            # Fixed name: retained copies would collide on the next deploy.
            removal_policy=(
                RemovalPolicy.DESTROY
                if config.removal_destroy
                else RemovalPolicy.RETAIN
            ),
        )
        set_retention(self.log_group, config.log_retention_days)

        # The task's failure handler: the Catch keeps the state input
        # and adds the error under $.error, so the message carries the run id
        # and the error (its name and, when the error has one, its cause: the
        # stopped ECS task, with its exit code and the command). The
        # error is rendered whole: a path to an absent Cause would fail the
        # publish itself.
        publish = tasks.SnsPublish(
            self,
            "NotifyFailure",
            topic=self.alarm_topic,
            subject="unified-kg-rag-on-aws ingestion failed",
            message=sfn.TaskInput.from_object(
                {
                    "execution_id": sfn.JsonPath.execution_id,
                    "pipeline_id": sfn.JsonPath.string_at("$.pipeline_id"),
                    "error": sfn.JsonPath.json_to_string(
                        sfn.JsonPath.object_at("$.error")
                    ),
                    # The run's stage and error class are in its task log:
                    # the saved query lists its ERROR records by pipeline_id.
                    "logs_insights_query": query_name(config.prefix, RUN_ERRORS),
                }
            ),
            result_path=sfn.JsonPath.DISCARD,
        )
        # A throttled or transient publish error would otherwise fail the run
        # without its notification (the PipelineFailures alarm still fires).
        # States.TaskFailed matches every task error except States.Timeout.
        publish.add_retry(
            errors=["States.TaskFailed"],
            interval=Duration.seconds(2),
            max_attempts=3,
            backoff_rate=2.0,
        )
        self.notify_failure = publish.next(
            sfn.Fail(self, "PipelineFailed", cause="The ingestion task failed")
        )

        self.task_definition = compute.build_task_definition(
            self,
            "IngestionTask",
            compute.task_role,
            ephemeral_storage_gib=config.ingestion_ephemeral_storage_gib,
            # A batch run, not latency-bound: its log lines wait for
            # CloudWatch Logs rather than drop the EMF records the indexing
            # alarms read.
            blocking_logs=True,
        )
        definition = self._build_definition()
        self.state_machine = sfn.StateMachine(
            self,
            "IngestionPipeline",
            state_machine_name=f"{config.prefix}-ingestion",
            definition_body=sfn.DefinitionBody.from_chainable(definition),
            # A run that hits this is TIMED_OUT, not FAILED: the observability
            # stack alarms on timed-out and aborted executions separately.
            timeout=Duration.hours(config.sfn_timeout_hours),
            tracing_enabled=True,  # X-Ray
            logs=sfn.LogOptions(destination=self.log_group, level=sfn.LogLevel.ALL),
        )
        # SnsPublish grants sns:Publish only; publishing to an encrypted topic
        # also needs the key (SNS docs: kms:GenerateDataKey* + kms:Decrypt).
        self.topic_key.grant(self.state_machine, "kms:Decrypt", "kms:GenerateDataKey*")
        # A RunTask that tags the task it creates (the propagated tags) is
        # also authorized for ecs:TagResource on it (ECS "Grant permission to
        # tag resources on creation"); EcsRunTask grants only RunTask. Scoped
        # to tasks this RunTask creates in this deployment's cluster (by its
        # fixed name: the cluster ARN would be another cross-stack export).
        cluster_tasks = self.format_arn(
            service="ecs",
            resource="task",
            resource_name=f"{config.prefix}-cluster/*",
        )
        self.state_machine.add_to_role_policy(
            iam.PolicyStatement(
                actions=["ecs:TagResource"],
                resources=[cluster_tasks],
                conditions={"StringEquals": {"ecs:CreateAction": "RunTask"}},
            )
        )
        # The .sync integration describes the task it started and stops it
        # when the execution is aborted; EcsRunTask grants both on "*", which
        # would stop or describe any task of the account. Both authorize
        # against the task ARN, so a Deny of every other task keeps them to
        # the tasks of this deployment's cluster (CDK's statement cannot be
        # narrowed in place).
        self.state_machine.add_to_role_policy(
            iam.PolicyStatement(
                effect=iam.Effect.DENY,
                actions=["ecs:StopTask", "ecs:DescribeTasks"],
                not_resources=[cluster_tasks],
            )
        )
        CfnOutput(self, "StateMachineArn", value=self.state_machine.state_machine_arn)

    # ---------------------------------------------------------- ingest task
    def _ingest_task(self) -> tasks.EcsRunTask:
        task_definition = self.task_definition
        container = task_definition.default_container
        assert container is not None

        run = tasks.EcsRunTask(
            self,
            "Ingest",
            integration_pattern=sfn.IntegrationPattern.RUN_JOB,  # sync: wait for exit
            cluster=self.compute.cluster,
            task_definition=task_definition,
            # The revision deployed with this state machine, not the family's
            # latest ACTIVE one: a revision registered outside this deployment
            # (or by a later deploy mid-execution) is not picked up. The ARN
            # ends in ":<revision>"; it is this stack's own (see the module
            # docstring), so it is never an export.
            revision_number=Token.as_number(
                Fn.select(6, Fn.split(":", task_definition.task_definition_arn))
            ),
            launch_target=tasks.EcsFargateLaunchTarget(
                platform_version=ecs.FargatePlatformVersion.LATEST,
                # Spot only: a capacity provider strategy replaces the
                # FARGATE launch type (RunTask takes one or the other).
                capacity_provider_options=(
                    tasks.CapacityProviderOptions.custom(
                        [
                            ecs.CapacityProviderStrategy(
                                capacity_provider="FARGATE_SPOT", weight=1
                            )
                        ]
                    )
                    if self.config.ingestion_fargate_spot
                    else None
                ),
            ),
            assign_public_ip=False,
            # The task carries the task definition's tags (project,
            # cost-center, owner), so its Fargate cost is allocated with the
            # rest of the deployment.
            propagated_tag_source=ecs.PropagatedTagSource.TASK_DEFINITION,
            subnets=self.networking.app_subnets,
            security_groups=[self.networking.service_sg],
            container_overrides=[
                tasks.ContainerOverride(
                    container_definition=container,
                    # `command` must be a static array (ECS RunTask cannot take a
                    # fully-dynamic command), so the flags are static here and
                    # per-run values come from environment overrides below
                    # (the CLI reads UKR_SOURCE_DIRECTORY / UKR_PIPELINE_ID;
                    # --config-path is a fixed in-image path baked into the image).
                    command=[
                        "run-ingestion",
                        "--config-path",
                        "/app/config.yaml",
                        "--metrics-sink",
                        "cloudwatch",
                        # The task's disk is gone when it ends: the stage
                        # checkpoints and LLM response cache live in S3, so a
                        # re-run with the same pipeline id resumes from them.
                        "--s3-sync",
                        "--s3-bucket-name",
                        self.cache_bucket_name,
                    ],
                    environment=[
                        tasks.TaskEnvironmentVariable(
                            name="UKR_SOURCE_DIRECTORY",
                            value=sfn.JsonPath.string_at("$.source_directory"),
                        ),
                        tasks.TaskEnvironmentVariable(
                            name="UKR_PIPELINE_ID",
                            value=sfn.JsonPath.string_at("$.pipeline_id"),
                        ),
                    ],
                )
            ],
            result_path="$.task",
        )
        # Retry only failures to start the task (RunTask API errors, or a
        # RunTask response with `failures`, e.g. no Fargate capacity, which
        # Step Functions raises as AmazonECS.Unknown). A task that ran and
        # exited non-zero is States.TaskFailed and is not retried.
        run.add_retry(
            errors=["ECS.AmazonECSException", "AmazonECS.Unknown"],
            interval=Duration.seconds(30),
            max_attempts=2,
            backoff_rate=2.0,
        )
        on_failure = (
            self._spot_retry(run) if self.config.ingestion_fargate_spot else None
        )
        run.add_catch(
            on_failure or self.notify_failure,
            errors=["States.ALL"],
            result_path="$.error",
        )
        return run

    def _spot_retry(self, run: tasks.EcsRunTask) -> sfn.Choice:
        """The catch of a Spot ingestion task: a task Spot interrupted runs
        again, up to ``spot_interruption_retries`` times; any other failure,
        or one past the last retry, is notified as before.

        A task that exits non-zero fails the state with States.TaskFailed
        and the stopped task (DescribeTasks) as its JSON Cause, which names
        the stop code (``SpotInterruption``) and the reason ("Your Spot Task
        was interrupted."). Either is matched as a substring, which holds
        whatever the key casing and spacing. The re-run passes the same
        input, so the same ``pipeline_id`` resumes from its checkpoint; an
        empty one would start a new pipeline, so it is not retried. The wait
        before it lets the write lease of a task killed before it gave the
        lease up expire (a task that stopped cleanly gave it up expired).
        """
        cause = "$.error.Cause"
        retries = "$.spot_retries.count"
        interrupted = sfn.Condition.and_(
            sfn.Condition.string_equals("$.error.Error", "States.TaskFailed"),
            sfn.Condition.is_present(cause),
            sfn.Condition.is_string(cause),
            sfn.Condition.or_(
                sfn.Condition.string_matches(cause, "*SpotInterruption*"),
                sfn.Condition.string_matches(cause, "*Your Spot Task was interrupted*"),
            ),
            sfn.Condition.is_string("$.pipeline_id"),
            sfn.Condition.not_(sfn.Condition.string_equals("$.pipeline_id", "")),
            sfn.Condition.is_present(retries),
            sfn.Condition.number_less_than(
                retries, self.config.spot_interruption_retries
            ),
        )
        rerun = (
            sfn.Pass(
                self,
                "CountSpotRetry",
                parameters={
                    "count.$": f"States.MathAdd({retries}, 1)",
                },
                result_path="$.spot_retries",
            )
            .next(
                sfn.Wait(
                    self,
                    "WaitBeforeSpotRetry",
                    time=sfn.WaitTime.duration(
                        Duration.seconds(self.config.spot_retry_wait_seconds)
                    ),
                )
            )
            .next(run)
        )
        return (
            sfn.Choice(self, "SpotInterrupted")
            .when(interrupted, rerun)
            .otherwise(self.notify_failure)
        )

    # ---------------------------------------------------------- definition
    def _build_definition(self) -> sfn.IChainable:
        ingest = self._ingest_task().next(sfn.Succeed(self, "PipelineComplete"))
        if not self.config.ingestion_fargate_spot:
            return ingest
        # The Spot re-run count, in the state (the input carries none).
        return sfn.Pass(
            self,
            "InitSpotRetries",
            result=sfn.Result.from_object({"count": 0}),
            result_path="$.spot_retries",
        ).next(ingest)

    def _add_monthly_budget(self, limit_usd: int) -> None:
        """A monthly cost budget over the resources tagged ``env=<env_name>``
        (the tag the app puts on every resource), notifying the alarm topic.

        Budgets publishes as ``budgets.amazonaws.com``: the topic policy and,
        as the topic is encrypted, the topic key's policy must let it ("Creating
        an Amazon SNS topic for budget notifications", AWS Billing and Cost
        Management user guide), or the budget cannot notify.
        """
        budgets_service = iam.ServicePrincipal("budgets.amazonaws.com")
        self.topic_key.add_to_resource_policy(
            iam.PolicyStatement(
                sid="AllowBudgetsToPublish",
                principals=[budgets_service],
                actions=["kms:Decrypt", "kms:GenerateDataKey*"],
                resources=["*"],
                conditions={"StringEquals": {"aws:SourceAccount": self.account}},
            )
        )
        self.alarm_topic.add_to_resource_policy(
            iam.PolicyStatement(
                sid="AllowBudgetsToPublish",
                principals=[budgets_service],
                actions=["sns:Publish"],
                resources=[self.alarm_topic.topic_arn],
                conditions={
                    "StringEquals": {"aws:SourceAccount": self.account},
                    "ArnLike": {
                        "aws:SourceArn": f"arn:{self.partition}:budgets::{self.account}:*"
                    },
                },
            )
        )
        subscriber = budgets.CfnBudget.SubscriberProperty(
            subscription_type="SNS", address=self.alarm_topic.topic_arn
        )
        budget = budgets.CfnBudget(
            self,
            "MonthlyBudget",
            budget=budgets.CfnBudget.BudgetDataProperty(
                budget_name=f"{self.config.prefix}-monthly-cost",
                budget_type="COST",
                time_unit="MONTHLY",
                budget_limit=budgets.CfnBudget.SpendProperty(
                    amount=limit_usd, unit="USD"
                ),
                # A user-defined cost-allocation tag, `user:<key>$<value>`;
                # it matches only once the tag is activated in the payer
                # account's Billing console.
                cost_filters={"TagKeyValue": [f"user:env${self.config.env_name}"]},
            ),
            notifications_with_subscribers=[
                budgets.CfnBudget.NotificationWithSubscribersProperty(
                    notification=budgets.CfnBudget.NotificationProperty(
                        notification_type=kind,
                        comparison_operator="GREATER_THAN",
                        threshold=percent,
                        threshold_type="PERCENTAGE",
                    ),
                    subscribers=[subscriber],
                )
                for kind, percent in BUDGET_NOTIFICATIONS
            ],
        )
        # Budgets checks that it may publish to the topic when the budget is
        # created, so the topic policy goes first.
        topic_policy = self.alarm_topic.node.find_child("Policy")
        budget.node.add_dependency(topic_policy)
