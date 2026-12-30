# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Compute: ECR image, ECS cluster, task log group, and the two Fargate task
definitions of the data plane (one of them deployed by the orchestration
stack), each with a least-privilege task role.

- The ingestion task definition (``IngestionTask``) runs the Step Functions
  ingestion task; the orchestration stack supplies the ``run-ingestion``
  command and the run's source and pipeline id as container overrides. Its
  disk is ``ingestion_ephemeral_storage_gib``. Its role (``TaskRole``, in this
  stack) writes and deletes in the stores. The definition itself is built by
  ``build_task_definition`` in the orchestration stack, next to the state
  machine that pins its revision: see ``OrchestrationStack``.
- The query task definition (``QueryTask``) runs ``run-rag`` / ``run-eval``
  with a read-only role: Neptune reads, OpenSearch GET/HEAD and ``_search``,
  Bedrock, and the cache bucket's ``eval/`` prefix. No DynamoDB, no store
  writes.

Both run the same image with the same environment, except that queries read
the Neptune reader endpoint and cap glibc's malloc arenas
(``QUERY_MALLOC_ARENA_MAX``). Store endpoints are injected as the env vars the app reads
(UKR__AWS__NEPTUNE__ENDPOINT / UKR__AWS__OPENSEARCH__ENDPOINT / UKR__AWS__BEDROCK__REGION_NAME / UKR__AWS__S3__BUCKET_NAME).

With ``observability_secret_arn`` both task definitions read the
``observability_secret_keys`` of that Secrets Manager secret into the
environment variables of the same names (ECS task secrets: resolved at task
start by the execution role, never in the template), for the Langfuse,
Phoenix or OTLP exporter credentials.

With ``enable_cloudwatch_tracing`` the task also runs an AWS Distro for
OpenTelemetry (ADOT) collector sidecar: the app exports OTLP/HTTP to it on
localhost, and it signs (SigV4, task role) and forwards the spans to the
CloudWatch OTLP traces endpoint (``https://xray.<region>.amazonaws.com/v1/traces``).
"""

from __future__ import annotations

import json
from typing import NamedTuple

from aws_cdk import Annotations, CfnOutput, Duration, RemovalPolicy, Size, Stack
from aws_cdk import aws_ecr as ecr
from aws_cdk import aws_ecs as ecs
from aws_cdk import aws_iam as iam
from aws_cdk import aws_logs as logs
from aws_cdk import aws_s3 as s3
from aws_cdk import aws_secretsmanager as secretsmanager
from constructs import Construct

from iac.config import DeploymentConfig
from iac.stacks.guardrail_stack import GuardrailAttachment
from iac.stacks.log_retention import set_retention
from iac.stacks.networking_stack import NetworkingStack
from iac.stacks.storage_stack import StorageStack

# Cache-bucket prefix the query role may read and write: run-eval's datasets
# and result files.
EVAL_PREFIX = "eval/"

# The awslogs delivery buffer of a non-blocking container (the query task's
# app, every collector): lines past it are dropped, so it is set rather than
# left to the ECS default (docs/operations.md, "Log delivery"). Not measured.
LOG_BUFFER = Size.mebibytes(25)

# glibc's malloc arenas of the query task's process (MALLOC_ARENA_MAX). The
# query path's CPU-bound steps run on worker threads, whose per-thread arenas
# grow RSS without a leak: a console under steady load rose +350 MB in
# 72 min with the default and +50 MB with two arenas, no request failing
# either way (docs/guides/console.md, "Limits"); the nightly soak runs with
# it (docs/guides/load-testing.md). Not set on the ingestion task, whose
# threaded allocation was not measured with it.
QUERY_MALLOC_ARENA_MAX = 2


def log_driver(
    log_group: logs.ILogGroup, stream_prefix: str, *, blocking: bool
) -> ecs.LogDriver:
    """The awslogs driver of a container, its delivery mode explicit (left
    unset, ECS takes it from an account setting, non-blocking by default):
    ``blocking``, a write waits for CloudWatch Logs and no line is lost;
    otherwise lines go through a :data:`LOG_BUFFER` buffer."""
    if blocking:
        return ecs.LogDriver.aws_logs(
            stream_prefix=stream_prefix,
            log_group=log_group,
            mode=ecs.AwsLogDriverMode.BLOCKING,
        )
    return ecs.LogDriver.aws_logs(
        stream_prefix=stream_prefix,
        log_group=log_group,
        mode=ecs.AwsLogDriverMode.NON_BLOCKING,
        max_buffer_size=LOG_BUFFER,
    )


# ADOT collector v0.52.0, pinned by the multi-arch index digest (linux/amd64
# and linux/arm64, so it runs with either fargate_cpu_architecture) so a
# re-pushed tag cannot change the sidecar. Bump both together (`docker buildx imagetools
# inspect public.ecr.aws/aws-observability/aws-otel-collector:<tag>`).
COLLECTOR_REPOSITORY = "aws-observability/aws-otel-collector"
COLLECTOR_VERSION = "v0.52.0"
COLLECTOR_DIGEST = (
    "sha256:3e59ab30359e7593c4d43e990284a18641b0ffdc6eda557142014e3739c66923"
)
# Where the app's OTLP exporter sends spans: the collector in the same task
# (awsvpc tasks share one network namespace).
COLLECTOR_OTLP_HTTP = "127.0.0.1:4318"

# The app container's root filesystem is read-only (Security Hub ECS.5); it
# writes only to these task volumes (bind mounts on the task's ephemeral
# storage): the entrypoint's corpus sync and the libraries' scratch under
# /tmp, and the CLIs' stage cache, outputs and log files under /app by their
# config defaults. The image declares each as a VOLUME, so the task volume
# starts with the image's content, owner and mode (/tmp world-writable, the
# /app ones owned by the app user); otherwise Fargate creates it root-owned.
WRITABLE_VOLUMES = {
    "tmp": "/tmp",  # nosec B108 - a task volume, the container's own /tmp
    "app-cache": "/app/cache",
    "app-outputs": "/app/outputs",
    "app-logs": "/app/logs",
}
# The trace collector's own writable paths on its read-only root: its /tmp
# (the Go runtime's temporary directory), nothing else.
COLLECTOR_VOLUMES = {
    "collector-tmp": "/tmp",  # nosec B108 - a task volume, the sidecar's /tmp
}


class _TaskImports(NamedTuple):
    repository: ecr.IRepository
    log_group: logs.ILogGroup
    observability_secret: secretsmanager.ISecret | None


class ComputeStack(Stack):
    def __init__(
        self,
        scope: Construct,
        construct_id: str,
        config: DeploymentConfig,
        networking: NetworkingStack,
        storage: StorageStack,
        kms_key=None,
        guardrail: GuardrailAttachment | None = None,
        **kwargs,
    ) -> None:
        super().__init__(scope, construct_id, **kwargs)
        self.config = config
        self.storage = storage
        self.kms_key = kms_key
        self.guardrail = guardrail
        if guardrail is not None and guardrail.source is not None:
            # The task definitions read the guardrail's SSM parameters at
            # deploy time; CloudFormation sees no reference to order by.
            self.add_stack_dependency(
                guardrail.source, "the task definitions read its SSM parameters"
            )
        # Fixed names: a task definition in another stack refers to the
        # repository and the log group by name (build_task_definition).
        self.repository_name = f"{config.prefix}-app"
        self.log_group_name = f"/{config.prefix}/tasks"

        # Immutable tags (a pushed image can't silently replace an existing tag)
        # preserve provenance/rollback and block a supply-chain tag-swap of the
        # running artifact. This is only compatible with a pinned version tag —
        # the mutable "latest" default (dev iteration) must stay MUTABLE so it
        # can be re-pushed. So mutability tracks whether a real tag was pinned.
        pinned_image = config.image_tag != "latest"
        if not pinned_image and not config.is_dev:
            # Not immutable outside dev instead: `latest` could then be pushed
            # only once, and the next push would fail. The tag decides.
            Annotations.of(self).add_warning(
                "image_tag is 'latest' outside dev: the repository's tags stay "
                "mutable, so a push can replace the image the tasks run "
                "without a deploy, and a rollback has no fixed image to go "
                "back to. Push a unique tag and deploy it with "
                "-c image_tag=<tag> (any other tag makes the tags immutable)."
            )
        # Fixed physical names (repo, log group) must go with the stack when
        # removal_destroy is set, or the next deploy collides with the
        # retained copy. Outside dev they are kept (image provenance, logs).
        removal_policy = (
            RemovalPolicy.DESTROY if config.removal_destroy else RemovalPolicy.RETAIN
        )
        self.repository = ecr.Repository(
            self,
            "Repo",
            repository_name=self.repository_name,
            image_scan_on_push=True,
            # With use_cmk, image layers are encrypted with the shared CMK. ECR
            # adds its own KMS grant on the key, so pulls need no task-side KMS
            # permission. ECR cannot change a repository's encryption in place,
            # so without a CMK the property stays unset (default AES-256) to
            # keep existing repositories from being replaced.
            encryption=(ecr.RepositoryEncryption.KMS if self.kms_key else None),
            encryption_key=self.kms_key,
            image_tag_mutability=(
                ecr.TagMutability.IMMUTABLE
                if pinned_image
                else ecr.TagMutability.MUTABLE
            ),
            # Keep the 10 newest images, but never expire the one the task
            # definition runs: an image matched by a higher-priority rule is
            # exempt from lower-priority rules, and the deployed tag holds a
            # single image.
            lifecycle_rules=[
                ecr.LifecycleRule(
                    rule_priority=1,
                    description="Keep the deployed image_tag",
                    tag_status=ecr.TagStatus.TAGGED,
                    tag_pattern_list=[config.image_tag],
                    max_image_count=1,
                ),
                ecr.LifecycleRule(rule_priority=2, max_image_count=10),
            ],
            removal_policy=removal_policy,
            # A non-empty repository cannot be deleted.
            empty_on_delete=config.removal_destroy,
        )

        # Container Insights is the only source of per-task CPU and memory
        # use (what fargate_cpu/fargate_memory are sized and an OOM kill is
        # diagnosed from); the IngestionTaskMemory alarm and the dashboard
        # read it (observability stack). Billed as
        # custom metrics plus performance log events (README "Cost
        # drivers"), small for a cluster that runs only short-lived tasks, and
        # cdk-nag AwsSolutions-ECS4 requires it, so it is not a context key.
        self.cluster = ecs.Cluster(
            self,
            "Cluster",
            cluster_name=f"{config.prefix}-cluster",
            vpc=networking.vpc,
            container_insights_v2=ecs.ContainerInsights.ENABLED,
            # FARGATE and FARGATE_SPOT on the cluster, which a RunTask
            # capacity provider strategy needs (ingestion_fargate_spot).
            enable_fargate_capacity_providers=config.ingestion_fargate_spot or None,
        )
        # The group Container Insights writes the performance log events to,
        # created here so it gets the CMK, the retention and the removal policy
        # (Container Insights would create it unencrypted, kept forever and
        # left behind by cdk destroy). The cluster waits for it, so no event
        # reaches the cluster's group before the stack owns it.
        performance_logs = logs.LogGroup(
            self,
            "ContainerInsightsLogs",
            log_group_name=(
                f"/aws/ecs/containerinsights/{config.prefix}-cluster/performance"
            ),
            encryption_key=self.kms_key,
            removal_policy=removal_policy,
        )
        set_retention(performance_logs, config.log_retention_days)
        self.cluster.node.add_dependency(performance_logs)

        self.log_group = logs.LogGroup(
            self,
            "TaskLogs",
            log_group_name=self.log_group_name,
            encryption_key=self.kms_key,
            removal_policy=removal_policy,
        )
        set_retention(self.log_group, config.log_retention_days)

        self._collector_repository: ecr.IRepository | None = None
        # Per scope: the imports a task definition in another stack uses.
        self._imports: dict[str, _TaskImports] = {}
        self.observability_secret: secretsmanager.ISecret | None = (
            secretsmanager.Secret.from_secret_complete_arn(
                self, "ObservabilitySecret", config.observability_secret_arn
            )
            if config.observability_secret_arn
            else None
        )
        self.corpus_bucket: s3.IBucket | None = (
            s3.Bucket.from_bucket_name(self, "CorpusBucket", config.corpus_bucket_name)
            if config.corpus_bucket_name
            else None
        )
        if self.guardrail is not None and not self.guardrail.version:
            Annotations.of(self).add_warning(
                "guardrail_identifier is set without guardrail_version: the "
                "tasks apply the guardrail's DRAFT, which changes with every "
                "edit. Pin a published version with "
                "-c guardrail_version=<GuardrailVersion output>."
            )
        # The ingestion task's role; its task definition is the
        # orchestration stack's (build_task_definition).
        self.task_role = self._build_task_role(storage)
        self.query_role = self._build_query_role(storage)
        # Queries keep nothing on disk: the default 20 GiB is plenty. They
        # only read the graph, so they go to the cluster's reader endpoint:
        # it spreads them over the read replicas (neptune_instances > 1) and
        # leaves the writer to ingestion; a single-instance cluster routes it
        # to the writer.
        self.query_task_definition = self.build_task_definition(
            self,
            "QueryTask",
            self.query_role,
            neptune_reader=True,
            malloc_arena_max=QUERY_MALLOC_ARENA_MAX,
        )
        CfnOutput(
            self,
            "QueryTaskDefinitionArn",
            value=self.query_task_definition.task_definition_arn,
            description="Read-only task definition for run-rag / run-eval",
        )
        CfnOutput(
            self,
            "QueryTaskRoleArn",
            value=self.query_role.role_arn,
            description="Read-only query role (no store writes, no DynamoDB)",
        )

        # Let the task roles use the shared CMK for the resources encrypted
        # with it (S3 cache, DynamoDB), so reads/writes can decrypt.
        if self.kms_key is not None:
            self.kms_key.grant_encrypt_decrypt(self.task_role)
            self.kms_key.grant_encrypt_decrypt(self.query_role)

    # ------------------------------------------------------------ IAM role
    def _build_task_role(self, storage: StorageStack) -> iam.Role:
        role = iam.Role(
            self,
            "TaskRole",
            assumed_by=iam.ServicePrincipal("ecs-tasks.amazonaws.com"),
            description="unified-kg-rag-on-aws Fargate task role (least privilege)",
        )
        self._grant_model_access(role)
        # Neptune data-plane IAM auth. `connect` alone authorizes opening the
        # WebSocket but NOT running Gremlin traversals — reads/writes need the
        # explicit data-access actions, else queries return HTTP 403. Scoped to
        # this cluster's resource id.
        role.add_to_policy(
            iam.PolicyStatement(
                actions=[
                    "neptune-db:connect",
                    "neptune-db:ReadDataViaQuery",
                    "neptune-db:WriteDataViaQuery",
                    "neptune-db:DeleteDataViaQuery",
                ],
                resources=[self._neptune_data_arn(storage)],
            )
        )
        # OpenSearch HTTP(S) operations on the domain.
        domain_arn = storage.opensearch_domain.domain_arn
        role.add_to_policy(
            iam.PolicyStatement(
                actions=["es:ESHttp*"],
                resources=[f"{domain_arn}/*"],
            )
        )
        # Ingestion works on its own indices and aliases only (index, mapping,
        # alias, _bulk, _refresh, _search requests); it never changes the
        # cluster's settings or a plugin's configuration (security, ISM,
        # ...), so those writes are denied, by the legacy _opendistro path
        # too. Nor does it write snapshot repositories, index or component
        # templates (by the legacy _template path too), ingest or search
        # pipelines or stored scripts: a template or a default pipeline would
        # rewrite every index, document or search the app makes, so these are
        # denied too.
        role.add_to_policy(
            iam.PolicyStatement(
                effect=iam.Effect.DENY,
                actions=[
                    "es:ESHttpPost",
                    "es:ESHttpPut",
                    "es:ESHttpDelete",
                    "es:ESHttpPatch",
                ],
                resources=[
                    f"{domain_arn}/_cluster/*",
                    f"{domain_arn}/_plugins/*",
                    f"{domain_arn}/_opendistro/*",
                    f"{domain_arn}/_snapshot/*",
                    f"{domain_arn}/_index_template/*",
                    f"{domain_arn}/_component_template/*",
                    f"{domain_arn}/_template/*",
                    f"{domain_arn}/_ingest/*",
                    f"{domain_arn}/_search/pipeline/*",
                    f"{domain_arn}/_scripts/*",
                ],
            )
        )
        # DynamoDB doc-status registry + S3 cache (scoped to our resources).
        # The app only reads and writes cache objects (stage checkpoints and
        # their LLM responses); expiry is the bucket lifecycle's job, so the role
        # gets no s3:DeleteObject*.
        storage.doc_status_table_for(self).grant_read_write_data(role)
        storage.cache_bucket.grant_read(role)
        storage.cache_bucket.grant_put(role)
        if self.corpus_bucket is not None:
            # A corpus kept outside the cache bucket is only read (entrypoint
            # S3 sync, docker/s3_sync.py); the S3 endpoint policy allows it too.
            self.corpus_bucket.grant_read(role)
        self._grant_tracing(role)
        return role

    def _build_query_role(self, storage: StorageStack) -> iam.Role:
        """The read-only role of ``run-rag`` / ``run-eval``.

        A query reads the graph (Gremlin reads), searches the vector indices
        (``HEAD`` index exists, ``GET`` mappings and ``_settings``, the live
        limits searches are sized by, ``POST <index>/_search``) and
        calls Bedrock; it never touches the doc-status table. OpenSearch
        authorizes by HTTP method and URL path, so ``POST`` is granted only on
        ``<index>/_search``: ``_bulk``, ``_doc``, ``_delete_by_query`` and
        index creation stay denied. ``run-eval`` reads its dataset from and writes
        its results to the cache bucket's ``eval/`` prefix (and may read an
        evaluation dataset kept in ``corpus_bucket_name``).
        """
        role = iam.Role(
            self,
            "QueryTaskRole",
            assumed_by=iam.ServicePrincipal("ecs-tasks.amazonaws.com"),
            description="unified-kg-rag-on-aws query task role (read-only stores)",
        )
        self._grant_model_access(role)
        role.add_to_policy(
            iam.PolicyStatement(
                actions=["neptune-db:connect", "neptune-db:ReadDataViaQuery"],
                resources=[self._neptune_data_arn(storage)],
            )
        )
        domain_arn = storage.opensearch_domain.domain_arn
        role.add_to_policy(
            iam.PolicyStatement(
                actions=["es:ESHttpGet", "es:ESHttpHead"],
                resources=[domain_arn, f"{domain_arn}/*"],
            )
        )
        role.add_to_policy(
            iam.PolicyStatement(
                actions=["es:ESHttpPost"],
                resources=[f"{domain_arn}/*/_search"],
            )
        )
        # An IAM `*` also matches `/`, so the grant above covers every path
        # ending in `/_search`, including the document APIs given a document
        # id of `_search` (`POST <index>/_doc/_search` creates a document,
        # `_update/_search` and `_create/_search` too). The query only ever
        # posts `<index>/_search`: deny any deeper `_search` path and the
        # document and bulk APIs outright, whatever the id or its encoding.
        role.add_to_policy(
            iam.PolicyStatement(
                effect=iam.Effect.DENY,
                actions=[
                    "es:ESHttpPost",
                    "es:ESHttpPut",
                    "es:ESHttpDelete",
                    "es:ESHttpPatch",
                ],
                resources=[
                    f"{domain_arn}/*/*/_search",
                    f"{domain_arn}/*/_doc/*",
                    f"{domain_arn}/*/_create/*",
                    f"{domain_arn}/*/_update/*",
                    f"{domain_arn}/_bulk*",
                    f"{domain_arn}/*/_bulk*",
                ],
            )
        )
        # Objects under eval/ only, and listing only within it. S3 answers a
        # HeadObject on a missing key with 404 only to a caller allowed to
        # list the bucket, and a HeadObject request carries no s3:prefix for
        # the condition below to match, so a missing key may report 403.
        bucket = storage.cache_bucket
        role.add_to_policy(
            iam.PolicyStatement(
                actions=["s3:GetObject"],
                resources=[bucket.arn_for_objects(f"{EVAL_PREFIX}*")],
            )
        )
        role.add_to_policy(
            iam.PolicyStatement(
                actions=["s3:ListBucket"],
                resources=[bucket.bucket_arn],
                conditions={"StringLike": {"s3:prefix": [f"{EVAL_PREFIX}*"]}},
            )
        )
        bucket.grant_put(role, f"{EVAL_PREFIX}*")
        if self.corpus_bucket is not None:
            self.corpus_bucket.grant_read(role)
        self._grant_tracing(role)
        return role

    def _neptune_data_arn(self, storage: StorageStack) -> str:
        """Data-plane paths under this one Neptune cluster."""
        return (
            f"arn:{self.partition}:neptune-db:{self.region}:{self.account}:"
            f"{storage.neptune_cluster.cluster_resource_identifier}/*"
        )

    def _grant_tracing(self, role: iam.Role) -> None:
        if self.config.enable_cloudwatch_tracing:
            # The collector sidecar signs span uploads to the CloudWatch OTLP
            # traces endpoint with this role. That endpoint authorizes
            # xray:PutTraceSegments only (a role with just xray:PutSpans gets
            # a 403 naming PutTraceSegments), so that is the one action
            # granted. It has no resource-level scoping.
            role.add_to_policy(
                iam.PolicyStatement(
                    actions=["xray:PutTraceSegments"],
                    resources=["*"],
                )
            )

    def _grant_model_access(self, role: iam.Role) -> None:
        # Bedrock model invocation (LLM/embedding/rerank). Cross-region and
        # global inference profiles fan a single InvokeModel out to foundation
        # models in *several* regions, so the foundation-model resource must span
        # regions (`:*:`) for the call to authorize; a global profile's
        # foundation-model ARN has no region, which `*` matches. Inference
        # profiles have two resource types, both account-scoped: system-defined
        # profiles (`:<region>:<account>:inference-profile/global.*`, `us.*`)
        # and application profiles (`:<account>:application-inference-profile/*`,
        # a model id the app invokes as given), so allow both. Explicit ARNs
        # replace the foundation-model grant. When they name no inference
        # profile, the profile grants are kept: models that are offered only
        # through a profile (resolved at runtime) would otherwise be denied,
        # and a profile call still needs the foundation-model ARNs listed, so
        # this grants no model beyond them. Listing any inference-profile ARN
        # scopes profiles to exactly the ARNs given. CountTokens (exact token
        # counts for models that accept it) authorizes against the
        # foundation-model resource only (Service Authorization Reference), so
        # the same foundation-model ARNs cover it; without it the counter
        # gets AccessDenied and silently falls back to estimates.
        partition = self.partition
        profile_resources = [
            f"arn:{partition}:bedrock:*:{self.account}:inference-profile/*",
            f"arn:{partition}:bedrock:*:{self.account}:application-inference-profile/*",
        ]
        explicit = self.config.bedrock_model_arns
        if not explicit:
            bedrock_resources = [
                f"arn:{partition}:bedrock:*::foundation-model/*",
                *profile_resources,
            ]
        elif any("inference-profile/" in arn for arn in explicit):
            bedrock_resources = list(explicit)
        else:
            bedrock_resources = [*explicit, *profile_resources]
        role.add_to_policy(
            iam.PolicyStatement(
                actions=[
                    "bedrock:InvokeModel",
                    "bedrock:InvokeModelWithResponseStream",
                    "bedrock:CountTokens",
                ],
                resources=bedrock_resources,
            )
        )
        # The hybrid scorer's reranking step calls the Bedrock Rerank API
        # (cohere.rerank / amazon.rerank) — a distinct action from InvokeModel.
        # Real-AWS verification showed Rerank is denied when scoped to the
        # foundation-model/inference-profile ARNs above (it authorizes against a
        # different resource shape), so it needs its own statement; "*" is
        # acceptable for this read-only action. Without it, reranking silently
        # degrades to RRF-only (AccessDeniedException, caught by the scorer).
        role.add_to_policy(
            iam.PolicyStatement(
                actions=["bedrock:Rerank"],
                resources=["*"],
            )
        )
        # The model resolver lists inference profiles and, without the global
        # one, the models the region serves itself, to pick the id a model is
        # invoked by; account-level reads (no resource scoping available).
        role.add_to_policy(
            iam.PolicyStatement(
                actions=[
                    "bedrock:ListInferenceProfiles",
                    "bedrock:ListFoundationModels",
                ],
                resources=["*"],
            )
        )
        # The app screens each query and answer with ApplyGuardrail. Granted on
        # the one guardrail the task
        # is given, in the Bedrock runtime region where it lives; no guardrail,
        # no grant.
        guardrail_arn = self._guardrail_arn()
        if guardrail_arn is not None:
            role.add_to_policy(
                iam.PolicyStatement(
                    actions=["bedrock:ApplyGuardrail"], resources=[guardrail_arn]
                )
            )

    def _guardrail_arn(self) -> str | None:
        """ARN of the guardrail the task uses."""
        if self.guardrail is None:
            return None
        identifier = self.guardrail.identifier
        if identifier.startswith("arn:"):
            return identifier
        region = self.config.bedrock_region or self.region
        return f"arn:{self.partition}:bedrock:{region}:{self.account}:guardrail/{identifier}"

    # ----------------------------------------------------- task definition
    def _task_imports(self, scope: Stack) -> _TaskImports:
        """The repository, log group and secret a task definition in ``scope``
        uses: this stack's own, or, in another stack, imported by name.

        By name rather than through new exports of this stack: a stack
        deployed before this one has them (upgrading a deployed stack deploys
        the orchestration stack alone first, CHANGELOG *Upgrading*), and
        CloudFormation can neither change nor remove an export another stack
        imports.
        """
        if scope is self:
            return _TaskImports(
                self.repository, self.log_group, self.observability_secret
            )
        key = scope.node.path
        if key not in self._imports:
            secret_arn = self.config.observability_secret_arn
            self._imports[key] = _TaskImports(
                ecr.Repository.from_repository_name(
                    scope, "AppRepo", self.repository_name
                ),
                logs.LogGroup.from_log_group_name(
                    scope, "TaskLogs", self.log_group_name
                ),
                (
                    secretsmanager.Secret.from_secret_complete_arn(
                        scope, "ObservabilitySecret", secret_arn
                    )
                    if secret_arn
                    else None
                ),
            )
        return self._imports[key]

    def build_task_definition(
        self,
        scope: Stack,
        construct_id: str,
        role: iam.Role,
        ephemeral_storage_gib: int | None = None,
        neptune_reader: bool = False,
        blocking_logs: bool = False,
        malloc_arena_max: int | None = None,
    ) -> ecs.FargateTaskDefinition:
        """A data-plane task definition in ``scope`` (this stack or another
        one of the same app and environment), running ``role``; with
        ``neptune_reader``, against the Neptune reader endpoint; with
        ``blocking_logs``, its app's log lines (the EMF records the alarms
        read among them) are never dropped (:func:`log_driver`); with
        ``malloc_arena_max``, its process uses that many glibc malloc arenas
        (:data:`QUERY_MALLOC_ARENA_MAX`)."""
        storage = self.storage
        neptune = storage.neptune_cluster
        neptune_endpoint = (
            neptune.cluster_read_endpoint
            if neptune_reader
            else neptune.cluster_endpoint
        )
        imports = self._task_imports(scope)
        # CPU/memory are config-driven: the in-task ProcessPool extractors scale
        # with vCPU count, so a larger corpus benefits from more CPU.
        task_def = ecs.FargateTaskDefinition(
            scope,
            construct_id,
            cpu=self.config.fargate_cpu,
            memory_limit_mib=self.config.fargate_memory,
            task_role=role,
            ephemeral_storage_gib=ephemeral_storage_gib,
            # ARM64 (Graviton) runs an image built for linux/arm64; the
            # collector sidecar's pinned digest is a multi-arch index. Unset,
            # Fargate runs x86_64.
            runtime_platform=(
                ecs.RuntimePlatform(
                    cpu_architecture=ecs.CpuArchitecture.ARM64,
                    operating_system_family=ecs.OperatingSystemFamily.LINUX,
                )
                if self.config.fargate_cpu_architecture == "arm64"
                else None
            ),
        )
        environment = {
            "AWS_REGION": scope.region,
            "UKR__AWS__BEDROCK__REGION_NAME": self.config.bedrock_region
            or scope.region,
            "UKR__AWS__NEPTUNE__ENDPOINT": neptune_endpoint.hostname,
            # Bare hostname — the OpenSearch adapter prepends the scheme itself
            # via use_ssl; passing https:// here yields https://[https://…].
            "UKR__AWS__OPENSEARCH__ENDPOINT": storage.opensearch_domain.domain_endpoint,
            "UKR__AWS__S3__BUCKET_NAME": storage.cache_bucket.bucket_name,
            # One replica per index on a multi-node domain, so losing a node or
            # an AZ keeps every shard available; a single node has nowhere to
            # place one (the index would stay yellow).
            "UKR__INDEXING__OPENSEARCH__INDEX_SETTINGS__NUMBER_OF_REPLICAS": str(
                min(self.config.opensearch_count - 1, 1)
            ),
            # Overrides language_analyzers.ko: the domain has no nori (Korean
            # morphological analyzer) unless its optional analysis-nori
            # package is associated (opensearch_nori_package, which the
            # storage stack completes before this stack updates), and a
            # mapping naming it fails to create.
            "UKR__INDEXING__OPENSEARCH__LANGUAGE_ANALYZERS__KO": self.config.opensearch_korean_analyzer,
            # Maps to aws.dynamodb.table_name. The table is IaC-managed (KMS,
            # PITR, alarms) and the task role has no dynamodb:CreateTable, so
            # disable app-side auto-creation. With the registry on, a
            # missing table (or any other registry error) fails the
            # document_loading stage with DocStatusRegistryError naming the
            # table and the ResourceNotFoundException, rather than an
            # AccessDenied on CreateTable or a silent full rebuild.
            # providers.doc_status.enabled stays a config.yaml decision.
            "UKR__AWS__DYNAMODB__TABLE_NAME": self.config.doc_status_table,
            "UKR__AWS__DYNAMODB__CREATE_TABLE_IF_MISSING": "false",
            # The Environment dimension of the EMF metrics (--metrics-sink
            # cloudwatch): this deployment's alarms watch only its own runs.
            "UKR_METRICS_ENVIRONMENT": self.config.env_name,
            # The root filesystem is read-only, the home directory with it: a
            # library's user cache (~/.cache) goes to the /tmp task volume.
            "XDG_CACHE_HOME": "/tmp/.cache",  # nosec B108 - the /tmp task volume
            # "structured" => JSON-structured logs (CloudWatch-friendly); the
            # config model only accepts "structured" | "plain".
            "UKR__LOGGING__LOG_FORMAT": "structured",
        }
        if malloc_arena_max is not None:
            environment["MALLOC_ARENA_MAX"] = str(malloc_arena_max)
        if self.config.methodologies:
            # On both tasks: ingestion builds the profile on every state
            # machine run, and a query of a namespace without a build record
            # takes it to hold what this profile builds.
            environment["UKR__INDEXING__METHODOLOGIES"] = json.dumps(
                list(self.config.methodologies)
            )
        guardrail = self.guardrail
        if guardrail is not None:
            environment["UKR__AWS__BEDROCK__GUARDRAIL__IDENTIFIER"] = (
                guardrail.identifier
            )
            if guardrail.version:
                environment["UKR__AWS__BEDROCK__GUARDRAIL__VERSION"] = guardrail.version
        if guardrail is not None and self.config.guardrail_contextual_grounding:
            # The guardrail's grounding policy only scores an answer checked
            # with the retrieved context, which the app then sends.
            environment[
                "UKR__AWS__BEDROCK__GUARDRAIL__CONTEXTUAL_GROUNDING__ENABLED"
            ] = "true"
        if self.config.enable_cloudwatch_tracing:
            # Tracing on, backend otlp, pointed at the sidecar. Prompt and
            # completion capture stays at the config default (off).
            environment.update(
                {
                    "UKR__OBSERVABILITY__ENABLED": "true",
                    "UKR__OBSERVABILITY__BACKEND": "otlp",
                    "OTEL_EXPORTER_OTLP_ENDPOINT": f"http://{COLLECTOR_OTLP_HTTP}",
                    "OTEL_RESOURCE_ATTRIBUTES": (
                        f"deployment.environment={self.config.env_name}"
                    ),
                }
            )
        secrets: dict[str, ecs.Secret] | None = None
        if imports.observability_secret is not None:
            keys = self.config.observability_secret_keys
            if clash := sorted(set(keys) & set(environment)):
                raise ValueError(
                    "observability_secret_keys names variables the stack sets "
                    f"itself: {', '.join(clash)}"
                )
            # Each key is a JSON key of the secret; ECS fails the task start
            # when one is missing. The grant (GetSecretValue on this secret)
            # goes to the execution role.
            secrets = {
                key: ecs.Secret.from_secrets_manager(imports.observability_secret, key)
                for key in keys
            }
        app = task_def.add_container(
            "app",
            image=ecs.ContainerImage.from_ecr_repository(
                imports.repository, self.config.image_tag
            ),
            logging=log_driver(imports.log_group, "app", blocking=blocking_logs),
            environment=environment,
            secrets=secrets,
            # On SIGTERM (StopTask, a Step Functions timeout) run-ingestion
            # uploads its checkpoint and unwinds the in-flight model calls;
            # give it the Fargate maximum before the task is killed. The
            # QueryTask's run-rag / run-eval rely on it too: their 100 s stop
            # grace (cli.conventions._STOP_GRACE_SECONDS) must end inside it.
            stop_timeout=Duration.seconds(120),
            # An init process as PID 1 forwards the stop signal to the CLI
            # and reaps the processes it leaves (pool workers, the
            # entrypoint's S3 sync); the CLI as PID 1 got no signal it
            # had no handler for and reaped nothing.
            linux_parameters=self._linux_parameters(
                task_def, "AppLinuxParameters", init_process_enabled=True
            ),
            readonly_root_filesystem=True,
            # A policy change publishes a new guardrail version under the same
            # SSM parameter: the digest changes the task definition, so its
            # deploy reads the new one.
            docker_labels=(
                {"guardrail-policy": guardrail.revision}
                if guardrail is not None and guardrail.revision
                else None
            ),
        )
        for name, path in WRITABLE_VOLUMES.items():
            task_def.add_volume(name=name)
            app.add_mount_points(
                ecs.MountPoint(source_volume=name, container_path=path, read_only=False)
            )
        if self.config.enable_cloudwatch_tracing:
            collector = self._add_trace_collector(scope, task_def, imports.log_group)
            # Started first so the app's first spans find it; START, not
            # HEALTHY, so a collector that never turns healthy cannot hold the
            # app back. On stop, ECS stops the app first, then the collector,
            # which flushes what the app sent on exit.
            app.add_container_dependencies(
                ecs.ContainerDependency(
                    container=collector,
                    condition=ecs.ContainerDependencyCondition.START,
                )
            )
        return task_def

    @staticmethod
    def _linux_parameters(
        scope: Construct, construct_id: str, init_process_enabled: bool = False
    ) -> ecs.LinuxParameters:
        """Every Linux capability dropped, as docker/compose.local.yaml's
        ``cap_drop: [ALL]``: the containers run as a non-root user, bind no
        port below 1024 and change no ownership or network setting."""
        parameters = ecs.LinuxParameters(
            scope, construct_id, init_process_enabled=init_process_enabled or None
        )
        parameters.drop_capabilities(ecs.Capability.ALL)
        return parameters

    # ------------------------------------------------ trace collector sidecar
    def _collector_image_repository(self) -> ecr.IRepository:
        """The pull-through-cache repository of the collector image (once)."""
        if self._collector_repository is not None:
            return self._collector_repository
        # Pulled through an ECR pull-through cache of ECR Public: the private
        # (no-NAT) data plane has no route to public.ecr.aws, but it reaches
        # this account's ECR through the VPC endpoints, and ECR fetches the
        # image upstream itself. The cached repository is created on the first
        # pull and is not removed with the stack. That first pull may itself
        # need an internet route when ECR is reached through an interface
        # endpoint, and ECS fails a task whose image (essential or not) it
        # cannot pull, so the README has the operator warm the cache from a
        # workstation after deploy: CollectorImageUri is the image to pull.
        prefix = self.config.collector_cache_prefix
        ecr.CfnPullThroughCacheRule(
            self,
            "CollectorImageCache",
            ecr_repository_prefix=prefix,
            upstream_registry="ecr-public",
            upstream_registry_url="public.ecr.aws",
        )
        repository = ecr.Repository.from_repository_name(
            self, "CollectorRepo", f"{prefix}/{COLLECTOR_REPOSITORY}"
        )
        CfnOutput(
            self,
            "CollectorImageUri",
            value=repository.repository_uri_for_digest(COLLECTOR_DIGEST),
            description="Pull once after deploy to fill the collector image cache",
        )
        self._collector_repository = repository
        return repository

    def _add_trace_collector(
        self,
        scope: Stack,
        task_def: ecs.FargateTaskDefinition,
        log_group: logs.ILogGroup,
    ) -> ecs.ContainerDefinition:
        """The ADOT collector: OTLP/HTTP on localhost in, CloudWatch out."""
        repository = self._collector_image_repository()
        if scope is not self:
            repository = ecr.Repository.from_repository_name(
                scope, "CollectorRepo", repository.repository_name
            )
        # The first pull through the cache creates the repository and imports
        # the image, on this one repository only.
        task_def.add_to_execution_role_policy(
            iam.PolicyStatement(
                actions=["ecr:CreateRepository", "ecr:BatchImportUpstreamImage"],
                resources=[repository.repository_arn],
            )
        )
        task_def.node.add_dependency(self.node.find_child("CollectorImageCache"))

        region, suffix = scope.region, scope.url_suffix
        collector_config = {
            "extensions": {
                "health_check": {"endpoint": "127.0.0.1:13133"},
                "sigv4auth/traces": {"region": region, "service": "xray"},
            },
            "receivers": {
                "otlp": {"protocols": {"http": {"endpoint": COLLECTOR_OTLP_HTTP}}}
            },
            "processors": {
                # Hard container limit 512 MiB: refuse data before an OOM kill.
                "memory_limiter": {
                    "check_interval": "1s",
                    "limit_mib": 400,
                    "spike_limit_mib": 100,
                },
                # The endpoint takes at most 10,000 spans / 5 MB per request.
                "batch": {
                    "send_batch_size": 512,
                    "send_batch_max_size": 1000,
                    "timeout": "5s",
                },
            },
            "exporters": {
                "otlp_http/traces": {
                    "traces_endpoint": f"https://xray.{region}.{suffix}/v1/traces",
                    "compression": "gzip",
                    "auth": {"authenticator": "sigv4auth/traces"},
                    # Bounded so a shutdown flush against an unreachable
                    # endpoint ends inside ECS's 30 s stop timeout: the
                    # collector then exits 0 instead of being killed. No
                    # queue and no retry: the batch processor exports
                    # synchronously, so at shutdown only the in-flight export
                    # and its final batch remain (2 x 10 s), where a queue
                    # would drain every queued batch, each up to timeout plus
                    # retries. A failed batch is dropped; the app keeps
                    # running either way.
                    "timeout": "10s",
                    "sending_queue": {"enabled": False},
                    "retry_on_failure": {"enabled": False},
                }
            },
            "service": {
                "extensions": ["health_check", "sigv4auth/traces"],
                "pipelines": {
                    "traces": {
                        "receivers": ["otlp"],
                        "processors": ["memory_limiter", "batch"],
                        "exporters": ["otlp_http/traces"],
                    }
                },
                # No internal metrics endpoint (:8888) in the task.
                "telemetry": {"metrics": {"level": "none"}},
            },
        }
        collector = task_def.add_container(
            "otel-collector",
            image=ecs.ContainerImage.from_ecr_repository(repository, COLLECTOR_DIGEST),
            # Losing the collector loses traces, never the run.
            essential=False,
            cpu=256,
            memory_limit_mib=512,
            # ADOT reads its YAML (JSON is YAML) from this variable.
            environment={"AOT_CONFIG_CONTENT": json.dumps(collector_config)},
            # Losing a collector line loses no run: never blocks on it.
            logging=log_driver(log_group, "otel-collector", blocking=False),
            health_check=ecs.HealthCheck(
                command=["CMD", "/healthcheck"],
                interval=Duration.seconds(30),
                timeout=Duration.seconds(5),
                retries=3,
                start_period=Duration.seconds(10),
            ),
            # Security Hub ECS.5, as the app: writes go to task volumes only.
            readonly_root_filesystem=True,
            linux_parameters=self._linux_parameters(
                task_def, "CollectorLinuxParameters"
            ),
        )
        for name, path in COLLECTOR_VOLUMES.items():
            task_def.add_volume(name=name)
            collector.add_mount_points(
                ecs.MountPoint(source_volume=name, container_path=path, read_only=False)
            )
        return collector
