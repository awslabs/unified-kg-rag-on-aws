# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Storage: Neptune cluster, OpenSearch domain, DynamoDB doc-status table, S3 cache.

- Neptune: IAM-auth Gremlin cluster in the app subnets (maps to NeptuneConfig).
- OpenSearch: VPC domain with node-to-node + at-rest encryption + HTTPS
  (maps to OpenSearchConfig). Access is IAM-signed through the domain
  access policy; fine-grained access control is not enabled.
- DynamoDB: the incremental doc-status registry (maps to DynamoDBConfig).
- S3: pipeline cache bucket — reused if config.cache_bucket_name is set, else
  created with SSE-S3, or the shared CMK when config.use_cmk (maps to the
  pipeline S3 cache sync).
"""

from __future__ import annotations

from aws_cdk import Annotations, CfnOutput, Duration, RemovalPolicy, Stack, Token
from aws_cdk import aws_dynamodb as dynamodb
from aws_cdk import aws_ec2 as ec2
from aws_cdk import aws_iam as iam
from aws_cdk import aws_kms as kms
from aws_cdk import aws_logs as logs
from aws_cdk import aws_neptune as neptune_cfn
from aws_cdk import aws_neptune_alpha as neptune
from aws_cdk import aws_opensearchservice as opensearch
from aws_cdk import aws_s3 as s3
from constructs import Construct

from iac.config import DeploymentConfig
from iac.stacks.log_retention import set_retention
from iac.stacks.networking_stack import NetworkingStack
from iac.stacks.storage_custom_resources import NoriPackage

# The dedicated master nodes of a multi-node OpenSearch domain
# (opensearch_count > 1); the observability stack's alarms count them.
OPENSEARCH_MASTER_NODES = 3

# Cache-bucket prefixes the app writes and that are safe to expire: the stage
# checkpoints of `run-ingestion --s3-sync` (PipelineConfig.s3_prefix /
# --s3-prefix, default "pipeline-runs"). Anything else in the bucket, such as
# an uploaded corpus, is never expired.
CACHE_EXPIRY_PREFIXES = ("pipeline-runs/",)

# The bucket is versioned so an overwritten or deleted corpus object can be
# restored (a deleted source file removes its documents' artifacts on the next
# incremental run). Noncurrent versions are kept this long, except under the
# checkpoint prefixes, which every stage of a run overwrites: theirs go after
# CHECKPOINT_NONCURRENT_DAYS, so versioning does not multiply checkpoint storage.
NONCURRENT_VERSION_DAYS = 30
CHECKPOINT_NONCURRENT_DAYS = 1

# The domain's engine version: 2.19, the last 2.x line (3.x is reached only
# from it; docs/design.md 8.4). A change upgrades the domain in place
# (enable_version_upgrade), so a domain deployed on 2.13 upgrades on its
# next deploy; with opensearch_nori_package the Nori package of the new
# version is resolved after the upgrade.
OPENSEARCH_VERSION = opensearch.EngineVersion.OPENSEARCH_2_19

# DeploymentConfig.neptune_parameter_group_family -> the construct's family
# (ParameterGroupFamily has no constructor from a name).
_NEPTUNE_FAMILIES = {
    "neptune1": neptune.ParameterGroupFamily.NEPTUNE_1,
    "neptune1.2": neptune.ParameterGroupFamily.NEPTUNE_1_2,
    "neptune1.3": neptune.ParameterGroupFamily.NEPTUNE_1_3,
    "neptune1.4": neptune.ParameterGroupFamily.NEPTUNE_1_4,
}

# The exports of the doc-status table a 0.2.3 stack set holds (CDK's names
# for the table's ARN, which the compute stack imports, and its name, which
# the observability stack imports), by output logical id; the export name is
# "<storage stack name>:<id>". The 0.2.3 table is replaced (another key
# schema, another name), and CloudFormation changes no export another stack
# imports: the upgrade deploy keeps them (legacy_doc_status_table).
LEGACY_DOC_STATUS_EXPORTS = (
    "ExportsOutputFnGetAttDocStatusTable4F466A9BArn66824127",  # pragma: allowlist secret - a CDK export id
    "ExportsOutputRefDocStatusTable4F466A9B2F8E5F2F",  # pragma: allowlist secret - a CDK export id
)


class StorageStack(Stack):
    def __init__(
        self,
        scope: Construct,
        construct_id: str,
        config: DeploymentConfig,
        networking: NetworkingStack,
        kms_key: kms.IKey | None = None,
        **kwargs,
    ) -> None:
        super().__init__(scope, construct_id, **kwargs)
        self.config = config
        self.vpc = networking.vpc
        self.service_sg = networking.service_sg
        self.app_subnets = networking.app_subnets
        self.kms_key = kms_key  # shared CMK when config.use_cmk, else None

        self.removal_policy = (
            RemovalPolicy.DESTROY if config.removal_destroy else RemovalPolicy.RETAIN
        )

        self.cache_bucket = self._resolve_cache_bucket()
        self.doc_status_table = self._build_doc_status_table()
        self.neptune_cluster = self._build_neptune()
        self.opensearch_domain = self._build_opensearch()
        # The Nori package association CloudFormation does not offer, as a
        # custom resource (storage_custom_resources); off by default.
        self.nori_package: NoriPackage | None = None
        if config.opensearch_nori_package:
            self.nori_package = NoriPackage(
                self,
                "NoriPackage",
                domain=self.opensearch_domain,
                engine_version=OPENSEARCH_VERSION.version,
                kms_key=self.kms_key,
                removal_policy=self.removal_policy,
                log_retention_days=config.log_retention_days,
            )
        self._export_outputs()

    # ------------------------------------------------------------ outputs
    def _export_outputs(self) -> None:
        # Both stores are VPC-only: these hosts resolve and accept connections
        # only from inside the VPC (service security group), e.g. the Fargate
        # task, which already receives them as env vars.
        CfnOutput(
            self,
            "NeptuneEndpoint",
            value=self.neptune_cluster.cluster_endpoint.hostname,
            description="Set as UKR__AWS__NEPTUNE__ENDPOINT for the app (VPC-only host)",
        )
        CfnOutput(
            self,
            "OpenSearchEndpoint",
            # Bare host, like the task env var: the adapter builds the URL from
            # aws.opensearch.port/use_ssl, so a scheme here breaks the client.
            value=self.opensearch_domain.domain_endpoint,
            description="Set as UKR__AWS__OPENSEARCH__ENDPOINT for the app (bare VPC-only "
            "host, no https://)",
        )
        CfnOutput(self, "CacheBucketName", value=self.cache_bucket.bucket_name)
        CfnOutput(self, "DocStatusTableName", value=self.doc_status_table.table_name)
        if legacy := self.config.legacy_doc_status_table:
            # The 0.2.3 stacks' imports, at their 0.2.3 values: the deploy
            # that replaces the table changes no export they import, and the
            # stacks that imported them reference the new table by name
            # (doc_status_table_for). Deployed again without the setting,
            # the exports take the new table's values (nothing imports them
            # by then).
            arn_id, name_id = LEGACY_DOC_STATUS_EXPORTS
            for output_id, value in (
                (
                    arn_id,
                    self.format_arn(
                        service="dynamodb", resource="table", resource_name=legacy
                    ),
                ),
                (name_id, legacy),
            ):
                CfnOutput(
                    self,
                    output_id,
                    value=value,
                    export_name=f"{self.stack_name}:{output_id}",
                )

    def doc_status_table_for(self, scope: Construct) -> dynamodb.ITable:
        """The doc-status table as another stack (``scope``) references it:
        the table (a cross-stack export of its ARN or name), or while a
        0.2.3 stack set is upgraded (``legacy_doc_status_table``) the table
        by its configured name, which needs no export."""
        if self.config.legacy_doc_status_table is None:
            return self.doc_status_table
        return dynamodb.Table.from_table_attributes(
            scope,
            "DocStatusTableByName",
            table_name=self.config.doc_status_table,
            encryption_key=self.kms_key,
        )

    # ------------------------------------------------------------- S3 cache
    def _resolve_cache_bucket(self) -> s3.IBucket:
        if self.config.cache_bucket_name:
            # A name-only import: CDK cannot attach encryption, a TLS-only bucket
            # policy, or block-public-access to it, and none of the guarantees the
            # created-bucket branch below enforces are applied. Warn at synth so
            # the operator knows the reused bucket must provide these itself.
            Annotations.of(self).add_warning(
                "Reusing an external cache bucket "
                f"('{self.config.cache_bucket_name}'): CDK cannot enforce "
                "encryption, enforce-SSL, or block-public-access on it. Ensure "
                "the bucket has SSE and a TLS-only bucket policy before use."
            )
            return s3.Bucket.from_bucket_name(
                self, "CacheBucket", self.config.cache_bucket_name
            )
        # Server access logs only where the buckets are retained. S3 delivers
        # them best-effort, minutes to hours after the request, so with
        # removal_destroy a log of the teardown's own requests (the cache
        # bucket being emptied) can land in the log bucket after its
        # auto-delete emptied it, and the stack deletion fails on a non-empty
        # bucket. No ordering of the deletions closes that window.
        access_logs: s3.Bucket | None = None
        if not self.config.removal_destroy:
            access_logs = s3.Bucket(
                self,
                "CacheAccessLogs",
                block_public_access=s3.BlockPublicAccess.BLOCK_ALL,
                encryption=s3.BucketEncryption.S3_MANAGED,
                enforce_ssl=True,
                removal_policy=self.removal_policy,
                lifecycle_rules=[s3.LifecycleRule(expiration=Duration.days(90))],
            )
        return s3.Bucket(
            self,
            "CacheBucket",
            bucket_name=self.config.cache_bucket(self.account, self.region),
            encryption=(
                s3.BucketEncryption.KMS
                if self.kms_key
                else s3.BucketEncryption.S3_MANAGED
            ),
            encryption_key=self.kms_key,
            # With the CMK, an S3 Bucket Key: S3 asks KMS for a bucket-level
            # data key instead of one per object, so the stage cache's many
            # small objects do not each cost a KMS request.
            bucket_key_enabled=True if self.kms_key else None,
            block_public_access=s3.BlockPublicAccess.BLOCK_ALL,
            enforce_ssl=True,
            server_access_logs_bucket=access_logs,
            server_access_logs_prefix="cache-access/" if access_logs else None,
            # Versioned (NONCURRENT_VERSION_DAYS above). Versioning cannot be
            # turned off once on, only suspended.
            versioned=True,
            # Cost/sustainability: expire stale pipeline cache + clean up
            # incomplete multipart uploads. Expiry is scoped to the prefixes the
            # app writes (CACHE_EXPIRY_PREFIXES) and never applies bucket-wide:
            # the corpus may live in this bucket too, and with incremental
            # indexing an expired source file looks deleted, so its graph and
            # vector artifacts would be removed on the next run. Of two
            # overlapping noncurrent-version expirations S3 applies the
            # shorter, so the checkpoint rules win under their prefixes.
            lifecycle_rules=[
                s3.LifecycleRule(
                    id="abort-incomplete-uploads",
                    abort_incomplete_multipart_upload_after=Duration.days(7),
                ),
                s3.LifecycleRule(
                    id="expire-noncurrent-versions",
                    noncurrent_version_expiration=Duration.days(
                        NONCURRENT_VERSION_DAYS
                    ),
                ),
                # A delete marker left once its object's noncurrent versions
                # expired (an expired checkpoint, say) would stay forever.
                s3.LifecycleRule(
                    id="remove-expired-delete-markers",
                    expired_object_delete_marker=True,
                ),
                *(
                    s3.LifecycleRule(
                        id=f"expire-{prefix.rstrip('/')}",
                        prefix=prefix,
                        expiration=Duration.days(30),
                        noncurrent_version_expiration=Duration.days(
                            CHECKPOINT_NONCURRENT_DAYS
                        ),
                    )
                    for prefix in CACHE_EXPIRY_PREFIXES
                ),
            ],
            removal_policy=self.removal_policy,
            auto_delete_objects=self.config.removal_destroy,
        )

    # --------------------------------------------------- DynamoDB registry
    def _build_doc_status_table(self) -> dynamodb.Table:
        return dynamodb.Table(
            self,
            "DocStatusTable",
            table_name=self.config.doc_status_table,
            # Records are read per index namespace (one Query per run), so
            # the namespace is the partition key and the document the sort
            # key (DynamoDBDocStatusStore). The earlier table, keyed by
            # doc_id alone, had another name: a key schema change replaces
            # the table.
            partition_key=dynamodb.Attribute(
                name="namespace", type=dynamodb.AttributeType.STRING
            ),
            sort_key=dynamodb.Attribute(
                name="doc_id", type=dynamodb.AttributeType.STRING
            ),
            # A namespace's write lease item expires by this attribute, so a
            # run that died leaves no lease behind (DynamoDBDocStatusStore).
            time_to_live_attribute="lease_expires_at",
            billing_mode=dynamodb.BillingMode.PAY_PER_REQUEST,
            point_in_time_recovery_specification=(
                dynamodb.PointInTimeRecoverySpecification(
                    point_in_time_recovery_enabled=True
                )
            ),
            encryption=(
                dynamodb.TableEncryption.CUSTOMER_MANAGED
                if self.kms_key
                else dynamodb.TableEncryption.AWS_MANAGED
            ),
            encryption_key=self.kms_key,
            # Parity with Neptune: protect the critical incremental-indexing
            # lineage state from a direct DeleteTable API/console call in
            # non-dev. (removal_policy=RETAIN only stops CloudFormation deletes.)
            deletion_protection=self.config.deletion_protection,
            removal_policy=self.removal_policy,
        )

    # ------------------------------------------------------------- Neptune
    def _build_neptune(self) -> neptune.DatabaseCluster:
        subnet_group = neptune.SubnetGroup(
            self,
            "NeptuneSubnets",
            vpc=self.vpc,
            vpc_subnets=self.app_subnets,
            removal_policy=self.removal_policy,
        )
        # Neptune Serverless (neptune_serverless_ncu) runs every instance as
        # db.serverless and scales each between the NCU bounds; the endpoints,
        # IAM auth and Gremlin API are the same, so the app needs no change.
        serverless = self.config.neptune_serverless_ncu
        audit = self.config.neptune_audit_log
        cluster = neptune.DatabaseCluster(
            self,
            "Neptune",
            vpc=self.vpc,
            vpc_subnets=self.app_subnets,
            subnet_group=subnet_group,
            instance_type=(
                neptune.InstanceType.SERVERLESS
                if serverless
                else neptune.InstanceType.of(self.config.neptune_instance)
            ),
            serverless_scaling_configuration=(
                neptune.ServerlessScalingConfiguration(
                    min_capacity=serverless[0], max_capacity=serverless[1]
                )
                if serverless
                else None
            ),
            # >=2 instances => a reader in another AZ for HA failover.
            instances=max(1, self.config.neptune_instances),
            security_groups=[self.service_sg],
            iam_authentication=True,  # matches NeptuneConfig.use_iam = True
            storage_encrypted=True,
            kms_key=self.kms_key,
            backup_retention=Duration.days(self.config.backup_retention_days),
            deletion_protection=self.config.deletion_protection,
            # engine_version is deliberately unset: deployed clusters run the
            # default of their creation time, so a pin would change the engine
            # of every cluster not already on it (iac/README.md).
            auto_minor_version_upgrade=True,
            # UTC; minor engine upgrades and patches apply in the maintenance
            # window, which must not overlap the backup window (config.py).
            preferred_maintenance_window=self.config.neptune_maintenance_window,
            preferred_backup_window=self.config.neptune_backup_window,
            # neptune_audit_log: the parameter that turns audit logging on
            # (static: it applies once the instances reboot) and its export.
            cluster_parameter_group=(
                neptune.ClusterParameterGroup(
                    self,
                    "NeptuneAuditParameters",
                    family=_NEPTUNE_FAMILIES[
                        self.config.neptune_parameter_group_family
                    ],
                    description="unified-kg-rag-on-aws Neptune audit logging",
                    parameters={"neptune_enable_audit_log": "1"},
                )
                if audit
                else None
            ),
            cloudwatch_logs_exports=[neptune.LogType.AUDIT] if audit else None,
            removal_policy=self.removal_policy,
        )
        audit_logs = None
        if audit:
            # The log group Neptune exports to (/aws/neptune/<cluster id>/
            # audit), created here so it gets the CMK, the retention and the
            # removal policy (Neptune would create it unencrypted and kept
            # forever). The id is the cluster's Ref, known only once the
            # cluster exists, so the instances (the exporters) wait for it.
            audit_logs = logs.LogGroup(
                self,
                "NeptuneAuditLogs",
                log_group_name=f"/aws/neptune/{cluster.cluster_identifier}/audit",
                encryption_key=self.kms_key,
                removal_policy=self.removal_policy,
            )
            set_retention(audit_logs, self.config.log_retention_days)
        # The instances' own window (OS patches, instance-level updates): the
        # construct offers none, so set the cluster's on each one.
        for child in cluster.node.children:
            if isinstance(child, neptune_cfn.CfnDBInstance):
                child.preferred_maintenance_window = (
                    self.config.neptune_maintenance_window
                )
                if audit_logs is not None:
                    child.node.add_dependency(audit_logs)
        return cluster

    # ---------------------------------------------------------- OpenSearch
    def _build_opensearch(self) -> opensearch.Domain:
        multi_node = self.config.opensearch_count > 1
        # One app subnet per AZ the VPC offers (max_azs for a created VPC, the
        # subnets' AZs for a reused one).
        selected = self.vpc.select_subnets(
            subnet_type=self.app_subnets.subnet_type, one_per_az=True
        ).subnets
        # Zone awareness takes an availabilityZoneCount of 2 or 3 and is only
        # valid for multi-node domains; omit it entirely for a single node.
        # A multi-node domain spans as many AZs as it has nodes, up to 3 and
        # up to the AZs available, so 3 nodes in a 3-AZ VPC use all three.
        zone_count = min(self.config.opensearch_count, len(selected), 3)
        # OpenSearch rejects an odd data node count in two AZs at deploy time
        # ("You must choose an even number of data nodes for a two
        # Availability Zone deployment"); fail at synth instead. Three AZs
        # take any count (a multiple of three is only recommended).
        if multi_node and zone_count == 2 and self.config.opensearch_count % 2:
            # An environment-agnostic stack (no account/region) sees only 2
            # AZs, whatever max_azs asks for.
            agnostic = Token.is_unresolved(self.account) or Token.is_unresolved(
                self.region
            )
            raise ValueError(
                f"opensearch_count={self.config.opensearch_count} is odd, but the "
                "domain spans 2 AZs and OpenSearch needs an even number of data "
                "nodes there. Use an even opensearch_count, or a VPC with 3 AZs "
                "(max_azs=3 for a created VPC)."
                + (
                    " This synth has no account and region, so it sees only 2 "
                    "AZs: set CDK_DEFAULT_ACCOUNT and CDK_DEFAULT_REGION (or "
                    "synth with credentials) for max_azs=3 to take effect."
                    if agnostic and self.config.create_vpc and self.config.max_azs >= 3
                    else ""
                )
            )
        zone_awareness = (
            opensearch.ZoneAwarenessConfig(
                enabled=True, availability_zone_count=zone_count
            )
            if multi_node
            else None
        )
        # OpenSearch needs exactly as many subnets as AZs it spans.
        os_subnets = ec2.SubnetSelection(
            subnets=selected[: (zone_count if multi_node else 1)]
        )
        off_peak = self.config.opensearch_off_peak_start
        domain = opensearch.Domain(
            self,
            "OpenSearch",
            version=OPENSEARCH_VERSION,
            # A changed `version` upgrades the domain in place (a blue/green
            # deployment, data kept) instead of replacing it with a new, empty
            # domain; without the UpdatePolicy CloudFormation replaces it.
            # See docs/operations.md "Upgrading OpenSearch".
            enable_version_upgrade=True,
            vpc=self.vpc,
            vpc_subnets=[os_subnets],
            security_groups=[self.service_sg],
            capacity=opensearch.CapacityConfig(
                data_node_instance_type=self.config.opensearch_instance,
                data_nodes=self.config.opensearch_count,
                # Dedicated master nodes stabilize the cluster under load; enable
                # for HA (multi-node) deployments only.
                master_nodes=OPENSEARCH_MASTER_NODES if multi_node else 0,
                # Masters only manage cluster state, so they default to a
                # smaller type than the data nodes (opensearch_master_instance).
                master_node_instance_type=(
                    self.config.opensearch_master_instance if multi_node else None
                ),
            ),
            zone_awareness=zone_awareness,
            # Application (error) logs only. Slow logs record nothing until an
            # index sets slow-log thresholds, which default to disabled and
            # which the app does not set, so publishing them only created two
            # log groups that stayed empty.
            logging=opensearch.LoggingOptions(app_log_enabled=True),
            ebs=opensearch.EbsOptions(
                volume_size=self.config.opensearch_volume_gib,
                volume_type=ec2.EbsDeviceVolumeType.GP3,
            ),
            node_to_node_encryption=True,
            encryption_at_rest=opensearch.EncryptionAtRestOptions(
                enabled=True, kms_key=self.kms_key
            ),
            enforce_https=True,
            # TLS 1.2 to 1.3 with forward-secret ciphers only.
            tls_security_policy=opensearch.TLSSecurityPolicy.TLS_1_2_PFS,
            # Service software updates and Auto-Tune run in the daily 10-hour
            # off-peak window, on for every domain created since 2023 and by
            # default starting at 10:00 P.M. region-local time. CDK would emit
            # 22:00 UTC for an enabled window without a start (07:00 in Seoul,
            # say), so the options are set only with opensearch_off_peak_start.
            off_peak_window_enabled=True if off_peak else None,
            off_peak_window_start=(
                opensearch.WindowStartTime(hours=off_peak[0], minutes=off_peak[1])
                if off_peak
                else None
            ),
            removal_policy=self.removal_policy,
        )
        # The domain creates its log group itself with CDK's default RETAIN;
        # give it the stack's policy so a removal_destroy teardown deletes it
        # like the other log groups.
        log_group = domain.app_log_group
        assert log_group is not None  # enabled in `logging` above
        log_group.apply_removal_policy(self.removal_policy)
        set_retention(log_group, self.config.log_retention_days)
        if self.kms_key is not None:
            # The domain construct offers no key option for the log group it
            # creates, so set it on the CloudFormation resource.
            cfn_log_group = log_group.node.default_child
            assert isinstance(cfn_log_group, logs.CfnLogGroup)
            cfn_log_group.kms_key_id = self.kms_key.key_arn
        # Resource-scoped access policy (added post-construction so it can
        # reference the domain's own ARN). Network access is already restricted
        # to the VPC + service SG; this requires IAM-signed requests AND scopes
        # the resource to THIS domain's indices (not "*"). Principal stays
        # AccountRootPrincipal — scoping it to the Fargate task role would create
        # a cross-stack circular dependency (the role lives in the compute stack
        # which depends on this one); the IAM caller still needs es:ESHttp* on
        # the role, which is granted there. The aws:SourceVpc condition keeps
        # this statement from granting anything: requests to a VPC domain's
        # ENIs carry no aws:SourceVpc (only VPC-endpoint requests do; a deployed
        # stack's queries succeeded under a Deny on that key, and failed under
        # the same Deny without it), so the Allow never matches. Within one
        # account IAM allows a request when either the identity policy or the
        # resource policy does, so the callers are authorized by their own
        # es:ESHttp* grants on the domain alone. What keeps callers outside the
        # VPC out is the network boundary above (a VPC-only domain behind the
        # service SG), not this condition. It is kept: without it the Allow
        # would match an IAM-signed request of any principal of the account.
        domain.add_access_policies(
            iam.PolicyStatement(
                effect=iam.Effect.ALLOW,
                principals=[iam.AccountRootPrincipal()],
                actions=["es:ESHttp*"],
                resources=[f"{domain.domain_arn}/*"],
                conditions={"StringEquals": {"aws:SourceVpc": self.vpc.vpc_id}},
            )
        )
        return domain
