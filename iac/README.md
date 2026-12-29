# unified-kg-rag-on-aws — Infrastructure (AWS CDK, Python)

A modular CDK app that provisions the AWS stack the library targets: Neptune,
OpenSearch, a DynamoDB doc-status table and an S3 cache bucket in a VPC, an
ECS Fargate data plane, a Step Functions ingestion pipeline, CloudWatch
alarms and a dashboard, and an optional Bedrock Guardrail.

- [Quick start](#quick-start): synthesize and deploy; [Teardown](#teardown).
- [After deploy](#after-deploy): push the image, ingest, query, evaluate.
- [Configuration](#configuration-cdkjson-context---c-keyvalue): every
  `-c key=value` option.
- [Cost drivers](#cost-drivers) and [CloudWatch tracing](#cloudwatch-tracing-optional).

Operating a deployment (re-ingesting, failed documents, alarms, backups) is in
the [Operator Runbook](../docs/operations.md).

## Quick start

Prerequisites:

- [uv](https://docs.astral.sh/uv/) and Python 3.12 or later for the CDK app.
  `iac/` is a uv project of its own (`iac/uv.lock` pins the CDK libraries), so
  its Python is not the library's: the package supports Python 3.11.5–3.13,
  and the image runs 3.12.
- Node.js 22 or 24 (CI uses 24) and the AWS CDK CLI v2.1146.1 or later
  (`npm install -g aws-cdk@2.1152.0`, the version CI pins); an older CLI can
  reject the cloud assembly the locked `aws-cdk-lib` produces.
- AWS credentials for the target account and region to bootstrap and deploy,
  and Docker to push the app image.
- The OpenSearch service-linked role, once per account. An OpenSearch domain
  in a VPC needs `AWSServiceRoleForAmazonOpenSearchService` (or the legacy
  `AWSServiceRoleForAmazonElasticsearchService`), and in an account that has
  never had either, the domain can fail to create with "Before you can
  proceed, you must enable a service-linked role". Create it first (needs
  `iam:CreateServiceLinkedRole`):
  `aws iam create-service-linked-role --aws-service-name opensearchservice.amazonaws.com`.
  When the role exists the command fails with `InvalidInput` ("has been
  taken"), which is harmless. The stack does not create the role, because a
  service-linked role that a stack creates fails the deploy in every account
  that already has it.
- Each Bedrock model of the config called once in the account. The task roles
  have no `aws-marketplace` permissions, so in an account that has never
  called a third-party model (Claude, Cohere) the first ingestion can fail
  with `AccessDeniedException`: call it first with a role that has them
  ([Required models](../docs/getting-started/aws.md#required-models)).

```bash
cd iac
uv sync --locked          # installs exactly what iac/uv.lock pins
. .venv/bin/activate      # or prefix each command below with `uv run`

cdk synth                                          # preview, no AWS changes
cdk synth -c vpc_id=vpc-0abc... -c cache_bucket_name=my-cache   # reuse a VPC and bucket
cdk synth -c network_mode=public                   # NAT egress instead of VPC endpoints

cdk bootstrap            # once per account and region (and for bedrock_region
                         # when it differs from the deploy region)
cdk deploy --all         # creates billable resources
```

Pass every `-c key=value` as its own argument: collapsing them into one shell
variable corrupts context parsing (`vpc_id` is silently dropped and
`Vpc.from_lookup` falls back to a dummy VPC).

> **Cost and teardown.** Neptune, OpenSearch, interface endpoints and (in
> `public` mode) NAT gateways bill while the stack exists, whether or not
> anything runs ([Cost drivers](#cost-drivers)). In the default `dev`
> environment `cdk destroy --all` removes every resource the stacks own
> (see [Teardown](#teardown) for what AWS creates outside them); other
> environments default to `removal_destroy=false` and
> `deletion_protection=true`.

### Teardown

`cdk destroy --all` leaves what AWS services create on their own, outside
the stacks: the task-definition revisions of the query and ingestion tasks
(families `<stack prefix>ComputeQueryTask...` and
`<stack prefix>OrchestrationIngestionTask...`), which a stack deletion
deregisters, leaving each revision `INACTIVE`. They do not bill; delete them
for a clean account. `<stack prefix>` is `GraphRag` in `dev` and
`GraphRag<Env>` otherwise (e.g. `GraphRagProd`).

```bash
aws ecs list-task-definitions --status INACTIVE --family-prefix <stack prefix>Compute \
  --query taskDefinitionArns --output text
aws ecs list-task-definitions --status INACTIVE --family-prefix <stack prefix>Orchestration \
  --query taskDefinitionArns --output text
aws ecs delete-task-definitions --task-definitions <arn> ...   # up to 10 per call
```

Every log group the stacks' resources write to belongs to a stack, with
`log_retention_days`, the `use_cmk` key and the `removal_destroy` policy: the
groups of the three Lambda functions CDK adds as custom-resource handlers
(the VPC default security group restriction, the S3 auto-delete in `dev`, the
handler that sets the OpenSearch access policy and log resource policy) and
the Container Insights performance group of the cluster,
`/aws/ecs/containerinsights/<prefix>-cluster/performance` (`<prefix>` is
`graphrag` in `dev` and `<env_name>-graphrag` otherwise). A stack deployed
before they did keeps the `/aws/lambda/<function name>` groups Lambda created
on its own (names starting with `/aws/lambda/<stack prefix>Storage-` and
`/aws/lambda/<stack prefix>Network-`): delete those by hand
(`aws logs describe-log-groups --log-group-name-prefix ...`, then
`aws logs delete-log-group`). Such a stack's next deploy creates the
Container Insights group, and fails on the one Container Insights created
before: delete it first
(`aws logs delete-log-group --log-group-name /aws/ecs/containerinsights/<prefix>-cluster/performance`;
its performance events go, the Container Insights metrics stay).

Lambda delivers a function's logs asynchronously, so the last lines a
custom-resource handler writes during a stack deletion can arrive after
CloudFormation deleted its group. The function's role is denied
`logs:CreateLogGroup` on that group, so such lines are dropped rather than
written to a group Lambda would create again outside the stack, with no
retention, key or tags (a deployed teardown left one so). A handler whose
delete fails keeps its logs: the stack deletion stops before it reaches the
function and its group.

S3 delivers server access logs minutes to hours after a request, so a
log that lands in an emptied access-log bucket fails its deletion
(`DELETE_FAILED ... The bucket you tried to delete is not empty`). The
stacks therefore write the cache bucket's access logs only where the
buckets are retained (`removal_destroy=false`), and an auto-deleted
environment has no access-log bucket. A stack deployed before that change,
whose next deploy removes the bucket, can still hit it: re-run
`cdk destroy` (the auto-delete empties the bucket again), or empty and
delete the bucket by hand.

A retained environment (`removal_destroy=false`) also keeps the stores,
keys, guardrail, ECR repository and fixed-name log groups
([Configuration](#configuration-cdkjson-context---c-keyvalue), `removal_destroy`).

## Deployment topology

![AWS deployment](../assets/aws-deployment.drawio.png)

- **One VPC holds the data plane.** The Fargate task, the Neptune cluster and
  the OpenSearch domain share the `app` subnets and one security group that
  allows Neptune (8182) and OpenSearch (443) between its members, so both
  stores are reachable only from inside the VPC.
- **`private` mode (default).** The `app` subnets have no internet route, and
  a created VPC has no public subnet or internet gateway. The task reaches AWS
  only through interface endpoints and the S3/DynamoDB gateway endpoints, so
  Bedrock must be in the deploy region. In `public` mode the subnets route
  through one NAT gateway per AZ and Bedrock may be elsewhere.
- **Tasks.** Step Functions runs ingestion as one Fargate task; a re-run
  execution resumes from the S3 stage checkpoints. Queries (`run-rag`,
  `run-eval`) run as one-off tasks of a second, read-only task definition.
- The optional guardrail stack lives in `bedrock_region`.

## Stacks

Stack ids are PascalCase with a `GraphRag` prefix. The default `dev`
environment keeps the bare ids (`GraphRagNetwork`, ...); any other `env_name`
adds a segment (`-c env_name=prod` gives `GraphRagProdNetwork`, ...) so
several environments coexist in one account and region.

| Stack | Resources |
|---|---|
| `GraphRagNetwork` | VPC (reused or created), subnets, the data-plane security group; for a created VPC the S3/DynamoDB gateway endpoints and, in `private` mode, interface endpoints for Bedrock (`bedrock`, `bedrock-runtime`, `bedrock-agent-runtime`), ECR and CloudWatch Logs (plus X-Ray with tracing, Secrets Manager with `observability_secret_arn` and STS with `sts_endpoint`), each with an endpoint policy that admits only this account's principals |
| `GraphRagStorage` | Neptune cluster (IAM auth), OpenSearch domain (in the VPC, encrypted), DynamoDB doc-status table (TTL on `lease_expires_at`, so an abandoned write lease expires), S3 cache bucket; with `opensearch_nori_package`, the custom resource that associates the Nori package (Lambda handlers in `iac/custom_resources/`, roles scoped to the domain and the stack) |
| `GraphRagCompute` | ECR repository, ECS cluster, the task log group, the ingestion task's least-privilege role (cache read and put, no delete), and the query task definition (`run-rag` / `run-eval`) whose role only reads the stores and has no DynamoDB access |
| `GraphRagOrchestration` | The ingestion task definition and the Step Functions state machine that runs it: one resumable ingestion task (the task-definition revision of the same deploy, so a deploy that changes the task definition also updates the state machine), retried only when ECS cannot start it (and, with `ingestion_fargate_spot`, when Spot interrupted it), with a JSON failure notification to the SNS alarm topic (encrypted with its own customer-managed key, since CloudWatch alarms cannot publish to a topic under `alias/aws/sns`) |
| `GraphRagObservability` | CloudWatch dashboard and alarms on pipeline runs, store health, capacity and query latency, reading this deployment's `Environment` series only ([Alarms](../docs/operations.md#alarms)), and three saved Logs Insights queries over the task logs ([Saved queries](../docs/operations.md#saved-log-queries)); synth warns when `alarm_email` is unset |
| `GraphRagSecurity` | The shared customer-managed KMS key; only with `use_cmk` |
| `GraphRagGuardrail` | A baseline Bedrock Guardrail in `bedrock_region` ([Guardrail](#guardrail)) |

**Resource naming.** Physical resources are named `<prefix>-<purpose>`, the
prefix being `graphrag` in `dev` and `<env>-graphrag` otherwise. For `dev`:

| Resource | Name |
|---|---|
| S3 cache bucket | `graphrag-cache-<account>-<region>` |
| DynamoDB doc-status | `graphrag-doc-status-v2` |
| ECR repository | `graphrag-app` |
| ECS cluster | `graphrag-cluster` |
| Step Functions | `graphrag-ingestion` |
| SNS alarm topic | `graphrag-pipeline-alarms` |
| CloudWatch dashboard | `graphrag-dashboard` |
| Logs Insights saved queries | `graphrag/run-errors`, `graphrag/query-outcomes`, `graphrag/spend-per-day` |
| KMS alias | `alias/graphrag-data` |
| Bedrock guardrail | `graphrag-guardrail-<region>` |
| Log groups | `/graphrag/tasks`, `/graphrag/pipeline` |

Neptune, OpenSearch and task-definition names are generated by
CloudFormation, to avoid replace-on-rename conflicts. Every resource is tagged
`project=unified-kg-rag-on-aws`, `env=<env_name>`, `managed-by=cdk`,
`cost-center` and, when set, `owner`.

## Configuration (cdk.json context / `-c key=value`)

Boolean keys take `true`/`false` (also `yes`/`no`, `on`/`off`, `1`/`0`); any
other value fails synth. Counts and sizes must be positive integers; synth
names a key whose value is out of range. An unknown key fails synth with a
did-you-mean hint.

**Environment and network**

| Key | Default | Meaning |
|---|---|---|
| `env_name` | `dev` | Name prefix: `dev` keeps the bare names, any other value scopes them (`GraphRagProd*`, `prod-graphrag-*`). Synth fails when a name it makes is too long: the guardrail name (50 characters) holds an `env_name` of up to 16 characters in any region (21 in `us-east-1`), the cache bucket name (63) up to 20 |
| `network_mode` | `private` | `private`: isolated subnets and VPC endpoints, no NAT; `public`: subnets with NAT egress |
| `vpc_id` | — | Reuse a VPC. The stack adds no endpoints or subnets to it (synth lists what it needs): `private` needs `PRIVATE_ISOLATED` subnets, the S3/DynamoDB gateway endpoints and private-DNS interface endpoints for `bedrock`, `bedrock-runtime`, `bedrock-agent-runtime`, `ecr.api`, `ecr.dkr`, `logs` (and `xray` with tracing, `secretsmanager` with `observability_secret_arn`, `sts` with `sts_endpoint`); `public` needs `PRIVATE_WITH_EGRESS` subnets |
| `max_azs` | `2` | AZs of a created VPC; at least 2 (Neptune needs two). A synth without an account and region sees 2 AZs whatever this asks, so `max_azs=3` takes effect only with `CDK_DEFAULT_ACCOUNT` and `CDK_DEFAULT_REGION` set (or credentials) |
| `sts_endpoint` | `false` | `private` mode: add the STS interface endpoint. Only an image config with `aws.bedrock.assumed_role_arn` calls STS (the task roles' credentials come from the ECS credentials endpoint, which needs none); such a config also needs `sts:AssumeRole` on that role, as a policy of your own on the task roles |
| `bedrock_region` | deploy region | Bedrock runtime region (`UKR__AWS__BEDROCK__REGION_NAME`) and the guardrail stack's region. It is where calls are sent; the inference profile decides [where they are processed](../docs/getting-started/aws.md#where-model-calls-are-processed). In `private` mode it must equal the deploy region |
| `vpc_flow_logs` | `false` (dev) / `true` | VPC flow logs (created VPC only), kept `flow_log_retention_days` (default `731`) |

**Stores**

| Key | Default | Meaning |
|---|---|---|
| `neptune_instance` | `db.r6g.large` | Provisioned Neptune instance class; setting it with `neptune_serverless_ncu` fails synth |
| `neptune_serverless_ncu` | — | `MIN-MAX` capacity units (e.g. `1-16`; one NCU is about 2 GiB, a `db.r6g.large` about 8). Set, every instance runs as Neptune Serverless; switching a deployed cluster changes each instance in place, so do it between runs |
| `neptune_instances` | `1` (dev) / `2` | Neptune instances; 2 or more is Multi-AZ |
| `backup_retention_days` | `7` | Neptune automated backups, 1-35 days ([Backup and restore](../docs/operations.md#backup-and-restore)) |
| `neptune_maintenance_window` | `sun:20:00-sun:21:00` | Weekly Neptune maintenance window of the cluster and its instances (UTC, `ddd:hh24:mi-ddd:hh24:mi`, at least 30 minutes) ([Maintenance windows](../docs/operations.md#maintenance-windows)) |
| `neptune_backup_window` | `18:00-19:00` | Daily Neptune backup window (UTC, `hh24:mi-hh24:mi`, at least 30 minutes, apart from the maintenance window) |
| `neptune_audit_log` | `false` | Neptune audit logs: a cluster parameter group with `neptune_enable_audit_log=1`, exported to `/aws/neptune/<cluster id>/audit` (the CMK with `use_cmk`, `log_retention_days`). The parameter is static: reboot each instance after the deploy that turns it on, and the records start then |
| `neptune_parameter_group_family` | `neptune1.4` | Family of that parameter group (`neptune_audit_log` only); it must match the cluster's engine version (1.4.x: `neptune1.4`; also `neptune1`, `neptune1.2`, `neptune1.3`), or the deploy fails |
| `opensearch_instance` | `r6g.large.search` | OpenSearch data node type |
| `opensearch_count` | `1` (dev) / `2` | Data nodes. Above 1: three dedicated masters (`opensearch_master_instance`, default `m6g.large.search`) and zone awareness over as many AZs as data nodes, up to 3 and the VPC's AZs; a domain in 2 AZs needs an even count. Moving a deployed domain to more AZs (e.g. to 3) is a blue/green deployment (every shard copied, slower for hours on a large domain): deploy it with no ingestion running |
| `opensearch_volume_gib` | `50` | gp3 volume per data node; the free-storage alarm fires at 40% free |
| `opensearch_off_peak_start` | — | Start of the daily 10-hour OpenSearch off-peak window (UTC, `HH:MM`), where service software updates and Auto-Tune run; unset keeps the service default, 10:00 P.M. local time of the region |
| `opensearch_nori_package` | `false` | Associate the AWS-provided `analysis-nori` plugin package of the domain's engine version (a custom resource; associating and dissociating are blue/green deployments), so the domain has the `nori` analyzer. Re-run once with `indexing.reset: true` afterwards ([Korean with Nori](../docs/operations.md#korean-with-nori)) |
| `opensearch_korean_analyzer` | `cjk_script_split` (`nori` with `opensearch_nori_package`) | Analyzer of Korean text (`UKR__INDEXING__OPENSEARCH__LANGUAGE_ANALYZERS__KO`). `cjk_script_split` is the built-in `cjk` with Hangul split from adjacent Latin letters and digits ("AWS를": `aws`, `를`), defined by the indexer in each index; `nori` needs the Nori package (`opensearch_nori_package`, or associated by hand); a change needs one `indexing.reset: true` run. It applies only where the config names Korean: the chunk text with `processing.translation.source_language: ko`, and the graph indexes too when translation is off. The stack sets no source language, so a Korean corpus under the image defaults (`en`) is analyzed `english` ("AWS를" stays one token): set `source_language: ko` in `docker/config.yaml` before building the image, or `UKR__PROCESSING__TRANSLATION__SOURCE_LANGUAGE=ko` in a task's environment, before the first run (later, one `indexing.reset: true` run) ([Korean with Nori](../docs/operations.md#korean-with-nori)) |
| `doc_status_table` | `graphrag-doc-status-v2` (dev) / `<env>-graphrag-doc-status-v2` | Doc-status table (`UKR__AWS__DYNAMODB__TABLE_NAME`); changing it creates a new, empty registry |
| `legacy_doc_status_table` | — | Only for the deploy that upgrades a 0.2.3 stack set: its registry table (`graphrag-doc-status` in dev, `<env>-graphrag-doc-status` otherwise, or the `doc_status_table` it set). The storage stack keeps exporting that table's ARN and name, which the 0.2.3 compute and observability stacks import, while it replaces the table; deploy once more without it (CHANGELOG *Upgrading*) |
| `cache_bucket_name` | — | Reuse an S3 cache bucket |
| `corpus_bucket_name` | — | A bucket the corpus (or an evaluation dataset) is read from: both task roles get read access and, in `private` mode, the S3 endpoint allows it. Keep it in the deployment's region: in `private` mode the S3 gateway endpoint serves same-region buckets only and there is no other route out. Its objects may be encrypted with SSE-S3 or the AWS managed `aws/s3` key; the roles get no `kms:Decrypt` for a customer managed key (add it to the key policy, or the reads are denied) |

**Application**

| Key | Default | Meaning |
|---|---|---|
| `methodologies` | — | Retrieval methodologies ingestion builds: `graphrag`, `lightrag`, `hipporag`, `raptor` (a list, or comma-separated). Sets `UKR__INDEXING__METHODOLOGIES` on both task definitions: every state-machine run builds this profile, and a query of a namespace without a build record reads it. An unknown name fails synth; unset, the image config's `indexing.methodologies` decides (default `graphrag`, `lightrag`). Adding or removing one: [Methodology profiles on the CDK stack](../docs/operations.md#methodology-profiles-on-the-cdk-stack) |

**Compute**

| Key | Default | Meaning |
|---|---|---|
| `fargate_cpu` | `2048` | Task vCPU units (`256` to `16384`) |
| `fargate_memory` | `8192` | Task memory (MiB), a size Fargate offers for `fargate_cpu` |
| `ingestion_ephemeral_storage_gib` | `40` | Ingestion task disk (21-200 GiB): about twice the corpus plus the stage cache |
| `fargate_cpu_architecture` | `x86_64` | CPU architecture of both task definitions: `x86_64`, or `arm64` (Graviton) for an image built with `--platform linux/arm64` ([Build and push](#2-build-and-push-the-app-image)) |
| `image_tag` | `latest` | Image tag the tasks pull; any other tag makes the repository's tags immutable (the ECR lifecycle keeps it and the 10 newest images); `latest` outside dev makes synth warn ([Build and push](#2-build-and-push-the-app-image)) |
| `sfn_timeout_hours` | `6` | State machine timeout for a whole run, re-runs and their waits included |
| `ingestion_fargate_spot` | `false` | Run the ingestion task on Fargate Spot; a task Spot interrupted runs again ([Fargate Spot](#fargate-spot)) |
| `spot_interruption_retries` | `2` | Re-runs after Spot interruptions per execution (0-10); `ingestion_fargate_spot` only |
| `spot_retry_wait_seconds` | `600` | Wait before each re-run (0-86400); at least `indexing.lease_seconds` (default 600); `ingestion_fargate_spot` only |

**Security**

| Key | Default | Meaning |
|---|---|---|
| `use_cmk` | `false` | Customer-managed KMS key for S3, Neptune, OpenSearch, DynamoDB, ECR and every log group the stacks create (the CDK-provided Lambda functions' and the Container Insights performance group included, [Teardown](#teardown)). Choose it before the first deploy: ECR sets a repository's encryption only at creation, so switching it on a deployed environment fails until the compute stack is destroyed and redeployed |
| `deletion_protection` | `false` (dev) / `true` | Deletion protection on the Neptune cluster and the doc-status table (OpenSearch has none; outside dev the domain is kept on stack deletion by `removal_destroy=false`, which does not stop a direct `DeleteDomain` call) |
| `removal_destroy` | `true` (dev) / `false` | `DESTROY` or `RETAIN` on stack deletion for the stores, keys, guardrail, ECR repository and fixed-name log groups. Retained fixed-name resources fail the next deploy on the duplicate name, so delete them by hand after a `cdk destroy`. Only a retained environment writes S3 server access logs for the cache bucket ([Teardown](#teardown)) |
| `bedrock_model_arns` | — | Scope Bedrock `InvokeModel` to these ARNs (a list, or a comma-separated string). By default the roles may invoke every foundation model and the account's inference profiles, system-defined (`inference-profile/*`, `global.` ones included) and application ones (`application-inference-profile/*`, for a model id given as such an ARN). Foundation-model ARNs keep both profile grants (models offered only through a profile, Claude 4.5 and later, are called by profile id and still authorized against the listed models); list them with a `*` region, since profiles route across regions. Any inference-profile ARN in the list makes it exact. `Rerank`, `ListInferenceProfiles` and `ListFoundationModels` stay on `*`, but the Rerank API also checks `bedrock:InvokeModel` on the reranking model, so list its foundation-model ARN too (`amazon.rerank-v1:0` or `cohere.rerank-v3-5:0`), or reranking is denied and queries fall back to fusion without it. The missing grant shows as a `ValidationException` (`not authorized to perform: bedrock:InvokeModel on resource: ...rerank...`); a region that does not offer the model shows as an `AccessDeniedException` (`not authorized to invoke the Rerank operation`) |
| `create_guardrail` | `true` | Create and keep a baseline guardrail in `bedrock_region`; `false` brings your own ([Guardrail](#guardrail)) |
| `guardrail_identifier` | — | Guardrail id the task uses (`UKR__AWS__BEDROCK__GUARDRAIL__IDENTIFIER`); the task role gets `bedrock:ApplyGuardrail` on it only. Unset in the deploy region = the created guardrail ([Guardrail](#guardrail)) |
| `guardrail_version` | — | Published version the task applies (`UKR__AWS__BEDROCK__GUARDRAIL__VERSION`); unset = the created guardrail's latest version in the deploy region, otherwise the mutable `DRAFT` (synth warns) |
| `guardrail_contextual_grounding` | `false` | Add a contextual grounding policy (GROUNDING and RELEVANCE filters, action `BLOCK`) to the created guardrail, and with a guardrail attached `UKR__AWS__BEDROCK__GUARDRAIL__CONTEXTUAL_GROUNDING__ENABLED=true` so the task sends the retrieved context with each answer's check ([Guardrail](#guardrail)) |
| `guardrail_grounding_threshold` | `0.7` | Minimum grounding and relevance score an answer needs (0-0.99); `guardrail_contextual_grounding` only |

**Observability and tags**

| Key | Default | Meaning |
|---|---|---|
| `alarm_email` | — | Subscribe an email to the alarm topic |
| `monthly_budget_usd` | — | Monthly AWS Budgets cost budget in USD over the resources tagged `env=<env_name>`, notifying the alarm topic at 85% and 100% actual and 100% forecast; needs the `env` cost-allocation tag active ([Monthly budget](#monthly-budget)) |
| `query_latency_alarm_seconds` | `60` | `QueryLatencyHigh` fires when the p90 latency of `run-rag --metrics-sink cloudwatch` queries is above it in 2 of 3 5-minute periods |
| `observability_secret_arn` | — | Complete ARN of a Secrets Manager secret (JSON) whose `observability_secret_keys` both task definitions read as environment variables of the same names (ECS task secrets; the execution role gets `GetSecretValue` on it). In `private` mode the stack adds a `secretsmanager` interface endpoint, which a reused VPC must provide, or the tasks fail to start with `ResourceInitializationError`; that endpoint reaches the deploy region only, so synth refuses a secret of another region (replicate it to the deploy region). A secret encrypted with your own KMS key also needs `kms:Decrypt` for the execution role in the key policy |
| `observability_secret_keys` | `LANGFUSE_PUBLIC_KEY,LANGFUSE_SECRET_KEY` | JSON keys of that secret (a list, or comma-separated), e.g. `OTEL_EXPORTER_OTLP_HEADERS` or `PHOENIX_API_KEY`; a missing key fails the task start, a key the stack sets itself fails synth |
| `enable_cloudwatch_tracing` | `false` | Send traces to CloudWatch through an ADOT collector sidecar ([CloudWatch tracing](#cloudwatch-tracing-optional)); `env_name` may then be at most 10 characters |
| `enable_cdk_nag` | `false` | Run the cdk-nag AwsSolutions checks at synth |
| `owner`, `cost_center` | —, `unified-kg-rag-on-aws` | Tags applied to every resource (no `owner` tag unless set) |
| `log_retention_days` | `30` | Retention of the task (`/graphrag/tasks`), pipeline (`/graphrag/pipeline`), Container Insights performance, OpenSearch application, Neptune audit (`neptune_audit_log`), Nori package provider and CDK-provided Lambda functions' log groups ([Teardown](#teardown)); a CloudWatch Logs retention value |

**The OpenSearch engine version is pinned (2.19) and upgrades in place.**
The domain carries the `EnableVersionUpgrade` update policy, so a changed
`OPENSEARCH_VERSION` in `storage_stack.py` upgrades the deployed domain as a
blue/green deployment, keeping its endpoint and indices, instead of replacing
it with an empty one. **A 2.13 domain with that policy upgrades to 2.19 on its
next deploy of `GraphRagStorage`**: 15 minutes to several hours, queries and
ingestion slower meanwhile, and no way back to 2.13 except restoring a manual
snapshot on a new domain. Before that deploy, stop ingestion, take a manual
snapshot, run the eligibility check and check that `cdk diff GraphRagStorage`
changes only `EngineVersion`
([Upgrading OpenSearch](../docs/operations.md#upgrading-opensearch)); to
postpone it, set `OPENSEARCH_VERSION` back to `OPENSEARCH_2_13` first. **A
domain the 0.2.3 stack created lacks the policy**, and a deploy that adds it
while changing the engine version can replace the domain with an empty one:
pin `OPENSEARCH_2_13` for the deploys that upgrade the stack, then put back
`OPENSEARCH_2_19` and upgrade as above (the CHANGELOG's
[0.3.0 Upgrading](../CHANGELOG.md#030---2026-11-14), steps 6-9).

**The Neptune engine version is not pinned.** A new cluster starts on
Neptune's default engine version at creation; pinning one now would change the
engine of every deployed cluster not on it. The client is pinned instead
(`gremlinpython` below 3.8, so an engine needs TinkerPop below 3.8). To fix a
version for a new deployment, set `engine_version` in `storage_stack.py` before
its first deploy. Minor versions upgrade in the maintenance window; a major
version is an upgrade you start, except at an engine version's end of life
([Upgrading Neptune](../docs/operations.md#upgrading-neptune)).

### Fargate Spot

`-c ingestion_fargate_spot=true` runs the ingestion task on `FARGATE_SPOT`
(the cluster gets the `FARGATE` and `FARGATE_SPOT` capacity providers; query
tasks you start yourself are unchanged). Spot can reclaim the task: ECS sends
SIGTERM, the task uploads its checkpoint and gives its write lease up within
the 120 s stop timeout, and the state machine then runs the task again with
the same input, so the same `pipeline_id` resumes at the stage that was
running ([Resume](#3-upload-the-corpus-and-start-an-ingestion-run)).

- **What is re-run.** Only a task whose stopped-task record names the Spot
  interruption (stop code `SpotInterruption`, reason `Your Spot Task was
  interrupted.`), at most `spot_interruption_retries` times per execution.
  Every other failure, and an interruption past the last re-run, is not
  re-run and publishes the failure notification. An empty `pipeline_id` is
  not re-run: the CLI would start a new pipeline.
- **The wait.** Each re-run starts `spot_retry_wait_seconds` after the
  interruption. A task killed before it gave its lease up holds it until
  the lease expires, up to `indexing.lease_seconds` later, and a re-run
  before that stops with `NamespaceLeaseError`; keep the wait at least the
  lease term. The waits count against `sfn_timeout_hours`.
- **Capacity.** Every attempt runs on Spot. When Spot has no capacity,
  RunTask fails to start the task, which the state machine retries twice as
  for any start failure, then notifies.

### Graviton (arm64)

`-c fargate_cpu_architecture=arm64` runs both task definitions on AWS
Graviton. It is opt-in, and the default stays `x86_64`, because the
architecture is part of the task definition: switching it under a deployed
image built for the other platform stops every task at start with
`exec format error`.

- **The image.** Build it for `linux/arm64`, or once for both platforms so
  one tag runs on either architecture:
  `docker buildx build --platform linux/amd64,linux/arm64 -f docker/Dockerfile -t "$REGISTRY/graphrag-app:<tag>" --push .`
  (a multi-platform build needs a builder that supports it, such as one
  from `docker buildx create --use`; on an x86_64 host the arm64 half builds
  through QEMU emulation, which is much slower). The Dockerfile's base images and the collector sidecar are
  pinned by multi-arch digests, so nothing else changes.
- **Switching.** Push the image under a new tag and deploy it with the
  flag in one deploy, with no `RUNNING` execution:
  `cdk deploy --all -c image_tag=<tag> -c fargate_cpu_architecture=arm64`.
  Keep the flag on every later deploy (or in `cdk.json`); switching back is
  the same deploy with `x86_64` and an amd64 image.
- **Cost.** Fargate on Graviton is typically about 20% cheaper per vCPU-hour
  and GB-hour than x86_64 (an estimate: check the Fargate pricing of your
  region). Model calls, which dominate a run's cost, are unchanged.

### Guardrail

The guardrail must live in the Bedrock runtime region (`bedrock_region`),
which can differ from the deploy region, so it is its own stack. The baseline
guardrail anonymizes email, phone and card numbers, in the screened query
and answer both, but not `NAME`: names are
corpus content, and anonymizing them in the screened query and answer removes
the name a question retrieves by and puts `{NAME}` in answers.

- **Same region (the default, and every `private` deploy):** a plain
  `cdk deploy --all` creates the guardrail and attaches it. The guardrail
  stack writes its id and published version to the SSM parameters
  `/<prefix>/guardrail/identifier` and `/<prefix>/guardrail/version`, and
  both task definitions read them when they deploy
  (`UKR__AWS__BEDROCK__GUARDRAIL__*`, and `bedrock:ApplyGuardrail` on that
  guardrail only). Compute deploys after the guardrail stack. No
  CloudFormation export is used, because a policy change publishes a new
  version, and an export that another stack imports cannot change its
  value. To change the baseline policy, edit `iac/stacks/guardrail_stack.py`
  and run `cdk deploy --all`: a new version is published (the previous one is
  kept), and the task definitions, whose `guardrail-policy` label carries the
  policy digest, read it. `-c guardrail_version=<n>` pins an older version.
  After replacing the guardrail outside this flow (for example, destroying
  and redeploying only `GraphRagGuardrail`), redeploy compute and
  orchestration with `--force`, because their templates did not change and
  they still hold the old id.
- **Another region (`network_mode=public`)** uses two steps, which avoid
  cross-region CloudFormation references:

  ```bash
  # 0) once: bootstrap the Bedrock region
  cdk bootstrap aws://<account>/us-west-2
  # 1) create the guardrail; note the GuardrailIdentifier and GuardrailVersion outputs
  cdk deploy GraphRagGuardrail -c network_mode=public -c bedrock_region=us-west-2 …
  # 2) pass both so the task definitions get them (deploy every stack)
  cdk deploy --all -c network_mode=public -c bedrock_region=us-west-2 \
    -c guardrail_identifier=<id> -c guardrail_version=<version> …
  ```

  **Pass both flags on every later deploy**, or compute stops injecting them
  (without a version the task applies `DRAFT`, which every edit changes at
  once): a `cdk deploy --all` without `guardrail_identifier` removes the
  guardrail from the task definitions, and queries and answers are no longer
  screened. Synth warns whenever the stack owns a guardrail it does not
  attach. Keeping both in the `context` of `cdk.json` makes them stick. A
  policy change publishes a new version, and the previous one is kept; the
  tasks apply the previous one until you redeploy with the new
  `-c guardrail_version`.
- A `guardrail_identifier` you pass always wins, in any region (the
  same-region parameters are then not written).
- **An external guardrail:** `-c create_guardrail=false
  -c guardrail_identifier=<id>` (and a version you published with
  `aws bedrock create-guardrail-version`); the stack then creates nothing.
  Setting only `guardrail_identifier` still creates the baseline guardrail
  (`create_guardrail` defaults to `true`), and synth warns.
- **Contextual grounding (opt-in, English/French/Spanish only):**
  `-c guardrail_contextual_grounding=true` (on both steps across regions) adds
  GROUNDING and RELEVANCE filters to the created guardrail (a policy change,
  so a new version; across regions pass the new `GuardrailVersion`) and turns
  the app's check on.
  The guardrail is Classic tier, which scores English, French and Spanish
  only: answers in any other language, Korean included, score low and are
  blocked, so leave it off for such a corpus. With `create_guardrail=false`
  the flag only turns the app's check on; your guardrail must have the
  policy. Limits and cost: [Guardrail](../docs/guides/guardrail.md).
- The created guardrail follows `removal_destroy`: deleted in dev, retained
  otherwise; delete a retained one by hand
  (`aws bedrock delete-guardrail --guardrail-identifier <id> --region <bedrock_region>`)
  or the next deploy fails on the duplicate name.

### Well-Architected

The stacks apply least-privilege IAM (Bedrock model and inference-profile
ARNs, `neptune-db:connect`, domain-scoped `es:ESHttp*`), encryption in transit
and at rest, Graviton instances, a lifecycle on the checkpoint prefixes, S3
access logs (retained environments, [Teardown](#teardown)), Step Functions tracing and execution logs, and an SSL-only alarm
topic. Every container runs on a read-only root filesystem with every Linux
capability dropped. Production hardening is opt-in through the flags above. Validate with:

```bash
cdk synth -c enable_cdk_nag=true                       # dev
cdk synth -c enable_cdk_nag=true -c use_cmk=true \
  -c vpc_flow_logs=true -c neptune_instances=2 -c opensearch_count=2 \
  -c deletion_protection=true -c removal_destroy=false  # prod-hardened
```

Both report zero AwsSolutions findings and run in CI
(`iac/tests/test_app_nag.py` repeats them with a concrete account). Accepted
findings are documented in `iac/nag_suppressions.py`: `AwsSolutions-IAM5` is
suppressed per role for the listed wildcards only, so a new wildcard fails
synth. `bedrock:Rerank`, `bedrock:ListInferenceProfiles` and
`bedrock:ListFoundationModels` use
`Resource: "*"` by necessity (the Rerank API authorizes against another
resource shape than `InvokeModel`; the two lists have no resource scoping);
`InvokeModel` stays scoped.

## Cost drivers

No prices are listed; use the [AWS Pricing Calculator](https://calculator.aws/)
for your region and sizes. An idle environment still bills every hour for
its Neptune and OpenSearch instances, the interface endpoints (`private`)
or NAT gateways (`public`): set a budget, and tear `dev` down when it is
not in use. `-c monthly_budget_usd=<USD>` adds a monthly
[AWS Budgets](https://docs.aws.amazon.com/cost-management/latest/userguide/budgets-managing-costs.html)
cost budget to the orchestration stack ([Monthly budget](#monthly-budget));
without it the stacks create none. What scales each service's cost:

| Service | Cost grows with | Levers |
|---|---|---|
| Bedrock models | Tokens per ingestion (extraction per chunk, up to `max_rounds` gleaning calls, a report per community, optional claims) and per query | Fast tier for light roles, `aws.bedrock.ingestion_effort`, `processing.gleaning.max_rounds`, claims off, incremental indexing |
| Bedrock embeddings and rerank | Embedded text units, entities, relationships and reports; one rerank call per query | Incremental indexing, `search.reranking.top_k` |
| Neptune | Provisioned instance-hours × `neptune_instances`, or Serverless NCU-hours (never below `MIN` per instance, so an idle cluster still bills `MIN`); storage, I/O, backups | `neptune_instance` or `neptune_serverless_ncu` (a low `MIN` for an environment idle most of the day), `neptune_instances`, I/O-Optimized storage when I/O is above about 25% of the Neptune bill ([Neptune I/O-Optimized storage](../docs/operations.md#neptune-io-optimized-storage)), `backup_retention_days`, tear down dev |
| OpenSearch | Data node-hours × `opensearch_count`, three masters when above 1 (at the non-dev defaults the three `m6g.large` masters bill about as much per hour as the two `r6g.large` data nodes, or more), gp3 storage per node | `opensearch_instance`, `opensearch_master_instance`, `opensearch_count` |
| Fargate | vCPU, memory and disk above 20 GiB for the time tasks run | `fargate_cpu`, `fargate_memory`, `ingestion_ephemeral_storage_gib`, `ingestion_fargate_spot` (Spot price; an interruption repeats the interrupted stage), `fargate_cpu_architecture=arm64` (Graviton price) |
| Interface endpoints (`private`) | Six endpoints (one more each with tracing, with `observability_secret_arn` and with `sts_endpoint`) × `max_azs` per AZ-hour, plus data | `max_azs`, or a reused VPC's endpoints |
| NAT gateways (`public`) | One per AZ per hour, plus data | `max_azs`, or `private` mode |
| S3 | Checkpoints, corpus, access logs, noncurrent versions (the bucket is versioned) | 30-day expiry on `pipeline-runs/` (noncurrent versions there after 1 day, elsewhere after 30) |
| DynamoDB | On-demand: one projected query of the namespace per run and one record per processed document; point-in-time recovery | Fewer, larger runs |
| CloudWatch | Log ingestion and retention, alarms (about 30-45 by shape), dashboard; Container Insights metrics and performance logs (always on: per-task CPU and memory, which the task memory alarms read); custom EMF metrics, each a billed series per environment once a run emits it: about 100 from `run-ingestion --metrics-sink cloudwatch` (about 40 run outcomes, 13 stage durations, 4 usage metrics per model stage and 3 summed over them) and, from `run-rag`, each query metric once per environment and once per strategy queried | `vpc_flow_logs`, `flow_log_retention_days` |
| KMS | Keys per month and requests: the alarm-topic key always, the data key with `use_cmk` | `use_cmk` |
| Bedrock Guardrails | Text units (1,000 characters) per enabled policy of every screened query and answer; with `guardrail_contextual_grounding`, also the retrieved context sent with each answer (up to 100 text units) | `check_input` / `check_output` in the image config, `guardrail_contextual_grounding`, `search.token_manager` context budget |
| Step Functions | A few state transitions per run | — |
| CloudWatch traces (`enable_cloudwatch_tracing`) | Spans ingested by Transaction Search and indexed beyond the free 1% | `observability.sample_rate` in the image config, the indexing percentage |

### Monthly budget

`-c monthly_budget_usd=<USD>` (a whole number, at least 1) creates the
budget `<prefix>-monthly-cost`: the month's cost of the resources tagged
`env=<env_name>`, which the app puts on every resource it creates. It
notifies the alarm topic (and so `alarm_email`) when the actual cost passes
85% and 100% of the limit and when the forecast passes 100%, the alerts of
the Billing console's monthly cost budget template. The topic policy and
the topic's key policy let `budgets.amazonaws.com` publish, for budgets of
this account only. Unset, the stacks synthesize exactly as without the
key.

- Activate `env` as a user-defined cost-allocation tag once per payer
  account (Billing console, **Cost allocation tags**), or the budget
  matches nothing. Activation and cost data each take up to 24 hours, and
  a forecast needs about five weeks of usage.
- It counts every resource of the account tagged `env=<env_name>`, also
  one another project tagged so.
- Bedrock model calls carry no resource tag, so their cost is not in the
  budget (only calls through an application inference profile tagged
  `env=<env_name>` are): read it per run and per query from the `llm_cost_usd`
  and `cost_usd` records (the `<prefix>/spend-per-day` saved query,
  [Saved queries](../docs/operations.md#saved-log-queries)).

## After deploy

The commands assume the default `dev` environment, a shell in the repository
root, and the AWS CLI v2, Docker and `jq`. For another `env_name`, use its
stack names (`GraphRagProdStorage`) and prefix (`prod-graphrag`).

### 1. Read the stack outputs

```bash
REGION=<deploy region>
output() {
  aws cloudformation describe-stacks --region "$REGION" --stack-name "$1" \
    --query "Stacks[0].Outputs[?OutputKey=='$2'].OutputValue" --output text
}
STATE_MACHINE_ARN=$(output GraphRagOrchestration StateMachineArn)
CACHE_BUCKET=$(output GraphRagStorage CacheBucketName)
UKR__AWS__NEPTUNE__ENDPOINT=$(output GraphRagStorage NeptuneEndpoint)
UKR__AWS__OPENSEARCH__ENDPOINT=$(output GraphRagStorage OpenSearchEndpoint)
```

| Stack | Output | Value |
|---|---|---|
| `GraphRagStorage` | `NeptuneEndpoint`, `OpenSearchEndpoint` | Bare hostnames, the form `aws.neptune.endpoint` / `aws.opensearch.endpoint` expect |
| `GraphRagStorage` | `CacheBucketName`, `DocStatusTableName` | Cache bucket and doc-status table |
| `GraphRagOrchestration` | `StateMachineArn` | Ingestion state machine |
| `GraphRagSecurity` | `KmsKeyArn` | Shared CMK (`use_cmk=true` only) |
| `GraphRagGuardrail` | `GuardrailIdentifier`, `GuardrailVersion` | Created guardrail, in `bedrock_region` |
| `GraphRagCompute` | `QueryTaskDefinitionArn`, `QueryTaskRoleArn` | Read-only query task definition and its role |
| `GraphRagCompute` | `CollectorImageUri` | Collector image to pull once (tracing only) |

The tasks already receive the endpoints, bucket, table and regions as
environment variables; the outputs are for tools that run elsewhere in the VPC.

### 2. Build and push the app image

```bash
ACCOUNT=$(aws sts get-caller-identity --query Account --output text)
REGISTRY="$ACCOUNT.dkr.ecr.$REGION.amazonaws.com"
aws ecr get-login-password --region "$REGION" \
  | docker login --username AWS --password-stdin "$REGISTRY"
docker build --platform linux/amd64 -f docker/Dockerfile -t "$REGISTRY/graphrag-app:latest" .
docker push "$REGISTRY/graphrag-app:latest"
```

- With `-c fargate_cpu_architecture=arm64`, build with
  `--platform linux/arm64` instead, or for both platforms
  ([Graviton (arm64)](#graviton-arm64)). The platform must match the
  task's: an x86_64 image on an ARM64 task, or the reverse, stops at start
  with `exec format error`.

- Each build reinstalls the package from the copied source and fails
  unless the installed package is that source (uv's build cache keys the
  project's own wheel by its version, so a warm cache once put an earlier
  commit's code into the image). Before pushing, compare the digest it
  baked in with your checkout's: `docker run --rm --entrypoint cat
  "$REGISTRY/graphrag-app:latest" /app/.venv/unified-kg-rag-source.sha256`
  must print what `python3 scripts/package_digest.py` prints.

- Outside dev, push a unique version tag and deploy with
  `cdk deploy --all -c image_tag=<tag>`, so a pushed image cannot be swapped
  under the running task definition. Synth warns when an environment other
  than dev keeps `latest`. The repository is not made immutable for
  `latest` instead, because `latest` could then be pushed only once; the
  pinned tag makes the tags immutable.
- Extras: the image installs none by default (`run-eval`'s default
  evaluators are LLM-free); add `--build-arg UV_EXTRAS="--extra eval"` for
  the ragas judge on the query task. The core install reads `.md` / `.html`
  files (Markdown as written, HTML through the standard library's parser);
  add `--extra unstructured` for unstructured's richer
  parsers (the build then also installs the spaCy model `en_core_web_sm`
  the extra needs, which a task in the private VPC could not download:
  without it each such file waited 120 s and failed), `--extra docx` to
  read Word (`.docx`) files (skipped with a WARNING otherwise),
  `--extra otel` with `enable_cloudwatch_tracing`,
  `--extra ontology` for a `schema_source.kind: owl` config
  ([Ontology schema in the image](../docs/operations.md#ontology-schema-in-the-image)),
  and `--extra mcp` for an image that runs `run-mcp-server` on a host you
  add (the stack runs no server: [MCP server](../docs/guides/mcp.md#http-and-remote-deployment));
  several go in one argument (`"--extra otel --extra unstructured"`). The
  `local`, `cross-encoder` and `console` extras are for running on your own
  machine.
- The image bakes in the endpoint-free `docker/config.yaml` (it turns on
  `providers.doc_status.enabled`, so ingestion is incremental). The task
  injects the deployed values: `UKR__AWS__NEPTUNE__ENDPOINT` (the cluster
  endpoint for ingestion, the reader endpoint for the query task:
  [replica lag](../docs/operations.md#query-access-and-tenant-isolation)),
  `UKR__AWS__OPENSEARCH__ENDPOINT`, `UKR__AWS__S3__BUCKET_NAME`, `AWS_REGION`,
  `UKR__AWS__BEDROCK__REGION_NAME`, `UKR__LOGGING__LOG_FORMAT`,
  `UKR__INDEXING__OPENSEARCH__INDEX_SETTINGS__NUMBER_OF_REPLICAS` (1 on a
  multi-node domain, 0 on one node),
  `UKR__INDEXING__OPENSEARCH__LANGUAGE_ANALYZERS__KO`,
  `UKR__AWS__DYNAMODB__TABLE_NAME`,
  `UKR__AWS__DYNAMODB__CREATE_TABLE_IF_MISSING=false`,
  `UKR_METRICS_ENVIRONMENT` (`env_name`, the dimension the alarms watch) and,
  when set, `UKR__AWS__BEDROCK__GUARDRAIL__IDENTIFIER` and `__VERSION` and
  `UKR__INDEXING__METHODOLOGIES` (`methodologies`).
- Cache uploads use the bucket's default encryption, so with `use_cmk=true`
  objects are encrypted with the CMK.

### 3. Upload the corpus and start an ingestion run

```bash
aws s3 sync ./source "s3://$CACHE_BUCKET/corpus/" --region "$REGION"

# Run one ingestion at a time: check that none is in progress first.
aws stepfunctions list-executions --region "$REGION" \
  --state-machine-arn "$STATE_MACHINE_ARN" --status-filter RUNNING

EXECUTION_ARN=$(aws stepfunctions start-execution --region "$REGION" \
  --state-machine-arn "$STATE_MACHINE_ARN" \
  --input "{\"source_directory\":\"s3://$CACHE_BUCKET/corpus/\",\"pipeline_id\":\"run-001\"}" \
  --query executionArn --output text)

aws stepfunctions describe-execution --region "$REGION" \
  --execution-arn "$EXECUTION_ARN" --query status --output text
aws logs tail /graphrag/tasks --region "$REGION" --follow
```

- **Input.** Exactly two keys, passed as `UKR_SOURCE_DIRECTORY` /
  `UKR_PIPELINE_ID`. `source_directory` must be an `s3://` URI: the entrypoint
  (`docker/entrypoint.sh`) syncs it to the task's disk first. `pipeline_id`
  takes letters, digits, `.`, `_` and `-`, starting with a letter or digit,
  without `..`, up to 128 characters.
- **One spelling per corpus.** The entrypoint passes the URI, exactly as
  given, as the run's `document_parsing.source_scope`
  (`UKR__PROCESSING__DOCUMENT_PARSING__SOURCE_SCOPE`, which overrides the
  image config), and every document id is derived from it.
  `s3://bucket/corpus` and `s3://bucket/corpus/` sync the same files but
  give every document a different id, so switching between them indexes the
  whole corpus again under new ids. Keep the spelling of the first run (the
  examples above end in `/`). Ids are not normalized because that would
  change the ids of existing indexes.
- **Resume.** Start a new execution with the same input: the task skips the
  stages that completed. Checkpoints are uploaded after every stage and on
  SIGTERM (the container's stop timeout is 120 s; the stage's store writes
  stop at their next request), so a timed-out execution resumes at the stage
  that was running. Of the uploads, only the final one fails the run; a
  failed per-stage or on-stop upload only warns, and a stop after a lost
  lease skips it. A stopped task leaves its write lease expired (its last
  store requests may still land), so the resumed execution holds its first
  write until about 185 s after that lease expired, with a WARNING
  (`Took over the expired write lease ...`); the stopped task's log says
  until when. If the corpus changed in between, the resumed task runs
  again from document parsing (the corpus is part of every stage's cache
  key) as an incremental update of the current corpus. The CLI's integrity
  prompt does not apply: it checks the local checkpoint, which a new task
  downloads only after it.
- **Document paths.** The task reads the corpus from the directory the
  entrypoint syncs it to, `/tmp/graphrag-source`, so stored document
  paths, search results and citations name `/tmp/graphrag-source/<key>`,
  where `<key>` is the object's key under `source_directory`: the object
  is `<source_directory><key>`. The path is the same on every run, so
  document ids do not change between runs.
- **Buckets.** The task role reads and writes the cache bucket only
  (`-c corpus_bucket_name=<bucket>` for another corpus bucket). In `private`
  mode the gateway endpoints allow only this deployment's buckets, table and
  the ECR layer bucket. The 30-day expiry applies only to `pipeline-runs/`:
  do not put the corpus under it, since an expired source file looks deleted
  to the next incremental run
  ([Keep the corpus in place](../docs/guides/incremental.md#keep-the-corpus-in-place)).
- **One run at a time.** The state machine does not stop a second execution;
  the doc-status registry's write lease stops the second run with
  `NamespaceLeaseError` once it has synced the corpus, before it downloads its
  checkpoint, reads the stores or writes anything
  ([Concurrent runs](../docs/operations.md#concurrent-runs)).

### 4. Query from inside the VPC

Both stores accept connections only from inside the VPC, so run `run-rag` as a
one-off task of the read-only query task definition, in the subnets and
security group the state machine uses:

```bash
DEFINITION=$(aws stepfunctions describe-state-machine --region "$REGION" \
  --state-machine-arn "$STATE_MACHINE_ARN" --query definition --output text)
INGEST=$(echo "$DEFINITION" | jq '.States.Ingest.Parameters')
CLUSTER=$(echo "$INGEST" | jq -r '.Cluster')
TASK_DEFINITION=$(output GraphRagCompute QueryTaskDefinitionArn)
SUBNETS=$(echo "$INGEST" | jq -r '.NetworkConfiguration.AwsvpcConfiguration.Subnets | join(",")')
SECURITY_GROUPS=$(echo "$INGEST" | jq -r '.NetworkConfiguration.AwsvpcConfiguration.SecurityGroups | join(",")')

TASK_ARN=$(aws ecs run-task --region "$REGION" --cluster "$CLUSTER" \
  --launch-type FARGATE --task-definition "$TASK_DEFINITION" --propagate-tags TASK_DEFINITION \
  --network-configuration "awsvpcConfiguration={subnets=[$SUBNETS],securityGroups=[$SECURITY_GROUPS],assignPublicIp=DISABLED}" \
  --overrides '{"containerOverrides":[{"name":"app","command":["run-rag","--config-path","/app/config.yaml","--query","What are the main themes?","--search-strategy","global"]}]}' \
  --query 'tasks[0].taskArn' --output text)

aws ecs wait tasks-stopped --region "$REGION" --cluster "$CLUSTER" --tasks "$TASK_ARN"
aws logs tail /graphrag/tasks --region "$REGION" --since 30m
```

The override must name the CLI (`run-rag ...`); the answer is in the task's
log stream (`app/app/<task id>`). `--propagate-tags TASK_DEFINITION` gives the
task the deployment's tags (`project`, `cost-center`, `owner`), so its Fargate
cost is allocated with the stack's (the caller then also needs
`ecs:TagResource` on the task, as the state machine role has for ingestion). The query role cannot write or delete in
either store and has no DynamoDB access; do not run queries with the
ingestion task definition. Add `"--metrics-sink","cloudwatch"` to the command
to publish the query's latency, which the `QueryLatencyHigh` alarm and the
dashboard read. `--suffix` selects a corpus by name only, so a
serving layer must set it from the authenticated caller
([Query access and tenant isolation](../docs/operations.md#query-access-and-tenant-isolation)).

### 5. Evaluate from inside the VPC

`run-eval` runs the same way (the dataset format, comparisons and gates:
[Evaluation](../docs/guides/evaluate.md)). The task's disk is discarded on exit, so pass
`s3://` paths for the dataset and the results, under the cache bucket's
`eval/` prefix (the only prefix the query role reads and writes). Reuse the
variables from step 4:

```bash
aws s3 cp ./eval_data.json "s3://$CACHE_BUCKET/eval/eval_data.json" --region "$REGION"

OVERRIDES=$(jq -nc \
  --arg data "s3://$CACHE_BUCKET/eval/eval_data.json" \
  --arg out "s3://$CACHE_BUCKET/eval/results/run-001/" \
  '{containerOverrides:[{name:"app",command:["run-eval","--config-path","/app/config.yaml","--data-path",$data,"--output-directory",$out,"--search-strategy","auto"]}]}')

TASK_ARN=$(aws ecs run-task --region "$REGION" --cluster "$CLUSTER" \
  --launch-type FARGATE --task-definition "$TASK_DEFINITION" --propagate-tags TASK_DEFINITION \
  --network-configuration "awsvpcConfiguration={subnets=[$SUBNETS],securityGroups=[$SECURITY_GROUPS],assignPublicIp=DISABLED}" \
  --overrides "$OVERRIDES" \
  --query 'tasks[0].taskArn' --output text)

aws ecs wait tasks-stopped --region "$REGION" --cluster "$CLUSTER" --tasks "$TASK_ARN"
aws ecs describe-tasks --region "$REGION" --cluster "$CLUSTER" --tasks "$TASK_ARN" \
  --query "tasks[0].containers[?name=='app'].exitCode | [0]" --output text
aws s3 ls "s3://$CACHE_BUCKET/eval/results/run-001/" --region "$REGION"
```

The container's exit code is `run-eval`'s: `1` when the failure budget is
exceeded, the dataset cannot be downloaded or a result fails to upload; `2`
for a usage or configuration error; `143` when the task is stopped (the
finished runs' results are still uploaded). See
[exit codes](../docs/reference/exit-codes-and-json.md); what
the result files hold: [Evaluation output](../docs/reference/evaluation-output.md).

## CloudWatch tracing (optional)

CloudWatch accepts OTLP traces at `https://xray.<region>.amazonaws.com/v1/traces`
signed with SigV4. The app's exporter does not sign requests, so
`-c enable_cloudwatch_tracing=true` adds an AWS Distro for OpenTelemetry (ADOT)
collector sidecar that signs them with the task role and forwards them. The
app exports its spans (stages, queries, retrieval, rerank, model calls with
token usage) to the collector on `127.0.0.1:4318`; prompt and completion text
is not recorded (`observability.capture_content` stays `false`).

1. **Turn on Transaction Search** once per account and region; the traces
   endpoint rejects spans until it is on. It is an account-wide setting that
   moves all X-Ray span ingestion in the region to CloudWatch Logs (the
   `aws/spans` log group, billed as log ingestion) and indexes 1% of spans as
   trace summaries for free, so check it first; another workload may rely on
   the current destination:

   ```bash
   aws xray get-trace-segment-destination --region "$REGION"
   ```

   `"Destination": "CloudWatchLogs", "Status": "ACTIVE"` means it is on.
   Otherwise turn it on in the CloudWatch console (**Application Signals,
   Transaction Search, Enable Transaction Search**), which also sets up the
   log-group resource policy X-Ray needs, or follow the
   [Transaction Search guide](https://docs.aws.amazon.com/AmazonCloudWatch/latest/monitoring/Enable-TransactionSearch.html).
   Spans can take 10 minutes to become searchable. To turn it off, run
   `aws xray update-trace-segment-destination --destination XRay`, then delete
   the resource policy and the `aws/spans` and `/aws/application-signals/data`
   log groups yourself if nothing else uses them.
2. **Build the image with the `otel` extra** (step 2 of
   [After deploy](#2-build-and-push-the-app-image)); without it the run fails
   at start-up with `observability.enabled is true but OpenTelemetry is not installed`.
3. **Deploy** with `cdk deploy --all -c enable_cloudwatch_tracing=true`, and
   keep the flag on every later deploy (or in `cdk.json`), or the next deploy
   removes the sidecar.
4. **Pull the collector image once** from a workstation before the first run.
   The image comes through an ECR pull-through cache whose first pull may need
   an internet route (the `private` data plane reaches ECR only through an
   interface endpoint), and ECS fails a task that cannot pull any of its
   images. Repeat after an upgrade that changes the pinned digest; outside
   `dev`, use the environment's stack name.

   ```bash
   REGION=<deploy region>
   COLLECTOR_IMAGE=$(aws cloudformation describe-stacks --region "$REGION" \
     --stack-name GraphRagCompute \
     --query "Stacks[0].Outputs[?OutputKey=='CollectorImageUri'].OutputValue" \
     --output text)
   aws ecr get-login-password --region "$REGION" \
     | docker login --username AWS --password-stdin "${COLLECTOR_IMAGE%%/*}"
   docker pull --platform linux/amd64 "$COLLECTOR_IMAGE"
   ```

What the option changes:

- **Task definition**: a non-essential `otel-collector` container (ADOT
  collector `v0.52.0`, pinned by digest in `compute_stack.py`), so a collector
  that crashes or cannot export loses traces but never stops a run (an image
  ECS cannot pull does). The `app` container starts after it with
  `UKR__OBSERVABILITY__ENABLED=true`, `UKR__OBSERVABILITY__BACKEND=otlp`,
  `OTEL_EXPORTER_OTLP_ENDPOINT=http://127.0.0.1:4318` and
  `OTEL_RESOURCE_ATTRIBUTES=deployment.environment=<env_name>`. The collector
  logs under the `otel-collector/` stream prefix.
- **Image source**: an ECR pull-through cache rule for ECR Public (prefix
  `<prefix>-ecr-public`), because the `private` data plane cannot reach
  `public.ecr.aws`; `cdk destroy` removes the rule but not the cached
  repository.
- **IAM**: `xray:PutTraceSegments` on the task role, the one action the OTLP
  traces endpoint authorizes (`xray:PutSpans` alone gets a 403), and pull and
  import rights on the cached repository for the execution role.
- **Network**: in `private` mode an `xray` interface endpoint; a reused
  private VPC must provide it.

**Where to look.** Run an ingestion or a query, then open the CloudWatch
console, **Application Signals, Transaction Search**, and filter on the
service `unified-kg-rag`. Each ingestion run is one `kg_rag.ingestion.run`
trace and each `run-rag` query one `kg_rag.query` trace, with the children
listed in the [trace shape](../docs/reference/telemetry.md#trace-shape). A `run-eval` run is one
`kg_rag.batch` trace: its queries are `kg_rag.query` children of that root, so
the list shows the batch, not each query; each evaluator (and
`--pairwise-judge`) adds one `kg_rag.evaluate` trace holding its judge model
calls. The spans are also in the `aws/spans` log
group, for Logs Insights (if a field comes back empty, run
`fields @message | limit 5` first to see the exact field paths):

```text
fields @timestamp, name, durationNano, attributes.gen_ai.usage.input_tokens, traceId
| filter resource.attributes.service.name = "unified-kg-rag"
| sort @timestamp desc
| limit 50
```

If no trace arrives, read the `otel-collector/` log streams of the task log
group (`/<prefix>/tasks`): a `403` means a missing X-Ray permission or the
wrong SigV4 service, a rejection naming the destination means Transaction
Search is off, and a connection timeout in `private` mode means the `xray`
interface endpoint is missing (a reused VPC must provide it). A collector
that crashes or cannot export never fails the run, since its container is not
essential; a collector image ECS cannot pull does (`CannotPullContainerError`
in the stopped task's reason), so pull it once as in step 4.

**Cost.** Transaction Search bills spans as CloudWatch Logs ingestion and
storage in `aws/spans`, and charges for indexed spans above the free 1%. An
ingestion run emits a span per stage, batch and model call, so a large corpus
produces many spans: lower `observability.sample_rate` in the image config to
sample root traces, and keep the indexing percentage at 1% unless you search
trace summaries. The `xray` interface endpoint (private mode) bills per
AZ-hour like the others.

The collector configuration for a deployment without these stacks is in
[Observability: CloudWatch without the CDK stacks](../docs/guides/observability.md#cloudwatch-without-the-cdk-stacks),
and Bedrock model invocation logging, the account-level audit record of every
model call, in
[Observability: Account-level backstop](../docs/guides/observability.md#account-level-backstop-bedrock-model-invocation-logging).
