# Operator Runbook

Tasks an operator runs against an existing deployment, and what to do when a
run or a query fails. Every configuration key is in the
[Configuration Reference](./reference/configuration.md) (how the configuration loads:
[Configuration](./guides/configure.md#how-configuration-is-loaded)); the deployed stack and its
commands are in [`iac/README.md`](../iac/README.md#after-deploy).

| I want to | Go to |
|---|---|
| Check a deployment before the first run | [Before a run](#before-a-run) |
| Size the ingestion task and estimate a run's time | [Capacity sizing](#capacity-sizing) |
| Resume, recompute or rebuild an ingestion | [Re-ingest](#re-ingest) |
| Run a reset or answer a confirmation on a deployed stack | [Run a one-off ingestion task](#run-a-one-off-ingestion-task) |
| Build only some methodologies (LightRAG-only, a RAPTOR tree), add or remove one, delete a summary tree | [Methodology profiles on the CDK stack](#methodology-profiles-on-the-cdk-stack) |
| Keep a corpus up to date | [Incremental indexing](./guides/incremental.md) (the rules), [Incremental runs](#incremental-runs) |
| Recover a run that stopped | [Interrupted runs](#interrupted-runs) |
| Find out why a document is `FAILED` or `QUARANTINED` | [Failed documents](#failed-documents), [Quarantined documents](#quarantined-documents) |
| Run two ingestions, or understand `NamespaceLeaseError` | [Concurrent runs](#concurrent-runs) |
| Act on a CloudWatch alarm | [Alarms](#alarms) |
| Restore the stores | [Backup and restore](#backup-and-restore) |
| Upgrade the OpenSearch engine version | [Upgrading OpenSearch](#upgrading-opensearch) |
| Upgrade the library and the deployed image | [Upgrading the library](#upgrading-the-library) |
| Upgrade Neptune to a new major version, or move the maintenance windows | [Upgrading Neptune](#upgrading-neptune), [Maintenance windows](#maintenance-windows) |
| Analyze Korean with Nori instead of `cjk` | [Korean with Nori](#korean-with-nori) |
| Switch Neptune to I/O-Optimized storage | [Neptune I/O-Optimized storage](#neptune-io-optimized-storage) |
| Look Neptune vertices up by custom vertex ids | [Custom Neptune vertex ids](#custom-neptune-vertex-ids) |
| Cut the vector memory of a large corpus | [On-disk vector storage](#on-disk-vector-storage) |
| Ship an OWL/RDFS ontology schema in the image, or a schema in S3 | [Ontology schema in the image](#ontology-schema-in-the-image), [Schema sources in S3](#schema-sources-in-s3) |
| Ship a seed graph (a knowledge graph to merge), or reset a namespace that holds one | [Seed graphs in the image or S3](#seed-graphs-in-the-image-or-s3) |
| Tune how long a query may take, or act on `QueryTimeoutError` | [Query deadlines and model timeouts](#query-deadlines-and-model-timeouts) |
| Give a serving layer query access, or isolate tenants | [Query access and tenant isolation](#query-access-and-tenant-isolation) |
| Turn on tracing (Jaeger, Langfuse, Phoenix, CloudWatch) | [Observability](./guides/observability.md) |
| Look up an error message | [Troubleshooting](./troubleshooting.md) |

## Before a run

1. **Region and credentials.** `aws.region_name` in the config file wins;
   `AWS_REGION` fills it only when the file leaves it unset, and
   `UKR__AWS__REGION_NAME` overrides it (Bedrock follows it while
   `aws.bedrock.region_name` is unset). Check with
   `env | grep -E '^(AWS_REGION|UKR__AWS__)'` and `aws sts get-caller-identity`.
2. **Models.** The [required models](./getting-started/aws.md#required-models) are
   enabled in the Bedrock region.
3. **Endpoints** are set ([Start-up endpoint check](#start-up-endpoint-check)).
4. **No other ingestion runs** against the same stores
   ([Concurrent runs](#concurrent-runs)). On the CDK stack:
   `aws stepfunctions list-executions --state-machine-arn <arn> --status-filter RUNNING`.

### Capacity sizing

Peak memory of the ingestion task grows linearly with the text units of a
run, and with the entities and relationships their extraction returns.
Plan for about 200-500 KiB of task memory per text unit on top of about
0.2 GiB, and about 11 KiB of stage cache per unit: an estimate, not a
measurement. Builds with fake models measured 42 KiB a unit of about 200
characters at 2-3 raw entities and relationships a unit, 136 KiB a unit of
about 550 characters at about 4, 190 KiB at about 10 and 470 KiB at
about 77 (6-20 KiB a raw item), and a real model extracted about 27 a unit
from MuSiQue paragraphs
([Defaults and evidence: Ingestion memory and run time](./concepts/defaults-and-evidence.md#ingestion-memory-and-run-time)).
Ingest a sample first and read its task's peak memory in Container
Insights (the `IngestionTaskMemory` alarm fires at 90%) before a large run:

| `fargate_memory` | Text units per run (estimate) |
|---|---|
| 8192 (default) | about 16,000-40,000 |
| 16384 | about 33,000-80,000 |
| 30720 | about 60,000-150,000 |

The memory per unit grows with what extraction returns for it, so the
table holds for the entities and relationships a real model finds in a
unit, not for a corpus that extracts densely. A dense build peaked at about
470 KiB per short unit, the top of the plan: about 6 KiB per raw
extracted entity or relationship
([Defaults and evidence](./concepts/defaults-and-evidence.md#ingestion-memory-and-run-time)).
For a corpus of many named entities per unit (catalogues, tables, logs),
ingest a sample of it first and size `fargate_memory` from the sample's
peak (`IngestionTaskMemory`, Container Insights).

The peak of a full build is often its last step, the visualization export
(`graph.visualization.export_data`), which reads the whole stored graph
beside the run's own items: 2.3 to 3.6 GB for a build of 10,000 passages with
fake models and the embedded stores. The plan above includes it. Turn it off
if you render no graph; `run-visualization` can build the file later.

The `raptor` summary tree is built over every stored text unit, not only
the run's: about 50 KiB per text unit of one tree at its peak for units of
4,800 characters (1,024 dimensions; `indexing.summary_tree.max_leaves_in_memory`,
100,000, about 5 GiB, bounds it). Short units need much less: a
`raptor`-only run over 50,000 MuSiQue paragraphs (about 500 characters
each, 9,294 summaries) peaked at 1,361 MiB of task memory in all, about
21 KiB a unit end to end, on the default 2 vCPU and 8 GiB.

Keep a margin: the `IngestionTaskMemory` alarm fires at 90%, and a task over
its memory is killed with the running stage lost. A larger corpus can also
be ingested in several incremental runs, each within the budget. The task's
disk (`ingestion_ephemeral_storage_gib`) holds the synced corpus, the parsed
documents and the stage cache: about twice the corpus plus the cache
(`IngestionTaskEphemeralStorage` fires at 90%).

Neptune: keep a burstable instance (`neptune_instance=db.t4g.medium`) for a
light dev stack only. Under parallel ingestion it runs out of CPU credits:
eight ingestions and a bulk graph load at once held one at 99% CPU for 40
minutes with a credit balance of 0, and their relationship writes stalled
for more than 35 minutes. Ingest on a memory-optimized instance (`db.r6g.large`, the
default, or larger); `NeptuneHighCpu` fires on the sustained load.

With `raptor` selected, the `summary_tree` stage reads every text unit of a
tree into memory with its vector and text: the whole namespace (or one
`partition_by` value), not the run's delta, so an incremental run of a few
documents into a large namespace needs the memory of the whole tree. Size
`fargate_memory` for the largest tree on top of the run's own peak; the stage
refuses a tree over `indexing.summary_tree.max_leaves_in_memory` (split it with
`partition_by` or `scope: document`,
[A RAPTOR summary tree](./guides/ingest.md#a-raptor-summary-tree-opt-in)).

Run time is dominated by model calls, which run `processing.max_concurrency`
(default 40) at a time:

```text
time ~ calls x average call latency / max_concurrency + about 8 ms per unit
calls ~ units x (1 extraction + gleaning rounds that add something + 1 claim
        extraction, when claims are on) + 1 report per community
        + 1 summary per 5-6 text units of each summary tree the run rebuilds
          (raptor; a cluster whose children are unchanged reuses its summary)
```

A [methodology profile](#methodology-profiles-on-the-cdk-stack) drops terms:
without `graphrag` there are no reports, and `raptor` alone makes only the
summary calls (with claims off, the default: claims bring back extraction).

The 8 ms per unit is the rest of the pipeline (parsing, resolution,
community detection, indexing) on the embedded stores
([evidence](./concepts/defaults-and-evidence.md#ingestion-memory-and-run-time));
Neptune and OpenSearch writes over the network add to it. With a
call latency of 10 s and 40 calls in flight, 50,000 units with one
gleaning round and no claims take about 50,000 x 2 x 10 / 40 s, roughly 7
hours: above the default `sfn_timeout_hours` (6), so raise it or split the
run. `BedrockThrottling` means the account's quota, not `max_concurrency`,
is the limit; the stage durations on the dashboard show where a run spends
its time.

## Routine operations

### Re-ingest

| Goal | How | Stage cache | Stores and registry |
|---|---|---|---|
| Finish an interrupted run | Re-run with the same `--pipeline-id` (CDK: a new execution with the same `pipeline_id`); it resumes at the first failed or incomplete stage, or at `--resume-from-stage <stage>` | Reused | Written by the stages that run |
| Recompute every stage | `--force-rebuild` | Ignored and rewritten | Written as usual (incremental when enabled) |
| Rebuild the stores | `indexing.reset: true` for one run | Unchanged | Rebuilt without going offline; the namespace's other records are deleted at the end ([Design §5.2](./design/incremental.md#52-full-rebuild-indexingreset)) |

Use `indexing.reset: true` (plus `--force-rebuild` if stage outputs must
change too) after changing what is baked into the stored data: the embedding
model or `models.embedding.dimension`, `processing.translation.source_language`
or the language analyzers, or a built-in prompt template (code), and when a
[rebuild signal](./guides/incremental.md#rebuild-signals) recommends one.
Other extraction settings need no reset: the next incremental run re-extracts
the affected documents and logs how many
([Incremental indexing: Workflows](./guides/incremental.md#workflows)). What a
reset reuses, what queries see during one, and a reset that failed, stopped or
runs again: [Incremental indexing: Rebuild](./guides/incremental.md#rebuild-indexingreset).
**Set `indexing.reset` back to `false` afterwards**, or every run rebuilds.

### Incremental runs

With `providers.doc_status.enabled: true` (the container image sets it), each
run indexes only new and changed documents and removes what only a missing
file stated. The rules a user needs are in
[Incremental indexing](./guides/incremental.md): keeping the corpus in place,
moving it, mass deletions, the rebuild signals and when to reset. On a
deployed stack:

- **A run stopped for a mass deletion** (`This run deletes N of the M
  documents ...`, exit 1, before any write;
  [Mass deletions](./guides/incremental.md#mass-deletions)): check the
  corpus sync, its S3 prefix and the volume. When the files are really gone,
  re-run once with `UKR_CONFIRM_DELETIONS=1` as an environment override
  ([Run a one-off ingestion task](#run-a-one-off-ingestion-task)).
- **Rebuild signals** (`community_rebuild_recommended`,
  `community_growth_ratio`, `runs_since_clustering`) are on the dashboard; no
  [alarm](#alarms) watches them. The state machine passes only the source
  directory and pipeline id, so run the reset they recommend
  ([When to reset](./guides/incremental.md#when-to-reset)) as a one-off task
  with `UKR__INDEXING__RESET=true`
  ([Run a one-off ingestion task](#run-a-one-off-ingestion-task)).

**Registry unreadable** (missing table, denied access, lasting throttling):
`document_loading` fails with `DocStatusRegistryError` naming the table and
cause, rather than reindexing everything. Fix the registry and re-run with the
same `--pipeline-id`, or set `providers.doc_status.enabled: false`.

### Run a one-off ingestion task

The Step Functions pipeline passes only the source directory and the
pipeline id, so a run that needs another setting (a reset, an answer to a
confirmation question) runs as a one-off task of the ingestion task
definition (`.States.Ingest.Parameters.TaskDefinition`), in the cluster,
subnets and security group of the query example in
[`iac/README.md`](../iac/README.md#4-query-from-inside-the-vpc). Keep the
state machine's command (the image's own command only prints the help) and
pass the settings as environment overrides, so the config in the image
stays as it is. A reset of the corpus under `<prefix>/`:

```json
{"containerOverrides": [{"name": "app",
  "command": ["run-ingestion", "--config-path", "/app/config.yaml",
              "--metrics-sink", "cloudwatch", "--s3-sync",
              "--s3-bucket-name", "<cache bucket>"],
  "environment": [{"name": "UKR__INDEXING__RESET", "value": "true"},
                  {"name": "UKR_CONFIRM_RESET", "value": "1"},
                  {"name": "UKR_CONFIRM_DELETIONS", "value": "1"},
                  {"name": "UKR_SOURCE_DIRECTORY", "value": "s3://<corpus bucket>/<prefix>/"},
                  {"name": "UKR_PIPELINE_ID", "value": "reset-001"}]}]}
```

Each answer covers one question; keep only the ones the run asks:

- `UKR__INDEXING__RESET=true`: the reset ([Re-ingest](#re-ingest)). Any
  other `UKR__...` variable overrides its configuration key the same way.
- `UKR_CONFIRM_RESET=1`: a reset when another source scope holds
  documents in the namespace (another corpus folder's, or a seed graph's)
  or the corpus is seeds alone, and an empty-corpus seed build with the
  registry off ([Seed graphs in the image or S3](#seed-graphs-in-the-image-or-s3)).
- `UKR_CONFIRM_DELETIONS=1`: an incremental run, without the reset, that
  deletes more than `indexing.max_deletion_share` of its scope's documents
  ([Mass deletions](./guides/incremental.md#mass-deletions)); for that
  re-run drop the two reset lines. A reset is never checked for mass
  deletions, so with the reset on it changes nothing.

Neither confirmation answers a resume's integrity check (`--yes` does); a reset run
asks none.

An override lasts one task. The next state-machine run starts from the task
definition's environment and the image config again, so a setting every run
must keep, such as `indexing.methodologies`, belongs in the image config or a
CDK context key ([Methodology profiles on the CDK stack](#methodology-profiles-on-the-cdk-stack)):
a one-off run that added a methodology is undone by the next state-machine run,
which records the added artifacts gone (a run with no document change too).

### Methodology profiles on the CDK stack

`indexing.methodologies` ([Methodology profiles](./guides/ingest.md#methodology-profiles))
is read by both tasks: ingestion builds what it names, and a query of a
namespace without a build record (one ingested before profiles) takes the
namespace to hold what it builds. Set it for the deployment, in one of two
places:

- The `methodologies` context key (`-c methodologies=lightrag,raptor`,
  [`iac/README.md`](../iac/README.md#configuration-cdkjson-context---c-keyvalue)):
  `UKR__INDEXING__METHODOLOGIES` on the ingestion and the query task
  definitions. Synth refuses an unknown name; unset, the image config
  decides.
- `indexing.methodologies` in `docker/config.yaml`, baked into the image
  ([Shipping configuration](#shipping-configuration-to-the-deployed-tasks)).
  The context key overrides it.

Then deploy and start runs as usual:

- **Adding a methodology.** The next execution builds what it adds. Adding
  `graphrag`, `lightrag` or `hipporag` to a namespace that lacks their
  artifacts rebuilds the namespace once (a WARNING says so), and is refused
  (exit 2, nothing written) when the namespace holds another source scope
  ([Methodology profiles](./guides/ingest.md#methodology-profiles)), and so
  does turning claim extraction on for a namespace without claims. Adding
  `raptor` builds only the summary tree, from the stored text units, an
  unchanged corpus included: plan for its calls and memory
  ([Capacity sizing](#capacity-sizing)).
- **Queries.** `run-rag` and `run-eval` tasks of the query task definition
  see the same profile. A strategy whose methodology the namespace does not
  hold exits 2 (`MethodologyNotIndexedError`) before any model call
  (`run-eval` checks every strategy it compares, or each query's own,
  before its first answer), and `auto` routes only among the held ones.
- **Removing a methodology.** The next run of the namespace records its
  artifacts gone, one with no document change too, and its strategies are
  refused from then on. While the namespace also holds another source
  scope's documents, the run is refused instead (exit 2, nothing written),
  naming them ([Methodology profiles](./guides/ingest.md#methodology-profiles)), and so
  is one that turns report generation or claim extraction off for a
  namespace that holds reports or claims; for `raptor` alone the refusal
  says adding it back needs no rebuild. Nothing is
  deleted: a [one-off](#run-a-one-off-ingestion-task) run with
  `UKR__INDEXING__RESET=true` empties the community-reports index and drops
  the community vertices.
- **Deleting a summary tree** no methodology reads any more (after a run that
  wrote the namespace without `raptor`): the tree is one index behind the
  alias `<summary_nodes_index_prefix>-<namespace>[-<additional_suffix>]`
  (default `graphrag-summary-nodes-default`), and its record lives in that
  index's metadata. From inside the VPC, with credentials as in
  [OpenSearch replicas](#opensearch-replicas) whose IAM policy allows
  `es:ESHttpDelete` on the domain, read the index the alias names, then
  delete that index (the alias goes with it):

  ```bash
  curl "https://<OpenSearch endpoint>/_alias/graphrag-summary-nodes-<namespace>" \
    --aws-sigv4 "aws:amz:<region>:es" --user "$AWS_ACCESS_KEY_ID:$AWS_SECRET_ACCESS_KEY" \
    -H "x-amz-security-token: $AWS_SESSION_TOKEN"
  curl -X DELETE "https://<OpenSearch endpoint>/<index the alias names>" \
    --aws-sigv4 "aws:amz:<region>:es" --user "$AWS_ACCESS_KEY_ID:$AWS_SECRET_ACCESS_KEY" \
    -H "x-amz-security-token: $AWS_SESSION_TOKEN"
  ```

  The container image has no `curl`. In a task of the ingestion task
  definition (its role may delete; the query role may not), sign the same
  two requests with botocore, which the image has:

  ```bash
  ALIAS=graphrag-summary-nodes-<namespace> python - <<'PY'
  import json, os, urllib.request
  import boto3
  from botocore.auth import SigV4Auth
  from botocore.awsrequest import AWSRequest

  host = os.environ["UKR__AWS__OPENSEARCH__ENDPOINT"]
  session = boto3.Session()
  credentials = session.get_credentials().get_frozen_credentials()

  def call(method, path):
      request = AWSRequest(method=method, url=f"https://{host}{path}")
      SigV4Auth(credentials, "es", session.region_name).add_auth(request)
      sent = urllib.request.Request(
          request.url, method=method, headers=dict(request.headers)
      )
      with urllib.request.urlopen(sent, timeout=60) as response:
          return json.load(response)

  for index in call("GET", f"/_alias/{os.environ['ALIAS']}"):
      print(index, call("DELETE", f"/{index}"))
  PY
  ```

  With `raptor` still selected the next run builds the tree again.
- **A partial tree.** A summary whose call failed moves its children up a
  level and the run succeeds; the next run builds it again. The dashboard's
  "Summary tree (EMF)" widget plots `total_tree_summaries_failed` and, with
  `indexing.summary_tree.refresh: on_reset`, `total_tree_uncovered_leaves`
  (text units no summary covers until a reset); no alarm watches them.

### Caches and prefixes

| Cache | Location | Notes |
|---|---|---|
| Stage checkpoints (local) | `<--cache-directory>/<pipeline_id>/` (default `cache/`) | Reused on resume |
| Stage checkpoints (S3) | `s3://<bucket>/<--s3-prefix>/<pipeline_id>/` (default `pipeline-runs`) | With `--s3-sync`: uploaded after every stage and on SIGTERM, so a fresh task resumes from it. A failed download or final upload fails the run with `CacheSyncError`; a failed per-stage or on-stop upload only warns (the next upload retries it), and a stop after a lost lease skips the upload. Expired by the bucket lifecycle, not `cache.ttl_seconds` |
| LLM response cache | `<stage checkpoint dir>/llm-cache/` | Reused by a re-run with the same pipeline id; `cache.llm_responses.enabled: false` turns it off, `--force-rebuild` ignores it |
| Extraction store | `graphrag-extraction-records-<namespace>` (`indexing.opensearch.extraction_records_index_prefix`) | Per-chunk extraction results and the intelligent chunker's per-pre-chunk boundary answers, reused by later runs while a stored text unit names them, the community report answers of full builds and of reports written again, kept while a stored report names them (a removal and a full build drop the others), the notes a removal (`pending-strip`, `stripped-summaries`, `outdated-reports`, `removed-records`) or a commit (`pending-commit`) keeps until it finished, which a resumed run needs, and the item writes a store rejected (`pending-writes`), kept until a later run wrote them. `clear` and `--force-rebuild` keep it; to drop it, delete the index only after a run that succeeded and noted no failed writes (no `noted for the next run` WARNING), or run `indexing.reset: true` next |
| Visualization data | `<cache directory>/<pipeline_id>/visualization/` unless `graph.visualization.outputs_directory` is set | Synced with the stage cache (`.json` only); rendered by [`run-visualization`](./guides/visualize.md) |

The CDK bucket expires `pipeline-runs/` after 30 days: keep the corpus under another prefix (`corpus/`), since an expired file
looks deleted. The bucket is versioned: an overwritten or deleted object
keeps its earlier version for 30 days (under `pipeline-runs/`, which every
stage overwrites, for 1 day). A `--s3-prefix` other than `pipeline-runs`
gets neither the expiry nor the 1-day rule. Check a reused bucket's own
lifecycle rules and versioning.

To delete a document completely, remove it and re-run: its text leaves the
stores in that run, the kept model answers included. What stays, and until
when:

- a report the run could not write again (flagged `outdated`), with its
  answer: until a later run writes it;
- what the run does not build (reports and their answers without `graphrag`,
  claim records with claims off): until a full build that builds it;
- the records of a document that only stopped runs had read: until a full
  build;
- the local checkpoint directories and LLM response caches of earlier runs:
  until you delete them; the S3 checkpoints: until the expiry above;
- an index generation a reset replaced while OpenSearch Service took its
  hourly snapshot, which refuses the deletion (a WARNING names the index; no
  query reads it): until the next run of the namespace;
- the stores' [backups](#backup-and-restore): until their window ends.

OpenSearch shards: each namespace holds up to 7 single-shard indices (14
with the replica a multi-node domain sets), and a reset rebuild holds the
old and new generation at once, so plan for twice that per namespace. AWS
recommends at most 25 shards per GiB of Java heap (half the node's memory,
at most 32 GiB) per data node, which `OpenSearchShardsHigh` watches:

| Domain | Shard budget | Namespaces (rebuilds included) |
|---|---|---|
| 1 x `r6g.large.search` (dev default, 8 GiB heap) | 200 | about 14 |
| 2 x `r6g.large.search` (non-dev default, with replicas) | 400 | about 14 |
| 2 x `r6g.xlarge.search` (16 GiB heap each) | 800 | about 28 |

The app checks only the domain's hard `max_shards_per_node` limit when it
creates an index, so stay under the budget by deleting namespaces no longer
queried (or by sharing one namespace through scopes,
[Scopes and namespaces](./concepts/scopes-and-namespaces.md)).

### OpenSearch replicas

On the CDK stack a multi-node domain (`opensearch_count` > 1) gets one replica
per index and a single-node domain none, through
`UKR__INDEXING__OPENSEARCH__INDEX_SETTINGS__NUMBER_OF_REPLICAS`, applied when
an index is created. Set older indices once from inside the VPC:

```bash
curl -X PUT "https://<OpenSearch endpoint>/_all/_settings" \
  --aws-sigv4 "aws:amz:<region>:es" --user "$AWS_ACCESS_KEY_ID:$AWS_SECRET_ACCESS_KEY" \
  -H "x-amz-security-token: $AWS_SESSION_TOKEN" \
  -H 'Content-Type: application/json' -d '{"index": {"number_of_replicas": 1}}'
```

### Backup and restore

The stores refer to each other (the registry lists each document's text
units, which the graph and index artifacts cite), so restore them to one
common point or not at all. The corpus in S3 is the source of truth.

| Store | Backup | Window |
|---|---|---|
| Neptune | Automated backups, point-in-time restore | `backup_retention_days` (default 7 days) |
| OpenSearch | Automated hourly snapshots (`cs-automated-enc`) | 14 days |
| DynamoDB doc-status table | Point-in-time recovery | 35 days |
| S3 cache bucket | Versioning: earlier versions of overwritten or deleted objects (the corpus under `corpus/`, `eval/`); checkpoints are re-creatable | 30 days (1 day under `pipeline-runs/`); none on a reused bucket unless it has its own |

A deleted or overwritten corpus file looks deleted or changed to the next
incremental run, which then removes or replaces its documents' artifacts.
Restore it before that run: list its versions and copy the one you want
back, which makes it the current version again.

```bash
aws s3api list-object-versions --bucket <cache bucket> --prefix corpus/<file>
aws s3api copy-object --bucket <cache bucket> --key corpus/<file> \
  --copy-source "<cache bucket>/corpus/<file>?versionId=<version id>"
```

A file deleted without a version id leaves a delete marker; deleting the
marker (`aws s3api delete-object --bucket <cache bucket> --key corpus/<file>
--version-id <marker id>`) restores it as well, but the task roles have no `s3:DeleteObject`, so
run it with an operator role.

**Within Neptune's window:**

1. Stop ingestion (no `RUNNING` execution).
2. Pick an OpenSearch snapshot (`GET _snapshot/cs-automated-enc/_all`) taken
   after the last run finished; its start time is the restore point.
3. Restore Neptune (`aws neptune restore-db-cluster-to-point-in-time`) and the
   table (`aws dynamodb restore-table-to-point-in-time`) to it. Both create
   new resources with default settings: add Neptune instances, re-enable PITR
   and deletion protection. Restore the cluster into the stack's DB subnet
   group and Neptune security group with IAM authentication on
   (`--db-subnet-group-name`, `--vpc-security-group-ids`,
   `--enable-iam-database-authentication`), or no task reaches it.
4. Delete the domain's current indices, then restore the snapshot's indices
   and aliases (`POST _snapshot/cs-automated-enc/<snapshot>/_restore`).
5. Run against the restored cluster and table as one-off tasks. The stack
   cannot be pointed at them: the task definitions take
   `UKR__AWS__NEPTUNE__ENDPOINT` and `UKR__AWS__DYNAMODB__TABLE_NAME` from
   the storage stack's own resources, the state machine overrides only the
   source directory and the pipeline id, and setting `doc_status_table` to
   the restored table's name makes CDK try to create a table of that name,
   which fails. So start a task of the ingestion task definition
   (`.States.Ingest.Parameters.TaskDefinition`) or the query task
   definition with both variables as environment overrides (the query
   task's endpoint is the restored cluster's reader endpoint;
   [Run a one-off ingestion task](#run-a-one-off-ingestion-task)).
   The roles, the DynamoDB gateway-endpoint policy and the alarms are scoped
   to the stack's resources, so first add, as policies of your own (a deploy
   rewrites the stack's): Neptune data access on the restored cluster's
   resource id and DynamoDB access on the restored table for the task role
   (Neptune reads only for the query role), and the table in the endpoint
   policy. The state machine and the alarms stay on the stack's resources;
   to bring those back to the restore point, rebuild them as below.

**Otherwise**, run one full rebuild with `indexing.reset: true`
([Re-ingest](#re-ingest)); restore the table first only if other namespaces
share it.

#### Recovery objectives

What each failure loses (RPO) and how long recovery takes (RTO) with the
stack's defaults. The RTO values are estimates, not measured: run the
[restore drill](#restore-drill) to measure yours.

| Failure | RPO | RTO (estimate) | Recovery |
|---|---|---|---|
| One AZ lost, non-dev (2 Neptune instances, zone-aware OpenSearch with replicas) | None | Minutes: Neptune fails over to the reader; OpenSearch serves from the replicas, yellow until AWS replaces the node | Nothing to do; watch `OpenSearchClusterYellow` and `OpenSearchNodesMissing` |
| One AZ lost, dev (one Neptune instance, one data node) | None if the AZ comes back | Until the AZ or the node is back, or a restore below | Wait, or restore into the remaining AZ as for a damaged store |
| A store damaged (a bad run, a wrong delete, a corrupt index) | Back to the last OpenSearch snapshot after a finished run: at most about an hour of writes | Hours: a Neptune and DynamoDB point-in-time restore plus an index restore, then one-off tasks against them | [Within Neptune's window](#backup-and-restore), above |
| OpenSearch domain deleted | Its automated snapshots go with it: the last [manual snapshot](#manual-snapshots), or everything | With a manual snapshot, a new domain and an index restore (hours); without one, a full rebuild from the corpus, which re-runs every extraction and report call (the extraction records live in the domain too): the run time and Bedrock bill of the whole corpus | Restore the manual snapshot into a new domain, or [Re-ingest](#re-ingest) |
| `use_cmk` key scheduled for deletion | None while the deletion is pending | Minutes | Cancel the deletion (`aws kms cancel-key-deletion`) within its waiting period, then re-enable the key |
| `use_cmk` key deleted | Every store the key encrypts (Neptune and its snapshots, the domain, the table, the bucket) | A redeploy and a full rebuild from a corpus copy outside the key, if there is one | Keep a manual OpenSearch snapshot and a corpus copy under another key |
| Region lost | Everything: no store or corpus is copied out of the region | A deploy in another region and a full rebuild from a corpus copy kept there, if there is one | Copy the corpus and Neptune snapshots to another region yourself (`aws neptune copy-db-cluster-snapshot`) |

#### Manual snapshots

Automated OpenSearch snapshots are deleted with the domain and cannot leave
it. A manual snapshot repository in S3 outlives the domain and its key. The
stack does not create one; register it once per domain from inside the
VPC:

1. Create an S3 bucket for the snapshots in the deploy region (another key
   than the domain's if you use `use_cmk`, so a lost key does not take the
   snapshots with it).
2. Create an IAM role OpenSearch Service assumes (trust principal
   `es.amazonaws.com`) with `s3:ListBucket` on the bucket and
   `s3:GetObject`, `s3:PutObject`, `s3:DeleteObject` on its objects (and
   `kms:GenerateDataKey`, `kms:Decrypt` on the bucket's key, if it has one).
3. Sign the registration with a role that may pass that role
   (`iam:PassRole`) and call `es:ESHttpPut` on the domain. The domain's
   access policy allows the account's principals from inside the VPC; the
   domain has no fine-grained access control, so no role mapping is needed.

   ```bash
   curl -X PUT "https://<OpenSearch endpoint>/_snapshot/manual" \
     --aws-sigv4 "aws:amz:<region>:es" --user "$AWS_ACCESS_KEY_ID:$AWS_SECRET_ACCESS_KEY" \
     -H "x-amz-security-token: $AWS_SESSION_TOKEN" -H 'Content-Type: application/json' \
     -d '{"type": "s3", "settings": {"bucket": "<snapshot bucket>", "region": "<region>",
          "role_arn": "arn:aws:iam::<account>:role/<snapshot role>"}}'
   ```

4. Take a snapshot after a run finishes (no `RUNNING` execution), with
   `PUT _snapshot/manual/<name>`, and check it with
   `GET _snapshot/manual/<name>` (`"state": "SUCCESS"`). Take a manual
   Neptune snapshot (`aws neptune create-db-cluster-snapshot`) and a
   DynamoDB backup (`aws dynamodb create-backup`) at the same point: both
   outlive the backup window, so the three restore to one common point.
   An OpenSearch Snapshot Management policy (`POST _plugins/_sm/policies/<name>`)
   can take the OpenSearch one on a schedule; time it outside the runs.
5. To restore, create the domain (a deploy), register the same repository,
   and restore the stack's indices without the system ones:
   `POST _snapshot/manual/<name>/_restore` with
   `{"indices": "*,-.*", "include_aliases": true}`.

#### Restore drill

Once a quarter, and after a change to the stores' configuration, restore
into new resources and measure the RTO you planned with:

1. Note the time, then follow [Within Neptune's window](#backup-and-restore)
   up to step 3, restoring Neptune and the table under new names, and
   restore the last manual OpenSearch snapshot into a scratch domain (or
   the indices under new names with `rename_pattern` /
   `rename_replacement`).
2. Run a fixed question set against the restored stores as a one-off query
   task (`run-eval` with a saved dataset), and compare its scores and
   sources with the last run against the live stores.
3. Record the elapsed time per step and the RPO the restore point gave, then
   delete the restored cluster, table and scratch domain (they bill by the
   hour).

### Upgrading OpenSearch

The CDK domain runs OpenSearch 2.19 and carries the CloudFormation
`EnableVersionUpgrade` update policy, so a changed engine version upgrades
the domain in place: same endpoint, same indices, no reindex. Without the
policy CloudFormation would replace the domain with a new, empty one.

**A domain kept on 2.13 (below) upgrades to 2.19 on its next deploy of
`GraphRagStorage`** (any `cdk deploy` that includes it, `--all` too).
OpenSearch Service upgrades 2.13 to 2.19 in one step: it checks the domain,
takes its own snapshot, then runs a blue/green deployment that copies every
shard to new nodes. That takes from 15 minutes to several hours, growing
with the data. Queries and ingestion keep working meanwhile, with higher
latency and possibly rejected requests. The application needs no change:
its defaults behave the same on both versions, and no index is rebuilt.

**Rollback limits.** A running upgrade cannot be paused or cancelled, and
a completed one cannot be undone: there is no downgrade. If the upgrade
itself fails, the service restores the domain from its pre-upgrade
snapshot and the stack update fails with the domain on 2.13. After a
completed upgrade the only way back to 2.13 is restoring a manual snapshot
on a new 2.13 domain, outside the stack (a new endpoint for
`UKR__AWS__OPENSEARCH__ENDPOINT`). For the same reason a rollback of the
upgrading stack update cannot return the domain to 2.13, so upgrade with a
stack update that changes nothing else.

1. Stop ingestion (no `RUNNING` execution) and plan for slower queries.
2. Take a manual snapshot: the way back to 2.13 is restoring it on a new
   2.13 domain (a manual snapshot needs a registered S3 repository; see
   [Creating index snapshots](https://docs.aws.amazon.com/opensearch-service/latest/developerguide/managedomains-snapshots.html)).
   The hourly automated snapshots stay with the domain.
3. Run the eligibility check:
   `aws opensearch upgrade-domain --domain-name <domain> --target-version OpenSearch_2.19 --perform-check-only`,
   then `aws opensearch get-upgrade-status --domain-name <domain>`
   (`SUCCEEDED` for the `PRE_UPGRADE_CHECK` step). It fails on red
   indices, disk use over 90%, JVM memory pressure over 75% or a running
   snapshot. With the optional Nori package associated, also check that the
   region offers a Nori package for 2.19 (`aws opensearch describe-packages
   --filters Name=PackageName,Value=analysis-nori
   Name=EngineVersion,Value=OpenSearch_2.19`): the service upgrades an
   associated plugin with the domain, and an upgrade whose target lacks it
   fails.
4. `cdk diff GraphRagStorage` with the deploy's usual `-c` flags: the only
   change must be the domain's `EngineVersion` (2.13 to 2.19), with no
   replacement, and with `opensearch_nori_package` the `EngineVersion` of
   its `Custom::OpenSearchNoriPackage`. Anything else, deploy first on its
   own. Then `cdk deploy GraphRagStorage`. The package resource updates
   after the domain: it finds the 2.19 package the upgrade associated (or
   associates it), and the update's cleanup dissociates the 2.13 one only
   if it is still listed ([Korean with Nori](#korean-with-nori)).
5. When the stack update completes, check that `aws opensearch
   describe-domain --domain-name <domain> --query
   DomainStatus.EngineVersion` reports `OpenSearch_2.19`, then run a query
   and one incremental ingestion before the next large run.

**To stay on 2.13 for now**, set `OPENSEARCH_VERSION =
opensearch.EngineVersion.OPENSEARCH_2_13` in `iac/stacks/storage_stack.py`
before deploying; the application supports both. OpenSearch 3.x is reached
only from 2.19 and is a major version with breaking changes; this stack
does not target it yet.

### Maintenance windows

All times are UTC; set them to the deployment's quiet hours.

| Store | When | Key (default) |
|---|---|---|
| Neptune cluster and instances | Weekly maintenance: minor engine upgrades (`auto_minor_version_upgrade`), patches, and the upgrade of an engine version at its end of life ([Upgrading Neptune](#upgrading-neptune)) | `neptune_maintenance_window` (`sun:20:00-sun:21:00`) |
| Neptune | Daily automated backup | `neptune_backup_window` (`18:00-19:00`; apart from the maintenance window) |
| OpenSearch | Daily 10-hour off-peak window: service software updates, Auto-Tune | `opensearch_off_peak_start` (unset: the service default, 10:00 P.M. local time of the region) |

Changing a window takes effect on the next deploy without downtime.
Maintenance restarts Neptune instances (writes fail until the writer is
back, and the run's retries may not outlast it), so keep ingestion runs out
of the Neptune window. A pending OpenSearch service software update is
listed by `aws opensearch list-scheduled-actions --domain-name <domain>`.

### Upgrading Neptune

Minor versions upgrade in the maintenance window. A major version (1.3 to
1.4, say) is not applied by itself, with one exception: an engine version
that reaches its end of life is upgraded in the maintenance window. At least
3 months before the end of life, AWS sends a notice by email and in the AWS
Health Dashboard. The notice names the target version
([end-of-life planning](https://docs.aws.amazon.com/neptune/latest/userguide/engine-releases.html#eol-planning)).
The version table of
[Neptune engine releases](https://docs.aws.amazon.com/neptune/latest/userguide/engine-releases.html)
gives some versions a newer major version under *Upgrade to:*.
The stack does not pin `engine_version` (a pin would change every deployed
cluster), so you start a major upgrade with the CLI, and CloudFormation sees
no change:

1. Check the path and the client: `aws neptune describe-db-engine-versions
   --engine neptune --engine-version <current> --query
   'DBEngineVersions[].ValidUpgradeTarget[].EngineVersion'`, and that the
   target supports the TinkerPop version of the pinned `gremlinpython`
   ([Neptune engine releases](https://docs.aws.amazon.com/neptune/latest/userguide/engine-releases.html)).
   With `neptune_audit_log`, also read the family of the target (`aws
   neptune describe-db-engine-versions --engine neptune --engine-version
   <target> --query 'DBEngineVersions[].DBParameterGroupFamily'`) and
   check that `neptune_parameter_group_family` accepts it
   ([`iac/README.md`](../iac/README.md#configuration-cdkjson-context---c-keyvalue)).
   If it does not, do not upgrade: step 4 deploys with that family, and a
   stack that cannot name it cannot update the cluster after the upgrade.
2. Try it on a copy first: restore the latest cluster snapshot to a new
   cluster (`aws neptune restore-db-cluster-from-snapshot`, then add an
   instance) and upgrade the copy. Run a query and an incremental ingestion
   in an isolated test deployment. Before ingestion, check that the task
   points to the copy's writer with `UKR__AWS__NEPTUNE__ENDPOINT`, a test
   domain with `UKR__AWS__OPENSEARCH__ENDPOINT` and, when
   `providers.doc_status.enabled` is true (the image default), a test
   table with `UKR__AWS__DYNAMODB__TABLE_NAME`. Changing only the Neptune
   endpoint sends the other writes to the production domain and table.
   Use matching test data and document status from the same point in time
   ([Backup and restore](#backup-and-restore)). A query alone does not
   test the writes: an engine can accept a client's reads and refuse its
   writes. Delete the test resources afterwards.
3. Stop ingestion (no `RUNNING` execution) and take a manual snapshot:
   `aws neptune create-db-cluster-snapshot --db-cluster-identifier
   <cluster> --db-cluster-snapshot-identifier <cluster>-pre-<version>`.
   Write `<version>` with hyphens (`1-4-0-0` for 1.4.0.0): an identifier
   takes only letters, digits and hyphens. The snapshot is the way back: a
   major upgrade cannot be rolled back in place.
   Wait until the snapshot is `available` (`aws neptune
   describe-db-cluster-snapshots --db-cluster-snapshot-identifier
   <cluster>-pre-<version> --query 'DBClusterSnapshots[].Status'`). A
   restore of it holds no write made after the snapshot, so keep ingestion
   stopped until you decide to keep the upgrade.
4. Upgrade: `aws neptune modify-db-cluster --db-cluster-identifier <cluster>
   --engine-version <target> --allow-major-version-upgrade
   --apply-immediately`. Every instance restarts. Plan for the cluster to
   be unavailable until the upgrade ends (typically minutes, longer for a
   large graph): queries fail while it restarts. Between restarts the
   cluster can answer, first on the old engine and then on the new one. No
   restore to the old engine holds a write that the cluster acknowledged
   after the cluster event `Upgrade in progress: Creating pre-upgrade
   snapshot [preupgrade-...].` (`aws neptune describe-events --source-type
   db-cluster --source-identifier <cluster> --duration 20160`, the last 14
   days). That event names the snapshot that Neptune takes before it
   upgrades, `preupgrade-<cluster>-<from>-to-<to>-...` (`aws neptune
   describe-db-cluster-snapshots --db-cluster-identifier <cluster>
   --snapshot-type manual`). Like the one of step 3, it is a manual
   snapshot: it bills for its storage until you delete it, and
   `cdk destroy` leaves it. Once you accept the upgrade in step 5, delete
   it (`aws neptune delete-db-cluster-snapshot --db-cluster-snapshot-identifier
   <name>`). Delete the snapshot from step 3 when you no longer need the
   way back. Without `neptune_audit_log` the cluster uses the default
   parameter groups, which follow the new engine family. With it, the
   cluster has a custom cluster parameter group, and
   the command must name a new one, or Neptune refuses it
   (`InvalidParameterCombination`). Create a cluster parameter group of the
   target's family with `neptune_enable_audit_log` set to `1`, and add
   `--db-cluster-parameter-group-name <group>`. The rest of this step is
   for `neptune_audit_log` only. When the upgrade ends,
   `describe-db-clusters` shows `pending-reboot`, and the stack still
   declares the old family for its parameter group. Run `cdk diff
   GraphRagStorage` (for another `env_name`, its storage stack,
   `GraphRagProdStorage`) with the deploy's usual `-c` flags and the
   family set to `-c neptune_parameter_group_family=<target family>`: only
   the cluster parameter group (replaced) and the cluster must change, and
   anything else waits for a later deploy. Then run `cdk deploy` on that
   stack with the same flags, before any other deploy: until then, a
   deploy that changes the cluster fails, because the stack sends its
   group of the old family, and the stack stops in
   `UPDATE_ROLLBACK_FAILED`. Keep that family in the `context` of
   `cdk.json`, or give it to every later deploy: the family must match the
   engine version
   ([`iac/README.md`](../iac/README.md#configuration-cdkjson-context---c-keyvalue)).
   When the instances show `pending-reboot`, reboot each instance
   (`aws neptune reboot-db-instance`), also one that you rebooted after
   the upgrade, and check that it shows `in-sync`. Then delete the group
   made by hand (`aws neptune delete-db-cluster-parameter-group`): it
   belongs to no stack, and `cdk destroy` leaves it. While the cluster
   uses it, Neptune refuses the deletion. A stack that stopped in
   `UPDATE_ROLLBACK_FAILED` can continue. First check with
   `describe-db-clusters` that the cluster still uses the group made by
   hand. Then run `aws cloudformation continue-update-rollback --stack-name
   <stack> --resources-to-skip <logical id>`, with the logical id of the
   `AWS::Neptune::DBCluster` resource that shows `UPDATE_FAILED` after
   `UPDATE_ROLLBACK_IN_PROGRESS` in the stack's events. Skip no other
   resource. Do the deploy above immediately after it.
5. When `aws neptune describe-db-clusters` shows the new `EngineVersion` and
   `available`, run a query. Decide whether to keep the upgrade before
   resuming ingestion. If you keep it, run one incremental ingestion
   before the next large run. Restoring Neptune from a snapshot or to a
   point in time restores only the graph. If you do so after ingestion,
   the writes to OpenSearch and to the doc-status table stay
   ([Backup and restore](#backup-and-restore): restore the stores to one
   common point or not at all).

### Korean with Nori

The CDK deployment maps Korean (`ko`) to `cjk_script_split`, the built-in
`cjk` analyzer (overlapping character pairs) with a Hangul run split from
the Latin letters or digits written next to it, which the indexer defines
in each index without a plugin
([Multilingual: Analyzers](./guides/multilingual.md#analyzers)), because a
domain has the morphological `nori` analyzer only once the AWS-provided `analysis-nori` plugin package is
associated with it. `-c opensearch_nori_package=true` associates it: a
custom resource looks up the package of the domain's engine version
(`DescribePackages`), associates it (`AssociatePackage`, a blue/green
deployment) and waits until it is `ACTIVE`, up to two hours; the task
definitions, deployed after storage, then map `ko` to `nori`.

Either analyzer applies only to the text the config says is Korean. The
chunk `text` field is analyzed for `processing.translation.source_language`,
and the entity, relationship, claim and report indexes for the index
language (`target_language` when translation runs, `source_language`
otherwise: [Multilingual](./guides/multilingual.md)). The stack sets no
source language, so a Korean corpus ingested under the image defaults
(`source_language: en`, nothing to translate into `en`) is analyzed
`english` throughout, which keeps "AWS를" and "홍길동으로부터" as one token
each; the loading stage logs a WARNING naming the setting. Set
`processing.translation.source_language: ko` in `docker/config.yaml`
before building the image (both task definitions read it), or
`UKR__PROCESSING__TRANSLATION__SOURCE_LANGUAGE=ko` in a task's
environment. On a namespace already indexed, the change needs one
`indexing.reset: true` run, like an analyzer change.

1. Stop ingestion (no `RUNNING` execution).
2. `cdk deploy --all -c opensearch_nori_package=true`, with the deploy's
   other `-c` flags: the ingestion task definition is in
   `GraphRagOrchestration`, next to the state machine that runs it, and the
   query task definition in `GraphRagCompute`.
   A large domain whose blue/green deployment takes longer than two hours
   fails the resource: associate the package by hand first
   (`aws opensearch associate-package --package-id <id> --domain-name <domain>`,
   then wait for `ACTIVE` in `aws opensearch list-packages-for-domain`); the
   resource finds it associated and does nothing.
3. Run once with `indexing.reset: true` ([Re-ingest](#re-ingest)): the
   field analyzers of a live index cannot change, so an incremental run
   fails until then with `The OpenSearch index '<index>' was built for
   other language settings: '<field>' uses 'cjk_script_split' (needs
   'nori')`. Set it back to `false` afterwards.

To keep `cjk_script_split` while the package is associated (to rebuild
later), deploy with `-c opensearch_korean_analyzer=cjk_script_split` as
well. A deployment whose Korean indices were built with `cjk` (before
`cjk_script_split` was the default) keeps them with
`-c opensearch_korean_analyzer=cjk` until one `indexing.reset: true` run.

**Turning it off.** OpenSearch refuses to dissociate a package an index
still uses, so move the Korean indices off `nori` first: deploy with
`-c opensearch_korean_analyzer=cjk_script_split` (package still on), run one
`indexing.reset: true`, then deploy without `opensearch_nori_package`. The
resource dissociates the package (another blue/green deployment) only when
a stack update removes or replaces it; deleting the stack leaves it
associated, so a retained domain keeps its `nori` indices usable. A failed
dissociation does not fail the update (CloudFormation ignores cleanup
failures); `aws opensearch list-packages-for-domain` shows it.

### Neptune I/O-Optimized storage

Neptune bills Standard storage per I/O request; I/O-Optimized (`iopt1`)
bills no I/O but costs more per instance-hour and per GiB-month. AWS's rule
of thumb: switch when I/O is above 25% of the cluster's Neptune spend
(compare the I/O line of the Neptune bill in Cost Explorer with its total;
the `VolumeReadIOPs` and `VolumeWriteIOPs` metrics show when the I/O
happens). The engine must be 1.3.0.0 or later. CloudFormation has no
property for the storage type, so switch the deployed cluster with the CLI,
with no ingestion running:

```bash
aws neptune modify-db-cluster --db-cluster-identifier <cluster> \
  --storage-type iopt1 --apply-immediately
aws neptune describe-db-clusters --db-cluster-identifier <cluster> \
  --query 'DBClusters[0].[Status,StorageType,IOOptimizedNextAllowedModificationTime]'
```

The switch is done when the cluster is `available` again with storage type
`iopt1`. `--storage-type standard` switches back.

- **Once per 30 days.** A switch to I/O-Optimized is allowed once per 30
  days (`IOOptimizedNextAllowedModificationTime`). AWS documents a switch
  back to Standard as allowed at any time in one place and as limited to
  once per 30 days in another, so plan either switch as a monthly decision.
- **Outside the stack.** The setting is not in the template, so CDK keeps
  it on stack updates, but a cluster the stack replaces (or a restore,
  which creates a new cluster) starts on Standard: run the command again.

### Custom Neptune vertex ids

`indexing.neptune.vertex_ids` (default `property`) picks how the indexer and
the graph retriever find vertices. With `property`, Neptune assigns each
vertex id and every lookup filters on the item's `id` property. With
`custom`, each vertex id is `<label>:<item id>`, for example
`Entity-default:3f2a...` or `Community-tenant1-v2:c12`. Neptune serves a
lookup by vertex id faster than a property filter, and concurrent writes
by vertex id raise fewer `ConcurrentModificationException`s
([Neptune guide](https://docs.aws.amazon.com/neptune/latest/userguide/best-practices-content-15.html)).
The label is part of the id because a vertex id is unique in the whole
graph, while the same entity id is stored once per namespace. Labels hold
only letters, digits, `-` and `_`, so the first `:` separates the two parts.
The `id` property is still written. Edges keep their ids, and each edge is
still written in its own request. The embedded SQLite graph store ignores
the setting.

When to enable: for a new graph, or a large or write-heavy one (many
concurrent ingestion writers, `index_concurrency` above 1, or CME retries
in the logs). On a small graph the gain is small.

Switching an existing graph needs one full build:

1. Set `vertex_ids` to the new mode for ingestion (`UKR__INDEXING__NEPTUNE__VERTEX_IDS`).
   An incremental run in one mode refuses a label built in the other mode,
   with a `StoreConfigurationError` that names the label.
2. Run ingestion once with `indexing.reset: true` (with incremental indexing
   off, any run is a full build). The build first writes a
   `VertexIdSwitch` vertex for the label and then writes the graph in the new
   mode. At the end, the sweep drops the vertices of the old mode and the
   switch vertex.
3. Set the same mode for queries, before, during or after the build. Graph
   expansion never refuses a label: while the label is in the other mode or
   holds a switch vertex, it looks vertices up by their `id` property (both
   modes write it) and logs a WARNING once per label. During the build it
   reads each entity once: of its old and its rewritten copy, the one nearer
   the seeds (the rewritten one when both are as near), and the old copy
   where the build has not rewritten it yet. The expansion then reads a
   graph split between old and new copies: the build replaces each edge's
   old copy with one between the rewritten endpoints, so a path runs over
   old or over rewritten vertices only, and results may be partial (fewer
   or farther entities) until the sweep ends. Once the label is settled in
   the query's mode, custom-mode queries go back to vertex-id lookups. A
   running query service needs no restart: in `custom` mode each query
   reads the label's switch vertex (one indexed read), and a lookup that
   finds none of its seeds checks the label's mode again. In `property` mode
   a label found in property mode is not read again (its lookups find the
   vertices of both modes, and the rewritten copy is told by its custom
   vertex id), so a running property-mode service logs no WARNING for a
   switch to `custom` it started before.
4. If a write fails, the build keeps the old vertices for a retry, and the
   switch vertex stays. In that state both modes refuse incremental runs
   ("did not finish") until a full build succeeds; queries go on reading by
   the `id` property.

Gremlin Server stores string vertex ids only when its graph uses
`vertexIdManager=ANY`, which `docker/compose.local.yaml` sets; on a stock
server each custom-id write fails at once with a `StoreConfigurationError`
naming the setting.

### On-disk vector storage

By default every vector field keeps full-precision vectors in memory
(OpenSearch's `in_memory` mode; no key is sent, so every version takes it).
OpenSearch 2.17+ can store them quantized instead:

```yaml
indexing:
  opensearch:
    vector_mode: on_disk     # in_memory (default) | on_disk
    compression_level: 4x    # 1x 2x 4x 8x 16x 32x; unset = the mode's default
```

- **When it pays off.** Only when data-node memory limits the corpus, at
  millions of vectors (each document fills up to 8 vector fields). `on_disk`
  keeps compressed vectors in memory and rescores each search's candidates
  with the full-precision ones read from disk: less memory, slightly more
  latency and a little recall, and no disk saved. faiss takes 2x, 8x, 16x and
  32x (`on_disk`'s default), lucene 4x. A higher level saves more memory
  and loses more recall
  ([Defaults and evidence: On-disk vector recall](./concepts/defaults-and-evidence.md#on-disk-vector-recall)):
  measure recall on your own corpus before choosing a level.
- **Version.** The keys need OpenSearch 2.17 or later, and faiss with the
  default `cosinesimil` space 2.19. The CDK domain runs 2.19; a domain
  deployed on 2.13 runs it until its next deploy upgrades it
  ([Upgrading OpenSearch](#upgrading-opensearch)), and until then the probe
  before the first model call refuses the run and names the 2.17
  requirement.
  Combinations no version takes (lucene 2x, faiss 4x, `on_disk` with 1x,
  lucene `on_disk` without a level, another engine, method or space type)
  fail at config load.
- **Reindex.** Both are fixed when an index is created. An incremental run
  into indices built otherwise stops before any model call (`... stores the
  vectors of '...' as ...`); run once with `indexing.reset: true`.
- **Local mode.** The embedded engine ignores both (one warning per process)
  and keeps searching exactly at full precision.

## Shipping configuration to the deployed tasks

The data-plane image bakes in `docker/config.yaml` as `/app/config.yaml`,
and each task adds the deployed values as `UKR__...` environment variables
([`iac/README.md`](../iac/README.md#2-build-and-push-the-app-image)). A
file the config names, such as a schema or a seed graph, goes either into
the image next to the config (a relative path resolves against
`/app/config.yaml`) or into S3 where the task roles already read. Which
tasks read it, and the extras the image needs:

| Configuration | Read by | Extra in the image | Procedure |
|---|---|---|---|
| `schema_source` of kind `owl` | Ingestion, query and evaluation tasks | `ontology` | [Ontology schema in the image](#ontology-schema-in-the-image) |
| `schema_source` of kind `file` or `owl` in S3 | Ingestion, query and evaluation tasks | `ontology` for `owl` | [Schema sources in S3](#schema-sources-in-s3) |
| `processing.seed_graphs` | Ingestion task only | `ontology` for kind `rdf` | [Seed graphs in the image or S3](#seed-graphs-in-the-image-or-s3) |
| `ragas` in `evaluation.enabled_evaluators` (or `run-eval --evaluators`) | Query task (`run-eval`) | `eval` | Build the image with `--build-arg UV_EXTRAS="--extra eval"` ([Evaluators](guides/evaluate.md#evaluators)) |

A changed file in the image takes effect once the new image is pushed and
deployed; a changed S3 object, at the next task start.

Query-time settings are read by the query task only, at each `run-rag` or
`run-eval` start, so they need no redeploy when passed as environment
overrides of that task (the container overrides of the query example in
[`iac/README.md`](../iac/README.md#4-query-from-inside-the-vpc)); keep the
ones every query should get in the image config. The ones that change
answers or latency:

- `search.abstention.mode` (`off`, or `mark`: declines start with a fixed
  token and are reported in `metadata.abstained`) and
  `search.abstention.on_insufficient` (`hedge`, or `abstain` when a strategy
  such as `iterative` finds its context insufficient), e.g.
  `UKR__SEARCH__ABSTENTION__MODE=mark`. Both change answers and their scores:
  [Declined answers](./guides/query.md#declined-answers).
- `search.auto_routable_strategies`: `auto` may route a multi-hop question to
  `iterative`, slower for those queries
  ([Follow-up rounds](./guides/query.md#follow-up-rounds-for-multi-hop-questions)).
- `search.local_search.text_unit_ranking` (`ppr` by default, or `support`):
  how `local` orders its text units; DRIFT's follow-ups keep their own key,
  `search.drift_search.text_unit_ranking` (`support` by default)
  ([Personalized PageRank](./guides/query.md#personalized-pagerank-ppr)).

`indexing.methodologies` is read by both tasks: set it for the deployment
([Methodology profiles on the CDK stack](#methodology-profiles-on-the-cdk-stack)).

### Ontology schema in the image

A config with `schema_source: {kind: owl}`
([Ontology](./guides/ontology.md))
needs the `ontology` extra and the ontology files in every image that runs
it: ingestion, and also the query and evaluation tasks, which read the
schema to check filter keys. (To keep the ontology out of the image, put
it in S3 instead of steps 1-3: [Schema sources in S3](#schema-sources-in-s3);
the extra is still needed.) The data-plane image has neither by default,
and a task without the extra exits 2 before any model call (`Not
installed: 'rdflib' (for processing.graph_extraction.schema_source.kind
'owl')`).

1. Put the ontology next to the baked-in config, for example
   `docker/ontology/procure.ttl` (a directory of files is read as one
   ontology). Give it absolute IRIs or a declared base (`@base`,
   `xml:base`): a relative IRI resolves against the file's path in the
   image, so the same file read elsewhere names other terms.
2. Copy it into the image after the config in `docker/Dockerfile`:

   ```dockerfile
   COPY docker/config.yaml /app/config.yaml
   COPY docker/ontology /app/ontology
   ```

3. Select it in `docker/config.yaml` (a relative path is resolved against
   `/app/config.yaml`, so this reads `/app/ontology`), or with
   `UKR__PROCESSING__GRAPH_EXTRACTION__SCHEMA_SOURCE__KIND=owl` and
   `UKR__PROCESSING__GRAPH_EXTRACTION__SCHEMA_SOURCE__PATH=ontology` on the
   task:

   ```yaml
   processing:
     graph_extraction:
       schema_source:
         kind: owl
         path: ontology
   ```

4. Build with the extra, then push and deploy as for any image change
   ([`iac/README.md`](../iac/README.md#after-deploy)); several extras go in
   one argument (`"--extra ontology --extra unstructured"`):

   ```bash
   docker build --platform linux/amd64 --build-arg UV_EXTRAS="--extra ontology" \
     -f docker/Dockerfile -t "$REGISTRY/graphrag-app:<tag>" .
   ```

The ontology is read at start-up and keyed by the schema it maps to, so
rebuilding the image with an unchanged ontology, or moving it to another
path with absolute IRIs, re-extracts nothing. Before the first full
ingest, preview the mapped schema locally
([Ontology: Preview](./guides/ontology.md#preview)) and
settle the options: a label or description change re-extracts the
corpus. With `on_collision: qualify`, bind the colliding namespaces in
`options.prefixes`, so a re-serialised ontology keeps its suffixes.

Every task that loads the schema parses the ontology into memory before
ingestion starts, at many times the file's size
([Defaults and evidence: Ontology and RDF parse cost](./concepts/defaults-and-evidence.md#ontology-and-rdf-parse-cost)).
Lower `options.max_bytes` to the size you ship, or raise `fargate_memory`,
when the ontology is large ([Ontology: Load cost](./guides/ontology.md#load-cost)).

### Schema sources in S3

A `schema_source` of kind `file` or `owl` may name an `s3://` object (or,
for `owl`, an `s3://bucket/prefix/` directory). Every entry point that loads
the schema reads it with the task's role: ingestion, prompt tuning and
evaluation at start-up, and `run-rag` on the first query with a schema
filter key (`in_schema`, `type_iri`, `predicate_iri`), which it checks
against the schema. When `run-rag` cannot load the source it skips that
check with one WARNING and does not retry on later queries.
The loader needs `s3:GetObject` on the objects and, for a prefix,
`s3:ListBucket` on the bucket (without `s3:ListBucket` a missing object is
reported as access denied too), plus `kms:Decrypt` on the key of a
KMS-encrypted object (the stacks grant it for the deployment's own key).

The CDK stacks grant no schema-specific permission; place the schema where
the roles already read:

| Location | Ingestion task role | Query task role (`run-rag`, `run-eval`) |
|---|---|---|
| The `corpus_bucket_name` bucket, outside the ingestion source prefix (`UKR_SOURCE_DIRECTORY`, whose files are ingested as documents) | Read | Read |
| The cache bucket, outside `pipeline-runs/` (which expires after 30 days) | Read | No |
| The cache bucket under `eval/` | Read | Read |

In private mode the S3 gateway endpoint also reaches only these two
buckets, so a schema in any other bucket fails with access denied even
after you grant the role `s3:GetObject` on it. To keep it elsewhere, grant
both roles read on it and add the bucket to the endpoint policy in your own
stack.

### Seed graphs in the image or S3

A config with `processing.seed_graphs`
([Seed graphs](./guides/seed-graphs.md))
is read by the ingestion task only, once at start-up: a seed that cannot be
read or imported exits 2 before any model call, naming the seed. Put the
files in one of two places.

- **In the image**, next to the baked-in config: copy them in
  `docker/Dockerfile` (`COPY docker/seed /app/seed` after the config) and
  give a path relative to `/app/config.yaml` (`path: seed/procure.jsonl`).
- **In S3**: `path: s3://bucket/seed/procure.jsonl`, or a prefix read as a
  directory (`s3://bucket/seed/`, the trailing `/` required; kind `csv`
  always names a prefix). The ingestion task role needs `s3:GetObject` on
  the objects, `s3:ListBucket` on the bucket for a prefix (and to tell a
  missing object from a denied one), and `kms:Decrypt` on the key of a
  KMS-encrypted object. The CDK stacks grant nothing seed-specific; put
  the files where the role already reads:

| Location | Ingestion task role |
|---|---|
| The `corpus_bucket_name` bucket, outside the ingestion source prefix (`UKR_SOURCE_DIRECTORY`: its files are ingested as documents, a `.csv` seed too) | Read |
| The cache bucket, outside `pipeline-runs/` (which expires after 30 days) | Read |
| The cache bucket under `eval/` | Read |

In private mode the S3 gateway endpoint reaches only these two buckets
(see [Schema sources in S3](#schema-sources-in-s3)). Moving a seed between
the image and S3 re-indexes nothing: what it converts to is keyed, not
where it is read from. Size the task for it: the whole seed is held in
memory, and each node costs about two embeddings and each edge one
([Seed graphs: Cost and limits](./guides/seed-graphs.md#cost-and-limits)).

A seed of kind `rdf` needs the `ontology` extra in the ingestion image:
`run-ingestion` checks the extras a configured seed kind needs before
any model call (`Not installed: 'rdflib' (for processing.seed_graphs
'procure' kind 'rdf')`, exit 2). Build it with `--build-arg
UV_EXTRAS="--extra ontology"` as in
[Ontology schema in the image](#ontology-schema-in-the-image), step 4.
The query and evaluation images load no seed and need no seed kind's
extra (an `owl` schema source still needs it wherever it is read).

**A reset where another scope holds documents.** `indexing.reset: true`
rebuilds the namespace from the run's corpus and drops the other source
scopes' documents (counted in the result's `delta.deleted`, and named by
scope in a WARNING: run those corpora again afterwards, or give each corpus
its own namespace). When another scope holds documents (another corpus
folder or prefix indexed into the namespace) or seed graph documents (a
seed-only scope), or the run's corpus is its seed graphs alone while
another scope holds documents, `run-ingestion` asks first, naming each
scope and how many documents it drops,
and an ECS task has no terminal to ask on: the run stops at
`document_loading`, before it writes (`... needs confirmation, but stdin
is not a terminal. Re-run with --confirm-reset (or UKR_CONFIRM_RESET=1)
to proceed.`, exit 1). `UKR_CONFIRM_RESET=1` answers that question only
(not a resume's integrity check, which `--yes` answers; a reset run asks none). Run that one
reset as a one-off task with `UKR__INDEXING__RESET=true` and
`UKR_CONFIRM_RESET=1` as environment overrides
([Run a one-off ingestion task](#run-a-one-off-ingestion-task)).

Two resets from an empty corpus (seeds alone) fail whatever the answer,
`UKR_CONFIRM_RESET=1` included: of a scope that holds documents, under
any spelling of its source (`s3://bucket/prefix` and
`s3://bucket/prefix/` are one scope; `No source document reached this
run, only its seed graphs, ...`), and of a scope the registry holds no
record of while other scopes hold documents (`... holds no record of
source scope ...`: a new, moved or mistyped prefix). In both the corpus
is likelier missing than empty, as an incremental run assumes too. To
rebuild a namespace from seeds alone, run the seed-only scope once
without the reset, then reset it.

**Seeds with the registry off.** Without the doc-status registry every
run is a full build, so an empty corpus beside seeds would replace the
whole index with the seeds. The run builds from seeds alone unasked only
while the index holds no entity, relationship or text unit (a first seed-only
build); otherwise it asks (`... rebuild the index '...' from the seed
graphs alone, replacing what it holds; continue?`) and an ECS task stops
at `document_loading` before it writes, exit 1, unless
`UKR_CONFIRM_RESET=1` (or `--confirm-reset`, `--yes`) answers it. A
store that cannot tell or cannot be read counts as holding items. Keep
the registry on (`providers.doc_status.enabled`) for a corpus that may
arrive empty: it tells a seed-only scope from a missing corpus.

Or avoid the question: configure the seed on the corpus's own scope
instead of a seed-only scope, so the reset re-imports it and asks nothing.

## Upgrading the library

Each release's upgrade notes are in
[CHANGELOG: Upgrading](../CHANGELOG.md#upgrading): what to change in the
configuration, the image and the stacks, and whether the stores need one
rebuild. The same release's *Breaking changes* list the configuration keys,
CLI flags, exit codes and stored formats that changed. To upgrade a
deployed stack:

1. Read the *Upgrading* and *Breaking changes* entries of every release
   after the deployed one. On a `main` checkout, read the next release's
   entries too (`uv run python scripts/compile_changelog.py` prints the file
   with them in `[Unreleased]`), including its steps that start "From a
   `main` checkout".
2. Stop ingestion (no `RUNNING` execution; [Before a run](#before-a-run)).
3. Load the image's config with the new package before you build:
   `uv run python -c "from unified_kg_rag import get_config; get_config('docker/config.yaml')"`.
   It fails on an unknown or invalid key and names the replacement of a
   renamed one; a deprecated key logs a WARNING
   ([Configuration](./guides/configure.md#how-configuration-is-loaded)).
   Run it with the `UKR__...` overrides your tasks set exported to check
   them too. Update
   scripts that call the CLIs for renamed flags and exit codes
   ([CLI Reference](./reference/cli.md)).
4. Build and push the image under a new tag, with the extras the
   configuration needs ([Shipping configuration to the deployed
   tasks](#shipping-configuration-to-the-deployed-tasks)), then run
   `cd iac && uv sync` and `cdk deploy --all -c image_tag=<tag>` with the
   deploy's other `-c` flags
   ([`iac/README.md`](../iac/README.md#2-build-and-push-the-app-image)).
   Deploy every stack, not one: a new tag replaces both task definitions,
   and the state machine runs the ingestion revision of its own deploy.
   Deploy only with no `RUNNING` execution (step 2): the deploy deregisters
   the revision a running execution is pinned to, so a retried RunTask in
   that execution (a Spot interruption, a start failure) cannot start. When
   the notes ask for one stack first (`cdk deploy <stack> --exclusively`),
   deploy it before `--all`.
   A role with a custom IAM policy needs the permissions the notes list.
   The stacks pass values to each other through strong cross-stack
   references (CloudFormation exports, pinned in `iac/cdk.json`): a deploy
   that would remove or change an export another stack still imports fails
   with `Cannot delete export ... as it is in use` (or `Cannot update
   export`), which is why some notes ask for one stack first. CDK's weak references would drop that
   ordering, but moving to them needs a `both` deploy of every environment
   before `weak`, so the stacks keep strong references.
5. When the notes call for a rebuild, run one reset ([Re-ingest](#re-ingest))
   as a one-off task with `UKR__INDEXING__RESET=true`
   ([Run a one-off ingestion task](#run-a-one-off-ingestion-task)), and
   start it with a new pipeline id rather than resume one an older package
   ran.
6. Run a query and one incremental ingestion before the next large run.

A renamed configuration key, CLI flag or Python name keeps working for one
minor release as a deprecated alias, with a WARNING (or a
`DeprecationWarning`) that names its replacement, and is removed in the next
one, where a configuration key, a flag or a query's field is refused with an
error that names its replacement (another Python name with Python's own
error); the changelog lists the names under *Deprecated*
([deprecation policy](../CONTRIBUTING.md#deprecating-a-public-name)). Move
them when step 3 warns, so the release that removes them needs no change.

## When a run fails

### Interrupted runs

The user-level rules for incremental runs:
[Incremental indexing](./guides/incremental.md).

An incremental run that stops inside indexing (killed task, unreachable store
or registry, tripped failure gate) needs no repair: re-run. Indexing first
records every new and changed document `PENDING` with its old and new text
units, and every deleted one before its removal, and marks it `PROCESSED` or
`FAILED` (or drops a deleted one's record) only after the writes, so the next
run re-extracts each `PENDING` document still in the corpus, a deleted one
restored meanwhile included, and removes what was written for one that is gone,
also when it cannot read every file
([Design §5.3](./design/incremental.md#53-crash-recovery-write-ahead-protocol)).

- **Leave `PENDING` records alone** (`status` `pending`, `content_hash`
  `pending`): their text units are how the next run finds the interrupted
  writes.
- An interruption is not a failure. A stop or death during extraction leaves
  `failure_count` and `retry_count` as they were; one during indexing, once
  the `PENDING` records are written, resets both. Deaths are counted in
  `attempt_count` ([Quarantined documents](#quarantined-documents)).
- A custom registry policy needs `dynamodb:BatchWriteItem` and
  `BatchGetItem` (the CDK grant covers both).
- On the CDK stack with `ingestion_fargate_spot`, the state machine re-runs
  a task Spot interrupted by itself, after `spot_retry_wait_seconds`; the
  execution history shows the `SpotInterrupted` and `WaitBeforeSpotRetry`
  states ([Fargate Spot](../iac/README.md#fargate-spot)).

### Failed documents

The user-level rule (when a document is `FAILED` and when it stops being
retried): [Incremental indexing: Failed documents](./guides/incremental.md#failed-documents).
A document is recorded `FAILED` in five cases:

- translation, graph extraction, gleaning or claim extraction failed on one
  of its text units (claim extraction for an error of the unit's own: see
  below);
- a base-level community covering one of its text units got no report (a
  failed parent-level report only logs a WARNING and counts in
  `reports_failed`; with more of the reports asked of the model this run
  failed than a chance of `indexing.max_failure_rate` per report explains, a
  one-sided binomial test at 5%, community detection fails: a report that
  took its stored answer is no trial). A report that failed for an error of its
  own (cut off, output that does not parse, a request rejected for its
  content) counts toward `indexing.max_document_failures`, as an
  extraction's does. If only the community reports of a document counted a
  failure in the last run that counted one, a change of a report setting
  (`graph.community_detection`, the community report prompts and model)
  starts that count over, as a change of the extraction settings does;
- an artifact stage (translation through community detection) crashed in a
  `--continue-on-error` run, which records every document of the run `FAILED`;
- writing one of its text units to the stores failed (another artifact's
  failed write is noted and written by the next run instead, see *Write
  failures* below; it fails the documents owning its text units, in the run
  or not, only when the note cannot be written);
- the extraction record of one of its text units could not be written to the
  extraction store (`records_not_stored` in graph resolution and claim
  extraction).

The next run treats a `FAILED` document as changed: it removes what the failed
run wrote and processes it again. A run of the same pipeline id without
`--resume-from-stage` resumes from the earliest completed stage enabled in
this run that recorded failed text units and retries those units (WARNING
`Stage '...' failed on N text units; resuming from it ...`); the extraction
store keeps the units that succeeded. An explicit `--resume-from-stage` past
it is kept, with a WARNING: the indexing stage records those documents
`FAILED` again without retrying them, one more run toward
`indexing.max_document_failures` (past it, resuming from the failed stage
excludes them instead of retrying them). Failures of a stage that is not
enabled in the rerun are dropped from the restored state when the stage is
at or after the resume point. Before it, a stage the run does not enable
keeps them: an indexing-only phase records them once, and that phase run
again after it finished is refused (`PipelineResumeError`: enable the named
stage to retry them; an explicit `--resume-from-stage` is kept, with a
WARNING, and counts them again). A document that
reached the retry limit makes the rerun diff the corpus again, which skips it.

A stage failure stops the run before indexing and leaves the stores as they
were; in the registry it only adds one to the `retry_count` of the documents
whose units failed for an error not their own (see below), and the next run
processes the same delta again. The exception: the documents whose units the
stopping stage failed with an error of their own are recorded `FAILED`, so the
retry limit below applies. Graph extraction stops the run when it fails on all
of its units (`Critical stage 'graph_extraction' ... produced 0 outputs. It
failed on N files: ...`), and community detection when more reports fail than
the gate tolerates (`Community report generation failed for N of the M reports
asked of the model this run ...`).

Only an error of the unit's own counts toward the retry limit: output that
does not parse or was cut off, a request the model rejects for its content
(not for the model or a setting), or a text unit the embedding model or the
store refuses for its content (see *Write failures*). Throttling, 5xx,
timeouts, credentials, quotas, bugs and other failed store writes count for
none: the document stays
`PENDING` or `FAILED` until the cause is fixed, and from its second failed run
the run warns with the file (`retry_count`, `documents_retrying`). Output
errors alike on several documents count as each one's own, so a server-side
output cap that persists excludes them after `indexing.max_document_failures`
runs: fix the cap, then edit the files, raise the limit, or change a setting
of the stage that failed them (an extraction setting or, if only their
community reports counted a failure in the last run that counted one, a
report setting). The full classification and output parsing:
[Design Doc §5.1](./design/incremental.md#51-the-steps), step 6.

- **Claims are optional.** When only claim extraction failed on some of a
  document's units, for an error of their own (a request rejected for its
  content, output cut off or unparseable, alike across documents too), the
  document is indexed without those units' claims and counted for none. It
  is recorded `FAILED` once (`error_info`: `indexed without the claims of
  some text units ...`, counted in `documents_without_claims`, not in
  `failed_documents`) so the next run extracts
  the missing claims again, reusing the stored graph and claim records;
  failing so again, it is recorded `PROCESSED` without them, and later runs
  do not extract them again until its content or the extraction settings
  change (a re-run or resume with the same pipeline id still does).
  A server-side output cap on claims thus re-indexes such documents once and
  excludes none. Both runs warn with the files. Any other claim extraction
  failure (an outage, a record not stored) fails the document, uncounted, as
  in the other stages.
- **Gleaning is optional too.** When only the gleaning of some of a
  document's units failed, for an error of their own (output cut off at the
  output cap, unparseable, a request rejected for its content), the
  document is indexed with those units' extraction and the claims drawn
  from it, without their gleaning, and counted for none. It is recorded
  `FAILED` once (`error_info`: `indexed with the ungleaned extraction and
  its claims of some text units ...`, not in `failed_documents`), so the
  next run
  extracts and gleans those units again (what is stored for such a unit is
  its ungleaned extraction and its claims, which a later deletion derives
  its items from, not the gleaned record a run looks for); failing so
  again, it is recorded `PROCESSED` with their extraction, and later runs
  do not try again until its content or the extraction settings change.
  Both runs warn with the files. A gleaning outage fails the document,
  uncounted, as in the other stages.
- **Retry limit.** After `indexing.max_document_failures` (default `3`)
  consecutive runs that recorded unchanged content `FAILED` for an error of
  its own, output that failed alike on several documents included (see
  above; with the same extraction settings and, if only its community
  reports counted a failure in the last run that counted one, the same
  report settings: a change of either starts the count over) the document stays
  `FAILED`, keeps what it indexed, and is skipped: each run logs a WARNING
  naming the file and goes on with the rest of the delta, deletions included.
  Fix the cause (often an oversized or malformed file), edit the file, or
  raise the limit.
- **Too large for the registry.** A document whose text-unit ids exceed one
  DynamoDB item (400 KB, about 10,000 ids, half that for an edited document)
  fails indexing before anything is written, with an error naming the file:
  split it.
- **Write failures** are retried first: OpenSearch bulk items rejected with
  429, 502, 503 or 504 up to four times with backoff (`retry.bulk_item`), every
  Neptune request up to `retry.graph_store.max_attempts` (default `4`) over a
  new connection. If
  more than `indexing.max_failure_rate` (default `0.2`) of one artifact type's
  writes still fail, indexing fails and records no document. Either way the
  failed entities, relationships, claims, communities and reports are noted
  (`pending-writes` in the extraction store) and the next run writes them
  again; below it, without extracting their documents, which stay
  `PROCESSED` (a WARNING names how many were noted); a document whose own text units failed
  to write is `FAILED` (all of the run's when the backend names no item),
  retried by the next run without counting toward the retry limit, unless
  the text unit was refused for its content (below). When the
  note cannot be written (or, over the rate, a write raised without naming
  its items), the documents owning the failed items' text units
  are `FAILED` instead, over the rate too, also those outside the run (a
  kept document whose edge the commit rewrote; found in one read of the
  namespace's registry records). The `IndexingFailures` and
  `ExtractionFailures` [alarms](#alarms) report both, and the run's JSON
  result counts the noted items (`pending_writes`).
- **Writes a store refuses.** A write the store refuses for the item's own
  content (an HTTP 4xx bulk item error other than 408, 409 and 429: a zero
  vector, a field that does not parse) is refused again when written again
  unchanged. A run that only writes a noted item again (no document of the
  delta states it) and is refused again rates it apart from its own writes,
  so a run of an unchanged corpus does not fail the failure-rate gate on it
  (a WARNING names its id). The run that reaches
  `indexing.max_document_failures` consecutive refusals gives the item up: a
  WARNING names its kind and id, the JSON result counts it
  (`writes_given_up`), and the stores lack it until a document it cites
  changes or a reset. A failure that is not a refusal (an outage, a timeout,
  throttling) counts toward no limit; the note keeps the item.
- **Text units refused for their content.** A text unit the embedding model
  refuses for its own input (the factory's `is_item_error`: a Bedrock
  `ValidationException` such as Titan's `Too many input tokens`, an HTTP
  400/413/422 from a local server) or the store refuses as above is refused
  again on every run, so the failure is its document's own: the document is
  recorded `FAILED` and counted toward `indexing.max_document_failures`,
  also when the run fails the failure-rate gate (a retry of that document
  alone, whose refused unit is a third of its writes, say: exit `1`), and is
  skipped once it reaches the limit, keeping its other text units. A WARNING
  names the files; the JSON result counts them in `failed_documents`. When
  the embedding model refuses every text of a write, one known-good text
  decides: refused too, the model or a setting is at fault and no document
  counts. The usual cause is a chunk over the model's input
  (`processing.chunking.max_chunk_size`, or a script the token estimate
  under-counts): lower the chunk size, then edit the file or raise the limit
  to index the document.
- **Failed removals.** When removing the artifacts of a changed or deleted
  document fails (a store rejects a write of the removal, or a read fails),
  indexing fails before anything of the delta is committed (`Removing stale
  artifacts of changed, deleted or quarantined documents failed; not
  committing the delta`): the deleted documents keep their registry
  records, the new and changed ones stay `PENDING`, and the next run
  retries the removal first. The error names the documents the removal
  removes (changed, deleted, and quarantined ones it removes in the same
  pass). A deleted document whose removal keeps failing so holds back the
  new and changed documents, and the kept items it shares still state the
  removed text. The run's WARNING lines (`Removal write ... failed`) name
  each rejected write by result key, error and item ids, its ERROR lines a
  failed read. A store-wide cause (throttling, an unreachable domain, a full
  disk): fix the store and re-run. A rejection that depends on the item
  (the same ids every run: its size, a mapping conflict) does not go away
  on a retry: run once with `indexing.reset: true`
  ([Rebuild](./guides/incremental.md#rebuild-indexingreset)), a full build
  of the current corpus with no strip to retry, then set it back to
  `false`.

### Quarantined documents

The user-level rule: [Incremental indexing: Quarantined documents](./guides/incremental.md#quarantined-documents).
A document that kills the task each time (out of memory, a crashing parser)
would stop every later run, so runs count deaths and isolate the culprit.

- **Only deaths count.** A run marks an attempt open on every document it
  processes and clears it however it ends in the process (finished, failed,
  SIGTERM, Ctrl-C). A run that lost its write lease retakes it to clear them
  when no other run holds it (none does, or its lease expired); while
  another run holds it they stay open and count as one death. An attempt
  left open by a dead task is counted (`attempt_count`, batch in
  `crash_batch`). `indexing.reset` counts nothing.
- **Quarantine.** After `indexing.max_document_attempts` (default `3`)
  deaths in a row, the last with the document alone, the next run logs a
  WARNING naming the file, removes what the attempts wrote, records it
  `QUARANTINED` (reason in `error_info`) and indexes the rest
  (`total_documents_quarantined`; CDK alarm `DocumentsQuarantined`).
  `run-describe --documents failed,quarantined` lists such documents with
  their `error_info`, counts, the pipeline id that recorded them and when.
- **Bisection.** When runs died with several documents, the next run
  processes half of the smallest dying batch and defers the other new and
  changed documents (a WARNING names the half; `total_documents_deferred`
  counts the rest, which keep their indexed version). One culprit among `n`
  is quarantined after about `log2(n) + 1` runs. **Start runs with a new
  pipeline id until `total_documents_deferred` is 0.**
- **Retrying.** A quarantined document is retried when its file changes, or
  when `indexing.max_document_attempts` is raised above its `attempt_count`
  (new extraction settings do not retry it); `indexing.reset` skips it too and
  keeps its record. A reset counts no attempts, so a document never indexed
  before that kills the task kills every reset: run incremental runs until
  it is quarantined. A changed document whose runs died before
  indexing keeps its indexed version; one that died while indexing is
  removed.
- **Limits.** A task that dies whatever it processes (a broken image)
  quarantines documents one at a time: fix the deployment, then edit the files
  or raise the limit. A one-off kill during a lone-suspect run quarantines it
  too. A run that closes its attempts within the SIGTERM stop timeout (120 s
  on ECS) is not counted, but one store request can take 180 s, so a run
  killed mid-request after the timeout can count as a death. A
  document producing no text units stays `PENDING` and is quarantined the
  same way.
- **Resumed runs** with the same pipeline id reuse their delta unless the
  registry no longer matches it (another pipeline id has since written one of
  its documents, or changed the scope outside it), a culprit can be isolated,
  or `document_loading`'s inputs changed (a reset, retry or corpus setting,
  or what an `insert_documents` or `delete_documents` call is given);
  they then resume from `document_loading` (WARNING `... resuming from
  'document_loading' ...` or `Rewinding resume point from ... to
  'document_loading'`). A finished pipeline id run again counts as resumed;
  one resumed after its own kill or stop keeps its delta. With `raptor`, a
  run that failed or stopped while it built the summary tree, its last
  stage, builds only the tree when it is resumed, unless the stores no longer
  hold what it indexed (another run changed its documents since, or this
  pipeline id indexed another corpus) or some of its store writes failed: it
  then indexes its documents again (WARNING `... resuming from 'indexing'
  instead of 'summary_tree'`). The checks:
  [Design Doc §5.3](./design/incremental.md#53-crash-recovery-write-ahead-protocol).

### Concurrent runs

The user-level rule: [Incremental indexing: Concurrent runs](./guides/incremental.md#concurrent-runs).
With the registry, one run writes an index namespace at a time: it takes the
namespace's write lease before its first stage and renews it every sixth of
`indexing.lease_seconds` (default 600 s). A second run stops before it reads
the stores or writes anything, exiting 1 (`error_type` `NamespaceLeaseError`
in its `--output-format json` status):

```text
Error: Index namespace '<namespace>' is being written by
<host>:<pid>:<start>:<ns>:<id> (its lease runs until <time> unless renewed) ...
```

Wait for that run and start again. A dead run's lease expires within
`lease_seconds` of its last renewal; nothing needs cleaning up. The local
SQLite registry also hands a lease on at once, as if it expired then, when its
holder ran on the same host and pid namespace and its process has exited (its
pid is free, or taken by a process started later): a run killed with `kill -9`
does not lock the namespace for `lease_seconds`. With every store embedded
(`backend: local` on the SQLite stores) it counts as released, so the next
run's first write does not wait for late writes either: a process that is gone
has none in flight. DynamoDB waits for the expiry. A run whose
renewals keep failing, or whose lease was taken, stops before its next write
with `Error: This run lost the write lease ...` (`error_type`
`NamespaceLeaseError`): re-run once the
other run ended.

- **Fencing.** Every stage start, checkpoint upload, registry write, indexing
  phase and store write attempt (retries included) checks the lease first and
  stops once less than a third of the term is left since the last successful
  renewal. Keep `lease_seconds` at least three times the longest write
  request (180 s; less logs a WARNING)
  ([Design §5.6](./design/incremental.md#56-concurrency)).
- **Takeover after a crash or a stop.** A write already past the fence can
  land after the lease expired (its process was frozen, or the request was
  slow), but no later than that expiry plus the longest request (registry
  writes are fenced per attempt too). A run that takes over a lease that
  expired rather than was released (its holder died or froze, or was
  stopped: a stopped run leaves its lease expired, as requests may still
  be in flight) therefore holds its first write (not the stages before it,
  such as parsing) until then, with a WARNING
  (`Took over the expired write lease ... the first write waits until ...`):
  up to about 3 minutes (180 s plus a 5 s margin) after the old lease
  expired. The stopped run's own message says until when (`the next run on
  its namespace waits until ...`). A SIGTERM ends the wait. With every
  store embedded (`backend: local`, SQLite) a stopped run releases its
  lease: every embedded write checks the lease once it holds the database's
  lock, so a write the stop left running fails instead of landing after
  the next run's, and a takeover waits at most one store write
  (`search.store_timeout_seconds`). A process frozen for longer than that,
  with a request already built, can still write after the new holder; only
  a write fenced by the store itself would rule that out. With DynamoDB, an
  expired lease item its TTL already deleted reads as released (TTL
  deletion usually takes much longer than 3 minutes).
- **Errors in library use.** A failed indexing phase waits for the store
  requests its threads already sent before it raises, so a caller that runs
  again in the same process does not race them; a stop (SIGTERM, Ctrl-C)
  does not wait, as the process ends.
- **Checkpoints.** A run downloads its S3 checkpoint only once it holds the
  lease; a stopped run uploads its checkpoint before giving the lease up
  (even during its takeover wait, which holds back only store and registry
  writes), one that lost the lease uploads none.
- **Where the lease lives.** DynamoDB item `namespace` = `<namespace>`,
  `doc_id` = `#lease` (`lease_owner`, `lease_expires_at`, the table's TTL
  attribute); SQLite: the namespace's row of `leases`. Delete it by hand only
  after making sure its run is gone.
- **Permissions.** A custom policy needs `dynamodb:PutItem`, `GetItem` and
  `DeleteItem` (and `UpdateTimeToLive` when the library creates the table).
- **Namespace**: what one namespace and its index prefixes name
  ([Scopes and namespaces](./concepts/scopes-and-namespaces.md#namespace)).
  Different namespaces can run side by side.

**Without the registry nothing locks** and concurrent runs on one
namespace are not supported: a full reindex swaps the alias and deletes the older
indices, so one run can delete the index the other is writing. The direct
`IncrementalIndexer` API takes no lease either.

**On the CDK stack** nothing schedules runs and the state machine does not
stop a second execution (the lease fails it). Check for a `RUNNING` execution
first ([Before a run](#before-a-run)), and let a schedule you add fire only
when a previous execution cannot still run (up to `sfn_timeout_hours`,
default 6).

### Start-up endpoint check

Before the first model call, the CLIs check that the store endpoints the run
needs are set and otherwise exit 2:

```text
run-ingestion: error: Missing endpoint configuration for the indexing stage: aws.neptune.endpoint (env UKR__AWS__NEPTUNE__ENDPOINT), aws.opensearch.endpoint (env UKR__AWS__OPENSEARCH__ENDPOINT). Set them in the config file or the environment.
```

- `run-ingestion` checks both when the `indexing` stage is enabled (not for
  `--verify-metadata`).
- `run-rag` and `run-eval` check OpenSearch for every strategy and Neptune
  too for `local`, `drift`, `mix`, `hybrid`, `iterative`, `ppr` and
  `structured` (`global`, `simple`, `naive` and `tree` read OpenSearch
  only); `auto` checks every strategy it may route to: those of
  `search.auto_routable_strategies` whose methodology the configured
  `indexing.methodologies` builds (without `graphrag`'s when
  `graph.community_detection.enabled` is false).

A set but wrong or unreachable endpoint fails at the first connection with
an error, not empty results.

## Alarms

On the CDK stack, a failed ingestion task publishes the execution id and the
error to the SNS topic, and the alarms below report to the same topic: on
pipeline runs, store health (some only on a multi-node domain, with `use_cmk`,
with a Neptune reader or on Neptune Serverless), capacity and queries. Each
notifies when it fires and again when it is back to OK.
They have a subscriber only with `-c alarm_email=<address>`.
With `-c monthly_budget_usd=<USD>` an AWS Budgets cost budget over the
deployment's tagged resources notifies the same topic at 85% and 100% of the
limit and at a 100% forecast; its notice comes from AWS Budgets, not
CloudWatch, and lags the spend by up to a day
([Monthly budget](../iac/README.md#monthly-budget)).
A failed task also fires `PipelineFailures`, a second notice without context
that also covers what the message cannot report (an error the task's handler
cannot catch, such as an input without `pipeline_id`, or a failed publish).

<a id="saved-log-queries"></a>
**Saved queries.** The observability stack saves three Logs Insights queries
over the task log group `/<prefix>/tasks` (CloudWatch, **Logs Insights**,
**Saved queries**; free): `<prefix>/run-errors`, the ERROR records of the
runs, newest first, with each one's `pipeline_id`, `stage` and `error_class`
(add `and pipeline_id = "<id>"` to the filter for one run);
`<prefix>/query-outcomes`, the queries of the chosen time range by
`outcome`, `error_class` and `strategy`, with their USD, from their
[audit records](./reference/telemetry.md#audit-record); and
`<prefix>/spend-per-day`, the model USD per day of the queries (`cost_usd`)
and of the ingestion runs (`llm_cost_usd`), each where `models.prices`
prices its models. **Both show USD only when the image's configuration sets
[`models.prices`](./reference/configuration.md#models)**, which is empty by
default (no prices ship with the package). Without it a query or run that
called a model has no USD: `spend-per-day` then reads `query_usd` `0` (the
queries that sent no model call, such as blocked ones, cost `0`) and no
`ingestion_usd`, and `query-outcomes` gives the answered queries no `usd`.
That is unpriced, not free: read the token counts, or set the prices of
your region's models.

**Pipeline runs**

| Alarm | Fires when | What to do |
|---|---|---|
| `PipelineFailures` | A Step Functions execution failed | Read the failure notification (execution id, `pipeline_id`, error) and the task log: the saved Logs Insights query it names, `<prefix>/run-errors` ([Saved queries](#saved-log-queries)), lists the run's ERROR records with their `stage` and `error_class`; fix the cause and start a run with the same `pipeline_id`, which resumes from its checkpoint ([Interrupted runs](#interrupted-runs)). A run stopped at its budget (`processing.max_run_model_calls`, `processing.max_run_usd`) also exits `1`, so it fires this alarm and the same notice, which cannot tell it from a crash: the task log tells it by its `Pipeline stopped at its budget` line, and its JSON status by `error_class` `limit_exceeded` (`error_type` `RunBudgetExhausted`) with the calls the run paid for (`token_usage`, and `cost_usd` when `models.prices` prices them). Nothing failed: start the run again with the same `pipeline_id` and a higher budget, or none ([Run budget](./guides/ingest.md#run-budget-and-cost-estimate)); it pays only for the calls not yet answered |
| `PipelineTimedOutOrAborted` | An execution hit the state machine timeout or was stopped | A timeout: raise `sfn_timeout_hours` ([Capacity sizing](#capacity-sizing)) and re-run with the same `pipeline_id`. A stop nobody intended: check CloudTrail for `StopExecution`/`StopTask` |
| `IndexingFailures` | Indexing reported failed items, even in a succeeded execution | Find the failed writes in the task log (store errors, rejections), fix the store, and re-run with the same `pipeline_id` ([Troubleshooting: Stores](./troubleshooting.md#stores-connection-permissions-requests)) |
| `ExtractionFailures` | Extraction, gleaning or claim extraction failed on some units | The graph is partial. Look for throttling or model errors in the log; the next incremental run retries the affected documents ([Failed documents](#failed-documents)) |
| `DocumentsQuarantined` | A run quarantined documents ([Quarantined documents](#quarantined-documents)) | Inspect the document; fix or remove it, then release it as that section describes |
| `DocumentsNotIndexed` | Source files failed to parse or load, a source file or folder could not be read, or documents were recorded `FAILED` | Check the run summary's file and document counts and the warnings naming each file and folder; fix them, then run again ([Failed documents](#failed-documents)). Files no loader reads (a missing extra, an unsupported type) do not alarm: their count, `total_files_skipped`, is on the dashboard's "Document outcomes (EMF)" widget, so keep unsupported files out of the synced source prefix and watch that count after an image change |

The last four read the EMF metrics of `run-ingestion --metrics-sink cloudwatch`,
emitted as each stage finishes (a stopped run still reports its completed
stages). The task tags them with an `Environment` dimension (`env_name`), and
the alarms and dashboard read only that series, so dev runs do not trip prod's
alarms; runs without `UKR_METRICS_ENVIRONMENT` publish a series no alarm reads.

**Log delivery.** Every EMF-based alarm depends on the task's log lines
reaching CloudWatch Logs. Both task definitions ship the app container's
stdout and stderr with the `awslogs` driver, its delivery mode set rather
than left to the account's ECS default (non-blocking, which drops lines past
a buffer): the ingestion task's app is `blocking`, so a slow CloudWatch Logs
stalls the run's writes instead of dropping the end-of-stage records the
indexing alarms read; the query task's app, and every trace collector, is
`non-blocking` with a 25 MiB buffer (`LOG_BUFFER` in
`iac/stacks/compute_stack.py`), so queries never wait on log delivery. The
buffer size is not measured: a log-heavy query task (DEBUG logging under
load) can still drop lines past it.

**Store health**

These fire between runs too, so degradation shows before a run breaks on it:

| Alarm | Fires when | What to do |
|---|---|---|
| `OpenSearchClusterRed` | A primary shard is unallocated (5 minutes) | Check cluster health and the failed node; queries on the index fail, so hold ingestion until green or yellow |
| `OpenSearchFreeStorageLow` | The fullest data node has 40% or less of `opensearch_volume_gib` free | Raise `opensearch_volume_gib` (or `opensearch_count`) and redeploy before the write-block watermark |
| `OpenSearchJvmPressure` | JVM memory pressure at least 95% for 3 minutes | Use a larger `opensearch_instance` or more data nodes |
| `OpenSearchClusterYellow` | Multi-node only: a replica shard is unallocated for 5 minutes | Usually a node being replaced or a blue/green deployment; if it lasts, check `_cluster/allocation/explain`, since losing another node loses data |
| `OpenSearchIndexWritesBlocked` | The domain blocks index writes (5 minutes) | Free storage or memory (larger volume or instance), then re-run the failed ingestion; writes fail until the block lifts |
| `OpenSearchAutomatedSnapshotFailure` | An automated snapshot failed | Often a red cluster: fix that first. Until a snapshot succeeds the hourly restore point is missing ([Backup and restore](#backup-and-restore)) |
| `OpenSearchWriteRejections`, `OpenSearchIndexingPressureRejections` | Write thread-pool rejections, or indexing-pressure rejections (`CoordinatingWriteRejected` + `PrimaryWriteRejected` + `ReplicaWriteRejected`, where OpenSearch 2.x counts most bulk 429s), in 3 consecutive minutes | Rejected bulk items are retried, so indexing slows: more data nodes, a larger `opensearch_instance`, or fewer concurrent runs |
| `OpenSearchSearchRejections` | Search thread-pool rejections in a minute | Searches were refused under load (the client retries a 429, then the query fails): fewer concurrent queries (`search.max_concurrency`, `run-eval`'s `processing.max_concurrency`) or more data nodes |
| `OpenSearchHighCpu` | Data node CPU maximum at least 80% in 3 consecutive 15-minute periods | A larger `opensearch_instance` or more data nodes |
| `OpenSearchOldGenJvmPressure` | Old-generation heap at least 80% for 3 minutes | Garbage collection cannot free the heap: a larger `opensearch_instance` |
| `OpenSearchNodesMissing` | Fewer nodes than the domain's (data nodes plus 3 masters when multi-node) at some point in a day | A node was unreachable or replaced; check the domain's events and cluster health |
| `OpenSearchShardsHigh` | Active shards at least 25 per GiB of heap per data node (heap = half the instance memory, at most 32 GiB) | Each namespace holds its own indices ([Capacity sizing](#capacity-sizing)): delete unused namespaces, or add data nodes or memory. No alarm (the synth warns) for an `opensearch_instance` the stack's memory table does not know |
| `OpenSearch5xxShare` | At least 10% of requests returned a 5xx in 5 minutes | Overloaded data nodes or requests past the idle timeout: more or larger data nodes |
| `OpenSearchWriteQueue`, `OpenSearchSearchQueue` | Write-queue average at least 100, or search-queue average at least 500, in a minute | High indexing or search concurrency: fewer concurrent runs or queries, or more resources |
| `OpenSearchMasterHighCpu`, `OpenSearchMasterJvmPressure`, `OpenSearchMasterOldGenJvmPressure`, `OpenSearchMasterUnreachable` | Multi-node only: master CPU at least 50% for 45 minutes, master heap at least 95% (old generation 80%) for 3 minutes, or the master unreachable for 5 minutes | A larger `opensearch_master_instance`; an unreachable master is usually a network or AWS-side problem, so check the domain's events |
| `OpenSearchKmsKeyError`, `OpenSearchKmsKeyInaccessible` | `use_cmk` only: the data key is disabled, or deleted or its grants revoked | Re-enable the key, or cancel a scheduled deletion. A deleted key cannot be recovered: restore a [manual snapshot](#manual-snapshots) to a new domain |
| `DocStatusWriteThrottled` | The doc-status table throttled a write (5 minutes) | Registry calls retry with backoff; one still throttled fails the run with `DocStatusRegistryError`. Look for overlapping runs, rerun once it clears |
| `DocStatusReadThrottled` | The doc-status table throttled a read (5 minutes) | A run reads one namespace's records under one partition key; as for writes, look for overlapping runs and rerun once it clears |
| `DocStatusSystemErrors` | DynamoDB returned internal errors to the registry's operations (5 minutes) | Retried by the client; persistent ones fail the run with `DocStatusRegistryError`. Check the AWS Health Dashboard, then rerun |
| `NeptuneHighCpu` | Average writer CPU at least 90% for 15 minutes | Sustained saturation: a larger `neptune_instance` (or `neptune_serverless_ncu` maximum), or, if you raised it, a lower `indexing.neptune.index_concurrency` (default `1`) |
| `NeptuneReaderHighCpu` | `neptune_instances` > 1 only: average reader CPU at least 90% for 15 minutes | The readers serve the queries: a larger `neptune_instance` or more `neptune_instances` |
| `NeptuneReplicaLag` | `neptune_instances` > 1 only: a reader at least 1 s behind the writer in 3 consecutive 5-minute periods | Queries read a stale graph; readers share the writer's storage and normally lag it by far less, so check the reader's CPU and the instance events |
| `NeptuneLowFreeableMemory` | Writer freeable memory at or below 1/32 of the instance's memory (512 MiB on `db.r6g.large`) at any point in 5 minutes; on Serverless at or below 512 MiB, and only while the writer is at maximum capacity | Out-of-memory failures ahead: a larger `neptune_instance` (or `neptune_serverless_ncu` maximum) |
| `NeptuneServerlessAtMaxCapacity` | Serverless only: the writer is at the `neptune_serverless_ncu` maximum for 3 consecutive 5-minute periods | Raise the maximum (or the minimum, so capacity is there before a burst) |
| `NeptuneGremlinErrors` | Gremlin server errors on any instance for 3 consecutive minutes | Persistent failures (retried write conflicts come in short bursts and do not fire it): find the failing request in the task log |

**Capacity**

| Alarm | Fires when | What to do |
|---|---|---|
| `BedrockThrottling` | At least 10% of this deployment's model requests were throttled in a 5-minute period of 50 requests or more (`llm_throttles` over `llm_requests`, the app's own usage accounting as each stage finishes, the embedding and rerank models' requests included; a smaller period reads 0, so a stage of a few calls does not page; other Bedrock users in the account do not count, and it works with any `bedrock_region`) | Throttled requests are retried, so the run slows rather than fails: lower `processing.max_concurrency` or ask for a higher quota. Each request makes up to `retry.model.client_max_attempts` (default 6) botocore attempts, and an extraction item that still fails is retried with long waits under `retry.ingestion_item` (5 attempts, waits up to 120 s), so a run that throttles for long fails only after those; raise them to ride out a longer burst. The dashboard's "LLM throttled requests by stage" widget shows which stage, and its account-wide "Bedrock throttles" widget whether other callers share the quota |
| `IngestionTaskMemory` | The ingestion task used at least 90% of its memory for 3 minutes (Container Insights) | Fargate kills a task over its memory, losing the running stage: raise `fargate_memory` ([Capacity sizing](#capacity-sizing)) |
| `QueryTaskMemory` | The query task (`run-rag`, `run-eval`) used at least 90% of its memory for 3 minutes (Container Insights) | The task is killed over its memory, with the `run-eval` run in it: raise `fargate_memory` (both task definitions share it) |
| `IngestionTaskEphemeralStorage` | The ingestion task used at least 90% of its ephemeral storage (image included) for 5 minutes (Container Insights) | A full disk fails the running stage: raise `ingestion_ephemeral_storage_gib` (up to 200) |

**Queries**

| Alarm | Fires when | What to do |
|---|---|---|
| `QueryLatencyHigh` | The p90 latency of the answers `GraphRAGChain` publishes (`run-rag --metrics-sink cloudwatch`) is above `query_latency_alarm_seconds` (default 60) in 2 of 3 5-minute periods | The dashboard's per-strategy widget shows which strategy is slow; check Bedrock latency and throttles and OpenSearch search latency. `global` and `drift` make many model calls per query by design. The metric's `Strategy` is the one that ran, so the queries `auto` routes to `iterative` show under it (a controller call and up to `max_rounds` more searches: [Follow-up rounds](./guides/query.md#follow-up-rounds-for-multi-hop-questions); leave it out of `search.auto_routable_strategies` to opt out). `local` ranks text units by PageRank by default, which adds a text-unit search, a relationship kNN search, a Neptune edge read and a query embedding to each query ([Local PPR ranking](./concepts/defaults-and-evidence.md#local-ppr-ranking); `search.local_search.text_unit_ranking: support` drops them); DRIFT's follow-ups add them only with `search.drift_search.text_unit_ranking: ppr` |
| `QueryFailures` | At least 10% of queries failed (`query_failed` against the count of `query_latency_ms` values), in 5-minute periods of at least 10 queries, in 2 of 3 of them | A fast failure (store access denied, a failed read that left no context, rerank access denied with `search.reranking.required`) lowers the p90 instead of raising it, so this alarm, not `QueryLatencyHigh`, shows it: read the failing queries' errors in the log. Without `required`, a query whose rerank call failed answers from the fused order and counts in `query_degraded`, not here |

`GraphRAGChain` publishes each answer's `query_latency_ms` and its outcome
(`query_failed`, `query_degraded`, `query_abstained`, `query_limited`: 0 or
1) through the
metrics sink of its `Providers` (`--metrics-sink cloudwatch` of `run-rag`,
`run-mcp-server` and `run-console`, whose EMF goes to stderr with the
logs, in either output format; a serving
layer passes its `MetricsSink`: `Providers(config, metrics_sink=...)`),
answers only (a `--mode search` query is not counted), streamed ones and
failed ones included, a failure in the query's admission (a build-record
read, the deadline) too: a query that ran past
`search.query_timeout_seconds` records about the deadline, so timeouts raise
the p90 rather than vanishing from it. A caller's error (`invalid_argument`,
`invalid_filter`, `index_not_found`, `not_indexed`: a typo'd namespace, an
empty question; `limit_exceeded`: a query that needs more model calls or
input tokens than its limits allow) is not counted in `query_failed`, so a
client's mistake does not page; every failure names its class in the
record's `error_class` property. A server limit set too low
(`search.query_max_*`) therefore raises no alarm, and its hits are mostly no
error at all: a query its limits cut short answers without the steps that did
not fit (a degraded reason that starts with `query_limit`) or declines
(`abstention_reason` `query_limit`), counted in `query_degraded` with steps
that failed (a store search, a strategy's model call, the rerank call).
`query_limited` is 1 for each of those (an answer context the
limit cut short included), for an `auto` query routed past the strategies
that did not fit (`routing.over_limits`) and for a call the limits refused
(`limit_exceeded`), and the query span carries it as
`kg_rag.query_limited`: watch it on the "Query outcomes" widget, and raise
the limit when it grows. A query its caller leaves is recorded as stopped:
its latency and usage up to there, no failure. That holds for a streamed
query whose reader stops or is cancelled (a console client that
disconnects, a caller's timeout around `astream`) and for a cancelled
`ainvoke` (an MCP client that disconnects over streamable HTTP mid-call, a
task cancelled by its host); one cancelled after its deadline passed (the
MCP server's backstop) is a timeout. `query_throttled_requests` counts
the requests Bedrock (or a model server, HTTP 429) throttled for the query,
which tells a query slowed by
throttling apart. `query_input_tokens` and `query_output_tokens` are its
usage's language-model tokens, and `query_cost_usd` its USD
(`metadata["cost_usd"]`) when `models.prices` prices every language model and
reranker it called (the record has no `query_cost_usd` otherwise; an
embedding model without `embedding_per_million_tokens` leaves its requests
out of it, named in `unpriced_models`), a failed or stopped query's
up to its end: three more series per `Strategy` and `Environment`, read with
a Sum statistic for the spend. They go under `unified_kg_rag/query` with the task's
`Environment` and the `Strategy` that ran (the requested one for a query
that failed before one did; `invalid` for a refused input that names no
strategy). Their log properties, for Logs Insights (no metric dimension,
each a billed series): the `namespace` (the key of the ingestion records too),
a failure's `error_class`, and what the query was let spend, each when set:
its answer's `effort` and the limits in force, `limits.max_model_calls` and
`limits.max_input_tokens` (the config's, lowered by its own; the query span
carries them as `kg_rag.effort` and `kg_rag.limits.*`). A record with
`query_limited` 1 thus names the limit that cut it, and cost reads by effort
level. `QueryFailures` and the "Query outcomes" widget (the outcomes,
`query_limited` included, and `query_throttled_requests`, as sums) read them; where no surface
publishes them, the alarm stays OK and the widget empty.

The dashboard also lists every alarm's state, plots the stores' own signals
(OpenSearch CPU, heap, indexing and search rates, 5xx and queues; Neptune CPU
and freeable memory per writer and reader, replica lag, Gremlin requests and
errors; the doc-status table's consumed capacity and throttles), and plots
stage durations, task memory, CPU and disk, the
run's LLM tokens and calls by stage and its response-cache hits, Bedrock
calls, throttles and latency by model, query latency, the document outcomes
of each run (failed, skipped, excluded, deleted, retrying, without claims),
the incremental degradations no alarm watches
(`total_documents_deferred`, `community_rebuild_recommended`,
`community_growth_ratio`, `runs_since_clustering`, `rebuild_due_reasons`,
`total_records_not_stored`, `underived_items`), and a partial RAPTOR summary
tree (`total_tree_summaries_failed`, `total_tree_uncovered_leaves`; emitted
as the `summary_tree` stage finishes).

Corpus coverage metrics, one value per run (Sum):

| Metric | Emitted after | Counts |
|---|---|---|
| `total_files_failed` | `document_loading` | Corpus files that failed to parse or load, and files and folders that could not be read, one each (kept, not deleted) |
| `total_files_skipped` | `document_parsing` | Corpus files of a type no loader reads (kept, not deleted) |
| `total_documents_excluded` | `document_loading` | Changed documents no longer retried (`indexing.max_document_failures`) |
| `total_documents_deleted` | `indexing` | Documents removed as gone from the corpus or of a retired scope |
| `total_documents_failed` | run end | Documents recorded `FAILED` (JSON `failed_documents`) |
| `total_documents_retrying` | run end | Documents failed again for an error not their own (JSON `documents_retrying`) |
| `total_documents_without_claims` | run end | Documents indexed without some claims (JSON `documents_without_claims`) |
| `total_units_failed` | run end | Text units a stage failed on, full builds included (JSON `units_failed`) |
| `total_unrecognised_claim_statuses` | `claim_extraction` | Extracted claims whose status the model wrote outside the words the claim reader knows (stored as `unknown`) |

Model usage metrics, emitted right after each stage that called a model,
sent a Bedrock request (an embedding-only stage such as `indexing`) or was
served from the LLM response cache (Sum; a model-free stage emits none,
so it creates no metric series, and an embedding-only stage no calls or
token series). They come from the app's own usage
accounting, tracing on or off, and count only this deployment's runs, unlike
the account-wide Bedrock widgets; `run-ingestion --output-format json` has the
same counts in `token_usage`:

| Metric | Counts |
|---|---|
| `llm_calls_<stage>` | Model calls that returned (retries included, failed calls not) |
| `llm_input_tokens_<stage>` | Input tokens the responses reported, prompt-cache reads and writes included |
| `llm_output_tokens_<stage>` | Output tokens the responses reported |
| `llm_throttles_<stage>` | Requests Bedrock throttled (HTTP 429), each attempt once: resent inside a call or the last attempt of a failed one; the language, embedding and rerank models' alike (and an Ollama or OpenAI-compatible server's HTTP 429s) |
| `llm_throttles`, `llm_requests` | The throttled requests and every request sent to Bedrock (each attempt once, the embedding and rerank models' too: `sent_requests` in `token_usage`), summed over the stages: `BedrockThrottling` reads their ratio |
| `llm_cost_usd` | The USD the stage's model calls cost at `models.prices` (`usage_cost_usd`), only when every model it called has a price, summed over the stages by the "LLM cost" widget: the counterpart of `processing.max_run_usd` |
| `llm_cache_hits` | Responses the run's LLM response cache served instead of a call (a resumed stage), chunk-boundary and community report answers the extraction store served, and description summaries a full build took from their stored copies, summed over the stages |

To check them against Bedrock's own counts, compare a run's sums with the
metrics of the `AWS/Bedrock` namespace for its models over the run's window
(other callers of the same models in the account and region count there
too): `llm_output_tokens_<stage>` with `OutputTokenCount`, and
`llm_input_tokens_<stage>` with `InputTokenCount` +
`CacheReadInputTokenCount` + `CacheWriteInputTokenCount`. The app's input
tokens include the prompt-cache reads and writes, which Bedrock reports
apart from `InputTokenCount` (`token_usage` has them apart too:
`cache_read_input_tokens`, `cache_write_input_tokens`), so with prompt
caching on `InputTokenCount` alone falls well short: about half of the
input on a run whose calls share a long prompt prefix. Calls compare less
exactly. `Invocations` counts every request Bedrock accepted, those that
later failed included, and not throttled ones, while `llm_calls` counts
each returned call once: a call botocore resent after a read timeout or a
server error is one call but several invocations (`request_retries` in
`token_usage`), a call that failed in the end before its response started
is in `failed_calls` only,
and calls made outside a usage scope (the `run-eval`
[warm-up queries](./reference/evaluation-output.md#comparison), scripts) are not counted. How far
the two counts were apart on real runs:
[Defaults and evidence: Usage records against the bill](./concepts/defaults-and-evidence.md#usage-records-against-the-bill).

### Where each threshold comes from

AWS publishes recommended thresholds for some of these metrics; the others
are this stack's own choices, not measured, which the table says.

| Alarms | Threshold | Source |
|---|---|---|
| `OpenSearchClusterYellow`, `OpenSearchJvmPressure`, `OpenSearchOldGenJvmPressure`, `OpenSearchHighCpu`, `OpenSearchNodesMissing`, `OpenSearchShardsHigh`, `OpenSearch5xxShare`, `OpenSearchWriteQueue`, `OpenSearchSearchQueue`, `OpenSearchSearchRejections`, `OpenSearchIndexWritesBlocked`, `OpenSearchAutomatedSnapshotFailure`, `OpenSearchKmsKeyError`, `OpenSearchKmsKeyInaccessible`, the `OpenSearchMaster*` alarms | As in the tables above | AWS: [Recommended CloudWatch alarms for Amazon OpenSearch Service](https://docs.aws.amazon.com/opensearch-service/latest/developerguide/cloudwatch-alarms.html) |
| `OpenSearchClusterRed` | Red in a 5-minute period | AWS recommends 1 minute; 5 minutes here |
| `OpenSearchFreeStorageLow` | 40% of `opensearch_volume_gib` free | AWS recommends 25% per node; 40% gives time to resize before the write block |
| `OpenSearchWriteRejections`, `OpenSearchIndexingPressureRejections` | New rejections in 3 consecutive minutes | AWS recommends any new rejection in a minute; the bulk writer retries a rejected write, so only sustained rejections alarm. The indexing-pressure counters are where OpenSearch 7.1+ counts most bulk 429s ([AWS knowledge center: resolve 429 errors](https://repost.aws/knowledge-center/opensearch-resolve-429-error)) |
| `IngestionTaskEphemeralStorage` | 90% for 5 minutes | AWS's recommended Container Insights alarm |
| `IngestionTaskMemory`, `QueryTaskMemory` | 90% for 3 minutes | This stack's choice: shorter than the disk alarm, since memory fills faster and an over-limit task is killed at once |
| `NeptuneHighCpu`, `NeptuneReaderHighCpu` | 90% average for 15 minutes | This stack's choice: AWS publishes no recommended Neptune CPU alarm, and a bulk edge write saturates the writer by design |
| `NeptuneLowFreeableMemory` | 1/32 of the instance's memory (512 MiB on `db.r6g.large`), 512 MiB on Serverless at its maximum | This stack's choice |
| `NeptuneReplicaLag` | 1 s, 3 consecutive 5-minute periods | This stack's choice: readers share the writer's storage and normally lag it by far less |
| `NeptuneGremlinErrors` | Any error in 3 consecutive minutes | This stack's choice: retried write conflicts come in short bursts |
| `BedrockThrottling` | 10% of the deployment's requests, in a period of at least 50 | This stack's choice, neither value measured: a throttled request is retried, so it costs run time, not results |
| `QueryLatencyHigh` | `query_latency_alarm_seconds` (60) at p90, 2 of 3 periods | This stack's choice; set it to the latency your users accept |
| `QueryFailures` | 10% of queries, in a period of at least 10, 2 of 3 periods | This stack's choice: the share AWS uses for OpenSearch 5xx; the minimum of 10 queries is not measured (one failed query on a quiet host must not page) |
| The pipeline alarms, `DocStatusWriteThrottled`, `DocStatusReadThrottled`, `DocStatusSystemErrors`, `NeptuneServerlessAtMaxCapacity` | Any occurrence (at maximum capacity: 3 periods) | Each is a loss or a limit nobody should miss |

## Query deadlines and model timeouts

A query has two bounds ([Querying](./guides/query.md#query-deadline)):

- **The query deadline**, `search.query_timeout_seconds` (default 180 s):
  everything from the input guardrail to the saved answer. Past it the query
  raises `QueryTimeoutError` (or, under `processing.ignore_errors`, returns
  the error answer) and its asyncio tasks are cancelled. A Bedrock call
  already sent from a worker thread cannot be interrupted: its attempt in
  flight runs on (at most `model_timeout_seconds`), but no resend follows
  it past the deadline, neither botocore's nor the framework's transient
  retries, and `run-rag` exits without waiting for it.
- **The query's model clients**: `search.model_timeout_seconds` (default
  90 s) per request and `search.model_max_attempts` (default 2) botocore
  attempts, for query-time LLM calls, query embeddings and Bedrock rerank. A
  stalled call fails after about `model_max_attempts x model_timeout_seconds`.
  A stream must also send its first chunk within `model_timeout_seconds`:
  any chunk counts, so a reasoning model that streams its reasoning (inline
  `<think>` or Ollama's native thinking) is not cut off while it reasons.
  Until answer text arrives, a stream is retried on a transient error as an
  unstreamed call is, on every provider: a connection dropped while the
  model reasons, a Bedrock stream's throttling or model-stream error event,
  an OpenAI-compatible stream's `server_error` event, or a stall after a
  chunk without text (it fails at the client's read timeout with the
  model's error, which names the timeout, not `QueryTimeoutError`). On an
  OpenAI-compatible server the client retries a call until its response
  starts and the framework only a stream that fails after that, so the
  attempts are not multiplied.

Ingestion calls use their own client: a 330 s read timeout and
`retry.model.client_max_attempts` (default 6) botocore attempts, bounded by
`BatchProcessor`'s call timeout, which is that read timeout (an abandoned
call sends no resend, and its item is retried once it ended); an item that
still fails is retried
under `retry.ingestion_item`.

**Tuning.**

| Symptom | Change |
|---|---|
| Answers that need long generation (high `aws.bedrock.default_effort`, long `models.default_max_output_tokens` answers) fail with a read timeout | Raise `search.model_timeout_seconds` above the longest answer call, and `search.query_timeout_seconds` to at least about twice it |
| `drift`, or `global` over many reports, fails with `QueryTimeoutError` | Raise `search.query_timeout_seconds` (DRIFT makes up to 27 LLM calls); if those calls are throttled, lower `search.max_concurrency` instead |
| `drift` runs with the comprehensive answer (`search.answer_prompt_style: {drift: comprehensive}`) | Raise `search.query_timeout_seconds` to about 300 s first (see [*DRIFT near the deadline*](#drift-near-the-deadline) below) |
| A serving layer must answer or fail fast | Lower `search.query_timeout_seconds` to its own request timeout, minus the time it needs to respond |
| One query must not cost more than a set number of model calls or input tokens (a public endpoint, an agent's tool calls) | Set `search.query_max_model_calls` / `search.query_max_input_tokens`; a caller may lower them per query (`RAGInput.limits`, the MCP tools' `limits`). `global`, `drift` and `iterative` then answer from what fits (`metadata.degraded`, reason `query_limit`) ([Query limits](./guides/query.md#model-call-and-input-token-limits)) |
| `run-eval` reports queries failed with `QueryTimeoutError` | Throttling, usually: see below |

**Why these defaults.** A non-streamed answer can spend most of a query in
one read, so 90 s gives one request room for the slowest whole query, and 180 s (`model_max_attempts x model_timeout_seconds`) lets a
call that stalls once be answered by its second attempt; a third attempt
would start only after the deadline. The query times behind them:
[Defaults and evidence](./concepts/defaults-and-evidence.md#query-deadlines-and-model-timeouts).

<a id="drift-near-the-deadline"></a>**DRIFT near the deadline.** The
comprehensive DRIFT answer runs close to the 180 s deadline, and past it
under a concurrent load
([evidence](./concepts/defaults-and-evidence.md#query-deadlines-and-model-timeouts)).
So DRIFT keeps the concise answer by default, and a deployment that routes to DRIFT
(`search.auto_routable_strategies`), serves it under load or gives it the
comprehensive answer should set `search.query_timeout_seconds: 300` (with
`model_timeout_seconds` 90 s and two attempts, a stalled call still fits).
The deadline is one setting for every strategy: a per-strategy deadline is
not offered, because an `auto` query learns its strategy only after the
router call, inside the deadline that has already started, and the streamed
path fixes its deadline before the first chunk. A service that wants a
short deadline for `local`/`mix` and a long one for `drift` runs two chains
with two configurations (or two `run-rag` invocations) and sends each
strategy to its own.

**With the Bedrock quota.** Bedrock reserves input plus `max_tokens` of each
request against the model's tokens-per-minute (TPM) quota when the request
starts, and throttles requests past it. A throttled query call is retried by
botocore's adaptive mode within `search.model_max_attempts`, then with
backoff by the query-chain retry (`retry.model.max_attempts`,
`retry.model.max_total_seconds`), and every retry waits inside the query deadline.
So a quota too small for the query load shows up as `QueryTimeoutError`
rather than as slower answers: `run-eval` keeps `processing.max_concurrency`
queries in flight, each with up to `search.max_concurrency` model calls (the
global map step, DRIFT). Lower `processing.max_concurrency` for the
evaluation, lower `models.default_max_output_tokens` (it is reserved
whether used or not; the short query calls reserve `search.output_ceilings`
instead), or ask for a higher quota; raising the deadline only
lets queries queue longer. For `run-eval`, which publishes no query
metrics, the `throttled_requests` of its usage (the summary's
`usage.answer_generation`, each answer's `usage`) or the dashboard's "Bedrock throttles (all models)" widget (every
caller in the account and region) shows whether this is the cause. For
`run-rag`, `run-mcp-server` and `run-console` with `--metrics-sink
cloudwatch`, the "Query outcomes" widget (`query_throttled_requests`: the
requests Bedrock throttled for this deployment's queries) does too. The
`BedrockThrottling` alarm reads the ingestion stages' requests only.

## Query access and tenant isolation

Queries (`run-rag`, `run-eval`, an embedded `GraphRAGChain`) get their own
task definition and role (`QueryTaskDefinitionArn`, `QueryTaskRoleArn`; see
[`iac/README.md`](../iac/README.md#4-query-from-inside-the-vpc)): Neptune
`connect` and `ReadDataViaQuery`; OpenSearch `GET`/`HEAD` and `POST` only on
`<index>/_search`, with an explicit deny for deeper paths that end in
`_search` but write (`POST <index>/_doc/_search` creates a document);
Bedrock model, rerank and guardrail calls; and the cache bucket's `eval/`
prefix. It has no DynamoDB access and cannot write or delete in either store.
Do not query with the ingestion task definition (its role can delete); a
serving layer of your own should assume a role with the same grants. Under
fine-grained access control, give it `indices:data/read/search`,
`indices:admin/mappings/get` (the embedding-model check) and
`indices:monitor/settings/get` (searches sized by the live index's
`max_result_window` / `max_terms_count`) on the package's indices; without
the last two a query still runs and logs one warning for each.

The query task reads the graph through the Neptune cluster's reader
endpoint, the ingestion task writes through the cluster (writer) endpoint.
With `neptune_instances` above 1 the reader endpoint spreads queries over
the read replicas and keeps them off the writer an ingestion is busy with;
a single-instance cluster (the dev default) routes it to the writer. A
replica applies the writer's changes after a short lag (typically well
under a second, longer while the writer is loaded), so a query started the
moment an ingestion finishes may not yet see its last writes: wait a few
seconds, or check the Neptune metric `ClusterReplicaLagMaximum` (the one the
`NeptuneReplicaLag` alarm reads) before an evaluation that must read a
just-finished build. OpenSearch is unaffected (one endpoint).

**The namespace is a naming separation, not an access-control boundary.**
`RAGInput.namespace` / `--namespace` selects the indices and labels a query reads
(validated so it cannot widen the target), but any holder of the query role
can name any namespace. A multi-tenant serving layer must set it server-side
from the authenticated principal (a tenant claim in the caller's token),
never from a request field. To isolate tenants in the infrastructure:

- OpenSearch: one query role per tenant whose `es:ESHttpGet`, `es:ESHttpHead`
  and `es:ESHttpPost` resources name only its indices
  (`<domain ARN>/graphrag-*-<namespace>` and `<domain ARN>/graphrag-*-<namespace>/*`;
  pick namespaces that never end in `-<another namespace>`, or distinct index
  prefixes), keeping the deny on the document and bulk APIs. For document- or
  field-level rules, enable fine-grained access control and map each tenant
  role to an OpenSearch role limited to `*-<namespace>*`.
- Neptune: IAM authorizes a whole cluster, so a tenant whose graph others must
  not read needs its own cluster (one deployment or `env_name` per tenant).
- Bedrock and the guardrail are shared and hold no tenant data.

The `structured` strategy needs no other grant: its graph queries are
reads (`neptune-db:ReadDataViaQuery`), compiled by code, scoped to the
query's namespace label and checked before they are sent
([guide](./guides/structured-queries.md#safety)). Each carries a
server-side `evaluationTimeout` (`search.structured.store_timeout_seconds`,
10 s, at most 90% of `search.store_timeout_seconds`); Neptune also applies its
cluster's `neptune_query_timeout` (120 s by default), and with the lab-mode
`StrictTimeoutValidation` refuses a per-query timeout above it.

## Observability

Tracing is set up in [Observability](./guides/observability.md) (enable
tracing; the Jaeger, Langfuse, Phoenix and CloudWatch recipes; export
limits, private VPCs and privacy) and the [Telemetry reference](./reference/telemetry.md)
(trace shape, span attributes, the per-query audit record, usage counters).
Each query writes one audit record on the `unified_kg_rag.audit` logger (who
asked, the index build and settings it read, the ids it rests on, its models,
usage, cost and outcome; ids and digests, no text): on the CDK stacks it
lands in the task's log group with the other logs, under its retention
period ([fields](./reference/telemetry.md#audit-record)).

## Common errors

Error messages are in [Troubleshooting](./troubleshooting.md): a short FAQ
and every error message with its meaning and action, grouped by area
([Configuration and start-up](./troubleshooting.md#configuration-and-start-up),
[Credentials and models](./troubleshooting.md#credentials-and-models),
[Stores](./troubleshooting.md#stores-connection-permissions-requests),
[Ingestion runs and the doc-status registry](./troubleshooting.md#ingestion-runs-and-the-doc-status-registry),
[Queries](./troubleshooting.md#queries)).

### Local mode

Local-mode errors are in [Troubleshooting: Local mode](./troubleshooting.md#local-mode).
