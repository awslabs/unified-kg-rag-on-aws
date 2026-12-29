# Getting started on AWS

> 🇰🇷 한국어판: [aws.ko.md](./aws.ko.md)

This page takes you from a fresh checkout to a first ingestion and query
against an Amazon Neptune cluster and an Amazon OpenSearch domain you already
have. The framework connects to services that **already exist** and never
creates them. To provision the whole stack instead, use the bundled CDK app in
[`iac/`](../../iac/README.md) ([Quick start](../../iac/README.md#quick-start));
its stores are VPC-only, so the CLIs run there as tasks that receive the
endpoints as environment variables
([After deploy](../../iac/README.md#after-deploy)). To try the framework
without an AWS account, see [Getting started locally](./local.md).

## Prerequisites

You need Python, uv, AWS credentials with Bedrock access, and the services
below.

### Runtime

- **Python 3.11.5 – 3.13**
- **[uv](https://docs.astral.sh/uv/)** (recommended package manager; `pip` works too)

### AWS services

[Local mode](../guides/local-mode.md) replaces each of them with a local
component.

| Service | Required? | Used for |
|---|---|---|
| **Amazon Bedrock** | Yes | Every LLM call, embeddings and reranking ([Required models](#required-models)) |
| **Amazon Neptune** | Yes | The knowledge graph and multi-hop traversal at query time |
| **Amazon OpenSearch** | Yes | Vector and BM25 lexical indices (text units, entities, community reports, relationships, claims) |
| **Amazon S3** | Only for `--s3-sync` or `s3://` paths | Stage-cache sync, `s3://` datasets and the CDK corpus |
| **Amazon DynamoDB** | Only for incremental indexing | The document-status registry that diffs the corpus by content hash |

### Network and versions

- **Reach both stores from the CLI host.** A Neptune cluster takes
  connections only from inside its VPC, so run the CLIs on a host in that
  VPC (or one connected to it through a VPN, peering or a tunnel), with
  security groups that let it reach Neptune's port and the OpenSearch
  domain. A host outside the VPC cannot connect.
- **OpenSearch.** Tested on OpenSearch 2.19, the version the CDK domain
  runs, and on 2.13. The opt-in on-disk vector keys need 2.17 or later, and
  faiss with the default `cosinesimil` space 2.19
  ([Operator Runbook: On-disk vector storage](../operations.md#on-disk-vector-storage)).
- **Neptune.** The CDK app does not pin an engine version (a new cluster
  starts on Neptune's default); the client is `gremlinpython` below 3.8, so
  an engine needs TinkerPop below 3.8
  ([`iac/README.md`](../../iac/README.md#configuration-cdkjson-context---c-keyvalue)).

## Required models

Ingestion, queries and evaluation call these Bedrock models (the code
defaults; a model you configure replaces the one in its row):

| Role | Default model id | Config key |
|---|---|---|
| Default tier (extraction, gleaning, community reports, answers) | `anthropic.claude-sonnet-5-5` | `models.default` |
| `run-eval` LLM judges (only when an LLM judge runs) | `anthropic.claude-opus-5-5` | `models.roles.evaluation` |
| Fast tier (chunking, translation, summarization, routing, map steps) | `anthropic.claude-haiku-5-5` | `models.fast` |
| Embeddings (indexing, queries and evaluation) | `amazon.titan-embed-text-v2:0` | `models.embedding.model_id` |
| Reranking | `cohere.rerank-v3-5:0` | `models.rerank` |

- **First call of a model.** In a commercial region these models need no
  access request: an account's first call of a third-party one (Claude and
  Cohere Rerank) subscribes the account to it through AWS Marketplace and
  accepts its license terms
  ([Request access to models](https://docs.aws.amazon.com/bedrock/latest/userguide/model-access.html)).
  Make that call with a role that has `aws-marketplace:Subscribe` and
  `aws-marketplace:ViewSubscriptions`, in an account with a valid payment
  method; once the account is subscribed, a role without them, such as the
  CDK task roles, can call the model too. A Claude model older than Opus 4.7,
  such as Haiku 4.5, also needs Anthropic's use case form, once per account.
  In AWS GovCloud (US), request access on the Bedrock console's
  **Model access** page.
- **Check before a long run.** With any of this missing, calls can succeed
  for up to 15 minutes and then fail with `AccessDeniedException`. For a
  model the account is subscribed to, this prints `AVAILABLE`:

  ```bash
  aws bedrock get-foundation-model-availability --region us-west-2 \
    --model-id anthropic.claude-sonnet-5-5 \
    --query agreementAvailability.status --output text
  ```

- **Region.** Every Bedrock call is sent to `aws.bedrock.region_name`
  (default: `aws.region_name`, `us-west-2`, which offers all five); by default
  Bedrock may process it in another one
  ([Where model calls are processed](#where-model-calls-are-processed)). Where
  rerank models are missing (for example `ap-northeast-2`), point it at a
  region that has them or set `providers.rerank.kind: none` (with a corpus
  indexed in another language than English, choose the
  [embedding model](../guides/multilingual.md#embedding-model) too); a private
  VPC whose only Bedrock route is its VPC endpoint must keep its own region.
- **Inference profiles.** Most regions serve Claude Sonnet 5.5 and Haiku 5.5
  only through a cross-region inference profile: grant
  `bedrock:ListInferenceProfiles` (if no profile resolves, model creation
  fails with a message that says what to change).
- **Permissions.** See [IAM permissions](#iam-permissions); reranking needs a
  statement of its own.

The [Model Catalog](../reference/models.md) lists every curated model and its
limits; [Model selection notes](../reference/models.md#model-selection-notes)
explain the two model tiers and how to change a role's model.

### Where model calls are processed

Your documents, the questions and the answers are part of the model calls. An
inference profile decides where Bedrock processes a call, not the region it is
sent to:

| `aws.bedrock.enable_global_profile` | Profile used | Claude calls are processed in |
|---|---|---|
| `true` (default) | the model's `global.` profile | any commercial AWS region, worldwide |
| `false` | the first there is: the profile of the region's country (`us.`, `ca.`, `jp.`, `au.`, `in.`), none where the region serves the model itself, the profile of its geography (`eu.`, `apac.`) | the regions of that country, the region alone, or the regions of that geography |

With a data residency requirement, set the region and turn the global profile
off:

```yaml
aws:
  bedrock:
    region_name: eu-central-1
    enable_global_profile: false
```

- **Nothing falls back to a global profile.** Where a model has none of the
  three, creating it fails before a call is sent. The message lists the
  profiles there are and the models of that provider the region serves itself.
- **An id you write wins.** A model id with a prefix (`global.anthropic...`) or
  an ARN under `models` is called as given, whatever the setting is.
- **Regions with the default Claude models.** The regions of the United States,
  Canada, the European Union, Zurich, Tokyo, Osaka, Sydney and Melbourne have
  such a profile, and London serves the models itself. Seoul,
  Singapore and São Paulo, among others, have only the global one, and Mumbai
  and Hyderabad have `in.` for Haiku 5.5 but not for Sonnet 5.5: there, choose
  other models ([below for Seoul and Singapore](#seoul-and-singapore)), another
  region, or a [model server of your own](../guides/local-mode.md#providers). The
  [availability table](https://docs.aws.amazon.com/bedrock/latest/userguide/models-region-compatibility.html)
  of AWS is current.
- **Embedding and reranking.** The default ones run in the region the call is
  sent to. `cohere.embed-v4:0` follows the setting where it has no on-demand
  throughput ([Model Catalog](../reference/models.md)).
- **Guardrail.** One created with a guardrail profile is evaluated in any
  region of its geography, whatever the setting is ([Cross-Region guardrail
  inference](https://docs.aws.amazon.com/bedrock/latest/userguide/guardrails-cross-region.html));
  the one `iac/` creates has none.
- **What it costs.** AWS prices a global profile about 10% below one of a
  geography and routes its calls over more regions. A region that serves a
  model itself bounds the throughput by its own capacity. Each of the three
  has a quota of its own: check the one you switch to.
- **Enforcing it.** Deny `aws:RequestedRegion` = `unspecified` in an IAM or
  service control policy, which refuses global profiles whatever the
  configuration says
  ([Global cross-Region inference](https://docs.aws.amazon.com/bedrock/latest/userguide/global-cross-region-inference.html)).
- **What stays.** The stores, the S3 cache and the logs stay in their own
  regions, and changing the setting neither re-extracts nor re-indexes
  anything. Where Bedrock stores prompts to detect abuse, it does so in the
  region that processed the call
  ([Geographic cross-Region inference](https://docs.aws.amazon.com/bedrock/latest/userguide/geographic-cross-region-inference.html)).

#### Seoul and Singapore

Seoul (`ap-northeast-2`) serves Claude Opus 5.5, Opus 5 and Sonnet 5 itself, and
Singapore (`ap-southeast-1`) Claude Sonnet 5: called there, a request
[does not leave the region](https://aws.amazon.com/blogs/machine-learning/introducing-anthropic-models-on-amazon-bedrock-for-in-region-inference-in-seoul-and-singapore/).
Name such a model for both tiers, as the default ones have only a global
profile there. For Seoul:

```yaml
aws:
  bedrock:
    region_name: ap-northeast-2
    enable_global_profile: false
models:
  default: anthropic.claude-opus-5-5   # or anthropic.claude-sonnet-5
  fast: anthropic.claude-sonnet-5
  roles:
    evaluation: anthropic.claude-sonnet-5   # run-eval's judge, not the answer model
providers:
  rerank:
    kind: none   # no Bedrock rerank model in either region
```

The default embedding model runs in Seoul. In Singapore, use
`anthropic.claude-sonnet-5` for both tiers and for the judge
(`models.roles.evaluation`), and
`models.embedding.model_id: cohere.embed-multilingual-v3`, which reads only the
first 512 tokens of a chunk, so make the chunks that short. To keep reranking,
run it in your own process with
[`cross_encoder`](../guides/local-mode.md#providers).

## Install

```bash
git clone https://github.com/awslabs/unified-kg-rag-on-aws.git
cd unified-kg-rag-on-aws
uv sync --no-dev --extra eval --extra viz  # or: pip install -e '.[eval,viz]'
```

`--no-dev` leaves out the contributors' test and lint tools, which `uv sync`
and `uv run` install without it. `uv sync` is exact: it installs the extras
it is given and removes the others, so `uv sync --extra docx` after the
command above would uninstall `eval` and `viz`. Add an extra to the command
you ran, or pass `--inexact` to keep what is installed (`uv sync --inexact
--extra docx`, the form the pages and error messages give). Without a
clone, install the package from PyPI into Python 3.11.5–3.13: `pip install
'unified-kg-rag-on-aws[eval,viz]'` (in a uv project created with `uv init --python 3.12`,
`uv add 'unified-kg-rag-on-aws[eval,viz]'`: `uv add` does not check a
package's upper Python bound, so a project that allows a newer Python
installs it there, untested). Each GitHub release also attaches the
wheel and sdist, with their SHA-256 checksums and a build provenance
attestation (`gh attestation verify <file> --repo
awslabs/unified-kg-rag-on-aws`); install that wheel with `pip install
'<wheel file>[eval,viz]'`. `uv sync` alone installs ingestion and
queries; optional features come as
extras (this page names the ones a deployment uses), and without its extra
the command that needs it stops with exit `2`, naming it. The two above:

- **`eval`**: the opt-in RAGAS judge of `run-eval` (ragas, datasets,
  pandas; [Evaluators](../guides/evaluate.md#evaluators)). The default,
  LLM-free evaluators need no extra.
- **`viz`**: pyvis for `run-visualization`'s interactive graph ([Visualization](../guides/visualize.md)); the static charts need no extra.

**Markdown and HTML** are parsed without an extra: Markdown as written, HTML
through the standard library's parser. The `unstructured` extra is the richer
parser of both and reads them in place of the core readers when installed
(`uv sync --inexact --extra unstructured`; it requires `unstructured>=0.27.37`: 0.24.1
fixed URL-partitioning SSRF and unescaped markup, 0.27.37 allows a patched filelock). **Word** (`.docx`) files
need the `docx` extra (`uv sync --inexact --extra docx`); without it ingestion skips
them with one warning naming the extra. See
[source formats](../troubleshooting.md#which-source-formats-are-read).

The `unstructured` extra tokenizes with a spaCy model (`en_core_web_sm`) that
it downloads from GitHub at the first Markdown or HTML file. Without network
access, install it beforehand, once, where the network is reachable:
`python -c "from unstructured.nlp.tokenize import sent_tokenize; sent_tokenize('Ready.')"`,
or, from a checkout, `python scripts/install_spacy_model.py`, which retries the
download and checks the SHA-256 unstructured pins (the image build uses it).
Otherwise the first such file waits up to 120 s and fails, and every later
one of the run fails at once with the same error.

The deployed image (`docker/Dockerfile`) installs neither extra (`unstructured`
adds about 200 MB): build with `--build-arg UV_EXTRAS="--extra docx"` to read
Word files, or `"--extra unstructured"`, which also installs the spaCy model
in the image (a task in the private VPC cannot download it). It leaves out
`eval` as well: add `"--extra eval"` to run the ragas judge on the query task. The image's
`docker/config.yaml` holds no endpoints; the CDK task definitions inject them.

**OWL/RDFS ontologies** as the extraction schema need the `ontology` extra
(`uv sync --inexact --extra ontology`; [Ontology](../guides/ontology.md#install)).

## Authentication

1. **AWS credentials** come from the standard credential chain:
   `aws.profile_name` names a profile, `null` uses the default chain (env
   vars, instance role, ...). Neptune signs with SigV4 when
   `aws.neptune.use_iam: true`.
2. **OpenSearch** uses IAM (`aws.opensearch.use_iam: true`) or, with
   `use_iam: false` (the default), a username and password in a `.env` file
   (copy `.env-template`), which the `run-*` CLIs load:

   ```bash
   UKR__AWS__OPENSEARCH__USERNAME=your_opensearch_username
   UKR__AWS__OPENSEARCH__PASSWORD=your_opensearch_password
   ```

   One method only: `use_iam: true` with a username or password set fails
   validation, since the signed requests would ignore them.

## IAM permissions

The principal running the CLIs needs Bedrock (`InvokeModel`,
`InvokeModelWithResponseStream` and `CountTokens` for your model ids and
embeddings; without `CountTokens` token counts are estimated), Neptune
(connect / SigV4 with `use_iam: true`), OpenSearch (read and write the
configured indices), S3 (the configured bucket) and DynamoDB (with incremental
indexing). An account's first call of a third-party model also needs two AWS
Marketplace actions ([Required models](#required-models)). Three Bedrock
actions need statements of their own:

- **`bedrock:Rerank` on `Resource: "*"`.** The Rerank API authorizes against
  another resource shape than `InvokeModel`, so a statement scoped to model or
  inference-profile ARNs denies it (the CDK task role grants it separately).
  Without it every query logs `Reranking failed: ...` at ERROR and returns
  the fused results unreranked (`metadata.rerank.status: failed`); if you
  cannot grant it, set `providers.rerank.kind: none`.
- **`bedrock:ListInferenceProfiles` and `bedrock:ListFoundationModels` on
  `Resource: "*"`**, account-level reads the model resolver makes. The second
  only [without the global profile](#where-model-calls-are-processed), to find
  the models the region serves itself; without the grant it looks for a profile
  alone.
- **`bedrock:ApplyGuardrail`** on the guardrail's ARN
  (`arn:aws:bedrock:<bedrock region>:<account>:guardrail/<id>`), when a
  [guardrail](../guides/guardrail.md) is set.

## First run

Copy the template, then set the two store endpoints in `config.yaml`
(`aws.neptune.endpoint`, `aws.opensearch.endpoint`) and `aws.region_name`
when the stores are not in `us-west-2`. For a domain that authorizes IAM
(SigV4) requests, also set `aws.opensearch.use_iam: true`; the default
`false` uses the username and password from `.env`
([Authentication](#authentication)):

```bash
cp config-template.yaml config.yaml
```

`uv run` runs the CLIs in the project environment; with `pip`, activate the
virtual environment instead and drop the `uv run` prefix. Index a corpus,
then query it with a GraphRAG or a LightRAG strategy:

```bash
uv run --no-dev run-ingestion --source-directory ./source --config-path config.yaml
uv run --no-dev run-rag --query "What are the main themes?" --search-strategy global --config-path config.yaml
uv run --no-dev run-rag --query "How are Alice and Acme related?" --search-strategy mix --config-path config.yaml
```

## Next steps

- [Configuration](../guides/configure.md): how the configuration loads, the
  settings most runs change, environment variables and what the logs contain.
- [Ingestion](../guides/ingest.md) and [Querying](../guides/query.md):
  stages, resume and rebuild, filters; which strategy to use is in
  [Retrieval](../concepts/retrieval.md).
- [Incremental indexing](../guides/incremental.md): re-index
  only new and changed documents.
- [Evaluation](../guides/evaluate.md) (`run-eval`),
  [Visualization](../guides/visualize.md) (`run-visualization`) and
  [Domain adaptation](../guides/domain-adaptation.md) (`run-prompt-tuning`):
  score and compare strategies, render the exported graph, tune the prompts
  to your corpus.
- [`iac/README.md`](../../iac/README.md#quick-start): deploy the whole stack
  with AWS CDK instead.
