# Model Catalog

Which Bedrock models the framework knows, how it shapes requests for each
provider, and how to describe a model it does not know. For the models a
default deployment calls and what an account's first call of one needs, see
[Required models](../getting-started/aws.md#required-models); for the two
model tiers and per-role overrides, see
[Model selection notes](#model-selection-notes) below; to add a model to the
curated table, see the
[Extension Guide](../guides/extend.md#15-extension-guide).

## Model ids and capability records

Model-id keys accept any Bedrock model id, or an inference-profile id such as
`us.anthropic.claude-sonnet-5-5` (used as-is). The models below have a curated
capability record (as do the older Claude 4.x ids Bedrock still serves: Haiku
4.5, Sonnet 4.5, Opus 4.1 and Opus 4.5). Any other id still
works: `anthropic.claude-*` ids get the request shape of their generation,
`openai.gpt-*` ids the GPT shape, and other providers a conservative Converse
request (no reasoning or sampling parameters, 32K window, 4K output), each with
one WARNING. Describe or correct a model with `aws.bedrock.model_overrides`
(keys are capability-record fields such as `context_window_size` and
`max_output_tokens`). The config load does not check the entries: an unknown
key or a wrong value fails with `LanguageModelError` when the model's record
is first read, as its model is built or a budget is sized, and an entry for a
model no role uses is never read:

```yaml
aws:
  bedrock:
    model_overrides:
      "amazon.nova-pro-v1:0":
        context_window_size: 300000
        max_output_tokens: 10000
```

Embedding and rerank model ids work differently: with the Bedrock providers
(the default `providers.embedding.kind` / `providers.rerank.kind`) they are a
closed list, and `model_overrides` does not apply to them. With a local
provider any model name is accepted (see
[Local mode](../guides/local-mode.md)). `models.embedding.model_id` accepts
`amazon.titan-embed-text-v2:0`, `amazon.titan-embed-text-v1`,
`cohere.embed-v4:0`, `cohere.embed-english-v3` or
`cohere.embed-multilingual-v3` (for a corpus indexed in another language than
English, see [Embedding model](../guides/multilingual.md#embedding-model));
`models.rerank` accepts
`cohere.rerank-v3-5:0` or `amazon.rerank-v1:0`. Any other id fails config
validation. The embedding dimension is written into the OpenSearch vector
mappings and checked against the model's record, so an unknown model has no
safe default; `models.embedding.dimension` picks among the
dimensions a listed model supports (Titan Embed V2: 256, 512 or 1024; Cohere
Embed v4: 256, 512, 1024 or 1536; unset uses the largest, each model's own
default), and the request asks the model for it under the provider's key
(Titan's `dimensions`, Cohere's `output_dimension`). Adding a model is a code change: a member in
`EmbeddingModelId`/`RerankModelId` (`domain/models/config/_models.py`) and a record in
`adapters/aws/bedrock_models.py`.

An embedding model is invoked on demand by the id in
`models.embedding.model_id` wherever it has on-demand throughput. Only in a
region without it does the factory resolve a cross-region inference profile,
the way language models do: the `global.` profile (with
`enable_global_profile`) or the geography profile. This applies to
`cohere.embed-v4:0`, which has on-demand throughput only in `us-east-1`,
`eu-west-1` and `ap-northeast-1`: there it keeps the bare id, in `us-west-2`
it runs through `us.`/`global.`, and in `ap-northeast-2` only through
`global.`. When no profile resolves where one is needed (global profile off,
or no `bedrock:ListInferenceProfiles` grant) the factory fails at model
creation with the remedy instead of on the first embed call. The index
metadata keeps the bare id, so switching between profile and on-demand
invocation needs no reindex.

## Curated language models

| Model id | Provider | Context / max output | Reasoning control |
| --- | --- | --- | --- |
| `anthropic.claude-sonnet-5-6` | Anthropic | 1M / 128K | adaptive, always on; `effort` low–max |
| `anthropic.claude-opus-5-6` ([needs a data retention mode](#models-that-need-a-data-retention-mode)) | Anthropic | 1M / 128K | adaptive, always on; `effort` low–max |
| `anthropic.claude-sonnet-5-5` (default) | Anthropic | 1M / 128K | adaptive, always on; `effort` low–max |
| `anthropic.claude-opus-5-5` | Anthropic | 1M / 128K | adaptive, always on; `effort` low–max |
| `anthropic.claude-haiku-5-5` | Anthropic | 1M / 128K | adaptive, on by default; `effort` low–max |
| `anthropic.claude-sonnet-5`, `anthropic.claude-opus-5` | Anthropic | 1M / 128K | adaptive, always on; `effort` low–max |
| `anthropic.claude-opus-4-8`, `anthropic.claude-opus-4-7` | Anthropic | 1M / 128K | adaptive, always on; `effort` low–max |
| `anthropic.claude-opus-4-6-v1` | Anthropic | 1M / 128K | opt-in (`RAGInput.effort`), adaptive; `effort` low/medium/high/max |
| `anthropic.claude-sonnet-4-6` | Anthropic | 1M / 64K | opt-in, adaptive; `effort` low/medium/high/max |
| `openai.gpt-6.3-astra` | OpenAI | 1.05M / 130K | `reasoning.effort` low–max, always on |
| `openai.gpt-6.2-astra`, `openai.gpt-6.2-sol`, `openai.gpt-6.1-terra` | OpenAI | 1.05M / 128K | `reasoning.effort` low–max, always on |
| `openai.gpt-6.1-sol` | OpenAI | 1M / 131K | `reasoning.effort` low–max, always on |
| `openai.gpt-6-astra`, `openai.gpt-6-sol`, `openai.gpt-6-luna` | OpenAI | 1.05M / 128K | `reasoning.effort` low–max, always on |
| `openai.gpt-5.6-sol`, `openai.gpt-5.6-terra`, `openai.gpt-5.6-luna` | OpenAI | 1.05M / 128K | `reasoning.effort` low–max, always on |
| `openai.gpt-5.5`, `openai.gpt-5.4` | OpenAI | 1.05M / 128K | `reasoning.effort` low–xhigh (Bedrock refuses `max`), always on |

Most regions serve all of these only through an inference profile. Only OpenAI's proprietary GPT models
are offered; the open-weight `gpt-oss` models are not.

An account's first call of one of them also subscribes the account to it,
which takes a role with `aws-marketplace:Subscribe` and
`aws-marketplace:ViewSubscriptions`
([Required models](../getting-started/aws.md#required-models)).

Four things differ for Claude 4.7-and-later models:

- **Most regions need an inference profile.** They ship without `ON_DEMAND`
  throughput there, so the bare model id is not invocable — a cross-region profile
  must resolve. Grant
  `bedrock:ListInferenceProfiles`; the adapter fails fast with the remedy if no
  profile resolves. With `enable_global_profile` on (the default) the `global.`
  profile is used, whose calls may be processed in any commercial region
  ([Where model calls are processed](../getting-started/aws.md#where-model-calls-are-processed)).
  With it off, the profile of the region's country is used (`us.`, `us-gov.`,
  `ca.`, `jp.`, `au.`, `in.`), else the model itself where the region serves it
  (as Seoul, Singapore and London do for
  [some](../getting-started/aws.md#seoul-and-singapore); read with
  `bedrock:ListFoundationModels`), else its geography's (`eu.`, `apac.`). One
  that takes the requests to another geography is not: where only that one is
  listed, as `us.anthropic.claude-sonnet-5-6` in Canada, the error names it,
  and configuring its id as the model chooses it.
- **`effort` replaces the thinking token budget.** `thinking_budget_tokens` is
  ignored for these models (the old `budget_tokens` request shape is rejected
  with a 400); set `aws.bedrock.default_effort` / `aws.bedrock.fast_effort` instead.
  A call uses `fast_effort` when its model is the fast tier's (`models.fast`,
  when that differs from `models.default`), otherwise `default_effort`; the shipped fast model,
  Claude Haiku 5.5, thinks adaptively, so `fast_effort` (default `low`) sets
  how much it reasons on fast-tier calls. A default-tier ingestion call uses
  `ingestion_effort` instead when it is set. One query sets its answer's
  effort with `RAGInput.effort`, which also turns reasoning on for a model
  that opts in (Opus 4.6, Sonnet 4.6) and leaves room for it under the
  answer's output ceiling; Claude Sonnet 5.5 always thinks, so only the level
  changes. `RAGInput.enable_thinking` is deprecated: it turns reasoning on at
  the tier's effort. A level the model does not accept (e.g. `xhigh` on Opus
  4.6 or Sonnet 4.6) fails fast; a query's `effort` is refused before any
  model call when its answer model does not take it or does not reason.
  Older Claude models (4.5 and before) take a thinking budget instead: a
  query's effort thinks on that level's (`EFFORT_THINKING_TOKENS`). On every
  family a query's effort raises the answer's max_tokens to that level's
  reasoning plus the answer's floor (1,024 tokens), never past the model's
  maximum; a tier's configured effort keeps `models.default_max_output_tokens`.
- **Sampling parameters are dropped.** `temperature`/`top_k` are not accepted
  and are omitted from requests automatically; steer behaviour by prompting.
- **Token estimates are scaled.** Their tokenizer counts roughly 1x-1.35x the
  tokens of older Claude models for the same text and CountTokens rejects
  them, so the local estimate (~4 characters per token for Latin text, one
  per Han, Hangul or Kana character, each other script at its rate in
  `shared/utils/scripts.py`) is
  multiplied by the record's `token_estimate_multiplier` (1.3) when sizing
  context budgets, and floored at the text's length at the characters per
  token measured for its language with this tokenizer, 10% over (the
  record's `tokenizer`, `claude-opus-4.7`: German and Vietnamese text count
  about twice the tokens the script rate says;
  [evidence](../concepts/defaults-and-evidence.md#token-estimate)). Override
  either per model with `aws.bedrock.model_overrides`. A model whose reported input tokens are
  twice the estimate or more (or half or less) over 20 calls logs one
  WARNING naming it.

OpenAI GPT models differ from Claude in these ways:

- They always go through the Converse API on a `us.`/`global.` inference
  profile (no `apac.`/`eu.` geo profiles, so outside the US they
  need `enable_global_profile: true`). The tier's effort (`aws.bedrock.default_effort` /
  `fast_effort`) is sent as
  `reasoning: {effort: ...}` (the flat `reasoning_effort` field is rejected).
- No Anthropic-only fields are sent (`thinking`, `output_config`,
  `anthropic_beta`), and sampling parameters, which Converse refuses for
  these models, are omitted.
- No prompt-cache marker is sent: AWS documents only implicit caching on
  Converse for these models. From GPT-5.6 on, that caching bills a prompt of
  1,024 tokens or more as a cache write, at 1.25 times the input price, and
  reads one back only for a request that starts with the whole of an earlier
  one, which two different questions or text units never do
  ([Prompt caching](https://docs.aws.amazon.com/bedrock/latest/userguide/prompt-caching.html)).
  So give these models a `cache_write_per_million_tokens` in `models.prices`;
  `run-ingestion --estimate` prices input without it.
- Bedrock CountTokens does not support them, so the retrieval context budget
  uses the local token estimate.
- GPT-6.3 Astra's record follows its model card and OpenAI's model page. Of
  it, only the output limit and the parameters Converse refuses were checked
  against Bedrock. If Bedrock refuses one of its effort levels, list those it
  takes in `aws.bedrock.model_overrides` (`supported_efforts`).

### Models that need a data retention mode

Claude Opus 5.6 needs an account whose Bedrock data retention mode is
`aws_review` (or the older `provider_data_share`). Under it AWS keeps the
model's inputs and outputs for up to 30 days and may review them, so settle
it with whoever owns the data before you set it. Any other account is refused
on every call, one that never set a mode included, unless it is approved for
zero data retention on the model: the run or query stops with a configuration
error naming this remedy (exit 2). The mode is set per region, in the one
Bedrock is called in, and has no console page
([Data retention](https://docs.aws.amazon.com/bedrock/latest/userguide/data-retention.html)):

```bash
aws bedrock get-account-data-retention --region us-west-2  # "inherit": never set
aws bedrock put-account-data-retention --mode aws_review --region us-west-2
```

The other models of the table need no mode to be set; those that keep flagged
traffic, such as GPT-6 Sol, refuse an account set to `none`. Claude Fable 5,
5.1 and 5.2 need `aws_review` too and are not offered.

## Prompt caching

On Claude models that support explicit prompt caching, the
end of each system prompt is marked as a cache checkpoint: a `cachePoint` block
on the Converse API (every inference profile) and `cache_control` on
InvokeModel. A system prompt shorter than the model's minimum checkpoint size
(512 tokens on Claude Sonnet/Opus 5.5 and 5.6, Haiku 5.5 and Opus 5, 1024 on
most others, 4096 on Claude Haiku 4.5 and Opus 4.5-4.7) gets no marker, because Bedrock would accept
it but cache nothing. Cache reads show up as `cache_read` in the response's
`usage_metadata.input_token_details`, and cached input tokens do not count
against the tokens-per-minute quota.

`aws.bedrock.query_prompt_cache_ttl: 1h` (default `5m`) keeps the checkpoint
of query-time chains for an hour. Only a chain whose system prompt reaches the
minimum size above has a checkpoint: with the shipped prompts, answer
generation and query entity extraction on the
models with a 512-token minimum; on a 1,024- or 4,096-token model no shipped
query prompt is long enough. Answers that `run-eval` generates are query
chains too. Ingestion chains and evaluation judges reuse each prompt within
seconds and always use 5 minutes. A 1-hour cache write is billed at 2x the
input-token price (5 minutes: 1.25x) and a read costs the same, so it pays off
only at low query rates, where the gap between queries often exceeds 5
minutes.
The 1-hour TTL is sent only on Converse requests to Claude 4.5 and later
(`supports_1h_cache_ttl` in the capability record); an InvokeModel request
keeps the 5-minute checkpoint, because langchain-aws rewrites its
`cache_control` to `{"type": "ephemeral"}` and drops the TTL.

## Model selection notes

The `models` section names the model of each role; ids are checked against
the family's provider (`providers.llm.kind`, `providers.embedding.kind`,
`providers.rerank.kind`). Every LLM role runs on one of two tiers, so one line
switches the pipeline; a `models.roles` entry (a model id, or `default` /
`fast` for the other tier) wins over its tier:

| Tier | Roles |
| --- | --- |
| `default` | `fixing`, `graph_extraction`, `gleaning`, `claim_extraction`, `community_report`, `entity_extraction`, `answer_generation`, `graph_query` (the `structured` strategy's planner), `evaluation` (with a provider other than Bedrock; see below) |
| `fast` | `chunking`, `translation`, `description_summary`, `query_translation`, `strategy_selection`, `query_rewrite`, `community_relevance`, `global_map`, `drift_primer`, `drift_action`, `query_controller`, `answer_span`, `pairwise_overlap` (`run-eval --pairwise-mode differential`) |

```yaml
models:
  default: "openai.gpt-6-sol"          # every default-tier role
  roles:
    answer_generation: "anthropic.claude-opus-5-5"   # one role pinned
    query_rewrite: default                          # moved to the other tier
```

- **The judge is its own model.** On Bedrock an unset
  `models.roles.evaluation` is `anthropic.claude-opus-5-5`, not the
  default tier: an LLM judge favours its own answers
  ([measurement and dated list prices](../concepts/defaults-and-evidence.md#the-evaluation-judge)).
  Opus 5.5 costs more per token than Sonnet 5.5, and only `run-eval`'s LLM
  judges call it. When the
  answer model is Opus 5.5 itself, the unset judge falls back to the default
  tier's model, or to Sonnet 5.5 if that is the answer model too; `run-eval`
  logs the judge it chose, and why, at INFO. With `--from-results` or
  `--baseline-results` the saved runs' answer models (their manifests'
  `models.answer_generation`) count as answer models too. Set
  `models.roles.evaluation: default` for the earlier judge (the answer
  model; `run-eval` then warns that it judges its own answers, as it does
  for any configured judge that is the answer model), or another model when
  Opus 5.5 is not enabled in your account or region. With another provider
  the judge stays on the `default` tier (and is warned about when it judges
  its own answers). The CDK stack grants every Bedrock model by default; a
  scoped `bedrock_model_arns` must list the judge model too.
- **Claude 5.6 can refuse what 5.5 answers.** The safeguards of Opus and
  Sonnet 5.6 can decline more biology requests, and more research in
  cryptography, math and theoretical computer science, than those of the 5.5
  models
  ([refusal categories](https://platform.claude.com/docs/en/build-with-claude/refusals-and-fallback/reference/categories)).
  A refused extraction fails its text unit, and a refused answer is
  [declined](../guides/query.md#declined-answers), so ingest and query a
  sample of a corpus in these fields before you switch it.
- The embedding model (`models.embedding.model_id`) serves the indices, the
  queries and RAGAS; changing it or its
  `dimension` needs a re-index. On Bedrock, embedding and rerank ids are a
  closed list ([above](#model-ids-and-capability-records));
  other providers take any model name.
- Settings of an unselected provider (`providers.llm.temperature` with
  Bedrock models) are ignored with a WARNING.
- **Output cap.** `models.default_max_output_tokens` is 16384 because
  Bedrock reserves input + `max_tokens` against the tokens-per-minute quota
  when a request starts; asking for the model maximum throttles concurrent
  ingestion. Long-output prompts derive a higher floor that wins: the
  longest answer their per-chunk limits allow (by default 15000 for graph
  extraction and gleaning, 21600 for claims), plus, for a model that reasons
  on the call (one that always reasons, such as Claude 4.7 and later and
  GPT; a local model that may), the thinking budget of the effort the call
  runs at (the role's tier's ingestion effort, `high` 8192 by default:
  23192 and 29792; document translation, on the fast tier at `low`, 2048,
  stays under the cap). A model that does not reason there (Claude Haiku
  4.5, Claude 4.6 with thinking off) reserves no budget: Haiku 4.5
  extraction asks 16384 (the cap), not 23192. The short-answer
  query calls ask for less (`search.output_ceilings`: 1024 for the router,
  4096 each for the query entity and keyword extractions and the
  dynamic-selection report ratings; `evaluation.answer_span_output_ceiling`
  for the answer-span extractor), never less than the call's thinking budget
  plus 1024 (an effort of low budgets 2048, high 8192). An `auto` query
  (the router and the two extractions on the fast tier at `low`, the answer
  at the default cap) reserves about 28k output tokens (3072 + 4096 + 4096
  + 16384) where four calls at the default cap reserved 65k.
- Curated models, request shapes, prompt caching and
  `aws.bedrock.model_overrides` are described above.
