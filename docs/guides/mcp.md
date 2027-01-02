# MCP server

> 🇰🇷 한국어: [mcp.ko.md](./mcp.ko.md)

`run-mcp-server` serves one ingested index to agents as read-only
[Model Context Protocol](https://modelcontextprotocol.io) (MCP) tools. An
agent that speaks MCP (an IDE assistant, a Strands, LangGraph or other
framework agent, an agent hosted on Amazon Bedrock AgentCore) can then
search the index, ask it questions and walk its graph without this
package's Python API. The server writes nothing: there is no ingestion,
deletion or memory tool. Its design (layering, security reasoning, failure
modes) is in [the design doc](../design/surfaces.md#84-agent-access-the-read-only-mcp-server);
every flag is in the [CLI reference](../reference/cli.md#run-mcp-server).

## Install and start

The server needs the `mcp` extra (the official MCP Python SDK):

```bash
uv sync --inexact --extra mcp                # from a clone
pip install 'unified-kg-rag-on-aws[mcp]'     # from PyPI
pip install '<wheel file>[mcp]'              # from the wheel a GitHub release attaches
```

The package installs on Python 3.11.5–3.13 (in a uv project, create it with
`uv init --python 3.12` before `uv add`, which does not check a package's upper
Python bound). Without the extra, `run-mcp-server` exits 2 naming it. The server reads the
same configuration as `run-rag`: the stores, the models and the index
namespace (`--namespace`, else `processing.document_parsing.namespace`, as in
[Querying](./query.md)); at start it warns of a served namespace that
holds no index, on which every tool but `kg_describe_schema` fails until it is ingested. Start it from the agent's MCP configuration, which
launches it as a child process and talks over its stdin and stdout (the
`stdio` transport, the default). Most MCP clients take a block like this
one, for a package installed with pip into a virtual environment (the
command is the environment's `run-mcp-server`, by its absolute path, since
the client starts it without activating the environment):

```json
{
  "mcpServers": {
    "unified-kg-rag": {
      "command": "/path/to/.venv/bin/run-mcp-server",
      "args": ["--config-path", "/path/to/config.yaml"]
    }
  }
}
```

From a clone of the repository, let uv start it in the clone's environment:

```json
{
  "mcpServers": {
    "unified-kg-rag": {
      "command": "uv",
      "args": ["run", "--directory", "/path/to/unified-kg-rag-on-aws",
               "run-mcp-server", "--config-path", "/path/to/config.yaml"]
    }
  }
}
```

The server logs to stderr; its stdout carries only protocol messages. It
exits 0 when the client closes the connection, 143 on SIGTERM and 130 on
Ctrl-C.

## Tools

| Tool | What it does | Model calls |
|---|---|---|
| `kg_search` | Retrieval only: the ranked supporting content for a query (any language), at most `top_k` records, each kind keeping its share of the strategy's results (kinds the reranker scored together, as `tree`'s summaries and passages, compete by score), with `strategy`, `search_type`, `top_k` and `filters` as in `run-rag --mode search` | The strategy's query processing, the query embedding, the rerank |
| `kg_answer` | The full RAG answer first, with the abstention fields (`abstained`, `abstention_reason`), then the records it rests on, `usage` and `cost_usd`. `records`: `cited` (the default: the sources and model-written sections the answer cites; when it cites none, as a `global` or `drift` answer, the first `mcp.uncited_records`, `records_kept: top`), `all` (every source the answer model saw, after the model-written sections it may cite: global search's key points, DRIFT's intermediate answers) or `none`; `records_kept` says which applied. `degraded` lists the steps the answer was given without (a partial answer: each `step`, `reason`, `error_type` and `error_class`), `citations_unresolved` the lineage reads that failed, and `uncovered_text_units` counts the text units a `global` answer [did not see](../concepts/retrieval.md#what-global-does-not-see). For a follow-up question, pass the conversation so far as `history` (below) | The above, the follow-up rewrite with a `history`, and the answer |
| `kg_get_entity` | Entities by `id`, `iri` or `name` (exact first, as the strategies link a name: case, Arabic alef forms or `ё`/`е` aside; without one, the closest names, `match: search`) | None |
| `kg_neighbors` | The entities within `max_hops` of one entity and the relationships among them | None |
| `kg_get_chunks` | The chunks (text units) of up to `mcp.max_top_k` `ids`, as other records list them (`chunk_id`, `text_unit_ids`): each one's text, document and lineage, in the order asked ([below](#reading-the-chunks-a-record-cites)) | None |
| `kg_describe_schema` | The methodologies and strategies the namespace holds, its last build, why it is due for a rebuild (`rebuild`, [Incremental indexing](./incremental.md#rebuild-due)), the extraction schema's types and patterns, the filter keys and the server's limits; `exists: false` (and no methodology or strategy) for a namespace nothing was ingested under | None |

`kg_search` and `kg_answer` take `limits` too: `deadline_seconds`,
`max_model_calls` and `max_input_tokens`, each lowering the server's own
query limit for that call (`search.query_timeout_seconds`,
`search.query_max_model_calls`, `search.query_max_input_tokens`), never
raising it; `kg_describe_schema` reports the server's own as
`query_limits`. The call's `deadline_seconds` covers its wait for a call
slot too. A call past one fails with `limit_exceeded`, whose message names
the limit (a deadline with the seconds it configures, the slot wait
included), or is answered without the steps that did not fit, listed in
`degraded`; a `kg_answer` whose answer call itself does not fit abstains
(`abstention_reason: query_limit`)
([Query limits](./query.md#model-call-and-input-token-limits)).
They take no answer `effort` (`RAGInput.effort`): unlike a limit, an effort
can raise a call's cost and latency, so a caller's would need a server
ceiling first; the answers use the answer model's configured effort
([Reasoning effort](./query.md#reasoning-effort)).

Every tool is annotated read-only and idempotent. Call
`kg_describe_schema` first: it says which strategies the namespace can
run (`strategies`; a strategy it does not hold is refused, as in
`run-rag`), which of them `auto` routes among (`auto_routes`) and which
filter keys a search may give.

A failed call's tool error names its
[error class](../reference/exit-codes-and-json.md#exit-code-2) in brackets
after the SDK's `Error executing tool <name>: `, the stable key to branch on: `[invalid_argument]`, `[invalid_filter]`,
`[not_indexed]`, `[index_not_found]`, `[timeout]`, `[content_refused]` (the
provider's content filter refused the question) and `[resource_exhausted]` (the
model out of capacity: retry later) carry a message for the
caller (an argument to change, or a call to retry later); `[store_unreachable]`,
`[model_unreachable]`, `[configuration]` and `[failure]` their class's own, with
no endpoint (a store or model server that could not be reached: retry later;
the server's configuration cannot serve the call; a store read the query
needed failed, so it found no context; else an unexpected error), and the
server log has the details (an outage's text, an unexpected failure's type and
where it happened, its text at `DEBUG`), so an agent can tell an outage to retry from an
error to report. An argument a tool does not take is refused
(`[invalid_argument] depth: Extra inputs are not permitted`; every input
schema says `additionalProperties: false`), not ignored.

A client that asks for progress (a `progressToken` in the call's `_meta`, as
an SDK's `progress_callback` sends) is sent the steps of a `kg_answer` call
as `notifications/progress` while it runs: `start <query_id>` once the query
is admitted, `routed <strategy>`, `sources` (the answer model is given
its sources) and `answering` at its first answer chunk; a `kg_search`
call sends `routed <strategy>` once it searched. Best effort: a notification
that fails never fails the call, and a client that asks for none gets the
same result without them.

## Supporting content

`kg_search` and `kg_answer` return `records`, and the graph tools return
their entities and relationships in the same shape, so one mapping turns
any of them into the chunk-oriented "supporting content" records that agent
and ontology tooling exchange:

| Field | Holds |
|---|---|
| `rank`, `kind`, `score` | Position (1 is best), the item's kind (`text`, `entity`, `relationship`, `community`, `claim`, `summary`, `query_result` for a [structured graph query](./structured-queries.md)'s result table; in `kg_answer`, `key_point` or `intermediate_answer` for a model-written section the answer can cite) and its relevance score |
| `chunk_id`, `text`, `text_truncated` | The chunk (text unit) id of a text record; the text, cut to `mcp.max_text_chars` (a `query_result`'s table to 6000 characters, as the console shows it, or `mcp.max_text_chars` if more) |
| `source_id`, `name`, `type` | The stored item's id; an entity's or report's name, a relationship as `A -> B`, a `query_result`'s plan description; the entity or relationship type |
| `document_id`, `document_name`, `documents` | The source document: its id where stored, its file name (never its path); for a graph item, the file names of the chunks it was extracted from |
| `text_unit_ids` | The chunks a graph item was extracted from (the first 20) |
| `entities` | References (`id`, `name`, `type`, `iri`): the entity itself, a relationship's or claim's endpoints, the entities a `query_result` returned (ids and names), or the entities of the same response that cite this chunk |
| `provenance`, `synthesized` | Seed-graph provenance (`kind`, `seed_graphs`, `iri`); `true` for model-written text such as global search's key points |
| `attributes` | Kind-specific values: `rank`, `weight`, `in_schema`, `type_iri`, `predicate_iri`, `hops`; a `kg_get_chunks` chunk's `n_tokens`, `relative_path`, `page_start`, `page_end`, `community_ids` and `filters` |
| `citation`, `cited` | `kg_answer` only: the `[n]` marker the answer context gave the record and whether the answer cites it ([citations](./query.md#citations)); `null` in `kg_search`, and in `kg_answer` for a strategy that does not cite (`global` and `drift` by default) |

A response past `mcp.max_response_chars` drops its lowest-ranked records
and says so (`truncated`, `omitted`); each record counts as returned, its
`documents` and `entities` included (a chunk names only the entity records
the response keeps), and so does `kg_neighbors`' start `entity`. `kg_search`
drops them as its `top_k` cut does, each kind keeping its share of the
strategy's results, so a trimmed response holds the records the search's
own `top_k` cut would keep at that size and keeps the graph records beside
the reranked chunks that outscore them. It is not always the response of a
search at a smaller `top_k`: a strategy sizes its candidate pools by `top_k`
(`local`, `ppr`, `simple`, `drift`), so a smaller search can rank other
candidates.

### Reading the chunks a record cites

A graph record names the chunks it was extracted from (`text_unit_ids`)
but not their text. `kg_get_chunks` reads them by id, with no model call
and no ranking: each id once, in the order given, at most `mcp.max_top_k`
of them (a record lists at most 20). Each record is a `text` record whose
`text` is the stored chunk (cut to `mcp.max_text_chars`) and whose
`document_id` and `document_name` name its document; `attributes` adds the
chunk's `n_tokens`, its document's path relative to the corpus root
(`relative_path`, never the indexing host's path), the pages it covers
(`page_start`, `page_end`, for a converted document that recorded them),
its `community_ids` and the document's `filters`. An id that names no
chunk of the namespace (an unknown id, an entity's id, a seed graph's
lineage unit) or whose chunk the call's `filters` exclude is listed in
`missing`, not refused, so a caller cannot tell an excluded chunk from an
absent one. The `filters` are those of `kg_search`, of the keys the
chunks hold (`kg_describe_schema` lists them); another key is refused with
`[invalid_filter]`, as it would filter nothing.

## Scope and limits

The namespace is fixed when the server starts, on the server's side, as
[a tenant's namespace must be](../concepts/scopes-and-namespaces.md#not-an-access-control-boundary).
A tool call can read another one only if `mcp.allowed_namespaces` lists it
(the tools then take a `namespace` argument; without the list they have
none), so list only namespaces every caller may read; an `index_not_found`
error names only the served namespaces that hold an index, never the
store's others. Filters only narrow
a search and are not an isolation boundary: an entity's description merges
every document that mentions it. Serve a tenant whose data others must not
read from its own server and namespace, with the store roles of the
[operator runbook](../operations.md#query-access-and-tenant-isolation).

| Key | Default | Bounds |
|---|---|---|
| `mcp.tools` | all six | The tools listed; leave `kg_answer` out to make no answer-model call |
| `mcp.allowed_namespaces` | `[]` | Further namespaces a call may name |
| `mcp.strategies` | every strategy | The strategies `kg_search` and `kg_answer` may run; with `auto` in the list, `auto` routes only among the listed ones, and is refused before the router call when the namespace serves none of them |
| `mcp.max_top_k` | `20` | `top_k` of a search (the most records `kg_search` returns; the context `kg_answer`'s answer reads is each strategy's own, wider, which `records: all` lists), `limit` of `kg_get_entity`, the `ids` of `kg_get_chunks` |
| `mcp.max_hops`, `mcp.max_neighbors` | `2`, `50` | A `kg_neighbors` walk |
| `mcp.max_query_chars` | `2000` | A query or entity name |
| `mcp.max_text_chars`, `mcp.max_response_chars` | `2000`, `60000` | A record's text, a response's records |
| `mcp.max_concurrent_calls` | `4` | Calls run at once; others wait within the deadline |

Every call runs under `search.query_timeout_seconds` (180 s by default) and
fails with a timeout message past it; the wait for a call slot counts
toward it. A `kg_search` or `kg_answer` past it ends in the chain's own
timeout. Every failed call's error ends with its `query_id` (and `trace_id`
when traced), a call that timed out waiting for a slot included. A
`kg_answer` that times out, in the chain or in the slot queue, is counted
once in the query metrics; a `kg_search` is not (the query metrics count
answers). Each `kg_search` and `kg_answer` call gets one
[audit record](../reference/telemetry.md#audit-record) however it ends, one
that ended in the slot queue included, naming its caller. The graph tools do not watch the deadline: a slow store call ends
at a backstop one second past it. A response's records are capped by `mcp.max_response_chars`,
and the MCP message carries them twice (structured content and its JSON
text), so the message is up to about 2-4 times that. The tools keep no conversation
memory: for a follow-up question, `kg_answer` takes the conversation so far
as `history`, a list of `{role: user | assistant, content}` turns, oldest
first (at most `memory.max_messages_per_conversation` turns, each up to
`mcp.max_response_chars` characters), which the follow-up rewrite reads as
`RAGInput.history` ([conversation history](./query.md#history-from-the-caller)),
screened by the input guardrail like the query. All keys: [Configuration reference](../reference/configuration.md#mcp).

## HTTP and remote deployment

`--transport streamable-http` serves a stateless endpoint at
`http://127.0.0.1:8000/mcp` (POST only; a GET or DELETE gets 405), and
`GET /ping` answers 200 `{"status": "Healthy"}` for a host's health check,
before any other check (AgentCore Runtime's health checks carry no caller's
header). With `--trusted-identity-header`, a `POST /mcp` whose body is one
JSON-RPC request of the method `ping` (no params) is served without a valid
header too (none, or a repeated or malformed one), as AgentCore's MCP health
ping is; every other request, a batch
that holds a ping included, still needs it (401). On any
loopback address the server accepts only a `Host` and an `Origin` naming
that address or a loopback name, so a web page cannot reach it through DNS
rebinding (421 for a foreign `Host`, 403 for a foreign `Origin`). A client
that disconnects before its answer cancels its call, which frees its call
slot (`mcp.max_concurrent_calls`) and is recorded as a stopped query
(its query metrics and [audit record](../reference/telemetry.md#audit-record):
its latency and usage up to there, no failure); the call is
logged as cancelled, not failed, and its `kg_rag.mcp.tool` span carries
`kg_rag.cancelled` without the error status. The call runs its query as its
reader (`shared.query_stop.await_as_reader`), so the query's own spans end
the same way: [no error status, marked `kg_rag.stopped`](../reference/telemetry.md#spans-of-a-stopped-query);
a client that leaves past the call's deadline leaves a timed-out query. On a
loopback address the server also accepts each host that `--allowed-host`
names. **The server authenticates no caller.** Binding another address needs
`--allow-remote`, and there it leaves the headers to the proxy in front
unless `--allowed-host` names the hosts clients use:

```bash
run-mcp-server --config-path config.yaml --transport streamable-http \
  --host 0.0.0.0 --port 8000 --allow-remote
```

Run it so only authenticated requests reach it: behind Amazon Bedrock
AgentCore Gateway or AgentCore Runtime with inbound authorization, behind a
reverse proxy that authenticates every request, or on a private network
whose every client may read the namespace, with `--allowed-host`. The query
task's IAM role (read access to the stores and the models the strategies
call) is the policy it needs.

**On a private network with no proxy** nothing in front checks the `Host`
and `Origin` headers, and the MCP specification says that a server MUST
validate `Origin`. Name every host name and address the clients use with
`--allowed-host` (repeatable, each accepted on any port): a request with
another `Host` then gets 421, and one whose `Origin` names none of them 403.
A request with no `Origin` is served; `--allowed-origin` adds an accepted
`Origin` (repeatable).

```bash
run-mcp-server --config-path config.yaml --transport streamable-http \
  --host 0.0.0.0 --port 8000 --allow-remote \
  --allowed-host mcp.example.com --allowed-host 10.0.0.5
```

**Who asked.** When the proxy names the authenticated caller in a header
(an Application Load Balancer with OIDC authentication sets
`x-amzn-oidc-identity`, the IdP's subject), `--trusted-identity-header
x-amzn-oidc-identity` (`build_mcp_app(trusted_identity_header=...)`) makes
each call's queries take it as their `user_id`: the `user.id` of their
spans and the `user_id` of their [audit record](../reference/telemetry.md#audit-record).
Off by default: without it, a client's copy of the header is ignored. On,
a request without exactly one non-blank UTF-8 value of at most 255
characters with no comma is refused with 401, whose body says whether the
header was missing, sent more than once or malformed, and logged by the
header's name, never its value. A comma counts as a second copy: HTTP lets
a proxy fold two copies into one comma-joined line. **The header is trusted
as it arrives**, so turn it on only behind a proxy that authenticates every
request and replaces any copy the client sent (removes or overwrites it,
never appends to it), and keep the server's port reachable from that proxy
alone: a client that reaches the server another way names any user it
likes. Prefer an
opaque subject to an e-mail address; the value is recorded as it is.

**The image the CDK stack ships does not run it.** The data-plane image
installs no `mcp` extra, and the stack's query task is a one-shot task
(`run-rag`, `run-eval`) with no service, port or load balancer in front.
To serve agents from AWS:

- **Build an image with the extra.** Add it to the data-plane build,
  `docker build --build-arg UV_EXTRAS="--extra mcp" -f docker/Dockerfile .`
  ([build and push](../../iac/README.md#2-build-and-push-the-app-image)),
  and run `run-mcp-server --transport streamable-http --host 0.0.0.0
  --allow-remote` as the container command on a host you add (an ECS
  service behind an authenticating proxy, or AgentCore Runtime), inside the
  VPC that reaches the stores, under a role with the query task role's
  permissions. Set `MALLOC_ARENA_MAX=2` in its environment, as the stack's
  query task does: a server that stays up runs the queries' CPU-bound steps
  on worker threads, whose glibc malloc arenas otherwise swing its memory
  by hundreds of MB under steady load (measured on the console, which
  answers through the same path: [console limits](console.md#limits)).
- **Or run it next to the agent.** `uv sync --inexact --extra mcp` on a machine that
  reaches the stores (local mode, or a host in the VPC), with stdio for an
  agent on the same machine.

**Stopping the task.** ECS sends one `SIGTERM` and kills the container at
its `stopTimeout` (30 s by default; Fargate allows at most 120 s, and on
the EC2 launch type an unset `stopTimeout` takes the container agent's
`ECS_CONTAINER_STOP_TIMEOUT`). On the signal the server takes no new call
and lets the calls in flight run for 60 s, then cuts them: a cut call's query ends `ERROR`, recorded `stopped`
([Spans of a stopped query](../reference/telemetry.md#spans-of-a-stopped-query)),
and its client gets `503` with a JSON-RPC error (code `-32000`) saying the
server is shutting down, a call to make again. No model call is retried
while the server drains: a retry would be cut by the stop.
Set the container's `stopTimeout` to 120 s (Fargate's maximum), which
leaves the rest for the spans to flush; at the default 30 s a call still
running is killed with no span and no audit record. A call may run for
`search.query_timeout_seconds` (180 s by default), longer than the 60 s: keep it under 60 s where calls
must finish across a deploy.

**Behind an Application Load Balancer** the 60 s grace and the `503` see no
call. A StopTask or a deployment of an ECS service first deregisters the
task from its target group and waits for the target group's deregistration
delay (`deregistration_delay.timeout_seconds`, 300 s by default) before ECS
sends `SIGTERM`. In that time the ALB sends the task no new call, and at its
end the ALB closes the calls still open: their clients get the ALB's `502`,
and the server records each as a client that left (`cancelled`, audit
outcome `stopped`, no error span), not as a cut. `SIGTERM` then finds
nothing in flight. So the order is: deregistration (no new calls), the
delay (calls in flight finish or the ALB closes them), `SIGTERM`, the
server's exit within `stopTimeout`. Set the deregistration delay at or
above `search.query_timeout_seconds` for calls to finish across a deploy.
The grace and the `503` decide for a server reached directly, or through a
Network Load Balancer, which by default keeps a connection open past the
delay (unless `deregistration_delay.connection_termination.enabled`).

An ECS service running the server behind an internal ALB that
authenticates with Amazon Cognito has run on AWS (the identity header, a
stop with a call in flight, the spans and the metrics). So has AgentCore
Runtime (`serverProtocol: MCP`) with its default IAM inbound
authorization: an unsigned or wrongly signed request gets AgentCore's 403
and never reaches the server, and SigV4-signed `tools/list` and `kg_answer`
calls are answered. Four things differ there:

- **No verified identity.** AgentCore forwards the headers its
  `requestHeaderAllowlist` names (`X-Amzn-Bedrock-AgentCore-Runtime-Custom-*`)
  as the client sent them and adds none naming the caller it authenticated.
  A trusted identity header there is therefore **not a verified identity**:
  every client allowed to invoke the runtime can name any user in it. Use
  it at most to label calls among clients you trust, never for access
  control or for an audit of who asked.
- **A refusal inside a 200.** A signed request the server refuses, such as one
  without the trusted identity header (401), reaches the client as HTTP 200
  with no result. Read the JSON-RPC `error` of the body, not the status; the
  server logs the refusal as a WARNING.
- **The image's own command.** AgentCore runs the image's `CMD` and has no
  command override, while the data-plane image's `CMD` is
  `run-ingestion --help`. Build the MCP image with `CMD ["run-mcp-server",
  "--transport", "streamable-http", "--host", "0.0.0.0", "--allow-remote"]`
  (plus your `--config-path` or the `UKR__` settings in the runtime's
  environment): AgentCore calls `0.0.0.0:8000/mcp`, the server's default
  port and path.
- **Its log groups.** AgentCore writes the container's output to
  `/aws/bedrock-agentcore/runtimes/<runtime id>-DEFAULT`, which it creates
  with no retention and no KMS key and which deleting the runtime leaves:
  set a retention (`aws logs put-retention-policy`) and delete the group
  with the runtime.

A host application can mount the server itself. `build_mcp_app` returns
the stateless ASGI application; `allowed_hosts` (the `Host` values the
proxy forwards) turns the `Host`/`Origin` checks on, and without it they
are off. With `mcp.strategies` set, build the chain with
`allowed_strategies` (the tools refuse a chain that allows more):

```python
from unified_kg_rag import GraphRAGChain, build_mcp_app, get_config

config = get_config("config.yaml")
chain = GraphRAGChain(config, allowed_strategies=config.mcp.strategies)
app = build_mcp_app(chain, namespace="default", allowed_hosts=["mcp.example.com"])
# Serve `app` with any ASGI server behind authentication; close the chain
# (await chain.aclose()) when the application stops.
```

## Cost, telemetry and untrusted text

- **Cost.** `kg_search` costs what `run-rag --mode search` costs,
  `kg_answer` what `run-rag` costs, and the graph tools no model call. An
  agent may call tools many times per task: restrict `mcp.tools` and
  `mcp.strategies` to bound it. `kg_search` and `kg_answer` return `usage`
  (model calls and tokens, by role and model) and `cost_usd`, its USD by the
  server's `models.prices` as `run-rag` states it: `null` when a language
  model or reranker it called has no price there, while an embedding model
  without `embedding_per_million_tokens` is left out of the cost, which
  stays a number. Both are named in `unpriced_models`
  ([audit record](../reference/telemetry.md#audit-record)).
- **Telemetry.** With [observability](./observability.md) on, each call is
  a `kg_rag.mcp.tool` span; its arguments are recorded only with
  `observability.capture_content`, after `redact_patterns`, and with a
  [guardrail](./guardrail.md) not for `kg_search` and `kg_answer`, whose
  `kg_rag.query` span has the question as screened. Logs carry a
  digest of the query, not its text. A store or model failure reaches the
  caller as its class's message, no endpoint (`[store_unreachable] A store
  this server reads could not be reached; retry later ...`, the same for
  `model_unreachable`, a refused setting's `configuration`, and for any
  query that found no context after a store read failed `[failure] A store
  read this query needed failed ...`, for any other failure `The call failed
  with an unexpected error`); the server
  log has the details (an outage's text; for an unexpected failure its
  type and where it happened, its text and traceback at `DEBUG`).
  `--metrics-sink cloudwatch` publishes each `kg_answer` call's query
  metrics (`query_latency_ms`, `query_failed`, ...) as CloudWatch EMF on
  stderr, with the logs (stdout is the protocol's), for the CDK stack's
  `QueryLatencyHigh` and `QueryFailures` alarms
  ([runbook](../operations.md#alarms)).
- **Untrusted text.** Chunk text, descriptions and answers come from the
  corpus or a model. The tool descriptions tell the agent to treat them as
  data, and the tools return them in structured fields. The server offers
  no write path, so planted text cannot make it change anything; it may
  still steer an agent that holds other tools, which the agent's own
  safeguards must cover. `kg_search` and `kg_answer` pass through the configured
  [guardrail](./guardrail.md); the graph tools make no model call and
  return stored text as it is.

## Troubleshooting

| Message | Fix |
|---|---|
| `The MCP server needs the 'mcp' extra` | `uv sync --inexact --extra mcp` |
| `Missing endpoint configuration for the MCP server` | Set the store endpoints, as for `run-rag` ([Configuration](./configure.md)) |
| `is not a loopback address ... needs --allow-remote` | Bind `127.0.0.1`, or add `--allow-remote` behind an authenticating proxy |
| `Invalid Host header` (421), `Invalid Origin header` (403) | Reach the server by a loopback name or a host that `--allowed-host` names; add an accepted `Origin` with `--allowed-origin` |
| `Strategy '...' is not offered` / `does not hold` | Call `kg_describe_schema` and pick a listed strategy |
| `holds no knowledge graph` | The namespace was built with `raptor` only; the graph tools need graphrag, lightrag or hipporag |
| `The call failed with an unexpected error` | Read the server's stderr log |
| `A store read this query needed failed` | A store answered a search of the query with an error: the server's stderr log names the failed reads; check the store, then call again |
| `could not be reached; retry later` | A store or model server is down: retry; the server's stderr log names it |
| `The server's configuration cannot serve this call` | Read the server's stderr log for the refused store, model or setting |
