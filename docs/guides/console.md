# Console (`run-console`)

> 🇰🇷 한국어판: [console.ko.md](./console.ko.md)

A local web app over the same entry points as the CLIs: ask questions and
follow each source of an answer back to its passage and its place in the
graph, ingest a folder of documents, run and compare evaluations, explore
the exported graph, see what queries and jobs cost, and edit the
configuration. It is a prototype for one person on one host: it has no
login, and it binds `127.0.0.1` unless told otherwise. How it is built:
[Design Doc §10.1](../design/surfaces.md#101-the-console-run-console-opt-in). Every
flag: [CLI Reference](../reference/cli.md#run-console).

## Start the console

The console is the `console` extra. A release wheel from PyPI carries its
built web client, so an install needs no Node.js and no clone:

```bash
pip install 'unified-kg-rag-on-aws[console]'
run-console --config-path config.yaml --source-directory ./workspace
```

In a clone, build the client once with Node.js 20.19 or later (the build
output is not in the repository):

```bash
uv sync --inexact --extra console
(cd console/web && npm ci && npm run build)
uv run run-console --config-path config.yaml --source-directory ./workspace
```

It prints `Console on http://127.0.0.1:8501/?token=…`. Open that address in
a browser on the same host: the token is new at every start (or
`UKR_CONSOLE_TOKEN`, 16 characters or more, when a launcher sets it), the page
keeps it in an HttpOnly cookie, and every request without it is refused.

- `--source-directory` is the **workspace**: the folders of documents
  offered as corpora, the `run-eval` datasets (JSON files holding a list of
  questions) and the `uploads/` folder uploads go to. Default: the working
  directory.
- `--cache-directory` (default `cache`) holds the ingestion jobs' pipeline
  caches and the console's own records in `console/`: the questions asked,
  with their namespace and, under `--trusted-identity-header`, who asked
  (`console.sqlite3`), the jobs and their logs.
- `--config-path` is the file the Settings page edits and every job runs
  with. Without one the console runs on the defaults and saves nothing.
  A file that does not load still starts the console, with its errors on
  every page and the Settings page to fix them.
- `--trace-url http://localhost:16686/trace/{trace_id}` links each answer to
  its trace (Jaeger here). With `observability.backend: langfuse` and
  `LANGFUSE_HOST` set, answers link to Langfuse without it.
- `--metrics-sink cloudwatch` publishes each question's query metrics
  (`query_latency_ms`, `query_failed`, ...) as CloudWatch EMF on stderr,
  with the logs, for the CDK stack's query alarms
  ([runbook](../operations.md#alarms)).
- A `sample-questions.json` (a JSON list of strings) in the workspace
  becomes the Ask page's suggested questions.
- The provider flags of the other CLIs (`--backend`, `--llm-provider`,
  `--llm-model`, `--embedding-provider`, `--embedding-model`,
  `--embedding-dimension`, `--rerank-provider`, `--model-base-url`) apply to
  the config the pages read, as `run-rag` applies them, and are passed on to
  every ingestion and evaluation job: `run-console --backend local` opens
  the local flow of [Getting started](../getting-started/local.md) without a
  config file. The Settings page saves the file as written, and
  applies the flags where it shows or checks the configuration a run gets.
- `--namespace` is the namespace the pages start with (default: the
  config's); the header's picker switches to another.

Without a build, the page at the address says how to build the client;
the API still answers at `/api/status`. The client is found where
`UKR_CONSOLE_WEB_DIRECTORY` points, else in `console/web/dist` of the source
checkout the package runs from, else in the copy an installed release wheel
carries. A package built from source without the client carries none: build
it in a checkout and point the variable at its `dist`.

## Try the demo

`console/demo/demo.py` prepares a workspace with a small synthetic corpus
(a robot maker buying lidar units, its carrier, depot and inspection lab,
with a Korean and a Japanese note on the same deal; every name is made up),
a matching seven-question `run-eval` dataset with one unanswerable
question, a config with the embedded SQLite stores and incremental
indexing on, ingests the corpus with `run-ingestion` and starts the
console on `127.0.0.1:8501`.

The corpus mixes the formats the core install parses without an extra,
so the citations show each kind of source:

| File | Format |
|---|---|
| `supply-agreement.pdf` | PDF, 3 pages: parties, delivery and penalties with a table of figures, warranty and signatures |
| `quality-report.pdf` | PDF, 2 pages: an inspection table and the corrective action |
| `logistics-plan.md` | Markdown with headings and a list |
| `warranty-terms.html` | HTML with a table |
| `shipments.csv` | CSV, a row per shipment |
| `steering-minutes.json` | JSON meeting minutes |
| `contract-summary.ko.md` | Korean Markdown note |
| `quality-memo.ja.txt` | Japanese text note |

The demo writes the PDFs when it starts (`console/demo/pdf_writer.py`, a
small standard-library writer: the same bytes on every run) and chunks the
corpus about a page at a time, so a passage cited from a PDF names its
page (with the fake models, *Who carries the lidar units to Kestrel
Depot, and how fast?* cites `supply-agreement.pdf` page 2).

```bash
(cd console/web && npm ci && npm run build)
uv run --no-dev --extra console --extra local python console/demo/demo.py --models fake
```

The fake and Ollama models run in local mode and need the `local` extra
as well (`bedrock` does not); the demo checks both extras and the built web
client before it writes or ingests anything, and a SIGTERM to it stops the
console it started.

| `--models` | What answers | Needs |
|---|---|---|
| `fake` | A deterministic model server on a loopback port: the extraction finds the corpus' names, answers quote the context sentences closest to the question. For screenshots, recordings and tests; illustrative prices show the cost columns | Nothing |
| `ollama` | A running Ollama with the local preset's models (`--model-base-url` for another server) | `ollama pull qwen2.5:7b-instruct` and `bge-m3` |
| `bedrock` | Amazon Bedrock in `--region` (default `AWS_REGION`, else `us-west-2`) with your credentials (an SSO session, an instance role); the stores stay local | Credentials that may call the [required models](../getting-started/aws.md#required-models) in the region; every call is billed |

The script prints the console's address with its access token. The
workspace is `.console-demo/` (`--workspace` to change it). Running
the script again rewrites the corpus and keeps the config it wrote the first
time, with whatever Settings saved into it (prices, models, directories),
after checking it loads; with the fake models it serves them on the port
the kept config names. `--reset-config` writes the demo's config again
(also the way to switch `--models`). The ingestion runs the demo's pipeline
id again, so it resumes that run: it calls no model and indexes the
documents again, and its JSON `delta` is the first run's, marked `reused`
([JSON output](../reference/exit-codes-and-json.md)). `--prepare-only` stops before starting the console;
`--no-ingest` skips the ingestion.

## Reach it on a remote host

On a remote host (a cloud desktop, an EC2 instance) keep the console on
`127.0.0.1` and forward its port:

- **SSH:** `ssh -L 8501:127.0.0.1:8501 <host>`, then open the printed
  address (`http://127.0.0.1:8501/?token=…`) on your machine.
- **VS Code Remote:** the Ports view forwards 8501 when the console starts
  (or add it there); open the forwarded address.

Never bind `0.0.0.0` for the demo. Another address needs `--allow-remote`,
and then an authenticating reverse proxy in front: anyone who reaches the
port can query the index, start jobs and edit the configuration.

## Pages

**The namespace picker.** The header names the namespace Ask, Evaluate
and Graph read (its dot filled once it holds an index) and offers every
namespace the stores hold an index for, the config's first. The choice is
kept in the browser across reloads, and falls back to the config's when the
stores no longer hold it. Ask then answers from it (its conversation starts
over), Evaluate runs `run-eval --namespace` on it, Graph draws its graph,
and Ingest writes into it unless More options names another.

**Ask.** A question box with the strategy picker: `auto` and the strategies
grouped by methodology, those the index namespace does not hold disabled
with the reason. A namespace nothing was ingested into yet says so
before the first question, with a way to Ingest, and a
question to it names the same. The answer streams in as the answer model writes it; the
final answer then replaces it (it is the one a decline or the output
guardrail decided). A browser that leaves mid-answer (a closed tab, a lost
connection) stops its question: the query is cancelled at once, its model
connection released, and the history records it as stopped, with the strategy its
[audit record](../reference/telemetry.md#audit-record) names. Under it: for `auto`, the strategy it chose and how
(the router named it, it was the only candidate under the filters or the
only one the query's limits left room for, or the router failed and it fell
back), and a line with the strategy, the time,
the tokens in and out, the model calls, the cost (when `models.prices`
prices the models), the rerank status and the trace link. A collapsed
**Query processing** section under it shows what the query searched: the
follow-up rewrite, the translation, the extracted entities and the
high- and low-level keywords. Search options leave the search type to the
config (`search.search_type`) until one is picked. A question obeys
the configured query limits
([`search.query_max_*`](./query.md#model-call-and-input-token-limits)): an
answer given without steps the limits left out is a partial answer that
names them as skipped to stay within the limits, apart from the steps that
failed. A declined
answer says why (no context, the model's `[NO_ANSWER]`, an insufficient
context under the decline policy, the query's limits leaving no room to find
a context, a namespace without the community reports `global` answers from,
nothing in the reports it read that answers the question);
a blocked one says the guardrail blocked it. The answer's citation markers (`[1]`, `[2, 3]`) open the
source they cite in the provenance trace, and the sources the answer cites
are listed under it with their file and pages; a number the context did
not show is struck through. An answer of a strategy that does not cite
(`global` and `drift` by default, [Citations](./query.md#citations)) is
shown as written, without markers. Follow-ups continue the conversation unless
unticked: the page sends the earlier questions and answers with the
question (`RAGInput.history`), so the conversation survives a settings
save or an ingestion. It stays on the page while you visit another, and an
answer on its way goes on; reloading the browser page clears it. Search options set the results per search, the
search type and the filters, one `key: value` per line (`attr_<key>: value`
for a document's filter key), read as `run-rag --filters` reads its pairs:
a value stays a string the query types by its field (`attr_code: 007`
matches `"007"`), and a line without a key, a `:` or a value, or a key given
twice, refuses the question with the reason.

The right column is the **provenance trace**, the console's signature: a
rail with every source the answer model read, in rank order, filterable by
kind (passage, entity, relationship, community report). Opening a source
draws its trail: an entity or relationship lists the passages of the same
answer that state it (arcs to their stations on the rail) and how many of
its passages the answer did not read; a passage names its file and chunk
and the graph sources that cite it; a seed-graph statement shows its seed
graph and IRI. A source carries the context marker it was shown under,
highlighted when the answer cites it. The `structured` strategy's graph query result
is a source of its own: its table, the query it ran, the number of rows
and whether the table is whole, the graph store, the passages its entities
cite and **Show in the graph** on the first entity it returned. **Show in the graph** opens the Graph page on that entity
(or edge, or community), with the trail continued above the graph back to
the question.

**Ingest.** The workspace's folders of documents with their file counts,
sizes and types, plus an upload (a folder or files) into `uploads/`. Pick
what to build (the methodologies: build only what you will query; adding
one later builds only its artifacts). The picker starts from what the
target namespace's build record says it holds, so another corpus ingested
into it keeps every methodology its strategies serve; a pick that builds
less (a held methodology whose artifacts the run would not build) is
listed, and the run starts only once you confirm removing them: the
namespace then stops serving their strategies for every corpus in it, not
only this one (the API refuses it as `narrowing` without
`confirm_narrowing`). A namespace due for a rebuild under the methodologies
picked says why above the start button, each reason with what applies it
([Incremental indexing: Rebuild due](./incremental.md#rebuild-due)). Under more options: another
index namespace, a rebuild of the namespace from the whole corpus for this
run only (`--reset`, so no setting has to be switched back; what the corpus
does not hold is dropped from the namespace, other corpora ingested into it
included, counted in `delta.deleted`), a forced recompute and the answers to the two questions a
run can ask (a reset that drops another source's content, a mass
deletion). Start runs `run-ingestion` with a pipeline id per corpus folder
(its name and a hash of its path and namespace), so running the same corpus
again resumes or runs incrementally. Adding, editing or removing files
and starting again is one run: with the doc-status registry on, the delta
says what is processed, and no question is asked; nor after a rebuild (or
the one an added methodology makes): the next Start is one run too. A run
that stops at one of
its questions (a loading setting changed since this corpus's last run, a
stage's settings or its cache, the corpus with the registry off, a reset, a
mass deletion) says which in its title, and offers to start again answering
that question alone (`--confirm-integrity`, `--confirm-reset`,
`--confirm-deletions`); the same answers can be ticked under more options
beforehand. A run stopped at its budget (`processing.max_run_model_calls`,
`processing.max_run_usd`: error class `limit_exceeded`) keeps its finished
stages and answered calls, and offers to resume it (the same options,
without the forced recompute), with a new budget of the same size; it is
marked as stopped at its budget, a warning, in Earlier runs and on the
Dashboard, and counts the model calls its stop reports. The run's
stages appear as a column of stations as they finish (from the pipeline's
own metadata), with their time, outputs and model calls, each failed
stage's error and failed files, and the log's tail. A finished run counts
the WARNINGs it logged and lists the last 20 (a run that left the
namespace due for a rebuild only a reset applies, its result's
`rebuild_due`, names those reasons and offers to start it again with the
rebuild), and flags a run that
processed documents but extracted no entity from them. Stop sends the CLI
the stop it is built for: the finished stages are kept and the next run of
the corpus resumes. A job a console left running when it stopped is shown
as lost when the console starts again (its namespace is free; the
pipeline's namespace lease still guards the stores). Uploads go in batches
of up to 500 files or 100 MiB; the server takes up to 10,000 files and
500 MiB a request. The page leaves out the files ingestion does not read
(of another type, or hidden: a file or folder whose name starts with `.`,
or `__pycache__`), and the server refuses a request that holds one, or that
names one path as a file and as a folder (`upload_conflict`); a request is
written all or none, so a refused one leaves the folder as it was, without
a folder it created (only a folder changed by something else while the
files move in, a path made a folder, can stop the moves partway; those
moved before stay).

**Evaluate.** Pick a dataset (its questions, the unanswerable ones and
which evaluators it feeds are shown), the strategies (the first is the
baseline; `local` against `mix` when the namespace serves both, else the
first two it serves, and one it does not serve is never sent), repeats, a closed-book arm, the pairwise judge, regression gates
(`MEASURE:STAT<OP>VALUE`, as `run-eval --fail-if`) and a failure budget.
Start runs `run-eval --output-format json` into its own directory under
`evaluation.outputs_directory`; its progress counts the answers (from the
answer batch's progress lines in its log, every ~10% or minute) and the
runs saved. Interleaved runs (`evaluation.run_order`, the default with two
or more) are answered in one batch and scored and saved only once every
answer is in, so stopping one keeps no run; one at a time, Stop keeps the
runs that finished. Any saved
run (the console's or another `run-eval`'s) opens as a results table (each
metric's mean per strategy), the paired comparison against the baseline (a
row per metric: the mean difference with its interval drawn on the row's
own scale, and the wins, ties and losses); hovering a metric's name gives
its description and which way is better. A comparison adjusted for
multiplicity ([Comparing strategies](./evaluate.md#comparing-strategies))
marks a difference better or worse only when its Holm-adjusted p-value is
below the comparison's alpha, shows that p-value, draws the family's
simultaneous interval (with its confidence) and marks the primary metric;
an older comparison, and a delta without per-query pairs or a closed-book
arm, falls back to the interval excluding zero. Then the comparison's warnings, the cost per
question (USD, tokens, median and 95th percentile time), the declines
(rate, and precision and recall over the unanswerable questions) and, with
the pairwise judge, the win rate per answer-length bucket. **Per
question**, read once opened, lists each question with every strategy's
score on the primary metric (the mean over its repeats) and its outcome
(win, tie or loss) for the shown candidate against its baseline, filterable
by outcome; a question opens the reference answer and every strategy's
answer side by side. A question marked unanswerable shows how many of each
strategy's repeats declined, the right answer to it, and its outcome compares
those shares. A job's gates show as passed or failed.

**Graph.** A `visualization_data.json` of the namespace (by default the
config namespace's current one, never another namespace's newer export;
**Show in the graph** opens the graph of the namespace the answer searched):
a full build writes the namespace's whole graph, and no console
job exports one, so when the page opens and no export shows what the stores
hold (after an incremental job) the console builds it from them, as
`run-visualization` does. The picker names each export's build time,
namespace and run, and marks one a later build of its namespace replaced as
outdated. Without a graph the page says why: nothing ingested yet, a
namespace indexed before build records (rebuild it once), or
`graph.visualization.export_data` off (Settings); when building it failed,
it says so over the namespace's newest export. The picker still lists every
other namespace's exports. It is drawn with a seeded layout per connected component: pan with a
drag or the arrow keys, zoom with the wheel or `+`/`-`. Colour by community
or by type (the eight largest groups, the rest grey, named in the legend).
Find an entity by name; selecting one shows its type, description,
connections, passages, community, IRI and schema status, and lists its
relationships to walk to. The Communities tab lists the hierarchy and
highlights a community's members; the Analysis tab counts the entities,
relationships, connected parts and density, draws the degree histogram,
and counts the entity and relationship types, schema conformance (in the
schema, outside it, not checked) and the evidence (documents, a seed graph,
both). A table of every entity is under the graph.

**Dashboard.** Over the last day, week, month or year: the questions asked
through the console, their median and 95th percentile time, the decline
rate, the errors and the refused questions (refused as asked, on an empty
namespace or with a filter to change: not errors, like a cancelled
one left out of every time and of the decline rate, and not counted as a
strategy's) and the cost (a failed question is left out of the decline rate
too: it could not decline; so is one declined at a query limit, counted
apart as declined at a limit, since the limit, not the corpus, left it no
room to answer);
questions and median time per day; per
strategy, model and role the calls, tokens and cost (these charts and
tables once a question was asked in that time); and the jobs with
their duration, calls, tokens and cost (an ingestion's priced from its
calls, a run stopped at its budget included; the Ingest page's job card
shows it too). Costs need `models.prices`
([Cost and prices](./evaluate.md#comparing-strategies)); a model without a
price is listed and left out instead of counted as free. A cancelled
question (its page closed or stopped it before the answer) is counted apart,
in a Cancelled column of its strategy's row too (the one it was routed to, else
the one it asked for):
the model calls it made count in the cost and the model and role rows, not
in a strategy's tokens or cost per question (a row of cancelled questions
only shows neither). A question answered or declined after a step failed
(a store search, a model call of the strategy: the Ask page's
partial-answer notice names it; the rerank call: the answer's Rerank field
shows it), so without its result, is counted apart as a partial answer, in
a column of its strategy's row too, and not as an error, so a fault of one
step (a k-NN circuit breaker failing every vector search, a denied
`bedrock:Rerank`) shows there; a step skipped to stay within the query's
limits does not count, nor does a reranker that is off or unavailable. A
question the guardrail blocked, or whose answer it did, is counted apart as
blocked, in a column of its strategy's row too, and left out of the decline
rate: it was neither answered nor declined. Clear question history deletes
the recorded questions.

**Settings.** The config file, as fields or as YAML. Above them, from the
moment the page opens, a notice lists each deprecated or removed key the
file sets (and a deprecated key set beside its replacement to another
value, which keeps the file from loading); its Remove moves a deprecated
key's value into each replacement the file does not set and drops the key,
so nothing in force changes. Fields come from the
configuration's schema with each key's description as help, its default
and whether the file sets it, or a deprecated key the file sets loads into
it (set by that key, showing the value in force: a mapping the file sets
too, such as `models.prices` beside `evaluation.prices`, shows both
merged); find one by key or description. Editing a field a deprecated key sets, or using its
default, replaces that key the same way: the saved file holds only the new keys, and a field reset to
its default takes it (removing `models.prices` removes `evaluation.prices` too). A field a `UKR__`
environment variable of the console sets names the variable: its value
wins over the file's, so the review lists a change to it as one that has
no effect while the variable is set (`AWS_PROFILE` and `AWS_REGION` fill
their key only while the file leaves it unset, and the field says so; the
review lists removing such a key as handing it to the variable, which takes
effect). Changes
collect on the right; Review checks them as a run would load the file
(unknown keys and the `UKR__` environment included) and shows the diff of
the file, its errors and warnings, and each deprecated key the file sets
(loaded into its replacement, with the loader's warning: set the
replacement instead) or removed key (ignored, with the reason, in the page's
language). An edit made after the review needs a review of its own before
Save shows again. Save writes it, refused if the file
changed on disk meanwhile, and leaves the edits of the other tab pending
(the YAML as edited before a save from the fields is the older text: its
review shows the lines it would take back). Saving from fields rewrites the YAML in its key order
but without its comments (the review says so); the YAML tab keeps them. A change to where
a provider sends its requests (`providers.*.base_url`,
`aws.neptune.endpoint`, `aws.opensearch.endpoint`, their ports) is listed in
the review and saved only once confirmed there: the requests carry the
credentials the console's environment holds for that provider (an API key,
a store password, signed AWS requests). A change to a file or directory
path (every key named `path`, `directory` or ending in `_path` or
`_directory`: the directories the console serves,
`evaluation.outputs_directory` and `graph.visualization.outputs_directory`,
and what its jobs read and write, such as the SQLite store files,
`logging.log_file_path`, schema and seed graph files and the parsing
directories) is confirmed the same way: it opens the new path to the page. The file is written whole (a
temporary file beside it, renamed over it). The Methodologies
tab edits `indexing.methodologies`; the Tracing tab edits `observability`
and shows which `LANGFUSE_*`, `PHOENIX_*` and `OTEL_*` variables are set,
never their values. The Effective tab shows the configuration a run gets.
The next question and job use the saved file; the console's own log follows
`logging.*` from its next start.

## What it reads and writes

- **Reads:** the workspace, the cache directory, the evaluation outputs and
  `graph.visualization.outputs_directory`. Every path the page names is
  resolved (symlinks too) and must stay inside one of them. Folder listings
  skip symlinks, and an ingest job, like `run-ingestion`, skips a corpus
  file that resolves outside its folder (a WARNING names it).
- **Writes:** `uploads/` in the workspace, the cache directory (pipeline
  caches, `console/`), the evaluation outputs and the config file. The
  stores are written by the `run-ingestion` jobs, as the config says.
- **Secrets:** never sent to the page and never written. A file that holds
  one (`providers.llm.api_key`, `aws.opensearch.password`) can be viewed
  as fields with the secret masked, but not saved from the console: move it
  to its environment variable (`UKR__PROVIDERS__LLM__API_KEY`) first.
- **Questions:** the dashboard's store keeps each question's text as asked,
  one the [guardrail](./guardrail.md) blocked or masked included, and its
  namespace, who asked it (with `--trusted-identity-header`), its strategy,
  timing, usage and cost, the error text of one that failed (it can name a
  store's address or an index), and the names of the steps a partial answer
  was given without, never the answer or its sources. Everyone signed in to
  the console can list the questions of all of them (`GET /api/history`,
  without the error texts) and clear them.

## Security

- Loopback by default; `--allow-remote` for any other address, behind an
  authenticating proxy. The console has no accounts: a per-launch access
  token, in the printed address and then an HttpOnly, SameSite=Strict
  cookie, is required on every request.
- Behind a proxy that names the authenticated caller in a header (an
  Application Load Balancer with OIDC sets `x-amzn-oidc-identity`),
  `--trusted-identity-header x-amzn-oidc-identity` makes the questions take
  it as their `user_id` (their spans' `user.id` and their
  [audit record](../reference/telemetry.md#audit-record)'s `user_id`); every
  request then needs exactly one non-blank UTF-8 value of at most 255
  characters with no comma (401 otherwise, saying whether the header was
  missing, sent more than once or malformed; a comma is a second copy
  folded into one line). Off by default, a client's copy ignored. The
  header is trusted as it arrives: turn it on only behind a proxy that
  authenticates every request and replaces any copy the client sent
  (removes or overwrites it, never appends to it), with the console
  reachable from that proxy alone.
- Requests that change anything need a header a cross-site form cannot
  send, and one from another origin is refused; on loopback a request for
  another host name is refused (DNS rebinding). No response carries a CORS
  header.
- The page loads nothing from another host: its fonts (Atkinson
  Hyperlegible Next and Mono, Pretendard, Pretendard JP and JetBrains Mono,
  SIL Open Font License; the texts are in
  `console/web/public/licenses/`) are part of the build, so it works
  offline and in a private VPC.
- One ingestion or evaluation job per index namespace at a time, also for
  requests made at the same moment; the pipeline's namespace lease still
  guards against a `run-ingestion` started elsewhere. Stopping the console
  stops its jobs and waits up to the CLIs' stop grace (110 s) for them.

## Light and dark

The page has a light and a dark theme. It follows the operating system's
setting by default; **Theme** in the top bar (under **Menu** on a
narrow screen) switches it to *System*, *Light* or *Dark*, and the browser keeps
the choice. The graph, the charts and the evidence highlights follow the
theme.

## Languages

The page is in English, Korean, Japanese, Simplified Chinese, German,
Spanish, French, Italian, Portuguese and Russian (the languages the
library supports), chosen in the top bar,
defaulting to the browser's language and kept in the browser. Documents,
questions and answers can be in any language; numbers, dates, durations
and currency follow the chosen language.

To add a language: copy `console/web/src/i18n/locales/en.json` to
`<code>.json` and translate the values (keep every key and every
`{{placeholder}}`; plural keys take the suffixes `Intl.PluralRules` gives
that language: `_one`, `_few`, `_many`, `_other`...), add a glossary of
its terms in `src/i18n/glossary/<code>.json`, and register it in `LOCALES`
in `src/i18n/i18n.tsx`. `npm test` fails when a locale lacks a key, has an
extra one, changes a placeholder or has the wrong plural forms.

## Develop the web client

```bash
cd console/web
npm ci
npm run dev        # http://127.0.0.1:5173, /api forwarded to run-console on 8501
npm run typecheck && npm run lint && npm test
npm run build
```

- The design brief (palette, type scale, references, what to avoid) is
  [`console/web/DESIGN.md`](../../console/web/DESIGN.md); change it first
  when the direction changes. `npm run fonts` (run by `dev`, `build` and
  `typecheck`) writes `src/styles/fonts.css` from the `@fontsource`
  packages: WOFF2 only, the weights and subsets the styles use.
- `npm run test:smoke` runs the Playwright smoke test against a running
  console (`CONSOLE_URL`, the printed address with its token); it skips when
  no browser is installed (`npx playwright install chromium`).
- `node scripts/screenshots.mjs --base-url <url> --out <dir>` screenshots
  every page (`--locales en,ko --widths 1440,390`).
- `node scripts/record-tour.mjs --base-url <printed address> --out <dir>`
  records a scripted tour of at most 25 seconds (a question, its cited file and page, its sources, the trail into the
  graph, an evaluation comparison, the dashboard): each step waits for what
  it shows and fails with a screenshot rather than record a broken state;
  waits on models are cut. With `ffmpeg` on the path it writes the edit as
  an MP4 and a GIF of the same framing.

## Limits

- One user on one host: no accounts and no access control between users. A
  conversation stays in the page that asked it, but its questions are
  recorded with everyone else's ([What it reads and
  writes](#what-it-reads-and-writes)).
- The Graph page draws the best-connected entities of a large graph
  (`graph.visualization.interactive.max_nodes`, 600 by default, the cap of
  `run-visualization`'s interactive page too); the others are found by name
  or in the table. Of the relationships between them it draws at most
  `interactive.max_edges` (3000), each entity's strongest first, and says
  so under the canvas; an entity's panel lists all of its relationships.
- A job's progress is per stage (ingestion), or per answer and saved run
  (evaluation), not per document; the answers count only at a log level
  that shows INFO lines (`logging.level`).
- Running the console against the AWS stack's Neptune and OpenSearch works
  as the CLIs do, through the config, but has not been measured there yet.
- Its memory swings under steady load unless glibc's malloc arenas are
  capped: run a console that stays up with `MALLOC_ARENA_MAX=2` in its
  environment. The queries' CPU-bound steps run on worker threads, each of
  which can grow its own arena. In a 2-hour run at about 1.5 requests a
  second, a console's RSS rose from 322 MB to 673 MB in 72 minutes with the
  default before the allocator gave much of it back, and stayed within
  +50 MB with two arenas; no request failed either way, and no Python object
  leaked. The AWS stack's query task sets it (the ingestion task does not).
