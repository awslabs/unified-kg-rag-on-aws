# Getting started locally

> 🇰🇷 한국어판: [local.ko.md](./local.ko.md)

Local mode runs ingestion, querying and evaluation on one host without an AWS
account, for development and evaluation (AWS stays the default). By default
the graph store, the vector/lexical store and the registry are SQLite files, so
the only service to run is [Ollama](https://ollama.com) at
`http://localhost:11434`. This page indexes a two-file sample corpus, queries
it with a GraphRAG and a LightRAG strategy and scores the answers without an LLM judge.

Local mode is for development and evaluation only: the embedded stores serve
one host and about 100,000 documents per index, the containers have no
authentication or TLS, and small local models extract weaker graphs. The
[Local mode](../guides/local-mode.md) guide covers the providers, the
differences from AWS mode and the stores in containers.

## Install

You need Python 3.11.5–3.13 and Ollama. Install the package from PyPI into a
virtual environment with the `local` extra (the Ollama and OpenAI-compatible
clients, no PyTorch) and pull the two default models:

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install 'unified-kg-rag-on-aws[local]'
ollama pull qwen2.5:7b-instruct
ollama pull bge-m3
```

The commands on this page then run as written, in that activated
environment. Two alternatives:

- **A uv project.** With [uv](https://docs.astral.sh/uv/), create the
  project on Python 3.12 (`uv init --python 3.12`; `uv add` does not check a
  package's upper Python bound), run `uv add 'unified-kg-rag-on-aws[local]'`
  and prefix the commands on this page with `uv run`.
- **A clone**, which [Open the console](#open-the-console) needs for its
  web-client build: `git clone
  https://github.com/awslabs/unified-kg-rag-on-aws.git`, then `uv sync
  --no-dev --extra local` in it, and prefix the commands on this page with
  `uv run --no-dev`. `--no-dev` leaves out the contributors' test and lint
  tools, which `uv sync` and `uv run` install without it. `uv sync` is
  exact: a later one removes the extras it is not given, so add an extra to
  this command, or pass `--inexact` ([Install](./aws.md#install)).

**Reranking.** The local preset reranks with a cross-encoder, which needs
the `cross-encoder` extra: `pip install
'unified-kg-rag-on-aws[local,cross-encoder]'` (`uv add` the same spec in a
uv project, `uv sync --no-dev --extra local --extra cross-encoder` in a
clone). Without it queries keep the fused order (logged once, at INFO:
each result's `metadata.rerank.status` is `unavailable`; a reranker you
set in the config or a flag warns instead). On an Intel Mac (macOS x86_64)
the extra installs nothing, because transformers 5.25.0 already turns off
PyPI's newest PyTorch there (2.2.2), so queries in a new environment keep the
fused order. On an Apple Silicon Mac the extra needs macOS 14 or later. On
Linux the extra needs glibc 2.28 or later and installs the CUDA build of
PyTorch (several GB).
For the CPU build, with `pip` install it first, `pip install torch --index-url
https://download.pytorch.org/whl/cpu`, then the extras; in a clone run
`uv sync --no-dev --extra local` then
`uv pip install --torch-backend cpu -e '.[local,cross-encoder]'` (a later
plain `uv sync` removes it).

## Ingest a sample corpus

Create two short text files (the names, companies and figures are made up):

```bash
mkdir -p sample-corpus
cat > sample-corpus/acme.txt <<'EOF'
Acme Robotics is a manufacturer of warehouse robots based in Springfield.
Alice Chen is the chief engineer at Acme Robotics and leads its motion-control team.
In 2024 Acme Robotics signed a supply agreement with Globex Sensors.
EOF
cat > sample-corpus/globex.txt <<'EOF'
Globex Sensors makes lidar sensors for mobile robots.
Bob Martin runs the sensor division of Globex Sensors.
Under its agreement with Acme Robotics, Globex Sensors supplies the lidar units
for the Acme warehouse robots.
EOF
```

Index it:

```bash
run-ingestion --backend local --source-directory ./sample-corpus
```

- **Files.** Without a config file the stores live in `.unified-kg-rag/` of
  the working directory (`graph.sqlite3`, `vector.sqlite3` and the
  registry's `doc-status.sqlite3`), so run every command from the
  same directory, or use a config file with `backend: local` (relative paths
  resolve against its directory). `run-ingestion` also writes `./cache/`
  (`--cache-directory`): each run's stage cache and its
  `visualization_data.json`, the path the run prints. To start over, delete
  the `.unified-kg-rag/` directory (and `./cache/`, to free its space) or
  run once with `indexing.reset: true`.
- **Incremental indexing** is on in the preset (the SQLite doc-status
  registry; the run logs its absolute path): a run again over the same
  folder processes only new, changed and failed documents.
  `providers.doc_status.enabled: false` turns it off. Stores built by a run
  with the registry off hold documents the registry does not list, so the
  first run with it on exits 2 ("was built by a run with the doc-status
  registry off"): run it once with `indexing.reset: true` (for example
  `UKR__INDEXING__RESET=true`), which rebuilds the stores and fills the
  registry; later runs are incremental.

## Query with GraphRAG and LightRAG

`local` is the GraphRAG strategy for questions about specific entities and
their relationships; `mix` is the general LightRAG strategy:

```bash
run-rag --backend local --search-strategy local --verbose --query "Who is the chief engineer at Acme Robotics?"
run-rag --backend local --search-strategy mix --verbose --query "How are Acme Robotics and Globex Sensors related?"
```

`--verbose` prints, after the answer, the query's extracted entities,
every source it used (each with the `[n]` the answer cites it by, `-` for
one its context did not show, then its rank, its type, `entity`,
`relationship` or `text`, its name or file, its score and a snippet) and
the retrieval metrics. The commands log every step at `INFO` to stderr
(stdout holds only the result: `> answer.txt` keeps the answer, its
citations and a sources line as plain, unwrapped lines, and the banner,
settings and progress go to stderr when stdout is not a terminal);
prefix them with `UKR__LOGGING__LEVEL=WARNING` or pass `--log-level WARNING`
to see only warnings next to the result.

With the `cross-encoder` extra, the first query downloads the default rerank
model, the cross-encoder `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1`, from
Hugging Face at the commit that `providers.rerank.revision` names, so it needs
internet access once and takes longer; later queries use the cached copy.
Offline, download that commit beforehand or set
`providers.rerank.kind: none`
([Local mode](../guides/local-mode.md)).

Without `--search-strategy`, an LLM router picks a strategy per query
(`auto`). [Search strategies](../concepts/retrieval.md#search-strategies--when-to-use-which)
explains when to use which.

## Evaluate without an LLM judge

Write a small dataset. `answer` feeds `answer_match`, `reference_sources`
feeds `retrieval` and `expected_entities` feeds `graph_aware`
([Eval data format](../guides/evaluate.md#eval-data-format)):

```bash
cat > sample-eval.json <<'EOF'
[
  {
    "id": "q1",
    "question": "Who is the chief engineer at Acme Robotics?",
    "answer": "Alice Chen",
    "reference_sources": ["acme.txt"],
    "expected_entities": ["Alice Chen", "Acme Robotics"]
  },
  {
    "id": "q2",
    "question": "Which company supplies the lidar units for the Acme warehouse robots?",
    "answer": "Globex Sensors",
    "reference_sources": ["globex.txt"],
    "expected_entities": ["Globex Sensors", "Acme Robotics"]
  }
]
EOF
```

The three evaluators on by default need no LLM judge. Compare the two
strategies on the same questions:

```bash
run-eval --backend local --data-path sample-eval.json --search-strategy local,mix
```

Each strategy's results, reports and summary, and
`evaluation_comparison_<timestamp>.json` (each metric of `mix` paired against
`local`), are written to `outputs/evaluation/run_<timestamp>_<id>/`.
[Evaluators](../guides/evaluate.md#evaluators) and
[Comparing strategies](../guides/evaluate.md#comparing-strategies) explain the
metrics; two questions show the mechanics only, so measure on a few hundred
before you trust a difference.

## Open the console

The web console asks, ingests, evaluates and draws the graph on the same
local stores. It needs the `console` extra; a release wheel carries its built
web client, and `--backend local` works without a config file, as for the
commands above:

```sh
pip install 'unified-kg-rag-on-aws[local,console]'
run-console --backend local --source-directory .
```

Open the address it prints. [Console](../guides/console.md) describes
each page. In a clone, build the web client once with Node.js 20.19 or later
and keep the clone's `uv run --no-dev` prefix:

```sh
uv sync --no-dev --inexact --extra console
(cd console/web && npm ci && npm run build)
uv run --no-dev run-console --backend local --source-directory .
```

## Next steps

- [Local mode](../guides/local-mode.md): other model servers, the stores in
  containers, Bedrock models with local stores.
- [Configuration](../guides/configure.md): how the configuration loads and
  the settings most runs change.
- [Getting started on AWS](./aws.md): the same flow on Amazon Neptune,
  Amazon OpenSearch and Amazon Bedrock.
