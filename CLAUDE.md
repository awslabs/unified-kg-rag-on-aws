# Project Guide for Claude Code

AWS-native Knowledge Graph RAG framework. Reimplements the Microsoft GraphRAG,
LightRAG, HippoRAG 2 and RAPTOR methodologies on Bedrock + Neptune +
OpenSearch, with DynamoDB for incremental-indexing state.

## Architecture (hexagonal / ports & adapters)

The package is laid out in explicit hexagonal layers so the four RAG
methodologies (see *Capabilities & CLIs*) share one
ingestion/indexing/caching/hybrid-search infrastructure and only differ at
the algorithm layer. Dependencies point **inward**. Layers, outermost first —
a module imports its own layer and later ones, never an earlier one, and
that includes lazy and `TYPE_CHECKING` imports:
`application/cli` → `evaluation` → `application` → `adapters` → `ports` →
`domain` → `shared`.
`tests/unit/test_layering.py` enforces this and the rules below (its
allowlist of exceptions is empty; keep it so).

- **Root facade (`unified_kg_rag/__init__.py`)**: the public API. It lazily
  re-exports the names users and extenders import (`from unified_kg_rag import
  GraphRAGChain, Providers, ...`); everything else is internal. Adding or
  removing a name means editing `tests/unit/test_public_api.py` (and a
  CHANGELOG "Breaking" entry for a removal or rename). Inside the package,
  import from it only `__version__`.
- **`domain/`**: technology-agnostic core — `models/` (Pydantic; the
  methodology catalogue in `methodology.py`), pure
  algorithms (`ingestion/` merge/delta/resolve/analyze, community clustering
  (`community_clustering`), the methodology → stage map (`methodologies`),
  stage cache keys, document identity, visualization data and layout;
  `retrieval/` store names, index prefixes, hybrid normalization, PPR,
  abstention), and `prompts/` templates. Imports
  only `shared`: no port or adapter, not even for typing — domain code that
  reads a store declares the subset it needs as its own `Protocol`
  (`delta_detector.DocStatusReader`, pinned to `DocStatusPort` by
  `tests/unit/test_fake_port_signatures.py`). No boto3/LangChain/backend
  imports, direct or transitive (`tests/unit/test_domain_purity.py` imports
  every domain module in a clean interpreter and checks `sys.modules`).
- **`ports/`**: the interfaces the application wires and the adapters
  implement, written in terms of the domain models: `Protocol`s (the
  doc-status registry, content guard, model factories and token counter,
  graph queries, the vector store's concerns) and the write-side indexer
  ABCs `BaseIndexer`/`GraphIndexer`/`VectorIndexer`. `ports/__init__` is
  the port catalog (every port, by name); `docs/design/architecture.md`
  §2.2 maps each to its adapters. The
  retrieval/evaluation abstract bases are *adapter bases* (they construct infra
  in `__init__`): `ports/__init__` names them but does not export them; import
  them from `adapters.retrieval.base` / `adapters.evaluators.base`.
- **`adapters/`**: concrete technology bindings. Rule: vendor packages hold
  clients/engines/model factories/caches, role packages hold port impls
  (a role package may import a vendor one, not the reverse; of the adapters a
  vendor package imports only the other vendor and the vendor-neutral kernel
  `llm/` + `observability/`, which import no other adapter package). Vendor:
  `aws/` (Bedrock, Neptune/OpenSearch clients, S3), `local/`
  (Ollama/OpenAI-compatible, graph store `sqlite_graph.py`, vector engine
  `search_engine/`). Role: `storage/` (indexers, incl.
  `sqlite_graph_indexer.py`), `retrievers/`, `doc_status/` (DynamoDB/SQLite
  `DocStatusPort` impls), `guardrail/` (Bedrock `ContentGuardPort` impl).
  Also `llm/` (provider-neutral chain assembly, retry, token estimate, the
  LangChain batch/XML helpers in `llm/langchain.py`), `search_strategies/`,
  `retrieval/` (bases + strategy registry + hybrid scorer + token/memory
  managers), `ingestion/` (LLM/IO-coupled chunker/extractor/loader/parser/
  translator/document converter), `renderers/`, `evaluators/` (incl. the
  evaluator bases), and the plugin registries' and shared readers' packages.
  The full package list, each one's kind, is the tree in
  `docs/design/architecture.md` §2.1; keep it there, not here.
- **`application/`**: orchestration — `ingestion/` (pipeline + stages, stage
  cache and resume managers, `resume`, `pipeline_metrics`),
  `storage/indexing_manager` (with `cross_run_merge`, `removal`,
  `reannotation`, `stored_items`), `retrieval/rag_chain` (with
  `query_processing`, `filter_validation`), `prompts/`, `config.py` (`get_config`), and the
  composition root `bootstrap.py`. Only `bootstrap.py` and `cli/` (the entry
  points; pyproject scripts resolve to `unified_kg_rag.application.cli.*`)
  import vendor bindings or port implementations; everything else receives
  them (`Providers`, `build_query_guard`, `build_checkpoint_sync`).
- **`shared/`**: leaf kernel — logging, exceptions, metrics, observability
  hooks, write fence, pure `utils/`. It imports no other layer, so anything
  that needs domain models belongs in another layer; `setup_logging` takes
  the config structurally. Keep `shared/__init__` and `shared/utils/__init__`
  dependency-light (the domain imports them).
- **`evaluation/`**: a real logic package and its own layer (evaluators +
  manager, driven by the CLIs). Of the application it imports only
  `application.retrieval` and `application.bootstrap`, reaches the stores only
  through the chain (`GraphRAGChain.check_filter_*`) and imports no store
  adapter. The `ragas` LLM judge needs the `eval` extra (`assertion` needs none).
- **Registries over hardcoded dispatch**: search strategies register via
  `@register_strategy` (`adapters/retrieval/strategy_registry.py`). Follow this
  pattern — and `ParserFactory.register_loader` / `@register_renderer` —
  instead of `if/elif` dispatch, and outside a plugin package import only its
  root (renderers and evaluators: also their `base` module; schema and seed
  sources and search strategies: the root only, the strategy registry being
  `adapters/retrieval/strategy_registry.py`); `_PLUGINS` in
  `tests/unit/test_layering.py` is the list. `EvaluationManager._resolve_evaluator_class`
  is the one explicit type → class map (a new evaluator adds a branch there).

See `docs/design/architecture.md` §2 for the full layer map and dependency rule
(`docs/design.md` indexes every design section and the page holding it).

### Adding things
Recipes for new strategies, backends, evaluators, renderers, parsers and
config sections live in one place: `docs/guides/extend.md` (§15 "Extension Guide")
(read it before extending; update it, not this file, when a recipe changes).
The rules to keep in mind:
- Extend through the registries and the one evaluator type map, never new
  `if/elif` dispatch.
- Inject backends through constructors (`Providers`, `vector_indexer=`/
  `graph_indexer=`, `retriever_builders=`, `doc_status=`); never hardcode a
  backend into a manager's `__init__`.
- A config field change means a user-facing `Field(description=...)` and
  `uv run python scripts/gen_config_reference.py` (regenerates
  `docs/reference/configuration.md`; `tests/unit/test_config_reference.py`
  checks it).

## Capabilities & CLIs

- **Four retrieval methodologies** (`Methodology`; strategy per query via
  `RAGInput.search_strategy`, `auto` routes): GraphRAG community-summary
  (`drift`/`global`/`local`/`simple`), LightRAG dual-level keyword
  (`mix`/`hybrid`/`naive`), HippoRAG 2 Personalized PageRank (`ppr`; `local`
  ranks its text units by it by default) and RAPTOR summary tree (`tree`,
  opt-in); `iterative` wraps `ppr` (the default), `mix` or `local` with
  follow-up rounds. They share ingestion, indexing, caching, multilingual and hybrid-scoring
  infrastructure; only the retrieval algorithm differs. Every strategy class
  declares its `methodology`; `indexing.methodologies` selects what ingestion
  builds (the stages follow), the build record names what a namespace holds,
  and a strategy reading what it does not hold is refused before any model
  call (`docs/design.md` §4.6, §6).
- **Incremental indexing**: enable the doc-status registry
  (`providers.doc_status.enabled`; DynamoDB, or SQLite in local mode) to diff a corpus by content hash and only
  (re)index new/changed documents, merging into the live graph
  (`IncrementalIndexer`, `ingestion/merge/`, idempotent `upsert_*`/`delete_by_id`
  on both indexers). The registry lists each document's text units; a
  deletion asks the stores what cites them and removes only what no surviving
  text unit still states.
- **CLIs** (`pyproject` scripts): `run-ingestion`, `run-rag`, `run-eval`,
  `run-visualization` (render from exported graph data, no ingestion),
  `run-prompt-tuning` (profile a corpus → domain-adapted `custom_prompts` YAML),
  `prepare-benchmark` (`musique`: corpus + `run-eval` dataset, downloaded at
  run time, never committed; `assertions`: questions and assertions from
  your corpus; `structural`: graph-structure questions), `run-describe` (a
  namespace's methodologies, strategies and counts; graph export),
  `run-mcp-server` (one namespace as read-only MCP tools for agents,
  `application/cli/mcp_*.py`), `run-console` (the local web console,
  `application/cli/console/`). `run-eval --search-strategy a,b --repeats N`
  runs a paired comparison (`evaluation/comparison.py`, optional
  `--pairwise-judge`). `docs/reference/cli.md` lists every flag; it is
  generated from the parsers by `scripts/gen_cli_reference.py`, so change a
  flag's `help=` and regenerate (a unit test fails when it is stale).
- **Evaluation**: three LLM-free evaluators (the defaults; `run-eval
  --evaluators` picks per run) plus `ragas` and `assertion` (opt-in LLM
  judges): `graph_aware` (entity/relationship coverage = recall, from
  ground-truth `expected_entities`/`expected_relationships`; precision/F1
  intentionally not emitted — see the evaluator docstring), `retrieval`
  (hit@k/recall@k/MRR against `reference_sources`) and `answer_match` (exact
  match/token F1 against `answer` + `metadata.answer_aliases`).
- **Visualization**: ingestion only exports `visualization_data.json`
  (`graph.visualization.export_data`); `run-visualization` renders it through
  the renderers registered via `@register_renderer` (`adapters/renderers/`,
  one registry + `RenderContext`). The interactive renderer needs the `viz`
  extra; the static charts need none.
- **Extras**: `eval` (the ragas judge) and `viz` (pyvis) are optional, like
  `otel`, `ontology` (rdflib), `mcp` (the MCP SDK of `run-mcp-server`),
  `console` (FastAPI and Uvicorn of `run-console`), `local`, `cross-encoder`
  (the local reranker), `docx` and `unstructured`; a feature whose extra is missing fails
  fast with a `ConfigurationError` naming the extra. Tests that need one use
  `tests/fixtures/extras.py`; the CI `core-install` job runs without them.
- **Docs**: user docs start at `docs/index.md` (the hub), with task pages in
  `docs/guides/`, concepts and measured evidence in `docs/concepts/`, and
  reference in `docs/reference/`, including the generated `cli.md` and
  `configuration.md`. Operator
  procedures are in `docs/operations.md`, extension recipes in
  `docs/guides/extend.md` (§15). Where content goes, the Korean (Tier-1) pages and
  the docs checker (`uv run python scripts/check_docs.py`):
  CONTRIBUTING.md *Documentation*.

## Code standards

- **Types**: modern built-ins (`list`, `dict`, `X | None`); no legacy `typing.List`.
- **Models**: Pydantic at all boundaries (not dataclasses, except frozen config records).
- **Files**: `pathlib`, not `os.path`.
- **Packages**: `uv` (`uv sync`, which includes the dev group), not pip.
- **Logging**: `%`-formatting, not f-strings — `logger.info("did %s", x)`.
- **LLM calls**: LangChain LCEL (`prompt | llm | parser`); prompts live in
  `unified_kg_rag/domain/prompts/*.py` for version control, overridable via
  `custom_prompts` config.
- **Exceptions**: specific custom types from `shared/exceptions.py`; fail fast at
  boundaries; degrade gracefully only where recovery is meaningful.

## No customer data (MANDATORY)

This is a public repository. Customer-identifying or
customer-confidential content MUST NEVER appear in application code, tests,
evaluation datasets, fixtures, prompts, comments, docs, diagrams, or commit
messages. This includes: customer/project names and codenames (e.g. internal
engagement names), real contract figures/clauses, document filenames from a
customer corpus, account ids, endpoints, and internal hostnames.

- **Tests/fixtures/eval**: use neutral *synthetic* data (generic entities like
  "Vendor"/"Buyer", made-up amounts). Never paste real customer text.
- **Real-corpus tests**: keep non-public corpora out of the repo entirely; the
  gitignored `.test-corpus-backup/` is for local copies only.
- **Before committing**: grep the staged diff for customer terms.

## Testing

Layout: `tests/{unit,integration,property,fixtures/fakes}/`. Markers: `unit`,
`integration`, `property`, `aws` (real AWS — skipped in CI), `slow`, `perf`
(timing assertions — weekly job only), `weekly` (heavy fidelity cases against
the original libraries — the weekly `fidelity` workflow; pull requests run a
sample).

- Tests run **AWS-free by default**. Use the port-based in-memory fakes in
  `tests/fixtures/fakes/` (e.g. `FakeDocStatusStore`) instead of mocking boto3
  ad hoc; use `moto` when an adapter must be exercised against a boto3 surface.
  `tests/unit/test_fake_port_signatures.py` fails if a fake's method
  signatures drift from the port's.
- Each test times out after 120 s (`pytest-timeout`; override with
  `@pytest.mark.timeout(n)`).
- `tests/integration/test_local_stores.py` needs `LOCAL_STORES=1` and the
  `docker/compose.local.yaml` stores; the CI `local-stores` job runs it.
- `tests/integration/test_embedded_e2e.py` runs `backend: local` end to end on
  the embedded SQLite stores (no containers, no AWS) in the default jobs.
- `pytest-asyncio` is in `asyncio_mode = "auto"` — `async def test_*` just works.
- Property tests (`hypothesis`) cover invariants: merge laws, incremental
  rounds and interrupted runs converging with a full build, fusion
  monotonicity; the `DocStatusPort.diff` partition runs against every registry
  in `tests/integration/test_doc_status_conformance.py`.
- Coverage gate ratchets up with measured coverage (the `--cov-fail-under` floor in
  `quality.yml` sits just under it: currently 97.3, measured ~97.34%, the
  subprocess tests' children included via coverage's `patch`). Run:
  `uv run --extra otel --extra eval --extra viz --extra ontology --extra mcp --extra docx --extra console pytest -m "not aws and not perf and not weekly" -n logical --cov=unified_kg_rag`.

## Quality gate

CI (`.github/workflows/quality.yml`) runs ruff, black, isort, mypy, and
pytest+coverage; `.pre-commit-config.yaml` runs the linters and mypy, not
pytest or coverage. Install hooks with `pre-commit install`.

## Git & collaboration workflow

Treat `main` as protected shared history. These rules apply to human
contributors **and** to Claude Code working in this repo.

- **Never commit or push directly to `main`.** Do all work on a topic branch
  (`feat/…`, `fix/…`, `docs/…`, `chore/…`) and land it through a Pull Request,
  even for solo work — the PR is the review checkpoint and the audit trail.
- **One logical change per PR/commit.** Keep them small and focused; don't mix a
  refactor, a feature, and a doc fix in one commit.
- **Conventional Commits** for every message: `type(scope): summary` in the
  imperative mood, ≤72-char subject. Types: `feat`, `fix`, `docs`, `refactor`,
  `test`, `chore`, `style`, `perf`, `ci`, `build`. Body explains *why*, not
  *what* the diff already shows.
- **Green before you push.** Run `uv run pytest` (its addopts deselect `aws`, `perf` and
  `weekly`) and the pre-commit
  hooks (ruff/black/isort/mypy) locally; never push a commit that fails the CI
  quality gate. Fix formatting *before* committing, not in a follow-up.
- **No force-push to `main`, no history rewrites**: they break every clone,
  fork, and open PR.
- **Never merge your own PR without review** when a second maintainer is
  available; for genuinely solo changes, still open the PR, let CI pass, and use
  a squash-merge so `main` keeps one clean commit per change.
- **Ask before side-effecting actions** — pushing, opening/merging PRs, tagging
  releases, and any AWS resource creation or real-AWS tests. Approval for one
  action is not standing approval for the next.
- **Customer-data check is a hard blocker.** Before every commit, grep the
  staged diff for customer terms (see *No customer data* above); never commit or
  push a change that contains any.

## Notes

- This file holds project conventions for Claude Code and contributors.
- `references/` is gitignored: a place for local copies of the upstream
  GraphRAG and LightRAG sources used as porting reference, not part of this
  package.
- Ask before side-effecting AWS actions (resource creation, real-AWS tests).
