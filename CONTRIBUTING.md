# Contributing Guidelines

Thank you for your interest in contributing to our project. Whether it's a bug report, new feature, correction, or additional
documentation, we greatly value feedback and contributions from our community.

Please read through this document before submitting any issues or pull requests to ensure we have all the necessary
information to effectively respond to your bug report or contribution.


## Reporting Bugs/Feature Requests

We welcome you to use the GitHub issue tracker to report bugs or suggest features.

When filing an issue, please check existing open, or recently closed, issues to make sure somebody else hasn't already
reported the issue. Please try to include as much information as you can. Details like these are incredibly useful:

* A reproducible test case or series of steps
* The version of our code being used
* Any modifications you've made relevant to the bug
* Anything unusual about your environment or deployment

For this project, also include the Python version, the AWS region, the CLI command you ran, the relevant part of your
`config.yaml` with endpoints, account ids and credentials removed, and the error or log lines. Log records at `INFO`
and above do not contain query or corpus text; `DEBUG` logs do, so review them before attaching. The issue templates
in [`.github/ISSUE_TEMPLATE/`](./.github/ISSUE_TEMPLATE/) ask for these fields.


## Contributing via Pull Requests

Contributions via pull requests are much appreciated. Before sending us a pull request, please ensure that:

1. You are working against the latest source on the *main* branch.
2. You check existing open, and recently merged, pull requests to make sure someone else hasn't addressed the problem already.
3. You open an issue to discuss any significant work - we would hate for your time to be wasted.

To send us a pull request, please:

1. Fork the repository.
2. Modify the source; please focus on the specific change you are contributing. If you also reformat all the code, it will be hard for us to focus on your change.
3. Ensure local tests pass.
4. Commit to your fork using clear commit messages.
5. Send us a pull request, answering any default questions in the pull request interface.
6. Pay attention to any automated CI failures reported in the pull request, and stay involved in the conversation.

GitHub provides additional document on [forking a repository](https://help.github.com/articles/fork-a-repo/) and
[creating a pull request](https://help.github.com/articles/creating-a-pull-request/).


## Development workflow

### Set up

You need Python 3.11.5–3.13 and [uv](https://docs.astral.sh/uv/). AWS credentials are needed only for real-AWS runs; the
test suite runs without AWS.

```bash
git clone https://github.com/<your-username>/unified-kg-rag-on-aws.git
cd unified-kg-rag-on-aws
# The package, the dev group and the extras CI's quality job installs (.github/workflows/quality.yml).
uv sync --extra otel --extra eval --extra viz --extra ontology --extra mcp --extra docx --extra console
uv run pre-commit install   # runs ruff, isort, black and mypy on every commit
```

Without uv: create a virtual environment, activate it, and run
`pip install -e '.[otel,eval,viz,ontology,mcp,docx,console]' --group dev` (pip 25.1 or later).

### Branches and pull requests

- Never commit to `main`. Work on a topic branch named after the change type, for example `feat/…`, `fix/…`,
  `docs/…` or `chore/…`, and land it through a pull request.
- Keep one logical change per pull request and per commit. Do not mix a refactor, a feature and a documentation fix.
- Fill in the [pull request template](./.github/PULL_REQUEST_TEMPLATE.md).
- Pull requests are squash-merged after CI passes and a maintainer approves, so `main` keeps one commit per change.
- Add a changelog entry for any user-visible change: a fragment in `changelog.d/`, not an edit of
  [CHANGELOG.md](./CHANGELOG.md) ([Changelog entries](#changelog-entries)). Release history belongs in the changelog
  only, not in `docs/` ([Documentation](#documentation)).
- A **Breaking changes** entry covers what users depend on: the names exported from `unified_kg_rag` (pinned in
  `tests/unit/test_public_api.py`; changing that list is a deliberate API change), configuration keys, CLI flags and
  exit codes, the keys of every `--output-format json` document and their meaning
  ([exit codes and JSON output](./docs/reference/exit-codes-and-json.md)), the `ErrorClass` values (`error_class`, the
  stable key of a failure on every surface; a new value may be added, none renamed), the MCP server's tool names,
  input schemas and result fields, index and registry formats, and the CDK stack's inputs and outputs. Moving or
  renaming an internal module is not a breaking change and needs no entry; neither does a change to code only reached
  through internal imports, nor to the console's `/api/*` routes, which are private to its web client, nor to an
  `error_type` (informational) or a message's wording.
- Entries compare with the last release. A fix to something not yet released amends that change's fragment instead
  of adding a *Fixed* one, which lists only bugs a release had. Add a user's action as an `upgrading` fragment (the
  next numbered *Upgrading* step; start it "From a `main` checkout" when only unreleased formats or keys need it), and
  link the docs page rather than repeating it. Refer to another *Upgrading* step by its subject, not its number.

### Changelog entries

Each entry of the next release is one file in [`changelog.d/`](./changelog.d/README.md), which
[towncrier](https://towncrier.readthedocs.io/) builds into `CHANGELOG.md` at a release; `## [Unreleased]` in the file
holds only towncrier's start marker (`tests/unit/test_changelog_fragments.py` fails on an entry written there). Two
pull requests no longer edit the same lines, so their entries never conflict.

- Name the file `<pull request number>.<type>.md`, the type one of `upgrading`, `breaking`, `added`, `changed`,
  `deprecated`, `removed`, `fixed` and `security` (the sections, in that order). Before the pull request has a number,
  `+<short-name>.<type>.md` works; rename it once the number is known: fragments render in number order, so a new
  entry is appended and the *Upgrading* steps keep their numbers, while an unnumbered one sorts last. A second entry
  of the same type in one pull request is `<number>.<type>.1.md`.
- Write the entry's text only, with no indent, wrapped at 118 characters (116 for an `upgrading` step): the template
  adds the bullet (or the step number) and indents the continuation lines, and the rendered lines stay within 120. Links are relative to the repository root, where `CHANGELOG.md` is.
- `uv run towncrier build --draft --version Unreleased` shows the section the fragments make;
  `uv run python scripts/compile_changelog.py` prints the whole file with it in `[Unreleased]`, which the changelog
  tests check.
- The `changelog` CI job (`towncrier check`) fails a pull request that adds no fragment. One with nothing a user
  reads (docs wording, tests, CI) carries the `skip-changelog` label instead.

### Commit messages

Use [Conventional Commits](https://www.conventionalcommits.org/): `type(scope): summary` in the imperative mood, with a
subject of 72 characters or fewer. Types: `feat`, `fix`, `docs`, `refactor`, `test`, `chore`, `style`, `perf`, `ci`,
`build`. The body explains why the change is needed; the diff already shows what changed.

```text
fix(incremental): retry documents whose extraction failed
```

### Moving code and `git blame`

Move or reformat code in a pull request of its own that changes nothing else, and add its commit on `main` to
[`.git-blame-ignore-revs`](./.git-blame-ignore-revs). GitHub's blame view skips the commits listed there; locally,
run `git blame --ignore-revs-file .git-blame-ignore-revs <file>`, or set it once with
`git config blame.ignoreRevsFile .git-blame-ignore-revs`. To follow lines that moved into another file (for example
from the former `config.py` into `unified_kg_rag/domain/models/config/`), add `-C -C`:
`git blame -C -C <file>`.

### Checks to run before pushing

CI ([`.github/workflows/quality.yml`](./.github/workflows/quality.yml)) runs the same checks, so run them locally first:

```bash
uv run pre-commit run --all-files               # ruff, isort, black, mypy and file hygiene
uv run pytest -n logical --cov=unified_kg_rag   # every suite with coverage, as CI's quality job runs it
```

Both run in the environment `uv sync` set up above (`uv run` keeps its extras). `-n logical` runs the suite on every
logical CPU through pytest-xdist, as CI does (`-n auto` counts physical cores only); coverage still combines across
the workers. CI measures coverage with `COVERAGE_CORE=sysmon` (Python
3.12's low-overhead tracer; the suite measures lines, not branches), which reports the same lines as the default
tracer.

CI fails below the coverage threshold set by `--cov-fail-under` in `quality.yml`. It also runs the suite on Python
3.11 and 3.13 (the two ends of `requires-python`), checks the optional
parsers on each supported Python, checks a core install without the `eval` and `viz` extras or the dev group (only the `test` group, the
test runner; tests that need an extra skip there; mark a new one with `tests/fixtures/extras.py`), runs the local-store smoke test, builds and runs the container image, and synthesizes `iac/` with cdk-nag. The
`coverage-combined` job adds the local-store job's coverage (the Neptune and OpenSearch adapters against real stores)
to the quality job's and writes the total to its job summary; it reports only, the floor applies to the quality job's
own report. A weekly [`hypothesis-explore`](./.github/workflows/hypothesis-explore.yml) run draws the property tests
from random seeds with a larger budget (`HYPOTHESIS_PROFILE=explore`); pull requests stay derandomized (`ci`). A weekly
[`fidelity`](./.github/workflows/fidelity.yml) run installs the original HippoRAG 2, RAPTOR and BenchmarkQED at pinned
commits and versions (outside the lock) and runs the parity tests that skip without them, failing if any still skips.
A weekly [`version-bounds`](./.github/workflows/version-bounds.yml) run installs the newest and then the lowest
versions that the ranges in `pyproject.toml` allow, where every other job installs `uv.lock`, and runs the suite on
each: a failure on `newest` is a release to support or to cap, one on `lowest` a floor to raise. No branch
protection requires it.
A nightly [`load-test`](./.github/workflows/load-test.yml) run (`scripts/loadtest/nightly.py`) sweeps, soaks and
chaos-tests the embedded stores with fake models and gates on errors, event-loop lag, RSS growth and convergence; it
only reports, no branch protection requires it ([Load testing](./docs/guides/load-testing.md)).
`iac/` is a separate uv project; if you change it, also run `cd iac && uv sync && uv run cdk synth -c enable_cdk_nag=true && uv run pytest` (see [`iac/README.md`](./iac/README.md)).

When a pull request changes `pyproject.toml` or `uv.lock` (or the check itself), the
[`licenses`](./.github/workflows/licenses.yml) workflow also syncs every extra and fails on any runtime dependency
whose licence is not a reviewed permissive one (an SPDX expression of the reviewed ids, or a reviewed classifier or
name, in `.github/scripts/check_licenses.py`), naming the package: copyleft, source-available, proprietary, unlabeled
and unrecognised licence strings alike; on any other pull request its jobs pass at once, so they report on every one.
Reviewed exceptions are listed there too, each with the licence strings reviewed (a licence text by its hash) and its
reason: an allowed name (each NVIDIA library by its own) reported under another licence fails until that licence is
reviewed too; add an id, a name or an exception only after reviewing the license. The `console-web` job
runs the same check over the runtime npm dependencies the console's web client bundles, from the license fields of
`console/web/package-lock.json`. It also runs `npm audit` over that lock and fails on an advisory at moderate or above
that [`.github/npm-audit-accepted.txt`](./.github/npm-audit-accepted.txt) does not list in the same way as the
`pip-audit` job's list below; accept only an advisory with no fixed release that does not reach the built client.

The [`security`](./.github/workflows/security.yml) workflow runs the Automated Security Helper (ASH: bandit, semgrep,
detect-secrets, checkov, cdk-nag, npm-audit) and fails on an unsuppressed finding at MEDIUM or above. Its `pip-audit`
job checks every locked runtime dependency (all extras, no dev group) and the CDK app's (`iac/uv.lock`) for known
vulnerabilities and fails on one
that [`.github/pip-audit-accepted.txt`](./.github/pip-audit-accepted.txt) does not list with the reason it does not
apply and the date it is accepted until (past it, the advisory gates again: re-read the reason before extending it);
remove a line once a fixed release is locked.

An advisory is published without a commit, so these advisory scans (`pip-audit`, the `console-web` job's `npm audit`
and the Trivy scans of the `docker` and `docker-unstructured` jobs) fail a pull request only when it changes a
dependency input: `pyproject.toml`, `uv.lock`, their `iac/` counterparts, `docker/`, the console's `package.json` or `package-lock.json`, an
accepted-advisory list, `.trivyignore.yaml` or the workflows and scripts that run the scans
(`.github/scripts/advisory_gate.py`). On any other pull request a finding is a warning in the job summary. Pushes to
`main`, manual runs and the daily scheduled run of the `quality` and `security` workflows fail on any finding, so an
advisory against a dependency `main` already has is reported there within a day: fix it in a pull request of its
own (a bump, or an accepted entry with its reason). To run ASH locally
(the same pinned version and dependency date, as CI does; reports land in the gitignored `.ash/ash_output/`):

```bash
uvx --exclude-newer 2026-11-01T00:00:00Z git+https://github.com/awslabs/automated-security-helper.git@e73de85c1db7f443276370c4a6f7501815756780 --source-dir .
```

Fix a true positive. For a false positive, suppress it with its reason: on the statement for a single site
(`# nosec B608 - <reason>`, `# nosemgrep: <rule id> - <reason>` on the line above, `# pragma: allowlist secret`), or
in `.ash/.ash.yaml` for a whole class of files (each entry has a `reason`). ASH matches `.gitignore` against the
absolute path, so in a checkout below a directory the file ignores (for example `.claude/worktrees/`)
detect-secrets, which scans ASH's file list, finds nothing; it also skips every path under a dot-directory, so a
checkout anywhere below one (`~/.claude/...`, `~/.cache/...`) is not scanned for secrets either. Run it from a clone
or a worktree outside such directories (`git worktree add --detach /tmp/ash-scan HEAD`).

No tracked file holds a URL with a literal password (`scheme://user:<password>@host`): secret scanners (GitLab's
"Password in URL" rule, detect-secrets) report one, and GitLab's pipeline secret detection reads each commit's history,
so an inline `# gitleaks:allow` added later does not clear it. A test that needs a URL with credentials builds it with
`userinfo_url` (`tests/fixtures/url_credentials.py`); a document writes the password as a placeholder (`<password>`).
`tests/unit/test_no_literal_url_credentials.py` fails on a literal in any tracked file.

gitleaks (default rules) finds no secret in the tree or the history. Its false positives are allowed in
[`.gitleaks.toml`](./.gitleaks.toml), which gitleaks loads from the scanned directory: each entry names the rule and
a whole-match pattern of the secret it reports, with what it matched, so it holds for the tree and every commit, no
edit elsewhere in a file moves it, and a real key beside the text is still found. The `gitleaks` job of [`security.yml`](./.github/workflows/security.yml) scans the tree and a
pull request's commits (the whole branch on a push). Scan a clone locally, not the work tree (`gitleaks dir` also
reads untracked files such as `__pycache__/`), with the image pinned by digest:

```bash
git clone --quiet . /tmp/gitleaks-scan
docker run --rm -v /tmp/gitleaks-scan:/repo:ro -w /repo \
  zricethezav/gitleaks@sha256:c00b6bd0aeb3071cbcb79009cb16a60dd9e0a7c60e2be9ab65d25e6bc8abbb7f \
  git . --log-opts=HEAD --redact --no-banner   # the history; then `dir .` for the tree
```

(`--log-opts=HEAD` reads the checked-out branch's commits; without it gitleaks reads every ref the clone has. Run
it from the clone's root, `-w /repo` and `.`: gitleaks loads `.gitleaks.toml` from the scanned directory.)

A new finding that is not a secret gets an entry in `.gitleaks.toml`: scope it to the rule (`targetRules`) and match
the secret gitleaks reports (`regexTarget = "secret"`), pinned at both ends (`^...$`), so a real key is still found on any line,
that one included.

### Pins Dependabot does not move

[Dependabot](./.github/dependabot.yml) updates both uv locks, the console's npm lock (`console/web`), the SHA-pinned
workflow actions and the local store images in `docker/compose.local.yaml`. These pins it cannot read; bump them by
hand, together where they must match:

- The uv version, `version: "0.14.0"` under every `astral-sh/setup-uv` step in `.github/workflows/` (Dependabot moves
  the action's SHA, not this input), and the `ghcr.io/astral-sh/uv` image `docker/Dockerfile` copies uv from
  (`COPY --from`, tag and digest). To stay on a release series on purpose, add an entry with the reason to `HELD` in
  `scripts/check_pins.py`: the weekly report then lists later releases as held, which opens no issue, and a newer
  patch of the series as behind.
- The container base image, the `BASE_IMAGE` ARG default in `docker/Dockerfile` (tag and digest; Dependabot does not
  resolve an ARG in `FROM`).
- The apt pins of the runtime stage's `apt-get install` lines in `docker/Dockerfile` (`libgomp1=…`, which only an
  image built with `unstructured` installs). Debian publishes a security fix to `trixie-security` before a
  `python:3.12-slim` digest ships it, so a fixable finding can fail the image scan while the base digest is current.
  Pin the fixed version in an `apt-get install` that every image runs, ahead of the `unstructured` case, with a
  comment naming the CVEs, and drop the pin once the base digest ships that version (the weekly check below says
  when). Bump a pin when the repository offers a newer version: the superseded one leaves the repository and the
  build fails.
- The AWS CDK CLI, `npm install -g aws-cdk@…` in the `iac` job of `quality.yml`, and that job's `node-version`.
- The ADOT collector sidecar, `COLLECTOR_VERSION` and `COLLECTOR_DIGEST` in `iac/stacks/compute_stack.py`.
- The Trivy image the `docker` jobs scan with (`aquasec/trivy`, tag and digest, in `quality.yml`).
- The gitleaks image, `zricethezav/gitleaks@sha256:…` in the `gitleaks` job of `security.yml` and in the command
  above (the same digest in both).
- The Hugging Face commit of the local preset's reranker, `LOCAL_RERANK_REVISION` in
  `unified_kg_rag/domain/models/provider_config.py`, together with the preset's `models.rerank` (a new model needs its
  own commit). Before moving it, load the model once at the new commit into an empty cache, and check that the load
  fetched only `model.safetensors` for the weights and only configuration and tokenizer files for the rest. Moving it
  also needs an `upgrading` fragment that tells users who run offline to download the new commit first.

The weekly [`pin-freshness`](./.github/workflows/pin-freshness.yml) workflow runs `scripts/check_pins.py`, which
compares the base image, uv, apt, ADOT, CDK CLI and Trivy pins with upstream (a base index whose amd64 and arm64
images are the pinned ones is current), and builds and scans the image with
the opt-in extras (a superset of the default image) as the `docker-unstructured` job does. It opens (or updates) one
issue listing the pins that are behind, the pins whose lookup failed and the fixable findings, and another when the
image does not build; a week that finds everything current (or the image built) closes it. A failed lookup leaves the
other pins and the scan to run, and fails the job after the issue is filed. The image scan (Trivy, `--severity HIGH,CRITICAL --ignore-unfixed`) fails a pull request on a fixable HIGH or CRITICAL
finding in either image; bump the pin that clears it, or accept it in [`.trivyignore.yaml`](./.trivyignore.yaml) with
its reason and an expiry.

### Tests

- Tests run without AWS. Use the port-based in-memory fakes in `tests/fixtures/fakes/` (for example
  `FakeDocStatusStore`) rather than ad-hoc boto3 mocks, and `moto` when an adapter must be exercised against a boto3
  surface.
- Markers: `unit`, `integration`, `property`, `aws` (real AWS, excluded in CI), `slow` (over 5 s; CI still runs
  them), `perf` (timing assertions; deselected by default and run only by the weekly `hypothesis-explore` job) and
  `weekly` (heavy fidelity cases; deselected by default, pull requests run a sample and the weekly `fidelity` job all
  of them), and `quarantine` (known flaky; deselected by default, see [Flaky tests](#flaky-tests)).
  `tests/conftest.py` applies `unit`, `integration` or `property` by the directory a test lives in. Each test times
  out after 120 s.
- `tests/integration/test_local_stores.py`, the `container` cases of the store conformance suites and of
  `test_embedded_e2e.py` run against the local containers in `docker/compose.local.yaml` when `LOCAL_STORES=1` is
  set (`LOCAL_STORES_GREMLIN_PORT` / `LOCAL_STORES_OPENSEARCH_PORT` point them at other ports).
- `tests/integration/test_golden_metrics.py` (the `golden-metrics` CI job) runs when `GOLDEN_METRICS=1` is set: every
  strategy's scores and answer fingerprints on the synthetic corpora must equal `tests/fixtures/golden_metrics.json`. A
  change that moves them on purpose regenerates it with `uv run python scripts/gen_golden_metrics.py` and commits the
  new baseline ([Evaluation: Golden metrics](docs/guides/evaluate.md#golden-metrics-the-ci-regression-gate)).
- `tests/integration/test_kill_at_write_points.py` kills a first build, an incremental run and a reset at each durable
  write (counted through the write fence) and recovers them by a resume, a new pipeline id and a reset; by default
  each write point is killed in one recovery mode, and `KILL_SWEEP=full` kills every point in every mode (run it after
  changing a write path of ingestion).
- Every test file passes when run on its own: the `test-isolation` job runs each unit, integration and property
  test file in a process of its own, so a file that passes only after another bound a lazy import or filled a cache
  fails there. No pull request runs it: it is part of the daily `quality` run on `main`, and of one started by hand
  (`gh workflow run quality.yml --ref <branch>`). Run the file you add or change on its own (`uv run pytest <file>`),
  or a whole directory with `python scripts/check_test_isolation.py tests/unit`. A new directory under `tests/` goes
  into one of the job's two shards (`tests/unit/test_check_test_isolation.py` fails until it does).
- Tests, fixtures and evaluation data use synthetic content only (generic entities such as "Vendor" and "Buyer",
  made-up amounts). Never add real corpus text, customer names, account ids, endpoints or hostnames to code, tests,
  docs or commit messages.

### Flaky tests

A test that fails without a change that explains it and passes when run again is flaky. A rerun only classifies a
failure as flaky; it never counts as a pass, and nothing retries a test automatically.

1. Open an issue (label `flaky`) with the failing run, the error and how often it failed.
2. Fix it, or, when the fix takes longer, quarantine the test in its own pull request:

   ```python
   @pytest.mark.quarantine(issue=1234, expires="2026-12-28", reason="batch order differs under load")
   def test_the_batches_keep_their_order(): ...
   ```

   `issue` is the issue's number, `expires` a date at most 14 days ahead and `reason` how it fails. The marker
   deselects the test from every job but `quarantine`, a non-required CI job that runs the quarantined tests and
   lists each outcome in its job summary without failing.
3. Before the expiry, fix the test and drop the marker. Past it, collection fails in every job
   (`tests/fixtures/quarantine.py`), as it does for a marker without an issue or an expiry further than 14 days
   out: renewing a quarantine is a reviewed change with a new date, noted in the issue.

A quarantined test guards nothing while it is set aside; the expiry bounds how long.

### Single-owner guards

A concept implemented in two places drifts, so each shared one has an owner module, and
`tests/unit/test_single_owner_guards.py` (with `test_namespace_resolution.py`) fails on a copy of it: a
`SourceGuard` names the pattern a copy takes, the owner, and an allowlist of the other places that may hold it
(`tests/fixtures/source_guards.py`). The [Extension guide](./docs/guides/extend.md#15-extension-guide) lists the owners.

- **A failing guard names the copy and the owner to call.** Call the owner. Names a module imports are resolved, so
  an alias (`import json as j`, `from os import replace`) or a relative import (`from .degradation import ...`) is
  still a copy.
- **A place that holds the pattern but is not a copy** (a store's own codec, a dataset file read with `json.loads`)
  gets an allowlist entry: `"path::scope": (count, "reason")`, the scope being the enclosing function or class, or
  the name a module- or class-level assignment binds (`path::_TABLE`). The count is how many matches the place
  holds: one more fails as a copy, and fewer fails too, so the entry shrinks or goes when the place is cleaned up.
  The reason says what the place holds instead of the concept, and must stay true.
- **A new guard** names a finder that matches the owner's own form (a test fails when the owner holds no match, so a
  finder that cannot see the concept cannot guard it), every path it scans must exist, and its pattern is pinned by
  `test_each_pattern_catches_the_forms_copies_took` with each form a copy took.
- **The guards are tripwires for the forms they know, not coverage.** A finder matches the forms copies took and
  the forms its pins and planted files spell; a copy written another way passes it (most forms written outside
  the finders' vocabulary do). Review owns the rest: a reviewer who sees a second implementation of a guarded
  concept asks for the owner whether or not a guard fails. Do not widen a finder one idiom at a time to catch a
  form review found; fix the copy, and widen a finder only where one rule covers a whole family (the decoders of
  G2 and G10 are a denylist of decoding modules, not of the calls one takes).
- **Planted copies are tuning data.** Each file of `tests/fixtures/guard_copies` is one copy (or code near the
  concept that is none), headed by the guard, the module it stands in and what the guard must do: `copy`, `clean`,
  `missed: why` or `flagged: why`; the `tuned_` files were a held-out set until the finders were tuned on them. The
  finders were written against all of them, so they pin behaviour, not measure it: a measurement of what a guard
  misses needs forms written after it, kept out of the repository. There is one file for each part of a finder that
  no other file or pinned form exercises (a call it names, a condition, a folder it reads): add one only for a new
  part, not for another spelling of a copy the finder already sees.

### Code conventions

- Modern built-in types (`list`, `dict`, `X | None`), Pydantic models at boundaries, `pathlib` for paths.
- `%`-style logging arguments (`logger.info("did %s", x)`), not f-strings.
- LLM calls as LangChain LCEL chains; prompts live in `unified_kg_rag/domain/prompts/` and can be overridden with
  `custom_prompts`.
- Raise the specific exception types from `unified_kg_rag/shared/exceptions.py`.
- Catch the specific exceptions a call raises. A broad `except Exception` (ruff `BLE`) is for isolating one
  item's failure or degrading on purpose, and says why on the line: `except Exception as e:  # noqa: BLE001 - <reason>`.
  When it logs an unexpected error at ERROR and goes on, it logs the traceback too (`exc_info=True`).
- mypy runs with `disallow_any_generics` and `no_implicit_reexport`: give generics their type arguments
  (`Callable[..., Any]`, `dict[str, Any]`), and import a name from the module that defines it, or list it in that
  package's `__all__`.
- Keep the dependency rule: `domain/` must not import boto3, LangChain or a backend client, directly or transitively
  (`tests/unit/test_domain_purity.py` checks this).

### Extending the framework

New search strategies, storage or model backends, parsers, renderers, evaluators and config sections each have a
recipe in the [Extension guide (§15)](./docs/guides/extend.md#15-extension-guide). Most need a registration rather
than an edit to dispatch code.

### Documentation

[docs/index.md](./docs/index.md) is the documentation hub: it maps every page by reader and by type. Add a new page
to its page map, and link it from the pages around it.

**Where a page goes.** The documentation follows [Diátaxis](https://diataxis.fr/), one folder per type:

| Folder or page | Type | What goes there |
|---|---|---|
| `docs/getting-started/` | Tutorial | Step-by-step first runs (locally, on AWS) that end with a working result |
| `docs/concepts/` | Explanation | How and why it works: the overview and "beyond the papers", retrieval, scopes and namespaces, and the measured evidence |
| `docs/guides/` | How-to | One page per task (configure, ingest, query, incremental indexing, evaluate, ...): the steps and the settings that matter, linking the reference for every option |
| `docs/reference/` | Reference | Complete lists to look up: CLI flags, configuration keys, models, filters, output files, exit codes, formats, telemetry |
| `docs/operations.md` | Runbook | Procedures an operator runs against a deployment, and what to do when a run, an alarm or a query fails. `iac/README.md`, code and error messages link its section headings: keep them |
| `docs/troubleshooting.md` | Reference | Frequent questions and every error message with its meaning and action |
| `docs/design.md`, `docs/design/` | Explanation, for contributors | Architecture, algorithms and design decisions. `docs/design.md` is the index: every section heading with a summary and a link to the `docs/design/` page that holds it (§15 is `docs/guides/extend.md`). A new section adds its heading to both; code cites the section numbers (`design §6.1.1`), so never renumber or rename a section |
| [`iac/README.md`](./iac/README.md) | How-to | The CDK stacks, their options and the after-deploy commands |

- **Current behaviour only.** A page describes what the code does. Do not write "previously", "now", "no longer" or
  "(old behaviour)", and do not cite pull request numbers (`scripts/check_docs.py` fails a `#123` outside the
  CHANGELOG; name the change by feature and date). Release history and upgrade notes go in
  [CHANGELOG.md](./CHANGELOG.md) (*Upgrading* for what a user must do), which the runbook's
  [Upgrading the library](./docs/operations.md#upgrading-the-library) links.
- **Measured evidence** has three places. [Defaults and evidence](./docs/concepts/defaults-and-evidence.md) says of
  each default what it is, why, the one or two numbers that decide it, and its limits: no dates, no history. [Evidence
  runs](./docs/concepts/evidence-runs.md) holds the measurements behind the current defaults: the method, every number,
  dated prices; a newer run of the same default replaces the older one. What was measured and decided against, or tried
  and taken back, is a [decision record](./docs/decisions/README.md) with its numbers. Other pages state the rule and
  link the evidence. A constant that shapes results and is no setting is in [Fixed
  values](./docs/reference/fixed-values.md).
- **Extension recipes** (new strategies, backends, evaluators, renderers, parsers, config sections) live in
  the [Extension guide (§15)](./docs/guides/extend.md#15-extension-guide). Update the recipe there when the way to
  extend changes.
- **Diagrams.** A change that adds, removes or renames a stage, a strategy or a methodology, or changes how a
  strategy fuses its results, updates the diagrams that show it in the same pull request: the
  `assets/*.drawio.png` files embed their draw.io source, so open the PNG in draw.io, edit it and export it again
  as PNG with "Include a copy of my diagram" checked. `scripts/check_docs.py` fails a PNG without that copy or with a
  broken chunk: the draw.io command-line export (`drawio -x -e`) writes its zTXt chunk with a wrong CRC and no `IEND`,
  so rewrite the chunk CRCs and append `IEND` after such an export.

**Korean pages.** User-facing documentation is in English. The Tier-1 pages, the ones most Korean readers use, have a
Korean twin `<page>.ko.md` next to the English page. The one list of them is `TRANSLATED_PAGES` in
[`scripts/check_docs.py`](./scripts/check_docs.py): `README.md`, `docs/index.md`, the two `getting-started/` pages,
`concepts/overview.md`, `concepts/retrieval.md` and `concepts/scopes-and-namespaces.md`, and `guides/configure.md`,
`ingest.md`, `multilingual.md`, `query.md`, `structured-queries.md`, `incremental.md`, `domain-adaptation.md`,
`evaluate.md`, `mcp.md` and `console.md`. Every other page is English-only, and a Korean page that links one adds "(영문)"
after the link.

1. **Same pull request.** A change to a Tier-1 English page updates its `.ko.md` twin in the same pull request.
2. **Lag note.** If you cannot write the Korean text, say so in the pull request description and add this note at
   the top of the `.ko.md` page: `> 이 번역은 영문판보다 늦을 수 있습니다. 최신 내용은 영문판을 확인하세요.` A
   maintainer then updates the translation and removes the note.
3. **Structure check.** Each Tier-1 pair keeps the same number of headings per level, fenced code blocks and table
   rows, and the same set of link targets (a link to a Tier-1 page maps to its `.ko.md` twin). A mismatch fails CI
   unless the Korean page carries the lag note; that page is reported as lagging instead.
4. **New Korean pages.** A `.ko.md` file that `TRANSLATED_PAGES` does not list fails the check. Add a page to the list
   only with a full translation of the same structure.
5. **Korean style.** Korean headings keep their Korean heading ids, and links between Korean pages use them. Use
   Korean terms with the English term in parentheses at first use, following the glossary in
   [docs/index.ko.md](./docs/index.ko.md#용어집).

**The docs checker.** Run `uv run python scripts/check_docs.py` after editing a document. It checks every relative link,
`#fragment` (heading id), image, `<a href>` and reference-style link definition in the tracked Markdown files (each
target must exist and be tracked by Git), every inline code span that names a repository path, the `docs/*.md` paths
and this repository's `blob/main/docs/...#fragment` URLs cited in `unified_kg_rag/`, `scripts/`, `iac/`, `tests/`,
`.github/`, `docker/`, `config-template.yaml` and `pyproject.toml`, and the Korean rules above (the same inline code
spans and every English number in the Korean page; a Korean page links the Korean twin of a translated page and
marks a link to an English-only page "(영문)" in the same clause). It exits 1 and lists each failure.
`tests/unit/test_docs_links.py` and `tests/unit/test_docs_translations.py` run the same checks in CI as part of the
default test suite, and `tests/unit/test_docs_facts.py` checks the counts and lists the docs state (stages,
strategies, the `auto` routable list, methodologies) against the code: a sentence that states one carries an
explicit `<a id>` the test reads. Keep a heading's
text when other pages link its fragment, or update every link to it in the same pull request.

**Generated docs.** Four reference pages are generated from the code. Edit the source, regenerate, and commit both (a
unit test fails when a page is stale):

- [docs/reference/configuration.md](./docs/reference/configuration.md): every configuration key has a user-facing
  `Field(description=...)`, and every numeric default an evidence tag (`json_schema_extra=evidence(...)`,
  `unified_kg_rag/domain/models/evidence.py`: measured, upstream, deviation, operational or unmeasured;
  `tests/unit/test_config_evidence.py` fails an untagged one). A new numeric module constant needs an entry, with its
  reason, in `tests/fixtures/numeric_constants.py` (`tests/unit/test_numeric_constants.py`); a number that tunes what
  is retrieved or answered belongs in the configuration instead. After changing a config field, run
  `uv run python scripts/gen_config_reference.py`. Add a key to `config-template.yaml`, the short starting file, only
  when most deployments set it.
- [docs/reference/cli.md](./docs/reference/cli.md): every CLI flag has a user-facing `help=`. After adding or
  changing a flag, run `uv run python scripts/gen_cli_reference.py`.
- [docs/reference/python-api.md](./docs/reference/python-api.md): every export of `unified_kg_rag/__init__.py`, in the
  groups its `_EXPORTS` comments head, with the first sentence of its docstring. After adding, removing or
  documenting an export, run `uv run python scripts/gen_api_reference.py`.

### Deprecating a public name

A public name is one a user writes: a name of the root package (`from unified_kg_rag import ...`), a field or keyword
of one, a CLI flag, a configuration key or its `UKR__` variable. Renaming or replacing one keeps the old name working
as a deprecated alias for at least one minor release. A nested configuration section's field is public through its
key and `UKR__` variable, which keep working so; its Python attribute and a method of a
port or base class a custom backend implements (`VectorIndexer.scan_text_units`) may go with no alias, as a
*Breaking change* with an *Upgrading* step:

- **What is deprecated.** An alias that maps to its replacement in one place, written with the deprecation that needs
  it; an old and a new name given different values are refused. Behaviour that goes with no replacement is a
  *Breaking change*, not a deprecation.
- **How users are warned.** Each use warns, naming the replacement: a `DeprecationWarning` at the caller's line for
  Python (`shared.utils.deprecation.warn_deprecated`), a WARNING when the configuration loads for a key or variable,
  a stderr line for a CLI flag. The release's `CHANGELOG.md` lists each alias under *Deprecated*, with the release
  that removes it, and *Upgrading* says what to change.
- **When it is removed.** In the next minor release after the one that deprecates it (deprecated in 0.5,
  removed in 0.6.0), listed under that release's *Breaking changes*. `REMOVED_IN` in `shared/utils/deprecation.py`
  names that release (the *Deprecated* introduction in `changelog.d/template.md.j2` too), and
  `tests/unit/test_deprecation_policy.py` fails once `__version__` reaches it: remove the aliases then, or move the
  release and say why in the changelog.
- **What a removed name says.** It is refused, never ignored. For one minor release, the one that removes it, the
  message names the replacement: a configuration key (and its `UKR__` variable) in `RENAMED_KEYS`, a CLI flag through
  `add_removed_flag`, a query's field in `REMOVED_INPUT_FIELDS`. The next minor release drops those entries with the
  aliases it removes, and the name is then refused like any other unknown one. A setting that goes with no key to
  take its value has no entry: it is an unknown key at once, and *Breaking changes* says why it went.

### Releasing

The version lives in one place, `__version__` in `unified_kg_rag/__init__.py`; `pyproject.toml` reads it from there
(`[tool.hatch.version]`). Between releases `main` carries the next version with a `.devN` suffix (for example
`0.4.0.dev0`), so a build from `main` is never mistaken for a release. Maintainers release as follows:

1. On a `chore/release-X.Y.Z` branch, set `__version__ = "X.Y.Z"` (a pre-release such as `X.Y.Zrc1` works the same
   way).
2. Build the changelog: `uv run towncrier build --version X.Y.Z --date YYYY-MM-DD --yes` writes the fragments as
   `## [X.Y.Z] - YYYY-MM-DD` under the empty `## [Unreleased]` and deletes them. Add the *Highlights* (and the
   section's introduction) above its first subsection by hand, set the template's `From X.Y.Z.` line
   (`changelog.d/template.md.j2`) to this version alone, and update the link references at the bottom: `[Unreleased]`
   compares `vX.Y.Z...HEAD`, and `[X.Y.Z]` compares the previous tag with `vX.Y.Z` (the first tagged release links to
   `releases/tag/vX.Y.Z` instead). No other test needs editing: the changelog tests
   (`tests/unit/test_changelog_lint.py`, `tests/unit/test_changelog_section.py`) read `[Unreleased]` while fragments
   are left and the newest version's section once none is, so they check the section the tag publishes.
3. Optionally, run the `release` workflow by hand (Actions, Run workflow) on the branch: it is a dry run that builds and
   checks the artifacts and publishes nothing. On the release branch its notes are the `[X.Y.Z]` section; on a
   development version they fall back to `[Unreleased]` (the fragments, `scripts/compile_changelog.py`), a placeholder
   line when there is none (right after a release).
4. Land the pull request, then tag the merge commit on `main` and push the tag:

   ```bash
   git tag -a vX.Y.Z -m "vX.Y.Z" <merge-commit>
   git push origin vX.Y.Z
   ```

   The tag push runs [.github/workflows/release.yml](./.github/workflows/release.yml). It fails unless the tagged commit
   is on `main`, the tag is `v` plus `__version__`, no changelog fragment is left and the changelog has a non-empty
   section for that version; it builds
   the console's web client into the package (`.github/scripts/stage_console_web.py`) and the sdist and wheel, builds
   them a second time and fails unless both builds are byte-identical, runs `twine check --strict`, checks the package
   description (below) and that both carry LICENSE, NOTICE and the console client with its licences, installs the
   wheel in a clean environment (and checks its `run-console` serves the client), writes a CycloneDX SBOM of the
   locked dependencies
   with each package's licence (read from an environment synced with every extra, `.github/scripts/sbom_licenses.py`;
   an SPDX id or expression where it is one) and the npm packages the console client bundles (the runtime packages of
   `console/web/package-lock.json`, fonts included, with their `pkg:npm` purls, declared licences and integrity
   hashes, linked from the root component as npm resolves them),
   runs the parity tests against the original libraries on the tagged commit (`fidelity.yml`), attests the build
   provenance of the distributions and the SBOM (Sigstore), and creates the GitHub release with both files, their checksums, the SBOM and the changelog
   section's notes (`scripts/changelog_section.py`): the section's introduction, *Highlights*, *Breaking changes*,
   *Upgrading*, *Deprecated* and *Security*, then a link to the version's heading in the tagged `CHANGELOG.md` for
   *Added*, *Changed* and *Fixed*. A release body resolves no relative link, so `--link-base` points the section's repo-relative links at
   the tagged tree. A version with an `a`, `b`, `rc` or `.dev` segment is marked as a pre-release.
5. In a follow-up pull request, set `__version__` to the next development version (`X.Y.(Z+1).dev0` or
   `X.(Y+1).0.dev0`), and move the changelog lint's comparison base to the release: in
   `tests/unit/test_changelog_lint.py` set `RELEASE` to `X.Y.Z` and `RELEASE_COMMIT` to the tagged commit, write that
   commit's config keys (`config_keys_at`, one per line, sorted; they include the deprecated and removed keys that
   commit still loads, so the *Removed* entry of a deprecated key passes) to a new file in `tests/fixtures/` that
   `RELEASE_KEYS` names, and empty `NEW_KEYS_IN_CHANGES`: the next *Changed* and *Fixed* entries compare with `X.Y.Z`.

A release run that fails before the `github-release` job publishes the release creates no release; one that fails in
`publish-pypi`, which runs after that job, leaves the GitHub release published without the PyPI upload. Either way,
fix the cause on `main` and release a new version rather than moving a pushed tag.

Publishing to PyPI is on: the PyPI pending publisher, the `pypi` environment and the repository variable
`PYPI_PUBLISH` are set (the one-time setup below), so a version tag's push uploads that release to PyPI as
`unified-kg-rag-on-aws`. The `publish-pypi` job of `release.yml` runs after the GitHub release, on a tag push only,
and only when the repository variable `PYPI_PUBLISH` is `true`. It runs in the `pypi` GitHub
environment with `permissions: id-token: write` only, downloads the build job's artifacts, verifies their checksums
and uploads the sdist and wheel with the SHA-pinned `pypa/gh-action-pypi-publish` action through PyPI trusted
publishing (OpenID Connect), so no API token is stored in the repository. A PyPI upload cannot be replaced or
re-used under the same version, so a failed upload is fixed by releasing a new version.

The package description, the text of the PyPI project page, is `README.md` with its relative links and images made
absolute at build time (the `hatch-fancy-pypi-readme` build hook in `pyproject.toml`), because PyPI resolves no
relative URL: links point at `https://github.com/awslabs/unified-kg-rag-on-aws/blob/v<version>/` and images at
`https://raw.githubusercontent.com/awslabs/unified-kg-rag-on-aws/v<version>/`, the tree of the release tag (the
hook's `$HFPR_VERSION` is the package version). A published description cannot be edited, so it names the files as
released: a file moved or changed on `main` later leaves the page of an earlier version as it was. `README.md` keeps
its relative links for GitHub. The build job renders the built description as PyPI does
(`scripts/check_long_description.py`) and fails on a relative target, one outside the tag's tree (`blob/main/`) or
one that names no tracked file, and `tests/unit/test_long_description.py` checks `README.md` the same way on every
pull request; a new kind of link in `README.md` (a title, an `<a href>`) needs a substitution there. The check reads
the tag's tree as the tracked files of the commit it builds, and makes no request: a development version
(`0.4.0.dev0`, a dry run) links a tag that does not exist yet. The `project.urls` (Documentation, Changelog) are
static and follow `main`.

The one-time setup, kept for a re-setup (a new owner account, a renamed workflow or environment):

1. On PyPI, signed in to the account that will own the project (with two-factor authentication on), open "Your
   projects" > "Publishing" and add a pending publisher (GitHub): PyPI project name `unified-kg-rag-on-aws`, owner
   `awslabs`, repository `unified-kg-rag-on-aws`, workflow `release.yml`, environment `pypi`. No upload is needed:
   the first upload from this workflow creates the project, and the pending publisher becomes its trusted publisher.
   A pending publisher does not reserve the name: if someone else registers it first, the pending publisher is
   invalidated, so publish soon after adding it.
2. In the repository's settings, create the `pypi` environment. Restrict its deployment branches and tags to the tag
   pattern `v*`, and add required reviewers when a second maintainer is available, so every upload waits for an
   approval.
3. In the repository's settings, add the variable `PYPI_PUBLISH` with the value `true` (Settings > Secrets and
   variables > Actions > Variables). Deleting it, or any other value, turns publishing off again.

The next tag push then uploads the release to PyPI. After the first upload, which creates the project:

1. In the PyPI project's "Collaborators", add `osa-amazon` as an Owner.
2. Notify the open source program office (OSPO) that the project is published.
3. Once a second maintainer is available, add required reviewers to the `pypi` environment, so every upload waits for
   an approval.

## Finding contributions to work on

Looking at the existing issues is a great way to find something to contribute on. As our projects, by default, use the
default GitHub issue labels (enhancement/bug/duplicate/help wanted/invalid/question/wontfix), looking at any
'help wanted' issues is a great place to start.


## Code of Conduct

This project has adopted the [Amazon Open Source Code of Conduct](https://aws.github.io/code-of-conduct).
For more information see the [Code of Conduct FAQ](https://aws.github.io/code-of-conduct-faq) or contact
opensource-codeofconduct@amazon.com with any additional questions or comments.


## Security issue notifications

If you discover a potential security issue in this project we ask that you notify AWS/Amazon Security via our
[vulnerability reporting page](http://aws.amazon.com/security/vulnerability-reporting/). Please do **not** create a
public GitHub issue. See [SECURITY.md](./SECURITY.md) for the logging policy and tracked dependency advisories.


## Licensing

See the [LICENSE](LICENSE) file for our project's licensing. We will ask you to confirm the licensing of your
contribution.
