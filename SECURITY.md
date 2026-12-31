# Security Policy

## Reporting a Vulnerability

If you discover a potential security issue in this project, we ask that you notify
AWS/Amazon Security via our
[vulnerability reporting page](https://aws.amazon.com/security/vulnerability-reporting/)
or directly via email to aws-security@amazon.com.

**Please do _not_ create a public GitHub issue** for security vulnerabilities.

## Logging policy

Log records at `INFO` and above carry no user query, corpus text (entity
names included) or model output, only their lengths, counts, ids and a short
stable hash, and an error whose text may come from a model provider or a
library is logged by what it is (type, error code, a digest of its message,
where it happened), never by what it says. `DEBUG` logs contain that text and
every error's full message, and must be handled with the same controls as
the data. What each level holds, which messages keep their text and how to
set the levels:
[What the logs contain](docs/guides/configure.md#what-the-logs-contain).

The rule is applied where an error's text enters: an error kept to be
logged or shown later (a store write's recorded errors, a worker's outcome,
a saved evaluation result) is recorded by its name and digest (a store's
rejection of one item by its error types, status and the item's id), a store
error the package wraps shows the package's own context (the operation, the
URI) and its cause's name, and a static check over the package fails the
build on an error's text passed to an `INFO`+ record or kept for one. Some
text remains outside it, by design or out of the package's reach:

- File paths (corpus files, exports, caches, the config) appear at `INFO` and
  above and in error messages. Name corpus files accordingly.
- A third-party library that writes to stderr itself, formats text into its
  message template, or logs through a handler of its own is not filtered.
  Set its level in `logging.library_levels`.
- Result output holds corpus and model text (below).
- Each query's audit record (the `unified_kg_rag.audit` logger) holds its
  `user_id` as given and the full SHA-256 of its question and answer, which
  checks a stored answer but does not hide a short or common question from
  anyone who hashes guesses
  ([fields](docs/reference/telemetry.md#audit-record)).

Result output (`run-ingestion`'s panels, `run-rag`'s answer and sources, the
saved evaluation results) is not a log record and holds corpus and model
text by design
([What the logs contain](docs/guides/configure.md#what-the-logs-contain)).
`run-rag`'s settings panel on stderr shows the question and the `--filters`
it was given; with `--output-format json` it shows each by its length and
digest instead, as the log does (the JSON document on stdout holds them).
On AWS the CDK tasks send stdout and stderr to the same CloudWatch log group
as the structured records, so that log group holds corpus and model text:
control access to it as to the corpus.

## Prompt inputs

The model prompts treat what a corpus or a store supplies as data: corpus
text, retrieved context, community reports, claims, entity and relationship
data, earlier answers under judgement and the feedback on a refused graph
query each sit inside a tag pair (`<input_text>`, `<context>`, ...), and any
opening or closing form of those tags inside the value, lookalikes included,
is escaped first (`unified_kg_rag/domain/prompts/delimiters.py`), so the
text cannot end its block. A model can still follow an instruction written
in that text; the fence makes it read as material, not as the prompt.

These inputs are trusted as instructions and are not fenced:

- the question (and a dataset's questions in evaluation): a maintainer
  decision, since the question is the instruction the answer follows;
- the extraction schema's type descriptions and labels, including those an
  ontology file supplies (`rdfs:comment`, `skos:definition`): they become
  part of the extraction instructions (closing tags in them are still
  escaped). Review a third-party ontology or schema as you would a prompt
  ([Ontology](docs/guides/ontology.md));
- `custom_prompts`, which replace the prompt text itself;
- settings rendered into a prompt (languages, counts, the strategy list).

## Dependency advisories

Use the committed lockfile for reproducible installations. The optional
`unstructured` extra requires a patched parser (`>=0.27.37`; 0.24.1 fixed
URL-partitioning SSRF and unescaped markup). Do not install an older parser.

The `eval` extra requires Ragas 0.4.4 or later (`>=0.4.4`), which fixes the
Ragas multimodal SSRF
([GHSA-95ww-475f-pr4f](https://github.com/advisories/GHSA-95ww-475f-pr4f)).

The `cross-encoder` extra requires sentence-transformers 5.6.0, transformers
5.25.0 and PyTorch 2.13.0 or later. Each floor is the first release that
fixes all of that package's advisories with a patched release in the GitHub
Advisory Database (read on 2026-12-28). These advisories include code
execution while a model loads, even with `trust_remote_code=False`
([GHSA-jhr6-gm9c-rqjv](https://github.com/advisories/GHSA-jhr6-gm9c-rqjv),
[GHSA-fgcw-684q-jj6r](https://github.com/advisories/GHSA-fgcw-684q-jj6r)),
or from an untrusted checkpoint file
([GHSA-63cw-57p8-fm3p](https://github.com/advisories/GHSA-63cw-57p8-fm3p)).
The transformers floor is the release that fixes
[GHSA-p9cj-vqc4-6qf6](https://github.com/advisories/GHSA-p9cj-vqc4-6qf6),
an advisory about the `transformers serve` command, which the package does
not run. Four more GitHub-reviewed advisories against these packages list no
patched release. The affected releases that they name go up to transformers
5.8.1 and PyTorch 2.6.0. Both are below these floors, so the list that
follows does not track these four advisories. The package does not import
transformers or PyTorch. The extra declares them so that a pip install of
the extra upgrades older releases that are already installed. PyPI's newest
PyTorch for an Intel Mac (macOS x86_64) is 2.2.2, and transformers 5.25.0
already turns it off. So on an Intel Mac the extra installs nothing, and
these floors do not apply there. PyPI's wheels of PyTorch 2.13.0 and later
need macOS 14 or later on an Apple Silicon Mac, and glibc 2.28 or later on
Linux, so the extra needs them too.

The following upstream advisories currently have no patched release identified
in the GitHub Advisory Database and remain open for tracking. The dependency
audit accepts each until the date in
[`.github/pip-audit-accepted.txt`](.github/pip-audit-accepted.txt):

- [DiskCache pickle deserialization
  (GHSA-w8v5-vhqr-4h9v)](https://github.com/advisories/GHSA-w8v5-vhqr-4h9v),
  `PYSEC-2026-2447`: Ragas brings DiskCache in transitively. The advisory names
  5.6.3 and earlier, but 5.6.4 is the same code under a new version. The
  built-in evaluator does not configure Ragas's disk-cache backend. If custom
  code enables it, keep its directory writable only by the trusted application
  identity and never load cache files from untrusted sources.
- [Pillow crash in `ImageMath` integer division and modulo (GHSA-rr9w-vmjp-9cg9)](https://github.com/advisories/GHSA-rr9w-vmjp-9cg9),
  `CVE-2026-137940`: the `eval` extra installs Pillow for Ragas. Neither the package nor
  Ragas 0.4.4 uses `ImageMath`. If custom code uses it, apply it only to
  images from trusted sources.

The `unstructured` extra requires 0.27.37 or later, the first release that
allows filelock 4: with it, `uv sync` and `pip install` alike resolve a
filelock that fixes the advisories present in 3.29.4, including
[GHSA-v4x8-3wr5-3wq8](https://github.com/advisories/GHSA-v4x8-3wr5-3wq8)
(`ReadWriteLock`) and [GHSA-69hj-f68j-2879](https://github.com/advisories/GHSA-69hj-f68j-2879)
(`UnixFileLock`, which `datasets` and `huggingface-hub` use; the lockfile holds
4.7.0).

These usage restrictions do not patch the upstream packages. Reassess them when
changing evaluation or caching behavior and update when fixes become available.
