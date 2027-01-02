# Incremental indexing

> 🇰🇷 한국어판: [incremental.ko.md](./incremental.ko.md)

Incremental (delta) indexing re-indexes only the documents that are **new or
changed** since the last run and merges them into the live graph, instead of
rebuilding everything; a deleted document takes along what only its text
units stated. Which documents a run compares, and may delete, follows from its
namespace and source scope
([Scopes and namespaces](../concepts/scopes-and-namespaces.md)). How it works
inside: [Design §5](../design/incremental.md#5-incremental-indexing). Resuming a run,
recovering an interrupted one and the write lease are in the
[Operator Runbook](../operations.md#incremental-runs).

## Enable it

```yaml
providers:
  doc_status:
    enabled: true          # kind: dynamodb (the default) or sqlite
aws:
  dynamodb:
    table_name: "unified-kg-rag-on-aws-doc-status-v2"
    create_table_if_missing: true
```

With this on (the container image sets it), each `run-ingestion` diffs the
corpus against the DynamoDB document-status registry by **content hash**. In
local mode the registry is a SQLite file instead
(`providers.doc_status.kind: sqlite`; see [Local mode](./local-mode.md)).

The registry is partitioned by index namespace (the `<namespace>#` prefix of
each document key), so a run reads only its own namespace's records. A table
of the earlier `doc_id`-only key schema is rejected at first use: switch to a
new table and run once with `indexing.reset: true`. A registry the run cannot
read stops it before anything is indexed
([Operator Runbook: Incremental runs](../operations.md#incremental-runs)),
and one that holds none of the namespace's documents while the stores hold
its items (the registry deleted or replaced, a DynamoDB table name changed)
stops it before its first model call (exit 2): indexed as new, the corpus
would keep what a document deleted since stated. Restore the registry, or
re-run with `indexing.reset: true`.

## Workflows

- **Add a document:** drop it into the source directory and re-run
  `run-ingestion`. Only the new file is parsed, extracted and indexed; its
  entities and relationships merge into the existing graph.
- **Modify a document:** edit it and re-run. Its old artifacts are removed and
  the new version is indexed. Only its changed chunks go to the model: the
  extraction store (`indexing.opensearch.extraction_records_index_prefix`)
  serves every chunk whose text and extraction settings it already holds a
  record for, in any document (`--force-rebuild` re-extracts them all).
- **Delete a document:** remove it and re-run. What only its chunks stated
  (entities, relationships, claims) is deleted; shared artifacts are kept
  without its chunks, and a community or report goes once none of its chunks
  is left. A report the community keeps for the chunks of other documents
  is written again from the members that remain (one model call each, none
  when its input is unchanged), as a summary of the RAPTOR tree is. One the
  run cannot write again (the model failed) may still state what the deleted
  document said: it is flagged `outdated` where it is read (a query's source
  metadata), its namespace lists a rebuild reason
  ([Rebuild due](#rebuild-due)), and the next run tries again. The model
  answers kept for those reports go with the text; what else may hold it,
  the checkpoints and backups among them, and until when:
  [Operator Runbook: Caches and prefixes](../operations.md#caches-and-prefixes).
  A corpus run
  cannot delete the last document: a source directory with no file left
  fails at `document_parsing` ("No supported source files found"), or, for a
  corpus of pre-parsed `Document` JSON, at `document_loading` ("received 0
  inputs"), so an unmounted volume never empties the index. Delete it with
  `DataIngestionPipeline.delete_documents([relative path],
  source_scope=<the directory's scope>)`
  ([Python library: Documents from memory](./python-library.md#documents-from-memory)),
  or retire its scope from a run over another directory
  (`--retire-source-scope`, [Moving a corpus](#moving-a-corpus)).
- **Change the extraction settings** (a tuned `custom_prompts` set,
  `entity_types`, an extraction, gleaning or chunking model, chunk sizes,
  translation, resolution): the next run re-extracts the unchanged documents
  extracted with other settings and logs a WARNING with their count and the
  settings that changed. Settings are compared field by field, so a setting a
  newer release adds is no change while it holds its default. A re-extracted
  chunk still takes its stored record when the settings that shape a record
  (models, extraction, gleaning and claim settings, the target language, the
  prompt templates) are unchanged, e.g. after a resolution or chunking change.
  Edits to the built-in prompt templates (code) are not seen: reset after
  editing one. A description summary setting (`description_summarization`,
  its `custom_prompts` or `models.roles.description_summary`) is not an
  extraction setting: changing it re-extracts nothing. The descriptions a
  run merges are summarized the new way, and `indexing.reset: true`
  summarizes every one again (a stored summary records the settings it was
  made with and is reused only under the same ones).
- **Change the embedding model or its dimension**
  (`models.embedding.model_id` / `dimension`): each OpenSearch index records
  the model and dimension it was built with, and an incremental run stops
  before its first model call (exit 2) when they differ from the run's (an
  index that records none is refused too). Re-run once with
  `indexing.reset: true`. `run-rag` and `run-eval` with another model or
  dimension fail with a `ConfigurationError` instead of answering from empty
  search results.
- **Change the corpus or translation languages** (`processing.translation`
  languages, `indexing.opensearch.language_analyzers`): live text fields keep
  their analyzers, so an incremental run stops before its first model call
  (exit 2); re-run once with `indexing.reset: true`. Dropping a language does
  not stop it.
- **Index a namespace with the registry off** (`providers.doc_status.enabled:
  false`): a later incremental run on that namespace stops before its first model
  call. Re-run once with `indexing.reset: true` and the registry on, or keep
  it off for that namespace.

## Rebuild (`indexing.reset`)

Set `indexing.reset: true` for one run to index the whole corpus again
without taking the namespace offline. Quarantined documents are skipped and keep
their records. A failed reset is safe to re-run. One that fails before the
indexing stage changes nothing that a query reads. One that fails in the
indexing stage may already have rebuilt some indices, the graph or both, and
those no longer hold what the reset leaves out: the documents gone from the
corpus and the other source scopes whose removal you confirmed. **Set
`indexing.reset` back to `false` afterwards**, or every run rebuilds.

A reset rebuilds the namespace from this run's corpus alone: the documents it
does not hold are dropped, those of the run's own source scope and those of
every other [source scope](../concepts/scopes-and-namespaces.md#source-scope)
indexed into the namespace (another corpus folder, another host's corpus).
Before it writes, a reset that would drop another scope's documents (or
seed graph documents) asks, naming each scope and its document count;
`--confirm-reset`, `UKR_CONFIRM_RESET=1` or `--yes` answers yes, and a run
that cannot ask (stdin not a terminal, a deployed task) stops with exit 1
naming the flag. The run then counts them in its result's `delta.deleted`
and logs a WARNING naming the other scopes and how many documents each lost.
Run those corpora again afterwards to index them again, or give each corpus
its own namespace so a reset rebuilds one alone.

During a reset, vector queries read the previous indices until each new one
swaps in, and graph queries see previous and rebuilt items mixed until the
final drop. A reset whose graph writes partly failed (even within
`indexing.max_failure_rate`) fails too (`graph_sweep` in the indexing
results), and the next run removes what the previous graph still holds. One
stopped or killed before it swapped an index in leaves that index
(`<alias>-<timestamp>`, no alias) until the next reset deletes it (an
incremental run does not): delete it by hand, or re-run the reset. A reset
pipeline id run again resumes from its cached stages. When another pipeline
id has since deleted extraction records its text units name (an incremental
run with other settings deletes the records of the units it re-extracts), it
resumes from the stage that stores them (WARNING `Extraction records this
pipeline stored are gone ...`) and extracts those units again: the LLM
response cache answers them, and with `cache.llm_responses.enabled: false`
the rerun costs what the reset did.

A reset reuses the stored chunk boundaries, translations, extraction records
and vectors of unchanged text, and the stored description summaries and community report
answers whose input is unchanged. A rebuild with the same models and settings
therefore asks the model only for what the corpus changed, plus the reports
of the communities it clusters differently from the incremental runs before
it (an incremental run clusters only its delta). After a summarization or
report setting change it asks again for every summary or report, and after an
embedding model or dimension change it embeds every text again. Add
`--force-rebuild` to ask and embed everything again.

A reset re-clusters the whole graph, which replaces the communities the
incremental runs appended, and gives the stored communities and reports the
current ids of their entities ([Cross-run merge](#cross-run-merge)).

A run that adds a methodology the namespace does not hold (`graphrag` to a
`[lightrag]` namespace: communities and reports; `lightrag` where the
relationship vector index was off), or turns claim extraction on for a
namespace without claims, is a reset by itself, for that run only:
a delta would build them for its own documents only. It logs a WARNING and
reuses what a reset reuses, so its new model calls are the added
methodology's. When the namespace also holds another source scope's
documents, which the rebuild would delete, the run is refused before any
model call instead ([Methodology profiles](./ingest.md#methodology-profiles)).
An incremental run with claim extraction off keeps the claim records of the
units it extracts again, as a reset does, so turning claims back on asks
the model for none of them.

## Rebuild signals

An incremental run clusters only its delta and appends its communities, and
stored communities and reports keep an entity's old id after it took its
current name's id. A merged entity or relationship keeps its stored
description (a summary stays as it was) and appends the delta's new lines,
and its text unit ids are a full build's, possibly in another order. On
OpenSearch, lexical scores count deleted documents until their segments
merge, so after a run that removed or rewrote documents, ranks can differ
from a clean build's. For an exact comparison, set
`index.merge.policy.expunge_deletes_allowed: 0` on the indexes and wait
about a minute after the run's last write: OpenSearch keeps deleted
documents for about 30-40 s after it (the shard's soft-delete retention
lease), and a merge before then keeps them. Then call
`_forcemerge?only_expunge_deletes=true` and `_refresh`, and check that
`_cat/indices?h=index,docs.deleted` shows `0` for each index. Two
signals tell you when a rebuild is due. Neither resets anything on its own.

### Community drift (per run)

The indexing stage reports `community_drift` metrics: `delta_communities`,
`clustered_entities`, `overlapping_entities`, `stale_communities`,
`added_roots` (communities of the first Leiden pass, depth 0: each adds at least one report to every global-search cut) and
`overlap_share`. When at least `indexing.community_drift_threshold`
(default `0.5`) of the entities the run clustered also belong to an earlier
level-0 community, the run logs a WARNING and reports
`community_rebuild_recommended: 1` (the counts are an upper bound). A run that
removes text units also reports `outdated_reports`, stored reports that
cite a removed unit and that it could not write again, so may state what was
removed: any such report recommends a rebuild too. The build record keeps
their ids (`outdated_reports`) until a run writes them again or deletes them. `unclustered_entities` counts stored entities
without a community that a small delta component the run clustered links to:
a full build clusters them, a delta run clusters only its delta.

### Community growth (across runs)

Each namespace's build record (the `build` entry of its vector indices' `_meta`,
which `run-eval` manifests copy) keeps community counters: `clustered_at` and
`communities_at_clustering` from the last full build, then `communities_now`
(the communities the graph store holds, recounted at each incremental commit)
and `runs_since` (incremental commits since). A commit
is counted once: a resumed run that writes the record again does not count it
twice, nor does a run under a new pipeline id that commits what a killed run
left uncommitted. After a commit that reaches
`indexing.community_compaction.max_runs_since_clustering` (default `20`) or
`max_community_growth` (default `1.5` times the clustered communities), the
run logs a WARNING:

```
Index namespace 'default' is due for a rebuild: its communities are due for
re-clustering: 24 incremental runs since the last full clustering
(max_runs_since_clustering: 20); 163 communities against the 10 it clustered,
16.3x (max_community_growth: 1.5). ...
```

The `community_growth_ratio` and `runs_since_clustering` metrics carry the same
numbers (`0` for a run that recorded no counters). `null` turns a threshold
off; `on_drift_recommendation: true` also gives this recommendation when the
run's `community_rebuild_recommended` is 1. Being a recount, `communities_now`
stays right after a run that was killed and then resumed or re-run under a new
pipeline id. A namespace whose build record holds no counters gets none, and no
recommendation, until its next full build.

### When to reset

Either signal means global search now maps the appended communities' reports
next to the original ones, and their reports miss what later runs added (or,
for `outdated_reports`, may still state what was removed). Run once with
`indexing.reset: true` ([Rebuild](#rebuild-indexingreset)): it asks the model
mostly for the communities it clusters differently
([measured](../concepts/defaults-and-evidence.md#reset-cost-after-incremental-runs)),
and the counters start again at that build. A reset is needed too after the
setting changes in [Workflows](#workflows) that stop an incremental run. The
CDK dashboard plots `community_rebuild_recommended`, `community_growth_ratio`
and `runs_since_clustering`; no alarm watches them
([Operator Runbook: Alarms](../operations.md#alarms)).

### Rebuild due

`run-describe`, the console's Ingest page and the MCP `kg_describe_schema`
tool list why a namespace is due for a rebuild (`rebuild`), from its build
record against the config they load: what the next incremental run cannot
apply (`remedy: reset`, a run with `indexing.reset: true`) or applies at a
cost (`remedy: next_run`).

| `kind` | When | `remedy` |
|---|---|---|
| `communities` | The community counters crossed an `indexing.community_compaction` threshold (the WARNING above); or the last full build clustered the communities under other `graph.community_detection` settings (resolution, cluster sizes, hierarchy, report packing) than the config's, which incremental runs apply to their delta alone | `reset` |
| `outdated_reports` | The build record lists reports kept after the text they were written from was removed, which a run could not write again (`outdated_reports`, whatever `on_drift_recommendation`) | `next_run`: a model call per report; `reset` for those the stores cannot tell how to write again (a custom graph backend that cannot read community vertices: `reset_only_reports`) |
| `community_depths` | The stores hold community reports written before 0.4.0 stored `min_cut_depth` (read off the reports, not the build record): 0.3.0 counted their depths from the coarsest root, so global search's `community_depth` cut reads them one or more levels too coarse beside those incremental runs write, and a cut over `max_reports_per_level` steps no lower than depth 0 | `reset`: it writes every report at its depth |
| `answer_settings` | The community reports or description summaries the last full build wrote were made under other settings (their model, prompt, language, summarization switched on) than the config's: incremental runs write their delta's alone | `reset`: a model call per report or summary |
| `extraction_settings` | The extraction settings changed since the last run (the changed paths in `settings`); or a built-in prompt the last full build extracted with changed since, in an upgrade (the prompt classes in `settings`), which no incremental run applies to the unchanged documents | `next_run`: it extracts every document again; `reset` for a built-in prompt: a model call per text unit |
| `methodologies` | The config builds a corpus-wide artifact the namespace lacks | `next_run`: it rebuilds the namespace from the stored extractions |

A run logs one WARNING per reason of the records it wrote
(`Index namespace 'default' is due for a rebuild: ...`), the community
counters' above among them, and its `--output-format json` result lists them
by namespace (`rebuild_due`): the console's job card offers the rebuild on
that, not on a warning's text. A build record written by an earlier version names no
report or summary settings, so it gets no `answer_settings` reason until its
next full build.

## Deletion scope

A run only diffs, and treats as deleted, the documents of its own scope: its
namespace and its corpus source
([Scopes and namespaces: Source scope](../concepts/scopes-and-namespaces.md#source-scope)).
From Python, `DataIngestionPipeline.insert_documents` and `delete_documents`
run documents given from memory as named changes instead: what a call
names is added, updated or deleted, and the scope's other documents are
kept ([Python library: Documents from memory](./python-library.md#documents-from-memory)).
With `processing.deduplicate` on, the copies a call's documents hold are
dropped as in a corpus run, and the loading stage's `deduplicated` metric
names them:

- A stored document updated to a copy of another is deleted, its earlier
  text with it, and the deletion counts toward
  [Mass deletions](#mass-deletions) (the ids a `delete_documents` call
  names do not).
- A new copy is never indexed and gets no record: `delete_documents` raises
  `DocumentNotFoundError` for it, as for any id the index does not hold.
  It stays out when the document it copies later changes or is deleted (a
  corpus run would index it then, its file being read again): insert it
  again to index it.
- A stored document a call does not send stays as it is, also when a failed
  entity or relationship write records it `FAILED` (see
  [Failed documents](#failed-documents)): a corpus run retries it, a call
  only when it inserts the document again.

### Keep the corpus in place

- **Keep a corpus at one source** (or a fixed `source_scope`). A moved corpus
  with the default scope leaves the old scope's content indexed
  ([Moving a corpus](#moving-a-corpus)).
- **Never let corpus files expire or disappear**: the next run removes their
  content. A file the run cannot read keeps it: one that fails to parse or
  load, and one skipped because no loader reads its type (an optional extra
  such as `docx` not installed or dropped from the image, a loader plugin not
  imported; `Skipping N file(s) ... of a type no loader reads ...`,
  `total_files_skipped`). Such a file is reported as `failed` and keeps its
  indexed content until a run reads it again. On the CDK stack, keep the
  corpus out of the expiring `pipeline-runs/` prefix
  ([Caches and prefixes](../operations.md#caches-and-prefixes)). When an
  earlier run stopped while it was updating the document, the index holds it
  in part, and a WARNING names it: only a run that reads the file completes it.
- **An unread pre-parsed `Document` JSON file keeps its document too**: the one
  keyed by the source path its JSON records (`file_path`) when that lies under
  the corpus root, else by the JSON file's own path. One that is not JSON, or
  records no `file_path`, may hold any document keyed by a recorded source
  path, so while it is unread the run deletes none of those (a WARNING names
  the file): fix or remove it, and the next run deletes the documents that are
  gone. A recorded path that ends in `.json` is the exception: it reads as a
  JSON file's own path, so the run deletes its document while the file that
  records it is not JSON, or is in a folder the run cannot list. If you
  pre-parse `.json` sources, keep the sources outside the corpus root: each
  document is then keyed by its own JSON file.
- **Several pre-parsed files that record one source path are one document**
  (one file per page, say). It is indexed again when any of them changes, is
  added or is removed. While one of them cannot be read, the others are not the
  whole document, so it stays as it is stored, whatever changed in the others
  (one not stored yet is indexed from the files that load).
- **A pre-parsed file that gives no text counts as unread**: its `page_content`
  is empty or missing (an OCR that found nothing, say), or it has an
  `error_info` (what wrote it failed to process the document). A WARNING names
  it, and `files_failed` counts it. Where another file gives text of the same
  source, a file without text is a blank page instead: it adds nothing, and
  the text it gave before goes. So an export that fails on a page should set
  `error_info`, or the page reads as a blank one.
- **What the run cannot read is not gone**: a file without read permission, a
  folder without read and execute permission, a network mount that went away,
  or a source file whose name is not valid UTF-8 (an archive of an older system
  unpacks such names; the name is a document's key, so the file is never
  indexed). The documents it gave stay as they are stored until a run reads it,
  whatever changed in it meanwhile, and the rest of the corpus is indexed as
  usual. A WARNING names each and why (`N file(s) or folder(s) of the source
  directory '...' could not be read`), and `files_failed` counts each once, a
  folder too. An unread pre-parsed file, or one in an unread folder, may record
  any source path, so, as with a file that is not JSON, the run deletes no
  document keyed by one. An unread source file beside pre-parsed ones is named
  too, but such a run does not read it: it counts as no failed file and keeps
  no document. A full build (the registry off, or `indexing.reset`)
  replaces the index with the files it reads, so it stops before it writes
  instead. Give the run's user the permission, fix the mount, rename the file,
  or take it out of the source directory.
- **A removal that was interrupted is finished, not kept.** When a run stops
  while it removes a document (its file left the corpus, or a reset left it
  out), a part of the document may be gone already. The next run removes the
  rest even when it cannot read every file, and a WARNING names the document.
  If its file is back but cannot be read, the document is indexed once a run
  reads it.
- **One namespace and config file per tenant or corpus version**
  ([Scopes and namespaces: Namespace](../concepts/scopes-and-namespaces.md#namespace)).

### Mass deletions

A run that would delete more than `indexing.max_deletion_share` (default
`0.5`) of the documents the registry holds for its scope stops at
`document_loading`, before it writes, and asks (`This run deletes N of the M
documents ...; continue?`): a partial S3 sync, an expired prefix and a volume
not mounted look the same as files removed on purpose. `run-ingestion` asks
on a terminal; `--confirm-deletions` (or `UKR_CONFIRM_DELETIONS=1`) answers
yes to this question only, `--yes` to every question, and a no, or no
terminal, stops the run (exit 1).

- Only scopes of at least 10 documents are checked.
- `N` and `M` count documents only. A retired scope's records
  (`--retire-source-scope`) do not count, nor do seed graph shards: they
  follow `processing.seed_graphs`, so removing or resharding a seed graph
  never asks, and a large seed graph's many shard records do not hide a
  partial sync.
- Copies `processing.deduplicate` drops are deleted too and count, but the
  question counts them apart from the files gone from the corpus: their files
  are present, or, from `insert_documents`, their text is in the batch (a higher `processing.deduplicate_similarity_threshold` keeps
  near-copies; identical copies are dropped at any threshold).
- A reset you ask for (`indexing.reset: true`) and a run with the registry
  off are not checked. The one-time rebuild the pipeline starts itself for a
  methodology or artifact the namespace lacks
  ([Ingest: Methodology profiles](./ingest.md#methodology-profiles)) is: it deletes what the corpus lacks, and you asked
  for no reset. Without the registry every run is a full build of what it reads, so keep the registry
  on for a corpus that may arrive partial (an empty corpus with seeds asks as
  in [Seed graphs: Lifecycle](./seed-graphs.md#lifecycle)).
- `1.0` or `null` turns the check off.

When the files are really gone, check the corpus first (sync, prefix, mount),
then confirm once; on a deployed task, re-run with `UKR_CONFIRM_DELETIONS=1`
as an environment override
([Operator Runbook: Run a one-off ingestion task](../operations.md#run-a-one-off-ingestion-task)
shows how). `total_documents_deleted` counts what an incremental run removed (a
reset's drops are in `delta.deleted`). From
Python, pass `DataIngestionPipeline(..., confirm_deletions=callable)`;
without it, or on a no, `run` raises `ConfirmationDeclinedError`.

### Moving a corpus

Moving a corpus with the default scope changes its scope, and no incremental
run deletes another scope's documents (a directory missing here may be another
host's corpus; a [reset](#rebuild-indexingreset) drops them all), so the old
content stays indexed. Either:

- set `document_parsing.source_scope` to a stable name before moving it; or
- run once from the new location with
  `--retire-source-scope <old source directory>` (or
  `indexing.retire_source_scopes`). That run treats every record of the old
  scope in its namespace as deleted and indexes the new location as new
  documents. Give the scope as the registry stores it: the absolute
  directory (trailing and repeated slashes ignored) or the former
  `source_scope`, `s3://` URIs included; a non-URI value is also tried as a
  path resolved like `--source-directory`. A bare value (`old`) is a name or a
  relative path: the reading that has records is retired, and when both do
  the run stops before any write (give `./old` or an absolute path). Naming
  the run's own scope fails before the registry is read, a bare value one of
  whose readings is the run's own included: when the own scope is its name,
  give the directory as `./<value>`; when it is the run's own directory, the
  name could be another corpus's `source_scope`, so retire that name from a
  working directory where the value is not the run's directory, with the
  same configuration (the same stores and registry, e.g. the same
  `--config-path`). A scope without records logs a WARNING.

A local run with the default scope and new documents logs a WARNING naming the
other local source directories with records in its namespace (a document only a
refused or failed run recorded counts as new); it deletes nothing. Separate
corpora (the console's folders) need nothing; a moved corpus needs one
`--retire-source-scope` run. Set `source_scope` per corpus to silence it.

## Failed documents

A document is recorded `FAILED` when one of its text units failed in
translation, extraction, gleaning or claim extraction, when a base-level
community covering it got no report, when an artifact stage crashed in a
`--continue-on-error` run, when writing one of its text units failed (counted
toward the limit below when the embedding model or the store refused the
unit for its content: a chunk too long for the model), or when
the extraction record of one of its text units could not be stored. A store
that rejects an entity, relationship, claim or report write fails no
document: the next run writes the item again without extracting anything.
Only when that note cannot be written does the write fail the documents
stating the item, also stored ones the run did not process; the WARNING
(`... cite N documents outside this run ...`) names those, and a corpus run
retries them while an `insert_documents` call retries one only when it
inserts it again.
The next run processes a `FAILED` document again, even if the file did not change, until
`indexing.max_document_failures` (default `3`) consecutive failures of the
same content; editing the file or raising the limit retries it after that.
Only an error of the document's own counts toward that limit (a response
that does not parse or was cut off, a request the model rejects for its
content); an outage, or a request refused for its model or a setting, counts
for none. Output that fails alike on several documents (a prompt, model or
output cap that leaves every response cut off or unparseable) counts against
each of them. A change of the extraction settings starts the count over and
retries an excluded document. If only its community reports counted a
failure in the last run that counted one, so does a change of
`graph.community_detection` or of the community report prompts or model.
Claims and gleaning are optional: when only claim extraction or
gleaning failed, for an error of the unit's own (gleaning output cut off at
the cap, say), the document is indexed without those claims or that
gleaning, counted for none, and the next run tries them once more. A unit
whose gleaning failed is indexed with its extraction and the claims drawn
from it (an earlier gleaning round's additions dropped); when the retry
fails again, it stays ungleaned until its text or the settings change.
Which errors
count, resuming a failed stage and write failures:
[Operator Runbook: Failed documents](../operations.md#failed-documents).

## Quarantined documents

A document whose processing kills the task (out of memory, a crashing parser)
would stop every later run the same way. After
`indexing.max_document_attempts` (default `3`) runs in a row died processing
its unchanged content, the last of them with the document alone, the next run
removes what the attempts wrote, records it `QUARANTINED`, logs a WARNING
naming the file and indexes the rest; it is skipped, by a reset too, until its
file changes or the limit is raised above its attempt count (new extraction
settings do not retry it).

- Only deaths count: a run that finishes, fails or is stopped (SIGTERM,
  Ctrl-C) clears its in-progress mark, and a reset counts no attempt. A run
  that lost its write lease counts as a death only when another run held the
  lease as it ended.
- When runs died processing several documents, the next runs halve the
  suspects until the culprit is alone, deferring the other new and changed
  documents meanwhile (`total_documents_deferred`): about `log2(n) + 1` runs
  for one culprit among `n`. Start each run with a new pipeline id until
  `total_documents_deferred` is 0.

Attempt bookkeeping, resumed runs and the limits of the scheme:
[Operator Runbook: Quarantined documents](../operations.md#quarantined-documents).

An incremental run's community report answers live only in its stage cache
(only a full build stores them in the extraction store, where a later reset
finds them): a run killed after community detection and started again under
a new pipeline id asks those reports again. Run the same pipeline id again to
reuse them.

## Concurrent runs

With the registry, a run holds its index namespace's write lease from its
first stage to its end; a second run on the same namespace stops with
`NamespaceLeaseError` before it reads the stores or writes anything. Wait for
the other run and start again. With the local SQLite registry, the next run
takes at once the lease of a run on the same host that was killed (`kill -9`)
instead of waiting for it to expire (with every store embedded, its first
write does not wait either). Without the registry nothing locks, so do not
run two ingestions on one namespace. The lease, its renewal and takeover
after a crash: [Operator Runbook: Concurrent runs](../operations.md#concurrent-runs).

## Document size limit

The DynamoDB registry stores a document's text-unit (chunk) ids in one item,
limited to 400 KB (roughly 10,000 ids, about half that for a document you
edit, whose in-progress record holds old and new ids). A document over it
fails the indexing stage, naming the file, before anything is written: split
it. The SQLite registry of local mode has no such limit.

## Cross-run merge

A delta run merges what it extracts into the stored entities, relationships
and claims it touches, so an entity shared with unchanged documents keeps
their descriptions and chunk lineage, and what a changed or deleted document
shared is derived again from the chunks left; the rules are in
[Design §5.4](../design/incremental.md#54-identity-derived-content-and-merge-rules).
With `processing.fuzzy_entity_resolution` on, a delta entity merges into
its one most similar stored entity and two stored entities stay apart even
when a new name is similar to both, which a full build groups together
([Design §4.2](../design/ingestion.md#42-graph-identity-and-merging-stages-5-7)); run
`indexing.reset: true` to regroup the corpus.
