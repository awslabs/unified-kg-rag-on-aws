# Using the library from Python

The CLIs wrap two public classes, `DataIngestionPipeline` and
`GraphRAGChain`. Import them, and everything else, from the package root:
the names in `unified_kg_rag.__all__` are the public API, other module paths
are internal and may change; the [Python API Reference](../reference/python-api.md)
lists each with its kind and summary. `get_config` applies the same file and
environment layers as the CLIs
([Configuration](./configure.md#how-configuration-is-loaded)).

## Ingest and query

```python
from unified_kg_rag import (
    DataIngestionPipeline,
    GraphRAGChain,
    PipelineConfig,
    PipelineStageStatus,
    RAGInput,
    get_config,
)


def main() -> None:
    config = get_config("config.yaml")

    # Ingest. PipelineConfig carries the run-ingestion run options (pipeline_id,
    # cache directory, S3 sync, enabled stages, force_rebuild). run() ingests the
    # directory it is given: parsing, loading and the registry scope all use it.
    pipeline = DataIngestionPipeline(config, PipelineConfig(pipeline_id="run-001"))
    try:
        context = pipeline.run("./source")
        if context.status == PipelineStageStatus.FAILED:
            raise SystemExit("ingestion failed")
    finally:
        pipeline.close()  # releases the indexers' Neptune/OpenSearch connections

    # Query. One chain serves many queries, including concurrent ones.
    chain = GraphRAGChain(config)
    try:
        query = RAGInput(query="How are Alice and Acme related?", search_strategy="mix")
        output = chain.invoke(query)
        print(output.answer)
        for source in output.sources:  # only what the answer model saw
            print(source)
    finally:
        chain.close()


if __name__ == "__main__":
    main()
```

A script that ingests keeps its work behind `if __name__ == "__main__":`:
deduplication and fuzzy entity matching run in worker processes started
from a forkserver, which imports the script's main module, so an unguarded
script would run its ingestion again in every worker. A notebook needs no
guard.

- `RAGInput` takes the `run-rag` options as fields (`search_strategy`,
  `search_type` (unset: `search.search_type`), `top_k`, `namespace`
  ([namespace](../concepts/scopes-and-namespaces.md#namespace)),
  `filters`, `conversation_id`, `use_memory`, `history`, `target_language`);
  a plain dict works too. An unknown key is refused (a dict's with
  `InvalidArgumentError`), not ignored. The deprecated `suffix` maps to
  `namespace` when a `RAGInput` is built or validated and when the attribute
  is read or set, not through `model_copy(update={"suffix": ...})`, which
  keeps the copy's `namespace` without a warning: update `namespace`.
  `model_dump()` holds `namespace` only. `RAGInput(...)` raises pydantic's
  `ValidationError` for a value it refuses (an empty query, `top_k` out of
  range), which `classify_error` names `failure`; build a query from a
  caller's arguments with `RAGInput.checked(...)`, which raises
  `InvalidArgumentError` (`invalid_argument`) naming each field, as the
  CLIs, the MCP server and the console do. What each option does: [Querying](./query.md);
  `history` is the conversation of a caller that keeps it itself
  ([History from the caller](./query.md#history-from-the-caller)).
- `output.citations` lists the numbered context sections the answer's `[n]`
  markers refer to, with their documents and pages, and whether the answer
  cites each; it is empty for a strategy that does not cite (`global` and
  `drift` by default, [Citations](./query.md#citations)).
- `chain.search(...)` (`await chain.asearch(...)`) retrieves without
  answering and returns a `SearchOutput` (`search_results`,
  `processed_query`, `metadata`).
- To change a loaded config, use `config.updated({"indexing.methodologies":
  ["lightrag"], "search.citations.enabled": False})` (dotted keys, each
  replacing its setting) or `config.updated(overlay={"search": {...}})` (a
  nested mapping merged over the config as a config file's keys): it
  returns a new config validated whole, so the checks across sections run as they do at
  load. Assigning a setting (`config.search.max_concurrency = 5`) validates that
  field and its section's own checks, and an invalid value raises and
  keeps the old one; assigning a whole section (`config.search = ...`)
  validates it and runs the checks across sections.

## Documents from memory

With the doc-status registry on (`providers.doc_status.enabled: true`), a
pipeline adds, updates and deletes documents given from memory through the
same incremental path as `run`: each call is one run (namespace lease,
stage cache, commit), and it names its changes, so the source scope's other
documents are kept (a run over a directory deletes what the directory
lacks).

```python
from unified_kg_rag import DataIngestionPipeline, InputDocument, PipelineConfig, get_config


def main() -> None:
    pipeline = DataIngestionPipeline(get_config("config.yaml"), PipelineConfig())
    try:
        pipeline.insert_documents([
            InputDocument(id="contracts/2024-07.txt", text="...", filters={"category": "contract"}),
            {"id": "ticket-1832", "text": "...", "metadata": {"author": "support"}},
        ])
        pipeline.insert_documents([{"id": "ticket-1832", "text": "edited ..."}])  # re-extracted
        pipeline.delete_documents(["contracts/2024-07.txt"])
    finally:
        pipeline.close()


if __name__ == "__main__":
    main()
```

- An `id` is the document's key in its source scope, as a relative path
  is in a corpus directory (no `..`, no leading `/`); sources cite the
  document by `file_name`, else the id's last segment. `filters` are its
  document attributes (queries filter on `attr_<key>`; a key is letters of
  any script with their marks, digits, `_` and `-`), beside the path
  filters ingestion adds from the id (`file`, `folder`; a key `filters`
  gives keeps its value: [Path filters](../reference/filters.md#path-filters)).
  A mapping that is no valid document (an id that is no relative path, a
  misspelled key, text that is not valid Unicode) raises
  `InvalidArgumentError` before anything runs, naming its index and each
  invalid field (`documents[1].txt: Extra inputs are not permitted`), as a
  refused query's fields are.
- The documents belong to the source scope `"api"` unless `source_scope=`
  names another; a directory corpus's documents are deleted by their
  relative paths with `source_scope=` its scope (its `source_scope`, or
  its resolved directory). The registry's spelling of the scope is used:
  the scope as given, one with other trailing or doubled slashes, else, for
  a directory of this host, the stored scope that names it once symlinks
  are followed. A run keyed by the scope as given warns when another stored
  scope names the same directory (0.3.0's `insert_documents` keyed a path
  through a symlink as given): a document under both is stored twice.
- Both return the run's `PipelineContext`; `incremental_delta` lists what
  was new, changed, deleted and `kept`. `delete_documents` raises
  `DocumentNotFoundError`, before any write, for an id the registry does
  not hold in the scope (naming the other spelling of the scope an id is
  under, if any: one call deletes under one spelling). Without the
  registry, or with `indexing.reset`, both raise `ConfigurationError`: a
  full build of the given documents would replace the rest of the namespace.
- Retry an interrupted call under its `pipeline_id`, with the documents or
  ids it was given: it resumes at the stage it stopped in, and the ids an
  interrupted deletion already deleted are taken as done. A call does what it
  names, also under a `pipeline_id` used before: a document an interrupted
  call was changing and this one leaves out stays as it was left (deleted or
  indexed in part), with a WARNING naming it, until a call names it again.
- A methodology added to `indexing.methodologies` that builds what the
  namespace does not hold (`graphrag`'s communities and reports on a
  `lightrag` namespace) is refused too, before any model call: adding it
  rebuilds the namespace from every document, and a call holds only its
  own. Keep the methodologies the namespace holds for these calls, or add
  it with one `run` over a directory holding every document of the
  namespace as a file named by its id, with `source_scope` the documents'
  scope (`"api"`): it reuses the stored extractions, but deletes a
  document it does not read (an id without a file extension the parser
  reads). A namespace of its own (`namespace`) extracts them again.

## Inspect and export a namespace

`describe_namespace(config, namespace)` returns what a namespace holds
(methodologies, servable strategies, indices with their item counts and
embedding model, the build record, the registry's records by status), and
`export_graph(config, path, namespace=..., format="jsonl" | "graphml" |
"nquads")` streams its graph with the provenance of every item to a file (an
existing file only with `overwrite=True`); both read the stores only.
`run-describe` prints them ([Inspect and export](./inspect.md)).

## Results and errors

- A failed stage sets the returned `PipelineContext`'s `status` to `FAILED`
  rather than raising, so check it as above.
- The errors to tell apart are exported from the package root:
  `ConfigurationError` (a setting to fix; `StoreRequestRejectedError` among
  them), `InvalidFilterError`, `InvalidArgumentError` (an invalid query
  input or tool argument, an output file that exists), `IndexNotFoundError`, `StoreConnectionError`,
  `QueryTimeoutError`, `NamespaceLeaseError`, `DocumentNotFoundError`,
  `ModelError` (a model call that failed: `LanguageModelError`, among them
  `LLMContentFilteredError`, the provider's content filter stopped it, and
  `ModelCapacityError`, the provider is out of capacity; `EmbeddingModelError`
  or `RerankModelError`), `ModelConfigurationError` (a model or credentials
  the provider refuses; also a `ConfigurationError`), `RetrievalFailedError`
  (a query, an answer or a `search`, found nothing while a store read it
  needed had failed, such as a search the store answered with HTTP 500;
  class `failure`, not retryable: an unreachable store is a
  `StoreConnectionError` instead), `PipelineExecutionError` and
  `PipelineInterrupted` (a `KeyboardInterrupt`); all but the last are
  `GraphRAGException`s. `DataIngestionPipeline(...)` raises `SeedGraphError`
  (a `ConfigurationError`) for a seed graph it cannot import.
- `export_graph` is the one function that raises `ConfigurationError`, not
  `InvalidArgumentError`, for a bad argument: an unknown `format` or a
  `max_items` below 1 (class `configuration`, which a CLI exits 2 on as it
  does `invalid_argument`); an existing `path` without `overwrite=True` is an
  `InvalidArgumentError`, as elsewhere. The two classes are siblings, so
  `except InvalidArgumentError` does not catch it. The next minor release
  is planned to raise `InvalidArgumentError` for these too, a *Breaking*
  change then: a caller that catches
  `(ConfigurationError, InvalidArgumentError)` around `export_graph` works
  with both.
- `DataIngestionPipeline.run` raises `ConfigurationError`,
  `StoreConnectionError`, `NamespaceLeaseError` and
  `ConfirmationDeclinedError` as they are, and wraps any other crash outside
  a stage in `PipelineExecutionError`. A model client's own transport error
  (`httpx.ConnectError` from a local model server, say) is raised as is.
- A run asks before some writes, through two callables
  (`callable(question) -> bool`) given to `DataIngestionPipeline(...)`:
  `confirm=` answers a reset that would drop another source scope's seed
  graph documents (or, from a corpus of seed graphs alone, its documents)
  and, with the registry off, a rebuild from seed graphs alone of an index
  that holds items ([Seed graphs: Lifecycle](./seed-graphs.md#lifecycle));
  `confirm_deletions=` answers an incremental run that deletes more than
  `indexing.max_deletion_share` of its source scope's documents
  ([Incremental indexing: Mass deletions](./incremental.md#mass-deletions)).
  Without the callable, or on a no, `run` (and `insert_documents`, for the
  copies it would delete) raises `ConfirmationDeclinedError` before it
  writes.

What a message means and what to do about it:
[Troubleshooting](../troubleshooting.md).

## Async code

Use `await chain.ainvoke(...)` (or `chain.aquery_events(...)` to show the
answer as it is written, [Streaming](./query.md#streaming)) and
`await chain.aclose()`, and size the loop's executor once at startup:
`configure_event_loop(asyncio.get_running_loop(), config.processing.io_workers)`.
A process serving concurrent queries on the embedded stores should also run
with `OPENBLAS_NUM_THREADS=1` in its environment, as `run-eval` and `run-rag`
do ([local mode](./local-mode.md#differences-from-aws-mode)).

## Closing

Always `close()` / `aclose()` what you build: both classes open connections
on first use and keep them until garbage collection otherwise. A sync call
still running on another thread when the chain closes raises
`StoreConnectionError`; a later call reconnects.

## Logging

Importing the package configures no logging handler;
`unified_kg_rag.setup_logging(config)` gives the CLI's logging. Without it,
structured fields (including `structlog.contextvars` bindings) reach your
handlers as record attributes, a trailing `_` added to one named like a
`LogRecord` attribute (`name`, `msg`, ...).

`setup_logging` changes process-wide state, so call it only where the
package owns logging: it replaces the structlog configuration, sets the root
logger's level to `logging.level` and the `logging.library_levels` loggers'
levels, and adds a stderr handler (or one on the `stream` you pass) (plus the dated file with
`logging.log_to_file`) to the root logger, and replaces
`warnings.showwarning`, so a Python warning is logged as a WARNING record
by its category and code location instead of printed (under pytest, a test
that calls it logs its later warnings instead of listing them in the
warnings summary). Handlers already on the root
logger stay: they receive every record too, so the console shows each line
twice when one of them writes there, and for the package's records they get
the plain message and the exception, not the structured fields. A repeated
call replaces only the handlers it added. What the logs contain:
[Configuration](./configure.md#what-the-logs-contain).

## Extensions and injected backends

Plugins import from the package root too: the ports (`LLMFactoryPort`,
`GraphIndexer`, `DocStatusPort`, ...), `Providers`, `register_provider`,
`ParserFactory` and `register_renderer`. A new search strategy needs a
`SearchStrategy` member, so it is an in-tree change, and in-tree code imports
from the package's own modules, not the root
([Extension Guide](./extend.md#15-extension-guide)). Both constructors take injected backends, either as a
`providers=Providers(config, ...)` bundle or as individual arguments, not
both: `doc_status=`, `vector_indexer=` and `graph_indexer=` on the pipeline,
`model_factory=` and `retriever_builders=` on the chain (which also takes
`memory_manager=` and `guard=`); see
[Design Doc §15](./extend.md#15-extension-guide). An indexer passed as
`vector_indexer=` / `graph_indexer=` stays yours to close: the pipeline never
closes it.
