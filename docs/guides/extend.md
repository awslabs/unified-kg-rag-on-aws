# Extending the framework

Section 15 of the [design reference](../design.md): how to add a backend, parser, renderer, schema or seed source as a
plugin, or a search strategy or evaluator in-tree.

## 15. Extension Guide

This section is the single reference for extending the framework. Extensions come in two kinds:

- **Plugins**, which live in your own package and import only from `unified_kg_rag` (§2.5; one documented exception, the usage handler an LLM factory attaches: [Custom backends](#usage-handler-import)): backends through the provider registry or constructor injection, and renderers, parsers, schema sources and seed sources through their registries. None needs a change to the framework's code, and the CLIs, the MCP server and the console load them from an entry point ([Loading plugins](#loading-plugins)).
- **One registry rule.** Every plugin registry keyed by a name (providers, renderers, schema and seed sources, the embedded engine's analyzers, file loaders; `shared/registry.py`) follows one rule: a name is case-insensitive (matched lower-cased, without surrounding space) and must match the registry's pattern (lower-case letters, digits and `_`, starting with a letter; a file loader's is a dot and the extension), a later registration under the same name replaces the earlier one (so a deployment can override a built-in), and `requires=("module", "how to install it")` declares the optional package an entry imports, checked before any work starts.
- **In-tree changes**, made in a fork or contributed upstream: a search strategy and an evaluator. In-tree code imports from the package's own modules, never from the root `unified_kg_rag` (which it may import only `__version__` from: `tests/unit/test_layering.py` fails otherwise); a plugin imports from the root. `register_strategy` is keyed by the closed `SearchStrategy` enum, which `RAGInput.search_strategy`, `--search-strategy` and `search.auto_routable_strategies` validate against, so a new strategy adds an enum member; an evaluator adds an `EvaluatorType` member and a branch in `EvaluationManager._resolve_evaluator_class`. The registry still keeps the chain's dispatch code unchanged.

- **New search strategy** (in-tree): Add a `SearchStrategy` enum member (`domain/models/retrieval.py`; the CLI choices follow it) + subclass `BaseSearchStrategy` + `@register_strategy(SearchStrategy.X, required_roles=(...), query_inputs=frozenset({QueryInput.ENTITIES}))` + export from `adapters/search_strategies/__init__.py` + an entry in `STRATEGY_ROUTING_GUIDE` (`domain/prompts/retrieval.py`; a unit test requires one for every strategy but `auto`) + a `STRATEGY_TRAITS` row (`domain/models/retrieval.py`; `tests/unit/test_strategy_traits.py` requires one for every strategy): why `auto` may not route to it (`not_routable_reason`), its place among the general fallbacks (`general_fallback_rank`) and whether a query reports sources (`reports_sources`); the default row is a routable strategy that reports sources and is no fallback. `query_inputs` declares the query-side LLM extractions it reads (`ENTITIES` for `entity_focus`, `DUAL_KEYWORDS` for `hl_keywords`/`ll_keywords`); the chain skips the rest. Set the class attribute `methodology` (a `Methodology`: the one whose index artifacts it reads, §4.6) so a query on a namespace that does not hold it is refused before any model call and `auto` routes to it only where it is held; a new methodology adds a `Methodology` member, its `METHODOLOGY_PROFILES` entry (required and optional `IndexArtifact`s) and, for an artifact no stage builds yet, the stage and its `ARTIFACT_STAGES`/`ARTIFACT_PRODUCERS` entries (`domain/ingestion/methodologies.py`; a corpus-wide artifact also joins `CORPUS_WIDE_ARTIFACTS`). A strategy that runs another one's search (as `iterative` runs `local` or `mix`) passes `wraps=` a function of the config naming it: the chain then extracts what that one reads and packs its context as that one does (`wrapped_strategy`), the wrapper builds its base through `get_strategy_spec(...).strategy_class`, not by name, and it declares no `methodology` of its own: it reads the wrapped one's (`strategy_registry.strategy_methodology`). Fetch by id through `BaseSearchStrategy._fetch_by_ids` (batched by the live limits), and cut or batch any other list filter (`terms`) to the live `max_terms_count` from `aindex_limits` of the index it reads: a longer list is refused (`InvalidFilterError`). Override `filtered_index_prefixes` with the indexes it searches with the caller's filters, so a filter key none of them declares is refused instead of dropped (the default checks every index), and `filtered_retrievers` with the retrievers it applies them to (the default: every one it holds; `mix` and `hybrid` leave out the graph without graph expansion); build each sub-search's filters with `_scoped_filters`, which keeps the caller's and intersects a key both set (`id`/`source_id`/`target_id`: the scope's values the caller allows; the chain refuses a range on them); `reserved_filter_keys` names the keys it scopes by with values a caller value cannot be intersected with (`global`: its cut ranges or browse from the roots, and the multi-valued `community_ids`, where a text unit in a caller's community and a scope's one passes both filters but the two lists may not intersect), which the chain refuses; a strategy that may answer with another one's search in its place (`structured`'s fallback) names it in `filter_delegates`, and the chain checks the filter against that one too. A strategy that keeps a record of its run in `SearchResult.metadata` declares it with `run_record=RunRecord(key, model_text=(...))`, the dotted paths of the model-written text in it (`iterative`: `searched`, `verdicts.next_queries`, ...): the chain copies it into the answer's metadata, screens that text with the output guardrail, drops the record from a refused answer, and evaluation keeps it per answer (`EvaluationResult.strategy_records`); model text in undeclared metadata skips the guardrail. A strategy that makes model calls of its own keeps the query's limits (`search.query_max_model_calls`, `search.query_max_input_tokens`; [Model-call and input-token limits](./query.md#model-call-and-input-token-limits)): override the classmethod `fewest_model_calls(config)` with the calls one search makes at least (the default 0 is a search that retrieves only, so `auto` would route to it under any call limit and its calls would then fail as `limit_exceeded` instead of degrading), and `answering_calls(config, question)` with those it cannot answer without, each by its least input (`prompt_call_tokens`; DRIFT's one action), which a query naming it keeps from its optional calls. Plan each fan-out with `_calls_within_limits(prompt_class, query, inputs, reserve_calls=..., reserve_tokens=...)`: how many of the leading calls fit after the answer's call (one of `reserve_calls`) and the calls that must follow (`_least_call_tokens` of each); start only those and record the rest with `_record_limit_stop(step, started, planned)` (degraded reason `query_limit`), and treat a call the meter still refuses when built as one that did not fit (`_stopped_by_limits`). Run a call the answer can do without (a planner with a fallback) under `usage.optional_calls()`, which refuses it with `OptionalCallSkipped` rather than take what the limits keep for the answer. Keep room for the answer only when the search is answered (`answered(query)` is false for `asearch`; `_calls_within_limits` and `_answer_reserve` read it). A strategy whose answer context holds a graph query result sets `holds_query_result = True`, so the limits keep that instruction's tokens for its answer. No edit to `rag_chain`; add it to `search.auto_routable_strategies` if `auto` may pick it. Regenerate the references (the new member is a `--search-strategy` choice and a config value): `uv run python scripts/gen_cli_reference.py` and `uv run python scripts/gen_config_reference.py`. Then the places that list every strategy, each checked by a test: raise the strategy count of [Concepts: Overview](../concepts/overview.md) and its `.ko.md` twin ("11 strategies"; `tests/unit/test_docs_facts.py` checks every page that states one), add a row to the strategy tables of [Concepts: Retrieval](../concepts/retrieval.md) and `retrieval.ko.md`, and name it in its methodology's row of the method table of [README.md](../../README.md) and `README.ko.md` (a wrapper with no `methodology` of its own, as `iterative`, is named after the table instead and joins that test's `_NOT_A_METHOD`); give it a query in `QUERIES` of `scripts/loadtest/load.py` (`tests/unit/test_loadtest_harness.py`); add it, in the enum's order, to the strategies a `lightrag` + `hipporag` namespace serves in the refusal message `tests/unit/test_methodology_profiles.py` (`test_a_query_reads_what_the_namespace_holds_before_refusing`) quotes, when its `methodology` is one of those two; and regenerate the golden-metrics baseline, which scores every strategy (`tests/unit/test_golden_metrics_gate.py`), with `uv run python scripts/gen_golden_metrics.py`, saying in the pull request that the new runs are the only scores added ([Golden metrics](./evaluate.md#golden-metrics-the-ci-regression-gate)). A minimal strategy, a document search fused and reranked like `simple` (`adapters/search_strategies/simple_search.py` is the full version, with the index gates):

  ```python
  # unified_kg_rag/adapters/search_strategies/keyword_search.py
  # (after adding SearchStrategy.KEYWORD = "keyword" to domain/models/retrieval.py)
  import time

  from langchain_core.runnables import RunnableConfig

  from unified_kg_rag.adapters.retrieval.base import BaseSearchStrategy
  from unified_kg_rag.adapters.retrieval.strategy_registry import register_strategy
  from unified_kg_rag.domain.models import (
      Methodology,
      RetrieverRole,
      SearchQuery,
      SearchResult,
      SearchStrategy,
  )


  @register_strategy(SearchStrategy.KEYWORD, required_roles=(RetrieverRole.DOCUMENT,))
  class KeywordSearchStrategy(BaseSearchStrategy):
      methodology = Methodology.LIGHTRAG  # reads text units only

      async def asearch(
          self, query: SearchQuery, config: RunnableConfig | None = None
      ) -> SearchResult:
          start, rerank = time.time(), self._new_rerank_trace()
          hits = []
          if self.document_retriever:  # bound through required_roles
              hits = await self._safe_aretrieve(
                  self.document_retriever, query, "Document retrieval"
              )
          results = await self._fuse_and_rerank(
              {"documents": hits},
              rerank_trace=rerank,
              top_k=query.top_k,
              retrieval_multiplier=query.retrieval_multiplier,
              query=query.query,
          )
          return SearchResult(
              query=query,
              results=results,
              total_results=len(results),
              search_strategy="keyword_search",
              processing_time=time.time() - start,
              metadata={"rerank": rerank.summary()},
          )
  ```
- **New storage/LLM backend**: Implement the relevant port, then either register a builder for a new `providers.<role>.kind` with `@register_provider(ProviderRole.X, "kind")` (`adapters/provider_registry.py`) and select it in config, or pass the port to the constructor that uses it (see "Custom backends" below). Do not hardcode it into a manager's `__init__`.
- **New evaluator** (in-tree): Subclass `BaseGraphRAGEvaluator` (`from unified_kg_rag.adapters.evaluators.base import BaseGraphRAGEvaluator`) and implement `evaluate_single` or `aevaluate_single` (a subclass that implements neither raises `TypeError` when it is defined); `EvaluationManager` constructs it as `evaluator_class(config=..., providers=...)`, so its `__init__(self, config, **kwargs)` passes its type on (`super().__init__(config, EvaluatorType.X, **kwargs)`), and `metric_types()` lists the metrics it emits. An LLM-free evaluator lives in `unified_kg_rag/evaluation/`, beside `retrieval` and `answer_match`. Add an `EvaluatorType` member and a branch in `EvaluationManager._resolve_evaluator_class`, and an `EvaluationMetricType` member (`domain/models/evaluation.py`) for each metric it emits: `EvaluationMetric.metric_type` takes only those. List it with its metrics in [Evaluation](./evaluate.md) and its Korean twin `evaluate.ko.md` (a Tier-1 page: `tests/unit/test_docs_translations.py` compares their tables), and in the [evaluation output reference](../reference/evaluation-output.md). Regenerate the configuration reference, whose `evaluation.enabled_evaluators` lists the types: `uv run python scripts/gen_config_reference.py`.
- **New renderer**: Subclass `BaseRenderer` + `@register_renderer("name")`. Registration happens on import: `run-visualization` sees those that `adapters/renderers/__init__.py` imports and those of the [plugins it loads](#loading-plugins). Declare an optional package the renderer imports with `@register_renderer("name", requires=("module", "how to install it"))`, so `run-visualization` fails naming it before anything renders, and set `needs_centrality = True` when `render` reads `RenderContext.centrality` (node id to its `CentralityMetrics`, `domain/ingestion/graph_analyzer.py`: `node_name`, `degree`, `betweenness` and `pagerank`, a metric `None` when it is off or failed: `context.centrality[node_id].degree`): `run-visualization` computes the centrality metrics (betweenness alone is O(V·E)) only when a selected renderer sets it. An in-tree renderer (one `adapters/renderers/__init__.py` imports) regenerates the CLI reference, where its name is a `--renderers` choice: `uv run python scripts/gen_cli_reference.py` (and `uv run python scripts/gen_config_reference.py` when it adds a `graph.visualization` settings section); a plugin's name is a choice only where the plugin is loaded, so it changes no reference.
- **New kind of retrieved item** (in-tree): a strategy that returns items of a kind no other returns (`RetrievalResult.retriever_type`, `Citation.section_type`) adds a `SectionType` member (`domain/retrieval/section_types.py`) and its `SECTION_TRAITS` row (`lineage_attributed`, `stated_by_passages`, `named`; a unit test requires one for every kind), which the evaluator's file ranking, the console's and MCP's source views and the citations read instead of listing kinds; a `ContextTypeBudgetConfig` field named by its value, its share of the answer context (`search.token_manager.type_budgets`, read through `share(kind)`; a unit test requires one for every kind); and, if local search should reserve fusion slots for it, `<kind>_multiplier` and `<kind>_floor` fields on `TypeQuotaConfig` (`slots` reads every kind that has them). An unknown kind reads as `general`. Regenerate the configuration reference.
- **New language profile** (in-tree): a module under `domain/languages/profiles/` with its `PROFILE` (the registry reads every module of the package; the config field descriptions and the default `language_analyzers` follow it) and its code in `LanguageCode` (`domain/languages/codes.py`). Then `tests/unit/test_languages.py` names the facets the profile leaves empty (`_GAPS`), the `tests/fixtures/language_cases.py` corpus shows what the new function words move (a word another language also writes changes its detections: pin each move or drop the word), `uv run python scripts/gen_config_reference.py` regenerates the reference, and the [multilingual guide](./multilingual.md) (and its Korean twin) and the CHANGELOG name it. A dense-script language also needs its counters and numerals (`counters`, `counter_numerals`, `numeral_multipliers`), and a measured `chars_per_token` for the token estimate.
- **New curated language model** (in-tree): a row of the [Model Catalog](../reference/models.md#curated-language-models). Any other Bedrock id already works on its family's conservative record, with one WARNING and `aws.bedrock.model_overrides` to correct it; a row gives every deployment the model's own limits and request shape.
  1. **Facts.** Take each from a page, none from the model's predecessor: the id, the inference-profile prefixes and their regions, the APIs, the context window and the output limit from its [Bedrock model card](https://docs.aws.amazon.com/bedrock/latest/userguide/model-cards.html); the minimum cache checkpoint and the TTLs from the [prompt-caching guide](https://docs.aws.amazon.com/bedrock/latest/userguide/prompt-caching.html); the thinking modes, the effort levels, the sampling parameters it refuses and its tokenizer from the card and the vendor's model page and migration guide. Where two pages disagree, use the value both allow and name both in the pull request; for the output limit the live check decides, as Converse refuses a larger `maxTokens` and names the limit.
  2. **Code.** Add a `LanguageModelId` member (`domain/models/config/_models.py`; the id without a profile prefix) and its `LanguageModelInfo` record in `_LANGUAGE_MODEL_INFO` (`adapters/aws/bedrock_models.py`; the class in `ports/model_factory.py` describes each field; `_adaptive_claude` and `_gpt` build a record from what the recent models of a family share, so check each shared fact and give the row those that differ). The profile prefix of a new geography joins `_PROFILE_PREFIX` (`_models.py`) and, with its regions, `_PROFILE_REGIONS` (`bedrock_models.py`). Leave `DEFAULT_MODEL_ID`, `FAST_MODEL_ID` and `JUDGE_MODEL_ID`: a default changes with a measurement ([Defaults and evidence](../concepts/defaults-and-evidence.md)).
  3. **Tests.** Add the id beside its family's in `tests/unit/test_bedrock_capabilities.py` (the record), `test_bedrock_providers.py` (the list of GPT ids, the request's shape), `test_model_catalog.py` (its profile ids) and `test_token_counter.py` (its tokenizer).
  4. **Docs.** Add its row to the Model Catalog, with anything an account must set first (a data retention mode, a use case form), run `uv run python scripts/gen_config_reference.py` (some field descriptions name models) and write a changelog fragment. The package ships no prices (a deployment sets `models.prices`), so give them in the pull request.
  5. **Live check.** An account's first call of a model subscribes the account to it: read [Required models](../getting-started/aws.md#required-models) first. The billed calls below go through the package's own factory: every effort level, a stream at the output limit and, for a model with explicit prompt caching, a system prompt the first call caches and the second reads. Then set `models.default` and `models.fast` to the model, ingest a few files and ask a question ([Local stores with Bedrock models](./local-mode.md#local-stores-with-bedrock-models)): the extraction, the community reports and the query's JSON answers have to parse. The package never sends what the record says the model refuses (a `temperature`, CountTokens), so try that with the AWS CLI. Name in the pull request each fact not checked live.

  ```python
  from langchain_core.callbacks import get_usage_metadata_callback
  from langchain_core.output_parsers import StrOutputParser

  from unified_kg_rag.adapters.aws.bedrock import BedrockLanguageModelFactory
  from unified_kg_rag.adapters.llm.chain_factory import setup_chain
  from unified_kg_rag.domain.models import Config, ModelPurpose
  from unified_kg_rag.domain.prompts.retrieval import AnswerGenerationPrompt

  model = "anthropic.claude-sonnet-5-5"  # the new id
  factory = BedrockLanguageModelFactory(Config(models={"default": model}))
  info = factory.get_model_info(model)

  for effort in sorted(info.supported_efforts or ()):
      llm = factory.get_model(
          model, model_purpose=ModelPurpose.INGESTION, effort=effort, max_tokens=8000
      )
      print(effort, llm.invoke("What is 17 * 23 + 5?").usage_metadata)

  llm = factory.get_model(model, max_tokens=info.max_output_tokens)
  print([chunk.text for chunk in llm.stream("Count from 1 to 40.")])

  answer = setup_chain(factory, model, AnswerGenerationPrompt, StrOutputParser())
  context = "Delivery is due within 30 days. A late week costs 2% of the order."
  for query in ("When is delivery due?", "What does a late week cost?"):
      with get_usage_metadata_callback() as usage:
          answer.invoke({"query": query, "context": context})
      print(usage.usage_metadata)  # cache_creation first, then cache_read
  ```
- **New parser / file format**: `ParserFactory.register_loader(".ext", MyLangChainLoader, loader_kwargs=..., file_type_name=...)` — any `langchain_core` `BaseLoader` subclass (the built-in loaders in `adapters/ingestion/file_loaders.py` are examples); no edit to the factory, and the extension is then auto-discovered + parseable. Override a built-in by registering its extension. A loader that imports an optional package passes `requires=("module", "how to install it")`: without the package, a file of its extension is skipped with that hint (as `.docx` without the `docx` extra). The metadata a loader returns is the file's and never sets a key ingestion sets (`RESERVED_METADATA_KEYS` in `domain/models/document.py`: the namespace `index`, `filters`, the identity and run-state keys): the converter moves such a value under `ignored_metadata`, and the parsing stage names the file in a WARNING.
- **New schema source** (an ontology format or service): register a loader
  for a new `schema_source.kind` with `@register_schema_source("kind")`
  (exported from `unified_kg_rag`; the built-in `file` and `owl` loaders
  live in `adapters/schema_sources/`, imported by the package `__init__`,
  and read an `s3://` path through `adapters/source_files/locations.py`:
  HeadObject size check, paged prefix listing, S3 errors as
  `SchemaSourceError`, or the error type a `SourceTerms` names; what the
  built-in sources read: [Extraction schema](./extraction-schema.md),
  [Ontology mapping](../reference/ontology-mapping.md)).
  A loader that imports an optional package declares it:
  `@register_schema_source("kind", requires=("module", "how to install
  it"))`, and the CLIs check that the module is importable before any model
  call, exiting 2 with the install hint (`owl` declares `("rdflib",
  extra_hint("ontology"))`, from `unified_kg_rag.shared.extras`, the one
  wording of an extra's install). Import the package
  inside the loader, not at module level, so registering the kind needs
  nothing, and raise `SchemaSourceError` naming the extra when the import
  fails; re-registering a kind replaces its loader and its requirement. It
  receives a `SchemaSourceContext` and returns a `SchemaDocument`: the
  `entity_types` (or `None` to keep the config's), `relationship_types` and
  `relationship_patterns` it supplies, each a string or a spec. The context
  holds:
  - `source`: the `schema_source` settings: `kind`, `path` (left as written
    when it is a URL), `options` (a free mapping for the loader's own
    settings, not keyed: the loaded content is) and `secret_arn` (a Secrets
    Manager secret to read credentials from at load time).
  - `config`: the run's config (its schema keys are not loaded yet).
  - `boto_session()`: the run's AWS session (the injected `Providers`
    one, else one from `aws.profile_name` and `aws.region_name`), built on
    the first call only, and `client(service)`, a client in the region the
    config sends that service to (for Bedrock `aws.bedrock.region_name`,
    else `aws.region_name`, read as the `config.aws.bedrock_region`
    property; `aws.region_name` for the rest).
  - `location`: `path` without the userinfo, query and fragment of a URL.
    Log and raise with it, never with `path` or the secret's value.

  The loader must return the types in the same order for the same content
  (sort what a set, a graph or a paged API yields): the order is part of
  the prompt and of the cache keys, so a reordered snapshot re-extracts the
  corpus. It translates, it does not reason.

  **Reusing the ontology mapping.** The `owl` source is split so that its
  mapping does not depend on RDF:
  - `ontology_model.py`: `OntologyModel`, a pure Pydantic model of the named
    classes and properties a reader found and what it stated about them
    (annotations as language-tagged `Text`, parents, equivalents,
    deprecation; per property its kind, domains and ranges as sets of
    unions, inverses and symmetry) plus the prefix bindings. Statements,
    not inferences, and no blank nodes.
  - `ontology_mapping.py`: `MappingOptions` (selection, labels, collisions,
    descriptions and hints, patterns, caps) and `map_ontology(model,
    options) -> OntologyMapping` (`document`, the `SchemaDocument`, and
    `report`, a `MappingReport` of what was dropped, lifted, merged,
    skipped or qualified). It owns every rule: the RDFS-style closure, the
    flat hierarchy with push-down and lift, labels, order and the caps,
    and depends only on `domain`.
  - `owl_reader.py` builds the model from parsed statements; `owl.py` is
    the loader: it locates and checks the files (formats, size, and the
    shapes the parsers take quadratic time over, refused before parsing),
    parses their bytes, reads the model and maps it with
    `OwlSourceOptions`, which is `MappingOptions` plus the reader's
    `format` and `max_bytes`.
  - The file handling is not owl's own: `adapters/source_files/` holds it
    for any source that reads RDF. `rdf_files.locate`/`locate_s3` pick the
    files and the format of each, `rdf_files.check_bytes` refuses what a
    parser must not see, and `rdf_parse.parse` (the only module there
    importing rdflib) parses the bytes; `rdf_terms` holds the RDF
    vocabulary IRIs and the pure naming helpers (`local_name`,
    `upper_snake`, `best_text`, `Text`, ...) the mapping shares with the
    `rdf` seed source. A `SourceTerms` record carries the exception type
    and how messages name the source, its options, its size cap
    (`max_bytes`, which a seed's terms name `processing.seed_graphs[].max_bytes`)
    and its kind, and any `SourceClientProvider` (`location`, `client(service)`)
    gives `locations.SourceReader` its S3 client.

  A loader for an ontology held elsewhere (an ontology service, or a
  non-RDF format such as LinkML) added to `adapters/schema_sources/` builds
  the same `OntologyModel` from its snapshot and calls `map_ontology`, so
  its users get the same labels, collisions, closure, patterns, hints,
  order and caps as `kind: owl`, and the same IRIs end up in `type_iri` and
  `predicate_iri`. Its options model subclasses `MappingOptions` with the
  reader's own settings, validated from `context.source.options` (wrap a
  `ValidationError` in `SchemaSourceError`, as `owl._options` does).
  These modules are unstable internals, not part of the public API (§2.5):
  `unified_kg_rag` does not export `map_ontology`, `MappingOptions`,
  `OntologyModel`, `OntologyClass`, `OntologyProperty` or the vocabulary
  constants, and their names, fields and mapping rules may change in any
  release without a "Breaking" entry. A loader that imports them pins the
  package version and runs its own tests on each upgrade:

  ```python
  from pydantic import Field

  from unified_kg_rag import SchemaDocument, SchemaSourceContext, register_schema_source
  from unified_kg_rag.adapters.schema_sources.ontology_mapping import (
      MappingOptions,
      map_ontology,
  )
  from unified_kg_rag.adapters.schema_sources.ontology_model import (
      RDFS_LABEL,
      OntologyClass,
      OntologyModel,
      OntologyProperty,
      Text,
  )


  class ServiceOptions(MappingOptions):
      graph: str = Field(description="The service's graph to read")


  @register_schema_source("ontology_service")
  def load_ontology_service(context: SchemaSourceContext) -> SchemaDocument:
      options = ServiceOptions.model_validate(context.source.options)
      snapshot = fetch_snapshot(context.source.path, graph=options.graph)
      model = OntologyModel(
          classes=tuple(
              OntologyClass(
                  iri=c["iri"],
                  annotations={RDFS_LABEL: (Text(value=c["name"], language="en"),)},
                  parents=frozenset(c.get("parents", ())),
              )
              for c in snapshot["classes"]
          ),
          properties=tuple(
              OntologyProperty(
                  iri=p["iri"],
                  domains=frozenset({frozenset(p["domain"])}),
                  ranges=frozenset({frozenset(p["range"])}),
              )
              for p in snapshot["properties"]
          ),
      )
      return map_ontology(model, options).document
  ```

  The order of the model's terms does not matter (`map_ontology` sorts).
  A loader that maps its snapshot itself returns a `SchemaDocument`
  directly, as a SHACL loader mapping node shapes would. A service loader
  (an ontology API, or an MCP server's schema tool) fetches its snapshot
  once:

  ```python
  import json

  from unified_kg_rag import (
      SchemaDocument,
      SchemaSourceContext,
      SchemaSourceError,
      register_schema_source,
  )

  @register_schema_source("ontology_service")
  def load_ontology_service(context: SchemaSourceContext) -> SchemaDocument:
      source = context.source
      token = None
      if source.secret_arn:
          secret = context.client("secretsmanager").get_secret_value(
              SecretId=source.secret_arn
          )
          token = json.loads(secret["SecretString"])["token"]
      try:
          # fetch_snapshot: your client of the service (HTTP, or an MCP
          # session calling the server's schema tool).
          snapshot = fetch_snapshot(
              source.path, graph=source.options.get("graph"), token=token
          )
      except OSError as e:
          raise SchemaSourceError(
              f"Cannot read the ontology service at '{context.location}': {e}"
          ) from e
      return SchemaDocument(
          entity_types=[
              {"label": c["name"], "description": c.get("doc", ""), "iri": c["iri"]}
              for c in sorted(snapshot["classes"], key=lambda c: c["iri"])
          ],
          relationship_types=[
              {"label": p["name"], "iri": p["iri"]}
              for p in sorted(snapshot["properties"], key=lambda p: p["iri"])
          ],
      )
  ```

  selected with `schema_source: {kind: ontology_service, path:
  "https://ontology.example.com/v1", options: {graph: products},
  secret_arn: ...}`. Registration happens on import: a library caller imports
  its module, and the CLIs load it as a [plugin](#loading-plugins). Nothing else changes: start-up writes
  the result into the inline keys, the config validates it (unique labels,
  patterns naming declared types), and the content keys the caches, so the
  snapshot a run used is the one it is keyed by. Raise `SchemaSourceError`
  for anything unreadable; it is a `ConfigurationError`, so the CLIs exit 2.
- **New seed source** (a graph format, or a service holding a graph):
  register a loader for a new `processing.seed_graphs[].kind` with
  `@register_seed_source("kind")` (exported from `unified_kg_rag` with
  `SeedSourceContext`, `SeedSourceOptions`, `SeedGraph`, `SeedNode`,
  `SeedEdge` and `SeedGraphError`; the built-in `jsonl`, `csv` and `rdf` loaders live in
  `adapters/seed_sources/`, imported by the package `__init__`; their
  formats: [Seed graph formats](../reference/seed-graph-formats.md)). A loader
  that imports an optional package declares it, `requires=("module", "how
  to install it")`, and the CLIs check it before any model call, as for
  schema sources (`rdf` declares rdflib). The loader receives a
  `SeedSourceContext` and returns a `SeedGraph` of `SeedNode`s and
  `SeedEdge`s:
  - `source`: the `processing.seed_graphs` item (`name`, `kind`, `path`,
    left as written when it is a URL, `options`, `secret_arn` and the
    caps). Validate `options` with `context.options(Model)`, a subclass of
    `SeedSourceOptions` (`from unified_kg_rag import SeedSourceOptions`),
    which carries `dangling` and `qualifier_property` and forbids unknown
    keys.
  - `config`: the run's config, the extraction schema already in the
    inline keys (`config.processing.graph_extraction.extraction_schema()`),
    for a loader that maps class IRIs itself.
  - `boto_session()`, `client(service)` and `location`, as on
    `SchemaSourceContext`; and `terms`, whose call builds a
    `SeedGraphError` naming the seed (`raise context.terms("...")`). Log
    and raise with `location`, never with `path` or the secret's value.

  What it returns must depend only on what it read and the options, never
  on the order (`convert_seed` sorts, applies the schema, the collisions,
  the caps and the sharding). Ids are the seed's own (edges name them);
  identity in the graph is the node's name. Nothing else changes: the
  conversion's digest keys the stages, and the shards are documents of the
  run's corpus (§4.5).

  **Reusing the readers.** `adapters/source_files/` serves seed sources as
  it serves schema sources: `locations.resolve_source_path` turns a `path`
  into a local `Path` (a plain path or a `file://` URL) or the `s3://` URL,
  refusing other schemes, as every built-in kind does;
  `locations.SourceReader(context, terms=context.terms)` heads, lists and
  reads S3 objects within a byte cap, and `rdf_files` / `rdf_parse` locate, check and parse RDF files
  with the `owl` source's safety checks (pass `context.terms`);
  `rdf_terms` names RDF terms as both built-in RDF readers do. The
  property-graph helpers of the built-ins (`property_graph.FileReader`,
  `GraphBuilder`: sized reads, line caps, refusals naming the file and
  line) are for kinds added inside `adapters/seed_sources/`. A reader of
  RDF from elsewhere (a SPARQL endpoint's `CONSTRUCT` result, say) hands
  its triples as `abox_mapping.RdfTerm` tuples to
  `abox_mapping.map_abox(triples, options, schema, terms=context.terms)`
  (pure, no rdflib) and gets the `rdf` kind's rules: instances, names and
  descriptions by language, the most specific mapped class, CURIE
  property keys, nothing inferred. Its options model subclasses
  `AboxMappingOptions`.

  A service loader fetches a snapshot once per run:

  ```python
  import json

  from pydantic import Field

  from unified_kg_rag import (
      SeedEdge,
      SeedGraph,
      SeedNode,
      SeedSourceContext,
      SeedSourceOptions,
      register_seed_source,
  )


  class ServiceOptions(SeedSourceOptions):
      graph: str = Field(description="The service's graph to read")


  @register_seed_source("ontology_service")
  def load_ontology_service(context: SeedSourceContext) -> SeedGraph:
      options = context.options(ServiceOptions)
      source = context.source
      token = None
      if source.secret_arn:
          secret = context.client("secretsmanager").get_secret_value(
              SecretId=source.secret_arn
          )
          token = json.loads(secret["SecretString"])["token"]
      try:
          # fetch_instances: your client of the service (HTTP, SPARQL, or an
          # MCP session calling the server's tool).
          snapshot = fetch_instances(source.path, graph=options.graph, token=token)
      except OSError as e:
          raise context.terms(f"cannot read '{context.location}': {e}") from e
      return SeedGraph(
          nodes=tuple(
              SeedNode(id=n["iri"], iri=n["iri"], name=n["label"], type_iri=n["class"])
              for n in snapshot["instances"]
          ),
          edges=tuple(
              SeedEdge(source=e["from"], target=e["to"], predicate_iri=e["property"])
              for e in snapshot["links"]
          ),
      )
  ```

  selected with `seed_graphs: [{name: catalog, kind: ontology_service,
  path: "https://ontology.example.com/v1", options: {graph: products},
  secret_arn: ...}]`, from Python after importing the module, or from the
  CLIs once it is a [plugin](#loading-plugins).

  **Copy, or federate.** Such a loader copies: the snapshot becomes part
  of the graph, embedded, clustered and keyed like the rest, and its IRIs
  line up with the service's through `Entity.iri`, `type_iri` and
  `predicate_iri`. Federation, querying the service at retrieval time
  instead, is not built. Its seam would be a retrieval-time port (look up
  the IRIs of names, a node's neighbours, a node's description) that
  expands stored entities by `iri` without copying; nodes it returns would
  be in neither Leiden nor the vectors, so global search would not see
  them, and the `source_kinds` vocabulary can name them. The registry,
  `Entity.iri` and `source_kinds` are the seams either way.
- **New config section**: Define a `ConfigSection` (`domain/models/config/_common.py`) → attach it to its parent via `Field(default_factory=...)` → describe every field, tag every numeric default with its evidence (`json_schema_extra=evidence(...)`, `domain/models/evidence.py`) and regenerate `docs/reference/configuration.md`; add a key to `config-template.yaml` only when most deployments set it (see §12).
- **Shared concepts have one owner.** A new strategy, store, evaluator or surface reuses what the framework already does once: read a stored item's file name or id list through `domain/retrieval/source_fields.py`, merge lineages with `domain/retrieval/lineage.merge`, classify scripts with `shared/utils/scripts.py`, detect a language with `domain/languages`, parse model JSON with `shared/utils/model_output.parse_model_object`, read the degraded steps with `DegradationReport.of`, compare a filter's range with `domain/retrieval/filters.py`, show an answer from its `AnswerView`, resolve a namespace with `resolve_namespace`, list a run of names in a message with `shared.utils.first_names`, read the strategy a wrapper runs with `strategy_registry.wrapped_strategy` (every wrapper's: `wrapper_bases`), and write a file with `shared/utils/files.atomic_write_text` (or `atomic_open` for a stream). `tests/unit/test_single_owner_guards.py` fails on a copy of any of them (an alias, a `from ... import` or a relative import does not hide one) and names the owner to call; [CONTRIBUTING.md](../../CONTRIBUTING.md#single-owner-guards) says how to allow a place that is not a copy or to guard a new concept.


### Loading plugins

A plugin registers on import, so a process must import it before it reads
a config that selects it. The CLIs (every `run-*` and `prepare-benchmark`,
the deployed data-plane image included), `run-mcp-server`, `run-console` and
any `build_providers` call (so `GraphRAGChain` and `DataIngestionPipeline`)
load the plugins once per process, before the config is loaded:

- every entry point of the `unified_kg_rag.plugins` group an installed
  distribution declares, in its `pyproject.toml`:

  ```toml
  [project.entry-points."unified_kg_rag.plugins"]
  my_backend = "my_package.plugin"            # importing the module registers
  my_source = "my_package.sources:register"   # or a function, called with no argument
  ```

- or, with `UKR_PLUGINS` set, only the modules it names
  (`UKR_PLUGINS=my_package.plugin,my_package.sources:register`; empty:
  none), for a plugin that is on `PYTHONPATH` but not installed, or to
  leave an installed one out.

Installing the distribution in the same environment (`pip install
my-backend` in a derived image, `uv pip install -e ../my-backend` beside a
checkout) is all a CLI needs: `providers.llm.kind: my_server` then selects
it. A plugin that cannot be imported fails the run before any work with a
`ConfigurationError` naming it (a CLI exits 2). Import from
`unified_kg_rag` only (an LLM factory's usage handler is the one exception:
[below](#usage-handler-import)), and register at import time; the entry
point must not do work beyond registering.

A plugin's own log records follow the logging policy
([SECURITY.md](../../SECURITY.md)) on the CLIs' handlers: a record of a
stdlib logger outside the package (`logging.getLogger(__name__)`) at INFO
and above keeps its logger, level, message template and its numbers and
booleans, but every other argument becomes a digest (`len=5 sha=...`) and
its traceback the error's type, digest and `file:line` frames. To log a
readable id or name at INFO, log through structlog
(`structlog.get_logger(__name__)`, which these handlers render as they
render the package's own records); the plugin then keeps corpus text, model
output and a provider's error text out of those records itself (DEBUG
records keep everything).

### Custom backends (run without AWS)

Every cross-service dependency is behind a port. Each port is a role in the
provider bundle whose adapter `providers.<role>.kind` selects through the
provider registry, and the orchestrators also accept any port by
**constructor injection**, so a custom backend needs no subclassing or
dispatch edit. The ports, their default adapters and the local ones (the
`[local]` extra):

| Port | Contract | Default adapter (local adapters) | Inject via |
|---|---|---|---|
| `LLMFactoryPort` / `EmbeddingFactoryPort` / `RerankFactoryPort` (`ports/model_factory.py`, `Protocol`) | `get_model()` / `get_model_info()` returning a LangChain-compatible model; optional LLM-factory hooks: `is_transient_error(exc)` (which errors the ingestion batches retry; default `adapters.llm.retry.looks_transient`: network errors, HTTP 408/429/5xx), `is_item_error(exc)` (which errors count against a document, `indexing.max_document_failures`; default `looks_like_item_error`: HTTP 400/413/422 other than a rejected model or setting, read from `status_code` or `response.status_code`; an embedding factory may define it too, for the embed errors that are the text's own, such as an input over the model's limit), `transient_retry` (a `RetryPolicy`: with `is_transient_error`, query chains are retried under it) and `is_stream_transient_error(exc)` (for a factory whose client retries a whole call itself, as the OpenAI-compatible one's does: the errors its client did not retry; only streams are then retried, on those), `resolved_model_id(model_id)` (the id the model is invoked and its usage recorded by, e.g. an inference profile; default `model_id`) `query_prompt_cache_ttl` (the prompt-cache TTL asked for on query chains of models that support a 1-hour TTL; default the provider's), `prompt_cache_marker(llm)` (`"cache_point"` or `"cache_control"`: the prompt-cache checkpoint of a system prompt, for models whose record sets `supports_prompt_caching`; default none) and `request_timeout_seconds(purpose)` (its client's timeout of one request, which an ingestion call's wall-clock timeout follows; default 300 s) | `BedrockLanguageModelFactory` / `BedrockEmbeddingModelFactory` / `BedrockRerankModelFactory` (`openai_compatible`, `ollama`; `cross_encoder`, `none`) | `providers=` (below) on `GraphRAGChain`, `DataIngestionPipeline`, `EvaluationManager`; `GraphRAGChain(model_factory=...)` is an LLM-only bundle |
| `TokenCounterPort` (`ports/model_factory.py`, `Protocol`) | `count_tokens()` / `truncate_to_token_limit()` | `BedrockTokenCounter` (`LocalTokenCounter`: estimate or tiktoken; follows the LLM kind) | `Providers(token_counter_factory=...)` |
| `VectorIndexer` / `GraphIndexer` (`ports/indexer.py`, ABC) and the store concerns `SchemaAnnotationStore` / `ExtractionRecordStore` / `SummaryTreeStore` / `BuildRecordStore` / `StoreInspection` (`Protocol`s) | `index_*` / `upsert_*` / `delete_by_id`; the incremental lookups (`GraphIndexer.find_ids_citing` / `find_relationship_ids_citing` / `find_entity_ids_by_name_key`, `VectorIndexer.find_documents` / `prune_text_unit_communities`, `ExtractionRecordStore.delete_extraction_records` / `retain_extraction_records`) default to "cannot tell" (`None`: nothing is found through them, the merge reads every name) and to deleting nothing; the vector store's other concerns are `Protocol`s that `VectorIndexer` inherits, each with "cannot" defaults (a new vector backend below): the extraction-record store (`ExtractionRecordStore.read_extraction_records` / `write_extraction_records` / `stored_extraction_record_keys`, by record key) defaults to keeping none (`{}`: every text unit is extracted, nothing is stored), and `stored_extraction_record_keys` to the keys `read_extraction_records` returns; `VectorIndexer.check_index_creation(suffix, rebuild=)` (called once per run before the first model call, for the indices the run will create: all of them on a `rebuild` (full build or reset), the missing ones otherwise; raises `StoreRequestRejectedError` for settings the store refuses) defaults to accepting them; `VectorIndexer.check_document_filters(keys, suffix)` (called before an incremental run's first model call and again before its first write, with the document filter keys its documents give a string, number or boolean; raises `ConfigurationError` when a live index cannot hold one) defaults to accepting them; `VectorIndexer.read_vector_copies` defaults to `{}` (every item an incremental run touches is written in full); `VectorIndexer.read_text_unit_attributes` (the stored `attributes` of text units by id: their documents, document filters and extraction-record keys) is read as "cannot tell" while it is left at its default (`{}`), with a WARNING naming the store class on every incremental run: on such a store the documents and document filters of community reports, entities and relationships stay as the last full build wrote them (a removal narrows a kept report's `text_unit_ids` but keeps its stored documents and filters, the removed documents' included, rather than write it with none, which every attribute filter would exclude; the report refresh keeps them too, so a report does not gain an added document; an entity or relationship keeps a removed document's `attr_file` and `attr_folder` and gains an added one's), so an attribute filter on a removed or renamed file keeps matching them until a full build (`indexing.reset: true`); the extraction records of removed text units are never collected (their keys are read from those units' attributes: garbage, which costs space only), and a stripped entity keeps its stored description; `VectorIndexer.read_community_reports` defaults to `None` and `mark_reports_outdated` to flagging nothing (a report a removal kept is then left as stored and listed in the build record, not written again from what remains); `GraphIndexer.read_communities` (stored community vertices by id) defaults to `None`, and `read_community_children` (their children) reads through it: an outdated report with a community below it stored without a report then stays flagged until a reset, and the vertex of a community stored without a report keeps a removed document's text units until a reset; an incremental run's detected communities also keep their delta ids, so one that matches a stored community at another place in the hierarchy overwrites it; `StoreInspection.describe_indices` / `scan_items` (`run-describe`, §5.8) default to `None`, a store that cannot be described or exported; `GraphIndexer.scan_census_rows` (the graph census of the export), `StoreInspection.ingested_suffixes` (the namespaces the "holds no index" error lists) and `SchemaAnnotationStore.read_schema_annotations` (a schema edit's re-annotation, both indexers) default to `None`: without them the export's graph census is `null`, the error lists no namespace and only a reset applies a schema edit's annotations; `StoreInspection.holds_root_depth_reports(suffix)` (whether the live report index holds a report written without `min_cut_depth`, by a release before 0.4.0; `False` without one) defaults to `None`, and the `community_depths` rebuild reason is then never named for the store; `GraphIndexer.read_entities` / `read_relationships` default to `[]`, so without overrides the delta merge overwrites the stored descriptions, lineage (`text_unit_ids`) and weights; `GraphIndexer.begin_rebuild` / `end_rebuild` (in-place full build, §5.2) default to `False` (the full build clears each label first); `initialize()` (no-op by default) / `clear()` return `None` and raise a typed store error on failure (`StoreConnectionError` for a store it cannot reach, `ConfigurationError` for one that refuses it the same way every time; both exported from the root, and the package's own `StoreConfigurationError` is a `ConfigurationError`): a returned `False` is ignored; an `in_process = True` attribute (on the indexer and on the registry) says the store is embedded in this process, and only when all three say so does a stopped run release its lease at once (absent: remote) | `OpenSearchIndexer` / `NeptuneIndexer` (`gremlin`: the same adapter on Gremlin Server; `sqlite`: `OpenSearchIndexer` on `SQLiteSearchEngine` / `SQLiteGraphIndexer`) | `Providers(vector_indexer_factory=..., graph_indexer_factory=...)` (a new instance per call; its caller closes it), `DataIngestionPipeline(..., vector_indexer=..., graph_indexer=...)` (borrowed: never closed by the pipeline) or `IndexingManager(vector_indexer=..., graph_indexer=...)` (closed by `IndexingManager.close()`; §8.2) |
| retriever (role-keyed builder) | `BaseGraphRAGRetriever.aretrieve`; a document retriever must honour `SearchQuery.exclude` (leave out what it matches before the page is cut: the filtered walk's edge pages rely on it); `aindex_limits(prefix, suffix)` (the hits one search returns, the values one `terms` clause takes) defaults to the configured `index_settings`, so a backend whose live limits can be smaller overrides it; the strategies size every list they send by it (fetches by id in batches of `IndexLimits.id_batch_size`, walk frontiers and exclusions by `max_terms_count`, at most `search.max_concurrency` batches at once), so `aretrieve` may cut a search to its limits and need not batch; `aholds_root_depth_reports(suffix)` (the same question as `StoreInspection.holds_root_depth_reports`, answered from the reports with a search-only grant) defaults to `None` (cannot tell), and global search then steps no cut below depth 0 on the store: a cut over `search.global_search.max_reports_per_level` maps its most similar reports instead of a coarser cut, with one WARNING naming the retriever class; `filter_fields()` declares the filter keys the retriever applies (`None`, the default, accepts every key) and `filter_fields_for(prefixes)` those of the indexes a strategy filters (`BaseSearchStrategy.filtered_index_prefixes`), by default `filter_fields()`; `GraphRAGChain` rejects a caller key none of a strategy's `filtered_retrievers` declares, checking a custom retriever against the union of its keys | `OpenSearchRetriever` / `NeptuneRetriever` (`sqlite`: `OpenSearchRetriever` on `SQLiteSearchEngine` / `SQLiteGraphRetriever`) | `Providers(retriever_builders=...)` or `GraphRAGChain(retriever_builders={RetrieverRole.GRAPH: lambda: MyGraphRetriever(...)})` |
| `GraphQueryPort` (`ports/graph_query.py`, `Protocol`, on the GRAPH retriever) | `adescribe(suffix, *, sample_vertices, edges_per_vertex, max_examples)` returning a `GraphProfile` (`domain.retrieval.graph_query.build_profile` of a sample) and `aexecute(request)` answering a `GraphQueryRequest`'s operation (`count`, `group`, `tuples`, `paths`) with the §6.6 semantics: the label derived from `request.suffix` by the retriever, the walk's vertices distinct, results over distinct `id` tuples, at most `limit + 1` rows, `truncated` past it, the `hydrate` properties of every vertex named; read-only, checked before it is sent, bounded by `timeout_seconds`; a store refusal or time limit raises `GraphQueryExecutionError` (exported from the root; `timed_out=True` for the time limit, so the query falls back as `timeout`, not `execution_error`). Only the `structured` strategy calls it; without it that strategy's queries fail before any model call (`ConfigurationError`). Pass `tests/integration/test_graph_query_conformance.py` | `NeptuneRetriever` (Neptune, Gremlin Server), `SQLiteGraphRetriever` | the GRAPH retriever builder |
| `ContentGuardPort` (`ports/guardrail.py`, `Protocol`) | `async acheck(text, source, *, grounding=None)` returning a `GuardVerdict` (`none` / `masked` / `blocked`, the text to continue with, and `grounding`, a `GroundingCheck`, when a `GroundingContext` was given); raises when it cannot decide. `grounding` is passed only while `aws.bedrock.guardrail.contextual_grounding.enabled` is set | `BedrockGuardrail` (built when `aws.bedrock.guardrail.identifier` is set) | `GraphRAGChain(guard=...)` |
| `DocStatusPort` (`ports/doc_status.py`, `Protocol`) | `get` / `get_many` / `put` / `put_many` / `delete` / `list_namespace` / `diff` (which must take `extraction_fingerprint` and fill `DocumentDelta.quarantined_unchanged`), `record_fits`, the write lease (`try_acquire_lease` / `lease_holder` / `release_lease`) a scope's last extraction settings (`get_extraction_settings` / `put_extraction_settings`) and the schema annotations a namespace's stores hold (`get_annotation_digest` / `put_annotation_digest`), all called directly; a record's namespace is the `<namespace>#` prefix of its `doc_id` (`doc_id_namespace`), and `diff` with a scope reads only that namespace. A subclass inherits `get_many` / `put_many` / `record_fits` defaults (one record per call, no size limit) | `DynamoDBDocStatusStore` (`SQLiteDocStatusStore`) | `Providers(doc_status=...)` or `DataIngestionPipeline(..., doc_status=...)` (either turns incremental indexing on); pass `tests/integration/test_doc_status_conformance.py` |

**A new vector backend.** Subclass `VectorIndexer` and implement its
abstract writes (`index_*` and `upsert_*` of text units, entities,
relationships, claims and community reports, `delete_by_id`,
`delete_document_artifacts`) and `clear()`: that is a store a full build
and an incremental run write. The strategies read through the retrievers,
not the indexer, so the backend also needs a `RetrieverRole.DOCUMENT`
builder (the retriever row above, `Providers(retriever_builders=...)`).
`VectorIndexer` inherits the five concern
ports, so the store already answers each with its "cannot" default; override
a concern's methods to support it, one port at a time:

| Port | Override it for | Without it |
|---|---|---|
| `ExtractionRecordStore` | re-using each text unit's extraction across runs and documents (§4.1); the recovery notes of a removal and a commit, which live in this store | every text unit is extracted on every run, and no recovery note is kept: a run stopped mid-removal or mid-commit cannot resume them (the run logs one WARNING saying so) |
| `SummaryTreeStore` | the `raptor` / `tree` strategies (§6.5); `scan_text_unit_pages` also samples the stored text of an incremental run's unchanged documents for the corpus-language check | the summary_tree stage skips with a warning |
| `BuildRecordStore` | the build record: which run built the namespace, under which settings and with which artifacts, checked before a run and named in `run-eval`'s manifest | no record (the run reports it `unsupported`), so no check that reads it refuses a run |
| `StoreInspection` | `run-describe` and the export (§5.8); `holds_any_text_unit`, which tells a seed-only build without a registry that the index is empty; `read_report_coverage`, what of the stored text no community report covers, for the build record (§4.6) | `run-describe` and the export refuse the namespace; a full build's visualization export (`graph.visualization.export_data`) skips with a warning; that build asks to be confirmed; the record says nothing of the coverage, so `auto` keeps `global` and no `global` answer names what it left out |
| `SchemaAnnotationStore` | applying a schema edit's annotations in place (both indexers) | only a reset applies them |

The application passes each caller the port it uses (the summary-tree stage
a `SummaryTreeStore`, the extraction store an `ExtractionRecordStore`), so a
method's contract is in its port's docstring. Run the conformance suites
(`tests/integration/test_vector_store_conformance.py`,
`test_summary_tree_conformance.py`) on it without editing them: an
`ExtraBackend` (`tests/fixtures/store_backends.py`) names the backend and
builds the `Providers` its stores and retrievers come from, and
`UKR_TEST_BACKEND=<module>:<attribute>` adds it to the suites' backends
(`tests/fixtures/toy_vector_backend.py` registers the smallest one):

```bash
PYTHONPATH=/path/to/my_backend_project \
UKR_TEST_BACKEND=my_backend.conformance:BACKEND \
  uv run pytest tests/integration/test_vector_store_conformance.py \
  tests/integration/test_summary_tree_conformance.py -k my-backend
```

The module must be importable from the repository root (`PYTHONPATH`, or
the package installed in the environment), and `-k` takes the
`ExtraBackend.name` (it is the backend's test id: `test_...[my-backend]`).
Each test skips only on the methods it reads: one of them left at its
port's "cannot" default skips it, naming the method by its port
(`my-backend leaves VectorIndexer.find_documents at its default`), as that
is a capability the backend lacks (the table above). A default that derives
its answer from methods the backend overrides is no "cannot" default
(`holds_any_item` from `read_schema_annotations`) and runs its tests. So a
method it overrides runs every test that reads it, which states that
method's contract, and a wrong store fails it, whatever it leaves at its
defaults beside it; a port it overrides no method of skips its suite,
naming the port (`my-backend leaves SummaryTreeStore at its defaults`).
`BROKEN_TOY_BACKEND` in `tests/fixtures/toy_vector_backend.py`, wrong on
purpose, fails them (`tests/integration/test_toy_vector_backend.py` checks
that too). A test needing a
capability the backend does not declare (`ExtraBackend.capabilities`)
skips too: `RETRIEVERS` (the harness builds its retrievers) or
`INDEX_ADMIN` (OpenSearch-protocol internals: aliases, mappings,
`opensearch_client`, which an `OpenSearchIndexer` on another engine has).
The smallest backend (`tests/fixtures/toy_vector_backend.py`) runs both
suites with no failure and every test skipped
(`tests/integration/test_toy_vector_backend.py` checks it). Pin its method
shapes to each port it implements as `tests/unit/test_fake_port_signatures.py`
pins the packaged stores.

**Errors from a custom backend** are classified by type, never by message
(§8.1): raise a `ConnectionError` or `ConfigurationError` subclass (the typed
store errors in `shared/exceptions.py`) to fail the query; any other
exception degrades only the section that raised it.

**Protocols, not base classes.** The model-factory and doc-status ports are
`runtime_checkable` `Protocol`s, so a custom class only needs the right method
shapes:

```python
from unified_kg_rag import GraphRAGChain, RetryPolicy

class MyLLMFactory:                       # structurally an LLMFactoryPort
    def get_model(self, model_id, **kwargs): ...   # returns a LangChain chat model
    def get_model_info(self, model_id): ...        # returns a LanguageModelInfo
    # Optional hooks (defaults: adapters.llm.retry.looks_transient /
    # looks_like_item_error; no query-chain retry without transient_retry):
    def is_transient_error(self, exc): ...         # retry this error?
    def is_item_error(self, exc): ...              # the document's own error?
                                                   # (an embedding factory too)
    transient_retry = RetryPolicy()                # query-chain retry policy
    # A client that retries whole calls itself: retry only streams, on
    # the errors it did not retry.
    def is_stream_transient_error(self, exc): ...
    # The id a model is invoked and its usage recorded by (default model_id),
    # and the prompt-cache TTL of query chains (default the provider's):
    def resolved_model_id(self, model_id): ...
    query_prompt_cache_ttl = "1h"
    # The prompt-cache checkpoint a caching model's system prompt gets
    # (default none):
    def prompt_cache_marker(self, llm): return "cache_point"
    # The client's timeout of one request (default 300 s for ingestion calls):
    def request_timeout_seconds(self, purpose): ...

chain = GraphRAGChain(config=cfg, model_factory=MyLLMFactory())
```

<a id="usage-handler-import"></a>
Attach `UsageCallbackHandler(model_id, role=...)` to the models it returns,
first, as the package's factories do: without it their calls count in no
usage record, query limit or run budget, and the first chain built on one
logs a WARNING saying so. The root does not export the handler or
`with_callback`, so this is the one internal import a plugin makes, from
these two module paths:

```python
from unified_kg_rag import ModelPurpose
from unified_kg_rag.adapters.llm.langchain import with_callback
from unified_kg_rag.adapters.observability.usage_callback import UsageCallbackHandler

class MyLLMFactory:
    def get_model(self, model_id, **kwargs):
        purpose = ModelPurpose(kwargs.get("model_purpose", ModelPurpose.QUERY))
        handler = UsageCallbackHandler(model_id, role=purpose.value)
        return MyChatModel(model=model_id, callbacks=with_callback(None, handler, first=True))
```

`role` is the purpose's value (`query`, `ingestion` or `evaluation`).
`with_callback` puts the handler ahead of any other callbacks you pass
(a list or a LangChain callback manager, which it copies).

A factory must keep the `**kwargs` catch-all and ignore keys it does not
understand: callers pass framework arguments such as
`model_purpose=ModelPurpose.INGESTION` (the per-path policy: response cache,
ingestion effort, query retry), and a strict signature raises `TypeError` on
the first one.

**One bundle, every component.** `Providers` (`adapters/providers.py`) holds
the boto3 session, the model and token-counter providers and the store and
registry builders; `application/bootstrap.py` (`build_providers`) is the
composition root. Each orchestrator builds or receives one bundle and passes
it to everything it constructs (the chain's prompts, strategies, reranker,
token managers and retrievers; the pipeline's stages and indexers; the
evaluation judges, which reuse the chain's bundle by default).

```python
providers = Providers(
    cfg,
    llm_factory=MyLLMFactory(),
    embedding_factory=MyEmbeddingFactory(),
    # Reranking is on by default (providers.rerank.kind: bedrock) and would
    # otherwise call Bedrock; pass a factory or set providers.rerank.kind: none.
    rerank_factory=MyRerankFactory(),
    token_counter_factory=lambda model_id, **_: MyTokenCounter(model_id),
)
chain = GraphRAGChain(config=cfg, providers=providers)
pipeline = DataIngestionPipeline(cfg, pipeline_config, providers=providers)
```

- Orchestrator arguments (`retriever_builders=`, `doc_status=`,
  `vector_indexer=` / `graph_indexer=`, `GraphRAGChain(model_factory=...)`)
  are shorthand for a bundle built with them; passing one together with
  `providers=` raises `InvalidArgumentError` (a `ValueError`).
- Anything not supplied is built lazily by the configured kind's builder (the
  model factories at most once per bundle); a component built without a bundle
  builds a default one. There is deliberately no DI container: the bundle
  covers exactly what the framework consumes.
- Conversation memory belongs to the chain and keys each conversation by index
  namespace, `user_id` and `conversation_id`; pass one `MemoryManager(cfg)` as
  `memory_manager=` to share history across chains.

**Provider registry.** `adapters/provider_registry.py` maps
`(ProviderRole, kind)` to a builder that receives the bundle; a new kind needs
no edit to the bundle, the config model or any call site:

```python
from unified_kg_rag import ProviderRole, register_provider

@register_provider(ProviderRole.LLM, "my_server")
def _build(providers):
    return MyServerFactory(providers.config)

# A non-Bedrock LLM kind also needs a token-counter builder of the same kind:
# it returns a callable that builds a TokenCounterPort for a model id.
@register_provider(ProviderRole.TOKEN_COUNTER, "my_server")
def _build_counter(providers):
    return lambda model_id, **_: MyTokenCounter(model_id)
```

`providers.llm.kind: my_server` then selects it, with `models.default` set
(a non-Bedrock LLM kind has no default model id, so the config is refused
without it; `models.roles` overrides it per role). A kind that connects to a
server declares its setting (`endpoint=("<config key>", "<env var>")`), and
one that imports an optional package declares it
(`requires=("<module>", "<how to install it>")`): the CLIs refuse an unset
endpoint or a missing package at start-up (exit 2). `backend: local` is a config
preset (`domain/models/provider_config.py`), not a code path: it fills in
`providers`, `aws.neptune`, `aws.opensearch` and the context budget only
where the config leaves them unset.

**Reference implementations.** The in-memory fakes of `tests/fixtures/fakes/`
implement the indexer ports and run the whole pipeline
(`tests/integration/test_ingestion_stages.py`): the starting point for a
custom store. The embedded SQLite stores show the two ways to add a backend:
the vector store (`adapters/local/search_engine/`) implements the OpenSearch
client calls (`SearchEngineClient`), so the unchanged OpenSearch indexer and
retriever run on it; Gremlin cannot be emulated that way, so the graph store
is its own `GraphIndexer` (`SQLiteGraphIndexer`) plus a
`GraphExpansionRetriever` subclass implementing only the traversal and,
for the PageRank of §6.4, `_edges_within` (optional: without it the
strategies read the edges from the relationships index).

### Deliberate Design Boundaries

Two boundaries are intentional:

- **`SearchQuery` carries adapter vocabulary (index and label prefixes).** A
  prefix names a logical collection each store pairing maps to its own storage
  (the embedded SQLite stores reuse them). The boundaries that matter, the
  indexer and model-factory ports, are abstracted and injected; a
  backend-neutral query model would be a large, risky churn that only a
  backend unable to map named collections would justify.
- **One physical OpenSearch index per namespace and artifact type.** Fine
  for a handful of tenants; tens of thousands of namespaces multiply the shard
  count. The scale-out fix (one index per artifact type with an enforced
  tenant field and routing) changes the index, search and delete paths and is
  deferred. Metadata filters are relevance filters, not access control:
  isolation comes from separate namespaces
  ([runbook](../operations.md#query-access-and-tenant-isolation)).

---
