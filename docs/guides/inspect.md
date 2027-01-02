# Inspect and export a namespace

> 🇰🇷 한국어 문서 안내: [docs/index.ko.md](../index.ko.md)
> (this page is in English only)

`run-describe` reports what an index namespace holds and, with
`--output-path`, writes its graph to a file. It reads the stores only: no
model is called. From Python the same are `describe_namespace` and
`export_graph`.

```bash
# What the default namespace (or the config's namespace) holds
run-describe --config-path config.yaml

# Another namespace, as one JSON document
run-describe --config-path config.yaml --namespace tenant_a --output-format json

# Export its graph as GraphML (Gephi, Cytoscape, networkx) or JSON Lines
run-describe --config-path config.yaml --namespace tenant_a --output-path graph.graphml --export-format graphml
run-describe --config-path config.yaml --namespace tenant_a --output-path graph.jsonl --max-items 10000
```

`--documents failed,quarantined` (any of `failed`, `quarantined`,
`pending`, `processed`) also lists the doc-status registry's documents of
those statuses: file, status, `error_info`, failure, retry and attempt
counts, and the pipeline id and time of the run that recorded them (needs
`providers.doc_status.enabled`).

An existing `--output-path` file is refused unless `--force`, and the
`--config-path` file and the schema file the config loads are refused
always; `export_graph` replaces an existing file only with
`overwrite=True`.

Every flag: [CLI Reference](../reference/cli.md#run-describe).

## What a description holds

- **Methodologies and strategies.** The methodologies the namespace holds,
  read from the build record the last ingestion run wrote, the search
  strategies they serve and those `auto` may route to: what
  [methodology profiles](../concepts/overview.md#methodology-profiles)
  check before a query. A namespace written before build records named
  their artifacts, or without a record (`build_record: missing`: a store
  rejected it; the next ingestion run writes it), reads as what a run of
  the config builds (`artifacts_from: config`).
- **Indices.** Each index (text units, entities, relationships, claims,
  community reports, summary nodes): its alias, the live index behind it,
  how many items it holds and the embedding model and dimension its
  vectors were made with.
- **Community reports.** How many the namespace holds, and the text units
  and documents none of them covers, which
  [`global` does not see](../concepts/retrieval.md#what-global-does-not-see)
  (`report_coverage`), printed as `Community reports: 8, none of which
  covers 3 text unit(s) of 3 document(s): global search does not see them`.
  With none at all, `auto` leaves `global` out. The counts are the build
  record's: one an earlier version wrote holds none (`null`, no such line)
  until a run writes it again.
- **Build record.** The last run that wrote the namespace: pipeline id,
  `full` or `incremental`, when, how many documents, the extraction
  fingerprint and settings, the community counters and the report coverage.
- **Rebuild due.** Why the namespace is due for a rebuild under the config
  (`rebuild`: stale communities, reports or summaries for a run with
  `indexing.reset: true`; changed extraction settings or a methodology it
  lacks for the next run), printed as `Rebuild due (...)` lines
  ([Incremental indexing: Rebuild due](./incremental.md#rebuild-due)).
- **Registry.** With the doc-status registry on, its records of the
  namespace by status (`processed`, `failed`, `quarantined`, ...). A
  registry the caller cannot read (no table, or no access to it, as the
  deployed query task has none) is reported unavailable, with the reason
  (`registry_unavailable`), and the rest is still described.

A namespace that holds no index exits 2 with the error on stderr (a
mistyped `--namespace`, say), which lists the namespaces the store holds, as
`run-rag` does, unless the registry holds records of it: a
first build that failed is still described (`exists: false`), so
`--documents failed,pending` lists how far it got; exporting it exits 2.
Describing creates no store file where nothing was ingested.

## Look up an entity

`--entity` looks up one entity instead of describing the namespace, and
`--max-hops` walks its neighbours: the records the MCP server's
`kg_get_entity` and `kg_neighbors` tools return
([MCP server](./mcp.md#tools)), read the same way, with no model call.

```bash
# The entities named "Acme Robotics" (by id, else the exact name, else the
# closest names)
run-describe --config-path config.yaml --namespace tenant_a --entity "Acme Robotics"

# The entities within one hop of it and the relationships among them
run-describe --config-path config.yaml --namespace tenant_a --entity "Acme Robotics" --max-hops 1 --output-format json
```

The value is tried as an entity id first, then as a name. `--limit` caps the
entities printed (default 5) or, with `--max-hops`, the neighbours (default
20); both and `--max-hops` are bounded by the `mcp` section (`mcp.max_top_k`,
`mcp.max_neighbors`, `mcp.max_hops`), and a value past one exits 2. The JSON
document is the tool's result: `match` (`id`, `name`, `search` or `none`),
`records` (`kind`, `name`, `type`, `text`, `entities`, `documents`, and a
neighbour's `attributes.hops`), with `--max-hops` the start `entity` and
`neighbors_capped`/`relationships_capped`.

## Exported graph

The export streams the vector store's items a page at a time; `--max-items`
caps each kind. Its memory grows with the namespace only by the map of text
unit ids to documents it keeps to name each item's documents, and the graph
census below holds one page of the graph store (plus, on Neptune, the list
of ids it pages through).
The export's `counts`, `truncated` and `missing` (in `run-describe
--output-format json`'s `export`) name the kinds as its records do (`text`,
`entity`, ...); `indices[].kind` names an index (`text_units`, `entities`,
`community_reports`, `summary_nodes`, ...).

- **JSON Lines** (`jsonl`, the default): one object per line, `kind`
  `text` (a text unit), `entity`, `relationship`, `community` (its report:
  level, parent and child communities, title, summary), `claim` or
  `summary` (a RAPTOR summary node: level, children, the text units it
  summarizes), with every stored field but the vectors, plus `documents`:
  the documents of the text units the item cites. `--include-text` adds the
  text units' text.
- **GraphML** (`graphml`): the entities as nodes and the relationships as
  edges, the communities as nodes (`kind: community`) linked to their
  parent by `parent_of` edges; type, description, rank, weight, IRIs, text
  unit ids and documents as attributes (lists as JSON strings). A control
  character XML 1.0 does not allow (a form feed from a PDF's page break, for
  example) is written as U+FFFD, so the file always parses.
- **N-Quads** (`nquads`): the entities and relationships as RDF statements
  (an entity's `rdf:type`, `rdfs:label` for its name and `rdfs:comment` for
  its description; a relationship as `source predicate target`), each in
  the named graph of every document whose text units state it, so the
  provenance is a graph name a SPARQL `GRAPH` pattern queries; a statement
  stated by several documents is written once per document, and one no
  document states (a seed graph's) in the default graph. The default graph
  also labels each document graph with its path. Stored IRIs with a scheme
  are kept (`iri`, `type_iri`, `predicate_iri`); the others, a value without
  one (a seed's internal id) included, are minted as
  `urn:ukr:<namespace>:entity:<id>`, `type:<type>`, `relation:<type>` and
  `document:<path>` (percent-encoded). Communities, claims and summary
  nodes are not written. The file reads back as a `kind: rdf` seed graph
  ([Seed graph formats](../reference/seed-graph-formats.md)) with the same
  entities and relationships, by id (from the names) and type; a type the
  schema gives no IRI comes back in `UPPER_SNAKE` (`organization` reads as
  `ORGANIZATION`), and a relationship's description is not stated in RDF.

Every format reads the graph store too: the export's `graph` (in the
`--output-format json` document, under `export`) is a census of its entity
vertices and the relationship edges between them, each with its `count`,
`by_type` (an entity's type, an edge's label) and SHA-256 digests of the
ids in id order with their types (`digest`), their stored ranks
(`rank_digest`), the text units they cite (`provenance_digest`), their
descriptions (`description_digest`) and, for the edges, their source,
target and weight (`topology_digest`; `null` for the vertices). A JSON
Lines export ends with it, as two records of kind `graph` (ids `vertices`
and `edges`). It is read through the graph store's port, which returns
only those fields (the same for the embedded SQLite store and Neptune).
Two stores of the same graph give the same census; a lost, extra or
duplicate vertex or edge (every stored copy is counted), or a changed
type, rank, provenance, description, endpoint or weight, does not, though
the vector store's copies are unchanged. Communities are compared through
their reports.

A sample export (`--max-items`) takes no census (`graph` is `null`): the
census reads the whole graph store. `graph` is also `null` for a graph
backend that cannot list its items. When the graph store cannot be read
(unreachable, access denied), the export is still written, from the vector
store, with `graph: null` and why in `graph_unavailable` (logged as a
WARNING), as a description is without the registry; comparing it with an
export that holds the census does not converge.

Provenance is what the stores hold: a text unit names its document
(`file_path`: a document given from memory by its id, a file by the path
it was ingested from), and every other item the text units it was
extracted from. Relationships come from the relationships index: with
`indexing.opensearch.build_relationship_vector_index: false` there is
none, and the export holds no relationships (logged as a WARNING).
