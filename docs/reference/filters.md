# Filters

`--filters key:value ...` (or `RAGInput.filters`) narrows what retrieval ranks;
a pair without a key, a `:` or a value, a key given twice and a key no index the
strategy reads declares are usage errors (exit 2). A list (any of its values)
or a range goes in `--filters-json`, one JSON object as `RAGInput.filters`
takes it (`'{"start_date": {"gte": "2022-07-01"}, "category": ["a", "b"]}'`),
checked the same way; with `--filters`, each key in one of the two.
Filters compile to `term`/`terms`/`range` clauses on OpenSearch and the
embedded engine, `has` steps on Neptune and Gremlin Server, and one vertex
predicate on the SQLite graph; every store answers a filter alike. How to use them in a query:
[Querying: Filters](../guides/query.md#filters). Filters are not an
access-control boundary:
[Scopes and namespaces](../concepts/scopes-and-namespaces.md#not-an-access-control-boundary).

## Filterable fields

Each store accepts the fields its indexer writes:

| Store | Filterable fields |
|---|---|
| Text units | `id`, `community_ids`, `n_tokens`, `attr_<key>`, `attributes.filters.<key>` |
| Entities | `id`, `name` (`name.keyword`), `type`, `rank`, `confidence`, `text_unit_ids`, `in_schema`, `type_iri`, `iri`, `source_kinds`, `attr_<key>`, `attributes.<path>` |
| Relationships | `id`, `source_id`, `target_id`, `weight`, `rank`, `text_unit_ids`, `in_schema`, `predicate_iri`, `source_kinds`, `attr_<key>`, `attributes.filters.<key>` |
| Claims | `id`, `subject_id`, `object_id`, `type`, `status`, `start_date`, `end_date`, `text_unit_ids`, `attr_<key>`, `attributes.filters.<key>` |
| Community reports | `id`, `community_id`, `rank`, `rating`, `text_unit_ids`, `document_ids`, `level`, `depth`, `min_cut_depth`, `max_cut_depth`, `parent_community_id`, `child_community_ids`, `attr_<key>`, `attributes.filters.<key>` |
| Summary nodes (the `tree` strategy) | `id`, `level`, `text_unit_ids`, `child_ids`, `n_leaves`, `n_tokens`, `lineage_complete`, `language`, `partition`, `attr_<key>`, `attributes.filters.<key>` |
| Graph entity vertices (Neptune, SQLite) | `id`, `name` (`name.keyword`), `type`, `rank`, `confidence`, `text_unit_ids`, `community_ids`, `in_schema`, `type_iri`, `iri`, `source_kinds`, `attributes.<key>` |

`name` matches an entity's whole name exactly, on every store (the entities
index's `name.keyword`; `name:Acme` matches neither `acme` nor `Acme Corp`).
A filter on analyzed text (`text`, `translated_text_<language>`,
`description`, `source_name`, `target_name`, `subject_name`, `object_name`,
`source_text`, `summary`, `full_content`) raises `InvalidFilterError`: a term
matched single analyzed tokens on OpenSearch and the whole text on a graph.
Put the words in the query instead.

`attr_<key>` is entry `<key>` of a document's `filters` metadata on every
store (an item from several documents carries all their values).
`attributes.<key>` is an item's own attribute (an entity's extracted
`role`): the entities index and the graph's entity vertices (which store it
as the `attr_<key>` property) apply it alike, strictly. A graph holds no
document metadata and no nested attribute path (`attributes.<key>.<sub>`).

## Path filters

Ingestion stamps two document filters on every document from its path
relative to the corpus root (POSIX `/`; an `insert_documents` id is that
path): `file`, the path itself, and `folder`, each folder that holds it,
outermost first (`contracts/2024/acme.txt` has `file`
`contracts/2024/acme.txt` and `folder` `["contracts", "contracts/2024"]`; a
document at the root has no `folder`). They are document filters like any
other, so `attr_file` and `attr_folder` apply wherever an `attr_<key>`
does, on every store: `attr_folder:contracts` matches
every document at any depth below `contracts/`, and a list of values
(`--filters-json '{"attr_file": ["a.txt", "b.txt"]}'`) any of them. Their
keys are lowercase and an `attr_<key>` matches its key case-sensitively, so
`attr_File` matches nothing; a bare `File` or `FOLDER` is refused with the
hint `attr_file` or `attr_folder`. A key a
document's own filters give (`InputDocument.filters`, or a pre-parsed
document's `filters` metadata) keeps its value, in NFC as a stamped one. A
seed graph's items carry their seed graph's filters instead, so a path
filter leaves them out.

Every document filter's text value is stored in NFC (the stamped ones, a
document's own, in a list too, and a seed graph's), and a query's `attr_<key>` and
`attributes.filters.<key>` values match their NFC form too, so a folder or
category name the file system or a metadata file gave decomposed (NFD Hangul
from macOS or an archive tool) matches the name as typed. So is a key: a
document's own and a seed graph's are stored in NFC, and a query's
`attr_<key>` is read in NFC. Two keys that compose to one (one key given
composed and decomposed, or in two decomposed spellings) are refused on every
side, since one value would replace the other: in a query (exit 2,
`invalid_filter`), in a seed graph's `filters` (at config load), in
`InputDocument.filters` (an invalid document, as a malformed key is), and
in a pre-parsed document's `filters` metadata, whose file is then not loaded
(a WARNING names it; the run counts it as a failed file, and an incremental
run keeps what it indexed before).

One rule makes a document filter key on every side: read in NFC, it is 1 to
128 letters of any script with their combining marks (a Devanagari or Thai
vowel sign, an Arabic haraka), digits, `_` and `-`, not starting with a mark.
A key is one field name segment of the stores (`attr_<key>`), so a `.`, which
an index reads as an object path, a space and any other sign are refused on
the same four sides as the duplicate pair. `seed_graph` is reserved: every item of a seed
graph carries it ([Seed graphs](../guides/seed-graphs.md)), so a document's
own filters and a seed graph's `filters` cannot give it, and a query names it
(`attr_seed_graph`) to keep what a seed states.

A value is a string, a number or a boolean, or, in a document's own filters, a
list of them. A pre-parsed document may also give `null`, which matches no
filter, and a list in a list. An object is refused at any depth: a filter's
field has one type in an index, and the first object would set it for every
document. A pre-parsed document that gives one is not loaded, as with a refused
key, nor is one that gives a number that is not finite (`NaN`) or text that is
not valid Unicode (half of an escaped `\ud83d\ude00` pair).

A document indexed
before 0.5.0 with a decomposed key or value of its own filters matches it
only until it is stored composed: the next incremental run reads it as
changed (its stored filters are part of its content hash) and re-stamps its
items from the stored extractions, with no model call; a rebuild does too,
and a seed graph whose filters change re-imports once. A `:` in a name is kept (`notes 10:30.txt`, `a:b.txt`), and a
corpus folder named like a drive (`x:/y.txt`, as an archive of a Windows
drive unpacks) is a folder: the corpus walk found it under the root, and
its citations, `run-describe` and `kg_get_chunks` name that path too (the
walk marks its text units so; a document's own path of that shape is not
named, even when its own `filters.file` equals it). A
path recorded for a document instead (a pre-parsed document that names
where it lived, an `InputDocument.id`) that is absolute, starts with a
Windows drive (`C:`, `C:/x`) or a URL scheme (`s3://`), or climbs out with
`..` is not under the corpus root, so its document gets no path filters and
matches no path filter; ingestion names such documents in a WARNING, and
the rest of the namespace keeps its path filters.

A namespace built before ingestion stamped them (its build record names no
`document_filter_keys`), or indexed incrementally since such a build, holds
documents without them: a query with `attr_file` or `attr_folder` (or their
`attributes.filters.<key>` form), and `kg_get_chunks` with one, is refused
there (`InvalidFilterError`, exit 2) until a run with
`indexing.reset: true` rebuilds it.

## Values, case and dates

Entity and claim `type` and claim `status` are stored lowercase (a claim's
`status` is one of `true`, `false`, `suspected`, `disputed` and `unknown`), and a
filter value of theirs matches its lowercase form (`str.lower`) as well as
itself: `type:PERSON` matches `person`, and a type a caller wrote to a store
itself as given. Relationships
take no `type` filter: the relationships index stores their type (as the
graph labels the edge, `RELATED_TO` when untyped) for the context line
`Relationship: A -[TYPE]-> B`, but a `type` filter is an entity or claim
type and leaves relationships unfiltered. `in_schema`, `type_iri` and `predicate_iri` are the
[extraction schema](../guides/extraction-schema.md#what-is-stored) annotations; `iri` and
`source_kinds` (`document`, `seed_graph`) come from
[seed graphs](../guides/seed-graphs.md#retrieval). A range filter takes `{"gte": ..., "lte": ...}`.

**Dates.** `attr_<key>`, `attributes.filters.<key>` and the
claim dates are keywords, a date-like value too, so a range on them
compares strings, which orders ISO dates (`YYYY-MM-DD`) correctly. A claim
date that reads as a calendar date (`2024-01-15`, `2024-1-5`,
`January 15th, 2024`, `Sept. 3, 2024`) is stored as `YYYY-MM-DD`, and a
coarser period as its first day in `start_date` and as its last day in
`end_date` (as the claim prompt asks: `YYYY-12-31` for the end of a
year): an ISO week (`2024-W03`) as its Monday or Sunday (an ISO week
with its weekday, `2024-W03-2`, as that day), a quarter (`Q3 2022`) as
2022-07-01 or 2022-09-30, a month (`March 2024`, `2024-03`) as
2024-03-01 or 2024-03-31 and a year (`2024`) as 2024-01-01 or
2024-12-31. So a `start_date` of `{"gte": "2022-07-01", "lte":
"2022-09-30"}` matches `Q3 2022` but `{"gte": "2022-08-01"}` does not,
and an `end_date` of `{"lte": "2024-06-30"}` does not match "until
2024". Any other value (`10/08/2024`, whose day and month order is
unknown, or `early 2024`) is stored as written and compares as text, so
only an exact filter matches it meaningfully: a range can match it
falsely (`10/08/2024` sorts before every ISO date, so `{"lte":
"2000-01-01"}` matches it). An unknown date (`UNKNOWN`, `TBD`,
`present`) is not stored, so it matches no filter, a range included.

**Value typing.** Boolean and numeric fields take their type's values: `in_schema` a
boolean; `rank`, `confidence`, `weight` and `rating` a number; `n_tokens`,
`level`, `depth`, `min_cut_depth` and `max_cut_depth` an integer. A string for one of them
(every `--filters` and `set-filter` value is one, and a dataset or
`RAGInput.filters` may hold one) is converted before the search, in a list
and in range bounds too, so every store matches it as it matches the typed
value: `in_schema:false` is `False` (a boolean takes `true`/`false`,
`1`/`0` or `yes`/`no`, in any case) and `rank:2` is `2`. A string its
type cannot take (`in_schema:maybe`, `rank:high`, `level:1.5`) raises
`InvalidFilterError` (a usage error, exit 2, on the command line), and so
does a typed value of another type: a number for a boolean field
(`in_schema: 1`), a boolean for a numeric one (`rank: true`) or a
fractional number for an integer one (`level: 2.5`; `2.0` is `2`). The
values of every other field are matched as given, `attr_<key>` and
`attributes.<path>` included. A number or boolean document filter value
(`attr_<key>`, `attributes.filters.<key>`) is a keyword too, held as its
JSON text, on OpenSearch and the embedded engine alike: `attr_year:2023`
and `{"attr_year": 2023}` match a document's `2023`, a `2.0` matches `2.0`
or `"2.0"` (not `2`), `true` matches `true` or `"true"`, and a range compares
text (`{"gte": "10"}` matches `9`). A document's value of another type than
an earlier one's (`"draft"` after `2023`) is stored either way. On an
OpenSearch index an earlier release built, a field mapped then by its first
number or boolean keeps that type until `indexing.reset: true` (a warning
names it). So does one mapped as an object, by a pre-parsed document whose
value was one (0.4.0 and earlier loaded it): that index refuses every string,
number and boolean of the key, so an incremental run whose documents give one
stops before any model call.

## Per-strategy applicability

A filter applies only to the stores that declare its field
(`type:person` leaves text units unfiltered). `community_ids` lists the
communities of a text unit or an entity vertex; a community report states
its own as `community_id`, so `community_ids` leaves the reports
unfiltered: filter reports by `community_id`. A strategy that reads the summary tree
(`simple`, `tree`) instead leaves the summaries out under a key the text
units declare and the summary nodes do not (`community_ids`,
`source_kinds`): a summary is written from text units the filter may keep
out. A key no store the
selected strategy reads declares (e.g. `category`, or `type` with `naive`
or `global`) raises `InvalidFilterError`, listing the filterable keys
(`unified_kg_rag/domain/retrieval/filters.py`). `naive` reads text
units; `hybrid` and `mix` entities, relationships and text units (and
Neptune with `search.lightrag_search.enable_graph_expansion`); `local` and
`drift` every index the pipeline builds and Neptune; `global` community
reports (and text units with `search.global_search.text_unit_slots`,
scoped to the selected reports' communities); `simple` every index the
pipeline builds. `global` refuses the keys it scopes its own searches by:
`depth`, `min_cut_depth` and `max_cut_depth` (with
`search.global_search.use_dynamic_selection`, `depth` and
`community_id`), and `community_ids` with `text_unit_slots`. `id`,
`source_id` and `target_id` narrow what `local`, `drift`, `mix` and
`hybrid` fetch by id or walk to (only artifacts with a listed value come
back); a range on them is refused with every strategy (`naive` and
`global` too, which do not scope them, so a filter is valid whatever the
strategy), as is an empty list of values on any key. `auto` routes
only among the strategies it may route to that apply every key (with the
default set, `type:person` leaves `local` and `mix`) and refuses the
filters, before routing, only when none does. Neptune filters entity
vertices only. `structured` reads entities, relationships and text units
and the graph ([below](#structured-queries)); it refuses the keys its
fallback strategy refuses.

## OpenSearch strictness

- OpenSearch applies `attr_<key>` and `attributes.<path>` strictly
  (fail-closed): an item without the attribute is excluded. Relationships,
  claims and community reports carry the filter values of their text units'
  documents, so each matches when one of them does. A vector or hybrid search
  skips an index none of whose documents carry the attribute (OpenSearch 2.13
  rejects a kNN filter on a field the index does not map).
- A document's removal clears its filter values from the entities,
  relationships and claims that outlive it: a key no remaining document
  gives is stored as null, which matches no filter.

## Graph expansion

`attr_<key>` and `attributes.filters.<key>` name document attributes. A
graph store holds none, so graph expansion keeps an expanded entity (the
seeds aside) only when its entities-index document, which carries the
filters of every document the entity comes from, passes them; under two or
more keys, one of its text units (one document's) must also pass them all.
It must also be reached from a seed, within `max_hops`, over relationships
that pass the filter (an edge only excluded documents state is not
walked), and its `Path:` follows those relationships: the walk runs over
the relationships index, one hop at a time, so it is cut after these
checks and it passes through entities a vertex filter (`type`) leaves out
of the results. Without that index
(`indexing.opensearch.build_relationship_vector_index: false`, or the
index missing at query time, logged as a WARNING) the graph is walked and
the entities-index check alone decides.

Under a filter on text units, local and mix also fill their chunk quota
with the entity-linked chunks that pass, not the top-ranked ones only.

Other `attributes.<path>` keys name an item's own attributes. The graph
applies a top-level one (`attributes.role`) to its entity vertices, as the
entities index does; a graph walk's entities, LightRAG's seeds included
(`local`'s and `drift`'s were found under the filters), are checked
against the entities index for the keys entity vertices do not store (a
nested `attributes.<key>.<sub>`, `name.keyword`). The check sees what the
walk kept after its own per-hop and `top_k` cuts, so a passing neighbour
ranked below them is not reached. Every key is strict on every store.

## Structured queries

`structured` applies the caller's filters to every entity a plan binds:
`type`, `source_kinds`, `rank`, the schema annotations, `attributes.<key>`
and the other entity vertex keys in the graph store, as graph expansion
does, `source_kinds` also to every edge of the walk (an
edge without the property is a document edge), and `id` as the entities
allowed. A hop's intermediate entities are not filtered unless the plan
returns its path. The keys the graph cannot apply (`attr_<key>` and
`attributes.filters.<key>` as document filters, `name.keyword`, a nested
`attributes.<path>`) make the store return the matches (at most
`search.structured.max_scan_rows`), which are checked as graph expansion's
entities are: each bound entity against the entities index (under two or
more document keys, through a text unit that passes them all), and a
returned path's edges against the relationships index when it is built.
Counts are then computed in code and marked truncated past the cap. The
names a plan mentions are linked by an entity search under the filters, and
the passages are fetched under them.
