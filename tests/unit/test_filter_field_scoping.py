# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Caller filters apply only to the indices / vertex labels that declare the field.

Strategies forward ``SearchQuery.filters`` to every sub-query (entities, claims,
relationships, community reports, text units, fetch-by-id hops). A
``term``/``terms`` clause on a field an index does not map matches nothing, and
a Gremlin ``has(key, ...)`` drops every vertex lacking ``key``, so the
retrievers scope each key to the stores ``filter_schema`` declares it on, and
the chain rejects a key no store declares. All AWS-free: retrievers are built
via ``__new__`` with fake clients.
"""

from __future__ import annotations

import logging
import threading
from typing import Any

import pytest
from gremlin_python.process.graph_traversal import __
from gremlin_python.process.traversal import P

from unified_kg_rag.adapters.retrieval.base import scope_filters
from unified_kg_rag.adapters.retrievers.neptune_retriever import NeptuneRetriever
from unified_kg_rag.adapters.retrievers.opensearch_retriever import OpenSearchRetriever
from unified_kg_rag.adapters.storage.filter_schema import (
    TEXT_UNIT_KIND_FIELD,
    IndexLimits,
)
from unified_kg_rag.adapters.storage.neptune_codec import (
    NAME_KEY_PROPERTY,
    entity_properties,
)
from unified_kg_rag.adapters.storage.opensearch_indexer import OpenSearchIndexer
from unified_kg_rag.application.retrieval import filter_validation
from unified_kg_rag.application.retrieval.rag_chain import GraphRAGChain
from unified_kg_rag.domain.ingestion.report_references import FINDINGS_RECORD_IDS_FIELD
from unified_kg_rag.domain.models import (
    Claim,
    Config,
    Entity,
    Relationship,
    SearchQuery,
    SearchType,
    TextUnit,
)
from unified_kg_rag.domain.retrieval.filters import (
    FIELD_KINDS,
    GRAPH_ENTITY_FILTER_FIELDS,
    ITEM_FILTER_FIELDS,
    FieldKind,
    check_filter_values,
    field_kind,
    typed_filter_values,
)
from unified_kg_rag.shared import InvalidFilterError

pytestmark = pytest.mark.unit

# Fields an index maps that are no filter key.
UNDECLARED_MAPPED_FIELDS: dict[str, frozenset[str]] = {
    "text_units": frozenset({TEXT_UNIT_KIND_FIELD}),
    # Rendered in the relationship's context line, but no filter key (an
    # entity type's: ``ITEM_FILTER_FIELDS``).
    "relationships": frozenset({"type"}),
    # The digest a summary is reused by.
    "summary_nodes": frozenset({"input_key"}),
    # Analyzed text without an exact copy: ``name`` is an entity's exact
    # name, which leaves the reports unfiltered as ``type`` does. The ids a
    # report's findings cite, by which a re-key finds the reports to
    # repoint (repoint_report_findings), are no filter key either.
    "community_reports": frozenset({"name", FINDINGS_RECORD_IDS_FIELD}),
}


# --------------------------------------------------------------------------- #
# OpenSearch
# --------------------------------------------------------------------------- #


class _FakeOpenSearchClient:
    """Records every search body by index."""

    def __init__(self) -> None:
        self.searches: dict[str, dict[str, Any]] = {}

    async def asearch(self, index: str, body: dict[str, Any], **_: Any) -> dict:
        self.searches[index] = body
        return {"hits": {"hits": []}}


def _retriever(config: Config, client: _FakeOpenSearchClient) -> OpenSearchRetriever:
    inst = OpenSearchRetriever.__new__(OpenSearchRetriever)
    object.__setattr__(inst, "_config", config)
    object.__setattr__(inst, "_opensearch_config", config.indexing.opensearch)
    object.__setattr__(inst, "_max_size", config.indexing.opensearch.max_query_size)
    object.__setattr__(inst, "_settings_denied_logged", False)
    object.__setattr__(inst, "_window_cut_warned", set())
    object.__setattr__(
        inst,
        "_configured_limits",
        IndexLimits.of(config.indexing.opensearch.index_settings),
    )
    object.__setattr__(inst, "_index_limits", {})
    object.__setattr__(inst, "_field_mappings", inst._initialize_field_mappings())
    object.__setattr__(
        inst, "_index_filter_fields", inst._initialize_index_filter_fields()
    )
    object.__setattr__(inst, "_opensearch_client", client)
    return inst


def _prefixes(config: Config) -> dict[str, str]:
    o = config.indexing.opensearch
    return {
        "text_units": o.text_units_index_prefix,
        "entities": o.entities_index_prefix,
        "relationships": o.relationships_index_prefix,
        "claims": o.claims_index_prefix,
        "reports": o.community_reports_index_prefix,
    }


def _alias(retriever: OpenSearchRetriever, prefix: str) -> str:
    return retriever._get_name(prefix, None)


def _filter_clauses(body: dict[str, Any]) -> list[dict[str, Any]]:
    """The filter clauses of a lexical (``bool.filter``) or filter-only body."""
    query = body["query"]
    return query.get("bool", {}).get("filter", [])


def _filtered_fields(body: dict[str, Any]) -> set[str]:
    fields: set[str] = set()
    for clause in _filter_clauses(body):
        for kind in ("term", "terms", "range"):
            if kind in clause:
                fields |= set(clause[kind])
    return fields


async def _search_all(
    config: Config, filters: dict[str, Any]
) -> tuple[OpenSearchRetriever, _FakeOpenSearchClient]:
    client = _FakeOpenSearchClient()
    retriever = _retriever(config, client)
    await retriever.aretrieve(
        SearchQuery(
            query="supply terms",
            search_type=SearchType.LEXICAL,
            index_prefixes=list(_prefixes(config).values()),
            filters=filters,
        )
    )
    return retriever, client


class _CountingOpenSearchClient(_FakeOpenSearchClient):
    def __init__(self) -> None:
        super().__init__()
        self.requests = 0

    async def asearch(self, index: str, body: dict[str, Any], **kw: Any) -> dict:
        self.requests += 1
        return await super().asearch(index, body, **kw)


async def test_long_list_filters_are_sent_in_one_request(config: Config) -> None:
    # A terms query is one clause however many values it holds. Batching the
    # lists (and searching the cross product of the batches) sent 400
    # sequential requests for two 3,000-id filters, each ranked on its own.
    client = _CountingOpenSearchClient()
    retriever = _retriever(config, client)
    ids = [f"t{i}" for i in range(3000)]
    communities = [f"c{i}" for i in range(3000)]
    text_units = config.indexing.opensearch.text_units_index_prefix
    await retriever.aretrieve(
        SearchQuery(
            query="supply terms",
            search_type=SearchType.LEXICAL,
            index_prefixes=[text_units],
            filters={"id": ids, "community_ids": communities},
        )
    )
    assert client.requests == 1
    body = client.searches[_alias(retriever, text_units)]
    assert {"terms": {"id": ids}} in _filter_clauses(body)
    assert {"terms": {"community_ids": communities}} in _filter_clauses(body)


async def test_a_list_filter_beyond_max_terms_count_is_rejected(
    config: Config,
) -> None:
    client = _CountingOpenSearchClient()
    retriever = _retriever(config, client)
    with pytest.raises(InvalidFilterError, match="65537 values.*65536"):
        await retriever.aretrieve(
            SearchQuery(
                query="supply terms",
                search_type=SearchType.LEXICAL,
                filters={"id": [f"t{i}" for i in range(65537)]},
            )
        )
    assert client.requests == 0


@pytest.mark.parametrize("key", ["max_terms_count", "index.max_terms_count"])
async def test_max_terms_count_is_read_in_either_spelling(
    config: Config, key: str
) -> None:
    # OpenSearch takes "index.max_terms_count" as well; that spelling fell
    # back to the 65,536 default.
    config.indexing.opensearch.index_settings[key] = 10
    client = _CountingOpenSearchClient()
    retriever = _retriever(config, client)
    with pytest.raises(InvalidFilterError, match="11 values.*at most 10"):
        await retriever.aretrieve(
            SearchQuery(
                query="supply terms",
                search_type=SearchType.LEXICAL,
                filters={"id": [f"t{i}" for i in range(11)]},
            )
        )
    assert client.requests == 0


async def test_attribute_key_filters_only_attribute_bearing_indexes(
    config: Config,
) -> None:
    p = _prefixes(config)
    retriever, client = await _search_all(config, {"attr_category": "research"})

    def fields(name: str) -> set[str]:
        return _filtered_fields(client.searches[_alias(retriever, p[name])])

    # Relationships and claims carry their documents' filters too, so the
    # store applies the filter to them as well (it used to drop the key and
    # search them unfiltered).
    for name in ("text_units", "entities", "reports", "relationships", "claims"):
        assert fields(name) == {"attr_category"}, name


async def test_an_entity_attribute_key_filters_only_the_entities_index(
    config: Config,
) -> None:
    # Regression: every index declared the whole ``attributes.`` prefix, so
    # an entity's own attribute (``attributes.role``) emptied the text
    # units, relationships, claims and reports. Like ``type``, it applies
    # where it exists; document filters apply everywhere.
    p = _prefixes(config)
    retriever, client = await _search_all(config, {"attributes.role": "buyer"})

    def fields(name: str) -> set[str]:
        return _filtered_fields(client.searches[_alias(retriever, p[name])])

    assert fields("entities") == {"attributes.role"}
    for name in ("text_units", "relationships", "claims", "reports"):
        assert fields(name) == set(), name

    retriever, client = await _search_all(
        config, {"attributes.filters.category": "research"}
    )
    for name in ("text_units", "entities", "relationships", "claims", "reports"):
        assert fields(name) == {"attributes.filters.category"}, name


async def test_declared_key_filters_only_declaring_indexes(config: Config) -> None:
    # ``type`` is declared on entities and claims only.
    p = _prefixes(config)
    retriever, client = await _search_all(config, {"type": "PERSON"})

    for name in ("entities", "claims"):
        assert _filtered_fields(client.searches[_alias(retriever, p[name])]) == {"type"}
    for name in ("text_units", "relationships", "reports"):
        assert _filtered_fields(client.searches[_alias(retriever, p[name])]) == set()


async def test_fetch_by_id_keeps_ids_and_drops_inapplicable_caller_key(
    config: Config,
) -> None:
    p = _prefixes(config)
    client = _FakeOpenSearchClient()
    retriever = _retriever(config, client)

    await retriever.aretrieve(
        SearchQuery(
            query="",
            search_type=SearchType.LEXICAL,
            top_k=2,
            index_prefixes=[p["text_units"]],
            filters={"type": "PERSON", "id": ["tu-1", "tu-2"]},
        )
    )

    clauses = _filter_clauses(client.searches[_alias(retriever, p["text_units"])])
    assert clauses == [{"terms": {"id": ["tu-1", "tu-2"]}}]


def test_opensearch_filter_fields(config: Config) -> None:
    declared = _retriever(config, _FakeOpenSearchClient()).filter_fields()
    for key in (
        "id",
        "type",
        "status",
        "community_id",
        "name.keyword",
        "attr_anything",
        "attributes.source",
    ):
        assert declared.declares(key), key
    for key in ("entity_type", "category", "attributes"):
        assert not declared.declares(key), key


def test_schema_annotations_are_declared_and_relationships_take_no_type(
    config: Config,
) -> None:
    schema = ITEM_FILTER_FIELDS
    for key in ("in_schema", "type_iri"):
        assert schema["entities"].declares(key), key
        assert GRAPH_ENTITY_FILTER_FIELDS.declares(key), key
    for key in ("in_schema", "predicate_iri"):
        assert schema["relationships"].declares(key), key
    # A relationship's type is not an entity type: ``type: PERSON`` would
    # empty the relationships index under mix and hybrid.
    assert not schema["relationships"].declares("type")
    assert not schema["relationships"].declares("type_iri")
    assert not schema["entities"].declares("predicate_iri")
    for kind in ("text_units", "claims", "community_reports"):
        assert not schema[kind].declares("in_schema"), kind


def test_seed_graph_fields_are_declared_where_written(config: Config) -> None:
    schema = ITEM_FILTER_FIELDS
    for key in ("iri", "source_kinds"):
        assert schema["entities"].declares(key), key
        assert GRAPH_ENTITY_FILTER_FIELDS.declares(key), key
    assert schema["relationships"].declares("source_kinds")
    # An IRI is stated of an entity; a relationship's is its predicate_iri.
    assert not schema["relationships"].declares("iri")
    for kind in ("text_units", "claims", "community_reports"):
        assert not schema[kind].declares("source_kinds"), kind
    # A text unit's source_kind is mapped, but no filter key.
    assert not schema["text_units"].declares("source_kind")


def _indexer(config: Config) -> OpenSearchIndexer:
    indexer = OpenSearchIndexer.__new__(OpenSearchIndexer)
    object.__setattr__(indexer, "config", config)
    object.__setattr__(indexer, "opensearch_config", config.indexing.opensearch)
    object.__setattr__(indexer, "_embedding_dimension", 8)
    object.__setattr__(
        indexer,
        "target_language",
        config.processing.translation.target_language.value,
    )
    object.__setattr__(indexer, "analyzer", "standard")
    return indexer


def test_schema_matches_indexer_mappings(config: Config) -> None:
    """Declared fields == the non-vector fields (incl. multi-fields) mapped."""
    indexer = _indexer(config)
    mapping_funcs = {
        "text_units": indexer._get_text_units_mapping,
        "entities": indexer._get_entities_mapping,
        "relationships": indexer._get_relationships_mapping,
        "claims": indexer._get_claims_mapping,
        "community_reports": indexer._get_community_reports_mapping,
        "summary_nodes": indexer._get_summary_nodes_mapping,
    }
    schema = ITEM_FILTER_FIELDS
    assert set(mapping_funcs) == set(schema)
    assert set(UNDECLARED_MAPPED_FIELDS) <= set(schema)
    for kind, func in mapping_funcs.items():
        mapped: set[str] = set()
        for name, spec in func()["mappings"]["properties"].items():
            if spec.get("type") in {"knn_vector", "object"}:
                continue
            mapped.add(name)
            mapped |= {f"{name}.{sub}" for sub in spec.get("fields", {})}
        undeclared = UNDECLARED_MAPPED_FIELDS.get(kind, frozenset())
        assert undeclared <= mapped, kind
        # Analyzed text is mapped, and refused as a filter key.
        text = {f for f in mapped if field_kind(f) is FieldKind.TEXT}
        assert schema[kind].fields == mapped - undeclared - text, kind
        assert not any(schema[kind].declares(f) for f in text), kind
    entities = indexer._get_entities_mapping()["mappings"]["properties"]
    relationships = indexer._get_relationships_mapping()["mappings"]["properties"]
    units = indexer._get_text_units_mapping()["mappings"]["properties"]
    assert entities["iri"] == entities["source_kinds"] == {"type": "keyword"}
    assert relationships["source_kinds"] == {"type": "keyword"}
    assert units["source_kind"] == {"type": "keyword"}


def test_attribute_prefixes_match_documents_carrying_attributes(
    config: Config,
) -> None:
    """``attr_*`` / ``attributes.*`` are declared exactly where docs carry them."""
    indexer = _indexer(config)
    unit = TextUnit(
        id="tu-1",
        text="Vendor ships goods",
        attributes={"filters": {"category": "research"}},
    )
    doc = indexer._prepare_common_doc_properties(unit)
    assert {"attr_category", "attributes"} <= set(doc)
    schema = ITEM_FILTER_FIELDS
    attribute_kinds = {k for k, v in schema.items() if "attr_" in v.prefixes}
    # Documents built via _prepare_common_doc_properties, and relationships
    # and claims, which carry their document filters only.
    assert attribute_kinds == set(schema)
    rel = Relationship(
        id="r1",
        source_id="a",
        target_id="b",
        attributes={
            "filters": {"category": "research"},
            "text_unit_weights": {"tu-1": 1.0},
        },
    )
    claim = Claim(
        id="c1",
        subject_id="a",
        subject_name="A",
        object_name="",
        type="fact",
        attributes={"filters": {"category": "research"}},
    )
    for doc in (
        indexer._prepare_relationship_doc(rel, ([0.1],)),
        indexer._prepare_claim_doc(claim, ([0.1],)),
    ):
        assert doc["attr_category"] == "research"
        # Only the filters: per-unit maps would map one field per unit.
        assert doc["attributes"] == {"filters": {"category": "research"}}


# --------------------------------------------------------------------------- #
# Neptune
# --------------------------------------------------------------------------- #


def _neptune(config: Config) -> NeptuneRetriever:
    inst = NeptuneRetriever.__new__(NeptuneRetriever)
    object.__setattr__(inst, "_config", config)
    object.__setattr__(inst, "_neptune_config", config.indexing.neptune)
    return inst


def test_neptune_drops_key_the_label_does_not_declare() -> None:
    filters = NeptuneRetriever._scope_filters_to_label(
        "Entity-default", {"id": ["e1"], "type": "PERSON", "status": "open"}
    )
    assert filters == {"id": ["e1"], "type": ["PERSON", "person"]}


def _matches(vertex: dict[str, Any], steps: list[list[Any]]) -> bool:
    """Evaluate the filter steps ``_apply_filters`` emits against one vertex.

    Covers the subset used: ``has`` (value or ``P``), ``hasNot``, ``or`` and
    ``where`` over anonymous traversals.
    """

    def _sub(arg: Any) -> bool:
        return _matches(vertex, arg.step_instructions)

    for name, *args in steps:
        if name == "identity":
            continue
        if name == "has":
            key, want = args
            if key not in vertex:
                return False
            # A multi-valued property matches when any value does.
            values = vertex[key] if isinstance(vertex[key], list) else [vertex[key]]
            if isinstance(want, P) and want.operator == "within":
                ok = any(v in want.value for v in values)
            elif isinstance(want, P):
                assert want.operator == "gte", want.operator
                ok = any(v >= want.value for v in values)
            else:
                ok = want in values
            if not ok:
                return False
        elif name == "hasNot":
            if args[0] in vertex:
                return False
        elif name == "or":
            if not any(_sub(a) for a in args):
                return False
        elif name == "where":
            if not _sub(args[0]):
                return False
        else:  # pragma: no cover - guards the evaluator's coverage
            raise AssertionError(f"unsupported step {name}")
    return True


# Entity types are stored lowercase (the merge's vote).
_VERTICES = [
    {"id": "e1", "type": "person", "attr_role": "buyer"},
    {"id": "e2", "type": "person", "attr_role": "vendor"},
    {"id": "e3", "type": "organization"},
]


def _kept(filters: dict[str, Any]) -> list[str]:
    scoped = NeptuneRetriever._scope_filters_to_label("Entity-default", filters)
    traversal = NeptuneRetriever._apply_filters(__.identity(), scoped)
    steps = traversal.bytecode.step_instructions
    return [v["id"] for v in _VERTICES if _matches(v, steps)]


def test_neptune_entity_attribute_is_filtered_as_on_the_entities_index() -> None:
    # role is an LLM-extracted entity attribute, stored on the vertex as
    # attr_role and filtered as attributes.role (the entities index's key),
    # strictly: a vertex without it goes, as an entity document without it.
    assert _kept({"attributes.role": "buyer"}) == ["e1"]
    assert _kept({"attributes.role": ["buyer", "vendor"]}) == ["e1", "e2"]


@pytest.mark.parametrize("key", ["attr_role", "attr_category"])
def test_neptune_leaves_a_document_attribute_to_the_entities_index(key: str) -> None:
    # attr_<key> is a document filter on every store: a vertex holds none
    # (attr_role is the entity's own role, not its documents'), so the
    # graph drops it and the strategy checks the entities index.
    assert _kept({key: "buyer"}) == ["e1", "e2", "e3"]


def test_neptune_strict_key_stays_strict() -> None:
    assert _kept({"type": "PERSON"}) == ["e1", "e2"]
    assert _kept({"type": "PERSON", "attributes.role": "vendor"}) == ["e2"]


_SOURCED = [
    {"id": "doc", "type": "ORG"},
    {"id": "both", "type": "ORG", "source_kinds": ["document", "seed_graph"]},
    {"id": "seed", "type": "ORG", "source_kinds": ["seed_graph"]},
]


@pytest.mark.parametrize(
    ("value", "kept"),
    [
        ("seed_graph", ["both", "seed"]),
        ("document", ["doc", "both"]),
        ("Document", ["doc", "both"]),
        (["seed_graph"], ["both", "seed"]),
        (["document", "seed_graph"], ["doc", "both", "seed"]),
    ],
)
def test_neptune_source_kinds_filter_names_the_evidence_a_vertex_holds(
    value: Any, kept: list[str]
) -> None:
    # ``document``: has document evidence, a vertex without the property
    # (no seed graph states it) included.
    scoped = NeptuneRetriever._scope_filters_to_label(
        "Entity-default", {"source_kinds": value}
    )
    traversal = NeptuneRetriever._apply_filters(__.identity(), scoped)
    steps = traversal.bytecode.step_instructions
    assert [v["id"] for v in _SOURCED if _matches(v, steps)] == kept


def test_neptune_document_source_kinds_is_or_has_or_has_not() -> None:
    traversal = NeptuneRetriever._apply_filters(
        __.identity(), {"source_kinds": "document"}
    )
    expected = __.identity().where(
        __.or_(__.has("source_kinds", "document"), __.hasNot("source_kinds"))
    )
    assert traversal.bytecode == expected.bytecode
    plain = NeptuneRetriever._apply_filters(
        __.identity(), {"source_kinds": "seed_graph"}
    )
    expected = __.identity().where(__.has("source_kinds", "seed_graph"))
    assert plain.bytecode == expected.bytecode


def test_neptune_filter_fields(config: Config) -> None:
    declared = _neptune(config).filter_fields()
    for key in ("id", "type", "name", "name.keyword", "attributes.role"):
        assert declared.declares(key), key
    # Community vertex fields: the traversal filters entity vertices only.
    # Document filters, nested and internal attribute paths are no vertex's.
    for key in (
        "status",
        "entity_type",
        "size",
        "level",
        "attr_role",
        "attributes.filters.category",
        "attributes.address.city",
        "attributes.seed_properties",
        "attributes._internal",
        # Analyzed text is refused on every store.
        "description",
    ):
        assert not declared.declares(key), key


def test_neptune_schema_covers_indexed_entity_properties(config: Config) -> None:
    """Every property ``NeptuneIndexer`` writes on an entity is declared."""
    entity = Entity(
        id="e1",
        name="Vendor",
        type="ORGANIZATION",
        description="A supplier",
        rank=1.0,
        confidence=0.9,
        text_unit_ids=["tu-1"],
        community_ids=["c1"],
        attributes={"region": "north"},
        in_schema=True,
        type_iri="https://example.org/onto#Organization",
        iri="https://example.org/procure#vendor",
        source_kinds=["document", "seed_graph"],
    )
    props = entity_properties(entity, config.indexing.neptune.property_max_length)
    assert {"attr_region", "in_schema", "type_iri", "iri", "source_kinds"} <= set(props)
    # name_key is the merge's lookup key, not a filter.
    props.pop(NAME_KEY_PROPERTY)
    # Analyzed text is stored, and refused as a filter key.
    props.pop("description")
    # An attribute is declared by its entities-index key.
    assert all(
        GRAPH_ENTITY_FILTER_FIELDS.declares(
            f"attributes.{k.removeprefix('attr_')}" if k.startswith("attr_") else k
        )
        for k in props
    )


# --------------------------------------------------------------------------- #
# Query-time validation
# --------------------------------------------------------------------------- #


def test_chain_accepts_keys_some_retriever_declares(config: Config) -> None:
    retrievers = [_retriever(config, _FakeOpenSearchClient()), _neptune(config)]
    filter_validation.validate_filter_keys(
        {"type": "PERSON", "attr_category": "research", "status": "open"},
        retrievers,
    )
    filter_validation.validate_filter_keys(None, retrievers)


def test_chain_rejects_key_no_retriever_declares(config: Config) -> None:
    retrievers = [_retriever(config, _FakeOpenSearchClient()), _neptune(config)]
    with pytest.raises(InvalidFilterError) as exc:
        filter_validation.validate_filter_keys(
            {"category": "research", "entity_type": "person", "type": "PERSON"},
            retrievers,
        )
    message = str(exc.value)
    assert "Unknown filter key(s): category, entity_type." in message
    # The error lists what is filterable.
    assert "attr_<key>" in message and "community_id" in message
    # lp2 L0-2: "Did you mean attr_category, attr_entity_type?" guessed a
    # document filter for every bare key, though attr_<key> is a wildcard:
    # followed for a key no document carries, it matched nothing (exit 0).
    assert "Did you mean" not in message
    assert (
        "If category, entity_type are filters your documents carry "
        "(InputDocument.filters, a metadata file), write attr_category, "
        "attr_entity_type." in message
    )


def test_a_bare_path_filter_key_is_named_in_its_attr_spelling(config: Config) -> None:
    retrievers = [_retriever(config, _FakeOpenSearchClient()), _neptune(config)]
    with pytest.raises(InvalidFilterError) as exc:
        filter_validation.validate_filter_keys({"file": "plan.md"}, retrievers)
    assert "Did you mean attr_file?" in str(exc.value)
    assert " If " not in str(exc.value)
    with pytest.raises(InvalidFilterError) as exc:
        filter_validation.validate_filter_keys(
            {"folder": "plans", "category": "x"},
            [_retriever(config, _FakeOpenSearchClient())],
        )
    assert "Did you mean attr_folder?" in str(exc.value)
    assert "If category is a filter your documents carry" in str(exc.value)
    assert "attr_category?" not in str(exc.value)
    # lp3 L8-9: a capitalised path key was told to write attr_File, which
    # matches nothing (path filters are stamped lowercase, attr_ keys match
    # case-sensitively): exit 0 with no results.
    with pytest.raises(InvalidFilterError) as exc:
        filter_validation.validate_filter_keys(
            {"File": "plan.md", "FOLDER": "plans", "file": "plan.md"},
            [_retriever(config, _FakeOpenSearchClient())],
        )
    assert "Did you mean attr_folder, attr_file?" in str(exc.value)
    assert "attr_File" not in str(exc.value) and " If " not in str(exc.value)
    # A dotted key gets no attr_ spelling, though the wildcard would take it.
    with pytest.raises(InvalidFilterError) as exc:
        filter_validation.validate_filter_keys(
            {"a.b": "x"}, [_retriever(config, _FakeOpenSearchClient())]
        )
    assert "attr_a.b" not in str(exc.value)
    # A key already prefixed (or dotted) gets no guess.
    with pytest.raises(InvalidFilterError) as exc:
        filter_validation.validate_filter_keys(
            {"attributes.filters": "x"}, [_neptune(config)]
        )
    assert "Did you mean" not in str(exc.value)


def test_chain_scopes_validation_to_the_strategy_retrievers(config: Config) -> None:
    # ``status`` exists only on the OpenSearch claims index.
    with pytest.raises(InvalidFilterError, match="status"):
        filter_validation.validate_filter_keys({"status": "open"}, [_neptune(config)])


def test_a_strategy_checks_filter_keys_against_its_own_retrievers(
    config: Config,
) -> None:
    # ``status`` exists only on the OpenSearch claims index: a strategy that
    # reads only the graph rejects it; auto rejects it only when no strategy
    # it may route to applies it (it routes among those that do).
    from types import SimpleNamespace

    from unified_kg_rag.domain.models import SearchStrategy

    reads = {
        SearchStrategy.LOCAL: {"graph": _neptune(config)},
        SearchStrategy.NAIVE: {"document": _retriever(config, _FakeOpenSearchClient())},
    }
    chain = object.__new__(GraphRAGChain)
    chain._cache_lock = threading.RLock()
    chain._prompt_chains = {}
    chain.config = config
    # Strategies that declare no index set: their retrievers' every index.
    chain._get_strategy_instance = lambda s: SimpleNamespace(  # type: ignore[method-assign]
        filtered_retrievers=lambda _strategy: list(reads[s].values()),
        filtered_index_prefixes=lambda _strategy: None,
        reserved_filter_keys=lambda _strategy: frozenset(),
        filter_delegates=lambda _strategy, _artifacts: (),
    )
    chain.check_filter_keys({"status": "open"}, SearchStrategy.NAIVE)
    with pytest.raises(InvalidFilterError, match="status"):
        chain.check_filter_keys({"status": "open"}, SearchStrategy.LOCAL)
    config.search.auto_routable_strategies = [SearchStrategy.LOCAL]
    with pytest.raises(InvalidFilterError, match="status"):
        chain.check_filter_keys({"status": "open"}, SearchStrategy.AUTO)
    config.search.auto_routable_strategies = [
        SearchStrategy.NAIVE,
        SearchStrategy.LOCAL,
    ]
    chain.check_filter_keys({"status": "open"}, SearchStrategy.AUTO)
    config.search.auto_routable_strategies = [SearchStrategy.NAIVE]
    chain.check_filter_keys({"status": "open"}, SearchStrategy.AUTO)


def _strategy_chain(config: Config) -> GraphRAGChain:
    """A chain over the built-in strategies (built without their models),
    reading through fake OpenSearch and Neptune retrievers."""
    from unified_kg_rag.adapters.search_strategies.drift_search import (
        DriftSearchStrategy,
    )
    from unified_kg_rag.adapters.search_strategies.global_search import (
        GlobalSearchStrategy,
    )
    from unified_kg_rag.adapters.search_strategies.iterative_search import (
        IterativeSearchStrategy,
    )
    from unified_kg_rag.adapters.search_strategies.lightrag_search import (
        LightRAGSearchStrategy,
    )
    from unified_kg_rag.adapters.search_strategies.local_search import (
        LocalSearchStrategy,
    )
    from unified_kg_rag.adapters.search_strategies.ppr_search import (
        PPRSearchStrategy,
    )
    from unified_kg_rag.adapters.search_strategies.simple_search import (
        SimpleSearchStrategy,
    )
    from unified_kg_rag.domain.models import SearchStrategy

    document = {"document": _retriever(config, _FakeOpenSearchClient())}
    both = {**document, "graph": _neptune(config)}

    def built(cls: type, retrievers: dict[str, Any], **attrs: Any) -> Any:
        inst = object.__new__(cls)
        inst.config = config
        inst.retrievers = retrievers
        for name, value in attrs.items():
            setattr(inst, name, value)
        return inst

    def lightrag(retrievers: dict[str, Any]) -> Any:
        return built(
            LightRAGSearchStrategy,
            retrievers,
            _os_config=config.indexing.opensearch,
            _lightrag_config=config.search.lightrag_search,
        )

    local = built(LocalSearchStrategy, both)
    strategies = {
        SearchStrategy.LOCAL: local,
        SearchStrategy.DRIFT: built(DriftSearchStrategy, both, local_search=local),
        SearchStrategy.GLOBAL: built(
            GlobalSearchStrategy,
            document,
            global_search_config=config.search.global_search,
        ),
        SearchStrategy.MIX: lightrag(both),
        SearchStrategy.HYBRID: lightrag(both),
        SearchStrategy.NAIVE: lightrag(document),
        SearchStrategy.SIMPLE: built(SimpleSearchStrategy, document),
        SearchStrategy.PPR: built(PPRSearchStrategy, both),
    }
    # iterative checks a filter as its base (search.iterative_search.base).
    base = SearchStrategy(config.search.iterative_search.base)
    strategies[SearchStrategy.ITERATIVE] = built(
        IterativeSearchStrategy, both, base=strategies[base], base_strategy=base
    )
    # The output fixer's model: it cannot repair what it is shown.
    from tests.fixtures.fakes.chat_models import ScriptedLLMFactory
    from unified_kg_rag.domain.models import RetrieverRole

    chain = GraphRAGChain(
        config=config,
        model_factory=ScriptedLLMFactory(lambda _system, _human: "not JSON"),
        retriever_builders={
            RetrieverRole(role): (lambda r=retriever: r)
            for role, retriever in both.items()
        },
    )
    chain._get_strategy_instance = strategies.__getitem__  # type: ignore[method-assign]
    return chain


@pytest.mark.parametrize(
    ("strategy", "key", "accepted"),
    [
        # An entity type: no index naive or global reads has it.
        ("naive", "type", False),
        ("global", "type", False),
        ("mix", "type", True),
        ("local", "type", True),
        # A claims field: only strategies that read the claims index.
        ("naive", "status", False),
        ("mix", "status", False),
        ("local", "status", True),
        ("drift", "status", True),
        ("simple", "status", True),
        # A report field, and a document attribute every index carries.
        ("global", "community_id", True),
        ("local", "community_id", True),
        ("naive", "community_id", False),
        ("naive", "attr_category", True),
        ("global", "attr_category", True),
        # Text-unit fields reach global only through text_unit_slots.
        ("global", "n_tokens", False),
        ("naive", "n_tokens", True),
        ("local", "n_tokens", True),
        # Community vertex fields: the graph filters entity vertices only,
        # and mix and hybrid read the graph only with graph expansion on.
        ("mix", "level", False),
        ("hybrid", "level", False),
        ("local", "period", False),
        ("drift", "children", False),
        ("local", "size", False),
        ("mix", "parent", False),
    ],
)
def test_filter_keys_are_checked_against_the_indexes_a_strategy_reads(
    config: Config, strategy: str, key: str, accepted: bool
) -> None:
    # Checked against every index of the retriever, so naive or global with
    # type: person ran unfiltered.
    from unified_kg_rag.domain.models import SearchStrategy

    config.processing.claim_extraction.enabled = True
    chain = _strategy_chain(config)
    # A value every field type takes (``n_tokens`` and ``level`` are typed).
    if accepted:
        chain.check_filter_keys({key: "1"}, SearchStrategy(strategy))
        return
    with pytest.raises(InvalidFilterError, match=f"Unknown filter key\\(s\\): {key}"):
        chain.check_filter_keys({key: "1"}, SearchStrategy(strategy))


@pytest.mark.parametrize("built", [True, False])
def test_mix_reads_relationship_fields_only_with_their_index_built(
    config: Config, built: bool
) -> None:
    # A relationship field (weight) is in the relationship vector index
    # alone: mix reads it when that index is built.
    from unified_kg_rag.domain.models import SearchStrategy

    config.indexing.opensearch.build_relationship_vector_index = built
    chain = _strategy_chain(config)
    if built:
        chain.check_filter_keys({"weight": 1}, SearchStrategy.MIX)
        return
    with pytest.raises(InvalidFilterError, match="Unknown filter key\\(s\\): weight"):
        chain.check_filter_keys({"weight": 1}, SearchStrategy.MIX)


def test_global_reads_text_unit_fields_with_text_unit_slots(config: Config) -> None:
    from unified_kg_rag.domain.models import SearchStrategy

    config.search.global_search.text_unit_slots = 2
    _strategy_chain(config).check_filter_keys({"n_tokens": 3}, SearchStrategy.GLOBAL)


def test_a_claims_key_is_refused_when_no_claims_index_is_built(config: Config) -> None:
    from unified_kg_rag.domain.models import SearchStrategy

    config.processing.claim_extraction.enabled = False
    with pytest.raises(InvalidFilterError, match="status"):
        _strategy_chain(config).check_filter_keys(
            {"status": "open"}, SearchStrategy.LOCAL
        )


@pytest.mark.parametrize("expansion", [False, True])
def test_mix_checks_the_graph_only_with_graph_expansion(
    config: Config, expansion: bool
) -> None:
    # mix and hybrid read the graph only through the opt-in graph expansion,
    # so without it a schema-less graph backend accepted every key and the
    # query ran unfiltered.
    from unified_kg_rag.domain.models import SearchStrategy

    class _SchemaLessGraph:
        def filter_fields(self) -> None:
            return None

        def filter_fields_for(self, prefixes: Any) -> None:
            return None

    config.search.lightrag_search.enable_graph_expansion = expansion
    chain = _strategy_chain(config)
    chain._get_strategy_instance(SearchStrategy.MIX).retrievers[
        "graph"
    ] = _SchemaLessGraph()
    if expansion:
        chain.check_filter_keys({"anything": "x"}, SearchStrategy.MIX)
        return
    with pytest.raises(InvalidFilterError, match="anything"):
        chain.check_filter_keys({"anything": "x"}, SearchStrategy.MIX)


class _Router:
    """A router LLM answering ``reply``; records what it was offered."""

    def __init__(self, reply: str) -> None:
        self.reply = reply
        self.offered: list[str] = []

    async def ainvoke(self, inputs: dict, _config: object = None) -> str:
        self.offered.append(inputs["strategies"])
        return self.reply


async def test_auto_refuses_only_filters_no_routable_strategy_applies(
    config: Config,
) -> None:
    from unified_kg_rag.domain.models import SearchStrategy

    config.search.auto_routable_strategies = [
        SearchStrategy.NAIVE,
        SearchStrategy.GLOBAL,
    ]
    chain = _strategy_chain(config)
    chain.ignore_errors = False

    def no_router(*_args: Any) -> Any:
        raise AssertionError("routed before the filter check")

    chain._get_chain_for_prompt = no_router  # type: ignore[method-assign]
    # Neither naive nor global reads an index with entity types.
    state = {"search_strategy": SearchStrategy.AUTO, "filters": {"type": "person"}}
    with pytest.raises(InvalidFilterError, match="naive: .*global: "):
        await chain._resolve_strategy(state)
    with pytest.raises(InvalidFilterError, match="No strategy auto may route to"):
        chain.check_filter_keys({"type": "person"}, SearchStrategy.AUTO)


async def test_auto_routes_the_documented_filter_example(config: Config) -> None:
    # Regression: auto refused a key any routable strategy rejected, so the
    # querying guide's `--filters attr_category:research type:person` exited 2
    # under the default routable set (global has no `type`). auto now routes
    # among the strategies that apply every key.
    from unified_kg_rag.domain.models import SearchStrategy

    chain = _strategy_chain(config)
    chain.ignore_errors = False
    router = _Router("global")
    chain._get_chain_for_prompt = lambda *_a, **_k: router  # type: ignore[method-assign]
    filters = {"attr_category": "research", "type": "person"}
    chain.check_filter_keys(filters, SearchStrategy.AUTO)
    state = await chain._resolve_strategy(
        {"search_strategy": SearchStrategy.AUTO, "filters": filters, "query": "q"}
    )
    assert router.offered == ["local, mix, iterative"]
    # The router's off-list "global" falls back among the candidates.
    assert state["resolved_strategy"] is SearchStrategy.LOCAL


@pytest.mark.parametrize("reply", ["global", RuntimeError("router down")])
async def test_auto_falls_back_among_the_filtered_candidates_only(
    config: Config, reply: Any
) -> None:
    # Off-list or failed routing falls back to the first candidate the
    # filters left (mix), not to the first routable strategy (global),
    # which would ignore the type key.
    from unified_kg_rag.domain.models import SearchStrategy

    config.search.auto_routable_strategies = [
        SearchStrategy.GLOBAL,
        SearchStrategy.MIX,
        SearchStrategy.HYBRID,
    ]
    chain = _strategy_chain(config)
    chain.ignore_errors = True

    class _Failing(_Router):
        async def ainvoke(self, inputs: dict, _config: object = None) -> str:
            self.offered.append(inputs["strategies"])
            raise reply

    router = _Failing("") if isinstance(reply, Exception) else _Router(reply)
    chain._get_chain_for_prompt = lambda *_a, **_k: router  # type: ignore[method-assign]
    state = await chain._resolve_strategy(
        {
            "search_strategy": SearchStrategy.AUTO,
            "filters": {"type": "person"},
            "query": "q",
        }
    )
    assert router.offered == ["mix, hybrid"]
    assert state["resolved_strategy"] is SearchStrategy.MIX


def test_global_reserves_community_ids_only_with_text_unit_slots(
    config: Config,
) -> None:
    from unified_kg_rag.domain.models import SearchStrategy

    chain = _strategy_chain(config)
    instance = chain._get_strategy_instance(SearchStrategy.GLOBAL)
    config.search.global_search.text_unit_slots = 0
    assert "community_ids" not in instance.reserved_filter_keys(SearchStrategy.GLOBAL)
    config.search.global_search.text_unit_slots = 3
    assert "community_ids" in instance.reserved_filter_keys(SearchStrategy.GLOBAL)


def test_auto_logs_the_strategies_the_filters_leave_out(config: Config, mocker) -> None:
    from unified_kg_rag.domain.models import SearchStrategy

    chain = _strategy_chain(config)
    info = mocker.spy(filter_validation.logger, "info")
    chain.check_filter_keys({"type": "person"}, SearchStrategy.AUTO)
    assert any(
        call.args[1:] == ("local, mix, iterative", "global")
        for call in info.call_args_list
    )


async def test_auto_with_one_strategy_applying_the_filters_skips_the_router(
    config: Config,
) -> None:
    from unified_kg_rag.domain.models import SearchStrategy

    config.search.auto_routable_strategies = [
        SearchStrategy.LOCAL,
        SearchStrategy.GLOBAL,
    ]
    chain = _strategy_chain(config)
    chain.ignore_errors = False

    def no_router(*_args: Any) -> Any:
        raise AssertionError("the router was called for one candidate")

    chain._get_chain_for_prompt = no_router  # type: ignore[method-assign]
    state = await chain._resolve_strategy(
        {"search_strategy": SearchStrategy.AUTO, "filters": {"type": "person"}}
    )
    assert state["resolved_strategy"] is SearchStrategy.LOCAL


@pytest.mark.parametrize(
    "filters",
    [
        {"type": "person"},
        {"status": "open"},
        {"community_id": "c1"},
        {"n_tokens": 3},
        {"attr_category": "research", "type": "person"},
        {"level": 0},
    ],
)
@pytest.mark.parametrize(
    "reply", ["local", "global", "mix", "drift", "naive", "simple", "nonsense"]
)
async def test_auto_filter_outcome_does_not_depend_on_the_route(
    config: Config, filters: dict[str, Any], reply: str
) -> None:
    # Whatever the router answers, a filter auto accepts is accepted by the
    # strategy it resolves to, and one it refuses is refused before routing.
    from unified_kg_rag.domain.models import SearchStrategy

    config.search.auto_routable_strategies = [
        SearchStrategy.LOCAL,
        SearchStrategy.GLOBAL,
        SearchStrategy.MIX,
        SearchStrategy.NAIVE,
    ]
    chain = _strategy_chain(config)
    chain.ignore_errors = False
    chain._get_chain_for_prompt = lambda *_a, **_k: _Router(reply)  # type: ignore[method-assign]
    try:
        chain.check_filter_keys(filters, SearchStrategy.AUTO)
    except InvalidFilterError:
        with pytest.raises(InvalidFilterError):
            await chain._resolve_strategy(
                {"search_strategy": SearchStrategy.AUTO, "filters": filters}
            )
        return
    state = await chain._resolve_strategy(
        {"search_strategy": SearchStrategy.AUTO, "filters": filters, "query": "q"}
    )
    chain.check_filter_keys(filters, state["resolved_strategy"])


async def test_set_filter_checks_the_key_with_the_filters_already_set(
    config: Config, mocker
) -> None:
    # Regression: set-filter checked each key alone. Under auto, `type`
    # (only mix applies it here) and `level` (only global) were each
    # accepted, and every later question then failed on the pair.
    import argparse

    from unified_kg_rag.application.cli import run_rag_chain
    from unified_kg_rag.domain.models import SearchStrategy

    config.search.auto_routable_strategies = [
        SearchStrategy.GLOBAL,
        SearchStrategy.MIX,
    ]
    runner = object.__new__(run_rag_chain.RAGChainRunner)
    runner.args = argparse.Namespace(search_strategy="auto")
    runner.rag_chain = _strategy_chain(config)  # type: ignore[assignment]
    printed = mocker.patch.object(run_rag_chain.console, "print")
    state: dict[str, Any] = {"filters": {}}
    runner._handle_set_filter(state, ["type:person"])
    runner._handle_set_filter(state, ["level:0"])
    assert state["filters"] == {"type": "person"}
    assert "Filter not set" in str(printed.call_args_list[-1].args[0])


@pytest.mark.parametrize(
    ("dynamic", "slots", "key", "refused"),
    [
        (False, 0, "depth", True),
        (False, 0, "max_cut_depth", True),
        (False, 0, "community_id", False),
        (True, 0, "community_id", True),
        (True, 0, "max_cut_depth", False),
        (False, 4, "community_ids", True),
        (False, 0, "level", False),
    ],
)
async def test_global_refuses_the_keys_it_scopes_its_searches_by(
    config: Config, dynamic: bool, slots: int, key: str, refused: bool
) -> None:
    # Regression: global's own scope (the cut's depth/max_cut_depth, the
    # dynamic browse's depth/community_id, the text units' community_ids)
    # replaced a caller's value without a word.
    from unified_kg_rag.domain.models import SearchStrategy

    config.search.global_search.use_dynamic_selection = dynamic
    config.search.global_search.text_unit_slots = slots
    chain = _strategy_chain(config)
    if refused:
        with pytest.raises(
            InvalidFilterError, match="global search scopes what it reads"
        ):
            chain.check_filter_keys({key: 1}, SearchStrategy.GLOBAL)
        with pytest.raises(
            InvalidFilterError, match="global search scopes what it reads"
        ):
            await chain._search_step(
                {"resolved_strategy": SearchStrategy.GLOBAL, "filters": {key: 1}}
            )
    else:
        chain.check_filter_keys({key: 1}, SearchStrategy.GLOBAL)
    # local reads the reports too, and applies the key.
    chain.check_filter_keys({key: 1}, SearchStrategy.LOCAL)


async def test_auto_routes_a_key_global_reserves_elsewhere(config: Config) -> None:
    from unified_kg_rag.domain.models import SearchStrategy

    chain = _strategy_chain(config)

    def no_router(*_args: Any) -> Any:
        raise AssertionError("the router was called for one candidate")

    chain._get_chain_for_prompt = no_router  # type: ignore[method-assign]
    state = await chain._resolve_strategy(
        {"search_strategy": SearchStrategy.AUTO, "filters": {"depth": 1}}
    )
    assert state["resolved_strategy"] is SearchStrategy.LOCAL


async def test_a_query_checks_the_indexes_its_strategy_reads(config: Config) -> None:
    # The per-query check (each question, as with --filters) uses the same
    # index set as check_filter_keys.
    from unified_kg_rag.domain.models import SearchStrategy

    chain = _strategy_chain(config)
    state = {
        "resolved_strategy": SearchStrategy.NAIVE,
        "filters": {"type": "person"},
    }
    with pytest.raises(InvalidFilterError, match="type"):
        await chain._search_step(state)


def test_chain_accepts_any_key_for_a_backend_without_schema(config: Config) -> None:
    class _CustomRetriever:
        def filter_fields(self) -> None:
            return None

    filter_validation.validate_filter_keys(
        {"anything": "goes"},
        [_neptune(config), _CustomRetriever()],  # type: ignore[list-item]
    )


@pytest.mark.parametrize("value", [None, ["a", None]], ids=["none", "none-in-list"])
async def test_a_filter_without_a_value_is_rejected(config: Config, value) -> None:
    # OpenSearch answers a terms query naming null with a 400; the embedded
    # engine matched it against null fields (a cleared filter key).
    with pytest.raises(InvalidFilterError, match="has no value"):
        await _search_all(config, {"attr_category": value})


@pytest.mark.parametrize(
    ("value", "message"),
    [
        ({"gte": None, "lte": 3}, "range bound"),
        ([["a"], "b"], "not a scalar"),
        ([{"x": 1}], "not a scalar"),
        ({"gte": {"x": 1}}, "not a scalar"),
        (("a", "b"), "not a scalar"),
        (float("nan"), "NaN"),
        ({"lte": float("nan")}, "NaN"),
        ({}, "empty range"),
        ({"from": 1}, "range bound 'from'"),
    ],
    ids=[
        "none-bound",
        "nested-list",
        "mapping-item",
        "mapping-bound",
        "tuple",
        "nan",
        "nan-bound",
        "empty-range",
        "unknown-bound",
    ],
)
async def test_a_malformed_filter_value_is_rejected(
    config: Config, value: Any, message: str
) -> None:
    # OpenSearch answers these with a 400; the embedded engine matched them.
    with pytest.raises(InvalidFilterError, match=message):
        await _search_all(config, {"n_tokens": value})


def test_a_malformed_filter_fails_before_any_model_call() -> None:
    # The value check ran at retrieval only, after the query rewrite and
    # entity extraction had been paid for.
    with pytest.raises(InvalidFilterError, match="empty range"):
        GraphRAGChain._prepare_invoke({"query": "q", "filters": {"n_tokens": {}}})


@pytest.mark.parametrize("key", ["id", "source_id", "attr_category"])
def test_an_empty_filter_list_is_refused_before_the_search(
    config: Config, key: str
) -> None:
    from unified_kg_rag.domain.models import SearchStrategy

    # Regression: OpenSearch refused every search with query text under an
    # empty terms list ("must be rewritten first"); the embedded engine
    # returned nothing.
    with pytest.raises(InvalidFilterError, match="empty list"):
        GraphRAGChain._prepare_invoke({"query": "q", "filters": {key: []}})
    with pytest.raises(InvalidFilterError, match="empty list"):
        _strategy_chain(config).check_filter_keys({key: []}, SearchStrategy.LOCAL)


def test_a_scope_that_allows_nothing_still_reaches_the_store() -> None:
    # A strategy's own fetch by id may intersect to an empty list: the
    # retriever's check keeps accepting it (it matches nothing).
    check_filter_values(scope_filters({"id": ["a"]}, id=["b"]), allow_empty_lists=True)


@pytest.mark.parametrize("strategy", ["local", "mix", "naive", "global", "auto"])
@pytest.mark.parametrize("key", ["id", "source_id", "target_id"])
async def test_a_range_on_a_scoped_key_is_refused_by_every_strategy(
    config: Config, strategy: str, key: str
) -> None:
    from unified_kg_rag.domain.models import SearchStrategy

    # Uniform by choice: naive and global never scope these keys, but a
    # filter that one strategy refuses is refused by all, so auto routes
    # the same way whatever it picks.
    chain = _strategy_chain(config)
    with pytest.raises(InvalidFilterError, match=f"{key}: a range cannot be"):
        chain.check_filter_keys({key: {"gte": "a"}}, SearchStrategy(strategy))


@pytest.mark.parametrize("strategy", ["local", "mix"])
async def test_an_explicit_strategy_refuses_a_key_before_any_model_call(
    config: Config, strategy: str
) -> None:
    # Checked at retrieval only, after the follow-up rewrite and the query
    # processing (entity or keyword extraction) had been paid for.
    chain = _strategy_chain(config)

    async def no_model_calls(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("the query ran past the filter check")

    chain._ainvoke = no_model_calls  # type: ignore[method-assign]
    with pytest.raises(InvalidFilterError, match="Unknown filter key\\(s\\): bogus"):
        await chain.ainvoke(
            {"query": "q", "search_strategy": strategy, "filters": {"bogus": "x"}}
        )


@pytest.mark.parametrize("strategy", ["local", "mix"])
async def test_a_stream_refuses_an_explicit_strategys_key_before_any_model_call(
    config: Config, strategy: str
) -> None:
    # The stream path checks the keys at entry too (input screening, the
    # follow-up rewrite and query processing all call a model).
    chain = _strategy_chain(config)

    async def no_model_calls(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("the stream ran past the filter check")

    chain._screen_input = no_model_calls  # type: ignore[method-assign]
    with pytest.raises(InvalidFilterError, match="Unknown filter key\\(s\\): bogus"):
        async for _ in chain.astream(
            {"query": "q", "search_strategy": strategy, "filters": {"bogus": "x"}}
        ):
            pass


_IRI_SCHEMA: dict[str, Any] = {
    "entity_types": [{"label": "ORGANIZATION", "iri": "https://ex.org/Org"}],
    "relationship_types": [{"label": "SUPPLIES", "iri": "https://ex.org/sup"}],
}
_SCHEMA_FILTERS = {
    "in_schema": True,
    "type_iri": "https://ex.org/Org",
    "predicate_iri": "https://ex.org/sup",
}


def _schema_config(**extraction: Any) -> Config:
    return Config.model_validate({"processing": {"graph_extraction": extraction}})


@pytest.mark.parametrize(
    ("extraction", "written"),
    [
        # The defaults: align with entity types alone writes nothing.
        pytest.param({}, set(), id="default"),
        pytest.param({"schema_mode": "off", **_IRI_SCHEMA}, set(), id="off"),
        # Every relationship strict kept is in schema, so in_schema applies
        # to both kinds; no IRI is declared.
        pytest.param(
            {"schema_mode": "strict", "entity_types": ["ORGANIZATION"]},
            {"in_schema"},
            id="strict-entity-types-alone",
        ),
        pytest.param(
            {"entity_types": [_IRI_SCHEMA["entity_types"][0]]},
            {"type_iri"},
            id="align-entity-iri",
        ),
        pytest.param(
            {"schema_mode": "align", **_IRI_SCHEMA},
            {"in_schema", "type_iri", "predicate_iri"},
            id="align-iris",
        ),
    ],
)
@pytest.mark.parametrize(
    "strategy", ["local", "mix", "hybrid", "drift", "simple", "auto"]
)
def test_a_schema_filter_the_schema_never_writes_is_refused(
    extraction: dict[str, Any], written: set[str], strategy: str
) -> None:
    # Every index declares the annotation fields, so a filter on one the
    # configured schema writes on no item passed the key check and emptied
    # each stream reading that index: all relationships under in_schema:
    # true with strict entity types alone, every entity under a type_iri no
    # type declares.
    from unified_kg_rag.domain.models import SearchStrategy

    chain = _strategy_chain(_schema_config(**extraction))
    for key, value in _SCHEMA_FILTERS.items():
        if key in written:
            chain.check_filter_keys({key: value}, SearchStrategy(strategy))
            continue
        with pytest.raises(InvalidFilterError, match=f"Filter key\\(s\\) {key}: "):
            chain.check_filter_keys({key: value}, SearchStrategy(strategy))


@pytest.mark.parametrize("strategy", ["local", "mix", "auto"])
async def test_a_schema_filter_is_refused_before_any_model_call(
    config: Config, strategy: str
) -> None:
    chain = _strategy_chain(config)

    async def no_model_calls(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("the query ran past the filter check")

    chain._ainvoke = no_model_calls  # type: ignore[method-assign]
    chain._screen_input = no_model_calls  # type: ignore[method-assign]
    message = "schema_mode align\\) stores no such field .*\\(in_schema is stored"
    with pytest.raises(InvalidFilterError, match=message):
        await chain.ainvoke(
            {"query": "q", "search_strategy": strategy, "filters": {"in_schema": True}}
        )
    with pytest.raises(InvalidFilterError, match=message):
        async for _ in chain.astream(
            {"query": "q", "search_strategy": strategy, "filters": {"in_schema": True}}
        ):
            pass


def test_a_schema_filter_reads_the_schema_source(tmp_path: Any, caplog) -> None:
    from unified_kg_rag.domain.models import SearchStrategy

    path = tmp_path / "schema.yaml"
    path.write_text('relationship_types: ["SUPPLIES"]\n', encoding="utf-8")
    source = {"schema_source": {"kind": "file", "path": str(path)}}
    chain = _strategy_chain(_schema_config(**source))
    chain.check_filter_keys({"in_schema": True}, SearchStrategy.LOCAL)
    with pytest.raises(InvalidFilterError, match="type_iri"):
        chain.check_filter_keys({"type_iri": "x"}, SearchStrategy.LOCAL)
    # A source that cannot be read leaves the keys unchecked, logged once.
    path.unlink()
    chain = _strategy_chain(_schema_config(**source))
    for _ in range(2):
        chain.check_filter_keys({"type_iri": "x"}, SearchStrategy.LOCAL)
    warnings = [r for r in caplog.records if "Not checking schema filter" in r.message]
    assert len(warnings) == 1


def test_check_filter_keys_types_the_values_as_a_query_does() -> None:
    from unified_kg_rag.domain.models import SearchStrategy

    chain = _strategy_chain(
        _schema_config(schema_mode="strict", entity_types=["ORGANIZATION"])
    )
    chain.check_filter_keys({"in_schema": "true"}, SearchStrategy.LOCAL)
    for strategy in (SearchStrategy.LOCAL, SearchStrategy.AUTO):
        with pytest.raises(InvalidFilterError, match="boolean field"):
            chain.check_filter_keys({"in_schema": "maybe"}, strategy)


def test_a_schema_filter_loads_the_source_once_with_the_chains_session(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from unittest.mock import MagicMock

    import boto3

    from unified_kg_rag.adapters.schema_sources import (
        SchemaSourceContext,
        register_schema_source,
        registry,
    )
    from unified_kg_rag.domain.models import SearchStrategy
    from unified_kg_rag.shared.exceptions import SchemaSourceError

    # A session built from config.aws instead would be this one.
    monkeypatch.setattr(boto3, "Session", MagicMock(name="config-session"))
    sessions: list[Any] = []

    @register_schema_source("test_unreadable_source")
    def _load(context: SchemaSourceContext) -> Any:
        sessions.append(context.boto_session())
        raise SchemaSourceError("the service is down")

    try:
        chain = _strategy_chain(
            _schema_config(schema_source={"kind": "test_unreadable_source"})
        )
        chain.providers = MagicMock(name="providers")
        for _ in range(3):
            chain.check_filter_keys({"type_iri": "x"}, SearchStrategy.LOCAL)
    finally:
        registry._KINDS.unregister("test_unreadable_source")
    # Loaded with the session the chain's providers hold (not one built
    # from config.aws), and a failed load is not retried on each query.
    assert sessions == [chain.providers.boto_session]


def test_a_schema_load_failing_otherwise_is_not_retried_either(
    caplog: pytest.LogCaptureFixture,
) -> None:
    # Regression: only SchemaSourceError was cached, so a loader raising
    # anything else failed (and reloaded the source on) every query.
    from unified_kg_rag.adapters.schema_sources import (
        SchemaSourceContext,
        register_schema_source,
        registry,
    )
    from unified_kg_rag.domain.models import SearchStrategy

    calls: list[str] = []

    @register_schema_source("test_broken_source")
    def _load(context: SchemaSourceContext) -> Any:
        calls.append(context.location)
        raise ValueError("a loader bug")

    try:
        chain = _strategy_chain(
            _schema_config(schema_source={"kind": "test_broken_source"})
        )
        with caplog.at_level(logging.WARNING):
            for _ in range(3):
                chain.check_filter_keys({"type_iri": "x"}, SearchStrategy.LOCAL)
    finally:
        registry._KINDS.unregister("test_broken_source")
    assert len(calls) == 1
    assert "loading the schema source failed (ValueError" in caplog.text


def _eval_dataset(tmp_path: Any, filters: dict[str, Any], **metadata: Any) -> Any:
    import json

    path = tmp_path / "eval.json"
    path.write_text(
        json.dumps(
            [
                {
                    "id": "q1",
                    "question": "q",
                    "metadata": {"filters": filters, **metadata},
                }
            ]
        )
    )
    return path


def test_run_eval_refuses_malformed_filter_values_when_loading(tmp_path) -> None:
    # Without a chain too: the chain's value check is a static method.
    from unified_kg_rag.evaluation.evaluation_manager import EvaluationManager
    from unified_kg_rag.shared import EvaluationException

    bad = _eval_dataset(tmp_path, {"type": None}, search_strategy="local")
    with pytest.raises(EvaluationException, match="index 0 .*no value"):
        EvaluationManager.load_data(bad)


def test_run_eval_refuses_filter_keys_when_loading(config: Config, tmp_path) -> None:
    # Regression: load_data checked filter values only, so an item whose
    # keys every query of the run refused loaded fine and failed mid-run.
    from unified_kg_rag.evaluation.evaluation_manager import EvaluationManager
    from unified_kg_rag.shared import EvaluationException

    check = _strategy_chain(config).check_filter_keys
    bogus = _eval_dataset(tmp_path, {"bogus": "x"}, search_strategy="local")
    EvaluationManager.load_data(bogus)  # without the chain's check: values only
    with pytest.raises(EvaluationException, match="index 0 \\(query_id 'q1'\\).*bogus"):
        EvaluationManager.load_data(bogus, check_filter_keys=check)
    # The item's own strategy, unless a comparison runs it with others:
    # naive reads no entities index, so it refuses type.
    typed = _eval_dataset(tmp_path, {"type": "person"}, search_strategy="local")
    EvaluationManager.load_data(typed, check_filter_keys=check)
    with pytest.raises(EvaluationException, match="type"):
        EvaluationManager.load_data(
            typed, check_filter_keys=check, run_strategies=["local", "naive"]
        )
    naive = _eval_dataset(tmp_path, {"type": "person"}, search_strategy="naive")
    with pytest.raises(EvaluationException, match="type"):
        EvaluationManager.load_data(naive, check_filter_keys=check)


# --------------------------------------------------------------------------- #
# Typed filter values
# --------------------------------------------------------------------------- #


def test_typed_filter_fields_match_the_mappings(config: Config) -> None:
    """Each non-string field the indexes map is typed, with its mapped type."""
    indexer = _indexer(config)
    kinds = {
        "boolean": "boolean",
        "integer": "integer",
        "long": "integer",
        "double": "number",
        "float": "number",
    }
    mapped: dict[str, set[str]] = {}
    for func in (
        indexer._get_text_units_mapping,
        indexer._get_entities_mapping,
        indexer._get_relationships_mapping,
        indexer._get_claims_mapping,
        indexer._get_community_reports_mapping,
        indexer._get_summary_nodes_mapping,
    ):
        for name, spec in func()["mappings"]["properties"].items():
            if spec.get("type") in kinds:
                mapped.setdefault(name, set()).add(kinds[spec["type"]])
    typed = {
        k: {v.value}
        for k, v in FIELD_KINDS.items()
        if v in (FieldKind.BOOLEAN, FieldKind.INTEGER, FieldKind.NUMBER)
    }
    assert typed == mapped
    # The graph's typed vertex properties are typed alike.
    entity = entity_properties(
        Entity(id="e", name="E", type="org", rank=2, confidence=0.5, in_schema=False),
        1000,
    )
    for key in GRAPH_ENTITY_FILTER_FIELDS.fields:
        value = entity.get(key)
        if isinstance(value, bool):
            assert FIELD_KINDS[key] is FieldKind.BOOLEAN, key
        elif isinstance(value, int | float):
            assert FIELD_KINDS[key] is FieldKind.NUMBER, key


@pytest.mark.parametrize(
    ("given", "typed"),
    [
        ({"in_schema": "false"}, {"in_schema": False}),
        ({"in_schema": " TRUE "}, {"in_schema": True}),
        ({"in_schema": "No"}, {"in_schema": False}),
        ({"in_schema": "yes"}, {"in_schema": True}),
        ({"in_schema": "0"}, {"in_schema": False}),
        ({"in_schema": ["1", False]}, {"in_schema": [True, False]}),
        ({"rank": "2"}, {"rank": 2}),
        ({"confidence": "0.5"}, {"confidence": 0.5}),
        ({"rank": {"gte": "1", "lt": "2.5"}}, {"rank": {"gte": 1, "lt": 2.5}}),
        ({"level": "1"}, {"level": 1}),
        ({"level": "1.0"}, {"level": 1}),
        # Keyword fields, the claim dates and attributes stay as given.
        ({"type": "1", "start_date": {"gte": "2024"}}, None),
        ({"attr_flag": "false", "attributes.score": "2"}, None),
        # Typed values are kept.
        ({"in_schema": False, "rank": 2.0}, None),
    ],
)
def test_typed_filter_values_converts_strings_of_typed_fields(
    given: dict[str, Any], typed: dict[str, Any] | None
) -> None:
    out = typed_filter_values(given)
    assert out == (given if typed is None else typed)
    assert {k: type(v) for k, v in out.items()} == {
        k: type(v) for k, v in (given if typed is None else typed).items()
    }


@pytest.mark.parametrize(
    ("given", "typed"),
    [
        ({"type": "PERSON"}, {"type": ["PERSON", "person"]}),
        ({"type": "person"}, {"type": "person"}),
        (
            {"type": ["Person", "person", "ORG"]},
            {"type": ["Person", "person", "ORG", "org"]},
        ),
        ({"status": "TRUE"}, {"status": ["TRUE", "true"]}),
        # A range is left as given.
        ({"status": {"gte": "A"}}, None),
        # Lowercased as stored (str.lower), not casefolded.
        ({"type": "Straße"}, {"type": ["Straße", "straße"]}),
        # Other keyword fields keep their case.
        ({"id": "E-ABC", "attr_region": "EU"}, None),
    ],
)
def test_typed_filter_values_lowercases_the_fields_stored_lowercase(
    given: dict[str, Any], typed: dict[str, Any] | None
) -> None:
    # Regression (rv8 retrieval L8): type:PERSON matched nothing.
    assert typed_filter_values(given) == (given if typed is None else typed)


@pytest.mark.parametrize(
    ("filters", "message"),
    [
        ({"in_schema": "maybe"}, "Filter 'in_schema' is a boolean field"),
        ({"in_schema": ["true", "off"]}, "Filter 'in_schema' is a boolean field"),
        ({"rank": "high"}, "Filter 'rank' is a number field"),
        ({"rank": "nan"}, "Filter 'rank' is a number field"),
        ({"confidence": {"gte": "inf"}}, "Filter 'confidence' is a number field"),
        ({"level": "1.5"}, "Filter 'level' is an integer field"),
    ],
)
def test_typed_filter_values_refuses_a_string_its_type_cannot_take(
    filters: dict[str, Any], message: str
) -> None:
    with pytest.raises(InvalidFilterError, match=message):
        typed_filter_values(filters)
    # Before any model call, and when a query file is checked (run-eval).
    with pytest.raises(InvalidFilterError, match=message):
        GraphRAGChain._prepare_invoke({"query": "q", "filters": filters})
    with pytest.raises(InvalidFilterError, match=message):
        GraphRAGChain.check_filter_values(filters)


@pytest.mark.parametrize(
    ("filters", "message"),
    [
        # A boolean field takes a boolean, not a number.
        ({"in_schema": 1}, "Filter 'in_schema' is a boolean field"),
        ({"in_schema": 0.0}, "Filter 'in_schema' is a boolean field"),
        ({"in_schema": [True, 0]}, "Filter 'in_schema' is a boolean field"),
        # A numeric field no boolean (bool is an int subclass).
        ({"rank": True}, "Filter 'rank' is a number field"),
        ({"weight": {"gte": False}}, "Filter 'weight' is a number field"),
        ({"level": [1, True]}, "Filter 'level' is an integer field"),
        # An integer field no fractional or infinite number.
        ({"level": 2.5}, "Filter 'level' is an integer field"),
        ({"depth": {"lt": float("inf")}}, "Filter 'depth' is an integer field"),
        ({"confidence": float("nan")}, "Filter 'confidence' is a number field"),
    ],
)
def test_typed_filter_values_refuses_a_value_of_another_type(
    filters: dict[str, Any], message: str, tmp_path: Any
) -> None:
    from unified_kg_rag.evaluation.evaluation_manager import EvaluationManager
    from unified_kg_rag.shared import EvaluationException

    with pytest.raises(InvalidFilterError, match=message):
        typed_filter_values(filters)
    # The Python API, a query file (run-eval) and a kept filter alike.
    with pytest.raises(InvalidFilterError, match=message):
        GraphRAGChain._prepare_invoke({"query": "q", "filters": filters})
    with pytest.raises(InvalidFilterError, match=message):
        GraphRAGChain.check_filter_values(filters)
    dataset = _eval_dataset(tmp_path, filters, search_strategy="local")
    with pytest.raises(EvaluationException, match="index 0 .*field"):
        EvaluationManager.load_data(dataset)


@pytest.mark.parametrize(
    ("given", "typed"),
    [
        ({"in_schema": True, "rank": 2, "confidence": 0.5}, None),
        ({"rank": 2.0, "weight": {"gte": 1}}, None),
        # An integral float is an integer field's integer.
        ({"level": 2.0, "n_tokens": [3, 4.0]}, {"level": 2, "n_tokens": [3, 4]}),
    ],
)
def test_typed_filter_values_keeps_values_of_the_fields_type(
    given: dict[str, Any], typed: dict[str, Any] | None
) -> None:
    out = typed_filter_values(given)
    expected = given if typed is None else typed
    assert out == expected
    assert repr(out) == repr(expected)


def test_prepare_invoke_types_a_library_callers_string_values() -> None:
    # A string reached the stores as given: OpenSearch converted it, the
    # graph stores matched nothing.
    given = {"in_schema": "false", "rank": "2", "type": "org"}
    rag_input, input_dict = GraphRAGChain._prepare_invoke(
        {"query": "q", "filters": given}
    )
    assert rag_input.filters == {"in_schema": False, "rank": 2, "type": "org"}
    assert input_dict["filters"] == rag_input.filters
    assert given == {"in_schema": "false", "rank": "2", "type": "org"}


def test_graph_expansion_types_string_filter_values() -> None:
    from unified_kg_rag.adapters.retrievers.graph_expansion import (
        GraphExpansionRetriever,
    )

    assert GraphExpansionRetriever._scope_filters_to_label(
        "entity", {"in_schema": "false", "rank": "2", "category": "x"}
    ) == {"in_schema": False, "rank": 2}


@pytest.mark.parametrize(
    ("filters", "shown"),
    [
        ({"rank": True}, "not true."),
        ({"in_schema": 1}, "not 1."),
        ({"in_schema": 0.0}, "not 0.0."),
        ({"level": 2.5}, "not 2.5."),
        ({"depth": float("inf")}, "not Infinity."),
        ({"in_schema": "maybe"}, "not 'maybe'."),
    ],
)
def test_a_filter_error_names_the_value_as_json(
    filters: dict[str, Any], shown: str
) -> None:
    # As a query file or --filter gives it, not as Python writes it.
    with pytest.raises(InvalidFilterError) as error:
        typed_filter_values(filters)
    assert str(error.value).endswith(shown)
    with pytest.raises(InvalidFilterError, match=r"has no value \(null\)"):
        GraphRAGChain.check_filter_values({"rank": None})


# --------------------------------------------------------------------------- #
# source_kinds: the evidence an item holds
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    ("given", "typed"),
    [
        ({"source_kinds": "seed_graph"}, {"source_kinds": "seed_graph"}),
        ({"source_kinds": " Document "}, {"source_kinds": "document"}),
        (
            {"source_kinds": ["SEED_GRAPH", "document"]},
            {"source_kinds": ["seed_graph", "document"]},
        ),
    ],
)
def test_typed_filter_values_reads_the_source_kinds(
    given: dict[str, Any], typed: dict[str, Any]
) -> None:
    assert typed_filter_values(given) == typed


@pytest.mark.parametrize(
    "value", ["seed", "", ["document", "web"], 1, True, {"gte": "document"}]
)
def test_a_source_kind_that_is_none_is_refused_before_any_model_call(
    value: Any,
) -> None:
    message = "Filter 'source_kinds' takes document or seed_graph"
    with pytest.raises(InvalidFilterError, match=message):
        typed_filter_values({"source_kinds": value})
    with pytest.raises(InvalidFilterError, match=message):
        GraphRAGChain._prepare_invoke(
            {"query": "q", "filters": {"source_kinds": value}}
        )


def test_a_null_source_kind_is_refused_as_any_null_filter() -> None:
    with pytest.raises(InvalidFilterError, match="has no value"):
        GraphRAGChain.check_filter_values({"source_kinds": None})


def test_opensearch_source_kinds_clauses() -> None:
    build = OpenSearchRetriever._build_filter_clauses
    unstated = {"bool": {"must_not": [{"exists": {"field": "source_kinds"}}]}}
    assert build({"source_kinds": "seed_graph"}) == [
        {"term": {"source_kinds": "seed_graph"}}
    ]
    assert build({"source_kinds": ["seed_graph"]}) == [
        {"term": {"source_kinds": "seed_graph"}}
    ]
    # document: document evidence, or no seed graph states the item.
    assert build({"source_kinds": "document"}) == [
        {
            "bool": {
                "should": [{"term": {"source_kinds": "document"}}, unstated],
            }
        }
    ]
    assert build({"source_kinds": ["document", "seed_graph"]}) == [
        {
            "bool": {
                "should": [
                    {"terms": {"source_kinds": ["document", "seed_graph"]}},
                    unstated,
                ],
            }
        }
    ]
    # Another key named like it is a plain term.
    assert build({"source_kind": "seed_graph"}) == [
        {"term": {"source_kind": "seed_graph"}}
    ]


@pytest.mark.parametrize(
    "key", ["description", "text", "translated_text_ko", "summary", "source_name"]
)
def test_a_filter_on_analyzed_text_is_refused(key: str) -> None:
    # A term matched single analyzed tokens on OpenSearch and the whole text
    # on a graph: no store can apply it as the other does.
    with pytest.raises(InvalidFilterError, match="analyzed text field"):
        check_filter_values({key: "widgets"})


def test_a_name_filter_is_matched_exactly_on_every_store(config: Config) -> None:
    retriever = _retriever(config, _FakeOpenSearchClient())
    o = config.indexing.opensearch
    # The entities index compiles it to the exact keyword sub-field.
    assert OpenSearchRetriever._build_filter_clauses({"name": "Acme"}) == [
        {"term": {"name.keyword": "Acme"}}
    ]
    # Both spellings are one field: both terms must hold.
    assert OpenSearchRetriever._build_filter_clauses(
        {"name": ["A", "B"], "name.keyword": "B"}
    ) == [{"terms": {"name.keyword": ["A", "B"]}}, {"term": {"name.keyword": "B"}}]
    # A report's name is analyzed text without an exact copy: not a key.
    assert (
        retriever._filters_for_index(o.community_reports_index_prefix, {"name": "A"})
        is None
    )
    # A graph vertex stores the exact name under ``name``.
    assert _kept_named({"name.keyword": "Vendor"}) == ["v1"]
    assert _kept_named({"name": "vendor"}) == []


def _kept_named(filters: dict[str, Any]) -> list[str]:
    vertices = [{"id": "v1", "name": "Vendor"}, {"id": "v2", "name": "Vendor Co"}]
    scoped = NeptuneRetriever._scope_filters_to_label("Entity-default", filters)
    traversal = NeptuneRetriever._apply_filters(__.identity(), scoped)
    steps = traversal.bytecode.step_instructions
    return [v["id"] for v in vertices if _matches(v, steps)]


@pytest.mark.parametrize("value", [[["a"]], [{"gte": 1}], ["A", ["b"]]])
def test_a_nested_value_of_a_lowercased_field_is_an_invalid_filter(value: Any) -> None:
    # Regression (rv25): typed_filter_values deduplicated a nested list
    # into a set and crashed (TypeError, a "failure" on every surface)
    # before check_filter_values could refuse it.
    with pytest.raises(InvalidFilterError, match="Filter 'type'"):
        GraphRAGChain.check_filter_values({"type": value})
