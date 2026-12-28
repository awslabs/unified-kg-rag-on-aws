# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""One retrieval contract for every backend with retrievers.

The OpenSearch retriever over the embedded SQLite engine, the OpenSearch
container (``LOCAL_STORES=1``) and OpenSearch Service (``-m aws``), and graph
expansion over the SQLite graph, Gremlin Server and Neptune; see
``tests/fixtures/store_backends.py``. The fake backend has no retrievers.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from tests.fixtures.fakes.embeddings import HashingEmbeddingFactory
from tests.fixtures.store_backends import (
    RETRIEVERS,
    StoreHarness,
    backends,
    open_harness,
)
from unified_kg_rag.adapters.search_strategies import LocalSearchStrategy
from unified_kg_rag.domain.models import (
    Claim,
    CommunityReport,
    Entity,
    Relationship,
    RetrievalResult,
    RetrieverRole,
    SearchQuery,
    SearchType,
    TextUnit,
)
from unified_kg_rag.domain.models.config import LanguageCode
from unified_kg_rag.shared import ConfigurationError, IndexNotFoundError
from unified_kg_rag.shared import logging as shared_logging

pytestmark = pytest.mark.integration

_SUFFIX = "default"


@pytest.fixture(params=backends(RETRIEVERS))
def harness(request: pytest.FixtureRequest, tmp_path: Path) -> Iterator[StoreHarness]:
    yield from open_harness(request.param, tmp_path)


# Graph expansion also runs with custom Neptune vertex ids.
@pytest.fixture(params=backends(RETRIEVERS, graph=True))
def graph_harness(
    request: pytest.FixtureRequest, tmp_path: Path
) -> Iterator[StoreHarness]:
    yield from open_harness(request.param, tmp_path)


def _text_units() -> list[TextUnit]:
    return [
        TextUnit(
            id="t1",
            text="Vendor supplies widgets to Buyer under a purchase order.",
            attributes={"filters": {"category": "contract"}},
        ),
        TextUnit(
            id="t2",
            text="Vendor ships widgets from the Depot every week.",
            attributes={"filters": {"category": "logistics"}},
        ),
        TextUnit(id="t3", text="Courier delivers gears to the Depot at night."),
    ]


def _entities() -> list[Entity]:
    return [
        Entity(
            id="e-vendor",
            name="Vendor",
            type="ORG",
            description="Vendor supplies widgets",
            rank=3,
        ),
        Entity(
            id="e-buyer",
            name="Buyer",
            type="ORG",
            description="Buyer orders widgets",
            rank=2,
        ),
        Entity(
            id="e-depot",
            name="Depot",
            type="LOCATION",
            description="Depot stores widgets",
            rank=1,
        ),
    ]


def _relationships() -> list[Relationship]:
    return [
        Relationship(
            id="r-supplies",
            source_id="e-vendor",
            target_id="e-buyer",
            source_name="Vendor",
            target_name="Buyer",
            type="SUPPLIES",
            description="Vendor supplies widgets to Buyer",
        ),
        Relationship(
            id="r-ships",
            source_id="e-vendor",
            target_id="e-depot",
            source_name="Vendor",
            target_name="Depot",
            description="Vendor ships widgets from Depot",
        ),
    ]


def _reports() -> list[CommunityReport]:
    return [
        CommunityReport(
            id="cr1",
            community_id="c1",
            name="Widget supply",
            summary="Vendor supplies widgets to Buyer through the Depot.",
            full_content="Widget supply\n\nVendor, Buyer and Depot move widgets.",
        )
    ]


def _ingest(h: StoreHarness) -> None:
    h.initialize()
    indexer = h.vector_indexer
    for stats in (
        indexer.index_text_units(_text_units()),
        indexer.index_entities(_entities()),
        indexer.index_relationships(_relationships()),
        indexer.index_community_reports(_reports()),
    ):
        assert stats.failed_items == 0, stats.errors


def _search(h: StoreHarness, *queries: SearchQuery) -> list[list[RetrievalResult]]:
    return h.retrieve(RetrieverRole.DOCUMENT, *queries)


def _query(text: str, prefix: str | None = None, **fields: Any) -> SearchQuery:
    return SearchQuery(query=text, suffix=_SUFFIX, index_prefixes=prefix, **fields)


def _prefixes(h: StoreHarness) -> Any:
    return h.config.indexing.opensearch


def test_fetch_by_id_returns_every_id_above_max_query_size(
    harness: StoreHarness,
) -> None:
    h = harness.derive(lambda c: setattr(c.indexing.opensearch, "max_query_size", 3))
    entities = [
        Entity(id=f"e{i}", name=f"Entity {i}", type="ORG", description="widgets")
        for i in range(8)
    ]
    h.initialize()
    assert h.vector_indexer.index_entities(entities).failed_items == 0
    ids = [f"e{i}" for i in range(1, 7)]
    prefix = _prefixes(h).entities_index_prefix
    fetched, capped = _search(
        h,
        _query("", prefix, top_k=len(ids), retrieval_multiplier=1, filters={"id": ids}),
        _query("widgets", prefix, top_k=6, retrieval_multiplier=1),
    )
    assert sorted(r.source for r in fetched) == ids
    # A search not naming ids stays capped at max_query_size.
    assert len(capped) == 3


def test_text_less_search_ranks_by_rank_then_weight(harness: StoreHarness) -> None:
    # A filter browse (the incident edges of an entity) has no relevance: a
    # capped page must keep the top-ranked edges, not the first indexed ones.
    h = harness.derive(lambda c: setattr(c.indexing.opensearch, "max_query_size", 3))
    edges = [
        Relationship(
            id=f"r{i}",
            source_id="e-hub",
            target_id=f"e{i}",
            source_name="Hub",
            target_name=f"Node {i}",
            description=f"Hub relates to node {i}",
            rank=min(i, 6),
            weight=float(i),
        )
        for i in range(8)
    ]
    h.initialize()
    assert h.vector_indexer.index_relationships(edges).failed_items == 0
    (hits,) = _search(
        h,
        _query(
            "",
            _prefixes(h).relationships_index_prefix,
            search_type=SearchType.LEXICAL,
            top_k=3,
            retrieval_multiplier=1,
            filters={"source_id": ["e-hub"]},
        ),
    )
    # r6 and r7 tie on rank; weight orders them.
    assert [r.source for r in hits] == ["r7", "r6", "r5"]


@pytest.mark.parametrize("text", ["", "node"], ids=["browse", "text"])
@pytest.mark.parametrize("search_type", list(SearchType), ids=lambda t: t.value)
@pytest.mark.parametrize("attribute", [False, True], ids=["ids", "ids+attribute"])
def test_exclude_leaves_its_matches_out_before_the_page_is_cut(
    harness: StoreHarness, text: str, search_type: SearchType, attribute: bool
) -> None:
    # The filtered walk leaves the vertices it reached out of its edge
    # pages (SearchQuery.exclude), so edges back to them cannot fill a page.
    h = harness.derive(lambda c: setattr(c.indexing.opensearch, "max_query_size", 3))
    edges = [
        Relationship(
            id=f"r{i}",
            source_id="e-hub",
            target_id=f"e{i}",
            source_name="Hub",
            target_name=f"Node {i}",
            description=f"Hub relates to node {i}",
            rank=i,
            weight=float(i),
            attributes={"filters": {"grp": "a" if i % 2 else "b"}},
        )
        for i in range(8)
    ]
    h.initialize()
    assert h.vector_indexer.index_relationships(edges).failed_items == 0
    filters: dict[str, Any] = {"source_id": ["e-hub"]}
    if attribute:
        filters["attr_grp"] = "a"
    (hits,) = _search(
        h,
        _query(
            text,
            _prefixes(h).relationships_index_prefix,
            search_type=search_type,
            top_k=3,
            retrieval_multiplier=1,
            filters=filters,
            exclude={"target_id": ["e7", "e6", "e5"]},
        ),
    )
    kept = ["r3", "r1"] if attribute else ["r4", "r3", "r2", "r1", "r0"]
    got = [r.source for r in hits]
    if text or search_type != SearchType.LEXICAL:
        # By relevance, or a browse in index order: kept edges, as many as fit.
        assert set(got) <= set(kept) and len(got) == min(3, len(kept))
    else:  # the walk's page: by rank, the best of the kept edges
        assert got == kept[:3]


@pytest.mark.parametrize("search_type", list(SearchType), ids=lambda t: t.value)
def test_index_sweep_keeps_each_index_best_hits(
    harness: StoreHarness, search_type: SearchType
) -> None:
    # Raw scores of two indices do not compare (a vector search sums the two
    # entity embedding fields' scores), so a sweep takes each index in turn.
    harness.initialize()
    units = [
        TextUnit(
            id=f"t{i}",
            text="widget price " * (5 - i) + "about the Buyer contract " * (i + 1),
        )
        for i in range(5)
    ]
    entities = [
        Entity(id="e-courier", name="Courier", type="ORG", description="price once"),
        Entity(id="e-depot", name="Depot", type="LOCATION", description="price list"),
    ]
    assert harness.vector_indexer.index_text_units(units).failed_items == 0
    assert harness.vector_indexer.index_entities(entities).failed_items == 0
    o = _prefixes(harness)
    (hits,) = _search(
        harness,
        _query(
            "widget price",
            [o.text_units_index_prefix, o.entities_index_prefix],
            search_type=search_type,
            top_k=4,
            retrieval_multiplier=1,
        ),
    )
    assert [r.retriever_type for r in hits] == ["text", "entity"] * 2
    assert [r.source for r in hits][::2] == ["t0", "t1"]


def test_term_terms_range_and_attribute_filters(harness: StoreHarness) -> None:
    _ingest(harness)
    o = _prefixes(harness)
    results = _search(
        harness,
        _query("widgets", o.entities_index_prefix, filters={"type": "ORG"}),
        _query("", o.entities_index_prefix, filters={"id": ["e-buyer", "e-depot"]}),
        _query("widgets", o.entities_index_prefix, filters={"rank": {"gte": 2}}),
        _query("", o.entities_index_prefix, filters={"name.keyword": "Depot"}),
        _query(
            "widgets", o.text_units_index_prefix, filters={"attr_category": "logistics"}
        ),
        _query(
            "widgets",
            o.text_units_index_prefix,
            filters={"attr_category": ["contract", "logistics"]},
        ),
        _query("widgets", o.entities_index_prefix, filters={"type": "VEHICLE"}),
    )
    by_query = [sorted(r.source for r in hits) for hits in results]
    assert by_query == [
        ["e-buyer", "e-vendor"],
        ["e-buyer", "e-depot"],
        ["e-buyer", "e-vendor"],
        ["e-depot"],
        ["t2"],
        ["t1", "t2"],
        [],
    ]
    # A filter-only query matches without scoring.
    assert all(r.score == 0.0 for r in results[1])


def _filtered_units(values: dict[str, Any]) -> list[TextUnit]:
    """One unit per id of ``values``, its document filters ``attr_year``
    (and ``attr_flag``, ``attr_score`` where given) set to the value."""
    return [
        TextUnit(
            id=unit_id,
            text=f"Vendor ships widgets, record {unit_id}.",
            attributes={"filters": filters},
        )
        for unit_id, filters in values.items()
    ]


def test_document_filter_values_of_mixed_types_are_keywords(
    harness: StoreHarness,
) -> None:
    # A first numeric value mapped attr_year as long on OpenSearch: the
    # string value failed its unit's write, and a range compared numbers
    # where the embedded engine compared text. Both stores now hold every
    # filter value as a keyword, a number or boolean as its JSON text.
    harness.initialize()
    units = _filtered_units(
        {
            "t1": {"year": 2023, "flag": True},
            "t2": {"year": "draft", "score": 2.0},
            "t3": {"year": 2023.5, "flag": False},
        }
    )
    stats = harness.vector_indexer.index_text_units(units)
    assert stats.failed_items == 0, stats.errors
    prefix = _prefixes(harness).text_units_index_prefix
    cases: list[tuple[dict[str, Any], list[str]]] = [
        ({"attr_year": "2023"}, ["t1"]),
        ({"attr_year": 2023}, ["t1"]),
        ({"attributes.filters.year": 2023}, ["t1"]),
        ({"attr_year": "2023.5"}, ["t3"]),
        ({"attr_year": ["draft", 2023.5]}, ["t2", "t3"]),
        # Ranges compare text: "2023.5" sorts below "2024", "draft" above "3".
        ({"attr_year": {"gte": "2023", "lt": "2024"}}, ["t1", "t3"]),
        ({"attr_year": {"gte": 3}}, ["t2"]),
        ({"attributes.filters.year": {"gte": "3"}}, ["t2"]),
        ({"attr_flag": True}, ["t1"]),
        ({"attr_flag": "false"}, ["t3"]),
        ({"attr_score": "2.0"}, ["t2"]),
        ({"attr_score": 2}, []),
    ]
    results = _search(harness, *(_query("", prefix, filters=f) for f, _ in cases))
    assert [sorted(r.source for r in hits) for hits in results] == [
        expected for _, expected in cases
    ]


def test_an_earlier_index_maps_new_filter_fields_as_keywords(
    harness: StoreHarness,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    # An index built before the filter templates: check_index_settings adds
    # them, so a filter field first written from then on is a keyword; one
    # mapped earlier keeps its type (a warning names it).
    harness.initialize()
    indexer = harness.vector_indexer
    current = indexer._get_text_units_mapping

    def earlier() -> dict[str, Any]:
        mapping = current()
        mapping["mappings"]["dynamic_templates"] = mapping["mappings"][
            "dynamic_templates"
        ][:1]
        return mapping

    monkeypatch.setattr(indexer, "_get_text_units_mapping", earlier)
    stats = indexer.index_text_units(_filtered_units({"t1": {"year": 2023}}))
    monkeypatch.undo()
    assert stats.failed_items == 0, stats.errors
    with caplog.at_level("WARNING"):
        indexer.check_index_settings(_SUFFIX)
    stats = indexer.upsert_text_units(
        _filtered_units({"t2": {"rev": 3}, "t3": {"rev": "draft"}})
    )
    assert stats.failed_items == 0, stats.errors
    prefix = _prefixes(harness).text_units_index_prefix
    results = _search(
        harness,
        _query("", prefix, filters={"attr_rev": {"gte": "10"}}),
        _query("", prefix, filters={"attr_year": 2023}),
    )
    assert [sorted(r.source for r in hits) for hits in results] == [
        ["t2", "t3"],
        ["t1"],
    ]
    # Only OpenSearch maps a field by its first value.
    typed = "maps the document filter field(s) attr_year" in caplog.text
    assert typed == (harness.kind != "sqlite")


def test_a_filter_whose_value_was_an_object_takes_a_plain_value_after_a_reset(
    harness: StoreHarness, caplog: pytest.LogCaptureFixture
) -> None:
    # The loader refuses such a value now; an index an earlier release wrote
    # one to maps the filter as an object for good on OpenSearch and refuses
    # every plain value, so a run that would write one is refused first.
    harness.initialize()
    indexer = harness.vector_indexer
    before = _filtered_units({"t1": {"team": {"name": "blue"}}})
    stats = indexer.index_text_units(before)
    assert stats.failed_items == 0, stats.errors
    with caplog.at_level("WARNING"):
        indexer.check_index_settings(_SUFFIX)
    named = "attr_team, attributes.filters.team as an object"
    # Only OpenSearch maps a field by its first value.
    typed = harness.kind != "sqlite"
    assert (named in caplog.text) == typed

    indexer.check_document_filters({"year"}, _SUFFIX)
    plain = _filtered_units({"t2": {"team": "blue"}, "t3": {"year": "2024"}})
    if typed:
        with pytest.raises(ConfigurationError, match=named):
            indexer.check_document_filters({"team", "year"}, _SUFFIX)
    else:
        indexer.check_document_filters({"team", "year"}, _SUFFIX)
    # What the check spares the run.
    assert indexer.upsert_text_units(plain).failed_items == (1 if typed else 0)

    stats = indexer.index_text_units(plain)  # a reset's new index
    assert stats.failed_items == 0, stats.errors
    indexer.check_document_filters({"team", "year"}, _SUFFIX)
    prefix = _prefixes(harness).text_units_index_prefix
    (hits,) = _search(harness, _query("", prefix, filters={"attr_team": "blue"}))
    assert [r.source for r in hits] == ["t2"]


def test_schema_annotation_filters_on_entities_and_relationships(
    harness: StoreHarness,
) -> None:
    harness.initialize()
    indexer = harness.vector_indexer
    iri = "https://example.org/onto#Organization"
    supplies = "https://example.org/onto#supplies"
    entities = _entities()
    entities[0] = entities[0].model_copy(update={"in_schema": True, "type_iri": iri})
    entities[1] = entities[1].model_copy(update={"in_schema": False})
    relationships = _relationships()
    relationships[0] = relationships[0].model_copy(
        update={"in_schema": True, "predicate_iri": supplies}
    )
    relationships[1] = relationships[1].model_copy(update={"in_schema": False})
    for stats in (
        indexer.index_entities(entities),
        indexer.index_relationships(relationships),
    ):
        assert stats.failed_items == 0, stats.errors
    o = _prefixes(harness)
    entity, rel = o.entities_index_prefix, o.relationships_index_prefix
    results = _search(
        harness,
        _query("widgets", entity, filters={"in_schema": False}),
        _query("", entity, filters={"in_schema": True}),
        _query("", entity, filters={"type_iri": iri}),
        _query("widgets", rel, filters={"in_schema": False}),
        _query("", rel, filters={"predicate_iri": supplies}),
    )
    # e-depot carries no annotation: no in_schema value matches it.
    assert [sorted(r.source for r in hits) for hits in results] == [
        ["e-buyer"],
        ["e-vendor"],
        ["e-vendor"],
        ["r-ships"],
        ["r-supplies"],
    ]


def _earlier_index(
    harness: StoreHarness,
    monkeypatch: pytest.MonkeyPatch,
    kind: str,
    fields: tuple[str, ...],
    items: list[Any],
) -> None:
    """``kind``'s index built as before the schema annotations were mapped
    (``fields`` left out of its mapping), holding ``items``."""
    indexer = harness.vector_indexer
    current = getattr(indexer, f"_get_{kind}_mapping")

    def earlier() -> dict[str, Any]:
        mapping = current()
        for name in fields:
            del mapping["mappings"]["properties"][name]
        return mapping

    monkeypatch.setattr(indexer, f"_get_{kind}_mapping", earlier)
    stats = getattr(indexer, f"index_{kind}")(items)
    monkeypatch.undo()
    assert stats.failed_items == 0, stats.errors


@pytest.mark.parametrize("search_type", list(SearchType), ids=lambda t: t.value)
def test_a_schema_filter_on_an_index_without_the_fields_matches_nothing(
    harness: StoreHarness,
    monkeypatch: pytest.MonkeyPatch,
    search_type: SearchType,
) -> None:
    # An index built before the annotations were mapped, queried before an
    # ingestion maps them: OpenSearch 2.13 refused the kNN filter on the
    # unmapped field (query_shard_exception), failing every vector and
    # hybrid query; no stored item holds the field, so none matches.
    harness.initialize()
    _earlier_index(
        harness, monkeypatch, "entities", ("in_schema", "type_iri"), _entities()
    )
    _earlier_index(
        harness,
        monkeypatch,
        "relationships",
        ("in_schema", "predicate_iri"),
        _relationships(),
    )
    o = _prefixes(harness)
    both = [o.entities_index_prefix, o.relationships_index_prefix]
    results = _search(
        harness,
        *(
            _query("widgets", both, search_type=search_type, filters=filters)
            for filters in (
                {"in_schema": True},
                {"in_schema": False},
                {"type_iri": "https://example.org/onto#Organization"},
                {"predicate_iri": "https://example.org/onto#supplies"},
            )
        ),
        _query("widgets", both, search_type=search_type),
    )
    assert [sorted(r.source for r in hits) for hits in results[:2]] == [[], []]
    # An IRI applies to its kind only: the other index is searched unfiltered.
    assert sorted(r.source for r in results[2]) == ["r-ships", "r-supplies"]
    assert sorted(r.source for r in results[3]) == ["e-buyer", "e-depot", "e-vendor"]
    assert len(results[4]) == 5


_SEED_IRI = "https://example.org/procure#buyer"


def _seeded() -> tuple[list[Entity], list[Relationship]]:
    """The items with source kinds: Vendor documents only, Buyer both,
    Depot a seed graph only; r-ships a seed graph only."""
    entities = _entities()
    entities[1] = entities[1].model_copy(
        update={"iri": _SEED_IRI, "source_kinds": ["document", "seed_graph"]}
    )
    entities[2] = entities[2].model_copy(update={"source_kinds": ["seed_graph"]})
    relationships = _relationships()
    relationships[1] = relationships[1].model_copy(
        update={"source_kinds": ["seed_graph"]}
    )
    return entities, relationships


@pytest.mark.parametrize("search_type", list(SearchType), ids=lambda t: t.value)
def test_source_kinds_and_iri_filters_on_entities_and_relationships(
    harness: StoreHarness, search_type: SearchType
) -> None:
    harness.initialize()
    indexer = harness.vector_indexer
    entities, relationships = _seeded()
    for stats in (
        indexer.index_entities(entities),
        indexer.index_relationships(relationships),
    ):
        assert stats.failed_items == 0, stats.errors
    o = _prefixes(harness)
    entity, rel = o.entities_index_prefix, o.relationships_index_prefix

    def query(prefix: str, filters: dict[str, Any]) -> SearchQuery:
        return _query("widgets", prefix, search_type=search_type, filters=filters)

    results = _search(
        harness,
        query(entity, {"source_kinds": "seed_graph"}),
        query(entity, {"source_kinds": "document"}),
        query(entity, {"source_kinds": ["document", "seed_graph"]}),
        query(entity, {"iri": _SEED_IRI}),
        query(rel, {"source_kinds": "seed_graph"}),
        query(rel, {"source_kinds": "document"}),
    )
    # document: document evidence, the items no seed graph states included.
    assert [sorted(r.source for r in hits) for hits in results] == [
        ["e-buyer", "e-depot"],
        ["e-buyer", "e-vendor"],
        ["e-buyer", "e-depot", "e-vendor"],
        ["e-buyer"],
        ["r-ships"],
        ["r-supplies"],
    ]
    # The read paths return the fields.
    (buyer,) = results[3]
    assert buyer.metadata["iri"] == _SEED_IRI
    assert buyer.metadata["source_kinds"] == ["document", "seed_graph"]


@pytest.mark.parametrize("search_type", list(SearchType), ids=lambda t: t.value)
def test_a_seed_graph_filter_on_an_index_without_the_fields(
    harness: StoreHarness,
    monkeypatch: pytest.MonkeyPatch,
    search_type: SearchType,
) -> None:
    # An index built before the fields were mapped, queried before an
    # ingestion maps them: OpenSearch 2.13 refuses a kNN filter on an
    # unmapped field. No item there is a seed graph's, so seed_graph and an
    # IRI match nothing, and document matches every item.
    harness.initialize()
    _earlier_index(
        harness, monkeypatch, "entities", ("iri", "source_kinds"), _entities()
    )
    _earlier_index(
        harness, monkeypatch, "relationships", ("source_kinds",), _relationships()
    )
    o = _prefixes(harness)
    both = [o.entities_index_prefix, o.relationships_index_prefix]
    results = _search(
        harness,
        *(
            _query("widgets", both, search_type=search_type, filters=filters)
            for filters in (
                {"source_kinds": "seed_graph"},
                {"source_kinds": "document"},
                {"source_kinds": ["document", "seed_graph"]},
                {"iri": _SEED_IRI},
            )
        ),
    )
    everything = ["e-buyer", "e-depot", "e-vendor", "r-ships", "r-supplies"]
    assert [sorted(r.source for r in hits) for hits in results] == [
        [],
        everything,
        everything,
        # An IRI applies to entities only: relationships are unfiltered.
        ["r-ships", "r-supplies"],
    ]


_SEED_UNIT = "sg-00000000-0000-0000-0000-000000000001"


def _seed_unit() -> TextUnit:
    """A seed graph's unit, worded like the corpus (its id says so)."""
    return TextUnit(
        id=_SEED_UNIT,
        text='{"kind":"edge","source":"Vendor","target":"Depot",'
        '"type":"SHIPS_WIDGETS_FROM"}',
        attributes={"filters": {"category": "logistics", "seed_graph": "procure"}},
    )


@pytest.mark.parametrize("search_type", list(SearchType), ids=lambda t: t.value)
def test_a_seed_graphs_units_are_never_text_hits(
    harness: StoreHarness, search_type: SearchType
) -> None:
    # Stored for their lineage, never retrieved as a text chunk: a search
    # (the kNN filter included) and a fetch by id leave them out, a
    # document's unit lacking the field is never excluded, and an ids-only
    # check still sees one (the filter check of the units an item cites).
    harness.initialize()
    units = [*_text_units(), _seed_unit()]
    assert harness.vector_indexer.index_text_units(units).failed_items == 0
    o = _prefixes(harness)
    text, entities = o.text_units_index_prefix, o.entities_index_prefix
    ids = ["t2", _SEED_UNIT]
    searched, fetched, together, checked = _search(
        harness,
        _query("Vendor ships widgets from the Depot", text, search_type=search_type),
        _query(
            "",
            text,
            search_type=search_type,
            top_k=2,
            retrieval_multiplier=1,
            filters={"id": ids, "attr_category": "logistics"},
        ),
        _query("Vendor widgets", [text, entities], search_type=search_type),
        _query(
            "",
            text,
            search_type=SearchType.LEXICAL,
            top_k=2,
            filters={"id": ids},
            source_fields=[],
        ),
    )
    assert searched and _SEED_UNIT not in {r.source for r in searched}
    assert [r.source for r in fetched] == ["t2"]
    assert _SEED_UNIT not in {r.source for r in together}
    assert sorted(r.source for r in checked) == sorted(ids)


@pytest.mark.parametrize("search_type", list(SearchType), ids=lambda t: t.value)
def test_text_searches_on_a_units_index_without_the_kind_field(
    harness: StoreHarness,
    monkeypatch: pytest.MonkeyPatch,
    search_type: SearchType,
) -> None:
    # A text-units index built before source_kind was mapped holds no seed
    # unit: OpenSearch 2.13 refuses a kNN filter on an unmapped field, so
    # its searches carry no exclusion and still find every unit.
    harness.initialize()
    _earlier_index(harness, monkeypatch, "text_units", ("source_kind",), _text_units())
    text = _prefixes(harness).text_units_index_prefix
    searched, fetched = _search(
        harness,
        _query("Vendor ships widgets", text, search_type=search_type, top_k=3),
        _query(
            "",
            text,
            search_type=search_type,
            top_k=3,
            retrieval_multiplier=1,
            filters={"id": ["t1", "t2", "t3"]},
        ),
    )
    assert {r.source for r in searched} >= {"t1", "t2"}
    assert sorted(r.source for r in fetched) == ["t1", "t2", "t3"]


def test_cli_filter_values_match_as_the_api_values(harness: StoreHarness) -> None:
    # run-rag --filters gives every value as a string; typed at the CLI they
    # select what the Python API's booleans and numbers select.
    from unified_kg_rag.application.cli.run_rag_chain import RAGChainRunner

    harness.initialize()
    entities = _entities()
    entities[0] = entities[0].model_copy(update={"in_schema": True})
    entities[1] = entities[1].model_copy(update={"in_schema": False})
    assert harness.vector_indexer.index_entities(entities).failed_items == 0
    entity = _prefixes(harness).entities_index_prefix
    api = [{"in_schema": False}, {"rank": 2}, {"in_schema": True, "rank": 3}]
    cli = [
        RAGChainRunner._parse_filters(pairs)
        for pairs in (["in_schema:false"], ["rank:2"], ["in_schema:yes", "rank:3"])
    ]
    assert cli == api
    results = _search(
        harness,
        *(_query("widgets", entity, filters=f) for f in api),
        *(_query("widgets", entity, filters=f) for f in cli),
    )
    by_query = [sorted(r.source for r in hits) for hits in results]
    assert by_query[:3] == [["e-buyer"], ["e-buyer"], ["e-vendor"]]
    assert by_query[3:] == by_query[:3]


def test_an_empty_scope_list_matches_nothing(harness: StoreHarness) -> None:
    # A strategy's own scope may leave nothing (``_ask_incident`` intersects
    # a caller source_id with the frontier): the retriever takes the empty
    # list (a caller's is refused before any search) and matches no hit,
    # with query text too (OpenSearch refused that beside a kNN query).
    _ingest(harness)
    o = _prefixes(harness)
    empty = {"source_id": []}
    results = _search(
        harness,
        _query("", o.relationships_index_prefix, filters=empty),
        *(
            _query("widgets", o.relationships_index_prefix, filters=empty).model_copy(
                update={"search_type": search_type}
            )
            for search_type in SearchType
        ),
    )
    assert results == [[]] * (1 + len(SearchType))


@pytest.mark.parametrize("search_type", list(SearchType), ids=lambda t: t.value)
def test_attribute_filter_skips_an_index_without_the_attribute(
    harness: StoreHarness, search_type: SearchType
) -> None:
    # Community reports and these entities carry no document attributes, so
    # OpenSearch never maps attr_category on them; 2.13 rejected a kNN filter
    # on it (400 "Rewrite first"), failing every vector and hybrid search.
    _ingest(harness)
    o = _prefixes(harness)
    every_index = [
        o.text_units_index_prefix,
        o.entities_index_prefix,
        o.community_reports_index_prefix,
    ]
    results = _search(
        harness,
        *(
            _query("widgets", prefixes, search_type=search_type, filters=filters)
            for prefixes in (o.community_reports_index_prefix, every_index)
            for filters in (
                {"attr_category": "logistics"},
                {"attributes.filters.category": "logistics"},
            )
        ),
    )
    assert [sorted(r.source for r in hits) for hits in results] == [
        [],
        [],
        ["t2"],
        ["t2"],
    ]


@pytest.mark.parametrize("search_type", list(SearchType), ids=lambda t: t.value)
def test_relationships_and_claims_are_filtered_by_their_documents(
    harness: StoreHarness, search_type: SearchType
) -> None:
    # The relationship and claim indexes carry their documents' filters, so
    # the store applies an attribute filter to them (they were searched
    # unfiltered, and only the strategy's text-unit check excluded them).
    h = harness
    h.initialize()
    edges = [
        r.model_copy(update={"attributes": {"filters": {"category": category}}})
        for r, category in zip(_relationships(), ("contract", "logistics"), strict=True)
    ]
    claims = [
        Claim(
            id=f"c-{category}",
            subject_id="e-vendor",
            subject_name="Vendor",
            object_name="",
            type="obligation",
            description=f"Vendor ships widgets ({category})",
            attributes={"filters": {"category": category}},
        )
        for category in ("contract", "logistics")
    ]
    assert h.vector_indexer.index_relationships(edges).failed_items == 0
    assert h.vector_indexer.index_claims(claims).failed_items == 0
    o = _prefixes(h)
    results = _search(
        h,
        *(
            _query("widgets", prefix, search_type=search_type, filters=filters)
            for prefix in (o.relationships_index_prefix, o.claims_index_prefix)
            for filters in (
                {"attr_category": "logistics"},
                {"attributes.filters.category": "logistics"},
                {"attr_category": "nomatch"},
            )
        ),
    )
    assert [sorted(r.source for r in hits) for hits in results] == [
        ["r-ships"],
        ["r-ships"],
        [],
        ["c-logistics"],
        ["c-logistics"],
        [],
    ]


_SECRET = {"category": "logistics", "clearance": "secret"}


def _filtered_items(filters: dict[str, Any]) -> tuple[Entity, Relationship, Claim]:
    attributes = {"filters": dict(filters)} if filters else None
    return (
        _entities()[0].model_copy(update={"attributes": attributes}),
        _relationships()[0].model_copy(update={"attributes": attributes}),
        Claim(
            id="c-supplies",
            subject_id="e-vendor",
            subject_name="Vendor",
            object_name="",
            type="obligation",
            description="Vendor supplies widgets",
            attributes=attributes,
        ),
    )


@pytest.mark.parametrize(
    "kept",
    [{"category": "contract"}, {}],
    ids=["other-filters", "no-filters"],
)
def test_a_lineage_update_clears_the_filter_keys_an_item_lost(
    harness: StoreHarness, kept: dict[str, Any]
) -> None:
    # Regression: a lineage update is a partial update, which keeps every
    # field it does not name, so the filters of a removed document stayed
    # on the entity, relationship and claim and still matched.
    h = harness
    h.initialize()
    indexer = h.vector_indexer
    entity, edge, claim = _filtered_items(_SECRET)
    for stats in (
        indexer.index_entities([entity]),
        indexer.index_relationships([edge]),
        indexer.index_claims([claim]),
    ):
        assert stats.failed_items == 0, stats.errors
    entity, edge, claim = _filtered_items(kept)
    for stats in (
        indexer.update_entity_lineage([entity]),
        indexer.update_relationship_lineage([edge]),
        indexer.update_claim_lineage([claim]),
    ):
        assert stats.failed_items == 0, stats.errors
    o = _prefixes(h)
    prefixes = (
        o.entities_index_prefix,
        o.relationships_index_prefix,
        o.claims_index_prefix,
    )
    filters = (
        {"attr_clearance": "secret"},
        {"attributes.filters.clearance": "secret"},
        {"attr_category": "logistics"},
        {"attr_category": "contract"},
    )
    results = _search(
        h,
        *(
            _query("widgets", prefix, search_type=SearchType.LEXICAL, filters=f)
            for prefix in prefixes
            for f in filters
        ),
    )
    found = [[r.source for r in hits] for hits in results]
    # A claim reads back with the document filters it stores, so a claim a
    # later run rewrites keeps them.
    (read,) = indexer.read_claims(["c-supplies"], suffix=_SUFFIX)
    assert (read.attributes or {}).get("filters") == (kept or None)
    assert found == [
        hit
        for item in ("e-vendor", "r-supplies", "c-supplies")
        for hit in [[], [], [], [item] if kept else []]
    ]


def test_pruning_communities_keeps_the_text_units_filters(
    harness: StoreHarness,
) -> None:
    # Regression: the prune of deleted communities' ids wrote the units it
    # built with no attributes through the filter-clearing update, nulling
    # every stored filter key: an unchanged document's units dropped out of
    # filtered retrieval for good, and later derivations lost the filters.
    h = harness
    h.initialize()
    units = [
        u.model_copy(update={"community_ids": ["c-gone", "c-kept"]})
        for u in _text_units()
    ]
    assert h.vector_indexer.index_text_units(units).failed_items == 0
    stats = h.vector_indexer.prune_text_unit_communities(["c-gone"], suffix=_SUFFIX)
    assert stats.failed_items == 0, stats.errors
    o = _prefixes(h)
    results = _search(
        h,
        *(
            _query(
                "", o.text_units_index_prefix, search_type=SearchType.LEXICAL, filters=f
            )
            for f in (
                {"attr_category": "logistics"},
                {"attributes.filters.category": "contract"},
                {"community_ids": "c-gone"},
                {"community_ids": "c-kept"},
            )
        ),
    )
    assert [sorted(r.source for r in hits) for hits in results] == [
        ["t2"],
        ["t1"],
        [],
        ["t1", "t2", "t3"],
    ]


def test_untranslated_korean_corpus_has_lexical_recall(harness: StoreHarness) -> None:
    # A Korean corpus with a Korean target is never translated, so only the
    # ``text`` field carries it, with the source-language analyzer (nori, the
    # embedded engine's bigram stand-in, or the configured cjk): "홍길동" must match inside
    # "홍길동으로부터" and "보증 기간" inside "보증기간은".
    def korean(config: Any) -> None:
        config.processing.translation.source_language = LanguageCode.KO
        config.processing.translation.target_language = LanguageCode.KO

    h = harness.derive(korean)
    units = [
        TextUnit(id="k1", text="가나다상사는 홍길동으로부터 공급계약서를 받았다."),
        TextUnit(id="k2", text="보증기간은 납품일로부터 2년이다."),
        TextUnit(id="k3", text="김철수는 가나다상사의 직원이다."),
    ]
    assert h.vector_indexer.index_text_units(units).failed_items == 0
    prefix = _prefixes(h).text_units_index_prefix
    person, warranty, contract, employee, other = _search(
        h,
        *(
            _query(text, prefix, search_type=SearchType.LEXICAL)
            for text in ("홍길동", "보증 기간", "공급 계약", "김철수", "김철민")
        ),
    )
    assert "k1" in {r.source for r in person}
    assert "k2" in {r.source for r in warranty}
    assert "k1" in {r.source for r in contract}
    assert employee[0].source == "k3"
    opensearch = h.config.indexing.opensearch
    nori = (
        opensearch.language_analyzers.get("ko", opensearch.default_analyzer) == "nori"
    )
    if harness.kind == "sqlite" or not nori:
        # The bigram analyzer (the embedded engine's stand-in, or cjk on a
        # domain without the nori plugin: the CDK stack maps ko to it)
        # shares "김철" between 김철민 and 김철수: a weaker match, never a
        # full one.
        assert {r.source for r in other} <= {"k3"}
        assert all((r.score or 0) < (employee[0].score or 0) for r in other)
    else:
        # nori keeps 김철민 one token: no fuzzy edit on Hangul, no hit.
        assert other == []


def test_additional_target_language_is_searchable(harness: StoreHarness) -> None:
    # Each translation is indexed with its own analyzer and searched lexically.
    def languages(config: Any) -> None:
        config.processing.translation.target_language = LanguageCode.EN
        config.processing.translation.additional_target_languages = [LanguageCode.KO]

    h = harness.derive(languages)
    unit = TextUnit(
        id="a1",
        text="The warranty period is two years.",
        translated_texts={
            "en": "The warranty period is two years.",
            "ko": "보증기간은 2년이다.",
        },
    )
    assert h.vector_indexer.index_text_units([unit]).failed_items == 0
    (hits,) = _search(
        h,
        _query(
            "보증 기간",
            _prefixes(h).text_units_index_prefix,
            search_type=SearchType.LEXICAL,
        ),
    )
    assert [r.source for r in hits] == ["a1"]


def test_hybrid_scores_are_normalized_and_follow_the_weights(
    harness: StoreHarness,
) -> None:
    # Lexical and vector search rank this corpus differently, so fusing with
    # the weights swapped puts the other search's order first. BM25 favours
    # "rare", the one document with the query's rare terms; the bag-of-words
    # cosine favours the short documents of the common words.
    harness.initialize()
    units = [TextUnit(id="rare", text="Vendor ship zebra yak xylophone walrus")]
    units += [
        TextUnit(id=f"common{i}", text=f"which does which does filler{i}")
        for i in range(6)
    ]
    assert harness.vector_indexer.index_text_units(units).failed_items == 0
    prefix = _prefixes(harness).text_units_index_prefix
    text = "Which widgets does Vendor ship?"

    def weighted(lexical: float, vector: float) -> StoreHarness:
        def change(config: Any) -> None:
            config.search.hybrid.lexical_weight = lexical
            config.search.hybrid.vector_weight = vector

        h = harness.derive(change)
        h.initialize()
        return h

    (hybrid,) = _search(harness, _query(text, prefix, search_type=SearchType.HYBRID))
    assert hybrid
    assert all(0.0 <= (r.score or 0.0) <= 1.0 for r in hybrid)
    assert max(r.score or 0.0 for r in hybrid) > 0.5

    lexical, vector = _search(
        harness,
        _query(text, prefix, search_type=SearchType.LEXICAL),
        _query(text, prefix, search_type=SearchType.VECTOR),
    )
    (lexical_only,) = _search(
        weighted(1.0, 0.0), _query(text, prefix, search_type=SearchType.HYBRID)
    )
    (vector_only,) = _search(
        weighted(0.0, 1.0), _query(text, prefix, search_type=SearchType.HYBRID)
    )
    assert lexical[0].source == "rare"
    assert vector[0].source != "rare"
    # One sub-query weighted out: the fused order is the other's (min-max
    # keeps the order) and its best hit scores 1.
    assert [r.source for r in lexical_only][: len(lexical)] == [
        r.source for r in lexical
    ]
    assert [r.source for r in vector_only][: len(vector)] == [r.source for r in vector]
    assert lexical_only[0].score == pytest.approx(1.0)
    assert vector_only[0].score == pytest.approx(1.0)


def test_hits_carry_their_section_type_and_relationship_endpoints(
    harness: StoreHarness,
) -> None:
    _ingest(harness)
    (hits,) = _search(
        harness, _query("widgets Vendor", search_type=SearchType.LEXICAL, top_k=20)
    )
    by_source = {r.source: r for r in hits}
    assert {
        source: by_source[source].retriever_type
        for source in ("t1", "e-vendor", "r-supplies", "cr1")
    } == {
        "t1": "text",
        "e-vendor": "entity",
        "r-supplies": "relationship",
        "cr1": "community",
    }
    # The edge's type, as the graph labels it (RELATED_TO when untyped).
    assert "Relationship: Vendor -[SUPPLIES]-> Buyer" in by_source["r-supplies"].content
    assert "Relationship: Vendor -[RELATED_TO]-> Depot" in by_source["r-ships"].content
    assert all(not any(k.endswith("_embedding") for k in r.metadata) for r in hits)


def test_query_with_another_embedding_model_is_refused(harness: StoreHarness) -> None:
    _ingest(harness)
    prefix = _prefixes(harness).text_units_index_prefix
    query = _query("Vendor widgets", prefix)
    (hits,) = _search(harness, query)
    assert hits
    other_model = harness.derive(
        lambda c: setattr(c.models.embedding, "model_id", "another-model")
    )
    with pytest.raises(ConfigurationError, match="'another-model'"):
        _search(other_model, query)
    other_dimension = harness.derive(embedding_factory=HashingEmbeddingFactory(32))
    with pytest.raises(ConfigurationError, match=r"dimension 64.*dimension 32"):
        _search(other_dimension, query)

    # An index that recorded no model: the store's own refusal of the vector.
    def skip_check(retriever: Any) -> None:
        retriever._embedding_checked_aliases.add(retriever._get_name(prefix, _SUFFIX))

    with pytest.raises(ConfigurationError, match="invalid dimension: 32"):
        other_dimension.retrieve(RetrieverRole.DOCUMENT, query, prepare=skip_check)


def test_query_of_a_never_ingested_suffix_raises_index_not_found(
    harness: StoreHarness,
) -> None:
    _ingest(harness)
    never = harness.suffix("never")
    with pytest.raises(
        IndexNotFoundError, match=f"No indices found for namespace '{never}'"
    ):
        _search(
            harness,
            SearchQuery(
                query="widgets",
                suffix=never,
                index_prefixes=[_prefixes(harness).entities_index_prefix],
            ),
        )


def test_search_results_are_deterministic(harness: StoreHarness) -> None:
    _ingest(harness)
    queries = [
        _query("Which widgets does Vendor supply?", search_type=search_type)
        for search_type in SearchType
    ]
    first = _search(harness, *queries)
    second = _search(harness, *queries)

    def ranked(results: list[list[RetrievalResult]]) -> list[list[tuple[str, float]]]:
        return [
            [(r.source, round(r.score or 0.0, 6)) for r in hits] for hits in results
        ]

    assert ranked(first) == ranked(second)
    for search_type, hits in zip(SearchType, first, strict=True):
        assert {"t1", "e-vendor"} <= {r.source for r in hits}, search_type


# --- graph expansion ---------------------------------------------------------


def _graph_retrieve(
    h: StoreHarness, *queries: SearchQuery
) -> list[list[RetrievalResult]]:
    return h.retrieve(RetrieverRole.GRAPH, *queries)


def test_graph_expansion_returns_seeds_first_then_distance_bands(
    graph_harness: StoreHarness,
) -> None:
    # Each seed has its own neighbours; one traversal-wide limit used to let
    # the first seeds' neighbourhoods consume it, and the seeds themselves
    # were never emitted.
    h = graph_harness.derive(
        lambda c: setattr(c.search.graph_expansion, "traversal_fetch_multiplier", 1)
    )
    seeds = [f"seed{i}" for i in range(4)]
    near = {seed: [f"{seed}-n{j}" for j in range(4)] for seed in seeds}
    far = {seed: f"{seed}-far" for seed in seeds}
    ids = seeds + [n for group in near.values() for n in group] + list(far.values())
    entities = [
        Entity(id=i, name=i, type="ORG", description=f"{i} description", rank=1)
        for i in ids
    ]
    edges = [(seed, n) for seed, group in near.items() for n in group] + [
        (group[0], far[seed]) for seed, group in near.items()
    ]
    relationships = [
        Relationship(
            id=f"r-{a}-{b}",
            source_id=a,
            target_id=b,
            source_name=a,
            target_name=b,
            description=f"{a} works with {b}",
        )
        for a, b in edges
    ]
    assert h.graph_indexer.index_entities(entities).failed_items == 0
    assert h.graph_indexer.index_relationships(relationships).failed_items == 0

    budgeted, wide = _graph_retrieve(
        h,
        SearchQuery(query="", suffix=_SUFFIX, top_k=8, filters={"id": seeds}),
        SearchQuery(query="", suffix=_SUFFIX, top_k=100, filters={"id": seeds[:1]}),
    )
    scores = {r.source: r.score or 0.0 for r in budgeted}
    # Every seed comes back at proximity 1.0 (equal ranks -> importance 1.0).
    assert all(scores.get(seed) == 1.0 for seed in seeds), scores
    # 8 new entities split over 4 seeds: 2 neighbours each, none starved.
    for seed, group in near.items():
        found = [n for n in group if n in scores]
        assert len(found) == 2, (seed, sorted(scores))
        assert all(0 < scores[n] < 1.0 for n in found)

    # From one seed: the seed, then its four neighbours, then the one entity
    # two hops out, each distance in its own score band.
    ranked = [r.source for r in wide]
    assert ranked[0] == "seed0"
    assert set(ranked[1:5]) == set(near["seed0"])
    assert ranked[5] == far["seed0"]
    bands = {r.source: r.score or 0.0 for r in wide}
    assert min(bands[n] for n in near["seed0"]) > bands[far["seed0"]] > 0
    assert len(wide) == 6


def test_graph_expansion_projects_the_entities_communities(
    graph_harness: StoreHarness,
) -> None:
    # Local search's report_selection: membership reads the communities an
    # expanded entity belongs to off the graph (the entities index holds none).
    h = graph_harness
    entities = [
        Entity(id="hub", name="hub", type="ORG", description="d", community_ids=["c1"]),
        Entity(
            id="both",
            name="both",
            type="ORG",
            description="d",
            community_ids=["c1", "c2"],
        ),
        Entity(id="none", name="none", type="ORG", description="d"),
    ]
    relationships = [
        Relationship(
            id=f"r-hub-{b}",
            source_id="hub",
            target_id=b,
            source_name="hub",
            target_name=b,
            description=f"hub works with {b}",
        )
        for b in ("both", "none")
    ]
    assert h.graph_indexer.index_entities(entities).failed_items == 0
    assert h.graph_indexer.index_relationships(relationships).failed_items == 0

    (expanded,) = _graph_retrieve(
        h, SearchQuery(query="", suffix=_SUFFIX, top_k=10, filters={"id": ["hub"]})
    )

    def communities(result: RetrievalResult) -> list[str]:
        # A graph store unwraps a one-element list to its value.
        ids = (result.metadata or {}).get("community_ids") or []
        return sorted([ids] if isinstance(ids, str) else ids)

    assert {r.source: communities(r) for r in expanded} == {
        "hub": ["c1"],
        "both": ["c1", "c2"],
        "none": [],
    }


def test_graph_expansion_projects_types_and_keeps_one_element_lists(
    graph_harness: StoreHarness,
) -> None:
    # A walked entity showed no type (the projection left it out), and an
    # entity in one text unit or one community came back with the id as a
    # str, where the entities index returns a list.
    h = graph_harness
    entities = [
        Entity(
            id="hub",
            name="hub",
            type="ORG",
            description="d",
            text_unit_ids=["t1"],
            community_ids=["c1"],
        ),
        Entity(
            id="leaf",
            name="leaf",
            type="LOCATION",
            description="d",
            text_unit_ids=["t1", "t2"],
            community_ids=["c1", "c2"],
        ),
    ]
    relationships = [
        Relationship(
            id="r-hub-leaf",
            source_id="hub",
            target_id="leaf",
            source_name="hub",
            target_name="leaf",
            description="hub works with leaf",
        )
    ]
    assert h.graph_indexer.index_entities(entities).failed_items == 0
    assert h.graph_indexer.index_relationships(relationships).failed_items == 0

    (expanded,) = _graph_retrieve(
        h, SearchQuery(query="", suffix=_SUFFIX, top_k=10, filters={"id": ["hub"]})
    )
    shapes = {
        r.source: (
            (r.metadata or {}).get("type"),
            sorted((r.metadata or {}).get("text_unit_ids")),
            sorted((r.metadata or {}).get("community_ids")),
            r.content.splitlines()[1],
        )
        for r in expanded
    }
    assert shapes == {
        "hub": ("ORG", ["t1"], ["c1"], "Type: ORG"),
        "leaf": ("LOCATION", ["t1", "t2"], ["c1", "c2"], "Type: LOCATION"),
    }
    for result in expanded:
        metadata = result.metadata or {}
        assert isinstance(metadata["text_unit_ids"], list)
        assert isinstance(metadata["community_ids"], list)


def test_reports_are_fetched_by_community_id(harness: StoreHarness) -> None:
    # The membership fetch: no text, a community_id list (local search).
    _ingest(harness)
    harness.vector_indexer.upsert_community_reports(
        [
            CommunityReport(
                id="cr2", community_id="c2", name="Gears", summary="s", full_content="f"
            )
        ]
    )
    (hits,) = _search(
        harness,
        _query(
            "",
            _prefixes(harness).community_reports_index_prefix,
            search_type=SearchType.LEXICAL,
            top_k=5,
            filters={"community_id": ["c2", "c9"]},
        ),
    )
    assert [(h.source, (h.metadata or {}).get("community_id")) for h in hits] == [
        ("cr2", "c2")
    ]


def test_graph_expansion_budget_caps_each_seed_breadth_first(
    graph_harness: StoreHarness,
) -> None:
    # Neptune applied the per-seed budget (a limit() inside repeat()) to each
    # traverser of each hop: on this tree of fan-out 8 a budget of 5 fetched
    # 5 + 25 entities. The budget caps the seed's total, hop 1 first.
    def change(config: Any) -> None:
        config.search.graph_expansion.traversal_fetch_multiplier = 1  # no cut
        config.search.graph_expansion.max_hops = 2

    h = graph_harness.derive(change)
    near = [f"n{i}" for i in range(8)]
    far = [f"{n}-f{j}" for n in near for j in range(8)]
    entities = [
        Entity(id=i, name=i, type="ORG", description=f"{i} description", rank=1)
        for i in ["root", *near, *far]
    ]
    edges = [("root", n) for n in near] + [(f.split("-")[0], f) for f in far]
    relationships = [
        Relationship(
            id=f"r-{a}-{b}",
            source_id=a,
            target_id=b,
            source_name=a,
            target_name=b,
            description=f"{a} works with {b}",
        )
        for a, b in edges
    ]
    assert h.graph_indexer.index_entities(entities).failed_items == 0
    assert h.graph_indexer.index_relationships(relationships).failed_items == 0

    within_hop_one, across_hops = _graph_retrieve(
        h,
        *(
            SearchQuery(
                query="",
                suffix=_SUFFIX,
                top_k=top_k,
                retrieval_multiplier=1,
                filters={"id": ["root"]},
            )
            for top_k in (5, 12)
        ),
    )
    first = [r.source for r in within_hop_one]
    assert first[0] == "root"
    assert len(first) == 6 and set(first[1:]) <= set(near), first
    wide = [r.source for r in across_hops]
    assert len(wide) == 13, wide
    assert set(wide[1:9]) == set(near) and set(wide[9:]) <= set(far), wide


def test_graph_expansion_splits_the_budget_by_the_seed_weights(
    graph_harness: StoreHarness,
) -> None:
    # Local search weights its seeds by score (seed_shares): 8 entities split
    # 3:1 reach 6 and 2, where an even split reached 4 and 4. On Gremlin the
    # seeds of each share go in a traversal of their own.
    def change(config: Any) -> None:
        config.search.graph_expansion.traversal_fetch_multiplier = 1  # no cut
        config.search.graph_expansion.max_hops = 1

    h = graph_harness.derive(change)
    leaves = {seed: [f"{seed}-n{i}" for i in range(8)] for seed in ("a", "b")}
    entities = [
        Entity(id=i, name=i, type="ORG", description=f"{i} description", rank=1)
        for i in ["a", "b", *leaves["a"], *leaves["b"]]
    ]
    relationships = [
        Relationship(
            id=f"r-{seed}-{leaf}",
            source_id=seed,
            target_id=leaf,
            source_name=seed,
            target_name=leaf,
            description=f"{seed} works with {leaf}",
        )
        for seed, names in leaves.items()
        for leaf in names
    ]
    assert h.graph_indexer.index_entities(entities).failed_items == 0
    assert h.graph_indexer.index_relationships(relationships).failed_items == 0

    weighted, even = _graph_retrieve(
        h,
        *(
            SearchQuery(
                query="",
                suffix=_SUFFIX,
                top_k=8,
                retrieval_multiplier=1,
                filters={"id": ["a", "b"]},
                seed_weights=weights,
            )
            for weights in ({"a": 0.9, "b": 0.3}, None)
        ),
    )

    def reached(results: list[RetrievalResult]) -> list[int]:
        sources = {str(r.source) for r in results}
        return [len(sources & set(leaves[seed])) for seed in ("a", "b")]

    assert reached(weighted) == [6, 2]
    assert reached(even) == [4, 4]


def test_graph_expansion_filters_and_is_deterministic(
    graph_harness: StoreHarness,
) -> None:
    harness = graph_harness
    entities = [
        Entity(id="a", name="A", type="ORG", rank=2, attributes={"role": "vendor"}),
        Entity(id="b", name="B", type="ORG", rank=1, attributes={"role": "buyer"}),
        Entity(id="c", name="C", type="LOCATION", rank=1),
    ]
    relationships = [
        Relationship(id="ab", source_id="a", target_id="b", description="a-b"),
        Relationship(id="ac", source_id="a", target_id="c", description="a-c"),
    ]
    assert harness.graph_indexer.index_entities(entities).failed_items == 0
    assert harness.graph_indexer.index_relationships(relationships).failed_items == 0
    queries = [
        SearchQuery(query="", suffix=_SUFFIX, filters={"id": ["a"]}),
        SearchQuery(query="", suffix=_SUFFIX, filters={"id": ["a"], "type": "ORG"}),
        # An entity's own attribute is strict, as on the entities index.
        SearchQuery(
            query="",
            suffix=_SUFFIX,
            filters={"id": ["a"], "attributes.role": "vendor"},
        ),
    ]
    first = _graph_retrieve(harness, *queries)
    assert [sorted(r.source for r in hits) for hits in first] == [
        ["a", "b", "c"],
        ["a", "b"],
        ["a"],
    ]
    second = _graph_retrieve(harness, *queries)
    assert [[(r.source, r.score) for r in hits] for hits in first] == [
        [(r.source, r.score) for r in hits] for hits in second
    ]


def test_graph_expansion_filters_on_the_schema_annotations(
    graph_harness: StoreHarness,
) -> None:
    harness = graph_harness
    iri = "https://example.org/onto#Organization"
    entities = [
        Entity(id="a", name="A", type="org", rank=2, in_schema=True, type_iri=iri),
        Entity(id="b", name="B", type="vendor", rank=1, in_schema=False),
        Entity(id="c", name="C", type="org", rank=1, in_schema=True, type_iri=iri),
        # Written with no schema in effect: no annotation.
        Entity(id="d", name="D", type="org", rank=1),
    ]
    relationships = [
        Relationship(id=f"a{t}", source_id="a", target_id=t, description=f"a-{t}")
        for t in "bcd"
    ]
    assert harness.graph_indexer.index_entities(entities).failed_items == 0
    assert harness.graph_indexer.index_relationships(relationships).failed_items == 0
    results = _graph_retrieve(
        harness,
        SearchQuery(
            query="", suffix=_SUFFIX, filters={"id": ["a"], "in_schema": False}
        ),
        SearchQuery(query="", suffix=_SUFFIX, filters={"id": ["a"], "in_schema": True}),
        SearchQuery(query="", suffix=_SUFFIX, filters={"id": ["a"], "type_iri": iri}),
    )
    # The seed passes the filter too (as for ``type``).
    assert [sorted(r.source for r in hits) for hits in results] == [
        ["b"],
        ["a", "c"],
        ["a", "c"],
    ]


def test_graph_expansion_filters_on_the_source_kinds_and_iri(
    graph_harness: StoreHarness,
) -> None:
    harness = graph_harness
    iri = "https://example.org/procure#c"
    entities = [
        Entity(id="a", name="A", type="org", rank=2),
        Entity(id="b", name="B", type="org", rank=1, source_kinds=["seed_graph"]),
        Entity(
            id="c",
            name="C",
            type="org",
            rank=1,
            iri=iri,
            source_kinds=["document", "seed_graph"],
        ),
        # No seed graph states it: document evidence only.
        Entity(id="d", name="D", type="org", rank=1),
    ]
    relationships = [
        Relationship(id=f"a{t}", source_id="a", target_id=t, description=f"a-{t}")
        for t in "bcd"
    ]
    assert harness.graph_indexer.index_entities(entities).failed_items == 0
    assert harness.graph_indexer.index_relationships(relationships).failed_items == 0
    results = _graph_retrieve(
        harness,
        *(
            SearchQuery(query="", suffix=_SUFFIX, filters={"id": ["a"], **filters})
            for filters in (
                {"source_kinds": "seed_graph"},
                {"source_kinds": "document"},
                {"source_kinds": "Document"},
                {"source_kinds": ["document", "seed_graph"]},
                {"iri": iri},
            )
        ),
    )
    # The seed is filtered as the others: a holds document evidence only.
    assert [sorted(r.source for r in hits) for hits in results] == [
        ["b", "c"],
        ["a", "c", "d"],
        ["a", "c", "d"],
        ["a", "b", "c", "d"],
        ["c"],
    ]


def test_graph_expansion_returns_the_seed_graph_fields(
    graph_harness: StoreHarness,
) -> None:
    # A reached vertex's iri and source_kinds name a seed fact's provenance
    # in the sources; a vertex no seed graph states comes back as before.
    harness = graph_harness
    iri = "https://example.org/procure#port"
    entities = [
        Entity(id="a", name="A", type="org", rank=1),
        Entity(
            id="p",
            name="Port",
            type="location",
            rank=0,
            iri=iri,
            source_kinds=["seed_graph"],
        ),
        Entity(
            id="v",
            name="Vendor",
            type="org",
            rank=1,
            source_kinds=["document", "seed_graph"],
        ),
    ]
    relationships = [
        Relationship(id=f"a{t}", source_id="a", target_id=t, description=f"a-{t}")
        for t in "pv"
    ]
    assert harness.graph_indexer.index_entities(entities).failed_items == 0
    assert harness.graph_indexer.index_relationships(relationships).failed_items == 0
    (results,) = _graph_retrieve(
        harness, SearchQuery(query="", suffix=_SUFFIX, filters={"id": ["a"]})
    )
    found = {r.source: r.metadata for r in results}
    assert set(found) == {"a", "p", "v"}
    assert found["p"]["iri"] == iri
    # A list however many kinds it holds: Gremlin returns a one-element
    # vertex list as its value, which a reader of the sources must not see.
    assert found["p"]["source_kinds"] == ["seed_graph"]
    assert sorted(found["v"]["source_kinds"]) == ["document", "seed_graph"]
    assert "iri" not in found["v"]
    assert not {"iri", "source_kinds"} & set(found["a"])


def test_graph_expansion_filters_cli_values_as_the_api_values(
    graph_harness: StoreHarness,
) -> None:
    # in_schema:false and rank:1 from run-rag reached the traversal as the
    # strings "false" and "1", which no vertex property equals: graph
    # expansion matched nothing where the Python API's False and 1 matched.
    from unified_kg_rag.application.cli.run_rag_chain import RAGChainRunner

    harness = graph_harness
    entities = [
        Entity(id="a", name="A", type="org", rank=2, in_schema=True),
        Entity(id="b", name="B", type="vendor", rank=1, in_schema=False),
        Entity(id="c", name="C", type="org", rank=1, in_schema=True),
        Entity(id="d", name="D", type="org", rank=3),
    ]
    relationships = [
        Relationship(id=f"a{t}", source_id="a", target_id=t, description=f"a-{t}")
        for t in "bcd"
    ]
    assert harness.graph_indexer.index_entities(entities).failed_items == 0
    assert harness.graph_indexer.index_relationships(relationships).failed_items == 0
    pairs = (["in_schema:false"], ["rank:1"], ["in_schema:TRUE", "rank:1"])
    api: list[dict[str, Any]] = [
        {"in_schema": False},
        {"rank": 1},
        {"in_schema": True, "rank": 1},
    ]
    cli = [RAGChainRunner._parse_filters(list(p)) for p in pairs]
    assert cli == api
    # A library caller's strings, given to the retriever as they are.
    raw = [dict(pair.split(":", 1) for pair in p) for p in pairs]
    results = _graph_retrieve(
        harness,
        *(
            SearchQuery(query="", suffix=_SUFFIX, filters={"id": ["a"], **f})
            for f in (*api, *cli, *raw)
        ),
    )
    by_query = [sorted(r.source for r in hits) for hits in results]
    assert by_query[:3] == [["b"], ["b", "c"], ["c"]]
    assert by_query[3:6] == by_query[:3]
    assert by_query[6:] == by_query[:3]


def test_graph_expansion_does_not_depend_on_the_edge_write_order(
    graph_harness: StoreHarness,
) -> None:
    # A hub's max_results_per_hop neighbours were the first the store kept,
    # and of two equally short paths the first to arrive: two builds of one
    # graph, edges written in another order, expanded to other entities and
    # paths. Every backend takes the first neighbours by id.
    def change(suffix: str) -> Any:
        def apply(config: Any) -> None:
            config.indexing.additional_suffix = suffix
            config.search.graph_expansion.max_results_per_hop = 3
            config.search.graph_expansion.max_hops = 1
            config.search.graph_expansion.traversal_fetch_multiplier = 1

        return apply

    near = [f"n{i:02d}" for i in range(10)]
    entities = [
        Entity(id=i, name=i.upper(), type="ORG", rank=1)
        for i in ["hub", "s1", "s2", "x", *near]
    ]
    edges = [("hub", n) for n in near] + [("s1", "x"), ("s2", "x")]
    relationships = [
        Relationship(id=f"r-{a}-{b}", source_id=a, target_id=b, description=a + b)
        for a, b in edges
    ]
    queries = [
        SearchQuery(
            query="",
            suffix=_SUFFIX,
            top_k=10,
            retrieval_multiplier=1,
            filters={"id": seeds},
        )
        for seeds in (["hub"], ["s2", "s1"])
    ]
    results = []
    # Suffixes of this harness's own: two backends' runs of this test share
    # one store server under xdist.
    for suffix, order in ((f"{graph_harness.tag}a", 1), (f"{graph_harness.tag}b", -1)):
        h = graph_harness.derive(change(suffix))
        assert h.graph_indexer.index_entities(entities[::order]).failed_items == 0
        assert (
            h.graph_indexer.index_relationships(relationships[::order]).failed_items
            == 0
        )
        results.append(
            [
                [(r.source, r.score, r.content) for r in hits]
                for hits in _graph_retrieve(h, *queries)
            ]
        )
    assert results[0] == results[1]
    hub, shared = results[0]
    assert [source for source, *_ in hub] == ["hub", "n00", "n01", "n02"]
    # Of two equally short paths, the one from the better-ranked seed (the
    # caller's first), not the first by content.
    (x,) = [content for source, _, content in shared if source == "x"]
    assert x.endswith("Path: S2 -> X"), x


def test_graph_expansion_and_edges_stay_in_their_suffix(
    graph_harness: StoreHarness,
) -> None:
    # Content-hash ids collide across suffixes (tenants): the same entity and
    # relationship ids in two suffixes, linked differently. An expansion or
    # a neighbourhood read in one suffix must neither return the other's
    # entities nor walk its edges (only the SQLite store was tested).
    h = graph_harness
    other = h.suffix("tenant")

    def scoped(items: list[Any], suffix: str) -> list[Any]:
        for item in items:
            item.attributes = {**(item.attributes or {}), "index": suffix}
        return items

    def graph(suffix: str, edges: list[tuple[str, str, str]]) -> None:
        ids = sorted({end for _, a, b in edges for end in (a, b)})
        entities = [
            Entity(id=i, name=i.upper(), type="ORG", rank=1, description=suffix)
            for i in ids
        ]
        relationships = [
            Relationship(id=rel, source_id=a, target_id=b, description=f"{a} {b}")
            for rel, a, b in edges
        ]
        stats = h.graph_indexer.upsert_entities(scoped(entities, suffix))
        assert stats.failed_items == 0, stats.errors
        stats = h.graph_indexer.upsert_relationships(scoped(relationships, suffix))
        assert stats.failed_items == 0, stats.errors

    # The same relationship id r1 links hub to a1 here and to b1 there.
    graph(_SUFFIX, [("r1", "hub", "a1"), ("r2", "hub", "a2")])
    graph(other, [("r1", "hub", "b1"), ("r3", "b1", "far")])

    mine, theirs = _graph_retrieve(
        h,
        SearchQuery(query="", suffix=_SUFFIX, top_k=20, filters={"id": ["hub"]}),
        SearchQuery(query="", suffix=other, top_k=20, filters={"id": ["hub"]}),
    )
    assert {r.source for r in mine} == {"hub", "a1", "a2"}
    assert {r.source for r in theirs} == {"hub", "b1", "far"}

    async def edges(suffix: str) -> Any:
        assert h.graph_retriever is not None
        retriever = h.graph_retriever()
        try:
            return await retriever.aneighbourhood_edges(
                ["hub", "a1", "a2", "b1", "far"],
                SearchQuery(query="", suffix=suffix),
                per_vertex=50,
            )
        finally:
            await retriever.aclose()

    def pairs(suffix: str) -> set[tuple[str, str, str]]:
        found = asyncio.run(edges(suffix))
        assert found is not None
        return {(e.id, e.source_id, e.target_id) for e in found}

    assert pairs(_SUFFIX) == {("r1", "hub", "a1"), ("r2", "hub", "a2")}
    assert pairs(other) == {("r1", "hub", "b1"), ("r3", "b1", "far")}


# --- neighbourhood edges (the PageRank graph, docs/design.md §6.4) -----------


def _edges_within(
    h: StoreHarness, ids: list[str], per_vertex: int = 50, **fields: Any
) -> list[tuple[str, str, str, float, list[str] | None]]:
    """``aneighbourhood_edges`` on a fresh graph retriever."""

    async def run() -> Any:
        assert h.graph_retriever is not None
        retriever = h.graph_retriever()
        try:
            return await retriever.aneighbourhood_edges(
                ids,
                SearchQuery(query="", suffix=_SUFFIX, **fields),
                per_vertex=per_vertex,
            )
        finally:
            await retriever.aclose()

    edges = asyncio.run(run())
    assert edges is not None
    return [(e.id, e.source_id, e.target_id, e.weight, e.source_kinds) for e in edges]


def _connect(h: StoreHarness, edges: list[tuple[str, str, str]], **fields: Any) -> None:
    ids = sorted({end for _, a, b in edges for end in (a, b)})
    entities = [Entity(id=i, name=i.upper(), type="ORG", rank=1) for i in ids]
    relationships = [
        Relationship(id=rel, source_id=a, target_id=b, description=f"{a} {b}", **fields)
        for rel, a, b in edges
    ]
    assert h.graph_indexer.index_entities(entities).failed_items == 0
    assert h.graph_indexer.index_relationships(relationships).failed_items == 0


def test_neighbourhood_edges_are_the_relationships_within_the_set(
    graph_harness: StoreHarness,
) -> None:
    h = graph_harness
    _connect(
        h,
        [
            ("r-ab", "a", "b"),
            ("r-bc", "b", "c"),
            ("r-cd", "c", "d"),  # d is outside the set
            ("r-ca1", "c", "a"),  # two typed relationships of one pair
            ("r-ca2", "c", "a"),
        ],
        weight=2.0,
    )
    assert _edges_within(h, ["a", "b", "c"]) == [
        ("r-ab", "a", "b", 2.0, None),
        ("r-bc", "b", "c", 2.0, None),
        ("r-ca1", "c", "a", 2.0, None),
        ("r-ca2", "c", "a", 2.0, None),
    ]
    # A vertex alone, or one the store does not hold, has no edges within.
    assert _edges_within(h, ["a"]) == []
    assert _edges_within(h, ["a", "missing"]) == []


def test_neighbourhood_edges_keep_each_vertex_first_edges_by_id(
    graph_harness: StoreHarness,
) -> None:
    # Two hubs share five leaves; with one edge a vertex, each leaf keeps its
    # first by id (to h1) and each hub its own first: the same set on every
    # backend, whatever order the edges were written in.
    h = graph_harness
    leaves = [f"n{i}" for i in range(5)]
    edges = [(f"r-{hub}-{n}", hub, n) for n in leaves for hub in ("h2", "h1")]
    _connect(h, edges[::-1])
    kept = _edges_within(h, ["h1", "h2", *leaves], per_vertex=1)
    assert [edge_id for edge_id, *_ in kept] == [
        *(f"r-h1-{n}" for n in leaves),
        "r-h2-n0",
    ]


def test_neighbourhood_edges_follow_a_source_kinds_filter(
    graph_harness: StoreHarness,
) -> None:
    h = graph_harness
    entities = [Entity(id=i, name=i.upper(), type="ORG", rank=1) for i in "abcd"]
    relationships = [
        Relationship(id="r-doc", source_id="a", target_id="b", description="ab"),
        Relationship(
            id="r-seed",
            source_id="a",
            target_id="c",
            description="ac",
            source_kinds=["seed_graph"],
        ),
        Relationship(
            id="r-both",
            source_id="a",
            target_id="d",
            description="ad",
            source_kinds=["document", "seed_graph"],
        ),
    ]
    assert h.graph_indexer.index_entities(entities).failed_items == 0
    assert h.graph_indexer.index_relationships(relationships).failed_items == 0

    def ids(**filters: Any) -> list[str]:
        return [e[0] for e in _edges_within(h, list("abcd"), filters=filters or None)]

    assert sorted(ids()) == ["r-both", "r-doc", "r-seed"]
    assert sorted(ids(source_kinds="document")) == ["r-both", "r-doc"]
    assert sorted(ids(source_kinds="Seed_Graph")) == ["r-both", "r-seed"]
    assert sorted(ids(source_kinds=["document", "seed_graph"])) == [
        "r-both",
        "r-doc",
        "r-seed",
    ]
    kinds = {e[0]: e[4] for e in _edges_within(h, list("abcd"))}
    assert kinds["r-doc"] is None
    assert kinds["r-seed"] == ["seed_graph"]
    assert kinds["r-both"] == ["document", "seed_graph"]


def test_the_relationships_index_gives_the_graphs_neighbourhood_edges(
    graph_harness: StoreHarness,
) -> None:
    # Under a document filter the strategy reads the edges from the
    # relationships index: the same edges as the graph for a filter every
    # document passes, none of an excluded document's.
    h = graph_harness
    h.initialize()
    edges = [("r-ab", "a", "b"), ("r-bc", "b", "c"), ("r-cx", "c", "x")]
    _connect(h, edges)
    relationships = [
        Relationship(
            id=rel,
            source_id=a,
            target_id=b,
            description=f"{a} {b}",
            attributes={"filters": {"category": "kept" if rel != "r-bc" else "other"}},
        )
        for rel, a, b in edges
    ]
    assert h.vector_indexer.index_relationships(relationships).failed_items == 0
    assert h.vector_retriever is not None and h.graph_retriever is not None

    async def run(filters: dict[str, Any] | None) -> list[str]:
        assert h.vector_retriever is not None and h.graph_retriever is not None
        documents, graph = h.vector_retriever(), h.graph_retriever()
        config = h.config.model_copy(deep=True)
        config.providers.rerank.kind = "none"  # no model is built
        strategy = LocalSearchStrategy(
            config,
            {RetrieverRole.DOCUMENT.value: documents, RetrieverRole.GRAPH.value: graph},
        )
        try:
            found = await strategy._neighbourhood_edges(
                SearchQuery(query="", suffix=_SUFFIX, filters=filters),
                ["a", "b", "c"],
                50,
            )
        finally:
            await documents.aclose()
            await graph.aclose()
        return [e.id for e in found]

    assert asyncio.run(run(None)) == ["r-ab", "r-bc"]
    assert asyncio.run(run({"attr_category": ["kept", "other"]})) == ["r-ab", "r-bc"]
    assert asyncio.run(run({"attr_category": "kept"})) == ["r-ab"]


def test_the_relationships_index_gives_a_hubs_neighbourhood_edges(
    graph_harness: StoreHarness, caplog: pytest.LogCaptureFixture, monkeypatch
) -> None:
    # Regression (real Neptune): the relationships index, which Neptune
    # deployments always read the PageRank graph from, returned at most one
    # page (indexing.opensearch.max_query_size, 100) of edges for the whole
    # vertex set: a hub with 499 edges within the set came back with 100.
    # Each vertex keeps its first per_vertex edges by id, as on the graph.
    h = graph_harness
    h.initialize()
    page = h.config.indexing.opensearch.max_query_size
    leaves = [f"n{i:03d}" for i in range(page + 50)]
    edges = [(f"r-hub-{n}", "hub", n) for n in leaves]
    # A second hub the leaves point at, and edges among the first leaves.
    edges += [(f"r-{n}-hub2", n, "hub2") for n in leaves]
    edges += [
        (f"r-{a}-{b}", a, b) for a, b in zip(leaves[:30], leaves[1:31], strict=True)
    ]
    _connect(h, edges)
    relationships = [
        Relationship(id=rel, source_id=a, target_id=b, description=f"{a} {b}")
        for rel, a, b in edges
    ]
    assert h.vector_indexer.index_relationships(relationships).failed_items == 0
    assert h.vector_retriever is not None and h.graph_retriever is not None
    vertices = ["hub", "hub2", *leaves]

    async def indexed(per_vertex: int) -> list[str] | None:
        assert h.vector_retriever is not None and h.graph_retriever is not None
        documents, graph = h.vector_retriever(), h.graph_retriever()
        config = h.config.model_copy(deep=True)
        config.providers.rerank.kind = "none"  # no model is built
        strategy = LocalSearchStrategy(
            config,
            {RetrieverRole.DOCUMENT.value: documents, RetrieverRole.GRAPH.value: graph},
        )
        try:
            found = await strategy._indexed_neighbourhood_edges(
                SearchQuery(query="", suffix=_SUFFIX), vertices, per_vertex
            )
        finally:
            await documents.aclose()
            await graph.aclose()
        return None if found is None else [e.id for e in found]

    from unified_kg_rag.adapters.retrieval import base

    # The full pages are asked again, so no "edges are dropped" warning.
    monkeypatch.setattr(shared_logging, "_warned_once", set())
    caplog.set_level(logging.WARNING, logger=base.__name__)
    for per_vertex in (1, 50, 1000):
        on_graph = [e[0] for e in _edges_within(h, vertices, per_vertex=per_vertex)]
        assert asyncio.run(indexed(per_vertex)) == on_graph, per_vertex
    assert len(on_graph) == len(edges)
    assert not [r for r in caplog.records if "page cap" in r.getMessage()]
