# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Incremental indexing converges to a fresh full build (AWS-free).

Random rounds add, modify and delete documents. After every round the graph an
incremental run leaves behind must equal the one a full build over the current
corpus produces: the same entities citing the same text units with the same
names, types, descriptions and ranks, and the same edges with the same text
units, weights, descriptions and ranks. Nothing the corpus no longer mentions
may survive, as an orphan or as a line of a description.

A document is a list of text units; a text unit lists a few synthetic entity
names, a set of weighted edges between them, and a set of edges gleaning adds
afterwards. An edge endpoint the unit does not list is named only inside the
edge, so an entity one document lists can be the endpoint of another
document's edge. "Extraction" is deterministic: each unit's record holds
its entities and edges (ids from the stable-id helpers the extractor uses),
the gleaned edges join the record by the gleaner's own rule, the graph is the
merge of the records (``merge_contributions``), and a text unit's id depends
on its document, position and content.

The strict-schema variant types every entity and edge (declared, undeclared
and empty types, spellings of declared ones) and builds each record with the
real extraction parse and gleaning code under ``schema_mode: strict``, so the
drops (off-schema entities and their edges, off-schema types, off-pattern
edges) and the ``off_schema`` rejections are those extraction makes.

The seed variants also add, edit, re-shard and remove seed graphs (their
node cards name document entities) in each round: the shard documents are
converted as bootstrap converts them, their units and records are the
pipeline's, and the stores must hold what a full build over the documents
and the configured seeds holds, with each item's IRI, source kinds and
confidence. A seed may spell a name twice, with or without a shared IRI,
under each ``on_name_collision`` (one that refuses the collision fails its
run at start-up, which leaves the stores as they were). The schema variant
types the seeds too.
"""

from __future__ import annotations

import hashlib
import tempfile
import uuid
from collections.abc import Callable, Sequence
from functools import cache
from pathlib import Path
from typing import Any
from unittest import mock

import pytest
from hypothesis import HealthCheck, event, example, given, settings
from hypothesis import strategies as st

import unified_kg_rag.adapters.ingestion.gleaner as gleaner_module
import unified_kg_rag.adapters.ingestion.graph_extractor as extractor_module
from tests.fixtures.doc_status_records import all_records
from tests.fixtures.fakes.doc_status import FakeDocStatusStore
from tests.fixtures.fakes.stores import FakeGraphStore, FakeVectorStore
from tests.fixtures.fakes.summarizer import AtomSetSummarizer
from tests.fixtures.incremental_runs import edge_state, entity_state
from tests.fixtures.property_stores import Stores, property_stores
from tests.fixtures.seed_graphs import (
    EX,
    Seed,
    random_seeds,
    seed_shard_extraction,
    seeded_corpus,
)
from unified_kg_rag.adapters.aws import bedrock as bedrock_module
from unified_kg_rag.adapters.ingestion.gleaner import GraphGleaner
from unified_kg_rag.adapters.ingestion.graph_extractor import GraphExtractor
from unified_kg_rag.application.ingestion.incremental import (
    IncrementalIndexer,
    build_document_lineage,
)
from unified_kg_rag.application.storage.indexing_manager import IndexingManager
from unified_kg_rag.domain.ingestion.base_processor import (
    SEED_PROPERTIES_ATTRIBUTE,
    BaseProcessor,
)
from unified_kg_rag.domain.ingestion.contributions import (
    RECORD_KEYS_ATTRIBUTE,
    merge_contributions,
    record_keys,
    record_payload,
)
from unified_kg_rag.domain.ingestion.delta_detector import (
    DocumentChanges,
    detect_delta,
    document_doc_id,
)
from unified_kg_rag.domain.ingestion.graph_resolver import GraphResolver
from unified_kg_rag.domain.ingestion.relationship_weights import (
    apply_text_unit_weights,
)
from unified_kg_rag.domain.ingestion.schema_annotation import SchemaAnnotator
from unified_kg_rag.domain.ingestion.seed_graph import annotate_sources
from unified_kg_rag.domain.models import (
    Config,
    Document,
    Entity,
    Relationship,
    TextUnit,
    TextUnitExtraction,
)
from unified_kg_rag.domain.models.config import SeedNameCollision
from unified_kg_rag.domain.models.seed_graph import SeedEdge, SeedNode
from unified_kg_rag.shared.exceptions import SeedGraphError

pytestmark = pytest.mark.property

_PATHS = ["/corpus/a.txt", "/corpus/b.txt", "/corpus/c.txt"]
# Korean and Japanese names too: the resolver matches "(주)벤더" with "벤더" by
# their legal form, as "Vendor Inc" with "Vendor".
_NAMES = [
    "Vendor",
    "Vendor Inc",
    "Depot",
    "Carrier",
    "Buyer",
    "벤더",
    "(주)벤더",
    "ベンダー株式会社",
]
_TYPE = "RELATED_TO"

# Edge = (source name, target name, strength). A text unit = (the entity
# names it lists, its extracted edges, the edges gleaning adds); an endpoint
# it does not list is named only inside the edge.
_edge = st.tuples(
    st.sampled_from(_NAMES), st.sampled_from(_NAMES), st.integers(1, 3)
).filter(lambda e: e[0] != e[1])
_edges = st.lists(_edge, max_size=3, unique_by=lambda e: (e[0], e[1]))
_listed = st.lists(st.sampled_from(_NAMES), max_size=2, unique=True)
_unit = st.tuples(_listed, _edges, _edges).filter(lambda u: u[0] or u[1] or u[2])
_content = st.lists(_unit, min_size=1, max_size=2)
# One round: each path's content, or None when the file is absent.
_round = st.fixed_dictionaries({path: st.none() | _content for path in _PATHS})

Edge = tuple[str, str, int]
Unit = tuple[list[str], list[Edge], list[Edge]]
Content = list[Unit]


def _unit_id(path: str, index: int, unit: Unit) -> str:
    listed, edges, gleaned = unit
    digest = hashlib.sha256(
        f"{path}|{index}|{sorted(listed)}|{sorted(edges)}|{sorted(gleaned)}".encode()
    ).hexdigest()
    # Lowercase hex, as the chunker's ids are: they sort before every seed
    # unit id ("sg-..."), so records merge documents first.
    return str(uuid.UUID(digest[:32]))


def _document(path: str, content: Content | Document) -> Document:
    # A seed graph's shard is its own (virtual) document.
    if isinstance(content, Document):
        return content
    return Document(
        page_content=repr(content),
        document_id=path,
        file_name=path.rsplit("/", 1)[-1],
        file_path=path,
    )


def _edge(
    source: str, target: str, weights: dict[str, float], description: str = ""
) -> Relationship:
    edge = Relationship(
        id=BaseProcessor._generate_relationship_id(source, target, _TYPE),
        source_id=BaseProcessor._generate_entity_id(source),
        target_id=BaseProcessor._generate_entity_id(target),
        source_name=source,
        target_name=target,
        type=_TYPE,
        description=description or None,
    )
    apply_text_unit_weights(edge, weights)
    return edge


def _extract(corpus: dict[str, Any], config: Config | None = None):
    """Text units, their records, and the graph a build over ``corpus``
    produces.

    Each unit's record lists its entities (a type that depends on the unit's
    position, so types are voted on) and its extracted edges, each with text
    naming the unit; the gleaned edges are added to the record by the
    gleaner's own rule, and the graph is the records merged and resolved by
    the full build's code. A seed shard's units and records are the
    pipeline's (:func:`seed_shard_extraction`).
    """
    units: list[TextUnit] = []
    records: list[TextUnitExtraction] = []
    for path, content in corpus.items():
        if isinstance(content, Document):
            seed_units, seed_records = seed_shard_extraction(content)
            units += seed_units
            records += seed_records
            continue
        for index, unit in enumerate(content):
            unit_id = _unit_id(path, index, unit)
            where = f"{path}#{index}"
            units.append(
                TextUnit(
                    id=unit_id,
                    text="...",
                    document_ids=[path],
                    attributes={RECORD_KEYS_ATTRIBUTE: {"graph": f"g-{unit_id}"}},
                )
            )
            listed, unit_edges, unit_gleaned = unit
            record = TextUnitExtraction(
                text_unit_id=unit_id,
                entities=[
                    Entity(
                        id=BaseProcessor._generate_entity_id(name),
                        name=name,
                        type="ORG" if index % 2 == 0 else "PERSON",
                        description=f"{name} in {where}",
                        confidence=0.6 if index % 2 == 0 else 0.7,
                        text_unit_ids=[unit_id],
                    )
                    for name in listed
                ],
                relationships=[
                    _edge(
                        source,
                        target,
                        {unit_id: float(strength)},
                        f"{source} -> {target} in {where}",
                    )
                    for source, target, strength in unit_edges
                ],
            )
            GraphGleaner._add_to_record(
                record,
                [],
                [
                    _edge(
                        source,
                        target,
                        {unit_id: float(strength)},
                        f"gleaned {source} -> {target} in {where}",
                    )
                    for source, target, strength in unit_gleaned
                ],
            )
            records.append(record)
    resolved, _ = GraphResolver(
        config or Config(), max_workers=1, use_process_pool=False
    ).resolve_graph(*merge_contributions(records))
    return units, records, resolved["entities"], resolved["relationships"]


def _graph_state(graph: FakeGraphStore):
    entities = graph.read_entities(sorted(graph.ids("entities")))
    edges = graph.read_relationships(sorted(graph.ids("relationships")))
    return (
        {e.id: entity_state(e) for e in entities},
        {r.id: edge_state(r) for r in edges},
    )


def _stores_state(stores: Stores):
    return (
        {e.id: entity_state(e) for e in stores.entities()},
        {r.id: edge_state(r) for r in stores.relationships()},
    )


def _expected_state(
    corpus: dict[str, Any], extract: Callable[[dict[str, Any]], Any] = _extract
):
    _, _, entities, edges = extract(corpus)
    return (
        {e.id: entity_state(e) for e in entities},
        {r.id: edge_state(r) for r in edges},
    )


def _run(
    inc: IncrementalIndexer,
    corpus: dict[str, Any],
    extract: Callable[[dict[str, Any]], Any] = _extract,
) -> None:
    """One incremental run, wired like the indexing stage."""
    documents = [_document(path, content) for path, content in corpus.items()]
    delta, fingerprints = detect_delta(documents, inc.doc_status)
    assert inc.remove_changed_and_deleted(delta)
    to_extract = set(delta.new + delta.changed)
    extracted = [d for d in documents if document_doc_id(d) in to_extract]
    if not extracted:
        return
    units, records, entities, edges = extract(
        {d.file_path: corpus[d.file_path] for d in extracted}
    )
    # The extraction stages store the units' records before indexing.
    inc.indexing_manager.vector_indexer.write_extraction_records(
        {
            record_keys(unit)["graph"]: record_payload(record)
            for unit, record in zip(units, records, strict=True)
        }
    )
    lineages = build_document_lineage(documents=extracted, text_units=units)
    inc.commit(
        lineages=lineages,
        fingerprints=fingerprints,
        text_units=units,
        entities=entities,
        relationships=edges,
    )


# The rounds every store backend runs first. a.txt lists Vendor; b.txt
# names it only inside its Vendor -> Depot edge. Deleting a.txt must keep
# Vendor (citing b.txt's unit) and b.txt's edge.
_ROUND_EXAMPLES: list[list[dict[str, Any]]] = [
    [
        {
            _PATHS[0]: [(["Vendor", "Buyer"], [("Vendor", "Buyer", 1)], [])],
            _PATHS[1]: [(["Depot"], [("Vendor", "Depot", 2)], [])],
            _PATHS[2]: None,
        },
        {
            _PATHS[0]: None,
            _PATHS[1]: [(["Depot"], [("Vendor", "Depot", 2)], [])],
            _PATHS[2]: None,
        },
    ],
    # The same, but gleaning (not extraction) adds b.txt's Vendor -> Depot edge.
    [
        {
            _PATHS[0]: [(["Vendor"], [], [])],
            _PATHS[1]: [(["Depot"], [], [("Vendor", "Depot", 2)])],
            _PATHS[2]: None,
        },
        {
            _PATHS[0]: None,
            _PATHS[1]: [(["Depot"], [], [("Vendor", "Depot", 2)])],
            _PATHS[2]: None,
        },
    ],
    # "Vendor Inc", named only inside b.txt's edge, merged into the "Vendor" it
    # lists; c.txt lists "Vendor Inc" with another type, so a full build keeps it
    # apart, with b.txt's edge to it. The stored "Vendor" must split.
    [
        {
            _PATHS[0]: None,
            _PATHS[1]: [(["Vendor"], [], [("Depot", "Vendor Inc", 1)])],
            _PATHS[2]: None,
        },
        {
            _PATHS[0]: None,
            _PATHS[1]: [(["Vendor"], [], [("Depot", "Vendor Inc", 1)])],
            _PATHS[2]: [(["Vendor"], [], []), (["Vendor Inc"], [], [])],
        },
    ],
    # The same split, where the delta's own merge of the two spellings gives the
    # delta edge other per-unit strengths than a full build.
    [
        {
            _PATHS[0]: None,
            _PATHS[1]: [
                (["Vendor"], [], [("Depot", "Vendor Inc", 1), ("Vendor", "Depot", 2)])
            ],
            _PATHS[2]: None,
        },
        {
            _PATHS[0]: None,
            _PATHS[1]: [
                (["Vendor"], [], [("Depot", "Vendor Inc", 1), ("Vendor", "Depot", 2)])
            ],
            _PATHS[2]: [
                ([], [], [("Vendor", "Depot", 1), ("Vendor Inc", "Depot", 1)]),
                (["Vendor Inc"], [], []),
            ],
        },
    ],
    # An edge only a.txt states, between entities b.txt keeps: deleting
    # a.txt must delete the edge itself (no vertex drop takes it along).
    [
        {
            _PATHS[0]: [(["Vendor", "Depot"], [("Vendor", "Depot", 2)], [])],
            _PATHS[1]: [(["Vendor", "Depot"], [], [])],
            _PATHS[2]: None,
        },
        {
            _PATHS[0]: None,
            _PATHS[1]: [(["Vendor", "Depot"], [], [])],
            _PATHS[2]: None,
        },
    ],
]


def _round_examples(test: Callable[..., None]) -> Callable[..., None]:
    for rounds in reversed(_ROUND_EXAMPLES):
        test = example(rounds=rounds)(test)
    return test


def _check_rounds(stores: Stores, rounds: list[dict[str, Any]]) -> None:
    manager = IndexingManager(
        config=stores.config,
        vector_indexer=stores.vector,
        graph_indexer=stores.graph,
    )
    inc = IncrementalIndexer(FakeDocStatusStore(), manager)

    for state in rounds:
        corpus = {path: content for path, content in state.items() if content}
        _run(inc, corpus)

        expected_entities, expected_edges = _expected_state(corpus)
        assert _stores_state(stores) == (expected_entities, expected_edges)
        assert {
            e.id: entity_state(e) for e in stores.vector_entities()
        } == expected_entities
        assert {
            r.id: edge_state(r) for r in stores.vector_relationships()
        } == expected_edges


@pytest.mark.slow
# 300 examples take seconds alone and over 120 s (the default timeout) on a
# loaded runner: the timeout leaves margin for that, not for a hang.
@pytest.mark.timeout(600)
@settings(
    max_examples=300,
    deadline=None,
    suppress_health_check=[HealthCheck.too_slow],
)
@given(rounds=st.lists(_round, min_size=1, max_size=5))
@_round_examples
def test_incremental_rounds_match_a_full_build(rounds) -> None:
    with property_stores("fake") as stores:
        _check_rounds(stores, rounds)


@pytest.mark.slow
@pytest.mark.timeout(600)
# The same rounds on the embedded SQLite stores: the fakes model the
# stores' write semantics, these are the stores. Fewer examples (each opens
# two database files).
@settings(
    max_examples=40,
    deadline=None,
    suppress_health_check=[HealthCheck.too_slow],
)
@given(rounds=st.lists(_round, min_size=1, max_size=4))
@_round_examples
def test_incremental_rounds_match_a_full_build_on_sqlite(rounds) -> None:
    with property_stores("sqlite") as stores:
        _check_rounds(stores, rounds)


@pytest.mark.slow
@pytest.mark.timeout(600)
@settings(
    max_examples=25,
    deadline=None,
    suppress_health_check=[HealthCheck.too_slow],
)
@given(
    rounds_a=st.lists(_round, min_size=1, max_size=3),
    rounds_b=st.lists(_round, min_size=1, max_size=3),
)
def test_two_namespaces_over_one_store_converge_apart(rounds_a, rounds_b) -> None:
    # Two namespaces (additional_suffix) in the same SQLite files, each with
    # its own registry, indexed in turns from corpora of the same names: the
    # entity and edge ids collide, and each namespace must still hold what
    # a full build of its own corpus holds.
    with tempfile.TemporaryDirectory(prefix="ukr-prop-") as root:
        with (
            property_stores("sqlite", root=Path(root), additional_suffix="ns-a") as a,
            property_stores("sqlite", root=Path(root), additional_suffix="ns-b") as b,
        ):
            runs = [
                (a, IncrementalIndexer(FakeDocStatusStore(), _manager(a))),
                (b, IncrementalIndexer(FakeDocStatusStore(), _manager(b))),
            ]
            for step in range(max(len(rounds_a), len(rounds_b))):
                for (_stores, inc), rounds in zip(
                    runs, (rounds_a, rounds_b), strict=True
                ):
                    state = rounds[min(step, len(rounds) - 1)]
                    corpus = {path: c for path, c in state.items() if c}
                    _run(inc, corpus)
                for (stores, _), rounds in zip(runs, (rounds_a, rounds_b), strict=True):
                    state = rounds[min(step, len(rounds) - 1)]
                    corpus = {path: c for path, c in state.items() if c}
                    assert _stores_state(stores) == _expected_state(corpus)
                    assert {
                        r.id: edge_state(r) for r in stores.vector_relationships()
                    } == _expected_state(corpus)[1]


def _manager(stores: Stores) -> IndexingManager:
    return IndexingManager(
        config=stores.config, vector_indexer=stores.vector, graph_indexer=stores.graph
    )


# --- summarized descriptions ---------------------------------------------------


def _summarizing_config() -> Config:
    """Every description over one token summarized (by :class:`AtomSetSummarizer`)."""
    config = Config()
    summarization = config.processing.graph_extraction.description_summarization
    summarization.enabled = True
    summarization.force_summary_threshold_tokens = 1
    return config


_SUMMARIZING = _summarizing_config()


def _summarized_extract(corpus: dict[str, Any]):
    """:func:`_extract` with the merged descriptions summarized, as a full
    build summarizes them after graph resolution."""
    units, records, entities, edges = _extract(corpus, _SUMMARIZING)
    summarizer = AtomSetSummarizer(_SUMMARIZING)
    summarizer.summarize_entities(entities)
    summarizer.summarize_relationships(edges)
    return units, records, entities, edges


# A run whose delta resolves "Vendor Inc" into "Vendor" where the stored
# graph keeps them apart (see the example of the summaries test).
_SPLIT_EDGE_A = [
    (
        [],
        [
            ("Vendor", "Vendor Inc", 2),
            ("(주)벤더", "Vendor", 2),
            ("Vendor", "Depot", 3),
        ],
        [("Vendor", "Vendor Inc", 2), ("Vendor", "Depot", 1)],
    ),
    (
        ["Vendor", "Carrier"],
        [],
        [
            ("(주)벤더", "ベンダー株式会社", 1),
            ("Vendor", "Vendor Inc", 3),
            ("Vendor", "Depot", 3),
        ],
    ),
]
_SPLIT_EDGE_B = [
    (
        ["Vendor Inc"],
        [("Vendor", "Vendor Inc", 2), ("Vendor", "Depot", 1), ("Vendor", "Carrier", 1)],
        [("Vendor", "Vendor Inc", 3)],
    )
]
_SPLIT_EDGE_C = [
    (
        [],
        [("Vendor Inc", "Depot", 1)],
        [
            ("Vendor Inc", "Vendor", 1),
            ("(주)벤더", "Carrier", 2),
            ("Carrier", "ベンダー株式会社", 2),
        ],
    ),
    (
        ["(주)벤더", "ベンダー株式会社"],
        [("ベンダー株式会社", "Buyer", 1)],
        [("(주)벤더", "Carrier", 3)],
    ),
]

# An edge to "벤더", then a document naming "(주)벤더" beside it (see the
# example of the insert/delete summaries test).
_KOREAN_LEGAL_FORM_C = [(["벤더"], [], [("Vendor", "벤더", 1)])]
_KOREAN_LEGAL_FORM_B = [
    (["Vendor"], [], []),
    (["Vendor", "(주)벤더"], [], [("Vendor", "벤더", 1), ("Vendor", "(주)벤더", 1)]),
]

# Both spellings of a name in one unit ("Vendor Inc" is "Vendor"'s compact
# key, and the same type here, so they stay one entity).
_TWO_SPELLINGS = [(["Vendor", "Vendor Inc"], [("Vendor Inc", "Depot", 1)], [])]

# Each spelling in a unit of its own, with an edge from "Depot" (two entities
# while no unit names both; see the example of the insert/delete summaries
# test).
_SPELLING_PER_UNIT = [
    (["Vendor Inc"], [], [("Depot", "Vendor Inc", 1)]),
    (["Vendor"], [], [("Depot", "Vendor", 1)]),
]
_DEPOT_TO_VENDOR = [(["Vendor"], [], [("Depot", "Vendor", 1)])]


@pytest.mark.slow
@pytest.mark.timeout(600)
@settings(
    max_examples=200,
    deadline=None,
    suppress_health_check=[HealthCheck.too_slow],
)
@given(rounds=st.lists(_round, min_size=1, max_size=4))
# The summarized "Vendor" grows by c.txt, whose two units add a line under
# each spelling: both delta items end under the stored id, and extending the
# summary with one of them loses the other's line.
@example(
    rounds=[
        {_PATHS[0]: None, _PATHS[1]: _TWO_SPELLINGS, _PATHS[2]: None},
        {
            _PATHS[0]: None,
            _PATHS[1]: _TWO_SPELLINGS,
            _PATHS[2]: [(["Vendor"], [], []), (["Vendor Inc"], [], [])],
        },
    ]
)
# The same with an edge under each spelling of one endpoint.
@example(
    rounds=[
        {_PATHS[0]: None, _PATHS[1]: _TWO_SPELLINGS, _PATHS[2]: None},
        {
            _PATHS[0]: None,
            _PATHS[1]: _TWO_SPELLINGS,
            _PATHS[2]: [
                (["Vendor"], [("Vendor", "Depot", 2)], []),
                (["Vendor Inc"], [("Vendor Inc", "Depot", 2)], []),
            ],
        },
    ]
)
# c.txt's Vendor Inc -> Depot edge resolves into Vendor -> Depot in the
# delta, but a.txt's Vendor -> Vendor Inc edge keeps the spellings apart in
# the stored graph: the derivation splits the edge off, and the stored
# summary was extended with the delta's description, c.txt's line included.
@example(
    rounds=[
        {
            _PATHS[0]: _SPLIT_EDGE_A,
            _PATHS[1]: None,
            _PATHS[2]: None,
        },
        {_PATHS[0]: _SPLIT_EDGE_A, _PATHS[1]: _SPLIT_EDGE_B, _PATHS[2]: _SPLIT_EDGE_C},
    ]
)
def test_incremental_rounds_match_a_full_build_with_summaries(rounds) -> None:
    """With every description summarized, an incremental run's summaries
    (stored ones extended with what a delta adds) equal a full build's."""
    graph = FakeGraphStore()
    vector = FakeVectorStore(opensearch_config=_SUMMARIZING.indexing.opensearch)
    manager = IndexingManager(
        config=_SUMMARIZING, vector_indexer=vector, graph_indexer=graph
    )
    manager._description_summarizer = AtomSetSummarizer(_SUMMARIZING)
    inc = IncrementalIndexer(FakeDocStatusStore(), manager)

    for state in rounds:
        corpus = {path: content for path, content in state.items() if content}
        _run(inc, corpus, _summarized_extract)

        expected = _expected_state(corpus, _summarized_extract)
        assert _graph_state(graph) == expected
        assert {
            e.id: entity_state(e) for e in vector.data.get("entities", {}).values()
        } == expected[0]


# One call of the insert/delete API (DocumentChanges): each path kept as
# stored, deleted, or given new content (added or updated).
_change = st.fixed_dictionaries(
    {path: st.sampled_from(["keep", "delete"]) | _content for path in _PATHS}
)


def _run_changes(
    inc: IncrementalIndexer,
    stored: dict[str, Any],
    change: dict[str, Any],
    extract: Callable[[dict[str, Any]], Any],
) -> None:
    """One ``insert_documents``/``delete_documents`` call, wired like the
    pipeline runs it: ``detect_delta`` with the named deletions, the given
    documents' delta committed, every other stored document kept.
    ``stored`` (path -> content) follows the call."""
    given = {p: c for p, c in change.items() if c not in ("keep", "delete")}
    deleted = [p for p, c in change.items() if c == "delete" and p in stored]
    documents = [_document(path, content) for path, content in given.items()]
    changes = DocumentChanges(
        delete={
            document_doc_id(_document(path, stored[path])): path for path in deleted
        }
    )
    delta, fingerprints = detect_delta(documents, inc.doc_status, changes=changes)
    assert set(delta.deleted) == set(changes.delete)
    assert inc.remove_changed_and_deleted(delta)
    for path in deleted:
        del stored[path]
    stored.update(given)
    to_extract = set(delta.new + delta.changed)
    extracted = [d for d in documents if document_doc_id(d) in to_extract]
    if not extracted:
        inc.commit([], fingerprints)
        return
    units, records, entities, edges = extract(
        {d.file_path: given[d.file_path] for d in extracted}
    )
    inc.indexing_manager.vector_indexer.write_extraction_records(
        {
            record_keys(unit)["graph"]: record_payload(record)
            for unit, record in zip(units, records, strict=True)
        }
    )
    inc.commit(
        lineages=build_document_lineage(documents=extracted, text_units=units),
        fingerprints=fingerprints,
        text_units=units,
        entities=entities,
        relationships=edges,
    )


@pytest.mark.slow
@pytest.mark.timeout(600)
@settings(
    max_examples=200,
    deadline=None,
    suppress_health_check=[HealthCheck.too_slow],
)
@given(changes=st.lists(_change, min_size=1, max_size=5))
# Vendor's summary grows by an insert and shrinks back by a delete of the
# document that added a line under its other spelling.
@example(
    changes=[
        {_PATHS[0]: "keep", _PATHS[1]: _TWO_SPELLINGS, _PATHS[2]: "keep"},
        {
            _PATHS[0]: "keep",
            _PATHS[1]: "keep",
            _PATHS[2]: [(["Vendor"], [], []), (["Vendor Inc"], [], [])],
        },
        {_PATHS[0]: "keep", _PATHS[1]: "delete", _PATHS[2]: "keep"},
    ]
)
# c.txt's Vendor -> 벤더 edge is stored; b.txt then names "(주)벤더" beside
# "Vendor" and resolves the Korean legal form into "벤더" in the delta, but
# the stored graph keeps "(주)벤더" apart: the derivation splits it off, and
# the stored Vendor -> 벤더 summary must not be extended with the delta's
# description, whose (주)벤더 line moved to the split edge.
@example(
    changes=[
        {_PATHS[0]: "keep", _PATHS[1]: "keep", _PATHS[2]: _KOREAN_LEGAL_FORM_C},
        {_PATHS[0]: "keep", _PATHS[1]: _KOREAN_LEGAL_FORM_B, _PATHS[2]: "keep"},
    ]
)
# b.txt stores "Vendor Inc" and "Vendor" apart, each with an edge from
# "Depot"; c.txt's Depot -> Vendor edge then folds the stored "Vendor Inc"
# into "Vendor": the derived edge cites b.txt's "Vendor Inc" unit too, so the
# stored Depot -> Vendor summary, which never held that unit's line, must not
# be extended with the delta's description alone.
@example(
    changes=[
        {_PATHS[1]: _SPELLING_PER_UNIT},
        {_PATHS[2]: _DEPOT_TO_VENDOR},
    ]
)
# b.txt stores "벤더" (an org, by c.txt's edge) apart from "(주)벤더" (a
# person). c.txt's deletion strips 벤더 and a.txt's 벤더 makes it a person:
# the commit folds the stripped "(주)벤더" into it, whose line b.txt#1
# states, a unit 벤더 cites already. The stored 벤더 summary must not be
# extended with a.txt's line alone: the folded spelling's line was lost.
@example(
    changes=[
        {_PATHS[0]: "keep", _PATHS[1]: "keep", _PATHS[2]: "keep"},
        {
            _PATHS[0]: "keep",
            _PATHS[1]: [(["벤더"], [], []), (["벤더", "(주)벤더"], [], [])],
            _PATHS[2]: [([], [], [("Vendor", "벤더", 1)])],
        },
        {
            _PATHS[0]: [(["Vendor"], [], []), (["Vendor", "벤더"], [], [])],
            _PATHS[1]: "keep",
            _PATHS[2]: "delete",
        },
    ]
)
def test_insert_and_delete_calls_match_a_full_build_with_summaries(changes) -> None:
    """Named changes (the insert/delete API: the documents a call does not
    name are kept) leave the summarized stores a full build of what the
    calls left would."""
    graph = FakeGraphStore()
    vector = FakeVectorStore(opensearch_config=_SUMMARIZING.indexing.opensearch)
    manager = IndexingManager(
        config=_SUMMARIZING, vector_indexer=vector, graph_indexer=graph
    )
    manager._description_summarizer = AtomSetSummarizer(_SUMMARIZING)
    inc = IncrementalIndexer(FakeDocStatusStore(), manager)
    stored: dict[str, Any] = {}
    for change in changes:
        _run_changes(inc, stored, change, _summarized_extract)
        expected = _expected_state(dict(stored), _summarized_extract)
        assert _graph_state(graph) == expected
        assert {
            e.id: entity_state(e) for e in vector.data.get("entities", {}).values()
        } == expected[0]
        assert {record.file_path for record in all_records(inc.doc_status)} == set(
            stored
        )


# --- strict extraction schema ---------------------------------------------------


def _schema_config(mode: str) -> Config:
    return Config.model_validate(
        {
            "processing": {
                "graph_extraction": {
                    "schema_mode": mode,
                    "entity_types": [
                        {"label": "ORGANIZATION", "iri": "https://example.org/o#Org"},
                        "PERSON",
                    ],
                    "relationship_types": [
                        {"label": "SUPPLIES", "iri": "https://example.org/o#supplies"},
                        "RELATED_TO",
                    ],
                    "relationship_patterns": ["ORGANIZATION -SUPPLIES-> PERSON"],
                }
            }
        }
    )


_STRICT = _schema_config("strict")
_CONFIGS = {"strict": _STRICT, "align": _schema_config("align")}
# Declared, a spelling of a declared one, undeclared and empty.
_ENTITY_TYPES = ["ORGANIZATION", "person", "vendor", ""]
_RELATIONSHIP_TYPES = ["SUPPLIES", "related to", "KNOWS"]

# A typed text unit: (its (name, type) statements, its edges, the edges
# gleaning proposes); an edge is (source, target, strength, type).
_typed_edge = st.tuples(
    st.sampled_from(_NAMES),
    st.sampled_from(_NAMES),
    st.integers(1, 3),
    st.sampled_from(_RELATIONSHIP_TYPES),
).filter(lambda e: e[0] != e[1])
_typed_edges = st.lists(_typed_edge, max_size=3, unique_by=lambda e: e[:2])
_statements = st.lists(
    st.tuples(st.sampled_from(_NAMES), st.sampled_from(_ENTITY_TYPES)),
    max_size=3,
    unique=True,
)
_typed_unit = st.tuples(_statements, _typed_edges, _typed_edges).filter(
    lambda u: u[0] or u[1] or u[2]
)
_typed_round = st.fixed_dictionaries(
    {path: st.none() | st.lists(_typed_unit, min_size=1, max_size=2) for path in _PATHS}
)


@cache
def _strict_processors(mode: str = "strict") -> tuple[GraphExtractor, GraphGleaner]:
    """The real extractor and gleaner under the schema in ``mode``, with no
    model behind them (each unit's answer is given)."""
    config = _CONFIGS[mode]
    with (
        mock.patch.object(bedrock_module, "BedrockLanguageModelFactory"),
        mock.patch.object(extractor_module, "create_robust_xml_output_parser"),
        mock.patch.object(extractor_module, "setup_chain"),
        mock.patch.object(gleaner_module, "create_robust_xml_output_parser"),
        mock.patch.object(gleaner_module, "setup_chain"),
    ):
        return GraphExtractor(config), GraphGleaner(config, show_progress=False)


def _typed_relationship(edge: tuple[str, str, int, str], where: str) -> dict:
    source, target, strength, type_ = edge
    return {
        "source": source,
        "target": target,
        "type": type_,
        "strength": str(strength),
        "description": f"{source} {type_} {target} in {where}",
    }


def _strict_extract(corpus: dict[str, Any], mode: str = "strict"):
    """:func:`_extract` with each record parsed and gleaned by the real code
    under the schema in ``mode`` (strict by default)."""
    extractor, gleaner = _strict_processors(mode)
    units: list[TextUnit] = []
    records: list[TextUnitExtraction] = []
    for path, content in corpus.items():
        if isinstance(content, Document):
            seed_units, seed_records = seed_shard_extraction(content)
            units += seed_units
            records += seed_records
            continue
        for index, unit in enumerate(content):
            unit_id = _unit_id(path, index, unit)
            where = f"{path}#{index}"
            text_unit = TextUnit(
                id=unit_id,
                text="...",
                document_ids=[path],
                attributes={RECORD_KEYS_ATTRIBUTE: {"graph": f"g-{unit_id}"}},
            )
            units.append(text_unit)
            statements, unit_edges, unit_gleaned = unit
            record = extractor._parse_extraction_result(
                {
                    "entities": [
                        {
                            "name": name,
                            "type": type_,
                            "description": f"{name} in {where}",
                        }
                        for name, type_ in statements
                    ],
                    "relationships": [
                        _typed_relationship(edge, where) for edge in unit_edges
                    ],
                },
                text_unit,
            )
            gleaner._apply_answer(
                {
                    "identified_issues": {
                        "issue": [
                            {
                                "issue_type": "MISSING_RELATIONSHIP",
                                "details": _typed_relationship(
                                    edge, f"gleaned {where}"
                                ),
                            }
                            for edge in unit_gleaned
                        ]
                    }
                },
                text_unit,
                record,
            )
            for rel in record.relationships:
                apply_text_unit_weights(
                    rel, {unit_id: rel.weight if rel.weight is not None else 1.0}
                )
            records.append(record)
    resolved, _ = GraphResolver(
        _CONFIGS[mode], max_workers=1, use_process_pool=False
    ).resolve_graph(*merge_contributions(records))
    return units, records, resolved["entities"], resolved["relationships"]


@pytest.mark.slow
@pytest.mark.timeout(600)
@settings(
    max_examples=200,
    deadline=None,
    suppress_health_check=[HealthCheck.too_slow],
)
@given(rounds=st.lists(_typed_round, min_size=1, max_size=4))
# a.txt lists Vendor as a vendor (off schema: dropped, its edge with it);
# b.txt lists it as an ORGANIZATION supplying Buyer. Deleting b.txt must
# leave no Vendor, and the stored records keep the off_schema rejection.
@example(
    rounds=[
        {
            _PATHS[0]: [
                ([("Vendor", "vendor"), ("Buyer", "person")], [], []),
            ],
            _PATHS[1]: [
                (
                    [("Vendor", "ORGANIZATION"), ("Buyer", "person")],
                    [("Vendor", "Buyer", 2, "SUPPLIES")],
                    [("Buyer", "Vendor", 1, "SUPPLIES")],
                )
            ],
            _PATHS[2]: None,
        },
        {
            _PATHS[0]: [
                (
                    [("Vendor", "vendor"), ("Buyer", "person")],
                    [("Vendor", "Buyer", 1, "related to")],
                    [],
                ),
            ],
            _PATHS[1]: None,
            _PATHS[2]: None,
        },
    ]
)
def test_incremental_rounds_match_a_full_build_under_strict(rounds) -> None:
    graph = FakeGraphStore()
    vector = FakeVectorStore(opensearch_config=_STRICT.indexing.opensearch)
    manager = IndexingManager(
        config=_STRICT, vector_indexer=vector, graph_indexer=graph
    )
    inc = IncrementalIndexer(FakeDocStatusStore(), manager)

    for state in rounds:
        corpus = {path: content for path, content in state.items() if content}
        _run(inc, corpus, _strict_extract)

        expected_entities, expected_edges = _expected_state(corpus, _strict_extract)
        assert _graph_state(graph) == (expected_entities, expected_edges)
        assert {
            e.id: entity_state(e) for e in vector.data.get("entities", {}).values()
        } == expected_entities
        assert vector.ids("relationships") == set(expected_edges)
        # Every stored edge has a declared type, written as declared.
        assert {r.type for r in graph.read_relationships(sorted(expected_edges))} <= {
            "SUPPLIES",
            "RELATED_TO",
        }


def _annotations(
    entities: list[Entity], relationships: list[Relationship]
) -> tuple[dict[str, Any], dict[str, Any]]:
    return (
        {e.id: (e.in_schema, e.type_iri) for e in entities},
        {r.id: (r.in_schema, r.predicate_iri) for r in relationships},
    )


@pytest.mark.slow
@pytest.mark.timeout(600)
@settings(
    max_examples=100,
    deadline=None,
    suppress_health_check=[HealthCheck.too_slow],
)
@given(rounds=st.lists(_typed_round, min_size=1, max_size=4))
# Buyer is an ORGANIZATION in a.txt and a vendor in b.txt and c.txt: the vote
# makes it off schema until c.txt goes, then in schema with the class IRI.
@example(
    rounds=[
        {
            _PATHS[0]: [([("Buyer", "ORGANIZATION")], [], [])],
            _PATHS[1]: [
                (
                    [("Buyer", "vendor"), ("Vendor", "person")],
                    [("Vendor", "Buyer", 2, "supplies")],
                    [],
                )
            ],
            _PATHS[2]: [([("Buyer", "vendor")], [("Buyer", "Depot", 1, "KNOWS")], [])],
        },
        {
            _PATHS[0]: [([("Buyer", "ORGANIZATION")], [], [])],
            _PATHS[1]: [
                (
                    [("Buyer", "vendor"), ("Vendor", "person")],
                    [("Vendor", "Buyer", 2, "supplies")],
                    [],
                )
            ],
            _PATHS[2]: None,
        },
    ]
)
@pytest.mark.parametrize("mode", ["align", "strict"])
def test_incremental_rounds_store_the_annotations_of_a_full_build(
    mode: str, rounds
) -> None:
    """The stored schema annotations are those a full build writes: each is a
    function of the item's merged type, whichever run wrote it."""
    config = _CONFIGS[mode]
    graph = FakeGraphStore(config)
    vector = FakeVectorStore(opensearch_config=config.indexing.opensearch)
    manager = IndexingManager(config=config, vector_indexer=vector, graph_indexer=graph)
    inc = IncrementalIndexer(FakeDocStatusStore(), manager)
    annotator = SchemaAnnotator(config.processing.graph_extraction.extraction_schema())

    def extract(corpus: dict[str, Any]):
        return _strict_extract(corpus, mode)

    for state in rounds:
        corpus = {path: content for path, content in state.items() if content}
        _run(inc, corpus, extract)

        _, _, entities, edges = extract(corpus)
        expected = _annotations(
            annotator.entities(entities), annotator.relationships(edges)
        )
        assert _graph_state(graph) == _expected_state(corpus, extract)
        assert (
            _annotations(
                graph.read_entities(sorted(graph.ids("entities"))),
                graph.read_relationships(sorted(graph.ids("relationships"))),
            )
            == expected
        )
        assert (
            _annotations(
                list(vector.data.get("entities", {}).values()),
                list(vector.data.get("relationships", {}).values()),
            )
            == expected
        )
        # Every edge strict keeps has a declared type (an entity may not: one
        # named only as an endpoint has no type, so it is off schema).
        if mode == "strict":
            assert all(v[0] is True for v in expected[1].values())


# --- seed graphs -----------------------------------------------------------------

# Seed nodes reuse the documents' names (one entity with what a document
# states) and add names only a seed states.
_SEED_NODE_NAMES = [*_NAMES, "Harbor", "Mill"]
_SEED_GRAPHS = ["alpha", "beta"]


def _seeds(
    names: list[str] = _SEED_NODE_NAMES,
    entity_types: tuple[str | None, ...] = (None, "ORG", "PRODUCT"),
    relationship_types: tuple[str, ...] = (_TYPE, "SUPPLIES"),
    collisions: tuple[SeedNameCollision, ...] = (),
) -> st.SearchStrategy[Seed]:
    return random_seeds(names, entity_types, relationship_types, collisions)


# Every policy for names a seed spells twice: error (and a qualify whose
# qualified names collide again) fails the run at start-up.
_COLLISIONS: tuple[SeedNameCollision, ...] = ("merge", "qualify", "error")

# One round: the documents' contents and each seed graph, or None when it is
# not configured (a seed that was is removed).
_seeded_round = st.tuples(
    _round,
    st.fixed_dictionaries(
        {name: st.none() | _seeds(collisions=_COLLISIONS) for name in _SEED_GRAPHS}
    ),
)


def _seeded_corpus(
    state: dict[str, Any], seeds: dict[str, Seed | None], config: Config
) -> dict[str, Any]:
    return seeded_corpus(
        state, seeds, config.processing.graph_extraction.extraction_schema()
    )


def _convertible_corpus(
    state: dict[str, Any], seeds: dict[str, Seed | None], config: Config
) -> dict[str, Any] | None:
    """:func:`_seeded_corpus`, or None when a seed does not convert: the
    run fails at start-up, before any write, so the stores keep the last
    round's build."""
    try:
        return _seeded_corpus(state, seeds, config)
    except SeedGraphError:
        event("a seed refused its colliding names")
        return None


def _seed_entity_state(entity: Entity, kinds: list[str] | None) -> tuple[Any, ...]:
    properties = (entity.attributes or {}).get(SEED_PROPERTIES_ATTRIBUTE) or None
    return (*entity_state(entity), entity.confidence, entity.iri, kinds, properties)


def _seed_edge_state(rel: Relationship, kinds: list[str] | None) -> tuple[Any, ...]:
    return (*edge_state(rel), kinds)


def _stored_seed_state(graph: FakeGraphStore, vector: FakeVectorStore):
    """The stores' items with their confidence, IRI and source kinds, and
    the stored text units."""
    entities = graph.read_entities(sorted(graph.ids("entities")))
    edges = graph.read_relationships(sorted(graph.ids("relationships")))
    return {
        "graph_entities": {
            e.id: _seed_entity_state(e, e.source_kinds) for e in entities
        },
        "graph_edges": {r.id: _seed_edge_state(r, r.source_kinds) for r in edges},
        "vector_entities": {
            e.id: _seed_entity_state(e, e.source_kinds)
            for e in vector.data.get("entities", {}).values()
        },
        "vector_relationships": {
            r.id: _seed_edge_state(r, r.source_kinds)
            for r in vector.data.get("relationships", {}).values()
        },
        "vector_text_units": vector.ids("text_units"),
    }


def _expected_seed_state(
    corpus: dict[str, Any], extract: Callable[[dict[str, Any]], Any] = _extract
):
    """:func:`_stored_seed_state` of a fresh full build of ``corpus``: the
    indexing annotates each item's source kinds from its text units."""
    units, _, entities, edges = extract(corpus)
    entity_states = {e.id: _seed_entity_state(e, annotate_sources(e)) for e in entities}
    edge_states = {r.id: _seed_edge_state(r, annotate_sources(r)) for r in edges}
    return {
        "graph_entities": entity_states,
        "graph_edges": edge_states,
        "vector_entities": entity_states,
        "vector_relationships": edge_states,
        "vector_text_units": {u.id for u in units},
    }


def _seed_of(
    shards: int, nodes: Sequence[SeedNode], edges: Sequence[SeedEdge] = ()
) -> Seed:
    return shards, tuple(nodes), tuple(edges)


# Vendor, a document entity, is a seed node card with an edge to Harbor
# that only the seed states; Harbor and Mill sit in other shards.
_VENDOR_CARD = [
    SeedNode(id="vendor", name="Vendor", type="PRODUCT", iri=EX + "vendor"),
    SeedNode(id="harbor", name="Harbor", description="Harbor seed fact"),
    SeedNode(id="mill", name="Mill", type="ORG", iri=EX + "shared"),
]
_VENDOR_EDGES = [
    SeedEdge(source="vendor", target="harbor", type=_TYPE, weight=2.5),
    SeedEdge(source="mill", target="vendor", type="SUPPLIES"),
    SeedEdge(source="vendor", target="depot", type=_TYPE, description="seed"),
]
_VENDOR_DOCS = {
    _PATHS[0]: [(["Vendor", "Buyer"], [("Vendor", "Depot", 1)], [])],
    _PATHS[1]: None,
    _PATHS[2]: None,
}


@pytest.mark.slow
@pytest.mark.timeout(600)
@settings(
    max_examples=150,
    deadline=None,
    suppress_health_check=[HealthCheck.too_slow],
)
@given(rounds=st.lists(_seeded_round, min_size=1, max_size=4))
# Re-shard the seed (every shard path changes), edit Vendor's card, then
# remove the seed: Vendor keeps only what a.txt states, Harbor and Mill go.
@example(
    rounds=[
        (
            _VENDOR_DOCS,
            {
                "alpha": _seed_of(
                    1, [*_VENDOR_CARD, SeedNode(id="depot", name="Depot")]
                ),
                "beta": None,
            },
        ),
        (
            _VENDOR_DOCS,
            {
                "alpha": _seed_of(
                    3,
                    [*_VENDOR_CARD, SeedNode(id="depot", name="Depot")],
                    _VENDOR_EDGES,
                ),
                "beta": None,
            },
        ),
        (
            _VENDOR_DOCS,
            {
                "alpha": _seed_of(
                    3,
                    [
                        _VENDOR_CARD[0].model_copy(update={"description": "edited"}),
                        *_VENDOR_CARD[1:],
                        SeedNode(id="depot", name="Depot"),
                    ],
                    _VENDOR_EDGES,
                ),
                "beta": _seed_of(2, _VENDOR_CARD[1:]),
            },
        ),
        (_VENDOR_DOCS, {"alpha": None, "beta": None}),
    ]
)
# A second seed states only Vendor's properties, then is removed: nothing
# else of Vendor changes (the first seed still states it), and its seed
# properties are gone from both stores.
@example(
    rounds=[
        (
            _VENDOR_DOCS,
            {
                "alpha": _seed_of(1, _VENDOR_CARD[:1]),
                "beta": _seed_of(
                    1,
                    [SeedNode(id="vendor", name="Vendor", properties={"tier": "gold"})],
                ),
            },
        ),
        (_VENDOR_DOCS, {"alpha": _seed_of(1, _VENDOR_CARD[:1]), "beta": None}),
    ]
)
# The document goes, the seed stays: Vendor becomes seed-only (rank 0).
@example(
    rounds=[
        (
            _VENDOR_DOCS,
            {"alpha": _seed_of(2, _VENDOR_CARD, _VENDOR_EDGES[:2]), "beta": None},
        ),
        (
            dict.fromkeys(_PATHS),
            {"alpha": _seed_of(2, _VENDOR_CARD, _VENDOR_EDGES[:2]), "beta": None},
        ),
    ]
)
def test_incremental_seed_rounds_match_a_full_build(rounds) -> None:
    """Rounds also add, edit, re-shard and remove seed graphs whose node
    cards name document entities: the stores still hold what a full build
    over the documents and the configured seeds holds, IRIs, source kinds,
    confidences, ranks and weights included."""
    config = Config()
    graph = FakeGraphStore()
    vector = FakeVectorStore(opensearch_config=config.indexing.opensearch)
    manager = IndexingManager(config=config, vector_indexer=vector, graph_indexer=graph)
    inc = IncrementalIndexer(FakeDocStatusStore(), manager)

    for state, seeds in rounds:
        corpus = _convertible_corpus(state, seeds, config)
        if corpus is None:
            continue
        _run(inc, corpus)

        assert _stored_seed_state(graph, vector) == _expected_seed_state(corpus)


_typed_seeded_round = st.tuples(
    _typed_round,
    st.fixed_dictionaries(
        {
            name: st.none()
            | _seeds(
                entity_types=("ORGANIZATION", "person", "vendor", None),
                relationship_types=tuple(_RELATIONSHIP_TYPES),
                collisions=_COLLISIONS,
            )
            for name in _SEED_GRAPHS
        }
    ),
)


@pytest.mark.slow
@pytest.mark.timeout(600)
@settings(
    max_examples=75,
    deadline=None,
    suppress_health_check=[HealthCheck.too_slow],
)
@given(rounds=st.lists(_typed_seeded_round, min_size=1, max_size=4))
# A seed types Vendor as a vendor (off schema: strict drops the node and its
# SUPPLIES edge) and Mill as an ORGANIZATION supplying Buyer; a.txt types
# Vendor as an ORGANIZATION. Re-sharded, then removed.
@example(
    rounds=[
        (
            {
                _PATHS[0]: [
                    ([("Vendor", "ORGANIZATION"), ("Buyer", "person")], [], [])
                ],
                _PATHS[1]: None,
                _PATHS[2]: None,
            },
            {
                "alpha": _seed_of(
                    1,
                    [
                        SeedNode(id="vendor", name="Vendor", type="vendor"),
                        SeedNode(id="mill", name="Mill", type="ORGANIZATION"),
                        SeedNode(id="buyer", name="Buyer", type="person"),
                    ],
                    [
                        SeedEdge(source="vendor", target="buyer", type="SUPPLIES"),
                        SeedEdge(source="mill", target="buyer", type="supplies"),
                        SeedEdge(source="mill", target="vendor", type="KNOWS"),
                    ],
                ),
                "beta": None,
            },
        ),
        (
            {
                _PATHS[0]: [
                    ([("Vendor", "ORGANIZATION"), ("Buyer", "person")], [], [])
                ],
                _PATHS[1]: None,
                _PATHS[2]: None,
            },
            {
                "alpha": _seed_of(
                    3,
                    [
                        SeedNode(id="mill", name="Mill", type="ORGANIZATION"),
                        SeedNode(id="buyer", name="Buyer", type="person"),
                    ],
                    [SeedEdge(source="mill", target="buyer", type="supplies")],
                ),
                "beta": None,
            },
        ),
        (
            {
                _PATHS[0]: [
                    ([("Vendor", "ORGANIZATION"), ("Buyer", "person")], [], [])
                ],
                _PATHS[1]: None,
                _PATHS[2]: None,
            },
            {"alpha": None, "beta": None},
        ),
    ]
)
@pytest.mark.parametrize("mode", ["align", "strict"])
def test_incremental_typed_seed_rounds_match_a_full_build(mode: str, rounds) -> None:
    """The strict variant with typed seeds (declared, respelled, undeclared
    and no types), converted under the run's schema: the stores hold what a
    full build holds, schema annotations included."""
    config = _CONFIGS[mode]
    graph = FakeGraphStore(config)
    vector = FakeVectorStore(opensearch_config=config.indexing.opensearch)
    manager = IndexingManager(config=config, vector_indexer=vector, graph_indexer=graph)
    inc = IncrementalIndexer(FakeDocStatusStore(), manager)
    annotator = SchemaAnnotator(config.processing.graph_extraction.extraction_schema())

    def extract(corpus: dict[str, Any]):
        return _strict_extract(corpus, mode)

    for state, seeds in rounds:
        corpus = _convertible_corpus(state, seeds, config)
        if corpus is None:
            continue
        _run(inc, corpus, extract)

        assert _stored_seed_state(graph, vector) == _expected_seed_state(
            corpus, extract
        )
        _, _, entities, edges = extract(corpus)
        expected = _annotations(
            annotator.entities(entities), annotator.relationships(edges)
        )
        assert (
            _annotations(
                graph.read_entities(sorted(graph.ids("entities"))),
                graph.read_relationships(sorted(graph.ids("relationships"))),
            )
            == expected
        )
        if mode == "strict":
            assert all(v[0] is True for v in expected[1].values())
