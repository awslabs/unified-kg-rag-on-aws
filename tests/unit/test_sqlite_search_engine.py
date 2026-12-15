# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""``SQLiteSearchEngine``: the query DSL subset, administration and errors.

The engine stands in for OpenSearch behind the unchanged ``OpenSearchIndexer``
and ``OpenSearchRetriever``, so besides each DSL clause this runs every request
shape ``OpenSearchRetriever._build_search_bodies`` builds against it, and the
indexer's alias swap, ``_meta`` and settings checks.
"""

from __future__ import annotations

import asyncio
import gc
import logging
import math
import sqlite3
from datetime import UTC
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from opensearchpy.exceptions import NotFoundError

from tests.fixtures.fakes.embeddings import HashingEmbeddingFactory
from unified_kg_rag.adapters.aws.opensearch import is_index_not_found
from unified_kg_rag.adapters.local.search_engine import SQLiteSearchEngine
from unified_kg_rag.adapters.local.search_engine import engine as engine_module
from unified_kg_rag.adapters.local.search_engine import query as query_module
from unified_kg_rag.adapters.local.search_engine.query import (
    LoadedIndex,
    VectorField,
    evaluate,
    parse_sort,
    resolve_path,
    sort_hits,
    top_hits,
    vector_scores,
)
from unified_kg_rag.adapters.retrievers.opensearch_retriever import OpenSearchRetriever
from unified_kg_rag.adapters.storage.opensearch_indexer import OpenSearchIndexer
from unified_kg_rag.domain.models import (
    Claim,
    CommunityReport,
    Config,
    Entity,
    Relationship,
    SearchQuery,
    SearchType,
    SummaryNode,
    TextUnit,
)
from unified_kg_rag.domain.models.config import LanguageCode
from unified_kg_rag.shared import AWSServiceError, ConfigurationError
from unified_kg_rag.shared.exceptions import (
    StoreConfigurationError,
    StoreRequestRejectedError,
    StoreTimeoutError,
)

pytestmark = pytest.mark.unit

INDEX = "things-1"
ALIAS = "things"


def _knn(space_type: str) -> dict[str, Any]:
    return {
        "type": "knn_vector",
        "dimension": 2,
        "method": {"name": "hnsw", "space_type": space_type, "engine": "lucene"},
    }


MAPPING: dict[str, Any] = {
    "settings": {"number_of_shards": 1, "index.knn": True},
    "mappings": {
        "_meta": {"embedding_model": "m", "embedding_dimension": 2},
        "dynamic_templates": [
            {
                "strings_as_keywords": {
                    "match_mapping_type": "string",
                    "mapping": {"type": "keyword"},
                }
            }
        ],
        "properties": {
            "id": {"type": "keyword"},
            "name": {
                "type": "text",
                "analyzer": "standard",
                "fields": {"keyword": {"type": "keyword"}},
            },
            "description": {"type": "text", "analyzer": "standard"},
            "type": {"type": "keyword"},
            "rank": {"type": "double"},
            "text_unit_ids": {"type": "keyword"},
            "attributes": {"type": "object", "dynamic": True},
            "vec": _knn("cosinesimil"),
            "vec_l2": _knn("l2"),
            "vec_ip": _knn("innerproduct"),
        },
    },
}

DOCS: list[dict[str, Any]] = [
    {
        "id": "a",
        "name": "Vendor",
        "description": "Vendor supplies widgets",
        "type": "ORG",
        "rank": 3,
        "text_unit_ids": ["t1", "t2"],
        "attributes": {"region": {"code": "EU"}},
        "attr_category": "contract",
        "vec": [1.0, 0.0],
        "vec_l2": [0.0, 0.0],
        "vec_ip": [1.0, 0.0],
    },
    {
        "id": "b",
        "name": "Buyer",
        "description": "Buyer orders widgets from Vendor",
        "type": "ORG",
        "rank": 2,
        "text_unit_ids": ["t1"],
        "attributes": {"region": {"code": "US"}},
        "vec": [0.0, 1.0],
        "vec_l2": [3.0, 4.0],
        "vec_ip": [-1.0, 0.0],
    },
    {
        "id": "c",
        "name": "Depot",
        "description": "Depot stores widgets",
        "type": "LOCATION",
        "rank": 1,
        "text_unit_ids": ["t2"],
        "vec": [1.0, 1.0],
        "vec_l2": [1.0, 0.0],
        "vec_ip": [0.5, 0.5],
    },
]


@pytest.fixture
def engine(tmp_path: Path) -> SQLiteSearchEngine:
    engine = SQLiteSearchEngine(tmp_path / "vector.sqlite3")
    engine.create_index(INDEX, MAPPING)
    engine.update_alias(ALIAS, INDEX)
    assert engine.bulk_index(INDEX, DOCS) == {"errors": False, "items": []}
    yield engine
    engine.close()


def _search(engine: SQLiteSearchEngine, query: dict[str, Any], **extra: Any) -> dict:
    body = {"size": extra.pop("size", 10), "query": query}
    body.update(extra.pop("body", {}))
    return engine.search(index=ALIAS, body=body, **extra)


def _hits(engine: SQLiteSearchEngine, query: dict[str, Any], **extra: Any) -> dict:
    response = _search(engine, query, **extra)
    return {hit["_id"]: hit["_score"] for hit in response["hits"]["hits"]}


def _ids(engine: SQLiteSearchEngine, query: dict[str, Any], **extra: Any) -> list:
    return [hit["_id"] for hit in _search(engine, query, **extra)["hits"]["hits"]]


# --------------------------------------------------------------------------- #
# DSL clauses
# --------------------------------------------------------------------------- #


def test_match_all_scores_one(engine) -> None:
    assert _hits(engine, {"match_all": {}}) == {"a": 1.0, "b": 1.0, "c": 1.0}


def test_ids_query_scores_one_and_skips_missing_ids(engine) -> None:
    assert _hits(engine, {"ids": {"values": ["c", "a", "zz"]}}) == {"a": 1.0, "c": 1.0}


@pytest.mark.parametrize(
    ("clause", "expected"),
    [
        ({"term": {"type": "ORG"}}, {"a", "b"}),
        ({"term": {"type": {"value": "LOCATION"}}}, {"c"}),
        # An array matches when any element does.
        ({"term": {"text_unit_ids": "t2"}}, {"a", "c"}),
        ({"terms": {"text_unit_ids": ["t1", "zz"]}}, {"a", "b"}),
        ({"terms": {"id": ["a", "c"]}}, {"a", "c"}),
        # A text field matches a term against its analyzed (lowercased) tokens;
        # the term itself is not analyzed.
        ({"term": {"name": "vendor"}}, {"a"}),
        ({"term": {"name": "Vendor"}}, set()),
        # The keyword sub-field matches the original value exactly.
        ({"term": {"name.keyword": "Vendor"}}, {"a"}),
        ({"term": {"name.keyword": "vendor"}}, set()),
        # attributes.<path> is a dotted path into the dynamic object.
        ({"term": {"attributes.region.code": "US"}}, {"b"}),
        # An unmapped string is a keyword.
        ({"term": {"attr_category": "contract"}}, {"a"}),
        ({"term": {"rank": 2}}, {"b"}),
        ({"terms": {"rank": ["1", 3]}}, {"a", "c"}),
        ({"range": {"rank": {"gte": 2}}}, {"a", "b"}),
        ({"range": {"rank": {"gt": 1, "lt": 3}}}, {"b"}),
        ({"range": {"rank": {"lte": 1}}}, {"c"}),
        ({"range": {"type": {"gte": "M"}}}, {"a", "b"}),
    ],
)
def test_filters(engine, clause: dict, expected: set) -> None:
    hits = _hits(engine, {"bool": {"filter": [clause]}})
    assert set(hits) == expected
    # A filter-only bool scores 0.
    assert all(score == 0.0 for score in hits.values())


def _keyword_scan(index: LoadedIndex, path: str, values: list[Any]) -> set[str]:
    """A keyword term filter as a scan of every document (the reference)."""

    def keyword(value: Any) -> str:
        # As OpenSearch indexes a JSON value into a keyword: 1.0 is "1.0".
        if isinstance(value, bool):
            return "true" if value else "false"
        return str(value)

    spec = index.specs.get(path)
    source_path = spec.source_path if spec and spec.source_path else path
    wanted = {keyword(v) for v in values}
    return {
        doc_id
        for doc_id, source in index.sources.items()
        if any(keyword(v) in wanted for v in resolve_path(source, source_path))
    }


def test_keyword_term_filters_match_a_scan_of_every_document() -> None:
    rng = np.random.default_rng(11)
    pool: list[Any] = ["x", "y", "X", "1", 1, 1.0, 2.5, True, "true", False, None]

    def pick() -> Any:
        return pool[int(rng.integers(len(pool)))]

    sources: dict[str, dict[str, Any]] = {}
    for i in range(60):
        source: dict[str, Any] = {
            "kw": pick(),
            "kws": [pick() for _ in range(int(rng.integers(0, 4)))],
            "name": str(pick()),
            "attributes": {"region": {"code": pick()}, "tags": [pick(), [pick()]]},
            "loose": pick(),
        }
        sources[f"d{i:02d}"] = {k: v for k, v in source.items() if rng.random() < 0.8}
    index = LoadedIndex(
        name="keywords",
        generation=1,
        mappings={
            "properties": {
                "kw": {"type": "keyword"},
                "kws": {"type": "keyword"},
                "name": {
                    "type": "text",
                    "analyzer": "standard",
                    "fields": {"keyword": {"type": "keyword"}},
                },
                "attributes": {"type": "object", "dynamic": True},
            }
        },
        settings={},
        sources=sources,
        vectors={},
    )
    paths = ["kw", "kws", "name.keyword", "attributes.region.code"]
    paths += ["attributes.tags", "loose", "absent"]
    for path in paths:
        for value in pool:
            if value is None:
                continue
            got = set(evaluate(index, {"term": {path: value}}))
            assert got == _keyword_scan(index, path, [value]), (path, value)
        values = [v for v in pool[:5] if v is not None]
        got = set(evaluate(index, {"terms": {path: values}}))
        assert got == _keyword_scan(index, path, values), path


def test_keyword_filters_are_looked_up_not_scanned(monkeypatch) -> None:
    # A 50-id filter over 50k documents resolved every document's field in
    # Python on every query; now the first query builds a value -> ids map.
    index = _vector_index("l2", np.ones((40, 2), dtype=np.float32))
    calls = []
    real = query_module.resolve_path
    monkeypatch.setattr(
        query_module,
        "resolve_path",
        lambda source, path: calls.append(path) or real(source, path),
    )
    assert set(evaluate(index, {"term": {"bucket": "3"}})) == {"d003"}
    built = len(calls)
    assert set(evaluate(index, {"terms": {"group": ["0", "zz"]}})) == {
        f"d{i:03d}" for i in range(0, 40, 3)
    }
    assert len(calls) == 2 * built
    assert set(evaluate(index, {"terms": {"bucket": ["5", "7"]}})) == {"d005", "d007"}
    assert set(evaluate(index, {"term": {"group": "1"}})) == {
        f"d{i:03d}" for i in range(1, 40, 3)
    }
    assert len(calls) == 2 * built


def test_keyword_filters_see_documents_written_after_a_query(engine) -> None:
    clause = {"bool": {"filter": [{"term": {"type": "ORG"}}]}}
    assert set(_hits(engine, clause)) == {"a", "b"}
    engine.bulk_index(INDEX, [{**DOCS[2], "type": "ORG"}])
    assert set(_hits(engine, clause)) == {"a", "b", "c"}


def test_bool_must_with_filter_scores_the_must_clause(engine) -> None:
    lexical = {"multi_match": {"query": "widgets vendor", "fields": ["description"]}}
    plain = _hits(engine, lexical)
    filtered = _hits(
        engine, {"bool": {"must": [lexical], "filter": [{"term": {"type": "ORG"}}]}}
    )
    assert set(filtered) == {"a", "b"}
    assert filtered == {k: plain[k] for k in ("a", "b")}


def test_bool_must_match_all_scores_one_as_a_clause(engine) -> None:
    # match_all in must: every document at 1, intersected with the other
    # required clauses, plus their scores (what OpenSearch answers).
    lexical = {"multi_match": {"query": "widgets vendor", "fields": ["description"]}}
    plain = _hits(engine, lexical)
    every = _hits(engine, {"match_all": {}})
    match_all = {"match_all": {}}
    assert _hits(engine, {"bool": {"must": [match_all]}}) == every
    assert _hits(
        engine,
        {"bool": {"must": [match_all], "filter": [{"terms": {"id": ["a", "c", "x"]}}]}},
    ) == {"a": 1.0, "c": 1.0}
    assert _hits(engine, {"bool": {"must": [match_all, lexical]}}) == {
        k: 1.0 + v for k, v in plain.items()
    }
    assert _hits(
        engine,
        {"bool": {"must": [match_all], "must_not": [{"term": {"type": "ORG"}}]}},
    ) == {k: 1.0 for k in every if k not in {"a", "b"}}
    with pytest.raises(StoreRequestRejectedError):
        _hits(engine, {"bool": {"must": [{"match_all": {"boost": 2}}]}})


def test_bool_must_match_all_beside_a_filter_lists_no_document(
    engine, monkeypatch
) -> None:
    # The retriever's id fetch (``{"must": [match_all], "filter": [ids]}``)
    # listed every document of the index (31k entities on a 200-question
    # corpus) under the GIL, which concurrent queries waited on.
    monkeypatch.setitem(
        query_module._CLAUSES,
        "match_all",
        lambda index, body: pytest.fail("match_all listed the index"),
    )
    assert _hits(
        engine,
        {"bool": {"must": [{"match_all": {}}], "filter": [{"terms": {"id": ["b"]}}]}},
    ) == {"b": 1.0}


def test_bool_should_is_optional_next_to_must_and_adds_its_score(engine) -> None:
    must = {"multi_match": {"query": "widgets", "fields": ["description"]}}
    should = {"multi_match": {"query": "depot", "fields": ["description"]}}
    base = _hits(engine, must)
    both = _hits(engine, {"bool": {"must": [must], "should": [should]}})
    assert set(both) == {"a", "b", "c"}
    assert both["a"] == pytest.approx(base["a"])
    assert both["c"] > base["c"]
    # Next to a filter alone, should is optional too (and is the score).
    with_filter = _hits(
        engine, {"bool": {"filter": [{"term": {"type": "ORG"}}], "should": [should]}}
    )
    assert with_filter == {"a": 0.0, "b": 0.0}


def test_bool_with_only_should_needs_one_match(engine) -> None:
    should = [
        {"term": {"type": "LOCATION"}},
        {"term": {"attr_category": "contract"}},
    ]
    assert _hits(engine, {"bool": {"should": should}}) == {"a": 1.0, "c": 1.0}
    assert set(_hits(engine, {"bool": {}})) == {"a", "b", "c"}


def test_multi_match_takes_the_best_field(engine) -> None:
    by_name = _hits(engine, {"multi_match": {"query": "vendor", "fields": ["name"]}})
    by_description = _hits(
        engine, {"multi_match": {"query": "vendor", "fields": ["description"]}}
    )
    both = _hits(
        engine,
        {
            "multi_match": {
                "query": "vendor",
                "fields": ["name", "description"],
                "fuzziness": "AUTO",
                "max_expansions": 10,
            }
        },
    )
    assert set(both) == {"a", "b"}
    assert both["a"] == pytest.approx(max(by_name["a"], by_description["a"]))
    assert both["b"] == pytest.approx(by_description["b"])
    # An unmapped or non-text field is skipped, as by OpenSearch.
    assert (
        _hits(engine, {"multi_match": {"query": "ORG", "fields": ["type", "nope"]}})
        == {}
    )


@pytest.mark.parametrize(
    ("query", "expected"),
    [
        ("fire system", "fire"),
        ("interest bill amount", "bill"),
        ("computer name detail", "computer"),
    ],
)
def test_english_multi_match_keeps_content_words(
    tmp_path: Path, query: str, expected: str
) -> None:
    # Only Lucene's 33 English stop words are dropped, as by OpenSearch; a
    # wider list (scikit-learn's 318) drops these whole queries.
    engine = SQLiteSearchEngine(tmp_path / "english.sqlite3")
    try:
        engine.create_index(
            "en",
            {
                "mappings": {
                    "properties": {"text": {"type": "text", "analyzer": "english"}}
                }
            },
        )
        engine.bulk_index(
            "en",
            [
                {"id": "fire", "text": "The fire system failed"},
                {"id": "bill", "text": "Interest on the bill amount is due"},
                {"id": "computer", "text": "Each computer has a name and a detail"},
            ],
        )
        response = engine.search(
            index="en",
            body={"query": {"multi_match": {"query": query, "fields": ["text"]}}},
        )
        assert [hit["_id"] for hit in response["hits"]["hits"]] == [expected]
    finally:
        engine.close()


def test_knn_cosine_scores_and_top_k(engine) -> None:
    hits = _hits(engine, {"knn": {"vec": {"vector": [1.0, 0.0], "k": 2}}})
    # (1 + cos) / 2: a = 1, c = (1 + 1/sqrt 2) / 2, b = 0.5 (not in the top 2)
    assert hits == {
        "a": pytest.approx(1.0),
        "c": pytest.approx((1 + 1 / math.sqrt(2)) / 2),
    }


def test_knn_l2_and_innerproduct_scores(engine) -> None:
    l2 = _hits(engine, {"knn": {"vec_l2": {"vector": [0.0, 0.0], "k": 3}}})
    assert l2 == {
        "a": pytest.approx(1.0),
        "c": pytest.approx(1 / 2),
        "b": pytest.approx(1 / 26),
    }
    ip = _hits(engine, {"knn": {"vec_ip": {"vector": [1.0, 0.0], "k": 3}}})
    # ip >= 0: ip + 1; ip < 0: 1 / (1 - ip)
    assert ip == {
        "a": pytest.approx(2.0),
        "c": pytest.approx(1.5),
        "b": pytest.approx(0.5),
    }


def test_knn_filters_first_then_takes_top_k(engine) -> None:
    hits = _hits(
        engine,
        {
            "knn": {
                "vec": {
                    "vector": [1.0, 0.0],
                    "k": 1,
                    "filter": {"bool": {"filter": [{"term": {"type": "ORG"}}]}},
                }
            }
        },
    )
    assert list(hits) == ["a"]
    hits = _hits(
        engine,
        {
            "knn": {
                "vec": {
                    "vector": [1.0, 0.0],
                    "k": 1,
                    "filter": {"bool": {"filter": [{"term": {"id": "b"}}]}},
                }
            }
        },
    )
    assert hits == {"b": pytest.approx(0.5)}


class _NoCopyMatrix(np.ndarray):
    """A stored matrix that fails when a query copies rows out of it."""

    def __getitem__(self, key: Any) -> Any:
        raise AssertionError("the kNN query copied the stored matrix")


def _vector_index(space_type: str, matrix: np.ndarray) -> LoadedIndex:
    ids = [f"d{i:03d}" for i in range(len(matrix))]
    spec = {
        "type": "knn_vector",
        "dimension": matrix.shape[1],
        "method": {"name": "hnsw", "space_type": space_type, "engine": "lucene"},
    }
    return LoadedIndex(
        name="vectors",
        generation=1,
        mappings={
            "properties": {
                "vec": spec,
                "group": {"type": "keyword"},
                "bucket": {"type": "keyword"},
            },
        },
        settings={},
        sources={
            doc_id: {"group": str(i % 3), "bucket": str(i % 40)}
            for i, doc_id in enumerate(ids)
        },
        vectors={
            "vec": VectorField(
                ids=ids,
                rows={doc_id: i for i, doc_id in enumerate(ids)},
                matrix=matrix,
                norms=np.linalg.norm(matrix, axis=1).astype(np.float32),
                dimension=matrix.shape[1],
                space_type=space_type,
            )
        },
    )


def _knn_by_full_sort(
    index: LoadedIndex, query: list[float], k: int, only: tuple[str, str] | None
) -> dict[str, float]:
    """The kNN answer as a sort of every candidate's score."""
    stored = index.vectors["vec"]
    ids = [
        i for i in stored.ids if only is None or index.sources[i][only[0]] == only[1]
    ]
    rows = np.array([stored.rows[i] for i in ids], dtype=np.int64)
    scores = vector_scores(stored, np.asarray(query, dtype=np.float32), rows)
    ranked = sorted(zip(ids, scores.tolist(), strict=True), key=lambda p: (-p[1], p[0]))
    return dict(ranked[:k])


@pytest.mark.parametrize("space_type", ["cosinesimil", "l2", "innerproduct"])
def test_knn_top_k_matches_a_full_sort_with_ties(space_type: str) -> None:
    # Few distinct vectors, so many documents tie on the k-th score: the
    # ties are broken by id, as a sort of every score breaks them.
    rng = np.random.default_rng(7)
    distinct = rng.integers(-2, 3, size=(6, 4)).astype(np.float32)
    distinct[np.all(distinct == 0, axis=1)] = 1.0
    matrix = distinct[rng.integers(0, len(distinct), size=120)]
    index = _vector_index(space_type, matrix)
    # A third of the rows (scored in place) and 2.5% of them (gathered).
    for query in ([1.0, 0.0, -1.0, 2.0], distinct[0].tolist()):
        for k in (1, 2, 3, 5, 17, 40, 119, 120, 500):
            for only in (None, ("group", "1"), ("bucket", "3")):
                body: dict[str, Any] = {"vector": query, "k": k}
                if only is not None:
                    body["filter"] = {"term": {only[0]: only[1]}}
                assert evaluate(index, {"knn": {"vec": body}}) == _knn_by_full_sort(
                    index, query, k, only
                ), (k, only)


def test_unfiltered_knn_scores_the_stored_matrix_in_place() -> None:
    # Copying the matrix for every query made a query over 50k vectors of
    # 1024 dimensions spend most of its time in the copy.
    matrix = np.eye(4, dtype=np.float32)[[0, 1, 2, 3, 0]].view(_NoCopyMatrix)
    index = _vector_index("cosinesimil", matrix)
    hits = evaluate(index, {"knn": {"vec": {"vector": [1.0, 0.0, 0.0, 0.0], "k": 2}}})
    assert hits == {"d000": 1.0, "d004": 1.0}


@pytest.mark.parametrize("space_type", ["cosinesimil", "innerproduct"])
def test_knn_filtered_to_most_rows_scores_the_stored_matrix_in_place(
    space_type: str,
) -> None:
    # Copying 90% of 50k x 1024 rows out took 20x the product over all rows.
    matrix = np.eye(4, dtype=np.float32)[[0, 1, 2, 3, 0, 1]].view(_NoCopyMatrix)
    index = _vector_index(space_type, matrix)
    body = {
        "vector": [1.0, 0.0, 0.0, 0.0],
        "k": 2,
        "filter": {"terms": {"group": ["0", "1"]}},
    }
    hits = evaluate(index, {"knn": {"vec": body}})
    assert list(hits) == ["d000", "d004"]


@pytest.mark.parametrize("space_type", ["cosinesimil", "l2", "innerproduct"])
def test_knn_under_an_exclusion_only_filter_answers_as_any_filter(
    space_type: str,
) -> None:
    # The same exclusion as a must_not-only bool (listed by what it
    # excludes) and wrapped in a filter clause (every allowed document
    # listed): one answer, ties included.
    rng = np.random.default_rng(11)
    distinct = rng.integers(-2, 3, size=(5, 4)).astype(np.float32)
    distinct[np.all(distinct == 0, axis=1)] = 1.0
    index = _vector_index(space_type, distinct[rng.integers(0, 5, size=90)])
    for excluded in (
        [{"term": {"group": "1"}}],
        [{"term": {"bucket": "3"}}, {"terms": {"bucket": ["5", "9"]}}],
        [{"term": {"group": "none"}}],
        [{"terms": {"group": ["0", "1", "2"]}}],
    ):
        for k in (1, 3, 17, 89, 500):
            for vector in ([1.0, 0.0, -1.0, 2.0], distinct[0].tolist()):
                only_not = {"bool": {"must_not": excluded}}
                wrapped = {"bool": {"filter": [only_not]}}
                assert evaluate(
                    index,
                    {"knn": {"vec": {"vector": vector, "k": k, "filter": only_not}}},
                ) == evaluate(
                    index,
                    {"knn": {"vec": {"vector": vector, "k": k, "filter": wrapped}}},
                ), (
                    excluded,
                    k,
                )


def test_knn_under_an_exclusion_only_filter_reads_only_the_excluded_rows() -> None:
    # The text units' seed-graph exclusion listed every other passage (and
    # read its row) under the GIL on each passage search.
    class CountingRows(dict):
        reads = 0

        def get(self, key, default=None):
            CountingRows.reads += 1
            return super().get(key, default)

    index = _vector_index("cosinesimil", np.eye(4, dtype=np.float32)[[0, 1, 2, 3] * 20])
    stored = index.vectors["vec"]
    stored.rows = CountingRows(stored.rows)
    body = {
        "vector": [1.0, 0.0, 0.0, 0.0],
        "k": 3,
        "filter": {"bool": {"must_not": [{"term": {"bucket": "0"}}]}},
    }
    assert list(evaluate(index, {"knn": {"vec": body}})) == ["d004", "d008", "d012"]
    assert CountingRows.reads == 2  # d000 and d040, the excluded


def test_bool_should_over_knn_clauses_sums_them(engine) -> None:
    one = _hits(engine, {"knn": {"vec": {"vector": [1.0, 0.0], "k": 3}}})
    two = _hits(engine, {"knn": {"vec_ip": {"vector": [1.0, 0.0], "k": 3}}})
    summed = _hits(
        engine,
        {
            "bool": {
                "should": [
                    {"knn": {"vec": {"vector": [1.0, 0.0], "k": 3}}},
                    {"knn": {"vec_ip": {"vector": [1.0, 0.0], "k": 3}}},
                ]
            }
        },
    )
    assert summed == {k: pytest.approx(one[k] + two[k]) for k in one}


def test_lexical_and_vector_queries_return_raw_scores(engine) -> None:
    lexical = _hits(engine, {"multi_match": {"query": "depot", "fields": ["name"]}})
    # BM25, not normalized: N = 3, n = 1, tf = dl = avgdl = 1.
    assert lexical == {"c": pytest.approx(math.log(1 + 2.5 / 1.5) * 2.2 / 2.2)}
    vector = _hits(engine, {"knn": {"vec_l2": {"vector": [0.0, 1.0], "k": 1}}})
    assert vector == {"a": pytest.approx(0.5)}  # 1 / (1 + 1)


def test_ties_break_by_id_and_size_truncates(engine) -> None:
    response = _search(engine, {"match_all": {}}, size=2)
    assert [h["_id"] for h in response["hits"]["hits"]] == ["a", "b"]
    assert response["hits"]["total"] == {"value": 3, "relation": "eq"}
    assert _search(engine, {"match_all": {}}, size=0)["hits"]["hits"] == []


@pytest.mark.parametrize(
    ("track", "total"),
    [
        (2, {"value": 2, "relation": "gte"}),
        (3, {"value": 3, "relation": "eq"}),
        (True, {"value": 3, "relation": "eq"}),
        (False, None),
    ],
)
def test_track_total_hits_counts_as_opensearch_does(
    engine, track: bool | int, total: dict[str, Any] | None
) -> None:
    # Counted up to the number (10,000 when unset), a lower bound past it;
    # no total when off. An id lookup counts the same way.
    for query in ({"match_all": {}}, {"ids": {"values": ["a", "b", "c"]}}):
        hits = _search(engine, query, size=1, body={"track_total_hits": track})["hits"]
        assert hits.get("total") == total
    with pytest.raises(StoreRequestRejectedError):
        _search(engine, {"match_all": {}}, body={"track_total_hits": -1})


def test_source_excludes_and_vectors(engine) -> None:
    (hit,) = _search(
        engine,
        {"ids": {"values": ["a"]}},
        body={"_source": {"excludes": ["*_l2", "vec_ip"]}},
    )["hits"]["hits"]
    assert hit["_index"] == INDEX
    assert hit["_source"]["vec"] == [1.0, 0.0]
    assert "vec_l2" not in hit["_source"] and "vec_ip" not in hit["_source"]
    assert hit["_source"]["attributes"] == {"region": {"code": "EU"}}
    (hit,) = _search(engine, {"term": {"id": "a"}}, body={"_source": False})["hits"][
        "hits"
    ]
    assert "_source" not in hit
    # Only the included top-level fields (the incremental lookups read the
    # attributes or the text units, not the whole document).
    for query in ({"ids": {"values": ["a"]}}, {"term": {"id": "a"}}):
        (hit,) = _search(
            engine, query, body={"_source": {"includes": ["attributes", "vec"]}}
        )["hits"]["hits"]
        assert set(hit["_source"]) == {"attributes", "vec"}


def test_a_source_filter_matches_each_field_name_once(engine, monkeypatch) -> None:
    # Every field of every hit was matched against every pattern: a page of
    # hits repeats the same few names, so each is answered once a search,
    # and a plain name by set membership.
    calls: list[tuple[str, str]] = []
    real = engine_module.fnmatchcase

    def counted(name: str, pattern: str) -> bool:
        calls.append((name, pattern))
        return real(name, pattern)

    monkeypatch.setattr(engine_module, "fnmatchcase", counted)
    hits = _search(
        engine, {"match_all": {}}, body={"_source": {"excludes": ["*_l2", "vec_ip"]}}
    )["hits"]["hits"]
    assert len(hits) > 1
    assert all("vec_l2" not in h["_source"] and "vec" in h["_source"] for h in hits)
    assert calls and len(calls) == len(set(calls))
    assert {pattern for _, pattern in calls} == {"*_l2"}


def test_id_lookups_read_sql_without_loading_the_index(engine, monkeypatch) -> None:
    monkeypatch.setattr(
        engine, "_load", lambda index: pytest.fail("loaded the index for an id lookup")
    )
    assert _hits(engine, {"ids": {"values": ["b", "a"]}}) == {"a": 1.0, "b": 1.0}
    assert _hits(engine, {"bool": {"filter": [{"terms": {"id": ["c", "x"]}}]}}) == {
        "c": 0.0
    }
    (hit,) = _search(
        engine,
        {"bool": {"filter": {"term": {"id": "a"}}}},
        body={"_source": {"excludes": ["*_l2", "*_ip"]}},
    )["hits"]["hits"]
    assert hit["_source"]["vec"] == [1.0, 0.0] and "vec_l2" not in hit["_source"]


# --------------------------------------------------------------------------- #
# Fail fast on anything outside the subset
# --------------------------------------------------------------------------- #


def test_must_not_leaves_out_what_it_matches(engine) -> None:
    # The filtered walk's exclude: alone (every other document, unscored)
    # and next to a filter.
    every = set(_hits(engine, {"match_all": {}}))
    ids = ["a"]
    alone = _hits(engine, {"bool": {"must_not": [{"terms": {"id": ids}}]}})
    assert set(alone) == every - {"a"} and set(alone.values()) == {0.0}
    both = _hits(
        engine,
        {
            "bool": {
                "filter": [{"terms": {"id": ["a", "b"]}}],
                "must_not": {"term": {"id": "b"}},
            }
        },
    )
    assert set(both) == {"a"}


@pytest.mark.parametrize(
    "query",
    [
        {"match": {"name": "vendor"}},
        {"bool": {"must": [], "minimum_should_match": 1}},
        {"multi_match": {"query": "x", "fields": ["name"], "type": "phrase"}},
        {"multi_match": {"query": "x", "fields": ["name^2"]}},
        {"knn": {"vec": {"vector": [1.0, 0.0], "k": 1, "min_score": 0.5}}},
        {"knn": {"name": {"vector": [1.0, 0.0], "k": 1}}},
        {"knn": {"vec": {"vector": [0.0, 0.0], "k": 1}}},
        {"term": {"rank": "high"}},
        {"range": {"rank": {"gte": 1, "format": "x"}}},
        {"bool": {"filter": [{"hybrid": {"queries": []}}]}},
        # No hybrid query: OpenSearchRetriever fuses its sub-searches itself.
        {"hybrid": {"queries": [{"match_all": {}}, {"match_all": {}}]}},
        {"term": {"type": "ORG"}, "match_all": {}},
    ],
)
def test_unsupported_queries_are_rejected(engine, query: dict) -> None:
    with pytest.raises(StoreRequestRejectedError):
        _search(engine, query)


def test_invalid_query_vector_dimension_is_the_opensearch_rejection(engine) -> None:
    with pytest.raises(StoreRequestRejectedError) as excinfo:
        _search(engine, {"knn": {"vec": {"vector": [1.0, 0.0, 0.0], "k": 1}}})
    assert "query vector has invalid dimension" in (excinfo.value.reason or "").lower()


@pytest.mark.parametrize(
    "kwargs",
    [
        {"index": ALIAS, "body": {"query": {"match_all": {}}, "sort": ["id"]}},
        {"index": ALIAS, "body": {"query": {"match_all": {}}}, "routing": "x"},
        {"index": ALIAS, "body": {"size": 10001}},
        {"index": ALIAS, "body": {"_source": {"includes": ["id"], "fields": []}}},
        # No search pipelines either.
        {"index": ALIAS, "body": {}, "search_pipeline": "p"},
        {"index": ALIAS, "body": {"sort": [{"rank": {"order": "up"}}]}},
        {"index": ALIAS, "body": {"sort": [{"rank": {"mode": "max"}}]}},
    ],
)
def test_unsupported_requests_are_rejected(engine, kwargs: dict) -> None:
    with pytest.raises(StoreRequestRejectedError):
        engine.search(**kwargs)


def _sorted_in_full(hits: list, sort: list) -> list:
    """The previous engine order: every hit sorted, one stable pass per field."""
    hits = sorted(hits, key=lambda hit: (-hit[2], hit[0].name, hit[1]))
    for entry in reversed(sort):
        ((path, options),) = entry.items()
        descending = options["order"] == "desc"

        def value(hit, path=path, descending=descending):
            index, doc_id, _ = hit
            raw = resolve_path(index.sources[doc_id], path)
            if index.specs[path].type == "integer":
                values = [float(v) for v in raw]
            else:
                values = [str(v) for v in raw]
            return (max(values) if descending else min(values)) if values else None

        keyed = [(value(hit), hit) for hit in hits]
        present = [pair for pair in keyed if pair[0] is not None]
        present.sort(key=lambda pair: pair[0], reverse=descending)
        hits = [hit for _, hit in present] + [hit for k, hit in keyed if k is None]
    return hits


def test_top_hits_and_sort_hits_select_the_head_of_the_full_sort() -> None:
    # Both took a full sort of every match for a page of size hits; the
    # partial selection must return exactly that page, ties included.
    rng = np.random.default_rng(7)
    mappings = {"properties": {"n": {"type": "integer"}, "k": {"type": "keyword"}}}

    def source() -> dict[str, Any]:
        doc: dict[str, Any] = {}
        if rng.random() < 0.8:
            doc["n"] = [int(v) for v in rng.integers(0, 4, rng.integers(1, 3))]
        if rng.random() < 0.8:
            doc["k"] = str(rng.choice(["a", "b", "c"]))
        return doc

    indices = [
        LoadedIndex(
            name=name,
            generation=1,
            mappings=mappings,
            settings={},
            sources={f"d{i:02d}": source() for i in range(40)},
            vectors={},
        )
        for name in ("i1", "i2")
    ]
    hits = [
        (index, doc_id, float(rng.integers(0, 3)))
        for index in indices
        for doc_id in index.sources
    ]
    sorts = [
        [{"n": {"order": "desc"}}],
        [{"k": {"order": "asc"}}, {"n": {"order": "asc"}}],
        [{"k": {"order": "desc"}}, {"n": {"order": "desc"}}],
    ]
    for size in (0, 1, 5, 79, 80, 200):
        assert top_hits(hits, size) == _sorted_in_full(hits, [])[:size]
        for sort in sorts:
            assert (
                sort_hits(hits, parse_sort(sort), size)
                == _sorted_in_full(hits, sort)[:size]
            )


_SORT_MAPPINGS = {
    "properties": {
        "n": {"type": "integer"},
        "k": {"type": "keyword"},
        "mixed": {"type": "keyword"},
    }
}
# The second index maps "mixed" as a number (one sort field, two kinds), and
# "id" too (its keyword ids sort as missing).
_SORT_MAPPINGS_2 = {
    "properties": {
        **_SORT_MAPPINGS["properties"],
        "mixed": {"type": "float"},
        "id": {"type": "float"},
    }
}
_SORT_SOURCE_VALUES = st.one_of(
    st.integers(-3, 3),
    st.sampled_from(
        [0.5, -0.0, 0.0, 1e9, float("inf"), float("nan"), "a", "b", "B", "", "é"]
    ),
    st.booleans(),
)
_SORT_SOURCES = st.lists(
    st.dictionaries(
        st.sampled_from(["n", "k", "mixed", "x.y"]),
        st.one_of(_SORT_SOURCE_VALUES, st.lists(_SORT_SOURCE_VALUES, max_size=3)),
    ),
    min_size=0,
    max_size=30,
)
_SORT_FIELDS = st.lists(
    st.tuples(st.sampled_from(["_score", "n", "k", "mixed", "x.y"]), st.booleans()),
    min_size=1,
    max_size=3,
)


def _comparator_sort(hits: list, fields: list, size: int) -> list:
    """``sort_hits`` with its comparator, as before the key path."""
    keys, relevance = query_module._sort_keys, query_module._relevance_top
    query_module._sort_keys = lambda keyed, fields: None
    query_module._relevance_top = lambda hits, size: None
    try:
        return sort_hits(hits, fields, size)
    finally:
        query_module._sort_keys, query_module._relevance_top = keys, relevance


@settings(max_examples=300, deadline=None)
@given(
    _SORT_SOURCES,
    _SORT_SOURCES,
    st.one_of(_SORT_FIELDS, st.just(query_module.RELEVANCE_SORT)),
    st.integers(0, 70),
    st.lists(st.sampled_from([0.0, 1.0, 2.5, math.nan]), min_size=60, max_size=60),
    st.sampled_from(["none", "own", "some"]),
)
def test_the_sort_key_orders_as_the_comparator(
    first: list, second: list, fields: list, size: int, scores: list, ids: str
) -> None:
    # Random hits of two indexes: missing, multi-valued, numeric and keyword
    # values, a keyword field whose values are numbers or booleans, a field
    # one index maps as a keyword and the other as a number, NaN, equal
    # scores; the relevance order with every, some or no source holding the
    # hit's id. A field the comparator cannot order (a number against a
    # keyword) raises on both paths alike.
    indices = [
        LoadedIndex(
            name=name,
            generation=1,
            mappings=mappings,
            settings={},
            sources={
                f"d{i:02d}": (
                    {**source, "id": f"d{i:02d}"}
                    if ids == "own" or (ids == "some" and i % 3)
                    else source
                )
                for i, source in enumerate(sources)
            },
            vectors={},
        )
        for name, mappings, sources in (
            ("i1", _SORT_MAPPINGS, first),
            ("i2", _SORT_MAPPINGS_2, second),
        )
    ]
    hits = [
        (index, doc_id, scores[i % len(scores)])
        for index in indices
        for i, doc_id in enumerate(index.sources)
    ]
    try:
        expected = _comparator_sort(hits, fields, size)
    except StoreRequestRejectedError:
        with pytest.raises(StoreRequestRejectedError):
            sort_hits(hits, fields, size)
        return
    assert sort_hits(hits, fields, size) == expected


def test_a_nan_score_keeps_the_comparator_order() -> None:
    # NaN has no order: the comparator's (which a key cannot reproduce) is
    # the one kept, on the relevance order too.
    index = LoadedIndex(
        name="things",
        generation=1,
        mappings={"properties": {"id": {"type": "keyword"}}},
        settings={},
        sources={f"d{i}": {"id": f"d{i}"} for i in range(8)},
        vectors={},
    )
    scores = [1.0, math.nan, 2.0, math.nan, 0.5, 2.0, math.nan, 1.0]
    hits = [(index, f"d{i}", score) for i, score in enumerate(scores)]
    for fields in (query_module.RELEVANCE_SORT, [("_score", True)]):
        for size in (3, 8):
            assert sort_hits(hits, fields, size) == _comparator_sort(hits, fields, size)


def test_a_relevance_sort_of_5000_hits_compares_in_c(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The order every relevance search sends ([_score desc, id asc]): no
    # Python comparison per pair of hits.
    rng = np.random.default_rng(3)
    index = LoadedIndex(
        name="things",
        generation=1,
        mappings={"properties": {"id": {"type": "keyword"}}},
        settings={},
        sources={f"d{i:04d}": {"id": f"d{i:04d}"} for i in range(5000)},
        vectors={},
    )
    hits = [(index, doc_id, float(rng.integers(0, 50))) for doc_id in index.sources]
    fields = parse_sort([{"_score": {"order": "desc"}}, {"id": {"order": "asc"}}])
    expected = _comparator_sort(hits, fields, 100)
    calls = 0
    compare = query_module._compare_values

    def counting(*args: Any) -> int:
        nonlocal calls
        calls += 1
        return compare(*args)

    monkeypatch.setattr(query_module, "_compare_values", counting)
    resolved = 0
    resolve = query_module.resolve_path

    def counting_resolve(*args: Any) -> list[Any]:
        nonlocal resolved
        resolved += 1
        return resolve(*args)

    monkeypatch.setattr(query_module, "resolve_path", counting_resolve)
    assert sort_hits(hits, fields, 100) == expected
    # Nor a read of each hit's id field: the hit holds it.
    assert calls == 0 and resolved == 0


def test_sort_orders_by_each_field_in_turn_missing_last(engine) -> None:
    engine.bulk_index(INDEX, [{"id": "d", "name": "Dock", "type": "ORG"}])

    def sorted_ids(*sort: dict, query: dict | None = None) -> list[str]:
        body = {"sort": list(sort), "track_scores": True}
        return _ids(engine, query or {"match_all": {}}, body=body)

    desc = {"rank": {"order": "desc"}}
    assert sorted_ids(desc) == ["a", "b", "c", "d"]
    assert sorted_ids({"rank": {"order": "asc"}}) == ["c", "b", "a", "d"]
    assert sorted_ids({"type": {"order": "asc"}}, desc) == ["c", "a", "b", "d"]
    # A sort applies to an id lookup too, and keeps the scores.
    lookup = {"bool": {"filter": [{"terms": {"id": ["a", "c"]}}]}}
    assert sorted_ids({"rank": {"order": "asc"}}, query=lookup) == ["c", "a"]
    response = _search(engine, {"match_all": {}}, body={"sort": [desc]})
    assert {hit["_score"] for hit in response["hits"]["hits"]} == {1.0}


def test_a_sort_on_the_score_ranks_as_the_relevance_order(engine) -> None:
    # The retriever sends a scored search's order as OpenSearch takes it:
    # by score, equal scores by id; the engine's own ranking is that order.
    engine.bulk_index(INDEX, [{"id": f"x{i}", "rank": i % 3} for i in range(9)])
    query = {"terms": {"rank": [0, 1]}}
    sort = [{"_score": {"order": "desc"}}, {"id": {"order": "asc"}}]
    response = _search(engine, query, size=4, body={"sort": sort})
    hits = response["hits"]["hits"]
    assert [hit["_id"] for hit in hits] == _ids(engine, query, size=4)
    assert [hit["sort"] for hit in hits] == [
        [hit["_score"], hit["_id"]] for hit in hits
    ]
    ascending = [{"_score": {"order": "asc"}}, {"id": {"order": "desc"}}]
    assert _ids(engine, query, size=2, body={"sort": ascending})[0] != hits[0]["_id"]


def test_a_sorted_search_parses_its_sort_once(engine, monkeypatch) -> None:
    # Parsed per comparison it took most of a sorted page walk's time.
    from unified_kg_rag.adapters.local.search_engine import query as query_module

    engine.bulk_index(INDEX, [{"id": f"x{i}", "rank": i % 3} for i in range(50)])
    single = query_module._single_field
    parsed: list[str] = []

    def counted(clause, entry):  # noqa: ANN001, ANN202
        if clause == "sort":
            parsed.append(clause)
        return single(clause, entry)

    monkeypatch.setattr(query_module, "_single_field", counted)
    sort = [{"rank": {"order": "desc"}}, {"id": {"order": "asc"}}]
    hits = _search(engine, {"match_all": {}}, size=20, body={"sort": sort})

    assert len(hits["hits"]["hits"]) == 20
    assert len(parsed) == len(sort)


def test_search_after_pages_through_the_sorted_hits(engine) -> None:
    engine.bulk_index(
        INDEX,
        [{"id": f"x{i}", "name": f"X{i}", "rank": i % 2} for i in range(5)]
        + [{"id": "y", "name": "Y"}],
    )
    sort = [{"rank": {"order": "desc"}}, {"id": {"order": "asc"}}]
    whole = _search(engine, {"match_all": {}}, size=20, body={"sort": sort})
    expected = [hit["_id"] for hit in whole["hits"]["hits"]]
    # A document without the field comes last.
    assert expected[0] == "a" and expected[-1] == "y" and len(expected) == 9
    # Each hit carries the values it sorts by: the cursor of the next page.
    assert whole["hits"]["hits"][0]["sort"] == [3.0, "a"]
    assert whole["hits"]["hits"][-1]["sort"] == [None, "y"]
    pages: list[str] = []
    after = None
    while True:
        body: dict[str, Any] = {"sort": sort}
        if after is not None:
            body["search_after"] = after
        hits = _search(engine, {"match_all": {}}, size=4, body=body)["hits"]["hits"]
        pages += [hit["_id"] for hit in hits]
        if len(hits) < 4:
            break
        after = hits[-1]["sort"]
    assert pages == expected


def test_search_after_needs_a_sort(engine) -> None:
    with pytest.raises(StoreRequestRejectedError, match="search_after"):
        _search(engine, {"match_all": {}}, body={"search_after": [1]})
    with pytest.raises(StoreRequestRejectedError, match="search_after"):
        _search(
            engine,
            {"match_all": {}},
            body={"sort": [{"rank": {"order": "desc"}}], "search_after": [1, 2]},
        )


def test_unsupported_space_type_is_rejected_at_create(engine) -> None:
    body = {"mappings": {"properties": {"v": _knn("l1")}}}
    with pytest.raises(StoreRequestRejectedError):
        engine.create_index("other", body)


# --------------------------------------------------------------------------- #
# Writes and administration
# --------------------------------------------------------------------------- #


def test_bulk_index_reports_rejected_documents_in_the_opensearch_shape(engine) -> None:
    response = engine.bulk_index(
        INDEX,
        [
            {"id": "d", "name": "Dock", "vec": [1.0, 0.0, 0.0]},
            {"id": "e", "rank": "high"},
            {"id": "f", "name": "Fine", "vec": [0.5, 0.5]},
        ],
    )
    assert response["errors"] is True
    assert [next(iter(item.values()))["_id"] for item in response["items"]] == [
        "d",
        "e",
    ]
    assert all(item["index"]["status"] == 400 for item in response["items"])
    assert set(_hits(engine, {"match_all": {}})) == {"a", "b", "c", "f"}


def test_bulk_index_replaces_the_whole_document(engine) -> None:
    engine.bulk_index(INDEX, [{"id": "a", "name": "Vendor two"}])
    (hit,) = _search(engine, {"ids": {"values": ["a"]}})["hits"]["hits"]
    assert hit["_source"] == {"id": "a", "name": "Vendor two"}
    assert "a" not in _hits(engine, {"knn": {"vec": {"vector": [1.0, 0.0], "k": 3}}})


def test_bulk_update_merges_fields_and_keeps_vectors(engine) -> None:
    response = engine.bulk_update(
        INDEX,
        [
            {"id": "a", "text_unit_ids": ["t9"], "attributes": {"region": {"zone": 1}}},
            {"id": "missing", "text_unit_ids": ["t9"]},
        ],
    )
    assert response == {"errors": False, "items": []}
    (hit,) = _search(engine, {"ids": {"values": ["a"]}})["hits"]["hits"]
    source = hit["_source"]
    assert source["text_unit_ids"] == ["t9"]
    assert source["description"] == "Vendor supplies widgets"
    assert source["attributes"] == {"region": {"code": "EU", "zone": 1}}
    assert source["vec"] == [1.0, 0.0]
    assert _ids(engine, {"ids": {"values": ["missing"]}}) == []


def test_list_vectors_skip_the_json_round_trip(engine, monkeypatch) -> None:
    # A 1024-float list through json.dumps/json.loads cost most of the
    # indexing time; the other values are still made JSON types.
    dumped: list[Any] = []
    dumps = engine_module._dumps

    def spy(value: Any) -> str:
        dumped.append(value)
        return dumps(value)

    monkeypatch.setattr(engine_module, "_dumps", spy)
    document = {
        "id": "n",
        "name": "Numpy",
        "rank": np.int64(4),
        "vec": [np.float32(0.6), np.float32(0.8)],
        "vec_l2": np.array([2.0, 0.0], dtype=np.float32),
    }
    assert engine.bulk_index(INDEX, [document]) == {"errors": False, "items": []}
    assert engine.bulk_update(INDEX, [{"id": "n", "vec": [0.0, 1.0]}]) == {
        "errors": False,
        "items": [],
    }
    assert not any(isinstance(v, dict) and "vec" in v for v in dumped)
    (hit,) = _search(engine, {"ids": {"values": ["n"]}})["hits"]["hits"]
    assert hit["_source"]["rank"] == 4
    assert hit["_source"]["vec"] == [0.0, 1.0]
    assert hit["_source"]["vec_l2"] == [2.0, 0.0]
    assert _hits(engine, {"knn": {"vec_l2": {"vector": [2.0, 0.0], "k": 1}}}) == {
        "n": pytest.approx(1.0)
    }


def test_bulk_delete_treats_missing_ids_as_deleted(engine) -> None:
    assert engine.bulk_delete(INDEX, ["a", "zz"]) == {"errors": False, "items": []}
    assert set(_hits(engine, {"match_all": {}})) == {"b", "c"}
    assert "a" not in _hits(engine, {"knn": {"vec": {"vector": [1.0, 0.0], "k": 3}}})


def test_create_index_exist_ok_and_alias_names(engine) -> None:
    engine.create_index(INDEX, {"mappings": {}})  # kept
    assert engine.get_index_mappings(INDEX)["properties"]["id"] == {"type": "keyword"}
    with pytest.raises(AWSServiceError, match="already exists"):
        engine.create_index(INDEX, {"mappings": {}}, exist_ok=False)
    with pytest.raises(StoreRequestRejectedError):
        engine.create_index(ALIAS, {"mappings": {}})


def test_alias_administration(engine) -> None:
    engine.create_index("things-2", MAPPING)
    engine.update_alias(ALIAS, "things-2", remove_pattern="things-*")
    assert engine.get_indices_by_alias(ALIAS) == ["things-2"]
    assert engine.get_index_name_by_alias(ALIAS) == "things-2"
    assert engine.get_aliases_by_index("things-*") == {
        "things-1": [],
        "things-2": [ALIAS],
    }
    assert engine.get_index_name_by_alias("nope") is None
    assert engine.get_aliases_by_index("nope-*") == {}
    with pytest.raises(NotFoundError):
        engine.update_alias(ALIAS, "missing-index")
    with pytest.raises(StoreRequestRejectedError):
        engine.update_alias(INDEX, "things-2")
    engine.delete_alias(["things-2"], [ALIAS])
    assert engine.get_indices_by_alias(ALIAS) == []
    with pytest.raises(NotFoundError):
        engine.delete_alias("things-2", ALIAS)


def test_delete_indices_cascades_and_ignores_missing(engine) -> None:
    engine.delete_indices(["things-*", "missing"])
    assert engine.get_aliases_by_index("*") == {}
    assert engine.get_indices_by_alias(ALIAS) == []
    with pytest.raises(NotFoundError):
        engine.search(index=INDEX, body={})
    # A new index of the same name starts empty (no stale cached copy).
    engine.create_index(INDEX, MAPPING)
    assert engine.search(index=INDEX, body={})["hits"]["hits"] == []


def test_meta_round_trip(engine) -> None:
    engine.put_index_meta(INDEX, {"embedding_dimension": 2, "x": True})
    mappings = engine.get_index_mappings(INDEX)
    assert mappings["_meta"] == {"embedding_dimension": 2, "x": True}
    assert "vec" in mappings["properties"]
    assert asyncio.run(engine.aget_mappings(ALIAS)) == {INDEX: mappings}
    assert engine.get_index_mappings(ALIAS) == {}  # as OpenSearchClient's lookup


def test_mapping_update_adds_fields_and_refuses_a_retype(engine) -> None:
    # As OpenSearch's PUT _mapping: additive, root parameters replaced.
    engine.put_index_mapping(
        INDEX, {"date_detection": False, "properties": {"day": {"type": "keyword"}}}
    )
    mappings = engine.get_index_mappings(INDEX)
    assert mappings["date_detection"] is False
    assert mappings["properties"]["day"] == {"type": "keyword"}
    assert "vec" in mappings["properties"]
    engine.put_index_mapping(INDEX, {"properties": {"day": {"type": "keyword"}}})
    with pytest.raises(StoreRequestRejectedError, match="cannot be changed"):
        engine.put_index_mapping(INDEX, {"properties": {"day": {"type": "date"}}})


def test_async_surface(engine) -> None:
    async def run() -> tuple:
        return (
            await engine.aindex_exists(ALIAS),
            await engine.aindex_exists(INDEX),
            await engine.aindex_exists("missing"),
            await engine.asearch(
                index=ALIAS, body={"query": {"ids": {"values": ["a"]}}}
            ),
        )

    alias, index, missing, response = asyncio.run(run())
    assert (alias, index, missing) == (True, True, False)
    assert response["hits"]["hits"][0]["_id"] == "a"
    asyncio.run(engine.aclose())


# --------------------------------------------------------------------------- #
# Cache, persistence and errors
# --------------------------------------------------------------------------- #


def test_generation_reload_across_two_engines(engine, tmp_path: Path) -> None:
    reader = SQLiteSearchEngine(tmp_path / "vector.sqlite3")
    try:
        assert set(_hits(reader, {"match_all": {}})) == {"a", "b", "c"}
        loaded = engine_module._INDEX_CACHE[(reader._cache_path, INDEX)]
        engine.bulk_index(INDEX, [{"id": "d", "name": "Dock"}])
        assert set(_hits(reader, {"match_all": {}})) == {"a", "b", "c", "d"}
        reloaded = engine_module._INDEX_CACHE[(reader._cache_path, INDEX)]
        assert reloaded.generation > loaded.generation
        # Unchanged: the cached copy is reused.
        _hits(reader, {"match_all": {}})
        assert engine_module._INDEX_CACHE[(reader._cache_path, INDEX)] is reloaded
    finally:
        reader.close()


def _vector_store(path: Path, vectors: dict[str, list[float]], dimension: int) -> None:
    engine = SQLiteSearchEngine(path)
    engine.create_index(
        "v-1",
        {
            "mappings": {
                "properties": {
                    "id": {"type": "keyword"},
                    "vec": {
                        "type": "knn_vector",
                        "dimension": dimension,
                        "method": {"name": "hnsw", "space_type": "cosinesimil"},
                    },
                }
            }
        },
    )
    engine.bulk_index(
        "v-1", [{"id": doc_id, "vec": vec} for doc_id, vec in vectors.items()]
    )
    engine.close()


@settings(max_examples=40, deadline=None)
@given(
    dimension=st.integers(min_value=1, max_value=12),
    ids=st.sets(st.text("abcdefgh0123", min_size=1, max_size=6), max_size=25),
    seed=st.integers(min_value=0, max_value=2**32 - 1),
)
def test_a_loaded_vector_field_holds_every_stored_vector_in_id_order(
    dimension: int, ids: set[str], seed: int
) -> None:
    # The loader fills one matrix row by row: it must hold what the stacked
    # rows of every stored blob held, in id order, with their norms.
    import tempfile

    rng = np.random.default_rng(seed)
    vectors = {
        doc_id: rng.standard_normal(dimension).astype(np.float32).tolist()
        for doc_id in ids
    }
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "vector.sqlite3"
        _vector_store(path, vectors, dimension)
        engine = SQLiteSearchEngine(path, create=False)
        try:
            field = engine._load("v-1").vectors["vec"]
        finally:
            engine.close()
            engine_module._INDEX_CACHE.clear()
    expected_ids = sorted(ids)
    expected = (
        np.vstack([np.asarray(vectors[i], dtype=np.float32) for i in expected_ids])
        if ids
        else np.zeros((0, dimension), dtype=np.float32)
    )
    assert field.ids == expected_ids
    assert field.rows == {doc_id: i for i, doc_id in enumerate(expected_ids)}
    assert field.matrix.dtype == np.float32
    assert field.matrix.shape == (len(ids), dimension)
    np.testing.assert_array_equal(field.matrix, expected)
    assert field.norms.dtype == np.float32
    np.testing.assert_allclose(
        field.norms, np.linalg.norm(expected, axis=1), rtol=1e-6, atol=0
    )


def test_loading_vectors_allocates_about_one_copy_of_them(tmp_path: Path) -> None:
    # Fetching every blob and stacking them held two copies of the vectors
    # and np.linalg.norm a third (peak about 3x the matrix); the loader now
    # holds the matrix and one row's blob.
    import tracemalloc

    count, dimension = 2_000, 1_024
    rng = np.random.default_rng(0)
    path = tmp_path / "vector.sqlite3"
    _vector_store(
        path,
        {
            f"d{i:05d}": rng.standard_normal(dimension).astype(np.float32).tolist()
            for i in range(count)
        },
        dimension,
    )
    engine = SQLiteSearchEngine(path, create=False)
    gc.collect()
    tracemalloc.start()
    try:
        field = engine._load("v-1").vectors["vec"]
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
        engine.close()
        engine_module._INDEX_CACHE.clear()
    assert field.matrix.nbytes == count * dimension * 4
    assert peak < 1.2 * field.matrix.nbytes


class _CommitBefore:
    """A connection that lets ``write`` commit just before the first statement
    starting with ``prefix``: between two reads of one operation."""

    def __init__(self, real: sqlite3.Connection, prefix: str, write: Any) -> None:
        self.real, self.prefix, self.write, self.fired = real, prefix, write, False

    def execute(self, sql: str, *args: Any) -> Any:
        if sql.startswith(self.prefix) and not self.fired:
            self.fired = True
            self.write()
        return self.real.execute(sql, *args)

    def __getattr__(self, name: str) -> Any:
        return getattr(self.real, name)


def test_index_load_reads_one_snapshot(engine, tmp_path: Path) -> None:
    reader = SQLiteSearchEngine(tmp_path / "vector.sqlite3")
    try:
        engine_module._INDEX_CACHE.clear()
        reader._connection = _CommitBefore(  # type: ignore[assignment]
            reader.connection,
            "SELECT id, vec FROM vectors",
            lambda: engine.bulk_index(INDEX, [{"id": "d", "vec": [1.0, 0.0]}]),
        )
        knn = {"knn": {"vec": {"vector": [1.0, 0.0], "k": 5}}}
        # The load predates the write: its vectors are the documents' (a
        # load spanning the commit had a vector without a document: KeyError).
        assert set(_hits(reader, knn)) == {"a", "b", "c"}
        assert reader._connection.fired
        assert set(_hits(reader, knn)) == {"a", "b", "c", "d"}
    finally:
        reader.close()


@pytest.mark.parametrize(
    "prefix",
    [
        "SELECT settings FROM indices",  # the result window check
        "SELECT name, generation FROM indices",  # the index load
        "SELECT id, source FROM docs",  # an id lookup
    ],
)
def test_search_reads_one_snapshot(engine, tmp_path: Path, prefix: str) -> None:
    def blue_green() -> None:
        # Another engine re-indexes into a new index and deletes the old one.
        engine.create_index("things-2", MAPPING)
        engine.bulk_index("things-2", [{"id": "z", "vec": [1.0, 0.0]}])
        engine.update_alias(ALIAS, "things-2", remove_pattern="things-*")
        engine.delete_indices([INDEX])

    reader = SQLiteSearchEngine(tmp_path / "vector.sqlite3")
    try:
        engine_module._INDEX_CACHE.clear()
        reader._connection = _CommitBefore(  # type: ignore[assignment]
            reader.connection, prefix, blue_green
        )
        query = (
            {"ids": {"values": ["a", "z"]}}
            if prefix.startswith("SELECT id, source")
            else {"match_all": {}}
        )
        # The search resolved the alias before the swap: it reads the old
        # index whole (it read a deleted index's rows as None: TypeError).
        hits = _hits(reader, query)
        assert reader._connection.fired
        assert set(hits) == ({"a"} if "ids" in query else {"a", "b", "c"})
        assert set(_hits(reader, query)) == {"z"}
    finally:
        reader.close()


def test_vectors_without_documents_raise_a_store_error(engine, tmp_path: Path) -> None:
    raw = sqlite3.connect(tmp_path / "vector.sqlite3", isolation_level=None)
    try:
        raw.execute("DELETE FROM docs WHERE id = 'a'")
        raw.execute("UPDATE indices SET generation = generation + 1000")
    finally:
        raw.close()
    with pytest.raises(StoreConfigurationError, match="without a document"):
        _hits(engine, {"knn": {"vec": {"vector": [1.0, 0.0], "k": 5}}})


def test_indices_deleted_by_another_process_leave_the_cache(
    engine, tmp_path: Path
) -> None:
    engine.create_index("other-1", MAPPING)
    engine.bulk_index("other-1", DOCS[:1])
    _hits(engine, {"match_all": {}})
    engine.search(index="other-1", body={})
    assert (engine._cache_path, "other-1") in engine_module._INDEX_CACHE
    # Another process deletes it: this one's cache is not told.
    raw = sqlite3.connect(tmp_path / "vector.sqlite3", isolation_level=None)
    try:
        raw.execute("DELETE FROM indices WHERE name = 'other-1'")
    finally:
        raw.close()
    _hits(engine, {"match_all": {}})
    assert (engine._cache_path, "other-1") not in engine_module._INDEX_CACHE
    assert (engine._cache_path, INDEX) in engine_module._INDEX_CACHE


def test_data_persists_after_reopen(engine, tmp_path: Path) -> None:
    engine.close()
    engine_module._INDEX_CACHE.clear()
    reopened = SQLiteSearchEngine(tmp_path / "vector.sqlite3")
    try:
        assert set(_hits(reopened, {"match_all": {}})) == {"a", "b", "c"}
        knn = _hits(reopened, {"knn": {"vec": {"vector": [1.0, 0.0], "k": 3}}})
        assert set(knn) == {"a", "b", "c"}
        assert reopened.get_index_name_by_alias(ALIAS) == INDEX
    finally:
        reopened.close()


def test_missing_index_is_opensearch_index_not_found(engine) -> None:
    for call in (
        lambda: engine.search(index="missing", body={}),
        lambda: engine.get_index_mappings("missing"),
        lambda: engine.put_index_meta("missing", {}),
        lambda: engine.bulk_index("missing", [{"id": "x"}]),
        lambda: asyncio.run(engine.aget_mappings("missing")),
        lambda: asyncio.run(engine.asearch(index="missing", body={})),
    ):
        with pytest.raises(NotFoundError) as excinfo:
            call()
        assert is_index_not_found(excinfo.value)
    # A pattern matching nothing is no error.
    assert engine.search(index="missing-*", body={})["hits"]["hits"] == []


def test_locked_database_raises_store_timeout(engine, tmp_path: Path) -> None:
    other = sqlite3.connect(tmp_path / "vector.sqlite3", isolation_level=None)
    other.execute("BEGIN IMMEDIATE")
    try:
        engine.timeout_seconds = 0.05
        engine.close()  # reopened with the shorter busy timeout
        with pytest.raises(StoreTimeoutError, match="locked"):
            engine.bulk_index(INDEX, [{"id": "x"}])
    finally:
        other.execute("ROLLBACK")
        other.close()


def test_corrupt_database_raises_store_configuration_error(tmp_path: Path) -> None:
    path = tmp_path / "corrupt.sqlite3"
    path.write_bytes(b"this is not a database" * 100)
    engine = SQLiteSearchEngine(path)
    # Named by SQLite's result code, never by its message.
    with pytest.raises(
        StoreConfigurationError, match=": DatabaseError SQLITE_NOTADB\\."
    ) as raised:
        engine.get_indices_by_alias(ALIAS)
    assert "not a database" not in str(raised.value)


def test_unwritable_location_raises_store_configuration_error(tmp_path: Path) -> None:
    blocker = tmp_path / "file"
    blocker.write_text("x")
    engine = SQLiteSearchEngine(blocker / "vector.sqlite3")
    with pytest.raises(StoreConfigurationError):
        engine.create_index(INDEX, MAPPING)


def test_large_index_logs_a_warning(engine, monkeypatch, caplog) -> None:
    monkeypatch.setattr(engine_module, "LARGE_INDEX_DOCS", 2)
    engine_module._INDEX_CACHE.clear()
    with caplog.at_level(logging.WARNING):
        _hits(engine, {"match_all": {}})
    assert "loaded 3 documents" in caplog.text


def test_in_memory_engine(tmp_path: Path) -> None:
    engine = SQLiteSearchEngine(":memory:")
    engine.create_index(INDEX, MAPPING)
    engine.bulk_index(INDEX, DOCS[:1])
    assert engine.search(index=INDEX, body={})["hits"]["hits"][0]["_id"] == "a"
    engine.close()
    assert not any(key[0] == engine._cache_path for key in engine_module._INDEX_CACHE)


@pytest.mark.slow
def test_in_memory_engines_never_share_cached_indices() -> None:
    # A collected engine's id() is reused by the next one: keyed by it, the
    # new engine was served the old one's cached index.
    for _ in range(20):
        old = SQLiteSearchEngine(":memory:")
        old.create_index(INDEX, MAPPING)
        old.bulk_index(INDEX, [{"id": "old", "name": "Vendor"}])
        assert [h["_id"] for h in old.search(index=INDEX, body={})["hits"]["hits"]] == [
            "old"
        ]
        old_key = old._cache_path
        del old  # not closed: collecting it frees its cached index
        gc.collect()
        assert not any(key[0] == old_key for key in engine_module._INDEX_CACHE)
        new = SQLiteSearchEngine(":memory:")
        new.create_index(INDEX, MAPPING)
        new.bulk_index(INDEX, [{"id": "new", "name": "Vendor"}])
        try:
            hits = new.search(index=INDEX, body={})["hits"]["hits"]
            assert [h["_id"] for h in hits] == ["new"]
        finally:
            new.close()


# --------------------------------------------------------------------------- #
# Through OpenSearchIndexer and OpenSearchRetriever
# --------------------------------------------------------------------------- #

_EMBEDDINGS = HashingEmbeddingFactory()


def _artifacts() -> dict[str, list[Any]]:
    return {
        "text_units": [
            TextUnit(
                id="t1",
                text="Vendor supplies widgets to Buyer under a purchase order.",
                attributes={
                    "filters": {"category": "contract"},
                    "category": "contract",
                },
            ),
            TextUnit(id="t2", text="공급업체는 매주 창고에서 위젯을 출하한다."),
        ],
        "entities": [
            Entity(
                id="e-vendor",
                name="Vendor",
                type="ORG",
                description="Vendor supplies widgets",
                text_unit_ids=["t1"],
                rank=3,
                attributes={"filters": {"category": "contract"}},
            ),
            Entity(
                id="e-buyer",
                name="Buyer",
                type="ORG",
                description="Buyer orders widgets",
                text_unit_ids=["t1"],
                rank=1,
            ),
        ],
        "relationships": [
            Relationship(
                id="r1",
                source_id="e-vendor",
                target_id="e-buyer",
                source_name="Vendor",
                target_name="Buyer",
                description="Vendor supplies widgets to Buyer",
                weight=1.0,
                text_unit_ids=["t1"],
            )
        ],
        "claims": [
            Claim(
                id="cl1",
                subject_id="e-vendor",
                subject_name="Vendor",
                object_name="Buyer",
                type="OBLIGATION",
                description="Vendor must deliver widgets",
                source_text="Vendor supplies widgets",
                text_unit_ids=["t1"],
            )
        ],
        "community_reports": [
            CommunityReport(
                id="cr1",
                community_id="c1",
                name="Widget supply",
                summary="Vendor supplies widgets to Buyer.",
                full_content="Widget supply\n\nVendor supplies widgets to Buyer.",
                rank=2.0,
                text_unit_ids=["t1"],
                attributes={"filters": {"category": "contract"}},
            )
        ],
    }


def _index_everything(indexer: OpenSearchIndexer) -> None:
    artifacts = _artifacts()
    indexer.initialize()
    for stats in (
        indexer.index_text_units(artifacts["text_units"]),
        indexer.index_entities(artifacts["entities"]),
        indexer.index_relationships(artifacts["relationships"]),
        indexer.index_claims(artifacts["claims"]),
        indexer.index_community_reports(artifacts["community_reports"]),
    ):
        assert stats.failed_items == 0, stats.errors
    # The summary tree (the tree strategy's index), every request shape too.
    node = SummaryNode(
        id="sn1",
        level=1,
        text="Vendor supplies widgets that the Depot stores.",
        child_ids=["t1", "t2"],
        text_unit_ids=["t1", "t2"],
        n_leaves=2,
        n_tokens=9,
        language="English",
        input_key="k1",
        attributes={"filters": {"category": "contract"}},
    )
    (vector,) = indexer.embed_summary_texts([node.text], None) or [None]
    assert vector is not None
    stats = indexer.write_summary_tree([node], {node.id: vector}, None, {})
    assert stats.failed_items == 0, stats.errors


@pytest.fixture(scope="module")
def stack(tmp_path_factory: pytest.TempPathFactory):
    path = tmp_path_factory.mktemp("shapes") / "vector.sqlite3"
    config = Config()
    indexer = OpenSearchIndexer(
        config,
        embedding_factory=_EMBEDDINGS,
        opensearch_client=SQLiteSearchEngine(path),
    )
    _index_everything(indexer)
    engine = SQLiteSearchEngine(path)
    retriever = OpenSearchRetriever(config, engine, embedding_factory=_EMBEDDINGS)
    yield config, engine, retriever
    retriever.close()
    indexer.close()


_QUERIES = {
    "empty": SearchQuery(query=""),
    "star": SearchQuery(query="*"),
    "text": SearchQuery(query="Which widgets does Vendor supply?"),
    "dense": SearchQuery(query="창고 위젯"),
    "optional": SearchQuery(query="vendor", optional_keywords=["depot", "buyer"]),
    "long": SearchQuery(query=" ".join(f"word{i}" for i in range(400))),
}
_FILTERS: dict[str, dict[str, Any] | None] = {
    "none": None,
    "fetch_by_id": {"id": ["t1", "e-vendor", "r1", "cl1", "cr1", "missing"]},
    "term": {"type": "ORG"},
    "terms": {"text_unit_ids": ["t1"]},
    "range": {"rank": {"gte": 2}},
    "attr": {"attr_category": "contract"},
    "attributes": {"attributes.category": "contract"},
    "keyword_subfield": {"name.keyword": "Vendor"},
    "two": {"type": ["ORG", "OBLIGATION"], "id": ["e-vendor", "cl1", "t1"]},
}


@pytest.mark.parametrize("filters", list(_FILTERS), ids=list(_FILTERS))
@pytest.mark.parametrize("query", list(_QUERIES), ids=list(_QUERIES))
@pytest.mark.parametrize("search_type", list(SearchType), ids=lambda t: t.value)
def test_every_retriever_request_shape_runs_on_the_engine(
    stack, search_type: SearchType, query: str, filters: str
) -> None:
    config, engine, retriever = stack
    search_query = _QUERIES[query].model_copy(
        update={"search_type": search_type, "filters": _FILTERS[filters]}
    )
    vector = (
        _EMBEDDINGS.get_model("m").embed_query(search_query.query)
        if search_query.query and search_type != SearchType.LEXICAL
        else None
    )
    window = retriever._configured_limits.max_result_window
    for prefix, fields in retriever._field_mappings.items():
        index_filters = retriever._filters_for_index(prefix, search_query.filters)
        index_query = search_query.model_copy(update={"filters": index_filters})
        bodies = retriever._build_search_bodies(
            index_query,
            search_type,
            fields["lexical"],
            fields["vector"],
            vector,
            size=retriever._hit_count(
                index_query, window, retriever._get_name(prefix, None)
            ),
            window=window,
        )
        alias = retriever._get_name(prefix, None)
        for body in bodies:
            hits = engine.search(index=alias, body=body)["hits"]["hits"]
            assert len(hits) <= body["size"]
            for hit in hits:
                assert hit["_index"].startswith(alias)
                assert not any(k.endswith("_embedding") for k in hit["_source"])
            wanted = (index_filters or {}).get("id")
            if wanted:
                assert {hit["_id"] for hit in hits} <= set(wanted)


def test_retriever_parses_engine_hits(stack) -> None:
    config, _engine, retriever = stack
    for search_type in SearchType:
        results = asyncio.run(
            retriever.aretrieve(
                SearchQuery(query="Vendor supplies widgets", search_type=search_type)
            )
        )
        assert {"t1", "e-vendor"} <= {r.source for r in results}, search_type
        assert all(
            not any(k.endswith("_embedding") for k in r.metadata) for r in results
        )


def test_a_locked_engine_fails_the_query_with_its_own_message(tmp_path: Path) -> None:
    # The retriever replaced the engine's lock message with "OpenSearch did
    # not answer a request on ... within 3.0 s in 3 attempt(s)": one attempt
    # was made, there is no OpenSearch, and the database and lock went unsaid.
    path = tmp_path / "vector.sqlite3"
    config = Config()
    indexer = OpenSearchIndexer(
        config,
        embedding_factory=_EMBEDDINGS,
        opensearch_client=SQLiteSearchEngine(path),
    )
    _index_everything(indexer)
    indexer.close()
    engine_module._INDEX_CACHE.clear()
    engine = SQLiteSearchEngine(path, timeout_seconds=0.05)
    retriever = OpenSearchRetriever(config, engine, embedding_factory=_EMBEDDINGS)
    holder = sqlite3.connect(path, isolation_level=None)
    holder.execute("PRAGMA locking_mode=EXCLUSIVE")
    holder.execute("BEGIN EXCLUSIVE")
    try:
        with pytest.raises(StoreTimeoutError) as raised:
            asyncio.run(
                retriever.aretrieve(
                    SearchQuery(query="Vendor", search_type=SearchType.LEXICAL)
                )
            )
    finally:
        holder.execute("ROLLBACK")
        holder.close()
        retriever.close()
    message = str(raised.value)
    assert message.startswith("Embedded search engine: could not")
    assert str(path) in message and "stayed locked" in message
    assert "search.store_timeout_seconds" in message
    assert "(searching " in message
    assert "OpenSearch" not in message
    assert "attempt" not in message


def test_a_search_the_engine_rejects_names_the_engine(stack, monkeypatch) -> None:
    config, engine, retriever = stack

    async def reject(**_: Any) -> dict:
        raise StoreRequestRejectedError("rejected", reason="[nested] is not supported")

    monkeypatch.setattr(engine, "asearch", reject)
    with pytest.raises(ConfigurationError) as raised:
        asyncio.run(
            retriever.aretrieve(
                SearchQuery(query="Vendor", search_type=SearchType.LEXICAL)
            )
        )
    message = str(raised.value)
    assert message.startswith("embedded SQLite search engine rejected the search on")
    assert "[nested] is not supported" in message
    # The cluster setting advice is OpenSearch's.
    assert "OpenSearch" not in message
    assert "max_clause_count" not in message


# Messages of the retriever and indexer shared by both engines name the
# engine through engine_name; a literal "OpenSearch" is for what only
# OpenSearch does (its own retries and settings, a denial, a cluster version).
_OPENSEARCH_ONLY_MESSAGES = {
    "unified_kg_rag/adapters/retrievers/opensearch_retriever.py": (
        "OpenSearch did not answer a request on ",
        "OpenSearch denied the search on ",
        " and the OpenSearch settings the search uses, such as ",
    ),
    "unified_kg_rag/adapters/storage/opensearch_indexer.py": (
        "need OpenSearch 2.17 or later",
        "The OpenSearch index '",  # indexing.opensearch.vector_mode's refusal
        "every Amazon OpenSearch Service domain includes",
        "The OpenSearch index '%s' maps the document filter field(s) %s",
    ),
}


def test_shared_messages_name_no_engine_literally() -> None:
    import ast

    root = Path(__file__).resolve().parents[2]
    for module, allowed in _OPENSEARCH_ONLY_MESSAGES.items():
        tree = ast.parse((root / module).read_text(encoding="utf-8"))
        docstrings = {
            id(node.body[0].value)
            for node in ast.walk(tree)
            if isinstance(
                node,
                ast.Module | ast.ClassDef | ast.FunctionDef | ast.AsyncFunctionDef,
            )
            and node.body
            and isinstance(node.body[0], ast.Expr)
        }
        literal = [
            node.value
            for node in ast.walk(tree)
            if isinstance(node, ast.Constant)
            and isinstance(node.value, str)
            and id(node) not in docstrings
            and "OpenSearch" in node.value
        ]
        unexpected = [s for s in literal if not any(a in s for a in allowed)]
        assert not unexpected, (module, unexpected)
        unused = [a for a in allowed if not any(a in s for s in literal)]
        assert not unused, (module, unused)


def test_alias_swap_reaps_stale_indices(tmp_path: Path) -> None:
    config = Config()
    engine = SQLiteSearchEngine(tmp_path / "vector.sqlite3")
    indexer = OpenSearchIndexer(
        config, embedding_factory=_EMBEDDINGS, opensearch_client=engine
    )
    alias = indexer._get_name(config.indexing.opensearch.entities_index_prefix, None)
    # A sibling namespace whose index names also match ``<alias>-*``.
    sibling = f"{alias}-2-20250101000000"
    engine.create_index(sibling, {"mappings": {}})
    entities = _artifacts()["entities"]
    live = []
    for _ in range(3):
        assert indexer.index_entities(entities).failed_items == 0
        live.append(engine.get_index_name_by_alias(alias))
    assert len(set(live)) == 3
    indices = engine.get_aliases_by_index(f"{alias}-*")
    assert indices == {live[-1]: [alias], sibling: []}
    hits = engine.search(index=alias, body={"query": {"match_all": {}}})["hits"]["hits"]
    assert sorted(h["_id"] for h in hits) == ["e-buyer", "e-vendor"]
    indexer.clear([config.indexing.additional_suffix or "default"])
    assert engine.get_aliases_by_index(f"{alias}-*") == {sibling: []}
    indexer.close()


def test_check_index_settings_reads_the_engine_meta(tmp_path: Path) -> None:
    config = Config()
    path = tmp_path / "vector.sqlite3"
    indexer = OpenSearchIndexer(
        config,
        embedding_factory=_EMBEDDINGS,
        opensearch_client=SQLiteSearchEngine(path),
    )
    indexer.set_doc_status_tracking(True)
    assert indexer.index_entities(_artifacts()["entities"]).failed_items == 0
    indexer.check_index_settings()  # built for these settings

    other = OpenSearchIndexer(
        config,
        embedding_factory=HashingEmbeddingFactory(dimensions=32),
        opensearch_client=SQLiteSearchEngine(path),
    )
    with pytest.raises(ConfigurationError, match="dimension"):
        other.check_index_settings()

    # An index without recorded settings (an earlier release's) is refused.
    engine = indexer.opensearch_client
    index = engine.get_index_name_by_alias(
        indexer._get_name(config.indexing.opensearch.entities_index_prefix, None)
    )
    engine.put_index_meta(index, {})
    with pytest.raises(ConfigurationError, match="earlier release"):
        indexer.check_index_settings()
    indexer.close()
    other.close()


def test_an_embedded_index_built_with_the_old_default_analyzers_needs_no_reset(
    tmp_path: Path,
) -> None:
    # ja had no default analyzer ('standard'); it is 'cjk' now, which the
    # embedded engine analyzes alike, so its indices keep taking writes.
    def config(language_analyzers: dict[str, str] | None) -> Config:
        built = Config()
        built.processing.translation.source_language = LanguageCode.JA
        built.processing.translation.target_language = LanguageCode.JA
        if language_analyzers is not None:
            built.indexing.opensearch.language_analyzers = language_analyzers
        return built

    path = tmp_path / "vector.sqlite3"
    old = OpenSearchIndexer(
        config({"en": "english", "ko": "nori"}),
        embedding_factory=_EMBEDDINGS,
        opensearch_client=SQLiteSearchEngine(path),
    )
    old.set_doc_status_tracking(True)
    _index_everything(old)
    new = OpenSearchIndexer(
        config(None),
        embedding_factory=_EMBEDDINGS,
        opensearch_client=SQLiteSearchEngine(path),
    )
    assert new._analyzer_for("ja") == "cjk"
    new.check_index_settings()
    # Another analyzer the engine tells apart is still refused.
    english = OpenSearchIndexer(
        config({"ja": "english"}),
        embedding_factory=_EMBEDDINGS,
        opensearch_client=SQLiteSearchEngine(path),
    )
    with pytest.raises(ConfigurationError, match="other language settings"):
        english.check_index_settings()
    for indexer in (old, new, english):
        indexer.close()


def test_read_back_through_the_indexer(tmp_path: Path) -> None:
    indexer = OpenSearchIndexer(
        Config(),
        embedding_factory=_EMBEDDINGS,
        opensearch_client=SQLiteSearchEngine(tmp_path / "vector.sqlite3"),
    )
    _index_everything(indexer)
    assert indexer.read_entity_descriptions(["e-vendor", "nope"]) == {
        "e-vendor": "Vendor supplies widgets"
    }
    (claim,) = indexer.read_claims(["cl1"])
    assert claim.text_unit_ids == ["t1"]
    indexer.close()


def test_shapes_cover_every_search_type_and_filter_kind() -> None:
    # Guards the enumeration above against a new filter clause or search type.
    clause_kinds = {
        next(iter(clause))
        for value in _FILTERS.values()
        for clause in OpenSearchRetriever._build_filter_clauses(value)
    }
    assert clause_kinds == {"term", "terms", "range"}


def test_build_record_round_trip(tmp_path: Path) -> None:
    # Ingestion records which run built the index; run-eval reads it back
    # through the retriever for its manifest (embedding settings kept).
    from datetime import datetime

    from unified_kg_rag.domain.models import IndexBuildRecord

    config = Config()
    path = tmp_path / "vector.sqlite3"
    indexer = OpenSearchIndexer(
        config,
        embedding_factory=_EMBEDDINGS,
        opensearch_client=SQLiteSearchEngine(path),
    )
    _index_everything(indexer)
    retriever = OpenSearchRetriever(
        config, SQLiteSearchEngine(path), embedding_factory=_EMBEDDINGS
    )
    assert asyncio.run(retriever.aread_build_record(None)) is None
    record = IndexBuildRecord(
        pipeline_id="run-1",
        mode="full",
        built_at=datetime(2026, 1, 1, tzinfo=UTC),
        documents=2,
        extraction_fingerprint="abc",
        package_version="1.0",
    )
    indexer.record_build(record, None)
    assert asyncio.run(retriever.aread_build_record(None)) == record.model_dump(
        mode="json"
    )
    engine = indexer.opensearch_client
    index = engine.get_index_name_by_alias(
        indexer._get_name(config.indexing.opensearch.entities_index_prefix, None)
    )
    meta = engine.get_index_mappings(index)["_meta"]
    assert meta["embedding_dimension"] == 64 and meta["build"]["pipeline_id"] == "run-1"
    indexer.check_index_settings()  # the record does not disturb the check
    # An unknown suffix has no index: nothing to record, no error.
    assert indexer.record_build(record, "other") is None
    retriever.close()
    indexer.close()


def test_build_record_carries_the_community_counters(tmp_path: Path) -> None:
    # Each live index's _meta adds the commit to its stored counters; the
    # indexer returns the record as written.
    from datetime import datetime

    from unified_kg_rag.domain.models import (
        CommunityChange,
        CommunityCounters,
        IndexBuildRecord,
    )

    config = Config()
    indexer = OpenSearchIndexer(
        config,
        embedding_factory=_EMBEDDINGS,
        opensearch_client=SQLiteSearchEngine(tmp_path / "vector.sqlite3"),
    )
    _index_everything(indexer)
    built_at = datetime(2026, 1, 1, tzinfo=UTC)
    full = IndexBuildRecord(
        pipeline_id="run-1",
        mode="full",
        built_at=built_at,
        documents=2,
        extraction_fingerprint="abc",
        communities=CommunityCounters(
            clustered_at=built_at,
            communities_at_clustering=4,
            communities_now=4,
            runs_since=0,
        ),
    )
    assert indexer.record_build(full, None) == full
    delta = full.model_copy(
        update={
            "pipeline_id": "run-2",
            "mode": "incremental",
            "communities": None,
            "community_change": CommunityChange(commit="c2", added=3, deleted=1),
        }
    )
    written = indexer.record_build(delta, None)
    assert written is not None and written.communities is not None
    assert (written.communities.communities_now, written.communities.runs_since) == (
        6,
        1,
    )
    engine = indexer.opensearch_client
    for prefix in (
        config.indexing.opensearch.entities_index_prefix,
        config.indexing.opensearch.community_reports_index_prefix,
    ):
        index = engine.get_index_name_by_alias(indexer._get_name(prefix, None))
        stored = engine.get_index_mappings(index)["_meta"]["build"]
        assert stored["communities"]["communities_now"] == 6
        assert "community_change" not in stored
    indexer.close()


def test_a_reader_creates_no_file_where_nothing_was_ingested(
    tmp_path: Path, caplog
) -> None:
    # A query in a directory without stores left an empty vector.sqlite3
    # there (the default path is relative to the working directory).
    import logging

    path = tmp_path / "stores" / "vector.sqlite3"
    reader = SQLiteSearchEngine(path, create=False)
    with caplog.at_level(logging.WARNING):
        assert reader.get_index_name_by_alias(ALIAS) is None
    assert not path.exists() and not path.parent.exists()
    assert "No embedded vector store at" in caplog.text
    assert "providers.vector.sqlite_path" in caplog.text
    # Once ingestion wrote the file, the same reader reads it.
    writer = SQLiteSearchEngine(path)
    writer.create_index(INDEX, MAPPING)
    writer.update_alias(ALIAS, INDEX)
    writer.bulk_index(INDEX, DOCS)
    assert reader.get_index_name_by_alias(ALIAS) == INDEX
    assert _ids(reader, {"match_all": {}}) == ["a", "b", "c"]
    reader.close()
    writer.close()


def test_a_writer_creates_its_file_on_the_first_write_only(tmp_path: Path) -> None:
    # run-describe (an indexer that only reads) left an empty vector.sqlite3
    # where nothing was ingested.
    path = tmp_path / "stores" / "vector.sqlite3"
    writer = SQLiteSearchEngine(path)
    assert writer.get_index_name_by_alias(ALIAS) is None
    assert not path.parent.exists()
    writer.create_index(INDEX, MAPPING)
    writer.update_alias(ALIAS, INDEX)
    writer.bulk_index(INDEX, DOCS)
    assert path.is_file()
    assert writer.get_index_name_by_alias(ALIAS) == INDEX
    assert _ids(writer, {"match_all": {}}) == ["a", "b", "c"]
    writer.close()


def test_messages_name_the_embedded_engine_not_opensearch(tmp_path: Path) -> None:
    # Local-mode refusals and retrieval logs said "The OpenSearch index".
    from unified_kg_rag.adapters.storage.search_engine import engine_name

    assert engine_name(SQLiteSearchEngine(tmp_path / "v.sqlite3")) == (
        "embedded SQLite search engine"
    )
    assert engine_name(object()) == "OpenSearch"


# What OpenSearch 2.19 answers each filter with on this mapping and document
# (checked against the container of docker/compose.local.yaml): nothing
# inside an ``enabled: false`` object or in an unmapped field of a
# ``dynamic: false`` object is indexed, and an ``index: false`` field
# refuses a search.
_UNINDEXED_MAPPING: dict[str, Any] = {
    "mappings": {
        "properties": {
            "off": {"type": "object", "enabled": False},
            "closed": {
                "type": "object",
                "dynamic": False,
                "properties": {"known": {"type": "keyword"}},
            },
            "hidden": {"type": "keyword", "index": False, "doc_values": False},
            "open": {"type": "object", "dynamic": True},
        }
    }
}
_UNINDEXED_DOC = {
    "id": "1",
    "off": {"color": "red", "n": 3},
    "closed": {"known": "k", "other": "o"},
    "hidden": "h",
    "open": {"x": "y"},
}


@pytest.mark.parametrize(
    ("clause", "expected"),
    [
        ({"term": {"off.color": "red"}}, set()),
        ({"terms": {"off.color": ["red"]}}, set()),
        ({"exists": {"field": "off.color"}}, set()),
        ({"exists": {"field": "off"}}, set()),
        ({"range": {"off.n": {"gte": 1}}}, set()),
        ({"term": {"closed.known": "k"}}, {"1"}),
        ({"term": {"closed.other": "o"}}, set()),
        ({"exists": {"field": "closed.other"}}, set()),
        ({"exists": {"field": "hidden"}}, set()),
        ({"term": {"open.x": "y"}}, {"1"}),
    ],
)
def test_unindexed_paths_match_nothing_as_on_opensearch(
    tmp_path: Path, clause: dict, expected: set
) -> None:
    engine = SQLiteSearchEngine(tmp_path / "vector.sqlite3")
    engine.create_index("u-1", _UNINDEXED_MAPPING)
    engine.bulk_index("u-1", [_UNINDEXED_DOC])
    response = engine.search(
        index="u-1", body={"size": 10, "query": {"bool": {"filter": [clause]}}}
    )
    assert {hit["_id"] for hit in response["hits"]["hits"]} == expected
    engine.close()


@pytest.mark.parametrize(
    "clause", [{"term": {"hidden": "h"}}, {"range": {"hidden": {"gte": "a"}}}]
)
def test_a_search_of_an_unindexed_field_is_refused(tmp_path: Path, clause) -> None:
    engine = SQLiteSearchEngine(tmp_path / "vector.sqlite3")
    engine.create_index("u-1", _UNINDEXED_MAPPING)
    engine.bulk_index("u-1", [_UNINDEXED_DOC])
    with pytest.raises(StoreRequestRejectedError, match="not indexed"):
        engine.search(index="u-1", body={"query": {"bool": {"filter": [clause]}}})
    engine.close()


@pytest.mark.parametrize(
    ("analyzer", "word", "inflected"),
    [("dutch", "boeken", "boek"), ("swedish", "bilarna", "bil")],
)
def test_a_built_in_language_analyzer_stems(
    analyzer: str, word: str, inflected: str
) -> None:
    # The default of a code without a profile (nl, sv): it fell back to
    # standard with a warning.
    pytest.importorskip("snowballstemmer")
    from unified_kg_rag.adapters.local.search_engine.analyzers import get_analyzer

    analyze = get_analyzer(analyzer)
    assert analyze is not get_analyzer("standard")
    assert analyze(word) == analyze(inflected)
