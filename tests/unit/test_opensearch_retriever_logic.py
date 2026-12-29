# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""AWS-free unit tests for OpenSearchRetriever query/parse logic.

Covers the query-body construction (lexical / vector / hybrid), filter-clause
construction, per-index field mappings, search-type support guard, and hit ->
RetrievalResult parsing — all pure, AWS-free logic. The retriever is built via
``__new__`` so its AWS-client ``__init__`` never runs; only the config-derived
attributes the methods touch are set.
"""

from __future__ import annotations

import asyncio
import threading
from collections import OrderedDict
from typing import Any

import pytest

from tests.fixtures.held_timeouts import HANG_GUARD
from tests.fixtures.saturated_executor import (
    CPU_THREAD_PREFIX,
    saturated_default_executor,
)
from unified_kg_rag.adapters.retrieval.base import (
    entity_content,
    note_query_translation,
    query_scope,
)
from unified_kg_rag.adapters.retrievers.opensearch_retriever import OpenSearchRetriever
from unified_kg_rag.adapters.storage.filter_schema import IndexLimits
from unified_kg_rag.domain.models import (
    Config,
    Methodology,
    SearchQuery,
    SearchType,
    SectionType,
)
from unified_kg_rag.domain.models.config import LanguageCode
from unified_kg_rag.shared.exceptions import StoreRequestRejectedError
from unified_kg_rag.shared.utils.scripts import is_dense_script_char

pytestmark = pytest.mark.unit


@pytest.fixture
def retriever(config: Config) -> OpenSearchRetriever:
    inst = OpenSearchRetriever.__new__(OpenSearchRetriever)
    object.__setattr__(inst, "_config", config)
    object.__setattr__(inst, "_opensearch_config", config.indexing.opensearch)
    object.__setattr__(inst, "_max_size", config.indexing.opensearch.max_query_size)
    object.__setattr__(inst, "_settings_denied_logged", False)
    object.__setattr__(inst, "_window_cut_warned", set())
    object.__setattr__(inst, "_configured_limits", IndexLimits())
    object.__setattr__(inst, "_index_limits", {})
    object.__setattr__(inst, "_unit_kind_mapped", set())
    object.__setattr__(inst, "_field_mappings", inst._initialize_field_mappings())
    object.__setattr__(
        inst, "_index_filter_fields", inst._initialize_index_filter_fields()
    )
    return inst


# --------------------------------------------------------------------------- #
# field mappings
# --------------------------------------------------------------------------- #


def test_field_mappings_cover_all_indices(retriever, config) -> None:
    o = config.indexing.opensearch
    mappings = retriever._field_mappings
    assert set(mappings) == {
        o.text_units_index_prefix,
        o.entities_index_prefix,
        o.relationships_index_prefix,
        o.claims_index_prefix,
        o.community_reports_index_prefix,
        o.summary_nodes_index_prefix,
    }


def test_entities_mapping_lexical_and_vector_fields(retriever, config) -> None:
    o = config.indexing.opensearch
    m = retriever._field_mappings[o.entities_index_prefix]
    assert m["lexical"] == ["name", "description"]
    assert m["vector"] == ["name_embedding", "description_embedding"]


def test_text_units_lexical_includes_translated_field(retriever, config) -> None:
    o = config.indexing.opensearch
    lang = config.processing.translation.target_language.value
    m = retriever._field_mappings[o.text_units_index_prefix]
    assert m["lexical"] == ["text", f"translated_text_{lang}"]


def test_text_units_lexical_includes_additional_languages(config) -> None:
    translation = config.processing.translation
    translation.target_language = LanguageCode.EN
    translation.additional_target_languages = [LanguageCode.KO, LanguageCode.EN]
    retriever = OpenSearchRetriever.__new__(OpenSearchRetriever)
    object.__setattr__(retriever, "_config", config)
    object.__setattr__(retriever, "_opensearch_config", config.indexing.opensearch)
    m = retriever._initialize_field_mappings()[
        config.indexing.opensearch.text_units_index_prefix
    ]
    assert m["lexical"] == ["text", "translated_text_en", "translated_text_ko"]


# --------------------------------------------------------------------------- #
# _normalize_index_prefixes
# --------------------------------------------------------------------------- #


def test_normalize_index_prefixes_string(retriever) -> None:
    assert retriever._normalize_index_prefixes("graphrag-entities") == [
        "graphrag-entities"
    ]


def test_normalize_index_prefixes_none_skips_unbuilt_claims(retriever, config) -> None:
    # Default config: claim extraction OFF -> no claims index is ever built, so
    # the default sweep must not query it (it 404s on every query otherwise).
    assert config.processing.claim_extraction.enabled is False
    o = config.indexing.opensearch
    out = retriever._normalize_index_prefixes(None)
    assert o.claims_index_prefix not in out
    assert out == [
        o.text_units_index_prefix,
        o.entities_index_prefix,
        o.relationships_index_prefix,
        o.community_reports_index_prefix,
    ]


def test_normalize_index_prefixes_none_all_when_everything_built(
    retriever, config
) -> None:
    config.processing.claim_extraction.enabled = True
    out = retriever._normalize_index_prefixes(None)
    # Every index but the summary tree's, which only the tree strategy names.
    assert set(out) == set(retriever._field_mappings.keys()) - {
        config.indexing.opensearch.summary_nodes_index_prefix
    }


def test_normalize_index_prefixes_none_follows_optional_index_flags(
    retriever, config
) -> None:
    # A graphrag-only config (the one lightrag's relationship vectors
    # off leaves) without reports.
    config.indexing.methodologies = [Methodology.GRAPHRAG]
    config.processing.claim_extraction.enabled = True
    config.indexing.opensearch.build_relationship_vector_index = False
    config.graph.community_detection.report_generation.enabled = False
    o = config.indexing.opensearch
    assert retriever._normalize_index_prefixes(None) == [
        o.text_units_index_prefix,
        o.entities_index_prefix,
        o.claims_index_prefix,
    ]


def test_explicit_prefixes_reach_unbuilt_optional_index(retriever, config) -> None:
    # Gating applies only to the default sweep; a pinned prefix is honoured.
    claims = config.indexing.opensearch.claims_index_prefix
    assert retriever._normalize_index_prefixes([claims]) == [claims]


def test_normalize_index_prefixes_list_passthrough(retriever) -> None:
    assert retriever._normalize_index_prefixes(["a", "b"]) == ["a", "b"]


# --------------------------------------------------------------------------- #
# _is_search_type_supported
# --------------------------------------------------------------------------- #


def test_search_type_supported_lexical_requires_lexical_fields(retriever) -> None:
    assert retriever._is_search_type_supported(SearchType.LEXICAL, ["name"], [])
    assert not retriever._is_search_type_supported(SearchType.LEXICAL, [], ["v"])


def test_search_type_supported_vector_requires_vector_fields(retriever) -> None:
    assert retriever._is_search_type_supported(SearchType.VECTOR, [], ["v"])
    assert not retriever._is_search_type_supported(SearchType.VECTOR, ["name"], [])


def test_search_type_supported_hybrid_needs_either(retriever) -> None:
    assert retriever._is_search_type_supported(SearchType.HYBRID, ["name"], [])
    assert retriever._is_search_type_supported(SearchType.HYBRID, [], ["v"])
    assert not retriever._is_search_type_supported(SearchType.HYBRID, [], [])


# --------------------------------------------------------------------------- #
# _build_filter_clauses
# --------------------------------------------------------------------------- #


def test_build_filter_clauses_none(retriever) -> None:
    assert retriever._build_filter_clauses(None) == []


def test_build_filter_clauses_term_terms_range(retriever) -> None:
    clauses = retriever._build_filter_clauses(
        {
            "type": "person",  # scalar -> term
            "id": ["a", "b"],  # list -> terms
            "rank": {"gte": 5},  # dict -> range
        }
    )
    assert {"term": {"type": "person"}} in clauses
    assert {"terms": {"id": ["a", "b"]}} in clauses
    assert {"range": {"rank": {"gte": 5}}} in clauses


# --------------------------------------------------------------------------- #
# _build_lexical_query
# --------------------------------------------------------------------------- #


def test_build_lexical_query_match_all_for_empty(retriever) -> None:
    q = SearchQuery(query="")
    assert retriever._build_lexical_query(q, ["name"]) == {"match_all": {}}


def test_build_lexical_query_star_is_match_all(retriever) -> None:
    q = SearchQuery(query="*")
    assert retriever._build_lexical_query(q, ["name"]) == {"match_all": {}}


def test_build_lexical_query_multi_match_with_fuzziness(retriever) -> None:
    q = SearchQuery(query="alice")
    body = retriever._build_lexical_query(q, ["name", "description"])
    assert body["multi_match"]["query"] == "alice"
    assert body["multi_match"]["fields"] == ["name", "description"]
    assert body["multi_match"]["fuzziness"] == "AUTO"
    # Each fuzzy term rewrites into at most this many terms per field.
    assert body["multi_match"]["max_expansions"] == 10


def test_build_lexical_query_matches_a_long_question_exactly(retriever) -> None:
    # Fuzziness expands every term (up to 50 terms per field by default):
    # on a 100,000-term index a 15-word question failed the search with
    # too_many_nested_clauses. Past 10 words the query is matched exactly.
    ten = " ".join(f"word{i}" for i in range(10))
    body = retriever._build_lexical_query(SearchQuery(query=ten), ["name"])
    assert body["multi_match"]["fuzziness"] == "AUTO"
    body = retriever._build_lexical_query(SearchQuery(query=ten + " more"), ["name"])
    assert "fuzziness" not in body["multi_match"]
    assert "max_expansions" not in body["multi_match"]


@pytest.mark.parametrize("fuzziness", ["1", "2", "AUTO:4,7"])
def test_build_lexical_query_uses_the_configured_fuzziness(
    retriever, fuzziness: str
) -> None:
    retriever._config.search.hybrid.lexical_fuzziness = fuzziness
    body = retriever._build_lexical_query(SearchQuery(query="alice"), ["name"])
    assert body["multi_match"]["fuzziness"] == fuzziness
    assert body["multi_match"]["max_expansions"] == 10


def test_build_lexical_query_fuzziness_zero_matches_exactly(retriever) -> None:
    # No fuzzy expansion, so the optional keywords keep the whole term budget.
    retriever._config.search.hybrid.lexical_fuzziness = "0"
    q = SearchQuery(query="alice", optional_keywords=["acme"])
    body = retriever._build_lexical_query(q, ["name"])
    main = body["bool"]["must"][0]["multi_match"]
    assert "fuzziness" not in main
    assert "max_expansions" not in main


@pytest.mark.parametrize(
    "value",
    [
        "auto",
        "3",
        "AUTO:4",
        "AUTO:a,b",
        "",
        "-1",
        # OpenSearch 2.19.7 refuses these at query time (the pattern took
        # them): low above high, and a bound past a Java int.
        "AUTO:6,3",
        "AUTO:2147483648,1",
        "AUTO:1,2147483648",
    ],
)
def test_lexical_fuzziness_must_be_an_opensearch_fuzziness(value: str) -> None:
    with pytest.raises(ValueError, match="lexical_fuzziness"):
        Config.model_validate({"search": {"hybrid": {"lexical_fuzziness": value}}})


@pytest.mark.parametrize(
    "value", ["AUTO", "0", "2", "AUTO:0,0", "AUTO:3,3", "AUTO:2147483647,2147483647"]
)
def test_every_fuzziness_opensearch_takes_loads(value: str) -> None:
    config = Config.model_validate({"search": {"hybrid": {"lexical_fuzziness": value}}})
    assert config.search.hybrid.lexical_fuzziness == value


@pytest.mark.parametrize("edits", [0, 1, 2])
def test_a_yaml_number_of_edits_loads_as_its_text(edits: int) -> None:
    # `lexical_fuzziness: 0` in YAML is a number, which the field refused
    # ("Input should be a valid string").
    import yaml

    raw = yaml.safe_load(f"search:\n  hybrid:\n    lexical_fuzziness: {edits}\n")
    assert raw["search"]["hybrid"]["lexical_fuzziness"] == edits
    config = Config.model_validate(raw)
    assert config.search.hybrid.lexical_fuzziness == str(edits)


@pytest.mark.parametrize("value", [3, -1, True])
def test_a_number_opensearch_refuses_is_refused(value: object) -> None:
    with pytest.raises(ValueError, match="lexical_fuzziness"):
        Config.model_validate({"search": {"hybrid": {"lexical_fuzziness": value}}})


@pytest.mark.parametrize("text", ["가나다상사", "青空海運", "カタカナ", "가나다 Corp"])
def test_build_lexical_query_no_fuzziness_for_dense_scripts(retriever, text) -> None:
    # One Hangul/Han/Kana character is a whole syllable or morpheme, so the
    # one edit AUTO allows on a 3-5 character term matches a different word
    # ("가나라상사" for "가나다상사").
    body = retriever._build_lexical_query(SearchQuery(query=text), ["name"])
    assert "fuzziness" not in body["multi_match"]


def test_a_translated_question_also_searches_the_text_it_was_asked_in(
    retriever,
) -> None:
    # BM25 matches terms: a Korean question translated to English finds
    # nothing in Korean documents indexed as written, so the
    # lexical side searches both texts, either matching.
    asked = "창고는 누구의 부품을 보관하나요?"
    translated = "Whose parts does the warehouse store?"
    with query_scope():
        note_query_translation(translated, asked)
        body = retriever._build_lexical_query(SearchQuery(query=translated), ["text"])
        assert body == {
            "bool": {
                "should": [
                    {
                        "multi_match": {
                            "query": translated,
                            "fields": ["text"],
                            "fuzziness": "AUTO",
                            "max_expansions": 10,
                        }
                    },
                    # Matched exactly, as any Hangul text (no fuzziness).
                    {"multi_match": {"query": asked, "fields": ["text"]}},
                ]
            }
        }
        # Another text a sub-search writes (an entity name, a follow-up) is
        # searched alone.
        other = retriever._build_lexical_query(SearchQuery(query="Depot"), ["text"])
        assert other["multi_match"]["query"] == "Depot"


def test_a_question_searched_as_asked_builds_the_query_it_always_did(
    retriever,
) -> None:
    query = SearchQuery(query="alice", optional_keywords=["acme"])
    expected = {
        "bool": {
            "must": [
                {
                    "multi_match": {
                        "query": "alice",
                        "fields": ["name"],
                        "fuzziness": "AUTO",
                        "max_expansions": 10,
                    }
                }
            ],
            "should": [{"multi_match": {"query": "acme", "fields": ["name"]}}],
        }
    }
    assert retriever._build_lexical_query(query, ["name"]) == expected
    with query_scope():
        # Nothing translated, or a translation equal to the question.
        assert retriever._build_lexical_query(query, ["name"]) == expected
        note_query_translation("alice", "alice")
        assert retriever._build_lexical_query(query, ["name"]) == expected
    # A translation noted in another query is not this one's.
    with query_scope():
        note_query_translation("alice", "앨리스")
    assert retriever._build_lexical_query(query, ["name"]) == expected


def test_the_untranslated_question_shares_the_term_budget(retriever) -> None:
    # Both texts and the optional keywords stay within the clause budget.
    long = " ".join(f"w{i}" for i in range(150))
    source = "가" * 150
    with query_scope():
        note_query_translation(long, source)
        body = retriever._build_lexical_query(
            SearchQuery(query=long, optional_keywords=["acme"]), ["text"]
        )
    first, second = body["bool"]["should"]
    assert first["multi_match"]["query"] == long
    # The 200-term budget leaves the source 50 terms, and the keywords none.
    assert second["multi_match"]["query"] == "가" * 50
    assert "must" not in body


def test_build_lexical_query_optional_keywords_become_should(retriever) -> None:
    q = SearchQuery(query="alice", optional_keywords=["acme", "seattle"])
    body = retriever._build_lexical_query(q, ["name"])
    assert "bool" in body
    assert body["bool"]["must"][0]["multi_match"]["query"] == "alice"
    assert body["bool"]["should"][0]["multi_match"]["query"] == "acme seattle"


def _terms(text: str) -> int:
    dense = sum(map(is_dense_script_char, text))
    return dense or len(text.split())


@pytest.mark.parametrize(
    "text",
    [
        " ".join(f"word{i}" for i in range(1100)),
        "倉" * 1100,
        " ".join(["가나다"] * 600),
    ],
    ids=["latin", "han", "hangul"],
)
def test_build_lexical_query_caps_a_long_query(retriever, text) -> None:
    # A multi_match makes one clause per term per field; 1,100 words failed
    # the search with maxClauseCount (400) and 600 with
    # too_many_nested_clauses (500), each answered from no context. The
    # question takes up to 150 terms and the optional keywords the rest of
    # 200: a 150-character Han question with 150 Han keywords failed with
    # too_many_nested_clauses on five fields.
    q = SearchQuery(query=text, optional_keywords=text.split()[:300])
    body = retriever._build_lexical_query(q, ["name"])
    must = body["bool"]["must"][0]["multi_match"]["query"]
    should = body["bool"]["should"][0]["multi_match"]["query"]
    assert text.startswith(must) and text.startswith(should)
    assert (_terms(must), _terms(should)) == (150, 50)


@pytest.mark.parametrize(
    ("fields", "expected"), [(5, (150, 50)), (6, (150, 16)), (7, (142, 0))]
)
def test_build_lexical_query_scales_the_budget_by_field_count(
    retriever, fields: int, expected: tuple[int, int]
) -> None:
    # Text units search one more field per translated language: with a target
    # and four more languages (6-7 fields) 200 terms made 1,200-1,400 clauses,
    # and the search failed with too_many_nested_clauses (500), leaving the
    # text section empty. The 1,000 clauses are spread over the fields.
    text = " ".join(f"word{i}" for i in range(300))
    q = SearchQuery(query=text, optional_keywords=text.split())
    body = retriever._build_lexical_query(q, [f"f{i}" for i in range(fields)])
    if "bool" in body:
        must = body["bool"]["must"][0]["multi_match"]["query"]
        should = body["bool"]["should"][0]["multi_match"]["query"]
    else:
        must, should = body["multi_match"]["query"], ""
    assert (_terms(must), _terms(should) if should else 0) == expected
    assert (_terms(must) + (_terms(should) if should else 0)) * fields <= 1000


def test_build_lexical_query_fuzzy_terms_count_their_expansions(retriever) -> None:
    keywords = [f"kw{i}" for i in range(300)]
    q = SearchQuery(query="alice", optional_keywords=keywords)
    body = retriever._build_lexical_query(q, ["name"])
    should = body["bool"]["should"][0]["multi_match"]["query"]
    # One fuzzy term expands to up to 10, leaving 190 of the 200.
    assert should == " ".join(keywords[:190])


def test_build_lexical_query_keeps_a_dense_name_in_a_long_question(
    retriever,
) -> None:
    # One Hangul name made the whole question count as dense text, cut to
    # 150 characters: the name at the end of a 170-character question was lost.
    text = (
        "Considering the supply agreement, the depot storage fees and the "
        "courier schedule described in the contract, which Korean agent "
        "represents Vendor, and where is 가나다상사 located?"
    )
    assert len(text) > 150
    body = retriever._build_lexical_query(SearchQuery(query=text), ["name"])
    assert body["multi_match"]["query"] == text


def test_build_lexical_query_bounds_mixed_text(retriever) -> None:
    # Words and dense-script characters count toward one term cap.
    words = " ".join(f"word{i}" for i in range(60))
    text = words + " " + "倉" * 300
    capped = retriever._build_lexical_query(SearchQuery(query=text), ["name"])[
        "multi_match"
    ]["query"]
    assert capped == words + " " + "倉" * 90


def test_build_lexical_query_keeps_a_normal_query(retriever) -> None:
    text = " ".join(f"word{i}" for i in range(100))
    body = retriever._build_lexical_query(SearchQuery(query=text), ["name"])
    assert body["multi_match"]["query"] == text


# --------------------------------------------------------------------------- #
# _build_vector_query
# --------------------------------------------------------------------------- #


def test_build_vector_query_single_field(retriever) -> None:
    body = retriever._build_vector_query([0.1, 0.2], 7, ["name_embedding"])
    assert body == {"knn": {"name_embedding": {"vector": [0.1, 0.2], "k": 7}}}


def test_build_vector_query_multiple_fields_should_bool(retriever) -> None:
    body = retriever._build_vector_query(
        [0.1], 5, ["name_embedding", "description_embedding"]
    )
    should = body["bool"]["should"]
    assert len(should) == 2
    assert should[0]["knn"]["name_embedding"]["k"] == 5
    assert should[1]["knn"]["description_embedding"]["vector"] == [0.1]


def test_build_vector_query_attaches_filters_to_knn(retriever) -> None:
    # A VECTOR query that also carries filters must pre-filter the kNN clause,
    # else it returns the global top-k and leaks docs outside the filter.
    filters = [{"terms": {"community_id": ["c1", "c2"]}}]
    body = retriever._build_vector_query([0.1], 7, ["name_embedding"], filters)
    knn = body["knn"]["name_embedding"]
    assert knn["filter"] == {"bool": {"filter": filters}}


def test_build_vector_query_no_filter_when_none(retriever) -> None:
    body = retriever._build_vector_query([0.1], 7, ["name_embedding"])
    assert "filter" not in body["knn"]["name_embedding"]


# --------------------------------------------------------------------------- #
# _build_search_bodies
# --------------------------------------------------------------------------- #


def _bodies(retriever, query: SearchQuery, vector=None, *, size=5, sort=None):
    return retriever._build_search_bodies(
        query,
        query.search_type,
        ["name"],
        ["name_embedding"],
        vector,
        size=size,
        sort=sort,
        window=retriever._configured_limits.max_result_window,
    )


def test_hybrid_is_a_lexical_and_a_knn_search(retriever) -> None:
    lexical, knn = _bodies(retriever, SearchQuery(query="alice"), [0.1])
    assert "multi_match" in lexical["query"]
    assert knn["query"]["knn"]["name_embedding"]["vector"] == [0.1]
    # Both fetch the normalization window; the fusion cuts to size.
    window = retriever._config.search.hybrid.normalization_window
    assert lexical["size"] == knn["size"] == window == 50


def test_the_normalization_window_is_configured(retriever) -> None:
    retriever._config.search.hybrid.normalization_window = 120
    lexical, knn = _bodies(retriever, SearchQuery(query="alice"), [0.1])
    assert lexical["size"] == knn["size"] == 120
    # A size above the window is fetched as asked.
    lexical, knn = _bodies(retriever, SearchQuery(query="alice"), [0.1], size=150)
    assert lexical["size"] == knn["size"] == 150


def test_hybrid_filters_reach_both_searches(retriever) -> None:
    q = SearchQuery(query="risk", filters={"community_id": ["c1"]})
    lexical, knn = _bodies(retriever, q, [0.1])
    filters = [{"terms": {"community_id": ["c1"]}}]
    assert lexical["query"]["bool"]["filter"] == filters
    assert knn["query"]["knn"]["name_embedding"]["filter"] == {
        "bool": {"filter": filters}
    }


@pytest.mark.parametrize(
    ("engine", "size", "k", "fetched"),
    [
        ("lucene", 5, 100, 50),
        ("lucene", 150, 150, 150),
        ("faiss", 5, 50, 50),
        ("nmslib", 5, 50, 50),
    ],
)
def test_knn_k_is_ef_search_on_lucene(
    retriever, config, engine, size, k, fetched
) -> None:
    # lucene ignores index.knn.algo_param.ef_search and explores k candidates,
    # so k = size (10-40) cut recall; faiss/nmslib read the index setting.
    # A hybrid search fetches the normalization window at least.
    config.indexing.opensearch.vector_search["engine"] = engine
    q = SearchQuery(query="alice", search_type=SearchType.HYBRID)
    lexical, knn = _bodies(retriever, q, [0.1], size=size)
    assert knn["query"]["knn"]["name_embedding"]["k"] == k
    assert lexical["size"] == knn["size"] == fetched


@pytest.mark.parametrize("engine", ["Lucene", "LUCENE", " lucene "])
def test_knn_k_is_ef_search_on_lucene_in_any_case(retriever, config, engine) -> None:
    # OpenSearch builds a lucene index for "Lucene"; the k compared the name
    # lowercase and was size (5), the recall cut the ef_search floor fixes.
    opensearch = config.indexing.opensearch
    opensearch.vector_search = {**opensearch.vector_search, "engine": engine}
    q = SearchQuery(query="alice", search_type=SearchType.HYBRID)
    _, knn = _bodies(retriever, q, [0.1], size=5)
    assert knn["query"]["knn"]["name_embedding"]["k"] == 100


def test_a_vector_only_search_fetches_size(retriever, config) -> None:
    config.indexing.opensearch.vector_search["engine"] = "faiss"
    q = SearchQuery(query="alice", search_type=SearchType.VECTOR)
    (knn,) = _bodies(retriever, q, [0.1], size=5)
    assert knn["size"] == knn["query"]["knn"]["name_embedding"]["k"] == 5


def test_vector_search_is_one_knn_search(retriever) -> None:
    (body,) = _bodies(
        retriever, SearchQuery(query="alice", search_type=SearchType.VECTOR), [0.1]
    )
    assert "knn" in body["query"]


@pytest.mark.parametrize("search_type", list(SearchType))
def test_a_relevance_search_ranks_ties_by_id_without_tracking_scores(
    retriever, search_type
) -> None:
    # track_scores made OpenSearch score every matching document (Lucene's
    # early termination off): a common-term search on a 1M-document index
    # took 26-70 ms instead of 5. Under a sort that starts with the
    # score the hits carry it anyway; the id still breaks a tie.
    q = SearchQuery(query="alice", search_type=search_type)
    for body in _bodies(retriever, q, [0.1]):
        assert body["sort"] == [
            {"_score": {"order": "desc"}},
            {"id": {"order": "asc"}},
        ]
        assert "track_scores" not in body


def test_lexical_search_wraps_filters(retriever) -> None:
    q = SearchQuery(
        query="alice", search_type=SearchType.LEXICAL, filters={"type": "person"}
    )
    (body,) = _bodies(retriever, q)
    assert body["query"]["bool"]["filter"] == [{"term": {"type": "person"}}]
    assert body["query"]["bool"]["must"][0]["multi_match"]["query"] == "alice"


@pytest.mark.parametrize("search_type", [SearchType.HYBRID, SearchType.VECTOR])
def test_text_less_search_is_a_filter_browse(retriever, search_type) -> None:
    q = SearchQuery(query="", search_type=search_type, filters={"type": "person"})
    assert [b["query"] for b in _bodies(retriever, q)] == [
        {"bool": {"filter": [{"term": {"type": "person"}}]}}
    ]
    q = SearchQuery(query="", search_type=search_type)
    assert [b["query"] for b in _bodies(retriever, q)] == [{"match_all": {}}]


@pytest.mark.parametrize(
    ("query", "search_type", "vector"),
    [
        ("alice", SearchType.LEXICAL, None),
        ("alice", SearchType.HYBRID, [0.1]),
        ("alice", SearchType.VECTOR, [0.1]),
        ("", SearchType.HYBRID, None),  # a filter browse
    ],
)
def test_exclusions_sit_beside_the_filters(
    retriever, query, search_type, vector
) -> None:
    # The walk leaves the vertices it reached out of its edge pages. In one
    # bool with the filters (a bool of must_not alone matches every other
    # document, which the embedded engine built in full).
    q = SearchQuery(
        query=query,
        search_type=search_type,
        filters={"source_id": ["a"]},
        exclude={"target_id": ["b", "c"]},
    )
    scope = {
        "filter": [{"terms": {"source_id": ["a"]}}],
        "must_not": [{"terms": {"target_id": ["b", "c"]}}],
    }
    for body in _bodies(retriever, q, vector):
        clause = body["query"]
        if "knn" in clause:
            assert clause["knn"]["name_embedding"]["filter"] == {"bool": scope}
        else:
            assert {k: v for k, v in clause["bool"].items() if k != "must"} == scope


def test_exclusions_alone_scope_a_search(retriever) -> None:
    q = SearchQuery(query="", search_type=SearchType.LEXICAL, exclude={"id": ["b"]})
    (body,) = _bodies(retriever, q)
    assert body["query"] == {
        "bool": {"must": [{"match_all": {}}], "must_not": [{"terms": {"id": ["b"]}}]}
    }


def test_hit_count_clamps_size_to_max(retriever) -> None:
    retriever_max = retriever._max_size
    q = SearchQuery(query="x", top_k=retriever_max * 10, retrieval_multiplier=1)
    assert (
        retriever._hit_count(
            q, retriever._configured_limits.max_result_window, "kg-entities"
        )
        == retriever_max
    )


def test_hit_count_warns_when_the_live_window_cuts_a_search(retriever, caplog) -> None:
    # A live index with a lower max_result_window cut a plain search's
    # top_k silently.
    q = SearchQuery(query="x", top_k=50, retrieval_multiplier=1)
    with caplog.at_level("WARNING"):
        assert retriever._hit_count(q, 20, "kg-entities") == 20
    assert "Index 'kg-entities' returns at most 20 hits" in caplog.text


def test_a_window_cut_is_warned_once_per_query_and_names_top_k(
    retriever, caplog
) -> None:
    # The warning named the over-fetch size (top_k x retrieval_multiplier),
    # and came once per search of every index; a cut of the over-fetch
    # alone still returns top_k hits.
    from structlog.contextvars import bound_contextvars

    over_fetch = SearchQuery(query="x", top_k=10, retrieval_multiplier=5)
    too_many = SearchQuery(query="x", top_k=30, retrieval_multiplier=5)
    with caplog.at_level("WARNING"):
        with bound_contextvars(query_id="q1"):
            assert retriever._hit_count(over_fetch, 20, "kg-entities") == 20
            assert not caplog.records
            for _ in range(3):
                assert retriever._hit_count(too_many, 20, "kg-entities") == 20
        with bound_contextvars(query_id="q2"):
            retriever._hit_count(too_many, 20, "kg-entities")
        with bound_contextvars(query_id="q3"):
            retriever._hit_count(too_many, 20, "kg-entities")
            retriever._hit_count(too_many, 20, "kg-relationships")
    # One per query and index (the message may carry the structlog event
    # dict), naming the index and phrased as this search's width, not the
    # caller's top_k a strategy may have scaled.
    messages = [r.getMessage() for r in caplog.records]
    assert len(messages) == 4
    assert all(
        "returns at most 20 hits per search (its max_result_window), fewer "
        "than the 30 this search asks for" in m
        for m in messages
    )
    assert "Index 'kg-relationships'" in messages[-1]
    assert "Index 'kg-entities'" in messages[0]
    assert not any("top_k 30" in m for m in messages)


def test_alternating_window_cuts_are_warned_once_per_query_and_index(
    retriever, caplog
) -> None:
    # Only the last cut was remembered, so searches alternating between two
    # indexes in one query (drift: 61 warnings for 3 cuts), or between
    # concurrent queries, warned on every search.
    from structlog.contextvars import bound_contextvars

    q = SearchQuery(query="x", top_k=30, retrieval_multiplier=1)
    with caplog.at_level("WARNING"):
        for query_id in ("q1", "q2") * 2:
            with bound_contextvars(query_id=query_id):
                for index in ("kg-entities", "kg-relationships") * 2:
                    retriever._hit_count(q, 20, index)
    assert len(caplog.records) == 4


def test_a_window_holding_top_k_exactly_cuts_only_the_over_fetch(
    retriever, caplog
) -> None:
    # top_k == max_result_window: a search still returns every hit asked
    # for, so the cut of the over-fetch is no warning.
    q = SearchQuery(query="x", top_k=20, retrieval_multiplier=5)
    with caplog.at_level("WARNING"):
        assert retriever._hit_count(q, 20, "kg-entities") == 20
    assert not caplog.records


def test_hit_count_floors_size_to_terms_filter(retriever) -> None:
    # Fetch-by-id: ids passed as a terms filter with top_k=len(ids). size must
    # not be clamped to max_query_size (default 100) or ids beyond 100 are
    # silently dropped. Floor size at the terms-list length.
    n = retriever._max_size + 50  # 150 > 100
    ids = [f"id-{i}" for i in range(n)]
    q = SearchQuery(query="", top_k=n, retrieval_multiplier=1, filters={"id": ids})
    assert (
        retriever._hit_count(
            q, retriever._configured_limits.max_result_window, "kg-entities"
        )
        == n
    )  # not clamped to _max_size


def test_hit_count_other_list_filters_do_not_raise_size(retriever) -> None:
    # Only the id list names the hits to fetch; a 3,000-value type filter
    # raised size (and the kNN k of every vector field) to 3,000.
    types = [f"t{i}" for i in range(3000)]
    q = SearchQuery(query="x", top_k=10, filters={"type": types})
    assert (
        retriever._hit_count(
            q, retriever._configured_limits.max_result_window, "kg-entities"
        )
        == 10
    )


def test_hit_count_terms_floor_bounded_by_result_window(retriever) -> None:
    # The floor never exceeds max_result_window (the cluster hits ceiling).
    huge = retriever._configured_limits.max_result_window + 5000
    ids = [f"id-{i}" for i in range(huge)]
    q = SearchQuery(query="", top_k=huge, retrieval_multiplier=1, filters={"id": ids})
    assert (
        retriever._hit_count(
            q, retriever._configured_limits.max_result_window, "kg-entities"
        )
        == retriever._configured_limits.max_result_window
    )


class _Client:
    """Answers every search with ``hits`` per index, best first.

    A kNN search gets ``knn_hits`` of that index instead, when given.
    """

    def __init__(
        self,
        hits: dict[str, list[tuple[str, float]]],
        knn_hits: dict[str, list[tuple[str, float]]] | None = None,
    ) -> None:
        self.hits = hits
        self.knn_hits = knn_hits or {}
        self.requests: list[dict] = []

    @property
    def bodies(self) -> list[dict]:
        return [request["body"] for request in self.requests]

    async def asearch(self, **request) -> dict:
        self.requests.append(request)
        index, body = request["index"], request["body"]
        source = self.knn_hits if "knn" in str(body["query"]) else self.hits
        found = next(
            (v for k, v in source.items() if index.startswith(k)),
            next(v for k, v in self.hits.items() if index.startswith(k)),
        )
        return {
            "hits": {
                "hits": [
                    {"_index": f"{index}-1", "_id": i, "_score": s, "_source": {}}
                    for i, s in found[: body["size"]]
                ]
            }
        }


async def test_hybrid_fuses_the_two_searches_client_side(
    retriever, config, mocker
) -> None:
    # OpenSearch 2.13 normalized a hybrid query's lexical sub-query over a
    # document outside its hits; the retriever now fuses two plain searches,
    # each normalized over exactly its own hits, with no search pipeline.
    prefix = config.indexing.opensearch.text_units_index_prefix
    config.search.hybrid.lexical_weight = 0.25
    config.search.hybrid.vector_weight = 0.75
    client = _Client(
        {prefix: [("a", 9.0), ("b", 5.0), ("c", 1.0)]},
        {prefix: [("c", 0.9), ("a", 0.5), ("d", 0.1)]},
    )
    object.__setattr__(retriever, "_opensearch_client", client)
    mocker.patch.object(
        OpenSearchRetriever, "_get_query_vector", mocker.AsyncMock(return_value=[0.1])
    )
    mocker.patch.object(OpenSearchRetriever, "_check_embedding_settings")
    # Its mappings map the seed units' kind: no probe before the searches.
    retriever._unit_kind_mapped.add(retriever._get_name(prefix, None))
    results = await retriever.aretrieve(
        SearchQuery(query="x", top_k=3, index_prefixes=[prefix])
    )
    assert len(client.requests) == 2
    assert all(set(r) == {"index", "body"} for r in client.requests)
    # lexical a=1, b=0.5, c=min; vector c=1, a=0.5, d=min (MIN_SCORE 0.001).
    expected = {
        "c": 0.25 * 0.001 + 0.75 * 1.0,
        "a": 0.25 * 1.0 + 0.75 * 0.5,
        "b": 0.25 * 0.5,
    }
    assert [r.source for r in results] == ["c", "a", "b"]
    for r in results:
        assert r.score == pytest.approx(expected[r.source])


@pytest.mark.parametrize("search_type", [SearchType.HYBRID, SearchType.LEXICAL])
async def test_hits_are_parsed_off_the_event_loop(
    retriever, config, mocker, search_type
) -> None:
    # Regression (rv26 perf low): the parse validates each hit's id lists
    # (a hub's thousands of text_unit_ids), about 32 ms of every local query
    # on the event loop.
    prefix = config.indexing.opensearch.text_units_index_prefix
    client = _Client({prefix: [("a", 9.0), ("b", 5.0)]}, {prefix: [("a", 0.9)]})
    object.__setattr__(retriever, "_opensearch_client", client)
    mocker.patch.object(
        OpenSearchRetriever, "_get_query_vector", mocker.AsyncMock(return_value=[0.1])
    )
    mocker.patch.object(OpenSearchRetriever, "_check_embedding_settings")
    retriever._unit_kind_mapped.add(retriever._get_name(prefix, None))
    threads: list[str] = []
    parse = OpenSearchRetriever._parse_hit

    def recording(self: OpenSearchRetriever, hit: dict[str, Any]) -> Any:
        threads.append(threading.current_thread().name)
        return parse(self, hit)

    mocker.patch.object(OpenSearchRetriever, "_parse_hit", recording)
    # The parse (and the hybrid fusion) runs on the CPU pool while every
    # default-executor thread is in a blocking call: ``asyncio.to_thread``
    # would queue it behind them and time out here.
    async with saturated_default_executor():
        results = await asyncio.wait_for(
            retriever.aretrieve(
                SearchQuery(
                    query="x", top_k=2, index_prefixes=[prefix], search_type=search_type
                )
            ),
            5,
        )
    assert results and threads
    assert all(name.startswith(CPU_THREAD_PREFIX) for name in threads)


async def test_hybrid_ranking_does_not_depend_on_the_hits_asked_for(
    retriever, config, mocker
) -> None:
    # Min-max over only the returned window made the fused order depend on
    # size: at size 2 the lexical range is 9..8, so b's lexical 8 counts as
    # nothing and its strong vector score does not lift it above a.
    prefix = config.indexing.opensearch.text_units_index_prefix
    lexical = [("a", 9.0), ("b", 8.0)] + [(f"x{i}", 1.0) for i in range(60)]
    vector = [("a", 0.90), ("b", 0.89)] + [(f"x{i}", 0.10) for i in range(60)]
    client = _Client({prefix: lexical}, {prefix: vector})
    object.__setattr__(retriever, "_opensearch_client", client)
    mocker.patch.object(
        OpenSearchRetriever, "_get_query_vector", mocker.AsyncMock(return_value=[0.1])
    )
    mocker.patch.object(OpenSearchRetriever, "_check_embedding_settings")

    async def scores(top_k: int) -> dict[str, float]:
        results = await retriever.aretrieve(
            SearchQuery(query="x", top_k=top_k, index_prefixes=[prefix])
        )
        return {r.source: r.score for r in results}

    narrow, wide = await scores(2), await scores(40)
    assert list(narrow) == list(wide)[:2]
    for source, score in narrow.items():
        assert score == pytest.approx(wide[source])


@pytest.mark.parametrize(
    ("search_type", "filters", "probed"),
    [
        # No document has the attribute: the probe discards the searches.
        (SearchType.HYBRID, {"attr_category": "a"}, True),
        (SearchType.VECTOR, {"attributes.filters.category": "a"}, True),
        # A lexical filter on an unmapped field matches nothing, unprobed.
        (SearchType.LEXICAL, {"attr_category": "a"}, False),
        # Declared fields are always mapped: no probe.
        (SearchType.HYBRID, {"rank": {"gte": 1}}, False),
    ],
)
async def test_attribute_filter_probe_runs_alongside_the_searches(
    retriever, config, mocker, search_type, filters, probed
) -> None:
    # OpenSearch 2.13 rejects a kNN filter on a field the index does not map
    # (attr_* on community reports), which failed the whole query. The probe
    # ran before the searches, adding a round trip to every filtered query.
    prefix = config.indexing.opensearch.community_reports_index_prefix

    class _NoAttributes(_Client):
        in_flight_at_probe = 0

        async def asearch(self, **request) -> dict:
            body = request["body"]
            if body.get("_source") is False:
                self.requests.append(request)
                await asyncio.sleep(0)  # the searches start meanwhile
                self.in_flight_at_probe = len(self.requests) - 1
                return {"hits": {"hits": []}}
            if "knn" in str(body["query"]) and "attr" in str(body["query"]):
                self.requests.append(request)
                raise StoreRequestRejectedError("status=400", reason="Rewrite first")
            return await super().asearch(**request)

    client = _NoAttributes({prefix: [("cr1", 1.0)]})
    object.__setattr__(retriever, "_opensearch_client", client)
    vector = None if search_type == SearchType.LEXICAL else [0.1]
    mocker.patch.object(
        OpenSearchRetriever, "_get_query_vector", mocker.AsyncMock(return_value=vector)
    )
    mocker.patch.object(OpenSearchRetriever, "_check_embedding_settings")
    results = await retriever.aretrieve(
        SearchQuery(
            query="x",
            search_type=search_type,
            index_prefixes=[prefix],
            filters=filters,
        )
    )
    searches = 1 if search_type != SearchType.HYBRID else 2
    assert any(body.get("_source") is False for body in client.bodies) == probed
    if probed:
        assert results == []
        assert client.in_flight_at_probe == searches
    else:
        assert len(client.requests) == searches


class _SourceKindsClient(_Client):
    """``_Client`` over an index whose documents hold no ``source_kinds``
    (``seeded``: some do); unmapped, OpenSearch 2.13 refuses a kNN filter on
    the field (a 400, "Rewrite first")."""

    def __init__(self, hits: dict[str, list[tuple[str, float]]], *, seeded: bool):
        super().__init__(hits)
        self.seeded = seeded

    async def asearch(self, **request) -> dict:
        body = request["body"]
        query = str(body["query"])
        if body.get("_source") is False:
            self.requests.append(request)
            if "exists" in query and "must_not" not in query:
                hits = [{"_id": "e1"}] if self.seeded else []
                return {"hits": {"hits": hits}}
            # The attribute probe: a seed_graph term matches nothing here.
            matched = self.seeded or "seed_graph" not in query
            return {"hits": {"hits": [{"_id": "e1"}] if matched else []}}
        if not self.seeded and "knn" in query and "source_kinds" in query:
            self.requests.append(request)
            raise StoreRequestRejectedError("status=400", reason="Rewrite first")
        return await super().asearch(**request)


@pytest.mark.parametrize("search_type", [SearchType.HYBRID, SearchType.VECTOR])
@pytest.mark.parametrize(
    ("value", "seeded", "filtered", "found"),
    [
        # No document holds the field (an index built before it was
        # mapped): document evidence is every document's, so the filter is
        # dropped and the kNN search is not refused.
        ("document", False, False, True),
        (["document", "seed_graph"], False, False, True),
        # Some do: the filter stays.
        ("document", True, True, True),
        # seed_graph on such an index matches nothing (the attribute probe).
        ("seed_graph", False, True, False),
    ],
)
async def test_a_document_source_kinds_filter_on_an_index_without_the_field(
    retriever, config, mocker, search_type, value, seeded, filtered, found
) -> None:
    prefix = config.indexing.opensearch.entities_index_prefix
    client = _SourceKindsClient({prefix: [("e1", 1.0)]}, seeded=seeded)
    object.__setattr__(retriever, "_opensearch_client", client)
    mocker.patch.object(
        OpenSearchRetriever, "_get_query_vector", mocker.AsyncMock(return_value=[0.1])
    )
    mocker.patch.object(OpenSearchRetriever, "_check_embedding_settings")
    results = await retriever.aretrieve(
        SearchQuery(
            query="x",
            search_type=search_type,
            index_prefixes=[prefix],
            filters={"source_kinds": value},
        )
    )
    assert bool(results) == found
    searches = [b for b in client.bodies if b.get("_source") is not False]
    if found:
        assert searches
        assert all(("source_kinds" in str(b["query"])) == filtered for b in searches)


class _FailedFieldProbeClient(_SourceKindsClient):
    """``_SourceKindsClient`` over a seeded index whose ``source_kinds``
    probe fails (a transient error)."""

    async def asearch(self, **request) -> dict:
        query = str(request["body"]["query"])
        if "exists" in query and "must_not" not in query:
            self.requests.append(request)
            raise RuntimeError("connection reset")
        return await super().asearch(**request)


@pytest.mark.parametrize("search_type", [SearchType.HYBRID, SearchType.VECTOR])
async def test_a_failed_source_kinds_probe_keeps_the_filter(
    retriever, config, mocker, search_type
) -> None:
    # Unknown whether the index holds the field: the filter stays (dropped,
    # seed-only items would match document evidence).
    prefix = config.indexing.opensearch.entities_index_prefix
    client = _FailedFieldProbeClient({prefix: [("e1", 1.0)]}, seeded=True)
    object.__setattr__(retriever, "_opensearch_client", client)
    mocker.patch.object(
        OpenSearchRetriever, "_get_query_vector", mocker.AsyncMock(return_value=[0.1])
    )
    mocker.patch.object(OpenSearchRetriever, "_check_embedding_settings")
    await retriever.aretrieve(
        SearchQuery(
            query="x",
            search_type=search_type,
            index_prefixes=[prefix],
            filters={"source_kinds": "document"},
        )
    )
    searches = [b for b in client.bodies if b.get("_source") is not False]
    assert searches
    assert all("source_kinds" in str(b["query"]) for b in searches)


async def test_a_lexical_source_kinds_filter_is_not_probed_for_the_field(
    retriever, config, mocker
) -> None:
    # A lexical filter on an unmapped field is no error: sent as given.
    prefix = config.indexing.opensearch.entities_index_prefix
    client = _SourceKindsClient({prefix: [("e1", 1.0)]}, seeded=False)
    object.__setattr__(retriever, "_opensearch_client", client)
    results = await retriever.aretrieve(
        SearchQuery(
            query="x",
            search_type=SearchType.LEXICAL,
            index_prefixes=[prefix],
            filters={"source_kinds": "document"},
        )
    )
    assert [r.source for r in results] == ["e1"]
    assert all(b.get("_source") is not False for b in client.bodies)
    assert all("source_kinds" in str(b["query"]) for b in client.bodies)


async def test_an_attribute_probe_is_reused_by_the_next_sub_search(
    retriever, config, mocker
) -> None:
    # The sub-searches of one query (DRIFT's follow-ups) probed the same
    # index with the same filters, one request each.
    prefix = config.indexing.opensearch.community_reports_index_prefix

    class _Counting(_Client):
        probes = 0

        async def asearch(self, **request) -> dict:
            if request["body"].get("_source") is False:
                self.probes += 1
                return {"hits": {"hits": [{"_id": "cr1"}]}}
            return await super().asearch(**request)

    client = _Counting({prefix: [("cr1", 1.0)]})
    object.__setattr__(retriever, "_opensearch_client", client)
    mocker.patch.object(
        OpenSearchRetriever, "_get_query_vector", mocker.AsyncMock(return_value=[0.1])
    )
    mocker.patch.object(OpenSearchRetriever, "_check_embedding_settings")

    async def search(text: str) -> None:
        await retriever.aretrieve(
            SearchQuery(
                query=text,
                search_type=SearchType.VECTOR,
                index_prefixes=[prefix],
                filters={"attr_category": "a"},
            )
        )

    with query_scope():
        for text in ("first", "second", "third"):
            await search(text)
    assert client.probes == 1
    # Regression: a 30 s cache keyed by alias answered the next query with
    # the empty outcome from before an ingestion; each query probes afresh.
    with query_scope():
        await search("next query")
    await search("no query scope")
    assert client.probes == 3


async def test_concurrent_identical_probes_share_one_request(
    retriever, config, mocker
) -> None:
    prefix = config.indexing.opensearch.community_reports_index_prefix

    class _Slow(_Client):
        probes = 0

        async def asearch(self, **request) -> dict:
            if request["body"].get("_source") is False:
                self.probes += 1
                await asyncio.sleep(0.01)
                return {"hits": {"hits": [{"_id": "cr1"}]}}
            return await super().asearch(**request)

    client = _Slow({prefix: [("cr1", 1.0)]})
    object.__setattr__(retriever, "_opensearch_client", client)
    mocker.patch.object(
        OpenSearchRetriever, "_get_query_vector", mocker.AsyncMock(return_value=[0.1])
    )
    mocker.patch.object(OpenSearchRetriever, "_check_embedding_settings")

    async def search(text: str) -> list:
        return await retriever.aretrieve(
            SearchQuery(
                query=text,
                search_type=SearchType.VECTOR,
                index_prefixes=[prefix],
                filters={"attr_category": "a"},
            )
        )

    with query_scope():
        results = await asyncio.gather(*(search(f"q{i}") for i in range(4)))
    assert client.probes == 1
    assert all(results)


async def test_a_probe_waiter_shares_a_failure_and_survives_a_cancelled_owner(
    retriever,
) -> None:
    alias = "reports-default"
    probe = {"size": 1, "query": {"match_all": {}}, "_source": False}
    calls: list[str] = []
    release = asyncio.Event()

    async def search(alias_: str, body: dict) -> Any:
        calls.append(alias_)
        await release.wait()
        return failure if len(calls) == 1 else [{"_id": "cr1"}]

    failure = RuntimeError("probe failed")
    object.__setattr__(retriever, "_search", search)
    with query_scope():
        owner = asyncio.ensure_future(retriever._probe(alias, probe))
        await asyncio.sleep(0)
        waiter = asyncio.ensure_future(retriever._probe(alias, probe))
        await asyncio.sleep(0)
        release.set()
        # The waiter gets the owner's failure, not a silent "no match".
        assert await owner is failure
        assert await waiter is failure
    release.clear()
    calls.clear()
    with query_scope():
        owner = asyncio.ensure_future(retriever._probe(alias, probe))
        await asyncio.sleep(0)
        waiter = asyncio.ensure_future(retriever._probe(alias, probe))
        await asyncio.sleep(0)
        owner.cancel()
        await asyncio.sleep(0)
        release.set()
        # A cancelled owner does not cancel the waiter: it probes itself.
        assert await waiter
        assert len(calls) == 2


async def test_a_failed_probe_is_asked_again(retriever, config, mocker) -> None:
    prefix = config.indexing.opensearch.community_reports_index_prefix

    class _Blip(_Client):
        probes = 0

        async def asearch(self, **request) -> dict:
            if request["body"].get("_source") is False:
                self.probes += 1
                if self.probes == 1:
                    raise RuntimeError("transient blip")
                return {"hits": {"hits": [{"_id": "cr1"}]}}
            return await super().asearch(**request)

    client = _Blip({prefix: [("cr1", 1.0)]})
    object.__setattr__(retriever, "_opensearch_client", client)
    mocker.patch.object(
        OpenSearchRetriever, "_get_query_vector", mocker.AsyncMock(return_value=[0.1])
    )
    mocker.patch.object(OpenSearchRetriever, "_check_embedding_settings")

    async def search(text: str) -> list:
        return await retriever.aretrieve(
            SearchQuery(
                query=text,
                search_type=SearchType.VECTOR,
                index_prefixes=[prefix],
                filters={"attr_category": "a"},
            )
        )

    with query_scope():
        await search("first")
        second = await search("second")
    assert client.probes == 2
    assert [r.source for r in second] == ["cr1"]


async def test_a_cancelled_probe_waiter_leaves_the_probe_in_flight(retriever) -> None:
    alias = "reports-default"
    probe = {"size": 1, "query": {"match_all": {}}, "_source": False}
    release = asyncio.Event()
    calls: list[str] = []

    async def search(alias_: str, body: dict) -> Any:
        calls.append(alias_)
        await release.wait()
        return [{"_id": "cr1"}]

    object.__setattr__(retriever, "_search", search)
    with query_scope():
        owner = asyncio.ensure_future(retriever._probe(alias, probe))
        await asyncio.sleep(0)
        waiter = asyncio.ensure_future(retriever._probe(alias, probe))
        other = asyncio.ensure_future(retriever._probe(alias, probe))
        await asyncio.sleep(0)
        waiter.cancel()  # shielded: the shared probe goes on
        await asyncio.sleep(0)
        release.set()
        assert await owner == [{"_id": "cr1"}]
        assert await other == [{"_id": "cr1"}]  # the probe's one hit, shared
        with pytest.raises(asyncio.CancelledError):
            await waiter
    assert len(calls) == 1


async def test_index_sweep_takes_each_index_in_turn(retriever, config, mocker) -> None:
    # Raw scores of two indices do not compare (here the entity index's sum of
    # two kNN scores tops every text hit); the sweep keeps each index's best.
    o = config.indexing.opensearch
    client = _Client(
        {
            o.text_units_index_prefix: [("t0", 0.9), ("t1", 0.8), ("t2", 0.7)],
            o.entities_index_prefix: [("e0", 1.9), ("e1", 1.8), ("e2", 1.7)],
        }
    )
    object.__setattr__(retriever, "_opensearch_client", client)
    mocker.patch.object(
        OpenSearchRetriever, "_get_query_vector", mocker.AsyncMock(return_value=None)
    )
    results = await retriever.aretrieve(
        SearchQuery(
            query="x",
            search_type=SearchType.LEXICAL,
            top_k=4,
            index_prefixes=[o.text_units_index_prefix, o.entities_index_prefix],
        )
    )
    assert [r.source for r in results] == ["t0", "e0", "t1", "e1"]


def test_text_less_search_sorts_by_importance(retriever, config) -> None:
    o = config.indexing.opensearch
    browse = SearchQuery(
        query="", search_type=SearchType.LEXICAL, filters={"source_id": ["e1"]}
    )
    assert retriever._importance_sort(
        o.relationships_index_prefix, browse, SearchType.LEXICAL
    ) == [
        {"rank": {"order": "desc"}},
        {"weight": {"order": "desc"}},
        {"id": {"order": "asc"}},
    ]
    (body,) = _bodies(retriever, browse, sort=[{"rank": {"order": "desc"}}])
    assert body["sort"] == [{"rank": {"order": "desc"}}]
    assert body["track_scores"] is True
    # Not for a search with text, a fetch by id or an index without rank.
    by_id = SearchQuery(query="", filters={"id": ["r1"]})
    for prefix, query in (
        (o.relationships_index_prefix, SearchQuery(query="supplies")),
        (o.relationships_index_prefix, by_id),
        (o.text_units_index_prefix, browse),
    ):
        assert retriever._importance_sort(prefix, query, SearchType.LEXICAL) is None


# --------------------------------------------------------------------------- #
# _parse_hit -> RetrievalResult + section typing
# --------------------------------------------------------------------------- #


def test_parse_hit_basic(retriever) -> None:
    hit = {
        "_index": "graphrag-entities-default-1",
        "_id": "doc1",
        "_score": 1.5,
        "_source": {"id": "e1", "name": "Alice", "description": "researcher"},
    }
    result = retriever._parse_hit(hit)
    assert result.source == "e1"
    assert result.score == 1.5
    assert result.retriever_type == SectionType.ENTITY.value
    assert result.metadata["_search_index"] == "graphrag-entities-default-1"
    assert result.content == "Entity: Alice\nDescription: researcher"
    assert "Type:" not in result.content  # none stored


def test_parse_hit_renders_the_entity_type(retriever) -> None:
    # A relationship shows its type in the arrow and a claim in its line; an
    # entity's was left out, though the extraction types every entity.
    source = {"id": "e1", "name": "Alice", "type": "PERSON", "description": "d"}
    hit = {"_index": "graphrag-entities-default-1", "_id": "e1", "_source": source}
    content = retriever._parse_hit(hit).content
    assert content == "Entity: Alice\nType: PERSON\nDescription: d"
    relationship = {
        "id": "r1",
        "source_name": "Alice",
        "target_name": "Acme",
        "type": "WORKS_AT",
        "description": "d",
    }
    hit = {"_index": "graphrag-relationships-default-1", "_source": relationship}
    assert "Type:" not in retriever._parse_hit(hit).content


def test_searches_exclude_embedding_fields(retriever) -> None:
    # Vectors are only needed server-side for kNN scoring; the response must not
    # ship them back (community reports alone carry three per hit).
    for body in _bodies(retriever, SearchQuery(query="x"), [0.1]):
        assert body["_source"] == {"excludes": ["*_embedding"]}


def test_parse_hit_drops_embedding_fields_from_metadata(retriever) -> None:
    # Defensive: even if the cluster/client returns vectors anyway, they never
    # reach RetrievalResult.metadata (and from there the reported sources).
    hit = {
        "_index": "graphrag-community-reports-default-1",
        "_id": "r1",
        "_score": 0.7,
        "_source": {
            "id": "r1",
            "name": "Vendor network",
            "summary": "Vendor supplies Buyer.",
            "full_content": "Vendor supplies Buyer with parts.",
            "name_embedding": [0.1, 0.2],
            "summary_embedding": [0.3, 0.4],
            "full_content_embedding": [0.5, 0.6],
            "document_ids": ["doc-1"],
        },
    }
    result = retriever._parse_hit(hit)
    assert not [k for k in result.metadata if k.endswith("_embedding")]
    assert result.metadata["document_ids"] == ["doc-1"]
    assert result.metadata["summary"] == "Vendor supplies Buyer."


def test_parse_hit_falls_back_to_underscore_id(retriever) -> None:
    hit = {"_index": "graphrag-text-units-default", "_id": "x9", "_source": {}}
    result = retriever._parse_hit(hit)
    assert result.source == "x9"


def test_determine_section_type_per_index(retriever, config) -> None:
    o = config.indexing.opensearch
    assert (
        retriever._determine_section_type(f"{o.text_units_index_prefix}-default")
        == SectionType.TEXT
    )
    assert (
        retriever._determine_section_type(f"{o.entities_index_prefix}-default")
        == SectionType.ENTITY
    )
    assert (
        retriever._determine_section_type(f"{o.relationships_index_prefix}-default")
        == SectionType.RELATIONSHIP
    )
    assert (
        retriever._determine_section_type(f"{o.claims_index_prefix}-default")
        == SectionType.CLAIM
    )
    assert (
        retriever._determine_section_type(f"{o.community_reports_index_prefix}-default")
        == SectionType.COMMUNITY
    )
    assert retriever._determine_section_type("unknown-index") == SectionType.GENERAL


# --------------------------------------------------------------------------- #
# _extract_content
# --------------------------------------------------------------------------- #


def test_extract_content_dedups_parts(retriever) -> None:
    content = retriever._extract_content(
        {"name": "Alice", "description": "researcher", "summary": "a summary"}
    )
    assert "Title: Alice" in content
    assert "Description: researcher" in content
    assert "Summary: a summary" in content


def test_extract_content_report_is_its_full_content_once(retriever) -> None:
    # full_content already opens with the title and summary; repeating them
    # spent the budget twice and DRIFT's character cut kept only the repeats.
    full = "# Vendor network\n\nVendor supplies Buyer.\n\n## Parts\nWeekly."
    content = retriever._extract_content(
        {
            "name": "Vendor network",
            "summary": "Vendor supplies Buyer.",
            "full_content": full,
        }
    )
    assert content == full


def test_extract_content_translated_suppresses_raw_text(retriever, config) -> None:
    lang = config.processing.translation.target_language.value
    content = retriever._extract_content(
        {f"translated_text_{lang}": "translated", "text": "raw"}
    )
    # When a translation exists, the raw `text` is not also appended.
    assert "translated" in content
    assert "raw" not in content


def test_extract_content_uses_raw_text_when_no_translation(retriever) -> None:
    content = retriever._extract_content({"text": "raw body"})
    assert "raw body" in content


# Relationship hits must name their endpoints, mirroring
# upstream LightRAG's `{"entity1", "entity2", "description"}` relations_context.
# Without the names a relationship line is unresolvable text, and widening the
# relationship stream to upstream's top_k=40 then multiplies noise instead of
# signal.


def test_extract_content_names_relationship_endpoints(retriever) -> None:
    content = retriever._extract_content(
        {
            "source_name": "erik erikson",
            "target_name": "joan erikson",
            "type": "spouse",
            "description": "Marriage relationship",
        }
    )
    assert "Relationship: erik erikson -[spouse]-> joan erikson" in content
    assert "Description: Marriage relationship" in content


def test_extract_content_relationship_without_a_type_still_names_endpoints(
    retriever,
) -> None:
    content = retriever._extract_content(
        {"source_name": "a", "target_name": "b", "description": "d"}
    )
    assert "Relationship: a -> b" in content


def test_extract_content_relationship_with_one_missing_endpoint(retriever) -> None:
    # A half-populated edge is still more useful named than anonymous.
    content = retriever._extract_content({"source_name": "a", "description": "d"})
    assert "Relationship: a -> unknown" in content


def test_extract_content_names_a_claims_subject_object_and_status(retriever) -> None:
    # Rendered as its description alone, a FALSE claim read as a fact.
    content = retriever._extract_content(
        {
            "subject_name": "Vendor",
            "object_name": "Buyer",
            "type": "breach of contract",
            "status": "FALSE",
            "description": "Vendor breached the supply contract",
        }
    )
    assert content.splitlines()[0] == (
        "Claim: Vendor -[breach of contract]-> Buyer (FALSE)"
    )
    assert "Description: Vendor breached the supply contract" in content


@pytest.mark.parametrize(
    ("dates", "line"),
    [
        (("2024-01-01", "2024-01-31"), "(FALSE, 2024-01-01–2024-01-31)"),
        (("2024-01-01", "UNKNOWN"), "(FALSE, 2024-01-01–)"),
        (("", "2024-01-31"), "(FALSE, –2024-01-31)"),
        (("unknown", None), "(FALSE)"),
    ],
)
def test_extract_content_names_a_claims_known_dates(
    retriever, dates: tuple, line: str
) -> None:
    # Claims of one subject, object and type with other dates are other
    # claims (their ids differ), but read alike without the dates.
    content = retriever._extract_content(
        {
            "subject_name": "Vendor",
            "object_name": "Buyer",
            "type": "delivery",
            "status": "FALSE",
            "start_date": dates[0],
            "end_date": dates[1],
        }
    )
    assert content.splitlines()[0] == f"Claim: Vendor -[delivery]-> Buyer {line}"


def test_extract_content_claim_with_a_literal_object_and_no_status(retriever) -> None:
    content = retriever._extract_content(
        {"subject_name": "Vendor", "object_name": "2024-01-31", "description": "d"}
    )
    assert "Claim: Vendor -> 2024-01-31" in content


def test_extract_content_non_relationship_hit_gets_no_relationship_line(
    retriever,
) -> None:
    content = retriever._extract_content({"name": "Alice", "description": "researcher"})
    assert "Relationship:" not in content


class _CountingEmbedder:
    def __init__(self) -> None:
        self.calls: list[str] = []

    async def aembed_query(self, text: str) -> list[float]:
        self.calls.append(text)
        return [float(len(text)), 1.0]


async def test_query_embeddings_are_cached_per_text(retriever) -> None:
    # Local search embeds the same entity-focus text for several indices; it
    # must hit the embedding model once.

    from unified_kg_rag.domain.models import SearchType

    embedder = _CountingEmbedder()
    object.__setattr__(retriever, "_embedding_model", embedder)
    object.__setattr__(retriever, "_query_embedding_cache", OrderedDict())
    object.__setattr__(retriever, "_pending_embeddings", {})

    fields = ["text_embedding"]
    first = await retriever._get_query_vector("Vendor Buyer", SearchType.HYBRID, fields)
    again = await retriever._get_query_vector("Vendor Buyer", SearchType.VECTOR, fields)
    other = await retriever._get_query_vector("Invoice", SearchType.HYBRID, fields)

    assert first == again
    assert other != first
    assert embedder.calls == ["Vendor Buyer", "Invoice"]


async def test_concurrent_sub_queries_share_one_embedding_call(retriever) -> None:
    # Sub-queries of one search run concurrently: all but the first used to
    # miss the cache (filled only after the await) and embed again.
    import asyncio

    from unified_kg_rag.domain.models import SearchType

    class _SlowEmbedder(_CountingEmbedder):
        async def aembed_query(self, text: str) -> list[float]:
            await asyncio.sleep(0.01)
            return await super().aembed_query(text)

    embedder = _SlowEmbedder()
    object.__setattr__(retriever, "_embedding_model", embedder)
    object.__setattr__(retriever, "_query_embedding_cache", OrderedDict())
    object.__setattr__(retriever, "_pending_embeddings", {})

    fields = ["text_embedding"]
    vectors = await asyncio.gather(
        *(
            retriever._get_query_vector("Vendor", SearchType.HYBRID, fields)
            for _ in range(4)
        )
    )

    assert embedder.calls == ["Vendor"]
    assert all(v == vectors[0] for v in vectors)
    assert retriever._pending_embeddings == {}


async def test_failed_embedding_with_every_waiter_cancelled_is_not_logged(
    retriever,
) -> None:
    # The shared call is shielded, so cancelling its only waiter leaves it
    # running; its failure then had no one to retrieve it and asyncio logged
    # "Task exception was never retrieved" when the task was collected.
    import asyncio
    import gc

    from unified_kg_rag.domain.models import SearchType

    started = asyncio.Event()

    class _FailingEmbedder:
        async def aembed_query(self, text: str) -> list[float]:
            started.set()
            await asyncio.sleep(0.01)
            raise RuntimeError("embedding failed")

    object.__setattr__(retriever, "_embedding_model", _FailingEmbedder())
    object.__setattr__(retriever, "_query_embedding_cache", OrderedDict())
    object.__setattr__(retriever, "_pending_embeddings", {})
    loop = asyncio.get_running_loop()
    reported: list[dict] = []
    previous = loop.get_exception_handler()
    loop.set_exception_handler(lambda _loop, context: reported.append(context))
    try:
        waiter = asyncio.ensure_future(
            retriever._get_query_vector("Vendor", SearchType.VECTOR, ["v"])
        )
        await started.wait()
        shared = retriever._pending_embeddings["Vendor"]
        waiter.cancel()
        with pytest.raises(asyncio.CancelledError):
            await waiter
        # asyncio.wait does not retrieve the shared call's exception, so the
        # retriever's own settle callback stays the only thing that could.
        await asyncio.wait([shared])
        assert retriever._pending_embeddings == {}
        del waiter, shared
        gc.collect()
        await asyncio.sleep(0)
    finally:
        loop.set_exception_handler(previous)

    assert reported == []


class _Unavailable(Exception):
    """An HTTP 503 from the embedding model."""

    status_code = 503


class _ThrottledEmbedder:
    """An embedding model answering after ``refusals`` HTTP 503s, retried
    by the package's transient retry; each attempt is a request sent."""

    def __init__(self, refusals: int) -> None:
        self.refusals = refusals
        self.requests = 0
        self.refused = asyncio.Event()

    async def aembed_query(self, text: str) -> list[float]:
        from unified_kg_rag.adapters.llm.retry import (
            acall_with_transient_retry,
            looks_transient,
        )
        from unified_kg_rag.domain.models.config import RetryPolicy

        async def attempt() -> list[float]:
            from unified_kg_rag.shared import usage

            self.requests += 1
            usage.record_request("embedding", "embedder")
            if self.requests <= self.refusals:
                self.refused.set()
                raise _Unavailable("Service Unavailable")
            return [float(len(text)), 1.0]

        return await acall_with_transient_retry(
            attempt,
            is_transient=looks_transient,
            operation="embed:embedder",
            policy=RetryPolicy(max_attempts=10, base_delay_seconds=0.05, jitter="none"),
        )


async def test_a_shared_query_embedding_is_bounded_by_no_one_callers_deadline(
    retriever,
) -> None:
    """Query A, with a short deadline, starts the query embedding; query B,
    with a long one, waits for it. The model answers 503 past A's deadline:
    the call goes on retrying for B (its deadline is the latest of its
    waiters'), B gets the vector, and the requests it sent are counted once
    between the two queries' meters, the ones sent after A gave up in B's."""
    import time

    from unified_kg_rag.adapters.llm.retry import retry_deadline
    from unified_kg_rag.domain.models import SearchType
    from unified_kg_rag.shared import usage

    embedder = _ThrottledEmbedder(refusals=4)
    object.__setattr__(retriever, "_embedding_model", embedder)
    object.__setattr__(retriever, "_query_embedding_cache", OrderedDict())
    object.__setattr__(retriever, "_pending_embeddings", {})
    meters: dict[str, usage.UsageMeter] = {}

    async def query(name: str, seconds: float) -> list[float] | None:
        with usage.usage_scope() as meter, retry_deadline(time.monotonic() + seconds):
            meters[name] = meter
            async with asyncio.timeout(seconds):
                return await retriever._get_query_vector(
                    "Vendor", SearchType.VECTOR, ["v"]
                )

    a = asyncio.ensure_future(query("A", 0.08))
    await embedder.refused.wait()
    b = asyncio.ensure_future(query("B", 30.0))
    with pytest.raises(TimeoutError):
        await a
    sent_by_a = meters["A"].total.sent_requests
    async with asyncio.timeout(30):
        assert await b == [6.0, 1.0]
    assert embedder.requests == 5
    assert meters["A"].total.sent_requests == sent_by_a  # none after it left
    assert sent_by_a + meters["B"].total.sent_requests == embedder.requests
    assert meters["B"].total.sent_requests > 0


async def test_query_embedding_cache_is_bounded(retriever, monkeypatch) -> None:

    from unified_kg_rag.domain.models import SearchType

    embedder = _CountingEmbedder()
    object.__setattr__(retriever, "_embedding_model", embedder)
    object.__setattr__(retriever, "_query_embedding_cache", OrderedDict())
    object.__setattr__(retriever, "_pending_embeddings", {})
    monkeypatch.setattr(OpenSearchRetriever, "QUERY_EMBEDDING_CACHE_SIZE", 2)

    fields = ["text_embedding"]
    for text in ["a", "b", "a", "c"]:  # "a" refreshed, so "b" is evicted
        await retriever._get_query_vector(text, SearchType.VECTOR, fields)
    await retriever._get_query_vector("a", SearchType.VECTOR, fields)
    await retriever._get_query_vector("b", SearchType.VECTOR, fields)

    assert embedder.calls == ["a", "b", "c", "b"]
    assert len(retriever._query_embedding_cache) == 2


@pytest.mark.parametrize("key", ["max_result_window", "index.max_result_window"])
def test_index_setting_reads_either_spelling(key) -> None:
    from unified_kg_rag.adapters.storage.filter_schema import index_setting

    assert index_setting({key: "500"}, "max_result_window", 10000) == 500
    assert index_setting({}, "max_result_window", 10000) == 10000


async def test_has_index_says_yes_no_or_cannot_tell(retriever, config) -> None:
    # Asked by the filtered expansion before it falls back to the graph walk:
    # a missing index is False, an unexpected error "cannot tell" (None, so
    # the caller keeps its path), a store that cannot be reached fails.
    from unified_kg_rag.shared.exceptions import StoreConnectionError

    asked: list[str] = []
    answers: list[Any] = [1, 0, RuntimeError("odd"), StoreConnectionError("down")]

    class _Client:
        async def aindex_exists(self, name: str) -> Any:
            asked.append(name)
            answer = answers.pop(0)
            if isinstance(answer, Exception):
                raise answer
            return answer

    object.__setattr__(retriever, "_opensearch_client", _Client())
    prefix = config.indexing.opensearch.relationships_index_prefix
    assert await retriever.ahas_index(prefix, "s1") is True
    assert await retriever.ahas_index(prefix, "s1") is False
    assert await retriever.ahas_index(prefix, "s1") is None
    with pytest.raises(StoreConnectionError):
        await retriever.ahas_index(prefix, "s1")
    assert len(set(asked)) == 1 and prefix in asked[0] and "s1" in asked[0]


# --------------------------------------------------------------------------- #
# live index limits
# --------------------------------------------------------------------------- #


class _SettingsClient:
    """Answers settings reads after a pause, counting them."""

    def __init__(self, error: Exception | None = None) -> None:
        self.reads = 0
        self.error = error

    async def aget_index_settings(self, index: str) -> dict[str, dict[str, Any]]:
        self.reads += 1
        await asyncio.sleep(0.01)
        if self.error is not None:
            raise self.error
        return {"idx-1": {"index.max_result_window": "500"}}


async def test_concurrent_first_searches_read_the_settings_once(retriever) -> None:
    # Regression: each concurrent first search read _settings (a DRIFT
    # query's first fan-out: 21-29 reads of one alias).
    client = _SettingsClient()
    object.__setattr__(retriever, "_opensearch_client", client)
    found = await asyncio.gather(*(retriever._limits("alias") for _ in range(50)))
    assert client.reads == 1
    assert {limits.max_result_window for limits in found} == {500}
    # The read is kept: the next search reads none.
    assert list(retriever._index_limits) == ["alias"]
    assert await retriever._limits("alias") == found[0] and client.reads == 1


async def test_a_missing_index_is_read_once(retriever) -> None:
    # Regression: a 404 was not kept, so every search of an index never
    # built read its settings again.
    from opensearchpy.exceptions import NotFoundError

    client = _SettingsClient(NotFoundError(404, "index_not_found_exception", {}))
    object.__setattr__(retriever, "_opensearch_client", client)
    for _ in range(5):
        assert await retriever._limits("alias") == retriever._configured_limits
    assert client.reads == 1

    # Any other failure is read again next time.
    client = _SettingsClient(RuntimeError("store hiccup"))
    object.__setattr__(retriever, "_opensearch_client", client)
    await retriever._limits("other")
    await retriever._limits("other")
    assert client.reads == 2


async def test_a_denied_settings_read_is_logged_once(retriever, caplog) -> None:
    # Regression: logged at DEBUG only, so a query role without
    # settings/get sized every search by the config with no trace.
    from unified_kg_rag.shared.exceptions import StoreAccessDeniedError

    client = _SettingsClient(StoreAccessDeniedError("status=403"))
    object.__setattr__(retriever, "_opensearch_client", client)
    caplog.set_level("WARNING")
    for alias in ("a", "b", "a"):
        assert await retriever._limits(alias) == retriever._configured_limits
    warnings = [r for r in caplog.records if "settings/get" in r.getMessage()]
    assert len(warnings) == 1 and client.reads == 2


async def test_an_unanswered_settings_read_fails_the_query(retriever) -> None:
    # A settings read OpenSearch never answered fails the query as an
    # unanswered search does, rather than sizing the searches by the config
    # (past a live window below it they fail with a 400). Nothing is kept,
    # and the callers waiting for the read ask for themselves.
    from unified_kg_rag.shared.exceptions import StoreTimeoutError

    client = _SettingsClient(StoreTimeoutError("read timed out"))
    object.__setattr__(retriever, "_opensearch_client", client)
    found = await asyncio.gather(
        *(retriever._limits("alias") for _ in range(3)), return_exceptions=True
    )
    assert all(isinstance(f, StoreTimeoutError) for f in found)
    assert "did not answer" in str(found[0])
    assert client.reads == 3 and retriever._index_limits == {}


class _IdIndex:
    """An index of ``ids`` under live settings, which (as OpenSearch) rejects a
    search asking more hits than its window or naming more terms than its
    ``max_terms_count``, and returns the named ids it holds."""

    def __init__(self, ids: list[str], window: int, terms: int) -> None:
        self.ids, self.window, self.terms = ids, window, terms
        self.named: list[int] = []
        self.accepted: list[dict[str, list[str]]] = []  # terms lists asked
        self.searches = 0
        self.error: Exception | None = None  # raised by every search

    async def aget_index_settings(self, index: str) -> dict[str, dict[str, Any]]:
        return {
            f"{index}-1": {
                "index.max_result_window": str(self.window),
                "index.max_terms_count": str(self.terms),
            }
        }

    async def asearch(self, index: str, body: dict[str, Any]) -> dict:
        lists: dict[str, list[str]] = {}

        def collect(node: Any) -> None:
            if isinstance(node, dict):
                if isinstance(node.get("terms"), dict):
                    lists.update(node["terms"])
                for child in node.values():
                    collect(child)
            elif isinstance(node, list):
                for child in node:
                    collect(child)

        collect(body["query"])
        named = lists.get("id", [])
        if body["size"] > self.window:
            raise StoreRequestRejectedError(
                "rejected", reason="Result window is too large"
            )
        self.searches += 1
        if self.error is not None:
            raise self.error
        sizes = [len(values) for values in lists.values()] or [0]
        if max(sizes) > self.terms:
            # OpenSearch 2.13's words.
            raise StoreRequestRejectedError(
                "rejected",
                reason=(
                    f"query_shard_exception: The number of terms [{max(sizes)}] "
                    "used in the Terms Query request has exceeded the allowed "
                    f"maximum of [{self.terms}]. This maximum can be set by "
                    "changing the [index.max_terms_count] index level setting."
                ),
            )
        self.named.append(len(named))
        self.accepted.append(lists)
        hits = [i for i in self.ids if i in set(named)][: body["size"]]
        return {
            "hits": {
                "hits": [
                    {"_index": f"{index}-1", "_id": i, "_score": 0.0, "_source": {}}
                    for i in hits
                ]
            }
        }


def _fetch_by_id(config: Config, ids: list[str]) -> SearchQuery:
    return SearchQuery(
        query="",
        search_type=SearchType.LEXICAL,
        top_k=len(ids),
        index_prefixes=[config.indexing.opensearch.text_units_index_prefix],
        filters={"id": ids},
    )


@pytest.mark.parametrize(("window", "terms"), [(100, 65536), (10000, 30), (20, 3)])
async def test_a_fetch_by_id_past_the_live_limits_returns_every_id(
    retriever, config, window: int, terms: int
) -> None:
    # Regression: past the live window a fetch by id returned the window's
    # worth (100 of 250), and past max_terms_count it failed the query; the
    # strategies cut their ids to one search's worth, so expansion kept 20%
    # (window 100 at top_k 100 x 5) or 6% (terms 3). The retriever now asks
    # in batches of IndexLimits.id_batch_size.
    ids = [f"t{n:03d}" for n in range(250)]
    index = _IdIndex(ids, window, terms)
    object.__setattr__(retriever, "_opensearch_client", index)
    hits = await retriever.aretrieve(_fetch_by_id(config, ids))
    assert sorted(str(h.source) for h in hits) == ids
    assert max(index.named) <= min(window, terms)


async def test_the_batches_of_one_search_respect_the_search_concurrency(
    retriever, config
) -> None:
    # Regression: every batch of a search went to the store at once (a
    # DRIFT query under a small max_terms_count peaked at ~4,000 requests).
    config.search.max_concurrency = 2

    class _Counting(_IdIndex):
        in_flight = peak = 0

        async def asearch(self, index: str, body: dict[str, Any]) -> dict:
            self.in_flight += 1
            self.peak = max(self.peak, self.in_flight)
            await asyncio.sleep(0.005)
            self.in_flight -= 1
            return await super().asearch(index, body)

    ids = [f"t{n:02d}" for n in range(30)]
    index = _Counting(ids, window=10000, terms=3)
    object.__setattr__(retriever, "_opensearch_client", index)
    hits = await retriever.aretrieve(_fetch_by_id(config, ids))
    assert sorted(str(h.source) for h in hits) == ids
    assert index.peak == 2


async def test_a_rejected_fetch_by_id_is_batched_by_the_limits_read_again(
    retriever, config
) -> None:
    # Regression: the retry after a rejection read the new limits but kept
    # the id list, so a max_terms_count lowered under a running retriever
    # (an index rebuilt) failed every first query with InvalidFilterError.
    ids = [f"t{n}" for n in range(10)]
    index = _IdIndex(ids, window=10000, terms=65536)
    object.__setattr__(retriever, "_opensearch_client", index)
    alias = retriever._get_name(
        config.indexing.opensearch.text_units_index_prefix, None
    )
    assert (await retriever._limits(alias)).max_terms_count == 65536
    index.terms, index.window = 3, 5  # rebuilt under smaller limits
    hits = await retriever.aretrieve(_fetch_by_id(config, ids))
    assert sorted(str(h.source) for h in hits) == ids
    assert sorted(index.named) == [1, 3, 3, 3]


async def test_concurrent_rejected_searches_share_one_settings_read(
    retriever, config, monkeypatch
) -> None:
    # Two searches rejected for the same index's limits: the first drops
    # the limits and reads them again; the second leaves that read in
    # flight alone and waits for it instead of starting another.
    reading_again, both_wait = asyncio.Event(), asyncio.Event()

    class _Counting(_IdIndex):
        reads = 0

        async def aget_index_settings(self, index: str) -> dict[str, dict[str, Any]]:
            self.reads += 1
            if self.reads == 2:
                reading_again.set()
                await asyncio.wait_for(both_wait.wait(), HANG_GUARD)
            return await super().aget_index_settings(index)

        asked = 0

        async def asearch(self, index: str, body: dict[str, Any]) -> dict:
            # The second search is refused once the first has dropped the
            # limits and is reading them again.
            self.asked += 1
            if self.asked == 2:
                await asyncio.wait_for(reading_again.wait(), HANG_GUARD)
            return await super().asearch(index, body)

    ids = [f"t{n}" for n in range(10)]
    index = _Counting(ids, window=10000, terms=65536)
    object.__setattr__(retriever, "_opensearch_client", index)
    alias = retriever._get_name(
        config.indexing.opensearch.text_units_index_prefix, None
    )
    await retriever._limits(alias)
    limits, asked_for = type(retriever)._limits, []

    async def noting(self: Any, name: str) -> Any:
        # Each search asks once, and again after its refusal: at the fourth,
        # both have dropped what they drop.
        asked_for.append(name)
        if len(asked_for) == 4:
            both_wait.set()
        return await limits(self, name)

    monkeypatch.setattr(type(retriever), "_limits", noting)
    index.window = 5  # rebuilt under a smaller window
    found = await asyncio.gather(
        *(retriever.aretrieve(_fetch_by_id(config, ids)) for _ in range(2))
    )
    assert all(sorted(str(h.source) for h in hits) == ids for hits in found)
    assert index.reads == 2


async def test_a_retry_splits_other_lists_by_max_terms_count_not_the_id_step(
    retriever, config
) -> None:
    # The id step is the smaller of the window and max_terms_count; a list
    # of endpoints narrows the hits rather than naming them, so it goes in
    # batches of max_terms_count, whatever the window.
    prefix = config.indexing.opensearch.relationships_index_prefix
    index = _IdIndex([], window=10000, terms=65536)
    object.__setattr__(retriever, "_opensearch_client", index)
    await retriever._limits(retriever._get_name(prefix, None))
    index.terms, index.window = 3, 2
    await retriever.aretrieve(
        SearchQuery(
            query="",
            search_type=SearchType.LEXICAL,
            top_k=2,
            index_prefixes=[prefix],
            filters={"source_id": ["a", "b", "c", "d", "e"]},
        )
    )
    assert sorted(len(lists["source_id"]) for lists in index.accepted) == [2, 3]


@pytest.mark.parametrize("limit_error", [True, False])
async def test_only_a_limits_rejection_is_asked_again_and_once(
    retriever, config, limit_error: bool
) -> None:
    # A rejection for the index's limits drops them and searches once more;
    # any other rejection, or a second one, fails the query.
    from unified_kg_rag.shared.exceptions import ConfigurationError

    index = _IdIndex(["t0"], window=10000, terms=65536)
    reason = "Result window is too large" if limit_error else "failed to parse"
    index.error = StoreRequestRejectedError("rejected", reason=reason)
    object.__setattr__(retriever, "_opensearch_client", index)
    with pytest.raises(ConfigurationError, match=reason):
        await retriever.aretrieve(_fetch_by_id(config, ["t0"]))
    assert index.searches == (2 if limit_error else 1)


async def test_internal_lists_are_sized_by_the_limits_read_again(
    retriever, config
) -> None:
    # Regression: the walk sizes its frontier batches and exclusion by the
    # limits it read; after a rejection the retry read the new ones but
    # kept the lists, so the first walk after a max_terms_count lowered
    # under a running retriever failed with InvalidFilterError. The retry
    # splits the frontier and keeps the exclusion's last values.
    prefix = config.indexing.opensearch.relationships_index_prefix
    index = _IdIndex([], window=10000, terms=65536)
    object.__setattr__(retriever, "_opensearch_client", index)
    alias = retriever._get_name(prefix, None)
    assert (await retriever._limits(alias)).max_terms_count == 65536
    index.terms = 2  # rebuilt under a smaller max_terms_count
    await retriever.aretrieve(
        SearchQuery(
            query="",
            search_type=SearchType.LEXICAL,
            top_k=5,
            index_prefixes=[prefix],
            filters={"source_id": ["a", "b", "c", "d", "e"]},
            exclude={"target_id": ["v1", "v2", "v3"]},
        )
    )
    assert sorted(index.accepted, key=lambda lists: lists["source_id"]) == [
        {"source_id": ["a", "b"], "target_id": ["v2", "v3"]},
        {"source_id": ["c", "d"], "target_id": ["v2", "v3"]},
        {"source_id": ["e"], "target_id": ["v2", "v3"]},
    ]


@pytest.mark.parametrize("fails", [False, True])
async def test_limits_dropped_during_their_read_leave_no_waiter_hanging(
    retriever, fails: bool
) -> None:
    # Regression: a rejected search dropped the entry of a read still in
    # flight; the read's own `del` then raised KeyError and its waiters
    # never got an answer.
    from unified_kg_rag.shared.exceptions import StoreTimeoutError

    class _Slow:
        async def aget_index_settings(self, index: str) -> dict:
            await asyncio.sleep(0.05)
            raise StoreTimeoutError("no answer") if fails else RuntimeError("503")

    object.__setattr__(retriever, "_opensearch_client", _Slow())
    owner = asyncio.create_task(retriever._limits("alias"))
    await asyncio.sleep(0.01)
    waiter = asyncio.create_task(retriever._limits("alias"))
    await asyncio.sleep(0.01)
    retriever._index_limits.pop("alias", None)  # dropped from outside
    found = await asyncio.wait_for(
        asyncio.gather(owner, waiter, return_exceptions=True), HANG_GUARD
    )
    if fails:
        assert all(isinstance(f, StoreTimeoutError) for f in found)
    else:
        assert found == [retriever._configured_limits] * 2
    assert retriever._index_limits == {}


def test_an_entity_hit_reads_as_the_graph_walk_renders_it(retriever) -> None:
    # The vector store rendered "Description: ...\n\nTitle: X\n\nType: T"
    # while the graph walk rendered "Entity: X\nType: T\nDescription: ...":
    # in the context the next entity's name read as this one's.
    source = {"id": "e1", "name": "Alice", "type": "PERSON", "description": "d"}
    hit = {"_index": "graphrag-entities-default-1", "_id": "e1", "_source": source}
    assert retriever._parse_hit(hit).content == entity_content(source, [])


def test_a_relationship_hit_has_no_blank_line_inside(retriever) -> None:
    # Hits are separated by a blank line in the context, so one inside a hit
    # read as the boundary between two.
    content = retriever._extract_content(
        {"source_name": "a", "target_name": "b", "type": "T", "description": "d"}
    )
    assert content == "Relationship: a -[T]-> b\nDescription: d"


async def test_the_ingested_suffix_check_raises_a_fatal_error(retriever) -> None:
    # A missing index whose text-units check cannot reach the store: an
    # unexpected error keeps skipping the one index, a store that cannot be
    # reached fails the query (it was swallowed and the search came back
    # empty).
    from unified_kg_rag.shared.exceptions import StoreConnectionError

    answers: list[Exception] = [RuntimeError("odd"), StoreConnectionError("down")]

    class _Client:
        async def aindex_exists(self, name: str) -> Any:
            raise answers.pop(0)

    object.__setattr__(retriever, "_opensearch_client", _Client())
    cause = RuntimeError("index_not_found_exception")
    await retriever._require_ingested_suffix("s1", cause)
    with pytest.raises(StoreConnectionError):
        await retriever._require_ingested_suffix("s1", cause)


def test_determine_section_type_reads_the_prefix_exactly(retriever, config) -> None:
    # "kg-ab" starts with "kg-a" but names another store: a hit of a
    # concrete (timestamped) entities index is an entity, not a text unit.
    o = config.indexing.opensearch
    o.text_units_index_prefix = "kg-a"
    o.entities_index_prefix = "kg-ab"
    assert (
        retriever._determine_section_type("kg-ab-default-20261112101010123")
        == SectionType.ENTITY
    )
    assert retriever._determine_section_type("kg-a-default") == SectionType.TEXT
    assert (
        retriever._determine_section_type(f"{o.summary_nodes_index_prefix}-t1")
        == SectionType.SUMMARY
    )
    assert retriever._determine_section_type("kg-abc-default") == SectionType.GENERAL


class _ReportsClient:
    """A client whose mapping read is denied (a search-only principal) and
    whose search answers ``hits``, or raises ``error``."""

    def __init__(
        self, hits: list[dict[str, Any]], error: Exception | None = None
    ) -> None:
        self.hits, self.error = hits, error
        self.bodies: list[dict[str, Any]] = []

    async def aget_mappings(self, index: str) -> dict[str, dict[str, Any]]:
        from unified_kg_rag.shared.exceptions import StoreAccessDeniedError

        raise StoreAccessDeniedError("status=403 indices:admin/mappings/get")

    async def asearch(self, **kwargs: Any) -> dict[str, Any]:
        self.bodies.append(kwargs["body"])
        if self.error is not None:
            raise self.error
        return {"hits": {"hits": self.hits}}


async def test_reports_without_the_cut_bounds_are_read_without_the_mapping(
    retriever, caplog
) -> None:
    # A principal without indices:admin/mappings/get reads no
    # build record, but searches: the reports tell what it would have.
    from opensearchpy.exceptions import NotFoundError

    from unified_kg_rag.shared.exceptions import (
        StoreAccessDeniedError,
        StoreTimeoutError,
    )

    client = _ReportsClient([{"_id": "old"}])
    object.__setattr__(retriever, "_opensearch_client", client)
    object.__setattr__(retriever, "_embedding_checked_aliases", set())
    object.__setattr__(retriever, "_embedding_check_denied_logged", False)
    assert await retriever.aread_build_record(None) is None
    assert await retriever.aholds_root_depth_reports(None) is True
    (body,) = client.bodies
    assert body["query"] == {
        "bool": {"must_not": [{"exists": {"field": "min_cut_depth"}}]}
    }
    client.hits = []
    assert await retriever.aholds_root_depth_reports(None) is False
    # No reports index: none held.
    client.error = NotFoundError(404, "index_not_found_exception", {})
    assert await retriever.aholds_root_depth_reports(None) is False
    # A denied search fails the query, as every search of it would.
    client.error = StoreAccessDeniedError("status=403")
    with pytest.raises(StoreAccessDeniedError):
        await retriever.aholds_root_depth_reports(None)
    # Any other failure cannot tell, and says so.
    client.error = RuntimeError("store hiccup")
    caplog.set_level("WARNING")
    assert await retriever.aholds_root_depth_reports(None) is None
    assert "steps no cut below depth 0" in caplog.text
    client.error = StoreTimeoutError("read timed out")
    with pytest.raises(StoreTimeoutError, match="did not answer"):
        await retriever.aholds_root_depth_reports(None)
