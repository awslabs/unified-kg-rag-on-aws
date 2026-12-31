# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""AWS-free unit tests for OpenSearchIndexer pure document/mapping logic.

Complements ``test_relationship_indexing.py`` (relationship doc + mapping) and
``test_opensearch_batch_embed.py`` (``_batch_embed`` dedup). Here we cover the
remaining ``_prepare_*_doc`` shapes, the ``_get_*_mapping`` builders, the
shared ``_prepare_common_doc_properties`` / ``_prepare_documents`` helpers, and
``delete_by_id`` stats accounting — all without constructing any AWS client.

The indexer is built via ``__new__`` so the AWS-client ``__init__`` never runs;
only the attributes the methods under test touch are set.
"""

from __future__ import annotations

import pytest

from unified_kg_rag.adapters.storage.opensearch_indexer import OpenSearchIndexer
from unified_kg_rag.domain.languages import profile
from unified_kg_rag.domain.models import (
    Claim,
    CommunityReport,
    Config,
    Entity,
    TextUnit,
)
from unified_kg_rag.domain.models.config import (
    DEFAULT_LANGUAGE_ANALYZERS,
    LanguageCode,
)
from unified_kg_rag.ports.indexer import IndexingStats
from unified_kg_rag.shared.exceptions import StoreAccessDeniedError

pytestmark = pytest.mark.unit


@pytest.fixture
def indexer(config: Config) -> OpenSearchIndexer:
    inst = OpenSearchIndexer.__new__(OpenSearchIndexer)
    inst.config = config
    inst.opensearch_config = config.indexing.opensearch
    inst.analyzer = "standard"
    inst.language = config.processing.translation.target_language.value
    inst._embedding_dimension = 1024
    inst._index_limits = {}
    return inst


# --------------------------------------------------------------------------- #
# _prepare_entity_doc
# --------------------------------------------------------------------------- #


def test_a_rank_of_zero_is_indexed_as_zero(indexer) -> None:
    from unified_kg_rag.domain.models import Relationship

    assert (
        indexer._prepare_entity_doc(Entity(id="e", name="E", rank=0), ([0.1], [0.2]))[
            "rank"
        ]
        == 0
    )
    assert (
        indexer._prepare_relationship_doc(
            Relationship(id="r", source_id="a", target_id="b", rank=0), ([0.1],)
        )["rank"]
        == 0
    )
    report = CommunityReport(id="r", name="R", community_id="c", rank=0)
    assert (
        indexer._prepare_community_report_doc(report, ([0.1], [0.2], [0.3]))["rank"]
        == 0
    )


def test_prepare_entity_doc_full(indexer) -> None:
    entity = Entity(
        id="e1",
        name="Alice",
        description="A researcher",
        type="PERSON",
        rank=5,
        confidence=0.9,
        text_unit_ids=["t1", "t2"],
    )
    doc = indexer._prepare_entity_doc(entity, ([0.1], [0.2]))
    assert doc["id"] == "e1"
    assert doc["name"] == "Alice"
    assert doc["name_embedding"] == [0.1]
    assert doc["description"] == "A researcher"
    assert doc["description_embedding"] == [0.2]
    assert doc["type"] == "PERSON"
    assert doc["rank"] == 5
    assert doc["confidence"] == 0.9
    # Chunk lineage indexed for LightRAG mix linked-chunk retrieval.
    assert doc["text_unit_ids"] == ["t1", "t2"]


def test_prepare_entity_doc_defaults_when_none(indexer) -> None:
    entity = Entity(id="e1", name="Alice", confidence=None)
    doc = indexer._prepare_entity_doc(entity, ([0.0], [0.0]))
    assert doc["description"] == ""
    assert doc["type"] == ""
    assert doc["rank"] == 1.0
    assert doc["confidence"] == 1.0  # None -> 1.0 default


def test_prepare_entity_doc_confidence_zero_preserved(indexer) -> None:
    # confidence 0.0 is a real value, not "missing" — must not coerce to 1.0.
    entity = Entity(id="e1", name="Alice", confidence=0.0)
    doc = indexer._prepare_entity_doc(entity, ([0.0], [0.0]))
    assert doc["confidence"] == 0.0


# --------------------------------------------------------------------------- #
# _prepare_text_unit_doc
# --------------------------------------------------------------------------- #


def test_prepare_text_unit_doc_basic(indexer) -> None:
    unit = TextUnit(id="t1", text="hello world", n_tokens=3)
    doc = indexer._prepare_text_unit_doc(unit, ([0.5],))
    assert doc["id"] == "t1"
    assert doc["text"] == "hello world"
    assert doc["text_embedding"] == [0.5]
    assert doc["n_tokens"] == 3
    # No community_ids / translation keys present.
    assert "community_ids" not in doc


def test_prepare_text_unit_doc_includes_community_ids(indexer) -> None:
    unit = TextUnit(id="t1", text="x", community_ids=["c1", "c2"])
    doc = indexer._prepare_text_unit_doc(unit, ([0.0],))
    assert doc["community_ids"] == ["c1", "c2"]


def test_prepare_text_unit_doc_adds_translation_key(indexer) -> None:
    lang = indexer.language
    unit = TextUnit(id="t1", text="hola", translated_texts={lang: "hello"})
    doc = indexer._prepare_text_unit_doc(unit, ([0.0],))
    assert doc[f"translated_text_{lang}"] == "hello"


def test_additional_target_languages_are_indexed(indexer) -> None:
    # Each additional language gets its own field with its own analyzer, so
    # the translations the pipeline paid for are searchable.
    translation = indexer.config.processing.translation
    translation.target_language = LanguageCode.EN
    translation.additional_target_languages = [LanguageCode.KO, LanguageCode.JA]
    props = _props(indexer._get_text_units_mapping())
    assert props["translated_text_en"]["analyzer"] == "english"
    assert props["translated_text_ko"]["analyzer"] == "nori"
    assert props["translated_text_ja"]["analyzer"] == "cjk"
    unit = TextUnit(
        id="t1",
        text="x",
        translated_texts={"en": "contract", "ko": "계약", "ja": "契約", "fr": "c"},
    )
    doc = indexer._prepare_text_unit_doc(unit, ([0.0],))
    assert doc["translated_text_en"] == "contract"
    assert doc["translated_text_ko"] == "계약"
    assert doc["translated_text_ja"] == "契約"
    assert "translated_text_fr" not in doc


def test_text_unit_embedding_text_prefers_translation(indexer) -> None:
    lang = indexer.language
    unit = TextUnit(id="t1", text="hola", translated_texts={lang: "hello"})
    assert indexer._text_unit_embedding_text(unit) == "hello"


def test_text_unit_embedding_text_falls_back_to_text(indexer) -> None:
    unit = TextUnit(id="t1", text="hola")
    assert indexer._text_unit_embedding_text(unit) == "hola"


# --------------------------------------------------------------------------- #
# community report + claim doc shape
# --------------------------------------------------------------------------- #


def test_index_community_reports_prepare_doc_via_closure(indexer, mocker) -> None:
    # Capture the doc builder index_community_reports hands to
    # _index_item_type to test the doc shape it produces.
    captured = {}

    def fake_index_item_type(items, spec, suffixes=()):
        captured["prepare"] = spec.prepare_doc
        return IndexingStats()

    mocker.patch.object(indexer, "_index_item_type", side_effect=fake_index_item_type)
    report = CommunityReport(
        id="cr1",
        community_id="c1",
        name="Cluster",
        summary="A summary",
        full_content="Full body",
        rating=6.5,
        rank=4,
    )
    indexer.index_community_reports([report])
    doc = captured["prepare"](report, ([0.1], [0.2], [0.3]))
    assert doc["community_id"] == "c1"
    assert doc["name"] == "Cluster"
    assert doc["name_embedding"] == [0.1]
    assert doc["summary"] == "A summary"
    assert doc["summary_embedding"] == [0.2]
    assert doc["full_content"] == "Full body"
    assert doc["full_content_embedding"] == [0.3]
    assert doc["rank"] == 4
    assert doc["rating"] == 6.5


def test_prepare_claim_doc_shape(indexer) -> None:
    claim = Claim(
        id="cl1",
        subject_id="e1",
        subject_name="Alice",
        object_id="e2",
        object_name="Acme",
        type="employment",
        status="TRUE",
        description="works at",
        source_text="Alice works at Acme.",
    )
    doc = OpenSearchIndexer._prepare_claim_doc(claim, ([0.9],))
    assert doc["id"] == "cl1"
    assert doc["subject_id"] == "e1"
    assert doc["subject_name"] == "Alice"
    assert doc["object_id"] == "e2"
    assert doc["object_name"] == "Acme"
    assert doc["type"] == "employment"
    assert doc["status"] == "true"
    assert doc["description"] == "works at"
    assert doc["description_embedding"] == [0.9]
    assert doc["source_text"] == "Alice works at Acme."


@pytest.mark.parametrize(
    ("given", "start", "end"),
    [
        ("2020-01-01", "2020-01-01", "2020-01-01"),
        (" 2020-01-01 ", "2020-01-01", "2020-01-01"),
        ("2020-01-01T09:30:00Z", "2020-01-01", "2020-01-01"),
        ("January 15, 2020", "2020-01-15", "2020-01-15"),
        ("15 Jan 2020", "2020-01-15", "2020-01-15"),
        # Day and month order unknown: as written.
        ("03/04/2020", "03/04/2020", "03/04/2020"),
        ("10/08/2024", "10/08/2024", "10/08/2024"),
        ("early 2024", "early 2024", "early 2024"),
        ("2024-1-5", "2024-01-05", "2024-01-05"),
        ("January 15th, 2024", "2024-01-15", "2024-01-15"),
        ("Jan. 15, 2024", "2024-01-15", "2024-01-15"),
        ("JAN. 15, 2024", "2024-01-15", "2024-01-15"),
        ("Sept. 3, 2024", "2024-09-03", "2024-09-03"),
        ("Sept 3rd, 2024", "2024-09-03", "2024-09-03"),
        ("Dec.31, 2024", "2024-12-31", "2024-12-31"),
        # A coarser period as its first day, so a range filter orders it; as
        # an end date, as its last.
        ("2024-W03", "2024-01-15", "2024-01-21"),  # Monday; Sunday
        ("2024-w03", "2024-01-15", "2024-01-21"),
        ("2024W03", "2024-01-15", "2024-01-21"),
        ("2024-w03-2", "2024-01-16", "2024-01-16"),  # its weekday given
        ("Q3 2022", "2022-07-01", "2022-09-30"),
        ("q1  2024", "2024-01-01", "2024-03-31"),
        ("2022-Q4", "2022-10-01", "2022-12-31"),
        ("Q4-2024", "2024-10-01", "2024-12-31"),
        ("Q2, 2024", "2024-04-01", "2024-06-30"),
        ("March 2024", "2024-03-01", "2024-03-31"),
        ("March, 2024", "2024-03-01", "2024-03-31"),
        ("Mar, 2024", "2024-03-01", "2024-03-31"),
        ("Sept. 2024", "2024-09-01", "2024-09-30"),
        ("Jan., 2024", "2024-01-01", "2024-01-31"),  # the dot before a comma
        ("Jan.,2024", "2024-01-01", "2024-01-31"),  # no space after it
        ("Jan . 2024", "2024-01-01", "2024-01-31"),  # a dot set apart
        ("15 Jan., 2024", "2024-01-15", "2024-01-15"),
        ("15 January, 2024", "2024-01-15", "2024-01-15"),
        ("January 15 ,2024", "2024-01-15", "2024-01-15"),
        ("Sept. , 2024", "2024-09-01", "2024-09-30"),
        ("February 2024", "2024-02-01", "2024-02-29"),
        ("2024-03", "2024-03-01", "2024-03-31"),
        ("2024/11", "2024-11-01", "2024-11-30"),
        ("2024", "2024-01-01", "2024-12-31"),
        ("UNKNOWN", None, None),
        ("TBD", None, None),
        ("present", None, None),
        ("-", None, None),
        ("", None, None),
    ],
)
def test_prepare_claim_doc_stores_dates_as_the_claims_identity_reads_them(
    indexer, given: str, start: str | None, end: str | None
) -> None:
    # Statements of one claim (one id) may spell its dates apart: a calendar
    # date is stored as YYYY-MM-DD (a range filter orders those), another
    # value as written, and an unknown date not at all (it stored "", which
    # every "lte" range matched).
    from unified_kg_rag.domain.ingestion.claim_resolver import (
        claim_date_key,
        claim_date_value,
    )

    claim = Claim(
        id="cl1", subject_id="e1", subject_name="A", object_name="B", type="t"
    )
    doc = OpenSearchIndexer._prepare_claim_doc(
        claim.model_copy(update={"start_date": given, "end_date": given}), ([0.0],)
    )
    assert (doc.get("start_date"), doc.get("end_date")) == (start, end)
    # Read back, a stored date keys the claim as the date it was.
    assert claim_date_value(start) == start
    assert claim_date_value(end, end=True) == end
    assert claim_date_key(start) == claim_date_key(given)
    assert claim_date_key(end, end=True) == claim_date_key(given, end=True)


def test_prepare_claim_doc_degrades_none(indexer) -> None:
    claim = Claim(
        id="cl1",
        subject_id="e1",
        subject_name="Alice",
        object_name="literal",
        type="t",
    )
    doc = OpenSearchIndexer._prepare_claim_doc(claim, ([0.0],))
    assert doc["status"] == ""
    assert doc["description"] == ""
    assert doc["source_text"] == ""


# --------------------------------------------------------------------------- #
# _prepare_common_doc_properties
# --------------------------------------------------------------------------- #


def test_common_doc_properties_id_only(indexer) -> None:
    entity = Entity(id="e1", name="Alice")
    doc = OpenSearchIndexer._prepare_common_doc_properties(entity)
    assert doc == {"id": "e1"}


def test_common_doc_properties_includes_attributes_and_filters(indexer) -> None:
    entity = Entity(
        id="e1",
        name="Alice",
        attributes={"sector": "tech", "filters": {"region": "us", "tier": None}},
    )
    doc = OpenSearchIndexer._prepare_common_doc_properties(entity)
    assert doc["id"] == "e1"
    assert doc["attributes"]["sector"] == "tech"
    # Each non-None filter is flattened with the attr_ prefix.
    assert doc["attr_region"] == "us"
    assert "attr_tier" not in doc


# --------------------------------------------------------------------------- #
# _prepare_documents (skips failed embeddings, propagates ids)
# --------------------------------------------------------------------------- #


def test_prepare_documents_skips_none_embeddings(indexer) -> None:
    items = [Entity(id="e1", name="A"), Entity(id="e2", name="B")]
    embeddings = [([0.1], [0.2]), ([0.3], None)]  # e2 has a failed embedding
    docs, failed = OpenSearchIndexer._prepare_documents(
        items, embeddings, indexer._prepare_entity_doc
    )
    assert [d["id"] for d in docs] == ["e1"]
    assert failed == ["e2"]


def test_prepare_documents_all_ok(indexer) -> None:
    items = [Entity(id="e1", name="A")]
    docs, failed = OpenSearchIndexer._prepare_documents(
        items, [([0.1], [0.2])], indexer._prepare_entity_doc
    )
    assert len(docs) == 1
    assert failed == []


def test_a_document_that_fails_to_prepare_counts_in_the_write_s_total(
    indexer, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Regression (rv29): a document whose embedding failed counted as failed
    # but not in total_items, so 8 failures of 7 written read 8/7 (114%)
    # and the max_failure_rate gate was stricter than configured.
    from unified_kg_rag.adapters.storage.opensearch_indexer import _ItemSpec

    items = [Entity(id=f"e{i}", name=f"E{i}") for i in range(4)]
    monkeypatch.setattr(indexer, "_reusable_vectors", lambda *_: {})
    monkeypatch.setattr(
        indexer,
        "_generate_embeddings",
        lambda chunk, _spec, _stored, **_: (
            [([0.1], None if item.id == "e3" else [0.2]) for item in chunk],
            [{} for _ in chunk],
        ),
    )

    def write(_index: str, docs: list, refresh: bool = True) -> IndexingStats:
        stats = IndexingStats(total_items=len(docs))
        stats.add_success(len(docs))
        return stats

    monkeypatch.setattr(indexer, "_perform_indexing", write)
    spec = _ItemSpec("entities", "entities", dict, [], indexer._prepare_entity_doc, ())
    stats = indexer._embed_and_write("idx", items, spec, "default")
    assert (stats.total_items, stats.successful_items, stats.failed_items) == (4, 3, 1)
    assert stats.error_rate == 0.25


# --------------------------------------------------------------------------- #
# mapping builders
# --------------------------------------------------------------------------- #


def _props(mapping: dict) -> dict:
    return mapping["mappings"]["properties"]


def test_base_mapping_settings(indexer) -> None:
    mapping = indexer._get_base_mapping({"id": {"type": "keyword"}})
    settings = mapping["settings"]
    assert settings["knn"] is True
    assert "number_of_shards" in settings
    # dynamic_templates map strings to keyword.
    templates = mapping["mappings"]["dynamic_templates"]
    assert templates[0]["strings_as_keywords"]["mapping"]["type"] == "keyword"


def test_knn_vector_mapping_uses_dimension(indexer) -> None:
    m = indexer._get_knn_vector_mapping()
    assert m["type"] == "knn_vector"
    assert m["dimension"] == 1024
    assert "method" in m


def test_entities_mapping(indexer) -> None:
    props = _props(indexer._get_entities_mapping())
    assert props["name"]["type"] == "text"
    assert props["name"]["analyzer"] == "standard"
    assert props["name"]["fields"]["keyword"]["type"] == "keyword"
    assert props["name_embedding"]["type"] == "knn_vector"
    assert props["description_embedding"]["type"] == "knn_vector"
    assert props["type"]["type"] == "keyword"


def test_text_units_mapping(indexer) -> None:
    lang = indexer.language
    props = _props(indexer._get_text_units_mapping())
    assert props["text"]["type"] == "text"
    assert props["text_embedding"]["type"] == "knn_vector"
    # Per-language analyzer from language_analyzers (default target "en").
    assert props[f"translated_text_{lang}"]["analyzer"] == "english"
    assert props["n_tokens"]["type"] == "integer"


@pytest.mark.parametrize(
    ("source", "analyzer"),
    [
        (LanguageCode.DE, "german"),
        (LanguageCode.EN, "english"),
        (LanguageCode.ES, "spanish"),
        (LanguageCode.FR, "french"),
        (LanguageCode.IT, "italian"),
        (LanguageCode.JA, "cjk"),
        (LanguageCode.KO, "nori"),
        (LanguageCode.PT, "portuguese"),
        (LanguageCode.RU, "russian"),
        (LanguageCode.ZH, "cjk"),
    ],
)
def test_text_field_uses_source_language_analyzer(
    indexer, source: LanguageCode, analyzer: str
) -> None:
    # The original chunk text is in the source language; an untranslated
    # Korean corpus is only searchable through this field.
    indexer.config.processing.translation.source_language = source
    props = _props(indexer._get_text_units_mapping())
    assert props["text"]["analyzer"] == analyzer


def test_every_language_has_a_default_analyzer() -> None:
    # A language without an entry fell back to 'standard', which keeps a
    # Japanese or Chinese run of characters as one token: a word inside it
    # never matched lexically.
    assert {code.value for code in LanguageCode} <= set(DEFAULT_LANGUAGE_ANALYZERS)
    assert Config().indexing.opensearch.language_analyzers == DEFAULT_LANGUAGE_ANALYZERS


@pytest.mark.parametrize(
    ("code", "analyzer"), [("nl", "dutch"), ("sv", "swedish"), ("tr", "turkish")]
)
def test_a_code_without_a_profile_gets_opensearchs_analyzer_of_it(
    indexer, code: str, analyzer: str
) -> None:
    # It was analyzed by 'standard' (no stemming, no stop words) though
    # OpenSearch has a built-in analyzer of the language.
    indexer.config.processing.translation.source_language = LanguageCode(code)
    props = _props(indexer._get_text_units_mapping())
    assert props["text"]["analyzer"] == analyzer
    assert profile(code).analyzer == analyzer


def test_a_language_without_an_entry_uses_the_default_analyzer(indexer) -> None:
    indexer.config.indexing.opensearch.language_analyzers = {"en": "english"}
    indexer.config.processing.translation.source_language = LanguageCode.JA
    props = _props(indexer._get_text_units_mapping())
    assert props["text"]["analyzer"] == "standard"


def test_claims_mapping(indexer) -> None:
    props = _props(indexer._get_claims_mapping())
    assert props["subject_id"]["type"] == "keyword"
    assert props["object_id"]["type"] == "keyword"
    assert props["description_embedding"]["type"] == "knn_vector"
    assert props["status"]["type"] == "keyword"


def test_community_reports_mapping(indexer) -> None:
    props = _props(indexer._get_community_reports_mapping())
    assert props["community_id"]["type"] == "keyword"
    assert props["summary_embedding"]["type"] == "knn_vector"
    assert props["full_content_embedding"]["type"] == "knn_vector"
    assert props["rank"]["type"] == "double"


# --------------------------------------------------------------------------- #
# delete_by_id stats accounting
# --------------------------------------------------------------------------- #


def test_delete_by_id_empty_ids(indexer) -> None:
    stats = indexer.delete_by_id([], "graphrag-entities", "default")
    assert stats.total_items == 0
    assert stats.successful_items == 0


def test_delete_by_id_no_live_index(indexer, mocker) -> None:
    client = mocker.MagicMock()
    client.get_index_name_by_alias.return_value = None
    indexer.opensearch_client = client
    stats = indexer.delete_by_id(["a", "b"], "graphrag-entities", "default")
    # No index -> nothing deleted, but total reflects the requested ids.
    assert stats.total_items == 2
    assert stats.successful_items == 0
    client.bulk_delete.assert_not_called()


def test_delete_by_id_counts_success_minus_errors(indexer, mocker) -> None:
    client = mocker.MagicMock()
    client.get_index_name_by_alias.return_value = "graphrag-entities-default-1"
    # bulk_delete "items" carries ONLY error results; 1 of 3 failed.
    client.bulk_delete.return_value = {"errors": True, "items": [{"x": "err"}]}
    indexer.opensearch_client = client

    stats = indexer.delete_by_id(["a", "b", "c"], "graphrag-entities", "default")
    assert stats.total_items == 3
    assert stats.successful_items == 2
    assert stats.failed_items == 1


def test_delete_by_id_all_success_when_no_errors(indexer, mocker) -> None:
    client = mocker.MagicMock()
    client.get_index_name_by_alias.return_value = "graphrag-entities-default-1"
    client.bulk_delete.return_value = {"errors": False, "items": []}
    indexer.opensearch_client = client
    stats = indexer.delete_by_id(["a", "b"], "graphrag-entities", "default")
    assert stats.successful_items == 2
    assert stats.failed_items == 0


def test_delete_by_id_exception_counts_all_failed(indexer, mocker) -> None:
    client = mocker.MagicMock()
    client.get_index_name_by_alias.return_value = "graphrag-entities-default-1"
    client.bulk_delete.side_effect = RuntimeError("boom")
    indexer.opensearch_client = client
    stats = indexer.delete_by_id(["a", "b"], "graphrag-entities", "default")
    assert stats.failed_items == 2
    assert stats.successful_items == 0


# --------------------------------------------------------------------------- #
# delete_document_artifacts — per-index fan-out + orphan-edge routing
# --------------------------------------------------------------------------- #


def _capture_delete_calls(indexer, mocker) -> dict[str, list[str]]:
    """Spy on delete_by_id, returning {alias_prefix: ids} per call."""
    calls: dict[str, list[str]] = {}

    def _fake_delete(ids, alias_prefix, suffix):
        calls[alias_prefix] = list(ids)
        from unified_kg_rag.ports.indexer import IndexingStats

        return IndexingStats(total_items=len(ids))

    mocker.patch.object(indexer, "delete_by_id", side_effect=_fake_delete)
    return calls


def test_delete_document_artifacts_fans_out_to_every_index(indexer, mocker) -> None:
    calls = _capture_delete_calls(indexer, mocker)
    results = indexer.delete_document_artifacts(["e1", "t1"], "default")

    oc = indexer.opensearch_config
    expected_prefixes = {
        oc.text_units_index_prefix,
        oc.entities_index_prefix,
        oc.relationships_index_prefix,
        oc.claims_index_prefix,
        oc.community_reports_index_prefix,
    }
    # Every artifact index receives the delete, keyed result map matches.
    assert set(calls) == expected_prefixes
    assert len(results) == len(expected_prefixes)
    # Without orphan edges, every index gets exactly the requested ids.
    for ids in calls.values():
        assert ids == ["e1", "t1"]


def test_delete_document_artifacts_routes_orphans_to_relationship_index_only(
    indexer, mocker
) -> None:
    calls = _capture_delete_calls(indexer, mocker)
    oc = indexer.opensearch_config
    indexer.delete_document_artifacts(
        ["e_target"], "default", extra_relationship_ids=["r_orphan"]
    )
    # The relationship index gets BOTH the exclusive id and the orphan edge...
    assert set(calls[oc.relationships_index_prefix]) == {"e_target", "r_orphan"}
    # ...while every other index gets only the exclusive id.
    assert calls[oc.entities_index_prefix] == ["e_target"]
    assert calls[oc.text_units_index_prefix] == ["e_target"]
    assert calls[oc.community_reports_index_prefix] == ["e_target"]


def test_delete_document_artifacts_empty_ids_is_noop(indexer, mocker) -> None:
    calls = _capture_delete_calls(indexer, mocker)
    results = indexer.delete_document_artifacts([], "default")
    assert results == {}
    assert calls == {}


def test_lineage_update_sets_fields_in_place_without_embedding(indexer, mocker) -> None:
    from unified_kg_rag.domain.models import Relationship

    client = mocker.MagicMock()
    client.get_index_name_by_alias.return_value = "live-index"
    client.bulk_update.return_value = {"errors": False, "items": []}
    indexer.opensearch_client = client
    embed = mocker.patch.object(indexer, "_batch_embed")

    entity_stats = indexer.update_entity_lineage(
        [Entity(id="e1", name="Vendor", text_unit_ids=["t1"])]
    )
    rel_stats = indexer.update_relationship_lineage(
        [Relationship(id="r1", source_id="e1", target_id="e2", weight=2.0)]
    )

    embed.assert_not_called()
    entity_call, rel_call = client.bulk_update.call_args_list
    assert entity_call.args == (
        "live-index",
        [{"id": "e1", "text_unit_ids": ["t1"], "rank": 1}],
    )
    assert rel_call.args[1] == [
        {"id": "r1", "text_unit_ids": [], "weight": 2.0, "rank": 1}
    ]
    assert entity_stats.successful_items == rel_stats.successful_items == 1


def test_lineage_update_reports_failed_items(indexer, mocker) -> None:
    client = mocker.MagicMock()
    client.get_index_name_by_alias.return_value = "live-index"
    client.bulk_update.side_effect = RuntimeError("timeout")
    indexer.opensearch_client = client

    stats = indexer.update_entity_lineage([Entity(id="e1", name="Vendor")])

    assert (stats.failed_items, stats.failed_ids) == (1, ["e1"])


# --------------------------------------------------------------------------- #
# initialize / clear
# --------------------------------------------------------------------------- #


def test_initialize_writes_no_search_pipeline(indexer, mocker) -> None:
    # Hybrid search fuses in the retriever: initialize writes nothing, so
    # ingestion needs no search-pipeline permission.
    indexer.opensearch_client = mocker.MagicMock()
    indexer.initialize()
    assert indexer.opensearch_client.mock_calls == []


def test_store_errors_propagate_typed(indexer, mocker) -> None:
    # They were logged and turned into False, losing the type and reason.
    indexer.opensearch_client = mocker.MagicMock()
    denied = StoreAccessDeniedError("403 denied", reason="missing es:ESHttpPut")
    indexer.opensearch_client.get_aliases_by_index.side_effect = denied
    with pytest.raises(StoreAccessDeniedError) as raised:
        indexer.clear(["default"])
    assert raised.value is denied


# --------------------------------------------------------------------------- #
# Embedding + bulk writes in slices
# --------------------------------------------------------------------------- #


def test_upsert_embeds_and_writes_one_slice_at_a_time(indexer, mocker) -> None:
    # Embedding a whole item type before one bulk call held every vector at
    # once (gigabytes on a large corpus): each slice is embedded and written
    # before the next is embedded.

    slice_size = indexer._write_slice_size
    indexer.opensearch_client = mocker.MagicMock()
    indexer.opensearch_client.get_index_name_by_alias.return_value = "idx"
    indexer.opensearch_client.bulk_index.return_value = {"errors": False}
    events: list[tuple[str, int]] = []
    mocker.patch.object(
        indexer,
        "_generate_embeddings",
        side_effect=lambda items, spec, stored=None, **_: events.append(
            ("embed", len(items))
        )
        or ([([0.1],) for _ in items], [{} for _ in items]),
    )
    indexer.opensearch_client.bulk_index.side_effect = lambda index, docs, refresh: (
        events.append(("write", len(docs))) or {"errors": False}
    )
    units = [TextUnit(id=f"t{i}", text=f"text {i}") for i in range(slice_size * 2 + 1)]

    stats = indexer.upsert_text_units(units)

    assert events == [
        ("embed", slice_size),
        ("write", slice_size),
        ("embed", slice_size),
        ("write", slice_size),
        ("embed", 1),
        ("write", 1),
    ]
    assert stats.successful_items == len(units)
    # Refreshed once, after the last slice.
    refreshes = [
        c.kwargs["refresh"] for c in indexer.opensearch_client.bulk_index.call_args_list
    ]
    assert refreshes == [False, False, True]


# --------------------------------------------------------------------------- #
# Partial failures: the failed ids feed the run's pending writes
# --------------------------------------------------------------------------- #


def _rejected(*ids: str, op: str = "update") -> dict:
    """A bulk response the client returns: its ``items`` are the rejected."""
    return {"errors": True, "items": [{op: {"_id": i, "status": 409}} for i in ids]}


def test_a_document_whose_preparation_fails_alone_is_counted_failed(
    indexer,
) -> None:
    def prepare(item: Entity, vectors: tuple) -> dict:
        if item.id == "e2":
            raise ValueError("bad document")
        return indexer._prepare_entity_doc(item, vectors)

    items = [Entity(id=f"e{i}", name=f"E{i}") for i in range(1, 4)]
    docs, failed = OpenSearchIndexer._prepare_documents(
        items, [([0.1], [0.2])] * 3, prepare
    )
    assert [d["id"] for d in docs] == ["e1", "e3"]
    assert failed == ["e2"]


def test_extraction_records_a_bulk_write_rejects_are_the_failed_ids(
    indexer, mocker
) -> None:
    indexer.opensearch_client = mocker.MagicMock()
    indexer.opensearch_client.bulk_index.return_value = _rejected("k2", op="index")
    mocker.patch.object(indexer, "_extraction_records_index", return_value="idx")
    records = {key: {"entities": []} for key in ("k1", "k2", "k3")}

    stats = indexer.write_extraction_records(records)

    assert (stats.total_items, stats.successful_items) == (3, 2)
    assert (stats.failed_items, stats.failed_ids) == (1, ["k2"])
    indexer.opensearch_client.bulk_index.side_effect = RuntimeError("timeout")
    stats = indexer.write_extraction_records(records)
    assert (stats.successful_items, stats.failed_ids) == (0, ["k1", "k2", "k3"])


def test_a_field_update_counts_only_its_rejected_items_failed(indexer, mocker) -> None:
    client = mocker.MagicMock()
    client.get_index_name_by_alias.return_value = "live-index"
    client.bulk_update.return_value = _rejected("r2")
    indexer.opensearch_client = client

    stats = indexer.mark_reports_outdated(["r1", "r2", "r3"])

    assert (stats.total_items, stats.successful_items) == (3, 2)
    assert (stats.failed_items, stats.failed_ids) == (1, ["r2"])


def test_a_field_update_failing_in_one_namespace_fails_only_its_items(
    indexer, mocker
) -> None:
    from unified_kg_rag.domain.models import Constants

    client = mocker.MagicMock()
    client.get_index_name_by_alias.side_effect = lambda alias: f"live-{alias}"
    client.search.return_value = {"hits": {"hits": []}}

    def bulk_update(index: str, docs: list, refresh: bool = True) -> dict:
        if "tenant-b" in index:
            raise RuntimeError("timeout")
        return {"errors": False, "items": []}

    client.bulk_update.side_effect = bulk_update
    indexer.opensearch_client = client
    entities = [
        Entity(id=f"{ns}-{i}", name="E", attributes={Constants.INDEX.value: ns})
        for ns in ("tenant-a", "tenant-b")
        for i in (1, 2)
    ]
    limits = mocker.MagicMock(id_batch_size=100)
    mocker.patch.object(indexer, "_limits", return_value=limits)

    stats = indexer.update_entity_lineage(entities)

    assert (stats.total_items, stats.successful_items) == (4, 2)
    assert sorted(stats.failed_ids) == ["tenant-b-1", "tenant-b-2"]


def test_repointed_findings_a_rejected_report_is_the_failed_id(indexer, mocker) -> None:
    client = mocker.MagicMock()
    client.get_index_name_by_alias.return_value = "live-index"
    client.bulk_update.return_value = _rejected("rep-2")
    indexer.opensearch_client = client
    mocker.patch.object(indexer, "find_documents", return_value={"rep-1", "rep-2"})
    mocker.patch.object(
        indexer,
        "_read_sources",
        return_value=[
            {"id": f"rep-{i}", "findings": [{"explanation": "x", "entity_ids": ["e"]}]}
            for i in (1, 2)
        ],
    )

    stats = indexer.repoint_report_findings({"e": "e-renamed"})

    (written,) = [call.args[1] for call in client.bulk_update.call_args_list]
    assert [u["findings"][0]["entity_ids"] for u in written] == [["e-renamed"]] * 2
    assert (stats.total_items, stats.successful_items) == (2, 1)
    assert (stats.failed_items, stats.failed_ids) == (1, ["rep-2"])


def test_an_upsert_failing_in_one_namespace_fails_only_its_items(
    indexer, mocker
) -> None:
    from unified_kg_rag.adapters.storage.opensearch_indexer import _ItemSpec
    from unified_kg_rag.domain.models import Constants

    indexer._keep_replaced_vectors = False
    mocker.patch.object(indexer, "_live_index", return_value="idx")

    def write(index: str, chunk: list, spec: object, suffix: str, **_: object):
        if suffix == "tenant-b":
            raise RuntimeError("embedding service down")
        stats = IndexingStats(total_items=len(chunk))
        stats.add_success(len(chunk))
        return stats

    mocker.patch.object(indexer, "_embed_and_write", side_effect=write)
    spec = _ItemSpec("entities", "entities", dict, [], indexer._prepare_entity_doc, ())
    entities = [
        Entity(id=f"{ns}-{i}", name="E", attributes={Constants.INDEX.value: ns})
        for ns in ("tenant-a", "tenant-b")
        for i in (1, 2)
    ]

    stats = indexer._upsert_item_type(entities, spec)

    assert stats.successful_items == 2
    assert sorted(stats.failed_ids) == ["tenant-b-1", "tenant-b-2"]


# --------------------------------------------------------------------------- #
# Claim read-back (cross-run claim merge)
# --------------------------------------------------------------------------- #


def test_claim_doc_stores_its_text_units(indexer) -> None:
    claim = Claim(
        id="c",
        subject_id="s",
        subject_name="S",
        object_name="O",
        type="T",
        text_unit_ids=["tu-1"],
    )
    assert indexer._prepare_claim_doc(claim, ([0.1],))["text_unit_ids"] == ["tu-1"]
    mapping = indexer._get_claims_mapping()["mappings"]["properties"]
    assert mapping["text_unit_ids"] == {"type": "keyword"}


def test_read_claims_reads_by_id_from_the_suffix_alias(indexer, mocker) -> None:
    client = mocker.MagicMock()
    indexer.opensearch_client = client
    client.get_index_name_by_alias.return_value = "claims-acme-1"
    client.search.return_value = {
        "hits": {
            "hits": [
                {
                    "_id": "c1",
                    "_source": {
                        "id": "c1",
                        "subject_id": "s",
                        "subject_name": "Vendor",
                        "object_name": "Buyer",
                        "type": "SUPPLY",
                        "status": "TRUE",
                        "description": "Vendor supplies Buyer.",
                        "source_text": "src",
                        "text_unit_ids": ["tu-1"],
                    },
                },
                # Indexed before claims stored their text units.
                {"_id": "c2", "_source": {"id": "c2", "type": "SUPPLY"}},
            ]
        }
    }

    claims = indexer.read_claims(["c1", "c2"], suffix="acme")

    alias = indexer._get_name(indexer.opensearch_config.claims_index_prefix, "acme")
    client.get_index_name_by_alias.assert_called_once_with(alias)
    kwargs = client.search.call_args.kwargs
    assert kwargs["index"] == alias
    assert kwargs["body"]["query"] == {"ids": {"values": ["c1", "c2"]}}
    assert [c.id for c in claims] == ["c1", "c2"]
    assert claims[0].text_unit_ids == ["tu-1"]
    assert claims[0].description == "Vendor supplies Buyer."
    assert claims[1].text_unit_ids == []


def test_read_claims_lineage_update_goes_back_to_the_read_suffix(
    indexer, mocker
) -> None:
    # The claims index does not store attributes: a claim read from a
    # non-default suffix must still be updated in that suffix's index.
    client = mocker.MagicMock()
    indexer.opensearch_client = client
    client.get_index_name_by_alias.side_effect = lambda alias: alias + "-1"
    client.search.return_value = {
        "hits": {
            "hits": [
                {
                    "_id": "c1",
                    "_source": {
                        "id": "c1",
                        "subject_id": "s",
                        "type": "SUPPLY",
                        "text_unit_ids": ["tu-1", "tu-2"],
                    },
                }
            ]
        }
    }
    client.bulk_update.return_value = {"items": []}

    claims = indexer.read_claims(["c1"], suffix="acme")
    indexer.update_claim_lineage(
        [c.model_copy(update={"text_unit_ids": ["tu-2"]}) for c in claims]
    )

    prefix = indexer.opensearch_config.claims_index_prefix
    assert claims[0].attributes == {"index": "acme"}
    assert client.bulk_update.call_args.args[0] == (
        indexer._get_name(prefix, "acme") + "-1"
    )


def test_read_claims_without_a_live_index_reads_nothing(indexer, mocker) -> None:
    indexer.opensearch_client = mocker.MagicMock()
    indexer.opensearch_client.get_index_name_by_alias.return_value = None

    assert indexer.read_claims(["c1"], suffix="acme") == []
    indexer.opensearch_client.search.assert_not_called()


def test_read_entity_descriptions_maps_ids_to_full_descriptions(
    indexer, mocker
) -> None:
    client = mocker.MagicMock()
    indexer.opensearch_client = client
    client.get_index_name_by_alias.return_value = "entities-default-1"
    client.search.return_value = {
        "hits": {
            "hits": [
                {"_id": "e1", "_source": {"id": "e1", "description": "x" * 5000}},
                {"_id": "e2", "_source": {"id": "e2", "description": ""}},
            ]
        }
    }

    assert indexer.read_entity_descriptions(["e1", "e2"]) == {"e1": "x" * 5000}
    alias = indexer._get_name(indexer.opensearch_config.entities_index_prefix, None)
    assert client.search.call_args.kwargs["index"] == alias


def test_an_indexer_is_in_process_only_over_an_embedded_engine(
    indexer, tmp_path, mocker
) -> None:
    # A network client (a mock with no ``in_process`` attribute, as
    # OpenSearchClient has none) is not in-process: a stop then keeps the
    # lease until its writes in flight could have landed.
    from unified_kg_rag.adapters.local.search_engine import SQLiteSearchEngine

    indexer.opensearch_client = mocker.Mock(spec=["close", "bulk", "search"])
    assert indexer.in_process is False
    indexer.opensearch_client = SQLiteSearchEngine(tmp_path / "vectors.sqlite3")
    assert indexer.in_process is True


def test_base_mapping_fills_left_out_defaults_and_keeps_given_ones(indexer) -> None:
    # A setting given with or without its "index." prefix is written once,
    # without it, and keeps its value; one left out gets the default.
    indexer.opensearch_config.index_settings = {
        "index.refresh_interval": "30s",
        "max_result_window": 200,
    }

    settings = indexer._get_base_mapping({})["settings"]

    assert {k: v for k, v in settings.items() if not k.startswith("knn")} == {
        "refresh_interval": "30s",
        "max_result_window": 200,
        "number_of_shards": 1,
        "number_of_replicas": 0,
    }
    assert settings["knn"] is True
    assert settings["knn.algo_param.ef_search"] == 100


@pytest.mark.parametrize(
    "settings",
    [
        {"knn": False},
        {"index.knn": False},
        {"knn.algo_param.ef_search": 10},
        {"index.knn.algo_param.ef_search": 10},
    ],
)
def test_index_settings_refuse_the_knn_keys(settings: dict) -> None:
    # A bare knn key overrode the forced index.knn / ef_search (both
    # spellings reached the index, the later one winning): knn: false made
    # every vector index unsearchable.
    from pydantic import ValidationError

    from unified_kg_rag.domain.models.config import OpenSearchIndexingConfig

    with pytest.raises(ValidationError, match="vector_search"):
        OpenSearchIndexingConfig(index_settings=settings)


def test_vector_search_refuses_a_key_it_does_not_read() -> None:
    # Misspelled, a parameter kept its default without a word.
    from pydantic import ValidationError

    from unified_kg_rag.domain.models.config import OpenSearchIndexingConfig

    with pytest.raises(ValidationError, match=r"unknown keys: ef_serach \(known: ef_"):
        OpenSearchIndexingConfig(vector_search={"ef_serach": 200})
    known = {"name": "hnsw", "engine": "faiss", "space_type": "l2", "ef_search": 200}
    assert OpenSearchIndexingConfig(vector_search=known).vector_search == known


def test_index_settings_refuse_one_setting_spelled_twice() -> None:
    from pydantic import ValidationError

    from unified_kg_rag.domain.models.config import OpenSearchIndexingConfig

    with pytest.raises(ValidationError, match="twice"):
        OpenSearchIndexingConfig(
            index_settings={"max_result_window": 200, "index.max_result_window": 300}
        )


def test_index_settings_flatten_a_nested_index_map() -> None:
    # A nested "index" map (as OpenSearch takes it) skipped the knn,
    # spelling and limit checks; it is read as its flat keys.
    from pydantic import ValidationError

    from unified_kg_rag.domain.models.config import OpenSearchIndexingConfig

    config = OpenSearchIndexingConfig(
        index_settings={"index": {"max_result_window": 50}, "number_of_shards": 1}
    )
    assert config.index_settings == {
        "number_of_shards": 1,
        "index.max_result_window": 50,
    }
    for refused, match in (
        ({"index": {"knn": False}}, "vector_search"),
        ({"index": {"refresh_interval": "1s"}, "refresh_interval": "2s"}, "twice"),
        (
            {"index": {"refresh_interval": "1s"}, "index.refresh_interval": "2s"},
            "twice \\(nested and flat\\)",
        ),
    ):
        with pytest.raises(ValidationError, match=match):
            OpenSearchIndexingConfig(index_settings=refused)


@pytest.mark.parametrize("value", [0, -1, "many", 1.5, True, None])
def test_index_settings_limits_are_whole_numbers(value: object) -> None:
    # Retrieval reads them back as numbers: a bad one failed every search
    # with a raw ValueError instead of failing the config load.
    from pydantic import ValidationError

    from unified_kg_rag.domain.models.config import OpenSearchIndexingConfig

    for key in ("max_result_window", "index.max_terms_count"):
        with pytest.raises(ValidationError, match="whole number"):
            OpenSearchIndexingConfig(index_settings={key: value})
    assert OpenSearchIndexingConfig(index_settings={"max_terms_count": "300"})


def test_an_indexs_limits_are_read_once(indexer, mocker) -> None:
    # Every read and lookup of an incremental run sizes its searches by the
    # index's limits: its settings are read once per index, not once per
    # batch.
    client = mocker.MagicMock()
    client.get_index_settings.return_value = {
        "idx-1": {"index.max_result_window": "40", "index.max_terms_count": "7"}
    }
    indexer.opensearch_client = client
    for _ in range(3):
        limits = indexer._limits("idx-1")
    assert (limits.max_result_window, limits.max_terms_count) == (40, 7)
    assert client.get_index_settings.call_count == 1
