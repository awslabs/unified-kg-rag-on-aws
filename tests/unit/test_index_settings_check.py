# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""An incremental run must not write into indices built for other settings.

The unchanged documents of an incremental run are not rewritten, so after a
change of the embedding model (or dimension) their old vectors would sit next
to the new ones in the live indices; after a change of the languages the live
text fields keep their analyzers (a newly translated language is mapped as a
keyword); and an index a run with the registry off built holds documents the
registry does not describe. The OpenSearch indexer records its settings in
each index's ``_meta`` and ``check_index_settings`` refuses a mismatch.
AWS-free: the indexer runs against an in-memory stand-in for the OpenSearch
client.
"""

from __future__ import annotations

import copy
import fnmatch
from datetime import datetime
from typing import Any

import pytest

from tests.fixtures.doc_status_records import all_records
from tests.fixtures.fakes.doc_status import FakeDocStatusStore
from tests.fixtures.fakes.embeddings import HashingEmbeddingFactory
from tests.fixtures.fakes.stores import FakeGraphStore
from unified_kg_rag.adapters.storage import opensearch_indexer as module
from unified_kg_rag.adapters.storage.opensearch_indexer import OpenSearchIndexer
from unified_kg_rag.application.ingestion.incremental import check_document_filters
from unified_kg_rag.domain.ingestion.delta_detector import document_doc_id
from unified_kg_rag.domain.models import (
    Config,
    DocStatus,
    DocStatusRecord,
    Document,
    DocumentDelta,
    EmbeddingModelId,
    Entity,
    PipelineContext,
    PipelineStageStatus,
    TextUnit,
)
from unified_kg_rag.domain.models.config import DEFAULT_LANGUAGE_ANALYZERS
from unified_kg_rag.shared import ConfigurationError
from unified_kg_rag.shared import logging as shared_logging

pytestmark = pytest.mark.unit

_TITAN = EmbeddingModelId.TITAN_EMBED_V2.value
_COHERE = EmbeddingModelId.EMBED_MULTILINGUAL_V3.value


class _FakeOpenSearchClient:
    """Indices with their mappings, aliases and the documents written."""

    def __init__(self) -> None:
        self.mappings: dict[str, dict[str, Any]] = {}
        self.aliases: dict[str, str] = {}
        self.documents: dict[str, list[dict[str, Any]]] = {}

    def create_index(
        self, index: str, body: dict[str, Any], *, exist_ok: bool = True
    ) -> None:
        self.mappings.setdefault(index, copy.deepcopy(body["mappings"]))

    def get_index_mappings(self, index_name: str) -> dict[str, Any]:
        return copy.deepcopy(self.mappings[index_name])

    def put_index_meta(self, index_name: str, meta: dict[str, Any]) -> None:
        self.mappings[index_name]["_meta"] = copy.deepcopy(meta)

    def put_index_mapping(self, index_name: str, body: dict[str, Any]) -> None:
        body = copy.deepcopy(body)
        self.mappings[index_name]["properties"].update(body.pop("properties"))
        self.mappings[index_name].update(body)

    def update_alias(
        self, alias_name: str, new_index_name: str, remove_pattern: str | None = None
    ) -> None:
        self.aliases[alias_name] = new_index_name

    def get_index_name_by_alias(self, alias_name: str) -> str | None:
        return self.aliases.get(alias_name)

    def get_indices_by_alias(self, alias_name: str) -> list[str]:
        index = self.aliases.get(alias_name)
        return [index] if index else []

    def get_aliases_by_index(self, index_pattern: str) -> dict[str, list[str]]:
        return {
            name: sorted(a for a, i in self.aliases.items() if i == name)
            # A copy: the indexer's threads add indices meanwhile.
            for name in list(self.mappings)
            if fnmatch.fnmatch(name, index_pattern)
        }

    def bulk_index(
        self, index: str, documents: list[dict[str, Any]], refresh: bool = False
    ) -> dict[str, Any]:
        self.documents.setdefault(index, []).extend(documents)
        return {"errors": False, "items": []}

    def close(self) -> None:
        return None


def _indexer(
    mocker,
    client: _FakeOpenSearchClient,
    model_id: str = _TITAN,
    dimension: int = 8,
    translation: dict[str, Any] | None = None,
) -> OpenSearchIndexer:
    mocker.patch.object(module, "OpenSearchClient", return_value=client)
    config = Config(
        models={"embedding": {"model_id": model_id}},
        processing={"translation": translation or {}},
    )
    return OpenSearchIndexer(
        config, embedding_factory=HashingEmbeddingFactory(dimensions=dimension)
    )


def _unit(unit_id: str = "t-1", suffix: str | None = None) -> TextUnit:
    return TextUnit(
        id=unit_id,
        text="Vendor ships to Buyer.",
        document_ids=["doc-1"],
        attributes={"index": suffix} if suffix else None,
    )


def test_index_records_the_embedding_model_and_dimension(mocker) -> None:
    client = _FakeOpenSearchClient()
    _indexer(mocker, client, _TITAN, 8).upsert_text_units([_unit()])

    (mappings,) = client.mappings.values()
    # Only an incremental run upserts, so the registry tracks the index.
    assert mappings["_meta"] == {
        "embedding_model_id": _TITAN,
        "embedding_dimension": 8,
        "doc_status_registry": True,
    }


@pytest.mark.parametrize("tracked", [True, False, None])
def test_full_build_records_whether_the_registry_tracks_it(
    mocker, tracked: bool | None
) -> None:
    client = _FakeOpenSearchClient()
    indexer = _indexer(mocker, client)
    if tracked is not None:
        indexer.set_doc_status_tracking(tracked)
    indexer.index_text_units([_unit()])

    (mappings,) = client.mappings.values()
    assert mappings["_meta"].get("doc_status_registry") is tracked


def test_same_embedding_settings_pass(mocker) -> None:
    client = _FakeOpenSearchClient()
    _indexer(mocker, client, _TITAN, 8).upsert_text_units([_unit()])

    _indexer(mocker, client, _TITAN, 8).check_index_settings("default")


@pytest.mark.parametrize(
    ("model_id", "dimension", "message"),
    [
        (_COHERE, 8, f"model '{_TITAN}' \\(dimension 8\\), but this run embeds "),
        (_TITAN, 16, "dimension 8\\), but .*\\(dimension 16\\)"),
    ],
)
def test_other_embedding_settings_fail_with_the_reset_remedy(
    mocker, model_id: str, dimension: int, message: str
) -> None:
    client = _FakeOpenSearchClient()
    _indexer(mocker, client, _TITAN, 8).upsert_text_units([_unit()])

    changed = _indexer(mocker, client, model_id, dimension)
    with pytest.raises(ConfigurationError, match=message) as raised:
        changed.check_index_settings("default")
    assert "indexing.reset: true" in str(raised.value)


def _drop_meta(client: _FakeOpenSearchClient) -> None:
    for mappings in client.mappings.values():
        del mappings["_meta"]


def test_an_index_without_recorded_settings_is_refused(mocker) -> None:
    # An earlier release built it (no _meta): this release does not read it.
    client = _FakeOpenSearchClient()
    _indexer(mocker, client).upsert_text_units([_unit()])
    _drop_meta(client)

    with pytest.raises(ConfigurationError, match="earlier release.*indexing.reset"):
        _indexer(mocker, client).check_index_settings("default")


_ENGLISH = {"enabled": True, "source_language": "en", "target_language": "en"}


@pytest.mark.parametrize(
    ("before", "after", "message"),
    [
        # A newly translated language: its field would be mapped as keyword.
        (
            _ENGLISH,
            {**_ENGLISH, "additional_target_languages": ["ja"]},
            "'translated_text_ja' is not mapped",
        ),
        # Another corpus language: every analyzed field keeps 'english'.
        (
            {"enabled": False, "source_language": "en", "target_language": "en"},
            {"enabled": False, "source_language": "ko", "target_language": "ko"},
            "'text' uses 'english' \\(needs 'nori'\\)",
        ),
    ],
)
def test_other_language_settings_fail_with_the_reset_remedy(
    mocker, before: dict[str, Any], after: dict[str, Any], message: str
) -> None:
    client = _FakeOpenSearchClient()
    _indexer(mocker, client, translation=before).upsert_text_units([_unit()])

    _indexer(mocker, client, translation=before).check_index_settings("default")
    changed = _indexer(mocker, client, translation=after)
    with pytest.raises(ConfigurationError, match=message) as raised:
        changed.check_index_settings("default")
    assert "indexing.reset: true" in str(raised.value)


# The default analyzers before ja, zh, de, es, fr, it, pt and ru had one.
_EN_KO_ANALYZERS = {"en": "english", "ko": "nori"}


def _japanese_indexer(
    mocker, client: Any, language_analyzers: dict[str, str] | None = None
) -> OpenSearchIndexer:
    mocker.patch.object(module, "OpenSearchClient", return_value=client)
    opensearch = (
        {} if language_analyzers is None else {"language_analyzers": language_analyzers}
    )
    config = Config(
        processing={
            "translation": {
                "enabled": False,
                "source_language": "ja",
                "target_language": "ja",
            }
        },
        indexing={"opensearch": opensearch},
    )
    return OpenSearchIndexer(
        config, embedding_factory=HashingEmbeddingFactory(dimensions=8)
    )


def test_an_index_built_before_the_default_named_its_language_keeps_it(
    mocker, caplog
) -> None:
    # A Japanese corpus indexed when ja had no default analyzer got
    # 'standard'; the default is 'cjk' now, which a live field cannot take.
    # The default alone does not stop the run: the fields keep 'standard',
    # and one WARNING names them.
    client = _FakeOpenSearchClient()
    _japanese_indexer(mocker, client, _EN_KO_ANALYZERS).upsert_text_units([_unit()])
    caplog.clear()
    mocker.patch.object(shared_logging, "_warned_once", set())

    with caplog.at_level("WARNING", logger=module.__name__):
        _japanese_indexer(mocker, client).check_index_settings("default")
        # A run checks a suffix more than once (named, or None for the
        # default): one WARNING all the same.
        _japanese_indexer(mocker, client).check_index_settings(None)

    warnings = [r.getMessage() for r in caplog.records if "analyzer" in r.getMessage()]
    assert len(warnings) == 1
    assert "'text' keeps 'standard' ('cjk')" in warnings[0]
    assert "indexing.reset: true" in warnings[0]


def test_an_analyzer_the_user_set_stops_an_index_built_otherwise(mocker) -> None:
    # The map the user set gives the language another analyzer than the
    # default's: it is followed.
    client = _FakeOpenSearchClient()
    _japanese_indexer(mocker, client, _EN_KO_ANALYZERS).upsert_text_units([_unit()])
    explicit = {"en": "english", "ja": "kuromoji"}

    with pytest.raises(
        ConfigurationError, match="'text' uses 'standard' \\(needs 'kuromoji'\\)"
    ) as raised:
        _japanese_indexer(mocker, client, explicit).check_index_settings("default")
    message = str(raised.value)
    assert "other language settings" in message
    assert "indexing.reset: true" in message
    assert "indexing.opensearch.language_analyzers" in message


@pytest.mark.parametrize(
    "language_analyzers",
    [
        # What the CDK stack's one variable makes of the map
        # (UKR__INDEXING__OPENSEARCH__LANGUAGE_ANALYZERS__KO=cjk_script_split).
        {**DEFAULT_LANGUAGE_ANALYZERS, "ko": "cjk_script_split"},
        # A map the user set that names the language with the default's
        # value.
        {"en": "english", "ja": "cjk"},
    ],
    ids=["another-language-set", "default-value"],
)
def test_a_map_set_with_the_languages_default_keeps_its_stored_fields(
    mocker, caplog, language_analyzers: dict[str, str]
) -> None:
    # Regression: setting any key of the map counted as setting every
    # language, so a deployed stack (which sets ko) stopped every namespace
    # built before the default named its language.
    client = _FakeOpenSearchClient()
    _japanese_indexer(mocker, client, _EN_KO_ANALYZERS).upsert_text_units([_unit()])
    mocker.patch.object(shared_logging, "_warned_once", set())

    with caplog.at_level("WARNING", logger=module.__name__):
        _japanese_indexer(mocker, client, language_analyzers).check_index_settings(
            "default"
        )

    assert "'text' keeps 'standard' ('cjk')" in caplog.text


def test_a_korean_index_built_with_cjk_stops_for_cjk_script_split(mocker) -> None:
    # The CDK stacks mapped ko to cjk before cjk_script_split: their Korean
    # indices need one reset (CHANGELOG Upgrading), and the run says so
    # before any write rather than mixing two tokenizations in one field.
    client = _FakeOpenSearchClient()
    korean = {"enabled": False, "source_language": "ko", "target_language": "ko"}
    built = _indexer(mocker, client, translation=korean)
    built.opensearch_config.language_analyzers = {"ko": "cjk"}
    built.analyzer = "cjk"
    built.upsert_text_units([_unit()])
    upgraded = _indexer(mocker, client, translation=korean)
    upgraded.opensearch_config.language_analyzers = {"ko": "cjk_script_split"}
    upgraded.analyzer = "cjk_script_split"

    with pytest.raises(
        ConfigurationError, match="'text' uses 'cjk' \\(needs 'cjk_script_split'\\)"
    ) as raised:
        upgraded.check_index_settings("default")
    assert "indexing.reset: true" in str(raised.value)


def test_a_default_analyzer_keeps_no_field_of_another_language(mocker) -> None:
    # The stored analyzer is another language's ('english' of an English
    # corpus now Dutch): the index was built for other text, not before the
    # default named the language, so the run stops as for any language
    # change.
    client = _FakeOpenSearchClient()
    english = {"enabled": False, "source_language": "en", "target_language": "en"}
    _indexer(mocker, client, translation=english).upsert_text_units([_unit()])
    dutch = {"enabled": False, "source_language": "nl", "target_language": "nl"}

    with pytest.raises(
        ConfigurationError, match="'text' uses 'english' \\(needs 'dutch'\\)"
    ):
        _indexer(mocker, client, translation=dutch).check_index_settings("default")


def test_a_newly_mapped_language_keeps_its_standard_fields(mocker, caplog) -> None:
    # Dutch was analyzed by 'standard' before the default map gave it
    # 'dutch' (BUILT_IN_ANALYZERS).
    client = _FakeOpenSearchClient()
    dutch = {"enabled": False, "source_language": "nl", "target_language": "nl"}
    mocker.patch.object(module, "OpenSearchClient", return_value=client)
    before = Config(
        processing={"translation": dutch},
        indexing={"opensearch": {"language_analyzers": {"en": "english"}}},
    )
    OpenSearchIndexer(
        before, embedding_factory=HashingEmbeddingFactory(dimensions=8)
    ).upsert_text_units([_unit()])
    mocker.patch.object(shared_logging, "_warned_once", set())

    with caplog.at_level("WARNING", logger=module.__name__):
        _indexer(mocker, client, translation=dutch).check_index_settings("default")

    assert "'text' keeps 'standard' ('dutch')" in caplog.text


def test_a_field_keeps_its_analyzer_by_its_own_language(mocker, caplog) -> None:
    # Regression: the keep rule asked every analyzed language the field's
    # analyzer names. A Dutch corpus translated to Afrikaans, built with a
    # map that set 'af: dutch' (so 'nl' got 'standard'), stopped on 'text'
    # once the default map named 'nl', since 'af' (no default) also names
    # 'dutch'. 'text' holds Dutch alone.
    client = _FakeOpenSearchClient()
    nl = {
        "enabled": True,
        "source_language": "nl",
        "target_language": "en",
        "additional_target_languages": ["af"],
    }
    mocker.patch.object(module, "OpenSearchClient", return_value=client)
    before = Config(
        processing={"translation": nl},
        indexing={
            "opensearch": {"language_analyzers": {"en": "english", "af": "dutch"}}
        },
    )
    OpenSearchIndexer(
        before, embedding_factory=HashingEmbeddingFactory(dimensions=8)
    ).upsert_text_units([_unit()])
    mocker.patch.object(shared_logging, "_warned_once", set())
    after = Config(processing={"translation": nl})
    analyzers = after.indexing.opensearch.language_analyzers
    after.indexing.opensearch.language_analyzers = {**analyzers, "af": "dutch"}

    with caplog.at_level("WARNING", logger=module.__name__):
        OpenSearchIndexer(
            after, embedding_factory=HashingEmbeddingFactory(dimensions=8)
        ).check_index_settings("default")

    assert "'text' keeps 'standard' ('dutch')" in caplog.text
    assert "translated_text_af" not in caplog.text


def test_an_engine_that_analyzes_both_alike_takes_the_old_index(mocker) -> None:
    # The embedded engine's 'standard' and 'cjk' are one analyzer.
    client = _FakeOpenSearchClient()
    _japanese_indexer(mocker, client, _EN_KO_ANALYZERS).upsert_text_units([_unit()])
    client.analyzes_alike = lambda first, second: {first, second} <= {  # type: ignore[attr-defined]
        "standard",
        "cjk",
    }

    _japanese_indexer(mocker, client).check_index_settings("default")


def test_dropped_language_still_passes(mocker) -> None:
    # The unchanged documents keep the field; nothing new is mapped.
    client = _FakeOpenSearchClient()
    with_ja = {**_ENGLISH, "additional_target_languages": ["ja"]}
    _indexer(mocker, client, translation=with_ja).upsert_text_units([_unit()])

    _indexer(mocker, client, translation=_ENGLISH).check_index_settings("default")


def test_index_built_without_the_registry_fails_with_the_reset_remedy(
    mocker,
) -> None:
    client = _FakeOpenSearchClient()
    untracked = _indexer(mocker, client)
    untracked.set_doc_status_tracking(False)
    untracked.index_text_units([_unit()])

    with pytest.raises(ConfigurationError, match="registry off") as raised:
        _indexer(mocker, client).check_index_settings("default")
    assert "indexing.reset: true" in str(raised.value)

    # A reset with the registry on rebuilds it tracked.
    tracked = _indexer(mocker, client)
    tracked.set_doc_status_tracking(True)
    tracked.index_text_units([_unit()])
    _indexer(mocker, client).check_index_settings("default")


def test_check_is_scoped_to_the_suffix(mocker) -> None:
    client = _FakeOpenSearchClient()
    _indexer(mocker, client, _TITAN, 8).upsert_text_units([_unit(suffix="old")])

    changed = _indexer(mocker, client, _COHERE, 8)
    changed.check_index_settings("new")  # nothing indexed there yet
    with pytest.raises(ConfigurationError):
        changed.check_index_settings("old")


def _with_filter_types(mocker, **types: str) -> _FakeOpenSearchClient:
    """Live indices of text units and entities, each filter key of ``types``
    mapped as that type, as a first value of it did before the filter
    templates (an object at any time)."""
    client = _FakeOpenSearchClient()
    indexer = _indexer(mocker, client)
    indexer.upsert_text_units([_unit()])
    indexer.upsert_entities([Entity(id="e-1", name="Vendor")])
    for mappings in client.mappings.values():
        fields = {
            key: (
                {"properties": {"name": {"type": "keyword"}}}
                if kind == "object"
                else {"type": kind}
            )
            for key, kind in types.items()
        }
        properties = mappings["properties"]
        properties.update({f"attr_{key}": field for key, field in fields.items()})
        attributes = properties.setdefault("attributes", {})
        attributes.setdefault("properties", {})["filters"] = {"properties": fields}
    return client


def test_documents_whose_filter_a_live_index_maps_as_an_object_are_refused(
    mocker,
) -> None:
    # Regression: the run removed what it had stored of each such document,
    # OpenSearch then refused the new items ("mapper_parsing_exception"), and
    # after enough failed runs one completed over an empty namespace.
    client = _with_filter_types(mocker, team="object", year="long", site="keyword")
    indexer = _indexer(mocker, client)

    with pytest.raises(ConfigurationError) as raised:
        indexer.check_document_filters({"site", "team"}, "default")
    message = str(raised.value)
    assert any(f"index '{name}'" in message for name in client.mappings)
    assert "attr_team, attributes.filters.team as an object" in message
    assert "indexing.reset: true" in message
    assert "site" not in message

    # Documents that give another key are taken, one whose name holds or
    # begins the object's too, and so is another namespace's document.
    indexer.check_document_filters({"site", "year", "team_name", "tea"}, "default")
    indexer.check_document_filters(set(), "default")
    indexer.check_document_filters({"team"}, "other")


def test_the_settings_check_names_the_filters_a_live_index_types(
    mocker, caplog
) -> None:
    # Whether or not a document of the run gives the key: those that failed
    # too often are not read again, and only this names the remedy.
    client = _with_filter_types(mocker, team="object", year="long", site="keyword")
    with caplog.at_level("WARNING"):
        _indexer(mocker, client).check_index_settings("default")
    lines = [r.getMessage() for r in caplog.records]
    for name in client.mappings:
        (as_object,) = [m for m in lines if name in m and "as an object" in m]
        assert "attr_team, attributes.filters.team as" in as_object
        (as_number,) = [m for m in lines if name in m and "as a number or" in m]
        assert "attr_year, attributes.filters.year as" in as_number
        assert "indexing.reset: true" in as_object and "site" not in as_object


def test_the_filters_of_a_run_are_checked_in_the_namespace_of_each_document() -> None:
    asked: dict[str | None, set[str]] = {}

    class _Indexer:
        def check_document_filters(self, keys: set[str], suffix: str | None) -> None:
            assert suffix not in asked
            asked[suffix] = keys

    def document(name: str, metadata: dict[str, Any]) -> Document:
        return Document(
            page_content="x",
            document_id=name,
            file_name=name,
            file_path=name,
            metadata=metadata,
        )

    check_document_filters(
        _Indexer(),  # type: ignore[arg-type]
        [
            document("a", {"filters": {"team": "blue", "year": 2024, "note": None}}),
            document("b", {"filters": {"flag": False, "tags": [None, "x"]}}),
            # An object field takes these: they name no type.
            document("c", {"filters": {"none": None, "empty": [], "nulls": [[None]]}}),
            document("d", {"filters": {"site": "Depot"}, "index": "other"}),
            document("e", {}),
        ],
    )
    assert asked == {None: {"team", "year", "flag", "tags"}, "other": {"site"}}


def _stage_context(documents: list[Document], **fields: Any) -> PipelineContext:
    return PipelineContext(
        pipeline_id="pid",
        config={},
        status=PipelineStageStatus.RUNNING,
        start_time=datetime(2026, 1, 1),
        source_directory="/corpus",
        documents=documents,
        **fields,
    )


def _document(path: str) -> Document:
    return Document(
        page_content=f"synthetic text of {path}",
        document_id=f"run-{path}",
        file_name=path.rsplit("/", 1)[-1],
        file_path=path,
    )


def test_incremental_run_after_a_registry_off_build_stops_before_any_write(
    mocker,
) -> None:
    # A run with the registry off replaces the indices without touching the
    # registry; the next incremental run trusted the registry's stale records
    # ("1 new, 1 unchanged") and the graph check passed on the shared
    # entities, so the documents of the registry-off build were lost.
    from unified_kg_rag.adapters.providers import Providers
    from unified_kg_rag.application.ingestion import pipeline_stages as ps

    client = _FakeOpenSearchClient()
    graph = FakeGraphStore()
    config = Config()
    indexer = _indexer(mocker, client)

    def providers(**kwargs: Any) -> Providers:
        return Providers(
            config,
            vector_indexer_factory=lambda: indexer,
            graph_indexer_factory=lambda: graph,
            **kwargs,
        )

    old, new = _document("/old.txt"), _document("/new.txt")
    store = FakeDocStatusStore()
    store.put(
        DocStatusRecord(
            doc_id=document_doc_id(old),
            content_hash="h-old",
            status=DocStatus.PROCESSED,
            entity_ids=["e-vendor"],
            text_unit_ids=["t-old"],
        )
    )
    vendor = Entity(id="e-vendor", name="Vendor", type="ORG", text_unit_ids=["t-1"])

    # Registry off: a full build of another corpus over the same suffix.
    ps.IndexingStage(config, providers=providers())._execute_core(
        _stage_context([old], text_units=[_unit("t-1")], resolved_entities=[vendor])
    )
    assert graph.ids("entities") == {"e-vendor"}
    before = all_records(store)

    incremental = _stage_context(
        [new],
        text_units=[_unit("t-2")],
        resolved_entities=[vendor.model_copy(update={"text_unit_ids": ["t-2"]})],
    )
    incremental.incremental_delta = DocumentDelta(
        new=[document_doc_id(new)], unchanged=[document_doc_id(old)]
    )
    stage = ps.IndexingStage(
        config, doc_status=store, providers=providers(doc_status=store)
    )
    written = len(client.documents)
    with pytest.raises(ConfigurationError, match="registry off"):
        stage._execute_core(incremental)

    assert all_records(store) == before
    assert len(client.documents) == written


def test_record_build_failure_is_logged_not_raised(mocker, caplog) -> None:
    from unified_kg_rag.domain.models import IndexBuildRecord

    client = _FakeOpenSearchClient()
    indexer = _indexer(mocker, client)
    indexer.upsert_text_units([_unit()])
    mocker.patch.object(client, "put_index_meta", side_effect=RuntimeError("denied"))
    record = IndexBuildRecord(
        pipeline_id="run-1",
        mode="incremental",
        built_at=datetime(2026, 1, 1),
        documents=1,
        extraction_fingerprint="abc",
    )
    with caplog.at_level("WARNING"):
        indexer.record_build(record, "default")
    assert "Could not record the build of pipeline 'run-1'" in caplog.text


def test_an_incremental_record_keeps_the_full_build(mocker) -> None:
    # Before, an incremental run's record replaced the full build's, so the
    # manifest's document count shrank to the size of the last delta.
    from unified_kg_rag.adapters.storage.embedding_settings import (
        stored_build_record,
    )
    from unified_kg_rag.domain.models import IndexBuildRecord

    client = _FakeOpenSearchClient()
    indexer = _indexer(mocker, client)
    indexer.upsert_text_units([_unit()])

    def _record(pipeline_id: str, mode: str, documents: int) -> IndexBuildRecord:
        return IndexBuildRecord(
            pipeline_id=pipeline_id,
            mode=mode,
            built_at=datetime(2026, 1, 1),
            documents=documents,
            extraction_fingerprint="abc",
        )

    def _stored() -> dict:
        alias = indexer._get_name(indexer._index_prefixes()[0], "default")
        index = client.get_index_name_by_alias(alias)
        return stored_build_record(client.get_index_mappings(index))

    indexer.record_build(_record("full-1", "full", 100), "default")
    indexer.record_build(_record("inc-1", "incremental", 3), "default")
    indexer.record_build(_record("inc-2", "incremental", 2), "default")
    stored = _stored()
    assert (stored["pipeline_id"], stored["documents"]) == ("inc-2", 2)
    assert stored["full_build"]["pipeline_id"] == "full-1"
    assert stored["full_build"]["documents"] == 100
    indexer.record_build(_record("full-2", "full", 90), "default")
    assert _stored()["full_build"] is None
