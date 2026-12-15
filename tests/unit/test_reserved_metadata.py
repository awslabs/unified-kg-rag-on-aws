# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""The metadata keys and item attributes ingestion sets come from ingestion
alone (AWS-free).

A parsed file's metadata is the file's: a PDF's information dictionary can
hold any key (``/Index``, ``/Unparsed_content_hash``), and the PDF loader
keeps it for ``PyPDFLoader`` parity. The converter moves the reserved keys a
loader returns under ``ignored_metadata``, a pre-parsed ``Document`` JSON keeps
only its own ``index`` and ``filters`` of them, and a model's ``<attributes>``
set none of the item attributes ingestion sets. This file checks each way in;
``tests/integration/test_file_metadata_keys.py`` runs the whole pipeline.
"""

from __future__ import annotations

import io
import logging
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import pytest
from hypothesis import given
from hypothesis import strategies as st
from langchain_core.documents import Document as LangChainDocument

from tests.fixtures.fakes.doc_status import FakeDocStatusStore
from tests.fixtures.loader_corpus import build_pdf
from unified_kg_rag.adapters.ingestion.document_converter import (
    convert_langchain_to_document,
)
from unified_kg_rag.adapters.ingestion.loader import DirectoryLoader
from unified_kg_rag.adapters.ingestion.parser import ParserFactory
from unified_kg_rag.application.ingestion.source_parsing import SourceFileParser
from unified_kg_rag.domain.ingestion.base_processor import BaseProcessor
from unified_kg_rag.domain.ingestion.document_identity import is_unparsed
from unified_kg_rag.domain.ingestion.seed_graph import is_seed_document
from unified_kg_rag.domain.models import (
    Config,
    DocStatusRecord,
    Document,
    InputDocument,
    PipelineContext,
    PipelineStageStatus,
    TextUnit,
)
from unified_kg_rag.shared import ConfirmationDeclinedError

pytestmark = pytest.mark.unit

# Each reserved key a file's metadata may carry, with a value of the file's
# that ingestion does not read.
_FILE_RESERVED = {
    "index": "tenant-b",
    "unparsed_content_hash": "file-hash",
    "source_kind": "seed_graph",
    "seed_graph": "file-value",
    "relative_path": "contract.txt",
    "registry_namespace": "tenant-b",
    "registry_source": "/elsewhere",
    "source_digest": "digest",
    "walked_drive_folder": True,
    "filters": {"category": "file-value"},
    "page_offsets": [[0, 9]],
    "source_directory": "/elsewhere",
    "file_extension": ".txt",
    "file_size": 7,
}


def _pdf(path: Path, info: dict[str, str]) -> Path:
    """The loader corpus's PDF with ``info`` added to its information
    dictionary, as any PDF tool writes a custom property."""
    import pypdf

    writer = pypdf.PdfWriter(clone_from=io.BytesIO(build_pdf()))
    writer.add_metadata(info)
    with path.open("wb") as handle:
        writer.write(handle)
    return path


# -- Parsed files ---------------------------------------------------------------


def test_a_loaders_reserved_keys_are_moved_aside() -> None:
    page = LangChainDocument(
        page_content="Vendor ships.", metadata={"title": "Terms", **_FILE_RESERVED}
    )

    document = convert_langchain_to_document([page], "a.txt")

    assert document.metadata["title"] == "Terms"
    assert not set(_FILE_RESERVED) & set(document.metadata)
    # Kept for inspection, under one key no stage reads.
    assert document.metadata["ignored_metadata"] == _FILE_RESERVED
    assert not is_unparsed(document) and not is_seed_document(document)


def test_the_configured_namespace_is_a_parsed_documents_only_index() -> None:
    page = LangChainDocument(page_content="Vendor ships.", metadata={"index": "x"})

    document = convert_langchain_to_document([page], "a.txt", index_value="tenant-a")

    assert document.metadata["index"] == "tenant-a"
    assert document.metadata["ignored_metadata"] == {"index": "x"}


@given(
    st.dictionaries(
        st.sampled_from([*_FILE_RESERVED, "title", "author", "ignored_metadata"]),
        st.text(max_size=8),
    ),
    st.sampled_from([None, "tenant-a"]),
)
def test_whatever_a_loader_returns_ingestion_sets_its_keys(
    given_metadata: dict[str, str], index_value: str | None
) -> None:
    page = LangChainDocument(page_content="Vendor ships.", metadata=given_metadata)

    metadata = convert_langchain_to_document(
        [page], "a.txt", index_value=index_value
    ).metadata

    # Only what the converter sets itself: the configured namespace, and the
    # values it ignored.
    owned = {"index", "ignored_metadata", "page_offsets"}
    assert metadata.get("index") == index_value
    assert "page_offsets" not in metadata
    assert {k: v for k, v in metadata.items() if k not in owned} == {
        k: v for k, v in given_metadata.items() if k in ("title", "author")
    }


def test_a_pdf_information_dictionary_sets_no_key_of_ingestion(tmp_path) -> None:
    path = _pdf(
        tmp_path / "memo.pdf",
        {"/Index": "tenant-b", "/Unparsed_content_hash": "file-hash"},
    )

    document = ParserFactory.create_parser(path, Config()).parse_file(path)

    assert "index" not in document.metadata
    assert not is_unparsed(document)
    assert document.metadata["title"] == "Synthetic supply terms"
    assert document.metadata["ignored_metadata"] == {
        "index": "tenant-b",
        "unparsed_content_hash": "file-hash",
    }


def test_the_parsing_stage_names_the_files_and_keys_not_the_values(
    tmp_path, caplog
) -> None:
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    pdf = _pdf(corpus / "memo.pdf", {"/Index": "file-value-7"})
    (corpus / "notes.txt").write_text("Buyer pays.", encoding="utf-8")
    parser = SourceFileParser(Config(), corpus)

    with caplog.at_level(logging.WARNING):
        documents, failed = parser.parse([pdf, corpus / "notes.txt"])

    assert failed == []
    assert documents[pdf].metadata.get("index") is None
    (record,) = [r for r in caplog.records if "metadata keys" in r.getMessage()]
    assert record.levelno == logging.WARNING
    message = record.getMessage()
    assert "index: 1" in message and "memo.pdf" in message
    assert "notes.txt" not in message
    # The value is the file's text: never logged.
    assert "file-value-7" not in message


# -- Pre-parsed Document JSON ---------------------------------------------------


def test_a_pre_parsed_document_keeps_its_index_and_filters_only(
    tmp_path, caplog
) -> None:
    (tmp_path / "doc.json").write_text(
        Document(
            page_content="Vendor ships.",
            document_id="d1",
            file_name="doc.txt",
            file_path="/elsewhere/doc.txt",
            metadata={
                "index": "tenant-b",
                "filters": {"category": "terms"},
                "unparsed_content_hash": "file-hash",
                "source_kind": "seed_graph",
                "seed_graph": "file-value",
                # What the parsing stage's export kept of the file.
                "ignored_metadata": {"index": "Chapter 3"},
            },
        ).model_dump_json(),
        encoding="utf-8",
    )

    with caplog.at_level(logging.WARNING):
        (document,) = DirectoryLoader(tmp_path).load()

    # Its own index and filters place and filter it.
    assert document.metadata["index"] == "tenant-b"
    assert document.metadata["filters"] == {"category": "terms"}
    # Only the run makes a stand-in for a file it did not parse or a seed
    # graph's shard.
    assert not is_unparsed(document) and not is_seed_document(document)
    assert document.metadata["ignored_metadata"] == {
        "seed_graph": "file-value",
        "source_kind": "seed_graph",
        "unparsed_content_hash": "file-hash",
        "ignored_metadata": {"index": "Chapter 3"},
    }
    assert any(
        "doc.json" in r.getMessage() and "unparsed_content_hash" in r.getMessage()
        for r in caplog.records
        if r.levelno == logging.WARNING
    )


# -- Documents given from memory ------------------------------------------------


@pytest.mark.parametrize("key", ["seed_graph", "source_kind", "unparsed_content_hash"])
def test_an_input_document_may_not_give_a_key_of_the_runs_state(key: str) -> None:
    with pytest.raises(ValueError, match="set by ingestion"):
        InputDocument(id="a.txt", text="Vendor ships.", metadata={key: "x"})


@pytest.mark.parametrize(
    "key", ["ignored_metadata", "page_offsets", "source_digest", "walked_drive_folder"]
)
def test_an_input_document_still_gives_the_keys_it_gave(key: str) -> None:
    # None of them places a document or makes it a stand-in or a seed shard.
    document = InputDocument(id="a.txt", text="Vendor ships.", metadata={key: "x"})

    assert document.metadata == {key: "x"}


# -- Model output ---------------------------------------------------------------


_ITEM_KEYS = [
    "index",
    "filters",
    "seed_properties",
    "entity_keys",
    "text_unit_weights",
    "summarized_from",
    "summarized_with",
]


def _attributes(key: str) -> list[dict[str, object]]:
    # Two sibling <attributes> elements parse to a list (one parses to a dict).
    return [{"key": key, "value": "model-value"}, {"key": "role", "value": "site"}]


@pytest.mark.parametrize("key", _ITEM_KEYS)
def test_a_model_written_attribute_of_ingestion_is_ignored(key: str) -> None:
    processor = BaseProcessor(Config())
    unit = TextUnit(id="t1", text="Kestrel Depot is closed.")

    entity = processor.parse_entity_data(
        {"name": "Kestrel Depot", "attributes": _attributes(key)}, unit
    )
    relationship = processor.parse_relationship_data(
        {
            "source": "Kestrel Depot",
            "target": "Acme",
            "type": "SUPPLIES",
            "attributes": _attributes(key),
        },
        unit,
        entity_name_to_id={},
    )

    assert entity is not None and relationship is not None
    for item in (entity, relationship):
        assert key not in item.attributes
        # The model's own attributes stay.
        assert item.attributes["role"] == "site"


def test_a_text_units_placement_still_reaches_its_items() -> None:
    processor = BaseProcessor(Config())
    unit = TextUnit(
        id="t1",
        text="Kestrel Depot is closed.",
        attributes={"index": "tenant-a", "filters": {"file": "a.txt"}},
    )

    entity = processor.parse_entity_data(
        {"name": "Kestrel Depot", "attributes": _attributes("index")}, unit
    )

    assert entity is not None
    assert entity.attributes["index"] == "tenant-a"
    assert entity.attributes["filters"] == {"file": "a.txt"}


# -- A reset of a namespace the run does not lease -------------------------------


def _reset_stage(store: FakeDocStatusStore, confirm):
    from unified_kg_rag.application.ingestion.pipeline_stages import (
        DocumentLoadingStage,
    )

    config = Config()
    config.providers.doc_status.enabled = True
    config.indexing.reset = True
    stage = DocumentLoadingStage.__new__(DocumentLoadingStage)
    stage.config = config  # type: ignore[attr-defined]
    stage._doc_status = store  # type: ignore[attr-defined]
    stage.loader = SimpleNamespace(source_directory=Path("/"))  # type: ignore[attr-defined]
    stage.confirm = confirm  # type: ignore[attr-defined]
    return stage


def _context() -> PipelineContext:
    return PipelineContext(
        pipeline_id="pid",
        config={},
        status=PipelineStageStatus.RUNNING,
        start_time=datetime(2026, 1, 1),
        source_directory="/",
    )


def _corpus() -> list[Document]:
    # A pre-parsed document indexed under its own index value (documented),
    # beside one of the run's namespace.
    return [
        Document(
            page_content="Vendor ships.",
            document_id="a",
            file_name="a.txt",
            file_path="/a.txt",
        ),
        Document(
            page_content="Buyer pays.",
            document_id="b",
            file_name="b.txt",
            file_path="/b.txt",
            metadata={"index": "tenant-b"},
        ),
    ]


def test_a_reset_that_would_rebuild_another_namespace_stops_unasked() -> None:
    stage = _reset_stage(FakeDocStatusStore(), confirm=None)

    with pytest.raises(ConfirmationDeclinedError, match="tenant-b"):
        stage._apply_incremental_filter(_corpus(), _context())


def test_a_confirmed_reset_of_another_namespace_names_it(caplog) -> None:
    asked: list[str] = []
    stage = _reset_stage(FakeDocStatusStore(), lambda q: asked.append(q) or True)

    with caplog.at_level(logging.WARNING):
        kept, _ = stage._apply_incremental_filter(_corpus(), _context())

    assert len(kept) == 2
    (question,) = asked
    assert "tenant-b" in question and "write lease" in question
    assert any(
        "tenant-b" in r.getMessage()
        for r in caplog.records
        if r.levelno == logging.WARNING
    )


def test_a_reset_of_the_runs_namespace_alone_asks_nothing() -> None:
    stage = _reset_stage(FakeDocStatusStore(), confirm=None)

    kept, _ = stage._apply_incremental_filter(_corpus()[:1], _context())

    assert len(kept) == 1


def test_a_reset_names_the_namespace_that_wrote_a_record() -> None:
    from unified_kg_rag.application.ingestion import incremental

    store = FakeDocStatusStore()
    # A record of namespace tenant-b that a run of namespace default wrote.
    store.put(
        DocStatusRecord(
            doc_id="tenant-b#1",
            content_hash="h",
            file_path="memo.pdf",
            scope="default|/corpus-a",
        )
    )
    asked: list[str] = []

    incremental._confirm_reset_of_other_scopes(
        lambda: store, "tenant-b", "/corpus-b", lambda q: asked.append(q) or True
    )

    (question,) = asked
    assert "default|/corpus-a (1)" in question


# -- One set of keys -------------------------------------------------------------


def test_every_constant_naming_a_reserved_key_is_in_the_set(tmp_path) -> None:
    from unified_kg_rag.domain.ingestion.document_identity import (
        REGISTRY_NAMESPACE_KEY,
        REGISTRY_SOURCE_KEY,
        RELATIVE_PATH_KEY,
        SOURCE_DIGEST_KEY,
        UNPARSED_CONTENT_HASH_KEY,
    )
    from unified_kg_rag.domain.ingestion.pages import PAGE_OFFSETS_KEY
    from unified_kg_rag.domain.ingestion.seed_graph import (
        SeedShard,
        seed_document,
    )
    from unified_kg_rag.domain.models import Constants
    from unified_kg_rag.domain.models.document import (
        IGNORED_METADATA_KEY,
        RESERVED_METADATA_KEYS,
        RUN_METADATA_KEYS,
    )
    from unified_kg_rag.domain.retrieval.source_fields import (
        WALKED_DRIVE_FOLDER_KEY,
    )

    named = {
        Constants.INDEX.value,
        Constants.FILTERS.value,
        IGNORED_METADATA_KEY,
        PAGE_OFFSETS_KEY,
        REGISTRY_NAMESPACE_KEY,
        REGISTRY_SOURCE_KEY,
        RELATIVE_PATH_KEY,
        SOURCE_DIGEST_KEY,
        UNPARSED_CONTENT_HASH_KEY,
        WALKED_DRIVE_FOLDER_KEY,
    }
    # The keys a seed graph's shard and the directory loader set.
    shard = SeedShard(
        index=0, relative_path="seed_graphs/s/0000-of-0001.jsonl", page_content="{}"
    )
    named |= set(seed_document(shard, "s", {}).metadata)
    (tmp_path / "d.json").write_text(
        Document(
            page_content="x", document_id="d", file_name="d", file_path="d"
        ).model_dump_json(),
        encoding="utf-8",
    )
    (loaded,) = DirectoryLoader(tmp_path).load()
    named |= set(loaded.metadata)

    assert named == RESERVED_METADATA_KEYS
    assert RUN_METADATA_KEYS <= RESERVED_METADATA_KEYS
    assert set(_FILE_RESERVED) | {IGNORED_METADATA_KEY} == RESERVED_METADATA_KEYS


def test_every_constant_naming_an_item_attribute_of_ingestion_is_in_the_set() -> None:
    from unified_kg_rag.adapters.ingestion.description_summarizer import (
        SUMMARIZED_FROM_ATTRIBUTE,
        SUMMARIZED_WITH_ATTRIBUTE,
    )
    from unified_kg_rag.domain.ingestion.base_processor import (
        RESERVED_ITEM_ATTRIBUTES,
        SEED_PROPERTIES_ATTRIBUTE,
    )
    from unified_kg_rag.domain.ingestion.graph_resolver import ENTITY_KEYS_ATTRIBUTE
    from unified_kg_rag.domain.ingestion.relationship_weights import (
        TEXT_UNIT_WEIGHTS_ATTRIBUTE,
    )
    from unified_kg_rag.domain.models import Constants

    assert RESERVED_ITEM_ATTRIBUTES == {
        Constants.INDEX.value,
        Constants.FILTERS.value,
        SEED_PROPERTIES_ATTRIBUTE,
        ENTITY_KEYS_ATTRIBUTE,
        TEXT_UNIT_WEIGHTS_ATTRIBUTE,
        SUMMARIZED_FROM_ATTRIBUTE,
        SUMMARIZED_WITH_ATTRIBUTE,
    }
    assert set(_ITEM_KEYS) == RESERVED_ITEM_ATTRIBUTES
