# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""A PDF's information dictionary sets no key ingestion reads (AWS-free).

Custom entries of a PDF's information dictionary (``/Index``,
``/Unparsed_content_hash``, ``/Source_kind``) are legal PDF and any PDF tool
writes them. A file with such entries is written into the run's namespace,
with its own content hash and record, and a reset rebuilds the run's
namespace alone. A pre-parsed ``Document`` JSON sets no run-state key, and a
pipeline id whose parse was cached at the earlier stage format parses again.

The whole pipeline runs, with the scripted model, the in-memory stores and
the in-memory or moto-backed DynamoDB registry of
``test_incremental_source_scopes``; both namespaces share the stores.
"""

from __future__ import annotations

import io
from collections.abc import Iterator
from pathlib import Path

import boto3
import pytest
from moto import mock_aws

from tests.fixtures.doc_status_records import all_records
from tests.fixtures.fakes.doc_status import FakeDocStatusStore
from tests.fixtures.loader_corpus import build_pdf
from tests.integration.test_incremental_source_scopes import ScopeStack, write_corpus
from unified_kg_rag.adapters.doc_status.dynamodb import DynamoDBDocStatusStore
from unified_kg_rag.application.ingestion import pipeline_stages as ps
from unified_kg_rag.application.ingestion.pipeline import DataIngestionPipeline
from unified_kg_rag.domain.models import (
    Config,
    DocStatus,
    Document,
    PipelineConfig,
    PipelineContext,
    PipelineStageStatus,
    PipelineStageType,
)
from unified_kg_rag.ports import DocStatusPort
from unified_kg_rag.ports.indexer import BaseIndexer

pytestmark = pytest.mark.integration


@pytest.fixture(params=["fake", "dynamodb"])
def registry(request) -> Iterator[DocStatusPort]:
    """One registry table both namespaces write."""
    if request.param == "fake":
        yield FakeDocStatusStore()
        return
    with mock_aws():
        config = Config()
        config.aws.dynamodb.table_name = "test-doc-status"
        store = DynamoDBDocStatusStore(
            config, boto_session=boto3.Session(region_name="us-east-1")
        )
        _ = store.client
        yield store


TENANT_TEXT = "Vendor supplies Buyer."
NOTES_TEXT = "Bank lends to Depot."
PDF_TEXT = ("Depot stores parts.",)


def _write_pdf(path: Path, lines: tuple[str, ...], info: dict[str, str]) -> None:
    import pypdf

    writer = pypdf.PdfWriter(clone_from=io.BytesIO(build_pdf((list(lines),))))
    writer.add_metadata(info)
    with path.open("wb") as handle:
        writer.write(handle)


def _texts(stack: ScopeStack, namespace: str) -> set[str]:
    return {
        unit.text.strip()
        for unit in stack.vectors.data.get("text_units", {}).values()
        if BaseIndexer.get_suffix(unit) == namespace
    }


def _records(registry: DocStatusPort, namespace: str) -> dict[str, tuple]:
    return {
        r.doc_id: (r.file_path, r.content_hash, r.text_unit_ids, r.status)
        for r in all_records(registry)
        if r.doc_id.startswith(f"{namespace}#")
    }


def _run(stack: ScopeStack, source: Path, namespace: str | None, **kwargs):
    stack.config.processing.document_parsing.namespace = namespace
    return stack.run(source, **kwargs)


def test_a_pdf_index_entry_writes_only_the_runs_namespace(
    registry: DocStatusPort, tmp_path: Path
) -> None:
    stack = ScopeStack(registry, tmp_path)
    tenant = write_corpus(tmp_path / "corpus-b", {"contract.txt": TENANT_TEXT})
    _run(stack, tenant, "tenant-b")
    held, records = _texts(stack, "tenant-b"), _records(registry, "tenant-b")
    corpus = write_corpus(tmp_path / "corpus-a", {"notes.txt": NOTES_TEXT})
    _write_pdf(corpus / "memo.pdf", PDF_TEXT, {"/Index": "tenant-b"})

    _run(stack, corpus, None)

    assert _texts(stack, "tenant-b") == held == {TENANT_TEXT}
    assert _records(registry, "tenant-b") == records
    assert _texts(stack, "default") == {NOTES_TEXT, *PDF_TEXT}

    # A reset of the run's namespace leaves the other namespace as it was.
    stack.config.indexing.reset = True
    _run(stack, corpus, None)
    stack.config.indexing.reset = False

    assert _texts(stack, "tenant-b") == {TENANT_TEXT}
    assert _records(registry, "tenant-b") == records
    assert _texts(stack, "default") == {NOTES_TEXT, *PDF_TEXT}


def _run_pipeline_id(
    stack: ScopeStack, source: Path, stages: set[PipelineStageType] | None = None
) -> PipelineContext:
    """One run of the pipeline id ``p-resumed`` over ``source``, its stage
    cache kept across runs (``stages``: those enabled, default all)."""
    pipeline = DataIngestionPipeline(
        stack.config,
        PipelineConfig(
            stages_enabled={
                stage: stages is None or stage in stages for stage in PipelineStageType
            },
            local_directory=stack.tmp_path / "cache",
        ),
        source_directory=source,
        providers=stack.providers,
    )
    for stage in pipeline.stages:
        if isinstance(stage, ps.GraphResolutionStage):
            stage.resolver.entity_resolver.use_process_pool = False
            stage.resolver.relationship_resolver.use_process_pool = False
    return pipeline.run(source, pipeline_id="p-resumed")


def test_a_parse_cached_at_stage_format_4_is_not_resumed(
    registry: DocStatusPort, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Stage format 4 cached the parse of a pipeline id with the converter
    # that kept a loader's reserved keys (its documents hold the PDF's index),
    # in this package version.
    from unified_kg_rag.adapters.ingestion import document_converter
    from unified_kg_rag.domain.ingestion import cache_keys

    stack = ScopeStack(registry, tmp_path)
    tenant = write_corpus(tmp_path / "corpus-b", {"contract.txt": TENANT_TEXT})
    _run(stack, tenant, "tenant-b")
    held, records = _texts(stack, "tenant-b"), _records(registry, "tenant-b")
    corpus = write_corpus(tmp_path / "corpus-a", {"notes.txt": NOTES_TEXT})
    _write_pdf(corpus / "memo.pdf", PDF_TEXT, {"/Index": "tenant-b"})
    stack.config.processing.document_parsing.namespace = None
    with monkeypatch.context() as before:
        before.setattr(cache_keys, "_STAGE_FORMAT_VERSION", 4)
        before.setattr(document_converter, "ignore_metadata_keys", lambda *_: [])
        _run_pipeline_id(stack, corpus, {PipelineStageType.DOCUMENT_PARSING})

    # Resumed at format 5: the stage format moved, so the parse runs again.
    context = _run_pipeline_id(stack, corpus)

    assert context.status is PipelineStageStatus.COMPLETED
    assert _texts(stack, "tenant-b") == held == {TENANT_TEXT}
    assert _records(registry, "tenant-b") == records
    assert _texts(stack, "default") == {NOTES_TEXT, *PDF_TEXT}


def test_a_pre_parsed_document_is_not_parsed_from_its_file_path(
    tmp_path: Path,
) -> None:
    # The registry off (the default): the run reads and indexes every
    # document. The run parses the file a stand-in's file_path names; a
    # pre-parsed document is no stand-in, so the run reads its own text
    # (empty here).
    stack = ScopeStack(None, tmp_path)  # type: ignore[arg-type] # no registry
    assert not stack.config.doc_status_enabled
    outside = tmp_path / "outside.txt"
    outside.write_text("Depot opens at nine.", encoding="utf-8")
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    for name, document in {
        "doc.json": Document(
            page_content="",
            document_id="d1",
            file_name="doc.txt",
            file_path=str(outside),
            metadata={"unparsed_content_hash": "h"},
        ),
        "plain.json": Document(
            page_content=NOTES_TEXT,
            document_id="d2",
            file_name="plain.txt",
            file_path="plain.txt",
        ),
    }.items():
        (corpus / name).write_text(document.model_dump_json(), encoding="utf-8")

    context = _run_pipeline_id(
        stack, corpus, set(PipelineStageType) - {PipelineStageType.DOCUMENT_PARSING}
    )

    assert context.status is PipelineStageStatus.COMPLETED
    assert stack.texts() == {NOTES_TEXT}


def test_a_pdf_content_hash_entry_does_not_pin_the_hash(
    registry: DocStatusPort, tmp_path: Path
) -> None:
    stack = ScopeStack(registry, tmp_path)
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    pin = {"/Unparsed_content_hash": "file-hash"}
    _write_pdf(corpus / "terms.pdf", ("Vendor renews the supply.",), pin)
    _run(stack, corpus, "tenant-a")

    _write_pdf(corpus / "terms.pdf", ("Vendor terminated the supply.",), pin)
    context = _run(stack, corpus, "tenant-a")

    assert len(context.incremental_delta.changed) == 1
    assert _texts(stack, "tenant-a") == {"Vendor terminated the supply."}


def test_a_hash_an_earlier_release_pinned_is_read_again(
    registry: DocStatusPort, tmp_path: Path
) -> None:
    # The record an earlier release wrote for a PDF with the entry: the pinned
    # hash, and the source digest of that release's parser.
    stack = ScopeStack(registry, tmp_path)
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    _write_pdf(
        corpus / "terms.pdf",
        ("Vendor renews the supply.",),
        {"/Unparsed_content_hash": "file-hash"},
    )
    _run(stack, corpus, None)
    (record,) = all_records(registry)
    registry.put(
        record.model_copy(
            update={"content_hash": "file-hash", "source_digest": "earlier-parser"}
        )
    )

    context = _run(stack, corpus, None)

    assert len(context.incremental_delta.changed) == 1
    (record,) = all_records(registry)
    assert record.content_hash != "file-hash"
    assert record.status is DocStatus.PROCESSED


def test_an_ordinary_pdf_index_entry_fails_no_run(
    registry: DocStatusPort, tmp_path: Path
) -> None:
    stack = ScopeStack(registry, tmp_path)
    corpus = write_corpus(tmp_path / "corpus", {"notes.txt": NOTES_TEXT})
    _write_pdf(corpus / "manual.pdf", PDF_TEXT, {"/Index": "Chapter 3"})

    _run(stack, corpus, None)

    assert _texts(stack, "default") == {NOTES_TEXT, *PDF_TEXT}


def test_a_pdf_seed_kind_entry_takes_no_other_files_record(
    registry: DocStatusPort, tmp_path: Path
) -> None:
    stack = ScopeStack(registry, tmp_path)
    corpus = write_corpus(tmp_path / "corpus", {"contract.txt": TENANT_TEXT})
    _run(stack, corpus, None)
    # One PDF sorts after contract.txt and one before it: each gets a record
    # of its own and is indexed.
    texts = {"memo.pdf": "Depot ships parts.", "added.pdf": "Bank pays."}
    for name, text in texts.items():
        _write_pdf(
            corpus / name,
            (text,),
            {"/Source_kind": "seed_graph", "/Relative_path": "contract.txt"},
        )

    context = _run(stack, corpus, None)

    assert len(context.incremental_delta.new) == 2
    assert _texts(stack, "default") == {TENANT_TEXT, *texts.values()}
    assert {r.file_path for r in all_records(registry)} == {
        "contract.txt",
        "memo.pdf",
        "added.pdf",
    }
