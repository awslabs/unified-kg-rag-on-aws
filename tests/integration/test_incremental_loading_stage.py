# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Integration test: DocumentLoadingStage incremental filter (moto DynamoDB)."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import boto3
import pytest
from moto import mock_aws

from tests.fixtures.bare_objects import bare_loading_stage
from unified_kg_rag.adapters.doc_status.dynamodb import DynamoDBDocStatusStore
from unified_kg_rag.adapters.providers import Providers
from unified_kg_rag.application.ingestion.pipeline_stages import DocumentLoadingStage
from unified_kg_rag.domain.ingestion.delta_detector import (
    compute_content_hash,
    compute_doc_id,
)
from unified_kg_rag.domain.models import (
    Config,
    DocStatus,
    DocStatusRecord,
    Document,
)
from unified_kg_rag.shared import DocStatusRegistryError

pytestmark = pytest.mark.integration


class _Ctx:
    """Minimal stand-in for PipelineContext (only the incremental attrs are set)."""

    incremental_delta = None
    incremental_fingerprints: dict[str, str] = {}
    documents: list[Document] = []
    incremental_scope: str | None = None
    registry_stored_scopes: list[str] | None = None
    failed_source_files: list[str] = []
    skipped_source_files: list[str] = []
    pipeline_id = "pipeline"


def test_deletion_only_run_allows_empty_output() -> None:
    # Regression: a deletion-only / all-unchanged incremental delta yields zero
    # documents to (re)extract. DOCUMENT_LOADING is critical + must-have-input,
    # so without the incremental opt-out the run would crash before deletions
    # are propagated. _allows_empty_output must permit it.
    from unified_kg_rag.domain.models import DocumentDelta

    config = Config()
    config.providers.doc_status.enabled = True
    stage = _stage(config, boto3.Session(region_name="us-east-1"))

    ctx = _Ctx()
    ctx.incremental_delta = DocumentDelta(deleted=["doc-removed"])
    ctx.documents = []  # nothing survived the filter
    assert stage._allows_empty_output(ctx) is True

    # Non-incremental run with no documents must still fail the check.
    plain = _Ctx()
    plain.incremental_delta = None
    plain.documents = []
    assert stage._allows_empty_output(plain) is False


def _doc(path: str, text: str) -> Document:
    return Document(
        page_content=text,
        document_id="x",
        file_name=path.rsplit("/", 1)[-1],
        file_path=path,
    )


def _stage(config: Config, session: boto3.Session) -> DocumentLoadingStage:
    stage = bare_loading_stage()
    stage.config = config  # type: ignore[attr-defined]
    stage.boto_session = session  # type: ignore[attr-defined]
    stage.providers = Providers(config, boto_session=session)  # type: ignore[attr-defined]
    # No injected port -> the stage takes the bundle's (DynamoDB) registry.
    stage._doc_status = None  # type: ignore[attr-defined]
    stage.loader = SimpleNamespace(source_directory=Path("/"))  # type: ignore[attr-defined]
    return stage


def test_filter_skips_unchanged_documents() -> None:
    with mock_aws():
        config = Config()
        config.providers.doc_status.enabled = True
        config.aws.dynamodb.table_name = "test-doc-status"
        session = boto3.Session(region_name="us-east-1")
        store = DynamoDBDocStatusStore(config, boto_session=session)
        _ = store.client  # create table

        # Seed registry: /a.txt already processed (unchanged), /b.txt absent.
        a = _doc("/a.txt", "A")
        store.put(
            DocStatusRecord(
                doc_id=compute_doc_id("/a.txt", "default", "/"),
                content_hash=compute_content_hash(a),
            )
        )

        stage = _stage(config, session)
        ctx = _Ctx()
        kept, skipped = stage._apply_incremental_filter([a, _doc("/b.txt", "B")], ctx)

        assert [d.file_path for d in kept] == ["/b.txt"]
        assert skipped == 1
        # The delta is stashed on the context for the IndexingStage. New
        # documents are keyed with the run's source scope (the source root).
        assert ctx.incremental_delta is not None
        assert compute_doc_id("/b.txt", "default", "/") in ctx.incremental_delta.new


def test_filter_stops_retrying_a_document_after_max_failures() -> None:
    with mock_aws():
        config = Config()
        config.providers.doc_status.enabled = True
        config.aws.dynamodb.table_name = "test-doc-status"
        config.indexing.max_document_failures = 3
        session = boto3.Session(region_name="us-east-1")
        store = DynamoDBDocStatusStore(config, boto_session=session)
        _ = store.client  # create table

        a, b = _doc("/a.txt", "A"), _doc("/b.txt", "B")
        for path, doc, failures in (("/a.txt", a, 3), ("/b.txt", b, 2)):
            store.put(
                DocStatusRecord(
                    doc_id=compute_doc_id(path, "default", "/"),
                    content_hash=compute_content_hash(doc),
                    status=DocStatus.FAILED,
                    failure_count=failures,
                )
            )

        stage = _stage(config, session)
        kept, skipped = stage._apply_incremental_filter([a, b], _Ctx())

        # /a.txt used up its retries; /b.txt has one left.
        assert [d.file_path for d in kept] == ["/b.txt"]
        assert skipped == 1


def test_filter_fails_fast_on_a_missing_table() -> None:
    # A missing table must not degrade to processing everything with no
    # delta: the indexing stage would then rebuild the live index from this
    # run's documents only.
    with mock_aws():
        config = Config()
        config.providers.doc_status.enabled = True
        config.aws.dynamodb.table_name = "absent-doc-status"
        config.aws.dynamodb.create_table_if_missing = False
        stage = _stage(config, boto3.Session(region_name="us-east-1"))
        ctx = _Ctx()
        with pytest.raises(DocStatusRegistryError, match="absent-doc-status"):
            stage._apply_incremental_filter([_doc("/a.txt", "A")], ctx)
        assert ctx.incremental_delta is None
