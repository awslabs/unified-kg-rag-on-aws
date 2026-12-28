# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""The one delta rule every doc-status registry applies (``DocumentDelta.classify``).

The DynamoDB, SQLite and in-memory registries used to each carry a copy of
it; they now only read their records, so a rule change cannot reach one of
them and not the others.
"""

from __future__ import annotations

import pytest

from tests.fixtures.fakes.doc_status import FakeDocStatusStore
from unified_kg_rag.adapters.doc_status.sqlite import SQLiteDocStatusStore
from unified_kg_rag.domain.models import (
    Config,
    DocStatus,
    DocStatusRecord,
    DocumentDelta,
    StoredDocument,
)

pytestmark = pytest.mark.unit

_STORED = {
    "same": StoredDocument("h1", "s", "processed", "fp", "default"),
    "edited": StoredDocument("old", "s", "processed", "fp", "default"),
    "failed": StoredDocument("h3", "s", "failed", "fp", "default"),
    "resettled": StoredDocument("h4", "s", "processed", "other-fp", "default"),
    "unknown-fp": StoredDocument("h5", "s", "processed", None, "default"),
    "gone": StoredDocument("h6", "s", "processed", None, "default"),
    "elsewhere": StoredDocument("h7", "t", "processed", None, "default"),
    "held": StoredDocument("h9", "s", "quarantined", "fp", "default"),
}
_INCOMING = {
    "same": "h1",
    "edited": "new",
    "failed": "h3",
    "resettled": "h4",
    "unknown-fp": "h5",
    "fresh": "h8",
    "held": "h9",
}


def test_classify_partitions_the_corpus() -> None:
    delta = DocumentDelta.classify(_INCOMING, _STORED, "s", "fp")
    assert delta.new == ["fresh"]
    assert delta.changed == ["edited", "failed", "resettled"]
    assert delta.settings_changed == ["resettled"]
    assert delta.unchanged == ["same", "unknown-fp", "held"]
    assert delta.quarantined_unchanged == ["held"]
    assert delta.deleted == ["gone"]  # "elsewhere" is another scope's
    assert delta.stored_scopes == ["s", "t"]


def test_what_interrupted_runs_left_unfinished_is_listed() -> None:
    # Of any scope, one of the corpus included: the run derives the claims of
    # the other documents without what the stores hold of them.
    stored = {
        **_STORED,
        "stopped": StoredDocument("pending", "s", "pending", None, "default"),
        "retried": StoredDocument("pending", "s", "pending", "fp", "default"),
        "other-scope": StoredDocument("pending", "t", "pending", None, "default"),
    }
    delta = DocumentDelta.classify({**_INCOMING, "retried": "h10"}, stored, "s", "fp")
    assert delta.pending == ["stopped", "retried", "other-scope"]
    assert delta.changed[-1] == "retried" and delta.deleted == ["gone", "stopped"]
    assert DocumentDelta.classify(_INCOMING, _STORED, "s", "fp").pending == []


def test_the_unchanged_suffixes_are_reported_only_when_read() -> None:
    # A registry that does not read the suffixes leaves them unknown: the
    # run reads the records then.
    unread = {
        doc_id: stored._replace(suffix=None) for doc_id, stored in _STORED.items()
    }
    assert DocumentDelta.classify(_INCOMING, unread).unchanged_suffixes is None
    read = {**_STORED, "held": _STORED["held"]._replace(suffix="tenant-b")}
    delta = DocumentDelta.classify(_INCOMING, read)
    assert delta.unchanged_suffixes == ["default", "tenant-b"]


def test_without_a_scope_or_fingerprint() -> None:
    delta = DocumentDelta.classify(_INCOMING, _STORED)
    assert delta.deleted == ["gone", "elsewhere"]
    assert "resettled" in delta.unchanged and not delta.settings_changed


@pytest.mark.parametrize("store_kind", ["fake", "sqlite"])
def test_registries_apply_the_rule(store_kind: str, tmp_path) -> None:
    store = (
        FakeDocStatusStore()
        if store_kind == "fake"
        else SQLiteDocStatusStore(Config(), tmp_path / "registry.sqlite3")
    )
    for doc_id, stored in _STORED.items():
        store.put(
            DocStatusRecord(
                doc_id=doc_id,
                content_hash=stored.content_hash,
                scope=stored.scope,
                status=DocStatus(stored.status),
                extraction_fingerprint=stored.extraction_fingerprint,
            )
        )
    assert store.diff(_INCOMING, None, "fp") == DocumentDelta.classify(
        _INCOMING, _STORED, None, "fp"
    )
