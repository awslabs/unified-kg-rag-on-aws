# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Unit tests for cross-run delta detection (M2 incremental indexing)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from tests.fixtures.fakes.doc_status import FakeDocStatusStore
from unified_kg_rag.domain.ingestion.delta_detector import (
    DocumentChanges,
    assign_document_identity,
    committed_record,
    compute_content_hash,
    compute_doc_id,
    detect_delta,
    document_doc_id,
    filter_documents_to_process,
    fingerprint_documents,
    namespace_was_empty,
    records_hold_documents,
    registry_scope,
    scope_namespace,
    scope_source,
    stored_attributes,
)
from unified_kg_rag.domain.ingestion.document_identity import (
    compute_document_id,
    compute_text_hash,
    keyed_relative_path,
    names_pre_parsed_file,
    text_unit_ids,
)
from unified_kg_rag.domain.ingestion.seed_graph import seed_relative_path
from unified_kg_rag.domain.models import (
    DocStatus,
    DocStatusRecord,
    Document,
    DocumentDelta,
)
from unified_kg_rag.ports import DocStatusPort
from unified_kg_rag.shared import DocumentNotFoundError

pytestmark = pytest.mark.unit


def _doc(file_path: str, text: str, doc_id: str = "x") -> Document:
    return Document(
        page_content=text,
        document_id=doc_id,
        file_name=file_path.rsplit("/", 1)[-1],
        file_path=file_path,
    )


class TestComputeDocId:
    def test_is_stable(self) -> None:
        assert compute_doc_id("/a/b/c.txt") == compute_doc_id("/a/b/c.txt")

    def test_normalizes_backslashes(self) -> None:
        assert compute_doc_id("a\\b\\c.txt") == compute_doc_id("a/b/c.txt")

    def test_differs_by_path(self) -> None:
        assert compute_doc_id("/a/x.txt") != compute_doc_id("/a/y.txt")


class TestContentHash:
    def test_changes_with_content(self) -> None:
        h1 = compute_content_hash(_doc("/a.txt", "hello"))
        h2 = compute_content_hash(_doc("/a.txt", "world"))
        assert h1 != h2

    def test_stable_for_same_content(self) -> None:
        h1 = compute_content_hash(_doc("/a.txt", "same"))
        h2 = compute_content_hash(_doc("/a.txt", "same"))
        assert h1 == h2


class TestFingerprintDocuments:
    def test_maps_doc_id_to_content_hash(self) -> None:
        docs = [_doc("/a.txt", "A"), _doc("/b.txt", "B")]
        fps = fingerprint_documents(docs)
        assert set(fps) == {compute_doc_id("/a.txt"), compute_doc_id("/b.txt")}

    def test_a_document_alone_at_its_path_has_its_content_hash(self) -> None:
        # What the registry recorded for it stays valid.
        document = _doc("/a.txt", "one")
        assert fingerprint_documents([document]) == {
            compute_doc_id("/a.txt"): compute_content_hash(document)
        }

    def test_every_document_of_one_path_counts(self) -> None:
        # Pre-parsed files recording one source path: the last one's hash
        # stood for all, so a change to another was never indexed.
        def hashed(*texts: str) -> str:
            (found,) = fingerprint_documents(
                [_doc("/a.pdf", text) for text in texts]
            ).values()
            return found

        whole = hashed("one", "two", "three")
        assert whole == hashed("one", "two", "three")
        others = [
            hashed("ONE", "two", "three"),
            hashed("one", "TWO", "three"),
            hashed("one", "two", "THREE"),
            hashed("two", "three"),
            hashed("one", "three"),
            hashed("one", "two"),
            hashed("zero", "one", "two", "three"),
            hashed("one", "two", "three", "four"),
            hashed("two", "one", "three"),
            hashed("three"),
        ]
        assert len({whole, *others}) == len(others) + 1


class TestDetectDelta:
    def test_first_run_all_new(self) -> None:
        store = FakeDocStatusStore()
        docs = [_doc("/a.txt", "A"), _doc("/b.txt", "B")]
        delta, fps = detect_delta(docs, store)
        assert set(delta.new) == set(fps)
        assert not delta.changed and not delta.deleted

    def test_detects_changed_and_deleted(self) -> None:
        store = FakeDocStatusStore()
        # Seed registry: a.txt unchanged, b.txt will change, c.txt will be deleted.
        a_id = compute_doc_id("/a.txt")
        b_id = compute_doc_id("/b.txt")
        c_id = compute_doc_id("/c.txt")
        store.put(
            DocStatusRecord(
                doc_id=a_id, content_hash=compute_content_hash(_doc("/a.txt", "A"))
            )
        )
        store.put(DocStatusRecord(doc_id=b_id, content_hash="stale"))
        store.put(DocStatusRecord(doc_id=c_id, content_hash="whatever"))

        docs = [_doc("/a.txt", "A"), _doc("/b.txt", "B-new")]
        delta, _ = detect_delta(docs, store)

        assert delta.unchanged == [a_id]
        assert delta.changed == [b_id]
        assert delta.deleted == [c_id]
        assert delta.new == []


class TestDocumentChanges:
    """A run of document changes (insert_documents / delete_documents)
    keeps what it does not name and deletes only what it names."""

    def _store(self) -> tuple[FakeDocStatusStore, list[str]]:
        store = FakeDocStatusStore()
        ids = [compute_doc_id(p) for p in ("/a.txt", "/b.txt", "/c.txt")]
        for doc_id in ids:
            store.put(DocStatusRecord(doc_id=doc_id, content_hash="h"))
        return store, ids

    def test_absent_documents_are_kept_and_unchanged(self) -> None:
        store, (a, b, c) = self._store()
        delta, _ = detect_delta(
            [_doc("/b.txt", "B-new")], store, changes=DocumentChanges()
        )
        assert delta.changed == [b]
        assert delta.deleted == []
        assert sorted(delta.kept) == sorted([a, c])
        assert set(delta.kept) <= set(delta.unchanged)

    def test_only_the_named_documents_are_deleted(self) -> None:
        store, (a, b, c) = self._store()
        delta, _ = detect_delta([], store, changes=DocumentChanges(delete={c: "c.txt"}))
        assert delta.deleted == [c]
        assert sorted(delta.kept) == sorted([a, b])

    def test_a_document_not_held_is_refused(self) -> None:
        store, _ = self._store()
        missing = compute_doc_id("/z.txt")
        with pytest.raises(DocumentNotFoundError, match="'z.txt'"):
            detect_delta([], store, changes=DocumentChanges(delete={missing: "z.txt"}))

    def test_a_document_the_last_run_deleted_is_listed_deleted(self) -> None:
        # A retried deletion names what its last run deleted already: the
        # registry need not hold it, and the saved delta must list it for
        # the retry after this one. No record of the scope, it is not
        # counted as one.
        store, (a, b, c) = self._store()
        gone = compute_doc_id("/z.txt")
        delta, _ = detect_delta(
            [],
            store,
            changes=DocumentChanges(
                delete={c: "c.txt", gone: "z.txt"}, deleted=frozenset({gone})
            ),
        )
        assert sorted(delta.deleted) == sorted([c, gone])
        assert sorted(delta.kept) == sorted([a, b])
        assert delta.scope_documents == 3

    def test_a_document_deleted_before_and_held_again_is_listed_once(self) -> None:
        store, (a, b, c) = self._store()
        delta, _ = detect_delta(
            [],
            store,
            changes=DocumentChanges(delete={c: "c.txt"}, deleted=frozenset({c})),
        )
        assert delta.deleted == [c]
        assert sorted(delta.kept) == sorted([a, b])


class _CountingStore(FakeDocStatusStore):
    def __init__(self) -> None:
        super().__init__()
        self.gets = 0
        self.batches: list[int] = []

    def get(self, doc_id: str) -> DocStatusRecord | None:
        self.gets += 1
        return super().get(doc_id)

    def get_many(self, doc_ids):
        ids = list(doc_ids)
        self.batches.append(len(ids))
        return super().get_many(ids)


class TestFilterDocumentsToProcess:
    def test_keeps_only_new_and_changed(self) -> None:
        store = FakeDocStatusStore()
        a_id = compute_doc_id("/a.txt")
        store.put(
            DocStatusRecord(
                doc_id=a_id, content_hash=compute_content_hash(_doc("/a.txt", "A"))
            )
        )
        docs = [_doc("/a.txt", "A"), _doc("/b.txt", "B")]  # a unchanged, b new
        delta, _ = detect_delta(docs, store)

        kept = filter_documents_to_process(docs, delta)
        assert [d.file_path for d in kept] == ["/b.txt"]


class _PortSubclassStore(DocStatusPort):
    """Explicitly subclasses the port, so it inherits the default get_many."""

    def __init__(self) -> None:
        self.inner = FakeDocStatusStore()
        self.gets: list[str] = []

    def get(self, doc_id: str) -> DocStatusRecord | None:
        self.gets.append(doc_id)
        return self.inner.get(doc_id)

    def put(self, record: DocStatusRecord) -> None:
        self.inner.put(record)

    def delete(self, doc_id: str) -> None:
        self.inner.delete(doc_id)

    def diff(
        self,
        incoming: dict[str, str],
        scope: str | None = None,
        extraction_fingerprint: str | None = None,
    ):
        return self.inner.diff(
            incoming, scope=scope, extraction_fingerprint=extraction_fingerprint
        )


def test_port_default_get_many_loops_get_and_skips_unknown_ids() -> None:
    store = _PortSubclassStore()
    store.put(DocStatusRecord(doc_id="a", content_hash="h"))

    assert list(store.get_many(["a", "b", "a"])) == ["a"]
    assert store.gets == ["a", "b"]


def test_scope_namespace_reads_the_namespace_of_a_registry_scope() -> None:
    assert scope_namespace(registry_scope("default-x", "/corpus|a")) == "default-x"
    assert scope_namespace(registry_scope("tenant", "s3://bucket/p/")) == "tenant"
    assert scope_namespace(None) is None
    assert scope_namespace("no-separator") is None


def test_scope_source_reads_the_source_of_a_scope_of_its_namespace() -> None:
    # The inverse of registry_scope for one namespace: a source scope may
    # itself hold the separator, another namespace's scope has none here.
    assert scope_source(registry_scope("default-x", "/corpus|a"), "default-x") == (
        "/corpus|a"
    )
    assert scope_source(registry_scope("tenant", ""), "tenant") == ""
    assert scope_source(registry_scope("tenant-b", "/c"), "tenant") is None
    assert scope_source(registry_scope("tenant", "/c"), "tenant-b") is None
    assert scope_source(None, "tenant") is None
    assert scope_source("tenant", "tenant") is None


def _failed_corpus(store: FakeDocStatusStore, count: int) -> list[Document]:
    """``count`` documents, every one recorded FAILED 3 times with its content
    except the first, which was edited."""
    documents = [_doc(f"/d{i}.txt", f"text {i}") for i in range(count)]
    for i, document in enumerate(documents):
        store.put(
            DocStatusRecord(
                doc_id=document_doc_id(document),
                content_hash="edited" if i == 0 else compute_content_hash(document),
                status=DocStatus.FAILED,
                failure_count=3,
            )
        )
    return documents


def test_exhausted_retries_are_read_in_one_batch() -> None:
    store = _CountingStore()
    documents = _failed_corpus(store, 300)

    delta, _ = detect_delta(documents, store, max_failures=3)

    assert delta.changed == [document_doc_id(documents[0])]
    assert len(delta.unchanged) == 299
    assert store.gets == 0
    assert store.batches == [300]


class TestRegistryHeld:
    """Whether a commit recorded a document of the namespace: what makes a
    run a full build (``namespace_was_empty``)."""

    @staticmethod
    def _diff(store: FakeDocStatusStore, *texts: str) -> DocumentDelta:
        documents = [_doc(f"/{text}.txt", text) for text in texts]
        delta, _ = detect_delta(documents, store, scope="ns#src")
        return delta

    def test_a_first_build_holds_nothing(self) -> None:
        delta = self._diff(FakeDocStatusStore(), "a")
        assert delta.registry_held is False and namespace_was_empty(delta)

    @pytest.mark.parametrize(
        ("status", "units", "fingerprint", "held"),
        [
            # The attempt record of a new document a run died with, and the
            # write-ahead record built on it: no commit preceded them.
            (DocStatus.PENDING, [], None, False),
            (DocStatus.PENDING, ["tu-1"], None, False),
            # A write-ahead record over a committed one keeps its settings.
            (DocStatus.PENDING, ["tu-1"], "fp", True),
            (DocStatus.PROCESSED, ["tu-1"], "fp", True),
            (DocStatus.FAILED, [], "fp", True),
            (DocStatus.QUARANTINED, [], None, True),
        ],
    )
    def test_a_changed_or_deleted_record_holds_once_committed(
        self,
        status: DocStatus,
        units: list[str],
        fingerprint: str | None,
        held: bool,
    ) -> None:
        for gone in (False, True):
            store = FakeDocStatusStore()
            record = DocStatusRecord(
                doc_id=compute_doc_id("/a.txt"),
                content_hash="pending",
                status=status,
                scope="ns#src",
                text_unit_ids=units,
                extraction_fingerprint=fingerprint,
            )
            assert committed_record(record) is held
            store.put(record)
            delta = self._diff(store, *(["b"] if gone else ["a"]))
            assert (delta.deleted if gone else delta.changed) == [record.doc_id]
            assert delta.registry_held is held
            assert namespace_was_empty(delta) is not held

    def test_an_unchanged_document_or_another_scope_holds(self) -> None:
        store = FakeDocStatusStore()
        a = _doc("/a.txt", "a")
        store.put(
            DocStatusRecord(
                doc_id=document_doc_id(a),
                content_hash=compute_content_hash(a),
                status=DocStatus.PROCESSED,
                scope="ns#src",
            )
        )
        assert self._diff(store, "a").registry_held is True
        other = FakeDocStatusStore()
        other.put(
            DocStatusRecord(
                doc_id=compute_doc_id("/z.txt"),
                content_hash="pending",
                status=DocStatus.PENDING,
                scope="ns#other",
            )
        )
        assert self._diff(other, "a").registry_held is True

    def test_an_unchanged_document_holds_beside_an_uncommitted_change(
        self,
    ) -> None:
        # A run that died left only its PENDING attempt record for the
        # changed b: the committed unchanged a still holds the namespace, so
        # the next run is incremental, not a full build.
        store = FakeDocStatusStore()
        a, b = _doc("/a.txt", "a"), _doc("/b.txt", "b")
        store.put(
            DocStatusRecord(
                doc_id=document_doc_id(a),
                content_hash=compute_content_hash(a),
                status=DocStatus.PROCESSED,
                scope="ns#src",
                text_unit_ids=["tu-a"],
                extraction_fingerprint="fp",
            )
        )
        store.put(
            DocStatusRecord(
                doc_id=document_doc_id(b),
                content_hash="older",
                status=DocStatus.PENDING,
                scope="ns#src",
            )
        )
        delta = self._diff(store, "a", "b")
        assert (delta.unchanged, delta.changed) == (
            [document_doc_id(a)],
            [document_doc_id(b)],
        )
        assert delta.registry_held is True
        assert not namespace_was_empty(delta)

    def test_a_bare_diff_reads_the_lists(self) -> None:
        assert namespace_was_empty(DocumentDelta(new=["a"]))
        assert not namespace_was_empty(DocumentDelta(new=["a"], stored_scopes=["s"]))
        assert not namespace_was_empty(DocumentDelta(changed=["a"]))

    def test_records_read_after_the_diff_hold_a_commit_or_an_unread_document(
        self,
    ) -> None:
        delta = DocumentDelta(new=["ns#a"], changed=["ns#b"])
        attempt = {"content_hash": "pending", "status": DocStatus.PENDING}
        a = DocStatusRecord(doc_id="ns#a", **attempt)
        b = DocStatusRecord(doc_id="ns#b", **attempt)
        assert not records_hold_documents([a, b], delta)
        # A commit since the diff (a resumed run's own), a write-ahead
        # record citing the items a dead run wrote, or a document the diff
        # did not read.
        committed = a.model_copy(update={"status": DocStatus.PROCESSED})
        assert records_hold_documents([committed, b], delta)
        written = b.model_copy(update={"text_unit_ids": ["tu-1"]})
        assert records_hold_documents([a, written], delta)
        unread = DocStatusRecord(doc_id="ns#c", **attempt)
        assert records_hold_documents([a, b, unread], delta)


class TestStoredAttributes:
    """The content hash covers what stored items carry beside the text,
    and is the text's alone for a corpus file (no re-extraction after an
    upgrade)."""

    @staticmethod
    def _identified(file_name: str = "b.txt", **filters: object) -> Document:
        document = Document(
            page_content="Vendor supplies widgets.",
            document_id="x",
            file_name=file_name,
            file_path="/corpus/a/b.txt",
            metadata={"filters": filters} if filters else {},
        )
        assign_document_identity(document, "/corpus")
        return document

    def test_a_corpus_file_hashes_its_text(self) -> None:
        document = self._identified()
        assert document.metadata["filters"] == {"file": "a/b.txt", "folder": ["a"]}
        assert stored_attributes(document) == {}
        assert compute_content_hash(document) == compute_text_hash(
            "Vendor supplies widgets."
        )
        # A path filter given as its path stamps it is no attribute either.
        assert stored_attributes(self._identified(file="a/b.txt")) == {}

    def test_given_filters_and_a_cited_name_change_the_hash(self) -> None:
        plain = compute_content_hash(self._identified())
        draft = self._identified(category="draft")
        assert stored_attributes(draft) == {"filters": {"category": "draft"}}
        final = self._identified(category="final")
        named = self._identified(file_name="Supply contract")
        assert stored_attributes(named) == {"file_name": "Supply contract"}
        hashes = {
            plain,
            compute_content_hash(draft),
            compute_content_hash(final),
            compute_content_hash(named),
            compute_content_hash(self._identified(file="elsewhere")),
        }
        assert len(hashes) == 5
        assert compute_content_hash(draft) == compute_content_hash(
            self._identified(category="draft")
        )


class TestPreParsedKeys:
    """A pre-parsed document is keyed by the source path its JSON records
    when that lies under the corpus root, else by its JSON file's path."""

    def test_a_recorded_path_under_the_root_keys_the_document(self) -> None:
        assert keyed_relative_path("/corpus/dir/a.pdf", "/corpus", "a.json") == (
            "dir/a.pdf"
        )

    def test_a_recorded_path_elsewhere_gives_way_to_the_json_file(self) -> None:
        assert keyed_relative_path("/elsewhere/a.pdf", "/corpus", "a.json") == "a.json"
        assert keyed_relative_path("/elsewhere/a.pdf", "/corpus") == "/elsewhere/a.pdf"

    @pytest.mark.parametrize(
        ("path", "names_file"),
        [
            ("a.json", True),
            ("dir/A.JSON", True),
            ("dir\\b.json", True),
            ("a.pdf", False),
            ("a.json.txt", False),
            ("a.jsonl", False),
            ("json", False),
            (None, False),
        ],
    )
    def test_only_a_json_path_names_the_file_a_document_was_read_from(
        self, path: str | None, names_file: bool
    ) -> None:
        assert names_pre_parsed_file(path) is names_file


class TestSourceReadInPart:
    """A source given by several pre-parsed files is one document: while one
    of them cannot be read it stays as stored, since the others alone are not
    the document."""

    SCOPE = "default|/corpus"

    @staticmethod
    def _parts(path: str, *texts: str) -> list[Document]:
        documents = [_doc(path, text) for text in texts]
        for document in documents:
            document.document_id = compute_document_id(
                compute_doc_id(path), compute_content_hash(document)
            )
        return documents

    def _stored(
        self,
        path: str,
        *texts: str,
        status: DocStatus = DocStatus.PROCESSED,
        committed: bool = True,
        content_hash: str | None = None,
        removing: bool = False,
    ) -> FakeDocStatusStore:
        """The registry once the documents of ``texts`` were indexed, two
        text units each."""
        documents = self._parts(path, *texts)
        ((doc_id, whole),) = fingerprint_documents(documents).items()
        store = FakeDocStatusStore()
        store.put(
            DocStatusRecord(
                doc_id=doc_id,
                content_hash=(content_hash or whole) if committed else "pending",
                status=status,
                removing=removing,
                scope=self.SCOPE,
                file_path=path,
                extraction_fingerprint="settings" if committed else None,
                text_unit_ids=sorted(
                    unit_id
                    for document in documents
                    for unit_id in text_unit_ids(document.document_id, 2)
                ),
            )
        )
        return store

    def _delta(
        self, store: FakeDocStatusStore, documents: list[Document], **unread: Any
    ) -> tuple[DocumentDelta, dict[str, str]]:
        return detect_delta(documents, store, scope=self.SCOPE, **unread)

    @pytest.mark.parametrize("read", [("two", "three"), ("one", "TWO")], ids=str)
    def test_a_failed_file_keeps_its_source_as_stored(
        self, caplog: pytest.LogCaptureFixture, read: tuple[str, ...]
    ) -> None:
        store = self._stored("a.pdf", "one", "two", "three")
        key = compute_doc_id("a.pdf")
        other = _doc("b.pdf", "new")
        delta, fingerprints = self._delta(
            store, [*self._parts("a.pdf", *read), other], failed_doc_ids=[key]
        )
        assert delta.failed == [key]
        assert (delta.changed, delta.deleted) == ([], [])
        assert delta.new == [compute_doc_id("b.pdf")] == list(fingerprints)
        assert delta.scope_documents == 1
        (warning,) = [m for m in caplog.messages if "given by several files" in m]
        assert warning.endswith(": a.pdf")

    @pytest.mark.parametrize("known", [True, False], ids=["attempted", "unknown"])
    def test_a_source_no_commit_stored_is_indexed_from_what_loaded(
        self, caplog: pytest.LogCaptureFixture, known: bool
    ) -> None:
        store = (
            self._stored("a.pdf", "one", status=DocStatus.PENDING, committed=False)
            if known
            else FakeDocStatusStore()
        )
        key = compute_doc_id("a.pdf")
        delta, fingerprints = self._delta(
            store, self._parts("a.pdf", "two"), failed_doc_ids=[key]
        )
        assert (delta.changed if known else delta.new) == [key] == list(fingerprints)
        assert delta.failed == []
        assert "given by several files" not in caplog.text

    # The hash earlier versions recorded was that of the last file alone.
    @pytest.mark.parametrize("recorded", ["every", "last"])
    @pytest.mark.parametrize(
        "read", [("one", "THREE"), ("ONE", "THREE"), ("one",)], ids=str
    )
    def test_an_unread_file_keeps_a_source_it_may_belong_to(
        self, caplog: pytest.LogCaptureFixture, read: tuple[str, ...], recorded: str
    ) -> None:
        # It is not JSON, so which source it holds a part of is unknown.
        last = compute_text_hash("three") if recorded == "last" else None
        store = self._stored("a.pdf", "one", "two", "three", content_hash=last)
        delta, fingerprints = self._delta(
            store, self._parts("a.pdf", *read), unread_files=["p2.json"]
        )
        assert delta.failed == [compute_doc_id("a.pdf")]
        assert (delta.changed, delta.deleted, fingerprints) == ([], [], {})
        assert delta.scope_documents == 1
        assert any("'p2.json'" in message for message in caplog.messages)

    @pytest.mark.parametrize("recorded", ["every", "last"])
    def test_an_unread_file_keeps_it_from_new_settings_too(self, recorded: str) -> None:
        # Recorded by its last file alone, the source reads unchanged when
        # that file is the one read.
        last = compute_text_hash("two") if recorded == "last" else None
        store = self._stored("a.pdf", "one", "two", content_hash=last)
        delta, _ = self._delta(
            store,
            self._parts("a.pdf", "two"),
            unread_files=["p1.json"],
            extraction_fingerprint="others",
        )
        assert delta.failed == [compute_doc_id("a.pdf")]
        assert (delta.changed, delta.settings_changed) == ([], [])

    @pytest.mark.parametrize(
        ("path", "stored", "read", "status"),
        [
            # One file gives the document.
            ("a.pdf", ("one",), ("ONE",), DocStatus.PROCESSED),
            ("a.pdf", ("one",), ("ONE",), DocStatus.FAILED),
            # Every stored part is read, and one more.
            ("a.pdf", ("one", "two"), ("one", "two", "new"), DocStatus.PROCESSED),
            # Keyed by its own JSON file, which this run read.
            ("a.json", ("one", "two"), ("one",), DocStatus.PROCESSED),
            # A seed graph's shard follows the configuration.
            (
                seed_relative_path("catalog", 0, 1),
                ("one", "two"),
                ("one",),
                DocStatus.PROCESSED,
            ),
            # Interrupted: its record lists the text units of two versions.
            ("a.pdf", ("one", "two"), ("one",), DocStatus.PENDING),
        ],
        ids=["edited", "failed", "added", "own-file", "seed", "interrupted"],
    )
    def test_an_unread_file_holds_back_no_other_change(
        self,
        path: str,
        stored: tuple[str, ...],
        read: tuple[str, ...],
        status: DocStatus,
    ) -> None:
        store = self._stored(path, *stored, status=status)
        delta, _ = self._delta(store, self._parts(path, *read), unread_files=["x.json"])
        assert delta.changed == [compute_doc_id(path)]
        assert delta.failed == []

    @pytest.mark.parametrize("texts", [("one",), ("one", "two")], ids=str)
    def test_an_unread_file_holds_back_no_new_settings(
        self, texts: tuple[str, ...]
    ) -> None:
        # Every text unit of the document is read, its last one too.
        store = self._stored("a.pdf", *texts)
        delta, _ = self._delta(
            store,
            self._parts("a.pdf", *texts),
            unread_files=["x.json"],
            extraction_fingerprint="others",
        )
        assert delta.settings_changed == delta.changed == [compute_doc_id("a.pdf")]
        assert delta.failed == []

    # Failed: brought back after the interrupted removal, its extraction
    # failed before anything of it was written again.
    @pytest.mark.parametrize("status", [DocStatus.PENDING, DocStatus.FAILED], ids=str)
    @pytest.mark.parametrize("unread", ["one of its files", "a file of no source"])
    def test_a_source_a_run_began_to_remove_is_indexed_from_what_loaded(
        self, status: DocStatus, unread: str
    ) -> None:
        # What is stored of it is not whole: no version to keep.
        key = compute_doc_id("a.pdf")
        store = self._stored("a.pdf", "one", "two", status=status, removing=True)
        delta, fingerprints = self._delta(
            store,
            self._parts("a.pdf", "one"),
            **(
                {"failed_doc_ids": [key]}
                if unread == "one of its files"
                else {"unread_files": ["p2.json"]}
            ),
        )
        assert delta.changed == [key] == list(fingerprints)
        assert (delta.failed, delta.deleted) == ([], [])


class TestBegunRemovals:
    """An unread file or folder keeps a document whole or not at all: one an
    earlier run began to remove may have lost a part, so its removal is
    finished."""

    SCOPE = "default|/corpus"

    def _store(
        self, removing: bool = True, status: DocStatus = DocStatus.PENDING
    ) -> FakeDocStatusStore:
        store = FakeDocStatusStore()
        store.put_many(
            DocStatusRecord(
                doc_id=doc_id,
                content_hash="h",
                status=status if doc_id == "begun" else DocStatus.PROCESSED,
                removing=removing and doc_id == "begun",
                text_unit_ids=["t"],
                scope=self.SCOPE,
                file_path=file_path,
                extraction_fingerprint="settings",
            )
            for doc_id, file_path in (("begun", "team/a.pdf"), ("whole", "team/b.pdf"))
        )
        return store

    UNREAD = pytest.mark.parametrize(
        "unread",
        [
            {"failed_doc_ids": ["begun", "whole"]},
            {"unread_files": ["x.json"]},
            {"unread_folders": ["team"]},
        ],
        ids=["its-file", "any-file", "its-folder"],
    )

    @UNREAD
    @pytest.mark.parametrize("status", [DocStatus.PENDING, DocStatus.FAILED], ids=str)
    def test_it_is_deleted_whatever_cannot_be_read(
        self,
        caplog: pytest.LogCaptureFixture,
        unread: dict[str, list[str]],
        status: DocStatus,
    ) -> None:
        delta, _ = detect_delta(
            [], self._store(status=status), scope=self.SCOPE, **unread
        )
        assert (delta.deleted, delta.failed) == (["begun"], ["whole"])
        assert delta.scope_documents == 2
        (warning,) = [m for m in caplog.messages if "began to remove" in m]
        assert warning.startswith("1 documents count as deleted")
        assert warning.endswith(": team/a.pdf")

    @UNREAD
    def test_an_interrupted_update_is_kept(
        self, caplog: pytest.LogCaptureFixture, unread: dict[str, list[str]]
    ) -> None:
        delta, _ = detect_delta(
            [], self._store(removing=False), scope=self.SCOPE, **unread
        )
        assert (delta.deleted, delta.failed) == ([], ["begun", "whole"])
        assert "began to remove" not in caplog.text
        # Kept, but not said to be whole: the run that was updating it died.
        (warning,) = [m for m in caplog.messages if "stored in part" in m]
        assert warning.startswith("1 of the documents kept")
        assert warning.endswith(": team/a.pdf")

    def test_every_file_read_says_nothing(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        delta, _ = detect_delta([], self._store(), scope=self.SCOPE)
        assert sorted(delta.deleted) == ["begun", "whole"]
        assert "began to remove" not in caplog.text

    def test_a_run_of_changes_keeps_what_it_does_not_name(self) -> None:
        delta, _ = detect_delta(
            [],
            self._store(),
            scope=self.SCOPE,
            changes=DocumentChanges(delete={"whole": "team/b.pdf"}),
            unread_files=["x.json"],
        )
        assert (delta.deleted, delta.kept) == (["whole"], ["begun"])


class TestUnreadPreParsedFiles:
    """A pre-parsed file that records no source path (not JSON, no
    ``file_path``) may hold any stored document keyed by a source path:
    while one is unread, a corpus run deletes none of those of its scope."""

    SCOPE = "default|/corpus"
    OLD = "default|/old"

    def _store(self) -> FakeDocStatusStore:
        store = FakeDocStatusStore()
        for doc_id, file_path, scope in (
            ("recorded", "a.pdf", self.SCOPE),
            ("nested", "dir/b.docx", self.SCOPE),
            ("no-path", None, self.SCOPE),
            ("own-file", "c.json", self.SCOPE),
            ("own-upper", "D.JSON", self.SCOPE),
            ("seed", seed_relative_path("catalog", 0, 1), self.SCOPE),
            ("retired", "e.pdf", self.OLD),
        ):
            store.put(
                DocStatusRecord(
                    doc_id=doc_id,
                    content_hash="h",
                    status=DocStatus.PROCESSED,
                    scope=scope,
                    file_path=file_path,
                )
            )
        return store

    def test_documents_keyed_by_a_source_path_are_kept_as_failed(self) -> None:
        delta, _ = detect_delta(
            [],
            self._store(),
            scope=self.SCOPE,
            retired_scopes=[self.OLD],
            unread_files=["x.json"],
        )
        assert delta.failed == ["nested", "no-path", "recorded"]
        # Keyed by their own JSON files, which are gone; the seed shard
        # follows the configuration and the retired scope was asked for.
        assert sorted(delta.deleted) == ["own-file", "own-upper", "retired", "seed"]
        # The mass-deletion share counts the scope's records before any is
        # kept, the seed shard aside.
        assert delta.scope_documents == 5

    def test_every_file_read_deletes_them(self) -> None:
        delta, _ = detect_delta(
            [], self._store(), scope=self.SCOPE, retired_scopes=[self.OLD]
        )
        assert delta.failed == []
        assert len(delta.deleted) == 7

    def test_a_run_of_changes_deletes_what_it_names(self) -> None:
        delta, _ = detect_delta(
            [],
            self._store(),
            scope=self.SCOPE,
            changes=DocumentChanges(delete={"recorded": "a.pdf"}),
            unread_files=["x.json"],
        )
        assert delta.deleted == ["recorded"]
        assert delta.failed == []


class TestUnreadFolders:
    """What a folder of the corpus holds is unknown while it cannot be listed:
    a corpus run deletes no stored document below it."""

    SCOPE = "default|/corpus"
    OLD = "default|/old"
    SEED = seed_relative_path("catalog", 0, 1)

    def _store(self) -> FakeDocStatusStore:
        store = FakeDocStatusStore()
        for file_path, scope in (
            ("a.txt", self.SCOPE),
            ("team/b.txt", self.SCOPE),
            ("team/x/c.txt", self.SCOPE),
            ("teams/d.txt", self.SCOPE),
            ("other/team/e.txt", self.SCOPE),
            (None, self.SCOPE),
            (self.SEED, self.SCOPE),
            ("team/f.txt", self.OLD),
        ):
            store.put(
                DocStatusRecord(
                    doc_id=f"{scope}:{file_path}",
                    content_hash="h",
                    status=DocStatus.PROCESSED,
                    scope=scope,
                    file_path=file_path,
                )
            )
        return store

    def _delta(
        self, folders: list[str], **changes: Any
    ) -> tuple[list[str], list[str], DocumentDelta]:
        delta, _ = detect_delta(
            [], self._store(), scope=self.SCOPE, unread_folders=folders, **changes
        )
        own = f"{self.SCOPE}:"
        return (
            [doc_id.removeprefix(own) for doc_id in delta.failed],
            sorted(doc_id.removeprefix(own) for doc_id in delta.deleted),
            delta,
        )

    @pytest.mark.parametrize(
        ("folders", "held"),
        [
            (["team"], ["team/b.txt", "team/x/c.txt"]),
            (["team/x"], ["team/x/c.txt"]),
            (["other", "team/x"], ["other/team/e.txt", "team/x/c.txt"]),
            # A file that failed to parse is above no document.
            (["a.txt", "tea", "x"], []),
            # A seed graph's shards follow the configuration.
            ([str(Path(SEED).parent)], []),
        ],
        ids=str,
    )
    def test_the_documents_below_them_are_kept_as_failed(
        self, caplog: pytest.LogCaptureFixture, folders: list[str], held: list[str]
    ) -> None:
        failed, deleted, delta = self._delta(folders)
        assert failed == held
        assert set(failed).isdisjoint(deleted) and len(failed + deleted) == 7
        # The mass-deletion share counts the scope's records before any is
        # kept, the seed shard aside.
        assert delta.scope_documents == 6
        warned = any("folder that could not be listed" in m for m in caplog.messages)
        assert warned is bool(held)

    def test_a_retired_scope_was_asked_for(self) -> None:
        failed, deleted, _ = self._delta(["team"], retired_scopes=[self.OLD])
        assert failed == ["team/b.txt", "team/x/c.txt"]
        assert f"{self.OLD}:team/f.txt" in deleted

    def test_a_run_of_changes_deletes_what_it_names(self) -> None:
        named = f"{self.SCOPE}:team/b.txt"
        failed, deleted, _ = self._delta(
            ["team"], changes=DocumentChanges(delete={named: "team/b.txt"})
        )
        assert (failed, deleted) == ([], ["team/b.txt"])
