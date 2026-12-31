# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""DirectoryLoader behavior against real temp files — no AWS, no network.

Exercises the pre-parsed ``Document`` JSON loader: file discovery
(recursion, extension filtering, hidden-path exclusion), JSON loading, MinHash
deduplication, stable doc ids and graceful per-file error handling.
Everything runs against real files written under tmp_path.
"""

from __future__ import annotations

import json
import os
import unicodedata
from pathlib import Path
from typing import Any

import pytest

from tests.fixtures.unlistable_folders import unlistable
from unified_kg_rag.adapters.ingestion.loader import (
    DirectoryLoader,
    compute_minhash,
)
from unified_kg_rag.domain.models import Document
from unified_kg_rag.shared.exceptions import ConfigurationError
from unified_kg_rag.shared.utils.files import FileListing

pytestmark = pytest.mark.unit


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def _write_json_doc(path: Path, document_id: str, text: str) -> None:
    """Write a minimal Document JSON that Document.from_json_file can load."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            {
                "document_id": document_id,
                "file_name": path.name,
                "file_path": str(path),
                "page_content": text,
            }
        ),
        encoding="utf-8",
    )


# --------------------------------------------------------------------------- #
# Directory validation
# --------------------------------------------------------------------------- #
def test_missing_directory_raises(tmp_path: Path) -> None:
    loader = DirectoryLoader(tmp_path / "does-not-exist")
    with pytest.raises(FileNotFoundError):
        loader.load()


def test_path_that_is_a_file_raises(tmp_path: Path) -> None:
    f = tmp_path / "a_file.txt"
    f.write_text("not a directory")
    loader = DirectoryLoader(f)
    # A ConfigurationError, which the CLIs report without a traceback.
    with pytest.raises(ConfigurationError, match="not a valid directory"):
        loader.load()


# --------------------------------------------------------------------------- #
# File discovery
# --------------------------------------------------------------------------- #
def test_empty_directory_returns_empty(tmp_path: Path) -> None:
    assert DirectoryLoader(tmp_path).load() == []


def test_discover_filters_by_extension(tmp_path: Path) -> None:
    # Only pre-parsed Document JSON: a raw .txt would fail from_json_file.
    _write_json_doc(tmp_path / "keep.json", "id-keep", "kept content")
    (tmp_path / "skip.xyz").write_text("unsupported extension")
    (tmp_path / "raw.txt").write_text("raw text is the parsing stage's input")
    loader = DirectoryLoader(tmp_path)
    discovered = {p.name for p in loader.discover_files()}
    assert discovered == {"keep.json"}


def test_discover_excludes_hidden_files(tmp_path: Path) -> None:
    _write_json_doc(tmp_path / "visible.json", "id-vis", "visible content")
    _write_json_doc(tmp_path / ".hidden.json", "id-hid", "hidden content")
    loader = DirectoryLoader(tmp_path)
    discovered = {p.name for p in loader.discover_files()}
    assert discovered == {"visible.json"}


def test_discover_under_hidden_ancestor_finds_files(tmp_path: Path) -> None:
    # Regression: exclude patterns were matched against the absolute path, so
    # "**/.*" fired on a hidden ancestor and the whole corpus was skipped.
    root = tmp_path / ".hidden_parent" / "corpus"
    root.mkdir(parents=True)
    _write_json_doc(root / "doc.json", "id-doc", "corpus content")
    _write_json_doc(root / ".secret.json", "id-sec", "hidden content")
    discovered = {p.name for p in DirectoryLoader(root).discover_files()}
    assert discovered == {"doc.json"}


def test_discover_excludes_hidden_and_pycache_dirs(tmp_path: Path) -> None:
    _write_json_doc(tmp_path / "keep.json", "id-keep", "kept content")
    for sub in (".git", "__pycache__"):
        (tmp_path / sub).mkdir()
        _write_json_doc(tmp_path / sub / "x.json", f"id-{sub}", "excluded content")
    loader = DirectoryLoader(tmp_path)
    assert {p.relative_to(tmp_path).as_posix() for p in loader.discover_files()} == {
        "keep.json"
    }


def test_old_positional_arguments_fail_at_construction(tmp_path: Path) -> None:
    # DirectoryLoader(path, config) used to bind the config to a removed
    # second parameter and only failed later, inside discovery.
    with pytest.raises(TypeError):
        DirectoryLoader(tmp_path, object())  # type: ignore[call-arg]


def test_discover_recursive_includes_nested(tmp_path: Path) -> None:
    _write_json_doc(tmp_path / "top.json", "id-top", "top level content")
    nested = tmp_path / "a" / "b"
    nested.mkdir(parents=True)
    _write_json_doc(nested / "deep.json", "id-deep", "deeply nested content")
    discovered = {p.name for p in DirectoryLoader(tmp_path).discover_files()}
    assert discovered == {"top.json", "deep.json"}


def test_discover_results_sorted(tmp_path: Path) -> None:
    for name in ("c.json", "a.json", "b.json"):
        _write_json_doc(tmp_path / name, f"id-{name}", "content")
    names = [p.name for p in DirectoryLoader(tmp_path).discover_files()]
    assert names == ["a.json", "b.json", "c.json"]


# --------------------------------------------------------------------------- #
# JSON loading
# --------------------------------------------------------------------------- #
def test_load_json_documents_enriches_metadata(tmp_path: Path) -> None:
    _write_json_doc(tmp_path / "doc.json", "id-doc", "hello content")
    docs = DirectoryLoader(tmp_path).load()
    assert len(docs) == 1
    doc = docs[0]
    assert doc.document_id == "id-doc"
    meta = doc.metadata
    assert meta["relative_path"] == "doc.json"
    assert meta["file_extension"] == ".json"
    assert meta["source_directory"] == str(tmp_path.resolve())
    assert meta["file_size"] > 0


def test_load_preserves_doc_id_from_json(tmp_path: Path) -> None:
    # JSON passthrough keeps the id embedded in the file (stable across runs).
    _write_json_doc(tmp_path / "stable.json", "stable-id-123", "some text")
    docs = DirectoryLoader(tmp_path).load()
    assert docs[0].document_id == "stable-id-123"


def test_relative_path_reflects_nested_structure(tmp_path: Path) -> None:
    nested = tmp_path / "x" / "y"
    nested.mkdir(parents=True)
    _write_json_doc(nested / "deep.json", "id-deep", "nested body")
    docs = DirectoryLoader(tmp_path).load()
    assert docs[0].metadata["relative_path"] == str(Path("x") / "y" / "deep.json")


def test_malformed_json_is_skipped_not_fatal(tmp_path: Path) -> None:
    _write_json_doc(tmp_path / "good.json", "id-good", "valid content")
    (tmp_path / "bad.json").write_text("{ this is not valid json ")
    loader = DirectoryLoader(tmp_path)
    docs = loader.load()
    assert {d.document_id for d in docs} == {"id-good"}
    assert loader.failed_files == [str(tmp_path / "bad.json")]
    # It records no source path its document could be keyed by.
    assert loader.recorded_paths == {str(tmp_path / "bad.json"): None}


def test_a_folder_it_cannot_list_may_hold_any_document(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _write_json_doc(tmp_path / "good.json", "id-good", "valid content")
    _write_json_doc(tmp_path / "team" / "b.json", "id-b", "valid content")
    (tmp_path / "bad.json").write_text("{ this is not valid json ")
    loader = DirectoryLoader(tmp_path)
    with unlistable(monkeypatch, tmp_path / "team"):
        docs = loader.load()
    assert [d.document_id for d in docs] == ["id-good"]
    # Like a file that names no source, it says no key of what it holds.
    unread = [str(tmp_path / "bad.json"), str(tmp_path / "team")]
    assert loader.failed_files == unread
    assert loader.recorded_paths == dict.fromkeys(unread)
    # Nothing else there: still reported, by a loader given the files too.
    (tmp_path / "good.json").unlink()
    (tmp_path / "bad.json").unlink()
    with unlistable(monkeypatch, tmp_path / "team"):
        found = loader.discover_files()
    assert loader.load(found) == found == []
    assert loader.failed_files == [str(tmp_path / "team")]
    # Read again, it leaves nothing behind.
    assert [d.document_id for d in loader.load()] == ["id-b"]
    assert loader.failed_files == [] and loader.recorded_paths == {}


@pytest.mark.skipif(
    os.name != "posix" or os.geteuid() == 0, reason="root enters any folder"
)
def test_what_cannot_be_looked_at_may_hold_a_pre_parsed_file(tmp_path: Path) -> None:
    (tmp_path / "a.pdf").touch()
    (tmp_path / "scans.pdf").mkdir()
    (tmp_path / "closed" / "mount").mkdir(parents=True)
    names = ["a.pdf", "b.JSON", "closed/mount", "\\xb0\\xe8.pdf", "scans.pdf"]
    loader = DirectoryLoader(tmp_path)
    (tmp_path / "closed").chmod(0o444)
    try:
        loader.discover_files(FileListing([], dict.fromkeys(names, "unread")))
    finally:
        (tmp_path / "closed").chmod(0o755)
    held = ["b.JSON", "closed/mount", "scans.pdf"]
    assert loader.unread == [str(tmp_path / name) for name in held]


@pytest.mark.parametrize(
    ("content", "recorded"),
    [
        # A JSON object whose other fields are no Document's keeps the
        # source path it records.
        (
            {"document_id": "", "file_name": "x.pdf", "file_path": "/src/x.pdf"},
            "/src/x.pdf",
        ),
        ({"page_content": "text", "file_path": "/src/x.pdf"}, "/src/x.pdf"),
        ({"page_content": "text", "document_id": "x", "file_name": "x.pdf"}, None),
        ({"page_content": "text", "file_path": 7}, None),
        ({"page_content": "text", "file_path": "  "}, None),
        (["/src/x.pdf"], None),
    ],
)
def test_a_file_that_is_no_document_records_what_its_json_names(
    tmp_path: Path, content: object, recorded: str | None
) -> None:
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps(content), encoding="utf-8")
    loader = DirectoryLoader(tmp_path)
    assert loader.load() == []
    assert loader.failed_files == [str(bad)]
    assert loader.recorded_paths == {str(bad): recorded}


@pytest.mark.parametrize(
    ("content", "why"),
    [
        (
            {"id": "a", "text": "Acme supplies parts."},
            "document_id: Field required; file_name: Field required; "
            "file_path: Field required",
        ),
        (
            {
                "document_id": "a",
                "file_name": "a.pdf",
                "file_path": "a.pdf",
                "page_content": ["Acme supplies parts."],
            },
            "page_content: Input should be a valid string",
        ),
        (
            {"document_id": 7, "file_name": "a.pdf", "file_path": "a.pdf"},
            "document_id: Value error, must be a non-empty string",
        ),
        (
            [{"document_id": "Acme"}],
            "<root>: Input should be a valid dictionary or instance of Document",
        ),
        (
            None,
            "<root>: Input should be a valid dictionary or instance of Document",
        ),
    ],
)
def test_a_document_that_is_not_valid_says_which_field(
    tmp_path: Path, content: object, why: str, caplog: pytest.LogCaptureFixture
) -> None:
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps(content), encoding="utf-8")
    assert DirectoryLoader(tmp_path).load() == []
    # The fields and why, never what the file holds.
    assert f"Failed to load document '{bad}': {why}" in caplog.messages
    assert "Acme" not in caplog.text


# --------------------------------------------------------------------------- #
# Deduplication (MinHash + Jaccard, real ProcessPoolExecutor)
# --------------------------------------------------------------------------- #
def test_a_document_whose_filter_key_is_given_in_two_forms_is_refused(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    # Composed and decomposed, the two keys would store one value: that file
    # is refused with a WARNING naming it (not the key: its metadata), the
    # others load.
    _write_json_doc(tmp_path / "good.json", "good", "Vendor ships widgets.")
    bad = tmp_path / "bad.json"
    _write_json_doc(bad, "bad", "Buyer orders widgets.")
    data = json.loads(bad.read_text(encoding="utf-8"))
    data["metadata"] = {
        "filters": {"분류": "a", unicodedata.normalize("NFD", "분류"): "b"}
    }
    bad.write_text(json.dumps(data), encoding="utf-8")
    loader = DirectoryLoader(tmp_path)
    with caplog.at_level("WARNING"):
        docs = loader.load()
    assert [d.document_id for d in docs] == ["good"]
    assert loader.failed_files == [str(bad)]
    assert "bad.json' gives a filter key twice, in two Unicode forms" in caplog.text
    # The refused document's source path, which keys it under the root.
    assert loader.recorded_paths == {str(bad): str(bad)}


_HALF_AN_EMOJI = "Vendor \ud83d"  # as a JSON "\\ud83d" cut from its pair gives
_AT_7 = "that is not valid Unicode (a lone surrogate (U+D83D) at character 7)"


@pytest.mark.parametrize(
    ("changes", "refusal"),
    [
        ({"filters": {"team": {"name": "x"}}}, "a filter value that is an object"),
        ({"filters": {"team": {}}}, "a filter value that is an object"),
        ({"filters": {"team": ["x", {"a": 1}]}}, "a filter value that is an object"),
        ({"filters": {"team": [["x", [{}]]]}}, "a filter value that is an object"),
        (
            {"filters": {"team": float("nan")}},
            "a filter value that is not a finite number",
        ),
        (
            {"filters": {"team": [1.5, float("-inf")]}},
            "a filter value that is not a finite number",
        ),
        ({"filters": {"team": _HALF_AN_EMOJI}}, f"a filter value {_AT_7}"),
        ({"filters": {"team": ["x", [_HALF_AN_EMOJI]]}}, f"a filter value {_AT_7}"),
        ({"index": _HALF_AN_EMOJI}, f"a metadata.index {_AT_7}"),
        ({"page_content": _HALF_AN_EMOJI}, f"a page_content {_AT_7}"),
        ({"file_name": _HALF_AN_EMOJI}, f"a file_name {_AT_7}"),
        ({"file_path": _HALF_AN_EMOJI}, f"a file_path {_AT_7}"),
    ],
    ids=lambda value: value if isinstance(value, str) else ",".join(value),
)
def test_a_document_with_a_value_no_store_holds_is_refused(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
    changes: dict[str, Any],
    refusal: str,
) -> None:
    # Regression: one such file failed the whole run without a word on which
    # (or, an object, kept every other document of its key out of OpenSearch).
    _write_json_doc(tmp_path / "good.json", "good", "Vendor ships widgets.")
    bad = tmp_path / "bad.json"
    _write_json_doc(bad, "bad", "Buyer orders widgets.")
    data = json.loads(bad.read_text(encoding="utf-8"))
    fields = {k: v for k, v in changes.items() if k in data}
    data |= {**fields, "metadata": {k: v for k, v in changes.items() if k not in data}}
    bad.write_text(json.dumps(data), encoding="utf-8")
    loader = DirectoryLoader(tmp_path)
    with caplog.at_level("WARNING"):
        assert [d.document_id for d in loader.load()] == ["good"]
    assert loader.failed_files == [str(bad)]
    assert f"Pre-parsed document '{bad}' gives {refusal}: not loaded; fix the file" in [
        record.getMessage() for record in caplog.records
    ]
    # A path that is no text keys no document: the file may hold any.
    recorded = None if "file_path" in changes else str(bad)
    assert loader.recorded_paths == {str(bad): recorded}


def _write_page(path: Path, source: str | None, **changes: object) -> Path:
    """The ``Document`` JSON ``path`` of a page of ``source``: its text, or
    without one (``page_content=None`` leaves the field out)."""
    _write_json_doc(path, path.stem, f"The text of {path.stem}.")
    data = json.loads(path.read_text(encoding="utf-8"))
    data |= {"file_path": source, **changes}
    if data["page_content"] is None:
        del data["page_content"]
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


@pytest.mark.parametrize("text", ["", " \n\t\u3000", "\ufeff \u200b", None])
def test_a_document_without_text_is_a_failed_file(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, text: str | None
) -> None:
    # Regression: loaded, it replaced what its document had indexed by
    # nothing. The parsing stage fails a file that parses to no text.
    _write_page(tmp_path / "good.json", "/src/good.pdf")
    blank = _write_page(tmp_path / "blank.json", "/src/x.pdf", page_content=text)
    loader = DirectoryLoader(tmp_path)
    with caplog.at_level("WARNING"):
        assert [d.document_id for d in loader.load()] == ["good"]
    assert loader.failed_files == [str(blank)]
    assert loader.recorded_paths == {str(blank): "/src/x.pdf"}
    assert (
        f"Pre-parsed document '{blank}' gives no text: not loaded; fix the file, "
        "or remove it when its document is gone"
    ) in [record.getMessage() for record in caplog.records]
    assert "Failed to load 1 files" in caplog.text


@pytest.mark.parametrize("place", ["under the root", "elsewhere"])
def test_a_blank_page_of_a_source_with_text_is_no_failed_file(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, place: str
) -> None:
    root = tmp_path if place == "under the root" else Path("/src")
    _write_page(tmp_path / "p1.json", str(root / "book.pdf"))
    _write_page(tmp_path / "p2.json", str(root / "book.pdf"), page_content="")
    _write_page(tmp_path / "q1.json", str(root / "blank.pdf"), page_content="")
    _write_page(tmp_path / "q2.json", str(root / "blank.pdf"), page_content=" ")
    loader = DirectoryLoader(tmp_path)
    with caplog.at_level("INFO"):
        # Nor a document: it has nothing to index.
        assert [d.document_id for d in loader.load()] == ["p1"]
    assert "1 pre-parsed files without text are blank pages" in caplog.text
    # Every page of the other source is blank: nothing gives its text.
    failed = [str(tmp_path / "q1.json"), str(tmp_path / "q2.json")]
    assert loader.failed_files == failed
    assert loader.recorded_paths == dict.fromkeys(failed, str(root / "blank.pdf"))
    assert "p2.json' gives no text" not in caplog.text


@pytest.mark.parametrize("source", [None, "", " "])
def test_a_document_without_text_or_a_source_is_a_page_of_nothing(
    tmp_path: Path, source: str | None
) -> None:
    # Regression: two files that record no source are not two pages of one.
    _write_page(tmp_path / "good.json", source)
    blank = _write_page(tmp_path / "blank.json", source, page_content="")
    loader = DirectoryLoader(tmp_path)
    assert [d.document_id for d in loader.load()] == ["good"]
    assert loader.recorded_paths == {str(blank): None}


@pytest.mark.parametrize("text", ["", "The half it read."])
def test_a_document_its_writer_failed_on_is_a_failed_file(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, text: str
) -> None:
    # Regression: no text unit is made of one (chunk_documents), so it
    # replaced what its document had indexed by nothing. A page of a source
    # too: the pages that load are not the whole of it.
    _write_page(tmp_path / "p1.json", "/src/book.pdf")
    page = _write_page(
        tmp_path / "p2.json", "/src/book.pdf", page_content=text, error_info="timeout"
    )
    loader = DirectoryLoader(tmp_path)
    with caplog.at_level("WARNING"):
        assert [d.document_id for d in loader.load()] == ["p1"]
    assert loader.failed_files == [str(page)]
    assert loader.recorded_paths == {str(page): "/src/book.pdf"}
    assert (
        f"Pre-parsed document '{page}' gives an error_info (what wrote it failed "
        "to process the document): not loaded; fix the file"
    ) in [record.getMessage() for record in caplog.records]


@pytest.mark.parametrize(
    "changes",
    [
        {"filters": {"team": None, "year": [2023, 2.5], "flag": True}},
        {"filters": {"team": [], "tags": [["x"], None]}},
        {"filters": {"team": "caf\u00e9 \U0001f600"}},
        {"filters": {}},
        {"filters": None},
        # No store gets the rest of the metadata, nor a file's own id.
        {"parser": {"note": _HALF_AN_EMOJI, "score": float("nan")}},
        {"document_id": _HALF_AN_EMOJI},
    ],
    ids=lambda value: ",".join(value),
)
def test_a_document_whose_values_a_store_holds_is_loaded(
    tmp_path: Path, changes: dict[str, Any]
) -> None:
    path = tmp_path / "memo.json"
    _write_json_doc(path, "memo", "Vendor ships \U0001f600 widgets.")
    data = json.loads(path.read_text(encoding="utf-8"))
    given = {k: v for k, v in changes.items() if k not in data}
    data |= {**{k: v for k, v in changes.items() if k in data}, "metadata": given}
    path.write_text(json.dumps(data), encoding="utf-8")
    loader = DirectoryLoader(tmp_path)
    (document,) = loader.load()
    assert loader.failed_files == []
    for key, value in given.items():
        assert repr(document.metadata[key]) == repr(value)


def test_duplicate_documents_collapse(tmp_path: Path) -> None:
    same = "the quick brown fox jumps over the lazy dog repeatedly today"
    _write_json_doc(tmp_path / "a.json", "id-a", same)
    _write_json_doc(tmp_path / "b.json", "id-b", same)
    _write_json_doc(
        tmp_path / "c.json", "id-c", "an entirely unrelated paragraph about ships"
    )
    loader = DirectoryLoader(tmp_path)
    docs = loader.deduplicate_documents(loader.load(), threshold=0.9)
    ids = {d.document_id for d in docs}
    # One of the two identical docs is dropped; the distinct one stays.
    assert len(docs) == 2
    assert "id-c" in ids


def test_dedup_noop_with_single_document(tmp_path: Path) -> None:
    _write_json_doc(tmp_path / "only.json", "id-only", "solitary content here")
    loader = DirectoryLoader(tmp_path)
    docs = loader.deduplicate_documents(loader.load(), threshold=0.9)
    assert len(docs) == 1


def test_dedup_keeps_all_when_distinct(tmp_path: Path) -> None:
    _write_json_doc(tmp_path / "a.json", "id-a", "alpha topic about astronomy stars")
    _write_json_doc(tmp_path / "b.json", "id-b", "beta topic regarding cooking recipes")
    loader = DirectoryLoader(tmp_path)
    docs = loader.deduplicate_documents(loader.load(), threshold=0.9)
    assert {d.document_id for d in docs} == {"id-a", "id-b"}


# --------------------------------------------------------------------------- #
# Module-level MinHash helpers
# --------------------------------------------------------------------------- #
def test_compute_minhash_returns_none_for_short_content() -> None:
    # Content shorter than the n-gram size cannot be shingled.
    assert compute_minhash((0, "ab"), num_permutations=64, n_grams=3) is None


def test_compute_minhash_returns_none_for_empty_content() -> None:
    assert compute_minhash((0, ""), num_permutations=64, n_grams=3) is None


def test_compute_minhash_identical_content_gives_full_similarity() -> None:
    text = "deterministic shingled content for similarity comparison"
    r1 = compute_minhash((0, text), num_permutations=64, n_grams=3)
    r2 = compute_minhash((1, text), num_permutations=64, n_grams=3)
    assert r1 is not None and r2 is not None
    assert r1[1].jaccard(r2[1]) == pytest.approx(1.0)


def test_dedup_keeps_the_preferred_copy(tmp_path: Path) -> None:
    # An incremental run prefers the already-indexed document: a new copy that
    # sorts first must not replace (and so delete) the indexed original.
    same = "the quick brown fox jumps over the lazy dog repeatedly today"
    _write_json_doc(tmp_path / "a_copy.json", "id-copy", same)
    _write_json_doc(tmp_path / "b_original.json", "id-original", same)
    loader = DirectoryLoader(tmp_path)
    docs = loader.load()
    assert [d.document_id for d in docs] == ["id-copy", "id-original"]

    kept = loader.deduplicate_documents(docs, threshold=0.9)
    assert [d.document_id for d in kept] == ["id-copy"]
    kept = loader.deduplicate_documents(
        docs, threshold=0.9, keep=lambda d: d.document_id == "id-original"
    )
    assert [d.document_id for d in kept] == ["id-original"]
    # An avoided document (its indexing failed) loses to its copy.
    kept = loader.deduplicate_documents(
        docs, threshold=0.9, avoid=lambda d: d.document_id == "id-copy"
    )
    assert [d.document_id for d in kept] == ["id-original"]


# --------------------------------------------------------------------------- #
# Near-duplicates: template documents are not copies
# --------------------------------------------------------------------------- #
def _clause(i: int) -> str:
    n, word = (i + 1) * 104729, ""
    while n:
        n, letter = divmod(n, 26)
        word += chr(97 + letter)
    return f"Clause {word}: the Vendor and the Buyer keep the {word} terms."


# A long form whose numbers are a small part of its text.
_TEMPLATE = (
    "SUPPLY AGREEMENT {number}, made on {date}. The Buyer shall pay {amount} "
    "USD within forty-five days of delivery. " + " ".join(_clause(i) for i in range(40))
)


def _template(document_id: str, **fields: str) -> Document:
    return Document(
        page_content=_TEMPLATE.format(**fields),
        document_id=document_id,
        file_name=f"{document_id}.txt",
        file_path=f"/corpus/{document_id}.txt",
    )


def test_a_template_filled_in_twice_keeps_both_documents(
    caplog: pytest.LogCaptureFixture,
) -> None:
    first = _template("a", number="1001", date="2020-01-15", amount="12,500")
    second = _template("b", number="1002", date="2021-03-02", amount="48,000")
    copy = _template("c", number="1001", date="2020-01-15", amount="12,500")
    loader = DirectoryLoader("/")
    loader.max_workers = 1
    with caplog.at_level("WARNING"):
        kept = loader.deduplicate_documents([first, second, copy], threshold=0.9)
    # The two contracts differ in a few numbers of a long shared text, which
    # read as copies at 0.9; the copy of the first holds its numbers.
    assert [d.document_id for d in kept] == ["a", "b"]
    assert "'c.txt' (of 'a.txt', similarity 1.00)" in caplog.text


def test_the_warning_names_the_first_20_dropped_documents(
    caplog: pytest.LogCaptureFixture,
) -> None:
    # A corpus of many copies keeps its WARNING one readable line.
    text = "the quick brown fox jumps over the lazy dog repeatedly today"
    documents = [
        Document(
            page_content=text,
            document_id=f"d{i:02d}",
            file_name=f"d{i:02d}.txt",
            file_path=f"/corpus/d{i:02d}.txt",
        )
        for i in range(23)
    ]
    loader = DirectoryLoader("/")
    loader.max_workers = 1
    with caplog.at_level("WARNING"):
        kept = loader.deduplicate_documents(documents, threshold=0.9)
    assert [d.document_id for d in kept] == ["d00"]
    (warning,) = [
        r.getMessage() for r in caplog.records if "Deduplication" in r.getMessage()
    ]
    assert warning.startswith("Deduplication dropped 22 near-duplicate document(s)")
    assert warning.count("(of 'd00.txt'") == 20
    assert "'d20.txt'" in warning and "'d21.txt'" not in warning
    assert warning.endswith(" and 2 more")


@pytest.mark.parametrize(
    ("dropped", "tail"), [(20, "similarity 1.00)"), (21, " and 1 more")]
)
def test_the_warning_counts_more_only_past_the_named_ones(
    caplog: pytest.LogCaptureFixture, dropped: int, tail: str
) -> None:
    # Exactly 20 dropped: all named, no "and 0 more" clause.
    text = "the quick brown fox jumps over the lazy dog repeatedly today"
    documents = [
        Document(
            page_content=text,
            document_id=f"d{i:02d}",
            file_name=f"d{i:02d}.txt",
            file_path=f"/corpus/d{i:02d}.txt",
        )
        for i in range(dropped + 1)
    ]
    loader = DirectoryLoader("/")
    loader.max_workers = 1
    with caplog.at_level("WARNING"):
        loader.deduplicate_documents(documents, threshold=0.9)
    (warning,) = [
        r.getMessage() for r in caplog.records if "Deduplication" in r.getMessage()
    ]
    assert warning.count("(of 'd00.txt'") == 20
    assert warning.endswith(tail)


def test_numbers_match_in_any_digit_script_in_their_order() -> None:
    from unified_kg_rag.adapters.ingestion.loader import numbers_digest

    # Full-width and Arabic-Indic digits read as the same numbers.
    assert numbers_digest("계약 금액 １２,５００원, 2020년") == numbers_digest(
        "계약 금액 12,500원, 2020년"
    )
    assert numbers_digest("المبلغ ٢٥٠٠") == numbers_digest("المبلغ 2500")
    assert numbers_digest("금액 12,500원") != numbers_digest("금액 12,600원")
    # Swapped dates or line amounts are another document.
    assert numbers_digest("from 03/04/2026") != numbers_digest("from 04/03/2026")
    # Han numerals count too.
    assert numbers_digest("合同金额三万元") != numbers_digest("合同金额四万元")


def test_the_dedup_threshold_is_the_configured_one() -> None:
    def word(i: int) -> str:
        return "".join(chr(97 + (i * k + k * k) % 26) for k in range(1, 7))

    base = " ".join(
        f"The {word(i)} crate leaves the {word(i + 40)} depot." for i in range(30)
    )
    # Two words replaced: a 3-gram similarity of 0.91.
    edited = base.replace(word(3), "zzzzzz").replace(word(7), "yyyyyy")
    documents = [
        Document(
            page_content=base, document_id="a", file_name="a.txt", file_path="a.txt"
        ),
        Document(
            page_content=edited, document_id="b", file_name="b.txt", file_path="b.txt"
        ),
    ]
    loader = DirectoryLoader("/")
    loader.max_workers = 1
    assert len(loader.deduplicate_documents(documents, threshold=0.85)) == 1
    assert len(loader.deduplicate_documents(documents, threshold=0.97)) == 2


def _near_copies(similarity_range: tuple[float, float], count: int) -> list[Document]:
    """``count`` documents and an edited copy of each, whose exact 3-gram
    Jaccard similarity lies in ``similarity_range``: base, copy, base, ..."""
    import random
    import string

    from unified_kg_rag.adapters.ingestion.loader import (
        DEDUP_N_GRAMS,
        document_shingles,
    )
    from unified_kg_rag.domain.ingestion.base_resolver import jaccard

    rnd = random.Random(7)
    low, high = similarity_range
    documents: list[Document] = []
    while len(documents) < 2 * count:
        words = [
            "".join(
                rnd.choice(string.ascii_lowercase) for _ in range(rnd.randint(3, 8))
            )
            for _ in range(rnd.randint(60, 200))
        ]
        base = " ".join(words)
        for _ in range(rnd.randint(1, 4)):
            words[rnd.randrange(len(words))] = "".join(
                rnd.choice(string.ascii_lowercase) for _ in range(5)
            )
        copy = " ".join(words)
        if (
            not low
            <= jaccard(
                document_shingles(base, DEDUP_N_GRAMS),
                document_shingles(copy, DEDUP_N_GRAMS),
            )
            < high
        ):
            continue
        for text in (base, copy):
            name = f"d{len(documents)}"
            documents.append(
                Document(
                    page_content=text,
                    document_id=name,
                    file_name=f"{name}.txt",
                    file_path=f"{name}.txt",
                )
            )
    return documents


def test_dedup_drops_the_copies_at_its_threshold_by_their_exact_similarity() -> None:
    # datasketch's own layout at 0.9 (5 bands of 25 rows) proposed a pair at
    # 0.90-0.92 about one time in three and the MinHash estimate decided:
    # 0.9 read as about 0.97. The resolver's layout proposes 99% of the pairs
    # at the threshold and their exact 3-gram similarity decides.
    loader = DirectoryLoader("/")
    loader.max_workers = 1
    at_threshold = _near_copies((0.90, 0.93), 40)
    kept = loader.deduplicate_documents(at_threshold, threshold=0.9)
    assert [d.document_id for d in kept] == [d.document_id for d in at_threshold[::2]]
    # Below it, none is dropped (the estimate dropped some at 0.88-0.90).
    below = _near_copies((0.86, 0.90), 40)
    assert len(loader.deduplicate_documents(below, threshold=0.9)) == len(below)


def test_a_dropped_copy_is_named_with_its_exact_similarity(
    caplog: pytest.LogCaptureFixture,
) -> None:
    from unified_kg_rag.adapters.ingestion.loader import (
        DEDUP_N_GRAMS,
        document_shingles,
    )
    from unified_kg_rag.domain.ingestion.base_resolver import jaccard

    base, copy = _near_copies((0.92, 0.95), 1)
    exact = jaccard(
        document_shingles(base.page_content, DEDUP_N_GRAMS),
        document_shingles(copy.page_content, DEDUP_N_GRAMS),
    )
    loader = DirectoryLoader("/")
    loader.max_workers = 1
    with caplog.at_level("WARNING"):
        loader.deduplicate_documents([base, copy], threshold=0.9)
    assert f"(of '{base.file_name}', similarity {exact:.2f})" in caplog.text


@pytest.mark.parametrize(
    ("first", "second"),
    [
        # Runs, ordinals, counters, dates and units of every kind: the list
        # of units a numeral stands before is open, so none is consulted.
        ("合同金额三万元", "合同金额四万元"),
        ("第三期工程", "第四期工程"),
        ("二〇二六年", "二〇二七年"),
        ("三月五日交货", "四月五日交货"),
        ("契約期間は三ヶ月とする", "契約期間は六ヶ月とする"),
        ("手数料は売上の三割", "手数料は売上の二割"),
        ("距離は五キロ", "距離は八キロ"),
        ("总额为一兆円", "总额为二兆円"),
        ("合同期限为两年", "合同期限为三年"),
        ("面积为五平方米", "面积为六平方米"),
        ("货物存放在三层", "货物存放在五层"),
        ("价格打八折", "价格打九折"),
        ("每三季度结算", "每四季度结算"),
        ("由三方签署", "由四方签署"),
        # The financial forms of a sum in words (大写).
        ("人民币壹拾万元整", "人民币贰拾万元整"),
        ("金額は金壱萬円", "金額は金弐萬円"),
    ],
)
def test_every_han_numeral_reads_as_a_number(first: str, second: str) -> None:
    from unified_kg_rag.adapters.ingestion.loader import numbers_digest

    assert numbers_digest(first) != numbers_digest(second)


def test_a_numeral_inside_a_word_keeps_a_copy_on_the_safe_side() -> None:
    from unified_kg_rag.adapters.ingestion.loader import numbers_digest

    # A numeral inside an ordinary word (一起 "together", 统一 "unify") is
    # read too: an edit of such a word keeps both documents, an extra copy
    # indexed rather than a document lost.
    assert numbers_digest("我们一起出发") != numbers_digest("我们出发")
    # Words of no numeral leave the digest.
    assert numbers_digest("仓库，检查") == numbers_digest("仓库，检查。")


def test_dedup_frees_each_shingle_set_once_no_pair_needs_it(monkeypatch) -> None:
    # Every shingle set built was kept for the whole pass, the dropped
    # copies' too: many copies of a large document held its 3-gram set
    # (megabytes for a long CJK text) once each.
    import weakref

    from unified_kg_rag.adapters.ingestion import loader as loader_module

    class Shingles(frozenset):
        pass

    live: set[int] = set()
    peak = [0]
    build = loader_module.document_shingles

    def tracked(text: str, n_grams: int) -> frozenset[str]:
        shingles = Shingles(build(text, n_grams))
        live.add(id(shingles))
        weakref.finalize(shingles, live.discard, id(shingles))
        peak[0] = max(peak[0], len(live))
        return shingles

    text = "Vendor supplies widgets to Buyer under the yearly framework agreement. "
    texts = [text * 4 + "x" * n for n in range(6)]
    signatures = {}
    for index, content in enumerate(texts):
        result = compute_minhash(
            (index, content),
            loader_module.DEDUP_MINHASH_PERMUTATIONS,
            loader_module.DEDUP_N_GRAMS,
        )
        assert result is not None
        signatures[index] = (result[1], result[2])
    monkeypatch.setattr(loader_module, "document_shingles", tracked)

    duplicates = DirectoryLoader("/")._find_duplicates(
        signatures, texts, {i: i for i in range(len(texts))}, 0.9
    )

    assert set(duplicates) == {1, 2, 3, 4, 5}
    assert peak[0] <= 2
    assert not live
