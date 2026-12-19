# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""One document filter key rule on every side (AWS-free).

A document filter key is one OpenSearch field name segment (``attr_<key>``):
read in NFC, 1 to 128 letters of any script with their combining marks,
digits, ``_`` and ``-``. A document's own filters (``InputDocument.filters``,
a pre-parsed document's ``filters`` metadata), a seed graph's ``filters`` and
a query's ``attr_<key>`` give each key one verdict. ``seed_graph``, which
every item of a seed graph carries, only a query may name.
"""

from __future__ import annotations

import json
import unicodedata
from pathlib import Path

import pytest
from pydantic import ValidationError

from unified_kg_rag.adapters.ingestion.loader import DirectoryLoader
from unified_kg_rag.domain.ingestion.seed_graph import SEED_FILTER_KEY
from unified_kg_rag.domain.models.config import SeedGraphConfig
from unified_kg_rag.domain.models.document import InputDocument
from unified_kg_rag.domain.retrieval.filters import typed_filter_values
from unified_kg_rag.domain.retrieval.source_fields import (
    RESERVED_FILTER_KEYS,
    document_filter_key,
)
from unified_kg_rag.shared import InvalidFilterError

pytestmark = pytest.mark.unit


def _nfd(text: str) -> str:
    return unicodedata.normalize("NFD", text)


# Keys every side takes, as given: composed, decomposed (macOS writes names
# so), and scripts whose letters carry combining marks NFC keeps.
TAKEN = [
    "category",
    "file",
    "cost-center",
    "x" * 128,
    # 200 characters as given, 100 composed: the rule reads the NFC form.
    _nfd("é" * 100),
    "café",
    _nfd("café"),
    _nfd("é_x"),
    "A\u030angstrom",
    _nfd("분류"),
    "分類",
    _nfd("デ"),
    "हिन्दी",
    "ที่ตั้ง",
    "مَدِينَة",
]
# Keys no side takes: an object path, a space or another sign, a mark with
# no letter, an invisible joiner, none, or one too long.
REFUSED = ["a.b", "a b", "a/b", "\u0301x", "a\u200cb", "", "x" * 129]


def _input_document(key: str) -> bool:
    try:
        InputDocument(id="memo.txt", text="Vendor ships parts.", filters={key: "v"})
    except ValidationError:
        return False
    return True


def _seed_graph(key: str) -> bool:
    try:
        SeedGraphConfig(
            name="procure", kind="jsonl", path="seed.jsonl", filters={key: "v"}
        )
    except ValidationError:
        return False
    return True


def _pre_parsed(key: str, root: Path) -> bool:
    root.mkdir()
    document = {
        "page_content": "Vendor ships parts.",
        "document_id": "memo",
        "file_name": "memo.txt",
        "file_path": str(root / "memo.txt"),
        "metadata": {"filters": {key: "v"}},
    }
    (root / "memo.json").write_text(json.dumps(document), encoding="utf-8")
    loader = DirectoryLoader(root)
    return bool(loader.load())


def _query(key: str) -> bool:
    try:
        typed_filter_values({f"attr_{key}": "v"})
        typed_filter_values({f"attributes.filters.{key}": "v"})
    except InvalidFilterError:
        return False
    return True


def _verdicts(key: str, tmp_path: Path) -> dict[str, bool]:
    return {
        "InputDocument": _input_document(key),
        "seed graph": _seed_graph(key),
        "pre-parsed": _pre_parsed(key, tmp_path / "corpus"),
        "query": _query(key),
    }


@pytest.mark.parametrize("key", TAKEN)
def test_every_side_takes_a_key_in_any_script(key: str, tmp_path: Path) -> None:
    assert _verdicts(key, tmp_path) == dict.fromkeys(
        ["InputDocument", "seed graph", "pre-parsed", "query"], True
    )
    composed = unicodedata.normalize("NFC", key)
    assert document_filter_key(key) == composed
    assert typed_filter_values({f"attr_{key}": "v"}) == {f"attr_{composed}": "v"}
    seed = SeedGraphConfig(
        name="procure", kind="jsonl", path="seed.jsonl", filters={key: "v"}
    )
    assert seed.filters == {composed: "v"}


@pytest.mark.parametrize("key", REFUSED)
def test_every_side_refuses_a_key_outside_the_rule(key: str, tmp_path: Path) -> None:
    assert _verdicts(key, tmp_path) == dict.fromkeys(
        ["InputDocument", "seed graph", "pre-parsed", "query"], False
    )
    with pytest.raises(InvalidFilterError, match="letters of any script"):
        document_filter_key(key)


def test_only_a_query_names_the_reserved_key(tmp_path: Path) -> None:
    # Every item of a seed graph carries it: a document giving it would
    # answer a seed-scoped query as if the seed stated it.
    assert _verdicts(SEED_FILTER_KEY, tmp_path) == {
        "InputDocument": False,
        "seed graph": False,
        "pre-parsed": False,
        "query": True,
    }
    assert RESERVED_FILTER_KEYS == {SEED_FILTER_KEY}
    with pytest.raises(ValidationError, match="'seed_graph' is reserved"):
        InputDocument(id="memo.txt", text="x", filters={SEED_FILTER_KEY: "procure"})


def test_a_refused_pre_parsed_file_is_named_and_its_key_is_not(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    # The key is the document's metadata: the WARNING names the file and
    # the rule.
    with caplog.at_level("WARNING"):
        assert not _pre_parsed("budget.owner", tmp_path / "corpus")
    assert "memo.json' gives a filter key that is not 1 to 128 letters" in caplog.text
    assert "budget.owner" not in caplog.text
    caplog.clear()
    with caplog.at_level("WARNING"):
        assert not _pre_parsed(SEED_FILTER_KEY, tmp_path / "other")
    assert "gives the filter key 'seed_graph', which every item of a seed" in (
        caplog.text
    )


def test_a_message_names_the_key_in_nfc() -> None:
    with pytest.raises(ValidationError, match="filter key 'é.x'"):
        InputDocument(id="memo.txt", text="x", filters={_nfd("é.x"): "v"})
    with pytest.raises(InvalidFilterError, match="filter key 'é.x'"):
        typed_filter_values({f"attr_{_nfd('é.x')}": "v"})
