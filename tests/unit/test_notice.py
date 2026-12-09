# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""NOTICE names files that exist and carries each upstream's notice.

NOTICE credits the projects the package ports (and the file the Lucene
filters were ported to); a rename of that file, or of a file NOTICE refers
to for the rest, would leave the attribution pointing at nothing.
"""

from __future__ import annotations

import re

import pytest

from tests.fixtures.docs_check import REPO_ROOT

pytestmark = pytest.mark.unit

NOTICE = REPO_ROOT / "NOTICE"
# A repository path (a package or top-level directory, then a file), or a
# top-level licence file named in capitals.
_PATH = re.compile(
    r"\b(?:unified_kg_rag|console|docs|scripts|tests)/[\w./-]*\w"
    r"|\b(?:LICENSE|THIRD_PARTY_LICENSES)\b"
)


def named_paths(text: str) -> list[str]:
    return _PATH.findall(text)


def test_notice_names_only_files_that_exist() -> None:
    paths = named_paths(NOTICE.read_text(encoding="utf-8"))
    assert "unified_kg_rag/adapters/local/search_engine/lucene_filters.py" in paths
    assert "THIRD_PARTY_LICENSES" in paths
    missing = [path for path in paths if not (REPO_ROOT / path).exists()]
    assert not missing, f"NOTICE names files that do not exist: {missing}"


def test_the_path_pattern_reads_a_wrapped_notice_line() -> None:
    assert named_paths("ported to\nunified_kg_rag/a/b.py) and LICENSE.") == [
        "unified_kg_rag/a/b.py",
        "LICENSE",
    ]


def test_notice_carries_each_upstream_notice() -> None:
    text = NOTICE.read_text(encoding="utf-8")
    # Lucene's own first notice, as its NOTICE.txt writes it.
    assert (
        "Apache Lucene\nCopyright 2001-2022 The Apache Software Foundation\n\n"
        "This product includes software developed at\n"
        "The Apache Software Foundation (http://www.apache.org/)."
    ) in text
    # The MIT permission notice of each ported project, with its copyright.
    for holder in (
        "Copyright (c) Microsoft Corporation.",
        "Copyright (c) 2025 LightRAG Team",
        "Copyright (c) 2025 OSU Natural Language Processing",
        "Copyright (c) Parth Sarthi",
    ):
        start = text.index(holder)
        assert "Permission is hereby granted, free of charge" in text[start:][:200]
    assert text.count("Permission is hereby granted, free of charge") == 4


def test_the_lucene_port_names_its_origin() -> None:
    source = (
        REPO_ROOT / "unified_kg_rag/adapters/local/search_engine/lucene_filters.py"
    ).read_text(encoding="utf-8")
    assert "Portions derived from Apache Lucene 9.12" in source.split('"""')[0]
