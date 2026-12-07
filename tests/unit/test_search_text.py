# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""A query is searched as ``search_text`` reads it, on both halves.

Queries were NFC-normalized and stripped of invisible characters at their
ends only, so a question pasted with zero-width spaces, typed in full-width
ASCII or half-width Katakana (an IME), or with ideographic spaces
retrieved other chunks than the same question typed plainly (a real
KorQuAD/JSQuAD/CMRC index: 0-10% of top-10 lists identical under
zero-width spaces, half-width Katakana Japanese hit@5 1.00 -> 0.93).
"""

from __future__ import annotations

from typing import Any

import pytest

from unified_kg_rag.adapters.retrievers.opensearch_retriever import (
    OpenSearchRetriever,
    _lexical_query_text,
)
from unified_kg_rag.domain.models import SearchType
from unified_kg_rag.shared.utils import search_text

pytestmark = pytest.mark.unit

_PLAIN = "AWS를 쓰는 회사는 어디인가요? ガス会社 Microsoft"


def _zero_width(text: str) -> str:
    return "".join(ch + ("\u200b" if i % 3 == 2 else "") for i, ch in enumerate(text))


def _full_width(text: str) -> str:
    return "".join(
        chr(ord(ch) + 0xFEE0) if ch.isascii() and ch.isalnum() else ch for ch in text
    )


_VARIANTS = {
    "zero-width spaces": _zero_width(_PLAIN),
    "soft hyphen": _PLAIN.replace("Microsoft", "Micro\u00adsoft"),
    "full-width ASCII": _full_width(_PLAIN),
    "half-width Katakana": _PLAIN.replace("ガス", "ｶﾞｽ"),
    "ideographic spaces": _PLAIN.replace(" ", "　"),
    "direction marks": "\u200f" + _PLAIN.replace(" ", " \u200e"),
    "decomposed Hangul": __import__("unicodedata").normalize("NFD", _PLAIN),
}


@pytest.mark.parametrize("variant", sorted(_VARIANTS))
def test_a_variant_reads_as_the_plain_query(variant: str) -> None:
    assert search_text(_VARIANTS[variant]) == _PLAIN


def test_joiners_that_spell_words_stay() -> None:
    # The zero-width non-joiner spells Persian words, the joiner Indic ones.
    for text in ("می\u200cخواهم", "क्\u200dष"):
        assert search_text(text) == text


@pytest.mark.parametrize("variant", sorted(_VARIANTS))
def test_the_lexical_side_searches_the_plain_query(variant: str) -> None:
    assert _lexical_query_text(_VARIANTS[variant], 150) == _lexical_query_text(
        _PLAIN, 150
    )


@pytest.mark.parametrize("variant", sorted(_VARIANTS))
async def test_the_vector_side_embeds_the_plain_query(variant: str) -> None:
    retriever = object.__new__(OpenSearchRetriever)
    embedded: list[str] = []

    async def embed(text: str) -> list[float]:
        embedded.append(text)
        return [0.0]

    retriever._embed_query_cached = embed  # type: ignore[method-assign]
    vector: Any = await retriever._get_query_vector(
        _VARIANTS[variant], SearchType.HYBRID, ["any"]
    )
    assert vector == [0.0]
    assert embedded == [_PLAIN]
