# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Property-based tests for the one digit fold and the one width fold.

Digits were folded three times (name keys, the deduplication digest, the
embedded analyzers' ``DecimalDigitFilter`` port) and width twice, with
different ranges (the query text's and the ``cjk`` analyzers'). Each side
now reads one helper; these pin that they agree on any text.
"""

from __future__ import annotations

import unicodedata

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from unified_kg_rag.adapters.local.search_engine.analyzers import (
    cjk_width_fold,
    get_analyzer,
)
from unified_kg_rag.adapters.local.search_engine.lucene_filters import decimal_digits
from unified_kg_rag.shared.utils.common import ascii_digits, match_fold, search_text
from unified_kg_rag.shared.utils.scripts import INVISIBLE_FORMAT_CHARS, fold_width

pytestmark = pytest.mark.property

# Text dense in the characters the folds read: the CJK symbols and the
# half- and full-width forms, digits of several scripts, letters, spaces.
_FOLDED = st.text(
    alphabet=st.one_of(
        st.characters(min_codepoint=0x3000, max_codepoint=0x3010),
        st.characters(min_codepoint=0xFF00, max_codepoint=0xFFA0),
        st.sampled_from("0123456789٠١٢٣۴০১२३๕ abcガカ漢"),
        st.characters(),
    ),
    max_size=24,
)
_INVISIBLE = str.maketrans(dict.fromkeys(INVISIBLE_FORMAT_CHARS))
# Text dense in what the case fold reads apart: the Turkish dotted and
# dotless I, the soft-dotted letters, precomposed accented vowels and the
# combining marks (dot above among them), with any other character.
_CASED = st.lists(
    st.one_of(
        st.sampled_from("İIiıjJaeoÍÌßΣς"),
        st.sampled_from("\u0307\u0301\u0308\u0300\u0323\u0327"),
        st.characters(min_codepoint=0x0300, max_codepoint=0x036F),
        st.characters(),
    ),
    max_size=16,
).map("".join)


@settings(max_examples=500, deadline=None)
@given(_FOLDED)
def test_the_lucene_digit_filter_is_the_digit_fold(text: str) -> None:
    assert decimal_digits(text) == ascii_digits(text)
    assert "".join(
        str(unicodedata.decimal(ch)) if ch.isdecimal() else ch for ch in text
    ) == ascii_digits(text)


@settings(max_examples=500, deadline=None)
@given(_FOLDED)
def test_the_query_text_and_the_cjk_analyzers_fold_width_alike(text: str) -> None:
    assert cjk_width_fold(text) == fold_width(text)
    assert search_text(text) == unicodedata.normalize(
        "NFC", fold_width(text.translate(_INVISIBLE))
    )


@settings(max_examples=300, deadline=None)
@given(_FOLDED)
def test_an_ideographic_space_splits_cjk_tokens_as_a_space_does(text: str) -> None:
    # The width fold reads U+3000 as a space, which Lucene's cjk_width does
    # not: the tokens are the same either way.
    for name in ("cjk", "cjk_script_split"):
        analyze = get_analyzer(name)
        assert analyze(text.replace(" ", "\u3000")) == analyze(text)


@settings(max_examples=2000, deadline=None)
@given(_CASED, st.booleans())
def test_the_match_fold_is_idempotent(text: str, keep_case: bool) -> None:
    # A folded name is keyed again (an entity key of a key, the evaluation
    # of a normalized answer): it must not move, and must stay composed.
    folded = match_fold(text, keep_case=keep_case)
    assert match_fold(folded, keep_case=keep_case) == folded
    assert unicodedata.is_normalized("NFC", folded)


@pytest.mark.parametrize(
    ("decomposed", "composed"),
    [("İ\u0301zmir", "Ízmir"), ("İ\u0308", "Ï")],
)
def test_a_dotted_capital_before_a_mark_folds_as_its_composed_spelling(
    decomposed: str, composed: str
) -> None:
    assert match_fold(decomposed) == match_fold(composed)
