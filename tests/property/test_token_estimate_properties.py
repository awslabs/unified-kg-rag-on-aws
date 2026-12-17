# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""The compiled-regex token estimate matches a per-character reference.

``estimate_token_count`` is the only counter for models without CountTokens
(the default Claude 5.5 models), so it runs over every context section of
every query; it scans with one compiled class per cost instead of a
per-character Python loop. The reference below is that loop over the
script table (``shared.utils.scripts``): each character costs its script's
twelfths of a token, a CJK symbol or full-width form one token, a letter
or mark of no script of the table the unmeasured rate's.

``token_units`` once scanned the text once per cost class (16 scans of
every non-ASCII text, 2-4x slower on Korean or accented Latin than one
scan); it now collects the non-ASCII characters once and prices each
distinct one once. ``_class_by_class_units`` keeps that scan per class as
the second reference, and a count of the whole-text scans pins the speed.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Iterator
from typing import Any

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from unified_kg_rag.adapters.llm import token_estimate
from unified_kg_rag.adapters.llm.token_estimate import (
    estimate_token_count,
    token_units,
)
from unified_kg_rag.shared.utils.scripts import (
    DENSE_SCRIPT_TOKEN_RANGES,
    SCRIPTS,
    SYMBOL_CHARS_PER_TOKEN,
    UNMEASURED_CHARS_PER_TOKEN,
    script_of,
)

pytestmark = pytest.mark.property

# The ranges beside the dense letters that count one token a character.
_SYMBOL_RANGES: tuple[tuple[int, int], ...] = (
    (0x2E80, 0x2FDF),  # CJK radicals / Kangxi
    (0x3000, 0x303F),  # CJK symbols and punctuation
    (0xFF00, 0xFFEF),  # Half/full-width forms
)


def _reference_units(text: str) -> int:
    units = 0
    for ch in text:
        if any(lo <= ord(ch) <= hi for lo, hi in _SYMBOL_RANGES):
            units += 12
        elif (script := script_of(ch)) is not None:
            units += round(12 / script.chars_per_token)
        elif unicodedata.category(ch)[0] in "LM":
            units += round(12 / UNMEASURED_CHARS_PER_TOKEN)
        elif unicodedata.category(ch)[0] == "S" and ord(ch) > 0xFF:
            units += round(12 / SYMBOL_CHARS_PER_TOKEN)
        else:
            units += 3
    return units


def _reference_estimate(text: str) -> int:
    if not text:
        return 0
    return max(len(text.split()), _reference_units(text) // 12, 1)


def test_every_rate_is_a_whole_number_of_twelfths() -> None:
    for script in SCRIPTS:
        units = 12 / script.chars_per_token
        assert abs(units - round(units)) < 1e-9, script.name
        # The chunk-size bound (chunk_length.max_chars) holds for rates of
        # at most four characters a token.
        assert script.chars_per_token <= 4


def test_the_dense_token_ranges_are_the_dense_letters_and_the_symbols() -> None:
    for lo, hi in DENSE_SCRIPT_TOKEN_RANGES:
        for cp in (lo, hi):
            assert _reference_units(chr(cp)) == 12, hex(cp)


# Every block edge and its neighbours, so off-by-one bounds are exercised.
_EDGES = sorted(
    {
        chr(cp)
        for lo, hi in (
            *(span for s in SCRIPTS for span in s.ranges),
            *_SYMBOL_RANGES,
        )
        for cp in (lo - 1, lo, lo + 1, hi - 1, hi, hi + 1)
    }
)
_MULTILINGUAL = st.text(
    alphabet=st.one_of(
        st.characters(),  # any codepoint outside the surrogate block
        st.sampled_from(_EDGES),
        st.sampled_from(
            list("가나다 漢字 ひらがな カタカナ ＡＢ 。、 abc Жд ש ع ह ก \t\n")
        ),
    ),
    max_size=400,
)


@settings(max_examples=500, deadline=None)
@given(_MULTILINGUAL)
def test_estimate_matches_reference(text: str) -> None:
    assert estimate_token_count(text) == _reference_estimate(text)


@settings(max_examples=200, deadline=None)
@given(_MULTILINGUAL, _MULTILINGUAL)
def test_units_are_additive(first: str, second: str) -> None:
    assert token_units(first + second) == token_units(first) + token_units(second)


def test_estimate_counts_each_block_edge() -> None:
    for ch in _EDGES:
        text = ch * 8
        assert estimate_token_count(text) == _reference_estimate(text), hex(ord(ch))


def _class_by_class_units(text: str) -> int:
    """``token_units`` as it was: one scan of ``text`` per cost class, one
    more for the letters, marks and symbols of no listed script."""
    units = token_estimate._BASE_UNITS * len(text)
    if text.isascii():
        return units
    for extra, pattern in token_estimate._COST_CLASSES:
        units += extra * len(pattern.findall(text))
    unlisted = token_estimate._UNLISTED.findall(text)
    units += token_estimate._UNLISTED_EXTRA * sum(
        unicodedata.category(ch)[0] in "LM" for ch in unlisted
    )
    units += token_estimate._SYMBOL_EXTRA * sum(
        unicodedata.category(ch)[0] == "S" and ch > "\xff" for ch in unlisted
    )
    return units


# Sentences of the scripts the rates were measured for, mixed with Latin
# names and numbers as real context sections are.
_SENTENCES = st.sampled_from(
    [
        "서울은 대한민국의 수도이며 한강을 끼고 있다. ",
        "東京は日本の首都であり、人口は約1400万人です。",
        "北京是中华人民共和国的首都。",
        "Café São Paulo, Zürich and Kraków are cities. ",
        "Москва — столица России. ",
        "Η Αθήνα είναι η πρωτεύουσα της Ελλάδας. ",
        "ירושלים היא בירת ישראל. ",
        "القاهرة هي عاصمة مصر. ",
        "नई दिल्ली भारत की राजधानी है। ",
        "กรุงเทพมหานครเป็นเมืองหลวงของประเทศไทย ",
        "சென்னை தமிழ்நாட்டின் தலைநகரம். ",
        "თბილისი საქართველოს დედაქალაქია. ",
        "አዲስ አበባ የኢትዮጵያ ዋና ከተማ ናት። ",
        "Vendor ID 4711, Q3 2025: ",
    ]
)


@settings(max_examples=500, deadline=None)
@given(st.one_of(_MULTILINGUAL, st.lists(_SENTENCES, max_size=40).map("".join)))
def test_units_equal_the_scan_per_class(text: str) -> None:
    assert token_units(text) == _class_by_class_units(text)


class _CountingPattern:
    """A compiled pattern that counts the calls handed a whole text."""

    def __init__(self, pattern: re.Pattern[str], text: str, scans: list[str]) -> None:
        self._pattern, self._text, self._scans = pattern, text, scans

    def __getattr__(self, name: str) -> Any:
        method = getattr(self._pattern, name)

        def counted(string: str, *args: Any, **kwargs: Any) -> Any:
            if string == self._text:
                self._scans.append(name)
            return method(string, *args, **kwargs)

        return counted


@pytest.fixture
def _cold_prices() -> Iterator[None]:
    token_estimate._reset_prices()
    yield
    token_estimate._reset_prices()


@pytest.mark.usefixtures("_cold_prices")
@pytest.mark.parametrize(
    "sentence",
    [
        "서울은 대한민국의 수도이며 한강을 끼고 있다. Vendor 4711. ",
        "Café São Paulo, Zürich and Kraków are cities. ",
        "Москва — столица России. ",
    ],
)
def test_a_section_is_scanned_a_fixed_number_of_times(
    monkeypatch: pytest.MonkeyPatch, sentence: str
) -> None:
    # A 1.5 KB context section, as the query path estimates each one.
    section = (sentence * 60)[:1500]
    scans: list[str] = []
    for name in ("_ASCII_RUN", "_UNLISTED"):
        if (pattern := getattr(token_estimate, name, None)) is not None:
            monkeypatch.setattr(
                token_estimate, name, _CountingPattern(pattern, section, scans)
            )
    monkeypatch.setattr(
        token_estimate,
        "_COST_CLASSES",
        tuple(
            (extra, _CountingPattern(pattern, section, scans))
            for extra, pattern in token_estimate._COST_CLASSES
        ),
    )
    expected = _class_by_class_units(section)
    scans.clear()
    assert token_units(section) == expected
    # At most one regex scan of the section (the ASCII runs of a text
    # averaging two UTF-8 bytes a character or fewer), however many cost
    # classes there are.
    assert len(scans) <= 1, scans


@pytest.mark.usefixtures("_cold_prices")
@settings(max_examples=50, deadline=None)
@given(_MULTILINGUAL)
def test_a_full_price_table_starts_over(text: str) -> None:
    # More distinct characters than the table keeps: it refills, the
    # counts stay the reference's.
    limit = token_estimate._PRICED_CHARS
    token_estimate._PRICED_CHARS = 0x80 + 4
    try:
        assert token_units(text) == _class_by_class_units(text)
        assert len(token_estimate._PRICES) <= 0x80 + 4
    finally:
        token_estimate._PRICED_CHARS = limit
