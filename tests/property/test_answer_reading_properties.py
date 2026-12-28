# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Property-based tests for the numbers and phrases an answer states
(``stated_numbers``, ``phrase_in_text``): a range states what its two ends
state, whatever mark joins them, a word later in a clause leaves an amount
as it was, and a number is the same in Arabic and in ASCII signs."""

from __future__ import annotations

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from unified_kg_rag.domain.languages import profiles
from unified_kg_rag.evaluation import text_matching as tm
from unified_kg_rag.evaluation.text_matching import (
    normalize_answer,
    phrase_in_text,
    stated_numbers,
)

pytestmark = pytest.mark.property

# Every two units of one measure (``LanguageProfile.measure_units``), and
# whether the second is as large as the first or writes its letters on
# ("分", "分钟"). A unit that an earlier measure of the language writes too
# ("分", a minute of time and of arc) is read as that one's, so it opens no
# pair of the later one; 千米 and 米 write one unit after a numeral.
_PAIRS = [
    (
        language.code.value,
        first,
        second,
        place <= other or second.startswith(first),
    )
    for language in profiles()
    for index, measure in enumerate(language.measure_units)
    for place, units in enumerate(measure)
    for other, others in enumerate(measure)
    for first in units
    for second in others
    if not any(first in u for m in language.measure_units[:index] for u in m)
    and (place <= other or first.removeprefix("千") != second)
]


@settings(max_examples=400, deadline=None)
@given(
    pair=st.sampled_from(_PAIRS),
    start=st.integers(min_value=1, max_value=2999),
    end=st.integers(min_value=1, max_value=2999),
    space=st.sampled_from(["", " "]),
)
def test_a_dash_between_two_units_of_a_measure_joins_a_range_that_grows(
    pair: tuple[str, str, str, bool], start: int, end: int, space: str
) -> None:
    language, first, second, grows = pair
    opening, closing = f"{start}{space}{first}", f"{end}{space}{second}"
    text = f"{opening}-{closing}"
    if grows:
        assert stated_numbers(text, language) == stated_numbers(
            opening, language
        ) | stated_numbers(closing, language)
    # Before a smaller unit the dash is the sign of a value.
    assert phrase_in_text(closing, text, language) is grows
    assert phrase_in_text(f"-{closing}", text, language) is not grows


@settings(max_examples=300, deadline=None)
@given(
    number=st.integers(min_value=1, max_value=9999),
    space=st.sampled_from(["", " "]),
    unit=st.sampled_from(["kg", "km/h", "ms", "GB", "°C", "m", "M", "k", "名"]),
    glued=st.sampled_from(["的产品由", "で", "ของ"]),
    later=st.sampled_from(["AWS", "Acme2", "X", "公司", "会社", "บริษัท", "회사"]),
    tail=st.sampled_from(["", "提供", "が払う", "に3台"]),
)
def test_a_word_later_in_unspaced_text_leaves_an_amount_as_it_was(
    number: int, space: str, unit: str, glued: str, later: str, tail: str
) -> None:
    clause = f"重量は{number}{space}{unit}{glued}"
    for gold in (f"{number}{unit}", f"{number} {unit}", str(number)):
        assert phrase_in_text(gold, clause + later + tail) is phrase_in_text(
            gold, clause
        ), gold


# How an amount may be written around its number: glued or spaced, with a
# currency sign, a percent, a degree, a unit symbol or a word.
_AMOUNTS = [
    "{}", "${}", "₩{}", "{}€", "{}%", "{} %", "{}°C", "{} °C", "{}°", "{}'", "{}kg",
    "{} kg", "{} m", "{}km/h", "{} BC", "{}명", "{}년", "{}만 원", "{}年", "{}円", "{}度",
    "{} 个月", "{}คน", "{} ปี", "{}م",
]  # fmt: skip
_RANGE_DASHES = "-\u2010\u2011\u2012\u2013\u2014\u2015\u2212"
_RANGE_TILDES = "~\uff5e\u301c\u223c"


@settings(max_examples=600, deadline=None)
@given(
    amount=st.sampled_from(_AMOUNTS),
    unit_once=st.booleans(),
    ends=st.tuples(st.integers(1, 2999), st.integers(1, 2999)),
    signed=st.booleans(),
    marks=st.lists(
        st.sampled_from(_RANGE_DASHES + _RANGE_TILDES), min_size=2, max_size=2
    ),
    spaced=st.tuples(st.booleans(), st.booleans()),
    language=st.sampled_from([None, "en", "ko", "ja", "zh", "th", "ar"]),
)
def test_a_range_reads_the_same_with_any_mark_and_spacing(
    amount: str,
    unit_once: bool,
    ends: tuple[int, int],
    signed: bool,
    marks: list[str],
    spaced: tuple[bool, bool],
    language: str | None,
) -> None:
    low, high = ends
    opening = str(low) if unit_once else amount.format(low)
    closing = amount.format(high)
    if signed:
        opening = f"-{opening}"
    first, second = (
        f"{opening} {mark} {closing}" if space else f"{opening}{mark}{closing}"
        for mark, space in zip(marks, spaced, strict=True)
    )
    numbers = stated_numbers(opening, language) | stated_numbers(closing, language)
    assert stated_numbers(first, language) == numbers, first
    assert normalize_answer(first, language) == normalize_answer(second, language)
    for gold in (closing, second):
        assert phrase_in_text(gold, first, language), gold
    if closing[0].isdigit() and low != high:
        assert not phrase_in_text(f"-{closing}", first, language)


@settings(max_examples=200, deadline=None)
@given(
    before=st.sampled_from(["", " ", "약", "温度", "about ", "5", "5%", "(", "Acme"]),
    tilde=st.sampled_from(_RANGE_TILDES),
    number=st.integers(1, 2999),
)
def test_a_tilde_is_never_a_sign(before: str, tilde: str, number: int) -> None:
    text = f"{before}{tilde}{number}"
    assert all(value >= 0 for value in stated_numbers(text))
    assert "-" not in normalize_answer(text)


_ARABIC_DIGITS = str.maketrans("0123456789", "٠١٢٣٤٥٦٧٨٩")


@settings(max_examples=300, deadline=None)
@given(
    whole=st.integers(0, 10**9),
    decimals=st.sampled_from(["", ".5", ".25"]),
    percent=st.sampled_from(["", "%", " %"]),
    comma=st.sampled_from("٬،"),
    arabic_digits=st.booleans(),
)
def test_a_number_in_arabic_signs_is_the_number_in_ascii_ones(
    whole: int, decimals: str, percent: str, comma: str, arabic_digits: bool
) -> None:
    plain = f"{whole:,}{decimals}{percent}"
    written = plain.replace(",", comma).replace(".", "٫").replace("%", "٪")
    if arabic_digits:
        written = written.translate(_ARABIC_DIGITS)
    text = f"بلغت القيمة {written} في المتوسط."
    assert stated_numbers(text, "ar") == {float(f"{whole}{decimals}")}
    assert phrase_in_text(plain, text, "ar")
    assert normalize_answer(written, "ar") == normalize_answer(plain)


# Letters whose case fold is longer or shorter than they are, dashes, signs
# and marks, digits, unit symbols and letters of scripts of every spacing.
_ANY_TEXT = st.text(
    st.sampled_from(
        "ßẞŉǰΐևᾳİıſKaAbBiImMgGkKhHsS的年は가ก์हि्אב٥5๕"
        "0123456789 \n\t.,:;/-–—−~〜％%°′'’\"“”()[]（）、，。·$€₩£+#*_|&^…"
    ),
    max_size=24,
)


@settings(max_examples=1500, deadline=None)
@given(text=_ANY_TEXT, phrase=_ANY_TEXT, language=st.sampled_from([None, "de", "it"]))
def test_every_two_texts_compare(text: str, phrase: str, language: str | None) -> None:
    # The matcher raises on none, and reads one token folded and as written.
    written = tm._written_form(text, language)
    assert len(tm._folded_form(written).split()) == len(written.split())
    for gold in (phrase, "5", f"5 {phrase}"):
        assert phrase_in_text(gold, text, language) in (True, False)
