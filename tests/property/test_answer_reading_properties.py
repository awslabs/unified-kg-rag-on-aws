# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Property-based tests for the numbers and phrases an answer states
(``stated_numbers``, ``phrase_in_text``): a range states what its two ends
state, and a word later in a clause leaves an amount as it was."""

from __future__ import annotations

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from unified_kg_rag.domain.languages import profiles
from unified_kg_rag.evaluation.text_matching import phrase_in_text, stated_numbers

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
