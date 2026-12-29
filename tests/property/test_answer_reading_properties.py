# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""What the reader of answers promises of every text
(``evaluation/text_matching.py``): a number is the same however its digits are
grouped or typed, a gold is found in itself and in a sentence around it, no
text raises, and a long text is read in linear time."""

from __future__ import annotations

import unicodedata
from types import ModuleType

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from tests.fixtures.language_matrix import MATRIX
from unified_kg_rag.domain.languages import reading
from unified_kg_rag.evaluation import text_matching
from unified_kg_rag.evaluation.text_matching import (
    normalize_answer,
    number_value,
    phrase_in_text,
    read_tokens,
    stated_numbers,
)
from unified_kg_rag.shared.utils.common import match_fold

pytestmark = pytest.mark.property

_LANGUAGES = st.sampled_from([None, "en", "de", "fr", "ko", "ja", "ru", "ar"])
_WORDS = sorted({word for sample in MATRIX for word in sample.text.split()})
# Letters whose fold is longer than they are, marks, signs, digits of three
# scripts, numerals and number words: what the patterns read.
_PIECES = [
    *"ßŉǰΐIİıſKaAbS的年は가ก์हि्אבو٥5๕〇三十百万億兆조천이한두",
    *"0123456789 \n\t.,:;/-\u2013\u2014\u2212~％%°′'\u2019\"“”()[]（）、，。·$€+#_|",
    *(" one", " two", " and", " hundred", " million", " no", " not any"),
    *("곳", "社", "円", "[1]", "th", "s", " un", " vingt", " dix", " eine"),
    *("abc'", "___'"),
]
_TEXT = st.lists(st.sampled_from(_PIECES), max_size=16).map("".join)
_ANY_TEXT = st.one_of(_TEXT, st.text(max_size=20))


def _visible(text: str) -> bool:
    """Whether the fold leaves anything: it drops a soft hyphen alone."""
    return bool(match_fold(text).strip())


@settings(max_examples=1000, deadline=None)
@given(text=_ANY_TEXT, phrase=_ANY_TEXT, language=_LANGUAGES)
def test_no_text_raises(text: str, phrase: str, language: str | None) -> None:
    assert phrase_in_text(phrase, text, language) in (True, False)
    assert all(isinstance(n, float) for n in stated_numbers(text, language))
    # The tokens are one text's: none holds a space.
    assert len(normalize_answer(text, language).split()) == len(
        read_tokens(text, language)
    )


@settings(max_examples=1000, deadline=None)
@given(gold=_ANY_TEXT.filter(_visible), language=_LANGUAGES)
def test_a_gold_is_found_in_itself_and_in_a_sentence(
    gold: str, language: str | None
) -> None:
    assert phrase_in_text(gold, gold, language)
    if any(token.text.isalnum() for token in read_tokens(gold, language)):
        # A colon and spaces, which neither join nor cut a word.
        assert phrase_in_text(gold, f"xyz: {gold} : xyz", language) or (
            normalize_answer(f"xyz: {gold} : xyz", language)
            != f"xyz {normalize_answer(gold, language)} xyz"
        )


_GROUPINGS = {
    "none": lambda number: str(number),
    "comma": lambda number: f"{number:,}",
    "full-width comma": lambda number: f"{number:,}".replace(",", "，"),
    "Arabic comma": lambda number: f"{number:,}".replace(",", "\u066c"),
    "apostrophe": lambda number: f"{number:,}".replace(",", "\u2019"),
    "space": lambda number: f"{number:,}".replace(",", " "),
    "no-break space": lambda number: f"{number:,}".replace(",", "\u00a0"),
    "narrow space": lambda number: f"{number:,}".replace(",", "\u202f"),
}
_DIGITS = {
    "ASCII": 0x30,
    "full width": 0xFF10,
    "Arabic-Indic": 0x660,
    "Devanagari": 0x966,
    "Thai": 0xE50,
}


@settings(max_examples=300, deadline=None)
@given(
    number=st.integers(min_value=0, max_value=10**15),
    grouping=st.sampled_from(sorted(_GROUPINGS)),
    digits=st.sampled_from(sorted(_DIGITS)),
)
def test_a_number_is_the_same_however_its_digits_are_typed(
    number: int, grouping: str, digits: str
) -> None:
    zero = _DIGITS[digits]
    typed = "".join(
        chr(zero + int(ch)) if ch.isdecimal() else ch
        for ch in _GROUPINGS[grouping](number)
    )
    assert normalize_answer(typed) == str(number)
    assert number_value(typed) == number
    assert phrase_in_text(str(number), f"It is {typed} in all.")
    assert phrase_in_text(typed, f"It is {number} in all.")
    # The dots of German and Spanish, from two groups on.
    if number >= 10**6:
        assert normalize_answer(f"{number:,}".replace(",", ".")) == str(number)


@settings(max_examples=300, deadline=None)
@given(
    words=st.lists(st.sampled_from(_WORDS), min_size=1, max_size=4),
    form=st.sampled_from(["NFC", "NFD", "NFKC", "NFKD"]),
    space=st.sampled_from([" ", "\u00a0", "\u3000", "\n", "  "]),
)
def test_a_text_reads_the_same_however_it_is_typed(
    words: list[str], form: str, space: str
) -> None:
    plain = " ".join(words)
    typed = unicodedata.normalize(form, space.join(words)).upper()
    if typed.casefold() == unicodedata.normalize(form, plain.casefold()):
        assert normalize_answer(typed) == normalize_answer(plain)
    assert normalize_answer(space.join(words)) == normalize_answer(plain)
    assert phrase_in_text(plain, unicodedata.normalize(form, plain))


@pytest.mark.parametrize(
    "piece",
    ["a ", "1,", "111,", "[1,", "万", "9億1", "不-1", "x' ", "not a ", "2 ", "\u0301"],
)
def test_a_long_text_is_read_in_linear_time(
    piece: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Counted, not timed: the tokens and the calls that walk them grow as the
    # text does (four times the text, at most five times the work).
    def work(times: int) -> int:
        calls = 0

        def counted(module: ModuleType, name: str) -> None:
            inner = getattr(module, name)

            def call(*args: object, **kwargs: object) -> object:
                nonlocal calls
                calls += 1
                return inner(*args, **kwargs)

            monkeypatch.setattr(module, name, call)

        with monkeypatch.context():
            for name in ("_compose", "_figure", "_scale_at", "_text", "goes_on"):
                counted(text_matching, name)
            counted(reading, "goes_on")
            text = piece * times
            stated_numbers(text, "en")
            phrase_in_text("a one 3", text, "en")
        return calls + len(read_tokens(text))

    assert work(2000) <= 5 * work(500) + 50
