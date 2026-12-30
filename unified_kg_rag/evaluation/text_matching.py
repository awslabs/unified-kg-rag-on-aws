# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""How the LLM-free evaluators read an answer: one reader, used by every score.

:func:`read_tokens` (``domain/languages/reading.py``) turns a text into
tokens. Containment (:func:`phrase_in_text`) looks for the gold's tokens in a
row, exact match and token F1 compare the tokens (:func:`normalize_answer`),
and a number answer is read off the same tokens (:func:`stated_numbers`). What a language writes (articles, prefixes,
number words) comes from its ``LanguageProfile``; nothing here knows a word.

A form none of this reads is a miss, not a case to add a rule for: the reader
is measured on public question sets, and a rule must earn its place there
(docs/reference/evaluation-output.md, "What counts as a match").
"""

from __future__ import annotations

import re
import string
from collections.abc import Iterable, Mapping
from fractions import Fraction
from typing import NamedTuple

from unified_kg_rag.domain.languages import (
    LanguageCode,
    LanguageProfile,
    profile,
    profiles,
)
from unified_kg_rag.domain.languages.reading import (
    ARTICLES,
    ENGLISH,
    MULTIPLIERS,
    Token,
    either,
    goes_on,
    inside_label,
    normalize_answer,
    phrase_in_text,
    read_tokens,
)
from unified_kg_rag.shared.utils.common import match_fold
from unified_kg_rag.shared.utils.scripts import (
    has_unspaced_script,
    letter_class,
)

__all__ = [
    "normalize_answer",
    "normalize_answer_squad",
    "number_value",
    "phrase_in_text",
    "read_tokens",
    "stated_numbers",
    "states_number",
    "tokenized_by_script",
]

_SQUAD_ARTICLES = re.compile(r"\b(a|an|the)\b")
_SQUAD_PUNCTUATION = frozenset(string.punctuation)


def normalize_answer_squad(text: str) -> str:
    """The official SQuAD v1.1 ``normalize_answer`` (also MuSiQue's and
    HotpotQA's): lowercase, delete ASCII punctuation, drop ``a``/``an``/``the``
    and collapse whitespace. No Unicode folding."""
    text = "".join(ch for ch in text.lower() if ch not in _SQUAD_PUNCTUATION)
    return " ".join(_SQUAD_ARTICLES.sub(" ", text).split())


_PROCLITIC_SCRIPTS = re.compile(
    f"[{letter_class(*(p.script for p in profiles() if p.proclitics and p.script))}]"
)


def tokenized_by_script(text: str) -> bool:
    """Whether ``text`` holds a letter of a script written without spaces, or
    of one that writes prefixes onto its words (Hebrew, Arabic): the text
    whose token F1 the tokenizations of earlier versions read differently
    (``saved_results.check_answer_scoring``)."""
    return has_unspaced_script(text) or bool(_PROCLITIC_SCRIPTS.search(text))


# --- numbers ------------------------------------------------------------------

_KOREAN = profile(LanguageCode.KO)
_HANGUL = letter_class("hangul")
# The letters that multiply the number before them ("万", "억") and those that
# are digits beside one or before a counter ("三", Sino-Korean "삼").
_DIGIT_LETTERS = {
    letter: value
    for p in profiles()
    if p.numeral_multipliers
    for letter, value in (p.multiplier_numerals or p.counter_numerals).items()
}
_SINO_KOREAN = {*_KOREAN.multiplier_numerals, *_KOREAN.numeral_multipliers}
_COUNTERS = tuple(c for p in profiles() for c in p.counters)
# Korean's own numerals, read before a counter only ("세 곳", "열두 개사"):
# not an ordinal ("두 번째") nor "not even one" ("한 곳도").
_NATIVE_KOREAN = re.compile(
    rf"(?<![{_HANGUL}])({either(_KOREAN.number_tens)})?"
    rf"({either(_KOREAN.counter_numerals)})?(?<=[{_HANGUL}])"
    rf" ?(?:{either(_KOREAN.counters)})(?! ?(?:째|도))"
)
# Digits past any amount are an identifier.
_MAX_DIGITS = 28


class _NumberWords(NamedTuple):
    """A language's number words, each as its tokens joined by a space."""

    values: Mapping[str, int]
    scales: Mapping[str, int]
    joins: frozenset[str]

    @classmethod
    def of(cls, language: LanguageProfile) -> _NumberWords:
        ones = dict.fromkeys(language.compound_ones, 1)
        zeros = dict.fromkeys(language.zero_words, 0)
        values = {**language.number_words, **language.number_tens, **ones, **zeros}
        return cls(
            {normalize_answer(word): value for word, value in values.items()},
            {normalize_answer(w): v for w, v in language.number_scales.items()},
            frozenset(language.number_conjunctions),
        )


_NUMBER_WORDS = {
    p.code.value: _NumberWords.of(p)
    for p in profiles()
    if p.number_words and not p.numeral_multipliers
}
# The articles that are also a one ("una", "eine"): alone they count nothing.
_ANY_ARTICLE = frozenset(word for words in ARTICLES.values() for word in words)


def _compose(value: Fraction | None, part: Fraction, *, scale: bool) -> Fraction | None:
    """``value`` with the next part of a written number, ``None`` where the
    part starts another number. A scale multiplies what stands below it ("two
    hundred thousand", "3조5000억"); another part fills empty places only
    ("twenty" "one" is 21, "two" "three" two numbers)."""
    if value is None:
        return part
    if scale:
        below = value % part
        return value - below + (below or 1) * part
    if not value:
        return None
    return value + part if value % 10 ** len(str(int(part))) == 0 else None


def _figure(token: Token) -> Fraction | None:
    """The value of a number in digits, ``None`` for an identifier, a date
    ("12.05.2020") or another token."""
    digits = token.text.rstrip("%")
    if token.kind != "number" or len(digits) > _MAX_DIGITS or digits.count(".") > 1:
        return None
    return Fraction(digits)


def _digits_at(tokens: tuple[Token, ...], start: int) -> tuple[Fraction | None, int]:
    """The number written in digits from ``start`` ("4486", "3조5000억",
    "1억 8570만") and the token after it."""
    first = _figure(tokens[start])
    scale, end = _scale_at(tokens, start + 1)
    if first is None or inside_label(tokens, start):
        return None, end
    value = abs(first) * scale
    # What goes on below a multiplier: touching it, or with one of its own.
    while scale > 1 and end < len(tokens) and tokens[end].gap in ("", " "):
        lower, after = _scale_at(tokens, end + 1)
        part = (_figure(tokens[end]) or 0) * lower
        if not 0 < part < scale or (tokens[end].gap and lower == 1):
            break
        value, scale, end = value + part, lower, after
    if goes_on(tokens, end):
        return None, end
    return -value if first < 0 else value, end


def _scale_at(tokens: tuple[Token, ...], start: int) -> tuple[int, int]:
    """The multipliers that touch the token before ``start``, each larger than
    the last ("억", "百万"), as one (1 without any), and the token after
    them."""
    scale, last, end = 1, 1, start
    if tokens[start - 1].text.endswith("%"):  # "only 7%" in Korean: "7%만"
        return scale, end
    while end < len(tokens) and not tokens[end].gap:
        multiplier = MULTIPLIERS.get(tokens[end].text, 0)
        if multiplier <= last:
            break
        scale, last, end = scale * multiplier, multiplier, end + 1
    return scale, end


def _letters_at(tokens: tuple[Token, ...], start: int) -> tuple[Fraction | None, int]:
    """The number written in numeral letters from ``start`` ("三万二千") and
    the token after it: one only before what it counts, and a lone Hangul
    letter is another word ("이 건", "사회")."""
    value: Fraction | None = None
    end = start
    while end < len(tokens) and (end == start or not tokens[end].gap):
        letter = tokens[end].text
        scale = MULTIPLIERS.get(letter)
        part = scale or _DIGIT_LETTERS.get(letter)
        if part is None:
            break
        composed = _compose(value, Fraction(part), scale=scale is not None)
        if composed is None:
            break
        value, end = composed, end + 1
    counted = "".join(token.text for token in tokens[end : end + 3])
    lone = end == start + 1 and tokens[start].text in _SINO_KOREAN
    if lone or not counted.startswith(_COUNTERS):
        value = None
    return value, max(end, start + 1)


def _words_at(
    tokens: tuple[Token, ...], start: int, words: _NumberWords
) -> tuple[Fraction | None, int]:
    """The number written in words from ``start`` ("three hundred and
    twelve") and the token after it."""
    value: Fraction | None = None
    end = start
    while True:
        joined = value is not None and _text(tokens, end, 1) in words.joins
        first = end + joined
        for size in (2, 1):
            written = _text(tokens, first, size)
            if written in words.scales or written in words.values:
                break
        else:
            break
        scale = written in words.scales
        part = words.scales[written] if scale else words.values[written]
        if value is not None and tokens[first].gap.strip() not in ("", "-"):
            break
        composed = _compose(value, Fraction(part), scale=scale)
        if composed is None:
            break
        value, end = composed, first + size
    if value is None:
        return None, start + 1
    alone = end == start + 1 and tokens[start].text in _ANY_ARTICLE
    return (None if alone else value), end


def _text(tokens: tuple[Token, ...], start: int, size: int) -> str:
    return " ".join(token.text for token in tokens[start : start + size])


def _absence(phrases: Iterable[str]) -> re.Pattern[str]:
    """``LanguageProfile.absence_phrases`` as one pattern: "…" is up to three
    words, a leading "-" a clitic on the word before."""

    def pattern(phrase: str) -> str:
        parts = (
            re.escape(part.strip()).replace("'", "['\u2019]")
            for part in phrase.lstrip("-").split("\u2026")
        )
        opens = "" if phrase.startswith("-") else r"(?<!\w)"
        closes = "" if phrase.endswith("'") else r"(?!\w)"
        return opens + r"\s+(?:\w+\s+){0,3}?".join(parts) + closes

    return re.compile("|".join(map(pattern, phrases)))


_ABSENCES = {
    p.code.value: _absence(p.absence_phrases) for p in profiles() if p.absence_phrases
}
# "There is none" in Korean, Chinese and Japanese, whose words no space ends.
_CJK_ABSENCE = re.compile(
    rf"(?<![{_HANGUL}])없(?:습니다|어요|다|음)"
    r"|[没沒]有(?![问問关關])"
    r"|(?<![で題])[はがも](?:い|あり|おり|ござい)ません"
)


def _read_numbers(
    text: str, language: str | None
) -> tuple[set[Fraction], set[Fraction]]:
    """The numbers of :func:`stated_numbers`, and the digits it also reads
    without the scale word after them."""
    tokens = read_tokens(text)
    words = _NUMBER_WORDS.get(language or "", _NUMBER_WORDS[ENGLISH])
    folded = match_fold(text)
    numbers: set[Fraction] = set()
    unscaled: set[Fraction] = set()
    for tens, ones in _NATIVE_KOREAN.findall(folded):
        if tens or ones:
            count = _KOREAN.number_tens.get(tens, 0)
            numbers.add(Fraction(count + _KOREAN.counter_numerals.get(ones, 0)))
    absence = _ABSENCES.get(language or "", _ABSENCES[ENGLISH])
    if absence.search(folded) or _CJK_ABSENCE.search(folded):
        numbers.add(Fraction(0))
    position = 0
    while position < len(tokens):
        kind = tokens[position].kind
        if kind == "word":
            value, position = _words_at(tokens, position, words)
        elif kind == "letter":
            value, position = _letters_at(tokens, position)
        else:
            value, position = _digits_at(tokens, position)
            scale = words.scales.get(_text(tokens, position, 1))
            if value is not None and scale is not None:
                unscaled.add(value)
                value, position = value * scale, position + 1
        if value is not None:
            numbers.add(value)
    return numbers, unscaled


def stated_numbers(text: str, language: str | None = None) -> frozenset[float]:
    """Every number ``text`` writes, and 0 where it states there is none.

    Read: digits, alone or with a multiplier ("4,486", "3조5000억원"), and
    before a scale word both with it and without ("$3.8 million" is 3,800,000
    and 3.8, as a table leaves the scale to its heading); the number words of
    ``language``, or English ones for a language without any ("three hundred
    and twelve", "vingt-quatre"); Korean numerals before a counter ("세 곳")
    and Han ones ("三社"); a word or phrase for none ("no", "aucun", "does not
    have any", "없습니다"). A percentage is its number. Not read: a number
    inside a name ("COVID19"), one a suffix changes ("3rd", "1990s"), an
    article alone ("una mujer")."""
    numbers, unscaled = _read_numbers(text, language)
    return frozenset(map(float, numbers | unscaled))


def number_value(text: str, language: str | None = None) -> float | None:
    """The number a gold answer is ("4,486", "three", "3.8 million"), ``None``
    when it states none or several ("1990-1995")."""
    numbers, _ = _read_numbers(text, language)
    return float(numbers.pop()) if len(numbers) == 1 else None


def states_number(
    answer: str, gold: float, language: str | None = None, question: str | None = None
) -> bool:
    """Whether ``answer`` states the number ``gold``: writes it anywhere, or
    for a gold of 0 states there is none and writes no other number but those
    of ``question`` ("No supplier joined after 2015."). Which number is the
    count, and what a comparative bounds, is left to the LLM judges."""
    numbers = stated_numbers(answer, language)
    if gold:
        return gold in numbers
    asked = stated_numbers(question, language) if question else frozenset()
    return 0 in numbers and numbers - {0.0} <= asked
