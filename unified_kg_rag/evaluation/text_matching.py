# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Deterministic text normalization shared by the LLM-free evaluators."""

from __future__ import annotations

import functools
import re
import string
import unicodedata
from bisect import bisect_right
from collections.abc import Callable, Iterable, Iterator
from decimal import Decimal
from itertools import accumulate, pairwise
from typing import NamedTuple

from unified_kg_rag.domain.languages import (
    LanguageCode,
    LanguageProfile,
    profile,
    profiles,
)
from unified_kg_rag.shared.utils.common import match_fold
from unified_kg_rag.shared.utils.scripts import (
    DENSE_SCRIPT_LETTERS,
    INVISIBLE_FORMAT_CHARS,
    SCRIPTS,
    SPACELESS_SCRIPT_LETTERS,
    Spacing,
    drop_dense_script_spaces,
    drop_optional_marks,
    has_unspaced_script,
    is_hangul,
    is_hangul_syllable,
    is_mark,
    is_unspaced_char,
    letter_class,
)

# A Hangul letter (the script table's blocks): a Korean word goes on.
_HANGUL = f"[{letter_class('hangul')}]"


def _words(words: frozenset[str] | set[str]) -> re.Pattern[str]:
    # Words of either case, since a text normalized as written
    # (``_written_form``) drops the articles a lowercased one does, each
    # ending its token: the "A" of "A$5" and of "A+" is no article.
    return re.compile(
        r"\b(" + "|".join(sorted(words, key=len, reverse=True)) + r")(?!\S)",
        re.IGNORECASE,
    )


# The articles of each language whose answers carry them
# (``LanguageProfile.articles``), dropped with the English ones from an
# answer in that language (as MLQA's evaluation script does for de and es).
_ARTICLES = _words(profile(LanguageCode.EN).articles)
_LANGUAGE_ARTICLES: dict[str, re.Pattern[str]] = {
    language.code.value: _words(language.articles)
    for language in profiles()
    if language.articles and language.code is not LanguageCode.EN
}
# An elided word before a vowel ("l'accord", "d'Avignon", "dell'accordo";
# ``LanguageProfile.elided_prefixes``): split from its word before
# punctuation is deleted, instead of gluing to it ("laccord", "davignon");
# an elided article is then dropped as the language's articles are.
_ELIDED_PREFIXES: dict[str, re.Pattern[str]] = {
    language.code.value: re.compile(
        r"(?<!\w)("
        + "|".join(sorted(language.elided_prefixes, key=len, reverse=True))
        + r")['\u2019](?=\w)",
        re.IGNORECASE,
    )
    for language in profiles()
    if language.elided_prefixes
}
_ASCII_PUNCTUATION = frozenset(string.punctuation)
# A comma followed by exactly three digits inside a number ("1,000,000").
_THOUSANDS_SEPARATOR = re.compile(r"(?<=\d),(?=\d{3}(?!\d))")
# The spaces SI and ISO 80000-1 group digits in threes with (thin, no-break,
# narrow no-break: "3\u202f500" in French, "3\u00a0500" in Russian), before
# exactly three digits inside a number. NFKC reads each as a plain space,
# which also separates two numbers, so they are deleted before it.
_GROUP_SPACE = re.compile(r"(?<=\d)[\u00a0\u2009\u202f](?=\d{3}(?!\d))")
# A number in India's grouping, the last three digits and then twos, whatever
# its digits ("5,00,000" is 500,000, "४,१५,०००" 415,000).
_INDIAN_GROUPED = re.compile(r"(?<!\d)(?<!\d[.,])\d{1,2}(?:,\d{2})+,\d{3}(?!,?\d)")
# Digits grouped in threes by a plain space, as French, Russian or Spanish
# text is often typed ("3 500"): read both ways, as the whole number and as
# each group, since a space also separates two numbers.
_SPACE_GROUPED = re.compile(r"(?<!\d)\d{1,3}(?: \d{3})+(?!\d)")
# The dash that ends a price without cents ("5,-", "5,\u2013 €").
_NO_CENTS = re.compile(r"(?<=\d),[-\u2013\u2014]++(?!\w)")
# The dollar signs around a LaTeX formula ("$5$ km"), which are no currency
# signs: no space inside them and no digit after them ("$5, or $6", "$5-$10"),
# as Pandoc tells them apart. After a digit or a Latin letter only LaTeX's marks
# open one ("10$^6$", not "5$/kg, 6$/kg" or "US$5 (US$ 6)").
_FORMULA = re.compile(
    r"(?:(?<![\dA-Za-z])|(?=\$[\\^_]))\$(?=\S)([^$\n]++)(?<=\S)\$(?!\d)"
)
# The signs Arabic text writes a number with, which NFKC leaves: the percent
# sign, and between two digits the decimal and the thousands separator and
# the comma, which writes either as "," does ("1،200", "96،4").
_ARABIC_SIGN = re.compile(r"\u066a|(?<=\d)[\u066b\u066c\u060c](?=\d)")
_ARABIC_SIGNS = {"\u066a": "%", "\u066b": ".", "\u066c": ",", "\u060c": ","}
# The marks typed for the middle dot: the bullet, the hyphenation point, two
# operators, the one-dot leader and a Korean letter ("5•18", "N\u22c5m",
# "3\u20241운동", "심의ㆍ의결"). NFKC leaves them, but for the leader: a full stop.
_MIDDLE_DOT = str.maketrans(
    dict.fromkeys("\u2022\u2027\u2219\u22c5\u2024\u318d", "\u00b7")
)
# The characters that write nothing: the invisible ones a name key drops and
# the two joiners, which only shape the letters beside them ("و" and a
# joiner before "ممثل" is "وممثل").
_WRITES_NOTHING = str.maketrans(dict.fromkeys(INVISIBLE_FORMAT_CHARS + "\u200c\u200d"))
_PLAIN_CHARACTERS = _MIDDLE_DOT | _WRITES_NOTHING


def _plain_text(text: str) -> str:
    """``text`` as the rules below read it where NFKC, applied next, would
    not write it so: what writes nothing (``_WRITES_NOTHING``) dropped, every
    middle dot (``_MIDDLE_DOT``) as "\u00b7", the Arabic signs of a number
    (``_ARABIC_SIGN``) as ASCII ones ("٩٦٫٤٪" as "٩٦.٤%"), and the spaces and
    commas that only group digits (``_GROUP_SPACE``, ``_INDIAN_GROUPED``), the
    dash that stands for cents (``_NO_CENTS``) and the dollar signs around a
    formula (``_FORMULA``) deleted."""
    text = _FORMULA.sub(r"\1", text).translate(_PLAIN_CHARACTERS)
    text = _NO_CENTS.sub("", _GROUP_SPACE.sub("", text))
    text = _ARABIC_SIGN.sub(lambda m: _ARABIC_SIGNS[m.group()], text)
    return _INDIAN_GROUPED.sub(lambda m: m.group().replace(",", ""), text)


# A full-width comma between two digits that groups no three ("1，200" does)
# sets two numbers off ("42，2024年"); NFKC would make it a decimal comma.
_LIST_COMMA = re.compile(r"(?<=\d)\uff0c(?!\d{3}(?!\d))(?=\d)")


def _nfkc(text: str) -> str:
    """``text`` (``_plain_text``) in NFKC, a comma that sets two numbers off
    (``_LIST_COMMA``) the ideographic one, a word break
    (``_separates_words``)."""
    text = _LIST_COMMA.sub("\u3001", _plain_text(text))
    return unicodedata.normalize("NFKC", text)


_DASHES = "\u002d\u2010\u2011\u2012\u2013\u2014\u2015\u2212"
# The tildes a range is written with ("3~5명", "10〜20分"; NFKC folds the
# full-width one): dashes that are never a sign.
_TILDES = "~\u301c\u223c"
# Every dash: a minus sign, a range's or a compound's, or punctuation
# (``_read_dash``).
_DASH = re.compile(f"[{_DASHES}{_TILDES}]")
# The dashes written as a minus sign: all but the em-dash and the horizontal
# bar, which set a number off ("3 vendors —2 in Seoul") and are punctuation.
_MINUS_SIGNS = _DASHES.replace("\u2014", "").replace("\u2015", "")
# A dash before a digit: a minus sign where ``_is_minus_sign`` reads one.
_DASH_BEFORE_DIGIT = re.compile(rf"[{_MINUS_SIGNS}](?=\d)")
# Punctuation that carries meaning and is kept: a minus sign, the one "-"
# before a digit ``_read_dash`` leaves ("-5" is not "5"), a decimal point or
# comma between digits ("1.5" is not "15"), a percent sign after a number
# ("3.5%" is not "3.5") and "+"/"#" where they end a word ("C++", "C#";
# ``_in_word``).
_KEPT_PUNCTUATION = re.compile(r"-(?=\d)|(?<=\d)[.,](?=\d)|(?<=\d)%|[+#]+")
# The number after a dash, with its sign (``_closes_range``).
_RANGE_END = re.compile(rf"[{_MINUS_SIGNS}]?\d+(?:[.,]\d+)*")
# What a number may write after its digits before a dash (``_ends_number``):
# a percent or degree sign, a space before it or not, and the marks that
# touch it: minutes and seconds (primes or quotation marks), an ordinal's
# dot ("27.–29. Oktober") and the question mark of an uncertain year.
_NUMBER_SIGNS = frozenset("%\u2030\u2031\u00b0")
_NUMBER_MARKS = frozenset("\u2032'\"\u2019\u201d.?")
# "3.5 %" is written "3.5%".
_SPACED_PERCENT = re.compile(r"(?<=\d)\s+%")
_NUMBER = re.compile(r"-?\d+(?:[.,]\d+)*%?")


def _is_currency_sign(ch: str) -> bool:
    """Whether ``ch`` is a currency sign ("$", "£", "€", "₩"; category Sc)."""
    return unicodedata.category(ch) == "Sc"


_CURRENCY_SIGNS = "".join(filter(_is_currency_sign, map(chr, range(0x10000))))
# The sign of a sum of money: after its number, which may end in a multiplier
# ("5€", "5 €", "5万€"), or before it ("€5", "€ 5", "€+5"). One between two
# numbers is of the one it touches, else of the one after it ("in 2007 $ 440").
_SUM_END = rf"(?<=[\d{''.join(c for p in profiles() for c in p.numeral_multipliers)}])"
_SIGN_AFTER = re.compile(
    rf"{_SUM_END}(?:([{_CURRENCY_SIGNS}])| ([{_CURRENCY_SIGNS}])(?! ?\d))"
)
_SIGN_BEFORE = re.compile(rf"([{_CURRENCY_SIGNS}]) ?\+?(?=-?\d)")
# One written on its number, as normalization for containment leaves it.
_SIGN_ON_NUMBER = re.compile(
    rf"{_SUM_END}[{_CURRENCY_SIGNS}]|[{_CURRENCY_SIGNS}](?=-?\d)"
)


def _is_punctuation(ch: str) -> bool:
    # ASCII string.punctuation (which includes symbols such as "$" and "%")
    # plus Unicode punctuation (category P*), which covers CJK and fullwidth
    # marks such as 「」 and 。.
    return ch in _ASCII_PUNCTUATION or unicodedata.category(ch).startswith("P")


# The marks written inside a word, which containment deletes as exact match
# does: apostrophes ("don't") and the prime ("53°23\u2032N", as "53°23'N"), the
# dot ("U.S.", "example.com"), the slash ("TCP/IP"), "&", "@", "#", "_", "^"
# ("AT&T", "max_tokens", "m^2"), the marks of Markdown emphasis and escapes,
# and the Hebrew geresh and gershayim ("צה״ל").
_WORD_MARKS = frozenset("'\u2019\u2032`./&@#_^*\\\u05f3\u05f4")
# The marks written inside one value, between two digits: a time or a ratio
# ("12:45"), a date or a product ("9·11", "8.06·10").
_VALUE_MARKS = frozenset(":\u00b7")
# The dot of Japanese text between two digits: a list's ("6・7・8階"), or one
# value's where it is typed for the middle dot ("5・18"; ``_one_value``).
_DIGIT_DOT = re.compile(r"(?<=\d)\u30fb(?=\d)")


def _separates_words(text: str, index: int) -> bool:
    """Whether the punctuation mark at ``text[index]`` ends the word it
    touches, as a space does: every mark but one written inside a word
    (``_WORD_MARKS``; two dots or more are an ellipsis) or inside a value
    (``_VALUE_MARKS``). Chinese and Japanese write no space after a mark
    ("CEO是Tim Cook，2011年上任", "iOS、Android"), and they and Korean none
    before a bracket ("스티브 윈우드(Steve Winwood)가"), so deleting one glues
    two words or numbers."""
    mark = text[index]
    before = text[index - 1] if index else ""
    after = text[index + 1 : index + 2]
    if mark == ".":
        return "." in (before, after)
    if mark in _VALUE_MARKS:
        return not (before.isdigit() and after.isdigit())
    return mark not in _WORD_MARKS


def _base_char(text: str, index: int) -> str:
    """The character ``text[index]`` is, or for a combining mark
    (``is_mark``) the one it is written on, "" outside the text; a mark
    belongs to the character before it, as Unicode's word boundaries read it
    (UAX #29, rule WB4). What touches a dash or a number is read by it, so a
    word is one whatever it ends in: "राज्य" and "धारा" end in a letter, as
    "state" does, and "❄️" in none."""
    if not 0 <= index < len(text):
        return ""
    while index and is_mark(text[index]):
        index -= 1
    return text[index]


def _in_word(text: str, index: int) -> bool:
    """Whether ``text[index]`` is of a word or a number: a letter, a digit or
    "_", or a mark on one (``_base_char``)."""
    ch = _base_char(text, index)
    return ch.isalnum() or ch == "_"


def _is_lone_letter(text: str, index: int, step: int) -> bool:
    """Whether ``text[index]`` is a letter forming a one-character word.

    ``step`` is the direction away from the dash (-1 left, +1 right); the
    word is one character long when the next character in that direction is
    of no word (or the text ends), or, after a letter of a script written
    with spaces, of a script whose text touches it: a Korean particle
    ("Type-A입니다"), Chinese, Japanese or Thai ("美国的B-29轰炸机").
    """
    if not 0 <= index < len(text) or not text[index].isalpha():
        return False
    touched = _spaced_letter(text[index]) and _unspaced_letter(
        _base_char(text, index + step)
    )
    return touched or not _in_word(text, index + step)


# The scripts whose text writes no space between words: the spaceless
# alphabets (Thai, Lao, Myanmar, Khmer, Tai) and the dense scripts of
# Chinese and Japanese (Han, Kana). A number there is a word of its own,
# glued to the word before it with its sign ("增长率为-3.2%", "気温は-5°C",
# "อุณหภูมิ-5°C"). Not Hangul, dense as it is: Korean writes a space
# between words (its orthography's general rule 2), and before a minus
# sign ("기온은 -5°C"), so a dash glued to a Hangul letter is a hyphen of
# one word ("코로나-19", "아리랑-3호"), as one after a Latin letter is.
_NO_SPACE_SCRIPTS = tuple(
    script.name
    for script in SCRIPTS
    if script.spacing is not Spacing.SPACED and script.name != "hangul"
)
_NO_SPACE_LETTER = re.compile(f"[{letter_class(*_NO_SPACE_SCRIPTS)}]")

# The scripts whose letters go on a number or a word of one of them: a unit, an
# ordinal, a label ("5km", "3rd", "2А", "5א"). A letter of any other script
# written with spaces starts a word there: the ending, the unit or the era that
# its languages write onto a number or a foreign name ("1964లో", "২৫টি",
# "2011م", "UKలోని").
_LABEL_SCRIPTS = ("latin", "greek", "cyrillic", "hebrew")
_WORD_STARTS = letter_class(
    *(
        script.name
        for script in SCRIPTS
        if script.spacing is Spacing.SPACED and script.name not in _LABEL_SCRIPTS
    )
)
_WORD_START = re.compile(f"[{_WORD_STARTS}]")
_SCRIPT_CHANGE = re.compile(
    rf"(?<=[\d%°{letter_class(*_LABEL_SCRIPTS)}])"
    rf"(?=[{_WORD_STARTS}])(?![{_CURRENCY_SIGNS}])"
)
# The Hindi and Marathi ordinal, वां in its genders and cases, which makes
# another value of its number, spaced from it or not ("12वां", "12 वीं").
_HINDI_ORDINAL = (
    r"\u0935(?:[\u093e\u093f\u0940\u0947][\u0901\u0902]?|\u094d\u092f\u093e)"
    # A whole word: a danda, another script or the end comes after it.
    rf"(?=[\u0964\u0965]|[^{letter_class('devanagari')}]|\Z)"
)
_SPACED_ORDINAL = re.compile(rf"(?<=\d) (?={_HINDI_ORDINAL})")


def _is_minus_sign(text: str, index: int) -> bool:
    """Whether the dash at ``text[index]`` is the minus sign of the number
    after it: one of ``_MINUS_SIGNS`` before a digit, after no word
    character ("-5", "(−5)", "= -5") or after a letter of a script that
    writes no space between words (``_no_space_letter``), which writes a
    number glued to the word before it, sign and all ("增长率为-3.2%",
    "気温は-5°C", "อุณหภูมิ-5°C"), unless that letter closes a number the
    dash ranges from (``_closes_range``: "2020年-2021年"). After a number
    (``_ends_number``: "3-5", "5%-10%") or another letter it joins two
    words or numbers: a range, a compound ("COVID-19", and in Korean, which
    writes a space before a sign, "코로나-19") or a proclitic and its word
    (Hebrew "ב-1990"). The one sign rule: an answer's normalization
    (``normalize_answer``) and the numbers it states (``stated_numbers``)
    read it alike."""
    if text[index] not in _MINUS_SIGNS or not text[index + 1 : index + 2].isdecimal():
        return False
    if _no_space_letter(_base_char(text, index - 1)):
        return not _closes_range(text, index)
    return not (_in_word(text, index - 1) or _ends_number(text, index))


def _ends_number(text: str, index: int) -> bool:
    """Whether the number before ``text[index]`` ends there with the signs
    and marks written on it (``_NUMBER_SIGNS``, ``_NUMBER_MARKS``, a currency
    sign: "5%", "5 %", "105°45'", "10€"): a dash glued to them is a range's,
    as one glued to its last digit is."""
    end = index
    while end and text[end - 1] in _NUMBER_MARKS:
        end -= 1
    if end and (text[end - 1] in _NUMBER_SIGNS or _is_currency_sign(text[end - 1])):
        end -= 1
        if end and _line_space(text[end - 1]):
            end -= 1
    return end > 0 and text[end - 1].isdecimal()


def _is_script_letter(ch: str) -> bool:
    """Whether ``ch``, of a script's block, is one of its letters or marks,
    not a digit (Unicode's category N: "๕", and the zero of the Han numerals,
    "〇", whose others are letters, "三") nor a currency sign ("฿")."""
    return not (unicodedata.category(ch).startswith("N") or _is_currency_sign(ch))


def _no_space_letter(ch: str) -> bool:
    """Whether ``ch`` is a letter or mark (``_is_script_letter``) of a script
    that writes no space between words (``_NO_SPACE_SCRIPTS``): a number glued
    to it is a word of its own, so a dash between them is its sign
    (``_is_minus_sign``) and the phrase rule cuts the number off
    (``_glued_number_at``)."""
    return bool(ch) and _NO_SPACE_LETTER.match(ch) is not None and _is_script_letter(ch)


def _unspaced_letter(ch: str) -> bool:
    """Whether ``ch`` is a letter or mark (``_is_script_letter``) of a script
    of the dense or the spaceless kind (``is_unspaced_char``: Han, Hangul,
    Kana, Thai, Lao, Myanmar, Khmer, Tai). Such a letter may touch a number,
    which stays one: a word of
    the scripts that write no space between words is glued to it
    (``_no_space_letter``: "共42人", "มีพนักงาน42คน"), a Korean counter or
    particle too ("3곳", "42명이다"). The number reader's test of a
    neighbour (``_word_letter_before``), with a word of Hebrew or Arabic
    proclitics before a number (``_proclitics_end``); a number's unit in a
    range (``_closes_range``) and a sum of money glued to the word before it
    (``_glued_number_at``) are read in these letters too."""
    return bool(ch) and is_unspaced_char(ch) and _is_script_letter(ch)


def _closes_range(text: str, dash: int) -> bool:
    """Whether the dash at ``text[dash]`` joins two numbers of a range by
    their units: a number and its unit before it, and a number after it that
    writes the same unit or a larger one of its measure, each past its
    magnitude numerals and a space (``_past_magnitude``): the same letters
    ("2020年-2021年", "3억-5억 원", "3억 원-5억 원", "5 m-10 m",
    "10°C-15°C") or a unit as large ("2020年1月1日-2022年12月31日",
    "6个月-1年", "500米-2公里"; ``_unit_grows``). Then the dash joins two
    numbers, as one after a digit does ("3-5"). Letters that no number
    comes before, or another unit after the next number, are a word: a sign
    follows one of a script that writes no space between words
    ("增长率为-3.2%", "2023年净利润为-3亿元", "3月-5分"), and any other goes
    on ("In 1944 V-2 rockets"). Each dash scans the letters before it to the
    number or mark before them, once."""
    number = _RANGE_END.match(text, dash + 1)
    if number is None:
        return False
    start = dash
    while start and _in_unit(text[start - 1]):
        start -= 1
    if not (start and text[start - 1].isdecimal()):
        return False
    after = number.end()
    unit = text[_past_magnitude(text, start, dash) : dash]
    closing = _past_magnitude(text, after)
    end = closing + len(unit)
    if text[closing:end].casefold() == unit.casefold():
        # The same letters, not the start of a longer word ("5 m-10 miles").
        return not (_spaced_letter(unit[-1:]) and _spaced_letter(text[end : end + 1]))
    return _unit_grows(text, start, dash, after)


def _in_unit(ch: str) -> bool:
    """Whether ``ch`` may be of the unit written after a number: a letter,
    a mark on one ("किमी"), a degree sign, the slash or the dot of a
    compound unit ("km/h", "N\u00b7m") or a space."""
    return (
        ch.isalpha()
        or _unspaced_letter(ch)
        or is_mark(ch)
        or ch in f"\u00b0/{_UNIT_DOTS}"
        or _line_space(ch)
    )


def _spaced_letter(ch: str) -> bool:
    """Whether ``ch`` is a letter of a script written with spaces."""
    return ch.isalpha() and not _unspaced_letter(ch)


def _unit_grows(text: str, start: int, end: int, after: int) -> bool:
    """Whether ``text[start:end]`` is the unit of a measure and
    ``text[after:]`` starts with one of the same measure, as large or larger
    (``_MEASURES``): a range that changes its unit changes it to a larger
    one, while a smaller one after a date is a value beside it ("3月-5分",
    "2023年-5天"). The unit before the last number tells the measure of one
    that two of them write ("28度10分-32度13分", an angle; "8时30分-5度", a
    value beside a time). A date's unit may be qualified before another
    date's ("1548年頃-1636年", "9月下旬-10月上旬")."""
    unit = _MEASURE_UNIT.match(text, start, end)
    closing = _MEASURE_UNIT.match(text, after)
    if unit is None or closing is None:
        return False
    opened, closed = unit.group(1), closing.group(1)
    if unit.end() < end and not {opened, closed} <= _DATE_UNITS:
        return False
    before = _unit_before_number(text, start)
    for measures in _MEASURES:
        places = next(
            (p for p in measures if opened in p and (not before or before in p)), {}
        )
        if closed in places and places[opened] <= places[closed]:
            return True
    return False


def _unit_before_number(text: str, end: int) -> str | None:
    """The unit written before the number whose digits end at ``text[end]``,
    a space between them or not ("度" of "28度10"), ``None`` for none."""
    while end and text[end - 1].isdecimal():
        end -= 1
    if end and _line_space(text[end - 1]):
        end -= 1
    unit = _UNIT_END.search(text, max(0, end - _LONGEST_UNIT), end)
    return unit.group(1) if unit else None


def _line_space(ch: str) -> bool:
    """Whether ``ch`` is whitespace within a line."""
    return ch.isspace() and ch != "\n"


def _past_magnitude(text: str, start: int, end: int | None = None) -> int:
    """Where ``text[start:end]`` ends its run of the magnitude numerals a
    number writes after its digits and of spaces ("억 " of "3억 원",
    "천만" of "5천만원"; ``_CJK_CHARS``): its unit starts there."""
    end = len(text) if end is None else end
    while start < end and (text[start] in _CJK_CHARS or _line_space(text[start])):
        start += 1
    return start


def _read_dash(match: re.Match[str]) -> str:
    """A dash or a tilde as normalization reads it: a minus sign
    (``_is_minus_sign``) as ASCII "-"; else a space, whatever it touches
    ("1990-1995", "5%-10%" and "$5-$10" are two numbers, "5-year" equals
    "5 year", "코로나-19" "코로나 19", "3~5명" "3-5명"); nothing next to a
    lone letter that is no unit of a range (``_closes_range``): "Type-A"
    and "A-1" stay one token, since split, the lone "a" would be dropped as
    an article and "Type-A" would match "Type-B"."""
    text, index = match.string, match.start()
    if _is_minus_sign(text, index):
        return "-"
    lone = _is_lone_letter(text, index - 1, -1) or _is_lone_letter(text, index + 1, 1)
    return "" if lone and not _closes_range(text, index) else " "


def _fold_minus_signs(text: str) -> str:
    """``text`` with each minus sign (``_is_minus_sign``) as ASCII "-",
    as ``normalize_answer`` folds it ("−5" is -5); every other dash as
    written."""
    return _DASH_BEFORE_DIGIT.sub(
        lambda m: "-" if _is_minus_sign(m.string, m.start()) else m.group(), text
    )


def normalize_answer(text: str, language: str | None = None) -> str:
    """SQuAD-style answer normalization, preceded by the fold names and
    queries are compared by (``match_fold``).

    The fold drops the invisible format characters (a zero-width space or a
    soft hyphen inside a word: "Micro\u00adsoft" is "Microsoft"); NFKC folds
    compatibility forms (fullwidth digits/letters, ligatures, the "…"
    ellipsis) to their canonical characters; the decimal digits of every
    script read as ASCII ("১৮১৫" is "1815", as the number rule reads them);
    the marks a script writes at will are dropped (Arabic short vowels,
    Hebrew points: "مُحَمَّد" is "محمد"); then: casefold ("Straße" is
    "strasse", as "STRASSE" is), delete
    punctuation, drop the English articles ``a``/``an``/``the``, and collapse
    whitespace. Unlike the official SQuAD v1.1 script, Unicode punctuation is
    deleted too, and punctuation that changes meaning is kept: a minus sign
    ("-5" stays distinct from "5"; ``_is_minus_sign``: also one glued to a
    word of a script that writes no space between words, "增长率为-3.2%"), a decimal
    point or comma between digits ("1.5" from "15"), a percent sign after a
    number ("3.5%" from "3.5") and a trailing "+"/"#" ("C++", "C#"). Any
    other dash, and a tilde, becomes a space (``_read_dash``), so
    "1990-1995", "2020年-2021年" and "3~5명" are two numbers and "5-year"
    equals "5 year"; next to a lone letter of either case it is deleted
    instead, so "Type-A", "type-a" and "TypeA" are one token that does not
    match "Type-B". A space is never deleted: a lone letter after one ("a
    vendor", "Vitamin A", "Yes I agree") is read as an article or a word,
    so "Type A" loses its "A" like any article. Thousands separators are
    deleted, so "1,000" equals "1000", and "5,00,000", India's grouping,
    "500,000". Scores are therefore not comparable with leaderboard numbers
    computed by the official script.

    A text consisting only of articles ("A", "The") keeps them rather than
    normalizing to an empty string.

    ``language`` (the answer's ``LanguageCode`` value) also drops that
    language's articles for German, Spanish, French, Italian and Portuguese
    ("der Rhein" equals "Rhein", "l'accord" "accord"), after splitting a
    French or Italian elided word from the next ("d'Avignon" is "d
    avignon"); other languages, and ``None``, drop the English ones only.
    """
    return _normalized(text, language)


def _normalized(
    text: str,
    language: str | None,
    *,
    as_written: bool = False,
    marks_break: bool = False,
    after_number: bool = False,
) -> str:
    """``normalize_answer``, or ``as_written`` with the text's case kept and
    a currency sign kept on its number ("$5m", "5€"; ``_written_form``).
    With ``marks_break`` (the containment rule, ``phrase_in_text``) a mark
    between two words is a word break, not deleted (``_separates_words``),
    and a compound unit after a number stays one word, its slash kept
    ("10 m/s" is not "10 ms"; ``_compound_unit_marks``), one that starts the
    text too with ``after_number``: as if a number came before it."""
    text = match_fold(_plain_text(text), keep_case=as_written)
    if (elided := _ELIDED_PREFIXES.get(language or "")) is not None:
        text = elided.sub(r"\1 ", text)
    text = _THOUSANDS_SEPARATOR.sub("", text)
    text = _DASH.sub(_read_dash, text)
    text = _SPACED_PERCENT.sub("%", text)
    if as_written:
        # A currency sign after its number ends the word ("5€/kg", "5$US").
        text = _SIGN_BEFORE.sub(r"\1", _SIGN_AFTER.sub(r"\1\2\n", text))
    kept = {
        i
        for m in _KEPT_PUNCTUATION.finditer(text)
        if text[m.start()] not in "+#" or _in_word(text, m.start() - 1)
        for i in range(*m.span())
    }
    in_unit = dict(_compound_unit_marks(text, after_number)) if marks_break else {}
    if as_written:
        kept.update(sign.start() for sign in _SIGN_ON_NUMBER.finditer(text))
    text = "".join(
        (
            in_unit[i]
            if i in in_unit
            else (
                ch
                if i in kept or not _is_punctuation(ch)
                else "\n" if marks_break and _separates_words(text, i) else ""
            )
        )
        for i, ch in enumerate(text)
    )
    if marks_break:
        text = _SPACES.sub(_one_space, _SCRIPT_CHANGE.sub(" ", text))
        text = _SPACED_ORDINAL.sub("", text)
    without_articles = _ARTICLES.sub(" ", text)
    articles = _LANGUAGE_ARTICLES.get(language or "")
    if articles is not None:
        without_articles = articles.sub(" ", without_articles)
    return " ".join(without_articles.split()) or " ".join(text.split())


_SQUAD_ARTICLES = re.compile(r"\b(a|an|the)\b")
_SQUAD_PUNCTUATION = frozenset(string.punctuation)


def normalize_answer_squad(text: str) -> str:
    """The official SQuAD v1.1 ``normalize_answer`` (also MuSiQue's and
    HotpotQA's): lowercase, delete ASCII punctuation, drop ``a``/``an``/``the``
    and collapse whitespace. No Unicode folding."""
    text = "".join(ch for ch in text.lower() if ch not in _SQUAD_PUNCTUATION)
    return " ".join(_SQUAD_ARTICLES.sub(" ", text).split())


# An English possessive ending a word ("Depot's", "Depot’s"). Deleting
# punctuation would leave "depots", a different token from "depot".
_POSSESSIVE = re.compile(r"(?<=\w)['\u2019]s\b", re.IGNORECASE)


def strip_possessives(text: str) -> str:
    """``text`` with the possessive "'s" / "’s" ending each word removed
    (after NFKC, which folds the fullwidth apostrophe), so "Depot's" reads
    "Depot"; a plural ("Depots") is kept."""
    return _POSSESSIVE.sub("", _nfkc(text))


# The endings Turkish sets off with an apostrophe from a name, an
# abbreviation or a number (Turkish Language Association, Yazım Kuralları,
# "Kesme İşareti"): the cases, the possessives, the copula, "-ki" and "-lık"
# ("Ankara'da", "TBMM'nin", "Atatürk'tür", "1992'deki", "%63'lük"). "A" is "a"
# or "e", "I" one of "ıiuü", "D" "d" or "t" and "C" "c" or "ç", by the sounds
# before it.
_TURKISH_ENDINGS = (
    *("[yns]?I", "[yn]?A", "n?DAn?", "n?In", "y?lA", "n?CA", "I?[mn]Iz"),
    *("DIr", "y?DI", "y?sA", "y?mIş", "y?Im", "y?Iz", "sIn(?:Iz)?", "ki", "lIk"),
)
# Those that make another value of a number, as "1990s" and "8th" are in
# English: the plural, "-lı" and the ordinal ("1990'lar", "1960'lı", "8'inci").
_TURKISH_VALUES = "lAr|lI|I?ncI"
# A run of up to four endings to the end of the word, after a number
# ("1817'de", "%25'tir", "5 m'den") or a word of two letters or more (not
# "L'un"), with what makes another value before them ("1980'lerin"). No two
# vowels meet in one, nor at the apostrophe but after the silent "e" of a
# foreign name ("Cole'un"): any that do are one word's ("Sana'a", "Fir'aun").
_TURKISH_ENDING = re.compile(
    (
        r"(?:(?<=[\w%°]{2})|(?<=[\d%°])|(?<=\d\s\w))['\u2019]"
        rf"(?!(?<=[aıioöuüâîû].)[aeıiuü])((?:{_TURKISH_VALUES})?)"
        rf"(?:(?!(?<=[aeıiuü])[aeıiuü])(?:{'|'.join(_TURKISH_ENDINGS)})){{1,4}}"
        r"(?![\w'\u2019])"
    ).translate(str.maketrans({"A": "[ae]", "I": "[ıiuü]", "D": "[dt]", "C": "[cç]"}))
)


def _strip_turkish_endings(text: str) -> str:
    """``text`` with the endings that an apostrophe sets off in Turkish
    dropped (``_TURKISH_ENDING``): "1817'de" reads "1817", "Cole'dur" "Cole",
    and "1980'lerin" as normalization reads "1980'ler"."""
    return _TURKISH_ENDING.sub(r"\1", text)


def tokenize(text: str, language: str | None = None) -> list[str]:
    """Whitespace tokens of the normalized text (``normalize_answer``)."""
    return normalize_answer(text, language).split()


def _written_form(
    text: str, language: str | None, *, after_number: bool = False
) -> str:
    """``text`` normalized for containment (``phrase_in_text``): a mark
    between two words is a word break (``_separates_words``), and each token
    is as written, its case kept and a currency sign kept on its number ("$5M"
    for "5m", "5€" for "5 €"). A unit symbol after a number is read from them
    (``_token_matches``): SI symbols are case-sensitive ("5m" is metres,
    "5M" five million). With ``after_number`` a compound unit that starts
    ``text`` is read as after a number."""
    return _normalized(
        text,
        language,
        as_written=True,
        marks_break=True,
        after_number=after_number,
    )


def _folded_form(written: str, signs: str = _CURRENCY_SIGNS) -> str:
    """``written`` (``_written_form``) as phrases are compared: the case
    folded and the currency ``signs`` on its numbers deleted. Its tokens are
    the written ones, one for one."""
    return match_fold(
        _SIGN_ON_NUMBER.sub(lambda m: "" if m.group() in signs else m.group(), written)
    )


def is_spaceless_script(text: str) -> bool:
    """True if the text has letters of a script that needs no spaces
    between words (``has_unspaced_script``: Han, Hangul, Kana, and Thai,
    Lao, Myanmar, Khmer and Tai) and no internal whitespace.

    Such a phrase is not whitespace-tokenizable (Chinese, Japanese, Thai),
    or is a single Korean word that takes attached particles, so contiguous
    word-token matching would miss it; it is matched as a substring instead.
    """
    if any(ch.isspace() for ch in text.strip()):
        return False
    return has_unspaced_script(text)


def tokenized_by_script(text: str) -> bool:
    """Whether script-aware token F1 (``script_tokens``) may read ``text``
    otherwise than whitespace tokens do: it holds a letter of a script
    written without spaces (``has_unspaced_script``) or of one whose words
    take proclitics (``_PROCLITICS``: Hebrew, Arabic, Amharic)."""
    return has_unspaced_script(text) or bool(_PROCLITIC_SCRIPT.search(text))


def _continues_word(a: str, b: str) -> bool:
    """True if adjacent characters ``a`` and ``b`` belong to one number or
    one word. The digits of one system write a number together: decimal ones
    ("2년" inside "12년") or Han numerals ("二年" inside "十二年"). Those of
    both do only where a multiplier joins them ("3万5000"): "大陸2001年" and
    "第1四半期" hold two words each. Letters of a script written with spaces
    and digits write a word; a Han numeral after a Latin letter starts one of
    its own, as any other letter of a script written without spaces does
    ("AWS三年", "Apple、三星")."""

    def numeral(ch: str) -> bool:
        # A "." or "," survives normalization only between digits ("1.5"), a
        # "-" only before a number ("-2년" is not "2년"), and a currency sign
        # on one where the phrase writes another ("5" of "$5" is not "¥5").
        return ch.isnumeric() or ch in ".,-" or _is_currency_sign(ch)

    def han(ch: str) -> bool:
        return ch.isnumeric() and not ch.isdecimal()

    def wordlike(ch: str) -> bool:
        # The one slash normalization leaves is a compound unit's ("5m/s").
        return (
            ch == "/"
            or _spaced_letter(ch)
            or (numeral(ch) and not (is_unspaced_char(ch) or _is_currency_sign(ch)))
        )

    if numeral(a) and numeral(b):
        return han(a) == han(b) or a in _MULTIPLIERS or b in _MULTIPLIERS
    return wordlike(a) and wordlike(b)


_SPACES = re.compile(r"\s+")


def _one_space(match: re.Match[str]) -> str:
    """A run of spaces, and of the marks that end a word (each a line break
    here: ``_normalized``), as one space. A mark that keeps a Han numeral from
    the number after or before it stays: the spaces beside a Han letter are
    dropped where a phrase is compared ("3 万" is "3万"), so "84万，1957年"
    would read on as one number (``_continues_word``)."""
    text, start, end = match.string, match.start(), match.end()
    if "\n" in match.group() and 0 < start and end < len(text):
        before, after = text[start - 1], text[end]
        if _continues_word(before, after) and (
            is_unspaced_char(before) or is_unspaced_char(after)
        ):
            return " \u3001 "
    return " "


def _substring_at_boundary(
    needle: str, haystack: str, *, hangul_bounds: bool = False
) -> bool:
    """True if ``needle`` occurs in ``haystack`` where no word or number
    continues it on either side (``_continues_word``), nor, with
    ``hangul_bounds``, a Hangul letter.

    ``hangul_bounds`` is for a Latin word or a number inside Chinese,
    Japanese or Thai text, which put no space around it ("AWSは",
    "合同于2024年签订"): a Han, Kana or Thai neighbour is a word boundary
    there. A Latin letter or a digit is not ("AI" is not in "airport", "2"
    not in "12年"), nor a Han multiplier after one ("3" is not in "3億").
    Korean is left to the token rules of :func:`phrase_in_text`: a Hangul
    neighbour is a particle, a unit or a magnitude numeral they already
    judge ("3억").
    """

    def bounds(ch: str) -> bool:
        return hangul_bounds and is_hangul(ch)

    last = _base_char(needle, len(needle) - 1)
    start = haystack.find(needle)
    while start != -1:
        end = start + len(needle)
        before, after = _base_char(haystack, start - 1), _base_char(haystack, end)
        if not (
            (before and (bounds(before) or _continues_word(before, needle[0])))
            or (after and (bounds(after) or _continues_word(last, after)))
        ):
            return True
        start = haystack.find(needle, start + 1)
    return False


# Hangul after a word is read as attached to it, whatever it says, up to this
# many syllables ("서울은", "서울시의", "서울입니다"); longer, it is attached
# where it is a run of particles ("회장으로부터"; ``_is_particle``).
_MAX_KOREAN_SUFFIX = 3
# Korean magnitude numerals: after a number they scale its value ("3억" is
# 300 million), so a bare gold number never matches a token they extend.
_KOREAN_MAGNITUDES = frozenset(profile(LanguageCode.KO).numeral_multipliers)
# Korean counters and units that keep a number's value ("2024년", "3명",
# "5,000원"), longest first; a particle may follow them ("2024년에").
_KOREAN_UNITS = (
    "개월",
    "개사",
    "군데",
    "가지",
    "곳",
    "년",
    "월",
    "일",
    "주",
    "시",
    "분",
    "초",
    "명",
    "개",
    "회",
    "건",
    "번",
    "배",
    "원",
)


# Korean particles (josa) and the copula's common endings, the closed word
# class the standard grammar lists (National Institute of Korean Language,
# Standard Korean Language Dictionary, part of speech 조사; the copula
# 이다): case particles, auxiliary particles, the conjunctive ones, and the
# copula's declarative, polite, connective and adnominal endings. Token F1
# drops only a run of these after a reference word (``_KOREAN_JOSA_RUN``),
# so "서울은" counts as "서울" but "서울대학교" does not.
_KOREAN_JOSA = (
    # Case particles.
    "이",
    "가",
    "께서",
    "에서",
    "에게서",
    "한테서",
    "을",
    "를",
    "의",
    "에",
    "에게",
    "한테",
    "께",
    "더러",
    "로",
    "으로",
    "로서",
    "으로서",
    "로써",
    "으로써",
    "와",
    "과",
    "하고",
    "랑",
    "이랑",
    "보다",
    "처럼",
    "만큼",
    "같이",
    # Auxiliary particles.
    "은",
    "는",
    "도",
    "만",
    "까지",
    "부터",
    "마저",
    "조차",
    "밖에",
    "마다",
    "대로",
    "뿐",
    "나",
    "이나",
    "라도",
    "이라도",
    "요",
    "야",
    "이야",
    # The copula and its endings.
    "이다",
    "다",
    "입니다",
    "이에요",
    "예요",
    "이요",
    "였다",
    "이었다",
    "이며",
    "며",
    "이고",
    "고",
    "인",
    "라고",
    "이라고",
    "라는",
    "이라는",
    "란",
    "이란",
)
# A run of at most three of them ("에서는", "으로도", "이었다").
_KOREAN_JOSA_RUN = re.compile(
    "(?:"
    + "|".join(sorted(map(re.escape, _KOREAN_JOSA), key=len, reverse=True))
    + "){1,3}"
)


def _is_particle(suffix: str, *, strict: bool = False) -> bool:
    """True if Hangul ``suffix`` reads as attached particles: a run of the
    closed class ``_KOREAN_JOSA`` ("으로부터", "이라고도"), or, unless
    ``strict`` (token F1), any one to three Hangul syllables (containment and
    coverage, recall-style)."""
    if _KOREAN_JOSA_RUN.fullmatch(suffix) is not None:
        return True
    return (
        not strict
        and 0 < len(suffix) <= _MAX_KOREAN_SUFFIX
        and all(is_hangul_syllable(ch) for ch in suffix)
    )


# The one-letter prepositions of Amharic, which has no profile ("በ1964" in
# 1964, "የ2010", "ከ565 °C", "ለ25"; Baker and Kramer, "Prepositions" as Case
# Morphemes Inserted at PF in Amharic, 2012: prefixes of the noun phrase).
_AMHARIC_PROCLITICS = ("በ", "ለ", "ከ", "የ")
# The proclitics of every language (``LanguageProfile.proclitics``: Hebrew
# "ב", Arabic "و", "ال"), a run of up to three of them before a word
# ("וב", "وبال"), and the letters of the scripts that write them.
_PROCLITICS = _AMHARIC_PROCLITICS + tuple(
    word for language in profiles() for word in language.proclitics
)
_PROCLITIC_RUN = re.compile(
    "(?:" + "|".join(sorted(_PROCLITICS, key=len, reverse=True)) + "){1,3}"
)
_PROCLITIC_SCRIPT = re.compile(
    "["
    + letter_class(
        "ethiopic",
        *(lang.script for lang in profiles() if lang.script and lang.proclitics),
    )
    + "]"
)


def _after_proclitics(expected: str, actual: str) -> bool:
    """True if ``actual`` is ``expected`` with a run of proclitics on its
    front ("בירושלים" for "ירושלים", "وبيروت" for "بيروت")."""
    return (
        len(actual) > len(expected)
        and actual.endswith(expected)
        and _PROCLITIC_RUN.fullmatch(actual[: -len(expected)]) is not None
    )


# A number after the letters written onto it: a digit, or the one mark a
# written token keeps before one, a currency sign.
_NUMBER_NEXT = re.compile(r"[^\w\s]?\d")


def _number_start(token: str) -> int:
    """Where the number of ``token`` starts, a currency sign with it: after the
    run of proclitics written onto it ("ב5", "و5km", "ב$5"), else at the
    token's start."""
    run = _PROCLITIC_RUN.match(token)
    return run.end() if run and _NUMBER_NEXT.match(token, run.end()) else 0


# A unit symbol written after a number ("5km", "130TW", "8,848.86m"), in
# its case, as the SI defines it: an SI prefix (BIPM, The International
# System of Units, 9th ed., Table 7; the common ones from pico to tera,
# "u" for "μ") before an SI unit or a unit accepted for use with it
# (Tables 2, 4, 8), with an exponent ("km2", NFKC folds "²"), or the degree
# sign. The symbols are case-sensitive: "5m" is five metres, "5M" five
# million, "4G" no unit ("M", "G" are prefixes only), so a magnitude
# written in capitals is no unit. Not the percent sign: "3.5%" is not the
# phrase "3.5" (``normalize_answer`` keeps it as part of the value). A unit
# symbol that is also an English magnitude or ordinal abbreviation is read
# only after a prefix: "5k", "5b", "5t" and "3rd", "1st", "4th" keep the
# "is not a unit" reading ("5kb", "5kt" are units), and so does a bare "s"
# ("1990s" is a decade) and one after a prefix in capitals ("3Ms", "5Gs":
# millions, billions). The hour ("h") is not read: "4th" would be
# tera-hours. A compound unit is a symbol, a slash and a symbol or the
# second or the hour alone, which no ordinal or decade reading takes there
# ("km/h", "m/s2", "kg/m3"), or a product, its parts joined by a dot
# (``_unit_pattern``). Other units are not read ("ft", "mph"). A number after
# a currency sign is a sum of money, whose letters are its magnitude ("$5m",
# "£5bn"): no unit is read after it (``_after_money``). The symbol reads no
# value of its own: "130TW" states 130.
_SUBMULTIPLE_PREFIXES = "p|n|μ|u|m|c|d|k"
_SI_PREFIXES = f"(?:{_SUBMULTIPLE_PREFIXES}|M|G|T)"
_UNIT_SYMBOLS = (
    rf"{_SI_PREFIXES}?(?:mol|min|cd|Hz|Pa|Wh|ohm|Ω|ha|eV|m|g|l|L|W|V|J|°[CF]?)"
    rf"|{_SI_PREFIXES}(?:A|B|b|N|t|bit)|(?:{_SUBMULTIPLE_PREFIXES})s"
)
# The dot of a product of units: the middle dot and the dot of Japanese text
# ("N\u00b7m", "N\u30fbm").
_UNIT_DOTS = "\u00b7\u30fb"


def _unit_pattern(flags: re.RegexFlag) -> re.Pattern[str]:
    """The one grammar of a unit after a number: a symbol, then the further
    parts of a compound unit, each after a slash ("km/h") or a dot
    ("kJ\u00b7mol\u22121"), or in brackets after either ("W/(m\u00b7K)"). A symbol
    ends with its exponent, or where its run of letters does: before a
    letter of a script written without spaces ("km입니다"), not before any
    other ("kmh"). A product may start with letters that are no symbol alone
    ("N\u00b7m", "A\u00b7h"): the symbol after the dot tells it from a list
    ("5G\u00b7AI")."""
    others = DENSE_SCRIPT_LETTERS + SPACELESS_SCRIPT_LETTERS + _WORD_STARTS
    letter = rf"(?:\u00b0|[^\W\d_{others}])"

    def symbol(names: str, exponents: str) -> str:
        return rf"(?:{names})(?:[{exponents}](?!\d)|(?!{letter}|\d))"

    letters = rf"{letter}++[1-9]?"
    dot = f"[{_UNIT_DOTS}]"
    # An exponent of 1 has lost its minus sign by then ("L\u22121" is "L1").
    factor = dot + symbol(rf"{_UNIT_SYMBOLS}|[AKhs]", "1-9")
    divisor = "/" + symbol(rf"{_UNIT_SYMBOLS}|[hs]", "23")
    bracketed = rf"[/{_UNIT_DOTS}]\({letters}(?:{dot}{letters})*\)"
    return re.compile(
        rf"(?:{symbol(_UNIT_SYMBOLS, '23')}|{letters}(?={factor}))"
        rf"(?:{divisor}|{factor}|{bracketed})*",
        flags,
    )


# A unit in its symbols' case, or (``any_case``) in either.
_UNIT = {
    any_case: _unit_pattern(flags)
    for any_case, flags in ((False, re.NOFLAG), (True, re.IGNORECASE))
}
# Where a unit symbol may start after a number: glued to it or spaced from it
# ("10m/s", "10 m/s"); or (``True``) also where the first word of a text
# starts, as if a number came before it ("(km/h)").
_AFTER_NUMBER = {
    first_word: re.compile(rf"(?:(?<=\d)\s*{start})(?=[^\W\d_]|°)")
    for first_word, start in ((False, ""), (True, r"|\A[^\w°]*"))
}


def _unit_symbol_end(text: str, start: int, *, any_case: bool = False) -> int | None:
    """Where the unit symbol or the compound unit at ``text[start:]`` ends
    (``_unit_pattern``), ``None`` where none starts: "5km", "5km입니다" and
    "120km/h입니다" have one, "5kmh" and "3rd" have none. Read in the
    symbols' case, as the SI writes them, or with ``any_case`` in either."""
    unit = _UNIT[any_case].match(text, start)
    return None if unit is None else unit.end()


def _compound_unit_marks(text: str, after_number: bool) -> Iterator[tuple[int, str]]:
    """How containment reads the marks of each compound unit after a number
    (``_normalized``), by place, and with ``after_number`` of the one that
    starts the text. A slash is kept ("10 m/s" is not "10 ms").
    The dots and brackets of a product are deleted, as the marks inside a
    word are ("5 N\u00b7m" is "5 Nm", which many write): as word breaks they
    would leave its first part alone ("5 N"). A product is read apart from
    its number, as the SI writes it ("5N\u00b7m" is "5 N\u00b7m")."""
    for number in _AFTER_NUMBER[after_number].finditer(text):
        start = number.end()
        end = _unit_symbol_end(text, start) or start
        marks = [i for i in range(start, end) if text[i] in f"/(){_UNIT_DOTS}"]
        if any(text[i] != "/" for i in marks):
            yield start, f" {text[start]}"
        for i in marks:
            yield i, "/" if text[i] == "/" else ""


def _number_suffix_keeps_value(
    number: str, suffix: str, *, strict: bool = False, written: str | None = None
) -> bool:
    """True if ``suffix`` after ``number`` is a unit and/or a particle: text
    that starts with a Hangul syllable but with no magnitude numeral
    ("130테라와트이다"; a percentage takes none, so "7%만" is "only 7%"), or
    with a unit symbol (``_unit_symbol_end``: "5km", "8848.86m입니다",
    "42kgです"; ``_token_goes_on_after``), read from ``written``, the suffix
    as written (its case; ``None``: no unit symbol, a sum of money's
    suffix). With ``strict`` only a Korean unit (``_KOREAN_UNITS``) and/or a
    particle to the end."""
    if not suffix or (suffix[0] in _KOREAN_MAGNITUDES and not number.endswith("%")):
        return False
    if not strict:
        if is_hangul_syllable(suffix[0]):
            return True
        end = None if written is None else _unit_symbol_end(written, 0)
        return end is not None and _token_goes_on_after(suffix, end)
    for unit in _KOREAN_UNITS:
        if suffix.startswith(unit):
            rest = suffix[len(unit) :]
            return not rest or _is_particle(rest, strict=True)
    return _is_particle(suffix, strict=True)


def _token_goes_on_after(token: str, end: int) -> bool:
    """Whether a number's unit symbol may end at ``token[end]``: at the
    token's end or before text of a script written without spaces, which
    touches it ("42kgです", "5kg的产品"). Only the character after the symbol
    decides: whatever comes later in such text is another word, a Latin name
    too ("5kg的产品由AWS提供")."""
    return end == len(token) or is_unspaced_char(token[end])


def _token_matches(
    expected: str, actual: str, *, strict: bool = False, written: str | None = None
) -> bool:
    # A word may carry attached particles: "서울은", "AWS는". A bare number
    # may carry a unit and a particle ("2024년에", "3명이"), but not a
    # magnitude numeral ("3억", "5천"), which changes the value; its unit
    # symbol is read from ``written``, ``actual`` as written
    # (``_written_form``; ``None``: ``actual``). ``strict`` (token F1)
    # takes only the closed class of particles as one. A Hebrew or Arabic
    # word may carry proclitics on its front ("בירושלים").
    if expected == actual or _after_proclitics(expected, actual):
        return True
    if not actual.startswith(expected):
        return False
    suffix = actual[len(expected) :]
    if _NUMBER.fullmatch(expected):
        written = actual if written is None else written
        return _number_suffix_keeps_value(
            expected,
            suffix,
            strict=strict,
            written=None if _after_money(written) else written[-len(suffix) :],
        )
    if (
        not strict
        and _with_unit_symbol(expected)
        and _token_goes_on_after(actual, len(expected))
    ):
        # "42kg" in "42kgです": Japanese, Chinese or Thai text after a unit.
        return True
    return _is_particle(suffix, strict=strict)


def _with_unit_symbol(token: str) -> bool:
    """Whether ``token`` is a number and a unit symbol, in either case
    ("5km", "120km/h"; ``_unit_symbol_end``)."""
    number = _NUMBER.match(token)
    return (
        number is not None
        and number.end() < len(token)
        and _unit_symbol_end(token, number.end(), any_case=True) == len(token)
    )


def _after_money(token: str) -> bool:
    """Whether ``token`` is a sum of money: a currency sign, then a number
    ("$5m", "€3bn"), whose letters are its magnitude, not a unit."""
    return _SIGN_ON_NUMBER.match(token) is not None


# One letter of a script written without spaces (Han, Hangul, Kana, Thai,
# Lao, Myanmar, Khmer, Tai), or a run of anything else.
_UNSPACED_LETTERS = DENSE_SCRIPT_LETTERS + SPACELESS_SCRIPT_LETTERS
_SCRIPT_TOKEN = re.compile(f"[{_UNSPACED_LETTERS}]|[^{_UNSPACED_LETTERS}]+")


def script_tokens(prediction: str, reference: str) -> tuple[list[str], list[str]]:
    """Token-F1 tokens of a normalized prediction and reference, by script.

    Whitespace words, except that a Han, Hangul or Kana letter is a token of
    its own, as the character F1 of the Chinese (CMRC 2018) and Korean
    (KorQuAD 1.0) evaluation scripts: Chinese and Japanese put no space
    between words, so a whitespace word is a whole clause there, and a
    Korean word carries its particles. So is a letter (or vowel sign) of
    Thai, Lao, Myanmar, Khmer and Tai, which write no spaces between words
    either. Unlike those scripts, which split
    every character, Latin words and numbers stay whole ("2024年" is
    "2024", "年"), and a prediction word that is a reference word plus a
    run of Korean particles from their closed class (``_KOREAN_JOSA``) or a
    number's unit ("서울은" for "서울", "2024년에" for "2024년") first
    counts as that word, so the particle costs no precision (KorQuAD
    charges its characters). Any other Hangul after a reference word stays
    ("서울대학교" is five letters against "서울"). So does a run of
    Hebrew, Arabic or Amharic proclitics before a reference word (``_PROCLITICS``:
    "בירושלים" counts as "ירושלים").
    """
    reference_words = sorted(set(reference.split()), key=len, reverse=True)

    def bare(word: str) -> str:
        return next(
            (
                r
                for r in reference_words
                if r != word and _token_matches(r, word, strict=True)
            ),
            word,
        )

    def split(words: list[str]) -> list[str]:
        return [
            token.strip()
            for word in words
            for token in _SCRIPT_TOKEN.findall(word)
            if token.strip()
        ]

    return split([bare(w) for w in prediction.split()]), split(reference.split())


def _compact_window_matches(expected: str, actual: list[str]) -> bool:
    """True if a run of whole tokens, spacing ignored, equals ``expected``.

    The run may end in an attached particle (``_token_matches``), so the
    gold "가나다 상사" (compacted "가나다상사") matches "가나다상사는" and
    "가나다 상사는", but not "가나다상사관리본부".
    """
    for start in range(len(actual)):
        joined = ""
        for token in actual[start:]:
            joined = drop_dense_script_spaces(
                f"{joined} {token}" if joined else token, spaceless=True
            )
            if _token_matches(expected, joined):
                return True
            if len(joined) > len(expected) + _MAX_KOREAN_SUFFIX:
                break
    return False


def _after_multiplier(text: str, index: int) -> bool:
    """Whether the digits at ``text[index:]`` are the last places of the
    number they touch: they follow its multiplier, 万 or a smaller one
    ("3万5000円", "1천564개"). Larger ones leave a group of four places out
    before such digits, so they end a number there ("협정 4조60항", article 4,
    paragraph 60), and a multiplier that no number comes before is another
    word ("만65세", at the full age of 65)."""
    return (
        index > 1
        and text[index].isdigit()
        and _MULTIPLIERS.get(text[index - 1], 10**8) <= 10**4
        and (text[index - 2].isdigit() or text[index - 2] in _CJK_CHARS)
    )


def _glued_number_at(text: str, index: int) -> bool:
    """Whether ``text[index]`` (in a token as written) starts a number glued
    to the text before it: its first digit after a letter of a script that
    writes no space between words (``_no_space_letter``: "重さは42kgです"; a
    Hangul letter before a digit is part of its word, "제3회", and a
    multiplier of its number, ``_after_multiplier``), or its sign:
    a minus before the digit after a letter of those or Hangul
    (``_unspaced_letter``: "気温は-5°Cです"), and a currency sign after any
    letter ("費用は$5mです", "비용은$5m입니다", "US$5m")."""
    ch = text[index]
    if ch.isdigit():
        return _no_space_letter(text[index - 1]) and not _after_multiplier(text, index)
    if not text[index + 1 : index + 2].isdigit():
        return False
    before = _base_char(text, index - 1)
    return (ch == "-" and _unspaced_letter(before)) or (
        _is_currency_sign(ch) and before.isalpha()
    )


def _split_before_numbers(tokens: list[str]) -> Iterator[str]:
    """``tokens`` (as written) split before a number glued to the text before
    it (``_glued_number_at``: Chinese, Japanese and Thai write it so,
    "重さは42kgです" as "重さは", "42kgです", and every script a sum of money,
    "비용은$5m입니다", "US$5"), so the number and its unit are read as a token
    (``_glued_units``), as is a sum of money and its magnitude
    ("費用は$5mです": ``_after_money``)."""
    for token in tokens:
        cuts = [i for i in range(1, len(token)) if _glued_number_at(token, i)]
        for start, end in pairwise([0, *cuts, len(token)]):
            yield token[start:end]


def _glued_units(tokens: Iterable[str]) -> list[str]:
    """``tokens`` (as written) with a bare number and a unit symbol written
    apart after it read as one token ("8848.86 m" as "8848.86m", "5 km" as
    "5km", "−40 °C" as "-40°C"), so the spacing between a number and its unit
    is ignored on both sides as it is for "%" and the Korean units. The symbol
    is read as written (``_unit_symbol_end``: case-sensitive, "5 M" is no
    unit) and may carry text of a script written without spaces after it (a
    Korean particle: "8848.86 m이다", Japanese: "42 kgです"). A sum of money
    is no bare number: its letters are its magnitude ("$5 m")."""
    glued: list[str] = []
    for token in tokens:
        if glued and _NUMBER.fullmatch(glued[-1]) and not glued[-1].endswith("%"):
            end = _unit_symbol_end(token, 0)
            if end is not None and _token_goes_on_after(token, end):
                glued[-1] += token
                continue
        glued.append(token)
    return glued


def _number_tokens(tokens: list[str]) -> list[str]:
    """``tokens`` (as written) with each number and its unit a token of their
    own: without the proclitics written onto it (``_number_start``: "כ-16 GB"
    is about 16 GB), apart from the text before it
    (``_split_before_numbers``) and joined with the unit after it
    (``_glued_units``)."""
    return _glued_units(
        _split_before_numbers([token[_number_start(token) :] for token in tokens])
    )


def _unit_as_written(token: str) -> str | None:
    """The letters after the number that starts ``token`` (as written), read
    as a unit: the unit symbol (``_unit_symbol_end``: "m" of "5m이다",
    "km/h" of "120km/h"), "" for letters that are no unit ("5M", "5k",
    "2024년") and for a sum of money ("$5", "5€"), ``None`` where there is
    none to compare: a bare number, a sum and its magnitude, which is written
    in either case ("$5m"), a token that starts with no number."""
    if _after_money(token):
        return None if token[-1].isalpha() else ""
    number = _NUMBER.match(token)
    if number is None or number.end() == len(token):
        return None
    end = _unit_symbol_end(token, number.end())
    return "" if end is None else token[number.end() : end]


# The litre, which the SI writes "l" or "L" (Table 4), with a prefix and an
# exponent: one part of a unit symbol ("mL", "L" of "L/h").
_LITRE = re.compile(rf"({_SI_PREFIXES}?)[lL]([23]?)")


def _unit_key(symbol: str) -> str:
    """``symbol`` with each litre written "l": "5 L" is "5 l" ("mL" "ml",
    "L/h" "l/h"); every other symbol is read in its case."""
    return "/".join(
        _LITRE.sub(r"\1l\2", part) if _LITRE.fullmatch(part) else part
        for part in symbol.split("/")
    )


def _same_unit(expected: str, actual: str) -> bool:
    """Whether the answer token ``actual`` reads the unit the gold token
    ``expected`` does, both as written: a gold number with a unit symbol
    matches only that symbol in its case ("5 m" is not "5M", five million;
    the litre is "l" or "L", ``_unit_key``), and one with letters that are
    no unit no unit symbol ("5M" is not "5m"). Lowercased, the two would be
    one token."""
    unit = _unit_as_written(expected)
    return unit is None or _unit_key(_unit_as_written(actual) or "") == _unit_key(unit)


def phrase_in_text(phrase: str, text: str, language: str | None = None) -> bool:
    """True if ``phrase`` appears in ``text`` after normalization
    (``normalize_answer`` in ``language``, a mark between two words read as
    a word break rather than deleted, ``_separates_words``: "Steve Winwood"
    is in "스티브 윈우드(Steve Winwood)가", "Android" in "iOS、Android").

    Space-delimited phrases match a contiguous run of whole word tokens, so
    "AI" does not match inside "airport". Any token except a bare number also
    matches a token that extends it by up to three Hangul syllables or by a
    longer run of particles, so "서울 특별시" matches "서울 특별시는" and
    "서울 특별시로부터는", and "AWS" matches "AWS는" (attached particles), and
    any token one that puts a run of Hebrew or Arabic
    proclitics before it (``LanguageProfile.proclitics``: "ירושלים" in
    "בירושלים", "بيروت" in "وبيروت"). A bare number also matches it followed by a Korean unit and
    a particle ("2024" in "2024년에", "130" in "130테라와트이다") or by a unit
    symbol ("5" in "5km", "8848" in "8848m입니다"; ``_unit_symbol_end``), but
    not by a magnitude numeral ("3" is not "3억", which changes the value),
    an ordinal or another letter run ("3rd", "5k", "1990s"). A phrase
    containing CJK is also compared with the spaces next to CJK letters
    removed, so "가나다 상사" matches "가나다상사이다" and "3억 원" matches
    "3억원". A phrase that is a single run of a script written without
    spaces (``is_spaceless_script``: CJK, Thai, Lao, Myanmar, Khmer) is
    matched as a substring of the normalized text (spacing ignored), but not
    where a digit, decimal point or Latin letter continues it on either side:
    "2년" does not match "12년" or "1.2년", nor "二年" "十二年"; "กรุงเทพ"
    matches "อยู่ที่กรุงเทพ". In a text with such letters, any phrase is also
    matched as such a substring where no Hangul letter is next to it, since
    Chinese, Japanese and Thai put no space around a Latin word or a
    number: "AWS" matches "AWSは" and "2024" "2024年", but "AI" does not
    match "airport附近", nor "2" "12年" (``_substring_at_boundary``).

    LIMITATION (CJK, Thai): without a morphological segmenter there is no
    morpheme
    boundary, so a short expected word can match inside a longer one ("가나"
    within "가나상사", "서울" within "서울대학교"). This over-counts rather
    than under-counts; both uses (coverage, containment) are recall-style.

    Possessives are dropped from both texts first (``strip_possessives``),
    so "Depot" matches "Depot's" (exact match and token F1 do not drop them).
    The two are also compared without the endings Turkish writes after an
    apostrophe (``_strip_turkish_endings``: "1817" is in "1817'de", "Henry
    Cole" in "Henry Cole'dur"), in any language but those that elide a word
    before one ("dell'indice"), since Turkish has no profile and is read as
    English.
    A phrase that starts with a compound unit is looked for as a number
    writes it too ("km/h" is in "120 km/h", "N\u00b7m" in "5 N\u00b7m"). What
    separates two numbers or writes one is read both ways, alike in both
    texts (``number_readings``): "7階" is in "6・7階", and "5\u00b718" and
    "5・18" are one date; "500" is in "12 500", and "12 500" is "12,500".
    """
    phrase, text = strip_possessives(phrase), strip_possessives(text)
    readings = number_readings(phrase, text)
    if language not in _ELIDED_PREFIXES:
        readings += number_readings(
            _strip_turkish_endings(phrase), _strip_turkish_endings(text)
        )
    return any(_reading_in_text(p, t, language) for p, t in dict.fromkeys(readings))


def number_readings(phrase: str, text: str) -> list[tuple[str, str]]:
    """The two texts as they are and, where a mark or a space between digits
    separates two numbers or writes one, read as the second alike in both
    (``_one_value``)."""
    one_value = (_one_value(phrase), _one_value(text))
    return list(dict.fromkeys([(phrase, text), one_value]))


def _one_value(text: str) -> str:
    """``text`` with the dot of Japanese text between two digits as the
    middle dot (``_DIGIT_DOT``) and the plain spaces that may group digits
    deleted (``_SPACE_GROUPED``)."""
    text = _DIGIT_DOT.sub("\u00b7", text)
    return _SPACE_GROUPED.sub(lambda m: m.group().replace(" ", ""), text)


def _reading_in_text(phrase: str, text: str, language: str | None) -> bool:
    """``phrase_in_text`` of one reading of both texts."""
    text_written = _written_form(text, language)
    phrase_forms = {
        _written_form(phrase, language, after_number=after_number)
        for after_number in (False, True)
    }
    return any(_form_in_text(form, text_written, phrase, text) for form in phrase_forms)


def _form_in_text(
    phrase_written: str, text_written: str, phrase: str, text: str
) -> bool:
    """``phrase_in_text`` of the written forms (``_written_form``) of
    ``phrase`` and ``text``."""
    # A gold with a sign matches a sum with that sign or none, one without a
    # sign a sum with any ("$5" is not in "£5", "5" is).
    signs = "".join(_SIGN_ON_NUMBER.findall(phrase_written)) or _CURRENCY_SIGNS
    phrase_form = _folded_form(phrase_written)
    if is_spaceless_script(phrase):
        # Spaced as the text is: a bracket inside the gold ("曹操（魏王）")
        # is a word break in both.
        cleaned = drop_dense_script_spaces(phrase_form, spaceless=True)
        return bool(cleaned) and _substring_at_boundary(
            cleaned,
            drop_dense_script_spaces(_folded_form(text_written, signs), spaceless=True),
        )
    if not phrase_form:
        return False
    # As written, for a unit symbol after a number (case-sensitive), which
    # matches glued to the number or spaced from it (``_glued_units``).
    expected_written, written = phrase_written.split(), text_written.split()
    if any(_NUMBER.match(e, _number_start(e)) for e in phrase_form.split()):
        expected_written, written = map(_number_tokens, (expected_written, written))
    expected = _folded_form(" ".join(expected_written)).split()
    actual = _folded_form(" ".join(written), signs).split()
    window = len(expected)
    if any(
        all(
            _token_matches(e, a, written=w) and _same_unit(ew, w)
            for e, ew, a, w in zip(
                expected,
                expected_written,
                actual[start : start + window],
                written[start : start + window],
                strict=True,
            )
        )
        for start in range(len(actual) - window + 1)
    ):
        return True
    if has_unspaced_script(phrase) and _compact_window_matches(
        drop_dense_script_spaces(" ".join(expected), spaceless=True), actual
    ):
        return True
    if any(_with_unit_symbol(e) for e in expected):
        # A unit symbol is read in its case here too ("5 m" is not in "5Mです").
        expected, actual = expected_written, written
    return has_unspaced_script(text) and _substring_at_boundary(
        drop_dense_script_spaces(" ".join(expected), spaceless=True),
        drop_dense_script_spaces(" ".join(actual), spaceless=True),
        hangul_bounds=True,
    )


# --- the number an answer states ----------------------------------------------

# The English number words, their tens and scale words and the words for
# none (``LanguageProfile.number_words``, ``number_tens``, ``number_scales``,
# ``zero_words``).
_EN = profile(LanguageCode.EN)
_ENGLISH_UNITS = sorted(_EN.number_words, key=_EN.number_words.__getitem__)
_ENGLISH_TENS = dict(_EN.number_tens)
_ENGLISH_ZERO = _EN.zero_words
# Scale words after a number word: "three hundred", "two thousand five
# hundred".
_ENGLISH_SCALES = dict(_EN.number_scales)
# Korean native numerals before a counter, ones and tens apart (열세 is
# 13), and the counters a Korean count answer takes
# (``LanguageProfile.counter_numerals``, ``number_tens``, ``counters``).
_KO = profile(LanguageCode.KO)
_KOREAN_NATIVE_ONES = dict(_KO.counter_numerals)
_KOREAN_NATIVE_TENS = dict(_KO.number_tens)
_KOREAN_COUNTERS = _KO.counters
# Japanese and Chinese numerals before a counter ("三社", "十二件", "两家"):
# the digits, multipliers and counters of the profiles that write Han.
_HAN_LANGUAGES = [profile(LanguageCode.JA), profile(LanguageCode.ZH)]
_HAN_DIGITS = {
    ch: value
    for language in _HAN_LANGUAGES
    for ch, value in language.counter_numerals.items()
}
# The multipliers of Han ("十", "万") and Sino-Korean ("만"), the Sino-Korean
# digits, which state a number only beside one ("십이"), and both digits.
_MULTIPLIERS = {
    ch: value
    for language in (*_HAN_LANGUAGES, _KO)
    for ch, value in language.numeral_multipliers.items()
}
_SINO_KOREAN_DIGITS = dict(_KO.multiplier_numerals)
_LETTER_DIGITS = {**_HAN_DIGITS, **_SINO_KOREAN_DIGITS}
_HAN_COUNTERS = tuple(
    dict.fromkeys(c for language in _HAN_LANGUAGES for c in language.counters)
)
# The forms that write a sum of money in words ("壹拾万元", "金壱萬円") and
# the counters a sum takes (``sum_numerals``, ``currency_counters``): those
# forms state a number only in a sum before one ("大陆人", "古参社員" none;
# ``_sum_value``).
_SUM_NUMERALS = frozenset(
    ch for language in _HAN_LANGUAGES for ch in language.sum_numerals
)
_CURRENCY_COUNTERS = tuple(
    dict.fromkeys(c for language in _HAN_LANGUAGES for c in language.currency_counters)
)
# The decimal points of Han digits ("一点五万"; ``numeral_decimal_points``),
# read before a multiplier that closes a section (万, 億) only; like the
# digits, multipliers and sum forms, those of every Han profile, in an
# answer in any language.
_DECIMAL_POINTS = "".join(
    sorted({p for language in _HAN_LANGUAGES for p in language.numeral_decimal_points})
)
_SECTION_MULTIPLIERS = "".join(ch for ch, v in _MULTIPLIERS.items() if v >= 10**4)
_SMALL_MULTIPLIERS = "".join(ch for ch, v in _MULTIPLIERS.items() if v < 10**4)
# The parts of a run below a section: digits and the smaller multipliers.
_LOWER_PARTS = "".join([*_LETTER_DIGITS, _SMALL_MULTIPLIERS])
# The multipliers that before a unit are its prefix of another value
# (``prefix_multipliers``: 兆 is mega in "5兆瓦"). One multiplies only where
# it can close an amount: not before a Han or Latin letter that is neither
# a numeral nor a counter, nor the letter naming a currency counter after
# it ("3兆美元"); there the number is the digits before it ("5兆瓦" is 5).
# The others keep their value before a unit ("5千瓦" is 5,000 瓦, "5万吨"
# 50,000 吨), so they multiply before any letter. Those of the answer's
# language when it is a Han profile (none in Japanese: "3兆回" is 3e12
# times), else those of every Han profile (``_prefixes``). Whatever the
# language, none leads a run: with no number before it, such a multiplier
# is a letter of a word ("预兆", "前兆", "京兆"), and what follows it is
# read alone ("预兆三个" is 3); before a currency counter too, as "数兆円"
# and "兆円単位" state no number ("營收破兆元" reads none either).
_PREFIX_MULTIPLIERS = "".join(
    sorted(
        {
            ch
            for language in (*_HAN_LANGUAGES, _KO)
            for ch in language.prefix_multipliers
        }
    )
)
_HAN_PREFIXES = {
    language.code.value: "".join(sorted(language.prefix_multipliers))
    for language in _HAN_LANGUAGES
}
_UNIT_AFTER = (
    r"(?!"
    + "|".join(sorted({*_HAN_COUNTERS, *_CURRENCY_COUNTERS}, key=len, reverse=True))
    + rf"|[{''.join([*_HAN_DIGITS, *_MULTIPLIERS])}]"
    + rf"|[{letter_class('han')}](?:{'|'.join(_CURRENCY_COUNTERS)}))"
    + rf"[{letter_class('han', 'latin')}]"
    # Before Hangul: anything but a run of a Korean unit and/or particles
    # ("3조 원", "3조원을", "3조에"; not "3조각", "3경기").
    + rf"|(?!(?:{'|'.join(_KOREAN_UNITS)})?(?:{_KOREAN_JOSA_RUN.pattern})?(?!{_HANGUL}))"
    + _HANGUL
)


def _prefixes(language: str | None) -> str:
    """The prefix multipliers read in an answer in ``language``."""
    return _HAN_PREFIXES.get(language or "", _PREFIX_MULTIPLIERS)


def _closing_prefix(prefixes: str) -> str:
    """One of ``prefixes`` where it closes an amount (not before a unit)."""
    return rf"[{prefixes}](?!{_UNIT_AFTER})" if prefixes else "(?!)"


def _magnitude(value: int) -> int:
    """The place a number word fills: ones, teens, tens or hundreds."""
    return 0 if value < 10 else 1 if value < 20 else 2 if value < 100 else 3


def _compose(
    parts: list[tuple[int, bool]], ones_before_tens: bool = False
) -> int | None:
    """The value of a written number's words, each ``(value, scale)``:
    "twenty-one" 21, "three hundred and twelve" 312, "deux mille trois
    cents" 2300, "dos mil millones" 2e9, and with ``ones_before_tens``
    (``LanguageProfile.ones_before_tens``) "vierundzwanzig" (4, 20) 24.
    ``None`` when the words are two numbers, not one ("deux trois", "zwei
    und drei": a place filled twice; "deux vingt": a place after a smaller
    one)."""
    total = current = 0
    largest = 0
    filled: set[int] = set()
    for value, scale in parts:
        if not scale:
            place = _magnitude(value)
            if place in filled:
                return None
            # The places go down, but for ones before tens where written so.
            lowest = min(filled, default=place)
            ones_first = ones_before_tens and place == 2 and lowest == 0
            if place > lowest and not ones_first:
                return None
            filled.add(place)
            current += value
        elif value == 100:
            if 3 in filled:
                return None
            current, filled = (current or 1) * 100, {3}
        else:
            # A larger scale after a smaller one multiplies all before it
            # ("mil millones"); a smaller one adds ("two million three
            # thousand").
            if largest and value > largest:
                total = (total + current) * value
            else:
                total += (current or 1) * value
            largest = max(largest, value)
            current, filled = 0, set()
    return total + current


def _phrases(words: Iterable[str]) -> str:
    """``words`` as a regex alternation, longest first, each written with
    any spaces between its words, a hyphen or a space where it has a hyphen
    ("quatre-vingts", "quatre vingts") and either apostrophe."""

    def phrase(word: str) -> str:
        return (
            re.escape(word)
            .replace(r"\ ", r"\s+")
            .replace(r"\-", r"[-\s]")
            .replace("'", "['\u2019]")
        )

    return "(?:" + "|".join(map(phrase, sorted(words, key=len, reverse=True))) + ")"


# No word after a written number on its line: punctuation or the line end.
_NO_WORD_AFTER = re.compile(r"[^\S\n]*(?:$|[^\w\s])", re.MULTILINE)


class _NumberGrammar:
    """How one language writes a number in words
    (``LanguageProfile.number_words``, ``number_tens``, ``number_scales``,
    ``number_conjunctions``, ``compound_ones``, ``ones_before_tens``): the
    words, as separate words or one ("vingt-quatre", "treinta y dos",
    "vierundzwanzig", "duecentotrentadue"), read by :func:`_compose`, and
    its words for none (``zero_words``: "aucun", "kein", "ни одного")."""

    def __init__(self, language: LanguageProfile) -> None:
        self.words = {**language.number_words, **language.number_tens}
        self.scales = dict(language.number_scales)
        self.ones = frozenset(language.compound_ones)
        self.ones_before_tens = language.ones_before_tens
        word = _phrases({*self.words, *self.scales, *self.ones})
        self.zero = (
            re.compile(rf"(?<!\w){_phrases(language.zero_words)}(?!\w)", re.I)
            if language.zero_words
            else None
        )
        joint = "(?:" + "|".join(map(re.escape, language.number_conjunctions)) + ")"
        # Words joined by a hyphen or spaces (on one line), a conjunction
        # between them, or nothing: a compound written as one word.
        space = r"(?:-|[^\S\n])+"
        if language.number_conjunctions:
            join = rf"(?:{space}(?:{joint}{space})?|{joint})?"
        else:
            join = rf"(?:{space})?"
        # One word of a number is the longest that another, or the end of
        # the written word, follows ("quatre-vingtseize" is "quatre-vingt"
        # and "seize", not "quatre-vingts"), and once read it is not split
        # again: "vierzehn" is also "vier" and "zehn", and n of them glued
        # had 2^n readings, all tried where a letter after them made it no
        # number.
        step = rf"(?>{word}(?=(?!\w)|{join}{word}))"
        self.pattern = re.compile(
            rf"(?<!\w){step}(?:{join}{step})*(?!\w)", re.IGNORECASE
        )
        self._token = re.compile(step, re.IGNORECASE)
        self._join = re.compile(join, re.IGNORECASE)

    def value(self, match: re.Match[str]) -> int | None:
        """The number ``match`` writes, ``None`` when it is none: an
        article before a word ("un fournisseur"; alone, with no word after
        it, a form of one is one: "Il y en a un.", "Nur einer."), or two
        numbers side by side."""
        text, parts, ones = match.group(), [], 0
        position = 0
        while position < len(text):
            token = self._token.match(text, position)
            if token is None:
                return None
            word = re.sub(r"\s+", "-", token.group().lower())
            if word in self.scales:
                parts.append((self.scales[word], True))
            elif word in self.words:
                parts.append((self.words[word], False))
            else:
                parts.append((1, False))
                ones += 1
            joined = self._join.match(text, token.end())
            position = joined.end() if joined else token.end()
        if ones == len(parts):
            alone = ones == 1 and _NO_WORD_AFTER.match(match.string, match.end())
            return 1 if alone else None
        return _compose(parts, self.ones_before_tens)


# The other languages' written numbers (English's are read by its own
# grammar below, Korean's and the Han ones before a counter), read in an
# answer in that language instead of English's.
_LANGUAGE_NUMBERS: dict[str, _NumberGrammar] = {
    language.code.value: _NumberGrammar(language)
    for language in profiles()
    if language.number_words and language.code is not LanguageCode.EN
}

# Digits, with thousands separators and a decimal part.
_DIGIT_FORM = r"\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?"
_DIGITS = re.compile(rf"-?(?:{_DIGIT_FORM})")
# A number word below a hundred ("twenty-one", "seven"), then any scale
# words and the words after them ("three hundred and twelve").
_ENGLISH_SMALL = (
    r"(?:(?:"
    + "|".join(_ENGLISH_TENS)
    + r")(?:[-\s](?:"
    + "|".join(_ENGLISH_UNITS[1:10])
    + r"))?|(?:"
    + "|".join(sorted(_ENGLISH_UNITS, key=len, reverse=True))
    + r"))"
)
_ENGLISH_NUMBER = re.compile(
    rf"\b(?:(?P<count>{_ENGLISH_SMALL}(?:[-\s]+(?:"
    + "|".join(_ENGLISH_SCALES)
    + rf")(?:(?:\s+and)?\s+{_ENGLISH_SMALL}(?!\w))?)*)|(?P<zero>"
    + "|".join(_ENGLISH_ZERO)
    + r"))\b",
    re.IGNORECASE,
)
_KOREAN_NUMBER = re.compile(
    rf"(?<!{_HANGUL})(?P<tens>"
    + "|".join(sorted(_KOREAN_NATIVE_TENS, key=len, reverse=True))
    + r")?(?P<ones>"
    + "|".join(sorted(_KOREAN_NATIVE_ONES, key=len, reverse=True))
    + r")?\s?(?="
    + "|".join(_KOREAN_COUNTERS)
    + r")"
)
# A Korean native numeral standing alone ("하나입니다", "셋이에요"; Korean
# ``standalone_numerals``): no Hangul before it, and after it at most a run
# of particles or copula endings of their closed class (``_KOREAN_JOSA``),
# so "하나은행" and "넷플릭스" are no number.
_KOREAN_STANDALONE_ONES = dict(_KO.standalone_numerals)
_KOREAN_STANDALONE = re.compile(
    rf"(?<!{_HANGUL})("
    + "|".join(sorted(_KOREAN_STANDALONE_ONES, key=len, reverse=True))
    + rf")(?=(?:{_KOREAN_JOSA_RUN.pattern})?(?!{_HANGUL}))"
)
# "없습니다" on its own word ("벤더가 없습니다"), not closing a compound
# adjective ("문제없습니다", no problem).
_KOREAN_NONE = re.compile(rf"(?<!{_HANGUL})없(?:습니다|어요|다|음)")
# Zero stated by a Chinese or Japanese verb of absence: "没有供应商",
# "サプライヤーはいません", not "no problem" ("没有问题", "問題ありません")
# nor a negated copula ("Aではありません").
_CJK_NONE = re.compile(
    r"(?:没有|沒有)(?!问题|問題|关系|關係)"
    r"|(?:(?<!で)(?<!問題)[はがも]|^|(?<=[\s、。]))(?:いません|ありません|おりません|ございません)",
    re.MULTILINE,
)
# Han, Sino-Korean and ASCII digits with the multipliers between them
# ("十二", "一万二千", "1만 2천", "만 이천", "三", "1.5万", "3,000万", and
# a Han decimal before 万 or 億: "一点五万");
# ``_cjk_value`` reads them. A run of the ordinary forms is
# ``_HanForms.number``, so "人参三人" is 3, not 33; a run of any form before
# a currency counter is a candidate sum (``_HanForms.sum``, read by
# ``_sum_value``: "叁仟伍佰元", "金参拾萬円", "伍元").
_CJK_CHARS = "".join([*_LETTER_DIGITS, *_MULTIPLIERS])

# The units of each measure of each language by their place in it, the
# smallest 0 (``LanguageProfile.measure_units``), and the units a date writes
# (``date_units``).
_MEASURES = [
    [
        {unit: place for place, units in enumerate(measure) for unit in units}
        for measure in language.measure_units
    ]
    for language in profiles()
]
_DATE_UNITS = frozenset(
    unit for language in profiles() for unit in language.date_units or ()
)
_UNITS = sorted(
    {unit for measures in _MEASURES for places in measures for unit in places},
    key=len,
    reverse=True,
)
_LONGEST_UNIT = len(_UNITS[0])
# One of them after a number's magnitude numerals and spaces ("年" of
# "5万年"; "千米" and "四半期" start with a numeral of their own), and one
# ending where the next number of a quantity starts ("度" of "28度10分").
_MEASURE_UNIT = re.compile(rf"(?:[{_CJK_CHARS}]|[^\S\n])*?({'|'.join(_UNITS)})")
_UNIT_END = re.compile(rf"({'|'.join(_UNITS)})$")


def _han_decimal(
    digits: str, after_multiplier: bool = False, within: bool = False
) -> str:
    """Han ``digits`` with a decimal point between them ("一点五"), or
    ``after_multiplier`` the point and the digits after a smaller
    multiplier ("十点五万" is 10.5万), before the multipliers that close a
    section and end the number ("一点五万"; in "一点一万二千" the places
    below 万 go on, so it holds no decimal and 点 is another word: "a
    little", 12,000). ``within`` a run it is not tried at a digit after a
    digit: failing at the first digit of a row it fails at every later
    one, and trying each scanned the rest of a long row at every digit."""
    if not _DECIMAL_POINTS:
        return "(?!)"
    if after_multiplier:
        whole = rf"(?<=[{_SMALL_MULTIPLIERS}])"
    else:
        whole = (rf"(?<![{digits}])" if within else "") + rf"[{digits}]+"
    return (
        rf"{whole}[{_DECIMAL_POINTS}][{digits}]+"
        rf"(?=[^\S\n]?[{_SECTION_MULTIPLIERS}]+"
        rf"(?![^\S\n]?(?:\d|[{_LOWER_PARTS}])))"
    )


def _cjk_run(chars: str, prefixes: str) -> str:
    """A run of ``chars``' parts, of which ``prefixes`` multiply only where
    they close an amount and no prefix multiplier leads; a decimal after a
    multiplier only continues one ("十点五万"), so "收拾点五万" (拾 outside a
    sum is no numeral) holds no "点五万"."""
    digits = "".join(ch for ch in chars if ch in _HAN_DIGITS)
    leading = "".join(ch for ch in chars if ch not in _PREFIX_MULTIPLIERS)
    letters = "".join(ch for ch in chars if ch not in prefixes)
    prefix = f"|{_closing_prefix(prefixes)}" if len(letters) < len(chars) else ""

    def part(within: bool) -> str:
        # Digits are one part, all of them: a pattern failing after the
        # run would otherwise try every way of splitting them.
        return f"(?:(?>{_DIGIT_FORM})|{_han_decimal(digits, within=within)}" + (
            f"|[{letters}]{prefix})" if within else f"|[{leading}])"
        )

    return rf"{part(False)}(?:[^\S\n]?{part(True)}|{_han_decimal(digits, True)})*"


# No digit before a run, nor, before a run starting with a digit, a digit
# and a decimal point or thousands separator, which the digit would
# continue ("1.5万", "3,000万"). A comma that only sets a clause off
# starts one, and so does any separator before a Han numeral, which
# continues no digits: "据报道，三千元" (NFKC folds "，" to ",") is 3000,
# "是的，五家" 5, "价格为3，五千元" 3 and 5000.
_NO_NUMBER_BEFORE = r"(?<!\d)(?:(?<!\d[.,])|(?!\d))"
_ALL_HAN_DIGITS = "".join(_HAN_DIGITS)
_CJK_PART_TOKEN = re.compile(
    rf"{_DIGIT_FORM}|{_han_decimal(_ALL_HAN_DIGITS, within=True)}"
    rf"|{_han_decimal(_ALL_HAN_DIGITS, True)}|\S"
)
_CURRENCY_AFTER = re.compile(r"[^\S\n]?(?:" + "|".join(_CURRENCY_COUNTERS) + ")")


class _HanForms(NamedTuple):
    """The Han numeral patterns of one set of prefix multipliers."""

    # A multiplier that multiplies the number before it, where it stands.
    multiplies: re.Pattern[str]
    # A run of Han, Sino-Korean and ASCII numerals (``_cjk_value``).
    number: re.Pattern[str]
    # A run that may write a sum of money (``_sum_value``). It is matched
    # whole and its currency counter looked for after it (``_cjk_sums``):
    # no shorter run ends before a counter, and a lookahead for one tried a
    # run with none after it again from each of its letters.
    sum: re.Pattern[str]


@functools.cache
def _han_forms(prefixes: str) -> _HanForms:
    """The Han numeral patterns where ``prefixes`` are prefix multipliers."""
    return _HanForms(
        multiplies=re.compile(
            "[" + "".join(ch for ch in _MULTIPLIERS if ch not in prefixes) + "]"
            f"|{_closing_prefix(prefixes)}"
        ),
        number=re.compile(
            rf"(?<!{_HANGUL}){_NO_NUMBER_BEFORE}"
            + _cjk_run(
                "".join(ch for ch in _CJK_CHARS if ch not in _SUM_NUMERALS), prefixes
            )
        ),
        sum=re.compile(
            rf"(?<!{_HANGUL}){_NO_NUMBER_BEFORE}{_cjk_run(_CJK_CHARS, prefixes)}"
        ),
    )


# Compiled at import, as every other pattern here: the forms of an answer
# in a language other than Japanese and Chinese.
_han_forms(_PREFIX_MULTIPLIERS)

# A Han letter after a currency counter may make the counter the first
# letter of a word ("元首", "円熟", "元宇宙", "圆满").
_HAN_LETTER = re.compile(f"[{letter_class('han')}]")
_CJK_COUNTER_AFTER = re.compile(
    r"[^\S\n]?(?:"
    + "|".join(sorted({*_KOREAN_COUNTERS, *_HAN_COUNTERS}, key=len, reverse=True))
    + ")"
)


def _number_parts(run: str) -> list[str]:
    """The digits, numerals and multipliers of a ``_HanForms.number`` run. A
    number written in digits ends in them or in a multiplier ("5만",
    "3万5000", "3万五千"): a numeral that closes its run is the first letter
    of the word after it ("3만 이상", "5만이다", "8万兩", "1.3亿五岁"), but
    for one whose place a zero holds ("1百零五")."""
    parts = _CJK_PART_TOKEN.findall(run)
    if parts[0][0].isdigit():
        end = len(parts)
        while _LETTER_DIGITS.get(parts[end - 1]):
            end -= 1
        if parts[end - 1] not in _LETTER_DIGITS:
            del parts[end:]
    return parts


def _cjk_value(match: re.Match[str], counted: bool | None = None) -> float | None:
    """The number of a ``_HanForms.number`` match: Han digits before a counter
    ("三社", "二〇二四年" is no count), or digits with multipliers ("十二台",
    "一万二千", "一千零一家", "1만 2천", "십이 대") before a counter, or
    after ASCII digits alone ("3万", "1.5万", "3,000万", "1만 2천"); ``None``
    for anything else (bare ASCII digits are ``_DIGITS``'). Between
    multipliers a Han zero holds an empty place ("一千零一" is 1001). The
    arithmetic is decimal (exact to 28 significant digits), rounded to a
    float once at the end as a gold's digits are, so "2.3亿" is 230,000,000
    (binary floating point made it 229,999,999.99999997). ``counted`` says
    whether a counter follows (a sum's currency counter); by default a
    counter of the profiles' ``counters`` does."""
    parts = _number_parts(match.group())
    multiplied = any(part in _MULTIPLIERS for part in parts)
    if counted is None:
        counted = bool(_CJK_COUNTER_AFTER.match(match.string, match.end()))
    if not multiplied:
        if not counted or not all(part in _HAN_DIGITS for part in parts):
            return None
        return float("".join(str(_HAN_DIGITS[part]) for part in parts))
    if not counted and not parts[0][0].isdigit():
        return None
    total = section = Decimal(0)
    digit: Decimal | None = None
    largest = 0
    for part in parts:
        if _HAN_DIGITS.get(part, 1) == 0:
            continue
        if part in _MULTIPLIERS:
            multiplier = _MULTIPLIERS[part]
            if multiplier >= 10**4:
                # 万, 億: they multiply the whole section before them
                # ("十二万" is 120,000); one larger than every section
                # before it multiplies all of them, as "mil millones" does
                # (``_compose``): "两万亿" is 2e12, "1万亿5000亿" 1.5e12.
                if total and multiplier > largest:
                    total = (total + section + (digit or 0)) * multiplier
                else:
                    total += ((section + (digit or 0)) or 1) * multiplier
                largest = max(largest, multiplier)
                section = Decimal(0)
            else:
                section += (1 if digit is None else digit) * multiplier
            digit = None
        elif digit is not None:
            return None
        else:
            digit = _digit_value(part)
    return float(total + section + (digit or 0))


def _digit_value(part: str) -> Decimal:
    """The exact value of a digit part of a ``_CJK_PART_TOKEN`` run: digits
    ("1,500", "1.5"), a Han or Sino-Korean digit, or Han digits with a
    decimal point ("一点五" is 1.5; "点五" after a multiplier, 0.5)."""
    if part[0].isdigit():
        return Decimal(part.replace(",", ""))
    if len(part) > 1:
        return Decimal(
            "".join(
                "." if ch in _DECIMAL_POINTS else str(_HAN_DIGITS[ch]) for ch in part
            )
        )
    return Decimal(_LETTER_DIGITS.get(part, 0))


def _descends(parts: list[str]) -> bool:
    """Whether every term of the number ``parts`` writes ("三千", "五百",
    "二") is below the place of the term before it, within each section
    that 万 and 億 close: "叁仟伍佰" does, "拾五千" and "拾100" do not."""
    place: int | None = None
    digit: Decimal | None = None
    for part in parts:
        if _HAN_DIGITS.get(part, 1) == 0:
            continue
        multiplier = _MULTIPLIERS.get(part)
        if multiplier is None:
            digit = _digit_value(part)
            continue
        if multiplier >= 10**4:
            if digit is not None and place is not None and digit >= place:
                return False
            place = digit = None
            continue
        if place is not None and (digit or 1) * multiplier >= place:
            return False
        place, digit = multiplier, None
    return digit is None or place is None or digit < place


def _sum_value(match: re.Match[str]) -> float | None:
    """The sum of money a ``_HanForms.sum`` match writes, ``None`` when it writes
    none: a sum is a well-formed number (``_cjk_value``) whose terms
    descend (``_descends``: "叁仟伍佰元", not "拾五千元"), and a lone
    numeral is one only when no Han letter follows its counter, which would
    begin a word ("伍元", not "大陆元首" nor "古参円熟"). The forms of a sum
    write a fraction in its own units (角, 分), never with a decimal point,
    so a run writing both is none ("收拾点五万元": 拾 tidies up)."""
    run = match.group()
    if any(ch in _SUM_NUMERALS for ch in run) and any(
        ch in _DECIMAL_POINTS for ch in run
    ):
        return None
    value = _cjk_value(match, counted=True)
    if value is None:
        return None
    parts = _CJK_PART_TOKEN.findall(match.group())
    if not _descends(parts):
        return None
    counter = _CURRENCY_AFTER.match(match.string, match.end())
    if (
        len(parts) == 1
        and counter is not None
        and _HAN_LETTER.match(match.string, counter.end())
    ):
        return None
    return value


# The most characters a sum writes, a space after each: four sections (兆,
# 億, 万 and what is below) of four digits, the three multipliers between
# them, a zero for an empty place and the multiplier that closes it.
_LONGEST_SUM = 2 * 4 * (4 + 3 + 1 + 1)


def _cjk_sums(body: str, pattern: re.Pattern[str]) -> Iterator[re.Match[str]]:
    """The sums of money ``body`` writes (``_sum_value``). A form of a sum
    starting a run may be the last letter of a word before it ("人参",
    "队伍", "大陆"), so a run that is no sum is read again without its
    leading forms of a sum: "人参二百円" is 200, "队伍五千元" 5000. It is
    read from no farther back than a sum is long (``_LONGEST_SUM``), so a
    long run of them is not read again from each."""
    for match in pattern.finditer(body):
        if not _CURRENCY_AFTER.match(body, match.end()):
            continue
        start = max(match.start(), match.end() - _LONGEST_SUM)
        while True:
            while body[start].isspace():
                start += 1
            candidate = pattern.match(body, start)
            if (
                candidate is not None
                and _CURRENCY_AFTER.match(body, candidate.end())
                and _sum_value(candidate) is not None
            ):
                yield candidate
                break
            if body[start] not in _SUM_NUMERALS:
                break
            start += 1


def _proclitics_end(text: str, end: int) -> bool:
    """Whether ``text[:end]`` ends in a word that is a run of proclitics
    (``_PROCLITIC_RUN``: Hebrew "ב", "וב", Arabic "و", "وال"), which a
    number may follow glued ("ב5", "و5") or through a hyphen ("ב-1990"), as
    a word does in the phrase rule (``_after_proclitics``). The word is
    scanned only when its last letter is of a script that writes them."""
    if not end or not _PROCLITIC_SCRIPT.match(text, end - 1):
        return False
    start = end - 1
    while start and text[start - 1].isalpha():
        start -= 1
    return _PROCLITIC_RUN.fullmatch(text, start, end) is not None


def _word_letter_before(text: str, start: int) -> bool:
    """Whether the letter right before ``text[start]`` is one of a word that
    a number there would be part of ("Zortal13", "COVID-19" for the dash):
    a letter of a script written with spaces between its words, but not the
    last of a word of proclitics (``_proclitics_end``: "ב5", "و5"). A letter
    of a script written without them (``_unspaced_letter``) is none: those
    scripts write a number glued to the word before it ("共42人",
    "มีพนักงาน42คน")."""
    return _spaced_letter(_base_char(text, start - 1)) and not _proclitics_end(
        text, start
    )


def _stands_alone(text: str, start: int, end: int) -> bool:
    """Whether ``text[start:end]`` is no part of a word or a longer number:
    text written without spaces may touch it ("3곳", "3社", "มีพนักงาน42คน",
    "ราคา500บาท") and a word of proclitics may come before it ("ב5", "و5";
    ``_word_letter_before``), and so may a unit symbol after it
    (``_unit_symbol_end``: "5km", "130TW") and a letter that starts a word
    there (``_WORD_STARTS``: "1964లో", "2011م"), but no other letter or digit
    ("Zortal13", "3rd", "5k", "5M"), nor the multiplier of a number it goes on
    ("3万5000円"; ``_after_multiplier``), nor a unit symbol after a sum of
    money ("$5m", "£5m": millions)."""
    before = text[start - 1] if start else ""
    after = text[end] if end < len(text) else ""
    if before and (
        before.isdigit()
        or _after_multiplier(text, start)
        or _word_letter_before(text, start)
        # A longer number goes on with a digit, not a sign ("42,-5" is two).
        or (
            before in ".,"
            and start > 1
            and text[start - 2].isdigit()
            and text[start].isdigit()
        )
    ):
        return False
    if (
        after.isalpha()
        and not (before and _is_currency_sign(before))
        and _unit_symbol_end(text, end) is not None
    ):
        return True
    return not (
        after
        and (
            after.isdigit()
            or (_spaced_letter(after) and not _WORD_START.match(after))
            or (after in ".," and text[end + 1 : end + 2].isdigit())
        )
    )


# What a written number that states no number stands next to. A counter of
# either language (and 番) may sit between the number and an ordinal
# suffix: "두 번째", "三つ目".
_ANY_COUNTER = (
    r"(?:"
    + "|".join(sorted({*_KOREAN_COUNTERS, *_HAN_COUNTERS, "番"}, key=len, reverse=True))
    + r")"
)
# An ordinal: Korean 째 ("두 번째", "2번째"), Japanese 目 ("三つ目", "3番目"),
# Hindi वां ("12वीं"; ``_HINDI_ORDINAL``), Chinese and Japanese 第 before the
# number ("第三", "第3").
_ORDINAL_AFTER = re.compile(rf"\s?(?:{_ANY_COUNTER}?\s?(?:째|目)|{_HINDI_ORDINAL})")
_ORDINAL_BEFORE = re.compile(r"第\s?$")
# "Not one vendor", "not even one" and "not a single one" state zero,
# unless "but" corrects them ("not one but three") or a partitive follows
# ("is not one of them").
_NOT_ONE_BEFORE = re.compile(r"\bnot\s+(?:even\s+)?(?:a\s+single\s+)?$", re.IGNORECASE)
# The spaces around the comma are each taken whole: split between the two
# runs every way, a long run of them took time quadratic in its length.
_BUT = r"(?:\s+\w+)?(?>\s*),?(?>\s*)but\b"
_BUT_AFTER = re.compile(rf"{_BUT}|\s+of\b", re.IGNORECASE)
_NOT_A_SINGLE = re.compile(
    rf"\bnot\s+(?:even\s+)?a\s+single\b(?!{_BUT})", re.IGNORECASE
)
# One with "even" after it is zero: "한 곳도 없습니다", "一社もありません",
# "一家也没有".
_NOT_EVEN_ONE = re.compile(rf"\s?{_ANY_COUNTER}?\s?(?:도|も|也|都)")
# A list enumerator ("1. Acme", "2) Beta", "(3) Gamma"): at the line start,
# before the item's text.
_ENUMERATOR_BEFORE = re.compile(r"(?:^|\n)[ \t]*[(\[]?$")
_ENUMERATOR_AFTER = re.compile(r"[.)\]][ \t]+\S")
# A citation marker ("[1]", "[2, 3]", "[4-6]").
_CITATION_BEFORE = re.compile(r"\[[\d,\s–-]*$")
_CITATION_AFTER = re.compile(r"[\d,\s–-]*\]")
# Where they match over a whole text, found once (``_Surroundings``): a
# marker's "[" and the digits, commas, spaces and dashes after it, and such
# a run up to its "]", read from the run's first character only, so that
# each run is scanned once.
_CITATION_OPENS = re.compile(r"\[[\d,\s–-]*")
_CITATION_CLOSES = re.compile(r"(?<![\d,\s–-])[\d,\s–-]*\]")
# The most words ``_NOT_ONE_BEFORE`` reads.
_NOT_ONE_WORDS = len("not even a single".split())


def _ordinal_words(language: LanguageProfile) -> re.Pattern[str] | None:
    """The ordinals of the ones ``language`` writes after a tens word
    (``LanguageProfile.ordinal_words``: "twenty-first", "vingt-troisième"),
    read after the tens word: then it writes an ordinal, no number."""
    if not language.ordinal_words:
        return None
    return re.compile(
        rf"(?:-|[^\S\n]+){_phrases(language.ordinal_words)}(?!\w)", re.IGNORECASE
    )


class _Spans:
    """Spans of a text (``(start, end)``, overlapping or not) that tell
    with one bisect whether one of them holds a stretch of the text: their
    starts in order, and the greatest end of each span and those before
    it."""

    def __init__(self, spans: Iterable[tuple[int, int]]) -> None:
        ordered = sorted(spans)
        self._starts = [start for start, _ in ordered]
        self._ends = list(accumulate((end for _, end in ordered), max))

    def hold(self, start: int, end: int) -> bool:
        """Whether a span starts at or before ``start`` and ends at or
        after ``end``."""
        index = bisect_right(self._starts, start) - 1
        return index >= 0 and self._ends[index] >= end


class _Surroundings:
    """The text around the numbers of ``body`` that their reading turns on
    (``number_at``), each pattern searched only as far back as it reaches:
    an enumerator's to the spaces and the bracket before the number
    (``_ENUMERATOR_BEFORE``), an ordinal's to the three characters before it
    (``_ORDINAL_BEFORE``), a negated one's to its words after a space
    (``_NOT_ONE_BEFORE``); the citation markers are found once over the
    text (``_CITATION_OPENS``, ``_CITATION_CLOSES``). The readings are those
    the patterns give over the whole text before and after each number, at
    the cost of the text each touches, so a text reads in time linear in
    its length; searching the whole text before every number took half a
    minute on 80,000 characters of numbers."""

    def __init__(self, body: str) -> None:
        self.body = body
        self._opens: _Spans | None = None
        self._closes: _Spans | None = None

    def number_at(
        self, start: int, end: int, value: float, ordinal: re.Pattern[str] | None
    ) -> float | None:
        """``value``, read at ``body[start:end]``, as the number the text
        states there: ``None`` for markup (a list enumerator, a citation
        marker) and an ordinal ("두 번째", "三つ目", "第三", "twenty-first");
        0 for a one with "not" before it ("not one vendor"; "not one but
        three" is one) or "even" after it ("한 곳도", "一社も")."""
        body = self.body
        if _ENUMERATOR_BEFORE.search(
            body, self._spaces_before(start), start
        ) and _ENUMERATOR_AFTER.match(body, end):
            return None
        if self._in_citation(start, end):
            return None
        # Its match is "第" and a space at most, and ``$`` may stand before
        # a newline: three characters.
        if _ORDINAL_BEFORE.search(body, max(0, start - 3), start):
            return None
        if _ORDINAL_AFTER.match(body, end):
            return None
        if ordinal is not None and ordinal.match(body, end):
            return None
        if value == 1 and (
            (self._not_before(start) and not _BUT_AFTER.match(body, end))
            or _NOT_EVEN_ONE.match(body, end)
        ):
            return 0.0
        return value

    def _spaces_before(self, start: int) -> int:
        """Where the spaces and tabs before ``body[start]`` (and a bracket
        right before it) start, less the character before them: an
        enumerator's line start, if any, is there."""
        body, index = self.body, start
        if index and body[index - 1] in "([":
            index -= 1
        while index and body[index - 1] in " \t":
            index -= 1
        return max(0, index - 1)

    def _not_before(self, start: int) -> bool:
        """Whether "not" (or "not even", "not a single") is right before
        ``body[start]`` (``_NOT_ONE_BEFORE``). Its words end in a space, so
        the words before one only are read, as many as it writes."""
        body, index = self.body, start
        if not (index and body[index - 1].isspace()):
            return False
        for _ in range(_NOT_ONE_WORDS):
            while index and body[index - 1].isspace():
                index -= 1
            while index and not body[index - 1].isspace():
                index -= 1
        return _NOT_ONE_BEFORE.search(body, max(0, index - 1), start) is not None

    def _in_citation(self, start: int, end: int) -> bool:
        """Whether a citation marker holds ``body[start:end]``: its "[" and
        then only digits, commas, spaces and dashes before the number
        (``_CITATION_BEFORE``) and after it up to its "]"
        (``_CITATION_AFTER``)."""
        if self._opens is None:
            self._opens = _Spans(m.span() for m in _CITATION_OPENS.finditer(self.body))
        if not self._opens.hold(start - 1, start):
            return False
        if self._closes is None:
            self._closes = _Spans(
                m.span() for m in _CITATION_CLOSES.finditer(self.body)
            )
        return self._closes.hold(end, end + 1)


def _english_count(words: str) -> int | None:
    """The value of English number words: "twenty-one" 21, "three hundred
    and twelve" 312, "two thousand five hundred" 2500 (the regex reads
    only well-formed ones)."""
    parts = [
        (
            (_ENGLISH_SCALES[word], True)
            if word in _ENGLISH_SCALES
            else (
                (
                    _ENGLISH_TENS[word]
                    if word in _ENGLISH_TENS
                    else _ENGLISH_UNITS.index(word)
                ),
                False,
            )
        )
        for word in re.split(r"[-\s]+", words.lower())
        if word != "and"
    ]
    return _compose(parts)


def _english_value(match: re.Match[str]) -> int | None:
    """The value of an ``_ENGLISH_NUMBER`` match: 0 for a word for none."""
    if match.group("zero"):
        return 0
    return _english_count(match.group("count"))


def _absence_pattern(language: LanguageProfile) -> re.Pattern[str] | None:
    """``language``'s phrases of absence (``absence_phrases``) as one
    pattern: "…" up to three words, a leading "-" a clitic, either
    apostrophe."""

    def phrase(text: str) -> str:
        clitic = text.startswith("-")
        parts = [
            re.escape(part.strip()).replace(r"\ ", r"\s+").replace("'", "['\u2019]")
            for part in text.lstrip("-").split("…")
        ]
        body = r"\s+(?:\w+\s+){0,3}?".join(parts)
        return (
            ("" if clitic else r"(?<!\w)")
            + body
            + ("" if text.endswith("'") else r"(?!\w)")
        )

    if not language.absence_phrases:
        return None
    phrases = sorted(language.absence_phrases, key=len, reverse=True)
    return re.compile("|".join(map(phrase, phrases)), re.IGNORECASE)


# The phrases of absence by language: English's for an answer in a
# language whose numbers the reader does not know in words.
_ABSENCES = {
    language.code.value: pattern
    for language in profiles()
    if (pattern := _absence_pattern(language)) is not None
}
# The ordinals after a tens word, by language: English's likewise.
_ORDINALS = {
    code: _ordinal_words(profile(code))
    for code in (LanguageCode.EN.value, *_LANGUAGE_NUMBERS)
}


def _number_forms(
    body: str, language: str | None
) -> list[tuple[Iterator[re.Match[str]], Callable[[re.Match[str]], float | None]]]:
    """The forms ``body`` may write a number in, each with its reader:
    digits (and digits grouped in threes by a space, read whole), the number
    words of ``language`` or English (with its words for none), Korean
    native numerals and Han numerals."""
    grammar = _LANGUAGE_NUMBERS.get(language or "")
    han = _han_forms(_prefixes(language))

    def digits(match: re.Match[str]) -> float | None:
        start, number = match.start(), match.group()
        if number.startswith("-") and not _is_minus_sign(body, start):
            # A dash that is no sign joins a range after a number or its
            # unit ("3-5", "5%-10%", "2020年-2021年", "5kg-10kg") or a
            # proclitic to the number ("ב-1990"); after another letter a
            # compound, no number ("COVID-19", "A-5").
            if _word_letter_before(body, start) and not _closes_range(body, start):
                return None
            start, number = start + 1, number[1:]
        if not _stands_alone(body, start, match.end()):
            return None
        # A multiplier after them scales them ("3万", "1만"): _cjk_value.
        if han.multiplies.match(body, match.end()):
            return None
        return float(number.replace(",", ""))

    def grouped(match: re.Match[str]) -> float | None:
        if not _stands_alone(body, match.start(), match.end()):
            return None
        if han.multiplies.match(body, match.end()):
            return None
        return float(match.group().replace(" ", ""))

    def signed(
        read: Callable[[re.Match[str]], float | None],
    ) -> Callable[[re.Match[str]], float | None]:
        # A minus sign before digits that ``read`` reads without it negates
        # them ("-3 500", "-3억 원", "利润为-12亿元"; ``_is_minus_sign``).
        def value(match: re.Match[str]) -> float | None:
            number = read(match)
            start = match.start()
            if number is not None and start and _is_minus_sign(body, start - 1):
                return -number
            return number

        return value

    def korean(match: re.Match[str]) -> float | None:
        if not (match.group("tens") or match.group("ones")):
            return None
        return _KOREAN_NATIVE_TENS.get(
            match.group("tens") or "", 0
        ) + _KOREAN_NATIVE_ONES.get(match.group("ones") or "", 0)

    forms: list[
        tuple[Iterator[re.Match[str]], Callable[[re.Match[str]], float | None]]
    ] = [
        (_DIGITS.finditer(body), digits),
        (_SPACE_GROUPED.finditer(body), signed(grouped)),
    ]
    if grammar is None:
        forms.append((_ENGLISH_NUMBER.finditer(body), _english_value))
    else:
        forms.append((grammar.pattern.finditer(body), grammar.value))
    forms.append((_KOREAN_NUMBER.finditer(body), korean))
    forms.append(
        (
            _KOREAN_STANDALONE.finditer(body),
            lambda match: _KOREAN_STANDALONE_ONES[match.group(1)],
        )
    )
    # A sum of money, and the ordinary runs outside one.
    sums = list(_cjk_sums(body, han.sum))
    in_sum = _Spans(s.span() for s in sums)
    forms.append((iter(sums), signed(_sum_value)))
    forms.append(
        (
            (
                match
                for match in han.number.finditer(body)
                if not in_sum.hold(match.start(), match.end())
            ),
            signed(_cjk_value),
        )
    )
    return forms


# The two letters Turkish writes for "I" and "i" in the other case ("SİX",
# "fıve"): a pattern that ignores case reads both as "i", the tables of number
# words neither.
_TURKISH_I = str.maketrans("\u0130\u0131", "Ii")


def stated_numbers(text: str, language: str | None = None) -> frozenset[float]:
    """Every number ``text`` writes, in any position, with 0 where it states
    there is none.

    The numbers: digits ("4,486", "3곳", "3社", glued to any text written
    without spaces, "มีพนักงาน42คน", to a word after them of most other
    scripts, "1964లో", "2011م", or after Hebrew or Arabic proclitics,
    "ב-1990", "و5"), English number words
    ("Three", "twenty-one", "three hundred and twelve"), a Korean native
    numeral before a counter ("세 곳", "열두 개사") and Han or Sino-Korean
    numerals ("三社", "两家", "一万二千", "1만 2천", "3万"), digits with
    their minus sign (``_is_minus_sign``: "-5", "气温为-5°C", "-3억 원" is
    -3×10⁸; "3억-5억 원" is a range). With
    ``language`` German, Spanish, French, Italian, Portuguese or Russian,
    that language's written numbers count instead of English's ("drei",
    "vingt-quatre", "treinta y dos", "три тысячи", "около двадцати пяти";
    an article alone, "un fournisseur", is none, and so are two numbers
    side by side, "deux trois"). Not a number: one inside a word
    ("Zortal13", "3rd", "COVID-19"), a list enumerator ("1. Acme"), a citation marker
    ("[2]"), an ordinal ("두 번째", "三つ目", "第三", "12वां", "twenty-first"), and
    anything on a Markdown heading line.

    0, a statement of none: "0", a word for none (English "none", "no";
    ``LanguageProfile.zero_words``: "aucun", "kein", "ни одного"), "not
    one" and "not a single", a phrase of absence of the language
    (``absence_phrases``: "not … any", "no hay", "il n'y a pas de",
    "Поставщиков нет"; English's for a language without them), and the
    Korean, Japanese and Chinese ones read in every language (없습니다, 한
    곳도, 一社も, 没有, いません/ありません). Spanish and Portuguese "no" is
    no 0. A year is a number like any other ("2019")."""
    # A minus sign is ASCII "-" (``_is_minus_sign``) and the marks a script
    # writes at will are dropped, as ``normalize_answer`` reads them
    # ("\u22125" is -5, "בְּ-1990" "ב-1990").
    text = drop_optional_marks(_nfkc(text)).translate(_TURKISH_I)
    body = "\n".join(
        line
        for line in _fold_minus_signs(text).splitlines()
        if not re.match(r"\s*#{1,6}(?:\s|$)", line)
    )
    grammar = _LANGUAGE_NUMBERS.get(language or "")
    reader = (language or "") if grammar else "en"
    ordinal = _ORDINALS.get(reader)
    # Its words for none state 0 and hold no number ("ни один" is no one).
    nones = [
        m.span()
        for m in (grammar.zero.finditer(body) if grammar and grammar.zero else ())
    ]
    numbers: set[float] = {0.0} if nones else set()
    held, surroundings = _Spans(nones), _Surroundings(body)
    for matches, read in _number_forms(body, language):
        for match in matches:
            if held.hold(match.start(), match.end()):
                continue
            value = read(match)
            if value is not None:
                value = surroundings.number_at(
                    match.start(), match.end(), value, ordinal
                )
            if value is not None:
                numbers.add(float(value))
    zeros = [_KOREAN_NONE, _CJK_NONE, _ABSENCES.get(reader)]
    if grammar is None:
        zeros.append(_NOT_A_SINGLE)
    if any(zero is not None and zero.search(body) for zero in zeros):
        numbers.add(0.0)
    return frozenset(numbers)


def number_value(text: str, language: str | None = None) -> float | None:
    """The number a gold answer is ("3", "4,486", "4 486", "three", "none"
    0): the one number it states (``stated_numbers``; ``_one_value``), else
    ``None`` (no number, or several: "1990-1995")."""
    if not normalize_answer(text):
        return None
    numbers = stated_numbers(_one_value(text), language)
    return next(iter(numbers)) if len(numbers) == 1 else None


def states_number(
    answer: str, gold: float, language: str | None = None, question: str | None = None
) -> bool:
    """Whether ``answer`` states the number ``gold``, as ``answer_match``
    scores a number item.

    A gold other than 0: the answer writes it, anywhere
    (``stated_numbers``: "There are 3", "Three: Acme, Beta and Gamma",
    "Between 3 and 5"). A gold of 0: the answer states there is none and
    writes no other number but those ``question`` writes ("No supplier
    joined after 2015" asked "How many joined after 2015?"); a number of
    its own may be a count ("No hay más de tres", "Нет, три"), so it is no
    match. Nothing else is read: not which number is the count, nor a
    condition or a comparative ("Three suppliers have more than 5 plants"
    states 3 and 5); that is left to the LLM judges."""
    numbers = stated_numbers(answer, language)
    if gold != 0:
        return gold in numbers
    asked = stated_numbers(question, language) if question else frozenset()
    return 0 in numbers and numbers - {0.0} <= asked
