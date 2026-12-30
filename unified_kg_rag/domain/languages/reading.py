# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""How a text is read for the names, words and numbers it writes: one reader,
for the answer scores (``evaluation/text_matching.py``), the names of ungrounded
relationship endpoints and the entity focus of a query."""

from __future__ import annotations

import functools
import re
from collections.abc import Iterable
from typing import NamedTuple

from unified_kg_rag.domain.languages.codes import LanguageCode
from unified_kg_rag.domain.languages.registry import profiles
from unified_kg_rag.shared.utils.common import match_fold
from unified_kg_rag.shared.utils.scripts import (
    DENSE_SCRIPT_LETTERS,
    SPACELESS_SCRIPT_LETTERS,
    letter_class,
    mark_class,
)

# --- tokens -------------------------------------------------------------------

_UNSPACED = DENSE_SCRIPT_LETTERS + SPACELESS_SCRIPT_LETTERS
# The scripts that write a digit onto a name ("COVID19", "Zortal13"); a digit
# after another script's letter is a number ("ב2015", "و5").
_LABEL = letter_class("latin", "greek", "cyrillic")
_MARK = f"[{mark_class()}]"

_CITATION = re.compile(r"\[\d+(?:[,\s\u2013-]+\d+)*\]")
# Digits in groups, by one sign throughout: threes ("1,234,567", "12 500",
# "1'234"; dots from two groups on, since "1.234" may be a decimal) or
# India's twos ("12,34,567").
_GROUPED = re.compile(
    r"(?<![\d.,])\d{1,3}(?:([ ,'\u2019\u066c\u060c])\d{3}(?:\1\d{3})*"
    r"|(?:\.\d{3}){2,}|(?<!\d\d\d)(?:,\d{2})+,\d{3})(?!\d)"
)
# A dash before a digit is a minus sign where no word, number or closing mark
# touches it ("27.-29. Oktober" is a range). Chinese and Japanese put no space before one, so there a letter
# may, unless a number stands just before it ("3月-5月" is a range).
_DASH = "[-\u2010\u2012\u2013\u2212]"
_HAN_KANA = f"[{letter_class('han', 'kana')}]"
_MINUS = (
    rf"(?:(?<![\w%\u00b0'\u2019\")\].{mark_class()}])(?<!{_DASH})|(?<={_HAN_KANA})"
    + "".join(rf"(?<!\d{_HAN_KANA}{{{n}}})" for n in (1, 2, 3))
    + rf"){_DASH}(?=\d)"
)
_TOKEN = re.compile(
    rf"(?P<number>(?:{_MINUS})?\d+(?:[.,\u066b]\d+)*(?: ?[%\u066a])?)"
    rf"|(?P<letter>(?=\w)[{_UNSPACED}]{_MARK}*)"
    rf"|(?P<word>(?:(?=[{_LABEL}])[^\W\d_]{_MARK}*)+[+#]*"
    rf"|(?:(?![{_LABEL}{_UNSPACED}])[^\W\d_]{_MARK}*)+)"
)
_NUMBER_SIGNS = str.maketrans({",": ".", "\u066b": ".", "\u066a": "%", " ": None})

ARTICLES = {p.code.value: p.articles for p in profiles() if p.articles}
ENGLISH = LanguageCode.EN.value


class Token(NamedTuple):
    """One token: ``kind`` is ``number``, ``word`` or ``letter`` (one letter
    of a script written without spaces), ``gap`` what the text writes between
    it and the token before ("" where they touch)."""

    text: str
    kind: str
    gap: str


@functools.lru_cache(maxsize=256)
def read_tokens(text: str, language: str | None = None) -> tuple[Token, ...]:
    """The tokens of ``text``, folded as names are (``match_fold``: NFKC,
    case, the digits and optional marks of every script).

    A token ends where the script or the kind changes and at every mark, so
    "Smith's" is "smith" and "s", "5km" is "5" and "km". A number is written
    one way: no grouping signs, a decimal point, its minus and percent sign
    ("1,234.5", "1 234,5" and "１２３４．５" are "1234.5"). Citation marks
    ("[3]") are dropped, and so are the English articles and those of
    ``language``, unless the text is nothing else."""
    folded = _CITATION.sub(" ", match_fold(text))
    folded = _GROUPED.sub(lambda m: re.sub(r"\D", "", m.group()), folded)
    tokens: list[Token] = []
    end = 0
    for match in _TOKEN.finditer(folded):
        kind = str(match.lastgroup)
        written = match.group()
        if kind == "number":
            written = re.sub(f"^{_DASH}", "-", written.translate(_NUMBER_SIGNS))
        tokens.append(Token(written, kind, folded[end : match.start()]))
        end = match.end()
    articles = ARTICLES[ENGLISH] | ARTICLES.get(language or "", frozenset())
    kept = tuple(
        token
        for i, token in enumerate(tokens)
        if token.text not in articles or _in_a_name(tokens, i)
    )
    return kept or tuple(tokens)


def _in_a_name(tokens: list[Token], i: int) -> bool:
    """Whether token ``i`` touches another or a hyphen joins them ("A380",
    "Type-A"): such an "a" is no article."""
    joins = ("", "-", "\u2010")
    return (i > 0 and tokens[i].gap in joins) or (
        i + 1 < len(tokens) and tokens[i + 1].gap in joins
    )


def normalize_answer(text: str, language: str | None = None) -> str:
    """The tokens of ``text`` (:func:`read_tokens`), joined by spaces: what
    exact match compares and token F1 counts. A script written without spaces
    is one token per letter there, as the CMRC 2018 and KorQuAD 1.0 scripts
    score Chinese and Korean. Not comparable with leaderboard numbers, which
    :func:`normalize_answer_squad` is for."""
    return " ".join(token.text for token in read_tokens(text, language))


# --- containment --------------------------------------------------------------

# The letters that multiply the number before them ("万", "억").
MULTIPLIERS = {c: v for p in profiles() for c, v in p.numeral_multipliers.items()}


def either(words: Iterable[str]) -> str:
    return "|".join(sorted(map(re.escape, words), key=len, reverse=True))


# Up to three prefixes written onto a word (Hebrew "ב", Arabic "وال").
_PREFIXES = re.compile(
    f"(?:{either(w for p in profiles() for w in p.proclitics)}){{1,3}}"
)
# The letters an apostrophe adds to the end of a word or a number ("Ankara'da",
# "Smith's", "1817'de"), not an elided word before the next ("d'Este").
_ENDING = re.compile(r"(?:(?<=\w\w\w)|(?<=\d))['\u2019][^\W\d_]+\W*$")
# What makes digits another value: an English magnitude, ordinal or plural.
_VALUE_SUFFIX = re.compile(r"k|b|t|bn|tn|mn|st|nd|rd|th|s")
_LABEL_END = re.compile(rf"[{_LABEL}]{_MARK}*$")


def phrase_in_text(phrase: str, text: str, language: str | None = None) -> bool:
    """Whether ``text`` writes ``phrase``: its tokens stand in a row in the
    text's (:func:`read_tokens`), and neither end is cut out of a longer word
    or number ("AI" is not in "airport", nor "3" in "13", "3억" or "3rd").

    The first word may carry prefixes in the text ("בירושלים" holds
    "ירושלים"), and an ending the phrase writes after an apostrophe need not
    be there ("Ankara'da" is in "in Ankara"). In a script written without
    spaces nothing marks where a word ends, so a short phrase is also found
    inside a longer word ("서울" in "서울대학교"). A phrase of symbols alone
    is looked for as written."""
    wanted = read_tokens(phrase, language)
    if not wanted:
        symbols = match_fold(phrase).strip()
        return bool(symbols) and symbols in match_fold(text)
    tokens = read_tokens(text, language)
    bare = read_tokens(_ENDING.sub("", phrase), language)
    return _in_a_row(wanted, tokens) or _in_a_row(bare, tokens)


def _in_a_row(wanted: tuple[Token, ...], tokens: tuple[Token, ...]) -> bool:
    if not wanted:
        return False
    size = len(wanted)
    first, rest = wanted[0], [token.text for token in wanted[1:]]
    return any(
        _opens_with(first, tokens[start])
        and [token.text for token in tokens[start + 1 : start + size]] == rest
        and not inside_label(tokens, start)
        and not goes_on(tokens, start + size)
        for start in range(len(tokens) - size + 1)
    )


def _opens_with(first: Token, token: Token) -> bool:
    if token.text == first.text:
        return True
    return (
        first.kind == "word"
        and token.text.endswith(first.text)
        and _PREFIXES.fullmatch(token.text[: -len(first.text)]) is not None
    )


def inside_label(tokens: tuple[Token, ...], i: int) -> bool:
    """Whether token ``i`` is a number written onto a name ("19" of
    "COVID19")."""
    if i == 0 or tokens[i].kind != "number" or tokens[i].gap:
        return False
    return _LABEL_END.search(tokens[i - 1].text) is not None


def goes_on(tokens: tuple[Token, ...], end: int) -> bool:
    """Whether the word or number that ends before token ``end`` goes on in
    it: a number in a multiplier or a suffix ("3억", "3rd"; a percentage is
    whole), a word in a number ("COVID19")."""
    if end >= len(tokens) or tokens[end].gap:
        return False
    last, following = tokens[end - 1], tokens[end]
    if last.kind == "number":
        return not last.text.endswith("%") and (
            following.text in MULTIPLIERS
            or _VALUE_SUFFIX.fullmatch(following.text) is not None
        )
    return last.kind == "word" and following.kind == "number"


_ALIAS = re.compile(r"\(([^()]*)\)")


def name_in_text(name: str, text: str) -> bool:
    """Whether ``text`` writes ``name`` or, of one with a parenthetical alias
    ("한빛전자(Hanbit Electronics)"), its main name or an alias
    (:func:`phrase_in_text`)."""
    return any(
        phrase_in_text(n, text) for n in (_ALIAS.sub(" ", name), *_ALIAS.findall(name))
    )
