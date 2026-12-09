# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
# Portions derived from Apache Lucene 9.12 (Copyright The Apache Software
# Foundation, Apache License 2.0; see NOTICE).
"""Lucene's Arabic, Hindi and Persian token filters, ported.

OpenSearch's ``arabic``, ``hindi`` and ``persian`` analyzers are Lucene's
``ArabicAnalyzer``, ``HindiAnalyzer`` and ``PersianAnalyzer`` (Lucene 9.12,
``lucene/analysis/common``, ``org.apache.lucene.analysis.{ar,hi,fa}``,
Apache License 2.0). Snowball's Arabic and Hindi stemmers, which the
embedded engine used for them, do not strip the article and conjunction
prefixes ("والأرض" stayed apart from "الأرض") nor fold a nasal half-letter
into the anusvara ("चन्द्रमा" stayed apart from "चंद्रमा"), so a query
found other sentences than on OpenSearch. These functions follow the Java
code line by line, one token at a time, after the tokenizer and the
lowercase filter: ``ArabicNormalizer`` + ``ArabicStemmer``,
``HindiNormalizer`` + ``HindiStemmer``, ``PersianCharFilter`` +
``ArabicNormalizer`` + ``PersianNormalizer`` (the Persian analyzer stems
nothing). Not ported: the stop-word filters (the embedded language
analyzers keep stop words) and ``IndicNormalizer``, which composes
decomposed vowel and nukta sequences that NFC text does not hold.
"""

from __future__ import annotations

import unicodedata

__all__ = [
    "decimal_digits",
    "lucene_arabic_stem",
    "lucene_hindi_normalize",
    "lucene_hindi_stem",
    "normalize_arabic_token",
    "normalize_persian_token",
    "persian_char_filter",
]

# ArabicNormalizer: alef with madda, hamza above or below as bare alef,
# dotless yeh as yeh, teh marbuta as heh; tatweel and the eight harakat
# (fathatan to sukun) deleted.
_ARABIC_NORMALIZER = str.maketrans(
    {
        "\u0622": "\u0627",
        "\u0623": "\u0627",
        "\u0625": "\u0627",
        "\u0649": "\u064a",
        "\u0629": "\u0647",
        # tatweel, fathatan, dammatan, kasratan, fatha, damma, kasra,
        # shadda, sukun
        **dict.fromkeys("\u0640\u064b\u064c\u064d\u064e\u064f\u0650\u0651\u0652"),
    }
)

# ArabicStemmer (Larkey's light10): the prefixes, the first that matches
# stripped, then each suffix in turn.
_ARABIC_PREFIXES = (
    "ال",  # al-
    "وال",  # wal-
    "بال",  # bal-
    "كال",  # kal-
    "فال",  # fal-
    "لل",  # lil-
    "و",  # wa-
)
_ARABIC_SUFFIXES = (
    "ها",  # -ha
    "ان",  # -an
    "ات",  # -at
    "ون",  # -wn
    "ين",  # -yn
    "يه",  # -yh
    "ية",  # -yp
    "ه",  # -h
    "ة",  # -p
    "ي",  # -y
)


def normalize_arabic_token(token: str) -> str:
    """``ArabicNormalizer.normalize``."""
    return token.translate(_ARABIC_NORMALIZER)


def lucene_arabic_stem(token: str) -> str:
    """``ArabicStemmer.stem``: a one-letter prefix leaves three letters at
    least, a longer one two, as every suffix does."""
    for prefix in _ARABIC_PREFIXES:
        shortest = 4 if len(prefix) == 1 else len(prefix) + 2
        if len(token) >= shortest and token.startswith(prefix):
            token = token[len(prefix) :]
            break
    for suffix in _ARABIC_SUFFIXES:
        if len(token) >= len(suffix) + 2 and token.endswith(suffix):
            token = token[: -len(suffix)]
    return token


# PersianNormalizer: farsi yeh and yeh barree as yeh, keheh as kaf, heh
# with yeh above and heh goal as heh, hamza above deleted.
_PERSIAN_NORMALIZER = str.maketrans(
    {
        "\u06cc": "\u064a",
        "\u06d2": "\u064a",
        "\u06a9": "\u0643",
        "\u06c0": "\u0647",
        "\u06c1": "\u0647",
        "\u0654": None,
    }
)


def persian_char_filter(text: str) -> str:
    """``PersianCharFilter``: a zero-width non-joiner is a space, so the
    parts of a word it joins are tokens of their own."""
    return text.replace("\u200c", " ")


def normalize_persian_token(token: str) -> str:
    """``ArabicNormalizer`` then ``PersianNormalizer``, as the Persian
    analyzer chains them."""
    return normalize_arabic_token(token).translate(_PERSIAN_NORMALIZER)


_VIRAMA = "\u094d"
# HindiNormalizer: the characters it deletes (nukta, ZWJ, ZWNJ, virama) and
# the ones it folds. The dead "n" (na + virama) becomes the anusvara first.
_HINDI_DELETED = frozenset("\u093c\u200d\u200c" + _VIRAMA)
_HINDI_FOLDS = {
    # candrabindu -> bindu
    "\u0901": "\u0902",
    # nukta forms
    "\u0929": "\u0928",
    "\u0931": "\u0930",
    "\u0934": "\u0933",
    "\u0958": "\u0915",
    "\u0959": "\u0916",
    "\u095a": "\u0917",
    "\u095b": "\u091c",
    "\u095c": "\u0921",
    "\u095d": "\u0922",
    "\u095e": "\u092b",
    "\u095f": "\u092f",
    # chandra/short -> replace
    "\u0945": "\u0947",
    "\u0946": "\u0947",
    "\u0949": "\u094b",
    "\u094a": "\u094b",
    "\u090d": "\u090f",
    "\u090e": "\u090f",
    "\u0911": "\u0913",
    "\u0912": "\u0913",
    "\u0972": "\u0905",
    # long -> short independent vowels
    "\u0906": "\u0905",
    "\u0908": "\u0907",
    "\u090a": "\u0909",
    "\u0960": "\u090b",
    "\u0961": "\u090c",
    "\u0910": "\u090f",
    "\u0914": "\u0913",
    # long -> short dependent vowels
    "\u0940": "\u093f",
    "\u0942": "\u0941",
    "\u0944": "\u0943",
    "\u0963": "\u0962",
    "\u0948": "\u0947",
    "\u094c": "\u094b",
}


def lucene_hindi_normalize(token: str) -> str:
    """``HindiNormalizer.normalize``: "चन्द्रमा" and "चंद्रमा" are both
    "चंदरमा"."""
    out: list[str] = []
    i, n = 0, len(token)
    while i < n:
        ch = token[i]
        if ch == "\u0928" and i + 1 < n and token[i + 1] == _VIRAMA:
            out.append("\u0902")
            i += 2
            continue
        if ch not in _HINDI_DELETED:
            out.append(_HINDI_FOLDS.get(ch, ch))
        i += 1
    return "".join(out)


# HindiStemmer (Ananthakrishnan and Rao's light stemmer): the longest group
# of suffixes first, each group for tokens longer than its length plus one.
_HINDI_SUFFIXES: tuple[tuple[int, tuple[str, ...]], ...] = (
    (6, ("ाएंगी", "ाएंगे", "ाऊंगी", "ाऊंगा", "ाइयाँ", "ाइयों", "ाइयां")),
    (
        5,
        (
            "ाएगी",
            "ाएगा",
            "ाओगी",
            "ाओगे",
            "एंगी",
            "ेंगी",
            "एंगे",
            "ेंगे",
            "ूंगी",
            "ूंगा",
            "ातीं",
            "नाओं",
            "नाएं",
            "ताओं",
            "ताएं",
            "ियाँ",
            "ियों",
            "ियां",
        ),
    ),
    (
        4,
        (
            "ाकर",
            "ाइए",
            "ाईं",
            "ाया",
            "ेगी",
            "ेगा",
            "ोगी",
            "ोगे",
            "ाने",
            "ाना",
            "ाते",
            "ाती",
            "ाता",
            "तीं",
            "ाओं",
            "ाएं",
            "ुओं",
            "ुएं",
            "ुआं",
        ),
    ),
    (
        3,
        (
            "कर",
            "ाओ",
            "िए",
            "ाई",
            "ाए",
            "ने",
            "नी",
            "ना",
            "ते",
            "ीं",
            "ती",
            "ता",
            "ाँ",
            "ां",
            "ों",
            "ें",
        ),
    ),
    (2, ("ो", "े", "ू", "ु", "ी", "ि", "ा")),
)


def lucene_hindi_stem(token: str) -> str:
    """``HindiStemmer.stem``: the first group whose length bound the token
    passes and one of whose suffixes it ends with loses that suffix."""
    for longer_than, suffixes in _HINDI_SUFFIXES:
        if len(token) > longer_than:
            for suffix in suffixes:
                if token.endswith(suffix):
                    return token[: -len(suffix)]
    return token


def decimal_digits(token: str) -> str:
    """``DecimalDigitFilter``: every decimal digit (Arabic-Indic,
    Devanagari, ...) as its ASCII digit."""
    if token.isascii():
        return token
    return "".join(
        str(unicodedata.decimal(ch)) if ch.isdecimal() else ch for ch in token
    )
