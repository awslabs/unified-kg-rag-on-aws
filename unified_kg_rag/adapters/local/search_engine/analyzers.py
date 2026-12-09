# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Text analyzers of the embedded search engine, by OpenSearch analyzer name.

A text field's mapping names its analyzer (``OpenSearchIndexer`` picks it from
``indexing.opensearch.language_analyzers`` / ``default_analyzer``); the engine
looks the name up here and analyzes both the indexed text and the query text
with it. Approximations of the OpenSearch analyzers of the same names:

- ``standard``: Unicode word split as OpenSearch's tokenizer does it (UAX
  #29): a word keeps its combining marks ("हिन्दी", a decomposed "café"),
  in-word punctuation joins ("don't", "u.s.a", "1,000.50", "a：b"), and a run
  of Thai, Lao, Myanmar or Khmer stays whole (neither engine segments it).
  Then lowercase each character, as Lucene does ("İ" -> "i"). Unlike
  OpenSearch it drops emoji (OpenSearch keeps one as a token), as both drop
  other symbols ("²", "½"). A run of Hangul, Han or Kana letters becomes
  overlapping character bigrams ("홍길동으로부터" -> "홍길", "길동", "동으",
  ...), and a single such letter a unigram, so a word matches inside a
  longer run without a morphological dictionary; marks and format
  characters in the run are left out of them.
  (OpenSearch's ``standard`` keeps a Hangul run as one token; the bigrams are
  deliberate.)
- ``cjk``: ``standard`` after OpenSearch's ``cjk_width`` fold (fullwidth
  ASCII to ASCII, halfwidth Katakana to fullwidth) and without its English
  stop words (Lucene's CJK set). ``cjk_script_split`` (the indexer's custom
  one, ``adapters/storage/opensearch_analysis``): the same fold, with the
  stop words kept.
  OpenSearch's ``cjk`` keeps Latin letters or digits joined to the Hangul
  written after them ("AWS를" is one token, ``aws를``); ``cjk_script_split``
  and ``nori`` split them, as this analyzer does.
- ``nori``, ``kuromoji`` and ``smartcn``: the same analyzer as ``standard``,
  as are ``bengali``, ``bulgarian``, ``galician``, ``latvian`` and ``sorani``
  (no Snowball stemmer: OpenSearch's stem, these do not).
  The bigrams stand in for their morphological analysis: recall on a
  word-in-compound query is comparable, ranking is not identical.
- ``german``, ``french``, ``spanish``, ``italian``, ``portuguese`` and
  ``russian`` (the default ``language_analyzers`` of those languages), and
  the other OpenSearch built-in language analyzers Snowball has a stemmer
  for (``dutch``, ``swedish``, ``turkish``, ...: the default of codes
  without a profile): ``standard`` with each word of three letters or more
  stemmed by Snowball's stemmer of the language (``snowballstemmer``, from
  the ``[local]`` extra; without it no stemming, with one warning), where
  OpenSearch stems with Lucene's light stemmers: an inflected query word
  matches its other forms, the stems are not identical. No stop words.
- ``arabic``, ``hindi`` and ``persian``: ``standard`` with Lucene's own
  filters of those analyzers, ported (``lucene_filters``): decimal digits,
  ``ArabicNormalizer`` and ``ArabicStemmer`` (the article and the
  conjunction or preposition before it: "والأرض" is "الأرض"),
  ``HindiNormalizer`` and ``HindiStemmer`` ("चन्द्रमा" is "चंद्रमा"),
  ``PersianCharFilter`` (a zero-width non-joiner splits a word) and the
  Arabic and Persian normalizers, so a word's stem is OpenSearch's; without
  the stop words and Hindi's ``IndicNormalizer``. ``arabic`` and
  ``persian`` also fold presentation forms (NFKC) and every optional mark.
- ``thai``: ``standard`` with each Thai (or other spaceless-script) run as
  overlapping character bigrams, standing in for OpenSearch's dictionary
  word segmentation as the bigrams do for Han, Hangul and Kana.
- ``english``: OpenSearch's chain — possessive strip ("'s" off a token's
  end), lowercase, Lucene's 33 English stop words (``_english_``) and Porter
  stemming as Lucene's ``PorterStemmer`` (``snowballstemmer``'s "porter" with
  Lucene's departures from it, from the ``[local]`` extra; without it the
  analyzer does not stem, with one warning). Words of one or two letters are
  not stemmed. Dense-script runs become bigrams as in ``standard``.

An unknown name falls back to ``standard`` with one warning per name. Register
another with ``@register_analyzer("name")``: an analyzer is a callable from a
text to its tokens, in order.
"""

from __future__ import annotations

import re
import threading
import unicodedata
from collections.abc import Callable
from functools import cache, lru_cache

from unified_kg_rag.adapters.local.search_engine.lucene_filters import (
    decimal_digits,
    lucene_arabic_stem,
    lucene_hindi_normalize,
    lucene_hindi_stem,
    normalize_arabic_token,
    normalize_persian_token,
    persian_char_filter,
)
from unified_kg_rag.shared import get_logger
from unified_kg_rag.shared.logging import warn_once
from unified_kg_rag.shared.registry import Registry
from unified_kg_rag.shared.utils.scripts import (
    DENSE_SCRIPT_LETTERS,
    SCRIPTS,
    SPACELESS_SCRIPT_LETTERS,
    Spacing,
    drop_optional_marks,
)

logger = get_logger(__name__)

Analyzer = Callable[[str], list[str]]

STANDARD = "standard"

# Under the one registry rule (``shared.registry``).
_ANALYZERS: Registry[Analyzer] = Registry("analyzer")

# Code point ranges by their part in a word under Unicode word boundaries
# (UAX #29, which OpenSearch's standard tokenizer follows), read from
# ``unicodedata`` on first use (about 0.1 s) so they follow the running
# Python's Unicode version.

# Symbols with the Alphabetic property (circled and squared Latin letters).
_ALPHABETIC_SYMBOLS = (
    (0x24B6, 0x24E9),
    (0x1F130, 0x1F149),
    (0x1F150, 0x1F169),
    (0x1F170, 0x1F189),
)
# Hebrew letters, which a ``"`` joins and a ``'`` may follow ("צה"ל", "ג'").
_HEBREW = (0x05D0, 0x05F2), (0xFB1D, 0xFB4F)
# Every assigned word character lies below U+40000 or in plane 14 (tags and
# variation selectors).
_SCANNED = ((0, 0x3FFFF), (0xE0000, 0xE0FFF))
# Punctuation that joins two letters ("u.s.a", "don't", "a:b") or two digits
# ("1,000.50"); either side may carry marks.
_MID_LETTER = ":\u00b7\u0387\u05f4\u2027\ufe13\ufe55\uff1a"
_MID_NUM = (
    ",;\u037e\u0589\u060c\u060d\u066c\u07f8\u2044\ufe10\ufe14\ufe50\ufe54\uff0c\uff1b"
)
_MID_NUM_LETTER = ".'\u2018\u2019\u2024\ufe52\uff07\uff0e"


def _class(ranges: list[tuple[int, int]]) -> str:
    """``ranges`` as the body of a regex character class."""
    return "".join(
        re.escape(chr(lo)) + ("" if lo == hi else "-" + re.escape(chr(hi)))
        for lo, hi in ranges
    )


@cache
def _word_ranges() -> dict[str, list[tuple[int, int]]]:
    """The code point ranges of each part a character plays in a word."""
    # Scripts written without spaces between words (line break class SA):
    # the tokenizer keeps a run of their letters and marks whole, apart from
    # adjacent letters of other scripts, without a dictionary.
    spaceless = {
        cp
        for script in SCRIPTS
        if script.spacing is Spacing.SPACELESS
        for lo, hi in script.ranges
        for cp in range(lo, hi + 1)
    }
    ranges: dict[str, list[tuple[int, int]]] = {
        role: [] for role in ("spaceless", "letter", "digit", "extend", "connector")
    }
    category = unicodedata.category
    for lo, hi in _SCANNED:
        for cp in range(lo, hi + 1):
            kind = category(chr(cp))
            if kind[0] in "LM" and cp in spaceless:
                role = "spaceless"
            elif kind[0] == "L" or kind == "Nl" or cp == 0x05F3:
                role = "letter"  # with the Hebrew geresh, a letter in UAX #29
            elif kind == "Nd" or cp == 0x066B:
                role = "digit"  # with the Arabic decimal separator ("٣٫٥")
            elif kind[0] == "M" or (kind == "Cf" and cp != 0x200B):
                role = "extend"  # a zero width space separates words
            elif kind == "Pc" or cp == 0x202F:
                role = "connector"
            else:
                continue
            spans = ranges[role]
            if spans and spans[-1][1] == cp - 1:
                spans[-1] = (spans[-1][0], cp)
            else:
                spans.append((cp, cp))
    ranges["letter"] = sorted(ranges["letter"] + list(_ALPHABETIC_SYMBOLS))
    return ranges


@cache
def _part(role: str, astral: bool) -> str:
    """The characters of ``role`` as the body of a regex character class;
    without ``astral``, of the Basic Multilingual Plane only."""
    limit = 0x10FFFF if astral else 0xFFFF
    return _class(
        [(lo, min(hi, limit)) for lo, hi in _word_ranges()[role] if lo <= limit]
    )


@cache
def _word_pattern(astral: bool) -> re.Pattern[str]:
    """A word: a run of letters, digits, marks, format characters and
    connectors (a connector-only run is no word) joined across in-word
    punctuation, or a whole run of a spaceless script. No other symbol (emoji, "²", "½") is
    part of a word.

    Without ``astral``, for text of the Basic Multilingual Plane only: the
    same matches, about four times faster (``re`` tries a character class's
    ranges above U+FFFF one by one).
    """
    spaceless, letter, digit, extend, connector = (
        _part(role, astral)
        for role in ("spaceless", "letter", "digit", "extend", "connector")
    )
    hebrew = _class(list(_HEBREW))
    character = f"[{letter}{digit}{extend}{connector}]"
    # A letter on both sides (a mark or format character counts as part of
    # the letter before it); Han, Hangul and Kana letters do not count.
    before_letter = f"(?<=[{letter}{extend}])(?<![{DENSE_SCRIPT_LETTERS}])"
    after_letter = f"(?=[{extend}]*[{letter}])(?![{extend}]*[{DENSE_SCRIPT_LETTERS}])"
    joint = (
        f"{before_letter}[{_MID_LETTER}{_MID_NUM_LETTER}]{after_letter}"
        f"|(?<=\\d)[{_MID_NUM}{_MID_NUM_LETTER}](?=\\d)"
        f'|(?<=[{hebrew}])"(?=[{hebrew}])'
    )
    return re.compile(
        f"[{connector}]*[{letter}{digit}]{character}*"
        f"(?:(?:{joint}){character}+|(?<=[{hebrew}])'{character}*)*"
        f"|[{spaceless}][{spaceless}{extend}]*"
    )


@cache
def _dense_run(astral: bool) -> re.Pattern[str]:
    """Splits a word into alternating other / dense-script runs (dense at
    odd indices) and the connectors that start the others ("漢_x"). A dense
    run keeps the marks and format characters after its letters, as
    OpenSearch keeps them in the letter's token."""
    dense, extend = DENSE_SCRIPT_LETTERS, _part("extend", astral)
    return re.compile(f"([{dense}][{dense}{extend}]*)[{_part('connector', astral)}]*")


_NOT_DENSE = re.compile(f"[^{DENSE_SCRIPT_LETTERS}]+")
_SPACELESS_START = re.compile(f"[{SPACELESS_SCRIPT_LETTERS}]")
_ASTRAL = re.compile("[\U00010000-\U0010ffff]")


def register_analyzer(*names: str) -> Callable[[Analyzer], Analyzer]:
    """Register ``analyzer`` under ``names`` (the one registry rule,
    ``shared.registry``: case-insensitive, a later registration replaces)."""
    for name in names:
        _ANALYZERS.check_name(name)

    def decorator(analyzer: Analyzer) -> Analyzer:
        for name in names:
            _ANALYZERS.register(name, analyzer)
        return analyzer

    return decorator


def get_analyzer(name: str | None) -> Analyzer:
    """The analyzer registered as ``name`` (``standard`` when none is)."""
    analyzer = _ANALYZERS.get(name or STANDARD)
    if analyzer is not None:
        return analyzer
    warn_once(
        logger,
        f"analyzer:{name}",
        "The embedded search engine has no '%s' analyzer; analyzing that "
        "field with 'standard' instead",
        name,
    )
    return _standard()


def analyzes_alike(first: str | None, second: str | None) -> bool:
    """Whether the analyzers named ``first`` and ``second`` are one analyzer
    here (``standard`` standing in for an unknown name, as in
    :func:`get_analyzer`), so a field mapped with either tokenizes alike."""
    standard = _standard()
    return (_ANALYZERS.get(first or STANDARD) or standard) is (
        _ANALYZERS.get(second or STANDARD) or standard
    )


def _standard() -> Analyzer:
    # Registered below, at import.
    return _ANALYZERS.entries[STANDARD]


def _bigrams(run: str) -> list[str]:
    if len(run) == 1:
        return [run]
    return [run[i : i + 2] for i in range(len(run) - 1)]


def _tokens(
    text: str,
    word_filter: Callable[[str], str | None],
    *,
    spaceless_bigrams: bool = False,
) -> list[str]:
    """Words of ``text`` lowercased (each kept by ``word_filter``, which may
    rewrite or drop it), dense-script runs as bigrams, and with
    ``spaceless_bigrams`` the runs of a spaceless script (Thai) too."""
    tokens: list[str] = []
    # Per character, as Lucene lowercases: "İ" -> "i" (``str.lower`` adds a
    # combining dot), "Σ" -> "σ" (``str.lower`` makes a final one "ς").
    text = text.replace("\u0130", "i").replace("\u03a3", "\u03c3").lower()
    astral = not text.isascii() and _ASTRAL.search(text) is not None
    for word in _word_pattern(astral).findall(text):
        if spaceless_bigrams and _SPACELESS_START.match(word):
            tokens.extend(_bigrams(word))
            continue
        if word.isascii():
            # No dense-script letter: the split would return the word whole.
            if (kept := word_filter(word)) is not None:
                tokens.append(kept)
            continue
        for i, run in enumerate(_dense_run(astral).split(word)):
            if i % 2:
                # The bigrams are of the letters, without the marks between.
                tokens.extend(_bigrams(_NOT_DENSE.sub("", run)))
            elif run and (kept := word_filter(run)) is not None:
                tokens.append(kept)
    return tokens


@register_analyzer(
    STANDARD,
    "nori",
    "kuromoji",
    "smartcn",
    # Built-in analyzers Snowball has no stemmer for: not stemmed here.
    "bengali",
    "bulgarian",
    "galician",
    "latvian",
    "sorani",
)
def standard_analyzer(text: str) -> list[str]:
    return _tokens(text, lambda word: word)


# Lucene's EnglishAnalyzer.ENGLISH_STOP_WORDS_SET, the ``_english_`` stop words
# of OpenSearch's ``english`` analyzer.
ENGLISH_STOP_WORDS = frozenset(
    "a an and are as at be but by for if in into is it no not of on or such "
    "that the their then there these they this to was will with".split()
)


# The stop words of OpenSearch's ``cjk`` analyzer (Lucene's CJKAnalyzer
# stopwords.txt): the ``_english_`` set without "an", with "s", "t" and
# "www", as OpenSearch 2.19's ``_analyze`` drops them.
CJK_STOP_WORDS = (ENGLISH_STOP_WORDS - {"an"}) | {"s", "t", "www"}

# What Lucene's ``cjk_width`` filter folds: the fullwidth ASCII variants
# (U+FF01-FF5E, to ASCII) and the halfwidth Katakana (U+FF65-FF9F, to
# fullwidth Kana, a voiced mark composed with its letter). NFKC of these
# ranges is that fold; of other text it is not (NFKC also turns "ﬁ" into
# "fi", which cjk keeps).
_CJK_WIDTH_VARIANTS = re.compile("[\uff01-\uff5e\uff65-\uff9f]+")


def cjk_width_fold(text: str) -> str:
    """``text`` with its fullwidth ASCII and halfwidth Katakana folded as
    OpenSearch's ``cjk_width`` filter folds them ("ＡＢＣ" -> "ABC",
    "ｶﾞ" -> "ガ")."""
    return _CJK_WIDTH_VARIANTS.sub(
        lambda match: unicodedata.normalize("NFKC", match.group()), text
    )


@register_analyzer("cjk")
def cjk_analyzer(text: str) -> list[str]:
    """``standard`` after OpenSearch's ``cjk`` chain: the width fold
    (:func:`cjk_width_fold`) and its English stop words
    (:data:`CJK_STOP_WORDS`)."""
    return _tokens(
        cjk_width_fold(text),
        lambda word: None if word in CJK_STOP_WORDS else word,
    )


@register_analyzer("cjk_script_split")
def cjk_script_split_analyzer(text: str) -> list[str]:
    """``standard`` after the width fold (:func:`cjk_width_fold`): the
    indexer's ``cjk_script_split`` folds width as ``cjk`` does but keeps the
    English stop words."""
    return standard_analyzer(cjk_width_fold(text))


@cache
def _porter_stem() -> Callable[[str], str] | None:
    try:
        import snowballstemmer
    except ImportError:
        warn_once(
            logger,
            "stemmer",
            "snowballstemmer is not installed, so the embedded search engine's "
            "'english' analyzer does not stem (install the [local] extra)",
        )
        return None
    stemmer = snowballstemmer.stemmer("porter")
    lock = threading.Lock()  # a stemmer object is not thread-safe

    # A corpus repeats its words: stem each distinct one once.
    @lru_cache(maxsize=1 << 16)
    def stem(word: str) -> str:
        with lock:
            result: str = stemmer.stemWord(word)
            # Lucene's PorterStemmer is Porter's own revision of the published
            # algorithm that snowball's "porter" implements. Where step 1 left
            # "-bli" or "-logi" (and steps 3 to 5 kept it), its step 2 also
            # turns "-bli" into "-ble" (then through steps 3 to 5) and "-logi"
            # into "-log"; its step 1b undoubles any final consonant but l, s
            # and z after dropping "-ed" or "-ing" (snowball: bb dd ff gg mm
            # nn pp rr tt only; steps 2 to 5 keep the doubled ones).
            base = result[:-1]
            if word.startswith(base) and word[len(base) :] in _STEP1_I_ENDINGS:
                if result.endswith("bli") and _has_measure(result[:-3]):
                    result = stemmer.stemWord(base + "e")
                elif result.endswith("logi") and _has_measure(result[:-4]):
                    result = base
            elif (
                word.startswith(result)
                and word[len(result) :] in ("ed", "eds", "ing", "ings")
                and result[-2:] in _UNDOUBLED
            ):
                result = stemmer.stemWord(base)
        return result

    return stem


# What a word ends in where Porter's step 1 leaves an "i" in its place
# ("possibly", "biologies", "bullied", ...).
_STEP1_I_ENDINGS = frozenset({"i", "y", "is", "ys", "ies", "ied", "yed", "ying"})
_UNDOUBLED = frozenset(c * 2 for c in "cghjkqvwx")


def _has_measure(stem: str) -> bool:
    """Porter's m(stem) > 0: a vowel followed by a consonant, where "y" is a
    vowel after a consonant."""
    seen_vowel = previous_consonant = False
    for ch in stem:
        consonant = ch not in "aeiou" and (ch != "y" or not previous_consonant)
        if consonant and seen_vowel:
            return True
        seen_vowel = seen_vowel or not consonant
        previous_consonant = consonant
    return False


# The possessive endings Lucene's EnglishPossessiveFilter strips from a token.
_POSSESSIVES = ("'s", "\u2019s", "\uff07s")


@register_analyzer("english")
def english_analyzer(text: str) -> list[str]:
    stem = _porter_stem()

    def keep(word: str) -> str | None:
        if word.endswith(_POSSESSIVES):
            word = word[:-2]
        if word in ENGLISH_STOP_WORDS:
            return None
        # Like Lucene's PorterStemmer, leave words of one or two letters.
        return stem(word) if stem is not None and len(word) > 2 else word

    return _tokens(text, keep)


@cache
def _snowball_stem(algorithm: str) -> Callable[[str], str] | None:
    """Snowball's stemmer ``algorithm`` ("german"), one word at a time;
    ``None`` (with one warning) without ``snowballstemmer``."""
    try:
        import snowballstemmer
    except ImportError:
        warn_once(
            logger,
            f"stemmer:{algorithm}",
            "snowballstemmer is not installed, so the embedded search engine's "
            "'%s' analyzer does not stem (install the [local] extra)",
            algorithm,
        )
        return None
    try:
        stemmer = snowballstemmer.stemmer(algorithm)
    except KeyError:
        warn_once(
            logger,
            f"stemmer:{algorithm}",
            "The installed snowballstemmer has no '%s' stemmer, so the embedded "
            "search engine's analyzer of that name does not stem",
            algorithm,
        )
        return None
    lock = threading.Lock()  # a stemmer object is not thread-safe

    @lru_cache(maxsize=1 << 16)
    def stem(word: str) -> str:
        with lock:
            result: str = stemmer.stemWord(word)
        return result

    return stem


def _stemming_analyzer(
    algorithm: str, normalize: Callable[[str], str] | None = None
) -> Analyzer:
    """``standard`` with each word stemmed by Snowball's ``algorithm``,
    after ``normalize`` (the text before tokenizing)."""

    def analyzer(text: str) -> list[str]:
        stem = _snowball_stem(algorithm)
        if normalize is not None:
            text = normalize(text)
        if stem is None:
            return _tokens(text, lambda word: word)
        return _tokens(text, lambda word: stem(word) if len(word) > 2 else word)

    return analyzer


for _language in (
    "german",
    "french",
    "spanish",
    "italian",
    "portuguese",
    "russian",
    # The built-in analyzers of codes without a profile
    # (``domain.languages.BUILT_IN_ANALYZERS``) Snowball has a stemmer for.
    "armenian",
    "basque",
    "catalan",
    "czech",
    "danish",
    "dutch",
    "estonian",
    "finnish",
    "greek",
    "hungarian",
    "indonesian",
    "irish",
    "lithuanian",
    "norwegian",
    "romanian",
    "swedish",
    "turkish",
):
    register_analyzer(_language)(_stemming_analyzer(_language))


def _arabic_presentation_forms(text: str) -> str:
    # NFKC folds the presentation forms (U+FB50-FDFF, U+FE70-FEFF) to the
    # letters and drop_optional_marks the Quranic marks and the superscript
    # alef beside the harakat ArabicNormalizer deletes: a search fold the
    # embedded engine always made.
    return drop_optional_marks(unicodedata.normalize("NFKC", text))


# The ported Lucene filters of a word, each distinct word once (a corpus
# repeats its words), as the stemmers above.
@lru_cache(maxsize=1 << 16)
def _arabic_word(word: str) -> str:
    return lucene_arabic_stem(normalize_arabic_token(decimal_digits(word)))


@lru_cache(maxsize=1 << 16)
def _persian_word(word: str) -> str:
    return normalize_persian_token(decimal_digits(word))


@lru_cache(maxsize=1 << 16)
def _hindi_word(word: str) -> str:
    return lucene_hindi_stem(lucene_hindi_normalize(decimal_digits(word)))


@register_analyzer("arabic")
def arabic_analyzer(text: str) -> list[str]:
    # Lucene's ArabicAnalyzer: decimal digits, ArabicNormalizer, ArabicStemmer
    # (lucene_filters), without its stop words.
    return _tokens(_arabic_presentation_forms(text), _arabic_word)


@register_analyzer("persian")
def persian_analyzer(text: str) -> list[str]:
    # Lucene's PersianAnalyzer: a zero-width non-joiner splits the word,
    # decimal digits, ArabicNormalizer and PersianNormalizer; no stemming,
    # and no stop words here.
    return _tokens(persian_char_filter(_arabic_presentation_forms(text)), _persian_word)


@register_analyzer("hindi")
def hindi_analyzer(text: str) -> list[str]:
    # Lucene's HindiAnalyzer: decimal digits, HindiNormalizer, HindiStemmer,
    # without its stop words or IndicNormalizer (lucene_filters).
    return _tokens(text, _hindi_word)


@register_analyzer("thai")
def thai_analyzer(text: str) -> list[str]:
    # OpenSearch's thai tokenizer segments words with a dictionary; the
    # bigrams of a run stand in for it, as for Han, Hangul and Kana.
    return _tokens(text, lambda word: word, spaceless_bigrams=True)
