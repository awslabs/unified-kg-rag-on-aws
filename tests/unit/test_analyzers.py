# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Analyzers of the embedded search engine (``adapters.local.search_engine``)."""

from __future__ import annotations

import logging
import os
import random
import re
import sys

import pytest

from tests.fixtures.lucene_analyze import OPENSEARCH_TOKENS
from unified_kg_rag.adapters.local.search_engine import analyzers
from unified_kg_rag.adapters.local.search_engine.analyzers import (
    analyzes_alike,
    english_analyzer,
    get_analyzer,
    register_analyzer,
    standard_analyzer,
)
from unified_kg_rag.adapters.local.search_engine.lucene_filters import (
    persian_char_filter,
)
from unified_kg_rag.domain.models.config import DEFAULT_LANGUAGE_ANALYZERS
from unified_kg_rag.shared import logging as shared_logging
from unified_kg_rag.shared.utils.scripts import is_dense_script_char

pytestmark = pytest.mark.unit


def test_korean_runs_become_overlapping_bigrams() -> None:
    assert standard_analyzer("홍길동으로부터") == [
        "홍길",
        "길동",
        "동으",
        "으로",
        "로부",
        "부터",
    ]
    # So a word matches inside a longer run: every bigram of the query is
    # one of the document's.
    assert set(standard_analyzer("홍길동")) <= set(standard_analyzer("홍길동으로부터"))


def test_japanese_and_chinese_bigrams() -> None:
    assert standard_analyzer("東京都に住む") == ["東京", "京都", "都に", "に住", "住む"]
    assert standard_analyzer("カタカナ") == ["カタ", "タカ", "カナ"]
    assert standard_analyzer("北京大学") == ["北京", "京大", "大学"]
    assert standard_analyzer("佐々木は") == ["佐々", "々木", "木は"]
    assert standard_analyzer("二〇二四年") == ["二〇", "〇二", "二四", "四年"]


def test_single_dense_letter_is_a_unigram() -> None:
    assert standard_analyzer("2년 후") == ["2", "년", "후"]


def test_mixed_scripts_split_at_script_boundaries() -> None:
    assert standard_analyzer("Vendor가나다 ships 3 Widgets, 東京") == [
        "vendor",
        "가나",
        "나다",
        "ships",
        "3",
        "widgets",
        "東京",
    ]


@pytest.mark.parametrize("name", ["standard", "nori", "kuromoji", "smartcn"])
def test_cjk_analyzer_names_share_the_bigram_analyzer(name: str) -> None:
    assert get_analyzer(name) is standard_analyzer


# OpenSearch 2.19.7's ``cjk`` analyzer (``_analyze``, the compose file's
# image): the width fold and the English stop words its chain adds to the
# bigrams (ARCH B-4).
_OPENSEARCH_CJK = [
    ("ＡＢＣ ｄｅｆ １２３", ["abc", "def", "123"]),
    ("ｶﾀｶﾅ ｶﾞｷﾞ", ["カタ", "タカ", "カナ", "ガギ"]),
    ("the cat is a www s t thing", ["cat", "thing"]),
    ("Ｈｅｌｌｏ\u3000Ｗｏｒｌｄ！", ["hello", "world"]),
    ("①② ﬁle ㎏", ["ﬁle"]),  # no NFKC beyond the width fold
    ("to be or not", []),
    ("Ｔｈｅ ＴＨＥ The", []),
    ("an apple", ["an", "apple"]),  # "an" is not a CJK stop word
    ("café ｶﾌｪ", ["café", "カフ", "フェ"]),
    ("ｶﾟ", ["カ\u309a"]),  # no composed form: the combining mark stays
]


@pytest.mark.parametrize(("text", "tokens"), _OPENSEARCH_CJK)
def test_cjk_folds_width_and_drops_stop_words_as_opensearch(
    text: str, tokens: list[str]
) -> None:
    assert get_analyzer("cjk")(text) == tokens


def test_cjk_differs_from_opensearch_only_where_meant() -> None:
    # The intended difference: a Latin run beside a Hangul one splits from
    # it here (the bigrams stand in for morphology); OpenSearch keeps
    # "aws를" whole.
    assert get_analyzer("cjk")("ﾊﾟﾝ 한국어 ＡＷＳ를") == [
        "パン",
        "한국",
        "국어",
        "aws",
        "를",
    ]


@pytest.mark.parametrize("name", sorted(set(DEFAULT_LANGUAGE_ANALYZERS.values())))
def test_every_default_language_analyzer_is_known_without_a_warning(
    name: str, caplog: pytest.LogCaptureFixture
) -> None:
    # The embedded engine knows every default analyzer: no unknown-name
    # warning, and none falls back to standard by being unknown.
    with caplog.at_level(logging.WARNING):
        analyzer = get_analyzer(name)
    assert name in analyzers._ANALYZERS and analyzer is analyzers._ANALYZERS.get(name)
    assert "has no" not in caplog.text


def test_analyzes_alike_compares_the_registered_analyzers() -> None:
    assert analyzes_alike("standard", "nori")
    # cjk folds width and drops stop words: a field mapped with it
    # tokenizes otherwise.
    assert not analyzes_alike("standard", "cjk")
    assert analyzes_alike("standard", None)
    assert analyzes_alike("no-such-analyzer-y", "standard")
    assert not analyzes_alike("english", "standard")
    assert not analyzes_alike("german", "standard")


@pytest.mark.parametrize(
    ("name", "text", "query"),
    [
        ("german", "Die Lieferanten lieferten die Häuser", "Lieferant Haus"),
        ("french", "Les fournisseurs livrent les livraisons", "fournisseur livraison"),
        ("spanish", "Los proveedores entregaron", "proveedor"),
        ("italian", "I fornitori consegnano", "fornitore"),
        ("portuguese", "Os fornecedores entregaram", "fornecedor"),
        ("russian", "Поставщики доставили блоки", "поставщика блок"),
        # Lucene's light stemmers (OpenSearch's arabic and hindi) strip one
        # prefix and the suffixes: "المستودعات" and "المستودع" are one stem,
        # as are "आपूर्तिकर्ताओं" and "आपूर्तिकर्ता" (but not "الوحدات" and
        # "وحدة", which OpenSearch stems apart too: wa- is taken as a prefix).
        ("arabic", "سلّم المورّدون الطرود إلى المستودعات", "المستودع طرود"),
        ("hindi", "आपूर्तिकर्ताओं ने इकाइयाँ पहुँचाईं", "आपूर्तिकर्ता"),
    ],
)
def test_a_language_analyzer_stems_so_inflected_forms_match(
    name: str, text: str, query: str
) -> None:
    if name not in {"arabic", "hindi"}:
        pytest.importorskip("snowballstemmer")
    analyze = get_analyzer(name)
    # Non-empty: an analyzer that drops every stemmed word passes the subset.
    assert analyze(query)
    assert set(analyze(query)) <= set(analyze(text))
    # Standard keeps each form apart.
    assert not set(standard_analyzer(query)) <= set(standard_analyzer(text))


def test_arabic_drops_short_vowels_and_folds_alef_forms() -> None:
    arabic = get_analyzer("arabic")
    assert arabic("مُحَمَّد أحمد") == arabic("محمد احمد")
    assert arabic("ﻣﺤﻤﺪ") == arabic("محمد")  # presentation forms


@pytest.mark.parametrize("prefix", ["و", "ب", "ك", "ف"])
def test_arabic_strips_a_conjunction_or_preposition_before_the_article(
    prefix: str,
) -> None:
    # Lucene's ArabicStemmer (OpenSearch's arabic analyzer): "الأرض" (the
    # earth) finds "والأرض" (and the earth), "بالأرض" (by the earth), ...
    arabic = get_analyzer("arabic")
    assert arabic(f"{prefix}الأرض") == arabic("الأرض") == arabic("أرض") == ["ارض"]
    # "لل" (for the) too; a short word keeps its letters.
    assert arabic("للأرض") == ["ارض"]
    assert arabic("ولد") == ["ولد"]


def test_hindi_folds_the_nasal_half_letter_and_the_nukta() -> None:
    # Lucene's HindiNormalizer: "न्" before a consonant and the candrabindu
    # are the anusvara, a nukta is dropped, long vowels are short.
    hindi = get_analyzer("hindi")
    assert hindi("चन्द्रमा") == hindi("चंद्रमा")
    assert hindi("पहुँच") == hindi("पहुंच")
    assert hindi("ज़मीन") == hindi("जमीन")
    assert hindi("१२३") == ["123"]


def test_persian_splits_at_the_zero_width_non_joiner() -> None:
    # Lucene's PersianCharFilter, then the Arabic and Persian normalizers:
    # "کتاب‌ها" (the books) holds "کتاب" (book), Farsi yeh and keheh are
    # yeh and kaf.
    persian = get_analyzer("persian")
    assert persian("کتاب‌ها") == ["كتاب", "ها"]
    assert persian("کتاب") == persian("كتاب")
    assert persian("ی") == persian("ي")


def test_a_stemming_analyzer_without_snowballstemmer_does_not_stem(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setitem(sys.modules, "snowballstemmer", None)  # import fails
    monkeypatch.setattr(shared_logging, "_warned_once", set())
    analyzers._snowball_stem.cache_clear()
    try:
        with caplog.at_level(logging.WARNING):
            assert get_analyzer("german")("Die Häuser") == ["die", "häuser"]
            get_analyzer("german")("Häuser")
        assert caplog.text.count("'german' analyzer does not stem") == 1
    finally:
        analyzers._snowball_stem.cache_clear()


def test_thai_runs_become_bigrams_only_under_the_thai_analyzer() -> None:
    text = "ส่งมอบคลังสินค้า Acme"
    assert standard_analyzer(text) == ["ส่งมอบคลังสินค้า", "acme"]
    thai = get_analyzer("thai")(text)
    assert thai[-1] == "acme" and len(thai) > 3
    # A word inside the run matches.
    assert set(get_analyzer("thai")("คลังสินค้า")) <= set(thai)


def test_unknown_analyzer_falls_back_to_standard_and_warns_once(
    caplog: pytest.LogCaptureFixture,
) -> None:
    with caplog.at_level(logging.WARNING):
        assert get_analyzer("no-such-analyzer-x") is standard_analyzer
        assert get_analyzer("no-such-analyzer-x") is standard_analyzer
    assert caplog.text.count("no-such-analyzer-x") == 1


def test_each_unknown_analyzer_warns_once(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    # One warning per analyzer name, not one for the first unknown name.
    monkeypatch.setattr(shared_logging, "_warned_once", set())
    with caplog.at_level(logging.WARNING):
        for name in ("no-such-analyzer-y", "no-such-analyzer-z", "no-such-analyzer-y"):
            assert get_analyzer(name) is standard_analyzer
    assert caplog.text.count("no-such-analyzer-y") == 1
    assert caplog.text.count("no-such-analyzer-z") == 1


def test_register_analyzer_adds_a_name(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        analyzers._ANALYZERS, "entries", dict(analyzers._ANALYZERS.entries)
    )

    @register_analyzer("whitespace")
    def whitespace(text: str) -> list[str]:
        return text.split()

    assert get_analyzer("whitespace")("A b") == ["A", "b"]


def test_english_strips_possessives_and_stop_words_and_stems() -> None:
    pytest.importorskip("snowballstemmer")
    assert english_analyzer("The Vendor's suppliers are shipping widgets") == [
        "vendor",
        "supplier",
        "ship",
        "widget",
    ]
    # Dense-script text still becomes bigrams.
    assert english_analyzer("supplies 공급계약") == ["suppli", "공급", "급계", "계약"]


def test_english_stop_words_are_lucenes() -> None:
    # OpenSearch's ``english`` analyzer drops exactly these (``_english_``).
    assert len(analyzers.ENGLISH_STOP_WORDS) == 33
    assert {"the", "a", "is", "with", "their"} <= analyzers.ENGLISH_STOP_WORDS
    pytest.importorskip("snowballstemmer")
    assert english_analyzer("interest bill amount") == ["interest", "bill", "amount"]
    assert english_analyzer("fire system") == ["fire", "system"]
    assert english_analyzer("computer name detail") == ["comput", "name", "detail"]


def test_english_without_snowballstemmer_does_not_stem(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setitem(sys.modules, "snowballstemmer", None)  # import fails
    monkeypatch.setattr(shared_logging, "_warned_once", set())
    analyzers._porter_stem.cache_clear()
    try:
        with caplog.at_level(logging.WARNING):
            assert english_analyzer("The vendors are shipping") == [
                "vendors",
                "shipping",
            ]
            english_analyzer("again")
        assert caplog.text.count("snowballstemmer is not installed") == 1
    finally:
        analyzers._porter_stem.cache_clear()


def _per_character_tokens(text: str) -> list[str]:
    """The ``standard`` tokens by a per-character script test (reference)."""
    tokens: list[str] = []
    for word in re.findall(r"\w+", text.lower()):
        start = 0
        for i in range(1, len(word) + 1):
            if i == len(word) or is_dense_script_char(word[i]) != is_dense_script_char(
                word[start]
            ):
                run = word[start:i]
                if is_dense_script_char(run[0]):
                    tokens.extend(
                        [run]
                        if len(run) == 1
                        else [run[i : i + 2] for i in range(len(run) - 1)]
                    )
                else:
                    tokens.append(run)
                start = i
    return tokens


def test_dense_run_split_matches_a_per_character_scan() -> None:
    rng = random.Random(3)
    words = [
        "Vendor",
        "ships",
        "3",
        "홍길동으로부터",
        "AI기반",
        "東京都に住む",
        "カタカナx",
        "北京大学",
        "2년",
        "x東y",
        "가",
        "ㄱㄴ",
        "\U00020000\U00020001b",
        "été",
        "under_score",
    ]
    for _ in range(500):
        text = " ".join(rng.choices(words, k=rng.randint(1, 12)))
        assert standard_analyzer(text) == _per_character_tokens(text)


def _split_every_word(text: str, word_filter) -> list[str]:
    """``analyzers._tokens`` splitting every word at dense-script runs."""
    tokens: list[str] = []
    text = text.replace("\u0130", "i").replace("\u03a3", "\u03c3").lower()
    astral = analyzers._ASTRAL.search(text) is not None
    for word in analyzers._word_pattern(astral).findall(text):
        for i, run in enumerate(analyzers._dense_run(astral).split(word)):
            if i % 2:
                tokens.extend(analyzers._bigrams(analyzers._NOT_DENSE.sub("", run)))
            elif run and (kept := word_filter(run)) is not None:
                tokens.append(kept)
    return tokens


def test_ascii_words_tokenize_as_split_words(monkeypatch: pytest.MonkeyPatch) -> None:
    rng = random.Random(5)
    words = [
        "The",
        "Vendor's",
        "shipped",
        "u.s.a",
        "1,000.50",
        "under_score",
        "_x",
        "don't",
        "İstanbul",
        "ΣΟΦΙΑ",
        "홍길동으로부터",
        "AI기반",
        "x東y",
        "été",
        "\U00020000b",
        "Q3-2024",
    ]
    texts = [" ".join(rng.choices(words, k=rng.randint(1, 10))) for _ in range(300)]

    def drop_the(word: str) -> str | None:
        return None if word == "the" else word

    expected = [_split_every_word(text, drop_the) for text in texts]
    assert [analyzers._tokens(text, drop_the) for text in texts] == expected
    english = [english_analyzer(text) for text in texts]

    # An ASCII word has no dense-script letter, so it is not split at all
    # (which halves the time of analyzing English text).
    dense_run = analyzers._dense_run

    class _AsciiUnsplit:
        def __init__(self, astral: bool) -> None:
            self.pattern = dense_run(astral)

        def split(self, word: str) -> list[str]:
            assert not word.isascii(), word
            return self.pattern.split(word)

    monkeypatch.setattr(analyzers, "_dense_run", _AsciiUnsplit)
    assert [analyzers._tokens(text, drop_the) for text in texts] == expected
    assert [english_analyzer(text) for text in texts] == english


def test_english_stems_each_distinct_word_once(monkeypatch: pytest.MonkeyPatch) -> None:
    snowballstemmer = pytest.importorskip("snowballstemmer")
    calls: list[str] = []
    real = snowballstemmer.stemmer

    def counting(name: str) -> object:
        stemmer = real(name)

        class Counting:
            def stemWord(self, word: str) -> str:  # noqa: N802
                calls.append(word)
                return str(stemmer.stemWord(word))

        return Counting()

    monkeypatch.setattr(snowballstemmer, "stemmer", counting)
    analyzers._porter_stem.cache_clear()
    try:
        assert english_analyzer("shipping widgets shipping widgets") == [
            "ship",
            "widget",
            "ship",
            "widget",
        ]
        assert sorted(calls) == ["shipping", "widgets"]
    finally:
        analyzers._porter_stem.cache_clear()


# Synthetic Arabic, Persian and Hindi text (the parity corpus of
# tests/integration/test_store_parity.py): prefixes before the article,
# plural suffixes, harakat and alef forms, a zero-width non-joiner, a nasal
# half-letter, a nukta and native digits.
_LUCENE_PORT_TEXT = {
    "arabic": (
        "والأرض بالقمر كالكوكب فالسفينة للمستودع وَلَدٌ المستودعات الموردون "
        "مُحَمَّد إبراهيم آمنة مستشفى الفاتورة شحنات ١٢٣ ولد ﻣﺤﻤﺪ"
    ),
    "persian": "کتاب‌ها می‌خواهم یک کتاب نوشته‌ام ۱۲۳ خانه‌ای کوچک ڪتابخانه",
    "hindi": (
        "चन्द्रमा चंद्रमा पहुँचाईं ज़मीन आपूर्तिकर्ताओं गोदामों किताबें १२३ "
        "अनुबन्ध अनुबंध जहाज़ पृथ्वी लड़कियाँ खाएंगे"
    ),
}
_LUCENE_PORT_WORD = {
    "arabic": analyzers._arabic_word,
    "persian": analyzers._persian_word,
    "hindi": analyzers._hindi_word,
}


@pytest.mark.parametrize("name", sorted(_LUCENE_PORT_TEXT))
def test_a_lucene_port_analyzer_caches_without_changing_a_token(name: str) -> None:
    # The cached word filter makes the tokens the filters make word by word,
    # on a cold and on a warm cache.
    word = _LUCENE_PORT_WORD[name]
    text = _LUCENE_PORT_TEXT[name]
    if name != "hindi":
        text_filtered = analyzers._arabic_presentation_forms(text)
    if name == "persian":
        text_filtered = persian_char_filter(text_filtered)
    expected = analyzers._tokens(
        text if name == "hindi" else text_filtered, word.__wrapped__
    )
    assert len(expected) > 10
    word.cache_clear()
    assert get_analyzer(name)(text) == expected
    assert get_analyzer(name)(text) == expected


@pytest.mark.parametrize(
    ("name", "filter_name", "word"),
    [
        ("arabic", "lucene_arabic_stem", "المستودعات"),
        ("persian", "normalize_persian_token", "کتاب"),
        ("hindi", "lucene_hindi_stem", "आपूर्तिकर्ताओं"),
    ],
)
def test_a_lucene_port_analyzer_filters_each_distinct_word_once(
    monkeypatch: pytest.MonkeyPatch, name: str, filter_name: str, word: str
) -> None:
    calls: list[str] = []
    real = getattr(analyzers, filter_name)

    def counting(token: str) -> str:
        calls.append(token)
        return str(real(token))

    monkeypatch.setattr(analyzers, filter_name, counting)
    _LUCENE_PORT_WORD[name].cache_clear()
    try:
        tokens = get_analyzer(name)(" ".join([word] * 50))
    finally:
        _LUCENE_PORT_WORD[name].cache_clear()
    assert len(tokens) == 50 and len(set(tokens)) == 1
    assert len(calls) == 1


_ZWNJ = "\u200c"


@pytest.mark.parametrize("name", sorted(OPENSEARCH_TOKENS))
def test_a_lucene_port_analyzer_makes_opensearch_s_tokens(name: str) -> None:
    # Every rule boundary of the port (tests/fixtures/lucene_analyze.py):
    # the tokens OpenSearch's analyzer made for each word. A word a
    # zero-width non-joiner splits keeps the parts OpenSearch drops as stop
    # words (the embedded analyzers keep stop words): OpenSearch's tokens are
    # its tokens, in order.
    analyze = get_analyzer(name)
    for word, expected in OPENSEARCH_TOKENS[name]:
        ours = analyze(word)
        if _ZWNJ in word:
            remaining = iter(ours)
            assert all(token in remaining for token in expected), (word, ours)
        else:
            assert tuple(ours) == expected, word


@pytest.mark.local_stores
@pytest.mark.parametrize("name", sorted(OPENSEARCH_TOKENS))
def test_the_recorded_lucene_tokens_are_opensearch_s(name: str) -> None:
    # The fixture still holds what the docker/compose.local.yaml OpenSearch
    # makes of each word.
    from opensearchpy import OpenSearch

    port = int(os.getenv("LOCAL_STORES_OPENSEARCH_PORT", "9200"))
    client = OpenSearch(hosts=[{"host": "127.0.0.1", "port": port}])
    try:
        for word, expected in OPENSEARCH_TOKENS[name]:
            response = client.indices.analyze(body={"analyzer": name, "text": word})
            assert tuple(token["token"] for token in response["tokens"]) == expected
    finally:
        client.close()


def test_in_word_punctuation_joins_like_opensearch() -> None:
    # OpenSearch 2.13's _analyze output for the same text.
    assert standard_analyzer("don't 1,000.50 U.S.A. e-mail a:b 12:30 3.2.1(a)") == [
        "don't",
        "1,000.50",
        "u.s.a",
        "e",
        "mail",
        "a:b",
        "12",
        "30",
        "3.2.1",
        "a",
    ]
    # Not across a letter-digit boundary, nor into a dense-script run.
    assert standard_analyzer("a1.b 1.a 가.나") == ["a1", "b", "1", "a", "가", "나"]


# OpenSearch 2.13's _analyze output (standard analyzer) for the same text.
_OPENSEARCH_TOKENS = {
    # Combining marks stay in their word (Python's \w has none of them).
    "हिन्दी भाषा में अनुबंध": ["हिन्दी", "भाषा", "में", "अनुबंध"],
    "বাংলা ভাষায় চুক্তি": ["বাংলা", "ভাষায়", "চুক্তি"],
    "தமிழ் ஒப்பந்தம்": ["தமிழ்", "ஒப்பந்தம்"],
    "العَرَبِيَّة الْعَقْد": ["العَرَبِيَّة", "الْعَقْد"],
    "עִבְרִית חוֹזֶה": ["עִבְרִית", "חוֹזֶה"],
    "café résumé": ["café", "résumé"],
    "́abc x ́ y": ["abc", "x", "y"],
    # Spaceless scripts: a whole run, apart from other scripts and digits.
    "ภาษาไทย สัญญาที่ลงนาม": ["ภาษาไทย", "สัญญาที่ลงนาม"],
    "မြန်မာဘာသာ ខ្មែរ": ["မြန်မာဘာသာ", "ខ្មែរ"],
    "ไทยabc ไทย๑๒ a_ไทย ไทย_ไทย": [
        "ไทย",
        "abc",
        "ไทย",
        "๑๒",
        "a_",
        "ไทย",
        "ไทย",
        "ไทย",
    ],
    # In-word punctuation of other scripts and widths.
    "a：b a‧b ab︓cd ١٬٠٠٠ 12؍34 a٬b": [
        "a：b",
        "a‧b",
        "ab︓cd",
        "١٬٠٠٠",
        "12؍34",
        "a",
        "b",
    ],
    "צה\"ל ג'ורג' ab\"cd": ['צה"ל', "ג'ורג'", "ab", "cd"],
    # Format characters join, but a zero width space separates; a connector
    # (or a narrow no-break space) joins but is no word on its own.
    "co­op a‍b a​b 1 000 _a_ __ foo‿bar": [
        "co­op",
        "a‍b",
        "a",
        "b",
        "1 000",
        "_a_",
        "foo‿bar",
    ],
    # Symbols are no word characters, but symbols that are letters are.
    "x² H₂O ½ ① Ⓐb": ["x", "h", "o", "ⓐb"],
    # The Arabic decimal separator is a digit, the Hebrew geresh a letter.
    "١٢٣٫٤٥ ۳٫۵ ג׳ורג׳": ["١٢٣٫٤٥", "۳٫۵", "ג׳ורג׳"],
    # Lowercased per character: "İ" -> "i", a final "Σ" -> "σ".
    "İstanbul ΟΔΟΣ": ["istanbul", "οδοσ"],
    # In-word punctuation needs a letter after the marks that follow it.
    "क:̪ a:́b": ["क", "a:́b"],
}


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        # Marks and format characters after a dense letter stay out of the
        # bigrams, and no token is a lone mark, format character or connector.
        ("한국어\u200c abc", ["한국", "국어", "abc"]),
        ("漢字\u0301", ["漢字"]),
        ("日本\xad語", ["日本", "本語"]),
        ("葛\U000e0100城市", ["葛城", "城市"]),
        ("漢\ufe00字 가\u0301나", ["漢字", "가나"]),
        ("한_x 日‿本 한\u200dabc", ["한", "x", "日", "本", "한", "abc"]),
    ],
)
def test_marks_after_dense_letters_are_no_token(text: str, expected: list[str]) -> None:
    assert standard_analyzer(text) == expected
    assert english_analyzer(text) == expected


@pytest.mark.parametrize("text", list(_OPENSEARCH_TOKENS))
def test_words_split_like_opensearch_in_every_script(text: str) -> None:
    assert standard_analyzer(text) == _OPENSEARCH_TOKENS[text]


def test_text_beyond_the_basic_multilingual_plane_splits_the_same() -> None:
    # Such text takes the slower pattern with the ranges above U+FFFF.
    for text, expected in _OPENSEARCH_TOKENS.items():
        assert standard_analyzer(f"{text} 𝐀b \U00020000") == [
            *expected,
            "𝐀b",
            "\U00020000",
        ]
    assert standard_analyzer("a\U000e0100b 🄰b 𑄃𑄨") == ["a\U000e0100b", "🄰b", "𑄃𑄨"]


def test_english_possessives_and_short_words_like_opensearch() -> None:
    pytest.importorskip("snowballstemmer")
    # A possessive is stripped from a token's end, not from the text; a word
    # of one or two letters is not stemmed (snowball: "us" -> "u", "s" -> "").
    assert english_analyzer("pant-'s Exc.'s o’neil’s x＇s S&P500 us os Ds") == [
        "pant",
        "s",
        "exc",
        "s",
        "o’neil",
        "x",
        "s",
        "p500",
        "us",
        "os",
        "ds",
    ]


@pytest.mark.parametrize(
    ("word", "stem"),
    [
        # Lucene's PorterStemmer, as OpenSearch's porter_stem filter answers.
        ("apology", "apolog"),
        ("apologies", "apolog"),
        ("theology", "theologi"),  # m("the") = 0
        ("possibly", "possibl"),
        ("contractibly", "contract"),
        ("ignobly", "ignobl"),
        ("trekking", "trek"),
        ("yakked", "yak"),
        ("specced", "spec"),
        ("revving", "rev"),
        # Where steps 3 to 5 leave "-bli" or "-logi", Lucene keeps it.
        ("bubbliness", "bubbli"),
        ("killogie", "killogi"),
        ("humblie", "humbli"),
        # Snowball and Lucene agree.
        ("running", "run"),
        ("ponies", "poni"),
        ("agreed", "agre"),
        ("hopping", "hop"),
        ("sizing", "size"),
    ],
)
def test_english_stems_like_lucene(word: str, stem: str) -> None:
    pytest.importorskip("snowballstemmer")
    assert english_analyzer(word) == [stem]
