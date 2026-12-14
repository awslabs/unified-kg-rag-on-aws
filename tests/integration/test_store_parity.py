# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Ranking parity of the embedded SQLite engine with a real OpenSearch.

The same synthetic corpus, embedded by ``HashingEmbeddingFactory``, goes into
the SQLite engine and the OpenSearch container of ``docker/compose.local.yaml``
through the unchanged ``OpenSearchIndexer``; the same queries then go through
the unchanged ``OpenSearchRetriever``. Lexical search (our BM25 against
Lucene's) must rank the same top 10 with scores within 5 %; hybrid search
(the retriever's min-max fusion of a lexical and a kNN search, exact kNN
against approximate) must rank the same top 10 with scores within 0.01.

The corpus is ASCII under the ``standard`` analyzer, which both engines
tokenize identically, and its words are at least three edits apart, so the
``fuzziness: AUTO`` that OpenSearch applies (and the embedded engine ignores)
expands no query term. A second, English corpus runs the lexical comparison
under the ``english`` analyzer: inflected forms, Lucene's stop words and words
other stop lists drop ("amount", "bill", "system"), with stems three edits
apart. Hybrid queries include common words that match far more documents
than the search returns: OpenSearch 2.13's own ``hybrid`` query normalized
such a lexical sub-query over a document outside its hits (the last-indexed
match), which the retriever's client-side fusion does not depend on.
Arabic and Hindi corpora run the lexical comparison under their language
analyzers, whose stems (Lucene's light stemmers, ported) conflate the same
inflected forms on both engines. Skipped unless
``LOCAL_STORES=1``.
"""

from __future__ import annotations

import random
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path

import pytest

from tests.fixtures.store_backends import StoreHarness, open_harness
from unified_kg_rag.adapters.local.search_engine.analyzers import get_analyzer
from unified_kg_rag.domain.models import (
    Config,
    Constants,
    RetrievalResult,
    RetrieverRole,
    SearchQuery,
    SearchType,
    TextUnit,
)
from unified_kg_rag.domain.retrieval.hybrid_normalization import combine_min_max

pytestmark = [
    pytest.mark.integration,
    pytest.mark.local_stores,
]

_TOP = 10
# Hits a hybrid search fetches (and each of its searches normalizes over).
_HYBRID_SIZE = 50


def _distance(a: str, b: str) -> int:
    previous = list(range(len(b) + 1))
    for i, ca in enumerate(a, start=1):
        current = [i]
        for j, cb in enumerate(b, start=1):
            current.append(
                min(previous[j] + 1, current[j - 1] + 1, previous[j - 1] + (ca != cb))
            )
        previous = current
    return previous[-1]


def _vocabulary(rng: random.Random, size: int) -> list[str]:
    words: list[str] = []
    while len(words) < size:
        word = "".join(rng.choice("bcdfghklmnprstvz") for _ in range(rng.randint(6, 8)))
        if all(_distance(word, other) >= 3 for other in words):
            words.append(word)
    return words


def _corpus() -> tuple[list[TextUnit], list[str], list[str]]:
    """Documents, queries of common words, and queries of mid-frequency words
    (each lexically matching at most ``_HYBRID_SIZE`` documents)."""
    rng = random.Random(91)
    words = _vocabulary(rng, 60)
    # Zipf-like word frequencies, so document frequencies (and idf) vary.
    weights = [1.0 / (rank + 1) for rank in range(len(words))]
    texts = [rng.choices(words, weights, k=rng.randint(4, 14)) for _ in range(150)]
    units = [
        TextUnit(id=f"d{i:03d}", text=" ".join(text)) for i, text in enumerate(texts)
    ]
    common = [" ".join(rng.sample(words[:30], k=rng.randint(1, 3))) for _ in range(12)]
    matching = {
        word: {i for i, text in enumerate(texts) if word in text} for word in words
    }
    mid = [word for word in words if 5 <= len(matching[word]) <= 25]
    pairs = [
        f"{a} {b}"
        for a, b in zip(mid, mid[1:], strict=False)
        if len(matching[a] | matching[b]) <= _HYBRID_SIZE
    ]
    return units, common, mid[:8] + pairs[:4]


# Inflected forms of one stem each, the stems at least three edits apart.
_ENGLISH_WORDS = [
    ["amount", "amounts"],
    ["bill", "bills", "billed"],
    ["interest", "interests"],
    ["system", "systems"],
    ["computer", "computers"],
    ["detail", "details", "detailed"],
    ["supply", "supplies", "supplied"],
    ["vendor", "vendors"],
    ["warehouse", "warehouses"],
    ["invoice", "invoices", "invoiced"],
    ["shipping", "shipped", "ships"],
    ["payment", "payments"],
    ["fire", "fires"],
    ["contract", "contracts"],
    ["delivery", "deliveries"],
    ["quarter", "quarters"],
]
# Lucene's stop words: dropped from documents and queries alike.
_STOP = ["the", "a", "of", "and", "is", "to", "with", "their"]


def _english_corpus() -> tuple[list[TextUnit], list[str]]:
    rng = random.Random(7)
    weights = [1.0 / (rank + 1) for rank in range(len(_ENGLISH_WORDS))]
    texts = []
    for _ in range(150):
        words = [
            rng.choice(forms)
            for forms in rng.choices(_ENGLISH_WORDS, weights, k=rng.randint(4, 12))
        ]
        texts.append(words + rng.sample(_STOP, k=3))
    units = [
        TextUnit(id=f"e{i:03d}", text=" ".join(rng.sample(text, k=len(text))))
        for i, text in enumerate(texts)
    ]
    queries = ["interest bill amount", "fire system", "computer name detail"] + [
        " ".join(
            [rng.choice(forms) for forms in rng.sample(_ENGLISH_WORDS, k=2)]
            + rng.sample(_STOP, k=1)
        )
        for _ in range(9)
    ]
    return units, queries


# Inflected forms of one stem each under Lucene's Arabic and Hindi light
# stemmers (a conjunction or preposition before the article, a plural or
# feminine suffix; a nasal half-letter, an oblique plural), the stems at
# least three edits apart; synthetic words, no stop words (the embedded
# language analyzers keep them, OpenSearch drops them).
_ARABIC_WORDS = [
    ["المستودع", "والمستودع", "بالمستودع", "المستودعات"],
    ["الطرود", "والطرود", "بالطرود"],
    ["الفاتورة", "والفاتورة", "فاتورة"],
    ["الشحنة", "والشحنة", "شحنات"],
    ["المورد", "والمورد", "الموردون"],
    ["القمر", "والقمر", "بالقمر"],
    ["الكوكب", "والكوكب", "كوكب"],
    ["السفينة", "والسفينة", "بالسفينة"],
]
_HINDI_WORDS = [
    ["आपूर्तिकर्ता", "आपूर्तिकर्ताओं"],
    ["चंद्रमा", "चन्द्रमा"],
    ["गोदाम", "गोदामों"],
    ["सामान", "सामानों"],
    ["जहाज़", "जहाज"],
    ["पृथ्वी", "पृथ्वी"],
    ["किताब", "किताबें"],
    ["अनुबंध", "अनुबन्ध"],
]


def _inflected_corpus(
    forms: list[list[str]], seed: int, prefix: str
) -> tuple[list[TextUnit], list[str]]:
    rng = random.Random(seed)
    weights = [1.0 / (rank + 1) for rank in range(len(forms))]
    units = [
        TextUnit(
            id=f"{prefix}{i:03d}",
            text=" ".join(
                rng.choice(word)
                for word in rng.choices(forms, weights, k=rng.randint(4, 12))
            ),
        )
        for i in range(120)
    ]
    queries = [word[0] for word in forms] + [
        " ".join(rng.choice(word) for word in rng.sample(forms, k=2)) for _ in range(6)
    ]
    return units, queries


def _analyzer(name: str) -> Callable[[Config], None]:
    def configure(config: Config) -> None:
        config.indexing.opensearch.language_analyzers = {}
        config.indexing.opensearch.default_analyzer = name

    return configure


@contextmanager
def _indexed_pair(
    tmp_path: Path, units: list[TextUnit], analyzer: str
) -> Iterator[tuple[StoreHarness, StoreHarness]]:
    sqlite = open_harness("sqlite", tmp_path)
    container = open_harness("container", tmp_path)
    pair = []
    try:
        for opened in (sqlite, container):
            harness = next(opened).derive(_analyzer(analyzer))
            harness.initialize()
            stats = harness.vector_indexer.index_text_units(units)
            assert stats.failed_items == 0, stats.errors
            pair.append(harness)
        yield pair[0], pair[1]
    finally:
        for opened in (sqlite, container):
            opened.close()


@pytest.fixture
def stores(tmp_path: Path) -> Iterator[tuple[StoreHarness, StoreHarness]]:
    units, _, _ = _corpus()
    with _indexed_pair(tmp_path, units, "standard") as pair:
        yield pair


def _search(
    h: StoreHarness, search_type: SearchType, queries: list[str], size: int = _TOP
) -> list[list[RetrievalResult]]:
    prefix = h.config.indexing.opensearch.text_units_index_prefix
    return h.retrieve(
        RetrieverRole.DOCUMENT,
        *(
            SearchQuery(
                query=text,
                search_type=search_type,
                index_prefixes=prefix,
                top_k=size,
                retrieval_multiplier=1,
            )
            for text in queries
        ),
    )


def _assert_same_lexical_ranking(
    sqlite: StoreHarness, container: StoreHarness, queries: list[str]
) -> None:
    for ours, theirs in zip(
        _search(sqlite, SearchType.LEXICAL, queries),
        _search(container, SearchType.LEXICAL, queries),
        strict=True,
    ):
        assert theirs, "a query without hits compares nothing"
        assert [r.source for r in ours] == [r.source for r in theirs]
        for mine, reference in zip(ours, theirs, strict=True):
            assert mine.score == pytest.approx(reference.score, rel=0.05)


def test_lexical_ranking_matches_opensearch(
    stores: tuple[StoreHarness, StoreHarness],
) -> None:
    _, common, _ = _corpus()
    _assert_same_lexical_ranking(*stores, common)


def test_english_analyzer_ranking_matches_opensearch(tmp_path: Path) -> None:
    units, queries = _english_corpus()
    with _indexed_pair(tmp_path, units, "english") as (sqlite, container):
        _assert_same_lexical_ranking(sqlite, container, queries)


@pytest.mark.parametrize(
    ("analyzer", "forms", "seed"),
    [("arabic", _ARABIC_WORDS, 11), ("hindi", _HINDI_WORDS, 12)],
)
def test_arabic_and_hindi_ranking_matches_opensearch(
    tmp_path: Path, analyzer: str, forms: list[list[str]], seed: int
) -> None:
    # The light stemmers conflate every form of a stem on both engines: a
    # query of "المستودع" ranks "والمستودع" and "بالمستودع", one of
    # "चंद्रमा" ranks "चन्द्रमा", alike.
    stems = [get_analyzer(analyzer)(word[0]) for word in forms]
    for word, stem in zip(forms, stems, strict=True):
        assert all(get_analyzer(analyzer)(form) == stem for form in word), word
    for a, b in zip(stems, stems[1:], strict=False):
        assert _distance(a[0], b[0]) >= 3
    units, queries = _inflected_corpus(forms, seed, analyzer[:2])
    with _indexed_pair(tmp_path, units, analyzer) as (sqlite, container):
        _assert_same_lexical_ranking(sqlite, container, queries)


def test_hybrid_ranking_matches_opensearch(
    stores: tuple[StoreHarness, StoreHarness],
) -> None:
    sqlite, container = stores
    _, common, mid = _corpus()
    assert len(mid) >= 8
    queries = common + mid
    for ours, theirs in zip(
        _search(sqlite, SearchType.HYBRID, queries, _HYBRID_SIZE),
        _search(container, SearchType.HYBRID, queries, _HYBRID_SIZE),
        strict=True,
    ):
        assert len(theirs) >= _TOP
        assert [r.source for r in ours[:_TOP]] == [r.source for r in theirs[:_TOP]]
        for mine, reference in zip(ours[:_TOP], theirs[:_TOP], strict=True):
            assert mine.score == pytest.approx(reference.score, abs=0.01)


def test_hybrid_normalizes_each_search_over_its_own_hits(tmp_path: Path) -> None:
    # Forty documents match "widget"; the search returns five. The last one
    # indexed is the best lexical match, not the worst: OpenSearch 2.13's
    # hybrid query min-max normalized the lexical side against it whenever
    # it was outside the top hits, skewing every fused score. Each side is
    # normalized over the hits it fetched (the normalization window, at
    # least), then cut to the five asked for, on both stores.
    rng = random.Random(5)
    units = [
        TextUnit(
            id=f"w{i:02d}",
            text=" ".join(
                ["widget"] * (12 if i == 39 else rng.randint(1, 8))
                + ["filler"] * rng.randint(1, 20)
            ),
        )
        for i in range(40)
    ]
    size = 5
    with _indexed_pair(tmp_path, units, "standard") as pair:
        found = {
            h.kind: _search(h, SearchType.HYBRID, ["widget"], size)[0] for h in pair
        }
        window = max(size, pair[1].config.search.hybrid.normalization_window)
        lexical, vector = (
            _search(pair[1], search_type, ["widget"], window)[0]
            for search_type in (SearchType.LEXICAL, SearchType.VECTOR)
        )
    weights = pair[1].config.search.hybrid
    expected = combine_min_max(
        [
            [(r.source, r.score or 0.0) for r in lexical],
            [(r.source, r.score or 0.0) for r in vector],
        ],
        [weights.lexical_weight, weights.vector_weight],
    )[:size]
    for hits in found.values():
        assert [r.source for r in hits] == [source for source, _ in expected]
        for hit, (_, score) in zip(hits, expected, strict=True):
            assert hit.score == pytest.approx(score, abs=0.01)


def test_vector_search_recall_against_exact_knn(tmp_path: Path) -> None:
    # The lucene engine ignores index.knn.algo_param.ef_search and explores k
    # candidates: with k = the 10 hits requested, OpenSearch found about 91 %
    # of the exact top 10 here; with k = ef_search (100), all but a few.
    rng = random.Random(3)
    words = _vocabulary(rng, 400)
    units = [
        TextUnit(id=f"u{i:05d}", text=" ".join(rng.choices(words, k=12)))
        for i in range(10_000)
    ]
    queries = [" ".join(rng.choices(words, k=4)) for _ in range(90)]
    with _indexed_pair(tmp_path, units, "standard") as (sqlite, container):
        exact = _search(sqlite, SearchType.VECTOR, queries, _TOP * 5)
        approximate = _search(container, SearchType.VECTOR, queries)
    # Tie-aware: most of these queries tie at the 10th place (12-word texts
    # over 400 words embed alike), and each store breaks a tie by its own
    # document order, which the concurrent bulk writes vary from run to run
    # (about 1 run in 16 fell under the plain 0.98 that way). A hit scoring
    # the exact 10th score is as near as the exact 10th, so it counts.
    # Counted so, k = ef_search found 900 of 900 in every run tried and
    # k = 10 879-887 (about 98 %): 90 queries and 0.995 keep both clear of
    # the bound.
    found = 0
    for ours, theirs in zip(exact, approximate, strict=True):
        scores = {str(r.source): r.score or 0.0 for r in ours}
        tenth = (ours[_TOP - 1].score or 0.0) - 1e-6
        found += sum(scores.get(str(r.source), -1.0) >= tenth for r in theirs[:_TOP])
    assert found / (_TOP * len(queries)) >= 0.995


def test_hybrid_keeps_the_last_lexical_hit(tmp_path: Path) -> None:
    # Five documents match "widget price" and the search returns four.
    # OpenSearch 2.13's hybrid query dropped the size-th lexical hit of such
    # a sub-query and normalized over the worst match instead.
    units = [
        TextUnit(
            id=f"t{i}",
            text="widget price " * (5 - i) + "filler about the Buyer contract " * i,
        )
        for i in range(5)
    ] + [TextUnit(id="t-noise", text="Courier schedules nothing relevant here.")]
    with _indexed_pair(tmp_path, units, "standard") as (sqlite, container):
        (ours,), (theirs,) = (
            _search(h, SearchType.HYBRID, ["widget price"], 4)
            for h in (sqlite, container)
        )
    assert [r.source for r in theirs] == [r.source for r in ours]
    for mine, reference in zip(ours, theirs, strict=True):
        assert mine.score == pytest.approx(reference.score, abs=0.01)


# In-word punctuation, possessives, stop words and inflections, in several
# scripts (none of the Han, Hangul and Kana the analyzers bigram).
_ANALYZED = [
    "The Vendor's suppliers are shipping widgets",
    "don't 1,000.50 U.S.A. e-mail a:b it's VENDOR'S x＇s o’neil’s",
    "3.14 a1.b 1.a x_y co-op 'quoted' rock'n'roll e.g. 2024.01.15 $5,000.00",
    "rate: 5%; term:3 years. Fee:10 one..two a.,b 1.,2 end. 12:30 ab:cd:",
    "Interest on the bill amount is due; the fire system's computer name",
    "naïve café's résumé",
    # Combining marks (and NFD Latin), spaceless scripts, in-word punctuation
    # of other scripts, format characters, connectors and symbols.
    "हिन्दी भाषा में अनुबंध की शर्तें বাংলা চুক্তি தமிழ் ఒప్పందం",
    "العَرَبِيَّة الْعَقْد עִבְרִית חוֹזֶה צה\"ל ג'ורג' café résumé",
    "ภาษาไทย สัญญาที่ลงนาม ไทยabc ไทย๑๒ မြန်မာဘာသာ ខ្មែរ ລາວ",
    "a：b a‧b ١٬٠٠٠ 12؍34 co\u00adop a\u200bb 1\u202f000 _a_ __ foo‿bar",
    "x² H₂O ½ ① Ⓐb 𝐀b ﬁx pant-'s Exc.'s S&P500 us os Ds trekking contractibly",
    "١٢٣٫٤٥ ۳٫۵ ג׳ורג׳ İstanbul ΟΔΟΣ क:̪ a:́b",
]


# Synthetic Arabic, Hindi and Persian text: prefixes before the article,
# plural and feminine suffixes, harakat and alef forms; a nasal half-letter,
# a candrabindu, a nukta and native digits; a zero-width non-joiner, Farsi
# yeh and keheh.
_LANGUAGE_ANALYZED = {
    "arabic": [
        "والأرض بالقمر كالكوكب فالسفينة للمستودع وَلَدٌ المستودعات الموردون",
        "مُحَمَّد إبراهيم آمنة مستشفى الفاتورة شحنات ١٢٣ ولد",
    ],
    "hindi": [
        "चन्द्रमा चंद्रमा पहुँचाईं ज़मीन आपूर्तिकर्ताओं गोदामों किताबें १२३",
        "अनुबन्ध अनुबंध जहाज़ पृथ्वी लड़कियाँ खाएंगे",
    ],
    "persian": [
        "کتاب‌ها می‌خواهم یک کتاب نوشته‌ام ۱۲۳",
        "خانه‌ای کوچک ڪتابخانه",
    ],
}


@pytest.mark.parametrize("analyzer", sorted(_LANGUAGE_ANALYZED))
def test_language_analyzers_find_opensearch_s_tokens(
    tmp_path: Path, analyzer: str
) -> None:
    # Every token OpenSearch's analyzer makes, in order, is the embedded
    # one's: the same normalization and stems. The embedded one also keeps
    # the stop words OpenSearch drops (the only tokens it adds).
    opened = open_harness("container", tmp_path)
    try:
        client = next(opened).vector_indexer.opensearch_client.client
        for text in _LANGUAGE_ANALYZED[analyzer]:
            response = client.indices.analyze(body={"analyzer": analyzer, "text": text})
            expected = [token["token"] for token in response["tokens"]]
            ours = iter(get_analyzer(analyzer)(text))
            assert expected and all(token in ours for token in expected), text
    finally:
        opened.close()


@pytest.mark.parametrize("analyzer", ["standard", "english"])
def test_analyzers_tokenize_like_opensearch(tmp_path: Path, analyzer: str) -> None:
    opened = open_harness("container", tmp_path)
    try:
        client = next(opened).vector_indexer.opensearch_client.client
        for text in _ANALYZED:
            response = client.indices.analyze(body={"analyzer": analyzer, "text": text})
            expected = [token["token"] for token in response["tokens"]]
            assert get_analyzer(analyzer)(text) == expected, text
    finally:
        opened.close()


def test_every_default_language_analyzer_is_built_into_opensearch(
    tmp_path: Path,
) -> None:
    # A language profile names an analyzer the cluster has (nori from the
    # container's plugin): an unknown one fails the index creation. The
    # embedded engine registers every one of them too. A custom analyzer
    # (PLUGIN_ANALYZERS) is defined per index, not globally: on a cluster
    # without its plugin the indexer maps its languages to default_analyzer.
    from unified_kg_rag.adapters.local.search_engine import analyzers
    from unified_kg_rag.adapters.storage.opensearch_analysis import PLUGIN_ANALYZERS
    from unified_kg_rag.domain.models.config import DEFAULT_LANGUAGE_ANALYZERS

    opened = open_harness("container", tmp_path)
    try:
        indexer = next(opened).vector_indexer
        client = indexer.opensearch_client.client
        for name in sorted(set(DEFAULT_LANGUAGE_ANALYZERS.values())):
            assert name in analyzers._ANALYZERS, name
            if name in PLUGIN_ANALYZERS:
                continue
            response = client.indices.analyze(body={"analyzer": name, "text": "x 1"})
            assert response["tokens"], name
        for language, name in DEFAULT_LANGUAGE_ANALYZERS.items():
            plugin = PLUGIN_ANALYZERS.get(name)
            if plugin and not indexer.opensearch_client.has_plugin(plugin):
                default = indexer.opensearch_config.default_analyzer
                assert indexer._analyzer_for(language) == default, language
    finally:
        opened.close()


# Korean written with Latin terms, a particle right after each, beside Han,
# Kana and other scripts; synthetic names only.
_KOREAN_LATIN = [
    "AWS를 사용하여 Lambda의 기능을 S3로 옮기고 GPT-4를 호출합니다",
    "Привет를 Ωμέγα는 café를 naïve의 v2.0을 Amazon_S3에 e-mail로",
    "韓國어 漢字와 カナ는 2024년 3월에 (주)Acme와 Kestrel社 x²를",
    "한국어만 있는 문장입니다",
    # Full-width letters are folded and English stop words kept, as cjk folds.
    "ＡＷＳ를 the S3에 an 저장",
    # Punctuation the standard tokenizer joins letters across ("a.b").
    "가.나 가'나 가:나 가_나 「AWS」를 AWS’를 AWS를,S3에;Lambda로.",
    # Halfwidth Katakana, which cjk_width folds after the char filter ran:
    # the split left it out of the dense scripts and parted ナ한.
    "ｶﾀｶﾅ한글 ﾃｽﾄ를 AWSのｻｰﾋﾞｽ와",
]
_KOREAN_LATIN_UNITS = {
    "k0": "Kestrel을 도입한 뒤 처리 시간이 줄었습니다",
    "k1": "운영팀은 S3에 데이터를 저장했습니다",
    "k2": "Kestrel의 보고서는 S3로 옮겼습니다",
    "k3": "Umbra와 함께 비용을 검토했습니다",
    "k4": "회의에서는 일정과 예산을 다시 검토했습니다",
}
# The documents each query finds. Under cjk "S3에" is one token, s3에: "S3"
# finds nothing; a query with Hangul in it is matched exactly, so "Kestrel
# 보고서" finds only the 보고서 document. Only a Latin-only query of three
# letters or more gets past it, by fuzziness (one edit: umbra와).
_LATIN_QUERIES = {
    "cjk_script_split": {
        "S3": {"k1", "k2"},
        "Kestrel 보고서": {"k0", "k2"},
        "Umbra": {"k3"},
    },
    "cjk": {"S3": set(), "Kestrel 보고서": {"k2"}, "Umbra": {"k3"}},
}


def _korean_latin_units() -> list[TextUnit]:
    return [TextUnit(id=key, text=text) for key, text in _KOREAN_LATIN_UNITS.items()]


def test_korean_latin_text_tokenizes_like_the_embedded_engine(tmp_path: Path) -> None:
    # cjk_script_split, defined by the indexer in the index (OpenSearch has
    # no analyzer of that name), splits "AWS를" into aws, 를 as the embedded
    # engine does; OpenSearch's cjk keeps aws를 whole, so the samples do
    # exercise the split.
    with _indexed_pair(tmp_path, _korean_latin_units(), "cjk_script_split") as (
        _,
        container,
    ):
        client = container.vector_indexer.opensearch_client.client
        index = container.vector_indexer._get_name(
            container.config.indexing.opensearch.text_units_index_prefix,
            Constants.DEFAULT_SUFFIX.value,
        )
        local = get_analyzer("cjk_script_split")
        for text in _KOREAN_LATIN:
            response = client.indices.analyze(
                index=index, body={"analyzer": "cjk_script_split", "text": text}
            )
            assert [token["token"] for token in response["tokens"]] == local(text)
        fused = client.indices.analyze(body={"analyzer": "cjk", "text": "AWS를"})
        assert [token["token"] for token in fused["tokens"]] == ["aws를"]


@pytest.mark.parametrize("analyzer", sorted(_LATIN_QUERIES))
def test_a_latin_term_in_korean_text_is_found(tmp_path: Path, analyzer: str) -> None:
    # Under cjk_script_split OpenSearch finds each document naming the term,
    # ranked and scored as the embedded engine does.
    expected = _LATIN_QUERIES[analyzer]
    queries = list(expected)
    with _indexed_pair(tmp_path, _korean_latin_units(), analyzer) as (
        sqlite,
        container,
    ):
        theirs = _search(container, SearchType.LEXICAL, queries)
        if analyzer == "cjk_script_split":
            _assert_same_lexical_ranking(sqlite, container, queries)
    for query, hits in zip(queries, theirs, strict=True):
        assert {str(r.source) for r in hits} == expected[query], query


@pytest.mark.parametrize(
    "search_type", [SearchType.LEXICAL, SearchType.VECTOR, SearchType.HYBRID]
)
def test_equal_scores_rank_by_id_on_both_stores(
    tmp_path: Path, search_type: SearchType
) -> None:
    # Twelve units of one text score alike. OpenSearch ranked such a tie in
    # its index (bulk write) order, so a cut through it kept other units
    # after a rebuild, and other units than the embedded engine, which
    # breaks a tie by id: an incremental index and a clean build of one
    # corpus answered differently. Written in reverse id order here.
    units = [TextUnit(id=f"t{i:02d}", text="widget supplier ledger") for i in range(12)]
    with _indexed_pair(tmp_path, units[::-1], "standard") as pair:
        found = {
            h.kind: [str(r.source) for r in _search(h, search_type, ["widget"], 5)[0]]
            for h in pair
        }
    expected = [f"t{i:02d}" for i in range(5)]
    assert found == {"sqlite": expected, "container": expected}
