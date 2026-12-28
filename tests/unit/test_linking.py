# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""The one name-to-entity linking rule (domain/retrieval/linking.py) local
search's focus seeds and the structured strategy's mentions share."""

from __future__ import annotations

import pytest

from unified_kg_rag.domain.ingestion.names import compact_name_key
from unified_kg_rag.domain.models import RetrievalResult
from unified_kg_rag.domain.retrieval.linking import (
    choose_links,
    covers,
    focus_names_anything,
    focus_seeds,
    hit_name,
    link_key,
    name_terms,
)

pytestmark = pytest.mark.unit


def _hit(name: str, score: float, source: str | None = None) -> RetrievalResult:
    return RetrievalResult(
        content=name,
        score=score,
        source=source if source is not None else name.lower().replace(" ", "-"),
        retriever_type="entity",
        metadata={"name": name},
    )


@pytest.mark.parametrize(
    ("name", "mention", "covered"),
    [
        # One shared word is not the entity.
        ("Acme Supplies", "Zorblax Supplies", False),
        ("가나다 상사", "라마바 상사", False),
        ("가나다상사", "라마바 상사", False),
        ("XYZ电子", "ABC电子", False),
        ("东芝", "东芝电子", False),
        # Legal forms are no term: they never cover nor need covering.
        ("Acme Supplies Inc", "Zorblax Inc", False),
        ("Acme Corporation", "Acme Inc", True),
        ("株式会社サクラ", "サクラ", True),
        ("(주)가나다", "가나다 주식회사", True),
        # A part of the name, in any script, with or without spaces.
        ("Acme Supplies", "Acme", True),
        ("가나다 상사", "가나다", True),
        ("东芝电子", "东芝", True),
        ("三菱商事株式会社", "三菱", True),
        ("佐々木太郎", "佐々木", True),
        ("佐々木太郎", "代々木", False),
        ("ACME supplies", "acme SUPPLIES", True),
        ("Acme", "", False),
    ],
)
def test_coverage_needs_every_term_of_the_mention(
    name: str, mention: str, covered: bool
) -> None:
    assert covers(name, mention) is covered


def test_dense_scripts_compare_bigrams_and_latin_words() -> None:
    assert name_terms("가나다 상사") == {"가나", "나다", "다상", "상사"}
    assert name_terms("ABC电子 Co., Ltd.") == {"abc", "电子"}
    assert name_terms("東") == {"東"}


def test_a_word_keeps_its_marks_and_a_spaceless_word_reads_as_bigrams() -> None:
    # Regression (rv23): "\\w" leaves out Devanagari and Thai vowel signs,
    # so "टाटा" was the fragments "ट", "ट", and a Thai word, written without
    # spaces, was neither one word nor its bigrams.
    assert name_terms("टाटा मोटर्स") == {"टाटा", "मोटर्स"}
    assert name_terms("กรุงเทพ") == {"กร", "รุ", "ุง", "งเ", "เท", "ทพ"}


@pytest.mark.parametrize(
    ("name", "mention", "covered"),
    [
        # An absent name sharing a fragment or a word is not the entity.
        ("टी-सीरीज़", "टाटा", False),
        ("टीसीएस", "टाटा", False),
        ("पंजाब नेशनल बैंक", "भारतीय स्टेट बैंक", False),
        ("ธนาคารกสิกรไทย", "ธนาคารกรุงเทพ", False),
        # A part of the name.
        ("टाटा मोटर्स", "टाटा", True),
        ("रिलायंस इंडस्ट्रीज", "रिलायंस", True),
        ("ธนาคารกรุงเทพ", "กรุงเทพ", True),
    ],
)
@pytest.mark.parametrize("similarity", [1.0, 0.85])
def test_hindi_and_thai_names_link_by_their_words(
    name: str, mention: str, covered: bool, similarity: float
) -> None:
    assert covers(name, mention, similarity) is covered
    links = choose_links(
        mention, [_hit(name, 1.0)], policy="cover", limit=3, similarity=similarity
    )
    assert bool(links) is covered


@pytest.mark.parametrize(
    ("focus", "name"),
    [("भारतीय स्टेट बैंक", "पंजाब नेशनल बैंक"), ("ธนาคารกรุงเทพ", "ธนาคารกสิกรไทย")],
)
def test_the_rank_policy_refuses_a_hindi_or_thai_lookalike(
    focus: str, name: str
) -> None:
    assert choose_links(focus, [_hit(name, 1.0)], policy="rank", similarity=0.85) == []


def test_a_spelling_variant_covers_at_the_similarity() -> None:
    assert not covers("Bexley", "Bexly")
    assert covers("Bexley", "Bexly", 0.85)
    # Bigrams of different characters are never alike enough.
    assert not covers("가나다 상사", "가나라 상사", 0.85)
    assert not covers("Acme Supply", "Acme Supplies", 0.85)


def test_choose_links_prefers_every_exact_name() -> None:
    hits = [_hit("Acme Holdings", 1.0), _hit("ACME Corp.", 0.9, "e1")]
    hits.append(_hit("Acme Corp", 0.2, "e2"))
    assert [
        h.source for h in choose_links("acme corp", hits, policy="cover", limit=1)
    ] == ["e1", "e2"]
    # limit 0: exact names only.
    assert (
        choose_links("Acme", [_hit("Acme Holdings", 1.0)], policy="cover", limit=0)
        == []
    )


def test_choose_links_keeps_covering_hits_above_the_floor() -> None:
    hits = [
        _hit("Acme Buyer", 0.0),
        _hit("Globex Supplies", 0.9),
        _hit("Acme Supplies", 0.5),
        _hit("Acme Parts", 0.4),
        _hit("Acme Retail", 0.3),
        _hit("Acme", 0.2, ""),
    ]
    chosen = choose_links("acme", hits, policy="cover", limit=2)
    # A zero score, a non-covering name and a hit without a source never link.
    assert [h.source for h in chosen] == ["acme-supplies", "acme-parts"]
    floored = choose_links("acme", hits, policy="cover", limit=5, floor=0.35)
    assert [h.source for h in floored] == ["acme-supplies", "acme-parts"]


def _old_focus_seeds(
    focus: list[str], per_focus: list[list[RetrievalResult]], ratio: float
) -> list[RetrievalResult]:
    """Local's seed rule before choose_links (the oracle its seeds keep)."""
    best = max((h.score or 0.0 for hits in per_focus for h in hits), default=0.0)
    seeds: dict[str, RetrievalResult] = {}
    for name, hits in zip(focus, per_focus, strict=True):
        key = compact_name_key(name)
        chosen = [h for h in hits if key and compact_name_key(hit_name(h)) == key]
        if not chosen and hits and (hits[0].score or 0.0) >= ratio * best:
            chosen = hits[:1]
        for h in chosen:
            seeds.setdefault(str(h.source), h)
    return list(seeds.values())


# Semantic, alias and spelling hits local seeds (no shared word, or a
# part of the name): the rank policy keeps every one, as before.
ALIASES = [
    ("NYC", "New York City"),
    ("U.S.", "United States"),
    ("Bexly", "Bexley"),
    ("The Beatles", "Beatles"),
    ("Acme", "Acme Supplies"),
    ("가나다", "가나다 상사"),
    ("サクラ", "株式会社サクラ"),
    ("car maker", "Automobile manufacturer"),
    ("东芝", "东芝电子"),
]


@pytest.mark.parametrize(("focus", "name"), ALIASES)
@pytest.mark.parametrize("score", [0.3, 0.9])
def test_local_seeds_semantic_and_alias_hits_as_before(
    focus: str, name: str, score: float
) -> None:
    per_focus = [[_hit(name, score), _hit("Other", score / 2)], [_hit("Buyer", 0.5)]]
    focus_names = [focus, "Buyer"]
    new = focus_seeds(focus_names, per_focus, 0.6)
    assert [h.source for h in new] == [
        h.source for h in _old_focus_seeds(focus_names, per_focus, 0.6)
    ]
    assert new[0].metadata["name"] == name


@pytest.mark.parametrize(
    ("focus", "name"),
    [("Zorblax Supplies", "Acme Supplies"), ("라마바 상사", "가나다 상사")],
)
def test_local_never_seeds_a_one_word_lookalike(focus: str, name: str) -> None:
    """The unify probe: an absent focus name sharing one word with an
    entity seeded it when it was the only focus (0.3 is its own best)."""
    per_focus = [[_hit(name, 0.3)]]
    assert [h.source for h in _old_focus_seeds([focus], per_focus, 0.6)]
    assert focus_seeds([focus], per_focus, 0.6) == []


def test_the_rank_policy_breaks_a_top_tie_by_coverage() -> None:
    hits = [_hit("Acme Holdings", 0.8), _hit("Acme Retail Group", 0.8)]
    chosen = choose_links("acme retail", hits, policy="rank", floor=0.5)
    assert [h.source for h in chosen] == ["acme-retail-group"]
    # Below the floor nothing links; without a tie the top hit stands.
    assert choose_links("acme retail", hits, policy="rank", floor=0.9) == []
    hits = [_hit("Initech", 0.9), _hit("Acme Retail Group", 0.8)]
    assert [h.source for h in choose_links("acme retail", hits, policy="rank")] == [
        "initech"
    ]


@pytest.mark.parametrize(
    ("mention", "stored"),
    [
        # Regression (rv8 retrieval M4): the katakana middle dot is a word
        # separator a query writes as nothing, a space or the dot.
        ("オリオンラボ", "オリオン・ラボ"),
        ("オリオン ラボ", "オリオン・ラボ"),
        ("オリオン･ラボ", "オリオン・ラボ"),
        ("홍길동", "홍·길동"),
        # Arabic: alef with or without hamza, alef maksura, short vowels,
        # tatweel and the leading "company".
        ("اكمي للروبوتات", "أكمي للروبوتات"),
        ("مستشفى النور", "مستشفي النور"),
        ("أَكْمِي للروبوتات", "أكمي للروبوتات"),
        ("أكمـــي للروبوتات", "أكمي للروبوتات"),
        ("شركة أكمي", "أكمي"),
        ("أكمي", "شركة أكمي"),
        # Regression (rv9 query L6): Russian writes ё as е at will.
        ("Федоров", "Фёдоров"),
        ("ФЁДОРОВ", "Федоров"),
    ],
)
@pytest.mark.parametrize("policy", ["cover", "rank"])
def test_a_written_variant_of_the_name_links_exactly(
    mention: str, stored: str, policy: str
) -> None:
    hits = [_hit("Unrelated Corp", 0.9, "e0"), _hit(stored, 0.1, "e1")]
    linked = choose_links(mention, hits, policy=policy)  # type: ignore[arg-type]
    assert [h.source for h in linked] == ["e1"]


def test_the_fold_is_query_time_only() -> None:
    # Stored keys and ids keep the letters as written.
    assert compact_name_key("أكمي") != compact_name_key("اكمي")
    assert link_key("أكمي") == link_key("اكمي") == "اكمي"
    # A designator alone stays (never down to nothing); a middle dot
    # between Latin letters is no separator.
    assert link_key("شركة") == "شركة"
    assert link_key("a·b") == "a·b"


@pytest.mark.parametrize("policy", ["cover", "rank"])
def test_a_name_written_as_asked_links_alone(policy: str) -> None:
    # Regression (rv9 query L5): the link_key fold made "شركة النور" (the
    # company) and "النور" one name, so both linked.
    hits = [_hit("النور", 0.9, "e0"), _hit("شركة النور", 0.5, "e1")]
    linked = choose_links("شركة النور", hits, policy=policy)  # type: ignore[arg-type]
    assert [h.source for h in linked] == ["e1"]
    # Without a hit written as asked, the fold still links.
    linked = choose_links("شركة النور", hits[:1], policy=policy)  # type: ignore[arg-type]
    assert [h.source for h in linked] == ["e0"]


@pytest.mark.parametrize("policy", ["cover", "rank"])
@pytest.mark.parametrize(
    ("mention", "names"),
    [
        ("Acme GmbH", ("Acme", "Acme GmbH")),
        ("ООО «Ромашка»", ("Ромашка", "ООО Ромашка")),
        ("(주)가나다", ("가나다", "㈜가나다")),
    ],
)
def test_the_most_literal_key_that_finds_a_hit_links(
    mention: str, names: tuple[str, str], policy: str
) -> None:
    # Two entities stored apart whose compact keys are one (another type
    # kept them apart): the one written as asked links alone.
    hits = [_hit(names[0], 0.9, "e0"), _hit(names[1], 0.5, "e1")]
    linked = choose_links(mention, hits, policy=policy)  # type: ignore[arg-type]
    assert [h.source for h in linked] == ["e1"]


def test_coverage_leaves_latin_accents_out() -> None:
    # Regression (rv9 query L6): "Cafe" never covered "Café".
    assert covers("Café Central Wien", "Cafe Central")
    assert covers("Cafe Central Wien", "Café Central")
    linked = choose_links(
        "Cafe Central", [_hit("Café Central Wien", 0.5, "e1")], policy="cover"
    )
    assert [h.source for h in linked] == ["e1"]
    # An exact link keeps them: "Cafe" is not written as "Café".
    assert link_key("Café") != link_key("Cafe")


def test_a_word_is_no_legal_form_without_its_accents() -> None:
    # "Sá" read without its accent was the form "SA" and left out of the
    # terms, so the person "Marcelo" covered "Marcelo Sá".
    assert name_terms("Marcelo Sá") == {"marcelo", "sa"}
    assert not covers("Marcelo", "Marcelo Sá")
    assert name_terms("Acme S.A.") == {"acme"}


@pytest.mark.parametrize(
    ("mention", "name"),
    [
        ("Nguyen Van An", "Nguyễn Văn An"),
        ("Cong ty Thanh Cong", "Công ty Thành Công"),
        ("Cafe de Flore", "Café de Flore"),
        ("Muller Logistik", "Müller Logistik"),
        # Regression (rv11 query M3): letters no decomposition takes a mark
        # from (a stroke, a ligature, a dotless i) were never folded.
        ("Dang Van Lam", "Đặng Văn Lâm"),
        ("Do Hung Dung", "Đỗ Hùng Dũng"),
        ("Lodz Logistics", "Łódź Logistics"),
        ("Yildiz Holding", "Yıldız Holding"),
        ("Soren Kierkegaard Institut", "Søren Kierkegaard Institut"),
        ("Aero Faergeri", "Ærø Færgeri"),
        ("Thorsdottir Fisheries", "Þórsdóttir Fisheries"),
    ],
)
def test_the_rank_policy_leaves_latin_accents_out(mention: str, name: str) -> None:
    # Regression (rv10 query M5): coverage left the accents out, the
    # lookalike test did not, so local search rejected its right top hit.
    hits = [_hit(name, 0.9, "e1"), _hit("Other", 0.4, "e2")]
    assert [h.source for h in choose_links(mention, hits, policy="rank")] == ["e1"]
    # A one-word lookalike is still none ("Zorblax Flore").
    lookalike = f"Zorblax {mention.split()[-1]}"
    assert choose_links(lookalike, hits, policy="rank") == []
    assert [h.source for h in choose_links(mention, hits, policy="cover")] == ["e1"]


@pytest.mark.parametrize(
    ("focus", "hits", "text", "names"),
    [
        # A placeholder for "no entity" is no stored name and no query word,
        # in any language (no word list).
        (["none"], [[_hit("Nonesuch Ltd", 0.4)]], "What is the main topic?", False),
        (["Empty"], [[]], "Summarize the key points.", False),
        (["없음"], [[_hit("Vendor", 0.3)]], "이 문서의 주요 주제는?", False),
        # One grounded name keeps the whole focus.
        (["Vendor", "none"], [[_hit("vendor", 0.9)], []], "q", True),
        # A stored entity the query does not spell (translated, implicit).
        (["Buyer Corp"], [[_hit("BUYER CORP.", 0.8)]], "구매사는 누구인가?", True),
        # A word of the query that no entity is: kept as written.
        (["key points"], [[]], "Summarize the key points.", True),
        # Han without spaces is read by its bigrams.
        (["东芝"], [[]], "东芝电子的总部在哪里", True),
        # A hit without a source links nothing.
        (["Vendor"], [[_hit("Vendor", 0.9, source="")]], "q", False),
        # R2A-4: a name the model made explicit, neither stored nor written
        # so: it holds its own top hit's whole name.
        (
            ["New York City"],
            [[_hit("New York", 0.8), _hit("York", 0.7)]],
            "What is the population of the Big Apple?",
            True,
        ),
        (["東京都"], [[_hit("東京", 0.8)]], "首都の人口はどれくらいですか", True),
        # A run without spaces is read whole, whatever spaces split it.
        (["ธนาคารกรุงเทพ"], [[_hit("ธนาคาร กรุงเทพ", 0.8)]], "ใคร", True),
        # Only the top hit: a lower one is no evidence of the name.
        (
            ["New York City"],
            [[_hit("Vendor", 0.9), _hit("New York", 0.4)]],
            "q",
            False,
        ),
        # A placeholder shares no term with the hit its search returns.
        (["none"], [[_hit("Acme", 0.4)]], "Which label released it?", False),
        (["N/A"], [[_hit("Vendor", 0.3)]], "Summarize the key points.", False),
        (["なし"], [[_hit("東京都", 0.3)]], "要点は何ですか", False),
        # R3A-2: nor does one a stored name only contains: a placeholder is
        # a word of many names, a part of a name one of other entities'
        # (probes/probe_focus3.py). "Beatles" is searched as the query too.
        (["none"], [[_hit("None of the Above", 0.8)]], "Which album?", False),
        (["none"], [[_hit("Second to None", 0.8)]], "Which album?", False),
        (["Unknown"], [[_hit("Tomb of the Unknown Soldier", 0.8)]], "q", False),
        (["Nothing"], [[_hit("Nothing Compares 2 U", 0.8)]], "q", False),
        (["N/A"], [[_hit("N.A. Smith", 0.8)]], "Who wrote the song?", False),
        (["Empty"], [[_hit("Empty Quarter", 0.8)]], "Which desert?", False),
        (["なし"], [[_hit("梨なし園", 0.8)]], "固有名はありますか", False),
        (["없음"], [[_hit("대책없음 밴드", 0.8)]], "개체가 있나요", False),
        (["无"], [[_hit("无锡", 0.8)]], "这个问题有实体吗", False),
        (["York"], [[_hit("New York", 0.8)]], "Which minster?", False),
        (["Jordan"], [[_hit("Jordan River", 0.8)]], "Which team?", False),
        (["Beatles"], [[_hit("The Beatles", 0.8)]], "Who drummed?", False),
        (["東京"], [[_hit("東京都", 0.8)]], "首都の人口はどれくらいですか", False),
        # Letters inside a word without spaces are no name it holds (the
        # bigrams covers compares would read 京都 in 東京都, 北京 in 東北京浜).
        (["京都"], [[_hit("東京都", 0.8)]], "古都の有名な寺はどこ?", False),
        (["北京"], [[_hit("東北京浜", 0.8)]], "北の首都はどこ?", False),
        (["東京都"], [[_hit("京都", 0.8)]], "首都の人口はどれくらいですか", False),
        # Whole words: "York" is no word of "Yorkshire Dales".
        (["Yorkshire Dales"], [[_hit("York", 0.8)]], "q", False),
        # A legal form is no word of a name, inside it too (link_key drops
        # only a trailing one): the hit holds the whole focus.
        (["Acme Asia"], [[_hit("Acme Corp Asia", 0.8)]], "Who leads it?", True),
        # R4A-1: a one-letter name starts any name that begins with it (a
        # surname, a dynasty, a one-letter country abbreviation, the first
        # letter of a placeholder), so it must be a whole word of the focus
        # (probes/probe_focus5.py).
        (["金正恩"], [[_hit("金", 1.0), _hit("Vendor", 0.9)]], "q", False),
        (["秦始皇"], [[_hit("秦", 1.0)]], "q", False),
        (["王小明"], [[_hit("王", 1.0)]], "q", False),
        (["中国银行"], [[_hit("中", 1.0)]], "q", False),
        (["東京"], [[_hit("東", 1.0)]], "q", False),
        (["이순신"], [[_hit("이", 1.0)]], "q", False),
        (["한국전력"], [[_hit("한", 1.0)]], "q", False),
        (["무엇"], [[_hit("무", 1.0)]], "q", False),
        (["なし"], [[_hit("な", 1.0)]], "q", False),
        (["없음"], [[_hit("없", 1.0)]], "q", False),
        # A letter with its combining marks is one letter (R5A-3): Thai ก็
        # is two code points, one letter; ไม่ is two letters, a start.
        (["ก็อปปี้"], [[_hit("ก็", 1.0)]], "q", False),
        (["ไม่มี"], [[_hit("ไม่", 1.0)]], "q", True),
        # A spacing mark (category Mc) belongs to its letter too: Myanmar
        # ကျ is a letter and its medial sign, one letter (R6A-2).
        (["ကျောင်း"], [[_hit("ကျ", 1.0)]], "q", False),
        # R6A-1: a syllable with SARA AM (Thai U+0E33, Lao U+0EB3) is one
        # letter (one grapheme), as written and as NFKC splits it into
        # NIKHAHIT and SARA AA: a one-syllable name starts no focus.
        (["ดำเนินการ"], [[_hit("ดำ", 1.0)]], "q", False),
        (["คำตอบ"], [[_hit("คำ", 1.0)]], "q", False),
        (["ทำงาน"], [[_hit("ทำ", 1.0)]], "q", False),
        (["น้ำมัน"], [[_hit("น้ำ", 1.0)]], "q", False),
        (["ກຳລັງ"], [[_hit("ກຳ", 1.0)]], "q", False),
        (["ดำ ทอง"], [[_hit("ดำ", 1.0)]], "q", True),
        # Two syllables with it keep the start rule.
        (["น้ำตาลทราย"], [[_hit("น้ำตาล", 1.0)]], "q", True),
        # A one-letter name that is a whole word of the focus still holds
        # (a run is read whole, so 金 正恩 is the one word 金正恩).
        (["王 / Electronics"], [[_hit("王", 1.0)]], "q", True),
        (["金 正恩"], [[_hit("金", 1.0)]], "q", False),
        # Two or more letters keep the start rule (the kept direction R4A-2
        # names on the design page).
        (["北京大学"], [[_hit("北京", 1.0)]], "q", True),
        (["Bank of America"], [[_hit("America", 1.0)]], "q", True),
    ],
)
def test_a_focus_names_something_stored_or_written_in_the_query(
    focus: list[str],
    hits: list[list[RetrievalResult]],
    text: str,
    names: bool,
) -> None:
    assert focus_names_anything(focus, hits, text) is names


# One letter of a script written without spaces beside a digit or a Latin
# letter makes no bigram, and the word after it takes it into one of its own.
@pytest.mark.parametrize(
    ("focus", "text", "names"),
    [
        ("제5조", "제5조의 내용은 무엇인가?", True),
        ("第5条", "第5条の内容は何ですか。", True),
        ("第5条", "第5条的内容是什么？", True),
        # In the middle of a question, whose spaces the name key drops.
        ("제5조", "이 계약의 제5조는 무엇을 정하나?", True),
        ("B사", "우리 회사와 B사의 계약 기간은?", True),
        ("A社", "当社とA社の契約期間は?", True),
        # The one letter stands before the digit.
        ("제2공장", "경기 제2공장의 책임자는 누구인가?", True),
        # A longer number or Latin word is another name.
        ("5조", "제15조의 내용은 무엇인가?", False),
        ("제5", "제50조의 내용은 무엇인가?", False),
        ("A사", "LGA사의 담당자는 누구인가?", False),
        # A word of a script that spaces its words is whole, its marks too.
        ("टाट", "टाटा का मुख्यालय कहाँ है?", False),
        # A name of one letter must be a whole word.
        ("金", "金正恩は誰ですか。", False),
    ],
)
def test_a_name_with_a_lone_letter_is_read_in_the_query(
    focus: str, text: str, names: bool
) -> None:
    assert focus_names_anything([focus], [[_hit("Vendor", 0.4)]], text) is names
