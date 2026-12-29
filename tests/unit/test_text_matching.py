# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""The one reader of answers (``evaluation/text_matching.py``): a few real
cases per behaviour and language. What must hold for every text is in
``tests/property/test_answer_reading_properties.py``; whether a rule is worth
having is measured on public question sets, not decided by a case here."""

from __future__ import annotations

import pytest

from unified_kg_rag.evaluation.text_matching import (
    normalize_answer,
    normalize_answer_squad,
    number_value,
    phrase_in_text,
    read_tokens,
    stated_numbers,
    states_number,
    tokenized_by_script,
)

pytestmark = pytest.mark.unit


@pytest.mark.parametrize(
    ("text", "language", "tokens"),
    [
        ("The Eiffel-Tower's top!", "en", "eiffel tower s top"),
        ("AT&T, C++ and C#", "en", "at t c++ and c#"),
        # An article stands alone: the "a" of a name does not.
        ("a Type-A of an A380", "en", "type a of a 380"),
        ("der Rhein", "de", "rhein"),
        ("der Rhein", "en", "der rhein"),
        ("l'accord d'Avignon", "fr", "accord d avignon"),
        ("서울은 2024년", "ko", "서 울 은 2024 년"),
        ("東京タワー", "ja", "東 京 タ ワ ー"),
        ("กรุงเทพ", "th", "ก รุ ง เ ท พ"),
        ("धारा-370", "hi", "धारा 370"),
        # A citation mark is no part of the answer.
        ("Paris [1], in 1997 [2, 3]", "en", "paris in 1997"),
        # Nothing but an article is kept.
        ("The", "en", "the"),
        ("—", "en", ""),
    ],
)
def test_a_text_is_its_tokens(text: str, language: str, tokens: str) -> None:
    assert normalize_answer(text, language) == tokens


@pytest.mark.parametrize(
    ("text", "number"),
    [
        ("1,234,567", "1234567"),
        ("1 234 567", "1234567"),
        ("1.234.567", "1234567"),
        ("1'234", "1234"),
        ("12,34,567", "1234567"),
        ("１，２３４", "1234"),
        ("٣٫٥", "3.5"),
        ("8,8 %", "8.8%"),
        ("\u22125", "-5"),
        ("(-5)", "-5"),
        # One group of three after a dot may be a decimal.
        ("1.234", "1.234"),
        ("12.05.2020", "12.05.2020"),
    ],
)
def test_a_number_is_written_one_way(text: str, number: str) -> None:
    assert [token.text for token in read_tokens(text)] == [number]


@pytest.mark.parametrize(
    ("text", "tokens"),
    [
        ("1990-1995", "1990 1995"),
        ("5-year", "5 year"),
        ("COVID-19", "covid 19"),
        # Chinese puts no space before a minus sign; a number just before the
        # dash makes a range, and Korean writes a space.
        ("气温为-5度", "气 温 为 -5 度"),
        ("3月-5月", "3 月 5 月"),
        ("3時間-5時間", "3 時 間 5 時 間"),
        ("코로나-19", "코 로 나 19"),
        ("27.-29. Oktober", "27 29 oktober"),
    ],
)
def test_a_dash_is_a_minus_sign_where_nothing_touches_it(
    text: str, tokens: str
) -> None:
    assert normalize_answer(text) == tokens


@pytest.mark.parametrize(
    ("language", "phrase", "text"),
    [
        ("en", "Depot", "the Depot's stores"),
        ("en", "5 km", "about 5km away"),
        ("en", "$1,250", "It costs 1 250 dollars"),
        ("de", "Rhein", "am Rhein-Ufer"),
        ("fr", "accord de Paris", "signé l'accord de Paris"),
        ("it", "Avignone", "vicino ad Avignone."),
        ("ru", "Москва", "«Москва»"),
        ("tr", "1817", "1817'de"),
        ("tr", "Ankara'da", "in Ankara"),
        ("tr", "%10'una", "yaklaşık %10 kadar"),
        ("ko", "서울", "서울에서는"),
        ("ko", "3억 원", "총 3억원입니다"),
        ("ja", "AWS", "AWSは"),
        ("ja", "2024年", "２０２４年に"),
        ("zh", "Tim Cook", "CEO是Tim Cook，2011年上任"),
        ("th", "กรุงเทพ", "อยู่ที่กรุงเทพ"),
        ("he", "ירושלים", "בירושלים"),
        ("he", "2015", "ב־2015"),
        ("ar", "بيروت", "وبيروت"),
        ("hi", "राज्य", "राज्य-संचालित"),
        # Symbols alone are looked for as written.
        ("en", "€", "5 €"),
    ],
)
def test_a_phrase_is_found(language: str, phrase: str, text: str) -> None:
    assert phrase_in_text(phrase, text, language)


@pytest.mark.parametrize(
    ("language", "phrase", "text"),
    [
        ("en", "AI", "at the airport"),
        ("en", "3", "13 items, 3.5 kg and 3%"),
        ("en", "4", "the 4th quarter"),
        ("en", "1940", "in the 1940s"),
        ("en", "19", "COVID19"),
        ("en", "COVID", "COVID19"),
        ("en", "C", "C++"),
        ("en", "5", "-5"),
        ("en", "Acme Beta", "Acme and Beta"),
        ("en", "Type-A", "Type-B is used"),
        ("fr", "d'Este", "près d'ici"),
        ("ko", "3", "3억 원"),
        ("ja", "3", "3億円"),
        ("en", "€", "5 dollars"),
        ("en", "", "anything"),
    ],
)
def test_a_phrase_is_not_found(language: str, phrase: str, text: str) -> None:
    assert not phrase_in_text(phrase, text, language)


@pytest.mark.parametrize(
    ("language", "text", "numbers"),
    [
        ("en", "Three of the 4,486 vendors", {3, 4486}),
        ("en", "three hundred and twelve", {312}),
        ("en", "between two and three", {2, 3}),
        ("en", "In twenty, five of them", {20, 5}),
        ("en", "two hundred thousand", {200_000}),
        # A table leaves the scale to its heading, so both are read.
        ("en", "$3.8 million", {3.8, 3_800_000}),
        ("en", "50%", {50}),
        ("en", "the 3rd of the 1990s, COVID19", set()),
        ("de", "1,5 Millionen", {1.5, 1_500_000}),
        # "No" is another word in Portuguese and Spanish.
        ("pt", "No total, são três fornecedores.", {3}),
        ("es", "No uno sino tres proveedores.", {3}),
        ("de", "eine Frau und zwei Kinder", {2}),
        ("fr", "quatre-vingt-trois", {83}),
        ("fr", "vingt et un", {21}),
        ("es", "una mujer y treinta y dos hombres", {32}),
        ("ru", "двадцать пять тысяч", {25_000}),
        ("ko", "3조5000억원", {3.5e12}),
        ("ko", "1억 8,570만 달러", {185_700_000}),
        ("ko", "-3억 원", {-3e8}),
        ("ko", "5만 7만 원", {50_000, 70_000}),
        ("zh", "3万万", {30_000}),
        # Exact, as a decimal is not in binary.
        ("ko", "1.1억원", {110_000_000}),
        ("ko", "세 곳과 열두 명", {3, 12}),
        # A lone numeral letter is another word, and 일 after a number a unit.
        ("ko", "사회적 기업, 이 건, 30일 이내", {30}),
        ("ko", "3경기", {3}),
        ("ko", "13.3%만이", {13.3}),
        ("ja", "三社と三千二百万円", {3, 32_000_000}),
        ("ja", "56,060百万円", {56_060_000_000}),
        ("zh", "一千零一家", {1001}),
        ("zh", "大陆人", set()),
        ("he", "ב־2015", {2015}),
        ("ar", "و5", {5}),
        # A language without number words of its own reads English ones.
        ("vi", "three", {3}),
    ],
)
def test_the_numbers_a_text_states(
    language: str, text: str, numbers: set[float]
) -> None:
    assert stated_numbers(text, language) == numbers


@pytest.mark.parametrize(
    ("language", "text"),
    [
        ("en", "No supplier matches."),
        ("en", "It doesn\u2019t list any suppliers."),
        ("de", "Es gibt keine Lieferanten."),
        ("fr", "Il n'y a pas de fournisseur."),
        ("es", "No hay proveedores."),
        ("pt", "Não há fornecedores."),
        ("it", "Non ci sono fornitori."),
        ("ru", "Поставщиков нет."),
        ("ko", "해당하는 공급사는 없습니다."),
        ("ko", "한 곳도 없습니다."),
        ("ja", "該当する企業はありません。"),
        ("zh", "没有符合条件的供应商。"),
    ],
)
def test_an_absence_states_zero(language: str, text: str) -> None:
    assert states_number(text, 0, language)


def test_a_zero_is_stated_beside_the_numbers_of_the_question_only() -> None:
    answer = "No supplier joined after 2015."
    assert not states_number(answer, 0, "en")
    assert states_number(answer, 0, "en", "How many joined after 2015?")
    # A number of its own may be the count.
    assert not states_number("No hay más de tres.", 0, "es", "¿Cuántos hay?")
    # Any other gold is stated wherever it is written.
    assert states_number(answer, 2015, "en")


@pytest.mark.parametrize(
    ("gold", "value"),
    [
        ("4,486", 4486),
        ("three", 3),
        ("3.8 million", 3_800_000),
        ("none", 0),
        ("1990-1995", None),
        ("Acme", None),
        ("", None),
    ],
)
def test_the_number_a_gold_is(gold: str, value: float | None) -> None:
    assert number_value(gold, "en") == value


def test_the_official_normalization_folds_nothing() -> None:
    assert normalize_answer_squad("The  Ｒome-Tower, an Apple!") == "ｒometower apple"


@pytest.mark.parametrize(
    ("text", "by_script"),
    [("Straße 5", False), ("서울", True), ("กรุงเทพ", True), ("ירושלים", True)],
)
def test_the_texts_earlier_tokenizations_read_apart(text: str, by_script: bool) -> None:
    assert tokenized_by_script(text) is by_script
