# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Unit tests for the shared deterministic text matcher (AWS-free)."""

from __future__ import annotations

import random
import re
import string
import subprocess
import sys
import time
import unicodedata

import pytest

from unified_kg_rag.domain.languages import profiles
from unified_kg_rag.evaluation import text_matching as tm
from unified_kg_rag.evaluation.answer_match_evaluator import token_f1
from unified_kg_rag.evaluation.text_matching import (
    is_spaceless_script,
    normalize_answer,
    number_value,
    phrase_in_text,
    stated_numbers,
    strip_possessives,
    tokenize,
    tokenized_by_script,
)

pytestmark = pytest.mark.unit


class TestTokenize:
    def test_squad_normalized_tokens(self) -> None:
        assert tokenize("The Vendor, Inc. ships 1,000 parts!") == [
            "vendor",
            "inc",
            "ships",
            "1000",
            "parts",
        ]


class TestPhraseInText:
    @pytest.mark.parametrize(
        ("phrase", "text"),
        [
            ("Acme", "owned by Acme, Inc."),
            ("works at", "she works at acme"),
            ("net 30 days", "Payment: Net-30 days? no, net 30 days."),
            ("1000", "a fee of USD 1,000 applies"),
            ("1.5 million", "about 1.5 million users"),
            ("C++", "written in C++."),
            ("서울 특별시", "본사는 서울 특별시에 있다"),  # particle on last word
            ("AWS", "공급자는 AWS이었고"),  # any three syllables
            # A run of particles, however many syllables it has.
            ("서울 시장", "서울 시장으로부터 허가를 받았다"),
            ("서울 협약", "흔히 서울 협약이라고도 한다"),
            ("AWS", "AWS로부터는 받지 못했다"),
            ("가나다 상사", "가나다상사로부터는 받았다"),
            ("서울", "본사는 서울은 아니다"),  # single word: substring
            ("東京電力", "本契約は東京電力と締結された"),
            # Latin gold answers followed by an attached Korean particle
            ("AWS", "AWS는 클라우드 사업자이다"),
            ("2024년", "계약은 2024년에 체결되었다"),
            ("Acme Corp", "공급자는 Acme Corp입니다"),
            # spacing variants of Korean phrases, in both directions
            ("가나다 상사", "공급자는 가나다상사이다"),
            ("가나다상사", "공급자는 가나다 상사이다"),
            ("3억 원", "계약 금액은 3억원이다"),
            ("3억원", "계약 금액은 3억 원이다"),
            ("3억 원", "계약 금액은 3 억 원이다"),
            ("2년", "보증 기간은 2년이다"),
            ("二年", "保証期間は二年である"),
            # a bare number followed by a Korean unit (and a particle) keeps
            # its value
            ("2024", "계약은 2024년에 체결되었다"),
            ("2", "기간은 2개월이다"),
            ("3", "참석자는 3명이었다"),
            ("5000", "수수료는 5,000원이다"),
            ("12", "총 12회"),
            # After a percent sign 만 and 조 begin a particle ("only", "even").
            ("7%", "이 중 겨우 7%만이 통과했다"),
            ("3.5%", "3.5%만큼 올랐다"),
            ("7%", "7 %조차 되지 않는다"),
            # separators and dashes
            ("2,000", "a fee of 2000 applies"),
            ("1990", "from 1990-1995"),
            ("1995", "from 1990–1995"),
            ("5 year", "a 5-year term"),
            ("5-year", "a 5 year term"),
            ("-5", "the balance is -5 units"),
            ("-5", "the balance is (−5) units"),
            ("3.5%", "a rate of 3.5% applies"),
        ],
    )
    def test_match(self, phrase: str, text: str) -> None:
        assert phrase_in_text(phrase, text) is True

    @pytest.mark.parametrize(
        ("phrase", "text"),
        [
            ("AI", "the airport is busy"),
            ("at works", "she works at acme"),
            ("서울 특별시", "서울에 있는 특별시"),  # words not contiguous
            ("서울 특별시", "서울 특별시청사관리본부"),  # suffix longer than a particle
            ("AI", "AI인공지능"),
            ("", "anything"),
            ("the", "the vendor"),  # normalizes to nothing
            # a number inside a longer number is a different number
            ("2년", "보증 기간은 12년이다"),
            ("24개월", "보증 기간은 124개월이다"),
            ("二年", "保証期間は十二年である"),
            ("3억 원", "계약 금액은 13억 원이다"),
            ("3억원", "계약 금액은 13억원이다"),
            ("AWS", "XAWS는 별개 회사이다"),
            ("2024", "20245년에"),  # digits continue the token
            # a magnitude numeral after a bare number changes its value
            ("3", "금액은 3억이다"),
            ("3", "금액은 3억원이다"),
            ("5", "금액은 5천만 원이다"),
            ("2", "인원은 2만 명이다"),
            ("7%", "이 중 17%만이 통과했다"),
            ("7", "이 중 7%만이 통과했다"),
            ("2년", "변동폭은 -2년이다"),
            # sign, ranges and percent signs are part of the value
            ("5", "the balance is -5 units"),
            ("-5", "the balance is 5 units"),
            ("19901995", "from 1990-1995"),
            ("3.5%", "about 3.5 million users"),
            ("3.5%", "a rate of 35% applies"),
            ("3.5", "a rate of 3.5% applies"),
            ("1.5", "about 15 users"),
            # a decimal point or comma between digits is part of the number
            ("15 million", "about 1.5 million users"),
            ("5", "rate of 1.5 percent"),
            ("2년", "기간은 1.2년이다"),
            ("C", "written in C++"),
            ("AWS", "AWS클라우드서비스는"),  # more than a particle
        ],
    )
    def test_no_match(self, phrase: str, text: str) -> None:
        assert phrase_in_text(phrase, text) is False

    def test_ranges_and_compounds_tokenize_apart(self) -> None:
        assert tokenize("1990-1995") == ["1990", "1995"]
        assert tokenize("5-year, 3.5% and -2") == ["5", "year", "3.5%", "and", "-2"]

    def test_spaceless_script_detection(self) -> None:
        assert is_spaceless_script("東京電力")
        assert is_spaceless_script("서울")
        assert not is_spaceless_script("서울 특별시")
        assert not is_spaceless_script("Acme")
        assert is_spaceless_script("กรุงเทพ")
        assert is_spaceless_script("ພາສາລາວ")
        assert not is_spaceless_script("ירושלים")

    def test_the_scripts_token_f1_reads_by_script(self) -> None:
        # The dataset flag the scoring check reads: the tokenizations
        # differ on these scripts' text only.
        for text in ("東京", "서울", "กรุงเทพ", "ירושלים", "القاهرة"):
            assert tokenized_by_script(text), text
        for text in ("Acme Corp", "Москва", "दिल्ली", "Hà Nội"):
            assert not tokenized_by_script(text), text


class TestSpacelessScriptsAndUnitExponents:
    """Documented branches no other test reaches: a phrase of a script
    written without spaces matched across spacing, and a unit symbol's
    exponent after a bare number."""

    @pytest.mark.parametrize(
        ("phrase", "text"),
        [
            # Thai, Lao, Myanmar and Khmer put no space between words: a
            # spaced phrase matches the unspaced text, and the reverse.
            ("กรุง เทพ", "เขาอยู่ที่กรุงเทพมหานคร"),
            ("ราคา 500 บาท", "ราคา500บาท"),
            ("กรุงเทพ", "อยู่ที่ กรุง เทพ"),
            ("ລາວ ໃຕ້", "ລາວໃຕ້"),
            ("မြန်မာ နိုင်ငံ", "မြန်မာနိုင်ငံ"),
            ("ភ្នំ ពេញ", "ភ្នំពេញ"),
        ],
        ids=["thai", "thai-number", "thai-reverse", "lao", "myanmar", "khmer"],
    )
    def test_spaced_phrase_matches_unspaced_text(self, phrase: str, text: str) -> None:
        assert phrase_in_text(phrase, text)

    @pytest.mark.parametrize(
        ("phrase", "text", "expected"),
        [
            # An exponent continues the unit symbol: "km2" is "km²".
            ("5", "The area is 5km2.", True),
            ("5", "The volume is 5km3.", True),
            ("120", "면적은 120m2 이다", True),
            # A letter after the exponent makes it no unit symbol.
            ("5", "The code is 5km2x.", False),
        ],
    )
    def test_unit_symbol_exponent(self, phrase: str, text: str, expected: bool) -> None:
        assert phrase_in_text(phrase, text) is expected

    @pytest.mark.parametrize(
        ("phrase", "text", "language", "expected"),
        [
            # A unit symbol matches glued to its number or spaced from it,
            # on either side, as "%" and the Korean units do.
            ("8,848.86m", "It is 8,848.86 m tall.", "en", True),
            ("8,848.86 m", "It is 8,848.86m tall.", "en", True),
            ("5km", "about 5 km away", "en", True),
            ("5 km", "about 5km away", "en", True),
            ("130TW", "130 TW of power", "en", True),
            ("5 kg", "It weighs 5kg.", "en", True),
            ("−40 °C", "It fell to -40°C.", "en", True),
            ("-40°C", "It fell to −40 °C.", "en", True),
            # The spaced unit may carry a Korean particle.
            ("8,848.86m", "높이는 8,848.86 m이다.", "ko", True),
            # A bare gold number still matches a spaced unit.
            ("5", "about 5 km away", "en", True),
            # Read as written: "5 M" is five million, no unit.
            ("5m", "5 M", "en", False),
            ("5 m", "5 M dollars", "en", False),
            # A longer letter run or another exponent is another symbol.
            ("5km", "5 kmh", "en", False),
            ("5km", "5 km2", "en", False),
            # A sum of money's letters are its magnitude.
            ("5m", "$5 m", "en", False),
        ],
    )
    def test_unit_symbol_spacing(
        self, phrase: str, text: str, language: str, expected: bool
    ) -> None:
        assert phrase_in_text(phrase, text, language) is expected

    @pytest.mark.parametrize(
        ("phrase", "text", "expected"),
        [
            # A glued capital magnitude is no unit, on either side: "5M" is
            # five million, "5 m" and "5m" five metres.
            ("5 m", "It was 5M.", False),
            ("5M", "It was 5 m.", False),
            ("5m", "It was 5M.", False),
            ("5M", "It was 5m.", False),
            ("300 m", "It is 300M high.", False),
            ("10 g", "It holds 10G.", False),
            # The same letters in the same case still match.
            ("5M", "It was 5M.", True),
            ("5k", "about 5K", True),
            ("$5m", "It cost $5M.", True),
            # The words after a spaced unit count.
            ("5 km north", "It is 5 km south.", False),
            ("5 km north", "It is 5 km north.", True),
            ("8,848.86 m high", "Everest is 8,848.86m high.", True),
            ("8,848.86 m high", "Everest is 8,848.86m low.", False),
        ],
    )
    def test_unit_symbol_case_on_both_sides(
        self, phrase: str, text: str, expected: bool
    ) -> None:
        assert phrase_in_text(phrase, text, "en") is expected

    @pytest.mark.parametrize(
        ("phrase", "text", "expected"),
        [
            # A compound unit matches glued or spaced, either way round,
            # and its slash is kept: "m/s" is not "ms".
            ("120 km/h", "at 120km/h", True),
            ("120km/h", "at 120 km/h", True),
            ("10 km/s", "at 10km/s", True),
            ("5 kg/m3", "about 5kg/m3", True),
            ("10 m/s", "at 10m/s", True),
            ("3 m/s2", "at 3m/s2", True),
            ("10 m/s", "in 10 ms", False),
            ("10 ms", "at 10 m/s", False),
            # A bare number still matches before one; another symbol is
            # another unit.
            ("120", "at 120 km/h", True),
            ("10 km", "at 10 km/h", False),
            ("120 km/h", "at 120 KM/H", False),
            # The hour and the second alone are not read ("4th", "1990s").
            ("2 h", "for 2h", False),
        ],
    )
    def test_compound_unit_symbol(self, phrase: str, text: str, expected: bool) -> None:
        assert phrase_in_text(phrase, text, "en") is expected

    @pytest.mark.parametrize(
        ("phrase", "text", "language", "expected"),
        [
            # A unit, simple or compound, ends where Korean or Japanese
            # text starts, glued to it or spaced from its number.
            ("10 m/s", "속도는 10m/s이다.", "ko", True),
            ("10m/s", "속도는 10m/s이다.", "ko", True),
            ("5 m/s", "5 m/s로 제한됩니다.", "ko", True),
            ("120 km/h", "시속 120km/h로 달린다.", "ko", True),
            ("2 kg/m3", "밀도는 2kg/m3입니다.", "ko", True),
            ("15 km/h", "속도는 15 km/h입니다.", "ko", True),
            ("120 km/h", "時速120km/hです。", "ja", True),
            ("18 m/s", "先端速度は18 m/sに達する。", "ja", True),
            ("42 kg", "重さは 42 kgです。", "ja", True),
            ("85 °C", "温度は85 °Cに保たれた。", "ja", True),
            # Japanese writes the number glued to the word before it.
            ("42 kg", "重さは42 kgです。", "ja", True),
            ("42 kg", "重さは約42kgです。", "ja", True),
            ("42 kg", "約42kgです。", "ja", True),
            ("42", "重さは42 kgです。", "ja", True),
            ("42", "重さは 42 kgです。", "ja", True),
            ("5 km", "ระยะทาง5kmครับ", "th", True),
            # Still another unit, or no unit, in another case or with a
            # slash: "m/s" is not "ms", "m" not "m/s", "kg" not "kg/m3".
            ("10 m/s", "속도는 10ms이다.", "ko", False),
            ("10 m", "속도는 10m/s이다.", "ko", False),
            ("42 kg", "密度は42kg/m3です。", "ja", False),
            ("5 m", "長さは5Mです。", "ja", False),
            ("5M", "長さは5 mです。", "ja", False),
            ("120 km/h", "時速120KM/Hです。", "ja", False),
            # A Hangul letter before a number is part of its word.
            ("3 m", "제3m이다", "ko", False),
        ],
    )
    def test_unit_before_unspaced_text(
        self, phrase: str, text: str, language: str, expected: bool
    ) -> None:
        assert phrase_in_text(phrase, text, language) is expected

    @pytest.mark.parametrize(
        ("phrase", "text", "later", "same_script", "language"),
        [
            # A unit glued to the number or spaced from it, a compound one,
            # the degree sign, a sum of money and the bare number.
            ("5kg", "重量为5kg的产品由{}提供。", "AWS", "公司", "zh"),
            ("5 kg", "重量为 5 kg的产品由{}提供。", "AWS", "公司", "zh"),
            ("200ms", "延迟为200ms低于{}要求。", "SLA", "服务", "zh"),
            ("300km/h", "最高速度は300km/hで{}は2基です。", "CPU", "装置", "ja"),
            ("135°", "角度は135°で{}との間です。", "AB", "二点", "ja"),
            ("5", "距離は5kmで{}の近くです。", "AWS", "駅", "ja"),
            ("$5m", "費用は$5mで{}が支払う。", "AWS", "会社", "ja"),
            ("5kg", "น้ำหนัก5kgของ{}", "AWS", "บริษัท", "th"),
            ("5kg", "무게는 5kg이고{}가 옮긴다.", "AWS", "회사", "ko"),
            ("3", "모두 3명이고{}가 뽑았다.", "AWS", "회사", "ko"),
        ],
    )
    def test_a_later_word_leaves_the_unit_before_unspaced_text(
        self, phrase: str, text: str, later: str, same_script: str, language: str
    ) -> None:
        # Regression: a Latin word anywhere later in the unspaced run hid
        # the amount; one of the text's own script did not.
        assert phrase_in_text(phrase, text.format(same_script), language) is True
        assert phrase_in_text(phrase, text.format(later), language) is True

    @pytest.mark.parametrize(
        ("phrase", "text", "language"),
        [
            # The character after the symbol still decides: another unit, a
            # magnitude in capitals or letters that are no unit.
            ("5m", "速度为5m/s的产品由AWS提供。", "zh"),
            ("5 m", "費用は5Mで、AWSが支払う。", "ja"),
            ("5", "費用は5kで、AWSが支払う。", "ja"),
            ("5kg", "重量为5kgs的产品由AWS提供。", "zh"),
            ("5m", "費用は$5m/sでAWSが支払う。", "ja"),
        ],
    )
    def test_another_unit_before_unspaced_text_is_no_match(
        self, phrase: str, text: str, language: str
    ) -> None:
        assert phrase_in_text(phrase, text, language) is False

    @pytest.mark.parametrize(
        ("phrase", "text", "expected"),
        [
            # Regression: a phrase with a unit was not looked for inside a run
            # of unspaced text, so other words around it hid it.
            ("600 °C 以上", "耐熱温度は600 °C 以上です。", True),
            ("200 km/h 以上", "最高速度は200 km/h 以上まで上がる。", True),
            (
                "超过73 °C (163 °F)",
                "食物加热到超过73 °C (163 °F)，可以去除细菌。",
                True,
            ),
            ("MX-60J", "新しいMX-60J型です。", True),
            # Nor beside a symbol, which is no part of a word.
            ("14 mm", "大きさは14mm×12mmです。", True),
            ("12 mm", "大きさは14mm×12mmです。", True),
            ("2 cm", "尺寸可调±2cm左右。", True),
            ("10 mm", "目標値は+10mmから", True),
            # The symbol is read in its case and to its end, as everywhere.
            ("5 m 以上", "長さは5M以上です。", False),
            ("5 m 以上", "速度は5m/s以上です。", False),
            ("5 m 以上", "面積は5m2以上です。", False),
            ("5 m 以上", "長さは15m以上です。", False),
            ("5 °C 以上", "気温は-5°C以上です。", False),
            # A phrase without a unit is found in either case.
            ("mx series", "新しいMX Series型です。", True),
            ("5 m", "大きさは5m/s×3sです。", False),
            ("5 N", "大きさは5N·m×3です。", False),
            # Nor is the second part of a compound unit a word.
            ("s", "風速は5m/sです。", False),
        ],
    )
    def test_a_phrase_with_a_unit_inside_unspaced_text(
        self, phrase: str, text: str, expected: bool
    ) -> None:
        assert phrase_in_text(phrase, text) is expected

    @pytest.mark.parametrize(
        ("phrase", "text", "expected"),
        [
            # Regression: a Hebrew or Arabic prefix written onto the number
            # hid an amount, its unit glued to the number or spaced from it.
            ("104 km", "הוא ב104 km.", True),
            ("104km", "הוא ב104km.", True),
            ("104 km", "הוא ב104km.", True),
            ("16 GB", "לשרת יש כ-16 GB זיכרון.", True),
            ("30°C", "הטמפרטורה עולה ל-30 °C.", True),
            ("104 km/h", "המהירות היא כ-104 km/h.", True),
            ("100-300 km", "המרחק הוא כ-100-300 km.", True),
            ("5 GB", "سعة التخزين و5 GB إضافية.", True),
            ("5 GB", "بسعة تبلغ بـ5GB.", True),
            # The unit is read in its case and to its end, as everywhere, and
            # the number from its first digit.
            ("5 m", "הוא ב5M.", False),
            ("5 M", "הוא ב5 m.", False),
            ("104 km", "המהירות היא כ-104 km/h.", False),
            ("4 km", "הוא ב104 km.", False),
            # Letters that are no run of prefixes are a word.
            ("5 km", "דגם קב5 km.", False),
            # The prefix is no part of the number in a gold either.
            ("כ-104 km", "המרחק הוא 104 km.", True),
            ("ב-1990", "החברה נוסדה בשנת 1990.", True),
            ("9–18", "تتراوح أعمارهن بين 9 و18 عاماً.", True),
            ("ב5", "הוא 15.", False),
            # Nor of a sum of money, whose letters are its magnitude.
            ("כרטיס $5", "כרטיס ב$5.", True),
            ("כרטיס $6", "כרטיס ב$5.", False),
            ("5 m", "הוא ב$5m.", False),
            # A word keeps the letters it starts with, a prefix's or not.
            ("3 שלום", "אמר 3 שלום.", True),
            ("3 שלום", "אמר 3 כלום.", False),
            ("מק5 3", "דגם ק5 3.", False),
        ],
    )
    def test_an_amount_after_a_prefix(
        self, phrase: str, text: str, expected: bool
    ) -> None:
        assert phrase_in_text(phrase, text) is expected

    @pytest.mark.parametrize(
        ("phrase", "text", "expected"),
        [
            # The SI writes the litre "l" or "L", prefixed too.
            ("5 L", "It holds 5 l.", True),
            ("5 l", "It holds 5L.", True),
            ("250 mL", "a 250 ml cup", True),
            ("300 L/h", "at 300 l/h", True),
            ("12 L", "용량은 12 l입니다.", True),
            # Every other symbol keeps its case: milli is not mega.
            ("5 ml", "It holds 5 Ml.", False),
            ("5 L", "It holds 5 L/h.", False),
        ],
    )
    def test_litre_in_either_case(self, phrase: str, text: str, expected: bool) -> None:
        assert phrase_in_text(phrase, text) is expected

    @pytest.mark.parametrize(
        "text",
        [
            # A slash before letters that are no unit symbol makes no
            # compound: "km/day" is one letter run, as "mph" is.
            "It is 5km/day.",
            "It is 5m/x.",
            "It is 5mph.",
        ],
    )
    def test_no_compound_before_other_letters(self, text: str) -> None:
        assert not phrase_in_text("5", text)

    @pytest.mark.parametrize(
        ("answer", "gold", "f1"),
        [
            # A Korean unit and a particle of the closed class after a
            # gold number (token F1's strict reading): the number alone.
            ("2024년에", "2024", 1.0),
            ("3명이", "3", 1.0),
            ("7%만이", "7%", 1.0),
            # A magnitude numeral changes the value: it stays a token.
            ("3억", "3", 2 / 3),
        ],
    )
    def test_strict_korean_unit_and_particle(
        self, answer: str, gold: str, f1: float
    ) -> None:
        assert token_f1(answer, gold) == pytest.approx(f1)


class TestLoneLetters:
    @pytest.mark.parametrize("text", ["Type-A", "TypeA", "type-a", "TYPE-a"])
    def test_dashed_forms_are_one_token_in_either_case(self, text: str) -> None:
        assert tokenize(text) == ["typea"]

    @pytest.mark.parametrize(
        ("phrase", "text", "expected"),
        [
            ("Type-A", "type-a is used", True),
            ("type-a", "Type-A is used", True),
            ("Type-A", "Type-B is used", False),
            ("Plan B", "switch to plan B.", True),
            ("vendor", "the contract a vendor signed", True),
            ("C++", "written in C++ and C#", True),
            # "+" and "#" before a word are no part of it.
            ("5%", "growth of +5% a year", True),
            ("1", "the #1 song", True),
            # A space before a lone capital is not deleted: the letter is a
            # word (or an article) of its own, as in lowercase text.
            ("yes", "Yes I agree with that", True),
            ("Vitamin A", "low vitamin a levels", True),
            ("Plan B", "they chose plan b", True),
            ("Vendor", "the Vendor I contacted", True),
        ],
    )
    def test_matching(self, phrase: str, text: str, expected: bool) -> None:
        assert phrase_in_text(phrase, text) is expected

    @pytest.mark.parametrize(
        ("compound", "text", "language"),
        [
            ("Type-A", "정답은 Type-A입니다.", "ko"),
            ("Type-A", "答えはType-Aです。", "ja"),
            ("K-POP", "日本のK-POPは人気だ。", "ja"),
            ("AT-X", "在AT-X播出。", "zh"),
            ("B-29", "美国的B-29轰炸机", "zh"),
            ("X-ray", "ผลX-rayปกติ", "th"),
            # After a letter with a mark on it: a variation selector.
            ("B-29", "辻\U000e0100B-29を撮影", "ja"),
        ],
    )
    def test_text_without_spaces_ends_a_lone_letter(
        self, compound: str, text: str, language: str
    ) -> None:
        # Regression: the letter was part of the word of the other script it
        # touches, so the dash was a space there and nothing in the gold.
        first, second = compound.split("-")
        assert phrase_in_text(compound, text, language) is True
        assert phrase_in_text(first + second, text, language) is True
        # As between spaces: a part of the compound is another word.
        for part in (first, second, f"{first}-Z", f"Z-{second}"):
            assert phrase_in_text(part, text, language) is False

    @pytest.mark.parametrize(
        ("phrase", "text", "expected"),
        [
            # Of two letters or more, a word of its own, first in the text or
            # after another word.
            ("EU", "EU-27 members agreed.", True),
            ("27", "EU-27 members agreed.", True),
            ("AI", "Our AI-based tools", True),
            # A lone letter after another word.
            ("ray", "An X-ray is used.", False),
            ("X-ray", "An X-ray is used.", True),
        ],
    )
    def test_a_word_beside_a_dash(self, phrase: str, text: str, expected: bool) -> None:
        assert phrase_in_text(phrase, text, "en") is expected

    @pytest.mark.parametrize("letter", ["ß", "ẞ"])
    def test_a_lone_letter_the_case_fold_doubles_stays_one_token(
        self, letter: str
    ) -> None:
        # Regression: folded, the text split at the dash ("ss 5"), and as
        # written it did not ("ß5"), so a number it does not state raised.
        text = f"Teil {letter}-5 gilt, Teil 6 nicht."
        assert phrase_in_text("7", text, "de") is False
        assert phrase_in_text("5", text, "de") is False
        assert phrase_in_text("6", text, "de") is True
        assert phrase_in_text(f"{letter}-5", text, "de") is True

    def test_a_letter_before_a_sign_is_no_article(self) -> None:
        # "A$5" is one word, as "US$5" is, and "A+" a grade.
        assert phrase_in_text("A$5 million", "It cost A$5 million.", "en") is True
        assert phrase_in_text("A$5 million", "It cost 5 million.", "en") is False
        assert phrase_in_text("A+", "The grade is A+.", "en") is True
        assert phrase_in_text("A+", "The grade is B+.", "en") is False
        assert tokenize("a vendor, the A") == ["vendor"]

    def test_a_spaced_lone_capital_stays_its_own_word(self) -> None:
        assert tokenize("Yes I agree") == ["yes", "i", "agree"]
        assert tokenize("Vitamin A") == tokenize("vitamin a")

    @pytest.mark.perf
    def test_many_dashes_normalize_in_linear_time(self) -> None:
        # Each dash once sliced the whole text: 4,000 dashes in 70 KB took
        # seconds. Linear, it takes milliseconds; the bound only catches a
        # quadratic regression. CPU time: a busy runner delays the process,
        # it does not add to it.
        text = "word-" * 4_000 + "x" * 50_000
        started = time.process_time()
        tokens = tokenize(text)
        assert time.process_time() - started < 1.0
        assert tokens.count("word") == 4_000

    def test_many_dashes_normalize_to_words(self) -> None:
        # The timing check's input, on every run: its result.
        tokens = tokenize("word-" * 4_000 + "x" * 50_000)
        assert tokens.count("word") == 4_000


class TestRangeMarks:
    """A range's mark, a dash or a tilde, separates its two numbers whatever
    unit or currency sign it touches; only a dash that no number comes
    before is a sign."""

    @pytest.mark.parametrize(
        ("text", "ends", "joined", "language"),
        [
            # A tilde of either width, as Korean, Japanese, Chinese and Thai
            # write a range.
            ("장학생은 200~300명이다.", ("200", "300명"), "200300명", "ko"),
            ("期間は10〜20分ごとです。", ("10", "20分"), "1020分", "ja"),
            ("水温为23～28℃。", ("23", "28℃"), "2328℃", "zh"),
            ("ราคา100~200บาท", ("100", "200บาท"), "100200บาท", "th"),
            ("행사는 5월 3일~5일이다.", ("5월 3일", "5일"), "35일", "ko"),
            # A currency sign after the dash, or on both numbers.
            ("The fee is $5-$10 a month.", ("$5", "$10"), "$510", "en"),
            ("Rent is $1,000–$1,500.", ("$1,000", "$1,500"), "$10001500", "en"),
            ("It cost $5M-$10M.", ("$5M", "$10M"), "$5M10M", "en"),
            ("요금은 ₩5,000-₩10,000이다.", ("₩5,000", "₩10,000"), "500010000", "ko"),
            ("It costs 5€-10€.", ("5€", "10€"), "510€", "en"),
            # A percent, a degree, a minute, an ordinal's dot and a doubtful
            # year before it, glued to the number or a space apart.
            ("The fee is 5%-10% of it.", ("5%", "10%"), "510%", "en"),
            ("The fee is 5 %–10 % of it.", ("5 %", "10 %"), "510%", "en"),
            ("It ranges 10°C-15°C.", ("10°C", "15°C"), "1015°C", "en"),
            ("Es sind 10 °C–15 °C.", ("10 °C", "15 °C"), "1015 °C", "de"),
            ("位於東經103°36'-104°45'。", ("104°45'",), "36104°45'", "zh"),
            ("Vom 27.–29. Oktober.", ("29. Oktober",), "2729 Oktober", "de"),
            ("He lived 1583?–1636.", ("1583", "1636"), "15831636", "en"),
            # A one-letter unit that both numbers write.
            ("It is 5 m-10 m wide.", ("5 m", "10 m"), "5 m10 m", "en"),
            ("It is 120km/h-150km/h.", ("120km/h", "150km/h"), "120km/h150km/h", "en"),
        ],
    )
    def test_a_range_states_both_ends(
        self, text: str, ends: tuple[str, ...], joined: str, language: str
    ) -> None:
        for end in ends:
            assert phrase_in_text(end, text, language) is True, end
            if end[0].isdigit():
                assert phrase_in_text(f"-{end}", text, language) is False, end
        assert phrase_in_text(joined, text, language) is False

    @pytest.mark.parametrize(
        ("text", "numbers"),
        [
            ("5%-10%", {5, 10}),
            ("5 %–10 %", {5, 10}),
            ("10°C-15°C", {10, 15}),
            ("$5-$10", {5, 10}),
            ("5€-10€", {5, 10}),
            ("5kg-10kg", {5, 10}),
            ("5 kg-10 kg", {5, 10}),
            ("475 BC-221 BC", {475, 221}),
            ("1014 م-1078 م", {1014, 1078}),
            ("3~5명", {3, 5}),
            # The second number keeps a sign of its own.
            ("-10~-5도", {-10, -5}),
            ("5%--3%", {5, -3}),
            ("−5%-−3%", {-5, -3}),
            ("-10°C--5°C", {-10, -5}),
            ("温度为-10℃~-5℃", {-10, -5}),
            # A dash after a space, an opening mark or a separator is a sign.
            ("5% -3%", {5, -3}),
            ("5 (-3)", {5, -3}),
        ],
    )
    def test_a_range_of_two_units_states_two_numbers(
        self, text: str, numbers: set[float]
    ) -> None:
        assert stated_numbers(text) == numbers

    @pytest.mark.parametrize(
        ("phrase", "text", "expected"),
        [
            # Another word after the number is no unit of a range: a name
            # stays one token, and its number is none.
            ("V-2", "In 1944 V-2 rockets fell.", True),
            ("V-2", "In 1944 V-20 rockets fell.", False),
            ("T-44", "It built 300 T-44 tanks.", True),
            ("5 m-10 miles", "It is 5 m-10 miles.", True),
            # A unit in another case, and an end with a sign of its own.
            ("10 M", "It grew 5 m-10 M.", True),
            ("-5°C", "Between -10°C--5°C.", True),
            ("-5℃", "温度范围为-10℃~-5℃。", True),
            # A dash or a tilde before a mark, and one written twice.
            ("Acme", "Acme-(Vendor) signed.", True),
            ("Vendor", "Acme--Vendor signed.", True),
            ("rock 'n' roll", "They play rock-'n'-roll.", True),
            ("5%", "eine 5%-ige Lösung", True),
        ],
    )
    def test_a_dash_between_words(self, phrase: str, text: str, expected: bool) -> None:
        assert phrase_in_text(phrase, text) is expected

    def test_a_name_before_a_dash_states_no_number(self) -> None:
        assert stated_numbers("In 1944 V-2 rockets fell.") == {1944}
        assert stated_numbers("It built 300 T-44 tanks.") == {300}
        assert stated_numbers("It has 5 COVID-19 wards.") == {5}

    def test_a_tilde_range_equals_a_dash_range(self) -> None:
        assert normalize_answer("3~5명") == normalize_answer("3-5명") == "3 5명"
        assert normalize_answer("~5") == "5"
        assert normalize_answer("A~Z") == normalize_answer("A-Z") == "az"


class TestArabicNumberSigns:
    """The percent sign, the separators and the comma an Arabic number is
    written with read as the ASCII ones."""

    @pytest.mark.parametrize(
        ("phrase", "text", "expected"),
        [
            ("51.6%", "بلغت النسبة 51.6٪ في ذلك العام.", True),
            ("51.6٪", "بلغت النسبة 51.6% في ذلك العام.", True),
            ("51.6", "بلغت النسبة 51.6٪ في ذلك العام.", False),
            ("40 %", "تتراوح بين 20٪-40 ٪ منها", True),
            ("3.5", "بلغت القيمة ٣٫٥ في المتوسط.", True),
            ("35", "بلغت القيمة ٣٫٥ في المتوسط.", False),
            ("1,250", "عدد الموظفين ١٬٢٥٠ موظفًا.", True),
            ("1250", "عدد الموظفين 1٬250 موظفًا.", True),
            ("250", "عدد الموظفين 1٬250 موظفًا.", False),
            # The comma groups thousands or writes a decimal, as "," does.
            ("1770", "يبلغ طوله 1،770 كيلومتر.", True),
            ("770", "يبلغ طوله 1،770 كيلومتر.", False),
            ("96,4%", "فاز بنسبة 96،4٪ من الأصوات.", True),
            ("964", "فاز بنسبة 96،4 من الأصوات.", False),
            # Elsewhere it is punctuation, with no digit on either side.
            ("42", "عددهم 42، منهم 5 نساء.", True),
        ],
    )
    def test_a_gold_in_either_sign(
        self, phrase: str, text: str, expected: bool
    ) -> None:
        assert phrase_in_text(phrase, text, "ar") is expected

    @pytest.mark.parametrize(
        ("text", "numbers"),
        [
            ("بلغت القيمة ٣٫٥ في المتوسط.", {3.5}),
            ("عدد الموظفين ١٬٢٥٠ موظفًا.", {1250}),
            ("يبلغ عدد سكانها 1،065،601 نسمة.", {1065601}),
            ("يبلغ طوله 1،770 كيلومتر (1،100 ميل).", {1770, 1100}),
            ("بلغت النسبة 51.6٪.", {51.6}),
            ("عددهم 42، منهم 5 نساء.", {42, 5}),
        ],
    )
    def test_the_number_written(self, text: str, numbers: set[float]) -> None:
        # Regression: "1،770" read as 1 and 770, "٣٫٥" as 3 and 5.
        assert stated_numbers(text, "ar") == numbers

    def test_exact_match_reads_the_same_value(self) -> None:
        assert normalize_answer("٥١٫٦٪", "ar") == normalize_answer("51.6%") == "51.6%"
        assert normalize_answer("5،7", "ar") == normalize_answer("5,7")
        assert normalize_answer("1،200", "ar") == normalize_answer("1200")


class TestDigitGroups:
    """Digits grouped in threes are one number whatever groups them: a
    comma, a thin, no-break or narrow no-break space, or a plain one, which
    separates two numbers too; and so are India's groups of two."""

    @pytest.mark.parametrize(
        ("phrase", "text", "language", "expected"),
        [
            # Regression: only the no-break kinds joined the digits, so a
            # gold typed with one was not in an answer with plain spaces.
            ("17\u00a0786\u00a0419", "Население 17 786 419 человек.", "ru", True),
            ("17 786 419", "Население 17\u00a0786\u00a0419 человек.", "ru", True),
            ("12 500 euros", "Il coûte 12\u202f500 euros.", "fr", True),
            ("1 311,94 km²", "Pinta-ala on 1\u00a0311,94 km².", "fi", True),
            ("12 500 euros", "Il coûte 12500 euros.", "fr", True),
            ("12,500", "Il coûte 12 500 euros.", "fr", True),
            ("3 500円", "価格は3,500円です", "ja", True),
            ("29.530\u00a0589日", "約29.530 589日である", "ja", True),
            ("-3 500", "La valeur est -3500.", "fr", True),
            ("3 500", "La valeur est -3500.", "fr", False),
            # Two numbers as well, with a plain space only.
            ("500", "Il coûte 12 500 euros.", "fr", True),
            ("500", "Il coûte 12\u202f500 euros.", "fr", False),
            ("800 342 1119", "Call 800-342-1119.", "en", True),
            # Part of another number, or no group of three.
            ("2 500", "Il coûte 12 500 euros.", "fr", False),
            ("2012500", "In 2012 500 people came.", "en", False),
            ("125000", "Rooms 12 5000 and 12 50.", "en", False),
            # India's grouping: the last three digits, then twos.
            ("500,000", "The fund holds 5,00,000 rupees.", "en", True),
            ("5,00,000", "The fund holds 500000 rupees.", "en", True),
            ("415,000", "एकूण ४,१५,००० चौरस किलोमीटर", "hi", True),
            ("12,500,000", "It cost 1,25,00,000, a record.", "en", True),
            ("500,000", "آبادی ۵٬۰۰٬۰۰۰ ہے", "ar", True),
            ("500,000", "जनसंख्या 5,00,000.50 थी", "hi", False),
            ("5", "The fund holds 5,00,000 rupees.", "en", False),
            ("00,000", "The fund holds 5,00,000 rupees.", "en", False),
            # Commas that group no number so: a list of numbers.
            ("111219", "Triples such as (11,12,19) fit.", "en", False),
            ("1012345678", "Lines 10,12,345,678 differ.", "en", False),
            ("201412100", "Codes 2014,12,100 match.", "en", False),
            ("20112100", "Rooms 201,12,100 are free.", "en", False),
        ],
    )
    def test_a_gold_in_any_grouping(
        self, phrase: str, text: str, language: str, expected: bool
    ) -> None:
        assert phrase_in_text(phrase, text, language) is expected

    @pytest.mark.parametrize(
        ("text", "numbers"),
        [
            ("5,00,000", {500000}),
            ("४,१५,००० चौरस किलोमीटर", {415000}),
            ("آبادی ۵٬۰۰٬۰۰۰ ہے", {500000}),
            ("-1,25,00,000.5", {-12500000.5}),
            ("1,00,000-5,00,000 people", {100000, 500000}),
            ("(11,12,19)", set()),
            ("1.10,20,300", set()),
        ],
    )
    def test_the_number_in_india_s_grouping(
        self, text: str, numbers: set[float]
    ) -> None:
        assert stated_numbers(text) == numbers

    def test_exact_match_reads_india_s_grouping(self) -> None:
        assert normalize_answer("5,00,000") == normalize_answer("500,000")


class TestCurrencySigns:
    """Every currency sign is read as the dollar sign is: a number is in a sum
    whatever its sign, and a sum in the same one wherever its sign stands."""

    @pytest.mark.parametrize(
        ("phrase", "text", "language", "expected"),
        [
            # Regression: only "$" was no part of the number it touches.
            ("1,250", "It cost €1,250.", "en", True),
            ("€1,250", "It cost 1,250 €.", "en", True),
            ("1,250€", "It cost € 1,250.", "en", True),
            ("¥5", "価格は5¥です", "ja", True),
            ("5", "가격은 5€이다.", "ko", True),
            ("5", "המחיר ב₪5.", "he", True),
            ("₹5,00,000", "The fee is 500000 rupees.", "en", True),
            ("15", "価格は¥15です", "ja", True),
            ("5", "価格は¥15です", "ja", False),
            # The sign of a script that writes no space, or starts a word.
            ("฿100", "ราคา100฿ครับ", "th", True),
            ("€100", "ราคา฿100ครับ", "th", False),
            ("៛100", "តម្លៃ100៛", "km", True),
            ("৳500", "দাম ৫০০৳", "bn", True),
            # Regression: a sum was in one of another currency.
            ("$1,250", "It cost 1,250 €.", "en", False),
            ("$5", "価格は¥5です", "ja", False),
            ("$5", "It cost £5, or $6.", "en", False),
            # After its number a sign ends the word.
            ("5 €", "Es kostet 5€/kg.", "de", True),
            ("5 kg", "Es kostet 5$/kg.", "de", False),
            ("500 $", "Il coûte 500$US.", "fr", True),
            ("510", "Pay 5$10 now.", "en", False),
            # Between two numbers it is of the one it touches, or of the next.
            ("5", "Pay 5$ 10 times.", "en", True),
            ("€440", "In 2007 $ 440 was paid.", "en", False),
            ("2007", "In 2007 $ 440 was paid.", "en", True),
            ("10€", "5 € 10 €", "en", True),
            # Around a formula it is no currency sign.
            ("5 km", "The run is $5$ km long.", "en", True),
            ("-5 °C", "It fell to $-5°C$.", "en", True),
            ("10⁶", "about 10$^6$ cells", "en", True),
            ("€5", "It costs $5-$10.", "en", False),
            ("€5", "It costs $5 and $x$ more.", "en", False),
            ("€5", "It costs $ 5, no 7$ more.", "en", False),
            ("5 $", "Il coûte 5$/kg, puis 6$/kg.", "fr", True),
            ("$5 million", "US$5 million (then US$ 6)", "en", True),
            # A price without cents, and a sum with its plus sign.
            ("5,- €", "Es kostet 5 €.", "de", True),
            ("€5", "Es kostet 5,\u2013 € netto.", "de", True),
            ("$5", "Es kostet 5,\u2013 € netto.", "de", False),
            ("€5", "The change was €+5.", "en", True),
            ("$5", "The change was €+5.", "en", False),
            # On the multiplier that ends the number.
            ("€5万", "价格是5万€。", "zh", True),
            ("$5万", "价格是5万€。", "zh", False),
            ("5만 €", "가격은 5만€이다.", "ko", True),
            # After letters it starts the number, spaced from it or not.
            ("US$500", "It costs US$ 500.", "en", True),
            ("US", "It costs US$ 500.", "en", False),
            ("A$5 million", "It cost A$ 5 million.", "en", True),
            ("5M", "費用は5M€です", "ja", True),
            # A sum is no measure, and its letters are its magnitude.
            ("$5", "It is 5 km long.", "en", False),
            ("5 €", "It is 5 km long.", "en", False),
            ("5", "It cost €5m.", "en", False),
            ("$5m", "It cost 5m dollars.", "en", True),
            # With its minus sign.
            ("€-5", "The change was -5 €.", "en", True),
            ("5", "The change was €-5.", "en", False),
            ("-5", "The change was €-5m.", "en", False),
            ("$-5", "The change was € -5.", "en", False),
            # On no number.
            ("€", "The sign is €.", "en", True),
        ],
    )
    def test_a_sum_in_an_answer(
        self, phrase: str, text: str, language: str, expected: bool
    ) -> None:
        assert phrase_in_text(phrase, text, language) is expected

    def test_exact_match_reads_a_sign_where_it_stands(self) -> None:
        assert normalize_answer("$1,250") == "1250"
        assert normalize_answer("€1,250") == "€1250"
        assert normalize_answer("1,250 €") == "1250 €"


class TestMarksBetweenWords:
    """What separates two words where no space does: every punctuation mark
    but those written inside a word or a value."""

    def test_every_other_mark_ends_the_word_it_touches(self) -> None:
        # Regression: only brackets and quotation marks did; any other mark
        # was deleted, gluing the two words ("ios、android" one word).
        marks = [
            ch
            for ch in map(chr, range(0x110000))
            if (ch in string.punctuation or unicodedata.category(ch)[0] == "P")
            # As the text is read (a full-width mark is its plain one).
            and unicodedata.normalize("NFKC", ch) == ch
        ]
        assert len(marks) > 700
        glued = {
            ch
            for ch in marks
            if not all(
                phrase_in_text(word, f"Acme{ch}Beta") for word in ("Acme", "Beta")
            )
        }
        # "+" and "#" ending a word are part of it ("C++", "C#").
        assert glued == set("'\u2019\u2032`./&@#+_^*\\\u05f3\u05f4")

    @pytest.mark.parametrize(
        ("phrase", "text", "language"),
        [
            # Chinese and Japanese write no space after a mark, so a name or
            # a number before one was glued to the next.
            ("Tim Cook", "苹果公司的CEO是Tim Cook，2011年上任。", "zh"),
            ("Tim Cook", "苹果CEO：Tim Cook。2011年上任。", "zh"),
            ("Android", "対応OSはiOS、Android、Windowsです。", "ja"),
            ("Windows", "対応OSはiOS・Android・Windowsです。", "ja"),
            ("Jordex Components", "Jordex Components、Isdex Tradingです。", "ja"),
            ("2010", "推出广播剧CD，2010年播放电视动画。", "zh"),
            ("8848 m", "平均值为8848 m；1999年公布的值为8850 m。", "zh"),
            ("21℃", "年平均気温が21℃、1月は11℃です。", "ja"),
            ("-5℃", "気温は3℃、-5℃です。", "ja"),
            ("$10", "费用为$5，$10。", "zh"),
            # Between two numerals, a Han one among them: no number goes on.
            ("1947年", "為聯合國的專門機構之一。1947年成立。", "zh"),
            ("1957", "人口达到84万，1957年超过100万人。", "zh"),
            ("第三", "银行排名第三）。2014年起上市。", "zh"),
            ("三江平原", "二、三江平原：也称三江低地。", "zh"),
            ("1622年", "人口は10.5万（1622年）です。", "ja"),
            ("-5°C", "排名第三、-5°C以下。", "zh"),
            ("第三", "排名第三、$10以下。", "zh"),
            ("3万", "价格为3万、$10以下。", "zh"),
            ("万博", "参加国は42、万博は成功した。", "ja"),
            # A gold that opens with a mark and one that writes it otherwise.
            ("「三国志」巻二", "彼は「三国志」巻二を読む。", "ja"),
            ("May 5 1990", "It opened on May 5, 1990.", "en"),
            # The dot of Japanese lists, between digits too.
            ("12連隊", "第11・12連隊が参加した。", "ja"),
            ("4", "剣道では3・4年生の頃に始める。", "ja"),
            ("SK", "참여사는 LG·SK이다.", "ko"),
            # The Korean letter and the operator typed for the middle dot.
            ("SK", "참여사는 LGㆍSK이다.", "ko"),
            ("정치 활동", "종교ㆍ정치 활동을 했다.", "ko"),
            ("의결 결과", "심의∙의결 결과를 알렸다.", "ko"),
            ("12:45", "営業は10：30、12：45です。", "ja"),
            # No space in any other script or layout.
            ("Beta", "Acme,Beta and Gamma", "en"),
            ("Tim Cook", "|CEO|Tim Cook|2011|", "en"),
            ("42", "|A|42|2024|", "en"),
            ("42", "Answer:42", "en"),
            ("0.05", "p=0.05", "en"),
            ("yes", "Well...yes", "en"),
            ("1576", "यह 22 बार फैला।1576 में", "hi"),
            ("تل", "تل؛حيفا", "ar"),
            ("אביב", "תל־אביב", "he"),
        ],
    )
    def test_a_mark_without_a_space_after_it(
        self, phrase: str, text: str, language: str
    ) -> None:
        assert phrase_in_text(phrase, text, language) is True

    @pytest.mark.parametrize(
        ("phrase", "text", "expected"),
        [
            # A mark written inside a word leaves it one word.
            ("AT&T", "AT&T는 통신사이다.", True),
            ("ATT", "AT&T merged.", True),
            ("AT", "AT&T merged.", False),
            ("US", "The U.S. Navy", True),
            ("TCP", "It uses TCP/IP.", False),
            ("tokens", "Set max_tokens.", False),
            ("example", "See example.com.", False),
            ("5 m2", "It is 5 m^2.", True),
            ("צהל", "צה״ל הודיע", True),
            ("Acme Works", "**Acme** Works", True),
            # A colon or a middle dot between two digits writes one value.
            ("12", "It opens at 12:45.", False),
            ("45", "It opens at 12:45.", False),
            ("12:45", "It opens at 12:45.", True),
            ("5", "5·18 민주화운동", False),
            ("911 테러", "9·11 테러 이후", True),
            ("6·25", "6‧25 전쟁은 1950년에 일어났다.", True),
            ("5·18", "5•18 민주화운동", True),
            # The dot of Japanese text writes one value too, or a list.
            ("5·18 민주화운동", "5・18 민주화운동은 광주에서 일어났다.", True),
            ("5・18 민주화운동", "5·18 민주화운동은 광주에서 일어났다.", True),
            ("6·7階", "レストランは6・7階にある。", True),
            ("7階", "レストランは6・7階にある。", True),
            ("5·18", "5･18 민주화운동", True),
            # The marks typed for the middle dot are it.
            ("5·18", "5ㆍ18 민주화운동", True),
            ("3·1운동", "3․1운동은 1919년에 일어났다.", True),
            # So does a prime, as the apostrophe typed for it.
            ("53°23'N", "It is at 53°23′N 1°28′W.", True),
            ("36", "It is at 50°11′36″ E.", False),
            ("8.06", "8.06·10^24 kg", False),
        ],
    )
    def test_a_mark_inside_a_word_or_a_value(
        self, phrase: str, text: str, expected: bool
    ) -> None:
        assert phrase_in_text(phrase, text) is expected

    @pytest.mark.parametrize(
        ("phrase", "text", "expected"),
        [
            # The first part of a product of units is no unit of the text.
            ("450 L", "ε = 450 L·mol−1·cm−1 here", False),
            ("5 N", "a torque of 5 N·m", False),
            ("500 kV", "a 500 kV·A transformer", False),
            ("8.3 J", "8.3 J·K−1 of heat", False),
            ("250N", "最大トルクは250N・mです", False),
            ("10 W", "at 10 W/(m·K)", False),
            ("450 L", "ε = 450 L·(mol·cm)−1 here", False),
            # The product is, whatever dot writes it, or none, and spaced
            # from its number or not; so is the number.
            ("450 L·mol−1·cm−1", "ε = 450 L·mol−1·cm−1 here", True),
            ("5 N·m", "a torque of 5N·m", True),
            ("5 Nm", "a torque of 5 N·m", True),
            ("660 N·m", "660 N⋅m of torque", True),
            ("250 N·m", "最大トルクは250N・mです", True),
            ("25.5 kgf·m", "최대토크는 25.5kgf·m이다", True),
            ("4186 J/(kg·K)", "it is 4186J/kg·K", True),
            ("250", "最大トルクは250N・mです", True),
            ("4186", "neste 4186J/(K·kg)", True),
            ("10 N·m", "5 N·m-10 N·m", True),
            # A dot with no unit symbol after it separates the items of a
            # list there too.
            ("5G", "5G·AI 융합", True),
            ("AWS", "2024 AWS·MS 비교", True),
            ("70 kg", "175 cm·70 kg·O형", True),
            ("8848 m", "8848 m・Acme", True),
            ("5 km", "서울 5 km·부산 10 km", True),
        ],
    )
    def test_the_dot_of_a_product_of_units(
        self, phrase: str, text: str, expected: bool
    ) -> None:
        assert phrase_in_text(phrase, text) is expected

    @pytest.mark.parametrize(
        ("phrase", "text", "expected"),
        [
            # A gold that is a unit alone is the one a number writes too: the
            # marks of a unit are read apart only after a number.
            ("km/h", "at 120 km/h", True),
            ("km/h", "a speed in km/h", True),
            ("km/h", "시속 120 km/h로 달렸다", True),
            ("kg/m³", "7,500 kg/m³", True),
            ("N·m", "a torque of 5 N·m", True),
            ("N·m", "the unit is N·m", True),
            ("W/(m·K)", "copper has 401 W/(m·K)", True),
            ("kW·h", "it used 5 kWh", True),
            ("km/h (peak)", "at 120 km/h (peak)", True),
            (" (km/h)", "at 120 km/h", True),
            ("120  km/h", "at 120 km/h", True),
            ("120 km/h", "at 120  km/h", True),
            # Not a part of it, nor another unit.
            ("km", "at 120 km/h", False),
            ("kg", "10 kg·m²", False),
            ("m/s", "at 120 km/h", False),
            # The initials an answer starts with are no unit.
            ("K·罗琳", "J·K·罗琳写了它", True),
        ],
    )
    def test_a_unit_that_no_number_comes_before(
        self, phrase: str, text: str, expected: bool
    ) -> None:
        assert phrase_in_text(phrase, text) is expected

    def test_the_number_of_a_product_of_units(self) -> None:
        assert stated_numbers("最大トルクは250N・mです") == {250}
        assert stated_numbers("a torque of 5N·m–10N·m") == {5, 10}
        assert stated_numbers("5G·AI 융합") == set()

    @pytest.mark.parametrize(
        ("text", "numbers", "whole"),
        [
            # Before three digits a comma of any script groups thousands.
            ("总数为1，200人。", {1200}, "1200人"),
            ("总数为1，200，300人。", {1200300}, "1200300人"),
            ("عدد 22،338،618", {22338618}, "22338618"),
            # Before another number the full-width one sets two apart.
            ("员工人数为42，2024年数据。", {42, 2024}, "42"),
            ("员工人数为42，57", {42, 57}, "57"),
            ("电话010-1234，5678", {10, 1234, 5678}, "5678"),
            ("一月3，-5为二月", {3, -5}, "-5"),
            (",5 of the 3", {5, 3}, "5"),
            ("员工42、57、120", {42, 57, 120}, "57"),
        ],
    )
    def test_a_comma_between_numbers(
        self, text: str, numbers: set[float], whole: str
    ) -> None:
        # Regression: NFKC makes the full-width comma a decimal one, so
        # "42，2024" was a number of its own and stated none.
        assert stated_numbers(text) == numbers
        assert phrase_in_text(whole, text) is True

    def test_a_group_of_three_is_no_number_of_its_own(self) -> None:
        assert phrase_in_text("200", "总数为1，200") is False
        assert phrase_in_text("338", "عدد 22،338،618") is False

    @pytest.mark.parametrize(
        ("phrase", "text", "expected"),
        [
            ("$500", "It costs US$500.", True),
            ("500", "It costs US$500.", True),
            ("$25,000", "每名奖金为 NT$25,000。", True),
            ("$3.2 billion", "a US$3.2 billion plant", True),
            ("US$500", "It costs US$500.", True),
            ("5", "It costs US$5m.", False),
            # The gold's own country still counts.
            ("A$500", "It costs US$500.", False),
            ("US$500", "It costs $500.", False),
        ],
    )
    def test_a_currency_sign_starts_a_number(
        self, phrase: str, text: str, expected: bool
    ) -> None:
        assert phrase_in_text(phrase, text) is expected

    def test_exact_match_deletes_marks_as_before(self) -> None:
        assert normalize_answer("iOS、Android") == "iosandroid"
        assert normalize_answer("Acme (Beta)") == "acme beta"
        assert normalize_answer("AI(인공지능)") == "ai인공지능"
        assert normalize_answer("42，57") == "42,57"
        assert normalize_answer("심의ㆍ의결") == normalize_answer("심의·의결")
        assert normalize_answer("10 m/s") == "10 ms"
        assert normalize_answer("5N·m") == "5nm"
        assert normalize_answer("3万\n5月") == "3万 5月"


class TestWordsEndingInAMark:
    """A combining mark (a vowel sign, an accent no composed letter has)
    belongs to the letter before it, so a word that ends in one, as most
    Hindi words do, reads as one that ends in a letter; and a zero-width
    joiner writes nothing."""

    @pytest.mark.parametrize(
        ("first", "second"),
        [
            ("राज्य", "संचालित"),
            ("রাজ্য", "পরিচালিত"),
            ("ਰਾਜ", "ਸੰਚਾਲਿਤ"),
            ("રાજ્ય", "સંચાલિત"),
            ("ରାଜ୍ୟ", "ପରିଚାଳିତ"),
            ("மாநில", "நிர்வாக"),
            ("రాష్ట్ర", "నిర్వహణ"),
            ("ರಾಜ್ಯ", "ನಿರ್ವಹಿತ"),
            ("സംസ്ഥാന", "നിയന്ത്രിത"),
            ("රාජ්\u200dය", "පාලිත"),
            ("ilé", "ẹ̀kọ́"),
            ("state", "run"),
        ],
    )
    def test_a_hyphen_joins_two_words_in_every_script(
        self, first: str, second: str
    ) -> None:
        # Regression: the letter after a mark passed for a lone one, as the
        # "A" of "Type-A", and the hyphen beside it was deleted.
        compound = f"{first}-{second}"
        assert normalize_answer(compound) == normalize_answer(f"{first} {second}")
        for phrase in (first, second, f"{first} {second}", compound):
            assert phrase_in_text(phrase, f"{compound}, 2024") is True

    @pytest.mark.parametrize(
        ("word", "number"),
        [
            ("कोविड", "19"),
            ("धारा", "370"),
            ("दिल्ली", "6"),
            ("ধারা", "370"),
            ("பகுதி", "5"),
            ("Section", "370"),
        ],
    )
    def test_a_hyphen_after_a_word_is_no_sign(self, word: str, number: str) -> None:
        # Regression: a word that ends in a vowel sign was no word before a
        # dash, so "धारा-370" (Section 370) stated -370.
        compound = f"{word}-{number}"
        assert normalize_answer(compound) == normalize_answer(f"{word} {number}")
        assert stated_numbers(compound, "hi") == frozenset()
        assert phrase_in_text(number, compound) is True
        assert phrase_in_text(f"-{number}", compound) is False

    @pytest.mark.parametrize(
        ("text", "numbers"),
        [
            # A sign after a space, and after a symbol: the mark on that is
            # of no word.
            ("तापमान -5 है", {-5}),
            ("❄️-5°C", {-5}),
            # A sign after a Han letter, a variation selector on it or not.
            ("気温は葛\U000e0100-5°C", {-5}),
            # A range whose unit ends in a mark.
            ("5 किमी-10 किमी", {5, 10}),
            ("5฿-10฿", {5, 10}),
            # A number inside a word, as "Section370".
            ("धारा370", set()),
            ("Section370", set()),
            # After a proclitic with a joiner or a direction mark on it.
            ("و\u200c2007", {2007}),
            ("ב\u200e1990", {1990}),
            ("ב\u200e-1990", {1990}),
        ],
    )
    def test_a_number_beside_a_mark(self, text: str, numbers: set[float]) -> None:
        assert stated_numbers(text, "hi") == numbers

    @pytest.mark.parametrize(
        ("phrase", "text", "expected"),
        [
            ("5°C", "❄️-5°C", False),
            ("5 किमी", "5 किमी-10 किमी दूर", True),
            ("10 किमी", "5 किमी-10 किमी दूर", True),
            ("-10 किमी", "5 किमी-10 किमी दूर", False),
            ("$5", "राशि$5 है", True),
            ("सी++", "सी++ भाषा", True),
            ("सी", "सी++ भाषा", False),
            # Part of a word, in a text that also writes Japanese.
            ("राजा", "राजा का शहर 東京 है", True),
            ("राज", "राजा का शहर 東京 है", False),
            ("राज", "महाराज का शहर 東京 है", False),
            ("राजा", "राजाओं का शहर 東京 है", False),
        ],
    )
    def test_a_phrase_beside_a_mark(
        self, phrase: str, text: str, expected: bool
    ) -> None:
        assert phrase_in_text(phrase, text, "hi") is expected

    @pytest.mark.parametrize(
        ("gold", "text"),
        [
            # A joiner shapes the letters beside it: after the Arabic "and",
            # inside a Persian or Sinhala word and at the end of one.
            ("ممثل", "هو مغني و\u200cممثل كوري"),
            ("و\u200cممثل", "هو مغني وممثل كوري"),
            ("میخواهم", "من می\u200cخواهم بروم"),
            ("රාජ්ය", "එය රාජ්\u200dය සමාගමකි"),
            ("বৃহত্", "একটি বৃহত্\u200c শক্তি"),
            ("বৃহত্", "東京 একটি বৃহত্\u200c শক্তি"),
        ],
    )
    def test_a_joiner_writes_nothing(self, gold: str, text: str) -> None:
        assert phrase_in_text(gold, text, "ar") is True
        assert normalize_answer(text) == normalize_answer(
            text.replace("\u200c", "").replace("\u200d", "")
        )


class TestPossessives:
    @pytest.mark.parametrize(
        ("phrase", "text"),
        [
            ("Depot", "Depot's widgets ship today."),
            ("Depot", "Depot’s widgets ship today."),  # typographic apostrophe
            ("Depot", "DEPOT'S widgets"),
            ("Depot", "Depot＇s widgets"),  # fullwidth, folded by NFKC
            ("Vendor's depot", "the Vendor’s depot"),
            ("Vendor's depot", "the Vendor depot"),
        ],
    )
    def test_a_possessive_matches_its_word(self, phrase: str, text: str) -> None:
        # Before, punctuation removal left "depots", which "depot" missed.
        assert phrase_in_text(phrase, text)

    @pytest.mark.parametrize(
        ("phrase", "text"), [("Depot", "Depots store widgets."), ("Depot", "Depotsy")]
    )
    def test_a_plural_is_not_a_possessive(self, phrase: str, text: str) -> None:
        assert not phrase_in_text(phrase, text)

    def test_only_the_matching_path_drops_them(self) -> None:
        assert strip_possessives("Depot's and Mill’s") == "Depot and Mill"
        # Exact match and token F1 keep the official normalization.
        assert tokenize("Depot's") == ["depots"]


class TestTurkishEndings:
    """Turkish sets an ending off from a name or a number with an apostrophe."""

    @pytest.mark.parametrize(
        ("phrase", "text"),
        [
            ("1817", "Borsa 1817'de kuruldu."),
            ("1817", "Borsa 1817’de kuruldu."),  # typographic apostrophe
            ("5", "Toplantı saat 5'te."),
            ("%25", "Oran %25'tir."),
            ("30 °C", "Sıcaklık yaklaşık 30 °C'dir."),
            ("5 m", "Duvar 5 m'den yüksek."),
            ("390", "Sayısı 390'dır, ancak azaldı."),
            ("Henry Cole", "Müzenin ilk müdürü Henry Cole'dur."),
            ("Ankara", "Merkez Ankara'dadır."),
            ("TBMM", "Yasa TBMM'ninkidir."),
            ("Shakespeare", "Oyun Shakespeare'in."),
            ("O'Neal", "En skorer oyuncu Shaquille O'Neal'dır."),
            ("Kur'an", "Kitap Kur'an'dır."),
            # In the gold too, whatever the answer's ending is.
            ("1992'deki", "Antlaşma 1992'de imzalandı."),
            ("1992'deki", "Antlaşma 1992 yılında imzalandı."),
            ("%63'lük", "Verim %63'tür."),
            # An ending that makes another value stays, its own do not.
            ("1980'lerin", "Müzik 1980'lerde başladı."),
            ("8'inci", "Madde 8'incidir."),
        ],
    )
    def test_an_ending_leaves_the_word_before_it(self, phrase: str, text: str) -> None:
        assert phrase_in_text(phrase, text)

    @pytest.mark.parametrize(
        ("phrase", "text"),
        [
            # A decade and an ordinal are no year and no count, as "1990s" is.
            ("1990", "Müzik 1990'larda başladı."),
            ("1960", "Bu, 1960'lı yıllardadır."),
            ("5", "Bu, 5'inci maddedir."),
            # Another number, and a word that only starts as the gold does.
            ("1817", "Borsa 18175'te kuruldu."),
            ("Ankara", "Ankaralı bir yazar."),
            # What follows an apostrophe inside a word is no ending: the word
            # keeps it, and its first part is none of its own.
            ("Kur'an", "Kur artışı sürdü."),
            ("Côte d'Ivoire", "Ülke Côte d'Azur."),
            ("O'Neal", "O, Los Angeles Lakers'ta oynadı."),
            ("Don", "Don't know."),
            ("Sana'a", "Sana bir şey söyleyeyim."),
            ("Hawai", "It is Hawai'i."),
            ("Fir", "Raja Fir'aun mati di laut."),
            ("L'un", "L harfi ile başlar."),
            ("Sabad", "Törenler Sa'dabad'da yapıldı."),
        ],
    )
    def test_another_word_with_an_apostrophe_stays_whole(
        self, phrase: str, text: str
    ) -> None:
        assert not phrase_in_text(phrase, text)

    def test_a_language_that_elides_words_has_no_turkish_endings(self) -> None:
        # "dell'indice" ends in what Turkish could write; Italian splits it.
        text = "Il capitolo dell'altro libro."
        assert not phrase_in_text("dell'indice", text, "it")
        assert phrase_in_text("indice", "La fine dell'indice.", "it")

    def test_only_the_matching_path_drops_them(self) -> None:
        assert tokenize("1817'de") == ["1817de"]


class TestLettersOfAnotherScript:
    """An Arabic, Indic, Georgian or Ethiopic letter starts a word after a number
    or a Latin word: the ending or the unit those languages write onto it."""

    @pytest.mark.parametrize(
        ("phrase", "text"),
        [
            ("1964", "ఈ చిత్రం 1964లో విడుదలైంది."),
            ("1964లో", "ఈ చిత్రం 1964 లో విడుదలైంది."),
            ("1964 లో", "ఈ చిత్రం 1964లో విడుదలైంది."),
            ("২৫", "মোট ২৫টি প্রদেশ আছে।"),
            ("25", "মোট ২৫টি প্রদেশ আছে।"),
            ("1895", "இது 1895ஆம் ஆண்டு தொடங்கியது."),
            ("2011", "تأسست الشركة عام 2011م في القاهرة."),
            ("59 طن", "وزنها 59طن."),
            # The ordinal in either spelling.
            ("12 वां", "यह देश का 12वां राज्य है।"),
            ("12वां", "यह देश का 12 वां राज्य है।"),
            ("12", "यहाँ 12वाहन और 5 चालक हैं।"),
            ("UK", "ఆమె UKలోని ఒక నగరంలో ఉంది."),
            # After a unit, a percent or a degree sign, a mark that is deleted.
            ("5 km", "అది 5 kmలో ఉంది."),
            ("5 km", "అది 5kmలో ఉంది."),
            ("30 °C", "ఉష్ణోగ్రత 30°Cలో ఉంది."),
            ("30 °C", "ტემპერატურა 30 °C-ია."),
            ("30%", "মোট 30%কে দেওয়া হয়।"),
            ("30°", "కోణం 30°లో ఉంది."),
            ("34,83,648", "జనాభా 34,83,648.అందులో పురుషులు ఎక్కువ."),
        ],
    )
    def test_the_word_before_them_matches(self, phrase: str, text: str) -> None:
        assert phrase_in_text(phrase, text)

    @pytest.mark.parametrize(
        ("phrase", "text"),
        [
            ("196", "ఈ చిత్రం 1964లో విడుదలైంది."),
            ("5 m", "అది 5Mలో ఉంది."),
            # An ordinal is another value, as "12th" is.
            ("12", "यह देश का 12वां राज्य है।"),
            ("12", "यह देश का 12 वां राज्य है।"),
            ("21", "२१व्या शतकात"),
            # A number that ends such a word is a part of its name.
            ("20", "టి20 ప్రపంచ కప్ మొదలైంది."),
            # A letter of Latin, Greek, Cyrillic or Hebrew goes on the number.
            ("3", "3D మోడల్"),
            ("34", "Музей стоит на улице Мира, дом 34Б."),
            ("5", "לפי סעיף 5א לחוק."),
            ("5", "Βλέπε άρθρο 5α."),
        ],
    )
    def test_a_part_of_a_number_or_of_a_name_does_not(
        self, phrase: str, text: str
    ) -> None:
        assert not phrase_in_text(phrase, text)

    @pytest.mark.parametrize(
        ("text", "language", "numbers"),
        [
            ("1964లో", "en", {1964}),
            ("২৫টি প্রদেশ", "en", {25}),
            ("عام 2011م", "ar", {2011}),
            ("1990م-1995م", "ar", {1990, 1995}),
            ("1857ई", "hi", {1857}),
            ("అది 5kmలో ఉంది.", "en", {5}),
            ("30%কে", "en", {30}),
            ("5و6", "ar", {5, 6}),
            # An ordinal in either spelling, a name and a label are no count.
            ("12वां राज्य", "hi", set()),
            ("12 वीं कक्षा", "hi", set()),
            ("इस सूची में भारत 12वां।", "hi", set()),
            ("२१व्या शतकात", "hi", set()),
            ("టి20", "en", set()),
            ("3D మోడల్", "en", set()),
            ("сторона 2А", "ru", set()),
            ("סעיף 5א", "he", set()),
            # A sum keeps its magnitude, whatever follows it.
            ("$5mలో", "en", set()),
        ],
    )
    def test_the_number_before_them(
        self, text: str, language: str, numbers: set[float]
    ) -> None:
        assert stated_numbers(text, language) == numbers

    def test_a_hindi_word_that_starts_as_the_ordinal_is_a_word(self) -> None:
        assert stated_numbers("12 वाहन", "hi") == {12}
        assert stated_numbers("12वाहन", "hi") == {12}

    def test_only_the_matching_path_splits_them(self) -> None:
        assert tokenize("1964లో") == ["1964లో"]


class TestAmharicPrepositions:
    """Amharic writes its one-letter prepositions onto the next word."""

    @pytest.mark.parametrize(
        ("phrase", "text", "expected"),
        [
            ("1964", "የኮስታ ጉዳይ በ1964 ተካሂዷል።", True),
            ("በ1964", "ጉዳዩ 1964 ዓ.ም. ነበር።", True),
            ("565 °C", "ሙቀቱ ከ565 °C በላይ ነው።", True),
            ("12%", "ኦክስጅን 18 ከኦክስጅን 16 በ12% ይከብዳል።", True),
            ("9–18", "ዕድሜያቸው ከ9–18 ዓመት ነው።", True),
            ("አሜሪካ", "የአሜሪካ ፕሬዚዳንት", True),
            ("ENEL", "የENEL ጉዳይ", True),
            # Another number, a unit in the other case and a name in a number.
            ("964", "በ1964 ተካሂዷል።", False),
            ("5 m", "በ5M ይበልጣል።", False),
            ("19", "ኮቪድ19 ወረርሽኝ", False),
            # Other letters before the word are another word.
            ("አሜሪካ", "ላቲንአሜሪካ", False),
        ],
    )
    def test_a_word_after_a_preposition(
        self, phrase: str, text: str, expected: bool
    ) -> None:
        assert phrase_in_text(phrase, text) is expected

    @pytest.mark.parametrize(
        ("text", "numbers"),
        [
            ("በ1964", {1964}),
            ("ከ9–18 ዓመት", {9, 18}),
            ("የ2010ን", {2010}),
            ("ለ25 ዓመታት", {25}),
            ("ኮቪድ19", set()),
        ],
    )
    def test_the_number_after_a_preposition(
        self, text: str, numbers: set[float]
    ) -> None:
        assert stated_numbers(text) == numbers


class TestLatinInsideChineseAndJapanese:
    """Chinese and Japanese put no space around a Latin word or a number."""

    @pytest.mark.parametrize(
        ("phrase", "text"),
        [
            ("AWS", "AWSは東京にデータセンターがあります。"),
            ("AWS", "答案是AWS公司。"),
            ("Acme Corp", "供应商是Acme Corp，位于上海。"),
            ("Acme Corp", "ベンダーはAcme Corpです。"),
            ("2024", "契約は2024年に締結されました。"),
            ("2024", "合同于2024年签订。"),
            ("C++", "用C++编写"),
            # A bracket ends the word: the gloss after it is another word
            # (the deleted bracket glued "ai인공지능").
            ("AI", "AI(인공지능)"),
            # So does a Han numeral, a letter of the word after it.
            ("AWS", "使用AWS三年。"),
            ("一人", "AWSは一人で使える。"),
            ("三星", "供应商为Acme、三星和LG。"),
            ("Acme", "供应商为Acme、三星和LG。"),
            ("五座", "楼群由A至E五座组成。"),
            ("一柳", "FW一柳が出場した。"),
            # And beside a number in the other digits, touching it or not:
            # no number is written in both without a multiplier.
            ("2001年", "中國大陸2001年的銷售額"),
            ("唯一", "唯一1907年に開催された。"),
            ("10点", "星期一至五10点播出。"),
            ("四半期", "第1四半期の売上"),
            ("1", "第1四半期の売上"),
            ("1991年", "不足十分之一 1991年成立"),
            # The iteration mark is a letter of the Han word it is in.
            ("AWS", "各々AWSを使う。"),
            ("42", "各々42名が参加した。"),
            ("人々", "その人々42人が参加した。"),
            # The zero is a digit: a letter after it is none of its own, and
            # a dash after it is a range's.
            ("3号室", "一〇A-3号室です。"),
            ("30名", "定員は二〇-30名です。"),
            ("二〇", "定員は二〇-30名です。"),
        ],
    )
    def test_match(self, phrase: str, text: str) -> None:
        assert phrase_in_text(phrase, text) is True

    @pytest.mark.parametrize(
        ("phrase", "text"),
        [
            ("AI", "airport附近"),  # a Latin letter continues the word
            ("2", "合同期限12年"),  # a digit continues the number
            ("1.5", "增长11.5倍"),
            ("3", "金额为3億円"),  # a Han numeral after a digit scales it
            ("5千", "金额为3 万 5 千円"),  # spaces between them too
            ("5000円", "金额为3万5000円"),  # and it joins the digits after it
            ("二年", "期限は十 二年です"),
            ("Corp", "AcmeCorp的"),
            # Korean keeps its token rules: a Hangul neighbour is judged there
            ("AWS", "AWS연구소에서"),
            ("2024", "2024억"),
            ("AI", "AI인공지능"),
        ],
    )
    def test_no_match(self, phrase: str, text: str) -> None:
        assert phrase_in_text(phrase, text) is False


class TestKoreanCounters:
    @pytest.mark.parametrize(
        "text",
        [
            "벤더는 3곳입니다.",
            "3군데에 공급합니다",
            "3가지 제품",
            "3개사가 공급합니다",
        ],
    )
    def test_a_count_keeps_its_value_before_a_counter(self, text: str) -> None:
        assert phrase_in_text("3", text) is True


class TestStatedNumbers:
    """``stated_numbers``: every number a text writes, in any position, 0
    for a statement of none; which one is the count is not read."""

    @pytest.mark.parametrize(
        ("text", "numbers"),
        [
            ("Three vendors supply it. Two of them are local.", {2, 3}),
            ("It has 3 vendors (one with 2 products).", {1, 2, 3}),
            ("twenty-one vendors", {21}),
            ("It supplies no buyers.", {0}),
            ("None.", {0}),
            ("The largest has 4,486 employees.", {4486}),
            # Digits grouped in threes by a space (SI, ISO 80000-1): a
            # typographic one (thin, no-break, narrow no-break) joins them,
            # a plain one also reads each group.
            ("La population est de 3\u202f500 habitants.", {3500}),
            ("Население 3\u00a0500 человек.", {3500}),
            ("Il y a 1\u2009250\u2009000 habitants.", {1250000}),
            ("La population est de 3 500 habitants.", {3, 500, 3500}),
            ("La población es de 12 345 678 habitantes.", {12, 345, 678, 12345678}),
            # Part of a decimal, so no group of it is a whole number.
            ("La surface est de 1 234 567,89 m².", {1, 234}),
            ("The month has 29.530 589 days.", {29.53, 589}),
            ("The values are 1.500 200 300.", {1.5, 200, 300}),
            # A group of other than three digits is two numbers.
            ("In 1990 2000 vendors and 3 50 plants.", {1990, 2000, 3, 50}),
            ("3\u00a05 vendors", {3, 5}),
            ("# 2 headings\nIt has 5 vendors.", {5}),
            ("세 곳의 벤더가 공급합니다.", {3}),
            ("총 4곳이며, 그중 3곳은 국내입니다.", {3, 4}),
            ("열두 개사가 공급합니다", {12}),
            ("공급하는 벤더가 없습니다", {0}),
            ("ベンダーは三社です。", {3}),
            ("二十三件です", {23}),
            ("ベンダーは3社です", {3}),
            # Every number counts, wherever it stands: a partitive's whole,
            # a negated one, "one of them", "no" answering yes or no.
            ("Only one of the three vendors supplies X.", {1, 3}),
            ("One of the vendors, Acme, supplies X.", {1}),
            ("Of the three vendors, only one supplies X.", {1, 3}),
            ("It has a total of three vendors.", {3}),
            ("三家中只有一家。", {1, 3}),
            ("三家供应商中，只有一家供货。", {1, 3}),
            ("三家中国供应商。", {3}),
            ("세 곳 중 한 곳만 공급합니다.", {1, 3}),
            ("세 곳 중에서 두 곳이 국내입니다.", {2, 3}),
            ("三社のうち一社だけです。", {1, 3}),
            ("Not one vendor supplies X.", {0}),
            ("Not a single vendor supplies X.", {0}),
            ("Not one but three vendors.", {1, 3}),
            ("共有两家供应商。", {2}),
            ("共有兩家供應商。", {2}),
            ("两个", {2}),
            ("没有供应商。", {0}),
            ("沒有供應商。", {0}),
            ("サプライヤーはいません。", {0}),
            ("供給元はありません。", {0}),
            ("三 社", {3}),
            ("三 家供应商", {3}),
            ("three hundred vendors", {300}),
            ("two thousand", {2000}),
            ("three hundred and twelve buyers", {312}),
            ("two thousand five hundred employees", {2500}),
            ("twenty-one hundred", {2100}),
            # A hundreds place filled twice is no one number.
            ("three hundred hundred vendors", set()),
            ("trois cents cents", set()),
            ("As of 2024, it is unknown.", {2024}),
            ("No, it does not.", {0}),
            ("One of them, Acme, is the largest.", {1}),
            ("Acme is not one of the suppliers.", {1}),
        ],
    )
    def test_every_number_stated(self, text: str, numbers: set[float]) -> None:
        assert stated_numbers(text) == numbers

    @pytest.mark.parametrize(
        ("text", "numbers"),
        [
            # A unit's exponent ends the symbol; what follows it is read
            # apart, so the number before it is stated.
            ("The area is 5km2.", {5}),
            ("The area is 5km2 in all.", {5}),
            ("The lot is 120m2 wide.", {120}),
            ("면적은 120m2 이다", {120}),
            ("면적은 120m2이다", {120}),
            ("It runs at 3m/s2 here.", {3}),
        ],
    )
    def test_number_before_a_unit_exponent(
        self, text: str, numbers: set[float]
    ) -> None:
        assert stated_numbers(text) == numbers

    @pytest.mark.parametrize(
        ("text", "numbers"),
        [
            # Regression (rv9 query L13): 台 and 대 were no counters, 万 and
            # 만 no multipliers; (rv10 query M2) a decimal or thousands
            # separator before a multiplier; 零 holds an empty place; 円 and
            # 元 count a sum.
            ("十二台を不合格とした。", {12}),
            ("十二台不合格。", {12}),
            ("两千台", {2000}),
            ("오리온 랩스는 열두 대를 불합격 처리했다.", {12}),
            ("一万二千台", {12_000}),
            ("十二万台", {120_000}),
            ("一億二千万人", {120_000_000}),
            ("만 이천 대", {12_000}),
            ("십이 대가 불합격이었다.", {12}),
            ("1만 2천 대", {12_000}),
            # A number in digits ends in them or in its multiplier: a numeral
            # that closes it is the first letter of the next word ("이상", at
            # least; "이다", is; 兩, a tael; "五岁", of five years).
            ("고객은 3만 이상이다.", {30_000}),
            ("인구는 약 5천만이다.", {50_000_000}),
            ("예산은 2조 5천억이며", {2_500_000_000_000}),
            ("구독자는 10만 구독자를 넘었다.", {100_000}),
            ("직원 3만 이사 건수", {30_000}),
            ("撥銀500萬兩，實收250萬兩。", {5_000_000, 2_500_000}),
            ("全球有1.3亿五岁以下儿童。", {130_000_000}),
            ("房价是10万一平米。", {100_000}),
            # It goes on to a multiplier, or in a place a zero holds.
            ("3만 이천 명", {32_000}),
            ("約3億五千万年前", {350_000_000}),
            ("1百零五人", {105}),
            ("3万社", {30_000}),
            ("1천만 명", {10_000_000}),
            ("约1.5万人", {15_000}),
            ("1.5万人です", {15_000}),
            ("3,000万円", {30_000_000}),
            ("1.5억 원", {150_000_000}),
            ("1,200만 명", {12_000_000}),
            ("약 1.5만 명의 직원과 3개 공장", {3, 15_000}),
            ("一千零一家", {1001}),
            ("两千零二十四家", {2024}),
            ("三千零五十家", {3050}),
            ("一億円", {100_000_000}),
            ("三千万元", {30_000_000}),
            # Japanese 兆 (10^12) scales as 億 does.
            ("一兆二千億円", {1_200_000_000_000}),
            ("3兆円", {3_000_000_000_000}),
            # A sum in words, in the financial forms (大写, 大字).
            ("人民币壹拾万元", {100_000}),
            ("叁仟伍佰元", {3500}),
            ("金壱萬円", {10_000}),
            ("金参拾萬円", {300_000}),
            ("壹佰贰拾元", {120}),
            ("伍元", {5}),
            ("壹拾 万元", {100_000}),
            ("叁佰元伍角", {300}),
            ("壹萬2千円", {12_000}),
            ("金参百円", {300}),
            # 圆, the 大写 form of 元, counts a sum only.
            ("人民币叁佰圆整", {300}),
            ("人民币壹拾万圆整", {100_000}),
            ("五百圆", {500}),
        ],
    )
    def test_cjk_counters_and_multipliers(self, text: str, numbers: set[float]) -> None:
        assert stated_numbers(text) == numbers

    @pytest.mark.parametrize(
        ("text", "numbers"),
        [
            # Regression (rv37 matching M1): a comma before a run sets a
            # clause off, NFKC folding "，" to "," or written ASCII; only a
            # digit with a separator continues a number ("1.5万", "3,000万").
            ("是的，五家供应商。", {5}),
            ("据报道，三千元。", {3000}),
            ("截至2023年，十二家公司", {12, 2023}),
            ("每人，五十元", {50}),
            ("据报道，５万元。", {50_000}),
            ("合同金额,三万元", {30_000}),
            ("，叁佰圆整", {300}),
            ("はい,三社です。", {3}),
            ("没有，三家都未参与。", {0, 3}),
            ("1,5万", set()),
            # Regression (rv38 matching M3): after a digit and a separator
            # only a digit continues the number; a Han numeral starts one.
            ("价格为3，五千元", {3, 5000}),
            ("2023.十二家", {2023, 12}),
            ("截至2023.11.16，三家公司参与。", {3}),
            ("排名第3，五家公司并列。", {5}),
            ("IP 10.0.0.1，五家", {5}),
            ("1.5万", {15_000}),
            ("3,000万", {30_000_000}),
            # A digit after a decimal point continues the number, as after a
            # thousands separator: "16万" here is no 160,000.
            ("2023.11.16万", set()),
        ],
    )
    def test_a_comma_setting_a_clause_off_starts_a_run(
        self, text: str, numbers: set[float]
    ) -> None:
        assert stated_numbers(text) == numbers

    @pytest.mark.parametrize(
        ("text", "numbers"),
        [
            # A Han decimal point before 万 or 億 (zh numeral_decimal_points).
            ("一点五万元", {15_000}),
            ("十二点五万元", {125_000}),
            ("投资额为一点二亿元", {120_000_000}),
            ("一點五萬元", {15_000}),
            # Before a smaller multiplier it is another word: a time, a
            # little.
            ("三点五十分", set()),
            ("便宜一点五千元", {5000}),
            # A space may stand before the multiplier, as between parts.
            ("一点五 万元", {15_000}),
            # Regression (rv38 matching M2): a decimal ends its number, so
            # with lower places after the multiplier 点 is another word.
            ("便宜了一点一万二千元", {12_000}),
            ("比去年多一点五万五千元", {55_000}),
            ("三点一万二千元", {12_000}),
            ("一点五万5千元", {55_000}),
            ("一点五万이천개", {52_000}),
            # After a multiplier of the run the point starts the decimal
            # ("十点五万" is 10.5万); after a letter that is no numeral
            # outside a sum it does not ("收拾" tidies up).
            ("十点五万元", {105_000}),
            ("二十点五万元", {205_000}),
            ("收拾点五万家", {50_000}),
            # The forms of a sum write no decimal point, so before a
            # currency counter "拾点五" is no sum either.
            ("收拾点五万元", {50_000}),
            # Wherever the financial form stands in the run: "二拾点五万元"
            # is no 205,000 either.
            ("二拾点五万元", {50_000}),
            # A space may stand before the lower places too.
            ("一点一万 二千元", {12_000}),
        ],
    )
    def test_a_han_decimal_point_before_a_section_multiplier(
        self, text: str, numbers: set[float]
    ) -> None:
        assert stated_numbers(text) == numbers

    @pytest.mark.parametrize(
        ("multiplier", "value", "counter"),
        [
            ("万", 10**4, "元"),
            ("萬", 10**4, "元"),
            ("亿", 10**8, "元"),
            ("億", 10**8, "円"),
            ("兆", 10**12, "円"),
            ("만", 10**4, "원"),
            ("억", 10**8, "원"),
        ],
    )
    def test_a_decimal_times_a_multiplier_is_exact(
        self, multiplier: str, value: int, counter: str
    ) -> None:
        # Regression (rv38 matching M1): binary floating point read
        # "2.3亿元" as 229,999,999.99999997, which no gold equals. Every
        # x.y and x.yz below 100, in digits and in Han digits, reads exactly.
        han = "〇一二三四五六七八九"

        def han_int(n: int) -> str:
            tens, ones = divmod(n, 10)
            prefix = "" if not tens else ("" if tens == 1 else han[tens]) + "十"
            return prefix + (han[ones] if ones else "")

        wrong = []
        for whole in range(1, 100):
            for places in (1, 2):
                for fraction in range(1, 10**places):
                    digits = f"{whole}.{fraction:0{places}d}"
                    gold = int(digits.replace(".", "")) * value // 10**places
                    forms = [digits]
                    if multiplier not in "만억":
                        decimals = "".join(han[int(d)] for d in digits.split(".")[1])
                        forms.append(f"{han_int(whole)}点{decimals}")
                    for form in forms:
                        text = f"{form}{multiplier}{counter}"
                        if stated_numbers(text) != {gold}:
                            wrong.append((text, sorted(stated_numbers(text))))
        assert not wrong, wrong[:5]

    @pytest.mark.parametrize(
        ("text", "numbers"),
        [
            # Regression (rv39 matching M1): a larger section multiplier
            # after a smaller one multiplies everything before it; it was
            # added ("两万亿元" read 100,020,000).
            ("两万亿元", {2 * 10**12}),
            ("126万亿元", {126 * 10**12}),
            ("1.5万亿元", {15 * 10**11}),
            ("一万二千亿元", {12 * 10**11}),
            ("壹万贰仟亿元", {12 * 10**11}),
            ("五千万亿元", {5 * 10**15}),
            ("1万亿5000亿元", {15 * 10**11}),
            ("2万亿3千万元", {2_000_030_000_000}),
            ("金壱万億円", {10**12}),
            ("五万兆円", {5 * 10**16}),
            # A smaller one after a larger one adds, as before.
            ("一亿二千万元", {120_000_000}),
            ("三亿零五万元", {300_050_000}),
            ("1兆2000億円", {12 * 10**11}),
            ("一兆二千億円", {12 * 10**11}),
            ("亿万富翁", set()),
            ("万万没想到", set()),
        ],
    )
    def test_a_larger_section_multiplies_the_smaller_before_it(
        self, text: str, numbers: set[float]
    ) -> None:
        assert stated_numbers(text) == numbers

    @pytest.mark.parametrize(
        ("text", "numbers"),
        [
            # Regression (rv40 matching M1): Chinese 兆 before a unit is the
            # prefix mega, so the number is the digits before it.
            ("5兆瓦", {5}),
            ("装机容量为5兆瓦。", {5}),
            ("2.4兆赫", {2.4}),
            ("文件大小为300兆字节。", {300}),
            ("5兆B", {5}),
            ("1500兆Hz", {1500}),
            ("五兆瓦", set()),
            # Where it can close an amount it multiplies: before a counter,
            # a currency counter (also one named after one letter), a
            # numeral, kana, punctuation, a space or the end.
            ("3兆円", {3 * 10**12}),
            ("新台币3兆元", {3 * 10**12}),
            ("3兆美元", {3 * 10**12}),
            ("3兆多元", {3 * 10**12}),
            ("1兆2000億円", {12 * 10**11}),
            ("一兆二千億円", {12 * 10**11}),
            ("五万兆円", {5 * 10**16}),
            ("1兆人", {10**12}),
            ("3兆ドル", {3 * 10**12}),
            ("3兆。", {3 * 10**12}),
            ("3兆 瓦", {3 * 10**12}),
            ("3兆", {3 * 10**12}),
            # The other multipliers keep their value before a unit: 5千瓦 is
            # 5,000 瓦, 5万吨 50,000 吨.
            ("5千瓦", {5000}),
            ("5万吨", {50_000}),
            ("5亿美元", {500_000_000}),
            ("三万人", {30_000}),
        ],
    )
    def test_a_prefix_multiplier_multiplies_only_where_it_closes_an_amount(
        self, text: str, numbers: set[float]
    ) -> None:
        assert stated_numbers(text) == numbers

    @pytest.mark.parametrize(
        ("text", "language", "numbers"),
        [
            # Regression (rv41 matching): a word ending in 兆 before a Han
            # numeral and a counter read 10^12 plus the count.
            ("预兆三个", "zh", {3}),
            ("京兆三家", "zh", {3}),
            ("征兆两个", None, {2}),
            ("前兆三件", "ja", {3}),
            ("吉兆5家", "zh", {5}),
            ("前兆3件", "ja", {3}),
            # With no number before it, 兆 writes no amount at all, before a
            # currency counter too (rv43): reading "破兆元" ("breaks a
            # trillion yuan") as 10^12 would read "数兆円" ("several
            # trillion yen") and "兆円単位" ("in trillions of yen") so as
            # well, which state no number. A bare 万 or 億 before one reads
            # its value ("破万元" is 10^4), as 0.3.0 read it; 0.3.0 read no
            # bare 兆 as 10^12 either.
            ("兆円単位", "ja", set()),
            ("数兆円", "ja", set()),
            ("營收破兆元", "zh", set()),
            ("營收破兆元", None, set()),
            ("売上高が兆円を突破", "ja", set()),
            ("兆円", "ja", set()),
            ("破万元", "zh", {10**4}),
            ("億円", "ja", {10**8}),
            # After a number it still multiplies.
            ("三兆円", "ja", {3 * 10**12}),
            ("1兆2000億円", "ja", {12 * 10**11}),
            ("3兆元", "zh", {3 * 10**12}),
            # The multipliers no profile reads as a prefix still lead a run.
            ("万人", "zh", {10**4}),
        ],
    )
    def test_no_prefix_multiplier_leads_a_number(
        self, text: str, language: str | None, numbers: set[float]
    ) -> None:
        assert stated_numbers(text, language) == numbers

    @pytest.mark.parametrize(
        ("text", "zh", "ja"),
        [
            # 兆 is never mega in Japanese: before any word it is 10^12.
            ("3兆回", {3}, {3 * 10**12}),
            ("2兆枚", {2}, {2 * 10**12}),
            ("3兆規模", {3}, {3 * 10**12}),
            ("1000兆超", {1000}, {10**15}),
            # Where Chinese reads it as a multiplier too, both agree.
            ("5兆円規模", {5 * 10**12}, {5 * 10**12}),
            ("3兆円", {3 * 10**12}, {3 * 10**12}),
        ],
    )
    def test_prefix_multipliers_are_the_answer_language_s(
        self, text: str, zh: set[float], ja: set[float]
    ) -> None:
        assert stated_numbers(text, "zh") == zh
        assert stated_numbers(text, "ja") == ja
        # A language that writes no Han numerals reads every Han profile's.
        assert stated_numbers(text, "en") == stated_numbers(text) == zh

    def test_mega_before_any_unit_reads_the_digits_before_it(self) -> None:
        # Regression (rv40 matching M1): every one of these read 10^12
        # times the number.
        units = ["瓦", "瓦时", "赫兹", "字节", "比特", "帕", "像素", "吨", "bps", "W"]
        wrong = [
            (text, sorted(stated_numbers(text)))
            for unit in units
            for number in ("1", "5", "2.4", "300", "1500")
            for template in ("装机容量为{}兆{}。", "约{}兆{}", "答案是{}兆{}")
            if stated_numbers(text := template.format(number, unit)) != {float(number)}
        ]
        assert not wrong, wrong[:5]

    def test_every_amount_in_a_section_of_sections_reads(self) -> None:
        han = "〇一二三四五六七八九"

        def han_int(n: int) -> str:
            hundreds, rest = divmod(n, 100)
            tens, ones = divmod(rest, 10)
            return (
                (han[hundreds] + "百" if hundreds else "")
                + (han[tens] + "十" if tens else "零" if hundreds and ones else "")
                + (han[ones] if ones else "")
            )

        wrong = []
        for sections, counter in (
            ("万亿", "元"),
            ("萬億", "元"),
            ("万億", "円"),
            ("만억", "원"),
        ):
            for n in [*range(1, 200), 500, 999]:
                forms = {str(n): n * 10**12, f"{n}.5": (2 * n + 1) * 10**12 // 2}
                if sections != "만억":
                    forms[han_int(n)] = n * 10**12
                for form, gold in forms.items():
                    text = f"{form}{sections}{counter}"
                    if stated_numbers(text) != {gold}:
                        wrong.append((text, sorted(stated_numbers(text))))
        assert not wrong, wrong[:5]

    def test_a_long_run_reads_in_linear_time(self) -> None:
        # Regression (rv39 matching H1): the parts a run of digits split
        # into were tried every way before a run that no currency counter
        # followed gave up (28 digits took a minute, 104 never returned),
        # a Han decimal rescanned the rest of a run at every digit, a run
        # with no counter after it was tried again from each letter, and
        # the spaces after "not one" were split every way before a "but".
        # Linear, all of these take milliseconds; a child process, so
        # that a regression fails at the timeout instead of hanging.
        script = (
            "from unified_kg_rag.evaluation.text_matching import stated_numbers\n"
            "for text in ['1' * 40, '序列号 ' + '1234 ' * 12, '一' * 60_000 + '万元',"
            " '一' * 60_000, '壹' * 60_000, '一 ' * 30_000, '1' * 100_000,"
            " 'The hash is 12345678901234567890123 and costs 5 dollars',"
            " 'Not one' + ' ' * 200_000 + 'x', 'not a single' + ' ' * 200_000 + 'x']:\n"
            "    stated_numbers(text)\n"
        )
        try:
            subprocess.run([sys.executable, "-c", script], check=True, timeout=60)
        except subprocess.TimeoutExpired:
            pytest.fail("stated_numbers took over 60 s on a long run")

    def test_glued_number_words_read_in_linear_time(self) -> None:
        # Regression: a word that is also two ("vierzehn", "vier" and
        # "zehn") was read both ways, so 24 of them glued before another
        # letter took over 12 seconds and each more doubled that, and a run
        # of the forms of a sum was read again from each of them. A child
        # process, so that a regression fails at the timeout.
        script = (
            "from unified_kg_rag.evaluation import text_matching as tm\n"
            "for code, grammar in tm._LANGUAGE_NUMBERS.items():\n"
            "    for word in (*grammar.words, *grammar.scales, *grammar.ones,"
            " 'undiciotto'):\n"
            "        tm.stated_numbers(word * 60 + 'x', code)\n"
            "for text in ['拾' * 40_000 + '元', '伍 ' * 40_000 + '円']:\n"
            "    tm.stated_numbers(text)\n"
        )
        try:
            subprocess.run([sys.executable, "-c", script], check=True, timeout=60)
        except subprocess.TimeoutExpired:
            pytest.fail("stated_numbers took over 60 s on glued number words")

    @pytest.mark.parametrize(
        ("text", "language", "numbers"),
        [
            # A word ends where the next one starts, not at the longest
            # word its letters write ("quatre-vingts", "cents", "einem").
            ("quatre-vingtseize", "fr", {96}),
            ("quatre-vingtsept", "fr", {87}),
            ("centsoixante-deux", "fr", {162}),
            ("deuxcentsoixante", "fr", {260}),
            ("einemilliardeneun", "de", {10**9 + 9}),
            # As written: the longest word where nothing else follows it.
            ("quatre-vingts", "fr", {80}),
            ("deux cents soixante", "fr", {260}),
            ("vierzehn", "de", {14}),
            ("vierundzwanzig", "de", {24}),
            ("achtzehnhundertvierzehn", "de", {1814}),
            ("diciottomila", "it", {18000}),
            ("dezoito mil", "pt", {18000}),
            ("триста двадцать", "ru", {320}),
            # With another letter after it, none.
            ("vierzehnt", "de", set()),
            ("vierzehnvierzehnt", "de", set()),
        ],
    )
    def test_glued_number_words(
        self, text: str, language: str, numbers: set[float]
    ) -> None:
        assert stated_numbers(text, language) == numbers

    @pytest.mark.parametrize("space", ["", " "])
    def test_the_longest_sum_after_a_word_reads(self, space: str) -> None:
        # The last letter of the word before it (大陆) is a form of a sum.
        places = "玖仟玖佰玖拾玖"
        money = space.join(f"陆{places}兆{places}億{places}萬{places}元")
        assert stated_numbers(f"大{money}") == {float("9" * 16)}
        assert stated_numbers(f"伍{space}" * 500 + "萬元") == {5 * 10**4}

    @pytest.mark.parametrize(
        ("text", "numbers"),
        [
            # Regression (rv35 index M1): a form of a sum in words is a
            # letter of another word outside a sum, even before a counter.
            ("大陆人", set()),
            ("陆家嘴", set()),
            ("登陆台湾", set()),
            ("队伍人数", set()),
            ("收拾家务", set()),
            ("放肆人", set()),
            ("人參家", set()),
            ("古参社員が担当します", set()),
            ("持参人払いの小切手", set()),
            ("降参人", set()),
            ("拾人", set()),
            ("没有大陆人参加", {0}),
            # An ordinary numeral beside one still counts.
            ("人参三人", {3}),
            ("陆家嘴有三家银行", {3}),
            # Regression (rv36 matching M1): so does one before a currency
            # counter; the run read as a sum first ("参二百", "伍五千",
            # "拾五千") is none.
            ("人参二百円", {200}),
            ("队伍五千元", {5000}),
            ("新参三千円", {3000}),
            ("收拾五千元", {5000}),
            # A sum's terms descend strictly ("拾十元" is none), each
            # section 万 closes on its own ("拾100万" is none).
            ("收拾十元", {10}),
            ("收拾100万元", {1_000_000}),
            ("人參一百元一斤", {100}),
            ("大陆三万元起", {30_000}),
            ("収拾100円", {100}),
            # A currency counter starting a word after a lone form makes
            # no sum.
            ("大陆元首", set()),
            ("登陆元宇宙", set()),
            ("队伍元气", set()),
            ("古参円熟", set()),
            ("人参二百圆", {200}),
            ("大陆圆满", set()),
            ("终于一圆梦想", set()),
            ("两圆相交", set()),
        ],
    )
    def test_a_sum_form_outside_a_sum_is_no_number(
        self, text: str, numbers: set[float]
    ) -> None:
        assert stated_numbers(text) == numbers

    @pytest.mark.parametrize(
        ("text", "numbers"),
        [
            # List enumerators, citation markers and ordinals are no
            # numbers; a year, "no" and a negated number are.
            ("1. Acme\n2. Beta\n3. Gamma\nIn total, three vendors.", {3}),
            ("(1) Acme\n(2) Beta\nTwo vendors.", {2}),
            ("Acme [1], Beta [2] and Gamma [3]: three vendors.", {3}),
            ("As of 2024, three vendors supply Buyer A.", {3, 2024}),
            ("In March 2024 it had 7 buyers.", {7, 2024}),
            ("2024년 기준 3곳입니다.", {3, 2024}),
            ("2024年時点で3社です。", {3, 2024}),
            ("It has 2003 employees.", {2003}),
            ("공급 벤더는 두 번째로 많은 네 곳입니다.", {4}),
            ("2번째로 많은 3곳입니다.", {3}),
            ("三つ目の供給元を含め、五社です。", {5}),
            ("3番目に多いのは4社です。", {4}),
            ("第三家供应商之后，共有五家。", {5}),
            ("No single vendor dominates; three vendors supply Buyer A.", {0, 3}),
            ("No, three vendors supply it.", {0, 3}),
            ("No more than 5 vendors.", {0, 5}),
            ("One of them, Acme, is the largest; in total four vendors.", {1, 4}),
            ("Not one but three vendors.", {1, 3}),
            ("Buyer Aへの供給元は一つではなく、三社あります。", {1, 3}),
            ("不是一家，而是三家。", {1, 3}),
            ("한 곳이 아니라 세 곳입니다.", {1, 3}),
            ("문제없습니다. 공급사는 세 곳입니다.", {3}),
            ("Zortal does not supply any buyers.", {0}),
            ("Zortal doesn't have any buyers.", {0}),
            ("한 곳도 없습니다.", {0}),
            ("一社もありません。", {0}),
            ("一家也没有。", {0}),
        ],
    )
    def test_markup_and_ordinals_state_no_number(
        self, text: str, numbers: set[float]
    ) -> None:
        assert stated_numbers(text) == numbers

    @pytest.mark.parametrize(
        "text",
        [
            "이 곳은 넓다",
            "二〇二四年",
            "I could not find Zortal13 Holdings.",
            "네, 공급합니다.",
            "The 3rd vendor",
            "1. Acme\n2. Beta",
            "Aではありません。",
            "問題ありません。",
            "没有问题。",
            "特に問題はありません。",
        ],
    )
    def test_none(self, text: str) -> None:
        # A number inside a word, "네" (yes) without a counter, a
        # Sino-Korean digit alone ("이 곳": this place), Han digits without
        # a counter, enumerators only, and idioms of absence ("no
        # problem", a negated copula).
        assert stated_numbers(text) == set()

    def test_a_dash_after_a_number_joins_a_range(self) -> None:
        assert stated_numbers("1990-1995") == {1990, 1995}
        assert stated_numbers("3-5 vendors") == {3, 5}
        assert stated_numbers("It fell to -5") == {-5}
        assert stated_numbers("A-1 grade") == set()

    def test_a_unicode_minus_is_a_minus(self) -> None:
        # U+2212, as normalize_answer folds it; a dash between two numbers
        # still joins a range.
        assert stated_numbers("It fell to \u22125") == {-5}
        assert stated_numbers("(\u22125)") == {-5}
        assert stated_numbers("1990\u20131995") == {1990, 1995}
        assert stated_numbers("It fell to \u20135") == {-5}

    @pytest.mark.parametrize("dash", ["\u2014", "\u2015"])
    def test_a_dash_never_written_as_a_minus_is_none(self, dash: str) -> None:
        # An em-dash or horizontal bar sets a number off ("3 vendors —2 in
        # Seoul"); it is no minus sign.
        assert stated_numbers(f"3 vendors {dash}2 in Seoul") == {3, 2}
        assert stated_numbers(f"({dash}5)") == {5}

    @pytest.mark.parametrize(
        ("text", "language", "numbers"),
        [
            # An English word raised: the pattern, which ignores case, reads
            # both letters as "i", and the table of the words did not.
            ("SİX", None, {6.0}),
            ("SI\u0307X", None, {6.0}),
            ("Cevap: sıx.", None, {6.0}),
            ("TWO MİLLİON units", None, {2_000_000.0}),
            # A word of another language stated 1, as its article does.
            ("Hay SEİS.", "es", {6.0}),
            ("DİX", "fr", {10.0}),
        ],
    )
    def test_a_number_word_in_turkish_letters(
        self, text: str, language: str | None, numbers: set[float]
    ) -> None:
        assert stated_numbers(text, language) == numbers

    def test_every_number_word_reads_the_same_in_turkish_letters(self) -> None:
        for language in profiles():
            code = language.code.value
            for word in (*language.number_words, *language.number_tens):
                for written in (word, word.upper()):
                    turkish = written.replace("i", "ı").replace("I", "İ")
                    assert stated_numbers(turkish, code) == stated_numbers(
                        written, code
                    ), turkish


class TestNumbersGluedToUnspacedText:
    """Text written without spaces (Han, Hangul, Kana, Thai, Lao, Khmer)
    may touch a number on either side, a word of Hebrew or Arabic
    proclitics may come before one, and a minus sign glued to such text is
    the number's sign: the number reader and the phrase rule read them
    alike."""

    @pytest.mark.parametrize(
        ("text", "language", "numbers"),
        [
            ("บริษัทมีพนักงาน42คน", "th", {42}),
            ("มีสาขา3แห่ง", "th", {3}),
            ("ราคา500บาท", "th", {500}),
            ("ราคา1,500บาทครับ", "th", {1500}),
            ("ราคา๕๐๐บาท", "th", {500}),
            ("ລາຄາ500ກີບ", "lo", {500}),
            ("ມີ42ຄົນ", "lo", {42}),
            ("តម្លៃ500រៀល", "km", {500}),
            ("មាន42នាក់", "km", {42}),
            # Han, Kana and Hangul as before.
            ("重さは42kgです", "ja", {42}),
            ("共42人", "zh", {42}),
            ("42명이다", "ko", {42}),
            # The iteration mark is a letter, the zero a digit: a range.
            ("各々42名", "ja", {42}),
            ("二〇-30名", "ja", {30}),
        ],
    )
    def test_digits_glued_to_unspaced_text_are_a_number(
        self, text: str, language: str, numbers: set[float]
    ) -> None:
        assert stated_numbers(text, language) == numbers

    @pytest.mark.parametrize(
        ("text", "language", "numbers"),
        [
            ("資本金は3万5000円です。", "ja", {35_000}),
            ("人口は54万0945人", "ja", {540_945}),
            ("出力は3万7,500kWです", "ja", {37_500}),
            ("인구는 1만5000여명", "ko", {15_000}),
            ("총 1천564개", "ko", {1564}),
            # A multiplier no number comes before is another word, and one
            # larger than 万 leaves four places out: here "article".
            ("정년은 만65세", "ko", {65}),
            ("만65", "ko", {65}),
            ("협정 4조60항", "ko", {60, 4 * 10**12 + 60}),
            # A sign starts another number.
            ("气温排名第三十-5°C", "zh", {-5}),
        ],
    )
    def test_digits_after_a_multiplier_are_of_its_number(
        self, text: str, language: str, numbers: set[float]
    ) -> None:
        # Regression: they were a number of their own too (5,000).
        assert stated_numbers(text, language) == numbers

    @pytest.mark.parametrize(
        ("phrase", "text"),
        [
            ("5000", "资本金为3万5000。"),
            ("5000", "资本金为三万5000。"),
            ("7,500 kW", "出力は3万7,500kWです。"),
            ("500 kg", "總重2千500kg"),
        ],
    )
    def test_no_number_starts_after_a_multiplier(self, phrase: str, text: str) -> None:
        # Regression: a number is cut off the text it is glued to, here in
        # its middle.
        assert phrase_in_text(phrase, text) is False

    @pytest.mark.parametrize(
        ("text", "language", "numbers"),
        [
            # Hebrew joins a proclitic to a numeral with a hyphen or a
            # maqaf, or glues it; Arabic glues it.
            ("החברה נוסדה ב-1990.", "he", {1990}),
            ("נוסדה ב־1990", "he", {1990}),
            ("יש ב5 מקומות", "he", {5}),
            ("וב-5 מקומות", "he", {5}),
            ("ל-3 חברות", "he", {3}),
            # Pointed: the points are dropped, as normalization drops them.
            ("בְּ-1990 נוסדה", "he", {1990}),
            ("و5 مواقع", "ar", {5}),
            ("وال7", "ar", {7}),
        ],
    )
    def test_digits_after_a_word_of_proclitics_are_a_number(
        self, text: str, language: str, numbers: set[float]
    ) -> None:
        assert stated_numbers(text, language) == numbers

    @pytest.mark.parametrize(
        ("text", "language"),
        [
            ("COVID-19", "en"),
            ("A-5", "en"),
            ("x-1990", "en"),
            ("Zortal13", "en"),
            ("3rd", "en"),
            # A Hebrew or Arabic word that is no run of proclitics is a word
            # the number is part of, as a Latin one is.
            ("שנת-1990", "he"),
            ("תאגיד שנה5", "he"),
            ("تأسست الشركة عام1990", "ar"),
            ("كتاب5", "ar"),
        ],
    )
    def test_a_number_inside_a_word_stays_none(self, text: str, language: str) -> None:
        assert stated_numbers(text, language) == set()

    @pytest.mark.parametrize(
        ("text", "language", "numbers"),
        [
            ("增长率为-3.2%。", "zh", {-3.2}),
            ("気温は-5°Cです。", "ja", {-5}),
            ("気温は−5℃です。", "ja", {-5}),
            ("อุณหภูมิ-5°Cครับ", "th", {-5}),
            ("อัตรา-๓.๒%ครับ", "th", {-3.2}),
            # One sign rule, so a name that writes a dash before its number
            # writes the number's sign too.
            ("新冠-19疫情", "zh", {-19}),
        ],
    )
    def test_a_minus_glued_after_unspaced_text_is_a_sign(
        self, text: str, language: str, numbers: set[float]
    ) -> None:
        assert stated_numbers(text, language) == numbers

    @pytest.mark.parametrize(
        ("text", "numbers"),
        [
            ("순이익은 -3억 원이다.", {-300_000_000}),
            ("利润为-12亿元。", {-1_200_000_000}),
            ("利润为 -12亿元。", {-1_200_000_000}),
            ("損益は-3億円です。", {-300_000_000}),
            ("損益は−3億円です。", {-300_000_000}),
            ("-5천만 원", {-50_000_000}),
            ("去年为3亿元，今年为-3亿元", {300_000_000, -300_000_000}),
            # Digits grouped by a plain space: each group and the whole,
            # the first and the whole signed.
            ("-3 500", {-3, 500, -3500}),
        ],
    )
    def test_a_magnitude_keeps_its_sign(self, text: str, numbers: set[float]) -> None:
        assert stated_numbers(text) == numbers

    @pytest.mark.parametrize(
        ("text", "numbers"),
        [
            # A dash between two numbers that write the same unit, past
            # their magnitude numerals, joins a range.
            ("2020年-2021年", {2020, 2021}),
            ("3억-5억 원", {300_000_000, 500_000_000}),
            ("5천만원-1억원", {50_000_000, 100_000_000}),
            ("3억 원-5억 원", {300_000_000, 500_000_000}),
            ("1万-2万円", {10_000, 20_000}),
            ("9千-1万元", {9_000, 10_000}),
            ("3명-5명", {3, 5}),
            ("3วัน-5วัน", {3, 5}),
            ("๓วัน-๕วัน", {3, 5}),
            ("๓-๕", {3, 5}),
            ("1990-1995年", {1990, 1995}),
            # A unit of another kind after the number, or a word before the
            # dash: a sign, though a number opens the clause.
            ("2023年净利润为-3亿元", {2023, -300_000_000}),
            ("利润从3亿元降至-2亿元", {300_000_000, -200_000_000}),
            # A range that writes its unit on its first number only reads
            # as a number and a negative one.
            ("2020年-2021", {2020, -2021}),
        ],
    )
    def test_a_dash_between_two_numbers_is_a_range(
        self, text: str, numbers: set[float]
    ) -> None:
        assert stated_numbers(text) == numbers

    @pytest.mark.parametrize(
        ("text", "language", "end", "numbers"),
        [
            # A date or a time closes with its smallest unit and the next
            # opens with its largest.
            (
                "合同期限为2020年1月1日-2022年12月31日。",
                "zh",
                "2022年12月31日",
                {2020, 1, 2022, 12, 31},
            ),
            (
                "活动时间：9月30日10时-10月8日24时。",
                "zh",
                "10月8日24时",
                {9, 30, 10, 8, 24},
            ),
            ("営業時間は9時30分-17時です。", "ja", "17時", {9, 30, 17}),
            ("北緯28度10分-32度13分。", "zh", "32度13分", {28, 10, 32, 13}),
            ("期間は2023年第3四半期-2024年です。", "ja", "2024年", {2023, 2024}),
            ("統治は8世紀-1349年です。", "ja", "1349年", {8, 1349}),
            # A length of time, a length and a weight.
            ("合同期为6个月-1年。", "zh", "1年", {6, 1}),
            ("所要時間は90分-2時間です。", "ja", "2時間", {90, 2}),
            ("ระยะเวลา 6 เดือน-1 ปี", "th", "1 ปี", {6, 1}),
            ("距离为500米-2公里。", "zh", "2公里", {500, 2}),
            ("ระยะทาง 500เมตร-2กิโลเมตร", "th", "2กิโลเมตร", {500, 2}),
            ("重量为800克-1公斤。", "zh", "1公斤", {800, 1}),
            # A date's unit with a word on it, before another date's.
            ("在位は1548年頃-1636年です。", "ja", "1636年", {1548, 1636}),
            ("見頃は9月下旬-10月上旬です。", "ja", "10月上旬", {9, 10}),
        ],
    )
    def test_a_range_may_change_its_unit_to_a_larger_one(
        self, text: str, language: str, end: str, numbers: set[float]
    ) -> None:
        # Regression: the end read as a negative number (-2022), so neither
        # it nor the whole range matched.
        assert stated_numbers(text, language) == numbers
        assert phrase_in_text(end, text, language) is True
        assert phrase_in_text(f"-{end}", text, language) is False

    @pytest.mark.parametrize(
        ("text", "language", "value"),
        [
            # A smaller unit than the date's, or one of another measure, is
            # of a value beside the date.
            ("月度得分变化：3月-5分，5月+3分。", "zh", "5分"),
            ("指数在2023年-5点收盘。", "zh", "5点"),
            ("交付周期变化：2022年-3天，2023年-5天。", "zh", "5天"),
            ("天数变化：1月1日-5天，1月2日+3天。", "zh", "5天"),
            ("交付周期变化：3月-2个月。", "zh", "2个月"),
            ("水位变化：1月-2米，2月+1米。", "zh", "2米"),
            ("売上は2023年-3億円でした。", "ja", "3億円"),
            ("気温は1月-5度でした。", "ja", "5度"),
            ("记录：8时30分-5度，9时-4度。", "zh", "5度"),
            # A word after a unit that no date writes.
            ("得分从3分降至-5分。", "zh", "5分"),
            ("气温从3度降至-5度。", "zh", "5度"),
            ("利润从3亿元降至-2亿元。", "zh", "2亿元"),
        ],
    )
    def test_a_value_after_a_number_keeps_its_sign(
        self, text: str, language: str, value: str
    ) -> None:
        assert phrase_in_text(f"-{value}", text, language) is True
        assert phrase_in_text(value, text, language) is False

    @pytest.mark.parametrize(
        ("phrase", "text", "language", "expected"),
        [
            ("-3.2%", "增长率为-3.2%。", "zh", True),
            ("3.2%", "增长率为-3.2%。", "zh", False),
            ("-3.2%", "増加率は-3.2%です。", "ja", True),
            ("3.2%", "増加率は-3.2%です。", "ja", False),
            ("-3.2%", "อัตรา-3.2%ครับ", "th", True),
            ("3.2%", "อัตรา-3.2%ครับ", "th", False),
            ("-5 °C", "气温为-5°C。", "zh", True),
            ("5 °C", "气温为-5°C。", "zh", False),
            ("-5 °C", "気温は-5°Cです。", "ja", True),
            ("5 °C", "気温は-5°Cです。", "ja", False),
            ("-5 °C", "気温は−5℃です。", "ja", True),
            ("5 °C", "気温は−5℃です。", "ja", False),
            ("-5 °C", "อุณหภูมิ-5°Cครับ", "th", True),
            ("5 °C", "อุณหภูมิ-5°Cครับ", "th", False),
            ("-5", "気温は-5°Cです。", "ja", True),
            ("5", "気温は-5°Cです。", "ja", False),
            ("-3亿元", "2023年净利润为-3亿元", "zh", True),
            ("3亿元", "2023年净利润为-3亿元", "zh", False),
            # Spaced, and in English, as before.
            ("-3.2%", "增长率为 -3.2%。", "zh", True),
            ("3.2%", "增长率为 -3.2%。", "zh", False),
            ("-3.2%", "성장률은 -3.2%이다.", "ko", True),
            ("3.2%", "성장률은 -3.2%이다.", "ko", False),
            ("-3.2%", "It fell -3.2%.", "en", True),
            ("3.2%", "It fell -3.2%.", "en", False),
        ],
    )
    def test_a_glued_minus_keeps_its_sign_in_a_phrase(
        self, phrase: str, text: str, language: str, expected: bool
    ) -> None:
        assert phrase_in_text(phrase, text, language) is expected

    @pytest.mark.parametrize(
        ("phrase", "text", "language"),
        [
            ("1990", "1990-1995年", "zh"),
            ("1995", "1990-1995年", "zh"),
            ("3", "3-5个", "zh"),
            ("5", "3-5个", "zh"),
            ("2021年", "2020年-2021年", "zh"),
            ("2021", "2020年-2021年", "zh"),
            ("5억 원", "3억-5억 원", "ko"),
            ("5억 원", "3억 원-5억 원", "ko"),
            ("1억원", "5천만원-1억원", "ko"),
            ("5月", "3月-5月", "ja"),
            ("5", "3วินาที-5วินาที", "th"),
            # A compound dash after a Latin letter still joins.
            ("COVID-19", "新型コロナCOVID-19の流行", "ja"),
            ("19", "COVID-19", "en"),
            ("第3回", "第3回大会", "ja"),
        ],
    )
    def test_a_range_or_compound_in_a_phrase(
        self, phrase: str, text: str, language: str
    ) -> None:
        assert phrase_in_text(phrase, text, language) is True

    @pytest.mark.parametrize(
        ("phrase", "text", "language", "expected"),
        [
            # A dash glued between a letter of a script that writes no space
            # between words and a number is the number's sign, in a name
            # too: the name matches as written, its bare number and the name
            # without the dash do not (a documented limit).
            ("新冠-19", "新冠-19疫情", "zh", True),
            ("19", "新冠-19疫情", "zh", False),
            ("新冠19", "新冠-19疫情", "zh", False),
            ("新冠-19", "新冠19疫情", "zh", False),
            ("19", "コロナ-19の影響", "ja", False),
        ],
    )
    def test_a_name_with_a_glued_dash_writes_a_sign(
        self, phrase: str, text: str, language: str, expected: bool
    ) -> None:
        assert phrase_in_text(phrase, text, language) is expected

    @pytest.mark.parametrize(
        ("phrase", "text", "language", "expected"),
        [
            # A sum of money glued to the text before it is a token of its
            # own, its letters its magnitude.
            ("$5m", "費用は$5mです", "ja", True),
            ("$5M", "費用は$5Mです", "ja", True),
            ("$5m", "费用为$5m", "zh", True),
            ("$5m", "费用为$5m左右", "zh", True),
            ("$5m", "ราคา$5mครับ", "th", True),
            ("$5m", "비용은$5m입니다", "ko", True),
            ("£5m", "費用は£5mでした", "ja", True),
            ("€3bn", "売上は€3bnです", "ja", True),
            ("$5", "費用は$5です", "ja", True),
            ("$5m", "費用は $5m です", "ja", True),
            # Two in one run: each cut where its own currency sign is.
            ("$1m", "費用は$5m、手数料は$1mです", "ja", True),
            ("$5m", "費用は$5m、手数料は$1mです", "ja", True),
            # Still no unit, nor another unit.
            ("$5m", "費用は$5m/sです", "ja", False),
            ("5 m", "費用は$5mです", "ja", False),
            ("5 m", "長さは5Mです", "ja", False),
            ("5m", "5m/sです", "ja", False),
        ],
    )
    def test_a_sum_of_money_glued_to_unspaced_text(
        self, phrase: str, text: str, language: str, expected: bool
    ) -> None:
        assert phrase_in_text(phrase, text, language) is expected

    @pytest.mark.parametrize(
        ("text", "numbers"),
        [
            ("코로나-19 확진자", {19}),
            ("아리랑-3호 위성", {3}),
            ("기온은-5°C이다.", {5}),
            ("순이익은-3억 원이다.", {300_000_000}),
            # A sign after a space or at the start is one.
            ("기온은 -5°C이다.", {-5}),
            ("순이익은 -3억 원이다.", {-300_000_000}),
            ("-5천만 원", {-50_000_000}),
        ],
    )
    def test_a_dash_glued_to_hangul_is_a_hyphen(
        self, text: str, numbers: set[float]
    ) -> None:
        # Korean writes a space between words and before a minus sign, so a
        # dash glued to a Hangul letter joins the word, as after a Latin
        # letter; both readers read it so.
        assert stated_numbers(text, "ko") == numbers

    @pytest.mark.parametrize(
        ("phrase", "text", "expected"),
        [
            ("코로나-19", "코로나19 확진자", True),
            ("코로나19", "코로나-19 확진자", True),
            ("19", "코로나-19 확진자", True),
            ("아리랑-3호", "아리랑 3호 위성", True),
            ("3호", "아리랑-3호 위성", True),
            ("5 °C", "기온은-5°C이다.", True),
            ("-5 °C", "기온은-5°C이다.", False),
            ("3.2%", "성장률은-3.2%이다.", True),
            ("-3.2%", "성장률은-3.2%이다.", False),
            ("-5 °C", "기온은 -5°C이다.", True),
            ("5 °C", "기온은 -5°C이다.", False),
            # A lone letter before it joins the number, as in "Type-A".
            ("3", "제-3장", False),
            ("제3장", "제-3장", True),
        ],
    )
    def test_a_dash_glued_to_hangul_is_a_hyphen_in_a_phrase(
        self, phrase: str, text: str, expected: bool
    ) -> None:
        assert phrase_in_text(phrase, text, "ko") is expected

    def test_normalization_keeps_a_glued_sign(self) -> None:
        assert tokenize("増加率は-3.2%です") == ["増加率は-3.2%です"]
        assert tokenize("2020年-2021年") == ["2020年", "2021年"]
        assert tokenize("3억 원-5억 원") == ["3억", "원", "5억", "원"]
        assert tokenize("气温为−5°C") == ["气温为-5°c"]
        # After Hangul a hyphen: a space, or nothing next to a lone letter.
        assert tokenize("코로나-19") == ["코로나", "19"]
        assert tokenize("제-3장") == ["제3장"]
        # Token F1 reads the sign as part of the number.
        assert token_f1("增长率为-3.2%", "3.2%") == 0.0
        assert token_f1("增长率为-3.2%", "-3.2%") > 0.0

    def test_glued_numbers_read_in_linear_time(self) -> None:
        # A glued dash scans the letters before it, to the number or the
        # word before them, once; a range compares the unit after the next
        # number once; a number glued to a Hebrew or Arabic letter scans the
        # word before it once. Long runs of each, in a child process, so that
        # a quadratic scan fails at the timeout instead of hanging.
        script = (
            "from unified_kg_rag.evaluation.text_matching import"
            " phrase_in_text, stated_numbers, tokenize\n"
            "for text in ['字' * 200_000 + '-1', '가 ' * 100_000 + '가-1',"
            " '1' + '年' * 200_000 + '-1' + '年' * 200_000, 'ב' * 200_000 + '5',"
            " '字-' * 100_000 + '1', '費用は$5mです' * 20_000]:\n"
            "    stated_numbers(text)\n"
            "    phrase_in_text('$5m', text)\n"
            "    phrase_in_text('-1', text)\n"
            "    tokenize(text)\n"
        )
        try:
            subprocess.run([sys.executable, "-c", script], check=True, timeout=60)
        except subprocess.TimeoutExpired:
            pytest.fail("glued numbers took over 60 s to read")


class TestReadingTime:
    """``stated_numbers`` reads each number's surroundings near it, with
    the readings the patterns give over the whole text before and after it
    (``_Surroundings``), so a long answer reads in time linear in its
    length."""

    # Texts that reach each pattern's edge: an enumerator after tabs or a
    # bracket, a citation marker across lines or never closed, "第" before a
    # space and a newline, "not" with its words across lines and runs of
    # spaces, ordinals and "even" after a number, glued CJK and Thai text.
    _CORPUS = (
        "1. Acme\n2. Beta\n\t3) Gamma\n (4) Delta\n[5] Epsilon\n x6. Zeta",
        "Acme [1], Beta [2, 3] and Gamma [4-6]: three vendors [7\n8].",
        "[1, 2, 3 and 4] [5,\n 6] [7 [8] 9] ]10 [11",
        "第3回, 第 3, 第\n3, 第 \n3, 第\t\n3, 第二, 三つ目, 3番目, 두 번째, 2번째",
        "Not one vendor. not  even   a\nsingle one. Not one but three. not\n\none",
        "It is not one of them; not one, but two; NOT A SINGLE one.",
        "한 곳도 없습니다. 一社もありません。一家也没有。1 곳도. 1社も",
        "twenty-first, vingt et unième, 21st, the 3rd, 4th of July",
        "重1重1重1 共42人 ราคา500บาท ב-1990 و5 增长率为-3.2% 3억-5억 원",
        "La population est de 3 500 habitants, aucun 2, kein 3.",
        "\n\n  (1)\n\t[2]\n3.\n 4)",
    )

    @staticmethod
    def _read_over_the_whole_text(
        body: str, start: int, end: int, value: float, ordinal: re.Pattern[str] | None
    ) -> float | None:
        # The reading's definition: each pattern over all the text before
        # and after the number.
        before, after = body[:start], body[end:]
        if tm._ENUMERATOR_BEFORE.search(before) and tm._ENUMERATOR_AFTER.match(after):
            return None
        if tm._CITATION_BEFORE.search(before) and tm._CITATION_AFTER.match(after):
            return None
        if tm._ORDINAL_BEFORE.search(before) or tm._ORDINAL_AFTER.match(after):
            return None
        if ordinal is not None and ordinal.match(after):
            return None
        if value == 1 and (
            (tm._NOT_ONE_BEFORE.search(before) and not tm._BUT_AFTER.match(after))
            or tm._NOT_EVEN_ONE.match(after)
        ):
            return 0.0
        return value

    @staticmethod
    def _texts() -> list[str]:
        # The corpus and texts drawn from the characters and words the
        # patterns read, seeded.
        pieces = [
            *"[]()\n \t,-–.1203x第目째番도も社",
            "not",
            "even",
            "a",
            "single",
            "one",
            "but",
            "of",
            "Acme",
            "  ",
            "\n\n",
            "12",
            "1,",
            "\t(",
            "[1",
            "]",
        ]
        rng = random.Random(7)
        drawn = [
            "".join(rng.choice(pieces) for _ in range(rng.randint(1, 30)))
            for _ in range(1_000)
        ]
        return [*TestReadingTime._CORPUS, *drawn]

    def test_each_place_reads_as_over_the_whole_text(self) -> None:
        ordinal = tm._ORDINALS["en"]
        wrong = []
        for body in self._texts():
            surroundings = tm._Surroundings(body)
            for start in range(len(body) + 1):
                for end in range(start, min(len(body), start + 3) + 1):
                    for value in (1.0, 3.0):
                        got = surroundings.number_at(start, end, value, ordinal)
                        want = self._read_over_the_whole_text(
                            body, start, end, value, ordinal
                        )
                        if got != want:
                            wrong.append((body, start, end, value, got, want))
        assert not wrong, wrong[:5]

    def test_the_numbers_stated_are_those_over_the_whole_text(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        texts = self._texts()
        languages = (None, "ko", "ja", "zh", "fr", "de")
        stated = {
            (t, lang): stated_numbers(t, lang) for t in texts for lang in languages
        }

        def over_the_whole_text(
            self: tm._Surroundings,
            start: int,
            end: int,
            value: float,
            ordinal: re.Pattern[str] | None,
        ) -> float | None:
            return TestReadingTime._read_over_the_whole_text(
                self.body, start, end, value, ordinal
            )

        monkeypatch.setattr(tm._Surroundings, "number_at", over_the_whole_text)
        assert {key: stated_numbers(*key) for key in stated} == stated

    # Number-dense answers (a start, a piece, how many of it, an end, the
    # language): each number used to search the whole text before it with
    # four patterns. A long citation marker, never closed and closed, and a
    # long list of numbers read the markers' runs once.
    _DENSE: tuple[tuple[str, str, int, str, str | None], ...] = (
        ("", "1km/", 20_000, "", None),
        ("", "重1", 20_000, "", None),
        ("", "1°", 20_000, "", None),
        ("", "字-1", 20_000, "", None),
        ("", "ב5 ", 20_000, "", "he"),
        ("", "ราคา500บาท", 8_000, "", "th"),
        ("", "[1, ", 20_000, "", None),
        ("[", "1, ", 40_000, "", None),
        ("[", "1, ", 20_000, "]", None),
        ("", "1, ", 20_000, "]", None),
        ("", "not one ", 10_000, "", None),
        ("", "三元，", 10_000, "", "zh"),
        ("", "aucun 1 ", 10_000, "", "fr"),
    )

    def test_a_number_dense_text_reads_its_numbers(self) -> None:
        # The timing check's inputs, read on every run, in a child process
        # so that a quadratic reading fails at the timeout instead of
        # hanging.
        script = (
            "from unified_kg_rag.evaluation.text_matching import stated_numbers\n"
            f"for head, piece, count, end, language in {self._DENSE!r}:\n"
            "    stated_numbers(head + piece * count + end, language)\n"
        )
        try:
            subprocess.run([sys.executable, "-c", script], check=True, timeout=60)
        except subprocess.TimeoutExpired:
            pytest.fail("stated_numbers took over 60 s on number-dense text")

    @pytest.mark.perf
    def test_a_number_dense_text_reads_in_linear_time(self) -> None:
        # 80,000 characters of numbers took half a minute when each number
        # searched the whole text before it; linear, they take a fraction of
        # a second, and the bound only catches a quadratic regression. CPU
        # time: a busy runner delays the process, it does not add to it.
        for head, piece, count, end, language in self._DENSE:
            started = time.process_time()
            stated_numbers(head + piece * count + end, language)
            assert time.process_time() - started < 3.0, head + piece


class TestNumberValue:
    """``number_value``: the one number a gold states, else ``None``."""

    @pytest.mark.parametrize(
        ("gold", "value"),
        [
            # One number.
            ("3", 3),
            ("4,486", 4486),
            ("4 486", 4486),
            ("-12 345 678", -12345678),
            ("three", 3),
            ("none", 0),
            ("0", 0),
            ("-5", -5),
            ("\u22125", -5),
            ("-3억 원", -300_000_000),
            ("500บาท", 500),
            # No number.
            ("", None),
            ("Acme", None),
            # Several: the gold is a phrase, not its first or least number.
            ("1990-1995", None),
            ("2020年-2021年", None),
            ("2 or 3", None),
            ("2 30", None),
            ("Jan 5, 2024", None),
            ("3 (as of 2024)", None),
        ],
    )
    def test_the_one_number_a_gold_states(self, gold: str, value: float | None) -> None:
        assert number_value(gold) == value
