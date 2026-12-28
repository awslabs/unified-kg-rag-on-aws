# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Property-based tests for the numbers and phrases an answer states
(``stated_numbers``, ``phrase_in_text``): a range states what its two ends
state, whatever mark joins them, a list what its items do, whatever mark
separates them, a product of units or a date is one, whatever dot writes it,
a hyphen between two words is a space in every script, a word of another script
reads the same glued to the word before it, a word later in a clause leaves an
amount as it was, a phrase with a unit is found inside such a
clause, a run of particles or of Turkish endings leaves the word before it and a
prefix the amount after it, the next word adds nothing to a number written in
digits, a number is the same whatever groups its digits and in Arabic and in
ASCII signs, and a sum of money wherever its currency sign stands."""

from __future__ import annotations

import re
import unicodedata

import pytest
from hypothesis import assume, given, settings
from hypothesis import strategies as st

from unified_kg_rag.domain.languages import profiles
from unified_kg_rag.evaluation import text_matching as tm
from unified_kg_rag.evaluation.text_matching import (
    normalize_answer,
    number_value,
    phrase_in_text,
    script_tokens,
    stated_numbers,
)
from unified_kg_rag.shared.utils.common import match_fold
from unified_kg_rag.shared.utils.scripts import SCRIPTS, Script, Spacing

pytestmark = pytest.mark.property

# Every two units of one measure (``LanguageProfile.measure_units``), and
# whether the second is as large as the first or writes its letters on
# ("分", "分钟"). A unit that an earlier measure of the language writes too
# ("分", a minute of time and of arc) is read as that one's, so it opens no
# pair of the later one; 千米 and 米 write one unit after a numeral.
_PAIRS = [
    (
        language.code.value,
        first,
        second,
        place <= other or second.startswith(first),
    )
    for language in profiles()
    for index, measure in enumerate(language.measure_units)
    for place, units in enumerate(measure)
    for other, others in enumerate(measure)
    for first in units
    for second in others
    if not any(first in u for m in language.measure_units[:index] for u in m)
    and (place <= other or first.removeprefix("千") != second)
]


@settings(max_examples=400, deadline=None)
@given(
    pair=st.sampled_from(_PAIRS),
    start=st.integers(min_value=1, max_value=2999),
    end=st.integers(min_value=1, max_value=2999),
    space=st.sampled_from(["", " "]),
)
def test_a_dash_between_two_units_of_a_measure_joins_a_range_that_grows(
    pair: tuple[str, str, str, bool], start: int, end: int, space: str
) -> None:
    language, first, second, grows = pair
    opening, closing = f"{start}{space}{first}", f"{end}{space}{second}"
    text = f"{opening}-{closing}"
    if grows:
        assert stated_numbers(text, language) == stated_numbers(
            opening, language
        ) | stated_numbers(closing, language)
    # Before a smaller unit the dash is the sign of a value.
    assert phrase_in_text(closing, text, language) is grows
    assert phrase_in_text(f"-{closing}", text, language) is not grows


@settings(max_examples=300, deadline=None)
@given(
    number=st.integers(min_value=1, max_value=9999),
    space=st.sampled_from(["", " "]),
    unit=st.sampled_from(["kg", "km/h", "ms", "GB", "°C", "m", "M", "k", "名"]),
    glued=st.sampled_from(["的产品由", "で", "ของ"]),
    later=st.sampled_from(["AWS", "Acme2", "X", "公司", "会社", "บริษัท", "회사"]),
    tail=st.sampled_from(["", "提供", "が払う", "に3台"]),
)
def test_a_word_later_in_unspaced_text_leaves_an_amount_as_it_was(
    number: int, space: str, unit: str, glued: str, later: str, tail: str
) -> None:
    clause = f"重量は{number}{space}{unit}{glued}"
    for gold in (f"{number}{unit}", f"{number} {unit}", str(number)):
        assert phrase_in_text(gold, clause + later + tail) is phrase_in_text(
            gold, clause
        ), gold


@settings(max_examples=300, deadline=None)
@given(
    number=st.integers(min_value=1, max_value=9999),
    unit=st.sampled_from(["m", "mm", "kg", "GB", "km/h", "°C", "N·m"]),
    space=st.sampled_from(["", " "]),
    before=st.sampled_from(["", "約", "×", "±", "+", "→", "≒"]),
    after=st.sampled_from(["", "以上", "以内の板"]),
    rest=st.sampled_from(["です", "の板", "から、AWS"]),
)
def test_a_phrase_with_a_unit_is_found_inside_unspaced_text(
    number: int, unit: str, space: str, before: str, after: str, rest: str
) -> None:
    phrase = f"{number} {unit} {after}"
    text = f"値は{before}{number}{unit}{space}{after}{rest}"
    assert phrase_in_text(phrase, text)
    # In its case only: "5 m" is not in "5Mです".
    assert not phrase_in_text(phrase, text.replace(unit, unit.swapcase()))


# How an amount may be written around its number: glued or spaced, with a
# currency sign, a percent, a degree, a unit symbol or a word.
_AMOUNTS = [
    "{}", "${}", "₩{}", "{}€", "{}%", "{} %", "{}°C", "{} °C", "{}°", "{}'", "{}kg",
    "{} kg", "{} m", "{}km/h", "{} BC", "{}명", "{}년", "{}만 원", "{}年", "{}円", "{}度",
    "{} 个月", "{}คน", "{} ปี", "{}م",
]  # fmt: skip
_RANGE_DASHES = "-\u2010\u2011\u2012\u2013\u2014\u2015\u2212"
_RANGE_TILDES = "~\uff5e\u301c\u223c"


@settings(max_examples=600, deadline=None)
@given(
    amount=st.sampled_from(_AMOUNTS),
    unit_once=st.booleans(),
    ends=st.tuples(st.integers(1, 2999), st.integers(1, 2999)),
    signed=st.booleans(),
    marks=st.lists(
        st.sampled_from(_RANGE_DASHES + _RANGE_TILDES), min_size=2, max_size=2
    ),
    spaced=st.tuples(st.booleans(), st.booleans()),
    language=st.sampled_from([None, "en", "ko", "ja", "zh", "th", "ar"]),
)
def test_a_range_reads_the_same_with_any_mark_and_spacing(
    amount: str,
    unit_once: bool,
    ends: tuple[int, int],
    signed: bool,
    marks: list[str],
    spaced: tuple[bool, bool],
    language: str | None,
) -> None:
    low, high = ends
    opening = str(low) if unit_once else amount.format(low)
    closing = amount.format(high)
    if signed:
        opening = f"-{opening}"
    first, second = (
        f"{opening} {mark} {closing}" if space else f"{opening}{mark}{closing}"
        for mark, space in zip(marks, spaced, strict=True)
    )
    numbers = stated_numbers(opening, language) | stated_numbers(closing, language)
    assert stated_numbers(first, language) == numbers, first
    assert normalize_answer(first, language) == normalize_answer(second, language)
    for gold in (closing, second):
        assert phrase_in_text(gold, first, language), gold
    if closing[0].isdigit() and low != high:
        assert not phrase_in_text(f"-{closing}", first, language)


@settings(max_examples=200, deadline=None)
@given(
    before=st.sampled_from(["", " ", "약", "温度", "about ", "5", "5%", "(", "Acme"]),
    tilde=st.sampled_from(_RANGE_TILDES),
    number=st.integers(1, 2999),
)
def test_a_tilde_is_never_a_sign(before: str, tilde: str, number: int) -> None:
    text = f"{before}{tilde}{number}"
    assert all(value >= 0 for value in stated_numbers(text))
    assert "-" not in normalize_answer(text)


def _spells(ch: str) -> bool:
    """Whether NFKC writes ``ch`` in letters and marks only ("ŀ" is "l·")."""
    return all(
        unicodedata.category(c)[0] in "LM" for c in unicodedata.normalize("NFKC", ch)
    )


def _words(scripts: list[Script]) -> st.SearchStrategy[str]:
    """Words of one of ``scripts``: a letter, then letters and combining marks."""
    return st.sampled_from(
        [
            [
                ch
                for low, high in script.ranges
                for ch in map(chr, range(low, high + 1))
                if _spells(ch)
            ]
            for script in scripts
        ]
    ).flatmap(
        lambda chars: st.text(st.sampled_from(chars), min_size=1, max_size=6).filter(
            lambda word: word[0].isalpha()
        )
    )


# The scripts written with spaces between words.
_SPACED = [script for script in SCRIPTS if script.spacing is Spacing.SPACED]
_SPACED_WORDS = _words(_SPACED)


# Items of a list in scripts of every spacing, none a part of another, and
# the marks that separate them with no space after (not ":", ",", "·" and
# "•", which may write one value of two numbers, nor '"', "?" and a dot, which
# a number may end with before the dash of a range).
_ITEMS = [
    *("Acme", "Beta Works", "가나다", "东方公司", "ユニオン", "กรุงเทพ"),
    *("42", "8848 m", "-5°C", "5%", "$10", "3명", "第三", "二十人"),
]
_SEPARATORS = "、。，；！・;!|=()[]「」“"


@settings(max_examples=600, deadline=None)
@given(
    items=st.lists(st.sampled_from(_ITEMS), min_size=1, unique=True),
    mark=st.sampled_from(_SEPARATORS),
)
def test_a_mark_separates_the_items_of_a_list(items: list[str], mark: str) -> None:
    text = mark.join(items)
    for item in _ITEMS:
        assert phrase_in_text(item, text) is (item in items), item
    assert stated_numbers(text) == frozenset().union(*map(stated_numbers, items))


# Products of units, their first part read alone after a number or not, and
# how a text writes one: the dot, the space before it and the words around.
_PRODUCTS = [
    *(("N", "m"), ("kgf", "m"), ("mA", "h"), ("kV", "A"), ("nΩ", "m")),
    *(("L", "mol−1"), ("J", "K−1"), ("mg", "kg−1"), ("T", "m3"), ("PW", "h")),
]
_PRODUCT_TEXTS = ["{}", "a value of {}.", "最大値は{}です", "값은 {}이다"]


# The middle dot, the marks typed for it and the dot of Japanese text.
_DOTS = "·•‧∙⋅․ㆍ・･"


@settings(max_examples=600, deadline=None)
@given(
    number=st.integers(2, 9999),
    product=st.sampled_from(_PRODUCTS),
    dots=st.tuples(st.sampled_from(_DOTS), st.sampled_from(_DOTS)),
    spaces=st.tuples(
        st.sampled_from(["", " ", "  "]), st.sampled_from(["", " ", "  "])
    ),
    frame=st.sampled_from(_PRODUCT_TEXTS),
)
def test_a_product_of_units_is_one_unit(
    number: int,
    product: tuple[str, str],
    dots: tuple[str, str],
    spaces: tuple[str, str],
    frame: str,
) -> None:
    first, second = product
    text = frame.format(f"{number}{spaces[0]}{first}{dots[0]}{second}")
    assert phrase_in_text(f"{number}{spaces[1]}{first}{dots[1]}{second}", text)
    assert phrase_in_text(str(number), text)
    assert phrase_in_text(f"{first}{dots[1]}{second}", text)
    assert not phrase_in_text(f"{number}{spaces[1]}{first}", text)
    assert number in stated_numbers(text)


@settings(max_examples=300, deadline=None)
@given(
    parts=st.lists(st.integers(1, 99), min_size=2, max_size=3),
    dots=st.tuples(st.sampled_from(_DOTS), st.sampled_from(_DOTS)),
    word=st.sampled_from(["", " 사건", "事件", "階"]),
)
def test_a_dot_between_digits_reads_the_same_whatever_dot_it_is(
    parts: list[int], dots: tuple[str, str], word: str
) -> None:
    phrase, text = (dot.join(map(str, parts)) + word for dot in dots)
    assert phrase_in_text(phrase, f"1980, {text}.")


@settings(max_examples=300, deadline=None)
@given(
    number=st.integers(0, 10**6).map(str),
    numeral=st.text("〇一二三四五六七八九", min_size=1, max_size=4),
    space=st.sampled_from(["", " "]),
)
def test_only_a_multiplier_joins_the_digits_of_two_systems(
    number: str, numeral: str, space: str
) -> None:
    for text in (f"{numeral}{space}{number}", f"{number}{space}{numeral}"):
        assert phrase_in_text(number, text, "zh"), text
        assert phrase_in_text(numeral, text, "zh"), text
    for multiplier in "十百千万億":
        joined = f"{numeral}{multiplier}{space}{number}元"
        assert not phrase_in_text(f"{number}元", joined, "zh"), joined


@settings(max_examples=300, deadline=None)
@given(
    tens_of_thousands=st.integers(1, 9999),
    rest=st.integers(1, 9999),
    form=st.sampled_from([("ja", "万", "円"), ("zh", "萬", "元"), ("ko", "만", "원")]),
)
def test_a_number_written_with_a_multiplier_is_one_number(
    tens_of_thousands: int, rest: int, form: tuple[str, str, str]
) -> None:
    language, multiplier, unit = form
    number = f"{tens_of_thousands}{multiplier}{rest}"
    for text in (number, number + unit, f"{number} kg"):
        assert stated_numbers(text, language) == {tens_of_thousands * 10**4 + rest}
        for part in (tens_of_thousands, rest):
            assert not phrase_in_text(str(part), text, language), (part, text)


# Words whose first letter is a numeral too, and whose second is none.
_NUMERAL_WORDS = {
    "ko": ["이상", "이다", "일자리", "사용자", "오류", "구독자", "이사"],
    "zh": ["一直", "二手", "三角", "五岁", "两侧", "兩"],
    "ja": ["一般", "二次", "三角形", "五輪"],
}


@settings(max_examples=300, deadline=None)
@given(
    number=st.integers(1, 9999),
    form=st.sampled_from([("ja", "万"), ("zh", "萬"), ("zh", "亿"), ("ko", "만")]),
    space=st.sampled_from(["", " "]),
    data=st.data(),
)
def test_the_next_word_adds_nothing_to_a_number_in_digits(
    number: int, form: tuple[str, str], space: str, data: st.DataObject
) -> None:
    language, multiplier = form
    word = data.draw(st.sampled_from(_NUMERAL_WORDS[language]))
    amount = f"{number}{multiplier}"
    assert stated_numbers(amount + space + word, language) == stated_numbers(
        amount, language
    )


@settings(max_examples=600, deadline=None)
@given(first=_SPACED_WORDS, second=_SPACED_WORDS, number=st.integers(0, 2999))
def test_a_hyphen_is_a_space_in_every_script_written_with_them(
    first: str, second: str, number: int
) -> None:
    # A letter and more, once what the fold drops is gone: beside a lone
    # letter the hyphen is deleted ("Type-A").
    for word in (first, second):
        folded = match_fold(word, keep_case=True)
        assume(folded[:1].isalpha() and len(folded) > 1)
    for after in (second, str(number)):
        compound, spaced = f"{first}-{after}", f"{first} {after}"
        assert normalize_answer(compound) == normalize_answer(spaced)
        assert phrase_in_text(spaced, compound) and phrase_in_text(compound, spaced)
    assert all(value >= 0 for value in stated_numbers(f"{first}-{number}"))


# What a word of another script follows: a number, an amount, a name.
_BEFORE_A_SCRIPT = [
    *("2024", "25", "1,200", "-7", "3.5", "5 km", "30 °C", "7%", "$10", "$5m"),
    *("UK", "Acme Corp", "C3", "GPT-4", "AWS", "Нева 5", "Άλφα", "שלום"),
]


@settings(max_examples=600, deadline=None)
@given(
    before=st.sampled_from(_BEFORE_A_SCRIPT),
    word=_words([s for s in _SPACED if s.name not in tm._LABEL_SCRIPTS]),
)
def test_a_word_of_another_script_reads_the_same_glued_or_spaced(
    before: str, word: str
) -> None:
    glued, spaced = f"{before}{word}", f"{before} {word}"
    for gold in (*_BEFORE_A_SCRIPT, glued, spaced):
        assert phrase_in_text(gold, glued) is phrase_in_text(gold, spaced), gold
    ordinal = re.match(tm._HINDI_ORDINAL, word) and before[-1].isdigit()
    assert phrase_in_text(before, glued) is not bool(ordinal)
    assert stated_numbers(glued) == stated_numbers(spaced)


@settings(max_examples=600, deadline=None)
@given(
    parts=st.lists(
        st.sampled_from(["A", "b", "X", "AT", "ray", "Type", "C3", "29", "2024"]),
        min_size=2,
        max_size=3,
        unique=True,
    ),
    around=st.sampled_from(
        [("在", "播出"), ("日本の", "です"), ("一", "型"), ("ผล", "ของ")]
        # Korean writes a space before a word.
        + [("", "입니다"), ("", "は"), ("由", "")]
    ),
)
def test_a_compound_reads_the_same_in_text_without_spaces(
    parts: list[str], around: tuple[str, str]
) -> None:
    assume(not parts[0].isdigit())
    compound, (before, after) = "-".join(parts), around
    for phrase in (compound, "".join(parts), " ".join(parts), *parts):
        assert phrase_in_text(phrase, f"{before}{compound}{after}") is (
            phrase_in_text(phrase, f"{before} {compound} {after}")
        ), phrase


@given(
    gold=st.sampled_from(["Acme", "서울 시장", "2024년", "3", "7%", "5km"]),
    particles=st.lists(st.sampled_from(tm._KOREAN_JOSA), max_size=3).map("".join),
)
def test_what_token_f1_reads_as_the_gold_is_found_too(
    gold: str, particles: str
) -> None:
    """Token F1 drops only a run of particles after a gold word, containment
    any short Hangul ending: the stricter rule never reads a gold that the
    wider one misses."""
    answer = gold + particles
    predicted, reference = script_tokens(
        normalize_answer(answer), normalize_answer(gold)
    )
    if predicted == reference:
        assert phrase_in_text(gold, answer)


# Every prefix Hebrew, Arabic and Amharic write onto the next word, with the
# language of its answers (English for Amharic, which has no profile).
_PREFIXES = [
    *((p, lang.code.value) for lang in profiles() for p in lang.proclitics),
    *((p, "en") for p in tm._AMHARIC_PROCLITICS),
]


@settings(max_examples=400, deadline=None)
@given(
    prefix=st.sampled_from(_PREFIXES),
    joint=st.sampled_from(["", "-", "\u05be"]),
    sign=st.sampled_from(["", "$"]),
    number=st.integers(1, 9999),
    unit=st.sampled_from(["km", "GB", "kg", "m", "°C", "km/h", "N\u00b7m", "%"]),
    spaces=st.tuples(st.sampled_from(["", " "]), st.sampled_from(["", " "])),
    other=st.sampled_from(["m", "M", "m/s", "%", ""]),
)
def test_a_prefix_leaves_the_amount_after_it_as_it_was(
    prefix: tuple[str, str],
    joint: str,
    sign: str,
    number: int,
    unit: str,
    spaces: tuple[str, str],
    other: str,
) -> None:
    letters, language = prefix
    written = f"{sign}{number}{spaces[0]}{unit}"
    for gold in (f"{number}{spaces[1]}{unit}", f"{number}{spaces[1]}{other}"):
        assert phrase_in_text(gold, f"{letters}{joint}{written}", language) is (
            phrase_in_text(gold, written, language)
        ), gold


# Names, numbers and amounts, and the endings Turkish writes after them.
_SET_OFF = [
    "Ankara",
    "TBMM",
    "Henry Cole",
    "1817",
    "%25",
    "30 °C",
    "5 m",
    "9–18",
    "Ali",
]
_ENDINGS = ["da", "den", "nin", "yı", "ya", "dır", "ki", "yle", "ca", "lük", "miz"]


@settings(max_examples=300, deadline=None)
@given(
    word=st.sampled_from(_SET_OFF),
    mark=st.sampled_from("'\u2019"),
    endings=st.lists(st.sampled_from(_ENDINGS), min_size=1, max_size=4),
)
def test_turkish_endings_leave_the_word_before_them_as_it_was(
    word: str, mark: str, endings: list[str]
) -> None:
    text = f"Cevap {word}{mark}{''.join(endings)}."
    for gold in _SET_OFF:
        assert phrase_in_text(gold, text) is (gold == word), gold


# What groups digits in threes: nothing, a comma, a plain, a no-break, a thin
# and a narrow no-break space; and India's commas, the last three and then twos.
_GROUPINGS = ["", ",", " ", "\u00a0", "\u2009", "\u202f", "lakhs"]


def _grouped(whole: int, by: str) -> str:
    """``whole`` with its digits grouped by one of ``_GROUPINGS``."""
    if by == "lakhs":
        return re.sub(r"(?<=\d)(?=(?:\d\d)*\d{3}$)", ",", str(whole))
    return f"{whole:,}".replace(",", by)


@settings(max_examples=400, deadline=None)
@given(
    whole=st.integers(-(10**9), 10**9),
    decimals=st.sampled_from(["", ".5", ".25"]),
    groupings=st.tuples(st.sampled_from(_GROUPINGS), st.sampled_from(_GROUPINGS)),
    after=st.sampled_from(["", " km", "km/h", "%", "円", " vendors"]),
    frame=st.sampled_from(["{}", "The value is {}.", "値は{}です", "값은 {}이다"]),
)
def test_a_number_is_the_same_whatever_groups_its_digits(
    whole: int, decimals: str, groupings: tuple[str, str], after: str, frame: str
) -> None:
    gold, written = (_grouped(whole, by) + decimals for by in groupings)
    assert phrase_in_text(gold + after, frame.format(written + after))
    assert number_value(gold) == float(f"{whole}{decimals}")


_ARABIC_DIGITS = str.maketrans("0123456789", "٠١٢٣٤٥٦٧٨٩")


@settings(max_examples=300, deadline=None)
@given(
    whole=st.integers(0, 10**9),
    decimals=st.sampled_from(["", ".5", ".25"]),
    percent=st.sampled_from(["", "%", " %"]),
    comma=st.sampled_from("٬،"),
    arabic_digits=st.booleans(),
)
def test_a_number_in_arabic_signs_is_the_number_in_ascii_ones(
    whole: int, decimals: str, percent: str, comma: str, arabic_digits: bool
) -> None:
    plain = f"{whole:,}{decimals}{percent}"
    written = plain.replace(",", comma).replace(".", "٫").replace("%", "٪")
    if arabic_digits:
        written = written.translate(_ARABIC_DIGITS)
    text = f"بلغت القيمة {written} في المتوسط."
    assert stated_numbers(text, "ar") == {float(f"{whole}{decimals}")}
    assert phrase_in_text(plain, text, "ar")
    assert normalize_answer(written, "ar") == normalize_answer(plain)


# The currency signs NFKC leaves signs ("₨" and "﷼" are letters to it).
_SIGNS = sorted(
    {
        sign
        for sign in (
            unicodedata.normalize("NFKC", ch) for ch in map(chr, range(0x10000))
        )
        if len(sign) == 1 and unicodedata.category(sign) == "Sc"
    }
)
_SUMS = ["{0}{1}", "{0} {1}", "{1}{0}", "{1} {0}", "{1}\u00a0{0}"]


@settings(max_examples=600, deadline=None)
@given(
    signs=st.lists(st.sampled_from(_SIGNS), min_size=2, max_size=2, unique=True),
    forms=st.tuples(st.sampled_from(_SUMS), st.sampled_from(_SUMS)),
    whole=st.integers(0, 10**9),
    decimals=st.sampled_from(["", ".5"]),
    after=st.sampled_from(["", "/kg", " net"]),
    frame=st.sampled_from(
        [
            "{}",
            "It cost {}.",
            "価格は{}です",
            "价格为{}，不含税",
            "ราคา{}ครับ",
            "가격은 {}이다",
        ]
    ),
)
def test_a_sum_of_money_is_the_same_wherever_its_sign_stands(
    signs: list[str],
    forms: tuple[str, str],
    whole: int,
    decimals: str,
    after: str,
    frame: str,
) -> None:
    number = f"{whole:,}{decimals}"
    gold, written = (form.format(signs[0], number) for form in forms)
    # What follows a sum that ends in its number is a policy of its own ("/").
    text = frame.format(written + (after if written.endswith(signs[0]) else ""))
    assert phrase_in_text(gold, text)
    assert phrase_in_text(number, text)
    assert not phrase_in_text(forms[0].format(signs[1], number), text)


# Letters whose case fold is longer or shorter than they are, dashes, signs
# and marks, digits, unit symbols and letters of scripts of every spacing.
_ANY_TEXT = st.text(
    st.sampled_from(
        "ßẞŉǰΐևᾳİıſKaAbBiImMgGkKhHsS的年は가ก์हि्אב٥5๕"
        "0123456789 \n\t.,:;/-–—−~〜％%°′'’\"“”()[]（）、，。·$€₩£+#*_|&^…"
    ),
    max_size=24,
)


@settings(max_examples=1500, deadline=None)
@given(text=_ANY_TEXT, phrase=_ANY_TEXT, language=st.sampled_from([None, "de", "it"]))
def test_every_two_texts_compare(text: str, phrase: str, language: str | None) -> None:
    # The matcher raises on none, and reads one token folded and as written.
    written = tm._written_form(text, language)
    assert len(tm._folded_form(written).split()) == len(written.split())
    for gold in (phrase, "5", f"5 {phrase}"):
        assert phrase_in_text(gold, text, language) in (True, False)
