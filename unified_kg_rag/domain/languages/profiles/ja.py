# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Japanese."""

from unified_kg_rag.domain.languages.codes import LanguageCode
from unified_kg_rag.domain.languages.profile import CLAUDE_TOKENIZER, LanguageProfile

PROFILE = LanguageProfile(
    code=LanguageCode.JA,
    name="Japanese",
    script="kana",
    # Built in: overlapping Han and Kana bigrams, no dictionary plugin
    # (kuromoji).
    analyzer="cjk",
    decline=(
        "利用可能なデータには、この質問に答えるための関連情報が見つかりませんでした。"
    ),
    claim_statuses={
        "true": ("真", "真実", "事実", "確認済み", "検証済み"),
        "false": ("偽", "虚偽", "否定", "否認"),
        "suspected": ("疑い", "不確か", "不確実", "未確認"),
        "disputed": ("係争", "争い"),
        "unknown": ("不明", "なし"),
    },
    no_value_words=(
        "不明",
        "不詳",
        "未詳",
        "無",
        "なし",
        "無し",
        "該当なし",
        "不明確",
    ),
    open_date_words=("未定", "現在", "進行中"),
    date_units=("年", "月", "日"),
    measure_units=(
        # Time: a length ("か月") before the point of its size ("月"), which
        # no range from the point ends in, and a century with the year
        # ("8世紀-1349年").
        (
            ("秒", "秒間"),
            ("分", "分間"),
            ("時", "時間"),
            ("日", "日間"),
            ("週", "週間"),
            tuple(
                f"{counter}月{span}"
                for counter in ("か", "カ", "ヶ", "ヵ", "ケ", "箇")
                for span in ("", "間")
            ),
            ("月",),
            ("四半期",),
            ("年", "年間", "世紀"),
        ),
        (("秒",), ("分",), ("度",)),
        (
            ("ミリ", "ミリメートル"),
            ("センチ", "センチメートル"),
            ("メートル",),
            ("キロ", "キロメートル"),
        ),
        (("平方メートル",), ("ヘクタール",), ("平方キロ", "平方キロメートル")),
        (("ミリグラム",), ("グラム",), ("キロ", "キログラム"), ("トン",)),
        (("ミリリットル",), ("リットル",)),
    ),
    # The weekday's character, with or without 曜 or 曜日.
    weekday_words=tuple(
        f"{day}{suffix}" for day in "月火水木金土日" for suffix in ("", "曜", "曜日")
    ),
    quarter_words=("四半期",),
    quarter_prefixes=("第",),
    eras={"明治": 1868, "大正": 1912, "昭和": 1926, "平成": 1989, "令和": 2019},
    first_era_year_words=("元",),
    # Kabushiki kaisha romanized.
    legal_forms={"kk": "kk"},
    # Kabushiki, yugen, godo, goshi and gomei kaisha (with the traditional
    # 會).
    dense_legal_forms=(
        "(株)",
        "株式会社",
        "株式會社",
        "(有)",
        "有限会社",
        "合同会社",
        "合資会社",
        "合名会社",
    ),
    # Han numerals before a counter ("三社", "十二件").
    counter_numerals={
        "〇": 0,
        "零": 0,
        "一": 1,
        "二": 2,
        "三": 3,
        "四": 4,
        "五": 5,
        "六": 6,
        "七": 7,
        "八": 8,
        "九": 9,
        # The forms of a sum in words (大字: "金壱萬円").
        "壱": 1,
        "弐": 2,
        "参": 3,
    },
    numeral_multipliers={
        "十": 10,
        "拾": 10,
        "百": 100,
        "千": 1000,
        "万": 10**4,
        "萬": 10**4,
        "億": 10**8,
        "兆": 10**12,
    },
    counters=(
        "社",
        "つ",
        "件",
        "人",
        "名",
        "個",
        "箇所",
        "か所",
        "カ所",
        "ヶ所",
        "台",
        # A sum of money ("一億円").
        "円",
    ),
    # 大字 is read in a sum only: "参" is also to go or join ("古参社員",
    # "持参人"), "拾" to pick up ("拾う"). 萬 is the older form of 万.
    sum_numerals=frozenset("壱弐参拾"),
    currency_counters=("円",),
    # No numeral_decimal_points: "一・五万円" may be 15,000, but "・" also
    # joins a range ("二・三日", two or three days; "三・四万円"). The Han
    # numerals are read with every Han profile's forms, so Chinese 点 is
    # a decimal point in Japanese text too: "一点五万円" is 15,000, even
    # where 一点 counts one work at 50,000 yen.
    polarity_words={"はい": "yes", "いいえ": "no"},
    quote_pairs=(("「", "」"), ("『", "』")),
    chars_per_token={CLAUDE_TOKENIZER: 1.03},
)
