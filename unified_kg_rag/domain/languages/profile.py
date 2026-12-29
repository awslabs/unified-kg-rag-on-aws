# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""What the package knows of one language: one record per language code."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field

from unified_kg_rag.domain.languages.codes import LanguageCode

__all__ = [
    "CLAUDE_TOKENIZER",
    "CLAUDE_TOKENIZER_FACTOR",
    "CLAUDE_TOKENIZER_MAX_FACTOR",
    "LanguageProfile",
]

# The tokenizer of Claude Opus 4.7 and later (Opus 4.8/5/5.5/5.6, Sonnet
# 5/5.5/5.6, Haiku 5.5), which CountTokens does not count on bedrock-runtime:
# its characters per token by language (``LanguageProfile.chars_per_token``)
# were measured on Bedrock on 2026-11-08 (Sonnet and Haiku 5.5 count alike;
# docs/concepts/defaults-and-evidence.md#token-estimate).
CLAUDE_TOKENIZER = "claude-opus-4.7"
# How many more tokens that tokenizer counts for the same text than older
# Claude tokenizers: "roughly 1x-1.35x as many tokens" (Opus 4.7 migration
# notes), "~30% more tokens" (Sonnet 5 vs 4.6; Haiku 5.5 vs 4.5). The typical
# factor scales the local estimate of a model CountTokens does not count; the
# documented upper bound sizes an output floor, which must not cut an answer.
CLAUDE_TOKENIZER_FACTOR = 1.3
CLAUDE_TOKENIZER_MAX_FACTOR = 1.35


@dataclass(frozen=True)
class LanguageProfile:
    """One language's words and settings, read wherever text in it is
    analyzed, matched or written.

    A word list holds the language's own words only; a consumer reads the
    union over every profile (a model may answer in any of them). Every
    word is as its consumer compares it: casefolded, and for the claim and
    placeholder words without spaces or punctuation.
    """

    code: LanguageCode
    # The English name prompts use ("Write in Korean").
    name: str
    # The script its letters are in, a name of shared.utils.scripts.SCRIPTS;
    # None for a code without a profile, whose script the package does not
    # know (Persian, Ukrainian and Kannada share no default).
    script: str | None
    # The OpenSearch analyzer of its text fields (built in, or a plugin's).
    analyzer: str
    # The fixed reply of a query declined without a model call.
    decline: str
    # Frequent function words, which tell a short query's language apart
    # from another of its script; one several of them write ("como", "de")
    # counts for each, so the index language breaks the tie. One that makes
    # texts in languages without a profile read as this one (Indonesian
    # "di", Czech "se") is left out.
    function_words: frozenset[str] = frozenset()
    # Words a model writes for a claim status, by the status they state
    # (``claim_resolver.CLAIM_STATUSES``).
    claim_statuses: Mapping[str, tuple[str, ...]] = field(default_factory=dict)
    # Words a model writes for "no value" (a claim object or date).
    no_value_words: tuple[str, ...] = ()
    # Words for an open or undecided date ("ongoing", "TBD").
    open_date_words: tuple[str, ...] = ()
    # Its month names and abbreviations, by the English month name.
    month_words: Mapping[str, tuple[str, ...]] = field(default_factory=dict)
    # Words a written-out date carries around its parts ("15 de marzo").
    date_fillers: tuple[str, ...] = ()
    # The characters it writes after a date's year, month and day, in that
    # order ("2024年3月15日", "2024년 3월 15일"); a language that writes dates
    # otherwise has none.
    date_units: tuple[str, str, str] | None = None
    # The weekday words it writes in parentheses after a day ("(金)",
    # "(金曜日)", "(星期五)", "(금요일)").
    weekday_words: tuple[str, ...] = ()
    # Its words for a quarter of a year ("2024年第3四半期", "2024년 3분기"),
    # and the ordinal prefix it may write before the quarter's number ("第").
    quarter_words: tuple[str, ...] = ()
    quarter_prefixes: tuple[str, ...] = ()
    # The calendar eras it counts years in, each with the Gregorian year of
    # its first year (令和: 2019, so 令和6年 is 2024; 民國: 1912), and its word
    # for an era's first year ("元年").
    eras: Mapping[str, int] = field(default_factory=dict)
    first_era_year_words: tuple[str, ...] = ()
    # Legal-form designators written as words after the name, dot-free and
    # casefolded, each with the canonical short form its spellings share
    # ("corporation" -> "corp"); a key of several words is one designator
    # ("gmbh & co kg").
    legal_forms: Mapping[str, str] = field(default_factory=dict)
    # Those written as words before the name ("ооо", "công ty tnhh").
    leading_legal_forms: Mapping[str, str] = field(default_factory=dict)
    # Legal-form designators in Han, Hangul or Kana, leading or trailing.
    dense_legal_forms: tuple[str, ...] = ()
    # Its legal forms that are also unit symbols, read as a unit after a
    # number ("500 kg" is a weight; another form follows a number as it
    # follows a word: "Formula 1 GmbH").
    unit_like_legal_forms: tuple[str, ...] = ()
    # Its articles, which answer normalization drops ("der Rhein" is
    # "Rhein"), and which state no one alone ("una mujer").
    articles: frozenset[str] = frozenset()
    # The words it writes elided before a vowel, apostrophe dropped
    # ("l'accord", "d'Avignon", "dell'accordo"): split from the next word
    # (an article among them is then dropped), and a sign of the language.
    elided_prefixes: frozenset[str] = frozenset()
    # The words it writes onto the front of the next word (Hebrew "ב"
    # "in", Arabic "و" "and", "ال" "the"): a match tolerates a run of up to
    # three of them before a gold's first word ("בירושלים" holds "ירושלים",
    # "وبيروت" "بيروت").
    proclitics: tuple[str, ...] = ()
    # Its number words with their values, which an answer states a count by
    # ("drei"): the words below twenty a tens word composes with
    # ("twenty-one"), and the ones it writes as one word below a hundred
    # ("veinticuatro", "ventotto"); a form of one that is also the
    # indefinite article ("ein", "un") is left out, as English's "a" is.
    number_words: Mapping[str, int] = field(default_factory=dict)
    # Its tens words ("twenty", Korean "열") with the hundreds it writes as
    # one word ("doscientos", "двести"), and its scale words ("hundred",
    # "Millionen", "тысячи"), by value; the words that state no item at all
    # ("none").
    number_tens: Mapping[str, int] = field(default_factory=dict)
    number_scales: Mapping[str, int] = field(default_factory=dict)
    zero_words: tuple[str, ...] = ()
    # The phrases that state there is none of what is asked, read as a 0
    # as its words for none are ("does not have any", "no hay", "il n'y a
    # pas de", "Поставщиков нет"; ``text_matching.stated_numbers``): "…"
    # stands for up to three words between, and a leading "-" for a clitic
    # written onto the word before ("-n't … any": "doesn't have any").
    absence_phrases: tuple[str, ...] = ()
    # The words that join the parts of a written number ("and" in "three
    # hundred and twelve", "y" in "treinta y dos"), and the forms of one left
    # out of ``number_words`` as articles, which count inside a written number
    # only ("vingt et un", "un millón").
    number_conjunctions: tuple[str, ...] = ()
    compound_ones: tuple[str, ...] = ()
    # Numerals that state a count only before one of its ``counters``
    # (Korean "세 곳", Han "三社"), by value, and the multipliers ("十" in
    # "十二", "万" in "一万二千", Korean "만"; after digits too: "1만 2천").
    counter_numerals: Mapping[str, int] = field(default_factory=dict)
    numeral_multipliers: Mapping[str, int] = field(default_factory=dict)
    # Digits that state a number only beside one of its
    # ``numeral_multipliers`` (Sino-Korean "이" in "십이", "삼만"): alone
    # they are other words ("이" is "this").
    multiplier_numerals: Mapping[str, int] = field(default_factory=dict)
    counters: tuple[str, ...] = ()
    # Numerals that write a sum of money in words (Chinese 大写 "壹拾万元",
    # Japanese 大字 "金壱萬円") and are letters of other words elsewhere: the
    # deduplication digest reads them, an answer's number does not.
    sum_numerals: frozenset[str] = frozenset()
    # Yes/no answer words, each with its polarity ("yes" or "no").
    polarity_words: Mapping[str, str] = field(default_factory=dict)
    # Those of them with a second meaning (English "no" a determiner,
    # Korean "네" the numeral four), which answer only when punctuation or
    # the line end follows, each with the punctuation after which it is
    # still the other word (Korean "예" before ":" or ")" is "e.g.").
    ambiguous_polarity_words: Mapping[str, str] = field(default_factory=dict)
    # The quote pairs its text wraps a name in (opening, closing).
    quote_pairs: tuple[tuple[str, str], ...] = ()
    # Characters per token of a text in it (spaces and punctuation
    # included) by the tokenizer that counts them (a
    # ``LanguageModelInfo.tokenizer``, such as ``CLAUDE_TOKENIZER``), where
    # measured: a budget for a model of that tokenizer is sized by it
    # (``adapters.llm.token_estimate.budget_token_count``).
    chars_per_token: Mapping[str, float] = field(default_factory=dict)
