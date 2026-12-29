# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""A language without a profile claims no script.

Its default profile once said Latin, and detection knew only the profiled
languages, so a Persian corpus under ``source_language: fa`` was warned of
as "0% Latin, set it to 'ar'", a Persian question on a Persian index read
as Arabic (and was translated into its own language), and a Ukrainian one
was declined in Russian. The script alone does not tell such a language
from the profiled one of its script; words still do.
"""

from __future__ import annotations

import pytest

from unified_kg_rag.domain.languages import (
    LanguageCode,
    decided_language,
    profile,
    text_language,
)
from unified_kg_rag.domain.languages.corpus import (
    corpus_sample,
    corpus_source_language,
    source_language_mismatch,
)
from unified_kg_rag.domain.retrieval.no_context import (
    NO_CONTEXT_ANSWER,
    NO_CONTEXT_ANSWERS,
    no_context_answer,
)

pytestmark = pytest.mark.unit

# Synthetic text: "The moon is the earth's only natural satellite. It
# orbits the earth in about twenty-seven days."
_CORPORA = {
    "fa": "ماه تنها قمر طبیعی زمین است. این قمر در حدود بیست و هفت روز به دور زمین می‌چرخد.",
    "uk": "Місяць є єдиним природним супутником Землі. Він обертається навколо Землі приблизно за двадцять сім днів.",
    "kn": "ಚಂದ್ರನು ಭೂಮಿಯ ಏಕೈಕ ನೈಸರ್ಗಿಕ ಉಪಗ್ರಹ. ಅದು ಸುಮಾರು ಇಪ್ಪತ್ತೇಳು ದಿನಗಳಲ್ಲಿ ಭೂಮಿಯನ್ನು ಸುತ್ತುತ್ತದೆ.",
    "yue": "月亮係地球唯一嘅天然衛星，大約二十七日圍住地球轉一個圈。",
    # Its few words that a profiled language has read as Portuguese.
    "pl": "Księżyc jest jedynym naturalnym satelitą Ziemi. Do jej obiegu potrzebuje około dwudziestu siedmiu dni, a obraca się przy tym raz.",
}
# "Where is the capital?"
_QUESTIONS = {
    "fa": "پایتخت ایران کجاست؟",
    "uk": "Яка столиця України?",
    "kn": "ಕರ್ನಾಟಕದ ರಾಜಧಾನಿ ಯಾವುದು?",
    "yue": "香港嘅首都喺邊度？",
}
_ENGLISH = (
    "The moon is the only natural satellite of the earth, and it goes around "
    "the earth in about twenty-seven days."
)


def test_a_language_without_a_profile_has_no_script() -> None:
    assert profile("fa").script is None
    assert profile("ar").script == "arabic"


@pytest.mark.parametrize("code", sorted(_CORPORA))
def test_a_corpus_in_its_own_unprofiled_language_is_not_warned_of(code: str) -> None:
    sample = corpus_sample([_CORPORA[code] * 4] * 3)
    assert source_language_mismatch(sample, LanguageCode(code)) is None


def test_an_unprofiled_language_is_not_read_as_a_profiled_one() -> None:
    sample = corpus_sample([_CORPORA["pl"] * 4] * 3)
    assert source_language_mismatch(sample, LanguageCode.EN) is None
    assert corpus_source_language([_CORPORA["pl"]] * 3, "French") is LanguageCode.FR


def test_words_still_show_an_unprofiled_source_language_wrong() -> None:
    sample = corpus_sample([_ENGLISH * 4] * 3)
    reason = source_language_mismatch(sample, LanguageCode("fa"))
    assert reason is not None and "reads as English" in reason
    assert "set it to 'en'" in reason


@pytest.mark.parametrize("code", sorted(_QUESTIONS))
def test_a_question_on_its_own_unprofiled_index_is_not_another_language(
    code: str,
) -> None:
    # Not Arabic, Russian or Chinese: searched as written, not translated
    # into the language it is in.
    assert decided_language(_QUESTIONS[code], code) is None


def test_words_still_decide_a_question_on_an_unprofiled_index() -> None:
    assert decided_language("Where is the capital of Iran?", "fa") is LanguageCode.EN


def test_a_profiled_index_still_reads_a_script_s_one_profile() -> None:
    assert decided_language(_QUESTIONS["uk"], "en") is LanguageCode.RU
    assert decided_language(_QUESTIONS["fa"], "en") is LanguageCode.AR


@pytest.mark.parametrize("code", sorted(_QUESTIONS))
def test_an_unprofiled_index_declines_in_english(code: str) -> None:
    # Not in Arabic or Russian; a Han question on a Cantonese index is no
    # KeyError (the code has no reply of its own).
    assert text_language(_QUESTIONS[code], code) is LanguageCode.EN
    assert no_context_answer(_QUESTIONS[code], code) == NO_CONTEXT_ANSWER


def test_a_profiled_index_still_declines_in_the_question_s_language() -> None:
    assert (
        no_context_answer(_QUESTIONS["uk"], "en") == NO_CONTEXT_ANSWERS[LanguageCode.RU]
    )
