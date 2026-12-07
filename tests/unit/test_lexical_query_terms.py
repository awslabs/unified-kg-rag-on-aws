# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""The lexical query's term count reads a word with combining marks as one.

``_lexical_query_text`` bounds the terms a ``multi_match`` analyzes. A
vowel sign or virama (category M) once ended the term it followed, so a
Devanagari, Bengali or Tamil word counted two to four terms, and the cut at
the term budget fell inside a word and dropped a third of a long question.
"""

from __future__ import annotations

import unicodedata

import pytest

from unified_kg_rag.adapters.retrievers.opensearch_retriever import (
    _lexical_query_text,
)

pytestmark = pytest.mark.unit

# Synthetic sentences ("The moon goes around the earth.").
_SPACED = {
    "hi": "चंद्रमा पृथ्वी के चारों ओर घूमता है।",
    "bn": "চাঁদ পৃথিবীর চারদিকে ঘোরে।",
    "ta": "நிலா பூமியைச் சுற்றி வருகிறது.",
}


def test_a_word_with_marks_is_one_term() -> None:
    assert _lexical_query_text("हिन्दी", 150) == ("हिन्दी", 1)


@pytest.mark.parametrize("language", sorted(_SPACED))
def test_a_spaced_script_counts_its_words(language: str) -> None:
    sentence = _SPACED[language]
    assert _lexical_query_text(sentence, 150)[1] == len(sentence.split())


@pytest.mark.parametrize("language", sorted(_SPACED))
@pytest.mark.parametrize("budget", [1, 2, 5, 13])
def test_a_cut_falls_between_words(language: str, budget: int) -> None:
    text = " ".join([_SPACED[language]] * 10)
    cut, terms = _lexical_query_text(text, budget)
    assert terms == budget
    assert text.startswith(cut)
    following = text[len(cut)]
    assert following.isspace(), repr(following)
    assert len(cut.split()) == budget


def test_a_spaceless_script_s_marks_still_end_a_term() -> None:
    # Thai writes no space between words: the run is many words, and its
    # analyzer's tokens are bounded by counting at each mark.
    thai = "ดวงจันทร์โคจรรอบโลก"
    assert any(unicodedata.category(ch)[0] == "M" for ch in thai)
    assert _lexical_query_text(thai, 150)[1] > 1
