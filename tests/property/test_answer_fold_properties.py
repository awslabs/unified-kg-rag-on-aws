# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Property-based tests for the evaluation's text fold (``normalize_answer``,
``phrase_in_text``): a variant of a text that a name key (``entity_key``)
reads as the same name is the same answer too.

The variants are the metamorphic classes the language review measured: a
zero-width space or a soft hyphen inside a word, Arabic short vowels,
another casing (``ß`` and ``SS``, a final sigma), NFD and full-width
forms. Before the evaluation read ``match_fold``, the first four scored 0
(``Micro\\u00adsoft`` against ``Microsoft``).
"""

from __future__ import annotations

import unicodedata

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from tests.fixtures.language_matrix import MATRIX
from unified_kg_rag.evaluation.text_matching import normalize_answer, phrase_in_text
from unified_kg_rag.shared.utils import entity_key

pytestmark = pytest.mark.property

# Words of every script the matrix covers (not an article: "an" is dropped
# from an answer, so it is in none), plus the casefold forms.
_WORDS = sorted(
    {
        word
        for sample in MATRIX
        for word in sample.text.split()
        if word.isalpha() and len(word) > 3
    }
    | {"Straße", "Microsoft", "οδός", "Σίσυφος", "محمد"}
)
_ARABIC_VOWELS = "\u064e\u064f\u0650\u0651\u0652"


def _inside(word: str, mark: str, at: int) -> str:
    """``word`` with ``mark`` between two of its letters (after ``at``)."""
    if len(word) < 2:
        return word
    cut = 1 + at % (len(word) - 1)
    return word[:cut] + mark + word[cut:]


def _harakat(word: str, at: int) -> str:
    """``word`` with a short vowel after each Arabic letter."""
    vowel = _ARABIC_VOWELS[at % len(_ARABIC_VOWELS)]
    return "".join(ch + vowel if "ء" <= ch <= "ي" else ch for ch in word)


def _full_width(word: str) -> str:
    return "".join(chr(ord(ch) + 0xFEE0) if "!" <= ch <= "~" else ch for ch in word)


_VARIANTS = {
    "zero-width space": lambda word, at: _inside(word, "\u200b", at),
    "soft hyphen": lambda word, at: _inside(word, "\u00ad", at),
    "harakat": _harakat,
    "upper case": lambda word, _: word.upper(),
    "NFD": lambda word, _: unicodedata.normalize("NFD", word),
    "full width": lambda word, _: _full_width(word),
}


@settings(max_examples=300, deadline=None)
@given(
    words=st.lists(st.sampled_from(_WORDS), min_size=1, max_size=4),
    variant=st.sampled_from(sorted(_VARIANTS)),
    at=st.integers(min_value=0, max_value=50),
)
def test_a_variant_the_name_key_folds_is_the_same_answer(
    words: list[str], variant: str, at: int
) -> None:
    plain = " ".join(words)
    varied = " ".join(_VARIANTS[variant](word, at) for word in words)
    # The name key reads them as one ...
    assert entity_key(varied) == entity_key(plain)
    # ... and so does the evaluation.
    assert normalize_answer(varied) == normalize_answer(plain)
    assert phrase_in_text(plain, f"The answer is {varied}.")
    assert phrase_in_text(varied, f"The answer is {plain}.")


@pytest.mark.parametrize(
    ("answer", "gold"),
    [
        ("STRASSE", "Straße"),
        ("مُحَمَّد", "محمد"),
        ("Micro\u00adsoft", "Microsoft"),
        ("Micro\u200bsoft", "Microsoft"),
        ("ΣΊΣΥΦΟΣ", "Σίσυφος"),
    ],
)
def test_the_measured_misses_are_one_answer(answer: str, gold: str) -> None:
    # Regression (imp A6-3): each scored 0.
    assert normalize_answer(answer) == normalize_answer(gold)
