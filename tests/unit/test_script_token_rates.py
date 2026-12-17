# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""The script table's measured token rates hold the recorded counts.

The scripts no BPE sentence was measured for (the Indic scripts but
Devanagari, Sinhala, Tibetan, Georgian, Armenian, Ethiopic, Lao, Myanmar,
Khmer, Syriac, Thaana) were once counted at the Latin rate, a quarter token
a character: Claude, Titan Text Embeddings v2 and Cohere Embed v4 count
their text at 2.6-8.4 times that, so default-sized chunks went over Titan's
8,192-token input and the provider refused them.
"""

from __future__ import annotations

import math

import pytest

from tests.fixtures.script_token_rates import SYMBOL_WINDOWS, TOKENIZERS, WINDOWS
from unified_kg_rag.adapters.aws.bedrock_models import _EMBEDDING_MODEL_INFO
from unified_kg_rag.adapters.aws.token_counter import BedrockTokenCounter
from unified_kg_rag.adapters.llm.token_estimate import (
    UNITS_PER_TOKEN,
    estimate_token_count,
    token_units,
)
from unified_kg_rag.domain.models import EmbeddingModelId
from unified_kg_rag.shared.utils.scripts import (
    LATIN_CHARS_PER_TOKEN,
    SCRIPTS,
    SYMBOL_CHARS_PER_TOKEN,
    UNMEASURED_CHARS_PER_TOKEN,
    Spacing,
    script_named,
)

pytestmark = pytest.mark.unit

_MEASURED = sorted({window.script for window in WINDOWS})
# The scripts whose rate comes from the language matrix's sentences
# (cl100k/o200k), and the dense ones (one token a character).
_MATRIX = {"latin", "greek", "cyrillic", "hebrew", "arabic", "devanagari", "thai"}


def _units(chars_per_token: float) -> int:
    return round(UNITS_PER_TOKEN / chars_per_token)


def _needed_units(script: str) -> int:
    """The fewest twelfths per character of ``script`` that put every
    recorded window's estimate at or over each tokenizer's count."""
    return max(
        math.ceil(
            (UNITS_PER_TOKEN * getattr(window, tokenizer) - window.other_units)
            / window.script_chars
        )
        for window in WINDOWS
        if window.script == script
        for tokenizer in TOKENIZERS
    )


@pytest.mark.parametrize("script", _MEASURED)
def test_each_measured_rate_is_the_least_that_counts_no_window_under(
    script: str,
) -> None:
    assert _units(script_named(script).chars_per_token) == _needed_units(script)


def test_no_script_is_counted_at_the_latin_rate_but_latin() -> None:
    for script in SCRIPTS:
        if script.name == "latin":
            continue
        assert script.chars_per_token < LATIN_CHARS_PER_TOKEN, script.name
        assert (
            script.name in _MATRIX
            or script.name in _MEASURED
            or script.spacing is Spacing.DENSE
            or script.chars_per_token == UNMEASURED_CHARS_PER_TOKEN
        ), script.name


def test_an_unmeasured_script_costs_what_the_costliest_measured_one_does() -> None:
    costliest = min(script_named(name).chars_per_token for name in _MEASURED)
    assert UNMEASURED_CHARS_PER_TOKEN == costliest
    assert script_named("tai").chars_per_token == UNMEASURED_CHARS_PER_TOKEN
    # Letters and a combining mark of no script of the table (Cherokee,
    # Mongolian, a Javanese vowel sign) cost the same.
    for letter in ("Ꭰ", "ᠠ", "\ua9b4"):
        assert token_units(letter) == _units(UNMEASURED_CHARS_PER_TOKEN)
    # Punctuation, Latin-1 symbols and spaces of no script stay at the base rate.
    for other in ("“", "—", "°", "±", "×", " "):
        assert token_units(other) == UNITS_PER_TOKEN // LATIN_CHARS_PER_TOKEN
    # A symbol above Latin-1 costs the symbol rate: an emoji, its skin-tone
    # modifier, a math operator, an arrow, a shape, a currency sign.
    for symbol in ("🚀", "\U0001f3fd", "∑", "→", "■", "€"):
        assert token_units(symbol) == _units(SYMBOL_CHARS_PER_TOKEN)


# Synthetic sentences ("The moon is the earth's natural satellite.").
_KANNADA = "ಚಂದ್ರನು ಭೂಮಿಯ ನೈಸರ್ಗಿಕ ಉಪಗ್ರಹ. "
_MALAYALAM = "ചന്ദ്രൻ ഭൂമിയുടെ പ്രകൃതിദത്ത ഉപഗ്രഹമാണ്. "


def _chunk(sentence: str, chars: int) -> str:
    return (sentence * (chars // len(sentence) + 1))[:chars]


@pytest.mark.parametrize("sentence", [_KANNADA, _MALAYALAM])
def test_a_long_chunk_is_estimated_over_a_rerank_document_and_cut_for_titan(
    sentence: str,
) -> None:
    chunk = _chunk(sentence, 4800)
    # Over Cohere Rerank 3.5's 4,096-token document (the Latin rate said
    # 1,200), and over Titan's 8,192-token input.
    assert estimate_token_count(chunk) > 8192
    titan = EmbeddingModelId("amazon.titan-embed-text-v2:0")
    limit = _EMBEDDING_MODEL_INFO[titan].max_sequence_tokens
    assert limit == 8192
    # The truncation guard's count for an embedding model (no CountTokens):
    # the estimate, so the chunk is cut before the call.
    counter = BedrockTokenCounter(str(titan), None, api_supported=False)
    cut, count = counter.truncate_to_token_limit(chunk, limit - 512)
    assert chunk.startswith(cut)
    assert len(cut) < len(chunk)
    assert count <= limit - 512


def _window_text(line: str) -> str:
    return (line * (2000 // len(line) + 1))[:2000]


def test_the_symbol_rate_is_the_least_that_counts_no_window_under() -> None:
    needed = max(
        math.ceil(
            (UNITS_PER_TOKEN * getattr(window, tokenizer) - window.other_units)
            / window.symbol_chars
        )
        for window in SYMBOL_WINDOWS
        for tokenizer in TOKENIZERS
    )
    assert _units(SYMBOL_CHARS_PER_TOKEN) == needed


@pytest.mark.parametrize("window", SYMBOL_WINDOWS, ids=lambda w: w.text[:3])
def test_each_symbol_window_is_estimated_at_or_over_every_count(window) -> None:
    text = _window_text(window.text)
    # The recorded split still describes the text: symbols at the symbol
    # rate, the rest at the rates it was recorded at.
    assert window.symbol_chars >= len(text) / 2
    assert token_units(text) == window.other_units + window.symbol_chars * _units(
        SYMBOL_CHARS_PER_TOKEN
    )
    estimate = estimate_token_count(text)
    assert estimate >= max(window.claude, window.titan, window.cohere)
