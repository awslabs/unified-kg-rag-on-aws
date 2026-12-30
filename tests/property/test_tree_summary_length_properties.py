# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Property: the summary tree's length hint agrees with the token counter
that cuts the summary (``TreeSummarizer.length_hint``).

For any index language, budget and counter scale, and whatever script and
word shape the cluster's texts are in, a summary written in the index language
in as many words (or, for Japanese, Chinese and Korean, characters) as the
hint names counts at most ``max_summary_tokens``, and not far below it.
"""

from __future__ import annotations

import re

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from tests.fixtures.fakes.chat_models import ScriptedLLMFactory
from tests.fixtures.language_matrix import MATRIX, LanguageSample
from unified_kg_rag.adapters.aws.token_counter import BedrockTokenCounter
from unified_kg_rag.adapters.ingestion.tree_summarizer import TreeSummarizer
from unified_kg_rag.adapters.providers import Providers
from unified_kg_rag.domain.models import Config

pytestmark = pytest.mark.property

# (letters, word separator) of the texts
_SCRIPTS = [
    ("abcdefghijklmnopqrstuvwxyz", " "),
    ("абвгдежзийклмнопрстуф", " "),
    ("가나다라마바사아자차카타파하창고은행", " "),
    ("あいうえおかきくけこアイウエオ倉庫部品", ""),
    ("东京仓库部品银行地区工业每月保管", ""),
]


@settings(max_examples=100, deadline=None)
@given(
    index=st.sampled_from(MATRIX),
    script=st.sampled_from(_SCRIPTS),
    word_length=st.integers(min_value=1, max_value=12),
    words=st.integers(min_value=20, max_value=400),
    budget=st.integers(min_value=32, max_value=4000),
    multiplier=st.sampled_from([1.0, 1.3, 1.5]),
    data=st.data(),
)
def test_a_summary_of_the_hinted_length_fits_the_budget(
    index: LanguageSample,
    script: tuple[str, str],
    word_length: int,
    words: int,
    budget: int,
    multiplier: float,
    data: st.DataObject,
) -> None:
    letters, separator = script
    word = "".join(
        data.draw(
            st.lists(
                st.sampled_from(letters), min_size=word_length, max_size=word_length
            )
        )
    )
    config = Config()
    config.processing.translation.enabled = False
    config.processing.translation.source_language = index.code
    config.indexing.summary_tree.max_summary_tokens = budget
    summarizer = TreeSummarizer(
        config,
        providers=Providers(
            config,
            None,
            llm_factory=ScriptedLLMFactory(lambda system, human: ""),
            token_counter_factory=lambda model_id, **_: BedrockTokenCounter(
                model_id, None, api_supported=False, estimate_multiplier=multiplier
            ),
        ),
    )

    hint = summarizer.length_hint([separator.join([word] * words) for _ in range(3)])
    match = re.fullmatch(r"(\d+) (words|characters)", hint)
    assert match, hint
    n, unit = int(match.group(1)), match.group(2)
    # The summary: n words, or letters, of the index language's own text.
    written = (
        index.text.split() if unit == "words" else list("".join(index.text.split()))
    )
    repeated = (written * (n // len(written) + 1))[:n]
    summary = (" " if unit == "words" else "").join(repeated)
    tokens = summarizer.count_tokens(summary)
    per_unit = summarizer.count_tokens(index.text) / len(written)

    assert tokens <= budget
    # Tight: the hint asks for 70% of the budget (_HINT_FILL), give or take
    # how one text of a language differs from another, and the rounding.
    assert tokens >= 0.55 * budget - 2 * per_unit - 2
