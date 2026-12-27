# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""The real builds the estimate's community-report rate and its models'
output ratios come from.

Each row: the corpus as ``run-ingestion --estimate`` cut it (model-free:
its text units and their estimated tokens), the model the build wrote its
reports with, and what its ``community_detection`` stage really made
(calls, input and output tokens: the package's own metering in the run
JSON's ``token_usage.stages``, or, for the 2026-12-04 builds, the replies
of the report shape in their LLM cache). A build on a model other than its
rates' (``OUTPUT_RATE_MODELS``) also has what its ``graph_extraction`` and
``gleaning`` stages wrote, from the same metering. No text is recorded.

``LARGE``: the 2026-12 campaign's builds of 250 units and more, which the
report rate is fitted on (MuSiQue M and the ko/ja/zh Wikipedia leads on
Sonnet 5.5; two held-back MuSiQue L slices of 600 and 250 paragraphs on
Haiku 5.5 for every role, which Haiku 5.5's output ratios are fitted on).
``SMALL``: five 2026-12-15 builds of two English Wikipedia articles (16 and
6 units; extraction tiers Sonnet 5.5, Haiku 4.5 and Haiku 5.5), held out.
``HELD_OUT``: three 2026-12-19 builds on Haiku 5.5 for every role, held
out: 500 Korean KorQuAD contexts, 150 other ones, and the first sentences
of 561 MuSiQue L paragraphs not in M (about 40 tokens a unit).
"""

from __future__ import annotations

from typing import NamedTuple


class _Build(NamedTuple):
    name: str
    text_units: int
    text_unit_tokens: int
    report_model: str
    calls: int
    input_tokens: int
    output_tokens: int
    # What its graph_extraction and gleaning stages wrote (None: not
    # recorded, the builds on the rates' own models).
    extraction_output: int | None = None
    gleaning_output: int | None = None


SONNET = "sonnet-5-5"
HAIKU = "haiku-5-5"

# Every recorded build ran processing.gleaning.max_rounds at its default:
# the estimate's gleaning row counts that many rounds of every unit.
GLEANING_ROUNDS = 3

LARGE: tuple[_Build, ...] = (
    _Build("musique-m", 1895, 240378, SONNET, 2447, 10191564, 4264297),
    _Build("leads-ko-ja-zh", 453, 160995, SONNET, 1176, 4910469, 2093285),
    _Build("musique-l600", 600, 77630, HAIKU, 788, 3265139, 3454897, 2718524, 5662341),
    _Build("musique-l250", 250, 28113, HAIKU, 340, 1370308, 1455431, 1048513, 2093589),
)

SMALL: tuple[_Build, ...] = (
    _Build("articles-sonnet", 16, 16672, SONNET, 114, 417901, 177767),
    _Build("articles-haiku-4-5", 16, 16672, "haiku-4-5", 127, 324897, 182003),
    _Build("articles-haiku-5-5", 16, 16672, HAIKU, 58, 227672, 232111, 254517, 251792),
    _Build("article-haiku-5-5", 6, 6596, HAIKU, 19, 74633, 81094, 97242, 69796),
    _Build("article-haiku-4-5", 6, 6596, "haiku-4-5", 55, 144121, 78340),
)

HELD_OUT: tuple[_Build, ...] = (
    _Build("korquad-500", 505, 206453, HAIKU, 1265, 5105718, 5578644, 4785571, 8566129),
    _Build("korquad-150", 152, 60831, HAIKU, 414, 1681293, 1809413, 1406408, 2541393),
    _Build(
        "musique-sentences",
        561,
        22793,
        HAIKU,
        437,
        1533730,
        1712105,
        1093222,
        2101695,
    ),
)
