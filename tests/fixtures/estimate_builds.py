# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""The real builds the estimate's community-report rate comes from.

Each row: the corpus as ``run-ingestion --estimate`` cut it (model-free:
its text units and their estimated tokens), the model the build wrote its
reports with, and what its ``community_detection`` stage really made
(calls, input and output tokens: the package's own metering in the run
JSON's ``token_usage.stages``, or, for the 2026-12-04 builds, the replies
of the report shape in their LLM cache). No text is recorded.

``LARGE``: the 2026-12 campaign's builds of 250 units and more, which the
rate is fitted on (MuSiQue M and the ko/ja/zh Wikipedia leads on Sonnet
5.5; two held-back MuSiQue L slices of 600 and 250 paragraphs on Haiku 5.5
for every role). ``SMALL``: five 2026-12-15 builds of two English
Wikipedia articles (16 and 6 units; extraction tiers Sonnet 5.5, Haiku 4.5
and Haiku 5.5), held out.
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


SONNET = "sonnet-5-5"
HAIKU = "haiku-5-5"

LARGE: tuple[_Build, ...] = (
    _Build("musique-m", 1895, 240378, SONNET, 2447, 10191564, 4264297),
    _Build("leads-ko-ja-zh", 453, 160995, SONNET, 1176, 4910469, 2093285),
    _Build("musique-l600", 600, 77630, HAIKU, 788, 3265139, 3454897),
    _Build("musique-l250", 250, 28113, HAIKU, 340, 1370308, 1455431),
)

SMALL: tuple[_Build, ...] = (
    _Build("articles-sonnet", 16, 16672, SONNET, 114, 417901, 177767),
    _Build("articles-haiku-4-5", 16, 16672, "haiku-4-5", 127, 324897, 182003),
    _Build("articles-haiku-5-5", 16, 16672, HAIKU, 58, 227672, 232111),
    _Build("article-haiku-5-5", 6, 6596, HAIKU, 19, 74633, 81094),
    _Build("article-haiku-4-5", 6, 6596, "haiku-4-5", 55, 144121, 78340),
)
