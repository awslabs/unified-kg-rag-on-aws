# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""The chunking rate of ``run-ingestion --estimate`` against the recorded
builds: docs/guides/ingest.md states the range they came within, in both
languages (it said -31% to +40% while KorQuAD builds came 39% and 43% low).
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from tests.fixtures.estimate_builds import CHUNKING
from unified_kg_rag.domain.ingestion.estimate import STAGE_OUTPUT_RATES
from unified_kg_rag.domain.models import PipelineStageType

pytestmark = pytest.mark.unit

_GUIDES = Path(__file__).parents[2] / "docs" / "guides"


@pytest.mark.parametrize("page", ["ingest.md", "ingest.ko.md"])
def test_the_documented_range_is_the_recorded_builds(page: str) -> None:
    text = (_GUIDES / page).read_text(encoding="utf-8")
    (row,) = [
        r for r in text.splitlines() if r.lstrip().startswith("| `text_chunking`")
    ]
    rate = STAGE_OUTPUT_RATES[PipelineStageType.TEXT_CHUNKING]
    errors = [
        round(100 * (rate.tokens(b.calls, b.text_tokens) / b.output_tokens - 1))
        for b in CHUNKING
    ]
    assert re.findall(r"([+-]\d+)%", row) == [f"{min(errors)}", f"+{max(errors)}"]
