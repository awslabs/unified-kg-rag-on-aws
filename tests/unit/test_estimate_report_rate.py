# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""The community-report rate of ``run-ingestion --estimate`` holds the
recorded builds.

The rate was fitted on one 15,743-token build per text-unit token, and its
report calls came 40% to 64% low on every larger build of the campaign
(MuSiQue paragraphs name as many entities in 130 tokens as a Wikipedia
lead in 680). Per output token the extraction is estimated to write (which
counts both a unit's records and its text), the builds of every unit size
agree; this replays the estimate's row over the recorded builds.
"""

from __future__ import annotations

import pytest

from tests.fixtures.estimate_builds import HELD_OUT, LARGE, SMALL, SONNET
from unified_kg_rag.domain.ingestion.estimate import (
    GRAPH_DEPENDENT_RATES,
    STAGE_OUTPUT_RATES,
)
from unified_kg_rag.domain.models import PipelineStageType

pytestmark = pytest.mark.unit

_RATE = GRAPH_DEPENDENT_RATES[PipelineStageType.COMMUNITY_DETECTION]


def _extraction_output(build) -> int:
    return STAGE_OUTPUT_RATES[PipelineStageType.GRAPH_EXTRACTION].tokens(
        build.text_units, build.text_unit_tokens
    )


def _fit(builds, field: str) -> float:
    return sum(getattr(b, field) for b in builds) / sum(
        _extraction_output(b) for b in builds
    )


def test_the_rate_is_the_fit_of_the_large_builds() -> None:
    # Calls and input on all four (a report's input does not depend on the
    # model that writes it); output on the default model's builds, as every
    # output rate of the estimate is the default models'.
    assert _RATE.calls == pytest.approx(_fit(LARGE, "calls"), rel=0.005)
    assert _RATE.input == pytest.approx(_fit(LARGE, "input_tokens"), rel=0.005)
    sonnet = [b for b in LARGE if b.report_model == SONNET]
    assert _RATE.output == pytest.approx(_fit(sonnet, "output_tokens"), rel=0.005)


def _calls_error(build) -> float:
    calls, _, _ = _RATE.stage_calls(_extraction_output(build))
    return calls / build.calls - 1


@pytest.mark.parametrize("build", LARGE, ids=lambda b: b.name)
def test_each_large_build_is_within_its_documented_band(build) -> None:
    # docs/guides/ingest.md: -13% to +6% (fitted), -17% to +12% left out.
    assert -0.14 <= _calls_error(build) <= 0.07


@pytest.mark.parametrize("build", LARGE, ids=lambda b: b.name)
def test_each_large_build_left_out_of_the_fit_is_within_its_band(build) -> None:
    rest = [b for b in LARGE if b is not build]
    predicted = _fit(rest, "calls") * _extraction_output(build)
    assert -0.18 <= predicted / build.calls - 1 <= 0.13


@pytest.mark.parametrize("build", SMALL, ids=lambda b: b.name)
def test_each_small_held_out_build_is_within_its_documented_band(build) -> None:
    # docs/guides/ingest.md: a small graph's community count varies, -44% to
    # +63% on 6 and 16 units.
    assert -0.45 <= _calls_error(build) <= 0.64


@pytest.mark.parametrize("build", HELD_OUT, ids=lambda b: b.name)
def test_each_later_held_out_build_is_within_its_documented_band(build) -> None:
    # docs/guides/ingest.md: -11% to +32% on the KorQuAD contexts and the
    # one-sentence units (Haiku 5.5 for every role).
    assert -0.12 <= _calls_error(build) <= 0.33


def test_per_text_unit_token_the_large_builds_disagree() -> None:
    # Why the basis moved: per text-unit token the builds' rates spread over
    # a factor of 1.66, per extraction output token over 1.22.
    per_token = [b.calls / b.text_unit_tokens for b in LARGE]
    per_output = [b.calls / _extraction_output(b) for b in LARGE]
    assert max(per_token) / min(per_token) > 1.6
    assert max(per_output) / min(per_output) < 1.25
