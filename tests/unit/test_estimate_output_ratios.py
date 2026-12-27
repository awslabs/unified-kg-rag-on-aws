# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""The per-model output ratios of ``run-ingestion --estimate`` hold the
recorded builds.

Every output rate of the estimate was measured on the default models'
builds. Haiku 5.5 for every role wrote 1.7 to 2.8 times the output those
rates give on the larger builds, which were estimated 32% to 45% low in
USD. Its ratio per stage is the fit of the two MuSiQue L builds;
this refits it from the recorded builds and replays it on the held-out
ones (docs/guides/ingest.md, Run budget and cost estimate).
"""

from __future__ import annotations

import pytest

from tests.fixtures.estimate_builds import (
    GLEANING_ROUNDS,
    HAIKU,
    HELD_OUT,
    LARGE,
    SMALL,
)
from unified_kg_rag.domain.ingestion.estimate import (
    GRAPH_DEPENDENT_RATES,
    OUTPUT_RATE_MODELS,
    OUTPUT_RATIOS,
    STAGE_OUTPUT_RATES,
    output_ratio,
)
from unified_kg_rag.domain.models import PipelineStageType

pytestmark = pytest.mark.unit

_HAIKU_5_5 = "anthropic.claude-haiku-5-5"
_EXTRACTION = PipelineStageType.GRAPH_EXTRACTION
_GLEANING = PipelineStageType.GLEANING
_REPORTS = PipelineStageType.COMMUNITY_DETECTION


def _extraction_output(build) -> int:
    return STAGE_OUTPUT_RATES[_EXTRACTION].tokens(
        build.text_units, build.text_unit_tokens
    )


def _estimated(build, stage: PipelineStageType) -> float:
    """What the estimate's rates give for ``stage`` of ``build``, before
    any ratio (gleaning: every unit in each of its rounds)."""
    if stage is _EXTRACTION:
        return _extraction_output(build)
    if stage is _GLEANING:
        return STAGE_OUTPUT_RATES[_GLEANING].tokens(
            GLEANING_ROUNDS * build.text_units,
            GLEANING_ROUNDS * build.text_unit_tokens,
        )
    return GRAPH_DEPENDENT_RATES[_REPORTS].output * _extraction_output(build)


def _real(build, stage: PipelineStageType) -> int:
    return {
        _EXTRACTION: build.extraction_output,
        _GLEANING: build.gleaning_output,
        _REPORTS: build.output_tokens,
    }[stage]


def _error(build, stage: PipelineStageType) -> float:
    """The estimate with the model's ratio against what the build wrote."""
    ratio = OUTPUT_RATIOS[_HAIKU_5_5][stage]
    return _estimated(build, stage) * ratio / _real(build, stage) - 1


_FITTED = tuple(b for b in LARGE if b.report_model == HAIKU)
_SMALL_HAIKU = tuple(b for b in SMALL if b.report_model == HAIKU)
_STAGES = (_EXTRACTION, _GLEANING, _REPORTS)


def test_every_haiku_build_records_what_its_stages_wrote() -> None:
    # The fit and the bands read two fitted builds and five held out.
    assert len(_FITTED) == 2 and len(_SMALL_HAIKU) + len(HELD_OUT) == 5
    for build in _FITTED + _SMALL_HAIKU + HELD_OUT:
        assert build.report_model == HAIKU
        assert build.extraction_output and build.gleaning_output


@pytest.mark.parametrize("stage", _STAGES, ids=lambda s: s.value)
def test_haikus_ratio_is_the_fit_of_its_large_builds(stage) -> None:
    fit = sum(_real(b, stage) for b in _FITTED) / sum(
        _estimated(b, stage) for b in _FITTED
    )
    assert OUTPUT_RATIOS[_HAIKU_5_5][stage] == pytest.approx(fit, rel=0.005)


def test_a_ratio_is_of_a_measured_stage_on_another_model() -> None:
    # A ratio rescales a rate measured on another model: none for a stage
    # without a rate's model (claims, translation) or for the rate's own
    # model (Haiku 5.5 is the chunking's).
    assert set(OUTPUT_RATIOS[_HAIKU_5_5]) == set(_STAGES)
    for model, ratios in OUTPUT_RATIOS.items():
        for stage in ratios:
            assert OUTPUT_RATE_MODELS[stage] != model


@pytest.mark.parametrize(
    ("stage", "model", "expected"),
    [
        (_EXTRACTION, "anthropic.claude-sonnet-5-5", 1.0),
        (_EXTRACTION, "global.anthropic.claude-sonnet-5-5", 1.0),
        (_EXTRACTION, "us.anthropic.claude-haiku-5-5", 1.79),
        (_REPORTS, _HAIKU_5_5, 2.42),
        (PipelineStageType.TEXT_CHUNKING, "global.anthropic.claude-haiku-5-5", 1.0),
        (PipelineStageType.TEXT_CHUNKING, "anthropic.claude-sonnet-5-5", None),
        (_GLEANING, "anthropic.claude-haiku-4-5-20251001-v1:0", None),
        (PipelineStageType.CLAIM_EXTRACTION, _HAIKU_5_5, None),
        (PipelineStageType.TRANSLATION, "anthropic.claude-sonnet-5-5", None),
    ],
)
def test_a_rows_ratio_is_its_models(stage, model, expected) -> None:
    # Under any inference-profile prefix; None where nothing was measured.
    assert output_ratio(stage, model) == expected


@pytest.mark.parametrize("build", _FITTED, ids=lambda b: b.name)
@pytest.mark.parametrize("stage", _STAGES, ids=lambda s: s.value)
def test_each_fitted_build_is_within_its_documented_band(stage, build) -> None:
    # docs/guides/ingest.md: -5% to +7% on the two fitted builds.
    assert -0.05 <= _error(build, stage) <= 0.07


# docs/guides/ingest.md, per stage (extraction, gleaning, reports): KorQuAD
# contexts of about 400 text tokens a unit are estimated low (Haiku wrote
# more per unit than on MuSiQue L), short builds of two long Wikipedia
# articles and one-sentence units high (Haiku wrote about what the rates
# give where a call's own output outweighs its text's).
_HELD_OUT_BANDS = {
    "korquad-500": ((-0.16, -0.13), (-0.21, -0.18), (-0.06, -0.04)),
    "korquad-150": ((-0.16, -0.13), (-0.21, -0.18), (-0.14, -0.12)),
    "articles-haiku-5-5": ((0.0, 0.05), (0.49, 1.13), (0.43, 0.63)),
    "article-haiku-5-5": ((0.0, 0.05), (0.49, 1.13), (0.43, 0.63)),
    "musique-sentences": ((0.73, 0.75), (1.07, 1.09), (0.43, 0.45)),
}


@pytest.mark.parametrize("build", _SMALL_HAIKU + HELD_OUT, ids=lambda b: b.name)
def test_each_held_out_build_is_within_its_documented_band(build) -> None:
    for stage, (low, high) in zip(_STAGES, _HELD_OUT_BANDS[build.name], strict=True):
        assert low <= _error(build, stage) <= high, stage.value


def test_at_the_rates_alone_a_large_haiku_build_was_estimated_low() -> None:
    # Why the ratios: on the builds of 100 or more paragraph-sized units,
    # Haiku 5.5 wrote 1.7 to 2.8 times the rates' output of every stage.
    large = _FITTED + tuple(b for b in HELD_OUT if b.name.startswith("korquad"))
    for build in large:
        for stage in _STAGES:
            assert 1.7 <= _real(build, stage) / _estimated(build, stage) <= 2.8
