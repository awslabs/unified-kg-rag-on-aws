# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""The cost estimate of an ingestion run, before any model call.

``run-ingestion --estimate`` parses and chunks the corpus (no model call)
and prices the model calls that its text units decide: the intelligent
chunker's boundary calls, the translation, the graph extraction, the
gleaning rounds and the claim extraction, each call at its prompt's
templates plus the text it reads, by the local token estimate the usage
meter counts a call's start at. Of the stages whose calls depend on the
graph the extraction finds, the community reports are estimated from the
corpus's text-unit tokens at measured rates (:data:`GRAPH_DEPENDENT_RATES`);
the others (the description summaries, the summary tree) are named, not
estimated.

Output tokens are not known before the calls: each stage's are estimated
at its measured rate (:data:`STAGE_OUTPUT_RATES`): a number of tokens per
call plus a number per token of the text the call reads, measured on the
default models' real builds. The USD figure prices both at
``models.prices`` (``domain.pricing``); a model without a price leaves it
out.
"""

from __future__ import annotations

from collections.abc import Callable, Collection, Mapping, Sequence
from typing import Literal, NamedTuple

from pydantic import BaseModel, Field

from unified_kg_rag.domain.ingestion.methodologies import artifacts_to_build
from unified_kg_rag.domain.models import (
    ChunkingStrategy,
    Config,
    IndexArtifact,
    ModelRole,
    PipelineStageType,
)
from unified_kg_rag.domain.pricing import (
    ModelPrice,
    price_of,
    token_rates,
    tokens_cost_usd,
)

__all__ = [
    "GRAPH_DEPENDENT_RATES",
    "GRAPH_DEPENDENT_STAGES",
    "EstimateBound",
    "OutputRate",
    "RunEstimate",
    "STAGE_OUTPUT_RATES",
    "StageCalls",
    "StageEstimate",
    "STAGE_MODEL_ROLES",
    "TextUnitRate",
    "graph_dependent_calls",
    "graph_dependent_rows",
    "price_stages",
    "run_model_roles",
    "unpriced_run_models",
    "writes_reports",
]

EstimateBound = Literal["exact", "at most", "about"]


class OutputRate(NamedTuple):
    """A stage's output tokens per model call: ``per_call`` plus
    ``per_text_token`` per token of the text the call reads (its unit, or
    the intelligent chunker's pre-chunk), counted by the estimate's token
    estimate, not the model's tokenizer."""

    per_call: float
    per_text_token: float

    def tokens(self, calls: int, text_tokens: int) -> int:
        """The output of ``calls`` calls that read ``text_tokens`` in all."""
        return round(calls * self.per_call + text_tokens * self.per_text_token)


# Each stage's output rate, measured on real builds with the default models
# (2026-12-04 real-data campaign: Sonnet 5.5 at default_effort high for the
# extraction and gleaning, Haiku 5.5 for the chunking; the token_usage.stages
# of each build's run JSON over the estimate of the same corpus and config).
# Fitted on two English builds of different unit sizes (1,895 MuSiQue
# paragraphs, 127 text tokens a unit, and 10 Wikipedia lead sections, 682;
# the chunking on the leads and the KorQuAD/JSQuAD/CMRC build, as the
# paragraphs ask for no boundary answer) and checked on ten held-out builds (MuSiQue, KorQuAD/JSQuAD/CMRC, Korean,
# Japanese, Chinese and English Wikipedia leads): their output came within
# extraction -7% to +21%, gleaning -4% to +24%, chunking -31% to +40%
# (docs/guides/ingest.md, Run budget and cost estimate). The output a call
# writes grows with the text it reads, not with its prompt: an extraction
# writes about 2.5 times more for a lead section than for a paragraph.
# Another model writes another amount (Haiku 5.5 as the extraction model
# wrote 3-4 times Sonnet's on the same text). Claims and translation were
# not measured: a claim extraction is counted at the extraction's rate (the
# same unit read for the same kind of record), and a translation at its
# text, which it restates.
STAGE_OUTPUT_RATES: dict[PipelineStageType, OutputRate] = {
    PipelineStageType.TEXT_CHUNKING: OutputRate(per_call=0.0, per_text_token=0.36),
    PipelineStageType.TRANSLATION: OutputRate(per_call=0.0, per_text_token=1.0),
    PipelineStageType.GRAPH_EXTRACTION: OutputRate(per_call=1600.0, per_text_token=7.1),
    PipelineStageType.GLEANING: OutputRate(per_call=1300.0, per_text_token=2.9),
    PipelineStageType.CLAIM_EXTRACTION: OutputRate(per_call=1600.0, per_text_token=7.1),
}


class TextUnitRate(NamedTuple):
    """A graph-dependent stage's model calls, input and output tokens per
    token of the corpus's text units (the estimate's token estimate): what
    the graph it reads grows with, before the extraction finds it."""

    calls: float
    input: float
    output: float


# The community-detection stage's calls and tokens per text-unit token
# (its community reports and the summaries of their members' descriptions),
# fitted on one real build: the e2e-rv Korean Wikipedia build (2026-12-05,
# Sonnet 5.5 at default_effort high: 70 calls, 321,472 input and 130,060
# output tokens over 15,743 text-unit tokens). Checked on three held-out
# builds of two English Wikipedia articles (2026-12-15, 16,672 text-unit
# tokens; extraction tier Sonnet 5.5, Haiku 4.5, Haiku 5.5): the stage wrote
# 10.7, 10.9 and 13.9 output tokens a text-unit token, and the run estimate
# came within +10%, +4% and -16% of each run's USD, where leaving the
# reports out put it 23%, 27% and 41% low (docs/guides/ingest.md, Run
# budget and cost estimate). Input is priced at the full input rate, as
# every row (42% of the fitted build's report input was prompt-cache reads).
GRAPH_DEPENDENT_RATES: dict[PipelineStageType, TextUnitRate] = {
    PipelineStageType.COMMUNITY_DETECTION: TextUnitRate(
        calls=0.0044, input=20.4, output=8.3
    ),
}


# Whether a config's run summarizes descriptions over the threshold: the
# resolution's merges, the community detection's stored members and the
# indexing's merges into the stored graph each may.
def _summarizes(config: Config) -> bool:
    return config.processing.graph_extraction.description_summarization.enabled


# The stages whose model calls depend on the graph the extraction finds: what
# each calls the model for, and whether a config's run calls it at all.
GRAPH_DEPENDENT_STAGES: dict[str, tuple[str, Callable[[Config], bool]]] = {
    "graph_resolution": (
        "a summary of each entity or relationship whose merged descriptions "
        "exceed the summary threshold",
        _summarizes,
    ),
    "community_detection": (
        "a report of each community",
        lambda c: c.graph.community_detection.enabled
        and c.graph.community_detection.report_generation.enabled,
    ),
    "summary_tree": ("a summary of each cluster of the summary tree", lambda c: True),
}


_SUMMARY = (ModelRole.DESCRIPTION_SUMMARY, _summarizes)


def writes_reports(config: Config) -> bool:
    """Whether a run of ``config`` writes community reports: community
    detection's, and an incremental indexing's of the stored communities a
    removal left outdated (``application.ingestion.report_refresh``)."""
    return IndexArtifact.COMMUNITY_REPORTS in artifacts_to_build(config)


# The model roles each stage calls, each with whether a config's run calls
# it at all: the models a run's budget (processing.max_run_usd) must price.
# Every role a stage's code calls is listed (tested against the stage
# classes); the output fixer's is added to any run that calls a model.
STAGE_MODEL_ROLES: dict[
    PipelineStageType, tuple[tuple[ModelRole, Callable[[Config], bool]], ...]
] = {
    PipelineStageType.TEXT_CHUNKING: (
        (
            ModelRole.CHUNKING,
            lambda c: c.processing.chunking.chunker_type
            is ChunkingStrategy.INTELLIGENT,
        ),
    ),
    PipelineStageType.TRANSLATION: (
        (
            ModelRole.TRANSLATION,
            lambda c: c.processing.translation.enabled
            and not c.processing.translation.is_noop,
        ),
    ),
    PipelineStageType.GRAPH_EXTRACTION: ((ModelRole.GRAPH_EXTRACTION, lambda c: True),),
    PipelineStageType.GLEANING: (
        (ModelRole.GLEANING, lambda c: c.processing.gleaning.enabled),
    ),
    PipelineStageType.GRAPH_RESOLUTION: (_SUMMARY,),
    PipelineStageType.CLAIM_EXTRACTION: (
        (ModelRole.CLAIM_EXTRACTION, lambda c: c.processing.claim_extraction.enabled),
    ),
    PipelineStageType.COMMUNITY_DETECTION: (
        (ModelRole.COMMUNITY_REPORT, GRAPH_DEPENDENT_STAGES["community_detection"][1]),
        _SUMMARY,
    ),
    PipelineStageType.INDEXING: (
        _SUMMARY,
        (ModelRole.COMMUNITY_REPORT, writes_reports),
    ),
    PipelineStageType.SUMMARY_TREE: (
        (ModelRole.SUMMARY_TREE, GRAPH_DEPENDENT_STAGES["summary_tree"][1]),
    ),
}


def stage_calls_model(config: Config, stage: PipelineStageType) -> bool:
    """Whether a run of ``stage`` under ``config`` calls a model
    (:data:`STAGE_MODEL_ROLES`)."""
    return any(calls(config) for _, calls in STAGE_MODEL_ROLES.get(stage, ()))


def run_model_roles(
    config: Config, stages: Collection[PipelineStageType]
) -> list[ModelRole]:
    """The model roles a run of ``stages`` under ``config`` calls
    (:data:`STAGE_MODEL_ROLES`), and the output fixer's when it calls any
    (it repairs their malformed output)."""
    roles = [
        role
        for stage, called in STAGE_MODEL_ROLES.items()
        if stage in stages
        for role, calls in called
        if calls(config)
    ]
    return [*dict.fromkeys(roles), ModelRole.FIXING] if roles else []


def unpriced_run_models(
    config: Config, stages: Collection[PipelineStageType]
) -> dict[str, list[str]]:
    """The models a run of ``stages`` calls that ``models.prices`` gives no
    token rates, each with the roles it serves: a run under
    ``processing.max_run_usd`` would stop at its first call."""
    unpriced: dict[str, list[str]] = {}
    for role in run_model_roles(config, stages):
        model = str(config.model_id(role))
        if token_rates(price_of(config.models.prices, model)) is None:
            unpriced.setdefault(model, []).append(role.value)
    return unpriced


def _graph_dependent(
    config: Config, stages: Collection[PipelineStageType]
) -> dict[str, str]:
    """Of ``stages`` (a run's), those that call a model for what the
    extraction finds under ``config``, and what for."""
    return {
        name: what
        for name, (what, calls) in GRAPH_DEPENDENT_STAGES.items()
        if PipelineStageType(name) in stages and calls(config)
    }


def graph_dependent_calls(
    config: Config, stages: Collection[PipelineStageType]
) -> dict[str, str]:
    """Of ``stages`` (a run's), those that call a model for what the
    extraction finds under ``config`` and that have no measured rate
    (:data:`GRAPH_DEPENDENT_RATES`): named, not estimated."""
    return {
        name: what
        for name, what in _graph_dependent(config, stages).items()
        if PipelineStageType(name) not in GRAPH_DEPENDENT_RATES
    }


# The role each estimated graph-dependent stage's calls are priced on.
_GRAPH_DEPENDENT_ROLES: dict[PipelineStageType, ModelRole] = {
    PipelineStageType.COMMUNITY_DETECTION: ModelRole.COMMUNITY_REPORT,
}


def graph_dependent_rows(
    config: Config,
    stages: Collection[PipelineStageType],
    text_unit_tokens: int,
) -> list[StageCalls]:
    """The calls of ``stages``' graph-dependent stages that have a measured
    rate (:data:`GRAPH_DEPENDENT_RATES`) and that a run under ``config``
    calls, over a corpus of ``text_unit_tokens``: ``about``, since the
    graph they read is not known yet."""
    if text_unit_tokens <= 0:
        return []
    rows: list[StageCalls] = []
    for name in _graph_dependent(config, stages):
        stage = PipelineStageType(name)
        if (rate := GRAPH_DEPENDENT_RATES.get(stage)) is None:
            continue
        rows.append(
            StageCalls(
                stage=stage.value,
                role=_GRAPH_DEPENDENT_ROLES[stage].value,
                calls=max(1, round(rate.calls * text_unit_tokens)),
                input_tokens=round(rate.input * text_unit_tokens),
                output_tokens=round(rate.output * text_unit_tokens),
                bound="about",
            )
        )
    return rows


class StageCalls(BaseModel):
    """The model calls one stage makes for the corpus, counted from it."""

    stage: str = Field(description="The pipeline stage")
    role: str = Field(description="The model role its calls run on")
    calls: int = Field(ge=0, description="Its model calls")
    input_tokens: int = Field(ge=0, description="Their estimated input tokens")
    output_tokens: int = Field(
        ge=0,
        description="Their estimated output tokens (the stage's "
        "STAGE_OUTPUT_RATES over its calls and the text they read, or its "
        "GRAPH_DEPENDENT_RATES over the text-unit tokens)",
    )
    bound: EstimateBound = Field(
        description="exact; at most (a stage that may make fewer: gleaning "
        "rounds past the first, units a stored translation serves); or about "
        "(over the units of an intelligent chunking, cut here as without "
        "boundary answers, over text translated into another index "
        "language, counted at the source text, or a stage whose calls "
        "depend on the extracted graph, at its measured rate)"
    )


class StageEstimate(StageCalls):
    """A stage's calls, priced."""

    model: str = Field(description="The model of its role")
    usd: float | None = Field(description="Estimated USD; None without a price")


class RunEstimate(BaseModel):
    """What an ingestion run of a corpus would cost, before any model call."""

    documents: int = Field(ge=0, description="The parsed documents")
    text_units: int = Field(ge=0, description="The text units chunking cut")
    text_unit_tokens: int = Field(ge=0, description="Their estimated tokens")
    stages: list[StageEstimate] = Field(description="The estimated stages")
    not_estimated: dict[str, str] = Field(
        description="The stages of the run whose calls depend on the extracted "
        "graph and that have no measured rate, and what each calls the model for"
    )
    calls: int = Field(ge=0, description="The estimated stages' calls")
    input_tokens: int = Field(ge=0, description="Their input tokens")
    output_tokens: int = Field(ge=0, description="Their output tokens")
    usd: float | None = Field(description="Their USD; None when a model has no price")
    unpriced_models: list[str] = Field(description="The models without a price")
    output_tokens_per_input_token: float = Field(
        description="The estimate's output tokens per input token, from the "
        "stages' measured output rates (STAGE_OUTPUT_RATES); 0 without a call"
    )


def price_stages(
    stages: Sequence[StageCalls],
    *,
    model_of: Callable[[str], str],
    prices: Mapping[str, ModelPrice],
    documents: int,
    unit_tokens: Sequence[int],
    not_estimated: Mapping[str, str] | None = None,
) -> RunEstimate:
    """The estimate of a run that makes ``stages``' calls: each priced on
    its role's model (``model_of``) at ``prices``."""
    priced: list[StageEstimate] = []
    unpriced: set[str] = set()
    for stage in stages:
        if not stage.calls:
            continue
        model = model_of(stage.role)
        price = price_of(prices, model)
        usd = None
        if price is not None and price.input_per_million_tokens is not None:
            usd = tokens_cost_usd(price, stage.input_tokens, stage.output_tokens)
        else:
            unpriced.add(model)
        priced.append(StageEstimate(**stage.model_dump(), model=model, usd=usd))
    input_tokens = sum(s.input_tokens for s in priced)
    output_tokens = sum(s.output_tokens for s in priced)
    return RunEstimate(
        documents=documents,
        text_units=len(unit_tokens),
        text_unit_tokens=sum(unit_tokens),
        stages=priced,
        not_estimated=dict(not_estimated or {}),
        calls=sum(s.calls for s in priced),
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        usd=(
            None if unpriced else float(sum(s.usd for s in priced if s.usd is not None))
        ),
        unpriced_models=sorted(unpriced),
        output_tokens_per_input_token=(
            output_tokens / input_tokens if input_tokens else 0.0
        ),
    )
