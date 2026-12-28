# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""``run-ingestion --estimate``: a corpus's model calls, tokens and USD
before a run (``domain.ingestion.estimate``).

The corpus is parsed, deduplicated and chunked as a full build of it would
(the stages' own parser, deduplication and chunkers, no model call: an
intelligent chunking is cut as
its chunker cuts a pre-chunk no boundary answer came for, ``PreChunker``),
and each stage whose calls the text units decide is counted: one call per
unit for the extraction, the claims and each translation language, one per
gleaning round and unit (``max_rounds``: at most, as a round re-sends only
the units the last one added to), one per pre-chunk the intelligent chunker
asks about (the claims and the translation at most too: a unit without an
entity is asked for no claim, one a stored translation serves is not
translated). A call's input is its prompt's templates and the type blocks
the config fills in, plus the text it reads (a gleaning call the unit's
extraction too, at the extraction's estimated output for that unit), by
the token estimate the usage meter counts a call's start at; its output is
the stage's measured rate over its calls and that text
(``STAGE_OUTPUT_RATES``). Translated into another language, the
extraction, gleaning and claims read the unit's translation, whose length
only the translation tells: they are counted at the source text,
``about``; so are the per-unit stages of an intelligent chunking that asks
for a boundary answer, whose units are cut here as its chunker cuts
without the answers. The community reports, whose calls depend on the
graph the extraction finds, are counted at their measured rate per output
token the extraction is estimated to write (``GRAPH_DEPENDENT_RATES``),
``about``. No store or model is reached.
"""

from __future__ import annotations

from collections.abc import Collection
from datetime import datetime
from pathlib import Path

from unified_kg_rag.adapters.ingestion.chunker import PreChunker, SimpleTextChunker
from unified_kg_rag.adapters.ingestion.loader import DirectoryLoader
from unified_kg_rag.adapters.llm.token_estimate import estimate_token_count
from unified_kg_rag.application.ingestion.pipeline_stages import (
    DocumentParsingStage,
    unlisted_folders,
)
from unified_kg_rag.domain.ingestion.cache_keys import index_language
from unified_kg_rag.domain.ingestion.delta_detector import assign_document_identity
from unified_kg_rag.domain.ingestion.estimate import (
    STAGE_OUTPUT_RATES,
    EstimateBound,
    RunEstimate,
    StageCalls,
    graph_dependent_calls,
    graph_dependent_rows,
    price_stages,
    stage_calls_model,
)
from unified_kg_rag.domain.ingestion.methodologies import selected_stages
from unified_kg_rag.domain.ingestion.seed_graph import is_seed_document
from unified_kg_rag.domain.models import (
    Config,
    Document,
    ModelRole,
    PipelineConfig,
    PipelineContext,
    PipelineStageStatus,
    PipelineStageType,
)
from unified_kg_rag.domain.models.config import ChunkingStrategy
from unified_kg_rag.domain.prompts import (
    BasePrompt,
    ClaimExtractionPrompt,
    GraphExtractionPrompt,
    GraphRefinementPrompt,
    TextChunkingPrompt,
    TextTranslationPrompt,
)
from unified_kg_rag.shared import get_logger
from unified_kg_rag.shared.utils.files import list_files

logger = get_logger(__name__)

__all__ = ["estimate_ingestion"]

_S = PipelineStageType


def _prompt_tokens(prompt: type[BasePrompt], config: Config) -> int:
    """The tokens of ``prompt``'s templates and the blocks ``config`` fills
    into them: what each of its calls reads besides its own text."""
    resolved = prompt.resolve(custom_prompts=config.custom_prompts)
    filled = getattr(prompt, "config_variables", None)
    blocks = "".join(filled(config).values()) if filled is not None else ""
    return estimate_token_count(
        resolved.system_prompt_template + resolved.human_prompt_template + blocks
    )


def _parse(config: Config, source: Path) -> list[Document]:
    """The corpus's documents, parsed by the parsing stage (no registry:
    the estimate is a full build's) with their identity assigned, without
    the near-duplicates ``processing.deduplicate`` drops (the loading
    stage's deduplication)."""
    context = PipelineContext(
        pipeline_id="estimate",
        config=PipelineConfig(),
        status=PipelineStageStatus.RUNNING,
        start_time=datetime.now(),
        source_directory=source,
    )
    listing = list_files(source)
    if problem := unlisted_folders(source, listing):
        logger.warning("%s The estimate counts nothing below them.", problem)
    result = DocumentParsingStage(
        config, source, corpus_listing=lambda: listing
    ).execute(context)
    if result.status is PipelineStageStatus.FAILED:
        raise ValueError(result.error_message or "the corpus could not be parsed")
    documents = [d for d in context.documents if not is_seed_document(d)]
    for document in documents:
        assign_document_identity(document, source)
    if config.processing.deduplicate:
        documents = DirectoryLoader(source).deduplicate_documents(
            documents, threshold=config.processing.deduplicate_similarity_threshold
        )
    return documents


def estimate_ingestion(
    config: Config,
    source_directory: str | Path,
    *,
    stages: Collection[PipelineStageType] | None = None,
) -> RunEstimate:
    """The estimate of a full build of ``source_directory`` under
    ``config`` (see the module docstring), of ``stages`` only when given
    (``run-ingestion --enabled-stages``): of them, those ``config``
    selects."""
    source = Path(source_directory).resolve()
    documents = _parse(config, source)
    chunking = config.processing.chunking
    intelligent = chunking.chunker_type is ChunkingStrategy.INTELLIGENT
    chunker = (
        PreChunker(config, show_progress=False)
        if intelligent
        else SimpleTextChunker(config, show_progress=False)
    )
    units = chunker.chunk_documents(documents)
    unit_tokens = [estimate_token_count(unit.text) for unit in units]
    # The pre-chunks the intelligent chunker asks a model to cut: their
    # units are cut here as without the answers (about the run's).
    asked = (
        [
            pre
            for document in documents
            for pre in chunker.pre_chunks_of(document)
            if chunker.needs_boundary_call(pre)
        ]
        if isinstance(chunker, PreChunker)
        else []
    )
    selected = selected_stages(config)
    stages = [s for s in selected if s in stages] if stages is not None else selected
    # The stages of the run that call a model under config.
    calling = {stage for stage in stages if stage_calls_model(config, stage)}
    processing = config.processing
    rows: list[StageCalls] = []
    translation = processing.translation
    translates = stage_calls_model(config, _S.TRANSLATION)
    # What the extraction reads: the unit's translation into the index
    # language when it is another (get_text_for_processing).
    reads_translation = translates and index_language(config) != (
        translation.source_language.value
    )

    def per_unit(
        stage: PipelineStageType,
        role: ModelRole,
        prompt: type[BasePrompt],
        *,
        rounds: int = 1,
        extra_tokens: int = 0,
        bound: EstimateBound = "exact",
        translated: bool = False,
    ) -> None:
        # A call per unit and round, each reading the prompt and its unit
        # (and ``extra_tokens`` over all the units: gleaning's extraction).
        if (translated and reads_translation) or asked:
            bound = "about"
        calls = len(units) * rounds
        text = rounds * sum(unit_tokens)
        rows.append(
            StageCalls(
                stage=stage.value,
                role=role.value,
                calls=calls,
                input_tokens=calls * _prompt_tokens(prompt, config)
                + text
                + rounds * extra_tokens,
                output_tokens=STAGE_OUTPUT_RATES[stage].tokens(calls, text),
                bound=bound,
            )
        )

    if _S.TEXT_CHUNKING in calling:
        overhead = _prompt_tokens(TextChunkingPrompt, config)
        # The pre-chunk is sent with a line number on each line.
        text = sum(estimate_token_count(pre) + pre.count("\n") + 1 for pre in asked)
        rows.append(
            StageCalls(
                stage=_S.TEXT_CHUNKING.value,
                role=ModelRole.CHUNKING.value,
                calls=len(asked),
                input_tokens=len(asked) * overhead + text,
                output_tokens=STAGE_OUTPUT_RATES[_S.TEXT_CHUNKING].tokens(
                    len(asked), text
                ),
                bound="exact",
            )
        )
    if _S.TRANSLATION in calling:
        languages = len(
            [
                code
                for code in translation.translated_languages
                if code != translation.source_language.value
            ]
        )
        per_unit(
            _S.TRANSLATION,
            ModelRole.TRANSLATION,
            TextTranslationPrompt,
            rounds=languages,
            bound="at most",
        )
    if _S.GRAPH_EXTRACTION in calling:
        per_unit(
            _S.GRAPH_EXTRACTION,
            ModelRole.GRAPH_EXTRACTION,
            GraphExtractionPrompt,
            translated=True,
        )
    if _S.GLEANING in calling:
        # A round reads the unit's extraction beside the text: counted at
        # the extraction's output for the unit, which writes each record
        # with its description, where a round lists the records' names
        # (an upper bound of what it reads, as its rounds are).
        per_unit(
            _S.GLEANING,
            ModelRole.GLEANING,
            GraphRefinementPrompt,
            rounds=processing.gleaning.max_rounds,
            extra_tokens=STAGE_OUTPUT_RATES[_S.GRAPH_EXTRACTION].tokens(
                len(units), sum(unit_tokens)
            ),
            bound="at most",
            translated=True,
        )
    if _S.CLAIM_EXTRACTION in calling:
        # A unit whose extraction names no entity is not asked.
        per_unit(
            _S.CLAIM_EXTRACTION,
            ModelRole.CLAIM_EXTRACTION,
            ClaimExtractionPrompt,
            bound="at most",
            translated=True,
        )
    # The community reports, at their measured rate over the extraction's
    # estimated output (the graph they read is not known before it).
    rows.extend(graph_dependent_rows(config, stages, unit_tokens))
    return price_stages(
        rows,
        model_of=lambda role: config.model_id(ModelRole(role)),
        prices=config.models.prices,
        documents=len(documents),
        unit_tokens=unit_tokens,
        not_estimated=graph_dependent_calls(config, stages),
    )
