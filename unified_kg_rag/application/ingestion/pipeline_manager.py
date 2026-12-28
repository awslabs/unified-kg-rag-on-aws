# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
import json
import logging
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from unified_kg_rag.domain.ingestion.cache_keys import (
    loading_key,
    loading_settings_key,
    stage_cache_key,
)
from unified_kg_rag.domain.models import (
    Claim,
    Community,
    CommunityReport,
    Config,
    Document,
    Entity,
    PipelineContext,
    PipelineStageResult,
    PipelineStageStatus,
    PipelineStageType,
    Relationship,
    TextUnit,
    TextUnitExtraction,
)
from unified_kg_rag.domain.models.pipeline import PIPELINE_METADATA_FILE
from unified_kg_rag.shared.exceptions import PipelineResumeError, PipelineStateError
from unified_kg_rag.shared.logging import get_logger, log_error
from unified_kg_rag.shared.utils.files import atomic_write_text

if TYPE_CHECKING:
    from .cache_manager import CacheManager


logger = get_logger(__name__)


# Canonical ingestion stage order (PipelineStageType's declaration order).
# Used to keep stage_results sorted when merging across phased executions so the
# accumulated history reads in pipeline order regardless of which phase wrote it.
_CANONICAL_STAGE_ORDER: tuple[str, ...] = tuple(
    stage.value for stage in PipelineStageType
)


def _canonical_index(stage_name: str) -> int:
    """Position of a stage in the canonical order; unknown stages sort last."""
    if stage_name in _CANONICAL_STAGE_ORDER:
        return _CANONICAL_STAGE_ORDER.index(stage_name)
    return len(_CANONICAL_STAGE_ORDER)


class PipelineStateManager:
    PIPELINE_METADATA_FILE = PIPELINE_METADATA_FILE
    # Every stage output (STAGE_OUTPUTS below) lives in the stage cache, so the
    # metadata file — rewritten after each stage and synced to S3 — must not
    # duplicate it. The rest are derived graph payloads, equally heavy.
    EXCLUDED_DATA_FIELDS = {
        "claims",
        "communities",
        "community_reports",
        "documents",
        "failed_source_files",
        "graph",
        "knowledge_graph",
        "member_summaries",
        "resolved_claims",
        "resolved_entities",
        "resolved_relationships",
        "skipped_source_files",
        "text_units",
        "translated_units",
        "unit_extractions",
    }

    def __init__(self, cache_manager: "CacheManager") -> None:
        self.cache_manager = cache_manager
        # Canonical position of the earliest stage this run re-executes. The
        # persisted results downstream of it describe outputs computed from the
        # old output, so the merge drops them (see mark_rerun).
        self._rerun_from: int | None = None

    def mark_rerun(self, stage_name: str | None) -> None:
        """Record that ``stage_name`` runs again in this run (``None`` resets).

        Persisted results of stages downstream of it no longer describe valid
        outputs, so later saves drop them unless this run produces its own: a
        later phase must run them again rather than skip them as completed.
        """
        if stage_name is None:
            self._rerun_from = None
            return
        position = _canonical_index(stage_name)
        if self._rerun_from is None or position < self._rerun_from:
            self._rerun_from = position

    def forget_stage(self, pipeline_id: str, stage_name: str) -> None:
        """Drop what earlier runs of ``pipeline_id`` recorded of ``stage_name``.

        For a run that has no such stage upstream of its own: kept, the
        result would name outputs of another corpus as this run's. Metadata
        that cannot be read is left for the run to report."""
        try:
            metadata = self.load_pipeline_metadata(pipeline_id)
        except PipelineStateError:
            return  # no earlier run, or a record the run reports
        results = metadata.get("stage_results")
        if not isinstance(results, list):
            return
        kept = [
            result
            for result in results
            if not (isinstance(result, dict) and result.get("stage_name") == stage_name)
        ]
        if len(kept) < len(results):
            atomic_write_text(
                self.cache_manager.get_pipeline_cache_dir(pipeline_id)
                / self.PIPELINE_METADATA_FILE,
                json.dumps({**metadata, "stage_results": kept}, indent=2),
                fsync=True,
            )

    def create_context_from_metadata(self, metadata: dict[str, Any]) -> PipelineContext:
        context_data = {
            k: v for k, v in metadata.items() if k not in self.EXCLUDED_DATA_FIELDS
        }
        context = PipelineContext.model_validate(context_data)
        original_status = context.status
        context.status = PipelineStageStatus.RUNNING
        logger.info(
            "Created context from metadata for pipeline '%s' (status: %s -> %s)",
            context.pipeline_id,
            original_status,
            context.status.value,
        )
        return context

    def pipeline_exists(self, pipeline_id: str) -> bool:
        metadata_path = (
            self.cache_manager.get_pipeline_cache_dir(pipeline_id)
            / self.PIPELINE_METADATA_FILE
        )
        return metadata_path.exists() and metadata_path.stat().st_size > 0

    def load_pipeline_metadata(self, pipeline_id: str) -> dict[str, Any]:
        metadata_path = (
            self.cache_manager.get_pipeline_cache_dir(pipeline_id)
            / self.PIPELINE_METADATA_FILE
        )

        try:
            if not metadata_path.exists():
                raise PipelineStateError(f"Metadata file not found: '{metadata_path}'")

            if metadata_path.stat().st_size == 0:
                raise PipelineStateError(f"Metadata file is empty: '{metadata_path}'")

            with open(metadata_path, encoding="utf-8") as f:
                metadata = json.load(f)

            if not isinstance(metadata, dict):
                raise PipelineStateError(
                    f"Metadata file does not contain a JSON object: '{metadata_path}'"
                )

            required_fields = ["pipeline_id", "start_time", "status"]
            if not all(field in metadata for field in required_fields):
                raise PipelineStateError(
                    f"Metadata missing one of required fields "
                    f"'{required_fields}': '{metadata_path}'"
                )
            return metadata

        except json.JSONDecodeError as e:
            logger.error("Corrupted metadata file, invalid JSON: '%s'", metadata_path)
            raise PipelineStateError(
                f"Corrupted metadata file, invalid JSON: '{metadata_path}'"
            ) from e
        except PipelineStateError:
            raise
        except Exception as e:
            log_error(
                logger,
                logging.ERROR,
                "Failed to load pipeline metadata from '%s': %s",
                metadata_path,
                error=e,
            )
            raise PipelineStateError.caused_by(
                f"Failed to load pipeline metadata from '{metadata_path}'", e
            ) from e

    def save_pipeline_metadata(self, context: PipelineContext) -> None:
        metadata_directory = self.cache_manager.get_pipeline_cache_dir(
            context.pipeline_id
        )
        metadata_path = metadata_directory / self.PIPELINE_METADATA_FILE
        try:
            metadata_directory.mkdir(parents=True, exist_ok=True)
            # Phased executions (each a separate task sharing one pipeline_id via
            # S3) run a stage window and would otherwise overwrite the on-disk
            # metadata with only their own stage_results, dropping the upstream
            # phases' history. Merge the existing results in first so the resume
            # of a later phase can see — and restore the cache of — every
            # completed upstream stage (e.g. graph_resolution's relationships,
            # claim_resolution's claims), not just the immediately prior phase.
            self._merge_persisted_stage_results(context, metadata_path)
            self._update_context_status(context)

            if context.status in {
                PipelineStageStatus.COMPLETED,
                PipelineStageStatus.FAILED,
            }:
                context.end_time = datetime.now()

            json_data = context.model_dump_json(
                exclude=self.EXCLUDED_DATA_FIELDS, exclude_none=True, indent=2
            )

            atomic_write_text(metadata_path, json_data, fsync=True)

            if not self._verify_saved_metadata(metadata_path):
                raise PipelineStateError("Metadata verification failed after save")

            logger.info(
                "Pipeline metadata saved for '%s' (status: %s)",
                context.pipeline_id,
                context.status.value,
            )

        except Exception as e:
            log_error(
                logger,
                logging.ERROR,
                "Failed to save pipeline metadata for '%s': %s",
                context.pipeline_id,
                error=e,
            )
            raise PipelineStateError.caused_by(
                "Critical error saving pipeline metadata", e
            ) from e

    def _merge_persisted_stage_results(
        self, context: PipelineContext, metadata_path: Path
    ) -> None:
        """Union the context's stage_results with any already on disk.

        Keyed by stage_name: the in-memory result (this phase's fresh run) wins
        over a previously persisted one for the same stage; completed stages
        only present on disk (earlier phases) are preserved, up to the first
        persisted stage that did not complete. The merged list is sorted into
        canonical pipeline order so downstream resume logic sees a coherent,
        cumulative history across phases.
        """
        if not metadata_path.exists() or metadata_path.stat().st_size == 0:
            return

        try:
            with open(metadata_path, encoding="utf-8") as f:
                persisted = json.load(f)
        except (json.JSONDecodeError, OSError) as e:
            log_error(
                logger,
                logging.WARNING,
                "Could not read existing metadata to merge stage results "
                "(treating as fresh): %s",
                error=e,
            )
            return
        if not isinstance(persisted, dict) or not isinstance(
            persisted.get("stage_results", []), list
        ):
            # Valid JSON but no run's record (an array, say): every save of
            # the run, a --force-rebuild's included, failed on it.
            logger.warning(
                "Existing metadata '%s' is not a pipeline record (treating as "
                "fresh)",
                metadata_path,
            )
            return

        persisted_results: list[PipelineStageResult] = []
        for raw in persisted.get("stage_results", []):
            try:
                persisted_results.append(PipelineStageResult.model_validate(raw))
            except Exception as e:  # noqa: BLE001 - skip unparseable legacy entries
                log_error(
                    logger,
                    logging.WARNING,
                    "Skipping unparseable persisted stage result: %s",
                    error=e,
                )

        # Only completed results are durable history. A failed or unfinished
        # result on disk comes from an earlier attempt: the stage is run again
        # (by this run or by the phase that owns it), so carrying it forward
        # would mark every later attempt failed. Results downstream of it are
        # dropped too, since they were computed from the failed stage's output.
        merged: dict[str, PipelineStageResult] = {}
        for result in sorted(
            persisted_results, key=lambda r: _canonical_index(r.stage_name)
        ):
            if result.status != PipelineStageStatus.COMPLETED:
                break
            if (
                self._rerun_from is not None
                and _canonical_index(result.stage_name) > self._rerun_from
            ):
                break
            merged[result.stage_name] = result

        # This phase's in-memory results take precedence for the same stage.
        for result in context.stage_results:
            merged[result.stage_name] = result

        context.stage_results = sorted(
            merged.values(), key=lambda r: _canonical_index(r.stage_name)
        )

    @staticmethod
    def _update_context_status(context: PipelineContext) -> None:
        old_status = context.status

        if not context.stage_results:
            context.status = PipelineStageStatus.PENDING
        elif any(r.status == PipelineStageStatus.FAILED for r in context.stage_results):
            context.status = PipelineStageStatus.FAILED
        elif all(
            r.status == PipelineStageStatus.COMPLETED for r in context.stage_results
        ):
            context.status = PipelineStageStatus.COMPLETED
        else:
            context.status = PipelineStageStatus.RUNNING

        if old_status != context.status:
            logger.info(
                "Pipeline status updated: '%s' -> '%s'",
                old_status.value,
                context.status.value,
            )

    @staticmethod
    def _verify_saved_metadata(metadata_path: Path) -> bool:
        try:
            if not metadata_path.exists() or metadata_path.stat().st_size == 0:
                logger.error(
                    "Metadata file is missing or empty after save: '%s'", metadata_path
                )
                return False

            with open(metadata_path, encoding="utf-8") as f:
                json.load(f)
            return True

        except (OSError, ValueError) as e:
            log_error(
                logger, logging.ERROR, "Metadata verification failed: %s", error=e
            )
            return False

    def verify_pipeline_metadata(self, pipeline_id: str) -> bool:
        try:
            self.load_pipeline_metadata(pipeline_id)
            return True
        except PipelineStateError:
            return False

    def update_stage_result(
        self, context: PipelineContext, stage_result: PipelineStageResult
    ) -> None:
        try:
            index = next(
                i
                for i, r in enumerate(context.stage_results)
                if r.stage_name == stage_result.stage_name
            )
            context.stage_results[index] = stage_result
        except StopIteration:
            context.add_stage_result(stage_result)

        self.save_pipeline_metadata(context)


# What a stage that reads the corpus produces: its documents, and the files they
# come without. Kept in the run metadata, those files were the last run's: a
# corpus that went back to an earlier state was restored with its cached parse
# but without the file that fails in it, which then read as removed, and an
# incremental run deleted what it had given.
_CORPUS_OUTPUTS: dict[str, type[Any]] = {
    "documents": Document,
    "failed_source_files": str,
    "skipped_source_files": str,
}

# Single source of truth for what each stage caches: stage -> {context
# attribute: item type, a model class or str}. The pipeline saves exactly these
# attributes after a stage completes and the resume manager loads exactly these
# back. Two hand-written mappings drifted: gleaning's relationships were saved
# but never restored, so a resume after gleaning silently dropped every gleaned
# relationship (the context kept extraction's relationships only).
STAGE_OUTPUTS: dict[PipelineStageType, dict[str, type[Any]]] = {
    PipelineStageType.DOCUMENT_PARSING: _CORPUS_OUTPUTS,
    PipelineStageType.DOCUMENT_LOADING: _CORPUS_OUTPUTS,
    PipelineStageType.TEXT_CHUNKING: {"text_units": TextUnit},
    PipelineStageType.TRANSLATION: {"translated_units": TextUnit},
    PipelineStageType.GRAPH_EXTRACTION: {"unit_extractions": TextUnitExtraction},
    PipelineStageType.GLEANING: {"unit_extractions": TextUnitExtraction},
    PipelineStageType.GRAPH_RESOLUTION: {
        "resolved_entities": Entity,
        "resolved_relationships": Relationship,
    },
    PipelineStageType.CLAIM_EXTRACTION: {"claims": Claim},
    PipelineStageType.CLAIM_RESOLUTION: {"resolved_claims": Claim},
    # graph_analysis builds the graph from graph_resolution's (cached) output
    # and caches nothing of its own; community detection rebuilds the graph.
    PipelineStageType.COMMUNITY_DETECTION: {
        "communities": Community,
        "community_reports": CommunityReport,
    },
}


_NO_DELTA = object()

# Why a resumed pipeline id's integrity check failed, which the question a
# run asks then names: a setting its documents were loaded with changed
# ("settings"), its corpus changed without the doc-status registry
# ("corpus"), or a completed stage's output is not cached under the current
# inputs (a downstream setting changed, or the cache is incomplete).
IntegrityReason = Literal["settings", "corpus", "cache"]

# The question each reason asks (run-ingestion's, whose error names it: the
# console tells the reason from it).
INTEGRITY_QUESTIONS: dict[IntegrityReason, str] = {
    "settings": "Loading settings changed since this pipeline's last run: "
    "continue, recomputing its stages?",
    "corpus": "The corpus changed since this pipeline's last run (the "
    "doc-status registry is off): continue, recomputing its stages?",
    "cache": "A stage's settings changed, or its cache is incomplete, since "
    "this pipeline's last run: continue, recomputing those stages?",
}


class PipelineResumeManager:
    # Derived from STAGE_OUTPUTS (never edit separately).
    STAGE_CACHE_MAPPING: dict[PipelineStageType, dict[str, str]] = {
        stage: {attr: f"{attr}.json" for attr in outputs}
        for stage, outputs in STAGE_OUTPUTS.items()
    }
    CONTEXT_ATTR_TO_MODEL: dict[str, type[Any]] = {
        attr: model
        for outputs in STAGE_OUTPUTS.values()
        for attr, model in outputs.items()
    }

    def __init__(
        self, state_manager: PipelineStateManager, config: Config | None = None
    ) -> None:
        self.state_manager = state_manager
        self.cache_manager = state_manager.cache_manager
        # Cache keys carry a fingerprint of the config that produced the stage
        # output, so resuming needs the same config the save path used. Omitting
        # it falls back to framework defaults, which fingerprints to a different
        # key for any customised run — a cache miss (recompute), never a stale
        # hit.
        self.config = config or Config()
        # Set by the pipeline once the run's corpus is known; folded into the
        # cache keys exactly as the save path folds it.
        self.corpus_fingerprint: str | None = None
        # Stage outputs read while verifying the resume point, handed to
        # restore_pipeline_context so a resume reads (and hash-checks) each
        # cache file once rather than once to verify and again to restore.
        self._verified_outputs: dict[tuple[str, str], Any] = {}
        # The loading key the metadata's delta was computed with (see
        # determine_resume_strategy).
        self._loading_key: Any = _NO_DELTA
        # Whether the stages run again by design: the last run was a reset,
        # or (under the registry) only the corpus differs from the one the
        # saved delta was computed with (see _loading_inputs_change).
        self._rewind_expected = False
        # Why the last validate_pipeline_integrity failed (IntegrityReason),
        # None when it passed.
        self.integrity_reason: IntegrityReason | None = None

    def determine_resume_strategy(
        self, pipeline_id: str, explicit_stage: str | None = None
    ) -> tuple[str, list[str]]:
        logger.info(
            "Determining resume strategy for pipeline '%s'%s",
            pipeline_id,
            f" from stage: {explicit_stage}" if explicit_stage else "",
        )

        self._verified_outputs.clear()
        try:
            metadata = self.state_manager.load_pipeline_metadata(pipeline_id)
            stage_results = metadata.get("stage_results", [])
            # The delta in the metadata is the last attempt's; the loading
            # output restored is the one under the current inputs.
            self._loading_key = (
                metadata.get("incremental_loading_key")
                if metadata.get("incremental_delta") is not None
                else _NO_DELTA
            )
            self._rewind_expected = self._expected_change(metadata) is not None

            if explicit_stage:
                start_stage, completed_stages = self._handle_explicit_stage_resume(
                    stage_results, explicit_stage
                )
            else:
                start_stage, completed_stages = self._handle_auto_resume(stage_results)

            # A recorded "completed" only stands for output the cache still
            # holds. Cache keys carry a fingerprint of the inputs that produced
            # the output, so a changed model or prompt (or a cache written
            # under the pre-fingerprint keys) leaves the status in place while
            # the output becomes unreachable. Scheduling from the status alone
            # would then start downstream of the stale stage on an empty
            # context, so the resume point is derived from what the cache
            # verifiably holds.
            result = self._verify_completed_stages_against_cache(
                pipeline_id, start_stage, completed_stages, explicit_stage
            )

            logger.info(
                "Resume strategy determined - Start from: '%s', Load %s completed stages",
                result[0],
                len(result[1]),
            )
            return result

        except PipelineResumeError:
            self._verified_outputs.clear()
            raise
        except Exception as e:
            self._verified_outputs.clear()
            log_error(
                logger,
                logging.ERROR,
                "Failed to determine resume strategy for pipeline '%s': %s",
                pipeline_id,
                error=e,
            )
            raise PipelineResumeError.caused_by(
                f"Failed to determine resume strategy for pipeline '{pipeline_id}'", e
            ) from e

    @staticmethod
    def _handle_explicit_stage_resume(
        stage_results: list[dict[str, Any]], explicit_stage: str
    ) -> tuple[str, list[str]]:
        stage_names = [result["stage_name"] for result in stage_results]

        if explicit_stage not in stage_names:
            # The resume target hasn't run yet — typical of phased execution where
            # an earlier phase (separate task) recorded only the stages it ran and
            # this phase resumes at the next one. Every recorded *completed* stage
            # is by construction upstream of the resume target, so load them all
            # to restore the upstream outputs (e.g. translated text units).
            completed_stages = [
                result["stage_name"]
                for result in stage_results
                if result["status"] == "completed"
            ]
            logger.warning(
                "Stage '%s' not in pipeline history (phased resume); restoring %d "
                "completed upstream stage(s) and starting from it.",
                explicit_stage,
                len(completed_stages),
            )
            return explicit_stage, completed_stages

        explicit_index = stage_names.index(explicit_stage)
        completed_stages = [
            result["stage_name"]
            for result in stage_results[:explicit_index]
            if result["status"] == "completed"
        ]
        return explicit_stage, completed_stages

    @staticmethod
    def _handle_auto_resume(
        stage_results: list[dict[str, Any]],
    ) -> tuple[str, list[str]]:
        completed_stages = []
        resume_stage = None

        for result in stage_results:
            if result["status"] == "completed":
                completed_stages.append(result["stage_name"])
            else:
                resume_stage = result["stage_name"]
                break

        if resume_stage is None:
            # Every recorded stage completed: resume at the stage after the
            # last one, so a phased run picks up its own window instead of
            # re-running the previous phase's last stage. At indexing at the
            # latest, whether or not summary_tree follows it: a finished run
            # indexes its documents again, since the stores may hold another
            # run's version of them by now (a resume past indexing would
            # build the tree over it and report this run completed). A later
            # phase that runs only summary_tree starts there, its first
            # enabled stage.
            if not stage_results:
                resume_stage = "document_loading"
            else:
                resume_stage = _CANONICAL_STAGE_ORDER[
                    min(
                        _canonical_index(stage_results[-1]["stage_name"]) + 1,
                        _canonical_index(PipelineStageType.INDEXING.value),
                    )
                ]

        return resume_stage, completed_stages

    def _verify_completed_stages_against_cache(
        self,
        pipeline_id: str,
        start_stage: str,
        completed_stages: list[str],
        explicit_stage: str | None,
    ) -> tuple[str, list[str]]:
        """Keep only the completed prefix whose output the cache still holds.

        Walks the completed stages in canonical order and stops at the first
        one with no cached output under the current inputs. An auto resume
        moves its start back to that stage, so it and every stage downstream
        of it are recomputed. An explicit resume names its start and, in a
        phased run, may not have the upstream stages in its window, so it
        fails here instead of running downstream stages on an empty context.
        """
        for stage_name in sorted(completed_stages, key=_canonical_index):
            missing = self._missing_cache_keys(pipeline_id, stage_name, load=True)
            if not missing:
                continue

            self._log_unbacked_stage(pipeline_id, stage_name, missing)

            if explicit_stage:
                missing_keys = ", ".join(f"'{key}'" for _, key in missing)
                message = (
                    f"Cannot resume from '{explicit_stage}': upstream stage "
                    f"'{stage_name}' is recorded completed, but the cache does not "
                    f"hold its output under the current inputs (missing "
                    f"{missing_keys}). Resume from '{stage_name}' to recompute it, "
                    f"or force a rebuild."
                )
                logger.error("%s", message)
                raise PipelineResumeError(message)

            verified = [
                name
                for name in completed_stages
                if _canonical_index(name) < _canonical_index(stage_name)
            ]
            logger.log(
                self._rewind_level,
                "Rewinding resume point from '%s' to '%s': it and every stage "
                "downstream of it will be recomputed",
                start_stage,
                stage_name,
            )
            return stage_name, verified

        return start_stage, completed_stages

    @property
    def _rewind_level(self) -> int:
        """The level a rewind is logged at: a warning, except in a reset run
        (``indexing.reset``), which rebuilds the namespace from every
        document, in the run after one, and in a run over a changed corpus
        under the registry, whose cache keys carry the corpus, so
        recomputing the stages its cache no longer backs is what it asked
        for (see ``_expected_change``)."""
        reset = self.config.indexing.reset
        return logging.INFO if reset or self._rewind_expected else logging.WARNING

    def _missing_cache_keys(
        self, pipeline_id: str, stage_name: str, *, load: bool = False
    ) -> list[tuple[str, str]]:
        """List ``(context_attr, cache_key)`` for each output of ``stage_name``
        the cache does not hold under the current inputs.

        A stage with no cache mapping (document_parsing, indexing) produces
        nothing the resume reads back, so there is nothing to verify. With
        ``load`` each output is loaded rather than only checked, and kept for
        ``restore_pipeline_context``: the restore needs the data anyway, and
        loading verifies the same hashes, so a corrupt entry is still a miss.
        """
        try:
            stage_type = PipelineStageType(stage_name)
        except ValueError:
            return []

        # Loaded documents filtered by another attempt's delta (another reset,
        # retry or corpus setting): recomputed with the delta.
        refiltered = (
            stage_type is PipelineStageType.DOCUMENT_LOADING
            and self._loading_key is not _NO_DELTA
            and self._loading_key != loading_key(self.config, self.corpus_fingerprint)
        )
        missing = []
        for context_attr in self.STAGE_CACHE_MAPPING.get(stage_type, {}):
            cache_key = stage_cache_key(
                self.config, stage_type, context_attr, self.corpus_fingerprint
            )
            if refiltered:
                missing.append((context_attr, cache_key))
                continue
            if load:
                data = self._load_output(pipeline_id, context_attr, cache_key)
                if data is None:
                    missing.append((context_attr, cache_key))
                else:
                    self._verified_outputs[(pipeline_id, cache_key)] = data
            elif not self.cache_manager.cache_exists(cache_key, pipeline_id):
                missing.append((context_attr, cache_key))
        return missing

    def _load_output(self, pipeline_id: str, context_attr: str, cache_key: str) -> Any:
        item_type = self.CONTEXT_ATTR_TO_MODEL.get(context_attr)
        return self.cache_manager.load_stage_result(
            cache_key=cache_key,
            pipeline_id=pipeline_id,
            data_type=None if item_type is str else item_type,
        )

    def _log_unbacked_stage(
        self, pipeline_id: str, stage_name: str, missing: list[tuple[str, str]]
    ) -> None:
        for context_attr, cache_key in missing:
            # Before keys carried an input fingerprint, the key was the bare
            # attribute name. Such an entry records nothing about the inputs
            # that produced it, so it cannot be checked against the current
            # configuration: it is a miss, and the stage is recomputed once.
            if self.cache_manager.cache_exists(context_attr, pipeline_id):
                logger.warning(
                    "Stage '%s' is recorded completed and its output is cached "
                    "under the pre-fingerprint key '%s', which carries no record "
                    "of the inputs that produced it; treating it as a miss "
                    "(expected key '%s')",
                    stage_name,
                    context_attr,
                    cache_key,
                )
            else:
                logger.log(
                    self._rewind_level,
                    "Stage '%s' is recorded completed, but the cache holds no '%s' "
                    "for it under the current inputs (key '%s'): the inputs "
                    "changed since it ran, or the cache is incomplete",
                    stage_name,
                    context_attr,
                    cache_key,
                )

    def restore_pipeline_context(
        self, pipeline_id: str, completed_stages: list[str]
    ) -> PipelineContext:
        logger.info(
            "Restoring pipeline context for '%s' with %s completed stages",
            pipeline_id,
            len(completed_stages),
        )

        try:
            metadata = self.state_manager.load_pipeline_metadata(pipeline_id)
            context = self.state_manager.create_context_from_metadata(metadata)
            loaded_count = 0

            for stage_name in completed_stages:
                try:
                    if self._load_stage_cache_data(pipeline_id, stage_name, context):
                        loaded_count += 1
                except Exception as e:  # noqa: BLE001 - isolate one stage's cache
                    log_error(
                        logger,
                        logging.ERROR,
                        "Error loading cache for stage '%s': %s",
                        stage_name,
                        error=e,
                    )

            logger.info(
                "Context restoration completed for '%s': %s/%s stages loaded",
                pipeline_id,
                loaded_count,
                len(completed_stages),
            )
            return context

        except Exception as e:
            log_error(
                logger,
                logging.ERROR,
                "Failed to restore pipeline context for '%s': %s",
                pipeline_id,
                error=e,
            )
            raise PipelineResumeError.caused_by(
                f"Failed to restore pipeline context for '{pipeline_id}'", e
            ) from e
        finally:
            self._verified_outputs.clear()

    def _load_stage_cache_data(
        self, pipeline_id: str, stage_name: str, context: PipelineContext
    ) -> bool:
        try:
            stage_type = PipelineStageType(stage_name)
            cache_mapping = self.STAGE_CACHE_MAPPING.get(stage_type, {})
        except ValueError:
            return True

        if not cache_mapping:
            return True

        loaded_files_count = 0

        for context_attr, _ in cache_mapping.items():
            try:
                cache_key = stage_cache_key(
                    self.config, stage_type, context_attr, self.corpus_fingerprint
                )
                data: Any = self._verified_outputs.pop((pipeline_id, cache_key), None)
                if data is None:
                    data = self._load_output(pipeline_id, context_attr, cache_key)

                if data is not None:
                    setattr(context, context_attr, data)
                    loaded_files_count += 1
                else:
                    logger.warning(
                        "Cache data not found for stage '%s': '%s'",
                        stage_name,
                        context_attr,
                    )
            except Exception as e:  # noqa: BLE001 - isolate one output's cache
                log_error(
                    logger,
                    logging.ERROR,
                    "Failed to load cache data '%s' for stage '%s': %s",
                    context_attr,
                    stage_name,
                    error=e,
                )

        return loaded_files_count > 0

    def _loading_inputs_change(self, metadata: dict[str, Any]) -> str | None:
        """How the document_loading inputs differ from those the last run
        loaded its documents with (``incremental_loading_key``): ``None``
        when they match (or none is recorded), ``"reset"`` when only
        ``indexing.reset`` does (the last run was a reset, this one is not,
        or the reverse), ``"corpus"`` when only the documents do, and
        ``"settings"`` when a loading setting does too (a retry or corpus
        setting, the registry). Metadata saved before the settings key
        reads as ``"settings"`` once its corpus changed."""
        recorded = metadata.get("incremental_loading_key")
        if recorded is None:
            return None
        fingerprint = self.corpus_fingerprint
        if recorded == loading_key(self.config, fingerprint):
            return None
        if recorded == loading_key(
            self.config, fingerprint, reset=not self.config.indexing.reset
        ):
            return "reset"
        settings = metadata.get("incremental_loading_settings_key")
        if settings is not None and settings == loading_settings_key(self.config):
            return "corpus"
        return "settings"

    def _expected_change(self, metadata: dict[str, Any]) -> str | None:
        """The loading change (``_loading_inputs_change``) whose recomputed
        stages a run expects, so no question is asked: the last run was a
        reset (its stages are keyed so, and a reset rebuilt the namespace
        from every document), or, under the registry (a saved delta), the
        corpus changed: the delta, not a cache, decides what is processed.
        ``None`` for any other."""
        change = self._loading_inputs_change(metadata)
        if change == "reset" or (
            change == "corpus" and metadata.get("incremental_delta") is not None
        ):
            return change
        return None

    def validate_pipeline_integrity(self, pipeline_id: str) -> tuple[bool, list[str]]:
        """Check that the run can resume ``pipeline_id`` without a question:
        ``(valid, errors)``. When not valid, ``integrity_reason`` says why
        (:data:`IntegrityReason`)."""
        logger.info("Validating pipeline integrity for '%s'", pipeline_id)
        errors = []
        self.integrity_reason = None

        try:
            metadata = self.state_manager.load_pipeline_metadata(pipeline_id)
        except PipelineStateError as e:
            log_error(
                logger,
                logging.ERROR,
                "Pipeline integrity validation failed: %s",
                error=e,
            )
            self.integrity_reason = "cache"
            return False, [str(e)]

        loading = PipelineStageType.DOCUMENT_LOADING
        expected = self._expected_change(metadata)
        if expected is not None:
            # Every stage's key carries the loading inputs, so none of the
            # cached outputs is this run's: the run loads the documents
            # again, the delta (not a cache) says what is processed, and a
            # cache check would only say so once per stage.
            logger.info(
                "%s pipeline '%s': its stages run again and the delta "
                "decides what is processed",
                (
                    "The last run was a reset of"
                    if expected == "reset"
                    else "The corpus changed since the last run of"
                ),
                pipeline_id,
            )
            return True, []
        change = self._loading_inputs_change(metadata)
        reloaded = (
            change == "settings" and metadata.get("incremental_delta") is not None
        )
        if reloaded:
            # The documents a retry or corpus setting filtered: the resume
            # loads them again and recomputes every stage after it, whose
            # outputs are cached under other keys too.
            error_msg = (
                "The document_loading settings changed since this pipeline "
                "loaded its documents (a retry, corpus or registry setting): "
                "document_loading and the stages after it run again"
            )
            errors.append(error_msg)
            logger.warning("%s", error_msg)

        for result in metadata.get("stage_results", []):
            if result.get("status") != "completed":
                continue

            stage_name = result["stage_name"]
            if reloaded and _canonical_index(stage_name) >= _canonical_index(
                loading.value
            ):
                continue
            for _, cache_key in self._missing_cache_keys(pipeline_id, stage_name):
                error_msg = (
                    f"Missing cache for completed stage '{stage_name}', "
                    f"key: '{cache_key}'"
                )
                errors.append(error_msg)
                logger.warning("%s", error_msg)

        if errors:
            # Without the registry a changed corpus misses every stage's
            # cache; a downstream setting or a deleted cache misses some.
            self.integrity_reason = (
                "settings"
                if change == "settings"
                else "corpus" if change == "corpus" else "cache"
            )
        is_valid = not errors
        logger.info(
            "Pipeline integrity validation %s for '%s'%s",
            "passed" if is_valid else "failed",
            pipeline_id,
            f" with {len(errors)} errors" if not is_valid else "",
        )
        return is_valid, errors
