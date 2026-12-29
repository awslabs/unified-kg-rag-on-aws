# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import argparse
import logging
import os
import signal
import sys
import threading
import time
from datetime import UTC, datetime
from pathlib import Path
from types import ModuleType
from typing import TYPE_CHECKING, Any

from pydantic import ValidationError
from rich.panel import Panel
from rich.prompt import Confirm
from rich.table import Table

from unified_kg_rag import __version__
from unified_kg_rag.application.cli.config_args import (
    add_config_arguments,
    exit_on_config_error,
    load_cli_config,
)
from unified_kg_rag.application.cli.conventions import (
    EXIT_CODES,
    EXIT_FAILURE,
    EXIT_INTERRUPTED,
    EXIT_USAGE,
    ArgumentParser,
    add_output_format_argument,
    exits_on_sigterm,
    failure_fields,
    failure_rate,
    interrupted_fields,
    json_output,
    plain_result,
    print_json,
    print_status,
    result_on_stdout,
    setup_cli_logging,
    shown_text,
    usage_error,
)
from unified_kg_rag.application.cli.display import (
    PRODUCT_NAME,
    console,
    display_ascii_art,
    display_pipeline_results,
    markup_safe,
)
from unified_kg_rag.application.cli.help_text import doc_epilog
from unified_kg_rag.application.cli.lazy import lazy_names
from unified_kg_rag.application.cli.metrics_args import (
    add_metrics_sink_argument,
    build_metrics_sink,
)
from unified_kg_rag.application.cli.preflight import (
    missing_endpoints_error,
    missing_extras_error,
)
from unified_kg_rag.application.cli.provider_args import (
    add_provider_arguments,
)
from unified_kg_rag.application.cli.query_args import (
    add_namespace_argument,
    namespace_name,
)
from unified_kg_rag.application.config import load_cli_dotenv, resolve_relative_paths
from unified_kg_rag.application.ingestion.pipeline_manager import INTEGRITY_QUESTIONS
from unified_kg_rag.domain.ingestion.delta_detector import document_doc_id
from unified_kg_rag.domain.ingestion.estimate import OUTPUT_RATIOS, unpriced_run_models
from unified_kg_rag.domain.ingestion.methodologies import (
    selected_stages,
    writes_graph_store,
)
from unified_kg_rag.domain.models import (
    Config,
    PipelineConfig,
    PipelineContext,
    PipelineStageResult,
    PipelineStageStatus,
    PipelineStageType,
    ReportCoverage,
    RetrieverRole,
    validate_path_segment,
)
from unified_kg_rag.domain.pricing import snapshot_cost_usd
from unified_kg_rag.shared import (
    ConfigurationError,
    ConfirmationDeclinedError,
    MetricsSink,
    ModelUnreachableError,
    PipelineExecutionError,
    PipelineInterrupted,
    StoreConnectionError,
    get_logger,
)
from unified_kg_rag.shared.exceptions import (
    ErrorClass,
    NamespaceLeaseError,
    RunBudgetExhausted,
    with_own_text,
)
from unified_kg_rag.shared.logging import log_error
from unified_kg_rag.shared.utils.validation import format_validation_errors

if TYPE_CHECKING:
    from unified_kg_rag.application.ingestion.pipeline import (
        DataIngestionPipeline,
        run_token_usage,
        unneeded_stage_error,
    )

logger = get_logger(__name__)


def _pipeline_module() -> ModuleType:
    from unified_kg_rag.application.ingestion import pipeline

    return pipeline


# Imported on first use: --help and a refused command line load no pipeline.
__getattr__, _load_pipeline = lazy_names(
    globals(),
    dict.fromkeys(
        ("DataIngestionPipeline", "run_token_usage", "unneeded_stage_error"),
        _pipeline_module,
    ),
)


def _pipeline_id_arg(value: str) -> str | None:
    if not value:  # an empty UKR_PIPELINE_ID means "unset"
        return None
    try:
        return validate_path_segment(value, "pipeline_id")
    except ValueError as e:
        raise argparse.ArgumentTypeError(str(e)) from e


def _source_scope_arg(value: str) -> str:
    """A source scope to retire, stripped; a blank one is a usage error."""
    if not value.strip():
        raise argparse.ArgumentTypeError("a source scope must not be blank")
    return value.strip()


# The env var answering yes to a reset's question (--confirm-reset), for a
# task whose command is fixed (Step Functions) or overridden by env only.
CONFIRM_RESET_ENV = "UKR_CONFIRM_RESET"
# And to a mass deletion's (--confirm-deletions, indexing.max_deletion_share).
CONFIRM_DELETIONS_ENV = "UKR_CONFIRM_DELETIONS"
_TRUE = frozenset({"1", "true", "yes"})
_FALSE = frozenset({"", "0", "false", "no"})


def _stage_name_arg(value: str) -> str:
    """A pipeline stage name, case-insensitive; unknown names are a usage error."""
    _load_pipeline()
    try:
        normalized = DataIngestionPipeline.normalize_stage_name(value)
    except ConfigurationError as e:
        raise argparse.ArgumentTypeError(str(e)) from e
    assert normalized is not None
    return normalized


def _methodology_list(value: str) -> list[str]:
    """A comma-separated methodology list; the configuration validates the
    names (an unknown one is a usage error naming the valid ones)."""
    names = [name.strip() for name in value.split(",")]
    if not all(names):
        raise argparse.ArgumentTypeError(f"empty methodology name in '{value}'")
    return names


def apply_namespace_arguments(config: Config, args: argparse.Namespace) -> Config:
    """``config`` with ``--namespace``, ``--methodologies`` and ``--reset``
    applied (validated as the config file's keys are); ``config`` itself
    when none is given.

    Raises:
        ConfigurationError: A value the configuration refuses (an unknown
            methodology, a selection a switch leaves nothing of).
    """
    changes: dict[str, Any] = {}
    if chosen := getattr(args, "namespace", None):
        changes["processing.document_parsing.namespace"] = chosen
    if methodologies := getattr(args, "methodologies", None):
        changes["indexing.methodologies"] = methodologies
    if getattr(args, "reset", False):
        changes["indexing.reset"] = True
    if not changes:
        return config
    try:
        updated = config.updated(changes)
    except ValidationError as e:
        raise ConfigurationError(format_validation_errors("", e)) from e
    if config_path := getattr(args, "config_path", None):
        resolve_relative_paths(updated, config_path)
    return updated


def _indexing_metric(context: PipelineContext, name: str) -> Any:
    """The run's indexing stage's metric ``name``, ``None`` when the stage
    did not run (or recorded none)."""
    for result in reversed(context.stage_results):
        if result.stage_name == PipelineStageType.INDEXING.value:
            return (result.metrics or {}).get(name)
    return None


def _build_record(context: PipelineContext) -> str | None:
    """What became of the suffix's build record in the run's indexing stage
    (its ``build_record`` metric), ``None`` when the stage did not run."""
    state = _indexing_metric(context, "build_record")
    return state if isinstance(state, str) else None


def _int_metric(context: PipelineContext, key: str) -> int:
    """The indexing stage's integer metric ``key``; 0 when the stage did
    not run or does not report it."""
    value = _indexing_metric(context, key)
    return value if isinstance(value, int) and not isinstance(value, bool) else 0


def _rebuild_due(context: PipelineContext) -> dict[str, list[dict[str, Any]]]:
    """Why the records the run wrote leave their suffixes due for a rebuild
    (the indexing stage's ``rebuild_due``: ``RebuildReason`` dumps by
    suffix, as ``run-describe``'s ``rebuild``); empty when none is, or when
    the stage wrote no record."""
    due = _indexing_metric(context, "rebuild_due")
    return due if isinstance(due, dict) else {}


def _report_coverage(context: PipelineContext) -> dict[str, ReportCoverage]:
    """What of its text the community reports of each suffix cover, by the
    records the run wrote (the indexing stage's ``report_coverage``); empty
    when it wrote none, or no reports."""
    coverage = _indexing_metric(context, "report_coverage")
    return {
        suffix: ReportCoverage.model_validate(covered)
        for suffix, covered in (coverage if isinstance(coverage, dict) else {}).items()
    }


class CommandLineInterface:
    def __init__(self) -> None:
        self.parser = self._setup_arguments()

    @staticmethod
    def _setup_arguments() -> argparse.ArgumentParser:
        parser = ArgumentParser(
            allow_abbrev=False,
            description=f"{PRODUCT_NAME}: parse documents and build the "
            "knowledge graph and indexes the selected methodologies read",
            formatter_class=argparse.RawDescriptionHelpFormatter,
            epilog=doc_epilog(
                "guides/ingest.md#examples",
                "run-ingestion --source-directory ./source --config-path config.yaml",
            ),
        )

        parser.add_argument(
            "--source-directory",
            type=str,
            default=os.getenv("UKR_SOURCE_DIRECTORY"),
            help="Directory of the source documents to process; required unless "
            "--verify-metadata (falls back to the UKR_SOURCE_DIRECTORY env var)",
        )
        parser.add_argument(
            "--output-directory",
            type=str,
            help="Export each parsed document to this directory for inspection, "
            "as <path>.json by its path in the source directory (a/notes.txt -> "
            "a/notes.txt.json) (processing.document_parsing.target_directory; "
            "no export when omitted; must not be the source directory)",
        )
        parser.add_argument(
            "--cache-directory",
            type=str,
            help="Directory of the pipeline cache and intermediate results "
            "(default: cache)",
        )
        parser.add_argument(
            "--force-rebuild",
            action="store_true",
            help="Recompute every stage, ignoring the cached stage outputs, the "
            "stored extraction records and the LLM response cache: every model "
            "call and embedding is paid again (the caches are rewritten with "
            "the new outputs)",
        )
        parser.add_argument(
            "--s3-sync",
            action="store_true",
            help="Synchronize the cache with Amazon S3 (needs --s3-bucket-name "
            "or aws.s3.bucket_name)",
        )
        parser.add_argument(
            "--s3-bucket-name",
            type=str,
            help="Amazon S3 bucket for cache synchronization with --s3-sync "
            "(default: aws.s3.bucket_name)",
        )
        parser.add_argument(
            "--s3-prefix",
            type=str,
            default="pipeline-runs",
            help="S3 object key prefix for organizing cache files (default: pipeline-runs)",
        )
        parser.add_argument(
            "--pipeline-id",
            # argparse applies ``type`` to a string default too, so the env
            # var (set by the Step Functions task) is validated as well.
            type=_pipeline_id_arg,
            default=os.getenv("UKR_PIPELINE_ID"),
            help="Identifier of the pipeline run to resume or inspect (falls "
            "back to the UKR_PIPELINE_ID env var). It names the run's cache "
            "directory and S3 prefix, so it takes letters, digits, '.', '_' and "
            "'-' only: up to 128 characters, starting with a letter or digit, "
            "with no '..'",
        )
        parser.add_argument(
            "--resume-from-stage",
            type=_stage_name_arg,
            help="Pipeline stage to resume from, by name (case-insensitive; "
            "requires --pipeline-id); an unknown name is a usage error",
        )
        parser.add_argument(
            "--verify-metadata",
            action="store_true",
            help="Verify the integrity of the run's pipeline metadata (needs "
            "--pipeline-id); exits non-zero when it is corrupt or the run is "
            "not found",
        )
        parser.add_argument(
            "--yes",
            "-y",
            action="store_true",
            help="Answer yes to confirmation prompts (continuing after a failed "
            "integrity check, or a reset that asks first, as --confirm-reset "
            "does, or a mass deletion, as --confirm-deletions does). Without "
            "it, a prompt that cannot be asked because stdin is not a "
            "terminal fails the run",
        )
        parser.add_argument(
            "--confirm-reset",
            action="store_true",
            help="Answer yes to the question of an indexing.reset run that "
            "drops the documents another source scope indexed into the "
            "namespace (another corpus folder's, or its seed graph's), and of "
            "a run with incremental indexing off that rebuilds a non-empty "
            "index from the seed graphs alone; nothing else (falls back to "
            f"the {CONFIRM_RESET_ENV} env var: 1, true or yes). "
            "Without it (or --yes), the question is asked on the terminal, and "
            "the run stops (exit 1) when stdin is not one",
        )
        parser.add_argument(
            "--confirm-deletions",
            action="store_true",
            help="Answer yes to the question of an incremental run that would "
            "delete more than indexing.max_deletion_share of its source "
            "scope's documents (their files are gone from the corpus); "
            "nothing else (falls back to the "
            f"{CONFIRM_DELETIONS_ENV} env var: 1, true or yes). Without it "
            "(or --yes), the question is asked on the terminal, and the run "
            "stops (exit 1) before it writes when stdin is not one",
        )
        parser.add_argument(
            "--confirm-integrity",
            action="store_true",
            help="Answer yes to the question of a run that resumes a "
            "--pipeline-id whose settings changed since its stages ran (or "
            "whose cache is incomplete): continue, recomputing those stages; "
            "nothing else. The question names which: a loading setting, a "
            "stage's settings or cache, or a corpus that changed with the "
            "doc-status registry off (with it on, a changed corpus asks "
            "nothing: the delta decides what is processed). Without it (or "
            "--yes), the question is asked on the terminal, and the run stops "
            "(exit 1) when stdin is not one. A --force-rebuild or --reset run "
            "asks no such question, nor does the run after a reset: they "
            "recompute what changed by design",
        )
        parser.add_argument(
            "--continue-on-error",
            action="store_true",
            help="Keep going when a stage fails. When an artifact stage "
            "(translation through community detection) crashes, every document "
            "of the run is recorded FAILED, so the next incremental run "
            "processes them again",
        )
        parser.add_argument(
            "--max-failure-rate",
            type=failure_rate,
            default=None,
            metavar="RATE",
            help="Exit 1 when more than this fraction (0.0-1.0) of the "
            "corpus the run covered failed: corpus files that failed to parse "
            "or load, documents recorded FAILED, documents indexed without "
            "the output of a stage that failed one of their text units, and "
            "documents the run quarantined, over "
            "those, the documents processed and the unchanged ones an "
            "incremental run skipped (a run every document of which failed "
            "breaches it at any value). "
            "Default: off; a run whose stages finished exits 0 and counts its "
            "failures in its summary and JSON",
        )
        parser.add_argument(
            "--estimate",
            action="store_true",
            help="Parse and chunk the corpus (no model call, no store) and "
            "print the model calls, input and output tokens and USD a full "
            "build of it would cost per stage (of --enabled-stages, when "
            "given), priced by models.prices; the community reports at their "
            "measured rate per output token the extraction is estimated to "
            "write (about), and the other stages whose calls depend on the "
            "extracted graph (description summaries, the summary tree) named, "
            "not estimated. Output tokens are at the rates measured on the "
            "default models, times a row's model's measured output ratio where "
            f"one was measured ({', '.join(sorted(OUTPUT_RATIOS))}); a note "
            "names the rows on a model without one. Nothing is run",
        )
        parser.add_argument(
            "--enabled-stages",
            type=lambda s: [item.strip() for item in s.split(",")],
            help="Comma-separated list of pipeline stages to enable (e.g., 'DOCUMENT_PARSING,TEXT_CHUNKING'). If not specified, all stages are enabled.",
        )
        add_metrics_sink_argument(
            parser,
            "Where to forward pipeline metrics: 'none' (default) or "
            "'cloudwatch' (CloudWatch EMF to stderr, with the logs, "
            "auto-extracted by "
            "CloudWatch Logs, with an Environment dimension when "
            "UKR_METRICS_ENVIRONMENT is set; pipeline_id is a log property, not "
            "a dimension). A stage's metrics are emitted when it finishes and "
            "only by the run that executed it, so a resumed run does not "
            "repeat restored stages' counts",
        )
        parser.add_argument(
            "--retire-source-scope",
            action="append",
            type=_source_scope_arg,
            default=[],
            metavar="SCOPE",
            help="Incremental runs: treat every doc-status record of this "
            "former source scope (in this run's index namespace) as deleted, "
            "removing its exclusive graph and vector content. Use it once "
            "after moving a corpus, with the old absolute source directory or "
            "former document_parsing.source_scope value (a value that is "
            "not a URI is also tried as a path resolved like "
            "--source-directory; a bare value whose name and path readings "
            "both have records stops the run: use ./ or an absolute path). "
            "Repeatable; added to "
            "indexing.retire_source_scopes. Never this run's own scope.",
        )
        namespace = parser.add_argument_group(
            "index namespace",
            "Override what the run writes; each flag applies to this run only.",
        )
        add_namespace_argument(
            namespace,
            "Namespace the run writes: processing.document_parsing.namespace "
            "(default: the config's, else 'default'). Query it with "
            "run-rag/run-eval --namespace. --suffix is its deprecated alias",
        )
        namespace.add_argument(
            "--methodologies",
            type=_methodology_list,
            metavar="LIST",
            help="Comma-separated methodologies to build (graphrag, lightrag, "
            "hipporag, raptor): indexing.methodologies",
        )
        namespace.add_argument(
            "--reset",
            action="store_true",
            help="Rebuild the namespace from the whole corpus instead of "
            "applying a delta (indexing.reset: true for this run only, so a "
            "config file need not be edited back). A resumed --pipeline-id "
            "continues past the integrity check (the reset recomputes every "
            "stage its cache no longer backs), and so does its next run "
            "without --reset",
        )
        add_config_arguments(parser)
        add_output_format_argument(parser)
        add_provider_arguments(parser)
        return parser

    def parse_args(self) -> argparse.Namespace:
        args = self.parser.parse_args()
        for flag, env in (
            ("confirm_reset", CONFIRM_RESET_ENV),
            ("confirm_deletions", CONFIRM_DELETIONS_ENV),
        ):
            if getattr(args, flag):
                continue
            value = os.getenv(env, "").strip().lower()
            if value not in _TRUE | _FALSE:
                self.parser.error(
                    f"{env} must be 1, true or yes (or 0, false, "
                    f"no or empty), not {os.environ[env]!r}"
                )
            setattr(args, flag, value in _TRUE)
        return args


class IngestionPipelineRunner:
    def __init__(self, args: argparse.Namespace):
        _load_pipeline()
        self.args = args
        with exit_on_config_error():
            self.config = apply_namespace_arguments(load_cli_config(args), args)
        retired = getattr(args, "retire_source_scope", None) or []
        if retired:
            indexing = self.config.indexing
            try:
                indexing.retire_source_scopes = [
                    *indexing.retire_source_scopes,
                    *retired,
                ]
            except ValidationError as e:
                usage_error(f"--retire-source-scope: {e}")
        self.json_output = json_output(args)
        # On a stdout that is no terminal (> summary.txt) the banner,
        # settings, progress and errors go to stderr and the result alone to
        # stdout (result_on_stdout).
        if not self.json_output:
            plain_result(args)
        setup_cli_logging(self.config, args)
        self.pipeline: DataIngestionPipeline | None = None
        # Whether the run reported its result (a stop after it came while
        # the run closed its connections: nothing is left to resume).
        self.reported = False
        self._validate_args()

    def _validate_args(self) -> None:
        if not self.args.verify_metadata and not self.args.source_directory:
            usage_error("--source-directory is required for pipeline execution")

        if self.args.source_directory:
            self.args.source_directory = Path(self.args.source_directory)
            if not self.args.source_directory.is_dir():
                usage_error(
                    f"source directory not found: '{self.args.source_directory}'"
                )
            target = (
                self.args.output_directory
                or self.config.processing.document_parsing.target_directory
            )
            if target and (
                Path(target).resolve() == self.args.source_directory.resolve()
            ):
                # Parsed .json written into the corpus is re-ingested as new
                # documents on the next run.
                usage_error(
                    "--output-directory (document_parsing.target_directory) "
                    "must not be the source directory "
                    f"'{self.args.source_directory}': the parsed .json files "
                    "would be ingested as new documents on the next run"
                )

        if self.args.s3_sync and not self._s3_bucket_name():
            usage_error("--s3-sync needs --s3-bucket-name or aws.s3.bucket_name")

        if self.args.resume_from_stage and not self.args.pipeline_id:
            usage_error("--pipeline-id is required for --resume-from-stage")

        if self.args.verify_metadata and not self.args.pipeline_id:
            usage_error("--pipeline-id is required for --verify-metadata")

        self.args.cache_directory = (
            Path(self.args.cache_directory)
            if self.args.cache_directory
            else Path("cache")
        )
        if not getattr(self.args, "estimate", False):
            # An estimate writes nothing.
            self.args.cache_directory.mkdir(parents=True, exist_ok=True)

    def _s3_bucket_name(self) -> str | None:
        """The cache bucket: the flag, else the configured one (the CDK task
        injects it as UKR__AWS__S3__BUCKET_NAME)."""
        return self.args.s3_bucket_name or self.config.aws.s3.bucket_name

    def _display_run_info(self) -> None:
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        info_lines = [
            "[bold blue]Ingestion pipeline[/bold blue]",
            f"[dim]Timestamp:[/dim] '{timestamp}'",
            f"[dim]Cache Directory:[/dim] "
            f"'{markup_safe(self.args.cache_directory.absolute())}'",
        ]

        if self.args.source_directory:
            info_lines.insert(
                1,
                f"[dim]Source Directory:[/dim] "
                f"'{markup_safe(self.args.source_directory.absolute())}'",
            )

        parsing = self.config.processing.document_parsing
        namespace = namespace_name(parsing.namespace, self.config)
        info_lines.extend(
            [
                f"[dim]Index Namespace:[/dim] '{markup_safe(namespace)}'",
                "[dim]Methodologies:[/dim] "
                + ", ".join(m.value for m in self.config.effective_methodologies),
                f"[dim]Reset:[/dim] {self.config.indexing.reset}",
                f"[dim]Force Rebuild:[/dim] {self.args.force_rebuild}",
                f"[dim]S3 Sync:[/dim] {self.args.s3_sync}",
                f"[dim]Continue on Error:[/dim] {self.args.continue_on_error}",
            ]
        )

        if self.args.pipeline_id:
            info_lines.append(
                f"[dim]Pipeline ID:[/dim] '{markup_safe(self.args.pipeline_id)}'"
            )
            if self.args.resume_from_stage:
                info_lines.append(
                    f"[dim]Resume From Stage:[/dim] "
                    f"'{markup_safe(self.args.resume_from_stage)}'"
                )
            else:
                info_lines.append(
                    "[dim]Resume Mode:[/dim] 'Auto-detect Failed/Incomplete Stage'"
                )
        else:
            info_lines.append("[dim]Mode:[/dim] 'New Pipeline Run'")

        info_content = "\n".join(info_lines)
        console.print(Panel.fit(info_content, border_style="blue"))

    def _build_metrics_sink(self) -> MetricsSink:
        """The pipeline's sink (``--metrics-sink``)."""
        return build_metrics_sink(self.args.metrics_sink, query=False)

    def _create_pipeline_config(self) -> PipelineConfig:
        all_stages = {stage.name: stage for stage in PipelineStageType}

        if self.args.enabled_stages:
            enabled_stages_set = {
                stage_name.upper() for stage_name in self.args.enabled_stages
            }
            stages = {
                stage_enum: stage_name in enabled_stages_set
                for stage_name, stage_enum in all_stages.items()
            }
            invalid_stages = enabled_stages_set - set(all_stages.keys())
            if invalid_stages:
                usage_error(
                    f"--enabled-stages: invalid stage names "
                    f"{', '.join(sorted(invalid_stages))} (available: "
                    f"{', '.join(all_stages.keys())})"
                )
            # Before any model call: a listed stage no selected methodology
            # needs would pay for what no query reads.
            if error := unneeded_stage_error(
                self.config, [all_stages[name] for name in sorted(enabled_stages_set)]
            ):
                usage_error(
                    error,
                    error_type=ConfigurationError.__name__,
                    error_class=ErrorClass.CONFIGURATION,
                )
        else:
            stages = dict.fromkeys(PipelineStageType, True)

        return PipelineConfig(
            stages_enabled=stages,
            continue_on_error=self.args.continue_on_error,
            # force_rebuild ignores cached outputs on read (FORCE_REFRESH) but
            # still saves the recomputed ones, so the next run resumes from them.
            cache_enabled=True,
            local_directory=self.args.cache_directory,
            s3_sync_enabled=self.args.s3_sync,
            s3_bucket_name=self._s3_bucket_name(),
            s3_prefix=self.args.s3_prefix,
            force_rebuild=self.args.force_rebuild,
            pipeline_id=self.args.pipeline_id,
            resume_from_stage=self.args.resume_from_stage,
        )

    def _confirm(self, question: str) -> bool:
        """Ask ``question``; ``--yes`` answers it, and without a terminal to
        ask on the run fails rather than blocking or reading EOF."""
        return self._ask(question, "--yes", getattr(self.args, "yes", False))

    def _confirm_integrity(self, question: str) -> bool:
        """Ask the integrity ``question`` of a resumed run whose inputs
        changed: ``--yes`` answers it; without a terminal the run stops,
        naming ``--confirm-integrity`` (the flag that answers it alone)."""
        return self._ask(
            question, "--confirm-integrity", getattr(self.args, "yes", False)
        )

    def _confirm_reset(self, question: str) -> bool:
        """Ask a reset's ``question`` (the pipeline's ``confirm``):
        ``--confirm-reset`` (or its env var) answers it, and so does
        ``--yes``; without a terminal to ask on the run stops."""
        if getattr(self.args, "confirm_reset", False):
            console.print(f"{question} [dim](--confirm-reset)[/dim]")
            return True
        return self._ask(
            question,
            f"--confirm-reset (or {CONFIRM_RESET_ENV}=1)",
            getattr(self.args, "yes", False),
        )

    def _confirm_deletions(self, question: str) -> bool:
        """Ask a mass deletion's ``question`` (the pipeline's
        ``confirm_deletions``): ``--confirm-deletions`` (or its env var)
        answers it, and so does ``--yes``; without a terminal to ask on the
        run stops."""
        if getattr(self.args, "confirm_deletions", False):
            console.print(f"{question} [dim](--confirm-deletions)[/dim]")
            return True
        return self._ask(
            question,
            f"--confirm-deletions (or {CONFIRM_DELETIONS_ENV}=1)",
            getattr(self.args, "yes", False),
        )

    @staticmethod
    def _ask(question: str, flag: str, answered: bool) -> bool:
        """Ask ``question`` on the terminal unless ``answered`` (by --yes);
        without a terminal the run stops, naming ``flag``."""
        if answered:
            console.print(f"{question} [dim](--yes)[/dim]")
            return True
        if not sys.stdin.isatty():
            console.print(
                f"[red]Error: {question} needs confirmation, but stdin is not a "
                f"terminal. Re-run with {flag} to proceed.[/red]"
            )
            raise ConfirmationDeclinedError(
                f"Confirmation required ({question}); pass {flag}"
            )
        return Confirm.ask(question)

    def _handle_metadata_operations(self) -> bool:
        if not self.pipeline:
            raise ValueError("Pipeline not initialized")

        if not self.args.verify_metadata:
            return False

        console.print(
            f"\n[yellow]Verifying metadata for pipeline: "
            f"'{markup_safe(self.args.pipeline_id)}'[/yellow]"
        )
        if not self.pipeline.state_manager.pipeline_exists(self.args.pipeline_id):
            console.print(
                f"[red]✗ No metadata found for pipeline "
                f"'{markup_safe(self.args.pipeline_id)}' under "
                f"'{markup_safe(self.args.cache_directory)}'[/red]"
            )
            raise with_own_text(
                PipelineExecutionError(f"Pipeline '{self.args.pipeline_id}' not found")
            )
        if not self.pipeline.verify_pipeline_metadata(self.args.pipeline_id):
            console.print("[red]✗ Metadata file is corrupted or invalid[/red]")
            # Raise so main() exits non-zero: a scripted check must see the
            # corruption, not a success exit code.
            raise with_own_text(
                PipelineExecutionError(
                    f"Metadata for pipeline '{self.args.pipeline_id}' is "
                    "corrupted or invalid"
                )
            )
        with result_on_stdout():
            console.print("[green]✓ Metadata file is valid[/green]")
        if self.json_output:
            print_json({"pipeline_id": self.args.pipeline_id, "metadata_valid": True})
        return True

    def _execute_pipeline(self) -> PipelineContext:
        if not self.pipeline:
            raise ValueError("Pipeline not initialized")

        console.print("\n[bold green]Starting pipeline execution...[/bold green]")
        try:
            return self.pipeline.run(
                self.args.source_directory,
                pipeline_id=self.args.pipeline_id,
                resume_from_stage=self.args.resume_from_stage,
            )
        except (ConfirmationDeclinedError, NamespaceLeaseError):
            # Their message says what to do: answer the question, or wait for
            # the run that holds the namespace (a rebuild would not help).
            raise
        except PipelineExecutionError:
            # main() prints the error itself, after these suggestions.
            if self.args.pipeline_id:
                console.print("\n[yellow]Recovery suggestions:[/yellow]")
                console.print("1. Check logs for specific error details.")
                console.print(
                    "2. Resume from a different stage using --resume-from-stage."
                )
                console.print("3. Use --verify-metadata to check for corruption.")
                console.print("4. Use --force-rebuild to start fresh if needed.")
            raise

    def _validate_pipeline_integrity(self) -> bool:
        if not self.pipeline:
            raise ValueError("Pipeline not initialized")

        # A force rebuild reads no cached output, so there is nothing to
        # check; a reset (--reset, indexing.reset) rebuilds the namespace
        # from every document, so loading inputs that changed since the
        # cached run (its delta filter) are expected, and the resume
        # recomputes from the first stage whose output is missing.
        if (
            self.args.pipeline_id
            and not self.args.force_rebuild
            and not self.config.indexing.reset
            and self.pipeline.state_manager.pipeline_exists(self.args.pipeline_id)
        ):
            # Checked under the cache keys the run will read (they include the
            # corpus fingerprint), not keys built before the corpus is known.
            is_valid, errors = self.pipeline.validate_resume_integrity(
                self.args.source_directory, self.args.pipeline_id
            )
            if not is_valid:
                console.print(
                    f"\n[red]Pipeline integrity check failed for "
                    f"'{markup_safe(self.args.pipeline_id)}':[/red]"
                )
                for error in errors:
                    console.print(f"  • {markup_safe(error)}")
                reason = self.pipeline.resume_manager.integrity_reason or "cache"
                question = INTEGRITY_QUESTIONS[reason]
                if getattr(self.args, "confirm_integrity", False):
                    console.print(f"{question} [dim](--confirm-integrity)[/dim]")
                elif not self._confirm_integrity(question):
                    console.print("[yellow]Pipeline execution cancelled.[/yellow]")
                    return False
        return True

    def _require_indexing_endpoints(self, pipeline_config: PipelineConfig) -> None:
        # Fail before the paid LLM stages rather than at the indexing stage.
        if self.args.verify_metadata:
            return
        if not pipeline_config.stages_enabled.get(PipelineStageType.INDEXING):
            return
        # A run that builds no graph-store artifact (raptor alone) writes
        # no graph store.
        roles = {RetrieverRole.DOCUMENT}
        if writes_graph_store(self.config):
            roles.add(RetrieverRole.GRAPH)
        error = missing_endpoints_error(self.config, roles, "the indexing stage")
        if error:
            usage_error(error)

    def _require_budget_prices(self, pipeline_config: PipelineConfig) -> None:
        """Refuse a run under ``processing.max_run_usd`` that calls a model
        ``models.prices`` does not price, before any stage runs (exit 2):
        it would stop at that model's first call, reading as a budget stop,
        when the fix is a price."""
        if self.args.verify_metadata or self.config.processing.max_run_usd is None:
            return
        stages = selected_stages(self.config) & {
            stage for stage, on in pipeline_config.stages_enabled.items() if on
        }
        if unpriced := unpriced_run_models(self.config, stages):
            usage_error(
                "processing.max_run_usd needs a models.prices entry for "
                + ", ".join(
                    f"{model} ({', '.join(roles)})" for model, roles in unpriced.items()
                )
                + ": add its input_per_million_tokens and "
                "output_per_million_tokens, or unset processing.max_run_usd",
                error_type=ConfigurationError.__name__,
                error_class=ErrorClass.CONFIGURATION,
            )

    def run(self) -> None:
        if getattr(self.args, "estimate", False):
            self._estimate()
            return
        _load_pipeline()
        display_ascii_art(__version__)
        self._display_run_info()

        console.print("\n[bold]Initializing pipeline...[/bold]")
        pipeline_config = self._create_pipeline_config()
        # The stages build their models, and the pipeline loads the seeds,
        # when the pipeline is built.
        if error := missing_extras_error(self.config, seeds=True):
            usage_error(error)
        self._require_indexing_endpoints(pipeline_config)
        self._require_budget_prices(pipeline_config)
        self.pipeline = DataIngestionPipeline(
            config=self.config,
            pipeline_config=pipeline_config,
            source_directory=self.args.source_directory,
            target_directory=self.args.output_directory,
            metrics_sink=self._build_metrics_sink(),
            confirm=self._confirm_reset,
            confirm_deletions=self._confirm_deletions,
        )

        previous_handlers = self._stop_on_signals(self.pipeline)
        try:
            if self._handle_metadata_operations():
                return

            if not self._validate_pipeline_integrity():
                return

            context = self._execute_pipeline()

            if context:
                with result_on_stdout():
                    display_pipeline_results(
                        context, executed_stages=self.pipeline.executed_stages
                    )
                if self.json_output:
                    print_json(self._json_result(context))
                self.reported = True
                # A soft stage failure stops the run but does NOT raise — the
                # pipeline returns a context with status=FAILED. Without this
                # check the CLI would print success and exit 0, so Step Functions
                # (RUN_JOB, keyed on container exit code) marks the task
                # SUCCEEDED and the failure is invisible. Raise so main() exits
                # non-zero and the failure surfaces.
                error = self._stage_failure(context)
                if error is not None:
                    console.print(
                        f"\n[yellow]Next step: {markup_safe(self._next_step(context))}"
                        "[/yellow]"
                    )
                    # Of the stages' recorded errors (shown_error_text); a
                    # setting the provider refused exits 2, as at the probe.
                    if self._failure_exit_code(context) == EXIT_USAGE:
                        raise with_own_text(ConfigurationError(error))
                    raise with_own_text(PipelineExecutionError(error))
                if (breach := self._failure_budget_breach(context)) is not None:
                    raise with_own_text(PipelineExecutionError(breach))
                success_msg = "✓ Pipeline completed successfully!"
                with result_on_stdout():
                    console.print(
                        Panel.fit(
                            f"[bold green]{success_msg}[/bold green]",
                            border_style="green",
                        )
                    )
                    if context.visualization_data_path:
                        console.print(
                            "Graph for run-visualization: "
                            f"{markup_safe(context.visualization_data_path)}"
                        )
                    for suffix, coverage in _report_coverage(context).items():
                        console.print(
                            f"Community reports of {suffix}: {coverage.detail}"
                        )
                if _build_record(context) in ("failed", "missing"):
                    console.print(
                        "[yellow]The namespace holds no build record: queries "
                        "take it to hold what their config builds until a run "
                        "writes one (the next run tries again).[/yellow]"
                    )
        finally:
            # Release the indexers' Neptune/OpenSearch connections so a finished
            # ingest run does not leak websockets/HTTP pools until interpreter
            # exit. Best-effort: pipeline.close() never raises.
            self.pipeline.close()
            for signum, handler in previous_handlers.items():
                signal.signal(signum, handler)

    @staticmethod
    def _stage_failure(context: PipelineContext) -> str | None:
        """The error of a run a stage failed, with the first failed stage's
        own error (the cause, which was only in the logs), or None."""
        if context.status != PipelineStageStatus.FAILED:
            return None
        failed = [
            r for r in context.stage_results if r.status == PipelineStageStatus.FAILED
        ]
        error = (
            f"Pipeline failed at stage(s): "
            f"{', '.join(r.stage_name for r in failed) or 'unknown'}"
        )
        first = next((r for r in failed if r.error_message), None)
        if first is not None:
            error += f". First error ({first.stage_name}): {first.error_message}"
        return error

    @staticmethod
    def _failed_stage(context: PipelineContext) -> PipelineStageResult | None:
        """The first stage of a failed run that names its error."""
        return next(
            (
                r
                for r in context.stage_results
                if r.status == PipelineStageStatus.FAILED and r.error_message
            ),
            None,
        )

    @classmethod
    def _failure_exit_code(cls, context: PipelineContext) -> int:
        """The exit code of a run a stage failed: its first failed stage's
        class's (:data:`EXIT_CODES`; ``configuration``, a model or
        credentials the provider refused, exits 2 as before any work), else
        1."""
        stage = cls._failed_stage(context)
        if stage is None or stage.error_class is None:
            return EXIT_FAILURE
        return EXIT_CODES.get(stage.error_class, EXIT_FAILURE)

    @staticmethod
    def _next_step(context: PipelineContext) -> str:
        """What to do after a run a stage failed: the fix the error names
        (an embedding dimension the index refuses, model calls that passed
        their call timeout), then the resume."""
        error = " ".join(
            r.error_message or ""
            for r in context.stage_results
            if r.status == PipelineStageStatus.FAILED
        )
        step = ""
        if "dimension" in error.lower():
            step = (
                "The embedding dimension does not match the index: set "
                "models.embedding.dimension (--embedding-dimension) to what "
                "the embedding model returns, or ingest into a new namespace "
                "(--namespace) or with --reset. "
            )
        elif "call timeout" in error:
            step = (
                "The model calls timed out: raise providers.llm.timeout_seconds "
                "or lower processing.max_concurrency to the calls the model "
                "server runs at once. "
            )
        return (
            f"{step}Fix the cause, then rerun with --pipeline-id "
            f"{context.pipeline_id} to resume from the failed stage (the "
            "finished stages are cached; --force-rebuild recomputes them)."
        )

    def _failure_budget_breach(self, context: PipelineContext) -> str | None:
        """Why the run breached ``--max-failure-rate`` (its documents that
        failed, :func:`_document_failures`), or ``None``: within it, or no
        budget set."""
        budget = self.args.max_failure_rate
        if budget is None:
            return None
        failed, total = _document_failures(context)
        if not failed or (failed < total and failed / total <= budget):
            return None
        return (
            f"{failed} of {total} documents failed ({failed / total:.0%}), more "
            f"than --max-failure-rate {budget} tolerates: rerun to retry them "
            "after fixing the cause the WARNINGs above name"
        )

    def _estimate(self) -> None:
        """``--estimate``: print what a full build of the corpus would cost
        (``application.ingestion.estimate``); nothing is run."""
        from unified_kg_rag.application.ingestion.estimate import estimate_ingestion

        # The stages --enabled-stages runs (validated as a run's), else every
        # stage the config selects.
        enabled = (
            [
                stage
                for stage, on in self._create_pipeline_config().stages_enabled.items()
                if on
            ]
            if self.args.enabled_stages
            else None
        )
        estimate = estimate_ingestion(
            self.config, self.args.source_directory, stages=enabled
        )
        self.reported = True
        if self.json_output:
            print_json(estimate.model_dump(mode="json"))
            return
        with result_on_stdout():
            table = Table(title="Estimated model calls of a full build")
            for column in (
                "Stage",
                "Model",
                "Calls",
                "Input tokens",
                "Output tokens",
                "USD",
            ):
                # The text columns fold rather than cut: at 80 columns (a pipe, a
                # CI log) a cut model id no longer says which model a row bills.
                text = column in ("Stage", "Model")
                table.add_column(
                    column,
                    justify="left" if text else "right",
                    overflow="fold" if text else "ellipsis",
                )
            for stage in estimate.stages:
                bound = "" if stage.bound == "exact" else f" ({stage.bound})"
                table.add_row(
                    f"{stage.stage}{bound}",
                    markup_safe(stage.model),
                    f"{stage.calls:,}",
                    f"{stage.input_tokens:,}",
                    f"{stage.output_tokens:,}",
                    "-" if stage.usd is None else f"${stage.usd:,.2f}",
                )
            table.add_row(
                "[bold]total[/bold]",
                "",
                f"{estimate.calls:,}",
                f"{estimate.input_tokens:,}",
                f"{estimate.output_tokens:,}",
                "-" if estimate.usd is None else f"${estimate.usd:,.2f}",
            )
            console.print(
                f"{estimate.documents:,} documents, {estimate.text_units:,} text units "
                f"({estimate.text_unit_tokens:,} tokens)"
            )
            console.print(table)
            gleaning = any(
                stage.stage == PipelineStageType.GLEANING.value
                for stage in estimate.stages
            )
            console.print(
                f"[dim]Output tokens at {estimate.output_tokens_per_input_token:.2f} x "
                "input, from the stages' measured output rates"
                + (
                    "; gleaning counts max_rounds (a round re-sends only the units "
                    "the last one added to)"
                    if gleaning
                    else ""
                )
                + ".[/dim]"
            )
            # The rows on another model than their output rate's: at that
            # model's measured ratio to it (OUTPUT_RATIOS), else at the rate's
            # own amount, which that model does not write.
            scaled: dict[tuple[str, str], list[str]] = {}
            unmeasured: dict[tuple[str, str], list[str]] = {}
            assumed: list[str] = []
            for stage in estimate.stages:
                if stage.output_rate_model is None:
                    assumed.append(stage.stage)
                    continue
                if stage.output_ratio == 1.0:
                    continue
                pair = (stage.output_rate_model, stage.model)
                if stage.output_ratio is None:
                    unmeasured.setdefault(pair, []).append(stage.stage)
                else:
                    scaled.setdefault(pair, []).append(
                        f"{stage.stage} {stage.output_ratio:g}x"
                    )
            for (measured, model), ratios in sorted(scaled.items()):
                console.print(
                    f"[dim]Output tokens of the {markup_safe(model)} rows: the rates "
                    f"measured on {markup_safe(measured)} times the output ratio "
                    f"measured for {markup_safe(model)} ({', '.join(ratios)}).[/dim]"
                )
            for (measured, model), names in sorted(unmeasured.items()):
                console.print(
                    f"[yellow]Output tokens of the {markup_safe(model)} rows "
                    f"({', '.join(names)}) are at the rates measured on "
                    f"{markup_safe(measured)}: no output ratio was measured for "
                    f"{markup_safe(model)}, which writes another amount.[/yellow]"
                )
            if assumed:
                console.print(
                    "[yellow]Output rates assumed, not measured on a build: "
                    f"{', '.join(assumed)}.[/yellow]"
                )
            if estimate.unpriced_models:
                console.print(
                    "[yellow]No USD for "
                    + markup_safe(", ".join(estimate.unpriced_models))
                    + ": add them to models.prices.[/yellow]"
                )
            for name, what in estimate.not_estimated.items():
                console.print(
                    f"[yellow]Not estimated: {name} ({markup_safe(what)}), which "
                    "depends on the extracted graph.[/yellow]"
                )

    def _json_result(self, context: PipelineContext) -> dict[str, Any]:
        """The run's ``--output-format json`` result; a run a stage failed,
        or that breached ``--max-failure-rate``, also has its ``error`` and
        ``exit_code``, as a run that fails before printing does."""
        assert self.pipeline is not None
        _load_pipeline()
        error = self._stage_failure(context) or self._failure_budget_breach(context)
        delta = context.incremental_delta
        # The first failed stage's class (its items' dominant cause: a model
        # server down is model_unreachable) and type, as a raised one's.
        stage = self._failed_stage(context)
        return {
            "pipeline_id": context.pipeline_id,
            "status": context.status.value,
            # The keys of every failure document: status ``failed`` with
            # the failed stage's exit code (_failure_exit_code), a breached
            # --max-failure-rate's with 1 (its stages completed; the stage
            # results say so).
            **(
                failure_fields(
                    self._failure_exit_code(context),
                    error,
                    (stage.error_type if stage else None)
                    or PipelineExecutionError.__name__,
                    error_class=stage.error_class if stage else None,
                )
                if error
                else {}
            ),
            "duration_seconds": context.duration_seconds,
            # The namespace's graph for run-visualization (None: not written).
            "visualization_data": context.visualization_data_path,
            # The suffix's build record after the run (written, kept, failed,
            # missing, unsupported; None: the indexing stage did not run).
            "build_record": _build_record(context),
            # Why the records it wrote are due for a rebuild, by suffix
            # (rebuild_due); the console offers a reset on a reason it
            # applies.
            "rebuild_due": _rebuild_due(context),
            # What of its text each suffix's community reports cover, as the
            # record it wrote says (ReportCoverage).
            "report_coverage": {
                suffix: coverage.model_dump()
                for suffix, coverage in _report_coverage(context).items()
            },
            "failed_documents": len(context.recorded_failed_doc_ids),
            # Text units a stage failed on: counted in a full build too,
            # which records no document FAILED.
            "units_failed": len(context.failed_unit_ids()),
            # Item writes (entities, relationships, claims, communities,
            # reports) that failed and are noted for the next run, which
            # writes them again; and noted ones given up (the WARNING names
            # them).
            "pending_writes": _int_metric(context, "pending_writes"),
            "writes_given_up": _int_metric(context, "writes_given_up"),
            "documents_retrying": len(context.retrying_doc_ids),
            "documents_without_claims": len(context.claims_missing_doc_ids),
            "documents_excluded": len(delta.excluded) if delta is not None else 0,
            # Quarantined by this run (a failure; --max-failure-rate counts
            # it) and left for a later run while runs keep dying.
            "documents_quarantined": (
                len(delta.quarantined) if delta is not None else 0
            ),
            "documents_deferred": len(delta.deferred) if delta is not None else 0,
            # Corpus files of a type no loader reads (the WARNING names them).
            "files_skipped": len(context.skipped_source_files),
            # Corpus files that failed to parse or load (not indexed).
            "files_failed": len(context.failed_source_files),
            # What the run processed and extracted: a run that processed
            # documents and extracted no entity indexed no graph of them.
            "documents_processed": len(context.documents),
            "entities_extracted": (
                context.global_metrics.total_entities_extracted
                if context.global_metrics is not None
                else 0
            ),
            # What the registry diff found (None: the registry is off).
            "delta": (
                None
                if delta is None
                else {
                    "new": len(delta.new),
                    "changed": len(delta.changed),
                    # Of the changed: FAILED documents retried, unchanged.
                    "retried": len(set(delta.retried) & set(delta.changed)),
                    "unchanged": len(delta.unchanged),
                    "deleted": len(delta.deleted),
                    # A resumed run (its pipeline id run again, a later
                    # --enabled-stages window) runs no diff: the counts are
                    # those of the run of its id that loaded the documents,
                    # whose delta this one indexes (again).
                    "reused": (
                        PipelineStageType.DOCUMENT_LOADING.value
                        not in self.pipeline.executed_stages
                    ),
                }
            ),
            # The model calls and tokens of the stages this run executed,
            # and their USD at models.prices.
            **_usage_fields(
                self.config, run_token_usage(context, self.pipeline.executed_stages)
            ),
            "stages": [
                {
                    **result.model_dump(
                        mode="json",
                        include={
                            "stage_name",
                            "status",
                            "duration_seconds",
                            "input_count",
                            "output_count",
                            "error_message",
                            "error_class",
                        },
                    ),
                    "executed": result.stage_name in self.pipeline.executed_stages,
                }
                for result in context.stage_results
            ],
        }

    @staticmethod
    def _stop_on_signals(pipeline: DataIngestionPipeline) -> dict[int, Any]:
        """Turn SIGTERM and Ctrl-C (SIGINT) into a checkpointed stop
        (``request_stop``, which defers one during a checkpoint or metadata
        write); returns the handlers it replaced (none off the main thread,
        where Python cannot install one). A SIGINT the parent ignores stays
        ignored. Raised as ``KeyboardInterrupt``, a Ctrl-C during the
        metadata save failed it (exit 1).

        ECS sends SIGTERM on StopTask and when a Step Functions execution times
        out, then kills the task once the container's stop timeout has passed.
        In the container this process is PID 1 (the entrypoint execs it), and
        the kernel does not deliver a signal to PID 1 that it has no handler
        for, so without one the task ran on until it was killed.
        """
        if threading.current_thread() is not threading.main_thread():
            return {}
        return {
            signum: signal.signal(
                signum, lambda signum, _: pipeline.request_stop(signum)
            )
            for signum in (signal.SIGTERM, signal.SIGINT)
            if signum == signal.SIGTERM
            or signal.getsignal(signum) is not signal.SIG_IGN
        }


def _document_failures(context: PipelineContext) -> tuple[int, int]:
    """How many of the run's documents failed, of how many: its corpus files
    that failed to parse or load, the documents it recorded FAILED, and the
    documents a stage failed a text unit of (a full build records none
    FAILED), over the corpus the run covered: those, the documents it
    processed and the unchanged ones the registry diff skipped. Without the
    unchanged ones a file that keeps failing was the whole denominator of
    every later incremental run, which then breached at any rate. A document
    the run quarantined failed too; one quarantined earlier is unchanged, as
    an excluded one is, and a deferred one is left to a later run."""
    delta = context.incremental_delta
    processed = {document_doc_id(document) for document in context.documents}
    failed = (
        set(context.recorded_failed_doc_ids)
        | {
            document_doc_id(document)
            for document in context.documents_of_units(context.failed_unit_ids())
        }
        | set(delta.quarantined if delta is not None else ())
    )
    unchanged = set(delta.unchanged) - set(delta.failed) if delta is not None else set()
    files = len(context.failed_source_files)
    return len(failed) + files, len(processed | failed | unchanged) + files


def _next_run_writes_from(runner: IngestionPipelineRunner | None) -> str | None:
    """When the next run on the namespace may write first (UTC, ISO 8601),
    waiting for writes possibly still in flight (this run's, or those of the
    run whose expired lease it took over); ``None`` when it need not wait."""
    pipeline = runner.pipeline if runner else None
    until = pipeline.next_run_writes_from if pipeline is not None else 0.0
    if until <= time.time():
        return None
    return datetime.fromtimestamp(until, tz=UTC).isoformat(timespec="seconds")


def _next_run_wait(runner: IngestionPipelineRunner | None) -> str:
    """The stop message's note on the next run's wait (empty when none)."""
    when = _next_run_writes_from(runner)
    if when is None:
        return ""
    return (
        f" Writes may still be in flight: the next run on its namespace "
        f"waits until {when} before its first write."
    )


def _resume_hint(runner: IngestionPipelineRunner | None) -> str:
    """`` Resume with --pipeline-id <id>.`` once the run's id is known."""
    pipeline_id = runner.pipeline.pipeline_id if runner and runner.pipeline else None
    return (
        f" Resume with --pipeline-id {markup_safe(pipeline_id)}." if pipeline_id else ""
    )


def _print_interrupted(runner: IngestionPipelineRunner | None, exit_code: int) -> None:
    """The JSON status of a stopped run, with the pipeline id to resume with
    and, when the next run must wait, from when it may write."""
    pipeline_id = runner.pipeline.pipeline_id if runner and runner.pipeline else None
    if runner and runner.json_output and pipeline_id and not runner.reported:
        status: dict[str, Any] = {
            **interrupted_fields(exit_code),
            "pipeline_id": pipeline_id,
        }
        if when := _next_run_writes_from(runner):
            status["next_run_writes_from"] = when
        print_json(status)


def _usage_fields(config: Config, usage: dict[str, Any]) -> dict[str, Any]:
    """The JSON ``token_usage`` (``run_token_usage``) of a run, completed or
    stopped at its budget, and what it cost at ``models.prices``, priced as
    a query's (``snapshot_cost_usd``): ``cost_usd`` when every language
    model and reranker it called has a price, and ``unpriced_models``
    naming the models without one, sorted (an embedding model without one
    is left out of the cost); each only when there is one, and neither
    without ``models.prices``."""
    fields: dict[str, Any] = {"token_usage": usage}
    if not config.models.prices:
        return fields
    usd, unpriced = snapshot_cost_usd(
        {"by_model": usage.get("by_model") or {}}, config.models.prices
    )
    if usd is not None:
        fields["cost_usd"] = usd
    if unpriced:
        fields["unpriced_models"] = unpriced
    return fields


def _stopped_usage(runner: IngestionPipelineRunner | None) -> dict[str, Any]:
    """The usage fields of a run that stopped before its result (at its
    budget): the calls its executed stages paid for, the stopped one's
    included; empty before it ran a stage."""
    pipeline = runner.pipeline if runner else None
    usage = pipeline.token_usage if pipeline is not None else None
    if runner is None or usage is None:
        return {}
    return _usage_fields(runner.config, usage)


def _spent_text(fields: dict[str, Any]) -> str:
    """The stop message's note on what the run spent (empty when unknown)."""
    usage = fields.get("token_usage")
    if not usage:
        return ""
    cost = f", ${fields['cost_usd']:,.2f}" if "cost_usd" in fields else ""
    return (
        f" It made {usage.get('llm_calls', 0):,} model calls "
        f"({usage.get('input_tokens', 0):,} input / "
        f"{usage.get('output_tokens', 0):,} output tokens{cost})."
    )


def _print_failed(
    runner: IngestionPipelineRunner | None,
    exit_code: int,
    error: BaseException,
    **extra: Any,
) -> None:
    """The JSON status of a run that failed before it printed its result,
    with its error, once resolved its pipeline id, and ``extra``."""
    pipeline_id = runner.pipeline.pipeline_id if runner and runner.pipeline else None
    fields: dict[str, Any] = {"pipeline_id": pipeline_id} if pipeline_id else {}
    print_status(exit_code, error, **fields, **extra)


@exits_on_sigterm
def main() -> None:
    load_cli_dotenv()
    runner: IngestionPipelineRunner | None = None
    try:
        cli = CommandLineInterface()
        args = cli.parse_args()
        runner = IngestionPipelineRunner(args)
        runner.run()
    except RunBudgetExhausted as e:
        # The run stopped at processing.max_run_*: its finished stages and the
        # responses it got are kept, so a re-run resumes it.
        spent = _stopped_usage(runner)
        console.print(
            f"\n[yellow]Pipeline stopped at its budget: {markup_safe(e)}."
            f"{_spent_text(spent)}{_resume_hint(runner)}{_next_run_wait(runner)}"
            "[/yellow]"
        )
        _print_failed(runner, EXIT_FAILURE, e, **spent)
        sys.exit(EXIT_FAILURE)
    except PipelineInterrupted as e:
        if runner and runner.reported:
            console.print(
                f"\n[yellow]Pipeline stopped by signal {e.signum} after it "
                "finished, while it closed its connections.[/yellow]"
            )
        else:
            console.print(
                f"\n[yellow]Pipeline stopped by signal {e.signum}; its finished "
                "stages are checkpointed, rerun with the same --pipeline-id to "
                f"resume.{_next_run_wait(runner)}[/yellow]"
            )
        _print_interrupted(runner, 128 + e.signum)
        sys.exit(128 + e.signum)
    except KeyboardInterrupt:
        console.print(
            f"\n[yellow]Pipeline interrupted by user.{_next_run_wait(runner)}[/yellow]"
        )
        _print_interrupted(runner, EXIT_INTERRUPTED)
        sys.exit(EXIT_INTERRUPTED)
    except ConfigurationError as e:
        console.print(f"\n[red]Error: {markup_safe(e)}[/red]")
        log_error(logger, logging.ERROR, "Ingestion configuration error: %s", error=e)
        _print_failed(runner, EXIT_USAGE, e)
        sys.exit(EXIT_USAGE)
    except ConfirmationDeclinedError as e:
        # A question answered no (or not answerable): the run stopped before
        # it wrote anything.
        console.print(
            f"\n[yellow]Pipeline stopped before it wrote anything: "
            f"{markup_safe(e)}[/yellow]"
        )
        _print_failed(runner, EXIT_FAILURE, e)
        sys.exit(EXIT_FAILURE)
    except (PipelineExecutionError, StoreConnectionError, ModelUnreachableError) as e:
        # A failed stage, a failed metadata check, a refused prompt or an
        # unreachable store or model server: say which before exiting non-zero.
        console.print(f"\n[red]Error: {markup_safe(shown_text(e))}[/red]")
        _print_failed(runner, EXIT_FAILURE, e)
        sys.exit(EXIT_FAILURE)
    except Exception as e:  # noqa: BLE001 - logged, exits
        # The one rule of every surface: an unexpected failure's text is
        # masked on the output and the JSON status (shown_text), its type and
        # where it happened logged at ERROR (log_error), its text at DEBUG.
        console.print(
            f"\n[red]An unexpected error occurred: {markup_safe(shown_text(e))}[/red]"
        )
        log_error(
            logger,
            logging.ERROR,
            "Unexpected error during pipeline execution: %s",
            error=e,
        )
        _print_failed(runner, EXIT_FAILURE, e)
        sys.exit(EXIT_FAILURE)


if __name__ == "__main__":
    main()
