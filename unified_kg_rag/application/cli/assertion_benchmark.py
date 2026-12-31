# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""``prepare-benchmark assertions``: the flags and the run.

Generates a question and assertion set from a corpus directory
(``evaluation.benchmarks.autoq``) with the configured evaluation and
embedding models, writes it to ``--output-directory`` and prints what the
models spent.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from unified_kg_rag.application.bootstrap import build_providers
from unified_kg_rag.application.cli.config_args import (
    add_config_arguments,
    check_writable,
    exit_on_config_error,
    load_cli_config,
)
from unified_kg_rag.application.cli.conventions import (
    setup_cli_logging,
    stoppable,
    usage_error,
)
from unified_kg_rag.application.cli.display import console, markup_safe
from unified_kg_rag.application.cli.provider_args import (
    add_provider_arguments,
)
from unified_kg_rag.application.cli.query_args import positive_int
from unified_kg_rag.domain.ingestion.document_identity import RELATIVE_PATH_KEY
from unified_kg_rag.domain.models import LanguageCode, LLMUsage
from unified_kg_rag.domain.pricing import usage_cost_usd
from unified_kg_rag.evaluation.benchmarks import QUESTION_CLASSES
from unified_kg_rag.shared import EvaluationException
from unified_kg_rag.shared.exceptions import with_own_text
from unified_kg_rag.shared.usage import merge_usage
from unified_kg_rag.shared.utils import event_loop


def _classes(value: str) -> list[str]:
    names = [name.strip() for name in value.split(",") if name.strip()]
    unknown = [name for name in names if name not in QUESTION_CLASSES]
    if unknown or not names:
        raise argparse.ArgumentTypeError(
            f"invalid class {', '.join(unknown) or repr(value)} (choose from "
            f"{', '.join(QUESTION_CLASSES)})"
        )
    return list(dict.fromkeys(names))


def add_assertion_arguments(parser: argparse.ArgumentParser) -> None:
    """The flags of ``prepare-benchmark assertions`` (one argument group)."""
    group = parser.add_argument_group(
        "assertions",
        "Generate questions and assertions from your corpus "
        "(prepare-benchmark assertions; see docs/guides/evaluate.md)",
    )
    group.add_argument(
        "--source-directory",
        type=Path,
        help=(
            "assertions: directory of files to generate from (the corpus you "
            "ingest, in every format run-ingestion parses); required for "
            "assertions"
        ),
    )
    group.add_argument(
        "--questions-per-class",
        type=positive_int,
        default=10,
        help="assertions: questions to keep per class (default 10)",
    )
    group.add_argument(
        "--classes",
        type=_classes,
        default=list(QUESTION_CLASSES),
        help=(
            "assertions: comma-separated question classes (default all: "
            f"{','.join(QUESTION_CLASSES)}); only the data_* classes get "
            "assertions"
        ),
    )
    group.add_argument(
        "--clusters",
        type=positive_int,
        default=20,
        help="assertions: k-means clusters of the text units (default 20)",
    )
    group.add_argument(
        "--units-per-cluster",
        type=positive_int,
        default=8,
        help="assertions: text units in each cluster's sample (default 8)",
    )
    group.add_argument(
        "--unit-tokens",
        type=positive_int,
        default=600,
        help="assertions: estimated tokens per text unit (default 600)",
    )
    group.add_argument(
        "--max-units",
        type=positive_int,
        default=3000,
        help="assertions: text units sampled (with --seed) and embedded (default 3000)",
    )
    group.add_argument(
        "--max-assertions",
        type=positive_int,
        default=10,
        help="assertions: assertions kept per question (default 10)",
    )
    group.add_argument(
        "--language",
        choices=[code.value for code in LanguageCode],
        help=(
            "assertions: language of the questions and assertions (default: "
            "processing.translation.source_language)"
        ),
    )
    add_config_arguments(group)
    add_provider_arguments(parser)


def _usage_lines(report: dict[str, Any], prices: dict[str, Any]) -> list[str]:
    usage = report.get("usage") or {}
    lines = []
    for step, snapshot in usage.items():
        lines.append(
            f"  {step}: {snapshot.get('llm_calls', 0)} calls, "
            f"{snapshot.get('input_tokens', 0)} input / "
            f"{snapshot.get('output_tokens', 0)} output tokens"
        )
    total = LLMUsage.model_validate(merge_usage(list(usage.values())) if usage else {})
    cost = ""
    if prices:
        usd, unpriced = usage_cost_usd(total, prices)
        cost = (
            f", about ${usd:.2f}"
            if usd is not None
            else f" (no price for {', '.join(sorted(unpriced))})"
        )
    lines.append(
        f"  total: {total.llm_calls} calls, {total.input_tokens} input / "
        f"{total.output_tokens} output tokens{cost}"
    )
    return lines


def score_command(
    output_directory: Path,
    rows: list[dict[str, Any]],
    enabled: list[str],
    config_path: str | None = None,
) -> str:
    """The ``run-eval`` line that scores what ``rows`` (the generated
    dataset) carry: the ``assertion`` evaluator beside ``enabled`` (the
    config's evaluators) for rows with assertions, and the pairwise judge,
    over two strategies, for rows that carry nothing else to score."""
    evaluators = [*enabled]
    if any(row.get("assertions") for row in rows) and "assertion" not in evaluators:
        evaluators.append("assertion")
    judged_only = any(
        not (row.get("assertions") or row.get("answer") or row.get("reference_sources"))
        for row in rows
    )
    parts = ["run-eval"]
    if config_path:
        parts += ["--config-path", config_path]
    parts += [
        "--data-path",
        str(output_directory / "eval_data.json"),
        "--evaluators",
        ",".join(evaluators),
    ]
    if judged_only:
        # The judge compares two strategies' answers: name the ones to compare.
        parts += ["--search-strategy", "local,mix", "--pairwise-judge"]
    return " ".join(parts)


def run_assertion_benchmark(args: argparse.Namespace) -> dict[str, Any]:
    """Generate, write and summarize; returns the generation report.

    Raises:
        EvaluationException: The corpus holds no text, or generation failed
            or generated no question.
        ModelUnreachableError: A model server could not be reached.
    """
    # They load the model stack: imported here, not for --help.
    from unified_kg_rag.application.ingestion.pipeline_stages import read_corpus
    from unified_kg_rag.evaluation.benchmarks import autoq

    corpus = args.source_directory
    if corpus is None or not corpus.is_dir():
        usage_error(
            "prepare-benchmark assertions needs --source-directory, a directory "
            f"of source files (got {corpus})"
        )
    try:
        autoq.check_output_directory(args.output_directory)
    except EvaluationException as e:
        usage_error(str(e))
    with exit_on_config_error():
        config = load_cli_config(args)
        check_writable(args.output_directory)
    setup_cli_logging(config, args)
    settings = autoq.GenerationSettings(
        questions_per_class=args.questions_per_class,
        classes=args.classes,
        clusters=args.clusters,
        units_per_cluster=args.units_per_cluster,
        unit_tokens=args.unit_tokens,
        max_units=args.max_units,
        max_assertions=args.max_assertions,
        seed=args.seed,
        language=args.language or config.processing.translation.source_language.value,
    )
    generator = autoq.AssertionBenchmarkGenerator(
        config, settings, providers=build_providers(config)
    )
    texts = {
        str(document.metadata[RELATIVE_PATH_KEY]): document.page_content
        for document in read_corpus(config, corpus)
    }
    generated = event_loop.run(
        stoppable(generator.agenerate(texts)), io_workers=config.processing.io_workers
    )
    report = generated["report"]
    if not generated["rows"]:
        # An empty dataset run-eval refuses: a failed run, nothing written.
        dropped = ", ".join(f"{k} {v}" for k, v in report["dropped"].items())
        raise with_own_text(
            EvaluationException(
                "prepare-benchmark assertions generated no question from "
                f"{report['corpus']['sampled_units']} text units (dropped: "
                f"{dropped or 'none'}); see the WARNINGs for the failed calls"
            )
        )
    autoq.write_outputs(args.output_directory, generated)
    counts = ", ".join(f"{k} {v}" for k, v in report["questions"].items()) or "none"
    console.print(
        f"[green]Generated {len(generated['rows'])} questions ({markup_safe(counts)}) "
        f"with {report['assertions']} assertions from "
        f"{report['corpus']['sampled_units']} text units in "
        f"'{markup_safe(args.output_directory)}'.[/green]\n"
        f"{autoq.LICENSE_NOTE}\nModel use:"
    )
    for line in _usage_lines(report, config.models.prices):
        console.print(markup_safe(line))
    command = score_command(
        args.output_directory,
        generated["rows"],
        [e.value for e in config.evaluation.enabled_evaluators],
        getattr(args, "config_path", None),
    )
    console.print(f"Score: {markup_safe(command)}")
    if report["dropped"]:
        console.print(
            f"[yellow]Dropped: {markup_safe(report['dropped'])} (see "
            "generation_report.json)[/yellow]"
        )
    return dict(report)
