# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Provider-selection flags shared by the CLIs (run-ingestion, run-rag,
run-eval, run-prompt-tuning, run-visualization, run-console, ...).

Each flag sets one ``backend`` / ``providers`` / ``models`` key, over the file
and the environment (``application.config.ConfigLoader``); omitted flags leave
the config as it is. ``--backend local`` is the same as ``backend: local`` in
the file: it fills in the local providers and stores for every key the file
leaves unset.
"""

from __future__ import annotations

import argparse
from typing import Any

from unified_kg_rag.domain.models import Backend


def add_provider_arguments(parser: argparse.ArgumentParser) -> None:
    """Add the provider flags to ``parser`` (one argument group)."""
    group = parser.add_argument_group(
        "providers",
        "Override the config's provider selection (see docs/guides/local-mode.md).",
    )
    group.add_argument(
        "--backend",
        choices=[b.value for b in Backend],
        help="Provider preset: 'aws' (Bedrock, Neptune, OpenSearch, DynamoDB) or "
        "'local' (Ollama, cross-encoder, embedded SQLite stores). The preset fills in only keys the config leaves unset: a "
        "providers.*, models.*, aws.neptune.* or aws.opensearch.* key the "
        "file sets always wins. --backend aws over a 'backend: local' file "
        "drops the values the local preset filled in (those keys return to the "
        "AWS defaults); a value the file or the environment sets is kept",
    )
    group.add_argument(
        "--llm-provider",
        metavar="KIND",
        help="providers.llm.kind: bedrock, openai_compatible or ollama",
    )
    group.add_argument(
        "--llm-model",
        metavar="MODEL",
        help="models.default (the default tier's language model)",
    )
    group.add_argument(
        "--embedding-provider",
        metavar="KIND",
        help="providers.embedding.kind: bedrock, openai_compatible or ollama",
    )
    group.add_argument(
        "--embedding-model",
        metavar="MODEL",
        help="models.embedding.model_id",
    )
    group.add_argument(
        "--embedding-dimension",
        type=int,
        metavar="N",
        help="models.embedding.dimension",
    )
    group.add_argument(
        "--rerank-provider",
        metavar="KIND",
        help="providers.rerank.kind: bedrock, cross_encoder or none",
    )
    group.add_argument(
        "--model-base-url",
        metavar="URL",
        help="providers.llm.base_url and providers.embedding.base_url (the "
        "Ollama or OpenAI-compatible server)",
    )
    group.add_argument(
        "--show-config",
        action="store_true",
        help="Print the effective configuration (the defaults, the backend "
        "preset, the file, the UKR__ variables and these flags applied; "
        "secrets masked) and exit 0 without running",
    )
    group.add_argument(
        "--origin",
        action="store_true",
        help="With --show-config: print each setting a layer sets or that is "
        "not at its default, with where its value comes from (flag, env "
        "<variable>, file <path>, preset backend=<backend>, derived)",
    )


# The config keys each provider flag sets.
PROVIDER_FLAG_KEYS: dict[str, tuple[str, ...]] = {
    "backend": ("backend",),
    "llm_provider": ("providers.llm.kind",),
    "llm_model": ("models.default",),
    "embedding_provider": ("providers.embedding.kind",),
    "embedding_model": ("models.embedding.model_id",),
    "embedding_dimension": ("models.embedding.dimension",),
    "rerank_provider": ("providers.rerank.kind",),
    "model_base_url": ("providers.llm.base_url", "providers.embedding.base_url"),
}


def provider_changes(args: argparse.Namespace) -> dict[str, Any]:
    """The config keys (dotted) the provider flags ``args`` holds set, with
    their values: the ``flags`` of a ``ConfigLoader``."""
    return {
        key: value
        for dest, keys in PROVIDER_FLAG_KEYS.items()
        if (value := getattr(args, dest, None)) is not None
        for key in keys
    }


def _provider_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    add_provider_arguments(parser)
    return parser


def provider_flags(args: argparse.Namespace) -> list[str]:
    """The provider flags ``args`` holds, as a command line again: what a
    CLI that starts others (``run-console``'s jobs) passes on, so each
    applies them as it would its own."""
    flags: list[str] = []
    for action in _provider_parser()._actions:
        if action.dest in _SHOW_DESTS:
            continue
        value = getattr(args, action.dest, None) if action.option_strings else None
        if value is not None:
            flags += [action.option_strings[0], str(value)]
    return flags


# --show-config and --origin: what the command prints, not a provider
# selection to pass on.
_SHOW_DESTS = frozenset({"show_config", "origin"})


def parse_provider_flags(flags: list[str]) -> argparse.Namespace:
    """``flags`` (:func:`provider_flags`) parsed back."""
    return _provider_parser().parse_args(flags)
