# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""The CLIs' ``--config-path`` option and configuration loading.

A missing, unreadable or invalid configuration file is a usage error: every
CLI reports it on one line and exits 2, as argparse does for a bad option,
instead of printing "An unexpected error occurred" with a traceback.
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any, NoReturn

import yaml

from unified_kg_rag.application.cli.conventions import print_json, usage_error
from unified_kg_rag.application.cli.provider_args import provider_changes
from unified_kg_rag.application.config import ConfigLoader
from unified_kg_rag.domain.models import Config
from unified_kg_rag.shared.exceptions import ConfigurationError, ErrorClass


def config_path_arg(value: str) -> str:
    """argparse ``type`` for ``--config-path``: the file must exist."""
    if not Path(value).is_file():
        raise argparse.ArgumentTypeError(f"configuration file not found: '{value}'")
    return value


@contextmanager
def exit_on_config_error() -> Iterator[None]:
    """Turn a bad configuration file met inside the block into a usage error.

    Wrap the ``get_config`` call: a missing file, invalid YAML or a failed
    validation prints one ``<prog>: error: ...`` line to stderr and exits 2
    (:func:`~unified_kg_rag.application.cli.conventions.usage_error`).
    """
    try:
        yield
    except (ConfigurationError, FileNotFoundError) as e:
        usage_error(e, error_class=ErrorClass.CONFIGURATION)


def check_writable(directory: Path) -> None:
    """Create ``directory`` and an unnamed file in it, before the model calls
    whose results a command saves there.

    Raises:
        ConfigurationError: It cannot be created or written.
    """
    try:
        directory.mkdir(parents=True, exist_ok=True)
        tempfile.TemporaryFile(dir=directory).close()
    except OSError as e:
        raise ConfigurationError(f"cannot write to '{directory}': {e.strerror}") from e


def add_config_arguments(
    parser: argparse.ArgumentParser | argparse._ArgumentGroup,
    help_text: str = (
        "Configuration YAML file (without one: the built-in defaults and the "
        "UKR__ environment variables)"
    ),
) -> None:
    """Add ``--config-path`` and ``--allow-unknown-keys``."""
    parser.add_argument(
        "--config-path",
        type=config_path_arg,
        default=None,
        help=f"{help_text}; a missing file is a usage error",
    )
    parser.add_argument(
        "--allow-unknown-keys",
        action="store_true",
        help=(
            "Ignore config keys (and UKR__ environment variables) the "
            "configuration does not define, with a warning each, instead of "
            "failing: the load fails on one by default, since a misspelled key "
            "would leave its setting at the default. A renamed key fails with "
            "the flag too, naming the key to set"
        ),
    )


def load_cli_config(args: argparse.Namespace) -> Config:
    """The configuration ``args`` names (``--config-path``,
    ``--allow-unknown-keys``) under its provider flags; call it inside
    :func:`exit_on_config_error`.

    The plugins are loaded first (``application.plugins``), so a kind or a
    format a plugin registers is known to every step of the run.
    """
    # Imported here: --help and a refused command line do not need it.
    from unified_kg_rag.application.plugins import load_plugins

    load_plugins()

    path = getattr(args, "config_path", None)
    loader = ConfigLoader(
        Path(path) if path else None,
        allow_unknown_keys=getattr(args, "allow_unknown_keys", False),
        flags=provider_changes(args),
    )
    config = loader.load_config()
    if getattr(args, "show_config", False):
        show_config(config, args, loader.file_data)
    return config


def show_config(
    config: Config, args: argparse.Namespace, file_data: dict[str, Any]
) -> NoReturn:
    """Print ``config`` as ``--show-config`` asks (with ``--origin``, each
    setting a layer sets or that is not at its default, with its origin:
    ``application.config.config_origins``) and exit 0. JSON under
    ``--output-format json``, else YAML or one line per setting. Secrets
    are masked. The JSON document is the CLIs' one shape (``print_json``:
    ``version``, then the settings, ``status`` and ``exit_code``)."""
    from unified_kg_rag.application.cli.console.settings_api import masked
    from unified_kg_rag.application.config import config_origins

    as_json = getattr(args, "output_format", None) == "json"
    if getattr(args, "origin", False):
        settings = config_origins(
            config,
            file_data=file_data,
            config_path=getattr(args, "config_path", None),
            flag_keys=provider_changes(args),
        )
        shown = masked(_nested(settings))
        rows = [(key, _at(shown, key), origin) for key, _, origin in settings]
        if as_json:
            print_json(
                {
                    "settings": [
                        {"key": key, "value": value, "origin": origin}
                        for key, value, origin in rows
                    ]
                }
            )
        else:
            for key, value, origin in rows:
                print(f"{key} = {json.dumps(value, ensure_ascii=False)}  ({origin})")
    else:
        effective = masked(config.model_dump(mode="json"))
        if as_json:
            print_json({"config": effective})
        else:
            print(
                yaml.safe_dump(effective, allow_unicode=True, sort_keys=False), end=""
            )
    sys.exit(0)


def _nested(settings: list[tuple[str, Any, str]]) -> dict[str, Any]:
    """The dotted ``settings`` as nested mappings (what ``masked`` reads)."""
    tree: dict[str, Any] = {}
    for key, value, _ in settings:
        *parents, name = key.split(".")
        node = tree
        for part in parents:
            node = node.setdefault(part, {})
        node[name] = value
    return tree


def _at(tree: dict[str, Any], key: str) -> Any:
    node: Any = tree
    for part in key.split("."):
        node = node[part]
    return node
