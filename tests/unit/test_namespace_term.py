# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""One name, ``--namespace``, on every CLI that reads or writes one.

The flag it had (``--suffix``) is a usage error naming it; the other names a
namespace had are in ``test_renamed_names.py``.
"""

from __future__ import annotations

import argparse

import pytest

from tests.unit.test_cli_conventions import ALL_PARSERS

pytestmark = pytest.mark.unit

# The CLIs that read or write a namespace (the others touch no index).
NAMESPACE_CLIS = {
    "run-ingestion",
    "run-rag",
    "run-eval",
    "run-visualization",
    "run-describe",
    "run-mcp-server",
    "run-console",
}
# Each CLI's other required flags.
_REQUIRED = {"run-rag": ["--query", "q"], "run-eval": ["--data-path", "eval.json"]}


def _parse(cli: str, *flags: str) -> argparse.Namespace:
    return ALL_PARSERS[cli]().parse_args([*_REQUIRED.get(cli, []), *flags])


def _flags(parser: argparse.ArgumentParser) -> set[str]:
    return {o for a in parser._actions for o in a.option_strings}


def test_the_clis_that_take_a_namespace_take_it_as_namespace() -> None:
    # A new CLI that names a namespace takes --namespace.
    taking = {
        name for name, build in ALL_PARSERS.items() if "--namespace" in _flags(build())
    }
    assert taking == NAMESPACE_CLIS


@pytest.mark.parametrize("cli", sorted(NAMESPACE_CLIS))
def test_namespace_parses_and_the_old_flag_names_it(
    cli: str, capsys: pytest.CaptureFixture[str]
) -> None:
    assert _parse(cli, "--namespace", "tenant-a").namespace == "tenant-a"
    assert _parse(cli, "--namespace", "a", "--namespace", "a").namespace == "a"
    assert _parse(cli).namespace is None
    for old in (["--suffix", "tenant-a"], ["--suffix=tenant-a"], ["--suffix"]):
        with pytest.raises(SystemExit) as exc:
            _parse(cli, *old)
        assert exc.value.code == 2
        assert (
            "--suffix was removed: name the namespace with --namespace"
            in capsys.readouterr().err
        ), old
    assert "--suffix" not in ALL_PARSERS[cli]().format_help()


@pytest.mark.parametrize("cli", sorted(NAMESPACE_CLIS))
@pytest.mark.parametrize(
    "flags",
    [
        ["--namespace", "a", "--namespace", "b"],
        ["--namespace", "Bad"],
        ["--namespace", "a/b"],
        ["--namespace", "a,b"],
        ["--namespace", ""],
    ],
)
def test_conflicting_or_unsafe_namespaces_are_usage_errors(
    cli: str, flags: list[str], capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit) as exc:
        _parse(cli, *flags)
    assert exc.value.code == 2
