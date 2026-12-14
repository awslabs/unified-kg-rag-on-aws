# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""``<cli> --version`` answers before the CLI's imports.

Importing a CLI module took 0.6-1.4 s (LangChain, the model and store SDKs,
networkx) for a version string the package root has. The entry point now
prints it first, as the parser's ``--version`` would.
"""

from __future__ import annotations

import importlib.util
import subprocess
import sys
from importlib.metadata import entry_points
from pathlib import Path

import pytest

from unified_kg_rag import __version__
from unified_kg_rag.application.cli import launch

pytestmark = pytest.mark.unit

REPO_ROOT = Path(__file__).resolve().parents[2]
_SCRIPTS = {
    script.name: script.value.rpartition(":")[2]
    for script in entry_points(group="console_scripts")
    if script.value.startswith("unified_kg_rag.application.cli.launch:")
}


def _parser_version(command: str) -> str:
    """What the command's own parser prints for ``--version``."""
    spec = importlib.util.spec_from_file_location(
        "gen_cli_reference", REPO_ROOT / "scripts" / "gen_cli_reference.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    parser = module.build_parsers()[command]
    with pytest.raises(SystemExit) as stopped:
        parser.parse_args(["--version"])
    assert stopped.value.code == 0
    return parser.prog


@pytest.mark.parametrize("command", sorted(_SCRIPTS))
def test_version_prints_what_the_parser_prints(
    command: str, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    prog = _parser_version(command)
    expected = capsys.readouterr().out
    assert expected == f"{prog} {__version__}\n"
    monkeypatch.setattr(sys, "argv", [f"/venv/bin/{command}", "--version"])
    with pytest.raises(SystemExit) as stopped:
        getattr(launch, _SCRIPTS[command])()
    assert stopped.value.code == 0
    assert capsys.readouterr().out == expected


@pytest.mark.parametrize("command", ["run-rag", "run-mcp-server"])
def test_version_imports_no_cli_module(command: str) -> None:
    # Regression (imp A10-10): --version imported the whole CLI first.
    code = (
        "import sys\n"
        f"sys.argv = [{command!r}, '--version']\n"
        "from unified_kg_rag.application.cli import launch\n"
        "try:\n"
        f"    launch.{_SCRIPTS[command]}()\n"
        "except SystemExit:\n"
        "    pass\n"
        "loaded = [m for m in sys.modules if m.startswith('unified_kg_rag.application.cli.')"
        " and m != 'unified_kg_rag.application.cli.launch']\n"
        "print(sorted(loaded), 'langchain_core' in sys.modules)\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    )
    assert result.stdout.splitlines()[-1] == "[] False"
