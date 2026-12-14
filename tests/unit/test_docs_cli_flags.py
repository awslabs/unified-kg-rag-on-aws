# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""The command lines the docs and the agent skill show use real flags.

Every ``run-*`` and ``prepare-benchmark`` command line in the guides, the
READMEs, CONTRIBUTING.md and ``skills/*/SKILL.md`` names only flags the
command's parser (the one ``scripts/gen_cli_reference.py`` documents)
takes, so a removed or renamed flag fails here instead of in a reader's
shell. The skill's JSON keys are checked against the references it points
an agent to.
"""

from __future__ import annotations

import argparse
import importlib.util
import re
from functools import cache
from pathlib import Path

import pytest

pytestmark = pytest.mark.unit

REPO_ROOT = Path(__file__).resolve().parents[2]
SKILLS = sorted((REPO_ROOT / "skills").glob("*/SKILL.md"))
# Generated from the parsers (cli.md) or the config fields
# (configuration.md, whose prose names flags of several commands at once).
_GENERATED = {"docs/reference/cli.md", "docs/reference/configuration.md"}
_COMMAND = re.compile(
    r"(?<![\w/-])(run-ingestion|run-rag|run-eval|run-visualization|run-describe"
    r"|run-prompt-tuning|prepare-benchmark|run-mcp-server|run-console)\b([^\n`|]*)"
)
_FLAG = re.compile(r"(?<![\w-])(--[a-z][a-z0-9-]*)")


@cache
def _known_flags() -> dict[str, frozenset[str]]:
    spec = importlib.util.spec_from_file_location(
        "gen_cli_reference", REPO_ROOT / "scripts" / "gen_cli_reference.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    def flags(parser: argparse.ArgumentParser) -> set[str]:
        found: set[str] = set()
        for action in parser._actions:
            found |= set(action.option_strings)
            if isinstance(action, argparse._SubParsersAction):
                for sub in action.choices.values():
                    found |= flags(sub)
        return found

    return {
        command: frozenset(flags(parser))
        for command, parser in module.build_parsers().items()
    }


def unknown_flags(path: Path, root: Path = REPO_ROOT) -> list[str]:
    """The ``command --flag`` mentions in ``path`` whose flag the command
    does not take, as ``path:line: command --flag`` (``path`` relative to
    ``root``)."""
    known = _known_flags()
    # A shell line continued with a backslash is one command line.
    text = re.sub(r"\\\n\s*", " ", path.read_text(encoding="utf-8"))
    found = []
    for match in _COMMAND.finditer(text):
        command, rest = match.groups()
        for flag in _FLAG.findall(rest):
            if flag not in known[command]:
                line = text[: match.start()].count("\n") + 1
                found.append(f"{path.relative_to(root)}:{line}: {command} {flag}")
    return found


def _pages() -> list[Path]:
    pages = [
        *REPO_ROOT.glob("docs/**/*.md"),
        *REPO_ROOT.glob("README*.md"),
        REPO_ROOT / "CONTRIBUTING.md",
        *SKILLS,
    ]
    return sorted(
        page
        for page in pages
        if page.relative_to(REPO_ROOT).as_posix() not in _GENERATED
    )


def test_there_is_an_agent_skill() -> None:
    assert SKILLS


def test_every_command_line_names_real_flags() -> None:
    unknown = [found for page in _pages() for found in unknown_flags(page)]
    assert not unknown, "\n".join(unknown)


def test_a_flag_no_parser_takes_is_found(tmp_path: Path) -> None:
    # The check itself: a removed flag in a skill's command fails.
    page = tmp_path / "SKILL.md"
    page.write_text("```bash\nrun-rag --query q \\\n  --no-such-flag\n```\n")
    assert unknown_flags(page, tmp_path) == ["SKILL.md:2: run-rag --no-such-flag"]


@pytest.mark.parametrize("skill", SKILLS, ids=lambda p: p.parent.name)
def test_the_skill_names_only_documented_json_keys(skill: Path) -> None:
    # Every key the skill tells an agent to read is in the references it
    # points to: the CLI JSON document, the MCP tools, the CLI flags.
    references = "".join(
        (REPO_ROOT / "docs" / page).read_text(encoding="utf-8")
        for page in ("reference/exit-codes-and-json.md", "guides/mcp.md")
    )
    documented = set(re.findall(r"`([a-z_][a-z0-9_.]*)", references))
    documented |= {part for name in documented for part in name.split(".") if part}
    named = set(re.findall(r"`([a-z_]+(?:\.[a-z_]+)*)`", skill.read_text()))
    keys = {name for name in named if "_" in name or "." in name}
    missing = sorted(key for key in keys if not set(key.split(".")) <= documented)
    assert not missing, missing
