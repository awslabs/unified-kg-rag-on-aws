# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""The CHANGELOG.md section being released, which the changelog tests read.

Between releases that is ``[Unreleased]``: its entries are the changelog.d/
fragments, which :func:`read` renders into it as ``towncrier build`` will
(the file itself keeps the heading and towncrier's start marker only). A
release cut (``towncrier build --version X.Y.Z``) writes them as
``## [X.Y.Z] - date`` under the marker, so from the cut until the first
fragment of the next cycle it is the newest version section: the one the
tag publishes.
"""

from __future__ import annotations

import importlib.util
import re
from functools import cache
from pathlib import Path
from types import ModuleType

REPO_ROOT = Path(__file__).resolve().parents[2]
UNRELEASED = "Unreleased"
_HEADING = re.compile(r"^## \[(?P<name>[^\]]+)\]", re.M)
# A section ends at the next version heading or at the link references.
_END = re.compile(r"^(?:## \[|\[[^\]]+\]:\s)", re.M)


def section(text: str, name: str) -> str:
    """The ``## [name]`` section of ``text``, its heading included."""
    match = re.search(rf"^## \[{re.escape(name)}\]", text, re.M)
    if match is None:
        raise ValueError(f"CHANGELOG.md has no `## [{name}]` section")
    start = match.start()
    end = _END.search(text, match.end())
    return text[start : end.start()] if end else text[start:]


def released_name(text: str) -> str:
    """``Unreleased`` while that section holds an entry, else the newest
    version heading's (the release just cut)."""
    unreleased = section(text, UNRELEASED)
    if unreleased.partition("\n")[2].strip():
        return UNRELEASED
    versions = [m["name"] for m in _HEADING.finditer(text) if m["name"] != UNRELEASED]
    if not versions:
        raise ValueError("CHANGELOG.md has an empty [Unreleased] and no release")
    return versions[0]


@cache
def compiler() -> ModuleType:
    """``scripts/compile_changelog.py``, which renders the fragments."""
    spec = importlib.util.spec_from_file_location(
        "compile_changelog", REPO_ROOT / "scripts" / "compile_changelog.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def read(root: Path = REPO_ROOT) -> str:
    """CHANGELOG.md with the changelog.d fragments rendered into
    ``[Unreleased]``: what the changelog tests check and the release reads."""
    text: str = compiler().read(root)
    return text
