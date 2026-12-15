# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Every YAML configuration example in the docs loads.

A fenced ``yaml`` block of the docs or the README whose top-level keys are
``Config`` sections is a configuration fragment a reader copies: it must
validate as written, so a renamed or moved key fails here instead of in the
reader's run. Other YAML (a CI workflow, a dataset, a compose file) is left
out by its keys.
"""

from __future__ import annotations

import re
import textwrap
from pathlib import Path

import pytest
import yaml

from unified_kg_rag.domain.models import Config

pytestmark = pytest.mark.unit

_ROOT = Path(__file__).resolve().parents[2]
# A fence at any indent (one in a list item too), closed at the same indent.
_FENCE = re.compile(r"^([ \t]*)```ya?ml[^\n]*\n(.*?)^\1```", re.M | re.S)


def _pages() -> list[Path]:
    return sorted([*_ROOT.glob("README*.md"), *(_ROOT / "docs").rglob("*.md")])


def _examples() -> list[tuple[str, int, dict]]:
    """``(page, line, block)`` of every configuration fragment."""
    sections = set(Config.model_fields)
    found = []
    for page in _pages():
        text = page.read_text(encoding="utf-8")
        for match in _FENCE.finditer(text):
            try:
                block = yaml.safe_load(textwrap.dedent(match.group(2)))
            except yaml.YAMLError:
                continue
            if isinstance(block, dict) and block and set(block) <= sections:
                line = text.count("\n", 0, match.start()) + 1
                found.append((str(page.relative_to(_ROOT)), line, block))
    return found


_EXAMPLES = _examples()


def test_the_docs_hold_configuration_examples() -> None:
    # The scan finds them (a fence or key rule that drifts finds none).
    assert len(_EXAMPLES) >= 40


@pytest.mark.parametrize(
    "block", [b for _, _, b in _EXAMPLES], ids=[f"{p}:{n}" for p, n, _ in _EXAMPLES]
)
def test_a_configuration_example_loads_as_written(block: dict) -> None:
    Config.model_validate(block)
