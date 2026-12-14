# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""docs/reference/python-api.md is generated from the package's exports.

It lists every public name with its kind, defining module and summary; this
test fails when an export changed without the file being regenerated.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

import unified_kg_rag

pytestmark = pytest.mark.unit

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT = REPO_ROOT / "scripts" / "gen_api_reference.py"


def _generator():
    spec = importlib.util.spec_from_file_location("gen_api_reference", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_api_reference_is_up_to_date() -> None:
    generator = _generator()
    committed = generator.OUTPUT.read_text(encoding="utf-8")
    assert (
        committed == generator.render()
    ), "docs/reference/python-api.md is out of date: run `uv run python scripts/gen_api_reference.py`"


def test_every_export_is_documented_once_with_its_defining_module() -> None:
    # Regression (imp A10-4): 14 exported names were named on no doc page.
    text = _generator().render()
    for name in unified_kg_rag.__all__:
        if name == "__version__":
            continue
        rows = [line for line in text.splitlines() if line.startswith(f"| `{name}` |")]
        assert len(rows) == 1, name
        assert "| — |" not in rows[0], f"{name}: its definition was not found"


def test_the_start_here_names_are_exported() -> None:
    assert set(_generator().START_HERE) <= set(unified_kg_rag.__all__)
