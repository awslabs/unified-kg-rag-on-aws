# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Every setting a string of the package or a console page names exists.

An error, a hint or a field description names the setting to change by its
config key. One that names none (``aws.bedrock_region``, the Python property,
for ``aws.bedrock.region_name``) sends its reader to a key the config refuses
as unknown.
"""

from __future__ import annotations

import ast
import json
import re
from collections.abc import Iterator
from pathlib import Path

import pytest
from pydantic import BaseModel

import unified_kg_rag
from unified_kg_rag.application.config import _is_mapping
from unified_kg_rag.domain.models import Config
from unified_kg_rag.domain.models.config._migration import nested_model

pytestmark = pytest.mark.unit

_PACKAGE = Path(unified_kg_rag.__file__).parent
_CONSOLE = Path(__file__).parents[2] / "console/web/src"
_NAME = re.compile(rf"(?<![\w./-])(?:{'|'.join(Config.model_fields)})(?:\.\w+)+")

# Files whose dotted strings are other names.
_OTHER_NAMES = {
    "domain/models/config/_migration.py",  # the keys of earlier versions
    "shared/genai.py",  # span attributes
}
_NO_SETTINGS = {
    "aws.bedrock.default_max_output_tokens",  # recorded under its old path
    "aws.bedrock.guardrail.enabled",  # recorded, derived from the guardrail's id
    "graph.graphml",  # a file in an example
    "mcp.tool.name",  # a span attribute
}


def _keys(model: type[BaseModel], prefix: str = "") -> Iterator[tuple[str, bool]]:
    """Each section and setting under ``model``, and whether it is a mapping
    (whose keys are the user's)."""
    for name, field in model.model_fields.items():
        yield f"{prefix}{name}", _is_mapping(field.annotation)
        if (nested := nested_model(field.annotation)) is not None:
            yield from _keys(nested, f"{prefix}{name}.")


_KEYS = dict(_keys(Config))


def _exists(name: str) -> bool:
    """Whether ``name`` is a key, a mapping's entry, or the start of keys
    written ``search.query_max_*`` (or before an f-string's hole)."""
    if name.endswith("_"):
        return any(key.startswith(name) for key in _KEYS)
    parents = [name[: dot.start()] for dot in re.finditer(r"\.", name)]
    return name in _KEYS or any(_KEYS.get(parent, False) for parent in parents)


def _strings(tree: ast.AST) -> Iterator[ast.Constant]:
    """The string literals of ``tree``, its docstrings apart."""
    docstrings = {
        id(node.body[0].value)
        for node in ast.walk(tree)
        if isinstance(
            node, ast.Module | ast.ClassDef | ast.FunctionDef | ast.AsyncFunctionDef
        )
        and node.body
        and isinstance(node.body[0], ast.Expr)
    }
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            if id(node) not in docstrings:
                yield node


def test_every_setting_a_string_names_exists() -> None:
    named = {
        (path.relative_to(_PACKAGE).as_posix(), string.lineno, name)
        for path in _PACKAGE.rglob("*.py")
        for string in _strings(ast.parse(path.read_text(encoding="utf-8")))
        for name in _NAME.findall(string.value)
    }
    # The extraction itself: an empty set would pass the check below.
    assert len(named) > 500
    unknown = [
        f"{path}:{line} names '{name}'"
        for path, line, name in sorted(named)
        if path not in _OTHER_NAMES and name not in _NO_SETTINGS and not _exists(name)
    ]
    assert not unknown, "no such setting:\n" + "\n".join(unknown)


def test_every_setting_the_console_names_exists() -> None:
    # What its pages show: the English catalog, and the examples in the boxes.
    catalog = json.loads((_CONSOLE / "i18n/locales/en.json").read_text("utf-8"))
    examples = [
        example
        for page in _CONSOLE.rglob("*.tsx")
        for example in re.findall(r'placeholder="([^"]*)"', page.read_text("utf-8"))
    ]
    named = {
        name for text in [*catalog.values(), *examples] for name in _NAME.findall(text)
    }
    assert len(named) > 5
    unknown = sorted(n for n in named if n not in _NO_SETTINGS and not _exists(n))
    assert not unknown, f"no such setting: {unknown}"
