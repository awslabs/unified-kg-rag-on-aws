# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""docs/reference/configuration.md is generated from the configuration models.

The reference lists every key with its type, default and description; this test
fails when a config field changed without the file being regenerated.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

pytestmark = pytest.mark.unit

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT = REPO_ROOT / "scripts" / "gen_config_reference.py"


def _generator():
    spec = importlib.util.spec_from_file_location("gen_config_reference", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_configuration_reference_is_up_to_date() -> None:
    generator = _generator()
    committed = generator.OUTPUT.read_text(encoding="utf-8")
    assert committed == generator.render(), (
        "docs/reference/configuration.md is out of date: run "
        "`uv run python scripts/gen_config_reference.py`"
    )


def test_reference_lists_every_config_leaf() -> None:
    from pydantic import BaseModel

    from unified_kg_rag.domain.models.config import Config

    generator = _generator()
    text = generator.render()

    def leaves(cls: type[BaseModel]):
        for name, info in cls.model_fields.items():
            sub = generator._model_in(info.annotation)
            if sub is None:
                yield name
                # The fields of a list's or a mapping's models
                # (models.prices.<key>) are rows of their own section.
                for nested in (
                    generator._item_model(info.annotation),
                    generator._value_model(info.annotation),
                ):
                    if nested is not None:
                        yield from leaves(nested)
            else:
                yield from leaves(sub)

    for name in leaves(Config):
        assert f"| `{name}` |" in text, name


def test_reference_lists_every_moved_and_removed_key() -> None:
    from unified_kg_rag.domain.models.config import (
        DEPRECATED_KEYS,
        MOVED_KEY_NOTES,
        MOVED_KEYS,
        REMOVED_KEYS,
        deprecated_targets,
    )

    text = _generator().render()
    moved = text.split("## Moved keys", 1)[1].split("## Deprecated keys", 1)[0]
    deprecated = text.split("## Deprecated keys", 1)[1].split("## Removed keys", 1)[0]
    removed = text.split("## Removed keys", 1)[1]
    for old, new in MOVED_KEYS.items():
        assert f"| `{old}` | `{new}` |" in moved, old
    for old, note in MOVED_KEY_NOTES.items():
        assert old in MOVED_KEYS
        assert f"- `{old}`: {note}." in moved, old
    for old in DEPRECATED_KEYS:
        cell = ", ".join(f"`{key}`" for key in deprecated_targets(old))
        assert f"| `{old}` | {cell} |" in deprecated, old
    for old in REMOVED_KEYS:
        assert f"| `{old}` |" in removed, old


def test_the_contents_list_every_section() -> None:
    text = _generator().render()
    contents, body = text.split("## Contents", 1)[1].split("\n## ", 1)
    sections = [line.split("\n", 1)[0] for line in ("## " + body).split("\n## ")]
    listed = [line for line in contents.splitlines() if line.startswith("- [")]
    assert len(listed) == len(sections)
    for heading, entry in zip(sections, listed, strict=True):
        assert entry.startswith(f"- [{heading.removeprefix('## ')}]"), (heading, entry)


def test_the_essentials_page_is_up_to_date() -> None:
    generator = _generator()
    committed = generator.ESSENTIALS_OUTPUT.read_text(encoding="utf-8")
    assert committed == generator.render_essentials(), (
        "docs/reference/configuration-essentials.md is out of date: run "
        "`uv run python scripts/gen_config_reference.py`"
    )


def _template_and_table_keys() -> tuple[set[str], set[str]]:
    """The leaf keys config-template.yaml shows (commented ones too) and
    those the configure guide's "Settings most runs change" table names."""
    import re

    from tests.fixtures.config_template import nested_model, uncommented_template
    from unified_kg_rag.domain.models.config import Config

    def leaves(tree: dict, model: type | None, prefix: str = "") -> set[str]:
        found: set[str] = set()
        for key, value in tree.items():
            field = model.model_fields.get(key) if model is not None else None
            sub = nested_model(field.annotation) if field is not None else None
            if isinstance(value, dict) and sub is not None:
                found |= leaves(value, sub, f"{prefix}{key}.")
            else:
                found.add(f"{prefix}{key}")
        return found

    guide = (REPO_ROOT / "docs" / "guides" / "configure.md").read_text(encoding="utf-8")
    table = guide.split("## Settings most runs change", 1)[1].split("\n## ", 1)[0]
    named = {
        key
        for line in table.splitlines()
        if line.startswith("| `")
        for key in re.findall(r"`([a-z_.]+)`", line.split("|")[1])
    }
    return leaves(uncommented_template(), Config), named


def test_the_essential_tier_is_the_template_and_the_guide_table() -> None:
    # The tag cannot drift: a key the template shows or the table names is
    # tagged, and a tagged key is one of them.
    template, table = _template_and_table_keys()
    tagged = {path for path, _ in _generator().essential_paths()}
    assert template <= tagged, sorted(template - tagged)
    assert tagged == template | table, sorted(tagged ^ (template | table))
