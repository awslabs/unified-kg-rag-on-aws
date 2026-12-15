# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""The fidelity record names every deliberate deviation of a ported method.

The deviation tables of the retrieval design pages (MS GraphRAG §6.1.2,
LightRAG §6.2.1, HippoRAG 2 §6.4, RAPTOR §6.5) and the ``deviation`` evidence
tags of the configuration are two records of one fact: a setting that
departs from the original's value. Each tagged setting of a ported method's
section is named in a table row, and each setting a row names exists.
"""

from __future__ import annotations

import re
import typing
from pathlib import Path

import pytest
from pydantic import BaseModel

from unified_kg_rag.domain.models import Config

pytestmark = pytest.mark.unit

_ROOT = Path(__file__).resolve().parents[2]
_PAGES = (
    _ROOT / "docs/design/retrieval-graphrag-lightrag.md",
    _ROOT / "docs/design/retrieval-hipporag-raptor.md",
)
# The sections of the configuration the four ported methods read.
_PORTED = ("search.", "indexing.summary_tree.", "graph.community_detection.")
# A section's fidelity table starts after this heading text.
_TABLES = (
    "#### 6.1.2 Fidelity to MS GraphRAG",
    "#### 6.2.1 Fidelity to LightRAG",
    "**Fidelity to HippoRAG 2.**",
    "**Fidelity against the original**",
)


def _fields(model: type[BaseModel], prefix: str = "") -> dict[str, dict]:
    found: dict[str, dict] = {}
    for name, field in model.model_fields.items():
        path = f"{prefix}{name}"
        extra = field.json_schema_extra
        found[path] = extra if isinstance(extra, dict) else {}
        for kind in (field.annotation, *typing.get_args(field.annotation)):
            if isinstance(kind, type) and issubclass(kind, BaseModel):
                found.update(_fields(kind, path + "."))
    return found


def _rows() -> list[str]:
    """Every row of the four fidelity tables (the first table after each
    heading)."""
    rows: list[str] = []
    for page in _PAGES:
        lines = page.read_text(encoding="utf-8").splitlines()
        for heading in _TABLES:
            starts = [i for i, line in enumerate(lines) if line.startswith(heading)]
            if not starts:
                continue
            (start,) = starts
            table = False
            for line in lines[start + 1 :]:
                if line.startswith("|"):
                    table = True
                    if not set(line) <= set("|-: "):
                        rows.append(line)
                elif table:
                    break
    return rows


def test_every_fidelity_table_is_found() -> None:
    texts = "\n".join(p.read_text(encoding="utf-8") for p in _PAGES)
    assert all(heading in texts for heading in _TABLES)
    assert len(_rows()) > 50


def test_every_deviation_tag_of_a_ported_method_has_a_table_row() -> None:
    fields = _fields(Config)
    record = "\n".join(_rows())
    named = set(re.findall(r"`([a-z_][a-z0-9_.]*)`", record))
    missing = [
        path
        for path, extra in fields.items()
        if extra.get("evidence") == "deviation"
        and path.startswith(_PORTED)
        and path not in named
        and path.rsplit(".", 1)[-1] not in named
    ]
    assert not missing, f"deviation-tagged settings no fidelity row names: {missing}"


def test_every_setting_a_row_names_exists() -> None:
    fields = _fields(Config)
    leaves = {path.rsplit(".", 1)[-1] for path in fields}
    record = "\n".join(_rows())
    unknown = [
        name
        for name in re.findall(
            r"`((?:search|indexing|graph|processing)\.[a-z0-9_.]+)`", record
        )
        if name not in fields and name.rsplit(".", 1)[-1] not in leaves
    ]
    assert not unknown, f"fidelity rows name settings that do not exist: {unknown}"
