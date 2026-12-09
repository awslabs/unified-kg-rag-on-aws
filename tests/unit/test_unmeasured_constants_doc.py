# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Every unmeasured constant is named on the evidence page.

``tests/fixtures/numeric_constants.py`` files the numbers that shape what is
retrieved, extracted or answered without a run comparing values as
``UNMEASURED``. The page says a number that changes results is a
configuration field or one of those, so each must be named in its "Fixed
values in code" section, where a user tuning from the docs meets it.
"""

from __future__ import annotations

import re

import pytest

from tests.fixtures.docs_check import REPO_ROOT
from tests.fixtures.numeric_constants import ALLOWED, UNMEASURED

pytestmark = pytest.mark.unit

PAGE = REPO_ROOT / "docs" / "concepts" / "defaults-and-evidence.md"


def _section(text: str, heading: str) -> str:
    start = text.index(f"\n## {heading}\n")
    end = text.find("\n## ", start + 1)
    return text[start : end if end != -1 else len(text)]


def _named(key: str) -> str:
    """The name the page uses: a module constant's, or a class attribute's
    ``Class.NAME`` (a later attribute of a class the page named may be
    written bare, as the page lists them)."""
    return key.split(":", 1)[1].rsplit(".", 1)[-1]


def test_every_unmeasured_constant_is_named_on_the_page() -> None:
    section = _section(PAGE.read_text(encoding="utf-8"), "Fixed values in code")
    spans = set(re.findall(r"`([^`]+)`", section))
    names = {span.rsplit(".", 1)[-1] for span in spans}
    unmeasured = [key for key, reason in ALLOWED.items() if reason == UNMEASURED]
    assert unmeasured
    missing = sorted(key for key in unmeasured if _named(key) not in names)
    assert missing == [], missing
