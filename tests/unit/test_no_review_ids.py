# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""No tracked file cites a private review finding by its id.

The maintainers' review rounds name their findings by round and lens (a
round letter pair and number, then ``L<lens>-<n>``; the end-to-end
campaign's ``e2e-<area>-<n>``; the final review's ``fr-...``). Those notes
are not part of the repository, so such an id explains nothing to a reader:
a test says what behaviour it pins, or cites the pull request (``#1277``).
"""

from __future__ import annotations

import re
import shutil
import subprocess  # nosec B404 - runs git on a fixed argv
from pathlib import Path

import pytest

pytestmark = pytest.mark.unit

REPO_ROOT = Path(__file__).resolve().parents[2]

# A review round's finding ("lp" or "av", the round, " L", lens and number),
# the end-to-end campaign's ("e2e-", an area, a number) and the final
# review's ("fr" then "-final", or "-B" and a batch and number).
REVIEW_ID = re.compile(
    r"\b(?:lp|av)[0-9]+ L[0-9]+-[0-9]+"
    r"|\be2e-(?:rv|l[0-9]|p[0-9]|q|v)-[0-9]+\b"
    r"|\bfr-(?:final\b|B[0-9]+-[0-9]+)"
)


# Spelled in parts, so this file holds none itself.
@pytest.mark.parametrize(
    ("text", "found"),
    [
        ("# " + "lp2" + " L8-4: a search failed", True),
        ("(" + "av1" + " L5-3; ADR-0007)", True),
        ("Regression (" + "e2e" + "-rv-4): a long name", True),
        ("(" + "fr" + "-final B1-4)", True),
        ("(" + "fr" + "-B2-1)", True),
        ('namespace: "e2e-other"', False),
        ('id: "e2e-kestrel-depot"', False),
        ("fixed in #1277", False),
    ],
)
def test_the_pattern_reads_review_ids_only(text: str, found: bool) -> None:
    assert bool(REVIEW_ID.search(text)) is found


@pytest.mark.skipif(
    shutil.which("git") is None or not (REPO_ROOT / ".git").exists(),
    reason="needs a git checkout",
)
def test_no_tracked_file_cites_a_review_id() -> None:
    tracked = subprocess.run(  # nosec B603 B607 - fixed argv
        ["git", "ls-files", "-z"],
        cwd=REPO_ROOT,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.split("\0")
    assert len(tracked) > 100
    found = []
    for name in filter(None, tracked):
        try:
            text = (REPO_ROOT / name).read_text(encoding="utf-8")
        except (FileNotFoundError, IsADirectoryError, UnicodeDecodeError):
            continue  # deleted in the work tree, a submodule, or binary
        for number, line in enumerate(text.splitlines(), start=1):
            if REVIEW_ID.search(line):
                found.append(f"{name}:{number}")
    assert found == [], f"private review ids (say what the case pins): {found}"
