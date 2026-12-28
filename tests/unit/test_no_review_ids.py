# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""No tracked file cites a private review finding by its id.

The maintainers' review rounds name their findings by round and lens (a
round letter pair and number, then ``L<lens>-<n>``, or the lens id alone in
parentheses; an ``R`` or ``r``, the round, its lens and the number in one
word; the end-to-end campaign's ``e2e-<area>-<n>``; the final review's
``fr-...`` or ``<letter>-<n>``; the improvement program's ``A<group>-<n>``;
the architecture program's; a wave's review findings), and their decisions
by letter and number (``D<n>``, ``E<n>``). Those notes are not part of the
repository, so such an id explains nothing to a reader: a test says what
behaviour it pins, or cites the pull request (``#1277``).
"""

from __future__ import annotations

import re
import shutil
import subprocess  # nosec B404 - runs git on a fixed argv
from pathlib import Path

import pytest

pytestmark = pytest.mark.unit

REPO_ROOT = Path(__file__).resolve().parents[2]

# A review round's finding ("lp" or "av", the round, " L", lens and number,
# or a lens and number in parentheses; "R" or "r", a second letter or none,
# the round, a lens or none, "-" and a number), the end-to-end campaign's
# ("e2e-", an area, a number), the final review's ("fr" then "-final", or
# "-B" and a batch and number; a letter "-" number after its name, or as a
# label before ":" or ")"), the improvement program's ("imp A", a group and
# number; without "imp", as such a label), the architecture program's
# ("ARCH", one or two letters and a number), a wave review's ("W", the wave,
# " review" or " verification") and a maintainer decision ("decision" and
# "D" or "E" with its number, also across a comment's line break, or the
# bare id in parentheses, last of a list or alone; of two digits at most:
# a linter's rule codes have three).
REVIEW_ID = re.compile(
    r"\b(?:lp|av)[0-9]+ L[0-9]+-[0-9]+"
    r"|\(L[0-9]+-[0-9]+\)"
    r"|(?<![\w-])[Rr][A-Z]?[0-9]+[A-Za-z0-9]*-[0-9]+\b"
    r"|\be2e-(?:rv|l[0-9]|p[0-9]|q|v)-[0-9]+\b"
    r"|\bfr-(?:final\b|B[0-9]+-[0-9]+)"
    r"|\b[Ff]inal review [A-Z]-?[0-9]+\b"
    r"|(?<![\w-])[A-G]-[0-9]{1,2}(?=[:)])"
    r"|\bimp A[0-9]+-[0-9]+\b"
    r"|(?<![\w-])A[0-9]+-[0-9]+(?=[:)])"
    r"|\bARCH [A-Z]{1,2}-?[0-9]+\b"
    r"|\bW[0-9]+ (?:review|verification)\b"
    r"|\bdecision(?:\s+(?:#+|//+|\*+))*\s+[DE][0-9]+\b"
    r"|\((?:[^()\n]*, )?[DE][0-9]{1,2}\)"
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
        ("(" + "L7" + "-3)", True),
        ("# " + "imp" + " A2" + "-6: two conditions", True),
        ("# " + "A1" + "-1: the depth counts", True),
        ("repeats (" + "imp" + "\n" + "A8" + "-5).", True),
        ("Regression (" + "W1" + " review L1): a stop", True),
        ("stdout (" + "maintainer decision" + " D5).", True),
        ("a failed read (decision\n    # " + "D1) read", True),
        ("the result's (" + "D5)", True),
        ("(" + "W2" + " review S1, " + "E9)", True),
        ("(" + "W1" + " verification, low 2)", True),
        ("// Regression (" + "R4C" + "-5): links", True),
        ("# " + "r8diff" + "-6: a community", True),
        ("(" + "RV4" + "-11)", True),
        ("# " + "R16V" + "-1: a commit", True),
        ("is. " + "r13e2e" + "-1: the refresh", True),
        ("# " + "Final review" + " D" + "-1, a finished id", True),
        ("# " + "B" + "-1: deleting a.txt", True),
        ("the shutdown (" + "D" + "-7).", True),
        ("202 tokens (" + "ARCH" + " CD-4)", True),
        ("(" + "ARCH" + " E13)", True),
        ('namespace: "e2e-other"', False),
        ('id: "e2e-kestrel-depot"', False),
        ("fixed in #1277", False),
        ("an L1 cache, a D1 instance, level (L1)", False),
        ("MIT-0, -L1-2, E2E tests (E2E)", False),
        ("NVIDIA A10-24 GB, A100-80GB", False),
        ("a decision tree D3", False),
        ("# a long line (E501), a docstring (D205)", False),
        ("UTF-8: a name, COVID-19: a case, SHA-256)", False),
        ('("A-1", "Plan B-1 applies"), n-1 attempts', False),
        ("an r5.large node, report-1: kept, us-r1-2", False),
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
        # The whole text: a decision's id may follow a comment's line break.
        for match in REVIEW_ID.finditer(text):
            found.append(f"{name}:{text.count(chr(10), 0, match.start()) + 1}")
    assert found == [], f"private review ids (say what the case pins): {found}"
