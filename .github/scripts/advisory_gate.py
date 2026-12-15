# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Say whether a run's advisory scans gate (fail the job) or only report.

The advisory scans (pip-audit, npm audit, the Trivy image scans) read
databases that change without a commit: an advisory published against a
dependency already on ``main`` would fail every pull request until a fix
landed first. A finding therefore fails the job on a push to ``main``, a
scheduled or manual run, and a pull request that changes a dependency
input (:data:`DEPENDENCY_INPUTS`: what a new or bumped dependency, an
accepted advisory or the scan itself changes); on any other pull request it
is reported, not failed. The daily scheduled run of the workflows reports
an advisory against ``main`` within a day.

Writes ``gate=true`` or ``gate=false`` to ``$GITHUB_OUTPUT`` (stdout
without it). Reads ``EVENT_NAME`` and, for a pull request, ``BASE_SHA`` and
``HEAD_SHA``; a diff that cannot be read gates.

Usage::

    EVENT_NAME=pull_request BASE_SHA=... HEAD_SHA=... python advisory_gate.py
"""

from __future__ import annotations

import os
import subprocess  # nosec B404 - fixed git argv, no shell
import sys
from collections.abc import Iterable
from pathlib import Path

# Paths (a trailing "/" names a directory) a change to which gates.
DEPENDENCY_INPUTS = (
    "pyproject.toml",
    "uv.lock",
    "docker/",
    "console/web/package.json",
    "console/web/package-lock.json",
    ".github/pip-audit-accepted.txt",
    ".github/npm-audit-accepted.txt",
    ".trivyignore.yaml",
    # How the scans run.
    ".github/workflows/quality.yml",
    ".github/workflows/security.yml",
    ".github/scripts/advisory_gate.py",
    ".github/scripts/check_npm_audit.py",
)


def is_dependency_input(path: str) -> bool:
    return any(
        path.startswith(entry) if entry.endswith("/") else path == entry
        for entry in DEPENDENCY_INPUTS
    )


def gates(event: str, changed: Iterable[str] | None) -> bool:
    """Whether a finding fails the job: always but on a pull request whose
    changed files (None: unknown) include no dependency input."""
    if event != "pull_request" or changed is None:
        return True
    return any(is_dependency_input(path) for path in changed)


def changed_files(base: str, head: str) -> list[str] | None:
    """The files a pull request changes (``base...head``), None when git
    cannot tell (a shallow checkout, an unknown commit)."""
    if not base or not head:
        return None
    result = subprocess.run(  # nosec B603 B607 - fixed git argv, no shell
        ["git", "diff", "--name-only", f"{base}...{head}"],
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode != 0:
        print(
            f"advisory_gate: git diff failed: {result.stderr.strip()}", file=sys.stderr
        )
        return None
    return [line for line in result.stdout.splitlines() if line]


def main() -> int:
    event = os.environ.get("EVENT_NAME", "")
    changed = None
    if event == "pull_request":
        changed = changed_files(
            os.environ.get("BASE_SHA", ""), os.environ.get("HEAD_SHA", "")
        )
    gate = gates(event, changed)
    if gate:
        why = (
            "this pull request changes a dependency input"
            if event == "pull_request" and changed is not None
            else f"a {event or 'local'} run, or the changed files are unknown"
        )
        print(f"A new advisory fails this job: {why}.")
    else:
        print(
            "A new advisory is reported, not failed: this pull request changes "
            "no dependency input (main's daily run reports it)."
        )
    line = f"gate={'true' if gate else 'false'}\n"
    if output := os.environ.get("GITHUB_OUTPUT"):
        with Path(output).open("a", encoding="utf-8") as handle:
            handle.write(line)
    else:
        sys.stdout.write(line)
    return 0


if __name__ == "__main__":
    sys.exit(main())
