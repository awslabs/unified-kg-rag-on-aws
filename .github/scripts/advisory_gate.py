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

With ``--inputs licenses`` it decides the same way whether the dependency
licence check (licenses.yml) runs, over :data:`LICENSE_INPUTS`: the check
syncs every extra (the CUDA build of torch), too heavy for every pull
request, yet a required check must report on each one, so its job runs
always and passes at once when no licence input changed.

Writes ``gate=true`` or ``gate=false`` to ``$GITHUB_OUTPUT`` (stdout
without it). Reads ``EVENT_NAME`` and, for a pull request, ``BASE_SHA`` and
``HEAD_SHA``; a diff that cannot be read gates.

Usage::

    EVENT_NAME=pull_request BASE_SHA=... HEAD_SHA=... python advisory_gate.py
    EVENT_NAME=pull_request ... python advisory_gate.py --inputs licenses
"""

from __future__ import annotations

import argparse
import os
import subprocess  # nosec B404 - fixed git argv, no shell
import sys
from collections.abc import Iterable
from pathlib import Path

# Paths (a trailing "/" names a directory) a change to which gates.
DEPENDENCY_INPUTS = (
    "pyproject.toml",
    "uv.lock",
    "iac/pyproject.toml",
    "iac/uv.lock",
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


# What can change a runtime dependency's licence, or how it is checked.
LICENSE_INPUTS = (
    "pyproject.toml",
    "uv.lock",
    ".github/scripts/check_licenses.py",
    ".github/workflows/licenses.yml",
    ".github/scripts/advisory_gate.py",
)
# --inputs -> (the paths, what the log calls one).
INPUT_SETS = {
    "advisory": (DEPENDENCY_INPUTS, "dependency input"),
    "licenses": (LICENSE_INPUTS, "licence input"),
}


def is_dependency_input(path: str, inputs: tuple[str, ...] = DEPENDENCY_INPUTS) -> bool:
    return any(
        path.startswith(entry) if entry.endswith("/") else path == entry
        for entry in inputs
    )


def gates(
    event: str,
    changed: Iterable[str] | None,
    inputs: tuple[str, ...] = DEPENDENCY_INPUTS,
) -> bool:
    """Whether a finding fails the job: always but on a pull request whose
    changed files (None: unknown) include none of ``inputs``."""
    if event != "pull_request" or changed is None:
        return True
    return any(is_dependency_input(path, inputs) for path in changed)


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


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--inputs",
        choices=sorted(INPUT_SETS),
        default="advisory",
        help="the paths a pull request must change to gate",
    )
    args = parser.parse_args(argv)
    event = os.environ.get("EVENT_NAME", "")
    changed = None
    if event == "pull_request":
        changed = changed_files(
            os.environ.get("BASE_SHA", ""), os.environ.get("HEAD_SHA", "")
        )
    inputs, label = INPUT_SETS[args.inputs]
    gate = gates(event, changed, inputs)
    why = (
        f"this pull request changes a {label}"
        if event == "pull_request" and changed is not None
        else f"a {event or 'local'} run, or the changed files are unknown"
    )
    if args.inputs == "licenses":
        print(
            f"The licence check runs: {why}."
            if gate
            else "The licence check is skipped: this pull request changes none of "
            + ", ".join(LICENSE_INPUTS)
            + "."
        )
    elif gate:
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
