# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Each tool that a workflow resolves outside the lock resolves as of a date.

``uv build``, ``uvx`` and ``uv run --with`` resolve a tool's dependencies when
the job runs, outside ``uv.lock``. With ``--exclude-newer`` they resolve as of
a date, so a release published later cannot change a run (the rule that
``release.yml`` and ``security.yml`` state). The ``pip-licenses`` overlays of
the release SBOM step and the ``licenses`` workflow had no date: their
``prettytable``, which the lock does not hold, resolved to the newest release.
"""

from __future__ import annotations

import re
import subprocess  # nosec B404 - runs a step of a workflow in this repository
from pathlib import Path

import pytest
import yaml

pytestmark = pytest.mark.unit

REPO_ROOT = Path(__file__).resolve().parents[2]
WORKFLOWS = sorted((REPO_ROOT / ".github" / "workflows").glob("*.yml"))
# A command that resolves a tool outside the lock.
_OVERLAY = re.compile(r"(^|\s)(uvx\s|uv tool run\s|uv build\s|uv run\s.*--with[\s=])")


def _commands(run: str, env: dict[str, str]) -> list[str]:
    """The commands of a ``run:`` script: continuation lines joined, comments
    dropped, the workflow's ``env`` variables written out."""
    names = "|".join(re.escape(name) for name in env)
    variable = re.compile(rf"\$\{{?({names})\b\}}?") if names else None
    commands: list[str] = []
    for line in run.replace("\\\n", " ").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if variable:
            line = variable.sub(lambda match: env[match.group(1)], line)
        commands.append(line)
    return commands


def _overlays() -> list[tuple[str, str]]:
    found: list[tuple[str, str]] = []
    for path in WORKFLOWS:
        workflow = yaml.safe_load(path.read_text(encoding="utf-8"))
        for job in (workflow.get("jobs") or {}).values():
            for step in job.get("steps") or []:
                env = {
                    name: str(value)
                    for scope in (workflow, job, step)
                    for name, value in (scope.get("env") or {}).items()
                }
                for command in _commands(step.get("run", ""), env):
                    if _OVERLAY.search(command):
                        found.append((path.name, command))
    return found


def test_every_tool_overlay_resolves_as_of_a_date() -> None:
    overlays = _overlays()
    # A pattern that matched nothing would pass: the four workflows with
    # overlays must be found.
    assert {name for name, _ in overlays} >= {
        "release.yml",
        "licenses.yml",
        "security.yml",
        "fidelity.yml",
    }
    undated = [(n, c) for n, c in overlays if "--exclude-newer" not in c]
    assert not undated, undated


def test_the_fidelity_overlay_is_dated_after_the_newest_locked_upload(
    tmp_path: Path,
) -> None:
    # An overlay dated before an upload in the lock cannot resolve the locked
    # packages it shares: the weekly run failed before any test started.
    path = REPO_ROOT / ".github" / "workflows" / "fidelity.yml"
    workflow = yaml.safe_load(path.read_text(encoding="utf-8"))
    (step,) = (
        step
        for step in workflow["jobs"]["parity"]["steps"]
        if step.get("name") == "Date the overlay"
    )
    out = tmp_path / "env"
    subprocess.run(  # nosec B603 B607 - the step's own script, no user input
        ["bash", "-e", "-c", step["run"]],
        cwd=REPO_ROOT,
        env={"PATH": "/usr/bin:/bin", "GITHUB_ENV": str(out)},
        check=True,
    )
    name, _, date = out.read_text(encoding="utf-8").strip().partition("=")
    assert name == "OVERLAY_DATE"
    lock = (REPO_ROOT / "uv.lock").read_text(encoding="utf-8")
    uploads = re.findall(r'upload-time = "([^"]+)"', lock)
    assert uploads and max(uploads) < date
    dated = [c for n, c in _overlays() if n == "fidelity.yml"]
    assert dated and all('--exclude-newer "$OVERLAY_DATE"' in c for c in dated)
