# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""A release waits for the fidelity tests on its tagged commit.

The weekly fidelity run (parity with the original libraries) may predate a
tag by days of merges; ``release.yml`` calls ``fidelity.yml`` on the tag
push and publishes only after it passed.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import yaml

pytestmark = pytest.mark.unit

WORKFLOWS = Path(__file__).resolve().parents[2] / ".github" / "workflows"


def _workflow(name: str) -> dict[str, Any]:
    loaded: dict[str, Any] = yaml.safe_load(
        (WORKFLOWS / name).read_text(encoding="utf-8")
    )
    return loaded


def test_the_release_runs_fidelity_on_the_tag_before_publishing() -> None:
    jobs = _workflow("release.yml")["jobs"]
    fidelity = jobs["fidelity"]
    assert fidelity["uses"] == "./.github/workflows/fidelity.yml"
    condition = " ".join(fidelity["if"].split())
    assert "github.event_name == 'push'" in condition
    assert "startsWith(github.ref, 'refs/tags/v')" in condition
    assert fidelity["permissions"] == {"contents": "read"}
    # Both publishing jobs follow it: the GitHub release directly, PyPI
    # through the release.
    assert "fidelity" in jobs["github-release"]["needs"]
    assert "github-release" in jobs["publish-pypi"]["needs"]


def test_the_fidelity_workflow_can_be_called_and_keeps_its_schedule() -> None:
    workflow = _workflow("fidelity.yml")
    # PyYAML reads the bare key `on` as True.
    triggers = workflow.get("on", workflow.get(True))
    assert {"schedule", "workflow_dispatch", "workflow_call"} <= set(triggers)
    # A release's run is grouped apart from the weekly one on main.
    assert "github.ref" in workflow["concurrency"]["group"]
