# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""A new advisory fails only the runs that could have brought it in.

Advisories are published without a commit, so one against a dependency
``main`` already had stopped every pull request until a fix landed. The
scans (pip-audit, npm audit, the Trivy image scans) fail the job on a push
to ``main``, the daily scheduled run, a manual run and a pull request that
changes a dependency input, and only report on any other pull request
(.github/scripts/advisory_gate.py).
"""

from __future__ import annotations

import importlib.util
import subprocess  # nosec B404 - git in a temporary repository
import sys
from pathlib import Path
from types import ModuleType

import pytest
import yaml

pytestmark = pytest.mark.unit

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT = REPO_ROOT / ".github" / "scripts" / "advisory_gate.py"
# (workflow, job, the scan step's name): every advisory scan of the PR gates.
SCANS = [
    ("security.yml", "pip-audit", "Audit the locked dependencies"),
    ("quality.yml", "console-web", "Audit"),
    ("quality.yml", "docker", "Scan the image for fixable vulnerabilities"),
    (
        "quality.yml",
        "docker-unstructured",
        "Scan the image for fixable vulnerabilities",
    ),
]
CONTINUE = "${{ steps.gate.outputs.gate != 'true' }}"


def _gate() -> ModuleType:
    spec = importlib.util.spec_from_file_location("advisory_gate", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("event", ["push", "schedule", "workflow_dispatch"])
def test_every_run_but_a_pull_request_gates(event: str) -> None:
    assert _gate().gates(event, ["README.md"]) is True


@pytest.mark.parametrize(
    "path",
    [
        "uv.lock",
        "pyproject.toml",
        "iac/uv.lock",
        "iac/pyproject.toml",
        "docker/Dockerfile",
        "console/web/package-lock.json",
        "console/web/package.json",
        ".github/pip-audit-accepted.txt",
        ".github/npm-audit-accepted.txt",
        ".trivyignore.yaml",
        ".github/workflows/security.yml",
    ],
)
def test_a_pull_request_changing_a_dependency_input_gates(path: str) -> None:
    assert _gate().gates("pull_request", ["docs/index.md", path]) is True


@pytest.mark.parametrize(
    "changed",
    [
        ["unified_kg_rag/application/cli/run_rag.py", "tests/unit/test_x.py"],
        ["console/web/src/App.tsx"],
        ["docs/guides/console.md", "iac/app.py"],
        [],
    ],
)
def test_any_other_pull_request_only_reports(changed: list[str]) -> None:
    assert _gate().gates("pull_request", changed) is False


def test_unknown_changes_gate() -> None:
    assert _gate().gates("pull_request", None) is True


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(  # nosec B603 B607 - fixed git argv
        ["git", "-C", str(repo), *args],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


def _run(env: dict[str, str], cwd: Path, output: Path) -> str:
    result = subprocess.run(  # nosec B603 - this interpreter, the script
        [sys.executable, str(SCRIPT)],
        cwd=cwd,
        env={"PATH": "/usr/bin:/bin", "GITHUB_OUTPUT": str(output), **env},
        capture_output=True,
        text=True,
        check=True,
    )
    assert result.stdout
    return output.read_text(encoding="utf-8")


def test_it_writes_the_gate_from_the_pull_requests_diff(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init", "-q", "-b", "main")
    _git(repo, "config", "user.email", "ci@example.com")
    _git(repo, "config", "user.name", "CI")
    (repo / "README.md").write_text("a\n")
    (repo / "uv.lock").write_text("lock\n")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "base")
    base = _git(repo, "rev-parse", "HEAD")
    (repo / "README.md").write_text("b\n")
    _git(repo, "commit", "-q", "-am", "docs")
    docs = _git(repo, "rev-parse", "HEAD")
    (repo / "uv.lock").write_text("bumped\n")
    _git(repo, "commit", "-q", "-am", "bump")
    bump = _git(repo, "rev-parse", "HEAD")

    def gate(**env: str) -> str:
        output = tmp_path / f"out-{len(list(tmp_path.iterdir()))}"
        return _run(env, repo, output)

    pr = {"EVENT_NAME": "pull_request", "BASE_SHA": base}
    assert gate(**pr, HEAD_SHA=docs) == "gate=false\n"
    assert gate(**pr, HEAD_SHA=bump) == "gate=true\n"
    # A commit git does not know: the diff cannot be read, so it gates.
    assert gate(**pr, HEAD_SHA="0" * 40) == "gate=true\n"
    assert gate(EVENT_NAME="schedule") == "gate=true\n"


def _workflow(name: str) -> dict:
    return yaml.safe_load(
        (REPO_ROOT / ".github" / "workflows" / name).read_text(encoding="utf-8")
    )


@pytest.mark.parametrize(("workflow", "job", "scan"), SCANS)
def test_each_scan_gates_on_the_gate_step_and_reports_otherwise(
    workflow: str, job: str, scan: str
) -> None:
    steps = _workflow(workflow)["jobs"][job]["steps"]
    checkout = steps[0]
    assert "actions/checkout" in checkout["uses"]
    # The diff needs the base commit.
    assert checkout["with"]["fetch-depth"] == 0
    names = [s.get("name") for s in steps]
    gate = next(i for i, s in enumerate(steps) if s.get("id") == "gate")
    assert "advisory_gate.py" in steps[gate]["run"]
    assert steps[gate]["env"] == {
        "EVENT_NAME": "${{ github.event_name }}",
        "BASE_SHA": "${{ github.event.pull_request.base.sha }}",
        "HEAD_SHA": "${{ github.event.pull_request.head.sha }}",
    }
    index = names.index(scan)
    step = steps[index]
    assert gate < index
    assert step["id"] == "scan"
    assert step["continue-on-error"] == CONTINUE
    report = steps[index + 1]
    assert report["if"] == "steps.scan.outcome == 'failure'"
    assert "::warning::" in report["run"]
    # Nothing else in the job is let through.
    assert [s for s in steps if "continue-on-error" in s] == [step]


@pytest.mark.parametrize("workflow", ["quality.yml", "security.yml"])
def test_main_is_scanned_daily_in_a_concurrency_group_of_its_own(
    workflow: str,
) -> None:
    data = _workflow(workflow)
    # PyYAML reads the bare `on:` key as True.
    triggers = data.get("on", data.get(True))
    (schedule,) = triggers["schedule"]
    minute, hour, day, month, weekday = schedule["cron"].split()
    assert (day, month, weekday) == ("*", "*", "*")
    # A group per event, so per branch or pull request within one.
    name = workflow.removesuffix(".yml")
    assert data["concurrency"]["group"] == (
        name + "-${{ github.event_name }}-${{ github.ref }}"
    )


@pytest.mark.parametrize(
    ("changed", "runs"),
    [
        (["uv.lock"], True),
        (["docs/index.md", "pyproject.toml"], True),
        ([".github/scripts/check_licenses.py"], True),
        ([".github/workflows/licenses.yml"], True),
        # A dependency input the licence check does not read.
        (["console/web/package-lock.json", ".github/pip-audit-accepted.txt"], False),
        (["unified_kg_rag/application/cli/run_rag.py"], False),
        ([], False),
    ],
)
def test_the_licence_check_runs_when_a_licence_input_changes(
    changed: list[str], runs: bool
) -> None:
    gate = _gate()
    assert gate.gates("pull_request", changed, gate.LICENSE_INPUTS) is runs
    # Every other run, and an unknown diff, runs it.
    assert gate.gates("push", changed, gate.LICENSE_INPUTS) is True
    assert gate.gates("pull_request", None, gate.LICENSE_INPUTS) is True


def test_it_writes_the_licence_gate_from_the_pull_requests_diff(
    tmp_path: Path,
) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init", "-q", "-b", "main")
    _git(repo, "config", "user.email", "ci@example.com")
    _git(repo, "config", "user.name", "CI")
    (repo / ".trivyignore.yaml").write_text("a\n")
    (repo / "uv.lock").write_text("lock\n")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "base")
    base = _git(repo, "rev-parse", "HEAD")
    # A dependency input of the advisory scans, not of the licence check.
    (repo / ".trivyignore.yaml").write_text("b\n")
    _git(repo, "commit", "-q", "-am", "scan")
    scan = _git(repo, "rev-parse", "HEAD")
    (repo / "uv.lock").write_text("bumped\n")
    _git(repo, "commit", "-q", "-am", "bump")
    bump = _git(repo, "rev-parse", "HEAD")

    def gate(*args: str, **env: str) -> tuple[str, str]:
        output = tmp_path / f"out-{len(list(tmp_path.iterdir()))}"
        result = subprocess.run(  # nosec B603 - this interpreter, the script
            [sys.executable, str(SCRIPT), *args],
            cwd=repo,
            env={"PATH": "/usr/bin:/bin", "GITHUB_OUTPUT": str(output), **env},
            capture_output=True,
            text=True,
            check=True,
        )
        return output.read_text(encoding="utf-8"), result.stdout

    pr = {"EVENT_NAME": "pull_request", "BASE_SHA": base}
    assert gate(**pr, HEAD_SHA=scan)[0] == "gate=true\n"
    written, said = gate("--inputs", "licenses", **pr, HEAD_SHA=scan)
    assert written == "gate=false\n"
    assert said.startswith("The licence check is skipped")
    written, said = gate("--inputs", "licenses", **pr, HEAD_SHA=bump)
    assert written == "gate=true\n"
    assert "changes a licence input" in said
    assert gate("--inputs", "licenses", EVENT_NAME="push")[0] == "gate=true\n"


def test_the_licence_job_reports_on_every_pull_request() -> None:
    # A required check: no path filter on pull requests, and the job always
    # runs; only the steps after the gate are conditional.
    data = _workflow("licenses.yml")
    triggers = data.get("on", data.get(True))
    assert triggers["pull_request"] is None
    gate = _gate()
    # A push to main runs the check whenever a licence input changed.
    assert triggers["push"]["branches"] == ["main"]
    assert sorted(triggers["push"]["paths"]) == sorted(gate.LICENSE_INPUTS)
    job = data["jobs"]["licenses"]
    assert "if" not in job
    assert job["strategy"]["matrix"]["python-version"] == ["3.11", "3.12", "3.13"]
    steps = job["steps"]
    assert steps[0]["with"]["fetch-depth"] == 0
    assert steps[1]["id"] == "gate"
    assert steps[1]["run"].endswith("advisory_gate.py --inputs licenses")
    assert steps[1]["env"] == {
        "EVENT_NAME": "${{ github.event_name }}",
        "BASE_SHA": "${{ github.event.pull_request.base.sha }}",
        "HEAD_SHA": "${{ github.event.pull_request.head.sha }}",
    }
    assert all(s["if"] == "steps.gate.outputs.gate == 'true'" for s in steps[2:])
    assert "check_licenses.py" in steps[-1]["run"]
    assert not [s for s in steps if "continue-on-error" in s]
