# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""scripts/check_pins.py, the weekly check of the pins Dependabot does not move.

Its patterns must keep matching the files that hold the pins (a pin moved or
reformatted would otherwise be checked no more), and each kind of drift
must be reported. The upstream lookups are replaced: no network.
"""

from __future__ import annotations

import importlib.util
import io
import json
import re
import subprocess  # nosec B404 - a stand-in for the script's docker calls
import sys
import urllib.error
import urllib.request
from email.message import Message
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest
import yaml

pytestmark = pytest.mark.unit

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT = REPO_ROOT / "scripts" / "check_pins.py"


def _load() -> ModuleType:
    spec = importlib.util.spec_from_file_location("check_pins", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


check_pins = _load()


def test_the_pins_are_read_from_the_files_that_hold_them() -> None:
    pins = check_pins.read_pins()
    dockerfile = (REPO_ROOT / "docker" / "Dockerfile").read_text(encoding="utf-8")
    compute = (REPO_ROOT / "iac" / "stacks" / "compute_stack.py").read_text(
        encoding="utf-8"
    )
    assert pins.base_ref == "public.ecr.aws/docker/library/python:3.12-slim"
    assert f"{pins.base_ref}@{pins.base_digest}" in dockerfile
    assert f"{pins.uv_repo}:{pins.uv_version}@{pins.uv_digest}" in dockerfile
    assert f'COLLECTOR_VERSION = "{pins.collector_version}"' in compute
    assert pins.collector_digest in compute
    assert re.fullmatch(r"\d+\.\d+\.\d+", pins.cdk_cli_version)
    # The CDK CLI CI installs is the one the IaC README names.
    readme = (REPO_ROOT / "iac" / "README.md").read_text(encoding="utf-8")
    assert f"aws-cdk@{pins.cdk_cli_version}" in readme
    # Every image scan runs the one pinned Trivy image.
    quality = (REPO_ROOT / ".github" / "workflows" / "quality.yml").read_text(
        encoding="utf-8"
    )
    trivy = f"{pins.trivy_repo}:{pins.trivy_version}@{pins.trivy_digest}"
    assert quality.count(trivy) == quality.count("aquasec/trivy:") >= 2
    # Each apt package the runtime stage installs, with its pin.
    install = dockerfile.split("apt-get install", 1)[1].split("rm -rf", 1)[0]
    assert [f"{name}={version}" for name, version in pins.apt_pins] == re.findall(
        r"[a-z0-9][a-z0-9.+-]*=\S+", install
    )
    assert {name for name, _ in pins.apt_pins} >= {"libgomp1"}


def test_differing_trivy_pins_are_refused(tmp_path: Path) -> None:
    for relative in ("docker/Dockerfile", "iac/stacks/compute_stack.py"):
        (tmp_path / relative).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / relative).write_text(
            (REPO_ROOT / relative).read_text(encoding="utf-8"), encoding="utf-8"
        )
    quality = (REPO_ROOT / ".github/workflows/quality.yml").read_text(encoding="utf-8")
    pinned = check_pins._TRIVY_IMAGE.search(quality).group(0)
    other = pinned.replace(pinned.split("@")[1], "sha256:" + "4" * 64)
    workflow = tmp_path / ".github/workflows/quality.yml"
    workflow.parent.mkdir(parents=True)
    workflow.write_text(quality.replace(pinned, other, 1), encoding="utf-8")
    with pytest.raises(ValueError, match="different Trivy images"):
        check_pins.read_pins(tmp_path)


# The version the base image ships of an apt package the image upgrades.
_OLD = "0.9-1"


def _lookups(pins: Any, **changes: str) -> Any:
    """Lookups answering what the repository pins, except ``changes``: the
    base image's repositories offer each pinned apt version, which the base
    image has not installed (or ships an older version of)."""
    collector = f"{check_pins._COLLECTOR_REPOSITORY}:{pins.collector_version}"
    digests = {
        pins.base_ref: changes.get("base", pins.base_digest),
        f"{pins.uv_repo}:{pins.uv_version}": changes.get("uv_digest", pins.uv_digest),
        collector: changes.get("collector_digest", pins.collector_digest),
        f"{pins.trivy_repo}:{pins.trivy_version}": changes.get(
            "trivy_digest", pins.trivy_digest
        ),
    }
    releases = {
        check_pins.UV_RELEASES: changes.get("uv", pins.uv_version),
        check_pins.ADOT_RELEASES: changes.get("adot", pins.collector_version),
        check_pins.TRIVY_RELEASES: changes.get("trivy", f"v{pins.trivy_version}"),
    }
    npm = {check_pins.CDK_CLI_LATEST: changes.get("cdk", pins.cdk_cli_version)}
    pinned_images = {
        "linux/amd64": "sha256:" + "a" * 64,
        "linux/arm64": "sha256:" + "b" * 64,
    }
    images = {
        f"{pins.base_ref}@{pins.base_digest}": pinned_images,
        pins.base_ref: {
            **pinned_images,
            **{
                platform: changes[platform]
                for platform in check_pins.IMAGE_PLATFORMS
                if platform in changes
            },
        },
    }

    def apt_policy(image: str, packages: tuple[str, ...]) -> dict[str, tuple[str, str]]:
        assert image == f"{pins.base_ref}@{pins.base_digest}"
        pinned = dict(pins.apt_pins)
        assert packages == tuple(pinned)
        return {
            name: (
                changes.get(f"{name}_installed", _OLD),
                changes.get(f"{name}_candidate", pinned[name]),
            )
            for name in packages
        }

    return check_pins.Lookups(
        digest=digests.__getitem__,
        platform_digests=images.__getitem__,
        latest_release=releases.__getitem__,
        releases=lambda url: {
            check_pins.UV_RELEASE_LIST: changes.get(
                "uv_list", [releases[check_pins.UV_RELEASES]]
            )
        }[url],
        latest_npm=npm.__getitem__,
        apt_policy=apt_policy,
    )


def test_current_pins_report_nothing() -> None:
    pins = check_pins.read_pins()
    assert check_pins.check(pins, _lookups(pins)) == check_pins.Report([], [])


@pytest.mark.parametrize(
    ("change", "expected"),
    [
        (
            {"base": "sha256:" + "1" * 64, "linux/amd64": "sha256:" + "6" * 64},
            "Base image",
        ),
        (
            {"base": "sha256:" + "1" * 64, "linux/arm64": "sha256:" + "7" * 64},
            "Base image",
        ),
        ({"uv": "0.14.99"}, "uv 0.14.99 is released"),
        ({"uv_digest": "sha256:" + "2" * 64}, "the tag was re-pushed"),
        ({"adot": "v9.0.0"}, "ADOT collector v9.0.0 is released"),
        ({"collector_digest": "sha256:" + "3" * 64}, "the tag was re-pushed"),
        ({"cdk": "9.0.0"}, "AWS CDK CLI 9.0.0 is released"),
        ({"trivy": "v9.0.0"}, "Trivy 9.0.0 is released"),
        ({"trivy_digest": "sha256:" + "5" * 64}, "the tag was re-pushed"),
        (
            {"libgomp1_candidate": "99-1"},
            "apt `libgomp1`: the base image's repositories now offer `99-1`",
        ),
    ],
)
def test_each_drift_is_reported(change: dict[str, str], expected: str) -> None:
    pins = check_pins.read_pins()
    report = check_pins.check(pins, _lookups(pins, **change))
    (line,) = report.behind
    assert expected in line
    assert report.held == []


def test_a_base_image_that_ships_the_pinned_version_drops_the_pin() -> None:
    pins = check_pins.read_pins()
    name, pinned = pins.apt_pins[0]
    shipped = _lookups(pins, **{f"{name}_installed": pinned})
    (line,) = check_pins.check(pins, shipped).behind
    assert "base image already ships the pinned" in line and f"apt `{name}`" in line


def test_apt_cache_policy_output_is_read() -> None:
    text = (
        "libgomp1:\n  Installed: (none)\n  Candidate: 14.2.0-19\n"
        "  Version table:\n     14.2.0-19 500\n"
        "zlib1g:\n  Installed: 1:1.3-1+b1\n  Candidate: 1:1.3-1+deb13u1\n"
    )
    assert check_pins.parse_apt_policy(text, ("libgomp1", "zlib1g")) == {
        "libgomp1": ("(none)", "14.2.0-19"),
        "zlib1g": ("1:1.3-1+b1", "1:1.3-1+deb13u1"),
    }
    with pytest.raises(ValueError, match="no candidate"):
        check_pins.parse_apt_policy(text, ("libgomp1", "openssl"))


def test_an_older_upstream_release_is_not_drift() -> None:
    # A "latest" release behind the pin (a yanked one) reports nothing.
    pins = check_pins.read_pins()
    report = check_pins.check(pins, _lookups(pins, uv="0.0.1", cdk="1.0.0"))
    assert report == check_pins.Report([], [])


def test_a_new_base_index_of_the_pinned_images_is_not_drift() -> None:
    # The tag's index digest moved (an attestation re-pushed) while the
    # amd64 and arm64 images stayed the pinned ones: nothing to bump.
    pins = check_pins.read_pins()
    report = check_pins.check(pins, _lookups(pins, base="sha256:" + "1" * 64))
    assert report == check_pins.Report([], [])


def _hold_uv(monkeypatch: pytest.MonkeyPatch, pins: Any) -> Any:
    """Hold uv at the series of its pin."""
    series = pins.uv_version.rpartition(".")[0]
    hold = check_pins.Held(series=series, reason="a reason to stay")
    monkeypatch.setitem(check_pins.HELD, "uv", hold)
    return hold


def test_a_release_past_a_held_series_is_held_not_behind(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pins = check_pins.read_pins()
    hold = _hold_uv(monkeypatch, pins)
    assert pins.uv_version.startswith(hold.series + ".")
    report = check_pins.check(pins, _lookups(pins, uv="99.0.0"))
    assert report.behind == []
    (line,) = report.held
    assert "uv 99.0.0 is released; held at " + hold.series in line
    assert hold.reason in line
    rendered = check_pins.render(report)
    assert "Every pin is current." in rendered and "Held on purpose" in rendered


def test_a_newer_patch_inside_a_held_series_is_behind(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pins = check_pins.read_pins()
    series = _hold_uv(monkeypatch, pins).series
    newer = f"{series}.{check_pins._version(pins.uv_version)[-1] + 1}"
    report = check_pins.check(
        pins, _lookups(pins, uv="99.0.0", uv_list=["99.0.0", f"v{newer}", "0.1.0"])
    )
    (held,) = report.held
    assert "held at" in held
    (line,) = report.behind
    assert f"uv {newer}, the newest {series} release, is released" in line
    # The pinned patch is the series' newest: only the held line.
    current = check_pins.check(
        pins, _lookups(pins, uv="99.0.0", uv_list=["99.0.0", pins.uv_version])
    )
    assert current.behind == [] and len(current.held) == 1


def test_only_a_pin_behind_exits_1(monkeypatch: pytest.MonkeyPatch) -> None:
    pins = check_pins.read_pins()
    _hold_uv(monkeypatch, pins)
    monkeypatch.setattr(check_pins, "NETWORK", _lookups(pins, uv="99.0.0"))
    assert check_pins.main([]) == 0
    monkeypatch.setattr(check_pins, "NETWORK", _lookups(pins, cdk="99.0.0"))
    assert check_pins.main([]) == 1


def test_platform_digests_leave_out_attestations() -> None:
    manifest = {
        "manifests": [
            {
                "digest": "sha256:a",
                "platform": {"os": "linux", "architecture": "amd64"},
            },
            {
                "digest": "sha256:b",
                "platform": {"os": "linux", "architecture": "arm64", "variant": "v8"},
            },
            {
                "digest": "sha256:c",
                "platform": {"os": "unknown", "architecture": "unknown"},
            },
            {
                "digest": "sha256:d",
                "platform": {"os": "linux", "architecture": "arm", "variant": "v7"},
            },
        ]
    }
    assert check_pins.platform_digests(manifest) == {
        "linux/amd64": "sha256:a",
        "linux/arm64": "sha256:b",
        "linux/arm/v7": "sha256:d",
    }


def test_the_workflow_runs_the_script_weekly_and_files_one_issue() -> None:
    workflow = yaml.safe_load(
        (REPO_ROOT / ".github/workflows/pin-freshness.yml").read_text(encoding="utf-8")
    )
    # PyYAML reads the `on:` key as True.
    assert workflow[True]["schedule"]
    (job,) = workflow["jobs"].values()
    assert job["permissions"] == {"contents": "read", "issues": "write"}
    runs = " ".join(step.get("run", "") for step in job["steps"])
    assert "scripts/check_pins.py --report" in runs
    assert "gh issue edit" in runs and "gh issue create" in runs
    # The weekly image scan runs the quality workflow's one Trivy pin.
    assert "docker build -f docker/Dockerfile" in runs
    assert "grep -oE 'aquasec/trivy:" in runs and "quality.yml" in runs
    assert "aquasec/trivy:0" not in runs


def _workflow_steps() -> dict[str, dict[str, Any]]:
    workflow = yaml.safe_load(
        (REPO_ROOT / ".github/workflows/pin-freshness.yml").read_text(encoding="utf-8")
    )
    (job,) = workflow["jobs"].values()
    return {step["name"]: step for step in job["steps"] if "name" in step}


def _stub(bin_dir: Path, name: str, body: str) -> None:
    bin_dir.mkdir(exist_ok=True)
    path = bin_dir / name
    path.write_text("#!/bin/sh\n" + body, encoding="utf-8")
    path.chmod(0o755)


def _run_step(
    run: str, tmp_path: Path, env: dict[str, str]
) -> subprocess.CompletedProcess[str]:
    """``run`` as Actions runs a bash step (``bash -e -o pipefail``) in the
    checkout, with the stubs in ``tmp_path/bin`` first on PATH."""
    return subprocess.run(  # nosec B603 B607 - a fixed test script
        ["bash", "--noprofile", "--norc", "-eo", "pipefail", "-c", run],
        cwd=REPO_ROOT,
        env={
            "PATH": f"{tmp_path / 'bin'}:/usr/bin:/bin",
            "RUNNER_TEMP": str(tmp_path),
            "GITHUB_OUTPUT": str(tmp_path / "output"),
            "GITHUB_STEP_SUMMARY": str(tmp_path / "summary"),
            "GITHUB_REPOSITORY": "owner/repo",
            **env,
        },
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
    )


@pytest.mark.parametrize(
    ("status", "outputs"),
    [
        (0, {"behind": "false", "failed": "false"}),
        (1, {"behind": "true", "failed": "false"}),
        (2, {"behind": "false", "failed": "true"}),
    ],
)
def test_the_pins_step_reports_a_failed_lookup_and_lets_the_job_go_on(
    tmp_path: Path, status: int, outputs: dict[str, str]
) -> None:
    # The scan and the issue step run after it either way; the last step
    # fails the job on a failed lookup.
    _stub(
        tmp_path / "bin",
        "python3",
        f'[ "$1" = scripts/check_pins.py ] && [ "$2" = --report ] '
        f'&& echo report > "$3"; exit {status}\n',
    )
    step = _workflow_steps()["Compare the pins with upstream"]
    done = _run_step(step["run"], tmp_path, {})
    assert done.returncode == 0, done.stderr
    written = dict(
        line.split("=", 1)
        for line in (tmp_path / "output").read_text(encoding="utf-8").splitlines()
    )
    assert written == outputs
    assert (tmp_path / "summary").read_text(encoding="utf-8") == "report\n"


def _outputs(tmp_path: Path) -> dict[str, str]:
    return dict(
        line.split("=", 1)
        for line in (tmp_path / "output").read_text(encoding="utf-8").splitlines()
    )


@pytest.mark.parametrize("report", [True, False])
def test_a_pin_check_that_does_not_finish_is_recorded_as_failed(
    tmp_path: Path, report: bool
) -> None:
    # Exit 3 (a crash, say, before or after the report): whether a pin is
    # behind is unknown, the check failed. The issue step opens the issue on
    # it and the last step fails the job.
    write = '[ "$2" = --report ] && echo report > "$3"; ' if report else ""
    _stub(tmp_path / "bin", "python3", f"{write}exit 3\n")
    step = _workflow_steps()["Compare the pins with upstream"]
    done = _run_step(step["run"], tmp_path, {})
    assert done.returncode == 0, done.stderr
    assert _outputs(tmp_path) == {"failed": "true"}
    summary = (tmp_path / "summary").read_text(encoding="utf-8")
    assert summary.startswith("report\n") == report
    assert "scripts/check_pins.py) exited 3 without a result" in summary
    assert summary == (tmp_path / "pins.md").read_text(encoding="utf-8")


def _scan(tmp_path: Path, trivy: int) -> subprocess.CompletedProcess[str]:
    """The scan step with the image built and Trivy exiting ``trivy``."""
    _stub(
        tmp_path / "bin",
        "docker",
        f'case "$1" in build) echo built;; run) echo table; exit {trivy};; esac\n',
    )
    step = _workflow_steps()["Build and scan the image"]
    return _run_step(step["run"], tmp_path, {})


@pytest.mark.parametrize(
    ("trivy", "outputs"),
    [
        (0, {"built": "true", "findings": "false"}),
        (1, {"built": "true", "findings": "true"}),
        (2, {"built": "true", "scan_error": "true"}),
        (3, {"built": "true", "scan_error": "true"}),
    ],
)
def test_a_trivy_error_is_a_scan_error_not_a_clean_scan(
    tmp_path: Path, trivy: int, outputs: dict[str, str]
) -> None:
    # A Trivy error (a failed vulnerability-DB download, say) leaves the
    # findings unknown: recorded as a scan error and in the issue's report,
    # and the step fails the job; it is never a clean week.
    done = _scan(tmp_path, trivy)
    assert done.returncode == (0 if trivy <= 1 else trivy), done.stderr
    assert _outputs(tmp_path) == outputs
    report = (tmp_path / "pins.md").read_text(encoding="utf-8") if trivy else ""
    assert ("could not run: Trivy exited" in report) == (trivy > 1)
    assert ("fixable HIGH or CRITICAL" in report) == (trivy == 1)


@pytest.mark.parametrize(
    ("outputs", "expected"),
    [
        ({"FAILED": "true", "BEHIND": "false", "FINDINGS": "false"}, "create"),
        ({"FAILED": "true", "BEHIND": "false", "FINDINGS": ""}, "create"),
        ({"FAILED": "false", "BEHIND": "true", "FINDINGS": "false"}, "create"),
        ({"FAILED": "false", "BEHIND": "false", "FINDINGS": "true"}, "create"),
        ({"FAILED": "false", "BEHIND": "false", "FINDINGS": "false"}, None),
        # The pin check did not finish (whether a pin is behind is unknown).
        ({"FAILED": "true", "BEHIND": "", "FINDINGS": "false"}, "create"),
        # Trivy errored: the findings are unknown, the scan failed.
        (
            {
                "FAILED": "false",
                "BEHIND": "false",
                "FINDINGS": "",
                "SCAN_ERROR": "true",
            },
            "create",
        ),
    ],
)
def test_a_failed_lookup_opens_the_pins_issue_and_never_closes_it(
    tmp_path: Path, outputs: dict[str, str], expected: str | None
) -> None:
    (tmp_path / "pins.md").write_text("report\n", encoding="utf-8")
    step = _workflow_steps()["Open, update or close the issues"]
    env = {k: str(v) for k, v in step["env"].items() if "${{" not in str(v)}
    for open_issue, verb in (
        (False, expected),
        (True, "edit" if expected else "close"),
    ):
        log = tmp_path / f"gh-{open_issue}.log"
        number = "7" if open_issue else ""
        _stub(
            tmp_path / "bin",
            "gh",
            f'echo "$*" >> "{log}"\n'
            f'[ "$2" = list ] && [ -n "{number}" ] && echo {number}\nexit 0\n',
        )
        done = _run_step(step["run"], tmp_path, {**env, **outputs, "RUN_URL": "url"})
        assert done.returncode == 0, done.stderr
        calls = [
            line
            for line in log.read_text(encoding="utf-8").splitlines()
            if not line.startswith("issue list")
        ]
        if verb is None:
            assert calls == []
        else:
            (call,) = calls
            assert call.startswith(f"issue {verb} ")
            if verb == "create":
                assert env["PINS_TITLE"] in call


def test_the_scan_runs_and_a_failed_lookup_fails_the_job_last() -> None:
    steps = _workflow_steps()
    names = list(steps)
    assert steps["Build and scan the image"]["if"] == "${{ !cancelled() }}"
    # The issue step runs after a failed build or scan step too (a failed
    # step skips the steps after it unless they say otherwise), so their
    # issue is opened.
    assert steps["Open, update or close the issues"]["if"] == "${{ !cancelled() }}"
    issue_env = steps["Open, update or close the issues"]["env"]
    assert issue_env["SCAN_ERROR"] == "${{ steps.scan.outputs.scan_error }}"
    last = steps[names[-1]]
    assert names[-1] == "Fail on a pin lookup that failed"
    # Also when the pins step did not run to its outputs (failed is unset).
    assert last["if"] == "${{ !cancelled() && steps.pins.outputs.failed != 'false' }}"
    assert "exit 1" in last["run"]
    assert names.index("Open, update or close the issues") < names.index(names[-1])


def test_only_the_pinned_sources_are_fetched() -> None:
    # The network lookups read five fixed URLs; anything else is refused
    # before a request is built, so the fetch cannot be pointed elsewhere.
    with pytest.raises(ValueError, match="not one of the pinned sources"):
        check_pins._get_json("https://example.com/latest")
    assert check_pins._ALLOWED_URLS == {
        check_pins.UV_RELEASES,
        check_pins.UV_RELEASE_LIST,
        check_pins.ADOT_RELEASES,
        check_pins.CDK_CLI_LATEST,
        check_pins.TRIVY_RELEASES,
    }


class _Docker:
    """A ``subprocess.run`` stand-in: each docker command fails on the
    registries named in ``failing`` (rate limited) and answers elsewhere."""

    def __init__(self, failing: tuple[str, ...], answer: str = "{}") -> None:
        self.failing = failing
        self.answer = answer
        self.calls: list[list[str]] = []

    def __call__(self, argv: list[str], **kwargs: Any) -> Any:
        self.calls.append(argv)
        if any(arg.startswith(self.failing) for arg in argv):
            raise subprocess.CalledProcessError(
                1, argv, stderr="ERROR: toomanyrequests: Rate exceeded\n"
            )
        return subprocess.CompletedProcess(argv, 0, stdout=self.answer)


_ECR_BASE = "public.ecr.aws/docker/library/python:3.12-slim"


def test_a_failed_docker_lookup_is_retried_then_asked_of_docker_hub(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    docker = _Docker(failing=("public.ecr.aws/",), answer='{"digest": "x"}')
    waits: list[float] = []
    monkeypatch.setattr(check_pins.subprocess, "run", docker)
    monkeypatch.setattr(check_pins, "_sleep", waits.append)
    assert check_pins._manifest(_ECR_BASE) == {"digest": "x"}
    refs = [argv[4] for argv in docker.calls]
    # Three attempts on ECR Public, then the same image on Docker Hub.
    assert refs == [_ECR_BASE] * 3 + ["docker.io/library/python:3.12-slim"]
    assert waits == list(check_pins.RETRY_DELAYS)


def test_the_apt_lookup_falls_back_to_the_same_digest_on_docker_hub(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pinned = f"{_ECR_BASE}@sha256:{'a' * 64}"
    docker = _Docker(
        failing=("public.ecr.aws/",),
        answer="zlib1g:\n  Installed: 1:1.2\n  Candidate: 1:1.3\n",
    )
    monkeypatch.setattr(check_pins.subprocess, "run", docker)
    monkeypatch.setattr(check_pins, "_sleep", lambda _: None)
    assert check_pins._apt_policy(pinned, ("zlib1g",)) == {"zlib1g": ("1:1.2", "1:1.3")}
    assert (
        docker.calls[-1][5] == f"docker.io/library/python:3.12-slim@sha256:{'a' * 64}"
    )


def test_a_lookup_that_keeps_failing_exits_2_with_its_stderr(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    pins = check_pins.read_pins()
    lookups = _lookups(pins)
    monkeypatch.setattr(check_pins.subprocess, "run", _Docker(failing=("",)))
    monkeypatch.setattr(check_pins, "_sleep", lambda _: None)
    monkeypatch.setattr(
        check_pins,
        "NETWORK",
        check_pins.Lookups(
            digest=check_pins._image_digest,
            platform_digests=lookups.platform_digests,
            latest_release=lookups.latest_release,
            releases=lookups.releases,
            latest_npm=lookups.latest_npm,
            apt_policy=lookups.apt_policy,
        ),
    )
    report = tmp_path / "pins.md"
    assert check_pins.main(["--report", str(report)]) == 2
    err = capsys.readouterr().err
    # One line per pin whose digest lookup failed, each with the registry's
    # own answer (on both registries where the image has a fallback), not a
    # bare exit status.
    failed = err.splitlines()
    assert len(failed) == 4
    assert all(line.startswith("check_pins: lookup failed: ") for line in failed)
    assert all("LookupFailed" in line for line in failed)
    base, uv, collector, trivy = failed
    assert pins.base_ref in base and base.count("toomanyrequests") == 2
    assert pins.uv_repo in uv and uv.count("toomanyrequests") == 1
    assert "aws-otel-collector" in collector
    assert collector.count("toomanyrequests") == 2
    assert pins.trivy_repo in trivy and trivy.count("toomanyrequests") == 1
    # The report the workflow files says so too.
    assert "could not look these up" in report.read_text(encoding="utf-8")


def _failing(error: Exception) -> Any:
    def lookup(*_: Any, **__: Any) -> Any:
        raise error

    return lookup


def test_a_failed_lookup_does_not_stop_the_other_pins(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # The ADOT release lookup fails; the CDK CLI, checked after it, is behind.
    pins = check_pins.read_pins()
    lookups = _lookups(pins, cdk="99.0.0")
    releases = lookups.latest_release

    def latest_release(url: str) -> str:
        if url == check_pins.ADOT_RELEASES:
            raise check_pins.LookupFailed(f"GET {url}: HTTP 403 Forbidden")
        return releases(url)

    partial = check_pins.Lookups(
        digest=lookups.digest,
        platform_digests=lookups.platform_digests,
        latest_release=latest_release,
        releases=lookups.releases,
        latest_npm=lookups.latest_npm,
        apt_policy=lookups.apt_policy,
    )
    report = check_pins.check(pins, partial)
    (behind,) = report.behind
    assert "AWS CDK CLI 99.0.0 is released" in behind
    (failed,) = report.failed
    assert failed.startswith("- ADOT collector release: LookupFailed: GET ")
    assert check_pins.ADOT_RELEASES in failed
    # Every lookup fails: each pin is reported, none behind.
    broken = check_pins.Lookups(
        *(_failing(ValueError("down")) for _ in range(6))  # type: ignore[arg-type]
    )
    everything = check_pins.check(pins, broken)
    assert everything.behind == [] and len(everything.failed) == 9
    rendered = check_pins.render(everything)
    assert "Every pin is current" not in rendered
    assert "No pin the check could look up is behind." in rendered
    # Exit 2 (not 1) when a lookup failed, with the behind pins still in the
    # report the workflow files.
    monkeypatch.setattr(check_pins, "NETWORK", partial)
    path = tmp_path / "pins.md"
    assert check_pins.main(["--report", str(path)]) == 2
    written = path.read_text(encoding="utf-8")
    assert "These pins are behind upstream" in written and "AWS CDK CLI" in written
    assert "could not look these up" in written and "ADOT collector release" in written


def test_pins_that_cannot_be_read_exit_2_with_a_report(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(
        check_pins, "read_pins", _failing(ValueError("docker/Dockerfile: no pin"))
    )
    path = tmp_path / "pins.md"
    assert check_pins.main(["--report", str(path)]) == 2
    assert "- the pins: ValueError: docker/Dockerfile: no pin" in path.read_text(
        encoding="utf-8"
    )


@pytest.mark.parametrize(
    ("error", "expected"),
    [
        (
            urllib.error.HTTPError(
                check_pins.ADOT_RELEASES, 403, "Forbidden", Message(), None
            ),
            f"GET {check_pins.ADOT_RELEASES}: HTTP 403 Forbidden",
        ),
        (
            urllib.error.URLError("timed out"),
            f"GET {check_pins.ADOT_RELEASES}: <urlopen error timed out>",
        ),
    ],
)
def test_a_failed_request_names_its_url(
    monkeypatch: pytest.MonkeyPatch, error: Exception, expected: str
) -> None:
    monkeypatch.delenv("GITHUB_TOKEN", raising=False)
    monkeypatch.setattr(check_pins.urllib.request, "urlopen", _failing(error))
    with pytest.raises(check_pins.LookupFailed) as raised:
        check_pins._get_json(check_pins.ADOT_RELEASES)
    assert str(raised.value) == expected


def _forbidden(url: str, body: bytes) -> urllib.error.HTTPError:
    return urllib.error.HTTPError(url, 403, "Forbidden", Message(), io.BytesIO(body))


class _GitHub:
    """``urlopen`` for the GitHub API: refuses (403) a request with a token,
    answers ``latest`` without one; records each request's Authorization."""

    def __init__(self, anonymous: Any) -> None:
        self.anonymous = anonymous
        self.auth: list[str | None] = []

    def __call__(self, request: urllib.request.Request, **_: Any) -> Any:
        auth = request.get_header("Authorization")
        self.auth.append(auth)
        if auth:
            raise _forbidden(
                request.full_url,
                b'{"message": "the organization has an IP allow list enabled"}',
            )
        if isinstance(self.anonymous, Exception):
            raise self.anonymous
        return io.BytesIO(json.dumps(self.anonymous).encode())


def test_a_token_the_api_refuses_is_retried_without_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Every source is public: a token refused where an anonymous request is
    # not (an organization's IP allow list) must not fail the lookup.
    monkeypatch.setenv("GITHUB_TOKEN", "t")
    github = _GitHub({"tag_name": "v0.77.0"})
    monkeypatch.setattr(check_pins.urllib.request, "urlopen", github)
    assert check_pins._latest_release(check_pins.TRIVY_RELEASES) == "v0.77.0"
    assert github.auth == ["Bearer t", None]


def test_a_refusal_with_and_without_the_token_says_why(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("GITHUB_TOKEN", "t")
    url = check_pins.TRIVY_RELEASES
    github = _GitHub(_forbidden(url, b'{"message": "API rate limit exceeded"}'))
    monkeypatch.setattr(check_pins.urllib.request, "urlopen", github)
    with pytest.raises(check_pins.LookupFailed) as raised:
        check_pins._get_json(url)
    assert str(raised.value) == (
        f"GET {url}: HTTP 403 Forbidden (the organization has an IP allow list"
        f" enabled); without the token: GET {url}: HTTP 403 Forbidden (API rate"
        " limit exceeded)"
    )
    assert github.auth == ["Bearer t", None]


@pytest.mark.parametrize("code", [404, 500])
def test_only_a_refused_token_is_retried(
    monkeypatch: pytest.MonkeyPatch, code: int
) -> None:
    monkeypatch.setenv("GITHUB_TOKEN", "t")
    url = check_pins.TRIVY_RELEASES
    calls: list[Any] = []

    def urlopen(request: urllib.request.Request, **_: Any) -> Any:
        calls.append(request)
        raise urllib.error.HTTPError(url, code, "x", Message(), io.BytesIO(b"<html>"))

    monkeypatch.setattr(check_pins.urllib.request, "urlopen", urlopen)
    with pytest.raises(check_pins.LookupFailed, match=rf"HTTP {code} x$"):
        check_pins._get_json(url)
    assert len(calls) == 1


def test_the_adot_collector_is_asked_of_docker_hub_after_ecr_public(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pins = check_pins.read_pins()
    collector = f"{check_pins._COLLECTOR_REPOSITORY}:{pins.collector_version}"
    docker = _Docker(failing=("public.ecr.aws/",), answer='{"digest": "x"}')
    monkeypatch.setattr(check_pins.subprocess, "run", docker)
    monkeypatch.setattr(check_pins, "_sleep", lambda _: None)
    assert check_pins._manifest(collector) == {"digest": "x"}
    refs = [argv[4] for argv in docker.calls]
    hub = f"docker.io/amazon/aws-otel-collector:{pins.collector_version}"
    assert refs == [collector] * 3 + [hub]
    # The sidecar's repository is the one with the fallback (by tag or by
    # digest); another ECR Public repository of the same namespace, or an
    # image of another registry, has none.
    pinned = f"{check_pins._COLLECTOR_REPOSITORY}@{pins.collector_digest}"
    assert check_pins._registries(pinned) == [
        pinned,
        f"docker.io/amazon/aws-otel-collector@{pins.collector_digest}",
    ]
    other = "public.ecr.aws/aws-observability/aws-otel-collector-other:v1"
    assert check_pins._registries(other) == [other]
    uv = f"{pins.uv_repo}:{pins.uv_version}"
    assert check_pins._registries(uv) == [uv]
