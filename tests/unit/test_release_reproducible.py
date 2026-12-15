# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""The release build checks that a second build gives the same bytes.

The step's script runs here as the runner runs it (``bash -e``), with a
stand-in ``uv`` on the PATH that writes the second build: the same files
pass, a changed byte or another file set fails.
"""

from __future__ import annotations

import os
import shlex
import shutil
import subprocess  # nosec B404 - bash on a fixed script
from pathlib import Path

import pytest
import yaml

pytestmark = pytest.mark.unit

REPO_ROOT = Path(__file__).resolve().parents[2]
STEP = "Check the build is reproducible"


def _steps() -> list[dict]:
    workflow = yaml.safe_load(
        (REPO_ROOT / ".github/workflows/release.yml").read_text(encoding="utf-8")
    )
    return workflow["jobs"]["build"]["steps"]


def _build_args(command: str) -> list[str]:
    """A ``uv build`` command's arguments without its ``--out-dir``."""
    words = shlex.split(command.strip().splitlines()[0])
    out = words.index("--out-dir")
    return words[:out] + words[out + 2 :]


def test_it_rebuilds_with_the_build_command_right_after_the_build() -> None:
    steps = _steps()
    names = [s.get("name") for s in steps]
    build = names.index("Build the sdist and wheel")
    check = names.index(STEP)
    assert check == build + 1
    rebuild = steps[check]["run"]
    # Same command, same pinned resolution date: only the directory differs.
    assert _build_args(rebuild) == _build_args(steps[build]["run"])
    assert "cmp " in rebuild


def _run(tmp_path: Path, second: dict[str, bytes]) -> subprocess.CompletedProcess:
    script = next(s for s in _steps() if s.get("name") == STEP)["run"]
    work = tmp_path / "work"
    (work / "dist").mkdir(parents=True)
    (work / "dist" / ".gitignore").write_text("*\n")
    (work / "dist" / "pkg-1.0.tar.gz").write_bytes(b"sdist")
    (work / "dist" / "pkg-1.0-py3-none-any.whl").write_bytes(b"wheel")
    payload = tmp_path / "second"
    payload.mkdir()
    for name, data in second.items():
        (payload / name).write_bytes(data)
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    # uv build --out-dir DIR ...: copy the prepared second build there.
    fake_uv = bin_dir / "uv"
    fake_uv.write_text(
        '#!/usr/bin/env bash\nset -e\n[ "$1" = build ] && [ "$2" = --out-dir ]\n'
        f'mkdir -p "$3"\ncp "{payload}"/* "$3"/\necho "*" > "$3/.gitignore"\n'
    )
    fake_uv.chmod(0o755)
    bash = shutil.which("bash")
    assert bash is not None
    runner_temp = tmp_path / "runner"
    runner_temp.mkdir()
    env = {
        **os.environ,
        "PATH": f"{bin_dir}{os.pathsep}{os.environ['PATH']}",
        "RUNNER_TEMP": str(runner_temp),
    }
    return subprocess.run(  # nosec B603 - fixed argv, no shell
        [bash, "-e", "-c", script],
        cwd=work,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )


def test_the_same_bytes_pass(tmp_path: Path) -> None:
    result = _run(
        tmp_path,
        {"pkg-1.0.tar.gz": b"sdist", "pkg-1.0-py3-none-any.whl": b"wheel"},
    )
    assert result.returncode == 0, result.stderr
    assert "pkg-1.0-py3-none-any.whl" in result.stdout


def test_a_changed_byte_fails(tmp_path: Path) -> None:
    # What a timestamp written by a build hook looks like.
    result = _run(
        tmp_path,
        {"pkg-1.0.tar.gz": b"sdist", "pkg-1.0-py3-none-any.whl": b"whee1"},
    )
    assert result.returncode != 0
    assert "differ" in result.stdout + result.stderr


def test_another_file_set_fails(tmp_path: Path) -> None:
    result = _run(tmp_path, {"pkg-1.0.tar.gz": b"sdist"})
    assert result.returncode != 0
    assert "different files" in result.stderr
