# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""The wheel carries the console's built web client, with its licences.

The release build stages ``console/web/dist`` into the package
(.github/scripts/stage_console_web.py), pyproject.toml packages the staged
copy, an installed ``run-console`` serves it, and CI smoke-tests a wheel
built that way (.github/scripts/smoke_console_wheel.sh).
"""

from __future__ import annotations

import importlib.util
import json
import sys
import tomllib
from pathlib import Path
from types import ModuleType

import pytest
import yaml

from unified_kg_rag.application.cli import run_console

pytestmark = pytest.mark.unit

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT = REPO_ROOT / ".github" / "scripts" / "stage_console_web.py"
STAGE = "stage_console_web.py"
SMOKE = ".github/scripts/smoke_console_wheel.sh dist/*.whl console/web/dist/index.html"


def _stage_module() -> ModuleType:
    spec = importlib.util.spec_from_file_location("stage_console_web", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _web(tmp_path: Path, *, font_licence: bool = True) -> Path:
    web = tmp_path / "web"
    (web / "dist" / "assets").mkdir(parents=True)
    (web / "dist" / "index.html").write_text("<!doctype html>", encoding="utf-8")
    (web / "dist" / "assets" / "font.woff2").write_bytes(b"woff2")
    (web / "dist" / "licenses").mkdir()
    if font_licence:
        (web / "dist" / "licenses" / "some-font.txt").write_text("OFL text")
    lock = {
        "lockfileVersion": 3,
        "packages": {
            "": {"name": "client"},
            "node_modules/@fontsource/some-font": {
                "version": "5.0.0",
                "license": "OFL-1.1",
            },
            "node_modules/react": {"version": "19.0.0", "license": "MIT"},
            "node_modules/bare": {"version": "1.0.0", "license": "MIT"},
            "node_modules/eslint": {"version": "9.0.0", "license": "MIT", "dev": True},
        },
    }
    (web / "package-lock.json").write_text(json.dumps(lock), encoding="utf-8")
    (web / "node_modules" / "react").mkdir(parents=True)
    (web / "node_modules" / "react" / "LICENSE").write_text("MIT, Copyright Meta")
    (web / "node_modules" / "bare").mkdir()
    (web / "node_modules" / "bare" / "package.json").write_text(
        json.dumps({"repository": {"url": "https://example.com/bare.git"}})
    )
    return web


def test_it_stages_the_build_with_every_bundled_licence(tmp_path: Path) -> None:
    module = _stage_module()
    web = _web(tmp_path)
    into = tmp_path / "package" / "web"
    into.mkdir(parents=True)
    (into / "stale.js").write_text("from an earlier build")
    third_party = tmp_path / "THIRD_PARTY_LICENSES"
    third_party.write_text("fonts")
    assert module.stage(web, into, third_party) == []
    assert (into / "index.html").read_text() == "<!doctype html>"
    assert (into / "assets" / "font.woff2").read_bytes() == b"woff2"
    # Only this build: a file of an earlier one is gone.
    assert not (into / "stale.js").exists()
    assert (into / "licenses" / "some-font.txt").read_text() == "OFL text"
    assert (into / "licenses" / "THIRD_PARTY_LICENSES").read_text() == "fonts"
    notices = (into / "licenses" / "npm-packages.txt").read_text()
    assert "react 19.0.0 (MIT)" in notices
    assert "MIT, Copyright Meta" in notices
    # A package with no licence file is named, with where it comes from.
    assert "bare 1.0.0 (MIT)" in notices
    assert "ships no licence file" in notices
    assert "https://example.com/bare.git" in notices
    # Dev packages are not bundled; fonts have their own texts.
    assert "eslint" not in notices
    assert "some-font" not in notices


def test_a_font_without_its_licence_text_stages_nothing(tmp_path: Path) -> None:
    module = _stage_module()
    into = tmp_path / "into"
    problems = module.stage(_web(tmp_path, font_licence=False), into)
    assert problems == [
        f"no licence text in {tmp_path / 'web' / 'dist' / 'licenses'} "
        "for the font package @fontsource/some-font"
    ]
    assert not into.exists()


def test_without_a_build_it_fails(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    module = _stage_module()
    web = tmp_path / "web"
    web.mkdir()
    assert module.main(["--web", str(web), "--into", str(tmp_path / "into")]) == 1
    assert "holds no build" in capsys.readouterr().err


def test_the_staged_packaged_and_served_paths_agree() -> None:
    module = _stage_module()
    relative = module.DEFAULT_INTO.relative_to(REPO_ROOT)
    pyproject = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text("utf-8"))
    assert pyproject["tool"]["hatch"]["build"]["artifacts"] == [f"/{relative}/"]
    assert run_console.PACKAGED_WEB == REPO_ROOT / relative
    # Git ignores the staged copy.
    assert f"/{relative}/" in (REPO_ROOT / ".gitignore").read_text().splitlines()


def _workflow(name: str) -> dict:
    return yaml.safe_load(
        (REPO_ROOT / ".github" / "workflows" / name).read_text(encoding="utf-8")
    )


@pytest.mark.parametrize(
    ("workflow", "job"), [("release.yml", "build"), ("quality.yml", "console-wheel")]
)
def test_the_wheel_builds_stage_the_client_and_smoke_test_it(
    workflow: str, job: str
) -> None:
    steps = _workflow(workflow)["jobs"][job]["steps"]
    runs = [s.get("run", "") for s in steps]
    stage = next(i for i, r in enumerate(runs) if STAGE in r)
    assert "npm ci" in runs[stage] and "npm run build" in runs[stage]
    assert steps[stage]["working-directory"] == "console/web"
    build = next(i for i, r in enumerate(runs) if r.startswith("uv build"))
    smoke = next(i for i, r in enumerate(runs) if SMOKE in r)
    assert stage < build < smoke
    assert any("setup-node" in s.get("uses", "") for s in steps[:stage])


def test_the_release_checks_both_artifacts_carry_the_client() -> None:
    steps = _workflow("release.yml")["jobs"]["build"]["steps"]
    (check,) = [
        s["run"]
        for s in steps
        if s.get("name") == "Check the artifacts' version and contents"
    ]
    assert "web=unified_kg_rag/application/cli/console/web" in check
    for f in (
        "index.html",
        "licenses/npm-packages.txt",
        "licenses/THIRD_PARTY_LICENSES",
    ):
        assert f in check
