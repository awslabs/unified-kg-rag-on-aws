# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Changelog entries are towncrier fragments in changelog.d/.

``## [Unreleased]`` in CHANGELOG.md holds only towncrier's start marker:
each entry is a fragment ``<PR number>.<type>.md`` (``+<name>.<type>.md``
until the number is known), rendered in number order by
``changelog.d/template.md.j2`` (``scripts/compile_changelog.py`` for the
draft, ``towncrier build`` at a release). One file per entry, so two pull
requests no longer conflict over the file, and a new entry is appended, so
the *Upgrading* steps keep their numbers.
"""

from __future__ import annotations

import re
import shutil
import subprocess  # nosec B404 - git and towncrier in a temporary repository
import sys
import tomllib
from pathlib import Path

import pytest
import yaml

from tests.fixtures import changelog

pytestmark = pytest.mark.unit

REPO_ROOT = Path(__file__).resolve().parents[2]
_CONFIG = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text("utf-8"))["tool"][
    "towncrier"
]
TYPES = [t["directory"] for t in _CONFIG["type"]]
_NAME = re.compile(rf"^(?:\d+|\+[\w-]+)\.(?:{'|'.join(TYPES)})(?:\.\d+)?\.md$")


def test_unreleased_holds_no_hand_written_entry() -> None:
    text = (REPO_ROOT / "CHANGELOG.md").read_text(encoding="utf-8")
    assert f"## [Unreleased]\n\n{changelog.compiler().MARKER}\n\n## [" in text, (
        "CHANGELOG.md's [Unreleased] holds an entry: write it as a changelog.d "
        "fragment (CONTRIBUTING.md, Changelog entries)"
    )
    assert _CONFIG["start_string"] == f"{changelog.compiler().MARKER}\n"


def test_every_fragment_is_named_for_its_pull_request_and_type() -> None:
    names = [p.name for p in changelog.compiler().fragments()]
    bad = [n for n in names if not _NAME.match(n)]
    assert not bad, f"name fragments <PR number>.<type>.md (types {TYPES}): {bad}"


def test_a_fragment_is_the_entry_text_alone() -> None:
    # The template writes the bullet or the step number and the indentation.
    for path in changelog.compiler().fragments():
        text = path.read_text(encoding="utf-8")
        assert text.strip(), path.name
        assert not re.match(r"(?:- |\d+\. )", text), f"{path.name}: drop the bullet"
        assert not re.search(r"^\s+\S", text, re.M), f"{path.name}: drop the indent"


def _newest_release(text: str) -> str:
    match = re.search(r"^## \[(\d+\.\d+\.\d+)\] - ", text, re.M)
    assert match
    return match.group(1)


def test_the_upgrading_steps_start_from_the_newest_release() -> None:
    template = (REPO_ROOT / _CONFIG["template"]).read_text(encoding="utf-8")
    (lead,) = re.findall(r"From (\d+\.\d+\.\d+)\.", template)
    text = (REPO_ROOT / "CHANGELOG.md").read_text(encoding="utf-8")
    assert lead == _newest_release(text), "move the template's From X.Y.Z."


def _repository(tmp_path: Path, fragments: dict[str, str]) -> Path:
    root = tmp_path / "repo"
    (root / "changelog.d").mkdir(parents=True)
    shutil.copy(REPO_ROOT / "pyproject.toml", root)
    shutil.copy(REPO_ROOT / _CONFIG["template"], root / "changelog.d")
    (root / "unified_kg_rag").mkdir()
    shutil.copy(REPO_ROOT / "unified_kg_rag" / "__init__.py", root / "unified_kg_rag")
    (root / "CHANGELOG.md").write_text(
        "# Changelog\n\n## [Unreleased]\n\n<!-- towncrier release notes start -->\n\n"
        "## [0.4.0] - 2026-12-02\n\n### Fixed\n\n- Old.\n\n"
        "[Unreleased]: https://example.invalid/compare/v0.4.0...HEAD\n",
        encoding="utf-8",
    )
    for name, text in fragments.items():
        (root / "changelog.d" / name).write_text(text, encoding="utf-8")
    for argv in (
        ["init", "-q"],
        ["add", "-A"],
        ["-c", "user.email=ci@example.com", "-c", "user.name=CI", "commit", "-qm", "x"],
    ):
        subprocess.run(["git", *argv], cwd=root, check=True)  # nosec B603 B607
    return root


_FRAGMENTS = {
    "1131.upgrading.md": "Second step,\nwrapped.\n",
    "1130.upgrading.md": "First step.\n",
    "1132.fixed.md": "A later fix.\n",
    "1129.fixed.md": "An earlier fix with a\ncontinuation line.\n",
    "1129.added.md": "A feature.\n",
}
# The release step moves the template's release.
_LEAD = re.findall(
    r"From \d+\.\d+\.\d+\..*",
    (REPO_ROOT / _CONFIG["template"]).read_text(encoding="utf-8"),
)[-1]
_SECTION = (
    f"\n### Upgrading\n\n{_LEAD}\n1. First step.\n2. Second step,\n   wrapped.\n"
    "\n### Added\n\n- A feature.\n"
    "\n### Fixed\n\n- An earlier fix with a\n  continuation line.\n- A later fix.\n\n"
)


def test_the_fragments_render_in_number_order_into_unreleased(tmp_path: Path) -> None:
    root = _repository(tmp_path, _FRAGMENTS)
    text = changelog.read(root)
    assert changelog.section(text, "Unreleased") == f"## [Unreleased]\n{_SECTION}"
    assert changelog.released_name(text) == "Unreleased"


def test_without_fragments_unreleased_is_empty(tmp_path: Path) -> None:
    root = _repository(tmp_path, {})
    text = changelog.read(root)
    assert "towncrier" not in text
    assert changelog.released_name(text) == "0.4.0"


def test_a_hand_written_entry_fails_the_compile(tmp_path: Path) -> None:
    root = _repository(tmp_path, {})
    path = root / "CHANGELOG.md"
    path.write_text(
        path.read_text().replace("## [Unreleased]\n", "## [Unreleased]\n\n- Typed.\n"),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="changelog.d fragment"):
        changelog.read(root)
    assert changelog.compiler().main(["--root", str(root)]) == 1


def test_the_release_cut_writes_the_section_under_unreleased(tmp_path: Path) -> None:
    root = _repository(tmp_path, _FRAGMENTS)
    compiler = changelog.compiler()
    assert compiler.main(["--root", str(root), "--check-empty"]) == 1
    subprocess.run(  # nosec B603 - this interpreter, fixed argv
        [sys.executable, "-m", "towncrier", "build", "--version", "0.5.0"]
        + ["--date", "2026-12-20", "--yes"],
        cwd=root,
        check=True,
        capture_output=True,
    )
    text = (root / "CHANGELOG.md").read_text(encoding="utf-8")
    # The layout a hand-made cut had: an empty [Unreleased] (with the
    # marker), then the release's section.
    assert text.startswith(
        "# Changelog\n\n## [Unreleased]\n\n<!-- towncrier release notes start -->\n\n"
        f"## [0.5.0] - 2026-12-20\n{_SECTION}## [0.4.0] - 2026-12-02\n"
    )
    assert compiler.fragments(root) == []
    assert compiler.main(["--root", str(root), "--check-empty"]) == 0
    assert changelog.released_name(changelog.read(root)) == "0.5.0"


def _workflow(name: str) -> dict:
    return yaml.safe_load(
        (REPO_ROOT / ".github" / "workflows" / name).read_text(encoding="utf-8")
    )


def _locked_towncrier() -> str:
    lock = tomllib.loads((REPO_ROOT / "uv.lock").read_text(encoding="utf-8"))
    (version,) = [p["version"] for p in lock["package"] if p["name"] == "towncrier"]
    return str(version)


def test_ci_checks_a_pull_request_adds_a_fragment() -> None:
    workflow = _workflow("changelog.yml")
    triggers = workflow.get("on", workflow.get(True))
    # Adding or removing the label re-runs the check.
    assert {"labeled", "unlabeled"} <= set(triggers["pull_request"]["types"])
    job = workflow["jobs"]["changelog"]
    assert "'skip-changelog'" in job["if"]
    runs = " ".join(s.get("run", "") for s in job["steps"])
    assert f"towncrier=={_locked_towncrier()} check --compare-with" in runs
    assert job["steps"][0]["with"]["fetch-depth"] == 0


def test_the_release_reads_the_fragments_and_a_tag_needs_none_left() -> None:
    steps = _workflow("release.yml")["jobs"]["build"]["steps"]
    (notes,) = [
        s["run"]
        for s in steps
        if "changelog_section.py" in s.get("run", "")
        and "release-notes.md" in s.get("run", "")
    ]
    assert f"towncrier=={_locked_towncrier()}" in notes
    assert "python scripts/compile_changelog.py" in notes
    # A tag push fails while a fragment is left, before it reads the notes.
    push = notes.split("else", 1)[0]
    assert push.index("--check-empty") < push.index("changelog_section.py")
    assert notes.count('"${compile[@]}" --output "$changelog"') == 2
    assert '--changelog "$changelog"' in notes
