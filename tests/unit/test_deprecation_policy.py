# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""A deprecated name is removed in the release CONTRIBUTING.md's deprecation
policy names (``REMOVED_IN``), and what warns of one says which release that
is, at the caller's line."""

from __future__ import annotations

import os
import subprocess
import sys
import tokenize
from collections.abc import Iterator
from pathlib import Path

import pytest
from packaging.version import Version

import unified_kg_rag
from tests.fixtures.changelog import read as read_changelog
from tests.fixtures.changelog import released_name
from tests.fixtures.changelog import section as changelog_section
from unified_kg_rag import __version__
from unified_kg_rag.shared.utils.deprecation import (
    REMOVED_IN,
    PackageDeprecationWarning,
    deprecation_message,
    warn_deprecated,
)

pytestmark = pytest.mark.unit

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_the_package_is_older_than_the_release_that_removes_them() -> None:
    # X.Y.0.dev0 is before X.Y.0: the release branch's version reaches it.
    assert Version(__version__) < Version(REMOVED_IN), (
        f"{__version__} is the release that removes the deprecated names: "
        "remove those CHANGELOG *Deprecated* lists, if any, and move "
        "REMOVED_IN to the release that removes the next ones"
    )


def _section(text: str, heading: str, level: str) -> str:
    """``heading``'s section of ``text``: up to the next heading of its
    ``level`` (``"## "``) or a higher one."""
    start = text.index(heading)
    ends = [
        found
        for marker in {"\n## ", f"\n{level}"}
        if (found := text.find(marker, start + len(heading))) != -1
    ]
    return text[start : min(ends, default=len(text))]


def test_the_policy_and_the_changelog_name_the_release() -> None:
    changelog = read_changelog()
    unreleased = changelog_section(changelog, released_name(changelog))
    if "### Deprecated" in unreleased:
        deprecated = _section(unreleased, "### Deprecated", "### ")
        assert f"removed in {REMOVED_IN}" in deprecated
    template = (REPO_ROOT / "changelog.d" / "template.md.j2").read_text("utf-8")
    assert f"is removed in {REMOVED_IN}" in template
    contributing = (REPO_ROOT / "CONTRIBUTING.md").read_text(encoding="utf-8")
    policy = _section(contributing, "### Deprecating a public name", "### ")
    assert f"removed in {REMOVED_IN}" in policy


# A caller of a deprecated field, which warns in the package's validator:
# ``warn_deprecated`` in a frame of the package under one of pydantic's.
_CALLER = """
import pydantic, unified_kg_rag
from unified_kg_rag.shared.utils.deprecation import deprecation_message, warn_deprecated

def frame(path, code, **names):
    exec(compile(code, path, "exec"), names)
    return names["called"]

inner = frame(
    unified_kg_rag.__file__,
    "def called(): warn(message)",
    warn=warn_deprecated,
    message=deprecation_message("old", "use new"),
)
outer = frame(pydantic.__file__, "def called(): inner()", inner=inner)
outer()
"""


@pytest.mark.parametrize("linked", [False, True], ids=["installed", "symlinked"])
def test_a_deprecation_names_the_caller_s_line_and_the_release(
    tmp_path: Path, linked: bool
) -> None:
    # Attributed to a frame of the package or pydantic, Python's default
    # filters hide it; through a symlinked venv or checkout the frames name
    # another path of the same file.
    import pydantic

    env = {k: v for k, v in os.environ.items() if k != "PYTHONWARNINGS"}
    if linked:
        for module in (unified_kg_rag, pydantic):
            package = Path(str(module.__file__)).resolve().parent
            (tmp_path / package.name).symlink_to(package, target_is_directory=True)
        env["PYTHONPATH"] = str(tmp_path)
    done = subprocess.run(
        [sys.executable, "-c", _CALLER],
        capture_output=True,
        text=True,
        env=env,
        timeout=120,
    )
    assert done.returncode == 0, done.stderr
    [shown] = [line for line in done.stderr.splitlines() if "Warning" in line]
    line = _CALLER.splitlines().index("outer()") + 1
    assert shown == (
        f"<string>:{line}: PackageDeprecationWarning: old is deprecated "
        f"(removed in {REMOVED_IN}): use new"
    )


def test_a_deprecation_outside_pytest_warns_fails_the_suite() -> None:
    # The suite's filterwarnings turn the package's deprecations into
    # errors, so an internal read of a deprecated name fails its test.
    with pytest.raises(PackageDeprecationWarning, match="old is deprecated"):
        warn_deprecated(deprecation_message("old", "use new"))
    assert issubclass(PackageDeprecationWarning, DeprecationWarning)


def _strings(path: Path) -> Iterator[tuple[int, str]]:
    """The string literals of ``path`` (an f-string's literal parts too)."""
    kinds = {tokenize.STRING, getattr(tokenize, "FSTRING_MIDDLE", tokenize.STRING)}
    with path.open("rb") as source:
        for token in tokenize.tokenize(source.readline):
            if token.type in kinds:
                yield token.start[0], token.string


def test_no_deprecation_text_is_written_by_hand() -> None:
    # Each goes through deprecation_message, which names REMOVED_IN: a
    # literal "is deprecated" elsewhere would not.
    package = REPO_ROOT / "unified_kg_rag"
    helper = package / "shared" / "utils" / "deprecation.py"
    by_hand = [
        f"{path.relative_to(REPO_ROOT)}:{line}"
        for path in sorted(package.rglob("*.py"))
        if path != helper
        for line, text in _strings(path)
        if "is deprecated" in text
    ]
    assert not by_hand, by_hand


def test_no_ini_warning_filter_names_a_package_class() -> None:
    # pytest imports an ini filter's category while it parses its config,
    # before pytest-cov starts measuring: naming a package class there runs
    # the package's import-time lines unmeasured (634 lines read as missing).
    # tests/conftest.py adds such filters in pytest_configure instead.
    import tomllib

    ini = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    filters = ini["tool"]["pytest"]["ini_options"].get("filterwarnings", [])
    # An ini filter is action:message:category:module:lineno.
    named = [
        entry
        for entry in filters
        if entry.split(":")[2:3] != []
        and entry.split(":")[2].strip().startswith(unified_kg_rag.__name__)
    ]
    assert named == [], f"move these filters to tests/conftest.py: {named}"
