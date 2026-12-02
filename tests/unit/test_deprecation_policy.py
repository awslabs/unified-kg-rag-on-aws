# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""The deprecated names are removed in the release CONTRIBUTING.md's
deprecation policy names (``REMOVED_IN``), and every place a user reads of
them says which release that is."""

from __future__ import annotations

import re
import tokenize
from collections.abc import Iterator
from pathlib import Path

import pytest
from packaging.version import Version

import unified_kg_rag
from tests.fixtures.changelog import released_name
from tests.fixtures.changelog import section as changelog_section
from unified_kg_rag import __version__
from unified_kg_rag.application.retrieval.rag_chain import RAGInput
from unified_kg_rag.domain.models.config._migration import (
    DEPRECATED_KEYS,
    deprecated_key_warning,
)
from unified_kg_rag.domain.models.namespace import (
    DEPRECATED_NAMESPACE_NAMES,
    deprecated_namespace_warning,
)
from unified_kg_rag.shared.utils.deprecation import REMOVED_IN

pytestmark = pytest.mark.unit

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_the_package_is_older_than_the_release_that_removes_them() -> None:
    # 0.5.0.dev0 is before 0.5.0: the release branch's version reaches it.
    assert Version(__version__) < Version(REMOVED_IN), (
        f"{__version__} is the release that removes the deprecated names: "
        "remove them (CHANGELOG *Deprecated* lists them) and move REMOVED_IN "
        "to the release that removes the next ones"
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


def test_the_docs_name_the_release() -> None:
    changelog = (REPO_ROOT / "CHANGELOG.md").read_text(encoding="utf-8")
    unreleased = changelog_section(changelog, released_name(changelog))
    if "### Deprecated" in unreleased:
        deprecated = _section(unreleased, "### Deprecated", "### ")
        assert f"removed in {REMOVED_IN}" in deprecated
    contributing = (REPO_ROOT / "CONTRIBUTING.md").read_text(encoding="utf-8")
    policy = _section(contributing, "### Deprecating a public name", "### ")
    assert f"removed in {REMOVED_IN}" in policy
    operations = (REPO_ROOT / "docs" / "operations.md").read_text(encoding="utf-8")
    upgrading = _section(operations, "## Upgrading the library", "## ")
    assert f"removed in {REMOVED_IN}" in upgrading


# The root's renamed names (TransientRetryConfig -> RetryPolicy).
_RENAMED = unified_kg_rag._RENAMED


def _removed_lists(changelog: str) -> str:
    """The *Deprecated* subsections, of ``[Unreleased]`` and every release,
    that name ``REMOVED_IN`` as the release removing their names: where a
    name stays listed, in the notes of the release that deprecated it, until
    that release removes it. A section with no *Deprecated* (most of a
    cycle's ``[Unreleased]``, a patch release) lists none."""
    names = re.findall(r"^## \[([^\]]+)\]", changelog, re.M)
    sections = (changelog_section(changelog, name) for name in names)
    lists = (
        _section(text, "### Deprecated", "### ")
        for text in sections
        if "### Deprecated" in text
    )
    # Not a later release that starts with it (0.5.0.1, 0.5.01).
    removes = re.compile(rf"removed in {re.escape(REMOVED_IN)}(?!\w|\.\w)")
    return "\n".join(text for text in lists if removes.search(text))


def _unlisted(deprecated: str, names: list[str]) -> list[str]:
    """The ``names`` no code span of ``deprecated`` lists; ``RAGInput.suffix``
    lists ``suffix``."""
    named = {
        token
        for span in re.findall(r"`([^`]*)`", deprecated)
        for token in re.split(r"[^\w.\-]+", span)
    }
    return [
        name
        for name in names
        if not any(t == name or t.endswith(f".{name}") for t in named)
    ]


def test_the_deprecated_section_lists_every_deprecated_key_and_name() -> None:
    # The release that removes the names works from this list.
    changelog = (REPO_ROOT / "CHANGELOG.md").read_text(encoding="utf-8")
    names = [*DEPRECATED_KEYS, *DEPRECATED_NAMESPACE_NAMES, *_RENAMED]
    missing = _unlisted(_removed_lists(changelog), names)
    assert (
        not missing
    ), f"no CHANGELOG *Deprecated* that says removed in {REMOVED_IN} lists {missing}"


_RELEASED = f"""## [0.9.0] - 2026-01-01

### Deprecated
Each name below is removed in {REMOVED_IN}.

- `old.key` and `RAGInput.suffix` warn.

### Fixed
- `old.key` loads.

## [0.8.0] - 2025-01-01

### Deprecated
Each name below is removed in 9.9.8.

- `older.key` warns.
"""


@pytest.mark.parametrize(
    "unreleased",
    [
        "",
        "### Fixed\n- A removal keeps a community (#999).\n",
        f"### Deprecated\nEach is removed in {REMOVED_IN}.1.\n\n- `new.key` warns.\n",
    ],
    ids=["after-the-cut", "a-fix-of-the-cycle", "another-release-s-list"],
)
def test_the_lists_are_read_from_the_release_that_deprecated_the_names(
    unreleased: str,
) -> None:
    # Early in a cycle (or in a patch release) the section being released
    # has no *Deprecated*: the names stay listed where they were deprecated.
    changelog = f"## [Unreleased]\n\n{unreleased}\n{_RELEASED}"
    deprecated = _removed_lists(changelog)
    assert _unlisted(deprecated, ["old.key", "suffix"]) == []
    # A list naming another release does not count.
    assert _unlisted(deprecated, ["older.key", "new.key"]) == ["older.key", "new.key"]


def test_a_name_no_list_names_is_reported() -> None:
    changelog = f"## [Unreleased]\n\n### Fixed\n- `gone.key` loads.\n\n{_RELEASED}"
    assert _unlisted(_removed_lists(changelog), ["gone.key"]) == ["gone.key"]


def test_every_deprecation_text_names_the_release() -> None:
    removed = f"(removed in {REMOVED_IN})"
    for key in DEPRECATED_KEYS:
        assert removed in deprecated_key_warning(key), key
    for name in DEPRECATED_NAMESPACE_NAMES:
        assert removed in deprecated_namespace_warning(name), name
    for name in _RENAMED:
        with pytest.warns(DeprecationWarning, match=re.escape(removed)):
            getattr(unified_kg_rag, name)
    with pytest.warns(DeprecationWarning, match=re.escape(removed)):
        RAGInput(query="q", enable_thinking=True)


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
