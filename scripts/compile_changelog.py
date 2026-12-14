# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Print CHANGELOG.md with the changelog.d fragments rendered into [Unreleased].

Between releases each entry is a fragment in ``changelog.d/`` and the file's
``## [Unreleased]`` holds only towncrier's start marker (``[tool.towncrier]``
in pyproject.toml). This prints the file as the next ``towncrier build``
will write it, with ``[Unreleased]`` as its heading: towncrier's draft of
the fragments (``towncrier build --draft``) in place of the marker. It is
what the changelog tests check (``tests/fixtures/changelog.py``) and what
the release workflow's dry run reads its notes from. ``--check-empty`` fails
instead while a fragment is left (a tag push: the release cut builds them).

It fails when ``[Unreleased]`` holds anything but the marker: an entry is a
fragment (CONTRIBUTING.md, "Changelog entries").

Usage::

    python scripts/compile_changelog.py [--root DIR] [--output FILE]
    python scripts/compile_changelog.py --check-empty
"""

from __future__ import annotations

import argparse
import subprocess  # nosec B404 - towncrier on this repository, fixed argv
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
UNRELEASED = "Unreleased"
# towncrier's start_string ([tool.towncrier] in pyproject.toml).
MARKER = "<!-- towncrier release notes start -->"
FRAGMENTS = "changelog.d"
# The files of changelog.d that are not fragments.
NOT_FRAGMENTS = frozenset({"README.md", "template.md.j2"})


def fragments(root: Path = REPO_ROOT) -> list[Path]:
    """The changelog.d fragments of the next release."""
    directory = root / FRAGMENTS
    if not directory.is_dir():
        return []
    return sorted(
        p for p in directory.iterdir() if p.is_file() and p.name not in NOT_FRAGMENTS
    )


def draft(root: Path = REPO_ROOT) -> str:
    """The fragments as ``towncrier build`` writes them, without the version
    heading: the body of the next release's section ("" with none)."""
    if not fragments(root):
        return ""
    result = subprocess.run(  # nosec B603 - this interpreter, fixed argv
        [
            sys.executable,
            "-m",
            "towncrier",
            "build",
            "--draft",
            "--version",
            UNRELEASED,
        ],
        cwd=root,
        capture_output=True,
        text=True,
        check=True,
    )
    title, _, body = result.stdout.partition("\n")
    if not title.startswith(f"## [{UNRELEASED}]"):
        raise ValueError(f"towncrier's draft starts with {title!r}")
    # click.echo ends the draft with one more newline than the file gets.
    return body.removesuffix("\n")


def compiled(text: str, body: str) -> str:
    """``text`` (CHANGELOG.md) with ``body`` as its ``[Unreleased]`` entries
    and the start marker dropped."""
    heading = f"## [{UNRELEASED}]\n"
    placeholder = f"{heading}\n{MARKER}\n\n"
    if placeholder not in text:
        raise ValueError(
            f"CHANGELOG.md's [{UNRELEASED}] must hold only towncrier's start "
            f"marker ({MARKER}): write an entry as a changelog.d fragment"
        )
    return text.replace(placeholder, heading + (body or "\n"), 1)


def read(root: Path = REPO_ROOT) -> str:
    """CHANGELOG.md with the fragments rendered into ``[Unreleased]``."""
    text = (root / "CHANGELOG.md").read_text(encoding="utf-8")
    return compiled(text, draft(root))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", type=Path, default=REPO_ROOT)
    parser.add_argument("--output", type=Path, help="write here, not to stdout")
    parser.add_argument(
        "--check-empty",
        action="store_true",
        help="fail while a changelog.d fragment is left (after a release cut)",
    )
    args = parser.parse_args(argv)
    try:
        if args.check_empty:
            left = fragments(args.root)
            compiled((args.root / "CHANGELOG.md").read_text(encoding="utf-8"), "")
            if left:
                names = ", ".join(p.name for p in left)
                print(
                    f"compile_changelog: {len(left)} fragments not built into a "
                    f"release (towncrier build --version X.Y.Z): {names}",
                    file=sys.stderr,
                )
                return 1
            return 0
        text = read(args.root)
    except (ValueError, subprocess.CalledProcessError) as error:
        detail = getattr(error, "stderr", "") or ""
        print(f"compile_changelog: {error}\n{detail}".rstrip(), file=sys.stderr)
        return 1
    if args.output:
        args.output.write_text(text, encoding="utf-8")
    else:
        sys.stdout.write(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
