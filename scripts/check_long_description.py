# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Check the built package description resolves on PyPI.

PyPI renders the description of a wheel's ``METADATA`` (an sdist's
``PKG-INFO``) and resolves no relative URL, so a repository-relative link or
image there is dead on the project page. pyproject.toml's
``[tool.hatch.metadata.hooks.fancy-pypi-readme]`` makes README.md's targets
absolute at build time; this script renders each given distribution's
description as twine and PyPI do (``readme_renderer``) and fails when:

- an ``href`` or ``src`` is not an absolute URL, other than an in-page
  fragment naming an id of the rendered page (the renderer's heading anchors);
- a link or image into this repository (:data:`BLOB_URL`, :data:`RAW_URL`)
  names no tracked file, or a heading id the file lacks (``check_docs.py``'s
  rules);
- an image points at a GitHub page (:data:`BLOB_URL`) instead of the raw file;
- the distributions' descriptions differ.

``.github/workflows/release.yml`` runs it on the built sdist and wheel;
``tests/unit/test_long_description.py`` covers it, and checks README.md through
the same rules without a build.

Usage:
    uv run --no-project --with 'readme-renderer[md]' \
        python scripts/check_long_description.py dist/*.tar.gz dist/*.whl
"""

from __future__ import annotations

import argparse
import importlib
import sys
import tarfile
import zipfile
from collections.abc import Iterable
from email.parser import Parser
from html.parser import HTMLParser
from pathlib import Path

from check_docs import REPO_URL, Report, _check_target, tracked_files

REPO_ROOT = Path(__file__).resolve().parents[1]
BLOB_URL = REPO_URL
RAW_URL = "https://raw.githubusercontent.com/awslabs/unified-kg-rag-on-aws/main/"
_ABSOLUTE = ("https://", "http://", "mailto:")


def description(path: Path) -> tuple[str, str]:
    """The ``(content type, description)`` of a wheel or sdist."""
    if path.suffix == ".whl":
        with zipfile.ZipFile(path) as wheel:
            (name,) = [
                n
                for n in wheel.namelist()
                if n.count("/") == 1 and n.endswith(".dist-info/METADATA")
            ]
            raw = wheel.read(name).decode("utf-8")
    elif path.name.endswith(".tar.gz"):
        with tarfile.open(path) as sdist:
            (member,) = [
                m
                for m in sdist.getmembers()
                if m.name.count("/") == 1 and m.name.endswith("/PKG-INFO")
            ]
            handle = sdist.extractfile(member)
            assert handle is not None
            raw = handle.read().decode("utf-8")
    else:
        raise ValueError(f"not a wheel or sdist: {path}")
    message = Parser().parsestr(raw)
    body = message.get_payload()
    assert isinstance(body, str)
    return message.get("Description-Content-Type", ""), body


class _Targets(HTMLParser):
    """Every ``href``/``src`` of a rendered page, and its element ids."""

    def __init__(self) -> None:
        super().__init__()
        self.targets: list[tuple[str, bool]] = []
        self.ids: set[str] = set()

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        for name, value in attrs:
            if value is None:
                continue
            if name in ("id", "name"):
                self.ids.add(value)
            elif name == "href" or (name == "src" and tag == "img"):
                self.targets.append((value, tag == "img"))


def html_targets(html: str) -> tuple[list[tuple[str, bool]], set[str]]:
    """The ``(target, is_image)`` pairs and the element ids of ``html``."""
    parser = _Targets()
    parser.feed(html)
    parser.close()
    return parser.targets, parser.ids


def problems(
    targets: Iterable[tuple[str, bool]],
    ids: set[str],
    root: Path = REPO_ROOT,
) -> list[str]:
    """Why each of ``targets`` would not resolve on the PyPI project page."""
    report = Report()
    tracked = {p.resolve() for p in tracked_files(root) if not p.is_symlink()}
    for target, image in targets:
        if target.startswith("#"):
            if target[1:] not in ids:
                report.failures.append(f"in-page fragment without its id: {target}")
        elif not target.startswith(_ABSOLUTE):
            report.failures.append(f"relative {'image' if image else 'link'}: {target}")
        elif image and target.startswith(BLOB_URL):
            report.failures.append(
                f"image on a GitHub page, not the raw file: {target}"
            )
        else:
            for base in (BLOB_URL, RAW_URL):
                if target.startswith(base):
                    _check_target(
                        root, root, target, target[len(base) :], root, report, tracked
                    )
    return report.failures


def render(text: str) -> str:
    """``text`` (Markdown) rendered as twine and PyPI render it."""
    try:
        # Not a dependency of the project: the release step installs it.
        renderer = importlib.import_module("readme_renderer.markdown")
    except ImportError as exc:
        raise SystemExit(
            "readme_renderer with its md extra is required: "
            "uv run --no-project --with 'readme-renderer[md]' ..."
        ) from exc
    html = renderer.render(text)
    if not isinstance(html, str):
        raise SystemExit("readme_renderer could not render the description")
    return html


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("dists", nargs="+", type=Path, help="sdist and wheel files")
    args = parser.parse_args(argv)
    found = {path: description(path) for path in args.dists}
    failures = []
    for path, (content_type, _) in found.items():
        if not content_type.startswith("text/markdown"):
            failures.append(f"{path.name}: content type {content_type!r}")
    if len({text for _, text in found.values()}) != 1:
        failures.append("the distributions' descriptions differ")
    targets, ids = html_targets(render(next(iter(found.values()))[1]))
    failures += problems(targets, ids)
    for failure in failures:
        print(failure, file=sys.stderr)
    if failures:
        return 1
    print(f"{len(targets)} links and images resolve in {len(found)} descriptions")
    return 0


if __name__ == "__main__":
    sys.exit(main())
