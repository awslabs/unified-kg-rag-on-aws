# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Stage the console's built web client into the package, for the wheel.

Copies ``console/web/dist`` (``npm ci && npm run build``) to
``unified_kg_rag/application/cli/console/web``, where an installed
``run-console`` serves it from and ``[tool.hatch.build] artifacts`` packages
it (git ignores the copy). The client redistributes what it bundles, so the
copy carries the licences: it fails unless every font package the client
bundles (OFL-1.1 in the lockfile) has its licence text in the build's
``licenses/``, and writes ``licenses/npm-packages.txt`` with each other
bundled npm package's name, version, declared licence and licence file text
(from ``node_modules``; a package that ships no licence file is named as
such, with its repository). The repository's THIRD_PARTY_LICENSES goes with
them.

Usage::

    python stage_console_web.py [--web console/web] [--into DIR]

Exit status 0 when staged, 1 when the build or a font licence is missing.
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_WEB = REPO_ROOT / "console" / "web"
DEFAULT_INTO = REPO_ROOT / "unified_kg_rag" / "application" / "cli" / "console" / "web"
THIRD_PARTY = REPO_ROOT / "THIRD_PARTY_LICENSES"
# A font package's licence in the lockfile: its text must be in the build.
FONT_LICENSE = "OFL-1.1"
NPM_NOTICES = "npm-packages.txt"
_LICENSE_FILE = re.compile(r"(?i)^(licen[cs]e|copying)(\.(md|txt))?$")


def bundled_packages(lock: dict[str, object]) -> list[dict[str, str]]:
    """The lockfile's runtime packages (not ``dev``, not a workspace link):
    name, version, declared licence and install path, in lockfile order."""
    found = []
    for path, entry in (lock.get("packages") or {}).items():  # type: ignore[attr-defined]
        if not path or entry.get("dev") or entry.get("link"):
            continue
        declared = entry.get("license", "")
        found.append(
            {
                "name": path.rsplit("node_modules/", 1)[-1],
                "version": str(entry.get("version", "")),
                "license": (
                    declared if isinstance(declared, str) else json.dumps(declared)
                ),
                "path": path,
            }
        )
    return found


def _font_licence(build: Path, name: str) -> Path:
    # public/licenses/<package name without its scope>.txt (gen-fonts.mjs).
    return build / "licenses" / f"{name.rsplit('/', 1)[-1]}.txt"


def missing_font_licences(build: Path, packages: list[dict[str, str]]) -> list[str]:
    return [
        p["name"]
        for p in packages
        if p["license"] == FONT_LICENSE
        and not _font_licence(build, p["name"]).is_file()
    ]


def _repository(package_json: Path) -> str:
    try:
        data = json.loads(package_json.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return ""
    repository = data.get("repository", "")
    if isinstance(repository, dict):
        repository = repository.get("url", "")
    return str(repository or data.get("homepage", ""))


def npm_notices(web: Path, packages: list[dict[str, str]]) -> str:
    """The licence texts of the bundled packages other than the fonts (whose
    texts are the build's own ``licenses/*.txt``)."""
    parts = [
        "Licences of the npm packages bundled in the console's web client\n"
        "(console/web/package-lock.json, runtime packages; the fonts' licences\n"
        "are the other files of this directory).\n"
    ]
    for package in packages:
        if package["license"] == FONT_LICENSE:
            continue
        directory = web / package["path"]
        files = (
            sorted(
                f
                for f in directory.iterdir()
                if f.is_file() and _LICENSE_FILE.match(f.name)
            )
            if directory.is_dir()
            else []
        )
        header = f"{package['name']} {package['version']} ({package['license']})"
        rule = "-" * 78
        if files:
            text = "\n".join(f.read_text(encoding="utf-8").strip() for f in files)
        else:
            source = _repository(directory / "package.json") or "no repository named"
            text = f"The package ships no licence file; its package.json declares {package['license']} ({source})."
        parts.append(f"{rule}\n{header}\n{rule}\n{text}\n")
    return "\n".join(parts)


def stage(web: Path, into: Path, third_party: Path = THIRD_PARTY) -> list[str]:
    """Copy ``web``'s build to ``into`` with the licences; the problems found
    instead (nothing is staged then)."""
    build = web / "dist"
    if not (build / "index.html").is_file():
        return [f"{build} holds no build (cd {web} && npm ci && npm run build)"]
    lock = json.loads((web / "package-lock.json").read_text(encoding="utf-8"))
    packages = bundled_packages(lock)
    if missing := missing_font_licences(build, packages):
        return [
            f"no licence text in {build / 'licenses'} for the font package {name}"
            for name in missing
        ]
    notices = npm_notices(web, packages)
    if into.exists():
        shutil.rmtree(into)
    shutil.copytree(build, into)
    (into / "licenses" / NPM_NOTICES).write_text(notices, encoding="utf-8")
    shutil.copyfile(third_party, into / "licenses" / third_party.name)
    return []


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--web", type=Path, default=DEFAULT_WEB, help="the client's directory"
    )
    parser.add_argument(
        "--into", type=Path, default=DEFAULT_INTO, help="where to stage it"
    )
    args = parser.parse_args(argv)
    problems = stage(args.web, args.into)
    for problem in problems:
        print(f"stage_console_web: {problem}", file=sys.stderr)
    if problems:
        return 1
    files = sum(1 for f in args.into.rglob("*") if f.is_file())
    print(f"staged {files} files in {args.into}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
