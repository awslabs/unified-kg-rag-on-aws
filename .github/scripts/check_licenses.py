# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Fail on any dependency licence that is not a reviewed one.

Reads ``pip-licenses --format=json`` output on stdin (run it in an environment
synced with every extra) and exits non-zero, naming each package, when a
package's licence is not one of the reviewed permissive licences
(:func:`permissive`: an SPDX expression of PERMISSIVE_IDS, or names of
PERMISSIVE_NAMES) and ALLOWED does not accept it for that package. So a
copyleft, source-available, proprietary or unlabeled licence fails, and so
does one written in a way nobody reviewed (free text, a misspelt id): the
check fails closed. Each ALLOWED entry names the licence strings reviewed for
the package (as pip-licenses reports them, or a licence text's SHA-256) and
why they are acceptable: the same package under another licence (a
relicence), or a new package of a reviewed family (another NVIDIA library),
fails until it is reviewed. Add an id, a name or an entry only after
reviewing the licence.

With ``--npm-lock console/web/package-lock.json`` it checks the console web
client's npm dependencies instead, from the lockfile's own license fields
(no network): the runtime ones, which the built client bundles; the
devDependencies only build and test it and are not redistributed.

Usage::

    pip-licenses --format=json | python check_licenses.py
    python check_licenses.py --npm-lock console/web/package-lock.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path
from typing import NamedTuple

# The SPDX licence ids reviewed as permissive (no copyleft, no field-of-use
# or source-available terms), compared case-insensitively as SPDX does. Weak
# copyleft (MPL-2.0) and the font licence OFL-1.1 (a modified font stays
# under the OFL, and the font may not be sold by itself) are not among them:
# each such package gets an explicit review below.
PERMISSIVE_IDS = frozenset(
    {
        "0BSD",
        "Apache-2.0",
        "BlueOak-1.0.0",
        "BSD-2-Clause",
        "BSD-3-Clause",
        "BSL-1.0",
        "CC-BY-4.0",
        "CC0-1.0",
        "CNRI-Python",
        "ISC",
        "MIT",
        "MIT-0",
        "MIT-CMU",
        "PSF-2.0",
        "Python-2.0",
        "Unlicense",
        "Zlib",
    }
)
# The SPDX licence exceptions reviewed: each only widens what its licence
# permits.
PERMISSIVE_EXCEPTIONS = frozenset({"LLVM-exception"})
# The licence names pip-licenses reports for a permissive licence without an
# SPDX id: a trove classifier's name ("License :: OSI Approved :: MIT
# License"), several joined by "; ", each of which must be one of these, or
# a License field that names one in words.
PERMISSIVE_NAMES = frozenset(
    {
        "MIT License",
        "BSD License",
        "Apache Software License",
        "ISC License (ISCL)",
        "Python Software Foundation License",
        "The Unlicense (Unlicense)",
        "Zope Public License",
        "Apache 2.0",
        "Apache 2.0 License",
        "Apache License 2.0",
        "BSD",
        "3-Clause BSD License",
    }
)
# An SPDX licence expression's tokens: parentheses, operators and ids.
_SPDX_TOKEN = re.compile(r"\s*(\(|\)|[A-Za-z0-9.+:-]+)")


class Review(NamedTuple):
    """A reviewed licence exception: the licences reviewed, and why."""

    # The licence strings pip-licenses reports for the package (its
    # License-Expression, else its licence classifiers joined by "; ", else
    # its License field, else UNKNOWN), compared with whitespace collapsed;
    # a licence text by "sha256:" and the SHA-256 of that collapsed text.
    licenses: frozenset[str]
    reason: str


# The NVIDIA CUDA runtime libraries torch pulls in for [cross-encoder], each
# under the licence its Linux x86_64 wheel of the locked version declares
# (as pip-licenses 5.5.5 reports it). Reviewed one by one: a new one, or one
# that changes its licence, fails until it is reviewed.
_NVIDIA_REASON = "NVIDIA CUDA runtime libraries, pulled in by torch in [cross-encoder]"
_NVIDIA = {
    "nvidia-cublas": "LicenseRef-NVIDIA-Proprietary",
    "nvidia-cuda-cccl": "LicenseRef-NVIDIA-Proprietary",
    "nvidia-cuda-cupti": "LicenseRef-NVIDIA-Proprietary",
    "nvidia-cuda-nvrtc": "LicenseRef-NVIDIA-Proprietary",
    "nvidia-cuda-runtime": "LicenseRef-NVIDIA-Proprietary",
    "nvidia-cudnn-cu13": "LicenseRef-NVIDIA-Proprietary",
    "nvidia-cufft": "LicenseRef-NVIDIA-Proprietary",
    "nvidia-cufile": "LicenseRef-NVIDIA-Proprietary",
    "nvidia-cusolver": "LicenseRef-NVIDIA-Proprietary",
    "nvidia-cusparse": "LicenseRef-NVIDIA-Proprietary",
    "nvidia-cusparselt-cu13": "NVIDIA Proprietary Software",
    "nvidia-nccl-cu13": "LicenseRef-NVIDIA-Proprietary",
    "nvidia-nvjitlink": "LicenseRef-NVIDIA-Proprietary",
    "nvidia-nvshmem-cu13": "LicenseRef-NVIDIA-Proprietary",
    "nvidia-nvtx": "LicenseRef-NVIDIA-Proprietary",
}

# The fonts the console's web client bundles, each under OFL-1.1 in its
# lockfile entry: served as the vendor ships them, with the licence text
# (console/web/public/licenses/, which stage_console_web.py requires in the
# build). A new font, or one of these under another licence, fails until it
# is reviewed.
_FONT_REASON = (
    "a font served unmodified, its OFL-1.1 text in console/web/public/licenses"
)
_FONTS = (
    "@fontsource-variable/atkinson-hyperlegible-mono",
    "@fontsource-variable/atkinson-hyperlegible-next",
    "@fontsource/jetbrains-mono",
    "pretendard",
    "pretendard-jp",
)

# name -> the review
ALLOWED = {
    "certifi": Review(
        frozenset({"Mozilla Public License 2.0 (MPL 2.0)", "MPL-2.0"}),
        "MPL-2.0 (weak, file-level copyleft), unmodified",
    ),
    "meteorjson": Review(
        frozenset({"MPL-2.0 AND (Apache-2.0 OR MIT)"}),
        "MPL-2.0 AND (Apache-2.0 OR MIT), unmodified: Trail of Bits' drop-in fork of"
        " orjson that langsmith and langgraph-sdk require (maintained until"
        " 2027-05-31)",
    ),
    "tqdm": Review(frozenset({"MPL-2.0 AND MIT"}), "MPL-2.0 AND MIT, unmodified"),
    **{
        name: Review(frozenset({licence}), _NVIDIA_REASON)
        for name, licence in _NVIDIA.items()
    },
    **{name: Review(frozenset({"OFL-1.1"}), _FONT_REASON) for name in _FONTS},
    "cuda-toolkit": Review(
        # cuda-toolkit carries no licence metadata.
        frozenset({"UNKNOWN"}),
        "NVIDIA CUDA toolkit metapackage, pulled in by torch in [cross-encoder]",
    ),
    "pypdfium2": Review(
        frozenset({"BSD-3-Clause, Apache-2.0, dependency licenses"}),
        "BSD-3-Clause and Apache-2.0; the PDFium binary's bundled libraries"
        " (FreeType under its FTL, ICU, libjpeg-turbo, libpng, zlib, lcms2,"
        " OpenJPEG, abseil) are permissive, and libstdc++ (GPL with the GCC"
        " runtime exception) ships only in its musl wheels",
    ),
    "ragas": Review(
        # The Apache License 2.0 text, its copyright line filled in.
        frozenset(
            {"sha256:a9dfe5e415c36dbda2f88b58d3d1260a03e34f84819ca39f7cb3f03c1ef0a411"}
        ),
        "the Apache-2.0 text as its License field",
    ),
    "tiktoken": Review(
        # The MIT License text, its copyright line filled in.
        frozenset(
            {"sha256:aade2bdb11e65b117a87c3893d9d5cc1351dcdbdb5072e4d4f32836c82e17f36"}
        ),
        "the MIT text as its License field",
    ),
}


def review(name: str) -> Review | None:
    """The ALLOWED entry for ``name`` (PEP 503-normalized), or None."""
    return ALLOWED.get(re.sub(r"[-_.]+", "-", name).lower())


def review_reason(name: str) -> str | None:
    """The reason ALLOWED gives for ``name``, or None."""
    entry = review(name)
    return entry.reason if entry is not None else None


def _collapse(license_: str) -> str:
    return " ".join(license_.split())


def accepted(name: str, license_: str) -> bool:
    """Whether ALLOWED reviewed ``name`` under this very licence."""
    entry = review(name)
    if entry is None:
        return False
    collapsed = _collapse(license_ or "UNKNOWN")
    digest = "sha256:" + hashlib.sha256(collapsed.encode("utf-8")).hexdigest()
    return bool({collapsed, digest} & {_collapse(r) for r in entry.licenses})


def permissive(license_: str) -> bool:
    """Whether ``license_`` is a reviewed permissive licence for any package:
    an SPDX expression whose every ``AND`` term (and one ``OR`` alternative
    at least) is a PERMISSIVE_IDS id, with a PERMISSIVE_EXCEPTIONS exception
    at most, or names of PERMISSIVE_NAMES joined by "; "."""
    collapsed = _collapse(license_)
    return bool(collapsed) and (
        all(name in PERMISSIVE_NAMES for name in collapsed.split("; "))
        or _spdx_permissive(collapsed) is True
    )


_IDS = {id_.lower() for id_ in PERMISSIVE_IDS}
_EXCEPTIONS = {id_.lower() for id_ in PERMISSIVE_EXCEPTIONS}


def _spdx_permissive(expression: str) -> bool | None:
    """Whether the SPDX expression ``expression`` is permissive, or None if
    it is no SPDX expression (free text, a classifier's name)."""
    tokens: list[str] = []
    position = 0
    while position < len(expression):
        match = _SPDX_TOKEN.match(expression, position)
        if match is None:
            return None
        tokens.append(match.group(1))
        position = match.end()
    operators = {"and", "or", "with"}

    def term(at: int) -> tuple[bool, int] | None:
        # A parenthesized expression, or an id with an optional exception.
        if at >= len(tokens):
            return None
        if tokens[at] == "(":
            inner = disjunction(at + 1)
            if inner is None or inner[1] >= len(tokens) or tokens[inner[1]] != ")":
                return None
            return inner[0], inner[1] + 1
        if tokens[at] == ")" or tokens[at].lower() in operators:
            return None
        allowed, at = tokens[at].lower() in _IDS, at + 1
        if at < len(tokens) and tokens[at].lower() == "with":
            if at + 1 >= len(tokens) or tokens[at + 1] in "()":
                return None
            allowed = allowed and tokens[at + 1].lower() in _EXCEPTIONS
            at += 2
        return allowed, at

    def conjunction(at: int) -> tuple[bool, int] | None:
        first = term(at)
        if first is None:
            return None
        allowed, at = first
        while at < len(tokens) and tokens[at].lower() == "and":
            nxt = term(at + 1)
            if nxt is None:
                return None
            allowed, at = allowed and nxt[0], nxt[1]
        return allowed, at

    def disjunction(at: int) -> tuple[bool, int] | None:
        first = conjunction(at)
        if first is None:
            return None
        allowed, at = first
        while at < len(tokens) and tokens[at].lower() == "or":
            nxt = conjunction(at + 1)
            if nxt is None:
                return None
            allowed, at = allowed or nxt[0], nxt[1]
        return allowed, at

    parsed = disjunction(0)
    if parsed is None or parsed[1] != len(tokens):
        return None
    return parsed[0]


def npm_packages(lock: dict[str, object]) -> list[dict[str, str]]:
    """The runtime packages of an npm lockfile (v2/v3) in pip-licenses' shape:
    every installed package not marked ``dev`` (nor a workspace link)."""
    found = []
    for path, entry in (lock.get("packages") or {}).items():  # type: ignore[attr-defined]
        if not path or entry.get("dev") or entry.get("link"):
            continue
        license_ = entry.get("license", "")
        found.append(
            {
                "Name": path.rsplit("node_modules/", 1)[-1],
                "Version": entry.get("version", ""),
                "License": (
                    license_ if isinstance(license_, str) else json.dumps(license_)
                ),
            }
        )
    return found


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--npm-lock", type=Path, help="check this npm lockfile's runtime packages"
    )
    args = parser.parse_args(argv)
    if args.npm_lock:
        packages = npm_packages(json.loads(args.npm_lock.read_text(encoding="utf-8")))
    else:
        packages = json.load(sys.stdin)
    if not packages:
        # An empty report means pip-licenses saw no environment, not that
        # every license passed.
        print("No packages to check: is the environment synced?")
        return 1
    denied = [
        p
        for p in packages
        if not permissive(p["License"]) and not accepted(p["Name"], p["License"])
    ]
    print(f"Checked {len(packages)} packages.")
    for package in denied:
        line = f"DENIED {package['Name']} {package['Version']}: {_collapse(package['License'])[:80]}"
        if (entry := review(package["Name"])) is not None:
            # Allowed by name, under another licence than the one reviewed.
            line += f" (reviewed only as: {'; '.join(sorted(entry.licenses))})"
        print(line)
    return 1 if denied else 0


if __name__ == "__main__":
    sys.exit(main())
