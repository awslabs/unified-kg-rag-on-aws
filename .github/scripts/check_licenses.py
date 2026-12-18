# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Fail on copyleft, source-available or unlabeled dependency licenses.

Reads ``pip-licenses --format=json`` output on stdin (run it in an environment
synced with every extra) and exits non-zero when a package's license matches
DENIED and ALLOWED does not accept it. Each ALLOWED entry names the licence
strings reviewed for the package (as pip-licenses reports them) and why they
are acceptable: the same package under another licence (a relicence), or a
new package of a reviewed family (another NVIDIA library), fails until it is
reviewed. Add or
widen one only after reviewing the license.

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
import json
import re
import sys
from pathlib import Path
from typing import NamedTuple

# Copyleft (strong and weak), source-available, non-commercial and
# proprietary terms. Weak copyleft is denied too so each such package gets an
# explicit review below. A short name may carry its version glued on, as free
# text writes it ("GPLv3", "LGPLv3+", "MPL2", "SSPLv1"), or as SPDX does
# ("GPL-3.0-only", "OSL-3.0", "CECILL-2.1", "Elastic-2.0").
DENIED = re.compile(
    r"\b(?:[AL]?GPL|MPL|EPL|CDDL|EUPL|SSPL|BUSL|OSL|ELv)(?=v?\d|\b)"
    r"|General Public License|Mozilla Public|Eclipse Public|Server Side Public"
    r"|Business Source|Open Software License|\bCeCILL|\bElastic License"
    r"|\bElastic-\d|Non-?Commercial|\bCC-BY(?:-SA)?-NC|\bPolyForm|\bSleepycat"
    r"|Commons Clause|Proprietary",
    re.IGNORECASE,
)
# pip-licenses reports a package without license metadata as UNKNOWN.
UNLABELED = {"UNKNOWN", ""}


class Review(NamedTuple):
    """A reviewed licence exception: the licences reviewed, and why."""

    # The licence strings pip-licenses reports for the package (its
    # License-Expression, else its licence classifiers joined by "; ", else
    # its License field, else UNKNOWN), compared with whitespace collapsed.
    licenses: frozenset[str]
    reason: str


# The NVIDIA CUDA runtime libraries torch pulls in for [cross-encoder], each
# under the licence its Linux x86_64 wheel of the locked version declares
# (as pip-licenses 5.5.5 reports it). Reviewed one by one: a new one, or one
# that changes its licence, fails until it is reviewed.
_NVIDIA_REASON = "NVIDIA CUDA runtime libraries, pulled in by torch in [cross-encoder]"
_NVIDIA = {
    "nvidia-cublas": "LicenseRef-NVIDIA-Proprietary",
    "nvidia-cuda-cupti": "Other/Proprietary License",
    "nvidia-cuda-nvrtc": "Other/Proprietary License",
    "nvidia-cuda-runtime": "LicenseRef-NVIDIA-Proprietary",
    "nvidia-cudnn-cu13": "LicenseRef-NVIDIA-Proprietary",
    "nvidia-cufft": "Other/Proprietary License",
    "nvidia-cufile": "Other/Proprietary License",
    "nvidia-curand": "Other/Proprietary License",
    "nvidia-cusolver": "Other/Proprietary License",
    "nvidia-cusparse": "Other/Proprietary License",
    "nvidia-cusparselt-cu13": "NVIDIA Proprietary Software",
    "nvidia-nccl-cu13": "LicenseRef-NVIDIA-Proprietary",
    "nvidia-nvjitlink": "LicenseRef-NVIDIA-Proprietary",
    "nvidia-nvshmem-cu13": "LicenseRef-NVIDIA-Proprietary",
    "nvidia-nvtx": "Other/Proprietary License",
}

# name -> the review
ALLOWED = {
    "certifi": Review(
        frozenset({"Mozilla Public License 2.0 (MPL 2.0)", "MPL-2.0"}),
        "MPL-2.0 (weak, file-level copyleft), unmodified",
    ),
    "orjson": Review(
        frozenset({"MPL-2.0 AND (Apache-2.0 OR MIT)"}),
        "MPL-2.0 AND (Apache-2.0 OR MIT), unmodified",
    ),
    "meteorjson": Review(
        frozenset({"MPL-2.0 AND (Apache-2.0 OR MIT)"}),
        "MPL-2.0 AND (Apache-2.0 OR MIT), unmodified: Trail of Bits' drop-in fork of"
        " orjson that langsmith requires (maintained until 2027-05-31)",
    ),
    "tqdm": Review(frozenset({"MPL-2.0 AND MIT"}), "MPL-2.0 AND MIT, unmodified"),
    **{
        name: Review(frozenset({licence}), _NVIDIA_REASON)
        for name, licence in _NVIDIA.items()
    },
    "cuda-toolkit": Review(
        # cuda-toolkit carries no licence metadata.
        frozenset({"UNKNOWN"}),
        "NVIDIA CUDA toolkit metapackage, pulled in by torch in [cross-encoder]",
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
    return entry is not None and _collapse(license_ or "UNKNOWN") in {
        _collapse(reviewed) for reviewed in entry.licenses
    }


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
        if (DENIED.search(p["License"]) or p["License"].strip() in UNLABELED)
        and not accepted(p["Name"], p["License"])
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
