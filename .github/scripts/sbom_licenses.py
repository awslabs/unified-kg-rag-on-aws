# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Add licences and the root component's version to a CycloneDX SBOM.

``uv export --format cyclonedx1.5`` lists every locked package with its
hashes but no licence, and its root component has no version. This reads the
licences of an environment synced from the same lock (``pip-licenses
--format=json``, as the licenses workflow runs it) and writes each matching
component's licence into the SBOM in place, matched by normalized name and
version. The root component gets the package version, its purl and its own
licence. A component left without one is listed on stderr, by why: the
environment does not hold it (an environment marker of another platform or
Python), or holds it without licence metadata (pip-licenses' UNKNOWN), with
the reason check_licenses.py's licence review gives for the package, or a
note that it has none.

Usage::

    pip-licenses --format=json > licenses.json
    python sbom_licenses.py SBOM.cdx.json licenses.json --version 0.3.0
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from types import ModuleType

# The project's own licence (pyproject.toml `license`); the project is not
# installed in the synced environment, so pip-licenses does not list it.
PROJECT_LICENSE = "Apache-2.0"
# pip-licenses reports a package without licence metadata as UNKNOWN.
UNLABELED = {"UNKNOWN", ""}


def normalize(name: str) -> str:
    """PEP 503 name normalization."""
    return re.sub(r"[-_.]+", "-", name).lower()


def _check_licenses() -> ModuleType:
    """check_licenses.py beside this script: its reviewed licence exceptions."""
    path = Path(__file__).resolve().with_name("check_licenses.py")
    spec = importlib.util.spec_from_file_location("check_licenses", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@dataclass
class Missing:
    """The components left without a licence, by why."""

    # Not installed in the synced environment (another platform's marker).
    not_installed: list[str] = field(default_factory=list)
    # Installed, without licence metadata: "name version" -> review reason.
    unlabeled: dict[str, str | None] = field(default_factory=dict)

    def __len__(self) -> int:
        return len(self.not_installed) + len(self.unlabeled)

    def lines(self) -> list[str]:
        """The stderr report, one line per kind."""
        found = []
        if self.not_installed:
            found.append(
                "not installed in the synced environment (an environment marker "
                "of another platform or Python; no licence): "
                + ", ".join(self.not_installed)
            )
        if self.unlabeled:
            found.append(
                "installed, without licence metadata (no licence): "
                + ", ".join(
                    (
                        f"{package} (licence review: {reason})"
                        if reason is not None
                        else f"{package} (no licence review in "
                        ".github/scripts/check_licenses.py)"
                    )
                    for package, reason in self.unlabeled.items()
                )
            )
        return found


def add_licenses(sbom: dict, licenses: list[dict[str, str]], version: str) -> Missing:
    """Write the licences into ``sbom``; return the components left without."""
    installed = {(normalize(p["Name"]), p["Version"]): p for p in licenses}
    review_reason = _check_licenses().review_reason
    missing = Missing()
    for component in sbom.get("components", []):
        name, at = component["name"], component.get("version", "")
        package = installed.get((normalize(name), at))
        if package is None:
            missing.not_installed.append(f"{name} {at}")
        elif package.get("License", "") in UNLABELED:
            missing.unlabeled[f"{name} {at}"] = review_reason(normalize(name))
        else:
            component["licenses"] = [{"license": {"name": package["License"]}}]
    root = sbom["metadata"]["component"]
    root["version"] = version
    root["purl"] = f"pkg:pypi/{normalize(root['name'])}@{version}"
    root["licenses"] = [{"license": {"id": PROJECT_LICENSE}}]
    return missing


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("sbom", type=Path, help="CycloneDX JSON, rewritten in place")
    parser.add_argument("licenses", type=Path, help="pip-licenses --format=json")
    parser.add_argument("--version", required=True, help="the package version")
    args = parser.parse_args(argv)
    sbom = json.loads(args.sbom.read_text(encoding="utf-8"))
    licenses = json.loads(args.licenses.read_text(encoding="utf-8"))
    missing = add_licenses(sbom, licenses, args.version)
    args.sbom.write_text(json.dumps(sbom, indent=2) + "\n", encoding="utf-8")
    total = len(sbom.get("components", []))
    print(f"licences for {total - len(missing)} of {total} components")
    for line in missing.lines():
        print(line, file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
