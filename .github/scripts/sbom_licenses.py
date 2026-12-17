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

With ``--npm-lock console/web/package-lock.json`` it also adds a component
for each npm package the console's web client bundles (the runtime packages
stage_console_web.py stages into the wheel, fonts included): name and scope,
version, ``pkg:npm`` purl, the lockfile's declared licence and its
``resolved`` tarball with the ``integrity`` hash. uv's export knows only
uv.lock, and the wheel serves that JavaScript too.

Usage::

    pip-licenses --format=json > licenses.json
    python sbom_licenses.py SBOM.cdx.json licenses.json --version 0.3.0 \
        --npm-lock console/web/package-lock.json
"""

from __future__ import annotations

import argparse
import base64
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
# A single SPDX licence identifier (an npm lockfile's usual ``license``);
# anything else is written as a licence expression.
_SPDX_ID = re.compile(r"^[A-Za-z0-9.+-]+$")
# npm's integrity algorithms -> CycloneDX hash algorithms.
_NPM_HASHES = {
    "sha512": "SHA-512",
    "sha384": "SHA-384",
    "sha256": "SHA-256",
    "sha1": "SHA-1",
}
NPM_LOCK_PROPERTY = "unified-kg-rag:npm-lockfile"


def normalize(name: str) -> str:
    """PEP 503 name normalization."""
    return re.sub(r"[-_.]+", "-", name).lower()


def _sibling(name: str) -> ModuleType:
    """The script ``name``.py beside this one."""
    path = Path(__file__).resolve().with_name(f"{name}.py")
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _check_licenses() -> ModuleType:
    """check_licenses.py beside this script: its reviewed licence exceptions."""
    return _sibling("check_licenses")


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


def _npm_licence(declared: str) -> list[dict[str, object]]:
    if not declared.strip():
        return []
    if _SPDX_ID.match(declared):
        return [{"license": {"id": declared}}]
    return [{"expression": declared}]


def _npm_hashes(integrity: str) -> list[dict[str, str]]:
    """An npm ``integrity`` (SRI: ``alg-base64`` ...) as CycloneDX hashes."""
    hashes = []
    for token in integrity.split():
        alg, _, digest = token.partition("-")
        if alg in _NPM_HASHES and digest:
            content = base64.b64decode(digest).hex()
            hashes.append({"alg": _NPM_HASHES[alg], "content": content})
    return hashes


def add_npm_components(sbom: dict, lock: dict, lock_name: str) -> list[str]:
    """Add one component per runtime package of the npm ``lock`` (what the
    console's web client bundles); return those without a declared licence."""
    entries = lock.get("packages") or {}
    unlabeled = []
    for package in _sibling("stage_console_web").bundled_packages(lock):
        full, version = package["name"], package["version"]
        scope, _, name = full.rpartition("/")
        component: dict[str, object] = {
            "type": "library",
            "bom-ref": f"npm:{full}@{version}",
            "name": name,
            "version": version,
            "purl": f"pkg:npm/{full.replace('@', '%40')}@{version}",
            "properties": [{"name": NPM_LOCK_PROPERTY, "value": lock_name}],
        }
        if scope:
            component["group"] = scope
        if licences := _npm_licence(package["license"]):
            component["licenses"] = licences
        else:
            unlabeled.append(f"{full} {version}")
        entry = entries.get(package["path"], {})
        if resolved := entry.get("resolved"):
            reference: dict[str, object] = {"type": "distribution", "url": resolved}
            if hashes := _npm_hashes(entry.get("integrity", "")):
                reference["hashes"] = hashes
            component["externalReferences"] = [reference]
        sbom.setdefault("components", []).append(component)
        sbom.setdefault("dependencies", []).append({"ref": component["bom-ref"]})
    return unlabeled


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("sbom", type=Path, help="CycloneDX JSON, rewritten in place")
    parser.add_argument("licenses", type=Path, help="pip-licenses --format=json")
    parser.add_argument("--version", required=True, help="the package version")
    parser.add_argument(
        "--npm-lock",
        type=Path,
        help="also list this npm lockfile's runtime packages (the console client)",
    )
    args = parser.parse_args(argv)
    sbom = json.loads(args.sbom.read_text(encoding="utf-8"))
    licenses = json.loads(args.licenses.read_text(encoding="utf-8"))
    missing = add_licenses(sbom, licenses, args.version)
    total = len(sbom.get("components", []))
    print(f"licences for {total - len(missing)} of {total} components")
    for line in missing.lines():
        print(line, file=sys.stderr)
    if args.npm_lock:
        lock = json.loads(args.npm_lock.read_text(encoding="utf-8"))
        before = len(sbom.get("components", []))
        unlabeled = add_npm_components(sbom, lock, args.npm_lock.as_posix())
        added = len(sbom["components"]) - before
        if not added:
            # The wheel always bundles the client: an empty list means the
            # wrong file, not a client without dependencies.
            print(f"no runtime npm packages in {args.npm_lock}", file=sys.stderr)
            return 1
        print(f"npm packages from {args.npm_lock}: {added}")
        if unlabeled:
            print(
                "npm packages without a declared licence: " + ", ".join(unlabeled),
                file=sys.stderr,
            )
    args.sbom.write_text(json.dumps(sbom, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
