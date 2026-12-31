# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
""".github/scripts/check_licenses.py over the console's npm lockfile.

The web client bundles its runtime npm dependencies; their licenses went
unchecked while the Python dependencies' were. The lockfile's own license
fields are read (no network), devDependencies left out.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import re
import sys
from pathlib import Path
from types import ModuleType

import pytest
import yaml

pytestmark = pytest.mark.unit

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT = REPO_ROOT / ".github" / "scripts" / "check_licenses.py"


def _load() -> ModuleType:
    spec = importlib.util.spec_from_file_location("check_licenses", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


check_licenses = _load()


def _lock(tmp_path: Path, **packages: dict[str, object]) -> Path:
    lock = {
        "lockfileVersion": 3,
        "packages": {
            "": {"name": "console-web", "license": "Apache-2.0"},
            **{f"node_modules/{name}": entry for name, entry in packages.items()},
        },
    }
    path = tmp_path / "package-lock.json"
    path.write_text(json.dumps(lock), encoding="utf-8")
    return path


def test_runtime_packages_are_read_without_dev_or_links(tmp_path: Path) -> None:
    lock = json.loads(
        _lock(
            tmp_path,
            react={"version": "19.0.0", "license": "MIT"},
            vite={"version": "7.0.0", "license": "MIT", "dev": True},
            local={"link": True},
        ).read_text(encoding="utf-8")
    )
    lock["packages"]["node_modules/a/node_modules/b"] = {
        "version": "1.0.0",
        "license": "ISC",
    }
    assert check_licenses.npm_packages(lock) == [
        {"Name": "react", "Version": "19.0.0", "License": "MIT"},
        {"Name": "b", "Version": "1.0.0", "License": "ISC"},
    ]


@pytest.mark.parametrize(
    ("entry", "status"),
    [
        ({"version": "1.0.0", "license": "MIT"}, 0),
        ({"version": "1.0.0", "license": "GPL-3.0-only"}, 1),
        ({"version": "1.0.0"}, 1),  # unlabeled
        ({"version": "1.0.0", "license": "GPL-3.0-only", "dev": True}, 0),
    ],
    ids=["permissive", "copyleft", "unlabeled", "copyleft-dev-only"],
)
def test_a_bundled_copyleft_or_unlabeled_license_fails(
    tmp_path: Path, entry: dict[str, object], status: int
) -> None:
    lock = _lock(tmp_path, react={"version": "19.0.0", "license": "MIT"}, pkg=entry)
    assert check_licenses.main(["--npm-lock", str(lock)]) == status


def test_the_console_lockfile_passes_and_ci_checks_it() -> None:
    lock = REPO_ROOT / "console" / "web" / "package-lock.json"
    assert check_licenses.main(["--npm-lock", str(lock)]) == 0
    workflow = yaml.safe_load(
        (REPO_ROOT / ".github/workflows/quality.yml").read_text(encoding="utf-8")
    )
    runs = [step.get("run", "") for step in workflow["jobs"]["console-web"]["steps"]]
    assert (
        "python3 ../../.github/scripts/check_licenses.py --npm-lock package-lock.json"
        in runs
    )


def _check(packages: list[dict[str, str]], monkeypatch: pytest.MonkeyPatch) -> int:
    import io

    monkeypatch.setattr(sys, "stdin", io.StringIO(json.dumps(packages)))
    return int(check_licenses.main([]))


# What pip-licenses 5.5.5 reports for the reviewed packages uv.lock pins
# (read from their Linux x86_64 wheels' METADATA): each passes.
_REVIEWED = [
    ("certifi", "Mozilla Public License 2.0 (MPL 2.0)"),
    ("meteorjson", "MPL-2.0 AND (Apache-2.0 OR MIT)"),
    ("tqdm", "MPL-2.0 AND MIT"),
    ("nvidia-cublas", "LicenseRef-NVIDIA-Proprietary"),
    ("nvidia-cuda-cupti", "LicenseRef-NVIDIA-Proprietary"),
    ("nvidia-cusparselt-cu13", "NVIDIA Proprietary Software"),
    ("cuda-toolkit", "UNKNOWN"),
    ("pypdfium2", "BSD-3-Clause, Apache-2.0, dependency licenses"),
]


@pytest.mark.parametrize(("name", "license_"), _REVIEWED)
def test_a_reviewed_package_under_its_reviewed_licence_passes(
    name: str, license_: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    package = {"Name": name, "Version": "1", "License": license_}
    assert _check([package], monkeypatch) == 0


@pytest.mark.parametrize(
    ("name", "license_"),
    [
        # A relicence of an allowed package.
        ("meteorjson", "GPL-3.0-only"),
        ("certifi", "MPL-2.0 AND GPL-2.0"),
        # A new package of a reviewed family, under the family's licences.
        ("cuda-anything", "UNKNOWN"),
        ("nvidia-new", "Other/Proprietary License"),
        # A reviewed NVIDIA library under another of the family's licences.
        ("nvidia-cublas", "Other/Proprietary License"),
        # Unlabeled, under a name reviewed with a licence.
        ("tqdm", "UNKNOWN"),
    ],
)
def test_an_allowed_name_under_another_licence_fails(
    name: str,
    license_: str,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    package = {"Name": name, "Version": "9.9", "License": license_}
    assert _check([package], monkeypatch) == 1
    out = capsys.readouterr().out
    assert f"DENIED {name} 9.9: {license_}" in out
    assert ("(reviewed only as: " in out) is (check_licenses.review(name) is not None)


@pytest.mark.parametrize(
    "license_",
    [
        # A version glued to a short name, as a free-text License field
        # writes it, and the SPDX spellings.
        "GPLv3",
        "GPL2",
        "LGPLv3+",
        "AGPLv3",
        "MPL2",
        "SSPLv1",
        "GNU GPL v3",
        "GPL-3.0-or-later",
        "BUSL-1.1",
        "EUPL-1.2",
        # Source-available, non-commercial and other copyleft families.
        "Elastic-2.0",
        "Elastic License 2.0",
        "ELv2",
        "OSL-3.0",
        "Open Software License 3.0 (OSL-3.0)",
        "CECILL-2.1",
        "CC-BY-NC-4.0",
        "CC-BY-NC-SA-4.0",
        "PolyForm-Noncommercial-1.0.0",
        "Sleepycat",
        "LicenseRef-Proprietary",
        "GNU Affero General Public License v3",
        # Families no denylist named: the check fails closed on them, and
        # on anything else it has not reviewed.
        "CPAL-1.0",
        "RPL-1.5",
        "Reciprocal Public License",
        "APSL-2.0",
        "QPL-1.0",
        "CC BY-NC 4.0",
        "CC-BY-ND-4.0",
        "JSON License",
        "European Union Public Licence 1.2",
        "Common Development and Distribution License 1.0",
        "Redis Source Available License 2.0",
        "RSALv2",
        "Functional Source License 1.1",
        "FSL-1.1-MIT",
        "MS-RL",
        "Microsoft Reciprocal License",
        "Confluent Community License",
        "Parity-7.0.0",
        "Prosperity-3.0.0",
        "Non Commercial",
        "Commercial",
        "Copyright (c) Foo. All rights reserved.",
        "See LICENSE",
        "GPL-2.0+",
        "Apache-2.0 AND GPL-2.0-with-classpath-exception",
        "Apache-2.0 WITH Classpath-exception-2.0",
        "MIT AND",
        "(MIT",
        # A parenthesized expression not closed where it ends.
        "(MIT GPL-3.0-only",
        "UNKNOWN",
        "",
    ],
)
def test_a_licence_not_reviewed_is_denied(
    license_: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    package = {"Name": "new-package", "Version": "1", "License": license_}
    assert _check([package], monkeypatch) == 1


def test_a_denied_licence_names_its_package(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    packages = [
        {"Name": "ok", "Version": "1", "License": "MIT"},
        {"Name": "odd", "Version": "2.0", "License": "Free for any use"},
    ]
    assert _check(packages, monkeypatch) == 1
    assert capsys.readouterr().out.splitlines()[1:] == [
        "DENIED odd 2.0: Free for any use"
    ]


@pytest.mark.parametrize(
    "license_",
    [
        "MIT",
        "mit",
        "Apache-2.0",
        "Apache Software License",
        "Apache Software License; MIT License",
        "BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0",
        "BSD-2-Clause AND Apache-2.0 WITH LLVM-exception",
        "(Apache-2.0 OR MIT) AND PSF-2.0",
        # A parenthesized expression last, alone, or as the alternative
        # that is not permissive.
        "MIT AND (Apache-2.0 OR BSD-3-Clause)",
        "( MIT )",
        "(GPL-3.0-only) OR MIT",
        # One permissive alternative is enough: the package may be used
        # under it.
        "MIT OR GPL-2.0-only",
        "MIT-CMU",
        "CC-BY-4.0",
        "BSL-1.0",
        "Unlicense",
        "Python Software Foundation License",
        "Apache 2.0",
        "BSD",
    ],
)
def test_a_permissive_licence_passes(
    license_: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    package = {"Name": "new-package", "Version": "1", "License": license_}
    assert _check([package], monkeypatch) == 0


@pytest.mark.parametrize(
    "license_",
    [
        "Apache Software License; GNU General Public License v3 (GPLv3)",
        "MIT AND MPL-2.0",
        "BSD License; Other/Proprietary License",
    ],
)
def test_every_part_of_a_licence_must_be_permissive(
    license_: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    package = {"Name": "new-package", "Version": "1", "License": license_}
    assert _check([package], monkeypatch) == 1


def test_a_licence_text_passes_only_as_reviewed_for_its_package(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # pip-licenses reads a License field that holds the whole text; one is
    # reviewed by its hash, for its package, and any change fails.
    text = (REPO_ROOT / "LICENSE").read_text(encoding="utf-8")
    digest = "sha256:" + hashlib.sha256(" ".join(text.split()).encode()).hexdigest()
    monkeypatch.setitem(
        check_licenses.ALLOWED,
        "texted",
        check_licenses.Review(frozenset({digest}), "x"),
    )
    assert (
        _check([{"Name": "texted", "Version": "1", "License": text}], monkeypatch) == 0
    )
    changed = text.replace("Apache", "Apache-ish", 1)
    assert (
        _check([{"Name": "texted", "Version": "1", "License": changed}], monkeypatch)
        == 1
    )
    assert (
        _check([{"Name": "other", "Version": "1", "License": text}], monkeypatch) == 1
    )


def test_the_font_licence_is_reviewed_for_each_bundled_font(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # OFL-1.1 keeps a modified font under the OFL and forbids selling the
    # font by itself, so it passed every package as a permissive id against
    # the allowlist's own rule: it is reviewed for the fonts the console
    # bundles, and the reviews name exactly the lockfile's OFL packages.
    assert not check_licenses.permissive("OFL-1.1")
    new_font = {"Name": "new-font", "Version": "1", "License": "OFL-1.1"}
    assert _check([new_font], monkeypatch) == 1
    lock = json.loads(
        (REPO_ROOT / "console/web/package-lock.json").read_text(encoding="utf-8")
    )
    bundled = {
        p["Name"]
        for p in check_licenses.npm_packages(lock)
        if p["License"] == "OFL-1.1"
    }
    reviewed = {
        name
        for name, entry in check_licenses.ALLOWED.items()
        if "OFL-1.1" in entry.licenses
    }
    assert bundled and reviewed == bundled
    assert all(check_licenses.accepted(name, "OFL-1.1") for name in bundled)


def test_every_locked_nvidia_library_is_reviewed_by_name() -> None:
    # The reviews name each NVIDIA library uv.lock pins, so a torch upgrade
    # that adds one fails here before the licences job does.
    import tomllib

    lock = tomllib.loads((REPO_ROOT / "uv.lock").read_text(encoding="utf-8"))
    locked = {p["name"] for p in lock["package"] if p["name"].startswith("nvidia-")}
    reviewed = {name for name in check_licenses.ALLOWED if name.startswith("nvidia-")}
    assert locked == reviewed


def test_every_review_names_its_licences_and_reason() -> None:
    for key, entry in check_licenses.ALLOWED.items():
        assert entry.licenses, key
        assert entry.reason, key
        for reviewed in entry.licenses:
            if reviewed.startswith("sha256:"):
                assert re.fullmatch(r"sha256:[0-9a-f]{64}", reviewed), key
    assert check_licenses.review_reason("nvidia_cufft") == (
        check_licenses.ALLOWED["nvidia-cufft"].reason
    )
    assert check_licenses.review_reason("nvidia-cufft-new") is None
    assert check_licenses.review_reason("other") is None
