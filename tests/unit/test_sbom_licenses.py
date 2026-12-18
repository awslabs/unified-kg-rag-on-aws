# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
""".github/scripts/sbom_licenses.py: the release SBOM carries licences.

``uv export --format cyclonedx1.5`` writes no licence for any component and
no version for the root one; the release workflow fills both in from an
environment synced from the same lock.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType

import pytest
import yaml

pytestmark = pytest.mark.unit

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT = REPO_ROOT / ".github" / "scripts" / "sbom_licenses.py"


def _load() -> ModuleType:
    spec = importlib.util.spec_from_file_location("sbom_licenses", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


sbom_licenses = _load()


def _sbom() -> dict:
    # The shape uv 0.12 exports.
    return {
        "bomFormat": "CycloneDX",
        "specVersion": "1.5",
        "metadata": {
            "component": {
                "type": "library",
                "bom-ref": "unified-kg-rag-on-aws-1",
                "name": "unified-kg-rag-on-aws",
            }
        },
        "components": [
            {"name": "Jinja2", "version": "3.1.6", "purl": "pkg:pypi/jinja2@3.1.6"},
            {"name": "typing_extensions", "version": "4.15.0"},
            {"name": "pywin32", "version": "312"},
            {"name": "unlabeled-pkg", "version": "1.0"},
        ],
    }


_LICENSES = [
    {"Name": "jinja2", "Version": "3.1.6", "License": "BSD License"},
    {"Name": "typing-extensions", "Version": "4.15.0", "License": "PSF-2.0"},
    {"Name": "unlabeled-pkg", "Version": "1.0", "License": "UNKNOWN"},
    # Another version than the locked one is not this component's licence.
    {"Name": "pywin32", "Version": "311", "License": "PSF"},
]


def test_components_get_the_synced_environments_licences() -> None:
    sbom = _sbom()
    missing = sbom_licenses.add_licenses(sbom, _LICENSES, "0.3.0")
    licences = {c["name"]: c.get("licenses") for c in sbom["components"]}
    # Matched by normalized name (PEP 503) and version.
    assert licences["Jinja2"] == [{"license": {"name": "BSD License"}}]
    # An SPDX id is written as one, not as free text.
    assert licences["typing_extensions"] == [{"license": {"id": "PSF-2.0"}}]
    assert licences["pywin32"] is None
    assert licences["unlabeled-pkg"] is None
    assert missing.not_installed == ["pywin32 312"]
    assert missing.unlabeled == {"unlabeled-pkg 1.0": None}
    assert len(missing) == 2


@pytest.mark.parametrize(
    ("declared", "written"),
    [
        ("MIT", [{"license": {"id": "MIT"}}]),
        ("mit", [{"license": {"id": "MIT"}}]),
        (
            "MPL-2.0 AND (Apache-2.0 OR MIT)",
            [{"expression": "MPL-2.0 AND (Apache-2.0 OR MIT)"}],
        ),
        ("LicenseRef-Proprietary", [{"expression": "LicenseRef-Proprietary"}]),
        # A classifier's name is no SPDX id: written as a name.
        ("MIT License", [{"license": {"name": "MIT License"}}]),
        ("Apache Software License", [{"license": {"name": "Apache Software License"}}]),
        # A licence text: its first line names it, the whole is its text.
        (
            "Apache License\n Version 2.0, January 2004\n...",
            [
                {
                    "license": {
                        "name": "Apache License",
                        "text": {
                            "contentType": "text/plain",
                            "content": "Apache License\n Version 2.0, January 2004\n...",
                        },
                    }
                }
            ],
        ),
        ("", []),
    ],
)
def test_a_licence_is_an_spdx_id_or_expression_where_it_is_one(
    declared: str, written: list[dict[str, object]]
) -> None:
    sbom = _sbom()
    licenses = [{"Name": "jinja2", "Version": "3.1.6", "License": declared or "x"}]
    if declared:
        sbom_licenses.add_licenses(sbom, licenses, "1")
        assert sbom["components"][0]["licenses"] == written
    lock = {
        "packages": {
            "": {"dependencies": {"left-pad": "^1"}},
            "node_modules/left-pad": {"version": "1.3.0", "license": declared},
        }
    }
    sbom = _sbom()
    sbom_licenses.add_npm_components(sbom, lock, "lock.json")
    assert sbom["components"][-1].get("licenses", []) == written


def test_a_component_without_a_licence_is_reported_by_why(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # Not installed here (another platform's marker), against installed
    # without licence metadata: the latter with check_licenses.py's reviewed
    # reason when it has one, and saying so when it has none.
    sbom = _sbom()
    sbom["components"].append({"name": "cuda-toolkit", "version": "13.0.3.0"})
    licenses = [
        *_LICENSES,
        {"Name": "cuda-toolkit", "Version": "13.0.3.0", "License": "UNKNOWN"},
    ]
    sbom_path = tmp_path / "sbom.cdx.json"
    sbom_path.write_text(json.dumps(sbom), encoding="utf-8")
    licenses_path = tmp_path / "licenses.json"
    licenses_path.write_text(json.dumps(licenses), encoding="utf-8")
    assert (
        sbom_licenses.main([str(sbom_path), str(licenses_path), "--version", "1"]) == 0
    )
    out, err = capsys.readouterr()
    assert "licences for 2 of 5 components" in out
    not_installed, unlabeled = err.splitlines()
    assert not_installed.startswith("not installed in the synced environment")
    assert not_installed.endswith(": pywin32 312")
    reason = sbom_licenses._check_licenses().review_reason("cuda-toolkit")
    assert unlabeled == (
        "installed, without licence metadata (no licence): "
        "unlabeled-pkg 1.0 (no licence review in .github/scripts/check_licenses.py), "
        f"cuda-toolkit 13.0.3.0 (licence review: {reason})"
    )


def test_the_root_component_gets_the_package_version_and_licence() -> None:
    sbom = _sbom()
    sbom_licenses.add_licenses(sbom, [], "0.3.0rc1")
    root = sbom["metadata"]["component"]
    assert root["version"] == "0.3.0rc1"
    assert root["purl"] == "pkg:pypi/unified-kg-rag-on-aws@0.3.0rc1"
    assert root["licenses"] == [{"license": {"id": "Apache-2.0"}}]


def test_the_project_licence_matches_pyproject() -> None:
    import tomllib

    pyproject = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text("utf-8"))
    assert pyproject["project"]["license"] == {"text": sbom_licenses.PROJECT_LICENSE}


def test_main_rewrites_the_sbom_in_place(tmp_path: Path) -> None:
    sbom_path = tmp_path / "sbom.cdx.json"
    sbom_path.write_text(json.dumps(_sbom()), encoding="utf-8")
    licenses_path = tmp_path / "licenses.json"
    licenses_path.write_text(json.dumps(_LICENSES), encoding="utf-8")
    argv = [str(sbom_path), str(licenses_path), "--version", "0.3.0"]
    assert sbom_licenses.main(argv) == 0
    written = json.loads(sbom_path.read_text(encoding="utf-8"))
    assert written["metadata"]["component"]["version"] == "0.3.0"
    assert written["components"][0]["licenses"]


def _npm_lock() -> dict:
    # npm lockfile v3: the root, runtime packages (one scoped, one nested, one
    # without a licence) and a dev one, which the client does not bundle.
    return {
        "lockfileVersion": 3,
        "packages": {
            "": {"name": "console-web", "dependencies": {"react": "^19.0.0"}},
            "node_modules/react": {
                "version": "19.3.1",
                "resolved": "https://registry.npmjs.org/react/-/react-19.3.1.tgz",
                "integrity": "sha512-QNhWdt7nrgVWWQG58QuGsAR3jv3Hbe4mb4vz7w2csnHavciZJgda1CPNaldF6eVxv90ud3jUXpKlHL69gO38yw==",  # pragma: allowlist secret
                "license": "MIT",
            },
            "node_modules/@fontsource/jetbrains-mono": {
                "version": "5.3.1",
                "license": "OFL-1.1",
            },
            "node_modules/prop-types/node_modules/react-is": {
                "version": "16.13.1",
                "license": "MIT OR Apache-2.0",
            },
            "node_modules/no-licence": {"version": "1.0.0"},
            "node_modules/vitest": {"version": "4.0.0", "dev": True, "license": "MIT"},
        },
    }


def test_the_console_clients_npm_packages_become_components() -> None:
    sbom = _sbom()
    unlabeled = sbom_licenses.add_npm_components(sbom, _npm_lock(), "web/lock.json")
    npm = {
        c["bom-ref"]: c
        for c in sbom["components"]
        if c.get("bom-ref", "").startswith("npm:")
    }
    assert set(npm) == {
        "npm:react@19.3.1",
        "npm:@fontsource/jetbrains-mono@5.3.1",
        "npm:react-is@16.13.1",
        "npm:no-licence@1.0.0",
    }
    react = npm["npm:react@19.3.1"]
    assert react["name"] == "react"
    assert react["purl"] == "pkg:npm/react@19.3.1"
    assert react["licenses"] == [{"license": {"id": "MIT"}}]
    assert react["properties"] == [
        {"name": "unified-kg-rag:npm-lockfile", "value": "web/lock.json"}
    ]
    (reference,) = react["externalReferences"]
    assert reference["url"] == "https://registry.npmjs.org/react/-/react-19.3.1.tgz"
    ((hash_,),) = [reference["hashes"]]
    assert hash_["alg"] == "SHA-512"
    assert hash_["content"].startswith("40d85676")
    assert len(hash_["content"]) == 128
    font = npm["npm:@fontsource/jetbrains-mono@5.3.1"]
    assert (font["group"], font["name"]) == ("@fontsource", "jetbrains-mono")
    assert font["purl"] == "pkg:npm/%40fontsource/jetbrains-mono@5.3.1"
    assert font["licenses"] == [{"license": {"id": "OFL-1.1"}}]
    assert "externalReferences" not in font
    assert npm["npm:react-is@16.13.1"]["licenses"] == [
        {"expression": "MIT OR Apache-2.0"}
    ]
    assert "licenses" not in npm["npm:no-licence@1.0.0"]
    assert unlabeled == ["no-licence 1.0.0"]
    # Each is in the dependency list, as uv's own components are, linked as
    # npm resolves it: the root depends on the client's direct packages.
    dependencies = {d["ref"]: d.get("dependsOn", []) for d in sbom["dependencies"]}
    assert set(npm) <= set(dependencies)
    assert dependencies["unified-kg-rag-on-aws-1"] == ["npm:react@19.3.1"]


def test_npm_components_hang_off_the_root_as_npm_resolves_them() -> None:
    # The root depends on a and b; a requires c, which a nested copy under
    # a provides, and b requires c, which it finds at the top. The root's
    # Python dependencies are kept.
    lock = {
        "packages": {
            "": {"dependencies": {"a": "^1", "b": "^1"}},
            "node_modules/a": {"version": "1.0.0", "dependencies": {"c": "^2"}},
            "node_modules/a/node_modules/c": {"version": "2.0.0"},
            "node_modules/b": {
                "version": "1.0.0",
                "dependencies": {"c": "^1"},
                "optionalDependencies": {"missing": "^1"},
            },
            "node_modules/c": {"version": "1.0.0"},
            "node_modules/dev-only": {"version": "1.0.0", "dev": True},
        }
    }
    sbom = _sbom()
    sbom["dependencies"] = [
        {"ref": "unified-kg-rag-on-aws-1", "dependsOn": ["jinja2-1"]},
        {"ref": "jinja2-1"},
    ]
    sbom_licenses.add_npm_components(sbom, lock, "lock.json")
    dependencies = {d["ref"]: d.get("dependsOn") for d in sbom["dependencies"]}
    assert dependencies == {
        "unified-kg-rag-on-aws-1": ["jinja2-1", "npm:a@1.0.0", "npm:b@1.0.0"],
        "jinja2-1": None,
        "npm:a@1.0.0": ["npm:c@2.0.0"],
        "npm:c@2.0.0": None,
        "npm:b@1.0.0": ["npm:c@1.0.0"],
        "npm:c@1.0.0": None,
    }


def test_main_adds_the_npm_lock_and_fails_on_an_empty_one(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    sbom_path = tmp_path / "sbom.cdx.json"
    licenses_path = tmp_path / "licenses.json"
    licenses_path.write_text(json.dumps(_LICENSES), encoding="utf-8")
    lock_path = tmp_path / "package-lock.json"
    sbom_path.write_text(json.dumps(_sbom()), encoding="utf-8")
    lock_path.write_text(json.dumps(_npm_lock()), encoding="utf-8")
    argv = [str(sbom_path), str(licenses_path), "--version", "1"]
    assert sbom_licenses.main([*argv, "--npm-lock", str(lock_path)]) == 0
    out, err = capsys.readouterr()
    assert "npm packages from" in out and ": 4" in out
    assert "npm packages without a declared licence: no-licence 1.0.0" in err
    written = json.loads(sbom_path.read_text(encoding="utf-8"))
    assert any(c["name"] == "react" for c in written["components"])
    # A lockfile with no runtime package is the wrong file: fail, write nothing.
    sbom_path.write_text(json.dumps(_sbom()), encoding="utf-8")
    lock_path.write_text(json.dumps({"packages": {"": {}}}), encoding="utf-8")
    assert sbom_licenses.main([*argv, "--npm-lock", str(lock_path)]) == 1
    assert json.loads(sbom_path.read_text(encoding="utf-8")) == _sbom()


def test_the_repositorys_console_lock_reaches_the_sbom() -> None:
    # The lock the release passes: react and d3-force are among what the
    # wheel's client bundles, and every bundled package has a licence.
    lock = json.loads(
        (REPO_ROOT / "console/web/package-lock.json").read_text(encoding="utf-8")
    )
    sbom = _sbom()
    unlabeled = sbom_licenses.add_npm_components(
        sbom, lock, "console/web/package-lock.json"
    )
    purls = {c.get("purl", "") for c in sbom["components"]}
    for name in ("react", "react-dom", "d3-force", "pretendard"):
        version = lock["packages"][f"node_modules/{name}"]["version"]
        assert f"pkg:npm/{name}@{version}" in purls
    assert unlabeled == []
    # Every bundled package is reached from the root.
    edges = {d["ref"]: d.get("dependsOn", []) for d in sbom["dependencies"]}
    reached, todo = set(), ["unified-kg-rag-on-aws-1"]
    while todo:
        for ref in edges.get(todo.pop(), []):
            if ref not in reached:
                reached.add(ref)
                todo.append(ref)
    npm = {c["bom-ref"] for c in sbom["components"] if "bom-ref" in c}
    assert npm and npm <= reached


def test_the_release_publishes_the_licensed_sbom() -> None:
    workflow = yaml.safe_load(
        (REPO_ROOT / ".github/workflows/release.yml").read_text(encoding="utf-8")
    )
    jobs = workflow["jobs"]
    runs = "\n".join(step.get("run", "") for step in jobs["sbom"]["steps"])
    assert "uv sync --locked --all-extras --no-dev" in runs
    assert ".github/scripts/sbom_licenses.py" in runs
    # The console client's npm packages, from the lock the build job installs.
    assert "--npm-lock console/web/package-lock.json" in runs
    # The dry run builds it too (no event condition); the release attests it.
    assert "if" not in jobs["sbom"]
    assert "sbom" in jobs["github-release"]["needs"]
    attest = [
        s for s in jobs["github-release"]["steps"] if "attest" in s.get("uses", "")
    ]
    assert "release-assets/*.cdx.json" in attest[0]["with"]["subject-path"]
