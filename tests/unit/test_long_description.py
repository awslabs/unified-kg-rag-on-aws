# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""The package description (the PyPI project page) resolves.

PyPI resolves no relative URL, so the build writes README.md with its links
and images made absolute (pyproject.toml's hatch-fancy-pypi-readme
substitutions) while README.md keeps its relative ones for GitHub. These
tests apply the configured substitutions as the plugin does (in order, each
``re.sub`` over the whole text) and check the result with
``scripts/check_long_description.py``, which the release workflow runs on the
built distributions.
"""

from __future__ import annotations

import importlib.util
import io
import re
import sys
import tarfile
import tomllib
import zipfile
from functools import cache
from pathlib import Path
from types import ModuleType

import pytest
import yaml

from tests.fixtures.docs_check import check_docs, git_tree
from unified_kg_rag import __version__

pytestmark = pytest.mark.unit

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = REPO_ROOT / "scripts"


@cache
def checker() -> ModuleType:
    # The script imports check_docs as its sibling, as `python scripts/...` does.
    if str(SCRIPTS) not in sys.path:
        sys.path.insert(0, str(SCRIPTS))
    spec = importlib.util.spec_from_file_location(
        "check_long_description", SCRIPTS / "check_long_description.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _pyproject() -> dict:
    return tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))


def built_description(version: str = __version__) -> str:
    """README.md as the build hook writes it into the package metadata of
    ``version``: the substitutions, then ``$HFPR_VERSION`` replaced
    (hatch-fancy-pypi-readme's ``build_text``)."""
    hook = _pyproject()["tool"]["hatch"]["metadata"]["hooks"]["fancy-pypi-readme"]
    text = "".join(
        (REPO_ROOT / fragment["path"]).read_text(encoding="utf-8")
        for fragment in hook["fragments"]
    )
    for sub in hook["substitutions"]:
        flags = re.IGNORECASE if sub.get("ignore-case") else 0
        text = re.compile(sub["pattern"], flags).sub(sub["replacement"], text)
    return text.replace("$HFPR_VERSION", version)


def test_the_description_is_built_by_the_pinned_readme_hook() -> None:
    project = _pyproject()
    assert "readme" not in project["project"]
    assert "readme" in project["project"]["dynamic"]
    requires = project["build-system"]["requires"]
    assert any(re.fullmatch(r"hatch-fancy-pypi-readme==[\d.]+", r) for r in requires)
    hook = project["tool"]["hatch"]["metadata"]["hooks"]["fancy-pypi-readme"]
    assert hook["content-type"] == "text/markdown"
    assert hook["fragments"] == [{"path": "README.md"}]
    # The sdist carries what the hook reads, so a wheel built from it matches.
    only = project["tool"]["hatch"]["build"]["targets"]["sdist"]["only-include"]
    assert "README.md" in only


@pytest.mark.parametrize("version", [__version__, "0.4.0"])
def test_every_link_and_image_of_the_description_is_absolute_and_exists(
    version: str,
) -> None:
    # r13e2e-5: the links followed main, so a file moved or changed later
    # broke or changed a published (immutable) page. They name the release
    # tag's tree; a development version's tag does not exist yet, and its
    # targets are checked against the tracked files all the same.
    module = checker()
    tag = module.release_tag(version)
    text = built_description(version)
    targets = [(t, image) for _, t, image in check_docs().links(text)]
    assert module.problems(targets, ids=set(), tree=tag) == []
    # The scan saw the README's links and its three pictures (logo, console
    # recording, architecture diagram), all on the raw host.
    assert len(targets) > 50
    images = {t for t, image in targets if image}
    for picture in (
        "profile.png",
        "console-demo.gif",
        "architecture-overview.drawio.png",
    ):
        assert f"{module.raw_url(tag)}assets/{picture}" in images
    repository = [
        t for t, _ in targets if t.startswith((module.BLOB_ROOT, module.RAW_ROOT))
    ]
    assert len(repository) > 50
    assert all(
        t.startswith((module.blob_url(tag), module.raw_url(tag))) for t in repository
    )
    assert "/main/" not in text and "$HFPR_VERSION" not in text
    # Checked for another tag, every one of them is out of its tree.
    assert len(module.problems(targets, ids=set(), tree="main")) == len(repository)
    readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    # README.md itself stays relative: GitHub resolves its links.
    assert "](./docs/" in readme and "](./docs/" not in text


def test_the_project_urls_point_at_the_repository() -> None:
    urls = _pyproject()["project"]["urls"]
    assert set(urls) == {
        "Homepage",
        "Documentation",
        "Changelog",
        "Issues",
        "Repository",
    }
    module = checker()
    # Static metadata (no version substitution): the documentation and the
    # changelog as main holds them.
    found = module.problems([(u, False) for u in urls.values()], ids=set(), tree="main")
    assert found == []
    assert urls["Documentation"] == module.blob_url("main") + "docs/index.md"
    assert urls["Changelog"] == module.blob_url("main") + "CHANGELOG.md"


def test_problems_name_each_target_pypi_cannot_resolve(tmp_path: Path) -> None:
    module = checker()
    root = git_tree(tmp_path, {"guide/a.md": "# Title\n", "assets/x.png": "png"})
    blob, raw = module.blob_url("v1.0"), module.raw_url("v1.0")
    main, raw_main = module.blob_url("main"), module.raw_url("main")
    later = module.blob_url("v1.0.1")
    targets = [
        ("./guide/a.md", False),
        ("assets/x.png", True),
        (f"{blob}assets/x.png", True),
        (f"{raw}assets/gone.png", True),
        (f"{blob}guide/a.md#nope", False),
        ("#user-content-title", False),
        ("#elsewhere", False),
        (f"{main}guide/a.md", False),
        (f"{raw_main}assets/x.png", True),
        (f"{later}guide/a.md", False),
        # These resolve.
        (f"{blob}guide/a.md#title", False),
        (f"{raw}assets/x.png", True),
        ("https://example.com/x", False),
        ("https://github.com/awslabs/unified-kg-rag-on-aws/issues", False),
        ("mailto:someone@example.com", False),
    ]
    found = module.problems(targets, ids={"user-content-title"}, tree="v1.0", root=root)
    assert found == [
        "relative link: ./guide/a.md",
        "relative image: assets/x.png",
        f"image on a GitHub page, not the raw file: {blob}assets/x.png",
        f"{raw}assets/gone.png: missing target: assets/gone.png",
        f"{blob}guide/a.md#nope: missing fragment #nope in guide/a.md",
        "in-page fragment without its id: #elsewhere",
        f"not in the tree of v1.0: {main}guide/a.md",
        f"not in the tree of v1.0: {raw_main}assets/x.png",
        f"not in the tree of v1.0: {later}guide/a.md",
    ]


def test_html_targets_reads_links_images_and_ids() -> None:
    html = (
        '<h2><a href="#user-content-a" class="heading-link"></a>'
        '<span id="user-content-a">A</span></h2>'
        '<p><a href="guide/x.md">x</a> <img src="assets/y.png" alt="y">'
        '<a name="b"></a><script src="z.js"></script></p>'
    )
    targets, ids = checker().html_targets(html)
    assert targets == [
        ("#user-content-a", False),
        ("guide/x.md", False),
        ("assets/y.png", True),
    ]
    assert ids == {"user-content-a", "b"}


def _metadata(body: str) -> bytes:
    return (
        "Metadata-Version: 2.4\nName: pkg\nVersion: 1.0\n"
        f"Description-Content-Type: text/markdown\n\n{body}"
    ).encode()


def test_description_reads_the_wheel_metadata_and_the_sdist_pkg_info(
    tmp_path: Path,
) -> None:
    wheel = tmp_path / "pkg-1.0-py3-none-any.whl"
    with zipfile.ZipFile(wheel, "w") as archive:
        archive.writestr("pkg/__init__.py", "")
        archive.writestr("pkg-1.0.dist-info/METADATA", _metadata("# Wheel\n"))
    sdist = tmp_path / "pkg-1.0.tar.gz"
    with tarfile.open(sdist, "w:gz") as archive:
        data = _metadata("# Sdist\n")
        info = tarfile.TarInfo("pkg-1.0/PKG-INFO")
        info.size = len(data)
        archive.addfile(info, io.BytesIO(data))
    module = checker()
    assert module.description(wheel) == ("text/markdown", "# Wheel\n")
    assert module.description(sdist) == ("text/markdown", "# Sdist\n")
    assert module.version(wheel) == module.version(sdist) == "1.0"
    with pytest.raises(ValueError, match="not a wheel or sdist"):
        module.description(tmp_path / "notes.md")


def test_the_release_build_checks_the_built_description() -> None:
    workflow = yaml.safe_load(
        (REPO_ROOT / ".github/workflows/release.yml").read_text(encoding="utf-8")
    )
    steps = workflow["jobs"]["build"]["steps"]
    runs = [s.get("run", "") for s in steps]
    build = next(i for i, r in enumerate(runs) if r.startswith("uv build"))
    (check,) = [i for i, r in enumerate(runs) if "check_long_description.py" in r]
    assert check > build
    command = runs[check]
    # The renderer twine and PyPI use, pinned like twine, on both files.
    assert re.search(r"'readme-renderer\[md\]==[\d.]+'", command)
    assert "--exclude-newer" in command
    assert "dist/*.tar.gz dist/*.whl" in command
