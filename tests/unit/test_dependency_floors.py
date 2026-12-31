# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""A dependency is declared from the first release the package works on: an
installer keeps an older one that the declared range allows, and only the
weekly version-bounds workflow runs the suite against the floors."""

from __future__ import annotations

import tomllib
from itertools import chain
from pathlib import Path

import pytest
from packaging.requirements import Requirement
from packaging.version import Version

pytestmark = pytest.mark.unit

PYPROJECT = Path(__file__).resolve().parents[2] / "pyproject.toml"


@pytest.mark.parametrize(
    ("package", "last_bad"),
    [
        # Reads some CP949, CP932 and Big5 files of a few rows as other
        # characters, without an error.
        ("charset-normalizer", "3.5.2"),
        # Splits some graphs into other communities at the same seed; 1.2.2
        # fails on every graph.
        ("graspologic-native", "1.2.5"),
        # Has no has_key(), which every vertex write calls.
        ("gremlinpython", "3.7.3"),
        # The eval extra's pyarrow does not import on it.
        ("numpy", "1.26.4"),
        # Refuses a fallback_chunk_size assigned before the overlap.
        ("pydantic", "2.11.10"),
        # The last release each of these has an advisory for that a later
        # one fixes.
        ("aiohttp", "3.14.3"),
        ("datasets", "5.0.0"),
        ("langsmith", "0.8.17"),
        ("lxml", "6.0.4"),
        ("opentelemetry-api", "1.45.1"),
        ("pypdf", "7.1.1"),
        ("python-dotenv", "1.2.1"),
        ("python-multipart", "0.0.30"),
    ],
)
def test_a_release_the_package_does_not_work_on_is_not_accepted(
    package: str, last_bad: str
) -> None:
    project = tomllib.loads(PYPROJECT.read_text(encoding="utf-8"))["project"]
    extras = project["optional-dependencies"].values()
    (declared,) = [
        requirement
        for requirement in map(
            Requirement, [*project["dependencies"], *chain.from_iterable(extras)]
        )
        if requirement.name == package
    ]
    assert Version(last_bad) not in declared.specifier
