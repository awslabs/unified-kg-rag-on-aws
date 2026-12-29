# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""A dependency is declared from the first release the package works on: an
installer keeps an older one that the declared range allows, and no other
test runs against it."""

from __future__ import annotations

import tomllib
from pathlib import Path

import pytest
from packaging.requirements import Requirement
from packaging.version import Version

pytestmark = pytest.mark.unit

PYPROJECT = Path(__file__).resolve().parents[2] / "pyproject.toml"


@pytest.mark.parametrize(
    ("package", "last_bad"),
    [
        # Reads a CP949 file of a sentence or two as other characters,
        # without an error.
        ("charset-normalizer", "3.4.1"),
        # Has no has_key(), which every vertex write calls.
        ("gremlinpython", "3.7.3"),
    ],
)
def test_a_release_the_package_does_not_work_on_is_not_accepted(
    package: str, last_bad: str
) -> None:
    project = tomllib.loads(PYPROJECT.read_text(encoding="utf-8"))["project"]
    (declared,) = [
        requirement
        for requirement in map(Requirement, project["dependencies"])
        if requirement.name == package
    ]
    assert Version(last_bad) not in declared.specifier
