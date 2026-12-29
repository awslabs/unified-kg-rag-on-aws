# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""The ``cross-encoder`` extra installs nothing on an Intel Mac (macOS
x86_64): PyPI's newest PyTorch there is 2.2.2, which transformers 5.25.0
already turns off. No CI job runs on macOS, so this test checks the marker
that each requirement of the extra carries."""

from __future__ import annotations

import tomllib
from pathlib import Path

import pytest
from packaging.requirements import Requirement

pytestmark = pytest.mark.unit

REPO_ROOT = Path(__file__).resolve().parents[2]


def _applies(sys_platform: str, platform_machine: str) -> list[bool]:
    text = (REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8")
    extra = tomllib.loads(text)["project"]["optional-dependencies"]["cross-encoder"]
    environment = {
        "sys_platform": sys_platform,
        "platform_machine": platform_machine,
        "extra": "cross-encoder",
    }
    return [
        r.marker is None or r.marker.evaluate(environment)
        for r in map(Requirement, extra)
    ]


def test_the_cross_encoder_extra_installs_nothing_on_an_intel_mac() -> None:
    assert not any(_applies("darwin", "x86_64"))


@pytest.mark.parametrize(
    ("sys_platform", "platform_machine"),
    [("darwin", "arm64"), ("linux", "x86_64"), ("linux", "aarch64")],
)
def test_the_cross_encoder_extra_installs_everything_elsewhere(
    sys_platform: str, platform_machine: str
) -> None:
    assert all(_applies(sys_platform, platform_machine))
