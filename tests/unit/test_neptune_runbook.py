# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""The upgrade rehearsal must isolate every store that ingestion writes to."""

from tests.fixtures.docs_check import REPO_ROOT


def test_neptune_rehearsal_isolates_ingestion() -> None:
    operations = (REPO_ROOT / "docs/operations.md").read_text(encoding="utf-8")
    upgrade = operations.split("### Upgrading Neptune", 1)[1]
    rehearsal = upgrade.split("\n2. ", 1)[1].split("\n3. ", 1)[0]
    for setting in (
        "UKR__AWS__NEPTUNE__ENDPOINT",
        "UKR__AWS__OPENSEARCH__ENDPOINT",
        "UKR__AWS__DYNAMODB__TABLE_NAME",
    ):
        assert setting in rehearsal
    assert "isolated" in rehearsal
