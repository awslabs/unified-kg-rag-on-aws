# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""The failure ledger (``domain.ingestion.attempts``): one rule counts a
document's failed runs, and one test each says whether it is still
excluded (``indexing.max_document_failures``) or still quarantined
(``indexing.max_document_attempts``). Every writer of a FAILED record and
every reader of the two states goes through them."""

from __future__ import annotations

import pytest

from unified_kg_rag.domain.ingestion.attempts import (
    earlier_retries,
    failed_record,
    failure_counts,
    same_failure,
    still_excluded,
    still_quarantined,
)
from unified_kg_rag.domain.models import DocStatus, DocStatusRecord

pytestmark = pytest.mark.unit


def _record(**update: object) -> DocStatusRecord:
    fields: dict[str, object] = {
        "doc_id": "ns#a",
        "content_hash": "h",
        "status": DocStatus.FAILED,
        "failure_count": 2,
        "retry_count": 3,
        "extraction_fingerprint": "fp",
    }
    fields.update(update)
    return DocStatusRecord.model_validate(fields)


# (stored record, content, settings, counted) -> (failure_count, retry_count)
_CASES = [
    # Its own error again: one more consecutive failure, the retries end.
    (_record(), "h", "fp", True, (3, 0)),
    # Not its own: the failures stand, one more retry.
    (_record(), "h", "fp", False, (2, 4)),
    # New content: both start over.
    (_record(), "h2", "fp", True, (1, 0)),
    (_record(), "h2", "fp", False, (0, 1)),
    # Other settings: the failures start over, the retries go on.
    (_record(), "h", "fp2", True, (1, 0)),
    (_record(), "h", "fp2", False, (0, 4)),
    # A run or a record without settings compares by content.
    (_record(), "h", None, True, (3, 0)),
    (_record(extraction_fingerprint=None), "h", "fp", True, (3, 0)),
    # Processed before: nothing to continue.
    (_record(status=DocStatus.PROCESSED, failure_count=0), "h", "fp", True, (1, 0)),
    # The retries of the content its attempt was at continue.
    (_record(content_hash="pending", attempted_hash="h"), "h", "fp", False, (0, 4)),
    # No record (a new document).
    (None, "h", "fp", True, (1, 0)),
    (None, "h", "fp", False, (0, 1)),
]


@pytest.mark.parametrize(("record", "content", "settings", "counted", "counts"), _CASES)
def test_one_rule_counts_every_failure(
    record: DocStatusRecord | None,
    content: str,
    settings: str | None,
    counted: bool,
    counts: tuple[int, int],
) -> None:
    assert failure_counts(record, content, settings, counted=counted) == counts


def test_a_counted_failure_closes_the_attempt_at_the_run_settings() -> None:
    open_attempt = _record(attempt_count=1, attempted_hash="h", attempt_batch=4)
    failed = failed_record(open_attempt, "h", "fp", "extraction failed")
    assert (failed.status, failed.error_info) == (DocStatus.FAILED, "extraction failed")
    assert (failed.failure_count, failed.retry_count) == (3, 0)
    assert (failed.attempt_count, failed.attempted_hash, failed.attempt_batch) == (
        0,
        None,
        None,
    )
    assert failed.crash_batch == 0 and failed.extraction_fingerprint == "fp"
    # Over the record stored before a PENDING one.
    pending = _record(status=DocStatus.PENDING, failure_count=0, retry_count=0)
    over = failed_record(pending, "h", "fp", "write failed", counted_over=_record())
    assert over.failure_count == 3 and over.doc_id == pending.doc_id


def test_exclusion_and_quarantine_still_apply_to_the_same_content_only() -> None:
    assert same_failure(_record(), "h", "fp")
    assert still_excluded(_record(failure_count=3), "h", "fp", 3)
    assert not still_excluded(_record(failure_count=2), "h", "fp", 3)
    assert not still_excluded(_record(failure_count=3), "h2", "fp", 3)
    assert not still_excluded(_record(failure_count=3), "h", "fp2", 3)
    assert not still_excluded(None, "h", "fp", 3)
    quarantined = _record(status=DocStatus.QUARANTINED, attempt_count=3)
    assert still_quarantined(quarantined, "h", 3)
    # A raised limit or new content releases it.
    assert not still_quarantined(quarantined, "h", 4)
    assert not still_quarantined(quarantined, "h2", 3)
    assert not still_quarantined(_record(attempt_count=3), "h", 3)
    assert earlier_retries(_record(), "h") == 3 and earlier_retries(None, "h") == 0
