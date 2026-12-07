# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Item writes a store refuses for their content, told apart from outages.

A refused write (an HTTP 4xx bulk item error) is refused again for the same
content, so its write note retries it a bounded number of runs; a timeout,
throttling or an outage says nothing of the item and counts toward no
budget (see ``application/storage/pending_writes.py``).
"""

from __future__ import annotations

from typing import Any

import pytest

from unified_kg_rag.adapters.storage.opensearch_indexer import _rejected_item_ids
from unified_kg_rag.application.storage.pending_writes import PendingWrites
from unified_kg_rag.ports.indexer import IndexingStats

pytestmark = pytest.mark.unit


def _item(item_id: str, status: Any) -> dict[str, Any]:
    return {"_id": item_id, "status": status, "error": {"type": "x"}}


@pytest.mark.parametrize(
    ("status", "refused"),
    [
        (400, True),
        (413, True),
        (422, True),
        (408, False),
        (409, False),
        (429, False),
        (500, False),
        (503, False),
        (None, False),
    ],
)
def test_only_a_content_status_is_a_refusal(status: Any, refused: bool) -> None:
    assert _rejected_item_ids([_item("a", status)]) == (["a"] if refused else [])


def test_merged_stats_keep_the_refused_ids() -> None:
    stats = IndexingStats(failed_items=1, failed_ids=["a"], rejected_ids=["a"])
    total = IndexingStats()
    total.merge(stats)
    assert total.rejected_ids == ["a"]


def test_defer_takes_out_only_retried_items_the_store_refused() -> None:
    pending = PendingWrites(None)  # type: ignore[arg-type]
    pending._retried["entities"] = {"noted-refused", "noted-down"}
    stats = IndexingStats(total_items=4, successful_items=1)
    stats.add_error("e", 3, ids=["noted-refused", "noted-down", "own-refused"])
    stats.rejected_ids.extend(["noted-refused", "own-refused"])
    results = {"vector_entities": stats}

    pending.defer(results)

    # The run's own refused write and the retried one that failed otherwise
    # (an outage) stay in the results, which the failure-rate gates rate.
    assert (stats.total_items, stats.failed_items) == (3, 2)
    assert stats.failed_ids == ["noted-down", "own-refused"]
    assert stats.rejected_ids == ["own-refused"]
    assert pending.deferred()["vector_entities"].failed_ids == ["noted-refused"]
