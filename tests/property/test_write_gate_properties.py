# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""When a kind of write failed as a whole (``IndexingStats.failed_beyond``).

The indexing stage fails the run by it, and the incremental commit before it
records the run's documents as processed by it. A failure it does not see is
recorded as indexed and never written again.
"""

from __future__ import annotations

import pytest
from hypothesis import given
from hypothesis import strategies as st

from unified_kg_rag.ports.indexer import IndexingStats

pytestmark = pytest.mark.property

counts = st.integers(min_value=0, max_value=200)
rates = st.floats(min_value=0, max_value=1)


@given(total=counts, successful=counts, failed=counts, rate=rates)
def test_it_fails_with_nothing_written_or_more_than_the_rate_failed(
    total: int, successful: int, failed: int, rate: float
) -> None:
    stats = IndexingStats(
        total_items=total, successful_items=successful, failed_items=failed
    )
    nothing_written = successful == 0 and (total > 0 or failed > 0)
    # A write that raised before it counted its items has no share.
    share_exceeded = total > 0 and failed / total > rate
    assert stats.failed_beyond(rate) is (nothing_written or share_exceeded)
