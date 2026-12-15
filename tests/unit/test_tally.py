# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""``Tally``: two threads that add to one new key at once count two."""

from __future__ import annotations

import threading
from collections import Counter

import pytest

from tests.fixtures.tally import Tally

pytestmark = pytest.mark.unit


class _Overlap(Counter[str]):
    """Reading a new key waits (0.5 s at most) until a second thread reads it
    too: both then read 0 unless a lock keeps the second one out."""

    barrier = threading.Barrier(2, timeout=0.5)

    def __missing__(self, key: object) -> int:
        try:
            self.barrier.wait()
        except threading.BrokenBarrierError:
            self.barrier.reset()
        return 0


def test_two_threads_adding_one_new_key_count_two() -> None:
    tally: Tally[str] = Tally()
    tally._counts = _Overlap()
    threads = [threading.Thread(target=tally.add, args=("k",)) for _ in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=5)
    assert tally["k"] == 2


def test_reads_and_comparisons() -> None:
    tally: Tally[str] = Tally()
    assert not tally and tally["absent"] == 0 and tally == {}
    tally.add("a")
    tally.add("a", 2)
    tally.add("b")
    assert tally["a"] == 3 and len(tally) == 2
    assert tally == Counter(a=3, b=1) and tally == {"a": 3, "b": 1}
    assert tally != {"a": 3}
    assert tally.counts() == Counter(a=3, b=1)
    copy = tally.counts()
    copy["a"] = 0
    assert tally["a"] == 3  # a copy
    assert repr(tally) == "Tally({'a': 3, 'b': 1})"
    tally.clear()
    assert tally == {} and not tally
