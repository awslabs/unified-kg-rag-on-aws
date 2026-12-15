# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Counts that a fake or a callback adds to from the package's worker threads.

A ``collections.Counter`` that two threads change can lose a count:
``c[k] += 1`` reads the key (a new key through the Python method
``Counter.__missing__``) and writes it back in two steps, and a second thread
can read between them. A required CI check failed so
(``test_optional_gleaning``: ``Counter({'gleaning': 2, 'graph': 1})``).
:class:`Tally` adds under one lock. ``tests/unit/test_shared_counters.py``
keeps a fake or a callback from changing a shared ``Counter`` without one.
"""

from __future__ import annotations

import threading
from collections import Counter
from collections.abc import Hashable, Mapping
from typing import Generic, TypeVar

K = TypeVar("K", bound=Hashable)


class Tally(Generic[K]):
    """Counts by key: :meth:`add` takes the lock, and each read returns the
    counts at that moment. Compares equal to a mapping of the same counts."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._counts: Counter[K] = Counter()

    def add(self, key: K, n: int = 1) -> None:
        with self._lock:
            self._counts[key] += n

    def counts(self) -> Counter[K]:
        """A copy of the counts."""
        with self._lock:
            return Counter(self._counts)

    def clear(self) -> None:
        with self._lock:
            self._counts.clear()

    def __getitem__(self, key: K) -> int:
        with self._lock:
            return self._counts.get(key, 0)

    def __len__(self) -> int:
        with self._lock:
            return len(self._counts)

    def __eq__(self, other: object) -> bool:
        if isinstance(other, Tally):
            return self.counts() == other.counts()
        if isinstance(other, Mapping):
            return self.counts() == Counter(other)
        return NotImplemented

    def __repr__(self) -> str:
        return f"Tally({dict(self.counts())!r})"
