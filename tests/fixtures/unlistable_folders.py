# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Folders this process cannot list: what a mode does to every user but root,
and a network mount that went away to root as well."""

from __future__ import annotations

import errno
import os
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import pytest

REASON = os.strerror(errno.ESTALE)


@contextmanager
def unlistable(
    monkeypatch: pytest.MonkeyPatch,
    *folders: Path,
    listings: range | None = None,
    error: int = errno.ESTALE,
) -> Iterator[None]:
    """Listing one of ``folders`` fails with ``error``: every time, or only
    the listings of it whose number (from 0) is in ``listings``."""
    seen = dict.fromkeys(map(str, folders), 0)
    real = os.scandir

    def scandir(path: Any = ".") -> Any:
        if (name := str(path)) in seen:
            number = seen[name]
            seen[name] += 1
            if listings is None or number in listings:
                raise OSError(error, os.strerror(error), name)
        return real(path)

    with monkeypatch.context() as patched:
        patched.setattr(os, "scandir", scandir)
        yield
