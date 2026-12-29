# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Folders this process cannot list and files it cannot read: what a mode does
to every user but root, and a network mount that went away to root as well."""

from __future__ import annotations

import builtins
import errno
import io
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


@contextmanager
def unreadable(monkeypatch: pytest.MonkeyPatch, *files: Path) -> Iterator[None]:
    """Opening one of ``files`` fails with ``ESTALE``."""
    names = set(map(str, files))
    real = io.open

    def open_(file: Any, *args: Any, **kwargs: Any) -> Any:
        if str(file) in names:
            raise OSError(errno.ESTALE, REASON, str(file))
        return real(file, *args, **kwargs)

    with monkeypatch.context() as patched:
        # Path.open calls the one, code that opens a path itself the other.
        patched.setattr(io, "open", open_)
        patched.setattr(builtins, "open", open_)
        yield


def not_utf8(name: str, suffix: str, folder: Path) -> str:
    """The path in ``folder`` of a new file whose CP949 ``name`` is no UTF-8,
    as a run shows it; skips on a file system that takes no such name."""
    encoded = name.encode("cp949")
    try:
        (folder / (os.fsdecode(encoded) + suffix)).write_text("{}", encoding="utf-8")
    except OSError:
        pytest.skip("this file system takes UTF-8 names alone")
    return "".join(f"\\x{byte:02x}" for byte in encoded) + suffix
