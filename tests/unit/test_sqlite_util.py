# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""The SQLite plumbing of the embedded stores (``adapters.local.sqlite_util``)."""

from __future__ import annotations

import contextlib
import errno
import sqlite3
import threading
from pathlib import Path

import pytest

from unified_kg_rag.adapters.local.sqlite_util import (
    connect,
    fenced_write_transaction,
    is_disk_error,
    is_locked,
    read_snapshot,
    typed_errors,
)
from unified_kg_rag.shared.exceptions import (
    NamespaceLeaseError,
    StoreConfigurationError,
    StoreConnectionError,
    StoreTimeoutError,
)
from unified_kg_rag.shared.write_fence import install_write_fence, remove_write_fence

pytestmark = pytest.mark.unit


def test_connect_sets_wal_busy_timeout_and_schema(tmp_path: Path) -> None:
    path = tmp_path / "nested" / "db.sqlite3"
    connection = connect(
        str(path), timeout_seconds=1.5, schema=["CREATE TABLE t (x TEXT)"]
    )
    assert connection.execute("PRAGMA journal_mode").fetchone()[0] == "wal"
    assert connection.execute("PRAGMA busy_timeout").fetchone()[0] == 1500
    assert connection.execute("SELECT count(*) FROM t").fetchone()[0] == 0
    connection.close()


def test_connect_closes_the_connection_when_the_schema_fails(tmp_path: Path) -> None:
    opened: list[sqlite3.Connection] = []

    def migrate(connection: sqlite3.Connection) -> None:
        opened.append(connection)
        raise sqlite3.OperationalError("cannot migrate")

    with pytest.raises(sqlite3.OperationalError):
        connect(str(tmp_path / "db.sqlite3"), timeout_seconds=1, migrate=migrate)
    with pytest.raises(sqlite3.ProgrammingError, match="closed"):
        opened[0].execute("SELECT 1")


def test_lock_errors_are_told_apart(tmp_path: Path) -> None:
    path = tmp_path / "db.sqlite3"
    holder = sqlite3.connect(path, isolation_level=None)
    holder.execute("BEGIN EXCLUSIVE")
    waiter = sqlite3.connect(path, timeout=0.05)
    with pytest.raises(sqlite3.OperationalError) as locked:
        waiter.execute("CREATE TABLE t (x TEXT)")
    holder.close()
    waiter.close()
    assert is_locked(locked.value)
    assert not is_locked(sqlite3.OperationalError("no such table: t"))


def test_typed_errors_maps_and_passes_typed_errors_through() -> None:
    def errors() -> object:
        return typed_errors(
            lambda e: StoreTimeoutError(f"locked: {e}"),
            lambda e: StoreConfigurationError(f"failed: {e}"),
            lambda e: StoreConnectionError(f"disk: {e}"),
        )

    with pytest.raises(StoreTimeoutError, match="locked"), errors():
        raise sqlite3.OperationalError("database is locked")
    with pytest.raises(StoreConfigurationError, match="failed"), errors():
        raise sqlite3.DatabaseError("file is not a database")
    with pytest.raises(StoreConfigurationError, match="failed"), errors():
        raise PermissionError("read-only")
    with pytest.raises(StoreConnectionError, match="disk"), errors():
        raise sqlite3.OperationalError("database or disk is full")
    with pytest.raises(StoreConnectionError, match="disk"), errors():
        raise OSError(errno.ENOSPC, "No space left on device")
    # A nested block's StoreTimeoutError (an OSError) is not wrapped again.
    with pytest.raises(StoreTimeoutError, match="inner"), errors():
        raise StoreTimeoutError("inner")


def _coded(code: int, message: str = "error") -> sqlite3.OperationalError:
    error = sqlite3.OperationalError(message)
    error.sqlite_errorcode = code  # type: ignore[attr-defined]
    return error


@pytest.mark.parametrize(
    ("code", "locked", "disk"),
    [
        (5, True, False),  # SQLITE_BUSY
        (6, True, False),  # SQLITE_LOCKED
        (6 | (1 << 8), True, False),  # SQLITE_LOCKED_SHAREDCACHE (extended)
        (10, False, True),  # SQLITE_IOERR
        (10 | (3 << 8), False, True),  # SQLITE_IOERR_WRITE (extended)
        (13, False, True),  # SQLITE_FULL
        (1, False, False),  # SQLITE_ERROR
        (14, False, False),  # SQLITE_CANTOPEN: the path, not the disk
    ],
)
def test_error_codes_are_told_apart_by_their_primary_code(
    code: int, locked: bool, disk: bool
) -> None:
    # The message would say otherwise: the code decides.
    error = _coded(code, "database is locked; disk is full")
    assert is_locked(error) is locked
    assert is_disk_error(error) is disk


def test_a_read_snapshot_does_not_see_a_write_between_its_reads(
    tmp_path: Path,
) -> None:
    path = str(tmp_path / "db.sqlite3")
    reader = connect(path, timeout_seconds=1, schema=["CREATE TABLE t (x INTEGER)"])
    writer = connect(path, timeout_seconds=1)
    writer.execute("INSERT INTO t VALUES (1)")
    with read_snapshot(reader) as connection:
        first = connection.execute("SELECT count(*) FROM t").fetchone()[0]
        writer.execute("INSERT INTO t VALUES (2)")
        second = connection.execute("SELECT count(*) FROM t").fetchone()[0]
    assert (first, second) == (1, 1)
    assert not reader.in_transaction
    assert reader.execute("SELECT count(*) FROM t").fetchone()[0] == 2
    # Inside an open transaction, that transaction is the snapshot: the block
    # neither begins another nor ends the caller's.
    reader.execute("BEGIN")
    reader.execute("SELECT count(*) FROM t").fetchone()
    with read_snapshot(reader):
        writer.execute("INSERT INTO t VALUES (3)")
    assert reader.in_transaction
    assert reader.execute("SELECT count(*) FROM t").fetchone()[0] == 2
    reader.execute("ROLLBACK")
    reader.close()
    writer.close()


class _Refusing:
    def __init__(self, held: bool = True) -> None:
        self.held = held
        self.checks: list[str] = []

    def check(self) -> None:
        self.checks.append("check")
        raise NamespaceLeaseError("lost")

    def check_held(self) -> None:
        self.checks.append("check_held")
        if not self.held:
            raise NamespaceLeaseError("lost while waiting")


class _RefusingOnceHeld(_Refusing):
    def check(self) -> None:
        self.checks.append("check")


def test_a_fenced_write_transaction_checks_the_fence_before_and_once_holding(
    tmp_path: Path,
) -> None:
    path = str(tmp_path / "db.sqlite3")
    connection = connect(path, timeout_seconds=1, schema=["CREATE TABLE t (x TEXT)"])
    lock = threading.RLock()

    def write(fence: _Refusing) -> None:
        token = install_write_fence(fence)
        try:
            with fenced_write_transaction(
                lock, contextlib.nullcontext(), lambda: connection
            ) as held:
                held.execute("INSERT INTO t VALUES ('x')")
        finally:
            remove_write_fence(token)

    refusing = _Refusing()
    with pytest.raises(NamespaceLeaseError, match="lost"):
        write(refusing)
    # Refused before the lock: no transaction was begun.
    assert refusing.checks == ["check"]
    late = _RefusingOnceHeld(held=False)
    with pytest.raises(NamespaceLeaseError, match="while waiting"):
        write(late)
    assert late.checks == ["check", "check_held"]
    assert not connection.in_transaction
    assert connection.execute("SELECT count(*) FROM t").fetchone()[0] == 0
    connection.close()
