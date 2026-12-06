# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""The SQLite plumbing the embedded stores share.

The graph store, the search engine and the doc-status registry each keep one
connection per database file behind a lock, in WAL mode, waiting up to
``search.store_timeout_seconds`` for another writer's lock. This module opens
that connection, runs their transactions and tells a lock timeout apart from
other SQLite errors and from a full or failing disk; each store words its own
typed errors.
"""

from __future__ import annotations

import errno
import sqlite3
from collections.abc import Callable, Iterable, Iterator
from contextlib import AbstractContextManager, contextmanager
from pathlib import Path

from unified_kg_rag.shared import GraphRAGException
from unified_kg_rag.shared.write_fence import check_fences_held, check_write_fence

# SQLITE_BUSY / SQLITE_LOCKED (the primary codes of their extended ones).
_LOCKED_CODES = {5, 6}
# SQLITE_IOERR / SQLITE_FULL, and the file errors of a full or failing disk.
_DISK_CODES = {10, 13}
_DISK_ERRNOS = {errno.ENOSPC, errno.EDQUOT, errno.EIO}
# How a store's message names a disk error (``typed_errors``' ``disk``).
DISK_HINT = (
    "the disk is full or failing: free space on it, or move the database to "
    "another disk, then re-run"
)


def is_locked(error: sqlite3.Error) -> bool:
    """Whether ``error`` is another connection holding the lock."""
    code = getattr(error, "sqlite_errorcode", None)
    if code is not None:
        return (int(code) & 0xFF) in _LOCKED_CODES
    message = str(error).lower()
    return "locked" in message or "busy" in message


def is_disk_error(error: BaseException) -> bool:
    """Whether ``error`` is the disk failing a read or write: full
    (``SQLITE_FULL``, ``ENOSPC``, ``EDQUOT``) or an I/O error
    (``SQLITE_IOERR``, ``EIO``), not the database or the path."""
    if isinstance(error, sqlite3.Error):
        code = getattr(error, "sqlite_errorcode", None)
        if code is not None:
            return (int(code) & 0xFF) in _DISK_CODES
        message = str(error).lower()
        return "disk is full" in message or "disk i/o error" in message
    return isinstance(error, OSError) and error.errno in _DISK_ERRNOS


def connect(
    path: str,
    *,
    timeout_seconds: float,
    schema: Iterable[str] = (),
    migrate: Callable[[sqlite3.Connection], None] | None = None,
) -> sqlite3.Connection:
    """A connection to ``path`` (created with its directory; ``":memory:"``
    for a private in-memory one) in autocommit and WAL mode, with ``schema``
    applied and then ``migrate``; closed again when either fails.

    Statements wait ``timeout_seconds`` for another connection's lock.
    """
    if path != ":memory:":
        Path(path).parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(
        path,
        timeout=timeout_seconds,
        check_same_thread=False,
        isolation_level=None,
    )
    try:
        # nosemgrep: python.sqlalchemy.security.sqlalchemy-execute-raw-query.sqlalchemy-execute-raw-query, python.lang.security.audit.formatted-sql-query.formatted-sql-query - int() value
        connection.execute(f"PRAGMA busy_timeout = {int(timeout_seconds * 1000)}")
        connection.execute("PRAGMA journal_mode=WAL")
        for statement in schema:
            connection.execute(statement)
        if migrate is not None:
            migrate(connection)
    except BaseException:
        connection.close()
        raise
    return connection


@contextmanager
def typed_errors(
    locked: Callable[[sqlite3.Error], Exception],
    failed: Callable[[Exception], Exception],
    disk: Callable[[Exception], Exception],
) -> Iterator[None]:
    """Re-raise a lock timeout as ``locked(error)``, a full or failing disk
    (:func:`is_disk_error`) as ``disk(error)`` and any other SQLite or file
    error as ``failed(error)``; a framework error passes unchanged (a nested
    block already typed it)."""
    try:
        yield
    except GraphRAGException:
        # StoreTimeoutError is an OSError: the OSError branch would wrap it.
        raise
    except sqlite3.Error as e:
        if is_locked(e):
            raise locked(e) from e
        raise (disk(e) if is_disk_error(e) else failed(e)) from e
    except OSError as e:
        raise (disk(e) if is_disk_error(e) else failed(e)) from e


@contextmanager
def write_transaction(connection: sqlite3.Connection) -> Iterator[sqlite3.Connection]:
    """A write transaction, rolled back when the block or its ``COMMIT``
    raises. SQLite rolls a transaction back itself on some errors
    (``SQLITE_FULL``, ``SQLITE_IOERR``): a ``ROLLBACK`` then fails ("no
    transaction is active") and would replace the error that ended the
    block. A ``COMMIT`` that fails may leave it open: rolled back, the next
    write's ``BEGIN`` does not fail on it."""
    connection.execute("BEGIN IMMEDIATE")
    try:
        yield connection
        connection.execute("COMMIT")
    except BaseException:
        if connection.in_transaction:
            connection.execute("ROLLBACK")
        raise


@contextmanager
def fenced_write_transaction(
    lock: AbstractContextManager[object],
    errors: AbstractContextManager[None],
    connection: Callable[[], sqlite3.Connection],
) -> Iterator[sqlite3.Connection]:
    """A :func:`write_transaction` on ``connection()`` under ``lock`` with
    its errors typed by ``errors``, fenced like a store request
    (``shared.write_fence``): the takeover wait before the lock, the fence
    once the database's write lock is held, so a write of a run that gave
    its lease up stops, and one past the check commits before the next
    holder's first write can begin. Every embedded store's data writes take
    it; the namespace lease's own writes do not (they are how a run holds
    the right to write)."""
    check_write_fence()
    with lock, errors, write_transaction(connection()) as held:
        check_fences_held()
        yield held


@contextmanager
def read_snapshot(connection: sqlite3.Connection) -> Iterator[sqlite3.Connection]:
    """One read transaction: every statement of the block reads the same
    snapshot (in WAL mode a reader does not block the writer). Inside an open
    transaction, that transaction is the snapshot."""
    own = not connection.in_transaction
    if own:
        connection.execute("BEGIN")
    try:
        yield connection
    finally:
        if own and connection.in_transaction:
            connection.execute("ROLLBACK")
