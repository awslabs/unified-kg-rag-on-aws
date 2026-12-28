# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""The console's own records: the questions asked through it and the jobs
it ran, in one SQLite file under its cache directory (``console.sqlite3``).

The dashboard reads it. It holds the question text, who asked it (the
trusted identity header's, when the console takes one), a failed question's
error text (the operator's: it can name a store's address or an index) and
the names of the steps a partial answer was given without
(``failed_steps``), never an answer or a source. The questions of everyone
who uses the console are in it, and ``GET /api/history`` lists them to
anyone signed in, without the error texts; delete the file, or use the
dashboard's Clear, to forget them.
"""

from __future__ import annotations

import json
import sqlite3
import threading
import time
from collections.abc import Collection, Iterator
from contextlib import AbstractContextManager, contextmanager
from pathlib import Path
from typing import Any

from unified_kg_rag.adapters.local.sqlite_util import (
    DISK_HINT,
    connect,
    read_snapshot,
    typed_errors,
    write_transaction,
)
from unified_kg_rag.shared.exceptions import (
    StoreConfigurationError,
    StoreConnectionError,
    StoreTimeoutError,
)
from unified_kg_rag.shared.utils.common import error_name

# How long a statement waits for another console's write lock on the file:
# sqlite3.connect's default, which the store waited before it opened the
# file through sqlite_util.
_LOCK_TIMEOUT_SECONDS = 5.0
# How long an open waits before it tries again when SQLite refused it at once
# (see ConsoleStore.__init__): short against the lock timeout it retries in.
_OPEN_RETRY_SECONDS = 0.05

_SCHEMA = (
    """
CREATE TABLE IF NOT EXISTS queries (
    id TEXT PRIMARY KEY,
    created REAL NOT NULL,
    question TEXT NOT NULL,
    requested_strategy TEXT NOT NULL,
    strategy TEXT,
    suffix TEXT,
    latency_seconds REAL,
    outcome TEXT NOT NULL,
    abstained INTEGER NOT NULL DEFAULT 0,
    abstention_reason TEXT,
    rerank_status TEXT,
    failed_steps TEXT,
    usage TEXT,
    cost_usd REAL,
    trace_id TEXT,
    error TEXT,
    user_id TEXT
)""",
    "CREATE INDEX IF NOT EXISTS queries_created ON queries (created)",
    """
CREATE TABLE IF NOT EXISTS jobs (
    id TEXT PRIMARY KEY,
    kind TEXT NOT NULL,
    namespace TEXT NOT NULL,
    created REAL NOT NULL,
    record TEXT NOT NULL
)""",
)

QUERY_COLUMNS = (
    "id",
    "created",
    "question",
    "requested_strategy",
    "strategy",
    "suffix",
    "latency_seconds",
    "outcome",
    "abstained",
    "abstention_reason",
    "rerank_status",
    "failed_steps",
    "usage",
    "cost_usd",
    "trace_id",
    "error",
    "user_id",
)

# The query columns added after the first release of the file, each with the
# statement that adds it: an existing file gains them on open.
_ADDED_QUERY_COLUMNS = {
    "abstention_reason": "ALTER TABLE queries ADD COLUMN abstention_reason TEXT",
    "user_id": "ALTER TABLE queries ADD COLUMN user_id TEXT",
    # The steps a partial answer was given without, a JSON list of their
    # names; NULL for none (and for the rows written before it).
    "failed_steps": "ALTER TABLE queries ADD COLUMN failed_steps TEXT",
}


class ConsoleStore:
    """Thread-safe access to ``console.sqlite3`` (one connection, one lock:
    the console writes a row per question and per job update), opened, written
    and with its errors typed as the embedded stores' are
    (``adapters.local.sqlite_util``: WAL mode, one write transaction per
    change, a full disk said as one)."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self._lock = threading.Lock()
        # Consoles opening a file an older one wrote (in the rollback
        # journal) at once each switch it to WAL: SQLite answers the one that
        # loses the race "database is locked" at once, without the busy wait
        # (its deadlock rule), so the open is tried again until the lock
        # timeout has passed, as a busy wait would.
        deadline = time.monotonic() + _LOCK_TIMEOUT_SECONDS
        while True:
            try:
                with self._lock, self._errors("open the console's records"):
                    self._db = connect(
                        str(path),
                        timeout_seconds=_LOCK_TIMEOUT_SECONDS,
                        schema=_SCHEMA,
                        migrate=_add_missing_columns,
                    )
                break
            except StoreTimeoutError:
                if time.monotonic() >= deadline:
                    raise
                time.sleep(_OPEN_RETRY_SECONDS)
        self._db.row_factory = sqlite3.Row
        # The dashboard's connection (``reading``), opened on its first view.
        self._read_lock = threading.Lock()
        self._reader: sqlite3.Connection | None = None

    def _errors(self, operation: str) -> AbstractContextManager[None]:
        """Re-raise SQLite and file errors as typed store errors."""
        return typed_errors(
            lambda e: StoreTimeoutError(
                f"Console store: could not {operation}: SQLite database "
                f"'{self.path}' stayed locked for {_LOCK_TIMEOUT_SECONDS}s "
                f"({error_name(e)}). Another console is writing to it; SQLite "
                "allows one writer at a time."
            ),
            lambda e: StoreConfigurationError(
                f"Console store: could not {operation} on SQLite database "
                f"'{self.path}': {error_name(e)}. Check the path (under the "
                "console's --cache-directory) is a writable SQLite file on a local "
                "filesystem; deleting the file forgets only the console's records."
            ),
            lambda e: StoreConnectionError(
                f"Console store: could not {operation} on SQLite database "
                f"'{self.path}': {error_name(e)}: {DISK_HINT}."
            ),
        )

    def close(self) -> None:
        with self._lock:
            self._db.close()
        with self._read_lock:
            if self._reader is not None:
                self._reader.close()
                self._reader = None

    def record_query(self, row: dict[str, Any]) -> None:
        values = {name: row.get(name) for name in QUERY_COLUMNS}
        values["usage"] = json.dumps(row["usage"]) if row.get("usage") else None
        values["failed_steps"] = (
            json.dumps(list(row["failed_steps"])) if row.get("failed_steps") else None
        )
        values["abstained"] = int(bool(row.get("abstained")))
        values.setdefault("created", time.time())
        if values["created"] is None:
            values["created"] = time.time()
        with (
            self._lock,
            self._errors("record a question"),
            write_transaction(self._db) as db,
        ):
            db.execute(
                f"INSERT OR REPLACE INTO queries ({', '.join(QUERY_COLUMNS)}) "  # nosec B608 - fixed column names
                f"VALUES ({', '.join('?' for _ in QUERY_COLUMNS)})",
                [values[name] for name in QUERY_COLUMNS],
            )

    def queries(self, *, since: float = 0.0, limit: int = 1000) -> list[dict[str, Any]]:
        with self._lock, self._errors("read the questions"):
            rows = self._db.execute(
                "SELECT * FROM queries WHERE created >= ? ORDER BY created DESC LIMIT ?",
                (since, limit),
            ).fetchall()
        return [_query_row(row) for row in rows]

    @contextmanager
    def reading(self, operation: str) -> Iterator[sqlite3.Connection]:
        """A read connection of its own, with errors typed, in one read
        snapshot: for a reader that aggregates in SQL (the dashboard), so a
        row recorded between two of its statements is in neither. In WAL
        mode the writes (a question's history row) do not wait for it."""
        with self._read_lock, self._errors(operation):
            if self._reader is None:
                self._reader = connect(
                    str(self.path), timeout_seconds=_LOCK_TIMEOUT_SECONDS
                )
            with read_snapshot(self._reader) as db:
                yield db

    def clear_queries(self) -> int:
        with (
            self._lock,
            self._errors("clear the questions"),
            write_transaction(self._db) as db,
        ):
            count = db.execute("DELETE FROM queries").rowcount
        return int(count)

    def save_job(self, record: dict[str, Any]) -> None:
        with (
            self._lock,
            self._errors("record a job"),
            write_transaction(self._db) as db,
        ):
            db.execute(
                "INSERT OR REPLACE INTO jobs (id, kind, namespace, created, record) "
                "VALUES (?, ?, ?, ?, ?)",
                (
                    record["id"],
                    record["kind"],
                    record["namespace"],
                    record["created"],
                    json.dumps(record, default=str),
                ),
            )

    def jobs(
        self,
        *,
        limit: int | None = 200,
        since: float | None = None,
        statuses: Collection[str] | None = None,
    ) -> list[dict[str, Any]]:
        """The newest job records (``limit``; ``None``: all), created at or
        after ``since`` and in one of ``statuses`` when given."""
        where = ["created >= ?"]
        params: list[float | str] = [since or 0.0]
        if statuses is not None:
            marks = ", ".join("?" for _ in statuses)
            where.append(f"json_extract(record, '$.status') IN ({marks})")
            params.extend(statuses)
        with self._lock, self._errors("read the jobs"):
            rows = self._db.execute(
                f"SELECT record FROM jobs WHERE {' AND '.join(where)} "  # nosec B608 - fixed clauses, values bound
                "ORDER BY created DESC LIMIT ?",
                (*params, -1 if limit is None else limit),
            ).fetchall()
        return [json.loads(row["record"]) for row in rows]

    def job(self, job_id: str) -> dict[str, Any] | None:
        """The record of job ``job_id``, or ``None``."""
        with self._lock, self._errors("read a job"):
            row = self._db.execute(
                "SELECT record FROM jobs WHERE id = ?", (job_id,)
            ).fetchone()
        return json.loads(row["record"]) if row else None


def _missing_columns(db: sqlite3.Connection) -> list[str]:
    """The added query columns the file lacks."""
    have = {r[1] for r in db.execute("PRAGMA table_info(queries)")}
    return [name for name in _ADDED_QUERY_COLUMNS if name not in have]


def _add_missing_columns(db: sqlite3.Connection) -> None:
    """Add the query columns a file an older console wrote lacks. Only then
    is the write lock taken (a reader of a current file would hold its
    commit), and they are checked again under it: another console opening
    the file at once may add them first."""
    if _missing_columns(db):
        with write_transaction(db):
            for name in _missing_columns(db):
                db.execute(_ADDED_QUERY_COLUMNS[name])


def _query_row(row: sqlite3.Row) -> dict[str, Any]:
    data = dict(row)
    data["usage"] = json.loads(data["usage"]) if data.get("usage") else None
    data["failed_steps"] = (
        json.loads(data["failed_steps"]) if data.get("failed_steps") else []
    )
    data["abstained"] = bool(data.get("abstained"))
    return data
