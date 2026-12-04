# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""A full or failing disk is reported as one, by every store (e2e-l2-4,
e2e-v-1): SQLite's ``SQLITE_FULL`` reaches the message (``write_transaction``
does not replace it with a failed ``ROLLBACK``) and is a
``StoreConnectionError`` naming the disk, not the configuration hint of a
corrupt file or an unwritable path; an OpenSearch write block answered 403
is not a denied credential."""

from __future__ import annotations

import errno
import sqlite3
from pathlib import Path
from unittest.mock import MagicMock

import pytest
from opensearchpy.exceptions import TransportError

from unified_kg_rag.adapters.aws.opensearch import OpenSearchClient
from unified_kg_rag.adapters.doc_status.sqlite import SQLiteDocStatusStore
from unified_kg_rag.adapters.local.search_engine.engine import SQLiteSearchEngine
from unified_kg_rag.adapters.local.sqlite_graph import SQLiteGraphStore
from unified_kg_rag.adapters.local.sqlite_util import (
    is_disk_error,
    write_transaction,
)
from unified_kg_rag.domain.models import Config
from unified_kg_rag.shared.exceptions import (
    DocStatusRegistryError,
    ErrorClass,
    StoreAccessDeniedError,
    StoreConnectionError,
    classify,
)

pytestmark = pytest.mark.unit

# A database capped at this many pages fills up after a few rows: SQLite
# answers SQLITE_FULL as on a full disk.
_PAGES = 40


def _fill(connection: sqlite3.Connection) -> None:
    connection.execute("CREATE TABLE IF NOT EXISTS fill (x BLOB)")
    for _ in range(100):
        connection.execute("INSERT INTO fill VALUES (randomblob(4096))")


def _sqlite_full() -> sqlite3.Error:
    connection = sqlite3.connect(":memory:", isolation_level=None)
    connection.execute(f"PRAGMA max_page_count={_PAGES}")
    try:
        _fill(connection)
    except sqlite3.Error as e:
        return e
    finally:
        connection.close()
    raise AssertionError("the capped database did not fill up")


def test_a_full_database_s_error_is_not_replaced_by_the_rollback(
    tmp_path: Path,
) -> None:
    connection = sqlite3.connect(tmp_path / "db.sqlite3", isolation_level=None)
    connection.execute(f"PRAGMA max_page_count={_PAGES}")
    with pytest.raises(sqlite3.OperationalError) as raised:
        with write_transaction(connection):
            _fill(connection)
    # SQLite rolled the transaction back itself; a ROLLBACK then failed with
    # "cannot rollback - no transaction is active" and hid this.
    assert raised.value.sqlite_errorname == "SQLITE_FULL"
    assert is_disk_error(raised.value)
    assert not connection.in_transaction
    connection.close()


def test_a_failed_commit_is_rolled_back(tmp_path: Path) -> None:
    connection = sqlite3.connect(tmp_path / "db.sqlite3", isolation_level=None)
    connection.executescript(
        "PRAGMA foreign_keys = ON;"
        "CREATE TABLE parent (id INTEGER PRIMARY KEY);"
        "CREATE TABLE child (parent_id INTEGER REFERENCES parent(id)"
        " DEFERRABLE INITIALLY DEFERRED);"
    )
    # A deferred constraint fails the COMMIT and leaves the transaction open.
    with pytest.raises(sqlite3.IntegrityError), write_transaction(connection):
        connection.execute("INSERT INTO child VALUES (1)")
    assert not connection.in_transaction
    with write_transaction(connection):
        connection.execute("INSERT INTO parent VALUES (1)")
    assert connection.execute("SELECT count(*) FROM parent").fetchone()[0] == 1
    connection.close()


@pytest.mark.parametrize(
    "error, disk",
    [
        (OSError(errno.ENOSPC, "No space left on device"), True),
        (OSError(errno.EIO, "Input/output error"), True),
        (PermissionError(errno.EACCES, "Permission denied"), False),
        (sqlite3.DatabaseError("file is not a database"), False),
        (sqlite3.OperationalError("database or disk is full"), True),
    ],
)
def test_is_disk_error(error: BaseException, disk: bool) -> None:
    assert is_disk_error(error) is disk


def _assert_disk(error: BaseException, setting: str) -> None:
    assert "SQLITE_FULL" in str(error)
    assert "disk is full" in str(error)
    assert setting in str(error)
    # Not the hint of a corrupt file or a path to check.
    assert "this release wrote" not in str(error)
    assert "Check the path" not in str(error)


def test_the_search_engine_reports_a_full_disk(tmp_path: Path) -> None:
    engine = SQLiteSearchEngine(str(tmp_path / "vector.sqlite3"))
    engine.create_index("x", {"mappings": {"properties": {"text": {"type": "text"}}}})
    engine.connection.execute(f"PRAGMA max_page_count={_PAGES}")
    with pytest.raises(StoreConnectionError) as raised:
        engine.bulk_index(
            "x",
            [{"id": f"d{i}", "text": "word " * 2000} for i in range(200)],
            refresh=True,
        )
    _assert_disk(raised.value, "providers.vector.sqlite_path")
    assert classify(raised.value) is ErrorClass.STORE_UNREACHABLE
    engine.close()


def test_the_graph_store_reports_a_full_disk(tmp_path: Path) -> None:
    store = SQLiteGraphStore(tmp_path / "graph.sqlite3")
    store.connection.execute(f"PRAGMA max_page_count={_PAGES}")
    with pytest.raises(StoreConnectionError) as raised:
        with store.transaction("write vertices") as connection:
            _fill(connection)
    _assert_disk(raised.value, "providers.graph.sqlite_path")
    store.close()


def test_the_doc_status_registry_reports_a_full_disk(tmp_path: Path) -> None:
    store = SQLiteDocStatusStore(Config(), tmp_path / "doc-status.sqlite3")
    full = _sqlite_full()
    with pytest.raises(DocStatusRegistryError) as raised:
        with store._registry_errors("write records"):
            raise full
    _assert_disk(raised.value, "providers.doc_status.sqlite_path")
    store.close()


def _opensearch() -> OpenSearchClient:
    client = OpenSearchClient.__new__(OpenSearchClient)
    client._client = MagicMock()
    client.config = Config()
    return client


def _forbidden(error_type: str) -> TransportError:
    return TransportError(
        403,
        error_type,
        {"error": {"type": error_type, "root_cause": [{"type": error_type}]}},
    )


def test_an_opensearch_write_block_is_not_a_denied_credential() -> None:
    client = _opensearch()
    client.client.indices.exists.return_value = False
    client.client.indices.create.side_effect = _forbidden(
        "index_create_block_exception"
    )
    with pytest.raises(StoreConnectionError) as raised:
        client.create_index("docs", {})
    assert not isinstance(raised.value, StoreAccessDeniedError)
    assert "flood-stage watermark" in str(raised.value)
    assert classify(raised.value) is ErrorClass.STORE_UNREACHABLE


def test_an_opensearch_denial_stays_a_denial() -> None:
    client = _opensearch()
    client.client.indices.exists.return_value = False
    client.client.indices.create.side_effect = _forbidden("security_exception")
    with pytest.raises(StoreAccessDeniedError):
        client.create_index("docs", {})
