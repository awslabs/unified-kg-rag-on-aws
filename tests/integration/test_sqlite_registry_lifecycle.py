# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""The embedded (SQLite) doc-status registry over a run's lifetime.

A run leaves its records in the registry's main database file, not only in
its write-ahead log, so a copy of the ``*.sqlite3`` files holds them; and a
run whose registry lost the namespace's documents while the stores still
hold them stops before it writes, as one whose stores lost them does.
"""

from __future__ import annotations

import shutil
import sqlite3
from pathlib import Path

import pytest

from tests.fixtures.fakes.model_servers import FakeOllama
from tests.integration import test_embedded_e2e as e2e
from tests.integration.test_pipeline_id_rerun import _setup, _write_corpus
from unified_kg_rag.domain.models import PipelineStageStatus
from unified_kg_rag.shared.exceptions import ConfigurationError

pytestmark = pytest.mark.integration

_CORPUS = {
    "a1.txt": "Acme Inc and Buyer trade goods 1.",
    "a2.txt": "Depot and Globex trade cash 2.",
}


def _records(path: Path) -> int:
    connection = sqlite3.connect(path)
    try:
        return int(connection.execute("SELECT count(*) FROM documents").fetchone()[0])
    finally:
        connection.close()


def test_a_closed_run_leaves_its_records_in_the_main_database_file(
    tmp_path: Path,
) -> None:
    config, providers, _ = _setup(tmp_path, lambda unit: False)
    source = tmp_path / "corpus"
    _write_corpus(source, _CORPUS)
    context = e2e._ingest(config, providers, source, tmp_path / "P0")
    assert context.status is PipelineStageStatus.COMPLETED, e2e._errors(context)
    registry = Path(config.providers.doc_status.sqlite_path)
    # A copy of the database file alone (a backup or sync that skips -wal).
    copy = tmp_path / "copy" / registry.name
    copy.parent.mkdir()
    shutil.copy(registry, copy)
    assert not Path(f"{copy}-wal").exists()
    assert _records(copy) == 2


def test_a_registry_emptied_over_populated_stores_stops_the_run(
    tmp_path: Path,
) -> None:
    config = e2e._config(tmp_path / "stores", tmp_path / "viz")
    server = FakeOllama(e2e._respond, e2e.ANSWER, e2e.DIM)
    providers = e2e._providers(config, server, e2e.FakeCrossEncoder("r"))
    source = tmp_path / "corpus"
    _write_corpus(source, _CORPUS)
    context = e2e._ingest(config, providers, source, tmp_path / "P0")
    assert context.status is PipelineStageStatus.COMPLETED, e2e._errors(context)
    registry = Path(config.providers.doc_status.sqlite_path)
    for path in registry.parent.glob(f"{registry.name}*"):
        path.unlink()
    # A document deleted meanwhile: indexed as new, the rest would keep it.
    (source / "a2.txt").unlink()
    calls = len(server.chat_models)
    assert calls > 0
    with pytest.raises(
        ConfigurationError,
        match=r"holds no document of index namespace 'default'.*indexing.reset: true",
    ):
        e2e._ingest(config, providers, source, tmp_path / "P1")
    # Refused before its first model call: the whole corpus is not paid for
    # again.
    assert len(server.chat_models) == calls
    # The documented remedy rebuilds the stores and the registry.
    config.indexing.reset = True
    context = e2e._ingest(config, providers, source, tmp_path / "P2")
    assert context.status is PipelineStageStatus.COMPLETED, e2e._errors(context)
    config.indexing.reset = False
    assert _records(registry) == 1
    context = e2e._ingest(config, providers, source, tmp_path / "P3")
    assert context.status is PipelineStageStatus.COMPLETED, e2e._errors(context)
