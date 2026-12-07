# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""A pipeline id of one source scope run again after another scope's run.

A reset of scope A killed mid-rebuild moves scope B's records into A
(PENDING, so the next run removes what the rebuild dropped). The next run
of A deletes them; B is then indexed again. Run again, the A pipeline id
restored its delta and deleted B's documents once more.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest

from tests.fixtures.doc_status_records import all_records
from tests.integration import test_embedded_e2e as e2e
from tests.integration.test_name_variant_convergence import _Died, _dying
from tests.integration.test_pipeline_id_rerun import _setup, _write_corpus
from unified_kg_rag.adapters.storage.sqlite_graph_indexer import SQLiteGraphIndexer
from unified_kg_rag.shared.exceptions import ConfirmationDeclinedError

pytestmark = pytest.mark.integration


def test_a_rerun_does_not_delete_documents_another_scope_indexed_again(
    tmp_path: Path,
) -> None:
    config, providers, _ = _setup(tmp_path, lambda unit: False)
    sources = {"A": tmp_path / "a", "B": tmp_path / "b"}
    _write_corpus(sources["A"], {"a1.txt": "Acme Inc and Buyer trade goods 1."})
    _write_corpus(sources["B"], {"b1.txt": "Depot and Globex trade cash 2."})

    def run(scope: str, pipeline_id: str, *, reset: bool = False) -> None:
        config.processing.document_parsing.source_scope = scope
        config.indexing.reset = reset
        # The reset drops B's documents: asked, and confirmed.
        e2e._ingest(
            config,
            providers,
            sources[scope],
            tmp_path / pipeline_id,
            confirm=lambda question: True,
        )
        config.indexing.reset = False

    run("A", "P0")
    run("B", "P1")
    dying = _dying("upsert_relationships", 1, True, SQLiteGraphIndexer)
    with (
        patch.object(SQLiteGraphIndexer, "upsert_relationships", dying),
        pytest.raises(_Died),
    ):
        run("A", "P1", reset=True)
    run("A", "P0")  # removes what the killed rebuild dropped (B)
    run("B", "P1")  # B indexed again
    run("A", "P0")  # rerun: restores its delta
    scopes = sorted(
        (r.scope or "").rsplit("|", 1)[-1]
        for r in all_records(providers.build_doc_status())
    )
    assert scopes == ["A", "B"]


def test_a_reset_counts_and_names_the_other_scopes_documents_it_drops(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    # A reset rebuilds the namespace from its run's corpus alone: the other
    # scope's documents go, and the run says so (delta.deleted, a WARNING).
    config, providers, _ = _setup(tmp_path, lambda unit: False)
    sources = {"A": tmp_path / "a", "B": tmp_path / "b"}
    _write_corpus(
        sources["A"],
        {
            "a1.txt": "Acme Inc and Buyer trade goods 1.",
            "a2.txt": "Acme Inc and Depot trade goods 3.",
        },
    )
    _write_corpus(
        sources["B"],
        {
            "b1.txt": "Depot and Globex trade cash 2.",
            "b2.txt": "Globex and Initech trade cash 4.",
        },
    )

    def run(
        scope: str,
        pipeline_id: str,
        *,
        reset: bool = False,
        confirm: Callable[[str], bool] | None = None,
    ) -> Any:
        config.processing.document_parsing.source_scope = scope
        config.indexing.reset = reset
        try:
            return e2e._ingest(
                config, providers, sources[scope], tmp_path / pipeline_id, confirm
            )
        finally:
            config.indexing.reset = False

    def scopes() -> list[str]:
        return sorted(
            (r.scope or "").rsplit("|", 1)[-1]
            for r in all_records(providers.build_doc_status())
        )

    run("A", "PA")
    run("B", "PB")
    # B's own file b2.txt is gone too: dropped and counted with A's two.
    (sources["B"] / "b2.txt").unlink()
    # Nobody to ask (no terminal, no --confirm-reset) or a no: the run stops
    # before it writes, naming A's documents (and the flag).
    for confirm in (None, lambda question: False):
        with pytest.raises(ConfirmationDeclinedError) as declined:
            run("B", "PB2", reset=True, confirm=confirm)
        assert "dropping the documents of source scope(s) A (2)" in str(declined.value)
        assert ("--confirm-reset" in str(declined.value)) is (confirm is None)
    assert scopes() == ["A", "A", "B", "B"]
    asked: list[str] = []
    with caplog.at_level(logging.WARNING):
        context = run("B", "PB3", reset=True, confirm=lambda q: asked.append(q) or True)
    assert len(asked) == 1
    assert context.incremental_delta is not None
    assert len(context.incremental_delta.new) == 1
    assert len(context.incremental_delta.deleted) == 3
    # The run's metrics count them too (they stayed 0 on a reset).
    assert context.global_metrics is not None
    assert context.global_metrics.total_documents_deleted == 3
    dropped = [
        r.getMessage()
        for r in caplog.records
        if r.levelno == logging.WARNING and "other source scopes" in r.getMessage()
    ]
    assert len(dropped) == 1
    assert "drops 2 documents of other source scopes (A: 2)" in dropped[0]
    assert scopes() == ["B"]
