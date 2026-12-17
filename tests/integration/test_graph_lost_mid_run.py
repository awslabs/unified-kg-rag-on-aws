# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""A graph store that loses its contents while an incremental run writes
(an in-memory Gremlin Server restarted mid-run) fails the run before its
registry commit, and the next run stops before it writes (embedded stores,
AWS-free).

The run's check that the stores hold the registry's documents passes; the
graph is then emptied, as a restart would, and the run writes its delta into
the empty graph. Committing would record every document indexed over a graph
holding only the delta, and every later run would call them unchanged.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from tests.integration import test_embedded_e2e as e2e
from tests.integration import test_kill_at_write_points as kill
from unified_kg_rag.application.ingestion.incremental import IncrementalIndexer
from unified_kg_rag.domain.models import PipelineStageStatus

pytestmark = [pytest.mark.integration, pytest.mark.usefixtures("no_aws")]

no_aws = e2e.no_aws

# The kill test's first build and incremental run (an edit, a deletion, an
# addition), with one more unchanged document that shares no entity with
# them: the vector store keeps its entities whatever the run writes.
_KEPT = {"e.txt": "한빛물류 and 山田商事 trade goods 4."}
_FIRST = {**kill._FIRST, **_KEPT}
_SECOND = {**kill._SECOND, **_KEPT}


def _ingest(namespace: kill._Namespace, pipeline_id: str) -> Any:
    source = namespace.tmp / "corpus"
    return e2e._ingest(
        namespace.config, namespace.providers, source, namespace.tmp / pipeline_id
    )


@pytest.mark.timeout(600)
def test_a_graph_emptied_during_the_run_fails_before_the_commit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    namespace = kill._Namespace(tmp_path)
    namespace.run(_FIRST, "first")
    registry = e2e._registry(namespace.providers)
    entities = e2e._entity_names(namespace.providers)
    assert entities

    checked = IncrementalIndexer.check_graph_holds_registry

    def restarted(self: IncrementalIndexer, delta: Any) -> None:
        checked(self, delta)
        self.indexing_manager.graph_indexer.clear([self.suffix])

    monkeypatch.setattr(IncrementalIndexer, "check_graph_holds_registry", restarted)
    source = tmp_path / "corpus"
    for path in source.iterdir():
        path.unlink()
    for name, text in _SECOND.items():
        (source / name).write_text(text)
    context = _ingest(namespace, "under-test")
    assert context.status is PipelineStageStatus.FAILED
    assert "lost while this run wrote" in e2e._errors(context)
    # Nothing committed: the edited and the added document stay PENDING
    # (the write-ahead), the unchanged ones as they were.
    after = e2e._registry(namespace.providers)
    assert (after["c.txt"], after["e.txt"]) == (registry["c.txt"], registry["e.txt"])
    assert {after["a.txt"].value, after["d.txt"].value} == {"pending"}

    # The graph holds only the delta: the next run stops before it writes.
    monkeypatch.setattr(IncrementalIndexer, "check_graph_holds_registry", checked)
    context = _ingest(namespace, "next")
    assert context.status is PipelineStageStatus.FAILED
    assert "graph store does not hold" in e2e._errors(context)
    assert "indexing.reset" in e2e._errors(context)
