# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""What an interrupted run wrote of a document decides nothing about the
claims of the others (embedded stores, AWS-free).

A run that dies in its commit can leave a document's claims stored without
its entities, and the record PENDING. Until a run finishes the document, or
removes it, the claims of the other documents are derived without it: its
spelling of a name moved them to another entity, and removing it later did
not move them back, since nothing of theirs cites it.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest

from tests.fixtures.doc_status_records import all_records
from tests.fixtures.fakes.model_servers import FakeOllama
from tests.integration import test_embedded_e2e as e2e
from tests.integration import test_name_variant_convergence as nv
from unified_kg_rag.application.ingestion import pipeline_stages as ps
from unified_kg_rag.application.ingestion.pipeline import DataIngestionPipeline
from unified_kg_rag.application.storage.indexing_manager import (
    IndexingManager,
    IndexingTask,
)
from unified_kg_rag.domain.models import (
    DocStatus,
    PipelineConfig,
    PipelineStageStatus,
)

pytestmark = [pytest.mark.integration, pytest.mark.usefixtures("no_aws")]

no_aws = e2e.no_aws

# Two spellings of one company, the second with its legal form: the one more
# text units state names it, on a tie the longer. The documents without "half"
# make it "한빛물류"; counting the claims of "half" too, it is a tie.
TEXTS = {
    "first": "Buyer and 주식회사 한빛물류 trade cash 9.",
    "second": "한빛물류 and Initech trade cash 2.",
    "later": "한빛물류 and Acme trade goods 7.",
    "half": "주식회사 한빛물류 and 山田商事株式会社 trade goods 1.",
    "gone": "Initech and Depot trade parts 2.",
}


class _Namespace:
    def __init__(self, tmp: Path) -> None:
        self.tmp = tmp
        self.config = e2e._config(tmp / "stores", tmp / "viz")
        self.config.processing.claim_extraction.enabled = True
        self.providers = e2e._providers(
            self.config,
            FakeOllama(nv._respond, "x", e2e.DIM),
            e2e.FakeCrossEncoder("r"),
        )

    def change(self, method: str, names: list[str], scope: str | None = None) -> None:
        documents: list[Any] = [
            {"id": name, "text": TEXTS[name]} if method == "insert_documents" else name
            for name in names
        ]
        pipeline = DataIngestionPipeline(
            self.config,
            PipelineConfig(local_directory=self.tmp / "cache"),
            providers=self.providers,
        )
        for stage in pipeline.stages:
            if isinstance(stage, ps.GraphResolutionStage):
                stage.resolver.entity_resolver.use_process_pool = False
                stage.resolver.relationship_resolver.use_process_pool = False
        given = {} if scope is None else {"source_scope": scope}
        try:
            context = getattr(pipeline, method)(documents, **given)
        finally:
            pipeline.close()
        assert context.status is PipelineStageStatus.COMPLETED, e2e._errors(context)

    def insert(self, *names: str, scope: str | None = None) -> None:
        self.change("insert_documents", list(names), scope)

    def delete(self, *names: str, scope: str | None = None) -> None:
        self.change("delete_documents", list(names), scope)

    def die_inserting(self, name: str, scope: str | None = None) -> None:
        # The commit's first writes run side by side, and a process that ends
        # may have sent any of them: here all but the graph's entities.
        run_phase = IndexingManager._run_indexing_phase

        def dying(manager: IndexingManager, tasks: list[IndexingTask]) -> None:
            sent = [task for task in tasks if task.key != "graph_entities"]
            assert len(sent) == len(tasks) - 1
            run_phase(manager, sent)
            raise nv._Died

        with (
            patch.object(IndexingManager, "_run_indexing_phase", dying),
            pytest.raises(nv._Died),
        ):
            self.insert(name, scope=scope)
        statuses = {
            record.file_path: record.status
            for record in all_records(self.providers.build_doc_status())
        }
        assert statuses[name] is DocStatus.PENDING

    def state(self) -> dict[str, list[tuple]]:
        return nv._read_state(self.config, self.providers)


@pytest.mark.parametrize("scope", [None, "another-source"])
@pytest.mark.parametrize("ends", ["removed", "inserted again"])
def test_an_unfinished_document_does_not_move_the_claims_of_others(
    tmp_path: Path, ends: str, scope: str | None
) -> None:
    clean = _Namespace(tmp_path / "clean")
    clean.insert("first", "second")
    clean.insert("later")
    if ends == "inserted again":
        clean.insert("half", scope=scope)

    namespace = _Namespace(tmp_path / "interrupted")
    namespace.insert("first", "second")
    namespace.die_inserting("half", scope)
    namespace.insert("later")
    if ends == "removed":
        namespace.delete("half", scope=scope)
    else:
        namespace.insert("half", scope=scope)

    assert namespace.state() == clean.state()


def test_nor_when_the_run_between_only_removes(tmp_path: Path) -> None:
    clean = _Namespace(tmp_path / "clean")
    clean.insert("first", "second", "later")

    namespace = _Namespace(tmp_path / "interrupted")
    namespace.insert("first", "second", "later", "gone")
    namespace.die_inserting("half")
    namespace.delete("gone")
    namespace.delete("half")

    assert namespace.state() == clean.state()
