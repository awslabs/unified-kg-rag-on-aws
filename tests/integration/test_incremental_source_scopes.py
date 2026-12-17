# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Two source scopes on one index suffix keep their own documents (AWS-free).

Two corpora written to the same index namespace (different source
directories, or different ``document_parsing.source_scope`` values) may both
contain a file at the same relative path. The registry key used to be the
namespace and relative path only, so each corpus's run read the other's
record as its own changed document, pruned its artifacts and re-registered it
under its own scope: the corpora deleted each other's content on every run.

A corpus that moves to another directory changes its default scope; its old
records are only removed when a run retires the old scope explicitly, never
because a directory is missing on the host that runs.

The whole pipeline runs here with a scripted chat model, the in-memory graph
and vector stores, and the in-memory or moto-backed DynamoDB registry.
"""

from __future__ import annotations

import json
import re
import uuid
from collections.abc import Iterator
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import boto3
import pytest
from moto import mock_aws

from tests.fixtures.doc_status_records import all_records
from tests.fixtures.fakes.chat_models import ScriptedLLMFactory
from tests.fixtures.fakes.doc_status import FakeDocStatusStore
from tests.fixtures.fakes.embeddings import HashingEmbeddingFactory
from tests.fixtures.fakes.stores import FakeGraphStore, FakeVectorStore
from tests.fixtures.tally import Tally
from unified_kg_rag.adapters.doc_status.dynamodb import DynamoDBDocStatusStore
from unified_kg_rag.adapters.providers import Providers
from unified_kg_rag.application.ingestion import pipeline_stages as ps
from unified_kg_rag.application.ingestion.pipeline import DataIngestionPipeline
from unified_kg_rag.domain.models import (
    Config,
    DocStatus,
    PipelineConfig,
    PipelineContext,
    PipelineStageStatus,
    PipelineStageType,
)
from unified_kg_rag.domain.models.config import ChunkingStrategy, ChunkLengthUnit
from unified_kg_rag.ports import DocStatusPort
from unified_kg_rag.shared import ConfigurationError

pytestmark = pytest.mark.integration

_NAMES = ("Vendor", "Buyer", "Bank", "Depot")


class _Model:
    """Scripted chat model that counts graph-extraction calls per text."""

    def __init__(self) -> None:
        self.extractions: Tally[str] = Tally()

    def respond(self, system: str, human: str) -> str:
        if "knowledge graph extraction expert" in system:
            match = re.search(r"<input_text>\n(.*?)\n</input_text>", human, re.DOTALL)
            assert match, "prompt has no SOURCE TEXT section"
            return self._extraction(match.group(1))
        if "graph refinement specialist" in system:
            return (
                "<refinement_plan><identified_issues></identified_issues>"
                "</refinement_plan>"
            )
        if "community analysis" in system:
            return (
                "<community_name>Trading partners</community_name>"
                "<summary>Partners trade widgets.</summary>"
                "<rating>5.0</rating><rating_explanation>Small.</rating_explanation>"
                "<findings><finding><summary>Central</summary>"
                "<explanation>They trade.</explanation></finding></findings>"
            )
        if "The answer the program could not read" in human:
            # The output fixer (always on): it cannot repair what it is shown.
            return "still not the requested structure"
        raise AssertionError(f"unexpected prompt: {system[:80]!r}")

    def _extraction(self, text: str) -> str:
        self.extractions.add(text.strip())
        if "UNREADABLE" in text:
            return "Sorry, I cannot help with that."
        names = [name for name in _NAMES if name in text]
        entities = "".join(
            f"<entity><name>{n}</name><type>ORGANIZATION</type>"
            f"<description>{n} trades widgets</description>"
            f"<confidence>9</confidence><source_text>{n}</source_text></entity>"
            for n in names
        )
        relationships = "".join(
            f"<relationship><source>{a}</source><target>{b}</target>"
            f"<type>WORKS_WITH</type><description>{a} works with {b}</description>"
            f"<strength>8</strength><source_text>{text.strip()}</source_text>"
            "</relationship>"
            for a, b in zip(names, names[1:], strict=False)
        )
        return (
            f"<entities>{entities}</entities>"
            f"<relationships>{relationships}</relationships>"
        )


def scope_test_config(base: Config | None = None) -> Config:
    """``base`` (default ``Config()``) set up for the scripted model."""
    config = base.model_copy(deep=True) if base is not None else Config()
    chunking = config.processing.chunking
    chunking.chunker_type = ChunkingStrategy.SIMPLE
    # The sizes below count characters.
    chunking.length_unit = ChunkLengthUnit.CHARS
    chunking.fallback_chunk_size = 400
    chunking.chunk_overlap = 0
    chunking.min_chunk_size = 1
    config.processing.translation.enabled = False
    config.processing.gleaning.enabled = False
    config.processing.claim_extraction.enabled = False
    config.retry.ingestion_item.max_attempts = 1
    return config


class ScopeStack:
    """One shared index suffix: stores, registry and a counting model.

    Defaults to the in-memory stores; ``graph``/``vectors`` inject real
    indexers (the local-stores test), which stay open across runs.
    """

    def __init__(
        self,
        registry: DocStatusPort,
        tmp_path: Path,
        config: Config | None = None,
        graph: Any = None,
        vectors: Any = None,
    ) -> None:
        self.config = config or scope_test_config()
        self.registry = registry
        self.model = _Model()
        self.graph = graph or FakeGraphStore()
        self.vectors = vectors or FakeVectorStore(self.config.indexing.opensearch)
        self.keep_open = graph is not None or vectors is not None
        self.tmp_path = tmp_path
        self.providers = Providers(
            self.config,
            boto_session=MagicMock(),
            llm_factory=ScriptedLLMFactory(self.model.respond),
            embedding_factory=HashingEmbeddingFactory(),
            doc_status=self.registry,
            vector_indexer_factory=lambda: self.vectors,
            graph_indexer_factory=lambda: self.graph,
        )

    def run(
        self,
        source: Path,
        built_for: Path | None = None,
        expect: PipelineStageStatus = PipelineStageStatus.COMPLETED,
    ) -> PipelineContext:
        """Run over ``source``; ``built_for`` is the constructor's directory."""
        self.model.extractions.clear()
        pipeline = DataIngestionPipeline(
            self.config,
            PipelineConfig(
                stages_enabled=dict.fromkeys(PipelineStageType, True),
                # A fresh stage cache per run: every run reads its corpus.
                local_directory=self.tmp_path / f"cache-{uuid.uuid4().hex[:8]}",
            ),
            source_directory=built_for or source,
            providers=self.providers,
        )
        for stage in pipeline.stages:
            if isinstance(stage, ps.GraphResolutionStage):
                stage.resolver.entity_resolver.use_process_pool = False
                stage.resolver.relationship_resolver.use_process_pool = False
            if self.keep_open and isinstance(stage, ps.IndexingStage):
                stage.close = lambda: None  # type: ignore[method-assign]
        context = pipeline.run(source, pipeline_id=f"p{uuid.uuid4().hex[:8]}")
        assert context.status is expect
        return context

    def entity_names(self) -> set[str]:
        names = {e.name for e in self.vectors.data.get("entities", {}).values()}
        # The graph holds the same entities as the vector store.
        assert len(self.graph.ids("entities")) == len(names)
        return names

    def texts(self) -> set[str]:
        return {
            u.text.strip() for u in self.vectors.data.get("text_units", {}).values()
        }


@pytest.fixture(params=["fake", "dynamodb"])
def registry(request) -> Iterator[DocStatusPort]:
    if request.param == "fake":
        yield FakeDocStatusStore()
        return
    with mock_aws():
        config = Config()
        config.aws.dynamodb.table_name = "test-doc-status"
        store = DynamoDBDocStatusStore(
            config, boto_session=boto3.Session(region_name="us-east-1")
        )
        _ = store.client
        yield store


def write_corpus(root: Path, files: dict[str, str]) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    for path in root.iterdir():
        path.unlink()
    for name, text in files.items():
        (root / name).write_text(text, encoding="utf-8")
    return root


A_TEXT = "Vendor supplies Buyer."
B_TEXT = "Buyer banks with Bank."


def _scope_of(context: PipelineContext) -> str:
    assert context.incremental_scope is not None
    return context.incremental_scope


def test_two_scopes_with_the_same_relative_path_coexist(registry, tmp_path) -> None:
    stack = ScopeStack(registry, tmp_path)
    source_a = write_corpus(tmp_path / "src-a", {"contract.txt": A_TEXT})
    source_b = write_corpus(tmp_path / "src-b", {"contract.txt": B_TEXT})

    first_a = stack.run(source_a)
    first_b = stack.run(source_b)
    assert first_b.incremental_delta.new and not first_b.incremental_delta.changed
    assert first_b.incremental_delta.deleted == []
    assert stack.texts() == {A_TEXT, B_TEXT}

    for _ in range(2):
        for source, first in ((source_a, first_a), (source_b, first_b)):
            context = stack.run(source)
            delta = context.incremental_delta
            # Unchanged and nothing extracted or deleted: the other scope's
            # contract.txt is a different document.
            assert delta.unchanged == first.incremental_delta.new
            assert delta.new == delta.changed == delta.deleted == []
            assert not stack.model.extractions
            assert stack.texts() == {A_TEXT, B_TEXT}

    records = all_records(registry)
    assert sorted(r.scope for r in records) == sorted(
        [_scope_of(first_a), _scope_of(first_b)]
    )
    assert {r.file_path for r in records} == {"contract.txt"}


def test_deleting_a_file_in_one_scope_removes_only_its_exclusive_artifacts(
    registry, tmp_path
) -> None:
    stack = ScopeStack(registry, tmp_path)
    source_a = write_corpus(
        tmp_path / "src-a",
        {"contract.txt": A_TEXT, "depot.txt": "Depot stores widgets."},
    )
    source_b = write_corpus(tmp_path / "src-b", {"contract.txt": B_TEXT})
    stack.run(source_a)
    stack.run(source_b)
    assert stack.entity_names() == {"Vendor", "Buyer", "Bank", "Depot"}

    (source_a / "contract.txt").unlink()
    context = stack.run(source_a)

    assert len(context.incremental_delta.deleted) == 1
    assert not stack.model.extractions
    # Vendor only came from A's contract.txt; Buyer is shared with B's.
    assert stack.entity_names() == {"Buyer", "Bank", "Depot"}
    assert stack.texts() == {B_TEXT, "Depot stores widgets."}
    assert {(r.file_path, r.scope) for r in all_records(registry)} == {
        ("depot.txt", _scope_of(context)),
        ("contract.txt", _scope_of(stack.run(source_b))),
    }


DEPOT_TEXT = "Depot stores widgets."


def test_a_delta_of_one_entity_without_relationships_completes(
    registry, tmp_path
) -> None:
    # The delta graph holds one entity and no edge, so community detection
    # runs on an edgeless graph (modularity divided by zero).
    stack = ScopeStack(registry, tmp_path)
    source = write_corpus(tmp_path / "src-a", {"contract.txt": A_TEXT})
    stack.run(source)
    (source / "depot.txt").write_text(DEPOT_TEXT, encoding="utf-8")

    context = stack.run(source)

    assert len(context.incremental_delta.new) == 1
    assert stack.entity_names() == {"Vendor", "Buyer", "Depot"}
    assert stack.texts() == {A_TEXT, DEPOT_TEXT}


# --- moving a corpus: explicit retire, never a filesystem guess --------------

C_TEXT = "Buyer banks with Bank."


def _store_snapshot(stack: ScopeStack) -> dict[str, Any]:
    """What a fresh build and an incremental history must agree on."""
    vectors = stack.vectors.data
    return {
        "text_units": stack.texts(),
        "entities": {
            e.name: sorted(e.text_unit_ids or [])
            for e in vectors.get("entities", {}).values()
        },
        "relationships": {
            r.id: sorted(r.text_unit_ids or [])
            for r in vectors.get("relationships", {}).values()
        },
        "graph": {
            collection: stack.graph.ids(collection)
            for collection in ("entities", "relationships")
        },
        "registry": {
            (r.file_path, r.scope): (r.content_hash, sorted(r.text_unit_ids))
            for r in all_records(stack.registry)
        },
    }


def test_a_moved_corpus_is_reported_after_a_refused_first_run(
    registry, tmp_path, caplog
) -> None:
    # The refused first run at the new location left PENDING records there,
    # so the next run found no new document and did not name the old
    # directory.
    from unified_kg_rag.shared.exceptions import StoreRequestRejectedError

    stack = ScopeStack(registry, tmp_path)
    old = write_corpus(tmp_path / "old", {"contract.txt": A_TEXT})
    stack.run(old)
    new = old.rename(tmp_path / "new")

    def refuse(suffix=None, *, rebuild=True):
        raise StoreRequestRejectedError("unknown setting [index.refresh_intervl]")

    stack.vectors.check_index_creation = refuse  # type: ignore[method-assign]
    with pytest.raises(StoreRequestRejectedError):
        stack.run(new)
    del stack.vectors.check_index_creation

    caplog.clear()  # the refused run warned
    with caplog.at_level("WARNING"):
        stack.run(new)
    warnings = [r.getMessage() for r in caplog.records if r.levelname == "WARNING"]
    assert any(
        old.as_posix() in m and "--retire-source-scope" in m for m in warnings
    ), warnings
    # Other corpora (the console's folders) need nothing (rv24 ux 8): the
    # advice to set a per-corpus source_scope could not be followed there.
    (warning,) = [m for m in warnings if "other local source directories" in m]
    assert "need nothing" in warning and "source_scope to a stable" not in warning
    # And the remedy reads from the console too, which has no flags (rv25).
    assert "indexing.retire_source_scopes (the console's Settings" in warning


def test_an_edited_document_of_a_moved_corpus_does_not_warn_again(
    registry, tmp_path, caplog
) -> None:
    # Only new documents (or a record no run committed) look like a moved
    # corpus: an ordinary edit after the move is no reason to warn again.
    stack = ScopeStack(registry, tmp_path)
    old = write_corpus(tmp_path / "old", {"contract.txt": A_TEXT})
    stack.run(old)
    new = old.rename(tmp_path / "new")
    with caplog.at_level("WARNING"):
        stack.run(new)
    assert any(old.as_posix() in r.getMessage() for r in caplog.records)
    # Committed by a release that recorded no extraction fingerprint.
    for record in all_records(stack.registry):
        stack.registry.put(record.model_copy(update={"extraction_fingerprint": None}))
    (new / "contract.txt").write_text(A_TEXT + "\nAmended.", encoding="utf-8")
    caplog.clear()
    with caplog.at_level("WARNING"):
        stack.run(new)
    assert not [r for r in caplog.records if old.as_posix() in r.getMessage()]
    # Nor is a changed PENDING record a run committed before (it has a
    # fingerprint): an interrupted reset left it so.
    (record,) = [r for r in all_records(stack.registry) if r.scope.endswith(new.name)]
    assert record.extraction_fingerprint is not None
    stack.registry.put(
        record.model_copy(
            update={"status": DocStatus.PENDING, "content_hash": "earlier"}
        )
    )
    caplog.clear()
    with caplog.at_level("WARNING"):
        stack.run(new)
    assert not [r for r in caplog.records if old.as_posix() in r.getMessage()]


def test_retiring_the_old_scope_of_a_moved_corpus_removes_its_content(
    registry, tmp_path, caplog
) -> None:
    stack = ScopeStack(registry, tmp_path)
    other = write_corpus(tmp_path / "other", {"bank.txt": C_TEXT})
    old = write_corpus(
        tmp_path / "old", {"contract.txt": A_TEXT, "depot.txt": DEPOT_TEXT}
    )
    stack.run(other)
    stack.run(old)
    assert stack.entity_names() == {"Vendor", "Buyer", "Bank", "Depot"}

    # Moved, and depot.txt was removed during the move.
    new = old.rename(tmp_path / "new")
    (new / "depot.txt").unlink()
    with caplog.at_level("WARNING"):
        unretired = stack.run(new)
    # Without the flag nothing is deleted: the old records keep Depot, and
    # the run names the old directory.
    assert unretired.incremental_delta.deleted == []
    assert "Depot" in stack.entity_names()
    warnings = [r.getMessage() for r in caplog.records if r.levelname == "WARNING"]
    assert any(
        old.as_posix() in m and "--retire-source-scope" in m for m in warnings
    ), warnings

    stack.config.indexing.retire_source_scopes = [f"{old.as_posix()}/"]
    retired = stack.run(new)

    delta = retired.incremental_delta
    # Recorded with the delta, so a run resumed after loading can tell.
    assert retired.incremental_retired_scopes == [f"{old.as_posix()}/"]
    assert len(delta.deleted) == 2  # both records of the old directory
    assert delta.new == delta.changed == []
    # Depot only came from the old depot.txt; Buyer and Bank are shared with
    # the other corpus and kept.
    assert stack.entity_names() == {"Vendor", "Buyer", "Bank"}
    assert stack.texts() == {A_TEXT, C_TEXT}
    assert {r.scope for r in all_records(registry)} == {
        _scope_of(retired),
        _scope_of(stack.run(other)),
    }

    fresh = ScopeStack(FakeDocStatusStore(), tmp_path / "fresh")
    fresh.run(other)
    fresh.run(new)
    assert _store_snapshot(stack) == _store_snapshot(fresh)


def test_retiring_the_runs_own_scope_fails_without_touching_anything(
    registry, tmp_path
) -> None:
    stack = ScopeStack(registry, tmp_path)
    source = write_corpus(tmp_path / "src-a", {"contract.txt": A_TEXT})
    stack.run(source)
    before = (_store_snapshot(stack), all_records(registry))

    stack.config.indexing.retire_source_scopes = [f"{source.as_posix()}/"]
    # A usage error (exit 2), not wrapped in a PipelineExecutionError.
    with pytest.raises(ConfigurationError, match="own source scope"):
        stack.run(source)

    assert (_store_snapshot(stack), all_records(registry)) == before


def test_two_hosts_sharing_a_registry_never_delete_each_others_content(
    registry, tmp_path, caplog
) -> None:
    # Two hosts index their own directory into one registry and namespace.
    # Each host sees only its own directory: the other's is hidden while it
    # runs, which is what a missing directory looked like to #191.
    stack = ScopeStack(registry, tmp_path)
    host_a = write_corpus(tmp_path / "host-a" / "corpus", {"contract.txt": A_TEXT})
    host_b = write_corpus(tmp_path / "host-b" / "corpus", {"contract.txt": B_TEXT})

    def run_alone(source: Path, hidden: Path) -> PipelineContext:
        parked = hidden.rename(hidden.with_name("parked"))
        try:
            return stack.run(source)
        finally:
            parked.rename(hidden)

    run_alone(host_a, host_b)
    with caplog.at_level("WARNING"):
        first_b = run_alone(host_b, host_a)
    assert any(
        host_a.as_posix() in r.getMessage() for r in caplog.records
    ), "the other local scope is reported"
    records = {r.doc_id: r for r in all_records(registry)}

    for _ in range(2):
        for source, hidden in ((host_a, host_b), (host_b, host_a)):
            context = run_alone(source, hidden)
            delta = context.incremental_delta
            assert delta.new == delta.changed == delta.deleted == []
            assert not stack.model.extractions
            assert stack.texts() == {A_TEXT, B_TEXT}
    assert {r.doc_id: r for r in all_records(registry)} == records
    assert len(records) == 2 and _scope_of(first_b) in {
        r.scope for r in records.values()
    }


@pytest.mark.parametrize("retire_value", ["/mnt/corpus/", "/mnt/corpus"])
def test_a_configured_scope_with_a_trailing_slash_can_be_retired(
    registry, tmp_path, retire_value
) -> None:
    # A configured source_scope is stored as given; a retire value is
    # normalized. Both spellings must reach the stored records.
    stack = ScopeStack(registry, tmp_path)
    parsing = stack.config.processing.document_parsing
    source = write_corpus(tmp_path / "src", {"contract.txt": A_TEXT})
    parsing.source_scope = "/mnt/corpus/"
    first = stack.run(source)
    assert _scope_of(first).endswith("|/mnt/corpus/")

    parsing.source_scope = "corpus-renamed"
    stack.config.indexing.retire_source_scopes = [retire_value]
    write_corpus(source, {"depot.txt": DEPOT_TEXT})
    context = stack.run(source)

    assert len(context.incremental_delta.deleted) == 1
    assert {r.scope for r in all_records(registry)} == {_scope_of(context)}
    assert stack.texts() == {DEPOT_TEXT}
    assert stack.entity_names() == {"Depot"}


@pytest.mark.parametrize(
    ("first_spelling", "second_spelling"),
    [
        ("s3://bucket/corpus/", "s3://bucket/corpus"),
        ("s3://bucket/corpus", "s3://bucket/corpus/"),
    ],
    ids=["slash-then-none", "none-then-slash"],
)
def test_both_spellings_of_an_s3_scope_are_one_corpus(
    registry, tmp_path, first_spelling, second_spelling
) -> None:
    # aws s3 sync reads both spellings as one folder: a run with the other
    # spelling must neither re-extract the corpus beside its stored copy nor
    # lose track of the stored records (deletion included).
    stack = ScopeStack(registry, tmp_path)
    parsing = stack.config.processing.document_parsing
    source = write_corpus(
        tmp_path / "src", {"contract.txt": A_TEXT, "depot.txt": DEPOT_TEXT}
    )
    parsing.source_scope = first_spelling
    first = stack.run(source)

    parsing.source_scope = second_spelling
    write_corpus(source, {"contract.txt": A_TEXT})
    context = stack.run(source)

    delta = context.incremental_delta
    assert delta.new == delta.changed == []
    assert len(delta.unchanged) == 1 and len(delta.deleted) == 1
    assert not stack.model.extractions
    assert _scope_of(context) == _scope_of(first)
    assert {r.scope for r in all_records(registry)} == {_scope_of(first)}
    assert stack.texts() == {A_TEXT}


def test_retiring_an_s3_scope_reaches_either_spelling(registry, tmp_path) -> None:
    stack = ScopeStack(registry, tmp_path)
    parsing = stack.config.processing.document_parsing
    source = write_corpus(tmp_path / "src", {"contract.txt": A_TEXT})
    parsing.source_scope = "s3://bucket/old/"
    stack.run(source)

    parsing.source_scope = "s3://bucket/new"
    stack.config.indexing.retire_source_scopes = ["s3://bucket/old"]
    write_corpus(source, {"depot.txt": DEPOT_TEXT})
    context = stack.run(source)

    assert len(context.incremental_delta.deleted) == 1
    assert stack.texts() == {DEPOT_TEXT}


def test_run_reads_and_scopes_the_directory_it_is_given(registry, tmp_path) -> None:
    # A pipeline built for one directory and run over another must ingest the
    # run's corpus under the run's scope: the stages used to keep reading the
    # constructor's directory, so the registry diffed (and could delete
    # against) the wrong corpus.
    stack = ScopeStack(registry, tmp_path)
    source_a = write_corpus(tmp_path / "src-a", {"contract.txt": A_TEXT})
    source_b = write_corpus(tmp_path / "src-b", {"contract.txt": B_TEXT})
    reference = ScopeStack(FakeDocStatusStore(), tmp_path / "ref")

    context = stack.run(source_b, built_for=source_a)

    assert stack.texts() == {B_TEXT}
    assert _scope_of(context) == _scope_of(reference.run(source_b))
    assert {r.scope for r in all_records(registry)} == {_scope_of(context)}


@pytest.mark.parametrize("own_error", [False, True])
def test_runs_a_stage_stops_before_indexing_keep_retrying_the_delta(
    registry, tmp_path, own_error: bool
) -> None:
    # A stage that stops the run before indexing on a model outage (the
    # model unreachable, throttling, 5xx) records nothing but the attempts it
    # opened and closed (a run that ends is no death): however many such
    # runs, under whichever pipeline ids, the new and changed documents are
    # diffed and processed again, and a changed document keeps its indexed
    # content and its old content hash. An error of the document's own (here
    # a response that never parses, of one document: across documents such
    # output counts for none, as under an output cap) is counted instead:
    # after indexing.max_document_failures runs it is skipped and the run
    # goes on.
    stack = ScopeStack(registry, tmp_path)
    if not own_error:
        extraction = stack.model._extraction

        def unreachable(text: str) -> str:
            if "UNREADABLE" in text:
                stack.model.extractions.add(text.strip())
                raise ConnectionError("model down")
            return extraction(text)

        stack.model._extraction = unreachable  # type: ignore[method-assign]
    source = write_corpus(tmp_path / "src", {"good.txt": A_TEXT})
    stack.run(source)
    (indexed,) = all_records(registry)

    (source / "good.txt").write_text("UNREADABLE Vendor.", encoding="utf-8")
    if not own_error:
        (source / "new.txt").write_text("UNREADABLE Buyer.", encoding="utf-8")
    limit = stack.config.indexing.max_document_failures
    for run in range(limit + 1):
        if own_error and run == limit:
            # Skipped: nothing to extract, the run completes.
            context = stack.run(source)
            assert context.incremental_delta.to_process == []
            assert not stack.model.extractions
            break
        context = stack.run(source, expect=PipelineStageStatus.FAILED)
        failed = {r.stage_name for r in context.stage_results if r.status == "failed"}
        assert "graph_extraction" in failed
        delta = context.incremental_delta
        assert indexed.doc_id in delta.changed
        assert len(delta.to_process) == (1 if own_error else 2)
        assert stack.model.extractions
        records = {r.doc_id: r for r in all_records(registry)}
        kept = records.pop(indexed.doc_id)
        if own_error:
            # FAILED at the new content, the indexed text units kept.
            assert records == {}
            assert (kept.attempt_count, kept.attempt_batch) == (0, None)
            assert (kept.status, kept.failure_count) == (DocStatus.FAILED, run + 1)
            assert kept.text_unit_ids == indexed.text_unit_ids
            continue
        (new,) = records.values()
        assert {r.attempt_count for r in (kept, new)} == {0}
        assert {r.attempt_batch for r in (kept, new)} == {None}
        # Only the attempt fields change (and the pipeline id and time
        # writing them), and the consecutive runs failed for an error not
        # their own.
        attempt = {
            "attempted_hash",
            "attempt_count",
            "attempt_batch",
            "crash_batch",
            "written_by",
            "updated_at",
            "retry_count",
        }
        assert kept.model_dump(exclude=attempt) == indexed.model_dump(exclude=attempt)
        assert (kept.retry_count, new.retry_count) == (run + 1, run + 1)
        # The new document's attempt record: no text units, nothing counted.
        assert (new.status, new.text_unit_ids) == (DocStatus.PENDING, [])
    assert stack.texts() == {A_TEXT}


def test_a_new_scope_beside_another_is_recorded_as_an_incremental_build(
    registry, tmp_path
) -> None:
    # A new scope's first run (all its documents new) was recorded as a
    # full build of the suffix: one document, a fresh full-build lineage
    # and community counters, and only the artifacts the run built, as if
    # the other scope's documents were not there.
    stack = ScopeStack(registry, tmp_path)
    first = stack.run(
        write_corpus(tmp_path / "src-a", {"a.txt": A_TEXT, "c.txt": A_TEXT + " Depot."})
    )
    full = stack.vectors.read_build_record(None)
    assert full is not None and full["mode"] == "full" and full["documents"] == 2

    second = stack.run(write_corpus(tmp_path / "src-b", {"b.txt": B_TEXT}))
    assert second.incremental_delta.new and not second.incremental_delta.unchanged
    record = stack.vectors.read_build_record(None)
    assert record is not None
    assert record["mode"] == "incremental"
    assert record["documents"] == 1  # the run's own, on top of the full build
    assert record["full_build"]["pipeline_id"] == first.pipeline_id
    assert record["full_build"]["documents"] == 2
    assert record["artifacts"] == full["artifacts"]
    assert record["communities"]["runs_since"] == 1


def test_a_new_scope_beside_another_exports_the_whole_namespace(
    registry, tmp_path, caplog: pytest.LogCaptureFixture
) -> None:
    # The second scope's run once exported its own graph, replacing the
    # namespace's visualization data with one corpus's part; it reads the
    # namespace's stores.
    config = scope_test_config()
    config.graph.visualization.export_data = True
    config.graph.visualization.outputs_directory = str(tmp_path / "viz")
    stack = ScopeStack(registry, tmp_path, config)
    stack.run(
        write_corpus(
            tmp_path / "src-a",
            {"a.txt": "Vendor supplies Buyer, Buyer banks with Bank at the Depot."},
        )
    )
    data = tmp_path / "viz" / "visualization_data.json"
    written = data.read_text(encoding="utf-8")
    assert "Vendor" in written

    with caplog.at_level("INFO"):
        stack.run(write_corpus(tmp_path / "src-b", {"b.txt": B_TEXT}))
    after = json.loads(data.read_text(encoding="utf-8"))
    # Scope a's entities are still there (scope b states no Vendor).
    names = {node["attributes"]["name"] for node in after["nodes"]}
    assert "Vendor" in names and {"Buyer", "Bank"} <= names
    assert "Visualization data export failed" not in caplog.text
