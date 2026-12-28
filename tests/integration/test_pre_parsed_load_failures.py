# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""A pre-parsed document whose file fails to load keeps what it indexed
(embedded stores, AWS-free).

A run without ``document_parsing`` reads pre-parsed ``Document`` JSON files.
Such a document is keyed by the source path its JSON records (``file_path``)
when that lies under the corpus root (JSON files kept next to the files they
were parsed from), else by the JSON file's own path. A file the loader
refuses (a filter key given in two Unicode forms, the reserved
``seed_graph``, a key with a ``.``, a value no store can hold) keeps its
document's record, graph and text units under that key, and so does a file
it cannot read at all (not JSON), whose document's key is unknown: the
incremental run completes,
counts the file failed and deletes nothing, and once the file is fixed its
document reads unchanged (no extraction call).
"""

from __future__ import annotations

import json
import shutil
import unicodedata
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from tests.fixtures.doc_status_records import all_records
from tests.fixtures.fakes.model_servers import FakeOllama
from tests.integration import test_embedded_e2e as e2e
from tests.integration import test_name_variant_convergence as nv
from unified_kg_rag.adapters.storage.opensearch_indexer import OpenSearchIndexer
from unified_kg_rag.application.ingestion import pipeline_stages as ps
from unified_kg_rag.application.ingestion.pipeline import DataIngestionPipeline
from unified_kg_rag.domain.models import (
    Config,
    PipelineConfig,
    PipelineContext,
    PipelineStageStatus,
    PipelineStageType,
)
from unified_kg_rag.shared.exceptions import ConfigurationError

pytestmark = [pytest.mark.integration, pytest.mark.usefixtures("no_aws")]

no_aws = e2e.no_aws

KEY = "분류"
TEXTS = {
    "a": "Acme Inc and Depot trade cash 2.",
    "b": "Carrier and Buyer trade goods 1.",
}
EVERY_ENTITY = {"Acme Inc", "Depot", "Carrier", "Buyer"}


class _PreParsedCorpus:
    """One namespace on the embedded stores (or those ``configure`` sets),
    fed pre-parsed JSON files."""

    def __init__(
        self,
        tmp: Path,
        under_root: bool,
        configure: Callable[[Config], None] = lambda _config: None,
    ) -> None:
        self.tmp = tmp
        self.source = tmp / "corpus"
        self.config = e2e._config(tmp / "stores", tmp / "viz")
        configure(self.config)
        self.server = FakeOllama(nv._respond, "x", e2e.DIM)
        self.providers = e2e._providers(
            self.config, self.server, e2e.FakeCrossEncoder("r")
        )
        # Where each document's JSON says it was parsed from.
        self.origin = self.source if under_root else tmp / "elsewhere"

    def document(self, name: str, filters: dict[str, Any]) -> str:
        return json.dumps(
            {
                "page_content": TEXTS[name],
                "document_id": name,
                "file_name": f"{name}.pdf",
                "file_path": str(self.origin / f"{name}.pdf"),
                "metadata": {"filters": filters},
            },
            ensure_ascii=False,
        )

    def run(
        self,
        files: dict[str, str],
        pipeline_id: str,
        status: PipelineStageStatus = PipelineStageStatus.COMPLETED,
    ) -> PipelineContext:
        if self.source.exists():
            shutil.rmtree(self.source)
        self.source.mkdir(parents=True)
        for name, text in files.items():
            path = self.source / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text, encoding="utf-8")
        stages = dict.fromkeys(PipelineStageType, True)
        stages[PipelineStageType.DOCUMENT_PARSING] = False
        pipeline = DataIngestionPipeline(
            self.config,
            PipelineConfig(
                stages_enabled=stages,
                local_directory=self.tmp / "runs" / pipeline_id,
            ),
            source_directory=self.source,
            providers=self.providers,
        )
        for stage in pipeline.stages:
            if isinstance(stage, ps.GraphResolutionStage):
                stage.resolver.entity_resolver.use_process_pool = False
                stage.resolver.relationship_resolver.use_process_pool = False
        try:
            context = pipeline.run(self.source, pipeline_id=pipeline_id)
        finally:
            pipeline.close()
        assert context.status is status, e2e._errors(context)
        return context

    def recorded_paths(self) -> list[str]:
        return sorted(
            record.file_path or ""
            for record in all_records(self.providers.build_doc_status())
        )


def _good(corpus: _PreParsedCorpus) -> dict[str, str]:
    return {
        "a.json": corpus.document("a", {KEY: "contract"}),
        "b.json": corpus.document("b", {KEY: "logistics"}),
    }


def _failing(corpus: _PreParsedCorpus, failure: str) -> str:
    # Refused by the loader: one value would replace the other, a seed
    # graph's items carry the key, an index would read the key as a path.
    keys = {
        "key in two forms": unicodedata.normalize("NFD", KEY),
        "reserved key": "seed_graph",
        "dotted key": "budget.owner",
    }
    if failure in keys:
        return corpus.document("a", {KEY: "contract", keys[failure]: "other"})
    # And what no store can hold: the whole run failed, naming no file, or
    # (an object) on OpenSearch each later document with a plain value.
    half = "\ud83d"
    values = {
        "object value": {"metadata": {"filters": {KEY: {"name": "contract"}}}},
        "NaN value": {"metadata": {"filters": {KEY: float("nan")}}},
        "half a character in a value": {"metadata": {"filters": {KEY: half}}},
        "half a character in the text": {"page_content": f"{TEXTS['a']} {half}"},
        "half a character in the name": {"file_name": f"a{half}.pdf"},
        "half a character in the path": {"file_path": f"{corpus.origin}/a{half}.pdf"},
        # And what gives no text unit: indexed, it left the document without
        # one, or the run failed when no other document changed.
        "no text": {"page_content": " "},
        "a failed parse": {"page_content": "Acme", "error_info": "it timed out"},
    }
    if failure in values:
        good = json.loads(corpus.document("a", {KEY: "contract"}))
        return json.dumps({**good, **values[failure]})
    return "{ not json"


@pytest.mark.parametrize("under_root", [True, False], ids=["under-root", "outside"])
@pytest.mark.parametrize(
    "failure",
    [
        "key in two forms",
        "reserved key",
        "dotted key",
        "not json",
        "object value",
        "NaN value",
        "half a character in a value",
        "half a character in the text",
        "half a character in the name",
        "half a character in the path",
        "no text",
        "a failed parse",
    ],
)
def test_a_pre_parsed_file_that_fails_to_load_keeps_its_document(
    tmp_path: Path, under_root: bool, failure: str
) -> None:
    corpus = _PreParsedCorpus(tmp_path, under_root)
    good = _good(corpus)
    first = corpus.run(good, "first")
    assert len(first.incremental_delta.new) == 2
    indexed = corpus.recorded_paths()
    # Keyed by the source path the JSON records under the root, else by the
    # JSON file.
    assert indexed == (["a.pdf", "b.pdf"] if under_root else ["a.json", "b.json"])
    assert e2e._entity_names(corpus.providers) == EVERY_ENTITY

    failed = corpus.run({**good, "a.json": _failing(corpus, failure)}, "failed")
    assert failed.failed_source_files == [str((corpus.source / "a.json").resolve())]
    delta = failed.incremental_delta
    assert delta.deleted == []
    assert len(delta.unchanged) == 1
    assert corpus.recorded_paths() == indexed
    assert e2e._entity_names(corpus.providers) == EVERY_ENTITY

    # The file still fails the next run; nothing is deleted either.
    again = corpus.run({**good, "a.json": _failing(corpus, failure)}, "again")
    assert again.incremental_delta.deleted == []
    assert e2e._entity_names(corpus.providers) == EVERY_ENTITY

    fixed = corpus.run(good, "fixed")
    delta = fixed.incremental_delta
    assert (delta.new, delta.changed, delta.deleted) == ([], [], [])
    assert len(delta.unchanged) == 2
    assert corpus.recorded_paths() == indexed


@pytest.mark.parametrize("failure", ["no text", "a failed parse"])
def test_a_file_without_text_beside_a_changed_document_deletes_nothing(
    tmp_path: Path, failure: str
) -> None:
    # Regression: the run completed with no failed file, had deleted what the
    # document had indexed and recorded it PROCESSED (an OCR that failed one
    # night removed its document from every answer).
    corpus = _PreParsedCorpus(tmp_path, under_root=False)
    good = _good(corpus)
    corpus.run(good, "first")
    changed = {
        "a.json": _failing(corpus, failure),
        "b.json": corpus.document("b", {KEY: "letter"}),
    }
    context = corpus.run(changed, "changed")
    assert context.failed_source_files == [str((corpus.source / "a.json").resolve())]
    delta = context.incremental_delta
    assert (len(delta.changed), len(delta.failed), delta.deleted) == (1, 1, [])
    assert e2e._entity_names(corpus.providers) == EVERY_ENTITY
    # Taken out of the corpus, its document goes.
    gone = corpus.run({"b.json": changed["b.json"]}, "gone")
    assert len(gone.incremental_delta.deleted) == 1
    assert e2e._entity_names(corpus.providers) == {"Carrier", "Buyer"}


@pytest.mark.parametrize("refused", ["before a model call", "before a write"])
def test_a_filter_the_live_index_cannot_hold_stops_the_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, refused: str
) -> None:
    # Regression: over an index that maps the filter as an object (an earlier
    # release took such a value) the run removed what it stored of the
    # document, then failed to write it again. Only OpenSearch maps it so
    # (tests/integration/test_local_stores.py); this answers for it.
    corpus = _PreParsedCorpus(tmp_path, under_root=True)
    good = _good(corpus)
    corpus.run({"a.json": good["a.json"]}, "first")
    # A changed document and a new one.
    changed = {**good, "a.json": corpus.document("a", {KEY: "letter"})}
    asked: list[set[str]] = []
    message = "maps the filter as an object"

    def refuse(self: object, keys: set[str], suffix: str | None = None) -> None:
        asked.append(keys)
        if len(asked) == (1 if refused == "before a model call" else 2):
            raise ConfigurationError(message)

    before = len(corpus.server.chat_models)
    with monkeypatch.context() as patched:
        patched.setattr(OpenSearchIndexer, "check_document_filters", refuse)
        if refused == "before a model call":
            with pytest.raises(ConfigurationError, match=message):
                corpus.run(changed, "refused")
            assert len(corpus.server.chat_models) == before
        else:
            context = corpus.run(changed, "refused", PipelineStageStatus.FAILED)
            assert message in e2e._errors(context)
            assert len(corpus.server.chat_models) > before
    assert all(KEY in keys for keys in asked)
    assert e2e._entity_names(corpus.providers) == {"Acme Inc", "Depot"}
    corpus.run(changed, "taken")
    assert e2e._entity_names(corpus.providers) == EVERY_ENTITY


def test_a_corpus_whose_every_file_fails_to_load_keeps_its_documents(
    tmp_path: Path,
) -> None:
    corpus = _PreParsedCorpus(tmp_path, under_root=True)
    good = _good(corpus)
    corpus.run(good, "first")
    delta = corpus.run(dict.fromkeys(good, "{ not json"), "broken").incremental_delta
    assert delta.deleted == []
    assert e2e._entity_names(corpus.providers) == EVERY_ENTITY


def test_a_reset_of_which_no_file_loads_changes_nothing(tmp_path: Path) -> None:
    # Regression: it completed having cleared the registry and left the
    # stores as they were, and every later run was refused until a reset.
    corpus = _PreParsedCorpus(tmp_path, under_root=True)
    good = _good(corpus)
    corpus.run(good, "first")
    indexed = corpus.recorded_paths()
    corpus.config.indexing.reset = True
    broken = dict.fromkeys(good, "{ not json")
    failed = corpus.run(broken, "reset", PipelineStageStatus.FAILED)
    assert "It failed on 2 files" in e2e._errors(failed)
    assert "a.json" in e2e._errors(failed)
    assert corpus.recorded_paths() == indexed
    assert e2e._entity_names(corpus.providers) == EVERY_ENTITY
    corpus.config.indexing.reset = False
    assert corpus.run(good, "fixed").incremental_delta.is_empty


@pytest.mark.parametrize("mode", ["incremental", "reset", "registry off"])
def test_a_directory_without_pre_parsed_files_deletes_nothing(
    tmp_path: Path, mode: str
) -> None:
    # Regression: with the registry on, such a run completed having deleted
    # every document of its scope (a scope of ten or more was asked about),
    # as if the corpus had been emptied, though a volume that is not mounted
    # and a corpus of source files run without document_parsing look alike.
    corpus = _PreParsedCorpus(tmp_path, under_root=False)
    corpus.config.providers.doc_status.enabled = mode != "registry off"
    good = _good(corpus)
    corpus.run(good, "first")
    assert e2e._entity_names(corpus.providers) == EVERY_ENTITY
    corpus.config.indexing.reset = mode == "reset"

    files = {"a.pdf": "not parsed", ".hidden.json": good["a.json"]}
    for number, left in enumerate(({}, files)):
        failed = corpus.run(left, f"none-{number}", PipelineStageStatus.FAILED)
        assert "received 0 inputs" in e2e._errors(failed)
        assert e2e._entity_names(corpus.providers) == EVERY_ENTITY

    corpus.config.indexing.reset = False
    back = corpus.run(good, "back")
    assert e2e._entity_names(corpus.providers) == EVERY_ENTITY
    if mode == "registry off":
        return
    delta = back.incremental_delta
    assert (delta.new, delta.changed, delta.deleted) == ([], [], [])
    assert len(delta.unchanged) == 2
