# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""A corpus with a folder or a file that cannot be read (embedded stores,
AWS-free).

A directory walk passes over a folder it may not read without a word, so each
file below it read as a removed one: an incremental run deleted what they had
given and a full build replaced the index without them, both with
``files_failed`` 0. Now an incremental run keeps their documents as they are
stored and counts the folder as failed, whatever else of the corpus changed,
and a full build, which has nothing to keep, stops before it asks a model or
writes. A file without read permission, and one whose name is not valid UTF-8,
stopped every run instead; they follow the folder's rule.
"""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest

from tests.fixtures.doc_status_records import all_records
from tests.fixtures.fakes.model_servers import FakeOllama
from tests.fixtures.seed_graphs import NODES, lines
from tests.fixtures.unlistable_folders import (
    REASON,
    not_utf8,
    unlistable,
    unreadable,
)
from tests.integration import test_embedded_e2e as e2e
from tests.integration import test_name_variant_convergence as nv
from tests.integration.test_ingestion_stages import _source_text
from unified_kg_rag.application.ingestion import pipeline_stages as ps
from unified_kg_rag.application.ingestion.pipeline import DataIngestionPipeline
from unified_kg_rag.domain.models import (
    PipelineConfig,
    PipelineContext,
    PipelineStageStatus,
    PipelineStageType,
)
from unified_kg_rag.domain.models.config import SeedGraphConfig
from unified_kg_rag.shared.exceptions import (
    PipelineExecutionError,
    operator_error_text,
)

pytestmark = [pytest.mark.integration, pytest.mark.usefixtures("no_aws")]

no_aws = e2e.no_aws

# Each document's text, by its path without a suffix. ``team`` is the folder
# that cannot be listed; ``teams`` only starts like it.
TEXTS = {
    "a": "Acme Inc and Depot trade goods 1.",
    "b": "Carrier and Depot trade goods 2.",
    "team/c": "Buyer and Depot trade goods 3.",
    "team/x/d": "Initech and Depot trade goods 4.",
    "teams/e": "山田商事 and Depot trade goods 5.",
}
BELOW = ("team/c", "team/x/d")
ENTITIES = {"Acme Inc", "Carrier", "Buyer", "Initech", "山田商事", "Depot"}

# How a document is keyed: a parsed file and a pre-parsed one whose source
# lies elsewhere by the file's own path, any other pre-parsed file by the
# source path it records, which may lie in another folder than the file.
PARSED, OWN_PATH = "parsed", "own path"
RECORDED, RECORDED_APART = "recorded path", "recorded apart"


class _Corpus:
    """One namespace on the embedded stores and the corpus it is built from."""

    def __init__(self, tmp: Path, keyed: str = PARSED) -> None:
        self.tmp, self.keyed = tmp, keyed
        self.source = tmp / "corpus"
        self.team = self.source / "team"
        self.config = e2e._config(tmp / "stores", tmp / "viz")
        self.config.processing.claim_extraction.enabled = True
        # The texts the extraction was asked about.
        self.extracted: list[str] = []

        def respond(system: str, human: str) -> str:
            if "extraction expert" in system:
                self.extracted.append(_source_text(human).strip())
            return nv._respond(system, human)

        self.server = FakeOllama(respond, "x", e2e.DIM)
        self.providers = e2e._providers(
            self.config, self.server, e2e.FakeCrossEncoder("r")
        )

    def key(self, name: str) -> str:
        """The path the registry keys document ``name`` by."""
        return {
            PARSED: f"{name}.txt",
            OWN_PATH: f"{name}.json",
            RECORDED: f"{name}.pdf",
            RECORDED_APART: f"originals/{name}.pdf",
        }[self.keyed]

    def page(self, name: str, text: str, source: Path | None = None) -> str:
        """A pre-parsed file's JSON."""
        path = source or (
            self.tmp / "elsewhere" / f"{name}.pdf"
            if self.keyed == OWN_PATH
            else self.source / self.key(name)
        )
        return json.dumps(
            {
                "page_content": text,
                "document_id": name,
                "file_name": path.name,
                "file_path": str(path),
            }
        )

    def write(self, texts: dict[str, str]) -> None:
        self.write_files(
            {f"{name}.txt": text for name, text in texts.items()}
            if self.keyed == PARSED
            else {f"{name}.json": self.page(name, t) for name, t in texts.items()}
        )

    def write_files(self, files: dict[str, str]) -> None:
        if self.source.exists():
            shutil.rmtree(self.source)
        for name, text in files.items():
            (self.source / name).parent.mkdir(parents=True, exist_ok=True)
            (self.source / name).write_text(text, encoding="utf-8")

    def run(
        self,
        pipeline_id: str,
        stages: set[PipelineStageType] | None = None,
        cache: Path | None = None,
        target: Path | None = None,
        built_for: Path | None = None,
    ) -> PipelineContext:
        """A run of ``stages`` (every one the corpus needs by default), of a
        pipeline built for another directory when one is given."""
        enabled = set(PipelineStageType) if stages is None else stages
        if self.keyed != PARSED:
            enabled = enabled - {PipelineStageType.DOCUMENT_PARSING}
        pipeline = DataIngestionPipeline(
            self.config,
            PipelineConfig(
                stages_enabled={stage: stage in enabled for stage in PipelineStageType},
                local_directory=cache or self.tmp / "runs" / pipeline_id,
            ),
            source_directory=built_for or self.source,
            target_directory=target,
            providers=self.providers,
        )
        for stage in pipeline.stages:
            if isinstance(stage, ps.GraphResolutionStage):
                stage.resolver.entity_resolver.use_process_pool = False
                stage.resolver.relationship_resolver.use_process_pool = False
        self.extracted.clear()
        try:
            context = pipeline.run(self.source, pipeline_id=pipeline_id)
        finally:
            pipeline.close()
        assert context.global_metrics.total_files_failed == len(
            context.failed_source_files
        )
        return context

    def completed(self, pipeline_id: str, **options: Any) -> PipelineContext:
        context = self.run(pipeline_id, **options)
        assert context.status is PipelineStageStatus.COMPLETED, e2e._errors(context)
        return context

    def held(self) -> dict[str | None, dict[str, Any]]:
        """The registry's records, by the path that keys them."""
        records = all_records(self.providers.build_doc_status())
        return {r.file_path: r.model_dump() for r in records}

    def state(self) -> dict[str, Any]:
        """What the registry and the stores hold."""
        return {
            "registry": self.held(),
            "text units": sorted(e2e._stored_ids(self.config, self.providers)),
            "graph": nv._read_state(self.config, self.providers),
        }


def _delta(context: PipelineContext) -> tuple[int, int, int]:
    """How many documents are new, changed and deleted."""
    delta = context.incremental_delta
    assert delta is not None
    return len(delta.new), len(delta.changed), len(delta.deleted)


@pytest.mark.parametrize("keyed", [PARSED, OWN_PATH, RECORDED, RECORDED_APART])
def test_its_documents_are_kept_while_the_rest_is_indexed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    keyed: str,
) -> None:
    corpus = _Corpus(tmp_path, keyed)
    corpus.write(TEXTS)
    corpus.completed("first")
    first = corpus.held()
    assert set(first) == {corpus.key(name) for name in TEXTS}
    assert e2e._entity_names(corpus.providers) == ENTITIES

    # One file edited, one removed, one added, all of them outside the folder.
    later = {**TEXTS, "a": "Acme Inc and Depot trade cash 7."}
    later["added"] = "한빛물류 and Depot trade cash 6."
    del later["b"]
    corpus.write(later)
    # A file in the folder may record any source path, the removed file's too.
    removed = keyed in (PARSED, OWN_PATH)
    left = set(later) if removed else {*later, "b"}
    # (A finished id run again restores its delta.)
    applied = (1, 1, int(removed))
    for pipeline_id, delta in (("away", applied), ("away", applied), ("b", (0, 0, 0))):
        caplog.clear()
        with unlistable(monkeypatch, corpus.team):
            context = corpus.completed(pipeline_id)
        assert context.failed_source_files == [str(corpus.team)]
        assert _delta(context) == delta
        (warned,) = [m for m in caplog.messages if "Nothing of them is read" in m]
        assert warned.startswith(
            f"1 file(s) or folder(s) of the source directory '{corpus.source}' could not "
            f"be read: 'team' ({REASON})."
        )
        held = corpus.held()
        assert set(held) == {corpus.key(name) for name in left}
        for name in (*BELOW, "teams/e"):
            assert held[corpus.key(name)] == first[corpus.key(name)]
        names = ENTITIES | {"한빛물류"} if not removed else ENTITIES - {"Carrier"}
        assert names <= e2e._entity_names(corpus.providers)
        assert ("Carrier" in e2e._entity_names(corpus.providers)) is not removed

    # Listed again, its documents are what they were: none is read again by a
    # model, and what was removed meanwhile is deleted now.
    for pipeline_id, delta in (("b", (0, 0, int(not removed))), ("c", (0, 0, 0))):
        back = corpus.completed(pipeline_id)
        assert back.failed_source_files == []
        assert (_delta(back), corpus.extracted) == (delta, [])
    assert set(corpus.held()) == {corpus.key(name) for name in later}
    for name in (*BELOW, "teams/e"):
        assert corpus.held()[corpus.key(name)] == first[corpus.key(name)]


@pytest.mark.parametrize("keyed", [PARSED, OWN_PATH, RECORDED])
def test_a_file_that_cannot_be_read_costs_itself_alone(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    keyed: str,
) -> None:
    corpus = _Corpus(tmp_path, keyed)
    corpus.write(TEXTS)
    corpus.completed("first")
    first = corpus.held()
    later = {**TEXTS, "a": "Acme Inc and Depot trade cash 7."}
    # Edited too: a read of the file after the failed one finds that.
    later["team/c"] = "Buyer and Depot trade cash 8."
    del later["b"]
    corpus.write(later)
    suffix = ".txt" if keyed == PARSED else ".json"
    locked = corpus.team / f"c{suffix}"
    misnamed = not_utf8("계약", suffix, corpus.source)
    # No loader reads it, so nobody misses it.
    not_utf8("사진", ".jpg", corpus.source)
    (corpus.source / os.fsdecode("보관".encode("cp949"))).mkdir()
    assert DataIngestionPipeline._generate_pipeline_id(corpus.source)
    # The locked file, and the misnamed one, may record the removed file's path.
    removed = keyed != RECORDED
    with unreadable(monkeypatch, locked):
        for pipeline_id, delta in (("away", (0, 1, int(removed))), ("b", (0, 0, 0))):
            caplog.clear()
            context = corpus.completed(pipeline_id)
            assert context.failed_source_files == [
                str(corpus.source / misnamed),
                str(locked),
            ]
            assert _delta(context) == delta
            assert (
                f"2 file(s) or folder(s) of the source directory '{corpus.source}' "
                f"could not be read: '{misnamed}' (its name is not valid UTF-8), "
                f"'team/c{suffix}' ({REASON})." in caplog.text
            )
            key = corpus.key("team/c")
            assert corpus.held()[key] == first[key]
            assert "Buyer" in e2e._entity_names(corpus.providers)
    # The misnamed one renamed or gone, the locked one readable.
    corpus.write(later)
    back = corpus.completed("back")
    assert (back.failed_source_files, _delta(back)) == ([], (0, 1, int(not removed)))
    assert corpus.held()[key] != first[key]


@pytest.mark.parametrize("raw", ["locked", "misnamed", "in a locked folder"])
def test_an_unread_file_beside_the_pre_parsed_ones_holds_no_document(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, raw: str
) -> None:
    # The sources lie beside the JSON files that record them. The run does not
    # read them, so what it cannot read of them keeps no removed document; a
    # folder it cannot list may hold a JSON file.
    corpus = _Corpus(tmp_path, RECORDED)
    corpus.write(TEXTS)
    corpus.completed("first")
    later = {name: text for name, text in TEXTS.items() if name != "b"}
    corpus.write({**later, "a": "Acme Inc and Depot trade cash 7."})
    source = corpus.source / "a.pdf"
    source.write_bytes(b"%PDF-1.4")
    scans = corpus.source / "scans.pdf"
    scans.mkdir()
    if raw == "misnamed":
        not_utf8("계약", ".pdf", corpus.source)
    locked = [source] if raw == "locked" else []
    folders = [scans] if raw == "in a locked folder" else []
    with unreadable(monkeypatch, *locked), unlistable(monkeypatch, *folders):
        context = corpus.completed("away")
    assert context.failed_source_files == list(map(str, folders))
    assert _delta(context) == (0, 1, int(not folders))


@pytest.mark.parametrize("keyed", [PARSED, OWN_PATH])
def test_one_pipeline_id_sees_the_folder_go_and_come_back(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, keyed: str
) -> None:
    # The id's cache holds the stages' outputs of both states, each with the
    # folders that could not be listed.
    corpus = _Corpus(tmp_path, keyed)
    corpus.write(TEXTS)
    corpus.completed("nightly")
    state = corpus.state()
    for _ in range(2):
        with unlistable(monkeypatch, corpus.team):
            away = corpus.completed("nightly")
        assert away.failed_source_files == [str(corpus.team)]
        assert (_delta(away), corpus.state()) == ((0, 0, 0), state)
        back = corpus.completed("nightly")
        assert back.failed_source_files == []
        assert (_delta(back), corpus.state()) == ((0, 0, 0), state)

    # What changed in it meanwhile is indexed when it is listed again.
    later = {**TEXTS, "team/c": "Buyer and Depot trade cash 8."}
    del later["team/x/d"]
    corpus.write(later)
    with unlistable(monkeypatch, corpus.team):
        assert _delta(corpus.completed("nightly")) == (0, 0, 0)
    assert corpus.state() == state
    assert _delta(corpus.completed("nightly")) == (0, 1, 1)
    assert set(corpus.held()) == {corpus.key(name) for name in later}
    assert e2e._entity_names(corpus.providers) == ENTITIES - {"Initech"}

    # Removed for good, it is no folder that could not be listed: what the id
    # cached of that state, in which the same files were read, is not this one's.
    with unlistable(monkeypatch, corpus.team):
        corpus.completed("nightly")
    shutil.rmtree(corpus.team)
    gone = corpus.completed("nightly")
    assert (gone.failed_source_files, _delta(gone)) == ([], (0, 0, 1))
    assert "Buyer" not in e2e._entity_names(corpus.providers)


def test_a_folder_below_a_listed_one_holds_its_own_documents_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    corpus = _Corpus(tmp_path)
    corpus.write(TEXTS)
    corpus.completed("first")
    (corpus.team / "c.txt").unlink()
    with unlistable(monkeypatch, corpus.team / "x"):
        away = corpus.completed("away")
    assert away.failed_source_files == [str(corpus.team / "x")]
    assert _delta(away) == (0, 0, 1)
    assert set(corpus.held()) == {corpus.key(name) for name in TEXTS} - {"team/c.txt"}


@pytest.mark.skipif(os.geteuid() == 0, reason="root enters every folder")
def test_a_folder_that_may_be_listed_but_not_entered_keeps_what_is_below_it(
    tmp_path: Path,
) -> None:
    """Mode ``r--`` (``chmod -R 644``), on a folder that holds folders alone:
    nothing says that one of those exists but the listing of their parent, and
    looking at it fails too, as on a mount that went away."""
    corpus = _Corpus(tmp_path)
    corpus.write({name: text for name, text in TEXTS.items() if name != "team/c"})
    corpus.completed("first")
    first = corpus.held()
    corpus.team.chmod(0o444)
    try:
        away = corpus.completed("away")
    finally:
        corpus.team.chmod(0o755)
    assert away.failed_source_files == [str(corpus.team / "x")]
    assert _delta(away) == (0, 0, 0)
    assert corpus.held() == first


@pytest.mark.parametrize("mode", ["incremental", "registry off"])
@pytest.mark.parametrize("number", [0, 1, 2, 4])
@pytest.mark.parametrize("keyed", [PARSED, OWN_PATH])
def test_an_error_that_lasts_one_listing_loses_nothing(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    keyed: str,
    number: int,
    mode: str,
) -> None:
    # Listed twice, the folder was read for the corpus fingerprint and not by
    # the stage: a full build lost its files, unseen by the check, and the
    # stage cached its output as that of the whole corpus.
    corpus = _Corpus(tmp_path, keyed)
    corpus.config.providers.doc_status.enabled = mode == "incremental"
    corpus.write(TEXTS)
    corpus.completed("first")
    with unlistable(monkeypatch, corpus.team, listings=range(number, number + 1)):
        if number == 0 and mode == "registry off":
            with pytest.raises(PipelineExecutionError, match="'team'"):
                corpus.run("flaky")
        else:
            flaky = corpus.completed("flaky")
            assert (flaky.failed_source_files == []) is (number > 0)
    assert e2e._entity_names(corpus.providers) == ENTITIES
    back = corpus.completed("flaky")
    assert back.failed_source_files == []
    assert e2e._entity_names(corpus.providers) == ENTITIES
    if mode == "incremental":
        assert _delta(back) == (0, 0, 0)
        assert set(corpus.held()) == {corpus.key(name) for name in TEXTS}


@pytest.mark.parametrize("keyed", [PARSED, OWN_PATH])
def test_a_pipeline_pointed_at_another_directory_lists_it_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, keyed: str
) -> None:
    corpus = _Corpus(tmp_path, keyed)
    corpus.write(TEXTS)
    with unlistable(monkeypatch, corpus.team, listings=range(1, 2)):
        context = corpus.completed("moved", built_for=tmp_path / "before")
    assert context.failed_source_files == []
    assert e2e._entity_names(corpus.providers) == ENTITIES


@pytest.mark.parametrize("keyed", [PARSED, RECORDED_APART])
@pytest.mark.parametrize("mode", ["reset", "registry off"])
@pytest.mark.parametrize("unread", ["folder", "file", "name"])
def test_a_full_build_stops_before_it_asks_a_model_or_writes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, unread: str, keyed: str, mode: str
) -> None:
    corpus = _Corpus(tmp_path, keyed)
    corpus.write(TEXTS)
    corpus.completed("first")
    state = corpus.state()
    corpus.config.indexing.reset = mode == "reset"
    corpus.config.providers.doc_status.enabled = mode != "registry off"
    asked = len(corpus.server.chat_models)
    suffix = ".txt" if keyed == PARSED else ".json"
    name, why = "team", REASON
    if unread == "file":
        name = f"team/c{suffix}"
    elif unread == "name":
        name, why = (
            not_utf8("계약", suffix, corpus.source),
            "its name is not valid UTF-8",
        )
    # Under the id of the finished build, whose stages are cached, and another.
    for pipeline_id in ("first", "another"):
        with (
            unlistable(monkeypatch, *([corpus.team] if unread == "folder" else [])),
            unreadable(
                monkeypatch, *([corpus.source / name] if unread == "file" else [])
            ),
            pytest.raises(PipelineExecutionError) as raised,
        ):
            corpus.run(pipeline_id)
        # What the CLI prints of it.
        told = operator_error_text(raised.value)
        assert told.startswith(
            f"1 file(s) or folder(s) of the source directory '{corpus.source}' could not "
            f"be read: '{name}' ({why}). A full build"
        )
        assert "Make them readable (read permission for the run's user" in told
        assert len(corpus.server.chat_models) == asked
        assert corpus.state() == state
    corpus.write(TEXTS)
    corpus.completed("another")
    assert e2e._entity_names(corpus.providers) == ENTITIES


def test_a_full_build_need_not_list_what_the_pipeline_writes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A cache or export target below the source directory holds no source
    # file, and a scheduled run's may be closed to another user's.
    corpus = _Corpus(tmp_path)
    corpus.config.providers.doc_status.enabled = False
    corpus.write(TEXTS)
    owned = {"cache": corpus.source / "cache", "target": corpus.source / "export"}
    for folder in owned.values():
        (folder / "of another user").mkdir(parents=True)
    refused = [folder / "of another user" for folder in owned.values()]
    with unlistable(monkeypatch, *refused):
        context = corpus.completed("nested", **owned)
        assert context.failed_source_files == []
        # In a folder of the corpus with the same name it is an error.
        (corpus.team / "export" / "x").mkdir(parents=True)
        with (
            unlistable(monkeypatch, corpus.team / "export" / "x"),
            pytest.raises(PipelineExecutionError, match="'team/export/x'"),
        ):
            corpus.run("nested", **owned)
    assert e2e._entity_names(corpus.providers) == ENTITIES


@pytest.mark.parametrize("seeded", [False, True], ids=["files", "files and seed"])
@pytest.mark.parametrize("keyed", [PARSED, OWN_PATH])
def test_a_corpus_that_lies_in_it_as_a_whole_deletes_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, keyed: str, seeded: bool
) -> None:
    corpus = _Corpus(tmp_path, keyed)
    if seeded:
        seed = tmp_path / "seed.jsonl"
        seed.write_text(lines(*NODES), encoding="utf-8")
        corpus.config.processing.seed_graphs = [
            SeedGraphConfig(name="procure", kind="jsonl", path=str(seed))
        ]
    corpus.write({name: TEXTS[name] for name in BELOW})
    corpus.completed("first")
    state = corpus.state()
    with unlistable(monkeypatch, corpus.team):
        # An empty corpus is a run of the seed graphs alone; this is none.
        failed = corpus.run("away")
    assert failed.status is PipelineStageStatus.FAILED
    assert failed.failed_source_files == [str(corpus.team)]
    assert "received 0 inputs" in e2e._errors(
        failed
    ) or "No source document reached this run" in e2e._errors(failed)
    assert corpus.state() == state
    assert _delta(corpus.completed("back")) == (0, 0, 0)


def test_a_source_with_a_page_in_it_is_not_indexed_without_the_page(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    corpus = _Corpus(tmp_path, RECORDED)
    source = corpus.source / "two.pdf"

    def pages(first: str) -> dict[str, str]:
        return {
            "1.json": corpus.page("1", first, source),
            "team/2.json": corpus.page("2", TEXTS["team/c"], source),
            "z.json": corpus.page("z", TEXTS["teams/e"]),
        }

    corpus.write_files(pages(TEXTS["a"]))
    corpus.completed("first")
    state = corpus.state()
    edited = "Acme Inc and Carrier trade cash 9."
    corpus.write_files(pages(edited))
    with unlistable(monkeypatch, corpus.team):
        away = corpus.completed("away")
    assert (_delta(away), corpus.state()) == ((0, 0, 0), state)
    # Both pages read, the edit is indexed.
    assert _delta(corpus.completed("back")) == (0, 1, 0)
    assert corpus.extracted == [edited]
    assert "Carrier" in e2e._entity_names(corpus.providers)


@pytest.mark.parametrize("keyed", [PARSED, OWN_PATH])
def test_a_run_in_two_phases_or_interrupted_keeps_them(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, keyed: str
) -> None:
    corpus = _Corpus(tmp_path, keyed)
    corpus.write(TEXTS)
    corpus.completed("first")
    held = corpus.held()
    corpus.write({**TEXTS, "a": "Acme Inc and Depot trade cash 7."})
    reading = {PipelineStageType.DOCUMENT_PARSING, PipelineStageType.DOCUMENT_LOADING}
    run_stage = DataIngestionPipeline._run_stage

    def dying(self: Any, stage: Any, context: Any) -> Any:
        if stage.name == PipelineStageType.GRAPH_RESOLUTION.value:
            raise nv._Died
        return run_stage(self, stage, context)

    with unlistable(monkeypatch, corpus.team):
        # The second phase restores what the first could not list.
        read = corpus.completed("phases", stages=reading)
        assert (read.failed_source_files, _delta(read)) == (
            [str(corpus.team)],
            (0, 1, 0),
        )
        with (
            patch.object(DataIngestionPipeline, "_run_stage", dying),
            pytest.raises(nv._Died),
        ):
            corpus.run("phases", stages=set(PipelineStageType) - reading)
        indexed = corpus.completed("phases", stages=set(PipelineStageType) - reading)
    assert indexed.failed_source_files == [str(corpus.team)]
    assert _delta(indexed) == (0, 1, 0)
    assert set(corpus.held()) == set(held)
    for name in BELOW:
        assert corpus.held()[corpus.key(name)] == held[corpus.key(name)]
    assert e2e._entity_names(corpus.providers) == ENTITIES
    assert _delta(corpus.completed("back")) == (0, 0, 0)
