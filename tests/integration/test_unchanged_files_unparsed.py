# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""An incremental run parses only the source files that changed.

Each record holds its file's source digest (the file's bytes and the parser
that read it); a file whose digest is its PROCESSED record's is not parsed
again. Runs on the embedded stores with the fake model server
(``test_embedded_e2e``): no AWS, no container. Synthetic data only.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from tests.fixtures.fakes.model_servers import FakeOllama
from tests.fixtures.fakes.rerank import FakeCrossEncoder
from tests.fixtures.registries import isolate_loaders
from tests.integration.test_embedded_e2e import (
    ANSWER,
    DIM,
    _config,
    _errors,
    _ingest,
    _providers,
    _respond,
    _stored_texts,
    no_aws,
)
from unified_kg_rag.adapters.doc_status.sqlite import SQLiteDocStatusStore
from unified_kg_rag.adapters.ingestion import parser as parser_module
from unified_kg_rag.adapters.ingestion.file_loaders import TextFileLoader
from unified_kg_rag.application.ingestion import source_parsing
from unified_kg_rag.domain.models import Config, DocStatus, PipelineStageStatus

pytestmark = pytest.mark.integration

__all__ = ["no_aws"]  # the fixture, imported for the tests here

TEXTS = {
    "contract.txt": "Vendor supplies widgets to Buyer.",
    "logistics.txt": "Depot stores widgets for Vendor.",
    "freight.txt": "Carrier moves gadgets for Depot.",
}


@pytest.fixture
def parsed(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """The names of the files parsed, in order."""
    names: list[str] = []
    parse_file = parser_module.FileParser.parse_file

    def counted(self, file_path, index_value=None):  # noqa: ANN001, ANN202
        names.append(Path(file_path).name)
        return parse_file(self, file_path, index_value)

    monkeypatch.setattr(parser_module.FileParser, "parse_file", counted)
    return names


def _corpus(tmp_path: Path) -> Path:
    source = tmp_path / "corpus"
    source.mkdir()
    for name, text in TEXTS.items():
        (source / name).write_text(text, encoding="utf-8")
    return source


def _records(config: Config) -> dict[str, tuple[DocStatus, str | None]]:
    store = SQLiteDocStatusStore(config)
    try:
        return {
            str(record.file_path): (record.status, record.source_digest)
            for namespace in ("default",)
            for record in store.list_namespace(namespace)
        }
    finally:
        store.close()


def _setup(tmp_path: Path):  # noqa: ANN202
    config = _config(tmp_path / "stores", tmp_path / "viz")
    server = FakeOllama(_respond, ANSWER, DIM)
    providers = _providers(config, server, FakeCrossEncoder("synthetic-reranker"))
    return config, server, providers


def _run(config, providers, source: Path, cache: Path):  # noqa: ANN001, ANN202
    context = _ingest(config, providers, source, cache)
    assert context.status is PipelineStageStatus.COMPLETED, _errors(context)
    return context


def test_a_run_without_changes_parses_no_file(
    tmp_path: Path, no_aws, parsed: list[str]
) -> None:
    config, _, providers = _setup(tmp_path)
    source = _corpus(tmp_path)
    _run(config, providers, source, tmp_path / "run-1")
    assert sorted(parsed) == sorted(TEXTS)
    records = _records(config)
    assert {name: status for name, (status, _) in records.items()} == dict.fromkeys(
        TEXTS, DocStatus.PROCESSED
    )
    assert all(digest for _, digest in records.values())

    parsed.clear()
    context = _run(config, providers, source, tmp_path / "run-2")
    assert parsed == []
    delta = context.incremental_delta
    assert delta is not None and delta.is_empty
    assert len(delta.unchanged) == len(TEXTS)
    assert _stored_texts(config, providers) == set(TEXTS.values())
    parsing = next(
        r for r in context.stage_results if r.stage_name == "document_parsing"
    )
    assert parsing.metrics["files_unparsed"] == len(TEXTS)

    # One changed file is the only one parsed, and indexed with its new text.
    (source / "freight.txt").write_text(ANSWER, encoding="utf-8")
    parsed.clear()
    context = _run(config, providers, source, tmp_path / "run-3")
    assert parsed == ["freight.txt"]
    assert context.incremental_delta is not None
    assert len(context.incremental_delta.changed) == 1
    texts = {**TEXTS, "freight.txt": ANSWER}
    assert _stored_texts(config, providers) == set(texts.values())


def test_a_file_that_keeps_failing_stays_within_the_failure_budget(
    tmp_path: Path, no_aws
) -> None:
    # Regression (rv25 algo-index 1): --max-failure-rate counted only the
    # run's delta, so on a rerun that changed nothing the one file that never
    # parses was 1 of 1 documents and breached at any rate.
    import argparse

    from unified_kg_rag.application.cli.run_ingestion_pipeline import (
        IngestionPipelineRunner,
        _document_failures,
    )

    config, _, providers = _setup(tmp_path)
    source = _corpus(tmp_path)
    (source / "binary.txt").write_bytes(bytes(range(256)) * 20)
    runner = IngestionPipelineRunner.__new__(IngestionPipelineRunner)
    runner.args = argparse.Namespace(max_failure_rate=0.5)
    for run in ("run-1", "run-2"):
        context = _run(config, providers, source, tmp_path / run)
        assert _document_failures(context) == (1, len(TEXTS) + 1)
        assert runner._failure_budget_breach(context) is None
    delta = context.incremental_delta
    assert delta is not None and len(delta.unchanged) == len(TEXTS)


def test_a_configured_encoding_parses_only_the_files_not_utf8_again(
    tmp_path: Path, no_aws, parsed: list[str]
) -> None:
    # Regression (rv25 algo-index 2): setting
    # processing.document_parsing.encoding for a file detection misread
    # parsed nothing (its source digest was unchanged), so it kept its
    # mojibake until a reset. A UTF-8 file is read the same either way and
    # keeps its digest.
    config, _, providers = _setup(tmp_path)
    source = _corpus(tmp_path)
    # This text in a DOS page reads as well in a Windows page ("merce Š"),
    # which detection takes.
    (source / "italian.txt").write_bytes("La merce è pronta.".encode("cp850"))
    _run(config, providers, source, tmp_path / "run-1")
    stored = " ".join(_stored_texts(config, providers))
    assert "La merce" in stored and "è pronta" not in stored
    before = _records(config)
    config.processing.document_parsing.encoding = "cp850"
    parsed.clear()
    _run(config, providers, source, tmp_path / "run-2")
    assert parsed == ["italian.txt"]
    assert "è pronta" in " ".join(_stored_texts(config, providers))
    after = _records(config)
    assert {name for name in TEXTS if after[name] == before[name]} == set(TEXTS)
    parsed.clear()
    _run(config, providers, source, tmp_path / "run-3")
    assert parsed == []


def test_a_corpus_read_through_a_symlink_is_not_parsed_again(
    tmp_path: Path, no_aws, parsed: list[str]
) -> None:
    # The registry keys a corpus by its resolved directory: the parsing stage
    # must look its records up under the same source scope.
    config, _, providers = _setup(tmp_path)
    linked = tmp_path / "linked"
    linked.symlink_to(_corpus(tmp_path), target_is_directory=True)
    _run(config, providers, linked, tmp_path / "run-1")
    parsed.clear()
    _run(config, providers, linked, tmp_path / "run-2")
    assert parsed == []


def test_records_of_an_earlier_release_get_their_digest_once(
    tmp_path: Path, no_aws, parsed: list[str]
) -> None:
    # A record written before source digests existed: its file is parsed
    # (the content hash finds it unchanged) and the record gets the digest,
    # so the next run parses nothing. Nothing is re-extracted.
    config, server, providers = _setup(tmp_path)
    source = _corpus(tmp_path)
    _run(config, providers, source, tmp_path / "run-1")
    store = SQLiteDocStatusStore(config)
    store.put_many(
        [
            record.model_copy(update={"source_digest": None})
            for record in store.list_namespace("default")
        ]
    )
    store.close()

    parsed.clear()
    tokens = server.input_tokens
    context = _run(config, providers, source, tmp_path / "run-2")
    assert sorted(parsed) == sorted(TEXTS)
    assert context.incremental_delta is not None
    assert context.incremental_delta.is_empty
    assert all(digest for _, digest in _records(config).values())
    assert server.input_tokens == tokens  # no model call

    parsed.clear()
    _run(config, providers, source, tmp_path / "run-3")
    assert parsed == []


def test_unparsed_files_the_run_processes_again_are_read_first(
    tmp_path: Path, no_aws, parsed: list[str]
) -> None:
    # New extraction settings re-extract every document: the files skipped
    # by their digest are parsed before any stage reads their text.
    config, _, providers = _setup(tmp_path)
    source = _corpus(tmp_path)
    _run(config, providers, source, tmp_path / "run-1")
    config.processing.graph_extraction.max_entities_per_chunk += 1

    parsed.clear()
    context = _run(config, providers, source, tmp_path / "run-2")
    assert sorted(parsed) == sorted(TEXTS)
    delta = context.incremental_delta
    assert delta is not None and len(delta.changed) == len(TEXTS)
    assert all(document.page_content for document in context.documents)
    assert _stored_texts(config, providers) == set(TEXTS.values())


def test_a_moved_corpus_under_a_reused_pipeline_id_keeps_its_unchanged_files(
    tmp_path: Path, no_aws, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A run that starts from the cached parse of an earlier one read the files
    # not parsed there at that run's path: nothing was there any more, so each
    # left the index and the run COMPLETED.
    config, _, providers = _setup(tmp_path)
    config.processing.document_parsing.source_scope = "contracts"
    source = _corpus(tmp_path)
    monkeypatch.chdir(tmp_path)
    cache = tmp_path / "cache"
    _run(config, providers, Path("corpus"), cache)
    (source / "new.txt").write_text(ANSWER, encoding="utf-8")
    _run(config, providers, Path("corpus"), cache)
    source.rename(tmp_path / "moved")
    config.indexing.reset = True
    context = _run(config, providers, Path("moved"), cache)
    assert _stored_texts(config, providers) == {*TEXTS.values(), ANSWER}
    # Paths as the parsing stage writes them, none of this machine's folders.
    assert not any(Path(d.file_path).is_absolute() for d in context.documents)


def test_an_unchanged_file_that_cannot_be_read_again_fails_the_run(
    tmp_path: Path, no_aws, monkeypatch: pytest.MonkeyPatch
) -> None:
    # An I/O error between the listing and the read: dropped, the document's
    # stored text was removed.
    config, _, providers = _setup(tmp_path)
    source = _corpus(tmp_path)
    _run(config, providers, source, tmp_path / "run-1")
    config.processing.graph_extraction.max_entities_per_chunk += 1
    parse_file = parser_module.FileParser.parse_file

    def failing(self, file_path, index_value=None):  # noqa: ANN001, ANN202
        if Path(file_path).name == "freight.txt":
            raise OSError(5, "Input/output error")
        return parse_file(self, file_path, index_value)

    with monkeypatch.context() as broken:
        broken.setattr(parser_module.FileParser, "parse_file", failing)
        context = _ingest(config, providers, source, tmp_path / "run-2")
    assert context.status is PipelineStageStatus.FAILED
    assert "'freight.txt'" in _errors(context)
    assert _stored_texts(config, providers) == set(TEXTS.values())
    _run(config, providers, source, tmp_path / "run-3")
    assert _stored_texts(config, providers) == set(TEXTS.values())


def test_another_parser_parses_every_file_again(
    tmp_path: Path, no_aws, parsed: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    config, _, providers = _setup(tmp_path)
    source = _corpus(tmp_path)
    _run(config, providers, source, tmp_path / "run-1")

    class OtherTextLoader(TextFileLoader):
        """Another loader for .txt: the same text, another parser."""

    isolate_loaders(monkeypatch)
    parser_module.ParserFactory.register_loader(".txt", OtherTextLoader, {}, "Text")
    parsed.clear()
    context = _run(config, providers, source, tmp_path / "run-2")
    assert sorted(parsed) == sorted(TEXTS)
    # The text is the same: nothing to re-extract.
    assert context.incremental_delta is not None
    assert context.incremental_delta.is_empty


def test_a_registry_off_run_parses_every_file(
    tmp_path: Path, no_aws, parsed: list[str]
) -> None:
    config, _, providers = _setup(tmp_path)
    source = _corpus(tmp_path)
    _run(config, providers, source, tmp_path / "run-1")
    off = config.model_copy(deep=True)
    off.providers.doc_status.enabled = False
    off_providers = _providers(
        off, FakeOllama(_respond, ANSWER, DIM), FakeCrossEncoder("synthetic-reranker")
    )
    parsed.clear()
    _run(off, off_providers, source, tmp_path / "run-2")
    assert sorted(parsed) == sorted(TEXTS)


def test_files_parse_in_a_pool_when_they_would_take_longer_in_process(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = _corpus(tmp_path)
    paths = sorted(source.iterdir())
    config = Config()
    here, _ = source_parsing.SourceFileParser(config, source).parse(paths)
    # Any parse time beats a pool that starts at once.
    monkeypatch.setattr(source_parsing, "_POOL_START_SECONDS", -1.0)
    monkeypatch.setattr(source_parsing, "default_max_workers", lambda: 2)
    pooled: list[int] = []
    pool = source_parsing.SourceFileParser._parse_in_pool

    def counted(self, paths, results, start, workers):  # noqa: ANN001, ANN202
        pooled.append(len(paths) - start)
        return pool(self, paths, results, start, workers)

    monkeypatch.setattr(source_parsing.SourceFileParser, "_parse_in_pool", counted)
    there, failed = source_parsing.SourceFileParser(config, source).parse(paths)
    assert pooled == [len(paths)]
    assert failed == []
    assert {p: d.model_dump() for p, d in there.items()} == {
        p: d.model_dump() for p, d in here.items()
    }


def test_a_slow_first_parse_of_a_file_type_starts_no_pool(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The first file of a type also pays its loader's imports: timing it
    # started a pool (seconds) for a corpus of text files that parse in
    # microseconds.
    source = tmp_path / "corpus"
    source.mkdir()
    for i in range(20):
        (source / f"doc_{i:02d}.txt").write_text(f"Vendor {i} ships.", encoding="utf-8")
    parse_here = source_parsing.SourceFileParser._parse_here
    # The parser's clock, advanced only by the parses below: each costs what
    # it is given here, whatever the host's load (a stall on a busy CI runner
    # must not read as a slow file type).
    now = [0.0]
    calls: list[int] = []

    def slow_first(self, path):  # noqa: ANN001, ANN202
        calls.append(1)
        # The first file alone would outlast a pool's start; the other 19
        # together take about a tenth of that start.
        cost = 2 * source_parsing._POOL_START_SECONDS
        now[0] += cost if len(calls) == 1 else cost / 400
        return parse_here(self, path)

    monkeypatch.setattr(source_parsing.SourceFileParser, "_parse_here", slow_first)
    monkeypatch.setattr(source_parsing, "default_max_workers", lambda: 2)
    pooled: list[int] = []
    monkeypatch.setattr(
        source_parsing.SourceFileParser,
        "_parse_in_pool",
        lambda *args: pooled.append(1),
    )
    documents, failed = source_parsing.SourceFileParser(
        Config(), source, clock=lambda: now[0]
    ).parse(sorted(source.iterdir()))
    assert pooled == [] and failed == [] and len(documents) == 20


def _timed_parses(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, costs: list[float]
) -> list[int]:
    """Parse ``len(costs)`` text files whose in-process parses take
    ``costs`` seconds by the parser's clock (the first pays the loader's
    warm-up); the files left when a pool starts, per pool."""
    source = tmp_path / "corpus"
    source.mkdir()
    for i in range(len(costs)):
        (source / f"doc_{i:02d}.txt").write_text(f"Vendor {i} ships.", encoding="utf-8")
    parse_here = source_parsing.SourceFileParser._parse_here
    now = [0.0]
    parsed: list[int] = []

    def timed(self, path):  # noqa: ANN001, ANN202
        now[0] += costs[len(parsed)]
        parsed.append(1)
        return parse_here(self, path)

    monkeypatch.setattr(source_parsing.SourceFileParser, "_parse_here", timed)
    monkeypatch.setattr(source_parsing, "default_max_workers", lambda: 2)
    pooled: list[int] = []
    monkeypatch.setattr(
        source_parsing.SourceFileParser,
        "_parse_in_pool",
        lambda self, paths, results, start, workers: pooled.append(len(paths) - start),
    )
    source_parsing.SourceFileParser(Config(), source, clock=lambda: now[0]).parse(
        sorted(source.iterdir())
    )
    return pooled


def test_steadily_slow_parses_start_a_pool_after_one_timed_parse(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A warm-up and one timed parse of 0.2 s: the 18 files left would take
    # about 3.6 s in-process, past the pool's start, so they go to a pool.
    pooled = _timed_parses(monkeypatch, tmp_path, [0.2] * 20)
    assert pooled == [18]


def test_fast_parses_start_no_pool(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pooled = _timed_parses(monkeypatch, tmp_path, [0.001] * 20)
    assert pooled == []


def test_a_loader_that_does_not_pickle_parses_in_process(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class LocalLoader(TextFileLoader):
        """Defined in a function: no worker can import it."""

    isolate_loaders(monkeypatch)
    parser_module.ParserFactory.register_loader(".txt", LocalLoader)
    monkeypatch.setattr(source_parsing, "_POOL_START_SECONDS", -1.0)
    monkeypatch.setattr(source_parsing, "default_max_workers", lambda: 2)
    source = _corpus(tmp_path)
    documents, failed = source_parsing.SourceFileParser(Config(), source).parse(
        sorted(source.iterdir())
    )
    assert failed == []
    assert {d.page_content for d in documents.values()} == set(TEXTS.values())
