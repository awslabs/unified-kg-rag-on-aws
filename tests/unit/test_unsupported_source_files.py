# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Source files the parser cannot read are reported, not silently skipped."""

from __future__ import annotations

import logging
import random
from datetime import datetime
from pathlib import Path

import pytest

from tests.fixtures.registries import isolate_loaders
from tests.fixtures.unlistable_folders import unlistable
from unified_kg_rag.adapters.ingestion import parser
from unified_kg_rag.adapters.ingestion.file_loaders import DOCX_INSTALL_HINT
from unified_kg_rag.application.ingestion.pipeline_stages import DocumentParsingStage
from unified_kg_rag.domain.ingestion.cache_keys import corpus_manifest_fingerprint
from unified_kg_rag.domain.models import (
    Config,
    PipelineContext,
    PipelineStageStatus,
)
from unified_kg_rag.shared import PipelineStageError
from unified_kg_rag.shared.utils.files import list_files

pytestmark = pytest.mark.unit

_OPTIONAL = {".docx"}


def _discovered(stage: DocumentParsingStage) -> tuple[list[Path], list[str]]:
    return stage._discover_source_files(
        list_files(
            stage.source_directory, stage._owned_dirs, stage.supported_extensions
        )
    )


@pytest.fixture(autouse=True)
def _without_the_docx_extra(monkeypatch: pytest.MonkeyPatch) -> None:
    # Behave as if the optional 'docx' extra is not installed.
    isolate_loaders(monkeypatch).register(
        ".docx",
        parser.ParserFactory.loader_spec(".pdf"),
        requires=("synthetic_absent_module", DOCX_INSTALL_HINT),
    )


def _stage(source: Path) -> DocumentParsingStage:
    stage = DocumentParsingStage(Config(), source_directory=source)
    stage.supported_extensions = [
        e for e in stage.supported_extensions if e not in _OPTIONAL
    ]
    return stage


def _skip_warnings(caplog: pytest.LogCaptureFixture) -> list[str]:
    return [r.getMessage() for r in caplog.records if "Skipping" in r.getMessage()]


def test_skipped_files_are_warned_once_with_counts_and_remedies(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    for name in ("a.docx", "b.docx", "page.xyz", "notes.md", "keep.txt", ".hidden"):
        (tmp_path / name).write_text("Vendor ships goods to Buyer.")

    with caplog.at_level(logging.WARNING):
        files, skipped = _discovered(_stage(tmp_path))

    # Markdown needs no extra.
    assert sorted(f.name for f in files) == ["keep.txt", "notes.md"]
    # Hidden files are neither read nor reported.
    assert sorted(Path(p).name for p in skipped) == ["a.docx", "b.docx", "page.xyz"]
    (warning,) = _skip_warnings(caplog)
    assert f"Skipping 3 file(s) in '{tmp_path}'" in warning
    assert "2 '.docx'" in warning and "1 '.xyz'" in warning
    assert "for .docx, install the 'docx' extra" in warning
    assert "uv sync --inexact --extra docx" in warning
    # An image needs the build argument.
    assert '--build-arg UV_EXTRAS="--extra docx"' in warning
    assert "for .xyz, convert them" in warning
    assert "keeps what they indexed before" in warning


def test_the_stage_reports_skipped_files_apart_from_failed_ones(
    tmp_path: Path,
) -> None:
    (tmp_path / "a.docx").write_text("Vendor ships goods to Buyer.")
    (tmp_path / "keep.txt").write_text("Vendor ships goods to Buyer.")
    context = PipelineContext(
        pipeline_id="p",
        config={},
        status=PipelineStageStatus.RUNNING,
        start_time=datetime(2026, 1, 1),
        source_directory=tmp_path,
    )

    _, _, metrics = _stage(tmp_path)._execute_core(context)

    assert context.skipped_source_files == [str(tmp_path / "a.docx")]
    assert context.failed_source_files == []
    assert metrics is not None
    assert (metrics["files_skipped"], metrics["files_failed"]) == (1, 0)


def test_a_binary_file_with_a_text_suffix_counts_as_failed(tmp_path: Path) -> None:
    # rv24 quality 3: it was decoded as latin-1 and indexed as garbage.
    (tmp_path / "binary.txt").write_bytes(random.Random(7).randbytes(3072))
    (tmp_path / "keep.txt").write_text("Vendor ships goods to Buyer.")
    context = PipelineContext(
        pipeline_id="p",
        config={},
        status=PipelineStageStatus.RUNNING,
        start_time=datetime(2026, 1, 1),
        source_directory=tmp_path,
    )

    _, _, metrics = _stage(tmp_path)._execute_core(context)

    assert context.failed_source_files == [str(tmp_path / "binary.txt")]
    assert metrics is not None and metrics["files_failed"] == 1


def test_a_folder_it_cannot_list_counts_as_failed_unless_the_pipeline_writes_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The stage on its own lists the directory itself.
    for name in ("keep.txt", "team/b.txt", "cache/x/c.txt", "parsed/x/d.txt"):
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_text("Vendor ships goods to Buyer.")
    context = PipelineContext(
        pipeline_id="p",
        config={},
        status=PipelineStageStatus.RUNNING,
        start_time=datetime(2026, 1, 1),
        source_directory=tmp_path,
    )
    stage = DocumentParsingStage(
        Config(),
        source_directory=tmp_path,
        target_directory=tmp_path / "parsed",
        cache_directory=tmp_path / "cache",
    )
    refused = [tmp_path / name for name in ("team", "cache/x", "parsed/x")]

    with unlistable(monkeypatch, *refused):
        read, parsed, metrics = stage._execute_core(context)

    assert (read, parsed) == (1, 1)
    assert context.failed_source_files == [str(tmp_path / "team")]
    assert metrics is not None and metrics["files_failed"] == 1
    assert metrics["failed_files"] == context.failed_source_files
    # Of the files it read.
    assert metrics["success_rate"] == 1.0


def test_files_under_hidden_directories_are_neither_parsed_nor_fingerprinted(
    tmp_path: Path,
) -> None:
    # One rule for discovery and the corpus fingerprint: a file under a hidden
    # directory used to be parsed while its edits never changed the cache key.
    (tmp_path / "keep.txt").write_text("Vendor ships goods to Buyer.")
    (tmp_path / ".drafts").mkdir()
    hidden = tmp_path / ".drafts" / "note.txt"
    hidden.write_text("Draft text.")

    assert [f.name for f in _discovered(_stage(tmp_path))[0]] == ["keep.txt"]
    before = corpus_manifest_fingerprint(tmp_path, [".txt"])
    hidden.write_text("Edited draft text.")
    assert corpus_manifest_fingerprint(tmp_path, [".txt"]) == before


def test_symlinks_leading_out_of_the_corpus_are_skipped_with_a_warning(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    # Regression (rv24 quality 7): a symlink to /etc/hostname was ingested,
    # its text unit the host's name. One rule for discovery, the loader and
    # the fingerprint; a symlink to another corpus file stays in.
    root = tmp_path / "corpus"
    (root / "sub").mkdir(parents=True)
    (root / "keep.txt").write_text("Vendor ships goods to Buyer.")
    outside = tmp_path / "secret.txt"
    outside.write_text("Not corpus text.")
    (root / "outside.txt").symlink_to(outside)
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    (elsewhere / "note.txt").write_text("Not corpus text either.")
    (root / "sub" / "linked").symlink_to(elsewhere, target_is_directory=True)
    (root / "alias.txt").symlink_to(root / "keep.txt")

    with caplog.at_level(logging.WARNING):
        files, skipped = _discovered(_stage(root))

    assert sorted(f.name for f in files) == ["alias.txt", "keep.txt"]
    assert skipped == []
    (warning,) = [m for m in _skip_warnings(caplog) if "resolve outside" in m]
    # rglob does not descend into the symlinked directory.
    assert f"Skipping 1 file(s) in '{root}' that resolve outside it" in warning
    assert str(root / "outside.txt") in warning
    before = corpus_manifest_fingerprint(root, [".txt"])
    outside.write_text("Edited.")
    assert corpus_manifest_fingerprint(root, [".txt"]) == before
    # A corpus reached through a symlinked root is the corpus.
    linked_root = tmp_path / "linked-root"
    linked_root.symlink_to(root, target_is_directory=True)
    assert sorted(f.name for f in _discovered(_stage(linked_root))[0]) == [
        "alias.txt",
        "keep.txt",
    ]


def test_a_scan_resolves_only_the_paths_with_a_symlink(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # rv25 perf 2: the symlink rule resolved every file and the root again,
    # which doubled the cost of a corpus scan. A file with no symlink below
    # the root needs no resolve.
    root = tmp_path / "corpus"
    (root / "sub").mkdir(parents=True)
    for i in range(20):
        (root / "sub" / f"d{i}.txt").write_text(f"Vendor {i} ships goods.")
    outside = tmp_path / "secret.txt"
    outside.write_text("Not corpus text.")
    (root / "outside.txt").symlink_to(outside)
    resolved: list[str] = []
    resolve = Path.resolve

    def counted(self: Path, strict: bool = False) -> Path:
        resolved.append(self.name)
        return resolve(self, strict)

    monkeypatch.setattr(Path, "resolve", counted)
    files, _ = _discovered(_stage(root))
    assert len(files) == 20
    assert {name for name in resolved if name.endswith(".txt")} == {"outside.txt"}
    resolved.clear()
    corpus_manifest_fingerprint(root, [".txt"], [root / "cache"])
    assert {name for name in resolved if name.endswith(".txt")} == {"outside.txt"}


def test_hidden_corpus_root_is_not_excluded(tmp_path: Path) -> None:
    root = tmp_path / ".cache" / "corpus"
    root.mkdir(parents=True)
    (root / "keep.txt").write_text("Vendor ships goods to Buyer.")
    assert [f.name for f in _discovered(_stage(root))[0]] == ["keep.txt"]


def test_first_stage_with_no_parseable_files_names_the_source_directory(
    tmp_path: Path,
) -> None:
    (tmp_path / "a.docx").write_text("Vendor ships goods to Buyer.")
    stage = _stage(tmp_path)

    result = stage.execute(
        PipelineContext(
            pipeline_id="p",
            config={},
            status=PipelineStageStatus.RUNNING,
            start_time=datetime(2026, 1, 1),
            source_directory=tmp_path,
        )
    )

    assert result.error_message is not None
    assert str(tmp_path) in result.error_message
    assert "previous stage" not in result.error_message


def test_first_stage_empty_input_raises_without_previous_stage_hint(
    tmp_path: Path,
) -> None:
    stage = _stage(tmp_path)
    with pytest.raises(PipelineStageError) as exc:
        stage._validate_critical_stage_output(input_count=0, output_count=0)
    assert "previous stage" not in str(exc.value)
    assert str(tmp_path) in str(exc.value)
