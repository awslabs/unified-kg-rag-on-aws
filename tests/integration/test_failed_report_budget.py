# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""A base-level community report that fails for an error of its own counts
toward ``indexing.max_document_failures`` (embedded stores, no AWS).

The ARCH baseline's local run: a report the model cuts off at temperature 0
is cut off again, and its documents, recorded FAILED for a failure that was
never counted, were re-processed by every incremental run. Counted like an
extraction's own error, the document stops being retried once it failed
that many consecutive runs. The gate over the report failures tests them
against the tolerated chance per report: one failed report of a small delta
does not fail the stage.

The count starts over, and an excluded document is retried, when the
settings of the stage that failed it change.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx
import pytest

from tests.fixtures.doc_status_records import all_records
from tests.fixtures.fakes.model_servers import FakeOllama
from tests.fixtures.fakes.rerank import FakeCrossEncoder
from tests.integration import test_embedded_e2e as e2e
from tests.integration import test_ingestion_stages as stages
from tests.integration.test_embedded_e2e import no_aws  # noqa: F401
from unified_kg_rag.domain.models import DocStatus, PipelineStageStatus

pytestmark = [pytest.mark.integration, pytest.mark.usefixtures("no_aws")]

_NAMES = ("Vendor", "Buyer", "Depot", "Kestrel", "Umbra", "Harbor")


class _Model:
    """Reports of the community naming Kestrel come back as output that does
    not parse (every attempt, the output fixer's too); the others are
    answered."""

    def __init__(self) -> None:
        self.report_inputs: list[str] = []

    def __call__(self, system: str, human: str) -> str:
        if "knowledge graph extraction expert" in system:
            return stages._extraction(stages._source_text(human), _NAMES)
        if "community analysis" in system:
            self.report_inputs.append(human)
            if "Kestrel" in human:
                return "Sorry, I cannot help with that."
            return stages._REPORT
        return e2e._respond(system, human)


def _registry(providers: Any) -> dict[str, tuple[DocStatus, int]]:
    """``{file name: (status, failure_count)}`` of the registry's records."""
    registry = providers.build_doc_status()
    try:
        return {
            Path(r.file_path or "").name: (r.status, r.failure_count)
            for r in all_records(registry)
        }
    finally:
        registry.close()


@pytest.mark.timeout(600)
def test_a_report_failing_alike_every_run_stops_retrying_its_document(
    tmp_path: Path,
) -> None:
    config = e2e._config(tmp_path / "stores", tmp_path / "viz")
    config.indexing.max_document_failures = 2
    model = _Model()
    providers = e2e._providers(
        config, FakeOllama(model, e2e.ANSWER, e2e.DIM), FakeCrossEncoder("r")
    )
    source = tmp_path / "corpus"
    source.mkdir()
    # Two components of three entities: a community each.
    (source / "a.txt").write_text("Vendor supplies Buyer and Depot.", "utf-8")
    (source / "c.txt").write_text("Kestrel ships Umbra parts via Harbor.", "utf-8")

    def kestrel_reports() -> int:
        return sum("Kestrel" in text for text in model.report_inputs)

    first = e2e._ingest(config, providers, source, tmp_path / "run1")
    # One of two reports failed: within the chance the gate tolerates.
    assert first.status is PipelineStageStatus.COMPLETED, e2e._errors(first)
    assert _registry(providers)["c.txt"] == (DocStatus.FAILED, 1)
    assert _registry(providers)["a.txt"][0] is DocStatus.PROCESSED
    asked = kestrel_reports()

    # The next run retries it (one failed report of one: still within it).
    second = e2e._ingest(config, providers, source, tmp_path / "run2")
    assert second.status is PipelineStageStatus.COMPLETED, e2e._errors(second)
    assert _registry(providers)["c.txt"] == (DocStatus.FAILED, 2)
    assert kestrel_reports() > asked
    asked = kestrel_reports()

    # Failed max_document_failures consecutive runs: no longer retried.
    third = e2e._ingest(config, providers, source, tmp_path / "run3")
    assert third.status is PipelineStageStatus.COMPLETED, e2e._errors(third)
    assert _registry(providers)["c.txt"] == (DocStatus.FAILED, 2)
    assert kestrel_reports() == asked


# A tuned report prompt (``custom_prompts``, as run-prompt-tuning writes):
# the cause of the report failures below.
_TUNED = "You write a community analysis for an executive reader."
_PROMPT = "custom_prompts.community_report_system"
_CONTENT_LENGTH = "graph.community_detection.report_generation.content_length"
# The text the fake embedding model refuses for its length, as in
# test_refused_text_units.py.
_OVERSIZED = "oversized-input"


class _Server(FakeOllama):
    """Answers every report, except that a report whose input names
    ``failing`` (every report when it is empty) comes back as output that
    does not parse while the run asks it with ``_TUNED``. Refuses to embed a
    text that holds ``_OVERSIZED``."""

    def __init__(self, failing: str) -> None:
        super().__init__(self._answer, e2e.ANSWER, e2e.DIM)
        self.failing = failing
        self.report_inputs: list[str] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/embed" and any(
            _OVERSIZED in text for text in json.loads(request.content)["input"]
        ):
            too_long = "input length exceeds the context length"
            return httpx.Response(400, json={"error": too_long})
        return super().__call__(request)

    def _answer(self, system: str, human: str) -> str:
        if "knowledge graph extraction expert" in system:
            return stages._extraction(stages._source_text(human), _NAMES)
        if "community analysis" not in system:
            return e2e._respond(system, human)
        with self._lock:
            self.report_inputs.append(human)
        if self.failing in human and _TUNED in system:
            return "Sorry, I cannot help with that."
        return stages._REPORT


def _set(config: Any, path: str, value: object) -> None:
    *parents, leaf = path.split(".")
    node = config
    for name in parents:
        node = getattr(node, name)
    setattr(node, leaf, value)


def _corpus(tmp_path: Path, *names: str) -> Path:
    """A corpus of ``names`` among a.txt (a community of its own), c.txt (the
    community naming Kestrel), u.txt (its extraction does not parse) and
    k.txt (two text units at the chunk size; the second is refused)."""
    texts = {
        "a.txt": "Vendor supplies Buyer and Depot.",
        "c.txt": "Kestrel ships Umbra parts via Harbor.",
        "u.txt": f"{stages._UNREADABLE} Umbra parts.",
        "k.txt": "Kestrel ships Umbra parts via Harbor each week of the year. "
        f"The {_OVERSIZED} manifest lists them.",
    }
    source = tmp_path / "corpus"
    source.mkdir()
    for name in names:
        (source / name).write_text(texts[name], "utf-8")
    return source


@pytest.mark.parametrize(
    ("change", "after"),
    [
        # The cause corrected: retried and indexed.
        ((_PROMPT, None), (DocStatus.PROCESSED, 0)),
        # No report setting changed: still excluded (edit the file or raise
        # indexing.max_document_failures).
        (("indexing.max_failure_rate", 0.5), (DocStatus.FAILED, 2)),
    ],
    ids=["prompt-corrected", "no-report-setting"],
)
def test_a_report_setting_change_retries_a_document_its_reports_excluded(
    tmp_path: Path, change: tuple[str, object], after: tuple[DocStatus, int]
) -> None:
    config = e2e._config(tmp_path / "stores", tmp_path / "viz")
    config.indexing.max_document_failures = 2
    _set(config, _PROMPT, _TUNED)
    server = _Server("Kestrel")
    providers = e2e._providers(config, server, FakeCrossEncoder("r"))
    source = _corpus(tmp_path, "a.txt", "c.txt")
    # One of two reports fails: the commit records c.txt FAILED; after two
    # runs it is excluded.
    for run in (1, 2, 3):
        context = e2e._ingest(config, providers, source, tmp_path / f"run{run}")
        assert context.status is PipelineStageStatus.COMPLETED, e2e._errors(context)
        assert _registry(providers)["c.txt"] == (DocStatus.FAILED, min(run, 2)), run
    asked = len(server.report_inputs)

    _set(config, *change)
    changed = e2e._ingest(config, providers, source, tmp_path / "changed")
    assert changed.status is PipelineStageStatus.COMPLETED, e2e._errors(changed)
    assert _registry(providers)["c.txt"] == after
    # Retried: its report was asked again.
    assert (len(server.report_inputs) > asked) is (after[0] is DocStatus.PROCESSED)


def test_a_corrected_report_setting_retries_the_documents_a_stopped_run_excluded(
    tmp_path: Path,
) -> None:
    # Every report fails: community detection fails and stops the run, which
    # records both documents FAILED itself (record_item_failures).
    config = e2e._config(tmp_path / "stores", tmp_path / "viz")
    config.indexing.max_document_failures = 2
    _set(config, _PROMPT, _TUNED)
    providers = e2e._providers(config, _Server(""), FakeCrossEncoder("r"))
    source = _corpus(tmp_path, "a.txt", "c.txt")
    statuses = []
    for run in (1, 2, 3):
        context = e2e._ingest(config, providers, source, tmp_path / f"run{run}")
        statuses.append(context.status)
        failures = (DocStatus.FAILED, min(run, 2))
        assert _registry(providers) == {"a.txt": failures, "c.txt": failures}, run
    assert statuses == [
        PipelineStageStatus.FAILED,
        PipelineStageStatus.FAILED,
        PipelineStageStatus.COMPLETED,
    ]

    _set(config, _PROMPT, None)
    fixed = e2e._ingest(config, providers, source, tmp_path / "fixed")
    assert fixed.status is PipelineStageStatus.COMPLETED, e2e._errors(fixed)
    processed = (DocStatus.PROCESSED, 0)
    assert _registry(providers) == {"a.txt": processed, "c.txt": processed}


def test_a_report_setting_change_does_not_retry_a_document_a_commit_excluded(
    tmp_path: Path,
) -> None:
    # u.txt's extraction fails and c.txt's report fails in every run; c.txt's
    # extraction keeps a stage from failing on all of its units, so each run
    # commits both failures. The report settings key c.txt's alone.
    config = e2e._config(tmp_path / "stores", tmp_path / "viz")
    config.indexing.max_document_failures = 2
    _set(config, _PROMPT, _TUNED)
    providers = e2e._providers(config, _Server("Kestrel"), FakeCrossEncoder("r"))
    source = _corpus(tmp_path, "a.txt", "c.txt", "u.txt")
    for run in (1, 2, 3):
        context = e2e._ingest(config, providers, source, tmp_path / f"run{run}")
        assert context.status is PipelineStageStatus.COMPLETED, e2e._errors(context)
        registry = _registry(providers)
        failures = (DocStatus.FAILED, min(run, 2))
        assert (registry["c.txt"], registry["u.txt"]) == (failures, failures), run

    _set(config, _CONTENT_LENGTH, "short")
    changed = e2e._ingest(config, providers, source, tmp_path / "changed")
    assert changed.status is PipelineStageStatus.COMPLETED, e2e._errors(changed)
    registry = _registry(providers)
    # The report cause is kept: c.txt is retried and counts from 1 again.
    assert registry["c.txt"] == (DocStatus.FAILED, 1)
    assert registry["u.txt"] == (DocStatus.FAILED, 2)


def test_a_reset_records_the_report_settings_of_a_document_its_reports_failed(
    tmp_path: Path,
) -> None:
    # A reset commits through the indexing stage's rebuild, not index_delta:
    # c.txt's report failed alone, u.txt's extraction failed.
    config = e2e._config(tmp_path / "stores", tmp_path / "viz")
    config.indexing.reset = True
    _set(config, _PROMPT, _TUNED)
    providers = e2e._providers(config, _Server("Kestrel"), FakeCrossEncoder("r"))
    source = _corpus(tmp_path, "a.txt", "c.txt", "u.txt")
    context = e2e._ingest(config, providers, source, tmp_path / "reset")
    assert context.status is PipelineStageStatus.COMPLETED, e2e._errors(context)
    registry = providers.build_doc_status()
    try:
        records = {Path(r.file_path or "").name: r for r in all_records(registry)}
    finally:
        registry.close()
    assert {
        name: (r.status, r.report_settings_fingerprint is not None)
        for name, r in records.items()
    } == {
        "a.txt": (DocStatus.PROCESSED, False),
        "c.txt": (DocStatus.FAILED, True),
        "u.txt": (DocStatus.FAILED, False),
    }


def test_a_failure_of_another_stage_counts_from_1_under_corrected_report_settings(
    tmp_path: Path,
) -> None:
    # Every report fails under the tuned prompt: community detection stops
    # runs 1 and 2 before indexing, and k.txt is FAILED twice by its reports
    # alone. With the prompt corrected, run 3 indexes, and the embedding model
    # refuses a text unit of k.txt for its content (the indexing stage fails):
    # a failure of another stage, under other report settings, counts from 1.
    config = e2e._config(tmp_path / "stores", tmp_path / "viz")
    _set(config, _PROMPT, _TUNED)
    providers = e2e._providers(config, _Server(""), FakeCrossEncoder("r"))
    source = _corpus(tmp_path, "a.txt", "k.txt")
    for run in (1, 2):
        context = e2e._ingest(config, providers, source, tmp_path / f"run{run}")
        assert context.status is PipelineStageStatus.FAILED, run
        assert _registry(providers)["k.txt"] == (DocStatus.FAILED, run), run

    _set(config, _PROMPT, None)
    corrected = e2e._ingest(config, providers, source, tmp_path / "corrected")
    assert corrected.status is PipelineStageStatus.FAILED
    assert _registry(providers)["k.txt"] == (DocStatus.FAILED, 1)
