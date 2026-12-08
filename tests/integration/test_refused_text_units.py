# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""A text unit the embedding model refuses for its own input (too long).

Written again unchanged it is refused again, so the failure is its
document's own: it counts toward ``indexing.max_document_failures`` like an
extraction's, and the document stops being retried once it reaches it,
whether the commit was recorded (under the failure rate) or failed the
indexing stage's gate (a delta of the document alone). An outage, or a
refusal of every text and of a known-good one (the model or a setting),
counts for none.
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest

from tests.fixtures.doc_status_records import all_records
from tests.fixtures.fakes.model_servers import FakeOllama
from tests.integration import test_embedded_e2e as e2e
from unified_kg_rag.application.cli.run_ingestion_pipeline import (
    IngestionPipelineRunner,
)
from unified_kg_rag.domain.models import Config, DocStatus, PipelineStageStatus

pytestmark = pytest.mark.integration

# The text the fake embedding model refuses, as Titan refuses an input over
# its 8,192 tokens; no entity or relationship text of the fake extraction
# carries it.
_OVERSIZED = "oversized-input"
_FILES = {
    "d0.txt": "Vendor and Buyer trade goods.",
    "d1.txt": "Depot and Carrier trade parts.",
}
# Two text units at the e2e chunk size (60 characters): one embeds, one is
# refused.
_FAILING = "Vendor ships crates to the harbour every week of the year. " + (
    f"The {_OVERSIZED} manifest lists them."
)
_TOO_LONG = "input length exceeds the context length"


def _runs(
    tmp: Path,
    status: int,
    *,
    message: str = _TOO_LONG,
    refuse_all: bool = False,
    max_failure_rate: float | None = None,
    beside: bool = False,
) -> list[tuple[str, tuple[str, int], int, int | None]]:
    """Index d0, d1; add fz.txt, whose text unit carrying ``_OVERSIZED``
    the embedding model answers with ``status`` and ``message`` (every
    text of the call and the known-good one too: ``refuse_all``); run four
    times. ``beside``: d2 is added with fz, a document that indexes.
    Each run's (status, fz's record (status, failure count), the JSON
    result's failed_documents, its exit_code)."""
    config = e2e._config(tmp / "stores", tmp / "viz")
    config.indexing.max_document_failures = 2
    if max_failure_rate is not None:
        config.indexing.max_failure_rate = max_failure_rate
    config.processing.document_parsing.source_scope = "refused-corpus"
    server = FakeOllama(e2e._respond, "x", e2e.DIM)
    refusing = {"on": False}

    def transport(request: httpx.Request) -> httpx.Response:
        if refusing["on"] and request.url.path == "/api/embed":
            inputs = json.loads(request.content)["input"]
            inputs = inputs if isinstance(inputs, list) else [inputs]
            if refuse_all or any(_OVERSIZED in text for text in inputs):
                return httpx.Response(status, json={"error": message})
        return server(request)

    providers = e2e._providers(
        config, transport, e2e.FakeCrossEncoder("r")  # type: ignore[arg-type]
    )
    source = tmp / "corpus"
    source.mkdir(parents=True)
    for name, text in _FILES.items():
        (source / name).write_text(text)
    e2e._ingest(config, providers, source, tmp / "seed")
    refusing["on"] = True
    (source / "fz.txt").write_text(_FAILING)
    if beside:
        (source / "d2.txt").write_text("Carrier and Buyer trade parts.")
    runner = IngestionPipelineRunner.__new__(IngestionPipelineRunner)
    runner.config = Config()
    runner.args = argparse.Namespace(max_failure_rate=None)
    runner.pipeline = SimpleNamespace(executed_stages=frozenset())  # type: ignore[assignment]
    seen = []
    for run in range(4):
        cache = tmp / f"run{run}"
        if cache.exists():
            shutil.rmtree(cache)
        context = e2e._ingest(config, providers, source, cache)
        fz = {r.file_path: r for r in all_records(providers.build_doc_status())}[
            "fz.txt"
        ]
        result = runner._json_result(context)
        seen.append(
            (
                context.status.value,
                (fz.status.value, fz.failure_count),
                result["failed_documents"],
                result.get("exit_code"),
            )
        )
    return seen


def test_a_refused_text_unit_counts_and_a_lone_retry_stops_at_the_budget(
    tmp_path: Path,
) -> None:
    # The delta is fz alone: one of its two text units refused is over the
    # failure rate, so the indexing stage fails and records no document.
    # Uncounted, fz was indexed again, refused again and failed the stage
    # on every run; counted, it is excluded once it reaches the budget and
    # the runs complete.
    seen = _runs(tmp_path, 400)
    failed, done = PipelineStageStatus.FAILED.value, PipelineStageStatus.COMPLETED.value
    assert seen == [
        (failed, (DocStatus.FAILED.value, 1), 1, 1),
        (failed, (DocStatus.FAILED.value, 2), 1, 1),
        (done, (DocStatus.FAILED.value, 2), 0, None),
        (done, (DocStatus.FAILED.value, 2), 0, None),
    ], seen


def test_a_refused_text_unit_under_the_rate_is_a_counted_failed_document(
    tmp_path: Path,
) -> None:
    # Under the failure rate the commit is recorded: fz FAILED and counted,
    # the run completes and reports it in failed_documents (exit 0).
    seen = _runs(tmp_path, 400, max_failure_rate=0.5, beside=True)
    done = PipelineStageStatus.COMPLETED.value
    assert seen == [
        (done, (DocStatus.FAILED.value, 1), 1, None),
        (done, (DocStatus.FAILED.value, 2), 1, None),
        (done, (DocStatus.FAILED.value, 2), 0, None),
        (done, (DocStatus.FAILED.value, 2), 0, None),
    ], seen


@pytest.mark.parametrize(
    ("status", "refuse_all"),
    [
        # The model is down: says nothing of the text.
        (503, False),
        # Every text and a known-good one refused: the model or a setting.
        (400, True),
    ],
    ids=["outage", "every-text-and-known-good"],
)
def test_an_outage_or_a_refusal_of_everything_counts_no_failure(
    tmp_path: Path, status: int, refuse_all: bool
) -> None:
    seen = _runs(tmp_path, status, refuse_all=refuse_all)
    assert {record[1] for _, record, _, _ in seen} == {0}, seen
