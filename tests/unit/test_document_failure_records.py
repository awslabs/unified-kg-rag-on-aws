# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""What a document's FAILED record holds, and what counts toward its budget.

A stage that failed on a document's units for an error of their own and
stopped the run records the document FAILED itself
(``incremental.record_item_failures``): one more consecutive failure of the
content, its attempt closed, the run's settings and pipeline id. A resumed
delta is stale only once those failures, at that content and under those
settings, reach ``indexing.max_document_failures``
(``incremental.delta_still_applies``).
"""

from __future__ import annotations

from typing import Any

import pytest

from tests.fixtures.fakes.doc_status import FakeDocStatusStore
from tests.fixtures.incremental_runs import document
from unified_kg_rag.application.ingestion.incremental import (
    IncrementalIndexer,
    delta_still_applies,
    record_item_failures,
    run_failures,
)
from unified_kg_rag.domain.ingestion.delta_detector import (
    compute_content_hash,
    document_doc_id,
)
from unified_kg_rag.domain.models import (
    Config,
    DocStatus,
    DocStatusRecord,
    Document,
    DocumentDelta,
    DocumentLineage,
)
from unified_kg_rag.domain.models.pipeline import PipelineContext
from unified_kg_rag.domain.models.text_unit import TextUnit
from unified_kg_rag.ports.indexer import IndexingStats

pytestmark = pytest.mark.unit


def _context(doc: Document, content_hash: str) -> PipelineContext:
    unit = TextUnit(id="u1", text="t", document_ids=[doc.document_id])
    return PipelineContext.model_construct(
        documents=[doc],
        text_units=[unit],
        translated_units=None,
        incremental_fingerprints={document_doc_id(doc): content_hash},
        incremental_extraction_fingerprint="fp-now",
        pipeline_id="P9",
    )


@pytest.mark.parametrize(
    ("status", "stored_hash", "stored_settings", "failures"),
    [
        (DocStatus.FAILED, "h-new", "fp-now", 3),  # one more failure of this content
        (DocStatus.FAILED, "h-new", None, 3),  # settings unknown: not changed
        (DocStatus.FAILED, "h-new", "fp-old", 1),  # failures at other settings
        (DocStatus.FAILED, "h-old", "fp-now", 1),  # failures of another version
        (DocStatus.PENDING, "h-new", "fp-old", 1),  # not failing before
    ],
)
def test_a_failed_record_counts_consecutive_failures_and_closes_the_attempt(
    status: DocStatus, stored_hash: str, stored_settings: str | None, failures: int
) -> None:
    doc = document("/c/a.txt", [[("Vendor", "Depot", 1)]])
    doc_id = document_doc_id(doc)
    store = FakeDocStatusStore()
    store.put(
        DocStatusRecord(
            doc_id=doc_id,
            content_hash=stored_hash,
            status=status,
            failure_count=2,
            attempt_count=2,
            crash_batch=3,
            attempted_hash="h-new",
            attempt_batch=1,
            extraction_fingerprint=stored_settings,
        )
    )
    context = _context(doc, "h-new")
    returned = record_item_failures(store, context, ["u1"], 3)
    record = store.get(doc_id)
    assert record is not None
    assert (record.status, record.content_hash, record.failure_count) == (
        DocStatus.FAILED,
        "h-new",
        failures,
    )
    assert (
        record.attempt_count,
        record.attempted_hash,
        record.attempt_batch,
        record.crash_batch,
    ) == (0, None, None, 0)
    assert record.extraction_fingerprint == "fp-now"
    assert record.written_by == "P9"
    # The records returned are the ones written (they lacked written_by).
    assert returned == [record]
    assert context.recorded_failed_doc_ids == [doc_id]


def test_the_failure_budget_counts_failures_of_this_content_and_settings_only() -> None:
    doc = document("/c/a.txt", [[("Vendor", "Depot", 1)]])
    doc_id = document_doc_id(doc)
    delta = DocumentDelta(new=[], changed=[doc_id], deleted=[], unchanged=[])

    def applies(**update: Any) -> bool:
        store = FakeDocStatusStore()
        failed = DocStatusRecord(
            doc_id=doc_id,
            content_hash="h-new",
            status=DocStatus.FAILED,
            failure_count=3,
            attempted_hash="h-new",
            extraction_fingerprint="fp",
            written_by="P1",
        )
        store.put(failed.model_copy(update=update))
        return delta_still_applies(
            store, delta, {doc_id: "h-new"}, 3, "fp", None, "P1", 3
        )

    assert not applies()  # at the budget: a new diff skips it
    assert applies(failure_count=2)
    assert applies(content_hash="h-old")  # failed at an older version
    assert applies(status=DocStatus.PENDING)
    assert applies(extraction_fingerprint="fp-other")  # settings changed since


_GRAPH, _CLAIMS = "graph_extraction", "claim_extraction"


@pytest.mark.parametrize(
    ("failed", "own", "expected"),
    [
        # Only claims failed, for an error of their own: indexed without them.
        ({_CLAIMS: ["a1"]}, {_CLAIMS: ["a1"]}, ((), (), ("a",))),
        # A claims outage on one unit: failed, uncounted, as in any stage.
        ({_CLAIMS: ["a1", "a2"]}, {_CLAIMS: ["a1"]}, (("a",), (), ())),
        # The graph failed too: counted for the graph's error alone.
        (
            {_GRAPH: ["a2"], _CLAIMS: ["a1"]},
            {_GRAPH: ["a2"], _CLAIMS: ["a1"]},
            (("a",), ("a",), ()),
        ),
        ({_GRAPH: ["a2"], _CLAIMS: ["a1"]}, {_CLAIMS: ["a1"]}, (("a",), (), ())),
        # Another document's units fail apart.
        (
            {_GRAPH: ["b1"], _CLAIMS: ["a1"]},
            {_GRAPH: ["b1"], _CLAIMS: ["a1"]},
            (("b",), ("b",), ("a",)),
        ),
    ],
)
def test_run_failures_leave_claims_optional(
    failed: dict[str, list[str]],
    own: dict[str, list[str]],
    expected: tuple[tuple[str, ...], ...],
) -> None:
    docs = {
        name: document(f"/c/{name}.txt", [[("Vendor", "Depot", 1)]])
        for name in ("a", "b")
    }
    units = [
        TextUnit(id=f"{name}{i}", text="t", document_ids=[doc.document_id])
        for name, doc in docs.items()
        for i in (1, 2)
    ]
    context = PipelineContext.model_construct(
        documents=list(docs.values()),
        text_units=units,
        translated_units=None,
        failed_text_unit_ids=failed,
        item_failed_text_unit_ids=own,
    )
    ids = {document_doc_id(doc): name for name, doc in docs.items()}
    result = run_failures(context, units)
    assert (
        tuple(
            tuple(sorted(ids[d] for d in group))
            for group in (result.failed, result.counted, result.claims_missing)
        )
        == expected
    )


_GLEANING = "gleaning"


@pytest.mark.parametrize(
    ("failed", "own", "expected"),
    [
        # Only gleaning failed, for an error of the unit's own (output cut
        # off at the cap): indexed with that unit's extraction, counted for
        # none. It counted and recorded the document FAILED.
        ({_GLEANING: ["a1"]}, {_GLEANING: ["a1"]}, ((), (), (), ("a",))),
        # A gleaning outage: failed, uncounted, as in any stage.
        ({_GLEANING: ["a1"]}, {}, (("a",), (), (), ())),
        # The graph failed too: failed and counted for the graph's error.
        (
            {_GRAPH: ["a2"], _GLEANING: ["a1"]},
            {_GRAPH: ["a2"], _GLEANING: ["a1"]},
            (("a",), ("a",), (), ()),
        ),
        # Gleaning and claims of one document failed so: the gleaning's
        # record names it (its retry extracts the claims again too).
        (
            {_GLEANING: ["a1"], _CLAIMS: ["a2"]},
            {_GLEANING: ["a1"], _CLAIMS: ["a2"]},
            ((), (), (), ("a",)),
        ),
        # Another document's units fail apart.
        (
            {_GLEANING: ["a1"], _CLAIMS: ["b1"]},
            {_GLEANING: ["a1"], _CLAIMS: ["b1"]},
            ((), (), ("b",), ("a",)),
        ),
    ],
)
def test_run_failures_leave_gleaning_optional(
    failed: dict[str, list[str]],
    own: dict[str, list[str]],
    expected: tuple[tuple[str, ...], ...],
) -> None:
    docs = {
        name: document(f"/c/{name}.txt", [[("Vendor", "Depot", 1)]])
        for name in ("a", "b")
    }
    units = [
        TextUnit(id=f"{name}{i}", text="t", document_ids=[doc.document_id])
        for name, doc in docs.items()
        for i in (1, 2)
    ]
    context = PipelineContext.model_construct(
        documents=list(docs.values()),
        text_units=units,
        translated_units=None,
        failed_text_unit_ids=failed,
        item_failed_text_unit_ids=own,
    )
    ids = {document_doc_id(doc): name for name, doc in docs.items()}
    result = run_failures(context, units)
    assert (
        tuple(
            tuple(sorted(ids[d] for d in group))
            for group in (
                result.failed,
                result.counted,
                result.claims_missing,
                result.gleaning_missing,
            )
        )
        == expected
    )


@pytest.mark.parametrize("stored", ["current", "before"])
def test_a_gleaning_record_reads_as_one_whichever_text_wrote_it(stored: str) -> None:
    # The text unreleased builds wrote before it ("(and claims)") is read
    # as the current one until 0.5.0: the retry is given up, and the
    # document counts as indexed.
    from unified_kg_rag.application.ingestion import incremental as inc

    info = {"current": inc._GLEANING_MISSING, "before": inc._GLEANING_MISSING_BEFORE}
    existing = DocStatusRecord(
        doc_id="d",
        content_hash="h",
        status=DocStatus.FAILED,
        error_info=info[stored],
    )
    assert inc._same_failure(existing, "h", None, inc._GLEANING_MISSING)
    assert not inc._same_failure(existing, "h", None, inc._CLAIMS_MISSING)
    assert existing.error_info in inc._PARTLY_INDEXED
    assert "(and claims)" not in inc._GLEANING_MISSING


_REPORTS, _TRANSLATION = "community_detection", "translation"


@pytest.mark.parametrize(
    ("outage", "own", "expected"),
    [
        # Only a report failed: the report settings key the failure.
        ({}, {_REPORTS: ["a1"]}, (("a",), ("a",))),
        # Another stage that counts failed it too: the extraction settings.
        ({}, {_REPORTS: ["a1"], _GRAPH: ["a2"]}, (("a",), ())),
        ({}, {_REPORTS: ["a1"], _TRANSLATION: ["a2"]}, (("a",), ())),
        # Claims are optional and count for none.
        ({}, {_REPORTS: ["a1"], _CLAIMS: ["a2"]}, (("a",), ("a",))),
        # Another document's report failed apart.
        ({}, {_REPORTS: ["b1"], _GRAPH: ["a1"]}, (("a", "b"), ("b",))),
        # An outage of another stage beside a report's own failure: only the
        # report counted, so the report settings key it.
        ({_GRAPH: ["a2"]}, {_REPORTS: ["a1"]}, (("a",), ("a",))),
    ],
)
def test_run_failures_name_the_documents_only_their_reports_failed(
    outage: dict[str, list[str]],
    own: dict[str, list[str]],
    expected: tuple[tuple[str, ...], ...],
) -> None:
    docs = {
        name: document(f"/c/{name}.txt", [[("Vendor", "Depot", 1)]])
        for name in ("a", "b")
    }
    units = [
        TextUnit(id=f"{name}{i}", text="t", document_ids=[doc.document_id])
        for name, doc in docs.items()
        for i in (1, 2)
    ]
    context = PipelineContext.model_construct(
        documents=list(docs.values()),
        text_units=units,
        translated_units=None,
        # A stage's failed units: those failed for an error of their own,
        # and those of an ``outage``.
        failed_text_unit_ids={
            name: own.get(name, []) + outage.get(name, [])
            for name in own.keys() | outage.keys()
        },
        item_failed_text_unit_ids=own,
    )
    ids = {document_doc_id(doc): name for name, doc in docs.items()}
    result = run_failures(context, units)
    assert (
        tuple(sorted(ids[d] for d in result.counted)),
        tuple(sorted(ids[d] for d in result.reports_only)),
    ) == expected


def _stopped(
    names: str,
    own: dict[str, list[str]],
    failed: dict[str, list[str]],
    stage: str,
    stored: dict[str, tuple[int, str | None]],
) -> dict[str, DocStatusRecord]:
    """The records of the documents ``names`` (units <name>1, <name>2) after
    a run at the report settings r-now that ``stage`` stopped
    (``record_item_failures``): ``own`` (stage -> units) failed for an error
    of their own, ``failed`` for any. Before it, a document of ``stored`` was
    FAILED (count, report settings), the others PROCESSED."""
    docs = {
        name: document(f"/c/{name}.txt", [[("Vendor", "Depot", 1)]]) for name in names
    }
    ids = {name: document_doc_id(doc) for name, doc in docs.items()}
    hashes = {name: compute_content_hash(doc) for name, doc in docs.items()}
    context = PipelineContext.model_construct(
        documents=list(docs.values()),
        text_units=[
            TextUnit(id=f"{name}{i}", text="t", document_ids=[doc.document_id])
            for name, doc in docs.items()
            for i in (1, 2)
        ],
        translated_units=None,
        failed_text_unit_ids=failed,
        item_failed_text_unit_ids=own,
        incremental_fingerprints={ids[name]: hashes[name] for name in names},
        incremental_extraction_fingerprint="fp-now",
        pipeline_id="P9",
    )
    store = FakeDocStatusStore()
    for name in names:
        count, report_settings = stored.get(name, (0, None))
        store.put(
            DocStatusRecord(
                doc_id=ids[name],
                content_hash=hashes[name],
                status=DocStatus.FAILED if name in stored else DocStatus.PROCESSED,
                failure_count=count,
                extraction_fingerprint="fp-now",
                report_settings_fingerprint=report_settings,
            )
        )
    record_item_failures(
        store,
        context,
        own[stage],
        3,
        retried_unit_ids=failed[stage],
        report_settings_fingerprint="r-now",
        stage_name=stage,
    )
    records = {name: store.get(ids[name]) for name in names}
    return {name: r for name, r in records.items() if r is not None}


@pytest.mark.parametrize(
    ("own", "stage"),
    [
        ({_GRAPH: ["a1"]}, _GRAPH),
        # Community detection stops it, but graph extraction failed it too.
        ({_REPORTS: ["a1"], _GRAPH: ["a2"]}, _REPORTS),
        # A run resumed after community detection still holds that stage's
        # restored failures when claim extraction stops it.
        ({_REPORTS: ["a1"], _CLAIMS: ["a1"]}, _CLAIMS),
    ],
)
def test_a_stop_without_a_report_only_failure_records_no_report_settings(
    own: dict[str, list[str]], stage: str, caplog: pytest.LogCaptureFixture
) -> None:
    # Failed twice at the run's report settings: counted on.
    with caplog.at_level("WARNING"):
        record = _stopped("a", own, own, stage, {"a": (2, "r-now")})["a"]
    assert (record.failure_count, record.report_settings_fingerprint) == (3, None)
    # The WARNING of such a stop keeps its text.
    assert (
        "Recorded 1 documents FAILED for extraction errors a retry does not fix "
        "(a document is skipped once it failed indexing.max_document_failures=3 "
        "consecutive runs, until its content or the extraction settings change): "
    ) in caplog.text


def test_a_report_stop_names_the_report_settings_when_one_record_holds_them(
    caplog: pytest.LogCaptureFixture,
) -> None:
    # The diff retried a, b and c after the report settings moved from r-old.
    # Community detection fails the reports of a and b and stops the run;
    # graph extraction failed b too: both count from 1 again. c, excluded by
    # its reports at r-old, failed for none of its own (the failed stage
    # marks each unit failed): it keeps its count and their settings.
    own = {_REPORTS: ["a1", "b1"], _GRAPH: ["b2"]}
    failed = {**own, _REPORTS: ["a1", "b1", "c1"]}
    with caplog.at_level("WARNING"):
        records = _stopped(
            "abc",
            own,
            failed,
            _REPORTS,
            {"a": (2, "r-old"), "b": (2, "r-old"), "c": (3, "r-old")},
        )
    assert {
        name: (r.failure_count, r.retry_count, r.report_settings_fingerprint)
        for name, r in records.items()
    } == {"a": (1, 0, "r-now"), "b": (1, 0, None), "c": (3, 1, "r-old")}
    # The WARNING names both kinds of settings.
    assert (
        "the settings of the stage that failed it (the extraction settings or, "
        "if only its community reports failed, the report settings: "
    ) in caplog.text


class _Manager:
    def __init__(self) -> None:
        self.config = Config()


def test_a_commit_keys_only_a_report_failure_alone_by_the_report_settings() -> None:
    # Each document failed twice before this commit: a and d by their
    # community reports alone, at the report settings r-old; b and c by
    # another stage (no report settings). The commit, at r-now, counts a
    # failure of each: a's reports alone fail it; b's and d's graph
    # extraction fails too; c's reports alone fail it, and the embedding
    # model refuses a text unit of c for its content.
    stored = {"a": "r-old", "b": None, "c": None, "d": "r-old"}
    store = FakeDocStatusStore()
    fingerprints = {name: f"h-{name}" for name in stored}
    store.put_many(
        [
            DocStatusRecord(
                doc_id=name,
                content_hash=fingerprints[name],
                status=DocStatus.FAILED,
                failure_count=2,
                extraction_fingerprint="fp",
                report_settings_fingerprint=report_settings,
            )
            for name, report_settings in stored.items()
        ]
    )
    units = IndexingStats(total_items=10)
    units.add_success(9)
    units.add_error("input too long", 1, ids=["t-c"])
    units.rejected_ids.append("t-c")
    indexer = IncrementalIndexer(
        store,
        _Manager(),  # type: ignore[arg-type]
        extraction_fingerprint="fp",
        report_settings_fingerprint="r-now",
    )
    indexer.record(
        [DocumentLineage(doc_id=name, text_unit_ids=[f"t-{name}"]) for name in stored],
        fingerprints,
        {"vector_text_units": units},
        list(stored),
        {"t-c": {"c"}},
        counted_failed_doc_ids=list(stored),
        reports_only_doc_ids=["a", "c"],
    )
    records = {name: store.get(name) for name in stored}
    assert {
        name: (r.status, r.failure_count, r.report_settings_fingerprint)
        for name, r in records.items()
        if r is not None
    } == {
        # The failures at r-old start over; a records the run's settings.
        "a": (DocStatus.FAILED, 1, "r-now"),
        "d": (DocStatus.FAILED, 1, None),
        # No report settings stored: counted on, and none recorded.
        "b": (DocStatus.FAILED, 3, None),
        "c": (DocStatus.FAILED, 3, None),
    }


@pytest.mark.parametrize(
    ("stored", "failures"), [("r-old", 1), (None, 3), ("r-now", 3)]
)
def test_a_refused_text_unit_over_the_rate_counts_at_the_run_report_settings(
    stored: str | None, failures: int
) -> None:
    # The embedding model refuses the only text unit of a, so the commit
    # fails the failure-rate gate and records a FAILED alone: counted on
    # unless its stored failures were at other report settings.
    store = FakeDocStatusStore()
    store.put(
        DocStatusRecord(
            doc_id="a",
            content_hash="h-a",
            status=DocStatus.FAILED,
            failure_count=2,
            extraction_fingerprint="fp",
            report_settings_fingerprint=stored,
        )
    )
    indexer = IncrementalIndexer(
        store,
        _Manager(),  # type: ignore[arg-type]
        extraction_fingerprint="fp",
        report_settings_fingerprint="r-now",
    )
    lineages = [DocumentLineage(doc_id="a", text_unit_ids=["t-a"])]
    indexer.write_ahead(DocumentDelta(changed=["a"]), lineages)
    units = IndexingStats(total_items=1)
    units.add_error("input too long", 1, ids=["t-a"])
    units.rejected_ids.append("t-a")
    assert not indexer.record(lineages, {"a": "h-a"}, {"vector_text_units": units})
    record = store.get("a")
    assert record is not None and record.status is DocStatus.FAILED
    assert (record.failure_count, record.report_settings_fingerprint) == (
        failures,
        None,
    )
