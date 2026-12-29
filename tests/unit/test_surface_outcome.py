# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""What an answer was given without reaches every surface the same way.

Regression (rv8): the degradation ledger (``metadata["degraded"]``) never
reached the surfaces: ``AnswerView`` had no field for it, the console and
the MCP tools read ``error_class`` from the metadata themselves and showed
no partial answer, and ``run-rag`` printed it only in its verbose metrics
dump. ``citations_unresolved`` was ``True``, a second channel beside the
ledger. Now ``AnswerView`` (``QueryOutcome``) carries ``degraded``,
``degraded_error``, ``citations_unresolved`` and ``error_class``, and the
three surfaces map them.
"""

from __future__ import annotations

import io
import json
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest
from rich.console import Console

from unified_kg_rag.application.cli import mcp_tools, run_rag_chain
from unified_kg_rag.application.cli.console.ask import AskService
from unified_kg_rag.application.cli.mcp_tools import KnowledgeGraphTools
from unified_kg_rag.application.config import env_var
from unified_kg_rag.application.presentation.answer_view import (
    AnswerView,
    QueryOutcome,
)
from unified_kg_rag.application.retrieval.rag_chain import (
    DEFAULT_ERROR_MESSAGE,
    ProcessedQuery,
    RAGInput,
    RAGOutput,
    SearchOutput,
)
from unified_kg_rag.domain.models import (
    Citation,
    CitedDocument,
    Config,
    RetrievalResult,
    SearchQuery,
    SearchResult,
    Source,
)
from unified_kg_rag.domain.retrieval.abstention import (
    ABSTENTION_REASONS,
    QUERY_LIMIT_SETTINGS,
    abstention_text,
)
from unified_kg_rag.domain.retrieval.degradation import (
    DegradationLedger,
    DegradationStep,
)

pytestmark = pytest.mark.unit

_KEY_POINT = RetrievalResult(
    content="Vendor is the main supplier of 구매자.",
    score=0.8,
    source="synthesized_global_1",
    retriever_type="general",
    metadata={"synthesized": True, "key_point_rank": 1},
)


def _degraded() -> dict[str, Any]:
    ledger = DegradationLedger()
    ledger.record(DegradationStep.GLOBAL_MAP, "1/3 reports unrated", "Throttling")
    ledger.record(DegradationStep.TRANSLATION, "searched untranslated", "Timeout")
    ledger.record_unresolved(
        DegradationStep.CITATION_LINEAGE,
        "graph citations name no document",
        "RuntimeError",
    )
    return ledger.metadata()


def _output(metadata: dict[str, Any], *, error: str | None = None) -> RAGOutput:
    passage = Source(
        content="Vendor ships parts to 구매자.",
        source="tu-1",
        score=0.9,
        metadata={
            "section_type": "text",
            "id": "tu-1",
            "attributes": {
                "file_name": "계약서.txt",
                "relative_path": "법무/계약서.txt",
            },
        },
    )
    return RAGOutput(
        answer=DEFAULT_ERROR_MESSAGE if error else "Vendor supplies 구매자 [1][2].",
        sources=[] if error else [passage],
        search_results=SearchResult(
            query=SearchQuery(query="q"),
            results=[] if error else [_KEY_POINT],
            total_results=0 if error else 1,
            search_strategy="global",
            processing_time=0.1,
            metadata={"error": error} if error else {},
        ),
        citations=(
            []
            if error
            else [
                Citation(
                    marker=1,
                    cited=True,
                    section_type="general",
                    source_id=_KEY_POINT.source,
                    documents=[
                        CitedDocument(
                            document_id="d1",
                            file_name="계약서.txt",
                            text_unit_ids=["tu-1"],
                        )
                    ],
                ),
                Citation(
                    marker=2,
                    cited=True,
                    section_type="text",
                    source_id="tu-1",
                    file_name="계약서.txt",
                    title="계약서.txt",
                ),
            ]
        ),
        conversation_id=None,
        processed_query=ProcessedQuery(original_query="q", final_query="q"),
        metadata={"search_strategy": "global", **metadata},
    )


def _error(error_class: str) -> RAGOutput:
    return _output(
        {"error": True, "error_type": "SomeError", "error_class": error_class},
        error="it failed",
    )


# Each surface's (degraded steps, unresolved steps, error class).
Reported = tuple[list[str], list[str], str | None]


async def _run_rag(output: RAGOutput) -> Reported:
    runner = object.__new__(run_rag_chain.RAGChainRunner)
    runner.args = run_rag_chain.CommandLineInterface._setup_arguments().parse_args(
        ["-q", "hi", "--output-format", "json"]
    )
    runner.metrics_sink = MagicMock()
    runner.rag_chain = MagicMock()
    runner.rag_chain.ainvoke = AsyncMock(return_value=output)
    document = runner._json_document(await runner._run_query(RAGInput(query="hi")))
    printed = json.loads(json.dumps(document, default=str))
    return (
        [d["step"] for d in printed["degraded"]],
        [d["step"] for d in printed["citations_unresolved"]],
        printed["error_class"],
    )


def _chain(output: RAGOutput) -> Any:
    """A chain that answers with ``output``, for the MCP tools."""

    class Chain:
        config = Config()

        async def ainvoke(self, rag_input: RAGInput) -> RAGOutput:
            return output

    return Chain()


async def _mcp(output: RAGOutput) -> Reported:
    tools = KnowledgeGraphTools(_chain(output))
    try:
        result = await tools.answer("hi")
    except mcp_tools._AbsorbedQueryError as e:
        # The error answer is raised, with its class.
        return [], [], e.error_class.value
    return (
        [d.step for d in result.degraded],
        [d.step for d in result.citations_unresolved],
        None,
    )


async def _console(output: RAGOutput) -> Reported:
    result = AskService._result(output, Config(), 0.1)
    json.dumps(result)  # the event the page reads
    return (
        [d["step"] for d in result["degraded"]],
        [d["step"] for d in result["citations_unresolved"]],
        result["error_kind"],
    )


_SURFACES = {"run-rag": _run_rag, "mcp": _mcp, "console": _console}


@pytest.mark.parametrize("surface", sorted(_SURFACES))
@pytest.mark.parametrize(
    ("output", "expected"),
    [
        (
            _output(_degraded()),
            (["global_map", "translation"], ["citation_lineage"], None),
        ),
        (_output({}), ([], [], None)),
        (_error("timeout"), ([], [], "timeout")),
        (_error("model_unreachable"), ([], [], "model_unreachable")),
        (_error("not_a_class"), ([], [], "failure")),
    ],
    ids=["degraded", "clean", "timeout", "model_unreachable", "unknown_class"],
)
async def test_every_surface_reports_the_same_degraded_steps_and_error_class(
    surface: str, output: RAGOutput, expected: Reported
) -> None:
    assert await _SURFACES[surface](output) == expected
    view = AnswerView.from_output(output)
    assert (
        [d.step for d in view.degraded],
        [d.step for d in view.citations_unresolved],
        view.error_class,
    ) == expected


@pytest.mark.parametrize("uncovered", [0, 3])
async def test_every_surface_says_what_no_community_report_covers(
    uncovered: int,
) -> None:
    # Global search answers from the reports: an answer from it said nothing
    # of the notes no report covers, and that nothing else was in the corpus.
    output = _output({})
    if uncovered:
        output.search_results.metadata["uncovered_text_units"] = uncovered
    view = AnswerView.from_output(output)
    assert view.outcome_fields()["uncovered_text_units"] == uncovered
    assert (await KnowledgeGraphTools(_chain(output)).answer("hi")).model_dump()[
        "uncovered_text_units"
    ] == uncovered
    lines = run_rag_chain._outcome_lines(view)
    assert len(lines) == bool(uncovered)
    if uncovered:
        assert "do not cover 3 text unit(s)" in lines[0]
        assert "the mix and local strategies search those too" in lines[0]
    # Not a partial answer: no step of it failed.
    assert not view.partial


def test_the_view_reads_the_ledger_once() -> None:
    view = AnswerView.from_output(_output(_degraded()))
    assert view.partial and view.degraded_error == "Throttling"
    assert view.citations_unresolved[0].error_type == "RuntimeError"
    assert not AnswerView.from_output(_error("timeout")).partial


def _runner() -> Any:
    """The ``run-rag -q hi`` runner, its chain a mock."""
    runner = object.__new__(run_rag_chain.RAGChainRunner)
    runner.args = run_rag_chain.CommandLineInterface._setup_arguments().parse_args(
        ["-q", "hi"]
    )
    runner.metrics_sink = MagicMock()
    runner.rag_chain = MagicMock()
    return runner


async def _document(output: RAGOutput | SearchOutput) -> dict[str, Any]:
    """The JSON document ``run-rag`` prints of a chain's ``output``."""
    runner = _runner()
    runner.rag_chain.ainvoke = AsyncMock(return_value=output)
    document: dict[str, Any] = await runner._run_query(RAGInput(query="hi"))
    return document


def _printed(
    document: dict[str, Any], *, verbose: bool = False, plain: bool = False
) -> str:
    out = io.StringIO()
    original = run_rag_chain.console
    run_rag_chain.console = Console(file=out, width=300, color_system=None)
    try:
        run_rag_chain.RAGChainRunner._print_result(
            document, verbose=verbose, plain=plain
        )
    finally:
        run_rag_chain.console = original
    return out.getvalue()


async def test_run_rag_says_a_decline_at_its_limits_and_the_steps_skipped() -> None:
    """The text output printed the generic "could not find" answer and a
    "Partial answer" line, never that it declined at its limits, and told
    no skipped step from a failed one, as the console does (rv42)."""
    ledger = DegradationLedger()
    ledger.record(
        DegradationStep.CONTEXT_OPTIMIZATION,
        "query_limit: the input-token limit leaves the answer no context",
        None,
    )
    ledger.record(DegradationStep.TRANSLATION, "searched untranslated", "Timeout")
    metadata = {
        **ledger.metadata(),
        "abstained": True,
        "abstention_reason": "query_limit",
    }
    runner = object.__new__(run_rag_chain.RAGChainRunner)
    runner.args = run_rag_chain.CommandLineInterface._setup_arguments().parse_args(
        ["-q", "hi"]
    )
    runner.metrics_sink = MagicMock()
    runner.rag_chain = MagicMock()
    runner.rag_chain.ainvoke = AsyncMock(return_value=_output(metadata))
    text = _printed(await runner._run_query(RAGInput(query="hi")))
    # The settings a CLI user sets, not the Python API's RAGInput.limits (rv43).
    assert (
        "Declined: the query's limits (search.query_max_model_calls or "
        "UKR__SEARCH__QUERY_MAX_MODEL_CALLS, search.query_max_input_tokens or "
        "UKR__SEARCH__QUERY_MAX_INPUT_TOKENS)"
    ) in " ".join(text.split())
    assert "RAGInput" not in text
    assert (
        "Skipped to stay within the query's limits: context_optimization (the "
        "input-token limit leaves the answer no context)" in text
    )
    assert (
        "Partial answer: given without steps that failed: translation "
        "(searched untranslated)" in text
    )
    (failed,) = [line for line in text.splitlines() if "steps that failed" in line]
    assert "context_optimization" not in failed


@pytest.mark.parametrize("plain", [False, True])
async def test_run_rag_says_a_content_filtered_answer_was_declined_by_the_filter(
    plain: bool, capsys: pytest.CaptureFixture[str]
) -> None:
    """A filtered answer printed only the fixed "I could not find
    relevant information" decline, which says the data holds no answer;
    only a WARNING on stderr named the filter."""
    metadata = {"abstained": True, "abstention_reason": "content_filtered"}
    runner = object.__new__(run_rag_chain.RAGChainRunner)
    runner.args = run_rag_chain.CommandLineInterface._setup_arguments().parse_args(
        ["-q", "hi"]
    )
    runner.metrics_sink = MagicMock()
    runner.rag_chain = MagicMock()
    runner.rag_chain.ainvoke = AsyncMock(return_value=_output(metadata))
    document = await runner._run_query(RAGInput(query="hi"))
    if plain:
        out = io.StringIO()
        original = run_rag_chain.console
        run_rag_chain.console = Console(file=out, width=300, color_system=None)
        try:
            run_rag_chain.RAGChainRunner._print_plain_result(document)
        finally:
            run_rag_chain.console = original
        text = out.getvalue()
        assert "content filter" not in capsys.readouterr().out  # stdout: the answer
    else:
        text = _printed(document)
    assert (
        "Declined: the model provider's content filter (or guardrail) stopped "
        "this answer" in " ".join(text.split())
    )
    assert "query's limits" not in text
    # An answer declined for another reason says nothing of the filter.
    metadata["abstention_reason"] = "no_context"
    runner.rag_chain.ainvoke = AsyncMock(return_value=_output(metadata))
    assert "content filter" not in _printed(
        await runner._run_query(RAGInput(query="hi"))
    )


async def test_run_rag_prints_a_partial_answer_and_its_written_sections() -> None:
    runner = object.__new__(run_rag_chain.RAGChainRunner)
    runner.args = run_rag_chain.CommandLineInterface._setup_arguments().parse_args(
        ["-q", "hi"]
    )
    runner.metrics_sink = MagicMock()
    runner.rag_chain = MagicMock()
    runner.rag_chain.ainvoke = AsyncMock(return_value=_output(_degraded()))
    document = await runner._run_query(RAGInput(query="hi"))
    text = _printed(document)
    assert (
        "Partial answer: given without steps that failed: global_map (1/3 "
        "reports unrated); "
        "translation (searched untranslated)" in text
    )
    assert "Some citations name no document: citation_lineage failed" in text
    # Regression (rv8): a passage's citation named its file twice.
    assert "[2] 계약서.txt" in text and "[2] 계약서.txt -" not in text
    # A key point names the document its citation resolved.
    assert "[1] 계약서.txt - general" in text
    # Regression (rv8): the text output never showed the model-written
    # sections the answer cites; the JSON had none either.
    verbose = _printed(document, verbose=True)
    assert "Written Sections (1)" in verbose
    assert "[key_point] synthesized_global_1" in verbose
    assert document["written"][0]["kind"] == "key_point"
    assert document["written"][0]["documents"] == ["계약서.txt"]


def _unresolved(output: RAGOutput) -> RAGOutput:
    """``output``, given after the read behind its reports' documents failed."""
    ledger = DegradationLedger()
    ledger.record_unresolved(DegradationStep.FINDINGS_LINEAGE, "text units", "Timeout")
    output.metadata.update(ledger.metadata())
    return output


@pytest.mark.parametrize("plain", [False, True], ids=["terminal", "piped"])
@pytest.mark.parametrize(
    ("answer", "said"),
    [("Vendor supplies 구매자 [1].", True), ("Vendor supplies 구매자.", False)],
    ids=["cites", "cites-nothing"],
)
async def test_run_rag_says_citations_name_no_document_of_an_answer_that_cites(
    answer: str, said: bool, plain: bool, capsys: pytest.CaptureFixture[str]
) -> None:
    # A global answer cites nothing by default: "Some citations name no
    # document" spoke of citations the reader could not find.
    output = _unresolved(_output({}))
    output.answer = answer
    for citation in output.citations:
        citation.cited = f"[{citation.marker}]" in answer
    printed = _printed(await _document(output), plain=plain)
    assert ("Some citations name no document: findings_lineage failed" in printed) == (
        said
    )
    assert "Some citations" not in capsys.readouterr().out  # stdout: the answer


async def test_run_rag_says_nothing_of_citations_for_a_search() -> None:
    answered = _unresolved(_output({}))
    search = SearchOutput(
        search_results=answered.search_results,
        processed_query=answered.processed_query,
        metadata=answered.metadata,
    )
    printed = _printed(await _document(search))
    assert "Search Results (1)" in printed and "Some citations" not in printed


async def test_run_rag_says_a_global_map_kept_nothing_of_the_reports_it_read() -> None:
    # It said "retrieval found no context for this question, so no model was
    # asked to answer it" after nine model calls had read 83 reports.
    printed = _printed(
        await _document(
            _output({"abstained": True, "abstention_reason": "no_relevant_report"})
        )
    )
    assert (
        "Declined: the model read the community reports selected for this "
        "question and found nothing in them that answers it; another strategy "
        "reads the documents themselves"
    ) in printed
    assert "no model was asked" not in printed


async def test_run_rag_names_the_map_step_that_failed_on_every_call() -> None:
    # It printed "LanguageModelError from TimeoutError: The call failed with
    # an unexpected error (a store or model error)": no step, no count.
    from tests.unit.test_global_search_map_reduce import (
        _communities,
        _DeniedMapChain,
        _strategy,
    )

    strategy = _strategy(ignore_errors=False, map_batch_size=2)
    strategy.map_rater = _DeniedMapChain(TimeoutError("the prompt's own text"))

    async def mapped(_asked: RAGInput) -> Any:
        return await strategy._apply_map_reduce(_communities(5), SearchQuery(query="q"))

    runner = _runner()
    runner.rag_chain.ainvoke = mapped
    document = await runner._run_query(RAGInput(query="hi"))
    assert document["success"] is False and document["exit_code"] == 1
    assert (
        "Error: Global search's map step failed: none of its model calls (3, over "
        "5 community reports) gave a usable answer: TimeoutError"
    ) in " ".join(_printed(document).split())
    assert "own text" not in json.dumps(document)


def test_the_console_shows_a_written_section_as_a_source() -> None:
    result = AskService._result(_output({}), Config(), 0.1)
    by_rank = {s["rank"]: s for s in result["sources"]}
    assert [s["kind"] for s in result["sources"]] == ["text", "key_point"]
    written = by_rank[2]
    assert written["synthesized"] and written["documents"] == ["계약서.txt"]
    assert written["excerpt"].startswith("Vendor is the main supplier")
    # Regression (rv8): the cited key point named no source to open.
    ranks = {c["marker"]: c["source_rank"] for c in result["citations"]}
    assert ranks == {1: 2, 2: 1}
    assert by_rank[1]["synthesized"] is False


def test_an_empty_query_is_a_usage_error(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    # Regression (rv8): "   " ran the chain and ended in a traceback, exit 1.
    for query in ("", "   ", "　"):
        monkeypatch.setattr("sys.argv", ["run-rag", "-q", query])
        with pytest.raises(SystemExit) as exited:
            run_rag_chain.CommandLineInterface().parse_args()
        assert exited.value.code == 2
        assert "--query: The query is empty." in capsys.readouterr().err


def test_a_surface_builds_its_query_as_an_invalid_argument() -> None:
    from unified_kg_rag.shared.exceptions import (
        ErrorClass,
        InvalidArgumentError,
        classify,
    )

    with pytest.raises(InvalidArgumentError) as refused:
        RAGInput.checked(query=" \n ")
    assert classify(refused.value) is ErrorClass.INVALID_ARGUMENT
    assert str(refused.value) == "query: The query is empty."
    assert RAGInput.checked(query=" 공급사는? ").query == "공급사는?"


def test_the_outcome_carries_the_error_answers_type_and_message() -> None:
    # Regression (rv9 guards LM4): the MCP tools and run-rag read the error
    # message and type from the metadata themselves; the outcome carries
    # them, for a search without an answer too.
    output = SearchOutput(
        search_results=SearchResult(
            query=SearchQuery(query="q"),
            results=[],
            total_results=0,
            search_strategy="local",
            processing_time=0.0,
            metadata={"error": "No indices found for 'tenant-b'"},
        ),
        processed_query=ProcessedQuery(original_query="q", final_query="q"),
        metadata={"error": True, "error_type": "IndexNotFoundError"},
    )
    outcome = QueryOutcome.of_output(output)
    assert (outcome.error_type, outcome.error_message) == (
        "IndexNotFoundError",
        "No indices found for 'tenant-b'",
    )
    # A surface's JSON document reports its failure fields itself.
    assert "error_message" not in outcome.outcome_fields()
    # No error answer: no message, whatever the search metadata holds.
    output.metadata = {}
    assert QueryOutcome.of_output(output).error_message is None


def test_an_answer_without_an_error_reports_no_error_type() -> None:
    # Low (rv10 query): error_type was read without the error flag.
    outcome = QueryOutcome.of({"error_type": "ValueError"})
    assert outcome.error_type is None
    assert QueryOutcome.of({"error": True, "error_type": "ValueError"}).error_type == (
        "ValueError"
    )


@pytest.mark.parametrize("reason", sorted(ABSTENTION_REASONS))
async def test_run_rag_explains_every_abstention_reason(reason: str) -> None:
    # The text output explained only query_limit and
    # content_filtered of the six reasons; the console all six.
    metadata = {"abstained": True, "abstention_reason": reason}
    runner = object.__new__(run_rag_chain.RAGChainRunner)
    runner.args = run_rag_chain.CommandLineInterface._setup_arguments().parse_args(
        ["-q", "hi"]
    )
    runner.metrics_sink = MagicMock()
    runner.rag_chain = MagicMock()
    runner.rag_chain.ainvoke = AsyncMock(return_value=_output(metadata))
    text = " ".join(_printed(await runner._run_query(RAGInput(query="hi"))).split())
    limits = ", ".join(f"{k} or {env_var(k)}" for k in QUERY_LIMIT_SETTINGS)
    assert f"Declined: {abstention_text(reason, limits=limits)}" in text


def test_one_table_explains_every_reason_on_every_surface() -> None:
    import json
    from pathlib import Path

    from unified_kg_rag.application.cli.mcp_tools import AnswerToolResult

    described = AnswerToolResult.model_fields["abstention_reason"].description or ""
    locales = Path(__file__).parents[2] / "console/web/src/i18n/locales"
    for reason in ABSTENTION_REASONS:
        assert f"{reason}: {abstention_text(reason)}" in described
        for path in sorted(locales.glob("*.json")):
            catalog = json.loads(path.read_text(encoding="utf-8"))
            assert f"ask.abstention.{reason}" in catalog, (path.name, reason)
    # A third-party strategy's own reason still reads as a decline.
    assert "declined" in abstention_text("their_reason")
