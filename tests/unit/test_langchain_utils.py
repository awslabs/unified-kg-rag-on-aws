# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""AWS-free unit tests for BatchProcessor and RobustXMLOutputParser.

These exercise the pure orchestration / parsing surface of
``unified_kg_rag.adapters.llm.langchain`` with plain fake callables (no real LLM,
no boto3). The wall-clock timeout / ordering / concurrency cases already
live in ``test_batch_processor_timeout.py``; this module covers the
complementary branches: the per-item happy path, from_config,
empty input, the ``BATCH_ITEM_FAILED`` filler on per-item failure, the retry
decorator, the async ``aexecute_with_fallback`` path, and the multi-stage
``RobustXMLOutputParser`` recovery ladder.
"""

from __future__ import annotations

import asyncio
import contextlib
import gc
import sys
import threading
import time
from collections import Counter
from pathlib import Path
from typing import Any

import pytest
from langchain_core.exceptions import OutputParserException
from langchain_core.output_parsers import XMLOutputParser
from langchain_core.runnables import RunnableLambda
from pydantic import ValidationError

import unified_kg_rag.adapters.llm.langchain as langchain_module
from unified_kg_rag.adapters.llm.langchain import (
    BATCH_ITEM_FAILED,
    BatchProcessor,
    ProgressLogger,
    RobustXMLOutputParser,
    _ElementScan,
)
from unified_kg_rag.domain.models import Config
from unified_kg_rag.domain.models.config import RetryPolicy
from unified_kg_rag.shared.utils import ensure_list

pytestmark = pytest.mark.unit

# Retries still run, but without the production backoff (30s multiplier, 120s
# cap) that made the failure-path tests sleep for minutes.
_NO_BACKOFF: dict[str, Any] = {"retry": RetryPolicy(base_delay_seconds=0.0)}


class _TransientError(Exception):
    """Stands in for a backend error the injected classifier calls transient."""


# --------------------------------------------------------------------------- #
# BatchProcessor.execute_with_fallback
# --------------------------------------------------------------------------- #
class TestExecuteWithFallback:
    def test_empty_items_returns_empty(self) -> None:
        bp = BatchProcessor()
        called = []

        out = bp.execute_with_fallback(
            items_to_process=[],
            prepare_inputs_func=lambda items: [{"v": i} for i in items],
            sequential_func=called.append,
            task_name="empty",
            show_progress=False,
        )
        assert out == []
        assert called == []  # short-circuit before any call

    def test_happy_path_calls_each_item_once(self) -> None:
        bp = BatchProcessor(call_timeout_seconds=0)
        calls: list[int] = []
        lock = threading.Lock()

        def sequential(item):  # noqa: ANN001
            with lock:
                calls.append(item["v"])
            return {"echo": item["v"]}

        out = bp.execute_with_fallback(
            items_to_process=[1, 2, 3],
            prepare_inputs_func=lambda items: [{"v": i} for i in items],
            sequential_func=sequential,
            task_name="t",
            show_progress=False,
        )
        assert out == [{"echo": 1}, {"echo": 2}, {"echo": 3}]
        assert sorted(calls) == [1, 2, 3]

    def test_max_concurrency_bounds_items_in_flight(self) -> None:
        bp = BatchProcessor(max_concurrency=2, call_timeout_seconds=0)
        lock = threading.Lock()
        in_flight = 0
        max_in_flight = 0
        two_running = threading.Barrier(2, timeout=10)

        def sequential(item):  # noqa: ANN001
            nonlocal in_flight, max_in_flight
            with lock:
                in_flight += 1
                max_in_flight = max(max_in_flight, in_flight)
            try:
                two_running.wait()  # needs two items running at once
            finally:
                with lock:
                    in_flight -= 1
            return item["v"]

        out = bp.execute_with_fallback(
            items_to_process=list(range(6)),
            prepare_inputs_func=lambda items: [{"v": i} for i in items],
            sequential_func=sequential,
            task_name="t",
            show_progress=False,
        )
        assert out == list(range(6))
        assert max_in_flight == 2

    def test_from_config_takes_the_concurrency_and_retry_settings(self) -> None:
        config = Config(
            processing={"max_concurrency": 3},
            retry={"ingestion_item": {"max_attempts": 2}},
        )
        bp = BatchProcessor.from_config(config, call_timeout_seconds=0)
        assert (bp.max_concurrency, bp.retry.max_attempts) == (3, 2)
        # The rest of the profile keeps its defaults, not RetryPolicy's.
        assert bp.retry.base_delay_seconds == 30.0
        assert bp.retry.jitter == "full"
        assert bp.call_timeout_seconds == 0
        # The inputs are prepared once, for all items.
        prepared_sizes = []

        def prepare(items):  # noqa: ANN001
            prepared_sizes.append(len(items))
            return [{"v": i} for i in items]

        out = bp.execute_with_fallback(
            items_to_process=[1, 2],
            prepare_inputs_func=prepare,
            sequential_func=lambda item: {"echo": item["v"]},
            task_name="t",
            show_progress=False,
        )
        assert prepared_sizes == [2]
        assert out == [{"echo": 1}, {"echo": 2}]

    @pytest.mark.parametrize("removed", ["batch_size", "chunk_concurrency"])
    def test_removed_settings_are_rejected(self, removed: str) -> None:
        # They were silently ignored after the batching they drove was removed.
        with pytest.raises(ValidationError, match=removed):
            BatchProcessor(**{removed: 4})

    def test_empty_prepared_inputs_skipped(self) -> None:
        # prepare returns [] -> nothing is called and the result is [].
        bp = BatchProcessor(call_timeout_seconds=0)

        out = bp.execute_with_fallback(
            items_to_process=[1, 2],
            prepare_inputs_func=lambda items: [],
            sequential_func=lambda item: {},
            task_name="t",
            show_progress=False,
        )
        assert out == []

    def test_item_failure_is_marked_in_place(self) -> None:
        # One item raises on every attempt and is back-filled with
        # BATCH_ITEM_FAILED so positional zip alignment downstream is preserved.
        bp = BatchProcessor(call_timeout_seconds=0, **_NO_BACKOFF)

        def sequential(item):  # noqa: ANN001
            if item["v"] == 2:
                raise ValueError("item 2 fails")
            return {"echo": item["v"]}

        out = bp.execute_with_fallback(
            items_to_process=[1, 2, 3],
            prepare_inputs_func=lambda items: [{"v": i} for i in items],
            sequential_func=sequential,
            task_name="t",
            show_progress=False,
        )
        assert out == [{"echo": 1}, BATCH_ITEM_FAILED, {"echo": 3}]

    def test_items_use_distinct_threads(self) -> None:
        bp = BatchProcessor(max_concurrency=4, call_timeout_seconds=0)
        thread_ids: set[int] = set()
        lock = threading.Lock()
        barrier = threading.Barrier(3)

        def sequential(item):  # noqa: ANN001
            barrier.wait(timeout=5)  # force genuine overlap across 3 items
            with lock:
                thread_ids.add(threading.get_ident())
            return {"echo": item["v"]}

        out = bp.execute_with_fallback(
            items_to_process=[1, 2, 3],
            prepare_inputs_func=lambda items: [{"v": i} for i in items],
            sequential_func=sequential,
            task_name="t",
            show_progress=False,
        )
        assert out == [{"echo": 1}, {"echo": 2}, {"echo": 3}]
        assert len(thread_ids) >= 2  # ran on multiple worker threads


# --------------------------------------------------------------------------- #
# BatchProcessor retry decorator
# --------------------------------------------------------------------------- #
class TestRetryDecorator:
    def test_retries_then_succeeds(self) -> None:
        # multiplier tiny so backoff sleep is negligible; succeeds on 3rd call.
        bp = BatchProcessor(
            retry=RetryPolicy(
                max_attempts=5, base_delay_seconds=1.0, max_delay_seconds=0
            ),
        )
        decorator = bp._create_retry_decorator("op")
        attempts = {"n": 0}

        @decorator
        def flaky():  # noqa: ANN202
            attempts["n"] += 1
            if attempts["n"] < 3:
                raise RuntimeError("transient")
            return "done"

        assert flaky() == "done"
        assert attempts["n"] == 3

    def test_reraises_after_exhausting_attempts(self) -> None:
        bp = BatchProcessor(
            retry=RetryPolicy(
                max_attempts=2, base_delay_seconds=1.0, max_delay_seconds=0
            ),
        )
        decorator = bp._create_retry_decorator("op")
        attempts = {"n": 0}

        @decorator
        def always_fail():  # noqa: ANN202
            attempts["n"] += 1
            raise ValueError("nope")

        with pytest.raises(ValueError, match="nope"):
            always_fail()
        assert attempts["n"] == 2  # max_attempts=2

    @pytest.mark.parametrize(
        ("error", "attempts_made"),
        [
            (_TransientError("throttled"), 3),
            (OutputParserException("malformed XML"), 3),
            (TimeoutError("hung call"), 3),
            # Permanent (e.g. access denied / validation): fail fast.
            (RuntimeError("access denied"), 1),
        ],
    )
    def test_classifier_limits_retries_to_retryable_errors(
        self, error: Exception, attempts_made: int
    ) -> None:
        bp = BatchProcessor(
            retry=RetryPolicy(max_attempts=3, base_delay_seconds=0.0),
            is_transient_error=lambda e: isinstance(e, _TransientError),
        )
        attempts = {"n": 0}

        @bp._create_retry_decorator("op")
        def always_fail():  # noqa: ANN202
            attempts["n"] += 1
            raise error

        with pytest.raises(type(error)):
            always_fail()
        assert attempts["n"] == attempts_made


# --------------------------------------------------------------------------- #
# BatchProcessor.aexecute_with_fallback (async path)
# --------------------------------------------------------------------------- #
class TestAExecuteWithFallback:
    async def test_async_empty_returns_empty(self) -> None:
        bp = BatchProcessor()
        out = await bp.aexecute_with_fallback(
            items_to_process=[],
            prepare_inputs_func=lambda items: [{"v": i} for i in items],
            sequential_func=None,
            task_name="t",
            show_progress=False,
        )
        assert out == []

    async def test_async_happy_path(self) -> None:
        bp = BatchProcessor(max_concurrency=2)

        async def sequential(item):  # noqa: ANN001
            return {"echo": item["v"]}

        out = await bp.aexecute_with_fallback(
            items_to_process=[1, 2, 3],
            prepare_inputs_func=lambda items: [{"v": i} for i in items],
            sequential_func=sequential,
            task_name="t",
            show_progress=False,
        )
        assert out == [{"echo": 1}, {"echo": 2}, {"echo": 3}]

    async def test_empty_results_are_not_failures(self) -> None:
        # A real empty output ({} / None) stays distinguishable from a failure.
        bp = BatchProcessor(max_concurrency=2, **_NO_BACKOFF)

        async def sequential(item):  # noqa: ANN001
            return {} if item["v"] == 1 else None

        out = await bp.aexecute_with_fallback(
            items_to_process=[1, 2],
            prepare_inputs_func=lambda items: [{"v": i} for i in items],
            sequential_func=sequential,
            task_name="t",
            show_progress=False,
        )
        assert out == [{}, None]

    async def test_async_failed_item_is_marked_in_place(self) -> None:
        # A failing item is kept as BATCH_ITEM_FAILED (NOT dropped) so the
        # result list stays positionally aligned with the inputs — callers zip
        # it back with strict=True and a dropped item would abort the whole run.
        bp = BatchProcessor(max_concurrency=2, **_NO_BACKOFF)

        async def sequential(item):  # noqa: ANN001
            if item["v"] == 2:
                raise ValueError("item 2 fails")
            return {"echo": item["v"]}

        out = await bp.aexecute_with_fallback(
            items_to_process=[1, 2, 3],
            prepare_inputs_func=lambda items: [{"v": i} for i in items],
            sequential_func=sequential,
            task_name="t",
            show_progress=False,
        )
        # Position preserved: the failing item is marked, not dropped.
        assert out == [{"echo": 1}, BATCH_ITEM_FAILED, {"echo": 3}]
        assert len(out) == 3

    async def test_async_empty_prepared_inputs_skipped(self) -> None:
        bp = BatchProcessor()
        out = await bp.aexecute_with_fallback(
            items_to_process=[1, 2],
            prepare_inputs_func=lambda items: [],
            sequential_func=None,
            task_name="t",
            show_progress=False,
        )
        assert out == []

    def test_a_non_exception_ending_leaves_no_unretrieved_task(self) -> None:
        # An item ending on a BaseException that is not an Exception (a
        # simulated death, a closed generator) ends the batch with it. Every
        # task the batch made must have its ending retrieved: tqdm's gather
        # wrapped each item in a task of its own that cancel_on_exit never
        # saw, and those left "Task exception was never retrieved" at ERROR
        # for the garbage collector to report during a later test.
        class _Stop(BaseException):
            pass

        async def sequential(item):  # noqa: ANN001
            await asyncio.sleep(0)
            raise _Stop(item["v"])

        reports: list[dict[str, Any]] = []
        bp = BatchProcessor(max_concurrency=4, **_NO_BACKOFF)
        with pytest.raises(_Stop):
            with asyncio.Runner() as runner:
                runner.get_loop().set_exception_handler(
                    lambda _loop, context: reports.append(context)
                )
                runner.run(
                    bp.aexecute_with_fallback(
                        items_to_process=list(range(4)),
                        prepare_inputs_func=lambda items: [{"v": i} for i in items],
                        sequential_func=sequential,
                        task_name="t",
                        show_progress=False,
                    )
                )
        # Collected once pytest.raises has dropped the traceback that kept
        # the tasks alive.
        gc.collect()
        assert reports == []


# --------------------------------------------------------------------------- #
# Partial batch failure: retry only the failed items
# --------------------------------------------------------------------------- #
class _CountingRunnable:
    """Real LangChain Runnable whose per-item calls are counted.

    ``fail_first`` maps an input value to how many of its calls raise before it
    succeeds (``None`` = always raises).
    """

    def __init__(self, fail_first: dict[int, int | None] | None = None) -> None:
        self.fail_first = fail_first or {}
        self.calls: Counter[int] = Counter()
        self._lock = threading.Lock()
        self.runnable = RunnableLambda(self._call, afunc=self._acall)

    def _call(self, item: dict[str, Any]) -> dict[str, Any]:
        v = item["v"]
        with self._lock:
            self.calls[v] += 1
            n = self.calls[v]
        budget = self.fail_first.get(v, 0)
        if budget is None or n <= budget:
            raise ValueError(f"synthetic failure for item {v}")
        return {"echo": v}

    async def _acall(self, item: dict[str, Any]) -> dict[str, Any]:
        return self._call(item)


def _fast_bp(max_attempts: int = 5, **kwargs: Any) -> BatchProcessor:
    return BatchProcessor(
        retry=RetryPolicy(max_attempts=max_attempts, base_delay_seconds=0.0),
        call_timeout_seconds=0,
        **kwargs,
    )


class TestRetryFailedItemsOnly:
    def test_one_failure_reinvokes_only_that_item(self) -> None:
        fake = _CountingRunnable(fail_first={4: 1})  # item 4 fails once
        bp = _fast_bp(max_attempts=3)
        out = bp.execute_with_fallback(
            items_to_process=list(range(10)),
            prepare_inputs_func=lambda items: [{"v": i} for i in items],
            sequential_func=fake.runnable.invoke,
            task_name="t",
            show_progress=False,
        )
        assert out == [{"echo": i} for i in range(10)]
        assert all(fake.calls[i] == 1 for i in range(10) if i != 4)
        assert fake.calls[4] == 2  # first call + one retry

    def test_permanently_failing_item_gets_sentinel_in_place(self) -> None:
        fake = _CountingRunnable(fail_first={0: None, 7: None})
        bp = _fast_bp(max_attempts=2)
        out = bp.execute_with_fallback(
            items_to_process=list(range(10)),
            prepare_inputs_func=lambda items: [{"v": i} for i in items],
            sequential_func=fake.runnable.invoke,
            task_name="t",
            show_progress=False,
        )
        expected: list[Any] = [{"echo": i} for i in range(10)]
        expected[0] = BATCH_ITEM_FAILED
        expected[7] = BATCH_ITEM_FAILED
        assert out == expected
        assert fake.calls[0] == 2  # max_attempts calls in total
        assert fake.calls[7] == 2
        assert all(fake.calls[i] == 1 for i in range(1, 10) if i != 7)

    @pytest.mark.parametrize("max_attempts", [1, 2, 5])
    def test_max_attempts_counts_the_first_call(self, max_attempts: int) -> None:
        # max_attempts is the total, as documented: 1 disables the retry. The
        # first call used to come on top of max_attempts retries (5 -> 6).
        fake = _CountingRunnable(fail_first={0: None})
        out = _fast_bp(max_attempts=max_attempts).execute_with_fallback(
            items_to_process=list(range(3)),
            prepare_inputs_func=lambda items: [{"v": i} for i in items],
            sequential_func=fake.runnable.invoke,
            task_name="t",
            show_progress=False,
        )
        assert out[0] is BATCH_ITEM_FAILED
        assert fake.calls == Counter({0: max_attempts, 1: 1, 2: 1})

    @pytest.mark.parametrize("max_attempts", [1, 2, 5])
    async def test_async_max_attempts_counts_the_first_call(
        self, max_attempts: int
    ) -> None:
        fake = _CountingRunnable(fail_first={0: None})
        out = await _fast_bp(max_attempts=max_attempts).aexecute_with_fallback(
            items_to_process=list(range(3)),
            prepare_inputs_func=lambda items: [{"v": i} for i in items],
            sequential_func=fake.runnable.ainvoke,
            task_name="t",
            show_progress=False,
        )
        assert out[0] is BATCH_ITEM_FAILED
        assert fake.calls == Counter({0: max_attempts, 1: 1, 2: 1})

    def test_order_preserved_with_retries_in_flight(self) -> None:
        fake = _CountingRunnable(fail_first={2: 1, 9: 1, 13: 1})
        bp = BatchProcessor(
            max_concurrency=4,
            retry=RetryPolicy(
                max_attempts=3, base_delay_seconds=1.0, max_delay_seconds=0
            ),
            call_timeout_seconds=0,
        )
        out = bp.execute_with_fallback(
            items_to_process=list(range(15)),
            prepare_inputs_func=lambda items: [{"v": i} for i in items],
            sequential_func=fake.runnable.invoke,
            task_name="t",
            show_progress=False,
        )
        assert out == [{"echo": i} for i in range(15)]
        assert sum(fake.calls.values()) == 15 + 3

    def test_all_items_failing_behaves_as_before(self) -> None:
        fake = _CountingRunnable(fail_first=dict.fromkeys(range(4)))
        bp = _fast_bp(max_attempts=2)
        out = bp.execute_with_fallback(
            items_to_process=list(range(4)),
            prepare_inputs_func=lambda items: [{"v": i} for i in items],
            sequential_func=fake.runnable.invoke,
            task_name="t",
            show_progress=False,
        )
        assert out == [BATCH_ITEM_FAILED] * 4
        assert all(fake.calls[i] == 2 for i in range(4))

    async def test_async_one_failure_reinvokes_only_that_item(self) -> None:
        fake = _CountingRunnable(fail_first={3: 1})
        bp = _fast_bp(max_attempts=3)
        out = await bp.aexecute_with_fallback(
            items_to_process=list(range(10)),
            prepare_inputs_func=lambda items: [{"v": i} for i in items],
            sequential_func=fake.runnable.ainvoke,
            task_name="t",
            show_progress=False,
        )
        assert out == [{"echo": i} for i in range(10)]
        assert all(fake.calls[i] == 1 for i in range(10) if i != 3)
        assert fake.calls[3] == 2

    async def test_async_all_failing_keeps_sentinels(self) -> None:
        fake = _CountingRunnable(fail_first=dict.fromkeys(range(3)))
        bp = _fast_bp(max_attempts=2)
        out = await bp.aexecute_with_fallback(
            items_to_process=list(range(3)),
            prepare_inputs_func=lambda items: [{"v": i} for i in items],
            sequential_func=fake.runnable.ainvoke,
            task_name="t",
            show_progress=False,
        )
        assert out == [BATCH_ITEM_FAILED] * 3
        assert all(fake.calls[i] == 2 for i in range(3))


# --------------------------------------------------------------------------- #
# RobustXMLOutputParser
# --------------------------------------------------------------------------- #
# The deep-nesting shapes of the primary parse's linear-time tests, by
# their number of tags.
_NESTED_SHAPES: dict[str, Any] = {
    "distinct-nested": lambda n: "".join(f"<t{i}>" for i in range(n))
    + "x"
    + "".join(f"</t{i}>" for i in reversed(range(n))),
    "nested-whitespace": lambda n: "".join(f"<t{i}>   " for i in range(n))
    + "".join(f"</t{i}>" for i in reversed(range(n))),
    "unclosed-then-stray": lambda n: "<a>" * n + "</b>" * n,
    "wrappers": lambda n: "".join(f"<w{i}><c{i}></c{i}>" for i in range(n))
    + "<entities></entities>"
    + "".join(f"</w{i}>" for i in reversed(range(n))),
    "prose-after-sections": lambda n: "<relationships/>\n" * n
    + "<entities></entities>"
    + " the <entities>" * n,
}


def _parser_steps(parser: RobustXMLOutputParser, text: str) -> int:
    """The Python lines of ``adapters/llm/langchain.py`` one parse of
    ``text`` runs (a failed parse too)."""
    module = langchain_module.__file__
    steps = 0

    def trace(frame: Any, event: str, arg: Any) -> Any:
        nonlocal steps
        if frame.f_code.co_filename != module:
            return None
        if event == "line":
            steps += 1
        return trace

    # Another tracer (coverage's) is put back, for the frames after this.
    previous = sys.gettrace()
    sys.settrace(trace)
    try:
        with contextlib.suppress(OutputParserException):
            parser.parse(text)
    finally:
        sys.settrace(previous)
    return steps


def _section(content: str) -> Any:
    """A section's content parsed as the primary parse reads it."""
    return RobustXMLOutputParser._section_of(_ElementScan(content), 0, len(content))


def _element(content: str) -> Any:
    """An element's content parsed as the primary parse reads it."""
    return RobustXMLOutputParser._element_of(_ElementScan(content), 0, len(content))


class TestRobustXMLOutputParser:
    def test_standard_parse_well_formed(self) -> None:
        parser = RobustXMLOutputParser()
        out = parser.parse("<root><name>Alice</name></root>")
        assert isinstance(out, dict)
        assert "root" in out

    def test_detect_xml_sections(self) -> None:
        parser = RobustXMLOutputParser()
        sections = parser._detect_xml_sections("<a>1</a> noise <b>2</b>")
        assert sections == {"a", "b"}

    def test_detect_xml_sections_counts_only_expected_top_level_tags(self) -> None:
        parser = RobustXMLOutputParser(tags=["entities", "relationships"])
        text = "<entities><entity>x</entity></entities><relationships><relationship>"
        assert parser._detect_xml_sections(text) == {"entities", "relationships"}

    def test_unclosed_last_section_keeps_its_records(self) -> None:
        # The model forgot </relationships>: the inner <relationship> tags
        # are not sections, so the lxml recovery (which closes the section)
        # is accepted and the extractor still reads "relationships".
        parser = RobustXMLOutputParser(tags=["entities", "relationships"])
        out = parser.parse(
            "<entities><entity><name>A</name></entity>"
            "<entity><name>B</name></entity></entities>\n"
            "<relationships>"
            "<relationship><source>A</source><target>B</target></relationship>"
            "<relationship><source>B</source><target>A</target></relationship>"
        )
        assert set(out) == {"entities", "relationships"}
        assert len(out["relationships"]["relationship"]) == 2

    def test_an_unclosed_section_warns_of_a_cut(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        # Output cut off with no stop reason keeps what parsed before the
        # cut, with a warning; closed and self-closed sections give none.
        parser = RobustXMLOutputParser(tags=["entities", "relationships"])
        with caplog.at_level("WARNING"):
            parser.parse("<entities><entity><name>A</name></entity></entities>")
            parser.parse("<entities></entities><relationships/>")
            assert "unclosed" not in caplog.text
            out = parser.parse("<entities><entity><name>A</name></entity><entity><na")
        assert "<entities> unclosed" in caplog.text
        assert out["entities"]["entity"][0] == {"name": "A"}

    def test_sections_preserved_true_when_no_sections(self) -> None:
        assert RobustXMLOutputParser._sections_preserved(set(), {}) is True

    def test_sections_preserved_false_when_missing(self) -> None:
        assert RobustXMLOutputParser._sections_preserved({"a", "b"}, {"a": 1}) is False

    def test_sections_preserved_non_dict_result(self) -> None:
        # parsed result not a dict -> treated as having no keys -> missing.
        assert RobustXMLOutputParser._sections_preserved({"a"}, ["x"]) is False

    def test_lxml_recovery_on_malformed(self) -> None:
        # An unclosed tag is recovered by lxml and the top-level <plan>
        # section is preserved.
        parser = RobustXMLOutputParser()
        out = parser.parse("<plan><item>one</item><item>two</plan>")
        assert isinstance(out, dict)
        assert "plan" in out

    @pytest.mark.parametrize(
        ("text", "expected"),
        [
            ("<name>A&B Corp</name>", {"name": "A&B Corp"}),
            ("<note>Tom & Jerry</note>", {"note": "Tom & Jerry"}),
            (
                "<plan><item>R&D budget < 5M</item></plan>",
                {"plan": {"item": "R&D budget < 5M"}},
            ),
            ("<note>x&lt;y &amp; z &#38; w</note>", {"note": "x<y & z & w"}),
        ],
    )
    def test_bare_ampersand_and_less_than_keep_text(self, text, expected) -> None:
        # A bare & or a < that does not start a tag is text, not markup:
        # recovery must not drop it (or the word after it).
        assert RobustXMLOutputParser().parse(text) == expected

    def test_bare_ampersand_and_less_than_keep_text_across_sections(self) -> None:
        text = (
            "<entities>\n<entity><name>A&B Corp</name><description>R&D spend < 5M"
            "</description></entity>\n</entities>\n<relationships>\n"
            "<relationship><source>A&B Corp</source><target>Smith & Sons</target>"
            "<description>x < y</description></relationship>\n</relationships>"
        )
        assert RobustXMLOutputParser().parse(text) == {
            "entities": {
                "entity": {"name": "A&B Corp", "description": "R&D spend < 5M"}
            },
            "relationships": {
                "relationship": {
                    "source": "A&B Corp",
                    "target": "Smith & Sons",
                    "description": "x < y",
                }
            },
        }

    def test_repeated_top_level_tag_keeps_every_sibling(self) -> None:
        # A response without a root element (the model continued an open
        # <chunk_boundaries>) is a run of sibling elements; every one is kept,
        # not only the first.
        text = (
            "<line_number>4</line_number>\n<line_number>7</line_number>\n"
            "<line_number>10</line_number>\n</chunk_boundaries>"
        )
        assert RobustXMLOutputParser().parse(text) == {"line_number": ["4", "7", "10"]}

    def test_sections_decode_character_references(self) -> None:
        # Multi-section responses go through the same lxml pass as
        # single-root ones, so their text is decoded the same way.
        text = "<entities>x &amp; y</entities><relationships>a &lt; b</relationships>"
        assert RobustXMLOutputParser().parse(text) == {
            "entities": "x & y",
            "relationships": "a < b",
        }

    def test_xml_declaration_and_surrounding_prose_are_ignored(self) -> None:
        text = (
            'Here is the output:\n<?xml version="1.0" encoding="UTF-8"?>\n'
            "<chunk_boundaries>\n<line_number>4</line_number>\n"
            "<line_number>7</line_number>\n</chunk_boundaries>\nDone."
        )
        assert RobustXMLOutputParser().parse(text) == {
            "chunk_boundaries": {"line_number": ["4", "7"]}
        }

    def test_single_root_parses_to_children_by_tag(self) -> None:
        # A well-formed single-root response (claims, refinement plan) parses
        # into children keyed by tag, the shape the extractors read, not
        # XMLOutputParser's lists of one-key dicts.
        text = (
            "<claims>\n<claim><subject>Vendor</subject><object>Buyer</object>"
            "</claim>\n<claim><subject>Buyer</subject><object>Vendor</object>"
            "</claim>\n</claims>"
        )
        assert RobustXMLOutputParser().parse(text) == {
            "claims": {
                "claim": [
                    {"subject": "Vendor", "object": "Buyer"},
                    {"subject": "Buyer", "object": "Vendor"},
                ]
            }
        }

    def test_single_root_shape_does_not_depend_on_defusedxml(self, mocker) -> None:
        # XMLOutputParser.parse raises ImportError without defusedxml and
        # returns a different shape with it; the parser must not call it.
        strict = mocker.patch.object(XMLOutputParser, "parse")
        out = RobustXMLOutputParser().parse(
            "<refinement_plan><quality_scores><completeness_score>0.8"
            "</completeness_score></quality_scores></refinement_plan>"
        )
        strict.assert_not_called()
        assert out == {
            "refinement_plan": {"quality_scores": {"completeness_score": "0.8"}}
        }

    def test_multiple_sections_parse_by_section(self) -> None:
        # Extraction output has two top-level sections (no single root).
        text = (
            "<entities>\n<entity><name>Vendor</name><type>ORG</type></entity>\n"
            "</entities>\n<relationships>\n<relationship><source>Vendor</source>"
            "<target>Buyer</target></relationship>\n</relationships>"
        )
        assert RobustXMLOutputParser().parse(text) == {
            "entities": {"entity": {"name": "Vendor", "type": "ORG"}},
            "relationships": {"relationship": {"source": "Vendor", "target": "Buyer"}},
        }

    def test_extract_xml_fallback_nested(self) -> None:
        text = "<issues><issue>a</issue><issue>b</issue></issues>"
        out = RobustXMLOutputParser._extract_xml_fallback(text)
        assert out is not None
        assert "issues" in out

    def test_extract_xml_fallback_returns_none_on_no_match(self) -> None:
        assert RobustXMLOutputParser._extract_xml_fallback("plain text") is None

    def test_section_of_text_only(self) -> None:
        assert _section("just text") == {"#text": "just text"}

    @pytest.mark.parametrize(
        "text",
        [
            "<entities></entities><relationships></relationships>",
            "<entities>\n</entities>\n<relationships>\n</relationships>\n",
        ],
    )
    def test_only_empty_sections_parse_as_empty_result(self, text) -> None:
        # A chunk with nothing to extract is a valid answer, not a parse
        # failure (which would be retried and sent to the fixing LLM).
        out = RobustXMLOutputParser().parse(text)
        assert out == {"entities": {}, "relationships": {}}

    def test_extract_xml_fallback_keeps_empty_sections(self) -> None:
        out = RobustXMLOutputParser._extract_xml_fallback(
            "<entities><entity>a</entity></entities><relationships></relationships>"
        )
        assert out == {"entities": {"entity": "a"}, "relationships": {}}

    def test_section_of_empty_is_none(self) -> None:
        assert _section("   ") is None

    def test_section_of_repeated_children_become_list(self) -> None:
        out = _section("<x>1</x><x>2</x>")
        assert out == {"x": ["1", "2"]}

    def test_element_of_plain_text(self) -> None:
        assert _element("hi") == "hi"
        assert _element("  ") == ""

    def test_element_of_nested_with_trailing_text(self) -> None:
        out = _element("<a>x</a>tail")
        assert out["a"] == "x"
        assert out["#text"] == "tail"

    def test_element_of_repeated_tags_to_list(self) -> None:
        out = _element("<a>1</a><a>2</a>")
        assert out["a"] == ["1", "2"]

    def test_extract_tags_fallback(self) -> None:
        out = RobustXMLOutputParser._extract_tags_fallback(
            "<title>Hi</title><title>Yo</title><empty>  </empty>"
        )
        assert out == {"title": ["Hi", "Yo"]}

    def test_extract_tags_fallback_none_when_empty(self) -> None:
        assert RobustXMLOutputParser._extract_tags_fallback("no tags") is None

    def test_extract_tags_fallback_reads_whole_tag_names_and_attributes(self) -> None:
        # The regex let a name end early (<ab> read as <a> with text "b")
        # and an opening tag run across other tags to a later ">".
        assert RobustXMLOutputParser._extract_tags_fallback("<ab>x</a>") is None
        out = RobustXMLOutputParser._extract_tags_fallback(
            '<title lang="en">Hi</title><ab>\n<a>y</a>'
        )
        assert out == {"title": "Hi", "a": "y"}

    @pytest.mark.timeout(60)
    @pytest.mark.parametrize(
        "text",
        [
            # Many unclosed opening tags and a missing later section: lxml
            # loses a section, so every fallback runs on the whole output.
            # The regex fallbacks took ~30 s (n=1,600) and ~110 s for the
            # second shape (n=800); n=3,200 is ~8x that again.
            "<entities>" + "<e>" * 3200 + "\n<relationships>",
            "<entities>\n" + "<entity>Vendor\n" * 3200 + "<relationships>",
        ],
        ids=["bare-openings", "unclosed-entities"],
    )
    def test_the_fallbacks_take_linear_time_on_many_unclosed_tags(self, text) -> None:
        parser = RobustXMLOutputParser(tags=["entities", "relationships"])
        began = time.perf_counter()
        with pytest.raises(OutputParserException):
            parser.parse(text)
        # A linear scan takes well under 0.1 s here; the bound only has to
        # sit far below the regex's minutes, not near the scan's time.
        assert time.perf_counter() - began < 10

    @pytest.mark.parametrize("shape", sorted(_NESTED_SHAPES))
    def test_the_primary_parse_steps_grow_linearly_with_the_nesting(
        self, shape: str
    ) -> None:
        # The count behind the timing test below (perf): the parser's own
        # Python steps for 4x the tags are about 4x (O(n log n)), not 16x
        # (one more read of the open elements, or of the sections before,
        # per tag). Counted, so a loaded runner cannot fail it.
        parser = RobustXMLOutputParser(tags=["entities", "relationships"])
        small, large = (
            _parser_steps(parser, _NESTED_SHAPES[shape](n)) for n in (250, 1000)
        )
        assert large < 6 * small, (small, large)

    @pytest.mark.perf
    @pytest.mark.timeout(60)
    @pytest.mark.parametrize(
        "text",
        [
            "".join(f"<t{i}>" for i in range(8000))
            + "x"
            + "".join(f"</t{i}>" for i in reversed(range(8000))),
            "".join(f"<t{i}>   " for i in range(8000))
            + "".join(f"</t{i}>" for i in reversed(range(8000))),
            "<a>" * 8000 + "</b>" * 8000,
            "".join(f"<w{i}><c{i}></c{i}>" for i in range(8000))
            + "<entities></entities>"
            + "".join(f"</w{i}>" for i in reversed(range(8000))),
            "<relationships/>\n" * 8000
            + "<entities></entities>"
            + " the <entities>" * 8000,
        ],
        ids=[
            "distinct-nested",
            "nested-whitespace",
            "unclosed-then-stray",
            "wrappers",
            "prose-after-sections",
        ],
    )
    def test_the_primary_parse_takes_linear_time_on_deep_nesting(self, text) -> None:
        # 8,000 tags is about what fits in a 16k-token output cap. Reading
        # the open elements (or the sections before) again for each tag took
        # 2.3-11 s per shape here, with the GIL held; one pass takes
        # ~0.05-0.4 s.
        parser = RobustXMLOutputParser(tags=["entities", "relationships"])
        began = time.perf_counter()
        parser.parse(text)
        assert time.perf_counter() - began < 2

    def test_the_fallbacks_read_the_tags_once_however_deep_they_nest(
        self, monkeypatch
    ) -> None:
        scans: list[int] = []
        real = langchain_module._ElementScan.__init__

        def counted(self, text: str, **kwargs: Any) -> None:
            scans.append(len(text))
            real(self, text, **kwargs)

        monkeypatch.setattr(langchain_module._ElementScan, "__init__", counted)
        depth = 300
        inner = "".join(f"<t{i}>" for i in range(depth)) + "x"
        inner += "".join(f"</t{i}>" for i in reversed(range(depth)))
        out = RobustXMLOutputParser._extract_xml_fallback(
            f"<entities>{inner}</entities>"
        )
        node = out["entities"]
        for i in range(depth):
            node = node[f"t{i}"]
        assert node == "x"
        # One scan of the response, not one per nesting level.
        assert scans == [len(inner) + len("<entities></entities>")]

    def test_a_bulleted_answer_does_not_parse(self) -> None:
        # It parsed as {"items": [...]}, which no caller reads, so the fixer
        # never ran and the unit failed after its retries.
        parser = RobustXMLOutputParser(tags=["entities", "relationships"])
        with pytest.raises(OutputParserException, match="Failed to parse XML"):
            parser.parse("Nothing to extract:\n- a list of numbers\n- no entities")

    def test_one_element_wrapping_the_sections_is_unwrapped(self) -> None:
        parser = RobustXMLOutputParser(tags=["entities", "relationships"])
        out = parser.parse(
            "<output>\n<entities><entity><name>Acme</name></entity></entities>\n"
            "<relationships></relationships>\n</output>"
        )
        assert out == {"entities": {"entity": {"name": "Acme"}}, "relationships": {}}

    def test_two_elements_wrapping_sections_are_not_unwrapped(self) -> None:
        parser = RobustXMLOutputParser(tags=["claims"])
        out = parser.parse("<a><claims>x</claims></a>\n<b><claims>y</claims></b>")
        assert set(out) == {"a", "b"}

    @pytest.mark.parametrize(
        "none", ["None", "none.", " N/A ", "-", "없음", "なし", "无", "Keine", "Нет"]
    )
    def test_a_container_section_holding_text_only_is_empty(self, none: str) -> None:
        parser = RobustXMLOutputParser(
            tags=["entities", "relationships"],
            container_tags=frozenset({"entities", "relationships"}),
        )
        out = parser.parse(
            "<entities><entity><name>Acme</name></entity></entities>\n"
            f"<relationships>{none}</relationships>"
        )
        # The entities beside it are kept.
        assert out == {"entities": {"entity": {"name": "Acme"}}, "relationships": {}}

    def test_a_container_section_holding_prose_goes_to_the_fixer(self) -> None:
        from unified_kg_rag.adapters.llm.langchain import TextOnlySectionError

        parser = RobustXMLOutputParser(
            tags=["entities"], container_tags=frozenset({"entities"})
        )
        # Several lines, or one longer than three tokens, may be the list.
        for prose in ("Acme and Globex, both vendors.", "Acme\nGlobex"):
            with pytest.raises(TextOnlySectionError):
                parser.parse(f"<entities>{prose}</entities>")
        assert "<entities></entities>" in parser.get_format_instructions()

    def test_a_text_section_is_kept(self) -> None:
        # A text section is an answer for some prompts (a report's <summary>):
        # only a section that lists elements reads its text as empty.
        parser = RobustXMLOutputParser(
            tags=["summary", "findings"], container_tags=frozenset({"findings"})
        )
        assert parser.parse("<summary>None</summary>\n<findings>None</findings>") == {
            "summary": "None",
            "findings": {},
        }

    def test_clean_xml_strips_control_chars(self) -> None:
        out = RobustXMLOutputParser._clean_xml_for_lxml("a\x00b\x07c")
        assert out == b"abc"

    def test_try_lxml_recover_parse_nested(self) -> None:
        out = RobustXMLOutputParser._try_lxml_recover_parse(
            b"<root><a>1</a><b>2</b></root>"
        )
        assert out["root"]["a"] == "1"
        assert out["root"]["b"] == "2"

    def test_try_lxml_recover_parse_with_attributes(self) -> None:
        out = RobustXMLOutputParser._try_lxml_recover_parse(b'<root id="7">text</root>')
        assert out["root"]["@id"] == "7"

    def test_doctype_entities_are_not_resolved(self, tmp_path: Path) -> None:
        # Model output is untrusted: a SYSTEM entity must not read the file
        # (XXE) and an internal one must not expand, whether the DTD reaches
        # lxml directly or through parse().
        secret = tmp_path / "secret.txt"
        secret.write_text("FILE-CONTENT-MARKER")
        doc = (
            f'<!DOCTYPE r [<!ENTITY e SYSTEM "{secret.as_uri()}">'
            '<!ENTITY a "EXPANDED-MARKER">]>'
            "<r><name>&e;&a;</name></r>"
        )
        direct = RobustXMLOutputParser._try_lxml_recover_parse(doc.encode())
        parsed = RobustXMLOutputParser(tags=["r"]).parse(doc)
        for out in (direct, parsed):
            assert "FILE-CONTENT-MARKER" not in repr(out)
            assert "EXPANDED-MARKER" not in repr(out)

    def test_all_methods_exhausted_raises(self) -> None:
        # Plain prose with no recoverable tag structure: every recovery
        # method (lxml recover, xml/tags fallbacks) fails or returns None, so
        # the ladder exhausts and raises.
        parser = RobustXMLOutputParser()
        with pytest.raises(OutputParserException, match="Failed to parse XML"):
            parser.parse("this is just prose with no structure at all")

    def test_exhausted_parse_triggers_output_fixing(self) -> None:
        from langchain_core.language_models.fake_chat_models import (
            FakeListChatModel,
        )

        from unified_kg_rag.adapters.llm.chain_factory import XMLOutputFixingParser

        fixer = XMLOutputFixingParser.with_repair(
            RobustXMLOutputParser(),
            FakeListChatModel(responses=["<name>Vendor</name>"]),
        )
        assert fixer.parse("this is just prose with no structure at all") == {
            "name": "Vendor"
        }


# --------------------------------------------------------------------------- #
# ProgressLogger (INFO progress where tqdm is disabled, e.g. no TTY)
# --------------------------------------------------------------------------- #
def _progress_lines(log: Any) -> list[tuple]:
    return [
        c.args
        for c in log.info.call_args_list
        if c.args and c.args[0].startswith("Progress")
    ]


def test_progress_logger_logs_every_ten_percent(mocker) -> None:
    log = mocker.patch.object(langchain_module, "logger")
    progress = ProgressLogger("Extract", total=100)
    for _ in range(100):
        progress.update()
    done_counts = [args[2] for args in _progress_lines(log)]
    assert done_counts == [10, 20, 30, 40, 50, 60, 70, 80, 90, 100]


def test_progress_logger_logs_on_interval_between_marks(mocker) -> None:
    log = mocker.patch.object(langchain_module, "logger")
    clock = mocker.patch.object(langchain_module.time, "monotonic", return_value=0.0)
    progress = ProgressLogger("Extract", total=1000)
    progress.update()  # 0.1%, well below the first 10% mark
    assert _progress_lines(log) == []
    clock.return_value = 61.0
    progress.update()
    ((_, task, done, total, pct, rate, eta),) = _progress_lines(log)
    assert (task, done, total) == ("Extract", 2, 1000)
    assert rate == pytest.approx(2 / 61.0)
    assert eta == pytest.approx(998 / (2 / 61.0))


def test_execute_with_fallback_reports_progress(mocker) -> None:
    log = mocker.patch.object(langchain_module, "logger")
    processor = BatchProcessor(max_concurrency=1)
    processor.execute_with_fallback(
        items_to_process=list(range(4)),
        prepare_inputs_func=lambda chunk: [{"x": x} for x in chunk],
        sequential_func=lambda i: i["x"],
        task_name="T",
        show_progress=False,
    )
    assert [args[2] for args in _progress_lines(log)][-1] == 4


def test_stray_closing_tag_keeps_later_relationships() -> None:
    # Models occasionally emit an end tag that closes nothing (seen in real
    # extraction output inside the first <relationship>). It must not cut the
    # section short: every relationship after it is kept.
    raw = (
        "<entities>\n"
        "<entity><name>Vendor A</name><type>ORGANIZATION</type></entity>\n"
        "<entity><name>Buyer B</name><type>ORGANIZATION</type></entity>\n"
        "</entities>\n<relationships>\n"
        "<relationship><source>Vendor A</source><target>Buyer B</target>"
        "<type>SUPPLIES</type><source_text>Vendor A supplies Buyer B</source_text>\n"
        "</entity_placeholder>\n</relationship>\n"
        "<relationship><source>Buyer B</source><target>Vendor A</target>"
        "<type>PAYS</type></relationship>\n"
        "<relationship><source>Vendor A</source><target>Vendor A</target>"
        "<type>SELF</type></relationship>\n"
        "</relationships>"
    )
    parsed = RobustXMLOutputParser(tags=["entities", "relationships"]).parse(raw)
    rels = parsed["relationships"]["relationship"]
    assert isinstance(rels, list)
    assert [r["type"] for r in rels] == ["SUPPLIES", "PAYS", "SELF"]
    assert len(parsed["entities"]["entity"]) == 2


def test_matched_closing_tags_are_untouched() -> None:
    text = "<a><b>x</b><c/></a>"
    assert RobustXMLOutputParser._drop_unmatched_closing_tags(text) == text
    assert (
        RobustXMLOutputParser._drop_unmatched_closing_tags("<a>x</z></a>") == "<a>x</a>"
    )


def test_wrong_record_end_tag_closes_the_open_record() -> None:
    raw = (
        "<relationships>"
        "<relationship><source>A</source><target>B</target></entity>"
        "<relationship><source>B</source><target>C</target></relationship>"
        "</relationships>"
    )
    parsed = RobustXMLOutputParser(tags=["relationships"]).parse(raw)
    rels = parsed["relationships"]["relationship"]
    assert [(r["source"], r["target"]) for r in rels] == [("A", "B"), ("B", "C")]


def _relationship_pairs(raw: str) -> list[tuple[Any, Any]]:
    parsed = RobustXMLOutputParser(tags=["relationships"]).parse(raw)
    rels = ensure_list(parsed["relationships"], inner_key="relationship")
    return [(r.get("source"), r.get("target")) for r in rels]


def test_stray_end_tag_between_fields_keeps_the_record_open() -> None:
    # A stray end tag inside a record (between two fields) is dropped; it
    # must not end the record and push its later fields out of it.
    raw = (
        "<relationships><relationship><source>A</source></entity_placeholder>"
        "<target>B</target><type>OWNS</type></relationship>"
        "<relationship><source>B</source><target>A</target><type>OWNED_BY</type>"
        "</relationship></relationships>"
    )
    assert _relationship_pairs(raw) == [("A", "B"), ("B", "A")]


def test_misnamed_field_end_tag_closes_the_field() -> None:
    # `<strength>7</strong>`, `<target>B</source>` (naming the field just
    # closed) and `<source>B</source_text>` close the open field.
    raw = (
        "<relationships><relationship><source>A</source><target>B</source>"
        "<strength>7</strong><type>OWNS</type></relationship>"
        "<relationship><source>B</source_text><target>C</target></relationship>"
        "</relationships>"
    )
    parsed = RobustXMLOutputParser(tags=["relationships"]).parse(raw)
    first, second = parsed["relationships"]["relationship"]
    assert first == {"source": "A", "target": "B", "strength": "7", "type": "OWNS"}
    assert second == {"source": "B", "target": "C"}


def test_stray_and_misnamed_end_tags_combined() -> None:
    # A stray tag between fields, a misnamed field close and `</entity>` for
    # `</relationship>` in one response.
    raw = (
        "<relationships>\n"
        "<relationship><source>A</source>\n</entity_placeholder>\n"
        "<target>B</target><strength>7</strong></entity>\n"
        "<relationship><source>B</source><target>C</target></relationship>\n"
        "<relationship><source>C</source><target>A</target>\n"
        "</entity_placeholder>\n</relationship>\n"
        "</relationships>"
    )
    assert _relationship_pairs(raw) == [("A", "B"), ("B", "C"), ("C", "A")]


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (
            "findById returns Optional<User> when found",
            "findById returns Optional<User> when found",
        ),
        ("uses <br> tag and <T> generic", "uses <br> tag and <T> generic"),
        ("a line break <br/> here", "a line break <br/> here"),
        ("wraps it in <b>bold</b> text", "wraps it in <b>bold</b> text"),
        ("if a < b then a <b", "if a < b then a <b"),
        ("AT&T & Smith &amp; Sons", "AT&T & Smith & Sons"),
        # An unmatched end tag right before the field's own close is dropped.
        ("closes with </div> only", "closes with  only"),
    ],
)
def test_tag_like_text_in_a_field_stays_text(value: str, expected: str) -> None:
    raw = (
        "<relationships><relationship><source>A</source><target>B</target>"
        f"<source_text>{value}</source_text></relationship></relationships>"
    )
    parsed = RobustXMLOutputParser(tags=["relationships"]).parse(raw)
    rel = parsed["relationships"]["relationship"]
    assert rel == {"source": "A", "target": "B", "source_text": expected}


def test_tag_like_text_in_descriptions_across_sections() -> None:
    raw = (
        "<entities>\n<entity><name>Repository</name>"
        "<description>findById returns Optional<User> or <T></description>"
        "</entity>\n<entity><name>User</name><description>A record</description>"
        "</entity>\n</entities>\n<relationships>\n<relationship>"
        "<source>Repository</source><target>User</target>"
        "<description>uses <br> tag & a < b</description></relationship>\n"
        "</relationships>"
    )
    parsed = RobustXMLOutputParser(tags=["entities", "relationships"]).parse(raw)
    first, second = parsed["entities"]["entity"]
    assert first["description"] == "findById returns Optional<User> or <T>"
    assert second == {"name": "User", "description": "A record"}
    rel = parsed["relationships"]["relationship"]
    assert rel["description"] == "uses <br> tag & a < b"


def test_record_tag_inside_an_open_field_closes_the_record() -> None:
    # A field left open before the next record: the record tag is markup
    # (it is in the response's vocabulary) and closes the open record.
    raw = (
        "<relationships><relationship><source>A</source><target>B"
        "<relationship><source>B</source><target>C</target></relationship>"
        "</relationships>"
    )
    assert _relationship_pairs(raw) == [("A", "B"), ("B", "C")]


def test_concurrent_retries_of_one_batch_do_not_share_retry_state() -> None:
    # Regression: tenacity.retry's wrapper (the engine before the shared
    # retry loop) kept one statistics dict for all calls and cleared it on each, so a worker about to back off read a dict
    # another worker had just cleared (KeyError 'idle_for', not retried) and
    # its item failed: ~3% of 3,000 items under a short switch interval.
    import sys

    from unified_kg_rag.adapters.llm.langchain import BATCH_ITEM_FAILED

    calls: Counter[int] = Counter()
    lock = threading.Lock()

    def fails_once(single_input: dict) -> int:
        with lock:
            calls[single_input["v"]] += 1
            first = calls[single_input["v"]] == 1
        if first:
            raise ValueError("transient")
        return single_input["v"]

    bp = BatchProcessor(
        retry=RetryPolicy(max_attempts=3, base_delay_seconds=1.0, max_delay_seconds=0),
        max_concurrency=16,
        call_timeout_seconds=0,
    )
    previous = sys.getswitchinterval()
    sys.setswitchinterval(1e-6)
    try:
        out = bp.execute_with_fallback(
            list(range(3000)),
            lambda xs: [{"v": x} for x in xs],
            fails_once,
            "race",
            show_progress=False,
        )
    finally:
        sys.setswitchinterval(previous)
    assert sum(o is BATCH_ITEM_FAILED for o in out) == 0


def test_batch_errors_name_each_failed_item() -> None:
    from unified_kg_rag.adapters.llm.retry import looks_transient

    class _Status(Exception):
        def __init__(self, status_code: int) -> None:
            super().__init__(status_code)
            self.status_code = status_code

    processor = BatchProcessor(
        retry=RetryPolicy(max_attempts=1),
        call_timeout_seconds=0,
        is_transient_error=looks_transient,
    )
    raised = {1: _Status(400), 2: _Status(503), 3: OutputParserException("bad")}

    def call(item: dict[str, Any]) -> Any:
        if item["i"] in raised:
            raise raised[item["i"]]
        return item["i"]

    errors: dict[int, BaseException] = {}
    results = processor.execute_with_fallback(
        [0, 1, 2, 3],
        lambda items: [{"i": i} for i in items],
        call,
        "t",
        show_progress=False,
        errors=errors,
    )
    assert results[0] == 0 and results[1:] == [BATCH_ITEM_FAILED] * 3
    assert errors == raised
