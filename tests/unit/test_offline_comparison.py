# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""The comparison's cost block, regression gates and run-eval --from-results
(rebuilt from saved files, no model call)."""

from __future__ import annotations

import asyncio
import contextlib
import csv
import io
import json
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import pytest

from unified_kg_rag.application.cli import run_evaluation
from unified_kg_rag.domain.models import (
    Config,
    EvaluationMetric,
    EvaluationMetricType,
    EvaluationReport,
    EvaluationResult,
    EvaluationSummary,
    EvaluatorType,
    LLMUsage,
)
from unified_kg_rag.domain.models.config import (
    DEFAULT_MODEL_ID,
    JUDGE_MODEL_ID,
)
from unified_kg_rag.domain.pricing import ModelPrice, usage_cost_usd
from unified_kg_rag.evaluation import gates as gates_module
from unified_kg_rag.evaluation.answer_match_evaluator import (
    CONTAINS_READS,
    answer_scoring,
)
from unified_kg_rag.evaluation.comparison import (
    adjust_for_multiplicity,
    cost_comparison,
    paired_comparison,
)
from unified_kg_rag.evaluation.gates import gate_breaches, parse_gate
from unified_kg_rag.evaluation.report import comparison_markdown
from unified_kg_rag.evaluation.saved_results import (
    check_answer_scoring,
    load_saved_runs,
    usage_unmetered,
)
from unified_kg_rag.shared import EvaluationException

pytestmark = pytest.mark.unit

_SCORING = {"answer_span": "first_line", "answer_normalization": "default"}


def _usage(calls: int, tokens_in: int, tokens_out: int, model: str = "m-a") -> Any:
    counts = {
        "llm_calls": calls,
        "input_tokens": tokens_in,
        "output_tokens": tokens_out,
        "cache_hits": 0,
    }
    return {**counts, "by_role": {"query": counts}, "by_model": {model: counts}}


def _run(
    scores: dict[str, float],
    strategy: str,
    *,
    calls: int = 2,
    tokens: int = 100,
    latency: float = 1.0,
    usage: bool = True,
    model: str = "m-a",
) -> tuple[list[EvaluationReport], list[EvaluationResult]]:
    reports = [
        EvaluationReport(
            query_id=qid,
            evaluator_type=EvaluatorType.ANSWER_MATCH,
            metrics=[
                EvaluationMetric(metric_type=EvaluationMetricType.TOKEN_F1, value=v)
            ],
            evaluation_time=datetime(2026, 1, 1),
        )
        for qid, v in scores.items()
    ]
    results = [
        EvaluationResult(
            query_id=qid,
            question="?",
            generated_answer="a",
            ground_truth="",
            search_strategy=strategy,
            metadata={"search_strategy": strategy},
            response_time=latency + i,
            category="1hop" if i % 2 else "2hop",
            usage=_usage(calls, tokens + i, 10, model) if usage else None,
        )
        for i, qid in enumerate(scores)
    ]
    return reports, results


@pytest.fixture
def small_gates(monkeypatch: pytest.MonkeyPatch) -> None:
    """Gates read the 4-query fixtures below (a gate needs 10 pairs)."""
    monkeypatch.setattr(gates_module, "MIN_GATE_PAIRS", 1)


_BASE = {"q1": 0.8, "q2": 0.6, "q3": 0.9, "q4": 0.5}
_WORSE = {"q1": 0.4, "q2": 0.3, "q3": 0.5, "q4": 0.2}


class TestCostBlock:
    def test_per_query_distributions_and_paired_deltas(self) -> None:
        cost = cost_comparison(
            {
                "local": [_run(_BASE, "local", calls=2, tokens=100)],
                "mix": [_run(_BASE, "mix", calls=3, tokens=150, latency=2.0)],
            },
            resamples=2000,
        )
        local = cost["strategies"]["local"]
        assert local["llm_calls_per_query"] == {"mean": 2.0, "p50": 2.0, "p95": 2.0}
        # input 100..103 + output 10 per answer.
        assert local["total_tokens_per_query"]["mean"] == pytest.approx(111.5)
        assert local["latency_seconds"]["p50"] == pytest.approx(2.5)
        assert local["latency_seconds"]["p95"] == pytest.approx(3.85)
        assert local["totals"]["llm_calls"] == 8
        assert local["usd_per_query"] is None and local["usd_total"] is None
        delta = cost["deltas_vs_baseline"]["mix"]
        assert delta["usage/llm_calls"]["mean_delta"] == 1.0
        assert delta["usage/total_tokens"]["mean_delta"] == 50.0
        assert delta["usage/total_tokens"]["ci_low"] == 50.0
        assert delta["latency/response_time_seconds"]["mean_delta"] == 1.0
        assert cost["warnings"] == []

    def test_prices_give_a_usd_estimate_and_unpriced_models_are_named(self) -> None:
        prices = {
            "m-a": ModelPrice(
                input_per_million_tokens=3.0, output_per_million_tokens=15.0
            )
        }
        cost = cost_comparison(
            {
                "local": [_run({"q1": 1.0}, "local", tokens=1000)],
                "mix": [_run({"q1": 1.0}, "mix", tokens=1000, model="m-b")],
            },
            prices=prices,
            resamples=2000,
        )
        usd = 1000 * 3.0 / 1e6 + 10 * 15.0 / 1e6
        assert cost["strategies"]["local"]["usd_per_query"]["mean"] == pytest.approx(
            usd
        )
        assert cost["strategies"]["local"]["usd_total"] == pytest.approx(usd)
        assert cost["strategies"]["mix"]["usd_per_query"] is None
        assert cost["strategies"]["mix"]["usd_total"] is None
        assert "usage/cost_usd" not in cost["deltas_vs_baseline"]["mix"]
        (warning,) = cost["warnings"]
        assert "m-b" in warning and "models.prices" in warning
        assert cost["prices"]["m-a"]["input_per_million_tokens"] == 3.0

    def test_cache_tokens_are_priced_at_their_own_rates(self) -> None:
        # input_tokens includes the cache reads and writes; they were priced
        # at the input rate, over-stating a cached run's cost.
        from unified_kg_rag.domain.models import LLMUsage

        counts = {
            "llm_calls": 1,
            "input_tokens": 1_000_000,
            "output_tokens": 100_000,
            "cache_read_input_tokens": 600_000,
            "cache_write_input_tokens": 100_000,
        }
        used = LLMUsage(**counts, by_model={"m-a": counts})
        rates = {"input_per_million_tokens": 2.0, "output_per_million_tokens": 10.0}
        cached = ModelPrice(
            **rates,
            cache_read_per_million_tokens=0.2,
            cache_write_per_million_tokens=2.5,
        )
        usd, unpriced = usage_cost_usd(used, {"m-a": cached})
        assert unpriced == set()
        assert usd == pytest.approx(0.3 * 2.0 + 0.6 * 0.2 + 0.1 * 2.5 + 0.1 * 10.0)
        # Without cache rates every input token is priced as input, as before.
        plain, _ = usage_cost_usd(used, {"m-a": ModelPrice(**rates)})
        assert plain == pytest.approx(1.0 * 2.0 + 0.1 * 10.0)

    def test_rerank_search_units_are_priced_and_an_unpriced_reranker_named(
        self,
    ) -> None:
        from unified_kg_rag.domain.models import LLMUsage

        llm = {"llm_calls": 1, "input_tokens": 1_000_000, "output_tokens": 0}
        rerank = {"rerank_calls": 3, "rerank_search_units": 4}
        used = LLMUsage(**llm, **rerank, by_model={"m-a": llm, "reranker": rerank})
        llm_price = ModelPrice(
            input_per_million_tokens=2.0, output_per_million_tokens=10.0
        )
        usd, unpriced = usage_cost_usd(
            used,
            {
                "m-a": llm_price,
                "reranker": ModelPrice(per_thousand_rerank_search_units=2.0),
            },
        )
        assert unpriced == set()
        assert usd == pytest.approx(2.0 + 4 * 2.0 / 1000)
        # A reranker without a price leaves the answer unpriced, as a model.
        assert usage_cost_usd(used, {"m-a": llm_price}) == (None, {"reranker"})

    def test_no_usd_delta_against_a_run_that_metered_no_rerank(self) -> None:
        """Regression: a baseline saved before rerank requests were metered
        priced none, so the USD delta credited the strategy with its
        rerank cost."""
        from unified_kg_rag.domain.models import LLMUsage

        prices = {
            "m-a": ModelPrice(
                input_per_million_tokens=3.0, output_per_million_tokens=15.0
            ),
            "reranker": ModelPrice(per_thousand_rerank_search_units=2.0),
        }
        old = _run({"q1": 1.0}, "local", tokens=1000)
        new = _run({"q1": 1.0}, "mix", tokens=1000)
        llm = new[1][0].usage.by_model["m-a"].model_dump()
        rerank = {"rerank_calls": 1, "rerank_search_units": 1}
        new[1][0].usage = LLMUsage(
            **{**llm, **rerank},
            by_model={"m-a": llm, "reranker": rerank},
        )
        runs = {"baseline:local": [old], "mix": [new]}
        both = cost_comparison(runs, prices=prices, resamples=2000)
        assert "usage/cost_usd" in both["deltas_vs_baseline"]["mix"]
        cost = cost_comparison(
            runs, prices=prices, unmetered_usage={"baseline:local"}, resamples=2000
        )
        assert "usage/cost_usd" not in cost["deltas_vs_baseline"]["mix"]
        # The other measures still pair, and each side keeps its own USD.
        assert "usage/llm_calls" in cost["deltas_vs_baseline"]["mix"]
        assert cost["strategies"]["mix"]["usd_total"] is not None
        (warning,) = cost["warnings"]
        assert "baseline:local" in warning and "usage_schema 4" in warning
        # Every side unmetered: like with like, no warning.
        same = cost_comparison(
            runs,
            prices=prices,
            unmetered_usage={"baseline:local", "mix"},
            resamples=2000,
        )
        assert "usage/cost_usd" in same["deltas_vs_baseline"]["mix"]
        assert same["warnings"] == []

    def test_runs_without_a_usage_schema_meter_no_rerank(self) -> None:
        assert usage_unmetered(
            [
                ("old", {"answer_scoring": None}),
                ("v1", {"usage_schema": 1}),
                # 2 counted one search unit per 100 documents, too few for
                # long ones: its USD is not compared with a 3 run's.
                ("v2", {"usage_schema": 2}),
                # 3 counted no embedding request.
                ("v3", {"usage_schema": 3}),
                ("now", {"usage_schema": 4}),
                ("unknown", None),
            ]
        ) == {"old", "v1", "v2", "v3"}

    def test_embedding_requests_are_described_and_priced_when_priced(self) -> None:
        from unified_kg_rag.domain.models import LLMUsage

        def with_embeddings(run: Any, calls: int, tokens: int) -> Any:
            for result in run[1]:
                llm = result.usage.by_model["m-a"].model_dump()
                embed = {"embedding_calls": calls, "embedding_input_tokens": tokens}
                result.usage = LLMUsage(
                    **{**llm, **embed}, by_model={"m-a": llm, "embedder": embed}
                )
            return run

        runs = {
            "local": [with_embeddings(_run({"q1": 1.0}, "local"), 2, 300)],
            "mix": [with_embeddings(_run({"q1": 1.0}, "mix"), 5, 900)],
        }
        llm_only = {
            "m-a": ModelPrice(
                input_per_million_tokens=1.0, output_per_million_tokens=2.0
            )
        }
        cost = cost_comparison(runs, prices=llm_only, resamples=2000)
        assert cost["strategies"]["mix"]["embedding_calls_per_query"]["mean"] == 5
        assert cost["strategies"]["local"]["embedding_input_tokens_per_query"] == {
            "mean": 300.0,
            "p50": 300.0,
            "p95": 300.0,
        }
        # Not a tested measure: the cost family keeps its tests.
        assert not any("embedding" in key for key in cost["deltas_vs_baseline"]["mix"])
        # Unpriced embeddings are left out of the USD, which stays known.
        assert cost["strategies"]["mix"]["usd_total"] is not None
        assert any(
            "embedding_per_million_tokens for embedder" in w for w in cost["warnings"]
        )
        priced = cost_comparison(
            runs,
            prices={
                **llm_only,
                "embedder": ModelPrice(embedding_per_million_tokens=10.0),
            },
            resamples=2000,
        )
        added = (
            priced["strategies"]["mix"]["usd_total"]
            - cost["strategies"]["mix"]["usd_total"]
        )
        assert added == pytest.approx(900 * 10.0 / 1e6)
        assert not any("embedding_per_million_tokens" in w for w in priced["warnings"])

    def test_a_price_entry_must_name_what_it_prices(self) -> None:
        from pydantic import ValidationError

        # A missing token price never costs $0: it is refused at load.
        for entry in (
            {},
            {"input_per_million_tokens": 1.0},
            {"cache_read_per_million_tokens": 0.1},
        ):
            with pytest.raises(ValidationError, match="model price sets"):
                ModelPrice(**entry)
        assert ModelPrice(input_per_million_tokens=1.0, output_per_million_tokens=2.0)
        assert ModelPrice(per_thousand_rerank_search_units=2.0)
        # A rerank-only entry does not price a language model's calls.
        from unified_kg_rag.domain.models import LLMUsage

        llm = {"llm_calls": 1, "input_tokens": 10, "output_tokens": 1}
        used = LLMUsage(**llm, by_model={"m-a": llm})
        rerank_only = {"m-a": ModelPrice(per_thousand_rerank_search_units=2.0)}
        assert usage_cost_usd(used, rerank_only) == (None, {"m-a"})

    def test_results_saved_before_usage_have_latency_only(self) -> None:
        comparison = paired_comparison(
            {
                "local": [_run(_BASE, "local", usage=False)],
                "mix": [_run(_BASE, "mix", usage=False)],
            },
            resamples=2000,
        )
        cost = comparison["cost"]
        assert cost["strategies"]["local"]["llm_calls_per_query"] is None
        assert list(cost["deltas_vs_baseline"]["mix"]) == [
            "latency/response_time_seconds"
        ]
        assert comparison["warnings"] == []
        # Usage on one side only is not paired, and says so.
        mixed = paired_comparison(
            {
                "local": [_run(_BASE, "local", usage=False)],
                "mix": [_run(_BASE, "mix")],
            },
            resamples=2000,
        )
        (warning,) = mixed["warnings"]
        assert warning.startswith("No usage records in the results of local ")
        assert "usage/llm_calls" not in mixed["cost"]["deltas_vs_baseline"]["mix"]


class TestGates:
    def test_parse(self) -> None:
        gate = parse_gate("answer_match/token_f1:ci_high<-0.02")
        assert (gate.measure, gate.stat, gate.op, gate.value) == (
            "answer_match/token_f1",
            "ci_high",
            "<",
            -0.02,
        )
        assert parse_gate("usage/total_tokens:mean_delta >= 1e3").value == 1000.0
        for bad in ("token_f1<0", "a/b:median<0", "a/b:ci_high<", "a/b:ci_high=0"):
            with pytest.raises(ValueError):
                parse_gate(bad)

    def test_a_supported_regression_breaches_and_missing_data_fails(
        self, small_gates: None
    ) -> None:
        comparison = paired_comparison(
            {
                "local": [_run(_BASE, "local")],
                "mix": [_run(_WORSE, "mix", tokens=400)],
            },
            resamples=2000,
        )
        f1 = parse_gate("answer_match/token_f1:ci_high<-0.02")
        tokens = parse_gate("usage/total_tokens:mean_delta>100")
        absent = parse_gate("retrieval/hit_at_k:ci_high<0")
        breaches = gate_breaches(comparison, [f1, tokens, absent])
        assert len(breaches) == 3
        assert breaches[0].startswith("mix: answer_match/token_f1 ci_high -")
        assert "usage/total_tokens mean_delta +300" in breaches[1]
        assert "no paired delta of 'retrieval/hit_at_k'" in breaches[2]
        assert (
            gate_breaches(comparison, [parse_gate("answer_match/token_f1:ci_low>0")])
            == []
        )

    def test_a_delta_over_too_few_pairs_fails_every_gate(self) -> None:
        # One pair gives a zero-width interval at its own delta, so
        # ci_high<-0.02 passed silently on a single improved query.
        one = paired_comparison(
            {
                "local": [_run({"q1": 0.5}, "local")],
                "mix": [_run({"q1": 0.9}, "mix")],
            },
            resamples=2000,
        )
        delta = one["deltas_vs_baseline"]["mix"]["answer_match/token_f1"]
        assert delta["ci_low"] == delta["ci_high"]
        gates = [
            parse_gate("answer_match/token_f1:ci_high<-0.02"),
            parse_gate("usage/total_tokens:mean_delta>500"),
        ]
        breaches = gate_breaches(one, gates)
        assert len(breaches) == 2
        assert "pairs 1 queries, fewer than the 10 a gate needs" in breaches[0]
        assert "'usage/total_tokens' delta pairs 1 queries" in breaches[1]
        ten = {f"q{i}": 0.5 for i in range(10)}
        enough = paired_comparison(
            {"local": [_run(ten, "local")], "mix": [_run(ten, "mix")]}, resamples=2000
        )
        assert gate_breaches(enough, gates) == []

    @staticmethod
    def _per_strategy_baselines(**baseline_mix: Any) -> dict[str, Any]:
        """A --baseline-results comparison: mix pairs with baseline:mix, not
        with the first baseline (``baseline``), which is clean."""
        delta = {"pairs": 20, "mean_delta": 0.0, "ci_low": -0.1, "ci_high": 0.1}
        clean = {"answers_without_usage": 0, "failed_answers": 0}
        return {
            "baseline": "baseline:local",
            "baselines": {"local": "baseline:local", "mix": "baseline:mix"},
            "strategies": {
                "baseline:local": {"failed_metrics": {}},
                "baseline:mix": {
                    "failed_metrics": baseline_mix.pop("failed_metrics", {})
                },
                "mix": {"failed_metrics": {}},
            },
            "deltas_vs_baseline": {"mix": {"answer_match/token_f1": dict(delta)}},
            "cost": {
                "strategies": {
                    "baseline:local": dict(clean),
                    "baseline:mix": {**clean, **baseline_mix},
                    "mix": dict(clean),
                },
                "deltas_vs_baseline": {"mix": {"usage/total_tokens": dict(delta)}},
            },
        }

    def test_each_check_reads_the_strategys_own_baseline(self) -> None:
        # Each check read the strategy's baseline from "baselines", falling
        # back to the first one; reading the first one always passed here.
        tokens = [parse_gate("usage/total_tokens:mean_delta>1000")]
        f1 = [parse_gate("answer_match/token_f1:ci_high<-0.5")]
        unmeasured = self._per_strategy_baselines(answers_without_usage=3)
        (breach,) = gate_breaches(unmeasured, tokens)
        assert "answers without a value of 'usage/total_tokens' (baseline:mix 3)" in (
            breach
        )
        failed = self._per_strategy_baselines(failed_answers=2)
        (breach,) = gate_breaches(failed, tokens)
        assert "failed answers differ (baseline:mix 2, mix 0)" in breach
        scored = self._per_strategy_baselines(
            failed_metrics={"answer_match/token_f1": 2}
        )
        (breach,) = gate_breaches(scored, f1)
        assert "different numbers of answers (baseline:mix 2, mix 0)" in breach
        clean = self._per_strategy_baselines()
        assert gate_breaches(clean, [*tokens, *f1]) == []


def _judged(
    scores: dict[str, float | None],
) -> tuple[list[EvaluationReport], list[EvaluationResult]]:
    """One ragas run; a ``None`` score is a judge that failed on the query."""
    reports = [
        EvaluationReport(
            query_id=qid,
            evaluator_type=EvaluatorType.RAGAS,
            metrics=(
                []
                if value is None
                else [
                    EvaluationMetric(
                        metric_type=EvaluationMetricType.FAITHFULNESS, value=value
                    )
                ]
            ),
            metadata=(
                {"failed_metrics": {"faithfulness": "uncomputable (NaN)"}}
                if value is None
                else {}
            ),
        )
        for qid, value in scores.items()
    ]
    results = [
        EvaluationResult(
            query_id=qid, question="?", generated_answer="a", ground_truth="g"
        )
        for qid in scores
    ]
    return reports, results


class TestFailedScores:
    """A judge failure leaves the query out of the metric's delta."""

    def _comparison(self) -> dict[str, Any]:
        queries = [f"q{i}" for i in range(12)]
        # The judge fails on the four queries where mix would score 0.0.
        candidate = {q: (None if i < 4 else 0.7) for i, q in enumerate(queries)}
        return paired_comparison(
            {
                "local": [_judged(dict.fromkeys(queries, 0.6))],
                "mix": [_judged(candidate)],
            },
            resamples=2000,
        )

    def test_counted_warned_and_fail_the_metric_gates(self) -> None:
        comparison = self._comparison()
        assert comparison["strategies"]["mix"]["failed_metrics"] == {
            "ragas/faithfulness": 4
        }
        assert comparison["strategies"]["local"]["failed_metrics"] == {}
        delta = comparison["deltas_vs_baseline"]["mix"]["ragas/faithfulness"]
        assert (delta["pairs"], delta["unpaired"]) == (8, 4)
        (warning,) = comparison["warnings"]
        assert warning.startswith(
            "ragas/faithfulness could not be scored on different numbers of "
            "answers (local 0, mix 4)"
        )
        # Before, both gates passed on the 8 queries the judge scored.
        for condition in (
            "ragas/faithfulness:ci_high<0",
            "ragas/faithfulness:mean_delta<0",
        ):
            (breach,) = gate_breaches(comparison, [parse_gate(condition)])
            assert "could not be scored on different numbers" in breach
        # A cost gate does not read the metric's failures.
        (cost,) = gate_breaches(
            comparison, [parse_gate("latency/response_time_seconds:mean_delta>1")]
        )
        assert "could not be scored" not in cost

    def test_the_tables_show_pairs_and_unpaired(self) -> None:
        text = comparison_markdown(self._comparison())
        assert "+0.100 [+0.100, +0.100] (8 pairs, 4 unpaired)" in text


# --- run-eval --from-results / --baseline-results ------------------------------


def _save(
    directory: Path,
    strategy: str,
    run: tuple[list[EvaluationReport], list[EvaluationResult]],
    *,
    stamp: str,
    order: list[str],
    started: datetime,
    scoring: dict[str, Any] | None = None,
    answer_model: str = "m-a",
    manifest: dict[str, Any] | None = None,
) -> None:
    """Write a run's files as EvaluationManager.save_results names them."""
    directory.mkdir(parents=True, exist_ok=True)
    reports, results = run
    stem = f"{strategy}_{stamp}"
    summary = EvaluationSummary(
        total_queries=len(results),
        successful_evaluations=len(results),
        failed_evaluations=0,
        evaluation_start_time=started,
        evaluation_end_time=started + timedelta(seconds=1),
        run_manifest={
            "cli_args": {"search_strategy": order},
            "answer_scoring": scoring or _SCORING,
            "dataset": {"content_sha256": "d" * 64},
            "models": {"answer_generation": answer_model},
            **(manifest or {}),
        },
    )
    for kind, data in (
        ("results", [r.model_dump() for r in results]),
        ("reports", [r.model_dump() for r in reports]),
        ("summary", summary.model_dump()),
    ):
        (directory / f"evaluation_{kind}_{stem}.json").write_text(
            json.dumps(data, default=str), encoding="utf-8"
        )


_T0 = datetime(2026, 1, 1, 9, 0, 0)


def _saved_comparison(
    directory: Path, candidate: dict[str, float], answer_model: str = "m-a"
) -> None:
    order = ["local", "mix"]
    _save(
        directory,
        "local",
        _run(_BASE, "local"),
        stamp="20260101_090000_aaaaaaaa",
        order=order,
        started=_T0,
        answer_model=answer_model,
    )
    _save(
        directory,
        "mix",
        _run(candidate, "mix", tokens=300),
        stamp="20260101_090100_bbbbbbbb",
        order=order,
        started=_T0 + timedelta(minutes=1),
        answer_model=answer_model,
    )


def _cli(argv: list[str], config: Config | None = None) -> tuple[int, dict[str, Any]]:
    args = run_evaluation.CommandLineInterface().parser.parse_args(
        [*argv, "--output-format", "json"]
    )
    buffer = io.StringIO()
    with contextlib.redirect_stdout(buffer):
        code = asyncio.run(
            run_evaluation.EvaluationRunner(args, None, config or Config()).run()
        )
    out = buffer.getvalue()
    return code, json.loads(out[out.find("{") :])


def test_from_results_rebuilds_the_comparison_without_a_chain(tmp_path: Path) -> None:
    saved = tmp_path / "runs"
    _saved_comparison(saved, _WORSE)
    code, out = _cli(
        ["--from-results", str(saved), "--output-directory", str(tmp_path / "out")]
    )
    assert code == 0
    comparison = out["comparison"]
    expected = adjust_for_multiplicity(
        paired_comparison(
            {
                "local": [_run(_BASE, "local")],
                "mix": [_run(_WORSE, "mix", tokens=300)],
            },
            categories={"q1": "2hop", "q2": "1hop", "q3": "2hop", "q4": "1hop"},
            resamples=2000,
        )
    )
    assert comparison["baseline"] == "local"
    assert json.dumps(comparison["deltas_vs_baseline"], sort_keys=True) == json.dumps(
        expected["deltas_vs_baseline"], sort_keys=True
    )
    # Categories come back from the results.
    assert set(comparison["deltas_by_category"]["mix"]) == {"1hop", "2hop"}
    assert (
        comparison["cost"]["deltas_vs_baseline"]["mix"]["usage/input_tokens"][
            "mean_delta"
        ]
        == 200.0
    )
    assert comparison["sources"]["from_results"] == [str(saved)]
    assert [r["strategy"] for r in out["runs"]] == ["local", "mix"]
    # The comparison is exported next to its JSON.
    out_dir = tmp_path / "out"
    (csv_path,) = out_dir.rglob("evaluation_comparison_*.csv")
    rows = list(csv.DictReader(csv_path.open(encoding="utf-8")))
    f1 = [r for r in rows if r["measure"] == "answer_match/token_f1"]
    assert {r["query_id"] for r in f1} == set(_BASE)
    q1 = next(r for r in f1 if r["query_id"] == "q1")
    assert (q1["baseline_value"], q1["value"], q1["delta"], q1["category"]) == (
        "0.8",
        "0.4",
        "-0.4",
        "2hop",
    )
    assert any(r["measure"] == "usage/llm_calls" for r in rows)
    (md,) = out_dir.rglob("evaluation_comparison_*.md")
    text = md.read_text(encoding="utf-8")
    assert "# Paired comparison vs `local`" in text
    assert "## Cost per query (mean / p50 / p95)" in text


def test_a_regression_gate_exits_1_and_a_clean_run_passes(
    tmp_path: Path, small_gates: None
) -> None:
    regressed, clean = tmp_path / "regressed", tmp_path / "clean"
    _saved_comparison(regressed, _WORSE)
    _saved_comparison(clean, _BASE)
    gate = ["--fail-if", "answer_match/token_f1:ci_high<-0.02"]
    code, out = _cli(
        [
            "--from-results",
            str(regressed),
            *gate,
            "--output-directory",
            str(tmp_path / "o1"),
        ]
    )
    assert code == 1
    (failure,) = out["gate_failures"]
    assert failure.startswith("mix: answer_match/token_f1 ci_high")
    assert out["comparison"]["gates"]["conditions"] == [
        "answer_match/token_f1:ci_high<-0.02"
    ]
    code, out = _cli(
        [
            "--from-results",
            str(clean),
            *gate,
            "--output-directory",
            str(tmp_path / "o2"),
        ]
    )
    assert (code, out["gate_failures"]) == (0, [])


def test_run_eval_exits_1_on_a_regression_rebuilt_from_saved_results(
    tmp_path: Path, small_gates: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The CLI entry point's exit status is what a CI script gates on: a
    # failed gate exits 1 and a clean run exits 0, with no chain built.
    def no_chain(*_args: object) -> None:
        raise AssertionError("--from-results built a chain")

    monkeypatch.setattr(run_evaluation, "GraphRAGChain", no_chain, raising=False)
    regressed, clean = tmp_path / "regressed", tmp_path / "clean"
    _saved_comparison(regressed, _WORSE)
    _saved_comparison(clean, _BASE)

    def run_eval(saved: Path, out: Path) -> None:
        argv = ["run-eval", "--from-results", str(saved), "--output-format", "json"]
        argv += ["--fail-if", "answer_match/token_f1:ci_high<-0.02"]
        monkeypatch.setattr("sys.argv", [*argv, "--output-directory", str(out)])
        with contextlib.redirect_stdout(io.StringIO()):
            run_evaluation.main()

    with pytest.raises(SystemExit) as exc:
        run_eval(regressed, tmp_path / "o1")
    assert exc.value.code == 1
    run_eval(clean, tmp_path / "o2")  # returns: exit status 0


def test_strategy_order_and_selection(tmp_path: Path) -> None:
    saved = tmp_path / "runs"
    _saved_comparison(saved, _WORSE)
    code, out = _cli(
        [
            "--from-results",
            str(saved),
            "--search-strategy",
            "mix,local",
            "--output-directory",
            str(tmp_path / "o"),
        ]
    )
    assert (code, out["comparison"]["baseline"]) == (0, "mix")
    with pytest.raises(
        run_evaluation.InvalidDatasetError, match="no saved results for strategy naive"
    ):
        _cli(["--from-results", str(saved), "--search-strategy", "local,naive"])


def test_baseline_results_compare_and_refuse_other_answer_scoring(
    tmp_path: Path,
) -> None:
    earlier, later = tmp_path / "earlier", tmp_path / "later"
    _save(
        earlier,
        "local",
        _run(_BASE, "local"),
        stamp="20260101_090000_aaaaaaaa",
        order=["local"],
        started=_T0,
    )
    _save(
        later,
        "local",
        _run(_WORSE, "local"),
        stamp="20260102_090000_cccccccc",
        order=["local"],
        started=_T0 + timedelta(days=1),
    )
    code, out = _cli(
        [
            "--from-results",
            str(later),
            "--baseline-results",
            str(earlier),
            "--fail-if",
            "answer_match/token_f1:mean_delta<-0.1",
            "--output-directory",
            str(tmp_path / "o"),
        ]
    )
    comparison = out["comparison"]
    assert comparison["baseline"] == "baseline:local"
    assert list(comparison["deltas_vs_baseline"]) == ["local"]
    assert code == 1

    other = tmp_path / "other-span"
    _save(
        other,
        "local",
        _run(_WORSE, "local"),
        stamp="20260103_090000_dddddddd",
        order=["local"],
        started=_T0,
        scoring={"answer_span": "full", "answer_normalization": "default"},
    )
    with pytest.raises(
        run_evaluation.InvalidDatasetError, match="different answer_scoring"
    ):
        _cli(["--from-results", str(other), "--baseline-results", str(earlier)])


@pytest.mark.parametrize(
    ("saved_scoring", "refused"),
    [({}, False), ({"token_f1_tokens": "script_aware_v2"}, True)],
    ids=["this reader", "0.4.0"],
)
async def test_a_baseline_is_checked_against_the_dataset_before_any_answer(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    saved_scoring: dict[str, str],
    refused: bool,
) -> None:
    """A baseline whose answers another reader scored is refused before any
    answer is generated."""
    question = "Who ships the widgets?"
    earlier = tmp_path / "earlier"
    _save(
        earlier,
        "local",
        _run(_BASE, "local"),
        stamp="20260101_090000_aaaaaaaa",
        order=["local"],
        started=_T0,
        scoring={**answer_scoring(Config()), **saved_scoring},
    )
    data = tmp_path / "eval.json"
    data.write_text(
        json.dumps([{"id": "q1", "question": question, "answer": "Vendor"}]),
        encoding="utf-8",
    )
    answered: list[str] = []

    class _Chain:
        async def ainvoke(self, inputs: dict, config: Any = None) -> dict:
            answered.append(inputs["query"])
            meta = {"search_strategy": "local", "processing_time": 0.1}
            return {"answer": "Vendor", "sources": [], "metadata": meta}

    monkeypatch.setattr(run_evaluation, "display_ascii_art", lambda **_: None)
    config = Config()
    config.evaluation.enabled_evaluators = [EvaluatorType.ANSWER_MATCH]
    args = run_evaluation.CommandLineInterface().parser.parse_args(
        [
            "--data-path",
            str(data),
            "--baseline-results",
            str(earlier),
            "--search-strategy",
            "local",
            "--output-directory",
            str(tmp_path / "out"),
        ]
    )
    runner = run_evaluation.EvaluationRunner(args, _Chain(), config)  # type: ignore[arg-type]
    if refused:
        with pytest.raises(
            run_evaluation.InvalidDatasetError, match="'script_aware_v2' by the"
        ):
            await runner.run()
        assert answered == []
    else:
        await runner.run()
        assert question in answered


def test_saved_runs_need_their_reports(tmp_path: Path) -> None:
    saved = tmp_path / "runs"
    _saved_comparison(saved, _WORSE)
    next(saved.rglob("evaluation_reports_mix_*")).unlink()
    with pytest.raises(Exception, match="has no reports file"):
        load_saved_runs([saved])
    empty = tmp_path / "empty"
    (empty / "run_1").mkdir(parents=True)
    with pytest.raises(Exception, match="holds no evaluation_results"):
        load_saved_runs([empty])


@pytest.mark.parametrize(
    ("argv", "message"),
    [
        (["--from-results", "d", "--repeats", "2"], "--repeats does not apply"),
        (
            ["--from-results", "d", "--evaluators", "retrieval"],
            "--evaluators does not apply",
        ),
        (
            ["--from-results", "d", "--run-order", "sequential"],
            "--run-order does not apply",
        ),
        (
            ["--from-results", "d", "--repeat-extractions", "reuse"],
            "--repeat-extractions does not apply",
        ),
        (
            ["--data-path", "x.json", "--fail-if", "a/b:ci_high<0"],
            "--fail-if needs a comparison",
        ),
    ],
)
def test_usage_errors(argv: list[str], message: str, capsys) -> None:
    args = run_evaluation.CommandLineInterface().parser.parse_args(argv)
    with pytest.raises(SystemExit) as exc:
        run_evaluation.EvaluationRunner(args, None, Config())
    assert exc.value.code == 2
    assert message in capsys.readouterr().err


@pytest.mark.parametrize(
    ("argv", "message"),
    [
        (["--data-path", "x.json", "--from-results", "d"], "not allowed with"),
        ([], "one of the arguments --data-path --from-results is required"),
    ],
)
def test_one_input_is_required(argv: list[str], message: str, capsys) -> None:
    with pytest.raises(SystemExit) as exc:
        run_evaluation.CommandLineInterface().parser.parse_args(argv)
    assert exc.value.code == 2
    assert message in capsys.readouterr().err


def test_from_results_rejudges_with_another_model(tmp_path: Path, monkeypatch) -> None:
    saved = tmp_path / "runs"
    _saved_comparison(saved, _WORSE)
    judged: list[str] = []

    class _Judge:
        def __init__(self, config: Config, providers: Any = None) -> None:
            judged.append(config.model_id(run_evaluation.ModelRole.EVALUATION))

        async def acompare(self, baseline: Any, candidate: Any) -> dict[str, Any]:
            return {
                "judged": len(candidate),
                "failed": 0,
                "criteria": {},
                "candidate_errors": 0,
                "baseline_errors": 0,
            }

    monkeypatch.setattr(run_evaluation, "PairwiseJudge", _Judge)
    code, out = _cli(
        [
            "--from-results",
            str(saved),
            "--pairwise-judge",
            "--judge-model",
            "vendor.judge-v2",
            "--output-directory",
            str(tmp_path / "o"),
        ]
    )
    assert code == 0 and judged == ["vendor.judge-v2"]
    comparison = out["comparison"]
    assert comparison["pairwise_judge_model"] == "vendor.judge-v2"
    assert comparison["pairwise_vs_baseline"]["mix"]["judged"] == 4
    # The saved answers came from m-a: not the judge, so no self-preference.
    assert not any("judge is the answer model" in w for w in comparison["warnings"])


class _RecordingJudge:
    judged: list[str] = []

    def __init__(self, config: Config, providers: Any = None) -> None:
        type(self).judged.append(config.model_id(run_evaluation.ModelRole.EVALUATION))

    async def acompare(self, baseline: Any, candidate: Any) -> dict[str, Any]:
        return {
            "judged": len(candidate),
            "failed": 0,
            "criteria": {},
            "candidate_errors": 0,
            "baseline_errors": 0,
        }


@pytest.mark.parametrize("judge_wrote", ["candidates", "baseline"])
def test_the_default_judge_falls_back_from_the_saved_answer_model(
    tmp_path: Path, monkeypatch, judge_wrote: str
) -> None:
    # Saved answers came from the default judge's model: judging them with it
    # would favour them. A configured judge is kept (the test above).
    judge_model = f"global.{JUDGE_MODEL_ID}"
    saved, earlier = tmp_path / "runs", tmp_path / "earlier"
    args = ["--from-results", str(saved), "--pairwise-judge"]
    if judge_wrote == "candidates":
        _saved_comparison(saved, _WORSE, answer_model=judge_model)
    else:
        _saved_comparison(saved, _WORSE)
        _save(
            earlier,
            "local",
            _run(_BASE, "local"),
            stamp="20251231_090000_eeeeeeee",
            order=["local"],
            started=_T0 - timedelta(days=1),
            answer_model=judge_model,
        )
        args += ["--baseline-results", str(earlier)]
    monkeypatch.setattr(_RecordingJudge, "judged", [])
    monkeypatch.setattr(run_evaluation, "PairwiseJudge", _RecordingJudge)
    code, out = _cli([*args, "--output-directory", str(tmp_path / "o")])
    assert code == 0 and _RecordingJudge.judged == [DEFAULT_MODEL_ID]
    assert out["comparison"]["pairwise_judge_model"] == DEFAULT_MODEL_ID


def test_a_re_judge_without_the_pairwise_judge_names_no_judge(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    # --from-results answers nothing, so the ragas/assertion judges score
    # nothing: no LLM judge is chosen or logged.
    import logging

    saved = tmp_path / "runs"
    _saved_comparison(saved, _WORSE)
    config = Config()
    config.evaluation.enabled_evaluators = [EvaluatorType.RAGAS]
    args = run_evaluation.CommandLineInterface().parser.parse_args(
        ["--from-results", str(saved)]
    )
    with caplog.at_level(logging.INFO):
        run_evaluation.EvaluationRunner(args, None, config)
    assert not any("LLM judge" in r.getMessage() for r in caplog.records)


# --- per-strategy baselines, failed answers in cost, pooling checks ---------


def _saved_strategies(
    directory: Path, runs: dict[str, dict[str, float]], day: int = 0, **manifest: Any
) -> None:
    """Save one run per strategy, listed in that order."""
    order = list(runs)
    before = set(directory.rglob("evaluation_summary_*.json"))
    for i, (strategy, scores) in enumerate(runs.items()):
        _save(
            directory,
            strategy,
            _run(scores, strategy),
            stamp=f"2026010{day + 1}_09{i:02d}00_{'abcdef01'[i] * 8}",
            order=order,
            started=_T0 + timedelta(days=day, minutes=i),
        )
    if manifest:
        for path in set(directory.rglob("evaluation_summary_*.json")) - before:
            data = json.loads(path.read_text(encoding="utf-8"))
            data["run_manifest"].update(manifest)
            path.write_text(json.dumps(data), encoding="utf-8")


def test_baseline_results_pair_each_strategy_with_its_own(
    tmp_path: Path, small_gates: None
) -> None:
    # Before, every strategy was compared with the baseline's first one, so
    # a regression of mix against the earlier mix passed the gate.
    earlier, later = tmp_path / "earlier", tmp_path / "later"
    _saved_strategies(earlier, {"local": _BASE, "mix": _BASE})
    _saved_strategies(later, {"local": _BASE, "mix": _WORSE, "naive": _BASE}, day=1)
    code, out = _cli(
        [
            "--from-results",
            str(later),
            "--baseline-results",
            str(earlier),
            "--fail-if",
            "answer_match/token_f1:mean_delta<-0.1",
            "--output-directory",
            str(tmp_path / "o"),
        ]
    )
    comparison = out["comparison"]
    assert comparison["baselines"] == {
        "local": "baseline:local",
        "mix": "baseline:mix",
        "naive": "baseline:local",
    }
    assert list(comparison["strategies"]) == [
        "baseline:local",
        "local",
        "baseline:mix",
        "mix",
        "naive",
    ]
    f1 = "answer_match/token_f1"
    assert comparison["deltas_vs_baseline"]["local"][f1]["mean_delta"] == 0.0
    assert comparison["deltas_vs_baseline"]["mix"][f1]["mean_delta"] == (
        pytest.approx(-0.35)
    )
    assert set(comparison["cost"]["deltas_vs_baseline"]) == {"local", "mix", "naive"}
    assert (code, out["gate_failures"]) == (
        1,
        ["mix: answer_match/token_f1 mean_delta -0.35 < -0.1"],
    )
    # naive has no earlier run: the first strategy's, and a warning.
    (warning,) = [w for w in comparison["warnings"] if "has no run of" in w]
    assert "naive" in warning and "baseline:local" in warning
    (md,) = (tmp_path / "o").rglob("evaluation_comparison_*.md")
    text = md.read_text(encoding="utf-8")
    assert "vs each strategy's baseline" in text
    assert "mix - baseline:mix [95% unadjusted CI]" in text
    rows = list(
        csv.DictReader(next((tmp_path / "o").rglob("*.csv")).open(encoding="utf-8"))
    )
    assert {(r["strategy"], r["baseline"]) for r in rows} == {
        ("local", "baseline:local"),
        ("mix", "baseline:mix"),
        ("naive", "baseline:local"),
    }


def _failing_run(
    scores: dict[str, float], strategy: str, failed: dict[str, tuple[Any, Any]]
) -> tuple[list[EvaluationReport], list[EvaluationResult]]:
    """``_run`` with the answers of ``failed`` failed: (usage, latency) each."""
    reports, results = _run(scores, strategy)
    reports = [r for r in reports if r.query_id not in failed]
    for result in results:
        if result.query_id in failed:
            usage, latency = failed[result.query_id]
            result.error = True
            result.usage = LLMUsage.model_validate(usage) if usage else None
            result.response_time = latency
    return reports, results


class TestFailedAnswersInCost:
    def test_failed_answers_count_with_what_they_spent(self) -> None:
        # Before, a timed-out answer (usage and time spent) was left out, so a
        # strategy that timed out looked faster.
        timed_out = _failing_run(_BASE, "mix", {"q1": (_usage(2, 100, 10), 30.0)})
        cost = cost_comparison(
            {"local": [_run(_BASE, "local")], "mix": [timed_out]}, resamples=2000
        )
        mix = cost["strategies"]["mix"]
        assert (mix["failed_answers"], mix["answers_without_latency"]) == (1, 0)
        latency = cost["deltas_vs_baseline"]["mix"]["latency/response_time_seconds"]
        assert latency["pairs"] == 4 and latency["mean_delta"] == pytest.approx(7.25)
        (warning,) = [w for w in cost["warnings"] if w.startswith("Failed answers")]
        assert "mix 1/4" in warning

    def test_answers_without_measures_are_warned_and_fail_the_cost_gates(
        self, small_gates: None
    ) -> None:
        # A failed answer saved before failed answers kept their measures.
        unmeasured = _failing_run(_BASE, "mix", {"q1": (None, None)})
        comparison = paired_comparison(
            {"local": [_run(_BASE, "local")], "mix": [unmeasured]}, resamples=2000
        )
        (warning,) = [w for w in comparison["warnings"] if w.startswith("mix: ")]
        assert "1 without a usage record and 1 without a latency of 4" in warning
        gates = [
            parse_gate("usage/total_tokens:mean_delta>1000"),
            parse_gate("latency/response_time_seconds:mean_delta>1000"),
            parse_gate("answer_match/token_f1:mean_delta<-1"),
        ]
        breaches = gate_breaches(comparison, gates)
        assert len(breaches) == 2
        assert "answers without a value of 'usage/total_tokens' (mix 1)" in (
            breaches[0]
        )
        assert "'latency/response_time_seconds'" in breaches[1]

    def test_failed_answers_that_differ_fail_the_cost_gates(
        self, small_gates: None
    ) -> None:
        # A failed answer counts with what it spent before failing: a cost
        # delta between strategies that failed different numbers of answers
        # compares the failures too (a fast failure looks cheap).
        failed = _failing_run(_BASE, "mix", {"q1": (_usage(1, 10, 0), 0.1)})
        comparison = paired_comparison(
            {"local": [_run(_BASE, "local")], "mix": [failed]}, resamples=2000
        )
        gates = [
            parse_gate("usage/total_tokens:mean_delta>1000"),
            parse_gate("latency/response_time_seconds:mean_delta>1000"),
            parse_gate("answer_match/token_f1:mean_delta<-1"),
        ]
        breaches = gate_breaches(comparison, gates)
        assert breaches == [
            "mix: --fail-if usage/total_tokens:mean_delta>1000: failed answers "
            "differ (local 0, mix 1), so the 'usage/total_tokens' delta compares "
            "the failures too",
            "mix: --fail-if latency/response_time_seconds:mean_delta>1000: failed "
            "answers differ (local 0, mix 1), so the "
            "'latency/response_time_seconds' delta compares the failures too",
        ]
        # The same failures on both sides compare like with like.
        both = paired_comparison(
            {
                "local": [
                    _failing_run(_BASE, "local", {"q1": (_usage(1, 10, 0), 0.1)})
                ],
                "mix": [failed],
            },
            resamples=2000,
        )
        assert gate_breaches(both, gates) == []

    def test_repeats_and_cache_hits_that_differ_are_warned(self) -> None:
        def cached(run: Any, hits: int) -> Any:
            for result in run[1]:
                result.usage = result.usage.model_copy(update={"cache_hits": hits})
            return run

        cost = cost_comparison(
            {
                "baseline:local": [
                    cached(_run(_BASE, "local", calls=2), 0),
                    cached(_run(_BASE, "local", calls=1), 1),
                ],
                "local": [cached(_run(_BASE, "local", calls=2), 0)],
            },
            resamples=2000,
        )
        repeats, hits = cost["warnings"]
        assert "different numbers of repeats (baseline:local 2, local 1)" in repeats
        assert "same --repeats" in repeats
        assert "Cache hits per answer differ (baseline:local 0.50, local 0.00)" in hits
        same = cost_comparison(
            {"local": [_run(_BASE, "local")], "mix": [_run(_BASE, "mix")]},
            resamples=2000,
        )
        assert same["warnings"] == []


def test_extracted_span_fallbacks_are_warned_per_strategy() -> None:
    def spans(run: Any, fallbacks: int) -> Any:
        for i, report in enumerate(run[0]):
            report.metadata["answer_span"] = "extracted"
            if i < fallbacks:
                report.metadata["answer_span_fallback"] = "span model down"
        return run

    comparison = paired_comparison(
        {
            "local": [spans(_run(_BASE, "local"), 0)],
            "mix": [spans(_run(_BASE, "mix"), 4)],
        },
        resamples=2000,
    )
    assert comparison["strategies"]["mix"]["answer_span_fallbacks"] == {
        "scored": 4,
        "fallbacks": 4,
        "empty": 0,
    }
    per_strategy, rates = comparison["warnings"]
    assert per_strategy.startswith("mix: 4/4 extracted answer spans fell back")
    assert (
        "fallback rates differ beyond chance (local 0/4 (0%), mix 4/4 (100%); "
        "lowest against highest, Fisher's exact p = 0.029)" in rates
    )
    assert (
        "answer_span_fallbacks"
        not in paired_comparison(
            {"local": [_run(_BASE, "local")], "mix": [_run(_BASE, "mix")]},
            resamples=2000,
        )["strategies"]["mix"]
    )


def test_empty_extracted_spans_are_counted_and_warned_per_strategy() -> None:
    """A span the span model gave as none (NO_ANSWER) scores exact
    match and token F1 0 whatever the answer says; it is counted and warned
    about like a fallback."""

    def spans(run: Any, empty: int) -> Any:
        for i, report in enumerate(run[0]):
            report.metadata["answer_span"] = "extracted"
            if i < empty:
                report.metadata["answer_span_empty"] = True
        return run

    comparison = paired_comparison(
        {
            "local": [spans(_run(_BASE, "local"), 0)],
            "mix": [spans(_run(_BASE, "mix"), 4)],
        },
        resamples=2000,
    )
    assert comparison["strategies"]["mix"]["answer_span_fallbacks"] == {
        "scored": 4,
        "fallbacks": 0,
        "empty": 4,
    }
    warnings = comparison["warnings"]
    assert any(
        w.startswith("mix: 4/4 extracted answer spans were empty") for w in warnings
    )
    assert any(
        "empty-span rates differ beyond chance (local 0/4 (0%), mix 4/4 (100%)" in w
        for w in warnings
    )
    assert not any("fallback rates differ" in w for w in warnings)


@pytest.mark.parametrize(
    ("local", "mix", "warned"),
    [
        # One rate within chance (Fisher's exact p = 1.000): the
        # per-strategy warnings name both counts, no rate warning.
        (8, 9, False),
        (0, 1, False),
        # Beyond chance (p < 0.001).
        (0, 20, True),
    ],
)
def test_a_span_fallback_rate_difference_is_warned_beyond_chance_only(
    local: int, mix: int, warned: bool
) -> None:
    queries = {f"q{i}": 0.5 for i in range(140)}

    def spans(run: Any, fallbacks: int) -> Any:
        for i, report in enumerate(run[0]):
            report.metadata["answer_span"] = "extracted"
            if i < fallbacks:
                report.metadata["answer_span_fallback"] = "span model down"
        return run

    warnings = paired_comparison(
        {
            "local": [spans(_run(queries, "local"), local)],
            "mix": [spans(_run(queries, "mix"), mix)],
        },
        resamples=200,
    )["warnings"]
    assert any(w.startswith(f"mix: {mix}/140 extracted answer spans") for w in warnings)
    assert any("fallback rates differ" in w for w in warnings) is warned


def test_a_failed_answer_is_not_filled_on_attributable_fraction() -> None:
    def with_attribution(run: Any) -> Any:
        reports, results = run
        reports.extend(
            EvaluationReport(
                query_id=r.query_id,
                evaluator_type=EvaluatorType.RETRIEVAL,
                metrics=[
                    EvaluationMetric(
                        metric_type=EvaluationMetricType.ATTRIBUTABLE_FRACTION,
                        value=1.0,
                    )
                ],
                evaluation_time=datetime(2026, 1, 1),
            )
            for r in results
            if not r.error
        )
        return reports, results

    comparison = paired_comparison(
        {
            "local": [with_attribution(_run(_BASE, "local"))],
            "mix": [
                with_attribution(
                    _failing_run(_BASE, "mix", {"q1": (_usage(1, 1, 1), 1.0)})
                )
            ],
        },
        resamples=2000,
    )
    # A share of attributable sources, not a score: no 0 for an answer that
    # reported no source.
    delta = comparison["deltas_vs_baseline"]["mix"]["retrieval/attributable_fraction"]
    assert (delta["pairs"], delta["unpaired"], delta["mean_delta"]) == (3, 1, 0.0)


def test_from_results_warns_on_pooled_runs_with_other_settings(
    tmp_path: Path,
) -> None:
    saved = tmp_path / "runs"
    _saved_strategies(saved, {"local": _BASE, "naive": _BASE})
    # Later, local again with another --top-k into the same directory.
    _saved_strategies(
        saved,
        {"local": _BASE},
        day=1,
        cli_args={"search_strategy": ["local"], "top_k": 1},
    )
    # Not one run's repeats: refused (exit 2) unless pooled explicitly.
    args = run_evaluation.CommandLineInterface().parser.parse_args(
        ["--from-results", str(saved)]
    )
    with pytest.raises(run_evaluation.InvalidDatasetError, match="--pool-runs"):
        asyncio.run(
            run_evaluation.EvaluationRunner(args, None, Config())._saved_runs_input(
                tmp_path / "o"
            )
        )
    code, out = _cli(
        [
            "--from-results",
            str(saved),
            "--pool-runs",
            "--output-directory",
            str(tmp_path / "o"),
        ]
    )
    warnings = out["comparison"]["warnings"]
    assert code == 0
    (pooled,) = [w for w in warnings if "pooled as its repeats" in w]
    assert "The 2 saved runs of local" in pooled and "top_k (null, 1)" in pooled
    assert any("different numbers of repeats (local 2, naive 1)" in w for w in warnings)


def test_a_comparison_of_answer_prompt_styles_is_warned(tmp_path: Path) -> None:
    # Through run-eval: the comparison's warnings name the runs whose
    # answer prompts differ, and the scores are those saved.
    styles = {"local": "concise", "global": "comprehensive"}
    saved = tmp_path / "runs"
    _saved_strategies(
        saved, {"local": _BASE, "global": _WORSE}, answer_prompt_style=styles
    )
    code, out = _cli(
        ["--from-results", str(saved), "--output-directory", str(tmp_path / "o")]
    )
    assert code == 0
    (warning,) = [
        w for w in out["comparison"]["warnings"] if "search.answer_prompt_style" in w
    ]
    assert "concise: local; comprehensive: global" in warning
    alike = tmp_path / "alike"
    _saved_strategies(
        alike,
        {"local": _BASE, "global": _WORSE},
        answer_prompt_style={**styles, "global": "concise"},
    )
    code, out = _cli(
        ["--from-results", str(alike), "--output-directory", str(tmp_path / "p")]
    )
    assert code == 0
    assert not [w for w in out["comparison"]["warnings"] if "answer_prompt_style" in w]


def test_saved_runs_without_a_summary_are_warned(tmp_path: Path) -> None:
    saved = tmp_path / "runs"
    _saved_comparison(saved, _WORSE)
    for path in saved.rglob("evaluation_summary_*.json"):
        path.unlink()
    code, out = _cli(
        ["--from-results", str(saved), "--output-directory", str(tmp_path / "o")]
    )
    (warning,) = [
        w for w in out["comparison"]["warnings"] if "no evaluation_summary" in w
    ]
    assert warning.startswith("--from-results: 2 saved run(s)")


def test_judge_model_without_the_pairwise_judge_is_warned(tmp_path: Path) -> None:
    saved = tmp_path / "runs"
    _saved_comparison(saved, _WORSE)
    code, out = _cli(
        [
            "--from-results",
            str(saved),
            "--judge-model",
            "vendor.judge-v2",
            "--output-directory",
            str(tmp_path / "o"),
        ]
    )
    assert code == 0
    assert any(
        w.startswith("--judge-model is given without --pairwise-judge")
        for w in out["comparison"]["warnings"]
    )


def test_output_directory_that_is_the_baseline_is_detected(tmp_path: Path) -> None:
    # A run saving into its baseline's directory grows that baseline: the
    # next run reading it pools this one in as a repeat.
    (tmp_path / "eval.json").write_text("[]", encoding="utf-8")
    (tmp_path / "ci").mkdir()
    args = run_evaluation.CommandLineInterface().parser.parse_args(
        [
            "--data-path",
            str(tmp_path / "eval.json"),
            "--baseline-results",
            str(tmp_path / "ci"),
            "--output-directory",
            str(tmp_path / "ci"),
        ]
    )
    config = Config()
    config.evaluation.run_subdirectories = False
    runner = run_evaluation.EvaluationRunner(args, None, config)
    assert runner._output_is_baseline()
    runner.args.output_directory = str(tmp_path / "elsewhere")
    assert not runner._output_is_baseline()
    # Into a run subdirectory of its own (the default), it grows nothing.
    runner.args.output_directory = str(tmp_path / "ci")
    runner.config.evaluation.run_subdirectories = True
    assert not runner._output_is_baseline()


def test_markdown_lists_the_pairwise_judge(tmp_path: Path, monkeypatch) -> None:
    saved = tmp_path / "runs"
    _saved_comparison(saved, _WORSE)

    class _Judge:
        def __init__(self, config: Config, providers: Any = None) -> None:
            pass

        async def acompare(self, baseline: Any, candidate: Any) -> dict[str, Any]:
            return {
                "judged": 4,
                "failed": 0,
                "candidate_errors": 0,
                "baseline_errors": 0,
                "position_consistency": 0.75,
                "criteria": {
                    "directness": {
                        "candidate_win_rate": 0.25,
                        "ci_low": 0.0,
                        "ci_high": 0.5,
                    }
                },
            }

    monkeypatch.setattr(run_evaluation, "PairwiseJudge", _Judge)
    code, _ = _cli(
        [
            "--from-results",
            str(saved),
            "--pairwise-judge",
            "--judge-model",
            "vendor.judge-v2",
            "--output-directory",
            str(tmp_path / "o"),
        ]
    )
    (md,) = (tmp_path / "o").rglob("evaluation_comparison_*.md")
    text = md.read_text(encoding="utf-8")
    assert code == 0 and "## Pairwise judge" in text
    assert "| mix vs local | 4 | 0 | 75% | 0.25 [0.00, 0.50] |" in text


def test_the_tokenization_is_compared_only_on_dense_script_datasets() -> None:
    """Regression: an English-only dataset was refused against a run
    saved before token_f1_tokens was recorded, although every tokenization
    scores Latin text alike."""
    old = {"answer_span": "first_line", "answer_normalization": "default"}
    now = {**old, "token_f1_tokens": "script_aware_v2"}
    pair = [("before", {"answer_scoring": old}), ("now", {"answer_scoring": now})]
    assert check_answer_scoring(pair, dense_script=False) == []
    with pytest.raises(EvaluationException, match="token_f1_tokens"):
        check_answer_scoring(pair, dense_script=True)
    # Without the caller's dataset, what the manifests record.
    english = {"dense_script": False}
    recorded = [
        ("before", {"answer_scoring": old}),
        ("now", {"answer_scoring": now, "dataset": english}),
    ]
    assert check_answer_scoring(recorded) == []
    korean = [
        recorded[0],
        ("now", {"answer_scoring": now, "dataset": {"dense_script": True}}),
    ]
    with pytest.raises(EvaluationException):
        check_answer_scoring(korean)
    # The other settings are compared whatever the dataset.
    squad = {**old, "answer_normalization": "official_squad"}
    with pytest.raises(EvaluationException):
        check_answer_scoring(
            [("before", {"answer_scoring": squad}), recorded[1]], dense_script=False
        )


def test_a_run_whose_contains_read_the_whole_answer_is_not_compared() -> None:
    """answer_contains read the whole answer, support included, before it
    read the first line: a run saved then (no answer_contains_reads) is
    refused beside a run of now on any dataset, and two runs saved then
    still compare."""
    old = {
        "answer_span": "first_line",
        "answer_normalization": "official_squad",
        "token_f1_tokens": "whitespace",
    }
    now = {**old, "answer_contains_reads": "first_line"}
    with pytest.raises(
        EvaluationException, match="answer_contains_reads 'full'"
    ) as refused:
        check_answer_scoring(
            [("before", {"answer_scoring": old}), ("now", {"answer_scoring": now})],
            dense_script=False,
        )
    # Only answer_contains reads them differently, and a re-score
    # makes the saved run comparable without answering again.
    message = str(refused.value)
    assert message.startswith("the runs scored answer_contains with different")
    assert "exact_match" not in message and "token_f1 " not in message
    assert "run-eval --from-results <its results> --rescore" in message
    # A setting exact match and token F1 read: named, with the same remedy.
    squad = {**now, "answer_normalization": "default"}
    with pytest.raises(EvaluationException) as refused:
        check_answer_scoring(
            [("a", {"answer_scoring": now}), ("b", {"answer_scoring": squad})],
            dense_script=False,
        )
    message = str(refused.value)
    assert message.startswith("the runs scored exact_match and token_f1 with")
    assert "answer_contains read" not in message and "--rescore" in message
    pair = [("a", {"answer_scoring": old}), ("b", {"answer_scoring": dict(old)})]
    assert check_answer_scoring(pair, dense_script=False) == []
    pair = [("a", {"answer_scoring": now}), ("b", {"answer_scoring": dict(now)})]
    assert check_answer_scoring(pair, dense_script=False) == []


def test_a_run_of_the_earlier_first_line_rule_is_not_compared() -> None:
    """A run that records answer_contains_reads 'first_line' read a first
    line that ran on into a support line opening with "[2]" and stopped at
    a lead-in ("**Title**", "Answer:"): refused beside one of now, naming
    exact_match and token_f1 too (a first_line span is that line), and
    only answer_contains under answer_span 'full'."""
    earlier = {
        "answer_span": "first_line",
        "answer_normalization": "official_squad",
        "token_f1_tokens": "whitespace",
        "answer_contains_reads": "first_line",
    }
    now = {**earlier, "answer_contains_reads": CONTAINS_READS}
    pair = [("before", {"answer_scoring": earlier}), ("now", {"answer_scoring": now})]
    with pytest.raises(EvaluationException) as refused:
        check_answer_scoring(pair, dense_script=False)
    message = str(refused.value)
    assert message.startswith(
        "the runs scored exact_match, token_f1 and answer_contains with"
    )
    assert "one that records 'first_line' before" in message
    full = [
        (label, {"answer_scoring": {**m["answer_scoring"], "answer_span": "full"}})
        for label, m in pair
    ]
    with pytest.raises(EvaluationException) as refused:
        check_answer_scoring(full, dense_script=False)
    assert str(refused.value).startswith("the runs scored answer_contains with")
    # A run saved before answer_contains_reads (the earlier first line for
    # exact_match and token_f1) beside one of now: all three.
    unrecorded = {k: v for k, v in earlier.items() if k != "answer_contains_reads"}
    with pytest.raises(EvaluationException) as refused:
        check_answer_scoring(
            [("old", {"answer_scoring": unrecorded}), pair[1]], dense_script=False
        )
    assert str(refused.value).startswith("the runs scored exact_match, token_f1")


@pytest.mark.parametrize("dense_script", [True, False])
@pytest.mark.parametrize(
    ("tokens", "reads"),
    [("script_aware_v2", "first_line_v2"), ("script_aware_v2", "first_line_v3")],
    ids=["0.4.0", "development"],
)
def test_a_run_of_the_earlier_answer_reader_is_not_compared(
    tokens: str, reads: str, dense_script: bool
) -> None:
    """0.4.0 read numbers, units and phrases by other rules in every score and
    language: its runs are refused beside one of now, naming the three metrics
    and the re-score that makes them comparable."""
    now = answer_scoring(Config())
    earlier = {**now, "token_f1_tokens": tokens, "answer_contains_reads": reads}
    pair = [("before", {"answer_scoring": earlier}), ("now", {"answer_scoring": now})]
    with pytest.raises(EvaluationException) as refused:
        check_answer_scoring(pair, dense_script=dense_script)
    message = str(refused.value)
    assert message.startswith(
        "the runs scored exact_match, token_f1 and answer_contains with"
    )
    assert "by the answer reader of 0.4.0 and earlier" in message
    assert "run-eval --from-results <its results> --rescore" in message
    # The tokenization alone is another reading too, on English text as well.
    tokens_only = {**now, "token_f1_tokens": tokens}
    with pytest.raises(EvaluationException, match="exact_match and token_f1 with"):
        check_answer_scoring(
            [("before", {"answer_scoring": tokens_only}), pair[1]],
            dense_script=dense_script,
        )


def test_a_run_of_the_earlier_korean_particle_rule_is_not_compared() -> None:
    """``script_aware`` dropped any one to three Hangul syllables after a
    gold word: its Korean token F1 differs from a later run's."""
    scoring = {"answer_span": "first_line", "answer_normalization": "default"}
    with pytest.raises(EvaluationException, match="'script_aware'"):
        check_answer_scoring(
            [
                (
                    "before",
                    {"answer_scoring": {**scoring, "token_f1_tokens": "script_aware"}},
                ),
                (
                    "now",
                    {
                        "answer_scoring": {
                            **scoring,
                            "token_f1_tokens": "script_aware_v2",
                        }
                    },
                ),
            ]
        )


def test_runs_saved_before_script_aware_tokens_are_not_compared() -> None:
    """A run saved before token_f1_tokens was recorded tokenized by
    whitespace: comparable with an official-normalization run of now, not
    with a default-normalization one."""
    old = {"answer_span": "first_line", "answer_normalization": "default"}
    now = {**old, "token_f1_tokens": "script_aware_v2"}
    with pytest.raises(EvaluationException, match="token_f1_tokens 'whitespace'"):
        check_answer_scoring(
            [("before", {"answer_scoring": old}), ("now", {"answer_scoring": now})]
        )
    squad = {"answer_span": "first_line", "answer_normalization": "official_squad"}
    assert (
        check_answer_scoring(
            [
                ("before", {"answer_scoring": squad}),
                ("now", {"answer_scoring": {**squad, "token_f1_tokens": "whitespace"}}),
            ]
        )
        == []
    )


def test_interleaved_repeats_reload_in_repeat_order(tmp_path: Path) -> None:
    # The interleaved runs of an invocation share their start time; the
    # files' stamps are random, so a rebuilt comparison paired repeat 1 of
    # one strategy with repeat 2 of another. The manifest's repeat orders
    # them.
    saved = tmp_path / "runs"
    for repeat, stamp in (
        (1, "20260101_090000_ffffffff"),
        (2, "20260101_090000_00000000"),
    ):
        _save(
            saved,
            "local",
            _run({"q1": float(repeat)}, "local"),
            stamp=stamp,
            order=["local"],
            started=_T0,
            manifest={"run_id": "r1", "repeat": repeat},
        )
    runs = load_saved_runs([saved])
    assert [r.manifest["repeat"] for r in runs] == [1, 2]
    assert [r.results[0].query_id for r in runs] == ["q1", "q1"]
    assert [r.reports[0].metrics[0].value for r in runs] == [1.0, 2.0]


def _answered(strategy: str, answers: dict[str, str], gold: str) -> Any:
    """A saved run whose answers were scored by an earlier answer_match:
    answer_contains 1.0 everywhere (any number in the prose matched)."""
    reports = [
        EvaluationReport(
            query_id=qid,
            evaluator_type=EvaluatorType.ANSWER_MATCH,
            metrics=[
                EvaluationMetric(
                    metric_type=EvaluationMetricType.ANSWER_CONTAINS, value=1.0
                )
            ],
            evaluation_time=datetime(2026, 1, 1),
        )
        for qid in answers
    ]
    results = [
        EvaluationResult(
            query_id=qid,
            question=f"How many vendors supply {qid}?",
            generated_answer=answer,
            ground_truth=gold,
            search_strategy=strategy,
            metadata={"search_strategy": strategy, "answer_type": "number"},
        )
        for qid, answer in answers.items()
    ]
    return reports, results


def _contains(out: dict[str, Any], strategy: str) -> float:
    return out["comparison"]["strategies"][strategy]["metrics"][
        "answer_match/answer_contains"
    ]["mean"]


def test_rescore_scores_the_saved_answers_again(tmp_path: Path) -> None:
    saved = tmp_path / "runs"
    answers = {"b1": "Three vendors.", "b2": "2 vendors."}
    for strategy, stamp in (("local", "aaaaaaaa"), ("mix", "bbbbbbbb")):
        _save(
            saved,
            strategy,
            _answered(strategy, answers, "2"),
            stamp=f"20260101_090000_{stamp}",
            order=["local", "mix"],
            started=_T0,
            manifest={"run_id": "r1", "run_order": "interleaved", "repeat": 1},
        )
    config = Config()
    config.evaluation.enabled_evaluators = [EvaluatorType.ANSWER_MATCH]
    code, out = _cli(["--from-results", str(saved)], config)
    assert code == 0 and _contains(out, "local") == 1.0  # the saved scores

    target = tmp_path / "rescored"
    code, out = _cli(
        [
            "--from-results",
            str(saved),
            "--rescore",
            "--evaluators",
            "answer_match",
            "--output-directory",
            str(target),
        ],
        config,
    )
    assert code == 0
    # "Three vendors." states no 2: the gold 2 no longer matches.
    assert _contains(out, "local") == _contains(out, "mix") == 0.5
    manifest = out["comparison"]["run_manifest"]
    # What answered is kept, how it was scored is the re-score's.
    assert (manifest["run_id"], manifest["repeat"]) == ("r1", 1)
    assert manifest["rescored"]["from"].endswith(".json")
    assert manifest["answer_scoring"]["answer_span"] == "first_line"
    # The re-scored runs are saved and rebuild the same comparison.
    code, again = _cli(["--from-results", str(target)], config)
    assert code == 0 and _contains(again, "local") == 0.5

    # A dataset replaces the saved golds (by query id).
    dataset = tmp_path / "eval.json"
    dataset.write_text(
        json.dumps(
            [
                {
                    "query_id": qid,
                    "question": f"How many vendors supply {qid}?",
                    "answer": "3",
                    "metadata": {"answer_type": "number"},
                }
                for qid in answers
            ]
        )
    )
    code, out = _cli(["--from-results", str(saved), "--rescore", str(dataset)], config)
    assert code == 0 and _contains(out, "local") == 0.5  # b1 now right, b2 wrong
    assert out["comparison"]["run_manifest"]["rescored"]["dataset"] == str(dataset)


@pytest.mark.parametrize(
    ("citations", "exact"),
    [
        # Saved before the per-strategy setting: global answers cited, so
        # their markers are no words.
        ({"enabled": True, "scoring": "file_weighted"}, 1.0),
        # Saved under it with global off: a bracketed number is the
        # answer's own text.
        (
            {
                "enabled": True,
                "strategies": {"global": False, "local": True},
                "scoring": "file_weighted",
            },
            0.0,
        ),
        ({"enabled": True, "strategies": {"global": True}}, 1.0),
    ],
)
def test_rescore_reads_each_strategys_answers_as_they_were_written(
    tmp_path: Path, citations: dict[str, Any], exact: float
) -> None:
    saved = tmp_path / "runs"
    _save(
        saved,
        "global",
        _answered("global", {"b1": "Depot [1].", "b2": "Depot [2]."}, "Depot"),
        stamp="20260101_090000_aaaaaaaa",
        order=["global"],
        started=_T0,
        manifest={"run_id": "r1", "repeat": 1, "citations": citations},
    )
    config = Config()
    config.evaluation.enabled_evaluators = [EvaluatorType.ANSWER_MATCH]
    # The default normalization drops "[1]" itself.
    config.evaluation.answer_normalization = "official_squad"
    code, out = _cli(
        [
            "--from-results",
            str(saved),
            "--rescore",
            "--evaluators",
            "answer_match",
            "--output-directory",
            str(tmp_path / "rescored"),
        ],
        config,
    )
    assert code == 0
    metrics = out["comparison"]["strategies"]["global"]["metrics"]
    assert metrics["answer_match/exact_match"]["mean"] == exact
    # The re-scored manifest keeps what answered.
    assert out["comparison"]["run_manifest"]["citations"]["enabled"] is True


@pytest.mark.parametrize(
    ("argv", "message"),
    [
        (["--data-path", "x.json", "--rescore"], "give --from-results"),
        (
            ["--from-results", "d", "--evaluators", "answer_match"],
            "--rescore scores their answers again",
        ),
    ],
)
def test_rescore_usage_errors(argv: list[str], message: str, capsys) -> None:
    args = run_evaluation.CommandLineInterface().parser.parse_args(argv)
    with pytest.raises(SystemExit) as exc:
        run_evaluation.EvaluationRunner(args, None, Config())
    assert exc.value.code == 2
    assert message in capsys.readouterr().err


def test_a_span_model_recorded_on_one_side_only_is_warned_not_refused() -> None:
    old = {"answer_span": "extracted", "answer_normalization": "default"}
    new = {**old, "span_model": "m-span", "span_effort": "low"}
    warnings = check_answer_scoring(
        [
            ("baseline:local", {"answer_scoring": old}),
            ("local", {"answer_scoring": new}),
        ]
    )
    assert any("record no answer-span model" in w for w in warnings)
    # Both recorded and different: not comparable.
    with pytest.raises(EvaluationException, match="answer_scoring"):
        check_answer_scoring(
            [
                ("a", {"answer_scoring": new}),
                ("b", {"answer_scoring": {**new, "span_model": "other"}}),
            ]
        )


def test_runs_are_compared_by_their_strategys_citations() -> None:
    # The manifest records, per strategy, whether its answers cited: a
    # global run saved before the per-strategy default (cited) against one
    # after it (uncited) is warned; local runs of both are not.
    from unified_kg_rag.evaluation.saved_results import citation_warnings

    per = {"local": True, "mix": True, "global": False, "drift": False}
    new = {
        "citations": {"enabled": True, "strategies": per, "scoring": "file_weighted"}
    }
    old = {"citations": {"enabled": True, "scoring": "file_weighted"}}
    assert citation_warnings([("baseline:local", old), ("local", new)]) == []
    (warning,) = citation_warnings([("baseline:global", old), ("global", new)])
    assert "on: baseline:global; off: global" in warning
    # Arms: the strategy before the arm separator decides.
    on = {"citations": {**new["citations"], "strategies": {**per, "global": True}}}
    assert citation_warnings([("global@cited", on), ("local", new)]) == []
    (arm,) = citation_warnings([("global", new), ("global@cited", on)])
    assert "off: global; on: global@cited" in arm
    # Strategies of one run that differ by default are told apart too.
    (mixed,) = citation_warnings([("local", new), ("global", new)])
    assert "global and drift do not cite by default" in mixed
    # auto routes among strategies that differ: its whole map is compared.
    (routed,) = citation_warnings([("auto", new), ("baseline:auto", old)])
    assert "per strategy (local, mix on, else off): auto; on: baseline:auto" in routed
    # Two auto runs whose maps both differ by strategy, but not
    # alike, are warned; equal maps are not.
    assert citation_warnings([("auto", new), ("baseline:auto", new)]) == []
    (maps,) = citation_warnings([("auto", new), ("baseline:auto", on)])
    assert (
        "per strategy (local, mix on, else off): auto; "
        "per strategy (drift off, else on): baseline:auto" in maps
    )
    # An uncited run scored no citation metric: its scoring is no warning.
    whole = {"citations": {**new["citations"], "scoring": "whole"}}
    (only,) = citation_warnings([("local", new), ("global", whole)])
    assert "--rescore" not in only


def test_runs_are_compared_by_their_strategys_answer_prompt_style() -> None:
    # The manifest records, per strategy, the answer prompt its answers were
    # written with: runs that differ are warned, runs that match are not,
    # and runs saved before it was recorded are unknown, warned once.
    from unified_kg_rag.evaluation.saved_results import answer_style_warnings

    per = {"local": "concise", "mix": "concise", "global": "comprehensive"}
    new = {"answer_prompt_style": per}
    assert answer_style_warnings([("baseline:local", new), ("local", new)]) == []
    (mixed,) = answer_style_warnings([("local", new), ("global", new)])
    assert "(search.answer_prompt_style, per strategy; concise: local; " in mixed
    assert "comprehensive: global)" in mixed
    # Arms: the strategy before the arm separator decides.
    concise = {"answer_prompt_style": {**per, "global": "concise"}}
    assert answer_style_warnings([("global@concise", concise), ("local", new)]) == []
    (arm,) = answer_style_warnings([("global", new), ("global@concise", concise)])
    assert "comprehensive: global; concise: global@concise" in arm
    # auto routes among strategies that differ: its whole map is compared.
    (routed,) = answer_style_warnings([("auto", new), ("baseline:auto", concise)])
    assert (
        "per strategy (global comprehensive, else concise): auto; "
        "concise: baseline:auto" in routed
    )
    # Two auto runs whose maps both differ by strategy, but not
    # alike (the default map is mixed already), are warned; equal maps are
    # not.
    assert answer_style_warnings([("auto", new), ("baseline:auto", new)]) == []
    local = {"answer_prompt_style": {**per, "local": "comprehensive"}}
    (maps,) = answer_style_warnings([("auto", new), ("baseline:auto", local)])
    assert (
        "per strategy (global comprehensive, else concise): auto; "
        "per strategy (mix concise, else comprehensive): baseline:auto" in maps
    )
    # Unrecorded: one warning naming every such run, beside matching ones.
    old: dict[str, Any] = {"answer_scoring": None}
    (unknown,) = answer_style_warnings(
        [("baseline:local", old), ("baseline:mix", old), ("local", new)]
    )
    assert "baseline:local, baseline:mix record no answer_prompt_style" in unknown
    both = answer_style_warnings(
        [("baseline:global", old), ("local", new), ("global", new)]
    )
    assert len(both) == 2
    assert sum("record no answer_prompt_style" in w for w in both) == 1
    # One run compares nothing; a run without a summary is not judged here.
    assert answer_style_warnings([("local", old)]) == []
    assert answer_style_warnings([("local", None), ("global", new)]) == []


def test_a_rescore_keeps_the_answering_runs_answer_prompt_style(
    tmp_path: Path,
) -> None:
    # The style is what wrote the answers, not what scores them: a re-score
    # keeps the saved run's, and one saved before it was recorded stays
    # unknown instead of taking the re-scoring config's.
    from unified_kg_rag.application.cli.run_evaluation import rescored_manifest

    scored = {"answer_prompt_style": {"global": "concise"}, "answer_scoring": {}}
    saved = {"answer_prompt_style": {"global": "comprehensive"}}
    kept = rescored_manifest(saved, scored, tmp_path / "r.json", None)
    assert kept["answer_prompt_style"] == {"global": "comprehensive"}
    old = rescored_manifest({}, scored, tmp_path / "r.json", None)
    assert "answer_prompt_style" not in old


def test_arms_that_differ_in_citations_are_warned() -> None:
    from unified_kg_rag.evaluation.saved_results import citation_warnings

    on = {"citations": {"enabled": True, "scoring": "file_weighted"}}
    off = {"citations": {"enabled": False, "scoring": "file_weighted"}}
    (warning,) = citation_warnings([("local", off), ("local@cited", on)])
    assert "(search.citations, per strategy; off: local; on: local@cited)" in warning
    assert citation_warnings([("a", on), ("b", on)]) == []
    # A run saved before the weighting scored a graph citation whole.
    (old,) = citation_warnings([("baseline:a", {"answer_scoring": None}), ("a", on)])
    assert "--rescore" in old


class _CountingSpanChain:
    """The span model: its reply to every answer, and the calls it got."""

    def __init__(self, reply: str) -> None:
        self.reply = reply
        self.calls = 0

    async def ainvoke(self, inputs: dict[str, Any]) -> str:
        self.calls += 1
        return self.reply


def _span_scored(config: Config) -> tuple[Any, dict[str, Any]]:
    """A saved run scored with extracted spans: one span, one empty, one
    first-line fallback, as answer_match recorded them."""
    answers = {
        "s1": "Depot ships widgets.\nIt runs the hub.",
        "s2": "The context does not say.",
        "s3": "Vendor and Depot both ship.",
    }
    spans: dict[str, dict[str, Any]] = {
        "s1": {"scored_span": "Depot ships widgets"},
        "s2": {"scored_span": "", "answer_span_empty": True},
        "s3": {
            "scored_span": "Vendor and Depot both ship.",
            "answer_span_fallback": "the extracted span 'x' is not in the answer",
        },
    }
    reports = [
        EvaluationReport(
            query_id=qid,
            evaluator_type=EvaluatorType.ANSWER_MATCH,
            metrics=[
                EvaluationMetric(
                    metric_type=EvaluationMetricType.EXACT_MATCH, value=0.0
                )
            ],
            evaluation_time=datetime(2026, 1, 1),
            metadata={"answer_span": "extracted", **spans[qid]},
        )
        for qid in answers
    ]
    results = [
        EvaluationResult(
            query_id=qid,
            question=f"Who ships {qid}?",
            generated_answer=answer,
            ground_truth="Depot",
            search_strategy="local",
            metadata={"search_strategy": "local"},
        )
        for qid, answer in answers.items()
    ]
    return (reports, results), answer_scoring(config)


def _span_config() -> Config:
    config = Config()
    config.evaluation.enabled_evaluators = [EvaluatorType.ANSWER_MATCH]
    config.evaluation.answer_span = "extracted"
    return config


def _rescored_reports(target: Path) -> dict[str, dict[str, Any]]:
    [path] = target.rglob("evaluation_reports_*.json")
    return {
        r["query_id"]: r
        for r in json.loads(path.read_text(encoding="utf-8"))
        if r["evaluator_type"] == "answer_match"
    }


def test_rescore_reuses_the_saved_spans_of_the_same_span_setting(
    tmp_path: Path, mocker
) -> None:
    # --rescore asked the span model again for every answer, so a
    # re-score of the same answers moved 19 EM and 42 F1 values of 560 and
    # flipped a Holm verdict. With the run's span model, effort and prompt
    # the saved spans are scored again: no span call, no score moves.
    from unified_kg_rag.evaluation import answer_match_evaluator

    config = _span_config()
    run, scoring = _span_scored(config)
    saved = tmp_path / "runs"
    _save(
        saved,
        "local",
        run,
        stamp="20260101_090000_aaaaaaaa",
        order=["local"],
        started=_T0,
        scoring=scoring,
        manifest={"run_id": "r1", "repeat": 1},
    )
    chain = _CountingSpanChain("Vendor")
    mocker.patch.object(answer_match_evaluator, "setup_chain", return_value=chain)
    mocker.patch.object(answer_match_evaluator.Providers, "resolve")
    target = tmp_path / "same"
    argv = ["--from-results", str(saved), "--rescore", "--output-directory"]
    code, _ = _cli([*argv, str(target)], config)
    assert code == 0
    assert chain.calls == 0
    reports = _rescored_reports(target)
    assert reports["s1"]["metadata"]["scored_span"] == "Depot ships widgets"
    assert reports["s2"]["metadata"]["answer_span_empty"] is True
    assert "answer_span_fallback" in reports["s3"]["metadata"]
    assert reports["s3"]["metadata"]["scored_span"] == "Vendor and Depot both ship."
    em = {
        qid: {m["metric_type"]: m["value"] for m in r["metrics"]}["exact_match"]
        for qid, r in reports.items()
    }
    assert em == {"s1": 0.0, "s2": 0.0, "s3": 0.0}

    # Another span model: every span is extracted again.
    other = _span_config().updated(
        {"models.roles.answer_span": "anthropic.claude-haiku-4-5-20251001-v1:0"}
    )
    target = tmp_path / "other"
    code, _ = _cli([*argv, str(target)], other)
    assert code == 0
    assert chain.calls == 3
    reports = _rescored_reports(target)
    # The new model's span where the answer holds it; the others fall back.
    assert reports["s3"]["metadata"]["scored_span"] == "Vendor"
    assert "answer_span_fallback" not in reports["s3"]["metadata"]


def test_a_rescore_with_an_unreachable_span_model_fails_the_run(
    tmp_path: Path, mocker
) -> None:
    # 560/560 spans fell back to the first line in 5 s, status
    # completed, exit 0. Every exact_match and token_f1 now fails, so the
    # default failure budget fails the run; answer_contains is scored.
    import httpx

    from unified_kg_rag.evaluation import answer_match_evaluator

    class _Unreachable:
        calls = 0

        async def ainvoke(self, inputs: dict[str, Any]) -> str:
            self.calls += 1
            raise httpx.ConnectError(
                "refused", request=httpx.Request("POST", "http://127.0.0.1:9/v1")
            )

    config = _span_config()
    run, scoring = _span_scored(config)
    saved = tmp_path / "runs"
    # Saved before the span prompt was recorded: its spans are extracted again.
    _save(
        saved,
        "local",
        run,
        stamp="20260101_090000_aaaaaaaa",
        order=["local"],
        started=_T0,
        scoring={k: v for k, v in scoring.items() if k != "span_prompt"},
        manifest={"run_id": "r1", "repeat": 1},
    )
    chain = _Unreachable()
    mocker.patch.object(answer_match_evaluator, "setup_chain", return_value=chain)
    mocker.patch.object(answer_match_evaluator.Providers, "resolve")
    target = tmp_path / "out"
    code, out = _cli(
        ["--from-results", str(saved), "--rescore", "--output-directory", str(target)],
        config,
    )
    assert code == 1 and chain.calls == 3
    reports = _rescored_reports(target)
    for report in reports.values():
        assert set(report["metadata"]["failed_metrics"]) == {
            "exact_match",
            "token_f1",
        }
        assert [m["metric_type"] for m in report["metrics"]] == ["answer_contains"]
