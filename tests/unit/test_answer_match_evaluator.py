# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Unit tests for the deterministic answer-match evaluator (AWS-free)."""

from __future__ import annotations

import logging

import pytest

from unified_kg_rag.domain.models import (
    Config,
    EvaluationQuery,
    EvaluationResult,
    EvaluatorType,
    ModelRole,
)
from unified_kg_rag.evaluation import (
    AnswerMatchEvaluator,
    EvaluationManager,
    answer_match_evaluator,
)
from unified_kg_rag.evaluation.answer_match_evaluator import (
    answer_aliases,
    answer_contains,
    exact_match,
    first_answer_block,
    first_answer_line,
    token_f1,
)
from unified_kg_rag.shared import EvaluationException

pytestmark = pytest.mark.unit


def test_answer_aliases_read_a_string_or_a_list_of_strings() -> None:
    # One reader for the evaluator and the run's language check: a string
    # is one alias, and what is no string in a list is no alias.
    assert answer_aliases({"answer_aliases": "서울"}) == ["서울"]
    assert answer_aliases({"answer_aliases": ["東京", 3, None, "Tokyo"]}) == [
        "東京",
        "Tokyo",
    ]
    assert answer_aliases({}) == answer_aliases({"answer_aliases": None}) == []


class TestNormalization:

    @pytest.mark.parametrize(
        ("prediction", "reference", "expected"),
        [
            ("Yes, the Buyer may terminate.", "yes", 1.0),
            ("No. There is no such clause.", "no", 1.0),
            # the gold appears, but the answer's polarity is the opposite
            ("Yes, although no notice is required.", "no", 0.0),
            # "there is no X" is a determiner, not the answer
            ("There is no clause. Yes, it was signed.", "yes", 1.0),
            ("There is no evidence. So, yes.", "yes", 1.0),
            ("There is no evidence. So, yes.", "no", 0.0),
            ("The contract does not say.", "no", 0.0),
            ("Based on the context, no.", "No", 1.0),
            ("No, the Buyer may not.", "no", 1.0),
            ("**No**", "no", 1.0),
            # a markdown heading before the answer, or an abbreviation in it
            ("## Summary\nYes, it is.", "yes", 1.0),
            ("## Summary\nNo.\nThe clause was removed.", "no", 1.0),
            ("The U.S. law says yes.", "yes", 1.0),
            ("Clause No. 5 says yes.", "yes", 1.0),
            ("Clause No. 5 says yes.", "no", 0.0),
            # options named with "/" are not the answer
            ("Yes/No: No", "no", 1.0),
            ("Yes/No: No", "yes", 0.0),
            ("Answer (yes / no): yes", "yes", 1.0),
            # answering punctuation, a dash and the line end still answer
            ("Answer: No", "no", 1.0),
            ("No—the Buyer pays.", "no", 1.0),
            ("1. No, the Buyer pays.", "no", 1.0),
            ("| Warranty? | Yes |", "yes", 1.0),
            ("No warranty is provided.", "no", 0.0),
            # any punctuation after "no" answers, markdown emphasis included
            ("No: the contract does not allow it.", "no", 1.0),
            ("**No**: the clause forbids it.", "no", 1.0),
            ("No (see Clause 5).", "no", 1.0),
            ("No - it does not.", "no", 1.0),
            ("No: Yes it is", "no", 1.0),
            ("No: Yes it is", "yes", 0.0),
            # emphasis or an opening quote after "no" starts the next word
            ("There is no **cap** on fees. Yes, the Vendor may.", "yes", 1.0),
            ("There is **no** penalty clause. Yes, the Buyer may.", "yes", 1.0),
            ('There is no "cap" on fees. Yes, the Vendor may.', "yes", 1.0),
            ("There is no `cap` field. Yes, it is allowed.", "yes", 1.0),
            ("There is no \u201ccap\u201d on fees. Yes.", "yes", 1.0),
            ('He said "no".', "no", 1.0),
            ("\u201cNo\u201d, it is not.", "no", 1.0),
            ("| Question | Answer |\n|---|---|\n| Warranty? | **No** |", "no", 1.0),
            ("Nope, the Buyer pays.", "no", 1.0),
            # a hyphen joins "no" to the next word, the non-breaking one too
            ("No-cap clause. Yes, it applies.", "yes", 1.0),
            ("No\u2011cap clause. Yes, it applies.", "yes", 1.0),
            ("No\u2010cap clause. Yes, it applies.", "yes", 1.0),
            # known limit: other punctuation before a word still reads as "no"
            ("There is no (explicit) cap; yes, it may.", "no", 1.0),
        ],
    )
    def test_yes_no_gold_scored_by_leading_polarity(
        self, prediction: str, reference: str, expected: float
    ) -> None:
        assert answer_contains(prediction, reference) == expected

    @pytest.mark.parametrize(
        ("prediction", "reference", "expected"),
        [
            # the gold word appears, but the answer is the opposite polarity
            ("아니요, 계약서에는 예외 조항은 없습니다.", "예", 0.0),
            ("아니요, 계약서에는 예외 조항은 없습니다.", "아니요", 1.0),
            ("예, 해지할 수 있습니다.", "예", 1.0),
            ("네, 맞습니다.", "예", 1.0),
            ("아니요, 없습니다.", "아니오", 1.0),
            # inside a longer word, or "네" the numeral, it is no answer
            ("예를 들어 계약서에는 그런 조항이 없습니다.", "예", 0.0),
            ("네트워크 장비 공급 계약입니다.", "네", 0.0),
            ("네 가지 경우가 있습니다. 아니요.", "네", 0.0),
            ("아니요라고 할 수 없습니다. 예, 맞습니다.", "아니요", 0.0),
            ("不是，没有这样的条款。", "是", 0.0),
            ("是的，买方可以终止。", "是", 1.0),
            ("这是一个条款。", "否", 0.0),
            ("不是的，没有。", "否", 1.0),
            ("いいえ、ありません。", "はい", 0.0),
            ("はい、あります。", "はい", 1.0),
            ("いいえ、ありません。", "いいえ", 1.0),
            # "예:" / "예)" abbreviate "for example", not "yes"
            ("계약은 자동 갱신되지 않습니다 (예: 만료 시 종료).", "예", 0.0),
            (
                "예: 공급자가 위반한 경우 해지됩니다. 아니요, 갱신은 없습니다.",
                "아니요",
                1.0,
            ),
            ("예) 2024년 계약서. 아니요.", "아니요", 1.0),
            ("질문 (네/아니요): 아니요", "아니요", 1.0),
            ("질문 (네/아니요): 아니요", "네", 0.0),
            ("질문 2 (네/아니요): 네", "네", 1.0),
            # non-misfires: still answers
            ("**네**, 맞습니다.", "예", 1.0),
            ("답변: 예", "예", 1.0),
            ("1. 예, 구매자가 부담합니다.", "예", 1.0),
            ("예외적으로, 아니요.", "아니요", 1.0),
            ("根据合同第3条，是。", "是", 1.0),
            ("合同规定：是", "是", 1.0),
            ("不是。卖方不承担运费。", "否", 1.0),
            ("아닙니다. 상한이 없습니다.", "아니요", 1.0),
            ("아닙니다. 상한이 없습니다.", "예", 0.0),
            ("没有，合同里没有上限。", "否", 1.0),
            ("没有，合同里没有上限。", "是", 0.0),
            # inside a longer word "没有" is no answer ("有没有": whether)
            ("合同有没有上限？是的，有。", "是", 1.0),
            ("否则，买方可以终止合同。", "否", 0.0),
            ("倉庫にはいります。", "はい", 0.0),
            # "아니요"/"아니오" have no second meaning: any punctuation answers
            ("아니요: 계약서에는 없습니다.", "아니요", 1.0),
            ("**아니요**: 없습니다", "아니요", 1.0),
            ("아니오 (계약 제5조).", "아니오", 1.0),
            ("아니요 계약서에는 그런 내용이 없습니다.", "아니요", 1.0),
            ("**네**: 맞습니다.", "네", 1.0),
            # emphasis or an opening quote after the numeral "네" starts a word
            ("계약에는 네 **가지** 조건이 있습니다. 아니요.", "아니요", 1.0),
            ('네 "가지" 조건이 있습니다. 아니요.', "아니요", 1.0),
            ("- **아니요** — 없습니다.", "아니요", 1.0),
            ("「いいえ」、買主は支払いません。", "いいえ", 1.0),
            ("**是的**，卖方承担。", "是", 1.0),
            ("答案：否。", "否", 1.0),
            ("回答:不是。", "否", 1.0),
        ],
    )
    def test_cjk_yes_no_gold_scored_by_leading_polarity(
        self, prediction: str, reference: str, expected: float
    ) -> None:
        assert answer_contains(prediction, reference) == expected

    def test_exact_match_ignores_case_articles_punctuation(self) -> None:
        assert exact_match("the Buyer.", "Buyer") == 1.0
        assert exact_match("Buyer Ltd", "Buyer") == 0.0

    def test_token_f1(self) -> None:
        # pred tokens {vendor, ships, parts}, ref {vendor, ships, tools}
        assert token_f1("Vendor ships parts", "vendor ships tools") == pytest.approx(
            2 / 3
        )
        assert token_f1("unrelated", "vendor") == 0.0
        assert token_f1("", "") == 1.0
        assert token_f1("a", "vendor") == 0.0


class TestScriptAwareTokenF1:
    @pytest.mark.parametrize(
        ("prediction", "reference", "expected"),
        [
            # 3 of 5 letters against 3 of 3.
            ("東京都です。", "東京都", 0.75),
            ("서울은", "서울", 0.8),
            ("2024年に締結", "2024年", 2 * 0.4 / 1.4),
            ("東京", "大阪", 0.0),
            ("The capital is Tokyo.", "Tokyo", 0.5),
        ],
    )
    def test_scripts_without_spaces_score_by_letter(
        self, prediction: str, reference: str, expected: float
    ) -> None:
        # Whitespace words would be whole clauses there: 0 unless exact.
        assert token_f1(prediction, reference) == pytest.approx(expected)

    def test_the_official_normalizations_keep_whitespace_tokens(
        self, config: Config
    ) -> None:
        config.evaluation.answer_normalization = "official_squad"
        report = _report(config, "東京都です", "東京都", {})
        values = {m.metric_type.value: m.value for m in report.metrics}
        assert values["token_f1"] == 0.0
        assert report.metadata["token_f1_tokens"] == "whitespace"
        config.evaluation.answer_normalization = "default"
        report = _report(config, "東京都です", "東京都", {})
        values = {m.metric_type.value: m.value for m in report.metrics}
        assert values["token_f1"] == pytest.approx(2 * 0.6 / 1.6)
        assert report.metadata["token_f1_tokens"] == "script_aware_v3"


class TestLanguageNormalization:

    def test_the_evaluator_normalizes_in_the_questions_language(
        self, config: Config
    ) -> None:
        evaluator = AnswerMatchEvaluator(config)
        result = EvaluationResult(
            query_id="q",
            question="Welcher Fluss fließt durch die Stadt?",
            generated_answer="Der Rhein",
            ground_truth="Rhein",
        )
        report = evaluator.evaluate_single(
            EvaluationQuery(query_id="q", question=result.question), result, "Rhein"
        )
        assert _values(report)["exact_match"] == 1.0
        assert report.metadata["answer_language"] == "de"
        english = _report(config, "Der Rhein", "Rhein", {})
        assert english.metadata["answer_language"] == "en"
        assert _values(english)["exact_match"] == 0.0


def _report(
    config: Config,
    answer: str,
    ground_truth: str,
    metadata: dict,
    question: str = "?",
):
    evaluator = AnswerMatchEvaluator(config)
    result = EvaluationResult(
        query_id="q",
        question=question,
        generated_answer=answer,
        ground_truth=ground_truth,
        metadata=metadata,
    )
    return evaluator.evaluate_single(
        EvaluationQuery(query_id="q", question=question), result, ground_truth
    )


class TestEvaluator:
    def test_max_over_aliases(self, config: Config) -> None:
        report = _report(
            config,
            "Net 30 days",
            "thirty days",
            {"answer_aliases": ["net 30 days", "30 days"]},
        )
        values = {m.metric_type.value: m.value for m in report.metrics}
        assert values == {"answer_contains": 1.0, "exact_match": 1.0, "token_f1": 1.0}

    def test_single_string_alias_accepted(self, config: Config) -> None:
        report = _report(config, "USD 500", "", {"answer_aliases": "usd 500"})
        assert {m.metric_type.value: m.value for m in report.metrics} == {
            "answer_contains": 1.0,
            "exact_match": 1.0,
            "token_f1": 1.0,
        }

    def test_no_reference_skipped(self, config: Config) -> None:
        report = _report(config, "anything", "", {})
        assert report.metrics == []
        assert set(report.metadata["skipped_metrics"]) == {
            "answer_contains",
            "exact_match",
            "token_f1",
        }

    def test_article_only_gold_is_scored(self, config: Config) -> None:
        report = _report(config, "A.", "A", {})
        values = {m.metric_type.value: m.value for m in report.metrics}
        assert values == {"answer_contains": 1.0, "exact_match": 1.0, "token_f1": 1.0}

    @pytest.mark.parametrize(
        ("answer", "gold"),
        [
            # Regression: a gold typed with no-break spaces scored 0 against
            # the same number typed with plain ones.
            ("17 786 419", "17\u00a0786\u00a0419"),
            ("12\u202f500 euros", "12 500 euros"),
            ("12 500 euros", "12,500 euros"),
            ("12500", "12 500"),
        ],
    )
    @pytest.mark.parametrize("metadata", [{}, {"answer_type": "number"}])
    def test_digits_grouped_by_any_space_are_one_number(
        self, config: Config, answer: str, gold: str, metadata: dict
    ) -> None:
        report = _report(config, answer, gold, metadata)
        assert set(_values(report).values()) == {1.0}

    def test_long_answer_contains_gold(self, config: Config) -> None:
        report = _report(
            config, "Payment is due within net 30 days of invoice.", "Net 30 days", {}
        )
        values = {m.metric_type.value: m.value for m in report.metrics}
        assert values["answer_contains"] == 1.0
        assert values["exact_match"] == 0.0

    def test_contains_matches_alias(self, config: Config) -> None:
        report = _report(
            config,
            "The Buyer pays USD 1,000.",
            "one thousand",
            {"answer_aliases": ["1000"]},
        )
        values = {m.metric_type.value: m.value for m in report.metrics}
        assert values["answer_contains"] == 1.0

    def test_contains_miss(self, config: Config) -> None:
        report = _report(config, "The Vendor ships parts.", "Buyer", {})
        values = {m.metric_type.value: m.value for m in report.metrics}
        assert values["answer_contains"] == 0.0

    def test_resolver_maps_type(self) -> None:
        assert (
            EvaluationManager._resolve_evaluator_class(EvaluatorType.ANSWER_MATCH)
            is AnswerMatchEvaluator
        )


# The answer prompt's shape: a one-sentence answer, then its support.
_DEPOT_ANSWER = (
    "## Answer\n\nDepot stores widgets for Vendor.\n"
    "Support: the context links Depot and Vendor through widget flows."
)


def _values(report) -> dict[str, float]:
    return {m.metric_type.value: m.value for m in report.metrics}


class TestAnswerSpan:
    def test_first_line_skips_headings_and_blank_lines(self) -> None:
        assert first_answer_line(_DEPOT_ANSWER) == "Depot stores widgets for Vendor."
        assert first_answer_line("# Only a heading") == "# Only a heading"

    @pytest.mark.parametrize(("span", "f1"), [("full", 1 / 8), ("first_line", 1 / 3)])
    def test_em_and_f1_read_the_configured_span(
        self, config: Config, span: str, f1: float
    ) -> None:
        # Before, EM/F1 always read the whole answer: the supporting
        # sentence diluted F1 to 1/8 for a correct answer.
        config.evaluation.answer_span = span
        report = _report(config, _DEPOT_ANSWER, "Depot", {})
        values = _values(report)
        assert values["token_f1"] == pytest.approx(f1)
        assert values["exact_match"] == 0.0
        # answer_contains always reads the whole answer.
        assert values["answer_contains"] == 1.0
        assert report.metadata["answer_span"] == span

    def test_the_default_is_first_line(self) -> None:
        assert Config().evaluation.answer_span == "first_line"


class _SpanChain:
    def __init__(self, reply: str | Exception) -> None:
        self.reply = reply
        self.calls: list[dict] = []

    async def ainvoke(self, inputs: dict) -> str:
        self.calls.append(inputs)
        if isinstance(self.reply, Exception):
            raise self.reply
        return self.reply


def _extracting(mocker, config: Config, reply: str | Exception):
    config.evaluation.answer_span = "extracted"
    chain = _SpanChain(reply)
    setup = mocker.patch.object(
        answer_match_evaluator, "setup_chain", return_value=chain
    )
    mocker.patch.object(answer_match_evaluator.Providers, "resolve")
    evaluator = AnswerMatchEvaluator(config)
    assert setup.call_args.args[1] == config.model_id(ModelRole.ANSWER_SPAN)
    return evaluator, chain


async def _ascore(evaluator, answer: str, gold: str, question: str = "Who?"):
    result = EvaluationResult(
        query_id="q", question=question, generated_answer=answer, ground_truth=gold
    )
    return await evaluator.aevaluate_single(
        EvaluationQuery(query_id="q", question=question), result, gold
    )


class TestExtractedSpan:
    @pytest.mark.parametrize("span", ["first_line", "extracted"])
    async def test_a_decline_scores_zero_without_a_span_call(
        self, mocker, config, span
    ) -> None:
        # The decline names the gold answer; before, answer_contains gave it 1.
        evaluator, chain = _extracting(mocker, config, "Depot")
        evaluator.answer_span = span
        result = EvaluationResult(
            query_id="q",
            question="Who?",
            generated_answer="The context names Depot but not who runs it.",
            ground_truth="Depot",
            abstained=True,
        )
        report = await evaluator.aevaluate_single(
            EvaluationQuery(query_id="q", question="Who?"), result, "Depot"
        )
        assert _values(report) == {
            "answer_contains": 0.0,
            "exact_match": 0.0,
            "token_f1": 0.0,
        }
        assert report.metadata["abstained"] is True
        assert chain.calls == []

    async def test_a_short_span_scores_like_the_papers(self, mocker, config) -> None:
        evaluator, chain = _extracting(mocker, config, '"Depot"\n')
        report = await _ascore(evaluator, _DEPOT_ANSWER, "Depot")
        assert _values(report)["exact_match"] == 1.0
        assert _values(report)["token_f1"] == 1.0
        assert report.metadata["scored_span"] == "Depot"
        assert chain.calls == [{"question": "Who?", "answer": _DEPOT_ANSWER}]

    async def test_spans_are_cached_per_question_and_answer(
        self, mocker, config
    ) -> None:
        evaluator, chain = _extracting(mocker, config, "Depot")
        await _ascore(evaluator, _DEPOT_ANSWER, "Depot")
        await _ascore(evaluator, _DEPOT_ANSWER, "Depot")
        assert len(chain.calls) == 1
        await _ascore(evaluator, _DEPOT_ANSWER, "Depot", question="Where?")
        assert len(chain.calls) == 2

    @pytest.mark.parametrize(
        "reply", [RuntimeError("throttled"), "", "Harbor"]  # Harbor: not in it
    )
    async def test_a_failed_extraction_falls_back_to_the_first_line(
        self, mocker, config, reply
    ) -> None:
        evaluator, _ = _extracting(mocker, config, reply)
        report = await _ascore(evaluator, _DEPOT_ANSWER, "Depot")
        assert _values(report)["token_f1"] == pytest.approx(1 / 3)
        assert report.metadata["scored_span"] == "Depot stores widgets for Vendor."
        assert report.metadata["answer_span_fallback"]

    @pytest.mark.parametrize(
        "error",
        [
            pytest.param("connect", id="unreachable"),
            pytest.param("configuration", id="no-credentials"),
            pytest.param("capacity", id="throttled-after-retries"),
        ],
    )
    async def test_a_span_model_failure_no_answer_causes_fails_em_and_f1(
        self, mocker, config, error: str
    ) -> None:
        # With the span model out of reach every span fell back to
        # the first line, the run said answer_span: extracted and exited 0.
        import httpx

        from unified_kg_rag.shared.exceptions import (
            ModelCapacityError,
            ModelConfigurationError,
        )

        exc: Exception = {
            "connect": httpx.ConnectError(
                "refused", request=httpx.Request("POST", "http://127.0.0.1:9/v1")
            ),
            "configuration": ModelConfigurationError("no valid AWS credentials"),
            "capacity": ModelCapacityError("refused for capacity"),
        }[error]
        evaluator, _ = _extracting(mocker, config, exc)
        report = await _ascore(evaluator, _DEPOT_ANSWER, "Depot")
        # answer_contains reads the first line, no span: still scored.
        assert _values(report) == {"answer_contains": 1.0}
        assert set(report.metadata["failed_metrics"]) == {"exact_match", "token_f1"}
        assert "answer_span_fallback" not in report.metadata
        assert "scored_span" not in report.metadata

    async def test_no_answer_scores_an_empty_span(self, mocker, config) -> None:
        evaluator, _ = _extracting(mocker, config, "NO_ANSWER")
        report = await _ascore(evaluator, "The context does not say.", "Depot")
        assert _values(report)["token_f1"] == 0.0
        assert report.metadata["scored_span"] == ""
        assert "answer_span_fallback" not in report.metadata
        # Marked, so the run's answer_span_statistics count it.
        assert report.metadata["answer_span_empty"] is True
        found = await _ascore(
            _extracting(mocker, config, "Depot")[0], _DEPOT_ANSWER, "Depot"
        )
        assert "answer_span_empty" not in found.metadata

    @pytest.mark.parametrize(
        ("answer", "span"),
        [
            ("บริษัท Acme ตั้งอยู่ที่กรุงเทพมหานคร", "กรุงเทพมหานคร"),
            ("Acme נמצאת בירושלים.", "ירושלים"),
        ],
    )
    async def test_a_thai_or_hebrew_span_is_found_in_its_answer(
        self, mocker, config, answer: str, span: str
    ) -> None:
        # Regression (rv23 eval 2): the span was not "in" the answer, so it
        # fell back to the first line.
        evaluator, _ = _extracting(mocker, config, span)
        report = await _ascore(evaluator, answer, span)
        assert report.metadata["scored_span"] == span
        assert "answer_span_fallback" not in report.metadata
        assert _values(report)["exact_match"] == 1.0

    async def test_a_yes_no_span_need_not_be_verbatim(self, mocker, config) -> None:
        evaluator, _ = _extracting(mocker, config, "no")
        report = await _ascore(evaluator, "The clause does not apply.", "No")
        assert _values(report)["exact_match"] == 1.0

    @pytest.mark.parametrize(
        ("answer", "span", "gold", "first_line"),
        [
            # ARCH baseline: 34 of 150 answers were scored on "yes"/"no"
            # though no gold was a yes/no answer.
            (
                "Yes, Tom Hood wrote it.\nSupport: [1]",
                "yes",
                "Tom Hood",
                "Yes, Tom Hood wrote it.",
            ),
            (
                "Vendor: the clause does not apply.",
                "no",
                "Vendor",
                "Vendor: the clause does not apply.",
            ),
            ("네, 서울입니다.", "네", "서울", "네, 서울입니다."),
        ],
    )
    async def test_a_yes_no_span_is_the_span_only_for_a_yes_no_gold(
        self, mocker, config, answer: str, span: str, gold: str, first_line: str
    ) -> None:
        evaluator, _ = _extracting(mocker, config, span)
        report = await _ascore(evaluator, answer, gold)
        assert report.metadata["scored_span"] == first_line
        assert report.metadata["answer_span_fallback"]
        assert _values(report)["token_f1"] > 0.0
        # The same span stays the span for a yes/no gold (the span cache
        # holds the model's reply, not the gold's reading of it).
        report = await _ascore(evaluator, answer, span)
        assert report.metadata["scored_span"] == span
        assert "answer_span_fallback" not in report.metadata
        assert _values(report)["exact_match"] == 1.0

    async def test_a_yes_no_alias_makes_a_yes_no_gold(self, mocker, config) -> None:
        evaluator, _ = _extracting(mocker, config, "yes")
        result = EvaluationResult(
            query_id="q",
            question="Is it signed?",
            generated_answer="Yes, it is signed.",
            ground_truth="signed",
            metadata={"answer_aliases": ["yes"]},
        )
        report = await evaluator.aevaluate_single(
            EvaluationQuery(query_id="q", question="Is it signed?"), result, "signed"
        )
        assert report.metadata["scored_span"] == "yes"
        assert _values(report)["exact_match"] == 1.0

    async def test_no_reference_makes_no_model_call(self, mocker, config) -> None:
        evaluator, chain = _extracting(mocker, config, "Depot")
        report = await _ascore(evaluator, _DEPOT_ANSWER, "")
        assert report.metrics == [] and chain.calls == []

    def test_the_sync_path_refuses_a_model_call(self, mocker, config) -> None:
        evaluator, _ = _extracting(mocker, config, "Depot")
        with pytest.raises(EvaluationException, match="aevaluate_single"):
            evaluator.evaluate_single(
                EvaluationQuery(query_id="q", question="?"),
                EvaluationResult(
                    query_id="q", question="?", generated_answer="x", ground_truth=""
                ),
                "Depot",
            )

    def test_other_spans_build_no_model(self, mocker, config) -> None:
        setup = mocker.patch.object(answer_match_evaluator, "setup_chain")
        AnswerMatchEvaluator(config)
        setup.assert_not_called()


class TestContainsReadsTheAnswerProper:
    """``answer_contains`` reads the answer's first line, not the support
    after it, which quotes the context (ARCH baseline: 11 of 72 hits named
    the gold only there, beside a wrong answer)."""

    @pytest.mark.parametrize(
        ("answer", "gold", "expected"),
        [
            (
                "Answer: The parent company is Apple Records.\n\n"
                "Support: Apple Records is a division of Apple Corps Ltd.",
                "Apple Corps",
                0.0,
            ),
            ("## Answer\nApple Corps owns it.\n\nSupport: ...", "Apple Corps", 1.0),
            # A yes/no gold by the first line's polarity, not the support's.
            ("The clause does not apply.\nSupport: yes, it was signed.", "yes", 0.0),
            ("Yes, it was signed.\nSupport: no clause says otherwise.", "yes", 1.0),
        ],
    )
    @pytest.mark.parametrize("span", ["first_line", "full"])
    def test_the_support_is_not_read(
        self, config: Config, span: str, answer: str, gold: str, expected: float
    ) -> None:
        config.evaluation.answer_span = span
        assert _values(_report(config, answer, gold, {}))["answer_contains"] == expected

    def test_a_support_line_opening_with_a_marker_stays_apart(
        self, config: Config
    ) -> None:
        # The markers' strip took the line break before "[11]" with
        # it, so the first line ran on into the support, which names the
        # gold beside a wrong answer (1.0 before).
        config.search.citations.enabled = True
        answer = (
            "The track is in Forest Acres, South Carolina [13].\n\n"
            "[11] Tucson Raceway Park is a track in Tucson, Arizona."
        )
        report = _report(config, answer, "Tucson Raceway Park", {})
        assert _values(report)["answer_contains"] == 0.0
        assert report.metadata["scored_span"] == (
            "The track is in Forest Acres, South Carolina."
        )

    @pytest.mark.parametrize(
        "answer",
        [
            # A comprehensive (markdown) answer's openings: a bold title, a
            # bold or plain label, a preamble ending in a colon, a thematic
            # break, each on a line of its own (each scored 0 before).
            "**Parent Company of Apple Records**\n\nApple Corps Ltd. owns it.",
            "**Answer**\nApple Corps Ltd.",
            "**Answer:**\nApple Corps Ltd.",
            "Answer:\nApple Corps Ltd.",
            "Based on the information in the dataset:\n\nApple Corps Ltd.",
            "---\nApple Corps Ltd. owns it.",
            "## Ownership\n\n---\n\n*Short answer*:\nApple Corps Ltd.",
        ],
    )
    def test_a_lead_in_line_is_read_with_the_line_it_announces(
        self, config: Config, answer: str
    ) -> None:
        assert (
            _values(_report(config, answer, "Apple Corps", {}))["answer_contains"]
            == 1.0
        )

    @pytest.mark.parametrize(
        ("answer", "gold", "expected"),
        [
            # A bold opening that is the answer is not skipped: a skipped
            # "**Yes.**" would leave the polarity unread.
            ("**Yes.**\n\nThe contract was signed.", "yes", 1.0),
            ("**Apple Corps Ltd.**\n\nIt owns the label.", "Apple Corps", 1.0),
            # The line read after a lead-in is the next one only: the
            # support after it is still not read.
            (
                "**Answer**\nThe parent is EMI.\nSupport: Apple Corps Ltd.",
                "Apple Corps",
                0.0,
            ),
            # Emphasis inside a line, or text after it, is no lead-in.
            ("**Answer:** EMI.\nApple Corps Ltd.", "Apple Corps", 0.0),
            # An emphasized sentence is the answer, not a lead-in: the
            # support bullet after it, quoting the context, is not read.
            (
                "**The context names only the label's founders.**\n"
                "- Apple Corps Ltd. owns it [1].",
                "Apple Corps",
                0.0,
            ),
            ("**Il a été fondé en 1968.**\n- Apple Corps Ltd.", "Apple Corps", 0.0),
            ("**它由披头士创立。**\n- Apple Corps Ltd.", "Apple Corps", 0.0),
            ('*"The parent is EMI."*\n- Apple Corps Ltd.', "Apple Corps", 0.0),
        ],
    )
    def test_a_lead_in_reads_one_line_more_and_no_more(
        self, config: Config, answer: str, gold: str, expected: float
    ) -> None:
        assert _values(_report(config, answer, gold, {}))["answer_contains"] == expected

    def test_the_set_block_starts_where_the_first_line_does(self) -> None:
        assert first_answer_block("**Parties**\nVendor and Buyer.\n- Depot") == (
            "**Parties** Vendor and Buyer.\nDepot"
        )
        assert first_answer_block("---\n- Vendor\n- Buyer") == "Vendor\nBuyer"

    def test_the_manifest_records_it(self, config: Config) -> None:
        assert answer_match_evaluator.answer_scoring(config)[
            "answer_contains_reads"
        ] == ("first_line_v4")


class TestHotpotQARule:
    @pytest.mark.parametrize(
        ("mode", "f1"), [("official_squad", 0.5), ("hotpotqa", 0.0)]
    )
    def test_yes_no_gets_no_partial_credit(
        self, config: Config, mode: str, f1: float
    ) -> None:
        config.evaluation.answer_normalization = mode
        report = _report(config, "No, it is", "no", {})
        assert _values(report)["token_f1"] == pytest.approx(f1)

    def test_equal_yes_no_still_scores(self, config: Config) -> None:
        config.evaluation.answer_normalization = "hotpotqa"
        assert _values(_report(config, "Yes.", "yes", {}))["token_f1"] == 1.0
        # Other golds keep partial credit, with the official normalization.
        report = _report(config, "Depot and Mill", "Depot", {})
        assert _values(report)["token_f1"] == pytest.approx(0.5)


@pytest.mark.parametrize(
    ("question", "answer", "gold", "contains"),
    [
        # A gold of 0: an absence with no number but the question's.
        ("¿Cuántos proveedores hay en el lote 7?", "En el lote 7 no hay.", "0", 1.0),
        ("仕入先は従業員100人以上で何社?", "100人以上の仕入先はありません。", "0", 1.0),
        ("직원 100명 이상인 공급업체는 몇 곳?", "그런 공급업체는 없습니다.", "0", 1.0),
        ("员工超过100人的供应商有几家？", "员工超过100人的供应商没有。", "0", 1.0),
        ("Сколько поставщиков в лоте 7?", "В лоте 7 поставщиков нет.", "0", 1.0),
        # A number of its own may be a count: no 0.
        ("¿Cuántos proveedores hay?", "No hay más de tres.", "0", 0.0),
        ("How many suppliers does Acme have?", "No, it has 3.", "0", 0.0),
        ("How many suppliers?", "It has 5 plants but no suppliers.", "0", 0.0),
        # No absence: a 0 needs one.
        ("How many suppliers are in lot 7?", "Lot 7.", "0", 0.0),
        # A gold other than 0 is any number the answer writes.
        ("Quanti fornitori ha avuto Acme?", "Non ha mai avuto più di tre.", "3", 1.0),
        ("Does Acme have 4 suppliers?", "Yes, 4.", "4", 1.0),
        ("Does Acme have 4 suppliers?", "No, 3.", "3", 1.0),
        ("Does Acme have 4 suppliers?", "No, 3.", "4", 0.0),
        # Only the first line is read: the support below it is not.
        ("How many suppliers?", "The context does not say.\n\n- Lot 3 [1].", "3", 0.0),
        ("How many suppliers?", "# Answer\nThree suppliers.\n- 5 plants", "3", 1.0),
        # An em-dash before a number sets it off; it is no minus.
        ("How many suppliers are in Seoul?", "3 vendors \u20142 in Seoul", "2", 1.0),
        ("How many suppliers?", "Total: \u20154.", "4", 1.0),
    ],
)
def test_a_number_item_reads_the_question(
    config: Config, question: str, answer: str, gold: str, contains: float
) -> None:
    report = _report(config, answer, gold, {"answer_type": "number"}, question)
    assert _values(report)["answer_contains"] == contains


def test_a_number_gold_of_several_numbers_is_matched_as_a_phrase() -> None:
    gold = "3 (as of 2024)"
    # Not read as 3 (or 2024) anywhere in the answer: the phrase must appear.
    assert (
        answer_match_evaluator.number_matches("Acme has 3 suppliers as of 2024.", gold)
        == 0.0
    )
    assert answer_match_evaluator.number_matches("2024", gold) == 0.0
    assert (
        answer_match_evaluator.number_matches("Acme has 3 (as of 2024).", gold) == 1.0
    )
    assert answer_match_evaluator.number_matches("Two suppliers.", "2 or 3") == 0.0


_SET = {
    "answer_type": "set",
    "answer_items": ["Acme", "Beta", "Gamma"],
    "answer_candidates": ["Acme", "Beta", "Delta", "Gamma", "Zeta"],
}


class TestSetAnswerBlock:
    """With candidates, a set answer is read from the block that answers
    (the extracted span, or the first line and the list right after it),
    so naming another candidate further down is no wrong pick."""

    @pytest.mark.parametrize(
        "answer",
        [
            "The top three are Acme, Beta and Gamma.\nDelta is fourth.",
            "The top three vendors are:\n\n1. Acme\n2. Beta\n3. Gamma\n\n"
            "Delta and Zeta follow with two buyers each.",
            "## Top vendors\n- Acme (5)\n- Beta (4)\n- Gamma (4)\n\nDelta has 3.",
            "상위 세 곳은 다음과 같습니다.\n\n- Acme\n- Beta\n- Gamma\n\n"
            "Delta는 네 번째입니다.",
            "上位三社は次のとおりです。\n・Acme\n・Beta\n・Gamma\nDeltaは四番目です。",
            "前三家供应商：\n1、Acme\n2、Beta\n3、Gamma\nDelta排第四。",
            "1、Acme\n2、Beta\n3、Gamma\nDelta排第四。",
        ],
    )
    def test_a_later_mention_is_no_pick(self, config: Config, answer: str) -> None:
        report = _report(config, answer, "Acme, Beta, Gamma", _SET)
        assert _values(report)["answer_contains"] == 1.0

    @pytest.mark.parametrize(
        "answer",
        [
            "The top three are Acme, Beta and Delta.\nGamma is fourth.",
            "The top three vendors are:\n1. Acme\n2. Delta\n3. Beta\n4. Gamma",
            "The vendors are Acme and Beta.\nGamma and Delta follow.",
        ],
    )
    def test_the_answering_block_decides(self, config: Config, answer: str) -> None:
        report = _report(config, answer, "Acme, Beta, Gamma", _SET)
        assert _values(report)["answer_contains"] == 0.0

    def test_without_candidates_the_whole_answer_counts(self, config) -> None:
        metadata = {k: v for k, v in _SET.items() if k != "answer_candidates"}
        answer = "Acme and Beta lead.\nGamma is third; Delta fourth."
        report = _report(config, answer, "Acme, Beta, Gamma", metadata)
        assert _values(report)["answer_contains"] == 1.0

    async def test_the_extracted_span_is_the_block(self, mocker, config) -> None:
        evaluator, _ = _extracting(mocker, config, "Acme, Beta and Gamma")
        answer = (
            "Based on the supply records, Acme, Beta and Gamma supply the most "
            "buyers, ahead of Delta."
        )
        result = EvaluationResult(
            query_id="q",
            question="Which three?",
            generated_answer=answer,
            ground_truth="Acme, Beta, Gamma",
            metadata=_SET,
        )
        report = await evaluator.aevaluate_single(
            EvaluationQuery(query_id="q", question="Which three?"),
            result,
            "Acme, Beta, Gamma",
        )
        assert _values(report)["answer_contains"] == 1.0


class TestGoldInOtherLanguage:
    """A gold in the documents' script, asked in another: the answer is in
    the question's language, so the phrase match cannot score it."""

    @pytest.mark.parametrize(
        ("language", "references", "other"),
        [
            ("en", ["1997년"], True),
            ("en", ["エチオピア"], True),
            ("ko", ["東京"], True),
            # An alias in the question's language, or a gold without letters.
            ("en", ["윤치호", "Yun Chi-ho"], False),
            ("en", ["1815"], False),
            ("ja", ["東京"], False),
            # A Latin gold: quoted as written in any language.
            ("ko", ["AWS"], False),
        ],
    )
    def test_gold_in_other_language(
        self, language: str, references: list[str], other: bool
    ) -> None:
        assert (
            answer_match_evaluator.gold_in_other_language(language, references) is other
        )

    async def test_run_warns_once_per_item(
        self, config: Config, caplog: pytest.LogCaptureFixture
    ) -> None:
        evaluator = AnswerMatchEvaluator(config)

        def item(query_id: str, question: str, gold: str, **metadata: object):
            result = EvaluationResult(
                query_id=query_id,
                question=question,
                generated_answer="The crisis was in 1997.",
                ground_truth=gold,
                metadata=metadata,
            )
            return EvaluationQuery(query_id=query_id, question=question), result

        items = [
            item("x1", "When was the crisis?", "1997년"),
            item("x2", "When was the crisis?", "1997년", answer_type="number"),
            item("s1", "When was the crisis?", "1997"),
        ]
        queries = [q for q, _ in items]
        results = [r for _, r in items]
        golds = [r.ground_truth for r in results]
        with caplog.at_level(logging.WARNING):
            reports = await evaluator.aevaluate_batch(queries, results, golds)
            # A second strategy's answers to the same items: named once.
            await evaluator.aevaluate_batch(queries, results, golds)
        warnings = [
            r.getMessage()
            for r in caplog.records
            if "another language" in r.getMessage()
        ]
        assert len(warnings) == 1
        assert "1 of 3 items" in warnings[0] and "'x1'" in warnings[0]
        # The number item is read as a number in any language.
        by_id = {r.query_id: _values(r) for r in reports}
        assert by_id["x1"]["answer_contains"] == 0.0
        assert by_id["x2"]["answer_contains"] == 1.0


async def test_a_span_setting_change_refuses_the_comparison_but_not_old_runs() -> None:
    # The span prompt's digest is part of answer_scoring: two runs that
    # record different prompts are not compared, and a run saved before
    # it was recorded is compared on the rest.
    from unified_kg_rag.evaluation.answer_match_evaluator import (
        SPAN_PROMPT_KEY,
        answer_scoring,
        same_span_setting,
    )
    from unified_kg_rag.evaluation.saved_results import check_answer_scoring

    config = Config()
    config.evaluation.answer_span = "extracted"
    now = answer_scoring(config)
    assert now[SPAN_PROMPT_KEY]
    old = {k: v for k, v in now.items() if k != SPAN_PROMPT_KEY}
    assert (
        check_answer_scoring(
            [("a", {"answer_scoring": now}), ("b", {"answer_scoring": old})]
        )
        == []
    )
    changed = {**now, SPAN_PROMPT_KEY: "0" * 16}
    with pytest.raises(EvaluationException):
        check_answer_scoring(
            [("a", {"answer_scoring": now}), ("b", {"answer_scoring": changed})]
        )
    assert same_span_setting(now, now)
    assert not same_span_setting(old, now) and not same_span_setting(changed, now)
