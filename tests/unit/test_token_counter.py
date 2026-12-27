# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Unit tests for BedrockTokenCounter (Bedrock-only counting + degradation)."""

from __future__ import annotations

import hashlib
import logging
import os
import tempfile
import threading
import weakref
from pathlib import Path
from typing import Any

import pytest
from botocore.exceptions import ClientError

from tests.fixtures.language_matrix import MATRIX, MATRIX_IDS
from unified_kg_rag.adapters.aws import token_counter
from unified_kg_rag.adapters.aws.token_counter import (
    BedrockTokenCounter,
    is_count_tokens_known_unsupported,
)
from unified_kg_rag.adapters.llm.token_estimate import estimate_token_count

pytestmark = pytest.mark.unit


@pytest.fixture(autouse=True)
def _isolate_unsupported_cache(monkeypatch) -> None:
    # The negative cache is process-wide; give every test a fresh one.
    monkeypatch.setattr(token_counter, "_unsupported_model_ids", set())
    monkeypatch.setattr(
        token_counter, "_unsupported_by_client", weakref.WeakKeyDictionary()
    )


class TestEstimateTokenCount:
    def test_empty_is_zero(self) -> None:
        assert estimate_token_count("") == 0

    def test_never_zero_for_nonempty(self) -> None:
        assert estimate_token_count("가") == 1
        assert estimate_token_count("a") == 1

    def test_space_delimited_text_counts_at_least_its_words(self) -> None:
        assert estimate_token_count("a b c d e f g h") == 8


# English, beside the language matrix: its text and its cl100k / o200k counts.
_ENGLISH = (
    "The vendor delivered the lidar units to the warehouse on the second of "
    "June. The buyer approved the invoice after the inspection.",
    (25, 24),
)
_BPE_SAMPLES = [(s.text, s.bpe_tokens) for s in MATRIX] + [_ENGLISH]
_BPE_IDS = [*MATRIX_IDS, "en"]


@pytest.mark.parametrize(("text", "bpe_tokens"), _BPE_SAMPLES, ids=_BPE_IDS)
def test_the_estimate_lies_between_two_bpe_vocabularies(
    text: str, bpe_tokens: tuple[int, int]
) -> None:
    # Against real tokenizers, not the formula: at least half what the
    # coarser vocabulary (cl100k) counts, so an over-limit text is cut before
    # the call, and at most twice what the finer one (o200k) counts, so a
    # budget is not wasted. A flat 4 characters per token counted a quarter
    # of the Hindi, Thai and Hebrew tokens.
    estimate = estimate_token_count(text)
    assert max(bpe_tokens) / 2 <= estimate <= 2 * min(bpe_tokens), estimate


def _cached_encodings() -> list[Any]:
    tiktoken = pytest.importorskip("tiktoken")

    cache = Path(
        os.environ.get("TIKTOKEN_CACHE_DIR")
        or os.environ.get("DATA_GYM_CACHE_DIR")
        or Path(tempfile.gettempdir()) / "data-gym-cache"
    )
    urls = [
        "https://openaipublic.blob.core.windows.net/encodings/cl100k_base.tiktoken",
        "https://openaipublic.blob.core.windows.net/encodings/o200k_base.tiktoken",
    ]
    if not all(
        (cache / hashlib.sha1(u.encode(), usedforsecurity=False).hexdigest()).exists()
        for u in urls
    ):
        pytest.skip("tiktoken's cl100k_base and o200k_base are not cached")
    return [tiktoken.get_encoding(n) for n in ("cl100k_base", "o200k_base")]


@pytest.mark.parametrize(("text", "bpe_tokens"), _BPE_SAMPLES, ids=_BPE_IDS)
def test_the_recorded_bpe_counts_are_tiktokens(
    text: str, bpe_tokens: tuple[int, int]
) -> None:
    # Run where tiktoken has both vocabularies cached (no download).
    encodings = _cached_encodings()
    assert tuple(len(e.encode(text)) for e in encodings) == bpe_tokens


def test_count_tokens_degrades_to_script_aware_estimate(mocker) -> None:
    # When the Bedrock API raises, count_tokens must fall back to the
    # script-aware estimate (not whitespace split) for a space-less string.
    counter = BedrockTokenCounter("model", object())
    mocker.patch.object(counter, "_cached_count", side_effect=RuntimeError("api down"))
    text = "한국어문장입니다이것은긴문장이다"
    assert counter.count_tokens(text) == estimate_token_count(text)


class FakeBedrockClient:
    """Returns a fixed token count proportional to character length.

    Mirrors the real CountTokens wire shape: the payload nests under ``input``
    and the response key is ``inputTokens``. An earlier fake accepted a
    top-level ``converse=`` and returned ``totalTokens``, which matched the
    (wrong) call the adapter made — so the tests passed while every real call
    failed and silently degraded to the estimate.
    """

    def __init__(self, chars_per_token: int = 4) -> None:
        self.chars_per_token = chars_per_token
        self.calls = 0

    def count_tokens(self, **kwargs) -> dict:
        self.calls += 1
        if "converse" in kwargs:
            raise AssertionError(
                "'converse' must be nested under 'input', not passed top-level"
            )
        text = kwargs["input"]["converse"]["messages"][0]["content"][0]["text"]
        return {"inputTokens": max(1, len(text) // self.chars_per_token)}


class FailingClient:
    def count_tokens(self, **kwargs) -> dict:
        raise RuntimeError("model does not support count_tokens")


def test_uses_bedrock_api() -> None:
    counter = BedrockTokenCounter("model", FakeBedrockClient(chars_per_token=4))
    assert counter.count_tokens("a" * 40) == 10


def test_empty_text_is_zero_without_api_call() -> None:
    client = FakeBedrockClient()
    counter = BedrockTokenCounter("model", client)
    assert counter.count_tokens("") == 0
    assert client.calls == 0


def test_lru_cache_avoids_repeat_calls() -> None:
    client = FakeBedrockClient()
    counter = BedrockTokenCounter("model", client)
    counter.count_tokens("hello world")
    counter.count_tokens("hello world")
    assert client.calls == 1


def test_degrades_to_word_count_on_api_failure() -> None:
    counter = BedrockTokenCounter("model", FailingClient())
    # No exception propagates; degrades to whitespace word count.
    assert counter.count_tokens("one two three four") == 4


def test_request_uses_documented_count_tokens_wire_shape() -> None:
    # Regression: the request must nest 'converse' under 'input' and read
    # 'inputTokens' back. Getting either wrong is invisible at runtime — the
    # failure is swallowed by the estimate fallback — so pin the shape here.
    captured: dict[str, object] = {}

    class _Recorder:
        def count_tokens(self, **kwargs: object) -> dict:
            captured.update(kwargs)
            return {"inputTokens": 7}

    counter = BedrockTokenCounter("model-x", _Recorder())
    assert counter.count_tokens("hello") == 7
    assert captured["modelId"] == "model-x"
    assert "converse" not in captured
    payload = captured["input"]
    assert isinstance(payload, dict)
    assert payload["converse"]["messages"][0]["content"][0]["text"] == "hello"


def test_truncate_converges_under_limit() -> None:
    counter = BedrockTokenCounter("model", FakeBedrockClient(chars_per_token=4))
    text = "word " * 200  # ~1000 chars -> ~250 tokens
    truncated, count = counter.truncate_to_token_limit(text, max_tokens=50)
    assert count <= 50
    assert len(truncated) < len(text)


def test_truncate_noop_when_within_limit() -> None:
    counter = BedrockTokenCounter("model", FakeBedrockClient())
    text = "short text"
    truncated, count = counter.truncate_to_token_limit(text, max_tokens=1000)
    assert truncated == text


# --------------------------------------------------------------------------- #
# Negative cache for models that reject CountTokens
# --------------------------------------------------------------------------- #
_UNSUPPORTED_MODEL_MESSAGE = "The provided model doesn't support counting tokens."


def _client_error(code: str, message: str | None = None) -> ClientError:
    if message is None:
        # A ValidationException is only permanent when it names the model as
        # unsupported; other codes are permanent regardless of the message.
        message = (
            _UNSUPPORTED_MODEL_MESSAGE if code == "ValidationException" else "synthetic"
        )
    return ClientError({"Error": {"Code": code, "Message": message}}, "CountTokens")


class ErrorClient:
    """Raises a configured error on every call and counts calls."""

    def __init__(self, error: Exception) -> None:
        self.error = error
        self.calls = 0

    def count_tokens(self, **kwargs: object) -> dict:
        self.calls += 1
        raise self.error


@pytest.mark.parametrize(
    "code",
    [
        "ValidationException",
        "AccessDeniedException",
        "UnknownOperationException",
        "ResourceNotFoundException",
    ],
)
def test_unsupported_error_makes_exactly_one_api_call(code: str) -> None:
    client = ErrorClient(_client_error(code))
    counter = BedrockTokenCounter("unsupported-model", client)
    texts = ["same text"] * 5 + [f"different text {i}" for i in range(20)]
    results = [counter.count_tokens(t) for t in texts]
    assert client.calls == 1
    assert results == [estimate_token_count(t) for t in texts]


def test_counts_via_api_turns_off_once_the_model_rejects_count_tokens() -> None:
    # TokenManager reads this to choose concurrent vs inline counting.
    client = ErrorClient(_client_error("AccessDeniedException"))
    counter = BedrockTokenCounter("via-api-model", client)
    assert counter.counts_via_api
    counter.count_tokens("alpha")
    assert not counter.counts_via_api
    assert not BedrockTokenCounter("x", None).counts_via_api
    assert not BedrockTokenCounter("y", client, api_supported=False).counts_via_api


def test_negative_cache_is_shared_across_instances_of_same_model() -> None:
    first = ErrorClient(_client_error("ValidationException"))
    BedrockTokenCounter("shared-model", first).count_tokens("alpha")
    second = ErrorClient(_client_error("ValidationException"))
    BedrockTokenCounter("shared-model", second).count_tokens("beta")
    assert first.calls == 1
    assert second.calls == 0


@pytest.mark.parametrize("code", ["AccessDeniedException", "ResourceNotFoundException"])
def test_a_denial_turns_the_api_off_for_its_client_only(code: str) -> None:
    # A denial (one profile lacks bedrock:CountTokens) or a
    # missing resource (one region) is the client's, not the model's: a
    # counter with another client must still call the API.
    denied = ErrorClient(_client_error(code))
    first = BedrockTokenCounter("shared-model", denied)
    first.count_tokens("alpha")
    first.count_tokens("beta")
    assert denied.calls == 1 and not first.counts_via_api
    # Another counter on the denied client skips it too.
    assert not BedrockTokenCounter("shared-model", denied).counts_via_api
    works = FakeBedrockClient(chars_per_token=4)
    second = BedrockTokenCounter("shared-model", works)
    assert second.counts_via_api
    assert second.count_tokens("a" * 40) == 10
    assert works.calls == 1
    assert not is_count_tokens_known_unsupported("shared-model")


def test_negative_cache_is_per_model_id() -> None:
    BedrockTokenCounter(
        "bad-model", ErrorClient(_client_error("ValidationException"))
    ).count_tokens("alpha")
    good = FakeBedrockClient(chars_per_token=4)
    assert BedrockTokenCounter("good-model", good).count_tokens("a" * 40) == 10
    assert good.calls == 1


@pytest.mark.parametrize(
    "error",
    [
        _client_error("ValidationException", "Malformed input request: text is blank"),
        _client_error("ThrottlingException"),
        _client_error("ServiceUnavailableException"),
        _client_error("InternalServerException"),
        _client_error("ModelNotReadyException"),
        TimeoutError("read timed out"),
        RuntimeError("connection reset"),
    ],
)
def test_transient_error_does_not_disable_api(error: Exception) -> None:
    client = ErrorClient(error)
    counter = BedrockTokenCounter("flaky-model", client)
    counter.count_tokens("one two")
    counter.count_tokens("one two")
    counter.count_tokens("three four")
    assert client.calls == 3
    assert not is_count_tokens_known_unsupported("flaky-model")


@pytest.mark.parametrize(
    "message",
    [
        "The provided model doesn't support counting tokens.",
        "This model does not support the CountTokens operation",
        "Operation not supported for this model",
        "UNSUPPORTED model",
    ],
)
def test_validation_exception_unsupported_message_marks_model(message: str) -> None:
    client = ErrorClient(_client_error("ValidationException", message))
    counter = BedrockTokenCounter("vx-model", client)
    counter.count_tokens("alpha")
    counter.count_tokens("beta")
    assert client.calls == 1
    assert is_count_tokens_known_unsupported("vx-model")


def test_input_validation_exception_fails_only_that_call() -> None:
    class _RejectsOneInput:
        def __init__(self) -> None:
            self.calls = 0

        def count_tokens(self, **kwargs: object) -> dict:
            self.calls += 1
            text = kwargs["input"]["converse"]["messages"][0]["content"][0]["text"]  # type: ignore[index]
            if text == "bad input":
                raise _client_error(
                    "ValidationException", "Input is too long for model"
                )
            return {"inputTokens": 7}

    client = _RejectsOneInput()
    counter = BedrockTokenCounter("input-model", client)
    assert counter.count_tokens("bad input") == estimate_token_count("bad input")
    assert not is_count_tokens_known_unsupported("input-model")
    assert counter.count_tokens("good input") == 7
    assert client.calls == 2


@pytest.mark.parametrize("text", ["\n\n", "   ", "\t \r\n"])
def test_whitespace_only_text_skips_api_and_keeps_it_enabled(text: str) -> None:
    client = FakeBedrockClient()
    counter = BedrockTokenCounter("ws-model", client)
    assert counter.count_tokens(text) == estimate_token_count(text)
    assert client.calls == 0
    assert not is_count_tokens_known_unsupported("ws-model")
    counter.count_tokens("real text")
    assert client.calls == 1


def test_api_recovers_after_transient_error() -> None:
    class _FlakyOnce:
        def __init__(self) -> None:
            self.calls = 0

        def count_tokens(self, **kwargs: object) -> dict:
            self.calls += 1
            if self.calls == 1:
                raise _client_error("ThrottlingException")
            return {"inputTokens": 42}

    client = _FlakyOnce()
    counter = BedrockTokenCounter("model", client)
    assert counter.count_tokens("x y z") == estimate_token_count("x y z")
    assert counter.count_tokens("x y z") == 42
    assert counter.count_tokens("x y z") == 42
    assert client.calls == 2


def test_supported_model_still_caches_per_text() -> None:
    client = FakeBedrockClient()
    counter = BedrockTokenCounter("model", client)
    for _ in range(3):
        counter.count_tokens("alpha")
        counter.count_tokens("beta")
    assert client.calls == 2


def test_client_missing_operation_is_treated_as_unsupported() -> None:
    # An outdated botocore client has no count_tokens attribute.
    counter = BedrockTokenCounter("old-sdk-model", object())
    counter.count_tokens("alpha")
    assert is_count_tokens_known_unsupported("old-sdk-model")


def test_api_supported_false_never_calls_client() -> None:
    client = FakeBedrockClient()
    counter = BedrockTokenCounter("embed-model", client, api_supported=False)
    text = "one two three"
    assert counter.count_tokens(text) == estimate_token_count(text)
    counter.truncate_to_token_limit("word " * 200, max_tokens=10)
    assert client.calls == 0


def test_none_client_falls_back_to_estimate() -> None:
    counter = BedrockTokenCounter("rerank-model", None)
    assert counter.count_tokens("one two") == estimate_token_count("one two")


def test_downgrade_logged_once_at_info(caplog: pytest.LogCaptureFixture) -> None:
    client = ErrorClient(_client_error("ValidationException"))
    counter = BedrockTokenCounter("log-model", client)
    with caplog.at_level(logging.INFO):
        for i in range(5):
            counter.count_tokens(f"text {i}")
    records = [r for r in caplog.records if "unsupported for model" in r.getMessage()]
    assert len(records) == 1
    assert records[0].levelno == logging.INFO


def test_concurrent_callers_stop_calling_once_marked() -> None:
    client = ErrorClient(_client_error("ValidationException"))
    counter = BedrockTokenCounter("race-model", client)
    threads = [
        threading.Thread(target=counter.count_tokens, args=(f"t{i}",))
        for i in range(16)
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert is_count_tokens_known_unsupported("race-model")
    # Racing threads may each issue a first call, but never more than one each.
    assert 1 <= client.calls <= 16
    before = client.calls
    counter.count_tokens("after")
    assert client.calls == before


def test_estimate_multiplier_scales_only_the_local_estimate() -> None:
    text = "a" * 400  # 100 tokens by the ~4 chars/token estimate
    plain = BedrockTokenCounter("model", None, api_supported=False)
    scaled = BedrockTokenCounter(
        "model", None, api_supported=False, estimate_multiplier=1.3
    )
    assert plain.count_tokens(text) == 100
    assert scaled.count_tokens(text) == 130
    # An exact API count is never scaled.
    api = BedrockTokenCounter(
        "model", FakeBedrockClient(chars_per_token=4), estimate_multiplier=1.3
    )
    assert api.count_tokens(text) == 100


def test_scaled_estimate_rounds_up() -> None:
    counter = BedrockTokenCounter(
        "model", None, api_supported=False, estimate_multiplier=1.3
    )
    assert counter.count_tokens("abcd") == 2  # ceil(1 x 1.3)


def test_new_tokenizer_claude_models_scale_the_token_estimate() -> None:
    from unified_kg_rag.adapters.aws.bedrock_models import get_language_model_info
    from unified_kg_rag.domain.models import LanguageModelId

    scaled = {
        LanguageModelId.CLAUDE_V5_6_SONNET,
        LanguageModelId.CLAUDE_V5_6_OPUS,
        LanguageModelId.CLAUDE_V5_5_SONNET,
        LanguageModelId.CLAUDE_V5_5_OPUS,
        LanguageModelId.CLAUDE_V5_5_HAIKU,
        LanguageModelId.CLAUDE_V5_SONNET,
        LanguageModelId.CLAUDE_V5_OPUS,
        LanguageModelId.CLAUDE_V4_8_OPUS,
        LanguageModelId.CLAUDE_V4_7_OPUS,
    }
    for model_id in scaled:
        assert get_language_model_info(model_id).token_estimate_multiplier == 1.3
    for model_id in (
        LanguageModelId.CLAUDE_V4_6_SONNET,
        LanguageModelId.CLAUDE_V4_5_HAIKU,
        LanguageModelId.GPT_V5_5,
    ):
        assert get_language_model_info(model_id).token_estimate_multiplier == 1.0
    # An uncurated Claude 4.7+ id inherits the family default.
    assert (
        get_language_model_info("anthropic.claude-sonnet-5-7").token_estimate_multiplier
        == 1.3
    )


# The v23 calibration (Bedrock, 2026-11-08): the input tokens Claude Sonnet
# and Haiku 5.5 (alike) counted for each text repeated 12 times, a one-token
# baseline taken off. English and Spanish are these sentences, the others the
# language matrix's.
_CLAUDE_5_5_TOKENS = {
    "en": 480,
    "es": 528,
    "ar": 660,
    "he": 624,
    "th": 1092,
    "hi": 948,
    "vi": 828,
    "de": 768,
    "ru": 480,
    "ko": 599,
    "ja": 503,
    "zh": 431,
}
_CALIBRATION_TEXTS = {
    "en": "The vendor delivered the lidar units to the warehouse on the second of "
    "June. The buyer approved the invoice after the inspection. ",
    "es": "El proveedor entregó las unidades lidar al almacén el dos de junio. "
    "El comprador aprobó la factura después de la inspección. ",
    **{
        sample.code.value: (
            sample.text if sample.text.endswith(" ") else sample.text + " "
        )
        for sample in MATRIX
    },
}


@pytest.mark.parametrize("language", sorted(_CLAUDE_5_5_TOKENS))
def test_a_claude_budget_never_undercounts_a_measured_language(language: str) -> None:
    # Regression (v23 B9): the script estimate times 1.3 counted German and
    # Vietnamese text at 0.67 and 0.57 of Claude 5.5's tokens (Spanish 0.92),
    # so a budget sized by it overfilled the window.
    from unified_kg_rag.adapters.llm.token_estimate import budget_token_count
    from unified_kg_rag.domain.languages import CLAUDE_TOKENIZER

    text = _CALIBRATION_TEXTS[language] * 12
    actual = _CLAUDE_5_5_TOKENS[language]
    budget = budget_token_count(text, CLAUDE_TOKENIZER, 1.3)
    assert actual <= budget <= 1.3 * actual, (language, budget, actual)
    # The counter of a Claude 4.7+ model counts so; no tokenizer, as before.
    counter = BedrockTokenCounter(
        "m",
        None,
        api_supported=False,
        estimate_multiplier=1.3,
        tokenizer=CLAUDE_TOKENIZER,
    )
    assert counter.count_tokens(text) == budget
    assert budget_token_count(text) == estimate_token_count(text)


@pytest.mark.parametrize("language", ["ko", "ja", "zh", "ru"])
def test_a_claude_budget_counts_each_script_at_its_own_rate(language: str) -> None:
    # Regression (rv10 query M3): every character of a Korean text counted
    # at Korean's rate, so its Latin names, ids and digits cost a token
    # each and a mixed text was budgeted at about 2.5 times its tokens.
    # Its parts now count at their own languages' rates.
    from unified_kg_rag.adapters.llm.token_estimate import budget_token_count
    from unified_kg_rag.domain.languages import CLAUDE_TOKENIZER

    own, english = _CALIBRATION_TEXTS[language] * 4, _CALIBRATION_TEXTS["en"] * 3
    mixed = own + english
    parts = budget_token_count(own, CLAUDE_TOKENIZER) + budget_token_count(
        english, CLAUDE_TOKENIZER
    )
    # (Spaces and punctuation are shared by the letters' counts, not
    # told apart: a few percent either way.)
    budget = budget_token_count(mixed, CLAUDE_TOKENIZER)
    assert 0.95 * parts <= budget <= 1.1 * parts, (budget, parts)
    # A Latin name inside the text costs its English tokens, not a token a
    # letter.
    name = " Acme Robotics International Holdings ACME-2024-00421 "
    added = budget_token_count(own + name, CLAUDE_TOKENIZER) - budget_token_count(
        own, CLAUDE_TOKENIZER
    )
    assert added <= len(name) / 2


def test_the_claude_4_7_family_names_its_tokenizer() -> None:
    from unified_kg_rag.adapters.aws.bedrock_models import get_language_model_info
    from unified_kg_rag.domain.languages import CLAUDE_TOKENIZER
    from unified_kg_rag.domain.models import LanguageModelId

    for model_id in (
        LanguageModelId.CLAUDE_V5_6_SONNET,
        LanguageModelId.CLAUDE_V5_6_OPUS,
        LanguageModelId.CLAUDE_V5_5_HAIKU,
        LanguageModelId.CLAUDE_V4_7_OPUS,
    ):
        assert get_language_model_info(model_id).tokenizer == CLAUDE_TOKENIZER
    assert get_language_model_info("anthropic.claude-sonnet-5-7").tokenizer == (
        CLAUDE_TOKENIZER
    )
    for model_id in (LanguageModelId.CLAUDE_V4_6_SONNET, LanguageModelId.GPT_V5_5):
        assert get_language_model_info(model_id).tokenizer is None
