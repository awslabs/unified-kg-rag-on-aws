# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""One owner of model prices (``domain.pricing``, ``models.prices``).

The prices lived under ``evaluation``, so the console, the dashboard and
anything outside run-eval reached into the evaluation section for them; an
ingestion budget or estimate had no place to read them from. They are one
``models.prices`` section now.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from unified_kg_rag.application.config import get_config
from unified_kg_rag.domain.models import Config, LLMUsage
from unified_kg_rag.domain.pricing import (
    ModelPrice,
    price_of,
    tokens_cost_usd,
    unpriced_embedding_models,
    unpriced_models,
    usage_cost_usd,
)

pytestmark = pytest.mark.unit


SONNET = ModelPrice(input_per_million_tokens=2.0, output_per_million_tokens=10.0)
HAIKU = ModelPrice(input_per_million_tokens=0.1, output_per_million_tokens=0.5)


def test_a_price_is_found_by_its_own_id_first() -> None:
    prices = {"global.m": SONNET, "m": HAIKU}
    assert price_of(prices, "global.m") is SONNET
    assert price_of(prices, "m") is HAIKU


def test_a_bare_id_and_a_profile_id_find_each_other_when_unambiguous() -> None:
    # An estimate reads the configured (bare) ids; a run records the
    # resolved inference profile.
    assert price_of({"global.m": SONNET}, "m") is SONNET
    assert price_of({"m": SONNET}, "us.m") is SONNET
    assert price_of({"m": SONNET}, "in.m") is SONNET
    assert price_of({"global.m": SONNET, "us.m": SONNET}, "eu.m") == SONNET


def test_profiles_priced_apart_price_no_other_profile() -> None:
    # An in-Region profile can list another price: guessing one is wrong.
    prices = {"global.m": SONNET, "us.m": HAIKU}
    assert price_of(prices, "m") is None
    assert price_of(prices, "eu.m") is None
    assert price_of(prices, "other") is None


def test_usage_cost_names_the_unpriced_models() -> None:
    usage = LLMUsage.model_validate(
        {
            "by_model": {
                "global.m": {
                    "llm_calls": 1,
                    "input_tokens": 1000,
                    "output_tokens": 100,
                },
                "reranker": {"rerank_calls": 1, "rerank_search_units": 2},
            }
        }
    )
    assert usage_cost_usd(usage, {"m": SONNET}) == (None, {"reranker"})
    assert unpriced_models(usage, {}) == {"global.m", "reranker"}
    rerank = ModelPrice(per_thousand_rerank_search_units=2.0)
    usd, unpriced = usage_cost_usd(usage, {"m": SONNET, "reranker": rerank})
    assert unpriced == set()
    assert usd == pytest.approx((1000 * 2.0 + 100 * 10.0) / 1e6 + 2 * 2.0 / 1e3)


def test_tokens_cost_prices_input_and_output() -> None:
    assert tokens_cost_usd(SONNET, 1_000_000, 100_000) == pytest.approx(3.0)
    rerank = ModelPrice(per_thousand_rerank_search_units=2.0)
    assert tokens_cost_usd(rerank, 1000, 1000) == 0.0


def test_models_prices_is_the_section_every_figure_reads() -> None:
    config = Config(models={"prices": {"m": SONNET.model_dump()}})
    assert config.models.prices == {"m": SONNET}
    assert not hasattr(config.evaluation, "prices")


def test_an_embedding_price_adds_the_embedding_tokens() -> None:
    usage = LLMUsage.model_validate(
        {
            "by_model": {
                "m": {"llm_calls": 1, "input_tokens": 1000, "output_tokens": 100},
                "embedder": {"embedding_calls": 3, "embedding_input_tokens": 5000},
            }
        }
    )
    llm = (1000 * 2.0 + 100 * 10.0) / 1e6
    # No embedding price: the rest is still priced, the embedder named.
    assert usage_cost_usd(usage, {"m": SONNET}) == (pytest.approx(llm), set())
    assert unpriced_embedding_models(usage, {"m": SONNET}) == {"embedder"}
    embedding = ModelPrice(embedding_per_million_tokens=0.02)
    usd, unpriced = usage_cost_usd(usage, {"m": SONNET, "embedder": embedding})
    assert unpriced == set()
    assert usd == pytest.approx(llm + 5000 * 0.02 / 1e6)
    assert (
        unpriced_embedding_models(usage, {"m": SONNET, "embedder": embedding}) == set()
    )


def test_a_query_s_cost_names_the_embedding_model_it_leaves_out() -> None:
    # A query's metadata and audit record (snapshot_cost_usd) priced
    # the rest and named no embedding model left out, as the dashboard does.
    from unified_kg_rag.domain.pricing import snapshot_cost_usd

    snapshot = {
        "by_model": {
            "m": {"llm_calls": 1, "input_tokens": 1000, "output_tokens": 100},
            "embedder": {"embedding_calls": 3, "embedding_input_tokens": 5000},
        }
    }
    usd, unpriced = snapshot_cost_usd(snapshot, {"m": SONNET})
    assert usd == pytest.approx((1000 * 2.0 + 100 * 10.0) / 1e6)
    assert unpriced == ["embedder"]
    embedding = ModelPrice(embedding_per_million_tokens=0.02)
    assert snapshot_cost_usd(snapshot, {"m": SONNET, "embedder": embedding})[1] == []
    # A language model without a price: no USD, both named.
    assert snapshot_cost_usd(snapshot, {}) == (None, ["embedder", "m"])


def test_a_price_names_at_least_one_rate() -> None:
    assert (
        ModelPrice(embedding_per_million_tokens=0.02).input_per_million_tokens is None
    )
    with pytest.raises(ValueError, match="embedding_per_million_tokens"):
        ModelPrice()


def test_a_variable_changes_one_price_of_the_section(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The variable's mapping is written whole, so it starts from the file's.
    path = tmp_path / "config.yaml"
    price = "{input_per_million_tokens: 1.0, output_per_million_tokens: 2.0}"
    path.write_text(
        f"models:\n  prices:\n    served: {price}\n    judge: {price}\n", "utf-8"
    )
    monkeypatch.setenv(
        "UKR__MODELS__PRICES__SERVED",
        '{"input_per_million_tokens": 3.0, "output_per_million_tokens": 4.0}',
    )
    prices = get_config(path).models.prices
    assert prices["served"].input_per_million_tokens == 3.0
    assert prices["judge"].input_per_million_tokens == 1.0
