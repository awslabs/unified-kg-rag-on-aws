# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""The AUTO router prompt describes exactly the routable strategies."""

import logging
from typing import get_args

import pytest
from pydantic import ValidationError

from unified_kg_rag.domain.models import SearchStrategy
from unified_kg_rag.domain.models.config import (
    IterativeSearchConfig,
    SearchConfig,
    _fusion,
)
from unified_kg_rag.domain.prompts import StrategySelectionPrompt
from unified_kg_rag.domain.prompts.retrieval import (
    STRATEGY_ROUTING_GUIDE,
    describe_routable_strategies,
    routing_guide,
)

pytestmark = pytest.mark.unit

CONFIG_LOGGER = "unified_kg_rag.domain.models.config"


def test_every_selectable_strategy_has_a_guide_entry() -> None:
    assert set(STRATEGY_ROUTING_GUIDE) == set(SearchStrategy) - {SearchStrategy.AUTO}


def test_guide_lists_only_the_given_strategies_in_order() -> None:
    guide = describe_routable_strategies(
        [SearchStrategy.MIX, SearchStrategy.SIMPLE],
        bases={SearchStrategy.ITERATIVE: SearchStrategy.PPR},
    )
    assert guide.startswith("1. MIX SEARCH")
    assert "\n\n2. SIMPLE SEARCH" in guide
    for absent in ("LOCAL", "GLOBAL", "DRIFT", "HYBRID", "NAIVE"):
        assert f"{absent} SEARCH" not in guide


@pytest.mark.parametrize(
    "base",
    [
        SearchStrategy(b)
        for b in get_args(IterativeSearchConfig.model_fields["base"].annotation)
    ],
)
def test_the_iterative_entry_names_the_configured_base(base: SearchStrategy) -> None:
    # iterative runs its configured base (search.iterative_search.base):
    # the router reads that base's name and its own entry's method, and no
    # other base.
    entry = routing_guide(
        SearchStrategy.ITERATIVE, bases={SearchStrategy.ITERATIVE: base}
    )
    method = STRATEGY_ROUTING_GUIDE[base].split("- Method: ", 1)[1].split("\n   - ")[0]
    assert f"Method: A {base.value} search (" in entry
    assert " ".join(method.split())[1:] in " ".join(entry.split())
    others = {"local", "mix", "ppr"} - {base.value}
    assert not any(f"{other} search" in entry.casefold() for other in others)
    assert "{" not in entry
    guide = describe_routable_strategies(
        [SearchStrategy.ITERATIVE], bases={SearchStrategy.ITERATIVE: base}
    )
    assert guide == f"1. {entry}"


def test_the_global_entry_claims_overviews_alone() -> None:
    # A wider entry that also claimed thematic questions listing examples of
    # what they survey moved them from mix to global, whose answers lose to
    # mix's in the same style and cite no document
    # (docs/concepts/defaults-and-evidence.md, "A wider global entry, tried and
    # taken back"). The whole text is pinned because each word of it moves the
    # default route: compare the answers of the questions a new text moves
    # before you change it here.
    assert STRATEGY_ROUTING_GUIDE[SearchStrategy.GLOBAL].splitlines() == [
        "GLOBAL SEARCH",
        "   - Method: Community detection and high-level pattern analysis across "
        "knowledge graph",
        "   - Purpose: Broad thematic exploration and domain-wide pattern "
        "identification",
        "   - Optimal for: Trend analysis, domain overviews, comprehensive theme "
        "exploration",
        '   - Examples: "AI research trends", "Cloud computing evolution", '
        '"Sustainability practices across industries"',
    ]


def test_only_the_iterative_entry_depends_on_the_base() -> None:
    bases = {SearchStrategy.ITERATIVE: SearchStrategy.MIX}
    for strategy in set(STRATEGY_ROUTING_GUIDE) - {SearchStrategy.ITERATIVE}:
        assert routing_guide(strategy, bases=bases) == (
            STRATEGY_ROUTING_GUIDE[strategy]
        )


def test_a_wrapper_entry_without_its_base_is_refused() -> None:
    # Given no base, the entry would reach the router with "{base}" in it.
    with pytest.raises(ValueError, match="'iterative' names the base it runs"):
        routing_guide(SearchStrategy.ITERATIVE, bases={})


def test_prompt_names_no_strategy_of_its_own() -> None:
    # The strategy list and the decision guidance come only from the config, so
    # the router is never steered toward a strategy it cannot pick.
    template = StrategySelectionPrompt.resolve().system_prompt_template
    assert "{strategy_descriptions}" in template
    for strategy in STRATEGY_ROUTING_GUIDE:
        assert f"{strategy.value.upper()} SEARCH" not in template
        assert f"→ {strategy.value.upper()}" not in template


def test_auto_is_not_routable() -> None:
    with pytest.raises(ValidationError, match="cannot include 'auto'"):
        SearchConfig(auto_routable_strategies=[SearchStrategy.AUTO])


@pytest.mark.parametrize(
    ("strategy", "evidence"),
    [
        (SearchStrategy.PPR, "#the-ppr-strategy"),
        (SearchStrategy.TREE, "#raptor-summary-tree"),
    ],
)
def test_unmeasured_routes_load_with_a_warning_citing_the_evidence(
    strategy: SearchStrategy, evidence: str, caplog: pytest.LogCaptureFixture
) -> None:
    # The operator's call: the config loads and auto may pick it, with a
    # WARNING naming the measurement it was left out on.
    _fusion._warn_unmeasured_route.cache_clear()
    with caplog.at_level(logging.WARNING, logger=CONFIG_LOGGER):
        config = SearchConfig(auto_routable_strategies=[SearchStrategy.LOCAL, strategy])
    assert config.auto_routable_strategies == [SearchStrategy.LOCAL, strategy]
    warned = [r.getMessage() for r in caplog.records]
    assert len(warned) == 1
    assert f"includes '{strategy.value}'" in warned[0]
    assert evidence in warned[0]


def test_default_routes_load_without_a_warning(
    caplog: pytest.LogCaptureFixture,
) -> None:
    _fusion._warn_unmeasured_route.cache_clear()
    with caplog.at_level(logging.WARNING, logger=CONFIG_LOGGER):
        SearchConfig()
    assert not caplog.records
