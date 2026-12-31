# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""``run-eval --arm NAME=overlay.yaml``: parsing, the arm's configuration
and how the comparison pairs arm runs (the end-to-end run is in
tests/integration/test_eval_arms_e2e.py)."""

from __future__ import annotations

import argparse
from pathlib import Path

import pytest
import yaml

from unified_kg_rag.application.cli import run_evaluation
from unified_kg_rag.application.cli.arm_args import (
    arm_config,
    arm_spec,
    is_aa_arm,
)
from unified_kg_rag.domain.models import Config, ModelRole
from unified_kg_rag.evaluation.arms import (
    aa_arms,
    arm_label,
    arm_pairs,
    label_strategy,
)
from unified_kg_rag.shared import ConfigurationError

pytestmark = pytest.mark.unit


def test_an_arm_is_name_overlay_and_an_optional_namespace(
    tmp_path: Path,
) -> None:
    overlay = tmp_path / "o.yaml"
    overlay.write_text("{}")
    assert arm_spec(f"aa={overlay}") == {
        "name": "aa",
        "overlay": str(overlay),
        "namespace": None,
    }
    assert arm_spec(f"b={overlay},namespace=v2")["namespace"] == "v2"
    with pytest.raises(argparse.ArgumentTypeError, match="only namespace=NAME"):
        arm_spec(f"b={overlay},suffix=v2")  # the namespace's old name
    assert arm_spec(f"b={overlay},aa=true")["aa"] is True
    assert arm_spec(f"b={overlay},namespace=v2,aa=False")["aa"] is False
    for bad in (
        "aa",
        f"a b={overlay}",
        f"closed_book={overlay}",
        f"x@y={overlay}",
        f"aa={overlay},top_k=3",
        f"aa={overlay},aa=maybe",
        # Two names of the namespace that disagree.
        f"aa={overlay},namespace=v2,namespace=v3",
        f"aa={tmp_path / 'missing.yaml'}",
    ):
        with pytest.raises(argparse.ArgumentTypeError):
            arm_spec(bad)


def test_the_overlay_merges_over_the_run_config_but_not_its_scoring(
    tmp_path: Path,
) -> None:
    overlay = tmp_path / "o.yaml"
    overlay.write_text(
        yaml.safe_dump(
            {
                "search": {"citations": {"enabled": False}},
                "evaluation": {"answer_span": "full"},
            }
        )
    )
    base = Config()
    base.search.query_extraction_cache_size = 7
    config, warnings = arm_config(base, arm_spec(f"a={overlay}"))
    assert config.search.citations.enabled is False
    assert config.search.query_extraction_cache_size == 7  # the run's own setting
    # Every arm is scored as the base runs are.
    assert config.evaluation.answer_span == base.evaluation.answer_span
    assert any("'evaluation' section is ignored" in w for w in warnings)
    overlay.write_text(yaml.safe_dump({"search": {"no_such_key": 1}}))
    with pytest.raises(ConfigurationError, match="no_such_key"):
        arm_config(base, arm_spec(f"a={overlay}"))
    # Dropped on request, and said: the arm is then the run's configuration.
    _, warnings = arm_config(base, arm_spec(f"a={overlay}"), allow_unknown_keys=True)
    assert any("'search.no_such_key' is ignored" in w for w in warnings)


@pytest.mark.parametrize(
    ("content", "options", "aa"),
    [
        ("", "", True),
        ("{}", "", True),
        # The evaluation section is ignored (every arm is scored alike).
        (yaml.safe_dump({"evaluation": {"answer_span": "full"}}), "", True),
        # A cache size changes no answer: an A/A arm that extracts on its
        # own (docs/guides/evaluate.md), so its floor includes extraction.
        (yaml.safe_dump({"search": {"query_extraction_cache_size": 0}}), "", True),
        (
            yaml.safe_dump(
                {"search": {"token_manager": {"token_count_cache_size": 8}}}
            ),
            "",
            True,
        ),
        # A value equal to the run's own changes nothing either.
        (
            yaml.safe_dump(
                {"search": {"max_concurrency": Config().search.max_concurrency}}
            ),
            "",
            True,
        ),
        # Another index namespace is another index, not an A/A copy.
        ("", ",namespace=v2", False),
        (yaml.safe_dump({"search": {"max_concurrency": 3}}), "", False),
        # Declared: the option decides, whatever the overlay sets.
        (yaml.safe_dump({"search": {"max_concurrency": 3}}), ",aa=true", True),
        ("", ",aa=false", False),
    ],
    ids=[
        "empty",
        "empty-mapping",
        "evaluation-only",
        "extraction-cache-off",
        "token-count-cache",
        "same-value",
        "namespace",
        "overlay",
        "declared",
        "declared-not",
    ],
)
def test_an_arm_without_a_change_is_an_aa_arm(
    tmp_path: Path, content: str, options: str, aa: bool
) -> None:
    overlay = tmp_path / "o.yaml"
    overlay.write_text(content)
    base = Config()
    spec = arm_spec(f"a={overlay}{options}")
    config, _ = arm_config(base, spec)
    assert is_aa_arm(base, config, spec) is aa


def test_an_arm_resolves_only_the_paths_its_overlay_sets(tmp_path: Path) -> None:
    # A run configured without a file (defaults, environment) keeps its
    # relative store paths; the arm must read the same stores, so only the
    # paths the overlay itself writes resolve against its directory.
    sub = tmp_path / "arms"
    sub.mkdir()
    overlay = sub / "o.yaml"
    overlay.write_text("{}")
    base = Config.model_validate({"backend": "local"})
    spec = arm_spec(f"a={overlay}")
    config, _ = arm_config(base, spec)
    for section in ("doc_status", "graph", "vector"):
        assert (
            getattr(config.providers, section).sqlite_path
            == getattr(base.providers, section).sqlite_path
        )
    assert is_aa_arm(base, config, spec)
    overlay.write_text(
        yaml.safe_dump(
            {
                "providers": {"graph": {"sqlite_path": "other.sqlite3"}},
                "processing": {
                    "seed_graphs": [{"name": "s", "kind": "rdf", "path": "seed.ttl"}]
                },
            }
        )
    )
    config, _ = arm_config(base, spec)
    assert config.providers.graph.sqlite_path == str(sub / "other.sqlite3")
    assert config.providers.vector.sqlite_path == base.providers.vector.sqlite_path
    assert config.processing.seed_graphs[0].path == str(sub / "seed.ttl")


def test_aa_arms_are_read_from_the_run_manifests() -> None:
    manifests = [
        ("local", {"repeat": 1}),
        ("local@aa", {"arm": {"name": "aa", "aa": True}}),
        ("local@aa", {"arm": {"name": "aa", "aa": True}}),  # a second repeat
        ("local@rerank_off", {"arm": {"name": "rerank_off", "aa": False}}),
        # Saved before the flag: not known to be one.
        ("mix@aa", {"arm": {"name": "aa"}}),
        ("mix", None),
    ]
    assert aa_arms(manifests) == ["local@aa"]


def test_arm_runs_pair_with_their_strategy_base_run() -> None:
    assert arm_label("local", "aa") == "local@aa" and arm_label("mix", None) == "mix"
    assert label_strategy("local@aa") == "local"
    assert arm_pairs(["local", "mix", "closed_book"]) == {}
    assert arm_pairs(["local", "mix", "local@aa", "mix@aa", "closed_book"]) == {
        "mix": "local",
        "local@aa": "local",
        "mix@aa": "mix",
        "closed_book": "local",
    }


@pytest.mark.parametrize(
    ("argv", "message"),
    [
        (["--from-results", "d", "--arm", "a={o}"], "--arm answers the questions"),
        (["--data-path", "x.json", "--arm", "a={o}", "--arm", "a={o}"], "must differ"),
    ],
)
def test_arm_usage_errors(argv: list[str], message: str, tmp_path, capsys) -> None:
    overlay = tmp_path / "o.yaml"
    overlay.write_text("{}")
    args = run_evaluation.CommandLineInterface().parser.parse_args(
        [a.format(o=overlay) for a in argv]
    )
    with pytest.raises(SystemExit) as exc:
        run_evaluation.EvaluationRunner(args, None, Config())
    assert exc.value.code == 2
    assert message in capsys.readouterr().err


class _Chain:
    """A chain with an extraction cache of its own."""

    def __init__(self, config: Config) -> None:
        self.config = config
        self._extractions = object()


@pytest.mark.parametrize(
    ("overlay", "shared"),
    [
        ({}, True),  # A/A: the same extraction
        ({"search": {"citations": {"enabled": False}}}, True),
        # The extraction runs on the default tier: the fast one is not its.
        ({"aws": {"bedrock": {"fast_effort": "high"}}}, True),
        ({"aws": {"bedrock": {"default_effort": "low"}}}, False),
        ({"search": {"output_ceilings": {"query_extraction": 64}}}, False),
        ({"aws": {"bedrock": {"region_name": "eu-west-1"}}}, False),
        ({"models": {"roles": {"entity_extraction": "fast"}}}, False),
        ({"providers": {"llm": {"temperature": 0.7}}}, False),
        # The default output cap and a local server's context window shape
        # the extraction call too.
        ({"models": {"default_max_output_tokens": 512}}, False),
        ({"providers": {"llm": {"context_window_size": 4096}}}, False),
        # A cache of 0 in the overlay is the arm's: nothing kept or shared.
        ({"search": {"query_extraction_cache_size": 0}}, False),
    ],
)
async def test_an_arm_shares_extractions_only_when_they_would_be_the_same(
    overlay: dict, shared: bool, tmp_path: Path, monkeypatch
) -> None:
    path = tmp_path / "o.yaml"
    path.write_text(yaml.safe_dump(overlay))
    data = tmp_path / "x.json"
    data.write_text("[]")
    monkeypatch.setattr(
        run_evaluation, "EvaluationManager", lambda **kw: kw, raising=False
    )
    args = run_evaluation.CommandLineInterface().parser.parse_args(
        ["--data-path", str(data), "--arm", f"a={path}"]
    )
    base = _Chain(Config())
    runner = run_evaluation.EvaluationRunner(args, base, Config(), chain_factory=_Chain)
    manager = await runner._arm_manager(args.arm[0], [], [])
    chain = manager["rag_chain"]
    assert (chain._extractions is base._extractions) is shared


def test_every_arm_is_judged_by_the_judge_chosen_over_all_answer_models(
    tmp_path: Path,
) -> None:
    # The base answers with the fast model, the arm with the default judge:
    # each picked its own judge (the default judge for the base, another
    # for the arm), so the arm's judged deltas measured the judge too.
    overlay = tmp_path / "opus.yaml"
    overlay.write_text(
        yaml.safe_dump(
            {
                "models": {
                    "roles": {
                        "answer_generation": "anthropic.claude-opus-5-5",
                        "evaluation": "anthropic.claude-haiku-5-5",
                        "answer_span": "default",
                    }
                }
            }
        )
    )
    data = tmp_path / "x.json"
    data.write_text("[]")
    args = run_evaluation.CommandLineInterface().parser.parse_args(
        ["--data-path", str(data), "--arm", f"opus={overlay}", "--evaluators", "ragas"]
    )
    base = Config()
    base.models.roles.answer_generation = "fast"
    runner = run_evaluation.EvaluationRunner(args, None, base)
    judge = runner.config.model_id(ModelRole.EVALUATION)
    # Neither answer model: Sonnet 5.5, the default tier's.
    assert judge == "anthropic.claude-sonnet-5-5"
    assert runner.config.models.roles.evaluation == judge  # pinned
    arm, warnings = arm_config(runner.config, args.arm[0])
    assert arm.model_id(ModelRole.ANSWER_GENERATION) == "anthropic.claude-opus-5-5"
    assert arm.model_id(ModelRole.EVALUATION) == judge
    assert arm.model_id(ModelRole.ANSWER_SPAN) == base.model_id(ModelRole.ANSWER_SPAN)
    assert sum("is ignored; every arm is scored" in w for w in warnings) == 2


def test_runs_judged_by_different_models_are_warned_about() -> None:
    from unified_kg_rag.evaluation.saved_results import judge_warnings

    def manifest(judge: str | None, embedding: str | None) -> dict:
        return {
            "models": {
                "evaluation_judge": judge,
                "judge_effort": "low" if judge else None,
                "evaluation_embedding": embedding,
            }
        }

    same = [("local", manifest("j1", "e1")), ("mix", manifest("j1", "e1"))]
    assert judge_warnings(same) == []
    # A run that judged nothing records no judge: not compared.
    assert judge_warnings([*same, ("naive", manifest(None, None))]) == []
    warnings = judge_warnings([*same, ("local@b", manifest("j2", "e2"))])
    assert len(warnings) == 2
    assert "LLM judge" in warnings[0] and "local@b" in warnings[0]
    assert "embedding" in warnings[1]


def test_every_surface_marks_an_arm_by_the_comparison_s_one_role(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # One field names the runs that are no candidate; the report, the
    # terminal and the gates read it (the console too: EvaluatePage).
    import io

    from rich.console import Console

    from unified_kg_rag.evaluation.gates import gate_breaches, parse_gate
    from unified_kg_rag.evaluation.report import comparison_markdown

    name = "answer_match/answer_contains"
    delta = {"mean_delta": -0.5, "ci_low": -0.6, "ci_high": -0.4, "pairs": 9}
    labels = ("local", "local@aa", "closed_book", "mix")
    comparison = {
        "baseline": "local",
        "strategies": {
            s: {"metrics": {name: {"mean": 0.5}}, "routed_strategies": {}}
            for s in labels
        },
        "deltas_vs_baseline": {s: {name: delta} for s in labels[1:]},
        "arm_roles": {"local@aa": "aa", "closed_book": "closed_book"},
    }
    markdown = comparison_markdown(comparison)
    out = io.StringIO()
    monkeypatch.setattr(
        run_evaluation, "console", Console(file=out, width=400, color_system=None)
    )
    run_evaluation.EvaluationRunner._print_comparison(comparison, 1.0)
    for text in (markdown, out.getvalue()):
        assert "local@aa (noise floor)" in text
        assert "local@aa - local [" in text and "CI] (noise floor)" in text
        assert "closed_book (no retrieval)" in text
        assert "mix (" not in text
    gate = parse_gate(f"{name}:mean_delta<0")
    assert [b.split(":", 1)[0] for b in gate_breaches(comparison, [gate])] == ["mix"]
