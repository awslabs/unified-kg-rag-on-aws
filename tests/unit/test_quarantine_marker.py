# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""The ``quarantine`` marker sets a known flaky test aside for 14 days at most.

A quarantined test is deselected by default and run only by the
non-required ``quarantine`` CI job; its marker names the issue that tracks
it and an expiry at most 14 days ahead, and past the expiry (or without
them) collection fails in every job (tests/fixtures/quarantine.py).
"""

from __future__ import annotations

import datetime

import pytest
import yaml

from tests.fixtures import quarantine
from tests.fixtures.quarantine import MAX_DAYS, problems

pytest_plugins = ("pytester",)

pytestmark = pytest.mark.unit

TODAY = datetime.date(2026, 12, 14)


def _mark(*args: object, **kwargs: object) -> pytest.Mark:
    return pytest.mark.quarantine(*args, **kwargs).mark


def _valid(**changes: object) -> dict[str, object]:
    fields: dict[str, object] = {
        "issue": 1234,
        "expires": "2026-12-20",
        "reason": "the batch order differs under load",
    }
    fields.update(changes)
    return fields


def test_a_marker_with_issue_reason_and_a_near_expiry_is_valid() -> None:
    assert problems(_mark(**_valid()), TODAY) == []
    # The bounds: today, and MAX_DAYS days ahead.
    assert problems(_mark(**_valid(expires="2026-12-14")), TODAY) == []
    last = TODAY + datetime.timedelta(days=MAX_DAYS)
    assert problems(_mark(**_valid(expires=last.isoformat())), TODAY) == []


@pytest.mark.parametrize(
    ("changes", "expected"),
    [
        ({"issue": None}, "issue= must be the number"),
        ({"issue": "1234"}, "issue= must be the number"),
        ({"issue": True}, "issue= must be the number"),
        ({"issue": 0}, "issue= must be the number"),
        ({"reason": " "}, "reason= must say how it fails"),
        ({"expires": None}, "expires= must be a YYYY-MM-DD date"),
        ({"expires": "next week"}, "expires= must be a YYYY-MM-DD date"),
        ({"expires": "2026-12-13"}, "expired on 2026-12-13"),
        ({"expires": "2026-12-29"}, "expires 2026-12-29, more than 14 days after"),
        ({"owner": "someone"}, "unknown arguments ['owner']"),
    ],
)
def test_an_invalid_marker_is_named(changes: dict[str, object], expected: str) -> None:
    fields = {k: v for k, v in _valid(**changes).items() if v is not None}
    found = problems(_mark(**fields), TODAY)
    assert len(found) == 1 and found[0].startswith(expected), found


def test_positional_arguments_are_refused() -> None:
    found = problems(_mark("flaky", **_valid()), TODAY)
    assert found == ["takes keyword arguments only (issue=, expires=, reason=)"]


_INNER = """
import pytest


@pytest.mark.quarantine(issue=7, expires="{expires}", reason="flaky under load")
def test_quarantined():
    pass


def test_plain():
    pass
"""


def _session(pytester: pytest.Pytester, expires: datetime.date) -> None:
    pytester.makeini(
        "[pytest]\nasyncio_default_fixture_loop_scope = function\n"
        "markers =\n    quarantine: known flaky\n"
    )
    pytester.makeconftest(
        "from tests.conftest import pytest_make_collect_report  # noqa: F401\n"
    )
    pytester.makepyfile(_INNER.format(expires=expires.isoformat()))


def test_a_quarantined_test_runs_only_when_selected(pytester: pytest.Pytester) -> None:
    _session(pytester, datetime.date.today() + datetime.timedelta(days=3))
    default = pytester.runpytest("-p", "no:cacheprovider", "-m", "not quarantine")
    default.assert_outcomes(passed=1, deselected=1)
    selected = pytester.runpytest("-p", "no:cacheprovider", "-m", "quarantine")
    selected.assert_outcomes(passed=1, deselected=1)


def test_an_expired_quarantine_fails_every_session(pytester: pytest.Pytester) -> None:
    _session(pytester, datetime.date.today() - datetime.timedelta(days=1))
    # Deselected or not: the expiry is checked over every collected test.
    for selector in ("not quarantine", "quarantine"):
        result = pytester.runpytest("-p", "no:cacheprovider", "-m", selector)
        assert result.ret == pytest.ExitCode.INTERRUPTED
        result.stdout.fnmatch_lines(["*test_quarantined: quarantine expired on *"])
        result.assert_outcomes(errors=1)


def test_the_suite_deselects_quarantine_by_default(pytestconfig: pytest.Config) -> None:
    addopts = pytestconfig.getini("addopts")
    selector = addopts[addopts.index("-m") + 1]
    assert selector.endswith("and not quarantine")
    assert quarantine.MARKER in {
        line.split(":")[0].split("(")[0] for line in pytestconfig.getini("markers")
    }


def test_every_explicit_ci_selector_leaves_quarantine_out() -> None:
    """A job that passes its own ``-m`` replaces the addopts selector, so it
    must deselect the marker itself; only the quarantine job selects it."""
    from pathlib import Path

    root = Path(__file__).resolve().parents[2] / ".github" / "workflows"
    selecting = []
    for path in sorted(root.glob("*.yml")):
        workflow = yaml.safe_load(path.read_text(encoding="utf-8"))
        for name, job in workflow["jobs"].items():
            for step in job.get("steps", []):
                run = " ".join(step.get("run", "").split())
                for chunk in run.split("pytest ")[1:]:
                    if ' -m "' not in f" {chunk}":
                        continue
                    expr = f" {chunk}".split(' -m "', 1)[1].split('"', 1)[0]
                    if name == "quarantine":
                        selecting.append(expr)
                    else:
                        assert "not quarantine" in expr, (path.name, name, expr)
    assert selecting == ["quarantine and not aws and not perf and not weekly"]
