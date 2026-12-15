# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""The ``quarantine`` marker: a known flaky test, set aside for a bounded time.

``@pytest.mark.quarantine(issue=N, expires="YYYY-MM-DD", reason="...")``
deselects a test from every job but the non-required ``quarantine`` CI job
(pyproject addopts, ``-m "... and not quarantine"``). The marker must name
the GitHub issue that tracks the flake and an expiry at most
:data:`MAX_DAYS` days ahead; past the expiry, or without them, collection
fails in every job, so a quarantine cannot outlive its fix
(CONTRIBUTING.md, "Flaky tests"). ``tests/conftest.py`` runs
:func:`fail_collection` on every module's and class's collection report: a
collection error stops a session before any test runs, whatever ``-m``
selects, and reads the same with and without pytest-xdist.
"""

from __future__ import annotations

import datetime
from collections.abc import Iterable

import pytest

MARKER = "quarantine"
# Days a quarantine may run from today: a flake is fixed, or its marker is
# renewed in a reviewed change, within two weeks.
MAX_DAYS = 14
_FIELDS = ("issue", "expires", "reason")


def problems(marker: pytest.Mark, today: datetime.date) -> list[str]:
    """What is wrong with one ``quarantine`` marker (none when it is valid)."""
    found = []
    if marker.args:
        found.append("takes keyword arguments only (issue=, expires=, reason=)")
    unknown = sorted(set(marker.kwargs) - set(_FIELDS))
    if unknown:
        found.append(f"unknown arguments {unknown}")
    issue = marker.kwargs.get("issue")
    if not isinstance(issue, int) or isinstance(issue, bool) or issue <= 0:
        found.append("issue= must be the number of the GitHub issue tracking it")
    reason = marker.kwargs.get("reason")
    if not isinstance(reason, str) or not reason.strip():
        found.append("reason= must say how it fails")
    expires = marker.kwargs.get("expires")
    try:
        until = (
            datetime.date.fromisoformat(expires) if isinstance(expires, str) else None
        )
    except ValueError:
        until = None
    if until is None:
        found.append("expires= must be a YYYY-MM-DD date")
    elif until < today:
        found.append(f"expired on {until}: fix the test, or renew the quarantine")
    elif until > today + datetime.timedelta(days=MAX_DAYS):
        found.append(f"expires {until}, more than {MAX_DAYS} days after {today}")
    return found


def report_problems(
    items: Iterable[object], today: datetime.date | None = None
) -> list[str]:
    """One line per invalid ``quarantine`` marker among the tests in
    ``items`` (a collector's direct results; other collectors are skipped)."""
    today = today or datetime.date.today()
    report = []
    for item in items:
        if not isinstance(item, pytest.Item):
            continue
        for marker in item.iter_markers(MARKER):
            report += [
                f"{item.nodeid}: quarantine {p}" for p in problems(marker, today)
            ]
    return report


def fail_collection(report: pytest.CollectReport) -> None:
    """Turn a passed collection report whose tests carry an invalid
    ``quarantine`` marker into a collection error naming each one."""
    if report.outcome != "passed":
        return
    if found := report_problems(report.result):
        report.outcome = "failed"
        report.longrepr = "\n".join(found)
        report.result = []
