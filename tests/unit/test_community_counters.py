# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Community counters of the build record and the reset recommendation
(``IndexBuildRecord.over``, ``community_drift.reset_reasons``)."""

from __future__ import annotations

import logging
from datetime import UTC, datetime
from types import SimpleNamespace
from typing import Any

import pytest

from unified_kg_rag.domain.ingestion.community_drift import (
    CommunityDrift,
    delta_key,
    reset_reasons,
)
from unified_kg_rag.domain.models import (
    CommunityChange,
    CommunityCounters,
    Config,
    DocumentDelta,
    IndexBuildRecord,
)
from unified_kg_rag.domain.models.config import CommunityCompactionConfig
from unified_kg_rag.domain.models.pipeline import commit_of

pytestmark = pytest.mark.unit

_AT = datetime(2026, 1, 1, tzinfo=UTC)


def _full(communities: int = 10, commit: str | None = None) -> IndexBuildRecord:
    return IndexBuildRecord(
        pipeline_id="full",
        mode="full",
        built_at=_AT,
        documents=5,
        extraction_fingerprint="fp",
        communities=CommunityCounters(
            clustered_at=_AT,
            communities_at_clustering=communities,
            communities_now=communities,
            runs_since=0,
            last_commit=commit,
        ),
    )


def _delta(commit: str, added: int, deleted: int = 0) -> IndexBuildRecord:
    return IndexBuildRecord(
        pipeline_id=f"run-{commit}",
        mode="incremental",
        built_at=_AT,
        documents=1,
        extraction_fingerprint="fp",
        community_change=CommunityChange(commit=commit, added=added, deleted=deleted),
    )


def _stored(record: IndexBuildRecord) -> dict[str, Any]:
    return record.model_dump(mode="json")


def test_incremental_commits_add_to_the_full_builds_counters() -> None:
    stored = _full(10)
    for commit, added, deleted in (("a", 4, 0), ("b", 3, 2), ("c", 0, 1)):
        stored = _delta(commit, added, deleted).over(_stored(stored))
    counters = stored.communities
    assert counters is not None
    assert counters.communities_at_clustering == 10
    assert counters.communities_now == 14
    assert counters.runs_since == 3
    assert counters.clustered_at == _AT
    assert counters.growth_ratio == 1.4
    # The kept full build is not stored with counters of its own.
    assert stored.full_build is not None and stored.full_build.communities is None


def test_the_same_commit_is_counted_once() -> None:
    once = _delta("a", 4).over(_stored(_full(10)))
    again = _delta("a", 4).over(_stored(once))
    assert again.communities == once.communities
    # Another commit after it is counted.
    later = _delta("b", 2).over(_stored(again))
    assert later.communities is not None
    assert (later.communities.communities_now, later.communities.runs_since) == (16, 2)


def test_a_full_build_starts_the_counters_again() -> None:
    drifted = _delta("a", 30).over(_stored(_full(10)))
    rebuilt = _full(12).over(_stored(drifted))
    assert rebuilt.communities is not None
    assert rebuilt.communities.runs_since == 0
    assert rebuilt.communities.communities_now == 12


def test_a_record_without_counters_starts_none() -> None:
    # Written before the counters existed: they start at the next full build.
    old = _full(10).model_copy(update={"communities": None})
    assert _delta("a", 4).over(_stored(old)).communities is None
    assert _delta("a", 4).over(None).communities is None
    assert _full(10).over(_stored(old)).communities == _full(10).communities


def test_a_delta_written_full_record_adds_to_stored_counters() -> None:
    # The registry knew none of the scope's documents (mode "full"), but
    # the suffix holds what another scope wrote: counted as a commit.
    first = _full(4, commit="x").model_copy(
        update={"community_change": CommunityChange(commit="x", added=4, deleted=0)}
    )
    assert first.over(None).communities == first.communities
    resumed = first.over(_stored(first))
    assert resumed.communities == first.communities
    stored = _delta("a", 6).over(_stored(_full(10)))
    other_scope = _full(4, commit="y").model_copy(
        update={"community_change": CommunityChange(commit="y", added=4, deleted=0)}
    )
    counters = other_scope.over(_stored(stored)).communities
    assert counters is not None
    assert (counters.communities_now, counters.runs_since) == (20, 2)
    assert counters.communities_at_clustering == 10


def test_the_change_is_not_stored() -> None:
    assert "community_change" not in _stored(_delta("a", 1))


def test_communities_now_never_goes_negative() -> None:
    counters = _delta("a", 0, deleted=50).over(_stored(_full(10))).communities
    assert counters is not None and counters.communities_now == 0


def test_a_commit_that_recounted_records_the_stored_communities() -> None:
    # A run killed after its removal deleted communities no commit counted,
    # recovered under a new id: it deletes them again and writes them
    # again. Added minus deleted says nothing changed; the recount says what
    # the store holds.
    record = _delta("a", 2, deleted=2).model_copy(
        update={
            "community_change": CommunityChange(
                commit="a", added=2, deleted=2, stored=12
            )
        }
    )
    counters = record.over(_stored(_full(10))).communities
    assert counters is not None
    assert (counters.communities_now, counters.runs_since) == (12, 1)
    # Counted once per commit, as the sum.
    assert record.over(_stored(record.over(_stored(_full(10))))).communities == (
        counters
    )


def _counters(at: int, now: int, runs: int) -> CommunityCounters:
    return CommunityCounters(
        clustered_at=_AT,
        communities_at_clustering=at,
        communities_now=now,
        runs_since=runs,
    )


@pytest.mark.parametrize(
    ("counters", "expected"),
    [
        (_counters(10, 14, 19), []),
        (_counters(10, 14, 20), ["20 incremental runs"]),
        (_counters(10, 15, 3), ["15 communities against the 10 it clustered, 1.5x"]),
        (_counters(10, 30, 25), ["25 incremental runs", "3x"]),
        # Nothing clustered and nothing appended: no communities to compare.
        (_counters(0, 0, 30), []),
        # Appended to a build that clustered none: only the run count applies.
        (_counters(0, 5, 20), ["20 incremental runs"]),
    ],
)
def test_reset_reasons_at_the_default_thresholds(
    counters: CommunityCounters, expected: list[str]
) -> None:
    reasons = reset_reasons(counters, CommunityCompactionConfig())
    assert len(reasons) == len(expected)
    for reason, phrase in zip(reasons, expected, strict=True):
        assert phrase in reason


def test_a_null_threshold_turns_its_check_off() -> None:
    compaction = CommunityCompactionConfig(
        max_runs_since_clustering=None, max_community_growth=None
    )
    assert reset_reasons(_counters(10, 100, 100), compaction) == []


def test_the_drift_recommendation_counts_only_when_asked() -> None:
    counters = _counters(10, 11, 1)
    assert reset_reasons(counters, CommunityCompactionConfig(), True) == []
    asked = CommunityCompactionConfig(on_drift_recommendation=True)
    assert reset_reasons(counters, asked, False) == []
    assert reset_reasons(counters, asked, True) == [
        "this run's community drift recommends a rebuild"
    ]


def test_growth_must_exceed_one() -> None:
    with pytest.raises(ValueError):
        CommunityCompactionConfig(max_community_growth=1.0)
    with pytest.raises(ValueError):
        CommunityCompactionConfig(max_runs_since_clustering=0)


def test_commit_identity_follows_the_pipeline_and_the_delta() -> None:
    def commit_identity(pipeline_id: str, delta: DocumentDelta, prints: Any) -> str:
        return commit_of(pipeline_id, delta_key(delta, prints))

    delta = DocumentDelta(new=["a"], changed=["b"], deleted=["c"], unchanged=["d"])
    fingerprints = {"a": "1", "b": "2", "d": "4"}
    same = commit_identity("p", delta, fingerprints)
    assert commit_identity("p", delta, dict(fingerprints)) == same
    # An unchanged document's content is no part of the commit.
    assert commit_identity("p", delta, {**fingerprints, "d": "5"}) == same
    assert commit_identity("q", delta, fingerprints) != same
    assert commit_identity("p", delta, {**fingerprints, "b": "3"}) != same
    # The run after a killed one diffs its new documents changed (their
    # write-ahead record), and its removal deleted the records of those it
    # deletes: the same delta.
    after_kill = delta.model_copy(
        update={"new": [], "changed": ["a", "b"], "deleted": []}
    )
    assert commit_identity("p", after_kill, fingerprints) == same
    # A delta that only deletes is the documents it deletes.
    deletes = DocumentDelta(deleted=["c"], unchanged=["d"])
    assert commit_identity("p", deletes, fingerprints) == commit_identity(
        "p", deletes.model_copy(), {}
    )
    assert commit_identity(
        "p", deletes.model_copy(update={"deleted": ["e"]}), {}
    ) != commit_identity("p", deletes, {})


def test_a_commit_taking_over_a_killed_runs_write_ahead_is_counted_once() -> None:
    # The killed run "k" wrote its record (counted) and died before its
    # registry commit; the run after it under a new id "n" commits the same
    # delta, and a resume of "n" writes the record again.
    key = "delta"
    killed = _delta(commit_of("k", key), 4).model_copy(update={"pipeline_id": "k"})
    counted = killed.over(_stored(_full(10)))

    def taking_over(stored: IndexBuildRecord) -> IndexBuildRecord:
        change = CommunityChange(
            commit=commit_of("n", key), taken_over=key, added=4, deleted=0
        )
        return (
            _delta("n", 4)
            .model_copy(update={"pipeline_id": "n", "community_change": change})
            .over(_stored(stored))
        )

    recovered = taking_over(counted)
    assert recovered.communities is not None and counted.communities is not None
    assert recovered.communities.runs_since == counted.communities.runs_since == 1
    assert taking_over(recovered).communities == recovered.communities
    # Another index of the suffix the killed run's record never reached
    # counts it once too.
    assert taking_over(_full(10)).communities is not None
    assert taking_over(_full(10)).communities.runs_since == 1  # type: ignore[union-attr]
    # Another delta, or the record of another run, is counted.
    other = _delta("x", 1).over(_stored(recovered)).communities
    assert other is not None and other.runs_since == 2
    by_other = counted.model_copy(update={"pipeline_id": "o"})
    assert taking_over(by_other).communities.runs_since == 2  # type: ignore[union-attr]


@pytest.mark.parametrize("recovered_by", ["k", "n"])
def test_a_recovered_commit_records_what_the_store_holds_now(recovered_by: str) -> None:
    # The run "k" recorded the 12 communities the store held, then died
    # before its registry commit. Resumed, or taken over under a new id, its
    # delta may also delete a document that left the corpus since (the key
    # names the processed ones), so the store holds another number: the
    # record follows it, and still counts one commit.
    key = "delta"

    def committed(
        pipeline_id: str, taken_over: str | None, held: int, record: IndexBuildRecord
    ) -> IndexBuildRecord:
        change = CommunityChange(
            commit=commit_of(pipeline_id, key),
            taken_over=taken_over,
            added=2,
            deleted=0,
            stored=held,
        )
        update = {"pipeline_id": pipeline_id, "community_change": change}
        return _delta("d", 2).model_copy(update=update).over(_stored(record))

    killed = committed("k", None, 12, _full(10))
    recovered = committed(recovered_by, key, 11, killed)
    counters = recovered.communities
    assert counters is not None
    assert (counters.communities_now, counters.runs_since) == (11, 1)
    # Its own resume is no second commit either.
    again = committed(recovered_by, key, 10, recovered).communities
    assert again is not None and (again.communities_now, again.runs_since) == (10, 1)


def _drift(recommended: bool) -> CommunityDrift:
    return CommunityDrift(
        delta_communities=1,
        clustered_entities=1,
        overlapping_entities=1,
        stale_communities=1,
        added_roots=0,
        overlap_share=1.0,
        rebuild_recommended=recommended,
    )


def _stage(config: Config) -> Any:
    from unified_kg_rag.application.ingestion import pipeline_stages as ps

    stage = ps.IndexingStage.__new__(ps.IndexingStage)
    stage.config = config
    # Stores whose reports all hold their cut bounds (no community_depths).
    vectors = SimpleNamespace(holds_root_depth_reports=lambda suffix: False)
    stage.indexing_manager = SimpleNamespace(vector_indexer=vectors)
    return stage


def _written(counters: CommunityCounters) -> IndexBuildRecord:
    """The record the stage wrote for a suffix, with ``counters``."""
    return _full().model_copy(update={"communities": counters})


def test_the_stage_warns_once_per_suffix_with_the_numbers(caplog) -> None:
    stage = _stage(Config())
    records = {
        "default": _written(_counters(10, 16, 4)),
        "tenant": _written(_counters(8, 8, 20)),
    }
    with caplog.at_level(logging.WARNING):
        metrics = stage._check_rebuild_due(records, None)
    warnings = [r.getMessage() for r in caplog.records]
    assert len(warnings) == 2
    assert "'default'" in warnings[0] and "16 communities against the 10" in warnings[0]
    assert "'tenant'" in warnings[1] and "20 incremental runs" in warnings[1]
    assert all("due for re-clustering" in w for w in warnings)
    assert all("indexing.reset: true" in w for w in warnings)
    assert metrics["community_growth_ratio"] == 1.6
    assert metrics["runs_since_clustering"] == 20
    assert metrics["community_counters"]["default"]["communities_now"] == 16
    # The reasons themselves, by suffix: what the console's job card reads.
    assert sorted(metrics["rebuild_due"]) == ["default", "tenant"]
    ((reason,),) = [metrics["rebuild_due"]["default"]]
    assert (reason["kind"], reason["remedy"]) == ("communities", "reset")
    # The count the dashboard plots (rv33 obs 4: the dict reached no metric).
    assert metrics["rebuild_due_reasons"] == 1


def test_the_stage_stays_quiet_below_the_thresholds(caplog) -> None:
    config = Config()
    config.indexing.community_compaction.on_drift_recommendation = True
    stage = _stage(config)
    records = {"default": _written(_counters(10, 11, 1))}
    with caplog.at_level(logging.WARNING):
        metrics = stage._check_rebuild_due(records, _drift(False))
        assert caplog.records == []
        assert metrics["rebuild_due"] == {}
        drifted = stage._check_rebuild_due(records, _drift(True))
    assert len(caplog.records) == 1
    assert "this run's community drift recommends a rebuild" in caplog.text
    assert drifted["rebuild_due"]["default"][0]["remedy"] == "reset"
    assert (metrics["rebuild_due_reasons"], drifted["rebuild_due_reasons"]) == (0, 1)
    assert metrics["community_growth_ratio"] == 1.1
    assert metrics["runs_since_clustering"] == 1
