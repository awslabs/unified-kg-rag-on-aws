# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""A run killed at any of its durable writes converges, however the next
run is started (embedded stores, AWS-free).

Every durable write of a run checks its write fence first
(``shared.write_fence``): the registry writes of the incremental path, the
indexing manager's phases and every store request that writes. A test fence
installed around a run counts those checks by the function that makes them
(its write point) and kills the run (a ``BaseException`` no handler of the
run catches) at the first check of a chosen point. The run that follows is
started the three ways a job does: resumed under the killed run's pipeline
id, run under a new pipeline id (a scheduled job that does not resume), or
run as a reset. Its stores and registry then hold what the same run, never
killed, leaves: the entities, relationships and claims, their vector copies,
the text units and the registry's records. The deterministic fake model
makes that run the oracle.

The scenarios are a first build, an incremental run (an edit, a deletion
and an addition over a first build: write-ahead, removal and strip phases,
the merge, the commit, the build record) and a reset over the same first
build (the index swap, the graph sweep, the registry's clear). Each write
point a scenario reaches is killed at its first and last check: in one
recovery mode each by default, in every mode with ``KILL_SWEEP=full``.
"""

from __future__ import annotations

import functools
import os
import shutil
import sys
import threading
from collections import Counter
from pathlib import Path
from typing import Any

import pytest

from tests.fixtures.fakes.model_servers import FakeOllama
from tests.integration import test_embedded_e2e as e2e
from tests.integration import test_name_variant_convergence as nv
from unified_kg_rag.adapters.providers import Providers
from unified_kg_rag.domain.models import Methodology, PipelineStageStatus
from unified_kg_rag.shared.write_fence import install_write_fence, remove_write_fence

pytestmark = [pytest.mark.integration, pytest.mark.usefixtures("no_aws")]

no_aws = e2e.no_aws

# The first build, and the corpus the run under test indexes over it: one
# document edited, one deleted, one added, one unchanged.
_FIRST = {
    "a.txt": "Initech Corp and Depot trade cash 2. Buyer and Depot trade parts 1.",
    "b.txt": "Carrier and Buyer trade goods 1.",
    "c.txt": "Acme Inc and Carrier trade cash 3.",
}
_SECOND = {
    "a.txt": "Initech Corp and Depot trade cash 2. Buyer and Initech trade parts 1.",
    "c.txt": "Acme Inc and Carrier trade cash 3.",
    "d.txt": "Depot and Acme Inc trade goods 2.",
}
_MODES = ("resume", "new_id", "reset")


class _Died(BaseException):
    """The process died at a write: no handler of the run catches it."""


# The frames between a store request and its write fence check: the
# embedded stores' transaction helpers.
_TRANSPORT = frozenset({"fenced_write_transaction", "_transaction", "transaction"})


def _frame_name(frame: Any) -> str:
    return f"{Path(frame.f_code.co_filename).stem}.{frame.f_code.co_qualname}"


def _write_point(frame: Any) -> str:
    """The write point a fence check stands for: the function that checks
    (an incremental-path write, a manager phase) or, for a store's own
    transaction, the store request and the function that made it
    (``engine.SQLiteSearchEngine.bulk_index < opensearch_indexer...``)."""
    while frame is not None and (
        frame.f_code.co_name in _TRANSPORT
        or Path(frame.f_code.co_filename).stem == "contextlib"
    ):
        frame = frame.f_back
    if frame is None:
        return "?"
    caller = frame.f_back
    if Path(frame.f_code.co_filename).parts[-3:-1] in (
        ("local", "search_engine"),
        ("doc_status",),
    ) or Path(frame.f_code.co_filename).stem in ("sqlite_graph", "sqlite", "engine"):
        return f"{_frame_name(frame)} < {_frame_name(caller) if caller else '?'}"
    return _frame_name(frame)


class _KillFence:
    """A write fence that counts the checks of each write point a run
    makes (:func:`_write_point`) and kills the run at check ``kill_at``
    (a point and the number of its check, 1 the first)."""

    def __init__(self, kill_at: tuple[str, int] | None = None) -> None:
        self.kill_at = kill_at
        self.points: Counter[str] = Counter()
        # The run's worker threads check the fence too (shared.write_fence).
        self._lock = threading.Lock()

    def check(self) -> None:
        point = _write_point(sys._getframe(2))
        with self._lock:
            self.points[point] += 1
            checks = self.points[point]
        if (point, checks) == self.kill_at:
            raise _Died(point)

    check_held = check


class _Namespace:
    """One index namespace on the embedded stores, run by pipeline id."""

    def __init__(self, tmp: Path) -> None:
        self.tmp = tmp
        self.config = e2e._config(tmp / "stores", tmp / "viz")
        self.config.processing.claim_extraction.enabled = True
        # Every methodology, so the summary tree and its swap are written.
        self.config.indexing.methodologies = list(Methodology)
        # Document ids independent of the directory: every namespace of the
        # test indexes the same documents.
        self.config.processing.document_parsing.source_scope = "kill-corpus"
        self.providers: Providers = e2e._providers(
            self.config,
            FakeOllama(nv._respond, "x", e2e.DIM),
            e2e.FakeCrossEncoder("r"),
        )
        self.source = tmp / "corpus"

    def run(
        self,
        corpus: dict[str, str],
        pipeline_id: str,
        *,
        reset: bool = False,
        fence: _KillFence | None = None,
    ) -> None:
        if self.source.exists():
            shutil.rmtree(self.source)
        self.source.mkdir(parents=True)
        for name, text in corpus.items():
            (self.source / name).write_text(text)
        config = self.config.model_copy(deep=True)
        config.indexing.reset = reset
        token = install_write_fence(fence) if fence is not None else None
        try:
            context = e2e._ingest(
                config, self.providers, self.source, self.tmp / "runs" / pipeline_id
            )
        finally:
            if token is not None:
                remove_write_fence(token)
        assert context.status is PipelineStageStatus.COMPLETED, e2e._errors(context)

    def state(self) -> dict[str, Any]:
        prefix = self.config.indexing.opensearch.text_units_index_prefix
        vectors = self.providers.build_vector_indexer()
        try:
            record = vectors.read_build_record("default") or {}
        finally:
            vectors.close()
        return {
            # What the build record says the stores hold: a full build's
            # answer settings and community counters, or an incremental one.
            "build": (
                record.get("mode"),
                record.get("answer_fingerprints") is not None,
                record.get("communities") is not None,
            ),
            # The counters a rebuild recommendation reads: a recovered run
            # counts the communities the stores hold, as the run never killed.
            "community_counters": {
                key: (record.get("communities") or {}).get(key)
                for key in (
                    "communities_at_clustering",
                    "communities_now",
                    "runs_since",
                )
            },
            **nv._read_state(self.config, self.providers),
            "text_units": sorted(
                hit["_source"]["text"]
                for hit in e2e._stored(self.config, self.providers, prefix)
            ),
            "registry": sorted(
                (path, status.value)
                for path, status in e2e._registry(self.providers).items()
            ),
        }


def _prepare(namespace: _Namespace, scenario: str) -> None:
    """What the namespace holds before the run the scenario kills: the
    first build, or nothing (a first build is the run killed)."""
    if scenario != "first":
        namespace.run(_FIRST, "first")


def _under_test(namespace: _Namespace, scenario: str, fence: _KillFence) -> None:
    """The run the scenario kills: a first build, an incremental run or a
    reset over the first build."""
    namespace.run(_SECOND, "under-test", reset=scenario == "reset", fence=fence)


@functools.cache
def _kills(scenario: str, tmp: Path) -> tuple[tuple[str, int], ...]:
    """Where the scenario's run is killed: the first and the last check of
    every write point it reaches (a run of it, never killed, counts them)."""
    namespace = _Namespace(tmp)
    _prepare(namespace, scenario)
    fence = _KillFence()
    _under_test(namespace, scenario, fence)
    return tuple(
        (point, check)
        for point, checks in fence.points.items()
        for check in sorted({1, checks})
    )


_ORACLES: dict[str, dict[str, Any]] = {}


def _oracle(scenario: str, tmp: Path) -> dict[str, Any]:
    """What the scenario's run leaves, never killed (once per worker)."""
    if scenario not in _ORACLES:
        namespace = _Namespace(tmp)
        _prepare(namespace, scenario)
        _under_test(namespace, scenario, _KillFence())
        _ORACLES[scenario] = namespace.state()
    return _ORACLES[scenario]


def _recover(namespace: _Namespace, scenario: str, mode: str) -> None:
    """The run after the kill, started as ``mode`` says."""
    reset = scenario == "reset" or mode == "reset"
    pipeline_id = "under-test" if mode == "resume" else f"after-{mode}"
    namespace.run(_SECOND, pipeline_id, reset=reset)


_SCENARIOS = ("first", "incremental", "reset")
# KILL_SWEEP=full kills every point's first and last check in every mode;
# the default kills each check in one mode (in turn), so every point and
# every mode is killed on each run at a third of the cost.
_FULL = os.environ.get("KILL_SWEEP") == "full"


def _cases() -> list[Any]:
    return [
        pytest.param(scenario, mode, id=f"{scenario}-{mode}")
        for scenario in _SCENARIOS
        for mode in _MODES
    ]


@pytest.mark.timeout(1800)
@pytest.mark.parametrize(("scenario", "mode"), _cases())
def test_a_run_killed_at_any_write_converges(
    tmp_path_factory: pytest.TempPathFactory, scenario: str, mode: str
) -> None:
    kills = _kills(scenario, tmp_path_factory.mktemp(f"points-{scenario}"))
    # Every write phase is reached (a fence that stopped being checked, or
    # a scenario that stopped writing, reaches fewer).
    assert len({point for point, _ in kills}) >= 25, kills
    if not _FULL:
        kills = kills[_MODES.index(mode) :: len(_MODES)]
    # A reset after a kill converges with a reset's oracle: it rebuilds the
    # namespace from the corpus (a first build's, when it held nothing).
    oracle = scenario if mode != "reset" or scenario == "first" else "reset"
    expected = _oracle(oracle, tmp_path_factory.mktemp(f"oracle-{scenario}-{mode}"))
    diverged: dict[str, list[str]] = {}
    for number, kill in enumerate(kills):
        namespace = _Namespace(tmp_path_factory.mktemp(f"kill-{number}"))
        _prepare(namespace, scenario)
        with pytest.raises(_Died):
            _under_test(namespace, scenario, _KillFence(kill))
        _recover(namespace, scenario, mode)
        state = namespace.state()
        changed = [key for key in expected if state.get(key) != expected[key]]
        if changed:
            diverged[f"{kill[0]} #{kill[1]}"] = changed
    assert not diverged, diverged


_INDEX_META = (
    "engine.SQLiteSearchEngine.put_index_meta < "
    "opensearch_indexer.OpenSearchIndexer._put_index_meta"
)
_REGISTRY_PUT = (
    "sqlite.SQLiteDocStatusStore.put_many < incremental.IncrementalIndexer._put"
)


def _counters_by_index(namespace: _Namespace) -> dict[str, Any]:
    """Each live index's build record counters (``record_build`` writes one
    record on every index of the suffix; the summary tree's index, built
    after it, names none)."""
    from unified_kg_rag.adapters.storage.embedding_settings import (
        stored_build_record,
    )

    vectors = namespace.providers.build_vector_indexer()
    try:
        counters = {}
        for prefix in vectors._index_prefixes():
            index = vectors._live_index(vectors._get_name(prefix, "default"))
            if index:
                record = stored_build_record(vectors._index_mappings(index)) or {}
                communities = record.get("communities")
                if communities is None:
                    continue
                counters[prefix] = (
                    communities.get("runs_since"),
                    communities.get("communities_now"),
                )
        return counters
    finally:
        vectors.close()


@pytest.mark.timeout(900)
@pytest.mark.parametrize("scenario", ["first", "incremental"])
def test_a_commit_recovered_under_a_new_pipeline_id_is_counted_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, scenario: str
) -> None:
    # Killed after its build record went on some of the indices (or all of
    # them, at the registry commit after it), a run left its commit counted
    # there; the run after it under a new pipeline id commits the same
    # write-ahead and counted it again, on those indices only: runs_since
    # one over the run never killed, and the indices disagreeing.
    from unified_kg_rag.adapters.storage.opensearch_indexer import OpenSearchIndexer

    record_build = OpenSearchIndexer.record_build
    fence = _KillFence()
    in_record: list[int] = []

    def recording(self: OpenSearchIndexer, *args: Any, **kwargs: Any) -> Any:
        before = fence.points[_INDEX_META]
        try:
            return record_build(self, *args, **kwargs)
        finally:
            in_record.extend(range(before + 1, fence.points[_INDEX_META] + 1))

    oracle = _Namespace(tmp_path / "oracle")
    _prepare(oracle, scenario)
    monkeypatch.setattr(OpenSearchIndexer, "record_build", recording)
    _under_test(oracle, scenario, fence)
    monkeypatch.setattr(OpenSearchIndexer, "record_build", record_build)
    expected = oracle.state()["community_counters"]
    by_index = _counters_by_index(oracle)
    assert len(by_index) > 2 and len(set(by_index.values())) == 1, by_index
    # At each index's record (the indices before it hold it), and at the
    # registry commit (every index holds it).
    assert len(in_record) > 2, in_record
    kills = [
        *((_INDEX_META, check) for check in in_record),
        (_REGISTRY_PUT, fence.points[_REGISTRY_PUT]),
    ]
    for number, kill in enumerate(kills):
        namespace = _Namespace(tmp_path / f"kill-{number}")
        _prepare(namespace, scenario)
        with pytest.raises(_Died):
            _under_test(namespace, scenario, _KillFence(kill))
        _recover(namespace, scenario, "new_id")
        assert namespace.state()["community_counters"] == expected, kill
        assert _counters_by_index(namespace) == by_index, kill
