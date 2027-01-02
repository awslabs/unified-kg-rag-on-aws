# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""An incremental run killed before any store write of its removal and
resumed leaves the stores as the unkilled run does, which leaves what a
full build of the corpus left does (``backend: local``: the embedded
stores, and with ``LOCAL_STORES=1`` Gremlin Server and OpenSearch; no AWS).

Deleting a document whose entities, edge and community other documents
state too, and one whose community no other document states, makes the
removal remove that community from the text units naming it and delete
what only they stated, note and flag the shared community's report, strip
the shared entities and edge of the removed text unit (each phase of the
strip, the kept entities' graph copies last) and delete the registry
records; the commit and the report refresh write the rest.
The run is killed (a ``BaseException``, after which every store write
raises too, as nothing writes after a process dies) right before its
k-th store write from the removal's start, for every k up to the last
write of the run; it is then run again to its end.
"""

from __future__ import annotations

import contextlib
import json
import re
import shutil
import threading
import uuid
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pytest

from tests.fixtures.doc_status_records import all_records
from tests.fixtures.store_backends import (
    RETRIEVERS,
    StoreHarness,
    backends,
    open_harness,
)
from tests.integration import test_embedded_e2e as e2e
from tests.integration import test_outdated_reports as reports
from tests.integration.test_embedded_e2e import no_aws  # noqa: F401
from unified_kg_rag.application.storage.stored_items import (
    OUTDATED_REPORTS,
    PENDING_STRIP,
    PENDING_WRITES,
    REMOVED_RECORDS,
    STRIPPED_SUMMARIES,
)
from unified_kg_rag.domain.models import Config, PipelineStageStatus

pytestmark = [
    pytest.mark.integration,
    pytest.mark.slow,
    pytest.mark.usefixtures("no_aws"),
]

_A, _B, _C = reports._GROUPS["A"], reports._GROUPS["B"], reports._GROUPS["C"]
# a.txt and d.txt are deleted. Alder, Aspen and their edge are stated in
# b.txt too (stripped), Acacia only in a.txt (deleted); A's community cites
# both units (its report is written again from Alder and Aspen). Alder's
# edge to Birch is a.txt's only. D's community cites d.txt's unit only
# (deleted, with its report).
_FILES = {
    "a.txt": reports._triangle("A") + f"{_A[0]} works with {_B[0]}. ",
    "b.txt": f"{_A[0]} works with {_A[1]}. " + reports._triangle("B"),
    "c.txt": reports._triangle("C") + f"{_C[0]} works with {_B[1]}. ",
    "d.txt": reports._triangle("D"),
}
_DELETED = ("a.txt", "d.txt")

# The outermost store writes the kill points sit before: what writes data
# (a lease renewal does not).
_WRITE = re.compile(
    r"^(upsert_|index_|update_|delete|prune_|mark_|write_|record_build|"
    r"add_build|drop_build|repoint_|retain_|clear$|put)"
)
# The run's notes: each is cleared once what it notes is done.
_NOTES = [
    OUTDATED_REPORTS,
    PENDING_STRIP,
    PENDING_WRITES,
    REMOVED_RECORDS,
    STRIPPED_SUMMARIES,
]


class _Killed(BaseException):
    """The process died: not an ``Exception``, which the stages catch."""


@pytest.fixture(params=backends(RETRIEVERS))
def harnesses(
    request: pytest.FixtureRequest,
) -> Callable[[Path], contextlib.AbstractContextManager[StoreHarness]]:
    """Opens a store harness of the backend, a fresh one per trial."""
    kind = request.param

    def opened(path: Path) -> Iterator[StoreHarness]:
        yield from open_harness(kind, path)

    return contextlib.contextmanager(opened)


class _KillPoints:
    """Counts the outermost store writes of the store classes once a
    removal starts; ``kill_at``: raise :class:`_Killed` right before that
    write, and before every write after it."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch, classes: list[type]) -> None:
        from unified_kg_rag.application.storage.removal import TextUnitRemoval

        self.armed = False
        self.dead = False
        self.kill_at: int | None = None
        self.writes: list[str] = []
        self._depth = threading.local()
        self._lock = threading.Lock()
        remove = TextUnitRemoval.remove_text_units

        def removing(removal: Any, *args: Any, **kwargs: Any) -> Any:
            self.armed = True
            return remove(removal, *args, **kwargs)

        monkeypatch.setattr(TextUnitRemoval, "remove_text_units", removing)
        for cls in classes:
            for name in dir(cls):
                method = getattr(cls, name)
                if (
                    _WRITE.match(name)
                    and callable(method)
                    and not isinstance(method, type)
                ):
                    monkeypatch.setattr(cls, name, self._counted(cls, name, method))

    def _counted(self, cls: type, name: str, method: Any) -> Any:
        def write(*args: Any, **kwargs: Any) -> Any:
            depth = getattr(self._depth, "n", 0)
            if self.armed and depth == 0:
                with self._lock:
                    if self.dead:
                        raise _Killed(f"dead before {cls.__name__}.{name}")
                    self.writes.append(f"{cls.__name__}.{name}")
                    if len(self.writes) == self.kill_at:
                        self.dead = True
                        raise _Killed(f"killed before {cls.__name__}.{name}")
            self._depth.n = depth + 1
            try:
                return method(*args, **kwargs)
            finally:
                self._depth.n = depth

        return write

    def reset(self, kill_at: int | None) -> None:
        self.armed = self.dead = False
        self.kill_at = kill_at
        self.writes = []


def _scrub(value: Any) -> Any:
    """``value`` without what differs between two identical runs (times,
    the harness's namespace tag) or what only a model makes (vectors), its
    string lists in order."""
    if hasattr(value, "model_dump"):
        value = value.model_dump(mode="json")
    if isinstance(value, dict):
        return {
            k: _scrub(v)
            for k, v in sorted(value.items())
            if not re.search(r"(_at|timestamp|_seconds|duration)$", str(k))
            and not (isinstance(v, list) and len(v) >= 8 and isinstance(v[0], float))
        }
    if isinstance(value, list | tuple):
        items = [_scrub(v) for v in value]
        if all(isinstance(v, str) for v in items):
            return sorted(items)
        return sorted(items, key=lambda v: json.dumps(v, sort_keys=True))
    return value


def _state(config: Config, providers: Any, units: set[str]) -> dict[str, Any]:
    """What the stores hold of the namespace: every vector store item, the
    graph's entities, their edges and the communities citing any of
    ``units`` (every unit the corpus ever had), the notes and the build
    record, and the registry."""
    state: dict[str, Any] = {
        kind: _scrub(reports._scan(providers, kind))
        for kind in (
            "text_units",
            "entities",
            "relationships",
            "claims",
            "community_reports",
        )
    }
    graph = providers.build_graph_indexer()
    vectors = providers.build_vector_indexer()
    registry = providers.build_doc_status()
    try:
        ids = sorted(i for i, _ in graph.read_entity_names(suffix="default"))
        state["graph_entities"] = _scrub(graph.read_entities(ids, suffix="default"))
        edges = graph.find_incident_relationship_ids(ids, suffix="default")
        state["graph_edges"] = _scrub(graph.read_relationships(edges, "default"))
        communities = graph.find_ids_citing(
            sorted(units), suffix="default", communities=True
        )
        state["graph_communities"] = _scrub(
            graph.read_communities(sorted(communities or ()), suffix="default")
        )
        state["notes"] = _scrub(vectors.read_extraction_records(_NOTES, "default"))
        # Every extraction record's key (a fingerprint's hex digits first).
        state["record_keys"] = sorted(
            vectors.extraction_record_keys(list("0123456789abcdef"), "default")
        )
        record = vectors.read_build_record("default") or {}
        state["build_record"] = _scrub(record)
        state["registry"] = _scrub(registry.list_namespace("default"))
    finally:
        graph.close()
        vectors.close()
        registry.close()
    return state


def _communities_now(state: dict[str, Any]) -> int:
    """The build record's ``communities_now`` counter, taken out of
    ``state``."""
    counters = state["build_record"]["communities"]
    now: int = counters.pop("communities_now")
    return now


def _core(state: dict[str, Any]) -> dict[str, Any]:
    """The entities, edges and text units of ``state`` without what only
    the communities decide (an incremental run clusters only its delta)."""

    def plain(items: Any) -> list[Any]:
        rows = items.values() if isinstance(items, dict) else items
        drop = {"community_ids", "embedding_digests"}
        return sorted(
            json.dumps({k: v for k, v in row.items() if k not in drop}, sort_keys=True)
            for row in rows
        )

    return {
        kind: plain(state[kind])
        for kind in (
            "text_units",
            "entities",
            "relationships",
            "claims",
            "graph_entities",
            "graph_edges",
        )
    }


def _run(config: Config, providers: Any, source: Path, run: Path) -> None:
    context = e2e._ingest(config, providers, source, run)
    assert context.status is PipelineStageStatus.COMPLETED, e2e._errors(context)


def _drift(config: Config, providers: Any) -> None:
    """Leave A's community vertex and report citing a.txt's text unit only,
    as earlier incremental runs can (a delta wrote the community again under
    its id without b.txt's unit), while b.txt's unit still names it: the
    removal deletes the community, and removes it from b.txt's unit before
    its vertex goes."""
    (report,) = [
        r for r in reports._reports(config, providers).values() if _A[2] in r["summary"]
    ]
    texts = reports._scan(providers, "text_units")
    graph = providers.build_graph_indexer()
    vectors = providers.build_vector_indexer()
    try:
        (vertex,) = graph.read_communities([report["community_id"]], "default") or []
        (unit_a,) = [u for u in vertex.text_unit_ids or [] if _A[2] in texts[u]["text"]]
        assert len(vertex.text_unit_ids or []) == 2
        vertex.text_unit_ids = [unit_a]
        assert graph.upsert_communities([vertex]).failed_items == 0
        (stored,) = vectors.read_community_reports([report["id"]], "default") or []
        stored.text_unit_ids = [unit_a]
        assert vectors.upsert_community_reports([stored]).failed_items == 0
    finally:
        graph.close()
        vectors.close()


@pytest.mark.timeout(900)
@pytest.mark.parametrize("drifted", [False, True])
def test_a_removal_killed_before_any_store_write_converges(
    tmp_path: Path,
    harnesses: Callable[[Path], contextlib.AbstractContextManager[StoreHarness]],
    monkeypatch: pytest.MonkeyPatch,
    drifted: bool,
) -> None:
    # On Gremlin, a run killed right before the strip's last
    # phase (the kept entities' graph copies) was reported to leave them
    # stale for good. That was the probe's doing: its base, restored from
    # a gryo dump into a graph whose default property cardinality is
    # single, kept one text unit per graph copy, so no copy led the retry
    # to the strip. This states the property on each backend, from a base
    # the runs build (``drifted``: then left with a community the removal
    # deletes that a kept text unit still names, see _drift).
    killer: _KillPoints | None = None
    # One namespace for every trial (each harness clears it on teardown):
    # the ids of a document and of what it states are derived from it.
    tag = f"kp{uuid.uuid4().hex[:8]}"

    def same_namespace(config: Config) -> None:
        config.indexing.additional_suffix = tag

    def trial(kill_at: int | None) -> dict[str, Any]:
        nonlocal killer
        # One path for every trial: a document's id is derived from it.
        root = tmp_path / "trial"
        shutil.rmtree(root, ignore_errors=True)
        root.mkdir()
        with harnesses(root / "harness") as opened:
            harness = opened.derive(same_namespace)
            config, providers, source = reports._forest(root, harness, dict(_FILES))
            units = reports._unit_ids(config, providers)
            if drifted:
                _drift(config, providers)
            if killer is None:
                stores = [
                    providers.build_graph_indexer(),
                    providers.build_vector_indexer(),
                    providers.build_doc_status(),
                ]
                for store in stores:
                    store.close()
                killer = _KillPoints(monkeypatch, [type(s) for s in stores])
            killer.reset(kill_at)
            for name in _DELETED:
                (source / name).unlink()
            if kill_at is not None:
                with pytest.raises(_Killed):
                    e2e._ingest(config, providers, source, root / "run2")
                assert killer.dead
                killer.reset(None)
            _run(config, providers, source, root / "run2")
            killer.armed = False  # the run's writes only, not the teardown's
            return _state(config, providers, units)

    want = trial(None)
    assert killer is not None
    writes = list(killer.writes)
    # Every kind of write named above, the registry's included.
    assert {
        "prune_text_unit_communities",
        "delete_document_artifacts",
        "mark_reports_outdated",
        "update_entity_lineage",
        "upsert_entities",
        "delete",
        "upsert_community_reports",
    } <= {w.rsplit(".", 1)[1] for w in writes}
    root = tmp_path / "trial"
    shutil.rmtree(root)
    root.mkdir()
    with harnesses(root / "harness") as opened:
        harness = opened.derive(same_namespace)
        files = {n: t for n, t in _FILES.items() if n not in _DELETED}
        config, providers, _ = reports._forest(root, harness, files)
        full = _state(config, providers, set())
    assert _core(want) == _core(full)

    # No record the deleted documents left: each is named by a text unit or,
    # a report's answer, by a report.
    named = {
        key
        for unit in want["text_units"].values()
        for key in unit["attributes"]["extraction_records"].values()
    }
    answers = {
        report["attributes"]["report_record"]
        for report in want["community_reports"].values()
    }
    assert set(want["record_keys"]) == named | answers

    want_now = _communities_now(want)
    diverged = {}
    for k in range(1, len(writes) + 1):
        got = trial(k)
        # An upper bound (CommunityCounters.communities_now): a run killed
        # after the removal deleted D's community resumes without finding
        # it, and does not subtract it.
        if _communities_now(got) < want_now:
            diverged[f"{k} {writes[k - 1]}"] = ["communities_now"]
        if got != want:
            diverged[f"{k} {writes[k - 1]}"] = sorted(
                key for key in want if got.get(key) != want[key]
            )
    assert not diverged, "\n".join(f"{k}: {v}" for k, v in diverged.items())


@pytest.mark.parametrize("write", ["record_build", "delete"])
def test_a_new_run_after_a_killed_deletion_records_what_is_left(
    tmp_path: Path,
    harnesses: Callable[[Path], contextlib.AbstractContextManager[StoreHarness]],
    monkeypatch: pytest.MonkeyPatch,
    write: str,
) -> None:
    # Regression: the deleted documents' records went before the build record
    # was written. Killed in between, the next run (of another pipeline id)
    # found nothing to index and wrote none: the counts stayed those of the
    # index before the deletion.
    with harnesses(tmp_path / "harness") as harness:
        config, providers, source = reports._forest(tmp_path, harness, dict(_FILES))
        before = reports._record(providers)
        (source / "d.txt").unlink()
        store = (
            providers.build_vector_indexer()
            if write == "record_build"
            else providers.build_doc_status()
        )
        store.close()

        def killed(*_: Any, **__: Any) -> None:
            raise _Killed(write)

        with monkeypatch.context() as patched:
            patched.setattr(type(store), write, killed)
            with pytest.raises(_Killed):
                e2e._ingest(config, providers, source, tmp_path / "run2")

        _run(config, providers, source, tmp_path / "run3")

        record = reports._record(providers)
        stored = len(reports._reports(config, providers))
        assert record["report_coverage"]["reports"] == stored
        assert stored == before["report_coverage"]["reports"] - 1
        counters = record["communities"]
        assert (
            counters["communities_now"] == before["communities"]["communities_now"] - 1
        )
        # The killed run's record, when it wrote one, counted the deletion.
        assert counters["runs_since"] == 1
        registry = providers.build_doc_status()
        held = {r.file_path for r in all_records(registry)}
        registry.close()
        assert held == {"a.txt", "b.txt", "c.txt"}
