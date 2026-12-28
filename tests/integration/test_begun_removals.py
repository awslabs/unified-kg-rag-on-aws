# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""A removal a run began is finished by the next run, whatever that one
cannot read (embedded stores, AWS-free).

A corpus run keeps the stored document of a file it cannot read: whether
the document is gone is unknown. That holds for a whole document. One whose
removal was interrupted has lost a part already, so kept for an unread file
it was read half removed (entities citing text that is gone) until every
file was read. The run that removes it is killed here at several of its
writes, a deletion of the document as well as a reset that leaves it out;
the next run cannot read every file, and leaves what the removal, never
interrupted, leaves.
"""

from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Any

import pytest

from tests.fixtures.unlistable_folders import unlistable
from tests.integration import test_embedded_e2e as e2e
from tests.integration import test_name_variant_convergence as nv
from tests.integration.test_kill_at_write_points import _Died
from tests.integration.test_pre_parsed_load_failures import _PreParsedCorpus
from unified_kg_rag.domain.models import Config, Methodology, PipelineContext
from unified_kg_rag.shared.write_fence import install_write_fence, remove_write_fence

pytestmark = [pytest.mark.integration, pytest.mark.usefixtures("no_aws")]

no_aws = e2e.no_aws

TEXTS = {
    "a": "Acme Inc and Depot trade cash 2. Buyer and Depot trade parts 1.",
    "b": "Carrier and Buyer trade goods 1.",
    "c": "Acme Inc and Carrier trade cash 3.",
}


class _DiesAt:
    """A write fence that counts a run's write checks and kills the run at
    its ``number``-th: its other threads, which the run does not wait for,
    write nothing after that either."""

    def __init__(self, number: int | None = None) -> None:
        self.number = number
        self.checks = 0
        # The run's worker threads check the fence too (shared.write_fence).
        self._lock = threading.Lock()

    def check(self) -> None:
        with self._lock:
            self.checks += 1
            checks = self.checks
        if self.number is not None and checks >= self.number:
            raise _Died(checks)

    check_held = check


def _configure(config: Config) -> None:
    config.processing.claim_extraction.enabled = True
    config.indexing.methodologies = [Methodology.LIGHTRAG]
    # The ids do not depend on the directory: two namespaces compare.
    config.processing.document_parsing.source_scope = "begun-removals"


class _Corpus:
    """Pre-parsed documents, each keyed by the source path it records."""

    def __init__(self, tmp: Path) -> None:
        self.corpus = _PreParsedCorpus(tmp, under_root=True, configure=_configure)
        self.source = self.corpus.source

    def file(self, name: str, **filters: Any) -> str:
        return json.dumps(
            {
                "page_content": TEXTS[name],
                "document_id": name,
                "file_name": f"{name}.pdf",
                "file_path": str(self.source / f"{name}.pdf"),
                "metadata": {"filters": filters},
            }
        )

    def run(
        self,
        names: str,
        pipeline_id: str,
        *,
        others: dict[str, str] | None = None,
        reset: bool = False,
        fence: _DiesAt | None = None,
    ) -> PipelineContext:
        files = {f"{name}.json": self.file(name) for name in names}
        self.corpus.config.indexing.reset = reset
        token = install_write_fence(fence) if fence is not None else None
        try:
            return self.corpus.run({**files, **(others or {})}, pipeline_id)
        finally:
            self.corpus.config.indexing.reset = False
            if token is not None:
                remove_write_fence(token)

    def state(self) -> dict[str, Any]:
        config, providers = self.corpus.config, self.corpus.providers
        prefix = config.indexing.opensearch.text_units_index_prefix
        return {
            **nv._read_state(config, providers),
            "text_units": sorted(
                hit["_source"]["text"] for hit in e2e._stored(config, providers, prefix)
            ),
            "registry": self.corpus.recorded_paths(),
        }


def _killed_in_removal(
    tmp: Path, first: int, last: int, *, reset: bool
) -> tuple[_Corpus, dict[str, Any]]:
    """A corpus whose run died with a part of the removed document gone, and
    its state before that run. The run dies at its ``first``-th write check
    or, while nothing is gone there, at a later one: its worker threads write
    in no fixed order, so no one check is within the removal in every run."""
    for number in range(first, last):
        corpus = _Corpus(tmp / f"killed-{number}")
        corpus.run("abc", "first")
        whole = corpus.state()
        with pytest.raises(_Died):
            corpus.run("bc", "removal", reset=reset, fence=_DiesAt(number))
        if corpus.state() != whole:
            return corpus, whole
    pytest.fail("no kill point left the removal half done")


# Of the run's write checks: where the run is killed, or soon after.
@pytest.mark.parametrize(
    ("removed_by", "part"),
    [("deletion", 0.35), ("deletion", 0.5), ("reset", 0.3), ("reset", 0.6)],
    ids=str,
)
@pytest.mark.parametrize("unread", ["another file", "its own file", "a folder"])
def test_the_next_run_finishes_a_removal_whatever_it_cannot_read(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    unread: str,
    removed_by: str,
    part: float,
) -> None:
    reset = removed_by == "reset"
    # The removal, never interrupted.
    clean = _Corpus(tmp_path / "clean")
    clean.run("abc", "first")
    counted = _DiesAt()
    clean.run("bc", "removal", reset=reset, fence=counted)
    expected = clean.state()
    assert expected["registry"] == ["b.pdf", "c.pdf"]

    corpus, whole = _killed_in_removal(
        tmp_path, int(counted.checks * part), counted.checks, reset=reset
    )
    assert corpus.corpus.recorded_paths() == ["a.pdf", "b.pdf", "c.pdf"]

    # Unread: a file that is no document, which may hold any; the document's
    # own, back with a filter no index takes; a folder that cannot be listed.
    others = {
        "another file": {"manifest.json": '{"exported": 2}'},
        "its own file": {"a.json": corpus.file("a", seed_graph="x")},
        "a folder": {"team/a.json": corpus.file("a")},
    }[unread]
    caplog.clear()
    with unlistable(monkeypatch, corpus.source / "team"):
        context = corpus.run("bc", "next", others=others)
    assert len(context.failed_source_files) == 1
    assert len(context.incremental_delta.deleted) == 1
    state = corpus.state()
    assert {k: v for k, v in state.items() if v != expected[k]} == {}
    (warning,) = [m for m in caplog.messages if "began to remove" in m]
    assert warning.endswith(": a.pdf")

    # Read again, the document is indexed as a new one.
    if unread == "its own file":
        assert len(corpus.run("abc", "fixed").incremental_delta.new) == 1
        state = corpus.state()
        assert {k: v for k, v in state.items() if v != whole[k]} == {}
