# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""An evidence run packed as one release asset, as the maintainer uploads it:
the runs and their comparison in ``<name>.tar.gz`` with a ``record.json``
index, rebuildable alone, and refused for a dataset that is not a public
benchmark."""

from __future__ import annotations

import hashlib
import json
import tarfile
from pathlib import Path

import pytest

from tests.unit.test_offline_comparison import _BASE, _T0, _WORSE, _cli, _run, _save
from unified_kg_rag.evaluation.evidence_record import pack_record
from unified_kg_rag.shared import EvaluationException

pytestmark = pytest.mark.unit


def _record(directory: Path, benchmarks: dict[str, int]) -> Path:
    dataset = {"content_sha256": "d" * 64, "num_queries": 4, "benchmarks": benchmarks}
    for strategy, scores, stamp in (
        ("local", _BASE, "aaaaaaaa"),
        ("mix", _WORSE, "bbbbbbbb"),
    ):
        _save(
            directory,
            strategy,
            _run(scores, strategy),
            stamp=f"20260101_090000_{stamp}",
            order=["local", "mix"],
            started=_T0,
            manifest={
                "run_id": "r1",
                "run_order": "interleaved",
                "repeat": 1,
                "dataset": dataset,
            },
        )
    code, out = _cli(
        [
            "--from-results",
            str(directory),
            "--output-directory",
            str(directory.parent / "cmp"),
        ]
    )
    assert code == 0
    for path in Path(out["output_directory"]).glob("evaluation_comparison_*"):
        (directory / path.name).write_bytes(path.read_bytes())
    return directory


def test_a_public_run_packs_into_one_rebuildable_asset(tmp_path: Path) -> None:
    record = _record(tmp_path / "runs", {"musique": 4})
    asset = pack_record([record], tmp_path / "dist", "evidence-test")
    assert asset.name == "evidence-test.tar.gz"
    with tarfile.open(asset) as archive:
        names = archive.getnames()
        index = json.loads(archive.extractfile("evidence-test/record.json").read())
        for name, sha in index["files"].items():
            data = archive.extractfile(f"evidence-test/{name}").read()
            assert hashlib.sha256(data).hexdigest() == sha
        archive.extractall(tmp_path / "x", filter="data")
    assert all(n.startswith("evidence-test/") for n in names)
    assert index["runs"] == 2 and index["dataset_content_sha256"] == ["d" * 64]
    assert sum(n.startswith("evaluation_results_") for n in index["files"]) == 2
    assert any(n.startswith("evaluation_comparison_") for n in index["files"])
    # The asset alone rebuilds the comparison.
    code, out = _cli(
        [
            "--from-results",
            str(tmp_path / "x" / "evidence-test"),
            "--output-directory",
            str(tmp_path / "rebuilt"),
        ]
    )
    assert code == 0 and out["comparison"]["baseline"] == "local"


@pytest.mark.parametrize("benchmarks", [{"autoq": 4}, {"musique": 3}, {}])
def test_a_record_of_a_private_or_unlabelled_dataset_is_refused(
    tmp_path: Path, benchmarks: dict[str, int]
) -> None:
    record = _record(tmp_path / "runs", benchmarks)
    with pytest.raises(EvaluationException, match="not a public benchmark"):
        pack_record([record], tmp_path / "dist", "evidence-test")
    assert not (tmp_path / "dist").exists()


def test_a_record_without_its_comparison_is_refused(tmp_path: Path) -> None:
    record = _record(tmp_path / "runs", {"musique": 4})
    for path in record.glob("evaluation_comparison_*"):
        path.unlink()
    with pytest.raises(EvaluationException, match="no evaluation_comparison"):
        pack_record([record], tmp_path / "dist", "evidence-test")
