# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""A kept evaluation record rebuilds alone (imp A8-3 steps 1 and 3): its
comparison's prices price it when the config gives none, and its files may
be kept gzip-compressed."""

from __future__ import annotations

import gzip
import json
from pathlib import Path
from typing import Any

import pytest

from tests.unit.test_offline_comparison import _BASE, _T0, _WORSE, _cli, _run, _save
from unified_kg_rag.domain.models import Config
from unified_kg_rag.domain.pricing import ModelPrice
from unified_kg_rag.evaluation.saved_results import load_saved_runs, saved_prices

pytestmark = pytest.mark.unit


def _record(directory: Path) -> Path:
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
            manifest={"run_id": "r1", "run_order": "interleaved", "repeat": 1},
        )
    return directory


def _usd(out: dict[str, Any]) -> Any:
    return out["comparison"]["cost"]["strategies"]["local"]["usd_total"]


def test_a_record_is_priced_by_its_own_comparison(tmp_path: Path, caplog) -> None:
    priced = Config()
    priced.models.prices = {
        "m-a": ModelPrice(input_per_million_tokens=3.0, output_per_million_tokens=15.0)
    }
    first = tmp_path / "first"
    code, out = _cli(
        [
            "--from-results",
            str(_record(tmp_path / "runs")),
            "--output-directory",
            str(first),
        ],
        priced,
    )
    assert code == 0 and _usd(out) is not None
    # The record: the runs and the comparison that priced them.
    record = tmp_path / "runs"
    for path in Path(out["output_directory"]).glob("evaluation_comparison_*.json"):
        (record / path.name).write_bytes(path.read_bytes())
    assert saved_prices([record]) == [out["comparison"]["cost"]["prices"]]
    # The record alone (no models.prices): the same USD, not none.
    code, again = _cli(
        ["--from-results", str(record), "--output-directory", str(tmp_path / "again")]
    )
    assert code == 0 and _usd(again) == _usd(out)
    assert again["comparison"]["cost"]["prices"] == out["comparison"]["cost"]["prices"]
    # Other prices in the config: they price it, with a warning.
    other = Config()
    other.models.prices = {
        "m-a": ModelPrice(input_per_million_tokens=1.0, output_per_million_tokens=5.0)
    }
    with caplog.at_level("WARNING"):
        code, moved = _cli(
            ["--from-results", str(record), "--output-directory", str(tmp_path / "o")],
            other,
        )
    assert code == 0 and _usd(moved) != _usd(out)
    assert "differs from the prices the record's comparison used" in caplog.text


def test_a_gzipped_record_reads_like_a_plain_one(tmp_path: Path) -> None:
    plain = load_saved_runs([_record(tmp_path / "plain")])
    packed = _record(tmp_path / "packed")
    for path in packed.glob("evaluation_results_*.json"):
        path.with_name(path.name + ".gz").write_bytes(gzip.compress(path.read_bytes()))
        path.unlink()
    runs = load_saved_runs([packed])
    assert [r.path.name for r in runs] == [p.path.name + ".gz" for p in plain]
    assert [r.results for r in runs] == [p.results for p in plain]
    assert [r.reports for r in runs] == [p.reports for p in plain]
    # A run kept in both forms is read once.
    for path in (tmp_path / "plain").glob("evaluation_results_*.json"):
        path.with_name(path.name + ".gz").write_bytes(gzip.compress(path.read_bytes()))
    assert len(load_saved_runs([tmp_path / "plain"])) == len(plain)
    json.dumps([r.stamp for r in runs])
