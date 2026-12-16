# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""An evidence record as one release asset (maintainer decision E10).

The numbers of ``docs/concepts/defaults-and-evidence.md`` come from
``run-eval`` comparisons; a kept record lets anyone rebuild them with
``run-eval --from-results`` and no config (its comparison's prices price
it). :func:`pack_record` writes the saved runs and the comparison of one
evidence run as ``<name>.tar.gz``, the form the maintainer uploads to a
GitHub release, with a ``record.json`` index (each file's SHA-256, the
package version and commit the runs record, the dataset's content hash
and the command that rebuilds the comparison). It refuses a run whose
dataset is not a public benchmark the package prepares (MuSiQue, or the
synthetic structural set): a record holds the answers and the contexts
they read, which must not come from a private corpus. Nothing is uploaded.
"""

from __future__ import annotations

import hashlib
import io
import json
import tarfile
from collections.abc import Iterable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from unified_kg_rag import __version__
from unified_kg_rag.shared import EvaluationException
from unified_kg_rag.shared.utils.files import atomic_open

from .benchmarks import musique, structural
from .saved_results import load_saved_runs, run_files, saved_comparison_files

__all__ = ["PUBLIC_BENCHMARKS", "pack_record"]

# The benchmark labels (``metadata.benchmark``) of the public datasets the
# package prepares: MuSiQue (CC BY 4.0) and the generated structural set.
# prepare-benchmark assertions writes questions about the user's own corpus.
PUBLIC_BENCHMARKS = frozenset(
    {
        musique.BENCHMARK_NAME,
        musique.FULL_ANSWERABLE,
        musique.FULL_UNANSWERABLE,
        structural.BENCHMARK_NAME,
    }
)


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _check_public(manifest: dict[str, Any] | None, where: str) -> dict[str, Any]:
    dataset = (manifest or {}).get("dataset") or {}
    labels = dataset.get("benchmarks") or {}
    total = dataset.get("num_queries")
    if not labels or set(labels) - PUBLIC_BENCHMARKS or sum(labels.values()) != total:
        raise EvaluationException(
            f"{where}: its dataset is not a public benchmark the package "
            f"prepares (dataset.benchmarks {labels or 'none'} of {total} "
            f"queries; public: {', '.join(sorted(PUBLIC_BENCHMARKS))}): a "
            "record holds the answers and their contexts"
        )
    return dataset


def pack_record(paths: Iterable[Path], output_directory: Path, name: str) -> Path:
    """Write the saved runs under ``paths`` and their comparison as
    ``output_directory/<name>.tar.gz`` (members under ``<name>/``, the
    run files plain JSON, the archive compressed) with ``record.json``;
    returns the archive's path.

    Raises:
        EvaluationException: No saved run or no comparison is there, or a
            run's dataset is not a public benchmark (:data:`PUBLIC_BENCHMARKS`).
    """
    paths = list(paths)
    runs = load_saved_runs(paths)
    comparisons = saved_comparison_files(paths)
    if not comparisons:
        raise EvaluationException(
            "no evaluation_comparison_*.json beside the runs: a record is "
            "rebuilt and checked against its comparison"
        )
    files: list[Path] = []
    datasets = set()
    shas = set()
    for run in runs:
        dataset = _check_public(run.manifest, run.path.name)
        datasets.add(dataset.get("content_sha256"))
        shas.add((run.manifest or {}).get("git_sha"))
        files.extend(p for p in run_files(run.path).values() if p.is_file())
    files.extend(comparisons)
    index: dict[str, Any] = {
        "name": name,
        "created_at": datetime.now(UTC).isoformat(),
        "packed_by": __version__,
        "package_versions": sorted(
            {str((r.manifest or {}).get("package_version")) for r in runs}
        ),
        "git_shas": sorted(s for s in shas if s),
        "dataset_content_sha256": sorted(d for d in datasets if d),
        "runs": len(runs),
        "rebuild": f"run-eval --from-results {name} --output-directory rebuilt",
        "files": {},
    }
    output_directory.mkdir(parents=True, exist_ok=True)
    target = output_directory / f"{name}.tar.gz"
    with (
        atomic_open(target, "wb", encoding=None) as handle,
        tarfile.open(fileobj=handle, mode="w:gz") as archive,
    ):
        for path in sorted(dict.fromkeys(files)):
            data = path.read_bytes()
            index["files"][path.name] = _sha256(data)
            info = tarfile.TarInfo(f"{name}/{path.name}")
            info.size = len(data)
            archive.addfile(info, io.BytesIO(data))
        record = json.dumps(index, indent=2, sort_keys=True).encode("utf-8")
        info = tarfile.TarInfo(f"{name}/record.json")
        info.size = len(record)
        archive.addfile(info, io.BytesIO(record))
    return target
