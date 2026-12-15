# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Pack one evidence run as a release asset (``<name>.tar.gz``).

The maintainer uploads the archive to a GitHub release and names it in the
``Record:`` line of the evidence section it backs
(docs/concepts/defaults-and-evidence.md); this script uploads nothing.

Usage:
    uv run python scripts/pack_evidence_record.py RUN_DIR [RUN_DIR ...] \\
        --name evidence-2026-12-04-ppr-local --output-directory dist/
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("paths", type=Path, nargs="+", metavar="RUN_DIR")
    parser.add_argument("--name", required=True, help="the asset's base name")
    parser.add_argument("--output-directory", type=Path, default=Path("dist"))
    args = parser.parse_args(argv)
    from unified_kg_rag.evaluation.evidence_record import pack_record
    from unified_kg_rag.shared import EvaluationException

    try:
        target = pack_record(args.paths, args.output_directory, args.name)
    except EvaluationException as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    print(f"wrote {target} ({target.stat().st_size:,} bytes)")
    print(f"Record: {target.name}")
    print(f"Upload (maintainer): gh release upload <tag> {target}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
