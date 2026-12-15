# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Saved ``run-eval`` answers as an Amazon Bedrock Evaluations dataset.

``run-eval --from-results ... --export bedrock-rag`` writes each saved run
as the JSON Lines dataset of a retrieve-and-generate RAG evaluation job
that brings its own inference responses (BYOI): one record per answered
question, its ``conversationTurns`` holding the question (``prompt``), the
gold answer (``referenceResponses``, when the item has one) and the
answer with the passages it read (``output``: ``text``,
``modelIdentifier``, ``knowledgeBaseIdentifier``,
``retrievedPassages.retrievalResults``). The format is the one the Amazon
Bedrock user guide documents for "bring your own inference response"
retrieve-and-generate jobs; a job evaluates one file.
"""

from __future__ import annotations

import json
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from unified_kg_rag.domain.models import EvaluationResult
from unified_kg_rag.shared.utils.files import atomic_write_text

__all__ = ["BEDROCK_RAG", "bedrock_rag_records", "write_bedrock_rag"]

BEDROCK_RAG = "bedrock-rag"
# The knowledge base an exported record names: the package and the run's
# strategy label (a customer-defined string in the job's format).
_KNOWLEDGE_BASE_PREFIX = "unified-kg-rag:"
# A passage's name: its source ids, cut to this many characters (the length
# the Bedrock retrieval result names are shown at; no limit is documented).
_NAME_CHARS = 256


def _text(value: str) -> dict[str, Any]:
    return {"content": [{"text": value}]}


def bedrock_rag_records(
    results: Iterable[EvaluationResult], *, strategy: str, model: str | None
) -> tuple[list[dict[str, Any]], int]:
    """The dataset records of ``results`` (one run of ``strategy``, answered
    by ``model``) and how many results it skipped: a failed or empty answer
    is no inference response."""
    records: list[dict[str, Any]] = []
    skipped = 0
    for result in results:
        if result.error or not result.generated_answer:
            skipped += 1
            continue
        ids_of, types_of = result.retrieved_source_ids, result.retrieved_source_types
        passages = []
        for index, text in enumerate(result.retrieved_contexts):
            ids = ids_of[index] if index < len(ids_of) else []
            passage: dict[str, Any] = {
                "name": (",".join(ids) if ids else f"context {index}")[:_NAME_CHARS],
                "content": {"text": text},
            }
            if index < len(types_of):
                passage["metadata"] = {"source_type": str(types_of[index])}
            passages.append(passage)
        output: dict[str, Any] = {
            "text": result.generated_answer,
            "knowledgeBaseIdentifier": f"{_KNOWLEDGE_BASE_PREFIX}{strategy}",
            "retrievedPassages": {"retrievalResults": passages},
        }
        if model:
            output["modelIdentifier"] = model
        turn: dict[str, Any] = {"prompt": _text(result.question), "output": output}
        if result.ground_truth:
            turn["referenceResponses"] = [_text(result.ground_truth)]
        records.append({"conversationTurns": [turn]})
    return records, skipped


def write_bedrock_rag(path: Path, records: list[dict[str, Any]]) -> Path:
    """Write ``records`` to ``path`` as JSON Lines; returns ``path``."""
    path.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_text(
        path, "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records)
    )
    return path
