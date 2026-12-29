# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""A pipeline and a loading stage without their stores, models and files, for
the tests of one method. They hold what ``__init__`` sets for a run without a
registry, seed graphs or anyone to ask; a test sets the rest it needs."""

from __future__ import annotations

from typing import Any

from unified_kg_rag.application.ingestion.pipeline import DataIngestionPipeline
from unified_kg_rag.application.ingestion.pipeline_stages import DocumentLoadingStage


def bare_pipeline() -> Any:
    pipeline = object.__new__(DataIngestionPipeline)
    pipeline.seed_conversions = ()
    pipeline._confirm = pipeline._confirm_deletions = None
    pipeline._doc_status = None
    pipeline.s3_cache_manager = None
    pipeline.llm_response_cache = None
    return pipeline


def bare_loading_stage() -> Any:
    stage = object.__new__(DocumentLoadingStage)
    stage.seed_conversions = ()
    stage.confirm = stage.confirm_deletions = None
    stage.rebuild_for_artifacts = None
    stage.deletions = None
    return stage
