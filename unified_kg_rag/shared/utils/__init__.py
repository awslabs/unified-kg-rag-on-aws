# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
from .common import (
    EMBEDDING_FIELD_SUFFIX,
    ERRORS_SHOWN,
    NAMES_SHOWN,
    clean_display_name,
    clip,
    compute_hash,
    default_max_workers,
    ensure_list,
    entity_key,
    error_digest,
    error_locator,
    error_name,
    first_names,
    generate_stable_id,
    id_content,
    interleave,
    lone_surrogate,
    match_fold,
    normalize_name,
    parse_llm_flag,
    parse_llm_score,
    reject_lone_surrogates,
    safe_float_parse,
    safe_url,
    search_text,
    strip_embedding_fields,
    strip_invisible,
    strip_trailing_punctuation,
    text_digest,
)
from .concurrency import ContextThreadPoolExecutor
from .event_loop import configure_event_loop
from .model_output import named_choice, parse_model_object, strip_leading_reasoning

# NOTE: the shared kernel imports no other layer, and this package root
# re-exports only dependency-light helpers because the domain layer imports
# it. The LangChain-coupled helpers (`BatchProcessor`, `RobustXMLOutputParser`)
# live in `unified_kg_rag.adapters.llm.langchain`, the stage cache keys and
# document identity in `unified_kg_rag.domain.ingestion`, the rich console
# helpers in `unified_kg_rag.application.cli.display`.

__all__ = [
    "EMBEDDING_FIELD_SUFFIX",
    "ERRORS_SHOWN",
    "NAMES_SHOWN",
    "ContextThreadPoolExecutor",
    "clean_display_name",
    "clip",
    "compute_hash",
    "configure_event_loop",
    "default_max_workers",
    "ensure_list",
    "entity_key",
    "error_digest",
    "error_locator",
    "error_name",
    "first_names",
    "generate_stable_id",
    "id_content",
    "interleave",
    "lone_surrogate",
    "match_fold",
    "named_choice",
    "normalize_name",
    "parse_llm_flag",
    "parse_llm_score",
    "parse_model_object",
    "reject_lone_surrogates",
    "safe_float_parse",
    "safe_url",
    "strip_embedding_fields",
    "search_text",
    "strip_invisible",
    "strip_leading_reasoning",
    "strip_trailing_punctuation",
    "text_digest",
]
