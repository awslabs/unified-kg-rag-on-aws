# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""OpenTelemetry GenAI semantic-convention names and the embedding-call span.

The attribute names every model adapter, the LangChain callback and the
export-time vendor mapping share, so a renamed convention changes in one
place. Dependency-free (only the ``shared.observability`` facade): importing it
loads neither OpenTelemetry nor LangChain.
"""

from __future__ import annotations

from contextlib import AbstractContextManager

from unified_kg_rag.shared import observability
from unified_kg_rag.shared.observability import SpanHandle

GEN_AI_CONVERSATION_ID = "gen_ai.conversation.id"
GEN_AI_OPERATION_NAME = "gen_ai.operation.name"
GEN_AI_PROVIDER_NAME = "gen_ai.provider.name"
GEN_AI_REQUEST_MODEL = "gen_ai.request.model"
GEN_AI_REQUEST_MAX_TOKENS = "gen_ai.request.max_tokens"
GEN_AI_REQUEST_TEMPERATURE = "gen_ai.request.temperature"
GEN_AI_RESPONSE_MODEL = "gen_ai.response.model"
GEN_AI_RESPONSE_FINISH_REASONS = "gen_ai.response.finish_reasons"
GEN_AI_USAGE_INPUT_TOKENS = "gen_ai.usage.input_tokens"
GEN_AI_USAGE_OUTPUT_TOKENS = "gen_ai.usage.output_tokens"
GEN_AI_USAGE_CACHE_READ_INPUT_TOKENS = "gen_ai.usage.cache_read.input_tokens"
GEN_AI_USAGE_CACHE_CREATION_INPUT_TOKENS = "gen_ai.usage.cache_creation.input_tokens"
GEN_AI_USAGE_REASONING_OUTPUT_TOKENS = "gen_ai.usage.reasoning.output_tokens"
GEN_AI_INPUT_MESSAGES = "gen_ai.input.messages"
GEN_AI_OUTPUT_MESSAGES = "gen_ai.output.messages"
# A retrieval a framework runs (semantic-conventions-genai v0.1.0, retrieval
# span; Development): the operation value, how many documents it asked for,
# and (opt-in, content) the documents it returned as JSON [{id, score}].
GEN_AI_OPERATION_RETRIEVAL = "retrieval"
GEN_AI_RETRIEVAL_TOP_K = "gen_ai.retrieval.top_k"
GEN_AI_RETRIEVAL_DOCUMENTS = "gen_ai.retrieval.documents"

PROVIDER_AWS_BEDROCK = "aws.bedrock"
# Bedrock Guardrails: whether a guardrail acted on a model call or a screened
# text, and (on a screening span) which guardrail, text side, action and
# policies.
GUARDRAIL_INTERVENED = "aws.bedrock.guardrail.intervened"
GUARDRAIL_ID = "aws.bedrock.guardrail.id"
GUARDRAIL_SOURCE = "aws.bedrock.guardrail.source"
GUARDRAIL_ACTION = "aws.bedrock.guardrail.action"
GUARDRAIL_POLICIES = "aws.bedrock.guardrail.policies"
# Contextual grounding check on an answer: whether it ran, which checks
# failed, and the scores (0-1; the guardrail blocks below its thresholds).
GUARDRAIL_GROUNDING_CHECKED = "aws.bedrock.guardrail.grounding.checked"
GUARDRAIL_GROUNDING_FAILED = "aws.bedrock.guardrail.grounding.failed"
GUARDRAIL_GROUNDING_SCORE = "aws.bedrock.guardrail.grounding.score"
GUARDRAIL_RELEVANCE_SCORE = "aws.bedrock.guardrail.relevance.score"
# General OpenTelemetry convention for the class of a failure.
ERROR_TYPE = "error.type"
# A span its query's reader stopped (a client that left, the console's Stop
# or a closed page: shared.query_stop.reader_stopped), which ends with no
# error status; a process stopping (Ctrl-C, SIGTERM) or a deadline keeps it.
STOPPED = "kg_rag.stopped"


def embedding_span(
    provider_name: str, model_id: str, *, texts: int, characters: int
) -> AbstractContextManager[SpanHandle]:
    """One GenAI ``embeddings`` client span (counts only, no text content)."""
    return observability.span(
        f"embeddings {model_id}",
        {
            GEN_AI_OPERATION_NAME: "embeddings",
            GEN_AI_PROVIDER_NAME: provider_name,
            GEN_AI_REQUEST_MODEL: model_id,
        },
        kind="client",
        texts=texts,
        characters=characters,
    )
