# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""LLM usage records (what ``shared.usage`` scopes count)."""

from pydantic import BaseModel, Field


class LLMUsageCounts(BaseModel):
    llm_calls: int = Field(
        default=0,
        description="Model calls made: those that returned and those cancelled in flight.",
    )
    input_tokens: int = Field(
        default=0,
        description=(
            "Input tokens the calls reported, prompt-cache reads and writes "
            "included; a cancelled call's are estimated from its prompt."
        ),
    )
    output_tokens: int = Field(
        default=0,
        description="Output tokens they reported (none for a cancelled call).",
    )
    cache_read_input_tokens: int = Field(
        default=0,
        description=(
            "Of input_tokens, those read from the provider's prompt cache "
            "(Bedrock cacheReadInputTokens), billed at a lower rate."
        ),
    )
    cache_write_input_tokens: int = Field(
        default=0,
        description=(
            "Of input_tokens, those written to the provider's prompt cache "
            "(Bedrock cacheWriteInputTokens), billed at a higher rate."
        ),
    )
    cache_write_1h_input_tokens: int = Field(
        default=0,
        description=(
            "Of cache_write_input_tokens, those written to the 1-hour cache "
            "(Bedrock cacheDetails ttl 1h; aws.bedrock.query_prompt_cache_ttl), "
            "billed at a higher rate than a 5-minute write."
        ),
    )
    request_retries: int = Field(
        default=0,
        description=(
            "Requests the SDK resent within the calls (botocore's "
            "ResponseMetadata.RetryAttempts, failed calls included): each "
            "call counts once in llm_calls however many requests it took. A "
            "resent throttled request is not a Bedrock invocation; one "
            "resent after a read timeout or a server error is, and may be "
            "billed."
        ),
    )
    sent_requests: int = Field(
        default=0,
        description=(
            "Requests sent to the model provider, each attempt once (a call "
            "the SDK resent inside counts each request): by every Bedrock "
            "runtime client (the language, embedding and rerank models') "
            "and every Ollama or OpenAI-compatible model client (the "
            "language and embedding models'). The denominator of "
            "throttled_requests."
        ),
    )
    throttled_requests: int = Field(
        default=0,
        description=(
            "Of sent_requests, those the provider throttled (HTTP 429, "
            "Bedrock ThrottlingException): those the SDK resent inside a "
            "call (also in request_retries) and the last attempt of a call "
            "that failed on it; a model server's HTTP 429 alike."
        ),
    )
    failed_calls: int = Field(
        default=0,
        description=(
            "Calls that ended in an error before their response started and "
            "reported no usage; not in llm_calls (one that failed once its "
            "response had started streaming is an estimated call). A "
            "request Bedrock accepted and then failed still "
            "counts as an invocation in CloudWatch."
        ),
    )
    cache_hits: int = Field(
        default=0,
        description=(
            "Responses the ingestion LLM response cache served instead of a "
            "call (no tokens spent)."
        ),
    )
    estimated_calls: int = Field(
        default=0,
        description=(
            "Of llm_calls, those that had reported no usage when this was "
            "read: still running in the background (an auto query's unread "
            "speculative extraction), cancelled in flight (a query "
            "deadline) or failed once its response had started streaming. "
            "The request was sent, so it is billed; their input "
            "tokens are estimated from the prompt and their output tokens 0 "
            "(a failed stream's from the text it sent)."
        ),
    )

    rerank_calls: int = Field(
        default=0,
        description=(
            "Rerank requests that returned (search.reranking); not in "
            "llm_calls, under the rerank role and the rerank model id."
        ),
    )
    rerank_search_units: int = Field(
        default=0,
        description=(
            "The rerank requests' search units, one per 100 documents a "
            "request ranks (Amazon Bedrock bills rerank per thousand); a "
            "lower bound where a document is longer than the model reads as "
            "one."
        ),
    )

    embedding_calls: int = Field(
        default=0,
        description=(
            "Embedding requests that returned (the query's, the index's, the "
            "evaluation's); not in llm_calls, under the embedding role and "
            "the embedding model id. One per request the adapter sends: a "
            "batch the provider client splits counts once."
        ),
    )
    embedding_input_tokens: int = Field(
        default=0,
        description=(
            "The embedding requests' input tokens: as the provider reported "
            "them (Bedrock Titan's inputTextTokenCount), else estimated from "
            "the texts (embedding_estimated_calls); not in input_tokens."
        ),
    )
    embedding_estimated_calls: int = Field(
        default=0,
        description=(
            "Of embedding_calls, those whose tokens were estimated (the "
            "provider reported none: Bedrock Cohere, Ollama, an "
            "OpenAI-compatible server)."
        ),
    )

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens


class LLMUsage(LLMUsageCounts):
    """The model calls of one query, stage or run, with their breakdowns."""

    by_role: dict[str, LLMUsageCounts] = Field(
        default_factory=dict,
        description=(
            "Per model role (the purpose the model was built for: query, "
            "ingestion, evaluation; rerank for the reranker, embedding for "
            "the embedding model)."
        ),
    )
    by_model: dict[str, LLMUsageCounts] = Field(
        default_factory=dict,
        description="Per model id (as the model factory resolved it).",
    )
