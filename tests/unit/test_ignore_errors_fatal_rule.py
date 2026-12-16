# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""One fatal rule for every query step under ``processing.ignore_errors``.

The chain's routing, follow-up rewrite, query-processing and
context-optimization fallbacks re-raised only a model server that could not
be reached, while the strategies re-raised every fatal error
(``is_fatal_retrieval_error``): a router or rewrite model the provider
denies answered, degraded, on every query. Both now go through
``absorb_or_raise`` and one predicate (synthetic errors, fake models only).
"""

from __future__ import annotations

import itertools
import logging
from typing import Any

import botocore.exceptions as boto_exc
import httpx
import pytest
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage

import unified_kg_rag.adapters.search_strategies  # noqa: F401 (registers strategies)
from tests.unit.test_observability import (
    _FakeMemoryManager,
    _FakeModelFactory,
    _FakeRetriever,
)
from unified_kg_rag.adapters.llm.reachability import is_unreachable_error
from unified_kg_rag.adapters.retrieval.base import absorb_or_raise, degradation_scope
from unified_kg_rag.adapters.store_errors import is_fatal_retrieval_error
from unified_kg_rag.application.retrieval.rag_chain import GraphRAGChain, RAGInput
from unified_kg_rag.domain.models import Config, RetrieverRole, SearchStrategy
from unified_kg_rag.shared.exceptions import (
    EmbeddingModelError,
    IndexNotFoundError,
    InvalidFilterError,
    LanguageModelError,
    ModelConfigurationError,
    ModelUnreachableError,
    QueryTimeoutError,
    StoreAccessDeniedError,
    StoreConnectionError,
)

pytestmark = pytest.mark.unit

_LOG = logging.getLogger(__name__)


def _client_error(code: str, status: int) -> boto_exc.ClientError:
    return boto_exc.ClientError(
        {
            "Error": {"Code": code, "Message": "synthetic"},
            "ResponseMetadata": {"HTTPStatusCode": status},
        },
        "Converse",
    )


def _raised_from(inner: BaseException) -> LanguageModelError:
    try:
        try:
            raise inner
        except Exception as e:
            raise LanguageModelError("wrapped") from e
    except LanguageModelError as e:
        return e


# Each error and whether it must fail the query: the design table of
# docs/design/aws-integration.md section 8.1.
_ERRORS: dict[str, tuple[BaseException, bool]] = {
    "model-configuration": (ModelConfigurationError("bad model id"), True),
    "model-unreachable": (ModelUnreachableError("down"), True),
    "httpx-connect": (httpx.ConnectError("refused"), True),
    "bedrock-access-denied": (_client_error("AccessDeniedException", 403), True),
    "bedrock-not-found": (_client_error("ResourceNotFoundException", 404), True),
    "bedrock-validation": (_client_error("ValidationException", 400), True),
    "bedrock-throttling": (_client_error("ThrottlingException", 429), False),
    "no-credentials": (boto_exc.NoCredentialsError(), True),
    "embedding": (EmbeddingModelError("embed 500"), True),
    "store-connection": (StoreConnectionError("store down"), True),
    "store-access-denied": (StoreAccessDeniedError("403"), True),
    "index-not-found": (IndexNotFoundError("none"), True),
    "invalid-filter": (InvalidFilterError("bad key"), True),
    "model-500": (LanguageModelError("500"), False),
    "model-raised-from-connect": (_raised_from(httpx.ConnectError("refused")), True),
    "query-timeout": (QueryTimeoutError("deadline", timeout_seconds=1.0), False),
}


@pytest.mark.parametrize("name", list(_ERRORS))
def test_one_rule_decides_whether_a_step_is_absorbed(name: str) -> None:
    error, fatal = _ERRORS[name]
    assert is_fatal_retrieval_error(error) is fatal
    # Nothing the chain steps re-raised before is absorbed now.
    assert not is_unreachable_error(error) or is_fatal_retrieval_error(error)
    with degradation_scope() as ledger:
        if fatal:
            with pytest.raises(type(error)):
                absorb_or_raise(
                    error, "routing", "r", absorb=True, log=_LOG, message="%s"
                )
        else:
            absorb_or_raise(error, "routing", "r", absorb=True, log=_LOG, message="%s")
        # Without ignore_errors every error raises.
        with pytest.raises(type(error)):
            absorb_or_raise(error, "routing", "r", absorb=False, log=_LOG, message="%s")
    assert [e.step for e in ledger.entries] == ([] if fatal else ["routing"])


_DENIED = _client_error("AccessDeniedException", 403)


class _Denied(GenericFakeChatModel):
    error: Any = None

    async def _agenerate(self, *args: Any, **kwargs: Any) -> Any:
        raise self.error

    def _generate(self, *args: Any, **kwargs: Any) -> Any:
        raise self.error


class _Factory(_FakeModelFactory):
    def __init__(self, error: BaseException) -> None:
        self.error = error

    def get_model(self, model_id: Any, **kwargs: Any) -> Any:
        if str(model_id) == "denied-model":
            return _Denied(
                messages=itertools.repeat(AIMessage(content="")), error=self.error
            )
        return super().get_model(model_id, **kwargs)


def _chain(role: str, error: BaseException) -> GraphRAGChain:
    config = Config()
    config.providers.rerank.kind = "none"
    config.processing.ignore_errors = True
    setattr(config.models.roles, role, "denied-model")
    config.search.auto_routable_strategies = [
        SearchStrategy.SIMPLE,
        SearchStrategy.NAIVE,
    ]
    chain = GraphRAGChain(
        config=config,
        model_factory=_Factory(error),
        memory_manager=_FakeMemoryManager(),  # type: ignore[arg-type]
        retriever_builders={
            RetrieverRole.DOCUMENT: _FakeRetriever,  # type: ignore[dict-item]
            RetrieverRole.GRAPH: _FakeRetriever,  # type: ignore[dict-item]
        },
    )
    chain.token_manager.count_tokens = lambda text: len((text or "").split())
    return chain


_ROUTED = RAGInput(
    query="What does Vendor supply?",
    search_strategy=SearchStrategy.AUTO,
    enable_query_processing=False,
)
_FOLLOW_UP = RAGInput(
    query="And its price?",
    search_strategy=SearchStrategy.SIMPLE,
    enable_query_processing=False,
    history=[
        {"role": "user", "content": "What does Vendor supply?"},
        {"role": "assistant", "content": "Parts."},
    ],
)
_STEPS = [
    pytest.param("strategy_selection", _ROUTED, "routing", id="routing"),
    pytest.param("query_rewrite", _FOLLOW_UP, "follow_up_rewrite", id="rewrite"),
]


@pytest.mark.parametrize(("role", "query", "step"), _STEPS)
async def test_a_denied_model_fails_the_query_under_ignore_errors(
    role: str, query: RAGInput, step: str
) -> None:
    # Was answered, degraded [step, failure], on every query. Now it fails
    # as the same error in a strategy step does: the error answer under
    # ignore_errors, raised without it.
    chain = _chain(role, _DENIED)
    try:
        output = await chain.ainvoke(query)
        chain.ignore_errors = False
        with pytest.raises(boto_exc.ClientError):
            await chain.ainvoke(query)
    finally:
        await chain.aclose()
    assert output.metadata["error"] is True
    assert output.metadata["error_type"] == "ClientError"
    assert output.search_results.search_strategy == "error"
    assert step not in [d["step"] for d in output.metadata.get("degraded") or []]


@pytest.mark.parametrize(("role", "query", "step"), _STEPS)
async def test_a_failed_call_is_still_absorbed_under_ignore_errors(
    role: str, query: RAGInput, step: str
) -> None:
    chain = _chain(role, LanguageModelError("one failed call"))
    try:
        output = await chain.ainvoke(query)
    finally:
        await chain.aclose()
    assert not output.metadata.get("error")
    assert [d["step"] for d in output.metadata["degraded"]] == [step]


async def test_a_fatal_context_optimization_error_fails_the_query() -> None:
    chain = _chain("strategy_selection", _DENIED)

    def failing(_state: dict[str, Any]) -> Any:
        raise StoreAccessDeniedError("denied")

    chain._optimize_context = failing  # type: ignore[method-assign]
    query = RAGInput(
        query="What does Vendor supply?",
        search_strategy=SearchStrategy.SIMPLE,
        enable_query_processing=False,
    )
    try:
        output = await chain.ainvoke(query)
    finally:
        await chain.aclose()
    # Was answered without context, degraded [context_optimization].
    assert output.metadata["error"] is True
    assert output.metadata["error_type"] == "StoreAccessDeniedError"
