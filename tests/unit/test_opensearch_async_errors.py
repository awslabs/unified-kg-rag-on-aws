# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""The errors of the async OpenSearch reads the query path makes (AWS-free).

``aindex_exists``, ``aget_mappings``, ``aget_index_settings`` and
``asearch`` run under ``_handle_async_opensearch_errors``: a denial names
what to grant (a 403 on the index-existence read said only
``status=403, error=``), and a missing index or a typed store error the
call raised propagates as it is (answering ``None`` instead
passed every test). The async client is a stub raising what opensearch-py
raises.
"""

from __future__ import annotations

import asyncio
from typing import Any
from unittest.mock import MagicMock

import pytest
from opensearchpy.exceptions import AuthorizationException, NotFoundError

from unified_kg_rag.adapters.aws.opensearch import OpenSearchClient
from unified_kg_rag.domain.models import Config
from unified_kg_rag.shared.exceptions import (
    NamespaceLeaseError,
    StoreAccessDeniedError,
    StoreTimeoutError,
)

pytestmark = pytest.mark.unit

INDEX = "graphrag-text-units-synthetic"


def _client(raises: BaseException) -> OpenSearchClient:
    """An ``OpenSearchClient`` whose async client raises ``raises`` on
    every read, bound to the running loop."""

    async def fail(*_args: Any, **_kwargs: Any) -> Any:
        raise raises

    async_client = MagicMock()
    async_client.indices.exists = fail
    async_client.indices.get_mapping = fail
    async_client.indices.get_settings = fail
    async_client.search = fail
    client = OpenSearchClient.__new__(OpenSearchClient)
    client._closed, client._bound_loop = False, None
    client.config = Config()
    client._client = None
    client._async_client = async_client
    loop = asyncio.get_running_loop()
    client._bound_loop_id = id(loop)
    client._bound_loop = loop
    return client


def _reads(client: OpenSearchClient) -> list[Any]:
    return [
        lambda: client.aindex_exists(INDEX),
        lambda: client.aget_mappings(INDEX),
        lambda: client.aget_index_settings(INDEX),
        lambda: client.asearch(index=INDEX, body={}),
    ]


async def test_a_denied_index_read_names_what_to_grant() -> None:
    denied = AuthorizationException(403, "security_exception", None)
    with pytest.raises(StoreAccessDeniedError) as raised:
        await _client(denied).aindex_exists(INDEX)
    message = str(raised.value)
    assert "status=403" in message and INDEX in message
    assert "OpenSearch denied the request" in message
    assert "indices:admin/get" in message and "indices:data/read/search" in message


@pytest.mark.parametrize(
    "error",
    [
        NotFoundError(404, "index_not_found_exception", None),
        StoreTimeoutError("OpenSearch did not answer"),
        NamespaceLeaseError("the namespace's lease moved on"),
    ],
    ids=["not-found", "store-timeout", "fenced"],
)
async def test_a_read_s_own_error_propagates_unchanged(error: BaseException) -> None:
    client = _client(error)
    for read in _reads(client):
        with pytest.raises(type(error)) as raised:
            await read()
        assert raised.value is error


async def test_a_search_takes_no_answer_from_part_of_the_shards() -> None:
    # Unless told not to, OpenSearch answers 200 from the shards that are left:
    # a question was answered from a part of the index, and nothing said so.
    asked: list[dict[str, Any]] = []

    async def answer(**kwargs: Any) -> dict[str, Any]:
        asked.append(kwargs)
        return {}

    client = _client(RuntimeError())
    client._async_client.search = answer
    client._client = MagicMock()
    client._client.search = lambda **kwargs: asked.append(kwargs) or {}
    await client.asearch(index=INDEX, body={})
    client.search(index=INDEX, body={})
    assert [kwargs["allow_partial_search_results"] for kwargs in asked] == [False] * 2
