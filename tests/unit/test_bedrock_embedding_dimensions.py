# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""The output dimension a Bedrock embedding request asks for (AWS-free).

Each model with a choice of dimensions reads it under its provider's key:
Titan Embed V2 ``dimensions``, Cohere Embed v4 ``output_dimension`` (which
refuses Titan's key as a malformed request). The request bodies are read
from a real ``bedrock-runtime`` client whose ``InvokeModel`` a botocore
``Stubber`` answers.
"""

from __future__ import annotations

import io
import json
from typing import Any

import boto3
import pytest
from botocore.response import StreamingBody
from botocore.stub import Stubber

from unified_kg_rag.adapters.aws import bedrock_models
from unified_kg_rag.adapters.aws.bedrock import BedrockEmbeddingModelFactory
from unified_kg_rag.adapters.storage.embedding_settings import (
    resolve_embedding_dimension,
)
from unified_kg_rag.domain.models import Config, EmbeddingModelId
from unified_kg_rag.shared import EmbeddingModelError

pytestmark = pytest.mark.unit

# On-demand there: no inference-profile lookup.
REGION = "us-east-1"


class _Session:
    profile_name = "default"

    def __init__(self) -> None:
        self._session = boto3.Session(
            aws_access_key_id="testing",
            aws_secret_access_key="testing",
            region_name=REGION,
        )

    def client(self, service_name: str, **kwargs: Any) -> Any:
        return self._session.client(service_name, **kwargs)

    def get_credentials(self) -> Any:
        return None


def _config(model_id: EmbeddingModelId, dimension: int | None = None) -> Config:
    return Config(
        models={"embedding": {"model_id": model_id.value, "dimension": dimension}}
    )


def _factory(config: Config) -> BedrockEmbeddingModelFactory:
    return BedrockEmbeddingModelFactory(
        config,
        boto_session=_Session(),  # type: ignore[arg-type]
        region_name=REGION,
    )


def _sent_body(model_id: EmbeddingModelId, dimension: int) -> dict[str, Any]:
    """The body of one embed request of ``model_id`` at ``dimension``."""
    model = _factory(_config(model_id, dimension)).get_model(
        model_id, dimensions=dimension
    )
    bodies: list[dict[str, Any]] = []
    model.client.meta.events.register(
        "before-parameter-build.bedrock-runtime.InvokeModel",
        lambda params, **_: bodies.append(json.loads(params["body"])),
    )
    vector = [0.0] * dimension
    reply = (
        {"embeddings": {"float": [vector]}, "response_type": "embeddings_by_type"}
        if model_id.value.startswith("cohere.")
        else {"embedding": vector, "inputTextTokenCount": 1}
    )
    data = json.dumps(reply).encode()
    with Stubber(model.client) as stubber:
        stubber.add_response(
            "invoke_model",
            {
                "body": StreamingBody(io.BytesIO(data), len(data)),
                "contentType": "application/json",
            },
        )
        assert len(model.embed_query("Vendor ships parts to Buyer.")) == dimension
    (body,) = bodies
    return body


@pytest.mark.parametrize("dimension", [256, 1024, 1536])
def test_embed_v4_asks_for_its_dimension_under_cohere_s_key(dimension: int) -> None:
    # av1 L8-1: the request carried no dimension (Bedrock's default, 1536,
    # came back against a 1024 record), and Titan's key is refused.
    body = _sent_body(EmbeddingModelId.EMBED_V4, dimension)
    assert body["output_dimension"] == dimension
    assert "dimensions" not in body


def test_titan_v2_keeps_its_own_key() -> None:
    body = _sent_body(EmbeddingModelId.TITAN_EMBED_V2, 512)
    assert body["dimensions"] == 512
    assert "output_dimension" not in body


def test_embed_v4_unset_uses_the_model_s_default() -> None:
    config = _config(EmbeddingModelId.EMBED_V4)
    assert resolve_embedding_dimension(_factory(config), config) == 1536
    configured = _config(EmbeddingModelId.EMBED_V4, 1024)
    assert resolve_embedding_dimension(_factory(configured), configured) == 1024


def test_embed_v4_refuses_a_dimension_it_does_not_offer() -> None:
    with pytest.raises(EmbeddingModelError, match="768"):
        _factory(Config()).get_model(EmbeddingModelId.EMBED_V4, dimensions=768)


def test_every_model_with_a_choice_of_dimensions_names_its_request_key() -> None:
    for model_id in EmbeddingModelId:
        info = bedrock_models.get_embedding_model_info(model_id.value)
        assert info is not None, model_id
        several = isinstance(info.dimensions, list) and len(info.dimensions) > 1
        named = bedrock_models.embedding_dimension_parameter(model_id) is not None
        assert several == named, model_id
