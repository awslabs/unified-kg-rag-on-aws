# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Per-role provider selection (``backend`` / ``providers`` config sections).

Each role — language model, embedding model, reranker, graph store, vector
store, document-status registry — names the provider ``kind`` that serves it.
The defaults are the AWS services (Bedrock, Neptune, OpenSearch, DynamoDB), so
a config without these sections behaves exactly as before. ``backend: local``
is a preset that fills in local providers (Ollama, a cross-encoder reranker
and the embedded SQLite graph, vector and registry stores) for every key the
config does not set itself.

A ``kind`` is a plain string resolved at runtime through the provider registry
(``unified_kg_rag.adapters.provider_registry``), so a custom kind can be
registered without editing this module. The built-in kinds are listed on each
field.
"""

from __future__ import annotations

import copy
from enum import Enum
from typing import Annotated, Any, Literal

from pydantic import Field, SecretStr, StringConstraints

from unified_kg_rag.domain.models.config._common import ConfigSection
from unified_kg_rag.domain.models.evidence import ESSENTIAL, evidence

ProviderKind = Annotated[
    str, StringConstraints(strip_whitespace=True, to_lower=True, min_length=1)
]

# Built-in kinds. Plain strings rather than an Enum so the registry can accept
# custom kinds; these names are what the shipped adapters register under.
BEDROCK = "bedrock"
OPENAI_COMPATIBLE = "openai_compatible"
OLLAMA = "ollama"
CROSS_ENCODER = "cross_encoder"
NO_RERANK = "none"
NEPTUNE = "neptune"
GREMLIN = "gremlin"
OPENSEARCH = "opensearch"
DYNAMODB = "dynamodb"
SQLITE = "sqlite"


class Backend(str, Enum):
    """Preset that fills in the ``providers`` section (see ``LOCAL_PRESET``)."""

    AWS = "aws"
    LOCAL = "local"


class EndpointConfig(ConfigSection):
    base_url: str | None = Field(
        default=None,
        min_length=1,
        description=(
            "Endpoint of the model server, e.g. http://localhost:11434 for "
            "Ollama or http://localhost:8000/v1 for an OpenAI-compatible server "
            "(vLLM, llama.cpp, LM Studio). Ignored by bedrock."
        ),
        json_schema_extra=ESSENTIAL,
    )
    api_key: SecretStr | None = Field(
        default=None,
        description=(
            "API key for an OpenAI-compatible server (masked in logs). Most "
            "local servers ignore it; null sends a placeholder. Ignored by "
            "bedrock and ollama."
        ),
    )
    timeout_seconds: float = Field(
        default=300.0,
        gt=0,
        description=(
            "HTTP timeout per request to the model server, in seconds. For the "
            "language model it is also the wall-clock limit of one ingestion "
            "call: past it the call is abandoned (it sends no further request) "
            "and its item retried once it ended."
        ),
        json_schema_extra=evidence("operational"),
    )


class LLMProviderConfig(EndpointConfig):
    kind: ProviderKind = Field(
        default=BEDROCK,
        description="Language-model provider: bedrock | openai_compatible | ollama.",
        json_schema_extra=ESSENTIAL,
    )
    context_window_size: int = Field(
        default=32768,
        ge=1024,
        description=(
            "Context window of the non-Bedrock models, in tokens. Sizes the "
            "retrieval context budget and is sent to Ollama as num_ctx. Bedrock "
            "models take theirs from the capability catalog."
        ),
        json_schema_extra=evidence("operational"),
    )
    max_output_tokens: int = Field(
        default=8192,
        ge=1,
        description=(
            "Output-token ceiling of the non-Bedrock models. A request asks for "
            "models.default_max_output_tokens (or a prompt's own floor), "
            "clamped to this."
        ),
        json_schema_extra=evidence("operational"),
    )
    temperature: float = Field(
        default=0.0,
        ge=0.0,
        le=2.0,
        description="Sampling temperature for the non-Bedrock models.",
        json_schema_extra=evidence(
            "upstream", "GraphRAG 2.x's language model temperature, 0"
        ),
    )
    tokenizer: Literal["estimate", "tiktoken"] = Field(
        default="estimate",
        description=(
            "Token counting for the non-Bedrock models: 'estimate' (the "
            "script-aware estimate Bedrock also falls back to) or 'tiktoken' "
            "(needs the [local] extra; tiktoken downloads its encoding file on "
            "first use). Falls back to the estimate when tiktoken is unavailable."
        ),
    )
    tiktoken_encoding: str = Field(
        default="cl100k_base",
        min_length=1,
        description="tiktoken encoding name used when tokenizer is 'tiktoken'.",
    )


class EmbeddingProviderConfig(EndpointConfig):
    kind: ProviderKind = Field(
        default=BEDROCK,
        description="Embedding provider: bedrock | openai_compatible | ollama.",
        json_schema_extra=ESSENTIAL,
    )
    max_input_tokens: int = Field(
        default=8192,
        ge=1,
        description=(
            "Longest input the non-Bedrock embedding model accepts, in tokens; "
            "longer texts are truncated (by the estimate) before embedding."
        ),
        json_schema_extra=evidence("operational"),
    )


class RerankProviderConfig(ConfigSection):
    kind: ProviderKind = Field(
        default=BEDROCK,
        description=(
            "Reranker: bedrock | cross_encoder (sentence-transformers, "
            "[cross-encoder] extra) | none (keep the fused order). With none, or a cross-encoder "
            "that cannot load, queries run unreranked, logged once and visible "
            "as kg_rag.rerank_enabled=false on the fusion span."
        ),
        json_schema_extra=ESSENTIAL,
    )
    device: str | None = Field(
        default=None,
        description="Torch device for the cross-encoder (null lets it choose).",
    )
    max_length: int = Field(
        default=512,
        ge=16,
        description="Longest query + passage pair the cross-encoder scores, in tokens.",
        json_schema_extra=evidence("operational"),
    )
    batch_size: int = Field(
        default=16,
        ge=1,
        description="Pairs scored per cross-encoder batch.",
        json_schema_extra=evidence("operational"),
    )
    revision: str | None = Field(
        default=None,
        pattern=r"^[0-9a-f]{40}$",
        description=(
            "Hugging Face commit (40 hex digits) the cross-encoder loads "
            "models.rerank from. Unset (null), it loads the commit that the "
            "model repository's default branch points to at load time "
            "(offline, the cached commit); backend: local fills in the commit "
            "of its own model."
        ),
    )


class GraphProviderConfig(ConfigSection):
    kind: ProviderKind = Field(
        default=NEPTUNE,
        description=(
            "Graph store: neptune | gremlin (a TinkerPop Gremlin Server through "
            "the same adapter, configured by aws.neptune with use_iam: false) | "
            "sqlite (an embedded single-host graph in providers.graph.sqlite_path)."
        ),
        json_schema_extra=ESSENTIAL,
    )
    sqlite_path: str = Field(
        default=".unified-kg-rag/graph.sqlite3",
        min_length=1,
        description="SQLite database file when kind is sqlite (created on first "
        "use). A relative path is resolved against the config file's directory "
        "(the working directory without a config file).",
    )


class VectorProviderConfig(ConfigSection):
    kind: ProviderKind = Field(
        default=OPENSEARCH,
        description=(
            "Vector/lexical store: opensearch (Amazon OpenSearch Service or a "
            "local OpenSearch, configured by aws.opensearch) | sqlite (an "
            "embedded store in sqlite_path that answers the same queries, for "
            "about 100k documents per index; no server)."
        ),
        json_schema_extra=ESSENTIAL,
    )
    sqlite_path: str = Field(
        default=".unified-kg-rag/vector.sqlite3",
        min_length=1,
        description="SQLite database file when kind is sqlite (created on first "
        "use). A relative path is resolved against the config file's directory "
        "(the working directory without a config file).",
    )


class DocStatusProviderConfig(ConfigSection):
    kind: ProviderKind = Field(
        default=DYNAMODB,
        description="Document-status registry for incremental indexing: dynamodb | sqlite.",
        json_schema_extra=ESSENTIAL,
    )
    enabled: bool = Field(
        default=False,
        description=(
            "Turn on the doc-status registry, which makes ingestion "
            "incremental (only new, changed and failed documents are "
            "processed)."
        ),
        json_schema_extra=ESSENTIAL,
    )
    sqlite_path: str = Field(
        default=".unified-kg-rag/doc-status.sqlite3",
        min_length=1,
        description="SQLite database file when kind is sqlite (created on first "
        "use). A relative path is resolved against the config file's directory "
        "(the working directory without a config file).",
    )


class ProvidersConfig(ConfigSection):
    llm: LLMProviderConfig = Field(
        default_factory=LLMProviderConfig, description="Language-model provider"
    )
    embedding: EmbeddingProviderConfig = Field(
        default_factory=EmbeddingProviderConfig, description="Embedding provider"
    )
    rerank: RerankProviderConfig = Field(
        default_factory=RerankProviderConfig, description="Reranking provider"
    )
    graph: GraphProviderConfig = Field(
        default_factory=GraphProviderConfig, description="Graph store"
    )
    vector: VectorProviderConfig = Field(
        default_factory=VectorProviderConfig, description="Vector/lexical store"
    )
    doc_status: DocStatusProviderConfig = Field(
        default_factory=DocStatusProviderConfig,
        description="Document-status registry",
    )


_OLLAMA_URL = "http://localhost:11434"
LOCAL_MAX_CONTEXT_TOKENS = 22_000

# The commit at which the preset loads its reranker (models.rerank below).
# A local install that keeps the preset's models.rerank gets a new commit of
# the model only when this value changes.
LOCAL_RERANK_REVISION = "1427fd652930e4ba29e8149678df786c240d8825"  # pragma: allowlist secret - a Hugging Face commit id

# What `backend: local` fills in, under whatever the config sets itself. The
# stores are the embedded SQLite ones (no server); the aws.neptune and
# aws.opensearch entries point the gremlin and opensearch kinds at
# docker/compose.local.yaml when a config selects them. The language and
# embedding models are small multilingual Ollama models (the user pulls them);
# the cross-encoder downloads its model from Hugging Face at the first query.
LOCAL_PRESET: dict[str, Any] = {
    "providers": {
        "llm": {"kind": OLLAMA, "base_url": _OLLAMA_URL},
        "embedding": {"kind": OLLAMA, "base_url": _OLLAMA_URL},
        "rerank": {"kind": CROSS_ENCODER, "revision": LOCAL_RERANK_REVISION},
        "graph": {"kind": SQLITE},
        "vector": {"kind": SQLITE},
        # On: a local run is incremental (only new and changed documents
        # are processed) as the console's Ingest page says, not a full
        # reload each time.
        "doc_status": {"kind": SQLITE, "enabled": True},
    },
    "models": {
        "default": "qwen2.5:7b-instruct",
        "embedding": {"model_id": "bge-m3", "dimension": 1024},
        "rerank": "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1",
    },
    "aws": {
        "neptune": {
            "endpoint": "localhost",
            "port": 8182,
            "use_ssl": False,
            "use_iam": False,
        },
        "opensearch": {
            "endpoint": "localhost",
            "port": 9200,
            "use_ssl": False,
            "verify_certs": False,
            "allow_anonymous": True,
        },
    },
    # A local model server runs few requests at once and queues the rest, and
    # a queued request's wait counts against providers.llm.timeout_seconds:
    # the AWS default of 40 LLM calls in flight would only deepen the queue.
    # Not for a Bedrock LLM (apply_backend_preset).
    "processing": {"max_concurrency": 20},
    # The retrieval context budget the default local model accepts: its
    # 32,768-token window (providers.llm.context_window_size) minus the
    # 8,192-token output reservation, less the 10% headroom. The AWS default
    # (30,000) is over it and was clamped, with a WARNING, on every query.
    "search": {
        "token_manager": {"max_context_tokens": LOCAL_MAX_CONTEXT_TOKENS},
        # The query deadlines sized for a model server that queues: a query
        # call waits as long as an ingestion call (providers.*.timeout_seconds),
        # and a query of a few such calls gets their sum.
        "model_timeout_seconds": 300.0,
        "query_timeout_seconds": 900.0,
    },
}


def _merge_under(preset: Any, data: Any) -> Any:
    """``data`` with ``preset`` filled in for every key ``data`` does not set."""
    if not isinstance(preset, dict) or not isinstance(data, dict):
        return copy.deepcopy(preset) if data is None else data
    merged = dict(data)
    for key, value in preset.items():
        merged[key] = _merge_under(value, data.get(key))
    return merged


def _kind_value(kind: Any) -> Any:
    return kind.value if isinstance(kind, Enum) else kind


def apply_backend_preset(data: dict[str, Any]) -> dict[str, Any]:
    """Raw config ``data`` with its ``backend`` preset filled in.

    Only ``backend: local`` has a preset; ``aws`` (the default) is the model
    defaults themselves. Values the config sets win, key by key. A config that
    authenticates to OpenSearch (``username``, ``password`` or ``use_iam``) does not get the
    preset's anonymous access, which cannot be combined with either.
    """
    backend = data.get("backend", Backend.AWS)
    if isinstance(backend, Enum):
        backend = backend.value
    if backend != Backend.LOCAL.value:
        return data
    preset = copy.deepcopy(LOCAL_PRESET)
    aws = data.get("aws") or {}
    # A non-mapping ``aws`` is the schema's to refuse (exit 2), not an
    # AttributeError here.
    opensearch = (aws.get("opensearch") if isinstance(aws, dict) else None) or {}
    if isinstance(opensearch, dict) and (
        opensearch.get("username")
        or opensearch.get("password")
        or opensearch.get("use_iam")
    ):
        preset["aws"]["opensearch"].pop("allow_anonymous")
    providers = data.get("providers") or {}

    def kind(role: str) -> Any:
        section = providers.get(role) if isinstance(providers, dict) else None
        section = section if isinstance(section, dict) else {}
        return _kind_value(section.get("kind", preset["providers"][role]["kind"]))

    # A role moved to Bedrock does not get the preset's Ollama base_url:
    # Bedrock ignores it, and Config.inactive_provider_settings would warn
    # about a key the config never wrote. An OpenAI-compatible role keeps it,
    # so that one left without its own base_url fails against the local host
    # instead of sending its prompts to the OpenAI client's public default.
    for role in ("llm", "embedding"):
        if kind(role) == BEDROCK:
            preset["providers"][role].pop("base_url")
    if kind("llm") != OLLAMA:
        preset["models"].pop("default")
    models = data.get("models") if isinstance(data.get("models"), dict) else {}
    embedding = models.get("embedding") if isinstance(models, dict) else None
    if kind("embedding") != OLLAMA or (
        # The dimension is the preset model's: another model needs its own.
        isinstance(embedding, dict)
        and embedding.get("model_id")
        not in (None, preset["models"]["embedding"]["model_id"])
    ):
        preset["models"].pop("embedding")
    given_models = data.get("models")
    # A ModelsConfig instance is kept whole (_merge_under), so read the model
    # it names.
    rerank_model = (
        given_models.get("rerank")
        if isinstance(given_models, dict)
        else getattr(given_models, "rerank", None)
    )
    if isinstance(rerank_model, str):
        rerank_model = rerank_model.strip()
    if kind("rerank") != CROSS_ENCODER or rerank_model not in (
        None,
        preset["models"]["rerank"],
    ):
        # The commit is the preset model's: another model, or another
        # reranker kind, does not get it.
        preset["providers"]["rerank"].pop("revision")
    if kind("rerank") != CROSS_ENCODER:
        preset["models"].pop("rerank")
    # Only the embedded registry is on by default: a DynamoDB table is
    # switched on by the config that names it.
    if kind("doc_status") != SQLITE:
        preset["providers"]["doc_status"].pop("enabled")
    # The context budget is derived from the default non-Bedrock window, so it
    # only fits a non-Bedrock LLM left at that window. Bedrock models (sized
    # from the catalog) or an explicit window keep the regular default.
    llm = providers.get("llm") if isinstance(providers, dict) else None
    if kind("llm") == BEDROCK or (
        isinstance(llm, dict) and "context_window_size" in llm
    ):
        preset.pop("search")
    # The concurrency is a local model server's (it queues what it cannot
    # run at once): a Bedrock LLM keeps the regular default.
    if kind("llm") == BEDROCK:
        preset.pop("processing")
    merged = _merge_under(preset, data)
    assert isinstance(merged, dict)
    return merged
