# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Unified Knowledge Graph RAG on AWS.

The names exported here are the package's public API; everything else is
internal and may change in any release. Two groups:

- **Using the framework**: load a :class:`Config` (:func:`get_config`),
  ingest a corpus (:class:`DataIngestionPipeline`, :class:`PipelineConfig`;
  documents from memory as :class:`InputDocument`), inspect and export what
  an index namespace holds and why it is due for a rebuild
  (:func:`describe_namespace`, :class:`RebuildReason`, :func:`export_graph`),
  query it (:class:`GraphRAGChain` with :class:`RAGInput`, answering with a
  :class:`RAGOutput` and its :class:`Citation` records, streamed as
  :data:`QueryEvent` events, or, from ``search``, a :class:`SearchOutput`)
  and evaluate it (:class:`EvaluationManager`), or
  serve it to agents as read-only MCP tools (:func:`build_mcp_server`,
  :func:`build_mcp_app`, the ``mcp`` extra).
- **Extending it**: the ports a backend implements, the :class:`Providers`
  bundle that injects them, and the registries for providers, search
  strategies, parsers, renderers, extraction-schema sources and seed graph
  sources (see the design doc's extension guide), with every type their
  methods take or return (the stored items, :class:`SearchQuery`,
  :class:`RetrievalResult`, :class:`IndexBuildRecord`, ...), so a plugin
  imports from this package alone.

The errors these raise for a caller to tell apart are exported too. Each is
a :class:`GraphRAGException` but :class:`PipelineInterrupted`, a
``KeyboardInterrupt`` (a stop asked for by a signal, or, as
:class:`RunBudgetExhausted`, an ingestion run stopped at its
``processing.max_run_*`` budget, resumed by a re-run). A
:class:`ConfigurationError` (among them a :class:`StoreRequestRejectedError`)
is a setting to fix (a :class:`SchemaSourceError` a schema source that
cannot be loaded, a :class:`SeedGraphError` a seed graph that cannot be
imported, a :class:`MethodologyNotIndexedError` a query whose strategy
reads a methodology its index namespace does not hold) and an
:class:`InvalidFilterError` a search filter and an
:class:`InvalidArgumentError` an argument (an invalid query input, an
output file that exists) to fix, not failures to retry; a
:class:`StoreConnectionError` is an unreachable
 store, a :class:`ModelUnreachableError` a model server that could not be
 reached (named with its provider kind and ``base_url``), a
 :class:`QueryTimeoutError` a query past its deadline, a
 :class:`UsageLimitExceededError` one whose model call would pass its call
 or input-token limit (``QueryLimits``), a
 :class:`ModelError` a model call that failed (a :class:`LanguageModelError`,
 among them an :class:`LLMContentFilteredError` the provider's content filter
 stopped and a :class:`ModelCapacityError` a provider out of capacity, an
 :class:`EmbeddingModelError` or a :class:`RerankModelError`; a
 :class:`ModelConfigurationError` is a model or credentials the provider
 refuses, a :class:`ConfigurationError` too), a :class:`RetrievalFailedError`
 a query every store search of which failed, an
:class:`IndexNotFoundError` a suffix with no index (not ingested,
or a typo), and a :class:`ConfirmationDeclinedError` (a
:class:`PipelineExecutionError`) an ingestion run that stopped before it
wrote because a question it asked was answered no, or could not be asked.
:func:`classify_error` names the :class:`ErrorClass` of any of them, the
classes every surface reports (an exit code, an error kind). Errors outside
the framework's own code pass through as raised: a missing config file
(``FileNotFoundError``), say.

Names load on first access, so ``import unified_kg_rag`` stays cheap and
pulls in no model, AWS or store SDK.

``__version__`` is the single source of truth for the package version:
``[tool.hatch.version]`` reads it from this file, and the CLIs import it.
"""

from __future__ import annotations

import importlib
import sys
from typing import TYPE_CHECKING, Any

__version__ = "0.5.0.dev0"

# Public name -> the module that defines it.
_EXPORTS: dict[str, str] = {
    # Configuration and logging
    "Config": "unified_kg_rag.domain.models",
    "ModelRole": "unified_kg_rag.domain.models",
    "ModelPurpose": "unified_kg_rag.domain.models",
    "get_config": "unified_kg_rag.application.config",
    "setup_logging": "unified_kg_rag.shared.logging",
    "configure_event_loop": "unified_kg_rag.shared.utils.event_loop",
    # Ingestion
    "DataIngestionPipeline": "unified_kg_rag.application.ingestion.pipeline",
    "PipelineConfig": "unified_kg_rag.domain.models",
    "PipelineContext": "unified_kg_rag.domain.models",
    "PipelineStageStatus": "unified_kg_rag.domain.models",
    "PipelineStageType": "unified_kg_rag.domain.models",
    "InputDocument": "unified_kg_rag.domain.models",
    "describe_namespace": "unified_kg_rag.application.storage.inspection",
    "export_graph": "unified_kg_rag.application.storage.inspection",
    # DataIngestionPipeline(metrics_sink=...)
    "MetricsSink": "unified_kg_rag.shared.metrics",
    # Querying
    "GraphRAGChain": "unified_kg_rag.application.retrieval.rag_chain",
    "RAGInput": "unified_kg_rag.application.retrieval.rag_chain",
    "RAGOutput": "unified_kg_rag.application.retrieval.rag_chain",
    "SearchOutput": "unified_kg_rag.application.retrieval.rag_chain",
    "ProcessedQuery": "unified_kg_rag.application.retrieval.rag_chain",
    "ConversationTurn": "unified_kg_rag.application.retrieval.rag_chain",
    "AnswerChunk": "unified_kg_rag.application.retrieval.rag_chain",
    "QueryEvent": "unified_kg_rag.application.retrieval.rag_chain",
    "QueryResult": "unified_kg_rag.application.retrieval.rag_chain",
    "QueryRouted": "unified_kg_rag.application.retrieval.rag_chain",
    "QuerySources": "unified_kg_rag.application.retrieval.rag_chain",
    "QueryStart": "unified_kg_rag.application.retrieval.rag_chain",
    "QueryLimits": "unified_kg_rag.domain.models",
    "RebuildReason": "unified_kg_rag.domain.ingestion.rebuild_due",
    "RebuildReasonKind": "unified_kg_rag.domain.ingestion.rebuild_due",
    "RebuildRemedy": "unified_kg_rag.domain.ingestion.rebuild_due",
    "Citation": "unified_kg_rag.domain.models",
    "CitedDocument": "unified_kg_rag.domain.models",
    "CitationMarkerScanner": "unified_kg_rag.domain.retrieval.citations",
    "SearchResult": "unified_kg_rag.domain.models",
    "Source": "unified_kg_rag.domain.models",
    "SearchStrategy": "unified_kg_rag.domain.models",
    "SearchType": "unified_kg_rag.domain.models",
    "Methodology": "unified_kg_rag.domain.models",
    "MemoryManager": "unified_kg_rag.adapters.retrieval.memory_manager",
    "ConversationKey": "unified_kg_rag.adapters.retrieval.memory_manager",
    # Serving an index to agents (the mcp extra)
    "build_mcp_server": "unified_kg_rag.application.cli.mcp_server",
    "build_mcp_app": "unified_kg_rag.application.cli.mcp_server",
    # Evaluation
    "EvaluationManager": "unified_kg_rag.evaluation.evaluation_manager",
    # Errors
    "GraphRAGException": "unified_kg_rag.shared.exceptions",
    "ConfigurationError": "unified_kg_rag.shared.exceptions",
    "StoreRequestRejectedError": "unified_kg_rag.shared.exceptions",
    "PipelineExecutionError": "unified_kg_rag.shared.exceptions",
    "ConfirmationDeclinedError": "unified_kg_rag.shared.exceptions",
    "NamespaceLeaseError": "unified_kg_rag.shared.exceptions",
    "InvalidFilterError": "unified_kg_rag.shared.exceptions",
    "InvalidArgumentError": "unified_kg_rag.shared.exceptions",
    "MethodologyNotIndexedError": "unified_kg_rag.shared.exceptions",
    "IndexNotFoundError": "unified_kg_rag.shared.exceptions",
    "DocumentNotFoundError": "unified_kg_rag.shared.exceptions",
    "GraphQueryExecutionError": "unified_kg_rag.shared.exceptions",
    "StoreConnectionError": "unified_kg_rag.shared.exceptions",
    "ModelUnreachableError": "unified_kg_rag.shared.exceptions",
    "QueryTimeoutError": "unified_kg_rag.shared.exceptions",
    "UsageLimitExceededError": "unified_kg_rag.shared.exceptions",
    "ModelError": "unified_kg_rag.shared.exceptions",
    "LanguageModelError": "unified_kg_rag.shared.exceptions",
    "LLMContentFilteredError": "unified_kg_rag.shared.exceptions",
    "ModelCapacityError": "unified_kg_rag.shared.exceptions",
    "ModelConfigurationError": "unified_kg_rag.shared.exceptions",
    "EmbeddingModelError": "unified_kg_rag.shared.exceptions",
    "RerankModelError": "unified_kg_rag.shared.exceptions",
    "RetrievalFailedError": "unified_kg_rag.shared.exceptions",
    "ErrorClass": "unified_kg_rag.shared.exceptions",
    "classify_error": "unified_kg_rag.shared.exceptions",
    "PipelineInterrupted": "unified_kg_rag.shared.exceptions",
    "RunBudgetExhausted": "unified_kg_rag.shared.exceptions",
    # Extension: provider injection and the provider registry
    "Providers": "unified_kg_rag.adapters.providers",
    "build_providers": "unified_kg_rag.application.bootstrap",
    "ProviderRole": "unified_kg_rag.adapters.provider_registry",
    "register_provider": "unified_kg_rag.adapters.provider_registry",
    # Extension: ports
    "ModelFactoryPort": "unified_kg_rag.ports",
    "LLMFactoryPort": "unified_kg_rag.ports",
    "EmbeddingFactoryPort": "unified_kg_rag.ports",
    "RerankFactoryPort": "unified_kg_rag.ports",
    "TokenCounterPort": "unified_kg_rag.ports",
    "GraphIndexer": "unified_kg_rag.ports",
    "GraphQueryPort": "unified_kg_rag.ports",
    "VectorIndexer": "unified_kg_rag.ports",
    "SchemaAnnotationStore": "unified_kg_rag.ports",
    "ExtractionRecordStore": "unified_kg_rag.ports",
    "SummaryTreeStore": "unified_kg_rag.ports",
    "BuildRecordStore": "unified_kg_rag.ports",
    "StoreInspection": "unified_kg_rag.ports",
    "DocStatusPort": "unified_kg_rag.ports",
    "ContentGuardPort": "unified_kg_rag.ports",
    "GuardVerdict": "unified_kg_rag.ports",
    "GuardAction": "unified_kg_rag.ports",
    "GuardSource": "unified_kg_rag.ports",
    # Extension: search strategies and retrievers
    "BaseSearchStrategy": "unified_kg_rag.adapters.retrieval.base",
    "BaseGraphRAGRetriever": "unified_kg_rag.adapters.retrieval.base",
    "register_strategy": "unified_kg_rag.adapters.retrieval.strategy_registry",
    "QueryInput": "unified_kg_rag.adapters.retrieval.strategy_registry",
    "RunRecord": "unified_kg_rag.adapters.retrieval.strategy_registry",
    "RetrieverRole": "unified_kg_rag.domain.models",
    # Extension: parsers and renderers
    "ParserFactory": "unified_kg_rag.adapters.ingestion.parser",
    "BaseRenderer": "unified_kg_rag.adapters.renderers.base",
    "register_renderer": "unified_kg_rag.adapters.renderers.base",
    # Extension: extraction-schema sources
    "register_schema_source": "unified_kg_rag.adapters.schema_sources.registry",
    "SchemaSourceContext": "unified_kg_rag.adapters.schema_sources.registry",
    "SchemaDocument": "unified_kg_rag.domain.models.schema",
    "SchemaSourceError": "unified_kg_rag.shared.exceptions",
    "SeedGraphError": "unified_kg_rag.shared.exceptions",
    # Extension: seed graph sources
    "register_seed_source": "unified_kg_rag.adapters.seed_sources.registry",
    "SeedSourceContext": "unified_kg_rag.adapters.seed_sources.registry",
    "SeedSourceOptions": "unified_kg_rag.adapters.seed_sources.registry",
    "SeedGraph": "unified_kg_rag.domain.models.seed_graph",
    "SeedNode": "unified_kg_rag.domain.models.seed_graph",
    "SeedEdge": "unified_kg_rag.domain.models.seed_graph",
    "load_seed_graphs": "unified_kg_rag.application.bootstrap",
    "resolve_extraction_schema": "unified_kg_rag.application.bootstrap",
    # Extension: the types the ports, bases and registries above name
    # (tests/unit/test_public_api.py checks the closure)
    "Entity": "unified_kg_rag.domain.models",
    "Relationship": "unified_kg_rag.domain.models",
    "Community": "unified_kg_rag.domain.models",
    "CommunityReport": "unified_kg_rag.domain.models",
    "TextUnit": "unified_kg_rag.domain.models",
    "Claim": "unified_kg_rag.domain.models",
    "SummaryNode": "unified_kg_rag.domain.models",
    "IndexArtifact": "unified_kg_rag.domain.models",
    "IndexBuildRecord": "unified_kg_rag.domain.models",
    "ReportCoverage": "unified_kg_rag.domain.models",
    "IndexingStats": "unified_kg_rag.ports",
    "StoredAnnotation": "unified_kg_rag.ports.indexer",
    "GraphCensusRow": "unified_kg_rag.ports.indexer",
    "DocStatusRecord": "unified_kg_rag.domain.models",
    "DocumentDelta": "unified_kg_rag.domain.models",
    "ExtractionSettings": "unified_kg_rag.domain.models",
    "SearchQuery": "unified_kg_rag.domain.models",
    "RetrievalResult": "unified_kg_rag.domain.models",
    "GraphEdge": "unified_kg_rag.domain.models",
    "FilterFields": "unified_kg_rag.domain.retrieval.filters",
    "IndexLimits": "unified_kg_rag.adapters.storage.filter_schema",
    "GraphProfile": "unified_kg_rag.domain.models.graph_query",
    "GraphQueryRequest": "unified_kg_rag.domain.models.graph_query",
    "GraphQueryResult": "unified_kg_rag.domain.models.graph_query",
    "GroundingContext": "unified_kg_rag.ports.guardrail",
    "EmbeddingModelInfo": "unified_kg_rag.ports.model_factory",
    "LanguageModelInfo": "unified_kg_rag.ports.model_factory",
    "RetryPolicy": "unified_kg_rag.domain.models.config",
    "RenderContext": "unified_kg_rag.adapters.renderers.base",
}

# Exports a release renamed -> the name each is now. One still resolves, to
# that export, with a DeprecationWarning at the caller's line; ``__all__``
# lists only the new name.
_RENAMED: dict[str, str] = {
    "TransientRetryConfig": "RetryPolicy",  # 0.3.0's name
}

# The public names, written out (not built from _EXPORTS) so that type
# checkers see them as exported: mypy --strict and pyright treat a name
# imported below without ``as`` as private unless a literal ``__all__``
# lists it. tests/unit/test_public_api.py checks it matches _EXPORTS.
__all__ = [
    "__version__",
    # Configuration and logging
    "Config",
    "ModelRole",
    "ModelPurpose",
    "get_config",
    "setup_logging",
    "configure_event_loop",
    # Ingestion
    "DataIngestionPipeline",
    "PipelineConfig",
    "PipelineContext",
    "PipelineStageStatus",
    "PipelineStageType",
    "InputDocument",
    "describe_namespace",
    "export_graph",
    # DataIngestionPipeline(metrics_sink=...)
    "MetricsSink",
    # Querying
    "GraphRAGChain",
    "RAGInput",
    "RAGOutput",
    "SearchOutput",
    "ProcessedQuery",
    "ConversationTurn",
    "AnswerChunk",
    "QueryEvent",
    "QueryResult",
    "QueryRouted",
    "QuerySources",
    "QueryStart",
    "QueryLimits",
    "RebuildReason",
    "RebuildReasonKind",
    "RebuildRemedy",
    "Citation",
    "CitedDocument",
    "CitationMarkerScanner",
    "SearchResult",
    "Source",
    "SearchStrategy",
    "SearchType",
    "Methodology",
    "MemoryManager",
    "ConversationKey",
    # Serving an index to agents (the mcp extra)
    "build_mcp_server",
    "build_mcp_app",
    # Evaluation
    "EvaluationManager",
    # Errors
    "GraphRAGException",
    "ConfigurationError",
    "StoreRequestRejectedError",
    "PipelineExecutionError",
    "ConfirmationDeclinedError",
    "NamespaceLeaseError",
    "InvalidFilterError",
    "InvalidArgumentError",
    "MethodologyNotIndexedError",
    "IndexNotFoundError",
    "DocumentNotFoundError",
    "GraphQueryExecutionError",
    "StoreConnectionError",
    "ModelUnreachableError",
    "QueryTimeoutError",
    "UsageLimitExceededError",
    "ModelError",
    "LanguageModelError",
    "LLMContentFilteredError",
    "ModelCapacityError",
    "ModelConfigurationError",
    "EmbeddingModelError",
    "RerankModelError",
    "RetrievalFailedError",
    "ErrorClass",
    "classify_error",
    "PipelineInterrupted",
    "RunBudgetExhausted",
    # Extension: provider injection and the provider registry
    "Providers",
    "build_providers",
    "ProviderRole",
    "register_provider",
    # Extension: ports
    "ModelFactoryPort",
    "LLMFactoryPort",
    "EmbeddingFactoryPort",
    "RerankFactoryPort",
    "TokenCounterPort",
    "GraphIndexer",
    "GraphQueryPort",
    "VectorIndexer",
    "SchemaAnnotationStore",
    "ExtractionRecordStore",
    "SummaryTreeStore",
    "BuildRecordStore",
    "StoreInspection",
    "DocStatusPort",
    "ContentGuardPort",
    "GuardVerdict",
    "GuardAction",
    "GuardSource",
    # Extension: search strategies and retrievers
    "BaseSearchStrategy",
    "BaseGraphRAGRetriever",
    "register_strategy",
    "QueryInput",
    "RunRecord",
    "RetrieverRole",
    # Extension: parsers and renderers
    "ParserFactory",
    "BaseRenderer",
    "register_renderer",
    # Extension: extraction-schema sources
    "register_schema_source",
    "SchemaSourceContext",
    "SchemaDocument",
    "SchemaSourceError",
    "SeedGraphError",
    # Extension: seed graph sources
    "register_seed_source",
    "SeedSourceContext",
    "SeedSourceOptions",
    "SeedGraph",
    "SeedNode",
    "SeedEdge",
    "load_seed_graphs",
    "resolve_extraction_schema",
    # Extension: the types the ports, bases and registries above name
    "Entity",
    "Relationship",
    "Community",
    "CommunityReport",
    "TextUnit",
    "Claim",
    "SummaryNode",
    "IndexArtifact",
    "IndexBuildRecord",
    "ReportCoverage",
    "IndexingStats",
    "StoredAnnotation",
    "GraphCensusRow",
    "DocStatusRecord",
    "DocumentDelta",
    "ExtractionSettings",
    "SearchQuery",
    "RetrievalResult",
    "GraphEdge",
    "FilterFields",
    "IndexLimits",
    "GraphProfile",
    "GraphQueryRequest",
    "GraphQueryResult",
    "GroundingContext",
    "EmbeddingModelInfo",
    "LanguageModelInfo",
    "RetryPolicy",
    "RenderContext",
]

if TYPE_CHECKING:
    from unified_kg_rag.adapters.ingestion.parser import ParserFactory
    from unified_kg_rag.adapters.provider_registry import (
        ProviderRole,
        register_provider,
    )
    from unified_kg_rag.adapters.providers import Providers
    from unified_kg_rag.adapters.renderers.base import (
        BaseRenderer,
        RenderContext,
        register_renderer,
    )
    from unified_kg_rag.adapters.retrieval.base import (
        BaseGraphRAGRetriever,
        BaseSearchStrategy,
    )
    from unified_kg_rag.adapters.retrieval.memory_manager import (
        ConversationKey,
        MemoryManager,
    )
    from unified_kg_rag.adapters.retrieval.strategy_registry import (
        QueryInput,
        RunRecord,
        register_strategy,
    )
    from unified_kg_rag.adapters.schema_sources.registry import (
        SchemaSourceContext,
        register_schema_source,
    )
    from unified_kg_rag.adapters.seed_sources.registry import (
        SeedSourceContext,
        SeedSourceOptions,
        register_seed_source,
    )
    from unified_kg_rag.adapters.storage.filter_schema import IndexLimits
    from unified_kg_rag.application.bootstrap import (
        build_providers,
        load_seed_graphs,
        resolve_extraction_schema,
    )
    from unified_kg_rag.application.cli.mcp_server import (
        build_mcp_app,
        build_mcp_server,
    )
    from unified_kg_rag.application.config import get_config
    from unified_kg_rag.application.ingestion.pipeline import DataIngestionPipeline
    from unified_kg_rag.application.retrieval.rag_chain import (
        AnswerChunk,
        ConversationTurn,
        GraphRAGChain,
        ProcessedQuery,
        QueryEvent,
        QueryResult,
        QueryRouted,
        QuerySources,
        QueryStart,
        RAGInput,
        RAGOutput,
        SearchOutput,
    )
    from unified_kg_rag.application.storage.inspection import (
        describe_namespace,
        export_graph,
    )
    from unified_kg_rag.domain.ingestion.rebuild_due import (
        RebuildReason,
        RebuildReasonKind,
        RebuildRemedy,
    )
    from unified_kg_rag.domain.models import (
        Citation,
        CitedDocument,
        Claim,
        Community,
        CommunityReport,
        Config,
        DocStatusRecord,
        DocumentDelta,
        Entity,
        ExtractionSettings,
        GraphEdge,
        IndexArtifact,
        IndexBuildRecord,
        InputDocument,
        Methodology,
        ModelPurpose,
        ModelRole,
        PipelineConfig,
        PipelineContext,
        PipelineStageStatus,
        PipelineStageType,
        QueryLimits,
        Relationship,
        ReportCoverage,
        RetrievalResult,
        RetrieverRole,
        SearchQuery,
        SearchResult,
        SearchStrategy,
        SearchType,
        Source,
        SummaryNode,
        TextUnit,
    )
    from unified_kg_rag.domain.models.config import RetryPolicy
    from unified_kg_rag.domain.models.config import (
        RetryPolicy as TransientRetryConfig,  # deprecated (_RENAMED)
    )
    from unified_kg_rag.domain.models.graph_query import (
        GraphProfile,
        GraphQueryRequest,
        GraphQueryResult,
    )
    from unified_kg_rag.domain.models.schema import SchemaDocument
    from unified_kg_rag.domain.models.seed_graph import SeedEdge, SeedGraph, SeedNode
    from unified_kg_rag.domain.retrieval.citations import CitationMarkerScanner
    from unified_kg_rag.domain.retrieval.filters import FilterFields
    from unified_kg_rag.evaluation.evaluation_manager import EvaluationManager
    from unified_kg_rag.ports import (
        BuildRecordStore,
        ContentGuardPort,
        DocStatusPort,
        EmbeddingFactoryPort,
        ExtractionRecordStore,
        GraphIndexer,
        GraphQueryPort,
        GuardAction,
        GuardSource,
        GuardVerdict,
        IndexingStats,
        LLMFactoryPort,
        ModelFactoryPort,
        RerankFactoryPort,
        SchemaAnnotationStore,
        StoreInspection,
        SummaryTreeStore,
        TokenCounterPort,
        VectorIndexer,
    )
    from unified_kg_rag.ports.guardrail import GroundingContext
    from unified_kg_rag.ports.indexer import GraphCensusRow, StoredAnnotation
    from unified_kg_rag.ports.model_factory import (
        EmbeddingModelInfo,
        LanguageModelInfo,
    )
    from unified_kg_rag.shared.exceptions import (
        ConfigurationError,
        ConfirmationDeclinedError,
        DocumentNotFoundError,
        EmbeddingModelError,
        ErrorClass,
        GraphQueryExecutionError,
        GraphRAGException,
        IndexNotFoundError,
        InvalidArgumentError,
        InvalidFilterError,
        LanguageModelError,
        LLMContentFilteredError,
        MethodologyNotIndexedError,
        ModelCapacityError,
        ModelConfigurationError,
        ModelError,
        ModelUnreachableError,
        NamespaceLeaseError,
        PipelineExecutionError,
        PipelineInterrupted,
        QueryTimeoutError,
        RerankModelError,
        RetrievalFailedError,
        RunBudgetExhausted,
        SchemaSourceError,
        SeedGraphError,
        StoreConnectionError,
        StoreRequestRejectedError,
        UsageLimitExceededError,
        classify_error,
    )
    from unified_kg_rag.shared.logging import setup_logging
    from unified_kg_rag.shared.metrics import MetricsSink
    from unified_kg_rag.shared.utils.event_loop import configure_event_loop


def __getattr__(name: str) -> Any:
    if (renamed := _RENAMED.get(name)) is not None:
        # ``from unified_kg_rag import <name>`` reads the name twice: the
        # import machinery's check first, then the import itself, which warns.
        caller = sys._getframe(1).f_code.co_filename
        if not ("importlib" in caller and "_bootstrap" in caller):
            from unified_kg_rag.shared.utils.deprecation import (
                deprecation_message,
                warn_deprecated,
            )

            warn_deprecated(
                deprecation_message(
                    f"unified_kg_rag.{name}", f"it is {renamed}; import that"
                )
            )
        return __getattr__(renamed)
    module = _EXPORTS.get(name)
    if module is None:
        raise AttributeError(f"module 'unified_kg_rag' has no attribute '{name}'")
    # nosemgrep: python.lang.security.audit.non-literal-import.non-literal-import - from the _EXPORTS table
    value = getattr(importlib.import_module(module), name)
    globals()[name] = value  # later lookups skip __getattr__
    return value


def __dir__() -> list[str]:
    return sorted({*globals(), *_EXPORTS})
