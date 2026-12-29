# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""What methodologies the queried index namespace holds, and the refusal of
a strategy that reads another (docs/design.md#46-methodology-profiles).

``GraphRAGChain`` reads the namespace's build record through its document
retriever (``aread_build_record``) before any model call of a query, keeps
what it holds per suffix for ``HELD_TTL_SECONDS`` (a failed read is not
kept) and reads it again before refusing, so a methodology added meanwhile
is found. The functions take the
chain they check for, like ``filter_validation``.
"""

from __future__ import annotations

import time
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, get_args

from pydantic import BaseModel, Field

from unified_kg_rag.adapters.retrieval.strategy_registry import (
    get_strategy_spec,
    routable_strategies,
    serves,
    strategy_artifacts,
    strategy_methodology,
    wrapped_strategy,
)
from unified_kg_rag.domain.ingestion.methodologies import (
    NamespaceHoldings,
    namespace_holdings,
    stages_for,
)
from unified_kg_rag.domain.models import (
    Config,
    IndexArtifact,
    Methodology,
    PipelineStageType,
    RetrieverRole,
    SearchStrategy,
)
from unified_kg_rag.domain.models.methodology import (
    METHODOLOGY_PROFILES,
    artifact_switches,
    methodologies_holding,
)
from unified_kg_rag.domain.retrieval.store_names import resolve_namespace
from unified_kg_rag.shared import get_logger
from unified_kg_rag.shared.exceptions import (
    MethodologyNotIndexedError,
    StoreConfigurationError,
)

if TYPE_CHECKING:
    from unified_kg_rag.application.retrieval.rag_chain import GraphRAGChain

logger = get_logger(__name__)

# How long a suffix's held artifacts are reused before the build record
# is read again (a refusal reads it again first).
HELD_TTL_SECONDS = 300.0

# The stage whose model calls a rebuild repeats (and an added methodology
# needing none of its output does not).
_EXTRACTION = PipelineStageType.GRAPH_EXTRACTION


async def namespace_artifacts(
    chain: GraphRAGChain, suffix: str | None, *, refresh: bool = False
) -> frozenset[IndexArtifact]:
    """The index artifacts the namespace of ``suffix`` holds
    (``read_holdings``)."""
    return (await read_holdings(chain, suffix, refresh=refresh)).artifacts


async def read_holdings(
    chain: GraphRAGChain, suffix: str | None, *, refresh: bool = False
) -> NamespaceHoldings:
    """What the namespace of ``suffix`` holds (``namespace_holdings``): from
    its build record, else (no record, one from before methodology
    profiles, a backend without index metadata, an unreadable one) what a
    run of the config builds. Kept per namespace for ``HELD_TTL_SECONDS``
    unless ``refresh``; a failed read is not kept."""
    key = resolve_namespace(chain.config, suffix)
    now = time.monotonic()
    with chain._cache_lock:
        cached = chain._held_artifacts.get(key)
    if cached is not None and not refresh and now - cached[0] < HELD_TTL_SECONDS:
        return cached[1]
    try:
        record = await chain.aread_build_record(key)
    except Exception as e:  # noqa: BLE001 - the record is optional
        # The query meets a store error itself; the config stands in here,
        # for this query only: a cached fallback would refuse (or serve)
        # by the config for HELD_TTL_SECONDS after the store recovered.
        logger.debug("Reading the build record of '%s' failed: %s", key, e)
        return namespace_holdings(None, chain.config)
    holdings = namespace_holdings(record, chain.config)
    with chain._cache_lock:
        chain._held_artifacts[key] = (now, holdings)
    return holdings


async def graph_store_empty(
    chain: GraphRAGChain,
    strategy: SearchStrategy,
    suffix: str | None,
    artifacts: frozenset[IndexArtifact],
) -> StoreConfigurationError | None:
    """The error a query of ``strategy`` answers without when the graph
    store holds nothing for the namespace of ``suffix`` while its build
    record (``artifacts``) names an extracted graph: a graph path or
    endpoint pointing elsewhere (a relative ``sqlite_path`` read from
    another directory), a restored or recreated graph. The graph-reading
    strategies still answer, from the entity index alone; the query records
    it as degraded (``DegradationStep.GRAPH_STORE_EMPTY``). ``None`` for a
    strategy that does not read the graph store, a namespace without a
    graph, a graph retriever that cannot tell (no ``adescribe``) or a read
    that failed (the query meets a failed store itself).

    One bounded read (a one-vertex sample) per namespace per
    ``HELD_TTL_SECONDS``; the first finding warns, naming both stores."""
    if IndexArtifact.GRAPH not in artifacts:
        return None
    try:
        spec = get_strategy_spec(strategy)
    except ValueError:
        return None
    if RetrieverRole.GRAPH not in spec.required_roles:
        return None
    key = resolve_namespace(chain.config, suffix)
    now = time.monotonic()
    with chain._cache_lock:
        cached = chain._graph_store_checks.get(key)
    if cached is not None and now - cached[0] < HELD_TTL_SECONDS:
        return cached[1]
    describe = getattr(chain._get_retriever(RetrieverRole.GRAPH), "adescribe", None)
    if describe is None:
        return None
    try:
        profile = await describe(
            key, sample_vertices=1, edges_per_vertex=0, max_examples=0
        )
    except Exception as e:  # noqa: BLE001 - the query meets it itself
        logger.debug("Checking the graph store of '%s' failed: %s", key, e)
        return None
    error = None
    if profile.sample_size == 0:
        error = StoreConfigurationError(
            f"The graph store ({store_location(chain.config, 'graph')}) holds "
            f"nothing for the index namespace '{key}', whose build record names "
            "an extracted graph (the vector store, "
            f"{store_location(chain.config, 'vector')}, holds it): the "
            "graph-reading strategies answer from the entity index alone, "
            "without the entities' neighbourhoods. Check providers.graph (a "
            "path or endpoint pointing elsewhere, a relative sqlite_path read "
            "from another directory), or re-run ingestion into it."
        )
        logger.warning("%s", error)
    with chain._cache_lock:
        chain._graph_store_checks[key] = (now, error)
    return error


def store_location(config: Config, store: Literal["graph", "vector"]) -> str:
    """Where ``config`` puts the ``store``, as a message names it: its kind
    and its file (resolved) or endpoint."""
    provider = getattr(config.providers, store)
    kind = str(provider.kind)
    if kind == "sqlite":
        return f"{kind} at '{Path(provider.sqlite_path).resolve()}'"
    aws = config.aws.opensearch if store == "vector" else config.aws.neptune
    if kind in ("opensearch", "neptune", "gremlin") and aws.endpoint:
        return f"{kind} at {aws.endpoint}:{aws.port}"
    return kind


async def check_strategy_methodology(
    chain: GraphRAGChain, strategy: SearchStrategy, suffix: str | None
) -> tuple[Methodology, ...]:
    """The methodologies the namespace of ``suffix`` holds, raising
    ``MethodologyNotIndexedError`` if it does not serve ``strategy``
    (``check_strategy_holdings``)."""
    return (await check_strategy_holdings(chain, strategy, suffix)).methodologies


async def check_strategy_holdings(
    chain: GraphRAGChain, strategy: SearchStrategy, suffix: str | None
) -> NamespaceHoldings:
    """What the namespace of ``suffix`` holds (``read_holdings``), raising
    ``MethodologyNotIndexedError`` if it does not serve ``strategy`` (the
    record is read again first): it lacks an artifact the strategy declares
    it reads (``StrategySpec.required_artifacts``), or, for a strategy that
    declares none, the strategy's methodology. A query admits by it once,
    so a failed read (not kept) is not paid twice.

    For ``auto`` nothing is refused here: it routes among the strategies of
    the held methodologies (``strategy_registry.routable_strategies``).
    """
    for refresh in (False, True):
        # The scopes of the last, fresh read advise a refusal.
        holdings = await read_holdings(chain, suffix, refresh=refresh)
        artifacts, scopes = holdings.artifacts, holdings.scopes
        held = holdings.methodologies
        if strategy is SearchStrategy.AUTO or serves(strategy, artifacts, chain.config):
            return holdings
    namespace = resolve_namespace(chain.config, suffix)
    needed = strategy_artifacts(strategy, chain.config)
    methodology = strategy_methodology(strategy, chain.config)
    if needed is not None and not (
        # One that reads its methodology's artifacts and more (global and
        # drift: graphrag and the community reports) on a namespace without
        # that methodology is refused as a strategy that declares none.
        methodology is not None
        and methodology not in held
        and METHODOLOGY_PROFILES[methodology].required <= needed
    ):
        missing = needed - artifacts
        switches = artifact_switches(missing)
        # The methodologies that build every missing artifact (structured's
        # graph: not raptor's tree).
        builders = [
            m.value for m, p in METHODOLOGY_PROFILES.items() if missing <= p.artifacts
        ] or [m.value for m in METHODOLOGY_PROFILES]
        how = (
            "ingest with "
            + " and ".join(f"{key}: true" for key in switches)
            + ": "
            + rebuild_advice("them", scopes)
            if switches
            else "run ingestion with indexing.methodologies naming one of "
            + ", ".join(builders)
            + "."
        )
        raise MethodologyNotIndexedError(
            f"Search strategy '{strategy.value}' reads the "
            f"{', '.join(sorted(a.value for a in missing))} of the index "
            f"namespace '{namespace}', which it does not hold; {how}"
        )
    assert methodology is not None  # serves() serves a strategy without one
    raise MethodologyNotIndexedError(
        not_indexed_message(
            strategy,
            methodology,
            artifacts,
            namespace,
            chain.config,
            source_scopes=scopes,
        )
    )


def rebuild_advice(what: str, source_scopes: Sequence[str] | None) -> str:
    """How a run adds ``what`` (the artifacts of a methodology) to a
    namespace holding ``source_scopes`` (its build record's; None when it
    names none): by a rebuild from the corpus of its one source scope,
    which reuses the stored extractions. A namespace of several is never
    rebuilt from one corpus (ingestion refuses: it would delete the others)."""
    if source_scopes and len(source_scopes) > 1:
        return (
            "the namespace holds the documents of the source scopes "
            f"{', '.join(source_scopes)}, and adding a methodology rebuilds "
            "it from one corpus, which ingestion refuses while it holds "
            "others: ingest each corpus into an index namespace of its own "
            "(processing.document_parsing.namespace), which extracts it "
            "again, or rebuild the namespace from one corpus with "
            "indexing.reset: true, deleting the others."
        )
    if source_scopes:
        scope = source_scopes[0]
        return (
            f"re-run ingestion over the corpus of the source scope '{scope}' "
            "(documents given through insert_documents: "
            "DataIngestionPipeline.run over a directory holding each of them "
            "as a file named by its id, with "
            f"processing.document_parsing.source_scope: '{scope}'). With the "
            "doc-status registry the namespace is rebuilt once from its "
            f"stored extractions, so only the model calls that build {what} "
            "are new."
        )
    return (
        "re-run ingestion over the namespace's corpus. With the doc-status "
        "registry a namespace of one source scope is rebuilt once from its "
        f"stored extractions, so only the model calls that build {what} are "
        "new; one that also holds other source scopes is not (ingestion "
        "refuses: the rebuild would delete them), so ingest into an index "
        "namespace of its own or rebuild with indexing.reset: true. Documents "
        "given through insert_documents are rebuilt by "
        "DataIngestionPipeline.run over a directory holding each of them as "
        "a file named by its id, in their source scope."
    )


def not_indexed_message(
    strategy: SearchStrategy,
    methodology: Methodology,
    artifacts: frozenset[IndexArtifact],
    namespace: str,
    config: Config,
    *,
    source_scopes: Sequence[str] | None = None,
) -> str:
    """Why ``strategy`` is refused, what the namespace (holding
    ``artifacts`` for the documents of ``source_scopes``, its build
    record's) serves instead and how to add ``methodology``."""
    held = methodologies_holding(artifacts)
    serving = [
        s.value
        for s in SearchStrategy
        if s is not SearchStrategy.AUTO and _reads(s, artifacts, config)
    ]
    holds = ", ".join(m.value for m in held) or "no methodology"
    instead = f"; its strategies: {', '.join(serving)}, or auto" if serving else ""
    missing = METHODOLOGY_PROFILES[methodology].required - artifacts
    if _EXTRACTION not in stages_for(missing):
        # Built from the stored text units (the summary tree): no rebuild.
        # A run without the methodology selected is refused, so the command
        # names it.
        listed = [m.value for m in config.indexing.methodologies]
        selected = ",".join(dict.fromkeys([*listed, methodology.value]))
        how = (
            "re-run ingestion (run-ingestion --methodologies "
            f"{selected}): what {methodology.value} adds is built from the "
            "stored text units, with no re-extraction."
        )
    elif source_scopes and len(source_scopes) > 1:
        how = rebuild_advice(f"what {methodology.value} adds", source_scopes)
    elif _EXTRACTION not in stages_for(artifacts):
        # The build record names no extraction: the namespace was never
        # extracted (a first build's cost), or its last run left extraction
        # out of its enabled stages, which keeps the stored graph and
        # extraction records (the next run reuses them). The record cannot
        # tell the two apart.
        how = (
            "re-run ingestion. Its build record names no extracted graph: in a "
            "namespace whose text units were never extracted, every text unit "
            "is extracted (the cost of a first build); one whose last run left "
            "graph extraction out of its enabled stages still holds its graph "
            "and stored extractions, which the run reuses, so only the text "
            "units changed since are extracted."
        )
    else:
        how = rebuild_advice(f"what {methodology.value} adds", source_scopes)
    # A wrapper reads its base's methodology: name the base and its setting,
    # and the bases the namespace serves, which need no ingestion.
    base = wrapped_strategy(strategy, config)
    over = rebase = ""
    if base is not strategy:
        setting, choices = _base_setting(strategy, config)
        over = f" (over its base '{base.value}', {setting})"
        served = [
            choice
            for choice in choices
            if choice in SearchStrategy._value2member_map_
            and _reads(SearchStrategy(choice), artifacts, config)
        ]
        if served:
            rebase = (
                f" It serves '{strategy.value}' over the base "
                + " or ".join(f"'{b}'" for b in served)
                + f" ({setting}: {served[0]}), with no ingestion."
            )
    # A switch this config turns off would leave the methodology unbuilt
    # (ingestion warns and builds the rest): the advice names it.
    switches = artifact_switches(missing & config.artifacts_switched_off)
    enable = (
        " with "
        + " and ".join(f"{key}: true" for key in switches)
        + f" (false turns off what {methodology.value} reads)"
        if switches
        else ""
    )
    return (
        f"Search strategy '{strategy.value}'{over} reads the {methodology.value} "
        f"methodology, which the index namespace '{namespace}' does not hold "
        f"(it holds {holds}{instead}).{rebase} To add {methodology.value}, "
        f"include it in indexing.methodologies{enable} and {how}"
    )


def _base_setting(
    strategy: SearchStrategy, config: Config
) -> tuple[str, tuple[str, ...]]:
    """The setting naming the base of the wrapper ``strategy`` and its
    choices: ``search.<strategy>_search.base``, which its
    ``StrategySpec.wraps`` reads (a registry test pins it for every
    wrapper)."""
    section = getattr(config.search, f"{strategy.value}_search", None)
    field = type(section).model_fields.get("base") if section is not None else None
    choices = get_args(field.annotation) if field is not None else ()
    return f"search.{strategy.value}_search.base", choices


def _reads(
    strategy: SearchStrategy, artifacts: frozenset[IndexArtifact], config: Config
) -> bool:
    """Whether ``strategy`` is registered and a namespace holding
    ``artifacts`` serves it (``strategy_registry.serves``)."""
    try:
        get_strategy_spec(strategy)
    except ValueError:
        return False
    return serves(strategy, artifacts, config)


class NamespaceSummary(BaseModel):
    """What an index namespace holds and how it is searched, as every
    surface describes it (``run-describe``'s ``describe_namespace``, the MCP
    server's ``kg_describe_schema``): ``summarize_namespace``'s fields."""

    exists: bool = Field(
        default=True,
        description="Whether anything was ingested under it (an index of it "
        "is live); one that does not exist holds nothing, whatever the config "
        "builds",
    )
    artifacts: list[str] = Field(description="The index artifacts it holds")
    artifacts_from: Literal["build_record", "config"] = Field(
        description="Where artifacts comes from: the build record, or, without "
        "one that names them, what a run of the config builds"
    )
    methodologies: list[str] = Field(
        description="The methodologies whose required artifacts it holds"
    )
    strategies: list[str] = Field(
        description="The search strategies it serves (auto aside; any can be "
        "named explicitly)"
    )
    auto_routes: list[str] = Field(
        description="The strategies auto routes among on it "
        "(search.auto_routable_strategies it serves, else the fallback)"
    )


def summarize_namespace(
    holdings: NamespaceHoldings, config: Config, *, exists: bool = True
) -> dict[str, Any]:
    """``NamespaceSummary``'s fields for a namespace holding ``holdings``;
    one that does not ``exists`` holds no artifact, methodology or
    strategy (not what a run of the config would build there)."""
    if not exists:
        return {
            "exists": False,
            "artifacts": [],
            "artifacts_from": holdings.source,
            "methodologies": [],
            "strategies": [],
            "auto_routes": [],
        }
    try:
        routes = [
            s.value for s in routable_strategies(config, holdings.routable_artifacts)
        ]
    except MethodologyNotIndexedError:
        routes = []
    return {
        "exists": True,
        "artifacts": sorted(a.value for a in holdings.artifacts),
        "artifacts_from": holdings.source,
        "methodologies": [m.value for m in holdings.methodologies],
        "strategies": [
            s.value
            for s in servable_strategies(holdings.artifacts, config)
            if s is not SearchStrategy.AUTO
        ],
        "auto_routes": routes,
    }


def servable_strategies(
    artifacts: frozenset[IndexArtifact], config: Config
) -> list[SearchStrategy]:
    """The strategies a namespace holding ``artifacts`` serves, ``auto``
    first when any other is (it routes among them)."""
    served = [
        s
        for s in SearchStrategy
        if s is not SearchStrategy.AUTO and _reads(s, artifacts, config)
    ]
    return [SearchStrategy.AUTO, *served] if served else []
