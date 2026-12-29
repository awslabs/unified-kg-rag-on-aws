# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Describe an index namespace, and export its graph (``run-describe``).

Prints what the namespace of ``--namespace`` holds: its methodologies and the
search strategies they serve, why it is due for a rebuild under the config
(``rebuild_due``), each index with its item count and embedding model, the
build record of the last ingestion run and the doc-status registry's
records (``application.storage.inspection.describe_namespace``).
With ``--output-path`` it also writes the namespace's graph, streamed from
the vector store, as JSON Lines or GraphML, with a census of the graph
store's vertices and edges (``export_graph``). With ``--entity`` it looks
up one entity instead, and with ``--max-hops`` walks its neighbours: the
records the MCP server's ``kg_get_entity`` and ``kg_neighbors`` return,
through the same tools (``mcp_tools.KnowledgeGraphTools``). It calls no
model.
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import sys
from pathlib import Path
from types import ModuleType
from typing import TYPE_CHECKING, Any

from unified_kg_rag.application.bootstrap import build_providers
from unified_kg_rag.application.cli.config_args import (
    add_config_arguments,
    exit_on_config_error,
    load_cli_config,
)
from unified_kg_rag.application.cli.conventions import (
    EXIT_CODES,
    EXIT_FAILURE,
    EXIT_INTERRUPTED,
    EXIT_USAGE,
    ArgumentParser,
    add_output_format_argument,
    exits_on_sigterm,
    failed,
    json_output,
    print_json,
    refuse_overwrites,
    setup_cli_logging,
    usage_error,
)
from unified_kg_rag.application.cli.display import console, markup_safe
from unified_kg_rag.application.cli.help_text import doc_epilog
from unified_kg_rag.application.cli.lazy import lazy_names
from unified_kg_rag.application.cli.preflight import (
    missing_endpoints_error,
    missing_extras_error,
)
from unified_kg_rag.application.cli.provider_args import (
    add_provider_arguments,
)
from unified_kg_rag.application.cli.query_args import (
    add_namespace_argument,
    positive_int,
)
from unified_kg_rag.application.config import load_cli_dotenv
from unified_kg_rag.application.storage.inspection import (
    EXPORT_FORMATS,
    NamespaceDescription,
    describe_namespace,
    export_graph,
    ingested_namespaces,
)
from unified_kg_rag.domain.ingestion.rebuild_due import RebuildRemedy
from unified_kg_rag.domain.models import DocStatus, RetrieverRole
from unified_kg_rag.shared import ConfigurationError, get_logger
from unified_kg_rag.shared.exceptions import IndexNotFoundError, classify
from unified_kg_rag.shared.logging import log_error

if TYPE_CHECKING:
    from unified_kg_rag.application.cli.mcp_tools import (
        EntityToolResult,
        KnowledgeGraphTools,
        NeighborsToolResult,
    )
    from unified_kg_rag.application.retrieval.rag_chain import GraphRAGChain

logger = get_logger(__name__)


def _chain_module() -> ModuleType:
    from unified_kg_rag.application.retrieval import rag_chain

    return rag_chain


def _tools_module() -> ModuleType:
    from unified_kg_rag.application.cli import mcp_tools

    return mcp_tools


# Imported on first use (--entity): --help, a refused command line and a
# description of the namespace load no chain.
__getattr__, _load_lookup = lazy_names(
    globals(), {"GraphRAGChain": _chain_module, "KnowledgeGraphTools": _tools_module}
)


def _build_parser() -> argparse.ArgumentParser:
    parser = ArgumentParser(
        allow_abbrev=False,
        description=(
            "Describe an index namespace (methodologies, servable strategies, "
            "indices, build record, registry) and optionally export its graph."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=doc_epilog(
            "guides/inspect.md",
            "run-describe --config-path config.yaml --namespace tenant_a\n"
            "  run-describe --config-path config.yaml --namespace tenant_a "
            "--output-path graph.graphml --export-format graphml\n"
            "  run-describe --config-path config.yaml --namespace tenant_a "
            '--entity "Acme Robotics" --max-hops 1',
        ),
    )
    add_namespace_argument(
        parser,
        "Namespace to describe (default: the config's "
        "processing.document_parsing.namespace, else 'default'). --suffix is "
        "its deprecated alias",
    )
    parser.add_argument(
        "--output-path",
        type=Path,
        help="Also export the namespace's graph to this file (entities, "
        "relationships, communities, claims, summary nodes, with the text "
        "units and documents they cite). An existing file is refused unless --force, "
        "and so are the --config-path file and the schema file the config "
        "loads, always",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Let --output-path replace an existing file (never the "
        "--config-path file or the schema file the config loads)",
    )
    parser.add_argument(
        "--export-format",
        choices=EXPORT_FORMATS,
        default="jsonl",
        help="Export format: jsonl (one record per line, every stored field "
        "but the vectors), graphml (entities as nodes, relationships as "
        "edges, communities as nodes linked to their parent) or nquads (the "
        "entities and relationships as RDF, each statement in the named "
        "graph of every document that states it; reads back as a kind: rdf "
        "seed graph)",
    )
    parser.add_argument(
        "--max-items",
        type=positive_int,
        help="Export at most this many items of each kind (default: all); a "
        "sample export takes no graph-store census",
    )
    parser.add_argument(
        "--include-text",
        action="store_true",
        help="Export each text unit's text too (jsonl only)",
    )
    parser.add_argument(
        "--documents",
        type=_statuses,
        metavar="STATUSES",
        default=(),
        help="Also list the doc-status registry's documents of these "
        "comma-separated statuses (failed, quarantined, pending, processed): "
        "file, status, error_info, failure, retry and attempt counts, the "
        "pipeline id that wrote the record and when (needs "
        "providers.doc_status.enabled)",
    )
    lookup = parser.add_argument_group("entity lookup")
    lookup.add_argument(
        "--entity",
        metavar="NAME|ID",
        help="Look up one entity instead of describing the namespace: by its "
        "id, else its exact name, else the closest names (a lexical search), "
        "as the MCP server's kg_get_entity does; prints the entities found",
    )
    lookup.add_argument(
        "--max-hops",
        type=positive_int,
        help="With --entity, print the entities within this many hops of it "
        "and the relationships among them, as kg_neighbors does (at most "
        "mcp.max_hops)",
    )
    lookup.add_argument(
        "--limit",
        type=positive_int,
        help="With --entity, the most entities (default 5, at most "
        "mcp.max_top_k) or, with --max-hops, neighbours (default 20, at most "
        "mcp.max_neighbors) to print",
    )
    add_config_arguments(parser)
    add_output_format_argument(parser)
    add_provider_arguments(parser)
    return parser


async def lookup_entity(
    chain: GraphRAGChain,
    entity: str,
    *,
    namespace: str | None = None,
    max_hops: int | None = None,
    limit: int | None = None,
) -> EntityToolResult | NeighborsToolResult:
    """``entity`` (an id, else a name) looked up in ``namespace`` through the
    MCP tools: ``kg_get_entity``'s result, or with ``max_hops``
    ``kg_neighbors``'.  An id is tried first; a value that is no entity's id
    is a name (exact, else the closest names)."""
    _load_lookup()
    tools = KnowledgeGraphTools(chain, namespace=namespace)
    by_id = await tools.get_entity(entity_id=entity, limit=1)
    key = "entity_id" if by_id.match == "id" and by_id.records else "name"
    found: dict[str, Any] = {key: entity}
    if max_hops is None:
        return await tools.get_entity(**found, limit=limit)
    return await tools.neighbors(**found, max_hops=max_hops, limit=limit)


def _print_lookup(result: EntityToolResult | NeighborsToolResult) -> None:
    start = getattr(result, "entity", None)
    if not result.records and start is None:
        console.print(
            f"[yellow]No entity matched in namespace {result.namespace}[/yellow]"
        )
        return
    if start is not None:
        console.print(
            f"[bold]{markup_safe(start.name or start.source_id or '?')}[/bold] "
            f"({result.match} match)"
        )
    else:
        console.print(f"Entities ({result.match} match):")
    for record in result.records:
        hops = record.attributes.get("hops")
        where = f" [{hops} hop{'s' if hops != 1 else ''}]" if hops else ""
        console.print(
            f"  {record.rank}. {record.kind}: "
            f"{markup_safe(record.name or record.source_id or '?')}{where}"
        )
    if result.truncated:
        console.print(f"[yellow]{result.omitted} more left out[/yellow]")


async def _lookup(config: Any, args: argparse.Namespace) -> Any:
    _load_lookup()
    chain = GraphRAGChain(config=config, providers=build_providers(config))
    try:
        return await lookup_entity(
            chain,
            args.entity,
            namespace=args.namespace,
            max_hops=args.max_hops,
            limit=args.limit,
        )
    finally:
        await chain.aclose()


def _statuses(value: str) -> tuple[DocStatus, ...]:
    """argparse ``type`` of ``--documents``: registry statuses."""
    try:
        return tuple(
            dict.fromkeys(
                DocStatus(part.strip().lower())
                for part in value.split(",")
                if part.strip()
            )
        )
    except ValueError:
        raise argparse.ArgumentTypeError(
            f"invalid statuses {value!r} (choose from "
            f"{', '.join(s.value for s in DocStatus)})"
        ) from None


def _print(description: NamespaceDescription) -> None:
    # The registry namespace adds indexing.additional_suffix and the
    # store tag to the namespace's name; shown only when it does.
    registry = (
        ""
        if description.namespace == description.suffix
        else f" (registry namespace {description.namespace})"
    )
    console.print(f"[bold]Namespace[/bold] {description.suffix}{registry}")
    build = description.build or {}
    if build:
        console.print(
            f"Last build: {build.get('mode')} run {build.get('pipeline_id')} at "
            f"{build.get('built_at')}, {build.get('documents')} documents"
        )
    elif description.exists:
        console.print(
            "[yellow]Last build: no build record (a store rejected it, or a "
            "build from before records): queries take the namespace to hold "
            "what their config builds until a run writes one[/yellow]"
        )
    else:
        console.print(
            "[yellow]No index: no build finished in this namespace; the "
            "doc-status registry's records below show how far one got[/yellow]"
        )
    origin = (
        "" if description.artifacts_from == "build_record" else " (from the config)"
    )
    console.print(
        f"Methodologies{origin}: {', '.join(description.methodologies) or 'none'}"
    )
    console.print(f"Strategies: {', '.join(description.strategies) or 'none'}")
    console.print(f"auto routes to: {', '.join(description.auto_routes) or 'none'}")
    if description.report_coverage is not None:
        console.print(f"Community reports: {description.report_coverage.detail}")
    for reason in description.rebuild:
        remedy = (
            "rebuild with indexing.reset: true"
            if reason.remedy is RebuildRemedy.RESET
            else "applied by the next run"
        )
        console.print(
            f"[yellow]Rebuild due ({reason.kind.value}, {remedy}): "
            f"{markup_safe(reason.detail)}[/yellow]"
        )
    for index in description.indices:
        if index.index is None:
            console.print(f"  {index.kind}: no index")
            continue
        model = (
            f", {index.embedding_model_id} ({index.embedding_dimension})"
            if index.embedding_model_id
            else ""
        )
        console.print(f"  {index.kind}: {index.documents} items{model}")
    if description.registry is not None:
        counts = ", ".join(
            f"{n} {status}" for status, n in description.registry.items()
        )
        console.print(f"Doc-status registry: {counts or 'no record'}")
    elif description.registry_unavailable is not None:
        console.print(
            "[yellow]Doc-status registry: unavailable "
            f"({markup_safe(description.registry_unavailable)})[/yellow]"
        )
    for document in description.documents or ():
        console.print(
            f"  {markup_safe(document.file_path or document.doc_id)}: "
            f"{document.status.value}, failures {document.failure_count}, "
            f"retries {document.retry_count}, attempts {document.attempt_count}, "
            f"written by {markup_safe(document.written_by or '-')} at "
            f"{document.updated_at or '-'}"
            + (f": {markup_safe(document.error_info)}" if document.error_info else "")
        )


@exits_on_sigterm
def main() -> int:
    load_cli_dotenv()
    args = _build_parser().parse_args()
    as_json = json_output(args)
    try:
        with exit_on_config_error():
            config = load_cli_config(args)
        setup_cli_logging(config, args)
        refuse_overwrites(
            [("--output-path", args.output_path)],
            force=args.force,
            config_path=args.config_path,
            config=config,
        )
        # A walk reads the graph store; the rest reads the vector store (an
        # export's census goes without the graph store).
        roles = {RetrieverRole.DOCUMENT}
        if args.max_hops:
            roles.add(RetrieverRole.GRAPH)
        if error := missing_extras_error(
            config, seeds=False
        ) or missing_endpoints_error(config, roles, "run-describe"):
            usage_error(error)
        if args.entity is None and (args.max_hops or args.limit):
            usage_error("--max-hops and --limit look up an entity: give --entity")
        if args.entity is not None and (args.output_path is not None or args.documents):
            usage_error(
                "--entity looks up one entity: not with --output-path or " "--documents"
            )
        if args.entity is not None:
            try:
                found = asyncio.run(_lookup(config, args))
            except Exception as e:  # noqa: BLE001 - reported by its class
                # As run-rag reports a query's: a namespace that holds no
                # index or graph, or a bound past the mcp limits, exits 2.
                if EXIT_CODES[classify(e)] == EXIT_USAGE:
                    usage_error(e)
                raise
            if as_json:
                print_json(found.model_dump(mode="json"))
            else:
                _print_lookup(found)
            return 0
        if args.documents and not config.doc_status_enabled:
            usage_error(
                "--documents lists the doc-status registry's documents: set "
                "providers.doc_status.enabled"
            )
        description = describe_namespace(
            config, args.namespace, documents=args.documents
        )
        # A namespace without an index is still described when the registry
        # holds records of it: a failed first build, whose documents
        # --documents lists. With neither, or to export, it is refused.
        if not description.exists and (
            not description.registry or args.output_path is not None
        ):
            # As run-rag names a query on it: with the namespaces ingested.
            usage_error(
                IndexNotFoundError(
                    f"The index namespace '{description.namespace}' holds no "
                    "index: check --namespace (or the config's namespace).",
                    ingested=ingested_namespaces(config),
                )
            )
        exported = None
        if args.output_path is not None:
            exported = export_graph(
                config,
                args.output_path,
                namespace=description.suffix,
                format=args.export_format,
                max_items=args.max_items,
                include_text=args.include_text,
                overwrite=True,  # refuse_overwrites checked it
            )
        if as_json:
            print_json(
                {
                    **description.model_dump(mode="json"),
                    "export": exported.model_dump(mode="json") if exported else None,
                }
            )
        else:
            _print(description)
            if exported is not None:
                console.print(
                    f"Exported {exported.counts} to {exported.path}"
                    + (
                        f" (cut at --max-items: {', '.join(exported.truncated)})"
                        if exported.truncated
                        else ""
                    )
                )
                if (census := exported.graph) is not None:
                    console.print(
                        markup_safe(
                            f"Graph store: {census.vertices.count} vertices "
                            f"{census.vertices.by_type}, {census.edges.count} "
                            f"edges {census.edges.by_type}"
                        )
                    )
                elif exported.graph_unavailable is not None:
                    console.print(
                        "[yellow]Graph store: unavailable, no census "
                        f"({markup_safe(exported.graph_unavailable)})[/yellow]"
                    )
        return 0
    except KeyboardInterrupt:
        logger.warning("Describe interrupted by user.")
        raise SystemExit(EXIT_INTERRUPTED) from None
    except ConfigurationError as e:
        log_error(logger, logging.ERROR, "Describe input error: %s", error=e)
        return failed(EXIT_USAGE, e)
    except Exception as e:  # noqa: BLE001 - logged, exit code
        # The one rule of every surface (log_error): a store that could not
        # be reached with its text, an unexpected failure's type and where it
        # happened (a store's error may quote a document; text at DEBUG).
        log_error(logger, logging.ERROR, "Describe failed: %s", error=e)
        return failed(EXIT_FAILURE, e)


if __name__ == "__main__":
    sys.exit(main())
