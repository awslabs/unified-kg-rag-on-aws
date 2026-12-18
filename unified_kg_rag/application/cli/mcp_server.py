# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""The MCP binding of the read-only tools (the ``mcp`` extra).

:func:`build_mcp_server` registers :class:`~.mcp_tools.KnowledgeGraphTools`'
methods as tools of the official MCP SDK's ``MCPServer``, with input
schemas bounded by the ``mcp`` settings and read-only annotations
(docs/design.md#84-agent-access-the-read-only-mcp-server). The SDK is
imported when a server is built, so this module loads without the extra;
building one without it raises ``ConfigurationError`` naming the extra.

Annotations are evaluated here (no ``from __future__ import annotations``):
the tool signatures are built at run time from the settings, and the SDK
reads them as objects.
"""

import asyncio
import importlib.util
import inspect
import json
import logging
from collections.abc import Awaitable, Callable
from typing import TYPE_CHECKING, Annotated, Any, Literal, cast

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    TypeAdapter,
    ValidationError,
    WithJsonSchema,
    create_model,
)
from structlog.contextvars import bound_contextvars

from unified_kg_rag import __version__
from unified_kg_rag.application.cli.mcp_tools import (
    UNTRUSTED_NOTE,
    AnswerRecords,
    AnswerToolResult,
    ChunksToolResult,
    EntityToolResult,
    KnowledgeGraphTools,
    NeighborsToolResult,
    ProgressReport,
    SchemaToolResult,
    SearchToolResult,
    describe_error,
    reporting_progress,
)
from unified_kg_rag.application.cli.trusted_identity import (
    TrustedIdentity,
    header_identity,
    unauthorized,
)
from unified_kg_rag.application.retrieval.rag_chain import (
    GraphRAGChain,
    validation_message,
)
from unified_kg_rag.domain.models import Methodology, QueryLimits, SearchType
from unified_kg_rag.domain.models.config import McpServerConfig
from unified_kg_rag.shared import get_logger
from unified_kg_rag.shared.exceptions import (
    ConfigurationError,
    ErrorClass,
    query_failure_ids,
)
from unified_kg_rag.shared.extras import extra_hint
from unified_kg_rag.shared.logging import log_error
from unified_kg_rag.shared.query_stop import process_stopping

if TYPE_CHECKING:
    from mcp.server.mcpserver import MCPServer

logger = get_logger(__name__)

SERVER_NAME = "unified-kg-rag"
MCP_EXTRA_HINT = f"The MCP server needs {extra_hint('mcp')}."

_Scalar = str | int | float | bool
_Range = dict[Literal["gt", "gte", "lt", "lte"], str | int | float]
FilterValue = _Scalar | list[_Scalar] | _Range
# The filters argument: an object, its values published as FilterValue and
# checked as every surface checks them (GraphRAGChain.check_filter_values),
# so a malformed value is an [invalid_filter] with the one message, not
# pydantic's union text as an [invalid_argument].
Filters = Annotated[
    dict[str, Any] | None,
    WithJsonSchema(TypeAdapter(dict[str, FilterValue] | None).json_schema()),
]


def _sdk() -> tuple[Any, Any, Any]:
    """``MCPServer``, ``ToolAnnotations`` and ``ToolError`` of the SDK.

    Raises:
        ConfigurationError: The ``mcp`` extra is not installed.
    """
    try:
        from mcp.server.mcpserver import MCPServer
        from mcp.server.mcpserver.exceptions import ToolError
        from mcp.types import ToolAnnotations
    except ImportError as e:
        raise ConfigurationError(MCP_EXTRA_HINT) from e
    return MCPServer, ToolAnnotations, ToolError


def _host_entry(host: str) -> str:
    """``host`` as a ``Host`` header names it, any port (``[::1]:*``)."""
    bare = host.strip("[]")
    return f"[{bare}]:*" if ":" in bare else f"{bare}:*"


def loopback_hosts(host: str) -> list[str]:
    """The ``Host`` values a server bound to the loopback ``host`` accepts:
    that address and the usual loopback names, any port."""
    return list(
        dict.fromkeys([_host_entry(host), "127.0.0.1:*", "localhost:*", "[::1]:*"])
    )


def named_hosts(names: list[str]) -> list[str]:
    """The ``Host`` values that accept each of ``names`` (host names or
    addresses without a port, as ``--allowed-host`` takes them) on any port
    or none: ``mcp.internal`` gives ``mcp.internal`` and ``mcp.internal:*``,
    ``fd00::1`` gives ``[fd00::1]`` and ``[fd00::1]:*``."""
    entries: list[str] = []
    for name in names:
        any_port = _host_entry(name.strip().lower())
        entries += [any_port.removesuffix(":*"), any_port]
    return list(dict.fromkeys(entries))


def host_origins(hosts: list[str]) -> list[str]:
    """The ``Origin`` values naming ``hosts`` (``Host`` values): ``http://``
    and ``https://`` of each."""
    return [f"{scheme}://{entry}" for entry in hosts for scheme in ("http", "https")]


def _security(
    allowed_hosts: list[str] | None, allowed_origins: list[str] | None
) -> Any:
    """The SDK's ``TransportSecuritySettings``: the ``Host`` (and
    ``Origin``) checks on with ``allowed_hosts``, off without. Passed
    explicitly, since the SDK turns its own loopback-only check on for an
    unset host, which refuses every proxied request."""
    from mcp.server.transport_security import TransportSecuritySettings

    if allowed_hosts is None:
        return TransportSecuritySettings(enable_dns_rebinding_protection=False)
    origins = allowed_origins
    if origins is None:
        origins = host_origins(allowed_hosts)
    return TransportSecuritySettings(
        enable_dns_rebinding_protection=True,
        allowed_hosts=list(allowed_hosts),
        allowed_origins=list(origins),
    )


def _post_only(app: Any, path: str) -> Any:
    """``app`` answering 405 to anything but POST on ``path``: a stateless
    server has no session to delete and no stream to resume, and a GET
    would otherwise hold an event stream open for as long as the client
    keeps it."""

    async def guarded(scope: dict[str, Any], receive: Any, send: Any) -> None:
        if (
            scope.get("type") == "http"
            and scope.get("path", "").rstrip("/") == path.rstrip("/")
            and scope.get("method") != "POST"
        ):
            await send(
                {
                    "type": "http.response.start",
                    "status": 405,
                    "headers": [(b"allow", b"POST"), (b"content-length", b"0")],
                }
            )
            await send({"type": "http.response.body", "body": b""})
            return
        await app(scope, receive, send)

    return guarded


# The health-check path and answer of an Amazon Bedrock AgentCore Runtime
# container.
HEALTH_PATH = "/ping"
_HEALTHY = json.dumps({"status": "Healthy"}).encode()


def _health_check(app: Any) -> Any:
    """``app`` answering ``GET /ping`` itself with 200 and
    ``{"status": "Healthy"}``, before any other check: the health checks of
    a host such as AgentCore Runtime carry no caller's header, so a server
    with a trusted identity header refused them (401) and the host took it
    for unhealthy. Only that path and method: everything else, the MCP
    endpoint included, goes through ``app``'s checks."""

    async def checked(scope: dict[str, Any], receive: Any, send: Any) -> None:
        if (
            scope.get("type") == "http"
            and scope.get("method") == "GET"
            and scope.get("path") == HEALTH_PATH
        ):
            await send(
                {
                    "type": "http.response.start",
                    "status": 200,
                    "headers": [
                        (b"content-type", b"application/json"),
                        (b"content-length", str(len(_HEALTHY)).encode()),
                    ],
                }
            )
            await send({"type": "http.response.body", "body": _HEALTHY})
            return
        await app(scope, receive, send)

    return checked


# The most body bytes read to tell a header-less request is a JSON-RPC ping
# (``{"jsonrpc": "2.0", "id": 1, "method": "ping"}`` is 46): a longer one is
# no ping and goes to the identity check, which refuses it.
_PING_BODY_LIMIT = 1024


def _is_ping(body: bytes) -> bool:
    """Whether ``body`` is one JSON-RPC request whose method is exactly
    ``ping``, with no params (or empty ones): not a batch, not a
    notification of another method, nothing else beside it."""
    try:
        message = json.loads(body)
    except (UnicodeDecodeError, ValueError):
        return False
    return (
        isinstance(message, dict)
        and message.get("jsonrpc") == "2.0"
        and message.get("method") == "ping"
        and set(message) <= {"jsonrpc", "id", "method", "params"}
        and message.get("params") in (None, {})
    )


async def _read_body(receive: Any, limit: int) -> tuple[list[Any], bytes, bool]:
    """The request's first messages, up to ``limit`` body bytes: the
    messages read, the body they hold and whether it goes on past them."""
    messages: list[Any] = []
    body = b""
    while True:
        message = await receive()
        messages.append(message)
        if message.get("type") != "http.request":
            return messages, body, False
        body += message.get("body", b"")
        more = bool(message.get("more_body"))
        if not more or len(body) > limit:
            return messages, body, more


def _replaying(messages: list[Any], receive: Any) -> Any:
    """``receive`` with ``messages`` (already read) given back first."""
    pending = list(messages)

    async def replay() -> Any:
        if pending:
            return pending.pop(0)
        return await receive()

    return replay


def _ping_without_identity(checked: Any, app: Any, *, header: str, path: str) -> Any:
    """``checked`` (``app`` behind the trusted identity check), but a POST
    to ``path`` without a valid identity header whose body is one JSON-RPC
    ``ping`` (:func:`_is_ping`) goes to ``app`` unchecked: AgentCore
    Runtime's health ping (``POST /mcp``) carries no caller's header, and a
    ping reads nothing. Every other request, a batch holding a ping
    included, is checked as before; one with a valid header is not read
    here."""

    async def guarded(scope: dict[str, Any], receive: Any, send: Any) -> None:
        if (
            scope.get("type") != "http"
            or scope.get("method") != "POST"
            or scope.get("path") != path
            or isinstance(header_identity(scope.get("headers") or (), header), str)
        ):
            await checked(scope, receive, send)
            return
        messages, body, more = await _read_body(receive, _PING_BODY_LIMIT)
        replay = _replaying(messages, receive)
        if not more and len(body) <= _PING_BODY_LIMIT and _is_ping(body):
            await app(scope, replay, send)
            return
        await checked(scope, replay, send)

    return guarded


# The JSON-RPC error code of a call the server's shutdown cut (JSON-RPC
# 2.0 leaves -32000 to -32099 to the server's own errors).
SHUTDOWN_ERROR_CODE = -32000


def _cancelled_on_disconnect(app: Any) -> Any:
    """``app`` cancelled when its HTTP client disconnects: the SDK answers
    a stateless JSON POST only once its tool call returns and does not watch
    the connection meanwhile, so a client that left would otherwise hold its
    call slot (``mcp.max_concurrent_calls``) until its query ended. Its
    request messages are read here and handed on; an ``http.disconnect``
    cancels the request, whose tool call is cancelled with it. A failure
    of ``app`` is raised as it is, not in the task group's
    ``ExceptionGroup``.

    A request the server's shutdown cancels (past its graceful-shutdown
    limit, or at a second ``Ctrl-C``) before its answer started is answered
    ``503`` with a JSON-RPC error naming the shutdown
    (:data:`SHUTDOWN_ERROR_CODE`, the request's id), not the bare ``500``
    the ASGI server sends for a cancelled request."""
    import anyio

    async def cancellable(scope: dict[str, Any], receive: Any, send: Any) -> None:
        if scope.get("type") != "http":
            await app(scope, receive, send)
            return
        handed, messages = anyio.create_memory_object_stream[dict[str, Any]](
            max_buffer_size=float("inf")
        )
        body: list[bytes] = []
        started = False

        async def sending(message: dict[str, Any]) -> None:
            nonlocal started
            if message["type"] == "http.response.start":
                started = True
            await send(message)

        failure: BaseException | None = None
        try:
            async with handed, messages, anyio.create_task_group() as group:

                async def watch() -> None:
                    while True:
                        message = await receive()
                        if message["type"] == "http.request":
                            body.append(message.get("body", b""))
                        await handed.send(message)
                        if message["type"] == "http.disconnect":
                            group.cancel_scope.cancel()
                            return

                async def serve() -> None:
                    await app(scope, messages.receive, sending)
                    group.cancel_scope.cancel()

                group.start_soon(watch)
                group.start_soon(serve)
        except asyncio.CancelledError:
            if not started and process_stopping():
                await _answer_shutdown(send, b"".join(body))
            raise
        except BaseExceptionGroup as failed:
            if len(failed.exceptions) != 1:
                raise
            failure = failed.exceptions[0]
        if failure is not None:
            # Raised outside the handler: its cause and context are its own.
            raise failure

    return cancellable


async def _answer_shutdown(send: Any, request: bytes) -> None:
    """Answer a request the server's shutdown cut: ``503`` with a JSON-RPC
    error naming it, under the ``request``'s id when it has one."""
    try:
        parsed = json.loads(request)
    except ValueError:
        parsed = None
    request_id = parsed.get("id") if isinstance(parsed, dict) else None
    body = json.dumps(
        {
            "jsonrpc": "2.0",
            "id": request_id,
            "error": {
                "code": SHUTDOWN_ERROR_CODE,
                "message": "The server is shutting down: the call was stopped "
                "before it answered; call again once it is back",
            },
        }
    ).encode()
    await send(
        {
            "type": "http.response.start",
            "status": 503,
            "headers": [
                (b"content-type", b"application/json"),
                (b"content-length", str(len(body)).encode()),
            ],
        }
    )
    await send({"type": "http.response.body", "body": body})


def build_mcp_app(
    chain: GraphRAGChain | KnowledgeGraphTools,
    *,
    namespace: str | None = None,
    settings: McpServerConfig | None = None,
    allowed_hosts: list[str] | None = None,
    allowed_origins: list[str] | None = None,
    path: str = "/mcp",
    trusted_identity_header: str | None = None,
) -> Any:
    """A stateless streamable-HTTP ASGI application of
    :func:`build_mcp_server`'s server, to mount in a host application
    behind an authenticating proxy.

    ``trusted_identity_header`` (off by default): every request must carry
    that one header, which its queries take as their ``user_id``, or is
    refused with 401 (``application.cli.trusted_identity``). Set it only
    behind a proxy that authenticates every request and removes or
    overwrites any copy of the header a client sends.

    ``allowed_hosts`` (``Host`` values such as ``"mcp.example.com"`` or
    ``"127.0.0.1:*"``) turns the SDK's ``Host``/``Origin`` checks on, with
    ``allowed_origins`` (default: ``http://`` and ``https://`` of each
    host); without it they are off, as behind a proxy that forwards its own
    ``Host``. Only POST reaches the server (405 otherwise), and ``GET
    /ping`` answers 200 ``{"status": "Healthy"}`` before every check, for a
    host's health check (AgentCore Runtime's); with
    ``trusted_identity_header``, a POST whose body is one JSON-RPC ``ping``
    needs no header either (AgentCore's MCP health ping). Run the
    application's lifespan (any ASGI server does); the caller closes the
    chain.

    Raises:
        ConfigurationError: The ``mcp`` extra is not installed.
    """
    server = build_mcp_server(chain, namespace=namespace, settings=settings)
    app = server.streamable_http_app(
        streamable_http_path=path,
        stateless_http=True,
        json_response=True,
        transport_security=_security(allowed_hosts, allowed_origins),
    )
    served = _cancelled_on_disconnect(app)
    if trusted_identity_header is not None:
        served = _ping_without_identity(
            TrustedIdentity(
                served, header=trusted_identity_header, refuse=unauthorized
            ),
            served,
            header=trusted_identity_header,
            path=path,
        )
    return _health_check(_post_only(served, path))


def mcp_extra_error() -> str | None:
    """The message naming the ``mcp`` extra when its SDK is not installed,
    else ``None`` (a CLI checks it before building a chain)."""
    try:
        missing = importlib.util.find_spec("mcp") is None
    except (ImportError, ValueError):
        missing = True
    return MCP_EXTRA_HINT if missing else None


def _parameter(name: str, annotation: Any, default: Any) -> inspect.Parameter:
    return inspect.Parameter(
        name, inspect.Parameter.KEYWORD_ONLY, default=default, annotation=annotation
    )


def _tool_function(
    name: str,
    parameters: list[inspect.Parameter],
    returns: type[BaseModel],
    run: Callable[..., Awaitable[BaseModel]],
    tool_error: type[Exception],
    namespaces: list[str],
) -> Callable[..., Awaitable[BaseModel]]:
    """An async function with the signature the SDK publishes as the
    tool's input schema, calling ``run``. A caller-correctable error keeps
    its message; any other is logged here with its traceback and reaches
    the caller as a generic message (``describe_error``).

    It checks the arguments itself (``arguments_model``, which refuses an
    unknown one: ``kg_neighbors`` with ``depth`` for ``max_hops`` ran with
    the default), so a refused one is an ``[invalid_argument]`` naming each
    field and why, not pydantic's text; :func:`_check_arguments_in_tool`
    makes the SDK hand them over unchecked."""
    checker = _arguments_metadata(name, parameters)

    async def tool(**arguments: Any) -> BaseModel:
        # The SDK's request context (``ctx``): a caller that asked for
        # progress (a progressToken) is sent the call's steps.
        with reporting_progress(_progress_reporter(arguments.pop("ctx", None))):
            return await checked_run(arguments)

    async def checked_run(arguments: dict[str, Any]) -> BaseModel:
        try:
            checked = checker.validate_arguments(arguments)
        except ValidationError as e:
            raise tool_error(
                f"[{ErrorClass.INVALID_ARGUMENT.value}] {validation_message(e)}"
            ) from None
        try:
            return await run(**checked)
        except Exception as e:  # noqa: BLE001 - raised on as a tool error
            message, expected = describe_error(e, namespaces)
            if not expected:
                # Under the ids the caller's message names (query_id).
                with bound_contextvars(**query_failure_ids(e)):
                    log_error(
                        logger, logging.ERROR, "MCP tool %s failed: %s", name, error=e
                    )
            raise tool_error(message) from None

    from mcp.server.mcpserver.context import Context

    tool.__name__ = name
    tool.__signature__ = inspect.Signature(  # type: ignore[attr-defined]
        [*parameters, _parameter("ctx", Context, None)], return_annotation=returns
    )
    # The SDK finds the parameter it injects its Context into by the type
    # hints, not the signature; the published schema leaves it out
    # (_check_arguments_in_tool publishes arguments_model's).
    tool.__annotations__ = {"ctx": Context}
    tool.arguments_model = checker.arg_model  # type: ignore[attr-defined]
    return tool


def _progress_reporter(ctx: Any) -> ProgressReport | None:
    """How to send the caller of the request ``ctx`` is the context of a
    step of its call (an MCP progress notification, ``report_progress``),
    when it asked for them (its ``_meta.progressToken``); else None."""
    from mcp.shared.jsonrpc_dispatcher import progress_token_from_params

    try:
        params = ctx.request_context.params if ctx is not None else None
    except ValueError:  # a Context outside a request
        return None
    if progress_token_from_params(params) is None:
        return None
    step = 0

    async def report(message: str) -> None:
        nonlocal step
        step += 1
        await ctx.report_progress(step, None, message)

    return report


def _arguments_metadata(name: str, parameters: list[inspect.Parameter]) -> Any:
    """The SDK's ``FuncMetadata`` (its JSON pre-parse of a list sent as a
    string, its validation) over a model of ``parameters`` that refuses an
    unknown argument."""
    from mcp.server.mcpserver.utilities.func_metadata import (
        ArgModelBase,
        FuncMetadata,
    )

    class _Strict(ArgModelBase):
        model_config = ConfigDict(arbitrary_types_allowed=True, extra="forbid")

    fields: dict[str, Any] = {
        p.name: (
            p.annotation,
            ... if p.default is inspect.Parameter.empty else p.default,
        )
        for p in parameters
    }
    model = create_model(f"{name}Arguments", __base__=_Strict, **fields)
    return FuncMetadata(arg_model=model)


def _check_arguments_in_tool(server: Any, name: str) -> None:
    """Publish the tool ``name``'s input schema as its function checks it
    (``additionalProperties: false``) and have the SDK pass the arguments
    through unchecked: the SDK's own check ignores an unknown argument and
    answers a wrong one with pydantic's text. The SDK has no public
    accessor for a registered tool (``mcp`` is pinned below 3)."""
    from mcp.server.mcpserver.utilities.func_metadata import ArgModelBase

    class _Unchecked(ArgModelBase):
        model_config = ConfigDict(extra="allow")

        def model_dump_one_level(self) -> dict[str, Any]:
            return dict(self.model_extra or {})

    registered = server._tool_manager.get_tool(name)
    registered.parameters = registered.fn.arguments_model.model_json_schema(
        by_alias=True
    )
    registered.fn_metadata.arg_model = _Unchecked


def _descriptions(tools: KnowledgeGraphTools) -> dict[str, str]:
    namespaces = ", ".join(tools.namespaces)
    return {
        "kg_search": (
            "Search the knowledge graph index for supporting content: ranked "
            "chunks of documents and graph items (entities, relationships, "
            "community reports), each with its chunk id, text, relevance "
            "score, source document and the entities it cites. Retrieval "
            "only, no answer. The query may be in any language."
        ),
        "kg_answer": (
            "Answer a question from the knowledge graph index (retrieval and "
            "a generated answer): the answer first, whether it abstained "
            "because the index does not cover the question, then the sources "
            "it cites (records: all for every source it saw, none for "
            "none), the steps it was given without (degraded: a partial "
            "answer) and the model usage. For a follow-up question, pass the "
            "conversation so far as history (the server keeps none). Costs "
            "model calls; prefer kg_search when you write the answer yourself."
        ),
        "kg_get_entity": (
            "Look up entities of the knowledge graph by id, IRI or name (give "
            "one). A name matches exactly first, else the closest names; "
            "'match' says which."
        ),
        "kg_neighbors": (
            "The entities within max_hops of one entity (by id, IRI or name) "
            "and the relationships among them, with the chunks and documents "
            "they come from."
        ),
        "kg_get_chunks": (
            "Read chunks (text units) by id, as other records list them "
            "(chunk_id, text_unit_ids): each chunk's text, source document, "
            "path in the corpus, pages and the filters its document carries. "
            "Ids that name no chunk are listed in 'missing'. No model call."
        ),
        "kg_describe_schema": (
            "What the index namespace holds: its methodologies, the search "
            "strategies kg_search and kg_answer can run, its last build, the "
            "entity and relationship types of its extraction schema, the "
            f"filter keys a search may give and the server's limits. Namespaces: "
            f"{namespaces}."
        ),
    }


def build_mcp_server(
    chain: GraphRAGChain | KnowledgeGraphTools,
    *,
    namespace: str | None = None,
    settings: McpServerConfig | None = None,
) -> "MCPServer[Any]":
    """An MCP server serving ``chain``'s index read-only.

    Args:
        chain: The chain to query (its config's ``mcp`` section bounds the
            tools), or tools already built over one.
        namespace: The namespace served (default: the config's
            ``processing.document_parsing.namespace``, else ``default``).
        settings: The ``mcp`` settings, if not the chain config's.

    Returns:
        The SDK's ``MCPServer``: ``run("stdio")`` serves one agent over
        stdio, ``streamable_http_app()`` an ASGI application to mount
        behind an authenticating proxy. The caller closes the chain.

    Raises:
        ConfigurationError: The ``mcp`` extra is not installed, or the
            settings are inconsistent (``mcp.strategies`` with ``auto``
            routing outside them).
    """
    server_class, annotations_class, tool_error = _sdk()
    tools = (
        chain
        if isinstance(chain, KnowledgeGraphTools)
        else KnowledgeGraphTools(chain, namespace=namespace, settings=settings)
    )
    limits = tools.settings
    server = server_class(
        SERVER_NAME,
        title="Unified KG RAG (read-only)",
        version=__version__,
        instructions=(
            "Read-only tools over a knowledge-graph RAG index (methodologies "
            f"{', '.join(m.value for m in Methodology)}): search it, ask it, "
            "look up entities, walk their neighbourhood and read the chunks a "
            f"record cites. Namespace: {tools.namespace}. " + UNTRUSTED_NOTE
        ),
    )
    read_only = annotations_class(
        read_only_hint=True,
        destructive_hint=False,
        idempotent_hint=True,
        open_world_hint=False,
    )
    descriptions = _descriptions(tools)
    strategies = tuple(s.value for s in tools.strategies)
    namespace_parameter = (
        [
            _parameter(
                "namespace",
                Annotated[
                    Literal[tuple(tools.namespaces)] | None,
                    Field(
                        description=(
                            f"The index namespace to read (default "
                            f"{tools.namespace})"
                        )
                    ),
                ],
                None,
            )
        ]
        if len(tools.namespaces) > 1
        else []
    )

    def top_k_parameter(text: str) -> inspect.Parameter:
        return _parameter(
            "top_k",
            Annotated[int, Field(ge=1, le=limits.max_top_k, description=text)],
            min(10, limits.max_top_k),
        )

    query_parameters = [
        _parameter(
            "query",
            Annotated[
                str,
                Field(
                    min_length=1,
                    max_length=limits.max_query_chars,
                    description="The question or search text, in any language",
                ),
            ],
            inspect.Parameter.empty,
        ),
        _parameter(
            "strategy",
            Annotated[
                Literal[strategies] | None,
                Field(
                    description=(
                        "The search strategy (default "
                        f"{tools.default_strategy.value}; kg_describe_schema "
                        "lists those the namespace holds)"
                    )
                ),
            ],
            None,
        ),
        _parameter(
            "search_type",
            Annotated[
                Literal[tuple(t.value for t in SearchType)] | None,
                Field(
                    description=(
                        "hybrid (BM25 and vector, fused), lexical or vector "
                        f"(default {tools.chain.config.search.search_type.value}, the "
                        "server's search.search_type)"
                    )
                ),
            ],
            None,
        ),
        top_k_parameter(
            "The most records returned, each kind keeping its share of the "
            "strategy's results (kinds the reranker scored together compete "
            "by score)"
        ),
        _parameter(
            "filters",
            Annotated[
                Filters,
                Field(
                    description=(
                        "Attribute filters (key: value, a list of values, or a "
                        "range of gt/gte/lt/lte); kg_describe_schema lists the "
                        "keys. They narrow the search only"
                    )
                ),
            ],
            None,
        ),
        _parameter(
            "limits",
            Annotated[
                QueryLimits | None,
                Field(
                    description=(
                        "Lower this call's limits: deadline_seconds, "
                        "max_model_calls, max_input_tokens (the server's own "
                        "are the ceiling; a call past one fails with "
                        "limit_exceeded, or the steps that did not fit are "
                        "left out, listed in degraded; kg_answer abstains, "
                        "abstention_reason query_limit, when the answer "
                        "call itself does not fit)"
                    )
                ),
            ],
            None,
        ),
        *namespace_parameter,
    ]
    turn_chars = limits.max_response_chars

    class HistoryTurn(BaseModel):
        """One earlier message of the caller's conversation (an unknown key
        is refused, as every argument is)."""

        model_config = ConfigDict(extra="forbid")

        role: Literal["user", "assistant"] = Field(
            description="Who wrote it: the user, or the assistant"
        )
        content: str = Field(
            max_length=turn_chars,
            description="The message text (an earlier answer as returned)",
        )

    answer_top_k = top_k_parameter(
        "The strategy's base retrieval width; the answer's context is wider "
        "(records: all lists it)"
    )
    answer_parameters = [
        *(answer_top_k if p.name == "top_k" else p for p in query_parameters),
        _parameter(
            "history",
            Annotated[
                list[HistoryTurn] | None,
                Field(
                    max_length=tools.max_history_turns,
                    description=(
                        "The conversation so far, oldest turn first, to answer "
                        "a follow-up question from (the server keeps none); "
                        "screened by the input guardrail as the query is"
                    ),
                ),
            ],
            None,
        ),
        _parameter(
            "records",
            Annotated[
                AnswerRecords,
                Field(
                    description=(
                        "Which supporting records to return after the answer: "
                        "cited (the sections the answer cites; the first few "
                        "when it cites none), all (every source the answer "
                        "model saw and the model-written sections it may "
                        "cite) or none"
                    ),
                ),
            ],
            "cited",
        ),
    ]
    entity_parameters = [
        _parameter(
            key,
            Annotated[
                str | None,
                Field(max_length=limits.max_query_chars, description=text),
            ],
            None,
        )
        for key, text in (
            ("id", "The entity id (as other results give it)"),
            ("name", "The entity name, in any language"),
            ("iri", "The entity IRI (seed graphs, ontologies)"),
        )
    ]

    def bounded(name: str, high: int, default: int, text: str) -> inspect.Parameter:
        return _parameter(
            name,
            Annotated[int, Field(ge=1, le=high, description=text)],
            min(default, high),
        )

    async def search(**kw: Any) -> SearchToolResult:
        return await tools.search(**kw)

    async def answer(**kw: Any) -> AnswerToolResult:
        return await tools.answer(**kw)

    async def get_entity(**kw: Any) -> EntityToolResult:
        return await tools.get_entity(entity_id=kw.pop("id", None), **kw)

    async def neighbors(**kw: Any) -> NeighborsToolResult:
        return await tools.neighbors(entity_id=kw.pop("id", None), **kw)

    async def get_chunks(**kw: Any) -> ChunksToolResult:
        return await tools.get_chunks(**kw)

    async def describe(**kw: Any) -> SchemaToolResult:
        return await tools.describe_schema(**kw)

    specs: dict[str, tuple[list[inspect.Parameter], type[BaseModel], Any]] = {
        "kg_search": (query_parameters, SearchToolResult, search),
        "kg_answer": (answer_parameters, AnswerToolResult, answer),
        "kg_get_entity": (
            [
                *entity_parameters,
                bounded("limit", limits.max_top_k, 5, "Entities to return"),
                *namespace_parameter,
            ],
            EntityToolResult,
            get_entity,
        ),
        "kg_neighbors": (
            [
                *entity_parameters,
                bounded("max_hops", limits.max_hops, 1, "Hops to walk"),
                bounded(
                    "limit", limits.max_neighbors, 20, "Neighbours (and relationships)"
                ),
                *namespace_parameter,
            ],
            NeighborsToolResult,
            neighbors,
        ),
        "kg_get_chunks": (
            [
                _parameter(
                    "ids",
                    Annotated[
                        list[
                            Annotated[
                                str,
                                Field(min_length=1, max_length=limits.max_query_chars),
                            ]
                        ],
                        Field(
                            min_length=1,
                            max_length=limits.max_top_k,
                            description=(
                                "The chunk ids (a record's chunk_id or "
                                "text_unit_ids)"
                            ),
                        ),
                    ],
                    inspect.Parameter.empty,
                ),
                _parameter(
                    "filters",
                    Annotated[
                        Filters,
                        Field(
                            description=(
                                "Attribute filters, as kg_search takes them: a "
                                "chunk they exclude is listed in missing"
                            )
                        ),
                    ],
                    None,
                ),
                *namespace_parameter,
            ],
            ChunksToolResult,
            get_chunks,
        ),
        "kg_describe_schema": (namespace_parameter, SchemaToolResult, describe),
    }
    for name in limits.tools:
        parameters, returns, run = specs[name]
        server.add_tool(
            _tool_function(
                name, parameters, returns, run, tool_error, tools.namespaces
            ),
            name=name,
            description=f"{descriptions[name]} {UNTRUSTED_NOTE}",
            annotations=read_only,
            structured_output=True,
        )
        _check_arguments_in_tool(server, name)
    return cast("MCPServer[Any]", server)
