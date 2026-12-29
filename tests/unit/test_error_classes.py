# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""One classification of a query failure, one table per surface.

Each surface classified errors by its own ``isinstance`` list: an
``InvalidFilterError`` exited 2 from ``run-rag`` and 1 from ``run-eval``, a
``--suffix`` nothing was ingested under exited 1 under ``ignore_errors``
(the docs promise 2), and the console lost the kind of an absorbed failure.
``classify(exc)`` is the one rule; ``EXIT_CODES`` (the CLIs), the MCP
server's caller classes and the console's kind map its classes. A model
server that cannot be reached is its own class, named with its provider
kind and ``base_url``.
"""

from __future__ import annotations

import asyncio
import inspect
import socket
import sys
from collections.abc import Callable
from typing import Any

import httpx
import pytest
from langchain_core.output_parsers import StrOutputParser
from urllib3 import exceptions as urllib3_exc

from tests.fixtures.url_credentials import userinfo_url
from unified_kg_rag.adapters.llm.chain_factory import (
    create_json_output_parser,
    create_robust_xml_output_parser,
    setup_chain,
)
from unified_kg_rag.adapters.llm.reachability import (
    is_unreachable_error,
    model_unreachable_error,
)
from unified_kg_rag.application.cli import run_evaluation, run_rag_chain
from unified_kg_rag.application.cli.console.ask import _error_kind
from unified_kg_rag.application.cli.conventions import EXIT_CODES
from unified_kg_rag.application.cli.mcp_tools import (
    describe_error,
)
from unified_kg_rag.domain.models import Config
from unified_kg_rag.domain.prompts import GraphExtractionPrompt
from unified_kg_rag.shared import exceptions as x
from unified_kg_rag.shared.exceptions import INTERNAL_ERROR_MESSAGE

pytestmark = pytest.mark.unit

_CASES: list[tuple[BaseException, x.ErrorClass, int, bool]] = [
    # (error, class, CLI exit code, message for an MCP caller)
    (x.InvalidFilterError("f"), x.ErrorClass.INVALID_FILTER, 2, True),
    (x.InvalidArgumentError("a"), x.ErrorClass.INVALID_ARGUMENT, 2, True),
    # A document id to fix, as an argument is (it was a failure, exit 1).
    (x.DocumentNotFoundError("d"), x.ErrorClass.INVALID_ARGUMENT, 2, True),
    (x.MethodologyNotIndexedError("m"), x.ErrorClass.NOT_INDEXED, 2, True),
    (x.IndexNotFoundError("i"), x.ErrorClass.INDEX_NOT_FOUND, 2, True),
    (x.ConfigurationError("c"), x.ErrorClass.CONFIGURATION, 2, False),
    (x.SchemaSourceError("s"), x.ErrorClass.CONFIGURATION, 2, False),
    (x.StoreAccessDeniedError("denied"), x.ErrorClass.CONFIGURATION, 2, False),
    (x.QueryTimeoutError("t", timeout_seconds=1), x.ErrorClass.TIMEOUT, 1, True),
    (
        x.UsageLimitExceededError("u", limit="max_model_calls", value=3),
        x.ErrorClass.LIMIT_EXCEEDED,
        1,
        True,
    ),
    (x.StoreConnectionError("down"), x.ErrorClass.STORE_UNREACHABLE, 1, False),
    (x.StoreTimeoutError("slow"), x.ErrorClass.STORE_UNREACHABLE, 1, False),
    (x.ModelUnreachableError("m"), x.ErrorClass.MODEL_UNREACHABLE, 1, False),
    # Two conditions of what was failure, named (an additive change).
    (x.ModelCapacityError("throttled"), x.ErrorClass.RESOURCE_EXHAUSTED, 1, True),
    (x.LLMContentFilteredError("filtered"), x.ErrorClass.CONTENT_REFUSED, 1, True),
    (x.GuardrailError("g"), x.ErrorClass.FAILURE, 1, False),
    (RuntimeError("r"), x.ErrorClass.FAILURE, 1, False),
]


@pytest.mark.parametrize(
    ("error", "error_class", "exit_code", "callers"),
    _CASES,
    ids=[type(c[0]).__name__ for c in _CASES],
)
def test_every_surface_reads_one_classification(
    error: BaseException, error_class: x.ErrorClass, exit_code: int, callers: bool
) -> None:
    assert x.classify(error) is error_class
    assert EXIT_CODES[error_class] == exit_code
    assert describe_error(error)[1] is callers
    # The MCP message starts with the class, the stable key a caller reads.
    message = describe_error(error)[0]
    assert message.startswith(f"[{error_class.value}] ")
    if not callers:
        # The class's own masked text: an unreachable store or a
        # refused setting is no "unexpected error", and names no endpoint.
        assert message == f"[{error_class.value}] {x.masked_error_text(error_class)}"
        assert ("unexpected error" in message) is (error_class is x.ErrorClass.FAILURE)
    # The console's kind is the class (its page names each).
    assert _error_kind(error if isinstance(error, Exception) else Exception()) == (
        error_class.value
    )
    # One rule for the text each surface shows: an MCP caller sees what it
    # can act on, the console's operator all but an unexpected failure's.
    assert x.shows_error_text(error_class, "caller") is callers
    assert x.shows_error_text(error_class, "operator") is (
        error_class is not x.ErrorClass.FAILURE
    )
    assert x.shown_error_text(error, audience="operator") == (
        INTERNAL_ERROR_MESSAGE
        if error_class is x.ErrorClass.FAILURE
        else x.error_text(error)
    )


def test_the_former_name_is_the_same_class_and_warns() -> None:
    # Decision D14: deprecated, removed with the other deprecated names.
    from unified_kg_rag.shared.utils.deprecation import REMOVED_IN

    with pytest.warns(DeprecationWarning, match=f"removed in {REMOVED_IN}"):
        assert x.ToolArgumentError is x.InvalidArgumentError
    with pytest.warns(DeprecationWarning, match="InvalidArgumentError"):
        from unified_kg_rag.shared.exceptions import ToolArgumentError
    assert ToolArgumentError is x.InvalidArgumentError
    with pytest.raises(AttributeError):
        x.NoSuchError  # noqa: B018


def test_every_class_has_an_exit_code() -> None:
    assert set(EXIT_CODES) == set(x.ErrorClass)
    assert x.error_class_of("index_not_found") is x.ErrorClass.INDEX_NOT_FOUND
    assert x.error_class_of(None) is x.ErrorClass.FAILURE
    assert x.error_class_of("unknown") is x.ErrorClass.FAILURE


# What each class meant before the one class table: the
# derived views keep every value.
_SURFACES = {
    # class: (exit code, console HTTP status, caller's fault, caller sees text)
    "invalid_filter": (2, 400, True, True),
    "invalid_argument": (2, 400, True, True),
    "not_indexed": (2, 404, True, True),
    "index_not_found": (2, 404, True, True),
    "configuration": (2, 400, False, False),
    "timeout": (1, 504, False, True),
    "limit_exceeded": (1, 422, True, True),
    "store_unreachable": (1, 503, False, False),
    "model_unreachable": (1, 503, False, False),
    "failure": (1, 500, False, False),
    # Two named conditions of what was failure (an additive change).
    "content_refused": (1, 422, False, True),
    "resource_exhausted": (1, 503, False, True),
}


def test_every_surface_reads_the_one_class_table() -> None:
    from unified_kg_rag.application.cli.console.server import HTTP_STATUS

    assert {c.value for c in x.ErrorClass} == set(_SURFACES)
    for error_class in x.ErrorClass:
        exit_code, status, caller, caller_text = _SURFACES[error_class.value]
        assert EXIT_CODES[error_class] == error_class.exit_code == exit_code
        assert HTTP_STATUS[error_class] == error_class.http_status == status
        assert error_class.is_caller_error is caller
        assert x.shows_error_text(error_class, "caller") is caller_text
        assert x.shows_error_text(error_class, "operator") is (
            error_class is not x.ErrorClass.FAILURE
        )


def test_every_class_s_masked_text_says_what_the_class_means() -> None:
    # One masked text served every class a caller may not read,
    # "an unexpected error", also for the expected outcome of an
    # unreachable store.
    meanings = {
        x.ErrorClass.CONFIGURATION: "configuration",
        x.ErrorClass.STORE_UNREACHABLE: "store",
        x.ErrorClass.MODEL_UNREACHABLE: "model server",
        x.ErrorClass.FAILURE: "unexpected error",
    }
    for error_class in x.ErrorClass:
        masked = x.masked_error_text(error_class)
        if x.shows_error_text(error_class, "caller"):
            continue
        assert meanings[error_class] in masked
        assert ("retry later" in masked) is error_class.name.endswith("UNREACHABLE")
    assert set(meanings) == {
        c for c in x.ErrorClass if not x.shows_error_text(c, "caller")
    }


def test_the_docs_class_table_matches_the_one_class_table() -> None:
    # docs/reference/exit-codes-and-json.md:
    # | `class` | Raised as | exit | HTTP | retryable |
    import re
    from pathlib import Path

    page = Path(__file__).parents[2] / "docs" / "reference" / "exit-codes-and-json.md"
    rows = {}
    for line in page.read_text().splitlines():
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cells) == 5 and re.fullmatch(r"`[a-z_]+`", cells[0]):
            exit_code = re.match(r"`(\d+)`", cells[2])
            status = re.match(r"`(\d+)`", cells[3])
            if exit_code and status:
                rows[cells[0].strip("`")] = (
                    int(exit_code[1]),
                    int(status[1]),
                    cells[4] == "yes",
                )
    assert rows == {
        c.value: (c.exit_code, c.http_status, c.retryable) for c in x.ErrorClass
    }


def _openai_timeout() -> BaseException:
    openai = pytest.importorskip("openai")
    request = httpx.Request("POST", "http://localhost:8000/v1/chat/completions")
    timeout: BaseException = openai.APITimeoutError(request=request)
    return timeout


def _raised_from(error: BaseException, cause: BaseException) -> BaseException:
    try:
        raise error from cause
    except BaseException as e:  # noqa: BLE001 - the chained error
        return e


def _ollama_connect_error() -> BaseException:
    # How the Ollama client raises it (ollama._client: ``except
    # httpx.ConnectError: raise ConnectionError(...) from None``).
    try:
        try:
            raise httpx.ConnectError("All connection attempts failed")
        except httpx.ConnectError:
            raise ConnectionError("Failed to connect to Ollama") from None
    except ConnectionError as e:
        return e


def test_the_ollama_clients_refused_connection_is_unreachable() -> None:
    # The real client's chain, not a stand-in: a refused connection is named
    # as the ModelUnreachableError of the configured server.
    ollama = pytest.importorskip("ollama")

    def refuse(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("All connection attempts failed", request=request)

    client = ollama.Client(
        host="http://127.0.0.1:9", transport=httpx.MockTransport(refuse)
    )
    with pytest.raises(ConnectionError) as raised:
        client.chat(model="synthetic-chat", messages=[{"role": "user", "content": "x"}])
    assert type(raised.value) is ConnectionError
    assert is_unreachable_error(raised.value)
    from unified_kg_rag.adapters.llm.reachability import named_model_error

    assert isinstance(
        named_model_error(raised.value, Config()), x.ModelUnreachableError
    )


@pytest.mark.parametrize(
    ("error", "unreachable"),
    [
        (httpx.ConnectError("All connection attempts failed"), True),
        (httpx.ConnectTimeout("timed out"), True),
        (httpx.ReadTimeout("no answer"), False),
        (ConnectionRefusedError(111, "refused"), True),
        # The Ollama client's own "Failed to connect to Ollama", raised
        # during httpx's ConnectError (``from None`` keeps it the context).
        (_ollama_connect_error(), True),
        # langchain-aws's for a stream that ended without messageStop: the
        # server was reached.
        (
            ConnectionError(
                "Incomplete Bedrock response stream: missing messageStop event."
            ),
            False,
        ),
        (ConnectionResetError("dropped"), False),
        (urllib3_exc.NewConnectionError(None, "Failed to establish"), True),
        (socket.gaierror(-2, "Name or service not known"), True),
        # A store's is the store's, whatever it was raised from.
        (
            _raised_from(x.StoreConnectionError("down"), ConnectionRefusedError()),
            False,
        ),
        # The query embedding wraps the client's error.
        (
            _raised_from(
                x.EmbeddingModelError("Query embedding failed"),
                _ollama_connect_error(),
            ),
            True,
        ),
        # A query limit that passed while a connect timed out (the first
        # chunk's window is the client's connect timeout too) is the
        # limit's: the query timed out, its server was not found down.
        (
            _raised_from(
                x.QueryTimeoutError("no first chunk within 1 s", timeout_seconds=1.0),
                httpx.ConnectTimeout("timed out"),
            ),
            False,
        ),
        (ValueError("bad"), False),
    ],
)
def test_an_unreachable_model_server_is_told_apart(
    error: BaseException, unreachable: bool
) -> None:
    assert is_unreachable_error(error) is unreachable


def test_a_model_clients_own_error_is_named_a_language_model_error() -> None:
    # Regression (rv24): ainvoke on a failing model raised Ollama's raw
    # ResponseError or httpx's RemoteProtocolError / ReadTimeout, not the
    # ModelError the API documents.
    from unified_kg_rag.adapters.llm.reachability import named_model_error

    class ResponseError(Exception):  # ollama's, with its status
        status_code = 404

    config = Config()
    for raw in (
        ResponseError("model 'x' not found"),
        httpx.RemoteProtocolError("peer closed connection"),
        httpx.ReadTimeout("timed out"),
    ):
        named = named_model_error(raw, config)
        assert isinstance(named, x.LanguageModelError), raw
        assert type(raw).__name__ in str(named)
    assert isinstance(
        named_model_error(httpx.ConnectError("refused"), config),
        x.ModelUnreachableError,
    )
    for kept in (RuntimeError("a bug"), x.StoreConnectionError("down"), KeyError("k")):
        assert named_model_error(kept, config) is kept


def test_a_model_read_timeout_is_named_as_one_to_the_operator() -> None:
    # rv44 query low: a model that sent nothing within its read timeout
    # read "The call failed with an unexpected error" on the console.
    from botocore.exceptions import ReadTimeoutError
    from urllib3 import exceptions as urllib3_exc

    from unified_kg_rag.adapters.llm.reachability import named_model_error

    config = Config()
    config.search.model_timeout_seconds = 12.5
    openai_timeout = _openai_timeout()
    for raw in (
        httpx.ReadTimeout("timed out"),
        openai_timeout,
        ReadTimeoutError(endpoint_url="https://bedrock-runtime.test"),
        urllib3_exc.ReadTimeoutError(None, "/", "Read timed out."),
    ):
        named = named_model_error(raw, config)
        assert isinstance(named, x.LanguageModelError), raw
        assert named.__cause__ is raw
        shown = x.shown_error_text(named, audience="operator")
        assert shown != INTERNAL_ERROR_MESSAGE, raw
        assert "timed out" in shown
        assert "search.model_timeout_seconds, 12.5 s" in shown
        # An MCP caller still sees no model server's detail.
        assert x.shown_error_text(named, audience="caller") == INTERNAL_ERROR_MESSAGE
    # A connect timeout is a server that could not be reached.
    assert isinstance(
        named_model_error(httpx.ConnectTimeout("timed out"), config),
        x.ModelUnreachableError,
    )


def test_the_pull_hint_names_a_catalog_embedding_model_by_its_id() -> None:
    # A catalog id (an EmbeddingModelId member) read as its enum
    # name, "EmbeddingModelId.EMBED_V4", in the models to pull.
    config = Config(
        backend="local",
        models={
            "default": "chat-m",
            "embedding": {"model_id": "cohere.embed-v4:0", "dimension": 1024},
        },
    )
    message = str(model_unreachable_error(httpx.ConnectError("refused"), config))
    assert "chat-m, cohere.embed-v4:0" in message
    assert "EmbeddingModelId" not in message


@pytest.mark.parametrize(
    ("transport_error", "unreachable"),
    [
        (httpx.ConnectError, True),
        (httpx.ConnectTimeout, True),
        (httpx.ReadTimeout, False),
        (httpx.ReadError, False),
        (httpx.RemoteProtocolError, False),
    ],
)
def test_the_openai_clients_error_is_unreachable_when_no_connection_was_made(
    transport_error: type[httpx.TransportError], unreachable: bool
) -> None:
    # The client raises one connection error for all of them.
    assert is_unreachable_error(_openai_client_error(transport_error)) is unreachable


def test_the_message_names_each_server_and_how_to_start_it() -> None:
    config = Config(
        backend="local",
        models={
            "default": "chat-m",
            "embedding": {"model_id": "emb-m", "dimension": 8},
        },
    )
    config.providers.embedding.kind = "openai_compatible"
    config.providers.embedding.base_url = "http://10.0.0.5:8000/v1"
    error = model_unreachable_error(httpx.ConnectError("refused"), config)
    message = str(error)
    assert isinstance(error, x.ModelUnreachableError)
    assert "providers.llm (ollama at http://localhost:11434)" in message
    assert "providers.embedding (openai_compatible at http://10.0.0.5:8000/v1)" in (
        message
    )
    assert "ollama serve" in message and "chat-m" in message
    # The embedder is no Ollama server's model to pull.
    assert "emb-m" not in message
    assert model_unreachable_error(error, config) is error
    config = Config()
    bedrock = model_unreachable_error(httpx.ConnectError("x"), config)
    runtime = f"https://bedrock-runtime.{config.aws.bedrock_region}.amazonaws.com"
    assert f"providers.llm and providers.embedding (bedrock at {runtime})" in str(
        bedrock
    )
    assert "ollama" not in str(bedrock)
    # The key a config file (or a UKR__ variable) sets it by.
    assert "aws.bedrock.region_name" in str(bedrock)


def test_the_message_names_a_server_without_the_credentials_of_its_url() -> None:
    # Regression (rv24): the message, logged, printed in run-rag's JSON,
    # returned to MCP callers and sent in the failure notification, held
    # the base_url's userinfo and query.
    config = Config(backend="local", models={"default": "chat-m"})
    config.providers.llm.kind = "openai_compatible"
    # A fake credential the test checks gets stripped.
    url = userinfo_url("http://127.0.0.1:9/v1?api-key=QQQ", user="alice")
    config.providers.llm.base_url = url
    message = str(model_unreachable_error(httpx.ConnectError("refused"), config))
    assert "providers.llm (openai_compatible at http://127.0.0.1:9/v1)" in message
    assert "alice" not in message and "secret" not in message
    assert "QQQ" not in message


def test_a_bedrock_server_is_named_by_its_endpoint_not_a_base_url() -> None:
    # Regression (v23 B6): backend local with the models on bedrock named
    # "bedrock at http://localhost:11434", the local preset's base_url.
    from botocore.exceptions import EndpointConnectionError

    config = Config(backend="local")
    config.providers.llm.kind = config.providers.embedding.kind = "bedrock"
    config.aws.bedrock.region_name = "us-west-2"
    runtime = model_unreachable_error(
        EndpointConnectionError(
            endpoint_url="https://bedrock-runtime.us-west-2.amazonaws.com/model/x"
        ),
        config,
    )
    assert "(bedrock at https://bedrock-runtime.us-west-2.amazonaws.com)" in str(
        runtime
    )
    assert "11434" not in str(runtime)
    # Another Bedrock endpoint (the control plane): the one that failed.
    control = model_unreachable_error(
        EndpointConnectionError(
            endpoint_url="https://bedrock.us-west-9.amazonaws.com/"
        ),
        config,
    )
    assert "(bedrock at https://bedrock.us-west-9.amazonaws.com)" in str(control)


def test_the_message_names_the_server_the_connection_failed_to_reach() -> None:
    # Regression (rv8 retrieval low): with only the language model server
    # down, the message named the embedding server too.
    config = Config(
        backend="local",
        models={
            "default": "chat-m",
            "embedding": {"model_id": "emb-m", "dimension": 8},
        },
    )
    config.providers.embedding.kind = "openai_compatible"
    config.providers.embedding.base_url = "http://10.0.0.5:8000/v1"

    def refused(url: str) -> httpx.ConnectError:
        return httpx.ConnectError("refused", request=httpx.Request("POST", url))

    llm = str(
        model_unreachable_error(refused("http://localhost:11434/api/chat"), config)
    )
    assert "providers.llm (ollama at http://localhost:11434)" in llm
    assert "providers.embedding" not in llm
    assert "chat-m" in llm and "emb-m" not in llm
    embedding = str(
        model_unreachable_error(refused("http://10.0.0.5:8000/v1/embeddings"), config)
    )
    assert "providers.embedding (openai_compatible" in embedding
    assert "providers.llm" not in embedding and "ollama serve" not in embedding
    # A URL no configured server has: every one is named.
    other = str(model_unreachable_error(refused("http://elsewhere:1/x"), config))
    assert "providers.llm" in other and "providers.embedding" in other


@pytest.mark.parametrize(
    ("error_class", "exit_code"),
    [("index_not_found", 2), ("invalid_filter", 2), ("model_unreachable", 1)],
)
async def test_run_rag_exits_by_the_class_of_an_absorbed_failure(
    mocker: Any, capsys: pytest.CaptureFixture[str], error_class: str, exit_code: int
) -> None:
    # Regression (rv7 unify #9): under processing.ignore_errors the chain
    # answers its error answer, and a --suffix nothing was ingested under
    # exited 1 where the docs promise 2.
    from unified_kg_rag.application.retrieval.rag_chain import RAGInput

    runner = object.__new__(run_rag_chain.RAGChainRunner)
    runner.args = run_rag_chain.CommandLineInterface._setup_arguments().parse_args(
        ["-q", "hi", "--suffix", "tenant-b"]
    )
    runner.metrics_sink = mocker.MagicMock()
    output = mocker.MagicMock()
    output.model_dump.return_value = {
        "answer": "error",
        "metadata": {
            "error": True,
            "error_type": "SomeError",
            "error_class": error_class,
        },
        "search_results": {"metadata": {"error": "No indices found for 'tenant-b'"}},
    }
    runner.rag_chain = mocker.MagicMock()
    runner.rag_chain.ainvoke = mocker.AsyncMock(return_value=output)
    if exit_code == 2:
        with pytest.raises(SystemExit) as exited:
            await runner._run_query(RAGInput(query="hi"))
        assert exited.value.code == 2
        assert "No indices found for 'tenant-b'" in capsys.readouterr().err
    else:
        result = await runner._run_query(RAGInput(query="hi"))
        assert result["success"] is False and result["exit_code"] == 1
        assert result["error_type"] == "SomeError"
        assert result["error"] == "No indices found for 'tenant-b'"


def test_run_eval_exits_2_for_a_filter_no_index_declares(mocker: Any) -> None:
    # Regression (rv7 unify #9): run-rag exited 2, run-eval 1.
    config = Config()
    config.evaluation.enabled_evaluators = []
    mocker.patch.object(run_evaluation, "load_cli_config", return_value=config)
    mocker.patch.object(run_evaluation, "display_ascii_art")
    mocker.patch.object(sys, "argv", ["run-eval", "--data-path", "d.json"])
    mocker.patch.object(run_evaluation, "missing_endpoints_error", return_value=None)
    mocker.patch.object(run_evaluation, "GraphRAGChain")

    def _fail(coro: Any, **_kwargs: Any) -> Any:
        inner = coro.cr_frame.f_locals.get("main")
        if inspect.iscoroutine(inner):
            inner.close()
        coro.close()
        raise x.InvalidFilterError("No index declares filter key 'colour'")

    mocker.patch.object(run_evaluation.event_loop, "run", side_effect=_fail)
    with pytest.raises(SystemExit) as exited:
        run_evaluation.main()
    assert exited.value.code == 2


def test_the_console_names_the_class_of_an_absorbed_failure() -> None:
    # Regression (rv7 unify #9): an error answer (ignore_errors) reached the
    # Ask page without its kind.
    from unified_kg_rag.application.cli.console.ask import AskService
    from unified_kg_rag.application.retrieval.rag_chain import (
        ProcessedQuery,
        RAGOutput,
    )
    from unified_kg_rag.domain.models import SearchQuery, SearchResult

    def output(metadata: dict[str, Any]) -> RAGOutput:
        return RAGOutput(
            answer="error",
            sources=[],
            search_results=SearchResult(
                query=SearchQuery(query="q"),
                results=[],
                total_results=0,
                search_strategy="error",
                processing_time=0.0,
                metadata={"error": "A model server could not be reached"},
            ),
            conversation_id=None,
            processed_query=ProcessedQuery(original_query="q", final_query="q"),
            metadata=metadata,
        )

    failed = output(
        {
            "error": True,
            "error_type": "ModelUnreachableError",
            "error_class": "model_unreachable",
        }
    )
    result = AskService._result(failed, Config(), 0.1)
    assert result["error_kind"] == "model_unreachable"
    assert AskService._result(output({}), Config(), 0.1)["error_kind"] is None


async def test_waiters_of_a_shared_call_each_get_their_own_failure() -> None:
    import asyncio

    from unified_kg_rag.shared.utils.concurrency import await_shared

    shared: asyncio.Future[None] = asyncio.get_running_loop().create_future()
    original = x.QueryTimeoutError("late", timeout_seconds=2.0)
    x.tag_query_failure(original, "q-first")
    shared.set_exception(original)
    raised = await asyncio.gather(
        await_shared(shared), await_shared(shared), return_exceptions=True
    )
    first, second = raised
    assert isinstance(first, x.QueryTimeoutError)
    assert isinstance(second, x.QueryTimeoutError)
    assert first is not second and original not in raised
    # The type and attributes the surfaces read, the shared one as the
    # cause, and no other query's ids.
    assert first.timeout_seconds == 2.0 and str(first) == "late"
    assert first.__cause__ is original
    assert x.classify(first) is x.ErrorClass.TIMEOUT
    assert x.query_failure_ids(first) == {}
    x.tag_query_failure(first, "q-1")
    x.tag_query_failure(second, "q-2")
    assert {x.query_failure_ids(e)["query_id"] for e in raised} == {"q-1", "q-2"}


def test_an_error_that_cannot_be_rebuilt_from_its_args_is_shared_as_is() -> None:
    class Pair(Exception):
        def __new__(cls, left: str, right: str) -> Pair:
            return super().__new__(cls, f"{left}/{right}")

        def __init__(self, left: str, right: str) -> None:
            super().__init__(f"{left}/{right}")

    error = Pair("a", "b")
    assert x.waiter_copy(error) is error
    copied = x.waiter_copy(ValueError("v"))
    assert type(copied) is ValueError and str(copied) == "v"


async def test_a_waiters_own_cancellation_is_not_copied() -> None:
    import asyncio

    from unified_kg_rag.shared.utils.concurrency import await_shared

    shared: asyncio.Future[None] = asyncio.get_running_loop().create_future()
    waiter = asyncio.ensure_future(await_shared(shared))
    await asyncio.sleep(0)
    waiter.cancel()
    with pytest.raises(asyncio.CancelledError):
        await waiter
    assert not shared.cancelled()
    shared.set_result(None)


def _openai_client_error(
    transport_error: type[httpx.TransportError],
) -> BaseException:
    # The real client's chain: it raises APIConnectionError from the
    # transport's error, APITimeoutError (its subclass) from a timeout.
    openai = pytest.importorskip("openai")

    def fail(request: httpx.Request) -> httpx.Response:
        raise transport_error("timed out", request=request)

    client = openai.OpenAI(
        base_url="http://127.0.0.1:9/v1",
        api_key="synthetic",
        max_retries=0,
        http_client=httpx.Client(transport=httpx.MockTransport(fail)),
    )
    with pytest.raises(openai.APIConnectionError) as raised:
        client.chat.completions.create(
            model="synthetic-chat", messages=[{"role": "user", "content": "x"}]
        )
    return raised.value


def test_the_openai_clients_connect_timeout_is_unreachable_its_read_timeout_not() -> (
    None
):
    # rv45 query low: an OpenAI-compatible server whose connect timed out
    # read "sent nothing within a query's read timeout", where Ollama's same
    # failure is a server that could not be reached.
    from unified_kg_rag.adapters.llm.reachability import named_model_error

    config = Config()
    connect = _openai_client_error(httpx.ConnectTimeout)
    assert is_unreachable_error(connect)
    assert isinstance(named_model_error(connect, config), x.ModelUnreachableError)
    read = _openai_client_error(httpx.ReadTimeout)
    assert not is_unreachable_error(read)
    named = named_model_error(read, config)
    assert isinstance(named, x.LanguageModelError)
    assert "read timeout" in str(named)


def test_a_bedrock_streams_own_errors_are_named_after_its_retries() -> None:
    # rv46 query low: after the stream retries ran out, urllib3's
    # ProtocolError and botocore's ChecksumMismatch reached the caller raw
    # (error class failure), not as the LanguageModelError a model client's
    # error is: what the factory retries as transient is the model's error.
    from botocore.eventstream import ChecksumMismatch
    from urllib3 import exceptions as urllib3_exc

    from unified_kg_rag.adapters.aws.bedrock_retry import is_transient_bedrock_error
    from unified_kg_rag.adapters.llm.reachability import named_model_error

    config = Config()
    for raw in (
        urllib3_exc.ProtocolError("Connection broken"),
        ChecksumMismatch(0x1234ABCD, 0x0BADF00D),
    ):
        # Without the factory's predicate, no package rule knows them.
        assert named_model_error(raw, config) is raw
        named = named_model_error(raw, config, is_transient=is_transient_bedrock_error)
        assert isinstance(named, x.LanguageModelError), raw
        assert named.__cause__ is raw
        assert type(raw).__name__ in str(named)
    # A store's error stays the store's.
    kept = x.StoreConnectionError("down")
    assert named_model_error(kept, config, is_transient=lambda e: True) is kept


def _client_error(code: str, status: int) -> BaseException:
    from botocore.exceptions import ClientError

    return ClientError(
        {
            "Error": {"Code": code, "Message": "Rate exceeded for arn:aws:x"},
            "ResponseMetadata": {"HTTPStatusCode": status},
        },
        "ConverseStream",
    )


def test_a_model_out_of_capacity_is_named_resource_exhausted() -> None:
    # Throttling, a spent quota and an unavailable model were
    # failure (masked as an unexpected error), so a caller could neither
    # tell them from a bug nor retry only them.
    from botocore.exceptions import EventStreamError

    from unified_kg_rag.adapters.llm.reachability import named_model_error

    class ResponseError(Exception):  # ollama's / openai's, with its status
        def __init__(self, status: int) -> None:
            super().__init__("busy")
            self.status_code = status

    stream = EventStreamError(
        {"Error": {"Code": "throttlingException", "Message": "slow down"}},
        "ConverseStream",
    )
    config = Config()
    for raw in (
        ResponseError(429),
        ResponseError(503),
        ResponseError(529),
        _client_error("ThrottlingException", 429),
        _client_error("ServiceUnavailableException", 503),
        # A spent quota is a 400 by its status: named by its code.
        _client_error("ServiceQuotaExceededException", 400),
        _client_error("ModelNotReadyException", 429),
        stream,
    ):
        named = named_model_error(raw, config)
        assert isinstance(named, x.ModelCapacityError), raw
        assert named.__cause__ is raw
        assert x.classify(named) is x.ErrorClass.RESOURCE_EXHAUSTED
        assert x.ErrorClass.RESOURCE_EXHAUSTED.retryable
        # Its own text, also an MCP caller's: the error's name and the
        # remedy, never the provider's message (an ARN).
        shown = x.shown_error_text(named, audience="caller")
        assert "refused for capacity" in shown
        assert "processing.max_concurrency" in shown
        assert "arn:aws" not in shown and "Rate exceeded" not in shown
    # Not capacity: a 500, a 400 of the request's own, a refused model.
    for raw in (
        ResponseError(500),
        _client_error("ValidationException", 400),
    ):
        named = named_model_error(raw, config)
        assert not isinstance(named, x.ModelCapacityError), raw
        assert x.classify(named) is x.ErrorClass.FAILURE


def test_retryable_names_the_classes_a_later_retry_can_clear() -> None:
    assert {c for c in x.ErrorClass if c.retryable} == {
        x.ErrorClass.TIMEOUT,
        x.ErrorClass.STORE_UNREACHABLE,
        x.ErrorClass.MODEL_UNREACHABLE,
        x.ErrorClass.RESOURCE_EXHAUSTED,
    }


def test_a_pool_timeout_is_named_a_wait_for_a_connection_not_a_read() -> None:
    # rv46 query low: httpx's PoolTimeout (no connection of the client's
    # pool came free in time), raised as is or inside the OpenAI client's
    # APITimeoutError, read "the model server sent nothing within a
    # query's read timeout": nothing was sent to it.
    from unified_kg_rag.adapters.llm.reachability import named_model_error

    config = Config()
    for raw in (
        httpx.PoolTimeout("timed out"),
        _raised_from(_openai_timeout(), httpx.PoolTimeout("timed out")),
    ):
        named = named_model_error(raw, config)
        assert isinstance(named, x.LanguageModelError), raw
        shown = x.shown_error_text(named, audience="operator")
        assert "free connection" in shown, shown
        assert "sent nothing" not in shown
        assert not is_unreachable_error(raw)


class _NoModel:
    """A model factory whose model cannot be built: ``error``."""

    def __init__(self, error: Exception) -> None:
        self.error = error

    def get_model(self, model_id: Any, **kwargs: Any) -> Any:
        raise self.error


# Each place that builds a chain's model: the chain, and the fixer of an XML
# and of a JSON answer (built when its first answer does not parse).
_MODEL_BUILDS: dict[str, Callable[[Any], Any]] = {
    "chain": lambda factory: setup_chain(
        factory, "m", GraphExtractionPrompt, StrOutputParser()
    ),
    "xml-fixer": lambda factory: create_robust_xml_output_parser(
        factory, True, "m", output_tags=["entities"]
    ),
    "json-fixer": lambda factory: create_json_output_parser(factory, "m").parse("-"),
    "json-fixer-async": lambda factory: asyncio.run(
        create_json_output_parser(factory, "m").aparse("-")
    ),
}


@pytest.mark.parametrize("build", _MODEL_BUILDS.values(), ids=_MODEL_BUILDS)
@pytest.mark.parametrize(
    "error",
    [
        x.ModelUnreachableError("Amazon Bedrock could not be reached"),
        x.ModelCapacityError("throttled"),
        x.ConfigurationError("no credentials"),
    ],
    ids=lambda error: type(error).__name__,
)
def test_a_model_that_cannot_be_built_fails_as_its_own_error(
    build: Callable[[Any], Any], error: Exception
) -> None:
    # Regression: wrapped as a GraphRAGException, a Bedrock that could not be
    # reached failed run-ingestion as an unexpected failure not to retry.
    with pytest.raises(x.GraphRAGException) as raised:
        build(_NoModel(error))
    assert raised.value is error


@pytest.mark.parametrize("build", _MODEL_BUILDS.values(), ids=_MODEL_BUILDS)
def test_another_error_says_what_could_not_be_built(
    build: Callable[[Any], Any],
) -> None:
    bug = TypeError("quoted text")
    with pytest.raises(x.GraphRAGException) as raised:
        build(_NoModel(bug))
    assert raised.value.__cause__ is bug
    said = x.own_text(raised.value) or ""
    assert said.startswith("Failed to") and said.endswith(": TypeError")
