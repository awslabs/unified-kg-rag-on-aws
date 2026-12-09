# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""The local quickstarts run as written: ``docs/getting-started/local.md``,
the README's five-minute quickstart, and their Korean editions.

Every ``bash`` block of the page is read and run in order in an empty
working directory: the shell commands that write the sample files run in
``bash``, and every ``uv run [--no-dev] <console script>`` (or a bare
``<console script>``, after a ``pip`` install) runs that script's entry
point in-process with the block's arguments and environment variables. The
installs (``uv sync``, ``uv add``, ``uv pip``, ``pip install``, a
``python -m venv`` and its activation, ``ollama pull``) and the checkout
(``git clone``, ``cd``) are not run, but checked as a reader's shell would
need them: an install names this distribution (``project.name``) and only
extras ``pyproject.toml`` defines, and a virtual environment the page makes
is activated (``&& source <dir>/bin/activate`` or a line of its own) before a
package is installed or a console script runs bare. Each page leads with
the PyPI install (``pip install`` in a venv) and runs its console scripts
bare; the uv project and the clone are alternatives in prose. The models
are the local adapters against a fake Ollama (``FakeOllama``, no network). The reranker is a fake
cross-encoder (no download) only when the page's install installs the
``cross-encoder`` extra; otherwise loading it fails as without the extra, and
the queries must still succeed with reranking off.

A renamed flag, environment variable, script or output file the page names
fails here: each command must exit 0, and the outputs the page promises
(the stores in ``.unified-kg-rag/``, the comparison file in
``outputs/evaluation/run_<timestamp>_<id>/``) must be where it says.
"""

from __future__ import annotations

import json
import re
import shlex
import signal
import subprocess  # nosec B404 - runs the page's own file-writing commands
import sys
import tomllib
from itertools import dropwhile
from pathlib import Path
from typing import Any

import pytest

from tests.fixtures.fakes.model_servers import FakeOllama
from tests.fixtures.fakes.rerank import FakeCrossEncoder
from tests.integration import test_ingestion_stages as stages
from tests.integration.test_ingestion_stages import _extraction, _source_text
from unified_kg_rag.adapters.local import rerank as rerank_module
from unified_kg_rag.adapters.local.embeddings import OllamaEmbeddingFactory
from unified_kg_rag.adapters.local.models import OllamaLanguageModelFactory
from unified_kg_rag.application import config as config_module
from unified_kg_rag.shared.exceptions import ConfigurationError

pytestmark = [pytest.mark.integration, pytest.mark.slow]

ROOT = Path(__file__).parents[2]
# Each page and its Korean edition run the same commands: the console
# scripts each runs, in order.
GUIDE_FLOW = ["run-ingestion", "run-rag", "run-rag", "run-eval"]
README_FLOW = ["run-ingestion", "run-rag"]
PAGES = {
    ROOT / "docs" / "getting-started" / "local.md": GUIDE_FLOW,
    ROOT / "docs" / "getting-started" / "local.ko.md": GUIDE_FLOW,
    ROOT / "README.md": README_FLOW,
    ROOT / "README.ko.md": README_FLOW,
}
# The sample corpus's entities (the page's made-up companies and people).
NAMES = ("Acme Robotics", "Alice Chen", "Globex Sensors", "Bob Martin")
ANSWER = "Alice Chen is the chief engineer at Acme Robotics."
# The default local embedding model's dimension (bge-m3).
DIMENSION = 1024
# The setup commands: checked (an install's package and extras, a virtual
# environment's activation), not run; the test already runs in an
# environment with the package installed.
_INSTALLS = (
    ("uv", "sync"),
    ("uv", "add"),
    ("uv", "pip"),
    ("pip", "install"),
    ("ollama", "pull"),
    ("git", "clone"),
)
_VENV = re.compile(r"python[0-9.]*$")
_UV_RUN_FLAGS = frozenset({"--no-dev"})
# The install options that take a value (``--index-url <url>``), so the value
# is not read as a package.
_VALUE_OPTIONS = frozenset(
    {"-i", "--index-url", "--extra-index-url", "--torch-backend", "--python"}
)
_REQUIREMENT = re.compile(r"(?P<name>[A-Za-z0-9._-]+)(?:\[(?P<extras>[^\]]*)\])?")


def _respond(system: str, human: str) -> str:
    if "knowledge graph extraction expert" in system:
        return _extraction(_source_text(human), NAMES)
    if "search strategy selector" in system:
        return '{"strategy": "local"}'
    if "specialized entity extraction expert" in system:
        return "Acme Robotics, Alice Chen"
    if "expert keyword extractor" in system:
        return json.dumps(
            {
                "high_level_keywords": ["supply agreement"],
                "low_level_keywords": ["Acme Robotics", "Globex Sensors"],
            }
        )
    # Gleaning, claims and reports as in the stage tests; the answers (an
    # AssertionError there) get the fake's ANSWER.
    return stages._respond(system, human)


def _commands(text: str) -> list[str]:
    """The page's ``bash`` blocks, as commands: a heredoc stays with the
    command that opens it, a backslash-continued line with its successor."""
    commands: list[str] = []
    for block in re.findall(r"```bash\n(.*?)```", text, re.DOTALL):
        lines = block.replace("\\\n", " ").splitlines()
        index = 0
        while index < len(lines):
            line = lines[index]
            index += 1
            if not line.strip() or line.lstrip().startswith("#"):
                continue
            heredoc = re.search(r"<<'?(\w+)'?", line)
            if heredoc:
                end = lines.index(heredoc.group(1), index)
                line = "\n".join([line, *lines[index : end + 1]])
                index = end + 1
            commands.append(line)
    return commands


def _project() -> dict[str, Any]:
    with (ROOT / "pyproject.toml").open("rb") as file:
        project: dict[str, Any] = tomllib.load(file)["project"]
    return project


def _scripts() -> dict[str, str]:
    scripts: dict[str, str] = _project()["scripts"]
    return scripts


def _normalized(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def _segments(command: str) -> list[list[str]]:
    """The first line of ``command`` as its ``&&``/``;``-joined commands."""
    segments: list[list[str]] = [[]]
    for word in shlex.split(command.split("\n", 1)[0]):
        if word in ("&&", ";"):
            segments.append([])
        else:
            segments[-1].append(word)
    return [segment for segment in segments if segment]


def _activated(words: list[str]) -> str | None:
    """The virtual environment ``source <dir>/bin/activate`` activates."""
    if len(words) == 2 and words[0] in ("source", "."):
        target = Path(words[1])
        if target.parts[-2:] == ("bin", "activate"):
            return target.parent.parent.as_posix()
    return None


def _venv(words: list[str]) -> str | None:
    """The directory ``python3.12 -m venv <dir>`` makes."""
    if len(words) >= 4 and _VENV.match(words[0]) and words[1:3] == ["-m", "venv"]:
        (directory,) = [w for w in words[3:] if not w.startswith("-")]
        return Path(directory).as_posix()
    return None


def _check_install(words: list[str], project: dict[str, Any]) -> set[str]:
    """An install names this distribution and only extras it defines:
    ``pip install 'unified-kg-rag-on-aws[local]'``, ``uv add <same>``,
    ``uv pip install -e '.[local]'`` (the clone) and ``uv sync --extra local``.
    The extras it installs."""
    extras = set(project.get("optional-dependencies", {}))
    if words[:2] == ["uv", "sync"]:
        listed = [
            w for prev, w in zip(words, words[1:], strict=False) if prev == "--extra"
        ]
        listed += [w.split("=", 1)[1] for w in words if w.startswith("--extra=")]
        assert set(listed) <= extras, f"{words}: extras {set(listed) - extras}"
        return set(listed)
    if words[:2] == ["uv", "pip"]:
        words = words[1:]
    if words[:2] not in (["pip", "install"], ["uv", "add"]):
        return set()
    specs: list[str] = []
    rest = iter(words[2:])
    for word in rest:
        if word in _VALUE_OPTIONS:
            next(rest)
        elif not word.startswith("-"):
            specs.append(word)
    assert specs, f"{words}: installs nothing"
    installed: set[str] = set()
    for spec in specs:
        match = _REQUIREMENT.fullmatch(spec)
        assert match, f"{words}: '{spec}' is not a package spec"
        name = match.group("name")
        assert name == "." or _normalized(name) == _normalized(
            project["name"]
        ), f"{words}: installs '{name}', not {project['name']}"
        named = {e.strip() for e in (match.group("extras") or "").split(",")}
        named.discard("")
        assert named <= extras, f"{words}: extras {named - extras} are not defined"
        installed |= named
    return installed


class _Shell:
    """The reader's shell state the setup commands leave: the virtual
    environments made and the one activated."""

    def __init__(self, project: dict[str, Any]) -> None:
        self.project = project
        self.made: list[str] = []
        self.active: str | None = None
        # Each install's command (``pip install``, ``uv sync``), in order,
        # and the extras each installs.
        self.installs: list[str] = []
        self.extras: list[set[str]] = []

    def setup(self, command: str) -> bool:
        """Check ``command`` if it only sets up (installs, a virtual
        environment and its activation, the checkout); whether it did."""
        segments = _segments(command)
        if not segments or not all(self._is_setup(words) for words in segments):
            return False
        for words in segments:
            if (made := _venv(words)) is not None:
                self.made.append(made)
            elif (active := _activated(words)) is not None:
                assert active in self.made, f"{command!r}: no venv '{active}' made"
                self.active = active
            elif tuple(words[:2]) in _INSTALLS:
                if words[0] == "pip":
                    # A bare pip installs into the environment the page made.
                    assert self.made, f"{command!r}: no virtual environment made"
                extras = _check_install(words, self.project)
                if words[0] in ("pip", "uv"):
                    self.installs.append(" ".join(words[:2]))
                    self.extras.append(extras)
                    self._check_active(command)
        return True

    def _check_active(self, command: str) -> None:
        if self.made:
            assert self.active == self.made[-1], (
                f"{command!r} runs before `source {self.made[-1]}/bin/activate`"
                " (outside the virtual environment the page made)"
            )

    def bare(self, command: str) -> None:
        """A console script run bare: the made environment is active."""
        self._check_active(command)

    @staticmethod
    def _is_setup(words: list[str]) -> bool:
        return (
            tuple(words[:2]) in _INSTALLS
            or words[0] == "cd"
            or _venv(words) is not None
            or _activated(words) is not None
        )


def _extras_needed(backend: str) -> set[str]:
    """The extras the providers of ``backend``'s preset import, read from
    the message a CLI stops with when none of their modules is installed."""
    from unified_kg_rag.application.cli import preflight
    from unified_kg_rag.domain.models.config import Config
    from unified_kg_rag.domain.models.provider_config import apply_backend_preset

    config = Config.model_validate(apply_backend_preset({"backend": backend}))
    with pytest.MonkeyPatch.context() as scoped:
        scoped.setattr(preflight, "module_installed", lambda module: False)
        message = preflight.missing_extras_error(config) or ""
    return set(re.findall(r"pip install 'unified-kg-rag-on-aws\[([\w-]+)\]'", message))


def _run_script(entry: str, argv: list[str]) -> int:
    """Run the console script ``entry`` (``module:function``) as the shell
    would, in-process: its exit code. The entry point installs signal
    handlers; the test's are restored after."""
    module, _, function = entry.partition(":")
    __import__(module)
    handlers = {s: signal.getsignal(s) for s in (signal.SIGTERM, signal.SIGINT)}
    saved = sys.argv
    sys.argv = argv
    try:
        result = getattr(sys.modules[module], function)()
    except SystemExit as e:
        return e.code if isinstance(e.code, int) else (0 if e.code is None else 1)
    finally:
        sys.argv = saved
        for signum, handler in handlers.items():
            signal.signal(signum, handler)
    return int(result or 0)


def _with_transport(init: Any, default: Any) -> Any:
    def patched(self: Any, config: Any, *, transport: Any = None) -> None:
        init(self, config, transport=transport or default)

    return patched


@pytest.fixture
def fake_models(monkeypatch: pytest.MonkeyPatch) -> FakeOllama:
    """The CLIs' Ollama clients answer from a ``FakeOllama`` (no network)."""
    import httpx

    server = FakeOllama(_respond, ANSWER, DIMENSION)
    transport = httpx.MockTransport(server)
    for factory in (OllamaLanguageModelFactory, OllamaEmbeddingFactory):
        monkeypatch.setattr(
            factory, "__init__", _with_transport(factory.__init__, transport)
        )
    return server


def _installs_cross_encoder(commands: list[str]) -> bool:
    return any(
        command.startswith(("uv sync", "pip install")) and "cross-encoder" in command
        for command in commands
    )


def _reranker(monkeypatch: pytest.MonkeyPatch, *, installed: bool) -> list[str]:
    """The cross-encoder a page's install gives: a fake one, or a load that
    fails as it does without the extra. The model ids it was asked to load."""
    loaded: list[str] = []

    def load(model_id: str, **_: Any) -> FakeCrossEncoder:
        loaded.append(model_id)
        if not installed:
            raise ConfigurationError(
                "sentence_transformers is not installed: uv sync --extra cross-encoder"
            )
        return FakeCrossEncoder("x", relevant=None)

    init = rerank_module.CrossEncoderRerankFactory.__init__

    def rerank(self: Any, config: Any, *, loader: Any = None) -> None:
        init(self, config, loader=loader or load)

    monkeypatch.setattr(rerank_module.CrossEncoderRerankFactory, "__init__", rerank)
    return loaded


@pytest.mark.timeout(300)
@pytest.mark.parametrize(
    "page", PAGES, ids=lambda page: page.relative_to(ROOT).as_posix()
)
def test_the_local_quickstart_runs_as_written(
    page: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    fake_models: FakeOllama,
) -> None:
    text = page.read_text(encoding="utf-8")
    commands = _commands(text)
    scripts = _scripts()
    shell = _Shell(_project())
    cross_encoder = _installs_cross_encoder(commands)
    loaded = _reranker(monkeypatch, installed=cross_encoder)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("AWS_EC2_METADATA_DISABLED", "true")
    # A prompt the fake cannot answer fails at once instead of backing off.
    monkeypatch.setenv("UKR__RETRY__MODEL__MAX_ATTEMPTS", "1")
    monkeypatch.setenv("UKR__RETRY__INGESTION_ITEM__MAX_ATTEMPTS", "1")
    ran: list[str] = []
    bare_runs: list[bool] = []
    backends: set[str] = set()
    for command in commands:
        words = shlex.split(command.split("\n", 1)[0])
        env: dict[str, str] = {}
        while words and re.fullmatch(r"[A-Z_][A-Z0-9_]*=.*", words[0]):
            name, _, value = words.pop(0).partition("=")
            env[name] = value
        if shell.setup(command):
            continue
        bare = bool(words) and words[0] in scripts
        if bare:
            # A console script run bare, in the activated environment.
            shell.bare(command)
            words = ["uv", "run", *words]
        if words[:2] != ["uv", "run"]:
            # Writes the sample files: plain shell, in the working directory.
            subprocess.run(  # nosec B603 B607 - the page's own commands
                ["bash", "-euc", command], cwd=tmp_path, check=True
            )
            continue
        # uv's own flags (`uv run --no-dev <script>`) take no value here.
        words = words[:2] + list(dropwhile(lambda w: w in _UV_RUN_FLAGS, words[2:]))
        script, argv = words[2], words[3:]
        backends |= {
            value
            for flag, value in zip(argv, argv[1:], strict=False)
            if flag == "--backend"
        }
        assert script in scripts, f"the page runs '{script}', not a console script"
        with monkeypatch.context() as scoped:
            for name, value in env.items():
                scoped.setenv(name, value)
            # A new process: the config without a path is loaded again, with
            # this command's environment (get_config loads it once).
            scoped.setattr(
                config_module, "_config_loader", config_module.ConfigLoader()
            )
            code = _run_script(scripts[script], [script, *argv])
        assert code == 0, f"{command!r} exited {code}"
        ran.append(script)
        bare_runs.append(bare)

    assert ran == PAGES[page]
    # Every page leads with the PyPI install, as the README does, so a pip
    # reader runs its commands as written: bare, in the activated venv (the
    # uv project and the clone are alternatives the prose gives).
    assert shell.installs[:1] == ["pip install"], shell.installs
    # That install holds what the commands' providers import: the test runs
    # with every extra installed, so a page whose install dropped `[local]`
    # would pass while its `--backend local` stops on the Ollama client.
    assert backends, "the page selects no --backend preset"
    for backend in backends:
        needed = _extras_needed(backend)
        assert needed <= shell.extras[0], (
            f"--backend {backend} needs the extras {sorted(needed)}; the page's"
            f" first install names {sorted(shell.extras[0])}"
        )
    assert all(bare_runs), f"not every console script runs bare: {ran}"
    assert fake_models.chat_models and fake_models.embed_models
    # The queries asked for the preset's cross-encoder, which loaded only
    # where the page installs it (else they ran with reranking off).
    assert loaded
    stores = tmp_path / ".unified-kg-rag"
    assert {"graph.sqlite3", "vector.sqlite3"} <= {p.name for p in stores.iterdir()}
    if not cross_encoder:
        # The page says its queries then rerank nothing.
        assert re.search(
            r"reranking (?:is )?off|fused order|재순위화 없이|융합 순서", text
        )
    if PAGES[page] is README_FLOW:
        return
    # The guide's flow: ingest, two queries, one comparison; the stores
    # where it says they are.
    assert "`.unified-kg-rag/`" in text
    # Each strategy's results, reports and summary, and the comparison file
    # the page names, pairing mix against local.
    # One run-eval invocation writes into its own run subdirectory.
    assert "`outputs/evaluation/run_<timestamp>_<id>/`" in text
    (outputs,) = (tmp_path / "outputs" / "evaluation").glob("run_*")
    for kind in ("results", "reports", "summary"):
        for strategy in ("local", "mix"):
            assert list(outputs.glob(f"evaluation_{kind}_{strategy}_*.json")), (
                kind,
                strategy,
            )
    assert "evaluation_comparison_<timestamp>.json" in text
    (comparison,) = outputs.glob("evaluation_comparison_*.json")
    paired = json.loads(comparison.read_text(encoding="utf-8"))
    assert paired["baseline"] == "local"
    assert set(paired["strategies"]) == {"local", "mix"}
