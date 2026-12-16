# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""The package's own output fixer (``XMLOutputFixingParser``, its repair
prompt ``OutputRepairPrompt``): one repair of an answer the parser cannot
read, no second, and no dependency on langchain-classic."""

from __future__ import annotations

import ast
from pathlib import Path
from typing import Any

import pytest
from langchain_core.exceptions import OutputParserException
from langchain_core.language_models.fake_chat_models import FakeListChatModel

from unified_kg_rag.adapters.llm.chain_factory import XMLOutputFixingParser
from unified_kg_rag.adapters.llm.langchain import RobustXMLOutputParser
from unified_kg_rag.domain.prompts import OutputRepairPrompt

pytestmark = pytest.mark.unit

_PACKAGE = Path(__file__).parents[2] / "unified_kg_rag"
_PROSE = "this is just prose with no structure at all"


def test_no_package_module_imports_langchain_classic() -> None:
    importers = []
    for path in _PACKAGE.rglob("*.py"):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            names = (
                [alias.name for alias in node.names]
                if isinstance(node, ast.Import)
                else [node.module or ""] if isinstance(node, ast.ImportFrom) else []
            )
            if any(name.split(".")[0] == "langchain_classic" for name in names):
                importers.append(path.relative_to(_PACKAGE).as_posix())
    assert importers == []


def test_the_repair_prompt_is_a_package_prompt() -> None:
    resolved = OutputRepairPrompt.resolve()
    text = resolved.system_prompt_template + resolved.human_prompt_template
    for variable in OutputRepairPrompt.input_variables:
        assert "{" + variable + "}" in text
    # The data it reads is fenced as every prompt's is.
    assert "<answer>" in resolved.human_prompt_template


class _Recording(FakeListChatModel):
    """A fixing model that records the repair requests it is sent."""

    prompts: list[str] = []

    def _call(self, messages: Any, *args: Any, **kwargs: Any) -> str:
        self.prompts.append(str(messages[-1].content))
        return super()._call(messages, *args, **kwargs)


def _fixer(*responses: str) -> tuple[XMLOutputFixingParser, _Recording]:
    llm = _Recording(responses=list(responses), prompts=[])
    return XMLOutputFixingParser.with_repair(RobustXMLOutputParser(), llm), llm


def test_an_answer_that_parses_is_not_repaired() -> None:
    fixer, llm = _fixer("<name>unused</name>")
    assert fixer.parse("<name>Vendor</name>") == {"name": "Vendor"}
    assert llm.prompts == []


def test_one_repair_sends_the_answer_the_format_and_the_error() -> None:
    fixer, llm = _fixer("<name>Vendor</name>")
    assert fixer.parse(_PROSE) == {"name": "Vendor"}
    [prompt] = llm.prompts
    assert f"<answer>\n{_PROSE}\n</answer>" in prompt
    assert "OutputParserException" in prompt
    assert RobustXMLOutputParser().get_format_instructions() in prompt


def test_a_repair_that_still_does_not_parse_raises() -> None:
    fixer, llm = _fixer(_PROSE, "<name>never asked</name>")
    with pytest.raises(OutputParserException):
        fixer.parse(_PROSE)
    assert len(llm.prompts) == 1


def test_a_blank_answer_is_not_repaired() -> None:
    fixer, llm = _fixer("<name>invented</name>")
    with pytest.raises(OutputParserException):
        fixer.parse("   ")
    assert llm.prompts == []


async def test_the_async_path_repairs_once_too() -> None:
    fixer, _ = _fixer("<name>Buyer</name>")
    assert await fixer.aparse(_PROSE) == {"name": "Buyer"}
    fixer, llm = _fixer(_PROSE, "<name>never asked</name>")
    with pytest.raises(OutputParserException):
        await fixer.aparse(_PROSE)
    assert len(llm.prompts) == 1
