# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""A file refused for holding no text says why at INFO+ (``FileParser``).

The refusal once logged only ``DataProcessingError`` at ERROR: its reason
was not marked as the package's own text, so the ``caused_by`` wrap kept the
class name and the reason reached only DEBUG (which logs corpus text). A
PDF with no text layer (a scan) names OCR as the remedy.
"""

from __future__ import annotations

import logging
from pathlib import Path

import pypdf
import pytest

from unified_kg_rag.adapters.ingestion.parser import ParserFactory
from unified_kg_rag.domain.models import Config
from unified_kg_rag.shared import DataProcessingError
from unified_kg_rag.shared.exceptions import own_text
from unified_kg_rag.shared.logging import log_error

pytestmark = pytest.mark.unit

_LOGGER = "tests.parser_empty_text"


def _refusal(path: Path) -> DataProcessingError:
    with pytest.raises(DataProcessingError) as raised:
        ParserFactory.create_parser(path, Config()).parse_file(path)
    return raised.value


def _logged(error: BaseException, caplog: pytest.LogCaptureFixture) -> str:
    caplog.clear()
    with caplog.at_level(logging.INFO, logger=_LOGGER):
        log_error(
            logging.getLogger(_LOGGER),
            logging.ERROR,
            "Parse failure: %s",
            error=error,
        )
    return "\n".join(
        record.getMessage()
        for record in caplog.records
        if record.levelno >= logging.INFO
    )


@pytest.mark.parametrize(
    ("name", "content"),
    [("empty.txt", ""), ("blank.md", "  \n\t\n"), ("invisible.txt", " \ufeff\u200b\n")],
)
def test_empty_text_file_reason_is_logged_at_error(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, name: str, content: str
) -> None:
    path = tmp_path / name
    path.write_text(content, encoding="utf-8")
    error = _refusal(path)
    assert "Parsed text is empty" in (own_text(error) or "")
    line = _logged(error, caplog)
    assert f"'{path}': Parsed text is empty" in line
    # No OCR hint for a text format.
    assert "OCR" not in line


def test_pdf_without_text_layer_names_ocr(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    writer = pypdf.PdfWriter()
    writer.add_blank_page(width=612, height=792)
    path = tmp_path / "scanned.pdf"
    with path.open("wb") as handle:
        writer.write(handle)
    line = _logged(_refusal(path), caplog)
    assert (
        f"Failed to parse 'PDF' '{path}': Parsed text is empty (the PDF has no "
        "text layer: a scanned PDF needs OCR first)"
    ) in line
