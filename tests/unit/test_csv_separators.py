# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""The separator of a CSV file.

A spreadsheet writes ";" where the comma is the decimal sign, and exports to
tabs or pipes too. Read at its commas, such a table is cut inside its
numbers ("58.986,81" becomes "58.986" and "81"). Synthetic tables only.
"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

import pytest

from unified_kg_rag.adapters.ingestion.file_loaders import CsvFileLoader
from unified_kg_rag.adapters.ingestion.parser import ParserFactory
from unified_kg_rag.domain.models import Config

pytestmark = pytest.mark.unit


def _rows(path: Path, text: str, encoding: str = "utf-8", **csv_args: Any) -> list[str]:
    path.write_bytes(text.encode(encoding))
    loader = CsvFileLoader(
        path, None if encoding == "utf-8" else encoding, csv_args or None
    )
    return [document.page_content for document in loader.load()]


_INVOICES = [
    ["Invoice", "Supplier", "Amount in EUR", "Discount in %", "Remark"],
    ["R-1000", "Alder GmbH", "58.986,81", "8,8", "delivered, checked"],
    ["R-1001", "Berg AG", "99,90", "0", ""],
    ["R-1002", "Cedar SA", "1.250", "2,5", "open"],
]


@pytest.mark.parametrize("delimiter", [";", "\t", "|"])
@pytest.mark.parametrize("line_end", ["\n", "\r\n", "\r"])
def test_a_table_is_split_at_its_own_separator(
    delimiter: str, line_end: str, tmp_path: Path
) -> None:
    text = "".join(delimiter.join(row) + line_end for row in _INVOICES)
    assert _rows(tmp_path / "invoices.csv", text)[0] == (
        "Invoice: R-1000\nSupplier: Alder GmbH\nAmount in EUR: 58.986,81\n"
        "Discount in %: 8,8\nRemark: delivered, checked"
    )


@pytest.mark.parametrize("encoding", ["cp1252", "utf-16", "utf-8-sig"])
def test_the_separator_is_read_in_the_encoding_of_the_file(
    encoding: str, tmp_path: Path
) -> None:
    text = "Straße;Betrag\nAm Markt 1;5,50\nAm Hang 2;7\n"
    rows = _rows(tmp_path / "streets.csv", text, encoding)
    assert rows == ["Straße: Am Markt 1\nBetrag: 5,50", "Straße: Am Hang 2\nBetrag: 7"]


def test_the_parser_reads_an_export_in_a_legacy_code_page(tmp_path: Path) -> None:
    # UTF-8 fails first, inside the rows the separator is read from.
    path = tmp_path / "suppliers.csv"
    text = "Lieferant;Betrag\nMüller GmbH in Köln;58.986,81\nSchäfer AG;99,90\n"
    path.write_bytes(text.encode("cp1252"))
    parsed = ParserFactory.create_parser(path, Config()).parse_file(path)
    assert parsed.page_content == (
        "Lieferant: Müller GmbH in Köln\nBetrag: 58.986,81\n\n"
        "Lieferant: Schäfer AG\nBetrag: 99,90"
    )


@pytest.mark.parametrize(
    "text, first",
    [
        # The header lists choices or units: ";", "|" and tabs are its text.
        (
            "question,options (A|B|C|D),answer\n"
            "Capital of France?,Paris|Rome|Bonn|Oslo,A\n"
            "Capital of Italy?,Paris|Rome|Bonn|Oslo,B\n",
            "question: Capital of France?\noptions (A|B|C|D): Paris|Rome|Bonn|Oslo\n"
            "answer: A",
        ),
        (
            "name,amount (EUR; net; per month)\nAlder,5\nBerg,7\n",
            "name: Alder\namount (EUR; net; per month): 5",
        ),
        ("id,tags: a|b|c\n1,a\n2,b\n", "id: 1\ntags: a|b|c: a"),
        ("Sep=mean,Oct=mean\n1,2\n", "Sep=mean: 1\nOct=mean: 2"),
        (
            "question,options (A|B),answer\nWho?,Al|Bo,A\nWhen?,May|June,B\n"
            "Where?,Rome|Bonn,A\nWhy?,see sheet 2,B\nHow, then?,see sheet 2,A\n",
            "question: Who?\noptions (A|B): Al|Bo\nanswer: A",
        ),
        # Some rows are longer than the header (a comma that is not quoted).
        (
            "id,note\n1,sent\n2,paid; late, twice\n3,open\n4,open\n",
            "id: 1\nnote: sent",
        ),
        # One column.
        (
            "Remarks; open points\nPaid late\nCall back\n",
            "Remarks; open points: Paid late",
        ),
        ("note\nOk\nPaid, late; twice\n", "note: Ok"),
        ("note\nPaid; late\nSent; open\n", "note: Paid; late"),
        (
            "Remarks; open points\nPaid late; call back\nSent\nOpen\n",
            "Remarks; open points: Paid late; call back",
        ),
        # A comma table whose header alone could be another one.
        ("a;b\n", None),
    ],
)
def test_a_comma_table_and_a_single_column_stay_as_they_are(
    text: str, first: str | None, tmp_path: Path
) -> None:
    rows = _rows(tmp_path / "table.csv", text)
    assert (rows[0] if rows else None) == first
    # As before the separator was read from the file.
    assert rows == _rows(tmp_path / "table.csv", text, delimiter=",")


@pytest.mark.parametrize(
    "text, first",
    [
        # Commas in the header, and in most rows as many.
        (
            "Nr;Name, city;Amount\n1;Alder, Ulm;5,5\n2;Berg, Bonn;7\n3;Cedar;9,5\n"
            "4;Dorn, Kiel;8\n",
            "Nr: 1\nName, city: Alder, Ulm\nAmount: 5,5",
        ),
        # Another separator in the header and the rows.
        (
            "Nr|Terms (days; net)|Amount\n1|30; yes|5,5\n2|14; no|7,5\n",
            "Nr: 1\nTerms (days; net): 30; yes\nAmount: 5,5",
        ),
        (
            "Nr;Options (A|B|C|D)\n1;see sheet 2\n2;1,5|2,5|3,5|4,5\n",
            "Nr: 1\nOptions (A|B|C|D): see sheet 2",
        ),
        # Rows that end in a separator, and a title above the table.
        ("Nr;Amount\n1;5,5;\n2;6,5;\n", "Nr: 1\nAmount: 5,5\nNone: "),
        (
            "Terms;2026\nNr;Name;Amount\n1;Alder;5,5\n2;Berg;7,5\n",
            "Terms: Nr\n2026: Name\nNone: Amount",
        ),
        # A short row and blank lines, which are no rows.
        ("Nr;Amount\n1\n2;5,5\n3;6,5\n", "Nr: 1\nAmount: None"),
        ("Nr;Amount\n\n1;5,5\n\n\n2;6,5\n\n", "Nr: 1\nAmount: 5,5"),
        # A cell with a separator, quotes and a line end.
        ('Nr;Text\n1;"a;b\nc, d"\n2;"say ""x"""\n', "Nr: 1\nText: a;b\nc, d"),
    ],
)
def test_most_rows_and_the_header_tell_the_separator(
    text: str, first: str, tmp_path: Path
) -> None:
    assert _rows(tmp_path / "table.csv", text)[0] == first


def test_a_first_line_may_name_the_separator(tmp_path: Path) -> None:
    # Excel reads the separator from this line; it is no header and no row.
    path = tmp_path / "table.csv"
    expected = ["Nr: 1\nAmount: 5,5"]
    for line_end in ("\n", "\r\n", "\r"):
        for text in ("sep=;/Nr;Amount/1;5,5/", 'SEP=,/Nr,Amount/1,"5,5"/'):
            assert _rows(path, text.replace("/", line_end)) == expected
    # Any character, also one that is no separator otherwise, after a
    # byte-order mark too.
    assert _rows(path, "sep=#\nNr#Amount\n1#5,5\n") == expected
    assert _rows(path, "sep=;\nNr;Amount\n1;5,5\n", "utf-8-sig") == expected
    assert _rows(path, "sep=;\nNr;Amount\n1;5,5\n", "utf-16") == expected


def test_a_given_separator_or_dialect_is_used(tmp_path: Path) -> None:
    path = tmp_path / "table.csv"
    text = "Nr;Amount\n1;5,5\n"
    assert _rows(path, text, delimiter=",") == ["Nr;Amount: 1;5\nNone: 5"]
    assert _rows(path, text, dialect="excel-tab") == ["Nr;Amount: 1;5,5"]
    # Other arguments of csv.DictReader apply to the rows it is read from.
    text = "1;'5,5'\n2;'7; net'\n3;'8; net'\n"
    assert _rows(path, text, fieldnames=["Nr", "Amount"], quotechar="'") == [
        "Nr: 1\nAmount: 5,5",
        "Nr: 2\nAmount: 7; net",
        "Nr: 3\nAmount: 8; net",
    ]
    # "1,5" is no number, but a comma separates here.
    text = '"Nr","Amount"\n1,5\n2\n'
    assert _rows(path, text, quoting=csv.QUOTE_NONNUMERIC) == [
        "Nr: 1.0\nAmount: 5.0",
        "Nr: 2.0\nAmount: None",
    ]


def test_a_long_table_is_read_from_its_first_rows(tmp_path: Path) -> None:
    # The rows further down do not change what the file is.
    head = "Nr;Amount\n" + "".join(f"{n};{n},5\n" for n in range(60))
    tail = "".join(f"{n},1,2\n" for n in range(500))
    rows = _rows(tmp_path / "table.csv", head + tail)
    assert rows[0] == "Nr: 0\nAmount: 0,5"
    assert len(rows) == 560


def test_a_cell_over_the_limit_of_the_csv_module_is_an_error_as_before(
    tmp_path: Path,
) -> None:
    text = "id,text\n1," + "x; " * 60_000 + "\n"
    with pytest.raises(csv.Error, match="field larger than field limit"):
        _rows(tmp_path / "table.csv", text)
