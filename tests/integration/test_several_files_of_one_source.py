# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""A source given by several pre-parsed ``Document`` JSON files, one per page,
say: each records the source's path, so together they are one document of the
registry. The files record it under the corpus root or elsewhere (each is then
a document of its own); on the embedded stores, with the registry on, what is
stored follows the files on disk either way, and a file that cannot be read
costs no stored text."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from tests.fixtures.doc_status_records import all_records
from tests.integration import test_embedded_e2e as e2e
from tests.integration.test_embedded_e2e import no_aws  # noqa: F401 - fixture
from tests.integration.test_pre_parsed_load_failures import _PreParsedCorpus

pytestmark = [pytest.mark.integration, pytest.mark.usefixtures("no_aws")]

PAGES = {
    "p1.json": "Vendor and Depot trade widgets.",
    "p2.json": "Carrier and Buyer trade gadgets.",
    "p3.json": "Vendor and Buyer trade steel.",
}
EDITED = "Carrier and Depot trade copper."
ADDED = "Vendor and Carrier trade glass."


def _files(
    corpus: _PreParsedCorpus, pages: dict[str, str], source: str = "report.pdf"
) -> dict[str, str]:
    return {
        name: json.dumps(
            {
                "page_content": text,
                "document_id": name,
                "file_name": source,
                "file_path": str(corpus.origin / source),
                "metadata": {},
            }
        )
        for name, text in pages.items()
    }


def _broken(file: str, how: str) -> str:
    if how == "not JSON":
        return file[: len(file) // 2]
    # A filter key the loader refuses: the file still names its source.
    body = json.loads(file)
    body["metadata"] = {"filters": {"budget.owner": "x"}}
    return json.dumps(body)


def _stored(corpus: _PreParsedCorpus) -> list[str]:
    prefix = corpus.config.indexing.opensearch.text_units_index_prefix
    return sorted(
        hit["_source"]["text"]
        for hit in e2e._stored(corpus.config, corpus.providers, prefix)
    )


@pytest.mark.parametrize("page", ["p1.json", "p2.json", "p3.json"])
@pytest.mark.parametrize("under_root", [True, False], ids=["under-root", "outside"])
def test_a_change_to_any_file_of_a_source_is_indexed(
    tmp_path: Path, under_root: bool, page: str
) -> None:
    # Regression: under the root the last file's text stood for the source, so
    # a change to another one read as no change, on every later run.
    corpus = _PreParsedCorpus(tmp_path, under_root)
    corpus.run(_files(corpus, PAGES), "first")
    assert corpus.recorded_paths() == (
        ["report.pdf"] if under_root else ["p1.json", "p2.json", "p3.json"]
    )
    edited = {**PAGES, page: EDITED}
    removed = {name: text for name, text in PAGES.items() if name != page}
    # Named so that it is read before p2.json.
    added = {**removed, "p10.json": ADDED}
    for number, pages in enumerate((edited, removed, added, PAGES)):
        corpus.run(_files(corpus, pages), f"run-{number}")
        assert _stored(corpus) == sorted(pages.values())

    # And nothing is processed again while no file changes, a reset between.
    assert corpus.run(_files(corpus, PAGES), "same").incremental_delta.is_empty
    corpus.config.indexing.reset = True
    corpus.run(_files(corpus, PAGES), "reset")
    corpus.config.indexing.reset = False
    assert corpus.run(_files(corpus, PAGES), "after").incremental_delta.is_empty
    assert _stored(corpus) == sorted(PAGES.values())


@pytest.mark.parametrize("page", ["p1.json", "p2.json", "p3.json"])
@pytest.mark.parametrize("how", ["refused", "not JSON"])
def test_a_source_is_kept_while_one_of_its_files_cannot_be_read(
    tmp_path: Path, how: str, page: str
) -> None:
    corpus = _PreParsedCorpus(tmp_path, under_root=True)
    single = {"other.json": "Depot and Buyer trade paper."}
    corpus.run(
        {**_files(corpus, PAGES), **_files(corpus, single, "other.pdf")}, "first"
    )
    # Another page is edited meanwhile, and a source of one file.
    meanwhile = {**PAGES, "p3.json" if page != "p3.json" else "p1.json": EDITED}
    files = _files(corpus, meanwhile)
    single = {"other.json": ADDED}
    others = _files(corpus, single, "other.pdf")

    context = corpus.run({**files, page: _broken(files[page], how), **others}, "broken")

    delta = context.incremental_delta
    named = {
        record.doc_id: record.file_path
        for record in all_records(corpus.providers.build_doc_status())
    }
    assert [named[doc_id] for doc_id in delta.changed] == ["other.pdf"]
    # Beside it, the path of the file itself, which no record is keyed by.
    assert {named.get(doc_id) for doc_id in delta.failed} == {"report.pdf", None}
    assert delta.deleted == []
    assert _stored(corpus) == sorted([*PAGES.values(), ADDED])

    corpus.run({**files, **others}, "fixed")
    assert _stored(corpus) == sorted([*meanwhile.values(), ADDED])


@pytest.mark.parametrize("page", ["p1.json", "p3.json"])
@pytest.mark.parametrize("run", ["first", "reset"])
def test_a_source_not_stored_yet_is_indexed_from_the_files_that_load(
    tmp_path: Path, run: str, page: str
) -> None:
    # Regression: a page that failed on the source's first run, or on a
    # reset, and was fixed later was never indexed.
    corpus = _PreParsedCorpus(tmp_path, under_root=True)
    good = _files(corpus, PAGES)
    if run == "reset":
        corpus.run(good, "first")
    corpus.config.indexing.reset = run == "reset"
    corpus.run({**good, page: _broken(good[page], "refused")}, run)
    corpus.config.indexing.reset = False
    loaded = [text for name, text in PAGES.items() if name != page]
    assert _stored(corpus) == sorted(loaded)
    # As it is stored now, until the page can be read.
    corpus.run({**good, page: _broken(good[page], "refused")}, "again")
    assert _stored(corpus) == sorted(loaded)
    corpus.run(good, "fixed")
    assert _stored(corpus) == sorted(PAGES.values())


@pytest.mark.parametrize("under_root", [True, False], ids=["under-root", "outside"])
def test_a_page_that_turns_blank_loses_its_text_and_fails_nothing(
    tmp_path: Path, under_root: bool
) -> None:
    # Regression: outside the root, where the page is a document of its own,
    # the run failed at text_chunking when nothing else had changed.
    corpus = _PreParsedCorpus(tmp_path, under_root)
    corpus.run(_files(corpus, PAGES), "first")
    blank = _files(corpus, {**PAGES, "p2.json": " "})
    context = corpus.run(blank, "blank")
    assert context.failed_source_files == []
    assert _stored(corpus) == sorted([PAGES["p1.json"], PAGES["p3.json"]])
    assert corpus.run(blank, "again").incremental_delta.is_empty
