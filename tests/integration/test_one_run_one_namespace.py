# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""One ingestion run writes one namespace (embedded stores, AWS-free).

A pre-parsed ``Document`` JSON can name a namespace in its ``index``
metadata. Resolution and clustering read a run's documents as one graph, so
two namespaces in one run mixed their entities, relationships and community
reports; and one that names none was written to ``default``, whatever
namespace the run was given.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from tests.integration import test_embedded_e2e as e2e
from tests.integration.test_pre_parsed_load_failures import (
    EVERY_ENTITY,
    _PreParsedCorpus,
)
from unified_kg_rag.domain.models import PipelineStageStatus
from unified_kg_rag.domain.models.config import SeedGraphConfig

pytestmark = [pytest.mark.integration, pytest.mark.usefixtures("no_aws")]

no_aws = e2e.no_aws


def _document(corpus: _PreParsedCorpus, name: str, index: Any = None) -> str:
    document = json.loads(corpus.document(name, {}))
    if index is not None:
        document["metadata"]["index"] = index
    return json.dumps(document)


def _stored(corpus: _PreParsedCorpus) -> dict[str, set[str]]:
    """The entity names each namespace of the stores holds."""
    vectors = corpus.providers.build_vector_indexer()
    graph = corpus.providers.build_graph_indexer()
    try:
        return {
            namespace: {name for _, name in graph.read_entity_names(namespace)}
            for namespace in vectors.ingested_suffixes() or []
        }
    finally:
        vectors.close()
        graph.close()


@pytest.mark.parametrize(
    ("run", "named"),
    [
        ("first", "tenant-b"),
        ("incremental", "tenant-b"),
        ("same pipeline id", "tenant-b"),
        ("reset", "tenant-b"),
        ("registry off", "tenant-b"),
        # Of the run's own namespace once the name is one a store takes.
        ("incremental", "Tenant B"),
        ("incremental", ["tenant-b"]),
        # The default namespace is another one, too.
        ("incremental", "default"),
        # Read as text, whatever JSON type the name has: a tenant's id.
        ("first", 1002),
        ("incremental", 0),
        # Every name of a list, not its first alone.
        ("incremental", ["tenant-a", "tenant-b"]),
    ],
)
def test_a_document_of_another_namespace_stops_the_run(
    tmp_path: Path, run: str, named: Any
) -> None:
    corpus = _PreParsedCorpus(tmp_path, under_root=False)
    corpus.config.processing.document_parsing.namespace = "tenant-a"
    corpus.config.providers.doc_status.enabled = run != "registry off"
    own = _document(corpus, "a", "tenant-a")
    if run != "first":
        corpus.run({"a.json": own}, "built")
    corpus.config.indexing.reset = run == "reset"
    before = _stored(corpus), len(corpus.server.chat_models)

    pipeline_id = "built" if run == "same pipeline id" else "mixed"
    files = {"a.json": own, "sub/b.json": _document(corpus, "b", named)}
    message = e2e._errors(corpus.run(files, pipeline_id, PipelineStageStatus.FAILED))

    value = named[-1] if isinstance(named, list) else named
    assert f"sub/b.json ({str(value)!r})" in message and "a.json (" not in message
    assert "'tenant-a'" in message and "--namespace" in message
    assert (_stored(corpus), len(corpus.server.chat_models)) == before

    # As the message says: the document without the name is the run's.
    corpus.config.indexing.reset = False
    corpus.run({**files, "sub/b.json": _document(corpus, "b")}, pipeline_id)
    assert _stored(corpus) == {"tenant-a": EVERY_ENTITY}


@pytest.mark.parametrize("registry", [True, False])
def test_a_document_that_names_no_namespace_is_the_runs(
    tmp_path: Path, registry: bool
) -> None:
    # Regression: it was written to 'default' without a word, and a later run
    # that no longer held its file left it there.
    corpus = _PreParsedCorpus(tmp_path, under_root=False)
    corpus.config.processing.document_parsing.namespace = "tenant-a"
    corpus.config.providers.doc_status.enabled = registry
    seed = tmp_path / "seed.jsonl"
    seed.write_text('{"kind": "node", "id": "n", "name": "Harbor", "type": "PLACE"}\n')
    corpus.config.processing.seed_graphs = [
        SeedGraphConfig(name="ports", kind="jsonl", path=str(seed), shards=1)
    ]
    files = {"a.json": _document(corpus, "a"), "b.json": _document(corpus, "b", "")}

    corpus.run(files, "first")

    assert _stored(corpus) == {"tenant-a": EVERY_ENTITY | {"Harbor"}}

    corpus.run({"a.json": files["a.json"]}, "gone")
    assert _stored(corpus) == {"tenant-a": {"Acme Inc", "Depot", "Harbor"}}


def test_a_number_that_is_the_runs_namespace_names_it(tmp_path: Path) -> None:
    corpus = _PreParsedCorpus(tmp_path, under_root=False)
    corpus.config.processing.document_parsing.namespace = "1001"
    files = {
        "a.json": _document(corpus, "a", 1001),
        "b.json": _document(corpus, "b", ["1001"]),
    }
    corpus.run(files, "first")
    assert _stored(corpus) == {"1001": EVERY_ENTITY}


def test_a_run_without_a_configured_namespace_takes_the_default_ones_name(
    tmp_path: Path,
) -> None:
    corpus = _PreParsedCorpus(tmp_path, under_root=False)
    files = {
        "a.json": _document(corpus, "a", "default"),
        "b.json": _document(corpus, "b"),
    }
    corpus.run(files, "first")
    assert _stored(corpus) == {"default": EVERY_ENTITY}
