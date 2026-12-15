# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""The search-engine surface ``OpenSearchIndexer`` and ``OpenSearchRetriever`` use.

``OpenSearchClient`` is the default implementation. Another engine that speaks
the same request/response shapes (the OpenSearch query DSL subset the indexer
and retriever build, and ``{"hits": {"hits": [...]}}`` responses) can be
injected instead, so both backends share one copy of the indexing and
retrieval logic. The method list is exactly what those two classes call;
``tests/unit/test_fake_port_signatures.py`` keeps ``OpenSearchClient``'s
signatures in step with it.

An engine may also have a ``store_identity`` attribute (a hashable naming
the store, equal for two clients of it): the indexer then reads each alias
and index mapping once per pipeline run (``shared.store_lookups``). An
engine without one is asked every time. An ``analyzes_alike(first, second)``
callable says whether two analyzer names tokenize alike on the engine: a live
text field mapped with either then takes the other's text (an engine without
one compares the names). An ``engine_name`` attribute names the engine in
messages (:func:`engine_name`; ``OpenSearch`` without one).
"""

from typing import Any, Protocol

from unified_kg_rag.domain.retrieval.store_names import suffixes_of_aliases
from unified_kg_rag.shared import get_logger

logger = get_logger(__name__)


def ingested_suffixes(
    client: Any, base: str, additional_suffix: str | None = None
) -> list[str] | None:
    """The suffixes ``client``'s engine holds an index of ``base`` for (each
    ingested namespace has a text units alias), sorted; ``None`` when it
    cannot be listed. Best-effort, for the error naming a suffix none exists
    for: one copy for the indexer and the retriever."""
    try:
        indices = client.get_aliases_by_index(f"{base}-*")
    except Exception as e:  # noqa: BLE001 - only the error's hint
        logger.debug("Listing the ingested suffixes failed: %s", e)
        return None
    return suffixes_of_aliases(
        (name for aliases in indices.values() for name in aliases),
        base,
        additional_suffix,
    )


# One search for a community report written without ``min_cut_depth``: by a
# release before 0.4.0, whose depths count from the coarsest root
# (``StoreInspection.holds_root_depth_reports``, the retriever's
# ``aholds_root_depth_reports``). A field query, which a principal allowed
# to search may run without the mapping read the build record needs.
ROOT_DEPTH_REPORT_SEARCH: dict[str, Any] = {
    "size": 1,
    "query": {"bool": {"must_not": [{"exists": {"field": "min_cut_depth"}}]}},
    "_source": False,
    "track_total_hits": False,
}


# How messages name an engine without an ``engine_name``: OpenSearch itself.
OPENSEARCH_ENGINE_NAME = "OpenSearch"


def engine_name(client: object) -> str:
    """How messages name ``client``'s engine: its ``engine_name``, else
    ``OPENSEARCH_ENGINE_NAME``."""
    name = getattr(client, "engine_name", None)
    return name if isinstance(name, str) and name else OPENSEARCH_ENGINE_NAME


class SearchEngineClient(Protocol):
    # --- writes -----------------------------------------------------------
    def bulk_index(
        self, index: str, documents: list[dict[str, Any]], refresh: bool = True
    ) -> dict[str, Any]: ...

    def bulk_delete(
        self, index: str, ids: list[str], refresh: bool = True
    ) -> dict[str, Any]: ...

    def bulk_update(
        self, index: str, documents: list[dict[str, Any]], refresh: bool = True
    ) -> dict[str, Any]: ...

    # --- index and alias administration -----------------------------------
    def create_index(
        self, index: str, body: dict[str, Any], *, exist_ok: bool = True
    ) -> None: ...

    def delete_alias(
        self, index_names: str | list[str], alias_names: str | list[str]
    ) -> None: ...

    def delete_indices(self, index_names: list[str]) -> None: ...

    def get_index_mappings(self, index_name: str) -> dict[str, Any]: ...

    def get_index_settings(self, index: str) -> dict[str, dict[str, Any]]: ...

    def put_index_meta(self, index_name: str, meta: dict[str, Any]) -> None: ...

    def put_index_mapping(self, index_name: str, body: dict[str, Any]) -> None: ...

    def get_index_name_by_alias(self, alias_name: str) -> str | None: ...

    def get_indices_by_alias(self, alias_name: str) -> list[str]: ...

    def get_aliases_by_index(self, index_pattern: str) -> dict[str, list[str]]: ...

    def update_alias(
        self,
        alias_name: str,
        new_index_name: str,
        remove_pattern: str | None = None,
    ) -> None: ...

    # --- reads --------------------------------------------------------------
    def search(self, **kwargs: Any) -> dict[str, Any]: ...

    async def asearch(self, **kwargs: Any) -> dict[str, Any]: ...

    async def aget_mappings(self, index: str) -> dict[str, dict[str, Any]]: ...

    async def aget_index_settings(self, index: str) -> dict[str, dict[str, Any]]: ...

    async def aindex_exists(self, index: str) -> bool: ...

    # --- lifecycle ----------------------------------------------------------
    def close(self) -> None: ...

    async def aclose(self) -> None: ...
