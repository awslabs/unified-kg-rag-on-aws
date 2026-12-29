# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""In-memory fake graph/vector stores for fast, AWS-free integration tests.

These conform to the write-side indexer ports (``GraphIndexer`` /
``VectorIndexer``) closely enough to drive ``IndexingManager`` and the
incremental path end to end, while recording what was written so tests can
assert idempotent upsert and delete-by-id behaviour without touching Neptune or
OpenSearch.
"""

from __future__ import annotations

import copy
import json
from collections.abc import Collection, Iterator, Mapping
from typing import Any, Literal

from unified_kg_rag.adapters.storage.neptune_codec import (
    IRI_PROPERTY,
    NAME_KEY_PROPERTY,
    census_row_from_edge,
    census_row_from_vertex,
    entity_from_vertex,
    entity_properties,
    relationship_from_edge,
    relationship_label,
    relationship_properties,
    stored_annotation,
)
from unified_kg_rag.domain.ingestion.base_processor import SEED_PROPERTIES_ATTRIBUTE
from unified_kg_rag.domain.ingestion.claim_resolver import claim_date_value
from unified_kg_rag.domain.ingestion.report_references import repointed_findings
from unified_kg_rag.domain.ingestion.seed_graph import (
    SEED_ONLY_SOURCE_KINDS,
    SEED_SOURCE_KIND,
    SOURCE_KINDS_FIELD,
    is_seed_unit,
)
from unified_kg_rag.domain.models import (
    Claim,
    CommunityFinding,
    Config,
    Constants,
    IndexBuildRecord,
    ReportCoverage,
)
from unified_kg_rag.ports.indexer import (
    STORED_ITEM_KINDS,
    AnnotatedKind,
    BaseIndexer,
    GraphCensusRow,
    IndexingStats,
    SchemaAnnotation,
    StoredAnnotation,
    StoredItemKind,
)

# The claim fields the OpenSearch claims index stores (``_prepare_claim_doc``).
_STORED_CLAIM_FIELDS = {
    "id",
    "subject_id",
    "subject_name",
    "object_id",
    "object_name",
    "type",
    "status",
    "start_date",
    "end_date",
    "description",
    "source_text",
    "text_unit_ids",
}


class _Recorder:
    """Shared id-keyed store with idempotent upsert + delete-by-id."""

    def __init__(self) -> None:
        # collection name -> {id: item}
        self.data: dict[str, dict[str, Any]] = {}

    def _put(self, collection: str, items: list[Any]) -> IndexingStats:
        stats = IndexingStats()
        bucket = self.data.setdefault(collection, {})
        for item in items:
            bucket[item.id] = item
            stats.add_success()
        return stats

    def close(self) -> None:
        """No-op teardown (mirrors the BaseIndexer.close default for in-memory
        stores), so the manager exercises the real close contract rather than
        falling through its AttributeError guard."""
        return None

    def ids(self, collection: str) -> set[str]:
        return set(self.data.get(collection, {}).keys())

    def delete(self, ids: list[str]) -> IndexingStats:
        stats = IndexingStats()
        id_set = set(ids)
        for bucket in self.data.values():
            for removed in id_set & set(bucket):
                del bucket[removed]
                stats.add_success()
        return stats


class FakeGraphStore:
    """In-memory stand-in for the Neptune graph indexer.

    Stores what Neptune would hold, not the models: each entity is the
    ``valueMap()`` of its vertex and each relationship is its edge (label,
    endpoints, properties), both encoded by the REAL ``neptune_codec`` the
    Neptune indexer writes with, and read back through the real decoders. A
    lossy encode/decode pair therefore fails the AWS-free tests too. Items are
    keyed by ``(suffix, id)``: ids are suffix-independent, and reads, deletes
    and counts are scoped per suffix like the label-scoped Neptune traversals.

    Neptune semantics kept: list properties of a vertex are set-cardinality
    (distinct values), a vertex write replaces every stored property (one
    absent from it is dropped), re-adding an edge replaces it, an edge whose
    endpoint vertex the suffix lacks is not written (a failed item, and the
    stored edge of its id is dropped), dropping a vertex drops its incident
    edges, and a full ``index_entities`` first clears the suffix's entity
    vertices.
    """

    def __init__(self, config: Config | None = None) -> None:
        self._max_length = (config or Config()).indexing.neptune.property_max_length
        # collection -> {(suffix, id): stored value map / edge row / model}
        self.data: dict[str, dict[tuple[str, str], Any]] = {}
        # The keys a rebuild in place wrote (begin_rebuild .. end_rebuild).
        self._rebuilt: set[tuple[str, str, str]] | None = None
        # What a query would see, sampled at every write of a rebuild (for
        # tests of the in-place rebuild): (entity ids, relationship ids).
        self.snapshots: list[tuple[set[str], set[str]]] = []
        # The ids of the edges whose rank was set in place, in write order.
        self.rank_updates: list[str] = []

    def close(self) -> None:
        return None

    def begin_rebuild(self, suffixes: Collection[str]) -> bool:
        self._rebuilt = set()
        return True

    def end_rebuild(self, suffixes: Collection[str], sweep: bool = True) -> None:
        written, self._rebuilt = self._rebuilt or set(), None
        if not sweep:
            return
        for collection in ("relationships", "entities", "communities"):
            bucket = self.data.get(collection, {})
            stale = [
                key
                for key in bucket
                if key[0] in suffixes and (collection, *key) not in written
            ]
            if collection == "entities":
                for suffix in suffixes:
                    self._drop_vertices(suffix, [i for s, i in stale if s == suffix])
            else:
                for key in stale:
                    bucket.pop(key, None)

    def _wrote(self, collection: str, key: tuple[str, str]) -> None:
        if self._rebuilt is not None:
            self._rebuilt.add((collection, *key))
            self.snapshots.append((self.ids("entities"), self.ids("relationships")))

    def ids(self, collection: str) -> set[str]:
        return {item_id for _, item_id in self.data.get(collection, {})}

    def clear(self, suffixes: list[str]) -> None:
        for bucket in self.data.values():
            for key in [key for key in bucket if key[0] in suffixes]:
                del bucket[key]

    def initialize(self) -> None:
        return None

    # --- writes ------------------------------------------------------------

    def index_entities(
        self, entities: list[Any], *, suffixes: Collection[str] = ()
    ) -> IndexingStats:
        if self._rebuilt is None:
            for suffix in {BaseIndexer.get_suffix(e) for e in entities} | set(suffixes):
                self._drop_vertices(suffix, list(self.ids("entities")))
        return self.upsert_entities(entities)

    def upsert_entities(self, entities: list[Any]) -> IndexingStats:
        stats = IndexingStats(total_items=len(entities))
        bucket = self.data.setdefault("entities", {})
        for entity in entities:
            # The write replaces the stored properties, as Neptune's does.
            value_map: dict[str, Any] = {"id": [entity.id]}
            for key, value in entity_properties(entity, self._max_length).items():
                values = value if isinstance(value, list) else [value]
                value_map[key] = list(dict.fromkeys(values))
            key = (BaseIndexer.get_suffix(entity), entity.id)
            bucket[key] = value_map
            self._wrote("entities", key)
            stats.add_success()
        return stats

    def index_relationships(self, relationships: list[Any]) -> IndexingStats:
        return self.upsert_relationships(relationships)

    def upsert_relationships(self, relationships: list[Any]) -> IndexingStats:
        stats = IndexingStats(total_items=len(relationships))
        bucket = self.data.setdefault("relationships", {})
        vertices = self.data.get("entities", {})
        for rel in relationships:
            suffix = BaseIndexer.get_suffix(rel)
            # An edge runs between the suffix's entity vertices: one whose
            # endpoint vertex the suffix lacks is not written, and its stored
            # copy stays (see NeptuneIndexer._write_relationships).
            missing = [
                end
                for end in (rel.source_id, rel.target_id)
                if (suffix, end) not in vertices
            ]
            if missing:
                stats.add_error(
                    f"endpoint entity '{missing[0]}' not found", ids=[rel.id]
                )
                continue
            bucket[(suffix, rel.id)] = {
                "props": {
                    "id": rel.id,
                    **relationship_properties(rel, self._max_length),
                },
                "label": relationship_label(rel),
                "source_id": rel.source_id,
                "target_id": rel.target_id,
            }
            self._wrote("relationships", (suffix, rel.id))
            stats.add_success()
        return stats

    def update_relationship_ranks(self, relationships: list[Any]) -> IndexingStats:
        """Set the stored edges' rank in place; an edge not stored fails."""
        relationships = list(
            {(BaseIndexer.get_suffix(r), r.id): r for r in relationships}.values()
        )
        stats = IndexingStats(total_items=len(relationships))
        bucket = self.data.setdefault("relationships", {})
        for rel in relationships:
            key = (BaseIndexer.get_suffix(rel), rel.id)
            if key not in bucket:
                stats.add_error("edge not stored", ids=[rel.id])
                continue
            props = {k: v for k, v in bucket[key]["props"].items() if k != "rank"}
            if rel.rank is not None:
                props["rank"] = rel.rank
            bucket[key] = {**bucket[key], "props": props}
            self.rank_updates.append(rel.id)
            stats.add_success()
        return stats

    def index_communities(
        self, communities: list[Any], *, suffixes: Collection[str] = ()
    ) -> IndexingStats:
        bucket = self.data.setdefault("communities", {})
        replaced = {BaseIndexer.get_suffix(c) for c in communities} | set(suffixes)
        if self._rebuilt is None:
            for key in [key for key in bucket if key[0] in replaced]:
                del bucket[key]
        return self.upsert_communities(communities)

    def upsert_communities(self, communities: list[Any]) -> IndexingStats:
        stats = IndexingStats(total_items=len(communities))
        bucket = self.data.setdefault("communities", {})
        for comm in communities:
            key = (BaseIndexer.get_suffix(comm), comm.id)
            bucket[key] = comm
            self._wrote("communities", key)
            stats.add_success()
        return stats

    def delete_by_id(self, ids: list[str], suffix: str | None = None) -> IndexingStats:
        stats = IndexingStats(total_items=len(ids))
        scope = suffix or Constants.DEFAULT_SUFFIX.value
        edges = self.data.get("relationships", {})
        for item_id in ids:
            edges.pop((scope, item_id), None)
        self._drop_vertices(scope, ids)
        stats.add_success(len(ids))
        return stats

    def _drop_vertices(self, suffix: str, ids: list[str]) -> None:
        dropped = set(ids)
        for collection in ("entities", "communities"):
            bucket = self.data.get(collection, {})
            for item_id in dropped:
                bucket.pop((suffix, item_id), None)
        edges = self.data.get("relationships", {})
        for key in [
            key
            for key, edge in edges.items()
            if key[0] == suffix
            and (edge["source_id"] in dropped or edge["target_id"] in dropped)
        ]:
            del edges[key]

    def write_schema_annotations(
        self,
        kind: AnnotatedKind,
        annotations: Mapping[str, SchemaAnnotation],
        suffix: str | None = None,
    ) -> IndexingStats:
        # In place: a vertex's values are one-value lists, an edge's bare.
        scope = suffix or Constants.DEFAULT_SUFFIX.value
        bucket = self.data.get(kind, {})
        iri = IRI_PROPERTY[kind]
        for item_id, values in annotations.items():
            stored = bucket.get((scope, item_id))
            if stored is None:
                continue
            props = stored if kind == "entities" else stored["props"]
            for key, value in zip(("in_schema", iri), values, strict=True):
                props.pop(key, None)
                if value is not None:
                    props[key] = [value] if kind == "entities" else value
        return IndexingStats(
            total_items=len(annotations), successful_items=len(annotations)
        )

    # --- reads ---------------------------------------------------------------

    def read_entities(self, ids: list[str], suffix: str | None = None) -> list[Any]:
        bucket = self.data.get("entities", {})
        scope = suffix or Constants.DEFAULT_SUFFIX.value
        rows = [bucket[(scope, i)] for i in ids if (scope, i) in bucket]
        return [e for e in (entity_from_vertex(row) for row in rows) if e]

    def read_relationships(
        self, ids: list[str], suffix: str | None = None
    ) -> list[Any]:
        bucket = self.data.get("relationships", {})
        scope = suffix or Constants.DEFAULT_SUFFIX.value
        rows = [bucket[(scope, i)] for i in ids if (scope, i) in bucket]
        rels = (
            relationship_from_edge(
                row["props"], row["label"], row["source_id"], row["target_id"]
            )
            for row in rows
        )
        return [r for r in rels if r]

    def read_schema_annotations(
        self, kind: AnnotatedKind, suffix: str | None = None
    ) -> dict[str, StoredAnnotation]:
        scope = suffix or Constants.DEFAULT_SUFFIX.value
        return {
            item_id: (
                stored_annotation(row, kind, (row.get("type") or [None])[0])
                if kind == "entities"
                else stored_annotation(row["props"], kind, row["label"])
            )
            for (s, item_id), row in self.data.get(kind, {}).items()
            if s == scope
        }

    def scan_census_rows(
        self,
        kind: AnnotatedKind,
        suffix: str | None = None,
        *,
        page_size: int | None = None,
    ) -> Iterator[list[GraphCensusRow]]:
        scope = suffix or Constants.DEFAULT_SUFFIX.value
        bucket = self.data.get(kind, {})
        ids = sorted(i for s, i in bucket if s == scope)
        size = max(page_size or 1000, 1)
        for start in range(0, len(ids), size):
            rows = [bucket[(scope, i)] for i in ids[start : start + size]]
            page = (
                (
                    census_row_from_vertex(row)
                    if kind == "entities"
                    else census_row_from_edge(
                        row["props"], row["label"], row["source_id"], row["target_id"]
                    )
                )
                for row in rows
            )
            yield [row for row in page if row is not None]

    def holds_any_item(self, suffix: str | None = None) -> bool:
        scope = suffix or Constants.DEFAULT_SUFFIX.value
        return any(s == scope for s, _ in self.data.get("entities", {}))

    def holds_any_relationship(self, suffix: str | None = None) -> bool:
        scope = suffix or Constants.DEFAULT_SUFFIX.value
        return any(s == scope for s, _ in self.data.get("relationships", {}))

    def count_communities(self, suffix: str | None = None) -> int:
        scope = suffix or Constants.DEFAULT_SUFFIX.value
        return sum(s == scope for s, _ in self.data.get("communities", {}))

    def read_entity_names(self, suffix: str | None = None) -> list[tuple[str, str]]:
        scope = suffix or Constants.DEFAULT_SUFFIX.value
        return [
            (item_id, row["name"][0])
            for (s, item_id), row in self.data.get("entities", {}).items()
            if s == scope
        ]

    def find_ids_citing(
        self,
        text_unit_ids: list[str],
        suffix: str | None = None,
        *,
        communities: bool = False,
    ) -> dict[str, list[str]] | None:
        scope = suffix or Constants.DEFAULT_SUFFIX.value
        wanted = set(text_unit_ids)
        found: dict[str, list[str]] = {}
        for (s, item_id), item in self.data.get(
            "communities" if communities else "entities", {}
        ).items():
            units = (
                list(item.text_unit_ids or [])
                if communities
                else list(item.get("text_unit_ids", []))
            )
            if s == scope and wanted.intersection(units):
                found[item_id] = units
        return found

    def read_communities(
        self, ids: list[str], suffix: str | None = None
    ) -> list[Any] | None:
        # As a vertex holds it: no member or relationship ids.
        scope = suffix or Constants.DEFAULT_SUFFIX.value
        bucket = self.data.get("communities", {})
        return [
            bucket[(scope, i)].model_copy(
                update={"entity_ids": None, "relationship_ids": None}, deep=True
            )
            for i in dict.fromkeys(ids)
            if (scope, i) in bucket
        ]

    def read_community_children(
        self, ids: list[str], suffix: str | None = None
    ) -> dict[str, list[str]] | None:
        communities = self.read_communities(ids, suffix)
        if communities is None:
            return None
        return {c.id: list(c.children or []) for c in communities}

    def find_relationship_ids_citing(
        self, text_unit_ids: list[str], suffix: str | None = None
    ) -> dict[str, list[str]] | None:
        scope = suffix or Constants.DEFAULT_SUFFIX.value
        wanted = set(text_unit_ids)
        found: dict[str, list[str]] = {}
        for (s, item_id), edge in self.data.get("relationships", {}).items():
            units = json.loads(edge["props"].get("text_unit_ids") or "[]")
            if s == scope and wanted.intersection(units):
                found[item_id] = units
        return found

    def find_entity_ids_by_name_key(
        self, name_keys: list[str], suffix: str | None = None
    ) -> list[str] | None:
        scope = suffix or Constants.DEFAULT_SUFFIX.value
        wanted = set(name_keys)
        return sorted(
            item_id
            for (s, item_id), row in self.data.get("entities", {}).items()
            if s == scope and wanted.intersection(row.get(NAME_KEY_PROPERTY, []))
        )

    def read_neighbor_ids(
        self,
        entity_ids: list[str],
        suffix: str | None = None,
        *,
        document_backed: bool = False,
    ) -> dict[str, list[str]]:
        scope = suffix or Constants.DEFAULT_SUFFIX.value
        stored = {i for s, i in self.data.get("entities", {}) if s == scope}
        neighbors: dict[str, set[str]] = {i: set() for i in entity_ids if i in stored}
        for (s, _), edge in self.data.get("relationships", {}).items():
            if s != scope:
                continue
            # The stores' predicate: the edge's stored source kinds, as the
            # graph codec encodes them (a list as a JSON string).
            kinds = edge["props"].get(SOURCE_KINDS_FIELD)
            if document_backed and kinds == SEED_ONLY_SOURCE_KINDS:
                continue
            for a, b in (
                (edge["source_id"], edge["target_id"]),
                (edge["target_id"], edge["source_id"]),
            ):
                if a in neighbors and b in stored:
                    neighbors[a].add(b)
        return {i: sorted(ids) for i, ids in neighbors.items()}

    def count_neighbors(
        self,
        entity_ids: list[str],
        suffix: str | None = None,
        at_most: int | None = None,
    ) -> dict[str, int]:
        return {
            i: len(n) if at_most is None else min(len(n), at_most)
            for i, n in self.read_neighbor_ids(entity_ids, suffix).items()
        }

    def find_incident_relationship_ids(
        self, entity_ids: list[str], suffix: str | None = None
    ) -> list[str]:
        # Model the real contract: ids of stored relationships whose source or
        # target endpoint is one of the given entities (these become orphaned
        # when the entity is deleted).
        targets = set(entity_ids)
        return sorted(
            {
                item_id
                for (s, item_id), edge in self.data.get("relationships", {}).items()
                if s == (suffix or Constants.DEFAULT_SUFFIX.value)
                and (edge["source_id"] in targets or edge["target_id"] in targets)
            }
        )


class FakeVectorStore(_Recorder):
    """In-memory stand-in for the OpenSearch vector indexer."""

    def __init__(self, opensearch_config: Any | None = None) -> None:
        super().__init__()
        # IndexingManager.delete_documents reads index prefixes off this.
        self.opensearch_config = opensearch_config
        # Records (alias_prefix, suffix) of each delete_by_id call so tests can
        # assert per-index routing (delete is fanned out once per index prefix).
        self.delete_calls: list[tuple[str, str]] = []
        self.builds: dict[str, IndexBuildRecord] = {}
        # The extraction store: (suffix, key) -> record payload.
        self.extraction_records: dict[tuple[str, str], dict[str, Any]] = {}
        # (suffix, id) of the community reports flagged outdated.
        self.outdated_reports: set[tuple[str, str]] = set()

    def clear(self, suffixes: list[str]) -> None:
        # Only the given suffixes' documents, like the per-alias delete.
        for bucket in self.data.values():
            for item_id in [
                i
                for i, item in bucket.items()
                if BaseIndexer.get_suffix(item) in suffixes
            ]:
                del bucket[item_id]

    def check_index_settings(self, suffix: str | None = None) -> None:
        # Records no index settings, so any run's match.
        return None

    def check_document_filters(
        self, keys: Collection[str], suffix: str | None = None
    ) -> None:
        # Holds the items as they are, so any filter value.
        return None

    def set_doc_status_tracking(self, tracked: bool) -> None:
        return None

    def set_embedding_reuse(self, reuse: bool) -> None:
        return None

    def set_replaced_vector_keeping(self, keep: bool) -> None:
        return None

    def record_build(
        self, record: IndexBuildRecord, suffix: str | None
    ) -> IndexBuildRecord | None:
        # The latest build per suffix, as the indices' _meta would hold it.
        key = suffix or Constants.DEFAULT_SUFFIX.value
        previous = self.builds.get(key)
        self.builds[key] = record.over(
            previous.model_dump(mode="json") if previous else None
        )
        return self.builds[key]

    # No summary tree: the summary_tree stage skips on this store.
    def scan_text_unit_pages(
        self,
        suffix: str | None,
        *,
        fields: list[str],
        page_size: int | None = None,
    ) -> Iterator[list[dict[str, Any]]] | None:
        return None

    def read_text_unit_fields(
        self, ids: list[str], suffix: str | None, *, fields: list[str]
    ) -> list[dict[str, Any]] | None:
        return None

    def read_summary_nodes(
        self, suffix: str | None, *, fields: list[str]
    ) -> list[dict[str, Any]] | None:
        return None

    def read_summary_tree_record(self, suffix: str | None) -> dict[str, Any] | None:
        return None

    def embed_summary_texts(
        self, texts: list[str], suffix: str | None
    ) -> list[list[float] | None] | None:
        return None

    def write_summary_tree(
        self,
        nodes: list[Any],
        vectors: Mapping[str, Collection[float]],
        suffix: str | None,
        record: dict[str, Any],
    ) -> IndexingStats:
        stats = IndexingStats(total_items=len(nodes))
        stats.add_error("FakeVectorStore keeps no summary tree", max(1, len(nodes)))
        return stats

    def delete_summary_nodes_citing(
        self, text_unit_ids: list[str], suffix: str
    ) -> IndexingStats:
        return IndexingStats()

    def delete_summary_nodes_outside(
        self, text_unit_ids: Collection[str], suffix: str
    ) -> IndexingStats:
        return IndexingStats()

    def delete_summary_tree(self, suffix: str) -> IndexingStats:
        return IndexingStats()

    def add_build_artifacts(
        self, artifacts: Collection[Any], suffix: str | None
    ) -> bool:
        key = suffix or Constants.DEFAULT_SUFFIX.value
        record = self.builds.get(key)
        if record is None or record.artifacts is None:
            return False
        if set(artifacts) <= set(record.artifacts):
            return False
        self.builds[key] = record.with_artifacts({*record.artifacts, *artifacts})
        return True

    def drop_build_artifacts(
        self, artifacts: Collection[Any], suffix: str | None
    ) -> bool:
        key = suffix or Constants.DEFAULT_SUFFIX.value
        record = self.builds.get(key)
        if record is None or record.artifacts is None:
            return False
        if not set(artifacts) & set(record.artifacts):
            return False
        self.builds[key] = record.with_artifacts(set(record.artifacts) - set(artifacts))
        return True

    def read_build_record(self, suffix: str | None) -> dict[str, Any] | None:
        record = self.builds.get(suffix or Constants.DEFAULT_SUFFIX.value)
        return record.model_dump(mode="json") if record is not None else None

    def _of_suffix(self, kind: str, suffix: str | None) -> list[Any]:
        wanted = suffix or Constants.DEFAULT_SUFFIX.value
        return sorted(
            (
                item
                for item in self.data.get(kind, {}).values()
                if BaseIndexer.get_suffix(item) == wanted
            ),
            key=lambda item: str(item.id),
        )

    def ingested_suffixes(self) -> list[str] | None:
        # The suffixes a text unit is stored under.
        return sorted(
            {
                BaseIndexer.get_suffix(item) or Constants.DEFAULT_SUFFIX.value
                for item in self.data.get("text_units", {}).values()
            }
        )

    def describe_indices(self, suffix: str | None) -> list[dict[str, Any]]:
        # One "index" per kind that holds an item of the suffix.
        name = suffix or Constants.DEFAULT_SUFFIX.value
        described = []
        for kind in STORED_ITEM_KINDS:
            items = self._of_suffix(kind, suffix)
            described.append(
                {
                    "kind": kind,
                    "alias": f"{kind}-{name}",
                    "index": f"{kind}-{name}" if items else None,
                    "documents": len(items) if items else None,
                    "meta": {},
                }
            )
        return described

    def scan_items(
        self,
        kind: StoredItemKind,
        suffix: str | None,
        *,
        page_size: int | None = None,
    ) -> Iterator[list[dict[str, Any]]]:
        items = [
            item.model_dump(mode="json", exclude_none=True)
            for item in self._of_suffix(kind, suffix)
        ]
        size = page_size or 10_000
        for start in range(0, len(items), size):
            yield items[start : start + size]

    def initialize(self) -> None:
        return None

    def _replace(
        self, collection: str, items: list[Any], suffixes: Collection[str]
    ) -> IndexingStats:
        """Full build: the items replace those of their and ``suffixes``'s
        suffixes (the alias swap onto a new index)."""
        bucket = self.data.setdefault(collection, {})
        replaced = {BaseIndexer.get_suffix(item) for item in items} | set(suffixes)
        for item_id in [
            i for i, item in bucket.items() if BaseIndexer.get_suffix(item) in replaced
        ]:
            del bucket[item_id]
        return self._put(collection, items)

    def index_text_units(
        self, text_units: list[Any], *, suffixes: Collection[str] = ()
    ) -> IndexingStats:
        return self._replace("text_units", text_units, suffixes)

    def index_entities(
        self, entities: list[Any], *, suffixes: Collection[str] = ()
    ) -> IndexingStats:
        return self._replace("entities", entities, suffixes)

    def index_relationships(
        self, relationships: list[Any], *, suffixes: Collection[str] = ()
    ) -> IndexingStats:
        return self._replace("relationships", relationships, suffixes)

    def index_community_reports(
        self, reports: list[Any], *, suffixes: Collection[str] = ()
    ) -> IndexingStats:
        return self._replace("community_reports", reports, suffixes)

    def index_claims(
        self, claims: list[Any], *, suffixes: Collection[str] = ()
    ) -> IndexingStats:
        return self._replace("claims", claims, suffixes)

    def upsert_text_units(self, text_units: list[Any]) -> IndexingStats:
        return self._put("text_units", text_units)

    def upsert_entities(self, entities: list[Any]) -> IndexingStats:
        return self._put("entities", entities)

    def upsert_relationships(self, relationships: list[Any]) -> IndexingStats:
        return self._put("relationships", relationships)

    def upsert_claims(self, claims: list[Any]) -> IndexingStats:
        return self._put("claims", claims)

    def upsert_community_reports(self, reports: list[Any]) -> IndexingStats:
        # A report written again is no longer outdated.
        self.outdated_reports -= {(BaseIndexer.get_suffix(r), r.id) for r in reports}
        return self._put("community_reports", reports)

    def read_community_reports(
        self, ids: list[str], suffix: str | None = None
    ) -> list[Any] | None:
        wanted = suffix or Constants.DEFAULT_SUFFIX.value
        bucket = self.data.get("community_reports", {})
        return [
            bucket[i].model_copy(deep=True)
            for i in sorted(set(ids))
            if i in bucket and BaseIndexer.get_suffix(bucket[i]) == wanted
        ]

    def mark_reports_outdated(
        self, report_ids: list[str], suffix: str | None = None
    ) -> IndexingStats:
        wanted = suffix or Constants.DEFAULT_SUFFIX.value
        bucket = self.data.get("community_reports", {})
        stats = IndexingStats(total_items=len(set(report_ids)))
        for report_id in sorted(set(report_ids)):
            report = bucket.get(report_id)
            if report is None or BaseIndexer.get_suffix(report) != wanted:
                stats.add_error("document missing", ids=[report_id])
                continue
            self.outdated_reports.add((wanted, report_id))
            stats.add_success()
        return stats

    def _update(
        self, collection: str, items: list[Any], fields: tuple[str, ...]
    ) -> IndexingStats:
        """Partial update, as the OpenSearch lineage updates write it: only
        ``fields`` and the document ``filters`` of stored documents in the
        item's suffix (an item tagged with another suffix finds no document).
        Every other stored attribute (seed properties, extracted attributes)
        stays as it was written."""
        stats = IndexingStats(total_items=len(items))
        bucket = self.data.setdefault(collection, {})
        key = Constants.FILTERS.value
        for item in items:
            stored = bucket.get(item.id)
            if stored is not None and BaseIndexer.get_suffix(
                stored
            ) == BaseIndexer.get_suffix(item):
                attributes = dict(stored.attributes or {})
                filters = (item.attributes or {}).get(key)
                if isinstance(filters, dict) and filters:
                    attributes[key] = copy.deepcopy(filters)
                else:
                    attributes.pop(key, None)
                bucket[item.id] = stored.model_copy(
                    update={
                        **{name: getattr(item, name) for name in fields},
                        "attributes": attributes or None,
                    }
                )
            stats.add_success()
        return stats

    def update_entity_lineage(self, entities: list[Any]) -> IndexingStats:
        return self._update("entities", entities, ("text_unit_ids", "rank"))

    def holds_any_item(self, suffix: str | None = None) -> bool:
        wanted = suffix or Constants.DEFAULT_SUFFIX.value
        return any(
            BaseIndexer.get_suffix(item) == wanted
            for kind in ("entities", "relationships")
            for item in self.data.get(kind, {}).values()
        )

    def holds_any_text_unit(self, suffix: str | None = None) -> bool:
        wanted = suffix or Constants.DEFAULT_SUFFIX.value
        return any(
            BaseIndexer.get_suffix(item) == wanted
            for item in self.data.get("text_units", {}).values()
        )

    def read_report_coverage(self, suffix: str | None = None) -> ReportCoverage:
        reports = self._of_suffix("community_reports", suffix)
        reported = {report.community_id for report in reports}
        uncovered = [
            unit
            for unit in self._of_suffix("text_units", suffix)
            if not reported & set(unit.community_ids or [])
            and not is_seed_unit(unit.id)
        ]
        return ReportCoverage(
            reports=len(reports),
            uncovered_text_units=len(uncovered),
            uncovered_documents=len(
                {d for unit in uncovered for d in unit.document_ids or []}
            ),
        )

    def holds_root_depth_reports(self, suffix: str | None = None) -> bool:
        wanted = suffix or Constants.DEFAULT_SUFFIX.value
        return any(
            BaseIndexer.get_suffix(item) == wanted
            and getattr(item, "min_cut_depth", None) is None
            for item in self.data.get("community_reports", {}).values()
        )

    def read_schema_annotations(
        self, kind: AnnotatedKind, suffix: str | None = None
    ) -> dict[str, StoredAnnotation]:
        wanted = suffix or Constants.DEFAULT_SUFFIX.value
        iri = IRI_PROPERTY[kind]
        return {
            item_id: StoredAnnotation(
                # The relationships index does not store the type.
                type=(item.type or "") if kind == "entities" else None,
                in_schema=item.in_schema,
                iri=getattr(item, iri),
            )
            for item_id, item in self.data.get(kind, {}).items()
            if BaseIndexer.get_suffix(item) == wanted
        }

    def write_schema_annotations(
        self,
        kind: AnnotatedKind,
        annotations: Mapping[str, SchemaAnnotation],
        suffix: str | None = None,
    ) -> IndexingStats:
        wanted = suffix or Constants.DEFAULT_SUFFIX.value
        bucket = self.data.get(kind, {})
        iri = IRI_PROPERTY[kind]
        for item_id, (in_schema, iri_value) in annotations.items():
            stored = bucket.get(item_id)
            if stored is not None and BaseIndexer.get_suffix(stored) == wanted:
                bucket[item_id] = stored.model_copy(
                    update={"in_schema": in_schema, iri: iri_value}
                )
        return IndexingStats(
            total_items=len(annotations), successful_items=len(annotations)
        )

    def read_text_unit_attributes(
        self, ids: list[str], suffix: str | None = None
    ) -> dict[str, dict[str, Any]]:
        bucket = self.data.get("text_units", {})
        wanted = suffix or Constants.DEFAULT_SUFFIX.value
        return {
            i: copy.deepcopy(bucket[i].attributes or {})
            for i in ids
            if i in bucket and BaseIndexer.get_suffix(bucket[i]) == wanted
        }

    def prune_text_unit_communities(
        self, community_ids: list[str], suffix: str | None = None
    ) -> IndexingStats:
        wanted = suffix or Constants.DEFAULT_SUFFIX.value
        gone = set(community_ids)
        stats = IndexingStats()
        for unit in self.data.get("text_units", {}).values():
            if BaseIndexer.get_suffix(unit) == wanted and gone & set(
                unit.community_ids or []
            ):
                unit.community_ids = [
                    c for c in unit.community_ids or [] if c not in gone
                ]
                stats.add_success()
        return stats

    def read_text_unit_ids(
        self, ids: list[str], suffix: str | None = None
    ) -> list[str] | None:
        bucket = self.data.get("text_units", {})
        wanted = suffix or Constants.DEFAULT_SUFFIX.value
        return [
            i
            for i in ids
            if i in bucket and BaseIndexer.get_suffix(bucket[i]) == wanted
        ]

    def read_claims(self, ids: list[str], suffix: str | None = None) -> list[Any]:
        # Like the OpenSearch claims index: only the stored fields come back,
        # tagged with the suffix they were read from (the port's contract).
        # Type and status lowercase, dates as claim_date_value stores them.
        bucket = self.data.get("claims", {})
        wanted = suffix or Constants.DEFAULT_SUFFIX.value

        def stored(claim: Claim) -> dict[str, Any]:
            fields = claim.model_dump(include=_STORED_CLAIM_FIELDS)
            return {
                **fields,
                "type": (claim.type or "").lower(),
                "status": claim.status.lower() if claim.status else None,
                "start_date": claim_date_value(claim.start_date),
                "end_date": claim_date_value(claim.end_date, end=True),
            }

        return [
            Claim.model_validate(
                {
                    **stored(bucket[i]),
                    "attributes": ({Constants.INDEX.value: suffix} if suffix else {}),
                }
            )
            for i in ids
            if i in bucket and BaseIndexer.get_suffix(bucket[i]) == wanted
        ]

    def read_entity_descriptions(
        self, ids: list[str], suffix: str | None = None
    ) -> dict[str, str]:
        return self._descriptions("entities", ids, suffix)

    def read_relationship_descriptions(
        self, ids: list[str], suffix: str | None = None
    ) -> dict[str, str]:
        return self._descriptions("relationships", ids, suffix)

    def read_vector_copies(
        self,
        kind: Literal["entities", "relationships"],
        ids: list[str],
        suffix: str | None = None,
    ) -> dict[str, dict[str, Any]]:
        # The fields an OpenSearch document of the item holds (defaults as
        # the adapter writes them).
        wanted = suffix or Constants.DEFAULT_SUFFIX.value
        bucket = self.data.get(kind, {})
        out: dict[str, dict[str, Any]] = {}
        for i in ids:
            item = bucket.get(i)
            if item is None or BaseIndexer.get_suffix(item) != wanted:
                continue
            if kind == "entities":
                confidence = item.confidence
                fields = {
                    "name": item.name or "",
                    "type": item.type or "",
                    "confidence": confidence if confidence is not None else 1.0,
                }
                annotations = {
                    "in_schema": item.in_schema,
                    "type_iri": item.type_iri,
                    "iri": item.iri,
                    "source_kinds": item.source_kinds,
                    SEED_PROPERTIES_ATTRIBUTE: (item.attributes or {}).get(
                        SEED_PROPERTIES_ATTRIBUTE
                    )
                    or None,
                }
            else:
                fields = {
                    "source_id": item.source_id,
                    "target_id": item.target_id,
                    "source_name": item.source_name or "",
                    "target_name": item.target_name or "",
                    "rank": item.rank if item.rank is not None else 1.0,
                    "text_unit_ids": list(item.text_unit_ids or []),
                }
                annotations = {
                    "in_schema": item.in_schema,
                    "predicate_iri": item.predicate_iri,
                    "source_kinds": item.source_kinds,
                }
            # A schema annotation (or seed-graph field) is written only when
            # set.
            fields |= {k: v for k, v in annotations.items() if v is not None}
            out[i] = {"id": i, **fields, "description": item.description or ""}
        return out

    def read_extraction_records(
        self, keys: list[str], suffix: str | None = None
    ) -> dict[str, dict[str, Any]]:
        wanted = suffix or Constants.DEFAULT_SUFFIX.value
        return {
            key: copy.deepcopy(self.extraction_records[(wanted, key)])
            for key in keys
            if (wanted, key) in self.extraction_records
        }

    def stored_extraction_record_keys(
        self, keys: list[str], suffix: str | None = None
    ) -> set[str]:
        return set(self.read_extraction_records(keys, suffix=suffix))

    def find_documents(
        self,
        alias_prefix: str,
        field: str,
        values: list[str],
        suffix: str | None = None,
    ) -> dict[str, list[str]] | None:
        # Without a config, the default prefixes (what an IndexingManager on
        # a default Config passes).
        oc = self.opensearch_config or Config().indexing.opensearch
        collection = {
            getattr(oc, f"{name}_index_prefix", name.replace("_", "-")): name
            for name in (
                "text_units",
                "entities",
                "relationships",
                "claims",
                "community_reports",
            )
        }[alias_prefix]
        wanted = suffix or Constants.DEFAULT_SUFFIX.value
        found: dict[str, list[str]] = {}
        for item_id, item in self.data.get(collection, {}).items():
            value: Any = item.model_dump()
            if collection == "text_units" and is_seed_unit(item_id):
                # The stores' top-level keyword on a seed graph's unit.
                value["source_kind"] = SEED_SOURCE_KIND
            for part in field.split("."):
                value = value.get(part) if isinstance(value, dict) else None
            held = value if isinstance(value, list) else [value]
            if BaseIndexer.get_suffix(item) == wanted and set(values) & set(held):
                found[item_id] = list(getattr(item, "text_unit_ids", None) or [])
        return found

    def delete_extraction_records(
        self, keys: list[str], suffix: str | None = None
    ) -> IndexingStats:
        wanted = suffix or Constants.DEFAULT_SUFFIX.value
        for key in keys:
            self.extraction_records.pop((wanted, key), None)
        return IndexingStats(total_items=len(keys), successful_items=len(keys))

    def retain_extraction_records(
        self, keys: list[str], suffix: str | None = None
    ) -> IndexingStats:
        wanted = suffix or Constants.DEFAULT_SUFFIX.value
        kept = set(keys)
        for stored, key in list(self.extraction_records):
            if stored == wanted and key not in kept:
                del self.extraction_records[(stored, key)]
        retained = sum(1 for stored, _ in self.extraction_records if stored == wanted)
        return IndexingStats(total_items=retained, successful_items=retained)

    def extraction_record_keys(
        self, prefixes: list[str], suffix: str | None = None
    ) -> set[str] | None:
        wanted = suffix or Constants.DEFAULT_SUFFIX.value
        return {
            key
            for stored, key in self.extraction_records
            if stored == wanted and key.startswith(tuple(prefixes))
        }

    def prepare_extraction_records(self, suffix: str | None = None) -> None:
        # The records live in a dict: nothing to create or refuse.
        return None

    def check_index_creation(
        self, suffix: str | None = None, *, rebuild: bool = True
    ) -> None:
        # No index settings: nothing to refuse.
        return None

    def write_extraction_records(
        self, records: dict[str, dict[str, Any]], suffix: str | None = None
    ) -> IndexingStats:
        wanted = suffix or Constants.DEFAULT_SUFFIX.value
        for key, record in records.items():
            self.extraction_records[(wanted, key)] = copy.deepcopy(record)
        return IndexingStats(total_items=len(records), successful_items=len(records))

    def _descriptions(
        self, collection: str, ids: list[str], suffix: str | None
    ) -> dict[str, str]:
        bucket = self.data.get(collection, {})
        wanted = suffix or Constants.DEFAULT_SUFFIX.value
        return {
            i: bucket[i].description
            for i in ids
            if i in bucket
            and bucket[i].description
            and BaseIndexer.get_suffix(bucket[i]) == wanted
        }

    def repoint_report_findings(
        self, id_remap: Mapping[str, str], suffix: str | None = None
    ) -> IndexingStats:
        """Point the stored reports' cited ids at their new ids in place."""
        stats = IndexingStats()
        wanted = suffix or Constants.DEFAULT_SUFFIX.value
        bucket = self.data.get("community_reports", {})
        for report_id, report in list(bucket.items()):
            if BaseIndexer.get_suffix(report) != wanted:
                continue
            findings = repointed_findings(
                [f.model_dump(mode="json") for f in report.findings], id_remap
            )
            if findings is None:
                continue
            bucket[report_id] = report.model_copy(
                update={
                    "findings": [CommunityFinding.model_validate(f) for f in findings]
                }
            )
            stats.total_items += 1
            stats.add_success()
        return stats

    def update_claim_lineage(self, claims: list[Any]) -> IndexingStats:
        return self._update("claims", claims, ("text_unit_ids",))

    def update_relationship_lineage(self, relationships: list[Any]) -> IndexingStats:
        return self._update(
            "relationships", relationships, ("text_unit_ids", "weight", "rank")
        )

    def delete_by_id(
        self, ids: list[str], alias_prefix: str, suffix: str
    ) -> IndexingStats:
        self.delete_calls.append((alias_prefix, suffix))
        return self.delete(ids)

    def delete_document_artifacts(
        self,
        ids: list[str],
        suffix: str,
        extra_relationship_ids: list[str] | None = None,
    ) -> dict[str, IndexingStats]:
        """Mirror the real OpenSearch fan-out across artifact indices.

        Records a delete call per index prefix (so per-index routing can be
        asserted) and folds orphaned incident-edge ids into the relationship
        index only, matching OpenSearchIndexer.delete_document_artifacts.
        """
        results: dict[str, IndexingStats] = {}
        if not ids:
            return results
        oc = self.opensearch_config
        rel_prefix = getattr(oc, "relationships_index_prefix", "relationships")
        prefixes = [
            getattr(oc, "text_units_index_prefix", "text-units"),
            getattr(oc, "entities_index_prefix", "entities"),
            rel_prefix,
            getattr(oc, "claims_index_prefix", "claims"),
            getattr(oc, "community_reports_index_prefix", "community-reports"),
        ]
        orphan_ids = set(extra_relationship_ids or [])
        for prefix in prefixes:
            delete_ids = (
                sorted(set(ids) | orphan_ids)
                if prefix == rel_prefix and orphan_ids
                else ids
            )
            results[f"vector_delete_{prefix}_{suffix}"] = self.delete_by_id(
                delete_ids, prefix, suffix
            )
        return results
