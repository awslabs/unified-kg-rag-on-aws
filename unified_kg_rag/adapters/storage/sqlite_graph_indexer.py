# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""``GraphIndexer`` on the embedded SQLite graph store (``providers.graph.kind:
sqlite``).

Writes what ``NeptuneIndexer`` writes, with the same semantics, into the
tables of ``adapters.local.sqlite_graph.SQLiteGraphStore`` (``FakeGraphStore``
is the reference the tests compare against). Values are encoded and decoded
by ``neptune_codec``, so ``indexing.neptune.property_max_length`` truncates
strings as in Neptune.
"""

from __future__ import annotations

import json
import sqlite3
import uuid
from collections.abc import Collection, Iterator, Mapping
from pathlib import Path
from typing import Any, ClassVar

from unified_kg_rag.adapters.local.sqlite_graph import (
    BATCH_SIZE,
    SQLiteGraphStore,
    batches,
    placeholders,
)
from unified_kg_rag.adapters.storage.neptune_codec import (
    BUILD_TAG_PROPERTY,
    IRI_PROPERTY,
    NAME_KEY_PROPERTY,
    census_row_from_edge,
    census_row_from_vertex,
    community_from_vertex,
    community_properties,
    entity_from_vertex,
    entity_properties,
    relationship_from_edge,
    relationship_label,
    relationship_properties,
    stored_annotation,
)
from unified_kg_rag.domain.ingestion.seed_graph import (
    SEED_ONLY_SOURCE_KINDS,
    SOURCE_KINDS_FIELD,
)
from unified_kg_rag.domain.models import Community, Config, Entity, Relationship
from unified_kg_rag.ports.indexer import (
    AnnotatedKind,
    GraphCensusRow,
    GraphIndexer,
    IndexingStats,
    SchemaAnnotation,
    StoredAnnotation,
)
from unified_kg_rag.shared import get_logger

logger = get_logger(__name__)


def vertex_value_map(vertex_id: str, props: dict[str, Any]) -> dict[str, list[Any]]:
    """The valueMap of a vertex written with ``props``, as Neptune stores it.

    The write replaces every stored property but ``id``: a scalar is a
    one-value list (single cardinality), a list its distinct values (set
    cardinality), and a ``None`` or empty list leaves the property out.
    """
    value_map: dict[str, list[Any]] = {"id": [vertex_id]}
    for key, value in props.items():
        values = value if isinstance(value, list) else [value]
        values = list(dict.fromkeys(v for v in values if v is not None))
        if values:
            value_map[key] = values
    return value_map


# The stored properties a census row reads (``CENSUS_PROPERTIES`` but the
# id, a column), in the order of the ``json_extract`` paths below.
_CENSUS_KEYS = ("type", "rank", "description", "text_unit_ids", "weight")
# One keyset page of an entity label's vertices (or its edges), by id, with
# the _CENSUS_KEYS projected.
_CENSUS_QUERIES: dict[AnnotatedKind, str] = {
    "entities": "SELECT id, NULL, NULL, NULL, json_extract(props, '$.type', "
    "'$.rank', '$.description', '$.text_unit_ids', '$.weight') FROM vertices "
    "WHERE label = ? AND id > ? ORDER BY id LIMIT ?",
    "relationships": "SELECT id, type, source_id, target_id, json_extract(props, "
    "'$.type', '$.rank', '$.description', '$.text_unit_ids', '$.weight') FROM "
    "edges WHERE label = ? AND id > ? ORDER BY id LIMIT ?",
}


class SQLiteGraphIndexer(GraphIndexer):
    """``GraphIndexer`` on :class:`SQLiteGraphStore` (Neptune semantics).

    Lists are set-cardinality, a vertex write replaces the stored properties
    (one its item lacks is dropped), re-adding an edge replaces it, an edge whose endpoint the suffix
    lacks is not written (its id is in ``failed_ids``, its stored copy stays),
    and dropping a vertex drops its edges. Each write is one transaction; a write
    the database refuses raises (``SQLiteGraphStore``) rather than counting
    its items as failed.
    """

    # Written in this process (see DataIngestionPipeline._stores_in_process).
    in_process: ClassVar[bool] = True

    def __init__(
        self,
        config: Config,
        path: str | Path | None = None,
        *,
        store: SQLiteGraphStore | None = None,
    ) -> None:
        """Args:
        config: Framework config; ``providers.graph.sqlite_path`` is the
            database unless ``path`` or ``store`` is given.
        path: Database file, or ``":memory:"``.
        store: An open store to write to (shared with a retriever).
        """
        super().__init__(config)
        # Set between begin_rebuild and end_rebuild (see GraphIndexer).
        self._rebuild_tag: str | None = None
        self.neptune_config = config.indexing.neptune
        self.store = store or SQLiteGraphStore(
            path or config.providers.graph.sqlite_path,
            timeout_seconds=config.search.store_timeout_seconds,
        )
        self._max_length = self.neptune_config.property_max_length

    def close(self) -> None:
        self.store.close()

    def initialize(self) -> None:
        """Open the database (creating it and its schema)."""
        self.store.connection  # noqa: B018 - opening creates the file

    def _entity_label(self, suffix: str | None) -> str:
        return self._get_label(self.neptune_config.entity_label_prefix, suffix)

    def _community_label(self, suffix: str | None) -> str:
        return self._get_label(self.neptune_config.community_label_prefix, suffix)

    # --- writes --------------------------------------------------------------

    def clear(self, suffixes: list[str]) -> None:
        if not suffixes:
            return
        with self.store.transaction("clear the graph") as connection:
            for suffix in suffixes:
                self._drop_label(connection, self._entity_label(suffix))
                self._drop_label(connection, self._community_label(suffix))

    def index_entities(
        self, entities: list[Entity], *, suffixes: Collection[str] = ()
    ) -> IndexingStats:
        """Rebuild each suffix's entity label: clear it, then write the entities."""
        return self._write_entities(entities, clear_first=True, suffixes=suffixes)

    def upsert_entities(self, entities: list[Entity]) -> IndexingStats:
        return self._write_entities(entities, clear_first=False)

    def _write_entities(
        self,
        entities: list[Entity],
        *,
        clear_first: bool,
        suffixes: Collection[str] = (),
    ) -> IndexingStats:
        stats = IndexingStats(total_items=len(entities))
        if not entities and not suffixes:
            return stats
        grouped = self._group_items_by_suffix(entities, suffixes)
        with self.store.transaction("write entities") as connection:
            for suffix, chunk in grouped.items():
                label = self._entity_label(suffix)
                if clear_first and self._rebuild_tag is None:
                    self._drop_label(connection, label)
                self._upsert_vertices(
                    connection,
                    label,
                    [(e.id, entity_properties(e, self._max_length)) for e in chunk],
                )
                stats.add_success(len(chunk))
        return stats

    def upsert_relationships(self, relationships: list[Relationship]) -> IndexingStats:
        """Replace each edge by id; one whose endpoint is missing is not written.

        As in Neptune, such an edge fails and its stored copy stays: the
        edge an unchanged document states is not lost to a write that
        re-points it at a vertex that is not there.
        """
        stats = IndexingStats(total_items=len(relationships))
        if not relationships:
            return stats
        grouped = self._group_items_by_suffix(relationships)
        with self.store.transaction("write relationships") as connection:
            for suffix, rels in grouped.items():
                label = self._entity_label(suffix)
                stored = set(
                    self.store.vertex_maps(
                        connection,
                        label,
                        (end for rel in rels for end in (rel.source_id, rel.target_id)),
                    )
                )
                self._delete_edges(
                    connection,
                    label,
                    [
                        rel.id
                        for rel in rels
                        if rel.source_id in stored and rel.target_id in stored
                    ],
                )
                for rel in rels:
                    missing = [
                        end
                        for end in (rel.source_id, rel.target_id)
                        if end not in stored
                    ]
                    if missing:
                        stats.add_error(
                            f"endpoint entity '{missing[0]}' not found", ids=[rel.id]
                        )
                        logger.warning(
                            "Relationship '%s' not written: endpoint entity '%s' "
                            "not found",
                            rel.id,
                            missing[0],
                        )
                        continue
                    props = self._tagged(
                        {"id": rel.id, **relationship_properties(rel, self._max_length)}
                    )
                    connection.execute(
                        "INSERT OR REPLACE INTO edges "
                        "(label, id, type, source_id, target_id, props) "
                        "VALUES (?, ?, ?, ?, ?, ?)",
                        (
                            label,
                            rel.id,
                            relationship_label(rel),
                            rel.source_id,
                            rel.target_id,
                            json.dumps(props),
                        ),
                    )
                    stats.add_success()
        return stats

    def update_relationship_ranks(
        self, relationships: list[Relationship]
    ) -> IndexingStats:
        """Set the stored edges' ``rank`` by id in one transaction (see the
        port); an edge the suffix does not store fails. During a rebuild in
        place the edges are written whole, with its tag."""
        if self._rebuild_tag is not None:
            return self.upsert_relationships(relationships)
        relationships = self._last_of_each_id(relationships)
        stats = IndexingStats(total_items=len(relationships))
        if not relationships:
            return stats
        with self.store.transaction("write relationship ranks") as connection:
            for suffix, rels in self._group_items_by_suffix(relationships).items():
                label = self._entity_label(suffix)
                ranks = {rel.id: rel.rank for rel in rels}
                updates = []
                for batch in batches(sorted(ranks)):
                    rows = connection.execute(
                        "SELECT id, props FROM edges "
                        f"WHERE label = ? AND id IN ({placeholders(batch)})",  # nosec B608 - ? marks only, values bound
                        [label, *batch],
                    ).fetchall()
                    for item_id, stored in rows:
                        props = json.loads(stored)
                        props.pop("rank", None)
                        if ranks[item_id] is not None:
                            props["rank"] = ranks[item_id]
                        updates.append((json.dumps(props), label, item_id))
                connection.executemany(
                    "UPDATE edges SET props = ? WHERE label = ? AND id = ?", updates
                )
                stats.add_success(len(updates))
                missing = sorted(set(ranks) - {item_id for _, _, item_id in updates})
                if missing:
                    stats.add_error("edge not stored", len(missing), ids=missing)
        return stats

    def index_communities(
        self, communities: list[Community], *, suffixes: Collection[str] = ()
    ) -> IndexingStats:
        """Rebuild each suffix's community label."""
        return self._write_communities(communities, upsert=False, suffixes=suffixes)

    def upsert_communities(self, communities: list[Community]) -> IndexingStats:
        """Merge communities without clearing the label."""
        return self._write_communities(communities, upsert=True)

    def _write_communities(
        self,
        communities: list[Community],
        *,
        upsert: bool,
        suffixes: Collection[str] = (),
    ) -> IndexingStats:
        stats = IndexingStats(total_items=len(communities))
        if not communities and not suffixes:
            return stats
        grouped = self._group_items_by_suffix(communities, suffixes)
        with self.store.transaction("write communities") as connection:
            for suffix, comms in grouped.items():
                community_label = self._community_label(suffix)
                if not upsert and self._rebuild_tag is None:
                    self._drop_label(connection, community_label)
                self._upsert_vertices(
                    connection,
                    community_label,
                    [
                        (comm.id, community_properties(comm, self._max_length))
                        for comm in comms
                    ],
                )
                stats.add_success(len(comms))
        return stats

    def write_schema_annotations(
        self,
        kind: AnnotatedKind,
        annotations: Mapping[str, SchemaAnnotation],
        suffix: str | None = None,
    ) -> IndexingStats:
        """Set the annotations by id (see the port), in one transaction:
        each stored vertex or edge gets them in its properties, nothing else
        changes."""
        stats = IndexingStats(total_items=len(annotations))
        if not annotations:
            return stats
        label = self._entity_label(suffix)
        iri = IRI_PROPERTY[kind]
        table = "vertices" if kind == "entities" else "edges"
        with self.store.transaction("write schema annotations") as connection:
            for batch in batches(sorted(annotations)):
                rows = connection.execute(
                    f"SELECT id, props FROM {table} "  # nosec B608 - literal table, ? marks, values bound
                    f"WHERE label = ? AND id IN ({placeholders(batch)})",
                    [label, *batch],
                ).fetchall()
                updates = []
                for item_id, stored in rows:
                    props = json.loads(stored)
                    for key, value in zip(
                        ("in_schema", iri), annotations[item_id], strict=True
                    ):
                        props.pop(key, None)
                        if value is not None:
                            # A vertex's values are one-value lists (valueMap).
                            props[key] = [value] if table == "vertices" else value
                    updates.append((json.dumps(props), label, item_id))
                connection.executemany(
                    f"UPDATE {table} SET props = ? WHERE label = ? AND id = ?",  # nosec B608 - literal table, values bound
                    updates,
                )
        stats.add_success(len(annotations))
        return stats

    def delete_by_id(self, ids: list[str], suffix: str | None = None) -> IndexingStats:
        """Delete edges and vertices by id, with the vertices' edges.

        Only the suffix's entity and community labels (and the edges between
        its entities) are touched; ``None`` is the default suffix, as for
        every other method, never every label.
        """
        stats = IndexingStats(total_items=len(ids))
        if not ids:
            return stats
        with self.store.transaction("delete by id") as connection:
            labels = (self._entity_label(suffix), self._community_label(suffix))
            self._delete_edges(connection, labels[0], ids)
            self._drop_vertices(
                connection,
                [(label, vertex_id) for label in labels for vertex_id in ids],
            )
        stats.add_success(len(ids))
        return stats

    def _upsert_vertices(
        self,
        connection: sqlite3.Connection,
        label: str,
        items: list[tuple[str, dict[str, Any]]],
    ) -> None:
        """Create or replace each vertex (the last write of an id wins)."""
        written = {
            vertex_id: vertex_value_map(vertex_id, self._tagged(props))
            for vertex_id, props in items
        }
        connection.executemany(
            "INSERT OR REPLACE INTO vertices (label, id, props) VALUES (?, ?, ?)",
            [
                (label, vertex_id, json.dumps(value_map))
                for vertex_id, value_map in written.items()
            ],
        )

    @staticmethod
    def _delete_edges(
        connection: sqlite3.Connection, label: str | None, ids: list[str]
    ) -> None:
        for batch in batches(list(dict.fromkeys(ids))):
            if label is None:
                # nosemgrep: python.sqlalchemy.security.sqlalchemy-execute-raw-query.sqlalchemy-execute-raw-query - ? marks only, values bound
                connection.execute(
                    f"DELETE FROM edges WHERE id IN ({placeholders(batch)})",  # nosec B608 - ? marks only, values bound
                    batch,
                )
            else:
                # nosemgrep: python.sqlalchemy.security.sqlalchemy-execute-raw-query.sqlalchemy-execute-raw-query - ? marks only, values bound
                connection.execute(
                    f"DELETE FROM edges WHERE label = ? AND id IN ({placeholders(batch)})",  # nosec B608 - ? marks only, values bound
                    [label, *batch],
                )

    @staticmethod
    def _drop_vertices(
        connection: sqlite3.Connection, pairs: list[tuple[str, str]]
    ) -> None:
        """Drop ``(label, id)`` vertices with their edges."""
        for statement in (
            "DELETE FROM edges WHERE label = ? AND source_id = ?",
            "DELETE FROM edges WHERE label = ? AND target_id = ?",
            "DELETE FROM vertices WHERE label = ? AND id = ?",
        ):
            connection.executemany(statement, pairs)

    def _tagged(self, props: dict[str, Any]) -> dict[str, Any]:
        """``props`` with the rebuild's tag, if one is running."""
        if self._rebuild_tag is None:
            return props
        return {**props, BUILD_TAG_PROPERTY: self._rebuild_tag}

    # --- rebuilding a suffix in place ------------------------------------------

    def begin_rebuild(self, suffixes: Collection[str]) -> bool:
        """See ``GraphIndexer.begin_rebuild``: the full-build writes keep the
        labels and tag what they write."""
        self._rebuild_tag = uuid.uuid4().hex
        return True

    def end_rebuild(self, suffixes: Collection[str], sweep: bool = True) -> None:
        """Drop what the build did not write (one transaction), and end it."""
        tag, self._rebuild_tag = self._rebuild_tag, None
        if not sweep or tag is None:
            return
        with self.store.transaction("drop the stale graph") as connection:
            for suffix in sorted(suffixes):
                entity_label = self._entity_label(suffix)
                connection.execute(
                    "DELETE FROM edges WHERE label = ? AND "
                    "json_extract(props, '$.build_tag') IS NOT ?",
                    (entity_label, tag),
                )
                for label in (entity_label, self._community_label(suffix)):
                    stale = connection.execute(
                        "SELECT id FROM vertices WHERE label = ? AND NOT EXISTS "
                        "(SELECT 1 FROM json_each(vertices.props, '$.build_tag') "
                        "WHERE value = ?)",
                        (label, tag),
                    ).fetchall()
                    self._drop_vertices(connection, [(label, row[0]) for row in stale])

    @staticmethod
    def _drop_label(connection: sqlite3.Connection, label: str) -> None:
        """Drop every vertex of ``label`` with its edges."""
        for statement in (
            "DELETE FROM edges WHERE label = ?",
            "DELETE FROM vertices WHERE label = ?",
        ):
            connection.execute(statement, (label,))

    # --- reads ---------------------------------------------------------------

    def read_entities(self, ids: list[str], suffix: str | None = None) -> list[Entity]:
        """Stored entities of ``suffix`` among ``ids``, in ``ids`` order."""
        if not ids:
            return []
        with self.store.read("read entities") as connection:
            maps = self.store.vertex_maps(connection, self._entity_label(suffix), ids)
        entities = (
            entity_from_vertex(maps[i]) for i in dict.fromkeys(ids) if i in maps
        )
        return [entity for entity in entities if entity is not None]

    def read_communities(
        self, ids: list[str], suffix: str | None = None
    ) -> list[Community]:
        """``suffix``'s community vertices among ``ids`` (see the port)."""
        if not ids:
            return []
        with self.store.read("read communities") as connection:
            maps = self.store.vertex_maps(
                connection, self._community_label(suffix), ids
            )
        communities = (
            community_from_vertex(maps[i]) for i in dict.fromkeys(ids) if i in maps
        )
        return [community for community in communities if community is not None]

    def read_relationships(
        self, ids: list[str], suffix: str | None = None
    ) -> list[Relationship]:
        """Stored relationships of ``suffix`` among ``ids``, in ``ids`` order."""
        if not ids:
            return []
        label = self._entity_label(suffix)
        found: dict[str, Relationship] = {}
        with self.store.read("read relationships") as connection:
            for batch in batches(list(dict.fromkeys(ids))):
                rows = connection.execute(
                    "SELECT id, type, source_id, target_id, props FROM edges "  # nosec B608 - ? marks only, values bound
                    f"WHERE label = ? AND id IN ({placeholders(batch)})",
                    [label, *batch],
                ).fetchall()
                for rel_id, rel_type, source_id, target_id, props in rows:
                    rel = relationship_from_edge(
                        json.loads(props), rel_type, source_id, target_id
                    )
                    if rel is not None:
                        found[rel_id] = rel
        return [found[i] for i in dict.fromkeys(ids) if i in found]

    def read_entity_names(self, suffix: str | None = None) -> list[tuple[str, str]]:
        """``(id, name)`` of every entity of ``suffix``, by id.

        A failed read raises like the other reads (see Neptune's): an empty
        projection would silently skip the fuzzy cross-run merge.
        """
        with self.store.read("read entity names") as connection:
            rows = connection.execute(
                "SELECT id, props FROM vertices WHERE label = ? ORDER BY id",
                (self._entity_label(suffix),),
            ).fetchall()
        pairs = []
        for entity_id, props in rows:
            names = json.loads(props).get("name")
            if names:
                pairs.append((entity_id, str(names[0])))
        return pairs

    def read_schema_annotations(
        self, kind: AnnotatedKind, suffix: str | None = None
    ) -> dict[str, StoredAnnotation]:
        """Every stored entity's (or edge's) annotations by id, with its type
        (see the port)."""
        label = self._entity_label(suffix)
        with self.store.read("read schema annotations") as connection:
            rows = connection.execute(
                (
                    "SELECT id, NULL, props FROM vertices WHERE label = ?"
                    if kind == "entities"
                    else "SELECT id, type, props FROM edges WHERE label = ?"
                ),
                (label,),
            ).fetchall()
        annotations: dict[str, StoredAnnotation] = {}
        for item_id, edge_type, stored in rows:
            props = json.loads(stored)
            item_type = (
                edge_type
                if kind == "relationships"
                else (props.get("type") or [None])[0]
            )
            annotations[item_id] = stored_annotation(props, kind, item_type)
        return annotations

    def scan_census_rows(
        self,
        kind: AnnotatedKind,
        suffix: str | None = None,
        *,
        page_size: int | None = None,
    ) -> Iterator[list[GraphCensusRow]]:
        """The census fields of every entity (or edge) of ``suffix``, a page
        of ``page_size`` ids at a time, each page its own read: the stored
        JSON is projected (``json_extract``), not decoded whole."""
        return self._census_pages(
            kind, self._entity_label(suffix), max(page_size or BATCH_SIZE, 1)
        )

    def _census_pages(
        self, kind: AnnotatedKind, label: str, size: int
    ) -> Iterator[list[GraphCensusRow]]:
        query = _CENSUS_QUERIES[kind]
        after = ""
        while True:
            with self.store.read("scan census rows") as connection:
                rows = connection.execute(query, (label, after, size)).fetchall()
            if not rows:
                return
            page = []
            for item_id, edge_type, source_id, target_id, values in rows:
                value_map = {
                    "id": item_id,
                    **dict(zip(_CENSUS_KEYS, json.loads(values), strict=True)),
                }
                row = (
                    census_row_from_vertex(value_map)
                    if kind == "entities"
                    else census_row_from_edge(
                        value_map, edge_type, source_id, target_id
                    )
                )
                if row is not None:
                    page.append(row)
            yield page
            if len(rows) < size:
                return
            after = rows[-1][0]

    def holds_any_item(self, suffix: str | None = None) -> bool:
        """Whether the label holds a vertex (an edge joins two of them)."""
        with self.store.read("holds any item") as connection:
            row = connection.execute(
                "SELECT 1 FROM vertices WHERE label = ? LIMIT 1",
                (self._entity_label(suffix),),
            ).fetchone()
        return row is not None

    def count_communities(self, suffix: str | None = None) -> int:
        """The community vertices of the suffix's label (see the port)."""
        with self.store.read("count communities") as connection:
            (count,) = connection.execute(
                "SELECT COUNT(*) FROM vertices WHERE label = ?",
                (self._community_label(suffix),),
            ).fetchone()
        return int(count)

    def holds_any_relationship(self, suffix: str | None = None) -> bool:
        """Whether the label holds an edge (see the port)."""
        with self.store.read("holds any relationship") as connection:
            row = connection.execute(
                "SELECT 1 FROM edges WHERE label = ? LIMIT 1",
                (self._entity_label(suffix),),
            ).fetchone()
        return row is not None

    def read_neighbor_ids(
        self,
        entity_ids: list[str],
        suffix: str | None = None,
        *,
        document_backed: bool = False,
    ) -> dict[str, list[str]]:
        """``{id: sorted ids of its neighbours}`` for the stored entities;
        with ``document_backed``, over the edges whose ``source_kinds`` is
        not the seed-only value (as Neptune reads them)."""
        if not entity_ids:
            return {}
        label = self._entity_label(suffix)
        # IS NOT: an edge without the property (NULL) is document-backed.
        backed = (
            f"AND json_extract(props, '$.{SOURCE_KINDS_FIELD}') IS NOT ? "
            if document_backed
            else ""
        )
        kinds = [SEED_ONLY_SOURCE_KINDS] if document_backed else []
        with self.store.read("read neighbour ids") as connection:
            stored = self.store.vertex_maps(connection, label, entity_ids)
            neighbors: dict[str, set[str]] = {i: set() for i in stored}
            for batch in batches(list(stored)):
                marks = placeholders(batch)
                # One indexed lookup per endpoint (an OR reads every edge of
                # the label).
                rows = connection.execute(
                    "SELECT source_id, target_id FROM edges WHERE label = ? "  # nosec B608 - literal clause, ? marks, values bound
                    f"AND source_id IN ({marks}) {backed}"
                    "UNION ALL "
                    "SELECT source_id, target_id FROM edges WHERE label = ? "
                    f"AND target_id IN ({marks}) {backed}",
                    [label, *batch, *kinds, label, *batch, *kinds],
                ).fetchall()
                for source_id, target_id in rows:
                    if source_id in neighbors:
                        neighbors[source_id].add(target_id)
                    if target_id in neighbors:
                        neighbors[target_id].add(source_id)
        return {
            i: sorted(neighbors[i]) for i in dict.fromkeys(entity_ids) if i in neighbors
        }

    def count_neighbors(
        self,
        entity_ids: list[str],
        suffix: str | None = None,
        at_most: int | None = None,
    ) -> dict[str, int]:
        """``{id: how many entities it is related to}`` for the stored
        entities, counted by SQLite (see :meth:`read_neighbor_ids`) and
        capped at ``at_most``."""
        if not entity_ids:
            return {}
        label = self._entity_label(suffix)
        with self.store.read("count neighbours") as connection:
            stored = self.store.vertex_maps(connection, label, entity_ids)
            counts: dict[str, int] = dict.fromkeys(stored, 0)
            for batch in batches(list(stored)):
                marks = placeholders(batch)
                rows = connection.execute(
                    "SELECT node, COUNT(DISTINCT other) FROM ("  # nosec B608 - ? marks only, values bound
                    "SELECT source_id AS node, target_id AS other FROM edges "
                    f"WHERE label = ? AND source_id IN ({marks}) "
                    "UNION ALL "
                    "SELECT target_id, source_id FROM edges "
                    f"WHERE label = ? AND target_id IN ({marks})"
                    ") GROUP BY node",
                    [label, *batch, label, *batch],
                ).fetchall()
                for node, count in rows:
                    counts[node] = (
                        int(count) if at_most is None else min(int(count), at_most)
                    )
        return {i: counts[i] for i in dict.fromkeys(entity_ids) if i in counts}

    def find_ids_citing(
        self,
        text_unit_ids: list[str],
        suffix: str | None = None,
        *,
        communities: bool = False,
    ) -> dict[str, list[str]] | None:
        """Entity (or community) vertices of ``suffix`` citing any of
        ``text_unit_ids``, with their text units (see the port). One pass over
        the label's vertices per batch (the embedded store's scale)."""
        if not text_unit_ids:
            return {}
        label = (
            self._community_label(suffix) if communities else self._entity_label(suffix)
        )
        found: dict[str, list[str]] = {}
        with self.store.read("find vertices citing text units") as connection:
            for batch in batches(list(dict.fromkeys(text_unit_ids))):
                rows = connection.execute(
                    "SELECT id, props FROM vertices WHERE label = ? AND EXISTS "  # nosec B608 - ? marks only, values bound
                    "(SELECT 1 FROM json_each(vertices.props, '$.text_unit_ids') "
                    f"WHERE value IN ({placeholders(batch)}))",
                    [label, *batch],
                ).fetchall()
                for vertex_id, props in rows:
                    found[vertex_id] = list(
                        json.loads(props).get("text_unit_ids") or []
                    )
        return found

    def find_relationship_ids_citing(
        self, text_unit_ids: list[str], suffix: str | None = None
    ) -> dict[str, list[str]] | None:
        """Edges of ``suffix`` citing any of ``text_unit_ids``, with their text
        units (see the port). One pass over the suffix's edges per batch."""
        if not text_unit_ids:
            return {}
        label = self._entity_label(suffix)
        found: dict[str, list[str]] = {}
        with self.store.read("find edges citing text units") as connection:
            for batch in batches(list(dict.fromkeys(text_unit_ids))):
                rows = connection.execute(
                    "SELECT id, json_extract(props, '$.text_unit_ids') FROM edges "  # nosec B608 - ? marks only, values bound
                    "WHERE label = ? AND EXISTS (SELECT 1 FROM json_each("
                    "json_extract(edges.props, '$.text_unit_ids')) "
                    f"WHERE value IN ({placeholders(batch)}))",
                    [label, *batch],
                ).fetchall()
                for edge_id, units in rows:
                    found[edge_id] = list(json.loads(units) or [])
        return found

    def find_entity_ids_by_name_key(
        self, name_keys: list[str], suffix: str | None = None
    ) -> list[str] | None:
        """Entities of ``suffix`` whose stored ``name_key`` is one of
        ``name_keys`` (see the port)."""
        if not name_keys:
            return []
        label = self._entity_label(suffix)
        found: set[str] = set()
        with self.store.read("find entities by name key") as connection:
            for batch in batches(list(dict.fromkeys(name_keys))):
                rows = connection.execute(
                    "SELECT id FROM vertices WHERE label = ? AND EXISTS "  # nosec B608 - constant key, ? marks, values bound
                    f"(SELECT 1 FROM json_each(vertices.props, '$.{NAME_KEY_PROPERTY}') "
                    f"WHERE value IN ({placeholders(batch)}))",
                    [label, *batch],
                ).fetchall()
                found.update(row[0] for row in rows)
        return sorted(found)

    def find_incident_relationship_ids(
        self, entity_ids: list[str], suffix: str | None = None
    ) -> list[str]:
        """Sorted ids of the suffix's edges incident to ``entity_ids``
        (``None``: the default suffix)."""
        if not entity_ids:
            return []
        label = self._entity_label(suffix)
        found: set[str] = set()
        with self.store.read("find incident relationships") as connection:
            for batch in batches(list(dict.fromkeys(entity_ids))):
                marks = placeholders(batch)
                rows = connection.execute(
                    "SELECT id FROM edges WHERE label = ? "  # nosec B608 - ? marks only, values bound
                    f"AND source_id IN ({marks}) "
                    "UNION ALL "
                    "SELECT id FROM edges WHERE label = ? "
                    f"AND target_id IN ({marks})",
                    [label, *batch, label, *batch],
                ).fetchall()
                found.update(row[0] for row in rows)
        return sorted(found)
