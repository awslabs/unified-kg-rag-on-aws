# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
import logging
import math
import threading
import time
import uuid
from collections import defaultdict
from collections.abc import Callable, Collection, Iterator, Mapping
from concurrent.futures import as_completed
from typing import TYPE_CHECKING, Any, cast

from gremlin_python.process.graph_traversal import (
    GraphTraversal,
    GraphTraversalSource,
    __,
)
from gremlin_python.process.traversal import (
    Bytecode,
    Cardinality,
    P,
    T,
    TextP,
    Traversal,
)
from gremlin_python.statics import long
from gremlin_python.structure.graph import Graph

from unified_kg_rag.adapters.aws.neptune import (
    CUSTOM_VERTEX_IDS,
    VERTEX_ID_MODE_PROPERTY,
    VERTEX_ID_SWITCH_LABEL,
    NeptuneClient,
    is_permanent_neptune_error,
    is_request_too_large,
    run_traversal,
    sample_vertex_query,
    stored_vertex_id_mode,
    vertex_id,
    vertex_id_mode_error,
    vertex_id_switch_error,
    vertex_id_switch_query,
    vertex_ids,
)
from unified_kg_rag.adapters.llm.retry import retry_wait
from unified_kg_rag.adapters.storage.neptune_codec import (
    BUILD_TAG_PROPERTY,
    CENSUS_PROPERTIES,
    IRI_PROPERTY,
    NAME_KEY_PROPERTY,
    census_row_from_edge,
    census_row_from_vertex,
    community_from_vertex,
    community_properties,
    edge_text_unit_ids,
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
from unified_kg_rag.domain.models import (
    Community,
    Config,
    Entity,
    Relationship,
)
from unified_kg_rag.ports.indexer import (
    AnnotatedKind,
    GraphCensusRow,
    GraphIndexer,
    IndexingStats,
    SchemaAnnotation,
    StoredAnnotation,
)
from unified_kg_rag.shared import (
    AWSServiceError,
    GraphRAGException,
    NamespaceLeaseError,
    get_logger,
)
from unified_kg_rag.shared.exceptions import (
    StoreConfigurationError,
    StoreConnectionError,
)
from unified_kg_rag.shared.logging import log_error
from unified_kg_rag.shared.utils.concurrency import ContextThreadPoolExecutor
from unified_kg_rag.shared.write_fence import (
    INGESTION_REQUEST_TIMEOUT_SECONDS,
    check_write_fence,
)

if TYPE_CHECKING:
    import boto3

logger = get_logger(__name__)

# Retry-backoff seam: tests patch this module attribute rather than the
# process-global ``time.sleep``, which other threads share.
_sleep = time.sleep

# Vertices one clear request drops, and the passes a clear allows beyond what
# the label's count needs.
_DELETE_BATCH_SIZE = 500
_EXTRA_DELETE_PASSES = 3
# The values of one multi-valued vertex property a request writes; the rest
# are added by requests of their own (set cardinality: adding a value again
# changes nothing). A hub entity's text_unit_ids grow with the corpus: 5,000
# in one request failed with Neptune's QueryTooLargeException under load on
# a db.t4g.medium, while 2,500 passed alone (v23); no smaller bound was
# measured.
_SET_VALUES_PER_REQUEST = 1000


# A traversal source bound to no server: a write's steps are counted on the
# traversal its builder makes on it (``_request_steps``).
_DETACHED_SOURCE = Graph().traversal()


def _item_ids(items: list[Any]) -> list[str] | None:
    """The ids of ``items`` for ``IndexingStats.add_error``; ``None`` when
    one has none (the failure then names no item)."""
    ids = [getattr(item, "id", None) for item in items]
    return None if None in ids else [str(i) for i in ids]


def _request_steps(traversal: Traversal) -> int:
    """The Gremlin steps of ``traversal``'s request: its step instructions
    and those of the anonymous traversals they take (``coalesce``'s,
    ``sideEffect``'s), each counted once."""
    return _bytecode_steps(traversal.bytecode)


def _bytecode_steps(bytecode: Bytecode) -> int:
    return sum(
        1 + sum(_bytecode_steps(arg) for arg in args if isinstance(arg, Bytecode))
        for _, *args in bytecode.step_instructions
    )


def _set_values(value: list[Any]) -> list[Any]:
    """The values a multi-valued property stores of ``value``: once each, in
    order, without ``None``."""
    return list(dict.fromkeys(item for item in value if item is not None))


def _chunked_keys(props: dict[str, Any]) -> list[str]:
    """The keys of ``props`` whose set has more values than one request
    writes (``_SET_VALUES_PER_REQUEST``)."""
    return [
        key
        for key, value in props.items()
        if isinstance(value, list) and len(_set_values(value)) > _SET_VALUES_PER_REQUEST
    ]


def _stale_edges(
    entity_label: str, tag: str
) -> Callable[[GraphTraversalSource], GraphTraversal]:
    """The edges leaving ``entity_label`` vertices a build tagged ``tag`` did
    not write."""

    def select(g: GraphTraversalSource) -> GraphTraversal:
        # From the label's vertices (label-indexed) rather than a scan of
        # every edge: relationships (and an older build's MemberOf edges)
        # leave an entity.
        return g.V().hasLabel(entity_label).outE().not_(__.has(BUILD_TAG_PROPERTY, tag))

    return select


def _stale_vertices(
    label: str, tag: str
) -> Callable[[GraphTraversalSource], GraphTraversal]:
    """The ``label`` vertices a build tagged ``tag`` did not write."""

    def select(g: GraphTraversalSource) -> GraphTraversal:
        return g.V().hasLabel(label).not_(__.has(BUILD_TAG_PROPERTY, tag))

    return select


class NeptuneIndexer(GraphIndexer):
    # Emit a progress line every N edges during the per-edge relationship write
    # so a large run (tens of thousands of edges) is distinguishable from a hang.
    _PROGRESS_LOG_EVERY: int = 2000

    def __init__(
        self, config: Config, boto_session: "boto3.Session | None" = None
    ) -> None:
        super().__init__(config)
        self.neptune_config = self.config.indexing.neptune
        self.neptune_client = NeptuneClient(
            config=self.config,
            boto_session=boto_session,
            timeout_seconds=INGESTION_REQUEST_TIMEOUT_SECONDS,
            timeout_setting=None,
        )
        # Set between begin_rebuild and end_rebuild (see there).
        self._rebuild_tag: str | None = None
        # indexing.neptune.vertex_ids: the labels found in this mode (or
        # empty) and those a full build is switching to it
        # (_check_vertex_ids).
        self._custom_ids = self.neptune_config.vertex_ids == CUSTOM_VERTEX_IDS
        self._checked_labels: set[str] = set()
        self._switching_labels: set[str] = set()
        self._labels_lock = threading.Lock()

    def close(self) -> None:
        """Close the underlying Neptune websocket + thread pool (best-effort)."""
        self.neptune_client.close()

    # --- vertex ids (indexing.neptune.vertex_ids) ------------------------------

    def _label(self, prefix: str, suffix: str | None) -> str:
        """The label of ``prefix`` under ``suffix``, checked for this run's
        vertex ids (:meth:`_check_vertex_ids`)."""
        label = self._get_label(prefix, suffix)
        self._check_vertex_ids(label)
        return label

    def _check_vertex_ids(self, label: str) -> None:
        """Refuse ``label`` if its vertices are of the other vertex-id mode.

        Checked once per label, before its first read or write. One stored
        vertex shows the mode (its vertex id is ``<label>:<id>`` or not):
        every write is checked first, so a label holds one mode, except
        while a full build switches it. That build writes a switch vertex
        first (``VERTEX_ID_SWITCH_LABEL``) and drops it after its sweep,
        which drops every vertex the build did not write. A switch left
        unfinished (a failed write, a kill) is therefore refused too, until
        a full build finishes it. Unchecked, custom-mode lookups would find
        no property-mode vertex (reads see nothing stored, writes add a
        second copy), and property-mode writes would add vertices that
        custom-mode lookups never find.

        Raises:
            StoreConfigurationError: ``label`` holds the other mode's
                vertices, or a switch left unfinished, outside a full build.
            AWSServiceError: The check's read failed.
        """
        if label in self._checked_labels:
            return
        with self._labels_lock:
            if label in self._checked_labels:
                return
            mode = self.neptune_config.vertex_ids
            try:
                switching = self._execute_with_retries(
                    vertex_id_switch_query(label),
                    f"Reading the vertex-id switch of '{label}'",
                    results=True,
                    fenced=False,
                )
                stored = stored_vertex_id_mode(
                    label,
                    self._execute_with_retries(
                        sample_vertex_query(label),
                        f"Reading the vertex ids of '{label}'",
                        results=True,
                        fenced=False,
                    ),
                )
            except NamespaceLeaseError:
                raise
            except Exception as e:
                if isinstance(e, GraphRAGException):
                    raise
                raise AWSServiceError.caused_by(
                    f"Neptune vertex-id check of '{label}' failed", e
                ) from e
            if self._rebuild_tag is not None:
                if switching or stored not in (None, mode):
                    self._write_vertex_id_switch(label, mode)
                    self._switching_labels.add(label)
            elif switching:
                raise StoreConfigurationError(
                    vertex_id_switch_error(label, str(switching[0]))
                )
            elif stored is not None and stored != mode:
                raise StoreConfigurationError(vertex_id_mode_error(label, stored, mode))
            self._checked_labels.add(label)

    def _write_vertex_id_switch(self, label: str, mode: str) -> None:
        """Record that a full build is switching ``label`` to ``mode``."""
        logger.warning(
            "Neptune label '%s' holds vertices of the other vertex-id mode: "
            "the full build rewrites it with vertex_ids '%s' (queries read "
            "old and rewritten vertices until it ends)",
            label,
            mode,
        )
        self._execute_with_retries(
            lambda g: g.V()
            .hasLabel(VERTEX_ID_SWITCH_LABEL)
            .has("id", label)
            .fold()
            .coalesce(
                __.unfold(),
                __.add_v(VERTEX_ID_SWITCH_LABEL).property("id", label),
            )
            .property(Cardinality.single, VERTEX_ID_MODE_PROPERTY, mode)
            .id_(),
            f"Recording the vertex-id switch of '{label}'",
        )

    def _drop_vertex_id_switch(self, *labels: str) -> None:
        """Drop the switch vertices of ``labels`` (those stored), in one
        request."""
        self._execute_with_retries(
            lambda g: g.V()
            .hasLabel(VERTEX_ID_SWITCH_LABEL)
            .has("id", P.within(list(labels)))
            .drop(),
            "Dropping the vertex-id switch of "
            + ", ".join(f"'{label}'" for label in labels),
        )

    def _vertices(
        self, t: Any, labels: tuple[str, ...], ids: list[str]
    ) -> GraphTraversal:
        """Continue ``t`` with the vertices of ``labels`` whose id is one of
        ``ids`` (non-empty): looked up by vertex id in custom mode, else by
        the ``id`` property."""
        if self._custom_ids:
            # Each id once: V(a, a) yields the vertex twice (the property
            # lookup's within() once).
            unique = list(dict.fromkeys(ids))
            return cast(
                GraphTraversal,
                t.V(*(vid for label in labels for vid in vertex_ids(label, unique))),
            )
        return cast(GraphTraversal, t.V().hasLabel(*labels).has("id", P.within(ids)))

    def clear(self, suffixes: list[str]) -> None:
        labels_to_delete = {
            self._get_label(prefix, s)
            for prefix in (
                self.neptune_config.entity_label_prefix,
                self.neptune_config.community_label_prefix,
            )
            for s in suffixes
        }
        if labels_to_delete:
            logger.info("Clearing Neptune data for labels: %s", labels_to_delete)
        for label in labels_to_delete:
            self._clear_existing_data_by_label(label)

    def read_entities(self, ids: list[str], suffix: str | None = None) -> list[Entity]:
        """Read existing entities by id (cross-run merge, text-unit removal).

        Scoped to this suffix's entity label: entity ids are suffix-independent,
        so an unscoped read could return another tenant's vertex. Inverts the
        vertex encoding (``neptune_codec``), attributes included, so a merged
        entity is written back under its own suffix.

        Raises:
            AWSServiceError: The read failed. An empty result would read as "not
                stored", so the caller would overwrite stored lineage or report
                a text-unit removal that never happened.
        """
        if not ids:
            return []
        entity_label = self._label(self.neptune_config.entity_label_prefix, suffix)
        try:
            rows = self._read_batches(
                ids,
                lambda g, batch: self._vertices(g, (entity_label,), batch).valueMap(),
                "read_entities",
            )
            entities = [entity_from_vertex(row) for row in rows]
            return [entity for entity in entities if entity is not None]
        except Exception as e:
            raise AWSServiceError.caused_by("Neptune read_entities failed", e) from e

    def read_communities(
        self, ids: list[str], suffix: str | None = None
    ) -> list[Community]:
        """``suffix``'s community vertices among ``ids`` (see the port).

        Raises:
            AWSServiceError: The read failed (see :meth:`read_entities`).
        """
        if not ids:
            return []
        label = self._label(self.neptune_config.community_label_prefix, suffix)
        try:
            rows = self._read_batches(
                ids,
                lambda g, batch: self._vertices(g, (label,), batch).valueMap(),
                "read_communities",
            )
        except Exception as e:
            raise AWSServiceError.caused_by("Neptune read_communities failed", e) from e
        found = {
            community.id: community
            for community in (community_from_vertex(row) for row in rows)
            if community is not None
        }
        return [found[i] for i in dict.fromkeys(ids) if i in found]

    def read_relationships(
        self, ids: list[str], suffix: str | None = None
    ) -> list[Relationship]:
        """Read existing relationships by id (see :meth:`read_entities`).

        Scoped to edges leaving this suffix's entity label (relationship ids are
        suffix-independent). Inverts the edge encoding (``neptune_codec``): the
        type is the edge label and list properties are JSON strings.

        Raises:
            AWSServiceError: The read failed (see :meth:`read_entities`).
        """
        if not ids:
            return []
        entity_label = self._label(self.neptune_config.entity_label_prefix, suffix)
        try:
            # source_id/target_id are edge TOPOLOGY (endpoint vertex ids) and
            # the type is the edge label, so neither is in valueMap().
            rows = self._read_batches(
                ids,
                lambda g, batch: g.E()
                .has("id", P.within(batch))
                .where(__.outV().hasLabel(entity_label))
                .project("props", "label", "source_id", "target_id")
                .by(__.valueMap())
                .by(__.label())
                .by(__.outV().values("id"))
                .by(__.inV().values("id")),
                "read_relationships",
            )
            rels = [
                relationship_from_edge(
                    row.get("props") or {},
                    str(row.get("label")),
                    row.get("source_id"),
                    row.get("target_id"),
                )
                for row in rows
            ]
            return [rel for rel in rels if rel is not None]
        except Exception as e:
            raise AWSServiceError.caused_by(
                "Neptune read_relationships failed", e
            ) from e

    def find_ids_citing(
        self,
        text_unit_ids: list[str],
        suffix: str | None = None,
        *,
        communities: bool = False,
    ) -> dict[str, list[str]] | None:
        """Entity (or community) vertices of ``suffix`` citing any of
        ``text_unit_ids``, with their text units (see the port).

        Raises:
            AWSServiceError: The read failed.
        """
        if not text_unit_ids:
            return {}
        prefix = (
            self.neptune_config.community_label_prefix
            if communities
            else self.neptune_config.entity_label_prefix
        )
        label = self._label(prefix, suffix)
        try:
            rows = self._read_batches(
                text_unit_ids,
                lambda g, batch: g.V()
                .hasLabel(label)
                .has("text_unit_ids", P.within(batch))
                .dedup()
                .project("id", "text_unit_ids")
                .by("id")
                .by(__.values("text_unit_ids").fold()),
                "find_ids_citing",
            )
        except Exception as e:
            raise AWSServiceError.caused_by("Neptune find_ids_citing failed", e) from e
        return {
            str(row["id"]): [str(u) for u in row.get("text_unit_ids") or []]
            for row in rows
            if isinstance(row, dict) and "id" in row
        }

    def find_relationship_ids_citing(
        self, text_unit_ids: list[str], suffix: str | None = None
    ) -> dict[str, list[str]] | None:
        """Edges of ``suffix`` citing any of ``text_unit_ids``, with their text
        units (see the port). An edge holds its text units as one JSON string
        (edge properties are single-valued), so this reads the suffix's
        out-edges once per batch of text units.

        Raises:
            AWSServiceError: The read failed.
        """
        if not text_unit_ids:
            return {}
        label = self._label(self.neptune_config.entity_label_prefix, suffix)
        try:
            rows = self._read_batches(
                list(dict.fromkeys(text_unit_ids)),
                lambda g, batch: g.V()
                .hasLabel(label)
                .outE()
                .or_(
                    *(
                        __.has("text_unit_ids", TextP.containing(f'"{unit}"'))
                        for unit in batch
                    )
                )
                .dedup()
                .project("id", "text_unit_ids")
                .by("id")
                .by("text_unit_ids"),
                "find_relationship_ids_citing",
            )
        except Exception as e:
            raise AWSServiceError.caused_by(
                "Neptune find_relationship_ids_citing failed", e
            ) from e
        return {
            str(row["id"]): edge_text_unit_ids(row.get("text_unit_ids"))
            for row in rows
            if isinstance(row, dict) and "id" in row
        }

    def find_entity_ids_by_name_key(
        self, name_keys: list[str], suffix: str | None = None
    ) -> list[str] | None:
        """Entities of ``suffix`` whose stored ``name_key`` is one of
        ``name_keys`` (see the port).

        Raises:
            AWSServiceError: The read failed.
        """
        if not name_keys:
            return []
        label = self._label(self.neptune_config.entity_label_prefix, suffix)
        try:
            rows = self._read_batches(
                name_keys,
                lambda g, batch: g.V()
                .hasLabel(label)
                .has(NAME_KEY_PROPERTY, P.within(batch))
                .values("id"),
                "find_entity_ids_by_name_key",
            )
        except Exception as e:
            raise AWSServiceError.caused_by(
                "Neptune find_entity_ids_by_name_key failed", e
            ) from e
        return sorted({str(row) for row in rows})

    def read_neighbor_ids(
        self,
        entity_ids: list[str],
        suffix: str | None = None,
        *,
        document_backed: bool = False,
    ) -> dict[str, list[str]]:
        """Read the ids of the entities each entity is related to.

        Scoped to this suffix's entity label (community vertices are not
        neighbours); with ``document_backed``, over the edges whose
        ``source_kinds`` is not the seed-only value (an edge written without
        the property is document-backed). Raises :class:`AWSServiceError`
        when the read fails, as :meth:`read_entities` does.
        """
        if not entity_ids:
            return {}
        entity_label = self._label(self.neptune_config.entity_label_prefix, suffix)

        def neighbors() -> GraphTraversal:
            if not document_backed:
                return __.both()
            return (
                __.bothE()
                .not_(__.has(SOURCE_KINDS_FIELD, SEED_ONLY_SOURCE_KINDS))
                .otherV()
            )

        try:
            rows = self._read_batches(
                entity_ids,
                lambda g, batch: self._vertices(g, (entity_label,), batch)
                .project("id", "neighbors")
                .by("id")
                .by(neighbors().hasLabel(entity_label).values("id").dedup().fold()),
                "read_neighbor_ids",
            )
            return {str(row["id"]): [str(n) for n in row["neighbors"]] for row in rows}
        except Exception as e:
            raise AWSServiceError.caused_by(
                "Neptune read_neighbor_ids failed", e
            ) from e

    def count_neighbors(
        self,
        entity_ids: list[str],
        suffix: str | None = None,
        at_most: int | None = None,
    ) -> dict[str, int]:
        """Count the entities each entity is related to, in the store (see
        :meth:`read_neighbor_ids`; no ids are returned), stopping at
        ``at_most`` (a hub's neighbours are not all counted). Raises
        :class:`AWSServiceError` when the read fails."""
        if not entity_ids:
            return {}
        entity_label = self._label(self.neptune_config.entity_label_prefix, suffix)

        def neighbors() -> GraphTraversal:
            distinct = __.both().hasLabel(entity_label).values("id").dedup()
            return distinct if at_most is None else distinct.limit(at_most)

        try:
            rows = self._read_batches(
                entity_ids,
                lambda g, batch: self._vertices(g, (entity_label,), batch)
                .project("id", "count")
                .by("id")
                .by(neighbors().count()),
                "count_neighbors",
            )
            return {str(row["id"]): int(row["count"]) for row in rows}
        except Exception as e:
            raise AWSServiceError.caused_by("Neptune count_neighbors failed", e) from e

    def read_entity_names(self, suffix: str | None = None) -> list[tuple[str, str]]:
        """Project ``(id, name)`` for all existing entities in the suffix's label.

        Powers cross-run *fuzzy* merge, which needs old entities whose ids
        differ from a delta entity's. A failed read raises
        :class:`AWSServiceError` like the other reads: an empty projection
        would silently skip the merge and leave the incremental graph
        different from a full build. Requires real Neptune; validated under
        the ``aws`` test marker.
        """
        entity_label = self._label(self.neptune_config.entity_label_prefix, suffix)
        try:
            rows = self._execute_with_retries(
                lambda g: g.V()
                .hasLabel(entity_label)
                .project("id", "name")
                .by("id")
                .by("name"),
                "read_entity_names",
                results=True,
                fenced=False,
            )
            pairs: list[tuple[str, str]] = []
            for row in rows:
                if isinstance(row, dict) and "id" in row and "name" in row:
                    pairs.append((str(row["id"]), str(row["name"])))
            return pairs
        except Exception as e:
            raise AWSServiceError.caused_by(
                "Neptune read_entity_names failed", e
            ) from e

    def read_schema_annotations(
        self, kind: AnnotatedKind, suffix: str | None = None
    ) -> dict[str, StoredAnnotation]:
        """Every stored entity's (or relationship edge's) annotations by id,
        with its type (see the port), in either vertex-id mode (each vertex
        and edge holds its ``id`` property).

        Read in bounded requests: one that lists the ids alone, then the
        annotations of ``indexing.neptune.batch_size`` items per request
        (:meth:`_read_batches`, each retried), so no single traversal reads
        every item's properties.

        Raises:
            AWSServiceError: A read failed.
        """
        label = self._label(self.neptune_config.entity_label_prefix, suffix)
        iri = IRI_PROPERTY[kind]
        try:
            ids = self._stored_ids(kind, label, "read_schema_annotations (ids)")
            if kind == "entities":
                rows = self._read_batches(
                    ids,
                    lambda g, batch: self._vertices(g, (label,), batch).valueMap(
                        "id", "type", "in_schema", iri
                    ),
                    "read_schema_annotations",
                )
                pairs = [(row, (row.get("type") or [None])[0]) for row in rows]
            else:
                rows = self._read_batches(
                    ids,
                    lambda g, batch: g.E()
                    .has("id", P.within(batch))
                    .where(__.outV().hasLabel(label))
                    .where(__.inV().hasLabel(label))
                    .project("props", "label")
                    .by(__.valueMap("id", "in_schema", iri))
                    .by(__.label()),
                    "read_schema_annotations",
                )
                pairs = [(row.get("props") or {}, row.get("label")) for row in rows]
        except NamespaceLeaseError:
            raise
        except Exception as e:
            raise AWSServiceError.caused_by(
                "Neptune read_schema_annotations failed", e
            ) from e
        annotations: dict[str, StoredAnnotation] = {}
        for value_map, item_type in pairs:
            item_id = value_map.get("id")
            if isinstance(item_id, list):
                item_id = item_id[0] if item_id else None
            if item_id is not None:
                annotations[str(item_id)] = stored_annotation(
                    value_map, kind, item_type
                )
        return annotations

    def _stored_ids(self, kind: AnnotatedKind, label: str, operation: str) -> list[str]:
        """The distinct ids of the label's entity vertices (or of the
        relationship edges between them), sorted: one read of the ids alone."""
        if kind == "entities":
            ids = self._execute_with_retries(
                lambda g: g.V().hasLabel(label).values("id"),
                operation,
                results=True,
                fenced=False,
            )
        else:
            # Between the label's entities only: an older build's MemberOf
            # edges lead to its communities, and another suffix's edges may
            # share an id.
            ids = self._execute_with_retries(
                lambda g: g.V()
                .hasLabel(label)
                .outE()
                .where(__.inV().hasLabel(label))
                .values("id"),
                operation,
                results=True,
                fenced=False,
            )
        return sorted({str(i) for i in ids})

    def scan_census_rows(
        self,
        kind: AnnotatedKind,
        suffix: str | None = None,
        *,
        page_size: int | None = None,
    ) -> Iterator[list[GraphCensusRow]]:
        """The census fields of every entity vertex (or relationship edge)
        of ``suffix`` (see the port), in either vertex-id mode: one read of
        the ids, then a ``valueMap`` of the census properties alone for
        ``page_size`` ids a request (default ``indexing.neptune.batch_size``,
        each retried). Every copy of an id is read, so a duplicate shows.

        Raises:
            AWSServiceError: A read failed.
        """
        label = self._label(self.neptune_config.entity_label_prefix, suffix)
        try:
            ids = self._stored_ids(kind, label, "scan_census_rows (ids)")
        except NamespaceLeaseError:
            raise
        except Exception as e:
            raise AWSServiceError.caused_by("Neptune scan_census_rows failed", e) from e
        size = max(page_size or self.neptune_config.batch_size, 1)
        return self._census_pages(kind, label, ids, size)

    def _census_pages(
        self, kind: AnnotatedKind, label: str, ids: list[str], size: int
    ) -> Iterator[list[GraphCensusRow]]:
        def query(g: GraphTraversalSource, batch: list[str]) -> Traversal:
            if kind == "entities":
                return self._vertices(g, (label,), batch).valueMap(*CENSUS_PROPERTIES)
            return (
                g.E()
                .has("id", P.within(batch))
                .where(__.outV().hasLabel(label))
                .where(__.inV().hasLabel(label))
                .project("props", "label", "source_id", "target_id")
                .by(__.valueMap(*CENSUS_PROPERTIES))
                .by(__.label())
                .by(__.outV().values("id"))
                .by(__.inV().values("id"))
            )

        for start in range(0, len(ids), size):
            batch = ids[start : start + size]

            def build(g: GraphTraversalSource, batch: list[str] = batch) -> Traversal:
                return query(g, batch)

            try:
                rows = self._execute_with_retries(
                    build,
                    "scan_census_rows",
                    results=True,
                    fenced=False,
                )
            except NamespaceLeaseError:
                raise
            except Exception as e:
                raise AWSServiceError.caused_by(
                    "Neptune scan_census_rows failed", e
                ) from e
            page = (
                (
                    census_row_from_vertex(row)
                    if kind == "entities"
                    else census_row_from_edge(
                        row.get("props") or {},
                        row.get("label"),
                        row.get("source_id"),
                        row.get("target_id"),
                    )
                )
                for row in rows
            )
            yield [row for row in page if row is not None]

    def holds_any_item(self, suffix: str | None = None) -> bool:
        """Whether the label holds a vertex (see the port): one bounded
        read. An edge of the label joins two of its vertices, so a vertex
        is there whenever an item is.

        Raises:
            AWSServiceError: The read failed.
        """
        label = self._label(self.neptune_config.entity_label_prefix, suffix)
        try:
            found = self._execute_with_retries(
                lambda g: g.V().hasLabel(label).limit(1).id_(),
                "holds_any_item",
                results=True,
                fenced=False,
            )
        except NamespaceLeaseError:
            raise
        except Exception as e:
            raise AWSServiceError.caused_by("Neptune holds_any_item failed", e) from e
        return bool(found)

    def count_communities(self, suffix: str | None = None) -> int:
        """The vertices of the suffix's community label (see the port): one
        count read.

        Raises:
            AWSServiceError: The read failed.
        """
        label = self._label(self.neptune_config.community_label_prefix, suffix)
        try:
            found = self._execute_with_retries(
                lambda g: g.V().hasLabel(label).count(),
                "count_communities",
                results=True,
                fenced=False,
            )
        except NamespaceLeaseError:
            raise
        except Exception as e:
            raise AWSServiceError.caused_by(
                "Neptune count_communities failed", e
            ) from e
        return int(found[0]) if found else 0

    def holds_any_relationship(self, suffix: str | None = None) -> bool:
        """Whether the label holds an edge between two of its vertices (see
        the port; an older build's MemberOf edges lead to communities): one
        read that stops at the first such edge. A label without one (no
        edge, or MemberOf edges only) has every vertex and its out-edges
        walked: the worst case, paid only when a build record is rewritten
        from the stores.

        Raises:
            AWSServiceError: The read failed.
        """
        label = self._label(self.neptune_config.entity_label_prefix, suffix)
        try:
            found = self._execute_with_retries(
                lambda g: g.V()
                .hasLabel(label)
                .outE()
                .where(__.inV().hasLabel(label))
                .limit(1)
                .id_(),
                "holds_any_relationship",
                results=True,
                fenced=False,
            )
        except NamespaceLeaseError:
            raise
        except Exception as e:
            raise AWSServiceError.caused_by(
                "Neptune holds_any_relationship failed", e
            ) from e
        return bool(found)

    def write_schema_annotations(
        self,
        kind: AnnotatedKind,
        annotations: Mapping[str, SchemaAnnotation],
        suffix: str | None = None,
    ) -> IndexingStats:
        """Set the annotations by id (see the port): one traversal per batch
        of the items that get the same values, which drops the stored ones
        and writes the set ones, so a retry writes the same."""
        stats = IndexingStats(total_items=len(annotations))
        if not annotations:
            return stats
        label = self._label(self.neptune_config.entity_label_prefix, suffix)
        iri = IRI_PROPERTY[kind]
        by_value: dict[SchemaAnnotation, list[str]] = defaultdict(list)
        for item_id, value in annotations.items():
            by_value[value].append(item_id)
        for (in_schema, iri_value), ids in by_value.items():
            for batch in self._batch_iterator(sorted(ids)):

                def build(
                    g: GraphTraversalSource,
                    batch: list[str] = batch,
                    in_schema: bool | None = in_schema,
                    iri_value: str | None = iri_value,
                ) -> GraphTraversal:
                    t: Any = (
                        self._vertices(g, (label,), batch)
                        if kind == "entities"
                        else g.E()
                        .has("id", P.within(batch))
                        .where(__.outV().hasLabel(label))
                    )
                    t = t.sideEffect(__.properties("in_schema", iri).drop())
                    for key, value in (("in_schema", in_schema), (iri, iri_value)):
                        if value is not None:
                            t = (
                                t.property(Cardinality.single, key, value)
                                if kind == "entities"
                                else t.property(key, value)
                            )
                    return cast(GraphTraversal, t)

                try:
                    self._execute_with_retries(build, "Writing schema annotations")
                    stats.add_success(len(batch))
                except NamespaceLeaseError:
                    raise
                except Exception as e:  # noqa: BLE001 - reported as failed items
                    stats.add_error(e, len(batch), ids=list(batch))
                    log_error(
                        logger,
                        logging.WARNING,
                        "Failed to write schema annotations: %s",
                        error=e,
                    )
        return stats

    def index_entities(
        self, entities: list[Entity], *, suffixes: Collection[str] = ()
    ) -> IndexingStats:
        """Rebuild each suffix's entity label: clear it, then write the entities.

        Written with the upsert builder (:meth:`_entity_vertex_builder`): a
        retry after a batch whose response was lost finds the vertices it
        wrote instead of adding them a second time.
        """
        return self._index_generic(
            entities,
            "Entity",
            self.neptune_config.entity_label_prefix,
            self._entity_vertex_builder,
            clear_first=True,
            suffixes=suffixes,
            properties=self._entity_properties,
        )

    def index_communities(
        self, communities: list[Community], *, suffixes: Collection[str] = ()
    ) -> IndexingStats:
        return self._index_communities(communities, upsert=False, suffixes=suffixes)

    def upsert_communities(self, communities: list[Community]) -> IndexingStats:
        """Idempotently merge communities into the live graph (delta semantics).

        Unlike :meth:`index_communities`, this does NOT clear the community label
        first — a label-wide clear on an incremental run would wipe communities
        belonging to documents outside the delta. Community vertices are upserted
        by id (fold/coalesce). Membership is not written as edges: no query
        reads it (an entity names its communities, ``community_ids``).
        """
        return self._index_communities(communities, upsert=True)

    def _index_communities(
        self,
        communities: list[Community],
        *,
        upsert: bool,
        suffixes: Collection[str] = (),
    ) -> IndexingStats:
        if not communities and not suffixes:
            return IndexingStats()

        total_stats = IndexingStats()
        grouped_items = self._group_items_by_suffix(communities, suffixes)

        for suffix, comms in grouped_items.items():
            stats = IndexingStats()
            start_time = time.time()
            community_label = self._get_label(
                self.neptune_config.community_label_prefix, suffix
            )

            if not upsert and self._rebuild_tag is None:
                self._clear_existing_data_by_label(community_label)
            else:
                self._check_vertex_ids(community_label)
            if not comms:
                continue

            def community_vertex_builder(
                g: GraphTraversalSource,
                batch: list[Community],
                community_label: str = community_label,
            ) -> GraphTraversal:
                # Create-or-match by id, so neither an incremental re-run nor
                # a retry after a lost response adds a duplicate vertex.
                t: Any = g
                for comm in batch:
                    t = self._upsert_vertex(t, community_label, comm.id)
                    self._set_properties_on_traversal(
                        t,
                        community_properties(
                            comm, self.neptune_config.property_max_length
                        ),
                    )
                return cast(GraphTraversal, t)

            logger.info(
                "Indexing %s communities for '%s'...", len(comms), community_label
            )
            vertex_stats = self._execute_batch_traversal(
                comms, community_vertex_builder, "Community vertex indexing"
            )
            self._add_set_values(
                community_label,
                comms,
                lambda comm: community_properties(
                    comm, self.neptune_config.property_max_length
                ),
                vertex_stats,
            )
            stats.merge(vertex_stats)
            stats.processing_time = time.time() - start_time
            total_stats.merge(stats)

        self._log_indexing_summary("communities", total_stats)
        return total_stats

    def upsert_entities(self, entities: list[Entity]) -> IndexingStats:
        """Idempotently merge entities into the live graph (delta semantics).

        The same writes as :meth:`index_entities` without the label-wide
        clear: an existing vertex is updated in place and a missing one is
        created, so a re-run adds no duplicate vertices.
        """
        return self._index_generic(
            entities,
            "Entity",
            self.neptune_config.entity_label_prefix,
            self._entity_vertex_builder,
            clear_first=False,  # upsert is non-destructive
            properties=self._entity_properties,
        )

    def _entity_vertex_builder(
        self, label: str
    ) -> Callable[[GraphTraversalSource, list[Entity]], GraphTraversal]:
        """Build one traversal that creates or updates a batch of entity vertices.

        ``V().has(label, 'id', x).fold().coalesce(unfold(), addV(label))``
        matches an existing vertex or creates it, and its properties are
        replaced (:meth:`_set_properties_on_traversal`), so running the same
        batch twice leaves the graph as running it once.
        """

        def builder(g: GraphTraversalSource, batch: list[Entity]) -> GraphTraversal:
            t: Any = g
            for entity in batch:
                t = self._upsert_vertex(t, label, entity.id)
                self._set_properties_on_traversal(t, self._entity_properties(entity))
            return cast(GraphTraversal, t)

        return builder

    def _entity_properties(self, entity: Entity) -> dict[str, Any]:
        return entity_properties(entity, self.neptune_config.property_max_length)

    def _upsert_vertex(self, t: Any, label: str, item_id: str) -> GraphTraversal:
        """Continue ``t`` with the vertex ``label``/``item_id``, created if missing.

        In custom mode the vertex is found and created by its vertex id
        (``V(id).fold().coalesce(unfold(), addV())``, the chained upsert
        Neptune's guide gives; ``mergeV`` would need engine 1.2.1.0 and, with
        the label in its map, matches less efficiently).
        """
        if self._custom_ids:
            vid = vertex_id(label, item_id)
            return cast(
                GraphTraversal,
                t.V(vid)
                .fold()
                .coalesce(
                    __.unfold(),
                    __.add_v(label).property(T.id, vid).property("id", item_id),
                ),
            )
        return cast(
            GraphTraversal,
            self._rewritten(t.V().has(label, "id", item_id), label)
            .fold()
            .coalesce(__.unfold(), __.add_v(label).property("id", item_id)),
        )

    def _rewritten(self, t: Any, label: str) -> Any:
        """``t`` (property-mode lookups in ``label``), kept to the vertices
        this build wrote when it is switching the label to property ids: a
        custom-id vertex has the ``id`` property too, and rewritten in place
        it would keep its custom vertex id. The new vertex is added instead
        and the sweep drops the old one."""
        if self._rebuild_tag is not None and label in self._switching_labels:
            return t.has(BUILD_TAG_PROPERTY, self._rebuild_tag)
        return t

    def upsert_relationships(self, relationships: list[Relationship]) -> IndexingStats:
        """Idempotently merge relationship edges into the live graph.

        Drops any existing edge with the same id before re-adding it, so the
        operation is repeatable without creating duplicate parallel edges.
        The port's :meth:`index_relationships` delegates here, so a full run
        and a delta share this per-edge write path.
        """
        return self._write_relationships(relationships)

    def update_relationship_ranks(
        self, relationships: list[Relationship]
    ) -> IndexingStats:
        """Set the stored edges' ``rank`` by id in place (see the port): one
        traversal per batch of the suffix's edges that get the same rank,
        which sets the property and returns the ids it found, so an edge not
        stored fails. Against a drop and re-add per edge (the
        :meth:`upsert_relationships` write) it costs about 1.5 % per edge
        (300 edges on a Gremlin Server: 0.15 ms against 10.6 ms). During a
        rebuild in place the edges are written whole, with its tag. An id
        given twice is written once, with its last rank (as an upsert)."""
        if self._rebuild_tag is not None:
            return self.upsert_relationships(relationships)
        latest = self._last_of_each_id(relationships)
        stats = IndexingStats(total_items=len(latest))
        for suffix, rels in self._group_items_by_suffix(latest).items():
            label = self._label(self.neptune_config.entity_label_prefix, suffix)
            by_rank: dict[int | None, list[str]] = defaultdict(list)
            for rel in rels:
                by_rank[rel.rank].append(rel.id)
            for rank, ids in by_rank.items():
                for batch in self._batch_iterator(sorted(set(ids))):

                    def build(
                        g: GraphTraversalSource,
                        batch: list[str] = batch,
                        rank: int | None = rank,
                        label: str = label,
                    ) -> GraphTraversal:
                        t = (
                            g.E()
                            .has("id", P.within(batch))
                            .where(__.outV().hasLabel(label))
                        )
                        t = (
                            t.property("rank", rank)
                            if rank is not None
                            else t.sideEffect(__.properties("rank").drop())
                        )
                        return t.values("id")

                    try:
                        found = set(
                            map(
                                str,
                                self._execute_with_retries(
                                    build, "Writing relationship ranks", results=True
                                ),
                            )
                        )
                    except NamespaceLeaseError:
                        raise
                    except Exception as e:  # noqa: BLE001 - reported as failed items
                        stats.add_error(e, len(batch), ids=list(batch))
                        log_error(
                            logger,
                            logging.WARNING,
                            "Failed to write relationship ranks: %s",
                            error=e,
                        )
                        continue
                    stats.add_success(len(found & set(batch)))
                    missing = [i for i in batch if i not in found]
                    if missing:
                        stats.add_error("edge not stored", len(missing), ids=missing)
        return stats

    def _build_add_edge_traversal(
        self,
        g: GraphTraversalSource,
        rel: Relationship,
        entity_label: str,
        source_vertex: Any,
        target_vertex: Any,
    ) -> GraphTraversal:
        """Build the one traversal that rewrites one relationship's edge
        between the vertices ``source_vertex`` and ``target_vertex`` (vertex
        ids, :meth:`_endpoint_vertex_ids`).

        It drops the edge's stored copies (edges with its id whose source
        vertex carries ``entity_label``: relationship ids are
        suffix-independent, so another tenant's identical edge is left
        alone) and adds the edge, in the same request. Neptune runs a
        request as one transaction, so the edge is replaced or left as it
        was: with the drop a request of its own, a run interrupted between
        the two (a kill, a stop, a lost lease, a write that kept failing)
        lost the stored edge for good, as nothing finds it again to rewrite
        it. A retry after a lost response drops and adds again: still one
        edge.

        Written per edge on purpose. Fanning many edges out of one root via
        ``sideEffect`` makes Neptune evaluate a single giant traversal whose
        per-edge cost is ~2 orders of magnitude higher than a small
        standalone traversal (measured ~1.7 s/edge vs ~7 ms/edge on a real
        cluster), so a real corpus's tens of thousands of edges effectively
        never finished. Each edge as its own traversal keeps the cost linear.

        The endpoints are looked up by vertex id, never by a filter after
        the stored-edge lookup: ``fold()`` there is not a step Neptune runs
        natively, so every step after it runs in the TinkerPop engine, where
        ``V().hasLabel(...).has('id', ...)`` scans every vertex of the
        cluster (every tenant's): 1.5 s per edge with 21k vertices, against
        2.4 ms for the same lookup as a start step. Property-mode vertex
        ids come from one start-step read per batch of edges instead.

        Edge properties take no cardinality (Neptune rejects it) and hold one
        value each, so ``relationship_properties`` serializes lists to JSON.

        Both endpoint vertices are looked up before the drop, so an edge
        whose endpoint is gone keeps its stored copy and the result is empty
        (the only sign of an edge not written).
        """

        # Both endpoints first, each looked up once by vertex id: without
        # them nothing is dropped either.
        ends = (
            g.E()
            .has("id", rel.id)
            .where(__.outV().hasLabel(entity_label))
            .fold()
            .as_("stored")
            .V(source_vertex)
            .as_("source")
            .V(target_vertex)
            .as_("target")
        )
        edge = (
            ends.sideEffect(__.select("stored").unfold().drop())
            .addE(relationship_label(rel))
            .from_("source")
            .to("target")
            .property("id", rel.id)
        )
        props = relationship_properties(rel, self.neptune_config.property_max_length)
        for key, value in props.items():
            edge.property(key, value)
        self._tagged(edge)
        return cast(GraphTraversal, edge.id_())

    def _endpoint_vertex_ids(
        self, rels: list[Relationship], entity_label: str
    ) -> dict[str, Any]:
        """The vertex id of each endpoint of ``rels`` stored under
        ``entity_label``, by item id (a missing endpoint is left out).

        Custom mode derives them; property mode reads them, one start-step
        request per batch of item ids (index-served on Neptune, unlike the
        same lookup inside the edge's traversal, see
        :meth:`_build_add_edge_traversal`), kept to the vertices this build
        wrote while it switches the label (:meth:`_rewritten`). Of two
        vertices with one id (a duplicate an older writer left), the edge
        goes to one, the first by vertex id, rather than to each.

        Raises:
            AWSServiceError: A read failed.
        """
        item_ids = sorted({i for rel in rels for i in (rel.source_id, rel.target_id)})
        if self._custom_ids:
            return {i: vertex_id(entity_label, i) for i in item_ids}
        try:
            rows = self._read_batches(
                item_ids,
                lambda g, batch: self._rewritten(
                    g.V().hasLabel(entity_label).has("id", P.within(batch)),
                    entity_label,
                )
                .project("id", "vertex")
                .by(__.values("id"))
                .by(__.id_()),
                "Reading edge endpoints",
            )
        except NamespaceLeaseError:
            raise
        except Exception as e:
            raise AWSServiceError.caused_by(
                "Neptune read of the relationship endpoints failed", e
            ) from e
        found: dict[str, Any] = {}
        for row in sorted(rows, key=lambda r: str(r["vertex"])):
            vid = row["vertex"]
            # Neptune's vertex ids are strings; a Gremlin Server's are Longs,
            # which come back as Python ints and would go out as Integers,
            # an id no vertex has.
            if isinstance(vid, int) and not isinstance(vid, bool):
                vid = long(vid)
            found.setdefault(str(row["id"]), vid)
        return found

    def _write_relationships(self, relationships: list[Relationship]) -> IndexingStats:
        """Write relationship edges one small traversal per edge (idempotent).

        For each suffix group: read the endpoints' vertex ids
        (``_endpoint_vertex_ids``, batched), then rewrite each edge as its
        own traversal (``_build_add_edge_traversal``: both endpoints looked
        up by vertex id, the old copy dropped and the new one added in one
        request), ``index_concurrency`` at a time; a failed endpoint read
        fails the group's edges. An edge whose endpoint is not stored, and a failed write,
        count as failed and leave the stored edge as it was; neither aborts
        the others. Emits a progress log every
        ``_PROGRESS_LOG_EVERY`` edges so a large run is distinguishable from
        a hang.
        """
        if not relationships:
            return IndexingStats()

        total_stats = IndexingStats()
        grouped_items = self._group_items_by_suffix(relationships)

        for suffix, rels in grouped_items.items():
            stats = IndexingStats(total_items=len(rels))
            start_time = time.time()
            entity_label = self._label(self.neptune_config.entity_label_prefix, suffix)

            logger.info(
                "Indexing %s relationships for '%s'...", len(rels), entity_label
            )

            # A run that lost its lease stops before the endpoint read, as
            # before the edge writes it precedes.
            check_write_fence()
            try:
                vertices = self._endpoint_vertex_ids(rels, entity_label)
            except NamespaceLeaseError:
                raise
            except AWSServiceError as e:
                stats.add_error(e, len(rels), ids=[rel.id for rel in rels])
                log_error(
                    logger,
                    logging.WARNING,
                    "%s relationships of '%s' not written: %s",
                    len(rels),
                    entity_label,
                    error=e,
                )
                stats.processing_time = time.time() - start_time
                total_stats.merge(stats)
                continue

            # An edge whose endpoint vertex is missing is not written (the
            # traversal finds both before it drops anything): its stored copy
            # (the edge an unchanged document states, before a re-key
            # re-pointed it) stays.
            def write(
                rel: Relationship,
                entity_label: str = entity_label,
                vertices: dict[str, Any] = vertices,
            ) -> bool | Exception:
                """Write one edge: True once it is written, False when an
                endpoint vertex is missing, else the store's error."""
                source = vertices.get(rel.source_id)
                target = vertices.get(rel.target_id)
                if source is None or target is None:
                    return False
                try:
                    return bool(
                        self._execute_with_retries(
                            lambda g: self._build_add_edge_traversal(
                                g, rel, entity_label, source, target
                            ),
                            "Relationship indexing",
                            results=True,
                        )
                    )
                except NamespaceLeaseError:
                    raise
                except Exception as e:  # noqa: BLE001 - reported as a failed write
                    return e

            workers = max(1, min(self.neptune_config.index_concurrency, len(rels)))
            with ContextThreadPoolExecutor(max_workers=workers) as executor:
                for index, (rel, outcome) in enumerate(
                    zip(rels, executor.map(write, rels), strict=True),
                    start=1,
                ):
                    if outcome is True:
                        stats.add_success(1)
                    elif outcome is False:
                        stats.add_error(
                            f"source entity '{rel.source_id}' or target entity "
                            f"'{rel.target_id}' not found",
                            ids=[rel.id],
                        )
                        logger.warning(
                            "Relationship '%s' not written: source entity '%s' "
                            "or target entity '%s' not found",
                            rel.id,
                            rel.source_id,
                            rel.target_id,
                        )
                    else:
                        stats.add_error(outcome, ids=[rel.id])
                        log_error(
                            logger,
                            logging.WARNING,
                            "Relationship '%s' not written: %s",
                            rel.id,
                            error=outcome,
                        )
                    if index % self._PROGRESS_LOG_EVERY == 0:
                        logger.info(
                            "  ...%s/%s relationships written for '%s'",
                            index,
                            len(rels),
                            entity_label,
                        )

            stats.processing_time = time.time() - start_time
            total_stats.merge(stats)

        self._log_indexing_summary("relationships", total_stats)
        return total_stats

    def find_incident_relationship_ids(
        self, entity_ids: list[str], suffix: str | None = None
    ) -> list[str]:
        """Return ids of edges incident to any of the given entity vertices.

        Deleting an entity exclusive to a removed document leaves any
        relationship pointing AT it dangling. Neptune drops incident edges when
        the vertex is dropped, but the relationship's document in the OpenSearch
        relationship index survives (it is keyed by its own id, attributed to a
        *different*, still-present document's lineage). We query the incident
        edge ids here so the caller can also remove those orphaned relationship
        documents from OpenSearch.

        Raises:
            AWSServiceError: The read failed. An empty result would leave the
                orphaned relationship documents behind, or miss the stored
                edges a remapped delta edge must merge into.
        """
        if not entity_ids:
            return []
        label = self._label(self.neptune_config.entity_label_prefix, suffix)
        try:
            rows = self._read_batches(
                entity_ids,
                lambda g, batch: self._vertices(g, (label,), batch)
                .bothE()
                .values("id")
                .dedup(),
                "find_incident_relationship_ids",
            )
            return sorted({str(rid) for rid in rows if rid is not None})
        except Exception as e:
            raise AWSServiceError.caused_by(
                "Neptune find_incident_relationship_ids failed", e
            ) from e

    def delete_by_id(self, ids: list[str], suffix: str | None = None) -> IndexingStats:
        """Delete vertices and edges by their ``id`` property (delta removals).

        The drop is scoped to the suffix's entity and community labels
        (``None``: the default suffix's, as for every other method). Entity
        ids are content-hash derived, so the SAME id can exist under another
        suffix (another tenant/version); an unscoped ``V().has('id', ...)``
        would delete that other tenant's vertex too.
        """
        stats = IndexingStats(total_items=len(ids))
        if not ids:
            return stats

        entity_label = self._label(self.neptune_config.entity_label_prefix, suffix)
        community_label = self._label(
            self.neptune_config.community_label_prefix, suffix
        )

        for id_batch in self._batch_iterator(ids):

            # Scope the drop to this suffix. Edges are labeled by their
            # relationship type (e.g. RELATED_TO), NOT by the entity
            # label, so filtering edges with hasLabel(entity_label) would match
            # nothing and leak stale edges. Instead scope edges by id AND by an
            # endpoint vertex carrying this suffix's entity label
            # (where(outV().hasLabel(...))), which both restricts to this
            # tenant and matches real edges. A drop is safe to retry.
            def drop_edges(
                g: GraphTraversalSource, id_batch: list[str] = id_batch
            ) -> GraphTraversal:
                return (
                    g.E()
                    .has("id", P.within(id_batch))
                    .where(__.outV().hasLabel(entity_label))
                    .drop()
                )

            def drop_vertices(
                g: GraphTraversalSource, id_batch: list[str] = id_batch
            ) -> GraphTraversal:
                return self._vertices(
                    g, (entity_label, community_label), id_batch
                ).drop()

            try:
                self._execute_with_retries(drop_edges, "Deleting edges by id")
                self._execute_with_retries(drop_vertices, "Deleting vertices by id")
                stats.add_success(len(id_batch))
            except NamespaceLeaseError:
                raise
            except Exception as e:  # noqa: BLE001 - reported as failed items
                stats.add_error(e, len(id_batch), ids=list(id_batch))
                log_error(
                    logger, logging.WARNING, "Failed to delete ids batch: %s", error=e
                )

        return stats

    def _tagged(self, traversal: GraphTraversal) -> GraphTraversal:
        """``traversal`` (adding an edge) with the rebuild's tag, if any."""
        if self._rebuild_tag is not None:
            traversal.property(BUILD_TAG_PROPERTY, self._rebuild_tag)
        return traversal

    def _set_properties_on_traversal(
        self, traversal: GraphTraversal, props: dict[str, Any]
    ) -> None:
        """Replace the vertex's properties with ``props`` (every vertex write).

        Every stored property but ``id`` is dropped first, so a property the
        item no longer has (a value now ``None``, a removed attribute) does
        not keep its old value, and a re-write does not grow stale list
        members. Scalars use ``Cardinality.single``; list values are written
        as multi-valued ``Cardinality.set`` properties, what the read path
        expects.

        A set too large for one request (:func:`_chunked_keys`) is not
        dropped: this request adds its first values and
        :meth:`_add_set_values` the rest, then drops the stored values it no
        longer has. Until then the vertex holds a superset of the old and the
        new values, so a run killed between the requests leaves no value of
        either out (a later run's merge reads the stored vertex).
        """
        dropped = __.properties().has_key(P.neq("id"))
        for key in _chunked_keys(props):
            dropped = dropped.has_key(P.neq(key))
        traversal.sideEffect(dropped.drop())
        if self._rebuild_tag is not None:
            props = {**props, BUILD_TAG_PROPERTY: self._rebuild_tag}
        for key, value in props.items():
            if value is None:
                continue
            if isinstance(value, list):
                # The first values only: _add_set_values writes the rest.
                for item in _set_values(value)[:_SET_VALUES_PER_REQUEST]:
                    traversal.property(Cardinality.set_, key, item)
            else:
                traversal.property(Cardinality.single, key, value)

    def _add_set_values(
        self,
        label: str,
        items: list[Any],
        properties: Callable[[Any], dict[str, Any]],
        stats: IndexingStats,
    ) -> None:
        """Finish the sets of the vertices of ``items`` just written that
        were too large for their write (:func:`_chunked_keys`): add the values
        it left out (``_SET_VALUES_PER_REQUEST`` per request), then drop the
        stored values the item no longer has (read back, dropped in requests
        of the same bound). Values are only added before the last request,
        so an interruption leaves a superset, never a part, of the set. A
        vertex whose request fails is a failed item, written again whole by a
        later write."""
        failed = set(stats.failed_ids)
        for item in items:
            if item.id in failed:
                continue
            props = properties(item)

            def vertex(
                g: GraphTraversalSource, item_id: str = str(item.id)
            ) -> GraphTraversal:
                if self._custom_ids:
                    return g.V(vertex_id(label, item_id))
                return cast(
                    GraphTraversal,
                    self._rewritten(g.V().has(label, "id", item_id), label),
                )

            key = ""
            try:
                for key in _chunked_keys(props):
                    values = _set_values(props[key])
                    for start in range(
                        _SET_VALUES_PER_REQUEST, len(values), _SET_VALUES_PER_REQUEST
                    ):
                        chunk = values[start : start + _SET_VALUES_PER_REQUEST]

                        def add(
                            g: GraphTraversalSource,
                            key: str = key,
                            chunk: list[Any] = chunk,
                        ) -> GraphTraversal:
                            t: Any = vertex(g)
                            for value in chunk:
                                t = t.property(Cardinality.set_, key, value)
                            return cast(GraphTraversal, t.id_())

                        written = self._execute_with_retries(
                            add, "Adding vertex property values", results=True
                        )
                        if not written:
                            raise AWSServiceError(f"vertex '{item.id}' not found")
                    self._drop_stale_set_values(vertex, key, set(values))
            except NamespaceLeaseError:
                raise
            except Exception as e:  # noqa: BLE001 - a failed item
                stats.successful_items -= 1
                stats.add_error(e, ids=[str(item.id)])
                log_error(
                    logger,
                    logging.WARNING,
                    "Writing the %s values of %s failed: %s",
                    key,
                    item.id,
                    error=e,
                )

    def _drop_stale_set_values(
        self,
        vertex: Callable[[GraphTraversalSource], GraphTraversal],
        key: str,
        values: set[Any],
    ) -> None:
        """Drop the stored ``key`` values of ``vertex`` not in ``values``."""
        stored = self._execute_with_retries(
            lambda g: vertex(g).values(key),
            "Reading vertex property values",
            results=True,
            fenced=False,
        )
        stale = [value for value in dict.fromkeys(stored) if value not in values]
        for start in range(0, len(stale), _SET_VALUES_PER_REQUEST):

            def drop(
                g: GraphTraversalSource,
                chunk: list[Any] = stale[start : start + _SET_VALUES_PER_REQUEST],
            ) -> GraphTraversal:
                return vertex(g).properties(key).hasValue(P.within(chunk)).drop()

            self._execute_with_retries(drop, "Dropping stale vertex property values")

    def _index_generic(
        self,
        items: list[Any],
        item_type_name: str,
        label_prefix: str,
        traversal_builder_func: Callable[..., Any],
        *,
        clear_first: bool,
        suffixes: Collection[str] = (),
        properties: Callable[[Any], dict[str, Any]] | None = None,
    ) -> IndexingStats:
        if not items and not suffixes:
            return IndexingStats()

        grouped_items = self._group_items_by_suffix(items, suffixes)
        total_stats = IndexingStats()

        for suffix, chunk in grouped_items.items():
            label = self._get_label(label_prefix, suffix)
            if clear_first and self._rebuild_tag is None:
                self._clear_existing_data_by_label(label)
            else:
                self._check_vertex_ids(label)
            if not chunk:
                continue

            start_time = time.time()

            logger.info(
                "Indexing %s %ss for '%s'...", len(chunk), item_type_name.lower(), label
            )
            traversal_builder = traversal_builder_func(label=label)
            stats = self._execute_batch_traversal(
                chunk, traversal_builder, f"{item_type_name} indexing"
            )
            if properties is not None:
                self._add_set_values(label, chunk, properties, stats)

            stats.processing_time = time.time() - start_time
            total_stats.merge(stats)

        self._log_indexing_summary(f"{item_type_name.lower()}s", total_stats)
        return total_stats

    def _clear_existing_data_by_label(
        self, label: str, batch_size: int = _DELETE_BATCH_SIZE
    ) -> None:
        """Drop every vertex of ``label`` (see :meth:`_drop_in_batches`), and
        a vertex-id switch it was left in: empty, it takes either mode."""
        self._drop_in_batches(
            lambda g: g.V().hasLabel(label),
            f"vertices with label '{label}'",
            batch_size,
        )
        self._drop_vertex_id_switch(label)
        with self._labels_lock:
            self._switching_labels.discard(label)
            self._checked_labels.add(label)

    def _drop_in_batches(
        self,
        select: Callable[[GraphTraversalSource], GraphTraversal],
        what: str,
        batch_size: int = _DELETE_BATCH_SIZE,
    ) -> int:
        """Drop the elements ``select`` yields, ``batch_size`` per request.

        Bounded requests keep each drop's transaction small, and each request
        is retried like a write (a drop is safe to repeat). A request returns
        how many elements it dropped, so a short one is the last: no count per
        pass. The elements are counted once up front to bound the passes: if
        requests keep reporting full batches past that bound (a backend whose
        count does not reflect the drop, or writers adding elements meanwhile)
        the drop fails instead of looping forever. Returns how many it
        dropped.

        Raises:
            AWSServiceError: A request failed after its retries, or the
                selection still reported full batches after
                ``ceil(count / batch_size) + _EXTRA_DELETE_PASSES`` passes.
        """
        try:
            (initial,) = self._execute_with_retries(
                lambda g: select(g).count(),
                f"Counting {what} to drop",
                results=True,
            )
            max_passes = math.ceil(int(initial) / batch_size) + _EXTRA_DELETE_PASSES
            total = 0
            for _ in range(max_passes):
                (dropped,) = self._execute_with_retries(
                    lambda g: select(g).limit(batch_size).sideEffect(__.drop()).count(),
                    f"Dropping {what}",
                    results=True,
                )
                total += int(dropped)
                if dropped < batch_size:
                    break
            else:
                raise AWSServiceError(
                    f"Dropping {what} did not finish: {max_passes} passes of "
                    f"{batch_size} each dropped a full batch ({total} reported "
                    f"dropped, {initial} counted before)"
                )
        except Exception as e:
            log_error(logger, logging.ERROR, "Failed to drop %s: %s", what, error=e)
            if isinstance(e, GraphRAGException):
                raise
            raise AWSServiceError.caused_by(f"Dropping Neptune {what} failed", e) from e
        if total:
            logger.info("Dropped %s %s", total, what)
        return total

    # --- rebuilding a suffix in place ------------------------------------------

    def begin_rebuild(self, suffixes: Collection[str]) -> bool:
        """Start a full build that replaces the suffixes' graph in place.

        Until :meth:`end_rebuild`, the full-build writes no longer clear a
        label first: every vertex and edge they write carries this build's
        tag (``build_tag``), so the graph is never empty while the new one is
        written (queries read the rewritten items next to the previous ones
        not reached yet), and :meth:`end_rebuild` then drops what the build
        did not write.
        """
        self._rebuild_tag = uuid.uuid4().hex
        return True

    def end_rebuild(self, suffixes: Collection[str], sweep: bool = True) -> None:
        """Drop the suffixes' vertices and edges the build did not write
        (``sweep``; skipped when a write failed, so a retry still finds the
        previous copies), and end the rebuild.

        A swept label holds only what the build wrote, in this run's vertex
        ids (:meth:`_check_vertex_ids`), or nothing: its switch vertex is
        dropped, also where the build never used the label (a switch an
        earlier build left there would refuse it for good otherwise). An
        unswept label the build switched holds both modes and stays refused
        until a full build finishes it.
        """
        tag, self._rebuild_tag = self._rebuild_tag, None
        switching, self._switching_labels = self._switching_labels, set()
        swept: set[str] = set()
        try:
            if not sweep or tag is None:
                return
            for suffix in sorted(suffixes):
                entity_label = self._get_label(
                    self.neptune_config.entity_label_prefix, suffix
                )
                # Edges first: they leave the entities.
                self._drop_in_batches(
                    _stale_edges(entity_label, tag),
                    f"stale edges of '{entity_label}'",
                )
                for prefix in (
                    self.neptune_config.entity_label_prefix,
                    self.neptune_config.community_label_prefix,
                ):
                    label = self._get_label(prefix, suffix)
                    self._drop_in_batches(
                        _stale_vertices(label, tag), f"stale vertices of '{label}'"
                    )
                    swept.add(label)
            if swept:
                self._drop_vertex_id_switch(*sorted(swept))
                switching -= swept
        finally:
            # Checked again on their next use, and refused.
            with self._labels_lock:
                self._checked_labels -= switching

    def _execute_batch_traversal(
        self,
        items: list[Any],
        traversal_builder: Callable[[GraphTraversalSource, list[Any]], GraphTraversal],
        operation_name: str,
    ) -> IndexingStats:
        stats = IndexingStats(total_items=len(items))
        if not items:
            return stats

        batches = list(self._write_batches(items, traversal_builder))
        concurrency = min(self.neptune_config.index_concurrency, len(batches))
        # Set while the store is unreachable (see _execute_single_batch).
        unreachable = threading.Event()

        if concurrency <= 1:
            # Sequential path (default). Each batch mutates the shared `stats`
            # directly; no cross-thread access so this is safe.
            for batch in batches:
                self._execute_single_batch(
                    batch,
                    traversal_builder,
                    operation_name,
                    stats,
                    unreachable=unreachable,
                )
            return stats

        # Concurrent path: each batch accumulates into its OWN IndexingStats so
        # there is no shared-mutable state across worker threads; results are
        # merged on the main thread. Traversals are built off the shared
        # GraphTraversalSource (each step spawns independent bytecode, never
        # mutating `g`) and submitted over the Gremlin connection pool
        # (aws.neptune.pool_size). Order does not matter for upserts.
        logger.info(
            "Indexing %s in %s batches across %s concurrent workers.",
            operation_name,
            len(batches),
            concurrency,
        )
        # Reset total_items to 0 here: each per-batch stats carries its own
        # batch total, and stats.merge() sums total_items. Without this reset
        # the seeded len(items) above would be double-counted on the concurrent
        # path. (_execute_single_batch only adds successes/errors, so the
        # per-batch total_items seed is what makes success_rate correct.)
        stats.total_items = 0
        with ContextThreadPoolExecutor(max_workers=concurrency) as executor:
            futures = [
                executor.submit(
                    self._execute_single_batch,
                    batch,
                    traversal_builder,
                    operation_name,
                    IndexingStats(total_items=len(batch)),
                    unreachable=unreachable,
                )
                for batch in batches
            ]
            for future in as_completed(futures):
                stats.merge(future.result())

        return stats

    def _execute_single_batch(
        self,
        batch: list[Any],
        traversal_builder: Callable[[GraphTraversalSource, list[Any]], GraphTraversal],
        operation_name: str,
        stats: IndexingStats,
        *,
        started_at: float | None = None,
        unreachable: threading.Event | None = None,
    ) -> IndexingStats:
        """Execute one batch, falling back to per-item indexing on batch failure.

        Accumulates into the supplied ``stats`` and returns it, so the caller can
        either share one stats object (sequential) or merge per-batch objects
        (concurrent) without any locking. A run that lost its write lease
        raises before the request (``check_write_fence``). The batch and its
        fallback share one retry budget (``retry.graph_store.max_total_seconds``):
        once it is spent, each item left gets one attempt. A batch refused
        for its size (``is_request_too_large``: the same request fails on
        every try) is split in two halves written the same way, and an item
        refused alone fails.

        A batch that failed because the store is unreachable
        (``StoreConnectionError``: no connection opens, or no answer within
        ``aws.neptune.timeout_seconds``, after every attempt) has no
        per-item fallback: each item would wait as long, so a batch of n
        items took n times the batch's retries (hours under an outage). Its
        items fail at once, and so do those of the write's later batches
        while ``unreachable`` is set (no request is sent for them); a batch
        that then succeeds (a concurrent one) clears it. The failed items are
        noted for the next run or fail the stage's failure-rate gate.
        """
        if started_at is None:
            started_at = time.monotonic()
        if unreachable is not None and unreachable.is_set():
            stats.add_error(
                "not sent: the graph store was unreachable for an earlier batch",
                len(batch),
                ids=_item_ids(batch),
                context=f"Batch {operation_name}",
            )
            return stats
        try:
            # Not an error yet: the per-item fallback below may still index
            # every item; one that fails there logs it.
            self._execute_with_retries(
                lambda g: traversal_builder(g, batch),
                operation_name,
                exhausted_level=logging.WARNING,
                started_at=started_at,
            )
            stats.add_success(len(batch))
            if unreachable is not None:
                unreachable.clear()
        except NamespaceLeaseError:
            raise
        except Exception as batch_error:  # noqa: BLE001 - retried per item below
            if isinstance(batch_error, StoreConnectionError):
                stats.add_error(batch_error, len(batch), ids=_item_ids(batch))
                return self._unreachable(
                    len(batch), batch_error, operation_name, stats, unreachable
                )
            if is_request_too_large(batch_error) and len(batch) > 1:
                return self._split_batch(
                    batch,
                    traversal_builder,
                    operation_name,
                    stats,
                    started_at,
                    unreachable,
                )
            if is_request_too_large(batch_error):
                # One item that large: another try fails the same way.
                item_id = getattr(batch[0], "id", None)
                stats.add_error(
                    batch_error, ids=[str(item_id)] if item_id is not None else None
                )
                log_error(
                    logger,
                    logging.WARNING,
                    "Individual %s failed: %s",
                    operation_name,
                    error=batch_error,
                )
                return stats
            log_error(
                logger,
                logging.WARNING,
                "Batch %s failed (%s items), falling back to individual indexing: %s",
                operation_name,
                len(batch),
                error=batch_error,
            )
            for position, item in enumerate(batch):

                def build_one(
                    g: GraphTraversalSource, item: Any = item
                ) -> GraphTraversal:
                    return traversal_builder(g, [item])

                try:
                    self._execute_with_retries(
                        build_one, operation_name, started_at=started_at
                    )
                    stats.add_success(1)
                except NamespaceLeaseError:
                    raise
                except StoreConnectionError as item_error:
                    # Unreachable meanwhile: the items left would each wait
                    # as long.
                    left = batch[position:]
                    stats.add_error(item_error, len(left), ids=_item_ids(left))
                    return self._unreachable(
                        len(left), item_error, operation_name, stats, unreachable
                    )
                except Exception as item_error:  # noqa: BLE001 - failed items
                    item_id = getattr(item, "id", None)
                    stats.add_error(
                        item_error,
                        ids=[str(item_id)] if item_id is not None else None,
                    )
                    log_error(
                        logger,
                        logging.WARNING,
                        "Individual %s failed: %s",
                        operation_name,
                        error=item_error,
                    )
        return stats

    @staticmethod
    def _unreachable(
        count: int,
        error: StoreConnectionError,
        operation_name: str,
        stats: IndexingStats,
        unreachable: threading.Event | None,
    ) -> IndexingStats:
        """Mark the store unreachable for the write's later batches (see
        :meth:`_execute_single_batch`), its ``count`` items failed."""
        if unreachable is not None:
            unreachable.set()
        log_error(
            logger,
            logging.WARNING,
            "Batch %s failed (%s items): the graph store is unreachable; not "
            "writing them one by one, nor the write's later batches while it "
            "stays so: %s",
            operation_name,
            count,
            error=error,
        )
        return stats

    def _split_batch(
        self,
        batch: list[Any],
        traversal_builder: Callable[[GraphTraversalSource, list[Any]], GraphTraversal],
        operation_name: str,
        stats: IndexingStats,
        started_at: float,
        unreachable: threading.Event | None = None,
    ) -> IndexingStats:
        """Write the halves of ``batch``, a request too large for the
        store, each as a batch of its own."""
        logger.info(
            "%s request of %s items too large, writing it in two halves",
            operation_name,
            len(batch),
        )
        middle = len(batch) // 2
        for half in (batch[:middle], batch[middle:]):
            self._execute_single_batch(
                half,
                traversal_builder,
                operation_name,
                stats,
                started_at=started_at,
                unreachable=unreachable,
            )
        return stats

    def _execute_with_retries(
        self,
        build: Callable[[GraphTraversalSource], Traversal],
        operation_name: str,
        *,
        results: bool = False,
        exhausted_level: int = logging.ERROR,
        fenced: bool = True,
        started_at: float | None = None,
    ) -> list[Any]:
        """Run the traversal ``build`` makes, with retries (``run_traversal``).

        Each attempt builds it anew from the client's current source, so after
        a lost connection (a Neptune restart or failover) the retry goes over
        a new one. With ``results`` its results are returned, else ``[]``.
        The final failure is logged at ``exhausted_level``. Unless it only
        reads (``fenced=False``), each attempt checks the run's write fence
        first, so a run that lost its lease stops between attempts. Every
        error but a permanent one is retried, wider than a query read's
        approved list (``is_transient_neptune_error`` says why). The retry
        budget counts from ``started_at`` (``time.monotonic``), by default now.
        """
        policy = self.config.retry.graph_store
        if started_at is None:
            started_at = time.monotonic()
        attempt = 0
        while True:
            if fenced:
                check_write_fence()
            try:
                return run_traversal(self.neptune_client, build, results=results)
            except Exception as e:
                # Full jitter by default (retry.graph_store), so concurrent
                # workers do not retry a throttled endpoint in lock-step.
                sleep_for = (
                    None
                    if is_permanent_neptune_error(e)
                    else retry_wait(policy, attempt + 1, started_at)
                )
                if sleep_for is None:
                    log_error(
                        logger,
                        exhausted_level,
                        "Failed %s after %s attempt(s): %s",
                        operation_name,
                        attempt + 1,
                        error=e,
                    )
                    raise
                log_error(
                    logger,
                    logging.WARNING,
                    "%s attempt %s failed, retrying in %.2fs: %s",
                    operation_name,
                    attempt + 1,
                    sleep_for,
                    error=e,
                )
                _sleep(sleep_for)
                attempt += 1

    def _read_batches(
        self,
        ids: list[str],
        query: Callable[[GraphTraversalSource, list[str]], Traversal],
        operation_name: str,
    ) -> list[Any]:
        """The rows ``query`` reads for each batch of ``ids``, retried like a write."""
        rows: list[Any] = []
        for id_batch in self._batch_iterator(ids):

            def build(
                g: GraphTraversalSource, id_batch: list[str] = id_batch
            ) -> Traversal:
                return query(g, id_batch)

            rows.extend(
                self._execute_with_retries(
                    build, operation_name, results=True, fenced=False
                )
            )
        return rows

    def _write_batches(
        self,
        items: list[Any],
        traversal_builder: Callable[[GraphTraversalSource, list[Any]], GraphTraversal],
    ) -> Iterator[list[Any]]:
        """``items`` in write batches of at most ``indexing.neptune.batch_size``
        items and ``batch_max_steps`` steps (``_request_steps`` of the
        item's own write; chained, the steps add up). An item of more steps
        is a batch alone."""
        size = self.neptune_config.batch_size
        budget = self.neptune_config.batch_max_steps
        batch: list[Any] = []
        steps = 0
        for item in items:
            cost = _request_steps(traversal_builder(_DETACHED_SOURCE, [item]))
            if batch and (len(batch) >= size or steps + cost > budget):
                yield batch
                batch, steps = [], 0
            batch.append(item)
            steps += cost
        if batch:
            yield batch

    def _batch_iterator(self, items: list[Any]) -> Iterator[list[Any]]:
        batch_size = self.neptune_config.batch_size
        for i in range(0, len(items), batch_size):
            yield items[i : i + batch_size]

    def _log_indexing_summary(self, item_type_name: str, stats: IndexingStats) -> None:
        if stats.failed_items > 0:
            logger.warning(
                "Indexed %s/%s %s (%s failed) in %.2fs.",
                stats.successful_items,
                stats.total_items,
                item_type_name,
                stats.failed_items,
                stats.processing_time,
            )
        else:
            logger.info(
                "Successfully indexed %s %s in %.2fs.",
                stats.successful_items,
                item_type_name,
                stats.processing_time,
            )
