# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Item writes a commit's stores rejected, written again by the next commit.

The documents of a commit whose entity, relationship, claim, community or
report write failed are indexed all the same: what failed is the store's
write of an item, which the next commit can make from what the stores and
the extraction records hold, not their extraction. So the rejected items
are noted, per index suffix, in the extraction store (``pending-writes``,
the items as the commit wrote them), and the next commit of the suffix
writes them again with its own delta (:meth:`PendingWrites.read`), merged
with what is stored like any delta item. Re-extracting their documents
instead re-extracted every document a hub entity cites, on every run its
write kept failing.

A text unit's failed write is its document's: it is not noted, and the
document is recorded FAILED (see ``IncrementalIndexer.record``).

A note over ``_PART_BYTES`` of JSON is split into parts, each its own
record (a hub's items can exceed a store's request limit, 10 MiB on small
OpenSearch instances): the note then lists their keys, written after them,
so a reader never meets a half-written note.

An item the store refused for its own content (``IndexingStats.
rejected_ids``: a zero vector, a field that does not parse) is refused
again when written again unchanged. The note counts the consecutive runs
whose write of it the store refused; the commit that reaches
``indexing.max_document_failures`` gives it up, naming it (the stores lack
it until its documents change or a reset). A noted item a commit only
writes again (the delta does not state it) and the store refuses again is
rated apart from the commit's own writes (:meth:`PendingWrites.defer`):
counted in the failure-rate gates, it failed every later run of an
unchanged corpus, whose only writes are the noted ones. A failure that is
not a refusal (an outage, a timeout) counts toward no budget and stays in
the gates.
"""

import json
import logging
from collections import defaultdict
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from typing import TYPE_CHECKING, Any, TypeVar

from pydantic import BaseModel, ValidationError

from unified_kg_rag.application.storage.stored_items import PENDING_WRITES
from unified_kg_rag.domain.ingestion.merge import (
    merge_claims,
    merge_entities,
    merge_relationships,
    remove_claim_text_units,
    remove_text_units,
)
from unified_kg_rag.domain.ingestion.names import compact_name_key
from unified_kg_rag.domain.models import (
    Claim,
    Community,
    CommunityReport,
    Entity,
    Relationship,
    TextUnit,
)
from unified_kg_rag.ports.indexer import BaseIndexer, IndexingStats
from unified_kg_rag.shared import NamespaceLeaseError, get_logger
from unified_kg_rag.shared.logging import log_error
from unified_kg_rag.shared.utils import compute_hash, first_names
from unified_kg_rag.shared.utils.validation import format_validation_errors

if TYPE_CHECKING:
    from unified_kg_rag.application.storage.indexing_manager import IndexingManager

logger = get_logger(__name__)

# The artifact kinds a note holds, by the model of their items.
_KINDS: dict[str, type[BaseModel]] = {
    "entities": Entity,
    "relationships": Relationship,
    "claims": Claim,
    "communities": Community,
    "community_reports": CommunityReport,
}

# The index results (``IndexingManager`` result keys) whose failed items a
# note covers, by the kind they write. Any other result (text units, a
# full build's sweep or summary nodes) is not noted.
RESULT_KINDS: dict[str, str] = {
    "vector_entities": "entities",
    "graph_entities": "entities",
    "vector_relationships": "relationships",
    "graph_relationships": "relationships",
    "vector_claims": "claims",
    "graph_communities": "communities",
    "vector_community_reports": "community_reports",
}

_Item = TypeVar("_Item", bound=BaseModel)

# The JSON size of a note's part (see the module docstring).
_PART_BYTES = 1 << 20

# The note's key of the refusal counts of its items: ``{"kind", "id",
# "count"}`` records (see the module docstring).
_REFUSALS = "refusals"


def _kind_of(item: Any) -> str | None:
    for kind, model in _KINDS.items():
        if type(item) is model:
            return kind
    return None


def failed_writes(
    results: Mapping[str, IndexingStats], written: Iterable[Any]
) -> dict[str, list[Any]]:
    """By result key of ``RESULT_KINDS``, the ``written`` items whose write
    failed: those of the ids the stats name, or every written item of the
    kind for a failure that names none. A key naming an id no written item
    of its kind has is left out (what failed is not known)."""
    by_kind: dict[str, list[Any]] = defaultdict(list)
    for item in written:
        if (kind := _kind_of(item)) is not None:
            by_kind[kind].append(item)
    failed: dict[str, list[Any]] = {}
    for key, stats in results.items():
        kind = RESULT_KINDS.get(key)
        if kind is None or not stats or not stats.failed_items:
            continue
        items = by_kind.get(kind, [])
        if not stats.unattributed_failures:
            ids = set(stats.failed_ids)
            items = [item for item in items if item.id in ids]
            if ids - {item.id for item in items}:
                continue
        if items:
            failed[key] = items
    return failed


def _dump(item: BaseModel) -> dict[str, Any]:
    """``item`` as noted: without its embeddings (the write embeds again)."""
    return item.model_dump(
        mode="json", exclude={f for f in type(item).model_fields if "embedding" in f}
    )


class NotedWrites(BaseModel):
    """The items of the notes a commit read, by kind (see
    :meth:`PendingWrites.read`)."""

    entities: list[Entity] = []
    relationships: list[Relationship] = []
    claims: list[Claim] = []
    communities: list[Community] = []
    community_reports: list[CommunityReport] = []

    def __bool__(self) -> bool:
        return any(getattr(self, kind) for kind in _KINDS)


def _join(
    delta: list[_Item] | None,
    noted: Sequence[_Item],
    merge: Callable[[_Item, _Item], _Item],
) -> list[_Item] | None:
    """``delta`` with the ``noted`` items: a delta item of a noted item's id
    is ``merge(noted, delta item)``, the others are added."""
    if not noted:
        return delta
    by_id = {item.id: item for item in noted}  # type: ignore[attr-defined]
    joined = [
        item if item.id not in by_id else merge(by_id.pop(item.id), item)  # type: ignore[attr-defined]
        for item in delta or []
    ]
    return [*joined, *by_id.values()]


def _with_endpoints(
    rels: Sequence[Relationship], moved: Mapping[str, tuple[str, str | None]]
) -> list[Relationship]:
    """``rels`` with each endpoint in ``moved`` replaced by its ``(id,
    name)``."""
    if not moved:
        return list(rels)
    out = []
    for rel in rels:
        update: dict[str, Any] = {}
        if rel.source_id in moved:
            update["source_id"], update["source_name"] = moved[rel.source_id]
        if rel.target_id in moved:
            update["target_id"], update["target_name"] = moved[rel.target_id]
        out.append(rel.model_copy(update=update) if update else rel)
    return out


def _repointed(
    noted: Sequence[Relationship], delta: Sequence[Relationship]
) -> list[Relationship]:
    """The ``noted`` edges with the endpoints the ``delta`` resolves.

    A noted edge the delta states again (its id: the same statement) takes
    the delta's endpoints, this run's resolution of the names: the noted
    ones may be a spelling the corpus no longer resolves to, whose entity a
    removal has deleted since, so the joined edge would point at nothing
    in every later commit. The other noted edges at such an endpoint are
    pointed at the delta's one too (old endpoint id -> new, the first the
    delta gives)."""
    by_id = {rel.id: rel for rel in delta}
    ends: dict[str, tuple[str, str | None]] = {}
    for rel in noted:
        current = by_id.get(rel.id)
        if current is None:
            continue
        for old, new, name in (
            (rel.source_id, current.source_id, current.source_name),
            (rel.target_id, current.target_id, current.target_name),
        ):
            if old != new:
                ends.setdefault(old, (new, name))
    return _with_endpoints(noted, ends)


def _merged_entity(noted: Entity, delta: Entity) -> Entity:
    return merge_entities([noted], [delta])[0][0]


def _merged_relationship(noted: Relationship, delta: Relationship) -> Relationship:
    (merged,) = [r for r in merge_relationships([noted], [delta]) if r.id == noted.id]
    return merged


def _merged_claim(noted: Claim, delta: Claim) -> Claim:
    return merge_claims([noted], [delta])[0]


def _delta_wins(_noted: _Item, delta: _Item) -> _Item:
    # A community or report this run made again replaces the noted one.
    return delta


class PendingWrites:
    """The write notes of the suffixes a commit writes, for
    :class:`IndexingManager` (whose vector store holds them)."""

    def __init__(self, manager: "IndexingManager") -> None:
        self._m = manager
        # The suffixes whose note this run read: the commit's note step
        # deletes one it has nothing left to note in.
        self._read: set[str] = set()
        # The suffixes whose noted items the commit's delta holds: derived
        # from their records even when nothing else is stored.
        self._joined: set[str] = set()
        # By suffix, the part records of the note this run read (deleted
        # once a note replaces it, or nothing is left to note).
        self._parts: dict[str, list[str]] = {}
        # By suffix, the ids of the noted entities the commit's delta holds.
        self._entities: dict[str, set[str]] = defaultdict(set)
        # By suffix, the items of the note this run read, by kind and id (as
        # read: before the delta joined them).
        self._items: dict[str, dict[str, dict[str, Any]]] = {}
        # By suffix, the refusal counts of the note this run read, by
        # (kind, id).
        self._refusals: dict[str, dict[tuple[str, str], int]] = {}
        # By kind, the ids of the items the commit writes only again: noted
        # (or an endpoint of a noted edge) and not stated by its delta.
        self._retried: dict[str, set[str]] = defaultdict(set)
        # By result key, the retried items the store refused again, taken
        # out of the commit's results (see :meth:`defer`).
        self._deferred: dict[str, IndexingStats] = {}

    def reset(self) -> None:
        self._read.clear()
        self._items.clear()
        self._joined.clear()
        self._parts.clear()
        self._entities.clear()
        self._refusals.clear()
        self._retried.clear()
        self._deferred.clear()

    def joined(self, suffix: str) -> bool:
        """Whether the commit's delta holds noted items of ``suffix``: their
        content is derived from their records (a noted item's lineage may
        have lost the units of a document removed since)."""
        return suffix in self._joined

    def joined_entities(self) -> dict[str, set[str]]:
        """By suffix, the ids of the noted entities the commit's delta
        holds and its merge did not write under their own id. A stored
        claim may name one (its own write was not rejected): the merge may
        fold it into another entity, as it does a stored one, and the claim
        follows only when it is derived again. One the merge wrote under
        its id keeps its claims as they are (deriving them again, every run
        a hub's write stays rejected, rewrote each claim about it)."""
        written = self._m._derived_entities
        joined = {
            suffix: ids - written.get(suffix, {}).keys()
            for suffix, ids in self._entities.items()
        }
        return {suffix: ids for suffix, ids in joined.items() if ids}

    def read(
        self, suffixes: Iterable[str], text_units: Sequence[TextUnit] = ()
    ) -> NotedWrites:
        """The noted items of ``suffixes``. Each keeps only the text units
        the vector store still holds and the delta does not write
        (``text_units``): a document removed or changed since the note was
        written takes its units out of them, as its removal did of the
        stored copies, and the delta states what its own units state (a
        document retried unchanged, under the same unit ids: kept in the
        noted item, they were written again as resolved when it was noted,
        beside the delta's item). An item left citing none is dropped.
        A failed read raises, before the commit writes anything."""
        noted = NotedWrites()
        delta_units = {u.id for u in text_units}
        for suffix in sorted(set(suffixes)):
            items = self._noted(suffix, delta_units)
            if items is None:
                continue
            self._read.add(suffix)
            self._items[suffix] = {
                kind: {item.id: item for item in group} for kind, group in items.items()
            }
            for kind, group in items.items():
                getattr(noted, kind).extend(group)
            logger.info(
                "Writing again %d items of '%s' whose write an earlier commit's "
                "stores rejected",
                sum(len(group) for group in items.values()),
                suffix,
            )
        return noted

    def entities_of_keys(self, suffix: str, keys: Collection[str]) -> list[Entity]:
        """The noted entities of ``suffix`` whose ``compact_name_key`` is in
        ``keys`` (see :meth:`read`): held like the stored ones, though no
        store has them yet. A derivation before the commit joins them (a
        removal's) resolves a name against them too, as the full build
        does: without them, a claim about another spelling of the name
        took that spelling's id, an entity no store holds. Empty once the
        commit read the note: its delta holds them then (merged, maybe
        re-keyed). A failed read raises."""
        if not keys or suffix in self._read:
            return []
        items = self._noted(suffix, set())
        return [
            e
            for e in (items or {}).get("entities", [])
            if compact_name_key(e.name) in keys
        ]

    def community_ids(self, suffix: str, removed_units: Collection[str]) -> set[str]:
        """The communities the note of ``suffix`` holds (as a community or as
        a report's) that its next commit writes, with the ``removed_units``
        gone too (see :meth:`read`): live, though no store has them yet. A
        removal before that commit keeps them on the entities it strips
        (``TextUnitRemoval._unstored_communities``): dropped there, the
        commit wrote the community without its member naming it. Empty once
        the commit read the note: the stores hold what it wrote then. A
        failed read raises."""
        if suffix in self._read:
            return set()
        items = self._noted(suffix, removed_units) or {}
        return {c.id for c in items.get("communities", [])} | {
            r.community_id for r in items.get("community_reports", [])
        }

    def _noted(
        self, suffix: str, delta_units: Collection[str]
    ) -> dict[str, list[Any]] | None:
        """The items of the note of ``suffix`` by kind, cut to the text units
        the vector store still holds and not in ``delta_units`` (see
        :meth:`read`); None when there is no note."""
        note = self._m.vector_indexer.read_extraction_records(
            [PENDING_WRITES], suffix=suffix
        ).get(PENDING_WRITES)
        if note is None:
            return None
        whole = self._whole(note, suffix)
        self._refusals[suffix] = self._parse_refusals(whole)
        items = self._parse(whole, suffix)
        cited = {
            u
            for group in items.values()
            for item in group
            for u in getattr(item, "text_unit_ids", None) or []
        }
        rewritten = cited & set(delta_units)
        stored = sorted(cited - rewritten)
        held = self._m.vector_indexer.read_text_unit_ids(stored, suffix=suffix)
        gone = rewritten | (set() if held is None else set(stored) - set(held))
        return self._without_units(items, gone)

    def noted_ids(self, suffix: str, kind: str) -> set[str]:
        """The ids of the ``kind`` items the note of ``suffix`` holds, as
        written (not cut to the stored units, and not this run's read of
        it, which the commit makes). A failed read raises."""
        note = self._m.vector_indexer.read_extraction_records(
            [PENDING_WRITES], suffix=suffix
        ).get(PENDING_WRITES)
        if note is None:
            return set()
        return {
            value["id"]
            for value in self._whole(note, suffix, read=False).get(kind) or []
            if isinstance(value, Mapping) and isinstance(value.get("id"), str)
        }

    def _whole(
        self, note: Mapping[str, Any], suffix: str, *, read: bool = True
    ) -> Mapping[str, Any]:
        """A stored ``note`` with the items of its parts (a split note lists
        their keys under ``parts``; ``read``: kept as the run's read, deleted
        once a note replaces it). A failed read raises."""
        keys = [k for k in note.get("parts") or [] if isinstance(k, str)]
        if not keys:
            return note
        if read:
            self._parts[suffix] = keys
        parts = self._m.vector_indexer.read_extraction_records(keys, suffix=suffix)
        whole: dict[str, list[Any]] = defaultdict(list)
        for key in keys:
            for kind, values in (parts.get(key) or {}).items():
                if (kind in _KINDS or kind == _REFUSALS) and isinstance(values, list):
                    whole[kind].extend(values)
        return whole

    @staticmethod
    def _split(note: dict[str, list[dict[str, Any]]]) -> list[dict[str, Any]]:
        """``note`` in parts of at most ``_PART_BYTES`` of JSON each (an item
        larger than that alone in its part); one part when it fits."""
        parts: list[dict[str, list[dict[str, Any]]]] = [defaultdict(list)]
        size = 0
        for kind, values in note.items():
            for value in values:
                length = len(json.dumps(value, default=str))
                if size and size + length > _PART_BYTES:
                    parts.append(defaultdict(list))
                    size = 0
                parts[-1][kind].append(value)
                size += length
        return [dict(part) for part in parts]

    def _write(self, suffix: str, note: dict[str, list[dict[str, Any]]]) -> None:
        """Write ``note`` as the suffix's write note, split when it is large
        (parts first, then the note naming them). Raises when a write
        fails."""
        parts = self._split(note)
        if len(parts) == 1:
            self._m._write_note(PENDING_WRITES, suffix, parts[0])
            return
        stamp = compute_hash(json.dumps(note, sort_keys=True, default=str), length=12)
        keys = [f"{PENDING_WRITES}-{stamp}-{i}" for i in range(len(parts))]
        for key, part in zip(keys, parts, strict=True):
            self._m._write_note(key, suffix, part)
        self._m._write_note(PENDING_WRITES, suffix, {"parts": keys})
        # Not the parts just written (the same note again).
        self._parts[suffix] = [k for k in self._parts.get(suffix, []) if k not in keys]

    def _delete_parts(self, suffix: str) -> None:
        """Delete the parts of the note read (best-effort: a leftover part
        no note names is never read)."""
        keys = self._parts.pop(suffix, [])
        if not keys:
            return
        try:
            self._m.vector_indexer.delete_extraction_records(keys, suffix=suffix)
        except NamespaceLeaseError:
            raise
        except Exception as e:  # noqa: BLE001 - a leftover part is harmless
            log_error(
                logger,
                logging.WARNING,
                "Deleting the parts of the write note of '%s' failed: %s",
                suffix,
                error=e,
            )

    @staticmethod
    def _parse(note: Mapping[str, Any], suffix: str) -> dict[str, list[Any]]:
        """The items of a stored ``note``, by kind; one that does not parse
        (written by another version) is skipped with a warning."""
        items: dict[str, list[Any]] = {}
        for kind, model in _KINDS.items():
            parsed = []
            for value in note.get(kind) or []:
                try:
                    parsed.append(model.model_validate(value))
                except ValidationError as e:
                    # The keys and why, not the values (a noted item's text).
                    logger.warning(
                        "Skipping a noted %s of '%s' that does not parse: %s",
                        kind,
                        suffix,
                        format_validation_errors("", e),
                    )
            items[kind] = parsed
        return items

    @staticmethod
    def _parse_refusals(note: Mapping[str, Any]) -> dict[tuple[str, str], int]:
        """The refusal counts of a stored ``note`` by (kind, id); none in a
        note an earlier version wrote."""
        counts: dict[tuple[str, str], int] = {}
        for value in note.get(_REFUSALS) or []:
            if not isinstance(value, Mapping):
                continue
            kind, item_id, count = (
                value.get("kind"),
                value.get("id"),
                value.get("count"),
            )
            if (
                kind in _KINDS
                and isinstance(item_id, str)
                and isinstance(count, int)
                and not isinstance(count, bool)
            ):
                counts[(kind, item_id)] = count
        return counts

    @staticmethod
    def _without_units(
        items: dict[str, list[Any]], gone: Collection[str]
    ) -> dict[str, list[Any]]:
        """``items`` without the text units ``gone`` (weights recomputed as a
        removal does), an item that cited only those dropped."""
        if not gone:
            return items
        entities, relationships = remove_text_units(
            items["entities"], items["relationships"], gone
        )
        stripped: dict[str, dict[str, Any]] = {
            "entities": {e.id: e for e in entities},
            "relationships": {r.id: r for r in relationships},
            "claims": {c.id: c for c in remove_claim_text_units(items["claims"], gone)},
        }
        for kind in ("communities", "community_reports"):
            stripped[kind] = {
                item.id: item.model_copy(
                    update={
                        "text_unit_ids": [
                            u for u in item.text_unit_ids or [] if u not in gone
                        ]
                    }
                )
                for item in items[kind]
                if set(item.text_unit_ids or []) & set(gone)
            }
        kept: dict[str, list[Any]] = {}
        for kind, group in items.items():
            updated = [stripped[kind].get(item.id, item) for item in group]
            kept[kind] = [
                item
                for item in updated
                if item.text_unit_ids or item.id not in stripped[kind]
            ]
        return kept

    def join(
        self,
        noted: NotedWrites,
        entities: list[Entity] | None,
        relationships: list[Relationship] | None,
        claims: list[Claim] | None,
        communities: list[Community] | None,
        community_reports: list[CommunityReport] | None,
    ) -> tuple[
        list[Entity] | None,
        list[Relationship] | None,
        list[Claim] | None,
        list[Community] | None,
        list[CommunityReport] | None,
    ]:
        """The commit's delta with the ``noted`` items (see :func:`_join`).
        The noted entities and relationships are summarized from their
        records, not by extending their stored summary: the noted
        description is a summary of the lines a full build summarizes.

        The endpoints of a noted relationship are written with it, as a
        delta's are, so the ranks of their stored edges follow its degree:
        one neither the delta nor the note holds is read from the graph,
        after the noted edges took the endpoints the delta resolves
        (:func:`_repointed`). An endpoint the graph no longer holds (a
        removal re-keyed it to another spelling since the note) is pointed
        at the stored entity of its name's key that the edge's text units
        state (:meth:`_respelled`); the derivation then draws the edge as a
        full build over those units does."""
        noted.relationships = _repointed(noted.relationships, relationships or [])
        for entity in noted.entities:
            self._entities[BaseIndexer.get_suffix(entity)].add(entity.id)
        known = {e.id for e in [*(entities or []), *noted.entities]}
        ends: dict[str, set[str]] = defaultdict(set)
        for rel in noted.relationships:
            for end in (rel.source_id, rel.target_id):
                if end not in known:
                    ends[BaseIndexer.get_suffix(rel)].add(end)
        for suffix, ids in sorted(ends.items()):
            stored = self._m.graph_indexer.read_entities(sorted(ids), suffix=suffix)
            gone = ids - {e.id for e in stored}
            if gone:
                respelled, moved = self._respelled(
                    suffix, gone, noted.relationships, known | ids
                )
                stored += respelled
                noted.relationships = _with_endpoints(noted.relationships, moved)
            noted.entities.extend(
                self._m._with_full_descriptions(
                    stored, self._m.vector_indexer.read_entity_descriptions, suffix
                )
            )
        for item in [*noted.entities, *noted.relationships]:
            suffix = BaseIndexer.get_suffix(item)
            self._m._stripped_ids.setdefault(suffix, set()).add(item.id)
        delta: dict[str, Sequence[Any] | None] = {
            "entities": entities,
            "relationships": relationships,
            "claims": claims,
            "communities": communities,
            "community_reports": community_reports,
        }
        for kind in _KINDS:
            group = getattr(noted, kind)
            self._joined.update(BaseIndexer.get_suffix(item) for item in group)
            stated = {item.id for item in delta[kind] or []}
            self._retried[kind].update(
                item.id for item in group if item.id not in stated
            )
        return (
            _join(entities, noted.entities, _merged_entity),
            _join(relationships, noted.relationships, _merged_relationship),
            _join(claims, noted.claims, _merged_claim),
            _join(communities, noted.communities, _delta_wins),
            _join(community_reports, noted.community_reports, _delta_wins),
        )

    def defer(self, results: Mapping[str, IndexingStats]) -> None:
        """Take out of the commit's ``results`` the retried items (written
        only again, see :meth:`join`) the store refused again for their
        content, and keep them for :meth:`note`, which counts the refusal
        toward their budget. The failure-rate gates then rate the commit's
        own writes (see the module docstring); the cleanup that spares the
        ids a failed write touches still spares them (:meth:`deferred`)."""
        for key, stats in results.items():
            kind = RESULT_KINDS.get(key)
            if kind is None or not stats or not stats.rejected_ids:
                continue
            refused = set(stats.rejected_ids) & self._retried.get(kind, set())
            if not refused:
                continue
            taken = [i for i in stats.failed_ids if i in refused]
            stats.failed_ids = [i for i in stats.failed_ids if i not in refused]
            stats.rejected_ids = [i for i in stats.rejected_ids if i not in refused]
            stats.failed_items -= len(taken)
            stats.total_items = max(0, stats.total_items - len(taken))
            kept = self._deferred.setdefault(key, IndexingStats())
            kept.add_error("refused again", len(taken), ids=taken, context="Noted item")
            kept.rejected_ids.extend(taken)
            logger.warning(
                "The stores refused again the write of %d noted %s (%s), as "
                "an earlier run's; rated apart from this run's writes, and "
                "given up after indexing.max_document_failures runs",
                len(set(taken)),
                kind,
                first_names(sorted(set(taken))),
            )

    def deferred(self) -> dict[str, IndexingStats]:
        """The failures :meth:`defer` took out of the results, by result
        key."""
        return dict(self._deferred)

    def _respelled(
        self,
        suffix: str,
        gone: set[str],
        noted: Sequence[Relationship],
        known: Collection[str],
    ) -> tuple[list[Entity], dict[str, tuple[str, str | None]]]:
        """The stored entities the ``gone`` endpoints of the ``noted`` edges
        now are, and ``{gone id: (stored id, name)}``: of the stored entities
        whose ``compact_name_key`` is the endpoint name's and that cite one
        of its edges' text units, the one sharing the most (then the first
        id). A full build over those units gives the endpoint an entity
        citing them (every endpoint cites its edges' units), so one citing
        none is another entity of the key (a spelling of another type), not
        the endpoint. An endpoint with none keeps its id; no pipeline run is
        known to reach that case, which breaks the same invariant (every
        endpoint cites its edges' units). Those ``known`` are not returned
        (the delta holds them)."""
        named: dict[str, str] = {}
        units: dict[str, set[str]] = defaultdict(set)
        for rel in noted:
            for end, name in (
                (rel.source_id, rel.source_name),
                (rel.target_id, rel.target_name),
            ):
                if end in gone and name:
                    named.setdefault(end, compact_name_key(name))
                    units[end].update(rel.text_unit_ids or [])
        keys = sorted(set(named.values()))
        if not keys:
            return [], {}
        graph = self._m.graph_indexer
        ids = graph.find_entity_ids_by_name_key(keys, suffix)
        if ids is None:
            ids = [
                i
                for i, name in graph.read_entity_names(suffix)
                if compact_name_key(name) in keys
            ]
        candidates = graph.read_entities(sorted(set(ids)), suffix=suffix) if ids else []
        moved: dict[str, tuple[str, str | None]] = {}
        chosen: dict[str, Entity] = {}
        for end, key in sorted(named.items()):
            shared = {
                e.id: len(units[end] & set(e.text_unit_ids or []))
                for e in candidates
                if compact_name_key(e.name) == key
            }
            spelled = [e for e in candidates if shared.get(e.id)]
            if not spelled:
                continue
            best = min(spelled, key=lambda e: (-shared[e.id], e.id))
            moved[end] = (best.id, best.name)
            chosen[best.id] = best
        return [e for i, e in sorted(chosen.items()) if i not in known], moved

    def note(
        self,
        results: Mapping[str, IndexingStats],
        written: Iterable[Any],
        *,
        recorded: bool = True,
        run_units: Collection[str],
    ) -> set[str]:
        """Note, per suffix, the ``written`` items whose write failed
        (:func:`failed_writes`), and delete the notes this run read with
        nothing left to note. Returns the result keys whose failures are
        noted: a failed id no written item of its kind has is not, and a
        note that cannot be written covers nothing (the caller then records
        the documents owning the items' text units FAILED, as before notes).
        ``recorded``: whether the commit records its documents (under the
        failure rate), which the warning says; a commit that does not notes
        no failure naming no item (a raised write), which its documents'
        next indexing writes again, beyond the items of that kind the notes
        it read hold (noted again as read) and the written ones citing none
        of ``run_units`` (the text units of the run's documents): those the
        next run does not derive again."""
        failed: dict[str, dict[str, dict[str, Any]]] = defaultdict(
            lambda: defaultdict(dict)
        )
        covered: set[str] = set()
        raised: set[str] = set()
        written = list(written)
        results = self._with_deferred(results)
        refused = {
            (RESULT_KINDS[key], item_id)
            for key, stats in results.items()
            if key in RESULT_KINDS and stats
            for item_id in stats.rejected_ids
        }
        if not recorded:
            # A failure naming no item (a raised write) stands for every
            # item of its kind the commit wrote. Its documents are not
            # recorded, so the next run indexes them again and writes what
            # they state; noted, the items as this run merged them would
            # join that delta and could displace what it extracts (only
            # those citing no unit of the run are noted, below). The
            # documents outside the run owning such an item are recorded
            # FAILED too (``IncrementalIndexer.record``).
            raised = {
                RESULT_KINDS[key]
                for key, stats in results.items()
                if key in RESULT_KINDS and stats and stats.unattributed_failures
            }
            results = {
                key: stats
                for key, stats in results.items()
                if not stats or not stats.unattributed_failures
            }
        for key, items in failed_writes(results, written).items():
            for item in items:
                failed[BaseIndexer.get_suffix(item)][RESULT_KINDS[key]][item.id] = item
            covered.add(key)
        # The items of a raised kind in the notes this run read stay noted,
        # as read: a note is deleted only once its items are written or
        # noted again. So do the written ones citing no text unit of the
        # run (an endpoint of a noted edge, read from the graph with the
        # rank the edge gives it): only an item citing one is derived again
        # by the next run, which indexes the run's documents again. The
        # others may be stated by no document it indexes, and the fallback
        # recording their documents FAILED comes after this note step (a
        # run ending in between lost them).
        for suffix, kinds in self._items.items():
            for kind in sorted(raised & kinds.keys()):
                for item_id, item in kinds[kind].items():
                    failed[suffix][kind].setdefault(item_id, item)
        if raised:
            units = set(run_units)
            for item in written:
                of = _kind_of(item)
                if of is None or of not in raised:
                    continue
                if units.isdisjoint(item.text_unit_ids or []):
                    failed[BaseIndexer.get_suffix(item)][of].setdefault(item.id, item)
        given_up = self._give_up(failed, refused)
        try:
            for suffix in sorted(failed):
                note: dict[str, list[dict[str, Any]]] = {
                    kind: [_dump(item) for item in group.values()]
                    for kind, group in failed[suffix].items()
                    if group
                }
                counts = self._counts(suffix, failed[suffix], refused)
                if counts:
                    note[_REFUSALS] = counts
                if not any(note.get(kind) for kind in _KINDS):
                    continue
                self._write(suffix, note)
                self._delete_parts(suffix)
                logger.warning(
                    "%d item writes of '%s' failed; noted for the next run, "
                    "which writes them again (%s)",
                    sum(len(group) for group in failed[suffix].values()),
                    suffix,
                    (
                        "their documents stay indexed"
                        if recorded
                        else "this run's documents are not recorded and are "
                        "indexed again"
                    ),
                )
        except NamespaceLeaseError:
            raise
        except Exception as e:  # noqa: BLE001 - their documents are retried
            log_error(
                logger,
                logging.ERROR,
                "Noting the failed item writes failed: %s",
                error=e,
            )
            return set()
        left = {
            suffix
            for suffix, kinds in failed.items()
            if any(group for group in kinds.values())
        }
        for suffix in sorted(self._read - left):
            self._m._delete_note(PENDING_WRITES, suffix)
            self._delete_parts(suffix)
        # Counted on the manager (IndexingManager.pending_writes).
        self._m.pending_writes += sum(
            len(group) for suffix in left for group in failed[suffix].values()
        )
        self._m.writes_given_up += given_up
        self._read.clear()
        self._items.clear()
        self._refusals.clear()
        self._deferred.clear()
        return covered

    def _with_deferred(
        self, results: Mapping[str, IndexingStats]
    ) -> dict[str, IndexingStats]:
        """``results`` with the failures :meth:`defer` took out of them."""
        if not self._deferred:
            return dict(results)
        merged = dict(results)
        for key, kept in self._deferred.items():
            stats = IndexingStats()
            if merged.get(key):
                stats.merge(merged[key])
            stats.merge(kept)
            merged[key] = stats
        return merged

    def _refusal_count(self, suffix: str, kind: str, item_id: str) -> int:
        return self._refusals.get(suffix, {}).get((kind, item_id), 0)

    def _counts(
        self,
        suffix: str,
        kinds: Mapping[str, Mapping[str, Any]],
        refused: Collection[tuple[str, str]],
    ) -> list[dict[str, Any]]:
        """The refusal counts of the items noted for ``suffix``: one more
        than read for an item the store refused this run, as read for one
        that failed otherwise (an outage counts for none)."""
        counts = []
        for kind, group in sorted(kinds.items()):
            for item_id in sorted(group):
                count = self._refusal_count(suffix, kind, item_id) + (
                    (kind, item_id) in refused
                )
                if count:
                    counts.append({"kind": kind, "id": item_id, "count": count})
        return counts

    def _give_up(
        self,
        failed: dict[str, dict[str, dict[str, Any]]],
        refused: Collection[tuple[str, str]],
    ) -> int:
        """Drop from ``failed`` the items the store has refused
        ``indexing.max_document_failures`` consecutive runs, each named in a
        WARNING; returns how many."""
        budget = self._m.config.indexing.max_document_failures
        dropped = 0
        for suffix, kinds in sorted(failed.items()):
            for kind, group in sorted(kinds.items()):
                for item_id in sorted(group):
                    if (kind, item_id) not in refused:
                        continue
                    count = self._refusal_count(suffix, kind, item_id) + 1
                    if count < budget:
                        continue
                    group.pop(item_id)
                    dropped += 1
                    # The id, not the name: a name is corpus text.
                    logger.warning(
                        "Giving up the write of the %s item '%s' of '%s': the "
                        "stores refused it %d consecutive runs "
                        "(indexing.max_document_failures). The stores lack it "
                        "until a document it cites changes, or a reset; a "
                        "run's DEBUG log names the store's error",
                        kind,
                        item_id,
                        suffix,
                        count,
                    )
        return dropped
