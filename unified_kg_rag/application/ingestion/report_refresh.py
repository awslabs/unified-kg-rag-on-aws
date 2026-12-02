# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""An incremental run's community reports written again after a removal.

A removal keeps a community whose text units are not all removed, and its
report, which was written from the removed text too and may still state it
(``IndexBuildRecord.outdated_reports``). The rule is the summary tree's
(docs/design/retrieval-hipporag-raptor.md, "Incremental runs"): a summary
paraphrases what it covers, so one citing a removed text unit is not kept as
it is but made again from what remains, and every summary above it too. A
report's text units are its members' (a parent's hold its children's), so
the removal's search for the reports citing a removed unit finds the
community's whole chain up to its root; each is written again here.

Its community is kept as clustered (an incremental run clusters only its
delta), so the report is made from the community's members as the stores
now hold them, as a full build's detector reads them: the stored entities
whose level-0 communities (``Entity.community_ids``) lie under it, their
descriptions as the commit derived them, the relationships among them, the
claims about them, and their degrees over every stored edge (the order a
report packs its members in, and its rank). Its level-0 communities are
read down the stored hierarchy, through each child's report or, for a child
stored without one (a seed-only community, one whose report failed or was
emptied), its graph-store vertex: a report is what a parent's roll-up
reads, not what makes a child a member (MS GraphRAG's parent context takes
a child without a report by its members). A child with neither was deleted
by a removal (none of its text units is left): it holds no member, and the
report written again no longer lists it. A parent's roll-up reads its
children's stored reports beside those written again with it. The answer is
kept in the extraction store by its input, as a full build's: a report whose
input did not change (its removed text named no member) takes the stored
answer, and a later full build reuses a new one.

The graph store's vertex of each such community is written again from the
members read, whatever its report's outcome, and so is that of a community
the removal kept citing a removed text unit with no outdated report (a
seed-only one, one whose report failed or was emptied: no model call); a
community with no member left loses its vertex.

One model call per report at most, under the run's budget
(``processing.max_run_*``). A community none of whose members remains, or
only seed-graph members, has no report in a full build: its report is
deleted. A report the run cannot write again (the model failed, the stores
could not be read, or one below it got no report this run and it rolls its
children up) stays flagged outdated and listed in the build record, and the
next run tries again. One the stores cannot tell how to write again (a
backend that cannot read reports by id, find what text units state, or read
a community below it stored without a report) stays outdated until
``indexing.reset: true`` (``RefreshedReports.reset_only``), and the build
record says so (``IndexBuildRecord.reset_only_reports``).
"""

from __future__ import annotations

import logging
from collections.abc import Collection, Mapping
from typing import TYPE_CHECKING, Any, NamedTuple

import networkx as nx

from unified_kg_rag.adapters.ingestion.community_detector import (
    CommunityDetector,
    ReportRecords,
)
from unified_kg_rag.adapters.providers import Providers
from unified_kg_rag.domain.ingestion.community_clustering import (
    community_label,
    community_name,
)
from unified_kg_rag.domain.ingestion.community_hierarchy import (
    community_report_id,
    keep_stored_lineage,
)
from unified_kg_rag.domain.ingestion.graph_builder import (
    GraphBuilder,
    edge_relationships,
)
from unified_kg_rag.domain.ingestion.seed_graph import seed_only
from unified_kg_rag.domain.models import (
    Claim,
    Community,
    CommunityReport,
    Constants,
    Entity,
    TextUnit,
)
from unified_kg_rag.domain.retrieval import source_fields
from unified_kg_rag.ports.indexer import (
    IndexingStats,
    stored_unit_attributes,
)
from unified_kg_rag.shared import NamespaceLeaseError, get_logger
from unified_kg_rag.shared.logging import log_error

if TYPE_CHECKING:
    from unified_kg_rag.application.storage.indexing_manager import IndexingManager

logger = get_logger(__name__)

# What a failed removal of communities with no member left keeps
# (``_rewrite_vertices``): their reports lead the next run back to them. A
# query still reads such a report, flagged, and its text states the removed
# documents' members, until a later run's removal succeeds.
_KEPT_EMPTIED = (
    "their vertices are kept, and their reports stay flagged outdated for "
    "the next run: until then a query still reads them, with the flag, and "
    "their text states the removed documents"
)


class RefreshedReports(NamedTuple):
    """What a refresh did with the outdated reports it was given."""

    # Written again from their community's current members.
    written: set[str]
    # Deleted: their community has no document-backed member left, or
    # the report is no longer stored.
    deleted: set[str]
    # Left outdated: not written again (see the module docstring).
    kept: set[str]
    # The store writes (``IndexingStats`` by write).
    results: dict[str, IndexingStats]
    # Of ``kept``, those the stores cannot tell how to write again (a
    # backend without the read the refresh needs): no later incremental run
    # writes them, only ``indexing.reset: true``.
    reset_only: set[str]


class _Hierarchy(NamedTuple):
    # The stored reports read, by community id: the outdated ones and every
    # report below them.
    reports: dict[str, CommunityReport]
    # The outdated reports' communities with their level-0 communities;
    # one with a community below it the graph store cannot read is absent.
    leaves: dict[str, set[str]]
    # The communities below them stored neither with a report nor as a
    # graph vertex: deleted by a removal.
    deleted: set[str]


class ReportRefresh:
    """Writes outdated community reports again (see the module docstring),
    for the indexing stage of an incremental run.

    ``records`` keeps the report answers by their input (the extraction
    store). The detector, which builds the report chain, is made on first
    use: most runs remove nothing a report cites.
    """

    def __init__(
        self,
        manager: IndexingManager,
        providers: Providers,
        records: ReportRecords | None = None,
    ) -> None:
        self._manager = manager
        self._providers = providers
        self._records = records
        self._detector: CommunityDetector | None = None

    def _report_detector(self) -> CommunityDetector:
        if self._detector is None:
            self._detector = CommunityDetector(
                self._manager.config, show_progress=False, providers=self._providers
            )
        return self._detector

    def __call__(
        self,
        suffix: str,
        report_ids: Collection[str],
        candidates: Collection[str] = (),
        communities: Collection[str] = (),
    ) -> RefreshedReports:
        """Write the stored reports ``report_ids`` of ``suffix`` again.

        ``candidates``: stored entities that may be a member and cite no
        text unit of its report (a removal stripped them of their units the
        report cites), looked at beside those citing one. ``communities``:
        stored communities without an outdated report that cite a removed
        text unit (a seed-only one, one whose report failed or was
        emptied), whose graph vertices are written again from their current
        members as the reports' are (deleted when none is left).
        """
        ids = set(report_ids)
        if not ids and not communities:
            return RefreshedReports(set(), set(), set(), {}, set())
        try:
            return self._refresh(suffix, ids, set(candidates), set(communities))
        except NamespaceLeaseError:
            raise
        except Exception as e:  # noqa: BLE001 - left outdated, retried next run
            log_error(
                logger,
                logging.WARNING,
                "Writing %d outdated community reports of '%s' again failed (%s): "
                "they stay flagged outdated and the next run tries again",
                len(ids),
                suffix,
                error=e,
            )
            return RefreshedReports(set(), set(), ids, {}, set())

    def _refresh(
        self, suffix: str, ids: set[str], candidates: set[str], stale: set[str]
    ) -> RefreshedReports:
        manager = self._manager
        vector = manager.vector_indexer
        stored = vector.read_community_reports(sorted(ids), suffix) if ids else []
        if stored is None:
            logger.warning(
                "The vector store cannot read community reports by id: %d "
                "outdated reports of '%s' stay outdated until indexing.reset: "
                "true writes them again",
                len(ids),
                suffix,
            )
            return RefreshedReports(set(), set(), ids, {}, set(ids))
        outdated = {r.community_id: r for r in stored}
        gone = ids - {r.id for r in stored}
        reportless = self._reportless(suffix, stale - outdated.keys())
        hierarchy = self._hierarchy(
            suffix,
            {
                **{c: list(v.children) for c, v in reportless.items()},
                **{c: list(r.child_community_ids) for c, r in outdated.items()},
            },
            outdated,
        )
        unread = {outdated[c].id for c in outdated if c not in hierarchy.leaves}
        if unread:
            logger.warning(
                "%d outdated community reports of '%s' have a community below "
                "them stored without a report that the graph store cannot read: "
                "they stay outdated until indexing.reset: true writes them again",
                len(unread),
                suffix,
            )
        read = self._members(
            suffix,
            {
                u
                for community_id in hierarchy.leaves
                for u in (
                    outdated[community_id].text_unit_ids
                    if community_id in outdated
                    else reportless[community_id].text_unit_ids
                )
                or ()
            },
            hierarchy,
            candidates,
        )
        if read is None:
            logger.warning(
                "The graph store cannot find what text units state: %d outdated "
                "community reports of '%s' stay outdated until indexing.reset: "
                "true writes them again",
                len(ids),
                suffix,
            )
            return RefreshedReports(set(), set(), ids, {}, set(ids))
        members, graph = read
        current: dict[str, tuple[list[str], list[str]]] = {}
        for community_id, leaves in sorted(hierarchy.leaves.items()):
            entity_ids = sorted(
                e.id for e in members if set(e.community_ids or ()) & leaves
            )
            units = sorted(
                {
                    u
                    for e in members
                    if e.id in entity_ids
                    for u in e.text_unit_ids or ()
                }
            )
            current[community_id] = (entity_ids, units)
        # Deleted: no member is left. Before any place is read: a parent
        # written again here no longer lists them as its children.
        empty = {c for c, (entity_ids, _) in current.items() if not entity_ids}
        hierarchy = hierarchy._replace(deleted=hierarchy.deleted | empty)
        communities: list[Community] = []
        # Written as vertices only: no report (a full build writes none).
        vertices: list[Community] = []
        emptied: set[str] = set()
        for community_id, (entity_ids, units) in current.items():
            report = outdated.get(community_id)
            place = (
                _place_of_report(report, hierarchy)
                if report is not None
                else _place_of_vertex(reportless[community_id], hierarchy)
            )
            if report is not None and entity_ids and not seed_only(units):
                communities.append(
                    self._community(
                        suffix, community_id, place, entity_ids, units, graph
                    )
                )
                continue
            if report is not None:
                emptied.add(report.id)
            if entity_ids:
                vertices.append(
                    self._community(
                        suffix, community_id, place, entity_ids, units, graph
                    )
                )
        results: dict[str, IndexingStats] = {}
        # The vertices first: the stored report is what leads a run killed
        # in between to its community (the outdated-report note names the
        # report, and a report no longer stored reads as deleted). So the
        # report of a community whose prune or vertex delete failed is kept,
        # flagged: the next run finds it empty again and retries.
        if vertices or empty:
            kept = self._rewrite_vertices(suffix, vertices, empty, graph, results)
            emptied -= {outdated[c].id for c in kept if c in outdated}
        if emptied:
            # A full build has no report for such a community.
            results[f"vector_emptied_reports_{suffix}"] = vector.delete_by_id(
                sorted(emptied),
                manager.config.indexing.opensearch.community_reports_index_prefix,
                suffix,
            )
            emptied -= set(results[f"vector_emptied_reports_{suffix}"].failed_ids)
        written = self._write(suffix, communities, hierarchy, outdated, graph, results)
        return RefreshedReports(
            written,
            emptied | gone,
            ids - written - emptied - gone,
            results,
            unread,
        )

    def _reportless(self, suffix: str, ids: set[str]) -> dict[str, Community]:
        """The stored graph vertices of the communities ``ids`` (stored
        without an outdated report), by id; none when the graph store
        cannot read them, which leaves them as stored."""
        if not ids:
            return {}
        read = self._manager.graph_indexer.read_communities(sorted(ids), suffix=suffix)
        if read is None:
            logger.warning(
                "The graph store cannot read community vertices: %d communities "
                "of '%s' stored without a report keep the removed text units in "
                "their graph vertices until indexing.reset: true writes them "
                "again",
                len(ids),
                suffix,
            )
            return {}
        return {c.id: c for c in read}

    def _hierarchy(
        self,
        suffix: str,
        roots: Mapping[str, list[str]],
        outdated: Mapping[str, CommunityReport],
    ) -> _Hierarchy:
        """The stored hierarchy below the communities ``roots`` (by id,
        their children: the ``outdated`` reports' and the communities'
        without one), read level by level: each child's children are its
        stored report's (``child_community_ids``) or, stored without a
        report, its graph vertex's; and the level-0 communities of each
        root."""
        vector = self._manager.vector_indexer
        graph_store = self._manager.graph_indexer
        reports: dict[str, CommunityReport] = dict(outdated)
        children: dict[str, list[str]] = {c: list(r) for c, r in roots.items()}
        deleted: set[str] = set()
        # Stored without a report, and the graph store cannot tell.
        unknown: set[str] = set()
        pending = {c for below in children.values() for c in below}
        while wanted := sorted(pending - children.keys() - unknown):
            read = vector.read_community_reports(
                [community_report_id(c) for c in wanted], suffix
            )
            found = {r.community_id: r for r in read or []}
            reports.update(found)
            children.update((c, list(r.child_community_ids)) for c, r in found.items())
            reportless = [c for c in wanted if c not in found]
            vertices = (
                graph_store.read_community_children(reportless, suffix=suffix)
                if reportless
                else {}
            )
            if vertices is None:
                unknown.update(reportless)
                vertices = {}
            children.update(vertices)
            # Neither a report nor a vertex: a removal deleted it, with every
            # community below it (their text units are its own), and its id
            # from its members' community_ids. A level-0 id no member names.
            gone = [c for c in reportless if c not in vertices and c not in unknown]
            deleted.update(gone)
            children.update((c, []) for c in gone)
            pending = {c for w in wanted for c in children.get(w, ())}

        leaves: dict[str, set[str] | None] = {}

        def below(community_id: str) -> set[str] | None:
            # Iterative post-order: a chain of splits can be deep.
            stack = [community_id]
            while stack:
                current = stack[-1]
                if current in leaves:
                    stack.pop()
                    continue
                if current in unknown:
                    leaves[current] = None
                    stack.pop()
                    continue
                under = [c for c in children[current] if c not in leaves]
                if under:
                    stack.extend(under)
                    continue
                stack.pop()
                if not children[current]:
                    leaves[current] = {current}
                    continue
                parts = [leaves[c] for c in children[current]]
                leaves[current] = (
                    None
                    if any(part is None for part in parts)
                    else set().union(*(p for p in parts if p is not None))
                )
            return leaves[community_id]

        known = {c: under for c in roots if (under := below(c)) is not None}
        return _Hierarchy(reports, known, deleted)

    def _members(
        self,
        suffix: str,
        units: Collection[str],
        hierarchy: _Hierarchy,
        candidates: set[str],
    ) -> tuple[list[Entity], nx.Graph] | None:
        """The stored members of the communities of ``hierarchy`` (of the
        entities citing one of their text ``units``, and ``candidates``,
        those in one of their level-0 communities), and the graph their
        reports read: those entities, their stored edges, the entities at
        the other ends and, when claim extraction is on, the claims about
        them. ``None`` when the graph store cannot find what text units
        state."""
        manager = self._manager
        graph_store = manager.graph_indexer
        citing = (
            graph_store.find_ids_citing(sorted(units), suffix=suffix) if units else {}
        )
        if citing is None:
            return None
        wanted = sorted(set(citing) | candidates)
        entities = graph_store.read_entities(wanted, suffix=suffix) if wanted else []
        leaves = set().union(*hierarchy.leaves.values()) if hierarchy.leaves else set()
        members = [e for e in entities if set(e.community_ids or ()) & leaves]
        member_ids = sorted(e.id for e in members)
        incident = (
            graph_store.find_incident_relationship_ids(member_ids, suffix=suffix)
            if member_ids
            else []
        )
        relationships = (
            graph_store.read_relationships(sorted(set(incident)), suffix=suffix)
            if incident
            else []
        )
        ends = {r.source_id for r in relationships} | {
            r.target_id for r in relationships
        }
        known = {e.id for e in members}
        others = graph_store.read_entities(sorted(ends - known), suffix=suffix)
        claims: list[Claim] = []
        if manager.config.processing.claim_extraction.enabled and member_ids:
            claim_ids = manager._claims_about(suffix, member_ids)
            if claim_ids:
                claims = manager.vector_indexer.read_claims(claim_ids, suffix)
        nodes = [_in_suffix(e, suffix) for e in [*members, *others]]
        graph = GraphBuilder(nodes, relationships, claims).build()
        return members, graph

    @staticmethod
    def _community(
        suffix: str,
        community_id: str,
        place: _Place,
        entity_ids: list[str],
        units: list[str],
        graph: nx.Graph,
    ) -> Community:
        """The stored community ``community_id`` at its ``place`` in the
        hierarchy with its current members, as the detector makes one."""
        label = community_label(place.level, community_id)
        members = set(entity_ids)
        relationship_ids = sorted(
            str(rel["id"])
            for _, _, data in graph.subgraph(members).edges(data=True)
            for rel in edge_relationships(data)
            if rel.get("id") is not None
        )
        return Community(
            id=community_id,
            short_id=label,
            name=community_name(place.level, label),
            level=str(place.level),
            parent=place.parent,
            children=place.children,
            entity_ids=entity_ids,
            relationship_ids=relationship_ids,
            text_unit_ids=units,
            size=len(entity_ids),
            attributes={**place.attributes, Constants.INDEX.value: suffix},
        )

    def _rewrite_vertices(
        self,
        suffix: str,
        communities: list[Community],
        empty: set[str],
        graph: nx.Graph,
        results: dict[str, IndexingStats],
    ) -> set[str]:
        """Write the graph store's vertices of ``communities``, which get no
        report (seed-only ones, ones stored without a report), again from
        their current members, and delete those of the ``empty`` ones, none
        of whose members is left (a full build has no such community). The
        ``empty`` ones not removed from their text units and the graph
        store (a write failed): their vertices are kept, and the caller keeps
        their reports flagged, which lead the next run back to them."""
        if communities:
            self._with_attributes(communities, graph)
            self._write_vertices(suffix, communities, results)
        if not empty:
            return set()
        # No text unit names them any more, as a removal prunes those of
        # the communities it deletes (the report, deleted last, leads a run
        # killed before it back here).
        try:
            pruned = self._manager.vector_indexer.prune_text_unit_communities(
                sorted(empty), suffix
            )
        except NamespaceLeaseError:
            raise
        except Exception as e:  # noqa: BLE001 - kept, retried by the next run
            log_error(
                logger,
                logging.WARNING,
                "Removing %d communities of '%s' with no member left from "
                "their text units failed (%s): " + _KEPT_EMPTIED,
                len(empty),
                suffix,
                error=e,
            )
            return set(empty)
        if pruned.total_items or pruned.failed_items:
            results[f"vector_emptied_text_unit_communities_{suffix}"] = pruned
        if pruned.failed_items:
            logger.warning(
                "Removing %d communities of '%s' with no member left from "
                "%d text units failed: %s",
                len(empty),
                suffix,
                pruned.failed_items,
                _KEPT_EMPTIED,
            )
            return set(empty)
        try:
            stats = self._manager.graph_indexer.delete_by_id(
                sorted(empty), suffix=suffix
            )
        except NamespaceLeaseError:
            raise
        except Exception as e:  # noqa: BLE001 - kept, retried by the next run
            log_error(
                logger,
                logging.WARNING,
                "Deleting %d communities of '%s' with no member left from the "
                "graph store failed (%s): " + _KEPT_EMPTIED,
                len(empty),
                suffix,
                error=e,
            )
            return set(empty)
        results[f"graph_emptied_communities_{suffix}"] = stats
        if stats.unattributed_failures:
            # A failure naming no vertex keeps them all.
            return set(empty)
        return set(stats.failed_ids) & empty

    def _with_attributes(self, communities: list[Community], graph: nx.Graph) -> None:
        """Set the detector's attributes of each of ``communities`` (size,
        density, member names) from its members in ``graph``, as a full
        build's detector writes them on the graph store's vertex."""
        detector = self._report_detector().report_on(graph)
        for community in communities:
            community.attributes = {
                **(community.attributes or {}),
                **detector.community_attributes(
                    community.entity_ids or [], community.relationship_ids or []
                ),
            }

    def _write(
        self,
        suffix: str,
        communities: list[Community],
        hierarchy: _Hierarchy,
        outdated: Mapping[str, CommunityReport],
        graph: nx.Graph,
        results: dict[str, IndexingStats],
    ) -> set[str]:
        """Generate and write the reports of ``communities``; the ids
        written."""
        if not communities:
            return set()
        vector = self._manager.vector_indexer
        units = sorted({u for c in communities for u in c.text_unit_ids or ()})
        attributes = stored_unit_attributes(vector, units, suffix)
        text_units = [
            TextUnit(
                id=unit_id,
                text="",
                document_ids=source_fields.document_ids({"attributes": stored}),
                attributes=stored,
            )
            for unit_id, stored in sorted((attributes or {}).items())
        ]
        # As a full build's detector makes it: the graph store's vertex is
        # written again with the members it now has.
        self._with_attributes(communities, graph)
        detector = self._report_detector().report_on(graph)
        # A parent rolls up its children's current reports: those written
        # again beside it, and the stored ones that are not outdated (an
        # outdated one may state the removed text, an emptied one is gone).
        current = {
            community_id: report
            for community_id, report in hierarchy.reports.items()
            if community_id not in outdated
        }
        rollup = (
            self._manager.config.graph.community_detection.report_generation.enable_sub_community_rollup
        )
        reports: list[CommunityReport] = []
        failed: set[str] = set()
        waiting: set[str] = set()
        # Level by level, the finest first, as the detector rolls up: a
        # parent whose child got no report this run would roll up without
        # it and, written, never be asked again once the child is (the next
        # run writes only what stays flagged). It waits, flagged, as a
        # summary over a failed one is rebuilt (the summary tree's rule).
        for level in sorted({_level(c) for c in communities}):
            ready = []
            for community in communities:
                if _level(community) != level:
                    continue
                if rollup and (failed | waiting) & set(community.children or ()):
                    waiting.add(community.id)
                else:
                    ready.append(community)
            if not ready:
                continue
            made, none = detector.generate_reports(
                ready, text_units=text_units, records=self._records, sub_reports=current
            )
            reports += made
            failed |= set(none)
            current.update((r.community_id, r) for r in made)
        if failed:
            logger.warning(
                "%d of %d outdated community reports of '%s' got no report "
                "from the model: they stay outdated and the next run tries "
                "again",
                len(failed),
                len(communities),
                suffix,
            )
        if waiting:
            logger.warning(
                "%d outdated community reports of '%s' roll up a report that "
                "failed: they stay outdated and the next run writes them "
                "with it",
                len(waiting),
                suffix,
            )
        for report in reports:
            # The community keeps its place in the hierarchy.
            kept = outdated[report.community_id]
            report.level = kept.level
            report.depth = kept.depth
            report.min_cut_depth = kept.min_cut_depth
            report.parent_community_id = kept.parent_community_id
            report.child_community_ids = _children(kept, hierarchy)
            if attributes is None:
                # The store cannot read its text units' attributes: the
                # report keeps the documents and filters stored with it,
                # not none (which every attribute filter would exclude).
                keep_stored_lineage(report, kept)
        self._write_vertices(suffix, communities, results)
        if not reports:
            return set()
        stats = vector.upsert_community_reports(reports)
        results[f"vector_refreshed_reports_{suffix}"] = stats
        written = {r.id for r in reports} - set(stats.failed_ids)
        if stats.failed_items and not stats.failed_ids:
            # A write that failed without naming its items wrote none.
            written = set()
        logger.info(
            "Wrote %d outdated community reports of '%s' again from their "
            "communities' current members",
            len(written),
            suffix,
        )
        return written

    def _write_vertices(
        self,
        suffix: str,
        communities: list[Community],
        results: dict[str, IndexingStats],
    ) -> None:
        """Write the graph store's vertices of ``communities`` again from
        their current members (text units, size, member names), whatever
        their reports: membership does not wait for a model answer.
        Best-effort: a failed write leaves the vertex as the last full
        build wrote it, which only a removal's search reads, by live text
        units."""
        try:
            stats = self._manager.graph_indexer.upsert_communities(communities)
        except NamespaceLeaseError:
            raise
        except Exception as e:  # noqa: BLE001 - the reports still count
            log_error(
                logger,
                logging.WARNING,
                "Writing %d refreshed communities of '%s' to the graph store "
                "failed (%s): their vertices keep the removed text units",
                len(communities),
                suffix,
                error=e,
            )
            return
        results[f"graph_refreshed_communities_{suffix}"] = stats


def _children(report: CommunityReport, hierarchy: _Hierarchy) -> list[str]:
    """The children of ``report``'s community that are still stored."""
    return [c for c in report.child_community_ids if c not in hierarchy.deleted]


class _Place(NamedTuple):
    """A stored community's place in the hierarchy, which a refresh keeps."""

    level: int
    parent: str
    # Its children still stored.
    children: list[str]
    # The stored attributes its vertex keeps (the detector's are set anew).
    attributes: dict[str, Any]


def _place_of_report(report: CommunityReport, hierarchy: _Hierarchy) -> _Place:
    """The place of the community of the stored ``report``."""
    return _Place(
        report.level or 0,
        report.parent_community_id or "",
        _children(report, hierarchy),
        {},
    )


def _place_of_vertex(vertex: Community, hierarchy: _Hierarchy) -> _Place:
    """The place of a community stored without an outdated report, as its
    graph ``vertex`` holds it."""
    return _Place(
        _level(vertex),
        vertex.parent,
        [c for c in vertex.children if c not in hierarchy.deleted],
        dict(vertex.attributes or {}),
    )


def _level(community: Community) -> int:
    """The community's level, as the detector orders its roll-up."""
    try:
        return int(community.level)
    except (TypeError, ValueError):
        return 0


def _in_suffix(entity: Entity, suffix: str) -> Entity:
    """A copy of ``entity`` tagged with the index ``suffix`` it was read
    from (the reports' suffix)."""
    return entity.model_copy(
        update={
            "attributes": {**(entity.attributes or {}), Constants.INDEX.value: suffix}
        }
    )
