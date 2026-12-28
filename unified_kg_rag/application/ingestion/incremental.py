# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Incremental-indexing orchestrator.

Ties together the M2 pieces around a :class:`DocStatusPort`:

1. detect the corpus delta (new / changed / unchanged / deleted),
2. write ahead: record every new and changed document PENDING, with a
   content hash no document has and the union of its stored and planned
   text units, before any store write (:meth:`IncrementalIndexer.write_ahead`),
3. for deleted (and changed) documents, remove what their text units stated
   from the live stores, found there by the text units every artifact cites
   (``IndexingManager.remove_text_units``),
4. upsert the freshly extracted delta artifacts (idempotent),
5. commit: replace the PENDING records with the new content hashes and
   text units.

A run interrupted anywhere after step 2 leaves PENDING records: the next run
classifies those documents changed (re-extracted, even when their content went
back to the indexed version) or, when they are gone, deleted, and removes
everything the interrupted run may have written for them.

Extraction of the delta documents themselves is delegated to the caller (the
existing 12-stage pipeline run on the filtered subset), so this orchestrator
stays storage-focused and is exercised end-to-end with in-memory fakes.
"""

from __future__ import annotations

import logging
from collections import Counter, defaultdict
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, NamedTuple

from unified_kg_rag.application.storage.pending_writes import failed_writes
from unified_kg_rag.domain.ingestion.attempts import (
    FailureCounts,
    closed_attempt,
    earlier_retries,
    failed_record,
    failure_counts,
    opened_attempt,
    same_failure,
    settled_attempts,
    still_excluded,
    still_quarantined,
    unproductive_attempt,
)
from unified_kg_rag.domain.ingestion.cache_keys import (
    changed_settings,
    extraction_settings,
    report_settings_fingerprint,
)
from unified_kg_rag.domain.ingestion.claim_resolver import resolved_claim_id
from unified_kg_rag.domain.ingestion.community_drift import (
    CommunityDrift,
    measure_community_drift,
)
from unified_kg_rag.domain.ingestion.delta_detector import (
    DocumentChanges,
    assign_registry_source,
    detect_delta,
    document_doc_id,
    filter_documents_to_process,
    fingerprint_documents,
    keep_seed_settings_unchanged,
    namespace_was_empty,
    other_local_scopes,
    records_hold_documents,
    registry_scope,
    retired_scope_groups,
    scope_namespace,
    scope_source,
    stored_source_scopes,
)
from unified_kg_rag.domain.ingestion.derivation import with_entity_ids
from unified_kg_rag.domain.ingestion.document_identity import (
    DEFAULT_NAMESPACE,
    RELATIVE_PATH_KEY,
    SOURCE_DIGEST_KEY,
    compute_doc_id,
    config_registry_namespace,
    doc_id_namespace,
    is_local_path_scope,
    is_unparsed,
    keyed_relative_path,
    normalize_source_path,
    normalize_source_scope,
    relative_source_path,
)
from unified_kg_rag.domain.ingestion.merge import merge_claims
from unified_kg_rag.domain.ingestion.schema_annotation import REANNOTATING_DIGEST
from unified_kg_rag.domain.ingestion.seed_graph import (
    SEED_FILTER_KEY,
    is_seed_document,
    is_seed_path,
)
from unified_kg_rag.domain.models import (
    PENDING_CONTENT_HASH,
    Claim,
    Community,
    CommunityReport,
    Config,
    Constants,
    DocStatus,
    DocStatusRecord,
    Document,
    DocumentDelta,
    DocumentLineage,
    Entity,
    ExtractionSettings,
    PipelineContext,
    PipelineStageType,
    Relationship,
    TextUnit,
    settings_changed,
)
from unified_kg_rag.domain.retrieval.source_fields import plain_filter_keys
from unified_kg_rag.domain.retrieval.store_names import index_suffix, resolve_namespace
from unified_kg_rag.ports import DocStatusPort
from unified_kg_rag.ports.indexer import BaseIndexer, VectorIndexer
from unified_kg_rag.shared import (
    ConfigurationError,
    ConfirmationDeclinedError,
    DataProcessingError,
    DocStatusRegistryError,
    DocumentNotFoundError,
    NamespaceLeaseError,
    PipelineStageError,
    get_logger,
)
from unified_kg_rag.shared.exceptions import with_own_text
from unified_kg_rag.shared.logging import log_error
from unified_kg_rag.shared.utils import ERRORS_SHOWN, error_name, first_names
from unified_kg_rag.shared.write_fence import check_write_fence

if TYPE_CHECKING:
    from unified_kg_rag.application.ingestion.report_refresh import ReportRefresh
    from unified_kg_rag.application.storage.indexing_manager import IndexingManager
    from unified_kg_rag.ports.indexer import IndexingStats

logger = get_logger(__name__)

# How many removed documents the deletion audit line names.
_AUDIT_NAMES = 20


def build_document_lineage(
    documents: list[Document],
    text_units: list[TextUnit],
    suffix: str = DEFAULT_NAMESPACE,
) -> list[DocumentLineage]:
    """Each document's text units, keyed by its stable ``doc_id``.

    A text unit belongs to one document (its id derives from the document's
    registry key, see ``assign_registry_source``), and every artifact cites
    the text units it was stated in, so a document's text units are all a
    later run needs to find what it contributed.
    """
    docid_to_stable = {doc.document_id: document_doc_id(doc) for doc in documents}
    units_by_doc: dict[str, list[str]] = defaultdict(list)
    for unit in text_units:
        for document_id in unit.document_ids or []:
            if document_id in docid_to_stable:
                units_by_doc[docid_to_stable[document_id]].append(unit.id)
    return [
        DocumentLineage(
            doc_id=docid_to_stable[doc.document_id],
            suffix=suffix,
            file_path=doc.metadata.get(RELATIVE_PATH_KEY) or doc.file_path,
            text_unit_ids=sorted(set(units_by_doc[docid_to_stable[doc.document_id]])),
            source_digest=doc.metadata.get(SOURCE_DIGEST_KEY),
        )
        for doc in documents
    ]


def artifact_owners(
    lineages: Sequence[DocumentLineage],
    artifacts: Iterable[Any],
) -> dict[str, set[str]]:
    """``{artifact id: doc ids}``: the documents whose text units each
    artifact (any item with ``text_unit_ids``, or a text unit) cites."""
    owner_of_unit = {
        unit_id: lineage.doc_id
        for lineage in lineages
        for unit_id in lineage.text_unit_ids
    }
    owners: dict[str, set[str]] = defaultdict(set)
    for item in artifacts:
        if item.id in owner_of_unit:
            owners[item.id].add(owner_of_unit[item.id])
        for unit_id in getattr(item, "text_unit_ids", None) or []:
            if unit_id in owner_of_unit:
                owners[item.id].add(owner_of_unit[unit_id])
    return owners


# Indexed documents' text units probed in the stores before a delta run writes
# (IncrementalIndexer.check_graph_holds_registry). Stored records are read in
# batches of _PROBE_DOCUMENTS until that many with text units are found.
_PROBE_DOCUMENTS = 20
_PROBE_UNITS = 100
_STORES_LOST = "doc-status registry lists indexed documents of this namespace whose"
_STORES_LOST_ADVICE = (
    "Re-run with indexing.reset: true to rebuild the stores and the "
    "registry, or delete the registry's records of this namespace."
)


class _GraphProbe(NamedTuple):
    """The entities the vector store holds citing a suffix's probed text
    units, by id (``stated``: ``{id: its text_unit_ids}``), those of them the
    graph holds (``held``) and those it lacks that no note names
    (``missing``)."""

    stated: dict[str, list[str]]
    held: set[str]
    missing: set[str]


_EXTRACTION_FAILED = "extraction failed on some text units"
_QUARANTINED_INFO = (
    "quarantined: its processing killed the run {attempts} consecutive runs, "
    "the last one processing it alone (or it produced no text units); skipped "
    "until its content changes (or indexing.max_document_attempts is raised)"
)
_WRITE_FAILED = "writing some of its artifacts to the stores failed"
# Indexed without the claims of some of its units (their claim extraction
# failed for an error of their own): recorded FAILED once, so the next run
# extracts the missing claims again (``_record_processed``).
_CLAIMS_MISSING = (
    "indexed without the claims of some text units, whose claim extraction "
    "failed; the next run extracts them again"
)
# Indexed with the extraction of some of its units and the claims drawn
# from it, but not their gleaning (it failed for an error of their own:
# output cut off or unparseable): recorded FAILED once, like claims, so the
# next run extracts and gleans those units again (``_record_processed``).
_GLEANING_MISSING = (
    "indexed with the ungleaned extraction and its claims of some text "
    "units, whose gleaning failed; the next run extracts and gleans them again"
)
# The text unreleased builds before it wrote for the same record (it read
# the claims as missing), still read as one by the registry's readers
# (_PARTLY_INDEXED, _same_failure). Drop it in 0.5.0: no release wrote it.
_GLEANING_MISSING_BEFORE = (
    "indexed without the gleaning (and claims) of some text units, whose "
    "gleaning failed; the next run extracts and gleans them again"
)
# Each partial record's texts as stored, the current one first.
_STORED_INFOS: dict[str, frozenset[str]] = {
    _CLAIMS_MISSING: frozenset({_CLAIMS_MISSING}),
    _GLEANING_MISSING: frozenset({_GLEANING_MISSING, _GLEANING_MISSING_BEFORE}),
}
# The partial records: the document is indexed, uncounted; neither is a
# failure of the run (recorded_failed_doc_ids).
_PARTLY_INDEXED = frozenset().union(*_STORED_INFOS.values())
_WRITE_AHEAD_INFO = (
    "indexing in progress (write-ahead record); a run that ends with this "
    "record re-extracts the document, or removes its artifacts if it is gone"
)


def _run_units(lineages: Iterable[DocumentLineage]) -> set[str]:
    """The text units the ``lineages`` (the run's documents) list."""
    return {unit for lineage in lineages for unit in lineage.text_unit_ids}


def _remap_ids(ids: list[str] | None, id_remap: dict[str, str]) -> list[str]:
    return list(dict.fromkeys(id_remap.get(i, i) for i in ids or []))


def _remap_claims(
    claims: list[Claim], id_remap_by_suffix: dict[str, dict[str, str]]
) -> list[Claim]:
    """Point claims' subjects/objects at the entity ids the merge kept.

    A claim's id derives from its subject and object entity ids
    (``resolved_claim_id``), so a remapped claim is re-keyed: it then has the
    id the full build gives it and that a stored claim of the same fact has,
    so ``merge_claims`` folds the two instead of storing a duplicate. Delta
    claims that now share an id are merged.
    """
    by_key: dict[tuple[str, str], Claim] = {}
    for claim in claims:
        suffix = BaseIndexer.get_suffix(claim)
        remap = id_remap_by_suffix.get(suffix, {})
        if remap:
            claim = with_entity_ids(claim, remap)
            claim_id = resolved_claim_id(claim)
            if claim_id != claim.id:
                claim = claim.model_copy(
                    update={"id": claim_id, "short_id": claim_id[:8]}
                )
        key = (suffix, claim.id)
        if key in by_key:
            claim = merge_claims([by_key[key]], [claim])[0]
        by_key[key] = claim
    return list(by_key.values())


def _remap_report_findings(
    reports: list[CommunityReport], id_remap_by_suffix: dict[str, dict[str, str]]
) -> list[CommunityReport]:
    """Point the record ids the reports' findings cite at the ids the
    cross-run merge kept."""
    remapped = []
    for report in reports:
        remap = id_remap_by_suffix.get(BaseIndexer.get_suffix(report), {})
        if remap and report.findings:
            report = report.model_copy(
                update={
                    "findings": [
                        finding.model_copy(
                            update={
                                "entity_ids": _remap_ids(finding.entity_ids, remap),
                                "relationship_ids": _remap_ids(
                                    finding.relationship_ids, remap
                                ),
                            }
                        )
                        for finding in report.findings
                    ]
                }
            )
        remapped.append(report)
    return remapped


def _remap_references(
    communities: list[Community] | None,
    claims: list[Claim] | None,
    id_remap_by_suffix: dict[str, dict[str, str]],
    community_reports: list[CommunityReport] | None = None,
) -> tuple[list[Community] | None, list[Claim] | None, list[CommunityReport] | None]:
    """Point communities' members, claims' subjects/objects and the records
    community reports' findings cite at the ids the cross-run merge kept, so
    none references an id that is never written."""
    if not id_remap_by_suffix:
        return communities, claims, community_reports
    if community_reports is not None:
        community_reports = _remap_report_findings(
            community_reports, id_remap_by_suffix
        )
    remapped_communities = None
    if communities is not None:
        remapped_communities = []
        for community in communities:
            remap = id_remap_by_suffix.get(BaseIndexer.get_suffix(community), {})
            remapped_communities.append(
                community.model_copy(
                    update={
                        "entity_ids": _remap_ids(community.entity_ids, remap),
                        "relationship_ids": _remap_ids(
                            community.relationship_ids, remap
                        ),
                    }
                )
                if remap
                else community
            )
    if claims is None:
        return remapped_communities, None, community_reports
    return (
        remapped_communities,
        _remap_claims(claims, id_remap_by_suffix),
        community_reports,
    )


class IncrementalIndexer:
    """Orchestrates an incremental indexing run against a document registry."""

    def __init__(
        self,
        doc_status: DocStatusPort,
        indexing_manager: IndexingManager,
        suffix: str = DEFAULT_NAMESPACE,
        scope: str | None = None,
        extraction_fingerprint: str | None = None,
        extraction_settings: ExtractionSettings | None = None,
        written_by: str | None = None,
        report_settings_fingerprint: str | None = None,
    ) -> None:
        self.doc_status = doc_status
        self.indexing_manager = indexing_manager
        self.suffix = suffix
        # Registry scope (delta_detector.registry_scope) the delta is computed
        # in and recorded under; None diffs against the whole registry.
        self.scope = scope
        # The run's extraction fingerprint (run_extraction_fingerprint),
        # recorded on every committed document, and the settings it stands
        # for, recorded once for the scope; None records none.
        self.extraction_fingerprint = extraction_fingerprint
        self.extraction_settings = extraction_settings
        # The run's report settings (cache_keys.report_settings_fingerprint),
        # which every count compares.
        self.report_settings_fingerprint = report_settings_fingerprint
        # The pipeline id of the run, stamped on every record it writes
        # (DocStatusRecord.written_by; see delta_still_applies).
        self.written_by = written_by
        # Write-ahead state of the current run (see write_ahead): the records
        # stored before it, the PENDING records written, and the documents
        # being (re)indexed.
        self._prior: dict[str, DocStatusRecord] = {}
        self._pending: dict[str, DocStatusRecord] = {}
        self._in_flight: set[str] = set()
        # Whether the run's write-ahead takes over one a run left without
        # its commit (see write_ahead).
        self.takes_over = False
        # Community drift of the last commit (None without communities).
        self.community_drift: CommunityDrift | None = None
        # By suffix, the probed text units of the unchanged documents and
        # the ids of the entities citing them check_graph_holds_registry
        # found the graph holding: probed again before the commit
        # (check_stores_still_hold).
        self._held_probes: dict[str, tuple[list[str], set[str]]] = {}
        # The documents the last commit recorded FAILED, and those of them
        # failing again for an error not their own (warn_retrying).
        self.recorded_failed_doc_ids: list[str] = []
        self.retrying_doc_ids: list[str] = []
        # The documents the last commit indexed without some of their claims,
        # and without the gleaning of some of their units.
        self.claims_missing_doc_ids: list[str] = []
        self.gleaning_missing_doc_ids: list[str] = []

    def check_graph_holds_registry(self, delta: DocumentDelta) -> None:
        """Raise before any write when the stores lost the registry's documents.

        The registry and the stores must describe the same corpus: with a
        registry of indexed documents over an emptied graph (an in-memory
        Gremlin Server restarted, say) or vector store (its database file
        deleted or moved, ``providers.vector.sqlite_path`` changed), the diff
        calls those documents unchanged and they would never be indexed
        again. Probes the text units of a few indexed documents of the run's
        namespace in the vector store (``VectorIndexer.read_text_unit_ids``),
        and, by id, the entities the vector store holds citing them in the
        graph store (:meth:`_probe_graph`); raises
        :class:`DataProcessingError` when the vector store holds none of the
        units, or when the graph lacks any of those entities that no note
        names. A backend that cannot tell skips its probe. The entities of
        the unchanged documents the graph holds are probed again before the
        commit (:meth:`check_stores_still_hold`), which refuses the loss of
        any. The reverse, a registry that lost the namespace's documents over
        stores that hold them, is refused before the run's first model call
        (:func:`check_registry_holds_stores`).

        Community vertices are not compared. A run writes its entities, which
        name their new communities, before the community vertices (the
        indexing manager's two phases), so a run killed between the two
        leaves entities naming communities the graph does not hold yet,
        which the run that recovers it writes: read as a loss, that would
        refuse the recovery. So a graph that lost a community vertex while
        every probed entity stayed is not refused; the vertex is missing
        (from the graph export, the console's graph and a removal's graph
        read, not from retrieval, which reads the reports in the vector
        store) until a run re-clusters its community.
        """
        self._held_probes = {}
        stored = [*delta.unchanged, *delta.changed]
        units: dict[str, dict[str, list[str]]] = defaultdict(dict)
        probed = 0
        for start in range(0, len(stored), _PROBE_DOCUMENTS):
            batch = stored[start : start + _PROBE_DOCUMENTS]
            for record in self.doc_status.get_many(batch).values():
                if record.status is not DocStatus.PROCESSED or not record.text_unit_ids:
                    continue
                units[record.suffix][record.doc_id] = list(record.text_unit_ids)
                probed += 1
            if probed >= _PROBE_DOCUMENTS:
                break
        probes = {
            suffix: sorted({u for ids in documents.values() for u in ids})[
                :_PROBE_UNITS
            ]
            for suffix, documents in units.items()
        }
        if not probes:
            return
        vector = self.indexing_manager.vector_indexer
        found_units = [
            vector.read_text_unit_ids(ids, suffix=suffix)
            for suffix, ids in probes.items()
        ]
        if all(found is not None and not found for found in found_units):
            raise with_own_text(
                DataProcessingError(
                    f"The {_STORES_LOST} text units the vector store does not "
                    "hold (its database file was deleted or moved, providers."
                    "vector.sqlite_path changed, or its indices were deleted). "
                    f"{_STORES_LOST_ADVICE}"
                )
            )
        unchanged = set(delta.unchanged)
        lost = 0
        for suffix, ids in probes.items():
            probe = self._probe_graph(suffix, ids)
            if probe is None:
                continue
            lost += len(probe.missing)
            # The run writes nothing that drops an unchanged document's text
            # units from an item: the entities citing them the graph holds
            # now, it holds at the commit too, unless the run deletes them
            # from both stores (a re-key retires the old id).
            kept = {
                u
                for doc_id, doc_units in units[suffix].items()
                if doc_id in unchanged
                for u in doc_units
            }.intersection(ids)
            if held := {
                entity_id
                for entity_id in probe.held
                if kept.intersection(probe.stated[entity_id])
            }:
                self._held_probes[suffix] = (sorted(kept), held)
        if lost:
            raise with_own_text(
                DataProcessingError(
                    f"The {_STORES_LOST} entities the graph store does not hold "
                    "(an in-memory Gremlin Server loses its graph on restart): "
                    f"{lost} of the entities probed. "
                    f"{_STORES_LOST_ADVICE}"
                )
            )

    def _probe_graph(
        self, suffix: str, units: list[str], among: Collection[str] | None = None
    ) -> _GraphProbe | None:
        """Compare by id the entities of ``suffix`` (those ``among``, when
        given) the vector store holds citing any of ``units`` with those the
        graph holds; None when the graph cannot tell.

        Compared by id, not by the text units the graph cites: one entity the
        run writes back citing every probed document (a company named in
        each) would hide the loss of all the others. The graph lacks an
        entity legitimately only while a note names it: a graph write a
        commit deferred to the next one (the pending-writes note), or one an
        interrupted or failed commit split, re-keyed or retires (its commit
        note); those notes are read only when the graph lacks one. A failed
        read raises."""
        manager = self.indexing_manager
        graph = manager.graph_indexer
        in_graph = graph.find_ids_citing(units, suffix=suffix)
        if in_graph is None:
            return None
        found = manager.vector_indexer.find_documents(
            manager.config.indexing.opensearch.entities_index_prefix,
            "text_unit_ids",
            units,
            suffix,
        )
        stated = {
            entity_id: cited
            for entity_id, cited in (found or {}).items()
            if among is None or entity_id in among
        }
        held = set(stated).intersection(in_graph)
        unresolved = set(stated) - held
        if unresolved:
            # The graph may hold one under its id without citing the units
            # (its vertex id is another, say).
            held |= {
                e.id for e in graph.read_entities(sorted(unresolved), suffix=suffix)
            }
            unresolved -= held
        if unresolved:
            unresolved -= manager.pending_write_ids(suffix, "entities")
            unresolved -= manager.pending_commit_ids(suffix)
        return _GraphProbe(stated, held, unresolved)

    def check_stores_still_hold(self) -> None:
        """Raise before the registry commit when the graph store lost, during
        the run, entities of the unchanged documents
        :meth:`check_graph_holds_registry` found it holding.

        An in-memory Gremlin Server restarted while the run writes
        reconnects to an empty graph and takes the delta's writes; committing
        would record every document indexed over a graph holding only the
        delta, and every later run would call them unchanged. Nothing the run
        writes or removes drops an unchanged document's text units from an
        item, so an entity the graph held citing them that the vector store
        still holds and the graph does not, and no note names, was lost
        (:meth:`_probe_graph`, by id: a hub the run wrote back citing every
        document hides nothing). The new and changed documents stay PENDING
        (the write-ahead) and the unchanged ones as they were.
        """
        gone = 0
        for suffix, (units, held) in sorted(self._held_probes.items()):
            probe = self._probe_graph(suffix, units, among=held)
            if probe is not None:
                gone += len(probe.missing)
        if gone:
            raise with_own_text(
                DataProcessingError(
                    f"The {_STORES_LOST} entities the graph store lost while "
                    "this run wrote (an in-memory Gremlin Server loses its graph "
                    f"on restart): {gone} of the entities of the unchanged "
                    "documents probed; the run's delta is not committed. "
                    f"{_STORES_LOST_ADVICE}"
                )
            )

    def write_ahead(
        self,
        delta: DocumentDelta,
        lineages: list[DocumentLineage],
        dropped: Sequence[DocStatusRecord] = (),
    ) -> None:
        """Record the documents about to be (re)indexed PENDING, before any
        store write, and the ``dropped`` ones a reset's rebuild leaves out (it
        replaces their stores; their records, marked ``removing``, go once it
        is recorded), from their records as the caller listed them (none of
        the delta's or the ``lineages``' documents).

        Call after extraction and before removing or writing anything for the
        delta. Each new and changed document (and any other document with a
        lineage) gets a PENDING record with the content hash
        ``PENDING_CONTENT_HASH`` and the union of its stored text units and
        the ones this run is about to write (``lineages``), under its current
        key and the run's scope (the stored scope when the run has none), so:

        - an interrupted run leaves a record the next diff classifies changed
          (never unchanged, even when the document reverted to the indexed
          content), or deleted when the document is gone;
        - removing it then finds every artifact this run may have written:
          they cite those text units.

        A record over the store's item limit (``DocStatusPort.record_fits``)
        raises :class:`DataProcessingError` here, before anything is written.

        :meth:`commit` replaces the records with the real ones. A PENDING
        record has ``failure_count`` and ``retry_count`` 0 and is never
        FAILED: an interruption is not counted as a failure, but it resets
        both consecutive counts of a document that had failed before (the
        next run counts from the PENDING record). The counts of a failure in
        this run continue from the record stored before the PENDING one. The stored records are read
        once (batched) and kept for :meth:`commit`.

        The record's attempt fields are kept as stored: the run opened its
        attempt before its first stage (:func:`open_attempts`), and a full
        rebuild opens none, so a rebuild that dies never counts toward
        quarantine.
        """
        check_write_fence()
        planned = {lineage.doc_id: lineage for lineage in lineages}
        doc_ids = list(dict.fromkeys([*delta.to_process, *planned]))
        if not doc_ids and not dropped:
            return
        # Not the dropped records: none is in flight, so neither removed nor
        # recorded by this indexer.
        self._prior = self.doc_status.get_many(doc_ids)
        self._in_flight = set(doc_ids)
        # Every document in flight holds the write-ahead record of a run
        # that did not commit it (killed, or failed, before its registry
        # commit; an attempt record holds no text units): this run commits
        # that run's delta, which a build record it wrote counted already
        # (CommunityChange.taken_over).
        self.takes_over = bool(doc_ids) and all(
            (record := self._prior.get(doc_id)) is not None
            and record.status is DocStatus.PENDING
            and bool(record.text_unit_ids)
            for doc_id in doc_ids
        )
        self._pending = {
            doc_id: self._pending_record(
                doc_id, self._prior.get(doc_id), planned.get(doc_id)
            )
            for doc_id in doc_ids
        }
        too_large = [
            f"{record.file_path or record.doc_id} "
            f"({len(record.text_unit_ids)} text units)"
            for record in self._pending.values()
            if not self.doc_status.record_fits(record)
        ]
        if too_large:
            raise DataProcessingError(
                f"{len(too_large)} documents have more text units than one "
                "doc-status registry record holds (DynamoDB: 400 KB, roughly "
                "10,000); split them into smaller files. Nothing was written "
                "for this run's delta: " + first_names(too_large)
            )
        self._put(
            [
                *self._pending.values(),
                *(
                    self._pending_record(record.doc_id, record, None, removing=True)
                    for record in dropped
                ),
            ]
        )
        logger.info(
            "Recorded %d documents PENDING before indexing the delta",
            len(self._pending) + len(dropped),
        )

    def _pending_record(
        self,
        doc_id: str,
        prior: DocStatusRecord | None,
        lineage: DocumentLineage | None,
        *,
        removing: bool = False,
    ) -> DocStatusRecord:
        suffix = lineage.suffix if lineage else self.suffix
        base = prior or DocStatusRecord(
            doc_id=doc_id, content_hash=PENDING_CONTENT_HASH, suffix=suffix
        )
        return base.model_copy(
            update={
                "content_hash": PENDING_CONTENT_HASH,
                "status": DocStatus.PENDING,
                "removing": removing,
                "error_info": _WRITE_AHEAD_INFO,
                "failure_count": 0,
                "retry_count": 0,
                # The stored suffix is kept: removal groups by it, and a
                # changed document's old artifacts were written under it. A
                # record without text units (a new document's attempt
                # record) takes the run's.
                "suffix": base.suffix if base.text_unit_ids else suffix,
                "scope": self.scope if self.scope is not None else base.scope,
                "file_path": (lineage.file_path if lineage else None) or base.file_path,
                "text_unit_ids": sorted(
                    set(base.text_unit_ids)
                    | set(lineage.text_unit_ids if lineage else ())
                ),
            }
        )

    def remove_obsolete_artifacts(self, doc_ids: list[str]) -> bool:
        """Remove what the given (deleted/changed) docs contributed.

        Their text units are read from the registry (for a document of this
        run, from the record stored before its PENDING one; after an
        interrupted run, that run's PENDING record, so whatever it wrote is
        found too) and grouped by the suffix they were written under. The
        stores are then asked for the items citing them
        (``IndexingManager.remove_text_units``): an item citing only removed
        text units is deleted, one citing others too is stripped of them and
        its content derived again from the rest.

        Returns True if every store write reported no failures (or there was
        nothing to remove). The store paths swallow exceptions into error
        stats rather than raising, so the caller must inspect this result
        before deleting the registry record — otherwise a transient failure
        would orphan the artifacts (record gone, artifacts still live).
        """
        check_write_fence()
        if not doc_ids:
            return True
        stored = self.doc_status.get_many(
            [doc_id for doc_id in doc_ids if doc_id not in self._in_flight]
        )
        units_by_suffix: dict[str, set[str]] = defaultdict(set)
        names_by_suffix: dict[str, list[str]] = defaultdict(list)
        for doc_id in doc_ids:
            record = (
                self._prior.get(doc_id)
                if doc_id in self._in_flight
                else stored.get(doc_id)
            )
            if record is not None:
                units_by_suffix[record.suffix].update(record.text_unit_ids)
                names_by_suffix[record.suffix].append(record.file_path or doc_id)
        failed = 0
        for suffix, unit_ids in sorted(units_by_suffix.items()):
            if not unit_ids:
                continue
            # The audit line of a deletion: which documents (the registry
            # record, which named them, is deleted next), as file names are
            # logged at WARNING elsewhere.
            names = sorted(names_by_suffix[suffix])
            logger.info(
                # A changed document's are those of its previous version.
                "Removing the %d stored text units of %d deleted or changed "
                "documents from '%s': %s",
                len(unit_ids),
                len(names),
                suffix,
                first_names(names, _AUDIT_NAMES),
            )
            results = self.indexing_manager.remove_text_units(suffix, sorted(unit_ids))
            for key, stats in sorted(results.items()):
                if stats is None or not stats.failed_items:
                    continue
                failed += stats.failed_items
                # By id: a rejection that depends on the item (its size, a
                # mapping conflict) is not fixed by fixing the store.
                logger.warning(
                    "Removal write '%s' in '%s' failed for %d items (%s); ids: %s",
                    key,
                    suffix,
                    stats.failed_items,
                    first_names(stats.errors, ERRORS_SHOWN, separator="; "),
                    first_names(stats.failed_ids) or "not reported",
                )
        if failed:
            logger.warning(
                "Artifact removal for obsolete docs had %d failures; caller "
                "should not treat the removal as complete.",
                failed,
            )
        return failed == 0

    def commit(
        self,
        lineages: list[DocumentLineage],
        fingerprints: dict[str, str],
        *,
        failed_doc_ids: Collection[str] = (),
        counted_failed_doc_ids: Collection[str] = (),
        claims_missing_doc_ids: Collection[str] = (),
        gleaning_missing_doc_ids: Collection[str] = (),
        reports_only_doc_ids: Collection[str] = (),
        text_units: list[TextUnit] | None = None,
        entities: list[Entity] | None = None,
        relationships: list[Relationship] | None = None,
        communities: list[Community] | None = None,
        community_reports: list[CommunityReport] | None = None,
        claims: list[Claim] | None = None,
        unclustered_entities: int = 0,
        settings_changed: bool = False,
        before_registry: (
            Callable[[Mapping[str, IndexingStats], bool], None] | None
        ) = None,
        refresh_reports: ReportRefresh | None = None,
    ) -> dict[str, IndexingStats]:
        """Upsert delta artifacts and update the registry for processed docs.

        ``lineages`` lists each processed doc's text units, by which a later
        run finds what the doc contributed. The artifact lists passed
        separately are the union actually written to the stores this run. Docs in ``failed_doc_ids`` (an
        extraction stage failed on some of their text units) are recorded
        FAILED with their lineage, so the next run re-extracts them and first
        prunes what this run wrote. Only those in ``counted_failed_doc_ids``
        (an error of their own, output that failed alike across documents
        included) count toward ``indexing.max_document_failures``; a failed
        write counts for none. Those in ``claims_missing_doc_ids`` (only
        their claim extraction failed, for an error of their own) are
        indexed without those claims and counted for none, and those in
        ``gleaning_missing_doc_ids`` (only the gleaning of some of their
        units failed so) without that gleaning (:meth:`_record_processed`).

        Entities and relationships are first merged with the stored graph state
        they touch; the communities and claims
        referencing a delta item that merged into a stored one under another
        id are pointed at that id. Claims are merged with the stored claims
        of the same id, which other documents may have contributed to. Once
        the docs are recorded, the extraction records only removed text units
        named are deleted (``IndexingManager.collect_extraction_records``).
        ``settings_changed`` (the delta held documents re-extracted, or seed
        shards exempted, for other extraction settings) records the run's
        settings even when no document is (:meth:`record`).

        The items an earlier commit of the run's suffixes failed to write
        (its write note) join the delta first, and the items whose write
        fails now are noted in their place (see
        ``IndexingManager.read_pending_writes``): a failed item write is
        written again by the next commit, not re-extracted.

        Once every write succeeded, ``refresh_reports`` (the indexing
        stage's ``ReportRefresh``) writes again the stored community
        reports the run's removals left outdated, and those the build
        record lists from earlier runs (:meth:`_refresh_reports`), before
        the community drift is measured and the record written.
        """
        check_write_fence()
        # The items an earlier commit's stores rejected are written again
        # with this delta (see IndexingManager.read_pending_writes).
        suffixes = {
            self.suffix,
            *(
                BaseIndexer.get_suffix(item)
                for group in (
                    text_units,
                    entities,
                    relationships,
                    communities,
                    community_reports,
                    claims,
                )
                for item in group or []
            ),
        }
        noted = self.indexing_manager.read_pending_writes(suffixes, text_units or ())
        # The items an earlier run's strip noted for a commit that did not
        # run: this one does not extend them and, once its writes succeed,
        # deletes the note, delta or none (as the unkilled run's commit).
        self._read_stripped_notes(suffixes)
        if noted:
            entities, relationships, claims, communities, community_reports = (
                self.indexing_manager.join_pending_writes(
                    noted,
                    entities,
                    relationships,
                    claims,
                    communities,
                    community_reports,
                )
            )
        # The merge's re-key, split and drop decisions are held in memory
        # until the old ids are deleted: whatever stops the commit (a failed
        # read or note, a stop, a lost lease) leaves them out of the next run.
        try:
            merged = self.indexing_manager.merge_with_existing_graph(
                entities, relationships, text_units or ()
            )
            entities, relationships = merged.entities, merged.relationships
            communities, claims, community_reports = _remap_references(
                communities, claims, merged.id_remap_by_suffix, community_reports
            )
            claims = self.indexing_manager.merge_with_stored_claims(
                claims, text_units or ()
            )
            # The merge's split and re-key decisions are in memory only: noted
            # before the first write, so a killed commit's successor finishes them.
            self.indexing_manager.note_pending_commit()
            results = self.indexing_manager.index_delta(
                text_units=text_units,
                entities=entities,
                relationships=relationships,
                communities=communities,
                community_reports=community_reports,
                claims=claims,
            )
            written = [
                *(text_units or []),
                *(entities or []),
                *(relationships or []),
                *(communities or []),
                *(community_reports or []),
                *(claims or []),
            ]
            # The items the merge re-keyed to follow their current name are now
            # written under the new ids: delete the old ones, unless a write
            # failed (deleting them would lose the item; the commit note names
            # them, and the next commit derives what they hold again).
            if any(stats.failed_items for stats in results.values() if stats):
                # Only the old ids no failed write touches go now, so one
                # write that keeps failing (a hub) does not hold back every
                # other re-key; the note keeps the rest for a later commit.
                self.indexing_manager.delete_retired_ids(results, written)
                self.indexing_manager.discard_retired_ids()
            else:
                # The stripped items are written summarized as a full build:
                # a later commit may extend them.
                self.indexing_manager.clear_stripped_summaries()
                # Cleanup, not the delta: a failure leaves an old copy beside the
                # new one (the next run that touches it re-keys it again).
                retired = self.indexing_manager.delete_retired_ids()
                failed = sum(stats.failed_items for stats in retired.values())
                if not failed:
                    self.indexing_manager.clear_pending_commit()
                if failed:
                    logger.warning(
                        "Deleting %d re-keyed items' old ids failed; their old "
                        "copies stay until a run touches them again",
                        failed,
                    )
        except BaseException:
            self.indexing_manager.discard_retired_ids()
            raise
        # The reports a removal flagged and its run, killed before its build
        # record, never listed (note_outdated_reports): the record this
        # commit writes lists them, refreshed or not.
        candidates = self._merge_outdated_notes()
        settled = self._settle_outdated_reports(community_reports or [])
        if refresh_reports is not None and not any(
            stats.failed_items for stats in results.values() if stats
        ):
            # From the stored state the commit left: what the strip derived
            # and the delta merged is written.
            left = self._refresh_reports(refresh_reports, settled, candidates)
        else:
            # No refresh read the notes' member candidates: they stay for
            # the run that writes their reports again.
            self.indexing_manager.keep_outdated_notes()
            left = {
                suffix: ids
                for suffix, ids in self.indexing_manager.outdated_reports.items()
                if ids
            }
        for suffix, ids in sorted(left.items()):
            # The refresh named the remedy of those only a reset writes.
            retried = ids - self.indexing_manager.reset_only_reports.get(suffix, set())
            if not retried:
                continue
            logger.warning(
                "%d community reports in '%s' cite removed text and stay "
                "flagged outdated: the next run writes them again (rebuild "
                "reason outdated_reports; indexing.reset: true rebuilds every "
                "report)",
                len(retried),
                suffix,
            )
        self.community_drift = self._measure_drift(
            entities, communities, unclustered_entities
        )
        # The stores may have lost what the run did not write since the
        # first check (a graph server restarted mid-run): the last read
        # before the registry records every document indexed.
        self.check_stores_still_hold()
        if self.record(
            lineages,
            fingerprints,
            results,
            failed_doc_ids,
            artifact_owners(lineages, written),
            written=written,
            counted_failed_doc_ids=counted_failed_doc_ids,
            claims_missing_doc_ids=claims_missing_doc_ids,
            gleaning_missing_doc_ids=gleaning_missing_doc_ids,
            reports_only_doc_ids=reports_only_doc_ids,
            settings_changed=settings_changed,
            before_registry=before_registry,
        ):
            # After the delta's writes: a changed document's new text units
            # name the records its removed ones did.
            self.indexing_manager.collect_extraction_records()
        return results

    def _read_stripped_notes(self, suffixes: Collection[str]) -> None:
        """Read the stored stripped-summary note of each of ``suffixes``
        (``IndexingManager.read_stripped_summaries``), which the commit's
        :meth:`IndexingManager.clear_stripped_summaries` then deletes. A
        note that cannot be read is kept for a later run (whose merge reads
        it again before it extends anything)."""
        for suffix in sorted(suffixes):
            try:
                self.indexing_manager.read_stripped_summaries(suffix)
            except NamespaceLeaseError:
                raise
            except Exception as e:  # noqa: BLE001 - kept for a later run
                log_error(
                    logger,
                    logging.WARNING,
                    "Reading the stripped-summary note of '%s' failed (%s): "
                    "it is kept for the next run",
                    suffix,
                    error=e,
                )

    def _merge_outdated_notes(self) -> dict[str, set[str]]:
        """Merge, per suffix the run touches, the stored outdated-report
        note into the run's outdated reports
        (``IndexingManager.merge_outdated_note``); its member candidates by
        suffix. A note that cannot be read is kept for a later run."""
        m = self.indexing_manager
        candidates: dict[str, set[str]] = {}
        for suffix in sorted({*m.outdated_reports, *m.stale_communities, self.suffix}):
            try:
                candidates[suffix] = m.merge_outdated_note(suffix)
            except NamespaceLeaseError:
                raise
            except Exception as e:  # noqa: BLE001 - the run's own still refresh
                log_error(
                    logger,
                    logging.WARNING,
                    "Reading the outdated-report note of '%s' failed (%s): it "
                    "is kept for the next run",
                    suffix,
                    error=e,
                )
        return candidates

    def _settle_outdated_reports(
        self, written: Sequence[CommunityReport]
    ) -> dict[str, set[str]]:
        """Take out of this run's outdated reports, per suffix, the ones the
        run deleted (every text unit they cite is gone) or wrote (the
        delta's ``written`` reports): no stored report states removed text
        under those ids, so neither the drift nor the build record counts
        them. Returns those ids by suffix."""
        m = self.indexing_manager
        settled: dict[str, set[str]] = defaultdict(set)
        for report in written:
            settled[BaseIndexer.get_suffix(report)].add(report.id)
        for suffix, deleted in m.deleted_reports.items():
            settled[suffix] |= deleted
        for suffix, ids in m.outdated_reports.items():
            m.outdated_reports[suffix] = ids - settled.get(suffix, set())
        return settled

    def _refresh_reports(
        self,
        refresh: ReportRefresh,
        settled: Mapping[str, set[str]],
        candidates: Mapping[str, set[str]],
    ) -> dict[str, set[str]]:
        """Write again, per suffix, the stored reports outdated by this
        run's removals (the notes merged in) or listed outdated in the
        stored build record, but the ones the run deleted or wrote (the
        delta's reports: ``settled``, by suffix, see
        :meth:`_settle_outdated_reports`); ``candidates``, by suffix, are the
        notes' member candidates. Those written again or deleted leave the
        run's outdated reports and are taken out of the record's
        (``IndexingManager.refreshed_reports``); the others stay, for the
        next run, and are returned by suffix, those only a reset writes
        noted (``IndexingManager.reset_only_reports``). The communities the
        removals left citing removed text with no outdated report
        (``IndexingManager.stale_communities``) have their graph vertices
        written again with them."""
        left: dict[str, set[str]] = {}
        m = self.indexing_manager
        for suffix in sorted({*m.outdated_reports, *m.stale_communities, self.suffix}):
            try:
                stored = m.vector_indexer.read_build_record(suffix) or {}
            except NamespaceLeaseError:
                raise
            except Exception as e:  # noqa: BLE001 - the run's own still refresh
                log_error(
                    logger,
                    logging.WARNING,
                    "Reading the build record of '%s' failed (%s): only the "
                    "reports this run left outdated are written again",
                    suffix,
                    error=e,
                )
                stored = {}
            listed = stored.get("outdated_reports")
            ids = (
                m.outdated_reports.get(suffix, set())
                | set(listed if isinstance(listed, list) else ())
            ) - settled.get(suffix, set())
            m.reset_only_reports[suffix] = set()
            stale = m.stale_communities.get(suffix, set())
            if not ids and not stale:
                continue
            done = refresh(
                suffix,
                ids,
                m.stripped_entities.get(suffix, set()) | candidates.get(suffix, set()),
                stale,
            )
            refreshed = done.written | done.deleted
            m.outdated_reports[suffix] = (
                m.outdated_reports.get(suffix, set()) - refreshed
            )
            m.refreshed_reports.setdefault(suffix, set()).update(refreshed)
            m.reset_only_reports[suffix] = done.reset_only
            if ids - refreshed:
                left[suffix] = ids - refreshed
        return left

    def _measure_drift(
        self,
        entities: list[Entity] | None,
        communities: list[Community] | None,
        unclustered_entities: int = 0,
    ) -> CommunityDrift | None:
        """Measure and log the commit's community drift (see community_drift)."""
        # The build record lists them (IndexingStage._record_build).
        outdated = [
            report_id
            for _, ids in sorted(self.indexing_manager.outdated_reports.items())
            for report_id in sorted(ids)
        ]
        if not communities and not outdated:
            return None
        drift = measure_community_drift(
            entities or [],
            communities or [],
            self.indexing_manager.config.indexing.community_drift_threshold,
            outdated,
            unclustered_entities,
        )
        if drift is None:
            return None
        if drift.rebuild_recommended:
            logger.warning(
                "Community drift: %d of the %d entities this run clustered also "
                "belong to an earlier level-0 community (%d earlier communities "
                "have stale reports; %d root communities added to every global "
                "search cut), %d kept reports cite text this run removed and "
                "%d linked stored entities stay without a community. "
                "Incremental runs cluster only their delta; rebuild the "
                "communities with indexing.reset: true.",
                drift.overlapping_entities,
                drift.clustered_entities,
                drift.stale_communities,
                drift.added_roots,
                drift.outdated_reports,
                drift.unclustered_entities,
            )
        else:
            logger.info(
                "Community drift: %d of %d clustered entities also in an earlier "
                "level-0 community (%d stale communities, %d root communities "
                "added to every global search cut, %d linked stored entities "
                "without a community)",
                drift.overlapping_entities,
                drift.clustered_entities,
                drift.stale_communities,
                drift.added_roots,
                drift.unclustered_entities,
            )
        return drift

    def record(
        self,
        lineages: list[DocumentLineage],
        fingerprints: dict[str, str],
        results: dict[str, IndexingStats],
        failed_doc_ids: Collection[str] = (),
        owners: Mapping[str, set[str]] | None = None,
        *,
        written: Sequence[Any] | None = None,
        counted_failed_doc_ids: Collection[str] = (),
        claims_missing_doc_ids: Collection[str] = (),
        gleaning_missing_doc_ids: Collection[str] = (),
        reports_only_doc_ids: Collection[str] = (),
        settings_changed: bool = False,
        before_registry: (
            Callable[[Mapping[str, IndexingStats], bool], None] | None
        ) = None,
    ) -> bool:
        """Record the processed docs in the registry if their writes landed.

        Used after a delta upsert (:meth:`commit`) and after a reset's full
        rebuild. The indexing manager SWALLOWS per-task write errors into stats
        and never raises, so recording PROCESSED unconditionally would persist a
        doc's new content_hash + lineage even when its backend writes failed —
        the doc would then be classified `unchanged` on the next run and its
        missing artifacts never re-indexed. Returns whether the docs were
        recorded.

        The items of ``written`` (what the run wrote) whose write failed
        are noted for the next commit, which writes them again
        (``IndexingManager.note_pending_writes``), over the tolerated
        failure rate too: the commit wrote what its merge derived again for
        documents outside the delta, which retrying the delta's documents
        does not write again (a removal of one may delete the stored copy).
        Over the rate, a failure naming no item (a raised write) notes only
        its items citing no text unit of the run (and those of the notes the
        commit read): the next run indexes the documents again, and the
        items as this commit merged them could displace what it extracts;
        the documents outside the run owning such an item are recorded
        FAILED too. Under the rate the docs are recorded, those owning a noted item
        PROCESSED. A doc owning an artifact whose failure is not
        noted (its own text unit, or any when the note cannot be written or
        ``written`` is not given) is recorded FAILED (see
        :meth:`_documents_with_failed_writes`), so the next run rewrites it;
        so is, over the rate too, a registry document outside the run
        owning a text unit of such an item (:meth:`_record_outside_owners`):
        the commit rewrote what its merge derived for it, which retrying the
        run's documents does not write again.
        The run's extraction settings are recorded for the scope with them,
        or without a document when ``settings_changed``.

        ``before_registry(results, takes_over)`` runs once the docs are to
        be recorded (``takes_over``: see :meth:`write_ahead`),
        before the registry is written: the indexing stage writes the
        suffix's build record there, so a run killed after the registry
        write leaves the record of what it built (the next run, finding
        nothing to index, writes none).
        """
        check_write_fence()
        succeeded = self._delta_writes_succeeded(results)
        if succeeded and before_registry is not None:
            before_registry(results, self.takes_over)
        noted = (
            self.indexing_manager.note_pending_writes(
                results,
                written,
                recorded=succeeded,
                run_units=_run_units(lineages),
            )
            if written is not None
            else set()
        )
        unnoted = {key: stats for key, stats in results.items() if key not in noted}
        outside = self._record_outside_owners(lineages, unnoted, written or [])
        refused = _documents_with_refused_units(lineages, results)
        if succeeded:
            write_failed = self._documents_with_failed_writes(
                lineages, unnoted, {**(owners or {}), **outside}
            )
            refused &= write_failed
            _warn_refused(lineages, refused)
            self._record_processed(
                lineages,
                fingerprints,
                failed_doc_ids,
                write_failed,
                {*counted_failed_doc_ids, *refused},
                claims_missing_doc_ids,
                gleaning_missing_doc_ids,
                # A refused text unit is a failure of the document's content.
                set(reports_only_doc_ids) - refused,
            )
            self._record_extraction_settings(bool(lineages), settings_changed)
            return True
        # Not recorded, the run's documents are indexed again by the next
        # run; one whose text unit was refused would be refused again, and
        # a delta of it alone fail the gate again, on every run.
        _warn_refused(lineages, refused)
        self._record_refused(lineages, fingerprints, refused)
        logger.error(
            "Indexing failed for at least one artifact type (complete failure "
            "or failure rate above the tolerated threshold); NOT recording docs "
            "as PROCESSED so they are retried on the next run. Stats: %s",
            {k: (v.successful_items, v.failed_items) for k, v in results.items()},
        )
        return False

    def _record_refused(
        self,
        lineages: Sequence[DocumentLineage],
        fingerprints: Mapping[str, str],
        doc_ids: Collection[str],
    ) -> None:
        """Record FAILED, counted toward ``indexing.max_document_failures``,
        the ``doc_ids`` of a commit that failed the failure-rate gate: a
        text unit of theirs was refused for its content
        (:func:`_documents_with_refused_units`). Counted as
        :meth:`_record_processed` counts one; the record lists the text
        units of its PENDING record (stored and this run's), which the next
        run's removal prunes. The run's other documents keep their PENDING
        records, retried uncounted."""
        if not doc_ids:
            return
        records = []
        for lineage in lineages:
            if lineage.doc_id not in doc_ids:
                continue
            existing = self._prior.get(lineage.doc_id)
            base = (
                self._pending.get(lineage.doc_id)
                or existing
                or DocStatusRecord(
                    doc_id=lineage.doc_id,
                    content_hash=PENDING_CONTENT_HASH,
                    suffix=lineage.suffix,
                    scope=self.scope,
                    file_path=lineage.file_path,
                    text_unit_ids=lineage.text_unit_ids,
                    source_digest=lineage.source_digest,
                )
            )
            content_hash = fingerprints.get(
                lineage.doc_id, existing.content_hash if existing else ""
            )
            # Counted over the record stored before the PENDING one.
            records.append(
                failed_record(
                    base,
                    content_hash,
                    self.extraction_fingerprint,
                    _WRITE_FAILED,
                    counted_over=existing,
                    report_settings_fingerprint=self.report_settings_fingerprint,
                )
            )
        self._put(records)
        self.recorded_failed_doc_ids = [r.doc_id for r in records]

    def _record_extraction_settings(
        self, recorded_documents: bool, settings_changed: bool
    ) -> None:
        """Record the run's extraction settings for the scope.

        A commit that recorded no document (nothing changed, or only
        deletions) extracted nothing: the stored settings still describe the
        indexed documents. Unless the delta saw other settings
        (``settings_changed``) and the stored ones are not the run's: a
        scope of seed graphs alone, whose shards the settings do not apply
        to, would otherwise warn of the change on every run.
        """
        if (
            self.scope is None
            or self.extraction_fingerprint is None
            or self.extraction_settings is None
            or not (recorded_documents or settings_changed)
        ):
            return
        if not recorded_documents:
            # Exempt shards keep their earlier fingerprint, so every later
            # run sees them: one read instead of a write each time.
            stored = self.doc_status.get_extraction_settings(self.scope)
            if stored is not None and stored[0] == self.extraction_fingerprint:
                return
        self.doc_status.put_extraction_settings(
            self.scope, self.extraction_fingerprint, self.extraction_settings
        )

    def _delta_writes_succeeded(self, results: dict[str, IndexingStats]) -> bool:
        """False if any index type failed hard enough that the delta must retry.

        Must mirror the SAME failure criteria as
        IndexingStage._validate_backend_success, because that gate runs AFTER
        commit() has already written the registry: if this gate is more lenient,
        commit records docs PROCESSED, then _validate_backend_success raises and
        fails the pipeline, but the DynamoDB write is not rolled back — the
        partially-indexed docs are classified `unchanged` next run and their
        failed artifacts are never retried. Two failure modes, matching that gate:

        1. Complete failure: an index type with zero successes. "Work to do" is
           measured by total_items OR failed_items, since an index type that
           raises before _perform_indexing seeds total_items surfaces as
           total_items=0, failed_items=N (gating on total_items alone would let
           that pass as success).
        2. Partial failure over threshold: failure rate exceeds the configured
           max_failure_rate (same tolerance as the pipeline gate).
        """
        max_failure_rate = self.indexing_manager.config.indexing.max_failure_rate
        for stats in results.values():
            if not stats:
                continue
            had_work = stats.total_items > 0 or stats.failed_items > 0
            if had_work and stats.successful_items == 0:
                return False
            if stats.total_items > 0:
                failure_rate = stats.failed_items / stats.total_items
                if failure_rate > max_failure_rate:
                    return False
        return True

    def _record_outside_owners(
        self,
        lineages: Sequence[DocumentLineage],
        results: Mapping[str, IndexingStats],
        written: Sequence[Any],
    ) -> dict[str, set[str]]:
        """Record FAILED the registry's documents outside the run owning a
        text unit of the ``written`` items whose failed write ``results``
        name (``failed_writes``; unnoted ones, the note having failed), and
        return ``{item id: their doc ids}``.

        The commit rewrote what its merge derived for them (an edge the
        removal re-pointed at a changed document's entity): when that write
        fails and is not noted, their records are the only way the next run
        writes it again. Reads the run's registry partition once, only when
        such an item cites a unit no document of the run lists.
        """
        items = [i for group in failed_writes(results, written).values() for i in group]
        run_units = _run_units(lineages)
        units = {
            u for i in items for u in getattr(i, "text_unit_ids", None) or []
        } - run_units
        if not units:
            return {}
        run_docs = {lineage.doc_id for lineage in lineages} | set(self._pending)
        namespace = (scope_namespace(self.scope) if self.scope else None) or (
            doc_id_namespace(lineages[0].doc_id) if lineages else DEFAULT_NAMESPACE
        )
        owner_of_unit = {
            unit: record
            for record in _namespace_records(
                lambda: self.doc_status, namespace, "the owners of failed writes"
            )
            if record.doc_id not in run_docs and record.status is DocStatus.PROCESSED
            for unit in record.text_unit_ids
            if unit in units
        }
        owners: dict[str, set[str]] = defaultdict(set)
        for item in items:
            for unit in getattr(item, "text_unit_ids", None) or []:
                if (record := owner_of_unit.get(unit)) is not None:
                    owners[item.id].add(record.doc_id)
        records = {r.doc_id: r for r in owner_of_unit.values()}
        if not records:
            return {}
        # A corpus run reads their files again; a run of document changes
        # keeps what it is not sent, so they are named to send again.
        names = sorted(r.file_path or r.doc_id for r in records.values())
        logger.warning(
            "%d failed writes the next run cannot write from a note cite %d "
            "documents outside this run; recording them FAILED so the next "
            "corpus run rewrites them (from insert_documents, insert them "
            "again): %s",
            len(owners),
            len(records),
            first_names(names),
        )
        check_write_fence()
        self._put(
            [
                record.model_copy(
                    update={
                        "status": DocStatus.FAILED,
                        "error_info": _WRITE_FAILED,
                        "retry_count": earlier_retries(record, record.content_hash) + 1,
                    }
                )
                for _, record in sorted(records.items())
            ]
        )
        return dict(owners)

    @staticmethod
    def _documents_with_failed_writes(
        lineages: list[DocumentLineage],
        results: dict[str, IndexingStats],
        owners: Mapping[str, set[str]],
    ) -> set[str]:
        """Registry ids of the documents owning an artifact whose write failed.

        The failed artifact ids come from the indexers' stats, their owners
        from ``owners`` (see :func:`artifact_owners`). A failure the indexer
        reported without an id, or for an id no owner is known for, cannot be
        attributed, so every document of the commit is returned: retrying them all re-extracts more than
        needed, while recording them PROCESSED would leave the artifact missing
        with the documents classified unchanged on every later run.
        """
        failed_ids: set[str] = set()
        unattributed = 0
        for stats in results.values():
            if not stats:
                continue
            # failed_ids keeps one entry per failed item, so the unattributed
            # count must come from the list, not the deduplicated set: one
            # artifact failing in several batches is still fully attributed.
            failed_ids.update(stats.failed_ids)
            unattributed += stats.unattributed_failures
        if unattributed:
            logger.warning(
                "%d write failures carry no artifact id; recording all %d "
                "documents of this run FAILED so the next run rewrites them",
                unattributed,
                len(lineages),
            )
            return {lineage.doc_id for lineage in lineages}
        if not failed_ids:
            return set()
        unowned = [i for i in failed_ids if not owners.get(i)]
        if unowned:
            logger.warning(
                "%d failed writes belong to no document of this run; recording "
                "all %d documents of this run FAILED so the next run rewrites "
                "them",
                len(unowned),
                len(lineages),
            )
            return {lineage.doc_id for lineage in lineages}
        failed_docs = {doc_id for i in failed_ids for doc_id in owners[i]}
        logger.warning(
            "%d artifact writes failed; recording the %d documents that own "
            "them FAILED so the next run rewrites them",
            len(failed_ids),
            len(failed_docs),
        )
        return failed_docs

    def _put(self, records: Sequence[DocStatusRecord]) -> None:
        """Write ``records``, stamped with the run's pipeline id."""
        if records:
            self.doc_status.put_many(_written_by(records, self.written_by))

    def _delete_records(self, doc_ids: list[str]) -> None:
        """Delete removed documents' records."""
        for doc_id in doc_ids:
            self.doc_status.delete(doc_id)

    def documents_to_remove(self, delta: DocumentDelta) -> tuple[list[str], set[str]]:
        """The documents :meth:`remove_changed_and_deleted` removes (the
        changed, the deleted and the quarantined ones whose attempts reached
        the indexing stage), and the quarantined ones it keeps."""
        held = self.doc_status.get_many(delta.quarantined) if delta.quarantined else {}
        kept = {
            doc_id
            for doc_id, record in held.items()
            if record.status is not DocStatus.PENDING
            and not record.removing
            and record.text_unit_ids
        }
        doc_ids = list(
            dict.fromkeys(
                delta.changed
                + delta.deleted
                + [doc_id for doc_id in delta.quarantined if doc_id not in kept]
            )
        )
        return doc_ids, kept

    def unfinished_text_units(self, delta: DocumentDelta) -> set[str]:
        """The text units of the documents an interrupted run left PENDING
        that this run neither indexes nor removes: one it keeps, defers or
        cannot read, or one of another source scope. The stores may hold a
        part of what each states."""
        doc_ids = set(delta.pending) - {
            *delta.to_process,
            *delta.deleted,
            *delta.quarantined,
        }
        if not doc_ids:
            return set()
        return {
            unit_id
            for record in self.doc_status.get_many(sorted(doc_ids)).values()
            if record.status is DocStatus.PENDING
            for unit_id in record.text_unit_ids
        }

    def remove_changed_and_deleted(self, delta: DocumentDelta) -> bool:
        """Remove the stale artifacts of changed AND deleted docs in one pass.

        A changed document's old entities/edges are dropped (unless shared
        with surviving docs) before its re-extraction is committed, so an
        artifact the new extraction no longer produces is not left orphaned.
        The removal is planned once over changed + deleted, so an artifact only
        those documents reference is removed even when it is referenced by one
        changed and one deleted document; planning the two sets separately
        would treat each as a survivor of the other.

        The deleted documents are first recorded PENDING and ``removing``
        (their text units kept), so one restored before the removal finished
        reads changed and is indexed again, and one still gone is deleted
        whatever the next run cannot read. Their records are deleted only when the
        removal fully succeeded: deleting them first would strand the
        still-live artifacts with no lineage to clean them up. Returns False
        on a partial failure. The caller MUST NOT :meth:`commit` changed
        documents on False: commit replaces their lineage with the new
        artifacts, so the old ids that failed to delete would never be
        cleaned up. Not committing keeps the old lineage (inside the PENDING
        record :meth:`write_ahead` wrote), so the next run retries.

        Quarantined documents (``DocumentDelta.quarantined``) are recorded
        QUARANTINED. One whose attempts reached the indexing stage (its record
        is the write-ahead ``PENDING`` one) may have written artifacts and
        removed some of its indexed version: it is removed in the same pass
        and recorded without text units. One whose attempts died before (its
        record is still the indexed version's) keeps that version: nothing of
        the new one was written.
        """
        doc_ids, kept = self.documents_to_remove(delta)
        if not doc_ids:
            check_write_fence()
            self._record_quarantined(delta.quarantined, kept)
            return True
        # Deleted documents are written ahead too: one restored before its
        # removal finished (it failed, or the run died) then reads changed,
        # not unchanged over the artifacts the removal already deleted, and
        # one that is gone is deleted even by a run that cannot read every
        # file (``removing``: an interrupted update's record lacks it). Not
        # _pending_record: that moves a record into the run's scope, and a
        # deleted document may be a retired scope's.
        pending = [
            record.model_copy(
                update={
                    "content_hash": PENDING_CONTENT_HASH,
                    "status": DocStatus.PENDING,
                    "removing": True,
                    "error_info": _WRITE_AHEAD_INFO,
                    "failure_count": 0,
                    "retry_count": 0,
                }
            )
            for record in self.doc_status.get_many(delta.deleted).values()
            if record.status is not DocStatus.PENDING or not record.removing
        ]
        if pending:
            check_write_fence()
            self._put(pending)
        if not self.remove_obsolete_artifacts(doc_ids):
            if delta.deleted or delta.quarantined:
                logger.warning(
                    "Keeping %d deleted or quarantined documents' registry "
                    "records because artifact removal did not fully succeed; "
                    "will retry next run.",
                    len(delta.deleted) + len(delta.quarantined),
                )
            return False
        check_write_fence()
        self._delete_records(delta.deleted)
        self._record_quarantined(delta.quarantined, kept)
        return True

    def _record_quarantined(
        self, doc_ids: list[str], kept: Collection[str] = ()
    ) -> None:
        """Replace the quarantined documents' records with QUARANTINED ones of
        the content they died on (unchanged while it stays), with their deaths
        settled. Those in ``kept`` keep the text units of their indexed
        version, the others have none left."""
        if not doc_ids:
            return
        records = []
        for doc_id, record in self.doc_status.get_many(doc_ids).items():
            attempted = record.attempted_hash or record.content_hash
            deaths, crash_batch = settled_attempts(record, attempted)
            records.append(
                record.model_copy(
                    update={
                        "status": DocStatus.QUARANTINED,
                        "removing": False,
                        "content_hash": attempted,
                        "text_unit_ids": (
                            record.text_unit_ids if doc_id in kept else []
                        ),
                        "error_info": _QUARANTINED_INFO.format(attempts=deaths),
                        "attempt_count": deaths,
                        "crash_batch": crash_batch,
                        "attempt_batch": None,
                        "scope": (
                            self.scope if self.scope is not None else record.scope
                        ),
                        "extraction_fingerprint": (
                            self.extraction_fingerprint or record.extraction_fingerprint
                        ),
                    }
                )
            )
        self._put(records)

    def _record_processed(
        self,
        lineages: list[DocumentLineage],
        fingerprints: dict[str, str],
        failed_doc_ids: Collection[str] = (),
        write_failed_doc_ids: Collection[str] = (),
        counted_failed_doc_ids: Collection[str] = (),
        claims_missing_doc_ids: Collection[str] = (),
        gleaning_missing_doc_ids: Collection[str] = (),
        reports_only_doc_ids: Collection[str] = (),
    ) -> None:
        """Replace the run's PENDING records with PROCESSED or FAILED ones.

        A document of ``claims_missing_doc_ids`` (its graph extracted, the
        claim extraction of some of its units failed for an error of their
        own) is indexed without those claims and counted for none: claims
        are optional. It is recorded FAILED once (``_CLAIMS_MISSING``), so
        the next run extracts the missing claims again (the stored graph and
        claim records of its other units are reused); failing so again, it
        is recorded PROCESSED without them, so a lasting failure (a
        server-side output cap) re-indexes it once, not on every run.
        Gleaning is optional alike: a document of
        ``gleaning_missing_doc_ids`` (the gleaning of some of its units
        failed so; their extraction is indexed, not their claims) is
        recorded so (``_GLEANING_MISSING``), and the retry extracts and
        gleans those units again (their record, not final, was not stored).
        """
        if failed_doc_ids:
            files = sorted(
                lineage.file_path or lineage.doc_id
                for lineage in lineages
                if lineage.doc_id in failed_doc_ids
            )
            logger.warning(
                "Processing failed on part of %d documents; "
                "recording them FAILED so the next run processes them again (%d "
                "counted toward "
                "indexing.max_document_failures, failed for an error of their "
                "own): %s",
                len(failed_doc_ids),
                len(set(failed_doc_ids) & set(counted_failed_doc_ids)),
                first_names(files),
            )
        # The records as stored before this run's PENDING records (read by
        # write_ahead); the others in one batched read.
        unread = [lin.doc_id for lin in lineages if lin.doc_id not in self._pending]
        prior = {
            **(self.doc_status.get_many(unread) if unread else {}),
            **self._prior,
        }
        records: list[DocStatusRecord] = []
        claims_given_up: list[str] = []
        claims_missing: set[str] = set()
        gleaning_given_up: list[str] = []
        gleaning_missing: set[str] = set()
        for lineage in lineages:
            existing = prior.get(lineage.doc_id)
            content_hash = fingerprints.get(
                lineage.doc_id, existing.content_hash if existing else ""
            )
            error_info = None
            if lineage.doc_id in failed_doc_ids:
                error_info = _EXTRACTION_FAILED
            elif lineage.doc_id in write_failed_doc_ids:
                error_info = _WRITE_FAILED
            else:
                for missing, doc_ids, info, given_up in (
                    (
                        gleaning_missing,
                        gleaning_missing_doc_ids,
                        _GLEANING_MISSING,
                        gleaning_given_up,
                    ),
                    (
                        claims_missing,
                        claims_missing_doc_ids,
                        _CLAIMS_MISSING,
                        claims_given_up,
                    ),
                ):
                    if lineage.doc_id not in doc_ids:
                        continue
                    missing.add(lineage.doc_id)
                    if _same_failure(
                        existing, content_hash, self.extraction_fingerprint, info
                    ):
                        given_up.append(lineage.file_path or lineage.doc_id)
                    else:
                        error_info = info
                    break
            failed = error_info is not None and error_info not in _PARTLY_INDEXED
            # Consecutive failures of this content at these extraction and
            # report settings; new content or other settings start over, and
            # a counted failure records the report settings if only its
            # community reports counted it. A failure that is not the document's
            # own (an outage, credentials, a setting, a failed write) neither
            # counts nor resets it.
            counts = (
                failure_counts(
                    existing,
                    content_hash,
                    self.extraction_fingerprint,
                    counted=lineage.doc_id in counted_failed_doc_ids,
                    report_settings_fingerprint=self.report_settings_fingerprint,
                    reports_only=lineage.doc_id in reports_only_doc_ids,
                )
                if failed
                else FailureCounts(0, 0, None)
            )
            record = DocStatusRecord(
                doc_id=lineage.doc_id,
                content_hash=content_hash,
                status=(
                    DocStatus.PROCESSED if error_info is None else DocStatus.FAILED
                ),
                error_info=error_info,
                failure_count=counts.failure_count,
                retry_count=counts.retry_count,
                report_settings_fingerprint=counts.report_settings_fingerprint,
                extraction_fingerprint=self.extraction_fingerprint,
                suffix=lineage.suffix,
                scope=(
                    self.scope
                    if self.scope is not None
                    else (existing.scope if existing else None)
                ),
                file_path=lineage.file_path,
                text_unit_ids=lineage.text_unit_ids,
                source_digest=lineage.source_digest,
                # When the document was first registered (_written_by).
                created_at=existing.created_at if existing else None,
            )
            records.append(record)
        unrecorded = sorted(set(self._pending) - {r.doc_id for r in records})
        # Counted as an attempt of the document alone (unproductive_attempt),
        # so one that never produces a text unit is quarantined instead of
        # re-extracted on every run.
        unproductive = [
            unproductive_attempt(
                self._pending[doc_id],
                fingerprints.get(doc_id, self._pending[doc_id].attempted_hash or ""),
            )
            for doc_id in unrecorded
        ]
        self._put(records + unproductive)
        self.recorded_failed_doc_ids = [
            r.doc_id
            for r in records
            if r.status is DocStatus.FAILED and r.error_info not in _PARTLY_INDEXED
        ]
        for what, output, info, given_up in (
            ("Claim extraction", "claims", _CLAIMS_MISSING, claims_given_up),
            ("Gleaning", "refinements", _GLEANING_MISSING, gleaning_given_up),
        ):
            _warn_partly_indexed(
                what,
                output,
                [r.file_path or r.doc_id for r in records if r.error_info == info],
                given_up,
            )
        self.retrying_doc_ids = warn_retrying(records)
        self.claims_missing_doc_ids = sorted(claims_missing)
        self.gleaning_missing_doc_ids = sorted(gleaning_missing)
        if unproductive:
            logger.warning(
                "%d documents of the delta produced no lineage this run; their "
                "records stay PENDING, and the run counts as a death of each "
                "(its deaths so far in parentheses): the next run re-extracts them, "
                "or quarantines one once its deaths reach "
                "indexing.max_document_attempts: %s",
                len(unproductive),
                first_names(
                    f"{record.file_path or record.doc_id} ({record.attempt_count})"
                    for record in unproductive
                ),
            )


# --- the pipeline's incremental steps -----------------------------------------
# The document_loading stage diffs the corpus (``filter_to_delta``) and the
# indexing stage writes the delta (``index_delta``) or clears the registry of a
# reset (``clear_registry_namespaces``); both stages only delegate here.


def retired_scope_readings(value: str) -> tuple[list[str], bool]:
    """The source scopes a retired value may mean, and whether they differ.

    A URI is the scope as given. A ``~`` or ``.`` path is the old source
    directory, resolved the way the run resolves its own (``~``, ``..``,
    symlinks). An absolute path is that directory as given (a configured
    ``source_scope`` is stored so) and resolved: one directory. A bare value
    is either a ``source_scope`` name or a path relative to the working
    directory: two readings, of which only one may have records.
    """
    scope = value.strip()
    if "://" in scope:
        return [scope], False
    resolved = Path(scope).expanduser().resolve().as_posix()
    if scope[:1] in ("~", "."):
        return [resolved], False
    readings = list(dict.fromkeys([scope, resolved]))
    return readings, not scope.startswith("/") and len(readings) > 1


def unread_source_files(context: PipelineContext) -> list[str]:
    """The corpus files the run could not read: failed to parse or load,
    or skipped for a file type no loader reads. A delta never deletes
    their documents."""
    return [*context.failed_source_files, *context.skipped_source_files]


def unread_source_folders(context: PipelineContext, source_directory: Path) -> set[str]:
    """The relative paths of the failed corpus files, a folder that could not
    be listed among them: every stored document below one is kept (a file's
    path is above no document)."""
    relative = (
        relative_source_path(path, source_directory)
        for path in context.failed_source_files
    )
    return {path for path in relative if path is not None}


def unread_pre_parsed_files(
    recorded_paths: Mapping[str, str | None], source_directory: Path
) -> list[str]:
    """The pre-parsed files of ``recorded_paths`` (failed files, with the
    source path each records) that record none, relative to the corpus
    root: which documents they hold is unknown (``detect_delta``'s
    ``unread_files``)."""
    return sorted(
        relative_source_path(path, source_directory) or normalize_source_path(path)
        for path, recorded in recorded_paths.items()
        if recorded is None
    )


def run_registry_scope(
    config: Config,
    source_directory: Path,
    failed_source_files: list[str],
    recorded_paths: Mapping[str, str | None] | None = None,
) -> tuple[str, str, str, list[str]]:
    """The run's registry scope, namespace, source scope and failed files.

    The scope is the index namespace the run writes (``namespace`` +
    ``indexing.additional_suffix``, tagged with the index and label prefixes
    when they are not the defaults, see ``store_namespace_tag``) and the
    corpus source
    (``document_parsing.source_scope``, else the resolved source
    directory), so a run never deletes another tenant's or another
    corpus's documents. The source scope is also part of every document's
    registry key, so two corpora written to one namespace never share a
    record.

    Failed files are keyed the same way their documents would have been,
    so the delta never deletes what they indexed before. A corpus file is
    keyed by its path relative to the root. A pre-parsed ``Document`` JSON
    file (``recorded_paths``: each one the loader did not load, with the
    source path its JSON records, ``file_path``) is keyed by its own path,
    which keys its document when the JSON records a source path outside
    the root, and, when it records one, as its document is
    (``keyed_relative_path``: by that source path when it lies under the
    root); so is a document the loader refused (a filter key it does not
    take) or whose other fields do not validate. A file that records no
    source path (not JSON, no ``file_path``) may hold any stored document
    keyed by one: the delta keeps those of the scope too while such a file
    is unread (``detect_delta``'s ``unread_files``, see
    :func:`unread_pre_parsed_files`).
    """
    parsing = config.processing.document_parsing
    namespace = config_registry_namespace(config.indexing, parsing.namespace)
    root = source_directory
    source_scope = parsing.source_scope or root.as_posix()
    recorded = recorded_paths or {}
    keyed: list[str] = []
    for path in failed_source_files:
        own = relative_source_path(path, root) or normalize_source_path(path)
        keyed.append(own)
        if (source := recorded.get(path)) is not None:
            keyed.append(keyed_relative_path(source, root, own))
    failed_doc_ids = [
        compute_doc_id(relative, namespace, source_scope)
        for relative in dict.fromkeys(keyed)
    ]
    return (
        registry_scope(namespace, source_scope),
        namespace,
        source_scope,
        failed_doc_ids,
    )


def changes_source_scopes(
    source_scope: str, namespace: str, stored_scopes: Iterable[str]
) -> list[str]:
    """The spellings of ``source_scope`` a run of document changes
    (``insert_documents``, ``delete_documents``) may mean, in the order it
    picks one: the stored spellings of :func:`stored_source_scopes` (the
    scope as given first, as a corpus run with
    ``processing.document_parsing.source_scope`` keys its records). Only
    when the registry holds none, and ``source_scope`` is a directory of
    this host, the stored local scopes naming that directory once symlinks
    are followed: a corpus run with the default scope keys its records by
    its resolved source directory, and 0.3.0's ``insert_documents`` by the
    path as given.

    So the filesystem is read only for that fallback (and for the warning
    of :func:`_warn_about_copies_under_other_spellings`), and a path of
    another host is compared as a string.
    """
    spellings = stored_source_scopes(source_scope, namespace, stored_scopes)
    if spellings:
        return spellings
    return _same_directory_scopes(source_scope, namespace, stored_scopes)


def stored_scope_spelling(
    source_scope: str, namespace: str, stored_scopes: Iterable[str], changes: bool
) -> str:
    """The spelling of ``source_scope`` a run keys its registry lookups by:
    the first spelling the registry holds ``namespace``'s records under
    (:func:`stored_source_scopes`; for a run of document changes,
    :func:`changes_source_scopes`), else ``source_scope`` itself.

    The one rule for every lookup of a run (deduplication's preferences,
    the parses skipped for unchanged files, the diff): a lookup under
    another spelling than the diff's would miss the records the diff
    finds."""
    spellings = (changes_source_scopes if changes else stored_source_scopes)(
        source_scope, namespace, stored_scopes
    )
    return spellings[0] if spellings else source_scope


def run_stored_scopes(
    context: PipelineContext, store: DocStatusPort, scope: str, namespace: str
) -> list[str]:
    """The registry scopes of the run's index ``namespace``
    (``PipelineContext.registry_stored_scopes``): read once per run, by the
    first lookup that needs them (one projected registry read), and reused
    by every later one.

    Raises:
        DocStatusRegistryError: The registry cannot be read.
    """
    if context.registry_stored_scopes is None:
        try:
            stored = store.diff({}, scope=scope).stored_scopes
        except (DocStatusRegistryError, ConfigurationError):
            raise
        except Exception as e:
            raise DocStatusRegistryError(
                f"Doc-status registry: could not read the source scopes of index "
                f"namespace {namespace!r} ({error_name(e)})"
            ) from e
        context.registry_stored_scopes = list(stored)
    return context.registry_stored_scopes


def keyed_by_stored_spelling(
    config: Config,
    store: DocStatusPort,
    source_directory: Path,
    context: PipelineContext,
    changes: bool,
    held: bool,
    warn: bool = True,
) -> Config:
    """``config`` with its source scope respelled to the one the run keys
    its registry lookups by (:func:`stored_scope_spelling`).

    ``held`` tells that a lookup under the scope as given found a record:
    the registry holds the scope as given, which is then the spelling, with
    no read. Otherwise the namespace's stored scopes are read, once per run
    (:func:`run_stored_scopes`). ``warn`` names the respelling (once per
    run: the diff names it when no earlier lookup did).

    Raises:
        DocStatusRegistryError: The registry cannot be read.
    """
    if held:
        return config
    scope, namespace, source_scope, _ = run_registry_scope(config, source_directory, [])
    stored = run_stored_scopes(context, store, scope, namespace)
    return _respelled(
        config,
        source_scope,
        stored_scope_spelling(source_scope, namespace, stored, changes),
        changes,
        warn,
    )


def _respelled(
    config: Config, source_scope: str, spelling: str, changes: bool, warn: bool = True
) -> Config:
    """``config`` keyed by ``spelling``, the stored spelling of its
    ``source_scope`` (itself when they are the same)."""
    if spelling == source_scope:
        return config
    if warn:
        # The corpus was indexed under another spelling of its source (an
        # s3:// URI with or without a trailing slash; for a run of changes,
        # also its directory through a symlink): keyed by this one, the run
        # would index every document again beside the stored copies and
        # never delete those.
        logger.warning(
            "The registry holds this corpus under the source scope %r, another "
            "spelling of %r; using the stored spelling (%s to skip this check)",
            spelling,
            source_scope,
            (
                "pass it as source_scope"
                if changes
                else "set processing.document_parsing.source_scope to it"
            ),
        )
    return config.updated({"processing.document_parsing.source_scope": spelling})


def _same_directory_scopes(
    source_scope: str, namespace: str, stored_scopes: Iterable[str]
) -> list[str]:
    """The stored local scopes of ``namespace`` (sorted) naming the
    directory of this host ``source_scope`` names, once symlinks are
    followed; none when ``source_scope`` names none."""
    directory = _existing_directory(source_scope)
    if directory is None:
        return []
    return sorted(
        source
        for stored in set(stored_scopes)
        if (source := scope_source(stored, namespace)) is not None
        and _existing_directory(source) == directory
    )


def _warn_about_copies_under_other_spellings(
    source_scope: str, namespace: str, stored_scopes: Iterable[str]
) -> None:
    """Warn a run keyed by ``source_scope`` (the registry holds it: a
    corpus run's, or a run of changes' scope as given) that other stored
    local scopes name its directory: a document indexed under two of them
    (0.3.0's ``insert_documents`` keyed a path through a symlink as given,
    a corpus run by its resolved directory) is stored, and retrieved,
    twice."""
    held = _same_directory_scopes(source_scope, namespace, stored_scopes)
    others = [source for source in held if source != source_scope]
    if source_scope not in held or not others:
        return
    logger.warning(
        "The doc-status registry also holds records of index namespace %r under "
        "%s, which name the same directory as the source scope %r: a document "
        "indexed under more than one of them is stored twice. Delete the copies "
        "under the spelling no longer used (delete_documents with it as "
        "source_scope).",
        namespace,
        ", ".join(map(repr, others)),
        source_scope,
    )


def _existing_directory(source_scope: str) -> Path | None:
    """The directory of this host a local absolute ``source_scope`` names,
    symlinks followed; None for a URI, a name, or a path that is no
    directory here."""
    if not is_local_path_scope(source_scope) or not Path(source_scope).is_absolute():
        return None
    try:
        directory = Path(source_scope).resolve(strict=True)
    except (OSError, RuntimeError):
        return None
    return directory if directory.is_dir() else None


def _same_failure(
    existing: DocStatusRecord | None,
    content_hash: str,
    extraction_fingerprint: str | None,
    error_info: str | None = None,
) -> bool:
    """Whether ``existing`` recorded this content FAILED (for ``error_info``,
    if given) at the extraction settings of ``extraction_fingerprint``
    (``attempts.same_failure``)."""
    return (
        existing is not None
        # A partly indexed record holds no report settings.
        and same_failure(existing, content_hash, extraction_fingerprint, None)
        and (
            error_info is None
            or existing.error_info in _STORED_INFOS.get(error_info, {error_info})
        )
    )


def dedup_preferences(
    documents: list[Document],
    context: PipelineContext,
    config: Config,
    doc_status: Callable[[], DocStatusPort],
    source_directory: Path,
    changes: bool = False,
) -> tuple[Callable[[Document], bool], Callable[[Document], bool], Config]:
    """Which near-duplicate to keep: ``(indexed, failed)`` predicates, and
    ``config`` keyed by the stored spelling of its source scope
    (:func:`keyed_by_stored_spelling`), for the run's diff to key by too.

    The incremental diff treats a dropped document as deleted, so a new
    near-copy that happened to be kept would delete the indexed original and
    index itself instead. A document the registry holds as PROCESSED is
    therefore kept over one it does not, and one
    it holds as FAILED gives way to any other: a FAILED document may have used
    up its retries (``indexing.max_document_failures``), so keeping it over
    its copy would leave neither indexed. A FAILED record of a document
    indexed without some claims or gleaning (``_PARTLY_INDEXED``) counts as
    indexed: its graph is in the stores. A PENDING record (an interrupted run) is neither.
    The records are looked up under the spelling the diff keys by (for a run
    of ``changes``, symlinks followed): under another, none would be found.
    """
    unread = unread_source_files(context)
    keys: dict[int, str] = {}

    def lookup(config: Config) -> dict[str, DocStatusRecord]:
        _, _, source_scope, _ = run_registry_scope(config, source_directory, unread)
        for document in documents:
            assign_registry_source(document, source_scope)
            keys[id(document)] = document_doc_id(document)
        return store.get_many(set(keys.values()))

    try:
        store = doc_status()
        stored = lookup(config)
        respelled = keyed_by_stored_spelling(
            config, store, source_directory, context, changes, held=bool(stored)
        )
        if respelled is not config:
            stored = lookup(respelled)
    except DocStatusRegistryError:
        raise
    except Exception as e:
        raise DocStatusRegistryError(
            f"Doc-status registry: could not read it to deduplicate the "
            f"corpus ({error_name(e)})"
        ) from e

    def status(document: Document) -> DocStatus | None:
        record = stored.get(keys[id(document)])
        if record is None:
            return None
        if record.status is DocStatus.FAILED and record.error_info in _PARTLY_INDEXED:
            return DocStatus.PROCESSED
        return record.status

    def indexed(document: Document) -> bool:
        return status(document) is DocStatus.PROCESSED

    def failed(document: Document) -> bool:
        return status(document) is DocStatus.FAILED

    return indexed, failed, respelled


def run_extraction_fingerprint(
    store: DocStatusPort, scope: str, settings: ExtractionSettings
) -> str:
    """The extraction fingerprint a run in ``scope`` diffs with and records.

    The fingerprint the scope's last commit recorded while its settings
    match ``settings`` field by field (``cache_keys.changed_settings``: a
    field a newer version added still at its default is no change), so an
    upgrade that adds a setting does not re-extract the corpus; otherwise
    the fingerprint of ``settings``, and a WARNING names what changed.
    """
    stored = store.get_extraction_settings(scope)
    if stored is None:
        return settings.fingerprint
    fingerprint, recorded = stored
    changed = changed_settings(recorded, settings)
    if not changed:
        return fingerprint
    logger.warning(
        "The extraction settings changed since this corpus was last committed "
        "(%s); the documents extracted with the earlier settings are "
        "re-extracted",
        first_names(changed),
    )
    return settings.fingerprint


def _quarantined_on_reset(
    records: Iterable[DocStatusRecord],
    fingerprints: Mapping[str, str],
    max_attempts: int,
) -> dict[str, str]:
    """The corpus documents a reset skips, by doc id with their file paths:
    those recorded QUARANTINED for this content that the current
    ``indexing.max_document_attempts`` still quarantines. Quarantine is per
    content, as on an incremental run (``plan_attempts`` counts deaths per
    content hash): new extraction settings do not make the document stop
    killing the task.

    ``records`` is the reset's listing of the run's namespace
    (``_confirm_reset_of_other_scopes``), which holds every corpus
    document's record: a doc id is keyed by the namespace it is listed
    under (``doc_id_namespace``)."""
    quarantined = {
        record.doc_id: record.file_path or record.doc_id
        for record in records
        if record.doc_id in fingerprints
        and still_quarantined(record, fingerprints[record.doc_id], max_attempts)
    }
    if quarantined:
        logger.warning(
            "The reset skips %d quarantined documents (their processing "
            "killed the runs; edit them or raise "
            "indexing.max_document_attempts to retry them) and keeps their "
            "records: %s",
            len(quarantined),
            first_names(sorted(quarantined.values())),
        )
    return quarantined


def _namespace_records(
    doc_status: Callable[[], DocStatusPort], namespace: str, purpose: str
) -> list[DocStatusRecord]:
    """Every registry record of ``namespace``, read for ``purpose``.

    Raises:
        DocStatusRegistryError: The namespace cannot be read.
    """
    try:
        return doc_status().list_namespace(namespace)
    except (DocStatusRegistryError, ConfigurationError):
        raise
    except Exception as e:
        raise DocStatusRegistryError(
            f"Doc-status registry: could not read namespace {namespace!r} for "
            f"{purpose} ({error_name(e)})"
        ) from e


def other_source_scopes(
    doc_status: DocStatusPort, config: Config, source_directory: Path
) -> list[str]:
    """The source scopes besides the run's whose documents the run's index
    namespace holds: a reset rebuilds the namespace from the run's corpus
    and deletes them.

    Raises:
        DocStatusRegistryError: The namespace cannot be read.
    """
    _, namespace, source_scope, _ = run_registry_scope(config, source_directory, [])
    records = _namespace_records(lambda: doc_status, namespace, "the rebuild")
    return sorted(
        {
            _source_scope_of(r.scope, namespace)
            for r in records
            if not _same_source(r.scope, namespace, source_scope)
        }
    )


def recorded_source_scopes(context: PipelineContext, reset: bool) -> list[str] | None:
    """The source scopes whose documents the run's index namespace holds
    once the run commits, for its build record (``IndexBuildRecord.
    source_scopes``): the run's own while its corpus keeps a document, and
    the other scopes the registry diff read (``DocumentDelta.stored_scopes``)
    but those the run retires; a reset's alone. None without the registry
    (``context.incremental_scope`` unset)."""
    scope, delta = context.incremental_scope, context.incremental_delta
    if scope is None or delta is None:
        return None
    namespace = scope_namespace(scope) or scope
    own = scope_source(scope, namespace) or ""
    scopes: set[str] = set()
    if delta.new or delta.changed or delta.unchanged or delta.failed:
        scopes.add(own)
    if not reset:
        retired = {
            normalize_source_scope(r) for r in context.incremental_retired_scopes or ()
        }
        scopes |= {
            source
            for stored in delta.stored_scopes
            if stored != scope
            for source in [scope_source(stored, namespace)]
            if source and normalize_source_scope(source) not in retired
        }
    return sorted(scopes)


def _source_scope_of(scope: str | None, namespace: str) -> str:
    """The source scope of a record of ``namespace`` scoped ``scope``, to
    name it (``(no scope)`` for a record without one; the whole scope for a
    record a run of another namespace wrote, ``<namespace>|<source>``)."""
    if scope is None:
        return "(no scope)"
    return scope_source(scope, namespace) or scope


def corpus_is_seeds_only(documents: Sequence[Document]) -> bool:
    """Whether the run's corpus is its seed graphs alone: no source document
    reached it (an empty source directory), only seed shards."""
    return bool(documents) and all(is_seed_document(d) for d in documents)


def _same_source(record_scope: str | None, namespace: str, source_scope: str) -> bool:
    """Whether a record of ``record_scope`` is a record of the run's corpus:
    of ``namespace`` and a spelling of ``source_scope``
    (:func:`normalize_source_scope`: an ``s3://`` URI with or without a
    trailing slash), as an incremental run keys it
    (``stored_scope_spelling``).

    The callers pass the records of ``namespace``'s listing, each scoped
    ``namespace|source``, so the namespace check never fails there. It is
    defensive, and kept: without it a record of another namespace, or of a
    scope without a source part, would count as the run's own when the
    run's source scope normalises alike, and its documents would be
    deleted or kept by the wrong run."""
    source = scope_source(record_scope, namespace)
    return source is not None and (
        normalize_source_scope(source) == normalize_source_scope(source_scope)
    )


def _refuse_seeds_over_documents(
    records: Iterable[DocStatusRecord], source_scope: str
) -> None:
    """Fail a run of seed graphs alone while its scope holds documents.

    ``records`` are the scope's own records (of ``source_scope``, under any
    spelling of it). An empty corpus is a seed-only run only for a scope
    without documents (a new one, or a seed-only scope): for any other it
    is far likelier a volume not mounted yet or an S3 sync that copied
    nothing, and indexing the seeds alone would delete every document of
    the scope.

    Raises:
        PipelineStageError: ``records`` hold documents.
    """
    held = sorted(
        record.file_path or record.doc_id
        for record in records
        if not is_seed_path(record.file_path)
    )
    if not held:
        return
    raise PipelineStageError(
        f"No source document reached this run, only its seed graphs, but the "
        f"doc-status registry holds {len(held)} documents of source scope "
        f"{source_scope!r} ({first_names(held)}): "
        "indexing the seeds alone would delete them. Check that the corpus is "
        "in place (a volume not mounted, an S3 sync that copied nothing). To "
        "delete those documents, retire the scope from a run of another "
        f"scope (--retire-source-scope {source_scope}); to keep seeds in a "
        "scope of their own, give their runs a "
        "processing.document_parsing.source_scope of their own (a seed-only "
        "scope).",
        own_text=True,
    )


def _refuse_seeds_over_other_scopes(
    namespace: str, source_scope: str, documents: Sequence[str]
) -> None:
    """Fail a reset from seed graphs alone of a scope the registry holds no
    record of while ``documents`` (other source scopes) hold documents.

    A seed-only scope's reset has the seed records its earlier runs wrote;
    a scope without any is a corpus that never reached a run here, a moved
    or mistyped prefix (``s3://bucket/corpus`` for ``.../corpus2``) or a
    volume not mounted, and the reset would rebuild the namespace from the
    seeds alone, deleting every scope's documents.

    Raises:
        PipelineStageError: Always.
    """
    raise PipelineStageError(
        f"No source document reached this reset, only its seed graphs, and the "
        f"doc-status registry holds no record of source scope {source_scope!r} "
        f"but documents of source scope(s) {', '.join(documents)}: the reset "
        f"would rebuild index namespace {namespace!r} from the seeds alone and "
        "delete them. Check that the corpus is in place and its source scope "
        "is spelled as its earlier runs spelled it (a volume not mounted, an "
        "S3 sync that copied nothing, a moved or mistyped prefix). To rebuild "
        "the namespace from seeds alone, run the seed-only scope without "
        "indexing.reset first (it records its seeds), then reset it.",
        own_text=True,
    )


def _confirm_reset_of_other_scopes(
    doc_status: Callable[[], DocStatusPort],
    namespace: str,
    source_scope: str,
    confirm: Callable[[str], bool] | None,
    seeds_only: bool = False,
    other_namespaces: Sequence[str] = (),
) -> list[DocStatusRecord]:
    """Ask before a reset drops content the user may not expect to lose;
    returns the namespace's records, read once for the reset.

    A reset rebuilds the namespace from this run's corpus, so every other
    scope's records and artifacts go. The run's own records are those of any
    spelling of ``source_scope`` (``_same_source``). It asks ``confirm``
    first (the CLI's ``--confirm-reset`` or ``--yes`` answers it) whenever
    another scope holds records: its documents (another corpus folder or
    host indexed into the namespace), counted per scope in the question; its
    seed graph's shards (``seed_graphs/...``), a seed-only corpus; and, for
    ``seeds_only``, a run whose corpus is its seed graphs alone, of a scope
    that holds seed records of its own, the documents of the other scopes
    the rebuild from the seeds alone drops. It asks too when documents of
    the run name ``other_namespaces`` in their ``index`` (a pre-parsed
    ``Document`` JSON): the rebuild replaces those namespaces as well
    (``reset_namespaces``), whose write lease the run does not hold.
    ``None`` cannot ask: the run
    stops. A seed-only reset fails without asking when its scope holds
    documents itself (``_refuse_seeds_over_documents``) or holds no record
    while other scopes hold documents (``_refuse_seeds_over_other_scopes``):
    no answer makes either a seed-only scope's reset.

    Raises:
        ConfirmationDeclinedError: The reset is not confirmed.
        PipelineStageError: A seed-only reset of a scope with documents, or
            of a scope without records beside other scopes' documents.
        DocStatusRegistryError: The namespace cannot be read.
    """
    records = _namespace_records(doc_status, namespace, "the reset")
    own = [r for r in records if _same_source(r.scope, namespace, source_scope)]
    theirs = [r for r in records if not _same_source(r.scope, namespace, source_scope)]
    others = sorted(
        {
            _source_scope_of(r.scope, namespace)
            for r in theirs
            if is_seed_path(r.file_path)
        }
    )
    # A record without a scope (written before scopes were recorded) names
    # no other corpus: dropped and counted, not asked about.
    held = Counter(
        _source_scope_of(r.scope, namespace)
        for r in theirs
        if not is_seed_path(r.file_path) and r.scope is not None
    )
    documents = sorted(held)
    if seeds_only:
        _refuse_seeds_over_documents(own, source_scope)
        if documents and not own:
            _refuse_seeds_over_other_scopes(namespace, source_scope, documents)
    clauses = []
    if others:
        clauses.append(
            f"drops the seed graph documents of source scope(s) {', '.join(others)}"
        )
    counted = ", ".join(f"{scope} ({held[scope]})" for scope in documents)
    if documents and seeds_only:
        clauses.append(
            "rebuilds it from this run's seed graphs alone (no source document "
            "reached the run), dropping the documents of source scope(s) "
            f"{', '.join(documents)}"
        )
    elif documents:
        clauses.append(
            "rebuilds it from this run's corpus alone, dropping the documents "
            f"of source scope(s) {counted} (run those corpora again afterwards, "
            "or give each corpus its own namespace)"
        )
    if other_namespaces:
        clauses.append(
            f"also rebuilds index namespace(s) {', '.join(other_namespaces)}, "
            "which this run does not hold the write lease of, from the "
            "documents of this run whose index metadata names them: their "
            "stores keep only those documents and their other doc-status "
            "records are cleared"
        )
    if not clauses:
        return records
    question = (
        f"The reset of index namespace {namespace!r} {' and '.join(clauses)}; "
        "continue?"
    )
    if confirm is None:
        raise ConfirmationDeclinedError(
            f"{question} No one can confirm it (run-ingestion --confirm-reset " "does)"
        )
    if not confirm(question):
        raise ConfirmationDeclinedError(f"Reset cancelled: {question}")
    return records


def _dropped_on_reset(
    records: Iterable[DocStatusRecord],
    fingerprints: Mapping[str, str],
    namespace: str,
    source_scope: str,
) -> list[str]:
    """The doc ids of ``records`` (the namespace's, as the reset listed
    them) the reset drops: every record of a document not in the corpus
    (``fingerprints``), the run's own scope's and every other scope's alike,
    as ``clear_registry_namespaces`` deletes them once the rebuild is
    recorded. They are the reset's ``DocumentDelta.deleted``, so the run
    counts what it removes.

    A reset rebuilds the namespace from this run's corpus, so another
    scope's documents go with it, once confirmed
    (``_confirm_reset_of_other_scopes``); a WARNING names the other scopes
    whose documents it drops: their corpora must be ingested again to be
    answered from.
    """
    dropped = [r for r in records if r.doc_id not in fingerprints]
    others = Counter(
        _source_scope_of(r.scope, namespace)
        for r in dropped
        if not _same_source(r.scope, namespace, source_scope)
    )
    if others:
        logger.warning(
            "The reset rebuilds index namespace %r from this run's corpus "
            "alone and drops %d documents of other source scopes (%s): what "
            "only they stated is no longer answered from. Run each of those "
            "corpora again (without indexing.reset) to index them again, or "
            "give each corpus its own namespace "
            "(processing.document_parsing.namespace)",
            namespace,
            sum(others.values()),
            ", ".join(f"{scope}: {n}" for scope, n in sorted(others.items())),
        )
    return [r.doc_id for r in dropped]


def _seed_scope_records(
    store: DocStatusPort, delta: DocumentDelta, scope: str
) -> list[DocStatusRecord]:
    """The records of ``scope`` a run of seed graphs alone does not hold.

    A seeds-only corpus matches only its own scope's seed records (a doc id
    holds its source scope), so every other record of the scope is in the
    delta's ``deleted``, or ``failed`` for a file that failed to load: one
    read of those ids, not of the namespace.

    Raises:
        DocStatusRegistryError: The records cannot be read.
    """
    ids = [*delta.deleted, *delta.failed]
    if not ids:
        return []
    try:
        stored = store.get_many(ids)
    except DocStatusRegistryError:
        raise
    except Exception as e:
        raise DocStatusRegistryError(
            f"Doc-status registry: could not read the records of scope "
            f"{scope!r} for the seed-only run ({error_name(e)})"
        ) from e
    return [record for record in stored.values() if record.scope == scope]


def _warn_about_a_shared_seed(
    doc_status: Callable[[], DocStatusPort],
    documents: Sequence[Document],
    delta: DocumentDelta,
    namespace: str,
    scope: str,
) -> None:
    """Warn when a new scope imports a seed another scope already holds.

    Configured on two scopes of one namespace, a seed is imported twice:
    the same entities, but its edge weights count twice. A mistyped or
    moved source directory is the usual cause. Checked on a scope's first
    run only (no stored record has the run's scope), from the seed names of
    the shards' paths.
    """
    if scope in delta.stored_scopes or not delta.stored_scopes:
        return
    names = {
        str(document.metadata.get(SEED_FILTER_KEY))
        for document in documents
        if is_seed_document(document)
    }
    if not names:
        return
    held: dict[str, set[str]] = defaultdict(set)
    for record in _namespace_records(doc_status, namespace, "the seed check"):
        if record.scope != scope and is_seed_path(record.file_path):
            name = (record.file_path or "").split("/")[1]
            if name in names:
                held[name].add(_source_scope_of(record.scope, namespace))
    for name, scopes in sorted(held.items()):
        logger.warning(
            "Seed graph %r is already imported by source scope(s) %s of index "
            "namespace %r; this new scope imports it again, so its edge "
            "weights count twice. If the source directory moved or is "
            "mistyped, fix it (or retire the old scope with "
            "--retire-source-scope); else configure the seed on one scope.",
            name,
            ", ".join(sorted(scopes)),
            namespace,
        )


def filter_to_delta(
    documents: list[Document],
    context: PipelineContext,
    config: Config,
    doc_status: Callable[[], DocStatusPort],
    source_directory: Path,
    confirm: Callable[[str], bool] | None = None,
    confirm_deletions: Callable[[str], bool] | None = None,
    guard_reset_deletions: bool = False,
    deletions: Mapping[str, bool] | None = None,
    read_unparsed: ReadUnparsed | None = None,
    deduplicated: Sequence[Document] = (),
    recorded_paths: Mapping[str, str | None] | None = None,
    last_delta: DocumentDelta | None = None,
) -> tuple[list[Document], int]:
    """Keep only new/changed documents per the DynamoDB doc-status registry.

    Also stashes the computed delta + fingerprints on the context so the
    IndexingStage can prune stale artifacts, propagate deletions, and record
    per-document lineage (the full incremental commit path). A reset asks
    ``confirm`` first when it drops another scope's seed graph documents
    (see ``_confirm_reset_of_other_scopes``); a run that would delete more
    than ``indexing.max_deletion_share`` of its scope's documents asks
    ``confirm_deletions`` (see ``_confirm_mass_deletion``), and so does a
    reset the pipeline set to add an artifact the namespace lacks
    (``guard_reset_deletions``): a rebuild deletes every stored document of
    the scope gone from the corpus, and the user asked for no reset.

    ``deletions`` makes the run a set of document changes
    (``DataIngestionPipeline.insert_documents`` / ``delete_documents``): its
    documents are added or updated, the documents of the scope with these
    relative paths (ids) are deleted, and the scope's other documents are
    kept (``DocumentChanges``); no mass deletion is asked for the ids the
    caller named. Each id is mapped to whether the last run of this pipeline
    id deleted it already. ``last_delta`` is that run's: what it left
    unfinished and this one does not name is warned about
    (:func:`_warn_about_unfinished_changes`). Such a run cannot reset.
    ``deduplicated`` are the documents ``processing.deduplicate`` dropped as
    copies: those the registry holds are deleted in either kind of run (a
    document updated to a copy of another loses its earlier text), and the
    deletion question counts them apart from the files gone from the corpus.
    ``recorded_paths`` are the pre-parsed files the loader did not load, with
    the source path each records: the delta keeps what they may hold
    (:func:`run_registry_scope`).

    An unparsed document (its file's source digest is its record's, see
    ``source_parsing``) the run processes after all is read by
    ``read_unparsed`` before any attempt opens, so the attempt and the
    commit record the hash of the text read. The unchanged documents'
    records get their source digest when they lack it
    (:func:`record_source_digests`).

    Raises :class:`DocStatusRegistryError` when the registry cannot be
    read, and :class:`DocumentNotFoundError` when a deletion names a
    document the scope does not hold. There is no safe fallback: without a delta the indexing stage
    takes the full-rebuild path, which replaces the suffix's live index
    content with this run's documents and never records them, so other
    scopes' documents would be lost and every later run would rebuild.
    """
    scope, namespace, source_scope, failed_doc_ids = run_registry_scope(
        config, source_directory, unread_source_files(context), recorded_paths
    )
    changes = (
        None
        if deletions is None
        else DocumentChanges(
            delete={
                compute_doc_id(given, namespace, source_scope): given
                for given in deletions
            },
            deleted=frozenset(
                compute_doc_id(given, namespace, source_scope)
                for given, deleted in deletions.items()
                if deleted
            ),
        )
    )
    if changes is not None and config.indexing.reset:
        raise ConfigurationError(
            "This run would rebuild the index namespace from its documents "
            "alone (indexing.reset, or a methodology of indexing.methodologies "
            "the namespace does not hold yet, which a rebuild adds): a run of "
            "document changes (insert_documents, delete_documents) cannot; "
            "run the whole corpus with DataIngestionPipeline.run instead"
        )
    # Fails before any registry read or write when the run would retire
    # its own scope.
    retired = retired_scope_groups(
        config.indexing.retire_source_scopes,
        source_scope,
        namespace,
        retired_scope_readings,
    )
    for document in [*documents, *deduplicated]:
        assign_registry_source(document, source_scope)
    copies = frozenset(document_doc_id(document) for document in deduplicated)
    if changes is not None:
        changes = replace(changes, copies=copies)
    settings = extraction_settings(config)
    context.incremental_extraction_settings = settings
    context.incremental_extraction_fingerprint = settings.fingerprint
    seeds_only = corpus_is_seeds_only(documents)
    if config.indexing.reset:
        # Before any write: the reset may drop another scope's seed graph,
        # or, from seeds alone, every document, or rebuild a namespace whose
        # lease the run does not hold.
        other_namespaces = _other_rebuilt_namespaces(config, documents, namespace)
        records = _confirm_reset_of_other_scopes(
            doc_status,
            namespace,
            source_scope,
            confirm,
            seeds_only,
            other_namespaces,
        )
        if other_namespaces:
            logger.warning(
                "The reset of index namespace %r also rebuilds index "
                "namespace(s) %s from the documents of this run whose index "
                "metadata names them (confirmed): their stores keep only those "
                "documents",
                namespace,
                ", ".join(other_namespaces),
            )
        fingerprints = fingerprint_documents(documents)
        if guard_reset_deletions:
            _confirm_mass_deletion(
                _reset_deletions(records, fingerprints, namespace, source_scope),
                config.indexing.max_deletion_share,
                source_scope,
                confirm_deletions,
                copies,
            )
        # A reset rebuilds the namespace from the whole corpus and then
        # replaces the registry's records, so every document is new: diffing
        # against the registry here would rebuild from the delta alone and
        # lose the unchanged documents. Quarantined ones stay skipped: they
        # would kill the reset as they killed the runs that quarantined them.
        quarantined = _quarantined_on_reset(
            records, fingerprints, config.indexing.max_document_attempts
        )
        if quarantined:
            documents = [
                document
                for document in documents
                if document_doc_id(document) not in quarantined
            ]
        documents = _read_unparsed(documents, fingerprints, read_unparsed)
        context.incremental_delta = DocumentDelta(
            new=[doc_id for doc_id in fingerprints if doc_id not in quarantined],
            deleted=_dropped_on_reset(records, fingerprints, namespace, source_scope),
        )
        # The quarantined documents' records are kept (clear_registry_namespaces).
        context.incremental_fingerprints = fingerprints
        context.incremental_scope = scope
        logger.info(
            "Incremental filter skipped (indexing.reset): processing all "
            "%d documents",
            len(documents),
        )
        if retired:
            logger.info(
                "indexing.retire_source_scopes ignored: the reset clears "
                "every record"
            )
        return documents, 0

    def keyed_by(spelling: str) -> tuple[list[Document], int]:
        """The run keyed by ``spelling``, the stored spelling of its scope
        (a lookup earlier in the run passes ``config`` keyed by it already,
        see dedup_preferences)."""
        return filter_to_delta(
            documents,
            context,
            _respelled(config, source_scope, spelling, changes is not None),
            doc_status,
            source_directory,
            confirm,
            confirm_deletions,
            deletions=deletions,
            read_unparsed=read_unparsed,
            deduplicated=deduplicated,
            recorded_paths=recorded_paths,
            last_delta=last_delta,
        )

    # Stored scopes an earlier lookup of the run read (the parsing stage's):
    # keyed by their spelling before the diff, which is then read once.
    if context.registry_stored_scopes is not None:
        spelling = stored_scope_spelling(
            source_scope,
            namespace,
            context.registry_stored_scopes,
            changes is not None,
        )
        if spelling != source_scope:
            return keyed_by(spelling)
    try:
        store = doc_status()
        extraction = run_extraction_fingerprint(store, scope, settings)
        context.incremental_extraction_fingerprint = extraction
        delta, fingerprints = detect_delta(
            documents,
            store,
            scope=scope,
            failed_doc_ids=failed_doc_ids,
            max_failures=config.indexing.max_document_failures,
            max_attempts=config.indexing.max_document_attempts,
            retired_scopes=retired,
            extraction_fingerprint=extraction,
            changes=changes,
            report_settings_fingerprint=report_settings_fingerprint(config),
            unread_files=unread_pre_parsed_files(
                recorded_paths or {}, source_directory
            ),
            unread_folders=unread_source_folders(context, source_directory),
        )
    except (DocStatusRegistryError, ConfigurationError, DocumentNotFoundError):
        raise
    except Exception as e:
        raise DocStatusRegistryError(
            f"Doc-status registry: could not diff the corpus against the "
            f"registry ({error_name(e)}). Incremental indexing needs "
            "the registry; fix it and re-run, or turn incremental indexing off "
            "(providers.doc_status.enabled: false) to "
            "run without it."
        ) from e
    context.registry_stored_scopes = list(delta.stored_scopes)
    spelling = stored_scope_spelling(
        source_scope, namespace, delta.stored_scopes, changes is not None
    )
    if spelling != source_scope:
        return keyed_by(spelling)
    _warn_about_copies_under_other_spellings(
        source_scope, namespace, delta.stored_scopes
    )
    # Before any write, under the stored spelling of the scope.
    if seeds_only:
        _refuse_seeds_over_documents(
            _seed_scope_records(store, delta, scope), source_scope
        )
    # A run of changes deletes what its caller named unasked; the copies
    # deduplication dropped are asked about as in a corpus run.
    _confirm_mass_deletion(
        (
            delta
            if changes is None
            else delta.model_copy(
                update={
                    "deleted": [d for d in delta.deleted if d not in changes.delete]
                }
            )
        ),
        config.indexing.max_deletion_share,
        source_scope,
        confirm_deletions,
        copies,
        batch=changes is not None,
    )
    _warn_about_a_shared_seed(doc_status, documents, delta, namespace, scope)
    if changes is not None and last_delta is not None:
        _warn_about_unfinished_changes(
            store,
            last_delta,
            {*fingerprints, *changes.delete, *changes.copies},
            context.pipeline_id,
        )
    to_read = set(delta.to_process)
    documents = _read_unparsed(
        documents,
        fingerprints,
        read_unparsed,
        lambda document: document_doc_id(document) in to_read,
    )
    context.incremental_delta = delta
    context.incremental_fingerprints = fingerprints
    context.incremental_scope = scope
    context.incremental_retired_scopes = list(config.indexing.retire_source_scopes)
    open_attempts(
        store,
        delta,
        fingerprints,
        scope=scope,
        suffix=resolve_namespace(config, None),
        file_paths={
            document_doc_id(document): document.metadata.get(RELATIVE_PATH_KEY)
            or document.file_path
            for document in documents
        },
        written_by=context.pipeline_id,
    )
    record_source_digests(store, documents, delta, context.pipeline_id)
    if not config.processing.document_parsing.source_scope:
        _warn_about_other_local_scopes(
            store,
            delta,
            scope,
            namespace,
            [s for group in retired for s in group.scopes],
        )
    if delta.is_empty:
        logger.info("Incremental: no new/changed documents detected")
    to_process = filter_documents_to_process(documents, delta)
    skipped = len(documents) - len(to_process)
    logger.info(
        "Incremental filter: %d to process, %d unchanged (skipped), %d deleted, "
        "%d deferred",
        len(to_process),
        skipped,
        len(delta.deleted),
        len(delta.deferred),
    )
    return to_process, skipped


# Reads the unparsed documents a predicate selects, in place in a list:
# the list, and the content hash of each read one by registry id
# (``source_parsing.SourceFileParser.read_unparsed``).
ReadUnparsed = Callable[
    [list[Document], Callable[[Document], bool]],
    tuple[list[Document], dict[str, str]],
]


def _read_unparsed(
    documents: list[Document],
    fingerprints: dict[str, str],
    read_unparsed: ReadUnparsed | None,
    selected: Callable[[Document], bool] = lambda _: True,
) -> list[Document]:
    """``documents`` with the unparsed ones ``selected`` accepts read, their
    fingerprints the hashes of the texts read. Without a reader an unparsed
    document cannot be processed: ``DataProcessingError``."""
    if not any(is_unparsed(d) and selected(d) for d in documents):
        return documents
    if read_unparsed is None:
        raise DataProcessingError(
            "The run processes documents whose source files it did not parse "
            "and has no parser to read them"
        )
    documents, hashes = read_unparsed(documents, selected)
    fingerprints.update(hashes)
    return documents


def record_source_digests(
    store: DocStatusPort,
    documents: Sequence[Document],
    delta: DocumentDelta,
    written_by: str | None = None,
) -> int:
    """Give the PROCESSED records of the unchanged documents the source
    digest their file has now (``SOURCE_DIGEST_KEY``) where they hold
    another or none (a record of an earlier release, or a parser upgrade
    that left the text as it was), so the next run need not parse them.
    One batched read and write; returns how many it updated."""
    unchanged = set(delta.unchanged)
    digests = {
        doc_id: digest
        for document in documents
        if (doc_id := document_doc_id(document)) in unchanged
        and isinstance(digest := document.metadata.get(SOURCE_DIGEST_KEY), str)
        and not is_unparsed(document)
    }
    if not digests:
        return 0
    stale = [
        record.model_copy(update={"source_digest": digests[doc_id]})
        for doc_id, record in store.get_many(digests).items()
        if record.status is DocStatus.PROCESSED
        and record.source_digest != digests[doc_id]
    ]
    if stale:
        check_write_fence()
        store.put_many(_written_by(stale, written_by))
        logger.info(
            "Recorded the source digest of %d unchanged documents (their files "
            "are not parsed again while it holds)",
            len(stale),
        )
    return len(stale)


def _warn_about_unfinished_changes(
    store: DocStatusPort,
    last_delta: DocumentDelta,
    named: Collection[str],
    pipeline_id: str,
) -> None:
    """Name the documents the last run of ``pipeline_id`` (``last_delta``)
    left unfinished that this run of document changes does not mention
    (``named``: registry doc ids). It was interrupted, and their records are
    still the ``PENDING`` ones it wrote before it changed the stores.

    They are not finished unasked: the caller named other documents, and
    one of them may be live again (then another run wrote its record, and it
    is not listed)."""
    others = {*last_delta.to_process, *last_delta.deleted}.difference(named)
    if not others:
        return
    unfinished = sorted(
        record.file_path or record.doc_id
        for record in store.get_many(sorted(others)).values()
        if record.status is DocStatus.PENDING and record.written_by == pipeline_id
    )
    if unfinished:
        logger.warning(
            "The last run of pipeline id '%s' did not finish documents this "
            "call does not name: %s. They stay as it left them (deleted or "
            "indexed in part, or not at all) until a call names them again, "
            "or their corpus is run again",
            pipeline_id,
            first_names(map(repr, unfinished)),
        )


def _reset_deletions(
    records: Iterable[DocStatusRecord],
    fingerprints: Mapping[str, str],
    namespace: str,
    source_scope: str,
) -> DocumentDelta:
    """What a reset deletes of the run's scope, as a delta for
    ``_confirm_mass_deletion``: its stored documents (seed graph shards
    aside) whose files are not in the corpus, of all it holds."""
    own = [
        record
        for record in records
        if _same_source(record.scope, namespace, source_scope)
        and not is_seed_path(record.file_path)
    ]
    return DocumentDelta(
        deleted=[r.doc_id for r in own if r.doc_id not in fingerprints],
        scope_documents=len(own),
    )


# A scope holding fewer documents is never checked against
# indexing.max_deletion_share: removing a few files from a small corpus is
# routine, and its share swings by whole tens of percent.
MASS_DELETION_MIN_DOCUMENTS = 10


def _confirm_mass_deletion(
    delta: DocumentDelta,
    max_share: float | None,
    source_scope: str,
    confirm: Callable[[str], bool] | None,
    copies: Collection[str] = (),
    batch: bool = False,
) -> None:
    """Ask before a run deletes more than ``max_share`` of its scope's
    documents.

    A file gone from the corpus reads deleted, and so does every file of a
    partial S3 sync, an expired prefix or a volume not mounted: the run
    would remove what only they stated. The share is of the scope's
    records the diff read (``DocumentDelta.scope_documents``), in both
    counts without seed graph shards (``DocumentDelta.seed_deleted``: the
    configuration removes those, and a large seed graph's shards would
    dilute the share); a retired scope's records
    (``DocumentDelta.retired``) were asked for, and files the run could not
    read are kept, not deleted. A scope of fewer than
    ``MASS_DELETION_MIN_DOCUMENTS`` documents, or ``max_share`` ``None`` or
    1.0, is not checked. The question tells the documents whose files are
    gone from the ``copies`` (doc ids) ``processing.deduplicate`` dropped,
    whose text is in the corpus, or in the batch of a run of document
    changes (``batch``). ``confirm`` answers (``--confirm-deletions``,
    ``UKR_CONFIRM_DELETIONS=1`` or ``--yes``, or
    ``DataIngestionPipeline(confirm_deletions=...)``); ``None`` cannot, and
    the run stops before it writes.

    Raises:
        ConfirmationDeclinedError: The deletion is not confirmed.
    """
    if max_share is None or max_share >= 1.0:
        return
    # Seed shards follow processing.seed_graphs, not the corpus files.
    uncounted = set(delta.retired) | set(delta.seed_deleted)
    deleted = sum(1 for doc_id in delta.deleted if doc_id not in uncounted)
    total = delta.scope_documents
    if total < MASS_DELETION_MIN_DOCUMENTS or deleted / total <= max_share:
        return
    dropped = sum(
        1 for doc_id in delta.deleted if doc_id not in uncounted and doc_id in copies
    )
    if dropped:
        gone = deleted - dropped
        why = (
            (
                f"{gone} have no file in the corpus (a partial sync or a "
                "missing volume looks the same) and "
                if gone
                else ""
            )
            + f"{dropped} are near-copies processing.deduplicate dropped, "
            + ("sent in this batch" if batch else "whose files are in the corpus")
            + " (a higher "
            "processing.deduplicate_similarity_threshold keeps near-copies, "
            "not identical ones); what "
            "only they stated is removed from the index; continue?"
        )
    else:
        why = (
            "their files are not in the corpus, and what only they stated is "
            "removed from the index. A partial sync or a missing volume looks "
            "the same; continue?"
        )
    question = (
        f"This run deletes {deleted} of the {total} documents the doc-status "
        f"registry holds for source scope {source_scope!r} "
        f"({deleted / total:.0%}, over indexing.max_deletion_share "
        f"{max_share:g}): {why}"
    )
    if confirm is None:
        raise ConfirmationDeclinedError(
            f"{question} No one can confirm it (run-ingestion "
            "--confirm-deletions does, or DataIngestionPipeline("
            "confirm_deletions=...) from Python)"
        )
    if not confirm(question):
        raise ConfirmationDeclinedError(f"Deletion cancelled: {question}")
    logger.warning(
        "Deleting %d of the %d documents of source scope %r (confirmed)",
        deleted,
        total,
        source_scope,
    )


def _written_by(
    records: Iterable[DocStatusRecord], pipeline_id: str | None
) -> list[DocStatusRecord]:
    """``records`` stamped as the run writes them: with its pipeline id
    (None: unknown, as a record written before the field existed), the
    time (``updated_at``, UTC ISO 8601) and, for a record first registered
    now, ``created_at``. Every record a run writes goes through here, so
    ``run-describe --documents`` can say when."""
    now = datetime.now(UTC).isoformat(timespec="seconds")
    return [
        record.model_copy(
            update={
                "written_by": pipeline_id,
                "updated_at": now,
                "created_at": record.created_at or now,
            }
        )
        for record in records
    ]


def open_attempts(
    store: DocStatusPort,
    delta: DocumentDelta,
    fingerprints: Mapping[str, str],
    *,
    scope: str | None = None,
    suffix: str = DEFAULT_NAMESPACE,
    file_paths: Mapping[str, str | None] | None = None,
    written_by: str | None = None,
) -> None:
    """Open an attempt on every document the run processes (``delta.to_process``).

    Called before the first stage that processes them: by the
    document_loading stage right after the diff, and by a run resumed after
    it. Each record gets ``attempts.opened_attempt`` (an attempt a dead run
    left open is counted first); a new document gets a ``PENDING`` record
    without text units, under the run's ``scope``, so a run that dies before
    the indexing stage still counts against it. Status, content hash and
    text units of a stored record are kept: the diff, the failure count and
    the removal read them as before. Every record is stamped
    ``written_by`` (the run's pipeline id). One batched read and write.
    """
    check_write_fence()
    batch = delta.to_process
    if not batch:
        return
    stored = store.get_many(batch)
    paths = file_paths or {}
    store.put_many(
        _written_by(
            [
                opened_attempt(
                    stored.get(doc_id)
                    or DocStatusRecord(
                        doc_id=doc_id,
                        content_hash=PENDING_CONTENT_HASH,
                        status=DocStatus.PENDING,
                        error_info=_WRITE_AHEAD_INFO,
                        suffix=suffix,
                        scope=scope,
                        file_path=paths.get(doc_id),
                    ),
                    fingerprints[doc_id],
                    len(batch),
                )
                for doc_id in batch
            ],
            written_by,
        )
    )


def close_attempts(
    store: DocStatusPort,
    delta: DocumentDelta,
    fingerprints: Mapping[str, str],
    written_by: str | None = None,
) -> int:
    """Close the attempts :func:`open_attempts` opened for ``delta``.

    Called whenever the run ends in the process (it finished, a stage
    failed, or it was stopped): only a run that died leaves its attempts
    open, so only deaths count toward quarantine. Records the run committed
    are new and have none. The records are stamped ``written_by``. Returns
    how many it closed.
    """
    if not delta.to_process:
        return 0
    check_write_fence()
    stored = store.get_many(delta.to_process)
    still_open = [
        closed_attempt(record)
        for doc_id, record in stored.items()
        if record.attempt_batch is not None
        and record.attempted_hash == fingerprints.get(doc_id)
    ]
    if still_open:
        store.put_many(_written_by(still_open, written_by))
    return len(still_open)


def delta_still_applies(
    store: DocStatusPort,
    delta: DocumentDelta,
    fingerprints: Mapping[str, str],
    max_attempts: int,
    extraction_fingerprint: str | None = None,
    scope: str | None = None,
    pipeline_id: str | None = None,
    max_failures: int | None = None,
    retired: Iterable[str] = (),
    report_settings_fingerprint: str | None = None,
) -> bool:
    """Whether a resumed run may index ``delta`` as it was computed.

    Every document the delta processes holds the attempt its run opened
    (``attempted_hash`` at its content) until a commit replaces the record
    with one of that content. A record that is gone (another run found the
    document deleted) or holds other content (another run indexed another
    version) means indexing the delta would undo what that run did. Redoing
    a commit of the same content is idempotent, so a stage of a finished
    pipeline can be re-run. A document whose open attempt shows the last run
    died, with the deaths now at ``max_attempts``, needs the plan of a new
    diff (``attempts.plan_attempts``), or the resumed runs would keep dying
    on the same delta. Likewise a document recorded FAILED at its content
    ``max_failures`` times since (``attempts.still_excluded``, at the run's
    settings): a new diff skips it, the resumed runs would retry it for ever.

    A finished pipeline id run again restores its delta too, so three
    more checks catch another pipeline id's runs since: a record of the
    delta another pipeline id wrote (``written_by``; the run opened an
    attempt on every one, so only another run's write replaces its id,
    e.g. one that left the document PENDING or FAILED under other
    settings), a document of the delta committed at its content under
    other ``extraction_fingerprint`` settings, and a diff of
    ``fingerprints`` in ``scope`` that classifies a document outside the
    delta new, changed or deleted. A record without a writer (written
    before the field existed) counts as another pipeline id's unless it is
    PROCESSED at the delta's content without an open attempt, which is left
    to the other checks
    (the settings check too, for a document the delta re-extracts for a
    settings change). A run resumed after its own kill passes them all:
    only it wrote these records since.

    A document the delta deletes whose record another pipeline id (or a
    release without writers) wrote in another scope than the delta's, and
    not in one of the ``retired`` values (``indexing.retire_source_scopes``
    the delta applied), was indexed there since: an interrupted reset of
    this scope moved that scope's record here, a run of this scope deleted
    it, and a run of the other scope indexed it again. Deleting it would
    remove that scope's live document.

    ``delta.pending`` is brought up to date when the delta applies: another
    pipeline id's run may have been interrupted since, or have finished what
    was unfinished, which changes none of the delta's own documents.
    """
    stored = store.get_many(delta.to_process)
    for doc_id in delta.to_process:
        record = stored.get(doc_id)
        content_hash = fingerprints.get(doc_id)
        if record is None or content_hash is None:
            return False
        if pipeline_id is not None and record.written_by != pipeline_id:
            if record.written_by is not None:
                return False
            # No writer: a release before the field wrote it. A PROCESSED
            # record at this content is left to the other checks (this
            # pipeline's own commit, say); one at other content is another
            # run's commit of another version since, and one PENDING, FAILED
            # or with an open attempt an unfinished run's, maybe another
            # pipeline id's.
            if (
                record.status is not DocStatus.PROCESSED
                or record.attempt_batch is not None
                or record.content_hash != content_hash
            ):
                return False
        if content_hash not in (record.attempted_hash, record.content_hash):
            return False
        # Committed at this content by a run with other extraction settings
        # (another pipeline id): its artifacts are not this delta's, and a
        # document the delta has as new would be indexed over them. One the
        # delta re-extracts for a settings change is still at the earlier
        # settings unless a run without a writer committed it since.
        if (
            record.status is DocStatus.PROCESSED
            and record.content_hash == content_hash
            and (
                doc_id not in delta.settings_changed
                or (pipeline_id is not None and record.written_by is None)
            )
            and settings_changed(record.extraction_fingerprint, extraction_fingerprint)
        ):
            return False
        deaths, _ = settled_attempts(record, content_hash)
        if record.attempt_batch is not None and deaths >= max_attempts:
            return False
        if max_failures is not None and still_excluded(
            record,
            content_hash,
            extraction_fingerprint,
            max_failures,
            report_settings_fingerprint,
        ):
            return False
    # Kept because its file could not be read, and another run began to
    # remove it since: a new diff finishes that removal (detect_delta).
    if delta.failed and any(
        record.removing for record in store.get_many(delta.failed).values()
    ):
        return False
    if scope is not None and delta.deleted:
        namespace = scope_namespace(scope)
        expected = {scope} | {
            registry_scope(namespace, normalize_source_scope(reading))
            for value in retired
            for reading in retired_scope_readings(value)[0]
            if namespace is not None
        }
        for record in store.get_many(delta.deleted).values():
            # No writer (a release before the field) is unknown, not this
            # pipeline id: the other scope's run may have indexed it.
            if record.scope not in expected and record.written_by != pipeline_id:
                return False
    # And every other document of the scope reads as the delta classified
    # it: another pipeline id may have indexed, deleted or re-extracted one
    # since (a finished pipeline run again restores its own delta).
    if scope is not None:
        fresh = store.diff(
            dict(fingerprints),
            scope=scope,
            extraction_fingerprint=extraction_fingerprint,
        )
        # The seed shards the diff kept for a settings change (detect_delta),
        # told by their recorded paths: the run has no documents here.
        if fresh.settings_changed:
            keep_seed_settings_unchanged(
                fresh,
                [
                    doc_id
                    for doc_id, record in store.get_many(fresh.settings_changed).items()
                    if is_seed_path(record.file_path)
                ],
            )
        known = {
            *delta.new,
            *delta.changed,
            *delta.deleted,
            *delta.deferred,
            *delta.quarantined,
            *delta.failed,
            *delta.kept,
        }
        moved = {*fresh.new, *fresh.changed, *fresh.deleted} - known
        if moved:
            # Not a document still failing on this content (left unchanged
            # after max_document_failures, see detect_delta).
            records = store.get_many(sorted(moved & set(fresh.changed)))
            moved -= {
                doc_id
                for doc_id, record in records.items()
                if record.status is DocStatus.FAILED
                and record.content_hash == fingerprints.get(doc_id)
            }
        if moved:
            return False
        delta.pending = fresh.pending
    return True


def _warn_about_other_local_scopes(
    store: DocStatusPort,
    delta: DocumentDelta,
    scope: str,
    namespace: str,
    retired: list[str],
) -> None:
    """Name the other local source directories of the run's namespace.

    Only a run whose scope defaulted to its source directory gets here, and
    it warns when it has new documents: that is what a moved corpus looks
    like. A changed document whose record no run committed (the PENDING
    record of a refused or failed first run here) counts as new. The
    records stay: a directory that is missing here may be another host's
    corpus sharing the registry, so only the user can tell a move from a
    second corpus. Uses the scopes the diff already read.
    """
    others = other_local_scopes(delta, scope, namespace, retired)
    if not others:
        return
    if not delta.new and not (
        delta.changed
        and any(
            record.status is DocStatus.PENDING and record.extraction_fingerprint is None
            for record in store.get_many(delta.changed).values()
        )
    ):
        return
    logger.warning(
        "The doc-status registry also holds records of index namespace %r "
        "under other local source directories: %s. Other corpora sharing "
        "the namespace (the console's folders) keep their documents and "
        "need nothing. If this corpus was moved from one of them, its old "
        "records keep the previous content indexed: run once with the old "
        "directory in indexing.retire_source_scopes (the console's Settings, "
        "or run-ingestion --retire-source-scope <old directory>) to remove it.",
        namespace,
        ", ".join(others),
    )


def reset_namespaces(
    config: Config, context: PipelineContext, text_units: list[TextUnit]
) -> set[str]:
    """The registry namespaces a reset rebuilds.

    The full build replaces the suffixes of the run's text units under
    ``indexing.additional_suffix`` (in the stores the configured prefixes
    name); the run's own namespace (its registry scope, else the configured
    ``namespace``) is always included.
    """
    namespaces = {
        config_registry_namespace(config.indexing, BaseIndexer.get_suffix(unit))
        for unit in text_units
    }
    namespaces.add(
        scope_namespace(context.incremental_scope)
        or config_registry_namespace(
            config.indexing, config.processing.document_parsing.namespace
        )
    )
    return namespaces


def _other_rebuilt_namespaces(
    config: Config, documents: Iterable[Document], namespace: str
) -> list[str]:
    """The registry namespaces besides the run's ``namespace`` that a reset
    of ``documents`` rebuilds: those their ``index`` metadata names (a
    pre-parsed ``Document`` JSON's own), as :func:`reset_namespaces` reads
    them from the documents' text units.

    Raises:
        ConfigurationError: An ``index`` value is no safe name.
    """
    return sorted(
        {
            config_registry_namespace(
                config.indexing,
                index_suffix(document.metadata.get(Constants.INDEX.value)),
            )
            for document in documents
        }
        - {namespace}
    )


def clear_registry_namespaces(
    doc_status: Callable[[], DocStatusPort],
    namespaces: set[str],
    keep: Collection[str] = (),
) -> None:
    """Delete the registry records of ``namespaces`` but ``keep`` (reset path).

    A reset rebuilt the namespaces from the corpus and recorded its
    documents (``keep``); the other records describe documents the rebuild
    replaced. Only those namespaces: other index suffixes sharing the table
    keep their records, which still describe their intact stores. Each
    namespace is its own registry partition (``DocStatusPort.list_namespace``).

    The registry adapters raise :class:`DocStatusRegistryError` when the
    registry cannot be cleared, and it propagates as is (like any other
    typed error, e.g. a configuration error): a stale record would make a
    later incremental run remove what its document's file no longer holds,
    so the reset fails here rather than leave the registry out of step.
    """
    check_write_fence()
    store = doc_status()
    kept = set(keep)
    cleared = 0
    for namespace in sorted(namespaces):
        for record in store.list_namespace(namespace):
            if record.doc_id not in kept:
                check_write_fence()
                store.delete(record.doc_id)
                cleared += 1
    logger.info(
        "Cleared %s doc-status registry records of namespaces %s on reset",
        cleared,
        ", ".join(sorted(namespaces)),
    )


def warn_about_unapplied_retired_scopes(
    config: Config, context: PipelineContext
) -> None:
    """Warn about ``indexing.retire_source_scopes`` the delta did not apply.

    Scopes are retired when the document_loading stage computes the
    delta. A run resumed after it indexes the delta an earlier run
    computed, so scopes added since then are not removed by this run.
    """
    if context.incremental_retired_scopes is None:
        # Saved before the delta recorded its retired scopes: whether
        # they were applied is unknown.
        if config.indexing.retire_source_scopes:
            logger.warning(
                "indexing.retire_source_scopes / --retire-source-scope %s may "
                "not have been applied: this run resumed after the "
                "document_loading stage from a pipeline context that does "
                "not record which scopes its delta retired. Re-run from "
                "document_loading (--resume-from-stage document_loading) to "
                "make sure they are retired.",
                ", ".join(repr(s) for s in config.indexing.retire_source_scopes),
            )
        return
    applied = {normalize_source_scope(s) for s in context.incremental_retired_scopes}
    ignored = [
        scope
        for scope in config.indexing.retire_source_scopes
        if normalize_source_scope(scope) not in applied
    ]
    if ignored:
        logger.warning(
            "indexing.retire_source_scopes / --retire-source-scope %s NOT "
            "applied: this run resumed after the document_loading stage and "
            "indexes the delta an earlier run computed without them, so "
            "their records and exclusive artifacts are kept. Re-run from "
            "document_loading (--resume-from-stage document_loading) to "
            "retire them.",
            ", ".join(repr(s) for s in ignored),
        )


def documents_with_failed_units(
    context: PipelineContext,
    text_units: list[TextUnit],
    failures: Mapping[str, Collection[str]] | None = None,
) -> set[str]:
    """Registry ids of the documents an extraction stage failed on
    (``context.failed_text_unit_ids``), or whose units are in ``failures``
    (by stage name: ``context.item_failed_text_unit_ids`` for an error of
    their own)."""
    if failures is None:
        failures = context.failed_text_unit_ids
    failed_units = {unit_id for ids in failures.values() for unit_id in ids}
    run_document_ids = {
        document_id
        for unit in text_units
        if unit.id in failed_units
        for document_id in unit.document_ids or []
    }
    return {
        document_doc_id(document)
        for document in context.documents
        if document.document_id in run_document_ids
    }


def _documents_with_refused_units(
    lineages: Iterable[DocumentLineage], results: Mapping[str, IndexingStats]
) -> set[str]:
    """Registry ids of the ``lineages``' documents a text unit of which was
    refused for its own content (``IndexingStats.rejected_ids``: the
    embedding model refused its text, say as too long, or the store its
    write). Written again unchanged it is refused again, so the failure is
    the document's own and counts toward ``indexing.max_document_failures``,
    as an extraction's does."""
    refused = {i for stats in results.values() if stats for i in stats.rejected_ids}
    return {
        lineage.doc_id
        for lineage in lineages
        if not refused.isdisjoint(lineage.text_unit_ids)
    }


def _warn_refused(
    lineages: Iterable[DocumentLineage], doc_ids: Collection[str]
) -> None:
    """Warn of the documents :func:`_documents_with_refused_units` found."""
    if doc_ids:
        logger.warning(
            "%d documents have text units the embedding model or the store "
            "refused for their own content (an input too long for the "
            "embedding model, say): recorded FAILED and counted toward "
            "indexing.max_document_failures, after which they are no longer "
            "retried until their content or the extraction settings change: %s",
            len(doc_ids),
            first_names(
                sorted(
                    lineage.file_path or lineage.doc_id
                    for lineage in lineages
                    if lineage.doc_id in doc_ids
                )
            ),
        )


class RunFailures(NamedTuple):
    """Registry ids of the run's documents by how the run failed them."""

    # An extraction stage failed on one of their units: recorded FAILED.
    failed: set[str]
    # Of those, the ones that failed for an error of their own: counted
    # toward indexing.max_document_failures.
    counted: set[str]
    # Only the claim extraction of some of their units failed, for an error
    # of their own: indexed without those claims, counted for none.
    claims_missing: set[str]
    # Only the gleaning of some of their units failed, for an error of their
    # own: indexed with those units' extraction and its claims, counted for
    # none.
    gleaning_missing: set[str]
    # Of the counted ones, those whose counted failures are all their
    # community reports': their records hold the run's report settings.
    reports_only: set[str]


# The stages whose output a document is indexed without when they fail on
# a unit for an error of its own: they refine or add to an extraction that
# stands without them.
_OPTIONAL_STAGES = (
    PipelineStageType.GLEANING.value,
    PipelineStageType.CLAIM_EXTRACTION.value,
)


def run_failures(context: PipelineContext, text_units: list[TextUnit]) -> RunFailures:
    """The run's :class:`RunFailures`, from the failed units its stages
    recorded. Gleaning and claims are optional: an error of a unit's own
    in either (a request rejected for its content, output cut off or
    unparseable, alike across documents too) leaves a document whose graph
    was extracted indexed without that unit's gleaning or claims. Any other
    failure of theirs (an outage, a record not stored) still fails it,
    uncounted, as in the other stages."""
    failed = context.failed_text_unit_ids
    own = {
        name: set(context.item_failed_text_unit_ids.get(name, []))
        for name in _OPTIONAL_STAGES
    }
    others = {
        **{name: ids for name, ids in failed.items() if name not in own},
        **{name: set(failed.get(name, [])) - own[name] for name in own},
    }
    failing = documents_with_failed_units(context, text_units, others)
    gleaning_missing = (
        documents_with_failed_units(
            context,
            text_units,
            {PipelineStageType.GLEANING.value: own[PipelineStageType.GLEANING.value]},
        )
        - failing
    )
    claims_missing = (
        documents_with_failed_units(
            context,
            text_units,
            {
                PipelineStageType.CLAIM_EXTRACTION.value: own[
                    PipelineStageType.CLAIM_EXTRACTION.value
                ]
            },
        )
        - failing
        - gleaning_missing
    )
    counted_units = {
        name: ids
        for name, ids in context.item_failed_text_unit_ids.items()
        if name not in own
    }
    report_stage = PipelineStageType.COMMUNITY_DETECTION.value
    return RunFailures(
        failed=documents_with_failed_units(context, text_units)
        - claims_missing
        - gleaning_missing,
        counted=documents_with_failed_units(context, text_units, counted_units),
        claims_missing=claims_missing,
        gleaning_missing=gleaning_missing,
        reports_only=documents_with_failed_units(
            context, text_units, {report_stage: counted_units.get(report_stage, [])}
        )
        - documents_with_failed_units(
            context,
            text_units,
            {name: ids for name, ids in counted_units.items() if name != report_stage},
        ),
    )


def _warn_partly_indexed(
    what: str, output: str, retried: list[str], given_up: list[str]
) -> None:
    """Warn of the documents indexed without the ``output`` the optional
    stage ``what`` (claim extraction, gleaning) failed to make for some of
    their units: the next run retries those of ``retried``, none retries
    those of ``given_up``."""

    def files(names: list[str]) -> str:
        return first_names(sorted(names))

    if retried:
        logger.warning(
            "%s failed on part of %d documents for an error of their own (not "
            "counted toward indexing.max_document_failures): indexed without "
            "those %s; the next run extracts them again: %s",
            what,
            len(retried),
            output,
            files(retried),
        )
    if given_up:
        logger.warning(
            "%s failed again on part of %d documents: indexed without those "
            "%s, which later runs do not extract again until the content or "
            "the extraction settings change (a re-run with this pipeline id "
            "still does): %s",
            what,
            len(given_up),
            output,
            files(given_up),
        )


def unit_source_files(context: PipelineContext, unit_ids: Collection[str]) -> list[str]:
    """Source files (relative to the corpus root) of the run's documents the
    text units ``unit_ids`` belong to, sorted."""
    return sorted(
        {
            document.metadata.get(RELATIVE_PATH_KEY)
            or document.file_path
            or document.document_id
            for document in context.documents_of_units(unit_ids)
        }
    )


def warn_retrying(records: Iterable[DocStatusRecord]) -> list[str]:
    """Warn of the ``records`` failing another consecutive run for an error
    not their own (``retry_count`` >= 2) and return their doc ids.

    Such an error (an outage, credentials, a setting) never excludes a
    document: the warning is how one that keeps failing gets noticed.
    """
    retrying = sorted(
        (r for r in records if r.retry_count >= 2), key=lambda r: r.doc_id
    )
    if retrying:
        logger.warning(
            "%d documents failed again for an error that is not their own (an "
            "outage or a misconfiguration does not count toward "
            "indexing.max_document_failures, so they are retried every run); "
            "fix the cause to index them (consecutive failed runs in "
            "parentheses): %s",
            len(retrying),
            first_names(
                f"{r.file_path or r.doc_id} ({r.retry_count})" for r in retrying
            ),
        )
    return [r.doc_id for r in retrying]


def record_item_failures(
    store: DocStatusPort,
    context: PipelineContext,
    unit_ids: Collection[str],
    max_failures: int,
    retried_unit_ids: Collection[str] = (),
    report_settings_fingerprint: str | None = None,
    stage_name: str | None = None,
) -> list[DocStatusRecord]:
    """Record FAILED the run's documents ``unit_ids`` belong to, after a
    stage failed on those units for an error of their own and stopped the
    run before the indexing stage could record them. The other documents
    of ``retried_unit_ids`` (failed for an error not their own) keep their
    record but one more consecutive ``retry_count``.

    Counted like a FAILED commit (``_record_processed``): one more
    consecutive failure of the content, its attempt closed, so a document
    that always fails reaches ``max_failures`` and the next diff skips it
    (``detect_delta``) instead of stopping every run, and the deletions of
    the delta go through. It counts at the run's
    ``report_settings_fingerprint``, as a commit does; only a stop at
    community detection (``stage_name``) records the value, for
    ``RunFailures.reports_only`` (a resumed run can hold that stage's
    restored failures). Nothing was written to the stores for the run,
    so the stored text units (of the indexed version) are kept for a later
    removal. Returns the records written.
    """
    doc_ids = {document_doc_id(d) for d in context.documents_of_units(unit_ids)}
    retried = {
        document_doc_id(d) for d in context.documents_of_units(retried_unit_ids)
    } - doc_ids
    if not doc_ids and not retried:
        return []
    check_write_fence()
    fingerprints = context.incremental_fingerprints
    error_info = f"{_EXTRACTION_FAILED} (an error a retry does not fix)"
    reports_only = (
        run_failures(
            context, context.translated_units or context.text_units or []
        ).reports_only
        if stage_name == PipelineStageType.COMMUNITY_DETECTION.value
        else set()
    )
    records = []
    stored = store.get_many(sorted(doc_ids | retried))
    retrying = [
        record.model_copy(
            update={
                "retry_count": earlier_retries(
                    record, fingerprints.get(doc_id, record.content_hash)
                )
                + 1
            }
        )
        for doc_id, record in stored.items()
        if doc_id in retried
    ]
    for doc_id, record in stored.items():
        if doc_id not in doc_ids:
            continue
        records.append(
            failed_record(
                record,
                fingerprints.get(doc_id, record.content_hash),
                context.incremental_extraction_fingerprint
                or record.extraction_fingerprint,
                error_info,
                report_settings_fingerprint=report_settings_fingerprint,
                reports_only=doc_id in reports_only,
            )
        )
    retrying = _written_by(retrying, context.pipeline_id)
    records = _written_by(records, context.pipeline_id)
    store.put_many([*records, *retrying])
    context.record_retrying_documents(warn_retrying(retrying))
    if not records:
        return records
    context.record_failed_documents(record.doc_id for record in records)
    names_reports = any(r.report_settings_fingerprint is not None for r in records)
    logger.warning(
        "Recorded %d documents FAILED for %s a retry does not fix (a document "
        "is skipped once it failed indexing.max_document_failures=%d "
        "consecutive runs, until its content or %s change): %s",
        len(records),
        "errors of their own" if names_reports else "extraction errors",
        max_failures,
        (
            "the settings of the stage that failed it (the extraction settings "
            "or, if only its community reports failed, the report settings: "
            "graph.community_detection, the community report prompts and model)"
            if names_reports
            else "the extraction settings"
        ),
        first_names(
            f"{record.file_path or record.doc_id} "
            f"({record.failure_count}/{max_failures})"
            for record in records
        ),
    )
    return records


def run_incremental_indexer(
    doc_status: DocStatusPort,
    indexing_manager: IndexingManager,
    context: PipelineContext,
    text_units: list[TextUnit],
) -> IncrementalIndexer:
    """The incremental indexer of a run, on the run's suffix and scope."""
    # Artifacts carry their own index suffix (multi-tenant/version aware);
    # derive the run's suffix from the text units the same way the indexers
    # do. A run that only deletes extracts none: its suffix is the one its
    # documents would carry (document_parsing.namespace).
    suffix = (
        BaseIndexer.get_suffix(text_units[0])
        if text_units
        else resolve_namespace(indexing_manager.config, None)
    )
    return IncrementalIndexer(
        doc_status,
        indexing_manager,
        suffix=suffix,
        scope=context.incremental_scope,
        extraction_fingerprint=context.incremental_extraction_fingerprint,
        extraction_settings=context.incremental_extraction_settings,
        written_by=context.pipeline_id,
        report_settings_fingerprint=report_settings_fingerprint(
            indexing_manager.config
        ),
    )


def annotations_due(incremental: IncrementalIndexer, delta: DocumentDelta) -> bool:
    """Whether the run rewrites the stored schema annotations of its
    namespace (:func:`reannotate_on_schema_change`). Called before the run's
    first store write.

    The registry records per index namespace, for every scope, which
    annotations its stores hold (``DocStatusPort.get_annotation_digest``):
    the digest of the schema that wrote them (``SchemaAnnotator.digest``).
    The run writes its own (``IndexingManager.annotation_digest``); when
    that is what the stores hold, nothing is due. Otherwise the record is
    set to ``REANNOTATING_DIGEST`` before anything is written, so a run that
    stops before its pass completes (killed, or a store failed) leaves the
    next run, under any schema, a pass to make. A namespace without a
    record (written before the record existed) is read as unknown: one pass,
    unless the registry held none of its documents before this run and the
    stores hold no item of its suffix (one bounded read each), when they
    hold only what this run writes and the run's digest is recorded without
    reading them. A new scope of an annotated namespace therefore reads
    nothing.
    """
    namespace = scope_namespace(incremental.scope)
    if namespace is None:
        return False
    store = incremental.doc_status
    current = incremental.indexing_manager.annotation_digest
    recorded = store.get_annotation_digest(namespace)
    if recorded == current:
        return False
    check_write_fence()
    if recorded is None and _namespace_was_empty(incremental, namespace, delta):
        store.put_annotation_digest(namespace, current)
        return False
    if recorded != REANNOTATING_DIGEST:
        store.put_annotation_digest(namespace, REANNOTATING_DIGEST)
    return True


def check_registry_holds_stores(
    doc_status: DocStatusPort,
    delta: DocumentDelta,
    scope: str | None,
    stores_hold_items: Callable[[], bool | None],
) -> None:
    """Raise before the run's first model call when the registry holds no
    document of the run's namespace (``delta``, its diff, read none, and
    every record it holds is one of the run's new documents, which
    ``open_attempts`` recorded) while the stores hold items of it
    (``stores_hold_items``: ``None`` when they cannot tell).

    An incremental run reaches here only over indices a run with the
    registry built (``VectorIndexer.check_index_settings``), so the
    registry was emptied or replaced: its database file deleted, or copied
    without its ``-wal`` file, or ``providers.doc_status`` pointing at
    another one. The run would extract the whole corpus as new over the
    stored documents, and a document deleted from the corpus would never be
    deleted: nothing records what it stated. The reverse, stores that lost
    the registry's documents, is
    :meth:`IncrementalIndexer.check_graph_holds_registry`. A probe that
    fails reads as unknown, and the run goes on.

    Raises:
        ConfigurationError: Such a registry (exit 2, as a run over indices
            built without the registry is refused).
    """
    namespace = scope_namespace(scope)
    if namespace is None or not namespace_was_empty(delta):
        return
    # A record a commit wrote since the diff (a run of this pipeline id
    # resumed over its committed first build), or one the diff did not
    # read: the registry holds the namespace's documents. New documents,
    # and those a first build that died left, hold only their attempts.
    if records_hold_documents(doc_status.list_namespace(namespace), delta):
        return
    try:
        held = stores_hold_items()
    except NamespaceLeaseError:
        raise
    except Exception as e:  # noqa: BLE001 - unknown: the run goes on
        log_error(
            logger,
            logging.WARNING,
            "Could not tell whether the stores hold items of index namespace "
            "'%s' (%s)",
            namespace,
            error=e,
        )
        return
    if held:
        raise ConfigurationError(
            f"The doc-status registry holds no document of index namespace "
            f"{namespace!r}, but the stores hold its items, written by runs "
            "that kept the registry: the registry was emptied or replaced "
            "(its database file deleted, or copied without its -wal file, "
            "or providers.doc_status points at another registry). Indexed "
            "as new, the corpus would leave what a document since deleted "
            "stated in the stores. Restore the registry, or re-run with "
            "indexing.reset: true to rebuild the stores and the registry."
        )


def _namespace_was_empty(
    incremental: IncrementalIndexer, namespace: str, delta: DocumentDelta
) -> bool:
    """Whether ``namespace`` held nothing before the run: the registry held
    none of its documents (``namespace_was_empty``, and none it holds now
    is one a commit wrote: ``records_hold_documents``) and the stores hold no
    item of the run's suffix
    (``IndexingManager.stores_hold_items``). A lost or replaced registry
    leaves the stores as they were; a probe that fails is read as unknown.
    """
    if not namespace_was_empty(delta) or records_hold_documents(
        incremental.doc_status.list_namespace(namespace), delta
    ):
        return False
    try:
        return not incremental.indexing_manager.stores_hold_items(incremental.suffix)
    except NamespaceLeaseError:
        raise
    except Exception as e:  # noqa: BLE001 - the pass reads them again
        log_error(
            logger,
            logging.WARNING,
            "Could not tell whether the stores hold items of '%s' (%s); "
            "reading their schema annotations",
            incremental.suffix,
            error=e,
        )
        return False


def record_rebuilt_annotations(
    store: DocStatusPort,
    indexing_manager: IndexingManager,
    namespaces: Collection[str],
    *,
    rebuilt: bool,
) -> None:
    """The annotation records of the namespaces a reset rebuilds
    (:func:`annotations_due`): before the rebuild's first write
    (``rebuilt=False``) each that holds another digest is marked
    ``REANNOTATING_DIGEST``; once the rebuild wrote every item
    (``rebuilt=True``) each records the digest it wrote."""
    current = indexing_manager.annotation_digest
    for namespace in sorted(namespaces):
        if rebuilt or store.get_annotation_digest(namespace) != current:
            check_write_fence()
            store.put_annotation_digest(
                namespace, current if rebuilt else REANNOTATING_DIGEST
            )


def reannotate_on_schema_change(
    incremental: IncrementalIndexer, text_units: Sequence[TextUnit]
) -> None:
    """Rewrite the stored schema annotations of the run's namespace, every
    scope's, to what the run's schema gives (``IndexingManager.reannotate``),
    with no model call, when :func:`annotations_due` found them due.

    An IRI edit does not change what extraction sees, so it keys no
    extraction cache and re-extracts no document; this pass is what a full
    build would have written. Once it rewrote every store the namespace
    records the run's digest. Otherwise (a write failed, a store cannot
    list its items, a store read or write raised) the run goes on with a
    warning and the record stays ``REANNOTATING_DIGEST``, so the next run
    tries again.
    """
    namespace = scope_namespace(incremental.scope)
    if namespace is None:
        return
    manager = incremental.indexing_manager
    suffixes = {BaseIndexer.get_suffix(unit) for unit in text_units}
    result = manager.reannotate(suffixes | {incremental.suffix})
    if result.complete:
        check_write_fence()
        incremental.doc_status.put_annotation_digest(
            namespace, manager.annotation_digest
        )
        return
    if result.error is not None:
        reason = f"a store failed: {result.error}"
    elif result.failed:
        reason = f"{result.failed} writes failed"
    else:
        reason = "a store cannot list its items"
    logger.warning(
        "The schema annotations of the stored items were not all rewritten "
        "(%s); the next run tries again, and indexing.reset: true rewrites "
        "them with the rest",
        reason,
    )


def context_lineages(
    context: PipelineContext, suffix: str, text_units: list[TextUnit]
) -> list[DocumentLineage]:
    """Per-document lineage of the run's documents (``build_document_lineage``)."""
    return build_document_lineage(
        documents=context.documents, text_units=text_units, suffix=suffix
    )


def check_document_filters(
    vector_indexer: VectorIndexer, documents: Iterable[Document]
) -> None:
    """Refuse an incremental run whose ``documents`` give a document filter a
    value the live indices cannot hold (``VectorIndexer.check_document_filters``),
    in the namespace each document's ``index`` metadata names.

    Raises:
        ConfigurationError: One does.
    """
    given: dict[str | None, set[str]] = defaultdict(set)
    for document in documents:
        filters = document.metadata.get(Constants.FILTERS.value)
        if isinstance(filters, dict) and (keys := plain_filter_keys(filters)):
            suffix = index_suffix(document.metadata.get(Constants.INDEX.value))
            given[suffix] |= keys
    for suffix, keys in given.items():
        vector_indexer.check_document_filters(keys, suffix)


def index_delta(
    doc_status: Callable[[], DocStatusPort],
    indexing_manager: IndexingManager,
    context: PipelineContext,
    text_units: list[TextUnit],
    entities: list[Entity],
    relationships: list[Relationship],
    communities: list[Community],
    community_reports: list[CommunityReport],
    claims: list[Claim],
    before_registry: Callable[[Mapping[str, IndexingStats], bool], None] | None = None,
    refresh_reports: ReportRefresh | None = None,
) -> tuple[dict[str, IndexingStats], CommunityDrift | None]:
    """Idempotent delta indexing + stale-artifact pruning + registry write-back.

    Routed to when a doc-status delta is present (incremental mode). The new
    and changed documents are first recorded PENDING (write-ahead), then
    the stale artifacts of changed/deleted documents are removed, the
    freshly extracted delta is upserted and the PENDING records replaced
    with per-document lineage so subsequent runs diff correctly
    (``before_registry``: see :meth:`IncrementalIndexer.record`;
    ``refresh_reports``: :meth:`IncrementalIndexer.commit`).
    """
    delta = context.incremental_delta
    if delta is None:
        # A full replace here would wipe the documents the run did not load.
        raise PipelineStageError(
            "Incremental indexing needs the run's delta", own_text=True
        )
    incremental = run_incremental_indexer(
        doc_status(), indexing_manager, context, text_units
    )
    lineages = context_lineages(context, incremental.suffix, text_units)
    # Checked before any write: the live indices must have been built for
    # this run's embedding model and languages by a run that kept the
    # registry (unchanged documents are not rewritten) and take the
    # documents' filters, and the graph must still hold the registry's
    # documents.
    indexing_manager.vector_indexer.check_index_settings(incremental.suffix)
    check_document_filters(indexing_manager.vector_indexer, context.documents)
    incremental.check_graph_holds_registry(delta)
    reannotate = annotations_due(incremental, delta)
    # Write ahead before any store write: the new and changed docs are
    # recorded PENDING with their stored + planned lineage, so a run
    # interrupted from here on is repaired by the next one (the docs
    # read as changed, or as deleted when gone, and every artifact this
    # run may write is found by their lineage).
    incremental.write_ahead(delta, lineages)

    # Drop the stale artifacts of changed and deleted docs in ONE removal
    # plan (before re-upsert): planning them separately keeps whatever a
    # changed and a deleted doc share, orphaning it. A failed removal stops
    # the run before the commit: committing would overwrite a changed doc's
    # lineage and orphan its stale artifacts, and would merge the delta
    # into kept items the failed strip left citing the removed text units
    # (their stale mention counts decide the merge, and an item the retry
    # does not write again stays wrong). Deleted docs keep their registry
    # rows, and the delta its PENDING records, for the next run's retry.
    # A shared item the delta derives again is summarized by the commit only.
    indexing_manager.expect_delta(
        entities,
        relationships,
        text_units,
        unfinished_units=incremental.unfinished_text_units(delta),
    )
    if not incremental.remove_changed_and_deleted(delta):
        doc_ids, _ = incremental.documents_to_remove(delta)
        removed = sorted(
            record.file_path or record.doc_id
            for record in incremental.doc_status.get_many(doc_ids).values()
        )
        named = first_names(removed)
        raise PipelineStageError(
            "Removing stale artifacts of changed, deleted or quarantined "
            "documents failed; not committing the delta so the registry keeps "
            "their PENDING records (old + planned lineage) and the next run "
            "retries the removal" + (f": {named}" if named else ""),
            own_text=True,
        )

    if reannotate:
        reannotate_on_schema_change(incremental, text_units)

    # Whatever stops the commit after its registry write (a failed or stopped
    # cleanup) leaves the documents it recorded FAILED in the result.
    failures = run_failures(context, text_units)
    # The commit is the run's last write: no later write takes a vector it
    # replaces, so its upserts read only the vectors they take (the removal's
    # replaced ones, kept above, are still taken).
    vectors = indexing_manager.vector_indexer
    vectors.set_replaced_vector_keeping(False)
    try:
        results = incremental.commit(
            lineages=lineages,
            fingerprints=context.incremental_fingerprints,
            failed_doc_ids=failures.failed,
            counted_failed_doc_ids=failures.counted,
            claims_missing_doc_ids=failures.claims_missing,
            gleaning_missing_doc_ids=failures.gleaning_missing,
            reports_only_doc_ids=failures.reports_only,
            text_units=text_units,
            entities=entities,
            relationships=relationships,
            communities=communities,
            community_reports=community_reports,
            claims=claims,
            settings_changed=bool(delta.settings_changed or delta.seed_settings_exempt),
            unclustered_entities=next(
                (
                    int(r.metrics.get("unclustered_stored_entities", 0))
                    for r in context.stage_results
                    if r.stage_name == PipelineStageType.COMMUNITY_DETECTION.value
                ),
                0,
            ),
            before_registry=before_registry,
            refresh_reports=refresh_reports,
        )
    finally:
        vectors.set_replaced_vector_keeping(True)
        context.record_failed_documents(incremental.recorded_failed_doc_ids)
        context.record_retrying_documents(incremental.retrying_doc_ids)
        context.record_claims_missing_documents(incremental.claims_missing_doc_ids)
    return results, incremental.community_drift
