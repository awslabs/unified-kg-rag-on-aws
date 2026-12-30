# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Cross-run delta detection for incremental indexing.

Given the freshly loaded corpus and the document-status registry (a
:class:`DocStatusReader`, which every ``DocStatusPort`` is), computes a stable
``doc_id`` and ``content_hash`` per document and classifies the corpus into
new / changed / unchanged / deleted / failed (:class:`DocumentDelta`).

``doc_id`` is derived from the document's index namespace, its corpus source
scope and its path relative to the corpus root (not the parser-assigned
``document_id``, which changes with the content) so the same file maps to the
same registry entry on every run, wherever the corpus is staged, and two
corpora written to one namespace never share an entry. ``content_hash`` is
computed over the aggregated document text, and the filters and cited name a
document given from memory carries (:func:`stored_attributes`), so a content
or attribute edit is detected even when the path is unchanged.

A document whose content is unchanged is still re-extracted when the settings
that shaped its artifacts changed: the run passes its extraction fingerprint
(models, prompts, entity types, chunking...) to the diff, which compares it
with the one each record stored when the document was last extracted (a
record without one is compared by content only).

Deletion is scoped: a run only classifies registry documents of its own scope
(index namespace + corpus source, see :func:`registry_scope`) as deleted, and
never a corpus file that merely failed to parse this run, unless an earlier
run began to remove its document (``DocStatusRecord.removing``).

A document whose processing keeps killing the run (its record counts the
runs that died, see ``domain.ingestion.attempts``) is isolated once the count
reaches ``max_attempts``: deferred while the run bisects the documents it
died with, then quarantined.

A corpus whose source scope changed (a local directory that moved) leaves its
records under the old scope. They are never taken over on a guess: whether a
directory exists on this host says nothing about a corpus another host
indexes into the same registry. A run that is told the old scope is gone
(``indexing.retire_source_scopes``) classifies its records as deleted
(:func:`retire_source_scopes`), and :func:`other_local_scopes` names the other
local source directories of the run's namespace so the run can warn.
"""

from __future__ import annotations

import json
from collections import defaultdict
from collections.abc import Callable, Collection, Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Any, NamedTuple, Protocol

from unified_kg_rag.domain.ingestion.attempts import (
    plan_attempts,
    release_quarantined,
    still_excluded,
)
from unified_kg_rag.domain.ingestion.document_identity import (
    REGISTRY_NAMESPACE_KEY,
    REGISTRY_SOURCE_KEY,
    RELATIVE_PATH_KEY,
    UNPARSED_CONTENT_HASH_KEY,
    compute_doc_id,
    compute_document_id,
    compute_text_hash,
    is_local_path_scope,
    is_unparsed,
    keyed_relative_path,
    names_pre_parsed_file,
    normalize_source_scope,
    path_filters,
    registry_namespace,
    relative_source_path,
    stamp_path_filters,
    text_unit_ids,
)
from unified_kg_rag.domain.ingestion.seed_graph import is_seed_document, is_seed_path
from unified_kg_rag.domain.models import (
    Constants,
    DocStatus,
    DocStatusRecord,
    Document,
    DocumentDelta,
)
from unified_kg_rag.domain.retrieval.source_fields import (
    WALKED_DRIVE_FOLDER_KEY,
    safe_relative_path,
)
from unified_kg_rag.domain.retrieval.store_names import index_suffix
from unified_kg_rag.shared import (
    ConfigurationError,
    DocumentNotFoundError,
    get_logger,
)
from unified_kg_rag.shared.utils import first_names

__all__ = [
    "DocStatusReader",
    "DocumentChanges",
    "assign_document_identity",
    "assign_registry_source",
    "compute_content_hash",
    "compute_doc_id",
    "detect_delta",
    "document_doc_id",
    "filter_documents_to_process",
    "fingerprint_documents",
    "stored_attributes",
    "keep_seed_settings_unchanged",
    "other_local_scopes",
    "registry_scope",
    "RetiredScope",
    "retire_source_scopes",
    "retired_scope_groups",
    "scope_namespace",
    "scope_source",
    "stored_source_scopes",
]

logger = get_logger(__name__)


class DocStatusReader(Protocol):
    """The registry reads the delta makes: the read subset of
    ``ports.DocStatusPort``, which every registry satisfies structurally.
    Declared here because the domain imports no port (the ports are written
    in terms of the domain models)."""

    def get_many(self, doc_ids: Iterable[str]) -> dict[str, DocStatusRecord]: ...

    def diff(
        self,
        incoming: dict[str, str],
        scope: str | None = None,
        extraction_fingerprint: str | None = None,
    ) -> DocumentDelta: ...


def compute_content_hash(document: Document) -> str:
    """Compute a content hash for change detection over the document text
    and what its stored items carry of it beside the text
    (:func:`stored_attributes`; a document without such attributes, as
    every corpus file, hashes its text alone): for a document this run did
    not parse (``is_unparsed``), the one its registry record holds."""
    if is_unparsed(document):
        return str(document.metadata[UNPARSED_CONTENT_HASH_KEY])
    text = compute_text_hash(document.page_content)
    attributes = stored_attributes(document)
    if not attributes:
        return text
    return compute_text_hash(
        json.dumps([text, attributes], sort_keys=True, default=str)
    )


def stored_attributes(document: Document) -> dict[str, Any]:
    """What ``document``'s stored items carry of it that neither its text
    nor its path gives (the text units' attributes, which every item derived
    from them inherits): its ``filters`` but the path filters its relative
    path stamps (``path_filters``), and a ``file_name`` other than the last
    segment of its ``file_path`` (``InputDocument.file_name``). Empty for a
    corpus file, so its content hash is its text's."""
    attributes: dict[str, Any] = {}
    filters = document.metadata.get(Constants.FILTERS.value)
    if isinstance(filters, dict) and filters:
        relative = document.metadata.get(RELATIVE_PATH_KEY)
        stamped = path_filters(relative) if isinstance(relative, str) else {}
        given = {
            key: value for key, value in filters.items() if stamped.get(key) != value
        }
        if given:
            attributes["filters"] = given
    if document.file_name != document.file_path.replace("\\", "/").rsplit("/", 1)[-1]:
        attributes["file_name"] = document.file_name
    return attributes


def _document_suffix(document: Document) -> str | None:
    """The index suffix the document's artifacts inherit from its ``index``
    metadata, by the stores' own rule (``index_suffix``).

    Raises:
        ConfigurationError: The value is no safe name, which no store takes.
    """
    return index_suffix(document.metadata.get(Constants.INDEX.value))


def assign_document_identity(
    document: Document,
    source_root: str | Path,
    additional_suffix: str | None = None,
    store_tag: str | None = None,
    *,
    walked: bool = False,
) -> None:
    """Re-derive ``document``'s identity against the corpus root, in place.

    Records the path relative to ``source_root`` and the registry namespace in
    the metadata, and sets ``document_id`` from that path plus the full-content
    hash, so two files with the same name in different folders never share an
    id (or text-unit ids, which derive from it). The id does not depend on
    where the corpus was synced or checked out until an incremental run keys
    it by the source scope too (:func:`assign_registry_source`; the scope
    defaults to the resolved source directory).

    A document whose ``file_path`` lies outside the root (a pre-parsed JSON
    document records its original path) keeps the relative path the loader
    recorded for the file it was read from, and a seed graph's shard (a
    virtual document, ``seed_graph.seed_document``) the path naming the seed
    and the shard.

    A corpus document also gets the path filters of that relative path
    (:func:`stamp_path_filters`: ``file``, ``folder``); a seed graph's
    items carry their seed graph's filters instead. ``walked``: ``document``
    was parsed from the corpus file at its ``file_path``, which the walk
    found under the root, so its path is relative whatever its first folder
    is named (``x:``); a path a document records for itself (a pre-parsed
    document's, an ``InputDocument`` id) is checked.
    """
    if is_seed_document(document):
        relative = document.metadata[RELATIVE_PATH_KEY]
    else:
        relative = keyed_relative_path(
            document.file_path,
            source_root,
            document.metadata.get(RELATIVE_PATH_KEY),
        )
        found = (
            walked and relative_source_path(document.file_path, source_root) is not None
        )
        stamp_path_filters(document, relative, under_root=found)
        # Only the walk says a drive-like first folder is a folder: a
        # document's own path of that shape names a drive.
        document.metadata.pop(WALKED_DRIVE_FOLDER_KEY, None)
        if found and safe_relative_path(relative) is None:
            document.metadata[WALKED_DRIVE_FOLDER_KEY] = True
    document.metadata[RELATIVE_PATH_KEY] = relative
    document.metadata[REGISTRY_NAMESPACE_KEY] = registry_namespace(
        _document_suffix(document), additional_suffix, store_tag
    )
    document.document_id = compute_document_id(relative, compute_content_hash(document))


def assign_registry_source(document: Document, source_scope: str) -> None:
    """Record the corpus source scope ``document`` was read from, in place.

    Part of the registry key (see :func:`document_doc_id`), so two corpora
    written to one index namespace keep separate records even for files with
    the same relative path.
    """
    document.metadata[REGISTRY_SOURCE_KEY] = source_scope
    # Its text units' ids derive from ``document_id``: keyed by the registry
    # key, a text unit belongs to one record even when two corpora of one
    # namespace hold the same file, so removing one never drops the other's.
    document.document_id = compute_document_id(
        document_doc_id(document), compute_content_hash(document)
    )


def _identity(document: Document) -> tuple[str, str]:
    relative = document.metadata.get(RELATIVE_PATH_KEY) or document.file_path
    namespace = document.metadata.get(REGISTRY_NAMESPACE_KEY) or registry_namespace(
        _document_suffix(document)
    )
    return relative, namespace


def document_doc_id(document: Document) -> str:
    """The registry key of ``document`` (see :func:`compute_doc_id`).

    Uses the identity :func:`assign_document_identity` and
    :func:`assign_registry_source` recorded; a document that never went
    through them (built directly by a caller) is keyed by its ``file_path`` as
    given, the namespace of its ``index`` metadata and no source scope.
    """
    relative, namespace = _identity(document)
    return compute_doc_id(
        relative, namespace, document.metadata.get(REGISTRY_SOURCE_KEY)
    )


def registry_scope(namespace: str, source_scope: str) -> str:
    """The scope a run diffs in: its index namespace and its corpus source.

    Two runs share a scope only when they write the same index namespace from
    the same corpus source, so one tenant's run, or a run over a subfolder,
    never classifies another scope's documents as deleted.
    """
    return f"{namespace}|{source_scope}"


def scope_source(scope: str | None, namespace: str) -> str | None:
    """The source scope of the :func:`registry_scope` ``scope`` when it is a
    scope of ``namespace``; ``None`` for another namespace's, or a record
    written before scopes existed."""
    prefix = f"{namespace}|"
    if scope is None or not scope.startswith(prefix):
        return None
    return scope[len(prefix) :]


def stored_source_scopes(
    source_scope: str, namespace: str, stored_scopes: Iterable[str]
) -> list[str]:
    """The spellings of ``source_scope`` the registry holds ``namespace``'s
    records under, in the order a run picks one: ``source_scope`` itself,
    then (sorted) every other stored source scope
    :func:`normalize_source_scope` reads as the same.

    ``stored_scopes`` are registry scopes (``DocumentDelta.stored_scopes``,
    or the records' scopes). Only the strings are compared: a run of
    ``source_scope`` keys its documents by the first spelling, so a scope
    spelled another way than its corpus run spelled it (a trailing or
    doubled slash) reaches the same records.
    """
    held = {
        source
        for stored in stored_scopes
        if (source := scope_source(stored, namespace)) is not None
    }
    own = normalize_source_scope(source_scope)
    return [
        *([source_scope] if source_scope in held else []),
        *sorted(
            source
            for source in held
            if source != source_scope and normalize_source_scope(source) == own
        ),
    ]


def scope_namespace(scope: str | None) -> str | None:
    """The index namespace of a :func:`registry_scope`.

    This is how a record's namespace is read: ``DocStatusRecord.suffix`` is
    the item suffix the indexers are called with (``index_value``), which
    every ``indexing.additional_suffix`` shares, so it cannot tell two
    namespaces in one registry table apart. ``None`` for a record written
    before scopes existed, whose namespace is unknown.
    """
    if scope is None:
        return None
    namespace, separator, _ = scope.partition("|")
    return namespace if separator else None


def fingerprint_documents(documents: list[Document]) -> dict[str, str]:
    """Map each document to ``{doc_id: content_hash}`` for diffing.

    Several documents may share a ``doc_id``: pre-parsed ``Document`` JSON
    files recording one source path (one per page, say). The registry holds
    them as one document, so their hash covers each of them in load order: an
    edit to any of them, one added and one removed change it.
    """
    hashes: dict[str, list[str]] = {}
    for document in documents:
        hashes.setdefault(document_doc_id(document), []).append(
            compute_content_hash(document)
        )
    return {
        doc_id: found[0] if len(found) == 1 else compute_text_hash("\n".join(found))
        for doc_id, found in hashes.items()
    }


def _held_by_unread_files(record: DocStatusRecord) -> bool:
    """Whether a pre-parsed file this run could not read as a document may
    hold ``record``'s document, or a part of it: one keyed by the source path
    its JSON records, not by the JSON file's own (:func:`names_pre_parsed_file`)
    nor by a seed graph's shard."""
    return not is_seed_path(record.file_path) and not names_pre_parsed_file(
        record.file_path
    )


def _held_by_unread_folders(record: DocStatusRecord, folders: Collection[str]) -> bool:
    """Whether ``record``'s document is a file below one of ``folders``
    (relative paths), not a seed graph's shard."""
    path = record.file_path or ""
    return not is_seed_path(path) and any(
        parent.as_posix() in folders for parent in PurePosixPath(path).parents
    )


def _read_in_part(
    documents: Iterable[Document], records: Mapping[str, DocStatusRecord]
) -> set[str]:
    """The keys of ``records`` (stored documents whose content changed) that
    a file this run could not read may complete: a source several files gave,
    some of whose stored text units none of ``documents`` gives.

    A source one file gave holds the text units of its content hash's
    document alone, so its edit is no such case. Nor is an interrupted
    document (``PENDING``): its record lists the text units of two versions,
    and it is indexed again whatever gave it."""
    read: dict[str, set[str]] = defaultdict(set)
    for document in documents:
        record = records.get(document_doc_id(document))
        if (
            record is not None
            and record.status is not DocStatus.PENDING
            and not record.removing
            and _held_by_unread_files(record)
        ):
            read[record.doc_id] |= text_unit_ids(
                document.document_id, len(record.text_unit_ids)
            )
    in_part = set()
    for doc_id, unit_ids in read.items():
        stored = set(records[doc_id].text_unit_ids)
        of_one_file = text_unit_ids(
            compute_document_id(doc_id, records[doc_id].content_hash), len(stored)
        )
        if stored - unit_ids and stored - of_one_file:
            in_part.add(doc_id)
    return in_part


def detect_delta(
    documents: list[Document],
    doc_status: DocStatusReader,
    scope: str | None = None,
    failed_doc_ids: Iterable[str] = (),
    max_failures: int | None = None,
    retired_scopes: Iterable[str | RetiredScope] = (),
    extraction_fingerprint: str | None = None,
    max_attempts: int | None = None,
    changes: DocumentChanges | None = None,
    report_settings_fingerprint: str | None = None,
    unread_files: Collection[str] = (),
    unread_folders: Collection[str] = (),
) -> tuple[DocumentDelta, dict[str, str]]:
    """Classify ``documents`` against the persisted registry.

    Args:
        documents: The documents read successfully this run.
        doc_status: The registry.
        scope: The run's :func:`registry_scope`. Only stored documents of this
            scope can be classified deleted. ``None`` diffs against the whole
            registry (the direct API without a scope).
        failed_doc_ids: Registry ids of corpus files that failed to parse or
            load this run. They are reported as ``failed`` and not deleted,
            unless an earlier run began to remove the document
            (``DocStatusRecord.removing``: a part of it may be gone): a run
            of the corpus finishes that removal, whatever it cannot read
            (these files, ``unread_files`` or ``unread_folders``).
            One that other files of ``documents`` give too (several
            pre-parsed files recording one source path) is left as a commit
            stored it: those files alone are not the document. One no commit
            stored, or a run began to remove, is indexed from them.
        max_failures: A document whose unchanged content was recorded FAILED
            this many consecutive times is classified unchanged instead of
            changed, so a deterministic failure is not re-extracted every run.
            ``None`` retries without limit.
        retired_scopes: Registry scopes (:func:`registry_scope`), or
            :class:`RetiredScope` groups of them, every record of which is
            classified deleted this run (see :func:`retire_source_scopes`). Needs a ``scope``, which it must
            not contain.
        extraction_fingerprint: The run's extraction settings fingerprint
            (``DocStatusRecord.extraction_fingerprint``). A document whose
            record stored another one is classified changed, so it is
            re-extracted with the current settings; a record without one is
            compared by content only. ``None`` compares by content only.
        max_attempts: A document whose processing of this content killed
            the run this many consecutive runs (``attempts.settled_attempts``)
            is a suspect: classified ``quarantined`` instead of changed once
            it died alone, else the run processes half of the suspects and
            defers the other new and changed documents
            (``attempts.plan_attempts``). ``None`` retries without limit.
        changes: The run is a set of document changes
            (:class:`DocumentChanges`), not a corpus: the stored documents
            of the scope it does not hold are ``kept`` (and ``unchanged``),
            and only those ``changes.delete`` names, and the dropped
            copies (``changes.copies``) it holds, are ``deleted``.
        report_settings_fingerprint: The run's report settings
            fingerprint (``cache_keys.report_settings_fingerprint``),
            compared as ``attempts.still_excluded`` does.
        unread_files: Pre-parsed ``Document`` JSON files of the corpus that
            failed to load and record no source path (not JSON, no
            ``file_path``), by relative path. A pre-parsed document is keyed
            by the source path its JSON records when that lies under the
            corpus root (``keyed_relative_path``), so such a file may hold
            any stored document keyed by a path no pre-parsed file has
            (``names_pre_parsed_file``): while there are any, a run of the
            corpus (not of ``changes``) keeps every such document of the
            scope it would delete, or found only a part of
            (:func:`_read_in_part`), as ``failed``; seed graph shards follow
            the configuration and are deleted as usual. A document keyed by
            a pre-parsed file's path is that file's: kept by
            ``failed_doc_ids`` when the file failed, else deleted when the
            corpus no longer gives it.
        unread_folders: Folders of the corpus that could not be read, by
            relative path: the stored documents of the scope below them are
            ``failed`` too, not deleted.

    Returns:
        The :class:`DocumentDelta` plus the ``{doc_id: content_hash}``
        fingerprint map (so callers can persist new/changed records without
        recomputing hashes).

    Raises:
        ConfigurationError: ``retired_scopes`` holds the run's own ``scope``,
            or is given without one.
        DocumentNotFoundError: ``changes.delete`` names a document the
            scope does not hold, or one ``documents`` holds.
    """
    retired = _groups(retired_scopes)
    if retired and (scope is None or any(scope in g.scopes for g in retired)):
        raise ConfigurationError(
            f"Cannot retire the run's own registry scope ({scope!r}): every "
            "document of the run would be deleted"
        )
    failed_doc_ids = set(failed_doc_ids)
    if partial := failed_doc_ids.intersection(map(document_doc_id, documents)):
        stored_whole = {
            doc_id: record.file_path or doc_id
            for doc_id, record in doc_status.get_many(sorted(partial)).items()
            if committed_record(record) and not record.removing
        }
        documents = [d for d in documents if document_doc_id(d) not in stored_whole]
        if stored_whole:
            logger.warning(
                "%d documents given by several files, one of which failed to load, "
                "are kept as they are stored, changes to their other files included, "
                "until every file of theirs loads: %s",
                len(stored_whole),
                first_names(sorted(stored_whole.values())),
            )
    fingerprints = fingerprint_documents(documents)
    delta = doc_status.diff(
        fingerprints, scope=scope, extraction_fingerprint=extraction_fingerprint
    )
    if changes is not None:
        _apply_changes(delta, changes)
    elif unread_files and delta.changed:
        # As if the corpus gave none of its files: kept below (unread_held).
        in_part = _read_in_part(documents, doc_status.get_many(delta.changed))
        fingerprints = {k: v for k, v in fingerprints.items() if k not in in_part}
        delta.changed = [d for d in delta.changed if d not in in_part]
        delta.settings_changed = [d for d in delta.settings_changed if d not in in_part]
        delta.deleted.extend(sorted(in_part))
    # Before anything moves between the lists (DocumentDelta.registry_held):
    # the records of the changed and deleted documents are read below anyway.
    held = bool(delta.unchanged) or any(s != scope for s in delta.stored_scopes)
    changed = list(delta.changed)
    seeds = {document_doc_id(d) for d in documents if is_seed_document(d)}
    # The records of seed graph shards the corpus no longer has: a seed graph
    # taken out of processing.seed_graphs, or resharded.
    unread_held: set[str] = set()
    failed: set[str] = set()
    gone: dict[str, DocStatusRecord] = {}
    if delta.deleted:
        gone = doc_status.get_many(delta.deleted)
        held = held or any(map(committed_record, gone.values()))
        delta.seed_deleted = sorted(
            doc_id for doc_id, record in gone.items() if is_seed_path(record.file_path)
        )
        if changes is None:
            # The run's own scope only: retired scopes are added below.
            failed = {
                doc_id
                for doc_id, record in gone.items()
                if _held_by_unread_folders(record, unread_folders)
            }
            if unread_files:
                unread_held = {
                    doc_id
                    for doc_id, record in gone.items()
                    if _held_by_unread_files(record)
                }
            # None of these is kept once a run began to remove it: a part of
            # it may be gone already, so this run finishes the removal.
            unread = failed_doc_ids | failed | unread_held
            begun = {
                doc_id: record.file_path or doc_id
                for doc_id, record in gone.items()
                if record.removing and doc_id in unread
            }
            if begun:
                failed_doc_ids -= begun.keys()
                failed -= begun.keys()
                unread_held -= begun.keys()
                logger.warning(
                    "%d documents count as deleted though this run could not read "
                    "every file: an earlier run began to remove them and did not "
                    "finish, so a part of each may be gone already (one whose file "
                    "is back is indexed once a run reads it): %s",
                    len(begun),
                    first_names(sorted(begun.values())),
                )
    # Before anything moves between the lists: a new document has no record,
    # every other one of the corpus has one of the scope (its id holds it).
    # Seed shards do not count: they follow the configuration, and a large
    # seed graph's many shards would dilute a mass deletion's share. A run of
    # changes also read the documents it keeps.
    delta.scope_documents = (
        len(fingerprints.keys() - seeds)
        - len(set(delta.new) - seeds)
        + len(delta.deleted)
        + len(delta.kept)
        - len(delta.seed_deleted)
    )
    if changes is not None:
        # No record of these is left to remove; listed, the run's saved
        # delta tells its next retry that they are deleted.
        delta.deleted.extend(sorted(changes.deleted.difference(delta.deleted)))
    exempt = keep_seed_settings_unchanged(delta, seeds)
    delta.seed_settings_exempt = exempt
    if exempt:
        delta.quarantined_unchanged.extend(
            doc_id
            for doc_id, record in doc_status.get_many(exempt).items()
            if record.status is DocStatus.QUARANTINED
        )
    if retired:
        retire_source_scopes(doc_status, delta, retired, own_scope=scope)
    if max_attempts is not None and delta.quarantined_unchanged:
        release_quarantined(
            delta, doc_status.get_many(delta.quarantined_unchanged), max_attempts
        )
    stored: Mapping[str, DocStatusRecord] = {}
    if (max_failures is not None or max_attempts is not None) and delta.changed:
        stored = doc_status.get_many(delta.changed)
        if max_attempts is not None:
            plan_attempts(delta, stored, fingerprints, max_attempts)
        if max_failures is not None:
            _stop_retrying_exhausted(
                delta,
                stored,
                fingerprints,
                max_failures,
                extraction_fingerprint,
                report_settings_fingerprint,
            )
    if not held and changed:
        records = (
            stored if stored.keys() >= set(changed) else doc_status.get_many(changed)
        )
        held = any(committed_record(records[d]) for d in changed if d in records)
    delta.registry_held = held
    failed |= failed_doc_ids - set(fingerprints)
    if failed:
        # Not counted: a pre-parsed file may give two keys (its own path and
        # the source path its JSON records); the run counts the files.
        logger.warning(
            "Corpus files failed to parse or load, were skipped for their file "
            "type, could not be read, or lie in a folder that could not be read; their "
            "indexed content is kept (not treated as deleted) until a run reads them"
        )
    if unread_held:
        logger.warning(
            "%d pre-parsed files or folders could not be read (%s), and each "
            "may hold any document keyed by the source path its file records, "
            "or a part of one: the %d stored documents keyed so that no file of "
            "this run gives, or gives whole, are kept as they are (not treated "
            "as deleted) until a run reads every file; fix those files and "
            "folders, or remove them",
            len(unread_files),
            first_names(map(repr, sorted(unread_files))),
            len(unread_held),
        )
        failed.update(unread_held)
    if failed:
        # An update a run began: a part of either version may be gone, and only
        # the file, which this run cannot read, finishes it.
        half = sorted(
            record.file_path or doc_id
            for doc_id, record in gone.items()
            if doc_id in failed
            and record.status is DocStatus.PENDING
            and record.text_unit_ids
        )
        if half:
            logger.warning(
                "%d of the documents kept are stored in part: a run that was "
                "indexing them did not finish, and they stay so until a run "
                "reads their files: %s",
                len(half),
                first_names(half),
            )
        delta.deleted = [doc_id for doc_id in delta.deleted if doc_id not in failed]
        delta.failed = sorted(failed)
    logger.info(
        "Delta detected: %d new, %d changed, %d unchanged, %d deleted, %d failed, "
        "%d quarantined, %d deferred",
        len(delta.new),
        len(delta.changed),
        len(delta.unchanged),
        len(delta.deleted),
        len(delta.failed),
        len(delta.quarantined),
        len(delta.deferred),
    )
    if delta.settings_changed:
        logger.warning(
            "Re-extracting %d documents with unchanged content because the "
            "extraction settings (models, prompts, entity types, chunking...) "
            "changed since they were indexed",
            len(delta.settings_changed),
        )
    return delta, fingerprints


def committed_record(record: DocStatusRecord) -> bool:
    """Whether a commit wrote ``record``'s document state: every record but
    a PENDING one no commit preceded. A commit records the run's extraction
    settings (``extraction_fingerprint``), which the PENDING records of a
    document keep from then on (``write_ahead`` starts from the stored
    record); the attempt record ``open_attempts`` writes for a new
    document, and a write-ahead record built on it, have none."""
    return (
        record.status is not DocStatus.PENDING
        or record.extraction_fingerprint is not None
    )


def records_hold_documents(
    records: Iterable[DocStatusRecord], delta: DocumentDelta
) -> bool:
    """Whether ``records`` (a namespace's, read after ``delta``'s diff)
    account for items of the namespace: a document a commit recorded (a
    commit since the diff: a resumed run's own, :func:`committed_record`),
    one a run wrote items of before it died (a write-ahead record citing
    text units), or one ``delta`` does not classify (a record the diff did
    not read)."""
    classified = {
        *delta.new,
        *delta.changed,
        *delta.deleted,
        *delta.quarantined,
        *delta.deferred,
    }
    return any(
        committed_record(record)
        or bool(record.text_unit_ids)
        or record.doc_id not in classified
        for record in records
    )


def namespace_was_empty(delta: DocumentDelta) -> bool:
    """Whether the run's index namespace held nothing a commit wrote when
    ``delta`` was computed (``DocumentDelta.registry_held``): its run builds
    the namespace in full. Without that (a bare ``diff``), a delta of new
    documents only, with no stored record of any scope."""
    if delta.registry_held is not None:
        return not delta.registry_held
    return not (
        delta.changed or delta.unchanged or delta.deleted or delta.stored_scopes
    )


@dataclass(frozen=True)
class DocumentChanges:
    """A run that names its changes instead of reading a whole corpus
    (``DataIngestionPipeline.insert_documents`` / ``delete_documents``): its
    documents are added or updated, the documents ``delete`` names (registry
    doc id -> the caller's id) are deleted, and every other stored document
    of the scope is kept. ``deleted`` (registry doc ids) are those of
    ``delete`` that the last run of this pipeline id deleted already: the
    scope need not hold them. ``copies`` (registry doc ids) are the documents
    ``processing.deduplicate`` dropped: those the scope holds are deleted,
    as a corpus run deletes them (their text is another document's), and
    the others, never indexed, are left out."""

    delete: Mapping[str, str] = field(default_factory=dict)
    deleted: frozenset[str] = frozenset()
    copies: frozenset[str] = frozenset()


def _apply_changes(delta: DocumentDelta, changes: DocumentChanges) -> None:
    """Keep what a run of ``changes`` does not name (see ``detect_delta``).

    Raises:
        DocumentNotFoundError: A document to delete is not stored in the
            scope, or is also one the run adds.
    """
    known = changes.deleted.union(delta.deleted)
    missing = sorted(
        given for doc_id, given in changes.delete.items() if doc_id not in known
    )
    if missing:
        raise DocumentNotFoundError(
            f"No document {first_names(map(repr, missing))}"
            + " in the doc-status registry for this index namespace and source "
            "scope: nothing was deleted"
        )
    deleted = set(changes.delete) | changes.copies
    delta.kept = [doc_id for doc_id in delta.deleted if doc_id not in deleted]
    delta.deleted = [doc_id for doc_id in delta.deleted if doc_id in deleted]
    delta.unchanged.extend(delta.kept)


class RetiredScope(NamedTuple):
    """A configured retired scope and the registry scopes it may mean.

    ``ambiguous``: the scopes are different readings of the value (a
    ``source_scope`` name and a directory), so at most one of them may hold
    records; otherwise they are spellings of one scope, all retired.
    """

    value: str
    scopes: tuple[str, ...]
    ambiguous: bool = False


def _as_given(value: str) -> tuple[list[str], bool]:
    return [value], False


def keep_seed_settings_unchanged(
    delta: DocumentDelta, seed_doc_ids: Collection[str]
) -> list[str]:
    """Classify the seed graph shards of ``seed_doc_ids`` that only the
    extraction settings changed (``settings_changed``) unchanged, in place;
    returns them.

    A shard's units are parsed, never extracted: no model setting changes
    what it states, so re-importing it would only delete and re-embed its
    items. Its record keeps the earlier fingerprint, so later runs exempt it
    again. A changed seed (or a schema change that changes its content)
    still changes its content hash, and so the shard.
    """
    seeds = set(seed_doc_ids)
    exempt = [doc_id for doc_id in delta.settings_changed if doc_id in seeds]
    if not exempt:
        return []
    moved = set(exempt)
    delta.changed = [doc_id for doc_id in delta.changed if doc_id not in moved]
    delta.settings_changed = [
        doc_id for doc_id in delta.settings_changed if doc_id not in moved
    ]
    delta.unchanged.extend(exempt)
    logger.info(
        "%d seed graph documents are kept: the extraction settings that "
        "changed do not apply to them",
        len(exempt),
    )
    return exempt


def retired_scope_groups(
    retired: Iterable[str],
    source_scope: str,
    namespace: str,
    readings: Callable[[str], tuple[list[str], bool]] = _as_given,
) -> list[RetiredScope]:
    """The registry scopes to retire for each of the ``retired`` values.

    ``readings`` maps a value to the source scopes it may mean and whether
    they are different readings (default: the value as given). Each source
    scope is normalized the way the registry stores it (see
    :func:`normalize_source_scope`) and joined with the run's ``namespace``
    (:func:`registry_scope`), so retiring only ever reaches records of the
    namespace the run writes.

    Raises:
        ConfigurationError: A retired source scope is empty, or any reading
            of it is the run's own ``source_scope`` (every document of the
            run would be deleted, or, for a bare value that is also a name,
            possibly another corpus's).
    """
    own = normalize_source_scope(source_scope)
    groups: list[RetiredScope] = []
    for value in retired:
        spellings, ambiguous = readings(value)
        normalized = [normalize_source_scope(s) for s in spellings]
        if not value.strip() or not all(normalized):
            raise ConfigurationError(
                "indexing.retire_source_scopes / --retire-source-scope: a "
                "source scope is empty"
            )
        if own in normalized:
            # A bare value is a name (its first reading) and a path: the
            # other reading may be another corpus, so it is never retired on
            # a guess; the hint names the explicit form for it.
            hint = ""
            if ambiguous and normalized[0] == own:
                hint = (
                    f" To retire the directory {value!r} instead, give it as "
                    f"'./{value.strip()}'."
                )
            elif ambiguous:
                hint = (
                    f" As a name, {value!r} may also be another corpus's "
                    "source_scope; to retire that scope, run from a working "
                    f"directory where {value!r} is not this run's directory, "
                    "with the same configuration (the same stores and "
                    "doc-status registry, e.g. the same --config-path)."
                )
            raise ConfigurationError(
                "indexing.retire_source_scopes / --retire-source-scope: "
                f"{value!r} is this run's own source scope. Retiring it would "
                "delete every document of this corpus; retire the scope the "
                f"corpus was indexed under before it moved.{hint}"
            )
        scopes = tuple(dict.fromkeys(registry_scope(namespace, n) for n in normalized))
        groups.append(
            RetiredScope(value.strip(), scopes, ambiguous and len(scopes) > 1)
        )
    return groups


def _groups(retired_scopes: Iterable[str | RetiredScope]) -> list[RetiredScope]:
    return list(
        dict.fromkeys(
            g if isinstance(g, RetiredScope) else RetiredScope(g, (g,))
            for g in retired_scopes
        )
    )


def retire_source_scopes(
    doc_status: DocStatusReader,
    delta: DocumentDelta,
    retired_scopes: Iterable[str | RetiredScope],
    own_scope: str | None = None,
) -> int:
    """Classify every record of ``retired_scopes`` as deleted in ``delta``.

    The run then prunes their exclusive artifacts in its one removal pass
    (artifacts a surviving document shares are kept, stripped of their text
    units) and deletes their records once the removal succeeded, exactly like
    files removed from its own corpus. Costs one registry diff (a projected
    scan) per retired scope.

    A retired scope also matches the stored scopes of its namespace whose
    source scope normalizes to the same value (see
    :func:`normalize_source_scope`): a configured
    ``document_parsing.source_scope`` is stored as given, so a local path
    with a trailing slash would otherwise never match its normalized retire
    value. The stored scopes come from ``delta.stored_scopes``, and
    ``own_scope`` (the run's scope) is never retired.

    A :class:`RetiredScope` retires the records of all its scopes, or,
    when ``ambiguous``, of the one reading that has records.

    Returns:
        The number of records added to ``delta.deleted``.

    Raises:
        ConfigurationError: More than one reading of an ambiguous value has
            records (retiring both could delete another corpus).
    """
    deleted = set(delta.deleted)
    added = 0
    for group in _groups(retired_scopes):
        by_scope = {
            scope: [
                doc_id
                for variant in _stored_scope_spellings(scope, delta.stored_scopes)
                if variant != own_scope
                for doc_id in doc_status.diff({}, scope=variant).deleted
            ]
            for scope in group.scopes
        }
        matched = [scope for scope, ids in by_scope.items() if ids]
        if group.ambiguous and len(matched) > 1:
            raise ConfigurationError(
                f"--retire-source-scope / indexing.retire_source_scopes "
                f"{group.value!r} is ambiguous: the registry holds records "
                f"under each of {', '.join(repr(s) for s in matched)}. Give "
                "the old directory as './<path>' or an absolute path."
            )
        doc_ids = list(
            dict.fromkeys(
                doc_id
                for scope in matched
                for doc_id in by_scope[scope]
                if doc_id not in deleted
            )
        )
        deleted.update(doc_ids)
        if not doc_ids:
            logger.warning(
                "Retired scope %r has no doc-status records (already retired, "
                "or not spelled the way the registry stores it)",
                group.value,
            )
            continue
        logger.warning(
            "Retiring %d doc-status records of scope %r: their exclusive "
            "artifacts are removed by this run",
            len(doc_ids),
            group.value,
        )
        delta.deleted.extend(doc_ids)
        delta.retired.extend(doc_ids)
        added += len(doc_ids)
    return added


def _stored_scope_spellings(retired: str, stored_scopes: Iterable[str]) -> list[str]:
    """``retired`` and every stored scope of its namespace whose source scope
    normalizes to the same value (:func:`stored_source_scopes`)."""
    namespace = scope_namespace(retired)
    if namespace is None:
        return [retired]
    # Never None: the namespace is read from ``retired``.
    source = scope_source(retired, namespace) or ""
    return list(
        dict.fromkeys(
            [
                retired,
                *(
                    registry_scope(namespace, spelling)
                    for spelling in stored_source_scopes(
                        source, namespace, stored_scopes
                    )
                ),
            ]
        )
    )


def other_local_scopes(
    delta: DocumentDelta, scope: str, namespace: str, retired: Iterable[str] = ()
) -> list[str]:
    """Other local source directories with records in the run's namespace.

    Read from ``delta.stored_scopes``, without a registry call. Each is either
    another local corpus written to the same index namespace (possibly on
    another host) or this corpus's location before a move; the two cannot be
    told apart from here, so the caller only reports them.

    Args:
        scope: The run's :func:`registry_scope`, left out.
        namespace: The run's index namespace.
        retired: Registry scopes retired this run, left out with every
            stored spelling of them (see :func:`retire_source_scopes`).

    Returns:
        The source scopes, sorted.
    """
    skip = {
        scope,
        *(
            spelling
            for value in retired
            for spelling in _stored_scope_spellings(value, delta.stored_scopes)
        ),
    }
    return sorted(
        source
        for stored in delta.stored_scopes
        if stored not in skip
        and (source := scope_source(stored, namespace)) is not None
        and is_local_path_scope(source)
    )


def _stop_retrying_exhausted(
    delta: DocumentDelta,
    stored: Mapping[str, DocStatusRecord],
    fingerprints: dict[str, str],
    max_failures: int,
    extraction_fingerprint: str | None = None,
    report_settings_fingerprint: str | None = None,
) -> None:
    """Move changed documents that used up their retries to ``unchanged``.

    A document whose extraction settings changed since it failed is retried
    (its earlier failures were with other settings), and so is one whose
    record holds report settings that changed since.
    ``stored`` holds the changed documents' records, read in one batch.
    """
    exhausted: list[str] = []
    labels: list[str] = []
    for doc_id in delta.changed:
        record = stored.get(doc_id)
        if record is not None and still_excluded(
            record,
            fingerprints[doc_id],
            extraction_fingerprint,
            max_failures,
            report_settings_fingerprint,
        ):
            exhausted.append(doc_id)
            labels.append(record.file_path or doc_id)
    if not exhausted:
        return
    delta.changed = [doc_id for doc_id in delta.changed if doc_id not in exhausted]
    delta.unchanged.extend(exhausted)
    delta.excluded = exhausted
    logger.warning(
        "Not retrying %d documents that failed %d consecutive runs with unchanged "
        "content (kept FAILED; edit the file or raise "
        "indexing.max_document_failures to retry): %s",
        len(exhausted),
        max_failures,
        ", ".join(labels),
    )


def filter_documents_to_process(
    documents: list[Document], delta: DocumentDelta
) -> list[Document]:
    """Return only the documents that need (re)indexing this run (new + changed)."""
    to_process = set(delta.to_process)
    return [
        document for document in documents if document_doc_id(document) in to_process
    ]
