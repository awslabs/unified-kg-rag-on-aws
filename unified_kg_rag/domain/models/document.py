# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
import hashlib
import json
from collections.abc import Collection, Mapping
from enum import Enum
from pathlib import Path, PurePosixPath
from typing import Any, NamedTuple

from pydantic import BaseModel, ConfigDict, Field, field_validator

from unified_kg_rag.domain.languages.code_pages import detect_encoding
from unified_kg_rag.domain.retrieval.source_fields import refuse_document_filter_keys
from unified_kg_rag.shared.logging import get_logger
from unified_kg_rag.shared.utils import (
    lone_surrogate,
    reject_lone_surrogates,
    strip_invisible,
)
from unified_kg_rag.shared.utils.files import atomic_write_text, read_user_text

logger = get_logger(__name__)


def _read_text_autodetect(path: Path) -> str:
    """Read a file as text, falling back to encoding detection.

    Heterogeneous corpora often contain non-UTF-8 files (e.g. cp949, latin-1).
    Attempt UTF-8 first (the common case), then fall back to ``detect_encoding``
    so such files are recovered rather than dropped. The detected encoding is
    logged at debug level, and bytes in no detected encoding are not text, as
    the source parser reads them (``adapters.ingestion.parser``): reading them
    fails.

    Raises:
        UnicodeDecodeError: No encoding is detected (a binary file).
    """
    try:
        # A leading byte-order mark is no text (read_user_text).
        return read_user_text(path)
    except UnicodeDecodeError:
        raw = path.read_bytes()
        encoding = detect_encoding(raw)
        if encoding is None:
            raise
        logger.debug("Detected encoding '%s' for '%s'", encoding, path)
        return raw.decode(encoding).removeprefix("\ufeff")


class DocStatus(str, Enum):
    """Processing lifecycle of a document in the incremental-indexing registry.

    An incremental run records a document PENDING (the write-ahead record)
    before it touches the stores, then PROCESSED once its artifacts are
    written, or FAILED. A document whose processing killed the run
    ``indexing.max_document_attempts`` consecutive runs, the last one
    processing it alone, is QUARANTINED: it is skipped until its content
    changes (``domain.ingestion.attempts``).
    """

    PENDING = "pending"
    PROCESSED = "processed"
    FAILED = "failed"
    QUARANTINED = "quarantined"


# Content hash of a write-ahead record (status PENDING): an incremental run
# writes one for every document it is about to (re)index before it touches the
# stores, and replaces it once the document's artifacts are written. No
# document hashes to it, so a document whose run was interrupted is classified
# changed on the next run (re-extracted, even if its content went back to the
# last indexed version) or deleted if it is gone.
PENDING_CONTENT_HASH = "pending"


class ExtractionSettings(BaseModel):
    """The settings that shaped what a document produced, field by field.

    Built by ``domain.ingestion.cache_keys.extraction_settings``: ``values`` maps
    a configuration path to the value in effect (long values by digest). A
    document's registry record holds the :attr:`fingerprint`; the record
    itself is kept once per index namespace, so a later run can tell which
    settings changed and treat a record that differs only by fields at their
    defaults as unchanged (``cache_keys.changed_settings``).
    """

    version: int = Field(description="Format version of the record")
    values: dict[str, Any] = Field(
        default_factory=dict, description="Configuration path -> value in effect"
    )

    @property
    def fingerprint(self) -> str:
        """Short digest of the record (``DocStatusRecord.extraction_fingerprint``)."""
        payload = json.dumps([self.version, self.values], sort_keys=True, default=str)
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:12]


class DocStatusRecord(BaseModel):
    """Per-document state persisted across indexing runs (DocStatusPort).

    Stores the content hash for change detection and the document's text
    units, by which a delta run finds (and removes or strips) everything the
    document contributed to the stores.
    """

    doc_id: str = Field(
        description="Stable document identifier: ``<index namespace>#<hash of the "
        "namespace, the corpus source scope and the path relative to the corpus "
        "root>``. The namespace prefix is the registry partition the record is "
        "kept in (see ``doc_id_namespace``)"
    )
    content_hash: str = Field(description="Content hash used for change detection")
    source_digest: str | None = Field(
        default=None,
        description="Hash of the source file's bytes and of the parser that "
        "read them (``compute_source_digest``): a run parses a file again "
        "only when it differs. None for a record of an earlier release or of "
        "a document given as text",
    )
    status: DocStatus = Field(
        default=DocStatus.PENDING, description="Current processing status"
    )
    suffix: str = Field(
        default="default",
        description="Item suffix the document's artifacts were written "
        "under, as passed to the indexers. Every "
        "indexing.additional_suffix shares it, so it does not identify the "
        "index namespace: that is the prefix of ``scope`` (scope_namespace)",
    )
    scope: str | None = Field(
        default=None,
        description="Registry scope (index namespace + corpus source) of the run "
        "that recorded the document. A run only treats documents of its own scope "
        "as deleted; None (a record the direct API wrote without a scope) is "
        "never deleted automatically",
    )
    file_path: str | None = Field(
        default=None, description="Source file path relative to the corpus root"
    )
    text_unit_ids: list[str] = Field(
        default_factory=list,
        description="Text-unit ids of this document. Every other artifact is "
        "found in the stores by the text units it cites, so removing the "
        "document removes what it alone states and strips the rest",
    )
    removing: bool = Field(
        default=False,
        description="Whether the last run that changed what the stores hold of "
        "the document was removing it (its file left the corpus, a call "
        "deleted it, or a reset left it out): set before the first removal, "
        "so still set on the next run it means that a part of the document "
        "may be gone, and that run finishes the removal. False again once a "
        "run starts writing the document",
    )
    error_info: str | None = Field(
        default=None, description="Error detail if status is FAILED"
    )
    failure_count: int = Field(
        default=0,
        ge=0,
        description="Consecutive runs that recorded this content FAILED; 0 once "
        "processed, and it starts over when the extraction settings change "
        "or the report settings that ``report_settings_fingerprint`` holds",
    )
    retry_count: int = Field(
        default=0,
        ge=0,
        description="Consecutive runs that failed this content for an error "
        "not its own (an outage, credentials, a rejected setting, a failed "
        "write): reported as retrying, never counted toward "
        "indexing.max_document_failures; 0 once processed or failed for an "
        "error of its own",
    )
    attempt_count: int = Field(
        default=0,
        ge=0,
        description="Consecutive runs that started processing this content "
        "and died before ending (``domain.ingestion.attempts``): a run that "
        "stops cleanly, even on SIGTERM, does not count, and a FAILED or "
        "PROCESSED commit resets it to 0. The attempt in progress is counted "
        "once the next run finds it still open (``attempt_batch``)",
    )
    attempted_hash: str | None = Field(
        default=None,
        description="Content hash of the version the attempts processed (a "
        "PENDING record's ``content_hash`` is ``PENDING_CONTENT_HASH``): only "
        "attempts at the same content count toward quarantine",
    )
    attempt_batch: int | None = Field(
        default=None,
        ge=1,
        description="Documents the run processing this one processes "
        "together: set when a run starts processing the document, cleared "
        "when it ends; still set on the next run means the run died",
    )
    crash_batch: int = Field(
        default=0,
        ge=0,
        description="Documents the last attempt that died processed together "
        "(1: it died processing this document alone; 0: unknown)",
    )
    extraction_fingerprint: str | None = Field(
        default=None,
        description="Fingerprint of the settings that determined the document's "
        "artifacts (parsing through graph resolution: models, prompts, entity "
        "types, chunking...) when it was last extracted. A diff given the run's "
        "fingerprint classifies a document whose stored fingerprint differs as "
        "changed. None (a record written without one, e.g. by the direct API) "
        "is never re-extracted for a settings change",
    )
    report_settings_fingerprint: str | None = Field(
        default=None,
        description="Fingerprint of the report settings "
        "(``graph.community_detection``, the community report prompts and "
        "model: ``cache_keys.report_settings_fingerprint``) of the last run "
        "that counted a failure of this FAILED record, if only its community "
        "reports counted one. A run of other report settings starts the count "
        "over, as one of other extraction settings does, and retries the "
        "document past ``indexing.max_document_failures``. None otherwise: for "
        "example, another stage also counted a failure (the extraction "
        "settings alone key its failures), or a release before the field wrote "
        "the record",
    )
    written_by: str | None = Field(
        default=None,
        description="Pipeline id of the run that wrote the record last. A run "
        "resumed past document_loading recomputes its delta when a record of "
        "it was written by another pipeline id since. None (a record written "
        "before this field existed, or by the direct API) is unknown: only "
        "the content and settings checks decide",
    )
    created_at: str | None = Field(
        default=None,
        description="When a run first registered the document (UTC, ISO 8601); "
        "None for a record written before runs stamped it, or by the direct API",
    )
    updated_at: str | None = Field(
        default=None,
        description="When a run last wrote the record (UTC, ISO 8601): its "
        "status, attempt or lineage changed",
    )


class DocumentLineage(BaseModel):
    """The text units one document produced in an incremental commit.

    A text unit belongs to one document (its id derives from the document's
    registry key), and every graph and vector artifact cites the text units
    it was stated in, so the text units are all a later run needs to remove
    what the document contributed.
    """

    doc_id: str = Field(description="Stable document id these artifacts belong to")
    suffix: str = Field(
        default="default",
        description="Index/label suffix the artifacts were written under",
    )
    file_path: str | None = Field(
        default=None, description="Source file path relative to the corpus root"
    )
    text_unit_ids: list[str] = Field(default_factory=list)
    source_digest: str | None = Field(
        default=None,
        description="The document's source digest, for its record "
        "(``DocStatusRecord.source_digest``)",
    )

    # The per-artifact id lists of earlier releases are gone: passing one is
    # an error, not silently ignored.
    model_config = ConfigDict(extra="forbid")


class StoredDocument(NamedTuple):
    """What the delta rule reads of a stored registry record."""

    content_hash: str
    scope: str | None
    status: str | None  # the record's ``DocStatus`` value
    extraction_fingerprint: str | None
    # The record's ``suffix``; ``None`` when the registry does not read it.
    suffix: str | None = None


def settings_changed(stored: str | None, run: str | None) -> bool:
    """Whether a record extracted with fingerprint ``stored`` was extracted
    with other settings than the run's ``run``; unknown on either side (a
    record without a fingerprint, a run comparing by content) is not."""
    return run is not None and stored not in (None, run)


class DocumentDelta(BaseModel):
    """Partition of an incoming corpus relative to the persisted registry.

    Produced by ``DocStatusPort.diff``: ``changed`` documents exist with a
    different content hash, ``deleted`` were present before but are absent now.
    ``is_empty`` lets an update run short-circuit when nothing changed.
    """

    new: list[str] = Field(
        default_factory=list, description="Doc ids not previously seen"
    )
    changed: list[str] = Field(
        default_factory=list, description="Doc ids whose content hash changed"
    )
    unchanged: list[str] = Field(
        default_factory=list, description="Doc ids with an identical content hash"
    )
    deleted: list[str] = Field(
        default_factory=list,
        description="Doc ids of this run's scope that are no longer in the corpus",
    )
    failed: list[str] = Field(
        default_factory=list,
        description="Doc ids of corpus files that failed to parse or load this "
        "run, and of the stored documents a file or folder it could not read may "
        "hold: those below the folder, and those a pre-parsed file that records "
        "no source path may be (``detect_delta``'s ``unread_folders`` and "
        "``unread_files``). They are "
        "neither processed nor deleted: their indexed content, if any, is kept "
        "until a run reads them successfully",
    )
    stored_scopes: list[str] = Field(
        default_factory=list,
        description="Distinct scopes of the stored records the diff read "
        "(records without a scope left out), sorted. Informational: it never "
        "changes the partition. A store that does not report it leaves it "
        "empty",
    )
    unchanged_suffixes: list[str] | None = Field(
        default=None,
        description="Distinct suffixes of the ``unchanged`` documents' "
        "records, sorted, when the registry read them "
        "(``StoredDocument.suffix``); ``None`` when it did not. No stage "
        "reads it: a run writes one suffix",
    )
    quarantined: list[str] = Field(
        default_factory=list,
        description="Doc ids whose processing of this content died "
        "``indexing.max_document_attempts`` consecutive runs, the last one "
        "processing the document alone: not processed; the run removes what "
        "the attempts wrote and records them QUARANTINED",
    )
    quarantined_unchanged: list[str] = Field(
        default_factory=list,
        description="The ``unchanged`` doc ids whose record is QUARANTINED, "
        "reported by ``DocStatusPort.diff`` (the status is read anyway), so "
        "a raised ``indexing.max_document_attempts`` retries them. A store "
        "that does not report them leaves it empty, and then only an edit "
        "retries a quarantined document",
    )
    excluded: list[str] = Field(
        default_factory=list,
        description="Changed doc ids not retried: they failed "
        "``indexing.max_document_failures`` consecutive runs with this "
        "content and these extraction settings (and these report settings, "
        "if their records hold them). Kept FAILED, and also in "
        "``unchanged``",
    )
    deferred: list[str] = Field(
        default_factory=list,
        description="New or changed doc ids left for a later run while runs "
        "keep dying: the run processes only half of the documents suspected "
        "of killing it (``domain.ingestion.attempts.plan_attempts``). Neither "
        "processed nor deleted; their records are left as they are",
    )
    pending: list[str] = Field(
        default_factory=list,
        description="Doc ids of the index namespace, of any scope, whose stored "
        "record is PENDING: an interrupted run may have written or removed a "
        "part of each. Informational, like ``stored_scopes``: those the run "
        "indexes or removes are in the lists above too",
    )
    kept: list[str] = Field(
        default_factory=list,
        description="Doc ids of the run's scope absent from a run of document "
        "changes (``DataIngestionPipeline.insert_documents`` / "
        "``delete_documents``), which names what it adds, updates and deletes: "
        "kept as stored, and also in ``unchanged``",
    )
    retired: list[str] = Field(
        default_factory=list,
        description="The ``deleted`` doc ids of retired source scopes "
        "(``indexing.retire_source_scopes``), not of the run's own scope",
    )
    scope_documents: int = Field(
        default=0,
        ge=0,
        description="The records of the run's scope the diff read, seed graph "
        "shards aside: its stored documents still in the corpus plus those "
        "gone from it, before any is kept as failed. What "
        "``indexing.max_deletion_share`` takes a share of. Set by "
        "``detect_delta``; 0 from a bare ``diff``",
    )
    seed_deleted: list[str] = Field(
        default_factory=list,
        description="The ``deleted`` doc ids of the run's scope that are seed "
        "graph shards (a seed graph taken out of ``processing.seed_graphs``, "
        "or resharded). ``indexing.max_deletion_share`` does not count them: "
        "the configuration, not the corpus, removed them. Set by "
        "``detect_delta``",
    )
    seed_settings_exempt: list[str] = Field(
        default_factory=list,
        description="The seed graph shards whose stored extraction fingerprint "
        "differs from the run's, classified ``unchanged``: the settings do not "
        "apply to them (``keep_seed_settings_unchanged``). Set by "
        "``detect_delta``",
    )
    settings_changed: list[str] = Field(
        default_factory=list,
        description="The ``changed`` doc ids whose content and status alone "
        "would read unchanged: their stored extraction fingerprint differs "
        "from the run's, so they are re-extracted with the current settings",
    )

    retried: list[str] = Field(
        default_factory=list,
        description="The ``changed`` doc ids whose content is unchanged and "
        "whose record is FAILED: retried. A later rule that takes one out of "
        "``changed`` (excluded, quarantined, deferred) leaves it here; the "
        "run JSON counts those still changed",
    )

    registry_held: bool | None = Field(
        default=None,
        description="Whether a commit of an earlier run recorded a document "
        "of the run's index namespace: the diff read a record of another "
        "scope, an unchanged one, or a changed or deleted one other than the "
        "PENDING attempt record a run opens for a new document "
        "(``delta_detector.committed_record``). A namespace that held "
        "nothing is built in full, even from documents a run that died "
        "before its commit left PENDING. Set by ``detect_delta``; ``None`` "
        "from a bare ``diff`` (or a run saved before this field existed), "
        "read from the lists then (``delta_detector.namespace_was_empty``)",
    )

    @classmethod
    def classify(
        cls,
        incoming: Mapping[str, str],
        stored: Mapping[str, StoredDocument],
        scope: str | None = None,
        extraction_fingerprint: str | None = None,
    ) -> "DocumentDelta":
        """The delta rule every ``DocStatusPort.diff`` applies.

        ``incoming`` is ``{doc_id: content_hash}``, ``stored`` the records the
        store read for the diff. A document is ``new`` without a record,
        ``changed`` when its hash differs or its record is FAILED (so it is
        retried; ``retried`` too when only the status says so), and also when only its extraction settings changed
        (``settings_changed`` too); else ``unchanged`` (and also
        ``quarantined_unchanged`` when its record is QUARANTINED, so a raised
        attempt limit can retry it). With ``scope``, only stored records of
        that scope can be ``deleted``.
        """
        delta = cls()
        for doc_id, content_hash in incoming.items():
            record = stored.get(doc_id)
            if record is None:
                delta.new.append(doc_id)
            elif record.content_hash != content_hash:
                delta.changed.append(doc_id)
            elif record.status == DocStatus.FAILED.value:
                delta.changed.append(doc_id)
                delta.retried.append(doc_id)
            elif settings_changed(
                record.extraction_fingerprint, extraction_fingerprint
            ):
                delta.changed.append(doc_id)
                delta.settings_changed.append(doc_id)
            else:
                delta.unchanged.append(doc_id)
                if record.status == DocStatus.QUARANTINED.value:
                    delta.quarantined_unchanged.append(doc_id)
        delta.deleted = [
            doc_id
            for doc_id, record in stored.items()
            if doc_id not in incoming and (scope is None or record.scope == scope)
        ]
        delta.stored_scopes = sorted(
            {r.scope for r in stored.values() if r.scope is not None}
        )
        delta.pending = [
            doc_id
            for doc_id, record in stored.items()
            if record.status == DocStatus.PENDING.value
        ]
        suffixes = [stored[doc_id].suffix for doc_id in delta.unchanged]
        if None not in suffixes:
            delta.unchanged_suffixes = sorted({s for s in suffixes if s})
        return delta

    @property
    def is_empty(self) -> bool:
        """True when no documents were added, changed, or removed."""
        return not (self.new or self.changed or self.deleted or self.quarantined)

    @property
    def to_process(self) -> list[str]:
        """Doc ids requiring (re)indexing this run: new + changed."""
        return self.new + self.changed


# Document.metadata key holding the values of reserved keys a document gave
# that ingestion ignores (``ignore_metadata_keys``), by key: kept for
# inspection; no stage reads the values (the parsing stage's WARNING names
# the keys).
IGNORED_METADATA_KEY = "ignored_metadata"
# The metadata keys ingestion sets on a document: its index and filters, its
# identity (relative path, registry namespace and source, source digest), the
# run's own state (a stand-in for a file the run did not parse, a seed
# graph's shard), its page offsets and the directory loader's fields. A
# parsed file's metadata never sets them (a PDF's information dictionary
# holds any key its author wrote): the document converter ignores them.
# ``tests/unit/test_reserved_metadata.py`` pins every constant that names one.
RESERVED_METADATA_KEYS = frozenset(
    {
        "file_extension",
        "file_size",
        "filters",
        IGNORED_METADATA_KEY,
        "index",
        "page_offsets",
        "registry_namespace",
        "registry_source",
        "relative_path",
        "seed_graph",
        "source_digest",
        "source_directory",
        "source_kind",
        "unparsed_content_hash",
        "walked_drive_folder",
    }
)
# The reserved keys only a run sets, on the documents it makes itself: a
# stand-in for a file it did not parse (``unparsed_content_hash``) and a seed
# graph's shard (``source_kind``, ``seed_graph``). A pre-parsed ``Document``
# JSON never sets them; its other keys stand (its ``filters`` filter it, its
# ``index`` must be the run's namespace, and the loading stage derives its
# identity again).
RUN_METADATA_KEYS = frozenset({"seed_graph", "source_kind", "unparsed_content_hash"})
# The reserved keys an ``InputDocument`` may not give: those ingestion sets
# on it (its index, filters, identity and the directory loader's fields) and
# the run's own state. It may give the other four: ingestion sets
# them only on a parsed file, or derives or ignores them, and none of them
# places a document or makes it a stand-in or a seed graph's shard.
_INPUT_RESERVED_METADATA_KEYS = RESERVED_METADATA_KEYS - {
    IGNORED_METADATA_KEY,
    "page_offsets",
    "source_digest",
    "walked_drive_folder",
}


def ignore_metadata_keys(metadata: dict[str, Any], keys: Collection[str]) -> list[str]:
    """Move the ``keys`` that ``metadata`` holds under
    :data:`IGNORED_METADATA_KEY`, in place, and return them, sorted.

    Their values stay on the document for inspection; no stage reads them
    there, so a document cannot set its namespace, filters, identity or run
    state through them. A value ``metadata`` already held under that key is
    kept inside it, under the same key.
    """
    moved = sorted(key for key in keys if key in metadata)
    if moved:
        ignored = {key: metadata.pop(key) for key in moved}
        if IGNORED_METADATA_KEY in metadata:
            ignored[IGNORED_METADATA_KEY] = metadata.pop(IGNORED_METADATA_KEY)
        metadata[IGNORED_METADATA_KEY] = ignored
    return moved


FilterValue = str | int | float | bool


def _reject_lone_surrogates_in(value: Any) -> None:
    """:func:`reject_lone_surrogates` for every text of a JSON value, its
    keys too."""
    if isinstance(value, str):
        reject_lone_surrogates(value, "a text")
    elif isinstance(value, Mapping):
        for key, item in value.items():
            _reject_lone_surrogates_in(key)
            _reject_lone_surrogates_in(item)
    elif isinstance(value, list | tuple | set | frozenset):
        for item in value:
            _reject_lone_surrogates_in(item)


class InputDocument(BaseModel):
    """A document given from memory to ``DataIngestionPipeline.insert_documents``.

    ``id`` is the document's key in its source scope, as a relative path is
    for a corpus directory: inserting the same id again updates it, and
    ``delete_documents`` removes it by it. ``filters`` are its document
    attributes (queries filter on ``attr_<key>``), ``metadata`` is kept on
    the document as given; a key ingestion sets on it, or a run's own state
    (:data:`RUN_METADATA_KEYS`), is refused.
    """

    model_config = ConfigDict(extra="forbid")

    id: str = Field(
        min_length=1,
        max_length=512,
        description="Key of the document in its source scope: a relative path "
        "('contracts/2024-07.txt', 'ticket-1832'), without '..', a leading "
        "'/' or empty segments",
    )
    text: str = Field(description="The document's plain text")
    file_name: str | None = Field(
        default=None,
        description="Name the document is cited by; the last segment of id "
        "when unset",
    )
    filters: dict[str, FilterValue | list[FilterValue]] = Field(
        default_factory=dict,
        description="Document attributes a query filters on as attr_<key>",
    )
    metadata: dict[str, Any] = Field(
        default_factory=dict,
        description="Other metadata, stored on the document as given",
    )

    @field_validator("*")
    @classmethod
    def _check_unicode(cls, value: Any) -> Any:
        _reject_lone_surrogates_in(value)
        return value

    @field_validator("id")
    @classmethod
    def _check_id(cls, value: str) -> str:
        path = PurePosixPath(value)
        if (
            value != value.strip()
            or "\\" in value
            or any(ord(c) < 32 for c in value)
            or path.is_absolute()
            or value.endswith("/")
            or "//" in value
            or any(part in ("", ".", "..") for part in value.split("/"))
        ):
            raise ValueError(
                f"document id {value!r} must be a relative path: no '..', '.', "
                "leading or trailing '/', empty segment, backslash or control "
                "character, and no surrounding whitespace"
            )
        return value

    @field_validator("text")
    @classmethod
    def _check_text(cls, value: str) -> str:
        if not strip_invisible(value):
            raise ValueError("document text is empty")
        return value

    @field_validator("filters")
    @classmethod
    def _check_filters(
        cls, value: dict[str, FilterValue | list[FilterValue]]
    ) -> dict[str, FilterValue | list[FilterValue]]:
        # Read in NFC, as ingestion stores them (refuse_document_filter_keys).
        refuse_document_filter_keys(value)
        return value

    @field_validator("metadata")
    @classmethod
    def _check_metadata(cls, value: dict[str, Any]) -> dict[str, Any]:
        reserved = sorted(_INPUT_RESERVED_METADATA_KEYS & value.keys())
        if reserved:
            raise ValueError(
                f"metadata keys {reserved} are set by ingestion (document "
                "attributes go in filters)"
            )
        return value

    @property
    def cited_name(self) -> str:
        """The name the document is cited by (``file_name``, else the last
        segment of ``id``)."""
        return self.file_name or PurePosixPath(self.id).name


class _RecordedSource(BaseModel):
    """The source path a pre-parsed ``Document`` JSON records, read from one
    that is no valid ``Document`` (:meth:`Document.recorded_file_path`)."""

    file_path: str


class Document(BaseModel):
    """A parsed source document — a pure domain model (no LangChain base).

    LangChain loader output is converted into this model at the adapter/shared
    boundary (``adapters.ingestion.document_converter``). ``page_content`` keeps the
    field name LangChain's Document used and is the document's only copy of
    its text.
    """

    page_content: str = Field(description="Full plain-text content of the document")
    document_id: str = Field(description="Unique identifier for the document")
    file_name: str = Field(description="Name of the source file")
    file_path: str = Field(description="Path to the source file")
    metadata: dict[str, Any] = Field(
        default_factory=dict, description="Additional metadata about the document"
    )
    error_info: str | None = Field(
        default=None, description="Error information if document processing failed"
    )

    @field_validator("document_id", "file_name", mode="before")
    @classmethod
    def validate_non_empty_string(cls, v: str) -> str:
        if not isinstance(v, str) or not v.strip():
            raise ValueError("must be a non-empty string")
        return v.strip()

    @field_validator("file_path", mode="before")
    @classmethod
    def validate_file_path(cls, v: Any) -> str:
        return str(v)

    @classmethod
    def from_json_file(cls, input_path: str | Path) -> "Document":
        path = Path(input_path)
        if not path.is_file():
            raise FileNotFoundError(f"JSON file not found at '{path}'")

        data = json.loads(_read_text_autodetect(path))
        if isinstance(data, dict):  # anything else, model_validate refuses
            data.setdefault("page_content", "")
        return cls.model_validate(data)

    @staticmethod
    def recorded_file_path(input_path: str | Path) -> str | None:
        """The source path (``file_path``) the ``Document`` JSON file at
        ``input_path`` records, as text, also when the file is no valid
        ``Document`` (another field missing or invalid); ``None`` when it is
        no JSON object or records none (or one that is not valid Unicode,
        which keys no document). A pre-parsed document is keyed by
        that path when it lies under the corpus root, so a file that fails
        to load still names its document's key."""
        try:
            data = json.loads(_read_text_autodetect(Path(input_path)))
            recorded = _RecordedSource.model_validate(data).file_path
        except Exception:  # noqa: BLE001 - a best-effort read of a failed file
            return None
        return recorded if recorded.strip() and not lone_surrogate(recorded) else None

    def to_json_file(self, output_path: str | Path | None = None, **kwargs: Any) -> str:
        kwargs.setdefault("indent", 2)
        json_data = self.model_dump_json(**kwargs)

        if output_path:
            path = Path(output_path)
            path.parent.mkdir(parents=True, exist_ok=True)
            atomic_write_text(path, json_data)

        return json_data

    @property
    def is_error(self) -> bool:
        return self.error_info is not None

    def __str__(self) -> str:
        status = "ERROR" if self.is_error else "OK"
        return f"Document(id={self.document_id}, file='{self.file_name}', chars={len(self.page_content)}, status={status})"
