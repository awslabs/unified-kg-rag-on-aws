# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""One identity rule for source documents.

A document is identified by its path *relative to the corpus root*, and a
document *version* by that path plus a hash of its full text. Without the
doc-status registry the version id does not depend on where the corpus sits
(the same corpus synced to ``/tmp/graphrag-source`` on one machine and
checked out under ``~/corpus`` on another yields the same ``document_id`` and
text-unit ids). The registry key does: it also holds the corpus source
scope, which defaults to the resolved source directory, and an incremental
run keys ``document_id`` (so the text-unit ids) by it
(``assign_registry_source``). So with the registry on, a corpus keeps its
records and its text-unit ids across runs only from the same directory or
with a fixed ``document_parsing.source_scope`` (the records of a corpus that
moved stay under the old scope until a run retires it, see
``indexing.retire_source_scopes``):

* ``compute_doc_id(relative_path, namespace, source_scope)`` -- the registry
  key of a document across runs: the index namespace (suffix, plus any
  additional suffix), the corpus source scope and the relative path. The
  namespace keeps two tenants' identically named files apart even when both
  corpora are staged in the same directory; the source scope keeps two
  corpora written to one namespace apart when both contain the same relative
  path. A document read outside an incremental run has no source scope
  (namespace and path only).
* ``compute_text_hash(text)`` -- content fingerprint (change detection).
* ``compute_source_digest(raw, parser)`` -- the hash of a source file's
  bytes and the parser that reads them. A registry record keeps it, so a run
  reads (parses) only the files whose digest changed: the same bytes through
  the same parser give the same text (an *unparsed* document stands in for
  the others, with its record's content hash).
* ``compute_document_id(source_key, content_hash)`` -- the per-version
  ``Document.document_id`` that text-unit ids derive from. Hashing the full
  text, not a prefix, keeps two files with the same name and the same opening
  lines from colliding. An incremental run keys it by the registry key
  (``assign_registry_source``), so a text unit belongs to one registry record.

Absolute paths only appear when no corpus root is known (a document parsed
outside the pipeline); the pipeline stages re-derive the id against the root.
"""

from __future__ import annotations

import codecs
import hashlib
import json
import re
from collections.abc import Iterable
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import TYPE_CHECKING, Any

from unified_kg_rag.domain.models.config import Constants
from unified_kg_rag.domain.retrieval.source_fields import (
    FILE_FILTER_KEY,
    FOLDER_FILTER_KEY,
    document_filter_value,
    refuse_keys_composed_twice,
    safe_relative_path,
)
from unified_kg_rag.domain.retrieval.store_names import namespace_suffix
from unified_kg_rag.shared.utils.common import compute_hash, generate_stable_id

if TYPE_CHECKING:
    from unified_kg_rag.domain.models.config import IndexingConfig
    from unified_kg_rag.domain.models.document import Document

# Document.metadata key holding the path relative to the corpus root (the
# directory loader already records it under this name).
RELATIVE_PATH_KEY = "relative_path"
# Document.metadata key holding the registry namespace the document belongs to.
REGISTRY_NAMESPACE_KEY = "registry_namespace"
# Document.metadata key holding the corpus source scope the document was read
# from (``document_parsing.source_scope``, else the resolved source directory).
REGISTRY_SOURCE_KEY = "registry_source"

# Document.metadata key holding the document's source digest
# (compute_source_digest), recorded by the doc-status registry.
SOURCE_DIGEST_KEY = "source_digest"
# Document.metadata key of a document whose source file this run did not
# parse (its source digest is the one its PROCESSED registry record holds):
# that record's content hash. Its page_content is empty until it is read.
UNPARSED_CONTENT_HASH_KEY = "unparsed_content_hash"

# A document without an index value is registered under the default index
# suffix.
DEFAULT_NAMESPACE: str = Constants.DEFAULT_SUFFIX.value

_ID_HASH_LENGTH = 32

# ``scheme://`` at the start of a source scope (``s3://bucket/prefix/``).
_URI_SCHEME = re.compile(r"^[A-Za-z][A-Za-z0-9+.-]*://")
_S3_URI = re.compile(r"^s3://", re.IGNORECASE)


def normalize_source_path(file_path: str | Path) -> str:
    """Return ``file_path`` as a POSIX string without a leading ``./``."""
    return PurePosixPath(str(file_path).replace("\\", "/")).as_posix()


def relative_source_path(file_path: str | Path, source_root: str | Path) -> str | None:
    """Return ``file_path`` relative to ``source_root`` (POSIX), or ``None``
    when the file is not under the root."""
    path = Path(file_path)
    root = Path(source_root)
    try:
        return path.relative_to(root).as_posix()
    except ValueError:
        pass
    # Resolved only when needed: two filesystem walks per document.
    try:
        return path.resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        return None


def keyed_relative_path(
    file_path: str | Path, source_root: str | Path, read_from: str | None = None
) -> str:
    """The relative path a document recording ``file_path`` is keyed by (its
    registry key and ids): ``file_path`` relative to ``source_root`` when it
    lies under the root, else ``read_from`` (the relative path of the file
    the loader read the document from: a pre-parsed ``Document`` JSON's
    own), else ``file_path`` as given.

    So a pre-parsed document is keyed by the source path its JSON records
    when that lies under the corpus root, and by its JSON file's path when
    it records one elsewhere."""
    return (
        relative_source_path(file_path, source_root)
        or read_from
        or normalize_source_path(file_path)
    )


# The suffix of a pre-parsed ``Document`` JSON file, the files the loading
# stage reads when the parsing stage does not run (``DirectoryLoader``).
PRE_PARSED_SUFFIX = ".json"


def names_pre_parsed_file(relative_path: str | None) -> bool:
    """Whether a pre-parsed document keyed by ``relative_path`` (a registry
    record's ``file_path``) is taken to be keyed by the JSON file it was read
    from: a path with :data:`PRE_PARSED_SUFFIX`. Any other path is a source
    path a document recorded for itself under the corpus root
    (:func:`keyed_relative_path`), and which JSON file holds it is unknown."""
    return (
        relative_path is not None
        and PurePosixPath(normalize_source_path(relative_path)).suffix.lower()
        == PRE_PARSED_SUFFIX
    )


def compute_text_hash(text: str) -> str:
    """Content hash used for change detection and document-version ids."""
    return compute_hash(text, length=_ID_HASH_LENGTH)


def compute_source_digest(
    raw: Iterable[bytes],
    parser_fingerprint: str,
    non_utf8_encoding: str | None = None,
) -> str:
    """The digest of a source file's bytes (``raw``, in order) as
    ``parser_fingerprint`` (the parser's identity and version) reads them:
    equal digests give equal parsed text.

    ``non_utf8_encoding`` is the encoding the parser reads bytes in that do
    not decode as UTF-8 (``processing.document_parsing.encoding``, for a
    loader that takes one): bytes that do not are keyed with it too, so
    setting or changing it parses those files again. Bytes that decode as
    UTF-8 are read as UTF-8 whatever it is, and keep their digest; ``None``
    (detected per file) keys none."""
    digest = hashlib.sha256(parser_fingerprint.encode("utf-8"))
    digest.update(b"\0")
    decoder = codecs.getincrementaldecoder("utf-8")() if non_utf8_encoding else None
    utf8 = True
    for chunk in raw:
        digest.update(chunk)
        if decoder is not None and utf8:
            try:
                decoder.decode(chunk)
            except UnicodeDecodeError:
                utf8 = False
    if decoder is not None and utf8:
        try:
            decoder.decode(b"", final=True)
        except UnicodeDecodeError:
            utf8 = False
    if not utf8:
        digest.update(b"\0encoding=" + str(non_utf8_encoding).encode("utf-8"))
    return digest.hexdigest()[:_ID_HASH_LENGTH]


def is_unparsed(document: Document) -> bool:
    """Whether ``document`` stands in for a source file this run did not
    parse (:data:`UNPARSED_CONTENT_HASH_KEY`)."""
    return isinstance(document.metadata.get(UNPARSED_CONTENT_HASH_KEY), str)


def path_filters(relative_path: str) -> dict[str, str | list[str]]:
    """The path filters of a document at ``relative_path`` (POSIX): ``file``
    is the path itself, ``folder`` each folder that holds it, outermost
    first (``a/b/c.txt``: ``["a", "a/b"]``), so ``attr_folder: a`` matches
    every document below ``a``. A document at the corpus root has no
    ``folder``. Both are NFC (:func:`document_filter_value`); the relative path
    the document's identity derives from is kept as given.

    Example:
        >>> path_filters("contracts/2024/acme.txt")
        {'file': 'contracts/2024/acme.txt', 'folder': ['contracts', 'contracts/2024']}
        >>> path_filters("notes.txt")
        {'file': 'notes.txt'}
    """
    path = document_filter_value(relative_path)
    parts = PurePosixPath(path).parts[:-1]
    folders = ["/".join(parts[: i + 1]) for i in range(len(parts))]
    filters: dict[str, str | list[str]] = {FILE_FILTER_KEY: path}
    if folders:
        filters[FOLDER_FILTER_KEY] = folders
    return filters


def stamp_path_filters(
    document: Document, relative_path: str, *, under_root: bool = False
) -> None:
    """Add :func:`path_filters` of ``document``'s ``relative_path`` to its
    ``filters`` metadata, in place (a new dict: the metadata's may be
    shared), keeping a key its filters already give, each text value in NFC
    as a stamped one (:func:`document_filter_value`). No stamp for a path that is not
    relative to the corpus root (``safe_relative_path``: a document parsed
    outside the pipeline names where it lived); ``under_root`` (the corpus
    walk's own path) reads a first folder named like a drive (``x:``) as a
    folder."""
    key = Constants.FILTERS.value
    given = document.metadata.get(key)
    given = _nfc_filters(given) if isinstance(given, dict) else {}
    relative = safe_relative_path(relative_path, under_root=under_root)
    if relative is None:
        if given:
            document.metadata[key] = given
        return
    document.metadata[key] = {**path_filters(relative), **given}


def _nfc_filters(filters: dict[str, Any]) -> dict[str, Any]:
    """``filters`` (a new dict) with each key and each text value, in a list
    too, in NFC (:func:`document_filter_value`): a query's ``attr_<key>``
    is composed so too. Two keys that compose to one are refused
    (:func:`refuse_keys_composed_twice`): one would replace the other."""
    refuse_keys_composed_twice(filters)

    def nfc(value: Any) -> Any:
        if isinstance(value, str):
            return document_filter_value(value)
        if isinstance(value, list):
            return [nfc(item) for item in value]
        return value

    return {document_filter_value(name): nfc(value) for name, value in filters.items()}


def compute_document_id(source_key: str, content_hash: str) -> str:
    """Per-version document id: the document's source key plus its content."""
    return generate_stable_id(f"doc:{source_key}:{content_hash}")


def compute_text_unit_id(document_id: str, chunk_id: int) -> str:
    """Id of chunk ``chunk_id`` of the document version ``document_id``
    (:func:`compute_document_id`): a changed document's text units all get
    new ids."""
    return generate_stable_id(f"text_unit:{document_id}:{chunk_id}")


def text_unit_ids(document_id: str, count: int) -> set[str]:
    """The ids of the document version ``document_id``'s ``count`` text
    units: the chunker numbers them from 1."""
    return {compute_text_unit_id(document_id, n) for n in range(1, count + 1)}


def store_namespace_tag(indexing: IndexingConfig) -> str | None:
    """Tag of the store set ``indexing``'s index and label prefixes name.

    The OpenSearch ``*_index_prefix`` and Neptune ``*_label_prefix`` settings
    pick the physical stores as much as the suffixes do, so two configurations
    that differ only in them must not share a registry namespace: artifact ids
    are content-derived, and removal planning would count the other store
    set's records as owners of ids it does not hold. ``None`` while every
    prefix is at its default, so a default configuration keeps the namespace
    (and registry keys) it always had; otherwise a hash of the prefixes that
    differ from their defaults (a prefix added later, left at its default,
    does not move the tag). Neptune prefixes compare capitalized, as the
    labels are named.
    """
    changed: dict[str, str] = {}
    for section in (indexing.opensearch, indexing.neptune):
        for name, field in type(section).model_fields.items():
            if not name.endswith("_prefix"):
                continue
            value, default = getattr(section, name), field.default
            if section is indexing.neptune:
                value, default = value.capitalize(), default.capitalize()
            if value != default:
                changed[name] = value
    if not changed:
        return None
    return compute_hash(json.dumps(changed, sort_keys=True), length=12)


def registry_namespace(
    suffix: str | None,
    additional_suffix: str | None = None,
    store_tag: str | None = None,
) -> str:
    """The index namespace a document's artifacts are written to.

    Mirrors how the indexers name indices/labels: the item suffix (``index``
    attribute, ``default`` when unset) plus ``indexing.additional_suffix``,
    plus ``@<store_tag>`` (:func:`store_namespace_tag`) when the index or
    label prefixes are not the defaults. An item suffix never contains ``@``,
    so a tagged namespace cannot equal an untagged one.
    """
    namespace = namespace_suffix(suffix)
    if additional_suffix:
        namespace = f"{namespace}-{additional_suffix}"
    return f"{namespace}@{store_tag}" if store_tag else namespace


def config_registry_namespace(indexing: IndexingConfig, suffix: str | None) -> str:
    """:func:`registry_namespace` of item ``suffix`` under ``indexing``."""
    return registry_namespace(
        suffix, indexing.additional_suffix, store_namespace_tag(indexing)
    )


def compute_doc_id(
    relative_path: str | Path,
    namespace: str = DEFAULT_NAMESPACE,
    source_scope: str | None = None,
) -> str:
    """Registry key of a document: ``<index namespace>#<hash>`` of its index
    namespace, corpus source scope and relative path (the namespace prefix
    is its registry partition, see :func:`doc_id_namespace`).

    ``source_scope=None`` keys by namespace and relative path only, which
    two corpora written to one namespace share for files with the same
    relative path; an incremental run always passes its source scope.
    """
    path = normalize_source_path(relative_path)
    key = (
        f"{namespace}\x00{path}"
        if source_scope is None
        else f"{namespace}\x00{source_scope}\x00{path}"
    )
    return (
        f"{namespace}{_NAMESPACE_SEPARATOR}{compute_hash(key, length=_ID_HASH_LENGTH)}"
    )


# Separates a doc_id's index namespace from its hash. A namespace never holds
# it (suffixes are safe names; the store tag is a hex hash after "@").
_NAMESPACE_SEPARATOR = "#"


def doc_id_namespace(doc_id: str) -> str:
    """The index namespace a registry key names: its registry partition.

    A key :func:`compute_doc_id` made is ``<namespace>#<hash>``; any other
    (a caller's own id) belongs to the default namespace.
    """
    namespace, separator, _ = doc_id.rpartition(_NAMESPACE_SEPARATOR)
    return namespace if separator and namespace else DEFAULT_NAMESPACE


def is_local_path_scope(source_scope: str) -> bool:
    """Whether ``source_scope`` names a local directory (an absolute path).

    A scope that defaulted to the resolved source directory is one; a URI
    (``s3://...``) or a relative name (a fixed
    ``document_parsing.source_scope``) is not. Only the string is inspected,
    never the filesystem: whether a directory exists on this host says
    nothing about the corpus another host indexes from the same path.
    """
    if _URI_SCHEME.match(source_scope):
        return False
    return source_scope.startswith("/") or PureWindowsPath(source_scope).is_absolute()


def normalize_source_scope(source_scope: str) -> str:
    """``source_scope`` in the form two spellings of one corpus compare equal.

    A local path loses trailing and repeated slashes (the pipeline stores the
    resolved directory, which has neither). A ``..`` segment is kept:
    ``a/link/..`` is not ``a`` when ``link`` is a symlink, and only the
    string is read here. An ``s3://`` URI loses its
    trailing slashes: the container entrypoint's S3 sync (as ``aws s3
    sync`` does) reads ``s3://bucket/corpus`` and ``s3://bucket/corpus/`` as
    the same folder.
    Any other URI or a name is kept as is.

    Records keep the spelling their run used (it is part of their key), so
    this is for comparing scopes, not for keying them.
    """
    scope = source_scope.strip()
    if _S3_URI.match(scope):
        stripped = scope.rstrip("/")
        return stripped if len(stripped) > len("s3://") else scope
    if scope.startswith("/") and not _URI_SCHEME.match(scope):
        return PurePosixPath(scope).as_posix()
    return scope
