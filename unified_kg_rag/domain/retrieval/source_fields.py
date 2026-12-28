# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""What a retrieved item or reported source says about itself, read one way
for every surface (the console, the MCP tools, ``run-rag``, citations,
evaluation): its id lists, documents, file name, title, the entities it is
about and its seed-graph provenance.

The id lists are decoded once, where a result enters the domain
(``RetrievalResult`` validates its metadata through
:func:`decode_list_fields`): a graph store returns a one-element list as its
value (Gremlin ``valueMap``) and an edge holds a list as its JSON string, so
every reader re-wrapped them before. Past that boundary a list field is a
``list[str]``.
"""

from __future__ import annotations

import json
import math
import re
import unicodedata
from collections.abc import Iterable, Mapping
from typing import Any

from pydantic import BaseModel, Field

from unified_kg_rag.domain.retrieval.section_types import SectionType
from unified_kg_rag.shared.exceptions import InvalidFilterError
from unified_kg_rag.shared.utils import lone_surrogate

# The metadata keys that hold id lists (stored items' lineage and links,
# a report's findings lineage, an item's evidence kinds).
LIST_FIELDS = frozenset(
    {
        "text_unit_ids",
        "document_ids",
        "entity_ids",
        "relationship_ids",
        "community_ids",
        "source_kinds",
        "findings_text_unit_ids",
        "findings_document_ids",
    }
)


def id_list(value: Any) -> list[str]:
    """A stored id list as strings: a list (its empty values dropped), a
    list's JSON string, or one id as the value."""
    if isinstance(value, str) and value.startswith("["):
        try:
            value = json.loads(value)
        except ValueError:
            return [value]
    if isinstance(value, str):
        return [value] if value else []
    if isinstance(value, list | tuple | set | frozenset):
        return [str(v) for v in value if v is not None and v != ""]
    return [] if value is None else [str(value)]


_STR = frozenset({str})


def _decoded(value: Any) -> bool:
    """Whether ``value`` is a list of non-empty strings already. Checked
    in C (a hub entity's lineage holds thousands of ids, read on every
    hit): every item truthy, and of type ``str``."""
    return isinstance(value, list) and all(value) and set(map(type, value)) <= _STR


def decode_list_fields(metadata: dict[str, Any]) -> dict[str, Any]:
    """``metadata`` with every :data:`LIST_FIELDS` value a ``list[str]``
    (itself when it already is: no copy)."""
    stale = [
        key
        for key in LIST_FIELDS.intersection(metadata)
        if metadata[key] is not None and not _decoded(metadata[key])
    ]
    if not stale:
        return metadata
    return {**metadata, **{key: id_list(metadata[key]) for key in stale}}


def listed(metadata: Mapping[str, Any], key: str) -> list[str]:
    """The id list ``metadata`` holds at ``key`` (empty when absent)."""
    value = metadata.get(key)
    return value if isinstance(value, list) else id_list(value)


def _attributes(metadata: Mapping[str, Any]) -> Mapping[str, Any]:
    attributes = metadata.get("attributes")
    return attributes if isinstance(attributes, Mapping) else {}


def document_ids(metadata: Mapping[str, Any]) -> list[str]:
    """The documents an item rests on: its ``document_ids``, else its
    ``document_id`` (a text unit stores it in its attributes)."""
    for value in (
        metadata.get("document_ids"),
        metadata.get("document_id"),
        _attributes(metadata).get("document_id"),
    ):
        if found := id_list(value):
            return found
    return []


def file_name(metadata: Mapping[str, Any]) -> str | None:
    """The file a text unit was chunked from, as its name (the last path
    segment, ``/`` or ``\\``): ``file_name``, else ``file_path``, of its
    stored ``attributes`` first, then of the metadata itself. Never a path."""
    for source in (_attributes(metadata), metadata):
        for key in ("file_name", "file_path"):
            value = source.get(key)
            if isinstance(value, list) and len(value) == 1:
                value = value[0]
            if isinstance(value, str) and value.strip():
                return value.strip().replace("\\", "/").rsplit("/", 1)[-1]
    return None


# The document filters ingestion stamps on every corpus document (a seed
# graph's shard aside), from its relative path, so a query is scoped to a
# file (``attr_file``) or a folder at any depth (``attr_folder``) with the
# filters every store already applies. A key the document's own filters
# give (``InputDocument.filters``) is kept as given. Here, beside the read
# side of the path (``relative_path``), which the ingestion and retrieval
# code both import.
FILE_FILTER_KEY = "file"
FOLDER_FILTER_KEY = "folder"
PATH_FILTER_KEYS: tuple[str, ...] = (FILE_FILTER_KEY, FOLDER_FILTER_KEY)
# Attribute (and Document.metadata key) set, true, only by the corpus walk's
# identity on a path whose first folder is named like a drive (``x:/y.txt``,
# ``assign_document_identity``): that path is under the corpus root, though a
# document's own path of the same shape names a drive. Absent otherwise.
WALKED_DRIVE_FOLDER_KEY = "walked_drive_folder"


def document_filter_value(value: str) -> str:
    """A document filter's text value (a path filter's or one the
    document's own filters give) in the one form ingestion stores it and a
    query compares it in: NFC. A file system or a metadata file may give a
    name decomposed (NFD Hangul from macOS or an archive tool) while a user
    types it composed, and the stores compare values as written."""
    return unicodedata.normalize("NFC", value)


def refuse_keys_composed_twice(keys: Iterable[str]) -> None:
    """Refuse document filter ``keys`` (a document's own filters, a seed
    graph's, a query's ``attr_<key>``) of which two compose to one key in
    NFC (:func:`document_filter_value`): one key given composed and
    decomposed ("분류" and its NFD jamo), or in two decomposed spellings
    ("Å" as U+212B and as A + U+030A). Both forms name one stored key, so
    one value would replace the other's silently.

    Raises:
        InvalidFilterError: Two of ``keys`` compose to one, named in NFC.
    """
    if twice := _composed_twice(keys):
        raise InvalidFilterError(
            f"filter key {', '.join(repr(name) for name in twice)} given twice, "
            "in two Unicode forms (composed and decomposed); give it once"
        )


def _composed_twice(keys: Iterable[str]) -> list[str]:
    """The NFC keys two of ``keys`` compose to, sorted."""
    composed: dict[str, int] = {}
    for key in keys:
        name = document_filter_value(key)
        composed[name] = composed.get(name, 0) + 1
    return sorted(name for name, count in composed.items() if count > 1)


# A document filter key is one OpenSearch field name segment (attr_<key>):
# no "." (an object path) and no space, at most this many characters.
MAX_FILTER_KEY_LENGTH = 128
# What a document filter key is, read in NFC (is_document_filter_key).
FILTER_KEY_RULE = (
    f"1 to {MAX_FILTER_KEY_LENGTH} letters of any script with their marks, "
    "digits, '_' and '-' (no '.' or space)"
)
# The document filter every item of a seed graph carries, its name
# (``domain.ingestion.seed_graph.SEED_FILTER_KEY``): what a query on it
# keeps is what the seed states, so no document's own filters and no seed
# graph's ``filters`` may give it. A query may name it (``attr_seed_graph``).
RESERVED_FILTER_KEYS = frozenset({"seed_graph"})


def _key_character(char: str) -> bool:
    return char.isalnum() or char in "_-" or unicodedata.category(char)[0] == "M"


def is_document_filter_key(name: str) -> bool:
    """Whether ``name``, a key in NFC, is a document filter key
    (:data:`FILTER_KEY_RULE`): letters of any script with their combining
    marks (a Devanagari or Thai vowel sign, an Arabic haraka, an accent NFC
    has no precomposed letter for), digits, ``_`` and ``-``, not starting
    with a mark."""
    return (
        0 < len(name) <= MAX_FILTER_KEY_LENGTH
        and unicodedata.category(name[0])[0] != "M"
        and all(map(_key_character, name))
    )


def document_filter_key(key: str) -> str:
    """``key`` as a document filter key: composed (NFC,
    :func:`document_filter_value`) first, then checked
    (:func:`is_document_filter_key`). The one rule of every side that names
    one: a document's own filters (``InputDocument.filters``, a pre-parsed
    document's ``filters`` metadata), a seed graph's ``filters`` and a
    query's ``attr_<key>`` (``attributes.filters.<key>``), so a key one side
    takes no other refuses.

    Raises:
        InvalidFilterError: The key is no document filter key, named in NFC.
    """
    name = document_filter_value(key)
    if not is_document_filter_key(name):
        raise InvalidFilterError(f"filter key {name!r}: {FILTER_KEY_RULE}")
    return name


def refuse_document_filter_keys(keys: Iterable[str]) -> None:
    """Refuse the ``keys`` a document's own filters, or a seed graph's,
    give: two that compose to one (:func:`refuse_keys_composed_twice`), one
    that is no document filter key (:func:`document_filter_key`) and a
    reserved one (:data:`RESERVED_FILTER_KEYS`).

    Raises:
        InvalidFilterError: A key is refused, named in NFC.
    """
    keys = list(keys)
    refuse_keys_composed_twice(keys)
    for key in keys:
        if (name := document_filter_key(key)) in RESERVED_FILTER_KEYS:
            raise InvalidFilterError(
                f"filter key {name!r} is reserved: every item of a seed graph "
                "carries its name under it"
            )


def document_filter_keys_refusal(keys: Iterable[str]) -> str | None:
    """Why :func:`refuse_document_filter_keys` refuses ``keys``, naming no
    key (a pre-parsed document's keys are its metadata, which a log line
    leaves out), or ``None`` when it takes them."""
    keys = list(keys)
    if _composed_twice(keys):
        return (
            "a filter key twice, in two Unicode forms (composed and decomposed), "
            "which would store one value"
        )
    names = [document_filter_value(key) for key in keys]
    if not all(map(is_document_filter_key, names)):
        return f"a filter key that is not {FILTER_KEY_RULE}"
    if reserved := sorted(RESERVED_FILTER_KEYS.intersection(names)):
        return (
            f"the filter key {reserved[0]!r}, which every item of a seed graph "
            "carries"
        )
    return None


def document_filter_values_refusal(values: Iterable[Any]) -> str | None:
    """Why ``values`` hold one a document filter cannot take, naming none
    (:func:`document_filter_keys_refusal`), or ``None``.

    At any depth of a list: an object (a filter field is a keyword, and the
    first object maps it as one for the whole OpenSearch index, which then
    refuses every document with a plain value until it is rebuilt), text
    that is not valid Unicode and a number that is not finite, which the
    store refuses. ``null`` and a list in a list stand, as both engines take
    them."""
    for value in values:
        if isinstance(value, dict):
            return "a filter value that is an object"
        if isinstance(value, list):
            if refusal := document_filter_values_refusal(value):
                return refusal
        elif isinstance(value, float) and not math.isfinite(value):
            return "a filter value that is not a finite number"
        elif isinstance(value, str) and (found := lone_surrogate(value)):
            return f"a filter value that is not valid Unicode ({found})"
    return None


def plain_filter_keys(filters: Mapping[str, Any]) -> set[str]:
    """The keys of a document's ``filters`` that give a string, a number or a
    boolean, in a list too: not ``null``, nor a list without one."""

    def plain(value: Any) -> bool:
        if isinstance(value, list):
            return any(map(plain, value))
        return isinstance(value, str | int | float)

    return {key for key, value in filters.items() if plain(value)}


# A path that names a place, not a path under the corpus root: a Windows
# drive's absolute path (``C:``, ``C:/x``, ``C:\x``) or a URL scheme
# (``s3://``). Any other ``:`` is part of a name (``notes 10:30.txt``,
# ``a:b.txt``, a folder ``2024:Q1``), legal on POSIX and macOS.
_DRIVE_OR_SCHEME = re.compile(r"^(?:[A-Za-z]:(?:/|$)|[A-Za-z][A-Za-z0-9+.-]*://)")


def safe_relative_path(value: Any, *, under_root: bool = False) -> str | None:
    """``value`` as a path relative to the corpus root, or ``None`` when it
    is not one (absolute, a drive or URL, or climbing out with ``..``): a
    surface never names where the corpus lived on the indexing host.

    ``under_root``: ``value`` is the corpus walk's own path of a file under
    the root (``relative_source_path``), relative by construction, so a
    first folder named like a drive (``x:/y.txt``, legal on POSIX, as an
    archive of a Windows drive unpacks) is a folder name."""
    if not isinstance(value, str) or not value.strip():
        return None
    path = value.strip().replace("\\", "/")
    if path.startswith("/") or (not under_root and _DRIVE_OR_SCHEME.match(path)):
        return None
    parts = [p for p in path.split("/") if p not in ("", ".")]
    if not parts or ".." in parts:
        return None
    return "/".join(parts)


def relative_path(metadata: Mapping[str, Any]) -> str | None:
    """The file a text unit was chunked from, as its path relative to the
    corpus root (its stored ``attributes.relative_path``), when it is one.
    A path whose first folder is named like a drive (``x:/y.txt``) is one
    only when the corpus walk found it (``WALKED_DRIVE_FOLDER_KEY``) and the
    unit's stamped ``filters.file`` is that path (``stamp_path_filters``,
    ``under_root``), so its citations name the file its path filters match.
    A document's own path of that shape (a pre-parsed document's, an
    ``InputDocument`` id) names a drive, even with its own ``filters.file``
    equal to it (``C:/Users/me/a.txt``): none."""
    attributes = _attributes(metadata)
    value = attributes.get("relative_path")
    if (path := safe_relative_path(value)) is not None:
        return path
    if attributes.get(WALKED_DRIVE_FOLDER_KEY) is not True:
        return None
    filters = attributes.get("filters")
    stamped = filters.get(FILE_FILTER_KEY) if isinstance(filters, Mapping) else None
    walked = safe_relative_path(value, under_root=True)
    if walked is not None and stamped == document_filter_value(walked):
        return walked
    return None


def text_value(value: Any) -> str | None:
    """A stored scalar as text (a graph store's one-element list read as its
    value); ``None`` when empty."""
    if isinstance(value, list) and len(value) == 1:
        value = value[0]
    return str(value) if value not in (None, "") else None


class EntityRef(BaseModel):
    """An entity a record is about or cites."""

    id: str | None = Field(default=None, description="The entity's id")
    name: str | None = Field(default=None, description="The entity's name")
    type: str | None = Field(default=None, description="The entity's type")
    iri: str | None = Field(
        default=None, description="The entity's IRI (seed graphs, ontologies)"
    )


def entity_refs(
    kind: str, metadata: Mapping[str, Any], item_id: str | None
) -> list[EntityRef]:
    """The entities an item of section ``kind`` is about: the entity itself,
    a relationship's or claim's endpoints, a graph query result's
    entities."""
    if kind == SectionType.ENTITY:
        return [
            EntityRef(
                id=item_id,
                name=text_value(metadata.get("name")),
                type=text_value(metadata.get("type")),
                iri=text_value(metadata.get("iri")),
            )
        ]
    if kind == SectionType.RELATIONSHIP:
        return [
            EntityRef(
                id=text_value(metadata.get(f"{end}_id")),
                name=text_value(metadata.get(f"{end}_name")),
            )
            for end in ("source", "target")
        ]
    if kind == SectionType.CLAIM:
        return [
            EntityRef(
                id=text_value(metadata.get(f"{end}_id")),
                name=text_value(metadata.get(f"{end}_name")),
            )
            for end in ("subject", "object")
            if metadata.get(f"{end}_id") or metadata.get(f"{end}_name")
        ]
    if kind == SectionType.QUERY_RESULT:
        names = metadata.get("entity_names")
        names = names if isinstance(names, list) else []
        return [
            EntityRef(id=i, name=text_value(names[n]) if n < len(names) else None)
            for n, i in enumerate(listed(metadata, "entity_ids"))
        ]
    return []


def title(kind: str, metadata: Mapping[str, Any]) -> str | None:
    """What an item of section ``kind`` is called: an entity's or report's
    name, a relationship's ``A -> B``, a graph query's plan description,
    a passage's file name."""
    if kind == SectionType.RELATIONSHIP:
        source, target = (
            text_value(metadata.get("source_name")),
            text_value(metadata.get("target_name")),
        )
        return f"{source or '?'} -> {target or '?'}" if source or target else None
    if kind == SectionType.QUERY_RESULT:
        return text_value(metadata.get("plan_description")) or text_value(
            metadata.get("operation")
        )
    if kind == SectionType.TEXT:
        return file_name(metadata)
    return text_value(metadata.get("name")) or text_value(metadata.get("title"))


def seed_provenance(metadata: Mapping[str, Any]) -> dict[str, Any] | None:
    """Where an item's statement comes from, when a seed graph states it.

    ``kind`` is ``seed_graph`` for an item only seed graphs state and
    ``document+seed_graph`` for one documents state as well; ``seed_graphs``
    names the graphs (their ``seed_graph`` document filter, where the store
    keeps the filters) and ``iri`` the entity's IRI. ``None`` for an item
    without seed evidence (no ``source_kinds``): its source is reported as
    before.
    """
    from unified_kg_rag.domain.ingestion.seed_graph import (
        DOCUMENT_SOURCE_KIND,
        SEED_FILTER_KEY,
        SEED_SOURCE_KIND,
        SOURCE_KINDS_FIELD,
    )
    from unified_kg_rag.domain.models import Constants

    kinds = listed(metadata, SOURCE_KINDS_FIELD)
    if SEED_SOURCE_KIND not in kinds:
        return None
    filters = _attributes(metadata).get(Constants.FILTERS.value)
    names = filters.get(SEED_FILTER_KEY) if isinstance(filters, Mapping) else None
    if names is None:
        names = metadata.get(f"{Constants.ATTRIBUTE_PREFIX.value}_{SEED_FILTER_KEY}")
    iri = metadata.get("iri")
    return {
        "kind": (
            f"{DOCUMENT_SOURCE_KIND}+{SEED_SOURCE_KIND}"
            if DOCUMENT_SOURCE_KIND in kinds
            else SEED_SOURCE_KIND
        ),
        "seed_graphs": sorted(set(id_list(names))),
        "iri": iri if isinstance(iri, str) and iri else None,
    }
