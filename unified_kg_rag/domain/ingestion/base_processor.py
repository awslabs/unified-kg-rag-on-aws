# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
import copy
import logging
import math
from collections import defaultdict
from collections.abc import Callable, Iterable, Sequence
from datetime import datetime
from typing import Any, TypeVar

from unified_kg_rag.domain.ingestion.cache_keys import index_language
from unified_kg_rag.domain.ingestion.relationship_weights import (
    TEXT_UNIT_WEIGHTS_ATTRIBUTE,
)
from unified_kg_rag.domain.ingestion.schema_conformance import SchemaConformance
from unified_kg_rag.domain.models import (
    Config,
    Constants,
    Entity,
    Relationship,
    TextUnit,
)
from unified_kg_rag.shared import get_logger
from unified_kg_rag.shared.logging import log_error
from unified_kg_rag.shared.utils import (
    clean_display_name,
    entity_key,
    generate_stable_id,
    id_content,
)

T = TypeVar("T")
_Cited = TypeVar("_Cited", Entity, Relationship)
logger = get_logger(__name__)


# Usable edge weights: 0 or within [MIN_EDGE_WEIGHT, MAX_EDGE_WEIGHT]. Leiden
# (graspologic_native) panics on denormal weights (below ~2.2e-308) and on
# ones near 1e154, where its squared totals overflow. The bounds leave many
# orders of magnitude for the sums of a graph's edges either way; extraction
# asks for strengths on a 1-10 scale.
MIN_EDGE_WEIGHT = 1e-9
MAX_EDGE_WEIGHT = 1e9


def edge_weight(value: Any, default: float = 1.0) -> float:
    """``value`` as a usable edge weight: a finite number in a sane range.

    Missing, unparseable, NaN and infinite values give ``default``; negative
    ones and positive ones below ``MIN_EDGE_WEIGHT`` give ``0.0``, and ones
    above ``MAX_EDGE_WEIGHT`` give ``MAX_EDGE_WEIGHT``. Leiden
    (graspologic_native) panics on a NaN, denormal or huge weight with a
    ``BaseException`` no ``except Exception`` catches, and rejects infinite
    and negative ones; a stage resumed on the same graph would fail again.
    """
    if value is None:
        return default
    try:
        weight = float(value)
    except (ValueError, TypeError):
        return default
    if not math.isfinite(weight):
        return default
    if weight < MIN_EDGE_WEIGHT:
        return 0.0
    return min(weight, MAX_EDGE_WEIGHT)


def _union_filters(
    attribute_maps: Iterable[dict[str, Any] | None],
) -> dict[str, Any] | None:
    """The document ``filters`` of ``attribute_maps`` unioned per key.

    A key with several distinct values holds them as a sorted list (an
    OpenSearch ``term`` matches any element), one value stays a scalar.
    ``None`` when no map has a ``filters`` dict.
    """
    key = Constants.FILTERS.value
    values: dict[str, list[Any]] = {}
    # The values seen per key: a membership test on the list made a merge of
    # n maps quadratic (a report's filters over its tens of thousands of
    # text units). An unhashable value falls back to the list.
    seen: dict[str, set[Any]] = {}
    found = False
    for attrs in attribute_maps:
        filters = (attrs or {}).get(key)
        if not isinstance(filters, dict):
            continue
        found = True
        for name, value in filters.items():
            merged = values.setdefault(name, [])
            known = seen.setdefault(name, set())
            for item in value if isinstance(value, list) else [value]:
                if item is None:
                    continue
                try:
                    if item in known:
                        continue
                    known.add(item)
                except TypeError:
                    if item in merged:
                        continue
                    # Unhashable, so mutable: a copy, so the merged map
                    # shares no object with the maps it merges.
                    item = copy.deepcopy(item)
                merged.append(item)
    if not found:
        return None
    return {
        name: merged[0] if len(merged) == 1 else sorted(merged, key=str)
        for name, merged in values.items()
        if merged
    }


# Attribute namespacing a seed statement's properties (a dict), so a seed key
# never overwrites an attribute extraction stated. Merged per key, a later
# map winning, where other attributes merge whole.
SEED_PROPERTIES_ATTRIBUTE = "seed_properties"

# The item attributes ingestion sets: where an item is written and which
# filters match it (``index``, ``filters``: its text unit's), and what its
# stages record on it (a seed statement's properties, the names an entity was
# resolved from, an edge's per-unit weights, a description summary's marks).
# A model's ``<attributes>`` never set one (model output is untrusted).
# ``tests/unit/test_reserved_metadata.py`` pins every constant that names one.
RESERVED_ITEM_ATTRIBUTES = frozenset(
    {
        Constants.INDEX.value,
        Constants.FILTERS.value,
        SEED_PROPERTIES_ATTRIBUTE,
        "entity_keys",
        "summarized_from",
        "summarized_with",
        TEXT_UNIT_WEIGHTS_ATTRIBUTE,
    }
)


def _with_seed_properties(
    merged: dict[str, Any] | None, attribute_maps: Iterable[dict[str, Any] | None]
) -> dict[str, Any] | None:
    """``merged`` with the ``seed_properties`` of ``attribute_maps`` merged
    per key (a later map winning); ``merged`` itself when none has any."""
    properties = [
        value
        for attrs in attribute_maps
        if isinstance(value := (attrs or {}).get(SEED_PROPERTIES_ATTRIBUTE), dict)
    ]
    if not properties:
        return merged
    # Copied: the merged map shares no (mutable) value with the maps it merges.
    combined = copy.deepcopy(
        {key: v for value in properties for key, v in value.items()}
    )
    return {**(merged or {}), SEED_PROPERTIES_ATTRIBUTE: combined}


def union_document_filters(
    current: dict[str, Any] | None, new: dict[str, Any] | None
) -> dict[str, Any] | None:
    """``current`` attributes with ``new``'s document ``filters`` unioned in
    (see :func:`union_all_document_filters`)."""
    return union_all_document_filters([current, new])


def union_all_document_filters(
    attribute_maps: Sequence[dict[str, Any] | None],
) -> dict[str, Any] | None:
    """The first attributes with the later ones' document ``filters``
    unioned in.

    An item merged from several text units cites every one of them, so it
    belongs under each of their documents' filter values (see
    ``_union_filters``). Every other attribute is left as the first map has
    it. Without this the merged item kept the filters of whichever instance the
    merge happened to keep. A seed graph's ``seed_properties`` are merged per
    key too (:data:`SEED_PROPERTIES_ATTRIBUTE`), so a document statement
    first in line does not drop them.
    """
    key = Constants.FILTERS.value
    current = attribute_maps[0]
    if any(
        isinstance(filters, dict) and filters
        for filters in ((attrs or {}).get(key) for attrs in attribute_maps[1:])
    ):
        current = {**(current or {}), key: _union_filters(attribute_maps)}
    if len(attribute_maps) > 1:
        current = _with_seed_properties(current, attribute_maps)
    return current


def merged_confidence(values: Iterable[float | None]) -> float | None:
    """The confidence of an item merged from statements of ``values``: the
    highest one known (confidence is monotonic in evidence), ``None`` when
    none is (the stores write that as 1.0). Every merge takes it this way:
    the statements' merge, graph resolution and the incremental merge."""
    known = [value for value in values if value is not None]
    return max(known) if known else None


def merge_attributes(
    attribute_maps: Iterable[dict[str, Any] | None],
) -> dict[str, Any] | None:
    """Union attribute maps, a later map winning on a shared key, except the
    document ``filters``, whose values are unioned (``_union_filters``), and
    the ``seed_properties``, merged per key.

    The one attribute rule of graph resolution and the cross-run merge, so a
    full build over N items and an incremental merge of them two at a time
    give the same attributes. Attributes carry the index suffix an item is
    written under, so dropping them would move a merged item into the
    default suffix. ``None`` when no map has attributes.
    """
    present = [attrs for attrs in attribute_maps if attrs]
    if not present:
        return None
    merged = {name: value for attrs in present for name, value in attrs.items()}
    filters = _union_filters(present)
    if filters is not None:
        merged[Constants.FILTERS.value] = filters
    return _with_seed_properties(merged, present)


def format_entities_with_limit_task(
    entities: list[Entity], max_entities: int, *, typed: bool = False
) -> str:
    """Newline-separated entity names for a prompt, at most ``max_entities``,
    each followed by its type in parentheses when ``typed`` and it has one
    (``Acme (ORGANIZATION)``).

    Over the limit, entities with a description and then those cited by more
    text units come first, and a line counts the omitted ones.
    """

    def line(entity: Entity) -> str:
        return (
            f"{entity.name} ({entity.type})" if typed and entity.type else entity.name
        )

    if len(entities) <= max_entities:
        return "\n".join(line(e) for e in entities)

    sorted_entities = sorted(
        entities,
        key=lambda e: (
            bool(e.description and e.description.strip()),
            len(e.text_unit_ids or []),
        ),
        reverse=True,
    )
    selected_entities = sorted_entities[:max_entities]
    entity_list = "\n".join(line(e) for e in selected_entities)
    entity_list += f"\n... and {len(entities) - max_entities} more entities"
    return entity_list


def coerce_llm_text(value: Any, *, join: bool = False) -> str:
    """Coerce an LLM-parsed field to one stripped string.

    The XML output parser returns a list when the model repeats a tag
    (``<type>A</type><type>B</type>``). Identity fields (name, type, source,
    target) take the first non-empty element; description-like fields pass
    ``join=True`` to keep every distinct non-empty element, newline-joined.
    A field with markup parses to a dict: its own text (``#text``, as in
    ``<name lang="en">Beta</name>``, whose attribute is dropped), else its
    child elements' text, as a list's (``<description><p>one</p>
    </description>`` is "one"); an empty element (``{}``) is ``""``.
    ``None`` and other non-string scalars become ``""`` / ``str(value)``.
    """
    if value is None or value == {}:
        # An empty element (<description></description>) parses to {}.
        return ""
    if isinstance(value, dict):
        if "#text" in value:
            return coerce_llm_text(value["#text"], join=join)
        # Attributes ("@lang") and comments (non-string keys) are no text.
        value = [
            v for k, v in value.items() if isinstance(k, str) and not k.startswith("@")
        ]
    if not isinstance(value, list):
        return str(value).strip()
    parts = [p for p in (coerce_llm_text(v, join=join) for v in value) if p]
    if not parts:
        return ""
    return "\n".join(dict.fromkeys(parts)) if join else parts[0]


class BaseProcessor:
    def __init__(self, config: Config, show_progress: bool = True) -> None:
        self.config = config
        self.extraction_config = self.config.processing.graph_extraction
        self.show_progress = show_progress
        self.conformance = SchemaConformance(self.extraction_config.extraction_schema())

    def get_text_for_processing(self, text_unit: TextUnit) -> str:
        if text_unit.translated_texts:
            return text_unit.translated_texts.get(
                index_language(self.config), text_unit.text
            )
        return text_unit.text

    def parse_entity_data(self, entity_data: Any, text_unit: TextUnit) -> Entity | None:
        if not isinstance(entity_data, dict):
            # <entity>Acme</entity>: no fields to read.
            logger.warning(
                "Skipping entity without fields in text unit '%s'", text_unit.short_id
            )
            return None
        try:
            name = clean_display_name(coerce_llm_text(entity_data.get("name")))
            if not name:
                logger.warning(
                    "Skipping entity with missing name in text unit '%s'",
                    text_unit.short_id,
                )
                return None

            # ``name`` keeps the display form ("$1,000 penalty", "C++") so
            # answers can quote it verbatim; the id is derived from the
            # identity key so case/whitespace variants still converge.
            entity_id = self._generate_entity_id(name)
            attributes = self._parse_attributes(
                entity_data.get("attributes"), text_unit
            )
            # Stash the verbatim evidence span (when the model emits one) so the
            # extractor can verify the entity is grounded in the source chunk.
            # Reserved key; not persisted as a public attribute downstream.
            source_text = entity_data.get("source_text")
            if isinstance(source_text, str) and source_text.strip():
                attributes["_source_text"] = source_text.strip()
            confidence = self._parse_confidence(entity_data)

            logger.debug(
                "Successfully parsed entity: '%s' (id: %s, confidence: %.2f)",
                name,
                entity_id[:8],
                confidence,
            )
            return Entity(
                id=entity_id,
                short_id=entity_id[:8],
                name=name,
                name_embedding=None,
                type=self.conformance.entity_type(
                    coerce_llm_text(entity_data.get("type"))
                ),
                description=coerce_llm_text(entity_data.get("description"), join=True),
                description_embedding=None,
                text_unit_ids=[text_unit.id],
                community_ids=None,
                confidence=confidence,
                attributes=attributes,
                created_at=datetime.now(),
                updated_at=datetime.now(),
            )
        except Exception as e:  # noqa: BLE001 - isolate one malformed entity
            log_error(
                logger,
                logging.WARNING,
                "Failed to parse entity in text unit '%s': %s",
                text_unit.short_id,
                error=e,
            )
            logger.debug("Unparsed entity name: '%s'", entity_data.get("name"))
            return None

    @staticmethod
    def _generate_entity_id(name: str) -> str:
        """Stable entity id from the name's identity key (see ``entity_key``)."""
        return generate_stable_id(f"entity:{entity_key(name)}")

    @staticmethod
    def _parse_attributes(
        attributes: list[dict[str, Any]] | None,
        text_unit: TextUnit | None = None,
    ) -> dict[str, Any]:
        parsed = {}
        if isinstance(attributes, list):
            parsed.update(
                {
                    d["key"]: d["value"]
                    for d in attributes
                    if isinstance(d, dict) and "key" in d and "value" in d
                }
            )
        # The model writes only its own attributes: an item's ``index`` and
        # ``filters`` come from its text unit (below), the others from stages.
        ignored = [key for key in parsed if key in RESERVED_ITEM_ATTRIBUTES]
        for key in ignored:
            del parsed[key]
        if ignored:
            logger.debug(
                "Ignored %d model-written attributes ingestion sets: %s",
                len(ignored),
                ", ".join(sorted(ignored)),
            )

        if text_unit and text_unit.attributes:
            for key in ["index", "filters"]:
                if key in text_unit.attributes:
                    parsed[key] = text_unit.attributes[key]
        return parsed

    def parse_relationship_data(
        self,
        rel_data: dict[str, Any],
        text_unit: TextUnit,
        entity_name_to_id: dict[str, str],
    ) -> Relationship | None:
        raw_source_name, raw_target_name = "", ""
        try:
            raw_source_name = coerce_llm_text(rel_data.get("source"))
            raw_target_name = coerce_llm_text(rel_data.get("target"))
            # The declared label of an in-schema type, before the id is built.
            rel_type = self.conformance.relationship_type(
                coerce_llm_text(rel_data.get("type"))
            )

            source_name = clean_display_name(raw_source_name)
            target_name = clean_display_name(raw_target_name)

            if not all((source_name, target_name, rel_type)):
                logger.warning(
                    "Skipping relationship with missing source, target or type "
                    "in text unit '%s'",
                    text_unit.short_id,
                )
                logger.debug(
                    "Skipped relationship: source='%s', target='%s', type='%s'",
                    raw_source_name,
                    raw_target_name,
                    rel_type,
                )
                return None
            source_key = entity_key(source_name)
            target_key = entity_key(target_name)

            # ``entity_name_to_id`` is keyed by ``entity_key`` (callers build it
            # with :meth:`build_entity_key_index`). Entity ids are deterministic
            # from that key, so an endpoint id is recoverable even when the entity was not listed in
            # THIS chunk's entity block (the LLM commonly omits it, or it was
            # extracted in another chunk). Prefer the locally-extracted id, but
            # fall back to deriving it from the name rather than dropping a valid
            # relationship (the global merge + orphan filter still guard
            # integrity; missing endpoints are materialized as stub entities).
            source_id = entity_name_to_id.get(source_key) or self._generate_entity_id(
                source_name
            )
            target_id = entity_name_to_id.get(target_key) or self._generate_entity_id(
                target_name
            )

            rel_id = self._generate_relationship_id(source_key, target_key, rel_type)
            attributes = self._parse_attributes(rel_data.get("attributes"), text_unit)
            # Stash the verbatim evidence span (when emitted) for grounding; a
            # reserved key, stripped before persistence.
            source_text = rel_data.get("source_text")
            if isinstance(source_text, str) and source_text.strip():
                attributes["_source_text"] = source_text.strip()
            weight = self._parse_weight(rel_data)

            logger.debug(
                "Successfully parsed relationship: '%s' -> '%s' (type: '%s', id: '%s')",
                source_name,
                target_name,
                rel_type,
                rel_id[:8],
            )
            return Relationship(
                id=rel_id,
                short_id=rel_id[:8],
                source_id=source_id,
                source_name=source_name,
                target_id=target_id,
                target_name=target_name,
                type=rel_type,
                weight=weight,
                description=coerce_llm_text(rel_data.get("description"), join=True),
                description_embedding=None,
                text_unit_ids=[text_unit.id],
                attributes=attributes,
                created_at=datetime.now(),
                updated_at=datetime.now(),
            )
        except Exception as e:  # noqa: BLE001 - isolate one malformed relationship
            log_error(
                logger,
                logging.WARNING,
                "Failed to parse relationship in text unit '%s': %s",
                text_unit.short_id,
                error=e,
            )
            logger.debug(
                "Unparsed relationship: '%s' -> '%s'", raw_source_name, raw_target_name
            )
            return None

    @staticmethod
    def build_entity_key_index(entities: list[Entity]) -> dict[str, str]:
        """Map each entity's identity key to its id, for endpoint resolution.

        Keyed by ``entity_key`` (not the display name) so a relationship
        endpoint spelled "ACME Corp." resolves to the entity named "Acme Corp".
        """
        return {entity_key(entity.name): entity.id for entity in entities}

    @staticmethod
    def _generate_relationship_id(
        source_name: str, target_name: str, rel_type: str
    ) -> str:
        """Stable relationship id from its endpoints' identity keys and its
        type (``id_content``: names holding a colon do not collide)."""
        return generate_stable_id(
            id_content(
                "relationship",
                entity_key(source_name).lower(),
                entity_key(target_name).lower(),
                rel_type.lower(),
            )
        )

    @staticmethod
    def _parse_weight(data: dict[str, Any], default: float = 1.0) -> float:
        return edge_weight(data.get("strength", data.get("weight")), default)

    @staticmethod
    def _parse_confidence(data: dict[str, Any], default: float = 1.0) -> float:
        """Normalize an extracted confidence to ``[0, 1]``.

        The extraction prompt asks for an integer on a 1-10 scale, but models
        (or custom prompts) sometimes answer with a 0-1 fraction. Rule:

        * ``> 1``: 1-10 scale, divided by 10 (``8`` -> 0.8, ``8.5`` -> 0.85).
        * exactly ``1`` written as an integer (``1`` / ``"1"``): the lowest
          point of the 1-10 scale -> 0.1. Reading it as the fraction 1.0 would
          turn the least confident answer into the most confident one.
        * any other value in ``[0, 1]``, including ``1.0`` written with a
          decimal point: already a fraction, kept as-is.

        The result is clamped to ``[0, 1]``; unparseable values use ``default``.
        """
        value = data.get("confidence")
        if value is None:
            return default
        try:
            raw_confidence = float(value)
            written_as_integer = isinstance(value, int) or (
                isinstance(value, str) and value.strip().lstrip("+").isdigit()
            )
            if raw_confidence > 1.0 or (raw_confidence == 1.0 and written_as_integer):
                normalized = raw_confidence / 10.0
            else:
                normalized = raw_confidence
            return max(0.0, min(1.0, normalized))
        except (ValueError, TypeError):
            logger.warning("Invalid confidence value, using default %s", default)
            logger.debug("Invalid confidence value: '%s'", value)
            return default

    @staticmethod
    def _merge_items(
        items: list[T],
        item_name: str,
        field_mergers: dict[str, Callable[[list[Any]], Any]],
        frequency_fields: list[str] | None = None,
        describe_item: Callable[[T], str] | None = None,
        vote_tier: Callable[[T], int] | None = None,
    ) -> list[T]:
        """Merge items by id into the first of each id (mutated).

        A field merger gets the values of one id at once, in item order:
        the first item's value (``None`` included), then the later items'
        values that are not ``None``. Called once per id with a later value,
        so merging a hub's thousands of statements is linear in them, not
        quadratic (a pairwise fold re-merged the growing result each time).

        A frequency field takes the most frequent value of the items of the
        lowest ``vote_tier`` that give one (every item is one tier without
        it): documents' statements outvote a seed graph's that way.
        """
        if not items:
            return []

        if frequency_fields is None:
            frequency_fields = []

        groups: dict[Any, list[T]] = {}
        for item in items:
            item_id = getattr(item, "id", None)
            if item_id is not None:
                groups.setdefault(item_id, []).append(item)

        merged_items_map: dict[Any, T] = {}
        merge_counts: dict[Any, int] = {}
        for item_id, group in groups.items():
            first = group[0]
            merged_items_map[item_id] = first
            merge_counts[item_id] = len(group)
            # Before the field mergers change the first item.
            item_tiers = [vote_tier(i) if vote_tier else 0 for i in group]
            if len(group) > 1:
                for field, merger in field_mergers.items():
                    later = [
                        value
                        for value in (getattr(i, field, None) for i in group[1:])
                        if value is not None
                    ]
                    if later:
                        setattr(
                            first,
                            field,
                            merger([getattr(first, field, None), *later]),
                        )
            for field in frequency_fields:
                # `or ""` guards an explicit None field value (e.g. model-default
                # Relationship.type / Claim.status): getattr's "" default only
                # applies when the attribute is missing, not when it is None.
                # An empty value (a missing or empty element) is no vote: it
                # stays only when no statement gives one.
                tiers: dict[int, dict[str, int]] = defaultdict(lambda: defaultdict(int))
                for i, tier in zip(group, item_tiers, strict=True):
                    if value := (getattr(i, field, "") or "").lower():
                        tiers[tier][value] += 1
                counts = tiers[min(tiers)] if tiers else {}
                # The most frequent value, the smallest on a tie: the order
                # of the group (of the text units) differs between corpora
                # and namespaces of the same text.
                setattr(
                    first,
                    field,
                    min(counts, key=lambda k: (-counts[k], k)) if counts else "",
                )

        total_merges = 0
        for item_id, count in merge_counts.items():
            if count > 1:
                total_merges += count - 1
                if describe_item:
                    # An argument, not the format: the item's names and types
                    # may hold braces or percent signs ('{Seller}').
                    logger.debug(
                        "%s merged %s instances",
                        describe_item(merged_items_map[item_id]),
                        count,
                    )

        if total_merges > 0:
            logger.info(
                "Merged %s duplicate %s(s) from %s to %s",
                total_merges,
                item_name.lower(),
                len(items),
                len(merged_items_map),
            )

        return list(merged_items_map.values())


def group_by_text_unit(items: Iterable[_Cited]) -> dict[str, list[_Cited]]:
    """Index entities or relationships by the text units they cite.

    An item is relevant to a text unit iff it was extracted from it: the
    authoritative ``text_unit_ids`` lineage, exact and language-agnostic,
    rather than a token-overlap heuristic. Built once, so finding a unit's
    items is a lookup instead of a scan of the graph.
    """
    by_unit: dict[str, list[_Cited]] = {}
    for item in items:
        for unit_id in dict.fromkeys(item.text_unit_ids or []):
            by_unit.setdefault(unit_id, []).append(item)
    return by_unit
