# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Renamed configuration keys, and what the refusal of one says."""

import functools
import types
from collections.abc import Iterator
from typing import Any, Union, get_args, get_origin

from pydantic import BaseModel

# Settings a release renamed -> the key, or keys, that replace each. A config
# that sets one does not load: it is an unknown key, whose refusal names the
# replacement (:func:`unknown_key_note`).
RENAMED_KEYS: dict[str, tuple[str, ...]] = {
    "evaluation.prices": ("models.prices",),
    "processing.document_parsing.index_value": (
        "processing.document_parsing.namespace",
    ),
    # The flat retry keys, before the per-caller profiles: each governed the
    # callers whose profiles it names.
    "retry.max_attempts": (
        "retry.model.max_attempts",
        "retry.ingestion_item.max_attempts",
    ),
    "retry.base_delay_seconds": (
        "retry.model.base_delay_seconds",
        "retry.model_server.base_delay_seconds",
        "retry.graph_store.base_delay_seconds",
    ),
    "retry.max_delay_seconds": (
        "retry.model.max_delay_seconds",
        "retry.model_server.max_delay_seconds",
    ),
    "retry.max_total_seconds": (
        "retry.model.max_total_seconds",
        "retry.model_server.max_total_seconds",
    ),
    "retry.model_server_max_attempts": ("retry.model_server.max_attempts",),
    "retry.graph_store_max_attempts": ("retry.graph_store.max_attempts",),
    "retry.query_store_max_attempts": ("retry.query_store.max_attempts",),
}


def nested_model(annotation: Any) -> type[BaseModel] | None:
    """The BaseModel behind ``Model`` / ``Model | None`` (not dict/list values)."""
    if get_origin(annotation) not in (None, Union, types.UnionType):
        return None
    for candidate in get_args(annotation) or (annotation,):
        if isinstance(candidate, type) and issubclass(candidate, BaseModel):
            return candidate
    return None


def unknown_keys(data: Any, model: type[BaseModel], prefix: str = "") -> list[str]:
    """The config keys in ``data`` the model does not define (pydantic would
    drop them), as dotted paths."""
    if not isinstance(data, dict):
        return []
    found: list[str] = []
    for key, value in data.items():
        path = f"{prefix}{key}"
        field = model.model_fields.get(key)
        if field is None:
            found.append(path)
            continue
        nested = nested_model(field.annotation)
        if nested is not None:
            found.extend(unknown_keys(value, nested, f"{path}."))
    return found


def without_unknown_keys(data: Any, model: type[BaseModel]) -> Any:
    """``data`` without the keys ``unknown_keys`` finds in it, copied where it
    holds sections: what ``allow_unknown_keys`` validates. Dropped where they
    stand, not by the dotted path, which a number, a YAML ``on`` or a key with
    dots in it does not lead back to."""
    if not isinstance(data, dict):
        return data
    known: dict[str, Any] = {}
    for key, value in data.items():
        if (field := model.model_fields.get(key)) is not None:
            nested = nested_model(field.annotation)
            known[key] = without_unknown_keys(value, nested) if nested else value
    return known


def _sections(
    model: type[BaseModel], prefix: str = ""
) -> Iterator[tuple[str, type[BaseModel]]]:
    """Each section of ``model``'s tree, as its dotted path and its type."""
    for key, field in model.model_fields.items():
        nested = nested_model(field.annotation)
        if nested is not None:
            yield f"{prefix}{key}", nested
            yield from _sections(nested, f"{prefix}{key}.")


@functools.cache
def _section_tree(root: type[BaseModel]) -> tuple[tuple[str, type[BaseModel]], ...]:
    return tuple(_sections(root))


def _sections_taking(
    model: type[BaseModel], key: str, root: type[BaseModel]
) -> tuple[str, ...]:
    """The sections of ``root`` that take ``key`` where a section of type
    ``model`` does not: those of a subclass of it that defines the key
    (``retry.bulk_item`` and ``retry.model``, of type ``ClientRetryPolicy``,
    for a ``RetryPolicy``'s ``client_max_attempts``)."""
    if key in model.model_fields:
        return ()
    return tuple(
        sorted(
            path
            for path, section in _section_tree(root)
            if section is not model
            and issubclass(section, model)
            and key in section.model_fields
        )
    )


def _taken_by_note(sections: tuple[str, ...]) -> str:
    """What a refusal of a key adds when other ``sections`` take it."""
    if not sections:
        return ""
    names = ", ".join(sections[:-1]) + " and " if len(sections) > 1 else ""
    return f" (only {names}{sections[-1]} take it)"


@functools.cache
def subclass_keys(root: type[BaseModel]) -> dict[str, tuple[str, ...]]:
    """The keys a section of ``root`` refuses that a section of a subclass
    of its type takes, as dotted paths, each with the sections that take it
    (:func:`_sections_taking`): what an unknown-key refusal names, whether
    the key comes from a file, a variable or a constructor."""
    found: dict[str, tuple[str, ...]] = {}
    for path, model in _section_tree(root):
        for _, section in _section_tree(root):
            if section is not model and issubclass(section, model):
                for key in section.model_fields.keys() - model.model_fields.keys():
                    found[f"{path}.{key}"] = _sections_taking(model, key, root)
    return found


def unknown_key_note(path: str, root: type[BaseModel]) -> str:
    """What a refusal of the unknown key ``path`` adds: the keys to set in
    place of a renamed one (:data:`RENAMED_KEYS`), or the sections that take
    it, should a section of a subclass of its section's type
    (:func:`subclass_keys`)."""
    if path in RENAMED_KEYS:
        return f" (renamed: set {' and '.join(RENAMED_KEYS[path])})"
    return _taken_by_note(subclass_keys(root).get(path, ()))
